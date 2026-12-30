/**
 * @file Test__CUDAAttentionInput.cpp
 * @brief The kernel that prepares the input of attention gives the bytes of the four steps that it replaces.
 */
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IWorkerGPUContext.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

extern "C"
{
    bool cudaGDN_q_gate_split(const float *input, float *output_q, float *output_gate, int seq_len, int n_heads, int head_dim, int device_idx, void *stream);
    bool cudaOps_rmsnorm_fp32(const float *input, const float *gamma, float *output, int rows, int cols, float epsilon, int device_idx, void *stream);
    bool cudaOps_rope_fp32_v3(float *Q, float *K, const float *d_inv_freq, const int *position_ids, int seq_len, int n_heads, int n_kv_heads, int head_dim,
        int rotary_dim, int device_idx, cudaStream_t stream);
    bool cudaOps_attention_input_fp32(const float *merged, float *gate, float *Q, float *K, const float *q_gamma, const float *k_gamma,
        const float *d_inv_freq, const int *position_ids, int rows, int n_heads, int n_kv_heads, int head_dim, int rotary_dim, float eps, bool rotates_keys,
        int device_idx, cudaStream_t stream);
}

namespace llaminar2
{
namespace
{
struct Shape { int rows, heads, kv_heads, dim, rotary; bool rotates_keys; };

/** @brief Device memory with a host copy. */
template <class T> struct Array
{
    std::vector<T> host;
    T *device = nullptr;
    cudaStream_t stream;
    Array(cudaStream_t s, std::vector<T> values) : host(std::move(values)), stream(s)
    {
        EXPECT_EQ(cudaMalloc(&device, host.size() * sizeof(T)), cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
    ~Array() { cudaFree(device); }
    std::vector<T> read() const
    {
        std::vector<T> values(host.size());
        EXPECT_EQ(cudaMemcpyAsync(values.data(), device, values.size() * sizeof(T), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return values;
    }
};
bool same(const std::vector<float> &a, const std::vector<float> &b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)); }

/** @test Rows of one request and of many, heads of every width, a rotated part of the head, and keys that are stored unrotated. */
TEST(Test__CUDAAttentionInput, OneKernelEqualsSplitNormsAndRotation)
{
    ensureNvidiaFactoryRegistered();
    auto &context = GPUDeviceContextPool::instance().getNvidiaContext(0);
    context.submitAndWait([&] {
        const auto stream = static_cast<cudaStream_t>(context.defaultStream());
        for (const Shape c : {Shape{1, 16, 2, 256, 64, true}, {8, 16, 2, 256, 64, true}, {512, 16, 2, 256, 64, true}, {3, 14, 2, 64, 64, true},
                              {5, 12, 4, 128, 128, true}, {7, 6, 6, 96, 24, true}, {16, 16, 2, 256, 64, false}, {1, 1, 1, 32, 2, true}})
        {
            SCOPED_TRACE(std::to_string(c.rows) + " rows, " + std::to_string(c.heads) + "/" + std::to_string(c.kv_heads) + " heads of " + std::to_string(c.dim) + ", " +
                         std::to_string(c.rotary) + " rotated" + (c.rotates_keys ? "" : ", keys stay"));
            std::mt19937 random(static_cast<unsigned>(c.rows * 7 + c.dim));
            std::normal_distribution<float> normal;
            const auto values = [&](std::size_t n, float mean, float deviation) {
                std::vector<float> v(n);
                for (auto &x : v) x = mean + deviation * normal(random);
                return v;
            };
            const std::size_t query = std::size_t(c.rows) * c.heads * c.dim, key = std::size_t(c.rows) * c.kv_heads * c.dim;
            Array<float> merged(stream, values(2 * query, 0.0f, 2.0f)), k1(stream, values(key, 0.1f, 1.5f)), k2(stream, k1.host);
            Array<float> q1(stream, std::vector<float>(query, 7.0f)), q2(stream, q1.host), gate1(stream, q1.host), gate2(stream, q1.host);
            Array<float> q_gamma(stream, values(c.dim, 1.0f, 0.2f)), k_gamma(stream, values(c.dim, 1.0f, 0.2f));
            std::vector<float> frequencies(c.rotary / 2);
            for (std::size_t i = 0; i < frequencies.size(); ++i) frequencies[i] = std::pow(1e7f, -2.0f * static_cast<float>(i) / static_cast<float>(c.rotary));
            Array<float> inv_freq(stream, frequencies);
            std::vector<int> places(c.rows);
            for (auto &p : places) p = static_cast<int>(random() % 200000);
            Array<int> positions(stream, places);

            ASSERT_TRUE(cudaGDN_q_gate_split(merged.device, q1.device, gate1.device, c.rows, c.heads, c.dim, 0, stream));
            ASSERT_TRUE(cudaOps_rmsnorm_fp32(q1.device, q_gamma.device, q1.device, c.rows * c.heads, c.dim, 1e-6f, 0, stream));
            ASSERT_TRUE(cudaOps_rmsnorm_fp32(k1.device, k_gamma.device, k1.device, c.rows * c.kv_heads, c.dim, 1e-6f, 0, stream));
            // Without keys the old path runs a kernel for the queries alone. It has the same formula, but the compiler fuses another
            // product there, so the two old kernels differ from each other in the last bit. The one for both is the reference.
            Array<float> unrotated(stream, k1.read()), alone(stream, q1.read());
            ASSERT_TRUE(cudaOps_rope_fp32_v3(q1.device, c.rotates_keys ? k1.device : unrotated.device, inv_freq.device, positions.device, c.rows, c.heads, c.kv_heads, c.dim, c.rotary, 0, stream));
            ASSERT_TRUE(cudaOps_rope_fp32_v3(alone.device, nullptr, inv_freq.device, positions.device, c.rows, c.heads, c.kv_heads, c.dim, c.rotary, 0, stream));
            const auto both = q1.read(), single = alone.read();
            std::size_t different = 0;
            float largest = 0.0f, farthest = 0.0f;
            for (std::size_t i = 0; i < both.size(); ++i)
            {
                different += both[i] != single[i];
                largest = std::max(largest, std::fabs(both[i]));
                farthest = std::max(farthest, std::fabs(both[i] - single[i]));
            }
            EXPECT_LE(farthest, 0x1p-23f * largest) << different << " of " << both.size() << " values differ between the old kernels";

            ASSERT_TRUE(cudaOps_attention_input_fp32(merged.device, gate2.device, q2.device, k2.device, q_gamma.device, k_gamma.device, inv_freq.device,
                positions.device, c.rows, c.heads, c.kv_heads, c.dim, c.rotary, 1e-6f, c.rotates_keys, 0, stream));
            EXPECT_TRUE(same(q1.read(), q2.read())) << "queries";
            EXPECT_TRUE(same(k1.read(), k2.read())) << "keys";
            EXPECT_TRUE(same(gate1.read(), gate2.read())) << "gates";
        }
        // A head that does not fit into one block is refused, not cut.
        EXPECT_FALSE(cudaOps_attention_input_fp32(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 1, 512, 512, 1e-6f, true, 0, stream));
    });
}
} // namespace
} // namespace llaminar2
