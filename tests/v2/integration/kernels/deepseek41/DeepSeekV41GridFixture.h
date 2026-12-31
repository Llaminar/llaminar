/**
 * @file DeepSeekV41GridFixture.h
 * @brief One DeepSeek-V4.1 layer with random weights and state on a CUDA device, and an FP64 or CPU value for every stage of its grids.
 *
 * Every stage is recomputed from the grid's own input to it, so an error cannot hide behind an earlier one.
 */
#pragma once

#include "backends/BackendManager.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/cpu/gemm/CPUProjectionQ8Publication.h"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/deepseek41/DeepSeekV41Grids.h"
#include "tensors/Tensors.h"
#include "utils/GpuPreparedGemmHarness.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace llaminar2::test::deepseek41
{
using namespace llaminar2::deepseek41;

inline void cudaOk(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

/** @brief Device memory with a guard page of poison on both sides. */
class DeviceMemory
{
public:
    static constexpr std::size_t kGuard = 256;
    explicit DeviceMemory(std::size_t bytes) : bytes_(bytes)
    {
        cudaOk(cudaMalloc(&base_, bytes + 2 * kGuard));
        cudaOk(cudaMemset(base_, 0xA5, bytes + 2 * kGuard));
    }
    ~DeviceMemory() { cudaFree(base_); }
    DeviceMemory(const DeviceMemory &) = delete;
    DeviceMemory &operator=(const DeviceMemory &) = delete;
    void *data() const { return static_cast<std::uint8_t *>(base_) + kGuard; }
    std::size_t bytes() const { return bytes_; }
    void upload(const void *source, std::size_t bytes) { cudaOk(cudaMemcpy(data(), source, bytes, cudaMemcpyHostToDevice)); }
    template <class T> std::vector<T> read() const
    {
        std::vector<T> out(bytes_ / sizeof(T));
        cudaOk(cudaMemcpy(out.data(), data(), bytes_, cudaMemcpyDeviceToHost));
        return out;
    }
    bool guarded() const
    {
        std::vector<std::uint8_t> edge(kGuard);
        for (const std::size_t at : {std::size_t{0}, kGuard + bytes_})
        {
            cudaOk(cudaMemcpy(edge.data(), static_cast<std::uint8_t *>(base_) + at, kGuard, cudaMemcpyDeviceToHost));
            if (!std::ranges::all_of(edge, [](auto b) { return b == 0xA5; })) return false;
        }
        return true;
    }

private:
    void *base_ = nullptr;
    std::size_t bytes_ = 0;
};

/** @brief One dense matrix on the device and its exact values on the host. */
struct TestMatrix
{
    GridMatrix grid;
    int outputs = 0, inputs = 0;
    std::vector<float> values;
    std::shared_ptr<DeviceMemory> memory;
    std::shared_ptr<TensorBase> source;
    std::shared_ptr<GpuPreparedGemm> prepared;

    /** @brief FP64 product with the activation rounding of the encoding. */
    std::vector<double> times(const float *x, int groupOutputs = 0) const
    {
        std::vector<double> out(static_cast<std::size_t>(outputs));
        std::vector<float> rounded;
        if (grid.format == MatrixFormat::Q8Planes)
        {
            // The activation blocks of the CPU engines themselves.
            rounded.resize(static_cast<std::size_t>(inputs));
            for (int b = 0; b < inputs; b += 32)
            {
                Q8_1Block block;
                cpu::native_quantised::quantizeActivationBlock(x + b, block, 32, CPUProjectionNumericalPolicy::BackendNative);
                for (int i = 0; i < 32; ++i) rounded[b + i] = static_cast<float>(block.qs[i]) * deepseek4::math::halfToFloat(block.d);
            }
            x = rounded.data();
        }
#pragma omp parallel for
        for (int o = 0; o < outputs; ++o)
        {
            const float *w = values.data() + static_cast<std::size_t>(o) * inputs, *in = x + (groupOutputs ? o / groupOutputs * inputs : 0);
            double sum = 0;
            for (int k = 0; k < inputs; ++k) sum += static_cast<double>(w[k]) * in[k];
            out[o] = sum;
        }
        return out;
    }
};

/** @brief Named device buffers and random values. */
class GridFixture
{
public:
    explicit GridFixture(unsigned seed) : random(seed)
    {
        if (!getBackendFor(DeviceId::cuda(0))) throw std::runtime_error("no CUDA backend");
        cudaOk(cudaSetDevice(0));
        cudaOk(cudaStreamCreate(&stream));
    }
    ~GridFixture() { cudaStreamDestroy(stream); }

    std::vector<float> normal(std::size_t count, float scale = 1)
    {
        std::normal_distribution<float> draw(0, scale);
        std::vector<float> out(count);
        for (auto &v : out) v = draw(random);
        return out;
    }
    std::vector<float> gain(std::size_t count)
    {
        std::uniform_real_distribution<float> draw(0.75f, 1.25f);
        std::vector<float> out(count);
        for (auto &v : out) v = draw(random);
        return out;
    }
    /** @brief Many random values, faster than normal(). */
    std::vector<float> uniform(std::size_t count, float scale = 1)
    {
        std::uint64_t state = random();
        std::vector<float> out(count);
        for (auto &v : out)
        {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            v = static_cast<float>(static_cast<std::int32_t>(state >> 32)) * 0x1p-31f * 1.7f * scale;
        }
        return out;
    }
    template <class T> T *buffer(const std::string &name, std::size_t count)
    {
        auto &memory = buffers[name];
        memory = std::make_shared<DeviceMemory>(count * sizeof(T));
        return static_cast<T *>(memory->data());
    }
    template <class T> T *upload(const std::string &name, const std::vector<T> &values)
    {
        T *const out = buffer<T>(name, values.size());
        buffers.at(name)->upload(values.data(), values.size() * sizeof(T));
        return out;
    }
    template <class T = float> std::vector<T> read(const std::string &name) const { return buffers.at(name)->read<T>(); }
    void run(const IGridProgram &program, int rows = 1)
    {
        program.record(stream, rows);
        cudaOk(cudaStreamSynchronize(stream));
    }
    /** @brief Bytes of every buffer, by name. */
    std::map<std::string, std::vector<std::uint8_t>> snapshot() const
    {
        std::map<std::string, std::vector<std::uint8_t>> out;
        for (const auto &[name, memory] : buffers) out[name] = memory->read<std::uint8_t>();
        return out;
    }
    void restore(const std::map<std::string, std::vector<std::uint8_t>> &state)
    {
        for (const auto &[name, bytes] : state) buffers.at(name)->upload(bytes.data(), bytes.size());
    }
    void expectGuards() const
    {
        for (const auto &[name, memory] : buffers) EXPECT_TRUE(memory->guarded()) << name << " was written outside its extent";
    }

    TestMatrix matrix(const std::string &name, int outputs, int inputs, TensorType type, bool grouped = false)
    {
        const auto count = static_cast<std::size_t>(outputs) * static_cast<std::size_t>(inputs);
        TestMatrix m{.outputs = outputs, .inputs = inputs};
        m.grid.format = admitDenseFormat(name, type, grouped);
        m.values.resize(count);
        const float scale = 1.0f / std::sqrt(static_cast<float>(inputs));
        const std::vector<std::size_t> dims{static_cast<std::size_t>(outputs), static_cast<std::size_t>(inputs)};
        // A cheap generator: the release matrices have up to 157 million values.
        std::uint64_t state = random();
        const auto next = [&] { state = state * 6364136223846793005ull + 1442695040888963407ull; return static_cast<float>(static_cast<std::int32_t>(state >> 32)) * 0x1p-31f * 1.7f * scale; };
        if (type == TensorType::Q8_0)
        {
            std::vector<std::uint8_t> raw(count / 32 * sizeof(Q8_0Block));
            auto *block = reinterpret_cast<Q8_0Block *>(raw.data());
            for (std::size_t at = 0; at < count; at += 32, ++block)
            {
                block->d = static_cast<std::uint16_t>(0x0C00 + random() % 1024);
                for (int i = 0; i < 32; ++i)
                {
                    block->qs[i] = static_cast<std::int8_t>(static_cast<int>(random() % 255) - 127);
                    m.values[at + i] = deepseek4::math::halfToFloat(block->d) * static_cast<float>(block->qs[i]);
                }
            }
            if (grouped)
            {
                m.memory = std::make_shared<DeviceMemory>(raw.size());
                m.memory->upload(raw.data(), raw.size());
                m.grid.values = m.memory->data();
                return m;
            }
            m.source = std::make_shared<Q8_0Tensor>(dims, raw);
            m.prepared = std::make_shared<GpuPreparedGemm>(makeGpuPreparedGemm(m.source.get(), DeviceId::cuda(0), name));
            DeviceNativeQuantisedMatrixDesc d;
            if (!m.prepared->kernel->inspectPreparedNativeQuantisedMatrixDesc(d) || d.metadata_layout || d.mins) throw std::runtime_error("no plain Q8_0 planes");
            m.grid.values = d.payload;
            m.grid.scales = d.scales;
            return m;
        }
        if (type == TensorType::BF16)
        {
            std::vector<std::uint16_t> raw(count);
            for (std::size_t i = 0; i < count; ++i)
            {
                raw[i] = deepseek4::qat::encodeBF16(next());
                m.values[i] = deepseek4::qat::decodeBF16(raw[i]);
            }
            m.memory = std::make_shared<DeviceMemory>(count * 2);
            m.memory->upload(raw.data(), count * 2);
        }
        else
        {
            for (auto &v : m.values) v = next();
            m.memory = std::make_shared<DeviceMemory>(count * 4);
            m.memory->upload(m.values.data(), count * 4);
        }
        m.grid.values = m.memory->data();
        return m;
    }

    std::mt19937 random;
    cudaStream_t stream = nullptr;
    std::map<std::string, std::shared_ptr<DeviceMemory>> buffers;
};

/** @brief Random MXFP4 matrix whose sums depend on their order. */
inline std::shared_ptr<MXFP4Tensor> expertMatrix(std::mt19937 &random, int outputs, int inputs)
{
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(outputs) * static_cast<std::size_t>(inputs) / MXFP4Block::BLOCK_SIZE * sizeof(MXFP4Block));
    auto *const words = reinterpret_cast<std::uint32_t *>(raw.data());
    for (std::size_t i = 0; i < raw.size() / 4; ++i) words[i] = random();
    for (auto *block = reinterpret_cast<MXFP4Block *>(raw.data()), *end = block + raw.size() / sizeof(MXFP4Block); block != end; ++block)
        block->e = static_cast<std::uint8_t>(118 + random() % 4);
    return std::make_shared<MXFP4Tensor>(std::vector{static_cast<std::size_t>(outputs), static_cast<std::size_t>(inputs)}, raw);
}

/** @brief A placement table that holds every expert on this card. The experts share a few triples of matrices. */
template <class G> struct ExpertBank
{
    static constexpr int kTriples = 6;
    std::vector<std::shared_ptr<MXFP4Tensor>> sources; ///< Gate, Up and Down of every triple.
    std::vector<GpuPreparedGemm> prepared;
    DeviceMoELayerRuntime *runtime = nullptr;

    explicit ExpertBank(GridFixture &f)
    {
        std::vector<TensorBase *> views;
        for (int i = 0; i < kTriples; ++i)
            for (const auto &[outputs, inputs] : {std::pair{G::expertWidth, G::hidden}, {G::expertWidth, G::hidden}, {G::hidden, G::expertWidth}})
                views.push_back(sources.emplace_back(expertMatrix(f.random, outputs, inputs)).get());
        prepared = makeGpuPreparedGemmBatch(views, DeviceId::cuda(0), "dsv41.grid.experts");
        std::vector<DeviceNativeQuantisedMatrixDesc> descriptors(prepared.size());
        for (std::size_t i = 0; i < prepared.size(); ++i)
            if (!prepared[i].kernel->inspectPreparedNativeQuantisedMatrixDesc(descriptors[i])) throw std::runtime_error("no MXFP4 planes");
        std::vector<DeviceMoELayerRuntime> host(1);
        auto &table = host.front();
        table.active_epoch = table.banks[0].epoch = 1;
        table.expert_count = table.banks[0].expert_count = G::experts;
        table.top_k = table.prefill_route_capacity = G::routes;
        table.route_participant_ids = f.buffer<std::int32_t>("owners", G::routes);
        for (int e = 0; e < G::experts; ++e)
        {
            const auto *triple = descriptors.data() + 3 * (e % kTriples);
            table.banks[0].local_compute_mask[e] = table.banks[0].resident_participant_mask[e] = 1;
            table.banks[0].experts[e] = {.gate = triple[0], .up = triple[1], .down = triple[2], .logical_expert_id = e, .owner_participant = 0, .local_slot = e};
        }
        runtime = f.upload("runtime", host);
    }
};

/** @brief `|a - b| / |b|` over a whole vector. */
template <class A> double relativeError(const A *actual, const std::vector<double> &expected)
{
    double difference = 0, norm = 0;
    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        difference += (actual[i] - expected[i]) * (actual[i] - expected[i]);
        norm += expected[i] * expected[i];
    }
    return norm == 0 ? std::sqrt(difference) : std::sqrt(difference / norm);
}
/** @brief FP64 value of `rms(x) * gain`. */
inline std::vector<double> normalized(const std::vector<double> &x, const std::vector<float> &gain, double eps)
{
    double sum = 0;
    for (const double v : x) sum += v * v;
    const double inverse = 1 / std::sqrt(sum / static_cast<double>(x.size()) + eps);
    std::vector<double> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inverse * gain[i];
    return out;
}
/** @brief Rotate trailing channels in FP64 by the FP32 angle, as the official code does. */
inline void rotated(double *x, int dim, int ropeDim, const float *frequencies, int position, bool inverse)
{
    for (int pair = 0; pair < ropeDim / 2; ++pair)
    {
        const double angle = static_cast<double>(static_cast<float>(position) * frequencies[pair]), c = std::cos(angle), s = inverse ? -std::sin(angle) : std::sin(angle);
        double &a = x[dim - ropeDim + 2 * pair], &b = x[dim - ropeDim + 2 * pair + 1];
        const double u = a, v = b;
        a = u * c - v * s;
        b = u * s + v * c;
    }
}
/** @brief FP64 mixer from the same streams: read weights, write weights, stream mixing. */
struct MixerValues
{
    std::vector<double> pre, post, comb;
    MixerValues(const std::vector<float> &trunk, const std::vector<float> &weight, const std::vector<float> &scale, const std::vector<float> &base, double normEps, double hcEps,
                int iterations)
        : pre(4), post(4), comb(16)
    {
        const std::size_t width = trunk.size();
        double sum = 0, logits[24];
        for (const double v : trunk) sum += v * v;
        const double inverse = 1 / std::sqrt(sum / static_cast<double>(width) + normEps);
        for (std::size_t o = 0; o < 24; ++o)
        {
            double dot = 0;
            for (std::size_t k = 0; k < width; ++k) dot += static_cast<double>(trunk[k]) * weight[o * width + k];
            logits[o] = dot * inverse * scale[o < 4 ? 0 : o < 8 ? 1 : 2] + base[o];
        }
        const auto sigmoid = [](double v) { return 1 / (1 + std::exp(-v)); };
        for (int j = 0; j < 4; ++j) { pre[j] = sigmoid(logits[j]) + hcEps; post[j] = 2 * sigmoid(logits[4 + j]); }
        for (int j = 0; j < 4; ++j)
        {
            double total = 0;
            for (int k = 0; k < 4; ++k) total += std::exp(logits[8 + 4 * j + k]);
            for (int k = 0; k < 4; ++k) comb[4 * j + k] = std::exp(logits[8 + 4 * j + k]) / total + hcEps;
        }
        const auto scaleBy = [&](int stride, int step) {
            for (int a = 0; a < 4; ++a)
            {
                double total = hcEps;
                for (int b = 0; b < 4; ++b) total += comb[a * stride + b * step];
                for (int b = 0; b < 4; ++b) comb[a * stride + b * step] /= total;
            }
        };
        scaleBy(1, 4);
        for (int i = 1; i < iterations; ++i) { scaleBy(4, 1); scaleBy(1, 4); }
    }
};
} // namespace llaminar2::test::deepseek41
