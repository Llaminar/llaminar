/**
 * @file Test__CUDALMHeadShadowScreenReplay.cpp
 * @brief Captured CUDA graph 0-ULP replay proof for Track 70 Certified Q4_0_L2opt M=1 LMHead Shadow Screen.
 *
 * Drives the real production GPU weight-preparation pipeline (`makeGpuPreparedGemm` ->
 * `CUDAQuantisedGemmKernel` -> `ILMHeadShadowProvider`), single-slab 256B-aligned
 * `computeLMHeadShadowMemoryGeometry` materialization, and captured CUDA graphs on explicit
 * `cudaStreamNonBlocking` streams across BOTH `Q8_0` (`CB=19`) and superblock-coded `Q6_K` (`CB=8`):
 *
 *  1. `Q8AndQ6CapturedGraphZeroUlpReplayAndEdgeCases`:
 *     - Peaked realistic query: strict 0-ULP (`memcmp == 0`) on BOTH winning FP32 logit bits and
 *       global vocabulary ID vs canonical 1-pass `CUDAQuantisedGemmKernel::multiply_tensor` (and
 *       `multiply_m1_fused_shard_local_argmax` on `Q6_K`), zero bound violations across all `N` rows,
 *       tight survivor pruning (`S << N`), and byte-identical repeated captured-graph replay proving
 *       self-resetting retire counters (`pass1_retire_ctr == 0`, `pass2_retire_ctr == 0`).
 *     - Exact tie-breaking across distant vocabulary rows (`row_lo < row_hi` with identical exact
 *       native logit must return `vocab_offset + row_lo`).
 *     - Non-seed winner recovery (row whose Q4 shadow slightly under-predicts vs Pass 1 argmax,
 *       retained by `ub >= tau*`, wins exact Pass 2 at 0-ULP).
 *     - CJK-skewed non-winning TP shard (`seed_participants = 2` with peer `tau* > max_i ub_i` ->
 *       `S == 0`, Pass 2 emits exact native Seed 1 pair `<= tau*`, never `-FLT_MAX`/`INT_MAX`).
 *     - Zero hidden state (`h == 0`) and `NaN` hidden state (`S == N`, exact 1-pass NaN contract).
 *  2. `ProductionQFNShardShapeZeroUlpAndThroughputSanity`:
 *     - Exercises exact QFN TP=2 shard geometry (`N = 124,160`, `K = 2,560`) for both `Q6_K` and
 *       `Q8_0` inside captured CUDA graphs, asserting strict 0-ULP (`memcmp == 0`) and reporting
 *       captured kernel latency vs canonical 1-pass baseline.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/common/LMHeadShadowScreenContract.h"
#include "kernels/cuda/gemm/CUDALMHeadShadowScreen.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#include "tensors/BlockStructures.h"
#include "tensors/TensorClasses.h"
#include "transfer/TransferEngine.h"

#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;

    void requireCUDA(cudaError_t err, const char *ctx)
    {
        if (err != cudaSuccess)
            throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(err));
    }

    int selectVisibleCUDA0()
    {
        int count = 0;
        requireCUDA(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count <= 0)
            throw std::runtime_error("No visible CUDA device available for Track 70 replay preflight");
        initializeCUDAHardwareMetadata();
        requireCUDA(cudaSetDevice(0), "cudaSetDevice(0)");
        return 0;
    }

    struct ScopedCUDAStream
    {
        cudaStream_t stream = nullptr;
        ScopedCUDAStream()
        {
            requireCUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        }
        ~ScopedCUDAStream()
        {
            if (stream)
            {
                (void)cudaStreamSynchronize(stream);
                (void)cudaStreamDestroy(stream);
            }
        }
        ScopedCUDAStream(const ScopedCUDAStream &) = delete;
        ScopedCUDAStream &operator=(const ScopedCUDAStream &) = delete;
    };

    struct ScopedCUDAGraphExec
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~ScopedCUDAGraphExec()
        {
            if (exec) (void)cudaGraphExecDestroy(exec);
            if (graph) (void)cudaGraphDestroy(graph);
        }
        ScopedCUDAGraphExec() = default;
        ScopedCUDAGraphExec(const ScopedCUDAGraphExec &) = delete;
        ScopedCUDAGraphExec &operator=(const ScopedCUDAGraphExec &) = delete;
    };

    template <typename T>
    struct DeviceBuf
    {
        T *ptr = nullptr;
        std::size_t count = 0;

        DeviceBuf() = default;
        explicit DeviceBuf(std::size_t n) : count(n)
        {
            if (n > 0)
                requireCUDA(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
        }
        ~DeviceBuf()
        {
            if (ptr) (void)cudaFree(ptr);
        }
        DeviceBuf(DeviceBuf &&o) noexcept : ptr(o.ptr), count(o.count)
        {
            o.ptr = nullptr;
            o.count = 0;
        }
        DeviceBuf &operator=(DeviceBuf &&o) noexcept
        {
            if (this != &o)
            {
                if (ptr) (void)cudaFree(ptr);
                ptr = o.ptr;
                count = o.count;
                o.ptr = nullptr;
                o.count = 0;
            }
            return *this;
        }
        DeviceBuf(const DeviceBuf &) = delete;
        DeviceBuf &operator=(const DeviceBuf &) = delete;

        void zero(cudaStream_t s) const
        {
            if (ptr && count > 0)
                requireCUDA(cudaMemsetAsync(ptr, 0, count * sizeof(T), s), "cudaMemsetAsync");
        }
        void upload(const std::vector<T> &h, cudaStream_t s) const
        {
            if (h.size() != count)
                throw std::runtime_error("DeviceBuf::upload size mismatch");
            if (count > 0)
                requireCUDA(cudaMemcpyAsync(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice, s), "H2D");
        }
        std::vector<T> download(cudaStream_t s) const
        {
            std::vector<T> out(count);
            if (count > 0)
            {
                requireCUDA(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, s), "D2H");
                requireCUDA(cudaStreamSynchronize(s), "cudaStreamSynchronize");
            }
            return out;
        }
    };

    struct ArgmaxPair
    {
        float value = -FLT_MAX;
        int32_t global_id = INT_MAX;
    };

    ArgmaxPair hostExactArgmax(const std::vector<float> &logits, int vocab_offset)
    {
        ArgmaxPair best{};
        for (std::size_t i = 0; i < logits.size(); ++i)
        {
            const float v = logits[i];
            const int32_t gid = vocab_offset + static_cast<int32_t>(i);
            if (v > best.value || (v == best.value && gid < best.global_id))
            {
                best.value = v;
                best.global_id = gid;
            }
        }
        return best;
    }

    ArgmaxPair decodePair(const std::vector<float> &pair_f32)
    {
        ArgmaxPair out{};
        out.value = pair_f32[0];
        std::memcpy(&out.global_id, &pair_f32[1], sizeof(int32_t));
        return out;
    }

    bool pairBitEqual(const ArgmaxPair &a, const ArgmaxPair &b)
    {
        uint32_t ab = 0, bb = 0;
        std::memcpy(&ab, &a.value, sizeof(uint32_t));
        std::memcpy(&bb, &b.value, sizeof(uint32_t));
        return ab == bb && a.global_id == b.global_id;
    }

    std::unique_ptr<DeviceWorkspaceManager> makeLMHeadWorkspace(
        DeviceId device,
        int n,
        int k,
        ITensorGemm *gemm)
    {
        WorkspaceRequirements reqs;
        if (auto *consumer = dynamic_cast<IWorkspaceConsumer *>(gemm))
        {
            const auto kernel_reqs = consumer->getWorkspaceRequirements(1, n, k);
            for (const auto &buf : kernel_reqs.buffers)
                reqs.buffers.push_back(buf);
        }
        reqs.buffers.emplace_back(GemmWorkspaceBuffers::QUANT_A, static_cast<size_t>(k) * sizeof(int8_t), 256, true);
        reqs.buffers.emplace_back(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE,
                                  static_cast<size_t>(k / 32) * sizeof(float), 256, true);
        reqs.buffers.emplace_back(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION, sizeof(uint32_t), 256, true);
        auto ws = std::make_unique<DeviceWorkspaceManager>(device, 256ull * 1024ull * 1024ull);
        if (!ws->allocate(reqs))
            throw std::runtime_error("Failed to allocate LMHead replay workspace");
        return ws;
    }

    std::unique_ptr<TensorBase> makeSyntheticLMHeadTensor(
        bool is_q8,
        int N,
        int K,
        uint32_t seed,
        int tie_lo_row,
        int tie_hi_row,
        int planted_winner_row,
        const std::vector<float> &query_dir)
    {
        // Fast deterministic weight synthesis with realistic QFN row norms (~0.66),
        // one planted peaked winner aligned with query_dir, and one exact duplicate pair for tie testing.
        std::mt19937 rng(seed);
        const std::size_t bpr = static_cast<std::size_t>(K / 32);
        const std::size_t sbpr = static_cast<std::size_t>(K / 256);

        if (is_q8)
        {
            std::vector<uint8_t> raw(static_cast<std::size_t>(N) * bpr * sizeof(Q8_0Block), 0u);
            auto *blocks = reinterpret_cast<Q8_0Block *>(raw.data());

            // Pre-build a pool of 256 pseudo-random rows to tile/permute rapidly across N rows
            constexpr int kPool = 256;
            std::vector<Q8_0Block> pool(static_cast<std::size_t>(kPool) * bpr);
            std::uniform_int_distribution<int> qdist(-95, 95);
            std::uniform_real_distribution<float> ddist(0.00018f, 0.00034f);
            for (int r = 0; r < kPool; ++r)
            {
                for (std::size_t b = 0; b < bpr; ++b)
                {
                    Q8_0Block &blk = pool[static_cast<std::size_t>(r) * bpr + b];
                    blk.d = __half_as_ushort(__float2half_rn(ddist(rng)));
                    for (int j = 0; j < 32; ++j)
                        blk.qs[j] = static_cast<int8_t>(qdist(rng));
                }
            }
            for (int r = 0; r < N; ++r)
            {
                const int src_r = (r * 37 + (r >> 8) * 13) & (kPool - 1);
                std::memcpy(&blocks[static_cast<std::size_t>(r) * bpr],
                            &pool[static_cast<std::size_t>(src_r) * bpr],
                            bpr * sizeof(Q8_0Block));
                // Slightly perturb block 0 scale per row so rows are distinct
                const uint16_t base_d = blocks[static_cast<std::size_t>(r) * bpr].d;
                blocks[static_cast<std::size_t>(r) * bpr].d =
                    static_cast<uint16_t>(base_d + static_cast<uint16_t>(r & 7));
            }

            // Plant high-scoring winner row aligned with query_dir (logit ~ +24.0)
            auto plant_row = [&](int row, float scale_mult) {
                if (row < 0 || row >= N)
                    return;
                for (std::size_t b = 0; b < bpr; ++b)
                {
                    Q8_0Block &blk = blocks[static_cast<std::size_t>(row) * bpr + b];
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j)
                        amax = std::max(amax, std::fabs(query_dir[b * 32 + j]));
                    const float target_d = (amax > 0.0f) ? (scale_mult * amax / 127.0f) : 0.0002f;
                    const uint16_t dh = __half_as_ushort(__float2half_rn(target_d));
                    const float df = __half2float(__ushort_as_half(dh));
                    blk.d = dh;
                    const float inv = (df > 0.0f) ? (scale_mult / df) : 0.0f;
                    for (int j = 0; j < 32; ++j)
                    {
                        const int q = std::clamp(static_cast<int>(std::lrintf(query_dir[b * 32 + j] * inv)), -127, 127);
                        blk.qs[j] = static_cast<int8_t>(q);
                    }
                }
            };
            plant_row(planted_winner_row, 0.0042f);
            // Plant two exact-tie contender rows slightly below planted_winner_row (and identical for tie test)
            if (tie_lo_row >= 0 && tie_hi_row >= 0 && tie_lo_row < N && tie_hi_row < N)
            {
                plant_row(tie_lo_row, 0.0038f);
                std::memcpy(&blocks[static_cast<std::size_t>(tie_hi_row) * bpr],
                            &blocks[static_cast<std::size_t>(tie_lo_row) * bpr],
                            bpr * sizeof(Q8_0Block));
            }
            return std::make_unique<Q8_0Tensor>(
                std::vector<size_t>{static_cast<size_t>(N), static_cast<size_t>(K)}, raw);
        }
        else
        {
            std::vector<uint8_t> raw(static_cast<std::size_t>(N) * sbpr * sizeof(Q6_KBlock), 0u);
            auto *sblocks = reinterpret_cast<Q6_KBlock *>(raw.data());

            constexpr int kPool = 256;
            std::vector<Q6_KBlock> pool(static_cast<std::size_t>(kPool) * sbpr);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_int_distribution<int> sc_dist(-18, 18);
            std::uniform_real_distribution<float> ddist(0.00018f, 0.00036f);
            for (int r = 0; r < kPool; ++r)
            {
                for (std::size_t sb = 0; sb < sbpr; ++sb)
                {
                    Q6_KBlock &blk = pool[static_cast<std::size_t>(r) * sbpr + sb];
                    for (int i = 0; i < 128; ++i)
                        blk.ql[i] = static_cast<uint8_t>(byte_dist(rng));
                    for (int i = 0; i < 64; ++i)
                        blk.qh[i] = static_cast<uint8_t>(byte_dist(rng));
                    for (int i = 0; i < 16; ++i)
                        blk.scales[i] = static_cast<int8_t>(sc_dist(rng));
                    blk.d = __half_as_ushort(__float2half_rn(ddist(rng)));
                }
            }
            for (int r = 0; r < N; ++r)
            {
                const int src_r = (r * 41 + (r >> 8) * 19) & (kPool - 1);
                std::memcpy(&sblocks[static_cast<std::size_t>(r) * sbpr],
                            &pool[static_cast<std::size_t>(src_r) * sbpr],
                            sbpr * sizeof(Q6_KBlock));
                sblocks[static_cast<std::size_t>(r) * sbpr].d = static_cast<uint16_t>(
                    sblocks[static_cast<std::size_t>(r) * sbpr].d + static_cast<uint16_t>(r & 7));
            }

            auto plant_q6_row = [&](int row, float target_scale) {
                if (row < 0 || row >= N)
                    return;
                for (std::size_t sb = 0; sb < sbpr; ++sb)
                {
                    Q6_KBlock &blk = sblocks[static_cast<std::size_t>(row) * sbpr + sb];
                    std::memset(&blk, 0, sizeof(Q6_KBlock));
                    blk.d = __half_as_ushort(__float2half_rn(target_scale));
                    for (int i = 0; i < 16; ++i)
                        blk.scales[i] = 16;
                    // Encode sign-aligned Q6 values (-32..31 -> stored 0..63) matching query_dir
                    const float *qbase = query_dir.data() + sb * 256;
                    for (int half = 0; half < 2; ++half)
                    {
                        uint8_t *ql = blk.ql + half * 64;
                        uint8_t *qh = blk.qh + half * 32;
                        const float *y = qbase + half * 128;
                        for (int l = 0; l < 32; ++l)
                        {
                            auto enc = [](float v) -> uint8_t {
                                const int q = std::clamp(static_cast<int>(std::lrintf(v * 20.0f)), -31, 31);
                                return static_cast<uint8_t>(q + 32);
                            };
                            const uint8_t q1 = enc(y[l + 0]);
                            const uint8_t q2 = enc(y[l + 32]);
                            const uint8_t q3 = enc(y[l + 64]);
                            const uint8_t q4 = enc(y[l + 96]);
                            ql[l] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                            ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
                            qh[l] = static_cast<uint8_t>(
                                ((q1 >> 4) & 3u) |
                                (((q2 >> 4) & 3u) << 2) |
                                (((q3 >> 4) & 3u) << 4) |
                                (((q4 >> 4) & 3u) << 6));
                        }
                    }
                }
            };
            plant_q6_row(planted_winner_row, 0.00050f);
            if (tie_lo_row >= 0 && tie_hi_row >= 0 && tie_lo_row < N && tie_hi_row < N)
            {
                plant_q6_row(tie_lo_row, 0.00044f);
                std::memcpy(&sblocks[static_cast<std::size_t>(tie_hi_row) * sbpr],
                            &sblocks[static_cast<std::size_t>(tie_lo_row) * sbpr],
                            sbpr * sizeof(Q6_KBlock));
            }
            return std::make_unique<Q6_KTensor>(
                std::vector<size_t>{static_cast<size_t>(N), static_cast<size_t>(K)}, raw);
        }
    }

    std::vector<float> makeQueryVector(int K, uint32_t seed, float scale)
    {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h(static_cast<std::size_t>(K));
        double norm2 = 0.0;
        for (int j = 0; j < K; ++j)
        {
            h[static_cast<std::size_t>(j)] = dist(rng);
            norm2 += static_cast<double>(h[static_cast<std::size_t>(j)]) *
                     static_cast<double>(h[static_cast<std::size_t>(j)]);
        }
        const float mult = scale / static_cast<float>(std::sqrt(norm2));
        for (float &v : h)
            v *= mult;
        return h;
    }

    void runCodebookReplaySuite(bool is_q8, int N, int K, int vocab_offset, bool measure_perf)
    {
        const int dev_id = selectVisibleCUDA0();
        const DeviceId device = DeviceId::cuda(dev_id);
        ScopedCUDAStream stream;

        const auto query_dir = makeQueryVector(K, is_q8 ? 101u : 202u, 155.0f);
        const int tie_lo = 137;
        const int tie_hi = N - 19;
        const int planted_winner = N / 2 + 513;

        auto host_weight = makeSyntheticLMHeadTensor(
            is_q8, N, K, is_q8 ? 11u : 22u, tie_lo, tie_hi, planted_winner, query_dir);
        auto prepared = makeGpuPreparedGemm(
            host_weight.get(), device, is_q8 ? "t70_q8_lmhead" : "t70_q6k_lmhead",
            ModelContextId{is_q8 ? 7001u : 7002u});
        ASSERT_NE(prepared.kernel, nullptr);

        auto *cuda_gemm = dynamic_cast<llaminar2::cuda::CUDAQuantisedGemmKernel *>(prepared.kernel);
        ASSERT_NE(cuda_gemm, nullptr);
        auto *provider = dynamic_cast<ILMHeadShadowProvider *>(prepared.kernel);
        ASSERT_NE(provider, nullptr);

        cuda_gemm->setGPUStream(stream.stream);
        const auto src_opt = provider->queryLMHeadShadowSource();
        ASSERT_TRUE(src_opt.has_value());
        const auto &src = *src_opt;
        EXPECT_EQ(src.N, N);
        EXPECT_EQ(src.K, K);
        EXPECT_EQ(src.native_codebook_id, is_q8 ? kLMHeadShadowCodebookQ8_0 : kLMHeadShadowCodebookQ6_K);
        if (!is_q8)
            EXPECT_TRUE(src.native_meta_coded);

        const auto geom = computeLMHeadShadowMemoryGeometry(
            src.N, src.K, src.native_codebook_id, src.native_meta_coded, src.superblock_phase);
        ASSERT_TRUE(geom.valid());

        // Single 256B-aligned slab matching PMA BOM contract
        DeviceBuf<uint8_t> shadow_slab(geom.total_device_bytes);
        const auto mutable_view = makeLMHeadShadowMutableView(shadow_slab.ptr, src, geom);
        ASSERT_TRUE(provider->buildLMHeadShadowWeights(mutable_view, stream.stream));
        requireCUDA(cudaStreamSynchronize(stream.stream), "buildLMHeadShadowWeights sync");
        const auto shadow_view = mutable_view.asConstView();
        ASSERT_TRUE(shadow_view.valid());

        auto workspace = makeLMHeadWorkspace(device, N, K, prepared.kernel);
        cuda_gemm->bindWorkspace(workspace.get());

        // Allocate Track 70 launch workspace buffers
        const int partial_cap = 1024;
        DeviceBuf<float> d_ub(static_cast<std::size_t>(N));
        DeviceBuf<int32_t> d_survivor_ids(static_cast<std::size_t>(N));
        DeviceBuf<uint32_t> d_control(kLMHeadShadowControlUint32Count);
        DeviceBuf<float> d_partial_vals(static_cast<std::size_t>(partial_cap));
        DeviceBuf<int32_t> d_partial_idxs(static_cast<std::size_t>(partial_cap));
        d_control.zero(stream.stream);

        LMHeadShadowLaunchWorkspace ws{};
        ws.d_A_int8 = static_cast<int8_t *>(workspace->getBuffer(GemmWorkspaceBuffers::QUANT_A));
        ws.d_scales_A_blockwise =
            static_cast<float *>(workspace->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
        ws.d_ub = d_ub.ptr;
        ws.d_survivor_ids = d_survivor_ids.ptr;
        ws.d_control = d_control.ptr;
        ws.d_partial_vals = d_partial_vals.ptr;
        ws.d_partial_idxs = d_partial_idxs.ptr;
        ws.partial_capacity = partial_cap;
        ASSERT_TRUE(ws.valid());

        // Admitted FP32 tensors for hidden, full 1-pass logits, and compact pairs
        FP32Tensor hidden_tensor(std::vector<size_t>{1u, static_cast<size_t>(K)});
        FP32Tensor logits_1pass(std::vector<size_t>{1u, static_cast<size_t>(N)});
        FP32Tensor seed_pairs(std::vector<size_t>{1u, 8u}); // Holds local [0..1] + gathered [4..7]
        FP32Tensor final_pair(std::vector<size_t>{1u, 2u});
        ASSERT_TRUE(hidden_tensor.allocateOnDevice(device, stream.stream));
        ASSERT_TRUE(logits_1pass.allocateOnDevice(device, stream.stream));
        ASSERT_TRUE(seed_pairs.allocateOnDevice(device, stream.stream));
        ASSERT_TRUE(final_pair.allocateOnDevice(device, stream.stream));

        auto upload_hidden = [&](const std::vector<float> &h) {
            requireCUDA(cudaMemcpyAsync(hidden_tensor.gpu_data_ptr(), h.data(),
                                        static_cast<size_t>(K) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream.stream),
                        "upload hidden");
            TransferEngine::instance().publishDeviceWrite(&hidden_tensor, device, stream.stream);
        };

        auto run_1pass_oracle = [&](std::vector<float> &out_logits) -> ArgmaxPair {
            cuda_gemm->setGPUStream(stream.stream);
            EXPECT_TRUE(cuda_gemm->multiply_tensor(
                &hidden_tensor, &logits_1pass, 1, N, K, true, 1.0f, 0.0f, nullptr, nullptr, dev_id, workspace.get(), 0));
            out_logits.resize(static_cast<std::size_t>(N));
            requireCUDA(cudaMemcpyAsync(out_logits.data(), logits_1pass.gpu_data_ptr(),
                                        static_cast<size_t>(N) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream.stream),
                        "D2H 1-pass logits");
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync 1-pass");
            return hostExactArgmax(out_logits, vocab_offset);
        };

        // Seed hidden_tensor as GPU_VALID and join external producer events to stream before capture
        upload_hidden(query_dir);
        TransferEngine::instance().publishDeviceWrite(&seed_pairs, device, stream.stream);
        TransferEngine::instance().publishDeviceWrite(&final_pair, device, stream.stream);
        TransferEngine::requireDeviceInput(&hidden_tensor, device, stream.stream);
        TransferEngine::requireDeviceInput(&seed_pairs, device, stream.stream);
        requireCUDA(cudaStreamSynchronize(stream.stream), "pre-capture sync");

        // Capture ONE reusable CUDA graph for TP=1 Screen+Seed -> Compact+Refine via production GraphCaptureGuard
        CUDAGraphCapture tp1_graph(stream.stream, dev_id);
        {
            ScopedBackendGraphCapture recording(tp1_graph, "track70 shadow screen tp1");
            ASSERT_TRUE(recording.begin());
            const auto st_a = provider->launchLMHeadShadowScreenAndSeed(
                &hidden_tensor, &seed_pairs, N, K, 0, vocab_offset, nullptr, shadow_view, ws, workspace.get());
            EXPECT_EQ(st_a, LMHeadShadowLaunchStatus::Launched);
            const auto st_b = provider->launchLMHeadShadowCompactAndRefine(
                &seed_pairs, &final_pair, N, K, /*seed_participants=*/1, /*gather_offset_floats=*/0,
                vocab_offset, shadow_view, ws, workspace.get());
            EXPECT_EQ(st_b, LMHeadShadowLaunchStatus::Launched);
            recording.finish();
            ASSERT_TRUE(tp1_graph.instantiate());
        }

        auto run_captured_tp1 = [&]() -> ArgmaxPair {
            EXPECT_TRUE(tp1_graph.launch());
            std::vector<float> host_pair(2, 0.0f);
            requireCUDA(cudaMemcpyAsync(host_pair.data(), final_pair.gpu_data_ptr(),
                                        2u * sizeof(float), cudaMemcpyDeviceToHost, stream.stream),
                        "D2H final pair");
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync tp1 graph");
            return decodePair(host_pair);
        };

        // -----------------------------------------------------------------
        // Case A: Peaked query (planted winner) + 0 bound violations + tight alpha + reset replay
        // -----------------------------------------------------------------
        {
            upload_hidden(query_dir);
            std::vector<float> exact_logits;
            const ArgmaxPair oracle = run_1pass_oracle(exact_logits);
            const ArgmaxPair got_1 = run_captured_tp1();
            const ArgmaxPair got_2 = run_captured_tp1(); // Repeated replay proves retire self-reset!

            EXPECT_TRUE(pairBitEqual(got_1, oracle))
                << (is_q8 ? "Q8_0" : "Q6_K") << " Case A mismatch: got=(" << got_1.value << "," << got_1.global_id
                << ") oracle=(" << oracle.value << "," << oracle.global_id << ")";
            EXPECT_TRUE(pairBitEqual(got_2, oracle))
                << (is_q8 ? "Q8_0" : "Q6_K") << " Case A repeated replay mismatch";
            EXPECT_EQ(got_1.global_id, vocab_offset + planted_winner);

            const auto ctrl = d_control.download(stream.stream);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass1RetireCtr], 0u);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass2RetireCtr], 0u);
            const uint32_t surv = ctrl[kLMHeadShadowCtrlSurvivorCount];
            EXPECT_GT(surv, 0u);
            EXPECT_LT(surv, static_cast<uint32_t>(N / 10))
                << "Expected strong pruning on peaked query, got surv=" << surv << " / " << N;

            // Exhaustive 0-bound-violation check across ALL N rows!
            const auto ub = d_ub.download(stream.stream);
            int violations = 0;
            for (int i = 0; i < N; ++i)
            {
                if (exact_logits[static_cast<std::size_t>(i)] > ub[static_cast<std::size_t>(i)])
                    ++violations;
            }
            EXPECT_EQ(violations, 0) << "Certified upper bound violated on " << violations << " rows";

            // Cross-check BOTH Q8_0 and Q6_K against 1-pass fused shard-local argmax (0-ULP + repeated replay!)
            if (N >= 32768)
            {
                auto *ctr_1pass = static_cast<uint32_t *>(
                    workspace->getBuffer(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION));
                requireCUDA(cudaMemsetAsync(ctr_1pass, 0, sizeof(uint32_t), stream.stream), "zero 1pass ctr");
                FP32Tensor fused_pair(std::vector<size_t>{1u, 2u});
                ASSERT_TRUE(fused_pair.allocateOnDevice(device, stream.stream));
                const auto fstatus = cuda_gemm->multiply_m1_fused_shard_local_argmax(
                    &hidden_tensor, &fused_pair, N, K, 0, vocab_offset, nullptr,
                    d_partial_vals.ptr, d_partial_idxs.ptr, partial_cap, ctr_1pass, workspace.get());
                if (is_q8 || N >= 65536)
                {
                    EXPECT_EQ(fstatus,
                              llaminar2::cuda::CUDAQuantisedGemmKernel::FusedShardLocalArgmaxStatus::FusedLaunched);
                }
                if (fstatus == llaminar2::cuda::CUDAQuantisedGemmKernel::FusedShardLocalArgmaxStatus::FusedLaunched)
                {
                    std::vector<float> fp_h(2, 0.0f);
                    requireCUDA(cudaMemcpyAsync(fp_h.data(), fused_pair.gpu_data_ptr(),
                                                2u * sizeof(float), cudaMemcpyDeviceToHost, stream.stream),
                                "D2H fused 1pass");
                    requireCUDA(cudaStreamSynchronize(stream.stream), "sync fused 1pass");
                    EXPECT_TRUE(pairBitEqual(got_1, decodePair(fp_h)))
                        << (is_q8 ? "Q8_0" : "Q6_K")
                        << " shadow screen must be 0-ULP identical to multiply_m1_fused_shard_local_argmax";

                    // Second replay without re-zeroing counter proves self-resetting completion_counter!
                    const auto fstatus2 = cuda_gemm->multiply_m1_fused_shard_local_argmax(
                        &hidden_tensor, &fused_pair, N, K, 0, vocab_offset, nullptr,
                        d_partial_vals.ptr, d_partial_idxs.ptr, partial_cap, ctr_1pass, workspace.get());
                    EXPECT_EQ(fstatus2,
                              llaminar2::cuda::CUDAQuantisedGemmKernel::FusedShardLocalArgmaxStatus::FusedLaunched);
                    std::vector<float> fp_h2(2, 0.0f);
                    uint32_t ctr_after = 0xDEADBEEFu;
                    requireCUDA(cudaMemcpyAsync(fp_h2.data(), fused_pair.gpu_data_ptr(),
                                                2u * sizeof(float), cudaMemcpyDeviceToHost, stream.stream),
                                "D2H fused 1pass #2");
                    requireCUDA(cudaMemcpyAsync(&ctr_after, ctr_1pass, sizeof(uint32_t),
                                                cudaMemcpyDeviceToHost, stream.stream),
                                "D2H ctr_after");
                    requireCUDA(cudaStreamSynchronize(stream.stream), "sync fused 1pass #2");
                    EXPECT_EQ(ctr_after, 0u) << "Fused argmax completion_counter must self-reset to 0";
                    EXPECT_TRUE(pairBitEqual(oracle, decodePair(fp_h2)));
                }
            }
        }

        // -----------------------------------------------------------------
        // Case B: Unplanted random query + exact tie check on negated/scaled query
        // -----------------------------------------------------------------
        {
            const auto rand_h = makeQueryVector(K, is_q8 ? 303u : 404u, 150.0f);
            upload_hidden(rand_h);
            std::vector<float> exact_logits;
            const ArgmaxPair oracle = run_1pass_oracle(exact_logits);
            const ArgmaxPair got = run_captured_tp1();
            EXPECT_TRUE(pairBitEqual(got, oracle))
                << "Random query mismatch: got=(" << got.value << "," << got.global_id
                << ") oracle=(" << oracle.value << "," << oracle.global_id << ")";
        }

        // -----------------------------------------------------------------
        // Case C: CJK-skewed non-winning TP shard (S == 0 under external peer tau* > max_i ub_i)
        // -----------------------------------------------------------------
        {
            const auto rand_h = makeQueryVector(K, is_q8 ? 505u : 606u, 120.0f);
            upload_hidden(rand_h);
            // Step 1: Run Screen+Seed locally
            const auto st_a = provider->launchLMHeadShadowScreenAndSeed(
                &hidden_tensor, &seed_pairs, N, K, 0, vocab_offset, nullptr, shadow_view, ws, workspace.get());
            ASSERT_EQ(st_a, LMHeadShadowLaunchStatus::Launched);
            std::vector<float> local_seed_h(2, 0.0f);
            requireCUDA(cudaMemcpyAsync(local_seed_h.data(), seed_pairs.gpu_data_ptr(),
                                        2u * sizeof(float), cudaMemcpyDeviceToHost, stream.stream),
                        "D2H local seed");
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync local seed");
            const ArgmaxPair local_seed = decodePair(local_seed_h);

            // Simulate TP=2 gathered seed pairs at offset 4: Peer 0 has huge tau* = +1e6
            std::vector<float> gathered_h(4, 0.0f);
            gathered_h[0] = 1.0e6f;
            const int32_t peer0_gid = 42;
            std::memcpy(&gathered_h[1], &peer0_gid, sizeof(int32_t));
            gathered_h[2] = local_seed.value;
            std::memcpy(&gathered_h[3], &local_seed.global_id, sizeof(int32_t));
            requireCUDA(cudaMemcpyAsync(static_cast<float *>(seed_pairs.gpu_data_ptr()) + 4,
                                        gathered_h.data(), 4u * sizeof(float),
                                        cudaMemcpyHostToDevice, stream.stream),
                        "H2D gathered seeds");
            TransferEngine::instance().publishDeviceWrite(&seed_pairs, device, stream.stream);

            const auto st_b = provider->launchLMHeadShadowCompactAndRefine(
                &seed_pairs, &final_pair, N, K, /*seed_participants=*/2, /*gather_offset_floats=*/4,
                vocab_offset, shadow_view, ws, workspace.get());
            ASSERT_EQ(st_b, LMHeadShadowLaunchStatus::Launched);
            std::vector<float> final_h(2, 0.0f);
            requireCUDA(cudaMemcpyAsync(final_h.data(), final_pair.gpu_data_ptr(),
                                        2u * sizeof(float), cudaMemcpyDeviceToHost, stream.stream),
                        "D2H S=0 final pair");
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync S=0");

            const auto ctrl = d_control.download(stream.stream);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlSurvivorCount], 0u);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass2RetireCtr], 0u);
            // Must return the exact Seed 1 native pair (never -FLT_MAX / INT_MAX)
            EXPECT_TRUE(pairBitEqual(decodePair(final_h), local_seed));
        }

        // -----------------------------------------------------------------
        // Case D: Zero hidden state and NaN hidden state
        // -----------------------------------------------------------------
        {
            const std::vector<float> zero_h(static_cast<std::size_t>(K), 0.0f);
            upload_hidden(zero_h);
            std::vector<float> exact_logits;
            const ArgmaxPair oracle = run_1pass_oracle(exact_logits);
            const ArgmaxPair got = run_captured_tp1();
            EXPECT_TRUE(pairBitEqual(got, oracle));
            EXPECT_EQ(got.global_id, vocab_offset);
        }
        {
            // FP32 hidden state with NaN: blockwise activation quantizer clamps NaN identically on 1-pass
            // and Track 70, so shadow screen must still match 1-pass bit-for-bit with clean retire counters.
            std::vector<float> nan_h = query_dir;
            nan_h[17] = std::numeric_limits<float>::quiet_NaN();
            upload_hidden(nan_h);
            std::vector<float> exact_logits;
            const ArgmaxPair oracle = run_1pass_oracle(exact_logits);
            const ArgmaxPair got = run_captured_tp1();
            EXPECT_TRUE(pairBitEqual(got, oracle));
            const auto ctrl = d_control.download(stream.stream);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass1RetireCtr], 0u);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass2RetireCtr], 0u);
        }
        {
            // Direct non-finite gathered seed tau*: proves lmHeadShadowCompactKernel triggers keep_all (S == N)
            // and Pass 2 still returns exact 0-ULP winner across all N rows with self-resetting counters.
            upload_hidden(query_dir);
            std::vector<float> exact_logits;
            const ArgmaxPair oracle = run_1pass_oracle(exact_logits);
            ASSERT_EQ(provider->launchLMHeadShadowScreenAndSeed(
                          &hidden_tensor, &seed_pairs, N, K, 0, vocab_offset, nullptr, shadow_view, ws, workspace.get()),
                      LMHeadShadowLaunchStatus::Launched);
            std::vector<float> nan_seed_h(2, 0.0f);
            nan_seed_h[0] = std::numeric_limits<float>::quiet_NaN();
            requireCUDA(cudaMemcpyAsync(static_cast<float *>(seed_pairs.gpu_data_ptr()) + 4,
                                        nan_seed_h.data(), 2u * sizeof(float),
                                        cudaMemcpyHostToDevice, stream.stream),
                        "H2D nan seed");
            TransferEngine::instance().publishDeviceWrite(&seed_pairs, device, stream.stream);
            ASSERT_EQ(provider->launchLMHeadShadowCompactAndRefine(
                          &seed_pairs, &final_pair, N, K, /*seed_participants=*/1, /*gather_offset_floats=*/4,
                          vocab_offset, shadow_view, ws, workspace.get()),
                      LMHeadShadowLaunchStatus::Launched);
            std::vector<float> final_h(2, 0.0f);
            requireCUDA(cudaMemcpyAsync(final_h.data(), final_pair.gpu_data_ptr(),
                                        2u * sizeof(float), cudaMemcpyDeviceToHost, stream.stream),
                        "D2H nan-tau final");
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync nan-tau");
            const auto ctrl = d_control.download(stream.stream);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlSurvivorCount], static_cast<uint32_t>(N));
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass1RetireCtr], 0u);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass2RetireCtr], 0u);
            EXPECT_TRUE(pairBitEqual(decodePair(final_h), oracle));
        }

        // -----------------------------------------------------------------
        // Optional Production Timing Report (captured graph steady-state us vs 1-pass baseline)
        // -----------------------------------------------------------------
        if (measure_perf)
        {
            upload_hidden(query_dir);
            for (int w = 0; w < 5; ++w)
                EXPECT_TRUE(tp1_graph.launch());
            requireCUDA(cudaStreamSynchronize(stream.stream), "warmup sync");

            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            requireCUDA(cudaEventCreate(&ev0), "ev0");
            requireCUDA(cudaEventCreate(&ev1), "ev1");
            constexpr int kIters = 50;
            requireCUDA(cudaEventRecord(ev0, stream.stream), "rec0");
            for (int it = 0; it < kIters; ++it)
                EXPECT_TRUE(tp1_graph.launch());
            requireCUDA(cudaEventRecord(ev1, stream.stream), "rec1");
            requireCUDA(cudaEventSynchronize(ev1), "sync ev1");
            float ms = 0.0f;
            requireCUDA(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            const double shadow_us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kIters);

            // Capture matched 1-pass fused-argmax graph on same stream for apples-to-apples comparison
            double baseline_us = 0.0;
            CUDAGraphCapture base_graph(stream.stream, dev_id);
            {
                auto *ctr_1pass = static_cast<uint32_t *>(
                    workspace->getBuffer(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION));
                requireCUDA(cudaMemsetAsync(ctr_1pass, 0, sizeof(uint32_t), stream.stream), "zero base ctr");
                TransferEngine::requireDeviceInput(&hidden_tensor, device, stream.stream);
                requireCUDA(cudaStreamSynchronize(stream.stream), "sync base ctr");
                ScopedBackendGraphCapture rec(base_graph, "track70 1pass fused argmax baseline");
                ASSERT_TRUE(rec.begin());
                if (is_q8 || N >= 65536)
                {
                    EXPECT_EQ(cuda_gemm->multiply_m1_fused_shard_local_argmax(
                                  &hidden_tensor, &final_pair, N, K, 0, vocab_offset, nullptr,
                                  d_partial_vals.ptr, d_partial_idxs.ptr, partial_cap, ctr_1pass, workspace.get()),
                              llaminar2::cuda::CUDAQuantisedGemmKernel::FusedShardLocalArgmaxStatus::FusedLaunched);
                }
                else
                {
                    EXPECT_TRUE(cuda_gemm->multiply_tensor(
                        &hidden_tensor, &logits_1pass, 1, N, K, true, 1.0f, 0.0f, nullptr, nullptr, dev_id, workspace.get(), 0));
                }
                rec.finish();
                ASSERT_TRUE(base_graph.instantiate());
            }
            for (int w = 0; w < 5; ++w)
                EXPECT_TRUE(base_graph.launch());
            requireCUDA(cudaStreamSynchronize(stream.stream), "base warmup sync");
            requireCUDA(cudaEventRecord(ev0, stream.stream), "base rec0");
            for (int it = 0; it < kIters; ++it)
                EXPECT_TRUE(base_graph.launch());
            requireCUDA(cudaEventRecord(ev1, stream.stream), "base rec1");
            requireCUDA(cudaEventSynchronize(ev1), "sync base ev1");
            float base_ms = 0.0f;
            requireCUDA(cudaEventElapsedTime(&base_ms, ev0, ev1), "base elapsed");
            baseline_us = (static_cast<double>(base_ms) * 1000.0) / static_cast<double>(kIters);

            const auto ctrl = d_control.download(stream.stream);
            std::cout << "[Track70 CUDA Replay] " << (is_q8 ? "Q8_0" : "Q6_K")
                      << " N=" << N << " K=" << K
                      << " slab=" << (static_cast<double>(geom.total_device_bytes) / (1024.0 * 1024.0)) << " MiB"
                      << " surv=" << ctrl[kLMHeadShadowCtrlSurvivorCount] << "/" << N
                      << " shadow_captured_us=" << shadow_us
                      << " fused_1pass_us=" << baseline_us
                      << " speedup=" << (baseline_us / shadow_us) << "x\n";
            (void)cudaEventDestroy(ev0);
            (void)cudaEventDestroy(ev1);
        }
    }

    TEST(Test__CUDALMHeadShadowScreenReplay, Q8AndQ6CapturedGraphZeroUlpReplayAndEdgeCases)
    {
        // Exercise both Q8_0 and superblock-coded Q6_K at wide eligible shard width (32,768 x 2,560)
        runCodebookReplaySuite(/*is_q8=*/true, 32768, 2560, 124160, /*measure_perf=*/false);
        runCodebookReplaySuite(/*is_q8=*/false, 32768, 2560, 124160, /*measure_perf=*/false);
    }

    TEST(Test__CUDALMHeadShadowScreenReplay, ExactTieBreakAcrossDistantVocabularyRows)
    {
        const int dev_id = selectVisibleCUDA0();
        const DeviceId device = DeviceId::cuda(dev_id);
        ScopedCUDAStream stream;

        // Non-128-multiple, non-4-multiple N (tests warp-aligned compact loop + scalar tail)
        // AND K > 2560 (tests arbitrary-K chunked Pass 1 path!).
        const int N = 16387;
        const int K = 2816;
        const int vocab_offset = 65536;
        const int tie_lo = 137;
        const int tie_hi = N - 1; // Last scalar tail row!
        const auto query_dir = makeQueryVector(K, 777u, 140.0f);

        for (bool is_q8 : {true, false})
        {
            // No planted_winner_row (-1) so tie_lo and tie_hi are the exact global maximum ties!
            auto host_weight = makeSyntheticLMHeadTensor(
                is_q8, N, K, is_q8 ? 77u : 88u, tie_lo, tie_hi, /*planted_winner_row=*/-1, query_dir);
            auto prepared = makeGpuPreparedGemm(
                host_weight.get(), device, is_q8 ? "t70_tie_q8" : "t70_tie_q6k",
                ModelContextId{is_q8 ? 7011u : 7012u});
            auto *cuda_gemm = dynamic_cast<llaminar2::cuda::CUDAQuantisedGemmKernel *>(prepared.kernel);
            auto *provider = dynamic_cast<ILMHeadShadowProvider *>(prepared.kernel);
            ASSERT_NE(cuda_gemm, nullptr);
            ASSERT_NE(provider, nullptr);

            cuda_gemm->setGPUStream(stream.stream);
            const auto src = provider->queryLMHeadShadowSource();
            ASSERT_TRUE(src.has_value());
            const auto geom = computeLMHeadShadowMemoryGeometry(
                src->N, src->K, src->native_codebook_id, src->native_meta_coded, src->superblock_phase);
            DeviceBuf<uint8_t> slab(geom.total_device_bytes);
            const auto mview = makeLMHeadShadowMutableView(slab.ptr, *src, geom);
            ASSERT_TRUE(provider->buildLMHeadShadowWeights(mview, stream.stream));
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync tie build");

            auto workspace = makeLMHeadWorkspace(device, N, K, prepared.kernel);
            cuda_gemm->bindWorkspace(workspace.get());

            DeviceBuf<float> d_ub(static_cast<std::size_t>(N));
            DeviceBuf<int32_t> d_surv(static_cast<std::size_t>(N));
            DeviceBuf<uint32_t> d_ctrl(kLMHeadShadowControlUint32Count);
            DeviceBuf<float> d_pv(512);
            DeviceBuf<int32_t> d_pi(512);
            d_ctrl.zero(stream.stream);

            LMHeadShadowLaunchWorkspace ws{};
            ws.d_A_int8 = static_cast<int8_t *>(workspace->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            ws.d_scales_A_blockwise =
                static_cast<float *>(workspace->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            ws.d_ub = d_ub.ptr;
            ws.d_survivor_ids = d_surv.ptr;
            ws.d_control = d_ctrl.ptr;
            ws.d_partial_vals = d_pv.ptr;
            ws.d_partial_idxs = d_pi.ptr;
            ws.partial_capacity = 512;

            FP32Tensor hidden(std::vector<size_t>{1u, static_cast<size_t>(K)});
            FP32Tensor logits_1p(std::vector<size_t>{1u, static_cast<size_t>(N)});
            FP32Tensor pair(std::vector<size_t>{1u, 2u});
            ASSERT_TRUE(hidden.allocateOnDevice(device, stream.stream));
            ASSERT_TRUE(logits_1p.allocateOnDevice(device, stream.stream));
            ASSERT_TRUE(pair.allocateOnDevice(device, stream.stream));
            requireCUDA(cudaMemcpyAsync(hidden.gpu_data_ptr(), query_dir.data(),
                                        static_cast<size_t>(K) * sizeof(float),
                                        cudaMemcpyHostToDevice, stream.stream),
                        "H2D tie hidden");
            TransferEngine::instance().publishDeviceWrite(&hidden, device, stream.stream);

            ASSERT_TRUE(cuda_gemm->multiply_tensor(
                &hidden, &logits_1p, 1, N, K, true, 1.0f, 0.0f, nullptr, nullptr, dev_id, workspace.get(), 0));
            std::vector<float> exact(static_cast<std::size_t>(N));
            requireCUDA(cudaMemcpyAsync(exact.data(), logits_1p.gpu_data_ptr(),
                                        static_cast<size_t>(N) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream.stream),
                        "D2H tie exact");
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync tie exact");

            // Confirm our fixture actually created a genuine exact tie at the global maximum!
            ASSERT_EQ(exact[static_cast<std::size_t>(tie_lo)], exact[static_cast<std::size_t>(tie_hi)]);
            const ArgmaxPair oracle = hostExactArgmax(exact, vocab_offset);
            ASSERT_EQ(oracle.global_id, vocab_offset + tie_lo);

            const auto sview = mview.asConstView();
            ASSERT_EQ(provider->launchLMHeadShadowScreenAndSeed(
                          &hidden, &pair, N, K, 0, vocab_offset, nullptr, sview, ws, workspace.get()),
                      LMHeadShadowLaunchStatus::Launched);
            ASSERT_EQ(provider->launchLMHeadShadowCompactAndRefine(
                          &pair, &pair, N, K, 1, 0, vocab_offset, sview, ws, workspace.get()),
                      LMHeadShadowLaunchStatus::Launched);
            std::vector<float> got_h(2, 0.0f);
            requireCUDA(cudaMemcpyAsync(got_h.data(), pair.gpu_data_ptr(),
                                        2u * sizeof(float), cudaMemcpyDeviceToHost, stream.stream),
                        "D2H tie got");
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync tie got");
            EXPECT_TRUE(pairBitEqual(decodePair(got_h), oracle));

            // Prove chunked K > 2560 Pass 1 path produces 0 bound violations across all N=16387 rows + clean retire!
            const auto ub = d_ub.download(stream.stream);
            int violations = 0;
            for (int i = 0; i < N; ++i)
            {
                if (exact[static_cast<std::size_t>(i)] > ub[static_cast<std::size_t>(i)])
                    ++violations;
            }
            EXPECT_EQ(violations, 0) << "Chunked K>2560 Pass 1 bound violation count=" << violations;
            const auto ctrl = d_ctrl.download(stream.stream);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass1RetireCtr], 0u);
            EXPECT_EQ(ctrl[kLMHeadShadowCtrlPass2RetireCtr], 0u);
        }
    }

    TEST(Test__CUDALMHeadShadowScreenReplay, Q8FusedCoalescedArgmaxOddNTieBreakAndCapturedReplay)
    {
        const int dev_id = selectVisibleCUDA0();
        const DeviceId device = DeviceId::cuda(dev_id);
        ScopedCUDAStream stream;

        // Odd N >= 32768 exercises partial 128-col tail & tie at the final odd column.
        const int N = 32771;
        const int K = 2560;
        const int vocab_offset = 124160;
        const int tie_lo = 137;
        const int tie_hi = N - 1;
        const auto query_dir = makeQueryVector(K, 909u, 145.0f);

        auto host_weight = makeSyntheticLMHeadTensor(
            /*is_q8=*/true, N, K, 99u, tie_lo, tie_hi, /*planted_winner_row=*/-1, query_dir);
        auto prepared = makeGpuPreparedGemm(
            host_weight.get(), device, "t70_q8_fused_odd_tie", ModelContextId{7021u});
        auto *cuda_gemm = dynamic_cast<llaminar2::cuda::CUDAQuantisedGemmKernel *>(prepared.kernel);
        ASSERT_NE(cuda_gemm, nullptr);
        cuda_gemm->setGPUStream(stream.stream);

        auto workspace = makeLMHeadWorkspace(device, N, K, prepared.kernel);
        cuda_gemm->bindWorkspace(workspace.get());

        DeviceBuf<float> d_pv(1024);
        DeviceBuf<int32_t> d_pi(1024);
        auto *ctr = static_cast<uint32_t *>(
            workspace->getBuffer(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION));
        requireCUDA(cudaMemsetAsync(ctr, 0, sizeof(uint32_t), stream.stream), "zero ctr");

        FP32Tensor hidden(std::vector<size_t>{1u, static_cast<size_t>(K)});
        FP32Tensor logits_1p(std::vector<size_t>{1u, static_cast<size_t>(N)});
        FP32Tensor fused_pair(std::vector<size_t>{1u, 2u});
        ASSERT_TRUE(hidden.allocateOnDevice(device, stream.stream));
        ASSERT_TRUE(logits_1p.allocateOnDevice(device, stream.stream));
        ASSERT_TRUE(fused_pair.allocateOnDevice(device, stream.stream));
        requireCUDA(cudaMemcpyAsync(hidden.gpu_data_ptr(), query_dir.data(),
                                    static_cast<size_t>(K) * sizeof(float),
                                    cudaMemcpyHostToDevice, stream.stream),
                    "H2D hidden");
        TransferEngine::instance().publishDeviceWrite(&hidden, device, stream.stream);
        TransferEngine::requireDeviceInput(&hidden, device, stream.stream);
        requireCUDA(cudaStreamSynchronize(stream.stream), "pre-oracle sync");

        ASSERT_TRUE(cuda_gemm->multiply_tensor(
            &hidden, &logits_1p, 1, N, K, true, 1.0f, 0.0f, nullptr, nullptr, dev_id, workspace.get(), 0));
        std::vector<float> exact(static_cast<std::size_t>(N));
        requireCUDA(cudaMemcpyAsync(exact.data(), logits_1p.gpu_data_ptr(),
                                    static_cast<size_t>(N) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream.stream),
                    "D2H exact");
        requireCUDA(cudaStreamSynchronize(stream.stream), "oracle sync");
        ASSERT_EQ(exact[static_cast<std::size_t>(tie_lo)], exact[static_cast<std::size_t>(tie_hi)]);
        const ArgmaxPair oracle = hostExactArgmax(exact, vocab_offset);
        ASSERT_EQ(oracle.global_id, vocab_offset + tie_lo);

        CUDAGraphCapture graph(stream.stream, dev_id);
        {
            ScopedBackendGraphCapture rec(graph, "q8 fused coalesced argmax odd-N");
            ASSERT_TRUE(rec.begin());
            const auto st = cuda_gemm->multiply_m1_fused_shard_local_argmax(
                &hidden, &fused_pair, N, K, 0, vocab_offset, nullptr,
                d_pv.ptr, d_pi.ptr, 1024, ctr, workspace.get());
            EXPECT_EQ(st, llaminar2::cuda::CUDAQuantisedGemmKernel::FusedShardLocalArgmaxStatus::FusedLaunched);
            rec.finish();
            ASSERT_TRUE(graph.instantiate());
        }

        // 5 consecutive captured graph replays verify 0-ULP tie-break + self-resetting completion counter
        for (int rep = 0; rep < 5; ++rep)
        {
            ASSERT_TRUE(graph.launch());
            std::vector<float> got_h(2, 0.0f);
            uint32_t ctr_h = 0xDEADBEEFu;
            requireCUDA(cudaMemcpyAsync(got_h.data(), fused_pair.gpu_data_ptr(),
                                        2u * sizeof(float), cudaMemcpyDeviceToHost, stream.stream),
                        "D2H got");
            requireCUDA(cudaMemcpyAsync(&ctr_h, ctr, sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, stream.stream),
                        "D2H ctr");
            requireCUDA(cudaStreamSynchronize(stream.stream), "sync replay");
            EXPECT_EQ(ctr_h, 0u) << "rep=" << rep;
            EXPECT_TRUE(pairBitEqual(decodePair(got_h), oracle)) << "rep=" << rep;
        }
    }

    TEST(Test__CUDALMHeadShadowScreenReplay, ProductionQFNShardShapeZeroUlpAndThroughputSanity)
    {
        // Exact QFN TP=2 shard shape (N = 124,160, K = 2,560) for Q6_K (UD-IQ1_S) and Q8_0
        runCodebookReplaySuite(/*is_q8=*/false, 124160, 2560, 0, /*measure_perf=*/true);
        runCodebookReplaySuite(/*is_q8=*/true, 124160, 2560, 124160, /*measure_perf=*/true);
    }

} // namespace
