/**
 * @file RetainedCPUMegakernelStages.cpp
 * @brief Participant-local CPU single-OMP two-megakernel-per-layer stages for QFN.
 *
 * Implements three participant-local CPU megakernel stages contracted via
 * @ref lowerLocalMegakernelRegion during cold graph construction:
 *   1. @c RetainedCPUGDNStage: fuses HC write/norm/down/inject/up/read, GDN
 *      projections (QKV+Z+A+B with shared Q8_1 quantization), ShortConv1d,
 *      GDNRecurrence, GatedRMSNorm, and ssm_out into one @c OMP_LAYER_PARALLEL region.
 *   2. @c RetainedCPUQSAAttentionStage: fuses HC write/norm/down/inject/up/read,
 *      QKV + qsa_key + ranking-guarded qsa_query (with shared Q8_1 quantization),
 *      QGateSplit, Q/K RMSNorm, RoPE, QSA PrepareReplay, KV Append, QSA Indexer,
 *      SelectedAttention, optional CommitPartial, AttentionOutputGate, and Wo
 *      into one @c OMP_LAYER_PARALLEL region.
 *   3. @c RetainedCPUFFNStage: fuses HC write/norm/down/inject/up/read, MoE
 *      routing + router Q8_1 publication, Shared Expert FFN, and (on singleton
 *      CPU topologies without intervening collectives) Standalone Routed MoE +
 *      Shared Expert Gate into one @c OMP_LAYER_PARALLEL region.
 *
 * General across all 18 NativeQuantised codebooks, FP16/BF16/FP32 weights,
 * Scalar / AVX2 / AVX-512 runtime ISAs (`activeISALevel()`), and arbitrary CPU
 * TP/participant counts (zero hardcoded device counts or codebook mixes).
 */
#include "RetainedCPUMegakernelStages.h"
#include "RetainedCPUMoEHelpers.h"
#include "RetainedCPUPrefetchHook.h"

#include "collective/ITPContext.h"
#include "execution/compute_stages/ProjectionRowWorkBinding.h"
#include "execution/compute_stages/stages/AttentionOutputGateStage.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GDNProjectionStage.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/GatedRMSNormStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "execution/compute_stages/stages/QGateSplitStage.h"
#include "execution/compute_stages/stages/QKNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/compute_stages/stages/qwen4exp/QwenSparseAttentionStage.h"
#include "models/qwen4exp/Qwen4ExpCPUMegakernelWorkspace.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/IKVCache.h"
#include "kernels/KernelFactory.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/CPURetainedTeamBarrier.h"
#include "kernels/cpu/gdn/CPUGatedDeltaNet.h"
#include "kernels/cpu/gdn/CPUShortConvolution.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedScalarReference.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedTileConfig.h"
#include "kernels/cpu/gemm/CPUProjectionQ8Publication.h"
#include "kernels/cpu/gemm/CPUQ8ResidualCorrection.h"
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "kernels/cpu/moe/CPUMoEKernel.h"
#include "kernels/cpu/primitives/RMSNormPrimitives.h"
#include "kernels/cpu/primitives/RoPEPrimitives.h"
#include "kernels/cpu/primitives/SwiGLUPrimitives.h"
#include "kernels/cpu/primitives/VectorPrimitives.h"
#include "kernels/cpu/qwen4exp/CPUHCCompactInject.h"
#include "kernels/cpu/qwen4exp/CPUQwen4ExpSIMD.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseReplay.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "utils/CPUFeatures.h"
#include "utils/Logger.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2
{
namespace
{
    using cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using cpu::native_quantised::CPUNativeQuantisedPackedWeights;
    using cpu::native_quantised::FusedGemvDesc;
    using cpu::native_quantised::NativeQuantisedFusedRowsPlan;

    constexpr size_t kDefaultPartialScratchFloats = 262144u; ///< Fallback partial capacity only if no workspace is bound.

    struct CPUProjectionHandle;
    inline size_t maxPartialFloatsForHandle(const CPUProjectionHandle &h);

    constexpr int kMaxPrivateActivationFloats = 4096; ///< Stack cap for thread-private L1d M=1 activations (16 KiB).

    /** @brief Round `[0, k)` to binary16-RNE in FP32 into a thread-private buffer in staggered 64B order. */
    inline void staggeredRoundRowToFP16RNEPrivate(const float *src, float *local_dst, int k, ISALevel isa) noexcept
    {
        const int n_lines = k / 16, nt = std::max(1, omp_get_num_threads()), tid = omp_get_thread_num();
        const int start = (n_lines > 0) ? ((tid * n_lines) / nt) : 0;
        for (int step = 0; step < n_lines; ++step)
        {
            const int idx = (start + step < n_lines) ? (start + step) : (start + step - n_lines);
            gemm::round_fp32_to_fp16_rne_as_fp32_range(src, local_dst, idx * 16, idx * 16 + 16, isa);
        }
        if (n_lines * 16 < k)
            gemm::round_fp32_to_fp16_rne_as_fp32_range(src, local_dst, n_lines * 16, k, isa);
    }

    /** @brief Copy `[0, k)` FP32 activations into a thread-private buffer in staggered 64B order. */
    inline void staggeredCopyFloatsPrivate(const float *src, float *local_dst, int k) noexcept
    {
        const int n_lines = k / 16, nt = std::max(1, omp_get_num_threads()), tid = omp_get_thread_num();
        const int start = (n_lines > 0) ? ((tid * n_lines) / nt) : 0;
        for (int step = 0; step < n_lines; ++step)
        {
            const int off = ((start + step < n_lines) ? (start + step) : (start + step - n_lines)) * 16;
            std::memcpy(local_dst + off, src + off, 16u * sizeof(float));
        }
        if (n_lines * 16 < k)
            std::memcpy(local_dst + n_lines * 16, src + n_lines * 16, static_cast<size_t>(k - n_lines * 16) * sizeof(float));
    }

    inline void roundRowToFP16RNEInTeam(const float *src, float *dst, int k, ISALevel isa) noexcept
    {
        const int blocks = (k + 63) / 64;
#pragma omp for schedule(static) nowait
        for (int b = 0; b < blocks; ++b)
            gemm::round_fp32_to_fp16_rne_as_fp32_range(src, dst, b * 64, std::min(b * 64 + 64, k), isa);
        cpu::retainedTeamBarrier();
    }

    inline float dotFP32SerialFMA(const float *a, const float *b, int k) noexcept
    {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) acc = std::fma(a[kk], b[kk], acc);
        return acc;
    }

    inline void dotFP32SerialFMA_4rows(const float *a, const float *b0, const float *b1,
                                       const float *b2, const float *b3, int k, float *out) noexcept
    {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int kk = 0; kk < k; ++kk)
        {
            const float av = a[kk];
            acc0 = std::fma(av, b0[kk], acc0); acc1 = std::fma(av, b1[kk], acc1);
            acc2 = std::fma(av, b2[kk], acc2); acc3 = std::fma(av, b3[kk], acc3);
        }
        out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
    }

    inline float dotFP32xBF16SerialFMA(const float *a, const uint16_t *b, int k) noexcept
    {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) acc = std::fma(a[kk], simd::bf16_to_fp32(b[kk]), acc);
        return acc;
    }

    inline float dotFP32xFP16SerialFMA(const float *a, const uint16_t *b, int k) noexcept
    {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) acc = std::fma(a[kk], fp16_to_fp32(b[kk]), acc);
        return acc;
    }

    void require(bool condition, const char *message) { if (!condition) throw std::invalid_argument(message); }

    /** @brief Resolve raw host float pointer for a zero-or-nonzero byte-offset FP32 arena binding. */
    inline float *bindingFloatPtr(const Qwen4ExpFloatBinding &b) noexcept
    {
        return reinterpret_cast<float *>(
            static_cast<std::uint8_t *>(b.tensor->raw_mutable_data()) + b.byteOffset);
    }

    inline const float *bindingConstFloatPtr(const Qwen4ExpFloatBinding &b) noexcept
    {
        return reinterpret_cast<const float *>(
            static_cast<const std::uint8_t *>(b.tensor->raw_data()) + b.byteOffset);
    }

    inline std::int32_t *bindingIntPtr(const Qwen4ExpIntBinding &b) noexcept
    {
        return reinterpret_cast<std::int32_t *>(
            static_cast<std::uint8_t *>(b.tensor->raw_mutable_data()) + b.byteOffset);
    }

    inline const std::int32_t *bindingConstIntPtr(const Qwen4ExpIntBinding &b) noexcept
    {
        return reinterpret_cast<const std::int32_t *>(
            static_cast<const std::uint8_t *>(b.tensor->raw_data()) + b.byteOffset);
    }

    inline const std::int32_t *resolveIntInputPtr(const Qwen4ExpIntInput &input) noexcept
    {
        if (const auto *arena = std::get_if<Qwen4ExpIntBinding>(&input.value))
            return bindingConstIntPtr(*arena);
        return std::get<Qwen4ExpNativeIntInput>(input.value).data;
    }

    /** @brief Infer effective BLAS transpose_B matching GEMMStage::effectiveTransposeBForWeight. */
    inline bool effectiveFloatTransposeB(const TensorBase *weight, int n, int k, bool requested) noexcept
    {
        if (requested || !weight)
            return requested;
        const TensorType t = weight->native_type();
        if (t != TensorType::FP32 && t != TensorType::FP16 && t != TensorType::BF16)
            return requested;
        const auto &shape = weight->shape();
        if (shape.size() >= 2 && shape[0] == static_cast<size_t>(n) && shape[1] == static_cast<size_t>(k))
            return true;
        return requested;
    }

    /**
     * @brief Quantize a single FP32 activation row [k] into Q8_1Block[ceil(k/32)]
     *        in parallel across the caller's active OpenMP team.
     *
     * Uses the exact pair-block quantization order of `gemv_native_quantised`
     * so every produced Q8_1 block is bitwise identical to standalone GEMV.
     */
    inline void quantizeTwoRouterQ8Blocks(const float *src64, Q8_1Block &b0, Q8_1Block &b1, ISALevel isa) noexcept
    {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            cpu::gpu_aligned_expert_q8::quantizeTwoBlocks(src64, b0, b1);
            return;
        }
#endif
        (void)isa;
        cpu::gpu_aligned_expert_q8::quantizeBlock(src64, b0, 32);
        cpu::gpu_aligned_expert_q8::quantizeBlock(src64 + 32, b1, 32);
    }

    inline void quantizeRowToQ8InTeam(const float *src, Q8_1Block *dst, int k,
                                      CPUProjectionNumericalPolicy policy) noexcept
    {
        const int k_blocks = (k + static_cast<int>(Q8_1Block::BLOCK_SIZE) - 1) /
                             static_cast<int>(Q8_1Block::BLOCK_SIZE);
        if ((k % 64) == 0)
        {
            const int pairs = k_blocks / 2;
#pragma omp for schedule(static) nowait
            for (int p = 0; p < pairs; ++p)
            {
                const int kb = p * 2;
                cpu::native_quantised::quantizeTwoActivationBlocks(
                    src + static_cast<size_t>(kb) * 32u, dst[kb], dst[kb + 1], policy);
            }
            cpu::retainedTeamBarrier();
        }
        else
        {
#pragma omp for schedule(static) nowait
            for (int kb = 0; kb < k_blocks; ++kb)
            {
                const int off = kb * 32;
                cpu::native_quantised::quantizeActivationBlock(
                    src + off, dst[kb], std::min(32, k - off), policy);
            }
            cpu::retainedTeamBarrier();
        }
    }

    /**
     * @brief Execute 1..N NativeQuantised M=1 projections sharing one pre-quantized Q8_1 row
     *        inside an already-active OpenMP team across all 18 codebooks and Scalar/AVX2/AVX-512.
     * @return True when @p on_cols_written executed for all live columns of @p descs[on_cols_desc_idx].
     */
    inline bool runNativeQuantisedBundleInTeam(
        const Q8_1Block *input_q8,
        const FusedGemvDesc *descs,
        int num_descs,
        std::span<float> partials,
        bool already_private = false,
        bool reverse_tail = false,
        bool no_barrier = false,
        int on_cols_desc_idx = -1,
        void (*on_cols_written)(int col_begin, int col_end, void *ctx) = nullptr,
        void *on_cols_ctx = nullptr)
    {
        if (num_descs <= 0)
            return false;
        // Stage full-K Q8_1 activation rows (<= 192 blocks = 6.9 KiB, covering K <= 6144 including
        // 1xCPU ssm_out/wo) into thread-private L1d stack memory in staggered order so all workers
        // avoid Modified-state HitM snoop convoys right after quantization. Wide K-partitioned
        // projections (e.g. K=10240 -> 320 blocks) read only 64 blocks/worker so skip full copy.
        constexpr int kMaxLocalQ8Blocks = 192;
        alignas(64) Q8_1Block local_q8[kMaxLocalQ8Blocks];
        const Q8_1Block *active_q8 = input_q8;
        const int k_blocks = descs[0].packed ? descs[0].packed->blocks_per_row : 0;
        const int nt = omp_get_num_threads();
        if (!already_private && nt > 1 && k_blocks > 0 && k_blocks <= kMaxLocalQ8Blocks)
        {
            const int tid = omp_get_thread_num();
            const int start = (tid * k_blocks) / nt;
            for (int step = 0; step < k_blocks; ++step)
            {
                int idx = start + step;
                if (idx >= k_blocks)
                    idx -= k_blocks;
                local_q8[idx] = input_q8[idx];
            }
            active_q8 = local_q8;
        }
        const ISALevel isa = activeISALevel();
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            // For 1..8 symmetric Q8_0 full-K projections where 64-column chunks leave tail
            // imbalance across workers (e.g. ssm_out/wo 40 chunks -> 80 32-col half-chunks,
            // gdn_2_qkvz 128 -> 512 sub-chunks, qsa_2_qkv_key 104 -> 416), flatten into one
            // uniform static workshare directly (zero per-thread policy overhead).
            if (num_descs >= 1 && num_descs <= 8 && nt > 1)
            {
                const auto &cache = CPUExecutionGeometry::local().cache;
                bool all_direct_q8_subchunk = true;
                std::array<int, 8> chunk_ends{};
                std::array<int, 8> desc_k_tiles{};
                int total_chunks = 0;
                for (int p = 0; p < num_descs; ++p)
                {
                    const auto &d = descs[p];
                    if (!d.packed || !d.output || d.bias != nullptr || d.N <= 0 ||
                        d.packed->blocks_per_row != k_blocks ||
                        d.packed->codebook_id != native_quantised_formats::Q8_0.codebook_id ||
                        d.packed->is_superblock || d.packed->is_asymmetric ||
                        !d.packed->usesSignedInt8SingleScale())
                    {
                        all_direct_q8_subchunk = false;
                        break;
                    }
                    const int policy_n = d.policy_n > 0 ? d.policy_n : d.N;
                    const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                        d.packed->preparedFootprint(), d.packed->codebook_id,
                        d.packed->numerical_policy, policy_n, d.packed->K, nt, cache);
                    const int kt = cpu::native_quantised::nativeQuantisedUsesKPartitions(cfg.k_tiles)
                        ? cfg.k_tiles : 1;
                    // Only fold K-partitions in-register when total_chunks*4 already saturates
                    // all cores (e.g. ssm_out/wo N=2048 -> 32 chunks = 128 subchunks on 28 cores;
                    // avoids hurting skinny N<=256 projections that rely on K-parallelism).
                    if (kt > 1 && ((d.N + 63) / 64) * 4 < nt * 2)
                    {
                        all_direct_q8_subchunk = false;
                        break;
                    }
                    desc_k_tiles[static_cast<size_t>(p)] = kt;
                    total_chunks += (d.N + 63) / 64;
                    chunk_ends[static_cast<size_t>(p)] = total_chunks;
                }
                const bool any_k_partitioned = std::any_of(
                    desc_k_tiles.begin(), desc_k_tiles.begin() + num_descs,
                    [](int kt) { return kt > 1; });
                if (all_direct_q8_subchunk && total_chunks > 0 &&
                    (isa >= ISALevel::AVX512 ||
                     (total_chunks < 6 * nt && (any_k_partitioned || (total_chunks % nt) != 0))))
                {
                    bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    use_avx512 = (isa >= ISALevel::AVX512);
#endif
                    // Full-chunks-first + tail-subchunks static workshare: every worker runs
                    // floor(total_chunks/nt) aligned contiguous 64-col 4-ZMM chunks (eliminating
                    // strided chunk-boundary shredding on 32-chunk ssm_out/wo & 96-chunk qkvz),
                    // and only the trailing (total_chunks % nt) chunks are subchunked evenly.
                    const int tid = omp_get_thread_num();
                    const int nt_cur = std::max(1, omp_get_num_threads());
                    auto exec_subchunk_range = [&](int r_begin, int r_end, int next_range_chunk = -1) {
                    for (int task = r_begin; task < r_end;)
                    {
                        const int global_chunk = task / 4;
                        const int z = task % 4;
                        int p = 0;
                        while (p + 1 < num_descs && global_chunk >= chunk_ends[static_cast<size_t>(p)])
                            ++p;
                        const int prev_end = (p > 0) ? chunk_ends[static_cast<size_t>(p - 1)] : 0;
                        const int local_chunk = global_chunk - prev_end;
                        const auto &d = descs[p];
                        if (local_chunk * 64 + z * 16 >= d.N)
                        {
                            ++task;
                            continue;
                        }
                        const int kt_count = desc_k_tiles[static_cast<size_t>(p)];
                        const int bpt = (k_blocks + kt_count - 1) / kt_count;
                        const bool gpu_ordered =
                            d.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert;
                        const bool fire_cb = (p == on_cols_desc_idx && on_cols_written != nullptr);
                        if (use_avx512)
                        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            int desc_next_chunk =
                                (global_chunk + 1 < chunk_ends[static_cast<size_t>(p)] &&
                                 (global_chunk + 1) * 4 < r_end)
                                    ? (local_chunk + 1)
                                    : -1;
                            if (desc_next_chunk < 0 && next_range_chunk >= prev_end &&
                                next_range_chunk < chunk_ends[static_cast<size_t>(p)])
                                desc_next_chunk = next_range_chunk - prev_end;
                            const uint8_t *next_chunk_data = (desc_next_chunk >= 0)
                                ? (d.packed->interleavedBase() + d.packed->blockOffset(desc_next_chunk, 0))
                                : nullptr;
                            if (next_chunk_data == nullptr)
                            {
                                const int ngc = ((global_chunk + 1) * 4 < r_end)
                                    ? (global_chunk + 1)
                                    : next_range_chunk;
                                if (ngc >= 0 && ngc < total_chunks)
                                {
                                    int np = 0;
                                    while (np + 1 < num_descs && ngc >= chunk_ends[static_cast<size_t>(np)])
                                        ++np;
                                    const int nprev = (np > 0) ? chunk_ends[static_cast<size_t>(np - 1)] : 0;
                                    const auto *npk = descs[np].packed;
                                    next_chunk_data = npk->interleavedBase() + npk->blockOffset(ngc - nprev, 0);
                                }
                            }
                            if (z == 0 && task + 4 <= r_end && local_chunk * 64 + 64 <= d.N)
                            {
                                if (kt_count <= 1)
                                {
                                    cpu::native_quantised::gemv_native_quantised_avx512_chunk_non_nibble<false>(
                                        *d.packed, active_q8, d.output + local_chunk * 64,
                                        local_chunk, 0, k_blocks, false, 64, -1, next_chunk_data);
                                }
                                else
                                {
                                    cpu::native_quantised::gemvNonNibbleAVX512OrderedPartitions(
                                        *d.packed, active_q8, d.output + local_chunk * 64,
                                        local_chunk, k_blocks, kt_count, bpt, next_chunk_data);
                                }
                                if (fire_cb)
                                    on_cols_written(local_chunk * 64, local_chunk * 64 + 64, on_cols_ctx);
                                task += 4;
                                continue;
                            }
                            if ((z == 0 || z == 1) && task + 3 <= r_end && local_chunk * 64 + (z + 3) * 16 <= d.N)
                            {
                                if (kt_count <= 1)
                                {
                                    cpu::native_quantised::gemv_native_quantised_avx512_three_z_q8(
                                        *d.packed, active_q8, d.output + local_chunk * 64,
                                        local_chunk, z, 0, k_blocks, desc_next_chunk);
                                }
                                else
                                {
                                    alignas(64) float tmp[64];
                                    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps();
                                    for (int kt = 0; kt < kt_count; ++kt)
                                    {
                                        const int kb0 = kt * bpt;
                                        const int kb1 = std::min(kb0 + bpt, k_blocks);
                                        cpu::native_quantised::gemv_native_quantised_avx512_three_z_q8(
                                            *d.packed, active_q8, tmp, local_chunk, z, kb0, kb1);
                                        const __m512 v0 = _mm512_load_ps(tmp + z * 16);
                                        const __m512 v1 = _mm512_load_ps(tmp + z * 16 + 16);
                                        const __m512 v2 = _mm512_load_ps(tmp + z * 16 + 32);
                                        if (kt == 0) { s0 = v0; s1 = v1; s2 = v2; }
                                        else if (gpu_ordered)
                                        {
                                            s0 = cpu::native_quantised::addOrderedAVX512(s0, v0);
                                            s1 = cpu::native_quantised::addOrderedAVX512(s1, v1);
                                            s2 = cpu::native_quantised::addOrderedAVX512(s2, v2);
                                        }
                                        else
                                        {
                                            s0 = _mm512_add_ps(s0, v0);
                                            s1 = _mm512_add_ps(s1, v1);
                                            s2 = _mm512_add_ps(s2, v2);
                                        }
                                    }
                                    float *dst = d.output + local_chunk * 64 + z * 16;
                                    _mm512_storeu_ps(dst, s0);
                                    _mm512_storeu_ps(dst + 16, s1);
                                    _mm512_storeu_ps(dst + 32, s2);
                                }
                                if (fire_cb)
                                    on_cols_written(local_chunk * 64 + z * 16, local_chunk * 64 + (z + 3) * 16, on_cols_ctx);
                                task += 3;
                                continue;
                            }
                            if ((z == 0 || z == 2) && task + 2 <= r_end && local_chunk * 64 + (z + 2) * 16 <= d.N)
                            {
                                if (kt_count <= 1)
                                {
                                    cpu::native_quantised::gemv_native_quantised_avx512_halfchunk_q8(
                                        *d.packed, active_q8, d.output + local_chunk * 64,
                                        local_chunk, z / 2, 0, k_blocks, desc_next_chunk);
                                }
                                else
                                {
                                    alignas(64) float tmp[64];
                                    const int half = z / 2;
                                    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                                    for (int kt = 0; kt < kt_count; ++kt)
                                    {
                                        const int kb0 = kt * bpt;
                                        const int kb1 = std::min(kb0 + bpt, k_blocks);
                                        cpu::native_quantised::gemv_native_quantised_avx512_halfchunk_q8(
                                            *d.packed, active_q8, tmp, local_chunk, half, kb0, kb1);
                                        const __m512 v0 = _mm512_load_ps(tmp + half * 32);
                                        const __m512 v1 = _mm512_load_ps(tmp + half * 32 + 16);
                                        if (kt == 0) { s0 = v0; s1 = v1; }
                                        else if (gpu_ordered)
                                        {
                                            s0 = cpu::native_quantised::addOrderedAVX512(s0, v0);
                                            s1 = cpu::native_quantised::addOrderedAVX512(s1, v1);
                                        }
                                        else
                                        {
                                            s0 = _mm512_add_ps(s0, v0);
                                            s1 = _mm512_add_ps(s1, v1);
                                        }
                                    }
                                    float *dst = d.output + local_chunk * 64 + half * 32;
                                    _mm512_storeu_ps(dst, s0);
                                    _mm512_storeu_ps(dst + 16, s1);
                                }
                                if (fire_cb)
                                    on_cols_written(local_chunk * 64 + z * 16, local_chunk * 64 + (z + 2) * 16, on_cols_ctx);
                                task += 2;
                                continue;
                            }
                            if (kt_count <= 1)
                            {
                                cpu::native_quantised::gemv_native_quantised_avx512_subchunk_q8(
                                    *d.packed, active_q8, d.output + local_chunk * 64,
                                    local_chunk, z, 0, k_blocks, desc_next_chunk);
                            }
                            else
                            {
                                alignas(64) float tmp[64];
                                __m512 s0 = _mm512_setzero_ps();
                                for (int kt = 0; kt < kt_count; ++kt)
                                {
                                    const int kb0 = kt * bpt;
                                    const int kb1 = std::min(kb0 + bpt, k_blocks);
                                    cpu::native_quantised::gemv_native_quantised_avx512_subchunk_q8(
                                        *d.packed, active_q8, tmp, local_chunk, z, kb0, kb1);
                                    const __m512 v0 = _mm512_load_ps(tmp + z * 16);
                                    if (kt == 0) s0 = v0;
                                    else if (gpu_ordered) s0 = cpu::native_quantised::addOrderedAVX512(s0, v0);
                                    else s0 = _mm512_add_ps(s0, v0);
                                }
                                _mm512_storeu_ps(d.output + local_chunk * 64 + z * 16, s0);
                            }
                            if (fire_cb)
                                on_cols_written(local_chunk * 64 + z * 16, std::min(d.N, local_chunk * 64 + (z + 1) * 16), on_cols_ctx);
                            ++task;
                            continue;
#endif
                        }
                        else
                        {
                            if ((z == 0 || z == 2) && task + 2 <= r_end && local_chunk * 64 + (z + 2) * 16 <= d.N)
                            {
                                if (kt_count <= 1)
                                {
                                    cpu::native_quantised::gemv_avx2_halfchunk_q8(
                                        *d.packed, active_q8, d.output + local_chunk * 64,
                                        local_chunk, z / 2, 0, k_blocks);
                                }
                                else
                                {
                                    alignas(32) float tmp[64];
                                    const int half = z / 2;
                                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                                    for (int kt = 0; kt < kt_count; ++kt)
                                    {
                                        const int kb0 = kt * bpt;
                                        const int kb1 = std::min(kb0 + bpt, k_blocks);
                                        cpu::native_quantised::gemv_avx2_halfchunk_q8(
                                            *d.packed, active_q8, tmp, local_chunk, half, kb0, kb1);
                                        const __m256 v0 = _mm256_load_ps(tmp + half * 32);
                                        const __m256 v1 = _mm256_load_ps(tmp + half * 32 + 8);
                                        const __m256 v2 = _mm256_load_ps(tmp + half * 32 + 16);
                                        const __m256 v3 = _mm256_load_ps(tmp + half * 32 + 24);
                                        if (kt == 0) { a0 = v0; a1 = v1; a2 = v2; a3 = v3; }
                                        else if (gpu_ordered)
                                        {
                                            a0 = cpu::native_quantised::addOrderedAVX2(a0, v0);
                                            a1 = cpu::native_quantised::addOrderedAVX2(a1, v1);
                                            a2 = cpu::native_quantised::addOrderedAVX2(a2, v2);
                                            a3 = cpu::native_quantised::addOrderedAVX2(a3, v3);
                                        }
                                        else
                                        {
                                            a0 = _mm256_add_ps(a0, v0);
                                            a1 = _mm256_add_ps(a1, v1);
                                            a2 = _mm256_add_ps(a2, v2);
                                            a3 = _mm256_add_ps(a3, v3);
                                        }
                                    }
                                    float *dst = d.output + local_chunk * 64 + half * 32;
                                    _mm256_storeu_ps(dst, a0);
                                    _mm256_storeu_ps(dst + 8, a1);
                                    _mm256_storeu_ps(dst + 16, a2);
                                    _mm256_storeu_ps(dst + 24, a3);
                                }
                                if (fire_cb)
                                    on_cols_written(local_chunk * 64 + z * 16, local_chunk * 64 + (z + 2) * 16, on_cols_ctx);
                                task += 2;
                                continue;
                            }
                            if (kt_count <= 1)
                            {
                                cpu::native_quantised::gemv_avx2_subchunk_q8(
                                    *d.packed, active_q8, d.output + local_chunk * 64,
                                    local_chunk, z, 0, k_blocks);
                            }
                            else
                            {
                                alignas(32) float tmp[64];
                                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                for (int kt = 0; kt < kt_count; ++kt)
                                {
                                    const int kb0 = kt * bpt;
                                    const int kb1 = std::min(kb0 + bpt, k_blocks);
                                    cpu::native_quantised::gemv_avx2_subchunk_q8(
                                        *d.packed, active_q8, tmp, local_chunk, z, kb0, kb1);
                                    const __m256 v0 = _mm256_load_ps(tmp + z * 16);
                                    const __m256 v1 = _mm256_load_ps(tmp + z * 16 + 8);
                                    if (kt == 0) { a0 = v0; a1 = v1; }
                                    else if (gpu_ordered)
                                    {
                                        a0 = cpu::native_quantised::addOrderedAVX2(a0, v0);
                                        a1 = cpu::native_quantised::addOrderedAVX2(a1, v1);
                                    }
                                    else
                                    {
                                        a0 = _mm256_add_ps(a0, v0);
                                        a1 = _mm256_add_ps(a1, v1);
                                    }
                                }
                                float *dst = d.output + local_chunk * 64 + z * 16;
                                _mm256_storeu_ps(dst, a0);
                                _mm256_storeu_ps(dst + 8, a1);
                            }
                            if (fire_cb)
                                on_cols_written(local_chunk * 64 + z * 16, std::min(d.N, local_chunk * 64 + (z + 1) * 16), on_cols_ctx);
                            ++task;
                            continue;
                        }
                    }
                    };
                    const int full_per_thread = total_chunks / nt_cur;
                    const int rem_chunks = total_chunks - full_per_thread * nt_cur;
                    int t_begin = 0;
                    int t_end = 0;
                    if (rem_chunks > 0)
                    {
                        const int tail_off = full_per_thread * nt_cur * 4;
                        const int rem_sub = rem_chunks * 4;
                        const int t_base = rem_sub / nt_cur;
                        const int t_rem = rem_sub % nt_cur;
                        if (reverse_tail && t_rem > 0)
                        {
                            const int extra_start = nt_cur - t_rem;
                            t_begin = tail_off + tid * t_base + std::max(0, tid - extra_start);
                            t_end = t_begin + t_base + (tid >= extra_start ? 1 : 0);
                        }
                        else
                        {
                            t_begin = tail_off + tid * t_base + std::min(tid, t_rem);
                            t_end = t_begin + t_base + (tid < t_rem ? 1 : 0);
                        }
                    }
                    if (full_per_thread > 0)
                    {
                        const int f_begin = tid * full_per_thread * 4;
                        const int tail_hint_chunk = (t_begin < t_end) ? (t_begin / 4) : -1;
                        exec_subchunk_range(f_begin, f_begin + full_per_thread * 4, tail_hint_chunk);
                    }
                    if (t_begin < t_end)
                        exec_subchunk_range(t_begin, t_end, -1);
                    if (!no_barrier)
                        cpu::retainedTeamBarrier();
                    return (on_cols_desc_idx >= 0 && on_cols_desc_idx < num_descs && on_cols_written != nullptr);
                }
            }
            if (isa == ISALevel::AVX2 && num_descs >= 1 && num_descs <= 8 && nt > 1 &&
                cpu::native_quantised::gemv_native_quantised_bundle_avx2_contiguous_in_team(
                    active_q8, descs, num_descs, k_blocks, on_cols_desc_idx, on_cols_written, on_cols_ctx))
            {
                if (!no_barrier)
                    cpu::retainedTeamBarrier();
                return (on_cols_desc_idx >= 0 && on_cols_desc_idx < num_descs && on_cols_written != nullptr);
            }
            if (num_descs == 1 && descs[0].bias == nullptr &&
                (descs[0].policy_n == 0 || descs[0].policy_n == descs[0].N))
            {
                cpu::native_quantised::gemv_native_quantised_preq(
                    *descs[0].packed, active_q8, descs[0].output, partials);
                return false;
            }
            cpu::native_quantised::gemv_native_quantised_fused_preq(
                active_q8, descs, partials, num_descs);
            return false;
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (isa >= ISALevel::NEON)
        {
            if (num_descs == 1 && descs[0].bias == nullptr &&
                (descs[0].policy_n == 0 || descs[0].policy_n == descs[0].N))
            {
                cpu::native_quantised::gemv_native_quantised_preq(
                    *descs[0].packed, active_q8, descs[0].output, partials);
                return false;
            }
            cpu::native_quantised::gemv_native_quantised_fused_preq(
                active_q8, descs, partials, num_descs);
            return false;
        }
#else
        (void)isa;
#endif

        // Scalar ISA fallback: exact ordered K-partition scalar reference across all 18 codebooks.
        const int workers = std::max(1, omp_get_num_threads());
        const auto &cache = CPUExecutionGeometry::local().cache;
        for (int p = 0; p < num_descs; ++p)
        {
            const auto &d = descs[p];
            const auto &packed = *d.packed;
            const int p_k_blocks = packed.blocks_per_row;
            const int n_chunks = (d.N + 63) / 64;
            const int policy_n = d.policy_n > 0 ? d.policy_n : d.N;
            const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                packed.preparedFootprint(), packed.codebook_id,
                packed.numerical_policy, policy_n, packed.K, workers, cache);
            const int k_tiles = std::max(1, cfg.k_tiles);
            const int bpt = (p_k_blocks + k_tiles - 1) / k_tiles;
#pragma omp for schedule(static) nowait
            for (int chunk = 0; chunk < n_chunks; ++chunk)
            {
                const int col_start = chunk * 64;
                const int cols = std::min(64, d.N - col_start);
                cpu::native_quantised::gemvScalarOrderedPartitions(
                    packed, active_q8, d.output + col_start, chunk, p_k_blocks, k_tiles, bpt, cols);
                if (d.bias)
                {
                    for (int c = 0; c < cols; ++c)
                        d.output[col_start + c] += d.bias[col_start + c];
                }
            }
        }
        cpu::retainedTeamBarrier();
        return false;
    }

    /** @brief Prepared single M=1 CPU projection handle supporting NativeQuantised and FloatingPoint kernels. */
    struct CPUProjectionHandle
    {
        const TensorBase *weight = nullptr;
        ITensorGemm *engine = nullptr;
        CPUNativeQuantisedGemmKernel *native_engine = nullptr;
        const void *fp_weight_data = nullptr;
        TensorType fp_weight_type = TensorType::FP32;
        int n = 0;
        int k = 0;
        int policy_n = 0;
        bool transpose_b = false;
        QuantizedActivationOperandPrecision precision = QuantizedActivationOperandPrecision::SingleQ8;
        FloatingActivationOperandPrecision fp_operand_precision = FloatingActivationOperandPrecision::Native;

        void resolvePreparedFloatingView()
        {
            fp_weight_data = nullptr;
            fp_weight_type = weight ? weight->native_type() : TensorType::FP32;
            if (!native_engine && engine)
            {
                ContiguousFloatingPointWeightDescriptor desc{};
                if (engine->exportContiguousFloatingPointWeights(desc) && desc.valid())
                {
                    fp_weight_data = desc.data;
                    fp_weight_type = desc.type;
                }
            }
        }

        void bindFromGEMMParams(const GEMMStage::Params &p)
        {
            require(p.prepared_store && p.prepared_ref && p.B,
                    "CPU megakernel projection requires prepared weight reference");
            weight = dynamic_cast<const TensorBase *>(p.B);
            engine = p.prepared_store->gemmKernel(*p.prepared_ref);
            require(weight && engine, "CPU megakernel projection failed to resolve prepared engine");
            native_engine = dynamic_cast<CPUNativeQuantisedGemmKernel *>(engine);
            n = p.n;
            k = p.k;
            policy_n = 0;
            transpose_b = effectiveFloatTransposeB(weight, n, k, p.transpose_B);
            precision = p.quantized_operand_precision;
            fp_operand_precision = engine->floatingActivationOperandPrecision();
            resolvePreparedFloatingView();
        }

        void bindFromRef(const ITensor *w, PreparedWeightStore *store, const PreparedWeightRef &ref,
                         int out_n, int in_k, const std::optional<OriginalOutputSlice> &slice = std::nullopt,
                         QuantizedActivationOperandPrecision prec = QuantizedActivationOperandPrecision::SingleQ8)
        {
            require(store && w, "CPU megakernel projection requires prepared store and weight");
            weight = dynamic_cast<const TensorBase *>(w);
            engine = store->gemmKernel(ref);
            require(weight && engine, "CPU megakernel projection failed to resolve prepared engine");
            native_engine = dynamic_cast<CPUNativeQuantisedGemmKernel *>(engine);
            n = out_n;
            k = in_k;
            policy_n = slice ? slice->policyColumns() : 0;
            transpose_b = effectiveFloatTransposeB(weight, n, k, false);
            precision = prec;
            fp_operand_precision = engine->floatingActivationOperandPrecision();
            resolvePreparedFloatingView();
        }

        bool isSingleQ8Native() const noexcept
        {
            return native_engine != nullptr &&
                   precision == QuantizedActivationOperandPrecision::SingleQ8;
        }

        bool isTwoTermQ8Native() const noexcept
        {
            return native_engine != nullptr &&
                   precision == QuantizedActivationOperandPrecision::TwoTermQ8;
        }
    };

    inline size_t maxPartialFloatsForHandle(const CPUProjectionHandle &h)
    {
        if (!h.isSingleQ8Native())
            return 0;
        return cpu::native_quantised::nativeQuantisedProjectionPartialEnvelopeFloats(
            h.native_engine->packedWeights(), 1);
    }

    /**
     * @brief Nested-safe, zero-race, bit-exact M=1 floating-point GEMV inside an active OpenMP team.
     *
     * Operates directly on immutable prepared floating weight storage resolved at
     * graph construction time, eliminating concurrent `TensorBase::mutable_data()`
     * coherence-state writes, per-thread `dynamic_cast`s, and oneDNN contention while
     * preserving bit-for-bit equivalence with `FloatingPointGemmKernel::multiply_tensor`:
     *   - `FP16RNE` (`ssm_alpha/beta`, etc.): pre-rounds `input_ptr[K]` once into
     *     L1-hot `rounded_a[K]` and runs the exact 256-lane SIMD tree.
     *   - Native `FP32` / `BF16` / `FP16` (`hc_inject`, `qsa_key_proj`, etc.): exact
     *     serial-decode `std::fma` per output column matching `run_fp32*_skinny_matmul`.
     */
    inline bool runFloatGemvInTeam(
        const TensorBase *input_tensor,
        const float *input_ptr,
        const CPUProjectionHandle &proj,
        TensorBase *output_tensor,
        float *output_ptr,
        float *rounded_a,
        float *status_slot,
        DeviceWorkspaceManager *workspace,
        ISALevel isa,
        std::span<float> tile_partials = {})
    {
        const int N = proj.n;
        const int K = proj.k;
        if (proj.transpose_b && proj.fp_weight_data != nullptr)
        {
            if (proj.fp_operand_precision == FloatingActivationOperandPrecision::FP16RNE &&
                proj.fp_weight_type == TensorType::FP16 && (rounded_a != nullptr || K <= kMaxPrivateActivationFloats))
            {
                alignas(64) float local_a[kMaxPrivateActivationFloats];
                const float *act_ptr = rounded_a;
                if (K <= kMaxPrivateActivationFloats)
                {
                    staggeredRoundRowToFP16RNEPrivate(input_ptr, local_a, K, isa);
                    act_ptr = local_a;
                }
                else
                {
                    roundRowToFP16RNEInTeam(input_ptr, rounded_a, K, isa);
                }
#pragma omp for schedule(static)
                for (int col = 0; col < N; ++col)
                {
                    output_ptr[col] = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                        act_ptr, proj.fp_weight_data,
                        static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K, isa);
                }
                return true;
            }
            if (proj.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                proj.fp_operand_precision == FloatingActivationOperandPrecision::FP32)
            {
                if (proj.fp_weight_type == TensorType::FP32)
                {
                    const float *w = static_cast<const float *>(proj.fp_weight_data);
                    if (gemm::usesFixedTreeSkinnyFP32(N, K, proj.transpose_b))
                    {
                        const int total_tasks = N * gemm::kSkinnyFP32FixedKTiles;
                        constexpr size_t kStride = static_cast<size_t>(gemm::kSkinnyFP32PartialStrideFloats);
                        if (tile_partials.size() >= static_cast<size_t>(total_tasks) * kStride)
                        {
                            const int tile_k = K / gemm::kSkinnyFP32FixedKTiles;
#pragma omp for schedule(static)
                            for (int task = 0; task < total_tasks; ++task)
                            {
                                const int col = task / gemm::kSkinnyFP32FixedKTiles;
                                const int tile = task % gemm::kSkinnyFP32FixedKTiles;
                                tile_partials[static_cast<size_t>(task) * kStride] = gemm::dotFP32Fixed16LaneRange(
                                    input_ptr, w + static_cast<std::size_t>(col) * static_cast<std::size_t>(K),
                                    tile * tile_k, (tile + 1) * tile_k, isa);
                            }
                            // Only one thread folds the tiny N<=8 cache-line-padded partials;
                            // hc_inject output is consumed only after the megakernel team exits.
                            if (omp_get_thread_num() == 0)
                            {
                                for (int col = 0; col < N; ++col)
                                {
                                    const size_t base = static_cast<size_t>(col * gemm::kSkinnyFP32FixedKTiles);
                                    float acc = 0.0f;
                                    for (int tile = 0; tile < gemm::kSkinnyFP32FixedKTiles; ++tile)
                                        acc += tile_partials[(base + static_cast<size_t>(tile)) * kStride];
                                    output_ptr[col] = acc;
                                }
                            }
                            return true;
                        }
#pragma omp for schedule(static)
                        for (int col = 0; col < N; ++col)
                        {
                            output_ptr[col] = gemm::dotFP32FixedTreeComplete(
                                input_ptr, w + static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K, isa);
                        }
                        return true;
                    }
#pragma omp for schedule(static)
                    for (int col = 0; col < N; ++col)
                    {
                        output_ptr[col] = dotFP32SerialFMA(
                            input_ptr, w + static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K);
                    }
                    return true;
                }
                if (proj.fp_weight_type == TensorType::BF16 || proj.fp_weight_type == TensorType::FP16)
                {
                    auto runHalfGemv = [&]<TensorType WT>() noexcept {
                        alignas(64) float local_a[kMaxPrivateActivationFloats];
                        const float *act_ptr = input_ptr;
                        if (K <= kMaxPrivateActivationFloats)
                        {
                            staggeredCopyFloatsPrivate(input_ptr, local_a, K);
                            act_ptr = local_a;
                        }
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (isa >= ISALevel::AVX512 && (K % 256) == 0 && (N % 4) == 0)
                        {
                            const int n_quads = N / 4;
#pragma omp for schedule(static)
                            for (int q = 0; q < n_quads; ++q)
                            {
                                gemm::dot_gpu_aligned_expert_1x4_avx512<WT, false, false>(
                                    act_ptr, proj.fp_weight_data,
                                    static_cast<std::size_t>(q * 4) * static_cast<std::size_t>(K),
                                    K, output_ptr + q * 4);
                            }
                            return;
                        }
#endif
#if defined(__AVX2__)
                        if (isa >= ISALevel::AVX2 && (K % 256) == 0 && (N % 4) == 0)
                        {
                            const int n_quads = N / 4;
#pragma omp for schedule(static)
                            for (int q = 0; q < n_quads; ++q)
                            {
                                gemm::dot_gpu_aligned_expert_1x4_avx2<WT, false, false>(
                                    act_ptr, proj.fp_weight_data,
                                    static_cast<std::size_t>(q * 4) * static_cast<std::size_t>(K),
                                    K, output_ptr + q * 4);
                            }
                            return;
                        }
#endif
#pragma omp for schedule(static)
                        for (int col = 0; col < N; ++col)
                        {
                            output_ptr[col] = gemm::dot_gpu_aligned_expert_one_row<WT>(
                                act_ptr, proj.fp_weight_data,
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K, isa);
                        }
                    };
                    if (proj.fp_weight_type == TensorType::BF16)
                        runHalfGemv.template operator()<TensorType::BF16>();
                    else
                        runHalfGemv.template operator()<TensorType::FP16>();
                    return true;
                }
            }
        }
        // Safe serialized fallback for non-transposed or exotic floating engines (never 28 concurrent calls!).
        OMP_SINGLE_SERIALIZED([&]() {
            const bool ok_call = proj.engine->multiply_tensor(
                input_tensor, output_tensor, 1, N, K, proj.transpose_b,
                1.0f, 0.0f, nullptr, nullptr, -1, workspace);
            if (status_slot)
                *status_slot = ok_call ? 1.0f : -1.0f;
        });
        return !status_slot || *status_slot >= 0.0f;
    }

    /**
     * @brief Fuse two M=1 transposed floating projections sharing one input vector into
     *        a single OpenMP workshare with bit-exact parity across FP16RNE, FP32, BF16, and FP16.
     */
    inline bool runPairedFloatGemvInTeam(
        const float *input_ptr,
        const CPUProjectionHandle &p0,
        float *out0,
        const CPUProjectionHandle &p1,
        float *out1,
        float *rounded_a,
        ISALevel isa)
    {
        if (!p0.transpose_b || !p1.transpose_b || p0.k != p1.k ||
            !p0.fp_weight_data || !p1.fp_weight_data ||
            p0.fp_operand_precision != p1.fp_operand_precision ||
            p0.fp_weight_type != p1.fp_weight_type)
            return false;

        const int K = p0.k;
        const int N0 = p0.n;
        const int total_n = N0 + p1.n;

        if (p0.fp_operand_precision == FloatingActivationOperandPrecision::FP16RNE &&
            p0.fp_weight_type == TensorType::FP16 && (rounded_a != nullptr || K <= kMaxPrivateActivationFloats))
        {
            alignas(64) float local_a[kMaxPrivateActivationFloats];
            const float *act_ptr = rounded_a;
            if (K <= kMaxPrivateActivationFloats)
            {
                staggeredRoundRowToFP16RNEPrivate(input_ptr, local_a, K, isa);
                act_ptr = local_a;
            }
            else
            {
                roundRowToFP16RNEInTeam(input_ptr, rounded_a, K, isa);
            }
#pragma omp for schedule(static)
            for (int idx = 0; idx < total_n; ++idx)
            {
                if (idx < N0)
                {
                    out0[idx] = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                        act_ptr, p0.fp_weight_data,
                        static_cast<std::size_t>(idx) * static_cast<std::size_t>(K), K, isa);
                }
                else
                {
                    const int c = idx - N0;
                    out1[c] = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                        act_ptr, p1.fp_weight_data,
                        static_cast<std::size_t>(c) * static_cast<std::size_t>(K), K, isa);
                }
            }
            return true;
        }
        if (p0.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
            p0.fp_operand_precision == FloatingActivationOperandPrecision::FP32)
        {
            if (p0.fp_weight_type == TensorType::FP32)
            {
                const float *w0 = static_cast<const float *>(p0.fp_weight_data);
                const float *w1 = static_cast<const float *>(p1.fp_weight_data);
                const int tid = omp_get_thread_num();
                const int nt = std::max(1, omp_get_num_threads());
                const int base = total_n / nt;
                const int rem = total_n % nt;
                const int idx_begin = tid * base + std::min(tid, rem);
                const int idx_end = idx_begin + base + (tid < rem ? 1 : 0);
                int idx = idx_begin;
                while (idx < idx_end)
                {
                    if (idx + 4 <= idx_end && idx + 4 <= N0)
                    {
                        dotFP32SerialFMA_4rows(
                            input_ptr,
                            w0 + static_cast<std::size_t>(idx + 0) * static_cast<std::size_t>(K),
                            w0 + static_cast<std::size_t>(idx + 1) * static_cast<std::size_t>(K),
                            w0 + static_cast<std::size_t>(idx + 2) * static_cast<std::size_t>(K),
                            w0 + static_cast<std::size_t>(idx + 3) * static_cast<std::size_t>(K),
                            K, out0 + idx);
                        idx += 4;
                    }
                    else if (idx >= N0 && idx + 4 <= idx_end)
                    {
                        const int c = idx - N0;
                        dotFP32SerialFMA_4rows(
                            input_ptr,
                            w1 + static_cast<std::size_t>(c + 0) * static_cast<std::size_t>(K),
                            w1 + static_cast<std::size_t>(c + 1) * static_cast<std::size_t>(K),
                            w1 + static_cast<std::size_t>(c + 2) * static_cast<std::size_t>(K),
                            w1 + static_cast<std::size_t>(c + 3) * static_cast<std::size_t>(K),
                            K, out1 + c);
                        idx += 4;
                    }
                    else if (idx < N0)
                    {
                        out0[idx] = dotFP32SerialFMA(input_ptr, w0 + static_cast<std::size_t>(idx) * static_cast<std::size_t>(K), K);
                        ++idx;
                    }
                    else
                    {
                        const int c = idx - N0;
                        out1[c] = dotFP32SerialFMA(input_ptr, w1 + static_cast<std::size_t>(c) * static_cast<std::size_t>(K), K);
                        ++idx;
                    }
                }
                cpu::retainedTeamBarrier();
                return true;
            }
            if (p0.fp_weight_type == TensorType::BF16 || p0.fp_weight_type == TensorType::FP16)
            {
                auto runPairedHalf = [&]<TensorType WT>() noexcept {
                    alignas(64) float local_a[kMaxPrivateActivationFloats];
                    const float *act_ptr = input_ptr;
                    if (K <= kMaxPrivateActivationFloats)
                    {
                        staggeredCopyFloatsPrivate(input_ptr, local_a, K);
                        act_ptr = local_a;
                    }
                    auto runQuads = [&](auto &&quad_fn) noexcept {
                        const int tid = omp_get_thread_num();
                        const int nt = std::max(1, omp_get_num_threads());
                        const int base = total_n / nt;
                        const int rem = total_n % nt;
                        const int idx_begin = tid * base + std::min(tid, rem);
                        const int idx_end = idx_begin + base + (tid < rem ? 1 : 0);
                        int idx = idx_begin;
                        while (idx < idx_end)
                        {
                            if (idx + 4 <= idx_end && idx + 4 <= N0)
                            {
                                quad_fn(p0.fp_weight_data, idx, out0 + idx);
                                idx += 4;
                            }
                            else if (idx >= N0 && idx + 4 <= idx_end)
                            {
                                const int c = idx - N0;
                                quad_fn(p1.fp_weight_data, c, out1 + c);
                                idx += 4;
                            }
                            else if (idx < N0)
                            {
                                out0[idx] = gemm::dot_gpu_aligned_expert_one_row<WT>(
                                    act_ptr, p0.fp_weight_data, static_cast<std::size_t>(idx) * static_cast<std::size_t>(K), K, isa);
                                ++idx;
                            }
                            else
                            {
                                const int c = idx - N0;
                                out1[c] = gemm::dot_gpu_aligned_expert_one_row<WT>(
                                    act_ptr, p1.fp_weight_data, static_cast<std::size_t>(c) * static_cast<std::size_t>(K), K, isa);
                                ++idx;
                            }
                        }
                        cpu::retainedTeamBarrier();
                    };
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (isa >= ISALevel::AVX512 && (K % 256) == 0)
                    {
                        runQuads([&](const void *w, int row, float *dst) noexcept {
                            gemm::dot_gpu_aligned_expert_1x4_avx512<WT, false, false>(
                                act_ptr, w, static_cast<std::size_t>(row) * static_cast<std::size_t>(K), K, dst);
                        });
                        return;
                    }
#endif
#if defined(__AVX2__)
                    if (isa >= ISALevel::AVX2 && (K % 256) == 0)
                    {
                        runQuads([&](const void *w, int row, float *dst) noexcept {
                            gemm::dot_gpu_aligned_expert_1x4_avx2<WT, false, false>(
                                act_ptr, w, static_cast<std::size_t>(row) * static_cast<std::size_t>(K), K, dst);
                        });
                        return;
                    }
#endif
#pragma omp for schedule(static)
                    for (int idx = 0; idx < total_n; ++idx)
                    {
                        if (idx < N0)
                            out0[idx] = gemm::dot_gpu_aligned_expert_one_row<WT>(
                                act_ptr, p0.fp_weight_data, static_cast<std::size_t>(idx) * static_cast<std::size_t>(K), K, isa);
                        else
                        {
                            const int c = idx - N0;
                            out1[c] = gemm::dot_gpu_aligned_expert_one_row<WT>(
                                act_ptr, p1.fp_weight_data, static_cast<std::size_t>(c) * static_cast<std::size_t>(K), K, isa);
                        }
                    }
                };
                if (p0.fp_weight_type == TensorType::BF16)
                    runPairedHalf.template operator()<TensorType::BF16>();
                else
                    runPairedHalf.template operator()<TensorType::FP16>();
                return true;
            }
        }
        return false;
    }

    /** @brief Merge StageBufferContract, StageBufferRequirements, and WorkspaceRequirements from contracted nodes. */
    struct ContractedStageMetadata
    {
        StageBufferContract contract;
        StageBufferRequirements buffer_reqs;
        WorkspaceRequirements workspace_reqs;

        void absorb(const ComputeGraph &graph, const std::vector<std::string> &member_names)
        {
            std::unordered_set<BufferId> produced_inside;
            std::unordered_set<BufferId> seen_in;
            std::unordered_set<BufferId> seen_out;
            std::unordered_set<BufferId> seen_inout;
            std::unordered_set<const ITensor *> seen_weights;
            std::unordered_set<uint64_t> seen_prepared_ids;

            for (const auto &name : member_names)
            {
                const auto *node = graph.getNode(name);
                if (!node || !node->stage)
                    continue;
                const auto c = node->stage->bufferContract();
                for (const auto &b : c.inputs)
                {
                    if (!produced_inside.contains(b.id) && seen_in.insert(b.id).second)
                        contract.addInput(b.id);
                }
                for (const auto &b : c.inouts)
                {
                    if (!produced_inside.contains(b.id) && seen_inout.insert(b.id).second)
                        contract.addInOut(b.id);
                    produced_inside.insert(b.id);
                }
                for (const auto &b : c.outputs)
                {
                    produced_inside.insert(b.id);
                    if (seen_out.insert(b.id).second)
                        contract.addOutput(b.id);
                }
                for (auto *w : c.weight_tensors)
                {
                    if (w && seen_weights.insert(w).second)
                        contract.addWeight(w);
                }
                for (const auto &pw : c.prepared_weights)
                {
                    if (pw.ref.binding_id != 0 && seen_prepared_ids.insert(pw.ref.binding_id).second)
                        contract.addPreparedWeight(pw.source_tensor, pw.store, pw.ref);
                }
                if (const auto *ws = dynamic_cast<const IWorkspaceConsumer *>(node->stage.get()))
                    workspace_reqs.merge(ws->getWorkspaceRequirements(1, 0, 0));
            }
        }
    };

    /**
     * @brief Discovered participant-local CPU HyperConnection read region.
     *
     * Handles both fused TwoTermQ8 `hc_up` (with embedded `hc_residual_down`) and
     * unfused `down -> ResidualDown -> up` graphs, plus optional preceding
     * `ResidualWrite` and paired `write_projection` (`hc_inject`).
     */
    struct CPUHCRegionNodes
    {
        std::string previous_write;
        std::string branch_norm;
        std::string down;
        std::string read_activation; ///< Empty when hc_up owns hc_residual_down.
        std::string up;
        std::string read;
        std::string injection; ///< Empty when not safely absorbable or final read.

        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> write_op;
        std::optional<Qwen4ExpPrimitiveStage::BranchRMSNorm> norm_op;
        GEMMStage::Params down_params;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> activation_op;
        GEMMStage::Params up_params;
        std::optional<Qwen4ExpPrimitiveStage::ResidualRead> read_op;
        std::optional<GEMMStage::Params> inject_params;
    };

    bool discoverCPUHCRegion(const ComputeGraph &graph,
                             const std::string &read_name,
                             const std::string &previous_boundary,
                             CPUHCRegionNodes &out)
    {
        using Primitive = Qwen4ExpPrimitiveStage;
        const auto *read_node = graph.getNode(read_name);
        const auto *read_stage = read_node ? dynamic_cast<const Primitive *>(read_node->stage.get()) : nullptr;
        const auto *r = read_stage ? std::get_if<Primitive::ResidualRead>(&read_stage->getParams().operation) : nullptr;
        if (!r || read_stage->getParams().rows.capacity != 1 || read_stage->getParams().rows.liveRows.has_value())
            return false;

        const Primitive *norm_stage = nullptr;
        const GEMMStage *up_stage = nullptr;
        for (const auto &dep : read_node->dependencies)
        {
            const auto *node = graph.getNode(dep);
            if (!node || !node->stage)
                continue;
            if (const auto *prim = dynamic_cast<const Primitive *>(node->stage.get()))
            {
                if (const auto *n = std::get_if<Primitive::BranchRMSNorm>(&prim->getParams().operation))
                {
                    if (n->output.tensor == r->normalized.tensor && n->output.buffer == r->normalized.buffer)
                    {
                        if (norm_stage)
                            return false;
                        norm_stage = prim;
                        out.branch_norm = dep;
                    }
                }
            }
            if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get()))
            {
                if (gemm->getParams().C == r->gateLogits.tensor)
                {
                    if (up_stage)
                        return false;
                    up_stage = gemm;
                    out.up = dep;
                }
            }
        }
        if (!norm_stage || !up_stage)
            return false;

        const auto &norm_op = std::get<Primitive::BranchRMSNorm>(norm_stage->getParams().operation);
        if (norm_stage->getParams().rows.capacity != 1 || norm_stage->getParams().rows.liveRows.has_value() ||
            norm_op.diagnostic_input_publication != Primitive::DiagnosticInputPublication::None ||
            norm_op.input_role != Primitive::BranchNormInputRole::Ordinary)
            return false;

        // Locate down (either direct predecessor of up or via ResidualDown).
        const GEMMStage *down_stage = nullptr;
        const Primitive *act_stage = nullptr;
        const auto *up_node = graph.getNode(out.up);
        for (const auto &dep : up_node->dependencies)
        {
            const auto *node = graph.getNode(dep);
            if (!node || !node->stage)
                continue;
            if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get()))
            {
                if (gemm->getParams().C == up_stage->getParams().A)
                {
                    down_stage = gemm;
                    out.down = dep;
                }
            }
            else if (const auto *prim = dynamic_cast<const Primitive *>(node->stage.get()))
            {
                if (const auto *rd = std::get_if<Primitive::ResidualDown>(&prim->getParams().operation))
                {
                    if (rd->output.tensor == up_stage->getParams().A)
                    {
                        act_stage = prim;
                        out.read_activation = dep;
                        for (const auto &adep : node->dependencies)
                        {
                            const auto *anode = graph.getNode(adep);
                            if (const auto *dgemm = anode ? dynamic_cast<const GEMMStage *>(anode->stage.get()) : nullptr)
                            {
                                if (dgemm->getParams().C == rd->input.tensor)
                                {
                                    down_stage = dgemm;
                                    out.down = adep;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!down_stage)
            return false;

        const auto validPlainGEMM = [](const GEMMStage::Params &p) -> bool {
            return p.m == 1 && !p.needs_allreduce && p.output_range.empty() &&
                   !p.force_decode_equivalent_verifier_prefill && !p.request_rows &&
                   !p.projection_row_work && !p.hc_short_k_read && !p.gated_norm &&
                   !p.do_swiglu && !p.bias && !p.bias_tensor &&
                   p.alpha == 1.0f && p.beta == 0.0f &&
                   p.prepared_store && p.prepared_ref && p.prepared_store->contains(*p.prepared_ref);
        };
        if (!validPlainGEMM(down_stage->getParams()) || !validPlainGEMM(up_stage->getParams()))
            return false;

        // Optional paired injection projection sharing norm_op.output.
        for (const auto &name : graph.getExecutionOrder())
        {
            const auto *node = graph.getNode(name);
            const auto *p = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
            if (!p || p == down_stage || p == up_stage)
                continue;
            const auto &a = p->getParams();
            if (a.A == norm_op.output.tensor && a.n == 4 && a.k == 4 * norm_op.hidden &&
                validPlainGEMM(a) &&
                node->dependencies == std::vector<std::string>{out.branch_norm} &&
                name != graph.terminalNode())
            {
                if (!out.injection.empty())
                    return false;
                out.injection = name;
                out.inject_params = a;
            }
        }

        // Optional immediately preceding ResidualWrite whose sole consumer is branch_norm.
        if (!previous_boundary.empty())
        {
            const auto *bnode = graph.getNode(previous_boundary);
            const auto *bprim = bnode ? dynamic_cast<const Primitive *>(bnode->stage.get()) : nullptr;
            const auto *bwrite = bprim ? std::get_if<Primitive::ResidualWrite>(&bprim->getParams().operation) : nullptr;
            const auto *norm_node = graph.getNode(out.branch_norm);
            if (bwrite && norm_node &&
                bnode->device == read_node->device &&
                bprim->getParams().rows.capacity == 1 && !bprim->getParams().rows.liveRows.has_value() &&
                bwrite->hidden == norm_op.hidden &&
                bwrite->output.tensor == norm_op.input.tensor &&
                bwrite->output.buffer == norm_op.input.buffer &&
                bwrite->output.byteOffset == norm_op.input.byteOffset &&
                norm_node->dependencies == std::vector<std::string>{previous_boundary} &&
                graph.directConsumersOf(previous_boundary) == std::vector<std::string>{out.branch_norm})
            {
                out.previous_write = previous_boundary;
                out.write_op.emplace(*bwrite);
            }
        }

        out.read = read_name;
        out.norm_op.emplace(norm_op);
        out.down_params = down_stage->getParams();
        if (act_stage)
            out.activation_op.emplace(std::get<Primitive::ResidualDown>(act_stage->getParams().operation));
        out.up_params = up_stage->getParams();
        out.read_op.emplace(*r);
        return true;
    }

    /**
     * @brief Reusable CPU HyperConnection prefix executor operating inside an active OpenMP team.
     *
     * Fuses optional previous ResidualWrite + BranchRMSNorm, shares one Q8_1 quantization
     * of `normalized[4H]` across `hc_down` and `hc_inject` when both are SingleQ8 native,
     * runs TwoTermQ8 or SingleQ8 `hc_up`, and executes `ResidualRead` -> `mixed[H]`.
     */
    class CPUHCLocalPrefix final
    {
    public:
        CPUHCLocalPrefix(DeviceId device, const CPUHCRegionNodes &region, ITPContext *tp_ctx = nullptr)
            : write_op_(region.write_op),
              norm_op_(*region.norm_op),
              down_params_(region.down_params),
              act_op_(region.activation_op),
              up_params_(region.up_params),
              read_op_(*region.read_op),
              inject_params_(region.inject_params),
              tp_ctx_(tp_ctx),
              qwen4exp_kernels_(llaminar::v2::kernels::KernelFactory::createQwen4Exp(device))
        {
            require(qwen4exp_kernels_ != nullptr, "CPU HC local prefix requires CPU Qwen4Exp kernel bundle");
            down_.bindFromGEMMParams(down_params_);
            up_.bindFromGEMMParams(up_params_);
            if (inject_params_)
            {
                inject_.bindFromGEMMParams(*inject_params_);
                if (inject_.isSingleQ8Native() && inject_.n > 0 &&
                    inject_.n <= cpu::qwen4exp::CPUCompactQ8SmallN::kMaxCompactCols)
                {
                    compact_inject_.prepare(inject_.native_engine->packedWeights(), inject_.n);
                }
            }
            const size_t norm_q8_blocks = static_cast<size_t>((4 * norm_op_.hidden + 31) / 32);
            norm_q8_.resize(norm_q8_blocks);
            const size_t up_q8_blocks = static_cast<size_t>((up_.k + 31) / 32);
            up_primary_q8_.resize(up_q8_blocks);
            up_residual_q8_.resize(up_q8_blocks);
            if (up_.isTwoTermQ8Native() && up_params_.hc_residual_down)
            {
                cpu::native_quantised::validateCPUQ8ResidualSource(
                    up_.native_engine->packedWeights(), 1, up_.n, up_.k);
                up_two_term_validated_ = true;
            }
            if (tp_ctx_ && tp_ctx_->hasFastInTeamShmemAllgather())
            {
                tp_degree_ = tp_ctx_->degree();
                tp_rank_ = tp_ctx_->myIndex();
                const int down_chunks = down_.n / 64;
                tp_sharded_down_ =
                    down_.n > 0 && (down_.n % 64) == 0 && (down_chunks % tp_degree_) == 0;
                tp_sharded_up_ =
                    read_op_.hidden > 0 && (read_op_.hidden % (64 * tp_degree_)) == 0 &&
                    up_.n == 4 * read_op_.hidden;
                if (tp_sharded_down_)
                    local_hc_act_.resize(static_cast<size_t>(down_.n / tp_degree_));
                if (tp_sharded_up_)
                {
                    local_mixed_.resize(static_cast<size_t>(read_op_.hidden / tp_degree_));
                    local_up_gate_.resize(static_cast<size_t>(4 * (read_op_.hidden / tp_degree_)));
                }
            }
            if (!tp_sharded_up_ && up_.n == 4 * read_op_.hidden &&
                cpu::qwen4exp::canUseLinearFull4ZUp1xCPU(read_op_.hidden, CPUExecutionGeometry::local().cache.private_l2_bytes))
                local_up_gate_.resize(static_cast<size_t>(4 * read_op_.hidden));
        }

        void appendMemberNames(std::vector<std::string> &members, const CPUHCRegionNodes &r)
        {
            if (!r.previous_write.empty())
                members.push_back(r.previous_write);
            members.push_back(r.branch_norm);
            members.push_back(r.down);
            if (!r.read_activation.empty())
                members.push_back(r.read_activation);
            members.push_back(r.up);
            members.push_back(r.read);
            if (!r.injection.empty())
                members.push_back(r.injection);
        }

        /** @brief Host pointers resolved once on master thread before entering OMP_LAYER_PARALLEL. */
        struct ResolvedPointers
        {
            const float *write_residual = nullptr;
            const float *write_block = nullptr;
            const float *write_gate_logits = nullptr;
            float *write_output = nullptr;
            const float *norm_input = nullptr;
            const float *gain = nullptr;
            float *norm_output = nullptr;
            TensorBase *down_c_tensor = nullptr;
            float *down_out = nullptr;
            TensorBase *inject_c_tensor = nullptr;
            float *inject_out = nullptr;
            const float *act_input = nullptr;
            float *act_output = nullptr;
            const TensorBase *up_a_tensor = nullptr;
            TensorBase *up_c_tensor = nullptr;
            float *up_out = nullptr;
            float *activated_out = nullptr;
            const float *read_normalized = nullptr;
            const float *read_gate_logits = nullptr;
            float *read_output = nullptr;
        };

        ResolvedPointers resolvePointers() const
        {
            ResolvedPointers p{};
            if (write_op_)
            {
                p.write_residual = bindingConstFloatPtr(write_op_->residual);
                p.write_block = bindingConstFloatPtr(write_op_->block);
                p.write_gate_logits = bindingConstFloatPtr(write_op_->gateLogits);
                p.write_output = bindingFloatPtr(write_op_->output);
            }
            else
            {
                p.norm_input = bindingConstFloatPtr(norm_op_.input);
            }
            p.gain = norm_op_.gain.tensor->data();
            p.norm_output = bindingFloatPtr(norm_op_.output);
            p.down_c_tensor = dynamic_cast<TensorBase *>(down_params_.C);
            p.down_out = p.down_c_tensor->mutable_data();
            p.inject_c_tensor = inject_params_ ? dynamic_cast<TensorBase *>(inject_params_->C) : nullptr;
            p.inject_out = p.inject_c_tensor ? p.inject_c_tensor->mutable_data() : nullptr;
            if (act_op_)
            {
                p.act_input = bindingConstFloatPtr(act_op_->input);
                p.act_output = bindingFloatPtr(act_op_->output);
            }
            p.up_a_tensor = dynamic_cast<const TensorBase *>(up_params_.A);
            p.up_c_tensor = dynamic_cast<TensorBase *>(up_params_.C);
            p.up_out = p.up_c_tensor->mutable_data();
            p.activated_out = (up_.isTwoTermQ8Native() && up_params_.hc_residual_down)
                ? up_params_.hc_residual_down->activated->mutable_data()
                : nullptr;
            p.read_normalized = bindingConstFloatPtr(read_op_.normalized);
            p.read_gate_logits = bindingConstFloatPtr(read_op_.gateLogits);
            p.read_output = bindingFloatPtr(read_op_.output);
            return p;
        }

        /** @brief Thread-local optional post-ResidualRead quantization request fused into hc_up+read. */
        struct PostReadQuant
        {
            Q8_1Block *single_q8_dst = nullptr;
            CPUProjectionNumericalPolicy single_q8_policy = CPUProjectionNumericalPolicy::BackendNative;
            Q8_1Block *two_term_primary_dst = nullptr;
            Q8_1Block *two_term_residual_dst = nullptr;
            CPUProjectionNumericalPolicy two_term_policy = CPUProjectionNumericalPolicy::BackendNative;
            std::atomic<bool> *two_term_failed = nullptr;
            bool keep_mixed_cached = false;
            bool defer_remote_quant = false;
            int deferred_remote_blocks = 0;
            int deferred_local_blocks = 0;
            int deferred_tp_rank = 0;
            std::uint64_t deferred_local_blk32_mask = 0u;
            Q8_1Block *router_q8_dst = nullptr;
            bool fused_completed = false;
            bool two_term_completed = false;
        };

        /** @brief Cache `hc_down` prefetch task plan once per thread count on Thread 0. */
        void preparePrefetchPlan(int nt) noexcept
        {
            if (down_pf_plan_.nt == nt)
                return;
            if (down_.isSingleQ8Native())
            {
                down_pf_plan_ = cpu::qwen4exp::buildHCDownPrefetchPlan(
                    down_.native_engine->packedWeights(),
                    down_.policy_n > 0 ? down_.policy_n : down_.n,
                    tp_sharded_down_, tp_rank_, tp_degree_, nt);
            }
            else
            {
                down_pf_plan_ = {};
                down_pf_plan_.nt = nt;
            }
        }

        /**
         * @brief Preload worker `tid`'s upcoming immutable `hc_down` and `hc_up` weights into
         *        private L2 (plus Thread 0's slices into shared L3) during preceding MasterSingle.
         */
        void prefetchIdleDuringPredecessor(
            int tid,
            int nt,
            const std::atomic<std::uint64_t> &done_gen,
            std::uint64_t target_gen) const noexcept
        {
            const bool have_down = down_pf_plan_.valid && down_pf_plan_.nt == nt;
            if (have_down &&
                !cpu::qwen4exp::prefetchIdleWorkerHCDownTasksUntilDone(
                    down_pf_plan_, tid, nt, done_gen, target_gen))
            {
                return;
            }
            if (up_.isTwoTermQ8Native() && (tp_sharded_up_ || (read_op_.hidden % 64) == 0))
            {
                const int b_ch = read_op_.hidden / 64;
                const int l_ch = tp_sharded_up_ ? (b_ch / tp_degree_) : b_ch;
                const int c_off = tp_sharded_up_ ? (tp_rank_ * l_ch) : 0;
                (void)cpu::qwen4exp::prefetchIdleWorkerHCUpChunksUntilDone(
                    have_down ? down_pf_plan_ : cpu::qwen4exp::HCDownPrefetchPlan{},
                    up_.native_engine->packedWeights(),
                    b_ch, c_off, l_ch, tid, nt, done_gen, target_gen);
            }
        }

        /** @brief Run deferred single-core Q8_0 hc_inject (overlapped with downstream dynamic work). */
        void runDeferredQ8Inject(const ResolvedPointers &ptrs, ISALevel isa) const
        {
            if (!inject_params_ || !ptrs.inject_out)
                return;
            const auto &inj_packed = inject_.native_engine->packedWeights();
            const int inj_kb = inj_packed.blocks_per_row;
            const Q8_1Block *a_q8 = norm_q8_.data();
            if (compact_inject_.matches(inj_packed, inject_.n))
            {
                compact_inject_.execute(a_q8, ptrs.inject_out, isa);
                return;
            }
            bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            use_avx512 = (isa >= ISALevel::AVX512);
#endif
            const bool inj_q8_direct =
                inj_packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
                !inj_packed.is_superblock && !inj_packed.is_asymmetric &&
                inj_packed.usesSignedInt8SingleScale();
            if (use_avx512 && inject_.n <= 16 && inj_q8_direct)
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                alignas(64) float inj_tmp16[16];
                cpu::native_quantised::gemv_native_quantised_avx512_subchunk_q8(
                    inj_packed, a_q8, inj_tmp16, 0, 0, 0, inj_kb);
                std::memcpy(ptrs.inject_out, inj_tmp16, static_cast<size_t>(inject_.n) * sizeof(float));
                return;
#endif
            }
            alignas(64) float inj_tmp64[64];
            [[maybe_unused]] const bool inj_nibble = inj_packed.usesNibbleLUT();
            if (use_avx512)
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (inj_nibble)
                {
                    const __m512i inj_lut = cpu::native_quantised::build_decode_lut(inj_packed.codebook_id);
                    cpu::native_quantised::gemv_native_quantised_avx512_chunk_native(
                        inj_packed, a_q8, inj_tmp64, 0, 0, inj_kb, inj_lut);
                }
                else
                {
                    cpu::native_quantised::gemv_native_quantised_avx512_chunk_non_nibble(
                        inj_packed, a_q8, inj_tmp64, 0, 0, inj_kb);
                }
#endif
            }
            else if (isa >= ISALevel::AVX2)
            {
#if defined(__AVX2__)
                if (inj_nibble)
                {
                    const __m256i inj_lut = cpu::native_quantised::build_decode_lut_avx2_for_codebook(inj_packed.codebook_id);
                    cpu::native_quantised::gemv_avx2_chunk_native(
                        inj_packed, a_q8, inj_tmp64, 0, 0, inj_kb, inj_lut);
                }
                else
                {
                    cpu::native_quantised::gemv_avx2_chunk_non_nibble(
                        inj_packed, a_q8, inj_tmp64, 0, 0, inj_kb);
                }
#else
                cpu::native_quantised::gemvScalarOrderedPartitions(
                    inj_packed, a_q8, inj_tmp64, 0, inj_kb, 1, inj_kb, inject_.n);
#endif
            }
            else
            {
                cpu::native_quantised::gemvScalarOrderedPartitions(
                    inj_packed, a_q8, inj_tmp64, 0, inj_kb, 1, inj_kb, inject_.n);
            }
            std::memcpy(ptrs.inject_out, inj_tmp64, static_cast<size_t>(inject_.n) * sizeof(float));
        }

        /** @brief Run the entire HC read prefix inside the caller's already-active OpenMP team. */
        bool executeInTeam(const ResolvedPointers &ptrs, std::span<float> partials,
                           float *rounded_a, DeviceWorkspaceManager *workspace, ISALevel isa,
                           std::array<std::chrono::steady_clock::time_point, 5> *hc_ts = nullptr,
                           PostReadQuant *post_quant = nullptr,
                           bool *defer_q8_inject_out = nullptr,
                           void (*idle_post_up_prefetch)(int tid, int nt, void *ctx) = nullptr,
                           void *idle_post_up_ctx = nullptr)
        {
            if (defer_q8_inject_out)
                *defer_q8_inject_out = false;
            auto hmark = [&](size_t i) noexcept {
                if (hc_ts && omp_get_thread_num() == 0)
                    (*hc_ts)[i] = std::chrono::steady_clock::now();
            };
            hmark(0);
            const float *norm_ptr = ptrs.norm_output;
            float *down_out = ptrs.down_out;
            float *inject_out = ptrs.inject_out;
            float *up_out = ptrs.up_out;

            const bool share_norm_q8 =
                down_.isSingleQ8Native() && inject_params_ && inject_.isSingleQ8Native() &&
                down_.native_engine->packedWeights().numerical_policy ==
                    inject_.native_engine->packedWeights().numerical_policy;
            const bool fuse_norm_q8 =
                down_.isSingleQ8Native() && (norm_op_.hidden % 64) == 0 &&
                (!inject_params_ || !inject_.isSingleQ8Native() || share_norm_q8);

            if (omp_get_thread_num() == 0)
            {
                fused_hc_failed_.store(false, std::memory_order_relaxed);
                hc_q8_epoch_.store(
                    hc_q8_epoch_.load(std::memory_order_relaxed) + 4u,
                    std::memory_order_relaxed);
                if (post_quant && post_quant->two_term_failed)
                    post_quant->two_term_failed->store(false, std::memory_order_relaxed);
            }
            // 1. Optional fused ResidualWrite + BranchRMSNorm [+ norm_q8_ quantization in L1d]
            if (fuse_norm_q8)
            {
                const int hidden = norm_op_.hidden;
                const int pairs_per_branch = hidden / 64;
                const int blocks_per_branch = hidden / 32;
                const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
                const auto q8_policy = down_.native_engine->packedWeights().numerical_policy;
                const int norm_tid = omp_get_thread_num();
                const int norm_nt = omp_get_num_threads();
                const bool want_hc_down_pf = (norm_nt > 4 && down_.n <= 512);
                const bool have_cached_plan = down_pf_plan_.valid && down_pf_plan_.nt == norm_nt;
                const auto self_down_pf = (want_hc_down_pf && norm_tid < 4)
                    ? (have_cached_plan
                           ? down_pf_plan_.sliceForTask(norm_tid)
                           : cpu::qwen4exp::computeHCDownPrefetchSlice(
                                 down_.native_engine->packedWeights(),
                                 down_.policy_n > 0 ? down_.policy_n : down_.n,
                                 tp_sharded_down_, tp_rank_, tp_degree_, norm_tid, norm_nt))
                    : cpu::qwen4exp::HCDownPrefetchSlice{};
#pragma omp for schedule(static) nowait
                for (int branch = 0; branch < 4; ++branch)
                {
                    if (self_down_pf.valid)
                        cpu::qwen4exp::prefetchHCDownBlockL2(self_down_pf, 0);
                    const size_t base = static_cast<size_t>(branch) * static_cast<size_t>(hidden);
                    float *norm_dst = ptrs.norm_output + base;
                    if (write_op_)
                    {
                        const float gate =
                            2.0f * (1.0f / (1.0f + std::exp(-(ptrs.write_gate_logits[branch] * 0.25f))));
                        qwen4exp::cpu_detail::residualWriteAndNormalizeBranch(
                            hidden, norm_op_.epsilon, gate,
                            ptrs.write_residual + base, ptrs.write_block,
                            ptrs.gain + base, ptrs.write_output + base,
                            norm_dst, vectorWidth);
                    }
                    else
                    {
                        qwen4exp::cpu_detail::normalizeBranch(
                            hidden, norm_op_.epsilon, ptrs.norm_input + base,
                            ptrs.gain + base, norm_dst, vectorWidth);
                    }
                    const int kb_base = branch * blocks_per_branch;
                    for (int p = 0; p < pairs_per_branch; ++p)
                    {
                        if (self_down_pf.valid && (p % 5) == 0)
                        {
                            const int pf_k = 1 + p / 5;
                            if (pf_k < 6)
                                cpu::qwen4exp::prefetchHCDownBlockL2(self_down_pf, pf_k);
                        }
                        const int kb = kb_base + p * 2;
                        cpu::native_quantised::quantizeTwoActivationBlocks(
                            norm_dst + p * 64,
                            norm_q8_[static_cast<size_t>(kb)],
                            norm_q8_[static_cast<size_t>(kb + 1)],
                            q8_policy);
                    }
                }
                if (want_hc_down_pf && norm_tid >= 4)
                {
                    const auto idle_pf = have_cached_plan
                        ? down_pf_plan_.sliceForTask(norm_tid)
                        : cpu::qwen4exp::computeHCDownPrefetchSlice(
                              down_.native_engine->packedWeights(),
                              down_.policy_n > 0 ? down_.policy_n : down_.n,
                              tp_sharded_down_, tp_rank_, tp_degree_, norm_tid, norm_nt);
                    if (idle_pf.valid)
                    {
                        const int pf_blocks = std::min(idle_pf.kb_end - idle_pf.kb_start, 6);
                        for (int b = 0; b < pf_blocks; ++b)
                            cpu::qwen4exp::prefetchHCDownBlockL2(idle_pf, b);
                    }
                }
                cpu::retainedTeamBarrier();
            }
            else if (write_op_)
            {
                qwen4exp::ResidualWriteBranchRMSNormArgs args{
                    .extent = {1, nullptr},
                    .hidden = write_op_->hidden,
                    .epsilon = norm_op_.epsilon,
                    .residual = ptrs.write_residual,
                    .block = ptrs.write_block,
                    .gateLogits = ptrs.write_gate_logits,
                    .output = ptrs.write_output,
                    .gain = ptrs.gain,
                    .normalized = ptrs.norm_output,
                };
                qwen4exp_kernels_->residualWriteBranchRMSNorm(args, nullptr);
            }
            else
            {
                qwen4exp::BranchRMSNormArgs args{
                    .extent = {1, nullptr},
                    .hidden = norm_op_.hidden,
                    .epsilon = norm_op_.epsilon,
                    .input = ptrs.norm_input,
                    .gain = ptrs.gain,
                    .output = ptrs.norm_output,
                };
                qwen4exp_kernels_->branchRMSNorm(args, nullptr);
            }
            hmark(1);

            // 2+3. Fast 2-barrier fused HC middle pipeline (hc_down K-par + overlapped hc_inject ->
            //      zero-barrier staggered thread-local partial reduce + ResidualDown + TwoTermQ8 ->
            //      noipa contiguous 64-col hc_up, followed by fused ResidualRead + post_quant).
            //      When node-local ShmemSpin TP is active (`tp_sharded_down_`/`tp_sharded_up_`),
            //      each rank computes only its disjoint `1/TP` column shard of `hc_down` and `hc_up`
            //      and exchanges tiny 512B/4KB slices via in-team double-buffered ShmemSpin allgather,
            //      cutting replicated HC DRAM reads in half with 0-ULP bit-identical results.
            bool fused_middle_done = false;
            bool used_tp_sharded_up = false;
            bool used_fused_up_read = false;
            bool used_direct_mixed_allgather = false;
            std::uint64_t fused_deferred_local_mask = 0u;
#if defined(__AVX2__)
            // The fused middle reproduces the x86 serial K-tile tree of a
            // backend-native hc_down (nativeQuantisedUsesKPartitions of its
            // serial tile configuration). AArch64 serial decode gives every
            // backend-native matrix one increasing-K accumulator
            // (CPUNativeNEONMoEChunk::partitions() == 1), so this K-partitioned
            // program has no AArch64 instance: the general middle below runs
            // the native AArch64 tiles with the serial-decode bytes.
            constexpr int kMaxFusedLowRank = 512;
            if (fuse_norm_q8 && isa >= ISALevel::AVX2 &&
                up_.isTwoTermQ8Native() && up_params_.hc_residual_down &&
                up_two_term_validated_ && ptrs.activated_out != nullptr &&
                down_.n == up_.k && down_.n > 0 && down_.n <= kMaxFusedLowRank && (down_.n % 64) == 0)
            {
                const auto &down_packed = down_.native_engine->packedWeights();
                const auto &up_packed = up_.native_engine->packedWeights();
                const int nt = std::max(1, omp_get_num_threads());
                const auto &cache = CPUExecutionGeometry::local().cache;
                const int down_policy_n = down_.policy_n > 0 ? down_.policy_n : down_.n;
                const auto down_cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                    down_packed.preparedFootprint(), down_packed.codebook_id,
                    down_packed.numerical_policy, down_policy_n, down_packed.K, nt, cache);
                const bool inject_is_fp32 = inject_params_ &&
                    (inject_.transpose_b && inject_.fp_weight_data != nullptr &&
                     (inject_.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                      inject_.fp_operand_precision == FloatingActivationOperandPrecision::FP32) &&
                     inject_.fp_weight_type == TensorType::FP32 &&
                     gemm::usesFixedTreeSkinnyFP32(inject_.n, inject_.k, inject_.transpose_b));
                bool inject_is_q8 = false;
                if (inject_params_ && share_norm_q8 && inject_.n > 0 && inject_.n <= 64 && inject_.k == down_.k)
                {
                    const auto &inj_packed = inject_.native_engine->packedWeights();
                    const int inj_policy_n = inject_.policy_n > 0 ? inject_.policy_n : inject_.n;
                    const auto inj_cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                        inj_packed.preparedFootprint(), inj_packed.codebook_id,
                        inj_packed.numerical_policy, inj_policy_n, inj_packed.K, nt, cache);
                    inject_is_q8 = !cpu::native_quantised::nativeQuantisedUsesKPartitions(inj_cfg.k_tiles);
                }
                const bool inject_ok = !inject_params_ || inject_is_fp32 || inject_is_q8;

                const bool down_k_part = cpu::native_quantised::nativeQuantisedUsesKPartitions(down_cfg.k_tiles);
                const bool down_q8_subchunk =
                    !down_k_part && !tp_sharded_down_ &&
                    down_packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
                    !down_packed.is_superblock && !down_packed.is_asymmetric &&
                    down_packed.usesSignedInt8SingleScale();
                if (inject_ok && (down_k_part || down_q8_subchunk))
                {
                    const int down_n = down_.n;
                    const int down_n_chunks = down_n / 64;
                    const int local_down_chunks = tp_sharded_down_ ? (down_n_chunks / tp_degree_) : down_n_chunks;
                    const int down_chunk_start = tp_sharded_down_ ? (tp_rank_ * local_down_chunks) : 0;
                    const int down_k_tiles = down_k_part ? down_cfg.k_tiles : 1;
                    const int down_k_blocks = down_packed.blocks_per_row;
                    const int down_bpt = (down_k_blocks + down_k_tiles - 1) / down_k_tiles;
                    // When TP-sharded hc_down has fewer chunk*k_tile tasks than cores
                    // (e.g. TP=2: 2 chunks * 7 k_tiles = 14 on 28 cores), subdivide each K-tile
                    // into contiguous 4-ZMM sub-tiles (`2 * 14 = 28` tasks) instead of strided
                    // halfchunks so every core streams 100% linear 64-col cache lines across all
                    // 18 codebooks.
                    int down_k_sub = 1;
                    if (down_k_part && tp_sharded_down_ && local_down_chunks * down_k_tiles < nt)
                    {
                        while (down_k_sub < 4 && local_down_chunks * down_k_tiles * down_k_sub < nt &&
                               (down_bpt / (down_k_sub * 2)) >= 4)
                            down_k_sub *= 2;
                    }
                    const int eff_down_k_tiles = down_k_tiles * down_k_sub;
                    const int total_down_tasks = local_down_chunks * eff_down_k_tiles;
                    const size_t down_partials_floats =
                        static_cast<size_t>(total_down_tasks) * 64u;
                    const size_t inj_partials_off =
                        alignUp64(down_partials_floats * sizeof(float)) / sizeof(float);
                    const int inj_tasks = inject_is_fp32 ? (inject_.n * gemm::kSkinnyFP32FixedKTiles) : 0;
                    constexpr size_t kInjStride = static_cast<size_t>(gemm::kSkinnyFP32PartialStrideFloats);
                    const size_t needed_partials = inj_partials_off + static_cast<size_t>(inj_tasks) * kInjStride;

                    if (partials.size() >= needed_partials)
                    {
                        bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        use_avx512 = (isa >= ISALevel::AVX512);
#endif
                        const bool down_nibble = down_packed.usesNibbleLUT();
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        const __m512i decode_lut_512 =
                            (use_avx512 && down_nibble)
                                ? cpu::native_quantised::build_decode_lut(down_packed.codebook_id)
                                : _mm512_setzero_si512();
#endif
                        const __m256i decode_lut_256 =
                            (!use_avx512 && down_nibble)
                                ? cpu::native_quantised::build_decode_lut_avx2_for_codebook(down_packed.codebook_id)
                                : _mm256_setzero_si256();
                        float *down_partials = partials.data();
                        const Q8_1Block *a_q8 = norm_q8_.data();

                        auto run_down_work = [&]() noexcept {
                            if (down_q8_subchunk)
                            {
                                const int tid = omp_get_thread_num();
                                const int full_per_t = local_down_chunks / nt;
                                const int rem_c = local_down_chunks - full_per_t * nt;
                                for (int i = 0; i < full_per_t; ++i)
                                {
                                    const int lc = tid * full_per_t + i;
                                    const int next_c = (i + 1 < full_per_t) ? (down_chunk_start + lc + 1) : -1;
                                    float *dest = down_partials + static_cast<size_t>(lc) * 64u;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                    if (use_avx512)
                                        cpu::native_quantised::gemv_native_quantised_avx512_chunk_non_nibble<false>(
                                            down_packed, a_q8, dest, down_chunk_start + lc, 0, down_k_blocks, false, 64, next_c);
                                    else
#endif
                                        cpu::native_quantised::gemv_avx2_chunk_non_nibble(
                                            down_packed, a_q8, dest, down_chunk_start + lc, 0, down_k_blocks, false, 64,
                                            (next_c >= 0) ? (down_packed.interleavedBase() + down_packed.blockOffset(next_c, 0)) : nullptr);
                                }
                                if (rem_c > 0)
                                {
                                    const int tail_lc = full_per_t * nt, rem_sub = rem_c * 4;
                                    const int tb = rem_sub / nt, tr = rem_sub % nt;
                                    const int s0 = tid * tb + std::min(tid, tr);
                                    const int s1 = s0 + tb + (tid < tr ? 1 : 0);
                                    for (int s = s0; s < s1; ++s)
                                    {
                                        const int lc = tail_lc + (s / 4), z = s % 4;
                                        float *dest = down_partials + static_cast<size_t>(lc) * 64u;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                        if (use_avx512)
                                            cpu::native_quantised::gemv_native_quantised_avx512_subchunk_q8(
                                                down_packed, a_q8, dest, down_chunk_start + lc, z, 0, down_k_blocks);
                                        else
#endif
                                            cpu::native_quantised::gemv_avx2_subchunk_q8(
                                                down_packed, a_q8, dest, down_chunk_start + lc, z, 0, down_k_blocks);
                                    }
                                }
                                return;
                            }
#pragma omp for schedule(static, 1) nowait
                            for (int task = 0; task < total_down_tasks; ++task)
                            {
                                const int lc = task / eff_down_k_tiles;
                                const int ekt = task % eff_down_k_tiles;
                                const int kt = ekt / down_k_sub;
                                const int sub = ekt % down_k_sub;
                                const int chunk_idx = down_chunk_start + lc;
                                const int tile_start = kt * down_bpt;
                                const int tile_end = std::min(tile_start + down_bpt, down_k_blocks);
                                const int tile_len = tile_end - tile_start;
                                const int sub_len = (tile_len + down_k_sub - 1) / down_k_sub;
                                const int kb_start = std::min(tile_start + sub * sub_len, tile_end);
                                const int kb_end = std::min(kb_start + sub_len, tile_end);
                                float *dest = down_partials + static_cast<size_t>(task) * 64u;
                                if (kb_start >= kb_end)
                                {
                                    std::memset(dest, 0, 64u * sizeof(float));
                                    continue;
                                }
                                if (use_avx512)
                                {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                    if (down_nibble)
                                        cpu::native_quantised::gemv_native_quantised_avx512_chunk_native(
                                            down_packed, a_q8, dest, chunk_idx, kb_start, kb_end, decode_lut_512);
                                    else
                                        cpu::native_quantised::gemv_native_quantised_avx512_chunk_non_nibble(
                                            down_packed, a_q8, dest, chunk_idx, kb_start, kb_end);
#endif
                                }
                                else if (down_nibble)
                                {
                                    cpu::native_quantised::gemv_avx2_chunk_native(
                                        down_packed, a_q8, dest, chunk_idx, kb_start, kb_end, decode_lut_256);
                                }
                                else
                                {
                                    cpu::native_quantised::gemv_avx2_chunk_non_nibble(
                                        down_packed, a_q8, dest, chunk_idx, kb_start, kb_end);
                                }
                            }
                        };

                        // Barrier #2: overlap hc_down with hc_inject (FP32 or Q8_0)!
                        run_down_work();
                        if (inj_tasks > 0)
                        {
                            const float *w_inj = static_cast<const float *>(inject_.fp_weight_data);
                            const int inj_k = inject_.k;
                            const int tile_k = inj_k / gemm::kSkinnyFP32FixedKTiles;
                            float *inj_partials = partials.data() + inj_partials_off;
#pragma omp for schedule(static) nowait
                            for (int task = 0; task < inj_tasks; ++task)
                            {
                                const int col = task / gemm::kSkinnyFP32FixedKTiles;
                                const int tile = task % gemm::kSkinnyFP32FixedKTiles;
                                inj_partials[static_cast<size_t>(task) * kInjStride] =
                                    gemm::dotFP32Fixed16LaneRange(
                                        norm_ptr,
                                        w_inj + static_cast<size_t>(col) * static_cast<size_t>(inj_k),
                                        tile * tile_k, (tile + 1) * tile_k, isa);
                            }
                        }
                        cpu::retainedTeamBarrier();
                        hmark(2);
                        hmark(3);

                        const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
                        const int up_bpr = up_packed.blocks_per_row;
                        {
                            const bool defer_q8_inject = (inject_is_q8 && defer_q8_inject_out != nullptr);
                            if (defer_q8_inject)
                                *defer_q8_inject_out = true;
                            auto run_q8_inject_serial = [&]() {
                                runDeferredQ8Inject(ptrs, isa);
                            };
                            auto quantize_up_block = [&](int blk) {
                                const float *src = ptrs.activated_out + blk * 32;
                                if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                        src, up_primary_q8_[static_cast<size_t>(blk)],
                                        up_residual_q8_[static_cast<size_t>(blk)],
                                        up_packed.numerical_policy, use_avx512))
                                {
                                    fused_hc_failed_.store(true, std::memory_order_relaxed);
                                }
                            };
                            auto fold_inj_fp32 = [&]() {
                                const float *inj_partials = partials.data() + inj_partials_off;
                                for (int col = 0; col < inject_.n; ++col)
                                {
                                    const size_t ibase = static_cast<size_t>(col * gemm::kSkinnyFP32FixedKTiles);
                                    float acc = 0.0f;
                                    for (int tile = 0; tile < gemm::kSkinnyFP32FixedKTiles; ++tile)
                                        acc += inj_partials[(ibase + static_cast<size_t>(tile)) * kInjStride];
                                    inject_out[col] = acc;
                                }
                            };

                            alignas(64) Q8_1Block local_up_p[kMaxFusedLowRank / 32];
                            alignas(64) Q8_1Block local_up_r[kMaxFusedLowRank / 32];
                            const Q8_1Block *up_p_ptr = up_primary_q8_.data();
                            const Q8_1Block *up_r_ptr = up_residual_q8_.data();
                            bool up_q8_private = false;

                            if (tp_sharded_down_)
                            {
                                // Zero-barrier master bridge: hc_down's implicit barrier already
                                // published all down_partials/inj_partials. Thread 0 reduces the
                                // tiny local_down_chunks (<=2 chunks, ~0.5 us) directly into
                                // local_hc_act_ and immediately enters allgatherFloats while
                                // workers wait at allgatherFloats's single barrier (saves 80
                                // full 28-core OpenMP barriers per token!).
                                if (omp_get_thread_num() == 0)
                                {
                                    // Prefetch first 2 K-tiles (<=8 lines, within Cascade Lake's 10 LFBs)
                                    // to overlap cross-core L2 HitM latency across workers.
                                    const int pf_tiles = std::min(eff_down_k_tiles, 2);
                                    for (int kt = 0; kt < pf_tiles; ++kt)
                                    {
                                        const char *p = reinterpret_cast<const char *>(
                                            down_partials + static_cast<size_t>(kt) * 64u);
                                        _mm_prefetch(p, _MM_HINT_T0);
                                        _mm_prefetch(p + 64, _MM_HINT_T0);
                                        _mm_prefetch(p + 128, _MM_HINT_T0);
                                        _mm_prefetch(p + 192, _MM_HINT_T0);
                                    }
                                    for (int lc = 0; lc < local_down_chunks; ++lc)
                                    {
                                        const int chunk_idx = down_chunk_start + lc;
                                        const int col_base = chunk_idx * 64;
                                        const float *base = down_partials +
                                                            static_cast<size_t>(lc * eff_down_k_tiles) * 64u;
                                        if (lc + 1 < local_down_chunks)
                                        {
                                            const float *nbase = down_partials +
                                                                 static_cast<size_t>((lc + 1) * eff_down_k_tiles) * 64u;
                                            for (int kt = 0; kt < pf_tiles; ++kt)
                                            {
                                                const char *p = reinterpret_cast<const char *>(
                                                    nbase + static_cast<size_t>(kt) * 64u);
                                                _mm_prefetch(p, _MM_HINT_T0);
                                                _mm_prefetch(p + 64, _MM_HINT_T0);
                                                _mm_prefetch(p + 128, _MM_HINT_T0);
                                                _mm_prefetch(p + 192, _MM_HINT_T0);
                                            }
                                        }
                                        cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                                            base, down_out + col_base, 64, eff_down_k_tiles,
                                            use_avx512, down_packed.numerical_policy);
                                        qwen4exp::cpu_detail::residualDownChannels(
                                            down_out, ptrs.activated_out, col_base, col_base + 64, vectorWidth);
                                    }
                                    if (inj_tasks > 0)
                                        fold_inj_fp32();
                                    else if (inject_is_q8 && !defer_q8_inject && omp_get_num_threads() <= 1)
                                        run_q8_inject_serial();
                                }
                                else if (inject_is_q8 && !defer_q8_inject && omp_get_thread_num() == 1)
                                {
                                    // Overlap single-core 36 KiB compact L3-hot Q8_0 hc_inject (~0.6 us)
                                    // behind thread 0's local reduction + ShmemSpin allgatherFloats;
                                    // allgatherFloats's implicit barrier publishes inject_out safely.
                                    run_q8_inject_serial();
                                }
                                else if (tp_sharded_up_ && use_avx512 &&
                                         up_packed.codebook_id == native_quantised_formats::Q8_0.codebook_id &&
                                         !up_packed.is_superblock && !up_packed.is_asymmetric &&
                                         up_packed.usesSignedInt8SingleScale())
                                {
                                    const int b_ch = read_op_.hidden / 64;
                                    const int l_ch = b_ch / tp_degree_;
                                    cpu::qwen4exp::prefetchIdleWorkerHCUpFull4ZL2(
                                        up_packed, b_ch, tp_rank_ * l_ch, l_ch,
                                        omp_get_thread_num(), std::max(1, omp_get_num_threads()));
                                }
                                if (!tp_ctx_->allgatherFloats(
                                        ptrs.activated_out + static_cast<size_t>(down_chunk_start) * 64u,
                                        ptrs.activated_out,
                                        static_cast<size_t>(local_down_chunks * 64)))
                                {
                                    return false;
                                }
                                // Zero-barrier private L1d quantization of compact activated_out[<=512]
                                // (8 blocks = 1 KiB -> ~0.35 us/core vs ~4-5 us for a 28-core barrier).
                                const int tid_q = omp_get_thread_num();
                                const int nt_q = std::max(1, omp_get_num_threads());
                                const int blk_start = (tid_q * up_bpr) / nt_q;
                                bool local_failed = false;
                                for (int step = 0; step < up_bpr; ++step)
                                {
                                    int blk = blk_start + step;
                                    if (blk >= up_bpr)
                                        blk -= up_bpr;
                                    const float *src = ptrs.activated_out + blk * 32;
                                    if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                            src, local_up_p[blk], local_up_r[blk],
                                            up_packed.numerical_policy, use_avx512))
                                    {
                                        local_failed = true;
                                    }
                                }
                                if (local_failed)
                                    return false;
                                up_p_ptr = local_up_p;
                                up_r_ptr = local_up_r;
                                up_q8_private = true;
                            }
                            else
                            {
                                const int bridge_tasks = local_down_chunks + ((inject_is_q8 && !defer_q8_inject) ? 1 : 0);
#pragma omp for schedule(static)
                                for (int lc = 0; lc < bridge_tasks; ++lc)
                                {
                                    if (lc == local_down_chunks)
                                    {
                                        run_q8_inject_serial();
                                        continue;
                                    }
                                    const int chunk_idx = down_chunk_start + lc;
                                    const int col_base = chunk_idx * 64;
                                    const float *base = down_partials +
                                                        static_cast<size_t>(lc * eff_down_k_tiles) * 64u;
                                    cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                                        base, down_out + col_base, 64, eff_down_k_tiles,
                                        use_avx512, down_packed.numerical_policy);
                                    qwen4exp::cpu_detail::residualDownChannels(
                                        down_out, ptrs.activated_out, col_base, col_base + 64, vectorWidth);
                                    quantize_up_block(chunk_idx * 2);
                                    quantize_up_block(chunk_idx * 2 + 1);
                                    if (lc == 0 && inj_tasks > 0)
                                        fold_inj_fp32();
                                }
                                if (fused_hc_failed_.load(std::memory_order_relaxed))
                                    return false;
                            }

                            if (tp_sharded_up_ || (read_op_.hidden % 64) == 0)
                            {
                                const int hidden = read_op_.hidden;
                                const int branch_chunks = hidden / 64;
                                const int local_chunks_per_branch = tp_sharded_up_ ? (branch_chunks / tp_degree_) : branch_chunks;
                                const int chunk_offset = tp_sharded_up_ ? (tp_rank_ * local_chunks_per_branch) : 0;
                                const float *norm_in = ptrs.read_normalized;
                                float *const dst_base = tp_sharded_up_ ? local_mixed_.data() : ptrs.read_output;
                                const auto quantize_post32 = [&](int global_kb, const float *src32) noexcept {
                                    if (!post_quant)
                                        return;
                                    if (post_quant->two_term_primary_dst && post_quant->two_term_residual_dst)
                                    {
#if defined(__AVX512F__)
                                        const bool use_avx512_finite = (isa >= ISALevel::AVX512);
#else
                                        constexpr bool use_avx512_finite = false;
#endif
                                        if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                                src32,
                                                post_quant->two_term_primary_dst[global_kb],
                                                post_quant->two_term_residual_dst[global_kb],
                                                post_quant->two_term_policy,
                                                use_avx512_finite) &&
                                            post_quant->two_term_failed)
                                        {
                                            post_quant->two_term_failed->store(true, std::memory_order_relaxed);
                                        }
                                    }
                                    if (post_quant->single_q8_dst)
                                    {
                                        cpu::native_quantised::quantizeActivationBlock(
                                            src32, post_quant->single_q8_dst[global_kb], 32, post_quant->single_q8_policy);
                                    }
                                    if (post_quant->router_q8_dst)
                                    {
                                        cpu::gpu_aligned_expert_q8::quantizeBlock(
                                            src32, post_quant->router_q8_dst[global_kb], 32);
                                    }
                                };
                                const auto quantize_post64 = [&](int global_c0, const float *tmp_mixed) noexcept {
                                    if (!post_quant)
                                        return;
                                    const int global_kb = global_c0 / 32;
                                    if (post_quant->two_term_primary_dst && post_quant->two_term_residual_dst)
                                    {
                                        quantize_post32(global_kb, tmp_mixed);
                                        quantize_post32(global_kb + 1, tmp_mixed + 32);
                                        return;
                                    }
                                    if (post_quant->single_q8_dst)
                                        cpu::native_quantised::quantizeTwoActivationBlocks(
                                            tmp_mixed, post_quant->single_q8_dst[global_kb],
                                            post_quant->single_q8_dst[global_kb + 1], post_quant->single_q8_policy);
                                    if (post_quant->router_q8_dst)
                                        quantizeTwoRouterQ8Blocks(
                                            tmp_mixed, post_quant->router_q8_dst[global_kb],
                                            post_quant->router_q8_dst[global_kb + 1], isa);
                                };
                                const auto consume_slice = [&](int global_c0, int local_c0, int width,
                                                               const float (&gate4)[4][64], int gate_off,
                                                               bool do_quant) noexcept {
                                    alignas(64) float tmp_mixed[64];
                                    cpu::qwen4exp::computeHCResidualReadSlice(
                                        gate4, gate_off, norm_in, tmp_mixed, dst_base + local_c0,
                                        global_c0, width, hidden, vectorWidth);
                                    if (do_quant && post_quant)
                                    {
                                        if (width == 64)
                                            quantize_post64(global_c0, tmp_mixed);
                                        else
                                            quantize_post32(global_c0 / 32, tmp_mixed);
                                    }
                                };
                                const bool use_full4z_branch_slice =
                                    (use_avx512 || !tp_sharded_up_) &&
                                    4 * local_chunks_per_branch >= nt &&
                                    local_up_gate_.size() >= static_cast<size_t>(4 * local_chunks_per_branch * 64);
                                if (use_full4z_branch_slice)
                                {
                                    cpu::native_quantised::cpuQ8ResidualProjectionBranchSliceFull4ZWorkshare(
                                        up_packed,
                                        std::span<const Q8_1Block>(up_p_ptr, static_cast<size_t>(up_bpr)),
                                        std::span<const Q8_1Block>(up_r_ptr, static_cast<size_t>(up_bpr)),
                                        local_up_gate_.data(),
                                        branch_chunks, chunk_offset, local_chunks_per_branch,
                                        up_q8_private, use_avx512);
                                    if (tp_sharded_up_)
                                    {
                                        const int local_hidden = local_chunks_per_branch * 64;
                                        float *const direct_mixed_slice =
                                            ptrs.read_output + static_cast<size_t>(chunk_offset) * 64u;
                                        if (omp_get_thread_num() == 0)
                                        {
                                            alignas(64) float tmp_mixed[64];
                                            for (int lc = 0; lc < local_chunks_per_branch; ++lc)
                                            {
                                                const int local_c0 = lc * 64;
                                                const int global_c0 = (chunk_offset + lc) * 64;
                                                cpu::qwen4exp::computeHCResidualReadBlock64FromLocalGate(
                                                    local_up_gate_.data(), norm_in, tmp_mixed,
                                                    direct_mixed_slice + local_c0,
                                                    local_hidden, hidden, local_c0, global_c0);
                                            }
                                        }
                                        else if (idle_post_up_prefetch != nullptr)
                                        {
                                            idle_post_up_prefetch(
                                                omp_get_thread_num(), std::max(1, omp_get_num_threads()),
                                                idle_post_up_ctx);
                                        }
                                        const int local_b32 = local_chunks_per_branch * 2;
                                        fused_deferred_local_mask = (local_b32 >= 64)
                                            ? ~std::uint64_t{0}
                                            : ((std::uint64_t{1} << local_b32) - 1u);
                                        used_direct_mixed_allgather = true;
                                    }
                                    else
                                    {
                                        cpu::qwen4exp::applyHCUpLocalGateRead1xCPUInTeam(
                                            local_up_gate_.data(), norm_in, ptrs.read_output,
                                            branch_chunks, hidden, quantize_post64);
                                    }
                                }
                                else
                                {
                                const bool allow_strip16 =
                                    tp_sharded_up_ && (!post_quant || post_quant->defer_remote_quant);
                                cpu::native_quantised::cpuQ8ResidualProjectionBranchSliceFusedReadWorkshare(
                                    up_packed,
                                    std::span<const Q8_1Block>(up_p_ptr, static_cast<size_t>(up_bpr)),
                                    std::span<const Q8_1Block>(up_r_ptr, static_cast<size_t>(up_bpr)),
                                    use_avx512,
                                    branch_chunks, chunk_offset, local_chunks_per_branch,
                                    up_q8_private,
                                    allow_strip16,
                                    &fused_deferred_local_mask,
                                    [&](int lc, const float (&gate4)[4][64]) noexcept {
                                        consume_slice((chunk_offset + lc) * 64, lc * 64, 64, gate4, 0, true);
                                    },
                                    [&](int lc, int half, const float (&gate4)[4][64]) noexcept {
                                        consume_slice((chunk_offset + lc) * 64 + half * 32,
                                                      lc * 64 + half * 32, 32, gate4, half * 32, true);
                                    },
                                    [&](int lc, int z0, int n_z, const float (&gate4)[4][64]) noexcept {
                                        if (lc >= 0)
                                        {
                                            consume_slice((chunk_offset + lc) * 64 + z0 * 16,
                                                          lc * 64 + z0 * 16, n_z * 16, gate4, z0 * 16, false);
                                        }
                                        else if (post_quant)
                                        {
                                            for (int bi = 0; bi < n_z; ++bi)
                                            {
                                                const int lb = z0 + bi;
                                                quantize_post32(chunk_offset * 2 + lb, dst_base + lb * 32);
                                            }
                                        }
                                    });
                                }
                                used_tp_sharded_up = tp_sharded_up_;
                                used_fused_up_read = true;
                            }
                            else
                            {
                                cpu::native_quantised::cpuQ8ResidualProjectionWorkshare(
                                    up_packed, up_out, 1,
                                    std::span<const Q8_1Block>(up_p_ptr, static_cast<size_t>(up_bpr)),
                                    std::span<const Q8_1Block>(up_r_ptr, static_cast<size_t>(up_bpr)),
                                    use_avx512);
                            }
                        }
                        fused_middle_done = true;
                    }
                }
            }
#endif

            if (!fused_middle_done)
            {
                const std::uint64_t hc_epoch = hc_q8_epoch_.load(std::memory_order_relaxed);
                // General HC middle path (Scalar, non-K-partitioned down, float weights, or non-TwoTermQ8 up).
                if (share_norm_q8)
                {
                    if (!fuse_norm_q8)
                    {
                        quantizeRowToQ8InTeam(norm_ptr, norm_q8_.data(), down_.k,
                                              down_.native_engine->packedWeights().numerical_policy);
                    }
                    std::array<FusedGemvDesc, 2> descs{{
                        {.packed = &down_.native_engine->packedWeights(),
                         .output = down_out,
                         .bias = nullptr,
                         .N = down_.n,
                         .policy_n = down_.policy_n},
                        {.packed = &inject_.native_engine->packedWeights(),
                         .output = inject_out,
                         .bias = nullptr,
                         .N = inject_.n,
                         .policy_n = inject_.policy_n},
                    }};
                    runNativeQuantisedBundleInTeam(norm_q8_.data(), descs.data(), 2, partials);
                    hmark(2);
                    hmark(3);
                }
                else
                {
                    bool norm_q8_ready = fuse_norm_q8;
                    auto norm_q8_policy = down_.isSingleQ8Native()
                        ? down_.native_engine->packedWeights().numerical_policy
                        : CPUProjectionNumericalPolicy::BackendNative;
                    if (down_.isSingleQ8Native())
                    {
                        if (!norm_q8_ready)
                        {
                            quantizeRowToQ8InTeam(norm_ptr, norm_q8_.data(), down_.k, norm_q8_policy);
                            norm_q8_ready = true;
                        }
                        FusedGemvDesc desc{
                            .packed = &down_.native_engine->packedWeights(),
                            .output = down_out,
                            .bias = nullptr,
                            .N = down_.n,
                            .policy_n = down_.policy_n};
                        runNativeQuantisedBundleInTeam(norm_q8_.data(), &desc, 1, partials);
                    }
                    else if (down_.isTwoTermQ8Native())
                    {
                        cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                            down_.native_engine->packedWeights(), norm_ptr, down_out,
                            DeviceRowRange::fullyActive(1),
                            std::span<Q8_1Block>(norm_q8_.data(), norm_q8_.size()),
                            std::span<Q8_1Block>(up_residual_q8_.data(), up_residual_q8_.size()),
                            &hc_q8_failed_epoch_, hc_epoch + 1u);
                        norm_q8_ready = true;
                        norm_q8_policy = down_.native_engine->packedWeights().numerical_policy;
                    }
                    else
                    {
                        if (!runFloatGemvInTeam(
                                norm_op_.output.tensor, norm_ptr, down_,
                                ptrs.down_c_tensor, down_out,
                                rounded_a, &float_status_, workspace, isa))
                            return false;
                    }
                    hmark(2);

                    if (inject_params_)
                    {
                        if (inject_.isSingleQ8Native())
                        {
                            const auto inj_policy = inject_.native_engine->packedWeights().numerical_policy;
                            // Reuse primary Q8_1 blocks already populated by down_ (SingleQ8 or TwoTermQ8)
                            // when k and numerical_policy match — exact 0-ULP bit identity, zero re-quantization.
                            if (!norm_q8_ready || norm_q8_policy != inj_policy || inject_.k != down_.k)
                            {
                                quantizeRowToQ8InTeam(norm_ptr, norm_q8_.data(), inject_.k, inj_policy);
                            }
                            FusedGemvDesc desc{
                                .packed = &inject_.native_engine->packedWeights(),
                                .output = inject_out,
                                .bias = nullptr,
                                .N = inject_.n,
                                .policy_n = inject_.policy_n};
                            runNativeQuantisedBundleInTeam(norm_q8_.data(), &desc, 1, partials);
                        }
                        else
                        {
                            if (!runFloatGemvInTeam(
                                    norm_op_.output.tensor, norm_ptr, inject_,
                                    ptrs.inject_c_tensor, inject_out,
                                    rounded_a, &float_status_, workspace, isa, partials))
                                return false;
                        }
                    }
                    hmark(3);
                }

                // 3. hc_up [4H, R] (either fused TwoTermQ8 + ResidualDown or explicit ResidualDown + up).
                if (up_.isTwoTermQ8Native() && up_params_.hc_residual_down)
                {
                    float *activated_out = ptrs.activated_out;
                    cpu::native_quantised::cpuHCResidualDownQ8Projection(
                        up_.native_engine->packedWeights(),
                        down_out,
                        activated_out,
                        up_out,
                        DeviceRowRange::fullyActive(1),
                        std::span<Q8_1Block>(up_primary_q8_.data(), up_primary_q8_.size()),
                        std::span<Q8_1Block>(up_residual_q8_.data(), up_residual_q8_.size()),
                        &hc_q8_failed_epoch_, hc_epoch + 2u);
                }
                else
                {
                    const float *up_in_ptr = down_out;
                    const TensorBase *up_in_tensor = ptrs.up_a_tensor;
                    if (act_op_)
                    {
                        qwen4exp::ResidualDownArgs rd_args{
                            .extent = {1, nullptr},
                            .lowRank = act_op_->lowRank,
                            .input = ptrs.act_input,
                            .output = ptrs.act_output,
                        };
                        qwen4exp_kernels_->residualDown(rd_args, nullptr);
                        up_in_ptr = ptrs.act_output;
                        up_in_tensor = act_op_->output.tensor;
                    }
                    if (up_.isSingleQ8Native())
                    {
                        quantizeRowToQ8InTeam(up_in_ptr, up_primary_q8_.data(), up_.k,
                                              up_.native_engine->packedWeights().numerical_policy);
                        FusedGemvDesc desc{
                            .packed = &up_.native_engine->packedWeights(),
                            .output = up_out,
                            .bias = nullptr,
                            .N = up_.n,
                            .policy_n = up_.policy_n};
                        runNativeQuantisedBundleInTeam(up_primary_q8_.data(), &desc, 1, partials);
                    }
                    else if (up_.isTwoTermQ8Native())
                    {
                        cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                            up_.native_engine->packedWeights(), up_in_ptr, up_out,
                            DeviceRowRange::fullyActive(1),
                            std::span<Q8_1Block>(up_primary_q8_.data(), up_primary_q8_.size()),
                            std::span<Q8_1Block>(up_residual_q8_.data(), up_residual_q8_.size()),
                            &hc_q8_failed_epoch_, hc_epoch + 2u);
                    }
                    else
                    {
                        if (!runFloatGemvInTeam(
                                up_in_tensor, up_in_ptr, up_,
                                ptrs.up_c_tensor, up_out,
                                rounded_a, &float_status_, workspace, isa))
                            return false;
                    }
                }
            }

            // 4. ResidualRead [+ fused L1d post-read Q8 / TwoTermQ8 publication] (Barrier #5).
            // Computes each 64-float block in private L1d stack, quantizes Q8 blocks directly
            // from L1d, and streams mixed_out with non-temporal stores (when aligned and no
            // immediate float consumer reads mixed_out) so subsequent 28-core readers suffer ZERO L2 HitM convoys.
            {
                const int hidden = read_op_.hidden;
                auto quantize_post_block64 = [&](int global_blk, const float *src64) noexcept {
                    if (!post_quant)
                        return;
                    if (post_quant->two_term_primary_dst && post_quant->two_term_residual_dst)
                    {
#if defined(__AVX512F__)
                        const bool use_avx512_finite = (isa >= ISALevel::AVX512);
#else
                        constexpr bool use_avx512_finite = false;
#endif
                        bool blk_failed = false;
                        for (int b = 0; b < 2; ++b)
                        {
                            const int kb = global_blk * 2 + b;
                            if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                    src64 + b * 32,
                                    post_quant->two_term_primary_dst[kb],
                                    post_quant->two_term_residual_dst[kb],
                                    post_quant->two_term_policy,
                                    use_avx512_finite))
                            {
                                blk_failed = true;
                            }
                        }
                        if (blk_failed && post_quant->two_term_failed)
                            post_quant->two_term_failed->store(true, std::memory_order_relaxed);
                    }
                    if (post_quant->single_q8_dst)
                    {
                        cpu::native_quantised::quantizeTwoActivationBlocks(
                            src64,
                            post_quant->single_q8_dst[global_blk * 2],
                            post_quant->single_q8_dst[global_blk * 2 + 1],
                            post_quant->single_q8_policy);
                    }
                    if (post_quant->router_q8_dst)
                        quantizeTwoRouterQ8Blocks(
                            src64,
                            post_quant->router_q8_dst[global_blk * 2],
                            post_quant->router_q8_dst[global_blk * 2 + 1], isa);
                };
                auto compute_read_block64 = [&](int begin, float *tmp_mixed, float *direct_dst,
                                                bool use_nt_store, int vectorWidth,
                                                const float *norm_in, const float *gate_in) noexcept {
                    int local_c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    if (vectorWidth == 4)
                    {
                        for (; local_c + 4 <= 64; local_c += 4)
                        {
                            const int channel = begin + local_c;
                            float32x4_t sum = vdupq_n_f32(0.0f);
                            for (int branch = 0; branch < 4; ++branch)
                            {
                                const size_t off = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                                sum = vfmaq_f32(sum, neon::fast_sigmoid(vld1q_f32(gate_in + off)),
                                                vld1q_f32(norm_in + off));
                            }
                            const float32x4_t out_v = vmulq_n_f32(sum, 0.25f);
                            vst1q_f32(tmp_mixed + local_c, out_v);
                            if (direct_dst)
                                vst1q_f32(direct_dst + local_c, out_v);
                        }
                    }
#endif
#if defined(__AVX512F__)
                    if (vectorWidth == 16)
                    {
                        for (; local_c + 16 <= 64; local_c += 16)
                        {
                            const int channel = begin + local_c;
                            __m512 sum = _mm512_setzero_ps();
                            for (int branch = 0; branch < 4; ++branch)
                            {
                                const size_t off = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                                sum = _mm512_fmadd_ps(qwen4exp::cpu_detail::sigmoid(_mm512_loadu_ps(gate_in + off)),
                                                      _mm512_loadu_ps(norm_in + off), sum);
                            }
                            const __m512 out_v = _mm512_mul_ps(sum, _mm512_set1_ps(0.25f));
                            _mm512_store_ps(tmp_mixed + local_c, out_v);
                            if (direct_dst)
                            {
                                if (use_nt_store)
                                    _mm512_stream_ps(direct_dst + local_c, out_v);
                                else
                                    _mm512_storeu_ps(direct_dst + local_c, out_v);
                            }
                        }
                    }
#endif
#if defined(__AVX2__)
                    if (vectorWidth >= 8)
                    {
                        for (; local_c + 8 <= 64; local_c += 8)
                        {
                            const int channel = begin + local_c;
                            __m256 sum = _mm256_setzero_ps();
                            for (int branch = 0; branch < 4; ++branch)
                            {
                                const size_t off = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                                sum = _mm256_fmadd_ps(avx2::fast_sigmoid(_mm256_loadu_ps(gate_in + off)),
                                                      _mm256_loadu_ps(norm_in + off), sum);
                            }
                            const __m256 out_v = _mm256_mul_ps(sum, _mm256_set1_ps(0.25f));
                            _mm256_store_ps(tmp_mixed + local_c, out_v);
                            if (direct_dst)
                            {
                                if (use_nt_store)
                                    _mm256_stream_ps(direct_dst + local_c, out_v);
                                else
                                    _mm256_storeu_ps(direct_dst + local_c, out_v);
                            }
                        }
                    }
#endif
                    for (; local_c < 64; ++local_c)
                    {
                        const int channel = begin + local_c;
                        float sum = 0.0f;
                        for (int branch = 0; branch < 4; ++branch)
                        {
                            const size_t off = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                            const float g = 1.0f / (1.0f + std::exp(-gate_in[off]));
                            sum = std::fma(g, norm_in[off], sum);
                        }
                        const float out_v = sum * 0.25f;
                        tmp_mixed[local_c] = out_v;
                        if (direct_dst)
                            direct_dst[local_c] = out_v;
                    }
                };

                if (used_fused_up_read)
                {
                    if (used_tp_sharded_up)
                    {
                        const int local_hidden = hidden / tp_degree_;
                        const int local_blocks = local_hidden / 64;
                        const float *const ag_send = used_direct_mixed_allgather
                            ? (ptrs.read_output + static_cast<size_t>(tp_rank_) * static_cast<size_t>(local_hidden))
                            : local_mixed_.data();
                        if (!tp_ctx_->allgatherFloats(
                                ag_send, ptrs.read_output, static_cast<size_t>(local_hidden)))
                        {
                            return false;
                        }
                        if (post_quant)
                        {
                            const int remote_blocks = (tp_degree_ - 1) * local_blocks;
                            if (post_quant->defer_remote_quant)
                            {
                                post_quant->deferred_remote_blocks = remote_blocks;
                                post_quant->deferred_local_blocks = local_blocks;
                                post_quant->deferred_tp_rank = tp_rank_;
                                post_quant->deferred_local_blk32_mask = fused_deferred_local_mask;
                            }
                            else if (fused_deferred_local_mask != 0u)
                            {
                                const int all_blocks64 = hidden / 64;
#pragma omp for schedule(static) nowait
                                for (int blk = 0; blk < all_blocks64; ++blk)
                                    quantize_post_block64(blk, ptrs.read_output + blk * 64);
                                cpu::retainedTeamBarrier();
                            }
                            else
                            {
#pragma omp for schedule(static) nowait
                                for (int rblk = 0; rblk < remote_blocks; ++rblk)
                                {
                                    const int r_idx = rblk / local_blocks;
                                    const int src_rank = (r_idx < tp_rank_) ? r_idx : (r_idx + 1);
                                    const int global_blk = src_rank * local_blocks + (rblk % local_blocks);
                                    quantize_post_block64(global_blk, ptrs.read_output + global_blk * 64);
                                }
                                cpu::retainedTeamBarrier();
                            }
                            post_quant->fused_completed =
                                (post_quant->single_q8_dst != nullptr || post_quant->router_q8_dst != nullptr);
                            post_quant->two_term_completed =
                                (post_quant->two_term_primary_dst != nullptr && post_quant->two_term_residual_dst != nullptr);
                        }
                    }
                    else if (post_quant)
                    {
                        post_quant->fused_completed =
                            (post_quant->single_q8_dst != nullptr || post_quant->router_q8_dst != nullptr);
                        post_quant->two_term_completed =
                            (post_quant->two_term_primary_dst != nullptr && post_quant->two_term_residual_dst != nullptr);
                    }
                }
                else if (post_quant && (hidden % 64) == 0)
                {
                    const int n_blocks64 = hidden / 64;
                    const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
                    const float *norm_in = ptrs.read_normalized;
                    const float *gate_in = ptrs.read_gate_logits;
                    float *mixed_out = ptrs.read_output;
                    const bool use_nt_store =
                        !post_quant->keep_mixed_cached &&
                        (reinterpret_cast<std::uintptr_t>(mixed_out) & 63u) == 0u;
#pragma omp for schedule(static) nowait
                    for (int blk = 0; blk < n_blocks64; ++blk)
                    {
                        alignas(64) float tmp_mixed[64];
                        compute_read_block64(blk * 64, tmp_mixed, mixed_out + blk * 64,
                                             use_nt_store, vectorWidth, norm_in, gate_in);
                        quantize_post_block64(blk, tmp_mixed);
                    }
#if defined(__AVX512F__) || defined(__AVX2__)
                    if (use_nt_store && vectorWidth >= 8)
                        _mm_sfence();
#endif
                    cpu::retainedTeamBarrier();
                    post_quant->fused_completed =
                        (post_quant->single_q8_dst != nullptr || post_quant->router_q8_dst != nullptr);
                    post_quant->two_term_completed =
                        (post_quant->two_term_primary_dst != nullptr && post_quant->two_term_residual_dst != nullptr);
                }
                else
                {
                    qwen4exp::ResidualReadArgs rr_args{
                        .extent = {1, nullptr},
                        .hidden = read_op_.hidden,
                        .normalized = ptrs.read_normalized,
                        .gateLogits = ptrs.read_gate_logits,
                        .output = ptrs.read_output,
                    };
                    qwen4exp_kernels_->residualRead(rr_args, nullptr);
                }
            }
            hmark(4);
            return true;
        }

        size_t maxPartialFloats() const
        {
            size_t m = std::max(maxPartialFloatsForHandle(down_), maxPartialFloatsForHandle(up_));
            if (inject_params_)
                m = std::max(m, maxPartialFloatsForHandle(inject_));
            return m;
        }

        int maxFloatK() const noexcept
        {
            int mk = std::max(down_.k, up_.k);
            if (inject_params_)
                mk = std::max(mk, inject_.k);
            return mk;
        }

        const TensorBase *mixedTensor() const noexcept { return read_op_.output.tensor; }

    private:
        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> write_op_;
        Qwen4ExpPrimitiveStage::BranchRMSNorm norm_op_;
        GEMMStage::Params down_params_;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> act_op_;
        GEMMStage::Params up_params_;
        Qwen4ExpPrimitiveStage::ResidualRead read_op_;
        std::optional<GEMMStage::Params> inject_params_;
        ITPContext *tp_ctx_ = nullptr;
        int tp_degree_ = 1;
        int tp_rank_ = 0;
        bool tp_sharded_down_ = false;
        bool tp_sharded_up_ = false;
        AlignedVector<float> local_hc_act_;
        AlignedVector<float> local_mixed_;
        AlignedVector<float> local_up_gate_;
        std::unique_ptr<qwen4exp::IQwen4ExpKernels> qwen4exp_kernels_;
        CPUProjectionHandle down_;
        CPUProjectionHandle up_;
        CPUProjectionHandle inject_;
        cpu::qwen4exp::CPUCompactQ8SmallN compact_inject_;
        cpu::qwen4exp::HCDownPrefetchPlan down_pf_plan_{};
        AlignedVector<Q8_1Block> norm_q8_;
        AlignedVector<Q8_1Block> up_primary_q8_;
        AlignedVector<Q8_1Block> up_residual_q8_;
        bool up_two_term_validated_ = false;
        std::atomic<bool> fused_hc_failed_{false};
        std::atomic<std::uint64_t> hc_q8_epoch_{0};
        std::atomic<std::uint64_t> hc_q8_failed_epoch_{0};
        float float_status_ = 1.0f;
    };

    // =========================================================================
    // Megakernel 1: RetainedCPUGDNStage (Single-OMP GDN Attention Layer)
    // =========================================================================

    struct CPUGDNDeclaration
    {
        GDNProjectionStage::Params proj;
        ShortConv1dStage::Params conv;
        GDNRecurrenceStage::Params rec;
        GatedRMSNormStage::Params norm;
        GEMMStage::Params out_proj;
    };

    class RetainedCPUGDNStage final : public IComputeStage, public IWorkspaceConsumer, public ICPURetainedIdlePrefetch
    {
    public:
        RetainedCPUGDNStage(const CPUHCRegionNodes &hc_region,
                            CPUGDNDeclaration decl,
                            ContractedStageMetadata meta,
                            ITPContext *tp_ctx = nullptr)
            : IComputeStage(decl.proj.device_id),
              hc_(decl.proj.device_id, hc_region, tp_ctx),
              decl_(std::move(decl)),
              meta_(std::move(meta)),
              conv_kernel_(dynamic_cast<CPUShortConvolution *>(decl_.conv.kernel)),
              rec_kernel_(dynamic_cast<CPUGatedDeltaNet *>(decl_.rec.kernel))
        {
            require(device().is_cpu() && conv_kernel_ && rec_kernel_,
                    "RetainedCPUGDNStage requires CPU ShortConv and GatedDeltaNet kernels");
            const auto &p = decl_.proj;
            projs_[0].bindFromRef(p.w_qkv, p.prepared_store, *p.prepared_ref_qkv,
                                  p.n_qkv, p.k, std::nullopt, p.qkv_operand_precision);
            if (projs_[0].isTwoTermQ8Native())
            {
                cpu::native_quantised::validateCPUQ8ResidualSource(
                    projs_[0].native_engine->packedWeights(), 1, projs_[0].n, projs_[0].k);
                qkv_two_term_validated_ = true;
            }
            projs_[1].bindFromRef(p.w_z, p.prepared_store, *p.prepared_ref_z,
                                  p.n_z, p.k);
            projs_[2].bindFromRef(p.w_a, p.prepared_store, *p.prepared_ref_a, p.n_a, p.k);
            projs_[3].bindFromRef(p.w_b, p.prepared_store, *p.prepared_ref_b, p.n_b, p.k);
            out_proj_.bindFromGEMMParams(decl_.out_proj);

            mixed_q8_.resize(static_cast<size_t>((p.k + 31) / 32));
            mixed_residual_q8_.resize(static_cast<size_t>((p.k + 31) / 32));
            out_proj_q8_.resize(static_cast<size_t>((decl_.out_proj.k + 31) / 32));

            required_partials_floats_ = std::max(hc_.maxPartialFloats(), maxPartialFloatsForHandle(out_proj_));
            for (const auto &pr : projs_)
                required_partials_floats_ = std::max(required_partials_floats_, maxPartialFloatsForHandle(pr));
            if (required_partials_floats_ > 0)
                meta_.workspace_reqs.merge(cpuProjectionPartialWorkspaceRequirements(required_partials_floats_));
            max_rounded_a_floats_ = static_cast<size_t>(std::max({hc_.maxFloatK(), p.k, decl_.out_proj.k}));
            meta_.workspace_reqs.buffers.push_back(
                {kCPUMegakernelRoundedA, max_rounded_a_floats_ * sizeof(float), 64});
        }

        ComputeStageType type() const override { return ComputeStageType::GDN_PROJECTION; }
        std::string name() const override { return "retained_cpu_gdn_megakernel"; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
        StageBufferContract bufferContract() const override { return meta_.contract; }
        StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }
        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override { return meta_.workspace_reqs; }
        void bindWorkspace(DeviceWorkspaceManager *ws) override { workspace_ = ws; team_resolved_valid_ = false; }
        void unbindWorkspace() override { workspace_ = nullptr; team_resolved_valid_ = false; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        bool hasDynamicParams() const override { return true; }
        void updateDynamicParams(int /*pos_offset*/, int seq_len) override
        {
            if (seq_len != 1)
                throw std::invalid_argument("RetainedCPUGDNStage supports M=1 decode only");
        }
        void resetSessionState() override
        {
            IComputeStage::resetSessionState();
            team_resolved_valid_ = false;
            conv_kernel_->resetGPUState(nullptr);
            rec_kernel_->resetGPUState(nullptr);
        }
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addOutput("attn_proj", decl_.out_proj.C, 1, decl_.out_proj.n);
            return info;
        }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return CPURetainedTeamMode::CollectiveTeam;
        }

        void prefetchIdleDuringPredecessor(
            int tid, int nt, const std::atomic<std::uint64_t> &done_gen,
            std::uint64_t target_gen) const noexcept override
        {
            hc_.prefetchIdleDuringPredecessor(tid, nt, done_gen, target_gen);
        }

        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            const ISALevel cur_isa = activeISALevel();
            const int cur_threads = std::max(1, omp_get_max_threads());
            hc_.preparePrefetchPlan(cur_threads);
            const bool cur_detail =
                PerfStatsCollector::isDomainEnabled("mk_sub") ||
                PerfStatsCollector::isDomainEnabled("stage_cpu_detail");
            const bool cur_kernel = PerfStatsCollector::isDomainEnabled("kernel");
            const bool cur_perf = cur_detail || cur_kernel;
            if (team_resolved_valid_ && team_resolved_.isa == cur_isa &&
                team_resolved_max_threads_ == cur_threads)
            {
                rec_kernel_->prepareMergedDecodeScratch(
                    decl_.rec.n_k_heads, decl_.rec.n_heads, decl_.rec.d_k, decl_.rec.recurrence_state);
                if (cur_perf || team_resolved_perf_enabled_)
                {
                    team_resolved_.detail_timing = cur_detail;
                    team_resolved_.kernel_stats = cur_kernel;
                    team_resolved_perf_enabled_ = cur_perf;
                }
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }
            rec_kernel_->prepareMergedDecodeScratch(
                decl_.rec.n_k_heads, decl_.rec.n_heads, decl_.rec.d_k, decl_.rec.recurrence_state);
            auto &r = team_resolved_;
            r.partials = {};
            if (workspace_)
                r.partials = CPUInvocationWorkspace::available<float>(workspace_, kCPUProjectionPartials);
            if (r.partials.size() < required_partials_floats_)
            {
                const size_t need = std::max(required_partials_floats_, kDefaultPartialScratchFloats);
                if (fallback_partials_.size() < need)
                    fallback_partials_.resize(need);
                r.partials = std::span<float>(fallback_partials_.data(), fallback_partials_.size());
            }
            r.rounded_a = nullptr;
            if (workspace_)
            {
                auto ws_ra = CPUInvocationWorkspace::available<float>(workspace_, kCPUMegakernelRoundedA);
                if (ws_ra.size() >= max_rounded_a_floats_)
                    r.rounded_a = ws_ra.data();
            }
            if (!r.rounded_a)
            {
                if (fallback_rounded_a_.size() < max_rounded_a_floats_)
                    fallback_rounded_a_.resize(max_rounded_a_floats_);
                r.rounded_a = fallback_rounded_a_.data();
            }

            r.mixed_tensor = dynamic_cast<const TensorBase *>(decl_.proj.input);
            r.mixed_ptr = r.mixed_tensor->data();
            r.proj_out_tensors = {
                dynamic_cast<TensorBase *>(decl_.proj.output_qkv),
                dynamic_cast<TensorBase *>(decl_.proj.output_z),
                dynamic_cast<TensorBase *>(decl_.proj.output_a),
                dynamic_cast<TensorBase *>(decl_.proj.output_b)};
            r.proj_out_ptrs = {
                r.proj_out_tensors[0]->mutable_data(),
                r.proj_out_tensors[1]->mutable_data(),
                r.proj_out_tensors[2]->mutable_data(),
                r.proj_out_tensors[3]->mutable_data()};
            r.conv_weight = dynamic_cast<const TensorBase *>(decl_.conv.weight)->data();
            r.conv_bias = decl_.conv.bias ? dynamic_cast<const TensorBase *>(decl_.conv.bias)->data() : nullptr;
            r.conv_out = dynamic_cast<TensorBase *>(decl_.conv.output)->mutable_data();
            r.conv_state = decl_.conv.conv_state;
            r.a_log = dynamic_cast<const TensorBase *>(decl_.rec.A_log)->data();
            r.dt_bias = dynamic_cast<const TensorBase *>(decl_.rec.dt_bias)->data();
            r.rec_out = dynamic_cast<TensorBase *>(decl_.rec.output)->mutable_data();
            r.rec_state = decl_.rec.recurrence_state;
            const auto &gn = decl_.norm;
            r.gn_gamma = dynamic_cast<const TensorBase *>(gn.gamma)->data();
            r.gn_feature_dim = static_cast<size_t>(gn.feature_dim);
            r.gn_norm_dim = gn.norm_dim > 0 ? static_cast<size_t>(gn.norm_dim) : r.gn_feature_dim;
            const size_t gn_gamma_numel = gn.gamma->numel();
            r.gn_gamma_period = gn_gamma_numel < r.gn_norm_dim ? gn_gamma_numel : r.gn_norm_dim;
            r.gn_groups = static_cast<int>(r.gn_feature_dim / r.gn_norm_dim);
            r.out_proj_c_tensor = dynamic_cast<TensorBase *>(decl_.out_proj.C);
            r.out_proj_dst = r.out_proj_c_tensor->mutable_data();
            r.out_proj_in_tensor = dynamic_cast<const TensorBase *>(decl_.out_proj.A);

            r.native_count = 0;
            r.shared_native_policy = CPUProjectionNumericalPolicy::BackendNative;
            bool shared_native_policy_set = false;
            r.all_native_same_policy = true;
            for (int i = 0; i < 4; ++i)
            {
                if (projs_[i].isSingleQ8Native())
                {
                    const auto pol = projs_[i].native_engine->packedWeights().numerical_policy;
                    if (!shared_native_policy_set)
                    {
                        r.shared_native_policy = pol;
                        shared_native_policy_set = true;
                    }
                    else if (pol != r.shared_native_policy)
                    {
                        r.all_native_same_policy = false;
                    }
                    r.native_descs[r.native_count++] = FusedGemvDesc{
                        .packed = &projs_[i].native_engine->packedWeights(),
                        .output = r.proj_out_ptrs[i],
                        .bias = nullptr,
                        .N = projs_[i].n,
                        .policy_n = projs_[i].policy_n};
                }
            }
            r.hc_ptrs = hc_.resolvePointers();
            r.isa = cur_isa;
            r.detail_timing = cur_perf &&
                (PerfStatsCollector::isDomainEnabled("mk_sub") ||
                 PerfStatsCollector::isDomainEnabled("stage_cpu_detail"));
            r.kernel_stats = cur_perf && PerfStatsCollector::isDomainEnabled("kernel");
            team_resolved_max_threads_ = cur_threads;
            team_resolved_perf_enabled_ = cur_perf;
            team_resolved_valid_ = true;
            team_ok_.store(true, std::memory_order_relaxed);
        }

        bool execute(IDeviceContext *ctx) override
        {
            if (!ctx || ctx->deviceId() != device())
                return false;

            const bool already_in_team = ::llaminar::v2::inLexicalWorkshare();
            if (!already_in_team)
                prepareForRetainedTeam(ctx);

            const auto &r = team_resolved_;
            const auto &gn = decl_.norm;
            using Clock = std::chrono::steady_clock;
            std::array<Clock::time_point, 7> ts{};
            auto mark = [&](size_t idx) noexcept {
                if (r.detail_timing && omp_get_thread_num() == 0)
                    ts[idx] = Clock::now();
            };
            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);
            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                mark(0);
                // 1. HC prefix -> mixed[H] (+ fused mixed_q8_ / TwoTermQ8 quantization in L1d).
                if (omp_get_thread_num() == 0)
                {
                    q8_corr_epoch_.store(
                        q8_corr_epoch_.load(std::memory_order_relaxed) + 4u,
                        std::memory_order_relaxed);
                }
                const bool a_is_float = !projs_[2].isSingleQ8Native() && !projs_[2].isTwoTermQ8Native();
                const bool b_is_float = !projs_[3].isSingleQ8Native() && !projs_[3].isTwoTermQ8Native();
                CPUHCLocalPrefix::PostReadQuant post_quant{};
                const bool want_fused_two_term_qkv =
                    projs_[0].isTwoTermQ8Native() && qkv_two_term_validated_ &&
                    r.mixed_ptr == r.hc_ptrs.read_output &&
                    r.proj_out_ptrs[0] != nullptr && r.proj_out_ptrs[0] != r.mixed_ptr &&
                    (decl_.proj.k % 64) == 0 && projs_[0].k == decl_.proj.k;
                const bool want_fused_mixed_q8 =
                    !want_fused_two_term_qkv &&
                    r.native_count > 0 && r.all_native_same_policy &&
                    !projs_[0].isTwoTermQ8Native() &&
                    r.mixed_ptr == r.hc_ptrs.read_output;
                if (want_fused_two_term_qkv)
                {
                    post_quant.two_term_primary_dst = mixed_q8_.data();
                    post_quant.two_term_residual_dst = mixed_residual_q8_.data();
                    post_quant.two_term_policy = projs_[0].native_engine->packedWeights().numerical_policy;
                    post_quant.two_term_failed = &q8_corr_failed_;
                    post_quant.keep_mixed_cached = a_is_float || b_is_float;
                    if (decl_.proj.k <= 4096)
                        post_quant.defer_remote_quant = true;
                }
                else if (want_fused_mixed_q8)
                {
                    post_quant.single_q8_dst = mixed_q8_.data();
                    post_quant.single_q8_policy = r.shared_native_policy;
                    post_quant.keep_mixed_cached = a_is_float || b_is_float;
                    if (decl_.proj.k <= 4096)
                        post_quant.defer_remote_quant = true;
                }
                const bool pass_post_quant = want_fused_two_term_qkv || want_fused_mixed_q8;
                const cpu::native_quantised::CPUNativeQuantisedPackedWeights *const gdn_qkv_pf_packed =
                    (projs_[0].isTwoTermQ8Native() || projs_[0].isSingleQ8Native())
                        ? &projs_[0].native_engine->packedWeights()
                        : nullptr;
                auto gdn_idle_pf = [](int tid, int nt, void *uctx) noexcept {
                    const auto *p = static_cast<const cpu::native_quantised::CPUNativeQuantisedPackedWeights *>(uctx);
                    cpu::qwen4exp::prefetchIdleWorkerFirstNativeChunkL2(*p, tid, nt);
                };
                if (!hc_.executeInTeam(r.hc_ptrs, r.partials, r.rounded_a, workspace_, r.isa,
                                       nullptr, pass_post_quant ? &post_quant : nullptr, nullptr,
                                       gdn_qkv_pf_packed ? static_cast<void (*)(int, int, void *)>(gdn_idle_pf) : nullptr,
                                       const_cast<cpu::native_quantised::CPUNativeQuantisedPackedWeights *>(gdn_qkv_pf_packed)))
                {
                    ok.store(false, std::memory_order_relaxed);
                }
                mark(1);

                bool fused_conv_done = false;
                if (ok.load(std::memory_order_relaxed))
                {
                    // 2. GDN projections: QKV, Z, A, B.
                    // Track exact resident primary Q8_1 policy so compatible native SingleQ8
                    // siblings (e.g. Z after TwoTermQ8 QKV) reuse mixed_q8_ with 0-ULP bit
                    // identity instead of re-reading mixed_ptr and re-quantizing 80 K32 blocks.
                    bool mixed_q8_ready = post_quant.fused_completed;
                    CPUProjectionNumericalPolicy mixed_q8_policy = r.shared_native_policy;
                    alignas(64) Q8_1Block local_mixed_p[128];
                    alignas(64) Q8_1Block local_mixed_r[128];
                    const Q8_1Block *active_mixed_q8 = mixed_q8_.data();
                    bool active_mixed_private = false;
                    bool qkv_skipped_barrier = false;

                    if (projs_[0].isTwoTermQ8Native())
                    {
                        if (post_quant.two_term_completed)
                        {
                            if (q8_corr_failed_.load(std::memory_order_relaxed))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                            else
                            {
                                const auto &qkv_packed = projs_[0].native_engine->packedWeights();
                                const int qkv_bpr_i = qkv_packed.blocks_per_row;
                                const auto qkv_bpr = static_cast<size_t>(qkv_bpr_i);
                                const Q8_1Block *p_src = mixed_q8_.data();
                                const Q8_1Block *r_src = mixed_residual_q8_.data();
                                bool use_private_tt = false;
                                if (post_quant.deferred_remote_blocks > 0 && qkv_bpr_i <= 128 &&
                                    post_quant.deferred_local_blocks * 2 <= 64)
                                {
                                    // Zero-barrier private L1d completion of remote TP Q8 blocks:
                                    // saves 1 full 28-core barrier + 2x L2 HitM copies per GDN layer!
                                    const int local_b32 = post_quant.deferred_local_blocks * 2;
                                    const int local_start = post_quant.deferred_tp_rank * local_b32;
                                    const int local_end = local_start + local_b32;
                                    const std::uint64_t def_local_mask = post_quant.deferred_local_blk32_mask;
                                    const int tid_q = omp_get_thread_num();
                                    const int nt_q = std::max(1, omp_get_num_threads());
                                    const int start_kb = (tid_q * qkv_bpr_i) / nt_q;
#if defined(__AVX512F__)
                                    const bool use_avx512_fin = (r.isa >= ISALevel::AVX512);
#else
                                    constexpr bool use_avx512_fin = false;
#endif
                                    bool local_failed = false;
                                    for (int step = 0; step < qkv_bpr_i; ++step)
                                    {
                                        int kb = start_kb + step;
                                        if (kb >= qkv_bpr_i) kb -= qkv_bpr_i;
                                        const bool local_ready =
                                            (kb >= local_start && kb < local_end) &&
                                            (def_local_mask == 0u ||
                                             (def_local_mask & (std::uint64_t{1} << (kb - local_start))) == 0u);
                                        if (local_ready)
                                        {
                                            local_mixed_p[kb] = mixed_q8_[static_cast<size_t>(kb)];
                                            local_mixed_r[kb] = mixed_residual_q8_[static_cast<size_t>(kb)];
                                        }
                                        else if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                                     r.mixed_ptr + kb * 32,
                                                     local_mixed_p[kb], local_mixed_r[kb],
                                                     post_quant.two_term_policy, use_avx512_fin))
                                        {
                                            local_failed = true;
                                        }
                                    }
                                    if (local_failed)
                                    {
                                        ok.store(false, std::memory_order_relaxed);
                                    }
                                    else
                                    {
                                        p_src = local_mixed_p;
                                        r_src = local_mixed_r;
                                        active_mixed_q8 = local_mixed_p;
                                        active_mixed_private = true;
                                        use_private_tt = true;
                                    }
                                }
                                if (ok.load(std::memory_order_relaxed))
                                {
#if defined(__aarch64__) && defined(__ARM_NEON)
                                    const auto q8_isa = cpu::native_quantised::neon_execution::instruction(
                                        cpu::native_quantised::ISAPath::AUTO);
#else
                                    const bool q8_isa = (r.isa >= ISALevel::AVX512);
#endif
                                    const bool skip_qkv_barrier =
                                        r.native_count > 0 && r.all_native_same_policy &&
                                        post_quant.two_term_policy == r.shared_native_policy;
                                    qkv_skipped_barrier = skip_qkv_barrier;
                                    const bool fuse_short_conv =
                                        skip_qkv_barrier &&
                                        r.conv_state != nullptr &&
                                        projs_[0].n == decl_.conv.channels &&
                                        (projs_[0].n % 16) == 0;
                                    struct FusedShortConvCtx
                                    {
                                        const float *input;
                                        const float *weight;
                                        const float *bias;
                                        float *output;
                                        float *conv_state;
                                        int kernel_size;
                                    };
                                    FusedShortConvCtx conv_ctx{
                                        r.proj_out_ptrs[0], r.conv_weight, r.conv_bias,
                                        r.conv_out, r.conv_state, decl_.conv.kernel_size};
                                    auto run_conv_slice = [](int c_begin, int c_end, void *uctx) noexcept {
                                        const auto *c = static_cast<const FusedShortConvCtx *>(uctx);
                                        CPUShortConvolution::executeDecodeRange(
                                            c->input, c->weight, c->bias, c->output, c->conv_state,
                                            c_begin, c_end, c->kernel_size, true);
                                    };
                                    cpu::native_quantised::cpuQ8ResidualProjectionWorkshare(
                                        qkv_packed, r.proj_out_ptrs[0], 1,
                                        std::span<const Q8_1Block>(p_src, qkv_bpr),
                                        std::span<const Q8_1Block>(r_src, qkv_bpr),
                                        q8_isa, /*reserve_last_worker=*/0, /*no_barrier=*/skip_qkv_barrier,
                                        /*already_private=*/use_private_tt,
                                        fuse_short_conv ? static_cast<void (*)(int, int, void *)>(run_conv_slice) : nullptr,
                                        fuse_short_conv ? &conv_ctx : nullptr);
                                    fused_conv_done = fuse_short_conv;
                                    mixed_q8_ready = true;
                                    mixed_q8_policy = post_quant.two_term_policy;
                                }
                            }
                        }
                        else
                        {
                            const std::uint64_t qkv_epoch = q8_corr_epoch_.load(std::memory_order_relaxed) + 1u;
                            cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                                projs_[0].native_engine->packedWeights(), r.mixed_ptr, r.proj_out_ptrs[0],
                                DeviceRowRange::fullyActive(1),
                                std::span<Q8_1Block>(mixed_q8_.data(), mixed_q8_.size()),
                                std::span<Q8_1Block>(mixed_residual_q8_.data(), mixed_residual_q8_.size()),
                                &q8_corr_failed_epoch_, qkv_epoch);
                            mixed_q8_ready = (projs_[0].k == decl_.proj.k);
                            mixed_q8_policy = projs_[0].native_engine->packedWeights().numerical_policy;
                        }
                    }
                    else if (post_quant.deferred_remote_blocks > 0 && mixed_q8_ready && decl_.proj.k <= 4096 &&
                             post_quant.deferred_local_blocks * 2 <= 64)
                    {
                        const int bpr_i = decl_.proj.k / 32;
                        const int local_b32 = post_quant.deferred_local_blocks * 2;
                        const int local_start = post_quant.deferred_tp_rank * local_b32;
                        const int local_end = local_start + local_b32;
                        const std::uint64_t def_local_mask = post_quant.deferred_local_blk32_mask;
                        const int tid_q = omp_get_thread_num();
                        const int nt_q = std::max(1, omp_get_num_threads());
                        const int start_kb = (tid_q * bpr_i) / nt_q;
                        for (int step = 0; step < bpr_i; ++step)
                        {
                            int kb = start_kb + step;
                            if (kb >= bpr_i) kb -= bpr_i;
                            const bool local_ready =
                                (kb >= local_start && kb < local_end) &&
                                (def_local_mask == 0u ||
                                 (def_local_mask & (std::uint64_t{1} << (kb - local_start))) == 0u);
                            if (local_ready)
                                local_mixed_p[kb] = mixed_q8_[static_cast<size_t>(kb)];
                            else
                                cpu::native_quantised::quantizeActivationBlock(
                                    r.mixed_ptr + kb * 32, local_mixed_p[kb], 32, post_quant.single_q8_policy);
                        }
                        active_mixed_q8 = local_mixed_p;
                        active_mixed_private = true;
                    }

                    bool overlapped_ab = false;
                    if (ok.load(std::memory_order_relaxed))
                    {
                        const bool can_overlap_fp32_ab =
                            r.native_count > 0 && r.all_native_same_policy &&
                            a_is_float && b_is_float &&
                            projs_[2].transpose_b && projs_[3].transpose_b &&
                            projs_[2].fp_weight_data != nullptr && projs_[3].fp_weight_data != nullptr &&
                            projs_[2].fp_weight_type == TensorType::FP32 &&
                            projs_[3].fp_weight_type == TensorType::FP32 &&
                            projs_[2].k == decl_.proj.k && projs_[3].k == decl_.proj.k &&
                            (projs_[2].fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                             projs_[2].fp_operand_precision == FloatingActivationOperandPrecision::FP32) &&
                            (projs_[3].fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                             projs_[3].fp_operand_precision == FloatingActivationOperandPrecision::FP32);
                        if (r.native_count > 0 && r.all_native_same_policy)
                        {
                            if (!mixed_q8_ready || mixed_q8_policy != r.shared_native_policy)
                            {
                                quantizeRowToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), decl_.proj.k, r.shared_native_policy);
                                active_mixed_q8 = mixed_q8_.data();
                                active_mixed_private = false;
                                mixed_q8_ready = true;
                                mixed_q8_policy = r.shared_native_policy;
                            }
                            const bool try_fuse_single_qkv_conv =
                                !fused_conv_done &&
                                projs_[0].isSingleQ8Native() &&
                                r.native_count > 0 &&
                                r.native_descs[0].output == r.proj_out_ptrs[0] &&
                                r.conv_state != nullptr &&
                                projs_[0].n == decl_.conv.channels &&
                                (projs_[0].n % 16) == 0;
                            struct FusedSingleConvCtx
                            {
                                const float *input;
                                const float *weight;
                                const float *bias;
                                float *output;
                                float *conv_state;
                                int kernel_size;
                            };
                            FusedSingleConvCtx sconv_ctx{
                                r.proj_out_ptrs[0], r.conv_weight, r.conv_bias,
                                r.conv_out, r.conv_state, decl_.conv.kernel_size};
                            auto run_sconv_slice = [](int c_begin, int c_end, void *uctx) noexcept {
                                const auto *c = static_cast<const FusedSingleConvCtx *>(uctx);
                                CPUShortConvolution::executeDecodeRange(
                                    c->input, c->weight, c->bias, c->output, c->conv_state,
                                    c_begin, c_end, c->kernel_size, true);
                            };
                            const bool conv_ran_in_bundle = runNativeQuantisedBundleInTeam(
                                active_mixed_q8, r.native_descs.data(), r.native_count, r.partials,
                                active_mixed_private, qkv_skipped_barrier, /*no_barrier=*/can_overlap_fp32_ab,
                                try_fuse_single_qkv_conv ? 0 : -1,
                                try_fuse_single_qkv_conv ? static_cast<void (*)(int, int, void *)>(run_sconv_slice) : nullptr,
                                try_fuse_single_qkv_conv ? &sconv_ctx : nullptr);
                            if (conv_ran_in_bundle)
                                fused_conv_done = true;
                            if (can_overlap_fp32_ab)
                            {
                                // Zero-barrier overlap of tiny FP32 A/B projections (32 rows = 256 KiB)
                                // directly into the natural slack cores of QKV+Z (cores that took no
                                // extra tail subchunk), using 4-row interleaved serial FMA (4x ILP,
                                // 0-ULP bit-identical), then one shared barrier!
                                const int nt_ab = std::max(1, omp_get_num_threads());
                                const int tid_ab = omp_get_thread_num();
                                int z_chunks = 0;
                                for (int d = 0; d < r.native_count; ++d)
                                    z_chunks += (r.native_descs[d].N + 63) / 64;
                                const int z_rem = ((z_chunks % nt_ab) * 4) % nt_ab;
                                int slack_begin = 0;
                                int slack_end = nt_ab;
                                if (qkv_skipped_barrier)
                                {
                                    const int qkv_chunks = (projs_[0].n + 63) / 64;
                                    const int qkv_rem = ((qkv_chunks % nt_ab) * 4) % nt_ab;
                                    slack_begin = qkv_rem;
                                    slack_end = nt_ab - z_rem;
                                }
                                else
                                {
                                    slack_begin = z_rem;
                                    slack_end = nt_ab;
                                }
                                const bool use_slack = (slack_end - slack_begin >= 4);
                                const int pool_begin = use_slack ? slack_begin : 0;
                                const int pool_size = use_slack ? (slack_end - slack_begin) : nt_ab;
                                if (tid_ab >= pool_begin && tid_ab < pool_begin + pool_size)
                                {
                                    const int local_tid = tid_ab - pool_begin;
                                    const int N0 = projs_[2].n;
                                    const int N1 = projs_[3].n;
                                    const int total_ab = N0 + N1;
                                    const int K = decl_.proj.k;
                                    const int r_base = total_ab / pool_size;
                                    const int r_rem = total_ab % pool_size;
                                    const int idx_begin = local_tid * r_base + std::min(local_tid, r_rem);
                                    const int idx_end = idx_begin + r_base + (local_tid < r_rem ? 1 : 0);
                                    const float *w0 = static_cast<const float *>(projs_[2].fp_weight_data);
                                    const float *w1 = static_cast<const float *>(projs_[3].fp_weight_data);
                                    float *out0 = r.proj_out_ptrs[2];
                                    float *out1 = r.proj_out_ptrs[3];
                                    int idx = idx_begin;
                                    while (idx < idx_end)
                                    {
                                        if (idx + 4 <= idx_end && idx + 4 <= N0)
                                        {
                                            dotFP32SerialFMA_4rows(
                                                r.mixed_ptr,
                                                w0 + static_cast<size_t>(idx + 0) * static_cast<size_t>(K),
                                                w0 + static_cast<size_t>(idx + 1) * static_cast<size_t>(K),
                                                w0 + static_cast<size_t>(idx + 2) * static_cast<size_t>(K),
                                                w0 + static_cast<size_t>(idx + 3) * static_cast<size_t>(K),
                                                K, out0 + idx);
                                            idx += 4;
                                        }
                                        else if (idx >= N0 && idx + 4 <= idx_end)
                                        {
                                            const int c = idx - N0;
                                            dotFP32SerialFMA_4rows(
                                                r.mixed_ptr,
                                                w1 + static_cast<size_t>(c + 0) * static_cast<size_t>(K),
                                                w1 + static_cast<size_t>(c + 1) * static_cast<size_t>(K),
                                                w1 + static_cast<size_t>(c + 2) * static_cast<size_t>(K),
                                                w1 + static_cast<size_t>(c + 3) * static_cast<size_t>(K),
                                                K, out1 + c);
                                            idx += 4;
                                        }
                                        else if (idx < N0)
                                        {
                                            out0[idx] = dotFP32SerialFMA(
                                                r.mixed_ptr, w0 + static_cast<size_t>(idx) * static_cast<size_t>(K), K);
                                            ++idx;
                                        }
                                        else
                                        {
                                            const int c = idx - N0;
                                            out1[c] = dotFP32SerialFMA(
                                                r.mixed_ptr, w1 + static_cast<size_t>(c) * static_cast<size_t>(K), K);
                                            ++idx;
                                        }
                                    }
                                }
                                cpu::retainedTeamBarrier();
                                overlapped_ab = true;
                            }
                        }
                        else if (r.native_count > 0)
                        {
                            for (int i = 0; i < 4; ++i)
                            {
                                if (!projs_[i].isSingleQ8Native())
                                    continue;
                                const auto pol = projs_[i].native_engine->packedWeights().numerical_policy;
                                if (!mixed_q8_ready || mixed_q8_policy != pol || projs_[i].k != decl_.proj.k)
                                {
                                    quantizeRowToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), projs_[i].k, pol);
                                    mixed_q8_ready = (projs_[i].k == decl_.proj.k);
                                    mixed_q8_policy = pol;
                                }
                                FusedGemvDesc d{
                                    .packed = &projs_[i].native_engine->packedWeights(),
                                    .output = r.proj_out_ptrs[i],
                                    .bias = nullptr,
                                    .N = projs_[i].n,
                                    .policy_n = projs_[i].policy_n};
                                runNativeQuantisedBundleInTeam(mixed_q8_.data(), &d, 1, r.partials);
                            }
                        }
                    }
                    mark(2);

                    if (ok.load(std::memory_order_relaxed) && !overlapped_ab)
                    {
                        bool paired_ab_done = false;
                        if (a_is_float && b_is_float)
                        {
                            paired_ab_done = runPairedFloatGemvInTeam(
                                r.mixed_ptr, projs_[2], r.proj_out_ptrs[2], projs_[3], r.proj_out_ptrs[3], r.rounded_a, r.isa);
                        }
                        for (int i = 0; i < 4; ++i)
                        {
                            if (projs_[i].isSingleQ8Native() || projs_[i].isTwoTermQ8Native())
                                continue;
                            if (paired_ab_done && (i == 2 || i == 3))
                                continue;
                            if (!runFloatGemvInTeam(
                                    r.mixed_tensor, r.mixed_ptr, projs_[i],
                                    r.proj_out_tensors[i], r.proj_out_ptrs[i],
                                    r.rounded_a, &float_status_, workspace_, r.isa))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                    }
                }
                mark(3);

                // 3. ShortConv1d (M=1 decode, nested-safe workshare; skipped when fused into qkv!).
                if (ok.load(std::memory_order_relaxed) && !fused_conv_done)
                {
                    if (!conv_kernel_->forward(
                            r.proj_out_ptrs[0], r.conv_weight, r.conv_bias,
                            r.conv_out, r.conv_state, 1, decl_.conv.channels, decl_.conv.kernel_size, true))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
                mark(4);

                // 4+5. GDN Recurrence + optional fused GatedRMSNorm + out_proj_q8_ quantization
                //      in L1d (eliminates 30 full 28-core barriers + rec_out cache roundtrip/tok).
                const bool fuse_gn_q8 =
                    out_proj_.isSingleQ8Native() &&
                    (r.gn_norm_dim % 64u) == 0u &&
                    out_proj_.k == static_cast<int>(r.gn_feature_dim);
                const auto out_policy = fuse_gn_q8
                    ? out_proj_.native_engine->packedWeights().numerical_policy
                    : CPUProjectionNumericalPolicy::BackendNative;
                const bool fuse_gn_into_rec =
                    (r.gn_groups == decl_.rec.n_heads) &&
                    (r.gn_norm_dim == static_cast<size_t>(decl_.rec.d_v));
                struct GatedNormFuseCtx
                {
                    float *rec_out;
                    const float *gate_z;
                    const float *gn_gamma;
                    size_t gn_norm_dim;
                    size_t gn_gamma_period;
                    float eps;
                    bool subtract_one;
                    decltype(gn.gate_activation) gate_activation;
                    bool fuse_q8;
                    Q8_1Block *q8_dst;
                    CPUProjectionNumericalPolicy q8_policy;
                };
                GatedNormFuseCtx gn_fuse_ctx{
                    r.rec_out, r.proj_out_ptrs[1], r.gn_gamma,
                    r.gn_norm_dim, r.gn_gamma_period,
                    gn.eps, gn.subtract_one, gn.gate_activation,
                    fuse_gn_q8, out_proj_q8_.data(), out_policy};
                auto gn_post_head = [](int head, void *user_ctx) {
                    const auto *c = static_cast<const GatedNormFuseCtx *>(user_ctx);
                    const size_t offset = static_cast<size_t>(head) * c->gn_norm_dim;
                    applyCPUGatedRMSNormGroup(
                        c->rec_out, c->gate_z, c->gn_gamma, c->rec_out,
                        offset, c->gn_norm_dim, c->gn_gamma_period,
                        c->eps, c->subtract_one, c->gate_activation);
                    if (c->fuse_q8)
                    {
                        const size_t kb_base = offset / 32u;
                        const size_t gn_pairs = c->gn_norm_dim / 64u;
                        for (size_t p = 0; p < gn_pairs; ++p)
                        {
                            const size_t kb = kb_base + p * 2u;
                            cpu::native_quantised::quantizeTwoActivationBlocks(
                                c->rec_out + offset + p * 64u,
                                c->q8_dst[kb], c->q8_dst[kb + 1u], c->q8_policy);
                        }
                    }
                };
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!rec_kernel_->executeMergedDecodeInTeam(
                            r.conv_out, decl_.conv.channels,
                            r.proj_out_ptrs[2], r.proj_out_ptrs[3],
                            r.a_log, r.dt_bias,
                            r.rec_out, r.rec_state,
                            decl_.rec.n_k_heads, decl_.rec.n_heads, decl_.rec.d_k, decl_.rec.d_v,
                            decl_.rec.global_v_head_offset, decl_.rec.use_qk_l2norm,
                            fuse_gn_into_rec ? static_cast<void (*)(int, void *)>(gn_post_head) : nullptr,
                            fuse_gn_into_rec ? &gn_fuse_ctx : nullptr))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
                mark(5);

                // 5+6. Fallback unfused GatedRMSNorm (when group geometry != head geometry) + ssm_out.
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!fuse_gn_into_rec)
                    {
                        const size_t gn_pairs = r.gn_norm_dim / 64u;
#pragma omp for schedule(static)
                        for (int g = 0; g < r.gn_groups; ++g)
                        {
                            const size_t offset = static_cast<size_t>(g) * r.gn_norm_dim;
                            applyCPUGatedRMSNormGroup(
                                r.rec_out, r.proj_out_ptrs[1], r.gn_gamma, r.rec_out,
                                offset, r.gn_norm_dim, r.gn_gamma_period,
                                gn.eps, gn.subtract_one, gn.gate_activation);
                            if (fuse_gn_q8)
                            {
                                const size_t kb_base = offset / 32u;
                                for (size_t p = 0; p < gn_pairs; ++p)
                                {
                                    const size_t kb = kb_base + p * 2u;
                                    cpu::native_quantised::quantizeTwoActivationBlocks(
                                        r.rec_out + offset + p * 64u,
                                        out_proj_q8_[kb], out_proj_q8_[kb + 1u], out_policy);
                                }
                            }
                        }
                    }

                    if (out_proj_.isSingleQ8Native())
                    {
                        if (!fuse_gn_q8)
                        {
                            quantizeRowToQ8InTeam(r.rec_out, out_proj_q8_.data(), out_proj_.k,
                                                  out_proj_.native_engine->packedWeights().numerical_policy);
                        }
                        FusedGemvDesc d{
                            .packed = &out_proj_.native_engine->packedWeights(),
                            .output = r.out_proj_dst,
                            .bias = nullptr,
                            .N = out_proj_.n,
                            .policy_n = out_proj_.policy_n};
                        runNativeQuantisedBundleInTeam(out_proj_q8_.data(), &d, 1, r.partials, false, true);
                    }
                    else
                    {
                        if (!runFloatGemvInTeam(
                                r.out_proj_in_tensor, r.rec_out, out_proj_,
                                r.out_proj_c_tensor, r.out_proj_dst,
                                r.rounded_a, &float_status_, workspace_, r.isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                }
                mark(6);
            };
            OMP_LAYER_PARALLEL(run_team(););

            if (!already_in_team || omp_get_thread_num() == 0)
            {
                if (r.detail_timing && ok.load(std::memory_order_relaxed))
                {
                    const auto ns = [&](size_t a, size_t b) {
                        return static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(ts[b] - ts[a]).count());
                    };
                    PerfStatsCollector::recordTimingNs("mk_sub", "gdn_1_hc", ns(0, 1), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "gdn_2_qkvz", ns(1, 2), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "gdn_3_ab", ns(2, 3), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "gdn_4_conv", ns(3, 4), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "gdn_5_rec", ns(4, 5), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "gdn_6_norm_out", ns(5, 6), "decode", "cpu");
                }

                if (ok.load(std::memory_order_relaxed) && r.kernel_stats)
                {
                    PerfStatsCollector::addCounter(
                        "kernel", "cpu_retained_gdn_megakernel_calls", 1.0, "decode", "cpu",
                        {{"n_heads", std::to_string(decl_.rec.n_heads)},
                         {"isa", isaLevelName(r.isa)}});
                }
            }
            return ok.load(std::memory_order_relaxed);
        }

    private:
        /** @brief Immutable per-step pointers/flags resolved once on thread 0 before the retained team. */
        struct TeamResolvedState
        {
            std::span<float> partials{};
            float *rounded_a = nullptr;
            const TensorBase *mixed_tensor = nullptr;
            const float *mixed_ptr = nullptr;
            std::array<TensorBase *, 4> proj_out_tensors{};
            std::array<float *, 4> proj_out_ptrs{};
            const float *conv_weight = nullptr;
            const float *conv_bias = nullptr;
            float *conv_out = nullptr;
            float *conv_state = nullptr;
            const float *a_log = nullptr;
            const float *dt_bias = nullptr;
            float *rec_out = nullptr;
            float *rec_state = nullptr;
            const float *gn_gamma = nullptr;
            size_t gn_feature_dim = 0;
            size_t gn_norm_dim = 0;
            size_t gn_gamma_period = 0;
            int gn_groups = 0;
            TensorBase *out_proj_c_tensor = nullptr;
            float *out_proj_dst = nullptr;
            const TensorBase *out_proj_in_tensor = nullptr;
            std::array<FusedGemvDesc, 4> native_descs{};
            int native_count = 0;
            CPUProjectionNumericalPolicy shared_native_policy = CPUProjectionNumericalPolicy::BackendNative;
            bool all_native_same_policy = true;
            CPUHCLocalPrefix::ResolvedPointers hc_ptrs{};
            ISALevel isa = ISALevel::Scalar;
            bool detail_timing = false;
            bool kernel_stats = false;
        };
        TeamResolvedState team_resolved_{};
        bool team_resolved_valid_ = false;
        int team_resolved_max_threads_ = 0;
        bool team_resolved_perf_enabled_ = false;
        bool qkv_two_term_validated_ = false;
        std::atomic<bool> team_ok_{true};
        std::atomic<bool> q8_corr_failed_{false};
        std::atomic<std::uint64_t> q8_corr_epoch_{0};
        std::atomic<std::uint64_t> q8_corr_failed_epoch_{0};
        CPUHCLocalPrefix hc_;
        CPUGDNDeclaration decl_;
        ContractedStageMetadata meta_;
        CPUShortConvolution *conv_kernel_ = nullptr;
        CPUGatedDeltaNet *rec_kernel_ = nullptr;
        std::array<CPUProjectionHandle, 4> projs_{};
        CPUProjectionHandle out_proj_;
        AlignedVector<Q8_1Block> mixed_q8_;
        AlignedVector<Q8_1Block> mixed_residual_q8_;
        AlignedVector<Q8_1Block> out_proj_q8_;
        size_t required_partials_floats_ = 0;
        size_t max_rounded_a_floats_ = 0;
        AlignedVector<float> fallback_partials_;
        AlignedVector<float> fallback_rounded_a_;
        float float_status_ = 1.0f;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

    // =========================================================================
    // Megakernel 2: RetainedCPUQSAAttentionStage (Single-OMP QSA Attention Layer)
    // =========================================================================

    template <typename BlockType>
    inline void quantizeFP32ToQ16BlocksSerial(const float *src_data, void *dst_blocks,
                                              size_t total_elements, size_t n_blocks) noexcept
    {
        constexpr size_t BLOCK_SIZE = BlockType::BLOCK_SIZE;
        BlockType *blocks = static_cast<BlockType *>(dst_blocks);
        for (size_t block_idx = 0; block_idx < n_blocks; ++block_idx)
        {
            const size_t offset = block_idx * BLOCK_SIZE;
            const size_t count = std::min(BLOCK_SIZE, total_elements - offset);
            BlockType &block = blocks[block_idx];
            float max_abs = 0.0f;
            for (size_t i = 0; i < count; ++i)
                max_abs = std::max(max_abs, std::abs(src_data[offset + i]));
            const float d = (max_abs > 1e-10f) ? (max_abs / 32767.0f) : 0.0f;
            block.d = d;
            int64_t sum_i64 = 0;
            if (d > 1e-10f)
            {
                const float inv_d = 1.0f / d;
                for (size_t i = 0; i < count; ++i)
                {
                    const float scaled = src_data[offset + i] * inv_d;
                    const float clamped = std::max(-32767.0f, std::min(32767.0f, scaled));
                    const int16_t quantized = static_cast<int16_t>(std::round(clamped));
                    block.qs[i] = quantized;
                    sum_i64 += static_cast<int64_t>(quantized);
                }
            }
            else
            {
                for (size_t i = 0; i < count; ++i)
                    block.qs[i] = 0;
            }
            for (size_t i = count; i < BLOCK_SIZE; ++i)
                block.qs[i] = 0;
            block.sum_qs = static_cast<int32_t>(sum_i64);
        }
    }

    inline bool quantizeFP32ToQ16ScratchSerial(Q16_1Tensor &dst, void *raw_blocks, const float *src_data) noexcept
    {
        if (!src_data || !raw_blocks)
            return false;
        const size_t total_elements = dst.rows() * dst.cols();
        const auto bs_enum = dst.q16_block_size();
        const size_t bs = static_cast<size_t>(bs_enum);
        const size_t n_blocks = (total_elements + bs - 1) / bs;
        switch (bs_enum)
        {
        case Q16BlockSize::BLOCK_32:
            quantizeFP32ToQ16BlocksSerial<Q16_1Block>(src_data, raw_blocks, total_elements, n_blocks);
            return true;
        case Q16BlockSize::BLOCK_64:
            quantizeFP32ToQ16BlocksSerial<Q16_1Block_64>(src_data, raw_blocks, total_elements, n_blocks);
            return true;
        case Q16BlockSize::BLOCK_128:
            quantizeFP32ToQ16BlocksSerial<Q16_1Block_128>(src_data, raw_blocks, total_elements, n_blocks);
            return true;
        default:
            return false;
        }
    }

    struct CPUQSADeclaration
    {
        FusedQKVGEMMStage::Params qkv;
        QGateSplitStage::Params split;
        std::optional<QKNormStage::Params> q_norm;
        std::optional<QKNormStage::Params> k_norm;
        RoPEStage::Params rope;
        QwenSparseAttentionStage::Params replay_stage;
        KVCacheAppendStage::Params kv_append;
        GEMMStage::Params key_proj;
        std::optional<GEMMStage::Params> query_proj;
        QwenSparseAttentionStage::Params indexer_stage;
        QwenSparseAttentionStage::Params attn_stage;
        std::optional<QwenSparseAttentionStage::Params> commit_stage;
        AttentionOutputGateStage::Params gate;
        GEMMStage::Params wo;
    };

    class RetainedCPUQSAAttentionStage final : public IComputeStage, public IWorkspaceConsumer, public ICPURetainedIdlePrefetch
    {
    public:
        RetainedCPUQSAAttentionStage(const CPUHCRegionNodes &hc_region,
                                     CPUQSADeclaration decl,
                                     ContractedStageMetadata meta,
                                     ITPContext *tp_ctx = nullptr)
            : IComputeStage(decl.qkv.device_id),
              hc_(decl.qkv.device_id, hc_region, tp_ctx),
              decl_(std::move(decl)),
              meta_(std::move(meta)),
              qsa_kernels_(qwen4exp::createCPUQwenSparseAttentionKernels()),
              fallback_kv_append_stage_(decl_.kv_append)
        {
            require(device().is_cpu() && qsa_kernels_ != nullptr,
                    "RetainedCPUQSAAttentionStage requires CPU QSA kernels");
            const auto &qkv = decl_.qkv;
            qkv_projs_[0].bindFromRef(qkv.wq, qkv.prepared_store, *qkv.prepared_ref_q,
                                      qkv.n_q, qkv.k, qkv.original_output_slice_q);
            qkv_projs_[1].bindFromRef(qkv.wk, qkv.prepared_store, *qkv.prepared_ref_k,
                                      qkv.n_k, qkv.k, qkv.original_output_slice_k);
            qkv_projs_[2].bindFromRef(qkv.wv, qkv.prepared_store, *qkv.prepared_ref_v,
                                      qkv.n_v, qkv.k, qkv.original_output_slice_v);
            key_proj_.bindFromGEMMParams(decl_.key_proj);
            if (decl_.query_proj)
            {
                query_proj_.emplace().bindFromGEMMParams(*decl_.query_proj);
                if (decl_.query_proj->projection_row_work)
                {
                    query_proj_row_work_ = std::make_unique<ProjectionRowWorkBinding>(
                        *decl_.query_proj->projection_row_work,
                        device(),
                        1,
                        decl_.query_proj->verifier_row_range,
                        decl_.query_proj->request_rows);
                }
            }
            wo_proj_.bindFromGEMMParams(decl_.wo);

            if (decl_.q_norm)
                q_norm_kernel_ = llaminar::v2::kernels::KernelFactory::getOrCreateRMSNorm(
                    dynamic_cast<const TensorBase *>(decl_.q_norm->input), device());
            if (decl_.k_norm)
                k_norm_kernel_ = llaminar::v2::kernels::KernelFactory::getOrCreateRMSNorm(
                    dynamic_cast<const TensorBase *>(decl_.k_norm->input), device());

            const auto &idx = std::get<QwenSparseAttentionStage::Indexer>(decl_.indexer_stage.operation);
            indexer_freqs_ = qwen4exp::makeQwenSparsePowerFrequencies(idx.ropeTheta, idx.rotaryDim);
            key_neg_log_theta_ = -std::log(decl_.rope.theta_base);

            const int eff_rotary = (decl_.rope.partial_rotary_factor > 0.0f &&
                                    decl_.rope.partial_rotary_factor < 1.0f)
                ? static_cast<int>(std::round(decl_.rope.head_dim * decl_.rope.partial_rotary_factor))
                : decl_.rope.head_dim;
            rope_eff_rotary_ = eff_rotary;
            const auto angle_layout = primitives::rope_angle_layout(1, eff_rotary / 2);
            rope_angle_storage_.resize(angle_layout.bytes);

            mixed_q8_.resize(static_cast<size_t>((qkv.k + 31) / 32));
            wo_q8_.resize(static_cast<size_t>((decl_.wo.k + 31) / 32));

            required_partials_floats_ = std::max({
                hc_.maxPartialFloats(),
                maxPartialFloatsForHandle(qkv_projs_[0]),
                maxPartialFloatsForHandle(qkv_projs_[1]),
                maxPartialFloatsForHandle(qkv_projs_[2]),
                maxPartialFloatsForHandle(key_proj_),
                query_proj_ ? maxPartialFloatsForHandle(*query_proj_) : size_t{0},
                maxPartialFloatsForHandle(wo_proj_)});
            if (required_partials_floats_ > 0)
                meta_.workspace_reqs.merge(cpuProjectionPartialWorkspaceRequirements(required_partials_floats_));
            max_rounded_a_floats_ = static_cast<size_t>(std::max({hc_.maxFloatK(), qkv.k, decl_.wo.k}));
            meta_.workspace_reqs.buffers.push_back(
                {kCPUMegakernelRoundedA, max_rounded_a_floats_ * sizeof(float), 64});

            // Pre-allocate persistent 1-row Q16_1 scratch tensors when cache is Q16_1
            // so M=1 decode performs zero heap allocations during KV append.
            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            if (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1)
            {
                const size_t kv_dim = decl_.kv_append.K->cols();
                const auto bs = optimal_q16_block_size(decl_.kv_append.head_dim);
                q16_k_scratch_ = std::make_unique<Q16_1Tensor>(std::vector<size_t>{1u, kv_dim}, bs);
                q16_v_scratch_ = std::make_unique<Q16_1Tensor>(std::vector<size_t>{1u, kv_dim}, bs);
            }
        }

        ComputeStageType type() const override { return ComputeStageType::GEMM_FUSED_QKV; }
        std::string name() const override { return "retained_cpu_qsa_megakernel"; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
        StageBufferContract bufferContract() const override { return meta_.contract; }
        StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }
        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override { return meta_.workspace_reqs; }
        void bindWorkspace(DeviceWorkspaceManager *ws) override
        {
            workspace_ = ws;
            team_resolved_valid_ = false;
            if (query_proj_row_work_ && ws)
                query_proj_row_work_->prepare(ws, nullptr);
        }
        void unbindWorkspace() override { workspace_ = nullptr; team_resolved_valid_ = false; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        bool hasDynamicParams() const override { return true; }
        bool supportsDeviceResidentDynamicPositionReplay() const override { return true; }
        void updateDynamicParams(int pos_offset, int seq_len) override
        {
            decl_.rope.pos_offset = pos_offset;
            decl_.rope.seq_len = seq_len;
            decl_.rope.position_ids = nullptr;
            position_ids_cache_.clear();
        }
        void updateDynamicPositionIds(const int *position_ids, int seq_len) override
        {
            decl_.rope.seq_len = seq_len;
            position_ids_cache_.clear();
            if (position_ids && seq_len > 0)
            {
                position_ids_cache_.assign(position_ids, position_ids + seq_len);
                decl_.rope.position_ids = position_ids_cache_.data();
                decl_.rope.pos_offset = position_ids_cache_.front();
            }
            else
            {
                decl_.rope.position_ids = nullptr;
                decl_.rope.pos_offset = 0;
            }
        }
        void resetSessionState() override
        {
            IComputeStage::resetSessionState();
            team_resolved_valid_ = false;
            decl_.rope.pos_offset = 0;
            decl_.rope.position_ids = nullptr;
            position_ids_cache_.clear();
        }
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addOutput("attn_proj", decl_.wo.C, 1, decl_.wo.n);
            return info;
        }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return CPURetainedTeamMode::CollectiveTeam;
        }

        void prefetchIdleDuringPredecessor(
            int tid, int nt, const std::atomic<std::uint64_t> &done_gen,
            std::uint64_t target_gen) const noexcept override
        {
            hc_.prefetchIdleDuringPredecessor(tid, nt, done_gen, target_gen);
        }

        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            const ISALevel cur_isa = activeISALevel();
            const int cur_threads = std::max(1, omp_get_max_threads());
            hc_.preparePrefetchPlan(cur_threads);
            const bool cur_detail =
                PerfStatsCollector::isDomainEnabled("mk_sub") ||
                PerfStatsCollector::isDomainEnabled("stage_cpu_detail");
            const bool cur_kernel = PerfStatsCollector::isDomainEnabled("kernel");
            const bool cur_perf = cur_detail || cur_kernel;
            if (team_resolved_valid_ && team_resolved_.isa == cur_isa &&
                team_resolved_max_threads_ == cur_threads)
            {
                if (cur_perf || team_resolved_perf_enabled_)
                {
                    team_resolved_.detail_timing = cur_detail;
                    team_resolved_.kernel_stats = cur_kernel;
                    team_resolved_perf_enabled_ = cur_perf;
                }
                team_resolved_.rope_pos = decl_.rope.position_ids ? decl_.rope.position_ids[0] : decl_.rope.pos_offset;
                if (decl_.query_proj && query_proj_row_work_ && !query_proj_row_work_->prepared())
                    query_proj_row_work_->prepare(workspace_, nullptr);
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }
            auto &r = team_resolved_;
            r.partials = {};
            if (workspace_)
                r.partials = CPUInvocationWorkspace::available<float>(workspace_, kCPUProjectionPartials);
            if (r.partials.size() < required_partials_floats_)
            {
                const size_t need = std::max(required_partials_floats_, kDefaultPartialScratchFloats);
                if (fallback_partials_.size() < need)
                    fallback_partials_.resize(need);
                r.partials = std::span<float>(fallback_partials_.data(), fallback_partials_.size());
            }
            r.rounded_a = nullptr;
            if (workspace_)
            {
                auto ws_ra = CPUInvocationWorkspace::available<float>(workspace_, kCPUMegakernelRoundedA);
                if (ws_ra.size() >= max_rounded_a_floats_)
                    r.rounded_a = ws_ra.data();
            }
            if (!r.rounded_a)
            {
                if (fallback_rounded_a_.size() < max_rounded_a_floats_)
                    fallback_rounded_a_.resize(max_rounded_a_floats_);
                r.rounded_a = fallback_rounded_a_.data();
            }
            if (decl_.query_proj && query_proj_row_work_ && !query_proj_row_work_->prepared())
                query_proj_row_work_->prepare(workspace_, nullptr);

            r.mixed_tensor = dynamic_cast<const TensorBase *>(decl_.qkv.input);
            r.mixed_ptr = r.mixed_tensor->data();
            r.q_raw_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_q);
            r.k_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_k);
            r.v_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_v);
            auto *q_split_tensor = dynamic_cast<TensorBase *>(decl_.split.output_q);
            auto *gate_split_tensor = dynamic_cast<TensorBase *>(decl_.split.output_gate);
            r.key_out_tensor = dynamic_cast<TensorBase *>(decl_.key_proj.C);
            r.query_out_tensor = decl_.query_proj ? dynamic_cast<TensorBase *>(decl_.query_proj->C) : nullptr;
            r.q_raw_ptr = r.q_raw_tensor->mutable_data();
            r.k_ptr = r.k_tensor->mutable_data();
            r.v_ptr = r.v_tensor->mutable_data();
            r.q_split_ptr = q_split_tensor->mutable_data();
            r.gate_split_ptr = gate_split_tensor->mutable_data();
            r.key_out_ptr = r.key_out_tensor->mutable_data();
            r.query_out_ptr = r.query_out_tensor ? r.query_out_tensor->mutable_data() : nullptr;

            const auto &idx = std::get<QwenSparseAttentionStage::Indexer>(decl_.indexer_stage.operation);
            const auto &sel = std::get<QwenSparseAttentionStage::SelectedAttention>(decl_.attn_stage.operation);
            const auto *commit_op = decl_.commit_stage
                ? &std::get<QwenSparseAttentionStage::CommitPartial>(decl_.commit_stage->operation)
                : nullptr;

            r.replay_ptr = reinterpret_cast<qwen4exp::QwenSparseReplay *>(
                bindingIntPtr(decl_.replay_stage.replay));
            r.rope_pos = decl_.rope.position_ids ? decl_.rope.position_ids[0] : decl_.rope.pos_offset;
            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            r.kv_is_q16 = (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1);
            r.kv_is_aq8 = (k_prec == ActivationPrecision::AQ8);
            r.q16_k_raw = (r.kv_is_q16 && q16_k_scratch_) ? q16_k_scratch_->raw_mutable_data() : nullptr;
            r.q16_v_raw = (r.kv_is_q16 && q16_v_scratch_) ? q16_v_scratch_->raw_mutable_data() : nullptr;
            r.q_gamma_ptr = (decl_.q_norm && decl_.q_norm->gamma)
                ? dynamic_cast<const TensorBase *>(decl_.q_norm->gamma)->data()
                : nullptr;
            r.k_gamma_ptr = (decl_.k_norm && decl_.k_norm->gamma)
                ? dynamic_cast<const TensorBase *>(decl_.k_norm->gamma)->data()
                : nullptr;
            r.isa = activeISALevel();
            r.attn_out_ptr = bindingFloatPtr(sel.output);
            r.sel_query_ptr = bindingConstFloatPtr(sel.query);
            r.sel_selected_ptr = bindingConstIntPtr(sel.selected);
            r.sel_selected_count_ptr = bindingConstIntPtr(sel.selectedCount);
            r.sel_gate_ptr = sel.gate ? bindingConstFloatPtr(*sel.gate) : nullptr;
            r.commit_prior_ptr = commit_op ? bindingConstFloatPtr(commit_op->priorPartial) : nullptr;
            r.commit_raw_ptr = commit_op ? bindingConstFloatPtr(commit_op->rawKey) : nullptr;
            r.commit_accepted_ptr = commit_op ? resolveIntInputPtr(commit_op->acceptedRows) : nullptr;
            r.commit_out_ptr = commit_op ? bindingFloatPtr(commit_op->outputPartial) : nullptr;
            r.gate_in_ptr = dynamic_cast<const TensorBase *>(decl_.gate.gate)->data();
            r.gate_out_ptr = dynamic_cast<TensorBase *>(decl_.gate.output)->mutable_data();
            r.gate_cols = decl_.gate.feature_dim;
            r.wo_c_tensor = dynamic_cast<TensorBase *>(decl_.wo.C);
            r.wo_dst = r.wo_c_tensor->mutable_data();
            r.wo_in_tensor = dynamic_cast<const TensorBase *>(decl_.wo.A);

            const bool no_ranking = (idx.queryDemand == qwen4exp::QwenSparseQueryDemand::ProvenNoRanking);
            r.indexer_args = qwen4exp::QwenSparseIndexer{
                .replay = r.replay_ptr,
                .query = no_ranking ? nullptr : bindingConstFloatPtr(idx.query),
                .raw_keys = bindingConstFloatPtr(idx.rawKey),
                .partial_keys = bindingConstFloatPtr(idx.priorPartial),
                .pooled_keys = bindingFloatPtr(idx.pooledKeys),
                .query_norm = no_ranking ? nullptr : idx.queryNorm.tensor->data(),
                .key_norm = idx.keyNorm.tensor->data(),
                .cosine = idx.cosine ? idx.cosine->tensor->data() : nullptr,
                .sine = idx.sine ? idx.sine->tensor->data() : nullptr,
                .prepared_query = no_ranking ? nullptr : bindingFloatPtr(idx.preparedQuery),
                .scores = no_ranking ? nullptr : bindingFloatPtr(idx.scores),
                .selected = bindingIntPtr(idx.selected),
                .selected_count = bindingIntPtr(idx.selectedCount),
                .row_capacity = decl_.indexer_stage.rowCapacity,
                .token_capacity = decl_.indexer_stage.tokenCapacity,
                .block_capacity = idx.blockCapacity,
                .position_capacity = idx.positionCapacity,
                .rotary_dim = idx.rotaryDim,
                .norm_epsilon = idx.epsilon,
                .representation = idx.representation,
                .rotary_source = idx.rotarySource,
                .rope_theta = idx.ropeTheta,
                .inverse_frequencies = indexer_freqs_,
                .transaction_prior = nullptr,
                .pool_selection = idx.poolSelection,
                .query_demand = idx.queryDemand,
            };
            r.hc_ptrs = hc_.resolvePointers();
            r.isa = cur_isa;
            r.detail_timing = cur_perf &&
                (PerfStatsCollector::isDomainEnabled("mk_sub") ||
                 PerfStatsCollector::isDomainEnabled("stage_cpu_detail"));
            r.kernel_stats = cur_perf && PerfStatsCollector::isDomainEnabled("kernel");
            team_resolved_max_threads_ = cur_threads;
            team_resolved_perf_enabled_ = cur_perf;
            team_resolved_valid_ = true;
            team_ok_.store(true, std::memory_order_relaxed);
        }

        bool execute(IDeviceContext *ctx) override
        {
            if (!ctx || ctx->deviceId() != device())
                return false;

            const bool already_in_team = ::llaminar::v2::inLexicalWorkshare();
            if (!already_in_team)
                prepareForRetainedTeam(ctx);

            const auto &r = team_resolved_;
            const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage.operation);
            const auto &sel = std::get<QwenSparseAttentionStage::SelectedAttention>(decl_.attn_stage.operation);
            const auto *commit_op = decl_.commit_stage
                ? &std::get<QwenSparseAttentionStage::CommitPartial>(decl_.commit_stage->operation)
                : nullptr;
            const auto angles = primitives::carve_rope_angle_rows(
                std::span<std::byte>(rope_angle_storage_.data(), rope_angle_storage_.size()),
                1, rope_eff_rotary_ / 2);

            auto &shared_kv_view = team_kv_view_;
            using Clock = std::chrono::steady_clock;
            std::array<Clock::time_point, 8> ts{};
            auto mark = [&](size_t idx_t) noexcept {
                if (r.detail_timing && omp_get_thread_num() == 0)
                    ts[idx_t] = Clock::now();
            };
            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);

            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                mark(0);
                // Overlap replay metadata + RoPE single-position angle precompute with HC prefix
                // (hc_.executeInTeam has multiple internal barriers before QKV/RoPE consume these).
#pragma omp single nowait
                {
                    int cpu_cursor = prep.cache.ring_head(prep.layer, prep.sequence);
                    int cpu_count = prep.cache.get_cached_tokens(prep.layer, prep.sequence);
                    qwen4exp::QwenSparsePreAppendSequenceView seq_view{};
                    seq_view.capacity = decl_.replay_stage.tokenCapacity;
                    seq_view.cursor = &cpu_cursor;
                    seq_view.cached_tokens = &cpu_count;
                    seq_view.encoding = qwen4exp::QwenSparseRingCursor::OldestRow;
                    const auto *pos_input = std::get_if<Qwen4ExpIntInput>(&prep.positionIds);
                    const int first_pos = pos_input
                        ? 0
                        : std::get<QwenSparseAttentionStage::PrepareReplay::ContiguousPositions>(prep.positionIds).first;
                    qsa_kernels_->prepareReplay(
                        {seq_view,
                         prep.liveRows ? resolveIntInputPtr(*prep.liveRows) : nullptr,
                         pos_input ? resolveIntInputPtr(*pos_input) : nullptr,
                         r.replay_ptr, nullptr, decl_.replay_stage.rowCapacity, first_pos},
                        nullptr);

                    team_run_query_proj_ = false;
                    if (decl_.query_proj)
                    {
                        if (query_proj_row_work_)
                        {
                            query_proj_row_work_->requirePrepared(workspace_, nullptr);
                            query_proj_row_work_->requirePublishedInputs();
                            const cpu::native_quantised::CPUProjectionRowGrid grid(
                                1, &query_proj_row_work_->work());
                            team_run_query_proj_ = grid.active(0);
                        }
                        else
                        {
                            team_run_query_proj_ = true;
                        }
                    }
                    if (r.rope_pos >= 0 && rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0)
                    {
                        primitives::prepare_rope_single_position_angles(
                            rope_eff_rotary_, r.rope_pos, decl_.rope.theta_base, angles);
                    }
                }

                // Determine shared SingleQ8 policy from always-active QKV/key projections so HC can
                // fuse mixed_q8_ publication in L1d without waiting on team_run_query_proj_.
                CPUProjectionNumericalPolicy shared_policy = CPUProjectionNumericalPolicy::BackendNative;
                bool shared_policy_set = false;
                auto probePolicy = [&](const CPUProjectionHandle &h) {
                    if (!shared_policy_set && h.isSingleQ8Native())
                    {
                        shared_policy = h.native_engine->packedWeights().numerical_policy;
                        shared_policy_set = true;
                    }
                };
                probePolicy(qkv_projs_[0]);
                probePolicy(qkv_projs_[1]);
                probePolicy(qkv_projs_[2]);
                probePolicy(key_proj_);

                // 1. HC prefix -> mixed[H] (+ fused mixed_q8_ quantization when shared SingleQ8).
                CPUHCLocalPrefix::PostReadQuant post_quant{};
                const bool want_fused_mixed_q8 =
                    shared_policy_set && r.mixed_ptr == r.hc_ptrs.read_output;
                if (want_fused_mixed_q8)
                {
                    post_quant.single_q8_dst = mixed_q8_.data();
                    post_quant.single_q8_policy = shared_policy;
                    if (decl_.qkv.k <= 4096)
                        post_quant.defer_remote_quant = true;
                }
                const cpu::native_quantised::CPUNativeQuantisedPackedWeights *const qsa_q_pf_packed =
                    qkv_projs_[0].isSingleQ8Native() ? &qkv_projs_[0].native_engine->packedWeights() : nullptr;
                auto qsa_idle_pf = [](int tid, int nt, void *uctx) noexcept {
                    const auto *p = static_cast<const cpu::native_quantised::CPUNativeQuantisedPackedWeights *>(uctx);
                    cpu::qwen4exp::prefetchIdleWorkerFirstNativeChunkL2(*p, tid, nt);
                };
                if (!hc_.executeInTeam(r.hc_ptrs, r.partials, r.rounded_a, workspace_, r.isa,
                                       nullptr, want_fused_mixed_q8 ? &post_quant : nullptr, nullptr,
                                       qsa_q_pf_packed ? static_cast<void (*)(int, int, void *)>(qsa_idle_pf) : nullptr,
                                       const_cast<cpu::native_quantised::CPUNativeQuantisedPackedWeights *>(qsa_q_pf_packed)))
                    ok.store(false, std::memory_order_relaxed);
                mark(1);

                // Build native projection bundle after hc_.executeInTeam's barriers guarantee
                // team_run_query_proj_ is published across every worker.
                const bool run_query_proj = team_run_query_proj_;
                std::array<FusedGemvDesc, 5> native_descs{};
                std::array<bool, 5> is_in_native_bundle{false, false, false, false, false};
                int native_count = 0;
                auto tryAddToBundle = [&](int slot, const CPUProjectionHandle &h, float *dst)
                {
                    if (!h.isSingleQ8Native())
                        return;
                    const auto pol = h.native_engine->packedWeights().numerical_policy;
                    if (!shared_policy_set)
                    {
                        shared_policy = pol;
                        shared_policy_set = true;
                    }
                    else if (pol != shared_policy)
                    {
                        return;
                    }
                    is_in_native_bundle[slot] = true;
                    native_descs[native_count++] = FusedGemvDesc{
                        .packed = &h.native_engine->packedWeights(),
                        .output = dst,
                        .bias = nullptr,
                        .N = h.n,
                        .policy_n = h.policy_n};
                };
                tryAddToBundle(0, qkv_projs_[0], r.q_raw_ptr);
                tryAddToBundle(1, qkv_projs_[1], r.k_ptr);
                tryAddToBundle(2, qkv_projs_[2], r.v_ptr);
                tryAddToBundle(3, key_proj_, r.key_out_ptr);
                if (run_query_proj && query_proj_)
                    tryAddToBundle(4, *query_proj_, r.query_out_ptr);

                // 2. Fused Q, K, V, qsa_key, [qsa_query] projections sharing ONE mixed_q8 quantization!
                if (ok.load(std::memory_order_relaxed))
                {
                    if (native_count > 0)
                    {
                        alignas(64) Q8_1Block local_qsa_q8[128];
                        const Q8_1Block *qsa_q8_ptr = mixed_q8_.data();
                        bool qsa_q8_private = false;
                        if (post_quant.deferred_remote_blocks > 0 && post_quant.fused_completed && decl_.qkv.k <= 4096 &&
                            post_quant.deferred_local_blocks * 2 <= 64)
                        {
                            const int bpr_i = decl_.qkv.k / 32;
                            const int local_b32 = post_quant.deferred_local_blocks * 2;
                            const int local_start = post_quant.deferred_tp_rank * local_b32;
                            const int local_end = local_start + local_b32;
                            const std::uint64_t def_local_mask = post_quant.deferred_local_blk32_mask;
                            const int tid_q = omp_get_thread_num();
                            const int nt_q = std::max(1, omp_get_num_threads());
                            const int start_kb = (tid_q * bpr_i) / nt_q;
                            for (int step = 0; step < bpr_i; ++step)
                            {
                                int kb = start_kb + step;
                                if (kb >= bpr_i) kb -= bpr_i;
                                const bool local_ready =
                                    (kb >= local_start && kb < local_end) &&
                                    (def_local_mask == 0u ||
                                     (def_local_mask & (std::uint64_t{1} << (kb - local_start))) == 0u);
                                if (local_ready)
                                    local_qsa_q8[kb] = mixed_q8_[static_cast<size_t>(kb)];
                                else
                                    cpu::native_quantised::quantizeActivationBlock(
                                        r.mixed_ptr + kb * 32, local_qsa_q8[kb], 32, post_quant.single_q8_policy);
                            }
                            qsa_q8_ptr = local_qsa_q8;
                            qsa_q8_private = true;
                        }
                        else if (!post_quant.fused_completed)
                            quantizeRowToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), decl_.qkv.k, shared_policy);
                        runNativeQuantisedBundleInTeam(qsa_q8_ptr, native_descs.data(), native_count, r.partials, qsa_q8_private);
                    }
                    bool paired_kq_done = false;
                    if (!is_in_native_bundle[3] && !key_proj_.isSingleQ8Native() &&
                        run_query_proj && query_proj_ && !is_in_native_bundle[4] && !query_proj_->isSingleQ8Native())
                    {
                        paired_kq_done = runPairedFloatGemvInTeam(
                            r.mixed_ptr, key_proj_, r.key_out_ptr, *query_proj_, r.query_out_ptr, r.rounded_a, r.isa);
                    }
                    auto runFallbackProj = [&](int slot, const CPUProjectionHandle &h, TensorBase *dst_tensor, float *dst_ptr)
                    {
                        if (is_in_native_bundle[slot])
                            return;
                        if (h.isSingleQ8Native())
                        {
                            quantizeRowToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), h.k,
                                                  h.native_engine->packedWeights().numerical_policy);
                            FusedGemvDesc d{
                                .packed = &h.native_engine->packedWeights(),
                                .output = dst_ptr,
                                .bias = nullptr,
                                .N = h.n,
                                .policy_n = h.policy_n};
                            runNativeQuantisedBundleInTeam(mixed_q8_.data(), &d, 1, r.partials);
                        }
                        else if (!runFloatGemvInTeam(
                                     r.mixed_tensor, r.mixed_ptr, h, dst_tensor, dst_ptr,
                                     r.rounded_a, &float_status_, workspace_, r.isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    };
                    runFallbackProj(0, qkv_projs_[0], r.q_raw_tensor, r.q_raw_ptr);
                    runFallbackProj(1, qkv_projs_[1], r.k_tensor, r.k_ptr);
                    runFallbackProj(2, qkv_projs_[2], r.v_tensor, r.v_ptr);
                    if (!paired_kq_done)
                    {
                        runFallbackProj(3, key_proj_, r.key_out_tensor, r.key_out_ptr);
                        if (run_query_proj && query_proj_)
                            runFallbackProj(4, *query_proj_, r.query_out_tensor, r.query_out_ptr);
                    }
                }
                mark(2);

                // 3+4+5. Fused QGateSplit + Q_RMSNorm + K_RMSNorm + RoPE in ONE parallel loop
                //        (collapses 4 team barriers -> 1 barrier while keeping each head hot in L1d!).
                if (ok.load(std::memory_order_relaxed))
                {
                    const int nh = decl_.split.n_heads;
                    const int hd = decl_.split.head_dim;
                    const int nkh_norm = (decl_.k_norm && r.k_gamma_ptr) ? decl_.k_norm->n_heads : 0;
                    const int nkh_rope = (r.rope_pos >= 0 && !decl_.rope.skip_k) ? decl_.rope.n_kv_heads : 0;
                    const int nkh_total = std::max(nkh_norm, nkh_rope);
                    const int total_heads = nh + nkh_total;
                    const float q_eps = decl_.q_norm ? decl_.q_norm->eps : 1e-6f;
                    const float k_eps = decl_.k_norm ? decl_.k_norm->eps : 1e-6f;
                    const bool do_fused_rope =
                        r.rope_pos >= 0 &&
                        rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0 &&
                        decl_.rope.n_heads == nh &&
                        decl_.rope.head_dim == hd &&
                        (!decl_.k_norm || decl_.k_norm->head_dim == hd);
                    const float *cos_ptr = do_fused_rope ? angles.cos_row(0) : nullptr;
                    const float *sin_ptr = do_fused_rope ? angles.sin_row(0) : nullptr;
                    const int half_rotary = rope_eff_rotary_ / 2;
#pragma omp for schedule(static) nowait
                    for (int h = 0; h < total_heads; ++h)
                    {
                        if (h < nh)
                        {
                            const float *src = r.q_raw_ptr + static_cast<size_t>(h) * static_cast<size_t>(2 * hd);
                            float *q_dst = r.q_split_ptr + static_cast<size_t>(h) * static_cast<size_t>(hd);
                            std::memcpy(r.gate_split_ptr + static_cast<size_t>(h) * static_cast<size_t>(hd),
                                        src + hd, static_cast<size_t>(hd) * sizeof(float));
                            if (r.q_gamma_ptr)
                            {
                                primitives::rmsnorm_fused_vectorized_row(
                                    src, r.q_gamma_ptr, q_dst, static_cast<size_t>(hd), q_eps);
                            }
                            else
                            {
                                std::memcpy(q_dst, src, static_cast<size_t>(hd) * sizeof(float));
                            }
                            if (do_fused_rope)
                                primitives::rotate_rope_head_in_place(q_dst, cos_ptr, sin_ptr, half_rotary);
                        }
                        else
                        {
                            const int kh = h - nh;
                            const int k_hd = decl_.k_norm ? decl_.k_norm->head_dim : hd;
                            float *k_dst = r.k_ptr + static_cast<size_t>(kh) * static_cast<size_t>(k_hd);
                            if (kh < nkh_norm)
                            {
                                primitives::rmsnorm_fused_vectorized_row(
                                    k_dst, r.k_gamma_ptr, k_dst, static_cast<size_t>(k_hd), k_eps);
                            }
                            if (do_fused_rope && kh < nkh_rope)
                                primitives::rotate_rope_head_in_place(k_dst, cos_ptr, sin_ptr, half_rotary);
                        }
                    }
                    cpu::retainedTeamBarrier();

                    if (r.rope_pos >= 0 && !do_fused_rope)
                    {
                        float *k_rope = decl_.rope.skip_k ? nullptr : r.k_ptr;
                        if (rope_eff_rotary_ < decl_.rope.head_dim)
                        {
                            primitives::apply_rope_partial(
                                r.q_split_ptr, k_rope, 1, decl_.rope.head_dim, rope_eff_rotary_,
                                decl_.rope.n_heads, decl_.rope.n_kv_heads,
                                r.rope_pos, decl_.rope.theta_base, angles);
                        }
                        else
                        {
                            primitives::apply_rope_vectorized(
                                r.q_split_ptr, k_rope, 1, decl_.rope.head_dim,
                                decl_.rope.n_heads, decl_.rope.n_kv_heads,
                                r.rope_pos, decl_.rope.theta_base, angles);
                        }
                    }
                }
                mark(3);

                // 6. KV Cache Append (supports Q16_1, AQ8, FP16, FP32, Q8_1, TQ4, TQ8 with zero extra forks).
                // On Q16_1, immediately acquire the updated sparse native KV view inside the same
                // OMP_SINGLE block (eliminates 10 full 28-core OpenMP barriers/tok at all context lengths!).
                bool kv_view_acquired = false;
                auto acquire_kv_view = [&]() {
                    shared_kv_view = sel.native.cache.acquireSparseAttentionNativeView(
                        sel.native.layer, sel.native.sequence, nullptr, sel.native.keyPolicy, nullptr);
                    shared_kv_view.key_rotary_source = sel.keyRotarySource;
                    shared_kv_view.key_rotary_dim = sel.keyRotaryDim;
                    shared_kv_view.key_negative_log_theta = key_neg_log_theta_;
                    if (sel.keyCosine)
                    {
                        shared_kv_view.key_cosine = sel.keyCosine->tensor->data();
                        shared_kv_view.key_sine = sel.keySine->tensor->data();
                        shared_kv_view.key_position_capacity = sel.keyPositionCapacity;
                    }
                };
                if (ok.load(std::memory_order_relaxed))
                {
                    if (r.kv_is_q16)
                    {
                        auto append_q16 = [&]() {
                            if (!quantizeFP32ToQ16ScratchSerial(*q16_k_scratch_, r.q16_k_raw, r.k_ptr) ||
                                !quantizeFP32ToQ16ScratchSerial(*q16_v_scratch_, r.q16_v_raw, r.v_ptr) ||
                                !decl_.kv_append.kv_cache->append(
                                    decl_.kv_append.layer_idx, decl_.kv_append.seq_idx,
                                    q16_k_scratch_.get(), q16_v_scratch_.get(), 1))
                            {
                                ok.store(false, std::memory_order_relaxed);
                                return;
                            }
                            acquire_kv_view();
                        };
                        if (omp_get_thread_num() == 0)
                            append_q16();
                        cpu::retainedTeamBarrier();
                        kv_view_acquired = true;
                    }
                    else if (r.kv_is_aq8)
                    {
                        if (!decl_.kv_append.kv_cache->append(
                                decl_.kv_append.layer_idx, decl_.kv_append.seq_idx,
                                decl_.kv_append.K, decl_.kv_append.V, 1))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    else
                    {
                        OMP_SINGLE_SERIALIZED([&]() {
                            if (!fallback_kv_append_stage_.execute(ctx))
                            {
                                ok.store(false, std::memory_order_relaxed);
                                return;
                            }
                            acquire_kv_view();
                        });
                        kv_view_acquired = true;
                    }
                }
                mark(4);

                // 7. QSA Indexer + 8. SelectedAttention + 9. optional CommitPartial.
                if (ok.load(std::memory_order_relaxed))
                {
                    qsa_kernels_->indexer(r.indexer_args, nullptr);

                    if (!kv_view_acquired)
                    {
                        OMP_SINGLE(acquire_kv_view);
                    }
                    mark(5);

                    const qwen4exp::QwenSparseAttention attn_args{
                        .replay = r.replay_ptr,
                        .query = r.sel_query_ptr,
                        .kv = shared_kv_view,
                        .selected = r.sel_selected_ptr,
                        .selected_count = r.sel_selected_count_ptr,
                        .gate = r.sel_gate_ptr,
                        .output = r.attn_out_ptr,
                        .gpu_partials = nullptr,
                        .observations = nullptr,
                        .row_capacity = decl_.attn_stage.rowCapacity,
                        .token_capacity = decl_.attn_stage.tokenCapacity,
                        .query_heads = sel.queryHeads,
                        .kv_heads = sel.kvHeads,
                        .query_head_start = sel.queryHeadStart,
                        .kv_head_start = sel.kvHeadStart,
                        .gqa_group_size = sel.gqaGroupSize,
                        .arithmetic = sel.arithmetic,
                    };
                    qsa_kernels_->attention(attn_args, nullptr);

                    // Defer commitPartial's tiny (<= 3 * 128 floats = 1.5 KiB) raw-key tail copy
                    // onto tid == 0 right before AttentionOutputGate's #pragma omp for (its implicit
                    // barrier publishes partial_keys cleanly before Wo/stage exit, saving 10 full
                    // 28-core OMP_SINGLE barriers/tok with exact 0-ULP identical writes!).
                    if (commit_op && omp_get_thread_num() == 0)
                    {
                        const int live_rows = r.replay_ptr->live_rows;
                        const int accepted = r.commit_accepted_ptr ? *r.commit_accepted_ptr : live_rows;
                        if (live_rows > 0 && accepted > 0)
                        {
                            const int prefix = r.replay_ptr->prefix_tokens;
                            const int total = prefix + accepted;
                            const int begin = (total / 4) * 4;
                            const int tail_cnt = total % 4;
                            float pending[4 * 128];
                            for (int member = 0; member < tail_cnt; ++member)
                            {
                                const int token = begin + member;
                                const float *source = (token < prefix)
                                    ? (r.commit_prior_ptr + static_cast<size_t>(token - (prefix / 4) * 4) * 128u)
                                    : (r.commit_raw_ptr + static_cast<size_t>(token - prefix) * 128u);
                                std::memcpy(pending + static_cast<size_t>(member) * 128u, source, 128u * sizeof(float));
                            }
                            if (tail_cnt > 0)
                                std::memcpy(r.commit_out_ptr, pending, static_cast<size_t>(tail_cnt) * 128u * sizeof(float));
                        }
                    }
                }
                else
                {
                    mark(5);
                }
                mark(6);

                // 10. AttentionOutputGate (parallel 64-element SIMD blocks + fused wo_q8_ in L1d)
                //     + 11. Wo projection (-1 barrier/layer, full worker parallelism).
                if (ok.load(std::memory_order_relaxed))
                {
                    const bool fuse_gate_q8 =
                        wo_proj_.isSingleQ8Native() &&
                        (r.gate_cols % 64) == 0 &&
                        wo_proj_.k == r.gate_cols;
                    const auto wo_policy = fuse_gate_q8
                        ? wo_proj_.native_engine->packedWeights().numerical_policy
                        : CPUProjectionNumericalPolicy::BackendNative;
                    constexpr int kGateBlock = 64;
                    const int n_blocks = (r.gate_cols + kGateBlock - 1) / kGateBlock;
#pragma omp for schedule(static) nowait
                    for (int blk = 0; blk < n_blocks; ++blk)
                    {
                        const int off = blk * kGateBlock;
                        const size_t cnt = static_cast<size_t>(std::min(kGateBlock, r.gate_cols - off));
                        applyCPUAttentionOutputGateRange(
                            r.gate_in_ptr + off, r.attn_out_ptr + off, r.gate_out_ptr + off, cnt);
                        if (fuse_gate_q8)
                        {
                            cpu::native_quantised::quantizeTwoActivationBlocks(
                                r.gate_out_ptr + off,
                                wo_q8_[static_cast<size_t>(blk * 2)],
                                wo_q8_[static_cast<size_t>(blk * 2 + 1)],
                                wo_policy);
                        }
                    }
                    cpu::retainedTeamBarrier();
                    // Barrier publishes gated attention output (and wo_q8_ when fused).

                    if (wo_proj_.isSingleQ8Native())
                    {
                        if (!fuse_gate_q8)
                        {
                            quantizeRowToQ8InTeam(r.gate_out_ptr, wo_q8_.data(), wo_proj_.k,
                                                  wo_proj_.native_engine->packedWeights().numerical_policy);
                        }
                        FusedGemvDesc d{
                            .packed = &wo_proj_.native_engine->packedWeights(),
                            .output = r.wo_dst,
                            .bias = nullptr,
                            .N = wo_proj_.n,
                            .policy_n = wo_proj_.policy_n};
                        runNativeQuantisedBundleInTeam(wo_q8_.data(), &d, 1, r.partials, false, true);
                    }
                    else if (!runFloatGemvInTeam(
                                 r.wo_in_tensor, r.gate_out_ptr, wo_proj_,
                                 r.wo_c_tensor, r.wo_dst,
                                 r.rounded_a, &float_status_, workspace_, r.isa))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
                mark(7);
            };
            OMP_LAYER_PARALLEL(run_team(););

            if (!already_in_team || omp_get_thread_num() == 0)
            {
                if (r.detail_timing && ok.load(std::memory_order_relaxed))
                {
                    const auto ns = [&](size_t a, size_t b) {
                        return static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(ts[b] - ts[a]).count());
                    };
                    PerfStatsCollector::recordTimingNs("mk_sub", "qsa_1_hc", ns(0, 1), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "qsa_2_qkv_key", ns(1, 2), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "qsa_3_norm_rope", ns(2, 3), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "qsa_4_kv_append", ns(3, 4), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "qsa_5a_idx", ns(4, 5), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "qsa_5b_attn", ns(5, 6), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "qsa_6_gate_wo", ns(6, 7), "decode", "cpu");
                }

                if (ok.load(std::memory_order_relaxed) && r.kernel_stats)
                {
                    PerfStatsCollector::addCounter(
                        "kernel", "cpu_retained_qsa_megakernel_calls", 1.0, "decode", "cpu",
                        {{"query_heads", std::to_string(sel.queryHeads)},
                         {"isa", isaLevelName(r.isa)}});
                }
            }
            return ok.load(std::memory_order_relaxed);
        }

    private:
        /** @brief Immutable per-step pointers/flags resolved once on thread 0 before the retained team. */
        struct TeamResolvedState
        {
            std::span<float> partials{};
            float *rounded_a = nullptr;
            const TensorBase *mixed_tensor = nullptr;
            const float *mixed_ptr = nullptr;
            TensorBase *q_raw_tensor = nullptr;
            TensorBase *k_tensor = nullptr;
            TensorBase *v_tensor = nullptr;
            TensorBase *key_out_tensor = nullptr;
            TensorBase *query_out_tensor = nullptr;
            float *q_raw_ptr = nullptr;
            float *k_ptr = nullptr;
            float *v_ptr = nullptr;
            float *q_split_ptr = nullptr;
            float *gate_split_ptr = nullptr;
            float *key_out_ptr = nullptr;
            float *query_out_ptr = nullptr;
            qwen4exp::QwenSparseReplay *replay_ptr = nullptr;
            int rope_pos = 0;
            bool kv_is_q16 = false;
            bool kv_is_aq8 = false;
            void *q16_k_raw = nullptr;
            void *q16_v_raw = nullptr;
            const float *q_gamma_ptr = nullptr;
            const float *k_gamma_ptr = nullptr;
            ISALevel isa = ISALevel::Scalar;
            float *attn_out_ptr = nullptr;
            const float *sel_query_ptr = nullptr;
            const std::int32_t *sel_selected_ptr = nullptr;
            const std::int32_t *sel_selected_count_ptr = nullptr;
            const float *sel_gate_ptr = nullptr;
            const float *commit_prior_ptr = nullptr;
            const float *commit_raw_ptr = nullptr;
            const std::int32_t *commit_accepted_ptr = nullptr;
            float *commit_out_ptr = nullptr;
            const float *gate_in_ptr = nullptr;
            float *gate_out_ptr = nullptr;
            int gate_cols = 0;
            TensorBase *wo_c_tensor = nullptr;
            float *wo_dst = nullptr;
            const TensorBase *wo_in_tensor = nullptr;
            qwen4exp::QwenSparseIndexer indexer_args{};
            CPUHCLocalPrefix::ResolvedPointers hc_ptrs{};
            bool detail_timing = false;
            bool kernel_stats = false;
        };
        TeamResolvedState team_resolved_{};
        bool team_resolved_valid_ = false;
        int team_resolved_max_threads_ = 0;
        bool team_resolved_perf_enabled_ = false;
        std::atomic<bool> team_ok_{true};
        bool team_run_query_proj_ = false;
        qwen4exp::QwenSparseKV team_kv_view_{};
        CPUHCLocalPrefix hc_;
        CPUQSADeclaration decl_;
        ContractedStageMetadata meta_;
        std::unique_ptr<qwen4exp::IQwenSparseAttentionKernels> qsa_kernels_;
        KVCacheAppendStage fallback_kv_append_stage_;
        ITensorRMSNorm *q_norm_kernel_ = nullptr;
        ITensorRMSNorm *k_norm_kernel_ = nullptr;
        std::unique_ptr<ProjectionRowWorkBinding> query_proj_row_work_;
        std::array<CPUProjectionHandle, 3> qkv_projs_{};
        CPUProjectionHandle key_proj_;
        std::optional<CPUProjectionHandle> query_proj_;
        CPUProjectionHandle wo_proj_;
        qwen4exp::QwenSparsePowerFrequencies indexer_freqs_{};
        float key_neg_log_theta_ = 0.0f;
        int rope_eff_rotary_ = 0;
        AlignedVector<std::byte> rope_angle_storage_;
        AlignedVector<Q8_1Block> mixed_q8_;
        AlignedVector<Q8_1Block> wo_q8_;
        size_t required_partials_floats_ = 0;
        size_t max_rounded_a_floats_ = 0;
        AlignedVector<float> fallback_partials_;
        AlignedVector<float> fallback_rounded_a_;
        float float_status_ = 1.0f;
        std::unique_ptr<Q16_1Tensor> q16_k_scratch_;
        std::unique_ptr<Q16_1Tensor> q16_v_scratch_;
        std::vector<int> position_ids_cache_;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

    // =========================================================================
    // Megakernel 3: RetainedCPUFFNStage (Single-OMP FFN / MoE Layer)
    // =========================================================================

    struct CPUFFNDeclaration
    {
        MoERoutingStage::Params router;
        SharedExpertFFNStage::Params shared;
        std::optional<MoEExpertComputeStage::Params> routed;
        std::optional<SharedExpertGateStage::Params> shared_gate;
    };

    class RetainedCPUFFNStage final : public IComputeStage, public IWorkspaceConsumer, public ICPURetainedIdlePrefetch
    {
    public:
        RetainedCPUFFNStage(const CPUHCRegionNodes &hc_region,
                            CPUFFNDeclaration decl,
                            ContractedStageMetadata meta,
                            ITPContext *tp_ctx = nullptr)
            : IComputeStage(decl.router.device_id),
              tp_ctx_(tp_ctx),
              hc_(decl.router.device_id, hc_region, tp_ctx),
              decl_(std::move(decl)),
              meta_(std::move(meta))
        {
            require(device().is_cpu(), "RetainedCPUFFNStage requires CPU participant");
            if (tp_ctx_ && tp_ctx_->hasFastInTeamShmemAllgather() &&
                decl_.router.num_experts > 0 && (decl_.router.num_experts % tp_ctx_->degree()) == 0)
            {
                tp_degree_ = tp_ctx_->degree();
                tp_rank_ = tp_ctx_->myIndex();
                tp_sharded_router_ = true;
                local_router_logits_.resize(static_cast<size_t>(decl_.router.num_experts / tp_degree_));
            }
            const auto &s = decl_.shared;
            shared_gate_.bindFromRef(s.gate_w, s.prepared_store, *s.prepared_ref_gate, s.intermediate, s.d_model);
            shared_up_.bindFromRef(s.up_w, s.prepared_store, *s.prepared_ref_up, s.intermediate, s.d_model);
            shared_down_.bindFromRef(s.down_w, s.prepared_store, *s.prepared_ref_down, s.d_model, s.intermediate);

            router_logits_.resize(static_cast<size_t>(decl_.router.num_experts));
            router_exp_buf_.resize(static_cast<size_t>(decl_.router.num_experts));
            router_sort_idx_.resize(static_cast<size_t>(decl_.router.num_experts));
            router_q8_local_.resize(static_cast<size_t>((s.d_model + 31) / 32));
            shared_in_q8_.resize(static_cast<size_t>((s.d_model + 31) / 32));
            shared_swiglu_q8_.resize(static_cast<size_t>((s.intermediate + 31) / 32));
            shared_gate_buf_.resize(static_cast<size_t>(s.intermediate));
            shared_up_buf_.resize(static_cast<size_t>(s.intermediate));
            shared_swiglu_fp32_.resize(static_cast<size_t>(s.intermediate));

            required_partials_floats_ = std::max({
                hc_.maxPartialFloats(),
                maxPartialFloatsForHandle(shared_gate_),
                maxPartialFloatsForHandle(shared_up_),
                maxPartialFloatsForHandle(shared_down_)});
            if (required_partials_floats_ > 0)
                meta_.workspace_reqs.merge(cpuProjectionPartialWorkspaceRequirements(required_partials_floats_));
            max_rounded_a_floats_ = static_cast<size_t>(std::max({hc_.maxFloatK(), s.d_model, s.intermediate}));
            meta_.workspace_reqs.buffers.push_back(
                {kCPUMegakernelRoundedA, max_rounded_a_floats_ * sizeof(float), 64});

            if (decl_.routed)
            {
                const auto &rt = *decl_.routed;
                const size_t top_k = static_cast<size_t>(rt.top_k);
                const size_t inter = static_cast<size_t>(rt.expert_intermediate);
                const size_t dm = static_cast<size_t>(rt.d_model);
                routed_scratch_layout_ = CPUMegakernelFFNRoutedLayout::compute(top_k, inter, dm);
                meta_.workspace_reqs.buffers.push_back(
                    {kCPUMegakernelFFNRoutedScratch, routed_scratch_layout_.total_bytes, 64});

                ssd_routed_ = (rt.cpu_expert_storage_cache != nullptr &&
                               rt.layer_idx >= 0 &&
                               rt.cpu_expert_storage_cache->managesLayer(rt.layer_idx));
                if (!ssd_routed_)
                {
                    const size_t nexp = static_cast<size_t>(rt.num_experts);
                    routed_expert_mask_ = rt.expert_mask;
                    has_partial_expert_mask_ =
                        !routed_expert_mask_.empty() &&
                        std::any_of(routed_expert_mask_.begin(), routed_expert_mask_.end(),
                                    [](bool v) { return !v; });
                    cpu_apportioned_endpoint_ = rt.cpu_apportioned_residency_endpoint;
                    routed_gate_native_.resize(nexp, nullptr);
                    routed_up_native_.resize(nexp, nullptr);
                    routed_down_native_.resize(nexp, nullptr);
                    for (size_t e = 0; e < nexp; ++e)
                    {
                        if (has_partial_expert_mask_ && !routed_expert_mask_[e])
                            continue;
                        routed_gate_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(rt.prepared_gate_gemm[e]);
                        routed_up_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(rt.prepared_up_gemm[e]);
                        routed_down_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(rt.prepared_down_gemm[e]);
                    }
                    rebuildCachedMoERowEntries(std::max(1, omp_get_max_threads()), activeISALevel());
                }
            }
        }

        ComputeStageType type() const override { return ComputeStageType::MOE_SHARED_EXPERT_FFN; }
        std::string name() const override
        {
            return decl_.routed ? "retained_cpu_full_ffn_megakernel" : "retained_cpu_precollective_ffn_megakernel";
        }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
        StageBufferContract bufferContract() const override { return meta_.contract; }
        StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }
        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override { return meta_.workspace_reqs; }
        void bindWorkspace(DeviceWorkspaceManager *ws) override
        {
            if (ws)
            {
                const auto requested = std::make_shared<const CPURouterQ8StorageLayout>(
                    CPURouterQ8StorageLayout::declare(
                        std::max(1, decl_.router.seq_len), decl_.router.d_model, device()));
                ws->requireCPURouterQ8Storage(requested);
                const auto storage = ws->cpuRouterQ8Storage();
                if (!storage)
                    throw std::logic_error("RetainedCPUFFNStage requires declared CPU router Q8 storage");
                if (auto *cpu_k = resolveCPUMoEKernel())
                    cpu_k->bindRouterQ8HiddenStorage(storage);
            }
            workspace_ = ws;
            team_resolved_valid_ = false;
        }
        void unbindWorkspace() override { workspace_ = nullptr; team_resolved_valid_ = false; }
        void resetSessionState() override
        {
            IComputeStage::resetSessionState();
            team_resolved_valid_ = false;
        }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            if (decl_.shared_gate && decl_.shared_gate->combined_output)
                info.addOutput("combined_output", decl_.shared_gate->combined_output, 1, decl_.router.d_model);
            else
                info.addOutput("shared_output", decl_.shared.output, 1, decl_.shared.d_model);
            return info;
        }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return ssd_routed_ ? CPURetainedTeamMode::None : CPURetainedTeamMode::CollectiveTeam;
        }

        void prefetchIdleDuringPredecessor(
            int tid, int nt, const std::atomic<std::uint64_t> &done_gen,
            std::uint64_t target_gen) const noexcept override
        {
            hc_.prefetchIdleDuringPredecessor(tid, nt, done_gen, target_gen);
        }

        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            const ISALevel cur_isa = activeISALevel();
            const int cur_threads = std::max(1, omp_get_max_threads());
            if (cpu_apportioned_endpoint_ && decl_.routed)
            {
                cpu_apportioned_retained_lease_ = cpu_apportioned_endpoint_->acquireLatest();
                if (cpu_apportioned_retained_lease_ &&
                    cpu_apportioned_retained_lease_->containsModelLayer(decl_.routed->layer_idx) &&
                    cpu_apportioned_retained_lease_->epoch != cpu_apportioned_epoch_)
                {
                    const auto &layer = cpu_apportioned_retained_lease_->layerForModelLayer(decl_.routed->layer_idx);
                    const size_t nexp = static_cast<size_t>(decl_.router.num_experts);
                    if (layer.resident_mask.size() == nexp && layer.experts.size() == nexp)
                    {
                        routed_expert_mask_ = layer.resident_mask;
                        has_partial_expert_mask_ = std::any_of(
                            routed_expert_mask_.begin(), routed_expert_mask_.end(), [](bool v) { return !v; });
                        routed_gate_native_.resize(nexp, nullptr);
                        routed_up_native_.resize(nexp, nullptr);
                        routed_down_native_.resize(nexp, nullptr);
                        for (size_t e = 0; e < nexp; ++e)
                        {
                            routed_gate_native_[e] = routed_expert_mask_[e] ? dynamic_cast<CPUNativeQuantisedGemmKernel *>(layer.experts[e].gate().get()) : nullptr;
                            routed_up_native_[e] = routed_expert_mask_[e] ? dynamic_cast<CPUNativeQuantisedGemmKernel *>(layer.experts[e].up().get()) : nullptr;
                            routed_down_native_[e] = routed_expert_mask_[e] ? dynamic_cast<CPUNativeQuantisedGemmKernel *>(layer.experts[e].down().get()) : nullptr;
                        }
                        rebuildCachedMoERowEntries(cur_threads, cur_isa);
                        cpu_apportioned_epoch_ = cpu_apportioned_retained_lease_->epoch;
                    }
                }
            }
            hc_.preparePrefetchPlan(cur_threads);
            const bool cur_detail =
                PerfStatsCollector::isDomainEnabled("mk_sub") ||
                PerfStatsCollector::isDomainEnabled("stage_cpu_detail");
            const bool cur_kernel = PerfStatsCollector::isDomainEnabled("kernel");
            const bool cur_perf = cur_detail || cur_kernel;
            if (team_resolved_valid_ && team_resolved_.isa == cur_isa &&
                team_resolved_max_threads_ == cur_threads)
            {
                if (cur_perf || team_resolved_perf_enabled_)
                {
                    team_resolved_.detail_timing = cur_detail;
                    team_resolved_.kernel_stats = cur_kernel;
                    team_resolved_perf_enabled_ = cur_perf;
                }
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }
            team_cpu_moe_kernel_ = resolveCPUMoEKernel();
            if (team_cpu_moe_kernel_ && workspace_)
            {
                if (const auto storage = workspace_->cpuRouterQ8Storage())
                    team_cpu_moe_kernel_->bindRouterQ8HiddenStorage(storage);
            }
            auto &r = team_resolved_;
            r.partials = {};
            if (workspace_)
                r.partials = CPUInvocationWorkspace::available<float>(workspace_, kCPUProjectionPartials);
            if (r.partials.size() < required_partials_floats_)
            {
                const size_t need = std::max(required_partials_floats_, kDefaultPartialScratchFloats);
                if (fallback_partials_.size() < need)
                    fallback_partials_.resize(need);
                r.partials = std::span<float>(fallback_partials_.data(), fallback_partials_.size());
            }
            r.rounded_a = nullptr;
            if (workspace_)
            {
                auto ws_ra = CPUInvocationWorkspace::available<float>(workspace_, kCPUMegakernelRoundedA);
                if (ws_ra.size() >= max_rounded_a_floats_)
                    r.rounded_a = ws_ra.data();
            }
            if (!r.rounded_a)
            {
                if (fallback_rounded_a_.size() < max_rounded_a_floats_)
                    fallback_rounded_a_.resize(max_rounded_a_floats_);
                r.rounded_a = fallback_rounded_a_.data();
            }

            const auto &rt = decl_.router;
            const auto &sh = decl_.shared;
            r.d_model = rt.d_model;
            r.num_experts = rt.num_experts;
            r.top_k = rt.top_k;
            r.sh_inter = sh.intermediate;
            r.mixed_ptr = rt.input->data();
            r.out_idx_ptr = rt.output_indices->mutable_data();
            r.out_wt_ptr = rt.output_weights->mutable_data();
            r.shared_out_ptr = sh.output->mutable_data();
            r.gate_type = rt.gate_weights->native_type();
            if (r.gate_type == TensorType::FP16)
                r.router_gate_data = dynamic_cast<const FP16Tensor *>(rt.gate_weights)->typed_data();
            else if (r.gate_type == TensorType::BF16)
                r.router_gate_data = dynamic_cast<const BF16Tensor *>(rt.gate_weights)->typed_data();
            else
                r.router_gate_data = rt.gate_weights->data();
            r.shared_all_native =
                shared_gate_.isSingleQ8Native() && shared_up_.isSingleQ8Native() && shared_down_.isSingleQ8Native();
            r.isa = activeISALevel();
            r.sh_gate_ptr = (sh.gate_scratch && sh.gate_scratch->numel() >= static_cast<size_t>(r.sh_inter))
                ? sh.gate_scratch->mutable_data()
                : shared_gate_buf_.data();
            r.sh_up_ptr = (sh.up_scratch && sh.up_scratch->numel() >= static_cast<size_t>(r.sh_inter))
                ? sh.up_scratch->mutable_data()
                : shared_up_buf_.data();
            r.hc_ptrs = hc_.resolvePointers();
            r.shared_gate_inp_ptr = (decl_.shared_gate && decl_.shared_gate->gate_inp)
                ? decl_.shared_gate->gate_inp->data()
                : nullptr;
            r.routed_out = decl_.routed ? decl_.routed->output->mutable_data() : nullptr;
            r.combined_out = (decl_.shared_gate && decl_.shared_gate->combined_output)
                ? decl_.shared_gate->combined_output->mutable_data()
                : nullptr;

            r.routed_gate_ptr = nullptr;
            r.routed_up_ptr = nullptr;
            r.routed_down_ptr = nullptr;
            r.routed_swiglu_q8_ptr = nullptr;
            r.routed_swiglu_q8_count = 0;
            r.routed_splitk_ptr = nullptr;
            r.routed_splitk_cap = 0;
            if (decl_.routed)
            {
                std::byte *slab = nullptr;
                if (workspace_)
                {
                    auto ws_slab = CPUInvocationWorkspace::available<std::byte>(
                        workspace_, kCPUMegakernelFFNRoutedScratch);
                    if (ws_slab.size() >= routed_scratch_layout_.total_bytes)
                        slab = ws_slab.data();
                }
                if (!slab)
                {
                    if (fallback_routed_scratch_.size() < routed_scratch_layout_.total_bytes)
                        fallback_routed_scratch_.resize(routed_scratch_layout_.total_bytes);
                    slab = fallback_routed_scratch_.data();
                }
                r.routed_gate_ptr = reinterpret_cast<float *>(slab + routed_scratch_layout_.gate_offset);
                r.routed_up_ptr = reinterpret_cast<float *>(slab + routed_scratch_layout_.up_offset);
                r.routed_down_ptr = reinterpret_cast<float *>(slab + routed_scratch_layout_.down_offset);
                r.routed_swiglu_q8_ptr = reinterpret_cast<Q8_1Block *>(slab + routed_scratch_layout_.swiglu_q8_offset);
                r.routed_swiglu_q8_count =
                    static_cast<size_t>(r.top_k + 1) *
                    ((static_cast<size_t>(decl_.routed->expert_intermediate) + 31u) / 32u);
                r.routed_splitk_ptr = reinterpret_cast<float *>(slab + routed_scratch_layout_.splitk_offset);
                r.routed_splitk_cap = CPUNativeQuantisedGemmKernel::kStandaloneMoESplitKScratchFloats;

                if (!ssd_routed_)
                {
                    const int expected_workers = std::max(1, omp_get_max_threads());
                    if (cached_moe_workers_ != expected_workers || cached_moe_isa_ != r.isa)
                        rebuildCachedMoERowEntries(expected_workers, r.isa);
                }
            }

            r.fuse_shared_into_routed =
                !ssd_routed_ &&
                !has_partial_expert_mask_ &&
                !cpu_apportioned_endpoint_ &&
                decl_.routed.has_value() &&
                r.shared_all_native &&
                r.sh_inter == decl_.routed->expert_intermediate &&
                (r.d_model % 64) == 0 &&
                (r.sh_inter % 64) == 0 &&
                static_cast<size_t>(r.top_k + 1) <= CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes &&
                CPUNativeQuantisedGemmKernel::supportsStandaloneMoEOneRowInTeam(
                    r.d_model, r.sh_inter, static_cast<size_t>(r.top_k + 1));
            r.shared_in_policy = r.shared_all_native
                ? shared_gate_.native_engine->packedWeights().numerical_policy
                : CPUProjectionNumericalPolicy::BackendNative;
            r.parallel_router_q8 =
                (r.d_model % 64) == 0 &&
                (decl_.routed.has_value() ||
                 (team_cpu_moe_kernel_ &&
                  team_cpu_moe_kernel_->routerQ8HiddenDestination(1, r.d_model) != nullptr));
            r.need_shared_in_q8_pre_router =
                r.shared_all_native &&
                (r.d_model % 64) == 0 &&
                (r.shared_in_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert ||
                 !r.parallel_router_q8);
            r.isa = cur_isa;
            r.detail_timing = cur_perf &&
                (PerfStatsCollector::isDomainEnabled("mk_sub") ||
                 PerfStatsCollector::isDomainEnabled("stage_cpu_detail"));
            r.kernel_stats = cur_perf && PerfStatsCollector::isDomainEnabled("kernel");
            team_resolved_max_threads_ = cur_threads;
            team_resolved_perf_enabled_ = cur_perf;
            team_resolved_valid_ = true;
            team_ok_.store(true, std::memory_order_relaxed);
        }

        bool execute(IDeviceContext *ctx) override
        {
            if (!ctx || ctx->deviceId() != device())
                return false;

            const bool already_in_team = ::llaminar::v2::inLexicalWorkshare();
            if (!already_in_team)
                prepareForRetainedTeam(ctx);

            CPUMoEKernel *cpu_moe_kernel = team_cpu_moe_kernel_;
            if (!cpu_moe_kernel)
                return false;

            const auto &res = team_resolved_;
            const std::span<float> partials = res.partials;
            float *rounded_a = res.rounded_a;
            const auto &rt = decl_.router;
            const auto &sh = decl_.shared;
            const int d_model = res.d_model;
            const int num_experts = res.num_experts;
            const int top_k = res.top_k;
            const int sh_inter = res.sh_inter;
            const float *mixed_ptr = res.mixed_ptr;
            float *out_idx_ptr = res.out_idx_ptr;
            float *out_wt_ptr = res.out_wt_ptr;
            float *shared_out_ptr = res.shared_out_ptr;
            const TensorType gate_type = res.gate_type;
            const void *router_gate_data = res.router_gate_data;
            const bool shared_all_native = res.shared_all_native;
            auto &selected_experts = team_selected_experts_;
            auto &selected_weights = team_selected_weights_;
            auto &published_router_q8 = team_published_router_q8_;
            auto &shared_gate_scalar = team_shared_gate_scalar_;
            const ISALevel isa = res.isa;
            float *sh_gate_ptr = res.sh_gate_ptr;
            float *sh_up_ptr = res.sh_up_ptr;
            const auto &hc_ptrs = res.hc_ptrs;
            const float *shared_gate_inp_ptr = res.shared_gate_inp_ptr;
            float *routed_out = res.routed_out;
            float *combined_out = res.combined_out;
            float *routed_gate_ptr = res.routed_gate_ptr;
            float *routed_up_ptr = res.routed_up_ptr;
            float *routed_down_ptr = res.routed_down_ptr;
            Q8_1Block *routed_swiglu_q8_ptr = res.routed_swiglu_q8_ptr;
            const size_t routed_swiglu_q8_count = res.routed_swiglu_q8_count;
            float *routed_splitk_ptr = res.routed_splitk_ptr;
            const size_t routed_splitk_cap = res.routed_splitk_cap;
            const bool fuse_shared_into_routed = res.fuse_shared_into_routed;
            const CPUProjectionNumericalPolicy shared_in_policy = res.shared_in_policy;
            const bool need_shared_in_q8_pre_router = res.need_shared_in_q8_pre_router;
            Q8_1Block *const router_q8_dst =
                !res.parallel_router_q8
                    ? nullptr
                    : (decl_.routed.has_value()
                           ? router_q8_local_.data()
                           : cpu_moe_kernel->routerQ8HiddenDestination(1, d_model));
            const bool parallel_router_q8 = (router_q8_dst != nullptr);

            auto &routed_plan = team_routed_plan_;
            CpuRoutedExpertStorageCache::SplitExpertAcquisition ssd_split{};
            bool ssd_has_hits = false;
            bool ssd_has_misses = false;
            const bool detail_timing = res.detail_timing;
            using Clock = std::chrono::steady_clock;
            std::array<Clock::time_point, 7> ts{};
            std::array<Clock::time_point, 5> hc_ts{};
            auto mark = [&](size_t idx) noexcept {
                if (detail_timing && omp_get_thread_num() == 0)
                    ts[idx] = Clock::now();
            };
            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);
            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                mark(0);
                // 1. HC prefix (fused hc_attn_write + hc_ffn_branch_norm + down/inject/up/read
                //    + router_q8_local_/shared_in_q8_/rounded_a) -> mixed[H].
                CPUHCLocalPrefix::PostReadQuant post_quant{};
                const bool want_ffn_post = (mixed_ptr == hc_ptrs.read_output);
                if (want_ffn_post)
                {
                    if (need_shared_in_q8_pre_router)
                    {
                        post_quant.single_q8_dst = shared_in_q8_.data();
                        post_quant.single_q8_policy = shared_in_policy;
                    }
                    if (parallel_router_q8)
                        post_quant.router_q8_dst = router_q8_dst;
                    post_quant.defer_remote_quant = true;
                }
                struct RouterPrefetchCtx
                {
                    const void *gate_data;
                    int elem_bytes;
                    int expert_base;
                    int local_experts;
                    int d_model;
                };
                const int pf_local_experts = tp_sharded_router_ ? (num_experts / tp_degree_) : num_experts;
                RouterPrefetchCtx router_pf_ctx{
                    router_gate_data,
                    (gate_type == TensorType::FP32) ? 4 : 2,
                    tp_sharded_router_ ? (tp_rank_ * pf_local_experts) : 0,
                    pf_local_experts,
                    d_model};
                auto ffn_idle_pf = [](int tid, int nt, void *uctx) noexcept {
                    const auto *c = static_cast<const RouterPrefetchCtx *>(uctx);
                    cpu::qwen4exp::prefetchIdleWorkerRouterL2(
                        c->gate_data, c->elem_bytes, c->expert_base, c->local_experts, c->d_model, tid, nt);
                };
                if (!hc_.executeInTeam(hc_ptrs, partials, rounded_a, workspace_, isa,
                                       detail_timing ? &hc_ts : nullptr,
                                       want_ffn_post ? &post_quant : nullptr, nullptr,
                                       router_gate_data ? static_cast<void (*)(int, int, void *)>(ffn_idle_pf) : nullptr,
                                       &router_pf_ctx))
                    ok.store(false, std::memory_order_relaxed);
                std::array<int, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> local_experts;
                std::array<float, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> local_weights;
                std::array<float, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> local_owned_weights;
                const CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan *active_routed_plan = &routed_plan;
                const float *active_selected_weights = selected_weights.data();
                int active_local_k = top_k;
                mark(1);

                // 2. MoE Router GEMV + Softmax Top-K + canonical router Q8_1 publication.
                if (ok.load(std::memory_order_relaxed))
                {
                    // Quantize shared_in_q8_ and router_q8_local_ in parallel with `nowait`
                    // (either all blocks when not fused into ResidualRead, or only the remote TP
                    // blocks deferred out of TP-sharded hc_up — zero extra 28-core barrier!).
                    if (need_shared_in_q8_pre_router || parallel_router_q8)
                    {
                        auto quantize_pair64 = [&](int p) noexcept {
                            const int start = p * 64;
                            if (need_shared_in_q8_pre_router)
                            {
                                cpu::native_quantised::quantizeTwoActivationBlocks(
                                    mixed_ptr + start,
                                    shared_in_q8_[static_cast<size_t>(p * 2)],
                                    shared_in_q8_[static_cast<size_t>(p * 2 + 1)],
                                    shared_in_policy);
                            }
                            if (parallel_router_q8)
                                quantizeTwoRouterQ8Blocks(
                                    mixed_ptr + start,
                                    router_q8_dst[static_cast<size_t>(p * 2)],
                                    router_q8_dst[static_cast<size_t>(p * 2 + 1)], isa);
                        };
                        const std::uint64_t all_local_mask =
                            (post_quant.deferred_local_blocks * 2 >= 64)
                                ? ~std::uint64_t{0}
                                : ((std::uint64_t{1} << (post_quant.deferred_local_blocks * 2)) - 1u);
                        const bool quant_all_pairs =
                            (post_quant.deferred_remote_blocks > 0 &&
                             post_quant.deferred_local_blk32_mask == all_local_mask) ||
                            (post_quant.deferred_remote_blocks == 0 && !post_quant.fused_completed);
                        if (quant_all_pairs)
                        {
                            const int pairs = d_model / 64;
#pragma omp for schedule(static) nowait
                            for (int p = 0; p < pairs; ++p)
                                quantize_pair64(p);
                        }
                        else if (post_quant.deferred_remote_blocks > 0)
                        {
                            const int remote_blocks = post_quant.deferred_remote_blocks;
                            const int local_blocks = post_quant.deferred_local_blocks;
                            const int r_rank = post_quant.deferred_tp_rank;
#pragma omp for schedule(static) nowait
                            for (int rblk = 0; rblk < remote_blocks; ++rblk)
                            {
                                const int r_idx = rblk / local_blocks;
                                const int src_rank = (r_idx < r_rank) ? r_idx : (r_idx + 1);
                                quantize_pair64(src_rank * local_blocks + (rblk % local_blocks));
                            }
                            if (post_quant.deferred_local_blk32_mask != 0u)
                            {
                                int def_lbs[64];
                                int n_def = 0;
                                std::uint64_t m = post_quant.deferred_local_blk32_mask;
                                while (m != 0u)
                                {
                                    def_lbs[n_def++] = __builtin_ctzll(m);
                                    m &= (m - 1u);
                                }
                                const int local_blk32_base = r_rank * (local_blocks * 2);
                                const int nt_def = std::max(1, omp_get_num_threads());
                                const int tid_def = omp_get_thread_num();
                                auto quant_def_idx = [&](int di) noexcept {
                                    const int global_kb = local_blk32_base + def_lbs[di];
                                    const float *src32 = mixed_ptr + global_kb * 32;
                                    if (need_shared_in_q8_pre_router)
                                        cpu::native_quantised::quantizeActivationBlock(
                                            src32, shared_in_q8_[static_cast<size_t>(global_kb)], 32, shared_in_policy);
                                    if (parallel_router_q8)
                                        cpu::gpu_aligned_expert_q8::quantizeBlock(
                                            src32, router_q8_dst[static_cast<size_t>(global_kb)], 32);
                                };
                                if (nt_def >= remote_blocks + n_def)
                                {
                                    if (tid_def >= remote_blocks && tid_def < remote_blocks + n_def)
                                        quant_def_idx(tid_def - remote_blocks);
                                }
                                else
                                {
#pragma omp for schedule(static) nowait
                                    for (int di = 0; di < n_def; ++di)
                                        quant_def_idx(di);
                                }
                            }
                        }
                    }

                    const int rt_tid = omp_get_thread_num();
                    const int rt_nt = std::max(1, omp_get_num_threads());
                    // Stage activation row into thread-private L1d stack memory in staggered
                    // cache-line order (zero barrier, zero multi-core HitM convoy!).
                    // When node-local ShmemSpin TP is active (`tp_sharded_router_`), each rank
                    // computes only its disjoint `num_experts / TP` slice and gathers `512 B`
                    // in-team, halving replicated router DRAM reads with 0-ULP parity.
                    // Distribute exact row ranges across all `rt_nt` workers with remainder rows
                    // assigned to the LAST `rem` workers, and pin shared_gate_inp dot to a lighter
                    // worker (`r_extra_start - 1`) that did NOT take a remainder row (5 vs 4 rows,
                    // eliminating the 6-row tail on tid == rt_nt - 1!).
                    const int local_router_experts = tp_sharded_router_ ? (num_experts / tp_degree_) : num_experts;
                    const int expert_base = tp_sharded_router_ ? (tp_rank_ * local_router_experts) : 0;
                    float *const logits_dst = tp_sharded_router_ ? local_router_logits_.data() : router_logits_.data();
                    const int r_base = local_router_experts / rt_nt;
                    const int r_rem = local_router_experts % rt_nt;
                    const int r_extra_start = rt_nt - r_rem;
                    const int le_begin = rt_tid * r_base + std::max(0, rt_tid - r_extra_start);
                    const int le_end = le_begin + r_base + (rt_tid >= r_extra_start ? 1 : 0);
                    const int shared_gate_tid = (r_extra_start > 1) ? (r_extra_start - 1) : (rt_nt - 1);
                    if (shared_gate_inp_ptr && rt_tid == shared_gate_tid)
                    {
                        const float dot = primitives::vec_dot(shared_gate_inp_ptr, mixed_ptr, d_model);
                        shared_gate_scalar = 1.0f / (1.0f + std::exp(-dot));
                    }
                    alignas(64) float local_a[kMaxPrivateActivationFloats];
                    if (gate_type == TensorType::FP16)
                    {
                        const float *act_ptr = rounded_a;
                        if (d_model <= kMaxPrivateActivationFloats)
                        {
                            staggeredRoundRowToFP16RNEPrivate(mixed_ptr, local_a, d_model, isa);
                            act_ptr = local_a;
                        }
                        else
                        {
                            roundRowToFP16RNEInTeam(mixed_ptr, rounded_a, d_model, isa);
                        }
                        int le = le_begin;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (isa >= ISALevel::AVX512 && (d_model % 256) == 0)
                        {
                            for (; le + 4 <= le_end; le += 4)
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::FP16, false, false>(
                                    act_ptr, router_gate_data, static_cast<std::size_t>(expert_base + le) * static_cast<std::size_t>(d_model), d_model, logits_dst + le);
                        }
#endif
#if defined(__AVX2__)
                        if (isa == ISALevel::AVX2 && (d_model % 256) == 0)
                        {
                            for (; le + 4 <= le_end; le += 4)
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::FP16, false, false>(
                                    act_ptr, router_gate_data, static_cast<std::size_t>(expert_base + le) * static_cast<std::size_t>(d_model), d_model, logits_dst + le);
                        }
#endif
                        for (; le < le_end; ++le)
                        {
                            const int e = expert_base + le;
                            logits_dst[static_cast<size_t>(le)] =
                                gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                                    act_ptr, router_gate_data,
                                    static_cast<std::size_t>(e) * static_cast<std::size_t>(d_model),
                                    d_model, isa);
                        }
                        cpu::retainedTeamBarrier();
                    }
                    else if (gate_type == TensorType::BF16)
                    {
                        const float *act_ptr = mixed_ptr;
                        if (d_model <= kMaxPrivateActivationFloats)
                        {
                            staggeredCopyFloatsPrivate(mixed_ptr, local_a, d_model);
                            act_ptr = local_a;
                        }
                        int le = le_begin;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (isa >= ISALevel::AVX512 && (d_model % 256) == 0)
                        {
                            for (; le + 4 <= le_end; le += 4)
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::BF16, false, false>(
                                    act_ptr, router_gate_data, static_cast<std::size_t>(expert_base + le) * static_cast<std::size_t>(d_model), d_model, logits_dst + le);
                        }
#endif
#if defined(__AVX2__)
                        if (isa == ISALevel::AVX2 && (d_model % 256) == 0)
                        {
                            for (; le + 4 <= le_end; le += 4)
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::BF16, false, false>(
                                    act_ptr, router_gate_data, static_cast<std::size_t>(expert_base + le) * static_cast<std::size_t>(d_model), d_model, logits_dst + le);
                        }
#endif
                        for (; le < le_end; ++le)
                        {
                            const int e = expert_base + le;
                            logits_dst[static_cast<size_t>(le)] =
                                gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                                    act_ptr, router_gate_data,
                                    static_cast<std::size_t>(e) * static_cast<std::size_t>(d_model),
                                    d_model, isa);
                        }
                        cpu::retainedTeamBarrier();
                    }
                    else
                    {
                        const float *act_ptr = mixed_ptr;
                        if (d_model <= kMaxPrivateActivationFloats)
                        {
                            staggeredCopyFloatsPrivate(mixed_ptr, local_a, d_model);
                            act_ptr = local_a;
                        }
                        const float *w_fp32 = static_cast<const float *>(router_gate_data);
                        int le = le_begin;
#if defined(__AVX512F__)
                        if (isa >= ISALevel::AVX512 && (le_end - le) == 5 && (d_model % 32) == 0)
                        {
                            const int e0 = expert_base + le;
                            const float *r0 = w_fp32 + static_cast<size_t>(e0) * static_cast<std::size_t>(d_model);
                            const float *r1 = r0 + d_model;
                            const float *r2 = r1 + d_model;
                            const float *r3 = r2 + d_model;
                            const float *r4 = r3 + d_model;
                            __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
                            __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
                            __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
                            __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
                            __m512 a4 = _mm512_setzero_ps(), b4 = _mm512_setzero_ps();
                            for (int i = 0; i < d_model; i += 32)
                            {
                                if (i + 128 < d_model)
                                {
                                    _mm_prefetch(reinterpret_cast<const char *>(r0 + i + 128), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char *>(r1 + i + 128), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char *>(r2 + i + 128), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char *>(r3 + i + 128), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char *>(r4 + i + 128), _MM_HINT_T0);
                                }
                                const __m512 x0 = _mm512_loadu_ps(act_ptr + i);
                                const __m512 x1 = _mm512_loadu_ps(act_ptr + i + 16);
                                a0 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(r0 + i), a0);
                                b0 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(r0 + i + 16), b0);
                                a1 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(r1 + i), a1);
                                b1 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(r1 + i + 16), b1);
                                a2 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(r2 + i), a2);
                                b2 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(r2 + i + 16), b2);
                                a3 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(r3 + i), a3);
                                b3 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(r3 + i + 16), b3);
                                a4 = _mm512_fmadd_ps(x0, _mm512_loadu_ps(r4 + i), a4);
                                b4 = _mm512_fmadd_ps(x1, _mm512_loadu_ps(r4 + i + 16), b4);
                            }
                            logits_dst[le + 0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
                            logits_dst[le + 1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
                            logits_dst[le + 2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
                            logits_dst[le + 3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
                            logits_dst[le + 4] = _mm512_reduce_add_ps(_mm512_add_ps(a4, b4));
                            le += 5;
                        }
#endif
                        for (; le + 4 <= le_end; le += 4)
                        {
                            const int e0 = expert_base + le;
                            alignas(16) float tmp4[4];
                            primitives::vec_dot_four_rows(
                                act_ptr,
                                w_fp32 + static_cast<size_t>(e0) * static_cast<std::size_t>(d_model),
                                d_model, static_cast<std::size_t>(d_model), tmp4, 1u);
                            std::memcpy(logits_dst + le, tmp4, 4u * sizeof(float));
                        }
                        for (; le < le_end; ++le)
                        {
                            const int e = expert_base + le;
                            logits_dst[static_cast<size_t>(le)] = primitives::vec_dot(
                                w_fp32 + static_cast<size_t>(e) * static_cast<std::size_t>(d_model),
                                act_ptr, d_model);
                        }
                        cpu::retainedTeamBarrier();
                    }
                    if (tp_sharded_router_)
                    {
                        if (!tp_ctx_->allgatherFloats(
                                local_router_logits_.data(),
                                router_logits_.data(),
                                static_cast<size_t>(local_router_experts)))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }

                    mark(2);
                    // Zero-barrier deterministic thread-local routing + cached MoE plan finalization:
                    // Every thread observes the identical router_logits_ after the #pragma omp for
                    // implicit barrier, computes softmax + top-k + plan into L1d-hot thread stack
                    // storage (eliminating 10.3 MiB of cold per-layer worker_routed_plans_ L3 thrashing!),
                    // and enters executePreparedStandaloneMoEOneRowInTeam with ZERO OMP_SINGLE barrier!
                    constexpr int kMaxLocalRouterExperts = 512;
                    const int cur_workers_rt = std::max(1, omp_get_num_threads());
                    const bool can_zero_barrier_routing =
                        parallel_router_q8 && decl_.routed.has_value() &&
                        cached_moe_valid_ && cached_moe_workers_ == cur_workers_rt &&
                        cached_moe_isa_ == isa && num_experts <= kMaxLocalRouterExperts &&
                        top_k <= static_cast<int>(CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes);
                    alignas(64) CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan local_routed_plan(
                        CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::UninitTag{});
                    if (can_zero_barrier_routing)
                    {
                        if (ok.load(std::memory_order_relaxed))
                        {
                            alignas(64) float local_probs[kMaxLocalRouterExperts];
                            std::memcpy(local_probs, router_logits_.data(), static_cast<size_t>(num_experts) * sizeof(float));
                            primitives::softmax_row_fp32(local_probs, num_experts);
                            int top_count = 0;
                            float min_top_val = -std::numeric_limits<float>::infinity();
                            int min_top_id = 0;
                            for (int e = 0; e < num_experts; ++e)
                            {
                                const float v = local_probs[e];
                                if (top_count == top_k && (v < min_top_val || (v == min_top_val && e > min_top_id)))
                                    continue;
                                int pos = top_count < top_k ? top_count++ : (top_k - 1);
                                while (pos > 0)
                                {
                                    const int prev_e = local_experts[static_cast<size_t>(pos - 1)];
                                    const float prev_v = local_probs[prev_e];
                                    if (v > prev_v || (v == prev_v && e < prev_e))
                                    {
                                        local_experts[static_cast<size_t>(pos)] = prev_e;
                                        --pos;
                                    }
                                    else
                                    {
                                        break;
                                    }
                                }
                                local_experts[static_cast<size_t>(pos)] = e;
                                if (top_count == top_k)
                                {
                                    min_top_id = local_experts[static_cast<size_t>(top_k - 1)];
                                    min_top_val = local_probs[min_top_id];
                                }
                            }
                            float topk_sum = 0.0f;
                            for (int k = 0; k < top_k; ++k)
                                topk_sum += local_probs[local_experts[static_cast<size_t>(k)]];
                            const bool is_master = (omp_get_thread_num() == 0);
                            for (int k = 0; k < top_k; ++k)
                            {
                                const int eid = local_experts[static_cast<size_t>(k)];
                                const float w = rt.norm_topk_prob ? (local_probs[eid] / topk_sum) : local_probs[eid];
                                local_weights[static_cast<size_t>(k)] = w;
                                if (is_master)
                                {
                                    selected_experts[static_cast<size_t>(k)] = eid;
                                    selected_weights[static_cast<size_t>(k)] = w;
                                    out_idx_ptr[k] = static_cast<float>(eid);
                                    out_wt_ptr[k] = w;
                                }
                            }
                            const auto &rparams = *decl_.routed;
                            const int inter = rparams.expert_intermediate;
                            const size_t act_blocks_per_route = static_cast<size_t>(inter) / Q8_1Block::BLOCK_SIZE;
                            int local_k = 0;
                            std::array<int, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> owned_experts;
                            for (int k = 0; k < top_k; ++k)
                            {
                                const int eid = local_experts[static_cast<size_t>(k)];
                                if (has_partial_expert_mask_ && !routed_expert_mask_[static_cast<size_t>(eid)])
                                    continue;
                                owned_experts[static_cast<size_t>(local_k)] = eid;
                                local_owned_weights[static_cast<size_t>(local_k)] = local_weights[static_cast<size_t>(k)];
                                ++local_k;
                            }
                            bool all_ok = (router_q8_dst != nullptr);
                            if (cached_uniform_entries_valid_)
                            {
                                // Ultra-compact 24B/expert lookup (6 KiB/layer = 240 KiB across all 40 layers,
                                // L2-hot!) instead of scattered 128B RowEntry tables (3.84 MiB L3 thrash!).
                                for (int r = 0; all_ok && r < local_k; ++r)
                                {
                                    const auto &cw = cached_compact_weights_[static_cast<size_t>(owned_experts[static_cast<size_t>(r)])];
                                    if (!cw.gate || !cw.up || !cw.down)
                                    {
                                        all_ok = false;
                                        break;
                                    }
                                    auto &ge = local_routed_plan.gate_plans[static_cast<size_t>(2 * r)];
                                    auto &ue = local_routed_plan.gate_plans[static_cast<size_t>(2 * r + 1)];
                                    auto &de = local_routed_plan.down_plans[static_cast<size_t>(r)];
                                    ge = cached_uniform_gate_tmpl_;
                                    ge.weights = cw.gate;
                                    ge.input = router_q8_dst;
                                    ge.output = routed_gate_ptr + static_cast<size_t>(r) * static_cast<size_t>(inter);
                                    ue = cached_uniform_up_tmpl_;
                                    ue.weights = cw.up;
                                    ue.input = router_q8_dst;
                                    ue.output = routed_up_ptr + static_cast<size_t>(r) * static_cast<size_t>(inter);
                                    de = cached_uniform_down_tmpl_;
                                    de.weights = cw.down;
                                    de.input = routed_swiglu_q8_ptr + static_cast<size_t>(r) * act_blocks_per_route;
                                    de.output = routed_down_ptr + static_cast<size_t>(r) * static_cast<size_t>(d_model);
                                }
                            }
                            else
                            {
                                for (int r = 0; all_ok && r < local_k; ++r)
                                {
                                    const size_t eid = static_cast<size_t>(owned_experts[static_cast<size_t>(r)]);
                                    if (!cached_gate_entries_[eid].weights || !cached_up_entries_[eid].weights ||
                                        !cached_down_entries_[eid].weights)
                                    {
                                        all_ok = false;
                                        break;
                                    }
                                    auto &ge = local_routed_plan.gate_plans[static_cast<size_t>(2 * r)];
                                    auto &ue = local_routed_plan.gate_plans[static_cast<size_t>(2 * r + 1)];
                                    auto &de = local_routed_plan.down_plans[static_cast<size_t>(r)];
                                    ge = cached_gate_entries_[eid];
                                    ge.input = router_q8_dst;
                                    ge.output = routed_gate_ptr + static_cast<size_t>(r) * static_cast<size_t>(inter);
                                    ue = cached_up_entries_[eid];
                                    ue.input = router_q8_dst;
                                    ue.output = routed_up_ptr + static_cast<size_t>(r) * static_cast<size_t>(inter);
                                    de = cached_down_entries_[eid];
                                    de.input = routed_swiglu_q8_ptr + static_cast<size_t>(r) * act_blocks_per_route;
                                    de.output = routed_down_ptr + static_cast<size_t>(r) * static_cast<size_t>(d_model);
                                }
                            }
                            size_t planned_routes = static_cast<size_t>(local_k);
                            if (all_ok && fuse_shared_into_routed)
                            {
                                const Q8_1Block *sh_q8 =
                                    (shared_in_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                        ? router_q8_dst
                                        : shared_in_q8_.data();
                                const size_t sr = static_cast<size_t>(local_k);
                                auto &ge = local_routed_plan.gate_plans[2 * sr];
                                auto &ue = local_routed_plan.gate_plans[2 * sr + 1];
                                auto &de = local_routed_plan.down_plans[sr];
                                ge = cached_sh_gate_entry_;
                                ge.input = sh_q8;
                                ge.output = sh_gate_ptr;
                                ue = cached_sh_up_entry_;
                                ue.input = sh_q8;
                                ue.output = sh_up_ptr;
                                de = cached_sh_down_entry_;
                                de.input = routed_swiglu_q8_ptr + sr * act_blocks_per_route;
                                de.output = shared_out_ptr;
                                planned_routes = sr + 1u;
                            }
                            if (!all_ok || (planned_routes > 0 &&
                                            !CPUNativeQuantisedGemmKernel::finalizeStandaloneMoEOneRowPlan(
                                                local_routed_plan, planned_routes, d_model, inter,
                                                cur_workers_rt, isa, routed_splitk_cap)))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                            active_routed_plan = &local_routed_plan;
                            active_selected_weights = local_owned_weights.data();
                            active_local_k = local_k;
                        }
                    }
                    else
                    {
                    // Single-thread softmax + top-k + router Q8_1 publication + routed(+shared) MoE plan prep
                    // (implicit barrier publishes everything to all workers with ZERO extra barriers!).
                    auto finalize_routing = [&]() {
                        if (!ok.load(std::memory_order_relaxed))
                            return;
                        primitives::softmax_row_fp32(router_logits_.data(), num_experts);
                        const float *probs = router_logits_.data();
                        // Fast O(N) insertion top-k scan preserving exact descending probability +
                        // ascending expert-id tie-breaking order of std::iota + std::partial_sort.
                        int top_count = 0;
                        float min_top_val = -std::numeric_limits<float>::infinity();
                        int min_top_id = 0;
                        for (int e = 0; e < num_experts; ++e)
                        {
                            const float v = probs[e];
                            if (top_count == top_k && (v < min_top_val || (v == min_top_val && e > min_top_id)))
                                continue;
                            int pos = top_count < top_k ? top_count++ : (top_k - 1);
                            while (pos > 0)
                            {
                                const int prev_e = selected_experts[static_cast<size_t>(pos - 1)];
                                const float prev_v = probs[prev_e];
                                if (v > prev_v || (v == prev_v && e < prev_e))
                                {
                                    selected_experts[static_cast<size_t>(pos)] = prev_e;
                                    --pos;
                                }
                                else
                                {
                                    break;
                                }
                            }
                            selected_experts[static_cast<size_t>(pos)] = e;
                            if (top_count == top_k)
                            {
                                min_top_id = selected_experts[static_cast<size_t>(top_k - 1)];
                                min_top_val = probs[min_top_id];
                            }
                        }
                        float topk_sum = 0.0f;
                        for (int k = 0; k < top_k; ++k)
                            topk_sum += probs[selected_experts[static_cast<size_t>(k)]];
                        for (int k = 0; k < top_k; ++k)
                        {
                            const int eid = selected_experts[static_cast<size_t>(k)];
                            const float w = rt.norm_topk_prob ? (probs[eid] / topk_sum) : probs[eid];
                            selected_weights[static_cast<size_t>(k)] = w;
                            out_idx_ptr[k] = static_cast<float>(eid);
                            out_wt_ptr[k] = w;
                        }
                        if (!decl_.routed.has_value() && rt.cpu_expert_storage_cache &&
                            rt.layer_idx >= 0 && rt.cpu_expert_storage_cache->managesLayer(rt.layer_idx) &&
                            rt.cpu_expert_storage_cache->geometry().policy().exactPrefetchEnabled())
                        {
                            rt.cpu_expert_storage_cache->prefetchExact(
                                rt.layer_idx, std::span<const int>(selected_experts.data(), static_cast<size_t>(top_k)));
                        }
                        if (parallel_router_q8)
                        {
                            if (!decl_.routed.has_value())
                                cpu_moe_kernel->markRouterQ8HiddenPublished(mixed_ptr, 1, d_model);
                            published_router_q8 = router_q8_dst;
                        }
                        else
                        {
                            if (!cpu_moe_kernel->publishTransportedRouterQ8Hidden(mixed_ptr, 1, d_model))
                            {
                                ok.store(false, std::memory_order_relaxed);
                                return;
                            }
                            published_router_q8 = cpu_moe_kernel->publishedRouterQ8Hidden(mixed_ptr, 1, d_model);
                        }
                        if (decl_.routed && published_router_q8)
                        {
                            const auto &rparams = *decl_.routed;
                            const int inter = rparams.expert_intermediate;
                            const size_t act_blocks_per_route = static_cast<size_t>(inter) / Q8_1Block::BLOCK_SIZE;
                            const int cur_workers = std::max(1, omp_get_num_threads());
                            const bool use_cached = cached_moe_valid_ &&
                                                    cached_moe_workers_ == cur_workers &&
                                                    cached_moe_isa_ == isa;
                            int local_k = 0;
                            std::array<int, kDeviceMoEMaxTopK> owned_experts{};
                            for (int k = 0; k < top_k; ++k)
                            {
                                const int eid = selected_experts[static_cast<size_t>(k)];
                                if (has_partial_expert_mask_ && !routed_expert_mask_[static_cast<size_t>(eid)])
                                    continue;
                                owned_experts[static_cast<size_t>(local_k)] = eid;
                                team_selected_owned_weights_[static_cast<size_t>(local_k)] = selected_weights[static_cast<size_t>(k)];
                                ++local_k;
                            }
                            team_selected_local_k_ = local_k;
                            if (ssd_routed_)
                            {
                                if (!cpu::qwen4exp_moe::startSSDMoESplitAcquireAndPlanOneRow(
                                        rparams.cpu_expert_storage_cache.get(), rparams.layer_idx, mixed_ptr,
                                        std::span<const int>(selected_experts.data(), static_cast<size_t>(top_k)),
                                        published_router_q8, routed_gate_ptr, routed_up_ptr,
                                        routed_swiglu_q8_ptr, routed_down_ptr, d_model, inter,
                                        cur_workers, isa, routed_splitk_cap,
                                        ssd_split, routed_plan, ssd_has_hits, ssd_has_misses))
                                {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                            }
                            else if (use_cached)
                            {
                                bool all_ok = true;
                                for (int r = 0; r < local_k; ++r)
                                {
                                    const size_t eid = static_cast<size_t>(owned_experts[static_cast<size_t>(r)]);
                                    if (!cached_gate_entries_[eid].weights || !cached_up_entries_[eid].weights ||
                                        !cached_down_entries_[eid].weights)
                                    {
                                        all_ok = false;
                                        break;
                                    }
                                    auto &ge = routed_plan.gate_plans[static_cast<size_t>(2 * r)];
                                    auto &ue = routed_plan.gate_plans[static_cast<size_t>(2 * r + 1)];
                                    auto &de = routed_plan.down_plans[static_cast<size_t>(r)];
                                    ge = cached_gate_entries_[eid];
                                    ge.input = published_router_q8;
                                    ge.output = routed_gate_ptr + static_cast<size_t>(r) * static_cast<size_t>(inter);
                                    ue = cached_up_entries_[eid];
                                    ue.input = published_router_q8;
                                    ue.output = routed_up_ptr + static_cast<size_t>(r) * static_cast<size_t>(inter);
                                    de = cached_down_entries_[eid];
                                    de.input = routed_swiglu_q8_ptr + static_cast<size_t>(r) * act_blocks_per_route;
                                    de.output = routed_down_ptr + static_cast<size_t>(r) * static_cast<size_t>(d_model);
                                }
                                size_t planned_routes = static_cast<size_t>(local_k);
                                if (all_ok && fuse_shared_into_routed)
                                {
                                    const Q8_1Block *sh_q8 =
                                        (shared_in_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                            ? published_router_q8
                                            : shared_in_q8_.data();
                                    const size_t sr = static_cast<size_t>(local_k);
                                    auto &ge = routed_plan.gate_plans[2 * sr];
                                    auto &ue = routed_plan.gate_plans[2 * sr + 1];
                                    auto &de = routed_plan.down_plans[sr];
                                    ge = cached_sh_gate_entry_;
                                    ge.input = sh_q8;
                                    ge.output = sh_gate_ptr;
                                    ue = cached_sh_up_entry_;
                                    ue.input = sh_q8;
                                    ue.output = sh_up_ptr;
                                    de = cached_sh_down_entry_;
                                    de.input = routed_swiglu_q8_ptr + sr * act_blocks_per_route;
                                    de.output = shared_out_ptr;
                                    planned_routes = sr + 1u;
                                }
                                if (!all_ok || (planned_routes > 0 &&
                                                !CPUNativeQuantisedGemmKernel::finalizeStandaloneMoEOneRowPlan(
                                                    routed_plan, planned_routes, d_model, inter,
                                                    cur_workers, isa, routed_splitk_cap)))
                                {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                            }
                            else
                            {
                                using Projection = CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc;
                                std::array<Projection, 2 * CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> gate_up{};
                                std::array<Projection, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> down{};
                                bool all_native = true;
                                for (int r = 0; r < local_k; ++r)
                                {
                                    const size_t eid = static_cast<size_t>(owned_experts[static_cast<size_t>(r)]);
                                    auto *g_eng = routed_gate_native_[eid];
                                    auto *u_eng = routed_up_native_[eid];
                                    auto *d_eng = routed_down_native_[eid];
                                    if (!g_eng || !u_eng || !d_eng)
                                    {
                                        all_native = false;
                                        break;
                                    }
                                    gate_up[static_cast<size_t>(2 * r)] = Projection{
                                        .kernel = g_eng,
                                        .input_q8 = published_router_q8,
                                        .output = routed_gate_ptr + static_cast<size_t>(r) * static_cast<size_t>(inter),
                                        .rows = 1, .n = inter, .ldc = inter};
                                    gate_up[static_cast<size_t>(2 * r + 1)] = Projection{
                                        .kernel = u_eng,
                                        .input_q8 = published_router_q8,
                                        .output = routed_up_ptr + static_cast<size_t>(r) * static_cast<size_t>(inter),
                                        .rows = 1, .n = inter, .ldc = inter};
                                    down[static_cast<size_t>(r)] = Projection{
                                        .kernel = d_eng,
                                        .input_q8 = routed_swiglu_q8_ptr + static_cast<size_t>(r) * act_blocks_per_route,
                                        .output = routed_down_ptr + static_cast<size_t>(r) * static_cast<size_t>(d_model),
                                        .rows = 1, .n = d_model, .ldc = d_model};
                                }
                                size_t planned_routes = static_cast<size_t>(local_k);
                                if (all_native && fuse_shared_into_routed)
                                {
                                    const Q8_1Block *sh_q8 =
                                        (shared_in_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                            ? published_router_q8
                                            : shared_in_q8_.data();
                                    const size_t sr = static_cast<size_t>(local_k);
                                    gate_up[2 * sr] = Projection{
                                        .kernel = shared_gate_.native_engine,
                                        .input_q8 = sh_q8,
                                        .output = sh_gate_ptr,
                                        .rows = 1, .n = inter, .ldc = inter};
                                    gate_up[2 * sr + 1] = Projection{
                                        .kernel = shared_up_.native_engine,
                                        .input_q8 = sh_q8,
                                        .output = sh_up_ptr,
                                        .rows = 1, .n = inter, .ldc = inter};
                                    down[sr] = Projection{
                                        .kernel = shared_down_.native_engine,
                                        .input_q8 = routed_swiglu_q8_ptr + sr * act_blocks_per_route,
                                        .output = shared_out_ptr,
                                        .rows = 1, .n = d_model, .ldc = d_model};
                                    planned_routes = sr + 1u;
                                }
                                if (!all_native ||
                                    (planned_routes > 0 &&
                                     !CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowPlan(
                                         routed_plan,
                                         std::span(gate_up).first(2u * planned_routes),
                                         std::span(down).first(planned_routes),
                                         d_model, inter, cur_workers, isa,
                                         routed_splitk_cap)))
                                {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                            }
                        }
                    };
                    OMP_SINGLE(finalize_routing);
                    if (decl_.routed)
                    {
                        active_local_k = team_selected_local_k_;
                        active_selected_weights = team_selected_owned_weights_.data();
                    }
                    }
                }
                mark(3);

                // 3. Shared Expert FFN (when not fused into the unified routed+shared plan below).
                if (ok.load(std::memory_order_relaxed) && !fuse_shared_into_routed)
                {
                    if (shared_all_native)
                    {
                        const auto sh_policy = shared_gate_.native_engine->packedWeights().numerical_policy;
                        const Q8_1Block *sh_q8 = nullptr;
                        if (sh_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert && published_router_q8)
                        {
                            sh_q8 = published_router_q8;
                        }
                        else if (need_shared_in_q8_pre_router)
                        {
                            sh_q8 = shared_in_q8_.data();
                        }
                        else
                        {
                            quantizeRowToQ8InTeam(mixed_ptr, shared_in_q8_.data(), d_model, sh_policy);
                            sh_q8 = shared_in_q8_.data();
                        }
                        std::array<FusedGemvDesc, 2> gu_descs{{
                            {.packed = &shared_gate_.native_engine->packedWeights(),
                             .output = sh_gate_ptr,
                             .bias = nullptr,
                             .N = sh_inter,
                             .policy_n = shared_gate_.policy_n},
                            {.packed = &shared_up_.native_engine->packedWeights(),
                             .output = sh_up_ptr,
                             .bias = nullptr,
                             .N = sh_inter,
                             .policy_n = shared_up_.policy_n},
                        }};
                        runNativeQuantisedBundleInTeam(sh_q8, gu_descs.data(), 2, partials);

                        // Fused SwiGLU -> Q8_1 -> shared_down:
                        // For compact intermediates (e.g. TP=2 sh_inter=256 -> 8 Q8_1 blocks = 288B),
                        // compute thread-local SwiGLU->Q8_1 directly in private L1d right after the
                        // Gate/Up barrier, eliminating a full 28-core OpenMP barrier + cross-core HitM.
                        const auto down_policy = shared_down_.native_engine->packedWeights().numerical_policy;
                        const int sh_chunks = (sh_inter + 63) / 64;
                        constexpr int kMaxLocalSharedSwiGLUInter = 1024;
                        static const size_t l1d_bytes = []() noexcept -> size_t {
                            const auto &obs = cpu_cache_observation();
                            const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                                    : static_cast<size_t>(cpu_l1_cache_size());
                            return std::max<size_t>(16u * 1024u, l1 > 0 ? l1 : size_t{32u * 1024u});
                        }();
                        const int l1_inter_cap = std::min(
                            kMaxLocalSharedSwiGLUInter,
                            static_cast<int>(((l1d_bytes / 16u) / sizeof(Q8_1Block)) * 32u));
                        const bool fuse_local_shared_swiglu =
                            (sh_inter > 0 && sh_inter <= l1_inter_cap &&
                             (sh_inter % 64) == 0 && omp_get_num_threads() > 1);
                        const Q8_1Block *shared_down_q8_ptr = shared_swiglu_q8_.data();
                        alignas(64) Q8_1Block local_shared_swiglu_q8[kMaxLocalSharedSwiGLUInter / 32];
                        if (fuse_local_shared_swiglu)
                        {
                            for (int c = 0; c < sh_chunks; ++c)
                            {
                                const int off = c * 64;
                                alignas(64) float sw[64];
                                if (down_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                    primitives::compute_swiglu_gpu_aligned_expert_serial(
                                        sh_gate_ptr + off, sh_up_ptr + off, sw, 64);
                                else
                                    primitives::compute_swiglu_serial(
                                        sh_gate_ptr + off, sh_up_ptr + off, sw, 64);
                                cpu::native_quantised::quantizeTwoActivationBlocks(
                                    sw, local_shared_swiglu_q8[static_cast<size_t>(c * 2)],
                                    local_shared_swiglu_q8[static_cast<size_t>(c * 2 + 1)], down_policy);
                            }
                            shared_down_q8_ptr = local_shared_swiglu_q8;
                        }
                        else
                        {
#pragma omp for schedule(static)
                            for (int c = 0; c < sh_chunks; ++c)
                            {
                                const int off = c * 64;
                                const int len = std::min(64, sh_inter - off);
                                alignas(64) float sw[64];
                                if (down_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                    primitives::compute_swiglu_gpu_aligned_expert_serial(
                                        sh_gate_ptr + off, sh_up_ptr + off, sw, len);
                                else
                                    primitives::compute_swiglu_serial(
                                        sh_gate_ptr + off, sh_up_ptr + off, sw, len);
                                if (len == 64)
                                {
                                    cpu::native_quantised::quantizeTwoActivationBlocks(
                                        sw, shared_swiglu_q8_[static_cast<size_t>(c * 2)],
                                        shared_swiglu_q8_[static_cast<size_t>(c * 2 + 1)], down_policy);
                                }
                                else
                                {
                                    const int blks = (len + 31) / 32;
                                    for (int b = 0; b < blks; ++b)
                                    {
                                        cpu::native_quantised::quantizeActivationBlock(
                                            sw + b * 32,
                                            shared_swiglu_q8_[static_cast<size_t>(c * 2 + b)],
                                            std::min(32, len - b * 32), down_policy);
                                    }
                                }
                            }
                        }

                        FusedGemvDesc d_desc{
                            .packed = &shared_down_.native_engine->packedWeights(),
                            .output = shared_out_ptr,
                            .bias = nullptr,
                            .N = d_model,
                            .policy_n = shared_down_.policy_n};
                        runNativeQuantisedBundleInTeam(
                            shared_down_q8_ptr, &d_desc, 1, partials, fuse_local_shared_swiglu);
                    }
                    else
                    {
                        // Floating shared expert fallback inside the same team (zero oneDNN contention).
                        if (!runFloatGemvInTeam(
                                sh.input, mixed_ptr, shared_gate_, sh.gate_scratch, sh_gate_ptr,
                                rounded_a, &float_status_, workspace_, isa) ||
                            !runFloatGemvInTeam(
                                sh.input, mixed_ptr, shared_up_, sh.up_scratch, sh_up_ptr,
                                rounded_a, &float_status_, workspace_, isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                        else
                        {
                            const int sh_chunks = (sh_inter + 63) / 64;
#pragma omp for schedule(static)
                            for (int c = 0; c < sh_chunks; ++c)
                            {
                                const int off = c * 64;
                                const int len = std::min(64, sh_inter - off);
                                primitives::compute_swiglu_serial(
                                    sh_gate_ptr + off, sh_up_ptr + off, shared_swiglu_fp32_.data() + off, len);
                            }
                            if (!runFloatGemvInTeam(
                                    sh.gate_scratch, shared_swiglu_fp32_.data(), shared_down_,
                                    sh.output, shared_out_ptr, rounded_a, &float_status_, workspace_, isa))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                    }
                }

                mark(4);
                // 4. Optional singleton-CPU Routed Expert Standalone MoE + SharedExpertGate (all in the same team!).
                if (ok.load(std::memory_order_relaxed) && decl_.routed)
                {
                    if ((!ssd_routed_ && (active_local_k > 0 || fuse_shared_into_routed)) || ssd_has_hits)
                    {
                        if (!CPUNativeQuantisedGemmKernel::executePreparedStandaloneMoEOneRowInTeam(
                                *active_routed_plan,
                                std::span<Q8_1Block>(routed_swiglu_q8_ptr, routed_swiglu_q8_count),
                                routed_splitk_ptr, routed_splitk_cap))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    if (ok.load(std::memory_order_relaxed) && (!ssd_routed_ || !ssd_has_misses))
                    {
                        mark(5);
                        // Parallel weighted route accumulation + fused SharedExpertGate in 64-float strips
                        // with reversed remainder so tid == 0 finishes first before FFN TPAllreduceStage!
                        constexpr int kStrip = 64;
                        const int n_strips = (d_model + kStrip - 1) / kStrip;
                        const int st_nt = std::max(1, omp_get_num_threads());
                        const int st_tid = omp_get_thread_num();
                        const int st_base = n_strips / st_nt;
                        const int st_rem = n_strips % st_nt;
                        const int st_extra = st_nt - st_rem;
                        const int s_begin = st_tid * st_base + std::max(0, st_tid - st_extra);
                        const int s_end = s_begin + st_base + (st_tid >= st_extra ? 1 : 0);
                        for (int s = s_begin; s < s_end; ++s)
                        {
                            const int off = s * kStrip;
                            const int len = std::min(kStrip, d_model - off);
                            const float *route_ptrs[16];
                            for (int r = 0; r < active_local_k; ++r)
                            {
                                route_ptrs[r] = routed_down_ptr +
                                                static_cast<size_t>(r) * static_cast<size_t>(d_model) + off;
                            }
                            cpu::qwen4exp_moe::fusedWeightedRouteFoldAndSharedGateSlice(
                                route_ptrs, active_selected_weights, active_local_k,
                                routed_out + off,
                                combined_out ? (shared_out_ptr + off) : nullptr,
                                combined_out ? (combined_out + off) : nullptr,
                                shared_gate_scalar, len, isa);
                        }
                        cpu::retainedTeamBarrier();
                    }
                }
                if (cpu_apportioned_endpoint_)
                {
                    if (!ok.load(std::memory_order_relaxed))
                        cpu::retainedTeamBarrier();
                    if (omp_get_thread_num() == 0)
                        cpu_apportioned_retained_lease_.reset();
                }
                mark(6);
            };
            OMP_LAYER_PARALLEL(run_team(););

            if (ssd_routed_)
            {
                ssd_split.ready_hits.release();
                if (ok.load(std::memory_order_relaxed) && ssd_has_misses && decl_.routed)
                {
                    if (!cpu::qwen4exp_moe::drainSSDMoEMicroWavesOneRow(
                            ssd_split.pending_misses,
                            std::span<const int>(selected_experts.data(), static_cast<size_t>(top_k)),
                            std::span<const float>(selected_weights.data(), static_cast<size_t>(top_k)),
                            published_router_q8, routed_gate_ptr, routed_up_ptr,
                            routed_swiglu_q8_ptr, routed_swiglu_q8_count,
                            routed_down_ptr, routed_out, shared_out_ptr, combined_out,
                            shared_gate_scalar, routed_splitk_ptr, routed_splitk_cap,
                            d_model, decl_.routed->expert_intermediate, isa))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
            }

            if (!already_in_team || omp_get_thread_num() == 0)
            {
                if (detail_timing && ok.load(std::memory_order_relaxed))
                {
                    const auto ns = [&](size_t a, size_t b) {
                        return static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(ts[b] - ts[a]).count());
                    };
                    PerfStatsCollector::recordTimingNs("mk_sub", "ffn_1_hc", ns(0, 1), "decode", "cpu");
                    const auto hns = [&](size_t a, size_t b) {
                        return static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(hc_ts[b] - hc_ts[a]).count());
                    };
                    PerfStatsCollector::recordTimingNs("mk_sub", "ffn_1a_hc_norm", hns(0, 1), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "ffn_1b_hc_down", hns(1, 2), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "ffn_1c_hc_inject", hns(2, 3), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "ffn_1d_hc_up_read", hns(3, 4), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "ffn_2_router_gemv", ns(1, 2), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "ffn_3_finalize_routing", ns(2, 3), "decode", "cpu");
                    PerfStatsCollector::recordTimingNs("mk_sub", "ffn_4_shared_sep", ns(3, 4), "decode", "cpu");
                    if (decl_.routed)
                    {
                        PerfStatsCollector::recordTimingNs("mk_sub", "ffn_5_moe_plan", ns(4, 5), "decode", "cpu");
                        PerfStatsCollector::recordTimingNs("mk_sub", "ffn_6_accum_gate", ns(5, 6), "decode", "cpu");
                    }
                }

                if (ok.load(std::memory_order_relaxed))
                {
                    if (rt.decode_histogram && rt.layer_idx >= 0)
                    {
                        rt.decode_histogram->record(
                            rt.layer_idx, selected_experts.data(), selected_weights.data(), top_k);
                    }
                    if (res.kernel_stats)
                    {
                        PerfStatsCollector::addCounter(
                            "kernel", "cpu_retained_ffn_megakernel_calls", 1.0, "decode", "cpu",
                            {{"mode", decl_.routed ? "full_singleton_ffn" : "precollective_ffn"},
                             {"isa", isaLevelName(isa)}});
                    }
                }
            }
            return ok.load(std::memory_order_relaxed);
        }

    private:
        /** @brief Immutable per-step pointers/flags resolved once on thread 0 before the retained team. */
        struct TeamResolvedState
        {
            std::span<float> partials{};
            float *rounded_a = nullptr;
            int d_model = 0;
            int num_experts = 0;
            int top_k = 0;
            int sh_inter = 0;
            const float *mixed_ptr = nullptr;
            float *out_idx_ptr = nullptr;
            float *out_wt_ptr = nullptr;
            float *shared_out_ptr = nullptr;
            TensorType gate_type = TensorType::FP32;
            const void *router_gate_data = nullptr;
            bool shared_all_native = false;
            ISALevel isa = ISALevel::Scalar;
            float *sh_gate_ptr = nullptr;
            float *sh_up_ptr = nullptr;
            CPUHCLocalPrefix::ResolvedPointers hc_ptrs{};
            const float *shared_gate_inp_ptr = nullptr;
            float *routed_out = nullptr;
            float *combined_out = nullptr;
            float *routed_gate_ptr = nullptr;
            float *routed_up_ptr = nullptr;
            float *routed_down_ptr = nullptr;
            Q8_1Block *routed_swiglu_q8_ptr = nullptr;
            size_t routed_swiglu_q8_count = 0;
            float *routed_splitk_ptr = nullptr;
            size_t routed_splitk_cap = 0;
            bool fuse_shared_into_routed = false;
            CPUProjectionNumericalPolicy shared_in_policy = CPUProjectionNumericalPolicy::BackendNative;
            bool need_shared_in_q8_pre_router = false;
            bool parallel_router_q8 = false;
            bool detail_timing = false;
            bool kernel_stats = false;
        };
        TeamResolvedState team_resolved_{};
        bool team_resolved_valid_ = false;
        int team_resolved_max_threads_ = 0;
        bool team_resolved_perf_enabled_ = false;
        std::atomic<bool> team_ok_{true};
        CPUMoEKernel *team_cpu_moe_kernel_ = nullptr;
        std::array<int, kDeviceMoEMaxTopK> team_selected_experts_{};
        std::array<float, kDeviceMoEMaxTopK> team_selected_weights_{};
        std::array<float, kDeviceMoEMaxTopK> team_selected_owned_weights_{};
        int team_selected_local_k_ = 0;
        const Q8_1Block *team_published_router_q8_ = nullptr;
        float team_shared_gate_scalar_ = 0.0f;
        CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan team_routed_plan_{};
        CPUMoEKernel *resolveCPUMoEKernel()
        {
            if (decl_.router.routed_pipeline_kernel_owner)
            {
                auto &owner = *decl_.router.routed_pipeline_kernel_owner;
                if (!owner.kernel)
                    owner.kernel = llaminar::v2::kernels::KernelFactory::createMoEKernel(device());
                return dynamic_cast<CPUMoEKernel *>(owner.kernel.get());
            }
            if (!owned_moe_kernel_)
                owned_moe_kernel_ = llaminar::v2::kernels::KernelFactory::createMoEKernel(device());
            return dynamic_cast<CPUMoEKernel *>(owned_moe_kernel_.get());
        }

        void rebuildCachedMoERowEntries(int workers, ISALevel isa)
        {
            cached_moe_valid_ = false;
            cached_uniform_entries_valid_ = false;
            cached_moe_workers_ = workers;
            cached_moe_isa_ = isa;
            if (!decl_.routed)
                return;
            const auto &rt = *decl_.routed;
            const size_t nexp = routed_gate_native_.size();
            cached_gate_entries_.assign(nexp, {});
            cached_up_entries_.assign(nexp, {});
            cached_down_entries_.assign(nexp, {});
            cached_compact_weights_.assign(nexp, {});
            bool all_ok = true;
            for (size_t e = 0; e < nexp; ++e)
            {
                if (has_partial_expert_mask_ && !routed_expert_mask_[e])
                    continue;
                if (!routed_gate_native_[e] || !routed_up_native_[e] || !routed_down_native_[e])
                {
                    all_ok = false;
                    break;
                }
                if (!CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_gate_entries_[e], routed_gate_native_[e], rt.expert_intermediate, rt.d_model, workers, isa) ||
                    !CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_up_entries_[e], routed_up_native_[e], rt.expert_intermediate, rt.d_model, workers, isa) ||
                    !CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_down_entries_[e], routed_down_native_[e], rt.d_model, rt.expert_intermediate, workers, isa))
                {
                    all_ok = false;
                    break;
                }
                cached_compact_weights_[e] = CompactExpertWeights{
                    .gate = cached_gate_entries_[e].weights,
                    .up = cached_up_entries_[e].weights,
                    .down = cached_down_entries_[e].weights,
                };
            }
            if (all_ok && shared_gate_.isSingleQ8Native() && shared_up_.isSingleQ8Native() &&
                shared_down_.isSingleQ8Native() && decl_.shared.intermediate == rt.expert_intermediate)
            {
                if (!CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_sh_gate_entry_, shared_gate_.native_engine, rt.expert_intermediate, rt.d_model, workers, isa) ||
                    !CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_sh_up_entry_, shared_up_.native_engine, rt.expert_intermediate, rt.d_model, workers, isa) ||
                    !CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_sh_down_entry_, shared_down_.native_engine, rt.d_model, rt.expert_intermediate, workers, isa))
                {
                    all_ok = false;
                }
            }
#if !defined(__aarch64__)
            if (all_ok && nexp > 0)
            {
                auto sameMeta = [](const CachedRowEntry &a, const CachedRowEntry &b) noexcept {
                    return a.tile == b.tile && a.part_range == b.part_range && a.blocks == b.blocks &&
                           a.partitions == b.partitions && a.isa == b.isa &&
                           std::memcmp(&a.lut, &b.lut, sizeof(a.lut)) == 0;
                };
                size_t first_owned = nexp;
                for (size_t e = 0; e < nexp; ++e)
                    if (!has_partial_expert_mask_ || routed_expert_mask_[e]) { first_owned = e; break; }
                bool uniform = (first_owned < nexp);
                for (size_t e = first_owned + 1; uniform && e < nexp; ++e)
                {
                    if (has_partial_expert_mask_ && !routed_expert_mask_[e])
                        continue;
                    if (!sameMeta(cached_gate_entries_[first_owned], cached_gate_entries_[e]) ||
                        !sameMeta(cached_up_entries_[first_owned], cached_up_entries_[e]) ||
                        !sameMeta(cached_down_entries_[first_owned], cached_down_entries_[e]))
                        uniform = false;
                }
                if (uniform)
                {
                    cached_uniform_gate_tmpl_ = cached_gate_entries_[first_owned];
                    cached_uniform_up_tmpl_ = cached_up_entries_[first_owned];
                    cached_uniform_down_tmpl_ = cached_down_entries_[first_owned];
                    cached_uniform_entries_valid_ = true;
                }
            }
#endif
            cached_moe_valid_ = all_ok;
        }

        ITPContext *tp_ctx_ = nullptr;
        int tp_degree_ = 1;
        int tp_rank_ = 0;
        bool tp_sharded_router_ = false;
        AlignedVector<float> local_router_logits_;
        CPUHCLocalPrefix hc_;
        CPUFFNDeclaration decl_;
        ContractedStageMetadata meta_;
        CPUProjectionHandle shared_gate_;
        CPUProjectionHandle shared_up_;
        CPUProjectionHandle shared_down_;
        std::unique_ptr<IMoEKernel> owned_moe_kernel_;
        AlignedVector<float> router_logits_;
        AlignedVector<float> router_exp_buf_;
        std::vector<int> router_sort_idx_;
        AlignedVector<Q8_1Block> router_q8_local_;
        AlignedVector<Q8_1Block> shared_in_q8_;
        AlignedVector<Q8_1Block> shared_swiglu_q8_;
        AlignedVector<float> shared_gate_buf_;
        AlignedVector<float> shared_up_buf_;
        AlignedVector<float> shared_swiglu_fp32_;
        CPUMegakernelFFNRoutedLayout routed_scratch_layout_{};
        std::vector<bool> routed_expert_mask_;
        bool has_partial_expert_mask_ = false;
        std::shared_ptr<MoEOverlayParticipantResidency> cpu_apportioned_endpoint_;
        MoEOverlayParticipantBankLease cpu_apportioned_retained_lease_;
        uint64_t cpu_apportioned_epoch_ = 0;
        std::vector<CPUNativeQuantisedGemmKernel *> routed_gate_native_;
        std::vector<CPUNativeQuantisedGemmKernel *> routed_up_native_;
        std::vector<CPUNativeQuantisedGemmKernel *> routed_down_native_;
        using CachedRowEntry = CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::RowEntry;
        struct CompactExpertWeights
        {
            const CPUNativeQuantisedPackedWeights *gate = nullptr;
            const CPUNativeQuantisedPackedWeights *up = nullptr;
            const CPUNativeQuantisedPackedWeights *down = nullptr;
        };
        std::vector<CachedRowEntry> cached_gate_entries_;
        std::vector<CachedRowEntry> cached_up_entries_;
        std::vector<CachedRowEntry> cached_down_entries_;
        std::vector<CompactExpertWeights> cached_compact_weights_;
        CachedRowEntry cached_uniform_gate_tmpl_{};
        CachedRowEntry cached_uniform_up_tmpl_{};
        CachedRowEntry cached_uniform_down_tmpl_{};
        bool cached_uniform_entries_valid_ = false;
        CachedRowEntry cached_sh_gate_entry_{};
        CachedRowEntry cached_sh_up_entry_{};
        CachedRowEntry cached_sh_down_entry_{};
        int cached_moe_workers_ = 0;
        ISALevel cached_moe_isa_ = ISALevel::Scalar;
        bool cached_moe_valid_ = false;
        bool ssd_routed_ = false;
        size_t required_partials_floats_ = 0;
        size_t max_rounded_a_floats_ = 0;
        AlignedVector<std::byte> fallback_routed_scratch_;
        AlignedVector<float> fallback_partials_;
        AlignedVector<float> fallback_rounded_a_;
        float float_status_ = 1.0f;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

} // namespace

// =============================================================================
// Public Graph Lowerers
// =============================================================================

void lowerRetainedCPUGDN(ComputeGraph &graph,
                         const std::string &gdnProjectionName,
                         const std::string &previousInputBoundary,
                         ITPContext *tpCtx)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const auto *proj_node = graph.getNode(gdnProjectionName);
    const auto *proj_stage = proj_node ? dynamic_cast<const GDNProjectionStage *>(proj_node->stage.get()) : nullptr;
    if (!proj_stage)
        return;
    const auto &p = proj_stage->getParams();
    if (!p.device_id.is_cpu() || p.m != 1 || p.k <= 0 ||
        p.force_decode_equivalent_verifier_prefill || p.verifier_row_range.has_value() ||
        !p.prepared_store || !p.prepared_ref_qkv || !p.prepared_ref_z ||
        !p.prepared_ref_a || !p.prepared_ref_b || !p.input || !p.input_buffer_id)
        return;

    // Verify closed downstream chain: gdn_proj -> short_conv -> gdn_recurrence -> gated_norm -> gdn_out_proj.
    const auto proj_consumers = graph.directConsumersOf(gdnProjectionName);
    if (proj_consumers.size() != 1u)
        return;
    const auto *conv_node = graph.getNode(proj_consumers[0]);
    const auto *conv_stage = conv_node ? dynamic_cast<const ShortConv1dStage *>(conv_node->stage.get()) : nullptr;
    if (!conv_stage)
        return;
    const auto conv_consumers = graph.directConsumersOf(proj_consumers[0]);
    if (conv_consumers.size() != 1u)
        return;
    const auto *rec_node = graph.getNode(conv_consumers[0]);
    const auto *rec_stage = rec_node ? dynamic_cast<const GDNRecurrenceStage *>(rec_node->stage.get()) : nullptr;
    if (!rec_stage)
        return;
    const auto rec_consumers = graph.directConsumersOf(conv_consumers[0]);
    if (rec_consumers.size() != 1u)
        return;
    const auto *gn_node = graph.getNode(rec_consumers[0]);
    const auto *gn_stage = gn_node ? dynamic_cast<const GatedRMSNormStage *>(gn_node->stage.get()) : nullptr;
    if (!gn_stage)
        return;
    const auto gn_consumers = graph.directConsumersOf(rec_consumers[0]);
    if (gn_consumers.size() != 1u)
        return;
    const std::string out_proj_name = gn_consumers[0];
    const auto *out_node = graph.getNode(out_proj_name);
    const auto *out_stage = out_node ? dynamic_cast<const GEMMStage *>(out_node->stage.get()) : nullptr;
    if (!out_stage)
        return;

    const auto &cp = conv_stage->getParams();
    const auto &rp = rec_stage->getParams();
    const auto &gn = gn_stage->getParams();
    const auto &op = out_stage->getParams();
    const bool out_deps_closed = std::all_of(
        out_node->dependencies.begin(), out_node->dependencies.end(),
        [&](const std::string &dep) {
            return dep == gdnProjectionName || dep == proj_consumers[0] ||
                   dep == conv_consumers[0] || dep == rec_consumers[0];
        });
    if (!out_deps_closed ||
        cp.device_id != p.device_id || rp.device_id != p.device_id ||
        gn.device_id != p.device_id || op.device_id != p.device_id ||
        cp.seq_len != 1 || cp.request_count != 1 || cp.channels != p.n_qkv ||
        cp.input != p.output_qkv || !cp.output || !cp.weight || !cp.conv_state ||
        cp.verifier_state_capture_rows != 0 || cp.speculative_state_slot_rows != 0 ||
        dynamic_cast<const CPUShortConvolution *>(cp.kernel) == nullptr ||
        rp.seq_len != 1 || rp.request_count != 1 || rp.n_heads != p.n_a ||
        rp.n_k_heads <= 0 || rp.Q != cp.output || rp.K != cp.output || rp.V != cp.output ||
        rp.alpha != p.output_a || rp.beta != p.output_b || !rp.A_log || !rp.dt_bias ||
        !rp.output || !rp.recurrence_state ||
        rp.verifier_state_capture_rows != 0 || rp.speculative_state_slot_rows != 0 ||
        dynamic_cast<const CPUGatedDeltaNet *>(rp.kernel) == nullptr ||
        gn.seq_len != 1 || gn.feature_dim != p.n_z || gn.input != rp.output ||
        gn.output != rp.output || gn.gate != p.output_z || !gn.gamma ||
        op.m != 1 || op.k != p.n_z || op.A != gn.output || !op.B || !op.C ||
        op.bias || op.bias_tensor || op.alpha != 1.0f || op.beta != 0.0f ||
        op.needs_allreduce || !op.prepared_store || !op.prepared_ref)
        return;

    // Find direct HC ResidualRead feeding gdn_proj.
    std::string read_name;
    for (const auto &dep : proj_node->dependencies)
    {
        const auto *node = graph.getNode(dep);
        const auto *prim = node ? dynamic_cast<const Primitive *>(node->stage.get()) : nullptr;
        const auto *read = prim ? std::get_if<Primitive::ResidualRead>(&prim->getParams().operation) : nullptr;
        if (read && read->output.tensor == p.input && read->output.buffer == *p.input_buffer_id &&
            read->output.byteOffset == 0)
        {
            if (!read_name.empty())
                return;
            read_name = dep;
        }
    }
    if (read_name.empty())
        return;

    CPUHCRegionNodes hc_region{};
    if (!discoverCPUHCRegion(graph, read_name, previousInputBoundary, hc_region))
        return;

    std::vector<std::string> member_names;
    if (!hc_region.previous_write.empty())
        member_names.push_back(hc_region.previous_write);
    member_names.push_back(hc_region.branch_norm);
    member_names.push_back(hc_region.down);
    if (!hc_region.read_activation.empty())
        member_names.push_back(hc_region.read_activation);
    member_names.push_back(hc_region.up);
    member_names.push_back(hc_region.read);
    if (!hc_region.injection.empty())
        member_names.push_back(hc_region.injection);
    member_names.push_back(gdnProjectionName);
    member_names.push_back(proj_consumers[0]);
    member_names.push_back(conv_consumers[0]);
    member_names.push_back(rec_consumers[0]);
    member_names.push_back(out_proj_name);

    ContractedStageMetadata meta;
    meta.absorb(graph, member_names);

    auto replacement = std::make_unique<RetainedCPUGDNStage>(
        hc_region, CPUGDNDeclaration{p, cp, rp, gn, op}, std::move(meta), tpCtx);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> members;
    members.reserve(member_names.size());
    for (const auto &m : member_names)
        members.push_back(composer.ref(m));

    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members),
        .terminal = composer.ref(out_proj_name),
        .replacement = std::move(replacement),
    });
}

void lowerRetainedCPUQSAAttention(ComputeGraph &graph,
                                  const std::string &layerPrefix,
                                  const std::string &previousInputBoundary,
                                  ITPContext *tpCtx)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string qkv_name = layerPrefix + "qkv_proj";
    const std::string split_name = layerPrefix + "q_gate_split";
    const std::string q_norm_name = layerPrefix + "q_norm";
    const std::string k_norm_name = layerPrefix + "k_norm";
    const std::string rope_name = layerPrefix + "rope";
    const std::string replay_name = layerPrefix + "qsa_prepare_replay";
    const std::string kv_append_name = layerPrefix + "kv_append";
    const std::string key_proj_name = layerPrefix + "qsa_key_proj";
    const std::string query_proj_name = layerPrefix + "qsa_query_proj";
    const std::string indexer_name = layerPrefix + "qsa_indexer";
    const std::string attn_name = layerPrefix + "attention";
    const std::string commit_name = layerPrefix + "qsa_commit_partial";
    const std::string gate_name = layerPrefix + "attn_output_gate";
    const std::string wo_name = layerPrefix + "wo_proj";

    const auto *qkv_node = graph.getNode(qkv_name);
    const auto *split_node = graph.getNode(split_name);
    const auto *rope_node = graph.getNode(rope_name);
    const auto *replay_node = graph.getNode(replay_name);
    const auto *kva_node = graph.getNode(kv_append_name);
    const auto *key_node = graph.getNode(key_proj_name);
    const auto *query_node = graph.getNode(query_proj_name);
    const auto *q_norm_node = graph.getNode(q_norm_name);
    const auto *k_norm_node = graph.getNode(k_norm_name);
    const auto *idx_node = graph.getNode(indexer_name);
    const auto *attn_node = graph.getNode(attn_name);
    const auto *commit_node = graph.getNode(commit_name);
    const auto *gate_node = graph.getNode(gate_name);
    const auto *wo_node = graph.getNode(wo_name);

    const auto *qkv_stage = qkv_node ? dynamic_cast<const FusedQKVGEMMStage *>(qkv_node->stage.get()) : nullptr;
    const auto *split_stage = split_node ? dynamic_cast<const QGateSplitStage *>(split_node->stage.get()) : nullptr;
    const auto *rope_stage = rope_node ? dynamic_cast<const RoPEStage *>(rope_node->stage.get()) : nullptr;
    const auto *replay_stage = replay_node ? dynamic_cast<const QwenSparseAttentionStage *>(replay_node->stage.get()) : nullptr;
    const auto *kva_stage = kva_node ? dynamic_cast<const KVCacheAppendStage *>(kva_node->stage.get()) : nullptr;
    const auto *key_stage = key_node ? dynamic_cast<const GEMMStage *>(key_node->stage.get()) : nullptr;
    const auto *query_stage = query_node ? dynamic_cast<const GEMMStage *>(query_node->stage.get()) : nullptr;
    const auto *q_norm_stage = q_norm_node ? dynamic_cast<const QKNormStage *>(q_norm_node->stage.get()) : nullptr;
    const auto *k_norm_stage = k_norm_node ? dynamic_cast<const QKNormStage *>(k_norm_node->stage.get()) : nullptr;
    const auto *idx_stage = idx_node ? dynamic_cast<const QwenSparseAttentionStage *>(idx_node->stage.get()) : nullptr;
    const auto *attn_stage = attn_node ? dynamic_cast<const QwenSparseAttentionStage *>(attn_node->stage.get()) : nullptr;
    const auto *commit_stage = commit_node ? dynamic_cast<const QwenSparseAttentionStage *>(commit_node->stage.get()) : nullptr;
    const auto *gate_stage = gate_node ? dynamic_cast<const AttentionOutputGateStage *>(gate_node->stage.get()) : nullptr;
    const auto *wo_stage = wo_node ? dynamic_cast<const GEMMStage *>(wo_node->stage.get()) : nullptr;

    if (!qkv_stage || !split_stage || !rope_stage || !replay_stage || !kva_stage ||
        !key_stage || !idx_stage || !attn_stage || !gate_stage || !wo_stage)
        return;

    const auto &qkv = qkv_stage->getParams();
    const auto &sp = split_stage->getParams();
    const auto &rp = rope_stage->getParams();
    const auto &rprep = replay_stage->getParams();
    const auto *prep_op = std::get_if<QwenSparseAttentionStage::PrepareReplay>(&rprep.operation);
    const auto &kva = kva_stage->getParams();
    const auto &kp = key_stage->getParams();
    const auto &idxp = idx_stage->getParams();
    const auto *idx_op = std::get_if<QwenSparseAttentionStage::Indexer>(&idxp.operation);
    const auto &attnp = attn_stage->getParams();
    const auto *sel_op = std::get_if<QwenSparseAttentionStage::SelectedAttention>(&attnp.operation);
    const auto &gp = gate_stage->getParams();
    const auto &wp = wo_stage->getParams();

    if (!qkv.device_id.is_cpu() || qkv.m != 1 || qkv.k <= 0 ||
        qkv.projection_set != AttentionProjectionSet::QueryKeyValue ||
        qkv.bias_q || qkv.bias_k || qkv.bias_v ||
        !qkv.prepared_store || !qkv.prepared_ref_q || !qkv.prepared_ref_k || !qkv.prepared_ref_v ||
        !qkv.input || !qkv.input_buffer_id ||
        sp.seq_len != 1 || sp.head_dim <= 0 || sp.n_heads <= 0 ||
        rp.Q_out || rp.K_out || rp.operand_set != RoPEOperandSet::QueryAndOptionalKey ||
        !prep_op || rprep.rowCapacity != 1 || prep_op->liveRows.has_value() ||
        !kva.kv_cache || kva.num_tokens != 1 || kva.batch_size != 1 ||
        kva.append_semantics != KVCacheAppendSemantics::Standard ||
        kva.kv_rotation != nullptr || kva.V_dequant_out != nullptr ||
        kp.m != 1 || kp.k != qkv.k || kp.A != qkv.input || kp.bias || kp.bias_tensor ||
        !kp.prepared_store || !kp.prepared_ref ||
        !idx_op || idx_op->transactionPrior.has_value() ||
        !sel_op || attnp.rowCapacity != 1 || sel_op->gate.has_value() ||
        gp.seq_len != 1 || gp.input != sel_op->output.tensor || gp.output != sel_op->output.tensor ||
        wp.m != 1 || wp.k != gp.feature_dim || wp.A != gp.output ||
        wp.bias || wp.bias_tensor || wp.alpha != 1.0f || wp.beta != 0.0f ||
        wp.needs_allreduce || !wp.prepared_store || !wp.prepared_ref)
        return;

    if (query_stage)
    {
        const auto &qp = query_stage->getParams();
        if (qp.m != 1 || qp.k != qkv.k || qp.A != qkv.input || qp.bias || qp.bias_tensor ||
            !qp.prepared_store || !qp.prepared_ref)
            return;
    }
    if (commit_stage &&
        !std::holds_alternative<QwenSparseAttentionStage::CommitPartial>(commit_stage->getParams().operation))
        return;

    std::string read_name;
    for (const auto &dep : qkv_node->dependencies)
    {
        const auto *node = graph.getNode(dep);
        const auto *prim = node ? dynamic_cast<const Primitive *>(node->stage.get()) : nullptr;
        const auto *read = prim ? std::get_if<Primitive::ResidualRead>(&prim->getParams().operation) : nullptr;
        if (read && read->output.tensor == qkv.input && read->output.buffer == *qkv.input_buffer_id &&
            read->output.byteOffset == 0)
        {
            if (!read_name.empty())
                return;
            read_name = dep;
        }
    }
    if (read_name.empty())
        return;

    CPUHCRegionNodes hc_region{};
    if (!discoverCPUHCRegion(graph, read_name, previousInputBoundary, hc_region))
        return;

    std::vector<std::string> member_names;
    if (!hc_region.previous_write.empty())
        member_names.push_back(hc_region.previous_write);
    member_names.push_back(hc_region.branch_norm);
    member_names.push_back(hc_region.down);
    if (!hc_region.read_activation.empty())
        member_names.push_back(hc_region.read_activation);
    member_names.push_back(hc_region.up);
    member_names.push_back(hc_region.read);
    if (!hc_region.injection.empty())
        member_names.push_back(hc_region.injection);
    member_names.push_back(qkv_name);
    member_names.push_back(split_name);
    if (q_norm_stage)
        member_names.push_back(q_norm_name);
    if (k_norm_stage)
        member_names.push_back(k_norm_name);
    member_names.push_back(rope_name);
    member_names.push_back(replay_name);
    member_names.push_back(kv_append_name);
    member_names.push_back(key_proj_name);
    if (query_stage)
        member_names.push_back(query_proj_name);
    member_names.push_back(indexer_name);
    member_names.push_back(attn_name);
    if (commit_stage)
        member_names.push_back(commit_name);
    member_names.push_back(gate_name);
    member_names.push_back(wo_name);

    ContractedStageMetadata meta;
    meta.absorb(graph, member_names);

    CPUQSADeclaration decl{
        .qkv = qkv,
        .split = sp,
        .q_norm = q_norm_stage ? std::optional{q_norm_stage->getParams()} : std::nullopt,
        .k_norm = k_norm_stage ? std::optional{k_norm_stage->getParams()} : std::nullopt,
        .rope = rp,
        .replay_stage = rprep,
        .kv_append = kva,
        .key_proj = kp,
        .query_proj = query_stage ? std::optional{query_stage->getParams()} : std::nullopt,
        .indexer_stage = idxp,
        .attn_stage = attnp,
        .commit_stage = commit_stage ? std::optional{commit_stage->getParams()} : std::nullopt,
        .gate = gp,
        .wo = wp,
    };

    auto replacement = std::make_unique<RetainedCPUQSAAttentionStage>(
        hc_region, std::move(decl), std::move(meta), tpCtx);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> members;
    members.reserve(member_names.size());
    for (const auto &m : member_names)
        members.push_back(composer.ref(m));

    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members),
        .terminal = composer.ref(wo_name),
        .replacement = std::move(replacement),
    });
}

void lowerRetainedCPUFFN(ComputeGraph &graph,
                         const std::string &layerPrefix,
                         const std::string &previousAttentionBoundary,
                         ITPContext *tpCtx)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string router_name = layerPrefix + "moe_routing";
    const std::string shared_name = layerPrefix + "shared_expert_ffn";
    std::string routed_name = layerPrefix + "moe_expert_ffn";
    if (!graph.getNode(routed_name))
    {
        const std::string overlay_fast_name = layerPrefix + "moe_expert_ffn_overlay_fast";
        if (graph.getNode(overlay_fast_name))
            routed_name = overlay_fast_name;
    }
    const std::string gate_name = layerPrefix + "shared_expert_gate";

    const auto *router_node = graph.getNode(router_name);
    const auto *shared_node = graph.getNode(shared_name);
    const auto *router_stage = router_node ? dynamic_cast<const MoERoutingStage *>(router_node->stage.get()) : nullptr;
    const auto *shared_stage = shared_node ? dynamic_cast<const SharedExpertFFNStage *>(shared_node->stage.get()) : nullptr;
    if (!router_stage || !shared_stage)
        return;

    const auto &rt = router_stage->declaration();
    const auto &sh = shared_stage->declaration();
    if (!rt.device_id.is_cpu() || rt.seq_len != 1 || rt.d_model <= 0 ||
        rt.num_experts <= 0 || rt.top_k <= 0 || rt.top_k > kDeviceMoEMaxTopK ||
        rt.force_decode_equivalent_verifier_prefill || rt.owned_rows.has_value() ||
        !rt.input || !rt.gate_weights || !rt.output_indices || !rt.output_weights ||
        sh.device_id != rt.device_id || sh.seq_len != 1 || sh.d_model != rt.d_model ||
        sh.input != rt.input || sh.force_decode_equivalent_verifier_prefill ||
        !sh.prepared_store || !sh.prepared_ref_gate || !sh.prepared_ref_up || !sh.prepared_ref_down ||
        !sh.output)
        return;

    const TensorType gate_type = rt.gate_weights->native_type();
    if (gate_type != TensorType::FP32 && gate_type != TensorType::FP16 && gate_type != TensorType::BF16)
        return;

    // Locate direct HC ResidualRead feeding moe_routing.
    std::string read_name;
    for (const auto &dep : router_node->dependencies)
    {
        const auto *node = graph.getNode(dep);
        const auto *prim = node ? dynamic_cast<const Primitive *>(node->stage.get()) : nullptr;
        const auto *read = prim ? std::get_if<Primitive::ResidualRead>(&prim->getParams().operation) : nullptr;
        if (read && read->output.tensor == rt.input && read->output.byteOffset == 0)
        {
            if (!read_name.empty())
                return;
            read_name = dep;
        }
    }
    if (read_name.empty())
        return;

    // Ensure shared_expert_ffn has no outside dependencies (e.g. a collective or routed branch).
    for (const auto &dep : shared_node->dependencies)
    {
        if (dep != read_name && dep != router_name)
            return;
    }

    CPUHCRegionNodes hc_region{};
    if (!discoverCPUHCRegion(graph, read_name, previousAttentionBoundary, hc_region))
        return;

    // Check if singleton-CPU local moe_expert_ffn + shared_expert_gate can ALSO be absorbed
    // into the exact same single-OMP FFN megakernel (zero collectives between them).
    std::optional<MoEExpertComputeStage::Params> routed_params;
    std::optional<SharedExpertGateStage::Params> gate_params;
    std::string terminal_name = shared_name;

    const auto *routed_node = graph.getNode(routed_name);
    const auto *gate_node = graph.getNode(gate_name);
    const auto *routed_stage = routed_node ? dynamic_cast<const MoEExpertComputeStage *>(routed_node->stage.get()) : nullptr;
    const auto *gate_stage = gate_node ? dynamic_cast<const SharedExpertGateStage *>(gate_node->stage.get()) : nullptr;
    if (routed_stage && gate_stage)
    {
        const auto &rp = routed_stage->declaration();
        const auto &gp = gate_stage->declaration();
        const bool routed_deps_ok = std::all_of(
            routed_node->dependencies.begin(), routed_node->dependencies.end(),
            [&](const std::string &dep) {
                return dep == read_name || dep == router_name || dep == shared_name;
            });
        const bool gate_deps_ok = std::all_of(
            gate_node->dependencies.begin(), gate_node->dependencies.end(),
            [&](const std::string &dep) {
                return dep == read_name || dep == router_name || dep == shared_name || dep == routed_name;
            });
        const bool expert_mask_ok =
            rp.expert_mask.empty() || rp.expert_mask.size() == static_cast<size_t>(rt.num_experts);
        const bool has_partial_mask =
            !rp.expert_mask.empty() &&
            std::any_of(rp.expert_mask.begin(), rp.expert_mask.end(), [](bool v) { return !v; });
        const bool common_routed_ok =
            rp.device_id == rt.device_id && rp.seq_len == 1 && rp.d_model == rt.d_model &&
            rp.num_experts == rt.num_experts && rp.top_k == rt.top_k &&
            rp.input == rt.input && rp.output != nullptr &&
            rp.canonical_route_contributions == nullptr &&
            (rp.local_expert_count == -1 || rp.local_expert_count == rt.num_experts) &&
            expert_mask_ok && rp.replica_set.num_replicated == 0 &&
            !rp.force_decode_equivalent_verifier_prefill &&
            CPUNativeQuantisedGemmKernel::supportsStandaloneMoEOneRowInTeam(
                rp.d_model, rp.expert_intermediate, static_cast<size_t>(rt.top_k));
        bool all_experts_local_native =
            common_routed_ok &&
            rp.prepared_gate_gemm.size() == static_cast<size_t>(rt.num_experts) &&
            rp.prepared_up_gemm.size() == static_cast<size_t>(rt.num_experts) &&
            rp.prepared_down_gemm.size() == static_cast<size_t>(rt.num_experts);
        for (size_t e = 0; all_experts_local_native && e < static_cast<size_t>(rt.num_experts); ++e)
        {
            if (has_partial_mask && !rp.expert_mask[e])
                continue;
            all_experts_local_native =
                dynamic_cast<CPUNativeQuantisedGemmKernel *>(rp.prepared_gate_gemm[e]) != nullptr &&
                dynamic_cast<CPUNativeQuantisedGemmKernel *>(rp.prepared_up_gemm[e]) != nullptr &&
                dynamic_cast<CPUNativeQuantisedGemmKernel *>(rp.prepared_down_gemm[e]) != nullptr;
        }
        const bool ssd_routed_local_native =
            common_routed_ok && !has_partial_mask && !rp.cpu_apportioned_residency_endpoint &&
            cpu::qwen4exp_moe::isSSDRoutedLayerNativeQuantised(rp.cpu_expert_storage_cache.get(), rp.layer_idx) &&
            rp.cpu_expert_storage_cache->maxBatchPinSlots(rp.layer_idx) >= static_cast<size_t>(rt.top_k);
        const bool gate_ok =
            gp.device_id == rt.device_id && gp.seq_len == 1 && gp.d_model == rt.d_model &&
            gp.execution_role == SharedExpertGateStage::ExecutionRole::ReplicatedOwner &&
            gp.input == rt.input && gp.gate_inp != nullptr &&
            gp.shared_output == sh.output && gp.routed_residual == rp.output &&
            gp.combined_output != nullptr;

        if (routed_deps_ok && gate_deps_ok && (all_experts_local_native || ssd_routed_local_native) && gate_ok)
        {
            // The fused one-row plan evaluates plain SwiGLU after the Qwen4Exp
            // low-rank HC mixer; no model using that mixer declares an operand limit.
            if (rp.swiglu_activation.clampsOperands())
                throw std::invalid_argument("Retained CPU FFN megakernel implements no SwiGLU operand limit");
            routed_params = rp;
            gate_params = gp;
            terminal_name = gate_name;
        }
    }

    std::vector<std::string> member_names;
    if (!hc_region.previous_write.empty())
        member_names.push_back(hc_region.previous_write);
    member_names.push_back(hc_region.branch_norm);
    member_names.push_back(hc_region.down);
    if (!hc_region.read_activation.empty())
        member_names.push_back(hc_region.read_activation);
    member_names.push_back(hc_region.up);
    member_names.push_back(hc_region.read);
    if (!hc_region.injection.empty())
        member_names.push_back(hc_region.injection);
    member_names.push_back(router_name);
    member_names.push_back(shared_name);
    if (routed_params && gate_params)
    {
        member_names.push_back(routed_name);
        member_names.push_back(gate_name);
    }

    ContractedStageMetadata meta;
    meta.absorb(graph, member_names);
    meta.workspace_reqs.cpu_router_q8_storage = std::make_shared<const CPURouterQ8StorageLayout>(
        CPURouterQ8StorageLayout::declare(std::max(1, rt.seq_len), rt.d_model, rt.device_id));

    auto replacement = std::make_unique<RetainedCPUFFNStage>(
        hc_region,
        CPUFFNDeclaration{rt, sh, std::move(routed_params), std::move(gate_params)},
        std::move(meta),
        tpCtx);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> members;
    members.reserve(member_names.size());
    for (const auto &m : member_names)
        members.push_back(composer.ref(m));

    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members),
        .terminal = composer.ref(terminal_name),
        .replacement = std::move(replacement),
    });
}

} // namespace llaminar2
