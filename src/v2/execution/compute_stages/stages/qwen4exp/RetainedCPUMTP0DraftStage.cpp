/**
 * @file RetainedCPUMTP0DraftStage.cpp
 * @brief Participant-local CPU persistent single-OMP megakernel stages for Qwen4Exp MTP0.
 *
 * Implements two persistent `CPURetainedTeamMode::CollectiveTeam` megakernels:
 *   1. `RetainedCPUMTP0DraftStage`: fuses the entire `seq_len == 1` MTP0 draft body
 *      (`mtp0_norm_hidden` + `mtp0_norm_embedding` -> `mtp0_concat` -> 4-row L2-hot
 *      TP-sharded `mtp0_fc` -> `MTP0_hc_attn` -> TP-sharded `MTP0_qkv_proj` -> fused
 *      `QGateSplit + QKNorm + RoPE` -> `KV_Append` -> GQA-grouped split-KV `MTP0_attention`
 *      -> fused `AttentionOutputGate` -> TP-sharded `MTP0_wo_proj` + optional `wo_allreduce`
 *      -> `MTP0_hc_attn_write` + `MTP0_hc_ffn` -> TP-sharded `MTP0_moe_routing` -> fused
 *      standalone routed+shared `MoE` + `SharedExpertGate` + optional `ffn_allreduce` ->
 *      `MTP0_hc_ffn_write` + `mtp0_hc_head` -> `mtp0_final_norm`) into ONE retained team
 *      that runs seamlessly back-to-back with `mtp0_embedding` (`MasterSingle`) and
 *      `mtp0_lm_head` (`CollectiveTeam`) inside ONE `OMP_LAYER_PARALLEL` region.
 *   2. `RetainedCPUMTP0ShiftedKVStage`: fuses the `seq_len == 1, kv_cache_only == true`
 *      shifted-KV catchup path (`mtp0_norm_hidden` through `MTP0_kv_append`) into ONE
 *      persistent `CollectiveTeam` stage sharing the retained team with `mtp0_embedding`.
 *
 * General across all 18 NativeQuantised codebooks, FP16/BF16/FP32 weights, AQ8/Q8_1/
 * FP16/FP32/Q16_1/TQ4/TQ8 KV caches, Scalar/AVX2/AVX-512/NEON ISAs, and arbitrary CPU
 * TP counts (`1`, `2`, `4`, ...). Zero hot-path heap allocations.
 */

#include "RetainedCPUMTP0DraftStage.h"
#include "RetainedCPUMoEHelpers.h"

#include "collective/ITPContext.h"
#include "execution/compute_stages/stages/AttentionComputeStage.h"
#include "execution/compute_stages/stages/AttentionOutputGateStage.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GEMMArenaReshapeStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/compute_stages/stages/QGateSplitStage.h"
#include "execution/compute_stages/stages/QKNormStage.h"
#include "execution/compute_stages/stages/RMSNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpBranchConcatStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "models/qwen4exp/Qwen4ExpCPUMegakernelWorkspace.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/IKVCache.h"
#include "kernels/KernelFactory.h"
#include "kernels/attention/AttentionExecutionPolicy.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/CPURetainedTeamBarrier.h"
#include "kernels/cpu/attention/CPUAttentionKeyQ8Dot.h"
#include "kernels/cpu/attention/CPUQ8AttentionValue.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedScalarReference.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedTileConfig.h"
#include "kernels/cpu/gemm/CPUProjectionQ8Publication.h"
#include "kernels/cpu/gemm/CPUQ8ResidualCorrection.h"
#include "kernels/cpu/primitives/SIMDFastExp.h"
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "kernels/cpu/moe/CPUMoEKernel.h"
#include "kernels/cpu/primitives/RMSNormPrimitives.h"
#include "kernels/cpu/primitives/RoPEPrimitives.h"
#include "kernels/cpu/primitives/SwiGLUPrimitives.h"
#include "kernels/cpu/primitives/VectorPrimitives.h"
#include "kernels/cpu/qwen4exp/CPUQwen4ExpSIMD.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/AlignedVector.h"
#include "tensors/AttentionKeyQ8Tensor.h"
#include "tensors/FP16Utils.h"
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
#include <limits>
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
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace llaminar2
{
namespace
{
    using cpu::native_quantised::CPUNativeQuantisedGemmKernel;
    using cpu::native_quantised::CPUNativeQuantisedPackedWeights;
    using cpu::native_quantised::FusedGemvDesc;

    constexpr size_t kMTP0DefaultPartialFloats = 262144u;
    constexpr int kMTP0MaxPrivateActFloats = 4096;
    constexpr int kMTP0MaxSplitKVChunks = 64;
    constexpr int kMTP0MaxLocalQHeads = 64;
    constexpr int kMTP0MaxHeadDim = 256;

    inline const std::string &kMTP0RoundedA = kCPUMegakernelRoundedA;
    inline const std::string &kMTP0FFNRoutedScratch = kCPUMegakernelFFNRoutedScratch;
    using MTP0FFNRoutedLayout = CPUMegakernelFFNRoutedLayout;

    inline void requireMTP0(bool condition, const char *message)
    {
        if (!condition)
            throw std::invalid_argument(message);
    }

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

    /** @brief Collective in-team allgather safe across both ShmemSpin and non-ShmemSpin TP contexts. */
    inline bool collectiveAllgatherFloatsInTeam(
        ITPContext *tp_ctx,
        const float *send_data,
        float *recv_data,
        size_t send_count,
        std::atomic<bool> &ok_flag) noexcept
    {
        if (!tp_ctx || tp_ctx->degree() <= 1 || send_count == 0)
            return true;
        if (tp_ctx->hasFastInTeamShmemAllgather())
        {
            if (!tp_ctx->allgatherFloats(send_data, recv_data, send_count))
            {
                ok_flag.store(false, std::memory_order_relaxed);
                return false;
            }
            return true;
        }
        OMP_SINGLE([&]() {
            if (!tp_ctx->allgatherFloats(send_data, recv_data, send_count))
                ok_flag.store(false, std::memory_order_relaxed);
        });
        return ok_flag.load(std::memory_order_relaxed);
    }

    /** @brief Collective in-team in-place FP32 allreduce (always thread-0 serialized + barrier). */
    inline bool collectiveAllreduceFloatsInTeam(
        ITPContext *tp_ctx,
        float *data,
        size_t count,
        std::atomic<bool> &ok_flag) noexcept
    {
        if (!tp_ctx || tp_ctx->degree() <= 1 || count == 0)
            return true;
        OMP_SINGLE([&]() {
            if (!tp_ctx->allreduceFloats(data, count))
                ok_flag.store(false, std::memory_order_relaxed);
        });
        return ok_flag.load(std::memory_order_relaxed);
    }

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

    inline void staggeredRoundRowToFP16RNEPrivate(
        const float *src, float *local_dst, int k, ISALevel isa) noexcept
    {
        const int n_lines = k / 16;
        const int nt = std::max(1, omp_get_num_threads());
        const int tid = omp_get_thread_num();
        const int start = (n_lines > 0) ? ((tid * n_lines) / nt) : 0;
        for (int step = 0; step < n_lines; ++step)
        {
            int idx = start + step;
            if (idx >= n_lines)
                idx -= n_lines;
            const int off = idx * 16;
            gemm::round_fp32_to_fp16_rne_as_fp32_range(src, local_dst, off, off + 16, isa);
        }
        const int tail = n_lines * 16;
        if (tail < k)
            gemm::round_fp32_to_fp16_rne_as_fp32_range(src, local_dst, tail, k, isa);
    }

    inline void staggeredCopyFloatsPrivate(const float *src, float *local_dst, int k) noexcept
    {
        const int n_lines = k / 16;
        const int nt = std::max(1, omp_get_num_threads());
        const int tid = omp_get_thread_num();
        const int start = (n_lines > 0) ? ((tid * n_lines) / nt) : 0;
        for (int step = 0; step < n_lines; ++step)
        {
            int idx = start + step;
            if (idx >= n_lines)
                idx -= n_lines;
            const int off = idx * 16;
            std::memcpy(local_dst + off, src + off, 16u * sizeof(float));
        }
        const int tail = n_lines * 16;
        if (tail < k)
            std::memcpy(local_dst + tail, src + tail, static_cast<size_t>(k - tail) * sizeof(float));
    }

    inline void roundRowToFP16RNEInTeam(const float *src, float *dst, int k, ISALevel isa) noexcept
    {
        constexpr int kBlock = 64;
        const int blocks = (k + kBlock - 1) / kBlock;
#pragma omp for schedule(static) nowait
        for (int b = 0; b < blocks; ++b)
        {
            const int start = b * kBlock;
            const int end = std::min(start + kBlock, k);
            gemm::round_fp32_to_fp16_rne_as_fp32_range(src, dst, start, end, isa);
        }
        cpu::retainedTeamBarrier();
    }

    inline float dotFP32SerialFMA(const float *a, const float *b, int k) noexcept
    {
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk)
            acc = std::fma(a[kk], b[kk], acc);
        return acc;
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

    /** @brief Prepared M=1 CPU projection handle supporting NativeQuantised and FloatingPoint kernels. */
    struct MTP0ProjectionHandle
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
            requireMTP0(p.prepared_store && p.prepared_ref && p.B,
                        "MTP0 CPU megakernel projection requires prepared weight reference");
            weight = dynamic_cast<const TensorBase *>(p.B);
            engine = p.prepared_store->gemmKernel(*p.prepared_ref);
            requireMTP0(weight && engine, "MTP0 CPU megakernel projection failed to resolve prepared engine");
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
            requireMTP0(store && w, "MTP0 CPU megakernel projection requires prepared store and weight");
            weight = dynamic_cast<const TensorBase *>(w);
            engine = store->gemmKernel(ref);
            requireMTP0(weight && engine, "MTP0 CPU megakernel projection failed to resolve prepared engine");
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

    inline size_t maxPartialFloatsForHandle(const MTP0ProjectionHandle &h)
    {
        if (!h.isSingleQ8Native())
            return 0;
        return cpu::native_quantised::nativeQuantisedProjectionPartialEnvelopeFloats(
            h.native_engine->packedWeights(), 1);
    }

    /**
     * @brief Evaluate one 64-col chunk `[chunk_idx*64, chunk_idx*64+cols)` of a NativeQuantised
     *        weight matrix against one pre-quantized Q8_1 row across all 18 codebooks and ISAs.
     */
    inline void evalNativeQuantisedChunkExact(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *a_q8,
        float *dst,
        int chunk_idx,
        int cols,
        int k_tiles,
        ISALevel isa) noexcept
    {
        const int k_blocks = packed.blocks_per_row;
        const int kt_count = std::max(1, k_tiles);
        const int bpt = (k_blocks + kt_count - 1) / kt_count;

        auto eval_interval = [&](int kb0, int kb1, float *out64) noexcept {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512)
            {
                if (packed.usesNibbleLUT())
                {
                    const __m512i lut = cpu::native_quantised::build_decode_lut(packed.codebook_id);
                    cpu::native_quantised::gemv_native_quantised_avx512_chunk_native(
                        packed, a_q8, out64, chunk_idx, kb0, kb1, lut);
                }
                else
                {
                    cpu::native_quantised::gemv_native_quantised_avx512_chunk_non_nibble(
                        packed, a_q8, out64, chunk_idx, kb0, kb1);
                }
                return;
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                if (packed.usesNibbleLUT())
                {
                    const __m256i lut = cpu::native_quantised::build_decode_lut_avx2_for_codebook(packed.codebook_id);
                    cpu::native_quantised::gemv_avx2_chunk_native(
                        packed, a_q8, out64, chunk_idx, kb0, kb1, lut);
                }
                else
                {
                    cpu::native_quantised::gemv_avx2_chunk_non_nibble(
                        packed, a_q8, out64, chunk_idx, kb0, kb1);
                }
                return;
            }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (isa >= ISALevel::NEON)
            {
                cpu::native_quantised::gemvScalarOrderedPartitions(
                    packed, a_q8, out64, chunk_idx, kb1 - kb0, 1, kb1 - kb0, cols);
                return;
            }
#endif
            (void)isa;
            if (kb0 == 0 && kb1 == k_blocks)
            {
                cpu::native_quantised::gemvScalarOrderedPartitions(
                    packed, a_q8, out64, chunk_idx, k_blocks, 1, k_blocks, cols);
                return;
            }
            // Partial-K scalar fallback.
            for (int c = 0; c < cols; ++c)
                out64[c] = 0.0f;
            cpu::native_quantised::gemvScalarOrderedPartitions(
                packed, a_q8, out64, chunk_idx, k_blocks, kt_count, bpt, cols);
        };

        // Fast scalar direct ordered-partition path (handles all k_tiles cleanly).
#if !defined(__AVX2__)
        cpu::native_quantised::gemvScalarOrderedPartitions(
            packed, a_q8, dst, chunk_idx, k_blocks, kt_count, bpt, cols);
        return;
#else
        if (isa < ISALevel::AVX2)
        {
            cpu::native_quantised::gemvScalarOrderedPartitions(
                packed, a_q8, dst, chunk_idx, k_blocks, kt_count, bpt, cols);
            return;
        }
        if (kt_count <= 1)
        {
            if (cols == 64)
            {
                eval_interval(0, k_blocks, dst);
            }
            else
            {
                alignas(64) float tmp64[64];
                eval_interval(0, k_blocks, tmp64);
                std::memcpy(dst, tmp64, static_cast<size_t>(cols) * sizeof(float));
            }
            return;
        }

        alignas(64) float acc[64];
        alignas(64) float tmp[64];
        for (int kt = 0; kt < kt_count; ++kt)
        {
            const int kb0 = kt * bpt;
            const int kb1 = std::min(kb0 + bpt, k_blocks);
            if (kb0 >= kb1)
                continue;
            eval_interval(kb0, kb1, tmp);
            if (kt == 0)
            {
                std::memcpy(acc, tmp, 64u * sizeof(float));
            }
            else
            {
                for (int c = 0; c < cols; ++c)
                    acc[c] += tmp[c];
            }
        }
        std::memcpy(dst, acc, static_cast<size_t>(cols) * sizeof(float));
#endif
    }

    struct ChunkRangeProjDesc
    {
        const CPUNativeQuantisedPackedWeights *packed = nullptr;
        float *output_base = nullptr;
        int chunk_begin = 0;
        int chunk_end = 0;
        int total_n = 0;
        int policy_n = 0;
    };

    /**
     * @brief Execute 1..N NativeQuantised column-chunk ranges sharing one Q8_1 row in ONE
     *        K-tiled OpenMP workshare (eliminates wave tails on 28-core sockets and extra barriers).
     */
    inline void runNativeQuantisedChunkBundleKTiledInTeam(
        const Q8_1Block *input_q8,
        const ChunkRangeProjDesc *descs,
        int num_descs,
        std::span<float> partials,
        ISALevel isa) noexcept
    {
        if (num_descs <= 0)
            return;
        int total_local_chunks = 0;
        int min_k_blocks = std::numeric_limits<int>::max();
        int max_k_blocks = 0;
        for (int i = 0; i < num_descs; ++i)
        {
            const int lc = std::max(0, descs[i].chunk_end - descs[i].chunk_begin);
            total_local_chunks += lc;
            if (descs[i].packed)
            {
                min_k_blocks = std::min(min_k_blocks, descs[i].packed->blocks_per_row);
                max_k_blocks = std::max(max_k_blocks, descs[i].packed->blocks_per_row);
            }
        }
        if (total_local_chunks <= 0)
            return;

        constexpr int kMaxLocalQ8Blocks = 384;
        static const size_t l1d_bytes = []() noexcept -> size_t {
            const auto &obs = cpu_cache_observation();
            const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                    : static_cast<size_t>(cpu_l1_cache_size());
            return std::max<size_t>(16u * 1024u, l1 > 0 ? l1 : size_t{32u * 1024u});
        }();
        const int l1_block_cap = std::min(
            kMaxLocalQ8Blocks,
            static_cast<int>((l1d_bytes / 2u) / sizeof(Q8_1Block)));
        alignas(64) Q8_1Block local_q8[kMaxLocalQ8Blocks];
        const Q8_1Block *active_q8 = input_q8;
        const int nt = std::max(1, omp_get_num_threads());
        const int tid = omp_get_thread_num();
        if (nt > 1 && max_k_blocks > 0 && max_k_blocks <= l1_block_cap)
        {
            const int start = (tid * max_k_blocks) / nt;
            for (int step = 0; step < max_k_blocks; ++step)
            {
                int idx = start + step;
                if (idx >= max_k_blocks)
                    idx -= max_k_blocks;
                local_q8[idx] = input_q8[idx];
            }
            active_q8 = local_q8;
        }

        // Choose K-split factor to fill all `nt` cores with minimal wave tail while avoiding over-splitting.
        int k_sub = 1;
        if (nt > 1 && min_k_blocks >= 32)
        {
            if (total_local_chunks < nt)
            {
                while (k_sub < 4 && total_local_chunks * k_sub < nt && (min_k_blocks / (k_sub * 2)) >= 16)
                    k_sub *= 2;
            }
            else if (total_local_chunks < nt * 3 && (total_local_chunks % nt) != 0 && (min_k_blocks / 2) >= 24)
            {
                k_sub = 2;
            }
        }
        const size_t need_partials = static_cast<size_t>(total_local_chunks * k_sub) * 64u;
        if (k_sub > 1 && partials.size() < need_partials)
            k_sub = 1;

        auto map_chunk = [&](int g_lc, int &proj_idx, int &local_lc) noexcept {
            int rem = g_lc;
            for (int p = 0; p < num_descs; ++p)
            {
                const int cnt = std::max(0, descs[p].chunk_end - descs[p].chunk_begin);
                if (rem < cnt)
                {
                    proj_idx = p;
                    local_lc = rem;
                    return;
                }
                rem -= cnt;
            }
            proj_idx = num_descs - 1;
            local_lc = 0;
        };

#if defined(__AVX2__)
        if (k_sub > 1 && isa >= ISALevel::AVX2)
        {
            const int total_tasks = total_local_chunks * k_sub;
            float *pbase = partials.data();
#pragma omp for schedule(static) nowait
            for (int task = 0; task < total_tasks; ++task)
            {
                const int g_lc = task / k_sub;
                const int kt = task % k_sub;
                int p = 0, lc = 0;
                map_chunk(g_lc, p, lc);
                const auto &d = descs[p];
                const auto &packed = *d.packed;
                const int chunk = d.chunk_begin + lc;
                const int k_blocks = packed.blocks_per_row;
                const int bpt = (k_blocks + k_sub - 1) / k_sub;
                const int kb0 = kt * bpt;
                const int kb1 = std::min(kb0 + bpt, k_blocks);
                float *dst64 = pbase + static_cast<size_t>(task) * 64u;
                if (kb0 >= kb1)
                {
                    std::memset(dst64, 0, 64u * sizeof(float));
                    continue;
                }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (isa >= ISALevel::AVX512)
                {
                    if (packed.usesNibbleLUT())
                    {
                        const __m512i lut = cpu::native_quantised::build_decode_lut(packed.codebook_id);
                        cpu::native_quantised::gemv_native_quantised_avx512_chunk_native(
                            packed, active_q8, dst64, chunk, kb0, kb1, lut);
                    }
                    else
                    {
                        cpu::native_quantised::gemv_native_quantised_avx512_chunk_non_nibble(
                            packed, active_q8, dst64, chunk, kb0, kb1);
                    }
                    continue;
                }
#endif
                if (packed.usesNibbleLUT())
                {
                    const __m256i lut = cpu::native_quantised::build_decode_lut_avx2_for_codebook(packed.codebook_id);
                    cpu::native_quantised::gemv_avx2_chunk_native(
                        packed, active_q8, dst64, chunk, kb0, kb1, lut);
                }
                else
                {
                    cpu::native_quantised::gemv_avx2_chunk_non_nibble(
                        packed, active_q8, dst64, chunk, kb0, kb1);
                }
            }
            cpu::retainedTeamBarrier();
            const bool use_avx512 = (isa >= ISALevel::AVX512);
#pragma omp for schedule(static) nowait
            for (int g_lc = 0; g_lc < total_local_chunks; ++g_lc)
            {
                int p = 0, lc = 0;
                map_chunk(g_lc, p, lc);
                const auto &d = descs[p];
                const int chunk = d.chunk_begin + lc;
                const int cols = std::min(64, d.total_n - chunk * 64);
                const float *base = pbase + static_cast<size_t>(g_lc * k_sub) * 64u;
                float *dst = d.output_base + static_cast<size_t>(lc) * 64u;
                if (cols == 64)
                {
                    cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                        base, dst, 64, k_sub, use_avx512, d.packed->numerical_policy);
                }
                else
                {
                    alignas(64) float tmp64[64];
                    cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                        base, tmp64, 64, k_sub, use_avx512, d.packed->numerical_policy);
                    std::memcpy(dst, tmp64, static_cast<size_t>(cols) * sizeof(float));
                }
            }
            cpu::retainedTeamBarrier();
            return;
        }
#endif

        // Single-K-tile path (also covers Scalar / NEON / small K): one workshare across all descriptors.
        const auto &cache = CPUExecutionGeometry::local().cache;
#pragma omp for schedule(static) nowait
        for (int g_lc = 0; g_lc < total_local_chunks; ++g_lc)
        {
            int p = 0, lc = 0;
            map_chunk(g_lc, p, lc);
            const auto &d = descs[p];
            const auto &packed = *d.packed;
            const int chunk = d.chunk_begin + lc;
            const int cols = std::min(64, d.total_n - chunk * 64);
            const int eff_policy_n = (d.policy_n > 0) ? d.policy_n : d.total_n;
            const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                packed.preparedFootprint(), packed.codebook_id,
                packed.numerical_policy, eff_policy_n, packed.K, nt, cache);
            const int kt = cpu::native_quantised::nativeQuantisedUsesKPartitions(cfg.k_tiles) ? cfg.k_tiles : 1;
            evalNativeQuantisedChunkExact(
                packed, active_q8, d.output_base + static_cast<size_t>(lc) * 64u, chunk, cols, kt, isa);
        }
        cpu::retainedTeamBarrier();
    }

    /**
     * @brief Execute a column-chunk slice `[chunk_begin, chunk_end)` of a single NativeQuantised
     *        projection inside the active OpenMP team (used for TP-sharded `wq` and `wo`).
     */
    inline void runNativeQuantisedChunkRangeInTeam(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *input_q8,
        float *output_base,
        int chunk_begin,
        int chunk_end,
        int total_n,
        int policy_n,
        std::span<float> partials,
        ISALevel isa) noexcept
    {
        if (chunk_begin >= chunk_end)
            return;
        const ChunkRangeProjDesc desc{
            .packed = &packed,
            .output_base = output_base,
            .chunk_begin = chunk_begin,
            .chunk_end = chunk_end,
            .total_n = total_n,
            .policy_n = policy_n};
        runNativeQuantisedChunkBundleKTiledInTeam(input_q8, &desc, 1, partials, isa);
    }

    /** @brief Execute 1..N NativeQuantised M=1 projections sharing one pre-quantized Q8_1 row in-team. */
    inline void runNativeQuantisedBundleInTeam(
        const Q8_1Block *input_q8,
        const FusedGemvDesc *descs,
        int num_descs,
        std::span<float> partials,
        ISALevel isa)
    {
        if (num_descs <= 0)
            return;
        constexpr int kMaxLocalQ8Blocks = 384;
        static const size_t l1d_bytes = []() noexcept -> size_t {
            const auto &obs = cpu_cache_observation();
            const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                    : static_cast<size_t>(cpu_l1_cache_size());
            return std::max<size_t>(16u * 1024u, l1 > 0 ? l1 : size_t{32u * 1024u});
        }();
        const int l1_block_cap = std::min(
            kMaxLocalQ8Blocks,
            static_cast<int>((l1d_bytes / 2u) / sizeof(Q8_1Block)));
        alignas(64) Q8_1Block local_q8[kMaxLocalQ8Blocks];
        const Q8_1Block *active_q8 = input_q8;
        const int k_blocks = descs[0].packed ? descs[0].packed->blocks_per_row : 0;
        const int nt = std::max(1, omp_get_num_threads());
        if (nt > 1 && k_blocks > 0 && k_blocks <= l1_block_cap)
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

#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            if (num_descs == 1 && descs[0].bias == nullptr &&
                (descs[0].policy_n == 0 || descs[0].policy_n == descs[0].N))
            {
                cpu::native_quantised::gemv_native_quantised_preq(
                    *descs[0].packed, active_q8, descs[0].output, partials);
                return;
            }
            cpu::native_quantised::gemv_native_quantised_fused_preq(
                active_q8, descs, partials, num_descs);
            return;
        }
#elif defined(__aarch64__) && defined(__ARM_NEON)
        if (isa >= ISALevel::NEON)
        {
            if (num_descs == 1 && descs[0].bias == nullptr &&
                (descs[0].policy_n == 0 || descs[0].policy_n == descs[0].N))
            {
                cpu::native_quantised::gemv_native_quantised_preq(
                    *descs[0].packed, active_q8, descs[0].output, partials);
                return;
            }
            cpu::native_quantised::gemv_native_quantised_fused_preq(
                active_q8, descs, partials, num_descs);
            return;
        }
#endif
        const auto &cache = CPUExecutionGeometry::local().cache;
        for (int p = 0; p < num_descs; ++p)
        {
            const auto &d = descs[p];
            const auto &packed = *d.packed;
            const int p_kb = packed.blocks_per_row;
            const int n_chunks = (d.N + 63) / 64;
            const int policy_n = d.policy_n > 0 ? d.policy_n : d.N;
            const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                packed.preparedFootprint(), packed.codebook_id,
                packed.numerical_policy, policy_n, packed.K, nt, cache);
            const int k_tiles = std::max(1, cfg.k_tiles);
            const int bpt = (p_kb + k_tiles - 1) / k_tiles;
#pragma omp for schedule(static) nowait
            for (int chunk = 0; chunk < n_chunks; ++chunk)
            {
                const int col_start = chunk * 64;
                const int cols = std::min(64, d.N - col_start);
                cpu::native_quantised::gemvScalarOrderedPartitions(
                    packed, active_q8, d.output + col_start, chunk, p_kb, k_tiles, bpt, cols);
            }
        }
        cpu::retainedTeamBarrier();
    }

    inline bool runFloatGemvInTeam(
        const TensorBase *input_tensor,
        const float *input_ptr,
        const MTP0ProjectionHandle &proj,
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
                proj.fp_weight_type == TensorType::FP16 && (rounded_a != nullptr || K <= kMTP0MaxPrivateActFloats))
            {
                alignas(64) float local_a[kMTP0MaxPrivateActFloats];
                const float *act_ptr = rounded_a;
                if (K <= kMTP0MaxPrivateActFloats)
                {
                    staggeredRoundRowToFP16RNEPrivate(input_ptr, local_a, K, isa);
                    act_ptr = local_a;
                }
                else
                {
                    roundRowToFP16RNEInTeam(input_ptr, rounded_a, K, isa);
                }
#pragma omp for schedule(static) nowait
                for (int col = 0; col < N; ++col)
                {
                    output_ptr[col] = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                        act_ptr, proj.fp_weight_data,
                        static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K, isa);
                }
                cpu::retainedTeamBarrier();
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
#pragma omp for schedule(static) nowait
                            for (int task = 0; task < total_tasks; ++task)
                            {
                                const int col = task / gemm::kSkinnyFP32FixedKTiles;
                                const int tile = task % gemm::kSkinnyFP32FixedKTiles;
                                tile_partials[static_cast<size_t>(task) * kStride] = gemm::dotFP32Fixed16LaneRange(
                                    input_ptr, w + static_cast<std::size_t>(col) * static_cast<std::size_t>(K),
                                    tile * tile_k, (tile + 1) * tile_k, isa);
                            }
                            cpu::retainedTeamBarrier();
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
                            cpu::retainedTeamBarrier();
                            return true;
                        }
#pragma omp for schedule(static) nowait
                        for (int col = 0; col < N; ++col)
                        {
                            output_ptr[col] = gemm::dotFP32FixedTreeComplete(
                                input_ptr, w + static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K, isa);
                        }
                        cpu::retainedTeamBarrier();
                        return true;
                    }
#pragma omp for schedule(static) nowait
                    for (int col = 0; col < N; ++col)
                    {
                        output_ptr[col] = dotFP32SerialFMA(
                            input_ptr, w + static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K);
                    }
                    cpu::retainedTeamBarrier();
                    return true;
                }
                if (proj.fp_weight_type == TensorType::BF16)
                {
                    alignas(64) float local_a[kMTP0MaxPrivateActFloats];
                    const float *act_ptr = input_ptr;
                    if (K <= kMTP0MaxPrivateActFloats)
                    {
                        staggeredCopyFloatsPrivate(input_ptr, local_a, K);
                        act_ptr = local_a;
                    }
#pragma omp for schedule(static) nowait
                    for (int col = 0; col < N; ++col)
                    {
                        output_ptr[col] = gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                            act_ptr, proj.fp_weight_data,
                            static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K, isa);
                    }
                    cpu::retainedTeamBarrier();
                    return true;
                }
                if (proj.fp_weight_type == TensorType::FP16)
                {
                    alignas(64) float local_a[kMTP0MaxPrivateActFloats];
                    const float *act_ptr = input_ptr;
                    if (K <= kMTP0MaxPrivateActFloats)
                    {
                        staggeredCopyFloatsPrivate(input_ptr, local_a, K);
                        act_ptr = local_a;
                    }
#pragma omp for schedule(static) nowait
                    for (int col = 0; col < N; ++col)
                    {
                        output_ptr[col] = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                            act_ptr, proj.fp_weight_data,
                            static_cast<std::size_t>(col) * static_cast<std::size_t>(K), K, isa);
                    }
                    cpu::retainedTeamBarrier();
                    return true;
                }
            }
        }
        OMP_SINGLE_SERIALIZED([&]() {
            const bool ok_call = proj.engine->multiply_tensor(
                input_tensor, output_tensor, 1, N, K, proj.transpose_b,
                1.0f, 0.0f, nullptr, nullptr, -1, workspace);
            if (status_slot)
                *status_slot = ok_call ? 1.0f : -1.0f;
        });
        return !status_slot || *status_slot >= 0.0f;
    }

    inline void applySharedGateAddSlice(
        const float *shared_row,
        const float *residual_row,
        float *combined_row,
        float gate_scalar,
        int len,
        ISALevel isa) noexcept
    {
        int j = 0;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512 vg = _mm512_set1_ps(gate_scalar);
            for (; j + 16 <= len; j += 16)
            {
                const __m512 vs = _mm512_loadu_ps(shared_row + j);
                const __m512 vr = _mm512_loadu_ps(residual_row + j);
                _mm512_storeu_ps(combined_row + j, _mm512_add_ps(vr, _mm512_mul_ps(vs, vg)));
            }
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256 vg = _mm256_set1_ps(gate_scalar);
            for (; j + 8 <= len; j += 8)
            {
                const __m256 vs = _mm256_loadu_ps(shared_row + j);
                const __m256 vr = _mm256_loadu_ps(residual_row + j);
                _mm256_storeu_ps(combined_row + j, _mm256_add_ps(vr, _mm256_mul_ps(vs, vg)));
            }
        }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (isa >= ISALevel::NEON)
        {
            const float32x4_t vg = vdupq_n_f32(gate_scalar);
            for (; j + 4 <= len; j += 4)
            {
                const float32x4_t vs = vld1q_f32(shared_row + j);
                const float32x4_t vr = vld1q_f32(residual_row + j);
                vst1q_f32(combined_row + j, vaddq_f32(vr, vmulq_f32(vs, vg)));
            }
        }
#endif
        (void)isa;
        for (; j < len; ++j)
            combined_row[j] = residual_row[j] + (shared_row[j] * gate_scalar);
    }

    template <typename BlockType>
    inline void quantizeFP32ToQ16BlocksSerial(
        const float *src, void *raw_dst, size_t total_elements, size_t n_blocks) noexcept
    {
        auto *dst = static_cast<BlockType *>(raw_dst);
        constexpr size_t BS = BlockType::BLOCK_SIZE;
        constexpr float kMaxInt16 = 32767.0f;
        for (size_t b = 0; b < n_blocks; ++b)
        {
            const size_t base = b * BS;
            const size_t count = std::min(BS, total_elements - base);
            float amax = 0.0f;
            for (size_t i = 0; i < count; ++i)
                amax = std::max(amax, std::fabs(src[base + i]));
            BlockType &block = dst[b];
            const float d = (amax > 1e-10f) ? (amax / kMaxInt16) : 0.0f;
            block.d = d;
            int64_t sum_i64 = 0;
            if (d > 1e-10f)
            {
                const float inv = 1.0f / d;
                for (size_t i = 0; i < count; ++i)
                {
                    const float clamped = std::max(-kMaxInt16, std::min(kMaxInt16, src[base + i] * inv));
                    const int16_t q = static_cast<int16_t>(std::round(clamped));
                    block.qs[i] = q;
                    sum_i64 += static_cast<int64_t>(q);
                }
            }
            else
            {
                for (size_t i = 0; i < count; ++i)
                    block.qs[i] = 0;
            }
            for (size_t i = count; i < BS; ++i)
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

    /** @brief Merge StageBufferContract, StageBufferRequirements, and WorkspaceRequirements from contracted nodes. */
    struct MTP0ContractedMetadata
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
                if (CPUExecutionGeometry::local().isValid())
                {
                    if (const auto *ws = dynamic_cast<const IWorkspaceConsumer *>(node->stage.get()))
                        workspace_reqs.merge(ws->getWorkspaceRequirements(1, 0, 0));
                }
            }
        }
    };

    // =========================================================================
    // HC Prefix Discovery & Executor (handles MTP0 verifier_row_range on m==1)
    // =========================================================================

    struct MTP0HCRegionNodes
    {
        std::string previous_write;
        std::string branch_norm;
        std::string down;
        std::string read_activation;
        std::string up;
        std::string read;
        std::string injection;

        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> write_op;
        std::optional<Qwen4ExpPrimitiveStage::BranchRMSNorm> norm_op;
        GEMMStage::Params down_params;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> activation_op;
        GEMMStage::Params up_params;
        std::optional<Qwen4ExpPrimitiveStage::ResidualRead> read_op;
        std::optional<GEMMStage::Params> inject_params;

        void appendNames(std::vector<std::string> &out) const
        {
            if (!previous_write.empty())
                out.push_back(previous_write);
            out.push_back(branch_norm);
            out.push_back(down);
            if (!read_activation.empty())
                out.push_back(read_activation);
            out.push_back(up);
            out.push_back(read);
            if (!injection.empty())
                out.push_back(injection);
        }
    };

    bool validMTP0SingleRowGEMM(const GEMMStage::Params &p) noexcept
    {
        if (p.m != 1 || p.needs_allreduce || !p.output_range.empty() ||
            p.request_rows || p.projection_row_work || p.hc_short_k_read || p.gated_norm ||
            p.do_swiglu || p.bias || p.bias_tensor ||
            p.alpha != 1.0f || p.beta != 0.0f ||
            !p.prepared_store || !p.prepared_ref || !p.prepared_store->contains(*p.prepared_ref))
        {
            return false;
        }
        if (p.verifier_row_range &&
            (p.verifier_row_range->physicalRows() != 1 || p.verifier_row_range->countOwner() != nullptr))
        {
            return false;
        }
        return true;
    }

    bool discoverMTP0HCRegion(const ComputeGraph &graph,
                              const std::string &read_name,
                              const std::string &previous_write_candidate,
                              MTP0HCRegionNodes &out)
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
            norm_op.input_role != Primitive::BranchNormInputRole::Ordinary)
            return false;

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
        if (!down_stage || !validMTP0SingleRowGEMM(down_stage->getParams()) || !validMTP0SingleRowGEMM(up_stage->getParams()))
            return false;

        for (const auto &name : graph.getExecutionOrder())
        {
            const auto *node = graph.getNode(name);
            const auto *p = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
            if (!p || p == down_stage || p == up_stage)
                continue;
            const auto &a = p->getParams();
            if (a.A == norm_op.output.tensor && a.n == 4 && a.k == 4 * norm_op.hidden &&
                validMTP0SingleRowGEMM(a) &&
                node->dependencies == std::vector<std::string>{out.branch_norm} &&
                name != graph.terminalNode())
            {
                if (!out.injection.empty())
                    return false;
                out.injection = name;
                out.inject_params = a;
            }
        }

        if (!previous_write_candidate.empty())
        {
            const auto *bnode = graph.getNode(previous_write_candidate);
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
                norm_node->dependencies == std::vector<std::string>{previous_write_candidate} &&
                graph.directConsumersOf(previous_write_candidate) == std::vector<std::string>{out.branch_norm})
            {
                out.previous_write = previous_write_candidate;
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

    /** @brief Reusable TP-sharded HyperConnection prefix executor inside an active OpenMP team. */
    class MTP0HCLocalPrefix final
    {
    public:
        MTP0HCLocalPrefix(DeviceId device, const MTP0HCRegionNodes &region, ITPContext *tp_ctx)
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
            requireMTP0(qwen4exp_kernels_ != nullptr, "MTP0 HC prefix requires CPU Qwen4Exp kernel bundle");
            down_.bindFromGEMMParams(down_params_);
            up_.bindFromGEMMParams(up_params_);
            if (inject_params_)
                inject_.bindFromGEMMParams(*inject_params_);
            norm_q8_.resize(static_cast<size_t>((4 * norm_op_.hidden + 31) / 32));
            norm_residual_q8_.resize(static_cast<size_t>((4 * norm_op_.hidden + 31) / 32));
            up_primary_q8_.resize(static_cast<size_t>((up_.k + 31) / 32));
            up_residual_q8_.resize(static_cast<size_t>((up_.k + 31) / 32));
            if (down_.isTwoTermQ8Native())
            {
                cpu::native_quantised::validateCPUQ8ResidualSource(
                    down_.native_engine->packedWeights(), 1, down_.n, down_.k);
                down_two_term_validated_ = true;
            }
            if (up_.isTwoTermQ8Native() && (up_params_.hc_residual_down || act_op_.has_value()))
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
                    local_mixed_.resize(static_cast<size_t>(read_op_.hidden / tp_degree_));
            }
        }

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
                : p.act_output;
            p.read_normalized = bindingConstFloatPtr(read_op_.normalized);
            p.read_gate_logits = bindingConstFloatPtr(read_op_.gateLogits);
            p.read_output = bindingFloatPtr(read_op_.output);
            return p;
        }

        struct PostReadQuant
        {
            Q8_1Block *single_q8_dst = nullptr;
            CPUProjectionNumericalPolicy single_q8_policy = CPUProjectionNumericalPolicy::BackendNative;
            Q8_1Block *router_q8_dst = nullptr;
            bool fused_completed = false;
        };

        bool executeInTeam(const ResolvedPointers &ptrs,
                           std::span<float> partials,
                           float *rounded_a,
                           DeviceWorkspaceManager *workspace,
                           ISALevel isa,
                           PostReadQuant *post_quant = nullptr)
        {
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
            const bool fuse_norm_two_term_q8 =
                !fuse_norm_q8 && down_.isTwoTermQ8Native() && down_two_term_validated_ &&
                (norm_op_.hidden % 64) == 0 &&
                (!inject_params_ || !inject_.isSingleQ8Native());

            if (omp_get_thread_num() == 0)
            {
                fused_hc_failed_.store(false, std::memory_order_relaxed);
                hc_q8_epoch_.store(hc_q8_epoch_.load(std::memory_order_relaxed) + 4u, std::memory_order_relaxed);
            }

            // 1. Optional fused ResidualWrite + BranchRMSNorm [+ norm_q8_ (or 2-term norm Q8) in L1d].
            if (fuse_norm_q8 || fuse_norm_two_term_q8)
            {
                const int hidden = norm_op_.hidden;
                const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
                const auto down_policy = down_.native_engine->packedWeights().numerical_policy;
                const int pairs_per_branch = hidden / 64;
                const int blocks_per_branch = hidden / 32;
                bool use_avx512_q = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                use_avx512_q = (isa >= ISALevel::AVX512);
#endif
#pragma omp for schedule(static) nowait
                for (int branch = 0; branch < 4; ++branch)
                {
                    const size_t base = static_cast<size_t>(branch) * static_cast<size_t>(hidden);
                    float *norm_dst = ptrs.norm_output + base;
                    if (write_op_)
                    {
                        const float gate =
                            2.0f * (1.0f / (1.0f + std::exp(-(ptrs.write_gate_logits[branch] * 0.25f))));
                        qwen4exp::cpu_detail::residualWriteAndNormalizeBranch(
                            hidden, norm_op_.epsilon, gate,
                            ptrs.write_residual + base, ptrs.write_block,
                            ptrs.gain + base, ptrs.write_output + base, norm_dst, vectorWidth);
                    }
                    else
                    {
                        qwen4exp::cpu_detail::normalizeBranch(
                            hidden, norm_op_.epsilon,
                            ptrs.norm_input + base, ptrs.gain + base, norm_dst, vectorWidth);
                    }
                    const int kb_base = branch * blocks_per_branch;
                    if (fuse_norm_q8)
                    {
                        for (int p = 0; p < pairs_per_branch; ++p)
                        {
                            const int kb = kb_base + p * 2;
                            cpu::native_quantised::quantizeTwoActivationBlocks(
                                norm_dst + p * 64, norm_q8_[kb], norm_q8_[kb + 1], down_policy);
                        }
                    }
                    else
                    {
                        for (int b = 0; b < blocks_per_branch; ++b)
                        {
                            const int kb = kb_base + b;
                            if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                    norm_dst + b * 32, norm_q8_[kb], norm_residual_q8_[kb],
                                    down_policy, use_avx512_q))
                            {
                                fused_hc_failed_.store(true, std::memory_order_relaxed);
                            }
                        }
                    }
                }
                cpu::retainedTeamBarrier();
                if (fuse_norm_two_term_q8 && fused_hc_failed_.load(std::memory_order_relaxed))
                    return false;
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

            // 2+3. Fused TP-sharded HC middle pipeline (hc_down + hc_inject + ResidualDown + hc_up).
            bool fused_middle_done = false;
            bool used_tp_sharded_up = false;
#if defined(__AVX2__)
            constexpr int kMaxFusedLowRank = 512;
            if ((fuse_norm_q8 || fuse_norm_two_term_q8) && isa >= ISALevel::AVX2 &&
                up_.isTwoTermQ8Native() && (up_params_.hc_residual_down || act_op_.has_value()) &&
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

                if (inject_ok && cpu::native_quantised::nativeQuantisedUsesKPartitions(down_cfg.k_tiles))
                {
                    const int down_n_chunks = down_.n / 64;
                    const int local_down_chunks = tp_sharded_down_ ? (down_n_chunks / tp_degree_) : down_n_chunks;
                    const int down_chunk_start = tp_sharded_down_ ? (tp_rank_ * local_down_chunks) : 0;
                    const int down_k_tiles = down_cfg.k_tiles;
                    const int down_k_blocks = down_packed.blocks_per_row;
                    const int down_bpt = (down_k_blocks + down_k_tiles - 1) / down_k_tiles;
                    int down_k_sub = 1;
                    if (tp_sharded_down_ && local_down_chunks * down_k_tiles < nt)
                    {
                        while (down_k_sub < 4 && local_down_chunks * down_k_tiles * down_k_sub < nt &&
                               (down_bpt / (down_k_sub * 2)) >= 4)
                            down_k_sub *= 2;
                    }
                    const int eff_down_k_tiles = down_k_tiles * down_k_sub;
                    const int total_down_tasks = local_down_chunks * eff_down_k_tiles;
                    const size_t down_partials_floats = static_cast<size_t>(total_down_tasks) * 64u;
                    const size_t inj_partials_off = alignUp64(down_partials_floats * sizeof(float)) / sizeof(float);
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
                        const Q8_1Block *a_res_q8 = norm_residual_q8_.data();

                        auto run_down_task = [&](int task) noexcept {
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
                                return;
                            }
                            if (fuse_norm_two_term_q8)
                            {
                                const bool fused_pair_ok =
                                    !down_nibble &&
                                    !down_packed.usesCompactMultiScale() &&
                                    !down_packed.usesQ6KNativeDualScale() &&
                                    (down_packed.usesSignedInt8SingleScale() ||
                                     down_packed.encoding ==
                                         cpu::native_quantised::CPUNativeQuantisedEncoding::Q5NativeSingleScale);
                                if (fused_pair_ok)
                                {
                                    if (use_avx512)
                                    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                        cpu::native_quantised::gemm_2row_non_nibble_chunk<true>(
                                            down_packed, a_q8, a_res_q8, dest, nullptr,
                                            chunk_idx, kb_start, kb_end, false, 64, -1);
#endif
                                    }
                                    else
                                    {
                                        cpu::native_quantised::gemm_2row_non_nibble_chunk_avx2<true>(
                                            down_packed, a_q8, a_res_q8, dest, nullptr,
                                            chunk_idx, kb_start, kb_end, false);
                                    }
                                    return;
                                }
                                alignas(64) float res_dest[64];
                                if (use_avx512)
                                {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                    if (down_nibble)
                                        cpu::native_quantised::gemm_2row_native_chunk<false>(
                                            down_packed, a_q8, a_res_q8, dest, res_dest,
                                            chunk_idx, kb_start, kb_end, decode_lut_512, false);
                                    else
                                        cpu::native_quantised::gemm_2row_non_nibble_chunk<false>(
                                            down_packed, a_q8, a_res_q8, dest, res_dest,
                                            chunk_idx, kb_start, kb_end, false, 64, -1);
#endif
                                }
                                else if (down_nibble)
                                {
                                    cpu::native_quantised::gemm_2row_native_chunk_avx2(
                                        down_packed, a_q8, a_res_q8, dest, res_dest,
                                        chunk_idx, kb_start, kb_end, decode_lut_256, false);
                                }
                                else
                                {
                                    cpu::native_quantised::gemm_2row_non_nibble_chunk_avx2<false>(
                                        down_packed, a_q8, a_res_q8, dest, res_dest,
                                        chunk_idx, kb_start, kb_end, false);
                                }
                                for (int c = 0; c < 64; ++c)
                                    dest[c] += res_dest[c];
                                return;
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
                        };

                        if (inj_tasks > 0)
                        {
                            const float *w_inj = static_cast<const float *>(inject_.fp_weight_data);
                            const int inj_k = inject_.k;
                            const int tile_k = inj_k / gemm::kSkinnyFP32FixedKTiles;
                            float *inj_partials = partials.data() + inj_partials_off;
#pragma omp for schedule(static, 1) nowait
                            for (int task = 0; task < total_down_tasks; ++task)
                                run_down_task(task);
#pragma omp for schedule(dynamic, 2) nowait
                            for (int task = 0; task < inj_tasks; ++task)
                            {
                                const int col = task / gemm::kSkinnyFP32FixedKTiles;
                                const int tile = task % gemm::kSkinnyFP32FixedKTiles;
                                inj_partials[static_cast<size_t>(task) * kInjStride] =
                                    gemm::dotFP32Fixed16LaneRange(
                                        norm_ptr,
                                        w_inj + static_cast<std::size_t>(col) * static_cast<std::size_t>(inj_k),
                                        tile * tile_k, (tile + 1) * tile_k, isa);
                            }
                            cpu::retainedTeamBarrier();
                        }
                        else
                        {
#pragma omp for schedule(static, 1) nowait
                            for (int task = 0; task < total_down_tasks; ++task)
                                run_down_task(task);
                            cpu::retainedTeamBarrier();
                        }

                        const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
                        const int up_bpr = up_packed.blocks_per_row;
                        auto run_q8_inject_serial = [&]() {
                            if (!inject_params_ || !inject_out)
                                return;
                            const auto &inj_packed = inject_.native_engine->packedWeights();
                            evalNativeQuantisedChunkExact(
                                inj_packed, norm_q8_.data(), inject_out, 0, inject_.n, 1, isa);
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
                            if (omp_get_thread_num() == 0)
                            {
                                for (int lc = 0; lc < local_down_chunks; ++lc)
                                {
                                    const int chunk_idx = down_chunk_start + lc;
                                    const int col_base = chunk_idx * 64;
                                    const float *base = down_partials +
                                                        static_cast<size_t>(lc * eff_down_k_tiles) * 64u;
                                    cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                                        base, down_out + col_base, 64, eff_down_k_tiles,
                                        use_avx512, down_packed.numerical_policy);
                                    qwen4exp::cpu_detail::residualDownChannels(
                                        down_out, ptrs.activated_out, col_base, col_base + 64, vectorWidth);
                                    std::memcpy(
                                        local_hc_act_.data() + static_cast<size_t>(lc) * 64u,
                                        ptrs.activated_out + col_base,
                                        64u * sizeof(float));
                                }
                                if (inj_tasks > 0)
                                    fold_inj_fp32();
                                else if (inject_is_q8 && omp_get_num_threads() <= 1)
                                    run_q8_inject_serial();
                            }
                            else if (inject_is_q8 && omp_get_thread_num() == 1)
                            {
                                run_q8_inject_serial();
                            }
                            cpu::retainedTeamBarrier();
                            if (!tp_ctx_->allgatherFloats(
                                    local_hc_act_.data(),
                                    ptrs.activated_out,
                                    static_cast<size_t>(local_down_chunks * 64)))
                            {
                                return false;
                            }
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
                            const int bridge_tasks = local_down_chunks + (inject_is_q8 ? 1 : 0);
#pragma omp for schedule(static) nowait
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
                                for (int sub = 0; sub < 2; ++sub)
                                {
                                    const int blk = chunk_idx * 2 + sub;
                                    if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                            ptrs.activated_out + blk * 32,
                                            up_primary_q8_[static_cast<size_t>(blk)],
                                            up_residual_q8_[static_cast<size_t>(blk)],
                                            up_packed.numerical_policy, use_avx512))
                                    {
                                        fused_hc_failed_.store(true, std::memory_order_relaxed);
                                    }
                                }
                                if (lc == 0 && inj_tasks > 0)
                                    fold_inj_fp32();
                            }
                            cpu::retainedTeamBarrier();
                            if (fused_hc_failed_.load(std::memory_order_relaxed))
                                return false;
                        }

                        if (tp_sharded_up_)
                        {
                            const int branch_chunks = read_op_.hidden / 64;
                            const int local_chunks_per_branch = branch_chunks / tp_degree_;
                            cpu::native_quantised::cpuQ8ResidualProjectionBranchSliceWorkshare(
                                up_packed, up_out, 1,
                                std::span<const Q8_1Block>(up_p_ptr, static_cast<size_t>(up_bpr)),
                                std::span<const Q8_1Block>(up_r_ptr, static_cast<size_t>(up_bpr)),
                                use_avx512,
                                4, branch_chunks,
                                tp_rank_ * local_chunks_per_branch,
                                local_chunks_per_branch,
                                up_q8_private);
                            used_tp_sharded_up = true;
                        }
                        else
                        {
                            cpu::native_quantised::cpuQ8ResidualProjectionWorkshare(
                                up_packed, up_out, 1,
                                std::span<const Q8_1Block>(up_p_ptr, static_cast<size_t>(up_bpr)),
                                std::span<const Q8_1Block>(up_r_ptr, static_cast<size_t>(up_bpr)),
                                use_avx512);
                        }
                        fused_middle_done = true;
                    }
                }
            }
#endif

            if (!fused_middle_done)
            {
                const std::uint64_t hc_epoch = hc_q8_epoch_.load(std::memory_order_relaxed);
                bool norm_q8_ready = fuse_norm_q8;
                auto norm_q8_policy = down_.isSingleQ8Native()
                    ? down_.native_engine->packedWeights().numerical_policy
                    : CPUProjectionNumericalPolicy::BackendNative;
                if (share_norm_q8)
                {
                    if (!norm_q8_ready)
                        quantizeRowToQ8InTeam(norm_ptr, norm_q8_.data(), down_.k, norm_q8_policy);
                    std::array<FusedGemvDesc, 2> descs{{
                        {.packed = &down_.native_engine->packedWeights(), .output = down_out, .bias = nullptr, .N = down_.n, .policy_n = down_.policy_n},
                        {.packed = &inject_.native_engine->packedWeights(), .output = inject_out, .bias = nullptr, .N = inject_.n, .policy_n = inject_.policy_n},
                    }};
                    runNativeQuantisedBundleInTeam(norm_q8_.data(), descs.data(), 2, partials, isa);
                }
                else
                {
                    if (down_.isSingleQ8Native())
                    {
                        if (!norm_q8_ready)
                        {
                            quantizeRowToQ8InTeam(norm_ptr, norm_q8_.data(), down_.k, norm_q8_policy);
                            norm_q8_ready = true;
                        }
                        FusedGemvDesc desc{.packed = &down_.native_engine->packedWeights(), .output = down_out, .bias = nullptr, .N = down_.n, .policy_n = down_.policy_n};
                        runNativeQuantisedBundleInTeam(norm_q8_.data(), &desc, 1, partials, isa);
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
                    else if (!runFloatGemvInTeam(norm_op_.output.tensor, norm_ptr, down_,
                                                 ptrs.down_c_tensor, down_out, rounded_a, &float_status_, workspace, isa))
                    {
                        return false;
                    }
                    if (inject_params_)
                    {
                        if (inject_.isSingleQ8Native())
                        {
                            const auto inj_policy = inject_.native_engine->packedWeights().numerical_policy;
                            if (!norm_q8_ready || norm_q8_policy != inj_policy || inject_.k != down_.k)
                                quantizeRowToQ8InTeam(norm_ptr, norm_q8_.data(), inject_.k, inj_policy);
                            FusedGemvDesc desc{.packed = &inject_.native_engine->packedWeights(), .output = inject_out, .bias = nullptr, .N = inject_.n, .policy_n = inject_.policy_n};
                            runNativeQuantisedBundleInTeam(norm_q8_.data(), &desc, 1, partials, isa);
                        }
                        else if (!runFloatGemvInTeam(norm_op_.output.tensor, norm_ptr, inject_,
                                                     ptrs.inject_c_tensor, inject_out, rounded_a, &float_status_, workspace, isa, partials))
                        {
                            return false;
                        }
                    }
                }

                if (up_.isTwoTermQ8Native() && up_params_.hc_residual_down)
                {
                    cpu::native_quantised::cpuHCResidualDownQ8Projection(
                        up_.native_engine->packedWeights(), down_out, ptrs.activated_out, up_out,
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
                        FusedGemvDesc desc{.packed = &up_.native_engine->packedWeights(), .output = up_out, .bias = nullptr, .N = up_.n, .policy_n = up_.policy_n};
                        runNativeQuantisedBundleInTeam(up_primary_q8_.data(), &desc, 1, partials, isa);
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
                    else if (!runFloatGemvInTeam(up_in_tensor, up_in_ptr, up_,
                                                 ptrs.up_c_tensor, up_out, rounded_a, &float_status_, workspace, isa))
                    {
                        return false;
                    }
                }
            }

            // 4. ResidualRead [+ fused L1d post-read Q8 quantization].
            {
                const int hidden = read_op_.hidden;
                auto quantize_post_block64 = [&](int global_blk, const float *src64) noexcept {
                    if (!post_quant)
                        return;
                    if (post_quant->single_q8_dst)
                    {
                        cpu::native_quantised::quantizeTwoActivationBlocks(
                            src64,
                            post_quant->single_q8_dst[global_blk * 2],
                            post_quant->single_q8_dst[global_blk * 2 + 1],
                            post_quant->single_q8_policy);
                    }
                    if (post_quant->router_q8_dst)
                    {
#if defined(__AVX512F__)
                        if (isa >= ISALevel::AVX512)
                        {
                            cpu::gpu_aligned_expert_q8::quantizeTwoBlocks(
                                src64,
                                post_quant->router_q8_dst[global_blk * 2],
                                post_quant->router_q8_dst[global_blk * 2 + 1]);
                        }
                        else
#endif
                        {
                            cpu::gpu_aligned_expert_q8::quantizeBlock(src64, post_quant->router_q8_dst[global_blk * 2], 32);
                            cpu::gpu_aligned_expert_q8::quantizeBlock(src64 + 32, post_quant->router_q8_dst[global_blk * 2 + 1], 32);
                        }
                    }
                };
                auto compute_read_block64 = [&](int begin, float *tmp_mixed, float *direct_dst,
                                                int vectorWidth, const float *norm_in, const float *gate_in) noexcept {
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
                                _mm512_storeu_ps(direct_dst + local_c, out_v);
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
                                _mm256_storeu_ps(direct_dst + local_c, out_v);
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

                if (used_tp_sharded_up)
                {
                    const int local_hidden = hidden / tp_degree_;
                    const int local_blocks = local_hidden / 64;
                    const int global_blk_offset = tp_rank_ * local_blocks;
                    const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
                    float *local_dst = local_mixed_.data();
#pragma omp for schedule(static) nowait
                    for (int lblk = 0; lblk < local_blocks; ++lblk)
                    {
                        const int global_blk = global_blk_offset + lblk;
                        alignas(64) float tmp_mixed[64];
                        compute_read_block64(global_blk * 64, tmp_mixed, local_dst + lblk * 64,
                                             vectorWidth, ptrs.read_normalized, ptrs.read_gate_logits);
                        if (post_quant)
                            quantize_post_block64(global_blk, tmp_mixed);
                    }
                    cpu::retainedTeamBarrier();
                    if (!tp_ctx_->allgatherFloats(local_dst, ptrs.read_output, static_cast<size_t>(local_hidden)))
                        return false;
                    if (post_quant && (post_quant->single_q8_dst || post_quant->router_q8_dst))
                    {
                        const int remote_blocks = (tp_degree_ - 1) * local_blocks;
#pragma omp for schedule(static) nowait
                        for (int rblk = 0; rblk < remote_blocks; ++rblk)
                        {
                            const int r_idx = rblk / local_blocks;
                            const int src_rank = (r_idx < tp_rank_) ? r_idx : (r_idx + 1);
                            const int global_blk = src_rank * local_blocks + (rblk % local_blocks);
                            quantize_post_block64(global_blk, ptrs.read_output + global_blk * 64);
                        }
                        cpu::retainedTeamBarrier();
                        post_quant->fused_completed = true;
                    }
                }
                else if (post_quant && (hidden % 64) == 0)
                {
                    const int n_blocks64 = hidden / 64;
                    const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
#pragma omp for schedule(static) nowait
                    for (int blk = 0; blk < n_blocks64; ++blk)
                    {
                        alignas(64) float tmp_mixed[64];
                        compute_read_block64(blk * 64, tmp_mixed, ptrs.read_output + blk * 64,
                                             vectorWidth, ptrs.read_normalized, ptrs.read_gate_logits);
                        quantize_post_block64(blk, tmp_mixed);
                    }
                    cpu::retainedTeamBarrier();
                    post_quant->fused_completed =
                        (post_quant->single_q8_dst != nullptr || post_quant->router_q8_dst != nullptr);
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
        std::unique_ptr<qwen4exp::IQwen4ExpKernels> qwen4exp_kernels_;
        MTP0ProjectionHandle down_;
        MTP0ProjectionHandle up_;
        MTP0ProjectionHandle inject_;
        AlignedVector<Q8_1Block> norm_q8_;
        AlignedVector<Q8_1Block> norm_residual_q8_;
        AlignedVector<Q8_1Block> up_primary_q8_;
        AlignedVector<Q8_1Block> up_residual_q8_;
        bool down_two_term_validated_ = false;
        bool up_two_term_validated_ = false;
        std::atomic<bool> fused_hc_failed_{false};
        std::atomic<std::uint64_t> hc_q8_epoch_{0};
        std::atomic<std::uint64_t> hc_q8_failed_epoch_{0};
        float float_status_ = 1.0f;
    };

    // =========================================================================
    // Input Mix Discovery & 4-Row L2-Hot TP-Sharded Executor
    // =========================================================================

    struct MTP0InputMixDecl
    {
        std::string norm_hidden_name;
        std::string norm_embedding_name;
        std::string concat_name;
        std::string fc_name;

        std::optional<Qwen4ExpPrimitiveStage::BranchRMSNorm> norm_hidden_op;
        RMSNormStage::Params norm_emb_params;
        std::optional<Qwen4ExpBranchConcatStage::Params> concat_params;
        GEMMStage::Params fc_params;
        TensorBase *fc_input_root = nullptr;
        TensorBase *fc_output_root = nullptr;
    };

    bool discoverMTP0InputMix(const ComputeGraph &graph,
                              const std::string &mtp_prefix,
                              const std::string &embedding_ready,
                              MTP0InputMixDecl &out)
    {
        using Primitive = Qwen4ExpPrimitiveStage;
        const std::string nh_name = mtp_prefix + "norm_hidden";
        const std::string ne_name = mtp_prefix + "norm_embedding";
        const std::string cc_name = mtp_prefix + "concat";
        const std::string fc_name = mtp_prefix + "fc";

        const auto *nh_node = graph.getNode(nh_name);
        const auto *ne_node = graph.getNode(ne_name);
        const auto *cc_node = graph.getNode(cc_name);
        const auto *fc_node = graph.getNode(fc_name);
        if (!nh_node || !ne_node || !cc_node || !fc_node)
            return false;

        const auto *nh_stage = dynamic_cast<const Primitive *>(nh_node->stage.get());
        const auto *ne_stage = dynamic_cast<const RMSNormStage *>(ne_node->stage.get());
        const auto *cc_stage = dynamic_cast<const Qwen4ExpBranchConcatStage *>(cc_node->stage.get());
        const auto *fc_stage = dynamic_cast<const GEMMArenaReshapeStage *>(fc_node->stage.get());
        if (!nh_stage || !ne_stage || !cc_stage || !fc_stage)
            return false;

        const auto *nh_op = std::get_if<Primitive::BranchRMSNorm>(&nh_stage->getParams().operation);
        if (!nh_op || nh_stage->getParams().rows.capacity != 1 || nh_stage->getParams().rows.liveRows.has_value())
            return false;
        const auto &nep = ne_stage->getParams();
        const auto &ccp = cc_stage->getParams();
        const auto &fcp = fc_stage->getParams();
        if (nep.seq_len != 1 || nep.subtract_one || !nep.input || !nep.output || !nep.gamma ||
            ccp.rows.physicalRows() != 1 || ccp.rows.countOwner() != nullptr ||
            ccp.hidden_dim != nh_op->hidden ||
            fcp.m != 4 || fcp.n != ccp.hidden_dim || fcp.k != 2 * ccp.hidden_dim ||
            fcp.bias || fcp.bias_tensor || fcp.needs_allreduce || !fcp.output_range.empty() ||
            !fcp.prepared_store || !fcp.prepared_ref || !fcp.prepared_store->contains(*fcp.prepared_ref))
            return false;
        if (!embedding_ready.empty() &&
            ne_node->dependencies != std::vector<std::string>{embedding_ready})
            return false;

        out.norm_hidden_name = nh_name;
        out.norm_embedding_name = ne_name;
        out.concat_name = cc_name;
        out.fc_name = fc_name;
        out.norm_hidden_op.emplace(*nh_op);
        out.norm_emb_params = nep;
        out.concat_params.emplace(ccp);
        out.fc_params = fcp;
        out.fc_input_root = ccp.output.tensor;
        out.fc_output_root = const_cast<TensorBase *>(fc_stage->outputDeclaration().root);
        if (!out.fc_input_root || !out.fc_output_root)
            return false;
        return true;
    }

    /**
     * @brief Fused MTP0 InputMix executor (`norm_hidden` + `norm_embedding` + `concat` +
     *        4-row L2-hot TP-sharded `mtp0_fc`) running inside an active OpenMP team.
     */
    class MTP0InputMixExecutor final
    {
    public:
        MTP0InputMixExecutor(const MTP0InputMixDecl &decl, ITPContext *tp_ctx)
            : decl_(decl), tp_ctx_(tp_ctx)
        {
            fc_.bindFromGEMMParams(decl_.fc_params);
            const int hidden = decl_.concat_params->hidden_dim;
            fc_q8_.resize(4u * static_cast<size_t>((2 * hidden + 31) / 32));
            if (tp_ctx_ && tp_ctx_->hasFastInTeamShmemAllgather())
            {
                tp_degree_ = tp_ctx_->degree();
                tp_rank_ = tp_ctx_->myIndex();
                if (fc_.isSingleQ8Native() && (hidden % (64 * tp_degree_)) == 0)
                {
                    tp_sharded_fc_ = true;
                    const int local_n = hidden / tp_degree_;
                    local_fc_out_.resize(4u * static_cast<size_t>(local_n));
                    gather_fc_tmp_.resize(static_cast<size_t>(tp_degree_) * 4u * static_cast<size_t>(local_n));
                }
            }
        }

        struct ResolvedPointers
        {
            const float *hidden_in = nullptr;
            const float *hidden_gain = nullptr;
            float *norm_hidden_out = nullptr;
            const float *emb_in = nullptr;
            const float *emb_gain = nullptr;
            float *norm_emb_out = nullptr;
            float *concat_out = nullptr;
            float *projected_out = nullptr;
            const TensorBase *fc_a_tensor = nullptr;
            TensorBase *fc_c_tensor = nullptr;
        };

        ResolvedPointers resolvePointers() const
        {
            ResolvedPointers p{};
            p.hidden_in = bindingConstFloatPtr(decl_.norm_hidden_op->input);
            p.hidden_gain = decl_.norm_hidden_op->gain.tensor->data();
            p.norm_hidden_out = bindingFloatPtr(decl_.norm_hidden_op->output);
            p.emb_in = dynamic_cast<const TensorBase *>(decl_.norm_emb_params.input)->data();
            p.emb_gain = dynamic_cast<const TensorBase *>(decl_.norm_emb_params.gamma)->data();
            p.norm_emb_out = dynamic_cast<TensorBase *>(decl_.norm_emb_params.output)->mutable_data();
            p.concat_out = bindingFloatPtr(decl_.concat_params->output);
            p.projected_out = decl_.fc_output_root->mutable_data();
            p.fc_a_tensor = decl_.fc_input_root;
            p.fc_c_tensor = decl_.fc_output_root;
            return p;
        }

        bool executeInTeam(const ResolvedPointers &p,
                           std::span<float> partials,
                           float *rounded_a,
                           DeviceWorkspaceManager *workspace,
                           ISALevel isa,
                           std::atomic<bool> &ok_flag)
        {
            const int H = decl_.concat_params->hidden_dim;
            const int K = 2 * H;
            const int blocks_h = H / 32;
            const int blocks_k = (K + 31) / 32;
            const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
            const bool fc_native = fc_.isSingleQ8Native() && (H % 64) == 0;
            const auto fc_policy = fc_native
                ? fc_.native_engine->packedWeights().numerical_policy
                : CPUProjectionNumericalPolicy::BackendNative;

            // 1. Overlap `norm_hidden` (4 branches) + `norm_embedding` + `concat` + `fc_q8_` in ONE barrier!
            //    Thread 0 normalizes embedding + quantizes embedding Q8 blocks once, while threads
            //    parallelize the 4 hidden branches (each branch writes `norm_hidden[b]` and its
            //    second half of `concat[b]` + `fc_q8_[b][blocks_h..2*blocks_h)` directly from L1d!).
#pragma omp for schedule(static) nowait
            for (int branch = 0; branch < 4; ++branch)
            {
                const size_t h_off = static_cast<size_t>(branch) * static_cast<size_t>(H);
                float *nh_dst = p.norm_hidden_out + h_off;
                qwen4exp::cpu_detail::normalizeBranch(
                    H, decl_.norm_hidden_op->epsilon,
                    p.hidden_in + h_off, p.hidden_gain + h_off, nh_dst, vectorWidth);
                float *cc_hi = p.concat_out + static_cast<size_t>(branch) * static_cast<size_t>(K) + static_cast<size_t>(H);
                std::memcpy(cc_hi, nh_dst, static_cast<size_t>(H) * sizeof(float));
                if (fc_native)
                {
                    Q8_1Block *row_q8 = fc_q8_.data() + static_cast<size_t>(branch) * static_cast<size_t>(blocks_k) + blocks_h;
                    const int pairs = H / 64;
                    for (int pr = 0; pr < pairs; ++pr)
                    {
                        cpu::native_quantised::quantizeTwoActivationBlocks(
                            nh_dst + pr * 64, row_q8[pr * 2], row_q8[pr * 2 + 1], fc_policy);
                    }
                }
            }
#pragma omp single nowait
            {
                primitives::rmsnorm_fused_vectorized_row(
                    p.emb_in, p.emb_gain, p.norm_emb_out, static_cast<size_t>(H), decl_.norm_emb_params.eps);
                for (int branch = 0; branch < 4; ++branch)
                {
                    std::memcpy(
                        p.concat_out + static_cast<size_t>(branch) * static_cast<size_t>(K),
                        p.norm_emb_out, static_cast<size_t>(H) * sizeof(float));
                }
                if (fc_native)
                {
                    const int pairs = H / 64;
                    Q8_1Block *emb_q8 = fc_q8_.data();
                    for (int pr = 0; pr < pairs; ++pr)
                    {
                        cpu::native_quantised::quantizeTwoActivationBlocks(
                            p.norm_emb_out + pr * 64, emb_q8[pr * 2], emb_q8[pr * 2 + 1], fc_policy);
                    }
                    for (int branch = 1; branch < 4; ++branch)
                    {
                        std::memcpy(
                            fc_q8_.data() + static_cast<size_t>(branch) * static_cast<size_t>(blocks_k),
                            emb_q8, static_cast<size_t>(blocks_h) * sizeof(Q8_1Block));
                    }
                }
            }
            cpu::retainedTeamBarrier();
            // Barrier publishes all 4 rows of `concat` and `fc_q8_`.

            // 2. 4-row weight-reused `mtp0_fc` (each 64-col weight chunk stays hot in private L2 across
            //    all 4 rows, AND TP-sharded across ranks via 16 KB ShmemSpin allgather!).
            if (fc_.isSingleQ8Native())
            {
                if (!fc_native)
                {
                    for (int r = 0; r < 4; ++r)
                    {
                        quantizeRowToQ8InTeam(
                            p.concat_out + static_cast<size_t>(r) * static_cast<size_t>(K),
                            fc_q8_.data() + static_cast<size_t>(r) * static_cast<size_t>(blocks_k),
                            K, fc_.native_engine->packedWeights().numerical_policy);
                    }
                }
                const auto &packed = fc_.native_engine->packedWeights();
                const int nt = std::max(1, omp_get_num_threads());
                const auto &cache = CPUExecutionGeometry::local().cache;
                const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                    packed.preparedFootprint(), packed.codebook_id,
                    packed.numerical_policy, H, K, nt, cache);
                const int k_tiles = cpu::native_quantised::nativeQuantisedUsesKPartitions(cfg.k_tiles)
                    ? cfg.k_tiles : 1;

                const int total_chunks = (H + 63) / 64;
                const int local_chunks = tp_sharded_fc_ ? (total_chunks / tp_degree_) : total_chunks;
                const int chunk_start = tp_sharded_fc_ ? (tp_rank_ * local_chunks) : 0;
                const int local_n = tp_sharded_fc_ ? (H / tp_degree_) : H;
                float *dst_base = tp_sharded_fc_ ? local_fc_out_.data() : p.projected_out;

                // Fused 4-row K-tiled x86 path across ALL 21 NativeQuantised codebooks & AMX/AVX-512/AVX2:
                // reads EVERY weight chunk ONCE for all 4 branch rows simultaneously with 0-ULP parity.
#if defined(__AVX2__)
                if (isa >= ISALevel::AVX2 && ((chunk_start + local_chunks) * 64 <= H))
                {
                    const int k_blocks = packed.blocks_per_row;
                    const Q8_1Block *rows4[4] = {
                        fc_q8_.data(),
                        fc_q8_.data() + static_cast<size_t>(blocks_k),
                        fc_q8_.data() + static_cast<size_t>(2 * blocks_k),
                        fc_q8_.data() + static_cast<size_t>(3 * blocks_k),
                    };
                    // Split K across workers only when exact serial k_tiles > 1 (or BackendNative under-saturated),
                    // preserving exact ascending K-tile reduction order.
                    int k_sub = 1;
                    if (nt > 1 && local_chunks < nt)
                    {
                        if (k_tiles > 1)
                        {
                            k_sub = k_tiles;
                        }
                        else if (packed.numerical_policy == CPUProjectionNumericalPolicy::BackendNative &&
                                 k_blocks >= 32)
                        {
                            while (k_sub < 4 && local_chunks * k_sub < nt && (k_blocks / (k_sub * 2)) >= 16)
                                k_sub *= 2;
                        }
                    }
                    const size_t need_p = static_cast<size_t>(local_chunks * k_sub) * 256u;
                    if (k_sub > 1 && partials.size() < need_p)
                        k_sub = 1;
                    if (k_sub <= 1)
                    {
                        const int bpt = (k_blocks + k_tiles - 1) / k_tiles;
#pragma omp for schedule(static) nowait
                        for (int lc = 0; lc < local_chunks; ++lc)
                        {
                            const int chunk = chunk_start + lc;
                            alignas(64) float out4[4][64];
                            CPUNativeQuantisedGemmKernel::project_multi_row_chunk_ordered(
                                packed, rows4, 4, out4, chunk, 64, k_tiles, bpt, isa);
                            for (int row = 0; row < 4; ++row)
                            {
                                float *row_dst = dst_base + static_cast<size_t>(row) * static_cast<size_t>(local_n) +
                                                 static_cast<size_t>(lc) * 64u;
                                std::memcpy(row_dst, out4[row], 64u * sizeof(float));
                            }
                        }
                        cpu::retainedTeamBarrier();
                    }
                    else
                    {
                        const int bpt = (k_blocks + k_sub - 1) / k_sub;
                        const int total_tasks = local_chunks * k_sub;
                        float *pbase = partials.data();
#pragma omp for schedule(static) nowait
                        for (int task = 0; task < total_tasks; ++task)
                        {
                            const int lc = task / k_sub;
                            const int kt = task % k_sub;
                            const int chunk = chunk_start + lc;
                            const int kb0 = kt * bpt;
                            const int kb1 = std::min(kb0 + bpt, k_blocks);
                            alignas(64) float out4[4][64];
                            if (kb0 >= kb1)
                            {
                                std::memset(out4, 0, sizeof(out4));
                            }
                            else
                            {
                                CPUNativeQuantisedGemmKernel::project_multi_row_chunk_krange(
                                    packed, rows4, 4, out4, chunk, 64, kb0, kb1, isa);
                            }
                            for (int row = 0; row < 4; ++row)
                            {
                                float *dst_p = pbase +
                                    (static_cast<size_t>(lc * 4 + row) * static_cast<size_t>(k_sub) +
                                     static_cast<size_t>(kt)) * 64u;
                                std::memcpy(dst_p, out4[row], 64u * sizeof(float));
                            }
                        }
                        cpu::retainedTeamBarrier();
                        const bool use_avx512 = (isa >= ISALevel::AVX512);
                        const int reduce_tasks = local_chunks * 4;
#pragma omp for schedule(static) nowait
                        for (int rt = 0; rt < reduce_tasks; ++rt)
                        {
                            const int lc = rt / 4;
                            const int row = rt % 4;
                            const float *src_p = pbase +
                                static_cast<size_t>(lc * 4 + row) * static_cast<size_t>(k_sub) * 64u;
                            float *dst = dst_base + static_cast<size_t>(row) * static_cast<size_t>(local_n) +
                                         static_cast<size_t>(lc) * 64u;
                            cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                                src_p, dst, 64, k_sub, use_avx512, packed.numerical_policy);
                        }
                        cpu::retainedTeamBarrier();
                    }
                }
                else
#endif
                {
#pragma omp for schedule(static) nowait
                    for (int lc = 0; lc < local_chunks; ++lc)
                    {
                        const int chunk = chunk_start + lc;
                        const int cols = std::min(64, H - chunk * 64);
                        for (int row = 0; row < 4; ++row)
                        {
                            const Q8_1Block *a_row = fc_q8_.data() + static_cast<size_t>(row) * static_cast<size_t>(blocks_k);
                            float *row_dst = dst_base + static_cast<size_t>(row) * static_cast<size_t>(local_n) +
                                             static_cast<size_t>(lc) * 64u;
                            evalNativeQuantisedChunkExact(packed, a_row, row_dst, chunk, cols, k_tiles, isa);
                        }
                    }
                    cpu::retainedTeamBarrier();
                }

                if (tp_sharded_fc_)
                {
                    if (!collectiveAllgatherFloatsInTeam(
                            tp_ctx_, local_fc_out_.data(), gather_fc_tmp_.data(),
                            4u * static_cast<size_t>(local_n), ok_flag))
                    {
                        return false;
                    }
                    // Unpack rank-major [tp_degree, 4, local_n] -> row-major [4, H].
#pragma omp for schedule(static) nowait
                    for (int task = 0; task < 4 * tp_degree_; ++task)
                    {
                        const int row = task / tp_degree_;
                        const int rk = task % tp_degree_;
                        const float *src = gather_fc_tmp_.data() +
                            (static_cast<size_t>(rk) * 4u + static_cast<size_t>(row)) * static_cast<size_t>(local_n);
                        float *dst = p.projected_out +
                            static_cast<size_t>(row) * static_cast<size_t>(H) +
                            static_cast<size_t>(rk) * static_cast<size_t>(local_n);
                        std::memcpy(dst, src, static_cast<size_t>(local_n) * sizeof(float));
                    }
                    cpu::retainedTeamBarrier();
                }
            }
            else
            {
                // Floating weight fallback (all 4 rows inside active team).
                for (int row = 0; row < 4; ++row)
                {
                    if (!runFloatGemvInTeam(
                            p.fc_a_tensor,
                            p.concat_out + static_cast<size_t>(row) * static_cast<size_t>(K),
                            fc_,
                            p.fc_c_tensor,
                            p.projected_out + static_cast<size_t>(row) * static_cast<size_t>(H),
                            rounded_a, &float_status_, workspace, isa))
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        size_t maxPartialFloats() const { return maxPartialFloatsForHandle(fc_); }
        int maxFloatK() const noexcept { return fc_.k; }

    private:
        MTP0InputMixDecl decl_;
        ITPContext *tp_ctx_ = nullptr;
        MTP0ProjectionHandle fc_;
        AlignedVector<Q8_1Block> fc_q8_;
        int tp_degree_ = 1;
        int tp_rank_ = 0;
        bool tp_sharded_fc_ = false;
        AlignedVector<float> local_fc_out_;
        AlignedVector<float> gather_fc_tmp_;
        float float_status_ = 1.0f;
    };

    // =========================================================================
    // Fast In-Team GQA-Grouped Split-KV Dense Attention (seq_len == 1)
    // =========================================================================

    struct SplitKVScratch
    {
        // Indexed as [q_idx * kMTP0MaxSplitKVChunks + chunk]
        AlignedVector<float> partial_max;
        AlignedVector<float> partial_sum;
        // Indexed as [(q_idx * kMTP0MaxSplitKVChunks + chunk) * head_dim]
        AlignedVector<float> partial_acc;
        int allocated_q_heads = 0;
        int allocated_head_dim = 0;

        void ensure(int q_heads, int head_dim)
        {
            if (q_heads <= allocated_q_heads && head_dim <= allocated_head_dim)
                return;
            allocated_q_heads = std::max(allocated_q_heads, q_heads);
            allocated_head_dim = std::max(allocated_head_dim, head_dim);
            const size_t slots = static_cast<size_t>(allocated_q_heads) * static_cast<size_t>(kMTP0MaxSplitKVChunks);
            partial_max.resize(slots);
            partial_sum.resize(slots);
            partial_acc.resize(slots * static_cast<size_t>(allocated_head_dim));
        }
    };

    inline bool canUseFastGQASplitKV(
        const AttentionComputeStage::Params &attn,
        ActivationPrecision k_prec,
        ActivationPrecision v_prec,
        ISALevel isa) noexcept
    {
        if (!attn.kv_cache || attn.batch_size != 1 || attn.seq_len != 1 ||
            attn.window_size > 0 || attn.kv_rotation != nullptr ||
            attn.head_dim <= 0 || attn.head_dim > kMTP0MaxHeadDim ||
            attn.n_heads <= 0 || attn.n_heads > kMTP0MaxLocalQHeads ||
            attn.n_kv_heads <= 0)
        {
            return false;
        }
        if (k_prec == ActivationPrecision::AQ8 && v_prec == ActivationPrecision::Q8_1)
        {
            return (attn.head_dim == 64 || attn.head_dim == 128 || attn.head_dim == 256) &&
                   isa != ISALevel::Scalar;
        }
        if ((k_prec == ActivationPrecision::FP32 && v_prec == ActivationPrecision::FP32) ||
            (k_prec == ActivationPrecision::FP16 && v_prec == ActivationPrecision::FP16) ||
            (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1))
        {
            return (attn.head_dim % 16) == 0;
        }
        return false;
    }

    template <typename BlockType>
    inline void decodeQ16HeadBlocksToFP32(const BlockType *blocks, int head_dim, float *dst, ISALevel isa) noexcept
    {
        constexpr int BS = static_cast<int>(BlockType::BLOCK_SIZE);
        const int n_blocks = head_dim / BS;
        for (int b = 0; b < n_blocks; ++b)
        {
            const float d = blocks[b].d;
            const std::int16_t *qs = blocks[b].qs;
            float *out = dst + b * BS;
            int c = 0;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                const __m512 vd = _mm512_set1_ps(d);
                for (; c + 16 <= BS; c += 16)
                {
                    const __m256i q16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs + c));
                    const __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(q16));
                    _mm512_store_ps(out + c, _mm512_mul_ps(vf, vd));
                }
                continue;
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                const __m256 vd = _mm256_set1_ps(d);
                for (; c + 8 <= BS; c += 8)
                {
                    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs + c));
                    const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(q16));
                    _mm256_store_ps(out + c, _mm256_mul_ps(vf, vd));
                }
                continue;
            }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (isa >= ISALevel::NEON)
            {
                const float32x4_t vd = vdupq_n_f32(d);
                for (; c + 8 <= BS; c += 8)
                {
                    const int16x8_t q16 = vld1q_s16(qs + c);
                    vst1q_f32(out + c, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vd));
                    vst1q_f32(out + c + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vd));
                }
                continue;
            }
#endif
            (void)isa;
            for (; c < BS; ++c)
                out[c] = static_cast<float>(qs[c]) * d;
        }
    }

    inline void dotFP32Head4WayFast(
        const float *q0, const float *q1, const float *q2, const float *q3,
        const float *k, int D, ISALevel isa, float out[4]) noexcept
    {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            __m512 s0 = _mm512_setzero_ps();
            __m512 s1 = _mm512_setzero_ps();
            __m512 s2 = _mm512_setzero_ps();
            __m512 s3 = _mm512_setzero_ps();
            for (int c = 0; c < D; c += 16)
            {
                const __m512 vk = _mm512_load_ps(k + c);
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + c), vk, s0);
                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + c), vk, s1);
                s2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + c), vk, s2);
                s3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + c), vk, s3);
            }
            out[0] = _mm512_reduce_add_ps(s0);
            out[1] = _mm512_reduce_add_ps(s1);
            out[2] = _mm512_reduce_add_ps(s2);
            out[3] = _mm512_reduce_add_ps(s3);
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps();
            __m256 s3 = _mm256_setzero_ps();
            for (int c = 0; c < D; c += 8)
            {
                const __m256 vk = _mm256_load_ps(k + c);
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + c), vk, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + c), vk, s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + c), vk, s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + c), vk, s3);
            }
            auto hsum = [](__m256 v) noexcept {
                __m128 r = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                r = _mm_add_ps(r, _mm_movehl_ps(r, r));
                return _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 1)));
            };
            out[0] = hsum(s0);
            out[1] = hsum(s1);
            out[2] = hsum(s2);
            out[3] = hsum(s3);
            return;
        }
#endif
        (void)isa;
        out[0] = primitives::vec_dot(q0, k, D);
        out[1] = primitives::vec_dot(q1, k, D);
        out[2] = primitives::vec_dot(q2, k, D);
        out[3] = primitives::vec_dot(q3, k, D);
    }

    inline void dequantQ8ValueHeadToFP32(const Q8_1Block *blocks, int head_dim, float *dst, ISALevel isa) noexcept
    {
        const int n_blocks = head_dim / 32;
        for (int b = 0; b < n_blocks; ++b)
        {
            const float d = fp16_to_fp32(blocks[b].d);
            const std::int8_t *qs = blocks[b].qs;
            float *out = dst + b * 32;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                const __m512 vd = _mm512_set1_ps(d);
                const __m512i q0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)));
                const __m512i q1 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qs + 16)));
                _mm512_store_ps(out, _mm512_mul_ps(_mm512_cvtepi32_ps(q0), vd));
                _mm512_store_ps(out + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(q1), vd));
                continue;
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                const __m256 vd = _mm256_set1_ps(d);
                for (int c = 0; c < 32; c += 8)
                {
                    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + c));
                    const __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                    _mm256_store_ps(out + c, _mm256_mul_ps(vf, vd));
                }
                continue;
            }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (isa >= ISALevel::NEON)
            {
                const float32x4_t vd = vdupq_n_f32(d);
                for (int c = 0; c < 32; c += 8)
                {
                    const int16x8_t s = vmovl_s8(vld1_s8(qs + c));
                    vst1q_f32(out + c, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))), vd));
                    vst1q_f32(out + c + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s))), vd));
                }
                continue;
            }
#endif
            (void)isa;
            for (int c = 0; c < 32; ++c)
                out[c] = static_cast<float>(qs[c]) * d;
        }
    }

    inline void decodeFP16HeadToFP32(const std::uint16_t *src, int head_dim, float *dst, ISALevel isa) noexcept
    {
        int c = 0;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            for (; c + 16 <= head_dim; c += 16)
                _mm512_store_ps(dst + c, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + c))));
        }
#endif
#if defined(__AVX2__) && defined(__F16C__)
        if (isa >= ISALevel::AVX2)
        {
            for (; c + 8 <= head_dim; c += 8)
                _mm256_store_ps(dst + c, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + c))));
        }
#endif
        (void)isa;
        for (; c < head_dim; ++c)
            dst[c] = fp16_to_fp32(src[c]);
    }

    inline void axpyScaleHead(float *acc, const float *v, float alpha, float w, int D, ISALevel isa) noexcept
    {
        int c = 0;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512 va = _mm512_set1_ps(alpha);
            const __m512 vw = _mm512_set1_ps(w);
            if (alpha == 1.0f)
            {
                for (; c + 16 <= D; c += 16)
                    _mm512_store_ps(acc + c, _mm512_fmadd_ps(vw, _mm512_load_ps(v + c), _mm512_load_ps(acc + c)));
            }
            else
            {
                for (; c + 16 <= D; c += 16)
                    _mm512_store_ps(acc + c, _mm512_fmadd_ps(vw, _mm512_load_ps(v + c), _mm512_mul_ps(va, _mm512_load_ps(acc + c))));
            }
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256 va = _mm256_set1_ps(alpha);
            const __m256 vw = _mm256_set1_ps(w);
            if (alpha == 1.0f)
            {
                for (; c + 8 <= D; c += 8)
                    _mm256_store_ps(acc + c, _mm256_fmadd_ps(vw, _mm256_load_ps(v + c), _mm256_load_ps(acc + c)));
            }
            else
            {
                for (; c + 8 <= D; c += 8)
                    _mm256_store_ps(acc + c, _mm256_fmadd_ps(vw, _mm256_load_ps(v + c), _mm256_mul_ps(va, _mm256_load_ps(acc + c))));
            }
            return;
        }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (isa >= ISALevel::NEON)
        {
            const float32x4_t va = vdupq_n_f32(alpha);
            const float32x4_t vw = vdupq_n_f32(w);
            for (; c + 4 <= D; c += 4)
            {
                float32x4_t a = vld1q_f32(acc + c);
                if (alpha != 1.0f)
                    a = vmulq_f32(a, va);
                vst1q_f32(acc + c, vfmaq_f32(a, vld1q_f32(v + c), vw));
            }
            return;
        }
#endif
        (void)isa;
        for (; c < D; ++c)
            acc[c] = (alpha == 1.0f ? acc[c] : acc[c] * alpha) + w * v[c];
    }

    inline float dotFP32HeadFast(const float *q, const float *k, int D, ISALevel isa) noexcept
    {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            __m512 s = _mm512_setzero_ps();
            for (int c = 0; c < D; c += 16)
                s = _mm512_fmadd_ps(_mm512_loadu_ps(q + c), _mm512_loadu_ps(k + c), s);
            return _mm512_reduce_add_ps(s);
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            __m256 s = _mm256_setzero_ps();
            for (int c = 0; c < D; c += 8)
                s = _mm256_fmadd_ps(_mm256_loadu_ps(q + c), _mm256_loadu_ps(k + c), s);
            const __m128 lo = _mm256_castps256_ps128(s);
            const __m128 hi = _mm256_extractf128_ps(s, 1);
            __m128 r = _mm_add_ps(lo, hi);
            r = _mm_add_ps(r, _mm_movehl_ps(r, r));
            return _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 1)));
        }
#endif
        (void)isa;
        return primitives::vec_dot(q, k, D);
    }

    /**
     * @brief Execute GQA-grouped split-KV dense attention across ALL threads of the active OpenMP
     *        team, reading each K/V position ONCE per GQA group and fusing `AttentionOutputGate`
     *        into the final merge pass.
     */
    template <int D>
    bool executeFastGQASplitKVAQ8InTeam(
        const float *q_base,
        const float *gate_base,
        float *out_base,
        int local_q_head_start,
        int eval_q_heads,
        const AttentionComputeStage::Params &attn,
        const AttentionKeyQ8Tensor *k_aq8,
        const Q8_1Tensor *v_q8,
        int kv_len,
        const attention::AttentionKVLogicalView &view,
        SplitKVScratch &scratch,
        ISALevel isa)
    {
        if (!k_aq8 || !v_q8 || k_aq8->head_dim() != D || kv_len <= 0)
            return false;
        const int replicas = (attn.gqa_n_rep > 0) ? attn.gqa_n_rep : (attn.n_heads / attn.n_kv_heads);
        const int n_kv_heads = attn.n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const auto aq8_isa = cpu::attention_key_q8::resolveISA(cpu::attention_key_q8::ISA::Automatic);
        const auto *k_blocks = reinterpret_cast<const AttentionKeyQ8Block<D> *>(k_aq8->blocks());
        const auto *v_blocks = reinterpret_cast<const Q8_1Block *>(v_q8->raw_data());
        constexpr int kVBlocksPerHead = D / Q8_1Block::BLOCK_SIZE;

        // Build contiguous GQA groups sharing the exact same local KV head `kh`.
        struct GQAGroup
        {
            int q_begin = 0; // relative to [0, eval_q_heads)
            int q_count = 0;
            int kh = 0;
        };
        std::array<GQAGroup, kMTP0MaxLocalQHeads> groups{};
        int n_groups = 0;
        for (int q = 0; q < eval_q_heads; ++q)
        {
            const int kh = (attn.gqa_n_rep > 0)
                ? ((attn.head_start + local_q_head_start + q) / replicas)
                : ((local_q_head_start + q) / replicas);
            if (kh < 0 || kh >= n_kv_heads)
                return false;
            if (n_groups > 0 && groups[n_groups - 1].kh == kh && groups[n_groups - 1].q_count < 16)
            {
                ++groups[n_groups - 1].q_count;
            }
            else
            {
                groups[n_groups++] = {q, 1, kh};
            }
        }

        const int nt = std::max(1, omp_get_num_threads());
        const int target_chunks_per_group = std::max(1, nt / std::max(1, n_groups));
        const int n_chunks = std::clamp(
            std::min(target_chunks_per_group, (kv_len + 7) / 8),
            1, kMTP0MaxSplitKVChunks);
        const int total_tasks = n_groups * n_chunks;
        const float neg_inf = -std::numeric_limits<float>::infinity();

#pragma omp for schedule(static) nowait
        for (int task = 0; task < total_tasks; ++task)
        {
            const int g_idx = task / n_chunks;
            const int chunk = task % n_chunks;
            const auto &grp = groups[g_idx];
            const int G = grp.q_count;
            const int p_begin = (chunk * kv_len) / n_chunks;
            const int p_end = ((chunk + 1) * kv_len) / n_chunks;

            if (p_begin >= p_end)
            {
                for (int j = 0; j < G; ++j)
                {
                    const size_t slot = static_cast<size_t>(grp.q_begin + j) * kMTP0MaxSplitKVChunks + static_cast<size_t>(chunk);
                    scratch.partial_max[slot] = neg_inf;
                    scratch.partial_sum[slot] = 0.0f;
                }
                continue;
            }

            const float *anchor = k_aq8->anchor().data() + static_cast<size_t>(grp.kh) * D;
            std::array<const float *, 16> q_ptrs{};
            for (int j = 0; j < G; ++j)
                q_ptrs[j] = q_base + static_cast<size_t>(local_q_head_start + grp.q_begin + j) * D;

            alignas(64) float m_arr[16];
            alignas(64) float l_arr[16];
            alignas(64) float acc[16][D];
            for (int j = 0; j < G; ++j)
            {
                m_arr[j] = neg_inf;
                l_arr[j] = 0.0f;
                std::memset(acc[j], 0, D * sizeof(float));
            }

            const auto anchor_span = std::span<const float>(anchor, D);
            // Bind up to 4 four-way QueryDotTiles before the KV loop.
            const int full_tiles4 = G / 4;
            const int rem_heads = G % 4;
            std::optional<cpu::attention_key_q8::QueryDotTile<D, 4>> tiles4[4];
            for (int t = 0; t < full_tiles4; ++t)
            {
                tiles4[t].emplace(cpu::attention_key_q8::QueryDotTile<D, 4>::bind(
                    {std::span<const float>(q_ptrs[t * 4 + 0], D),
                     std::span<const float>(q_ptrs[t * 4 + 1], D),
                     std::span<const float>(q_ptrs[t * 4 + 2], D),
                     std::span<const float>(q_ptrs[t * 4 + 3], D)},
                    anchor_span, aq8_isa));
            }
            std::optional<cpu::attention_key_q8::QueryDotTile<D, 1>> rem_tiles1[3];
            for (int r = 0; r < rem_heads; ++r)
            {
                rem_tiles1[r].emplace(cpu::attention_key_q8::QueryDotTile<D, 1>::bind(
                    {std::span<const float>(q_ptrs[full_tiles4 * 4 + r], D)},
                    anchor_span, aq8_isa));
            }

            alignas(64) float v_fp32[D];
            alignas(64) float scores[16];
            for (int p = p_begin; p < p_end; ++p)
            {
                const int phys = view.physicalRow(p);
                const size_t blk_idx = k_aq8->block_index(phys, grp.kh);
                const auto &k_blk = k_blocks[blk_idx];
                for (int t = 0; t < full_tiles4; ++t)
                {
                    const auto dots = tiles4[t]->dot(k_blk);
                    scores[t * 4 + 0] = dots[0] * scale;
                    scores[t * 4 + 1] = dots[1] * scale;
                    scores[t * 4 + 2] = dots[2] * scale;
                    scores[t * 4 + 3] = dots[3] * scale;
                }
                for (int r = 0; r < rem_heads; ++r)
                    scores[full_tiles4 * 4 + r] = rem_tiles1[r]->dot(k_blk)[0] * scale;

                // Dequantize V[phys, kh] ONCE into L1d and FMA into all G query heads.
                dequantQ8ValueHeadToFP32(v_blocks + blk_idx * kVBlocksPerHead, D, v_fp32, isa);
                for (int j = 0; j < G; ++j)
                {
                    const float sc = scores[j];
                    const float prev_m = m_arr[j];
                    if (sc > prev_m)
                    {
                        const float alpha = (prev_m > neg_inf) ? cpu::simd_math::fastExpfScalar(prev_m - sc) : 0.0f;
                        m_arr[j] = sc;
                        l_arr[j] = l_arr[j] * alpha + 1.0f;
                        axpyScaleHead(acc[j], v_fp32, alpha, 1.0f, D, isa);
                    }
                    else
                    {
                        const float w = cpu::simd_math::fastExpfScalar(sc - prev_m);
                        l_arr[j] += w;
                        axpyScaleHead(acc[j], v_fp32, 1.0f, w, D, isa);
                    }
                }
            }

            for (int j = 0; j < G; ++j)
            {
                const size_t slot = static_cast<size_t>(grp.q_begin + j) * kMTP0MaxSplitKVChunks + static_cast<size_t>(chunk);
                scratch.partial_max[slot] = m_arr[j];
                scratch.partial_sum[slot] = l_arr[j];
                std::memcpy(scratch.partial_acc.data() + slot * D, acc[j], D * sizeof(float));
            }
        }
        cpu::retainedTeamBarrier();

        // Fixed ascending chunk merge + normalize + optional Hadamard inverse + fused AttentionOutputGate!
        const auto v_basis = attn.execution_policy.q81_hadamard.v_basis;
#pragma omp for schedule(static) nowait
        for (int q = 0; q < eval_q_heads; ++q)
        {
            float m_tot = neg_inf;
            for (int c = 0; c < n_chunks; ++c)
                m_tot = std::max(m_tot, scratch.partial_max[static_cast<size_t>(q) * kMTP0MaxSplitKVChunks + c]);
            alignas(64) float merged[D];
            std::memset(merged, 0, D * sizeof(float));
            float l_tot = 0.0f;
            for (int c = 0; c < n_chunks; ++c)
            {
                const size_t slot = static_cast<size_t>(q) * kMTP0MaxSplitKVChunks + static_cast<size_t>(c);
                const float pc_sum = scratch.partial_sum[slot];
                if (pc_sum <= 0.0f)
                    continue;
                const float w = cpu::simd_math::fastExpfScalar(scratch.partial_max[slot] - m_tot);
                l_tot += pc_sum * w;
                axpyScaleHead(merged, scratch.partial_acc.data() + slot * D, 1.0f, w, D, isa);
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            for (int d = 0; d < D; ++d)
                merged[d] *= inv_l;

            const size_t head_off = static_cast<size_t>(local_q_head_start + q) * D;
            float *dst = out_base + head_off;
            if (v_basis != kv_hadamard::KVHadamardBasis::None)
                kv_hadamard::applyInverseHadamardHost(merged, dst, D, v_basis, 0);
            else
                std::memcpy(dst, merged, D * sizeof(float));

            if (gate_base)
                applyCPUAttentionOutputGateRange(gate_base + head_off, dst, dst, D);
        }
        cpu::retainedTeamBarrier();
        return true;
    }

    bool executeFastGQASplitKVFloatInTeam(
        const float *q_base,
        const float *gate_base,
        float *out_base,
        int local_q_head_start,
        int eval_q_heads,
        const AttentionComputeStage::Params &attn,
        const ITensor *k_tensor,
        const ITensor *v_tensor,
        int kv_len,
        const attention::AttentionKVLogicalView &view,
        SplitKVScratch &scratch,
        ISALevel isa)
    {
        const int D = attn.head_dim;
        const bool is_fp16 = (k_tensor->native_type() == TensorType::FP16);
        const auto *k_base_f32 = is_fp16 ? nullptr : static_cast<const float *>(k_tensor->raw_data());
        const auto *v_base_f32 = is_fp16 ? nullptr : static_cast<const float *>(v_tensor->raw_data());
        const auto *k_base_f16 = is_fp16 ? static_cast<const std::uint16_t *>(k_tensor->raw_data()) : nullptr;
        const auto *v_base_f16 = is_fp16 ? static_cast<const std::uint16_t *>(v_tensor->raw_data()) : nullptr;
        if (is_fp16 ? (!k_base_f16 || !v_base_f16) : (!k_base_f32 || !v_base_f32))
            return false;

        const int replicas = (attn.gqa_n_rep > 0) ? attn.gqa_n_rep : (attn.n_heads / attn.n_kv_heads);
        const int n_kv_heads = attn.n_kv_heads;
        const bool head_major = (k_tensor->cols() == static_cast<size_t>(D) && n_kv_heads > 1);
        const size_t physical_rows_per_head = head_major
            ? (k_tensor->rows() / static_cast<size_t>(n_kv_heads))
            : k_tensor->rows();
        const size_t kv_stride = head_major ? static_cast<size_t>(D) : (static_cast<size_t>(n_kv_heads) * static_cast<size_t>(D));
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        struct GQAGroup { int q_begin = 0; int q_count = 0; int kh = 0; };
        std::array<GQAGroup, kMTP0MaxLocalQHeads> groups{};
        int n_groups = 0;
        for (int q = 0; q < eval_q_heads; ++q)
        {
            const int kh = (attn.gqa_n_rep > 0)
                ? ((attn.head_start + local_q_head_start + q) / replicas)
                : ((local_q_head_start + q) / replicas);
            if (kh < 0 || kh >= n_kv_heads)
                return false;
            if (n_groups > 0 && groups[n_groups - 1].kh == kh && groups[n_groups - 1].q_count < 16)
                ++groups[n_groups - 1].q_count;
            else
                groups[n_groups++] = {q, 1, kh};
        }

        const int nt = std::max(1, omp_get_num_threads());
        const int n_chunks = std::clamp(
            std::min(std::max(1, nt / std::max(1, n_groups)), (kv_len + 7) / 8),
            1, kMTP0MaxSplitKVChunks);
        const int total_tasks = n_groups * n_chunks;
        const float neg_inf = -std::numeric_limits<float>::infinity();

#pragma omp for schedule(static) nowait
        for (int task = 0; task < total_tasks; ++task)
        {
            const int g_idx = task / n_chunks;
            const int chunk = task % n_chunks;
            const auto &grp = groups[g_idx];
            const int G = grp.q_count;
            const int p_begin = (chunk * kv_len) / n_chunks;
            const int p_end = ((chunk + 1) * kv_len) / n_chunks;
            if (p_begin >= p_end)
            {
                for (int j = 0; j < G; ++j)
                {
                    const size_t slot = static_cast<size_t>(grp.q_begin + j) * kMTP0MaxSplitKVChunks + static_cast<size_t>(chunk);
                    scratch.partial_max[slot] = neg_inf;
                    scratch.partial_sum[slot] = 0.0f;
                }
                continue;
            }
            alignas(64) float m_arr[16];
            alignas(64) float l_arr[16];
            alignas(64) float acc[16][kMTP0MaxHeadDim];
            for (int j = 0; j < G; ++j)
            {
                m_arr[j] = neg_inf;
                l_arr[j] = 0.0f;
                std::memset(acc[j], 0, static_cast<size_t>(D) * sizeof(float));
            }
            alignas(64) float k_buf[kMTP0MaxHeadDim];
            alignas(64) float v_buf[kMTP0MaxHeadDim];
            for (int p = p_begin; p < p_end; ++p)
            {
                const size_t phys_p = static_cast<size_t>(view.physicalRow(p));
                const size_t off = head_major
                    ? ((static_cast<size_t>(grp.kh) * physical_rows_per_head + phys_p) * kv_stride)
                    : (phys_p * kv_stride + static_cast<size_t>(grp.kh) * static_cast<size_t>(D));
                const float *kp = is_fp16 ? k_buf : (k_base_f32 + off);
                const float *vp = is_fp16 ? v_buf : (v_base_f32 + off);
                if (is_fp16)
                {
                    decodeFP16HeadToFP32(k_base_f16 + off, D, k_buf, isa);
                    decodeFP16HeadToFP32(v_base_f16 + off, D, v_buf, isa);
                }
                for (int j = 0; j < G; ++j)
                {
                    const float *qp = q_base + static_cast<size_t>(local_q_head_start + grp.q_begin + j) * static_cast<size_t>(D);
                    const float sc = dotFP32HeadFast(qp, kp, D, isa) * scale;
                    const float prev_m = m_arr[j];
                    if (sc > prev_m)
                    {
                        const float alpha = (prev_m > neg_inf) ? cpu::simd_math::fastExpfScalar(prev_m - sc) : 0.0f;
                        m_arr[j] = sc;
                        l_arr[j] = l_arr[j] * alpha + 1.0f;
                        axpyScaleHead(acc[j], vp, alpha, 1.0f, D, isa);
                    }
                    else
                    {
                        const float w = cpu::simd_math::fastExpfScalar(sc - prev_m);
                        l_arr[j] += w;
                        axpyScaleHead(acc[j], vp, 1.0f, w, D, isa);
                    }
                }
            }
            for (int j = 0; j < G; ++j)
            {
                const size_t slot = static_cast<size_t>(grp.q_begin + j) * kMTP0MaxSplitKVChunks + static_cast<size_t>(chunk);
                scratch.partial_max[slot] = m_arr[j];
                scratch.partial_sum[slot] = l_arr[j];
                std::memcpy(scratch.partial_acc.data() + slot * static_cast<size_t>(D), acc[j], static_cast<size_t>(D) * sizeof(float));
            }
        }
        cpu::retainedTeamBarrier();

#pragma omp for schedule(static) nowait
        for (int q = 0; q < eval_q_heads; ++q)
        {
            float m_tot = neg_inf;
            for (int c = 0; c < n_chunks; ++c)
                m_tot = std::max(m_tot, scratch.partial_max[static_cast<size_t>(q) * kMTP0MaxSplitKVChunks + c]);
            alignas(64) float merged[kMTP0MaxHeadDim];
            std::memset(merged, 0, static_cast<size_t>(D) * sizeof(float));
            float l_tot = 0.0f;
            for (int c = 0; c < n_chunks; ++c)
            {
                const size_t slot = static_cast<size_t>(q) * kMTP0MaxSplitKVChunks + static_cast<size_t>(c);
                const float pc_sum = scratch.partial_sum[slot];
                if (pc_sum <= 0.0f)
                    continue;
                const float w = cpu::simd_math::fastExpfScalar(scratch.partial_max[slot] - m_tot);
                l_tot += pc_sum * w;
                axpyScaleHead(merged, scratch.partial_acc.data() + slot * static_cast<size_t>(D), 1.0f, w, D, isa);
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            const size_t head_off = static_cast<size_t>(local_q_head_start + q) * static_cast<size_t>(D);
            float *dst = out_base + head_off;
            for (int d = 0; d < D; ++d)
                dst[d] = merged[d] * inv_l;
            if (gate_base)
                applyCPUAttentionOutputGateRange(gate_base + head_off, dst, dst, static_cast<size_t>(D));
        }
        cpu::retainedTeamBarrier();
        return true;
    }

    template <typename BlockType>
    bool executeFastGQASplitKVQ16TypedInTeam(
        const float *q_base,
        const float *gate_base,
        float *out_base,
        int local_q_head_start,
        int eval_q_heads,
        const AttentionComputeStage::Params &attn,
        const Q16_1Tensor *k_q16,
        const Q16_1Tensor *v_q16,
        int kv_len,
        const attention::AttentionKVLogicalView &view,
        SplitKVScratch &scratch,
        ISALevel isa)
    {
        const int D = attn.head_dim;
        constexpr int BS = static_cast<int>(BlockType::BLOCK_SIZE);
        if (!k_q16 || !v_q16 || kv_len <= 0 || (D % BS) != 0)
            return false;
        const auto *k_blocks = static_cast<const BlockType *>(k_q16->raw_data());
        const auto *v_blocks = static_cast<const BlockType *>(v_q16->raw_data());
        if (!k_blocks || !v_blocks)
            return false;

        const int replicas = (attn.gqa_n_rep > 0) ? attn.gqa_n_rep : (attn.n_heads / attn.n_kv_heads);
        const int n_kv_heads = attn.n_kv_heads;
        const size_t blocks_per_head = static_cast<size_t>(D / BS);
        const size_t blocks_per_row = k_q16->blocks_per_row();
        const bool head_major = (blocks_per_row == blocks_per_head && n_kv_heads > 1);
        const size_t physical_rows_per_head = head_major
            ? (k_q16->rows() / static_cast<size_t>(n_kv_heads))
            : k_q16->rows();
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        struct GQAGroup { int q_begin = 0; int q_count = 0; int kh = 0; };
        std::array<GQAGroup, kMTP0MaxLocalQHeads> groups{};
        int n_groups = 0;
        for (int q = 0; q < eval_q_heads; ++q)
        {
            const int kh = (attn.gqa_n_rep > 0)
                ? ((attn.head_start + local_q_head_start + q) / replicas)
                : ((local_q_head_start + q) / replicas);
            if (kh < 0 || kh >= n_kv_heads)
                return false;
            if (n_groups > 0 && groups[n_groups - 1].kh == kh && groups[n_groups - 1].q_count < 16)
                ++groups[n_groups - 1].q_count;
            else
                groups[n_groups++] = {q, 1, kh};
        }

        const int nt = std::max(1, omp_get_num_threads());
        const int n_chunks = std::clamp(
            std::min(std::max(1, nt / std::max(1, n_groups)), (kv_len + 7) / 8),
            1, kMTP0MaxSplitKVChunks);
        const int total_tasks = n_groups * n_chunks;
        const float neg_inf = -std::numeric_limits<float>::infinity();

#pragma omp for schedule(static) nowait
        for (int task = 0; task < total_tasks; ++task)
        {
            const int g_idx = task / n_chunks;
            const int chunk = task % n_chunks;
            const auto &grp = groups[g_idx];
            const int G = grp.q_count;
            const int p_begin = (chunk * kv_len) / n_chunks;
            const int p_end = ((chunk + 1) * kv_len) / n_chunks;
            if (p_begin >= p_end)
            {
                for (int j = 0; j < G; ++j)
                {
                    const size_t slot = static_cast<size_t>(grp.q_begin + j) * kMTP0MaxSplitKVChunks + static_cast<size_t>(chunk);
                    scratch.partial_max[slot] = neg_inf;
                    scratch.partial_sum[slot] = 0.0f;
                }
                continue;
            }
            std::array<const float *, 16> q_ptrs{};
            for (int j = 0; j < G; ++j)
                q_ptrs[j] = q_base + static_cast<size_t>(local_q_head_start + grp.q_begin + j) * static_cast<size_t>(D);

            alignas(64) float m_arr[16];
            alignas(64) float l_arr[16];
            alignas(64) float acc[16][kMTP0MaxHeadDim];
            for (int j = 0; j < G; ++j)
            {
                m_arr[j] = neg_inf;
                l_arr[j] = 0.0f;
                std::memset(acc[j], 0, static_cast<size_t>(D) * sizeof(float));
            }
            alignas(64) float k_buf[kMTP0MaxHeadDim];
            alignas(64) float v_buf[kMTP0MaxHeadDim];
            alignas(64) float scores[16];

            for (int p = p_begin; p < p_end; ++p)
            {
                const size_t phys_p = static_cast<size_t>(view.physicalRow(p));
                const size_t blk_off = head_major
                    ? ((static_cast<size_t>(grp.kh) * physical_rows_per_head + phys_p) * blocks_per_row)
                    : (phys_p * blocks_per_row + static_cast<size_t>(grp.kh) * blocks_per_head);
                decodeQ16HeadBlocksToFP32<BlockType>(k_blocks + blk_off, D, k_buf, isa);
                int j = 0;
                for (; j + 4 <= G; j += 4)
                {
                    float s4[4];
                    dotFP32Head4WayFast(q_ptrs[j], q_ptrs[j + 1], q_ptrs[j + 2], q_ptrs[j + 3],
                                        k_buf, D, isa, s4);
                    scores[j + 0] = s4[0] * scale;
                    scores[j + 1] = s4[1] * scale;
                    scores[j + 2] = s4[2] * scale;
                    scores[j + 3] = s4[3] * scale;
                }
                for (; j < G; ++j)
                    scores[j] = dotFP32HeadFast(q_ptrs[j], k_buf, D, isa) * scale;

                decodeQ16HeadBlocksToFP32<BlockType>(v_blocks + blk_off, D, v_buf, isa);
                for (int h = 0; h < G; ++h)
                {
                    const float sc = scores[h];
                    const float prev_m = m_arr[h];
                    if (sc > prev_m)
                    {
                        const float alpha = (prev_m > neg_inf) ? cpu::simd_math::fastExpfScalar(prev_m - sc) : 0.0f;
                        m_arr[h] = sc;
                        l_arr[h] = l_arr[h] * alpha + 1.0f;
                        axpyScaleHead(acc[h], v_buf, alpha, 1.0f, D, isa);
                    }
                    else
                    {
                        const float w = cpu::simd_math::fastExpfScalar(sc - prev_m);
                        l_arr[h] += w;
                        axpyScaleHead(acc[h], v_buf, 1.0f, w, D, isa);
                    }
                }
            }
            for (int j = 0; j < G; ++j)
            {
                const size_t slot = static_cast<size_t>(grp.q_begin + j) * kMTP0MaxSplitKVChunks + static_cast<size_t>(chunk);
                scratch.partial_max[slot] = m_arr[j];
                scratch.partial_sum[slot] = l_arr[j];
                std::memcpy(scratch.partial_acc.data() + slot * static_cast<size_t>(D), acc[j], static_cast<size_t>(D) * sizeof(float));
            }
        }
        cpu::retainedTeamBarrier();

#pragma omp for schedule(static) nowait
        for (int q = 0; q < eval_q_heads; ++q)
        {
            float m_tot = neg_inf;
            for (int c = 0; c < n_chunks; ++c)
                m_tot = std::max(m_tot, scratch.partial_max[static_cast<size_t>(q) * kMTP0MaxSplitKVChunks + c]);
            alignas(64) float merged[kMTP0MaxHeadDim];
            std::memset(merged, 0, static_cast<size_t>(D) * sizeof(float));
            float l_tot = 0.0f;
            for (int c = 0; c < n_chunks; ++c)
            {
                const size_t slot = static_cast<size_t>(q) * kMTP0MaxSplitKVChunks + static_cast<size_t>(c);
                const float pc_sum = scratch.partial_sum[slot];
                if (pc_sum <= 0.0f)
                    continue;
                const float w = cpu::simd_math::fastExpfScalar(scratch.partial_max[slot] - m_tot);
                l_tot += pc_sum * w;
                axpyScaleHead(merged, scratch.partial_acc.data() + slot * static_cast<size_t>(D), 1.0f, w, D, isa);
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            const size_t head_off = static_cast<size_t>(local_q_head_start + q) * static_cast<size_t>(D);
            float *dst = out_base + head_off;
            for (int d = 0; d < D; ++d)
                dst[d] = merged[d] * inv_l;
            if (gate_base)
                applyCPUAttentionOutputGateRange(gate_base + head_off, dst, dst, static_cast<size_t>(D));
        }
        cpu::retainedTeamBarrier();
        return true;
    }

    bool executeFastGQASplitKVQ16InTeam(
        const float *q_base,
        const float *gate_base,
        float *out_base,
        int local_q_head_start,
        int eval_q_heads,
        const AttentionComputeStage::Params &attn,
        const ITensor *k_tensor,
        const ITensor *v_tensor,
        int kv_len,
        const attention::AttentionKVLogicalView &view,
        SplitKVScratch &scratch,
        ISALevel isa)
    {
        const auto *kq = dynamic_cast<const Q16_1Tensor *>(k_tensor);
        const auto *vq = dynamic_cast<const Q16_1Tensor *>(v_tensor);
        if (!kq || !vq || kq->q16_block_size() != vq->q16_block_size())
            return false;
        switch (kq->q16_block_size())
        {
        case Q16BlockSize::BLOCK_32:
            return executeFastGQASplitKVQ16TypedInTeam<Q16_1Block>(
                q_base, gate_base, out_base, local_q_head_start, eval_q_heads,
                attn, kq, vq, kv_len, view, scratch, isa);
        case Q16BlockSize::BLOCK_64:
            return executeFastGQASplitKVQ16TypedInTeam<Q16_1Block_64>(
                q_base, gate_base, out_base, local_q_head_start, eval_q_heads,
                attn, kq, vq, kv_len, view, scratch, isa);
        case Q16BlockSize::BLOCK_128:
            return executeFastGQASplitKVQ16TypedInTeam<Q16_1Block_128>(
                q_base, gate_base, out_base, local_q_head_start, eval_q_heads,
                attn, kq, vq, kv_len, view, scratch, isa);
        default:
            return false;
        }
    }

    // =========================================================================
    // Megakernel 1: RetainedCPUMTP0DraftStage (Complete MTP0 Draft Body)
    // =========================================================================

    enum class MTP0DraftSegment : std::uint8_t
    {
        Complete = 0,            ///< Singleton CPU without wo/ffn collectives: all 10 stages in 1 node.
        PreAttn = 1,             ///< InputMix + HC_Attn + QKV + QKNorm/RoPE + KVAppend + GQA Split-KV + Gate + Wo.
        FFN = 2,                 ///< HC_AttnWrite + HC_FFN + Router + Fused Routed+Shared MoE + SharedGate.
        HCHead = 3,              ///< HC_FFNWrite + HC_Head -> mtp0_final_norm.
        FFNPreMoEAR = 4,         ///< HC_AttnWrite + HC_FFN + Router + Shared + Routed MoE (before explicit moe_allreduce).
        HCHeadWithSharedGate = 5 ///< SharedExpertGate + HC_FFNWrite + HC_Head -> mtp0_final_norm (after moe_allreduce).
    };

    struct MTP0DraftDecl
    {
        MTP0DraftSegment segment = MTP0DraftSegment::Complete;
        MTP0InputMixDecl input_mix;
        MTP0HCRegionNodes hc_attn;
        FusedQKVGEMMStage::Params qkv;
        QGateSplitStage::Params split;
        std::optional<QKNormStage::Params> q_norm;
        std::optional<QKNormStage::Params> k_norm;
        RoPEStage::Params rope;
        KVCacheAppendStage::Params kv_append;
        AttentionComputeStage::Params attn;
        AttentionOutputGateStage::Params attn_gate;
        GEMMStage::Params wo;
        bool has_wo_allreduce = false;

        MTP0HCRegionNodes hc_ffn;
        MoERoutingStage::Params router;
        SharedExpertFFNStage::Params shared;
        MoEExpertComputeStage::Params routed;
        SharedExpertGateStage::Params shared_gate;
        bool has_ffn_allreduce = false;
        bool has_separate_moe_allreduce = false;
        bool has_separate_shared_allreduce = false;

        MTP0HCRegionNodes hc_head;
    };

    class RetainedCPUMTP0DraftStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        RetainedCPUMTP0DraftStage(MTP0DraftDecl decl,
                                  MTP0ContractedMetadata meta,
                                  ITPContext *tp_ctx)
            : IComputeStage(decl.qkv.device_id),
              decl_(std::move(decl)),
              meta_(std::move(meta)),
              tp_ctx_(tp_ctx),
              input_mix_(decl_.input_mix, tp_ctx),
              hc_attn_(decl_.qkv.device_id, decl_.hc_attn, tp_ctx),
              hc_ffn_(decl_.qkv.device_id, decl_.hc_ffn, tp_ctx),
              hc_head_(decl_.qkv.device_id, decl_.hc_head, tp_ctx),
              fallback_kv_append_(decl_.kv_append),
              fallback_attn_(decl_.attn)
        {
            requireMTP0(device().is_cpu(), "RetainedCPUMTP0DraftStage requires CPU device");

            const auto &qkv = decl_.qkv;
            qkv_projs_[0].bindFromRef(qkv.wq, qkv.prepared_store, *qkv.prepared_ref_q,
                                      qkv.n_q, qkv.k, qkv.original_output_slice_q);
            qkv_projs_[1].bindFromRef(qkv.wk, qkv.prepared_store, *qkv.prepared_ref_k,
                                      qkv.n_k, qkv.k, qkv.original_output_slice_k);
            qkv_projs_[2].bindFromRef(qkv.wv, qkv.prepared_store, *qkv.prepared_ref_v,
                                      qkv.n_v, qkv.k, qkv.original_output_slice_v);
            wo_proj_.bindFromGEMMParams(decl_.wo);

            const auto &sh = decl_.shared;
            shared_gate_.bindFromRef(sh.gate_w, sh.prepared_store, *sh.prepared_ref_gate, sh.intermediate, sh.d_model);
            shared_up_.bindFromRef(sh.up_w, sh.prepared_store, *sh.prepared_ref_up, sh.intermediate, sh.d_model);
            shared_down_.bindFromRef(sh.down_w, sh.prepared_store, *sh.prepared_ref_down, sh.d_model, sh.intermediate);

            // Pre-cast routed expert engines once at graph construction.
            const size_t nexp = static_cast<size_t>(decl_.routed.num_experts);
            routed_gate_native_.resize(nexp, nullptr);
            routed_up_native_.resize(nexp, nullptr);
            routed_down_native_.resize(nexp, nullptr);
            for (size_t e = 0; e < nexp; ++e)
            {
                routed_gate_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(decl_.routed.prepared_gate_gemm[e]);
                routed_up_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(decl_.routed.prepared_up_gemm[e]);
                routed_down_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(decl_.routed.prepared_down_gemm[e]);
            }

            // Determine TP sharding opportunities for replicated projections.
            const bool fast_ag = (tp_ctx_ != nullptr && tp_ctx_->hasFastInTeamShmemAllgather());
            if (fast_ag)
            {
                tp_degree_ = tp_ctx_->degree();
                tp_rank_ = tp_ctx_->myIndex();
                if (decl_.router.num_experts > 0 && (decl_.router.num_experts % tp_degree_) == 0)
                {
                    tp_sharded_router_ = true;
                    local_router_logits_.resize(static_cast<size_t>(decl_.router.num_experts / tp_degree_));
                }
                // Replicated Wo (no wo_allreduce): shard Wo output cols across TP ranks + 4 KB gather!
                if (!decl_.has_wo_allreduce && wo_proj_.isSingleQ8Native() &&
                    (decl_.wo.n % (64 * tp_degree_)) == 0)
                {
                    tp_sharded_wo_ = true;
                    local_wo_out_.resize(static_cast<size_t>(decl_.wo.n / tp_degree_));
                }
                // Replicated Q (no wo_allreduce): shard Q heads across TP ranks when fast GQA split-KV handles cache!
                const auto k_prec = decl_.kv_append.kv_cache->k_precision();
                const auto v_prec = decl_.kv_append.kv_cache->v_precision();
                if (!decl_.has_wo_allreduce &&
                    qkv_projs_[0].isSingleQ8Native() &&
                    canUseFastGQASplitKV(decl_.attn, k_prec, v_prec, activeISALevel()) &&
                    (decl_.split.n_heads % tp_degree_) == 0 &&
                    ((decl_.split.n_heads / tp_degree_) * 2 * decl_.split.head_dim % 64) == 0 &&
                    decl_.qkv.n_q == decl_.split.n_heads * 2 * decl_.split.head_dim)
                {
                    tp_sharded_replicated_q_ = true;
                    const int local_q_heads = decl_.split.n_heads / tp_degree_;
                    local_gated_attn_.resize(static_cast<size_t>(local_q_heads * decl_.split.head_dim));
                    if (qkv_projs_[1].isSingleQ8Native() && qkv_projs_[2].isSingleQ8Native() &&
                        qkv_projs_[1].native_engine->packedWeights().numerical_policy ==
                            qkv_projs_[0].native_engine->packedWeights().numerical_policy &&
                        qkv_projs_[2].native_engine->packedWeights().numerical_policy ==
                            qkv_projs_[0].native_engine->packedWeights().numerical_policy &&
                        (decl_.qkv.n_k % (64 * tp_degree_)) == 0 &&
                        (decl_.qkv.n_v % (64 * tp_degree_)) == 0)
                    {
                        tp_sharded_replicated_kv_ = true;
                        local_k_out_.resize(static_cast<size_t>(decl_.qkv.n_k / tp_degree_));
                        local_v_out_.resize(static_cast<size_t>(decl_.qkv.n_v / tp_degree_));
                    }
                }
                if (!decl_.has_separate_shared_allreduce &&
                    shared_gate_.isSingleQ8Native() && shared_up_.isSingleQ8Native() && shared_down_.isSingleQ8Native() &&
                    (sh.intermediate % (64 * tp_degree_)) == 0 &&
                    (sh.d_model % (64 * tp_degree_)) == 0)
                {
                    tp_sharded_shared_ = true;
                    local_sh_swiglu_.resize(static_cast<size_t>(sh.intermediate / tp_degree_));
                    local_sh_down_.resize(static_cast<size_t>(sh.d_model / tp_degree_));
                }
            }

            // Pre-allocate all persistent scratch (zero hot-path heap allocations).
            const int eff_rotary = (decl_.rope.partial_rotary_factor > 0.0f &&
                                    decl_.rope.partial_rotary_factor < 1.0f)
                ? static_cast<int>(std::round(decl_.rope.head_dim * decl_.rope.partial_rotary_factor))
                : decl_.rope.head_dim;
            rope_eff_rotary_ = eff_rotary;
            const auto angle_layout = primitives::rope_angle_layout(1, std::max(1, eff_rotary / 2));
            rope_angle_storage_.resize(angle_layout.bytes);

            mixed_q8_.resize(static_cast<size_t>((qkv.k + 31) / 32));
            wo_q8_.resize(static_cast<size_t>((decl_.wo.k + 31) / 32));
            router_logits_.resize(static_cast<size_t>(decl_.router.num_experts));
            router_q8_local_.resize(static_cast<size_t>((sh.d_model + 31) / 32));
            shared_in_q8_.resize(static_cast<size_t>((sh.d_model + 31) / 32));
            shared_swiglu_q8_.resize(static_cast<size_t>((sh.intermediate + 31) / 32));
            shared_gate_buf_.resize(static_cast<size_t>(sh.intermediate));
            shared_up_buf_.resize(static_cast<size_t>(sh.intermediate));
            shared_swiglu_fp32_.resize(static_cast<size_t>(sh.intermediate));

            const int max_eval_heads = tp_sharded_replicated_q_
                ? (decl_.split.n_heads / tp_degree_)
                : decl_.split.n_heads;
            split_kv_scratch_.ensure(max_eval_heads, decl_.attn.head_dim);

            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            if (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1)
            {
                const size_t kv_dim = decl_.kv_append.K->cols();
                const auto bs = optimal_q16_block_size(decl_.kv_append.head_dim);
                q16_k_scratch_ = std::make_unique<Q16_1Tensor>(std::vector<size_t>{1u, kv_dim}, bs);
                q16_v_scratch_ = std::make_unique<Q16_1Tensor>(std::vector<size_t>{1u, kv_dim}, bs);
            }

            routed_scratch_layout_ = MTP0FFNRoutedLayout::compute(
                static_cast<size_t>(decl_.routed.top_k),
                static_cast<size_t>(decl_.routed.expert_intermediate),
                static_cast<size_t>(decl_.routed.d_model));
            meta_.workspace_reqs.buffers.push_back(
                {kMTP0FFNRoutedScratch, routed_scratch_layout_.total_bytes, 64});

            required_partials_floats_ = std::max({
                input_mix_.maxPartialFloats(),
                hc_attn_.maxPartialFloats(),
                hc_ffn_.maxPartialFloats(),
                hc_head_.maxPartialFloats(),
                maxPartialFloatsForHandle(qkv_projs_[0]),
                maxPartialFloatsForHandle(qkv_projs_[1]),
                maxPartialFloatsForHandle(qkv_projs_[2]),
                maxPartialFloatsForHandle(wo_proj_),
                maxPartialFloatsForHandle(shared_gate_),
                maxPartialFloatsForHandle(shared_up_),
                maxPartialFloatsForHandle(shared_down_)});
            if (required_partials_floats_ > 0)
                meta_.workspace_reqs.merge(cpuProjectionPartialWorkspaceRequirements(required_partials_floats_));
            max_rounded_a_floats_ = static_cast<size_t>(std::max({
                input_mix_.maxFloatK(),
                hc_attn_.maxFloatK(),
                hc_ffn_.maxFloatK(),
                hc_head_.maxFloatK(),
                qkv.k, decl_.wo.k, sh.d_model, sh.intermediate}));
            meta_.workspace_reqs.buffers.push_back(
                {kMTP0RoundedA, max_rounded_a_floats_ * sizeof(float), 64});

            if (decl_.segment == MTP0DraftSegment::Complete ||
                decl_.segment == MTP0DraftSegment::FFN ||
                decl_.segment == MTP0DraftSegment::FFNPreMoEAR)
                rebuildCachedMoERowEntries(std::max(1, omp_get_max_threads()), activeISALevel());
        }

        ComputeStageType type() const override { return ComputeStageType::GEMM_FUSED_QKV; }
        std::string name() const override
        {
            switch (decl_.segment)
            {
            case MTP0DraftSegment::PreAttn: return "retained_cpu_mtp0_pre_attn_megakernel";
            case MTP0DraftSegment::FFN: return "retained_cpu_mtp0_ffn_megakernel";
            case MTP0DraftSegment::FFNPreMoEAR: return "retained_cpu_mtp0_ffn_pre_ar_megakernel";
            case MTP0DraftSegment::HCHead: return "retained_cpu_mtp0_hc_head_megakernel";
            case MTP0DraftSegment::HCHeadWithSharedGate: return "retained_cpu_mtp0_hc_head_gate_megakernel";
            default: return "retained_cpu_mtp0_draft_megakernel";
            }
        }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
        bool isCollectiveStage() const override { return false; }
        bool requiresAllreduce() const override { return false; }
        StageBufferContract bufferContract() const override { return meta_.contract; }
        StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }
        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override { return meta_.workspace_reqs; }
        void bindWorkspace(DeviceWorkspaceManager *ws) override
        {
            workspace_ = ws;
            team_resolved_valid_ = false;
            fallback_attn_.bindWorkspace(ws);
        }
        void unbindWorkspace() override
        {
            workspace_ = nullptr;
            team_resolved_valid_ = false;
            fallback_attn_.unbindWorkspace();
        }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool hasDynamicParams() const override
        {
            return decl_.segment == MTP0DraftSegment::Complete || decl_.segment == MTP0DraftSegment::PreAttn;
        }
        bool supportsDeviceResidentDynamicPositionReplay() const override { return hasDynamicParams(); }
        void updateDynamicParams(int pos_offset, int seq_len) override
        {
            decl_.rope.pos_offset = pos_offset;
            decl_.rope.seq_len = seq_len;
            decl_.rope.position_ids = nullptr;
            position_ids_cache_.clear();
            fallback_attn_.updateDynamicParams(pos_offset, seq_len);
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
                fallback_attn_.updateDynamicParams(decl_.rope.pos_offset, seq_len);
            }
            else
            {
                decl_.rope.position_ids = nullptr;
                decl_.rope.pos_offset = 0;
                fallback_attn_.updateDynamicParams(0, seq_len);
            }
        }
        void resetSessionState() override
        {
            IComputeStage::resetSessionState();
            team_resolved_valid_ = false;
            decl_.rope.pos_offset = 0;
            decl_.rope.position_ids = nullptr;
            position_ids_cache_.clear();
            fallback_attn_.resetSessionState();
        }
        void resetSessionStatePreservingCapturedReplay() override { resetSessionState(); }
        void resetSessionStatePreservingLazyInitialization() override { resetSessionState(); }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addOutput("mtp_final_norm", decl_.hc_head.read_op->output.tensor, 1, decl_.hc_head.read_op->hidden);
            return info;
        }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return CPURetainedTeamMode::CollectiveTeam;
        }

        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            const ISALevel cur_isa = activeISALevel();
            const int cur_threads = std::max(1, omp_get_max_threads());
            const bool cur_detail =
                PerfStatsCollector::isDomainEnabled("mk_sub") ||
                PerfStatsCollector::isDomainEnabled("stage_cpu_detail");
            if (team_resolved_valid_ && team_resolved_.isa == cur_isa &&
                team_resolved_max_threads_ == cur_threads)
            {
                team_resolved_.detail_timing = cur_detail;
                team_resolved_.rope_pos = decl_.rope.position_ids ? decl_.rope.position_ids[0] : decl_.rope.pos_offset;
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }

            auto &r = team_resolved_;
            r.partials = {};
            if (workspace_)
                r.partials = CPUInvocationWorkspace::available<float>(workspace_, kCPUProjectionPartials);
            if (r.partials.size() < required_partials_floats_)
            {
                const size_t need = std::max(required_partials_floats_, kMTP0DefaultPartialFloats);
                if (fallback_partials_.size() < need)
                    fallback_partials_.resize(need);
                r.partials = std::span<float>(fallback_partials_.data(), fallback_partials_.size());
            }
            r.rounded_a = nullptr;
            if (workspace_)
            {
                auto ws_ra = CPUInvocationWorkspace::available<float>(workspace_, kMTP0RoundedA);
                if (ws_ra.size() >= max_rounded_a_floats_)
                    r.rounded_a = ws_ra.data();
            }
            if (!r.rounded_a)
            {
                if (fallback_rounded_a_.size() < max_rounded_a_floats_)
                    fallback_rounded_a_.resize(max_rounded_a_floats_);
                r.rounded_a = fallback_rounded_a_.data();
            }

            r.mix_ptrs = input_mix_.resolvePointers();
            r.hc_attn_ptrs = hc_attn_.resolvePointers();
            r.hc_ffn_ptrs = hc_ffn_.resolvePointers();
            r.hc_head_ptrs = hc_head_.resolvePointers();

            r.attn_mixed_tensor = dynamic_cast<const TensorBase *>(decl_.qkv.input);
            r.attn_mixed_ptr = r.attn_mixed_tensor->data();
            r.q_raw_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_q);
            r.k_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_k);
            r.v_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_v);
            r.q_raw_ptr = r.q_raw_tensor->mutable_data();
            r.k_ptr = r.k_tensor->mutable_data();
            r.v_ptr = r.v_tensor->mutable_data();
            r.q_split_ptr = dynamic_cast<TensorBase *>(decl_.split.output_q)->mutable_data();
            r.gate_split_ptr = dynamic_cast<TensorBase *>(decl_.split.output_gate)->mutable_data();
            r.q_gamma_ptr = (decl_.q_norm && decl_.q_norm->gamma)
                ? dynamic_cast<const TensorBase *>(decl_.q_norm->gamma)->data()
                : nullptr;
            r.k_gamma_ptr = (decl_.k_norm && decl_.k_norm->gamma)
                ? dynamic_cast<const TensorBase *>(decl_.k_norm->gamma)->data()
                : nullptr;
            r.rope_pos = decl_.rope.position_ids ? decl_.rope.position_ids[0] : decl_.rope.pos_offset;

            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            r.kv_is_q16 = (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1);
            r.kv_is_aq8 = (k_prec == ActivationPrecision::AQ8);
            r.q16_k_raw = (r.kv_is_q16 && q16_k_scratch_) ? q16_k_scratch_->raw_mutable_data() : nullptr;
            r.q16_v_raw = (r.kv_is_q16 && q16_v_scratch_) ? q16_v_scratch_->raw_mutable_data() : nullptr;
            r.use_fast_split_kv = canUseFastGQASplitKV(decl_.attn, k_prec, v_prec, cur_isa);
            r.attn_out_ptr = dynamic_cast<TensorBase *>(decl_.attn.output)->mutable_data();
            r.wo_in_tensor = dynamic_cast<const TensorBase *>(decl_.wo.A);
            r.wo_c_tensor = dynamic_cast<TensorBase *>(decl_.wo.C);
            r.wo_dst = r.wo_c_tensor->mutable_data();

            // FFN / MoE pointers
            r.ffn_mixed_ptr = decl_.router.input->data();
            r.out_idx_ptr = decl_.router.output_indices->mutable_data();
            r.out_wt_ptr = decl_.router.output_weights->mutable_data();
            r.gate_type = decl_.router.gate_weights->native_type();
            if (r.gate_type == TensorType::FP16)
                r.router_gate_data = dynamic_cast<const FP16Tensor *>(decl_.router.gate_weights)->typed_data();
            else if (r.gate_type == TensorType::BF16)
                r.router_gate_data = dynamic_cast<const BF16Tensor *>(decl_.router.gate_weights)->typed_data();
            else
                r.router_gate_data = decl_.router.gate_weights->data();

            r.shared_out_ptr = decl_.shared.output->mutable_data();
            r.sh_gate_ptr = (decl_.shared.gate_scratch &&
                             decl_.shared.gate_scratch->numel() >= static_cast<size_t>(decl_.shared.intermediate))
                ? decl_.shared.gate_scratch->mutable_data()
                : shared_gate_buf_.data();
            r.sh_up_ptr = (decl_.shared.up_scratch &&
                           decl_.shared.up_scratch->numel() >= static_cast<size_t>(decl_.shared.intermediate))
                ? decl_.shared.up_scratch->mutable_data()
                : shared_up_buf_.data();
            r.shared_all_native =
                shared_gate_.isSingleQ8Native() && shared_up_.isSingleQ8Native() && shared_down_.isSingleQ8Native();
            r.shared_in_policy = r.shared_all_native
                ? shared_gate_.native_engine->packedWeights().numerical_policy
                : CPUProjectionNumericalPolicy::BackendNative;
            r.shared_gate_inp_ptr = decl_.shared_gate.gate_inp->data();
            r.routed_out_ptr = decl_.routed.output->mutable_data();
            r.combined_out_ptr = decl_.shared_gate.combined_output->mutable_data();

            std::byte *slab = nullptr;
            if (workspace_)
            {
                auto ws_slab = CPUInvocationWorkspace::available<std::byte>(workspace_, kMTP0FFNRoutedScratch);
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
                static_cast<size_t>(decl_.router.top_k + 1) *
                ((static_cast<size_t>(decl_.routed.expert_intermediate) + 31u) / 32u);
            r.routed_splitk_ptr = reinterpret_cast<float *>(slab + routed_scratch_layout_.splitk_offset);
            r.routed_splitk_cap = CPUNativeQuantisedGemmKernel::kStandaloneMoESplitKScratchFloats;

            if ((decl_.segment == MTP0DraftSegment::Complete ||
                 decl_.segment == MTP0DraftSegment::FFN ||
                 decl_.segment == MTP0DraftSegment::FFNPreMoEAR) &&
                (cached_moe_workers_ != cur_threads || cached_moe_isa_ != cur_isa))
                rebuildCachedMoERowEntries(cur_threads, cur_isa);

            r.fuse_shared_into_routed =
                !decl_.has_separate_moe_allreduce &&
                !decl_.has_separate_shared_allreduce &&
                r.shared_all_native &&
                decl_.shared.intermediate == decl_.routed.expert_intermediate &&
                (decl_.router.d_model % 64) == 0 &&
                (decl_.shared.intermediate % 64) == 0 &&
                static_cast<size_t>(decl_.router.top_k + 1) <= CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes &&
                CPUNativeQuantisedGemmKernel::supportsStandaloneMoEOneRowInTeam(
                    decl_.router.d_model, decl_.shared.intermediate, static_cast<size_t>(decl_.router.top_k + 1));

            r.isa = cur_isa;
            r.detail_timing = cur_detail;
            team_resolved_max_threads_ = cur_threads;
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
            const auto angles = primitives::carve_rope_angle_rows(
                std::span<std::byte>(rope_angle_storage_.data(), rope_angle_storage_.size()),
                1, std::max(1, rope_eff_rotary_ / 2));

            using Clock = std::chrono::steady_clock;
            std::array<Clock::time_point, 11> ts{};
            auto mark = [&](size_t idx) noexcept {
                if (r.detail_timing && omp_get_thread_num() == 0)
                    ts[idx] = Clock::now();
            };

            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);

            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                const bool run_pre_attn =
                    (decl_.segment == MTP0DraftSegment::Complete || decl_.segment == MTP0DraftSegment::PreAttn);
                const bool run_ffn =
                    (decl_.segment == MTP0DraftSegment::Complete ||
                     decl_.segment == MTP0DraftSegment::FFN ||
                     decl_.segment == MTP0DraftSegment::FFNPreMoEAR);
                const bool run_shared_gate_in_ffn =
                    (decl_.segment == MTP0DraftSegment::Complete || decl_.segment == MTP0DraftSegment::FFN);
                const bool run_hc_head =
                    (decl_.segment == MTP0DraftSegment::Complete ||
                     decl_.segment == MTP0DraftSegment::HCHead ||
                     decl_.segment == MTP0DraftSegment::HCHeadWithSharedGate);

                if (run_pre_attn)
                {
                mark(0);
                // ---------------------------------------------------------------
                // Stage 1: InputMix (`norm_hidden` + `norm_embedding` + `concat` + 4-row TP-sharded `mtp0_fc`)
                // ---------------------------------------------------------------
                if (!input_mix_.executeInTeam(r.mix_ptrs, r.partials, r.rounded_a, workspace_, r.isa, ok))
                    ok.store(false, std::memory_order_relaxed);
                mark(1);

                // Overlap RoPE angle precompute with HC attn prefix.
                if (ok.load(std::memory_order_relaxed) && r.rope_pos >= 0 &&
                    rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0)
                {
#pragma omp single nowait
                    {
                        primitives::prepare_rope_single_position_angles(
                            rope_eff_rotary_, r.rope_pos, decl_.rope.theta_base, angles);
                    }
                }

                // ---------------------------------------------------------------
                // Stage 2: Attention HC prefix -> `mixed[H]` (+ fused `mixed_q8_`)
                // ---------------------------------------------------------------
                CPUProjectionNumericalPolicy qkv_policy = CPUProjectionNumericalPolicy::BackendNative;
                bool qkv_policy_set = false;
                for (int i = 0; i < 3; ++i)
                {
                    if (!qkv_policy_set && qkv_projs_[i].isSingleQ8Native())
                    {
                        qkv_policy = qkv_projs_[i].native_engine->packedWeights().numerical_policy;
                        qkv_policy_set = true;
                    }
                }
                MTP0HCLocalPrefix::PostReadQuant attn_post_quant{};
                const bool fuse_attn_q8 = qkv_policy_set && (r.attn_mixed_ptr == r.hc_attn_ptrs.read_output);
                if (fuse_attn_q8)
                {
                    attn_post_quant.single_q8_dst = mixed_q8_.data();
                    attn_post_quant.single_q8_policy = qkv_policy;
                }
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!hc_attn_.executeInTeam(r.hc_attn_ptrs, r.partials, r.rounded_a, workspace_, r.isa,
                                                fuse_attn_q8 ? &attn_post_quant : nullptr))
                        ok.store(false, std::memory_order_relaxed);
                }
                mark(2);

                // ---------------------------------------------------------------
                // Stage 3: QKV Projections (TP-sharded Q when replicated + K/V)
                // ---------------------------------------------------------------
                const bool shard_q = tp_sharded_replicated_q_ && r.use_fast_split_kv;
                const int local_q_heads = shard_q ? (decl_.split.n_heads / tp_degree_) : decl_.split.n_heads;
                const int local_q_head_start = shard_q ? (tp_rank_ * local_q_heads) : 0;
                const int hd = decl_.split.head_dim;

                if (ok.load(std::memory_order_relaxed))
                {
                    if (shard_q)
                    {
                        if (!attn_post_quant.fused_completed)
                            quantizeRowToQ8InTeam(r.attn_mixed_ptr, mixed_q8_.data(), decl_.qkv.k, qkv_policy);
                        const int q_local_cols = local_q_heads * 2 * hd;
                        const int q_chunk_begin = (local_q_head_start * 2 * hd) / 64;
                        const int q_chunk_end = q_chunk_begin + q_local_cols / 64;
                        if (tp_sharded_replicated_kv_)
                        {
                            // ONE single K-tiled workshare for Q_local + K_local + V_local (zero extra barriers, 2x less K/V DRAM)!
                            const int local_nk = decl_.qkv.n_k / tp_degree_;
                            const int local_nv = decl_.qkv.n_v / tp_degree_;
                            const int k_cb = (tp_rank_ * local_nk) / 64;
                            const int v_cb = (tp_rank_ * local_nv) / 64;
                            const std::array<ChunkRangeProjDesc, 3> qkv_descs{{
                                {.packed = &qkv_projs_[0].native_engine->packedWeights(),
                                 .output_base = r.q_raw_ptr + static_cast<size_t>(local_q_head_start) * static_cast<size_t>(2 * hd),
                                 .chunk_begin = q_chunk_begin, .chunk_end = q_chunk_end,
                                 .total_n = decl_.qkv.n_q, .policy_n = qkv_projs_[0].policy_n},
                                {.packed = &qkv_projs_[1].native_engine->packedWeights(),
                                 .output_base = local_k_out_.data(),
                                 .chunk_begin = k_cb, .chunk_end = k_cb + local_nk / 64,
                                 .total_n = decl_.qkv.n_k, .policy_n = qkv_projs_[1].policy_n},
                                {.packed = &qkv_projs_[2].native_engine->packedWeights(),
                                 .output_base = local_v_out_.data(),
                                 .chunk_begin = v_cb, .chunk_end = v_cb + local_nv / 64,
                                 .total_n = decl_.qkv.n_v, .policy_n = qkv_projs_[2].policy_n},
                            }};
                            runNativeQuantisedChunkBundleKTiledInTeam(
                                mixed_q8_.data(), qkv_descs.data(), 3, r.partials, r.isa);
                            if (!collectiveAllgatherFloatsInTeam(
                                    tp_ctx_, local_k_out_.data(), r.k_ptr, static_cast<size_t>(local_nk), ok) ||
                                !collectiveAllgatherFloatsInTeam(
                                    tp_ctx_, local_v_out_.data(), r.v_ptr, static_cast<size_t>(local_nv), ok))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                        else
                        {
                            runNativeQuantisedChunkRangeInTeam(
                                qkv_projs_[0].native_engine->packedWeights(),
                                mixed_q8_.data(),
                                r.q_raw_ptr + static_cast<size_t>(local_q_head_start) * static_cast<size_t>(2 * hd),
                                q_chunk_begin, q_chunk_end, decl_.qkv.n_q, qkv_projs_[0].policy_n, r.partials, r.isa);

                            // Compute full K and V (tiny: 512+512 cols) so both ranks keep identical KV caches.
                            std::array<FusedGemvDesc, 2> kv_descs{};
                            int kv_cnt = 0;
                            std::array<bool, 2> kv_in_bundle{false, false};
                            for (int s = 0; s < 2; ++s)
                            {
                                const auto &h = qkv_projs_[s + 1];
                                if (h.isSingleQ8Native() &&
                                    h.native_engine->packedWeights().numerical_policy == qkv_policy)
                                {
                                    kv_in_bundle[s] = true;
                                    kv_descs[kv_cnt++] = FusedGemvDesc{
                                        .packed = &h.native_engine->packedWeights(),
                                        .output = (s == 0) ? r.k_ptr : r.v_ptr,
                                        .bias = nullptr,
                                        .N = h.n,
                                        .policy_n = h.policy_n};
                                }
                            }
                            if (kv_cnt > 0)
                                runNativeQuantisedBundleInTeam(mixed_q8_.data(), kv_descs.data(), kv_cnt, r.partials, r.isa);
                            for (int s = 0; s < 2; ++s)
                            {
                                if (kv_in_bundle[s])
                                    continue;
                                const auto &h = qkv_projs_[s + 1];
                                TensorBase *dst_t = (s == 0) ? r.k_tensor : r.v_tensor;
                                float *dst_p = (s == 0) ? r.k_ptr : r.v_ptr;
                                if (h.isSingleQ8Native())
                                {
                                    quantizeRowToQ8InTeam(r.attn_mixed_ptr, mixed_q8_.data(), h.k,
                                                          h.native_engine->packedWeights().numerical_policy);
                                    FusedGemvDesc d{.packed = &h.native_engine->packedWeights(), .output = dst_p, .bias = nullptr, .N = h.n, .policy_n = h.policy_n};
                                    runNativeQuantisedBundleInTeam(mixed_q8_.data(), &d, 1, r.partials, r.isa);
                                }
                                else if (!runFloatGemvInTeam(r.attn_mixed_tensor, r.attn_mixed_ptr, h, dst_t, dst_p, r.rounded_a, &float_status_, workspace_, r.isa))
                                {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                    else
                    {
                        std::array<FusedGemvDesc, 3> descs{};
                        std::array<bool, 3> in_bundle{false, false, false};
                        int cnt = 0;
                        float *dsts[3] = {r.q_raw_ptr, r.k_ptr, r.v_ptr};
                        TensorBase *dst_ts[3] = {r.q_raw_tensor, r.k_tensor, r.v_tensor};
                        for (int i = 0; i < 3; ++i)
                        {
                            if (qkv_projs_[i].isSingleQ8Native() &&
                                qkv_projs_[i].native_engine->packedWeights().numerical_policy == qkv_policy)
                            {
                                in_bundle[i] = true;
                                descs[cnt++] = FusedGemvDesc{
                                    .packed = &qkv_projs_[i].native_engine->packedWeights(),
                                    .output = dsts[i],
                                    .bias = nullptr,
                                    .N = qkv_projs_[i].n,
                                    .policy_n = qkv_projs_[i].policy_n};
                            }
                        }
                        if (cnt > 0)
                        {
                            if (!attn_post_quant.fused_completed)
                                quantizeRowToQ8InTeam(r.attn_mixed_ptr, mixed_q8_.data(), decl_.qkv.k, qkv_policy);
                            runNativeQuantisedBundleInTeam(mixed_q8_.data(), descs.data(), cnt, r.partials, r.isa);
                        }
                        for (int i = 0; i < 3; ++i)
                        {
                            if (in_bundle[i])
                                continue;
                            if (qkv_projs_[i].isSingleQ8Native())
                            {
                                quantizeRowToQ8InTeam(r.attn_mixed_ptr, mixed_q8_.data(), qkv_projs_[i].k,
                                                      qkv_projs_[i].native_engine->packedWeights().numerical_policy);
                                FusedGemvDesc d{.packed = &qkv_projs_[i].native_engine->packedWeights(), .output = dsts[i], .bias = nullptr, .N = qkv_projs_[i].n, .policy_n = qkv_projs_[i].policy_n};
                                runNativeQuantisedBundleInTeam(mixed_q8_.data(), &d, 1, r.partials, r.isa);
                            }
                            else if (!runFloatGemvInTeam(r.attn_mixed_tensor, r.attn_mixed_ptr, qkv_projs_[i],
                                                         dst_ts[i], dsts[i], r.rounded_a, &float_status_, workspace_, r.isa))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                    }
                }
                mark(3);

                // ---------------------------------------------------------------
                // Stage 4: Fused QGateSplit + Q_RMSNorm + K_RMSNorm + RoPE (ONE barrier!)
                // ---------------------------------------------------------------
                if (ok.load(std::memory_order_relaxed))
                {
                    const int nkh_norm = (decl_.k_norm && r.k_gamma_ptr) ? decl_.k_norm->n_heads : 0;
                    const int nkh_rope = (r.rope_pos >= 0 && !decl_.rope.skip_k) ? decl_.rope.n_kv_heads : 0;
                    const int nkh_total = std::max(nkh_norm, nkh_rope);
                    const int total_heads = local_q_heads + nkh_total;
                    const float q_eps = decl_.q_norm ? decl_.q_norm->eps : 1e-6f;
                    const float k_eps = decl_.k_norm ? decl_.k_norm->eps : 1e-6f;
                    const bool do_fused_rope =
                        r.rope_pos >= 0 &&
                        rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0 &&
                        decl_.rope.head_dim == hd &&
                        (!decl_.k_norm || decl_.k_norm->head_dim == hd);
                    const float *cos_ptr = do_fused_rope ? angles.cos_row(0) : nullptr;
                    const float *sin_ptr = do_fused_rope ? angles.sin_row(0) : nullptr;
                    const int half_rotary = rope_eff_rotary_ / 2;

#pragma omp for schedule(static) nowait
                    for (int h = 0; h < total_heads; ++h)
                    {
                        if (h < local_q_heads)
                        {
                            const int qh = local_q_head_start + h;
                            const float *src = r.q_raw_ptr + static_cast<size_t>(qh) * static_cast<size_t>(2 * hd);
                            float *q_dst = r.q_split_ptr + static_cast<size_t>(qh) * static_cast<size_t>(hd);
                            std::memcpy(r.gate_split_ptr + static_cast<size_t>(qh) * static_cast<size_t>(hd),
                                        src + hd, static_cast<size_t>(hd) * sizeof(float));
                            if (r.q_gamma_ptr)
                                primitives::rmsnorm_fused_vectorized_row(src, r.q_gamma_ptr, q_dst, static_cast<size_t>(hd), q_eps);
                            else
                                std::memcpy(q_dst, src, static_cast<size_t>(hd) * sizeof(float));
                            if (do_fused_rope)
                                primitives::rotate_rope_head_in_place(q_dst, cos_ptr, sin_ptr, half_rotary);
                        }
                        else
                        {
                            const int kh = h - local_q_heads;
                            const int k_hd = decl_.k_norm ? decl_.k_norm->head_dim : hd;
                            float *k_dst = r.k_ptr + static_cast<size_t>(kh) * static_cast<size_t>(k_hd);
                            if (kh < nkh_norm)
                                primitives::rmsnorm_fused_vectorized_row(k_dst, r.k_gamma_ptr, k_dst, static_cast<size_t>(k_hd), k_eps);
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

                // ---------------------------------------------------------------
                // Stage 5: KV Cache Append (zero extra forks!)
                // ---------------------------------------------------------------
                if (ok.load(std::memory_order_relaxed))
                {
                    if (r.kv_is_q16)
                    {
                        OMP_SINGLE([&]() {
                            if (!quantizeFP32ToQ16ScratchSerial(*q16_k_scratch_, r.q16_k_raw, r.k_ptr) ||
                                !quantizeFP32ToQ16ScratchSerial(*q16_v_scratch_, r.q16_v_raw, r.v_ptr) ||
                                !decl_.kv_append.kv_cache->append(
                                    decl_.kv_append.layer_idx, decl_.kv_append.seq_idx,
                                    q16_k_scratch_.get(), q16_v_scratch_.get(), 1))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        });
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
                        OMP_SINGLE([&]() {
                            if (!fallback_kv_append_.execute(ctx))
                                ok.store(false, std::memory_order_relaxed);
                        });
                    }
                }
                mark(4);

                // ---------------------------------------------------------------
                // Stage 6: Fast GQA-Grouped Split-KV Dense Attention + Fused Output Gate!
                // ---------------------------------------------------------------
                bool gate_already_fused = false;
                if (ok.load(std::memory_order_relaxed))
                {
                    if (r.use_fast_split_kv)
                    {
                        auto fetch_kv_view = [&]() {
                            team_kv_k_ = nullptr;
                            team_kv_v_ = nullptr;
                            team_kv_len_ = 0;
                            if (!decl_.attn.kv_cache->get_kv(decl_.attn.layer_idx, 0, &team_kv_k_, &team_kv_v_, &team_kv_len_) ||
                                !team_kv_k_ || !team_kv_v_ || team_kv_len_ <= 0)
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                            else
                            {
                                const auto st = decl_.attn.kv_cache->sequenceState(decl_.attn.layer_idx, 0);
                                team_kv_view_.logical_row_origin = st.implementation_head;
                                team_kv_view_.physical_row_capacity = decl_.attn.kv_cache->max_seq_len();
                            }
                        };
                        OMP_SINGLE(fetch_kv_view);
                        if (ok.load(std::memory_order_relaxed))
                        {
                            bool attn_ok = false;
                            const auto kp = decl_.attn.kv_cache->k_precision();
                            if (kp == ActivationPrecision::AQ8)
                            {
                                const auto *kaq8 = dynamic_cast<const AttentionKeyQ8Tensor *>(team_kv_k_);
                                const auto *vq8 = dynamic_cast<const Q8_1Tensor *>(team_kv_v_);
                                switch (decl_.attn.head_dim)
                                {
                                case 64:
                                    attn_ok = executeFastGQASplitKVAQ8InTeam<64>(
                                        r.q_split_ptr, r.gate_split_ptr, r.attn_out_ptr,
                                        local_q_head_start, local_q_heads, decl_.attn,
                                        kaq8, vq8, team_kv_len_, team_kv_view_, split_kv_scratch_, r.isa);
                                    break;
                                case 128:
                                    attn_ok = executeFastGQASplitKVAQ8InTeam<128>(
                                        r.q_split_ptr, r.gate_split_ptr, r.attn_out_ptr,
                                        local_q_head_start, local_q_heads, decl_.attn,
                                        kaq8, vq8, team_kv_len_, team_kv_view_, split_kv_scratch_, r.isa);
                                    break;
                                case 256:
                                    attn_ok = executeFastGQASplitKVAQ8InTeam<256>(
                                        r.q_split_ptr, r.gate_split_ptr, r.attn_out_ptr,
                                        local_q_head_start, local_q_heads, decl_.attn,
                                        kaq8, vq8, team_kv_len_, team_kv_view_, split_kv_scratch_, r.isa);
                                    break;
                                default:
                                    attn_ok = false;
                                    break;
                                }
                            }
                            else if (kp == ActivationPrecision::Q16_1)
                            {
                                attn_ok = executeFastGQASplitKVQ16InTeam(
                                    r.q_split_ptr, r.gate_split_ptr, r.attn_out_ptr,
                                    local_q_head_start, local_q_heads, decl_.attn,
                                    team_kv_k_, team_kv_v_, team_kv_len_, team_kv_view_, split_kv_scratch_, r.isa);
                            }
                            else
                            {
                                attn_ok = executeFastGQASplitKVFloatInTeam(
                                    r.q_split_ptr, r.gate_split_ptr, r.attn_out_ptr,
                                    local_q_head_start, local_q_heads, decl_.attn,
                                    team_kv_k_, team_kv_v_, team_kv_len_, team_kv_view_, split_kv_scratch_, r.isa);
                            }
                            if (!attn_ok)
                                ok.store(false, std::memory_order_relaxed);
                            else
                                gate_already_fused = true;
                        }
                    }
                    else
                    {
                        // General in-team fallback for Q16_1/TQ4/TQ8/BF16/kv_rotation/Scalar.
                        // AttentionComputeStage calls CPUFlashAttentionKernelT which uses OMP_WORKSHARE_REGION,
                        // wait: AttentionComputeStage itself updates member state on host, so serialize outer call.
                        OMP_SINGLE_SERIALIZED([&]() {
                            if (!fallback_attn_.execute(ctx))
                                ok.store(false, std::memory_order_relaxed);
                        });
                    }
                }
                mark(5);

                // ---------------------------------------------------------------
                // Stage 7: Output Gate (if not fused) + optional 8 KB Q-shard Gather + Wo + optional Wo AllReduce
                // ---------------------------------------------------------------
                if (ok.load(std::memory_order_relaxed))
                {
                    if (shard_q)
                    {
                        const size_t local_elems = static_cast<size_t>(local_q_heads * hd);
                        const float *my_gated = r.attn_out_ptr + static_cast<size_t>(local_q_head_start) * static_cast<size_t>(hd);
                        // Copy my gated slice to scratch (avoid overlapping send/recv in allgather).
                        if (omp_get_thread_num() == 0)
                            std::memcpy(local_gated_attn_.data(), my_gated, local_elems * sizeof(float));
                        cpu::retainedTeamBarrier();
                        if (!collectiveAllgatherFloatsInTeam(
                                tp_ctx_, local_gated_attn_.data(), r.attn_out_ptr, local_elems, ok))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    else if (!gate_already_fused)
                    {
                        const int gate_cols = decl_.attn_gate.feature_dim;
                        constexpr int kBlock = 64;
                        const int n_blocks = (gate_cols + kBlock - 1) / kBlock;
#pragma omp for schedule(static) nowait
                        for (int blk = 0; blk < n_blocks; ++blk)
                        {
                            const int off = blk * kBlock;
                            const size_t cnt = static_cast<size_t>(std::min(kBlock, gate_cols - off));
                            applyCPUAttentionOutputGateRange(
                                r.gate_split_ptr + off, r.attn_out_ptr + off, r.attn_out_ptr + off, cnt);
                        }
                        cpu::retainedTeamBarrier();
                    }

                    if (ok.load(std::memory_order_relaxed))
                    {
                        if (wo_proj_.isSingleQ8Native())
                        {
                            quantizeRowToQ8InTeam(
                                r.attn_out_ptr, wo_q8_.data(), wo_proj_.k,
                                wo_proj_.native_engine->packedWeights().numerical_policy);
                            if (tp_sharded_wo_)
                            {
                                const int local_wo_n = decl_.wo.n / tp_degree_;
                                const int local_chunks = local_wo_n / 64;
                                const int chunk_begin = tp_rank_ * local_chunks;
                                runNativeQuantisedChunkRangeInTeam(
                                    wo_proj_.native_engine->packedWeights(),
                                    wo_q8_.data(),
                                    local_wo_out_.data(),
                                    chunk_begin, chunk_begin + local_chunks,
                                    decl_.wo.n, wo_proj_.policy_n, r.partials, r.isa);
                                if (!collectiveAllgatherFloatsInTeam(
                                        tp_ctx_, local_wo_out_.data(), r.wo_dst,
                                        static_cast<size_t>(local_wo_n), ok))
                                {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                            }
                            else
                            {
                                FusedGemvDesc d{
                                    .packed = &wo_proj_.native_engine->packedWeights(),
                                    .output = r.wo_dst,
                                    .bias = nullptr,
                                    .N = wo_proj_.n,
                                    .policy_n = wo_proj_.policy_n};
                                runNativeQuantisedBundleInTeam(wo_q8_.data(), &d, 1, r.partials, r.isa);
                            }
                        }
                        else if (!runFloatGemvInTeam(
                                     r.wo_in_tensor, r.attn_out_ptr, wo_proj_,
                                     r.wo_c_tensor, r.wo_dst, r.rounded_a, &float_status_, workspace_, r.isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                }
                mark(6);
                } // end run_pre_attn

                if (run_ffn)
                {
                if (!run_pre_attn)
                    mark(6);
                // ---------------------------------------------------------------
                // Stage 8: HC Attn Write + FFN HC Prefix (+ fused router_q8_local_ & shared_in_q8_)
                // ---------------------------------------------------------------
                const int d_model = decl_.router.d_model;
                const int num_experts = decl_.router.num_experts;
                const int top_k = decl_.router.top_k;
                const int sh_inter = decl_.shared.intermediate;
                const bool parallel_router_q8 = (d_model % 64) == 0;
                const bool need_shared_in_q8 =
                    r.shared_all_native && (d_model % 64) == 0 &&
                    (r.shared_in_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert || !parallel_router_q8);

                MTP0HCLocalPrefix::PostReadQuant ffn_post_quant{};
                if (r.ffn_mixed_ptr == r.hc_ffn_ptrs.read_output)
                {
                    if (need_shared_in_q8)
                    {
                        ffn_post_quant.single_q8_dst = shared_in_q8_.data();
                        ffn_post_quant.single_q8_policy = r.shared_in_policy;
                    }
                    if (parallel_router_q8)
                        ffn_post_quant.router_q8_dst = router_q8_local_.data();
                }
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!hc_ffn_.executeInTeam(r.hc_ffn_ptrs, r.partials, r.rounded_a, workspace_, r.isa,
                                               (r.ffn_mixed_ptr == r.hc_ffn_ptrs.read_output) ? &ffn_post_quant : nullptr))
                        ok.store(false, std::memory_order_relaxed);
                }
                mark(7);

                // ---------------------------------------------------------------
                // Stage 9: TP-Sharded Router GEMV + Zero-Barrier Top-K + Fused Routed/Shared MoE + FFN AllReduce
                // ---------------------------------------------------------------
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!ffn_post_quant.fused_completed && (need_shared_in_q8 || parallel_router_q8))
                    {
                        const int pairs = d_model / 64;
#pragma omp for schedule(static) nowait
                        for (int p = 0; p < pairs; ++p)
                        {
                            const int start = p * 64;
                            if (need_shared_in_q8)
                            {
                                cpu::native_quantised::quantizeTwoActivationBlocks(
                                    r.ffn_mixed_ptr + start,
                                    shared_in_q8_[static_cast<size_t>(p * 2)],
                                    shared_in_q8_[static_cast<size_t>(p * 2 + 1)],
                                    r.shared_in_policy);
                            }
                            if (parallel_router_q8)
                            {
#if defined(__AVX512F__)
                                if (r.isa >= ISALevel::AVX512)
                                {
                                    cpu::gpu_aligned_expert_q8::quantizeTwoBlocks(
                                        r.ffn_mixed_ptr + start,
                                        router_q8_local_[static_cast<size_t>(p * 2)],
                                        router_q8_local_[static_cast<size_t>(p * 2 + 1)]);
                                }
                                else
#endif
                                {
                                    cpu::gpu_aligned_expert_q8::quantizeBlock(
                                        r.ffn_mixed_ptr + start, router_q8_local_[static_cast<size_t>(p * 2)], 32);
                                    cpu::gpu_aligned_expert_q8::quantizeBlock(
                                        r.ffn_mixed_ptr + start + 32, router_q8_local_[static_cast<size_t>(p * 2 + 1)], 32);
                                }
                            }
                        }
                    }

                    // Overlap shared_gate_inp dot with router GEMV (only when gate runs in this segment).
                    if (run_shared_gate_in_ffn)
                    {
#pragma omp single nowait
                        {
                            const float dot = primitives::vec_dot(r.shared_gate_inp_ptr, r.ffn_mixed_ptr, d_model);
                            team_shared_gate_scalar_ = 1.0f / (1.0f + std::exp(-dot));
                        }
                    }

                    const int local_router_experts = tp_sharded_router_ ? (num_experts / tp_degree_) : num_experts;
                    const int expert_base = tp_sharded_router_ ? (tp_rank_ * local_router_experts) : 0;
                    float *const logits_dst = tp_sharded_router_ ? local_router_logits_.data() : router_logits_.data();
                    alignas(64) float local_a[kMTP0MaxPrivateActFloats];

                    if (r.gate_type == TensorType::FP16)
                    {
                        const float *act_ptr = r.rounded_a;
                        if (d_model <= kMTP0MaxPrivateActFloats)
                        {
                            staggeredRoundRowToFP16RNEPrivate(r.ffn_mixed_ptr, local_a, d_model, r.isa);
                            act_ptr = local_a;
                        }
                        else
                        {
                            roundRowToFP16RNEInTeam(r.ffn_mixed_ptr, r.rounded_a, d_model, r.isa);
                        }
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (r.isa >= ISALevel::AVX512 && (d_model % 256) == 0 && (local_router_experts % 4) == 0)
                        {
                            const int n_quads = local_router_experts / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int e0 = expert_base + q * 4;
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::FP16, false, false>(
                                    act_ptr, r.router_gate_data,
                                    static_cast<std::size_t>(e0) * static_cast<std::size_t>(d_model),
                                    d_model, logits_dst + q * 4);
                            }
                            cpu::retainedTeamBarrier();
                        }
                        else
#endif
#if defined(__AVX2__)
                        if (r.isa >= ISALevel::AVX2 && (d_model % 256) == 0 && (local_router_experts % 4) == 0)
                        {
                            const int n_quads = local_router_experts / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int e0 = expert_base + q * 4;
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::FP16, false, false>(
                                    act_ptr, r.router_gate_data,
                                    static_cast<std::size_t>(e0) * static_cast<std::size_t>(d_model),
                                    d_model, logits_dst + q * 4);
                            }
                            cpu::retainedTeamBarrier();
                        }
                        else
#endif
                        {
#pragma omp for schedule(static) nowait
                            for (int le = 0; le < local_router_experts; ++le)
                            {
                                const int e = expert_base + le;
                                logits_dst[le] = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                                    act_ptr, r.router_gate_data,
                                    static_cast<std::size_t>(e) * static_cast<std::size_t>(d_model), d_model, r.isa);
                            }
                            cpu::retainedTeamBarrier();
                        }
                    }
                    else if (r.gate_type == TensorType::BF16)
                    {
                        const float *act_ptr = r.ffn_mixed_ptr;
                        if (d_model <= kMTP0MaxPrivateActFloats)
                        {
                            staggeredCopyFloatsPrivate(r.ffn_mixed_ptr, local_a, d_model);
                            act_ptr = local_a;
                        }
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (r.isa >= ISALevel::AVX512 && (d_model % 256) == 0 && (local_router_experts % 4) == 0)
                        {
                            const int n_quads = local_router_experts / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int e0 = expert_base + q * 4;
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::BF16, false, false>(
                                    act_ptr, r.router_gate_data,
                                    static_cast<std::size_t>(e0) * static_cast<std::size_t>(d_model),
                                    d_model, logits_dst + q * 4);
                            }
                            cpu::retainedTeamBarrier();
                        }
                        else
#endif
#if defined(__AVX2__)
                        if (r.isa >= ISALevel::AVX2 && (d_model % 256) == 0 && (local_router_experts % 4) == 0)
                        {
                            const int n_quads = local_router_experts / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int e0 = expert_base + q * 4;
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::BF16, false, false>(
                                    act_ptr, r.router_gate_data,
                                    static_cast<std::size_t>(e0) * static_cast<std::size_t>(d_model),
                                    d_model, logits_dst + q * 4);
                            }
                            cpu::retainedTeamBarrier();
                        }
                        else
#endif
                        {
#pragma omp for schedule(static) nowait
                            for (int le = 0; le < local_router_experts; ++le)
                            {
                                const int e = expert_base + le;
                                logits_dst[le] = gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                                    act_ptr, r.router_gate_data,
                                    static_cast<std::size_t>(e) * static_cast<std::size_t>(d_model), d_model, r.isa);
                            }
                            cpu::retainedTeamBarrier();
                        }
                    }
                    else
                    {
                        const float *act_ptr = r.ffn_mixed_ptr;
                        if (d_model <= kMTP0MaxPrivateActFloats)
                        {
                            staggeredCopyFloatsPrivate(r.ffn_mixed_ptr, local_a, d_model);
                            act_ptr = local_a;
                        }
                        const float *w_fp32 = static_cast<const float *>(r.router_gate_data);
                        if ((local_router_experts % 4) == 0)
                        {
                            const int n_quads = local_router_experts / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int e0 = expert_base + q * 4;
                                alignas(16) float tmp4[4];
                                primitives::vec_dot_four_rows(
                                    act_ptr, w_fp32 + static_cast<size_t>(e0) * static_cast<size_t>(d_model),
                                    d_model, static_cast<size_t>(d_model), tmp4, 1u);
                                std::memcpy(logits_dst + q * 4, tmp4, 4u * sizeof(float));
                            }
                            cpu::retainedTeamBarrier();
                        }
                        else
                        {
#pragma omp for schedule(static) nowait
                            for (int le = 0; le < local_router_experts; ++le)
                            {
                                const int e = expert_base + le;
                                logits_dst[le] = primitives::vec_dot(
                                    w_fp32 + static_cast<size_t>(e) * static_cast<size_t>(d_model), act_ptr, d_model);
                            }
                            cpu::retainedTeamBarrier();
                        }
                    }

                    if (tp_sharded_router_)
                    {
                        (void)collectiveAllgatherFloatsInTeam(
                            tp_ctx_, local_router_logits_.data(), router_logits_.data(),
                            static_cast<size_t>(local_router_experts), ok);
                    }

                    // Zero-barrier deterministic thread-local softmax + top-k + MoE plan!
                    CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan local_routed_plan(
                        CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::UninitTag{});
                    std::array<int, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> local_experts{};
                    std::array<float, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> local_weights{};
                    const int cur_workers = std::max(1, omp_get_num_threads());
                    constexpr int kMaxLocalExperts = 512;

                    if (ok.load(std::memory_order_relaxed))
                    {
                        if (parallel_router_q8 && cached_moe_valid_ &&
                            cached_moe_workers_ == cur_workers && cached_moe_isa_ == r.isa &&
                            num_experts <= kMaxLocalExperts &&
                            top_k <= static_cast<int>(CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes))
                        {
                            alignas(64) float probs[kMaxLocalExperts];
                            std::memcpy(probs, router_logits_.data(), static_cast<size_t>(num_experts) * sizeof(float));
                            primitives::softmax_row_fp32(probs, num_experts);
                            int top_count = 0;
                            float min_val = -std::numeric_limits<float>::infinity();
                            int min_id = 0;
                            for (int e = 0; e < num_experts; ++e)
                            {
                                const float v = probs[e];
                                if (top_count == top_k && (v < min_val || (v == min_val && e > min_id)))
                                    continue;
                                int pos = (top_count < top_k) ? top_count++ : (top_k - 1);
                                while (pos > 0)
                                {
                                    const int pe = local_experts[static_cast<size_t>(pos - 1)];
                                    const float pv = probs[pe];
                                    if (v > pv || (v == pv && e < pe))
                                    {
                                        local_experts[static_cast<size_t>(pos)] = pe;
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
                                    min_id = local_experts[static_cast<size_t>(top_k - 1)];
                                    min_val = probs[min_id];
                                }
                            }
                            float topk_sum = 0.0f;
                            for (int k = 0; k < top_k; ++k)
                                topk_sum += probs[local_experts[static_cast<size_t>(k)]];
                            const bool is_master = (omp_get_thread_num() == 0);
                            for (int k = 0; k < top_k; ++k)
                            {
                                const int eid = local_experts[static_cast<size_t>(k)];
                                const float w = decl_.router.norm_topk_prob ? (probs[eid] / topk_sum) : probs[eid];
                                local_weights[static_cast<size_t>(k)] = w;
                                if (is_master)
                                {
                                    r.out_idx_ptr[k] = static_cast<float>(eid);
                                    r.out_wt_ptr[k] = w;
                                }
                            }

                            const int inter = decl_.routed.expert_intermediate;
                            const size_t act_blocks_per_route = static_cast<size_t>(inter) / Q8_1Block::BLOCK_SIZE;
                            bool all_ok = true;
                            for (int ri = 0; ri < top_k; ++ri)
                            {
                                const size_t eid = static_cast<size_t>(local_experts[static_cast<size_t>(ri)]);
                                if (!cached_gate_entries_[eid].weights || !cached_up_entries_[eid].weights ||
                                    !cached_down_entries_[eid].weights)
                                {
                                    all_ok = false;
                                    break;
                                }
                                auto &ge = local_routed_plan.gate_plans[static_cast<size_t>(2 * ri)];
                                auto &ue = local_routed_plan.gate_plans[static_cast<size_t>(2 * ri + 1)];
                                auto &de = local_routed_plan.down_plans[static_cast<size_t>(ri)];
                                ge = cached_gate_entries_[eid];
                                ge.input = router_q8_local_.data();
                                ge.output = r.routed_gate_ptr + static_cast<size_t>(ri) * static_cast<size_t>(inter);
                                ue = cached_up_entries_[eid];
                                ue.input = router_q8_local_.data();
                                ue.output = r.routed_up_ptr + static_cast<size_t>(ri) * static_cast<size_t>(inter);
                                de = cached_down_entries_[eid];
                                de.input = r.routed_swiglu_q8_ptr + static_cast<size_t>(ri) * act_blocks_per_route;
                                de.output = r.routed_down_ptr + static_cast<size_t>(ri) * static_cast<size_t>(d_model);
                            }
                            size_t planned_routes = static_cast<size_t>(top_k);
                            if (all_ok && r.fuse_shared_into_routed)
                            {
                                const Q8_1Block *sh_q8 =
                                    (r.shared_in_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                        ? router_q8_local_.data()
                                        : shared_in_q8_.data();
                                const size_t sr = static_cast<size_t>(top_k);
                                auto &ge = local_routed_plan.gate_plans[2 * sr];
                                auto &ue = local_routed_plan.gate_plans[2 * sr + 1];
                                auto &de = local_routed_plan.down_plans[sr];
                                ge = cached_sh_gate_entry_;
                                ge.input = sh_q8;
                                ge.output = r.sh_gate_ptr;
                                ue = cached_sh_up_entry_;
                                ue.input = sh_q8;
                                ue.output = r.sh_up_ptr;
                                de = cached_sh_down_entry_;
                                de.input = r.routed_swiglu_q8_ptr + sr * act_blocks_per_route;
                                de.output = r.shared_out_ptr;
                                planned_routes = sr + 1u;
                            }
                            if (!all_ok ||
                                !CPUNativeQuantisedGemmKernel::finalizeStandaloneMoEOneRowPlan(
                                    local_routed_plan, planned_routes, d_model, inter,
                                    cur_workers, r.isa, r.routed_splitk_cap))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                        else
                        {
                            // Non-cached thread count fallback (rare, e.g. dynamic OMP_NUM_THREADS change).
                            auto fallback_route_plan = [&]() {
                                const int inter = decl_.routed.expert_intermediate;
                                const int kb = (d_model + 31) / 32;
                                for (int b = 0; b < kb; ++b)
                                    cpu::gpu_aligned_expert_q8::quantizeBlock(
                                        r.ffn_mixed_ptr + b * 32, router_q8_local_[static_cast<size_t>(b)],
                                        std::min(32, d_model - b * 32));
                                primitives::softmax_row_fp32(router_logits_.data(), num_experts);
                                std::vector<int> idxs(static_cast<size_t>(num_experts));
                                std::iota(idxs.begin(), idxs.end(), 0);
                                std::partial_sort(idxs.begin(), idxs.begin() + top_k, idxs.end(),
                                    [&](int a, int b) {
                                        return (router_logits_[a] > router_logits_[b]) ||
                                               (router_logits_[a] == router_logits_[b] && a < b);
                                    });
                                float topk_sum = 0.0f;
                                for (int k = 0; k < top_k; ++k)
                                    topk_sum += router_logits_[idxs[k]];
                                for (int k = 0; k < top_k; ++k)
                                {
                                    const int eid = idxs[k];
                                    const float w = decl_.router.norm_topk_prob ? (router_logits_[eid] / topk_sum) : router_logits_[eid];
                                    team_selected_experts_[k] = eid;
                                    team_selected_weights_[k] = w;
                                    r.out_idx_ptr[k] = static_cast<float>(eid);
                                    r.out_wt_ptr[k] = w;
                                }
                                using Proj = CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc;
                                std::array<Proj, 2 * CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> gu{};
                                std::array<Proj, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> dn{};
                                const size_t act_blocks = static_cast<size_t>(inter) / Q8_1Block::BLOCK_SIZE;
                                for (int ri = 0; ri < top_k; ++ri)
                                {
                                    const size_t eid = static_cast<size_t>(team_selected_experts_[ri]);
                                    gu[2 * ri] = Proj{.kernel = routed_gate_native_[eid], .input_q8 = router_q8_local_.data(), .output = r.routed_gate_ptr + ri * inter, .bias = nullptr, .rows = 1, .n = inter, .ldc = inter};
                                    gu[2 * ri + 1] = Proj{.kernel = routed_up_native_[eid], .input_q8 = router_q8_local_.data(), .output = r.routed_up_ptr + ri * inter, .bias = nullptr, .rows = 1, .n = inter, .ldc = inter};
                                    dn[ri] = Proj{.kernel = routed_down_native_[eid], .input_q8 = r.routed_swiglu_q8_ptr + ri * act_blocks, .output = r.routed_down_ptr + ri * d_model, .bias = nullptr, .rows = 1, .n = d_model, .ldc = d_model};
                                }
                                size_t planned = static_cast<size_t>(top_k);
                                if (r.fuse_shared_into_routed)
                                {
                                    const Q8_1Block *sh_q8 = (r.shared_in_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                        ? router_q8_local_.data() : shared_in_q8_.data();
                                    const size_t sr = static_cast<size_t>(top_k);
                                    gu[2 * sr] = Proj{.kernel = shared_gate_.native_engine, .input_q8 = sh_q8, .output = r.sh_gate_ptr, .bias = nullptr, .rows = 1, .n = inter, .ldc = inter};
                                    gu[2 * sr + 1] = Proj{.kernel = shared_up_.native_engine, .input_q8 = sh_q8, .output = r.sh_up_ptr, .bias = nullptr, .rows = 1, .n = inter, .ldc = inter};
                                    dn[sr] = Proj{.kernel = shared_down_.native_engine, .input_q8 = r.routed_swiglu_q8_ptr + sr * act_blocks, .output = r.shared_out_ptr, .bias = nullptr, .rows = 1, .n = d_model, .ldc = d_model};
                                    planned = sr + 1u;
                                }
                                if (!CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowPlan(
                                        team_routed_plan_, std::span(gu).first(2u * planned),
                                        std::span(dn).first(planned), d_model, inter,
                                        cur_workers, r.isa, r.routed_splitk_cap))
                                {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                            };
                            OMP_SINGLE(fallback_route_plan);
                            local_routed_plan = team_routed_plan_;
                            local_weights = team_selected_weights_;
                        }
                    }

                    // Separate Shared Expert FFN if not fused into routed plan (TP-sharded + K-tiled when replicated!).
                    if (ok.load(std::memory_order_relaxed) && !r.fuse_shared_into_routed)
                    {
                        if (r.shared_all_native)
                        {
                            const Q8_1Block *sh_q8 =
                                (r.shared_in_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert && parallel_router_q8)
                                    ? router_q8_local_.data()
                                    : shared_in_q8_.data();
                            if (!need_shared_in_q8 && r.shared_in_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                quantizeRowToQ8InTeam(r.ffn_mixed_ptr, shared_in_q8_.data(), d_model, r.shared_in_policy);
                                sh_q8 = shared_in_q8_.data();
                            }
                            const auto down_pol = shared_down_.native_engine->packedWeights().numerical_policy;
                            if (tp_sharded_shared_)
                            {
                                const int local_inter = sh_inter / tp_degree_;
                                const int inter_cb = (tp_rank_ * local_inter) / 64;
                                const int inter_chunks = local_inter / 64;
                                const std::array<ChunkRangeProjDesc, 2> gu_descs{{
                                    {.packed = &shared_gate_.native_engine->packedWeights(),
                                     .output_base = r.sh_gate_ptr + static_cast<size_t>(tp_rank_) * static_cast<size_t>(local_inter),
                                     .chunk_begin = inter_cb, .chunk_end = inter_cb + inter_chunks,
                                     .total_n = sh_inter, .policy_n = shared_gate_.policy_n},
                                    {.packed = &shared_up_.native_engine->packedWeights(),
                                     .output_base = r.sh_up_ptr + static_cast<size_t>(tp_rank_) * static_cast<size_t>(local_inter),
                                     .chunk_begin = inter_cb, .chunk_end = inter_cb + inter_chunks,
                                     .total_n = sh_inter, .policy_n = shared_up_.policy_n},
                                }};
                                runNativeQuantisedChunkBundleKTiledInTeam(sh_q8, gu_descs.data(), 2, r.partials, r.isa);
#pragma omp for schedule(static) nowait
                                for (int c = 0; c < inter_chunks; ++c)
                                {
                                    const int g_off = tp_rank_ * local_inter + c * 64;
                                    const int l_off = c * 64;
                                    if (down_pol == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                        primitives::compute_swiglu_gpu_aligned_expert_serial(
                                            r.sh_gate_ptr + g_off, r.sh_up_ptr + g_off, local_sh_swiglu_.data() + l_off, 64);
                                    else
                                        primitives::compute_swiglu_serial(
                                            r.sh_gate_ptr + g_off, r.sh_up_ptr + g_off, local_sh_swiglu_.data() + l_off, 64);
                                }
                                cpu::retainedTeamBarrier();
                                if (!collectiveAllgatherFloatsInTeam(
                                        tp_ctx_, local_sh_swiglu_.data(), shared_swiglu_fp32_.data(),
                                        static_cast<size_t>(local_inter), ok))
                                {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                                if (ok.load(std::memory_order_relaxed))
                                {
                                    quantizeRowToQ8InTeam(shared_swiglu_fp32_.data(), shared_swiglu_q8_.data(), sh_inter, down_pol);
                                    const int local_d = d_model / tp_degree_;
                                    const int d_cb = (tp_rank_ * local_d) / 64;
                                    runNativeQuantisedChunkRangeInTeam(
                                        shared_down_.native_engine->packedWeights(),
                                        shared_swiglu_q8_.data(),
                                        local_sh_down_.data(),
                                        d_cb, d_cb + local_d / 64, d_model, shared_down_.policy_n, r.partials, r.isa);
                                    if (!collectiveAllgatherFloatsInTeam(
                                            tp_ctx_, local_sh_down_.data(), r.shared_out_ptr,
                                            static_cast<size_t>(local_d), ok))
                                    {
                                        ok.store(false, std::memory_order_relaxed);
                                    }
                                }
                            }
                            else
                            {
                                std::array<FusedGemvDesc, 2> gu_descs{{
                                    {.packed = &shared_gate_.native_engine->packedWeights(), .output = r.sh_gate_ptr, .bias = nullptr, .N = sh_inter, .policy_n = shared_gate_.policy_n},
                                    {.packed = &shared_up_.native_engine->packedWeights(), .output = r.sh_up_ptr, .bias = nullptr, .N = sh_inter, .policy_n = shared_up_.policy_n},
                                }};
                                runNativeQuantisedBundleInTeam(sh_q8, gu_descs.data(), 2, r.partials, r.isa);
                                const int sh_chunks = (sh_inter + 63) / 64;
#pragma omp for schedule(static) nowait
                                for (int c = 0; c < sh_chunks; ++c)
                                {
                                    const int off = c * 64;
                                    const int len = std::min(64, sh_inter - off);
                                    alignas(64) float sw[64];
                                    if (down_pol == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                        primitives::compute_swiglu_gpu_aligned_expert_serial(r.sh_gate_ptr + off, r.sh_up_ptr + off, sw, len);
                                    else
                                        primitives::compute_swiglu_serial(r.sh_gate_ptr + off, r.sh_up_ptr + off, sw, len);
                                    for (int b = 0; b < (len + 31) / 32; ++b)
                                        cpu::native_quantised::quantizeActivationBlock(
                                            sw + b * 32, shared_swiglu_q8_[static_cast<size_t>(c * 2 + b)],
                                            std::min(32, len - b * 32), down_pol);
                                }
                                cpu::retainedTeamBarrier();
                                FusedGemvDesc d_desc{.packed = &shared_down_.native_engine->packedWeights(), .output = r.shared_out_ptr, .bias = nullptr, .N = d_model, .policy_n = shared_down_.policy_n};
                                runNativeQuantisedBundleInTeam(shared_swiglu_q8_.data(), &d_desc, 1, r.partials, r.isa);
                            }
                        }
                        else
                        {
                            if (!runFloatGemvInTeam(decl_.shared.input, r.ffn_mixed_ptr, shared_gate_, decl_.shared.gate_scratch, r.sh_gate_ptr, r.rounded_a, &float_status_, workspace_, r.isa) ||
                                !runFloatGemvInTeam(decl_.shared.input, r.ffn_mixed_ptr, shared_up_, decl_.shared.up_scratch, r.sh_up_ptr, r.rounded_a, &float_status_, workspace_, r.isa))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                            else
                            {
                                const int sh_chunks = (sh_inter + 63) / 64;
#pragma omp for schedule(static) nowait
                                for (int c = 0; c < sh_chunks; ++c)
                                {
                                    const int off = c * 64;
                                    const int len = std::min(64, sh_inter - off);
                                    primitives::compute_swiglu_serial(
                                        r.sh_gate_ptr + off, r.sh_up_ptr + off, shared_swiglu_fp32_.data() + off, len);
                                }
                                cpu::retainedTeamBarrier();
                                if (!runFloatGemvInTeam(decl_.shared.gate_scratch, shared_swiglu_fp32_.data(), shared_down_,
                                                        decl_.shared.output, r.shared_out_ptr, r.rounded_a, &float_status_, workspace_, r.isa))
                                    ok.store(false, std::memory_order_relaxed);
                            }
                        }
                    }

                    // Execute fused Routed (+ Shared) MoE in-team!
                    if (ok.load(std::memory_order_relaxed))
                    {
                        if (!CPUNativeQuantisedGemmKernel::executePreparedStandaloneMoEOneRowInTeam(
                                local_routed_plan,
                                std::span<Q8_1Block>(r.routed_swiglu_q8_ptr, r.routed_swiglu_q8_count),
                                r.routed_splitk_ptr, r.routed_splitk_cap))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    mark(8);

                    // Accumulate weighted routed outputs + SharedExpertGate + FFN AllReduce!
                    if (ok.load(std::memory_order_relaxed))
                    {
                        constexpr int kStrip = 64;
                        const int n_strips = (d_model + kStrip - 1) / kStrip;
#pragma omp for schedule(static) nowait
                        for (int s = 0; s < n_strips; ++s)
                        {
                            const int off = s * kStrip;
                            const int len = std::min(kStrip, d_model - off);
                            const float *route_ptrs[16];
                            for (int ri = 0; ri < top_k; ++ri)
                            {
                                route_ptrs[ri] = r.routed_down_ptr +
                                                 static_cast<size_t>(ri) * static_cast<size_t>(d_model) + off;
                            }
                            cpu::qwen4exp_moe::fusedWeightedRouteFoldAndSharedGateSlice(
                                route_ptrs, local_weights.data(), top_k,
                                r.routed_out_ptr + off,
                                run_shared_gate_in_ffn ? (r.shared_out_ptr + off) : nullptr,
                                run_shared_gate_in_ffn ? (r.combined_out_ptr + off) : nullptr,
                                team_shared_gate_scalar_, len, r.isa);
                        }
                        cpu::retainedTeamBarrier();
                    }
                }
                mark(9);
                } // end run_ffn

                if (run_hc_head)
                {
                if (!run_ffn)
                    mark(9);
                // ---------------------------------------------------------------
                // Stage 10: [Optional post-AR SharedExpertGate] + HC FFN Write + Terminal HC Head Collapse
                // ---------------------------------------------------------------
                if (ok.load(std::memory_order_relaxed) &&
                    decl_.segment == MTP0DraftSegment::HCHeadWithSharedGate)
                {
                    // Zero-barrier private gate scalar (~0.25 us on every thread) + parallel apply!
                    const int d_model = decl_.router.d_model;
                    const float dot = primitives::vec_dot(r.shared_gate_inp_ptr, r.ffn_mixed_ptr, d_model);
                    const float gate_s = 1.0f / (1.0f + std::exp(-dot));
                    constexpr int kStrip = 64;
                    const int n_strips = (d_model + kStrip - 1) / kStrip;
#pragma omp for schedule(static) nowait
                    for (int s = 0; s < n_strips; ++s)
                    {
                        const int off = s * kStrip;
                        const int len = std::min(kStrip, d_model - off);
                        applySharedGateAddSlice(
                            r.shared_out_ptr + off, r.routed_out_ptr + off, r.combined_out_ptr + off,
                            gate_s, len, r.isa);
                    }
                    cpu::retainedTeamBarrier();
                }
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!hc_head_.executeInTeam(r.hc_head_ptrs, r.partials, r.rounded_a, workspace_, r.isa, nullptr))
                        ok.store(false, std::memory_order_relaxed);
                }
                mark(10);
                } // end run_hc_head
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
                    if (decl_.segment == MTP0DraftSegment::Complete || decl_.segment == MTP0DraftSegment::PreAttn)
                    {
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_1_input_mix_fc", ns(0, 1), "decode", "cpu");
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_2_hc_attn", ns(1, 2), "decode", "cpu");
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_3_qkv", ns(2, 3), "decode", "cpu");
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_4_norm_rope_kv", ns(3, 4), "decode", "cpu");
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_5_dense_attn", ns(4, 5), "decode", "cpu");
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_6_gate_wo", ns(5, 6), "decode", "cpu");
                    }
                    if (decl_.segment == MTP0DraftSegment::Complete ||
                        decl_.segment == MTP0DraftSegment::FFN ||
                        decl_.segment == MTP0DraftSegment::FFNPreMoEAR)
                    {
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_7_hc_ffn", ns(6, 7), "decode", "cpu");
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_8_router_moe", ns(7, 8), "decode", "cpu");
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_9_accum_gate", ns(8, 9), "decode", "cpu");
                    }
                    if (decl_.segment == MTP0DraftSegment::Complete ||
                        decl_.segment == MTP0DraftSegment::HCHead ||
                        decl_.segment == MTP0DraftSegment::HCHeadWithSharedGate)
                    {
                        PerfStatsCollector::recordTimingNs("mk_sub", "mtp0_10_hc_head", ns(9, 10), "decode", "cpu");
                    }
                }
            }
            return ok.load(std::memory_order_relaxed);
        }

    private:
        void rebuildCachedMoERowEntries(int workers, ISALevel isa)
        {
            const int nexp = decl_.routed.num_experts;
            const int inter = decl_.routed.expert_intermediate;
            const int dm = decl_.routed.d_model;
            cached_gate_entries_.assign(static_cast<size_t>(nexp), {});
            cached_up_entries_.assign(static_cast<size_t>(nexp), {});
            cached_down_entries_.assign(static_cast<size_t>(nexp), {});
            bool all_ok = true;
            for (int e = 0; e < nexp; ++e)
            {
                if (!routed_gate_native_[e] || !routed_up_native_[e] || !routed_down_native_[e] ||
                    !CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_gate_entries_[e], routed_gate_native_[e], inter, dm, workers, isa) ||
                    !CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_up_entries_[e], routed_up_native_[e], inter, dm, workers, isa) ||
                    !CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                        cached_down_entries_[e], routed_down_native_[e], dm, inter, workers, isa))
                {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok && shared_gate_.isSingleQ8Native() && shared_up_.isSingleQ8Native() &&
                shared_down_.isSingleQ8Native() && decl_.shared.intermediate == inter)
            {
                (void)CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                    cached_sh_gate_entry_, shared_gate_.native_engine, inter, dm, workers, isa);
                (void)CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                    cached_sh_up_entry_, shared_up_.native_engine, inter, dm, workers, isa);
                (void)CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
                    cached_sh_down_entry_, shared_down_.native_engine, dm, inter, workers, isa);
            }
            cached_moe_workers_ = workers;
            cached_moe_isa_ = isa;
            cached_moe_valid_ = all_ok;
        }

        struct TeamResolvedState
        {
            std::span<float> partials{};
            float *rounded_a = nullptr;
            MTP0InputMixExecutor::ResolvedPointers mix_ptrs{};
            MTP0HCLocalPrefix::ResolvedPointers hc_attn_ptrs{};
            MTP0HCLocalPrefix::ResolvedPointers hc_ffn_ptrs{};
            MTP0HCLocalPrefix::ResolvedPointers hc_head_ptrs{};
            const TensorBase *attn_mixed_tensor = nullptr;
            const float *attn_mixed_ptr = nullptr;
            TensorBase *q_raw_tensor = nullptr;
            TensorBase *k_tensor = nullptr;
            TensorBase *v_tensor = nullptr;
            float *q_raw_ptr = nullptr;
            float *k_ptr = nullptr;
            float *v_ptr = nullptr;
            float *q_split_ptr = nullptr;
            float *gate_split_ptr = nullptr;
            const float *q_gamma_ptr = nullptr;
            const float *k_gamma_ptr = nullptr;
            int rope_pos = 0;
            bool kv_is_q16 = false;
            bool kv_is_aq8 = false;
            void *q16_k_raw = nullptr;
            void *q16_v_raw = nullptr;
            bool use_fast_split_kv = false;
            float *attn_out_ptr = nullptr;
            const TensorBase *wo_in_tensor = nullptr;
            TensorBase *wo_c_tensor = nullptr;
            float *wo_dst = nullptr;
            const float *ffn_mixed_ptr = nullptr;
            float *out_idx_ptr = nullptr;
            float *out_wt_ptr = nullptr;
            TensorType gate_type = TensorType::FP32;
            const void *router_gate_data = nullptr;
            float *shared_out_ptr = nullptr;
            float *sh_gate_ptr = nullptr;
            float *sh_up_ptr = nullptr;
            bool shared_all_native = false;
            CPUProjectionNumericalPolicy shared_in_policy = CPUProjectionNumericalPolicy::BackendNative;
            const float *shared_gate_inp_ptr = nullptr;
            float *routed_out_ptr = nullptr;
            float *combined_out_ptr = nullptr;
            float *routed_gate_ptr = nullptr;
            float *routed_up_ptr = nullptr;
            float *routed_down_ptr = nullptr;
            Q8_1Block *routed_swiglu_q8_ptr = nullptr;
            size_t routed_swiglu_q8_count = 0;
            float *routed_splitk_ptr = nullptr;
            size_t routed_splitk_cap = 0;
            bool fuse_shared_into_routed = false;
            ISALevel isa = ISALevel::Scalar;
            bool detail_timing = false;
        };

        MTP0DraftDecl decl_;
        MTP0ContractedMetadata meta_;
        ITPContext *tp_ctx_ = nullptr;
        DeviceWorkspaceManager *workspace_ = nullptr;

        MTP0InputMixExecutor input_mix_;
        MTP0HCLocalPrefix hc_attn_;
        MTP0HCLocalPrefix hc_ffn_;
        MTP0HCLocalPrefix hc_head_;
        KVCacheAppendStage fallback_kv_append_;
        AttentionComputeStage fallback_attn_;

        std::array<MTP0ProjectionHandle, 3> qkv_projs_{};
        MTP0ProjectionHandle wo_proj_{};
        MTP0ProjectionHandle shared_gate_{};
        MTP0ProjectionHandle shared_up_{};
        MTP0ProjectionHandle shared_down_{};
        std::vector<CPUNativeQuantisedGemmKernel *> routed_gate_native_;
        std::vector<CPUNativeQuantisedGemmKernel *> routed_up_native_;
        std::vector<CPUNativeQuantisedGemmKernel *> routed_down_native_;

        int tp_degree_ = 1;
        int tp_rank_ = 0;
        bool tp_sharded_router_ = false;
        bool tp_sharded_wo_ = false;
        bool tp_sharded_replicated_q_ = false;
        bool tp_sharded_replicated_kv_ = false;
        bool tp_sharded_shared_ = false;

        int rope_eff_rotary_ = 0;
        AlignedVector<std::byte> rope_angle_storage_;
        std::vector<int> position_ids_cache_;

        AlignedVector<Q8_1Block> mixed_q8_;
        AlignedVector<Q8_1Block> wo_q8_;
        AlignedVector<float> local_gated_attn_;
        AlignedVector<float> local_k_out_;
        AlignedVector<float> local_v_out_;
        AlignedVector<float> local_wo_out_;
        AlignedVector<float> local_router_logits_;
        AlignedVector<float> local_sh_swiglu_;
        AlignedVector<float> local_sh_down_;
        AlignedVector<float> router_logits_;
        AlignedVector<Q8_1Block> router_q8_local_;
        AlignedVector<Q8_1Block> shared_in_q8_;
        AlignedVector<Q8_1Block> shared_swiglu_q8_;
        AlignedVector<float> shared_gate_buf_;
        AlignedVector<float> shared_up_buf_;
        AlignedVector<float> shared_swiglu_fp32_;
        SplitKVScratch split_kv_scratch_;

        std::unique_ptr<Q16_1Tensor> q16_k_scratch_;
        std::unique_ptr<Q16_1Tensor> q16_v_scratch_;
        MTP0FFNRoutedLayout routed_scratch_layout_{};
        size_t required_partials_floats_ = 0;
        size_t max_rounded_a_floats_ = 0;
        AlignedVector<float> fallback_partials_;
        AlignedVector<float> fallback_rounded_a_;
        AlignedVector<std::byte> fallback_routed_scratch_;

        std::vector<CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::RowEntry> cached_gate_entries_;
        std::vector<CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::RowEntry> cached_up_entries_;
        std::vector<CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::RowEntry> cached_down_entries_;
        CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::RowEntry cached_sh_gate_entry_{};
        CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::RowEntry cached_sh_up_entry_{};
        CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::RowEntry cached_sh_down_entry_{};
        int cached_moe_workers_ = 0;
        ISALevel cached_moe_isa_ = ISALevel::Scalar;
        bool cached_moe_valid_ = false;

        TeamResolvedState team_resolved_{};
        bool team_resolved_valid_ = false;
        int team_resolved_max_threads_ = 0;
        std::atomic<bool> team_ok_{true};
        float float_status_ = 1.0f;
        float team_shared_gate_scalar_ = 0.5f;
        ITensor *team_kv_k_ = nullptr;
        ITensor *team_kv_v_ = nullptr;
        int team_kv_len_ = 0;
        attention::AttentionKVLogicalView team_kv_view_{};
        CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan team_routed_plan_{};
        std::array<int, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> team_selected_experts_{};
        std::array<float, CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::kMaxRoutes> team_selected_weights_{};
    };

    // =========================================================================
    // Megakernel 2: RetainedCPUMTP0ShiftedKVStage (`kv_cache_only, seq_len==1`)
    // =========================================================================

    struct MTP0ShiftedKVDecl
    {
        MTP0InputMixDecl input_mix;
        MTP0HCRegionNodes hc_attn;
        FusedQKVGEMMStage::Params kv;
        std::optional<QKNormStage::Params> k_norm;
        std::optional<RoPEStage::Params> rope;
        KVCacheAppendStage::Params kv_append;
    };

    class RetainedCPUMTP0ShiftedKVStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        RetainedCPUMTP0ShiftedKVStage(MTP0ShiftedKVDecl decl,
                                      MTP0ContractedMetadata meta,
                                      ITPContext *tp_ctx,
                                      bool replicated_kv_weights)
            : IComputeStage(decl.kv.device_id),
              decl_(std::move(decl)),
              meta_(std::move(meta)),
              tp_ctx_(tp_ctx),
              input_mix_(decl_.input_mix, tp_ctx),
              hc_attn_(decl_.kv.device_id, decl_.hc_attn, tp_ctx),
              fallback_kv_append_(decl_.kv_append)
        {
            requireMTP0(device().is_cpu(), "RetainedCPUMTP0ShiftedKVStage requires CPU device");
            kv_projs_[0].bindFromRef(decl_.kv.wk, decl_.kv.prepared_store, *decl_.kv.prepared_ref_k,
                                     decl_.kv.n_k, decl_.kv.k, decl_.kv.original_output_slice_k);
            kv_projs_[1].bindFromRef(decl_.kv.wv, decl_.kv.prepared_store, *decl_.kv.prepared_ref_v,
                                     decl_.kv.n_v, decl_.kv.k, decl_.kv.original_output_slice_v);
            if (replicated_kv_weights && tp_ctx_ && tp_ctx_->hasFastInTeamShmemAllgather())
            {
                tp_degree_ = tp_ctx_->degree();
                tp_rank_ = tp_ctx_->myIndex();
                if (kv_projs_[0].isSingleQ8Native() && kv_projs_[1].isSingleQ8Native() &&
                    kv_projs_[0].native_engine->packedWeights().numerical_policy ==
                        kv_projs_[1].native_engine->packedWeights().numerical_policy &&
                    (decl_.kv.n_k % (64 * tp_degree_)) == 0 &&
                    (decl_.kv.n_v % (64 * tp_degree_)) == 0)
                {
                    tp_sharded_kv_ = true;
                    local_k_out_.resize(static_cast<size_t>(decl_.kv.n_k / tp_degree_));
                    local_v_out_.resize(static_cast<size_t>(decl_.kv.n_v / tp_degree_));
                }
            }

            if (decl_.rope)
            {
                const int eff_rotary = (decl_.rope->partial_rotary_factor > 0.0f &&
                                        decl_.rope->partial_rotary_factor < 1.0f)
                    ? static_cast<int>(std::round(decl_.rope->head_dim * decl_.rope->partial_rotary_factor))
                    : decl_.rope->head_dim;
                rope_eff_rotary_ = eff_rotary;
                const auto angle_layout = primitives::rope_angle_layout(1, std::max(1, eff_rotary / 2));
                rope_angle_storage_.resize(angle_layout.bytes);
            }
            mixed_q8_.resize(static_cast<size_t>((decl_.kv.k + 31) / 32));

            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            if (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1)
            {
                const size_t kv_dim = decl_.kv_append.K->cols();
                const auto bs = optimal_q16_block_size(decl_.kv_append.head_dim);
                q16_k_scratch_ = std::make_unique<Q16_1Tensor>(std::vector<size_t>{1u, kv_dim}, bs);
                q16_v_scratch_ = std::make_unique<Q16_1Tensor>(std::vector<size_t>{1u, kv_dim}, bs);
            }

            required_partials_floats_ = std::max({
                input_mix_.maxPartialFloats(),
                hc_attn_.maxPartialFloats(),
                maxPartialFloatsForHandle(kv_projs_[0]),
                maxPartialFloatsForHandle(kv_projs_[1])});
            if (required_partials_floats_ > 0)
                meta_.workspace_reqs.merge(cpuProjectionPartialWorkspaceRequirements(required_partials_floats_));
            max_rounded_a_floats_ = static_cast<size_t>(std::max({
                input_mix_.maxFloatK(), hc_attn_.maxFloatK(), decl_.kv.k}));
            meta_.workspace_reqs.buffers.push_back(
                {kMTP0RoundedA, max_rounded_a_floats_ * sizeof(float), 64});
        }

        ComputeStageType type() const override { return ComputeStageType::KV_CACHE_APPEND; }
        std::string name() const override { return "retained_cpu_mtp0_shifted_kv_megakernel"; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
        StageBufferContract bufferContract() const override { return meta_.contract; }
        StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }
        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override { return meta_.workspace_reqs; }
        void bindWorkspace(DeviceWorkspaceManager *ws) override { workspace_ = ws; team_resolved_valid_ = false; }
        void unbindWorkspace() override { workspace_ = nullptr; team_resolved_valid_ = false; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool hasDynamicParams() const override { return true; }
        bool supportsDeviceResidentDynamicPositionReplay() const override { return true; }
        void updateDynamicParams(int pos_offset, int seq_len) override
        {
            if (decl_.rope)
            {
                decl_.rope->pos_offset = pos_offset;
                decl_.rope->seq_len = seq_len;
                decl_.rope->position_ids = nullptr;
            }
            position_ids_cache_.clear();
        }
        void updateDynamicPositionIds(const int *position_ids, int seq_len) override
        {
            position_ids_cache_.clear();
            if (decl_.rope)
            {
                decl_.rope->seq_len = seq_len;
                if (position_ids && seq_len > 0)
                {
                    position_ids_cache_.assign(position_ids, position_ids + seq_len);
                    decl_.rope->position_ids = position_ids_cache_.data();
                    decl_.rope->pos_offset = position_ids_cache_.front();
                }
                else
                {
                    decl_.rope->position_ids = nullptr;
                    decl_.rope->pos_offset = 0;
                }
            }
        }
        void resetSessionState() override
        {
            IComputeStage::resetSessionState();
            team_resolved_valid_ = false;
            if (decl_.rope)
            {
                decl_.rope->pos_offset = 0;
                decl_.rope->position_ids = nullptr;
            }
            position_ids_cache_.clear();
        }
        void resetSessionStatePreservingCapturedReplay() override { resetSessionState(); }
        void resetSessionStatePreservingLazyInitialization() override { resetSessionState(); }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addOutput("mtp0_shifted_k", decl_.kv.output_k, 1, decl_.kv.n_k);
            info.addOutput("mtp0_shifted_v", decl_.kv.output_v, 1, decl_.kv.n_v);
            return info;
        }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return CPURetainedTeamMode::CollectiveTeam;
        }

        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            const ISALevel cur_isa = activeISALevel();
            const int cur_threads = std::max(1, omp_get_max_threads());
            const bool cur_detail =
                PerfStatsCollector::isDomainEnabled("mk_sub") ||
                PerfStatsCollector::isDomainEnabled("stage_cpu_detail");
            if (team_resolved_valid_ && team_resolved_.isa == cur_isa &&
                team_resolved_max_threads_ == cur_threads)
            {
                team_resolved_.detail_timing = cur_detail;
                team_resolved_.rope_pos = decl_.rope
                    ? (decl_.rope->position_ids ? decl_.rope->position_ids[0] : decl_.rope->pos_offset)
                    : -1;
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }

            auto &r = team_resolved_;
            r.partials = {};
            if (workspace_)
                r.partials = CPUInvocationWorkspace::available<float>(workspace_, kCPUProjectionPartials);
            if (r.partials.size() < required_partials_floats_)
            {
                const size_t need = std::max(required_partials_floats_, kMTP0DefaultPartialFloats);
                if (fallback_partials_.size() < need)
                    fallback_partials_.resize(need);
                r.partials = std::span<float>(fallback_partials_.data(), fallback_partials_.size());
            }
            r.rounded_a = nullptr;
            if (workspace_)
            {
                auto ws_ra = CPUInvocationWorkspace::available<float>(workspace_, kMTP0RoundedA);
                if (ws_ra.size() >= max_rounded_a_floats_)
                    r.rounded_a = ws_ra.data();
            }
            if (!r.rounded_a)
            {
                if (fallback_rounded_a_.size() < max_rounded_a_floats_)
                    fallback_rounded_a_.resize(max_rounded_a_floats_);
                r.rounded_a = fallback_rounded_a_.data();
            }

            r.mix_ptrs = input_mix_.resolvePointers();
            r.hc_attn_ptrs = hc_attn_.resolvePointers();
            r.mixed_tensor = dynamic_cast<const TensorBase *>(decl_.kv.input);
            r.mixed_ptr = r.mixed_tensor->data();
            r.k_tensor = dynamic_cast<TensorBase *>(decl_.kv.output_k);
            r.v_tensor = dynamic_cast<TensorBase *>(decl_.kv.output_v);
            r.k_ptr = r.k_tensor->mutable_data();
            r.v_ptr = r.v_tensor->mutable_data();
            r.k_gamma_ptr = (decl_.k_norm && decl_.k_norm->gamma)
                ? dynamic_cast<const TensorBase *>(decl_.k_norm->gamma)->data()
                : nullptr;
            r.rope_pos = decl_.rope
                ? (decl_.rope->position_ids ? decl_.rope->position_ids[0] : decl_.rope->pos_offset)
                : -1;
            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            r.kv_is_q16 = (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1);
            r.kv_is_aq8 = (k_prec == ActivationPrecision::AQ8);
            r.q16_k_raw = (r.kv_is_q16 && q16_k_scratch_) ? q16_k_scratch_->raw_mutable_data() : nullptr;
            r.q16_v_raw = (r.kv_is_q16 && q16_v_scratch_) ? q16_v_scratch_->raw_mutable_data() : nullptr;
            r.isa = cur_isa;
            r.detail_timing = cur_detail;
            team_resolved_max_threads_ = cur_threads;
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
            const auto angles = decl_.rope
                ? primitives::carve_rope_angle_rows(
                      std::span<std::byte>(rope_angle_storage_.data(), rope_angle_storage_.size()),
                      1, std::max(1, rope_eff_rotary_ / 2))
                : primitives::RoPEAngleRows{};

            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);

            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                if (!input_mix_.executeInTeam(r.mix_ptrs, r.partials, r.rounded_a, workspace_, r.isa, ok))
                    ok.store(false, std::memory_order_relaxed);

                if (ok.load(std::memory_order_relaxed) && decl_.rope && r.rope_pos >= 0 &&
                    rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0)
                {
#pragma omp single nowait
                    {
                        primitives::prepare_rope_single_position_angles(
                            rope_eff_rotary_, r.rope_pos, decl_.rope->theta_base, angles);
                    }
                }

                CPUProjectionNumericalPolicy kv_policy = CPUProjectionNumericalPolicy::BackendNative;
                bool kv_policy_set = false;
                for (int i = 0; i < 2; ++i)
                {
                    if (!kv_policy_set && kv_projs_[i].isSingleQ8Native())
                    {
                        kv_policy = kv_projs_[i].native_engine->packedWeights().numerical_policy;
                        kv_policy_set = true;
                    }
                }
                MTP0HCLocalPrefix::PostReadQuant post_quant{};
                const bool fuse_q8 = kv_policy_set && (r.mixed_ptr == r.hc_attn_ptrs.read_output);
                if (fuse_q8)
                {
                    post_quant.single_q8_dst = mixed_q8_.data();
                    post_quant.single_q8_policy = kv_policy;
                }
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!hc_attn_.executeInTeam(r.hc_attn_ptrs, r.partials, r.rounded_a, workspace_, r.isa,
                                                fuse_q8 ? &post_quant : nullptr))
                        ok.store(false, std::memory_order_relaxed);
                }

                if (ok.load(std::memory_order_relaxed))
                {
                    if (tp_sharded_kv_)
                    {
                        if (!post_quant.fused_completed)
                            quantizeRowToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), decl_.kv.k, kv_policy);
                        const int local_nk = decl_.kv.n_k / tp_degree_;
                        const int local_nv = decl_.kv.n_v / tp_degree_;
                        const int k_cb = (tp_rank_ * local_nk) / 64;
                        const int v_cb = (tp_rank_ * local_nv) / 64;
                        const std::array<ChunkRangeProjDesc, 2> kv_descs{{
                            {.packed = &kv_projs_[0].native_engine->packedWeights(),
                             .output_base = local_k_out_.data(),
                             .chunk_begin = k_cb, .chunk_end = k_cb + local_nk / 64,
                             .total_n = decl_.kv.n_k, .policy_n = kv_projs_[0].policy_n},
                            {.packed = &kv_projs_[1].native_engine->packedWeights(),
                             .output_base = local_v_out_.data(),
                             .chunk_begin = v_cb, .chunk_end = v_cb + local_nv / 64,
                             .total_n = decl_.kv.n_v, .policy_n = kv_projs_[1].policy_n},
                        }};
                        runNativeQuantisedChunkBundleKTiledInTeam(
                            mixed_q8_.data(), kv_descs.data(), 2, r.partials, r.isa);
                        if (!collectiveAllgatherFloatsInTeam(
                                tp_ctx_, local_k_out_.data(), r.k_ptr, static_cast<size_t>(local_nk), ok) ||
                            !collectiveAllgatherFloatsInTeam(
                                tp_ctx_, local_v_out_.data(), r.v_ptr, static_cast<size_t>(local_nv), ok))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    else
                    {
                    std::array<FusedGemvDesc, 2> descs{};
                    std::array<bool, 2> in_bundle{false, false};
                    int cnt = 0;
                    float *dsts[2] = {r.k_ptr, r.v_ptr};
                    TensorBase *dst_ts[2] = {r.k_tensor, r.v_tensor};
                    for (int i = 0; i < 2; ++i)
                    {
                        if (kv_projs_[i].isSingleQ8Native() &&
                            kv_projs_[i].native_engine->packedWeights().numerical_policy == kv_policy)
                        {
                            in_bundle[i] = true;
                            descs[cnt++] = FusedGemvDesc{
                                .packed = &kv_projs_[i].native_engine->packedWeights(),
                                .output = dsts[i],
                                .bias = nullptr,
                                .N = kv_projs_[i].n,
                                .policy_n = kv_projs_[i].policy_n};
                        }
                    }
                    if (cnt > 0)
                    {
                        if (!post_quant.fused_completed)
                            quantizeRowToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), decl_.kv.k, kv_policy);
                        runNativeQuantisedBundleInTeam(mixed_q8_.data(), descs.data(), cnt, r.partials, r.isa);
                    }
                    for (int i = 0; i < 2; ++i)
                    {
                        if (in_bundle[i])
                            continue;
                        if (kv_projs_[i].isSingleQ8Native())
                        {
                            quantizeRowToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), kv_projs_[i].k,
                                                  kv_projs_[i].native_engine->packedWeights().numerical_policy);
                            FusedGemvDesc d{.packed = &kv_projs_[i].native_engine->packedWeights(), .output = dsts[i], .bias = nullptr, .N = kv_projs_[i].n, .policy_n = kv_projs_[i].policy_n};
                            runNativeQuantisedBundleInTeam(mixed_q8_.data(), &d, 1, r.partials, r.isa);
                        }
                        else if (!runFloatGemvInTeam(r.mixed_tensor, r.mixed_ptr, kv_projs_[i],
                                                     dst_ts[i], dsts[i], r.rounded_a, &float_status_, workspace_, r.isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    }
                }

                // K RMSNorm + RoPE on K heads.
                if (ok.load(std::memory_order_relaxed))
                {
                    const int nkh_norm = (decl_.k_norm && r.k_gamma_ptr) ? decl_.k_norm->n_heads : 0;
                    const int nkh_rope = (decl_.rope && r.rope_pos >= 0 && !decl_.rope->skip_k) ? decl_.rope->n_kv_heads : 0;
                    const int nkh_total = std::max(nkh_norm, nkh_rope);
                    const int k_hd = decl_.k_norm ? decl_.k_norm->head_dim : (decl_.rope ? decl_.rope->head_dim : decl_.kv_append.head_dim);
                    const float k_eps = decl_.k_norm ? decl_.k_norm->eps : 1e-6f;
                    const bool do_rope = decl_.rope && r.rope_pos >= 0 && rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0;
                    const float *cos_ptr = do_rope ? angles.cos_row(0) : nullptr;
                    const float *sin_ptr = do_rope ? angles.sin_row(0) : nullptr;
                    const int half_rotary = rope_eff_rotary_ / 2;
#pragma omp for schedule(static) nowait
                    for (int kh = 0; kh < nkh_total; ++kh)
                    {
                        float *k_dst = r.k_ptr + static_cast<size_t>(kh) * static_cast<size_t>(k_hd);
                        if (kh < nkh_norm)
                            primitives::rmsnorm_fused_vectorized_row(k_dst, r.k_gamma_ptr, k_dst, static_cast<size_t>(k_hd), k_eps);
                        if (do_rope && kh < nkh_rope)
                            primitives::rotate_rope_head_in_place(k_dst, cos_ptr, sin_ptr, half_rotary);
                    }
                    cpu::retainedTeamBarrier();
                }

                // KV cache append.
                if (ok.load(std::memory_order_relaxed))
                {
                    if (r.kv_is_q16)
                    {
                        OMP_SINGLE([&]() {
                            if (!quantizeFP32ToQ16ScratchSerial(*q16_k_scratch_, r.q16_k_raw, r.k_ptr) ||
                                !quantizeFP32ToQ16ScratchSerial(*q16_v_scratch_, r.q16_v_raw, r.v_ptr) ||
                                !decl_.kv_append.kv_cache->append(
                                    decl_.kv_append.layer_idx, decl_.kv_append.seq_idx,
                                    q16_k_scratch_.get(), q16_v_scratch_.get(), 1))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        });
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
                            if (!fallback_kv_append_.execute(ctx))
                                ok.store(false, std::memory_order_relaxed);
                        });
                    }
                }
            };
            OMP_LAYER_PARALLEL(run_team(););
            return ok.load(std::memory_order_relaxed);
        }

    private:
        struct TeamResolvedState
        {
            std::span<float> partials{};
            float *rounded_a = nullptr;
            MTP0InputMixExecutor::ResolvedPointers mix_ptrs{};
            MTP0HCLocalPrefix::ResolvedPointers hc_attn_ptrs{};
            const TensorBase *mixed_tensor = nullptr;
            const float *mixed_ptr = nullptr;
            TensorBase *k_tensor = nullptr;
            TensorBase *v_tensor = nullptr;
            float *k_ptr = nullptr;
            float *v_ptr = nullptr;
            const float *k_gamma_ptr = nullptr;
            int rope_pos = 0;
            bool kv_is_q16 = false;
            bool kv_is_aq8 = false;
            void *q16_k_raw = nullptr;
            void *q16_v_raw = nullptr;
            ISALevel isa = ISALevel::Scalar;
            bool detail_timing = false;
        };

        MTP0ShiftedKVDecl decl_;
        MTP0ContractedMetadata meta_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        ITPContext *tp_ctx_ = nullptr;
        int tp_degree_ = 1;
        int tp_rank_ = 0;
        bool tp_sharded_kv_ = false;
        AlignedVector<float> local_k_out_;
        AlignedVector<float> local_v_out_;
        MTP0InputMixExecutor input_mix_;
        MTP0HCLocalPrefix hc_attn_;
        KVCacheAppendStage fallback_kv_append_;
        std::array<MTP0ProjectionHandle, 2> kv_projs_{};
        int rope_eff_rotary_ = 0;
        AlignedVector<std::byte> rope_angle_storage_;
        std::vector<int> position_ids_cache_;
        AlignedVector<Q8_1Block> mixed_q8_;
        std::unique_ptr<Q16_1Tensor> q16_k_scratch_;
        std::unique_ptr<Q16_1Tensor> q16_v_scratch_;
        size_t required_partials_floats_ = 0;
        size_t max_rounded_a_floats_ = 0;
        AlignedVector<float> fallback_partials_;
        AlignedVector<float> fallback_rounded_a_;
        TeamResolvedState team_resolved_{};
        bool team_resolved_valid_ = false;
        int team_resolved_max_threads_ = 0;
        std::atomic<bool> team_ok_{true};
        float float_status_ = 1.0f;
    };

} // namespace

// =============================================================================
// Public Lowering Entry Points
// =============================================================================

bool lowerRetainedCPUMTP0Draft(ComputeGraph &graph,
                               const std::string &mtpPrefix,
                               const std::string &layerPrefix,
                               const std::string &embeddingReady,
                               const std::string &headReady,
                               ITPContext *tpCtx)
{
    MTP0DraftDecl decl{};

    // 1. Discover InputMix (`norm_hidden`, `norm_embedding`, `concat`, `fc`).
    if (!discoverMTP0InputMix(graph, mtpPrefix, embeddingReady, decl.input_mix))
        return false;

    // 2. Discover Attention HC prefix (`MTP0_attn_norm`).
    const std::string attn_norm_name = layerPrefix + "attn_norm";
    if (!discoverMTP0HCRegion(graph, attn_norm_name, {}, decl.hc_attn))
        return false;

    // 3. Discover Attention stages (`qkv_proj`, `q_gate_split`, `[q_norm]`, `[k_norm]`,
    //    `rope`, `kv_append`, `attention`, `attn_output_gate`, `wo_proj`, `[wo_allreduce]`).
    const std::string qkv_name = layerPrefix + "qkv_proj";
    const std::string split_name = layerPrefix + "q_gate_split";
    const std::string q_norm_name = layerPrefix + "q_norm";
    const std::string k_norm_name = layerPrefix + "k_norm";
    const std::string rope_name = layerPrefix + "rope";
    const std::string kv_append_name = layerPrefix + "kv_append";
    const std::string attn_name = layerPrefix + "attention";
    const std::string gate_name = layerPrefix + "attn_output_gate";
    const std::string wo_name = layerPrefix + "wo_proj";
    const std::string wo_ar_name = layerPrefix + "wo_allreduce";

    const auto *qkv_node = graph.getNode(qkv_name);
    const auto *split_node = graph.getNode(split_name);
    const auto *rope_node = graph.getNode(rope_name);
    const auto *kv_node = graph.getNode(kv_append_name);
    const auto *attn_node = graph.getNode(attn_name);
    const auto *agate_node = graph.getNode(gate_name);
    const auto *wo_node = graph.getNode(wo_name);
    if (!qkv_node || !split_node || !rope_node || !kv_node || !attn_node || !agate_node || !wo_node)
        return false;

    const auto *qkv_s = dynamic_cast<const FusedQKVGEMMStage *>(qkv_node->stage.get());
    const auto *split_s = dynamic_cast<const QGateSplitStage *>(split_node->stage.get());
    const auto *rope_s = dynamic_cast<const RoPEStage *>(rope_node->stage.get());
    const auto *kv_s = dynamic_cast<const KVCacheAppendStage *>(kv_node->stage.get());
    const auto *attn_s = dynamic_cast<const AttentionComputeStage *>(attn_node->stage.get());
    const auto *agate_s = dynamic_cast<const AttentionOutputGateStage *>(agate_node->stage.get());
    const auto *wo_s = dynamic_cast<const GEMMStage *>(wo_node->stage.get());
    if (!qkv_s || !split_s || !rope_s || !kv_s || !attn_s || !agate_s || !wo_s)
        return false;

    decl.qkv = qkv_s->getParams();
    decl.split = split_s->getParams();
    decl.rope = rope_s->getParams();
    decl.kv_append = kv_s->getParams();
    decl.attn = attn_s->getParams();
    decl.attn_gate = agate_s->getParams();
    decl.wo = wo_s->getParams();

    if (!decl.qkv.device_id.is_cpu() || decl.qkv.m != 1 ||
        decl.qkv.bias_q || decl.qkv.bias_k || decl.qkv.bias_v ||
        !decl.qkv.prepared_store || !decl.qkv.prepared_ref_q || !decl.qkv.prepared_ref_k || !decl.qkv.prepared_ref_v ||
        decl.split.seq_len != 1 || decl.rope.seq_len != 1 ||
        !decl.kv_append.kv_cache || decl.kv_append.seq_len != 1 || decl.kv_append.batch_size != 1 ||
        decl.attn.seq_len != 1 || decl.attn.batch_size != 1 || !decl.attn.kv_cache ||
        decl.attn_gate.seq_len != 1 || decl.attn_gate.input != decl.attn_gate.output ||
        !validMTP0SingleRowGEMM(decl.wo))
    {
        return false;
    }

    if (const auto *qn_node = graph.getNode(q_norm_name))
    {
        const auto *qn_s = dynamic_cast<const QKNormStage *>(qn_node->stage.get());
        if (!qn_s || qn_s->getParams().seq_len != 1)
            return false;
        decl.q_norm = qn_s->getParams();
    }
    if (const auto *kn_node = graph.getNode(k_norm_name))
    {
        const auto *kn_s = dynamic_cast<const QKNormStage *>(kn_node->stage.get());
        if (!kn_s || kn_s->getParams().seq_len != 1)
            return false;
        decl.k_norm = kn_s->getParams();
    }

    std::string attn_output_terminal = wo_name;
    if (const auto *war_node = graph.getNode(wo_ar_name))
    {
        const auto *war_s = dynamic_cast<const TPAllreduceStage *>(war_node->stage.get());
        if (!war_s || !war_s->getTPContext() || !war_s->getTensor() ||
            war_s->getTensor() != decl.wo.C ||
            war_s->getTensor()->native_type() != TensorType::FP32 ||
            !war_s->sidebandWorkspaceBindings().empty())
            return false;
        decl.has_wo_allreduce = true;
        attn_output_terminal = wo_ar_name;
    }

    // Locate `MTP0_hc_attn_write` right after `attn_output_terminal`.
    std::string hc_attn_write_name;
    for (const auto &consumer : graph.directConsumersOf(attn_output_terminal))
    {
        const auto *cnode = graph.getNode(consumer);
        const auto *cprim = cnode ? dynamic_cast<const Qwen4ExpPrimitiveStage *>(cnode->stage.get()) : nullptr;
        if (cprim && std::holds_alternative<Qwen4ExpPrimitiveStage::ResidualWrite>(cprim->getParams().operation))
        {
            hc_attn_write_name = consumer;
            break;
        }
    }
    if (hc_attn_write_name.empty())
        return false;

    // 4. Discover FFN / MoE stages (`moe_routing`, `shared_expert_ffn`, `moe_expert_ffn`,
    //    `shared_expert_gate`, optional `ffn_allreduce` / `moe_allreduce` / `shared_expert_allreduce`).
    const std::string router_name = layerPrefix + "moe_routing";
    const std::string shared_name = layerPrefix + "shared_expert_ffn";
    const std::string routed_name = layerPrefix + "moe_expert_ffn";
    const std::string sgate_name = layerPrefix + "shared_expert_gate";
    const std::string ffn_ar_name = layerPrefix + "ffn_allreduce";
    const std::string moe_ar_name = layerPrefix + "moe_allreduce";
    const std::string sh_ar_name = layerPrefix + "shared_expert_allreduce";

    const auto *router_node = graph.getNode(router_name);
    const auto *shared_node = graph.getNode(shared_name);
    const auto *routed_node = graph.getNode(routed_name);
    const auto *sgate_node = graph.getNode(sgate_name);
    if (!router_node || !shared_node || !routed_node || !sgate_node)
        return false;

    const auto *router_s = dynamic_cast<const MoERoutingStage *>(router_node->stage.get());
    const auto *shared_s = dynamic_cast<const SharedExpertFFNStage *>(shared_node->stage.get());
    const auto *routed_s = dynamic_cast<const MoEExpertComputeStage *>(routed_node->stage.get());
    const auto *sgate_s = dynamic_cast<const SharedExpertGateStage *>(sgate_node->stage.get());
    if (!router_s || !shared_s || !routed_s || !sgate_s)
        return false;

    decl.router = router_s->declaration();
    decl.shared = shared_s->declaration();
    decl.routed = routed_s->declaration();
    decl.shared_gate = sgate_s->declaration();

    if (!decl.router.gate_weights)
        return false;
    const TensorType gate_type = decl.router.gate_weights->native_type();
    if (!decl.router.device_id.is_cpu() || decl.router.seq_len != 1 || decl.router.d_model <= 0 ||
        decl.router.num_experts <= 0 || decl.router.top_k <= 0 || decl.router.top_k > kDeviceMoEMaxTopK ||
        decl.router.owned_rows.has_value() || !decl.router.input || !decl.router.output_indices || !decl.router.output_weights ||
        (gate_type != TensorType::FP32 && gate_type != TensorType::FP16 && gate_type != TensorType::BF16) ||
        decl.shared.seq_len != 1 || decl.shared.d_model != decl.router.d_model ||
        decl.shared.input != decl.router.input || !decl.shared.output ||
        !decl.shared.prepared_store || !decl.shared.prepared_ref_gate || !decl.shared.prepared_ref_up || !decl.shared.prepared_ref_down ||
        decl.routed.seq_len != 1 || decl.routed.d_model != decl.router.d_model ||
        decl.routed.num_experts != decl.router.num_experts || decl.routed.top_k != decl.router.top_k ||
        decl.routed.input != decl.router.input || !decl.routed.output ||
        decl.routed.canonical_route_contributions != nullptr ||
        (decl.routed.local_expert_count != -1 && decl.routed.local_expert_count != decl.router.num_experts) ||
        !decl.routed.expert_mask.empty() || decl.routed.replica_set.num_replicated != 0 ||
        decl.routed.swiglu_activation.clampsOperands() ||
        decl.routed.prepared_gate_gemm.size() != static_cast<size_t>(decl.router.num_experts) ||
        decl.routed.prepared_up_gemm.size() != static_cast<size_t>(decl.router.num_experts) ||
        decl.routed.prepared_down_gemm.size() != static_cast<size_t>(decl.router.num_experts) ||
        !CPUNativeQuantisedGemmKernel::supportsStandaloneMoEOneRowInTeam(
            decl.routed.d_model, decl.routed.expert_intermediate, static_cast<size_t>(decl.router.top_k)) ||
        decl.shared_gate.seq_len != 1 || decl.shared_gate.d_model != decl.router.d_model ||
        decl.shared_gate.execution_role != SharedExpertGateStage::ExecutionRole::ReplicatedOwner ||
        decl.shared_gate.input != decl.router.input || !decl.shared_gate.gate_inp ||
        decl.shared_gate.shared_output != decl.shared.output ||
        decl.shared_gate.routed_residual != decl.routed.output ||
        !decl.shared_gate.combined_output)
    {
        return false;
    }

    for (int e = 0; e < decl.router.num_experts; ++e)
    {
        if (!dynamic_cast<CPUNativeQuantisedGemmKernel *>(decl.routed.prepared_gate_gemm[e]) ||
            !dynamic_cast<CPUNativeQuantisedGemmKernel *>(decl.routed.prepared_up_gemm[e]) ||
            !dynamic_cast<CPUNativeQuantisedGemmKernel *>(decl.routed.prepared_down_gemm[e]))
            return false;
    }

    // Locate FFN HC read feeding `moe_routing`.
    std::string ffn_read_name;
    for (const auto &dep : router_node->dependencies)
    {
        const auto *dnode = graph.getNode(dep);
        const auto *dprim = dnode ? dynamic_cast<const Qwen4ExpPrimitiveStage *>(dnode->stage.get()) : nullptr;
        const auto *dread = dprim ? std::get_if<Qwen4ExpPrimitiveStage::ResidualRead>(&dprim->getParams().operation) : nullptr;
        if (dread && dread->output.tensor == decl.router.input && dread->output.byteOffset == 0)
        {
            ffn_read_name = dep;
            break;
        }
    }
    if (ffn_read_name.empty())
        return false;
    if (!discoverMTP0HCRegion(graph, ffn_read_name, hc_attn_write_name, decl.hc_ffn))
        return false;

    std::string ffn_output_terminal = sgate_name;
    if (const auto *far_node = graph.getNode(ffn_ar_name))
    {
        const auto *far_s = dynamic_cast<const TPAllreduceStage *>(far_node->stage.get());
        if (!far_s || !far_s->getTPContext() || far_s->getTensor() != decl.shared_gate.combined_output ||
            !far_s->sidebandWorkspaceBindings().empty())
            return false;
        decl.has_ffn_allreduce = true;
        ffn_output_terminal = ffn_ar_name;
    }
    else if (const auto *mar_node = graph.getNode(moe_ar_name))
    {
        if (graph.getNode(sh_ar_name))
            return false;
        const auto *mar_s = dynamic_cast<const TPAllreduceStage *>(mar_node->stage.get());
        if (!mar_s || !mar_s->getTPContext() || mar_s->getTensor() != decl.routed.output ||
            !mar_s->sidebandWorkspaceBindings().empty())
            return false;
        decl.has_separate_moe_allreduce = true;
        ffn_output_terminal = sgate_name;
    }
    else if (graph.getNode(sh_ar_name))
    {
        return false;
    }

    // Locate `MTP0_hc_ffn_write` right after `ffn_output_terminal`.
    std::string hc_ffn_write_name;
    for (const auto &consumer : graph.directConsumersOf(ffn_output_terminal))
    {
        const auto *cnode = graph.getNode(consumer);
        const auto *cprim = cnode ? dynamic_cast<const Qwen4ExpPrimitiveStage *>(cnode->stage.get()) : nullptr;
        if (cprim && std::holds_alternative<Qwen4ExpPrimitiveStage::ResidualWrite>(cprim->getParams().operation))
        {
            hc_ffn_write_name = consumer;
            break;
        }
    }
    if (hc_ffn_write_name.empty())
        return false;

    // 5. Discover terminal HC Head collapse (`headReady` = `mtp0_final_norm`, absorbing `hc_ffn_write_name`).
    if (!discoverMTP0HCRegion(graph, headReady, hc_ffn_write_name, decl.hc_head))
        return false;

    // Build participant-local member lists split cleanly around explicit graph collectives
    // (`MTP0_wo_allreduce` and `MTP0_ffn_allreduce`, both MasterSingle inside the retained team).
    std::vector<std::string> pre_attn_names;
    pre_attn_names.push_back(decl.input_mix.norm_hidden_name);
    pre_attn_names.push_back(decl.input_mix.norm_embedding_name);
    pre_attn_names.push_back(decl.input_mix.concat_name);
    pre_attn_names.push_back(decl.input_mix.fc_name);
    decl.hc_attn.appendNames(pre_attn_names);
    pre_attn_names.push_back(qkv_name);
    pre_attn_names.push_back(split_name);
    if (decl.q_norm)
        pre_attn_names.push_back(q_norm_name);
    if (decl.k_norm)
        pre_attn_names.push_back(k_norm_name);
    pre_attn_names.push_back(rope_name);
    pre_attn_names.push_back(kv_append_name);
    pre_attn_names.push_back(attn_name);
    pre_attn_names.push_back(gate_name);
    pre_attn_names.push_back(wo_name);

    std::vector<std::string> ffn_names;
    decl.hc_ffn.appendNames(ffn_names);
    ffn_names.push_back(router_name);
    ffn_names.push_back(shared_name);
    ffn_names.push_back(routed_name);
    ffn_names.push_back(sgate_name);

    std::vector<std::string> hc_head_names;
    decl.hc_head.appendNames(hc_head_names);

    auto lower_region = [&](MTP0DraftSegment seg,
                            const std::vector<std::string> &names,
                            const std::string &terminal) {
        MTP0DraftDecl seg_decl = decl;
        seg_decl.segment = seg;
        MTP0ContractedMetadata meta;
        meta.absorb(graph, names);
        auto replacement = std::make_unique<RetainedCPUMTP0DraftStage>(
            std::move(seg_decl), std::move(meta), tpCtx);
        GraphComposer composer(graph);
        std::vector<GraphNodeRef> members;
        members.reserve(names.size());
        for (const auto &m : names)
            members.push_back(composer.ref(m));
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(members),
            .terminal = composer.ref(terminal),
            .replacement = std::move(replacement),
        });
    };

    if (!decl.has_wo_allreduce && !decl.has_ffn_allreduce && !decl.has_separate_moe_allreduce)
    {
        std::vector<std::string> all_names;
        all_names.insert(all_names.end(), pre_attn_names.begin(), pre_attn_names.end());
        all_names.insert(all_names.end(), ffn_names.begin(), ffn_names.end());
        all_names.insert(all_names.end(), hc_head_names.begin(), hc_head_names.end());
        lower_region(MTP0DraftSegment::Complete, all_names, headReady);
    }
    else if (decl.has_separate_moe_allreduce)
    {
        std::vector<std::string> ffn_pre_ar_names;
        decl.hc_ffn.appendNames(ffn_pre_ar_names);
        ffn_pre_ar_names.push_back(router_name);
        ffn_pre_ar_names.push_back(shared_name);
        ffn_pre_ar_names.push_back(routed_name);

        std::vector<std::string> hc_head_with_gate_names;
        hc_head_with_gate_names.push_back(sgate_name);
        decl.hc_head.appendNames(hc_head_with_gate_names);

        lower_region(MTP0DraftSegment::PreAttn, pre_attn_names, wo_name);
        lower_region(MTP0DraftSegment::FFNPreMoEAR, ffn_pre_ar_names, routed_name);
        lower_region(MTP0DraftSegment::HCHeadWithSharedGate, hc_head_with_gate_names, headReady);
    }
    else
    {
        lower_region(MTP0DraftSegment::PreAttn, pre_attn_names, wo_name);
        lower_region(MTP0DraftSegment::FFN, ffn_names, sgate_name);
        lower_region(MTP0DraftSegment::HCHead, hc_head_names, headReady);
    }
    return true;
}

bool lowerRetainedCPUMTP0ShiftedKV(ComputeGraph &graph,
                                   const std::string &mtpPrefix,
                                   const std::string &layerPrefix,
                                   const std::string &embeddingReady,
                                   const std::string &kvAppendTerminal,
                                   ITPContext *tpCtx,
                                   bool replicatedKvWeights)
{
    const std::string kv_proj_name = layerPrefix + "kv_proj";
    if (const auto *probe_node = graph.getNode(kv_proj_name))
    {
        if (const auto *probe_s = dynamic_cast<const FusedQKVGEMMStage *>(probe_node->stage.get()))
        {
            const int m = probe_s->getParams().m;
            if (m >= 2 && m <= 16)
            {
                return detail::lowerRetainedCPUMTP0ShiftedKVMultiRow(
                    graph, mtpPrefix, layerPrefix, embeddingReady, kvAppendTerminal, tpCtx,
                    replicatedKvWeights);
            }
        }
    }

    MTP0ShiftedKVDecl decl{};
    if (!discoverMTP0InputMix(graph, mtpPrefix, embeddingReady, decl.input_mix))
        return false;

    const std::string attn_norm_name = layerPrefix + "attn_norm";
    if (!discoverMTP0HCRegion(graph, attn_norm_name, {}, decl.hc_attn))
        return false;

    const std::string k_norm_name = layerPrefix + "k_norm";
    std::string rope_name = layerPrefix + "k_rope";
    if (!graph.getNode(rope_name) && graph.getNode(layerPrefix + "rope"))
        rope_name = layerPrefix + "rope";

    const auto *kv_proj_node = graph.getNode(kv_proj_name);
    const auto *rope_node = graph.getNode(rope_name);
    const auto *kv_append_node = graph.getNode(kvAppendTerminal);
    if (!kv_proj_node || !kv_append_node)
        return false;

    const auto *kv_proj_s = dynamic_cast<const FusedQKVGEMMStage *>(kv_proj_node->stage.get());
    const auto *kv_append_s = dynamic_cast<const KVCacheAppendStage *>(kv_append_node->stage.get());
    if (!kv_proj_s || !kv_append_s)
        return false;

    decl.kv = kv_proj_s->getParams();
    decl.kv_append = kv_append_s->getParams();

    if (rope_node)
    {
        const auto *rope_s = dynamic_cast<const RoPEStage *>(rope_node->stage.get());
        if (!rope_s || rope_s->getParams().seq_len != 1)
            return false;
        decl.rope = rope_s->getParams();
    }

    if (!decl.kv.device_id.is_cpu() || decl.kv.m != 1 ||
        decl.kv.projection_set != AttentionProjectionSet::KeyValueOnly ||
        decl.kv.bias_k || decl.kv.bias_v ||
        !decl.kv.prepared_store || !decl.kv.prepared_ref_k || !decl.kv.prepared_ref_v ||
        !decl.kv_append.kv_cache || decl.kv_append.seq_len != 1 || decl.kv_append.batch_size != 1)
    {
        return false;
    }

    if (const auto *kn_node = graph.getNode(k_norm_name))
    {
        const auto *kn_s = dynamic_cast<const QKNormStage *>(kn_node->stage.get());
        if (!kn_s || kn_s->getParams().seq_len != 1)
            return false;
        decl.k_norm = kn_s->getParams();
    }

    std::vector<std::string> member_names;
    member_names.push_back(decl.input_mix.norm_hidden_name);
    member_names.push_back(decl.input_mix.norm_embedding_name);
    member_names.push_back(decl.input_mix.concat_name);
    member_names.push_back(decl.input_mix.fc_name);
    decl.hc_attn.appendNames(member_names);
    member_names.push_back(kv_proj_name);
    if (decl.k_norm)
        member_names.push_back(k_norm_name);
    if (decl.rope)
        member_names.push_back(rope_name);
    member_names.push_back(kvAppendTerminal);

    MTP0ContractedMetadata meta;
    meta.absorb(graph, member_names);

    auto replacement = std::make_unique<RetainedCPUMTP0ShiftedKVStage>(
        std::move(decl), std::move(meta), tpCtx, replicatedKvWeights);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> members;
    members.reserve(member_names.size());
    for (const auto &m : member_names)
        members.push_back(composer.ref(m));

    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members),
        .terminal = composer.ref(kvAppendTerminal),
        .replacement = std::move(replacement),
    });
    return true;
}

} // namespace llaminar2
