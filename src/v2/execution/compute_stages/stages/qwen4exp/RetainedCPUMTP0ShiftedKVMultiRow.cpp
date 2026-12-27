/**
 * @file RetainedCPUMTP0ShiftedKVMultiRow.cpp
 * @brief Participant-local CPU persistent single-OMP megakernel for multi-row
 *        (`2 <= seq_len <= 16`) Qwen4Exp MTP0 shifted-KV catchup (`kv_cache_only`).
 *
 * Contracts the entire multi-row CPU MTP0 shifted-KV graph (`mtp0_norm_hidden`,
 * `mtp0_norm_embedding`, `mtp0_concat`, `mtp0_fc`, `MTP0_hc_attn_*`, `MTP0_kv_proj`,
 * optional `MTP0_k_norm`, optional `MTP0_k_rope`/`MTP0_rope`, and `MTP0_kv_append`)
 * into ONE `CPURetainedTeamMode::CollectiveTeam` stage sharing the retained OpenMP
 * team with `mtp0_embedding` (`MasterSingle`):
 *   - Single-barrier `5*M`-task InputMix (`4*M` hidden branches + `M` embeddings ->
 *     `concat` + pre-quantized `fc_q8_`), eliminating thread-0 serialization.
 *   - Weight-reused TP-sharded `4*M`-row `mtp0_fc` reading weights once per strip
 *     across all rows with exact `serialTileConfigForPreparedProjection` K-partition
 *     order, followed by ONE batched `ShmemSpin` allgather.
 *   - Multi-row TP-sharded `hc_attn` (`BranchRMSNorm` + `norm_q8_`, K-partitioned
 *     `hc_down`, `ResidualDown` + `TwoTermQ8`, `hc_up` branch slice, fused
 *     `ResidualRead` + `mixed_q8_`).
 *   - Overlapped `#pragma omp single nowait` multi-row RoPE angle preparation.
 *   - Multi-row weight-reused TP-sharded `kv_proj` (`K` + `V`) with ONE packed
 *     `ShmemSpin` allgather (eliminating the second cross-socket spin barrier).
 *   - Parallel `(row, head)` `K_norm + RoPE` and single multi-row `kv_cache->append`.
 *
 * General across all 18 NativeQuantised codebooks, FP16/BF16/FP32 weights, AQ8/Q8_1/
 * FP16/FP32/Q16_1/TQ4/TQ8 KV caches, Scalar/AVX2/AVX-512/NEON ISAs, and arbitrary
 * positive CPU TP counts (`1`, `2`, `4`, ...), preserving 0-ULP serial-row parity.
 */

#include "RetainedCPUMTP0DraftStage.h"

#include "collective/ITPContext.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GEMMArenaReshapeStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/QKNormStage.h"
#include "execution/compute_stages/stages/RMSNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpBranchConcatStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/IKVCache.h"
#include "kernels/KernelFactory.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedTileConfig.h"
#include "kernels/cpu/gemm/CPUQ8ResidualCorrection.h"
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "kernels/cpu/primitives/RMSNormPrimitives.h"
#include "kernels/cpu/primitives/RoPEPrimitives.h"
#include "kernels/cpu/qwen4exp/CPUQwen4ExpSIMD.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/AlignedVector.h"
#include "tensors/FP16Utils.h"
#include "tensors/Tensors.h"
#include "utils/CPUFeatures.h"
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

    constexpr int kMaxShiftedRows = 16;
    constexpr int kMaxShiftedBranchRows = 4 * kMaxShiftedRows;
    constexpr int kStripMaxRows = 16;

    void requireMR(bool cond, const char *msg)
    {
        if (!cond)
            throw std::invalid_argument(msg);
    }

    inline const float *bindingConstFloatPtr(const Qwen4ExpFloatBinding &b)
    {
        requireMR(b.tensor != nullptr, "MTP0 multi-row shifted-KV requires bound input tensor");
        const auto *raw = static_cast<const std::byte *>(b.tensor->raw_data());
        requireMR(raw != nullptr, "MTP0 multi-row shifted-KV requires host-resident input tensor");
        return reinterpret_cast<const float *>(raw + b.byteOffset);
    }

    inline float *bindingFloatPtr(const Qwen4ExpFloatBinding &b)
    {
        requireMR(b.tensor != nullptr, "MTP0 multi-row shifted-KV requires bound output tensor");
        auto *raw = static_cast<std::byte *>(b.tensor->raw_mutable_data());
        requireMR(raw != nullptr, "MTP0 multi-row shifted-KV requires host-resident output tensor");
        return reinterpret_cast<float *>(raw + b.byteOffset);
    }

    inline bool effectiveFloatTransposeB(const TensorBase *weight, int n, int k, bool requested) noexcept
    {
        if (requested)
            return true;
        if (!weight)
            return false;
        const auto &s = weight->shape();
        return s.size() == 2 && static_cast<int>(s[0]) == n && static_cast<int>(s[1]) == k;
    }

    inline float dotFP32SerialFMA(const float *a, const float *b, int k) noexcept
    {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i)
            sum = std::fma(a[i], b[i], sum);
        return sum;
    }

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

    inline void quantizeRowsToQ8InTeam(
        const float *input,
        Q8_1Block *dst,
        int live_rows,
        int k,
        CPUProjectionNumericalPolicy policy) noexcept
    {
        const int bpr = (k + 31) / 32;
        const int pairs_per_row = k / 64;
        if ((k % 64) == 0)
        {
            const int total_pairs = live_rows * pairs_per_row;
#pragma omp for schedule(static)
            for (int t = 0; t < total_pairs; ++t)
            {
                const int r = t / pairs_per_row;
                const int p = t % pairs_per_row;
                const int kb = p * 2;
                cpu::native_quantised::quantizeTwoActivationBlocks(
                    input + static_cast<size_t>(r) * static_cast<size_t>(k) + p * 64,
                    dst[static_cast<size_t>(r) * static_cast<size_t>(bpr) + static_cast<size_t>(kb)],
                    dst[static_cast<size_t>(r) * static_cast<size_t>(bpr) + static_cast<size_t>(kb + 1)],
                    policy);
            }
            return;
        }
        const int total_blocks = live_rows * bpr;
#pragma omp for schedule(static)
        for (int t = 0; t < total_blocks; ++t)
        {
            const int r = t / bpr;
            const int blk = t % bpr;
            const int off = blk * 32;
            cpu::native_quantised::quantizeActivationBlock(
                input + static_cast<size_t>(r) * static_cast<size_t>(k) + off,
                dst[static_cast<size_t>(r) * static_cast<size_t>(bpr) + static_cast<size_t>(blk)],
                std::min(32, k - off), policy);
        }
    }

    template <typename BlockType>
    inline void quantizeFP32RowToQ16Blocks(const float *src_data, void *dst_blocks,
                                           size_t row, size_t cols) noexcept
    {
        constexpr size_t BLOCK_SIZE = BlockType::BLOCK_SIZE;
        const size_t blocks_per_row = (cols + BLOCK_SIZE - 1u) / BLOCK_SIZE;
        BlockType *blocks = static_cast<BlockType *>(dst_blocks) + row * blocks_per_row;
        for (size_t block_idx = 0; block_idx < blocks_per_row; ++block_idx)
        {
            const size_t offset = block_idx * BLOCK_SIZE;
            const size_t count = std::min(BLOCK_SIZE, cols - offset);
            BlockType &block = blocks[block_idx];
            float max_abs = 0.0f;
            for (size_t i = 0; i < count; ++i)
                max_abs = std::max(max_abs, std::fabs(src_data[offset + i]));
            const float d = (max_abs > 1e-10f) ? (max_abs / 32767.0f) : 0.0f;
            block.d = d;
            int64_t sum_i64 = 0;
            if (d > 1e-10f)
            {
                const float inv_d = 1.0f / d;
                for (size_t i = 0; i < count; ++i)
                {
                    const float clamped = std::max(-32767.0f, std::min(32767.0f, src_data[offset + i] * inv_d));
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

    inline bool quantizeFP32RowToQ16(Q16_1Tensor &dst_tensor, void *dst_raw,
                                     const float *src, int row, int cols) noexcept
    {
        if (!dst_raw || !src || cols <= 0)
            return false;
        switch (dst_tensor.q16_block_size())
        {
        case Q16BlockSize::BLOCK_32:
            quantizeFP32RowToQ16Blocks<Q16_1Block>(src, dst_raw, static_cast<size_t>(row), static_cast<size_t>(cols));
            return true;
        case Q16BlockSize::BLOCK_64:
            quantizeFP32RowToQ16Blocks<Q16_1Block_64>(src, dst_raw, static_cast<size_t>(row), static_cast<size_t>(cols));
            return true;
        case Q16BlockSize::BLOCK_128:
            quantizeFP32RowToQ16Blocks<Q16_1Block_128>(src, dst_raw, static_cast<size_t>(row), static_cast<size_t>(cols));
            return true;
        default:
            return false;
        }
    }

    /** @brief Prepared CPU projection handle supporting NativeQuantised and FloatingPoint kernels. */
    struct ShiftedKVProjHandle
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
            requireMR(p.prepared_store && p.prepared_ref && p.B,
                      "MTP0 multi-row shifted-KV projection requires prepared weight reference");
            weight = dynamic_cast<const TensorBase *>(p.B);
            engine = p.prepared_store->gemmKernel(*p.prepared_ref);
            requireMR(weight && engine, "MTP0 multi-row shifted-KV failed to resolve prepared engine");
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
                         int out_n, int in_k,
                         const std::optional<OriginalOutputSlice> &slice = std::nullopt,
                         QuantizedActivationOperandPrecision prec = QuantizedActivationOperandPrecision::SingleQ8)
        {
            requireMR(store && w, "MTP0 multi-row shifted-KV projection requires prepared store and weight");
            weight = dynamic_cast<const TensorBase *>(w);
            engine = store->gemmKernel(ref);
            requireMR(weight && engine, "MTP0 multi-row shifted-KV failed to resolve prepared engine");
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

    inline void resolveSerialKPartitioning(
        const CPUNativeQuantisedPackedWeights &packed,
        int policy_n,
        int workers,
        int &out_k_tiles,
        int &out_bpt) noexcept
    {
        const auto &cache = CPUExecutionGeometry::local().cache;
        const int eff_n = (policy_n > 0) ? policy_n : packed.N;
        const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
            packed.preparedFootprint(), packed.codebook_id,
            packed.numerical_policy, eff_n, packed.K, workers, cache);
        int kt = cpu::native_quantised::nativeQuantisedUsesKPartitions(cfg.k_tiles) ? cfg.k_tiles : 1;
        int bpt = (packed.blocks_per_row + kt - 1) / kt;
        if (kt > 1 && kt == packed.blocks_per_row && bpt == 1)
        {
            kt = 1;
            bpt = packed.blocks_per_row;
        }
        out_k_tiles = kt;
        out_bpt = bpt;
    }

    /**
     * @brief Project `live_rows` (1..16) of one 64-col NativeQuantised chunk over `[kb_start, kb_end)`
     *        at full AVX-512 / AVX2 SIMD speed across ALL 18 codebooks including compact multi-scale
     *        codebooks (`Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, etc.).
     */
    inline void projectMultiRowChunkKRangeFast(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int live_rows,
        float (*out_buf)[64],
        int chunk,
        int cols,
        int kb_start,
        int kb_end,
        ISALevel isa) noexcept
    {
        if (live_rows <= 0 || cols <= 0)
            return;
        if (kb_start >= kb_end)
        {
            for (int r = 0; r < live_rows; ++r)
                std::memset(out_buf[r], 0, static_cast<size_t>(cols) * sizeof(float));
            return;
        }
#if LLAMINAR_COMPILED_WITH_AMX
        if (cpu::native_quantised::codebook_panels_amx::canUseCodebookPanelAMX(packed, isa) &&
            !cpu::native_quantised::codebook_panels_amx::isDualScaleCodebookAMX(
                cpu::native_quantised::codebook_panels_amx::classifyCodebookPanelAMX(packed)) &&
            live_rows >= cpu::native_quantised::codebook_panels_amx::codebookPanelMinRowsAMX(packed))
        {
            CPUNativeQuantisedGemmKernel::project_multi_row_chunk_krange(
                packed, row_ptrs, live_rows, out_buf, chunk, cols, kb_start, kb_end, isa);
            return;
        }
#endif
        if (packed.usesCompactMultiScale())
        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512)
            {
                int r = 0;
                for (; r + 4 <= live_rows; r += 4)
                {
                    cpu::native_quantised::multi_scale::dispatch<16>(
                        packed,
                        std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                        chunk, kb_start, kb_end, false, cols);
                }
                if (r + 3 <= live_rows)
                {
                    cpu::native_quantised::multi_scale::dispatch<16>(
                        packed,
                        std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                        chunk, kb_start, kb_end, false, cols);
                    r += 3;
                }
                if (r + 2 <= live_rows)
                {
                    cpu::native_quantised::multi_scale::dispatch<16>(
                        packed,
                        std::array{row_ptrs[r], row_ptrs[r + 1]},
                        std::array{out_buf[r], out_buf[r + 1]},
                        chunk, kb_start, kb_end, false, cols);
                    r += 2;
                }
                for (; r < live_rows; ++r)
                {
                    cpu::native_quantised::multi_scale::dispatch<16>(
                        packed,
                        std::array{row_ptrs[r]},
                        std::array{out_buf[r]},
                        chunk, kb_start, kb_end, false, cols);
                }
                return;
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                int r = 0;
                for (; r + 2 <= live_rows; r += 2)
                {
                    cpu::native_quantised::multi_scale::avx2_compact::dispatchAVX2(
                        packed,
                        std::array{row_ptrs[r], row_ptrs[r + 1]},
                        std::array{out_buf[r], out_buf[r + 1]},
                        chunk, kb_start, kb_end, false, cols);
                }
                for (; r < live_rows; ++r)
                {
                    cpu::native_quantised::multi_scale::avx2_compact::dispatchAVX2(
                        packed,
                        std::array{row_ptrs[r]},
                        std::array{out_buf[r]},
                        chunk, kb_start, kb_end, false, cols);
                }
                return;
            }
#endif
        }
        CPUNativeQuantisedGemmKernel::project_multi_row_chunk_krange(
            packed, row_ptrs, live_rows, out_buf, chunk, cols, kb_start, kb_end, isa);
    }

    /**
     * @brief Choose row-group split count minimizing worst-case rows/core while preserving
     *        SIMD weight reuse across rows.
     */
    inline int chooseOptimalRowGroups(int total_chunks, int live_rows, int workers) noexcept
    {
        if (workers <= 1 || total_chunks <= 0 || live_rows <= 1)
            return 1;
        const int min_group_rows = (total_chunks * 2 <= workers) ? 1 : 4;
        if (live_rows < 2 * min_group_rows)
            return 1;
        const int max_g = std::min(8, live_rows / min_group_rows);
        int best_g = 1;
        int best_cost = ((total_chunks + workers - 1) / workers) * live_rows;
        for (int g = 2; g <= max_g; ++g)
        {
            const int tasks = total_chunks * g;
            const int waves = (tasks + workers - 1) / workers;
            const int max_group_rows = (live_rows + g - 1) / g;
            const int cost = waves * max_group_rows;
            if (cost < best_cost)
            {
                best_cost = cost;
                best_g = g;
            }
        }
        return best_g;
    }

    /** @brief Column-chunk slice descriptor for multi-row SingleQ8 NativeQuantised projections. */
    struct MultiRowChunkRangeDesc
    {
        const CPUNativeQuantisedPackedWeights *packed = nullptr;
        float *output = nullptr;
        int out_row_stride = 0;
        int chunk_begin = 0;
        int chunk_end = 0;
        int total_n = 0;
        int policy_n = 0;
    };

    /**
     * @brief Execute 1..N SingleQ8 NativeQuantised column-chunk ranges across `live_rows`
     *        (`1..64`) in-team with exact serial-M1 ascending K-partition reduction order.
     *
     * When `total_local_chunks < workers` and the exact serial tile config already uses
     * `k_tiles > 1` (e.g. TP-sharded `kv_proj` with 8 chunks on 28 cores), parallelizes
     * across `(chunk, k_tile)` using `project_multi_row_chunk_krange` +
     * `reduceNativeQuantisedKTilePartialsExact` so every core stays busy and weights are
     * read ONCE across all `live_rows` with 0-ULP parity. Otherwise parallelizes across
     * `(chunk, row_group)` using `project_multi_row_chunk_ordered`.
     */
    inline void runMultiRowChunkRangeBundleInTeam(
        const Q8_1Block *q8_rows,
        int live_rows,
        const MultiRowChunkRangeDesc *descs,
        int num_descs,
        std::span<float> partials,
        ISALevel isa) noexcept
    {
        if (live_rows <= 0 || num_descs <= 0)
            return;
#if LLAMINAR_COMPILED_WITH_AMX
        cpu::native_quantised::codebook_panels_amx::AMXWorkerRegionGuard mtp_amx_guard;
#endif
        const int workers = std::max(1, omp_get_num_threads());
        const int bpr = descs[0].packed->blocks_per_row;

        constexpr int kMaxPrivateBlocks = 256;
        alignas(64) Q8_1Block local_q8[kMaxPrivateBlocks];
        const Q8_1Block *row_ptrs[kMaxShiftedBranchRows];
        const int total_act_blks = live_rows * bpr;
        if (workers > 1 && total_act_blks > 0 && total_act_blks <= kMaxPrivateBlocks)
        {
            const int tid = omp_get_thread_num();
            const int start = (tid * total_act_blks) / workers;
            for (int step = 0; step < total_act_blks; ++step)
            {
                int idx = start + step;
                if (idx >= total_act_blks)
                    idx -= total_act_blks;
                local_q8[idx] = q8_rows[idx];
            }
            for (int r = 0; r < live_rows; ++r)
                row_ptrs[r] = local_q8 + static_cast<size_t>(r) * static_cast<size_t>(bpr);
        }
        else
        {
            for (int r = 0; r < live_rows; ++r)
                row_ptrs[r] = q8_rows + static_cast<size_t>(r) * static_cast<size_t>(bpr);
        }

        std::array<int, 4> chunk_ends{};
        std::array<int, 4> k_tiles{};
        std::array<int, 4> bpts{};
        int total_local_chunks = 0;
        int uniform_kt = 0;
        bool kt_uniform = true;
        for (int p = 0; p < num_descs; ++p)
        {
            const int lc = std::max(0, descs[p].chunk_end - descs[p].chunk_begin);
            total_local_chunks += lc;
            chunk_ends[static_cast<size_t>(p)] = total_local_chunks;
            resolveSerialKPartitioning(*descs[p].packed, descs[p].policy_n, workers,
                                       k_tiles[static_cast<size_t>(p)], bpts[static_cast<size_t>(p)]);
            if (p == 0)
                uniform_kt = k_tiles[0];
            else if (k_tiles[static_cast<size_t>(p)] != uniform_kt)
                kt_uniform = false;
        }
        if (total_local_chunks <= 0)
            return;

        auto map_chunk = [&](int gc, int &proj_idx, int &lc) noexcept {
            int p = 0;
            while (p + 1 < num_descs && gc >= chunk_ends[static_cast<size_t>(p)])
                ++p;
            const int prev_end = (p > 0) ? chunk_ends[static_cast<size_t>(p - 1)] : 0;
            proj_idx = p;
            lc = gc - prev_end;
        };

#if defined(__AVX2__)
        const size_t need_k_partials =
            static_cast<size_t>(total_local_chunks) * static_cast<size_t>(live_rows) *
            static_cast<size_t>(std::max(1, uniform_kt)) * 64u;
        if (isa >= ISALevel::AVX2 && kt_uniform && uniform_kt > 1 &&
            total_local_chunks < workers && partials.size() >= need_k_partials)
        {
            const int total_tasks = total_local_chunks * uniform_kt;
            float *pbase = partials.data();
#pragma omp for schedule(static, 1)
            for (int task = 0; task < total_tasks; ++task)
            {
                const int gc = task / uniform_kt;
                const int kt = task % uniform_kt;
                int p = 0, lc = 0;
                map_chunk(gc, p, lc);
                const auto &d = descs[p];
                const auto &packed = *d.packed;
                const int chunk = d.chunk_begin + lc;
                const int cols = std::min(64, d.total_n - chunk * 64);
                const int kb_start = kt * bpts[static_cast<size_t>(p)];
                const int kb_end = std::min(kb_start + bpts[static_cast<size_t>(p)], packed.blocks_per_row);
                for (int rb = 0; rb < live_rows; rb += kStripMaxRows)
                {
                    const int strip = std::min(kStripMaxRows, live_rows - rb);
                    alignas(64) float tmp[kStripMaxRows][64];
                    projectMultiRowChunkKRangeFast(
                        packed, row_ptrs + rb, strip, tmp, chunk, cols, kb_start, kb_end, isa);
                    for (int sr = 0; sr < strip; ++sr)
                    {
                        float *dst = pbase +
                            (static_cast<size_t>(gc * live_rows + rb + sr) * static_cast<size_t>(uniform_kt) +
                             static_cast<size_t>(kt)) * 64u;
                        std::memcpy(dst, tmp[sr], static_cast<size_t>(cols) * sizeof(float));
                        if (cols < 64)
                            std::memset(dst + cols, 0, static_cast<size_t>(64 - cols) * sizeof(float));
                    }
                }
            }
            const bool use_avx512 = (isa >= ISALevel::AVX512);
            const int red_tasks = total_local_chunks * live_rows;
#pragma omp for schedule(static)
            for (int rt = 0; rt < red_tasks; ++rt)
            {
                const int gc = rt / live_rows;
                const int r = rt % live_rows;
                int p = 0, lc = 0;
                map_chunk(gc, p, lc);
                const auto &d = descs[p];
                const int chunk = d.chunk_begin + lc;
                const int cols = std::min(64, d.total_n - chunk * 64);
                const float *base = pbase +
                    static_cast<size_t>(gc * live_rows + r) * static_cast<size_t>(uniform_kt) * 64u;
                float *dst = d.output + static_cast<size_t>(r) * static_cast<size_t>(d.out_row_stride) +
                             static_cast<size_t>(lc) * 64u;
                if (cols == 64)
                {
                    cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                        base, dst, 64, uniform_kt, use_avx512, d.packed->numerical_policy);
                }
                else
                {
                    alignas(64) float tmp64[64];
                    cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                        base, tmp64, 64, uniform_kt, use_avx512, d.packed->numerical_policy);
                    std::memcpy(dst, tmp64, static_cast<size_t>(cols) * sizeof(float));
                }
            }
            return;
        }
#endif

        const int row_groups = chooseOptimalRowGroups(total_local_chunks, live_rows, workers);
        const int total_tasks = total_local_chunks * row_groups;
#pragma omp for schedule(static)
        for (int task = 0; task < total_tasks; ++task)
        {
            const int gc = task / row_groups;
            const int rg = task % row_groups;
            int p = 0, lc = 0;
            map_chunk(gc, p, lc);
            const auto &d = descs[p];
            const int chunk = d.chunk_begin + lc;
            const int cols = std::min(64, d.total_n - chunk * 64);
            const int r_begin = (rg * live_rows) / row_groups;
            const int r_end = ((rg + 1) * live_rows) / row_groups;
            for (int rb = r_begin; rb < r_end; rb += kStripMaxRows)
            {
                const int strip = std::min(kStripMaxRows, r_end - rb);
                alignas(64) float out_buf[kStripMaxRows][64];
                CPUNativeQuantisedGemmKernel::project_multi_row_chunk_ordered(
                    *d.packed, row_ptrs + rb, strip, out_buf, chunk, cols,
                    k_tiles[static_cast<size_t>(p)], bpts[static_cast<size_t>(p)], isa);
                for (int sr = 0; sr < strip; ++sr)
                {
                    std::memcpy(
                        d.output + static_cast<size_t>(rb + sr) * static_cast<size_t>(d.out_row_stride) +
                            static_cast<size_t>(lc) * 64u,
                        out_buf[sr], static_cast<size_t>(cols) * sizeof(float));
                }
            }
        }
    }

    /**
     * @brief Multi-row transposed floating-point GEMV inside an active OpenMP team.
     *
     * Parallelizes over output columns (weight-row outer, `r = 0..live_rows-1` inner) so each
     * weight row stays hot in L1d and is read ONCE from DRAM across all `live_rows`, preserving
     * 0-ULP parity with serial M=1 floating GEMV.
     */
    inline bool runMultiRowFloatGemvInTeam(
        const TensorBase *input_tensor,
        const float *input_ptr,
        int live_rows,
        const ShiftedKVProjHandle &proj,
        TensorBase *output_tensor,
        float *output_ptr,
        float *rounded_a_rows,
        float *status_slot,
        DeviceWorkspaceManager *workspace,
        ISALevel isa)
    {
        if (live_rows <= 0)
            return true;
        const int N = proj.n;
        const int K = proj.k;
        if (proj.transpose_b && proj.fp_weight_data != nullptr)
        {
            if (proj.fp_operand_precision == FloatingActivationOperandPrecision::FP16RNE &&
                proj.fp_weight_type == TensorType::FP16 && rounded_a_rows != nullptr)
            {
                const int total = live_rows * K;
#pragma omp for schedule(static)
                for (int idx = 0; idx < total; ++idx)
                    rounded_a_rows[idx] = fp16_to_fp32(fp32_to_fp16(input_ptr[idx]));
#pragma omp for schedule(static)
                for (int col = 0; col < N; ++col)
                {
                    const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                    for (int r = 0; r < live_rows; ++r)
                    {
                        output_ptr[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
                            gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                                rounded_a_rows + static_cast<size_t>(r) * static_cast<size_t>(K),
                                proj.fp_weight_data, w_off, K, isa);
                    }
                }
                return true;
            }
            if (proj.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                proj.fp_operand_precision == FloatingActivationOperandPrecision::FP32)
            {
                if (proj.fp_weight_type == TensorType::FP32)
                {
                    const float *w = static_cast<const float *>(proj.fp_weight_data);
                    const bool fixed_tree = gemm::usesFixedTreeSkinnyFP32(N, K, proj.transpose_b);
                    if (fixed_tree && N <= 8)
                    {
                        const int tasks = live_rows * N;
#pragma omp for schedule(static)
                        for (int t = 0; t < tasks; ++t)
                        {
                            const int r = t / N;
                            const int col = t % N;
                            output_ptr[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
                                gemm::dotFP32FixedTreeComplete(
                                    input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                    w + static_cast<size_t>(col) * static_cast<size_t>(K), K, isa);
                        }
                        return true;
                    }
#pragma omp for schedule(static)
                    for (int col = 0; col < N; ++col)
                    {
                        const float *w_row = w + static_cast<size_t>(col) * static_cast<size_t>(K);
                        for (int r = 0; r < live_rows; ++r)
                        {
                            const float *a_row = input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K);
                            output_ptr[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
                                fixed_tree ? gemm::dotFP32FixedTreeComplete(a_row, w_row, K, isa)
                                           : dotFP32SerialFMA(a_row, w_row, K);
                        }
                    }
                    return true;
                }
                if (proj.fp_weight_type == TensorType::BF16)
                {
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (isa >= ISALevel::AVX512 && (K % 256) == 0 && (N % 4) == 0)
                    {
                        const int n_quads = N / 4;
#pragma omp for schedule(static)
                        for (int q = 0; q < n_quads; ++q)
                        {
                            const size_t w_off = static_cast<size_t>(q * 4) * static_cast<size_t>(K);
                            int r = 0;
                            for (; r + 4 <= live_rows; r += 4)
                            {
                                alignas(64) float out44[4][4];
                                gemm::dot_gpu_aligned_expert_4x4_avx512<TensorType::BF16, false, false>(
                                    input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, out44);
                                for (int rr = 0; rr < 4; ++rr)
                                    std::memcpy(output_ptr + static_cast<size_t>(r + rr) * static_cast<size_t>(N) + q * 4,
                                                out44[rr], 4u * sizeof(float));
                            }
                            for (; r < live_rows; ++r)
                            {
                                float out4[4];
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::BF16, false, false>(
                                    input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, out4);
                                std::memcpy(output_ptr + static_cast<size_t>(r) * static_cast<size_t>(N) + q * 4,
                                            out4, 4u * sizeof(float));
                            }
                        }
                        return true;
                    }
#endif
#pragma omp for schedule(static)
                    for (int col = 0; col < N; ++col)
                    {
                        const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                        for (int r = 0; r < live_rows; ++r)
                        {
                            output_ptr[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
                                gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                                    input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, isa);
                        }
                    }
                    return true;
                }
                if (proj.fp_weight_type == TensorType::FP16)
                {
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (isa >= ISALevel::AVX512 && (K % 256) == 0 && (N % 4) == 0)
                    {
                        const int n_quads = N / 4;
#pragma omp for schedule(static)
                        for (int q = 0; q < n_quads; ++q)
                        {
                            const size_t w_off = static_cast<size_t>(q * 4) * static_cast<size_t>(K);
                            int r = 0;
                            for (; r + 4 <= live_rows; r += 4)
                            {
                                alignas(64) float out44[4][4];
                                gemm::dot_gpu_aligned_expert_4x4_avx512<TensorType::FP16, false, false>(
                                    input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, out44);
                                for (int rr = 0; rr < 4; ++rr)
                                    std::memcpy(output_ptr + static_cast<size_t>(r + rr) * static_cast<size_t>(N) + q * 4,
                                                out44[rr], 4u * sizeof(float));
                            }
                            for (; r < live_rows; ++r)
                            {
                                float out4[4];
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::FP16, false, false>(
                                    input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, out4);
                                std::memcpy(output_ptr + static_cast<size_t>(r) * static_cast<size_t>(N) + q * 4,
                                            out4, 4u * sizeof(float));
                            }
                        }
                        return true;
                    }
#endif
#pragma omp for schedule(static)
                    for (int col = 0; col < N; ++col)
                    {
                        const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                        for (int r = 0; r < live_rows; ++r)
                        {
                            output_ptr[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
                                gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                                    input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, isa);
                        }
                    }
                    return true;
                }
            }
        }
        OMP_SINGLE([&]() {
            const bool ok_call = proj.engine->multiply_tensor(
                input_tensor, output_tensor, live_rows, N, K, proj.transpose_b,
                1.0f, 0.0f, nullptr, nullptr, -1, workspace);
            if (status_slot)
                *status_slot = ok_call ? 1.0f : -1.0f;
        });
        return !status_slot || *status_slot >= 0.0f;
    }

    /** @brief Merge StageBufferContract, StageBufferRequirements, and WorkspaceRequirements. */
    struct MultiRowContractedMetadata
    {
        StageBufferContract contract;
        StageBufferRequirements buffer_reqs;
        WorkspaceRequirements workspace_reqs;

        void absorb(const ComputeGraph &graph, const std::vector<std::string> &member_names, int rows)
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
                        workspace_reqs.merge(ws->getWorkspaceRequirements(rows, 0, 0));
                }
            }
        }
    };

    // =========================================================================
    // Discovery Helpers (2 <= M <= 16)
    // =========================================================================

    bool validMultiRowGEMM(const GEMMStage::Params &p, int expected_m) noexcept
    {
        if (p.m != expected_m || p.needs_allreduce || !p.output_range.empty() ||
            p.request_rows || p.projection_row_work || p.hc_short_k_read || p.gated_norm ||
            p.do_swiglu || p.bias || p.bias_tensor ||
            p.alpha != 1.0f || p.beta != 0.0f ||
            !p.prepared_store || !p.prepared_ref || !p.prepared_store->contains(*p.prepared_ref))
        {
            return false;
        }
        if (p.verifier_row_range &&
            (p.verifier_row_range->physicalRows() != expected_m ||
             p.verifier_row_range->countOwner() != nullptr))
        {
            return false;
        }
        return true;
    }

    struct MultiRowInputMixDecl
    {
        int row_count = 0;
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

    bool discoverMultiRowInputMix(const ComputeGraph &graph,
                                  const std::string &mtp_prefix,
                                  const std::string &embedding_ready,
                                  int expected_rows,
                                  MultiRowInputMixDecl &out)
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
        if (!nh_op || nh_stage->getParams().rows.capacity != expected_rows ||
            nh_stage->getParams().rows.liveRows.has_value())
            return false;

        const auto &nep = ne_stage->getParams();
        const auto &ccp = cc_stage->getParams();
        const auto &fcp = fc_stage->getParams();
        if (nep.seq_len != expected_rows || nep.subtract_one || !nep.input || !nep.output || !nep.gamma ||
            ccp.rows.physicalRows() != expected_rows || ccp.rows.countOwner() != nullptr ||
            ccp.hidden_dim != nh_op->hidden ||
            !validMultiRowGEMM(fcp, 4 * expected_rows) ||
            fcp.n != ccp.hidden_dim || fcp.k != 2 * ccp.hidden_dim)
            return false;
        if (!embedding_ready.empty() &&
            ne_node->dependencies != std::vector<std::string>{embedding_ready})
            return false;

        out.row_count = expected_rows;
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
        return out.fc_input_root != nullptr && out.fc_output_root != nullptr;
    }

    struct MultiRowHCRegionNodes
    {
        int row_count = 0;
        std::string branch_norm;
        std::string down;
        std::string read_activation;
        std::string up;
        std::string read;
        std::string injection;

        std::optional<Qwen4ExpPrimitiveStage::BranchRMSNorm> norm_op;
        GEMMStage::Params down_params;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> activation_op;
        GEMMStage::Params up_params;
        std::optional<Qwen4ExpPrimitiveStage::ResidualRead> read_op;
        std::optional<GEMMStage::Params> inject_params;

        void appendNames(std::vector<std::string> &out) const
        {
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

    bool discoverMultiRowHCRegion(const ComputeGraph &graph,
                                  const std::string &read_name,
                                  int expected_rows,
                                  MultiRowHCRegionNodes &out)
    {
        using Primitive = Qwen4ExpPrimitiveStage;
        const auto *read_node = graph.getNode(read_name);
        const auto *read_stage = read_node ? dynamic_cast<const Primitive *>(read_node->stage.get()) : nullptr;
        const auto *r = read_stage ? std::get_if<Primitive::ResidualRead>(&read_stage->getParams().operation) : nullptr;
        if (!r || read_stage->getParams().rows.capacity != expected_rows ||
            read_stage->getParams().rows.liveRows.has_value())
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
        if (norm_stage->getParams().rows.capacity != expected_rows ||
            norm_stage->getParams().rows.liveRows.has_value() ||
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
                        if (prim->getParams().rows.capacity != expected_rows ||
                            prim->getParams().rows.liveRows.has_value())
                            return false;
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
        if (!down_stage || !validMultiRowGEMM(down_stage->getParams(), expected_rows) ||
            !validMultiRowGEMM(up_stage->getParams(), expected_rows))
            return false;

        for (const auto &name : graph.getExecutionOrder())
        {
            const auto *node = graph.getNode(name);
            const auto *p = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
            if (!p || p == down_stage || p == up_stage)
                continue;
            const auto &a = p->getParams();
            if (a.A == norm_op.output.tensor && a.n == 4 && a.k == 4 * norm_op.hidden &&
                validMultiRowGEMM(a, expected_rows) &&
                node->dependencies == std::vector<std::string>{out.branch_norm} &&
                name != graph.terminalNode())
            {
                if (!out.injection.empty())
                    return false;
                out.injection = name;
                out.inject_params = a;
            }
        }

        out.row_count = expected_rows;
        out.read = read_name;
        out.norm_op.emplace(norm_op);
        out.down_params = down_stage->getParams();
        if (act_stage)
            out.activation_op.emplace(std::get<Primitive::ResidualDown>(act_stage->getParams().operation));
        out.up_params = up_stage->getParams();
        out.read_op.emplace(*r);
        return true;
    }

    // =========================================================================
    // Multi-Row InputMix Executor (`4*M` branch rows in ONE retained team)
    // =========================================================================

    class MultiRowInputMixExecutor final
    {
    public:
        MultiRowInputMixExecutor(const MultiRowInputMixDecl &decl, ITPContext *tp_ctx)
            : decl_(decl), tp_ctx_(tp_ctx), row_count_(decl.row_count), fc_rows_(4 * decl.row_count)
        {
            fc_.bindFromGEMMParams(decl_.fc_params);
            const int H = decl_.concat_params->hidden_dim;
            const int blocks_k = (2 * H + 31) / 32;
            fc_q8_.resize(static_cast<size_t>(fc_rows_) * static_cast<size_t>(blocks_k));
            if (fc_.isTwoTermQ8Native())
                fc_res_q8_.resize(fc_q8_.size());
            if (tp_ctx_ && tp_ctx_->hasFastInTeamShmemAllgather())
            {
                tp_degree_ = tp_ctx_->degree();
                tp_rank_ = tp_ctx_->myIndex();
                if (fc_.isSingleQ8Native() && (H % (64 * tp_degree_)) == 0)
                {
                    tp_sharded_fc_ = true;
                    const int local_n = H / tp_degree_;
                    local_fc_out_.resize(static_cast<size_t>(fc_rows_) * static_cast<size_t>(local_n));
                    gather_fc_tmp_.resize(static_cast<size_t>(tp_degree_) * local_fc_out_.size());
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

        void prepareForWorkers(int workers)
        {
            if (!fc_.isSingleQ8Native())
                return;
            const int H = decl_.concat_params->hidden_dim;
            const int total_chunks = (H + 63) / 64;
            const int local_chunks = tp_sharded_fc_ ? (total_chunks / tp_degree_) : total_chunks;
            int kt = 1, bpt = 1;
            resolveSerialKPartitioning(fc_.native_engine->packedWeights(), fc_.policy_n, workers, kt, bpt);
            if (kt > 1 && local_chunks < workers)
            {
                const size_t need = static_cast<size_t>(local_chunks) * static_cast<size_t>(fc_rows_) *
                                    static_cast<size_t>(kt) * 64u;
                if (fc_partials_.size() < need)
                    fc_partials_.resize(need);
            }
        }

        bool executeInTeam(const ResolvedPointers &p,
                           float *rounded_a_rows,
                           DeviceWorkspaceManager *workspace,
                           ISALevel isa,
                           std::atomic<bool> &ok_flag)
        {
            const int M = row_count_;
            const int R = fc_rows_;
            const int H = decl_.concat_params->hidden_dim;
            const int K = 2 * H;
            const int blocks_h = H / 32;
            const int blocks_k = (K + 31) / 32;
            const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
            const bool fc_native = fc_.isSingleQ8Native() && (H % 64) == 0;
            const auto fc_policy = fc_native
                ? fc_.native_engine->packedWeights().numerical_policy
                : CPUProjectionNumericalPolicy::BackendNative;

            // 1. Single-barrier parallel InputMix: `4*M` hidden branches + `M` embeddings ->
            //    `concat[4*M, 2*H]` + pre-quantized `fc_q8_[4*M, K/32]` directly from L1d.
            const int mix_tasks = R + M;
#pragma omp for schedule(static)
            for (int t = 0; t < mix_tasks; ++t)
            {
                if (t < R)
                {
                    const int b = t & 3;
                    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(H);
                    const size_t gain_off = static_cast<size_t>(b) * static_cast<size_t>(H);
                    float *nh_dst = p.norm_hidden_out + row_off;
                    qwen4exp::cpu_detail::normalizeBranch(
                        H, decl_.norm_hidden_op->epsilon,
                        p.hidden_in + row_off, p.hidden_gain + gain_off, nh_dst, vectorWidth);
                    float *cc_hi = p.concat_out + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(H);
                    std::memcpy(cc_hi, nh_dst, static_cast<size_t>(H) * sizeof(float));
                    if (fc_native)
                    {
                        Q8_1Block *row_q8 =
                            fc_q8_.data() + static_cast<size_t>(t) * static_cast<size_t>(blocks_k) + blocks_h;
                        const int pairs = H / 64;
                        for (int pr = 0; pr < pairs; ++pr)
                        {
                            cpu::native_quantised::quantizeTwoActivationBlocks(
                                nh_dst + pr * 64, row_q8[pr * 2], row_q8[pr * 2 + 1], fc_policy);
                        }
                    }
                }
                else
                {
                    const int r = t - R;
                    const size_t emb_off = static_cast<size_t>(r) * static_cast<size_t>(H);
                    float *ne_dst = p.norm_emb_out + emb_off;
                    primitives::rmsnorm_fused_vectorized_row(
                        p.emb_in + emb_off, p.emb_gain, ne_dst, static_cast<size_t>(H), decl_.norm_emb_params.eps);
                    for (int b = 0; b < 4; ++b)
                    {
                        std::memcpy(
                            p.concat_out + static_cast<size_t>(r * 4 + b) * static_cast<size_t>(K),
                            ne_dst, static_cast<size_t>(H) * sizeof(float));
                    }
                    if (fc_native)
                    {
                        const int pairs = H / 64;
                        Q8_1Block *emb_q8 =
                            fc_q8_.data() + static_cast<size_t>(r * 4) * static_cast<size_t>(blocks_k);
                        for (int pr = 0; pr < pairs; ++pr)
                        {
                            cpu::native_quantised::quantizeTwoActivationBlocks(
                                ne_dst + pr * 64, emb_q8[pr * 2], emb_q8[pr * 2 + 1], fc_policy);
                        }
                        for (int b = 1; b < 4; ++b)
                        {
                            std::memcpy(
                                fc_q8_.data() + static_cast<size_t>(r * 4 + b) * static_cast<size_t>(blocks_k),
                                emb_q8, static_cast<size_t>(blocks_h) * sizeof(Q8_1Block));
                        }
                    }
                }
            }

            // 2. Weight-reused TP-sharded `4*M`-row `mtp0_fc` + ONE batched `ShmemSpin` AG.
            if (fc_.isSingleQ8Native())
            {
                if (!fc_native)
                {
                    quantizeRowsToQ8InTeam(p.concat_out, fc_q8_.data(), R, K,
                                           fc_.native_engine->packedWeights().numerical_policy);
                }
                const int total_chunks = (H + 63) / 64;
                const int local_chunks = tp_sharded_fc_ ? (total_chunks / tp_degree_) : total_chunks;
                const int chunk_start = tp_sharded_fc_ ? (tp_rank_ * local_chunks) : 0;
                const int local_n = tp_sharded_fc_ ? (H / tp_degree_) : H;
                float *dst_base = tp_sharded_fc_ ? local_fc_out_.data() : p.projected_out;

                const MultiRowChunkRangeDesc desc{
                    .packed = &fc_.native_engine->packedWeights(),
                    .output = dst_base,
                    .out_row_stride = local_n,
                    .chunk_begin = chunk_start,
                    .chunk_end = chunk_start + local_chunks,
                    .total_n = H,
                    .policy_n = fc_.policy_n};
                runMultiRowChunkRangeBundleInTeam(
                    fc_q8_.data(), R, &desc, 1,
                    std::span<float>(fc_partials_.data(), fc_partials_.size()), isa);

                if (tp_sharded_fc_)
                {
                    if (!collectiveAllgatherFloatsInTeam(
                            tp_ctx_, local_fc_out_.data(), gather_fc_tmp_.data(),
                            static_cast<size_t>(R) * static_cast<size_t>(local_n), ok_flag))
                    {
                        return false;
                    }
                    const int unpack_tasks = R * tp_degree_;
#pragma omp for schedule(static)
                    for (int task = 0; task < unpack_tasks; ++task)
                    {
                        const int row = task / tp_degree_;
                        const int rk = task % tp_degree_;
                        const float *src = gather_fc_tmp_.data() +
                            (static_cast<size_t>(rk) * static_cast<size_t>(R) + static_cast<size_t>(row)) *
                                static_cast<size_t>(local_n);
                        float *dst = p.projected_out +
                            static_cast<size_t>(row) * static_cast<size_t>(H) +
                            static_cast<size_t>(rk) * static_cast<size_t>(local_n);
                        std::memcpy(dst, src, static_cast<size_t>(local_n) * sizeof(float));
                    }
                }
            }
            else if (fc_.isTwoTermQ8Native())
            {
                if (omp_get_thread_num() == 0)
                    fc_q8_epoch_.store(fc_q8_epoch_.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
#pragma omp barrier
                const std::uint64_t ep = fc_q8_epoch_.load(std::memory_order_relaxed);
                cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                    fc_.native_engine->packedWeights(), p.concat_out, p.projected_out,
                    DeviceRowRange::fullyActive(R),
                    std::span<Q8_1Block>(fc_q8_.data(), fc_q8_.size()),
                    std::span<Q8_1Block>(fc_res_q8_.data(), fc_res_q8_.size()),
                    &fc_q8_failed_epoch_, ep);
                if (fc_q8_failed_epoch_.load(std::memory_order_relaxed) == ep)
                    return false;
            }
            else
            {
                if (!runMultiRowFloatGemvInTeam(
                        p.fc_a_tensor, p.concat_out, R, fc_, p.fc_c_tensor, p.projected_out,
                        rounded_a_rows, &float_status_, workspace, isa))
                {
                    return false;
                }
            }
            return true;
        }

        int maxFloatK() const noexcept { return fc_.k; }
        int fcRows() const noexcept { return fc_rows_; }

    private:
        MultiRowInputMixDecl decl_;
        ITPContext *tp_ctx_ = nullptr;
        int row_count_ = 0;
        int fc_rows_ = 0;
        ShiftedKVProjHandle fc_;
        AlignedVector<Q8_1Block> fc_q8_;
        AlignedVector<Q8_1Block> fc_res_q8_;
        AlignedVector<float> fc_partials_;
        int tp_degree_ = 1;
        int tp_rank_ = 0;
        bool tp_sharded_fc_ = false;
        AlignedVector<float> local_fc_out_;
        AlignedVector<float> gather_fc_tmp_;
        std::atomic<std::uint64_t> fc_q8_epoch_{0};
        std::atomic<std::uint64_t> fc_q8_failed_epoch_{0};
        float float_status_ = 1.0f;
    };

    // =========================================================================
    // Multi-Row HC Attn Prefix Executor (`M` rows in ONE retained team)
    // =========================================================================

    class MultiRowHCLocalPrefix final
    {
    public:
        MultiRowHCLocalPrefix(DeviceId device, const MultiRowHCRegionNodes &region, ITPContext *tp_ctx)
            : row_count_(region.row_count),
              norm_op_(*region.norm_op),
              down_params_(region.down_params),
              act_op_(region.activation_op),
              up_params_(region.up_params),
              read_op_(*region.read_op),
              inject_params_(region.inject_params),
              tp_ctx_(tp_ctx),
              qwen4exp_kernels_(llaminar::v2::kernels::KernelFactory::createQwen4Exp(device))
        {
            requireMR(qwen4exp_kernels_ != nullptr, "MTP0 multi-row HC prefix requires CPU Qwen4Exp kernels");
            down_.bindFromGEMMParams(down_params_);
            up_.bindFromGEMMParams(up_params_);
            if (inject_params_)
                inject_.bindFromGEMMParams(*inject_params_);
            const size_t M = static_cast<size_t>(row_count_);
            norm_q8_.resize(M * static_cast<size_t>((4 * norm_op_.hidden + 31) / 32));
            if (down_.isTwoTermQ8Native())
                norm_res_q8_.resize(norm_q8_.size());
            up_primary_q8_.resize(M * static_cast<size_t>((up_.k + 31) / 32));
            up_residual_q8_.resize(up_primary_q8_.size());
            if (up_.isTwoTermQ8Native() && (up_params_.hc_residual_down || act_op_.has_value()))
            {
                cpu::native_quantised::validateCPUQ8ResidualSource(
                    up_.native_engine->packedWeights(), row_count_, up_.n, up_.k);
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
                {
                    const size_t local_dn = static_cast<size_t>(down_.n / tp_degree_);
                    local_hc_act_.resize(M * local_dn);
                    gathered_hc_act_.resize(static_cast<size_t>(tp_degree_) * M * local_dn);
                }
                if (tp_sharded_up_)
                {
                    const size_t local_h = static_cast<size_t>(read_op_.hidden / tp_degree_);
                    local_mixed_.resize(M * local_h);
                    gathered_mixed_.resize(static_cast<size_t>(tp_degree_) * M * local_h);
                }
            }
        }

        void prepareForWorkers(int workers)
        {
            if (!down_.isSingleQ8Native())
                return;
            const auto &down_packed = down_.native_engine->packedWeights();
            const int down_n_chunks = (down_.n + 63) / 64;
            const int local_down_chunks = tp_sharded_down_ ? (down_n_chunks / tp_degree_) : down_n_chunks;
            int down_k_tiles = 1, down_bpt = 1;
            resolveSerialKPartitioning(down_packed, down_.policy_n, workers, down_k_tiles, down_bpt);
            int down_k_sub = 1;
            if (tp_sharded_down_ && local_down_chunks * down_k_tiles < workers)
            {
                while (down_k_sub < 4 && local_down_chunks * down_k_tiles * down_k_sub < workers &&
                       (down_bpt / (down_k_sub * 2)) >= 4)
                    down_k_sub *= 2;
            }
            const int eff_down_k_tiles = down_k_tiles * down_k_sub;
            const size_t need =
                static_cast<size_t>(local_down_chunks) * static_cast<size_t>(row_count_) *
                static_cast<size_t>(eff_down_k_tiles) * 64u;
            if (down_partials_.size() < need)
                down_partials_.resize(need);
        }

        struct ResolvedPointers
        {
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
            p.norm_input = bindingConstFloatPtr(norm_op_.input);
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
            bool fused_completed = false;
        };

        bool executeInTeam(const ResolvedPointers &ptrs,
                           float *rounded_a_rows,
                           DeviceWorkspaceManager *workspace,
                           ISALevel isa,
                           PostReadQuant *post_quant = nullptr)
        {
            const int live_rows = row_count_;
            const int hidden = norm_op_.hidden;
            const int vectorWidth = qwen4exp::cpu_detail::vectorWidth();
            const bool share_norm_q8 =
                down_.isSingleQ8Native() && inject_params_ && inject_.isSingleQ8Native() &&
                down_.native_engine->packedWeights().numerical_policy ==
                    inject_.native_engine->packedWeights().numerical_policy;
            const bool fuse_norm_q8 =
                down_.isSingleQ8Native() && (hidden % 64) == 0 &&
                (!inject_params_ || !inject_.isSingleQ8Native() || share_norm_q8);

            if (omp_get_thread_num() == 0)
            {
                fused_hc_failed_.store(false, std::memory_order_relaxed);
                hc_q8_epoch_.store(hc_q8_epoch_.load(std::memory_order_relaxed) + 4u, std::memory_order_relaxed);
            }

            // 1. Parallel `BranchRMSNorm` [+ fused `norm_q8_` in L1d] across `(row, branch)`.
            const int total_branches = live_rows * 4;
            const int pairs_per_branch = hidden / 64;
            const int blocks_per_branch = hidden / 32;
            const int bpr_norm = (4 * hidden + 31) / 32;
            const auto down_policy = down_.isSingleQ8Native()
                ? down_.native_engine->packedWeights().numerical_policy
                : CPUProjectionNumericalPolicy::BackendNative;
#pragma omp for schedule(static)
            for (int rb = 0; rb < total_branches; ++rb)
            {
                const int r = rb >> 2;
                const int branch = rb & 3;
                const size_t row_base = static_cast<size_t>(r) * static_cast<size_t>(4 * hidden);
                const size_t ch_off = static_cast<size_t>(branch) * static_cast<size_t>(hidden);
                float *norm_dst = ptrs.norm_output + row_base + ch_off;
                qwen4exp::cpu_detail::normalizeBranch(
                    hidden, norm_op_.epsilon,
                    ptrs.norm_input + row_base + ch_off,
                    ptrs.gain + ch_off, norm_dst, vectorWidth);
                if (fuse_norm_q8)
                {
                    Q8_1Block *row_q8 = norm_q8_.data() + static_cast<size_t>(r) * static_cast<size_t>(bpr_norm);
                    const int kb_base = branch * blocks_per_branch;
                    for (int p = 0; p < pairs_per_branch; ++p)
                    {
                        const int kb = kb_base + p * 2;
                        cpu::native_quantised::quantizeTwoActivationBlocks(
                            norm_dst + p * 64, row_q8[kb], row_q8[kb + 1], down_policy);
                    }
                }
            }

            bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            use_avx512 = (isa >= ISALevel::AVX512);
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
            const auto q8_isa = cpu::native_quantised::neon_execution::instruction(
                cpu::native_quantised::ISAPath::AUTO);
#else
            const bool q8_isa = use_avx512;
#endif

            // 2. Multi-row TP-sharded `hc_down` + `ResidualDown` + `TwoTermQ8` + `hc_up`.
            bool fused_middle_done = false;
            bool used_tp_sharded_up = false;
#if defined(__AVX2__)
            constexpr int kMaxFusedLowRank = 512;
            if (fuse_norm_q8 && isa >= ISALevel::AVX2 &&
                up_.isTwoTermQ8Native() && (up_params_.hc_residual_down || act_op_.has_value()) &&
                up_two_term_validated_ && ptrs.activated_out != nullptr &&
                down_.n == up_.k && down_.n > 0 && down_.n <= kMaxFusedLowRank && (down_.n % 64) == 0)
            {
                const auto &down_packed = down_.native_engine->packedWeights();
                const auto &up_packed = up_.native_engine->packedWeights();
                const int nt = std::max(1, omp_get_num_threads());
                int down_k_tiles = 1, down_bpt = 1;
                resolveSerialKPartitioning(down_packed, down_.policy_n, nt, down_k_tiles, down_bpt);
                if (down_k_tiles > 1)
                {
                    const int down_n = down_.n;
                    const int down_n_chunks = down_n / 64;
                    const int local_down_chunks = tp_sharded_down_ ? (down_n_chunks / tp_degree_) : down_n_chunks;
                    const int down_chunk_start = tp_sharded_down_ ? (tp_rank_ * local_down_chunks) : 0;
                    const int down_k_blocks = down_packed.blocks_per_row;
                    int down_k_sub = 1;
                    if (tp_sharded_down_ && local_down_chunks * down_k_tiles < nt)
                    {
                        while (down_k_sub < 4 && local_down_chunks * down_k_tiles * down_k_sub < nt &&
                               (down_bpt / (down_k_sub * 2)) >= 4)
                            down_k_sub *= 2;
                    }
                    const int eff_down_k_tiles = down_k_tiles * down_k_sub;
                    const int total_down_tasks = local_down_chunks * eff_down_k_tiles;
                    const size_t needed_partials =
                        static_cast<size_t>(local_down_chunks) * static_cast<size_t>(live_rows) *
                        static_cast<size_t>(eff_down_k_tiles) * 64u;

                    if (down_partials_.size() >= needed_partials)
                    {
                        const Q8_1Block *row_ptrs[kMaxShiftedRows];
                        for (int r = 0; r < live_rows; ++r)
                            row_ptrs[r] = norm_q8_.data() + static_cast<size_t>(r) * static_cast<size_t>(bpr_norm);

                        const bool inject_is_q8 = inject_params_ && share_norm_q8 && inject_.n <= 64;
                        const int extra_inj_task = inject_is_q8 ? 1 : 0;
#pragma omp for schedule(static, 1)
                        for (int task = 0; task < total_down_tasks + extra_inj_task; ++task)
                        {
                            if (task == total_down_tasks)
                            {
                                const auto &inj_packed = inject_.native_engine->packedWeights();
                                alignas(64) float inj_tmp[kMaxShiftedRows][64];
                                projectMultiRowChunkKRangeFast(
                                    inj_packed, row_ptrs, live_rows, inj_tmp, 0, inject_.n,
                                    0, inj_packed.blocks_per_row, isa);
                                for (int r = 0; r < live_rows; ++r)
                                    std::memcpy(ptrs.inject_out + static_cast<size_t>(r) * static_cast<size_t>(inject_.n),
                                                inj_tmp[r], static_cast<size_t>(inject_.n) * sizeof(float));
                                continue;
                            }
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
                            alignas(64) float tmp[kMaxShiftedRows][64];
                            projectMultiRowChunkKRangeFast(
                                down_packed, row_ptrs, live_rows, tmp, chunk_idx, 64, kb_start, kb_end, isa);
                            for (int r = 0; r < live_rows; ++r)
                            {
                                float *dst = down_partials_.data() +
                                    (static_cast<size_t>(lc * live_rows + r) * static_cast<size_t>(eff_down_k_tiles) +
                                     static_cast<size_t>(ekt)) * 64u;
                                std::memcpy(dst, tmp[r], 64u * sizeof(float));
                            }
                        }

                        if (inject_params_ && !inject_is_q8)
                        {
                            if (inject_.isSingleQ8Native())
                            {
                                const MultiRowChunkRangeDesc idesc{
                                    .packed = &inject_.native_engine->packedWeights(),
                                    .output = ptrs.inject_out, .out_row_stride = inject_.n,
                                    .chunk_begin = 0, .chunk_end = (inject_.n + 63) / 64,
                                    .total_n = inject_.n, .policy_n = inject_.policy_n};
                                runMultiRowChunkRangeBundleInTeam(norm_q8_.data(), live_rows, &idesc, 1, {}, isa);
                            }
                            else if (!runMultiRowFloatGemvInTeam(
                                         norm_op_.output.tensor, ptrs.norm_output, live_rows,
                                         inject_, ptrs.inject_c_tensor, ptrs.inject_out,
                                         rounded_a_rows, &float_status_, workspace, isa))
                            {
                                return false;
                            }
                        }

                        const int up_bpr = up_packed.blocks_per_row;
                        const int local_down_n = local_down_chunks * 64;
                        constexpr int kMaxPrivateUpBlocks = 128;
                        alignas(64) Q8_1Block local_up_p[kMaxPrivateUpBlocks];
                        alignas(64) Q8_1Block local_up_r[kMaxPrivateUpBlocks];
                        const Q8_1Block *up_p_ptr = up_primary_q8_.data();
                        const Q8_1Block *up_r_ptr = up_residual_q8_.data();
                        const size_t total_up_blks = static_cast<size_t>(live_rows) * static_cast<size_t>(up_bpr);
                        if (tp_sharded_down_)
                        {
                            if (live_rows <= 12 && static_cast<int>(total_up_blks) <= kMaxPrivateUpBlocks)
                            {
                                if (omp_get_thread_num() == 0)
                                {
                                    for (int r = 0; r < live_rows; ++r)
                                    {
                                        float *d_row = ptrs.down_out + static_cast<size_t>(r) * static_cast<size_t>(down_n);
                                        float *a_row = ptrs.activated_out + static_cast<size_t>(r) * static_cast<size_t>(down_n);
                                        for (int lc = 0; lc < local_down_chunks; ++lc)
                                        {
                                            const int chunk_idx = down_chunk_start + lc;
                                            const int col_base = chunk_idx * 64;
                                            const float *base = down_partials_.data() +
                                                static_cast<size_t>(lc * live_rows + r) * static_cast<size_t>(eff_down_k_tiles) * 64u;
                                            cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                                                base, d_row + col_base, 64, eff_down_k_tiles,
                                                use_avx512, down_packed.numerical_policy);
                                            qwen4exp::cpu_detail::residualDownChannels(
                                                d_row, a_row, col_base, col_base + 64, vectorWidth);
                                            std::memcpy(
                                                local_hc_act_.data() + static_cast<size_t>(r) * static_cast<size_t>(local_down_n) +
                                                    static_cast<size_t>(lc) * 64u,
                                                a_row + col_base, 64u * sizeof(float));
                                        }
                                    }
                                }
                                if (!tp_ctx_->allgatherFloats(
                                        local_hc_act_.data(), gathered_hc_act_.data(),
                                        static_cast<size_t>(live_rows * local_down_n)))
                                    return false;
                                const int tid_q = omp_get_thread_num();
                                const int nt_q = std::max(1, omp_get_num_threads());
                                const int total_blks_i = static_cast<int>(total_up_blks);
                                const int start_b = (tid_q * total_blks_i) / nt_q;
                                bool local_failed = false;
                                for (int step = 0; step < total_blks_i; ++step)
                                {
                                    int bi = start_b + step;
                                    if (bi >= total_blks_i)
                                        bi -= total_blks_i;
                                    const int r = bi / up_bpr;
                                    const int blk = bi % up_bpr;
                                    const int chunk_idx = blk / 2;
                                    const int src_rank = chunk_idx / local_down_chunks;
                                    const int lc = chunk_idx % local_down_chunks;
                                    const float *src = gathered_hc_act_.data() +
                                        (static_cast<size_t>(src_rank * live_rows + r) * static_cast<size_t>(local_down_n) +
                                         static_cast<size_t>(lc) * 64u + static_cast<size_t>(blk & 1) * 32u);
                                    if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                            src, local_up_p[bi], local_up_r[bi],
                                            up_packed.numerical_policy, use_avx512))
                                    {
                                        local_failed = true;
                                    }
                                }
                                const int q_tasks = live_rows * tp_degree_ * local_down_chunks;
                                for (int t = tid_q; t < q_tasks; t += nt_q)
                                {
                                    const int r = t / (tp_degree_ * local_down_chunks);
                                    const int rem = t % (tp_degree_ * local_down_chunks);
                                    const int src_rank = rem / local_down_chunks;
                                    if (src_rank == tp_rank_)
                                        continue;
                                    const int lc = rem % local_down_chunks;
                                    const int chunk_idx = src_rank * local_down_chunks + lc;
                                    const float *src = gathered_hc_act_.data() +
                                        (static_cast<size_t>(src_rank * live_rows + r) * static_cast<size_t>(local_down_n) +
                                         static_cast<size_t>(lc) * 64u);
                                    float *dst_act = ptrs.activated_out +
                                        static_cast<size_t>(r) * static_cast<size_t>(down_n) +
                                        static_cast<size_t>(chunk_idx) * 64u;
                                    std::memcpy(dst_act, src, 64u * sizeof(float));
                                }
                                if (local_failed)
                                    return false;
                                up_p_ptr = local_up_p;
                                up_r_ptr = local_up_r;
                            }
                            else
                            {
                                const int red_tasks = live_rows * local_down_chunks;
#pragma omp for schedule(static)
                                for (int t = 0; t < red_tasks; ++t)
                                {
                                    const int r = t / local_down_chunks;
                                    const int lc = t % local_down_chunks;
                                    const int chunk_idx = down_chunk_start + lc;
                                    const int col_base = chunk_idx * 64;
                                    const float *base = down_partials_.data() +
                                        static_cast<size_t>(lc * live_rows + r) * static_cast<size_t>(eff_down_k_tiles) * 64u;
                                    float *d_row = ptrs.down_out + static_cast<size_t>(r) * static_cast<size_t>(down_n);
                                    float *a_row = ptrs.activated_out + static_cast<size_t>(r) * static_cast<size_t>(down_n);
                                    cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                                        base, d_row + col_base, 64, eff_down_k_tiles,
                                        use_avx512, down_packed.numerical_policy);
                                    qwen4exp::cpu_detail::residualDownChannels(
                                        d_row, a_row, col_base, col_base + 64, vectorWidth);
                                    std::memcpy(
                                        local_hc_act_.data() + static_cast<size_t>(r) * static_cast<size_t>(local_down_n) +
                                            static_cast<size_t>(lc) * 64u,
                                        a_row + col_base, 64u * sizeof(float));
                                }
                                if (!tp_ctx_->allgatherFloats(
                                        local_hc_act_.data(), gathered_hc_act_.data(),
                                        static_cast<size_t>(live_rows * local_down_n)))
                                    return false;
                                const int q_tasks = live_rows * tp_degree_ * local_down_chunks;
#pragma omp for schedule(static)
                                for (int t = 0; t < q_tasks; ++t)
                                {
                                    const int r = t / (tp_degree_ * local_down_chunks);
                                    const int rem = t % (tp_degree_ * local_down_chunks);
                                    const int src_rank = rem / local_down_chunks;
                                    const int lc = rem % local_down_chunks;
                                    const int chunk_idx = src_rank * local_down_chunks + lc;
                                    const float *src = gathered_hc_act_.data() +
                                        (static_cast<size_t>(src_rank * live_rows + r) * static_cast<size_t>(local_down_n) +
                                         static_cast<size_t>(lc) * 64u);
                                    float *dst_act = ptrs.activated_out +
                                        static_cast<size_t>(r) * static_cast<size_t>(down_n) +
                                        static_cast<size_t>(chunk_idx) * 64u;
                                    if (src_rank != tp_rank_)
                                        std::memcpy(dst_act, src, 64u * sizeof(float));
                                    const size_t blk_base =
                                        static_cast<size_t>(r) * static_cast<size_t>(up_bpr) +
                                        static_cast<size_t>(chunk_idx * 2);
                                    if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                            src, up_primary_q8_[blk_base], up_residual_q8_[blk_base],
                                            up_packed.numerical_policy, use_avx512) ||
                                        !cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                            src + 32, up_primary_q8_[blk_base + 1u], up_residual_q8_[blk_base + 1u],
                                            up_packed.numerical_policy, use_avx512))
                                    {
                                        fused_hc_failed_.store(true, std::memory_order_relaxed);
                                    }
                                }
                                if (fused_hc_failed_.load(std::memory_order_relaxed))
                                    return false;
                            }
                        }
                        else
                        {
                            const int red_tasks = live_rows * down_n_chunks;
#pragma omp for schedule(static)
                            for (int t = 0; t < red_tasks; ++t)
                            {
                                const int r = t / down_n_chunks;
                                const int c = t % down_n_chunks;
                                const int col_base = c * 64;
                                const float *base = down_partials_.data() +
                                    static_cast<size_t>(c * live_rows + r) * static_cast<size_t>(eff_down_k_tiles) * 64u;
                                float *d_row = ptrs.down_out + static_cast<size_t>(r) * static_cast<size_t>(down_n);
                                float *a_row = ptrs.activated_out + static_cast<size_t>(r) * static_cast<size_t>(down_n);
                                cpu::native_quantised::reduceNativeQuantisedKTilePartialsExact(
                                    base, d_row + col_base, 64, eff_down_k_tiles,
                                    use_avx512, down_packed.numerical_policy);
                                qwen4exp::cpu_detail::residualDownChannels(
                                    d_row, a_row, col_base, col_base + 64, vectorWidth);
                                const size_t blk_base =
                                    static_cast<size_t>(r) * static_cast<size_t>(up_bpr) +
                                    static_cast<size_t>(c * 2);
                                if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                        a_row + col_base, up_primary_q8_[blk_base], up_residual_q8_[blk_base],
                                        up_packed.numerical_policy, use_avx512) ||
                                    !cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                        a_row + col_base + 32, up_primary_q8_[blk_base + 1u], up_residual_q8_[blk_base + 1u],
                                        up_packed.numerical_policy, use_avx512))
                                {
                                    fused_hc_failed_.store(true, std::memory_order_relaxed);
                                }
                            }
                            if (fused_hc_failed_.load(std::memory_order_relaxed))
                                return false;
                        }

                        if (tp_sharded_up_)
                        {
                            const int branch_chunks = hidden / 64;
                            const int local_chunks_per_branch = branch_chunks / tp_degree_;
                            cpu::native_quantised::cpuQ8ResidualProjectionBranchSliceWorkshare(
                                up_packed, ptrs.up_out, live_rows,
                                std::span<const Q8_1Block>(up_p_ptr, total_up_blks),
                                std::span<const Q8_1Block>(up_r_ptr, total_up_blks),
                                q8_isa, 4, branch_chunks,
                                tp_rank_ * local_chunks_per_branch, local_chunks_per_branch, false);
                            used_tp_sharded_up = true;
                        }
                        else
                        {
                            cpu::native_quantised::cpuQ8ResidualProjectionWorkshare(
                                up_packed, ptrs.up_out, live_rows,
                                std::span<const Q8_1Block>(up_p_ptr, total_up_blks),
                                std::span<const Q8_1Block>(up_r_ptr, total_up_blks),
                                q8_isa);
                        }
                        fused_middle_done = true;
                    }
                }
            }
#endif

            if (!fused_middle_done)
            {
                const std::uint64_t hc_epoch = hc_q8_epoch_.load(std::memory_order_relaxed);
                if (down_.isSingleQ8Native())
                {
                    if (!fuse_norm_q8)
                        quantizeRowsToQ8InTeam(ptrs.norm_output, norm_q8_.data(), live_rows, down_.k, down_policy);
                    std::array<MultiRowChunkRangeDesc, 2> descs{};
                    int nd = 0;
                    descs[nd++] = {.packed = &down_.native_engine->packedWeights(),
                                   .output = ptrs.down_out, .out_row_stride = down_.n,
                                   .chunk_begin = 0, .chunk_end = (down_.n + 63) / 64,
                                   .total_n = down_.n, .policy_n = down_.policy_n};
                    if (share_norm_q8)
                    {
                        descs[nd++] = {.packed = &inject_.native_engine->packedWeights(),
                                       .output = ptrs.inject_out, .out_row_stride = inject_.n,
                                       .chunk_begin = 0, .chunk_end = (inject_.n + 63) / 64,
                                       .total_n = inject_.n, .policy_n = inject_.policy_n};
                    }
                    runMultiRowChunkRangeBundleInTeam(norm_q8_.data(), live_rows, descs.data(), nd, {}, isa);
                }
                else if (down_.isTwoTermQ8Native())
                {
                    cpu::native_quantised::cpuQ8ResidualCorrectedProjection(
                        down_.native_engine->packedWeights(), ptrs.norm_output, ptrs.down_out,
                        DeviceRowRange::fullyActive(live_rows),
                        std::span<Q8_1Block>(norm_q8_.data(), norm_q8_.size()),
                        std::span<Q8_1Block>(norm_res_q8_.data(), norm_res_q8_.size()),
                        &hc_q8_failed_epoch_, hc_epoch + 1u);
                    if (hc_q8_failed_epoch_.load(std::memory_order_relaxed) == hc_epoch + 1u)
                        return false;
                }
                else if (!runMultiRowFloatGemvInTeam(
                             norm_op_.output.tensor, ptrs.norm_output, live_rows,
                             down_, ptrs.down_c_tensor, ptrs.down_out,
                             rounded_a_rows, &float_status_, workspace, isa))
                {
                    return false;
                }

                if (inject_params_ && !share_norm_q8)
                {
                    if (inject_.isSingleQ8Native())
                    {
                        quantizeRowsToQ8InTeam(ptrs.norm_output, norm_q8_.data(), live_rows, inject_.k,
                                               inject_.native_engine->packedWeights().numerical_policy);
                        const MultiRowChunkRangeDesc d{
                            .packed = &inject_.native_engine->packedWeights(),
                            .output = ptrs.inject_out, .out_row_stride = inject_.n,
                            .chunk_begin = 0, .chunk_end = (inject_.n + 63) / 64,
                            .total_n = inject_.n, .policy_n = inject_.policy_n};
                        runMultiRowChunkRangeBundleInTeam(norm_q8_.data(), live_rows, &d, 1, {}, isa);
                    }
                    else if (!runMultiRowFloatGemvInTeam(
                                 norm_op_.output.tensor, ptrs.norm_output, live_rows,
                                 inject_, ptrs.inject_c_tensor, ptrs.inject_out,
                                 rounded_a_rows, &float_status_, workspace, isa))
                    {
                        return false;
                    }
                }

                if (act_op_)
                {
                    const int low_rank = act_op_->lowRank;
#pragma omp for schedule(static)
                    for (int r = 0; r < live_rows; ++r)
                    {
                        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(low_rank);
                        qwen4exp::cpu_detail::residualDownChannels(
                            ptrs.act_input + off, ptrs.act_output + off, 0, low_rank, vectorWidth);
                    }
                }

                if (up_.isTwoTermQ8Native())
                {
                    const auto &up_packed = up_.native_engine->packedWeights();
                    const int up_bpr = up_packed.blocks_per_row;
                    const float *src_up = ptrs.activated_out ? ptrs.activated_out : ptrs.down_out;
                    const bool do_rd = (up_params_.hc_residual_down.has_value() && ptrs.activated_out != nullptr);
                    const int total_blks = live_rows * up_bpr;
#pragma omp for schedule(static)
                    for (int t = 0; t < total_blks; ++t)
                    {
                        const int r = t / up_bpr;
                        const int blk = t % up_bpr;
                        const size_t roff = static_cast<size_t>(r) * static_cast<size_t>(up_.k);
                        if (do_rd)
                        {
                            qwen4exp::cpu_detail::residualDownChannels(
                                ptrs.down_out + roff, ptrs.activated_out + roff,
                                blk * 32, (blk + 1) * 32, vectorWidth);
                        }
                        if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                src_up + roff + blk * 32,
                                up_primary_q8_[static_cast<size_t>(t)],
                                up_residual_q8_[static_cast<size_t>(t)],
                                up_packed.numerical_policy, use_avx512))
                        {
                            fused_hc_failed_.store(true, std::memory_order_relaxed);
                        }
                    }
                    if (fused_hc_failed_.load(std::memory_order_relaxed))
                        return false;
                    cpu::native_quantised::cpuQ8ResidualProjectionWorkshare(
                        up_packed, ptrs.up_out, live_rows,
                        std::span<const Q8_1Block>(up_primary_q8_.data(), static_cast<size_t>(total_blks)),
                        std::span<const Q8_1Block>(up_residual_q8_.data(), static_cast<size_t>(total_blks)),
                        q8_isa);
                }
                else if (up_.isSingleQ8Native())
                {
                    const float *up_in = act_op_ ? ptrs.act_output : ptrs.down_out;
                    quantizeRowsToQ8InTeam(up_in, up_primary_q8_.data(), live_rows, up_.k,
                                           up_.native_engine->packedWeights().numerical_policy);
                    const MultiRowChunkRangeDesc d{
                        .packed = &up_.native_engine->packedWeights(),
                        .output = ptrs.up_out, .out_row_stride = up_.n,
                        .chunk_begin = 0, .chunk_end = (up_.n + 63) / 64,
                        .total_n = up_.n, .policy_n = up_.policy_n};
                    runMultiRowChunkRangeBundleInTeam(up_primary_q8_.data(), live_rows, &d, 1, {}, isa);
                }
                else
                {
                    const float *up_in = act_op_ ? ptrs.act_output : ptrs.down_out;
                    if (!runMultiRowFloatGemvInTeam(
                            ptrs.up_a_tensor, up_in, live_rows, up_, ptrs.up_c_tensor, ptrs.up_out,
                            rounded_a_rows, &float_status_, workspace, isa))
                        return false;
                }
            }

            // 3. `ResidualRead` (+ optional TP-sharded allgather + fused L1d `mixed_q8_` quantization).
            auto compute_read_range = [&](int r, int begin, int len, float *dst) noexcept {
                const size_t row4_off = static_cast<size_t>(r) * static_cast<size_t>(4 * hidden);
                const float *norm_in = ptrs.read_normalized + row4_off;
                const float *gate_in = ptrs.read_gate_logits + row4_off;
                int local_c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                if (vectorWidth == 4)
                {
                    for (; local_c + 4 <= len; local_c += 4)
                    {
                        const int channel = begin + local_c;
                        float32x4_t sum = vdupq_n_f32(0.0f);
                        for (int branch = 0; branch < 4; ++branch)
                        {
                            const size_t off = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                            sum = vfmaq_f32(sum, neon::fast_sigmoid(vld1q_f32(gate_in + off)),
                                            vld1q_f32(norm_in + off));
                        }
                        vst1q_f32(dst + local_c, vmulq_n_f32(sum, 0.25f));
                    }
                }
#endif
#if defined(__AVX512F__)
                if (vectorWidth == 16)
                {
                    for (; local_c + 16 <= len; local_c += 16)
                    {
                        const int channel = begin + local_c;
                        __m512 sum = _mm512_setzero_ps();
                        for (int branch = 0; branch < 4; ++branch)
                        {
                            const size_t off = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                            sum = _mm512_fmadd_ps(qwen4exp::cpu_detail::sigmoid(_mm512_loadu_ps(gate_in + off)),
                                                  _mm512_loadu_ps(norm_in + off), sum);
                        }
                        _mm512_storeu_ps(dst + local_c, _mm512_mul_ps(sum, _mm512_set1_ps(0.25f)));
                    }
                }
#endif
#if defined(__AVX2__)
                if (vectorWidth >= 8)
                {
                    for (; local_c + 8 <= len; local_c += 8)
                    {
                        const int channel = begin + local_c;
                        __m256 sum = _mm256_setzero_ps();
                        for (int branch = 0; branch < 4; ++branch)
                        {
                            const size_t off = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                            sum = _mm256_fmadd_ps(avx2::fast_sigmoid(_mm256_loadu_ps(gate_in + off)),
                                                  _mm256_loadu_ps(norm_in + off), sum);
                        }
                        _mm256_storeu_ps(dst + local_c, _mm256_mul_ps(sum, _mm256_set1_ps(0.25f)));
                    }
                }
#endif
                for (; local_c < len; ++local_c)
                {
                    const int channel = begin + local_c;
                    float sum = 0.0f;
                    for (int branch = 0; branch < 4; ++branch)
                    {
                        const size_t off = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                        const float g = 1.0f / (1.0f + std::exp(-gate_in[off]));
                        sum = std::fma(g, norm_in[off], sum);
                    }
                    dst[local_c] = sum * 0.25f;
                }
            };
            const int bpr_mixed = hidden / 32;
            auto quantize_post_block64 = [&](int r, int blk, const float *src64) noexcept {
                if (!post_quant || !post_quant->single_q8_dst)
                    return;
                const size_t base = static_cast<size_t>(r) * static_cast<size_t>(bpr_mixed) +
                                    static_cast<size_t>(blk * 2);
                cpu::native_quantised::quantizeTwoActivationBlocks(
                    src64, post_quant->single_q8_dst[base],
                    post_quant->single_q8_dst[base + 1u], post_quant->single_q8_policy);
            };

            if (used_tp_sharded_up && (hidden % (64 * tp_degree_)) == 0)
            {
                const int local_hidden = hidden / tp_degree_;
                const int local_blocks = local_hidden / 64;
                const int global_blk_off = tp_rank_ * local_blocks;
                const int total_local = live_rows * local_blocks;
#pragma omp for schedule(static)
                for (int t = 0; t < total_local; ++t)
                {
                    const int r = t / local_blocks;
                    const int lblk = t % local_blocks;
                    const int gblk = global_blk_off + lblk;
                    float *ldst = local_mixed_.data() +
                        static_cast<size_t>(r) * static_cast<size_t>(local_hidden) +
                        static_cast<size_t>(lblk) * 64u;
                    compute_read_range(r, gblk * 64, 64, ldst);
                    std::memcpy(ptrs.read_output + static_cast<size_t>(r) * static_cast<size_t>(hidden) + gblk * 64,
                                ldst, 64u * sizeof(float));
                    if (post_quant)
                        quantize_post_block64(r, gblk, ldst);
                }
                if (!tp_ctx_->allgatherFloats(
                        local_mixed_.data(), gathered_mixed_.data(),
                        static_cast<size_t>(live_rows * local_hidden)))
                    return false;

                const int remote_ranks = tp_degree_ - 1;
                const int total_remote = live_rows * remote_ranks * local_blocks;
#pragma omp for schedule(static)
                for (int t = 0; t < total_remote; ++t)
                {
                    const int r = t / (remote_ranks * local_blocks);
                    const int rem = t % (remote_ranks * local_blocks);
                    const int r_idx = rem / local_blocks;
                    const int lblk = rem % local_blocks;
                    const int src_rank = (r_idx < tp_rank_) ? r_idx : (r_idx + 1);
                    const int gblk = src_rank * local_blocks + lblk;
                    const float *src = gathered_mixed_.data() +
                        static_cast<size_t>(src_rank * live_rows + r) * static_cast<size_t>(local_hidden) +
                        static_cast<size_t>(lblk) * 64u;
                    std::memcpy(ptrs.read_output + static_cast<size_t>(r) * static_cast<size_t>(hidden) + gblk * 64,
                                src, 64u * sizeof(float));
                    if (post_quant)
                        quantize_post_block64(r, gblk, src);
                }
                if (post_quant)
                    post_quant->fused_completed = (post_quant->single_q8_dst != nullptr);
            }
            else if ((hidden % 64) == 0)
            {
                const int n_blocks = hidden / 64;
                const int total_blks = live_rows * n_blocks;
#pragma omp for schedule(static)
                for (int t = 0; t < total_blks; ++t)
                {
                    const int r = t / n_blocks;
                    const int blk = t % n_blocks;
                    float *dst = ptrs.read_output + static_cast<size_t>(r) * static_cast<size_t>(hidden) + blk * 64;
                    compute_read_range(r, blk * 64, 64, dst);
                    if (post_quant)
                        quantize_post_block64(r, blk, dst);
                }
                if (post_quant)
                    post_quant->fused_completed = (post_quant->single_q8_dst != nullptr);
            }
            else
            {
#pragma omp for schedule(static)
                for (int r = 0; r < live_rows; ++r)
                {
                    compute_read_range(r, 0, hidden,
                                       ptrs.read_output + static_cast<size_t>(r) * static_cast<size_t>(hidden));
                }
            }
            return true;
        }

        int maxFloatK() const noexcept
        {
            int mk = std::max(down_.k, up_.k);
            if (inject_params_)
                mk = std::max(mk, inject_.k);
            return mk;
        }

    private:
        int row_count_ = 0;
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
        AlignedVector<float> gathered_hc_act_;
        AlignedVector<float> local_mixed_;
        AlignedVector<float> gathered_mixed_;
        AlignedVector<float> down_partials_;
        std::unique_ptr<qwen4exp::IQwen4ExpKernels> qwen4exp_kernels_;
        ShiftedKVProjHandle down_;
        ShiftedKVProjHandle up_;
        ShiftedKVProjHandle inject_;
        AlignedVector<Q8_1Block> norm_q8_;
        AlignedVector<Q8_1Block> norm_res_q8_;
        AlignedVector<Q8_1Block> up_primary_q8_;
        AlignedVector<Q8_1Block> up_residual_q8_;
        bool up_two_term_validated_ = false;
        std::atomic<bool> fused_hc_failed_{false};
        std::atomic<std::uint64_t> hc_q8_epoch_{0};
        std::atomic<std::uint64_t> hc_q8_failed_epoch_{0};
        float float_status_ = 1.0f;
    };

    // =========================================================================
    // RetainedCPUMTP0ShiftedKVMultiRowStage (`2 <= seq_len <= 16, kv_cache_only`)
    // =========================================================================

    struct MultiRowShiftedKVDecl
    {
        int row_count = 0;
        MultiRowInputMixDecl input_mix;
        MultiRowHCRegionNodes hc_attn;
        FusedQKVGEMMStage::Params kv;
        std::optional<QKNormStage::Params> k_norm;
        std::optional<RoPEStage::Params> rope;
        KVCacheAppendStage::Params kv_append;
    };

    class RetainedCPUMTP0ShiftedKVMultiRowStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        RetainedCPUMTP0ShiftedKVMultiRowStage(MultiRowShiftedKVDecl decl,
                                              MultiRowContractedMetadata meta,
                                              ITPContext *tp_ctx,
                                              bool replicated_kv_weights)
            : IComputeStage(decl.kv.device_id),
              decl_(std::move(decl)),
              meta_(std::move(meta)),
              row_count_(decl_.row_count),
              tp_ctx_(tp_ctx),
              input_mix_(decl_.input_mix, tp_ctx),
              hc_attn_(decl_.kv.device_id, decl_.hc_attn, tp_ctx),
              fallback_kv_append_(decl_.kv_append)
        {
            requireMR(device().is_cpu(), "RetainedCPUMTP0ShiftedKVMultiRowStage requires CPU device");
            requireMR(row_count_ >= 2 && row_count_ <= kMaxShiftedRows,
                      "RetainedCPUMTP0ShiftedKVMultiRowStage requires 2 <= seq_len <= 16");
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
                    const size_t local_nk = static_cast<size_t>(decl_.kv.n_k / tp_degree_);
                    const size_t local_nv = static_cast<size_t>(decl_.kv.n_v / tp_degree_);
                    local_kv_out_.resize(static_cast<size_t>(row_count_) * (local_nk + local_nv));
                    gather_kv_tmp_.resize(static_cast<size_t>(tp_degree_) * local_kv_out_.size());
                }
            }

            if (decl_.rope)
            {
                const int eff_rotary = (decl_.rope->partial_rotary_factor > 0.0f &&
                                        decl_.rope->partial_rotary_factor < 1.0f)
                    ? static_cast<int>(std::round(decl_.rope->head_dim * decl_.rope->partial_rotary_factor))
                    : decl_.rope->head_dim;
                rope_eff_rotary_ = eff_rotary;
                const auto angle_layout = primitives::rope_angle_layout(
                    static_cast<size_t>(row_count_), static_cast<size_t>(std::max(1, eff_rotary / 2)));
                rope_angle_storage_.resize(angle_layout.bytes);
            }

            mixed_q8_.resize(static_cast<size_t>(row_count_) * static_cast<size_t>((decl_.kv.k + 31) / 32));

            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            if (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1 &&
                decl_.kv_append.kv_rotation == nullptr)
            {
                const size_t k_dim = decl_.kv_append.K->cols();
                const size_t v_dim = decl_.kv_append.V->cols();
                const auto bs = optimal_q16_block_size(decl_.kv_append.head_dim);
                q16_k_scratch_ = std::make_unique<Q16_1Tensor>(
                    std::vector<size_t>{static_cast<size_t>(row_count_), k_dim}, bs);
                q16_v_scratch_ = std::make_unique<Q16_1Tensor>(
                    std::vector<size_t>{static_cast<size_t>(row_count_), v_dim}, bs);
            }

            const size_t max_fp_rows_x_k = std::max({
                static_cast<size_t>(input_mix_.fcRows()) * static_cast<size_t>(input_mix_.maxFloatK()),
                static_cast<size_t>(row_count_) * static_cast<size_t>(hc_attn_.maxFloatK()),
                static_cast<size_t>(row_count_) * static_cast<size_t>(decl_.kv.k)});
            rounded_a_rows_.resize(max_fp_rows_x_k);
        }

        ComputeStageType type() const override { return ComputeStageType::KV_CACHE_APPEND; }
        std::string name() const override { return "retained_cpu_mtp0_shifted_kv_multirow_megakernel"; }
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
            fallback_kv_append_.updateDynamicParams(pos_offset, seq_len);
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
            fallback_kv_append_.resetSessionState();
        }
        void resetSessionStatePreservingCapturedReplay() override { resetSessionState(); }
        void resetSessionStatePreservingLazyInitialization() override { resetSessionState(); }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addOutput("mtp0_shifted_k", decl_.kv.output_k, static_cast<size_t>(row_count_), decl_.kv.n_k);
            info.addOutput("mtp0_shifted_v", decl_.kv.output_v, static_cast<size_t>(row_count_), decl_.kv.n_v);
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
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }

            input_mix_.prepareForWorkers(cur_threads);
            hc_attn_.prepareForWorkers(cur_threads);

            // Pre-size KV K-tile partial scratch if K-partitioning fills cores.
            size_t need_kv_partials = 0;
            if (kv_projs_[0].isSingleQ8Native() && kv_projs_[1].isSingleQ8Native())
            {
                int kt0 = 1, bpt0 = 1, kt1 = 1, bpt1 = 1;
                resolveSerialKPartitioning(kv_projs_[0].native_engine->packedWeights(),
                                           kv_projs_[0].policy_n, cur_threads, kt0, bpt0);
                resolveSerialKPartitioning(kv_projs_[1].native_engine->packedWeights(),
                                           kv_projs_[1].policy_n, cur_threads, kt1, bpt1);
                const int local_k_chunks = tp_sharded_kv_
                    ? ((decl_.kv.n_k / tp_degree_) / 64) : ((decl_.kv.n_k + 63) / 64);
                const int local_v_chunks = tp_sharded_kv_
                    ? ((decl_.kv.n_v / tp_degree_) / 64) : ((decl_.kv.n_v + 63) / 64);
                const int total_lc = local_k_chunks + local_v_chunks;
                if (kt0 == kt1 && kt0 > 1 && total_lc < cur_threads)
                {
                    need_kv_partials = static_cast<size_t>(total_lc) * static_cast<size_t>(row_count_) *
                                       static_cast<size_t>(kt0) * 64u;
                }
                else
                {
                    if (kt0 > 1 && local_k_chunks < cur_threads)
                        need_kv_partials = std::max(need_kv_partials,
                            static_cast<size_t>(local_k_chunks) * static_cast<size_t>(row_count_) *
                                static_cast<size_t>(kt0) * 64u);
                    if (kt1 > 1 && local_v_chunks < cur_threads)
                        need_kv_partials = std::max(need_kv_partials,
                            static_cast<size_t>(local_v_chunks) * static_cast<size_t>(row_count_) *
                                static_cast<size_t>(kt1) * 64u);
                }
            }
            if (kv_partials_.size() < need_kv_partials)
                kv_partials_.resize(need_kv_partials);

            auto &r = team_resolved_;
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
            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            r.kv_is_q16 = (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1 &&
                           q16_k_scratch_ != nullptr && q16_v_scratch_ != nullptr);
            r.kv_is_aq8 = (k_prec == ActivationPrecision::AQ8);
            r.q16_k_raw = r.kv_is_q16 ? q16_k_scratch_->raw_mutable_data() : nullptr;
            r.q16_v_raw = r.kv_is_q16 ? q16_v_scratch_->raw_mutable_data() : nullptr;
            r.kv_k_dim = static_cast<int>(decl_.kv_append.K->cols());
            r.kv_v_dim = static_cast<int>(decl_.kv_append.V->cols());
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
            const int M = row_count_;
            const bool has_rope = decl_.rope.has_value() && rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0;
            const int rope_pos_offset = decl_.rope ? decl_.rope->pos_offset : -1;
            const int *rope_pos_ids = decl_.rope ? decl_.rope->position_ids : nullptr;
            const bool do_rope = has_rope && (rope_pos_ids != nullptr || rope_pos_offset >= 0);

            const auto angles = has_rope
                ? primitives::carve_rope_angle_rows(
                      std::span<std::byte>(rope_angle_storage_.data(), rope_angle_storage_.size()),
                      static_cast<size_t>(M), static_cast<size_t>(std::max(1, rope_eff_rotary_ / 2)))
                : primitives::RoPEAngleRows{};

            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);

            auto run_team = [&]() {
                using Clock = std::chrono::steady_clock;
                const bool record_detail = r.detail_timing && (omp_get_thread_num() == 0);
                Clock::time_point t_mark{};
                auto mark_start = [&]() {
                    if (record_detail)
                        t_mark = Clock::now();
                };
                auto mark_end = [&](const char *phase_name) {
                    if (record_detail)
                    {
                        const auto ns = static_cast<std::uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t_mark).count());
                        PerfStatsCollector::recordTimingNs("mk_sub", phase_name, ns, "decode", "cpu");
                        t_mark = Clock::now();
                    }
                };
                mark_start();

                // Phase 1: InputMix (`norm_hidden` + `norm_embedding` + `concat` + `4*M`-row `mtp0_fc`).
                if (!input_mix_.executeInTeam(r.mix_ptrs, rounded_a_rows_.data(), workspace_, r.isa, ok))
                    ok.store(false, std::memory_order_relaxed);
                mark_end("mtp0_skv_mr_1_mix_fc");

                // Overlapped RoPE angle preparation for all `M` rows while `hc_attn_` runs.
                if (ok.load(std::memory_order_relaxed) && do_rope)
                {
#pragma omp single nowait
                    {
                        for (int row = 0; row < M; ++row)
                        {
                            const int pos = rope_pos_ids ? rope_pos_ids[row] : (rope_pos_offset + row);
                            primitives::RoPEAngleRows row_view{};
                            row_view.cos = std::span<float>(
                                angles.cos_row(static_cast<size_t>(row)),
                                static_cast<size_t>(angles.values_per_row));
                            row_view.sin = std::span<float>(
                                angles.sin_row(static_cast<size_t>(row)),
                                static_cast<size_t>(angles.values_per_row));
                            row_view.rows = 1;
                            row_view.values_per_row = angles.values_per_row;
                            primitives::prepare_rope_single_position_angles(
                                rope_eff_rotary_, pos, decl_.rope->theta_base, row_view);
                        }
                    }
                }

                // Phase 2: Multi-row `hc_attn` (+ fused `mixed_q8_[M, H/32]` quantization in L1d).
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
                MultiRowHCLocalPrefix::PostReadQuant post_quant{};
                const bool fuse_q8 = kv_policy_set && (r.mixed_ptr == r.hc_attn_ptrs.read_output);
                if (fuse_q8)
                {
                    post_quant.single_q8_dst = mixed_q8_.data();
                    post_quant.single_q8_policy = kv_policy;
                }
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!hc_attn_.executeInTeam(r.hc_attn_ptrs, rounded_a_rows_.data(), workspace_, r.isa,
                                                fuse_q8 ? &post_quant : nullptr))
                        ok.store(false, std::memory_order_relaxed);
                }
                mark_end("mtp0_skv_mr_2_hc_attn");

                // Phase 3: Multi-row `kv_proj` (`K` + `V`) with ONE packed `ShmemSpin` AG when TP-sharded.
                if (ok.load(std::memory_order_relaxed))
                {
                    if (tp_sharded_kv_)
                    {
                        if (!post_quant.fused_completed)
                            quantizeRowsToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), M, decl_.kv.k, kv_policy);
                        const int local_nk = decl_.kv.n_k / tp_degree_;
                        const int local_nv = decl_.kv.n_v / tp_degree_;
                        const int k_cb = (tp_rank_ * local_nk) / 64;
                        const int v_cb = (tp_rank_ * local_nv) / 64;
                        float *local_k = local_kv_out_.data();
                        float *local_v = local_kv_out_.data() + static_cast<size_t>(M) * static_cast<size_t>(local_nk);
                        const std::array<MultiRowChunkRangeDesc, 2> kv_descs{{
                            {.packed = &kv_projs_[0].native_engine->packedWeights(),
                             .output = local_k, .out_row_stride = local_nk,
                             .chunk_begin = k_cb, .chunk_end = k_cb + local_nk / 64,
                             .total_n = decl_.kv.n_k, .policy_n = kv_projs_[0].policy_n},
                            {.packed = &kv_projs_[1].native_engine->packedWeights(),
                             .output = local_v, .out_row_stride = local_nv,
                             .chunk_begin = v_cb, .chunk_end = v_cb + local_nv / 64,
                             .total_n = decl_.kv.n_v, .policy_n = kv_projs_[1].policy_n},
                        }};
                        runMultiRowChunkRangeBundleInTeam(
                            mixed_q8_.data(), M, kv_descs.data(), 2,
                            std::span<float>(kv_partials_.data(), kv_partials_.size()), r.isa);

                        const size_t send_floats = static_cast<size_t>(M) * static_cast<size_t>(local_nk + local_nv);
                        if (!collectiveAllgatherFloatsInTeam(
                                tp_ctx_, local_kv_out_.data(), gather_kv_tmp_.data(), send_floats, ok))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                        else
                        {
                            const int unpack_tasks = M * tp_degree_;
#pragma omp for schedule(static)
                            for (int task = 0; task < unpack_tasks; ++task)
                            {
                                const int row = task / tp_degree_;
                                const int rk = task % tp_degree_;
                                const float *rk_base = gather_kv_tmp_.data() + static_cast<size_t>(rk) * send_floats;
                                const float *src_k = rk_base + static_cast<size_t>(row) * static_cast<size_t>(local_nk);
                                const float *src_v = rk_base + static_cast<size_t>(M) * static_cast<size_t>(local_nk) +
                                                     static_cast<size_t>(row) * static_cast<size_t>(local_nv);
                                std::memcpy(
                                    r.k_ptr + static_cast<size_t>(row) * static_cast<size_t>(decl_.kv.n_k) +
                                        static_cast<size_t>(rk) * static_cast<size_t>(local_nk),
                                    src_k, static_cast<size_t>(local_nk) * sizeof(float));
                                std::memcpy(
                                    r.v_ptr + static_cast<size_t>(row) * static_cast<size_t>(decl_.kv.n_v) +
                                        static_cast<size_t>(rk) * static_cast<size_t>(local_nv),
                                    src_v, static_cast<size_t>(local_nv) * sizeof(float));
                            }
                        }
                    }
                    else
                    {
                        std::array<MultiRowChunkRangeDesc, 2> descs{};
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
                                descs[cnt++] = MultiRowChunkRangeDesc{
                                    .packed = &kv_projs_[i].native_engine->packedWeights(),
                                    .output = dsts[i],
                                    .out_row_stride = kv_projs_[i].n,
                                    .chunk_begin = 0,
                                    .chunk_end = (kv_projs_[i].n + 63) / 64,
                                    .total_n = kv_projs_[i].n,
                                    .policy_n = kv_projs_[i].policy_n};
                            }
                        }
                        if (cnt > 0)
                        {
                            if (!post_quant.fused_completed)
                                quantizeRowsToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), M, decl_.kv.k, kv_policy);
                            runMultiRowChunkRangeBundleInTeam(
                                mixed_q8_.data(), M, descs.data(), cnt,
                                std::span<float>(kv_partials_.data(), kv_partials_.size()), r.isa);
                        }
                        for (int i = 0; i < 2; ++i)
                        {
                            if (in_bundle[i])
                                continue;
                            if (kv_projs_[i].isSingleQ8Native())
                            {
                                quantizeRowsToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), M, kv_projs_[i].k,
                                                       kv_projs_[i].native_engine->packedWeights().numerical_policy);
                                const MultiRowChunkRangeDesc d{
                                    .packed = &kv_projs_[i].native_engine->packedWeights(),
                                    .output = dsts[i], .out_row_stride = kv_projs_[i].n,
                                    .chunk_begin = 0, .chunk_end = (kv_projs_[i].n + 63) / 64,
                                    .total_n = kv_projs_[i].n, .policy_n = kv_projs_[i].policy_n};
                                runMultiRowChunkRangeBundleInTeam(
                                    mixed_q8_.data(), M, &d, 1,
                                    std::span<float>(kv_partials_.data(), kv_partials_.size()), r.isa);
                            }
                            else if (!runMultiRowFloatGemvInTeam(
                                         r.mixed_tensor, r.mixed_ptr, M, kv_projs_[i],
                                         dst_ts[i], dsts[i], rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                    }
                }

                // Phase 4: Parallel `(row, head)` `K_norm + RoPE`.
                mark_end("mtp0_skv_mr_3_kv_proj");
                if (ok.load(std::memory_order_relaxed))
                {
                    const int nkh_norm = (decl_.k_norm && r.k_gamma_ptr) ? decl_.k_norm->n_heads : 0;
                    const int nkh_rope = (do_rope && !decl_.rope->skip_k) ? decl_.rope->n_kv_heads : 0;
                    const int nkh_total = std::max(nkh_norm, nkh_rope);
                    const int k_hd = decl_.k_norm ? decl_.k_norm->head_dim
                                                  : (decl_.rope ? decl_.rope->head_dim : decl_.kv_append.head_dim);
                    const float k_eps = decl_.k_norm ? decl_.k_norm->eps : 1e-6f;
                    const int half_rotary = rope_eff_rotary_ / 2;
                    const int total_rh = M * nkh_total;
#pragma omp for schedule(static)
                    for (int rh = 0; rh < total_rh; ++rh)
                    {
                        const int row = rh / nkh_total;
                        const int kh = rh % nkh_total;
                        float *k_dst = r.k_ptr +
                            static_cast<size_t>(row) * static_cast<size_t>(decl_.kv.n_k) +
                            static_cast<size_t>(kh) * static_cast<size_t>(k_hd);
                        if (kh < nkh_norm)
                            primitives::rmsnorm_fused_vectorized_row(k_dst, r.k_gamma_ptr, k_dst, static_cast<size_t>(k_hd), k_eps);
                        if (do_rope && kh < nkh_rope)
                        {
                            primitives::rotate_rope_head_in_place(
                                k_dst,
                                angles.cos_row(static_cast<size_t>(row)),
                                angles.sin_row(static_cast<size_t>(row)),
                                half_rotary);
                        }
                    }
                }

                // Phase 5: Single multi-row KV cache append.
                if (ok.load(std::memory_order_relaxed))
                {
                    if (r.kv_is_q16)
                    {
#pragma omp for schedule(static)
                        for (int row = 0; row < M; ++row)
                        {
                            if (!quantizeFP32RowToQ16(*q16_k_scratch_, r.q16_k_raw,
                                    r.k_ptr + static_cast<size_t>(row) * static_cast<size_t>(r.kv_k_dim), row, r.kv_k_dim) ||
                                !quantizeFP32RowToQ16(*q16_v_scratch_, r.q16_v_raw,
                                    r.v_ptr + static_cast<size_t>(row) * static_cast<size_t>(r.kv_v_dim), row, r.kv_v_dim))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                        OMP_SINGLE([&]() {
                            if (ok.load(std::memory_order_relaxed) &&
                                !decl_.kv_append.kv_cache->append(
                                    decl_.kv_append.layer_idx, decl_.kv_append.seq_idx,
                                    q16_k_scratch_.get(), q16_v_scratch_.get(), M))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        });
                    }
                    else if (r.kv_is_aq8)
                    {
                        if (!decl_.kv_append.kv_cache->append(
                                decl_.kv_append.layer_idx, decl_.kv_append.seq_idx,
                                decl_.kv_append.K, decl_.kv_append.V, M))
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
                mark_end("mtp0_skv_mr_4_norm_rope_kv");
            };
            OMP_LAYER_PARALLEL(run_team(););
            return ok.load(std::memory_order_relaxed);
        }

    private:
        struct TeamResolvedState
        {
            MultiRowInputMixExecutor::ResolvedPointers mix_ptrs{};
            MultiRowHCLocalPrefix::ResolvedPointers hc_attn_ptrs{};
            const TensorBase *mixed_tensor = nullptr;
            const float *mixed_ptr = nullptr;
            TensorBase *k_tensor = nullptr;
            TensorBase *v_tensor = nullptr;
            float *k_ptr = nullptr;
            float *v_ptr = nullptr;
            const float *k_gamma_ptr = nullptr;
            bool kv_is_q16 = false;
            bool kv_is_aq8 = false;
            void *q16_k_raw = nullptr;
            void *q16_v_raw = nullptr;
            int kv_k_dim = 0;
            int kv_v_dim = 0;
            ISALevel isa = ISALevel::Scalar;
            bool detail_timing = false;
        };

        MultiRowShiftedKVDecl decl_;
        MultiRowContractedMetadata meta_;
        int row_count_ = 0;
        DeviceWorkspaceManager *workspace_ = nullptr;
        ITPContext *tp_ctx_ = nullptr;
        int tp_degree_ = 1;
        int tp_rank_ = 0;
        bool tp_sharded_kv_ = false;
        AlignedVector<float> local_kv_out_;
        AlignedVector<float> gather_kv_tmp_;
        AlignedVector<float> kv_partials_;
        MultiRowInputMixExecutor input_mix_;
        MultiRowHCLocalPrefix hc_attn_;
        KVCacheAppendStage fallback_kv_append_;
        std::array<ShiftedKVProjHandle, 2> kv_projs_{};
        int rope_eff_rotary_ = 0;
        AlignedVector<std::byte> rope_angle_storage_;
        std::vector<int> position_ids_cache_;
        AlignedVector<Q8_1Block> mixed_q8_;
        std::unique_ptr<Q16_1Tensor> q16_k_scratch_;
        std::unique_ptr<Q16_1Tensor> q16_v_scratch_;
        AlignedVector<float> rounded_a_rows_;
        TeamResolvedState team_resolved_{};
        bool team_resolved_valid_ = false;
        int team_resolved_max_threads_ = 0;
        std::atomic<bool> team_ok_{true};
        float float_status_ = 1.0f;
    };

} // namespace

namespace detail
{
    bool lowerRetainedCPUMTP0ShiftedKVMultiRow(ComputeGraph &graph,
                                               const std::string &mtpPrefix,
                                               const std::string &layerPrefix,
                                               const std::string &embeddingReady,
                                               const std::string &kvAppendTerminal,
                                               ITPContext *tpCtx,
                                               bool replicatedKvWeights)
    {
        const std::string kv_proj_name = layerPrefix + "kv_proj";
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

        MultiRowShiftedKVDecl decl{};
        decl.kv = kv_proj_s->getParams();
        decl.kv_append = kv_append_s->getParams();

        const int M = decl.kv.m;
        if (!decl.kv.device_id.is_cpu() || M < 2 || M > kMaxShiftedRows ||
            decl.kv.projection_set != AttentionProjectionSet::KeyValueOnly ||
            decl.kv.bias_k || decl.kv.bias_v ||
            decl.kv.prefill_live_rows.has_value() ||
            (decl.kv.verifier_row_range &&
             (decl.kv.verifier_row_range->physicalRows() != M ||
              decl.kv.verifier_row_range->countOwner() != nullptr)) ||
            !decl.kv.prepared_store || !decl.kv.prepared_ref_k || !decl.kv.prepared_ref_v ||
            !decl.kv_append.kv_cache || decl.kv_append.seq_len != M ||
            decl.kv_append.batch_size != 1 || decl.kv_append.request_sequence_lengths_device != nullptr)
        {
            return false;
        }
        decl.row_count = M;

        if (!discoverMultiRowInputMix(graph, mtpPrefix, embeddingReady, M, decl.input_mix))
            return false;

        const std::string attn_norm_name = layerPrefix + "attn_norm";
        if (!discoverMultiRowHCRegion(graph, attn_norm_name, M, decl.hc_attn))
            return false;

        if (rope_node)
        {
            const auto *rope_s = dynamic_cast<const RoPEStage *>(rope_node->stage.get());
            if (!rope_s || rope_s->getParams().seq_len != M)
                return false;
            decl.rope = rope_s->getParams();
        }

        if (const auto *kn_node = graph.getNode(k_norm_name))
        {
            const auto *kn_s = dynamic_cast<const QKNormStage *>(kn_node->stage.get());
            if (!kn_s || kn_s->getParams().seq_len != M)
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

        MultiRowContractedMetadata meta;
        meta.absorb(graph, member_names, M);

        auto replacement = std::make_unique<RetainedCPUMTP0ShiftedKVMultiRowStage>(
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
} // namespace detail

} // namespace llaminar2
