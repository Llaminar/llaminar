/**
 * @file RetainedCPUGroupedVerifierStages.cpp
 * @brief Participant-local CPU single-OMP M=2..16 GroupedMTPVerifier megakernel stages for QFN.
 *
 * Contracts each QFN GroupedMTPVerifier layer (`2 <= M <= 16`, `batch_size == 1`) on CPU
 * into persistent `CollectiveTeam` stages bounded only by explicit TP collectives:
 *   1. @c RetainedCPUGroupedVerifierGDNStage: HC prefix (TP-sharded `hc_down`/`hc_up`/
 *      `ResidualRead` + `hc_inject`), GDN QKV/Z/A/B, in-team `CPUShortConvolution` with
 *      snapshots, in-team `CPUGatedDeltaNet` merged verifier with shared checkpoints,
 *      GatedRMSNorm, and `ssm_out`, plus full CPU MTP publication hooks.
 *   2. @c RetainedCPUGroupedVerifierQSAStage: QSA PrepareReplay + optional SnapshotPrior,
 *      HC prefix, fused Q/K/V/qsa_key/[qsa_query], fused QGateSplit + Q/K RMSNorm + RoPE,
 *      KV Append, optional RetainCandidates, QSA Indexer, SelectedAttention, optional
 *      CommitPartial, fused AttentionOutputGate + `wo_q8`, and `wo_proj`.
 *   3. @c RetainedCPUGroupedVerifierFFNStage: HC prefix, TP-sharded multi-row router GEMV
 *      + parallel softmax/top-k, `SharedExpertFFN`, in-team `CPUNativeQuantisedGemmKernel`
 *      grouped verifier MoE, and fused weighted route combine + `SharedExpertGate`.
 *
 * General across all 18 NativeQuantised codebooks, floating weights, arbitrary positive TP
 * degrees, and AVX-512 / AVX2 / ARM64 NEON / Scalar runtime ISAs (`activeISALevel()`),
 * preserving exact 0-ULP serial-M1 decode arithmetic.
 */
#include "RetainedCPUGroupedVerifierStages.h"
#include "RetainedCPUMoEHelpers.h"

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
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/IKVCache.h"
#include "kernels/KernelFactory.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/CPURetainedTeamBarrier.h"
#include "kernels/cpu/gdn/CPUGatedDeltaNet.h"
#include "kernels/cpu/gdn/CPUShortConvolution.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGroupedMoEPrepack.h"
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
#include <variant>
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

    constexpr int kMaxVerifierRows = 16;

    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::invalid_argument(message);
    }

    inline const float *bindingConstFloatPtr(const Qwen4ExpFloatBinding &b)
    {
        require(b.tensor != nullptr, "CPU grouped verifier stage requires bound input tensor");
        const auto *raw = static_cast<const std::byte *>(b.tensor->raw_data());
        require(raw != nullptr, "CPU grouped verifier stage requires host-resident input tensor");
        return reinterpret_cast<const float *>(raw + b.byteOffset);
    }

    inline float *bindingFloatPtr(const Qwen4ExpFloatBinding &b)
    {
        require(b.tensor != nullptr, "CPU grouped verifier stage requires bound output tensor");
        auto *raw = static_cast<std::byte *>(b.tensor->raw_mutable_data());
        require(raw != nullptr, "CPU grouped verifier stage requires host-resident output tensor");
        return reinterpret_cast<float *>(raw + b.byteOffset);
    }

    template <typename T, TensorType Type>
    inline const T *bindingConstTypedPtr(const Qwen4ExpArenaBinding<Type> &b)
    {
        require(b.tensor != nullptr, "CPU grouped verifier stage requires bound typed input tensor");
        const auto *raw = static_cast<const std::byte *>(b.tensor->raw_data());
        require(raw != nullptr, "CPU grouped verifier stage requires host-resident typed input tensor");
        return reinterpret_cast<const T *>(raw + b.byteOffset);
    }

    template <typename T, TensorType Type>
    inline T *bindingTypedPtr(const Qwen4ExpArenaBinding<Type> &b)
    {
        require(b.tensor != nullptr, "CPU grouped verifier stage requires bound typed output tensor");
        auto *raw = static_cast<std::byte *>(b.tensor->raw_mutable_data());
        require(raw != nullptr, "CPU grouped verifier stage requires host-resident typed output tensor");
        return reinterpret_cast<T *>(raw + b.byteOffset);
    }

    inline const std::int32_t *resolveHostIntInput(const Qwen4ExpIntInput &input, DeviceId device)
    {
        if (const auto *native_in = std::get_if<Qwen4ExpNativeIntInput>(&input.value))
        {
            require(native_in->owner == device && native_in->data != nullptr && native_in->capacity >= 1,
                    "CPU grouped verifier native int input owner mismatch");
            return native_in->data;
        }
        const auto &b = std::get<Qwen4ExpIntBinding>(input.value);
        require(b.tensor != nullptr, "CPU grouped verifier int binding tensor missing");
        const auto *raw = static_cast<const std::byte *>(b.tensor->raw_data());
        require(raw != nullptr, "CPU grouped verifier int binding not host-resident");
        return reinterpret_cast<const std::int32_t *>(raw + b.byteOffset);
    }

    inline int resolveLiveRowsHost(const Qwen4ExpStageRows &rows, DeviceId device)
    {
        if (!rows.liveRows.has_value())
            return rows.capacity;
        const std::int32_t *ptr = resolveHostIntInput(*rows.liveRows, device);
        const int v = ptr ? static_cast<int>(*ptr) : rows.capacity;
        return std::clamp(v, 0, rows.capacity);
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
#pragma omp for schedule(static) nowait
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
            cpu::retainedTeamBarrier();
            return;
        }
        const int total_blocks = live_rows * bpr;
#pragma omp for schedule(static) nowait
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
        cpu::retainedTeamBarrier();
    }

    inline void applyAttentionOutputGateRange(
        const float *gate, const float *attn, float *out, size_t n) noexcept
    {
        // Share the exact ISA-dispatched sigmoid-gate implementation with M=1
        // RetainedCPUQSAAttentionStage for 0-ULP grouped verifier equivalence.
        applyCPUAttentionOutputGateRange(gate, attn, out, n);
    }

    inline void applySharedGateAddSlice(
        float *shared_row, const float *residual_row, float *combined_row,
        float gate, int count, ISALevel isa) noexcept
    {
        int j = 0;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512 vgate = _mm512_set1_ps(gate);
            for (; j + 16 <= count; j += 16)
            {
                const __m512 gated = _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j));
                _mm512_storeu_ps(shared_row + j, gated);
                _mm512_storeu_ps(combined_row + j, _mm512_add_ps(_mm512_loadu_ps(residual_row + j), gated));
            }
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256 vgate = _mm256_set1_ps(gate);
            for (; j + 8 <= count; j += 8)
            {
                const __m256 gated = _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j));
                _mm256_storeu_ps(shared_row + j, gated);
                _mm256_storeu_ps(combined_row + j, _mm256_add_ps(_mm256_loadu_ps(residual_row + j), gated));
            }
        }
#endif
        (void)isa;
        for (; j < count; ++j)
        {
            const float gated = gate * shared_row[j];
            shared_row[j] = gated;
            combined_row[j] = residual_row[j] + gated;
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

    inline bool quantizeFP32RowToQ16(Q16_1Tensor &dst_tensor, void *dst_raw, const float *src, int row, int cols) noexcept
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
    struct CPUVerifierProjHandle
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
                    "CPU grouped verifier projection requires prepared weight reference");
            weight = dynamic_cast<const TensorBase *>(p.B);
            engine = p.prepared_store->gemmKernel(*p.prepared_ref);
            require(weight && engine, "CPU grouped verifier projection failed to resolve prepared engine");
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
            require(store && w, "CPU grouped verifier projection requires prepared store and weight");
            weight = dynamic_cast<const TensorBase *>(w);
            engine = store->gemmKernel(ref);
            require(weight && engine, "CPU grouped verifier projection failed to resolve prepared engine");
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

    /** @brief Multi-row NativeQuantised projection descriptor sharing one `[live_rows, bpr]` Q8_1 bank. */
    struct MultiRowNativeDesc
    {
        const CPUNativeQuantisedPackedWeights *packed = nullptr;
        float *output = nullptr;
        int n = 0;
        int policy_n = 0;
    };

    /**
     * @brief Execute 1..5 SingleQ8 NativeQuantised projections across `live_rows` (1..16)
     *        in ONE `#pragma omp for`, reading every 64-col weight chunk ONCE across all live rows!
     */
    inline void runMultiRowNativeBundleInTeam(
        const Q8_1Block *q8_rows,
        int live_rows,
        const MultiRowNativeDesc *descs,
        int num_descs,
        ISALevel isa) noexcept
    {
        if (live_rows <= 0 || num_descs <= 0)
            return;
#if LLAMINAR_COMPILED_WITH_AMX
        cpu::native_quantised::codebook_panels_amx::AMXWorkerRegionGuard gv_bundle_amx_guard;
#endif
        const int workers = std::max(1, omp_get_num_threads());
        const auto &cache = CPUExecutionGeometry::local().cache;
        const int bpr = descs[0].packed->blocks_per_row;
        constexpr int kMaxPrivateVerifierBlocks = 640;
        static const size_t l1d_bytes = []() noexcept -> size_t {
            const auto &obs = cpu_cache_observation();
            const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                    : static_cast<size_t>(cpu_l1_cache_size());
            return std::max<size_t>(16u * 1024u, l1 > 0 ? l1 : size_t{32u * 1024u});
        }();
        const int l1_verifier_block_cap = std::min(
            kMaxPrivateVerifierBlocks,
            static_cast<int>((l1d_bytes / 2u) / sizeof(Q8_1Block)));
        alignas(64) Q8_1Block local_q8[kMaxPrivateVerifierBlocks];
        const Q8_1Block *row_ptrs[kMaxVerifierRows];
        const int total_act_blks = live_rows * bpr;
        if (workers > 1 && total_act_blks > 0 && total_act_blks <= l1_verifier_block_cap)
        {
            const int tid = omp_get_thread_num();
            const int start = (tid * total_act_blks) / workers;
            for (int step = 0; step < total_act_blks; ++step)
            {
                int idx = start + step;
                if (idx >= total_act_blks) idx -= total_act_blks;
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

        std::array<int, 8> chunk_ends{};
        std::array<int, 8> k_tiles{};
        std::array<int, 8> bpts{};
        int total_chunks = 0;
        for (int p = 0; p < num_descs; ++p)
        {
            const auto &packed = *descs[p].packed;
            const int n_chunks = (descs[p].n + 63) / 64;
            total_chunks += n_chunks;
            chunk_ends[static_cast<size_t>(p)] = total_chunks;
            const int policy_n = descs[p].policy_n > 0 ? descs[p].policy_n : descs[p].n;
            const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                packed.preparedFootprint(), packed.codebook_id,
                packed.numerical_policy, policy_n, packed.K, workers, cache);
            int kt = std::max(1, cfg.k_tiles);
            int bpt = (packed.blocks_per_row + kt - 1) / kt;
            if (kt > 1 && kt == packed.blocks_per_row && bpt == 1)
            {
                kt = 1;
                bpt = packed.blocks_per_row;
            }
            k_tiles[static_cast<size_t>(p)] = kt;
            bpts[static_cast<size_t>(p)] = bpt;
        }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        // For M=2..4 symmetric Q8_0 projections whose 64-col chunk count leaves a worker
        // wave tail (e.g. ssm_out 32 chunks, wo 32 chunks, Z 32 chunks on 28 cores -> 2 full
        // waves!), run floor(total_chunks/workers) aligned 64-col chunks linearly and split
        // ONLY the trailing (total_chunks % workers) chunks into paired 2-row 16-col subchunks.
        bool all_q8_subchunkable = (isa >= ISALevel::AVX512 && workers > 1 && live_rows <= 4 &&
                                    total_chunks > 0 && total_chunks < 4 * workers &&
                                    (total_chunks % workers) != 0);
        for (int p = 0; p < num_descs && all_q8_subchunkable; ++p)
        {
            const auto &pk = *descs[p].packed;
            if ((descs[p].n % 64) != 0 ||
                pk.codebook_id != native_quantised_formats::Q8_0.codebook_id ||
                pk.is_superblock || pk.is_asymmetric || !pk.usesSignedInt8SingleScale())
                all_q8_subchunkable = false;
        }
        if (all_q8_subchunkable)
        {
            const int tid = omp_get_thread_num();
            const int full_per_thread = total_chunks / workers;
            const int f_begin = tid * full_per_thread;
            const int f_end = f_begin + full_per_thread;
            for (int gc = f_begin; gc < f_end; ++gc)
            {
                int p = 0;
                while (p + 1 < num_descs && gc >= chunk_ends[static_cast<size_t>(p)])
                    ++p;
                const int prev_end = (p > 0) ? chunk_ends[static_cast<size_t>(p - 1)] : 0;
                const int local_chunk = gc - prev_end;
                const auto &d = descs[p];
                alignas(64) float out_buf[kMaxVerifierRows][64];
                CPUNativeQuantisedGemmKernel::project_multi_row_chunk_ordered(
                    *d.packed, row_ptrs, live_rows, out_buf, local_chunk, 64,
                    k_tiles[static_cast<size_t>(p)], bpts[static_cast<size_t>(p)], isa);
                for (int r = 0; r < live_rows; ++r)
                    std::memcpy(d.output + static_cast<size_t>(r) * static_cast<size_t>(d.n) + local_chunk * 64,
                                out_buf[r], 64u * sizeof(float));
            }
            const int rem_chunks = total_chunks - full_per_thread * workers;
            const int tail_off = full_per_thread * workers * 4;
            const int rem_sub = rem_chunks * 4;
            const int t_base = rem_sub / workers;
            const int t_rem = rem_sub % workers;
            const int t_begin = tail_off + tid * t_base + std::min(tid, t_rem);
            const int t_end = t_begin + t_base + (tid < t_rem ? 1 : 0);
            for (int task = t_begin; task < t_end; ++task)
            {
                const int gc = task / 4;
                const int z = task % 4;
                int p = 0;
                while (p + 1 < num_descs && gc >= chunk_ends[static_cast<size_t>(p)])
                    ++p;
                const int prev_end = (p > 0) ? chunk_ends[static_cast<size_t>(p - 1)] : 0;
                const int local_chunk = gc - prev_end;
                const auto &d = descs[p];
                const int kt_count = k_tiles[static_cast<size_t>(p)];
                const int bpt_p = bpts[static_cast<size_t>(p)];
                const bool gpu_ord = d.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert;
                int r = 0;
                for (; r + 1 < live_rows; r += 2)
                {
                    float *dst0_chunk = d.output + static_cast<size_t>(r) * static_cast<size_t>(d.n) + local_chunk * 64;
                    float *dst1_chunk = d.output + static_cast<size_t>(r + 1) * static_cast<size_t>(d.n) + local_chunk * 64;
                    if (kt_count <= 1)
                    {
                        cpu::native_quantised::gemm_2row_q8_subchunk_avx512<false>(
                            *d.packed, row_ptrs[r], row_ptrs[r + 1], dst0_chunk, dst1_chunk,
                            local_chunk, z, 0, bpr, false);
                    }
                    else
                    {
                        alignas(64) float tmp0[64], tmp1[64];
                        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                        for (int kt = 0; kt < kt_count; ++kt)
                        {
                            const int kb0 = kt * bpt_p;
                            const int kb1 = std::min(kb0 + bpt_p, bpr);
                            cpu::native_quantised::gemm_2row_q8_subchunk_avx512<false>(
                                *d.packed, row_ptrs[r], row_ptrs[r + 1], tmp0, tmp1,
                                local_chunk, z, kb0, kb1, false);
                            const __m512 v0 = _mm512_load_ps(tmp0 + z * 16);
                            const __m512 v1 = _mm512_load_ps(tmp1 + z * 16);
                            acc0 = (kt == 0) ? v0
                                             : (gpu_ord ? cpu::native_quantised::addOrderedAVX512(acc0, v0)
                                                        : _mm512_add_ps(acc0, v0));
                            acc1 = (kt == 0) ? v1
                                             : (gpu_ord ? cpu::native_quantised::addOrderedAVX512(acc1, v1)
                                                        : _mm512_add_ps(acc1, v1));
                        }
                        _mm512_storeu_ps(dst0_chunk + z * 16, acc0);
                        _mm512_storeu_ps(dst1_chunk + z * 16, acc1);
                    }
                }
                for (; r < live_rows; ++r)
                {
                    float *dst = d.output + static_cast<size_t>(r) * static_cast<size_t>(d.n) +
                                 local_chunk * 64 + z * 16;
                    if (kt_count <= 1)
                    {
                        cpu::native_quantised::gemv_native_quantised_avx512_subchunk_q8(
                            *d.packed, row_ptrs[r],
                            d.output + static_cast<size_t>(r) * static_cast<size_t>(d.n) + local_chunk * 64,
                            local_chunk, z, 0, bpr);
                    }
                    else
                    {
                        alignas(64) float tmp[64];
                        __m512 acc = _mm512_setzero_ps();
                        for (int kt = 0; kt < kt_count; ++kt)
                        {
                            const int kb0 = kt * bpt_p;
                            const int kb1 = std::min(kb0 + bpt_p, bpr);
                            cpu::native_quantised::gemv_native_quantised_avx512_subchunk_q8(
                                *d.packed, row_ptrs[r], tmp, local_chunk, z, kb0, kb1);
                            const __m512 v = _mm512_load_ps(tmp + z * 16);
                            acc = (kt == 0) ? v
                                            : (gpu_ord ? cpu::native_quantised::addOrderedAVX512(acc, v)
                                                       : _mm512_add_ps(acc, v));
                        }
                        _mm512_storeu_ps(dst, acc);
                    }
                }
            }
            cpu::retainedTeamBarrier();
            return;
        }
#endif

#if defined(__AVX2__)
        // Mirror the AVX-512 subchunk wave-tail balancer for AVX2 symmetric Q8_0 M=2 or M=4.
        bool all_q8_subchunkable_avx2 = (isa == ISALevel::AVX2 && workers > 1 &&
                                         (live_rows == 2 || live_rows == 4) &&
                                         total_chunks > 0 && total_chunks < 4 * workers &&
                                         (total_chunks % workers) != 0);
        for (int p = 0; p < num_descs && all_q8_subchunkable_avx2; ++p)
        {
            const auto &pk = *descs[p].packed;
            if ((descs[p].n % 64) != 0 ||
                pk.codebook_id != native_quantised_formats::Q8_0.codebook_id ||
                pk.is_superblock || pk.is_asymmetric || !pk.usesSignedInt8SingleScale())
                all_q8_subchunkable_avx2 = false;
        }
        if (all_q8_subchunkable_avx2)
        {
            const int tid = omp_get_thread_num();
            const int full_per_thread = total_chunks / workers;
            const int f_begin = tid * full_per_thread;
            const int f_end = f_begin + full_per_thread;
            for (int gc = f_begin; gc < f_end; ++gc)
            {
                int p = 0;
                while (p + 1 < num_descs && gc >= chunk_ends[static_cast<size_t>(p)])
                    ++p;
                const int prev_end = (p > 0) ? chunk_ends[static_cast<size_t>(p - 1)] : 0;
                const int local_chunk = gc - prev_end;
                const auto &d = descs[p];
                alignas(32) float out_buf[kMaxVerifierRows][64];
                CPUNativeQuantisedGemmKernel::project_multi_row_chunk_ordered(
                    *d.packed, row_ptrs, live_rows, out_buf, local_chunk, 64,
                    k_tiles[static_cast<size_t>(p)], bpts[static_cast<size_t>(p)], isa);
                for (int r = 0; r < live_rows; ++r)
                    std::memcpy(d.output + static_cast<size_t>(r) * static_cast<size_t>(d.n) + local_chunk * 64,
                                out_buf[r], 64u * sizeof(float));
            }
            const int rem_chunks = total_chunks - full_per_thread * workers;
            const int tail_off = full_per_thread * workers * 4;
            const int rem_sub = rem_chunks * 4;
            const int t_base = rem_sub / workers;
            const int t_rem = rem_sub % workers;
            const int t_begin = tail_off + tid * t_base + std::min(tid, t_rem);
            const int t_end = t_begin + t_base + (tid < t_rem ? 1 : 0);
            for (int task = t_begin; task < t_end; ++task)
            {
                const int gc = task / 4;
                const int z = task % 4;
                int p = 0;
                while (p + 1 < num_descs && gc >= chunk_ends[static_cast<size_t>(p)])
                    ++p;
                const int prev_end = (p > 0) ? chunk_ends[static_cast<size_t>(p - 1)] : 0;
                const int local_chunk = gc - prev_end;
                const auto &d = descs[p];
                const int kt_count = k_tiles[static_cast<size_t>(p)];
                const int bpt_p = bpts[static_cast<size_t>(p)];
                const bool gpu_ord = d.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert;
                for (int r = 0; r + 1 < live_rows; r += 2)
                {
                    float *dst0_chunk = d.output + static_cast<size_t>(r) * static_cast<size_t>(d.n) + local_chunk * 64;
                    float *dst1_chunk = d.output + static_cast<size_t>(r + 1) * static_cast<size_t>(d.n) + local_chunk * 64;
                    if (kt_count <= 1)
                    {
                        cpu::native_quantised::gemm_2row_q8_subchunk_avx2<false>(
                            *d.packed, row_ptrs[r], row_ptrs[r + 1], dst0_chunk, dst1_chunk,
                            local_chunk, z, 0, bpr, false);
                    }
                    else
                    {
                        alignas(32) float tmp0[64], tmp1[64];
                        __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
                        __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
                        for (int kt = 0; kt < kt_count; ++kt)
                        {
                            const int kb0 = kt * bpt_p;
                            const int kb1 = std::min(kb0 + bpt_p, bpr);
                            cpu::native_quantised::gemm_2row_q8_subchunk_avx2<false>(
                                *d.packed, row_ptrs[r], row_ptrs[r + 1], tmp0, tmp1,
                                local_chunk, z, kb0, kb1, false);
                            const __m256 v0l = _mm256_load_ps(tmp0 + z * 16 + 0);
                            const __m256 v0h = _mm256_load_ps(tmp0 + z * 16 + 8);
                            const __m256 v1l = _mm256_load_ps(tmp1 + z * 16 + 0);
                            const __m256 v1h = _mm256_load_ps(tmp1 + z * 16 + 8);
                            if (kt == 0)
                            {
                                a0_lo = v0l; a0_hi = v0h; a1_lo = v1l; a1_hi = v1h;
                            }
                            else if (gpu_ord)
                            {
                                a0_lo = cpu::native_quantised::addOrderedAVX2(a0_lo, v0l);
                                a0_hi = cpu::native_quantised::addOrderedAVX2(a0_hi, v0h);
                                a1_lo = cpu::native_quantised::addOrderedAVX2(a1_lo, v1l);
                                a1_hi = cpu::native_quantised::addOrderedAVX2(a1_hi, v1h);
                            }
                            else
                            {
                                a0_lo = _mm256_add_ps(a0_lo, v0l);
                                a0_hi = _mm256_add_ps(a0_hi, v0h);
                                a1_lo = _mm256_add_ps(a1_lo, v1l);
                                a1_hi = _mm256_add_ps(a1_hi, v1h);
                            }
                        }
                        _mm256_storeu_ps(dst0_chunk + z * 16 + 0, a0_lo);
                        _mm256_storeu_ps(dst0_chunk + z * 16 + 8, a0_hi);
                        _mm256_storeu_ps(dst1_chunk + z * 16 + 0, a1_lo);
                        _mm256_storeu_ps(dst1_chunk + z * 16 + 8, a1_hi);
                    }
                }
            }
            cpu::retainedTeamBarrier();
            return;
        }
#endif

        cpu::native_quantised::grouped_moe_prepack::GroupedPrepackViewStorage bundle_pre_storage{};
        cpu::native_quantised::grouped_moe_prepack::GroupedPrepackViews bundle_pre{};
        bool use_bundle_pre = false;
        const int chunks_per_worker = (total_chunks + workers - 1) / workers;
        if (chunks_per_worker >= 2 && num_descs <= 8 && live_rows >= 4)
        {
            const CPUNativeQuantisedPackedWeights *w_ptrs[8]{};
            for (int p = 0; p < num_descs; ++p)
                w_ptrs[p] = descs[p].packed;
            thread_local cpu::native_quantised::grouped_moe_prepack::GroupedPrepackBuffer tl_bundle_prepack;
            bundle_pre = tl_bundle_prepack.tryPackBundle(
                w_ptrs, num_descs, row_ptrs, live_rows, bpr, chunks_per_worker, isa, bundle_pre_storage);
            use_bundle_pre = true;
        }

#pragma omp for schedule(static) nowait
        for (int gc = 0; gc < total_chunks; ++gc)
        {
            int p = 0;
            while (p + 1 < num_descs && gc >= chunk_ends[static_cast<size_t>(p)])
                ++p;
            const int prev_end = (p > 0) ? chunk_ends[static_cast<size_t>(p - 1)] : 0;
            const int local_chunk = gc - prev_end;
            const auto &d = descs[p];
            const int col_off = local_chunk * 64;
            const int cols = std::min(64, d.n - col_off);
            alignas(64) float out_buf[kMaxVerifierRows][64];
            CPUNativeQuantisedGemmKernel::project_multi_row_chunk_ordered(
                *d.packed, row_ptrs, live_rows, out_buf, local_chunk, cols,
                k_tiles[static_cast<size_t>(p)], bpts[static_cast<size_t>(p)], isa,
                use_bundle_pre ? &bundle_pre : nullptr);
            for (int r = 0; r < live_rows; ++r)
            {
                std::memcpy(
                    d.output + static_cast<size_t>(r) * static_cast<size_t>(d.n) + col_off,
                    out_buf[r],
                    static_cast<size_t>(cols) * sizeof(float));
            }
        }
        cpu::retainedTeamBarrier();
    }

    /**
     * @brief Multi-row transposed floating-point GEMV inside an active OpenMP team.
     *
     * Parallelizes over output columns (weight-row outer, `r = 0..live_rows-1` inner) so each
     * weight row stays hot in L1d and is read ONCE from DRAM across all `live_rows`, while
     * preserving 0-ULP bit-exact parity with serial M=1 floating GEMV.
     */
    inline bool runMultiRowFloatGemvInTeam(
        const TensorBase *input_tensor,
        const float *input_ptr,
        int live_rows,
        const CPUVerifierProjHandle &proj,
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
                constexpr int kRoundBlk = 64;
                const int n_blks = (total + kRoundBlk - 1) / kRoundBlk;
#pragma omp for schedule(static) nowait
                for (int b = 0; b < n_blks; ++b)
                {
                    const int s = b * kRoundBlk;
                    gemm::round_fp32_to_fp16_rne_as_fp32_range(
                        input_ptr, rounded_a_rows, s, std::min(s + kRoundBlk, total), isa);
                }
                cpu::retainedTeamBarrier();
#pragma omp for schedule(static) nowait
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
                cpu::retainedTeamBarrier();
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
                        // Small N (e.g. hc_inject N=4): parallelize across (r, col) so up to 4*live cores work.
                        const int tasks = live_rows * N;
#pragma omp for schedule(static) nowait
                        for (int t = 0; t < tasks; ++t)
                        {
                            const int r = t / N;
                            const int col = t % N;
                            output_ptr[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
                                gemm::dotFP32FixedTreeComplete(
                                    input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                    w + static_cast<size_t>(col) * static_cast<size_t>(K), K, isa);
                        }
                        cpu::retainedTeamBarrier();
                        return true;
                    }
#pragma omp for schedule(static) nowait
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
                    cpu::retainedTeamBarrier();
                    return true;
                }
                if (proj.fp_weight_type == TensorType::BF16)
                {
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (isa >= ISALevel::AVX512 && (K % 256) == 0 && (N % 4) == 0)
                    {
                        const int n_quads = N / 4;
#pragma omp for schedule(static) nowait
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
                        cpu::retainedTeamBarrier();
                        return true;
                    }
#endif
#if defined(__AVX2__)
                    if (isa == ISALevel::AVX2 && (K % 256) == 0 && (N % 4) == 0)
                    {
                        if (live_rows == 1)
                        {
                            const int n_quads = N / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                float out4[4];
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::BF16, false, false>(
                                    input_ptr, proj.fp_weight_data,
                                    static_cast<size_t>(q * 4) * static_cast<size_t>(K), K, out4);
                                std::memcpy(output_ptr + q * 4, out4, 4u * sizeof(float));
                            }
                        }
                        else
                        {
                            const int n_pairs = N / 2;
#pragma omp for schedule(static) nowait
                            for (int p = 0; p < n_pairs; ++p)
                            {
                                const size_t w_off = static_cast<size_t>(p * 2) * static_cast<size_t>(K);
                                auto run_r = [&]<int R>(int r0) {
                                    float out[R][2];
                                    gemm::dot_gpu_aligned_expert_rx2_avx2<TensorType::BF16, R, false, false>(
                                        input_ptr + static_cast<size_t>(r0) * static_cast<size_t>(K),
                                        proj.fp_weight_data, w_off, K, out);
                                    for (int rr = 0; rr < R; ++rr)
                                    {
                                        output_ptr[static_cast<size_t>(r0 + rr) * static_cast<size_t>(N) + p * 2 + 0] = out[rr][0];
                                        output_ptr[static_cast<size_t>(r0 + rr) * static_cast<size_t>(N) + p * 2 + 1] = out[rr][1];
                                    }
                                };
                                int r = 0;
                                for (; r + 4 <= live_rows; r += 4) run_r.template operator()<4>(r);
                                if (r + 3 <= live_rows) { run_r.template operator()<3>(r); r += 3; }
                                if (r + 2 <= live_rows) { run_r.template operator()<2>(r); r += 2; }
                                if (r < live_rows) run_r.template operator()<1>(r);
                            }
                        }
                        cpu::retainedTeamBarrier();
                        return true;
                    }
#endif
#pragma omp for schedule(static) nowait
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
                    cpu::retainedTeamBarrier();
                    return true;
                }
                if (proj.fp_weight_type == TensorType::FP16)
                {
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (isa >= ISALevel::AVX512 && (K % 256) == 0 && (N % 4) == 0)
                    {
                        const int n_quads = N / 4;
#pragma omp for schedule(static) nowait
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
                        cpu::retainedTeamBarrier();
                        return true;
                    }
#endif
#if defined(__AVX2__)
                    if (isa == ISALevel::AVX2 && (K % 256) == 0 && (N % 4) == 0)
                    {
                        if (live_rows == 1)
                        {
                            const int n_quads = N / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                float out4[4];
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::FP16, false, false>(
                                    input_ptr, proj.fp_weight_data,
                                    static_cast<size_t>(q * 4) * static_cast<size_t>(K), K, out4);
                                std::memcpy(output_ptr + q * 4, out4, 4u * sizeof(float));
                            }
                        }
                        else
                        {
                            const int n_pairs = N / 2;
#pragma omp for schedule(static) nowait
                            for (int p = 0; p < n_pairs; ++p)
                            {
                                const size_t w_off = static_cast<size_t>(p * 2) * static_cast<size_t>(K);
                                auto run_r = [&]<int R>(int r0) {
                                    float out[R][2];
                                    gemm::dot_gpu_aligned_expert_rx2_avx2<TensorType::FP16, R, false, false>(
                                        input_ptr + static_cast<size_t>(r0) * static_cast<size_t>(K),
                                        proj.fp_weight_data, w_off, K, out);
                                    for (int rr = 0; rr < R; ++rr)
                                    {
                                        output_ptr[static_cast<size_t>(r0 + rr) * static_cast<size_t>(N) + p * 2 + 0] = out[rr][0];
                                        output_ptr[static_cast<size_t>(r0 + rr) * static_cast<size_t>(N) + p * 2 + 1] = out[rr][1];
                                    }
                                };
                                int r = 0;
                                for (; r + 4 <= live_rows; r += 4) run_r.template operator()<4>(r);
                                if (r + 3 <= live_rows) { run_r.template operator()<3>(r); r += 3; }
                                if (r + 2 <= live_rows) { run_r.template operator()<2>(r); r += 2; }
                                if (r < live_rows) run_r.template operator()<1>(r);
                            }
                        }
                        cpu::retainedTeamBarrier();
                        return true;
                    }
#endif
#pragma omp for schedule(static) nowait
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
                    cpu::retainedTeamBarrier();
                    return true;
                }
            }
        }
        OMP_SINGLE_SERIALIZED([&]() {
            const bool ok_call = proj.engine->multiply_tensor(
                input_tensor, output_tensor, live_rows, N, K, proj.transpose_b,
                1.0f, 0.0f, nullptr, nullptr, -1, workspace);
            if (status_slot)
                *status_slot = ok_call ? 1.0f : -1.0f;
        });
        return !status_slot || *status_slot >= 0.0f;
    }

    /** @brief Fuse two transposed floating projections sharing one `[live_rows, K]` input. */
    inline bool runPairedMultiRowFloatGemvInTeam(
        const float *input_ptr,
        int live_rows,
        const CPUVerifierProjHandle &p0,
        float *out0,
        const CPUVerifierProjHandle &p1,
        float *out1,
        float *rounded_a_rows,
        ISALevel isa)
    {
        if (live_rows <= 0)
            return true;
        if (!p0.transpose_b || !p1.transpose_b || p0.k != p1.k ||
            !p0.fp_weight_data || !p1.fp_weight_data ||
            p0.fp_operand_precision != p1.fp_operand_precision ||
            p0.fp_weight_type != p1.fp_weight_type)
            return false;

        const int K = p0.k;
        const int N0 = p0.n;
        const int N1 = p1.n;
        const int total_n = N0 + N1;

        if (p0.fp_operand_precision == FloatingActivationOperandPrecision::FP16RNE &&
            p0.fp_weight_type == TensorType::FP16 && rounded_a_rows != nullptr)
        {
            const int total = live_rows * K;
            constexpr int kRoundBlk = 64;
            const int n_blks = (total + kRoundBlk - 1) / kRoundBlk;
#pragma omp for schedule(static) nowait
            for (int b = 0; b < n_blks; ++b)
            {
                const int s = b * kRoundBlk;
                gemm::round_fp32_to_fp16_rne_as_fp32_range(
                    input_ptr, rounded_a_rows, s, std::min(s + kRoundBlk, total), isa);
            }
            cpu::retainedTeamBarrier();
#pragma omp for schedule(static) nowait
            for (int col = 0; col < total_n; ++col)
            {
                const bool is1 = (col >= N0);
                const int c = is1 ? (col - N0) : col;
                const void *w = is1 ? p1.fp_weight_data : p0.fp_weight_data;
                float *dst = is1 ? out1 : out0;
                const int ld = is1 ? N1 : N0;
                const size_t w_off = static_cast<size_t>(c) * static_cast<size_t>(K);
                for (int r = 0; r < live_rows; ++r)
                {
                    dst[static_cast<size_t>(r) * static_cast<size_t>(ld) + static_cast<size_t>(c)] =
                        gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                            rounded_a_rows + static_cast<size_t>(r) * static_cast<size_t>(K), w, w_off, K, isa);
                }
            }
            cpu::retainedTeamBarrier();
            return true;
        }
        if (p0.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
            p0.fp_operand_precision == FloatingActivationOperandPrecision::FP32)
        {
#if defined(__AVX512F__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512 && (K % 256) == 0 && (N0 % 4) == 0 && (N1 % 4) == 0 &&
                (p0.fp_weight_type == TensorType::BF16 || p0.fp_weight_type == TensorType::FP16))
            {
                const int q0 = N0 / 4;
                const int total_q = total_n / 4;
                auto run_paired_4 = [&]<TensorType WT>() {
#pragma omp for schedule(static) nowait
                    for (int q = 0; q < total_q; ++q)
                    {
                        const bool is1 = (q >= q0);
                        const int c = is1 ? (q - q0) * 4 : q * 4;
                        const void *w = is1 ? p1.fp_weight_data : p0.fp_weight_data;
                        float *dst = is1 ? out1 : out0;
                        const int ld = is1 ? N1 : N0;
                        const size_t w_off = static_cast<size_t>(c) * static_cast<size_t>(K);
                        int r = 0;
                        for (; r + 4 <= live_rows; r += 4)
                        {
                            alignas(64) float out44[4][4];
                            gemm::dot_gpu_aligned_expert_4x4_avx512<WT, false, false>(
                                input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                w, w_off, K, out44);
                            for (int rr = 0; rr < 4; ++rr)
                                std::memcpy(dst + static_cast<size_t>(r + rr) * static_cast<size_t>(ld) + c,
                                            out44[rr], 4u * sizeof(float));
                        }
                        for (; r < live_rows; ++r)
                        {
                            float out4[4];
                            gemm::dot_gpu_aligned_expert_1x4_avx512<WT, false, false>(
                                input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K),
                                w, w_off, K, out4);
                            std::memcpy(dst + static_cast<size_t>(r) * static_cast<size_t>(ld) + c,
                                        out4, 4u * sizeof(float));
                        }
                    }
                    cpu::retainedTeamBarrier();
                };
                if (p0.fp_weight_type == TensorType::BF16)
                    run_paired_4.template operator()<TensorType::BF16>();
                else
                    run_paired_4.template operator()<TensorType::FP16>();
                return true;
            }
#endif
#if defined(__AVX2__)
            if (isa == ISALevel::AVX2 && (K % 256) == 0 && (N0 % 4) == 0 && (N1 % 4) == 0 &&
                (p0.fp_weight_type == TensorType::BF16 || p0.fp_weight_type == TensorType::FP16))
            {
                auto run_paired_avx2 = [&]<TensorType WT>() {
                    if (live_rows == 1)
                    {
                        const int q0 = N0 / 4;
                        const int total_q = total_n / 4;
#pragma omp for schedule(static) nowait
                        for (int q = 0; q < total_q; ++q)
                        {
                            const bool is1 = (q >= q0);
                            const int c = is1 ? (q - q0) * 4 : q * 4;
                            const void *w = is1 ? p1.fp_weight_data : p0.fp_weight_data;
                            float *dst = is1 ? out1 : out0;
                            float out4[4];
                            gemm::dot_gpu_aligned_expert_1x4_avx2<WT, false, false>(
                                input_ptr, w, static_cast<size_t>(c) * static_cast<size_t>(K), K, out4);
                            std::memcpy(dst + c, out4, 4u * sizeof(float));
                        }
                    }
                    else
                    {
                        const int p0_cnt = N0 / 2;
                        const int total_p = total_n / 2;
#pragma omp for schedule(static) nowait
                        for (int p = 0; p < total_p; ++p)
                        {
                            const bool is1 = (p >= p0_cnt);
                            const int c = is1 ? (p - p0_cnt) * 2 : p * 2;
                            const void *w = is1 ? p1.fp_weight_data : p0.fp_weight_data;
                            float *dst = is1 ? out1 : out0;
                            const int ld = is1 ? N1 : N0;
                            const size_t w_off = static_cast<size_t>(c) * static_cast<size_t>(K);
                            auto run_r = [&]<int R>(int r0) {
                                float out[R][2];
                                gemm::dot_gpu_aligned_expert_rx2_avx2<WT, R, false, false>(
                                    input_ptr + static_cast<size_t>(r0) * static_cast<size_t>(K),
                                    w, w_off, K, out);
                                for (int rr = 0; rr < R; ++rr)
                                {
                                    dst[static_cast<size_t>(r0 + rr) * static_cast<size_t>(ld) + c + 0] = out[rr][0];
                                    dst[static_cast<size_t>(r0 + rr) * static_cast<size_t>(ld) + c + 1] = out[rr][1];
                                }
                            };
                            int r = 0;
                            for (; r + 4 <= live_rows; r += 4) run_r.template operator()<4>(r);
                            if (r + 3 <= live_rows) { run_r.template operator()<3>(r); r += 3; }
                            if (r + 2 <= live_rows) { run_r.template operator()<2>(r); r += 2; }
                            if (r < live_rows) run_r.template operator()<1>(r);
                        }
                    }
                    cpu::retainedTeamBarrier();
                };
                if (p0.fp_weight_type == TensorType::BF16)
                    run_paired_avx2.template operator()<TensorType::BF16>();
                else
                    run_paired_avx2.template operator()<TensorType::FP16>();
                return true;
            }
#endif
            if (p0.fp_weight_type == TensorType::FP32 ||
                p0.fp_weight_type == TensorType::BF16 ||
                p0.fp_weight_type == TensorType::FP16)
            {
#pragma omp for schedule(static) nowait
                for (int col = 0; col < total_n; ++col)
                {
                    const bool is1 = (col >= N0);
                    const int c = is1 ? (col - N0) : col;
                    const void *w = is1 ? p1.fp_weight_data : p0.fp_weight_data;
                    float *dst = is1 ? out1 : out0;
                    const int ld = is1 ? N1 : N0;
                    const size_t w_off = static_cast<size_t>(c) * static_cast<size_t>(K);
                    for (int r = 0; r < live_rows; ++r)
                    {
                        const float *a = input_ptr + static_cast<size_t>(r) * static_cast<size_t>(K);
                        float val = 0.0f;
                        if (p0.fp_weight_type == TensorType::FP32)
                            val = dotFP32SerialFMA(a, static_cast<const float *>(w) + w_off, K);
                        else if (p0.fp_weight_type == TensorType::BF16)
                            val = gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(a, w, w_off, K, isa);
                        else
                            val = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(a, w, w_off, K, isa);
                        dst[static_cast<size_t>(r) * static_cast<size_t>(ld) + static_cast<size_t>(c)] = val;
                    }
                }
                cpu::retainedTeamBarrier();
                return true;
            }
        }
        return false;
    }

    /** @brief Merge StageBufferContract and WorkspaceRequirements from contracted nodes. */
    struct ContractedVerifierMeta
    {
        StageBufferContract contract;
        StageBufferRequirements buffer_reqs;
        WorkspaceRequirements workspace_reqs;

        void absorb(const ComputeGraph &graph, const std::vector<std::string> &member_names, int row_capacity)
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
                    if (!produced_inside.contains(b.id) && seen_in.insert(b.id).second)
                        contract.addInput(b.id);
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
                    if (w && seen_weights.insert(w).second)
                        contract.addWeight(w);
                for (const auto &pw : c.prepared_weights)
                    if (pw.ref.binding_id != 0 && seen_prepared_ids.insert(pw.ref.binding_id).second)
                        contract.addPreparedWeight(pw.source_tensor, pw.store, pw.ref);
                if (const auto *ws = dynamic_cast<const IWorkspaceConsumer *>(node->stage.get()))
                    workspace_reqs.merge(ws->getWorkspaceRequirements(row_capacity, 0, 0));
            }
        }
    };

    // =========================================================================
    // Shared Multi-Row CPU HyperConnection Prefix Discovery & Execution
    // =========================================================================

    struct CPUGroupedHCRegion
    {
        int row_capacity = 0;
        Qwen4ExpStageRows hc_rows{};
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
    };

    bool discoverCPUGroupedHCRegion(const ComputeGraph &graph,
                                    const std::string &read_name,
                                    const std::string &previous_boundary,
                                    int expected_capacity,
                                    CPUGroupedHCRegion &out)
    {
        using Primitive = Qwen4ExpPrimitiveStage;
        const auto *read_node = graph.getNode(read_name);
        const auto *read_stage = read_node ? dynamic_cast<const Primitive *>(read_node->stage.get()) : nullptr;
        const auto *r = read_stage ? std::get_if<Primitive::ResidualRead>(&read_stage->getParams().operation) : nullptr;
        if (!r || read_stage->getParams().rows.capacity != expected_capacity ||
            expected_capacity < 2 || expected_capacity > kMaxVerifierRows)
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
        if (norm_stage->getParams().rows.capacity != expected_capacity ||
            norm_op.diagnostic_input_publication != Primitive::DiagnosticInputPublication::None ||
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
        if (!down_stage)
            return false;

        const auto validVerifierGEMM = [&](const GEMMStage::Params &p) -> bool {
            return p.m == expected_capacity && !p.needs_allreduce && p.output_range.empty() &&
                   !p.request_rows && !p.projection_row_work && !p.hc_short_k_read &&
                   !p.gated_norm && !p.do_swiglu && !p.bias && !p.bias_tensor &&
                   p.alpha == 1.0f && p.beta == 0.0f &&
                   p.prepared_store && p.prepared_ref && p.prepared_store->contains(*p.prepared_ref);
        };
        if (!validVerifierGEMM(down_stage->getParams()) || !validVerifierGEMM(up_stage->getParams()))
            return false;

        for (const auto &name : graph.getExecutionOrder())
        {
            const auto *node = graph.getNode(name);
            const auto *p = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
            if (!p || p == down_stage || p == up_stage)
                continue;
            const auto &a = p->getParams();
            if (a.A == norm_op.output.tensor && a.n == 4 && a.k == 4 * norm_op.hidden &&
                validVerifierGEMM(a) &&
                node->dependencies == std::vector<std::string>{out.branch_norm} &&
                name != graph.terminalNode())
            {
                if (!out.injection.empty())
                    return false;
                out.injection = name;
                out.inject_params = a;
            }
        }

        if (!previous_boundary.empty())
        {
            const auto *bnode = graph.getNode(previous_boundary);
            const auto *bprim = bnode ? dynamic_cast<const Primitive *>(bnode->stage.get()) : nullptr;
            const auto *bwrite = bprim ? std::get_if<Primitive::ResidualWrite>(&bprim->getParams().operation) : nullptr;
            const auto *norm_node = graph.getNode(out.branch_norm);
            if (bwrite && norm_node &&
                bnode->device == read_node->device &&
                bprim->getParams().rows.capacity == expected_capacity &&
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

        out.row_capacity = expected_capacity;
        out.hc_rows = read_stage->getParams().rows;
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
     * @brief Multi-row CPU HyperConnection prefix executor inside an active OpenMP team.
     *
     * Matches `M=1` `CPUHCLocalPrefix` down to exact `down_k_sub` K-partition reduction
     * order and TP-sharded `hc_down`/`hc_up`/`ResidualRead` communication, so `off == dyn`
     * achieves 0-ULP bit-exact parity across all 18 NativeQuantised codebooks and all ISAs.
     */
    class CPUGroupedHCPrefix final
    {
    public:
        CPUGroupedHCPrefix(DeviceId device, const CPUGroupedHCRegion &region, ITPContext *tp_ctx = nullptr)
            : device_(device),
              row_capacity_(region.row_capacity),
              hc_rows_(region.hc_rows),
              write_op_(region.write_op),
              norm_op_(*region.norm_op),
              down_params_(region.down_params),
              act_op_(region.activation_op),
              up_params_(region.up_params),
              read_op_(*region.read_op),
              inject_params_(region.inject_params),
              tp_ctx_(tp_ctx)
        {
            down_.bindFromGEMMParams(down_params_);
            up_.bindFromGEMMParams(up_params_);
            if (inject_params_)
                inject_.bindFromGEMMParams(*inject_params_);

            const size_t M = static_cast<size_t>(row_capacity_);
            norm_q8_.resize(M * static_cast<size_t>((4 * norm_op_.hidden + 31) / 32));
            up_primary_q8_.resize(M * static_cast<size_t>((up_.k + 31) / 32));
            up_residual_q8_.resize(M * static_cast<size_t>((up_.k + 31) / 32));

            if (up_.isTwoTermQ8Native() && up_params_.hc_residual_down)
            {
                cpu::native_quantised::validateCPUQ8ResidualSource(
                    up_.native_engine->packedWeights(), row_capacity_, up_.n, up_.k);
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
                    local_hc_act_.resize(M * static_cast<size_t>(down_.n / tp_degree_));
                    gathered_hc_act_.resize(M * static_cast<size_t>(down_.n));
                }
                if (tp_sharded_up_)
                {
                    local_mixed_.resize(M * static_cast<size_t>(read_op_.hidden / tp_degree_));
                    gathered_mixed_.resize(M * static_cast<size_t>(read_op_.hidden));
                }
            }
            // Pre-size K-partition partials for hc_down (max 16 rows * 8 chunks * 32 sub-tiles * 64 floats).
            const int down_chunks = std::max(1, (down_.n + 63) / 64);
            const int local_chunks = tp_sharded_down_ ? (down_chunks / tp_degree_) : down_chunks;
            down_partials_.resize(static_cast<size_t>(local_chunks) * M * 32u * 64u);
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
                : nullptr;
            p.read_normalized = bindingConstFloatPtr(read_op_.normalized);
            p.read_gate_logits = bindingConstFloatPtr(read_op_.gateLogits);
            p.read_output = bindingFloatPtr(read_op_.output);
            return p;
        }

        struct PostReadQuant
        {
            Q8_1Block *single_q8_dst = nullptr;
            CPUProjectionNumericalPolicy single_q8_policy = CPUProjectionNumericalPolicy::BackendNative;
            Q8_1Block *two_term_primary_dst = nullptr;
            Q8_1Block *two_term_residual_dst = nullptr;
            CPUProjectionNumericalPolicy two_term_policy = CPUProjectionNumericalPolicy::BackendNative;
            std::atomic<bool> *two_term_failed = nullptr;
            Q8_1Block *router_q8_dst = nullptr;
            bool fused_completed = false;
            bool two_term_completed = false;
        };

        int resolveLiveRows() const { return resolveLiveRowsHost(hc_rows_, device_); }

        bool executeInTeam(const ResolvedPointers &ptrs, int live_rows,
                           float *rounded_a_rows, DeviceWorkspaceManager *workspace, ISALevel isa,
                           PostReadQuant *post_quant = nullptr)
        {
            if (live_rows <= 0)
                return true;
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
                if (post_quant && post_quant->two_term_failed)
                    post_quant->two_term_failed->store(false, std::memory_order_relaxed);
            }

            // 1. Fused ResidualWrite + BranchRMSNorm [+ norm_q8_ quantization in L1d] across (row, branch).
            const int total_branches = live_rows * 4;
            const int pairs_per_branch = hidden / 64;
            const int blocks_per_branch = hidden / 32;
            const int bpr_norm = (4 * hidden + 31) / 32;
            const auto down_policy = down_.isSingleQ8Native()
                ? down_.native_engine->packedWeights().numerical_policy
                : CPUProjectionNumericalPolicy::BackendNative;
#pragma omp for schedule(static) nowait
            for (int rb = 0; rb < total_branches; ++rb)
            {
                const int r = rb >> 2;
                const int branch = rb & 3;
                const size_t row_base = static_cast<size_t>(r) * static_cast<size_t>(4 * hidden);
                const size_t ch_off = static_cast<size_t>(branch) * static_cast<size_t>(hidden);
                float *norm_dst = ptrs.norm_output + row_base + ch_off;
                if (write_op_)
                {
                    const float gate =
                        2.0f * (1.0f / (1.0f + std::exp(-(ptrs.write_gate_logits[r * 4 + branch] * 0.25f))));
                    qwen4exp::cpu_detail::residualWriteAndNormalizeBranch(
                        hidden, norm_op_.epsilon, gate,
                        ptrs.write_residual + row_base + ch_off,
                        ptrs.write_block + static_cast<size_t>(r) * static_cast<size_t>(hidden),
                        ptrs.gain + ch_off,
                        ptrs.write_output + row_base + ch_off,
                        norm_dst, vectorWidth);
                }
                else
                {
                    qwen4exp::cpu_detail::normalizeBranch(
                        hidden, norm_op_.epsilon,
                        ptrs.norm_input + row_base + ch_off,
                        ptrs.gain + ch_off,
                        norm_dst, vectorWidth);
                }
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
            cpu::retainedTeamBarrier();
            // Barrier publishes norm_output and norm_q8_.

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

            // 2. hc_down + hc_inject + ResidualDown + TwoTermQ8 + hc_up.
            bool fused_middle_done = false;
            bool used_tp_sharded_up = false;
#if defined(__AVX2__)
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

                if (cpu::native_quantised::nativeQuantisedUsesKPartitions(down_cfg.k_tiles))
                {
                    const int down_n = down_.n;
                    const int down_n_chunks = down_n / 64;
                    const int local_down_chunks = tp_sharded_down_ ? (down_n_chunks / tp_degree_) : down_n_chunks;
                    const int down_chunk_start = tp_sharded_down_ ? (tp_rank_ * local_down_chunks) : 0;
                    const int down_k_tiles = down_cfg.k_tiles;
                    const int down_k_blocks = down_packed.blocks_per_row;
                    const int down_bpt = (down_k_blocks + down_k_tiles - 1) / down_k_tiles;

                    // Exact same `down_k_sub` subdivision as M=1 RetainedCPUMegakernelStages.cpp
                    // so every K-sub-tile partial and ordered fold is 0-ULP bit-identical!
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
                        static_cast<size_t>(local_down_chunks * live_rows * eff_down_k_tiles) * 64u;

                    if (down_partials_.size() >= needed_partials)
                    {
                        const Q8_1Block *row_ptrs[kMaxVerifierRows];
                        for (int r = 0; r < live_rows; ++r)
                            row_ptrs[r] = norm_q8_.data() + static_cast<size_t>(r) * static_cast<size_t>(bpr_norm);

                        // Overlapped K-partitioned multi-row hc_down + optional Q8/FP32 hc_inject.
                        const bool inject_is_q8 = inject_params_ && share_norm_q8 && inject_.n <= 64;
                        const int extra_inj_task = inject_is_q8 ? 1 : 0;
#if LLAMINAR_COMPILED_WITH_AMX
                        cpu::native_quantised::codebook_panels_amx::AMXWorkerRegionGuard gv_hc_amx_guard;
#endif
#pragma omp for schedule(static, 1) nowait
                        for (int task = 0; task < total_down_tasks + extra_inj_task; ++task)
                        {
                            if (task == total_down_tasks)
                            {
                                const auto &inj_packed = inject_.native_engine->packedWeights();
                                alignas(64) float inj_tmp[kMaxVerifierRows][64];
                                CPUNativeQuantisedGemmKernel::project_multi_row_chunk_krange(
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
                            alignas(64) float tmp[kMaxVerifierRows][64];
                            CPUNativeQuantisedGemmKernel::project_multi_row_chunk_krange(
                                down_packed, row_ptrs, live_rows, tmp, chunk_idx, 64, kb_start, kb_end, isa);
                            for (int r = 0; r < live_rows; ++r)
                            {
                                float *dst = down_partials_.data() +
                                    (static_cast<size_t>(lc * live_rows + r) * static_cast<size_t>(eff_down_k_tiles) +
                                     static_cast<size_t>(ekt)) * 64u;
                                std::memcpy(dst, tmp[r], 64u * sizeof(float));
                            }
                        }
                        cpu::retainedTeamBarrier();

                        if (inject_params_ && !inject_is_q8)
                        {
                            if (inject_.isSingleQ8Native())
                            {
                                MultiRowNativeDesc idesc{
                                    .packed = &inject_.native_engine->packedWeights(),
                                    .output = ptrs.inject_out,
                                    .n = inject_.n,
                                    .policy_n = inject_.policy_n};
                                runMultiRowNativeBundleInTeam(norm_q8_.data(), live_rows, &idesc, 1, isa);
                            }
                            else if (!runMultiRowFloatGemvInTeam(
                                         norm_op_.output.tensor, ptrs.norm_output, live_rows,
                                         inject_, ptrs.inject_c_tensor, ptrs.inject_out,
                                         rounded_a_rows, &float_status_, workspace, isa))
                            {
                                return false;
                            }
                        }

                        // Reduce K-tile partials -> ResidualDown -> [allgather] -> TwoTermQ8.
                        const int up_bpr = up_packed.blocks_per_row;
                        const int local_down_n = local_down_chunks * 64;
                        constexpr int kMaxPrivateUpBlocks = 64;
                        alignas(64) Q8_1Block local_up_p[kMaxPrivateUpBlocks];
                        alignas(64) Q8_1Block local_up_r[kMaxPrivateUpBlocks];
                        const Q8_1Block *up_p_ptr = up_primary_q8_.data();
                        const Q8_1Block *up_r_ptr = up_residual_q8_.data();
                        const size_t total_up_blks = static_cast<size_t>(live_rows) * static_cast<size_t>(up_bpr);
                        if (tp_sharded_down_)
                        {
                            if (live_rows <= 4 && static_cast<int>(total_up_blks) <= kMaxPrivateUpBlocks)
                            {
                                // Zero-barrier master bridge + private L1d TwoTermQ8 quantization:
                                // eliminates 2 full 28-core barriers x 80 HC sites = 160 barriers/txn!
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
                                // Keep `ptrs.activated_out` bit-exact without adding a barrier
                                // (published by `hc_up`'s exit barrier).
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
#pragma omp for schedule(static) nowait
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
                            cpu::retainedTeamBarrier();
                            if (!tp_ctx_->allgatherFloats(
                                    local_hc_act_.data(), gathered_hc_act_.data(),
                                    static_cast<size_t>(live_rows * local_down_n)))
                                return false;
                            const int q_tasks = live_rows * tp_degree_ * local_down_chunks;
#pragma omp for schedule(static) nowait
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
                            cpu::retainedTeamBarrier();
                            if (fused_hc_failed_.load(std::memory_order_relaxed))
                                return false;
                            }
                        }
                        else
                        {
                            const int red_tasks = live_rows * down_n_chunks;
#pragma omp for schedule(static) nowait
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
                            cpu::retainedTeamBarrier();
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
                // General multi-row HC middle fallback (Scalar, ARM64 NEON, non-K-par, float weights).
                if (down_.isSingleQ8Native())
                {
                    if (!fuse_norm_q8)
                        quantizeRowsToQ8InTeam(ptrs.norm_output, norm_q8_.data(), live_rows, down_.k, down_policy);
                    std::array<MultiRowNativeDesc, 2> descs{};
                    int nd = 0;
                    descs[nd++] = {.packed = &down_.native_engine->packedWeights(),
                                   .output = ptrs.down_out, .n = down_.n, .policy_n = down_.policy_n};
                    if (share_norm_q8)
                        descs[nd++] = {.packed = &inject_.native_engine->packedWeights(),
                                       .output = ptrs.inject_out, .n = inject_.n, .policy_n = inject_.policy_n};
                    runMultiRowNativeBundleInTeam(norm_q8_.data(), live_rows, descs.data(), nd, isa);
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
                        MultiRowNativeDesc d{.packed = &inject_.native_engine->packedWeights(),
                                             .output = ptrs.inject_out, .n = inject_.n, .policy_n = inject_.policy_n};
                        runMultiRowNativeBundleInTeam(norm_q8_.data(), live_rows, &d, 1, isa);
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
#pragma omp for schedule(static) nowait
                    for (int r = 0; r < live_rows; ++r)
                    {
                        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(low_rank);
                        qwen4exp::cpu_detail::residualDownChannels(
                            ptrs.act_input + off, ptrs.act_output + off, 0, low_rank, vectorWidth);
                    }
                    cpu::retainedTeamBarrier();
                }

                if (up_.isTwoTermQ8Native())
                {
                    const auto &up_packed = up_.native_engine->packedWeights();
                    const int up_bpr = up_packed.blocks_per_row;
                    const float *src_up = ptrs.activated_out ? ptrs.activated_out : ptrs.down_out;
                    const bool do_rd = (up_params_.hc_residual_down.has_value() && ptrs.activated_out != nullptr);
                    const int total_blks = live_rows * up_bpr;
#pragma omp for schedule(static) nowait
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
                    cpu::retainedTeamBarrier();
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
                    MultiRowNativeDesc d{.packed = &up_.native_engine->packedWeights(),
                                         .output = ptrs.up_out, .n = up_.n, .policy_n = up_.policy_n};
                    runMultiRowNativeBundleInTeam(up_primary_q8_.data(), live_rows, &d, 1, isa);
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

            // 3. ResidualRead (+ optional TP-sharded allgather + fused post-read Q8_1 quantization).
            auto compute_read_range = [&](int r, int begin, int len, float *dst) noexcept {
                const size_t row4_off = static_cast<size_t>(r) * static_cast<size_t>(4 * hidden);
                const float *norm_in = ptrs.read_normalized + row4_off;
                const float *gate_in = ptrs.read_gate_logits + row4_off;
                int local_c = 0;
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
            auto compute_read_block64 = [&](int r, int ch0, float *dst64) noexcept {
                compute_read_range(r, ch0, 64, dst64);
            };
            const int bpr_mixed = hidden / 32;
            auto quantize_post_block64 = [&](int r, int blk, const float *src64) noexcept {
                if (!post_quant)
                    return;
                const size_t base = static_cast<size_t>(r) * static_cast<size_t>(bpr_mixed) + static_cast<size_t>(blk * 2);
                if (post_quant->two_term_primary_dst && post_quant->two_term_residual_dst)
                {
                    if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                            src64, post_quant->two_term_primary_dst[base],
                            post_quant->two_term_residual_dst[base],
                            post_quant->two_term_policy, use_avx512) ||
                        !cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                            src64 + 32, post_quant->two_term_primary_dst[base + 1u],
                            post_quant->two_term_residual_dst[base + 1u],
                            post_quant->two_term_policy, use_avx512))
                    {
                        if (post_quant->two_term_failed)
                            post_quant->two_term_failed->store(true, std::memory_order_relaxed);
                    }
                }
                if (post_quant->single_q8_dst)
                {
                    cpu::native_quantised::quantizeTwoActivationBlocks(
                        src64, post_quant->single_q8_dst[base],
                        post_quant->single_q8_dst[base + 1u], post_quant->single_q8_policy);
                }
                if (post_quant->router_q8_dst && post_quant->router_q8_dst != post_quant->single_q8_dst)
                {
                    cpu::native_quantised::quantizeTwoActivationBlocks(
                        src64, post_quant->router_q8_dst[base],
                        post_quant->router_q8_dst[base + 1u], CPUProjectionNumericalPolicy::GPUAlignedExpert);
                }
            };

            if (used_tp_sharded_up && (hidden % (64 * tp_degree_)) == 0)
            {
                const int local_hidden = hidden / tp_degree_;
                const int local_blocks = local_hidden / 64;
                const int global_blk_off = tp_rank_ * local_blocks;
                const int total_local = live_rows * local_blocks;
#pragma omp for schedule(static) nowait
                for (int t = 0; t < total_local; ++t)
                {
                    const int r = t / local_blocks;
                    const int lblk = t % local_blocks;
                    const int gblk = global_blk_off + lblk;
                    float *ldst = local_mixed_.data() +
                        static_cast<size_t>(r) * static_cast<size_t>(local_hidden) +
                        static_cast<size_t>(lblk) * 64u;
                    compute_read_block64(r, gblk * 64, ldst);
                    std::memcpy(ptrs.read_output + static_cast<size_t>(r) * static_cast<size_t>(hidden) + gblk * 64,
                                ldst, 64u * sizeof(float));
                    if (post_quant)
                        quantize_post_block64(r, gblk, ldst);
                }
                cpu::retainedTeamBarrier();
                if (!tp_ctx_->allgatherFloats(
                        local_mixed_.data(), gathered_mixed_.data(),
                        static_cast<size_t>(live_rows * local_hidden)))
                    return false;

                const int remote_ranks = tp_degree_ - 1;
                const int total_remote = live_rows * remote_ranks * local_blocks;
#pragma omp for schedule(static) nowait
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
                    float *dst = ptrs.read_output + static_cast<size_t>(r) * static_cast<size_t>(hidden) + gblk * 64;
                    std::memcpy(dst, src, 64u * sizeof(float));
                    if (post_quant)
                        quantize_post_block64(r, gblk, src);
                }
                cpu::retainedTeamBarrier();
                if (post_quant)
                {
                    post_quant->fused_completed =
                        (post_quant->single_q8_dst != nullptr || post_quant->router_q8_dst != nullptr);
                    post_quant->two_term_completed =
                        (post_quant->two_term_primary_dst != nullptr && post_quant->two_term_residual_dst != nullptr);
                }
            }
            else if ((hidden % 64) == 0)
            {
                const int n_blocks = hidden / 64;
                const int total_blks = live_rows * n_blocks;
#pragma omp for schedule(static) nowait
                for (int t = 0; t < total_blks; ++t)
                {
                    const int r = t / n_blocks;
                    const int blk = t % n_blocks;
                    float *dst = ptrs.read_output + static_cast<size_t>(r) * static_cast<size_t>(hidden) + blk * 64;
                    compute_read_block64(r, blk * 64, dst);
                    if (post_quant)
                        quantize_post_block64(r, blk, dst);
                }
                cpu::retainedTeamBarrier();
                if (post_quant)
                {
                    post_quant->fused_completed =
                        (post_quant->single_q8_dst != nullptr || post_quant->router_q8_dst != nullptr);
                    post_quant->two_term_completed =
                        (post_quant->two_term_primary_dst != nullptr && post_quant->two_term_residual_dst != nullptr);
                }
            }
            else
            {
#pragma omp for schedule(static) nowait
                for (int r = 0; r < live_rows; ++r)
                {
                    compute_read_range(r, 0, hidden,
                                       ptrs.read_output + static_cast<size_t>(r) * static_cast<size_t>(hidden));
                }
                cpu::retainedTeamBarrier();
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
        DeviceId device_;
        int row_capacity_ = 0;
        Qwen4ExpStageRows hc_rows_{};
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
        CPUVerifierProjHandle down_;
        CPUVerifierProjHandle up_;
        CPUVerifierProjHandle inject_;
        AlignedVector<Q8_1Block> norm_q8_;
        AlignedVector<Q8_1Block> up_primary_q8_;
        AlignedVector<Q8_1Block> up_residual_q8_;
        AlignedVector<float> down_partials_;
        AlignedVector<float> local_hc_act_;
        AlignedVector<float> gathered_hc_act_;
        AlignedVector<float> local_mixed_;
        AlignedVector<float> gathered_mixed_;
        bool up_two_term_validated_ = false;
        std::atomic<bool> fused_hc_failed_{false};
        float float_status_ = 1.0f;
    };

    // =========================================================================
    // Megakernel 1: RetainedCPUGroupedVerifierGDNStage
    // =========================================================================

    struct CPUVerifierGDNDecl
    {
        int row_capacity = 0;
        GDNProjectionStage::Params proj;
        ShortConv1dStage::Params conv;
        GDNRecurrenceStage::Params rec;
        GatedRMSNormStage::Params norm;
        GEMMStage::Params out_proj;
    };

    class RetainedCPUGroupedVerifierGDNStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        RetainedCPUGroupedVerifierGDNStage(const CPUGroupedHCRegion &hc_region,
                                           CPUVerifierGDNDecl decl,
                                           ContractedVerifierMeta meta,
                                           ITPContext *tp_ctx)
            : IComputeStage(decl.proj.device_id),
              hc_(decl.proj.device_id, hc_region, tp_ctx),
              decl_(std::move(decl)),
              meta_(std::move(meta)),
              conv_state_owner_(decl_.conv),
              rec_state_owner_(decl_.rec),
              conv_kernel_(dynamic_cast<CPUShortConvolution *>(decl_.conv.kernel)),
              rec_kernel_(dynamic_cast<CPUGatedDeltaNet *>(decl_.rec.kernel))
        {
            require(device().is_cpu() && conv_kernel_ && rec_kernel_,
                    "RetainedCPUGroupedVerifierGDNStage requires CPU ShortConv and GatedDeltaNet kernels");
            const auto &p = decl_.proj;
            projs_[0].bindFromRef(p.w_qkv, p.prepared_store, *p.prepared_ref_qkv,
                                  p.n_qkv, p.k, std::nullopt, p.qkv_operand_precision);
            if (projs_[0].isTwoTermQ8Native())
            {
                cpu::native_quantised::validateCPUQ8ResidualSource(
                    projs_[0].native_engine->packedWeights(), decl_.row_capacity, projs_[0].n, projs_[0].k);
                qkv_two_term_validated_ = true;
            }
            projs_[1].bindFromRef(p.w_z, p.prepared_store, *p.prepared_ref_z, p.n_z, p.k);
            projs_[2].bindFromRef(p.w_a, p.prepared_store, *p.prepared_ref_a, p.n_a, p.k);
            projs_[3].bindFromRef(p.w_b, p.prepared_store, *p.prepared_ref_b, p.n_b, p.k);
            out_proj_.bindFromGEMMParams(decl_.out_proj);

            const size_t M = static_cast<size_t>(decl_.row_capacity);
            mixed_q8_.resize(M * static_cast<size_t>((p.k + 31) / 32));
            mixed_residual_q8_.resize(M * static_cast<size_t>((p.k + 31) / 32));
            out_proj_q8_.resize(M * static_cast<size_t>((decl_.out_proj.k + 31) / 32));
            const size_t max_k = static_cast<size_t>(std::max({hc_.maxFloatK(), p.k, decl_.out_proj.k}));
            rounded_a_rows_.resize(M * max_k);
        }

        ComputeStageType type() const override { return ComputeStageType::GDN_PROJECTION; }
        std::string name() const override { return "retained_cpu_grouped_verifier_gdn_megakernel"; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
        StageBufferContract bufferContract() const override { return meta_.contract; }
        StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }

        WorkspaceRequirements getWorkspaceRequirements(int m, int n = 0, int k = 0) const override
        {
            WorkspaceRequirements req = meta_.workspace_reqs;
            req.merge(conv_state_owner_.getWorkspaceRequirements(m, n, k));
            req.merge(rec_state_owner_.getWorkspaceRequirements(m, n, k));
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *ws) override
        {
            workspace_ = ws;
            conv_state_owner_.bindWorkspace(ws);
            rec_state_owner_.bindWorkspace(ws);
            team_resolved_valid_ = false;
        }

        void unbindWorkspace() override
        {
            conv_state_owner_.unbindWorkspace();
            rec_state_owner_.unbindWorkspace();
            workspace_ = nullptr;
            team_resolved_valid_ = false;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        bool hasDynamicParams() const override { return true; }

        void updateDynamicParams(int pos_offset, int seq_len) override
        {
            conv_state_owner_.updateDynamicParams(pos_offset, seq_len);
            rec_state_owner_.updateDynamicParams(pos_offset, seq_len);
            team_resolved_valid_ = false;
        }

        void resetSessionState() override
        {
            IComputeStage::resetSessionState();
            conv_state_owner_.resetSessionState();
            rec_state_owner_.resetSessionState();
            team_resolved_valid_ = false;
        }

        bool hasVerifierStateCapture() const override
        {
            return conv_state_owner_.hasVerifierStateCapture() || rec_state_owner_.hasVerifierStateCapture();
        }

        bool requiresVerifierStateCaptureForPublication() const override
        {
            return conv_state_owner_.requiresVerifierStateCaptureForPublication() ||
                   rec_state_owner_.requiresVerifierStateCaptureForPublication();
        }

        bool planCPUVerifierStateRestoreRows(const int *rows, int requests,
                                             std::vector<CPUVerifierStateRestorePlan> &plans) override
        {
            const bool conv_ok = !conv_state_owner_.hasVerifierStateCapture() ||
                                 conv_state_owner_.planCPUVerifierStateRestoreRows(rows, requests, plans);
            const bool rec_ok = !rec_state_owner_.hasVerifierStateCapture() ||
                                rec_state_owner_.planCPUVerifierStateRestoreRows(rows, requests, plans);
            return conv_ok && rec_ok;
        }

        bool restoreVerifierStateCaptureRow(int row, void *stream = nullptr) override
        {
            if (conv_state_owner_.hasVerifierStateCapture() &&
                !conv_state_owner_.restoreVerifierStateCaptureRow(row, stream))
                return false;
            if (rec_state_owner_.hasVerifierStateCapture() &&
                !rec_state_owner_.restoreVerifierStateCaptureRow(row, stream))
                return false;
            return true;
        }

        bool restoreVerifierStateCaptureRows(const int *rows, int requests, void *stream = nullptr) override
        {
            if (conv_state_owner_.hasVerifierStateCapture() &&
                !conv_state_owner_.restoreVerifierStateCaptureRows(rows, requests, stream))
                return false;
            if (rec_state_owner_.hasVerifierStateCapture() &&
                !rec_state_owner_.restoreVerifierStateCaptureRows(rows, requests, stream))
                return false;
            return true;
        }

        void clearVerifierStateCaptureBindingAfterPublication() override
        {
            conv_state_owner_.clearVerifierStateCaptureBindingAfterPublication();
            rec_state_owner_.clearVerifierStateCaptureBindingAfterPublication();
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addOutput("attn_proj", decl_.out_proj.C, decl_.row_capacity, decl_.out_proj.n);
            return info;
        }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return CPURetainedTeamMode::CollectiveTeam;
        }

        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            const int live = hc_.resolveLiveRows();
            const ISALevel cur_isa = activeISALevel();
            // Re-bind manager-owned verifier state capture slots onto the shared GDN kernels:
            // prefill or M=1 decode runs between verifier calls clear the shared kernel's
            // verifier workspace bindings.
            if (workspace_)
            {
                conv_state_owner_.bindWorkspace(workspace_);
                rec_state_owner_.bindWorkspace(workspace_);
            }
            conv_kernel_->prepareVerifierSnapshotsScratch(decl_.row_capacity, decl_.conv.channels);
            const int nkh = decl_.rec.n_k_heads > 0 ? decl_.rec.n_k_heads : decl_.rec.n_heads;
            rec_scratch_ok_ = rec_kernel_->prepareMergedVerifierScratch(
                std::max(1, live), nkh, decl_.rec.n_heads, decl_.rec.d_k, decl_.rec.d_v);

            auto &r = team_resolved_;
            r.live_rows = live;
            r.isa = cur_isa;
            r.conv_has_snap = conv_state_owner_.cpuVerifierStateCaptureSlots(
                r.conv_snap_slots, r.conv_snap_rows, r.conv_snap_stride);
            r.rec_has_snap = rec_state_owner_.cpuVerifierStateCaptureSlots(
                r.rec_snap_slots, r.rec_snap_rows, r.rec_snap_stride);

            if (team_resolved_valid_ && r.cached_isa == cur_isa)
            {
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }
            r.cached_isa = cur_isa;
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
            bool shared_set = false;
            r.all_native_same_policy = true;
            for (int i = 0; i < 4; ++i)
            {
                if (projs_[i].isSingleQ8Native())
                {
                    const auto pol = projs_[i].native_engine->packedWeights().numerical_policy;
                    if (!shared_set) { r.shared_native_policy = pol; shared_set = true; }
                    else if (pol != r.shared_native_policy) r.all_native_same_policy = false;
                    r.native_descs[r.native_count++] = MultiRowNativeDesc{
                        .packed = &projs_[i].native_engine->packedWeights(),
                        .output = r.proj_out_ptrs[i],
                        .n = projs_[i].n,
                        .policy_n = projs_[i].policy_n};
                }
            }
            r.hc_ptrs = hc_.resolvePointers();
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
            const int live = r.live_rows;
            if (live <= 0)
                return true;
            if (!rec_scratch_ok_ || !r.conv_has_snap || !r.rec_has_snap)
            {
                if (!already_in_team || omp_get_thread_num() == 0)
                {
                    LOG_ERROR("[RetainedCPUGroupedVerifierGDNStage] preflight failed: rec_scratch_ok="
                              << rec_scratch_ok_ << " conv_has_snap=" << r.conv_has_snap
                              << " rec_has_snap=" << r.rec_has_snap << " live=" << live);
                }
                return false;
            }

            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);

            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                // 1. HC prefix (+ fused TwoTermQ8 / SingleQ8 quantization of mixed[live, H] in L1d).
                CPUGroupedHCPrefix::PostReadQuant post_quant{};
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
                }
                else if (want_fused_mixed_q8)
                {
                    post_quant.single_q8_dst = mixed_q8_.data();
                    post_quant.single_q8_policy = r.shared_native_policy;
                }
                const bool pass_pq = want_fused_two_term_qkv || want_fused_mixed_q8;
                if (!hc_.executeInTeam(r.hc_ptrs, live, rounded_a_rows_.data(), workspace_, r.isa,
                                       pass_pq ? &post_quant : nullptr))
                {
                    ok.store(false, std::memory_order_relaxed);
                }

                // 2. GDN projections: QKV (TwoTermQ8 or SingleQ8), Z, A, B across all `live` rows!
                if (ok.load(std::memory_order_relaxed))
                {
                    bool mixed_q8_ready = post_quant.fused_completed;
                    CPUProjectionNumericalPolicy mixed_q8_policy = r.shared_native_policy;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    const auto q8_isa = cpu::native_quantised::neon_execution::instruction(
                        cpu::native_quantised::ISAPath::AUTO);
#else
                    const bool q8_isa = (r.isa >= ISALevel::AVX512);
#endif
                    if (projs_[0].isTwoTermQ8Native())
                    {
                        const auto &qkv_packed = projs_[0].native_engine->packedWeights();
                        const size_t total_qkv_blks = static_cast<size_t>(live) * static_cast<size_t>(qkv_packed.blocks_per_row);
                        if (post_quant.two_term_completed)
                        {
                            if (q8_corr_failed_.load(std::memory_order_relaxed))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                            else
                            {
                                const bool skip_qkv_bar =
                                    r.native_count > 0 && r.all_native_same_policy &&
                                    post_quant.two_term_policy == r.shared_native_policy;
                                cpu::native_quantised::cpuQ8ResidualProjectionWorkshare(
                                    qkv_packed, r.proj_out_ptrs[0], live,
                                    std::span<const Q8_1Block>(mixed_q8_.data(), total_qkv_blks),
                                    std::span<const Q8_1Block>(mixed_residual_q8_.data(), total_qkv_blks),
                                    q8_isa, /*reserve_last_worker=*/0, /*no_barrier=*/skip_qkv_bar);
                                mixed_q8_ready = true;
                                mixed_q8_policy = post_quant.two_term_policy;
                            }
                        }
                        else
                        {
                            if (omp_get_thread_num() == 0)
                                q8_corr_failed_.store(false, std::memory_order_relaxed);
                            cpu::retainedTeamBarrier();
                            const int bpr = qkv_packed.blocks_per_row;
                            const int total_blks = live * bpr;
                            const bool use_avx512 = (r.isa >= ISALevel::AVX512);
#pragma omp for schedule(static) nowait
                            for (int t = 0; t < total_blks; ++t)
                            {
                                const int row = t / bpr;
                                const int blk = t % bpr;
                                if (!cpu::native_quantised::quantizeTwoTermQ8BlockChecked(
                                        r.mixed_ptr + static_cast<size_t>(row) * static_cast<size_t>(projs_[0].k) + blk * 32,
                                        mixed_q8_[static_cast<size_t>(t)],
                                        mixed_residual_q8_[static_cast<size_t>(t)],
                                        qkv_packed.numerical_policy, use_avx512))
                                {
                                    q8_corr_failed_.store(true, std::memory_order_relaxed);
                                }
                            }
                            cpu::retainedTeamBarrier();
                            if (q8_corr_failed_.load(std::memory_order_relaxed))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                            else
                            {
                                const bool skip_qkv_bar =
                                    r.native_count > 0 && r.all_native_same_policy &&
                                    qkv_packed.numerical_policy == r.shared_native_policy;
                                cpu::native_quantised::cpuQ8ResidualProjectionWorkshare(
                                    qkv_packed, r.proj_out_ptrs[0], live,
                                    std::span<const Q8_1Block>(mixed_q8_.data(), total_qkv_blks),
                                    std::span<const Q8_1Block>(mixed_residual_q8_.data(), total_qkv_blks),
                                    q8_isa, /*reserve_last_worker=*/0, /*no_barrier=*/skip_qkv_bar);
                                mixed_q8_ready = true;
                                mixed_q8_policy = qkv_packed.numerical_policy;
                            }
                        }
                    }

                    if (ok.load(std::memory_order_relaxed) && r.native_count > 0)
                    {
                        if (r.all_native_same_policy)
                        {
                            if (!mixed_q8_ready || mixed_q8_policy != r.shared_native_policy)
                            {
                                quantizeRowsToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), live, decl_.proj.k, r.shared_native_policy);
                                mixed_q8_ready = true;
                                mixed_q8_policy = r.shared_native_policy;
                            }
                            runMultiRowNativeBundleInTeam(mixed_q8_.data(), live, r.native_descs.data(), r.native_count, r.isa);
                        }
                        else
                        {
                            for (int i = 0; i < 4; ++i)
                            {
                                if (!projs_[i].isSingleQ8Native())
                                    continue;
                                const auto pol = projs_[i].native_engine->packedWeights().numerical_policy;
                                if (!mixed_q8_ready || mixed_q8_policy != pol)
                                {
                                    quantizeRowsToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), live, projs_[i].k, pol);
                                    mixed_q8_ready = true;
                                    mixed_q8_policy = pol;
                                }
                                MultiRowNativeDesc d{.packed = &projs_[i].native_engine->packedWeights(),
                                                     .output = r.proj_out_ptrs[i], .n = projs_[i].n, .policy_n = projs_[i].policy_n};
                                runMultiRowNativeBundleInTeam(mixed_q8_.data(), live, &d, 1, r.isa);
                            }
                        }
                    }

                    // Floating GDN projections (typically A & B).
                    if (ok.load(std::memory_order_relaxed))
                    {
                        const bool a_float = !projs_[2].isSingleQ8Native() && !projs_[2].isTwoTermQ8Native();
                        const bool b_float = !projs_[3].isSingleQ8Native() && !projs_[3].isTwoTermQ8Native();
                        bool ab_done = false;
                        if (a_float && b_float)
                        {
                            ab_done = runPairedMultiRowFloatGemvInTeam(
                                r.mixed_ptr, live, projs_[2], r.proj_out_ptrs[2],
                                projs_[3], r.proj_out_ptrs[3], rounded_a_rows_.data(), r.isa);
                        }
                        for (int i = 0; i < 4; ++i)
                        {
                            if (projs_[i].isSingleQ8Native() || projs_[i].isTwoTermQ8Native())
                                continue;
                            if (ab_done && (i == 2 || i == 3))
                                continue;
                            if (!runMultiRowFloatGemvInTeam(
                                    r.mixed_tensor, r.mixed_ptr, live, projs_[i],
                                    r.proj_out_tensors[i], r.proj_out_ptrs[i],
                                    rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                            {
                                ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                }

                // 3. In-team ShortConv1d + per-row state snapshots (0 forks, 0 mallocs!).
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!conv_kernel_->forwardWithStateSnapshotsInTeam(
                            r.proj_out_ptrs[0], r.conv_weight, r.conv_bias, r.conv_out, r.conv_state,
                            live, decl_.conv.channels, decl_.conv.kernel_size,
                            r.conv_snap_slots, r.conv_snap_stride, r.conv_snap_rows, true))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }

                // 4+5. In-team merged-QKV GDNRecurrence + fused per-head GatedRMSNorm + out_proj_q8_!
                const bool fuse_out_q8 =
                    out_proj_.isSingleQ8Native() && (r.gn_norm_dim % 64) == 0 &&
                    out_proj_.k == static_cast<int>(r.gn_feature_dim);
                const auto out_policy = fuse_out_q8
                    ? out_proj_.native_engine->packedWeights().numerical_policy
                    : CPUProjectionNumericalPolicy::BackendNative;
                const int bpr_out = out_proj_.k / 32;
                const bool fuse_gn_into_gdn =
                    (r.gn_groups == decl_.rec.n_heads) &&
                    (r.gn_norm_dim == static_cast<size_t>(decl_.rec.d_v)) &&
                    (r.gn_feature_dim == static_cast<size_t>(decl_.rec.n_heads) * static_cast<size_t>(decl_.rec.d_v));

                struct FusedVerifierPostHeadCtx
                {
                    const TeamResolved *r;
                    const CPUVerifierGDNDecl *decl;
                    Q8_1Block *out_q8;
                    int live;
                    int bpr_out;
                    bool fuse_out_q8;
                    CPUProjectionNumericalPolicy out_policy;
                };
                FusedVerifierPostHeadCtx post_ctx{
                    &r, &decl_, out_proj_q8_.data(), live, bpr_out, fuse_out_q8, out_policy};
                void (*const post_head_cb)(int, void *) = [](int head, void *user_ctx) {
                    const auto *ctx = static_cast<const FusedVerifierPostHeadCtx *>(user_ctx);
                    const auto &tr = *ctx->r;
                    const size_t off = static_cast<size_t>(head) * tr.gn_norm_dim;
                    const size_t pairs = tr.gn_norm_dim / 64u;
                    for (int row = 0; row < ctx->live; ++row)
                    {
                        const size_t row_off = static_cast<size_t>(row) * tr.gn_feature_dim;
                        float *x_ptr = tr.rec_out + row_off + off;
                        applyCPUGatedRMSNormGroup(
                            tr.rec_out + row_off, tr.proj_out_ptrs[1] + row_off, tr.gn_gamma, tr.rec_out + row_off,
                            off, tr.gn_norm_dim, tr.gn_gamma_period,
                            ctx->decl->norm.eps, ctx->decl->norm.subtract_one, ctx->decl->norm.gate_activation);
                        if (ctx->fuse_out_q8)
                        {
                            Q8_1Block *q8_dst = ctx->out_q8 +
                                static_cast<size_t>(row) * static_cast<size_t>(ctx->bpr_out) + (off / 32u);
                            for (size_t p = 0; p < pairs; ++p)
                            {
                                cpu::native_quantised::quantizeTwoActivationBlocks(
                                    x_ptr + p * 64u, q8_dst[p * 2u], q8_dst[p * 2u + 1u], ctx->out_policy);
                            }
                        }
                    }
                };

                if (ok.load(std::memory_order_relaxed))
                {
                    const int nkh = decl_.rec.n_k_heads > 0 ? decl_.rec.n_k_heads : decl_.rec.n_heads;
                    const int qkv_stride = 2 * nkh * decl_.rec.d_k + decl_.rec.n_heads * decl_.rec.d_v;
                    if (!rec_kernel_->executeMergedVerifierInTeam(
                            r.conv_out, qkv_stride, r.proj_out_ptrs[2], r.proj_out_ptrs[3],
                            r.a_log, r.dt_bias, r.rec_out, r.rec_state,
                            live, nkh, decl_.rec.n_heads, decl_.rec.d_k, decl_.rec.d_v,
                            decl_.rec.global_v_head_offset, decl_.rec.use_qk_l2norm,
                            r.rec_snap_slots, r.rec_snap_stride, r.rec_snap_rows,
                            fuse_gn_into_gdn ? post_head_cb : nullptr,
                            fuse_gn_into_gdn ? &post_ctx : nullptr))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }

                // Fallback unfused GatedRMSNorm + out_proj_q8_ when gn_groups != n_heads, then ssm_out!
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!fuse_gn_into_gdn)
                    {
                        const int total_groups = live * r.gn_groups;
#pragma omp for schedule(static) nowait
                        for (int rg = 0; rg < total_groups; ++rg)
                        {
                            const int row = rg / r.gn_groups;
                            const int g = rg % r.gn_groups;
                            const size_t row_off = static_cast<size_t>(row) * r.gn_feature_dim;
                            const size_t off = static_cast<size_t>(g) * r.gn_norm_dim;
                            float *x_ptr = r.rec_out + row_off + off;
                            applyCPUGatedRMSNormGroup(
                                r.rec_out + row_off, r.proj_out_ptrs[1] + row_off, r.gn_gamma, r.rec_out + row_off,
                                off, r.gn_norm_dim, r.gn_gamma_period,
                                decl_.norm.eps, decl_.norm.subtract_one, decl_.norm.gate_activation);
                            if (fuse_out_q8)
                            {
                                Q8_1Block *q8_dst = out_proj_q8_.data() +
                                    static_cast<size_t>(row) * static_cast<size_t>(bpr_out) + (off / 32u);
                                const size_t pairs = r.gn_norm_dim / 64u;
                                for (size_t p = 0; p < pairs; ++p)
                                {
                                    cpu::native_quantised::quantizeTwoActivationBlocks(
                                        x_ptr + p * 64u, q8_dst[p * 2u], q8_dst[p * 2u + 1u], out_policy);
                                }
                            }
                        }
                        cpu::retainedTeamBarrier();
                    }

                    if (out_proj_.isSingleQ8Native())
                    {
                        if (!fuse_out_q8)
                            quantizeRowsToQ8InTeam(r.rec_out, out_proj_q8_.data(), live, out_proj_.k,
                                                   out_proj_.native_engine->packedWeights().numerical_policy);
                        MultiRowNativeDesc d{.packed = &out_proj_.native_engine->packedWeights(),
                                             .output = r.out_proj_dst, .n = out_proj_.n, .policy_n = out_proj_.policy_n};
                        runMultiRowNativeBundleInTeam(out_proj_q8_.data(), live, &d, 1, r.isa);
                    }
                    else if (!runMultiRowFloatGemvInTeam(
                                 r.out_proj_in_tensor, r.rec_out, live, out_proj_,
                                 r.out_proj_c_tensor, r.out_proj_dst,
                                 rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
            };
            OMP_LAYER_PARALLEL(run_team(););
            return ok.load(std::memory_order_relaxed);
        }

    private:
        struct TeamResolved
        {
            int live_rows = 0;
            ISALevel isa = ISALevel::Scalar;
            ISALevel cached_isa = ISALevel::Scalar;
            bool conv_has_snap = false;
            float *conv_snap_slots = nullptr;
            int conv_snap_rows = 0;
            int conv_snap_stride = 0;
            bool rec_has_snap = false;
            float *rec_snap_slots = nullptr;
            int rec_snap_rows = 0;
            int rec_snap_stride = 0;
            const TensorBase *mixed_tensor = nullptr;
            const float *mixed_ptr = nullptr;
            std::array<TensorBase *, 4> proj_out_tensors{};
            std::array<float *, 4> proj_out_ptrs{};
            std::array<MultiRowNativeDesc, 4> native_descs{};
            int native_count = 0;
            CPUProjectionNumericalPolicy shared_native_policy = CPUProjectionNumericalPolicy::BackendNative;
            bool all_native_same_policy = true;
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
            CPUGroupedHCPrefix::ResolvedPointers hc_ptrs{};
        };

        CPUGroupedHCPrefix hc_;
        CPUVerifierGDNDecl decl_;
        ContractedVerifierMeta meta_;
        ShortConv1dStage conv_state_owner_;
        GDNRecurrenceStage rec_state_owner_;
        CPUShortConvolution *conv_kernel_ = nullptr;
        CPUGatedDeltaNet *rec_kernel_ = nullptr;
        std::array<CPUVerifierProjHandle, 4> projs_{};
        CPUVerifierProjHandle out_proj_;
        bool qkv_two_term_validated_ = false;
        bool rec_scratch_ok_ = false;
        AlignedVector<Q8_1Block> mixed_q8_;
        AlignedVector<Q8_1Block> mixed_residual_q8_;
        AlignedVector<Q8_1Block> out_proj_q8_;
        AlignedVector<float> rounded_a_rows_;
        TeamResolved team_resolved_{};
        bool team_resolved_valid_ = false;
        std::atomic<bool> team_ok_{true};
        std::atomic<bool> q8_corr_failed_{false};
        float float_status_ = 1.0f;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

    // =========================================================================
    // Megakernel 2: RetainedCPUGroupedVerifierQSAStage
    // =========================================================================

    struct CPUVerifierQSADecl
    {
        int row_capacity = 0;
        FusedQKVGEMMStage::Params qkv;
        QGateSplitStage::Params split;
        std::optional<QKNormStage::Params> q_norm;
        std::optional<QKNormStage::Params> k_norm;
        RoPEStage::Params rope;
        QwenSparseAttentionStage::Params replay_stage;
        std::optional<QwenSparseAttentionStage::Params> snapshot_stage;
        KVCacheAppendStage::Params kv_append;
        GEMMStage::Params key_proj;
        std::optional<GEMMStage::Params> query_proj;
        std::optional<QwenSparseAttentionStage::Params> retain_stage;
        QwenSparseAttentionStage::Params indexer_stage;
        QwenSparseAttentionStage::Params attn_stage;
        std::optional<QwenSparseAttentionStage::Params> commit_stage;
        AttentionOutputGateStage::Params gate;
        GEMMStage::Params wo;
    };

    class RetainedCPUGroupedVerifierQSAStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        RetainedCPUGroupedVerifierQSAStage(const CPUGroupedHCRegion &hc_region,
                                           CPUVerifierQSADecl decl,
                                           ContractedVerifierMeta meta,
                                           ITPContext *tp_ctx)
            : IComputeStage(decl.qkv.device_id),
              hc_(decl.qkv.device_id, hc_region, tp_ctx),
              decl_(std::move(decl)),
              meta_(std::move(meta)),
              qsa_kernels_(qwen4exp::createCPUQwenSparseAttentionKernels()),
              fallback_kv_append_stage_(decl_.kv_append)
        {
            require(device().is_cpu() && qsa_kernels_ != nullptr,
                    "RetainedCPUGroupedVerifierQSAStage requires CPU QSA kernel bundle");
            if (decl_.retain_stage)
                retain_owner_.emplace(*decl_.retain_stage);
            const auto &qkv = decl_.qkv;
            qkv_projs_[0].bindFromRef(qkv.wq, qkv.prepared_store, *qkv.prepared_ref_q, qkv.n_q, qkv.k, qkv.original_output_slice_q);
            qkv_projs_[1].bindFromRef(qkv.wk, qkv.prepared_store, *qkv.prepared_ref_k, qkv.n_k, qkv.k, qkv.original_output_slice_k);
            qkv_projs_[2].bindFromRef(qkv.wv, qkv.prepared_store, *qkv.prepared_ref_v, qkv.n_v, qkv.k, qkv.original_output_slice_v);
            key_proj_.bindFromGEMMParams(decl_.key_proj);
            if (decl_.query_proj)
            {
                query_proj_.emplace();
                query_proj_->bindFromGEMMParams(*decl_.query_proj);
                if (decl_.query_proj->projection_row_work)
                    query_proj_row_work_ = std::make_unique<ProjectionRowWorkBinding>(
                        *decl_.query_proj->projection_row_work,
                        device(),
                        decl_.row_capacity,
                        decl_.query_proj->verifier_row_range,
                        decl_.query_proj->request_rows);
            }
            wo_proj_.bindFromGEMMParams(decl_.wo);

            const auto &idx_op = std::get<QwenSparseAttentionStage::Indexer>(decl_.indexer_stage.operation);
            indexer_freqs_ = qwen4exp::makeQwenSparsePowerFrequencies(idx_op.ropeTheta, idx_op.rotaryDim);
            key_neg_log_theta_ = -std::log(decl_.rope.theta_base);

            rope_eff_rotary_ = (decl_.rope.partial_rotary_factor > 0.0f && decl_.rope.partial_rotary_factor < 1.0f)
                ? static_cast<int>(std::round(decl_.rope.head_dim * decl_.rope.partial_rotary_factor))
                : decl_.rope.head_dim;
            if (rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0)
            {
                const auto angle_layout = primitives::rope_angle_layout(
                    static_cast<size_t>(decl_.row_capacity), static_cast<size_t>(rope_eff_rotary_ / 2));
                rope_angle_storage_.resize(angle_layout.bytes);
            }

            const size_t M = static_cast<size_t>(decl_.row_capacity);
            mixed_q8_.resize(M * static_cast<size_t>((qkv.k + 31) / 32));
            wo_q8_.resize(M * static_cast<size_t>((decl_.wo.k + 31) / 32));
            const size_t max_k = static_cast<size_t>(std::max({hc_.maxFloatK(), qkv.k, decl_.wo.k}));
            rounded_a_rows_.resize(M * max_k);
        }

        ComputeStageType type() const override { return ComputeStageType::GEMM_FUSED_QKV; }
        std::string name() const override { return "retained_cpu_grouped_verifier_qsa_megakernel"; }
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

        void updateDynamicParams(int pos_offset, int seq_len) override
        {
            decl_.rope.pos_offset = pos_offset;
            decl_.rope.seq_len = seq_len;
            fallback_kv_append_stage_.updateDynamicParams(pos_offset, seq_len);
            team_resolved_valid_ = false;
        }

        void updateDynamicPositionIds(const int *pos_ids, int seq_len) override
        {
            if (pos_ids && seq_len > 0)
            {
                position_ids_cache_.assign(pos_ids, pos_ids + seq_len);
                decl_.rope.position_ids = position_ids_cache_.data();
            }
            else
            {
                position_ids_cache_.clear();
                decl_.rope.position_ids = nullptr;
            }
        }

        void resetSessionState() override
        {
            IComputeStage::resetSessionState();
            team_resolved_valid_ = false;
        }

        bool hasVerifierStateCapture() const override
        {
            return retain_owner_.has_value() && retain_owner_->hasVerifierStateCapture();
        }
        bool requiresVerifierStateCaptureForPublication() const override
        {
            return retain_owner_.has_value() && retain_owner_->requiresVerifierStateCaptureForPublication();
        }
        CPUVerifierStateRestorePlan planCPUVerifierStateRestoreRow(int row) override
        {
            return retain_owner_ ? retain_owner_->planCPUVerifierStateRestoreRow(row) : CPUVerifierStateRestorePlan{};
        }
        bool planCPUVerifierStateRestoreRows(const int *rows, int requests,
                                             std::vector<CPUVerifierStateRestorePlan> &plans) override
        {
            return !retain_owner_ || retain_owner_->planCPUVerifierStateRestoreRows(rows, requests, plans);
        }
        bool restoreVerifierStateCaptureRow(int row, void *stream = nullptr) override
        {
            return !retain_owner_ || retain_owner_->restoreVerifierStateCaptureRow(row, stream);
        }
        bool restoreVerifierStateCaptureRows(const int *rows, int requests, void *stream = nullptr) override
        {
            return !retain_owner_ || retain_owner_->restoreVerifierStateCaptureRows(rows, requests, stream);
        }
        std::span<const BufferBinding> verifierStatePublicationInputs() const noexcept override
        {
            return retain_owner_ ? retain_owner_->verifierStatePublicationInputs() : std::span<const BufferBinding>{};
        }
        std::span<const BufferBinding> verifierStatePublicationOutputs() const noexcept override
        {
            return retain_owner_ ? retain_owner_->verifierStatePublicationOutputs() : std::span<const BufferBinding>{};
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addOutput("attn_proj", decl_.wo.C, decl_.row_capacity, decl_.wo.n);
            return info;
        }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return CPURetainedTeamMode::CollectiveTeam;
        }

        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            auto &r = team_resolved_;
            r.live_rows = hc_.resolveLiveRows();
            r.isa = activeISALevel();
            r.replay_ptr = bindingTypedPtr<qwen4exp::QwenSparseReplay>(decl_.replay_stage.replay);
            const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage.operation);
            r.cpu_cursor = prep.cache.ring_head(prep.layer, prep.sequence);
            r.cpu_count = prep.cache.get_cached_tokens(prep.layer, prep.sequence);
            r.prep_live_ptr = prep.liveRows ? resolveHostIntInput(*prep.liveRows, device()) : nullptr;
            r.prep_pos_ptr = nullptr;
            r.prep_first_pos = 0;
            if (const auto *pos_in = std::get_if<Qwen4ExpIntInput>(&prep.positionIds))
                r.prep_pos_ptr = resolveHostIntInput(*pos_in, device());
            else
                r.prep_first_pos = std::get<QwenSparseAttentionStage::PrepareReplay::ContiguousPositions>(prep.positionIds).first;
            r.prep_row_params = prep.rowParameters
                ? bindingTypedPtr<attention::AttentionDeviceParams>(*prep.rowParameters) : nullptr;

            if (decl_.query_proj && query_proj_row_work_ && !query_proj_row_work_->prepared())
                query_proj_row_work_->prepare(workspace_, nullptr);

            if (team_resolved_valid_ && r.cached_isa == r.isa)
            {
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }
            r.cached_isa = r.isa;
            r.mixed_tensor = dynamic_cast<const TensorBase *>(decl_.qkv.input);
            r.mixed_ptr = r.mixed_tensor->data();
            r.q_raw_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_q);
            r.k_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_k);
            r.v_tensor = dynamic_cast<TensorBase *>(decl_.qkv.output_v);
            r.q_raw_ptr = r.q_raw_tensor->mutable_data();
            r.k_ptr = r.k_tensor->mutable_data();
            r.v_ptr = r.v_tensor->mutable_data();
            r.q_split_ptr = dynamic_cast<TensorBase *>(decl_.split.output_q)->mutable_data();
            r.gate_split_ptr = dynamic_cast<TensorBase *>(decl_.split.output_gate)->mutable_data();
            r.key_out_tensor = dynamic_cast<TensorBase *>(decl_.key_proj.C);
            r.key_out_ptr = r.key_out_tensor->mutable_data();
            r.query_out_tensor = decl_.query_proj ? dynamic_cast<TensorBase *>(decl_.query_proj->C) : nullptr;
            r.query_out_ptr = r.query_out_tensor ? r.query_out_tensor->mutable_data() : nullptr;
            r.q_gamma_ptr = (decl_.q_norm && decl_.q_norm->gamma)
                ? dynamic_cast<const TensorBase *>(decl_.q_norm->gamma)->data() : nullptr;
            r.k_gamma_ptr = (decl_.k_norm && decl_.k_norm->gamma)
                ? dynamic_cast<const TensorBase *>(decl_.k_norm->gamma)->data() : nullptr;

            const auto k_prec = decl_.kv_append.kv_cache->k_precision();
            const auto v_prec = decl_.kv_append.kv_cache->v_precision();
            r.kv_is_q16 = (k_prec == ActivationPrecision::Q16_1 && v_prec == ActivationPrecision::Q16_1);
            r.kv_is_aq8 = (k_prec == ActivationPrecision::AQ8 && v_prec == ActivationPrecision::AQ8);
            if (r.kv_is_q16)
            {
                const size_t k_dim = decl_.kv_append.K->cols();
                const size_t v_dim = decl_.kv_append.V->cols();
                const auto bs = optimal_q16_block_size(decl_.kv_append.head_dim);
                if (!q16_k_scratch_ || q16_k_scratch_->shape()[0] != static_cast<size_t>(decl_.row_capacity))
                    q16_k_scratch_ = std::make_unique<Q16_1Tensor>(
                        std::vector<size_t>{static_cast<size_t>(decl_.row_capacity), k_dim}, bs);
                if (!q16_v_scratch_ || q16_v_scratch_->shape()[0] != static_cast<size_t>(decl_.row_capacity))
                    q16_v_scratch_ = std::make_unique<Q16_1Tensor>(
                        std::vector<size_t>{static_cast<size_t>(decl_.row_capacity), v_dim}, bs);
                r.q16_k_raw = q16_k_scratch_->raw_mutable_data();
                r.q16_v_raw = q16_v_scratch_->raw_mutable_data();
                r.kv_k_dim = static_cast<int>(k_dim);
                r.kv_v_dim = static_cast<int>(v_dim);
            }

            if (decl_.snapshot_stage)
            {
                const auto &sp = std::get<QwenSparseAttentionStage::SnapshotPrior>(decl_.snapshot_stage->operation);
                r.has_snapshot = true;
                r.snap_replay_ptr = bindingConstTypedPtr<qwen4exp::QwenSparseReplay>(decl_.snapshot_stage->replay);
                r.snap_accepted_partial = bindingConstFloatPtr(sp.acceptedPartial);
                r.snap_out_prior = bindingTypedPtr<qwen4exp::QwenSparseTransactionPrior>(sp.output.storage);
                r.snap_traffic = bindingTypedPtr<qwen4exp::QwenSparsePriorTraffic>(sp.traffic);
                r.snap_counters = sp.terminalCounters ? sp.terminalCounters->native() : qwen4exp::QwenSparseWorkCounterRow{};
            }
            if (decl_.retain_stage)
            {
                const auto &rc = std::get<QwenSparseAttentionStage::RetainCandidates>(decl_.retain_stage->operation);
                r.has_retain = true;
                r.ret_replay_ptr = bindingConstTypedPtr<qwen4exp::QwenSparseReplay>(decl_.retain_stage->replay);
                r.ret_raw_key = bindingConstFloatPtr(rc.rawKey);
                r.ret_dst_key = bindingFloatPtr(rc.retainedRawKey);
                r.ret_copied_bytes = bindingTypedPtr<std::uint64_t>(rc.copiedBytes);
                r.ret_counters = rc.terminalCounters ? rc.terminalCounters->native() : qwen4exp::QwenSparseWorkCounterRow{};
            }

            const auto &idx_op = std::get<QwenSparseAttentionStage::Indexer>(decl_.indexer_stage.operation);
            const bool no_ranking = (idx_op.queryDemand == qwen4exp::QwenSparseQueryDemand::ProvenNoRanking);
            const qwen4exp::QwenSparseTransactionPrior *tx_prior = idx_op.transactionPrior
                ? bindingConstTypedPtr<qwen4exp::QwenSparseTransactionPrior>(idx_op.transactionPrior->storage) : nullptr;
            r.indexer_args = qwen4exp::QwenSparseIndexer{
                .replay = bindingConstTypedPtr<qwen4exp::QwenSparseReplay>(decl_.indexer_stage.replay),
                .query = no_ranking ? nullptr : bindingConstFloatPtr(idx_op.query),
                .raw_keys = bindingConstFloatPtr(idx_op.rawKey),
                .partial_keys = tx_prior ? tx_prior->partial : bindingConstFloatPtr(idx_op.priorPartial),
                .pooled_keys = bindingFloatPtr(idx_op.pooledKeys),
                .query_norm = no_ranking ? nullptr : idx_op.queryNorm.tensor->data(),
                .key_norm = idx_op.keyNorm.tensor->data(),
                .cosine = idx_op.cosine ? idx_op.cosine->tensor->data() : nullptr,
                .sine = idx_op.sine ? idx_op.sine->tensor->data() : nullptr,
                .prepared_query = no_ranking ? nullptr : bindingFloatPtr(idx_op.preparedQuery),
                .scores = no_ranking ? nullptr : bindingFloatPtr(idx_op.scores),
                .selected = bindingTypedPtr<std::int32_t>(idx_op.selected),
                .selected_count = bindingTypedPtr<std::int32_t>(idx_op.selectedCount),
                .row_capacity = decl_.indexer_stage.rowCapacity,
                .token_capacity = decl_.indexer_stage.tokenCapacity,
                .block_capacity = idx_op.blockCapacity,
                .position_capacity = idx_op.positionCapacity,
                .rotary_dim = idx_op.rotaryDim,
                .norm_epsilon = idx_op.epsilon,
                .representation = idx_op.representation,
                .rotary_source = idx_op.rotarySource,
                .rope_theta = idx_op.ropeTheta,
                .inverse_frequencies = indexer_freqs_,
                .transaction_prior = tx_prior,
                .pool_selection = idx_op.poolSelection,
                .query_demand = idx_op.queryDemand,
                .prepooled_raw_keys = idx_op.prepooledRawKeys,
                .terminal_row_only = idx_op.terminalRowOnly,
                .pooled_keys_q8 = idx_op.pooledKeysQ8
                    ? bindingTypedPtr<qwen4exp::QwenSparsePoolQ8Record>(*idx_op.pooledKeysQ8) : nullptr,
                .query_q8_meta = (!no_ranking && idx_op.queryQ8Meta)
                    ? bindingTypedPtr<qwen4exp::QwenSparseQueryQ8Meta>(*idx_op.queryQ8Meta) : nullptr,
            };

            const auto &sel = std::get<QwenSparseAttentionStage::SelectedAttention>(decl_.attn_stage.operation);
            r.attn_replay_ptr = bindingConstTypedPtr<qwen4exp::QwenSparseReplay>(decl_.attn_stage.replay);
            r.sel_query_ptr = bindingConstFloatPtr(sel.query);
            r.sel_selected_ptr = bindingConstTypedPtr<std::int32_t>(sel.selected);
            r.sel_selected_count_ptr = bindingConstTypedPtr<std::int32_t>(sel.selectedCount);
            r.sel_gate_ptr = sel.gate ? bindingConstFloatPtr(*sel.gate) : nullptr;
            r.attn_out_ptr = bindingFloatPtr(sel.output);

            if (decl_.commit_stage)
            {
                const auto &co = std::get<QwenSparseAttentionStage::CommitPartial>(decl_.commit_stage->operation);
                r.has_commit = true;
                r.commit_prior_ptr = bindingConstFloatPtr(co.priorPartial);
                r.commit_raw_ptr = bindingConstFloatPtr(co.rawKey);
                r.commit_accepted_ptr = resolveHostIntInput(co.acceptedRows, device());
                r.commit_out_ptr = bindingFloatPtr(co.outputPartial);
            }

            r.gate_in_ptr = dynamic_cast<const TensorBase *>(decl_.gate.gate)->data();
            r.gate_out_ptr = dynamic_cast<TensorBase *>(decl_.gate.output)->mutable_data();
            r.gate_cols = decl_.gate.feature_dim;
            r.wo_c_tensor = dynamic_cast<TensorBase *>(decl_.wo.C);
            r.wo_dst = r.wo_c_tensor->mutable_data();
            r.wo_in_tensor = dynamic_cast<const TensorBase *>(decl_.wo.A);
            r.hc_ptrs = hc_.resolvePointers();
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
            const int live = r.live_rows;
            const auto &sel = std::get<QwenSparseAttentionStage::SelectedAttention>(decl_.attn_stage.operation);
            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);

            primitives::RoPEAngleRows angles{};
            if (!rope_angle_storage_.empty())
            {
                angles = primitives::carve_rope_angle_rows(
                    std::span<std::byte>(rope_angle_storage_.data(), rope_angle_storage_.size()),
                    static_cast<size_t>(decl_.row_capacity), static_cast<size_t>(rope_eff_rotary_ / 2));
            }

            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                // Phase 0: PrepareReplay + RoPE angles, then optional SnapshotPrior (BEFORE KV append!),
                // then evaluate query_proj_row_work_ (which binds to transactionPrior.storage when
                // snapshotPrior is present, or QFN_QSA_REPLAY directly otherwise).
                if (omp_get_thread_num() == 0)
                {
                    int cur = r.cpu_cursor;
                    int cnt = r.cpu_count;
                    qwen4exp::QwenSparsePreAppendSequenceView seq{};
                    seq.capacity = decl_.replay_stage.tokenCapacity;
                    seq.cursor = &cur;
                    seq.cached_tokens = &cnt;
                    seq.encoding = qwen4exp::QwenSparseRingCursor::OldestRow;
                    qsa_kernels_->prepareReplay(
                        {seq, r.prep_live_ptr, r.prep_pos_ptr, r.replay_ptr,
                         r.prep_row_params, decl_.replay_stage.rowCapacity, r.prep_first_pos},
                        nullptr);

                    if (rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0 && live > 0)
                    {
                        for (int row = 0; row < live; ++row)
                        {
                            const int pos = decl_.rope.position_ids
                                ? decl_.rope.position_ids[row]
                                : (decl_.rope.pos_offset + row);
                            primitives::RoPEAngleRows row_view{};
                            row_view.cos = std::span<float>(angles.cos_row(row), static_cast<size_t>(angles.values_per_row));
                            row_view.sin = std::span<float>(angles.sin_row(row), static_cast<size_t>(angles.values_per_row));
                            row_view.rows = 1;
                            row_view.values_per_row = angles.values_per_row;
                            primitives::prepare_rope_single_position_angles(
                                rope_eff_rotary_, pos, decl_.rope.theta_base, row_view);
                        }
                    }
                }
                if (r.has_snapshot)
                {
                    cpu::retainedTeamBarrier();
                    qsa_kernels_->snapshotPrior(
                        {r.snap_replay_ptr, r.snap_accepted_partial, r.snap_out_prior, r.snap_traffic,
                         decl_.snapshot_stage->rowCapacity, decl_.snapshot_stage->tokenCapacity, r.snap_counters},
                        nullptr);
                }
                if (omp_get_thread_num() == 0)
                {
                    team_run_query_proj_ = false;
                    if (query_proj_)
                    {
                        if (query_proj_row_work_)
                        {
                            query_proj_row_work_->requirePrepared(workspace_, nullptr);
                            query_proj_row_work_->requirePublishedInputs();
                            const cpu::native_quantised::CPUProjectionRowGrid grid(
                                decl_.row_capacity, &query_proj_row_work_->work());
                            for (int row = 0; row < live; ++row)
                            {
                                if (grid.active(row))
                                {
                                    team_run_query_proj_ = true;
                                    break;
                                }
                            }
                        }
                        else
                        {
                            team_run_query_proj_ = true;
                        }
                    }
                }

                // Phase 1: HC prefix (+ fused mixed_q8_ quantization when shared SingleQ8).
                CPUProjectionNumericalPolicy shared_policy = CPUProjectionNumericalPolicy::BackendNative;
                bool shared_set = false;
                auto probePolicy = [&](const CPUVerifierProjHandle &h) {
                    if (!shared_set && h.isSingleQ8Native())
                    {
                        shared_policy = h.native_engine->packedWeights().numerical_policy;
                        shared_set = true;
                    }
                };
                probePolicy(qkv_projs_[0]);
                probePolicy(qkv_projs_[1]);
                probePolicy(qkv_projs_[2]);
                probePolicy(key_proj_);

                CPUGroupedHCPrefix::PostReadQuant post_quant{};
                const bool want_fused_mixed_q8 = shared_set && r.mixed_ptr == r.hc_ptrs.read_output;
                if (want_fused_mixed_q8)
                {
                    post_quant.single_q8_dst = mixed_q8_.data();
                    post_quant.single_q8_policy = shared_policy;
                }
                if (!hc_.executeInTeam(r.hc_ptrs, live, rounded_a_rows_.data(), workspace_, r.isa,
                                       want_fused_mixed_q8 ? &post_quant : nullptr))
                {
                    ok.store(false, std::memory_order_relaxed);
                }

                // Phase 2: Fused multi-row Q, K, V, qsa_key, [qsa_query] sharing ONE mixed_q8_.
                if (ok.load(std::memory_order_relaxed) && live > 0)
                {
                    const bool run_query_proj = team_run_query_proj_;
                    std::array<MultiRowNativeDesc, 5> native_descs{};
                    std::array<bool, 5> in_bundle{false, false, false, false, false};
                    int native_count = 0;
                    auto tryAdd = [&](int slot, const CPUVerifierProjHandle &h, float *dst) {
                        if (!h.isSingleQ8Native())
                            return;
                        const auto pol = h.native_engine->packedWeights().numerical_policy;
                        if (!shared_set) { shared_policy = pol; shared_set = true; }
                        else if (pol != shared_policy) return;
                        in_bundle[slot] = true;
                        native_descs[native_count++] = MultiRowNativeDesc{
                            .packed = &h.native_engine->packedWeights(),
                            .output = dst, .n = h.n, .policy_n = h.policy_n};
                    };
                    tryAdd(0, qkv_projs_[0], r.q_raw_ptr);
                    tryAdd(1, qkv_projs_[1], r.k_ptr);
                    tryAdd(2, qkv_projs_[2], r.v_ptr);
                    tryAdd(3, key_proj_, r.key_out_ptr);
                    if (run_query_proj && query_proj_)
                        tryAdd(4, *query_proj_, r.query_out_ptr);

                    if (native_count > 0)
                    {
                        if (!post_quant.fused_completed)
                            quantizeRowsToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), live, decl_.qkv.k, shared_policy);
                        runMultiRowNativeBundleInTeam(mixed_q8_.data(), live, native_descs.data(), native_count, r.isa);
                    }

                    bool paired_kq = false;
                    if (!in_bundle[3] && !key_proj_.isSingleQ8Native() &&
                        run_query_proj && query_proj_ && !in_bundle[4] && !query_proj_->isSingleQ8Native())
                    {
                        paired_kq = runPairedMultiRowFloatGemvInTeam(
                            r.mixed_ptr, live, key_proj_, r.key_out_ptr,
                            *query_proj_, r.query_out_ptr, rounded_a_rows_.data(), r.isa);
                    }
                    auto runFallback = [&](int slot, const CPUVerifierProjHandle &h, TensorBase *dt, float *dp) {
                        if (in_bundle[slot])
                            return;
                        if (h.isSingleQ8Native())
                        {
                            quantizeRowsToQ8InTeam(r.mixed_ptr, mixed_q8_.data(), live, h.k,
                                                   h.native_engine->packedWeights().numerical_policy);
                            MultiRowNativeDesc d{.packed = &h.native_engine->packedWeights(),
                                                 .output = dp, .n = h.n, .policy_n = h.policy_n};
                            runMultiRowNativeBundleInTeam(mixed_q8_.data(), live, &d, 1, r.isa);
                        }
                        else if (!runMultiRowFloatGemvInTeam(
                                     r.mixed_tensor, r.mixed_ptr, live, h, dt, dp,
                                     rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    };
                    runFallback(0, qkv_projs_[0], r.q_raw_tensor, r.q_raw_ptr);
                    runFallback(1, qkv_projs_[1], r.k_tensor, r.k_ptr);
                    runFallback(2, qkv_projs_[2], r.v_tensor, r.v_ptr);
                    if (!paired_kq)
                    {
                        runFallback(3, key_proj_, r.key_out_tensor, r.key_out_ptr);
                        if (run_query_proj && query_proj_)
                            runFallback(4, *query_proj_, r.query_out_tensor, r.query_out_ptr);
                    }
                }

                // Phase 3: Fused QGateSplit + Q_RMSNorm + K_RMSNorm + RoPE across (row, head).
                if (ok.load(std::memory_order_relaxed) && live > 0)
                {
                    const int nh = decl_.split.n_heads;
                    const int hd = decl_.split.head_dim;
                    const int nkh_norm = (decl_.k_norm && r.k_gamma_ptr) ? decl_.k_norm->n_heads : 0;
                    const int nkh_rope = (!decl_.rope.skip_k) ? decl_.rope.n_kv_heads : 0;
                    const int nkh_total = std::max(nkh_norm, nkh_rope);
                    const int heads_per_row = nh + nkh_total;
                    const float q_eps = decl_.q_norm ? decl_.q_norm->eps : 1e-6f;
                    const float k_eps = decl_.k_norm ? decl_.k_norm->eps : 1e-6f;
                    const bool do_rope = rope_eff_rotary_ > 0 && (rope_eff_rotary_ % 2) == 0 &&
                                         decl_.rope.n_heads == nh && decl_.rope.head_dim == hd;
                    const int half_rotary = rope_eff_rotary_ / 2;
                    const int total_rh = live * heads_per_row;
#pragma omp for schedule(static) nowait
                    for (int rh = 0; rh < total_rh; ++rh)
                    {
                        const int row = rh / heads_per_row;
                        const int h = rh % heads_per_row;
                        const float *cos_ptr = do_rope ? angles.cos_row(static_cast<size_t>(row)) : nullptr;
                        const float *sin_ptr = do_rope ? angles.sin_row(static_cast<size_t>(row)) : nullptr;
                        if (h < nh)
                        {
                            const size_t q_raw_off = (static_cast<size_t>(row) * static_cast<size_t>(nh) +
                                                      static_cast<size_t>(h)) * static_cast<size_t>(2 * hd);
                            const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(nh) +
                                                  static_cast<size_t>(h)) * static_cast<size_t>(hd);
                            const float *src = r.q_raw_ptr + q_raw_off;
                            float *q_dst = r.q_split_ptr + q_off;
                            std::memcpy(r.gate_split_ptr + q_off, src + hd, static_cast<size_t>(hd) * sizeof(float));
                            if (r.q_gamma_ptr)
                                primitives::rmsnorm_fused_vectorized_row(src, r.q_gamma_ptr, q_dst, static_cast<size_t>(hd), q_eps);
                            else
                                std::memcpy(q_dst, src, static_cast<size_t>(hd) * sizeof(float));
                            if (do_rope)
                                primitives::rotate_rope_head_in_place(q_dst, cos_ptr, sin_ptr, half_rotary);
                        }
                        else
                        {
                            const int kh = h - nh;
                            const int k_hd = decl_.k_norm ? decl_.k_norm->head_dim : hd;
                            const int k_stride_heads = std::max(1, nkh_total);
                            float *k_dst = r.k_ptr +
                                (static_cast<size_t>(row) * static_cast<size_t>(k_stride_heads) +
                                 static_cast<size_t>(kh)) * static_cast<size_t>(k_hd);
                            if (kh < nkh_norm)
                                primitives::rmsnorm_fused_vectorized_row(k_dst, r.k_gamma_ptr, k_dst, static_cast<size_t>(k_hd), k_eps);
                            if (do_rope && kh < nkh_rope)
                                primitives::rotate_rope_head_in_place(k_dst, cos_ptr, sin_ptr, half_rotary);
                        }
                    }
                    cpu::retainedTeamBarrier();
                }

                // Phase 4: KV Cache Append across all `live` rows.
                if (ok.load(std::memory_order_relaxed) && live > 0)
                {
                    if (r.kv_is_q16)
                    {
#pragma omp for schedule(static) nowait
                        for (int row = 0; row < live; ++row)
                        {
                            if (!quantizeFP32RowToQ16(*q16_k_scratch_, r.q16_k_raw,
                                    r.k_ptr + static_cast<size_t>(row) * static_cast<size_t>(r.kv_k_dim), row, r.kv_k_dim) ||
                                !quantizeFP32RowToQ16(*q16_v_scratch_, r.q16_v_raw,
                                    r.v_ptr + static_cast<size_t>(row) * static_cast<size_t>(r.kv_v_dim), row, r.kv_v_dim))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                        cpu::retainedTeamBarrier();
                        if (omp_get_thread_num() == 0)
                        {
                            if (ok.load(std::memory_order_relaxed) &&
                                !decl_.kv_append.kv_cache->append(
                                    decl_.kv_append.layer_idx, decl_.kv_append.seq_idx,
                                    q16_k_scratch_.get(), q16_v_scratch_.get(), live))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                        cpu::retainedTeamBarrier();
                    }
                    else if (r.kv_is_aq8)
                    {
                        if (!decl_.kv_append.kv_cache->append(
                                decl_.kv_append.layer_idx, decl_.kv_append.seq_idx,
                                decl_.kv_append.K, decl_.kv_append.V, live))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    else
                    {
                        OMP_SINGLE_SERIALIZED([&]() {
                            if (!fallback_kv_append_stage_.execute(ctx))
                                ok.store(false, std::memory_order_relaxed);
                        });
                    }
                }

                // Phase 5: RetainCandidates + Indexer + SelectedAttention + optional CommitPartial.
                if (ok.load(std::memory_order_relaxed))
                {
                    auto acquire_kv_view = [&]() {
                        team_kv_view_ = sel.native.cache.acquireSparseAttentionNativeView(
                            sel.native.layer, sel.native.sequence, nullptr, sel.native.keyPolicy, nullptr);
                        team_kv_view_.key_rotary_source = sel.keyRotarySource;
                        team_kv_view_.key_rotary_dim = sel.keyRotaryDim;
                        team_kv_view_.key_negative_log_theta = key_neg_log_theta_;
                        if (sel.keyCosine)
                        {
                            team_kv_view_.key_cosine = sel.keyCosine->tensor->data();
                            team_kv_view_.key_sine = sel.keySine->tensor->data();
                            team_kv_view_.key_position_capacity = sel.keyPositionCapacity;
                        }
                    };
                    if (r.has_retain)
                    {
                        OMP_SINGLE([&]() {
                            qsa_kernels_->retainCandidates(
                                {r.ret_raw_key, r.ret_dst_key, &r.ret_replay_ptr->live_rows,
                                 r.ret_copied_bytes, decl_.retain_stage->rowCapacity, r.ret_counters},
                                nullptr);
                            acquire_kv_view();
                        });
                    }
                    qsa_kernels_->indexer(r.indexer_args, nullptr);

                    if (!r.has_retain)
                    {
                        OMP_SINGLE(acquire_kv_view);
                    }

                    const qwen4exp::QwenSparseAttention attn_args{
                        .replay = r.attn_replay_ptr,
                        .query = r.sel_query_ptr,
                        .kv = team_kv_view_,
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

                    if (r.has_commit)
                    {
                        qsa_kernels_->commitPartial(
                            {r.replay_ptr, r.commit_prior_ptr, r.commit_raw_ptr,
                             AcceptedRequestPrefixes::counted(
                                 DeviceRequestRowRanges::deviceCounted(
                                     1, decl_.commit_stage->rowCapacity, &r.replay_ptr->live_rows),
                                 r.commit_accepted_ptr),
                             r.commit_out_ptr},
                            nullptr);
                    }
                }

                // Phase 6: Fused AttentionOutputGate + wo_q8_ -> multi-row wo_proj.
                if (ok.load(std::memory_order_relaxed) && live > 0)
                {
                    const bool fuse_gate_q8 =
                        wo_proj_.isSingleQ8Native() && (r.gate_cols % 64) == 0 && wo_proj_.k == r.gate_cols;
                    const auto wo_policy = fuse_gate_q8
                        ? wo_proj_.native_engine->packedWeights().numerical_policy
                        : CPUProjectionNumericalPolicy::BackendNative;
                    const int n_blocks = (r.gate_cols + 63) / 64;
                    const int bpr_wo = wo_proj_.k / 32;
                    const int total_blks = live * n_blocks;
#pragma omp for schedule(static) nowait
                    for (int t = 0; t < total_blks; ++t)
                    {
                        const int row = t / n_blocks;
                        const int blk = t % n_blocks;
                        const int off = blk * 64;
                        const size_t cnt = static_cast<size_t>(std::min(64, r.gate_cols - off));
                        const size_t roff = static_cast<size_t>(row) * static_cast<size_t>(r.gate_cols) + static_cast<size_t>(off);
                        applyAttentionOutputGateRange(
                            r.gate_in_ptr + roff, r.attn_out_ptr + roff, r.gate_out_ptr + roff, cnt);
                        if (fuse_gate_q8)
                        {
                            const size_t qoff = static_cast<size_t>(row) * static_cast<size_t>(bpr_wo) + static_cast<size_t>(blk * 2);
                            cpu::native_quantised::quantizeTwoActivationBlocks(
                                r.gate_out_ptr + roff, wo_q8_[qoff], wo_q8_[qoff + 1u], wo_policy);
                        }
                    }
                    cpu::retainedTeamBarrier();

                    if (wo_proj_.isSingleQ8Native())
                    {
                        if (!fuse_gate_q8)
                            quantizeRowsToQ8InTeam(r.gate_out_ptr, wo_q8_.data(), live, wo_proj_.k,
                                                   wo_proj_.native_engine->packedWeights().numerical_policy);
                        MultiRowNativeDesc d{.packed = &wo_proj_.native_engine->packedWeights(),
                                             .output = r.wo_dst, .n = wo_proj_.n, .policy_n = wo_proj_.policy_n};
                        runMultiRowNativeBundleInTeam(wo_q8_.data(), live, &d, 1, r.isa);
                    }
                    else if (!runMultiRowFloatGemvInTeam(
                                 r.wo_in_tensor, r.gate_out_ptr, live, wo_proj_,
                                 r.wo_c_tensor, r.wo_dst,
                                 rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
            };
            OMP_LAYER_PARALLEL(run_team(););
            return ok.load(std::memory_order_relaxed);
        }

    private:
        struct TeamResolved
        {
            int live_rows = 0;
            ISALevel isa = ISALevel::Scalar;
            ISALevel cached_isa = ISALevel::Scalar;
            int cpu_cursor = 0;
            int cpu_count = 0;
            const std::int32_t *prep_live_ptr = nullptr;
            const std::int32_t *prep_pos_ptr = nullptr;
            int prep_first_pos = 0;
            attention::AttentionDeviceParams *prep_row_params = nullptr;
            qwen4exp::QwenSparseReplay *replay_ptr = nullptr;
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
            const float *q_gamma_ptr = nullptr;
            const float *k_gamma_ptr = nullptr;
            bool kv_is_q16 = false;
            bool kv_is_aq8 = false;
            void *q16_k_raw = nullptr;
            void *q16_v_raw = nullptr;
            int kv_k_dim = 0;
            int kv_v_dim = 0;
            bool has_snapshot = false;
            const qwen4exp::QwenSparseReplay *snap_replay_ptr = nullptr;
            const float *snap_accepted_partial = nullptr;
            qwen4exp::QwenSparseTransactionPrior *snap_out_prior = nullptr;
            qwen4exp::QwenSparsePriorTraffic *snap_traffic = nullptr;
            qwen4exp::QwenSparseWorkCounterRow snap_counters{};
            bool has_retain = false;
            const qwen4exp::QwenSparseReplay *ret_replay_ptr = nullptr;
            const float *ret_raw_key = nullptr;
            float *ret_dst_key = nullptr;
            std::uint64_t *ret_copied_bytes = nullptr;
            qwen4exp::QwenSparseWorkCounterRow ret_counters{};
            qwen4exp::QwenSparseIndexer indexer_args{};
            const qwen4exp::QwenSparseReplay *attn_replay_ptr = nullptr;
            const float *sel_query_ptr = nullptr;
            const std::int32_t *sel_selected_ptr = nullptr;
            const std::int32_t *sel_selected_count_ptr = nullptr;
            const float *sel_gate_ptr = nullptr;
            float *attn_out_ptr = nullptr;
            bool has_commit = false;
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
            CPUGroupedHCPrefix::ResolvedPointers hc_ptrs{};
        };

        CPUGroupedHCPrefix hc_;
        CPUVerifierQSADecl decl_;
        ContractedVerifierMeta meta_;
        std::unique_ptr<qwen4exp::IQwenSparseAttentionKernels> qsa_kernels_;
        KVCacheAppendStage fallback_kv_append_stage_;
        std::optional<QwenSparseAttentionStage> retain_owner_;
        std::unique_ptr<ProjectionRowWorkBinding> query_proj_row_work_;
        std::array<CPUVerifierProjHandle, 3> qkv_projs_{};
        CPUVerifierProjHandle key_proj_;
        std::optional<CPUVerifierProjHandle> query_proj_;
        CPUVerifierProjHandle wo_proj_;
        qwen4exp::QwenSparsePowerFrequencies indexer_freqs_{};
        float key_neg_log_theta_ = 0.0f;
        int rope_eff_rotary_ = 0;
        AlignedVector<std::byte> rope_angle_storage_;
        AlignedVector<Q8_1Block> mixed_q8_;
        AlignedVector<Q8_1Block> wo_q8_;
        AlignedVector<float> rounded_a_rows_;
        std::unique_ptr<Q16_1Tensor> q16_k_scratch_;
        std::unique_ptr<Q16_1Tensor> q16_v_scratch_;
        std::vector<int> position_ids_cache_;
        TeamResolved team_resolved_{};
        bool team_resolved_valid_ = false;
        std::atomic<bool> team_ok_{true};
        bool team_run_query_proj_ = false;
        qwen4exp::QwenSparseKV team_kv_view_{};
        float float_status_ = 1.0f;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

    // =========================================================================
    // Megakernel 3: RetainedCPUGroupedVerifierFFNStage
    // =========================================================================

    struct CPUVerifierFFNDecl
    {
        int row_capacity = 0;
        MoERoutingStage::Params router;
        SharedExpertFFNStage::Params shared;
        std::optional<MoEExpertComputeStage::Params> routed;
        std::optional<SharedExpertGateStage::Params> shared_gate;
    };

    class RetainedCPUGroupedVerifierFFNStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        RetainedCPUGroupedVerifierFFNStage(const CPUGroupedHCRegion &hc_region,
                                           CPUVerifierFFNDecl decl,
                                           ContractedVerifierMeta meta,
                                           ITPContext *tp_ctx)
            : IComputeStage(decl.router.device_id),
              tp_ctx_(tp_ctx),
              hc_(decl.router.device_id, hc_region, tp_ctx),
              decl_(std::move(decl)),
              meta_(std::move(meta))
        {
            require(device().is_cpu(), "RetainedCPUGroupedVerifierFFNStage requires CPU participant");
            const size_t M = static_cast<size_t>(decl_.row_capacity);
            const int nexp = decl_.router.num_experts;
            if (tp_ctx_ && tp_ctx_->hasFastInTeamShmemAllgather() &&
                nexp > 0 && (nexp % tp_ctx_->degree()) == 0)
            {
                tp_degree_ = tp_ctx_->degree();
                tp_rank_ = tp_ctx_->myIndex();
                tp_sharded_router_ = true;
                local_router_logits_.resize(M * static_cast<size_t>(nexp / tp_degree_));
                gathered_router_logits_.resize(M * static_cast<size_t>(nexp));
            }
            router_logits_.resize(M * static_cast<size_t>(nexp));

            const auto &s = decl_.shared;
            shared_gate_.bindFromRef(s.gate_w, s.prepared_store, *s.prepared_ref_gate, s.intermediate, s.d_model);
            shared_up_.bindFromRef(s.up_w, s.prepared_store, *s.prepared_ref_up, s.intermediate, s.d_model);
            shared_down_.bindFromRef(s.down_w, s.prepared_store, *s.prepared_ref_down, s.d_model, s.intermediate);

            const size_t bpr_dm = static_cast<size_t>((s.d_model + 31) / 32);
            router_q8_local_.resize(M * bpr_dm);
            shared_in_q8_.resize(M * bpr_dm);
            shared_swiglu_q8_.resize(M * static_cast<size_t>((s.intermediate + 31) / 32));
            shared_gate_buf_.resize(M * static_cast<size_t>(s.intermediate));
            shared_up_buf_.resize(M * static_cast<size_t>(s.intermediate));
            shared_swiglu_fp32_.resize(M * static_cast<size_t>(s.intermediate));
            const size_t max_k = static_cast<size_t>(std::max({hc_.maxFloatK(), s.d_model, s.intermediate}));
            rounded_a_rows_.resize(M * max_k);

            if (decl_.routed)
            {
                const auto &rt = *decl_.routed;
                const size_t max_routes = M * static_cast<size_t>(rt.top_k);
                const size_t max_active_experts = std::min<size_t>(static_cast<size_t>(rt.num_experts), max_routes) + 1u;
                const size_t max_total_routes = max_routes + M; // +M when shared expert fuses in!
                const size_t inter = static_cast<size_t>(rt.expert_intermediate);
                const size_t bpr_inter = (inter + 31u) / 32u;

                moe_scratch_.reserve(max_active_experts, max_total_routes, inter);
                routed_act_q8_.resize(max_total_routes * bpr_inter);
                routed_down_bank_.resize(max_routes * static_cast<size_t>(rt.d_model));
                active_gate_up_descs_.resize(2u * max_active_experts);
                active_down_descs_.resize(max_active_experts);
                router_row_indices_.resize(max_total_routes);
                down_dest_row_indices_.resize(max_total_routes);
                expert_counts_.assign(static_cast<size_t>(rt.num_experts), 0);
                expert_offsets_.assign(static_cast<size_t>(rt.num_experts), 0);
                expert_cursors_.assign(static_cast<size_t>(rt.num_experts), 0);

                ssd_routed_ = (rt.cpu_expert_storage_cache != nullptr &&
                               rt.layer_idx >= 0 &&
                               rt.cpu_expert_storage_cache->managesLayer(rt.layer_idx));
                if (ssd_routed_)
                {
                    ssd_sub_router_row_indices_.resize(max_routes);
                    ssd_routing_ints_.resize(max_routes);
                    ssd_unique_experts_.reserve(max_active_experts);
                }
                else
                {
                    routed_gate_native_.resize(static_cast<size_t>(rt.num_experts), nullptr);
                    routed_up_native_.resize(static_cast<size_t>(rt.num_experts), nullptr);
                    routed_down_native_.resize(static_cast<size_t>(rt.num_experts), nullptr);
                    for (size_t e = 0; e < static_cast<size_t>(rt.num_experts); ++e)
                    {
                        routed_gate_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(rt.prepared_gate_gemm[e]);
                        routed_up_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(rt.prepared_up_gemm[e]);
                        routed_down_native_[e] = dynamic_cast<CPUNativeQuantisedGemmKernel *>(rt.prepared_down_gemm[e]);
                    }
                }
            }
        }

        ComputeStageType type() const override { return ComputeStageType::MOE_SHARED_EXPERT_FFN; }
        std::string name() const override
        {
            return decl_.routed ? "retained_cpu_grouped_verifier_full_ffn_megakernel"
                                : "retained_cpu_grouped_verifier_precollective_ffn_megakernel";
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
                        std::max(1, decl_.row_capacity), decl_.router.d_model, device()));
                ws->requireCPURouterQ8Storage(requested);
                if (const auto storage = ws->cpuRouterQ8Storage())
                    if (auto *cpu_k = resolveCPUMoEKernel())
                        cpu_k->bindRouterQ8HiddenStorage(storage);
            }
            workspace_ = ws;
            team_resolved_valid_ = false;
        }
        void unbindWorkspace() override { workspace_ = nullptr; team_resolved_valid_ = false; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        void resetSessionState() override { IComputeStage::resetSessionState(); team_resolved_valid_ = false; }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            if (decl_.shared_gate && decl_.shared_gate->combined_output)
                info.addOutput("combined_output", decl_.shared_gate->combined_output, decl_.row_capacity, decl_.router.d_model);
            else
                info.addOutput("shared_output", decl_.shared.output, decl_.row_capacity, decl_.shared.d_model);
            return info;
        }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return ssd_routed_ ? CPURetainedTeamMode::None : CPURetainedTeamMode::CollectiveTeam;
        }

        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            auto &r = team_resolved_;
            r.live_rows = hc_.resolveLiveRows();
            r.isa = activeISALevel();
            if (team_resolved_valid_ && r.cached_isa == r.isa)
            {
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }
            r.cached_isa = r.isa;
            team_cpu_moe_kernel_ = resolveCPUMoEKernel();
            if (team_cpu_moe_kernel_ && workspace_)
                if (const auto storage = workspace_->cpuRouterQ8Storage())
                    team_cpu_moe_kernel_->bindRouterQ8HiddenStorage(storage);

            r.d_model = decl_.router.d_model;
            r.num_experts = decl_.router.num_experts;
            r.top_k = decl_.router.top_k;
            r.sh_inter = decl_.shared.intermediate;
            r.mixed_ptr = decl_.router.input->data();
            r.out_idx_ptr = decl_.router.output_indices->mutable_data();
            r.out_wt_ptr = decl_.router.output_weights->mutable_data();
            r.shared_out_ptr = decl_.shared.output->mutable_data();
            r.gate_type = decl_.router.gate_weights->native_type();
            r.router_gate_data = decl_.router.gate_weights->raw_data();
            r.shared_all_native =
                shared_gate_.isSingleQ8Native() && shared_up_.isSingleQ8Native() && shared_down_.isSingleQ8Native();
            r.shared_in_policy = r.shared_all_native
                ? shared_gate_.native_engine->packedWeights().numerical_policy
                : CPUProjectionNumericalPolicy::BackendNative;
            // Fuse only when the shared expert consumes the GPU-aligned router Q8 row:
            // this is the exact serial M=1 fusion contract (RetainedCPUFFNStage). Other
            // shared-input policies keep the separate shared expert to stay byte-identical.
            r.fuse_shared_into_routed =
                !ssd_routed_ &&
                decl_.routed.has_value() && r.shared_all_native &&
                r.sh_inter == decl_.routed->expert_intermediate &&
                r.shared_in_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert &&
                decl_.routed->swiglu_activation.operandLimit() == 0.0f &&
                shared_gate_.native_engine->packedWeights().numerical_policy ==
                    shared_up_.native_engine->packedWeights().numerical_policy;
            r.routed_out = decl_.routed ? decl_.routed->output->mutable_data() : nullptr;
            r.combined_out = decl_.shared_gate ? decl_.shared_gate->combined_output->mutable_data() : nullptr;
            r.shared_gate_inp_ptr = (decl_.shared_gate && decl_.shared_gate->gate_inp)
                ? decl_.shared_gate->gate_inp->data() : nullptr;
            r.hc_ptrs = hc_.resolvePointers();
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
            const int live = r.live_rows;
            if (live <= 0)
                return true;

            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);

            const auto &rt = decl_.router;
            const auto &sh = decl_.shared;

            Q8_1Block *router_q8_dst = router_q8_local_.data();
            if (!decl_.routed.has_value() && team_cpu_moe_kernel_)
                if (Q8_1Block *pub = team_cpu_moe_kernel_->routerQ8HiddenDestination(live, r.d_model))
                    router_q8_dst = pub;

            CpuRoutedExpertStorageCache::SplitExpertAcquisition ssd_wave0_split{};
            size_t ssd_wave0_end = 0;
            bool ssd_has_wave0_hits = false;
            bool ssd_has_more_work = false;

            auto run_route_fold_in_team = [&]() {
                // Weighted route accumulation (ascending k = 0..top_k-1) + SharedExpertGate in 64-float strips!
                constexpr int kStrip = 64;
                const int n_strips = (r.d_model + kStrip - 1) / kStrip;
                const int total_strips = live * n_strips;
#pragma omp for schedule(static) nowait
                for (int t = 0; t < total_strips; ++t)
                {
                    const int row = t / n_strips;
                    const int s = t % n_strips;
                    const int off = s * kStrip;
                    const int len = std::min(kStrip, r.d_model - off);
                    float *rout = r.routed_out + static_cast<size_t>(row) * static_cast<size_t>(r.d_model) + off;
                    const size_t base_slot = static_cast<size_t>(row * r.top_k);
                    const bool has_shared = (r.shared_gate_inp_ptr && r.combined_out);
                    float *sh_out = has_shared
                        ? (r.shared_out_ptr + static_cast<size_t>(row) * static_cast<size_t>(r.d_model) + off)
                        : nullptr;
                    float *comb_out = has_shared
                        ? (r.combined_out + static_cast<size_t>(row) * static_cast<size_t>(r.d_model) + off)
                        : nullptr;
                    const float sg = has_shared ? shared_gate_scalars_[static_cast<size_t>(row)] : 0.0f;
                    if (r.top_k <= 16)
                    {
                        const float *route_ptrs[16];
                        for (int k = 0; k < r.top_k; ++k)
                        {
                            route_ptrs[k] = routed_down_bank_.data() +
                                            (base_slot + static_cast<size_t>(k)) * static_cast<size_t>(r.d_model) + off;
                        }
                        cpu::qwen4exp_moe::fusedWeightedRouteFoldAndSharedGateSlice(
                            route_ptrs, r.out_wt_ptr + base_slot, r.top_k,
                            rout, sh_out, comb_out, sg, len, r.isa);
                    }
                    else
                    {
                        std::fill_n(rout, len, 0.0f);
                        for (int k = 0; k < r.top_k; ++k)
                        {
                            const size_t slot = base_slot + static_cast<size_t>(k);
                            const float w = r.out_wt_ptr[slot];
                            const float *src = routed_down_bank_.data() + slot * static_cast<size_t>(r.d_model) + off;
                            primitives::vec_axpy(rout, src, w, len);
                        }
                        if (has_shared)
                            applySharedGateAddSlice(sh_out, rout, comb_out, sg, len, r.isa);
                    }
                }
                cpu::retainedTeamBarrier();
            };

            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                // 1. HC prefix (+ fused router_q8_ & shared_in_q8_ quantization in L1d).

                const bool need_separate_shared_q8 =
                    r.shared_all_native && r.shared_in_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert;
                CPUGroupedHCPrefix::PostReadQuant post_quant{};
                const bool fuse_post = (r.mixed_ptr == r.hc_ptrs.read_output && (r.d_model % 64) == 0);
                if (fuse_post)
                {
                    post_quant.router_q8_dst = router_q8_dst;
                    if (need_separate_shared_q8)
                    {
                        post_quant.single_q8_dst = shared_in_q8_.data();
                        post_quant.single_q8_policy = r.shared_in_policy;
                    }
                }
                if (!hc_.executeInTeam(r.hc_ptrs, live, rounded_a_rows_.data(), workspace_, r.isa,
                                       fuse_post ? &post_quant : nullptr))
                {
                    ok.store(false, std::memory_order_relaxed);
                }

                // 2. Multi-row TP-sharded router GEMV (weight-row outer -> 1x DRAM read for all live rows!).
                if (ok.load(std::memory_order_relaxed))
                {
                    if (!post_quant.fused_completed)
                    {
                        quantizeRowsToQ8InTeam(r.mixed_ptr, router_q8_dst, live, r.d_model,
                                               CPUProjectionNumericalPolicy::GPUAlignedExpert);
                        if (need_separate_shared_q8)
                            quantizeRowsToQ8InTeam(r.mixed_ptr, shared_in_q8_.data(), live, r.d_model, r.shared_in_policy);
                    }

                    const int local_experts = tp_sharded_router_ ? (r.num_experts / tp_degree_) : r.num_experts;
                    const int e_start = tp_sharded_router_ ? (tp_rank_ * local_experts) : 0;
                    float *dst_logits = tp_sharded_router_ ? local_router_logits_.data() : router_logits_.data();

                    // Mirror the serial M=1 router arithmetic exactly (RetainedCPUFFNStage):
                    // FP16 gates consume the FP16-RNE-rounded activation; FP16/BF16 use the
                    // 1x4 GPU-aligned kernel when the M=1 path does; FP32 uses vec_dot(_four_rows).
                    const float *act_rows = r.mixed_ptr;
                    if (r.gate_type == TensorType::FP16)
                    {
#pragma omp for schedule(static) nowait
                        for (int row = 0; row < live; ++row)
                        {
                            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(r.d_model);
                            gemm::round_fp32_to_fp16_rne_as_fp32_range(
                                r.mixed_ptr + off, rounded_a_rows_.data() + off, 0, r.d_model, r.isa);
                        }
                        cpu::retainedTeamBarrier();
                        act_rows = rounded_a_rows_.data();
                    }
                    const size_t lstride = static_cast<size_t>(local_experts);
                    bool quad_done = false;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (r.gate_type != TensorType::FP32 && r.isa >= ISALevel::AVX512 &&
                        (r.d_model % 256) == 0 && (local_experts % 4) == 0)
                    {
                        const int n_quads = local_experts / 4;
                        const int tasks = n_quads * live;
#pragma omp for schedule(static) nowait
                        for (int t = 0; t < tasks; ++t)
                        {
                            const int q = t / live;
                            const int row = t % live;
                            const int e0 = e_start + q * 4;
                            const float *in_row = act_rows + static_cast<size_t>(row) * static_cast<size_t>(r.d_model);
                            float *dst = dst_logits + static_cast<size_t>(row) * lstride + static_cast<size_t>(q * 4);
                            if (r.gate_type == TensorType::FP16)
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::FP16, false, false>(
                                    in_row, r.router_gate_data,
                                    static_cast<std::size_t>(e0) * static_cast<std::size_t>(r.d_model), r.d_model, dst);
                            else
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::BF16, false, false>(
                                    in_row, r.router_gate_data,
                                    static_cast<std::size_t>(e0) * static_cast<std::size_t>(r.d_model), r.d_model, dst);
                        }
                        cpu::retainedTeamBarrier();
                        quad_done = true;
                    }
#endif
#if defined(__AVX2__)
                    if (!quad_done && r.gate_type != TensorType::FP32 && r.isa == ISALevel::AVX2 &&
                        (r.d_model % 256) == 0 && (local_experts % 4) == 0)
                    {
                        if (live == 1)
                        {
                            const int n_quads = local_experts / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int e0 = e_start + q * 4;
                                float *dst = dst_logits + static_cast<size_t>(q * 4);
                                if (r.gate_type == TensorType::FP16)
                                    gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::FP16, false, false>(
                                        act_rows, r.router_gate_data,
                                        static_cast<std::size_t>(e0) * static_cast<std::size_t>(r.d_model), r.d_model, dst);
                                else
                                    gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::BF16, false, false>(
                                        act_rows, r.router_gate_data,
                                        static_cast<std::size_t>(e0) * static_cast<std::size_t>(r.d_model), r.d_model, dst);
                            }
                        }
                        else
                        {
                            // Weight-outer Rx2 across all live rows -> reads router weights 1.0x from DRAM!
                            const int n_pairs = local_experts / 2;
#pragma omp for schedule(static) nowait
                            for (int p = 0; p < n_pairs; ++p)
                            {
                                const int e0 = e_start + p * 2;
                                const size_t w_off = static_cast<size_t>(e0) * static_cast<size_t>(r.d_model);
                                auto run_r = [&]<int R>(int r0) {
                                    float out[R][2];
                                    const float *in_tile = act_rows + static_cast<size_t>(r0) * static_cast<size_t>(r.d_model);
                                    if (r.gate_type == TensorType::FP16)
                                        gemm::dot_gpu_aligned_expert_rx2_avx2<TensorType::FP16, R, false, false>(
                                            in_tile, r.router_gate_data, w_off, r.d_model, out);
                                    else
                                        gemm::dot_gpu_aligned_expert_rx2_avx2<TensorType::BF16, R, false, false>(
                                            in_tile, r.router_gate_data, w_off, r.d_model, out);
                                    for (int rr = 0; rr < R; ++rr)
                                    {
                                        dst_logits[static_cast<size_t>(r0 + rr) * lstride + static_cast<size_t>(p * 2 + 0)] = out[rr][0];
                                        dst_logits[static_cast<size_t>(r0 + rr) * lstride + static_cast<size_t>(p * 2 + 1)] = out[rr][1];
                                    }
                                };
                                int row = 0;
                                for (; row + 4 <= live; row += 4) run_r.template operator()<4>(row);
                                if (row + 3 <= live) { run_r.template operator()<3>(row); row += 3; }
                                if (row + 2 <= live) { run_r.template operator()<2>(row); row += 2; }
                                if (row < live) run_r.template operator()<1>(row);
                            }
                        }
                        cpu::retainedTeamBarrier();
                        quad_done = true;
                    }
#endif
                    if (!quad_done && r.gate_type == TensorType::FP32 && (local_experts % 4) == 0)
                    {
                        const float *w_fp32 = static_cast<const float *>(r.router_gate_data);
                        const int n_quads = local_experts / 4;
                        if (live >= 2 && r.isa >= ISALevel::AVX2)
                        {
                            // Weight-outer over 4-expert quads -> reads FP32 router weights 1.0x from DRAM!
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int e0 = e_start + q * 4;
                                const float *w0 = w_fp32 + static_cast<size_t>(e0 + 0) * static_cast<size_t>(r.d_model);
                                const float *w1 = w_fp32 + static_cast<size_t>(e0 + 1) * static_cast<size_t>(r.d_model);
                                const float *w2 = w_fp32 + static_cast<size_t>(e0 + 2) * static_cast<size_t>(r.d_model);
                                const float *w3 = w_fp32 + static_cast<size_t>(e0 + 3) * static_cast<size_t>(r.d_model);
                                int row = 0;
                                for (; row + 4 <= live; row += 4)
                                {
                                    const float *a = act_rows + static_cast<size_t>(row) * static_cast<size_t>(r.d_model);
                                    float *d = dst_logits + static_cast<size_t>(row) * lstride + static_cast<size_t>(q * 4);
                                    primitives::vec_dot_four_rows_two_weights(
                                        w0, w1, a, r.d_model, static_cast<std::size_t>(r.d_model), d + 0, lstride);
                                    primitives::vec_dot_four_rows_two_weights(
                                        w2, w3, a, r.d_model, static_cast<std::size_t>(r.d_model), d + 2, lstride);
                                }
                                for (; row < live; ++row)
                                {
                                    alignas(16) float tmp4[4];
                                    primitives::vec_dot_four_rows(
                                        act_rows + static_cast<size_t>(row) * static_cast<size_t>(r.d_model),
                                        w0, r.d_model, static_cast<std::size_t>(r.d_model), tmp4, 1u);
                                    std::memcpy(dst_logits + static_cast<size_t>(row) * lstride + static_cast<size_t>(q * 4),
                                                tmp4, 4u * sizeof(float));
                                }
                            }
                        }
                        else
                        {
                            const int tasks = n_quads * live;
#pragma omp for schedule(static) nowait
                            for (int t = 0; t < tasks; ++t)
                            {
                                const int q = t / live;
                                const int row = t % live;
                                const int e0 = e_start + q * 4;
                                alignas(16) float tmp4[4];
                                primitives::vec_dot_four_rows(
                                    act_rows + static_cast<size_t>(row) * static_cast<size_t>(r.d_model),
                                    w_fp32 + static_cast<size_t>(e0) * static_cast<size_t>(r.d_model),
                                    r.d_model, static_cast<std::size_t>(r.d_model), tmp4, 1u);
                                std::memcpy(dst_logits + static_cast<size_t>(row) * lstride + static_cast<size_t>(q * 4),
                                            tmp4, 4u * sizeof(float));
                            }
                        }
                        cpu::retainedTeamBarrier();
                        quad_done = true;
                    }
                    if (!quad_done)
                    {
#pragma omp for schedule(static) nowait
                        for (int le = 0; le < local_experts; ++le)
                        {
                            const int e = e_start + le;
                            const size_t w_off = static_cast<size_t>(e) * static_cast<size_t>(r.d_model);
                            for (int row = 0; row < live; ++row)
                            {
                                const float *in_row = act_rows + static_cast<size_t>(row) * static_cast<size_t>(r.d_model);
                                float logit = 0.0f;
                                if (r.gate_type == TensorType::FP32)
                                    logit = primitives::vec_dot(static_cast<const float *>(r.router_gate_data) + w_off, in_row, r.d_model);
                                else if (r.gate_type == TensorType::FP16)
                                    logit = gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(in_row, r.router_gate_data, w_off, r.d_model, r.isa);
                                else
                                    logit = gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(in_row, r.router_gate_data, w_off, r.d_model, r.isa);
                                dst_logits[static_cast<size_t>(row) * lstride + static_cast<size_t>(le)] = logit;
                            }
                        }
                        cpu::retainedTeamBarrier();
                    }

                    if (tp_sharded_router_)
                    {
                        if (!tp_ctx_->allgatherFloats(
                                local_router_logits_.data(), gathered_router_logits_.data(),
                                static_cast<size_t>(live * local_experts)))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                        else
                        {
                            // Parallel scatter + softmax + top-k + shared-gate scalar per row across `live` rows!
#pragma omp for schedule(static) nowait
                            for (int row = 0; row < live; ++row)
                            {
                                float *row_logits = router_logits_.data() + static_cast<size_t>(row) * static_cast<size_t>(r.num_experts);
                                for (int rk = 0; rk < tp_degree_; ++rk)
                                {
                                    std::memcpy(
                                        row_logits + static_cast<size_t>(rk * local_experts),
                                        gathered_router_logits_.data() +
                                            static_cast<size_t>(rk * live + row) * static_cast<size_t>(local_experts),
                                        static_cast<size_t>(local_experts) * sizeof(float));
                                }
                                finalizeRowRouting(row, row_logits, r.num_experts, r.top_k, rt.norm_topk_prob,
                                                   r.out_idx_ptr, r.out_wt_ptr);
                                if (r.shared_gate_inp_ptr && r.combined_out)
                                {
                                    const float logit = primitives::vec_dot(
                                        r.shared_gate_inp_ptr,
                                        r.mixed_ptr + static_cast<size_t>(row) * static_cast<size_t>(r.d_model),
                                        r.d_model);
                                    shared_gate_scalars_[static_cast<size_t>(row)] = 1.0f / (1.0f + std::exp(-logit));
                                }
                            }
                            cpu::retainedTeamBarrier();
                        }
                    }
                    else
                    {
#pragma omp for schedule(static) nowait
                        for (int row = 0; row < live; ++row)
                        {
                            float *row_logits = router_logits_.data() + static_cast<size_t>(row) * static_cast<size_t>(r.num_experts);
                            finalizeRowRouting(row, row_logits, r.num_experts, r.top_k, rt.norm_topk_prob,
                                               r.out_idx_ptr, r.out_wt_ptr);
                            if (r.shared_gate_inp_ptr && r.combined_out)
                            {
                                const float logit = primitives::vec_dot(
                                    r.shared_gate_inp_ptr,
                                    r.mixed_ptr + static_cast<size_t>(row) * static_cast<size_t>(r.d_model),
                                    r.d_model);
                                shared_gate_scalars_[static_cast<size_t>(row)] = 1.0f / (1.0f + std::exp(-logit));
                            }
                        }
                        cpu::retainedTeamBarrier();
                    }
                }

                // 3. Single-owner active-expert bucketing & grouped MoE plan prep (1 barrier!).
                if (ok.load(std::memory_order_relaxed))
                {
                    if (omp_get_thread_num() == 0)
                    {
                        if (!decl_.routed.has_value() && team_cpu_moe_kernel_)
                            team_cpu_moe_kernel_->markRouterQ8HiddenPublished(r.mixed_ptr, live, r.d_model);
                        if (!decl_.routed.has_value() && rt.cpu_expert_storage_cache &&
                            rt.layer_idx >= 0 && rt.cpu_expert_storage_cache->managesLayer(rt.layer_idx) &&
                            rt.cpu_expert_storage_cache->geometry().policy().exactPrefetchEnabled())
                        {
                            std::array<int, 256> wave{};
                            const size_t max_pin = std::min<size_t>(
                                wave.size(),
                                std::max<size_t>(1u, rt.cpu_expert_storage_cache->maxBatchPinSlots(rt.layer_idx)));
                            size_t wave_count = 0;
                            const int total_slots = live * r.top_k;
                            for (int slot = 0; slot < total_slots && wave_count < max_pin; ++slot)
                            {
                                const int eid = static_cast<int>(r.out_idx_ptr[slot]);
                                if (eid < 0 || eid >= r.num_experts)
                                    continue;
                                bool dup = false;
                                for (size_t j = 0; j < wave_count; ++j)
                                    if (wave[j] == eid) { dup = true; break; }
                                if (!dup)
                                    wave[wave_count++] = eid;
                            }
                            if (wave_count > 0)
                                rt.cpu_expert_storage_cache->prefetchExact(
                                    rt.layer_idx, std::span<const int>(wave.data(), wave_count));
                        }
                        if (decl_.routed)
                        {
                            if (ssd_routed_)
                                prepareSSDGroupedVerifierWave0OnMaster(
                                    live, r, router_q8_dst, ssd_wave0_split, ssd_wave0_end,
                                    ssd_has_wave0_hits, ssd_has_more_work, ok);
                            else
                                prepareActiveMoEPlanOnMaster(live, r, router_q8_dst, ok);
                        }
                    }
                    cpu::retainedTeamBarrier();
                }

                // 4. Shared Expert FFN (when not fused into routed grouped MoE).
                if (ok.load(std::memory_order_relaxed) && !r.fuse_shared_into_routed)
                {
                    const Q8_1Block *sh_q8 = need_separate_shared_q8 ? shared_in_q8_.data() : router_q8_dst;
                    if (r.shared_all_native)
                    {
                        std::array<MultiRowNativeDesc, 2> gu{{
                            {.packed = &shared_gate_.native_engine->packedWeights(),
                             .output = shared_gate_buf_.data(), .n = r.sh_inter, .policy_n = shared_gate_.policy_n},
                            {.packed = &shared_up_.native_engine->packedWeights(),
                             .output = shared_up_buf_.data(), .n = r.sh_inter, .policy_n = shared_up_.policy_n},
                        }};
                        runMultiRowNativeBundleInTeam(sh_q8, live, gu.data(), 2, r.isa);

                        const auto down_pol = shared_down_.native_engine->packedWeights().numerical_policy;
                        const int sh_chunks = (r.sh_inter + 63) / 64;
                        const int bpr_sh = (r.sh_inter + 31) / 32;
                        const int total_sc = live * sh_chunks;
#pragma omp for schedule(static) nowait
                        for (int t = 0; t < total_sc; ++t)
                        {
                            const int row = t / sh_chunks;
                            const int c = t % sh_chunks;
                            const int off = c * 64;
                            const int len = std::min(64, r.sh_inter - off);
                            const size_t roff = static_cast<size_t>(row) * static_cast<size_t>(r.sh_inter) + static_cast<size_t>(off);
                            alignas(64) float sw[64];
                            if (down_pol == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                primitives::compute_swiglu_gpu_aligned_expert_serial(
                                    shared_gate_buf_.data() + roff, shared_up_buf_.data() + roff, sw, len);
                            else
                                primitives::compute_swiglu_serial(
                                    shared_gate_buf_.data() + roff, shared_up_buf_.data() + roff, sw, len);
                            Q8_1Block *qdst = shared_swiglu_q8_.data() +
                                static_cast<size_t>(row) * static_cast<size_t>(bpr_sh) + static_cast<size_t>(c * 2);
                            if (len == 64)
                                cpu::native_quantised::quantizeTwoActivationBlocks(sw, qdst[0], qdst[1], down_pol);
                            else
                            {
                                const int blks = (len + 31) / 32;
                                for (int b = 0; b < blks; ++b)
                                    cpu::native_quantised::quantizeActivationBlock(
                                        sw + b * 32, qdst[b], std::min(32, len - b * 32), down_pol);
                            }
                        }
                        cpu::retainedTeamBarrier();

                        MultiRowNativeDesc dd{.packed = &shared_down_.native_engine->packedWeights(),
                                              .output = r.shared_out_ptr, .n = r.d_model, .policy_n = shared_down_.policy_n};
                        runMultiRowNativeBundleInTeam(shared_swiglu_q8_.data(), live, &dd, 1, r.isa);
                    }
                    else
                    {
                        if (!runMultiRowFloatGemvInTeam(sh.input, r.mixed_ptr, live, shared_gate_,
                                                        sh.gate_scratch, shared_gate_buf_.data(),
                                                        rounded_a_rows_.data(), &float_status_, workspace_, r.isa) ||
                            !runMultiRowFloatGemvInTeam(sh.input, r.mixed_ptr, live, shared_up_,
                                                        sh.up_scratch, shared_up_buf_.data(),
                                                        rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                        else
                        {
                            const int sh_chunks = (r.sh_inter + 63) / 64;
                            const int total_sc = live * sh_chunks;
#pragma omp for schedule(static) nowait
                            for (int t = 0; t < total_sc; ++t)
                            {
                                const int row = t / sh_chunks;
                                const int c = t % sh_chunks;
                                const int off = c * 64;
                                const int len = std::min(64, r.sh_inter - off);
                                const size_t roff = static_cast<size_t>(row) * static_cast<size_t>(r.sh_inter) + static_cast<size_t>(off);
                                primitives::compute_swiglu_serial(
                                    shared_gate_buf_.data() + roff, shared_up_buf_.data() + roff,
                                    shared_swiglu_fp32_.data() + roff, len);
                            }
                            cpu::retainedTeamBarrier();
                            if (!runMultiRowFloatGemvInTeam(sh.gate_scratch, shared_swiglu_fp32_.data(), live,
                                                            shared_down_, sh.output, r.shared_out_ptr,
                                                            rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                                ok.store(false, std::memory_order_relaxed);
                        }
                    }
                }

                // 5. Routed Expert Grouped Verifier MoE (+ fused shared expert) + Route Combine + SharedExpertGate!
                if (ok.load(std::memory_order_relaxed) && decl_.routed)
                {
                    const int bpr_dm = (r.d_model + 31) / 32;
                    const int bpr_inter = (decl_.routed->expert_intermediate + 31) / 32;
                    const int *ridx_ptr = ssd_routed_ ? ssd_sub_router_row_indices_.data() : router_row_indices_.data();
                    if (!ssd_routed_ || ssd_has_wave0_hits)
                    {
                        if (!CPUNativeQuantisedGemmKernel::execute_moe_grouped_verifier_in_team(
                                moe_scratch_,
                                router_q8_dst,
                                bpr_dm,
                                std::span<const int>(ridx_ptr, static_cast<size_t>(active_total_routes_)),
                                routed_act_q8_.data(),
                                bpr_inter,
                                std::span<const CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc>(
                                    active_down_descs_.data(), active_expert_count_),
                                decl_.routed->swiglu_activation.operandLimit()))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    if (ok.load(std::memory_order_relaxed) && (!ssd_routed_ || !ssd_has_more_work))
                        run_route_fold_in_team();
                }
            };
            OMP_LAYER_PARALLEL(run_team(););

            if (ssd_routed_ && decl_.routed)
            {
                ssd_wave0_split.ready_hits.release();
                if (ok.load(std::memory_order_relaxed) && ssd_has_more_work)
                {
                    const auto &rp = *decl_.routed;
                    const int bpr_dm = (r.d_model + 31) / 32;
                    const int bpr_inter = (rp.expert_intermediate + 31) / 32;
                    const int workers = std::max(1, omp_get_max_threads());
                    auto run_ssd_subwave = [&](std::span<const PinnedRoutedExpertTriple> triples, bool is_final) {
                        const bool have_triples = !triples.empty();
                        if (have_triples && !prepareSSDGroupedVerifierSubwavePlan(triples, live, r, router_q8_dst, workers))
                        {
                            ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        OMP_LAYER_PARALLEL({
                            cpu::RetainedTeamBarrierScope bar_scope(&moe_scratch_);
                            if (have_triples && active_expert_count_ > 0)
                            {
                                if (!CPUNativeQuantisedGemmKernel::execute_moe_grouped_verifier_in_team(
                                        moe_scratch_,
                                        router_q8_dst,
                                        bpr_dm,
                                        std::span<const int>(ssd_sub_router_row_indices_.data(),
                                                             static_cast<size_t>(active_total_routes_)),
                                        routed_act_q8_.data(),
                                        bpr_inter,
                                        std::span<const CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc>(
                                            active_down_descs_.data(), active_expert_count_),
                                        rp.swiglu_activation.operandLimit()))
                                {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                            }
                            if (is_final && ok.load(std::memory_order_relaxed))
                                run_route_fold_in_team();
                        });
                    };

                    const bool wave0_is_last = (ssd_wave0_end >= ssd_unique_experts_.size());
                    while (ok.load(std::memory_order_relaxed) && !ssd_wave0_split.pending_misses.empty())
                    {
                        auto sub = ssd_wave0_split.pending_misses.waitNextBatch(4u, 16u);
                        const bool is_final = wave0_is_last && ssd_wave0_split.pending_misses.empty();
                        run_ssd_subwave(sub.experts(), is_final);
                        sub.release();
                    }

                    const size_t max_pin = std::max<size_t>(
                        1u, rp.cpu_expert_storage_cache->maxBatchPinSlots(rp.layer_idx));
                    const bool exact_pf = rp.cpu_expert_storage_cache->geometry().policy().exactPrefetchEnabled();
                    for (size_t wb = ssd_wave0_end; ok.load(std::memory_order_relaxed) && wb < ssd_unique_experts_.size(); wb += max_pin)
                    {
                        rp.cpu_expert_storage_cache->recordWaveSplit();
                        const size_t we = std::min(ssd_unique_experts_.size(), wb + max_pin);
                        const bool is_last_outer = (we >= ssd_unique_experts_.size());
                        auto ws = rp.cpu_expert_storage_cache->acquireLayerExpertsSplit(
                            rp.layer_idx,
                            std::span<const int>(ssd_unique_experts_.data() + wb, we - wb),
                            CpuRoutedExpertAccessPhase::Verifier);
                        if (exact_pf && !is_last_outer)
                        {
                            const size_t nwe = std::min(ssd_unique_experts_.size(), we + max_pin);
                            rp.cpu_expert_storage_cache->prefetchExact(
                                rp.layer_idx,
                                std::span<const int>(ssd_unique_experts_.data() + we, nwe - we));
                        }
                        else if (is_last_outer && r.mixed_ptr)
                        {
                            rp.cpu_expert_storage_cache->prefetchSpeculativeFromHidden(
                                rp.layer_idx + 1, r.mixed_ptr, live, r.d_model);
                        }
                        if (!ws.ready_hits.empty())
                        {
                            const bool is_final = is_last_outer && ws.pending_misses.empty();
                            run_ssd_subwave(ws.ready_hits.experts(), is_final);
                            ws.ready_hits.release();
                        }
                        while (ok.load(std::memory_order_relaxed) && !ws.pending_misses.empty())
                        {
                            auto sub = ws.pending_misses.waitNextBatch(4u, 16u);
                            const bool is_final = is_last_outer && ws.pending_misses.empty();
                            run_ssd_subwave(sub.experts(), is_final);
                            sub.release();
                        }
                    }
                }
            }
            return ok.load(std::memory_order_relaxed);
        }

    private:
        struct TeamResolved
        {
            int live_rows = 0;
            ISALevel isa = ISALevel::Scalar;
            ISALevel cached_isa = ISALevel::Scalar;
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
            CPUProjectionNumericalPolicy shared_in_policy = CPUProjectionNumericalPolicy::BackendNative;
            bool fuse_shared_into_routed = false;
            float *routed_out = nullptr;
            float *combined_out = nullptr;
            const float *shared_gate_inp_ptr = nullptr;
            CPUGroupedHCPrefix::ResolvedPointers hc_ptrs{};
        };

        static void finalizeRowRouting(int row, float *row_logits, int num_experts, int top_k,
                                       bool norm_topk_prob, float *out_idx_ptr, float *out_wt_ptr) noexcept
        {
            primitives::softmax_row_fp32(row_logits, num_experts);
            std::array<int, kDeviceMoEMaxTopK> sel{};
            int top_count = 0;
            float min_val = -std::numeric_limits<float>::infinity();
            int min_id = 0;
            for (int e = 0; e < num_experts; ++e)
            {
                const float v = row_logits[e];
                if (top_count == top_k && (v < min_val || (v == min_val && e > min_id)))
                    continue;
                int pos = top_count < top_k ? top_count++ : (top_k - 1);
                while (pos > 0)
                {
                    const int prev_e = sel[static_cast<size_t>(pos - 1)];
                    const float prev_v = row_logits[prev_e];
                    if (v > prev_v || (v == prev_v && e < prev_e))
                    {
                        sel[static_cast<size_t>(pos)] = prev_e;
                        --pos;
                    }
                    else
                    {
                        break;
                    }
                }
                sel[static_cast<size_t>(pos)] = e;
                if (top_count == top_k)
                {
                    min_id = sel[static_cast<size_t>(top_k - 1)];
                    min_val = row_logits[min_id];
                }
            }
            float topk_sum = 0.0f;
            for (int k = 0; k < top_k; ++k)
                topk_sum += row_logits[sel[static_cast<size_t>(k)]];
            const size_t base = static_cast<size_t>(row * top_k);
            for (int k = 0; k < top_k; ++k)
            {
                const int eid = sel[static_cast<size_t>(k)];
                const float w = norm_topk_prob ? (row_logits[eid] / topk_sum) : row_logits[eid];
                out_idx_ptr[base + static_cast<size_t>(k)] = static_cast<float>(eid);
                out_wt_ptr[base + static_cast<size_t>(k)] = w;
            }
        }

        void prepareActiveMoEPlanOnMaster(int live, const TeamResolved &r,
                                          const Q8_1Block *router_q8_dst,
                                          std::atomic<bool> &ok)
        {
            const auto &rp = *decl_.routed;
            const int inter = rp.expert_intermediate;
            const int bpr_inter = (inter + 31) / 32;
            const int nexp = r.num_experts;
            const int routed_routes = live * r.top_k;

            std::fill(expert_counts_.begin(), expert_counts_.end(), 0);
            for (int slot = 0; slot < routed_routes; ++slot)
            {
                const int eid = static_cast<int>(r.out_idx_ptr[slot]);
                if (eid < 0 || eid >= nexp)
                {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                ++expert_counts_[static_cast<size_t>(eid)];
            }

            size_t active_idx = 0;
            int route_cursor = 0;
            for (int e = 0; e < nexp; ++e)
            {
                const int cnt = expert_counts_[static_cast<size_t>(e)];
                if (cnt <= 0)
                    continue;
                expert_offsets_[static_cast<size_t>(e)] = route_cursor;
                expert_cursors_[static_cast<size_t>(e)] = route_cursor;
                route_cursor += cnt;
                ++active_idx;
            }
            for (int row = 0; row < live; ++row)
            {
                for (int k = 0; k < r.top_k; ++k)
                {
                    const int slot = row * r.top_k + k;
                    const int eid = static_cast<int>(r.out_idx_ptr[slot]);
                    const int dst_pos = expert_cursors_[static_cast<size_t>(eid)]++;
                    router_row_indices_[static_cast<size_t>(dst_pos)] = row;
                    down_dest_row_indices_[static_cast<size_t>(dst_pos)] = slot;
                }
            }

            using Desc = CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc;
            size_t ae = 0;
            for (int e = 0; e < nexp; ++e)
            {
                const int cnt = expert_counts_[static_cast<size_t>(e)];
                if (cnt <= 0)
                    continue;
                const int begin = expert_offsets_[static_cast<size_t>(e)];
                active_gate_up_descs_[2u * ae] = Desc{
                    .kernel = routed_gate_native_[static_cast<size_t>(e)],
                    .input_q8 = router_q8_dst,
                    .output = nullptr,
                    .rows = cnt, .n = inter, .ldc = inter};
                active_gate_up_descs_[2u * ae + 1u] = Desc{
                    .kernel = routed_up_native_[static_cast<size_t>(e)],
                    .input_q8 = router_q8_dst,
                    .output = nullptr,
                    .rows = cnt, .n = inter, .ldc = inter};
                active_down_descs_[ae] = Desc{
                    .kernel = routed_down_native_[static_cast<size_t>(e)],
                    .input_q8 = routed_act_q8_.data() + static_cast<size_t>(begin) * static_cast<size_t>(bpr_inter),
                    .output = routed_down_bank_.data(),
                    .rows = cnt, .n = r.d_model, .ldc = r.d_model,
                    .output_rows = cpu::native_quantised::CPUProjectionOutputRows::indexed(
                        std::span<float>(routed_down_bank_.data(),
                                         static_cast<size_t>(routed_routes) * static_cast<size_t>(r.d_model)),
                        r.d_model, r.d_model,
                        std::span<const int>(down_dest_row_indices_.data() + begin, static_cast<size_t>(cnt)))};
                ++ae;
            }

            int total_routes = routed_routes;
            if (r.fuse_shared_into_routed)
            {
                const int begin = total_routes;
                for (int row = 0; row < live; ++row)
                {
                    router_row_indices_[static_cast<size_t>(begin + row)] = row;
                    down_dest_row_indices_[static_cast<size_t>(begin + row)] = row;
                }
                const Q8_1Block *sh_q8 =
                    (r.shared_in_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        ? shared_in_q8_.data()
                        : router_q8_dst;
                active_gate_up_descs_[2u * ae] = Desc{
                    .kernel = shared_gate_.native_engine,
                    .input_q8 = sh_q8,
                    .output = nullptr,
                    .rows = live, .n = inter, .ldc = inter};
                active_gate_up_descs_[2u * ae + 1u] = Desc{
                    .kernel = shared_up_.native_engine,
                    .input_q8 = sh_q8,
                    .output = nullptr,
                    .rows = live, .n = inter, .ldc = inter};
                active_down_descs_[ae] = Desc{
                    .kernel = shared_down_.native_engine,
                    .input_q8 = routed_act_q8_.data() + static_cast<size_t>(begin) * static_cast<size_t>(bpr_inter),
                    .output = r.shared_out_ptr,
                    .rows = live, .n = r.d_model, .ldc = r.d_model,
                    .output_rows = cpu::native_quantised::CPUProjectionOutputRows{}};
                ++ae;
                total_routes += live;
            }

            active_expert_count_ = ae;
            active_total_routes_ = total_routes;
            const int cur_workers = std::max(1, omp_get_num_threads());
            if (!CPUNativeQuantisedGemmKernel::prepare_moe_grouped_verifier_plan(
                    moe_scratch_,
                    std::span<const Desc>(active_gate_up_descs_.data(), 2u * ae),
                    std::span<const Desc>(active_down_descs_.data(), ae),
                    r.d_model, total_routes, inter, cur_workers, r.isa))
            {
                ok.store(false, std::memory_order_relaxed);
            }
        }

        bool prepareSSDGroupedVerifierSubwavePlan(
            std::span<const PinnedRoutedExpertTriple> triples,
            int live,
            const TeamResolved &r,
            const Q8_1Block *router_q8_dst,
            int workers)
        {
            const auto &rp = *decl_.routed;
            const int inter = rp.expert_intermediate;
            const int bpr_inter = (inter + 31) / 32;
            const int routed_routes = live * r.top_k;
            using Desc = CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc;

            size_t ae = 0;
            int sub_route_cursor = 0;
            for (const auto &triple : triples)
            {
                const int e = triple.expert_id;
                if (e < 0 || e >= r.num_experts)
                    return false;
                const int cnt = expert_counts_[static_cast<size_t>(e)];
                if (cnt <= 0)
                    continue;
                auto *g_eng = dynamic_cast<CPUNativeQuantisedGemmKernel *>(triple.gate);
                auto *u_eng = dynamic_cast<CPUNativeQuantisedGemmKernel *>(triple.up);
                auto *d_eng = dynamic_cast<CPUNativeQuantisedGemmKernel *>(triple.down);
                if (!g_eng || !u_eng || !d_eng)
                    return false;

                const int begin = expert_offsets_[static_cast<size_t>(e)];
                for (int i = 0; i < cnt; ++i)
                {
                    ssd_sub_router_row_indices_[static_cast<size_t>(sub_route_cursor + i)] =
                        router_row_indices_[static_cast<size_t>(begin + i)];
                }
                active_gate_up_descs_[2u * ae] = Desc{
                    .kernel = g_eng,
                    .input_q8 = router_q8_dst,
                    .output = nullptr,
                    .rows = cnt, .n = inter, .ldc = inter};
                active_gate_up_descs_[2u * ae + 1u] = Desc{
                    .kernel = u_eng,
                    .input_q8 = router_q8_dst,
                    .output = nullptr,
                    .rows = cnt, .n = inter, .ldc = inter};
                active_down_descs_[ae] = Desc{
                    .kernel = d_eng,
                    .input_q8 = routed_act_q8_.data() + static_cast<size_t>(sub_route_cursor) * static_cast<size_t>(bpr_inter),
                    .output = routed_down_bank_.data(),
                    .rows = cnt, .n = r.d_model, .ldc = r.d_model,
                    .output_rows = cpu::native_quantised::CPUProjectionOutputRows::indexed(
                        std::span<float>(routed_down_bank_.data(),
                                         static_cast<size_t>(routed_routes) * static_cast<size_t>(r.d_model)),
                        r.d_model, r.d_model,
                        std::span<const int>(down_dest_row_indices_.data() + begin, static_cast<size_t>(cnt)))};
                sub_route_cursor += cnt;
                ++ae;
            }
            active_expert_count_ = ae;
            active_total_routes_ = sub_route_cursor;
            if (ae == 0)
                return true;
            return CPUNativeQuantisedGemmKernel::prepare_moe_grouped_verifier_plan(
                moe_scratch_,
                std::span<const Desc>(active_gate_up_descs_.data(), 2u * ae),
                std::span<const Desc>(active_down_descs_.data(), ae),
                r.d_model, sub_route_cursor, inter, workers, r.isa);
        }

        void prepareSSDGroupedVerifierWave0OnMaster(
            int live,
            const TeamResolved &r,
            const Q8_1Block *router_q8_dst,
            CpuRoutedExpertStorageCache::SplitExpertAcquisition &out_split,
            size_t &out_wave0_end,
            bool &out_has_hits,
            bool &out_has_more_work,
            std::atomic<bool> &ok)
        {
            out_wave0_end = 0;
            out_has_hits = false;
            out_has_more_work = false;
            const auto &rp = *decl_.routed;
            const int nexp = r.num_experts;
            const int routed_routes = live * r.top_k;

            std::fill(expert_counts_.begin(), expert_counts_.end(), 0);
            for (int slot = 0; slot < routed_routes; ++slot)
            {
                const int eid = static_cast<int>(r.out_idx_ptr[slot]);
                if (eid < 0 || eid >= nexp)
                {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                ssd_routing_ints_[static_cast<size_t>(slot)] = eid;
                ++expert_counts_[static_cast<size_t>(eid)];
            }

            ssd_unique_experts_.clear();
            int route_cursor = 0;
            for (int e = 0; e < nexp; ++e)
            {
                const int cnt = expert_counts_[static_cast<size_t>(e)];
                if (cnt <= 0)
                    continue;
                expert_offsets_[static_cast<size_t>(e)] = route_cursor;
                expert_cursors_[static_cast<size_t>(e)] = route_cursor;
                route_cursor += cnt;
                ssd_unique_experts_.push_back(e);
            }
            for (int row = 0; row < live; ++row)
            {
                for (int k = 0; k < r.top_k; ++k)
                {
                    const int slot = row * r.top_k + k;
                    const int eid = ssd_routing_ints_[static_cast<size_t>(slot)];
                    const int dst_pos = expert_cursors_[static_cast<size_t>(eid)]++;
                    router_row_indices_[static_cast<size_t>(dst_pos)] = row;
                    down_dest_row_indices_[static_cast<size_t>(dst_pos)] = slot;
                }
            }

            auto *cache = rp.cpu_expert_storage_cache.get();
            cache->observeLayerRouting(
                rp.layer_idx, ssd_routing_ints_.data(), live, r.top_k, CpuRoutedExpertAccessPhase::Verifier);

            const size_t max_pin = std::max<size_t>(1u, cache->maxBatchPinSlots(rp.layer_idx));
            out_wave0_end = std::min(ssd_unique_experts_.size(), max_pin);
            const bool is_single_outer_wave = (out_wave0_end >= ssd_unique_experts_.size());

            out_split = cache->acquireLayerExpertsSplit(
                rp.layer_idx,
                std::span<const int>(ssd_unique_experts_.data(), out_wave0_end),
                CpuRoutedExpertAccessPhase::Verifier);

            if (!is_single_outer_wave && cache->geometry().policy().exactPrefetchEnabled())
            {
                const size_t next_end = std::min(ssd_unique_experts_.size(), out_wave0_end + max_pin);
                cache->prefetchExact(
                    rp.layer_idx,
                    std::span<const int>(ssd_unique_experts_.data() + out_wave0_end, next_end - out_wave0_end));
            }
            else if (is_single_outer_wave && r.mixed_ptr)
            {
                cache->prefetchSpeculativeFromHidden(rp.layer_idx + 1, r.mixed_ptr, live, r.d_model);
            }

            out_has_hits = !out_split.ready_hits.empty();
            out_has_more_work = !is_single_outer_wave || !out_split.pending_misses.empty();
            if (out_has_hits)
            {
                const int cur_workers = std::max(1, omp_get_num_threads());
                if (!prepareSSDGroupedVerifierSubwavePlan(
                        out_split.ready_hits.experts(), live, r, router_q8_dst, cur_workers))
                {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        }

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

        ITPContext *tp_ctx_ = nullptr;
        int tp_degree_ = 1;
        int tp_rank_ = 0;
        bool tp_sharded_router_ = false;
        CPUGroupedHCPrefix hc_;
        CPUVerifierFFNDecl decl_;
        ContractedVerifierMeta meta_;
        CPUVerifierProjHandle shared_gate_;
        CPUVerifierProjHandle shared_up_;
        CPUVerifierProjHandle shared_down_;
        std::unique_ptr<IMoEKernel> owned_moe_kernel_;
        CPUMoEKernel *team_cpu_moe_kernel_ = nullptr;
        AlignedVector<float> local_router_logits_;
        AlignedVector<float> gathered_router_logits_;
        AlignedVector<float> router_logits_;
        AlignedVector<Q8_1Block> router_q8_local_;
        AlignedVector<Q8_1Block> shared_in_q8_;
        AlignedVector<Q8_1Block> shared_swiglu_q8_;
        AlignedVector<float> shared_gate_buf_;
        AlignedVector<float> shared_up_buf_;
        AlignedVector<float> shared_swiglu_fp32_;
        AlignedVector<float> rounded_a_rows_;
        std::vector<CPUNativeQuantisedGemmKernel *> routed_gate_native_;
        std::vector<CPUNativeQuantisedGemmKernel *> routed_up_native_;
        std::vector<CPUNativeQuantisedGemmKernel *> routed_down_native_;
        CPUNativeQuantisedGemmKernel::GroupedVerifierMoEScratch moe_scratch_;
        AlignedVector<Q8_1Block> routed_act_q8_;
        AlignedVector<float> routed_down_bank_;
        std::vector<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc> active_gate_up_descs_;
        std::vector<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc> active_down_descs_;
        std::vector<int> router_row_indices_;
        std::vector<int> down_dest_row_indices_;
        std::vector<int> expert_counts_;
        std::vector<int> expert_offsets_;
        std::vector<int> expert_cursors_;
        bool ssd_routed_ = false;
        std::vector<int> ssd_sub_router_row_indices_;
        std::vector<int> ssd_routing_ints_;
        std::vector<int> ssd_unique_experts_;
        std::array<float, kMaxVerifierRows> shared_gate_scalars_{};
        size_t active_expert_count_ = 0;
        int active_total_routes_ = 0;
        TeamResolved team_resolved_{};
        bool team_resolved_valid_ = false;
        std::atomic<bool> team_ok_{true};
        float float_status_ = 1.0f;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

} // namespace

// =============================================================================
// Public Graph Lowerers
// =============================================================================

bool lowerRetainedCPUGroupedVerifierGDN(ComputeGraph &graph,
                                        const std::string &gdnProjectionName,
                                        const std::string &previousInputBoundary,
                                        ITPContext *tpCtx)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const auto *proj_node = graph.getNode(gdnProjectionName);
    const auto *proj_stage = proj_node ? dynamic_cast<const GDNProjectionStage *>(proj_node->stage.get()) : nullptr;
    if (!proj_stage)
        return false;
    const auto &p = proj_stage->getParams();
    if (!p.device_id.is_cpu() || p.m < 2 || p.m > kMaxVerifierRows || p.k <= 0 ||
        !p.prepared_store || !p.prepared_ref_qkv || !p.prepared_ref_z ||
        !p.prepared_ref_a || !p.prepared_ref_b || !p.input || !p.input_buffer_id)
        return false;

    const auto proj_consumers = graph.directConsumersOf(gdnProjectionName);
    if (proj_consumers.size() != 1u)
        return false;
    const auto *conv_node = graph.getNode(proj_consumers[0]);
    const auto *conv_stage = conv_node ? dynamic_cast<const ShortConv1dStage *>(conv_node->stage.get()) : nullptr;
    if (!conv_stage)
        return false;
    const auto conv_consumers = graph.directConsumersOf(proj_consumers[0]);
    if (conv_consumers.size() != 1u)
        return false;
    const auto *rec_node = graph.getNode(conv_consumers[0]);
    const auto *rec_stage = rec_node ? dynamic_cast<const GDNRecurrenceStage *>(rec_node->stage.get()) : nullptr;
    if (!rec_stage)
        return false;
    const auto rec_consumers = graph.directConsumersOf(conv_consumers[0]);
    if (rec_consumers.size() != 1u)
        return false;
    const auto *gn_node = graph.getNode(rec_consumers[0]);
    const auto *gn_stage = gn_node ? dynamic_cast<const GatedRMSNormStage *>(gn_node->stage.get()) : nullptr;
    if (!gn_stage)
        return false;
    const auto gn_consumers = graph.directConsumersOf(rec_consumers[0]);
    if (gn_consumers.size() != 1u)
        return false;
    const std::string out_proj_name = gn_consumers[0];
    const auto *out_node = graph.getNode(out_proj_name);
    const auto *out_stage = out_node ? dynamic_cast<const GEMMStage *>(out_node->stage.get()) : nullptr;
    if (!out_stage)
        return false;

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
        cp.seq_len != p.m || cp.request_count != 1 || cp.channels != p.n_qkv ||
        cp.input != p.output_qkv || !cp.output || !cp.weight || !cp.conv_state ||
        dynamic_cast<const CPUShortConvolution *>(cp.kernel) == nullptr ||
        rp.seq_len != p.m || rp.request_count != 1 || rp.n_heads != p.n_a ||
        rp.n_k_heads <= 0 || rp.Q != cp.output || rp.K != cp.output || rp.V != cp.output ||
        rp.alpha != p.output_a || rp.beta != p.output_b || !rp.A_log || !rp.dt_bias ||
        !rp.output || !rp.recurrence_state ||
        dynamic_cast<const CPUGatedDeltaNet *>(rp.kernel) == nullptr ||
        gn.seq_len != p.m || gn.feature_dim != p.n_z || gn.input != rp.output ||
        gn.output != rp.output || gn.gate != p.output_z || !gn.gamma ||
        op.m != p.m || op.k != p.n_z || op.A != gn.output || !op.B || !op.C ||
        op.bias || op.bias_tensor || op.alpha != 1.0f || op.beta != 0.0f ||
        op.needs_allreduce || !op.prepared_store || !op.prepared_ref)
        return false;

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
                return false;
            read_name = dep;
        }
    }
    if (read_name.empty())
        return false;

    CPUGroupedHCRegion hc_region{};
    if (!discoverCPUGroupedHCRegion(graph, read_name, previousInputBoundary, p.m, hc_region))
        return false;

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

    ContractedVerifierMeta meta;
    meta.absorb(graph, member_names, p.m);

    auto replacement = std::make_unique<RetainedCPUGroupedVerifierGDNStage>(
        hc_region, CPUVerifierGDNDecl{p.m, p, cp, rp, gn, op}, std::move(meta), tpCtx);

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
    return true;
}

bool lowerRetainedCPUGroupedVerifierQSA(ComputeGraph &graph,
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
    const std::string snapshot_name = layerPrefix + "qsa_snapshot_prior";
    const std::string kv_append_name = layerPrefix + "kv_append";
    const std::string key_proj_name = layerPrefix + "qsa_key_proj";
    const std::string query_proj_name = layerPrefix + "qsa_query_proj";
    const std::string retain_name = layerPrefix + "qsa_retain_candidates";
    const std::string indexer_name = layerPrefix + "qsa_indexer";
    const std::string attn_name = layerPrefix + "attention";
    const std::string commit_name = layerPrefix + "qsa_commit_partial";
    const std::string gate_name = layerPrefix + "attn_output_gate";
    const std::string wo_name = layerPrefix + "wo_proj";

    const auto *qkv_node = graph.getNode(qkv_name);
    const auto *split_node = graph.getNode(split_name);
    const auto *rope_node = graph.getNode(rope_name);
    const auto *replay_node = graph.getNode(replay_name);
    const auto *snapshot_node = graph.getNode(snapshot_name);
    const auto *kva_node = graph.getNode(kv_append_name);
    const auto *key_node = graph.getNode(key_proj_name);
    const auto *query_node = graph.getNode(query_proj_name);
    const auto *retain_node = graph.getNode(retain_name);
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
    const auto *snapshot_stage = snapshot_node ? dynamic_cast<const QwenSparseAttentionStage *>(snapshot_node->stage.get()) : nullptr;
    const auto *kva_stage = kva_node ? dynamic_cast<const KVCacheAppendStage *>(kva_node->stage.get()) : nullptr;
    const auto *key_stage = key_node ? dynamic_cast<const GEMMStage *>(key_node->stage.get()) : nullptr;
    const auto *query_stage = query_node ? dynamic_cast<const GEMMStage *>(query_node->stage.get()) : nullptr;
    const auto *retain_stage = retain_node ? dynamic_cast<const QwenSparseAttentionStage *>(retain_node->stage.get()) : nullptr;
    const auto *q_norm_stage = q_norm_node ? dynamic_cast<const QKNormStage *>(q_norm_node->stage.get()) : nullptr;
    const auto *k_norm_stage = k_norm_node ? dynamic_cast<const QKNormStage *>(k_norm_node->stage.get()) : nullptr;
    const auto *idx_stage = idx_node ? dynamic_cast<const QwenSparseAttentionStage *>(idx_node->stage.get()) : nullptr;
    const auto *attn_stage = attn_node ? dynamic_cast<const QwenSparseAttentionStage *>(attn_node->stage.get()) : nullptr;
    const auto *commit_stage = commit_node ? dynamic_cast<const QwenSparseAttentionStage *>(commit_node->stage.get()) : nullptr;
    const auto *gate_stage = gate_node ? dynamic_cast<const AttentionOutputGateStage *>(gate_node->stage.get()) : nullptr;
    const auto *wo_stage = wo_node ? dynamic_cast<const GEMMStage *>(wo_node->stage.get()) : nullptr;

    if (!qkv_stage || !split_stage || !rope_stage || !replay_stage || !kva_stage ||
        !key_stage || !idx_stage || !attn_stage || !gate_stage || !wo_stage)
        return false;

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

    if (!qkv.device_id.is_cpu() || qkv.m < 2 || qkv.m > kMaxVerifierRows || qkv.k <= 0 ||
        qkv.projection_set != AttentionProjectionSet::QueryKeyValue ||
        qkv.bias_q || qkv.bias_k || qkv.bias_v ||
        !qkv.prepared_store || !qkv.prepared_ref_q || !qkv.prepared_ref_k || !qkv.prepared_ref_v ||
        !qkv.input || !qkv.input_buffer_id ||
        sp.seq_len != qkv.m || sp.head_dim <= 0 || sp.n_heads <= 0 ||
        rp.Q_out || rp.K_out || rp.operand_set != RoPEOperandSet::QueryAndOptionalKey ||
        !prep_op || rprep.rowCapacity != qkv.m ||
        !kva.kv_cache || kva.num_tokens != qkv.m || kva.batch_size != 1 ||
        (kva.append_semantics != KVCacheAppendSemantics::Standard &&
         kva.append_semantics != KVCacheAppendSemantics::DecodeEquivalentVerifier) ||
        kva.kv_rotation != nullptr || kva.V_dequant_out != nullptr ||
        kp.m != qkv.m || kp.k != qkv.k || kp.A != qkv.input || kp.bias || kp.bias_tensor ||
        !kp.prepared_store || !kp.prepared_ref ||
        !idx_op || !sel_op || attnp.rowCapacity != qkv.m || sel_op->gate.has_value() ||
        gp.seq_len != qkv.m || gp.input != sel_op->output.tensor || gp.output != sel_op->output.tensor ||
        wp.m != qkv.m || wp.k != gp.feature_dim || wp.A != gp.output ||
        wp.bias || wp.bias_tensor || wp.alpha != 1.0f || wp.beta != 0.0f ||
        wp.needs_allreduce || !wp.prepared_store || !wp.prepared_ref)
        return false;

    if (query_stage)
    {
        const auto &qp = query_stage->getParams();
        if (qp.m != qkv.m || qp.k != qkv.k || qp.A != qkv.input || qp.bias || qp.bias_tensor ||
            !qp.prepared_store || !qp.prepared_ref)
            return false;
    }
    if (snapshot_stage &&
        !std::holds_alternative<QwenSparseAttentionStage::SnapshotPrior>(snapshot_stage->getParams().operation))
        return false;
    if (retain_stage &&
        !std::holds_alternative<QwenSparseAttentionStage::RetainCandidates>(retain_stage->getParams().operation))
        return false;
    if (commit_stage &&
        !std::holds_alternative<QwenSparseAttentionStage::CommitPartial>(commit_stage->getParams().operation))
        return false;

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
                return false;
            read_name = dep;
        }
    }
    if (read_name.empty())
        return false;

    CPUGroupedHCRegion hc_region{};
    if (!discoverCPUGroupedHCRegion(graph, read_name, previousInputBoundary, qkv.m, hc_region))
        return false;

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
    if (snapshot_stage)
        member_names.push_back(snapshot_name);
    member_names.push_back(kv_append_name);
    member_names.push_back(key_proj_name);
    if (query_stage)
        member_names.push_back(query_proj_name);
    if (retain_stage)
        member_names.push_back(retain_name);
    member_names.push_back(indexer_name);
    member_names.push_back(attn_name);
    if (commit_stage)
        member_names.push_back(commit_name);
    member_names.push_back(gate_name);
    member_names.push_back(wo_name);

    ContractedVerifierMeta meta;
    meta.absorb(graph, member_names, qkv.m);

    CPUVerifierQSADecl decl{
        .row_capacity = qkv.m,
        .qkv = qkv,
        .split = sp,
        .q_norm = q_norm_stage ? std::optional{q_norm_stage->getParams()} : std::nullopt,
        .k_norm = k_norm_stage ? std::optional{k_norm_stage->getParams()} : std::nullopt,
        .rope = rp,
        .replay_stage = rprep,
        .snapshot_stage = snapshot_stage ? std::optional{snapshot_stage->getParams()} : std::nullopt,
        .kv_append = kva,
        .key_proj = kp,
        .query_proj = query_stage ? std::optional{query_stage->getParams()} : std::nullopt,
        .retain_stage = retain_stage ? std::optional{retain_stage->getParams()} : std::nullopt,
        .indexer_stage = idxp,
        .attn_stage = attnp,
        .commit_stage = commit_stage ? std::optional{commit_stage->getParams()} : std::nullopt,
        .gate = gp,
        .wo = wp,
    };

    auto replacement = std::make_unique<RetainedCPUGroupedVerifierQSAStage>(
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
    return true;
}

bool lowerRetainedCPUGroupedVerifierFFN(ComputeGraph &graph,
                                        const std::string &layerPrefix,
                                        const std::string &previousAttentionBoundary,
                                        ITPContext *tpCtx)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string router_name = layerPrefix + "moe_routing";
    const std::string shared_name = layerPrefix + "shared_expert_ffn";
    const std::string routed_name = layerPrefix + "moe_expert_ffn";
    const std::string gate_name = layerPrefix + "shared_expert_gate";

    const auto *router_node = graph.getNode(router_name);
    const auto *shared_node = graph.getNode(shared_name);
    const auto *router_stage = router_node ? dynamic_cast<const MoERoutingStage *>(router_node->stage.get()) : nullptr;
    const auto *shared_stage = shared_node ? dynamic_cast<const SharedExpertFFNStage *>(shared_node->stage.get()) : nullptr;
    if (!router_stage || !shared_stage)
        return false;

    const auto &rt = router_stage->declaration();
    const auto &sh = shared_stage->declaration();
    if (!rt.device_id.is_cpu() || rt.seq_len < 2 || rt.seq_len > kMaxVerifierRows || rt.d_model <= 0 ||
        rt.num_experts <= 0 || rt.top_k <= 0 || rt.top_k > kDeviceMoEMaxTopK ||
        rt.owned_rows.has_value() ||
        rt.scoring_function != MoERouterScoringPolicy::Function::Softmax ||
        !rt.input || !rt.gate_weights || !rt.output_indices || !rt.output_weights ||
        sh.device_id != rt.device_id || sh.seq_len != rt.seq_len || sh.d_model != rt.d_model ||
        sh.input != rt.input ||
        !sh.prepared_store || !sh.prepared_ref_gate || !sh.prepared_ref_up || !sh.prepared_ref_down ||
        !sh.output)
        return false;

    const TensorType gate_type = rt.gate_weights->native_type();
    if (gate_type != TensorType::FP32 && gate_type != TensorType::FP16 && gate_type != TensorType::BF16)
        return false;

    std::string read_name;
    for (const auto &dep : router_node->dependencies)
    {
        const auto *node = graph.getNode(dep);
        const auto *prim = node ? dynamic_cast<const Primitive *>(node->stage.get()) : nullptr;
        const auto *read = prim ? std::get_if<Primitive::ResidualRead>(&prim->getParams().operation) : nullptr;
        if (read && read->output.tensor == rt.input && read->output.byteOffset == 0)
        {
            if (!read_name.empty())
                return false;
            read_name = dep;
        }
    }
    if (read_name.empty())
        return false;

    for (const auto &dep : shared_node->dependencies)
        if (dep != read_name && dep != router_name)
            return false;

    CPUGroupedHCRegion hc_region{};
    if (!discoverCPUGroupedHCRegion(graph, read_name, previousAttentionBoundary, rt.seq_len, hc_region))
        return false;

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
        const bool common_routed_ok =
            rp.device_id == rt.device_id && rp.seq_len == rt.seq_len && rp.d_model == rt.d_model &&
            rp.num_experts == rt.num_experts && rp.top_k == rt.top_k &&
            rp.input == rt.input && rp.output != nullptr &&
            rp.canonical_route_contributions == nullptr &&
            (rp.local_expert_count == -1 || rp.local_expert_count == rt.num_experts) &&
            rp.expert_mask.empty() && rp.replica_set.num_replicated == 0;
        const bool all_experts_local_native =
            common_routed_ok &&
            rp.prepared_gate_gemm.size() == static_cast<size_t>(rt.num_experts) &&
            rp.prepared_up_gemm.size() == static_cast<size_t>(rt.num_experts) &&
            rp.prepared_down_gemm.size() == static_cast<size_t>(rt.num_experts) &&
            std::all_of(rp.prepared_gate_gemm.begin(), rp.prepared_gate_gemm.end(),
                [](ITensorGemm *e) { return dynamic_cast<CPUNativeQuantisedGemmKernel *>(e) != nullptr; }) &&
            std::all_of(rp.prepared_up_gemm.begin(), rp.prepared_up_gemm.end(),
                [](ITensorGemm *e) { return dynamic_cast<CPUNativeQuantisedGemmKernel *>(e) != nullptr; }) &&
            std::all_of(rp.prepared_down_gemm.begin(), rp.prepared_down_gemm.end(),
                [](ITensorGemm *e) { return dynamic_cast<CPUNativeQuantisedGemmKernel *>(e) != nullptr; });
        const bool ssd_routed_local_native =
            common_routed_ok &&
            cpu::qwen4exp_moe::isSSDRoutedLayerNativeQuantised(rp.cpu_expert_storage_cache.get(), rp.layer_idx);
        const bool gate_ok =
            gp.device_id == rt.device_id && gp.seq_len == rt.seq_len && gp.d_model == rt.d_model &&
            gp.execution_role == SharedExpertGateStage::ExecutionRole::ReplicatedOwner &&
            gp.input == rt.input && gp.gate_inp != nullptr &&
            gp.shared_output == sh.output && gp.routed_residual == rp.output &&
            gp.combined_output != nullptr;

        if (routed_deps_ok && gate_deps_ok && (all_experts_local_native || ssd_routed_local_native) && gate_ok)
        {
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

    ContractedVerifierMeta meta;
    meta.absorb(graph, member_names, rt.seq_len);
    meta.workspace_reqs.cpu_router_q8_storage = std::make_shared<const CPURouterQ8StorageLayout>(
        CPURouterQ8StorageLayout::declare(std::max(1, rt.seq_len), rt.d_model, rt.device_id));

    auto replacement = std::make_unique<RetainedCPUGroupedVerifierFFNStage>(
        hc_region,
        CPUVerifierFFNDecl{rt.seq_len, rt, sh, std::move(routed_params), std::move(gate_params)},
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
    return true;
}

namespace
{
    /**
     * @brief Participant-local CPU CollectiveTeam stage for PLE key/value/key_norm/gate (`1 <= M <= 16`).
     *
     * TP-shards the replicated `ple_key [4*H, H]` and `ple_value [H, H]` projections across ranks
     * via in-team `ShmemSpin` `allgatherFloats` (halving 42 MB -> 21 MB BF16 DRAM traffic on TP=2),
     * then executes `BranchRMSNorm` and `PLEGate` in-team with 0-ULP bit-exact parity.
     */
    class RetainedCPUPLEGateStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        struct Decl
        {
            int row_capacity = 0;
            Qwen4ExpStageRows rows{};
            GEMMStage::Params key_params;
            GEMMStage::Params value_params;
            Qwen4ExpPrimitiveStage::BranchRMSNorm key_norm_op;
            Qwen4ExpPrimitiveStage::PLEGate gate_op;
        };

        RetainedCPUPLEGateStage(Decl decl, ContractedVerifierMeta meta, ITPContext *tp_ctx)
            : IComputeStage(decl.key_params.device_id),
              decl_(std::move(decl)),
              meta_(std::move(meta)),
              tp_ctx_(tp_ctx),
              ple_kernels_(llaminar::v2::kernels::KernelFactory::createQwen4Exp(decl_.key_params.device_id))
        {
            key_proj_.bindFromGEMMParams(decl_.key_params);
            val_proj_.bindFromGEMMParams(decl_.value_params);
            const size_t M = static_cast<size_t>(decl_.row_capacity);
            const int k = decl_.key_params.k;
            if (key_proj_.isSingleQ8Native() || val_proj_.isSingleQ8Native())
                emb_q8_.resize(M * static_cast<size_t>((k + 31) / 32));
            rounded_a_rows_.resize(M * static_cast<size_t>(k));

            if (tp_ctx_ && tp_ctx_->hasFastInTeamShmemAllgather())
            {
                tp_degree_ = tp_ctx_->degree();
                tp_rank_ = tp_ctx_->myIndex();
                const int key_n = key_proj_.n;
                const int val_n = val_proj_.n;
                const bool key_shardable =
                    (key_n % tp_degree_) == 0 &&
                    (!key_proj_.isSingleQ8Native() || ((key_n / tp_degree_) % 64) == 0);
                const bool val_shardable =
                    (val_n % tp_degree_) == 0 &&
                    (!val_proj_.isSingleQ8Native() || ((val_n / tp_degree_) % 64) == 0);
                if (key_shardable && val_shardable)
                {
                    tp_sharded_ = true;
                    local_key_n_ = key_n / tp_degree_;
                    local_val_n_ = val_n / tp_degree_;
                    local_kv_buf_.resize(M * static_cast<size_t>(local_key_n_ + local_val_n_));
                    gathered_kv_buf_.resize(M * static_cast<size_t>(key_n + val_n));
                }
            }
        }

        ComputeStageType type() const override { return ComputeStageType::MODEL_COMPUTE; }
        const char *stageTypeName() const override { return "QWEN4EXP_PLE_GATE"; }
        std::string name() const override { return "retained_cpu_ple_gate_megakernel"; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
        StageBufferContract bufferContract() const override { return meta_.contract; }
        StageBufferRequirements getBufferRequirements() const override { return meta_.buffer_reqs; }
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addOutput("ple_gated", decl_.gate_op.gated.tensor, decl_.row_capacity, 4 * decl_.gate_op.hidden);
            return info;
        }
        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override { return meta_.workspace_reqs; }
        void bindWorkspace(DeviceWorkspaceManager *ws) override { workspace_ = ws; team_resolved_valid_ = false; }
        void unbindWorkspace() override { workspace_ = nullptr; team_resolved_valid_ = false; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override { return CPURetainedTeamMode::CollectiveTeam; }

        void prepareForRetainedTeam(IDeviceContext *) override
        {
            const int live = resolveLiveRowsHost(decl_.rows, device());
            const ISALevel cur_isa = activeISALevel();
            auto &r = resolved_;
            r.live_rows = live;
            r.isa = cur_isa;
            if (team_resolved_valid_ && r.cached_isa == cur_isa)
            {
                team_ok_.store(true, std::memory_order_relaxed);
                return;
            }
            r.cached_isa = cur_isa;
            r.emb_tensor = dynamic_cast<const TensorBase *>(decl_.key_params.A);
            r.emb_ptr = r.emb_tensor->data();
            r.key_c_tensor = dynamic_cast<TensorBase *>(decl_.key_params.C);
            r.key_dst = r.key_c_tensor->mutable_data();
            r.val_c_tensor = dynamic_cast<TensorBase *>(decl_.value_params.C);
            r.val_dst = r.val_c_tensor->mutable_data();
            r.key_norm_in = bindingConstFloatPtr(decl_.key_norm_op.input);
            r.key_norm_gain = decl_.key_norm_op.gain.tensor->data();
            r.key_norm_out = bindingFloatPtr(decl_.key_norm_op.output);
            r.gate_norm_key = bindingConstFloatPtr(decl_.gate_op.normalizedKey);
            r.gate_norm_query = bindingConstFloatPtr(decl_.gate_op.normalizedQuery);
            r.gate_val = bindingConstFloatPtr(decl_.gate_op.value);
            r.gate_out = bindingFloatPtr(decl_.gate_op.gated);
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
            const auto &r = resolved_;
            const int live = r.live_rows;
            if (live <= 0)
                return true;
            auto &ok = team_ok_;
            if (!already_in_team)
                ok.store(true, std::memory_order_relaxed);

            auto project_slice_fp = [&](const CPUVerifierProjHandle &proj,
                                        int col_begin, int col_count,
                                        float *dst, int dst_stride, int dst_col_off) -> bool {
                if (!proj.transpose_b || !proj.fp_weight_data ||
                    !(proj.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                      proj.fp_operand_precision == FloatingActivationOperandPrecision::FP32))
                    return false;
                const int K = proj.k;
                if (proj.fp_weight_type == TensorType::BF16)
                {
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (r.isa >= ISALevel::AVX512 && (K % 256) == 0 && (col_count % 4) == 0)
                    {
                        const int n_quads = col_count / 4;
#pragma omp for schedule(static) nowait
                        for (int q = 0; q < n_quads; ++q)
                        {
                            const int col = col_begin + q * 4;
                            const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                            if (q + 1 < n_quads)
                            {
                                const auto *nw = static_cast<const uint16_t *>(proj.fp_weight_data) +
                                                 static_cast<size_t>(col + 4) * static_cast<size_t>(K);
                                for (int r_pf = 0; r_pf < 4; ++r_pf)
                                {
                                    const char *rp = reinterpret_cast<const char *>(nw + static_cast<size_t>(r_pf) * static_cast<size_t>(K));
                                    _mm_prefetch(rp + 0, _MM_HINT_T0);
                                    _mm_prefetch(rp + 128, _MM_HINT_T0);
                                    _mm_prefetch(rp + 256, _MM_HINT_T0);
                                    _mm_prefetch(rp + 384, _MM_HINT_T0);
                                }
                            }
                            int row = 0;
                            for (; row + 4 <= live; row += 4)
                            {
                                alignas(64) float out44[4][4];
                                gemm::dot_gpu_aligned_expert_4x4_avx512<TensorType::BF16, false, false>(
                                    r.emb_ptr + static_cast<size_t>(row) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, out44);
                                for (int rr = 0; rr < 4; ++rr)
                                    std::memcpy(dst + static_cast<size_t>(row + rr) * static_cast<size_t>(dst_stride) + dst_col_off + q * 4,
                                                out44[rr], 4u * sizeof(float));
                            }
                            for (; row < live; ++row)
                            {
                                float out4[4];
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::BF16, false, false>(
                                    r.emb_ptr + static_cast<size_t>(row) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, out4);
                                std::memcpy(dst + static_cast<size_t>(row) * static_cast<size_t>(dst_stride) + dst_col_off + q * 4,
                                            out4, 4u * sizeof(float));
                            }
                        }
                        return true;
                    }
#endif
#if defined(__AVX2__)
                    if (r.isa == ISALevel::AVX2 && (K % 256) == 0 && (col_count % 4) == 0)
                    {
                        if (live == 1)
                        {
                            const int n_quads = col_count / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int col = col_begin + q * 4;
                                float out4[4];
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::BF16, false, false>(
                                    r.emb_ptr, proj.fp_weight_data,
                                    static_cast<size_t>(col) * static_cast<size_t>(K), K, out4);
                                std::memcpy(dst + dst_col_off + q * 4, out4, 4u * sizeof(float));
                            }
                        }
                        else
                        {
                            const int n_pairs = col_count / 2;
#pragma omp for schedule(static) nowait
                            for (int p = 0; p < n_pairs; ++p)
                            {
                                const int col = col_begin + p * 2;
                                const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                                auto run_r = [&]<int R>(int r0) {
                                    float out[R][2];
                                    gemm::dot_gpu_aligned_expert_rx2_avx2<TensorType::BF16, R, false, false>(
                                        r.emb_ptr + static_cast<size_t>(r0) * static_cast<size_t>(K),
                                        proj.fp_weight_data, w_off, K, out);
                                    for (int rr = 0; rr < R; ++rr)
                                    {
                                        dst[static_cast<size_t>(r0 + rr) * static_cast<size_t>(dst_stride) + dst_col_off + p * 2 + 0] = out[rr][0];
                                        dst[static_cast<size_t>(r0 + rr) * static_cast<size_t>(dst_stride) + dst_col_off + p * 2 + 1] = out[rr][1];
                                    }
                                };
                                int row = 0;
                                for (; row + 4 <= live; row += 4) run_r.template operator()<4>(row);
                                if (row + 3 <= live) { run_r.template operator()<3>(row); row += 3; }
                                if (row + 2 <= live) { run_r.template operator()<2>(row); row += 2; }
                                if (row < live) run_r.template operator()<1>(row);
                            }
                        }
                        return true;
                    }
#endif
#pragma omp for schedule(static) nowait
                    for (int i = 0; i < col_count; ++i)
                    {
                        const int col = col_begin + i;
                        const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                        for (int row = 0; row < live; ++row)
                        {
                            dst[static_cast<size_t>(row) * static_cast<size_t>(dst_stride) + dst_col_off + i] =
                                gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                                    r.emb_ptr + static_cast<size_t>(row) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, r.isa);
                        }
                    }
                    return true;
                }
                if (proj.fp_weight_type == TensorType::FP16)
                {
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (r.isa >= ISALevel::AVX512 && (K % 256) == 0 && (col_count % 4) == 0)
                    {
                        const int n_quads = col_count / 4;
#pragma omp for schedule(static) nowait
                        for (int q = 0; q < n_quads; ++q)
                        {
                            const int col = col_begin + q * 4;
                            const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                            if (q + 1 < n_quads)
                            {
                                const auto *nw = static_cast<const uint16_t *>(proj.fp_weight_data) +
                                                 static_cast<size_t>(col + 4) * static_cast<size_t>(K);
                                for (int r_pf = 0; r_pf < 4; ++r_pf)
                                {
                                    const char *rp = reinterpret_cast<const char *>(nw + static_cast<size_t>(r_pf) * static_cast<size_t>(K));
                                    _mm_prefetch(rp + 0, _MM_HINT_T0);
                                    _mm_prefetch(rp + 128, _MM_HINT_T0);
                                    _mm_prefetch(rp + 256, _MM_HINT_T0);
                                    _mm_prefetch(rp + 384, _MM_HINT_T0);
                                }
                            }
                            int row = 0;
                            for (; row + 4 <= live; row += 4)
                            {
                                alignas(64) float out44[4][4];
                                gemm::dot_gpu_aligned_expert_4x4_avx512<TensorType::FP16, false, false>(
                                    r.emb_ptr + static_cast<size_t>(row) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, out44);
                                for (int rr = 0; rr < 4; ++rr)
                                    std::memcpy(dst + static_cast<size_t>(row + rr) * static_cast<size_t>(dst_stride) + dst_col_off + q * 4,
                                                out44[rr], 4u * sizeof(float));
                            }
                            for (; row < live; ++row)
                            {
                                float out4[4];
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::FP16, false, false>(
                                    r.emb_ptr + static_cast<size_t>(row) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, out4);
                                std::memcpy(dst + static_cast<size_t>(row) * static_cast<size_t>(dst_stride) + dst_col_off + q * 4,
                                            out4, 4u * sizeof(float));
                            }
                        }
                        return true;
                    }
#endif
#if defined(__AVX2__)
                    if (r.isa == ISALevel::AVX2 && (K % 256) == 0 && (col_count % 4) == 0)
                    {
                        if (live == 1)
                        {
                            const int n_quads = col_count / 4;
#pragma omp for schedule(static) nowait
                            for (int q = 0; q < n_quads; ++q)
                            {
                                const int col = col_begin + q * 4;
                                float out4[4];
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::FP16, false, false>(
                                    r.emb_ptr, proj.fp_weight_data,
                                    static_cast<size_t>(col) * static_cast<size_t>(K), K, out4);
                                std::memcpy(dst + dst_col_off + q * 4, out4, 4u * sizeof(float));
                            }
                        }
                        else
                        {
                            const int n_pairs = col_count / 2;
#pragma omp for schedule(static) nowait
                            for (int p = 0; p < n_pairs; ++p)
                            {
                                const int col = col_begin + p * 2;
                                const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                                auto run_r = [&]<int R>(int r0) {
                                    float out[R][2];
                                    gemm::dot_gpu_aligned_expert_rx2_avx2<TensorType::FP16, R, false, false>(
                                        r.emb_ptr + static_cast<size_t>(r0) * static_cast<size_t>(K),
                                        proj.fp_weight_data, w_off, K, out);
                                    for (int rr = 0; rr < R; ++rr)
                                    {
                                        dst[static_cast<size_t>(r0 + rr) * static_cast<size_t>(dst_stride) + dst_col_off + p * 2 + 0] = out[rr][0];
                                        dst[static_cast<size_t>(r0 + rr) * static_cast<size_t>(dst_stride) + dst_col_off + p * 2 + 1] = out[rr][1];
                                    }
                                };
                                int row = 0;
                                for (; row + 4 <= live; row += 4) run_r.template operator()<4>(row);
                                if (row + 3 <= live) { run_r.template operator()<3>(row); row += 3; }
                                if (row + 2 <= live) { run_r.template operator()<2>(row); row += 2; }
                                if (row < live) run_r.template operator()<1>(row);
                            }
                        }
                        return true;
                    }
#endif
#pragma omp for schedule(static) nowait
                    for (int i = 0; i < col_count; ++i)
                    {
                        const int col = col_begin + i;
                        const size_t w_off = static_cast<size_t>(col) * static_cast<size_t>(K);
                        for (int row = 0; row < live; ++row)
                        {
                            dst[static_cast<size_t>(row) * static_cast<size_t>(dst_stride) + dst_col_off + i] =
                                gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16>(
                                    r.emb_ptr + static_cast<size_t>(row) * static_cast<size_t>(K),
                                    proj.fp_weight_data, w_off, K, r.isa);
                        }
                    }
                    return true;
                }
                if (proj.fp_weight_type == TensorType::FP32)
                {
                    const float *w = static_cast<const float *>(proj.fp_weight_data);
                    const bool fixed_tree = gemm::usesFixedTreeSkinnyFP32(proj.n, K, true);
#pragma omp for schedule(static) nowait
                    for (int i = 0; i < col_count; ++i)
                    {
                        const int col = col_begin + i;
                        const float *w_row = w + static_cast<size_t>(col) * static_cast<size_t>(K);
                        for (int row = 0; row < live; ++row)
                        {
                            const float *a_row = r.emb_ptr + static_cast<size_t>(row) * static_cast<size_t>(K);
                            dst[static_cast<size_t>(row) * static_cast<size_t>(dst_stride) + dst_col_off + i] =
                                fixed_tree ? gemm::dotFP32FixedTreeComplete(a_row, w_row, K, r.isa)
                                           : dotFP32SerialFMA(a_row, w_row, K);
                        }
                    }
                    return true;
                }
                return false;
            };

            auto project_slice_native = [&](const CPUVerifierProjHandle &proj,
                                            int col_begin, int col_count,
                                            float *dst, int dst_stride, int dst_col_off) {
                const auto &packed = proj.native_engine->packedWeights();
                const int bpr = packed.blocks_per_row;
                const Q8_1Block *row_ptrs[kMaxVerifierRows];
                for (int row = 0; row < live; ++row)
                    row_ptrs[row] = emb_q8_.data() + static_cast<size_t>(row) * static_cast<size_t>(bpr);
                const int workers = std::max(1, omp_get_num_threads());
                const auto &cache = CPUExecutionGeometry::local().cache;
                const int policy_n = proj.policy_n > 0 ? proj.policy_n : proj.n;
                const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
                    packed.preparedFootprint(), packed.codebook_id,
                    packed.numerical_policy, policy_n, packed.K, workers, cache);
                int kt = std::max(1, cfg.k_tiles);
                int bpt = (bpr + kt - 1) / kt;
                if (kt > 1 && kt == bpr && bpt == 1) { kt = 1; bpt = bpr; }
                const int chunk_begin = col_begin / 64;
                const int n_chunks = col_count / 64;
#if LLAMINAR_COMPILED_WITH_AMX
                cpu::native_quantised::codebook_panels_amx::AMXWorkerRegionGuard gv_ple_amx_guard;
#endif
#pragma omp for schedule(static) nowait
                for (int ci = 0; ci < n_chunks; ++ci)
                {
                    alignas(64) float out_buf[kMaxVerifierRows][64];
                    CPUNativeQuantisedGemmKernel::project_multi_row_chunk_ordered(
                        packed, row_ptrs, live, out_buf, chunk_begin + ci, 64, kt, bpt, r.isa);
                    for (int row = 0; row < live; ++row)
                        std::memcpy(dst + static_cast<size_t>(row) * static_cast<size_t>(dst_stride) +
                                        dst_col_off + ci * 64,
                                    out_buf[row], 64u * sizeof(float));
                }
            };

            auto run_team = [&]() {
                cpu::RetainedTeamBarrierScope bar_scope(this);
                if (tp_sharded_)
                {
                    const int key_begin = tp_rank_ * local_key_n_;
                    const int val_begin = tp_rank_ * local_val_n_;
                    const int local_stride = local_key_n_ + local_val_n_;
                    const bool key_native = key_proj_.isSingleQ8Native();
                    const bool val_native = val_proj_.isSingleQ8Native();
                    if (key_native || val_native)
                    {
                        const auto pol = key_native
                            ? key_proj_.native_engine->packedWeights().numerical_policy
                            : val_proj_.native_engine->packedWeights().numerical_policy;
                        quantizeRowsToQ8InTeam(r.emb_ptr, emb_q8_.data(), live, key_proj_.k, pol);
                    }
                    bool key_ok = false, val_ok = false;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    const bool fused_bf16_m1 =
                        (live == 1) && !key_native && !val_native &&
                        r.isa >= ISALevel::AVX512 &&
                        key_proj_.transpose_b && val_proj_.transpose_b &&
                        key_proj_.fp_weight_data != nullptr && val_proj_.fp_weight_data != nullptr &&
                        key_proj_.fp_weight_type == TensorType::BF16 &&
                        val_proj_.fp_weight_type == TensorType::BF16 &&
                        key_proj_.k == val_proj_.k &&
                        (key_proj_.k % 256) == 0 && key_proj_.k <= 4096 &&
                        (local_key_n_ % 4) == 0 && (local_val_n_ % 4) == 0 &&
                        (key_proj_.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                         key_proj_.fp_operand_precision == FloatingActivationOperandPrecision::FP32) &&
                        (val_proj_.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                         val_proj_.fp_operand_precision == FloatingActivationOperandPrecision::FP32);
                    if (fused_bf16_m1)
                    {
                        const int K = key_proj_.k;
                        alignas(64) float local_emb[4096];
                        const int nt_p = std::max(1, omp_get_num_threads());
                        const int tid_p = omp_get_thread_num();
                        const int k_lines = K / 16;
                        const int start_l = (tid_p * k_lines) / nt_p;
                        for (int step = 0; step < k_lines; ++step)
                        {
                            int l = start_l + step;
                            if (l >= k_lines) l -= k_lines;
                            std::memcpy(local_emb + l * 16, r.emb_ptr + l * 16, 16u * sizeof(float));
                        }
                        const int key_quads = local_key_n_ / 4;
                        const int val_quads = local_val_n_ / 4;
                        const int total_quads = key_quads + val_quads;
#pragma omp for schedule(static) nowait
                        for (int q = 0; q < total_quads; ++q)
                        {
                            float out4[4];
                            if (q < key_quads)
                            {
                                const int col = key_begin + q * 4;
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::BF16, false, false>(
                                    local_emb, key_proj_.fp_weight_data,
                                    static_cast<size_t>(col) * static_cast<size_t>(K), K, out4);
                                std::memcpy(local_kv_buf_.data() + q * 4, out4, 4u * sizeof(float));
                            }
                            else
                            {
                                const int vq = q - key_quads;
                                const int col = val_begin + vq * 4;
                                gemm::dot_gpu_aligned_expert_1x4_avx512<TensorType::BF16, false, false>(
                                    local_emb, val_proj_.fp_weight_data,
                                    static_cast<size_t>(col) * static_cast<size_t>(K), K, out4);
                                std::memcpy(local_kv_buf_.data() + local_key_n_ + vq * 4, out4, 4u * sizeof(float));
                            }
                        }
                        key_ok = true;
                        val_ok = true;
                    }
                    else
#endif
#if defined(__AVX2__)
                    if ((live == 1) && !key_native && !val_native &&
                        r.isa == ISALevel::AVX2 &&
                        key_proj_.transpose_b && val_proj_.transpose_b &&
                        key_proj_.fp_weight_data != nullptr && val_proj_.fp_weight_data != nullptr &&
                        key_proj_.fp_weight_type == TensorType::BF16 &&
                        val_proj_.fp_weight_type == TensorType::BF16 &&
                        key_proj_.k == val_proj_.k &&
                        (key_proj_.k % 256) == 0 && key_proj_.k <= 4096 &&
                        (local_key_n_ % 4) == 0 && (local_val_n_ % 4) == 0 &&
                        (key_proj_.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                         key_proj_.fp_operand_precision == FloatingActivationOperandPrecision::FP32) &&
                        (val_proj_.fp_operand_precision == FloatingActivationOperandPrecision::Native ||
                         val_proj_.fp_operand_precision == FloatingActivationOperandPrecision::FP32))
                    {
                        const int K = key_proj_.k;
                        alignas(64) float local_emb[4096];
                        const int nt_p = std::max(1, omp_get_num_threads());
                        const int tid_p = omp_get_thread_num();
                        const int k_lines = K / 16;
                        const int start_l = (tid_p * k_lines) / nt_p;
                        for (int step = 0; step < k_lines; ++step)
                        {
                            int l = start_l + step;
                            if (l >= k_lines) l -= k_lines;
                            std::memcpy(local_emb + l * 16, r.emb_ptr + l * 16, 16u * sizeof(float));
                        }
                        const int key_quads = local_key_n_ / 4;
                        const int val_quads = local_val_n_ / 4;
                        const int total_quads = key_quads + val_quads;
#pragma omp for schedule(static) nowait
                        for (int q = 0; q < total_quads; ++q)
                        {
                            float out4[4];
                            if (q < key_quads)
                            {
                                const int col = key_begin + q * 4;
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::BF16, false, false>(
                                    local_emb, key_proj_.fp_weight_data,
                                    static_cast<size_t>(col) * static_cast<size_t>(K), K, out4);
                                std::memcpy(local_kv_buf_.data() + q * 4, out4, 4u * sizeof(float));
                            }
                            else
                            {
                                const int vq = q - key_quads;
                                const int col = val_begin + vq * 4;
                                gemm::dot_gpu_aligned_expert_1x4_avx2<TensorType::BF16, false, false>(
                                    local_emb, val_proj_.fp_weight_data,
                                    static_cast<size_t>(col) * static_cast<size_t>(K), K, out4);
                                std::memcpy(local_kv_buf_.data() + local_key_n_ + vq * 4, out4, 4u * sizeof(float));
                            }
                        }
                        key_ok = true;
                        val_ok = true;
                    }
                    else
#endif
                    {
                    if (key_native)
                    {
                        project_slice_native(key_proj_, key_begin, local_key_n_, local_kv_buf_.data(), local_stride, 0);
                        key_ok = true;
                    }
                    else
                    {
                        key_ok = project_slice_fp(key_proj_, key_begin, local_key_n_, local_kv_buf_.data(), local_stride, 0);
                    }
                    if (val_native)
                    {
                        if (key_native &&
                            val_proj_.native_engine->packedWeights().numerical_policy !=
                                key_proj_.native_engine->packedWeights().numerical_policy)
                        {
                            cpu::retainedTeamBarrier();
                            quantizeRowsToQ8InTeam(r.emb_ptr, emb_q8_.data(), live, val_proj_.k,
                                                   val_proj_.native_engine->packedWeights().numerical_policy);
                        }
                        project_slice_native(val_proj_, val_begin, local_val_n_, local_kv_buf_.data(), local_stride, local_key_n_);
                        val_ok = true;
                    }
                    else
                    {
                        val_ok = project_slice_fp(val_proj_, val_begin, local_val_n_, local_kv_buf_.data(), local_stride, local_key_n_);
                    }
                    }
                    cpu::retainedTeamBarrier();
                    if (!key_ok || !val_ok)
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                    else if (!tp_ctx_->allgatherFloats(
                                 local_kv_buf_.data(), gathered_kv_buf_.data(),
                                 static_cast<size_t>(live * local_stride)))
                    {
                        ok.store(false, std::memory_order_relaxed);
                    }
                    else
                    {
                        // Scatter gathered TP slices into contiguous [live, key_n] and [live, val_n]
                        // in 256-float (1 KiB) blocks across all workers (40..80 tasks instead of 2!).
                        constexpr int kScatterChunk = 256;
                        const int key_chunks = (local_key_n_ + kScatterChunk - 1) / kScatterChunk;
                        const int val_chunks = (local_val_n_ + kScatterChunk - 1) / kScatterChunk;
                        const int chunks_per_slice = key_chunks + val_chunks;
                        const int total_tasks = live * tp_degree_ * chunks_per_slice;
#pragma omp for schedule(static) nowait
                        for (int task = 0; task < total_tasks; ++task)
                        {
                            const int s = task / chunks_per_slice;
                            const int c = task % chunks_per_slice;
                            const int row = s / tp_degree_;
                            const int rk = s % tp_degree_;
                            const float *src = gathered_kv_buf_.data() +
                                static_cast<size_t>(rk * live + row) * static_cast<size_t>(local_stride);
                            if (c < key_chunks)
                            {
                                const int off = c * kScatterChunk;
                                const int cnt = std::min(kScatterChunk, local_key_n_ - off);
                                std::memcpy(
                                    r.key_dst + static_cast<size_t>(row) * static_cast<size_t>(key_proj_.n) +
                                        static_cast<size_t>(rk * local_key_n_ + off),
                                    src + off, static_cast<size_t>(cnt) * sizeof(float));
                            }
                            else
                            {
                                const int off = (c - key_chunks) * kScatterChunk;
                                const int cnt = std::min(kScatterChunk, local_val_n_ - off);
                                std::memcpy(
                                    r.val_dst + static_cast<size_t>(row) * static_cast<size_t>(val_proj_.n) +
                                        static_cast<size_t>(rk * local_val_n_ + off),
                                    src + local_key_n_ + off, static_cast<size_t>(cnt) * sizeof(float));
                            }
                        }
                        cpu::retainedTeamBarrier();
                    }
                }
                else
                {
                    if (key_proj_.isSingleQ8Native() && val_proj_.isSingleQ8Native() &&
                        key_proj_.k == val_proj_.k &&
                        key_proj_.native_engine->packedWeights().numerical_policy ==
                            val_proj_.native_engine->packedWeights().numerical_policy)
                    {
                        quantizeRowsToQ8InTeam(r.emb_ptr, emb_q8_.data(), live, key_proj_.k,
                                               key_proj_.native_engine->packedWeights().numerical_policy);
                        MultiRowNativeDesc descs[2] = {
                            {.packed = &key_proj_.native_engine->packedWeights(),
                             .output = r.key_dst, .n = key_proj_.n, .policy_n = key_proj_.policy_n},
                            {.packed = &val_proj_.native_engine->packedWeights(),
                             .output = r.val_dst, .n = val_proj_.n, .policy_n = val_proj_.policy_n},
                        };
                        runMultiRowNativeBundleInTeam(emb_q8_.data(), live, descs, 2, r.isa);
                    }
                    else
                    {
                        if (key_proj_.isSingleQ8Native())
                        {
                            quantizeRowsToQ8InTeam(r.emb_ptr, emb_q8_.data(), live, key_proj_.k,
                                                   key_proj_.native_engine->packedWeights().numerical_policy);
                            MultiRowNativeDesc d{.packed = &key_proj_.native_engine->packedWeights(),
                                                 .output = r.key_dst, .n = key_proj_.n, .policy_n = key_proj_.policy_n};
                            runMultiRowNativeBundleInTeam(emb_q8_.data(), live, &d, 1, r.isa);
                        }
                        else if (!runMultiRowFloatGemvInTeam(r.emb_tensor, r.emb_ptr, live, key_proj_,
                                                              r.key_c_tensor, r.key_dst,
                                                              rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                        {
                            ok.store(false, std::memory_order_relaxed);
                        }
                        if (ok.load(std::memory_order_relaxed))
                        {
                            if (val_proj_.isSingleQ8Native())
                            {
                                quantizeRowsToQ8InTeam(r.emb_ptr, emb_q8_.data(), live, val_proj_.k,
                                                       val_proj_.native_engine->packedWeights().numerical_policy);
                                MultiRowNativeDesc d{.packed = &val_proj_.native_engine->packedWeights(),
                                                     .output = r.val_dst, .n = val_proj_.n, .policy_n = val_proj_.policy_n};
                                runMultiRowNativeBundleInTeam(emb_q8_.data(), live, &d, 1, r.isa);
                            }
                            else if (!runMultiRowFloatGemvInTeam(r.emb_tensor, r.emb_ptr, live, val_proj_,
                                                                  r.val_c_tensor, r.val_dst,
                                                                  rounded_a_rows_.data(), &float_status_, workspace_, r.isa))
                            {
                                ok.store(false, std::memory_order_relaxed);
                            }
                        }
                    }
                }

                // In-team BranchRMSNorm on ple_key [live, 4 * hidden].
                if (ok.load(std::memory_order_relaxed))
                {
                    const int hidden = decl_.key_norm_op.hidden;
                    const int vw = qwen4exp::cpu_detail::vectorWidth();
                    const int total_b = live * 4;
#pragma omp for schedule(static) nowait
                    for (int rb = 0; rb < total_b; ++rb)
                    {
                        const int row = rb >> 2;
                        const int b = rb & 3;
                        const size_t off = static_cast<size_t>(row) * static_cast<size_t>(4 * hidden) +
                                           static_cast<size_t>(b) * static_cast<size_t>(hidden);
                        qwen4exp::cpu_detail::normalizeBranch(
                            hidden, decl_.key_norm_op.epsilon,
                            r.key_norm_in + off, r.key_norm_gain + static_cast<size_t>(b) * static_cast<size_t>(hidden),
                            r.key_norm_out + off, vw);
                    }
                    cpu::retainedTeamBarrier();
                    // In-team PLEGate (uses OMP_WORKSHARE_REGION internally, 0-ULP bit-exact!).
                    ple_kernels_->pleGate(
                        qwen4exp::PLEGateArgs{
                            .extent = qwen4exp::RowExtent{live, nullptr},
                            .hidden = decl_.gate_op.hidden,
                            .normalizedKey = r.gate_norm_key,
                            .normalizedQuery = r.gate_norm_query,
                            .value = r.gate_val,
                            .gated = r.gate_out},
                        nullptr);
                }
            };
            OMP_LAYER_PARALLEL(run_team(););
            return ok.load(std::memory_order_relaxed);
        }

    private:
        struct Resolved
        {
            int live_rows = 0;
            ISALevel isa = ISALevel::Scalar;
            ISALevel cached_isa = ISALevel::Scalar;
            const TensorBase *emb_tensor = nullptr;
            const float *emb_ptr = nullptr;
            TensorBase *key_c_tensor = nullptr;
            float *key_dst = nullptr;
            TensorBase *val_c_tensor = nullptr;
            float *val_dst = nullptr;
            const float *key_norm_in = nullptr;
            const float *key_norm_gain = nullptr;
            float *key_norm_out = nullptr;
            const float *gate_norm_key = nullptr;
            const float *gate_norm_query = nullptr;
            const float *gate_val = nullptr;
            float *gate_out = nullptr;
        };

        Decl decl_;
        ContractedVerifierMeta meta_;
        ITPContext *tp_ctx_ = nullptr;
        std::unique_ptr<qwen4exp::IQwen4ExpKernels> ple_kernels_;
        CPUVerifierProjHandle key_proj_;
        CPUVerifierProjHandle val_proj_;
        bool tp_sharded_ = false;
        int tp_degree_ = 1;
        int tp_rank_ = 0;
        int local_key_n_ = 0;
        int local_val_n_ = 0;
        AlignedVector<float> local_kv_buf_;
        AlignedVector<float> gathered_kv_buf_;
        AlignedVector<Q8_1Block> emb_q8_;
        AlignedVector<float> rounded_a_rows_;
        Resolved resolved_{};
        bool team_resolved_valid_ = false;
        std::atomic<bool> team_ok_{true};
        float float_status_ = 1.0f;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };
} // namespace

bool lowerRetainedCPUPLEGate(ComputeGraph &graph,
                             const std::string &plePrefix,
                             ITPContext *tpCtx)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string key_name = plePrefix + "key";
    const std::string val_name = plePrefix + "value";
    const std::string key_norm_name = plePrefix + "key_norm";
    const std::string gate_name = plePrefix + "gate";

    const auto *key_node = graph.getNode(key_name);
    const auto *val_node = graph.getNode(val_name);
    const auto *kn_node = graph.getNode(key_norm_name);
    const auto *gate_node = graph.getNode(gate_name);
    const auto *key_stage = key_node ? dynamic_cast<const GEMMStage *>(key_node->stage.get()) : nullptr;
    const auto *val_stage = val_node ? dynamic_cast<const GEMMStage *>(val_node->stage.get()) : nullptr;
    const auto *kn_stage = kn_node ? dynamic_cast<const Primitive *>(kn_node->stage.get()) : nullptr;
    const auto *gate_stage = gate_node ? dynamic_cast<const Primitive *>(gate_node->stage.get()) : nullptr;
    if (!key_stage || !val_stage || !kn_stage || !gate_stage)
        return false;

    const auto &kp = key_stage->getParams();
    const auto &vp = val_stage->getParams();
    const auto *kn_op = std::get_if<Primitive::BranchRMSNorm>(&kn_stage->getParams().operation);
    const auto *gate_op = std::get_if<Primitive::PLEGate>(&gate_stage->getParams().operation);
    if (!kn_op || !gate_op)
        return false;
    if (!kp.device_id.is_cpu() || !vp.device_id.is_cpu() ||
        kp.m < 1 || kp.m > kMaxVerifierRows || vp.m != kp.m ||
        kp.k != vp.k || kp.A != vp.A || kp.n != 4 * gate_op->hidden || vp.n != gate_op->hidden ||
        kp.bias || kp.bias_tensor || vp.bias || vp.bias_tensor ||
        kp.alpha != 1.0f || kp.beta != 0.0f || vp.alpha != 1.0f || vp.beta != 0.0f ||
        !kp.prepared_store || !kp.prepared_ref || !vp.prepared_store || !vp.prepared_ref ||
        kn_stage->getParams().rows.capacity != kp.m ||
        gate_stage->getParams().rows.capacity != kp.m)
        return false;
    if (graph.directConsumersOf(key_name) != std::vector<std::string>{key_norm_name} ||
        graph.directConsumersOf(val_name) != std::vector<std::string>{gate_name} ||
        graph.directConsumersOf(key_norm_name) != std::vector<std::string>{gate_name})
        return false;

    const std::vector<std::string> member_names = {key_name, val_name, key_norm_name, gate_name};
    ContractedVerifierMeta meta;
    meta.absorb(graph, member_names, kp.m);

    auto replacement = std::make_unique<RetainedCPUPLEGateStage>(
        RetainedCPUPLEGateStage::Decl{
            .row_capacity = kp.m,
            .rows = gate_stage->getParams().rows,
            .key_params = kp,
            .value_params = vp,
            .key_norm_op = *kn_op,
            .gate_op = *gate_op},
        std::move(meta),
        tpCtx);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> members;
    members.reserve(member_names.size());
    for (const auto &m : member_names)
        members.push_back(composer.ref(m));

    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members),
        .terminal = composer.ref(gate_name),
        .replacement = std::move(replacement),
    });
    return true;
}

} // namespace llaminar2
