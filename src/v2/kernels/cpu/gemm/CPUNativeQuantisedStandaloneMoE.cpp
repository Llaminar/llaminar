/**
 * @file CPUNativeQuantisedStandaloneMoE.cpp
 * @brief Execute native one-token MoE expert phases on one fixed physical worker team.
 *
 * Admission binds original ordered dot entries and persistent route storage for
 * any admitted `(hidden, intermediate)` geometry divisible by the 64-column
 * NativeQuantised tile width across all 18 codebooks and all three runtime CPU
 * ISA levels (`AVX-512`, `AVX2`, and `Scalar`) via `activeISALevel()`. Keeping
 * the specialized tile bodies in this compilation unit gives the grouped
 * prefill/verifier paths independent compiler inlining and register budgets.
 */
#include "CPUNativeQuantisedGemmKernel.h"
#include "CPUNativeQuantisedGemv.h"
#include "../CPURetainedTeamBarrier.h"
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include "CPUNativeQuantisedQ5X86Kernels.h"
#include "CPUNativeQuantisedQ6Kernels.h"
#endif
#include "CPUNativeQuantisedScalarReference.h"
#include "CPUNativeQuantisedTileConfig.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"

namespace llaminar2::cpu::native_quantised
{
namespace
{
    /** @return Whether the runtime ISA executes the native AArch64 tiles (not the explicit scalar reference). */
    [[maybe_unused]] constexpr bool nativeNEONISA(ISALevel isa) noexcept
    {
        return isa == ISALevel::NEON || isa == ISALevel::NEONDotProd;
    }

    /**
     * @brief Evaluate one 64-column SwiGLU tile with the optional DeepSeek-V4 operand clamp.
     *
     * A positive @p swiglu_limit clamps tile-local operand copies by exact
     * min/max (device_swiglu_contract::clampOperands) before the unchanged
     * SwiGLU program, matching swiglu_quantize_activations_to_q8_1 byte for
     * byte; the published gate/up rows are never modified.
     */
    inline void computeSwiGLU64(const float *gate, const float *up, float *out, CPUProjectionNumericalPolicy policy,
                                float swiglu_limit) noexcept
    {
        alignas(64) float clamped_gate[64];
        alignas(64) float clamped_up[64];
        if (swiglu_limit > 0.0f)
        {
            for (int c = 0; c < 64; ++c)
            {
                clamped_gate[c] = gate[c];
                clamped_up[c] = up[c];
                device_swiglu_contract::clampOperands(clamped_gate[c], clamped_up[c], swiglu_limit);
            }
            gate = clamped_gate;
            up = clamped_up;
        }
        if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            primitives::compute_swiglu_gpu_aligned_expert_serial(gate, up, out, 64);
        else
            primitives::compute_swiglu_serial(gate, up, out, 64);
    }

    inline void quantize64ValuesToTwoQ8Blocks(
        const float *values,
        Q8_1Block *dst,
        CPUProjectionNumericalPolicy down_policy,
        ISALevel isa) noexcept
    {
        if (down_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                gpu_aligned_expert_q8::quantizeTwoBlocks(values, dst[0], dst[1]);
                return;
            }
#endif
            (void)isa;
            gpu_aligned_expert_q8::quantizeBlock(values, dst[0], 32);
            gpu_aligned_expert_q8::quantizeBlock(values + 32, dst[1], 32);
            return;
        }
        (void)isa;
        quantizeTwoActivationBlocks(values, dst[0], dst[1], down_policy);
    }

    /** @brief Fold an ordered K partial; callers' float spans need only float alignment. */
    inline void addOrdered64Floats(float *dst, const float *src, ISALevel isa) noexcept
    {
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (nativeNEONISA(isa))
        {
            CPUNativeNEONMoEChunk::foldOrdered64(dst, src);
            return;
        }
#endif
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            _mm512_storeu_ps(dst, addOrderedAVX512(_mm512_loadu_ps(dst), _mm512_loadu_ps(src)));
            _mm512_storeu_ps(dst + 16, addOrderedAVX512(_mm512_loadu_ps(dst + 16), _mm512_loadu_ps(src + 16)));
            _mm512_storeu_ps(dst + 32, addOrderedAVX512(_mm512_loadu_ps(dst + 32), _mm512_loadu_ps(src + 32)));
            _mm512_storeu_ps(dst + 48, addOrderedAVX512(_mm512_loadu_ps(dst + 48), _mm512_loadu_ps(src + 48)));
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            for (int seg = 0; seg < 8; ++seg)
            {
                const int off = seg * 8;
                _mm256_storeu_ps(dst + off, addOrderedAVX2(_mm256_loadu_ps(dst + off), _mm256_loadu_ps(src + off)));
            }
            return;
        }
#endif
        (void)isa;
        for (int c = 0; c < 64; ++c)
            dst[c] = device_fp32_contract::add(dst[c], src[c]);
    }

    /**
     * @brief Register-resident ordered fold of Gate and Up split-K partials (`[0 .. tail_parts]`).
     *
     * Keeps all 8 64-float accumulators (4 Gate + 4 Up ZMM registers) in registers across the
     * entire `tail_parts` reduction (eliminating 22 of 24 L1d round-trips per tile and doubling
     * add IPC by interleaving Gate and Up chains) while preserving strict ascending `0..tail_parts`
     * FP32 addition order (0-ULP bit-identical to repeated `addOrdered64Floats`).
     */
    inline void foldOrdered64FloatsPairRange(
        float *g_dst, const float *g_base,
        float *u_dst, const float *u_base,
        int tail_parts, ISALevel isa) noexcept
    {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            __m512 g0 = _mm512_loadu_ps(g_base + 0);
            __m512 g1 = _mm512_loadu_ps(g_base + 16);
            __m512 g2 = _mm512_loadu_ps(g_base + 32);
            __m512 g3 = _mm512_loadu_ps(g_base + 48);
            __m512 u0 = _mm512_loadu_ps(u_base + 0);
            __m512 u1 = _mm512_loadu_ps(u_base + 16);
            __m512 u2 = _mm512_loadu_ps(u_base + 32);
            __m512 u3 = _mm512_loadu_ps(u_base + 48);
            for (int p = 0; p < tail_parts; ++p)
            {
                const float *const gp = g_base + static_cast<size_t>(p + 1) * 64u;
                const float *const up = u_base + static_cast<size_t>(p + 1) * 64u;
                g0 = addOrderedAVX512(g0, _mm512_loadu_ps(gp + 0));
                u0 = addOrderedAVX512(u0, _mm512_loadu_ps(up + 0));
                g1 = addOrderedAVX512(g1, _mm512_loadu_ps(gp + 16));
                u1 = addOrderedAVX512(u1, _mm512_loadu_ps(up + 16));
                g2 = addOrderedAVX512(g2, _mm512_loadu_ps(gp + 32));
                u2 = addOrderedAVX512(u2, _mm512_loadu_ps(up + 32));
                g3 = addOrderedAVX512(g3, _mm512_loadu_ps(gp + 48));
                u3 = addOrderedAVX512(u3, _mm512_loadu_ps(up + 48));
            }
            _mm512_store_ps(g_dst + 0, g0);
            _mm512_store_ps(g_dst + 16, g1);
            _mm512_store_ps(g_dst + 32, g2);
            _mm512_store_ps(g_dst + 48, g3);
            _mm512_store_ps(u_dst + 0, u0);
            _mm512_store_ps(u_dst + 16, u1);
            _mm512_store_ps(u_dst + 32, u2);
            _mm512_store_ps(u_dst + 48, u3);
            return;
        }
#endif
        std::memcpy(g_dst, g_base, 64u * sizeof(float));
        std::memcpy(u_dst, u_base, 64u * sizeof(float));
        for (int p = 0; p < tail_parts; ++p)
            addOrdered64Floats(g_dst, g_base + static_cast<size_t>(p + 1) * 64u, isa);
        for (int p = 0; p < tail_parts; ++p)
            addOrdered64Floats(u_dst, u_base + static_cast<size_t>(p + 1) * 64u, isa);
    }

    /** @brief Register-resident ordered fold of one single 64-float split-K tile (`[0 .. tail_parts]`). */
    inline void foldOrdered64FloatsSingleRange(
        float *dst, const float *base, int tail_parts, ISALevel isa) noexcept
    {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            __m512 a0 = _mm512_loadu_ps(base + 0);
            __m512 a1 = _mm512_loadu_ps(base + 16);
            __m512 a2 = _mm512_loadu_ps(base + 32);
            __m512 a3 = _mm512_loadu_ps(base + 48);
            for (int p = 0; p < tail_parts; ++p)
            {
                const float *const sp = base + static_cast<size_t>(p + 1) * 64u;
                a0 = addOrderedAVX512(a0, _mm512_loadu_ps(sp + 0));
                a1 = addOrderedAVX512(a1, _mm512_loadu_ps(sp + 16));
                a2 = addOrderedAVX512(a2, _mm512_loadu_ps(sp + 32));
                a3 = addOrderedAVX512(a3, _mm512_loadu_ps(sp + 48));
            }
            _mm512_store_ps(dst + 0, a0);
            _mm512_store_ps(dst + 16, a1);
            _mm512_store_ps(dst + 32, a2);
            _mm512_store_ps(dst + 48, a3);
            return;
        }
#endif
        std::memcpy(dst, base, 64u * sizeof(float));
        for (int p = 0; p < tail_parts; ++p)
            addOrdered64Floats(dst, base + static_cast<size_t>(p + 1) * 64u, isa);
    }
} // namespace

int CPUNativeQuantisedGemmKernel::standaloneMoEOneRowWorkers(int hidden, int intermediate, size_t routes) noexcept
{
    if (hidden >= 64 && intermediate >= 64 && (hidden % 64) == 0 && (intermediate % 64) == 0 &&
        routes && routes <= kDeviceMoEMaxTopK &&
        !llaminar::v2::inLexicalWorkshare() &&
        !omp_get_dynamic() && cpuNativeQuantisedSerialOutputPartitionN() == 0)
    {
        const int gate_blocks = hidden / 32;
        const int down_blocks = intermediate / 32;
        const int gate_parts = MoEProjectionNumericalContract::orderedKPartitionsForWidth(hidden);
        const int down_parts = MoEProjectionNumericalContract::orderedKPartitionsForWidth(intermediate);
        if (gate_blocks > 0 && down_blocks > 0 && gate_parts > 0 && down_parts > 0)
        {
            const int workers = omp_get_max_threads();
            if (workers > 0 && workers <= omp_get_thread_limit())
                return workers;
        }
    }
    return 0;
}

/** @brief Original one-row operands and exact native tile entry, resolved on the invoking owner. */
struct CPUNativeQuantisedGemmKernel::PreparedMoERow
{
    const CPUNativeQuantisedPackedWeights *weights; ///< Borrowed prepared weight owner.
    const Q8_1Block *input; ///< Original router Q8 row or the ordered SwiGLU publication.
    float *output; ///< One phase's original scratch row with disjoint N64 owners.
    void (*tile)(const PreparedMoERow &, int); ///< Native entry bound before the workers start.
    void (*part_range)(const PreparedMoERow &, int, int, int, float *, bool); ///< Ordered partition range entry for split-K.
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i lut512; ///< Immutable AVX-512 codebook lookup for entries that consume nibbles.
#endif
#if defined(__AVX2__)
    __m256i lut256; ///< Immutable AVX2 codebook lookup for entries that consume nibbles.
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    CPUNativeNEONMoEChunk::AdmittedView neon_view; ///< Admitted native view of the prepared matrix.
    multi_scale::NEONByteDot neon_dot; ///< Admitted native integer family.
#endif
    int blocks; ///< Exact 32-element Q8_1 K-block count (`K / 32`).
    int partitions; ///< Ordered K-partition count from MoEProjectionNumericalContract.
    ISALevel isa; ///< Active runtime ISA resolved on the invoking owner.
};

/**
 * @brief Run one complete N64 tile with the selected source, ISA, and original ordered partitions.
 * @tparam Nibble Whether the bound reader consumes a nibble lookup table.
 * @param row Prepared operands for one live projection.
 * @param chunk Disjoint output column tile owned by this worker.
 */
template<bool Nibble>
void CPUNativeQuantisedGemmKernel::preparedMoERowTile(const PreparedMoERow &row, int chunk)
{
    constexpr int columns = 64;
    const int blocks = row.blocks;
    const int partitions = row.partitions;
    const int bpt = (blocks + partitions - 1) / partitions;
    float *output = row.output + chunk * columns;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (nativeNEONISA(row.isa))
    {
        // The native tile owns the canonical K tree of the prepared matrix.
        CPUNativeNEONMoEChunk::rows<1>(row.neon_dot, row.neon_view.get(), {row.input}, {output}, chunk);
        return;
    }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (row.isa >= ISALevel::AVX512)
    {
        if (partitions <= 1 || partitions == blocks)
        {
            if constexpr (Nibble)
                gemv_native_quantised_avx512_chunk_native(*row.weights, row.input, output, chunk, 0, blocks,
                    row.lut512, false);
            else
                gemv_native_quantised_avx512_chunk_non_nibble(*row.weights, row.input, output, chunk, 0, blocks, false);
        }
        else if constexpr (Nibble)
            dispatch_native_avx512_ordered_partitions(*row.weights, row.input, output, chunk, blocks,
                partitions, bpt, row.lut512);
        else
            gemvNonNibbleAVX512OrderedPartitions(*row.weights, row.input, output, chunk, blocks,
                partitions, bpt);
        return;
    }
#endif
#if defined(__AVX2__)
    if (row.isa >= ISALevel::AVX2)
    {
        if (partitions <= 1)
        {
            if constexpr (Nibble)
                gemv_avx2_chunk_native(*row.weights, row.input, output, chunk, 0, blocks, row.lut256, false);
            else
                gemv_avx2_chunk_non_nibble(*row.weights, row.input, output, chunk, 0, blocks, false);
        }
        else
            gemvAVX2OrderedPartitions(*row.weights, row.input, output, chunk, blocks,
                partitions, bpt, row.lut256);
        return;
    }
#endif
    gemvScalarOrderedPartitions(*row.weights, row.input, output, chunk, blocks,
        partitions, bpt, columns);
}

/**
 * @brief Run an ordered sub-range `[p_start, p_end)` of K-partitions for one N64 tile.
 *
 * When `fold_into_dst` is true (`p_start == 0`), partitions are left-folded directly
 * into the 64-float `dst` vector; when false, each partition `p` is materialized into
 * `dst + (p - p_start) * 64` so SwiGLU can left-fold partitions in exact
 * bitwise-identical FP32 serial order.
 */
template<bool Nibble>
void CPUNativeQuantisedGemmKernel::preparedMoERowPartitionRange(const PreparedMoERow &row, int chunk,
    int p_start, int p_end, float *dst, bool fold_into_dst)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (nativeNEONISA(row.isa))
    {
        // A folded range is one native range tile; each materialized partition is
        // a one-partition tile, folded later in partition order by the owner.
        const auto view = row.neon_view.get();
        if (fold_into_dst)
            CPUNativeNEONMoEChunk::range(row.neon_dot, view, row.input, dst, chunk, p_start, p_end - p_start);
        else
            for (int p = p_start; p < p_end; ++p)
                CPUNativeNEONMoEChunk::range(row.neon_dot, view, row.input,
                    dst + static_cast<size_t>(p - p_start) * 64u, chunk, p, 1);
        return;
    }
#endif
    const int bpt = (row.blocks + row.partitions - 1) / row.partitions;
    auto run_single_partition = [&](int kb_start, int kb_end, float *out)
    {
        if (kb_start >= kb_end)
        {
            std::fill_n(out, 64, 0.0f);
            return;
        }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (row.isa >= ISALevel::AVX512)
        {
            if constexpr (Nibble)
                gemv_native_quantised_avx512_chunk_native(*row.weights, row.input, out, chunk,
                    kb_start, kb_end, row.lut512, false);
            else
                gemv_native_quantised_avx512_chunk_non_nibble(*row.weights, row.input, out, chunk,
                    kb_start, kb_end, false);
            return;
        }
#endif
#if defined(__AVX2__)
        if (row.isa >= ISALevel::AVX2)
        {
            if constexpr (Nibble)
                gemv_avx2_chunk_native(*row.weights, row.input, out, chunk,
                    kb_start, kb_end, row.lut256, false);
            else
                gemv_avx2_chunk_non_nibble(*row.weights, row.input, out, chunk,
                    kb_start, kb_end, false);
            return;
        }
#endif
        gemv_native_quantised_scalar_chunk(*row.weights, row.input, out, chunk, kb_start, kb_end, 64);
    };

    if (fold_into_dst)
    {
        if (p_start == 0 && p_end == row.partitions)
        {
            preparedMoERowTile<Nibble>(row, chunk);
            if (dst != row.output + chunk * 64)
                std::memcpy(dst, row.output + chunk * 64, 64 * sizeof(float));
            return;
        }
        alignas(64) float part_buf[64];
        for (int p = p_start; p < p_end; ++p)
        {
            const int kb_start = p * bpt;
            const int kb_end = std::min(kb_start + bpt, row.blocks);
            float *out = (p == p_start) ? dst : part_buf;
            run_single_partition(kb_start, kb_end, out);
            if (p > p_start)
                addOrdered64Floats(dst, part_buf, row.isa);
        }
        return;
    }
    for (int p = p_start; p < p_end; ++p)
    {
        float *out = dst + static_cast<size_t>(p - p_start) * 64u;
        const int kb_start = p * bpt;
        const int kb_end = std::min(kb_start + bpt, row.blocks);
        run_single_partition(kb_start, kb_end, out);
    }
}

/**
 * @brief Bind admitted source operands and their immutable lookup before forking.
 */
bool CPUNativeQuantisedGemmKernel::prepareMoERows(std::span<const BatchedPrequantizedProjectionDesc> original,
    std::span<PreparedMoERow> prepared, int width, int blocks, int workers, ISALevel isa)
{
    const int k = blocks * 32;
    const int gpu_aligned_partitions = MoEProjectionNumericalContract::orderedKPartitionsForWidth(k);
    if (gpu_aligned_partitions <= 0 || original.empty())
        return false;
    const auto &cache = CPUExecutionGeometry::local().cache;
    for (size_t projection = 0; projection < original.size(); ++projection)
    {
        const auto &member = original[projection];
        if (!member.kernel || !member.kernel->valid_ || !member.input_q8 || !member.output)
            throw std::invalid_argument("Prepared standalone CPU MoE projection lacks its complete native operands");
        const auto &weights = member.kernel->packed_;
        if (member.rows != 1 || member.n != width || member.ldc < width || member.bias ||
            weights.N != width || weights.K != k ||
            member.purpose != ProjectionRowsPurpose::Decode || member.verifier_schedule != VerifierRowsPolicy::Auto)
            return false;
        PreparedMoERow plan{};
        int resolved_k_tiles = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (nativeNEONISA(isa))
        {
            // The native tile's canonical tree is the serial decode tree on AArch64.
            plan.neon_view = CPUNativeNEONMoEChunk::admit(weights);
            plan.neon_dot = neon_execution::instruction(ISAPath::AUTO);
            resolved_k_tiles = CPUNativeNEONMoEChunk::partitions(plan.neon_view.get());
        }
        else
#endif
            resolved_k_tiles = std::max(1, serialTileConfigForPreparedProjection(
                weights.preparedFootprint(), weights.codebook_id,
                weights.numerical_policy, width, k, workers, cache).k_tiles);
        if (weights.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert &&
            resolved_k_tiles != gpu_aligned_partitions)
            return false;
        const bool nibble = weights.usesNibbleLUT();
        const bool needs_lut = nibble && nibbleDecodeKind(weights.codebook_id) == NibbleDecodeKind::LUT;
        (void)needs_lut;
        plan.weights = &weights;
        plan.input = member.input_q8;
        plan.output = member.output;
        plan.tile = nibble ? preparedMoERowTile<true> : preparedMoERowTile<false>;
        plan.part_range = nibble ? preparedMoERowPartitionRange<true> : preparedMoERowPartitionRange<false>;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        plan.lut512 = needs_lut ? build_decode_lut(weights.codebook_id) : _mm512_setzero_si512();
#endif
#if defined(__AVX2__)
        plan.lut256 = needs_lut ? build_decode_lut_avx2_for_codebook(weights.codebook_id) : _mm256_setzero_si256();
#endif
        plan.blocks = blocks;
        plan.partitions = resolved_k_tiles;
        plan.isa = isa;
        prepared[projection] = plan;
    }
    return true;
}

template<bool Join>
void CPUNativeQuantisedGemmKernel::executeMoERows(std::span<const PreparedMoERow> rows, int width)
{
    const int tiles = width / 64;
    const int tasks = static_cast<int>(rows.size()) * tiles;
#pragma omp for schedule(static) nowait
    for (int task = 0; task < tasks; ++task)
    {
        const auto &row = rows[task / tiles];
        row.tile(row, task % tiles);
    }
    if constexpr (Join)
    {
#pragma omp barrier
    }
}

inline int selectStandaloneGateUpKSplit(int gate_tiles, int gate_partitions, int workers, size_t max_splitk_floats) noexcept
{
    if (workers <= 1 || gate_tiles <= 0 || gate_partitions < 2 || gate_tiles >= workers * 4)
        return 1;
    const auto fits = [&](int k) noexcept -> bool {
        if ((gate_partitions % k) != 0)
            return false;
        const int tail_parts = gate_partitions - (gate_partitions / k);
        return static_cast<size_t>(gate_tiles) * static_cast<size_t>(tail_parts) * 64u <= max_splitk_floats;
    };
    const auto peak_cost = [&](int k) noexcept -> double {
        const int tasks = gate_tiles * k;
        const int max_per_worker = (tasks + workers - 1) / workers;
        return static_cast<double>(max_per_worker) / static_cast<double>(k);
    };
    const double c1 = peak_cost(1);
    const double c2 = peak_cost(2);
    const double c4 = peak_cost(4);
    if (fits(4) && c4 < c1 * 0.95 && c4 < c2 * 0.96)
        return 4;
    if (fits(2) && c2 < c1 * 0.95)
        return 2;
    return 1;
}

static constexpr size_t kStandaloneSplitKMaxFloats = 160u * 12u * 64u;

template<int KSplit>
__attribute__((noinline))
bool CPUNativeQuantisedGemmKernel::runPreparedFixedMoETilesSplitK(
    std::span<const PreparedMoERow> gate_plans,
    std::span<const PreparedMoERow> down_plans,
    std::span<Q8_1Block> activation,
    int hidden,
    int intermediate,
    int gate_partitions,
    int workers,
    ISALevel isa,
    float swiglu_limit)
{
    static_assert(KSplit == 2 || KSplit == 4);
    constexpr int columns_per_task = 64;
    const int tasks_per_route = intermediate / columns_per_task;
    const size_t blocks_per_route = static_cast<size_t>(intermediate) / Q8_1Block::BLOCK_SIZE;
    const int parts_per_split = gate_partitions / KSplit;
    const int tail_parts = gate_partitions - parts_per_split;

    alignas(64) std::array<float, kStandaloneSplitKMaxFloats> partials;
    const int gate_tiles = static_cast<int>(gate_plans.size()) * tasks_per_route;
    const int gate_tasks = gate_tiles * KSplit;
    const int activation_tasks = static_cast<int>(down_plans.size()) * tasks_per_route;
    const size_t fused_slots_per_tile = static_cast<size_t>(tail_parts) + 1u;
    const bool fuse_fold_swiglu_in_down =
        (blocks_per_route <= 64u) &&
        (static_cast<size_t>(gate_tiles) * fused_slots_per_tile * columns_per_task <= kStandaloneSplitKMaxFloats);
    const int down_chunks_per_route = hidden / columns_per_task;
    const int total_down_tiles = static_cast<int>(down_plans.size()) * down_chunks_per_route;
    std::atomic<bool> valid{true};

    const auto fold_tile = [&](float *dst, const float *tile_partials) noexcept {
        for (int p = 0; p < tail_parts; ++p)
        {
            const float *src = tile_partials + static_cast<size_t>(p) * columns_per_task;
            addOrdered64Floats(dst, src, isa);
        }
    };

    const auto run = [&]() {
        if (omp_get_num_threads() != workers)
        {
            valid.store(false, std::memory_order_relaxed);
            return;
        }
        if (fuse_fold_swiglu_in_down)
        {
            // Single-barrier Split-K: store split-0 + tail partitions in immutable `partials`,
            // then fuse ordered partial fold + SwiGLU->Q8_1 directly into Phase-2 Down with
            // zero cross-thread races (unique chunk==0 publishes gate/up/activation bit-identically).
#pragma omp for schedule(static)
            for (int task = 0; task < gate_tasks; ++task)
            {
                const int tile = task / KSplit;
                const int split = task % KSplit;
                const auto &row = gate_plans[tile / tasks_per_route];
                const int chunk = tile % tasks_per_route;
                const int p_start = split * parts_per_split;
                const int p_end = p_start + parts_per_split;
                float *tile_base = partials.data() +
                    static_cast<size_t>(tile) * fused_slots_per_tile * columns_per_task;
                if (split == 0)
                {
                    row.part_range(row, chunk, 0, parts_per_split, tile_base, true);
                }
                else
                {
                    float *dst = tile_base +
                        (1u + static_cast<size_t>(p_start - parts_per_split)) * columns_per_task;
                    row.part_range(row, chunk, p_start, p_end, dst, false);
                }
            }
            alignas(64) Q8_1Block local_q8[64];
            int cached_route = -1;
#pragma omp for schedule(static) nowait
            for (int task = 0; task < total_down_tiles; ++task)
            {
                const int route = task / down_chunks_per_route;
                const int chunk = task % down_chunks_per_route;
                const bool publish_route = (chunk == 0);
                if (cached_route != route || publish_route)
                {
                    const auto down_policy = down_plans[static_cast<size_t>(route)].weights->numerical_policy;
                    for (int c = 0; c < tasks_per_route; ++c)
                    {
                        const int offset = c * columns_per_task;
                        const size_t gate_tile =
                            static_cast<size_t>(2 * route) * tasks_per_route + static_cast<size_t>(c);
                        const size_t up_tile =
                            static_cast<size_t>(2 * route + 1) * tasks_per_route + static_cast<size_t>(c);
                        const float *const g_base =
                            partials.data() + gate_tile * fused_slots_per_tile * columns_per_task;
                        const float *const u_base =
                            partials.data() + up_tile * fused_slots_per_tile * columns_per_task;
                        alignas(64) float g_buf[columns_per_task];
                        alignas(64) float u_buf[columns_per_task];
                        std::memcpy(g_buf, g_base, sizeof(g_buf));
                        std::memcpy(u_buf, u_base, sizeof(u_buf));
                        fold_tile(g_buf, g_base + columns_per_task);
                        fold_tile(u_buf, u_base + columns_per_task);
                        if (publish_route)
                        {
                            std::memcpy(gate_plans[2 * route].output + offset, g_buf, sizeof(g_buf));
                            std::memcpy(gate_plans[2 * route + 1].output + offset, u_buf, sizeof(u_buf));
                        }
                        alignas(64) float values[columns_per_task];
                        computeSwiGLU64(g_buf, u_buf, values, down_policy, swiglu_limit);
                        quantize64ValuesToTwoQ8Blocks(values, local_q8 + c * 2, down_policy, isa);
                    }
                    if (publish_route)
                    {
                        std::memcpy(
                            activation.data() + static_cast<size_t>(route) * blocks_per_route,
                            local_q8,
                            blocks_per_route * sizeof(Q8_1Block));
                    }
                    cached_route = route;
                }
                PreparedMoERow local_down = down_plans[static_cast<size_t>(route)];
                local_down.input = local_q8;
                local_down.tile(local_down, chunk);
            }
            return;
        }
#pragma omp for schedule(static)
        for (int task = 0; task < gate_tasks; ++task)
        {
            const int tile = task / KSplit;
            const int split = task % KSplit;
            const auto &row = gate_plans[tile / tasks_per_route];
            const int chunk = tile % tasks_per_route;
            const int p_start = split * parts_per_split;
            const int p_end = p_start + parts_per_split;
            if (split == 0)
            {
                row.part_range(row, chunk, 0, parts_per_split, row.output + chunk * columns_per_task, true);
            }
            else
            {
                float *dst = partials.data() +
                    (static_cast<size_t>(tile) * static_cast<size_t>(tail_parts) +
                     static_cast<size_t>(p_start - parts_per_split)) *
                    columns_per_task;
                row.part_range(row, chunk, p_start, p_end, dst, false);
            }
        }
#pragma omp for schedule(static)
        for (int task = 0; task < activation_tasks; ++task)
        {
            const int route = task / tasks_per_route;
            const int chunk = task % tasks_per_route;
            const int offset = chunk * columns_per_task;
            const size_t gate_tile = static_cast<size_t>(2 * route) * tasks_per_route + static_cast<size_t>(chunk);
            const size_t up_tile = static_cast<size_t>(2 * route + 1) * tasks_per_route + static_cast<size_t>(chunk);
            float *const gate_dst = gate_plans[2 * route].output + offset;
            float *const up_dst = gate_plans[2 * route + 1].output + offset;
            fold_tile(gate_dst, partials.data() + gate_tile * static_cast<size_t>(tail_parts) * columns_per_task);
            fold_tile(up_dst, partials.data() + up_tile * static_cast<size_t>(tail_parts) * columns_per_task);
            alignas(64) float values[columns_per_task];
            computeSwiGLU64(gate_dst, up_dst, values, down_plans[route].weights->numerical_policy, swiglu_limit);
            auto *q8 = activation.data() + route * blocks_per_route + offset / Q8_1Block::BLOCK_SIZE;
            quantize64ValuesToTwoQ8Blocks(values, q8, down_plans[route].weights->numerical_policy, isa);
        }
        executeMoERows<false>(down_plans, hidden);
    };
    OMP_WORKSHARE_REGION(run);
    return valid.load(std::memory_order_relaxed);
}

std::optional<bool> CPUNativeQuantisedGemmKernel::runPreparedFixedMoETiles(
    std::span<const BatchedPrequantizedProjectionDesc> gate,
    std::span<const BatchedPrequantizedProjectionDesc> down, std::span<Q8_1Block> activation,
    int hidden, int intermediate, int workers, float swiglu_limit)
{
    constexpr int columns_per_task = 64;
    const int tasks_per_route = intermediate / columns_per_task;
    const size_t blocks_per_route = static_cast<size_t>(intermediate) / Q8_1Block::BLOCK_SIZE;
    if (activation.size() < down.size() * blocks_per_route)
        throw std::invalid_argument("Prepared standalone CPU MoE requires the admitted live SwiGLU bank");
    for (size_t route = 0; route < down.size(); ++route)
    {
        if (down[route].input_q8 != activation.data() + route * blocks_per_route)
            throw std::invalid_argument("Prepared standalone CPU MoE Down must consume its own SwiGLU row");
        const storage_proof::Bytes output{down[route].input_q8, blocks_per_route * sizeof(Q8_1Block)};
        storage_proof::requireDisjoint(output, {gate[2 * route].output, static_cast<size_t>(intermediate) * sizeof(float)});
        storage_proof::requireDisjoint(output, {gate[2 * route + 1].output, static_cast<size_t>(intermediate) * sizeof(float)});
    }
    const ISALevel isa = activeISALevel();
    std::array<PreparedMoERow, 2 * kDeviceMoEMaxTopK> gate_storage;
    std::array<PreparedMoERow, kDeviceMoEMaxTopK> down_storage;
    auto gate_plans = std::span(gate_storage).first(gate.size());
    auto down_plans = std::span(down_storage).first(down.size());
    const int gate_blocks = hidden / 32;
    const int down_blocks = intermediate / 32;
    if (!prepareMoERows(gate, gate_plans, intermediate, gate_blocks, workers, isa) ||
        !prepareMoERows(down, down_plans, hidden, down_blocks, workers, isa))
        return std::nullopt;

    const int gate_tiles = static_cast<int>(gate_plans.size()) * tasks_per_route;
    const int gate_partitions = gate_plans[0].partitions;
    const bool uniform_gate_partitions = std::all_of(gate_plans.begin(), gate_plans.end(),
        [gate_partitions](const PreparedMoERow &p) { return p.partitions == gate_partitions; });
    const int k_split = uniform_gate_partitions
        ? selectStandaloneGateUpKSplit(gate_tiles, gate_partitions, workers, kStandaloneSplitKMaxFloats)
        : 1;
    if (k_split == 4)
        return runPreparedFixedMoETilesSplitK<4>(gate_plans, down_plans, activation, hidden, intermediate, gate_partitions, workers, isa, swiglu_limit);
    if (k_split == 2)
        return runPreparedFixedMoETilesSplitK<2>(gate_plans, down_plans, activation, hidden, intermediate, gate_partitions, workers, isa, swiglu_limit);

    const int activation_tasks = static_cast<int>(down.size()) * tasks_per_route;
    const int fused_peak = 2 * ((activation_tasks + workers - 1) / workers);
    const int unfused_peak = (gate_tiles + workers - 1) / workers;
    const bool fuse_gate_up_swiglu = (fused_peak == unfused_peak);
    const bool fuse_local_swiglu_in_down = (!fuse_gate_up_swiglu && blocks_per_route <= 64u);
    const int down_chunks_per_route = hidden / columns_per_task;
    const int total_down_tiles = static_cast<int>(down_plans.size()) * down_chunks_per_route;
    std::atomic<bool> valid{true};
    const auto run = [&]() {
        if (omp_get_num_threads() != workers)
        {
            valid.store(false, std::memory_order_relaxed);
            return;
        }
        if (fuse_gate_up_swiglu)
        {
#pragma omp for schedule(static)
            for (int task = 0; task < activation_tasks; ++task)
            {
                const int route = task / tasks_per_route;
                const int chunk = task % tasks_per_route;
                const int offset = chunk * columns_per_task;
                const auto &g_row = gate_plans[2 * route];
                const auto &u_row = gate_plans[2 * route + 1];
                g_row.tile(g_row, chunk);
                u_row.tile(u_row, chunk);
                alignas(64) float values[columns_per_task];
                computeSwiGLU64(g_row.output + offset, u_row.output + offset, values,
                                down_plans[route].weights->numerical_policy, swiglu_limit);
                auto *q8 = activation.data() + route * blocks_per_route + offset / Q8_1Block::BLOCK_SIZE;
                quantize64ValuesToTwoQ8Blocks(values, q8, down_plans[route].weights->numerical_policy, isa);
            }
            executeMoERows<false>(down_plans, hidden);
            return;
        }
        executeMoERows<true>(gate_plans, intermediate);
        if (fuse_local_swiglu_in_down)
        {
            // Keep full 64-col 4z ILP in Gate/Up and Down while eliminating the Phase-1b
            // 28-core OpenMP barrier: each worker computes L1-hot local_q8[<=64] on first
            // visit to a route, and unique chunk==0 publishes activation[route] bit-identically.
            alignas(64) Q8_1Block local_q8[64];
            int cached_route = -1;
#pragma omp for schedule(static) nowait
            for (int task = 0; task < total_down_tiles; ++task)
            {
                const int route = task / down_chunks_per_route;
                const int chunk = task % down_chunks_per_route;
                if (cached_route != route)
                {
                    const auto &g_row = gate_plans[static_cast<size_t>(2 * route)];
                    const auto &u_row = gate_plans[static_cast<size_t>(2 * route + 1)];
                    const auto down_policy = down_plans[static_cast<size_t>(route)].weights->numerical_policy;
                    for (int c = 0; c < tasks_per_route; ++c)
                    {
                        const int off = c * columns_per_task;
                        alignas(64) float values[columns_per_task];
                        computeSwiGLU64(g_row.output + off, u_row.output + off, values, down_policy, swiglu_limit);
                        quantize64ValuesToTwoQ8Blocks(values, local_q8 + c * 2, down_policy, isa);
                    }
                    cached_route = route;
                }
                if (chunk == 0)
                {
                    std::memcpy(
                        activation.data() + static_cast<size_t>(route) * blocks_per_route,
                        local_q8,
                        blocks_per_route * sizeof(Q8_1Block));
                }
                PreparedMoERow local_down = down_plans[static_cast<size_t>(route)];
                local_down.input = local_q8;
                local_down.tile(local_down, chunk);
            }
            return;
        }
#pragma omp for schedule(static)
        for (int task = 0; task < activation_tasks; ++task)
        {
            const int route = task / tasks_per_route;
            const int offset = task % tasks_per_route * columns_per_task;
            alignas(64) float values[columns_per_task];
            computeSwiGLU64(gate_plans[2 * route].output + offset,
                gate_plans[2 * route + 1].output + offset, values,
                down_plans[route].weights->numerical_policy, swiglu_limit);
            auto *q8 = activation.data() + route * blocks_per_route + offset / Q8_1Block::BLOCK_SIZE;
            quantize64ValuesToTwoQ8Blocks(values, q8, down_plans[route].weights->numerical_policy, isa);
        }
        // The standalone team join retires all final Down stores.
        executeMoERows<false>(down_plans, hidden);
    };
    OMP_WORKSHARE_REGION(run);
    return valid.load(std::memory_order_relaxed);
}

std::optional<bool> CPUNativeQuantisedGemmKernel::tryExecuteStandaloneMoEOneRow(std::span<const BatchedPrequantizedProjectionDesc> gate,
    std::span<const BatchedPrequantizedProjectionDesc> down, std::span<Q8_1Block> activation,
    int hidden, int intermediate, float swiglu_limit)
{
    if (gate.size() == 2 * down.size())
    {
        const int workers = standaloneMoEOneRowWorkers(hidden, intermediate, down.size());
        if (workers > 0)
        {
            requireDisjointIndexedBatchedOutputs(gate);
            requireDisjointIndexedBatchedOutputs(down);
            const auto result = runPreparedFixedMoETiles(gate, down, activation, hidden, intermediate, workers, swiglu_limit);
            if (result.value_or(false) && PerfStatsCollector::isDomainEnabled("kernel"))
                PerfStatsCollector::addCounter("kernel", "cpu_native_quantised_moe_prepared_phase_plans",
                    2.0, "gemm", "cpu");
            return result;
        }
    }
    return std::nullopt;
}

bool CPUNativeQuantisedGemmKernel::supportsStandaloneMoEOneRowInTeam(int hidden, int intermediate, size_t routes) noexcept
{
    if (hidden < 64 || intermediate < 64 || (hidden % 64) != 0 || (intermediate % 64) != 0 ||
        !routes || routes > kDeviceMoEMaxTopK ||
        omp_get_dynamic() || cpuNativeQuantisedSerialOutputPartitionN() != 0)
        return false;
    const int gate_blocks = hidden / 32;
    const int down_blocks = intermediate / 32;
    const int gate_parts = MoEProjectionNumericalContract::orderedKPartitionsForWidth(hidden);
    const int down_parts = MoEProjectionNumericalContract::orderedKPartitionsForWidth(intermediate);
    return gate_blocks > 0 && down_blocks > 0 && gate_parts > 0 && down_parts > 0;
}

namespace
{
    using PlanRowEntry = CPUNativeQuantisedGemmKernel::StandaloneMoEOneRowPlan::RowEntry;

    template<bool Nibble>
    void planRowEntryTile(const PlanRowEntry &row, int chunk)
    {
        constexpr int columns = 64;
        const int blocks = row.blocks;
        const int partitions = row.partitions;
        const int bpt = (blocks + partitions - 1) / partitions;
        float *output = row.output + chunk * columns;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (nativeNEONISA(row.isa))
        {
            CPUNativeNEONMoEChunk::rows<1>(row.neon_dot, row.neon_view.get(), {row.input}, {output}, chunk);
            return;
        }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (row.isa >= ISALevel::AVX512)
        {
            __m512i lut512 = _mm512_setzero_si512();
            if constexpr (Nibble)
                lut512 = _mm512_load_si512(reinterpret_cast<const void *>(row.lut.data()));
            if (partitions <= 1 || partitions == blocks)
            {
                if constexpr (Nibble)
                    gemv_native_quantised_avx512_chunk_native(*row.weights, row.input, output, chunk, 0, blocks,
                        lut512, false);
                else
                    gemv_native_quantised_avx512_chunk_non_nibble(*row.weights, row.input, output, chunk, 0, blocks, false);
            }
            else if constexpr (Nibble)
            {
                if (row.weights->encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                    row.weights->is_asymmetric)
                {
                    multi_scale::x86::singleScalePartitionRangeUnfoldedAVX512<5, true>(
                        *row.weights, row.input, output, chunk, blocks, 0, partitions, bpt);
                }
                else
                {
                    dispatch_native_avx512_ordered_partitions(*row.weights, row.input, output, chunk, blocks,
                        partitions, bpt, lut512);
                }
            }
            else
            {
                if (row.weights->codebook_id == 7 && row.weights->usesCompactMultiScale())
                {
                    multi_scale::x86::singleScalePartitionRangeUnfoldedAVX512<7, true>(
                        *row.weights, row.input, output, chunk, blocks, 0, partitions, bpt);
                }
                else if (row.weights->usesQ6KNativeDualScale())
                {
                    gemvQ6KNativeAVX512PartitionRangeUnfolded<true>(
                        *row.weights, row.input, output, chunk, blocks, 0, partitions, bpt);
                }
                else
                {
                    gemvNonNibbleAVX512OrderedPartitions(*row.weights, row.input, output, chunk, blocks,
                        partitions, bpt);
                }
            }
            return;
        }
#endif
#if defined(__AVX2__)
        if (row.isa >= ISALevel::AVX2)
        {
            __m256i lut256 = _mm256_setzero_si256();
            if constexpr (Nibble)
                lut256 = _mm256_load_si256(reinterpret_cast<const __m256i *>(row.lut.data()));
            if (partitions <= 1)
            {
                if constexpr (Nibble)
                    gemv_avx2_chunk_native(*row.weights, row.input, output, chunk, 0, blocks, lut256, false);
                else
                    gemv_avx2_chunk_non_nibble(*row.weights, row.input, output, chunk, 0, blocks, false);
            }
            else
                gemvAVX2OrderedPartitions(*row.weights, row.input, output, chunk, blocks,
                    partitions, bpt, lut256);
            return;
        }
#endif
        gemvScalarOrderedPartitions(*row.weights, row.input, output, chunk, blocks,
            partitions, bpt, columns);
    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    [[nodiscard]] inline bool isDirectQ8SubchunkableAVX512(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return p.usesSignedInt8SingleScale() && !p.is_superblock && !p.is_asymmetric;
    }

    /**
     * @brief Exact 0-ULP 16-col (1-ZMM) ordered K-partition AVX-512 Q8_0 GEMV subchunk.
     */
    inline void runStandaloneQ8Subchunk16AVX512(
        const PlanRowEntry &row, int chunk, int z_sub) noexcept
    {
        const auto &packed = *row.weights;
        const int blocks = row.blocks;
        const int partitions = row.partitions;
        const int bpt = (blocks + partitions - 1) / partitions;
        float *const dst = row.output + chunk * 64 + z_sub * 16;
        alignas(64) float full_tmp[64];
        if (partitions <= 1 || partitions == blocks)
        {
            gemv_native_quantised_avx512_subchunk_q8(packed, row.input, full_tmp, chunk, z_sub, 0, blocks);
            std::memcpy(dst, full_tmp + z_sub * 16, 16u * sizeof(float));
            return;
        }
        __m512 acc = _mm512_setzero_ps();
        for (int p = 0; p < partitions; ++p)
        {
            const int kb_start = p * bpt;
            const int kb_end = std::min(kb_start + bpt, blocks);
            gemv_native_quantised_avx512_subchunk_q8(packed, row.input, full_tmp, chunk, z_sub, kb_start, kb_end);
            const __m512 v = _mm512_load_ps(full_tmp + z_sub * 16);
            acc = (p == 0) ? v : addOrderedAVX512(acc, v);
        }
        _mm512_storeu_ps(dst, acc);
    }

    /**
     * @brief Exact 0-ULP 32-col (2-ZMM) ordered K-partition AVX-512 Q8_0 GEMV halfchunk.
     */
    inline void runStandaloneQ8Halfchunk32AVX512(
        const PlanRowEntry &row, int chunk, int half) noexcept
    {
        const auto &packed = *row.weights;
        const int blocks = row.blocks;
        const int partitions = row.partitions;
        const int bpt = (blocks + partitions - 1) / partitions;
        float *const dst = row.output + chunk * 64 + half * 32;
        alignas(64) float full_tmp[64];
        if (partitions <= 1 || partitions == blocks)
        {
            gemv_native_quantised_avx512_halfchunk_q8(packed, row.input, full_tmp, chunk, half, 0, blocks);
            std::memcpy(dst, full_tmp + half * 32, 32u * sizeof(float));
            return;
        }
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (int p = 0; p < partitions; ++p)
        {
            const int kb_start = p * bpt;
            const int kb_end = std::min(kb_start + bpt, blocks);
            gemv_native_quantised_avx512_halfchunk_q8(packed, row.input, full_tmp, chunk, half, kb_start, kb_end);
            const __m512 v0 = _mm512_load_ps(full_tmp + half * 32);
            const __m512 v1 = _mm512_load_ps(full_tmp + half * 32 + 16);
            acc0 = (p == 0) ? v0 : addOrderedAVX512(acc0, v0);
            acc1 = (p == 0) ? v1 : addOrderedAVX512(acc1, v1);
        }
        _mm512_storeu_ps(dst, acc0);
        _mm512_storeu_ps(dst + 16, acc1);
    }

    /**
     * @brief Exact 0-ULP 48-col (3-ZMM) ordered K-partition AVX-512 Q8_0 GEMV span.
     */
    inline void runStandaloneQ8ThreeZ48AVX512(
        const PlanRowEntry &row, int chunk, int z0) noexcept
    {
        const auto &packed = *row.weights;
        const int blocks = row.blocks;
        const int partitions = row.partitions;
        const int bpt = (blocks + partitions - 1) / partitions;
        float *const dst = row.output + chunk * 64 + z0 * 16;
        alignas(64) float full_tmp[64];
        if (partitions <= 1 || partitions == blocks)
        {
            gemv_native_quantised_avx512_three_z_q8(packed, row.input, full_tmp, chunk, z0, 0, blocks);
            std::memcpy(dst, full_tmp + z0 * 16, 48u * sizeof(float));
            return;
        }
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps();
        for (int p = 0; p < partitions; ++p)
        {
            const int kb_start = p * bpt;
            const int kb_end = std::min(kb_start + bpt, blocks);
            gemv_native_quantised_avx512_three_z_q8(packed, row.input, full_tmp, chunk, z0, kb_start, kb_end);
            const __m512 v0 = _mm512_load_ps(full_tmp + z0 * 16);
            const __m512 v1 = _mm512_load_ps(full_tmp + z0 * 16 + 16);
            const __m512 v2 = _mm512_load_ps(full_tmp + z0 * 16 + 32);
            acc0 = (p == 0) ? v0 : addOrderedAVX512(acc0, v0);
            acc1 = (p == 0) ? v1 : addOrderedAVX512(acc1, v1);
            acc2 = (p == 0) ? v2 : addOrderedAVX512(acc2, v2);
        }
        _mm512_storeu_ps(dst, acc0);
        _mm512_storeu_ps(dst + 16, acc1);
        _mm512_storeu_ps(dst + 32, acc2);
    }
#endif

    /**
     * @brief Execute one full 64-column chunk with seamless cross-chunk prefetch on the last K-block
     *        for AVX-512 Q4_K/Q5_K/Q6_K/Q8_0 across BOTH multi-partition Gate/Up AND single-block
     *        partition Down (`partitions == blocks`), 0-ULP bit-identical to `row.tile(row, chunk)`.
     */
    inline void runPlanRowTileWithNextChunk(
        const PlanRowEntry &row, int chunk,
        const std::uint8_t *next_chunk_data,
        const std::uint8_t *next_chunk_header = nullptr)
    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (next_chunk_data != nullptr && row.isa >= ISALevel::AVX512 && row.weights != nullptr)
        {
            const auto &w = *row.weights;
            const int blocks = row.blocks;
            const int partitions = row.partitions;
            float *const output = row.output + chunk * 64;
            const bool single_acc = (partitions <= 1 || partitions == blocks);
            const int eff_parts = single_acc ? 1 : partitions;
            const int eff_bpt = single_acc ? blocks : ((blocks + partitions - 1) / partitions);
            if (w.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded && w.is_asymmetric)
            {
                multi_scale::x86::singleScalePartitionRangeUnfoldedAVX512<5, true>(
                    w, row.input, output, chunk, blocks, 0, eff_parts, eff_bpt, next_chunk_data, next_chunk_header);
                return;
            }
            if (w.codebook_id == 7 && w.usesCompactMultiScale())
            {
                multi_scale::x86::singleScalePartitionRangeUnfoldedAVX512<7, true>(
                    w, row.input, output, chunk, blocks, 0, eff_parts, eff_bpt, next_chunk_data, next_chunk_header);
                return;
            }
            if (w.usesCompactMultiScale() && w.codebook_id >= 9 && w.codebook_id <= 17)
            {
                if (single_acc)
                    multi_scale::avx512_compact::dispatchCompactM1AVX512WithPrefetch<multi_scale::Reduction::Contiguous>(
                        w, row.input, output, chunk, 0, blocks, false, 1, 0, next_chunk_data);
                else
                    multi_scale::avx512_compact::dispatchCompactM1AVX512WithPrefetch<multi_scale::Reduction::OrderedPartitions>(
                        w, row.input, output, chunk, 0, blocks, false, eff_parts, eff_bpt, next_chunk_data);
                return;
            }
            if (w.usesQ6KNativeDualScale())
            {
                gemvQ6KNativeAVX512PartitionRangeUnfolded<true>(
                    w, row.input, output, chunk, blocks, 0, eff_parts, eff_bpt, next_chunk_data, next_chunk_header);
                return;
            }
            if (w.usesSignedInt8SingleScale() && !w.is_superblock && !w.is_asymmetric)
            {
                if (single_acc)
                    gemv_native_quantised_avx512_chunk_non_nibble<false>(
                        w, row.input, output, chunk, 0, blocks, false, 64, -1, next_chunk_data);
                else
                    gemvNonNibbleAVX512OrderedPartitions(
                        w, row.input, output, chunk, blocks, eff_parts, eff_bpt, next_chunk_data);
                return;
            }
            if (w.usesNibbleLUT())
            {
                const __m512i lut512 = _mm512_load_si512(reinterpret_cast<const void *>(row.lut.data()));
                if (single_acc)
                    gemv_native_quantised_avx512_chunk_native(
                        w, row.input, output, chunk, 0, blocks, lut512, false, 64, next_chunk_data);
                else
                    dispatch_native_avx512_ordered_partitions(
                        w, row.input, output, chunk, blocks, eff_parts, eff_bpt, lut512, next_chunk_data);
                return;
            }
        }
#endif
#if defined(__AVX2__)
        (void)next_chunk_header;
        if (next_chunk_data != nullptr && row.isa == ISALevel::AVX2 && row.weights != nullptr)
        {
            const auto &w = *row.weights;
            const int blocks = row.blocks;
            const int partitions = row.partitions;
            float *const output = row.output + chunk * 64;
            const bool is_nibble = w.usesNibbleLUT();
            const __m256i lut256 = is_nibble
                ? _mm256_load_si256(reinterpret_cast<const __m256i *>(row.lut.data()))
                : _mm256_setzero_si256();
            if (partitions <= 1 || partitions == blocks)
            {
                if (is_nibble)
                    gemv_avx2_chunk_native(w, row.input, output, chunk, 0, blocks, lut256, false, 64, next_chunk_data);
                else
                    gemv_avx2_chunk_non_nibble(w, row.input, output, chunk, 0, blocks, false, 64, next_chunk_data);
            }
            else
            {
                const int bpt = (blocks + partitions - 1) / partitions;
                gemvAVX2OrderedPartitions(w, row.input, output, chunk, blocks, partitions, bpt, lut256, next_chunk_data);
            }
            return;
        }
#else
        (void)next_chunk_data;
        (void)next_chunk_header;
#endif
        row.tile(row, chunk);
    }

    template<bool Nibble>
    void planRowEntryPartitionRange(const PlanRowEntry &row, int chunk,
        int p_start, int p_end, float *dst, bool fold_into_dst)
    {
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (nativeNEONISA(row.isa))
        {
            // A folded range is one native range tile; each materialized partition is
            // a one-partition tile, folded later in partition order by the owner.
            const auto view = row.neon_view.get();
            if (fold_into_dst)
                CPUNativeNEONMoEChunk::range(row.neon_dot, view, row.input, dst, chunk, p_start, p_end - p_start);
            else
                for (int p = p_start; p < p_end; ++p)
                    CPUNativeNEONMoEChunk::range(row.neon_dot, view, row.input,
                        dst + static_cast<size_t>(p - p_start) * 64u, chunk, p, 1);
            return;
        }
#endif
        const int bpt = (row.blocks + row.partitions - 1) / row.partitions;
        auto run_single = [&](int kb_start, int kb_end, float *out)
        {
            if (kb_start >= kb_end)
            {
                std::fill_n(out, 64, 0.0f);
                return;
            }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (row.isa >= ISALevel::AVX512)
            {
                if constexpr (Nibble)
                {
                    const __m512i lut512 = _mm512_load_si512(reinterpret_cast<const void *>(row.lut.data()));
                    gemv_native_quantised_avx512_chunk_native(*row.weights, row.input, out, chunk,
                        kb_start, kb_end, lut512, false);
                }
                else
                {
                    gemv_native_quantised_avx512_chunk_non_nibble(*row.weights, row.input, out, chunk,
                        kb_start, kb_end, false);
                }
                return;
            }
#endif
#if defined(__AVX2__)
            if (row.isa >= ISALevel::AVX2)
            {
                if constexpr (Nibble)
                {
                    const __m256i lut256 = _mm256_load_si256(reinterpret_cast<const __m256i *>(row.lut.data()));
                    gemv_avx2_chunk_native(*row.weights, row.input, out, chunk,
                        kb_start, kb_end, lut256, false);
                }
                else
                {
                    gemv_avx2_chunk_non_nibble(*row.weights, row.input, out, chunk,
                        kb_start, kb_end, false);
                }
                return;
            }
#endif
            gemv_native_quantised_scalar_chunk(*row.weights, row.input, out, chunk, kb_start, kb_end, 64);
        };

        if (fold_into_dst)
        {
            if (p_start == 0 && p_end == row.partitions)
            {
                planRowEntryTile<Nibble>(row, chunk);
                if (dst != row.output + chunk * 64)
                    std::memcpy(dst, row.output + chunk * 64, 64 * sizeof(float));
                return;
            }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (row.isa >= ISALevel::AVX512 && p_start < p_end)
            {
                const int kb_begin = p_start * bpt;
                const int kb_end = std::min(p_end * bpt, row.blocks);
                if constexpr (Nibble)
                {
                    if (row.weights->encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                        row.weights->is_asymmetric)
                    {
                        multi_scale::x86::singleScalePartitionRangeUnfoldedAVX512<5, true>(
                            *row.weights, row.input, dst, chunk, row.blocks, p_start, p_end, bpt);
                        return;
                    }
                    const __m512i lut512 = _mm512_load_si512(reinterpret_cast<const void *>(row.lut.data()));
                    if (projectCodedNibbleAVX512<1, multi_scale::Reduction::OrderedPartitions>(
                            *row.weights, std::array{row.input}, std::array{dst}, chunk,
                            kb_begin, kb_end, lut512, false, p_end - p_start, bpt))
                        return;
                }
                else if (row.weights->codebook_id == 7 && row.weights->usesCompactMultiScale())
                {
                    multi_scale::x86::singleScalePartitionRangeUnfoldedAVX512<7, true>(
                        *row.weights, row.input, dst, chunk, row.blocks, p_start, p_end, bpt);
                    return;
                }
                else if (p_start == 0 && row.weights->usesSignedInt8SingleScale())
                {
                    gemvNonNibbleAVX512OrderedPartitions(
                        *row.weights, row.input, dst, chunk, kb_end, p_end, bpt);
                    return;
                }
                else if (row.weights->usesQ6KNativeDualScale())
                {
                    gemvQ6KNativeAVX512PartitionRangeUnfolded<true>(
                        *row.weights, row.input, dst, chunk, row.blocks, p_start, p_end, bpt);
                    return;
                }
            }
#endif
            alignas(64) float part_buf[64];
            for (int p = p_start; p < p_end; ++p)
            {
                const int kb_start = p * bpt;
                const int kb_end = std::min(kb_start + bpt, row.blocks);
                float *out = (p == p_start) ? dst : part_buf;
                run_single(kb_start, kb_end, out);
                if (p > p_start)
                    addOrdered64Floats(dst, part_buf, row.isa);
            }
            return;
        }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (row.isa >= ISALevel::AVX512 && p_start < p_end)
        {
            if constexpr (Nibble)
            {
                if (row.weights->encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                    row.weights->is_asymmetric)
                {
                    multi_scale::x86::singleScalePartitionRangeUnfoldedAVX512<5>(
                        *row.weights, row.input, dst, chunk, row.blocks, p_start, p_end, bpt);
                    return;
                }
            }
            else
            {
                if (row.weights->usesSignedInt8SingleScale() &&
                    !row.weights->is_superblock && !row.weights->is_asymmetric)
                {
                    gemvQ8NativeAVX512PartitionRangeUnfolded(
                        *row.weights, row.input, dst, chunk, row.blocks, p_start, p_end, bpt);
                    return;
                }
                if (row.weights->codebook_id == 7 && row.weights->usesCompactMultiScale())
                {
                    multi_scale::x86::singleScalePartitionRangeUnfoldedAVX512<7>(
                        *row.weights, row.input, dst, chunk, row.blocks, p_start, p_end, bpt);
                    return;
                }
                if (row.weights->usesQ6KNativeDualScale())
                {
                    gemvQ6KNativeAVX512PartitionRangeUnfolded(
                        *row.weights, row.input, dst, chunk, row.blocks, p_start, p_end, bpt);
                    return;
                }
            }
        }
#endif
        for (int p = p_start; p < p_end; ++p)
        {
            float *out = dst + static_cast<size_t>(p - p_start) * 64u;
            const int kb_start = p * bpt;
            const int kb_end = std::min(kb_start + bpt, row.blocks);
            run_single(kb_start, kb_end, out);
        }
    }

    bool fillPlanRowEntries(
        std::span<const CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc> original,
        std::span<PlanRowEntry> prepared,
        int width, int blocks, int workers, ISALevel isa)
    {
        const int k = blocks * 32;
        const int gpu_aligned_partitions = MoEProjectionNumericalContract::orderedKPartitionsForWidth(k);
        if (gpu_aligned_partitions <= 0 || original.empty())
            return false;
        const auto &cache = CPUExecutionGeometry::local().cache;
        for (size_t i = 0; i < original.size(); ++i)
        {
            const auto &member = original[i];
            if (!member.kernel || !member.input_q8 || !member.output)
                return false;
            const auto &weights = member.kernel->packedWeights();
            if (member.rows != 1 || member.n != width || member.ldc < width || member.bias ||
                weights.N != width || weights.K != k ||
                member.purpose != ProjectionRowsPurpose::Decode ||
                member.verifier_schedule != VerifierRowsPolicy::Auto)
                return false;
            PlanRowEntry entry{};
            int resolved_k_tiles = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (nativeNEONISA(isa))
            {
                entry.neon_view = CPUNativeNEONMoEChunk::admit(weights);
                entry.neon_dot = neon_execution::instruction(ISAPath::AUTO);
                resolved_k_tiles = CPUNativeNEONMoEChunk::partitions(entry.neon_view.get());
            }
            else
#endif
                resolved_k_tiles = std::max(1, serialTileConfigForPreparedProjection(
                    weights.preparedFootprint(), weights.codebook_id,
                    weights.numerical_policy, width, k, workers, cache).k_tiles);
            if (weights.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert &&
                resolved_k_tiles != gpu_aligned_partitions)
                return false;
            const bool nibble = weights.usesNibbleLUT();
            const bool needs_lut = nibble && nibbleDecodeKind(weights.codebook_id) == NibbleDecodeKind::LUT;
            entry.weights = &weights;
            entry.input = member.input_q8;
            entry.output = member.output;
            entry.tile = nibble ? planRowEntryTile<true> : planRowEntryTile<false>;
            entry.part_range = nibble ? planRowEntryPartitionRange<true> : planRowEntryPartitionRange<false>;
            if (needs_lut)
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (isa >= ISALevel::AVX512)
                {
                    const __m512i lut512 = build_decode_lut(weights.codebook_id);
                    _mm512_store_si512(reinterpret_cast<void *>(entry.lut.data()), lut512);
                }
                else
#endif
#if defined(__AVX2__)
                if (isa >= ISALevel::AVX2)
                {
                    const __m256i lut256 = build_decode_lut_avx2_for_codebook(weights.codebook_id);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(entry.lut.data()), lut256);
                }
#endif
            }
            entry.blocks = blocks;
            entry.partitions = resolved_k_tiles;
            entry.isa = isa;
            prepared[i] = entry;
        }
        return true;
    }
} // namespace

bool CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowEntry(
    StandaloneMoEOneRowPlan::RowEntry &out,
    const CPUNativeQuantisedGemmKernel *kernel,
    int width, int k, int workers, ISALevel isa)
{
    out = {};
    if (!kernel || width <= 0 || k <= 0 || (k % 32) != 0)
        return false;
    const int blocks = k / 32;
    const int gpu_aligned_partitions = MoEProjectionNumericalContract::orderedKPartitionsForWidth(k);
    if (gpu_aligned_partitions <= 0)
        return false;
    const auto &weights = kernel->packedWeights();
    if (weights.N != width || weights.K != k)
        return false;
    const auto &cache = CPUExecutionGeometry::local().cache;
    const int eff_workers = std::max(1, workers);
    int resolved_k_tiles = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (nativeNEONISA(isa))
    {
        out.neon_view = CPUNativeNEONMoEChunk::admit(weights);
        out.neon_dot = neon_execution::instruction(ISAPath::AUTO);
        resolved_k_tiles = CPUNativeNEONMoEChunk::partitions(out.neon_view.get());
    }
    else
#endif
        resolved_k_tiles = std::max(1, serialTileConfigForPreparedProjection(
            weights.preparedFootprint(), weights.codebook_id,
            weights.numerical_policy, width, k, eff_workers, cache).k_tiles);
    if (weights.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert &&
        resolved_k_tiles != gpu_aligned_partitions)
        return false;
    const bool nibble = weights.usesNibbleLUT();
    const bool needs_lut = nibble && nibbleDecodeKind(weights.codebook_id) == NibbleDecodeKind::LUT;
    out.weights = &weights;
    out.tile = nibble ? planRowEntryTile<true> : planRowEntryTile<false>;
    out.part_range = nibble ? planRowEntryPartitionRange<true> : planRowEntryPartitionRange<false>;
    if (needs_lut)
    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512i lut512 = build_decode_lut(weights.codebook_id);
            _mm512_store_si512(reinterpret_cast<void *>(out.lut.data()), lut512);
        }
        else
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256i lut256 = build_decode_lut_avx2_for_codebook(weights.codebook_id);
            _mm256_store_si256(reinterpret_cast<__m256i *>(out.lut.data()), lut256);
        }
#endif
    }
    out.blocks = blocks;
    out.partitions = resolved_k_tiles;
    out.isa = isa;
    return true;
}

bool CPUNativeQuantisedGemmKernel::finalizeStandaloneMoEOneRowPlan(
    StandaloneMoEOneRowPlan &plan,
    size_t route_count,
    int hidden, int intermediate,
    int workers, ISALevel isa,
    size_t splitk_partials_capacity) noexcept
{
    plan.valid = false;
    if (!supportsStandaloneMoEOneRowInTeam(hidden, intermediate, route_count))
        return false;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (nativeNEONISA(isa))
    {
        // Cached entries outlive one invocation: re-admit each matrix's current
        // sealed publication so a tile never reads a stale or replaced view.
        for (size_t entry = 0; entry < 2u * route_count; ++entry)
            plan.gate_plans[entry].neon_view = CPUNativeNEONMoEChunk::admit(*plan.gate_plans[entry].weights);
        for (size_t entry = 0; entry < route_count; ++entry)
            plan.down_plans[entry].neon_view = CPUNativeNEONMoEChunk::admit(*plan.down_plans[entry].weights);
    }
#endif
    const int eff_workers = std::max(1, workers);
    const int tasks_per_route = intermediate / 64;
    const int gate_tiles = static_cast<int>(2u * route_count) * tasks_per_route;
    const auto gate_span = std::span(plan.gate_plans).first(2u * route_count);
    const int gate_partitions = gate_span[0].partitions;
    const bool uniform_gate_partitions = std::all_of(gate_span.begin(), gate_span.end(),
        [gate_partitions](const PlanRowEntry &p) { return p.partitions == gate_partitions; });
    const size_t usable_splitk = std::min(splitk_partials_capacity, kStandaloneSplitKMaxFloats);
    plan.route_count = route_count;
    plan.hidden = hidden;
    plan.intermediate = intermediate;
    plan.workers = eff_workers;
    plan.gate_partitions = gate_partitions;
    plan.k_split = (uniform_gate_partitions && usable_splitk > 0)
        ? selectStandaloneGateUpKSplit(gate_tiles, gate_partitions, eff_workers, usable_splitk)
        : 1;
    plan.isa = isa;
    plan.valid = true;
    return true;
}

bool CPUNativeQuantisedGemmKernel::prepareStandaloneMoEOneRowPlan(
    StandaloneMoEOneRowPlan &plan,
    std::span<const BatchedPrequantizedProjectionDesc> gate,
    std::span<const BatchedPrequantizedProjectionDesc> down,
    int hidden, int intermediate,
    int workers, ISALevel isa,
    size_t splitk_partials_capacity,
    float swiglu_limit)
{
    static_assert(StandaloneMoEOneRowPlan::kMaxRoutes >= kDeviceMoEMaxTopK);
    plan.valid = false;
    if (gate.size() != 2 * down.size() || !supportsStandaloneMoEOneRowInTeam(hidden, intermediate, down.size()))
        return false;
    const int gate_blocks = hidden / 32;
    const int down_blocks = intermediate / 32;
    const int eff_workers = std::max(1, workers);
    auto gate_span = std::span(plan.gate_plans).first(gate.size());
    auto down_span = std::span(plan.down_plans).first(down.size());
    if (!fillPlanRowEntries(gate, gate_span, intermediate, gate_blocks, eff_workers, isa) ||
        !fillPlanRowEntries(down, down_span, hidden, down_blocks, eff_workers, isa))
        return false;

    const int tasks_per_route = intermediate / 64;
    const int gate_tiles = static_cast<int>(gate.size()) * tasks_per_route;
    const int gate_partitions = gate_span[0].partitions;
    const bool uniform_gate_partitions = std::all_of(gate_span.begin(), gate_span.end(),
        [gate_partitions](const PlanRowEntry &p) { return p.partitions == gate_partitions; });
    const size_t usable_splitk = std::min(splitk_partials_capacity, kStandaloneSplitKMaxFloats);
    plan.route_count = down.size();
    plan.hidden = hidden;
    plan.intermediate = intermediate;
    plan.workers = eff_workers;
    plan.gate_partitions = gate_partitions;
    plan.k_split = (uniform_gate_partitions && usable_splitk > 0)
        ? selectStandaloneGateUpKSplit(gate_tiles, gate_partitions, eff_workers, usable_splitk)
        : 1;
    plan.isa = isa;
    plan.swiglu_limit = swiglu_limit;
    plan.valid = true;
    return true;
}

bool CPUNativeQuantisedGemmKernel::executePreparedStandaloneMoEOneRowInTeam(
    const StandaloneMoEOneRowPlan &plan,
    std::span<Q8_1Block> activation,
    float *splitk_partials, size_t splitk_partials_capacity)
{
    if (!plan.valid)
        return false;
    constexpr int columns_per_task = 64;
    const int tasks_per_route = plan.intermediate / columns_per_task;
    const size_t blocks_per_route = static_cast<size_t>(plan.intermediate) / Q8_1Block::BLOCK_SIZE;
    if (activation.size() < plan.route_count * blocks_per_route)
        return false;

    const auto gate_plans = std::span(plan.gate_plans).first(2 * plan.route_count);
    const auto down_plans = std::span(plan.down_plans).first(plan.route_count);
    const int gate_tiles = static_cast<int>(gate_plans.size()) * tasks_per_route;
    const int activation_tasks = static_cast<int>(plan.route_count) * tasks_per_route;
    const int down_tiles_per_route = plan.hidden / columns_per_task;
    const int down_tasks = static_cast<int>(plan.route_count) * down_tiles_per_route;
    const ISALevel isa = plan.isa;
    const int k_split = (splitk_partials && splitk_partials_capacity > 0) ? plan.k_split : 1;

    const int gate_blocks = plan.hidden / static_cast<int>(Q8_1Block::BLOCK_SIZE);
    const int cur_threads = omp_get_num_threads();
    const int cur_tid = omp_get_thread_num();

    // Stage compact shared Q8_1 inputs (<= 128 blocks = 4.6 KiB) into thread-private
    // L1d stack storage in staggered block order to eliminate multi-core HitM convoys.
    // Store only pointer overrides (256 B, zero stack memset) rather than copying 6.1 KiB
    // of RowEntry tables on every worker at every layer.
    constexpr int kMaxLocalGateBlocks = 128;
    alignas(64) Q8_1Block local_gate_in0[kMaxLocalGateBlocks];
    alignas(64) Q8_1Block local_gate_in1[kMaxLocalGateBlocks];
    using PlanRow = StandaloneMoEOneRowPlan::RowEntry;
    const Q8_1Block *gate_input_override[2 * StandaloneMoEOneRowPlan::kMaxRoutes];
    for (size_t i = 0; i < gate_plans.size(); ++i)
        gate_input_override[i] = gate_plans[i].input;
    if (cur_threads > 1 && gate_blocks > 0 && gate_blocks <= kMaxLocalGateBlocks && !gate_plans.empty())
    {
        const Q8_1Block *src0 = gate_plans[0].input;
        const Q8_1Block *src1 = nullptr;
        for (const auto &gp : gate_plans)
        {
            if (gp.input != src0)
            {
                src1 = gp.input;
                break;
            }
        }
        const int start = (cur_tid * gate_blocks) / cur_threads;
        if (src0)
        {
            for (int step = 0; step < gate_blocks; ++step)
            {
                int idx = start + step;
                if (idx >= gate_blocks)
                    idx -= gate_blocks;
                local_gate_in0[idx] = src0[idx];
            }
        }
        if (src1)
        {
            for (int step = 0; step < gate_blocks; ++step)
            {
                int idx = start + step;
                if (idx >= gate_blocks)
                    idx -= gate_blocks;
                local_gate_in1[idx] = src1[idx];
            }
        }
        for (size_t i = 0; i < gate_plans.size(); ++i)
        {
            if (gate_plans[i].input == src0 && src0)
                gate_input_override[i] = local_gate_in0;
            else if (gate_plans[i].input == src1 && src1)
                gate_input_override[i] = local_gate_in1;
        }
    }
    auto get_gate_row = [&](int r) noexcept -> PlanRow {
        PlanRow row = gate_plans[static_cast<size_t>(r)];
        row.input = gate_input_override[static_cast<size_t>(r)];
        return row;
    };

    bool all_down_q8_subchunk_avx512 = false;
    bool down_route_is_q8[StandaloneMoEOneRowPlan::kMaxRoutes]{};
    uint64_t down_route_chunk_bytes[StandaloneMoEOneRowPlan::kMaxRoutes]{};
    for (size_t r = 0; r < plan.route_count; ++r)
    {
        const auto *w = down_plans[r].weights;
        down_route_chunk_bytes[r] = w
            ? std::max<uint64_t>(1u, static_cast<uint64_t>(w->interleaved_block_stride) *
                                         static_cast<uint64_t>(w->blocks_per_row))
            : 1u;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        down_route_is_q8[r] = (w != nullptr) && isDirectQ8SubchunkableAVX512(*w);
#endif
    }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512 && cur_threads > 1 &&
        down_tasks < cur_threads * 12 && (down_tasks % cur_threads) != 0)
    {
        all_down_q8_subchunk_avx512 = true;
        for (size_t r = 0; r < plan.route_count; ++r)
        {
            if (!down_route_is_q8[r])
            {
                all_down_q8_subchunk_avx512 = false;
                break;
            }
        }
    }
#endif

    // Exact O(groups) byte-weighted contiguous task partitioner for mixed-codebook MoE
    // (e.g. UD-Q4_K_XL: 8x Q4_K/Q5_K routed experts + 1x Q8_0 shared expert = 1.55x-1.89x heavier).
    // Guarantees a complete, disjoint partition of `[0, n_groups * tasks_per_group)` across
    // `cur_tid in [0, cur_threads)` where every core streams ~`total_bytes / nt` sequentially
    // from 1-2 experts, eliminating straggler tails and multi-expert DRAM/TLB thrashing (0-ULP).
    auto compute_byte_weighted_range = [&](const uint64_t *group_task_bytes, int n_groups,
                                           int tasks_per_group, int &out_begin, int &out_end) noexcept -> bool {
        if (cur_threads <= 1 || n_groups <= 1 || tasks_per_group <= 0)
            return false;
        const uint64_t b0 = group_task_bytes[0];
        bool uniform = true;
        uint64_t prefix[2 * StandaloneMoEOneRowPlan::kMaxRoutes + 1];
        prefix[0] = 0u;
        for (int g = 0; g < n_groups; ++g)
        {
            const uint64_t w = std::max<uint64_t>(1u, group_task_bytes[g]);
            if (w != b0)
                uniform = false;
            prefix[g + 1] = prefix[g] + w * static_cast<uint64_t>(tasks_per_group);
        }
        if (uniform)
            return false;
        const uint64_t total_bytes = prefix[n_groups];
        const int total_tasks = n_groups * tasks_per_group;
        auto map_byte = [&](uint64_t b) noexcept -> int {
            if (b == 0u)
                return 0;
            if (b >= total_bytes)
                return total_tasks;
            int g = 0;
            while (g + 1 < n_groups && b >= prefix[g + 1])
                ++g;
            const uint64_t w = std::max<uint64_t>(1u, group_task_bytes[g]);
            const uint64_t rem = b - prefix[g];
            int local = static_cast<int>((rem + w / 2u) / w);
            if (local > tasks_per_group)
                local = tasks_per_group;
            return g * tasks_per_group + local;
        };
        out_begin = map_byte((total_bytes * static_cast<uint64_t>(cur_tid)) / static_cast<uint64_t>(cur_threads));
        out_end = map_byte((total_bytes * static_cast<uint64_t>(cur_tid + 1)) / static_cast<uint64_t>(cur_threads));
        return true;
    };

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    // Coalesced Q8_0 subchunk executor: promotes aligned 4-subchunk spans to full 64-col
    // 4-ZMM `tile`, aligned 2-subchunk spans to 32-col 2-ZMM `halfchunk32`, and emits
    // 16-col 1-ZMM `subchunk16` only on odd boundary fragments (0-ULP bit-identical).
    auto execute_coalesced_q8_subchunks = [&](const int *q8_rows, int chunks_per_row,
                                              int q_begin, int q_end,
                                              auto &&prepare_row, auto &&get_row) {
        for (int task = q_begin; task < q_end;)
        {
            const int global_chunk = task / 4;
            const int z = task % 4;
            const int qr = global_chunk / chunks_per_row;
            const int chunk = global_chunk % chunks_per_row;
            const int row_idx = q8_rows[qr];
            prepare_row(row_idx, chunk == 0 && z == 0);
            const PlanRow row = get_row(row_idx);
            if (z == 0 && task + 4 <= q_end)
            {
                const std::uint8_t *next_chunk_ptr = nullptr;
                if (task + 4 < q_end)
                {
                    const int ngc = (task + 4) / 4;
                    const int nqr = ngc / chunks_per_row;
                    const int nchunk = ngc % chunks_per_row;
                    const auto *nw = get_row(q8_rows[nqr]).weights;
                    if (nw)
                        next_chunk_ptr = nw->interleavedBase() + nw->blockOffset(nchunk, 0);
                }
                runPlanRowTileWithNextChunk(row, chunk, next_chunk_ptr);
                task += 4;
                continue;
            }
            if ((z == 0 || z == 1) && task + 3 <= q_end)
            {
                runStandaloneQ8ThreeZ48AVX512(row, chunk, z);
                task += 3;
                continue;
            }
            if ((z == 0 || z == 2) && task + 2 <= q_end)
            {
                runStandaloneQ8Halfchunk32AVX512(row, chunk, z / 2);
                task += 2;
                continue;
            }
            runStandaloneQ8Subchunk16AVX512(row, chunk, z);
            ++task;
        }
    };
#endif

    // Coalesced chunk-major static Down executor: eliminates wave tails on pure Q8_0 decode
    // via 4-ZMM/2-ZMM/1-ZMM coalescing, and keeps mixed-codebook superblock layers (Q4_K/Q5_K/
    // Q6_K + Q8_0 shared) on contiguous byte-weighted full 64-col 4-ZMM tiles (avoiding
    // cross-core 4KB-page contention and 28-core redundant route preparation).
    auto run_down_with_route_prep = [&](auto &&prepare_route, auto &&get_down_row) {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (all_down_q8_subchunk_avx512)
        {
            int all_q8_routes[StandaloneMoEOneRowPlan::kMaxRoutes];
            for (size_t r = 0; r < plan.route_count; ++r)
                all_q8_routes[r] = static_cast<int>(r);
            const int total_subchunks = down_tasks * 4;
            int t_begin = 0, t_end = 0;
            if (!compute_byte_weighted_range(
                    down_route_chunk_bytes, static_cast<int>(plan.route_count),
                    down_tiles_per_route * 4, t_begin, t_end))
            {
                const int base = total_subchunks / cur_threads;
                const int rem = total_subchunks % cur_threads;
                t_begin = cur_tid * base + std::min(cur_tid, rem);
                t_end = t_begin + base + (cur_tid < rem ? 1 : 0);
            }
            execute_coalesced_q8_subchunks(
                all_q8_routes, down_tiles_per_route, t_begin, t_end, prepare_route, get_down_row);
            return;
        }
#endif
        // Route-major Down lets each worker fold/SwiGLU at most 1-2 routes instead of
        // all 9 routes (7x fewer redundant folds and zero splitk_partials L2 HitM thrashing),
        // keeping mixed-codebook layers on contiguous byte-weighted full 64-col 4-ZMM tiles.
        auto next_hdr_of = [](const CPUNativeQuantisedPackedWeights *nw, int nchunk, int nkb = 0) noexcept -> const std::uint8_t * {
            return (nw && nw->is_superblock) ? (nw->interleavedBase() + nw->superblockHeaderOffset(nchunk, nkb)) : nullptr;
        };
        int d_begin = 0, d_end = 0;
        if (compute_byte_weighted_range(
                down_route_chunk_bytes, static_cast<int>(plan.route_count),
                down_tiles_per_route, d_begin, d_end))
        {
            for (int task = d_begin; task < d_end; ++task)
            {
                const int route = task / down_tiles_per_route;
                const int chunk = task % down_tiles_per_route;
                prepare_route(route, chunk == 0);
                const PlanRow row = get_down_row(route);
                const std::uint8_t *next_chunk_ptr = nullptr;
                const std::uint8_t *next_chunk_hdr = nullptr;
                if (task + 1 < d_end)
                {
                    const int nroute = (task + 1) / down_tiles_per_route;
                    const int nchunk = (task + 1) % down_tiles_per_route;
                    const auto *nw = down_plans[static_cast<size_t>(nroute)].weights;
                    next_chunk_ptr = nw->interleavedBase() + nw->blockOffset(nchunk, 0);
                    next_chunk_hdr = next_hdr_of(nw, nchunk, 0);
                }
                runPlanRowTileWithNextChunk(row, chunk, next_chunk_ptr, next_chunk_hdr);
            }
            return;
        }
#pragma omp for schedule(static) nowait
        for (int task = 0; task < down_tasks; ++task)
        {
            const int route = task / down_tiles_per_route;
            const int chunk = task % down_tiles_per_route;
            prepare_route(route, chunk == 0);
            const PlanRow row = get_down_row(route);
            const std::uint8_t *next_chunk_ptr = nullptr;
            const std::uint8_t *next_chunk_hdr = nullptr;
            if (chunk + 1 < down_tiles_per_route)
            {
                const auto *nw = down_plans[static_cast<size_t>(route)].weights;
                next_chunk_ptr = nw->interleavedBase() + nw->blockOffset(chunk + 1, 0);
                next_chunk_hdr = next_hdr_of(nw, chunk + 1, 0);
            }
            runPlanRowTileWithNextChunk(row, chunk, next_chunk_ptr, next_chunk_hdr);
        }
    };

    auto run_down_plans = [&]() {
        constexpr int kMaxLocalActBlocks = 160;
        alignas(64) Q8_1Block local_act[kMaxLocalActBlocks];
        const Q8_1Block *down_input_override[StandaloneMoEOneRowPlan::kMaxRoutes];
        for (size_t r = 0; r < plan.route_count; ++r)
            down_input_override[r] = down_plans[r].input;
        const int total_act_blocks = static_cast<int>(plan.route_count * blocks_per_route);
        if (cur_threads > 1 && total_act_blocks > 0 && total_act_blocks <= kMaxLocalActBlocks &&
            activation.size() >= static_cast<size_t>(total_act_blocks))
        {
            const int start = (cur_tid * total_act_blocks) / cur_threads;
            const Q8_1Block *act_src = activation.data();
            for (int step = 0; step < total_act_blocks; ++step)
            {
                int idx = start + step;
                if (idx >= total_act_blocks)
                    idx -= total_act_blocks;
                local_act[idx] = act_src[idx];
            }
            for (size_t r = 0; r < plan.route_count; ++r)
            {
                if (down_plans[r].input == act_src + r * blocks_per_route)
                    down_input_override[r] = local_act + r * blocks_per_route;
            }
        }
        auto get_down_row_direct = [&](int r) noexcept -> PlanRow {
            PlanRow row = down_plans[static_cast<size_t>(r)];
            row.input = down_input_override[static_cast<size_t>(r)];
            return row;
        };
        if (all_down_q8_subchunk_avx512)
        {
            run_down_with_route_prep(
                [](int, bool) noexcept {},
                get_down_row_direct);
            ::llaminar2::cpu::retainedTeamBarrier();
            return;
        }
        // Route-major sequential Down streaming: each worker streams 1-2 experts linearly end-to-end
        // with seamless cross-chunk (and cross-route) prefetching instead of thrashing across all
        // routes every 2 chunks, using byte-weighted partitioning when routes differ in weight size.
        int d_begin = 0, d_end = 0;
        if (!compute_byte_weighted_range(
                down_route_chunk_bytes, static_cast<int>(plan.route_count),
                down_tiles_per_route, d_begin, d_end))
        {
            const int base = down_tasks / cur_threads;
            const int rem = down_tasks % cur_threads;
            d_begin = cur_tid * base + std::min(cur_tid, rem);
            d_end = d_begin + base + (cur_tid < rem ? 1 : 0);
        }
        for (int task = d_begin; task < d_end; ++task)
        {
            const int route = task / down_tiles_per_route;
            const int chunk = task % down_tiles_per_route;
            const PlanRow row = get_down_row_direct(route);
            const std::uint8_t *next_chunk_ptr = nullptr;
            const std::uint8_t *next_chunk_hdr = nullptr;
            if (task + 1 < d_end)
            {
                const int nroute = (task + 1) / down_tiles_per_route;
                const int nchunk = (task + 1) % down_tiles_per_route;
                const auto *nw = down_plans[static_cast<size_t>(nroute)].weights;
                if (nw)
                {
                    next_chunk_ptr = nw->interleavedBase() + nw->blockOffset(nchunk, 0);
                    if (nw->is_superblock)
                        next_chunk_hdr = nw->interleavedBase() + nw->superblockHeaderOffset(nchunk, 0);
                }
            }
            runPlanRowTileWithNextChunk(row, chunk, next_chunk_ptr, next_chunk_hdr);
        }
        ::llaminar2::cpu::retainedTeamBarrier();
    };

    if (k_split == 2 || k_split == 4)
    {
        const int parts_per_split = plan.gate_partitions / k_split;
        const int tail_parts = plan.gate_partitions - parts_per_split;
        const int gate_tasks = gate_tiles * k_split;
        const size_t fused_slots_per_tile = static_cast<size_t>(tail_parts) + 1u;
        const bool fuse_fold_swiglu_in_down =
            (blocks_per_route <= 64u) &&
            (static_cast<size_t>(gate_tiles) * fused_slots_per_tile * columns_per_task <= splitk_partials_capacity);

        if (fuse_fold_swiglu_in_down)
        {
            // Single-barrier uniform-partition Split-K: all gate/up rows share
            // `plan.gate_partitions` (enforced by finalize/prepare) and write immutable
            // `splitk_partials` slots, then Phase-2 Down fuses ordered fold + SwiGLU->Q8_1.
            const int gate_row_count_k = static_cast<int>(gate_plans.size());
            uint64_t split_row_bytes[2 * StandaloneMoEOneRowPlan::kMaxRoutes]{};
            for (int r = 0; r < gate_row_count_k; ++r)
            {
                const auto *w = gate_plans[static_cast<size_t>(r)].weights;
                split_row_bytes[r] = w
                    ? std::max<uint64_t>(1u, static_cast<uint64_t>(w->interleaved_block_stride) *
                                                 static_cast<uint64_t>(w->blocks_per_row))
                    : 1u;
            }
            const int s_per_row = tasks_per_route * k_split;
            auto run_split_task = [&](int stask) noexcept {
                const int row_idx = stask / s_per_row;
                const int rem_s = stask % s_per_row;
                const int chunk = rem_s / k_split;
                const int split = rem_s % k_split;
                const int tile = row_idx * tasks_per_route + chunk;
                const PlanRow row = get_gate_row(row_idx);
                const int p_start = split * parts_per_split;
                const int p_end = p_start + parts_per_split;
                float *tile_base = splitk_partials +
                    static_cast<size_t>(tile) * fused_slots_per_tile * columns_per_task;
                if (split == 0)
                {
                    row.part_range(row, chunk, 0, parts_per_split, tile_base, true);
                }
                else
                {
                    float *dst = tile_base +
                        (1u + static_cast<size_t>(p_start - parts_per_split)) * columns_per_task;
                    row.part_range(row, chunk, p_start, p_end, dst, false);
                }
            };
            // Compute exact per-thread task boundaries (byte-weighted when heterogeneous,
            // exact uniform static otherwise) so both Phase-1 and Phase-2 agree on which
            // chunks are owned completely by one single thread (`owner(q0) == owner(q0 + k_split - 1)`).
            // Complete single-thread chunks bypass `splitk_partials` completely via `row.tile`
            // (~80% of all chunks!), eliminating ~80% of split-K writes, Phase-2 HitM reads,
            // and ordered folds while preserving exact quarter-task boundary load balance!
            constexpr int kMaxCoalesceThreads = 256;
            int t_bounds[kMaxCoalesceThreads + 1];
            bool have_coalesce_bounds = (cur_threads >= 1 && cur_threads <= kMaxCoalesceThreads);
            if (have_coalesce_bounds)
            {
                const uint64_t b0 = split_row_bytes[0];
                bool uniform = true;
                uint64_t prefix[2 * StandaloneMoEOneRowPlan::kMaxRoutes + 1];
                prefix[0] = 0u;
                for (int g = 0; g < gate_row_count_k; ++g)
                {
                    const uint64_t w = std::max<uint64_t>(1u, split_row_bytes[g]);
                    if (w != b0)
                        uniform = false;
                    prefix[g + 1] = prefix[g] + w * static_cast<uint64_t>(s_per_row);
                }
                if (!uniform)
                {
                    const uint64_t total_b = prefix[gate_row_count_k];
                    auto map_b = [&](uint64_t b) noexcept -> int {
                        if (b == 0u) return 0;
                        if (b >= total_b) return gate_tasks;
                        int g = 0;
                        while (g + 1 < gate_row_count_k && b >= prefix[g + 1]) ++g;
                        const uint64_t w = std::max<uint64_t>(1u, split_row_bytes[g]);
                        int local = static_cast<int>((b - prefix[g] + w / 2u) / w);
                        if (local > s_per_row) local = s_per_row;
                        return g * s_per_row + local;
                    };
                    for (int t = 0; t <= cur_threads; ++t)
                        t_bounds[t] = map_b((total_b * static_cast<uint64_t>(t)) / static_cast<uint64_t>(cur_threads));
                }
                else
                {
                    const int base = gate_tasks / cur_threads;
                    const int rem = gate_tasks % cur_threads;
                    for (int t = 0; t <= cur_threads; ++t)
                        t_bounds[t] = t * base + std::min(t, rem);
                }
            }
            auto is_chunk_direct_k = [&](int row_idx, int chunk) noexcept -> bool {
                if (!have_coalesce_bounds)
                    return false;
                const int q0 = row_idx * s_per_row + chunk * k_split;
                int lo = 0, hi = cur_threads;
                while (lo + 1 < hi)
                {
                    const int mid = (lo + hi) >> 1;
                    if (t_bounds[mid] <= q0) lo = mid;
                    else hi = mid;
                }
                return q0 + k_split <= t_bounds[lo + 1];
            };
            if (have_coalesce_bounds)
            {
                const int g_begin = t_bounds[cur_tid];
                const int g_end = t_bounds[cur_tid + 1];
                for (int st = g_begin; st < g_end;)
                {
                    const int row_idx = st / s_per_row;
                    const int rem_s = st % s_per_row;
                    const int chunk = rem_s / k_split;
                    const int split = rem_s % k_split;
                    if (split == 0 && st + k_split <= g_end)
                    {
                        const PlanRow row = get_gate_row(row_idx);
                        const std::uint8_t *next_chunk_ptr = nullptr;
                        const std::uint8_t *next_chunk_hdr = nullptr;
                        if (st + k_split < g_end)
                        {
                            const int nst = st + k_split;
                            const int nr = nst / s_per_row;
                            const int nrem = nst % s_per_row;
                            const int nch = nrem / k_split;
                            const int nsp = nrem % k_split;
                            const auto &ng = gate_plans[static_cast<size_t>(nr)];
                            const int nbpt = (ng.blocks + ng.partitions - 1) / ng.partitions;
                            const int nkb = nsp * parts_per_split * nbpt;
                            if (ng.weights && nkb < ng.blocks)
                            {
                                next_chunk_ptr = ng.weights->interleavedBase() + ng.weights->blockOffset(nch, nkb);
                                if (ng.weights->is_superblock)
                                    next_chunk_hdr = ng.weights->interleavedBase() + ng.weights->superblockHeaderOffset(nch, nkb);
                            }
                        }
                        runPlanRowTileWithNextChunk(row, chunk, next_chunk_ptr, next_chunk_hdr);
                        st += k_split;
                    }
                    else
                    {
#if defined(__AVX2__) || defined(__AVX512F__)
                        if (st + 1 < g_end)
                        {
                            const int nst = st + 1;
                            const int nr = nst / s_per_row;
                            const int nrem = nst % s_per_row;
                            const int nch = nrem / k_split;
                            const int nsp = nrem % k_split;
                            const auto &ng = gate_plans[static_cast<size_t>(nr)];
                            const int nbpt = (ng.blocks + ng.partitions - 1) / ng.partitions;
                            const int nkb = nsp * parts_per_split * nbpt;
                            if (ng.weights && nkb < ng.blocks)
                            {
                                const char *np = reinterpret_cast<const char *>(
                                    ng.weights->interleavedBase() + ng.weights->blockOffset(nch, nkb));
                                _mm_prefetch(np, _MM_HINT_T1);
                                _mm_prefetch(np + 128, _MM_HINT_T1);
                            }
                        }
#endif
                        run_split_task(st);
                        ++st;
                    }
                }
                ::llaminar2::cpu::retainedTeamBarrier();
            }
            else
            {
#pragma omp for schedule(static) nowait
                for (int st = 0; st < gate_tasks; ++st)
                    run_split_task(st);
                ::llaminar2::cpu::retainedTeamBarrier();
            }
            const bool multi_route_cache = (plan.route_count * blocks_per_route <= 160u && plan.route_count <= 32u);
            alignas(64) Q8_1Block local_q8_all[160];
            uint32_t prepared_routes_mask = 0u;
            int cached_route = -1;
            run_down_with_route_prep(
                [&](int route, bool publish_route) {
                    const bool already_cached = multi_route_cache
                        ? ((prepared_routes_mask & (1u << route)) != 0u)
                        : (cached_route == route);
                    Q8_1Block *dst_q8 = multi_route_cache
                        ? (local_q8_all + static_cast<size_t>(route) * blocks_per_route)
                        : local_q8_all;
                    if (!already_cached || publish_route)
                    {
                        const auto down_policy = down_plans[static_cast<size_t>(route)].weights->numerical_policy;
                        for (int c = 0; c < tasks_per_route; ++c)
                        {
                            const int offset = c * columns_per_task;
                            const bool g_direct = is_chunk_direct_k(2 * route, c);
                            const bool u_direct = is_chunk_direct_k(2 * route + 1, c);
                            alignas(64) float g_buf[columns_per_task];
                            alignas(64) float u_buf[columns_per_task];
                            const float *g_src = gate_plans[2 * route].output + offset;
                            const float *u_src = gate_plans[2 * route + 1].output + offset;
                            if (!g_direct && !u_direct)
                            {
                                const size_t gate_tile =
                                    static_cast<size_t>(2 * route) * tasks_per_route + static_cast<size_t>(c);
                                const size_t up_tile =
                                    static_cast<size_t>(2 * route + 1) * tasks_per_route + static_cast<size_t>(c);
                                foldOrdered64FloatsPairRange(
                                    g_buf, splitk_partials + gate_tile * fused_slots_per_tile * columns_per_task,
                                    u_buf, splitk_partials + up_tile * fused_slots_per_tile * columns_per_task,
                                    tail_parts, isa);
                                if (publish_route)
                                {
                                    std::memcpy(gate_plans[2 * route].output + offset, g_buf, sizeof(g_buf));
                                    std::memcpy(gate_plans[2 * route + 1].output + offset, u_buf, sizeof(u_buf));
                                }
                                g_src = g_buf;
                                u_src = u_buf;
                            }
                            else
                            {
                                if (!g_direct)
                                {
                                    const size_t gate_tile =
                                        static_cast<size_t>(2 * route) * tasks_per_route + static_cast<size_t>(c);
                                    foldOrdered64FloatsSingleRange(
                                        g_buf, splitk_partials + gate_tile * fused_slots_per_tile * columns_per_task,
                                        tail_parts, isa);
                                    if (publish_route)
                                        std::memcpy(gate_plans[2 * route].output + offset, g_buf, sizeof(g_buf));
                                    g_src = g_buf;
                                }
                                if (!u_direct)
                                {
                                    const size_t up_tile =
                                        static_cast<size_t>(2 * route + 1) * tasks_per_route + static_cast<size_t>(c);
                                    foldOrdered64FloatsSingleRange(
                                        u_buf, splitk_partials + up_tile * fused_slots_per_tile * columns_per_task,
                                        tail_parts, isa);
                                    if (publish_route)
                                        std::memcpy(gate_plans[2 * route + 1].output + offset, u_buf, sizeof(u_buf));
                                    u_src = u_buf;
                                }
                            }
                            alignas(64) float values[columns_per_task];
                            computeSwiGLU64(g_src, u_src, values, down_policy, plan.swiglu_limit);
                            quantize64ValuesToTwoQ8Blocks(values, dst_q8 + c * 2, down_policy, isa);
                        }
                        if (publish_route)
                        {
                            std::memcpy(
                                activation.data() + static_cast<size_t>(route) * blocks_per_route,
                                dst_q8,
                                blocks_per_route * sizeof(Q8_1Block));
                        }
                        if (multi_route_cache)
                            prepared_routes_mask |= (1u << route);
                        else
                            cached_route = route;
                    }
                },
                [&](int route) noexcept {
                    PlanRow local_down = down_plans[static_cast<size_t>(route)];
                    local_down.input = multi_route_cache
                        ? (local_q8_all + static_cast<size_t>(route) * blocks_per_route)
                        : local_q8_all;
                    return local_down;
                });
            ::llaminar2::cpu::retainedTeamBarrier();
            return true;
        }

        const int gate_row_count_k2 = static_cast<int>(gate_plans.size());
#pragma omp for schedule(static) nowait
        for (int task = 0; task < gate_tasks; ++task)
        {
            const int row_idx = task % gate_row_count_k2;
            const int rem_t = task / gate_row_count_k2;
            const int chunk = rem_t / k_split;
            const int split = rem_t % k_split;
            const int tile = row_idx * tasks_per_route + chunk;
            const PlanRow row = get_gate_row(row_idx);
            const int p_start = split * parts_per_split;
            const int p_end = p_start + parts_per_split;
            if (split == 0)
            {
                row.part_range(row, chunk, 0, parts_per_split, row.output + chunk * columns_per_task, true);
            }
            else
            {
                float *dst = splitk_partials +
                    (static_cast<size_t>(tile) * static_cast<size_t>(tail_parts) +
                     static_cast<size_t>(p_start - parts_per_split)) *
                    columns_per_task;
                row.part_range(row, chunk, p_start, p_end, dst, false);
            }
        }
        ::llaminar2::cpu::retainedTeamBarrier();
#pragma omp for schedule(static) nowait
        for (int task = 0; task < activation_tasks; ++task)
        {
            const int route = task / tasks_per_route;
            const int chunk = task % tasks_per_route;
            const int offset = chunk * columns_per_task;
            const size_t gate_tile = static_cast<size_t>(2 * route) * tasks_per_route + static_cast<size_t>(chunk);
            const size_t up_tile = static_cast<size_t>(2 * route + 1) * tasks_per_route + static_cast<size_t>(chunk);
            float *const gate_dst = gate_plans[2 * route].output + offset;
            float *const up_dst = gate_plans[2 * route + 1].output + offset;
            for (int p = 0; p < tail_parts; ++p)
            {
                addOrdered64Floats(gate_dst,
                    splitk_partials + (gate_tile * static_cast<size_t>(tail_parts) + static_cast<size_t>(p)) * columns_per_task, isa);
            }
            for (int p = 0; p < tail_parts; ++p)
            {
                addOrdered64Floats(up_dst,
                    splitk_partials + (up_tile * static_cast<size_t>(tail_parts) + static_cast<size_t>(p)) * columns_per_task, isa);
            }
            alignas(64) float values[columns_per_task];
            computeSwiGLU64(gate_dst, up_dst, values, down_plans[route].weights->numerical_policy, plan.swiglu_limit);
            auto *q8 = activation.data() + route * blocks_per_route + offset / Q8_1Block::BLOCK_SIZE;
            quantize64ValuesToTwoQ8Blocks(values, q8, down_plans[route].weights->numerical_policy, isa);
        }
        ::llaminar2::cpu::retainedTeamBarrier();
        run_down_plans();
        return true;
    }

    const int route_count = static_cast<int>(plan.route_count);
    const int gate_row_count = static_cast<int>(gate_plans.size());
    const int workers = plan.workers;
    const int fused_peak = 2 * ((activation_tasks + workers - 1) / workers);
    const int unfused_peak = (gate_tiles + workers - 1) / workers;
    const bool fuse_gate_up_swiglu = (fused_peak == unfused_peak);
    if (fuse_gate_up_swiglu)
    {
        // Route-major sequential Gate+Up+SwiGLU streaming: each worker streams 1-2 experts linearly
        // with seamless Gate(chunk) -> Up(chunk) -> Gate(next) cross-chunk prefetching instead of
        // jumping across all routes every chunk, using byte-weighted partitioning when routes differ
        // in codebook footprint (e.g. Q8_0 shared expert alongside Q4_K/Q5_1 routed experts).
        uint64_t route_pair_chunk_bytes[StandaloneMoEOneRowPlan::kMaxRoutes]{};
        for (int rt = 0; rt < route_count; ++rt)
        {
            const auto *gw = gate_plans[static_cast<size_t>(2 * rt)].weights;
            const auto *uw = gate_plans[static_cast<size_t>(2 * rt + 1)].weights;
            const uint64_t gb = gw ? static_cast<uint64_t>(gw->interleaved_block_stride) *
                                         static_cast<uint64_t>(gw->blocks_per_row) : 0u;
            const uint64_t ub = uw ? static_cast<uint64_t>(uw->interleaved_block_stride) *
                                         static_cast<uint64_t>(uw->blocks_per_row) : 0u;
            route_pair_chunk_bytes[rt] = std::max<uint64_t>(1u, gb + ub);
        }
        int a_begin = 0, a_end = 0;
        if (!compute_byte_weighted_range(route_pair_chunk_bytes, route_count, tasks_per_route, a_begin, a_end))
        {
            const int base = activation_tasks / cur_threads;
            const int rem = activation_tasks % cur_threads;
            a_begin = cur_tid * base + std::min(cur_tid, rem);
            a_end = a_begin + base + (cur_tid < rem ? 1 : 0);
        }
        for (int task = a_begin; task < a_end; ++task)
        {
            const int route = task / tasks_per_route;
            const int chunk = task % tasks_per_route;
            const int offset = chunk * columns_per_task;
            const PlanRow g_row = get_gate_row(2 * route);
            const PlanRow u_row = get_gate_row(2 * route + 1);
            const std::uint8_t *u_ptr = nullptr;
            const std::uint8_t *u_hdr = nullptr;
            if (u_row.weights)
            {
                u_ptr = u_row.weights->interleavedBase() + u_row.weights->blockOffset(chunk, 0);
                if (u_row.weights->is_superblock)
                    u_hdr = u_row.weights->interleavedBase() + u_row.weights->superblockHeaderOffset(chunk, 0);
            }
            runPlanRowTileWithNextChunk(g_row, chunk, u_ptr, u_hdr);
            const std::uint8_t *ng_ptr = nullptr;
            const std::uint8_t *ng_hdr = nullptr;
            if (task + 1 < a_end)
            {
                const int nroute = (task + 1) / tasks_per_route;
                const int nchunk = (task + 1) % tasks_per_route;
                const auto *ngw = gate_plans[static_cast<size_t>(2 * nroute)].weights;
                if (ngw)
                {
                    ng_ptr = ngw->interleavedBase() + ngw->blockOffset(nchunk, 0);
                    if (ngw->is_superblock)
                        ng_hdr = ngw->interleavedBase() + ngw->superblockHeaderOffset(nchunk, 0);
                }
            }
            runPlanRowTileWithNextChunk(u_row, chunk, ng_ptr, ng_hdr);
            alignas(64) float values[columns_per_task];
            computeSwiGLU64(g_row.output + offset, u_row.output + offset, values,
                            down_plans[route].weights->numerical_policy, plan.swiglu_limit);
            auto *q8 = activation.data() + route * blocks_per_route + offset / Q8_1Block::BLOCK_SIZE;
            quantize64ValuesToTwoQ8Blocks(values, q8, down_plans[route].weights->numerical_policy, isa);
        }
        ::llaminar2::cpu::retainedTeamBarrier();
    }
    else
    {
        uint64_t gate_row_chunk_bytes[2 * StandaloneMoEOneRowPlan::kMaxRoutes]{};
        bool gate_row_is_q8[2 * StandaloneMoEOneRowPlan::kMaxRoutes]{};
        for (int r = 0; r < gate_row_count; ++r)
        {
            const auto *w = gate_plans[static_cast<size_t>(r)].weights;
            gate_row_chunk_bytes[r] = w
                ? std::max<uint64_t>(1u, static_cast<uint64_t>(w->interleaved_block_stride) *
                                             static_cast<uint64_t>(w->blocks_per_row))
                : 1u;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            gate_row_is_q8[r] = (w != nullptr) && isDirectQ8SubchunkableAVX512(*w);
#endif
        }
        bool gate_handled = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        bool all_gate_q8_subchunk_avx512 =
            (isa >= ISALevel::AVX512 && cur_threads > 1 &&
             gate_tiles < cur_threads * 6 && (gate_tiles % cur_threads) != 0);
        for (int r = 0; r < gate_row_count && all_gate_q8_subchunk_avx512; ++r)
        {
            if (!gate_row_is_q8[r])
                all_gate_q8_subchunk_avx512 = false;
        }
        if (all_gate_q8_subchunk_avx512)
        {
            // Pure Q8_0 coalesced subchunk Gate/Up executor: eliminates the 1.50x wave tail
            // on 72-chunk Qwen4-35B MoE across 28 cores while promoting aligned spans to
            // full 64-col 4-ZMM `tile` and 32-col 2-ZMM `halfchunk32`!
            int all_q8_gate_rows[2 * StandaloneMoEOneRowPlan::kMaxRoutes];
            for (int r = 0; r < gate_row_count; ++r)
                all_q8_gate_rows[r] = r;
            const int total_gate_sub = gate_tiles * 4;
            int g_begin = 0, g_end = 0;
            if (!compute_byte_weighted_range(
                    gate_row_chunk_bytes, gate_row_count, tasks_per_route * 4, g_begin, g_end))
            {
                const int base = total_gate_sub / cur_threads;
                const int rem = total_gate_sub % cur_threads;
                g_begin = cur_tid * base + std::min(cur_tid, rem);
                g_end = g_begin + base + (cur_tid < rem ? 1 : 0);
            }
            execute_coalesced_q8_subchunks(
                all_q8_gate_rows, tasks_per_route, g_begin, g_end,
                [](int, bool) noexcept {}, get_gate_row);
            ::llaminar2::cpu::retainedTeamBarrier();
            gate_handled = true;
        }
        // Heterogeneous mixed-codebook Split-K=4 + coalesced Q8_0 subchunks (UD-Q4_K_XL / UD-Q6_K_XL):
        // Routed rows (Q4_K/Q5_K/Q6_K, partitions=16) run full 64-col 4-ZMM k_split=4 tasks (4 partitions
        // = 16 blocks = 2 full superblocks per task) into immutable splitk_partials, while shared Q8_0
        // rows (partitions=1) run coalesced 4-ZMM/3-ZMM/2-ZMM/1-ZMM subchunks directly into row.output.
        // Byte-weighted partitioning across all `gate_tiles * 4` (288) quarter-tasks cuts peak/mean wave
        // imbalance from 1.34x-1.50x down to ~1.04x with 0-ULP bit-exact ordered reduction!
        if (!gate_handled && isa >= ISALevel::AVX512 && cur_threads > 1 &&
            splitk_partials != nullptr && splitk_partials_capacity > 0 &&
            blocks_per_route <= 64u && gate_tiles < cur_threads * 6 && (gate_tiles % cur_threads) != 0)
        {
            int routed_parts = 0;
            int routed_row_map[2 * StandaloneMoEOneRowPlan::kMaxRoutes];
            int routed_rows_found = 0;
            int shared_q8_rows_found = 0;
            bool hetero_ok = true;
            for (int r = 0; r < gate_row_count; ++r)
            {
                const int p = gate_plans[static_cast<size_t>(r)].partitions;
                if (p == 1 && gate_row_is_q8[r])
                {
                    routed_row_map[r] = -1;
                    ++shared_q8_rows_found;
                }
                else if (p >= 4 && (p % 4) == 0 && (routed_parts == 0 || p == routed_parts))
                {
                    routed_parts = p;
                    routed_row_map[r] = routed_rows_found++;
                }
                else
                {
                    hetero_ok = false;
                    break;
                }
            }
            // Also verify Gate and Up of each route agree on routed vs shared mode.
            for (int rt = 0; hetero_ok && rt < route_count; ++rt)
            {
                if ((routed_row_map[2 * rt] < 0) != (routed_row_map[2 * rt + 1] < 0))
                    hetero_ok = false;
            }
            const int h_parts_per_split = routed_parts / 4;
            const int h_tail_parts = routed_parts - h_parts_per_split;
            const size_t h_slots_per_tile = static_cast<size_t>(h_tail_parts) + 1u;
            const size_t h_routed_tiles = static_cast<size_t>(routed_rows_found) * static_cast<size_t>(tasks_per_route);
            if (!gate_handled && hetero_ok && routed_rows_found > 0 && shared_q8_rows_found > 0 &&
                h_routed_tiles * h_slots_per_tile * columns_per_task <= splitk_partials_capacity)
            {
                uint64_t row_quarter_bytes[2 * StandaloneMoEOneRowPlan::kMaxRoutes]{};
                for (int r = 0; r < gate_row_count; ++r)
                    row_quarter_bytes[r] = std::max<uint64_t>(1u, gate_row_chunk_bytes[r] / 4u);
                const int q_per_row = tasks_per_route * 4;
                const int total_q = gate_tiles * 4;
                constexpr int kMaxHeteroBoundsThreads = 256;
                int h_bounds[kMaxHeteroBoundsThreads + 1];
                const bool have_h_bounds = (cur_threads >= 1 && cur_threads <= kMaxHeteroBoundsThreads);
                int hg_begin = 0, hg_end = 0;
                if (have_h_bounds)
                {
                    const uint64_t b0 = row_quarter_bytes[0];
                    bool uniform = true;
                    uint64_t prefix[2 * StandaloneMoEOneRowPlan::kMaxRoutes + 1];
                    prefix[0] = 0u;
                    for (int g = 0; g < gate_row_count; ++g)
                    {
                        const uint64_t w = row_quarter_bytes[g];
                        if (w != b0) uniform = false;
                        prefix[g + 1] = prefix[g] + w * static_cast<uint64_t>(q_per_row);
                    }
                    if (!uniform)
                    {
                        const uint64_t total_b = prefix[gate_row_count];
                        auto map_b = [&](uint64_t b) noexcept -> int {
                            if (b == 0u) return 0;
                            if (b >= total_b) return total_q;
                            int g = 0;
                            while (g + 1 < gate_row_count && b >= prefix[g + 1]) ++g;
                            const uint64_t w = row_quarter_bytes[g];
                            int local = static_cast<int>((b - prefix[g] + w / 2u) / w);
                            if (local > q_per_row) local = q_per_row;
                            return g * q_per_row + local;
                        };
                        for (int t = 0; t <= cur_threads; ++t)
                            h_bounds[t] = map_b((total_b * static_cast<uint64_t>(t)) / static_cast<uint64_t>(cur_threads));
                    }
                    else
                    {
                        const int base = total_q / cur_threads;
                        const int rem = total_q % cur_threads;
                        for (int t = 0; t <= cur_threads; ++t)
                            h_bounds[t] = t * base + std::min(t, rem);
                    }
                    hg_begin = h_bounds[cur_tid];
                    hg_end = h_bounds[cur_tid + 1];
                }
                else if (!compute_byte_weighted_range(row_quarter_bytes, gate_row_count, q_per_row, hg_begin, hg_end))
                {
                    const int base = total_q / cur_threads;
                    const int rem = total_q % cur_threads;
                    hg_begin = cur_tid * base + std::min(cur_tid, rem);
                    hg_end = hg_begin + base + (cur_tid < rem ? 1 : 0);
                }
                auto is_hetero_chunk_direct = [&](int row_idx, int chunk) noexcept -> bool {
                    if (!have_h_bounds)
                        return false;
                    const int q0 = row_idx * q_per_row + chunk * 4;
                    int lo = 0, hi = cur_threads;
                    while (lo + 1 < hi)
                    {
                        const int mid = (lo + hi) >> 1;
                        if (h_bounds[mid] <= q0) lo = mid;
                        else hi = mid;
                    }
                    return q0 + 4 <= h_bounds[lo + 1];
                };
                for (int st = hg_begin; st < hg_end;)
                {
                    const int row_idx = st / q_per_row;
                    const int rem_s = st % q_per_row;
                    const int chunk = rem_s / 4;
                    const int sub = rem_s % 4;
                    const int rmap = routed_row_map[row_idx];
                    const PlanRow row = get_gate_row(row_idx);
                    if (rmap >= 0)
                    {
                        if (have_h_bounds && sub == 0 && st + 4 <= hg_end)
                        {
                            const std::uint8_t *next_chunk_ptr = nullptr;
                            const std::uint8_t *next_chunk_hdr = nullptr;
                            if (st + 4 < hg_end)
                            {
                                const int nrow = (st + 4) / q_per_row;
                                const int nrem = (st + 4) % q_per_row;
                                const int nchk = nrem / 4;
                                const int nsub = nrem % 4;
                                const auto *nw = gate_plans[static_cast<size_t>(nrow)].weights;
                                const int nbpt = (gate_plans[static_cast<size_t>(nrow)].blocks +
                                                  std::max(1, gate_plans[static_cast<size_t>(nrow)].partitions) - 1) /
                                                 std::max(1, gate_plans[static_cast<size_t>(nrow)].partitions);
                                const int nkb = (routed_row_map[nrow] >= 0) ? (nsub * h_parts_per_split * nbpt) : 0;
                                next_chunk_ptr = nw->interleavedBase() + nw->blockOffset(nchk, nkb);
                                if (nw->is_superblock)
                                    next_chunk_hdr = nw->interleavedBase() + nw->superblockHeaderOffset(nchk, nkb);
                            }
                            runPlanRowTileWithNextChunk(row, chunk, next_chunk_ptr, next_chunk_hdr);
                            st += 4;
                            continue;
                        }
                        if (st + 1 < hg_end)
                        {
                            const int nrow = (st + 1) / q_per_row;
                            const int nrem = (st + 1) % q_per_row;
                            const int nchk = nrem / 4;
                            const int nsub = nrem % 4;
                            const auto *nw = gate_plans[static_cast<size_t>(nrow)].weights;
                            const int nbpt = (gate_plans[static_cast<size_t>(nrow)].blocks +
                                              std::max(1, gate_plans[static_cast<size_t>(nrow)].partitions) - 1) /
                                             std::max(1, gate_plans[static_cast<size_t>(nrow)].partitions);
                            const int nkb = (routed_row_map[nrow] >= 0) ? (nsub * h_parts_per_split * nbpt) : 0;
                            const char *np = reinterpret_cast<const char *>(nw->interleavedBase() + nw->blockOffset(nchk, nkb));
                            _mm_prefetch(np, _MM_HINT_T1);
                            _mm_prefetch(np + 128, _MM_HINT_T1);
                            if (nw->is_superblock)
                            {
                                const char *nh = reinterpret_cast<const char *>(nw->interleavedBase() + nw->superblockHeaderOffset(nchk, nkb));
                                _mm_prefetch(nh, _MM_HINT_T1);
                                _mm_prefetch(nh + 128, _MM_HINT_T1);
                            }
                        }
                        const size_t tile = static_cast<size_t>(rmap) * static_cast<size_t>(tasks_per_route) +
                                            static_cast<size_t>(chunk);
                        const int p_start = sub * h_parts_per_split;
                        const int p_end = p_start + h_parts_per_split;
                        float *tile_base = splitk_partials + tile * h_slots_per_tile * columns_per_task;
                        if (sub == 0)
                        {
                            row.part_range(row, chunk, 0, h_parts_per_split, tile_base, true);
                        }
                        else
                        {
                            float *dst = tile_base +
                                (1u + static_cast<size_t>(p_start - h_parts_per_split)) * columns_per_task;
                            row.part_range(row, chunk, p_start, p_end, dst, false);
                        }
                        ++st;
                    }
                    else
                    {
                        const int avail = std::min(4 - sub, hg_end - st);
                        if (sub == 0 && avail == 4)
                        {
                            const std::uint8_t *next_chunk_ptr = nullptr;
                            if (st + 4 < hg_end)
                            {
                                const int nrow = (st + 4) / q_per_row;
                                const int nrem = (st + 4) % q_per_row;
                                const int nchk = nrem / 4;
                                const auto *nw = gate_plans[static_cast<size_t>(nrow)].weights;
                                next_chunk_ptr = nw->interleavedBase() + nw->blockOffset(nchk, 0);
                            }
                            runPlanRowTileWithNextChunk(row, chunk, next_chunk_ptr);
                            st += 4;
                        }
                        else if ((sub == 0 || sub == 1) && avail >= 3)
                        {
                            runStandaloneQ8ThreeZ48AVX512(row, chunk, sub);
                            st += 3;
                        }
                        else if ((sub == 0 || sub == 2) && avail >= 2)
                        {
                            runStandaloneQ8Halfchunk32AVX512(row, chunk, sub / 2);
                            st += 2;
                        }
                        else
                        {
                            runStandaloneQ8Subchunk16AVX512(row, chunk, sub);
                            ++st;
                        }
                    }
                }
                ::llaminar2::cpu::retainedTeamBarrier();
                const bool multi_route_cache = (plan.route_count * blocks_per_route <= 160u && plan.route_count <= 32u);
                alignas(64) Q8_1Block local_q8_all[160];
                uint32_t prepared_routes_mask = 0u;
                int cached_route = -1;
                run_down_with_route_prep(
                    [&](int route, bool publish_route) {
                        const bool already_cached = multi_route_cache
                            ? ((prepared_routes_mask & (1u << route)) != 0u)
                            : (cached_route == route);
                        Q8_1Block *dst_q8 = multi_route_cache
                            ? (local_q8_all + static_cast<size_t>(route) * blocks_per_route)
                            : local_q8_all;
                        const int g_rmap = routed_row_map[2 * route];
                        if (!already_cached || (publish_route && g_rmap >= 0))
                        {
                            const auto down_policy = down_plans[static_cast<size_t>(route)].weights->numerical_policy;
                            if (g_rmap >= 0)
                            {
                                const int u_rmap = routed_row_map[2 * route + 1];
                                for (int c = 0; c < tasks_per_route; ++c)
                                {
                                    const int offset = c * columns_per_task;
                                    const bool g_direct = is_hetero_chunk_direct(2 * route, c);
                                    const bool u_direct = is_hetero_chunk_direct(2 * route + 1, c);
                                    alignas(64) float g_buf[columns_per_task];
                                    alignas(64) float u_buf[columns_per_task];
                                    const float *g_src = gate_plans[2 * route].output + offset;
                                    const float *u_src = gate_plans[2 * route + 1].output + offset;
                                    if (!g_direct && !u_direct)
                                    {
                                        const size_t gate_tile = static_cast<size_t>(g_rmap) * tasks_per_route + static_cast<size_t>(c);
                                        const size_t up_tile = static_cast<size_t>(u_rmap) * tasks_per_route + static_cast<size_t>(c);
                                        foldOrdered64FloatsPairRange(
                                            g_buf, splitk_partials + gate_tile * h_slots_per_tile * columns_per_task,
                                            u_buf, splitk_partials + up_tile * h_slots_per_tile * columns_per_task,
                                            h_tail_parts, isa);
                                        if (publish_route)
                                        {
                                            std::memcpy(gate_plans[2 * route].output + offset, g_buf, sizeof(g_buf));
                                            std::memcpy(gate_plans[2 * route + 1].output + offset, u_buf, sizeof(u_buf));
                                        }
                                        g_src = g_buf;
                                        u_src = u_buf;
                                    }
                                    else
                                    {
                                        if (!g_direct)
                                        {
                                            const size_t gate_tile = static_cast<size_t>(g_rmap) * tasks_per_route + static_cast<size_t>(c);
                                            foldOrdered64FloatsSingleRange(
                                                g_buf, splitk_partials + gate_tile * h_slots_per_tile * columns_per_task,
                                                h_tail_parts, isa);
                                            if (publish_route)
                                                std::memcpy(gate_plans[2 * route].output + offset, g_buf, sizeof(g_buf));
                                            g_src = g_buf;
                                        }
                                        if (!u_direct)
                                        {
                                            const size_t up_tile = static_cast<size_t>(u_rmap) * tasks_per_route + static_cast<size_t>(c);
                                            foldOrdered64FloatsSingleRange(
                                                u_buf, splitk_partials + up_tile * h_slots_per_tile * columns_per_task,
                                                h_tail_parts, isa);
                                            if (publish_route)
                                                std::memcpy(gate_plans[2 * route + 1].output + offset, u_buf, sizeof(u_buf));
                                            u_src = u_buf;
                                        }
                                    }
                                    alignas(64) float values[columns_per_task];
                                    computeSwiGLU64(g_src, u_src, values, down_policy, plan.swiglu_limit);
                                    quantize64ValuesToTwoQ8Blocks(values, dst_q8 + c * 2, down_policy, isa);
                                }
                            }
                            else
                            {
                                const auto &g_row = gate_plans[static_cast<size_t>(2 * route)];
                                const auto &u_row = gate_plans[static_cast<size_t>(2 * route + 1)];
                                for (int c = 0; c < tasks_per_route; ++c)
                                {
                                    const int offset = c * columns_per_task;
                                    alignas(64) float values[columns_per_task];
                                    computeSwiGLU64(g_row.output + offset, u_row.output + offset, values,
                                                    down_policy, plan.swiglu_limit);
                                    quantize64ValuesToTwoQ8Blocks(values, dst_q8 + c * 2, down_policy, isa);
                                }
                            }
                            if (multi_route_cache)
                                prepared_routes_mask |= (1u << route);
                            else
                                cached_route = route;
                        }
                        if (publish_route)
                        {
                            std::memcpy(
                                activation.data() + static_cast<size_t>(route) * blocks_per_route,
                                dst_q8,
                                blocks_per_route * sizeof(Q8_1Block));
                        }
                    },
                    [&](int route) noexcept {
                        PlanRow local_down = down_plans[static_cast<size_t>(route)];
                        local_down.input = multi_route_cache
                            ? (local_q8_all + static_cast<size_t>(route) * blocks_per_route)
                            : local_q8_all;
                        return local_down;
                    });
                ::llaminar2::cpu::retainedTeamBarrier();
                return true;
            }
        }
#endif
        if (!gate_handled)
        {
            int g_begin = 0, g_end = 0;
            if (compute_byte_weighted_range(
                    gate_row_chunk_bytes, gate_row_count, tasks_per_route, g_begin, g_end))
            {
                for (int task = g_begin; task < g_end; ++task)
                {
                    const int row_idx = task / tasks_per_route;
                    const int chunk = task % tasks_per_route;
                    const PlanRow row = get_gate_row(row_idx);
                    row.tile(row, chunk);
                }
                ::llaminar2::cpu::retainedTeamBarrier();
            }
            else
            {
#pragma omp for schedule(static) nowait
                for (int task = 0; task < gate_tiles; ++task)
                {
                    const int chunk = task / gate_row_count;
                    const int row_idx = task % gate_row_count;
                    const PlanRow row = get_gate_row(row_idx);
                    row.tile(row, chunk);
                }
                ::llaminar2::cpu::retainedTeamBarrier();
            }
        }
        if (blocks_per_route <= 64u)
        {
            const bool multi_route_cache = (plan.route_count * blocks_per_route <= 160u && plan.route_count <= 32u);
            alignas(64) Q8_1Block local_q8_all[160];
            uint32_t prepared_routes_mask = 0u;
            int cached_route = -1;
            run_down_with_route_prep(
                [&](int route, bool publish_route) {
                    const bool already_cached = multi_route_cache
                        ? ((prepared_routes_mask & (1u << route)) != 0u)
                        : (cached_route == route);
                    Q8_1Block *dst_q8 = multi_route_cache
                        ? (local_q8_all + static_cast<size_t>(route) * blocks_per_route)
                        : local_q8_all;
                    if (!already_cached)
                    {
                        const auto &g_row = gate_plans[static_cast<size_t>(2 * route)];
                        const auto &u_row = gate_plans[static_cast<size_t>(2 * route + 1)];
                        const auto down_policy = down_plans[static_cast<size_t>(route)].weights->numerical_policy;
                        for (int c = 0; c < tasks_per_route; ++c)
                        {
                            const int off = c * columns_per_task;
                            alignas(64) float values[columns_per_task];
                            computeSwiGLU64(g_row.output + off, u_row.output + off, values, down_policy, plan.swiglu_limit);
                            quantize64ValuesToTwoQ8Blocks(values, dst_q8 + c * 2, down_policy, isa);
                        }
                        if (multi_route_cache)
                            prepared_routes_mask |= (1u << route);
                        else
                            cached_route = route;
                    }
                    if (publish_route)
                    {
                        std::memcpy(
                            activation.data() + static_cast<size_t>(route) * blocks_per_route,
                            dst_q8,
                            blocks_per_route * sizeof(Q8_1Block));
                    }
                },
                [&](int route) noexcept {
                    PlanRow local_down = down_plans[static_cast<size_t>(route)];
                    local_down.input = multi_route_cache
                        ? (local_q8_all + static_cast<size_t>(route) * blocks_per_route)
                        : local_q8_all;
                    return local_down;
                });
            ::llaminar2::cpu::retainedTeamBarrier();
            return true;
        }
#pragma omp for schedule(static) nowait
        for (int task = 0; task < activation_tasks; ++task)
        {
            const int chunk = task / route_count;
            const int route = task % route_count;
            const int offset = chunk * columns_per_task;
            alignas(64) float values[columns_per_task];
            computeSwiGLU64(gate_plans[2 * route].output + offset,
                gate_plans[2 * route + 1].output + offset, values,
                down_plans[route].weights->numerical_policy, plan.swiglu_limit);
            auto *q8 = activation.data() + route * blocks_per_route + offset / Q8_1Block::BLOCK_SIZE;
            quantize64ValuesToTwoQ8Blocks(values, q8, down_plans[route].weights->numerical_policy, isa);
        }
        ::llaminar2::cpu::retainedTeamBarrier();
    }
    run_down_plans();
    return true;
}

bool CPUNativeQuantisedGemmKernel::executeStandaloneMoEOneRowInTeam(
    std::span<const BatchedPrequantizedProjectionDesc> gate,
    std::span<const BatchedPrequantizedProjectionDesc> down,
    std::span<Q8_1Block> activation,
    int hidden, int intermediate,
    float *splitk_partials, size_t splitk_partials_capacity,
    float swiglu_limit)
{
    StandaloneMoEOneRowPlan plan{};
    if (!prepareStandaloneMoEOneRowPlan(
            plan, gate, down, hidden, intermediate,
            std::max(1, omp_get_num_threads()), activeISALevel(),
            splitk_partials ? splitk_partials_capacity : 0u, swiglu_limit))
        return false;
    return executePreparedStandaloneMoEOneRowInTeam(
        plan, activation, splitk_partials, splitk_partials_capacity);
}
} // namespace llaminar2::cpu::native_quantised
