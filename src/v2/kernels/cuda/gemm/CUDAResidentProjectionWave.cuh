/**
 * @file CUDAResidentProjectionWave.cuh
 * @brief Participant-local projection work shared by cooperative CUDA programs.
 *
 * A wave joins all producers of one live K32 bank before preserving the
 * original ordered output tile contracts. It neither owns an allocation nor
 * records a launch, so its work can be composed inside a retained program.
 */
#pragma once

#include "CUDADenseK32Activation.cuh"
#include "CUDANativeQuantisedResidentBK64.cuh"
#include "CUDAOriginalDecodeProjection.h"
#include "CUDAOriginalFloatingProjectionTile.cuh"
#include "CUDAResidentFixedKPairedTile.cuh"
#include "CUDAResidentPositionMajorFloatingTile.cuh"

#include <cooperative_groups.h>
#include <limits>
#include <stdexcept>

namespace llaminar2::cuda::resident_projection
{
    namespace bk = ::llaminar2::cuda::prefill;
    namespace fixed_double = ::llaminar2::cuda::resident_fixed_k_double;
    namespace fp = ::llaminar2::cuda::floating_projection;
    namespace dense = ::llaminar2::cuda::retained_projection;
    using ProjectionEncoding = ::llaminar2::cuda::FloatingDecodeProjection::Encoding;

    constexpr unsigned kResidentProjectionThreads = bk::ResidentBK64Geometry::threads;
    constexpr unsigned kResidentProjectionWarps = kResidentProjectionThreads / 32u;
    /** @brief Live FP32 input rows that share each staged K tile of a native floating projection. */
    constexpr unsigned kResidentFloatingRows = 8u;
    /** @brief Output columns of one floating tile: every warp of the CTA owns exactly one. */
    constexpr unsigned kResidentFloatingColumns = kResidentProjectionWarps;
    /** @brief Original K-chain partitions carried by one lane (original threads L, L+32, ..., L+224). */
    constexpr unsigned kResidentFloatingLaneParts = kResidentProjectionThreads / 32u;
    static_assert(kResidentProjectionThreads == fp::kOriginalBlockThreads);

    /** @brief Borrowed arena bank for the active wave; lifetime is bounded by the surrounding grid joins. */
    using bk::ResidentDenseK32Bank;

    /**
     * @brief CTA-owned FP32 activation stage for the resident ingress query bottleneck.
     *
     * Four row words for the same K index are adjacent in each of two aligned
     * planes. Global reads still coalesce along K; each lane now issues two
     * shared vector stores and reads two vectors per original weight partition.
     * Vector memory operations only move FP32 bits: each lane consumes the same
     * (row, K) word in the same increasing-K chain and ordered FP32 fold.
     * The caller's existing two CTA joins delimit every write/read epoch;
     * this stage owns neither a new buffer nor a synchronization edge.
     */
    struct ResidentRowVectorStage
    {
        static_assert(kResidentFloatingRows == 8u);
        float4 words[2][kResidentProjectionThreads];

        __device__ __forceinline__ void store(unsigned k, const float (&row)[kResidentFloatingRows])
        {
#pragma unroll
            for (unsigned plane = 0; plane < 2; ++plane)
            {
                const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(&words[plane][k]));
                const auto *v = row + 4u * plane;
                asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};"
                    :: "r"(addr), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
            }
        }

        __device__ __forceinline__ float4 load(unsigned plane, unsigned k) const
        {
            const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(&words[plane][k]));
            float4 v;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
            return v;
        }
    };
    static_assert(alignof(ResidentRowVectorStage) == 16u);
    static_assert(sizeof(ResidentRowVectorStage) == kResidentFloatingRows * kResidentProjectionThreads * sizeof(float));

    /** @brief Exclusive scratch reused only after all threads finish the preceding tile. */
    union ResidentProjectionScratch
    {
        bk::ResidentBK64Scratch packed;
        float floating[kResidentFloatingRows][kResidentProjectionThreads];
        ResidentRowVectorStage rowVectors;
        fixed_double::wide::Scratch doubleWide;
        fixed_double::wide::PairedScratch doublePaired;
        position_major::Stage positionMajor;
    };
    // The FP64 cp.async ring is the largest member; the packed and floating tiles reuse its prefix
    // and the position-major tree stage occupies exactly the same bytes.
    static_assert(sizeof(ResidentProjectionScratch) == sizeof(fixed_double::wide::Scratch));
    static_assert(sizeof(position_major::Stage) == sizeof(fixed_double::wide::Scratch));
    static_assert(position_major::kRows == kResidentFloatingRows && position_major::kColumns == kResidentFloatingColumns &&
        position_major::kChains == kResidentProjectionThreads);

    /**
     * @brief Delivery form of an FP32-weight floating tile; both forms have the identical cell arithmetic.
     * @details WarpColumn is the shared-staged tile below. PositionMajor is
     * CUDAResidentPositionMajorFloatingTile.cuh (register chains, no K-loop joins),
     * selected by owners whose register budget admits its register chains. FP16 and BF16
     * weights always use their WarpColumn or row-vector members. The owner also
     * fixes the position-major operand delivery (pass rows and register lookahead),
     * which changes no chain or tree. CompactWarpColumn shares the floating
     * chain body across all three encodings in a large resident program.
     */
    enum class ResidentFloatingTileForm : std::uint8_t { WarpColumn, PositionMajor, CompactWarpColumn };
    static_assert(alignof(ResidentProjectionScratch) == alignof(fixed_double::wide::Scratch));

    /** @brief Four legal representations of an original prepared output. */
    enum class ResidentProjectionEncoding : std::uint8_t { Packed, F32, F16, BF16 };

    /** @brief One immutable projection tile source in a same-input wave. */
    struct ResidentProjection
    {
        bk::ResidentBK64Projection packed{};
        const void *floating = nullptr;
        float *output = nullptr;
        unsigned columns = 0;
        ResidentProjectionEncoding kind = ResidentProjectionEncoding::Packed;
    };

    /** @brief The fixed architectural roles may share only a common original input. */
    template<unsigned Slots> struct ResidentProjectionWave
    {
        static constexpr unsigned capacity = Slots;
        ResidentProjection projections[Slots]{};
        const float *input = nullptr;
        unsigned count = 0;
        unsigned reduction = 0;
        bool packs = false;
        /**
         * Counted Hopper prefill only: BF16 weights use the fixed-K64 FP64
         * partition policy (CUDAResidentFixedKDoubleTile.cuh) instead of the
         * original FP32 chain. Host preparation sets it; decode, draft and
         * verifier waves never do. The prefix-cache identity names the policy.
         */
        bool fixedKDouble = false;
    };

    /** @return Whether every packed projection belongs to the exact Q8_0 dense tile domain. */
    template<unsigned Slots>
    [[nodiscard]] bool waveUsesOnlyQ8PackedTiles(const ResidentProjectionWave<Slots> &wave) noexcept
    {
        if (wave.count > Slots) return false;
        for (unsigned i = 0; i < wave.count; ++i)
        {
            const auto &p = wave.projections[i];
            if (p.kind == ResidentProjectionEncoding::Packed && !bk::canUseResidentQ8Tile(p.packed.weights))
                return false;
        }
        return true;
    }

    /** @return Positive live output tiles for the exact prepared representation. */
    __device__ __host__ inline unsigned residentProjectionTiles(const ResidentProjection &p, unsigned rows,
        bool fixedKDouble = false)
    {
        if (fixedKDouble && p.kind == ResidentProjectionEncoding::BF16)
            return bk::residentBK64Tiles(rows, fixed_double::wide::rows) *
                bk::residentBK64Tiles(p.columns, fixed_double::wide::columns);
        if (p.kind == ResidentProjectionEncoding::Packed)
            return bk::residentBK64Tiles(rows, bk::ResidentBK64Geometry::rows) *
                bk::residentBK64Tiles(p.columns, bk::ResidentBK64Geometry::columns);
        return bk::residentBK64Tiles(rows, kResidentFloatingRows) *
            bk::residentBK64Tiles(p.columns, kResidentFloatingColumns);
    }

    /** @return Live task count whose wider role limits a useful resident launch. */
    template<unsigned Slots>
    __device__ __host__ unsigned residentProjectionWavePeak(const ResidentProjectionWave<Slots> &wave, unsigned rows)
    {
        unsigned work = 0;
        for (unsigned i = 0; i < wave.count; ++i) work += residentProjectionTiles(wave.projections[i], rows, wave.fixedKDouble);
        const auto packCTAs = wave.packs ? bk::residentBK64Tiles(rows * (wave.reduction / 32u), kResidentProjectionWarps) : 0u;
        return work > packCTAs ? work : packCTAs;
    }

    /**
     * @brief Publish one tile of up to eight live rows by eight columns of a native floating projection.
     * @param readWeight Decode an original native weight at its linear offset, with exact FP32 expansion.
     * @tparam Input Callable returning the original FP32 activation at (row, k).
     * @param p Original prepared weight and FP32 destination.
     * @param input Original input expression, evaluated once per live (row, k) of the tile.
     * @param reduction Positive original K.
     * @param firstRow First live row of the tile. @param liveRows Live rows in [1, 8].
     * @param firstColumn First output column of the tile; columns at or beyond N are not owned.
     * @param tile CTA-exclusive staging for the current 256-wide K step of the live rows.
     * @details Arithmetic is that of fp::originalBlockDot for every cell. Lane L of a
     * warp carries the eight K chains of original threads L, L+32, ..., L+224, each
     * visiting K with stride 256 in ascending order with one fused multiply-add per
     * term. Its register reduction reproduces original strides 128, 64 and 32, and the
     * warp shuffle reproduces strides 16 to 1. Staging changes which thread fetches an
     * activation, never which chain consumes it: each activation is fetched once per
     * tile instead of once per column, and each weight once per tile instead of once
     * per row. A K tail skips the absent term rather than adding a padded zero.
     *
     * All 256 threads enter and meet both barriers of every K step, including warps
     * beyond the last column. Inactive rows are neither read nor published; their
     * staged zero and unused chains never reach an output. No barrier follows the
     * publication: the last K step already joined every reader of the tile.
     */
    template<bool GroupRowLoads, class Input, class Reader>
    __device__ __forceinline__ void publishFloatingChains(const ResidentProjection &p, Input input,
        unsigned reduction, unsigned firstRow, unsigned liveRows, unsigned firstColumn,
        float (&tile)[kResidentFloatingRows][kResidentProjectionThreads], Reader readWeight)
    {
        const unsigned thread = threadIdx.x, lane = thread & 31u;
        const unsigned column = firstColumn + thread / 32u;
        const bool owns = column < p.columns;
        const auto weight = static_cast<std::size_t>(column) * reduction;
        float chains[kResidentFloatingRows][kResidentFloatingLaneParts] = {};
        // Register prefetch of the next K step's activations and weights; the
        // staged values, their consumers and every chain's order are unchanged.
        float act[kResidentFloatingRows], w[kResidentFloatingLaneParts];
        const auto fetch = [&](unsigned start) {
            const unsigned k = start + thread;
#pragma unroll
            for (unsigned r = 0u; r < kResidentFloatingRows; ++r)
                act[r] = r < liveRows && k < reduction ? input(firstRow + r, k) : 0.0f;
#pragma unroll
            for (unsigned part = 0u; part < kResidentFloatingLaneParts; ++part)
            {
                const unsigned staged = lane + part * 32u;
                w[part] = owns && start + staged < reduction ? readWeight(weight + start + staged) : 0.0f;
            }
        };
        fetch(0u);
        for (unsigned start = 0u; start < reduction; start += kResidentProjectionThreads)
        {
#pragma unroll
            for (unsigned r = 0u; r < kResidentFloatingRows; ++r)
                tile[r][thread] = act[r];
            float current[kResidentFloatingLaneParts];
#pragma unroll
            for (unsigned part = 0u; part < kResidentFloatingLaneParts; ++part) current[part] = w[part];
            __syncthreads();
            if (start + kResidentProjectionThreads < reduction) fetch(start + kResidentProjectionThreads);
            if (owns)
            {
#pragma unroll
                for (unsigned part = 0u; part < kResidentFloatingLaneParts; ++part)
                {
                    const unsigned staged = lane + part * 32u;
                    if (start + staged < reduction)
                    {
                        if constexpr (GroupRowLoads)
                        {
                            static_assert(kResidentFloatingRows == 8u);
                            float a0 = tile[0][staged], a1 = tile[1][staged];
                            float a2 = tile[2][staged], a3 = tile[3][staged];
                            float a4 = tile[4][staged], a5 = tile[5][staged];
                            float a6 = tile[6][staged], a7 = tile[7][staged];
                            // Expose all independent shared loads before their consumers.
                            // The issue boundary does not change any chain's K order.
                            asm volatile("" : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3),
                                              "+f"(a4), "+f"(a5), "+f"(a6), "+f"(a7));
                            chains[0][part] += a0 * current[part];
                            chains[1][part] += a1 * current[part];
                            chains[2][part] += a2 * current[part];
                            chains[3][part] += a3 * current[part];
                            chains[4][part] += a4 * current[part];
                            chains[5][part] += a5 * current[part];
                            chains[6][part] += a6 * current[part];
                            chains[7][part] += a7 * current[part];
                        }
                        else
                        {
#pragma unroll
                            for (unsigned r = 0u; r < kResidentFloatingRows; ++r)
                                chains[r][part] += tile[r][staged] * current[part];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (!owns) return;
#pragma unroll
        for (unsigned r = 0u; r < kResidentFloatingRows; ++r)
        {
            if (r >= liveRows) break;
            // Original pairings: (L, L+128), (L+64, L+192), (L+32, L+160), (L+96, L+224).
            const float low = (chains[r][0] + chains[r][4]) + (chains[r][2] + chains[r][6]);
            const float high = (chains[r][1] + chains[r][5]) + (chains[r][3] + chains[r][7]);
            float result = low + high;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, stride);
            if (!lane) p.output[static_cast<std::size_t>(firstRow + r) * p.columns + column] = result;
        }
    }

    /** @brief Fixed-reader specialization for programs with separate floating tile bodies. */
    template<fp::NativeWeight Format, bool GroupRowLoads = false, class Input>
    __device__ __forceinline__ void publishResidentFloatingTile(const ResidentProjection &p, Input input,
        unsigned reduction, unsigned firstRow, unsigned liveRows, unsigned firstColumn,
        float (&tile)[kResidentFloatingRows][kResidentProjectionThreads])
    {
        publishFloatingChains<GroupRowLoads>(p, input, reduction, firstRow, liveRows, firstColumn, tile,
            [&](std::size_t offset) { return fp::readWeight<Format>(p.floating, offset); });
    }

    /**
     * @brief Publish a normalized BF16 ingress tile from the original contiguous FP32 row bank.
     * @tparam Interior The CTA owns all eight rows and columns; edge tiles use the same vector stage with live bounds.
     * @details Each thread carries the same 8 × 8 FP32 chains as the original
     * floating tile. Full K steps admit all their terms once at the CTA level;
     * only the final incomplete step can omit a term. This keeps K predicates
     * out of the vector-load/FMA group of the complete steps. In all steps the
     * same BF16 word expands into the same original lane partition, with the
     * same FP32 fused update and ordered fold. The two K-step CTA joins bound
     * the shared vector stage before reuse, including on an edge tile.
     */
    template<bool Interior>
    __device__ __forceinline__ void publishResidentNormalizedBF16Tile(const ResidentProjection &p, const float *input,
        unsigned reduction, unsigned firstRow, unsigned liveRows, unsigned firstColumn, ResidentRowVectorStage &tile)
    {
        constexpr unsigned step = kResidentProjectionThreads;
        constexpr unsigned parts = kResidentFloatingLaneParts;
        const unsigned thread = threadIdx.x, lane = thread & 31u;
        const unsigned column = firstColumn + thread / 32u;
        const bool owns = Interior || column < p.columns;
        const auto *x = input + static_cast<std::size_t>(firstRow) * reduction;
        const auto *w = static_cast<const std::uint16_t *>(p.floating);
        const auto weightOffset = static_cast<std::size_t>(column) * reduction;
        float chains[kResidentFloatingRows][parts] = {};
        float act[kResidentFloatingRows], weights[parts];

        const auto fetch = [&]<bool Tail>(unsigned start, unsigned remaining) {
#pragma unroll
            for (unsigned r = 0u; r < kResidentFloatingRows; ++r)
                act[r] = (Interior || r < liveRows) && (!Tail || thread < remaining)
                    ? x[static_cast<std::size_t>(r) * reduction + start + thread] : 0.0f;
#pragma unroll
            for (unsigned part = 0u; part < parts; ++part)
            {
                const unsigned k = lane + part * 32u;
                weights[part] = owns && (!Tail || k < remaining)
                    ? fp::readWeight<fp::NativeWeight::BF16>(w, weightOffset + start + k) : 0.0f;
            }
        };
        const auto accumulate = [&]<bool Tail>(const float (&current)[parts], unsigned remaining) {
            if (owns)
            {
#pragma unroll
                for (unsigned part = 0u; part < parts; ++part)
                {
                    const unsigned k = lane + part * 32u;
                    if (!Tail || k < remaining)
                    {
#pragma unroll
                        for (unsigned plane = 0u; plane < 2u; ++plane)
                        {
                            const auto v = tile.load(plane, k);
                            const auto r = 4u * plane;
                            const auto b = current[part];
                            chains[r][part] = __fmaf_rn(v.x, b, chains[r][part]);
                            chains[r + 1u][part] = __fmaf_rn(v.y, b, chains[r + 1u][part]);
                            chains[r + 2u][part] = __fmaf_rn(v.z, b, chains[r + 2u][part]);
                            chains[r + 3u][part] = __fmaf_rn(v.w, b, chains[r + 3u][part]);
                        }
                    }
                }
            }
        };
        const auto stepTile = [&]<bool Tail>(unsigned start, unsigned fullEnd, unsigned remaining) {
            tile.store(thread, act);
            float current[parts];
#pragma unroll
            for (unsigned part = 0u; part < parts; ++part) current[part] = weights[part];
            __syncthreads();
            if constexpr (!Tail)
                if (start + step < fullEnd) fetch.template operator()<false>(start + step, step);
            accumulate.template operator()<Tail>(current, remaining);
            __syncthreads();
        };
        const unsigned tail = reduction % step, fullEnd = reduction - tail;
        if (fullEnd)
        {
            fetch.template operator()<false>(0u, step);
#pragma unroll 1
            for (unsigned start = 0u; start < fullEnd; start += step)
                stepTile.template operator()<false>(start, fullEnd, step);
        }
        if (tail)
        {
            fetch.template operator()<true>(fullEnd, tail);
            stepTile.template operator()<true>(fullEnd, fullEnd, tail);
        }
        if (!owns) return;
#pragma unroll
        for (unsigned r = 0u; r < kResidentFloatingRows; ++r)
        {
            if (!Interior && r >= liveRows) break;
            const float low = (chains[r][0] + chains[r][4]) + (chains[r][2] + chains[r][6]);
            const float high = (chains[r][1] + chains[r][5]) + (chains[r][3] + chains[r][7]);
            float result = low + high;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, stride);
            if (!lane) p.output[static_cast<std::size_t>(firstRow + r) * p.columns + column] = result;
        }
    }

    /** @brief Architectural slots that own the row-vector stage of a sealed matrix wave. */
    struct ResidentRowVectorSlots
    {
        unsigned mask = 0u;

        __device__ __forceinline__ bool contains(unsigned slot) const { return (mask & (1u << slot)) != 0u; }
    };

    /** @brief Publish original dense projections with an already joined K32 bank when packed. */
    template<bk::ResidentBK64TileDomain Domain = bk::ResidentBK64TileDomain::AllCodebooks, bool GroupRowLoads = false,
        ResidentFloatingTileForm Form = ResidentFloatingTileForm::WarpColumn, position_major::Delivery DeliveryPolicy = position_major::Delivery{},
        class Wave, class Input>
    __device__ __forceinline__ void publishResidentProjectionWaveTiles(const Wave &wave,
        ResidentDenseK32Bank bank, unsigned rows, ResidentProjectionScratch &scratch, cooperative_groups::grid_group grid,
        Input input, const float *matrixInput = nullptr, ResidentRowVectorSlots vectors = {})
    {
        static_assert(Wave::capacity <= std::numeric_limits<unsigned>::digits);
        unsigned begin = 0;
        for (unsigned i = 0u; i < wave.count; ++i)
        {
            const auto &p = wave.projections[i];
            const unsigned total = residentProjectionTiles(p, rows, wave.fixedKDouble), end = begin + total;
            const bool vectorStage = vectors.contains(i);
            const bool fixed = wave.fixedKDouble && p.kind == ResidentProjectionEncoding::BF16;
            // The FP64 leaf stages a row-major FP32 bank; an expression input
            // must be materialized by the caller before this wave.
            if (fixed && !matrixInput) __trap();
            const unsigned first = (blockIdx.x + gridDim.x - begin % gridDim.x) % gridDim.x;
            for (unsigned task = begin + first; task < end; task += gridDim.x)
            {
                const unsigned tile = task - begin;
                if (fixed)
                {
                    const auto cols = bk::residentBK64Tiles(p.columns, fixed_double::wide::columns);
                    const unsigned firstRow = tile / cols * fixed_double::wide::rows;
                    const unsigned remaining = rows - firstRow;
                    const fixed_double::Projection matrix{.activation = matrixInput, .weight = p.floating,
                        .output = p.output, .columns = p.columns, .reduction = wave.reduction,
                        .activation_stride = wave.reduction, .output_stride = p.columns};
                    // Ends after its last K-block barrier: scratch is free for the next task.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 900
                    (void)matrix; (void)remaining;
                    __trap(); // fixedKDouble is bound only on counted sm_90.
#else
                    fixed_double::wide::bf16Tile(matrix, firstRow,
                        remaining < fixed_double::wide::rows ? remaining : fixed_double::wide::rows,
                        tile % cols * fixed_double::wide::columns, scratch.doubleWide);
#endif
                }
                else if (p.kind == ResidentProjectionEncoding::Packed)
                {
                    const auto cols = bk::residentBK64Tiles(p.columns, bk::ResidentBK64Geometry::columns);
                    bk::publishResidentBK64Tile<Domain>(p.packed, bank.codes, bank.scales, static_cast<int>(rows), tile / cols,
                        tile % cols, scratch.packed);
                }
                else
                {
                    const auto cols = bk::residentBK64Tiles(p.columns, kResidentFloatingColumns);
                    const unsigned firstRow = tile / cols * kResidentFloatingRows;
                    const unsigned firstColumn = tile % cols * kResidentFloatingColumns;
                    const unsigned remaining = rows - firstRow;
                    const unsigned liveRows = remaining < kResidentFloatingRows ? remaining : kResidentFloatingRows;
                    if constexpr (Form == ResidentFloatingTileForm::CompactWarpColumn)
                    {
                        // The encoding is CTA-uniform. Only the weight expansion
                        // varies; retain one K schedule and reduction tree.
                        if (!vectorStage || p.kind != ResidentProjectionEncoding::BF16)
                        {
                            publishFloatingChains<GroupRowLoads>(p, input, wave.reduction, firstRow, liveRows,
                                firstColumn, scratch.floating, [&](std::size_t offset) {
                                    using F = fp::NativeWeight;
                                    return p.kind == ResidentProjectionEncoding::F32 ? fp::readWeight<F::FP32>(p.floating, offset) :
                                        p.kind == ResidentProjectionEncoding::F16 ? fp::readWeight<F::FP16>(p.floating, offset) :
                                        fp::readWeight<F::BF16>(p.floating, offset);
                                });
                            continue;
                        }
                    }
                    switch (p.kind)
                    {
                    case ResidentProjectionEncoding::F32:
                        if constexpr (Form == ResidentFloatingTileForm::PositionMajor)
                        {
                            // Reads the row-major original input directly; an expression input has no rows to clamp.
                            if (!matrixInput) __trap();
                            position_major::publishTile<FullBlockPhase, DeliveryPolicy>(static_cast<const float *>(p.floating), p.output, p.columns,
                                matrixInput, wave.reduction, firstRow, liveRows, firstColumn, scratch.positionMajor);
                        }
                        else
                            publishResidentFloatingTile<fp::NativeWeight::FP32, GroupRowLoads>(p, input, wave.reduction, firstRow, liveRows, firstColumn, scratch.floating);
                        break;
                    case ResidentProjectionEncoding::F16: publishResidentFloatingTile<fp::NativeWeight::FP16>(p, input, wave.reduction, firstRow, liveRows, firstColumn, scratch.floating); break;
                    case ResidentProjectionEncoding::BF16:
                        if (vectorStage)
                        {
                            // The binder seals positive contiguous N/K, with scalar global
                            // accesses. Only shared scratch requires vector alignment.
                            // Interior and edge CTAs use the same FP32 row-vector stage;
                            // only the latter retains row/column masks.
                            if (liveRows == kResidentFloatingRows && p.columns - firstColumn >= kResidentFloatingColumns)
                                publishResidentNormalizedBF16Tile<true>(p, matrixInput, wave.reduction, firstRow,
                                    liveRows, firstColumn, scratch.rowVectors);
                            else
                                publishResidentNormalizedBF16Tile<false>(p, matrixInput, wave.reduction, firstRow,
                                    liveRows, firstColumn, scratch.rowVectors);
                            break;
                        }
                        publishResidentFloatingTile<fp::NativeWeight::BF16>(p, input, wave.reduction, firstRow,
                            liveRows, firstColumn, scratch.floating);
                        break;
                    default: __trap();
                    }
                }
            }
            begin = end;
        }
        grid.sync();
    }

    /** @brief Quantize original live rows into the owner-provided K32 bank. */
    __device__ __forceinline__ void publishResidentDenseK32(const float *input, unsigned reduction, unsigned rows,
        ResidentDenseK32Bank bank, cooperative_groups::grid_group grid)
    {
        const auto packets = rows * (reduction / 32u);
        const auto lane = threadIdx.x & 31u;
        for (auto k = blockIdx.x * kResidentProjectionWarps + threadIdx.x / 32u;
             k < packets; k += gridDim.x * kResidentProjectionWarps)
        {
            const auto offset = static_cast<std::size_t>(k) * 32u;
            dense::quantizeDenseK32Warp(input[offset + lane], bank.codes + offset, bank.scales + k, lane);
        }
        grid.sync();
    }

    /** @brief Publish the original common K32 bank and disjoint output tiles of one regular dense wave. */
    template<bk::ResidentBK64TileDomain Domain = bk::ResidentBK64TileDomain::AllCodebooks, bool GroupRowLoads = false,
        ResidentFloatingTileForm Form = ResidentFloatingTileForm::WarpColumn, position_major::Delivery DeliveryPolicy = position_major::Delivery{},
        unsigned Slots>
    __device__ __forceinline__ void publishResidentProjectionWave(const ResidentProjectionWave<Slots> &wave,
        ResidentDenseK32Bank bank, unsigned rows, ResidentProjectionScratch &scratch, cooperative_groups::grid_group grid,
        ResidentRowVectorSlots vectors = {})
    {
        if (wave.packs) publishResidentDenseK32(wave.input, wave.reduction, rows, bank, grid);
        publishResidentProjectionWaveTiles<Domain, GroupRowLoads, Form, DeliveryPolicy>(wave, bank, rows, scratch, grid,
            [&](unsigned r, unsigned k) { return wave.input[static_cast<std::size_t>(r) * wave.reduction + k]; },
            wave.input, vectors);
    }

    /** @brief Bind a prepared projection and reject inconsistent wave ownership and flattened extent. */
    template<unsigned Slots> void bindResidentProjection(ResidentProjectionWave<Slots> &wave, DeviceId device,
        const DecodeProjectionWeights &weights, float *output, int columns, unsigned rows)
    {
        // Bound the complete flattened work domain, not only the newest leaf.
        // The carried task ordinal and the device prefix fit the same checked ABI.
        std::uint64_t width = static_cast<unsigned>(columns);
        for (unsigned i = 0u; i < wave.count && i < Slots; ++i) width += wave.projections[i].columns;
        if (wave.count >= Slots || !wave.input || !wave.reduction || !output || output == wave.input || columns <= 0 ||
            !rows || width > static_cast<unsigned>(std::numeric_limits<int>::max()) / rows)
            throw std::invalid_argument("CUDA resident prefill projection cannot represent its original positive matrix geometry");
        auto &target = wave.projections[wave.count++];
        target.output = output;
        target.columns = static_cast<unsigned>(columns);
        if (const auto *w = std::get_if<::llaminar2::cuda::NativeDecodeProjection>(&weights))
        {
            if (w->weights.n != columns || w->weights.k != static_cast<int>(wave.reduction))
                throw std::invalid_argument("CUDA resident prefill packed matrix disagrees with its original wave");
            target.packed = bk::prepareResidentBK64Projection(device, w->weights, output);
            wave.packs = true;
            return;
        }
        const auto &w = std::get<::llaminar2::cuda::FloatingDecodeProjection>(weights);
        if (!w.weights || w.columns != columns || w.reduction != static_cast<int>(wave.reduction))
            throw std::invalid_argument("CUDA resident prefill floating matrix disagrees with its original wave");
        target.floating = w.weights;
        switch (w.encoding)
        {
        case ProjectionEncoding::FP32: target.kind = ResidentProjectionEncoding::F32; break;
        case ProjectionEncoding::FP16: target.kind = ResidentProjectionEncoding::F16; break;
        case ProjectionEncoding::BF16: target.kind = ResidentProjectionEncoding::BF16; break;
        default: throw std::invalid_argument("CUDA resident prefill requires an explicit original floating projection encoding");
        }
    }
} // namespace llaminar2::cuda::resident_projection
