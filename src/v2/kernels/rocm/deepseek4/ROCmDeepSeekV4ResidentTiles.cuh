/**
 * @file ROCmDeepSeekV4ResidentTiles.cuh
 * @brief Projection tiles for resident DeepSeek-V4 programs.
 *
 * Prefill: one wave owns 64 output columns of up to 16 token rows. Each lane
 * streams the weights of its own column, and a row's activations are read once
 * for the whole wave through the scalar cache. A weight is read once per row
 * tile and an activation once per column tile.
 *
 * Decode: memory bandwidth is the limit, so one wave streams whole weight rows
 * front to back, with one lane per segment of the row.
 *
 * Both evaluate the same expression per output cell: fused multiply-add chains
 * over segments of the reduction, added in ascending order in groups of eight.
 * It does not depend on the row count, the tile shape or the team size, so a
 * token gets the same bits in decode and in any prefill chunk.
 */
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
// The numerical contracts below need the device qualifiers of the runtime header.
#include "ROCmDeepSeekV4DenseMatrix.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/rocm/ROCmResidentTeam.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmRetainedKpartProjection.cuh"
#include "tensors/MXFP4Format.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::deepseek4::rocm::tiles
{
    inline constexpr unsigned kLanes = 64u;          ///< Output columns of one tile; the wave width.
    inline constexpr unsigned kGroupThreads = 256u;  ///< Work-group width shared with the row and head phases.
    inline constexpr unsigned kWaves = kGroupThreads / kLanes;
    inline constexpr unsigned kHalfRows = 8u;        ///< Rows whose activations are held in scalar registers at once.
    inline constexpr unsigned kTileRows = 16u;       ///< Token rows that share one read of a weight.
    inline constexpr unsigned kSegmentGroup = 8u;    ///< Segment sums per ordered intermediate sum.


    /**
     * @brief Groups per processor for one decode row.
     * One row is limited by weight reads, and more waves only compete for memory:
     * on gfx1151 the post-attention program takes 1.29 ms with 2 and 1.42 ms with 5.
     */
    inline constexpr unsigned kDecodeGroupsPerProcessor = 2u;

    [[nodiscard]] __device__ __host__ constexpr unsigned tileCount(unsigned elements, unsigned tile) noexcept
    { return elements / tile + (elements % tile != 0u); }

    /** @return Terms per segment: at most one segment per lane, in whole 8-term steps. */
    [[nodiscard]] __device__ __host__ constexpr unsigned denseSegment(unsigned reduction) noexcept
    { return tileCount(reduction, kLanes * 8u) * 8u; }

    /** @brief Hold a value that is equal in all lanes in a scalar register. */
    __device__ __forceinline__ unsigned uniform(unsigned value)
    { return static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(value))); }
    template<class T> __device__ __forceinline__ T *uniform(T *pointer)
    {
        const auto bits = reinterpret_cast<std::uintptr_t>(pointer);
        return reinterpret_cast<T *>(static_cast<std::uintptr_t>(uniform(static_cast<unsigned>(bits >> 32))) << 32 |
            uniform(static_cast<unsigned>(bits)));
    }

    /**
     * @brief Read consecutive words once for the whole wave through the scalar cache.
     * @pre The address is wave-uniform. The words were written before the last
     * ResidentTeam::sync(), which also refreshes the scalar cache.
     */
    template<unsigned Count, class T> __device__ __forceinline__ auto scalarLoad(const T *address)
    {
        static_assert(sizeof(T) == 4u);
        typedef T Words __attribute__((ext_vector_type(Count), aligned(4)));
#if defined(__HIP_DEVICE_COMPILE__)
        return *reinterpret_cast<const __attribute__((address_space(4))) Words *>(reinterpret_cast<std::uintptr_t>(address));
#else
        return *reinterpret_cast<const Words *>(address);
#endif
    }

    /** @brief Wave-level share of a sealed team. */
    struct WaveWorker
    {
        unsigned index;
        unsigned count;

        explicit __device__ __forceinline__ WaveWorker(::llaminar2::rocm::ResidentTeam team)
            : index(uniform(team.rank * kWaves + threadIdx.x / kLanes)), count(uniform(team.size * kWaves)) {}

        /** @brief Visit this wave's share of @p tasks; @p before counts tasks of earlier roles in the same phase. */
        template<class Body> __device__ __forceinline__ void each(unsigned tasks, unsigned before, Body body) const
        {
#pragma unroll 1
            for (unsigned task = (index + count - before % count) % count; task < tasks; task += count) body(task);
        }
    };

    /** @brief One 128-byte step of a column's weights (FP32: two cache lines carry 32 terms). */
    template<DenseEncoding Encoding> struct DenseStep
    {
        static constexpr unsigned kTerms = Encoding == DenseEncoding::FP32 ? 32u : 64u;
        uint4 words[8];

        __device__ __forceinline__ void load(const std::uint32_t *column, unsigned term)
        {
            const auto *source = reinterpret_cast<const uint4 *>(column + (Encoding == DenseEncoding::FP32 ? term : term / 2u));
#pragma unroll
            for (unsigned i = 0u; i < 8u; ++i) words[i] = source[i];
        }

        /** @pre @p i is a compile-time constant after unrolling. */
        [[nodiscard]] __device__ __forceinline__ float term(unsigned i) const
        {
            const unsigned word = Encoding == DenseEncoding::FP32 ? i : i / 2u;
            const uint4 &quad = words[word / 4u];
            const unsigned bits = word % 4u == 0u ? quad.x : word % 4u == 1u ? quad.y : word % 4u == 2u ? quad.z : quad.w;
            if constexpr (Encoding == DenseEncoding::FP32) return __builtin_bit_cast(float, bits);
            else if constexpr (Encoding == DenseEncoding::BF16)
                return __builtin_bit_cast(float, i % 2u ? bits & 0xffff0000u : bits << 16);
            else return __half2float(__builtin_bit_cast(__half, static_cast<std::uint16_t>(i % 2u ? bits >> 16 : bits)));
        }
    };

    /**
     * @brief Dot products of one column per lane with 8 * Halves token rows.
     * @param row Offset of each row from @p input in FP32 words; equal in all lanes.
     */
    template<DenseEncoding Encoding, unsigned Halves>
    __device__ __forceinline__ void denseTile(const DenseMatrix &matrix, unsigned column, const float *input,
        const unsigned (&row)[kHalfRows * Halves], float (&total)[kHalfRows * Halves])
    {
        using Step = DenseStep<Encoding>;
        constexpr unsigned kRows = kHalfRows * Halves;
        const auto reduction = uniform(static_cast<unsigned>(matrix.reduction));
        const auto segment = denseSegment(reduction);
        const auto *const weights = static_cast<const std::uint32_t *>(matrix.weights) +
            static_cast<std::size_t>(column) * (Encoding == DenseEncoding::FP32 ? reduction : reduction / 2u);
        float part[kRows], group[kRows];
#pragma unroll
        for (unsigned r = 0u; r < kRows; ++r) total[r] = group[r] = part[r] = 0.0f;
        unsigned left = segment, segments = 0u; // Terms left in this segment, segments in this group.
        Step now, next;
        now.load(weights, 0u);
#pragma unroll 1
        for (unsigned base = 0u; base < reduction; base += Step::kTerms)
        {
            const unsigned end = base + Step::kTerms;
            next.load(weights, end < reduction ? end : base); // Stay one step ahead of the arithmetic.
#pragma unroll
            for (unsigned k = 0u; k < Step::kTerms; k += 8u)
            {
                if (base + k >= reduction) break;
#pragma unroll
                for (unsigned h = 0u; h < Halves; ++h)
                {
                    typedef float Eight __attribute__((ext_vector_type(8), aligned(4)));
                    Eight x[kHalfRows];
#pragma unroll
                    for (unsigned r = 0u; r < kHalfRows; ++r) x[r] = scalarLoad<8u>(input + row[h * kHalfRows + r] + base + k);
#pragma unroll
                    for (unsigned t = 0u; t < 8u; ++t)
                    {
                        const float w = now.term(k + t);
#pragma unroll
                        for (unsigned r = 0u; r < kHalfRows; ++r) part[h * kHalfRows + r] = fmaf(w, x[r][t], part[h * kHalfRows + r]);
                    }
                }
                left -= 8u;
                if (left && base + k + 8u < reduction) continue;
                left = segment;
                const bool closes = ++segments == kSegmentGroup || base + k + 8u >= reduction;
#pragma unroll
                for (unsigned r = 0u; r < kRows; ++r)
                {
                    group[r] = __fadd_rn(group[r], part[r]);
                    part[r] = 0.0f;
                }
                if (!closes) continue;
                segments = 0u;
#pragma unroll
                for (unsigned r = 0u; r < kRows; ++r)
                {
                    total[r] = __fadd_rn(total[r], group[r]);
                    group[r] = 0.0f;
                }
            }
            now = next;
        }
    }

    /** @brief Shared scratch of one wave's decode columns. */
    struct DenseRowScratch { float segment[kWaves][8][kLanes]; };

    /**
     * @brief Project one token row by streaming weight rows front to back.
     *
     * A lane owns one segment. Columns with short segments are taken several at
     * a time, so a lane always consumes whole cache lines. The next columns are
     * requested before the current ones are evaluated.
     * @param before Tasks of earlier roles in the same phase.
     * @return Number of tasks, for the next role's @p before.
     */
    template<DenseEncoding Encoding, class Publish>
    __device__ __forceinline__ unsigned denseRow(const DenseMatrix &matrix, const float *input, WaveWorker worker,
        unsigned before, DenseRowScratch &scratch, Publish publish)
    {
        using Step = DenseStep<Encoding>;
        const auto reduction = uniform(static_cast<unsigned>(matrix.reduction));
        const auto columns = uniform(static_cast<unsigned>(matrix.columns));
        const auto segment = denseSegment(reduction);
        const unsigned lane = threadIdx.x % kLanes, wave = threadIdx.x / kLanes;
        const unsigned first = lane * segment;
        const bool active = first < reduction;
        const auto segments = tileCount(reduction, segment), groups = tileCount(segments, kSegmentGroup);
        const auto pitch = static_cast<std::size_t>(Encoding == DenseEncoding::FP32 ? reduction : reduction / 2u);
        const auto run = [&]<unsigned Together>() -> unsigned {
            // Together columns fill one step; longer segments need several steps per column.
            constexpr unsigned kTerms = Step::kTerms / Together, kQuads = 8u / Together;
            const auto steps = tileCount(segment, kTerms), tasks = tileCount(columns, Together);
            const auto *const weights = static_cast<const std::uint32_t *>(matrix.weights) +
                (active ? (Encoding == DenseEncoding::FP32 ? first : first / 2u) : 0u);
            const auto fetch = [&](Step &step, unsigned task, unsigned part) {
#pragma unroll
                for (unsigned c = 0u; c < Together; ++c)
                {
                    const auto *source = reinterpret_cast<const uint4 *>(weights + min(task * Together + c, columns - 1u) * pitch) +
                        part * 8u;
#pragma unroll
                    for (unsigned q = 0u; q < kQuads; ++q) step.words[c * kQuads + q] = source[q];
                }
            };
            Step now, next;
            unsigned task = (worker.index + worker.count - before % worker.count) % worker.count;
            if (task >= tasks) return tasks;
            fetch(now, task, 0u);
#pragma unroll 1
            for (; task < tasks; task += worker.count)
            {
                float sum[Together];
#pragma unroll
                for (unsigned c = 0u; c < Together; ++c) sum[c] = 0.0f;
#pragma unroll 1
                for (unsigned part = 0u; part < steps; ++part)
                {
                    const bool wraps = part + 1u == steps;
                    const unsigned ahead = wraps ? task + worker.count : task;
                    fetch(next, ahead < tasks ? ahead : task, wraps ? 0u : part + 1u);
#pragma unroll
                    for (unsigned k = 0u; k < kTerms; k += 4u)
                    {
                        const unsigned at = part * kTerms + k;
                        const bool live = active && at < segment && first + at < reduction;
                        const float4 x = *reinterpret_cast<const float4 *>(input + (live ? first + at : 0u));
#pragma unroll
                        for (unsigned c = 0u; c < Together; ++c)
#pragma unroll
                            for (unsigned t = 0u; t < 4u; ++t)
                            {
                                const float value = t == 0u ? x.x : t == 1u ? x.y : t == 2u ? x.z : x.w;
                                const float grown = fmaf(now.term(c * kTerms + k + t), value, sum[c]);
                                sum[c] = live ? grown : sum[c];
                            }
                    }
                    now = next;
                }
                // Add the segment sums in ascending order, then the group sums. The
                // scratch rows belong to this wave alone and its accesses stay ordered.
#pragma unroll
                for (unsigned c = 0u; c < Together; ++c) scratch.segment[wave][c][lane] = sum[c];
                __syncwarp();
                const unsigned column = lane / 8u, group = lane % 8u;
                float total = 0.0f;
                if (column < Together && group < groups)
                    for (unsigned i = group * kSegmentGroup; i < min((group + 1u) * kSegmentGroup, segments); ++i)
                        total = __fadd_rn(total, scratch.segment[wave][column][i]);
                __syncwarp();
                if (column < Together) scratch.segment[wave][column][group] = total;
                __syncwarp();
                const unsigned out = task * Together + lane;
                if (lane < Together && out < columns)
                {
                    float value = 0.0f;
                    for (unsigned i = 0u; i < groups; ++i) value = __fadd_rn(value, scratch.segment[wave][lane][i]);
                    publish(out, value);
                }
            }
            return tasks;
        };
        if (segment * 8u <= Step::kTerms) return run.template operator()<8u>();
        if (segment * 4u <= Step::kTerms) return run.template operator()<4u>();
        if (segment * 2u <= Step::kTerms) return run.template operator()<2u>();
        return run.template operator()<1u>();
    }

    /** @brief Evaluate one (row tile, column tile) and publish each live cell from the lane that owns its column. */
    template<DenseEncoding Encoding, class Publish>
    __device__ __forceinline__ void denseTask(const DenseMatrix &matrix, unsigned firstColumn, const float *input,
        unsigned pitch, unsigned live, Publish publish)
    {
        const auto columns = static_cast<unsigned>(matrix.columns);
        const unsigned column = firstColumn + threadIdx.x % kLanes;
        const auto run = [&]<unsigned Halves>() {
            float total[kHalfRows * Halves];
            unsigned row[kHalfRows * Halves]; // Missing rows repeat the last one and are not published.
#pragma unroll
            for (unsigned r = 0u; r < kHalfRows * Halves; ++r) row[r] = min(r, live - 1u) * pitch;
            denseTile<Encoding, Halves>(matrix, min(column, columns - 1u), input, row, total);
            if (column >= columns) return;
#pragma unroll
            for (unsigned r = 0u; r < kHalfRows * Halves; ++r)
                if (r < live) publish(r, column, total[r]);
        };
        if (live > kHalfRows) run.template operator()<2u>();
        else run.template operator()<1u>();
    }

    /** @brief One dense projection in either row mode; returns its task count. */
    template<bool SingleRow, DenseEncoding Encoding, class Publish>
    __device__ __forceinline__ unsigned projectDense(const DenseMatrix &matrix, const float *input, unsigned pitch,
        unsigned rows, WaveWorker worker, unsigned before, DenseRowScratch &scratch, Publish publish)
    {
        if constexpr (SingleRow)
            return denseRow<Encoding>(matrix, input, worker, before, scratch,
                [&](unsigned column, float value) { publish(0u, column, value); });
        else
        {
            const unsigned rowTiles = tileCount(rows, kTileRows);
            const unsigned tasks = rowTiles * tileCount(static_cast<unsigned>(matrix.columns), kLanes);
            worker.each(tasks, before, [&](unsigned task) {
                const unsigned first = task % rowTiles * kTileRows;
                denseTask<Encoding>(matrix, task / rowTiles * kLanes,
                    input + static_cast<std::size_t>(first) * pitch, pitch, min(rows - first, kTileRows),
                    [&](unsigned r, unsigned column, float value) { publish(first + r, column, value); });
            });
            return tasks;
        }
    }

    /** @brief Ordered group sums of one mix tile: [segment group][row][column]. */
    struct MixScratch { float group[kSegmentGroup][kHalfRows][kLanes / 2u]; };

    /**
     * @brief The small FP32 hyper-connection mix: few columns over a very long row.
     *
     * One tile would keep a single wave busy for the whole reduction. The four
     * waves of a group therefore evaluate two segment groups each, and the group
     * adds them in the order of denseRow(), so both row modes agree bit for bit.
     * @pre At most half a wave of columns.
     */
    template<bool SingleRow>
    __device__ __forceinline__ void projectMixes(const DenseMatrix &matrix, const float *input, unsigned rows, float *output,
        MixScratch &scratch, DenseRowScratch &rowScratch, ::llaminar2::rocm::ResidentTeam team)
    {
        if constexpr (SingleRow)
        {
            (void)denseRow<DenseEncoding::FP32>(matrix, input, WaveWorker(team), 0u, rowScratch,
                [&](unsigned column, float value) { output[column] = value; });
            return;
        }
        const auto columns = static_cast<unsigned>(matrix.columns), reduction = static_cast<unsigned>(matrix.reduction);
        const unsigned segment = denseSegment(reduction), span = segment * kSegmentGroup, groups = tileCount(reduction, span);
        const unsigned lane = threadIdx.x % kLanes, wave = uniform(threadIdx.x / kLanes);
        const auto *const weights = static_cast<const float *>(matrix.weights) + static_cast<std::size_t>(min(lane, columns - 1u)) * reduction;
        const auto *const source = uniform(input);
#pragma unroll 1
        for (unsigned first = team.rank * kHalfRows; first < rows; first += team.size * kHalfRows)
        {
            const unsigned live = min(rows - first, kHalfRows);
#pragma unroll 1
            for (unsigned g = wave; g < groups; g += kWaves)
            {
                float sum[kHalfRows], part[kHalfRows];
#pragma unroll
                for (unsigned r = 0u; r < kHalfRows; ++r) sum[r] = part[r] = 0.0f;
                const unsigned end = min((g + 1u) * span, reduction);
                unsigned left = segment;
#pragma unroll 1
                for (unsigned k = g * span; k < end; k += 8u)
                {
                    typedef float Eight __attribute__((ext_vector_type(8), aligned(4)));
                    Eight x[kHalfRows];
#pragma unroll
                    for (unsigned r = 0u; r < kHalfRows; ++r)
                        x[r] = scalarLoad<8u>(source + static_cast<std::size_t>(first + min(r, live - 1u)) * reduction + k);
                    const float4 a = *reinterpret_cast<const float4 *>(weights + k), b = *reinterpret_cast<const float4 *>(weights + k + 4u);
#pragma unroll
                    for (unsigned t = 0u; t < 8u; ++t)
                    {
                        const float4 &q = t < 4u ? a : b;
                        const float w = t % 4u == 0u ? q.x : t % 4u == 1u ? q.y : t % 4u == 2u ? q.z : q.w;
#pragma unroll
                        for (unsigned r = 0u; r < kHalfRows; ++r) part[r] = fmaf(w, x[r][t], part[r]);
                    }
                    left -= 8u;
                    if (left && k + 8u < end) continue;
                    left = segment;
#pragma unroll
                    for (unsigned r = 0u; r < kHalfRows; ++r)
                    {
                        sum[r] = __fadd_rn(sum[r], part[r]);
                        part[r] = 0.0f;
                    }
                }
                if (lane < columns)
#pragma unroll
                    for (unsigned r = 0u; r < kHalfRows; ++r) scratch.group[g][r][lane] = sum[r];
            }
            __syncthreads();
#pragma unroll 1
            for (unsigned cell = threadIdx.x; cell < live * columns; cell += kGroupThreads)
            {
                float value = 0.0f;
                for (unsigned g = 0u; g < groups; ++g) value = __fadd_rn(value, scratch.group[g][cell / columns][cell % columns]);
                output[first * columns + cell] = value;
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------ routed experts
    /** @brief Uniform view of one prepared expert matrix: block-major payload, one scale per (block, column). */
    struct ExpertMatrix
    {
        const DeviceNativeQuantisedMatrixDesc *desc; ///< Device-resident source of every codebook.
        unsigned blocks;                             ///< 32-term blocks per column.
        unsigned perPartition;                       ///< Blocks per ordered partial sum of the serial schedule.
    };

    /** @brief Expand 32 packed E2M1 codes to doubled integers, in term order. */
    __device__ __forceinline__ void decodeMXFP4(const uint4 &packed, int (&terms)[8])
    {
#pragma unroll
        for (unsigned i = 0u; i < 4u; ++i)
        {
            const unsigned word = i == 0u ? packed.x : i == 1u ? packed.y : i == 2u ? packed.z : packed.w;
#pragma unroll
            for (unsigned high = 0u; high < 2u; ++high)
            {
                const unsigned code = high ? word >> 4 : word;
#if defined(__HIP_DEVICE_COMPILE__)
                const unsigned select = code & 0x07070707u;
                const unsigned positive = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, select);
                const unsigned negative = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, select);
                terms[i + 4u * high] = static_cast<int>(__builtin_amdgcn_perm(negative, positive,
                    0x03020100u | ((code >> 1) & 0x04040404u)));
#else
                terms[i + 4u * high] = static_cast<int>(code);
#endif
            }
        }
    }

    /**
     * @brief MXFP4 dot products of one column per lane with several quantised rows.
     *
     * Same arithmetic as the ordinary ROCm projection: an exact integer dot per
     * 32-term block, scaled and added in ascending block order inside each
     * partition of the serial schedule, then the partitions in ascending order.
     * @tparam Rows Rows of one scalar half; 1 for decode.
     * @param row Activation row of each tile row; equal in all lanes.
     */
    template<unsigned Rows, unsigned Halves>
    __device__ __forceinline__ void mxfp4Tile(const ExpertMatrix &matrix, unsigned column, const std::int8_t *codes,
        const float *scales, const unsigned (&row)[Rows * Halves], float (&total)[Rows * Halves])
    {
        constexpr unsigned kRows = Rows * Halves, kAhead = 4u;
        const auto blocks = uniform(matrix.blocks), perPartition = uniform(matrix.perPartition);
        const auto columns = uniform(static_cast<unsigned>(matrix.desc->n));
        const auto *const payload = reinterpret_cast<const uint4 *>(uniform(matrix.desc->payload));
        const auto *const exponents = uniform(static_cast<const std::uint8_t *>(matrix.desc->scales));
        struct Fetched { uint4 codes[kAhead]; unsigned exponent[kAhead]; } now, next;
        const auto fetch = [&](Fetched &out, unsigned first) {
#pragma unroll
            for (unsigned i = 0u; i < kAhead; ++i)
            {
                const auto at = static_cast<std::size_t>(min(first + i, blocks - 1u)) * columns + column;
                out.codes[i] = payload[at];
                out.exponent[i] = exponents[at];
            }
        };
        float part[kRows];
#pragma unroll
        for (unsigned r = 0u; r < kRows; ++r) total[r] = part[r] = 0.0f;
        unsigned left = perPartition;
        fetch(now, 0u);
#pragma unroll 1
        for (unsigned base = 0u; base < blocks; base += kAhead)
        {
            fetch(next, base + kAhead < blocks ? base + kAhead : base);
#pragma unroll
            for (unsigned i = 0u; i < kAhead; ++i)
            {
                const unsigned block = base + i;
                if (block >= blocks) break;
                int terms[8];
                decodeMXFP4(now.codes[i], terms);
                const float scale = __builtin_bit_cast(float,
                    static_cast<unsigned>(mxfp4::powerOfTwoBF16Word(static_cast<std::uint8_t>(now.exponent[i]))) << 16);
#pragma unroll
                for (unsigned h = 0u; h < Halves; ++h)
                {
                    typedef int Eight __attribute__((ext_vector_type(8), aligned(4)));
                    Eight a[Rows];
                    float activation[Rows];
#pragma unroll
                    for (unsigned r = 0u; r < Rows; ++r)
                    {
                        const auto at = static_cast<std::size_t>(row[h * Rows + r]) * blocks + block;
                        a[r] = scalarLoad<8u>(reinterpret_cast<const int *>(codes + at * 32u));
                        activation[r] = scalarLoad<1u>(scales + at)[0];
                    }
#pragma unroll
                    for (unsigned r = 0u; r < Rows; ++r)
                    {
                        int dot = 0;
#pragma unroll
                        for (unsigned g = 0u; g < 8u; ++g)
                            dot = ::llaminar2::rocm_integer_contract::signedDot4(a[r][g], terms[g], dot);
                        part[h * Rows + r] = device_native_quantised_contract::accumulate(part[h * Rows + r],
                            device_native_quantised_contract::singleScaleBlock(dot, scale, activation[r]));
                    }
                }
                if (--left && block + 1u < blocks) continue;
                left = perPartition;
#pragma unroll
                for (unsigned r = 0u; r < kRows; ++r)
                {
                    total[r] = __fadd_rn(total[r], part[r]);
                    part[r] = 0.0f;
                }
            }
            now = next;
        }
    }

    /** @brief The same expression for one cell of any other prepared codebook, through the canonical decoder. */
    __device__ __forceinline__ float codebookCell(const ExpertMatrix &matrix, unsigned column, const std::int8_t *codes,
        const float *scales, ::llaminar2::rocm_q8_residual::NativeDecoder &decoder)
    {
        float total = 0.0f;
#pragma unroll 1
        for (unsigned block = 0u; block < matrix.blocks;)
        {
            float part = 0.0f;
#pragma unroll 1
            for (const unsigned end = min(block + matrix.perPartition, matrix.blocks); block < end; ++block)
                part = __fadd_rn(part, ::llaminar2::rocm::retained_projection::retainedNativeQuantisedBlockDynamic(
                    *matrix.desc, block, column, codes + block * 32u, scales[block], decoder));
            total = __fadd_rn(total, part);
        }
        return total;
    }

    /** @brief Quantise one 32-value packet per half wave with the canonical activation contract. */
    __device__ __forceinline__ void publishActivationPacket(float value, std::int8_t *codes, float *scale)
    {
        namespace q8 = ::llaminar2::device_q8_activation_contract;
        float maximum = q8::maximumAbsoluteValue(value, 0.0f);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            maximum = q8::maximumAbsoluteValue(maximum, __shfl_xor_sync(0xffffffffffffffffull, maximum, mask, 32));
        const float published = q8::scale(maximum);
        const unsigned lane = threadIdx.x % 32u;
        if (!lane) *scale = published;
        codes[lane] = static_cast<std::int8_t>(q8::quantize(value, published));
    }
} // namespace llaminar2::deepseek4::rocm::tiles
