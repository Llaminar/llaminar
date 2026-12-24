/**
 * @file CPUFixedEpochGDN.h
 * @brief Grouped CPU query contraction and shared-prefix checkpoint advancement.
 *
 * Up to four queries share each checkpoint load. Every query independently
 * traverses its canonical raw history backwards, then applies value FMAs in
 * forward order. Rounded prefix advancement is shared at fixed eight-position
 * boundaries. Serial decode uses this same program with one live row. Snapshot
 * publication retains immutable checkpoints once per crossed epoch and appends
 * each raw update once; acceptance copies the selected canonical prefix without
 * adding an arithmetic boundary. Compact capture executes directly in those
 * retained checkpoints and the shared raw log, so no mutable bank is cloned.
 * Initial retention reuses each first-projection checkpoint load. Epoch-zero
 * source-to-destination advancement similarly avoids a separate clone pass.
 * Epoch flushes pipeline the next rounded decay/key sum through the current
 * update; intermediate decayed words remain exclusive until the final update.
 * Numeric helpers return completed integer work; only the CPU caller team
 * publishes collector records after its numeric workshare has completed.
 * Explicit dense serialization remains an oracle. All temporary arrays are
 * bounded thread-private scratch; the caller owns state and snapshot storage.
 */
#pragma once

#include "kernels/CPUGDNStateLayout.h"
#include "kernels/CPUSharedGDNSnapshots.h"
#include "CPUAdjustedGDNReadout.h"
#include "CPUFixedEpochQueryBlock.h"
#include "utils/CPUFeatures.h"
#include "CPUFixedEpochObservations.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#if LLAMINAR_COMPILED_WITH_NEON
#include <arm_neon.h>
#endif
namespace llaminar2::cpu_gdn_epoch
{
#if LLAMINAR_COMPILED_WITH_NEON
    struct Probe128 {
        using Value = float32x4_t;
        static constexpr int width=4;
        static Value zero() { return vdupq_n_f32(0); }
        static Value broadcast(float v) { return vdupq_n_f32(v); }
        static Value load(const float *p) { return vld1q_f32(p); }
        static void store(float *p, Value v) { vst1q_f32(p,v); }
        static Value mul(Value a,Value b) { return vmulq_f32(a,b); }
        static Value sub(Value a,Value b) { return vsubq_f32(a,b); }
        static Value fma(Value a,Value b,Value c) { return vfmaq_f32(c,a,b); }
    };
#endif
#if defined(__AVX2__)
    /** @brief AVX2 lanes own independent values; key reductions remain ordered. */
    struct SIMD256
    {
        using Value = __m256;
        static constexpr int width = 8;
        /** @return A zero accumulator. */
        static Value zero() { return _mm256_setzero_ps(); }
        /** @return One scalar broadcast to independent value lanes. */
        static Value broadcast(float v) { return _mm256_set1_ps(v); }
        /** @return Unaligned live value lanes. */
        static Value load(const float *p) { return _mm256_loadu_ps(p); }
        /** @brief Publish exactly eight live values. */
        static void store(float *p, Value v) { _mm256_storeu_ps(p, v); }
        /** @return One explicitly rounded multiply. */
        static Value mul(Value a, Value b) { return _mm256_mul_ps(a, b); }
        /** @return One explicitly rounded subtraction. */
        static Value sub(Value a, Value b) { return _mm256_sub_ps(a, b); }
        /** @return One correctly rounded fused multiply-add per lane. */
        static Value fma(Value a, Value b, Value c) { return _mm256_fmadd_ps(a, b, c); }
    };
#endif
#if defined(__AVX512F__)
    /** @brief AVX-512 implements the identical per-value FP32 program. */
    struct SIMD512
    {
        using Value = __m512;
        static constexpr int width = 16;
        /** @return A zero accumulator. */
        static Value zero() { return _mm512_setzero_ps(); }
        /** @return One scalar broadcast to independent value lanes. */
        static Value broadcast(float v) { return _mm512_set1_ps(v); }
        /** @return Unaligned live value lanes. */
        static Value load(const float *p) { return _mm512_loadu_ps(p); }
        /** @brief Publish exactly sixteen live values. */
        static void store(float *p, Value v) { _mm512_storeu_ps(p, v); }
        /** @return One explicitly rounded multiply. */
        static Value mul(Value a, Value b) { return _mm512_mul_ps(a, b); }
        /** @return One explicitly rounded subtraction. */
        static Value sub(Value a, Value b) { return _mm512_sub_ps(a, b); }
        /** @return One correctly rounded fused multiply-add per lane. */
        static Value fma(Value a, Value b, Value c) { return _mm512_fmadd_ps(a, b, c); }
    };
#endif

    /**
     * @brief Project independent queries while loading each checkpoint tile once.
     * @tparam SIMD ISA-specific independent value lanes.
     * @tparam Rows Number of live queries, fixed at 1..4 for register allocation.
     * @tparam Vectors Independent value vectors per query.
     * @tparam Retain Whether this first readout also owns initial matrix retention.
     * @param layout Validated per-head state geometry.
     * @param matrix Immutable key-major checkpoint with matrixFloats live elements.
     * @param history Immutable contiguous epoch raw records.
     * @param x Contracted queries with a fixed 512-float row stride.
     * @param c Forward-indexed coefficients with an eight-float row stride.
     * @param phase History length preceding this group.
     * @param first First value column in this physical tile.
     * @param output First live output row.
     * @param stride Physical output row stride in floats.
     * @param retained Exclusive retained matrix destination when Retain is true;
     *        unused for ordinary readouts. Each loaded value is stored once.
     */
    template<class SIMD, int Rows, int Vectors, bool Retain = false>
    inline void projectTile(const CPUGDNStateLayout &layout, const float *matrix, const float *history,
        const float *x, const float *c, int phase, int first, float *output, int stride, float *retained = nullptr)
    {
        typename SIMD::Value sums[Rows][Vectors];
#pragma GCC unroll 4
        for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z) sums[r][z] = SIMD::zero();
        for (int j = 0; j < layout.keyWidth(); ++j)
        {
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
            {
                const auto s = SIMD::load(matrix + j * layout.valueWidth() + first + z * SIMD::width);
                if constexpr (Retain)
                    SIMD::store(retained + j * layout.valueWidth() + first + z * SIMD::width, s);
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
                    sums[r][z] = SIMD::fma(s, SIMD::broadcast(x[r * 512 + j]), sums[r][z]);
            }
        }
#pragma GCC unroll 4
        for (int r = 0; r < Rows; ++r)
        {
            for (int p = 0; p <= phase + r; ++p)
            {
                const auto coefficient = SIMD::broadcast(c[r * CPUGDNStateLayout::kPeriod + p]);
                const float *value = (history + static_cast<size_t>(p) * layout.recordFloats()) + layout.keyWidth() + first;
#pragma GCC unroll 8
                for (int z = 0; z < Vectors; ++z)
                    sums[r][z] = SIMD::fma(coefficient, SIMD::load(value + z * SIMD::width), sums[r][z]);
            }
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
                SIMD::store(output + r * stride + first + z * SIMD::width, sums[r][z]);
        }
    }

    /**
     * @brief Dispatch a complete fixed-row readout without changing arithmetic.
     * @tparam Rows Live query count, 1..4.
     * @tparam Retain Retain the initial matrix through this complete readout.
     * @param layout Validated per-head geometry.
     * @param matrix Immutable key-major checkpoint.
     * @param history Immutable contiguous epoch raw records.
     * @param x Contracted queries, stride 512.
     * @param c Ordered coefficients, stride eight.
     * @param phase Pending history before this group.
     * @param output First live output row.
     * @param stride Output row stride in floats.
     * @param retained Complete matrix destination required by Retain=true;
     *        scalar tails store only for the first row to retain each value once.
     */
    template<int Rows, bool Retain = false>
    __attribute__((noinline)) inline void projectRange(const CPUGDNStateLayout &layout,
        const float *matrix, const float *history, const float *x, const float *c, int phase,
        float *output, int stride, int v_begin, int v_end, float *retained = nullptr)
    {
        if constexpr (Retain)
            if (!retained) throw std::invalid_argument("CPU GDN initial readout requires retained checkpoint storage");
        int vi = v_begin;
        constexpr int vectors = Rows == 1 ? 8 : Rows == 2 ? 4 : 2;
#if defined(__AVX512F__)
        if (activeISALevel() == ISALevel::AVX512)
        {
            // Sixteen or fewer projection accumulators fit the AVX-512 file.
            // Only independent value columns are regrouped; every output keeps
            // exactly the same ascending-key and forward-history FMA chain.
            constexpr int vectors512 = Rows <= 2 ? 8 : 4;
            for (; vi + vectors512 * 16 <= v_end; vi += vectors512 * 16)
                projectTile<SIMD512, Rows, vectors512, Retain>(layout, matrix, history, x, c, phase, vi, output, stride, retained);
            // Keep the old blocked remainder for smaller admitted widths;
            // a wider full tile must not turn its old64/32-column tile into
            // several single-vector passes.
            if constexpr (vectors512 != vectors)
                for (; vi + vectors * 16 <= v_end; vi += vectors * 16)
                    projectTile<SIMD512, Rows, vectors, Retain>(layout, matrix, history, x, c, phase, vi, output, stride, retained);
            for (; vi + 16 <= v_end; vi += 16)
                projectTile<SIMD512, Rows, 1, Retain>(layout, matrix, history, x, c, phase, vi, output, stride, retained);
        }
#endif
#if defined(__AVX2__)
        // Three rows need more than six FMA chains to hide dependency latency.
        // Four vectors retain twelve accumulators; three query broadcasts and
        // one consumed matrix vector fill the sixteen-register AVX2 budget.
        // Serial rows and all other row counts retain their proven geometry.
        constexpr int vectors256 = Rows == 3 ? 4 : vectors;
        if (activeISALevel() >= ISALevel::AVX2)
        {
            for (; vi + vectors256 * 8 <= v_end; vi += vectors256 * 8)
                projectTile<SIMD256, Rows, vectors256, Retain>(layout, matrix, history, x, c, phase, vi, output, stride, retained);
            for (; vi + 8 <= v_end; vi += 8)
                projectTile<SIMD256, Rows, 1, Retain>(layout, matrix, history, x, c, phase, vi, output, stride, retained);
        }
#endif
#if LLAMINAR_COMPILED_WITH_NEON
        constexpr int nz = Rows <= 2 ? 8 : 4;
        for (; vi+nz*4 <= v_end; vi+=nz*4)
            projectTile<Probe128,Rows,nz,Retain>(layout,matrix,history,x,c,phase,vi,output,stride,retained);
        for (; vi+4 <= v_end; vi+=4)
            projectTile<Probe128,Rows,1,Retain>(layout,matrix,history,x,c,phase,vi,output,stride,retained);
#endif
        for (; vi < v_end; ++vi)
            for (int r = 0; r < Rows; ++r)
            {
                float sum = 0;
                for (int j = 0; j < layout.keyWidth(); ++j)
                {
                    const float checkpoint = matrix[j * layout.valueWidth() + vi];
                    if constexpr (Retain)
                        if (r == 0) retained[j * layout.valueWidth() + vi] = checkpoint;
                    sum = std::fma(checkpoint, x[r * 512 + j], sum);
                }
                for (int p = 0; p <= phase + r; ++p)
                    sum = std::fma(c[r * CPUGDNStateLayout::kPeriod + p],
                        (history + static_cast<size_t>(p) * layout.recordFloats())[layout.keyWidth() + vi], sum);
                output[r * stride + vi] = sum;
            }
    }

    template<int Rows, bool Retain = false>
    inline void project(const CPUGDNStateLayout &layout,
        const float *matrix, const float *history, const float *x, const float *c, int phase, float *output, int stride, float *retained = nullptr)
    {
        projectRange<Rows, Retain>(layout, matrix, history, x, c, phase, output, stride, 0, layout.valueWidth(), retained);
    }

    /**
     * @brief Apply the ordered rounded epoch program to one exclusive checkpoint tile.
     * @tparam SIMD Independent value lanes.
     * @tparam Vectors Number of independent value vectors retained in registers.
     * @param layout Validated head geometry.
     * @param matrix Exclusive mutable next checkpoint.
     * @param history Eight immutable raw records in canonical forward order.
     * @param first First value column in this tile.
     * @param initial_source Immutable predecessor for update zero. Subsequent
     *        updates borrow the newly computed destination in place. It may alias
     *        matrix for ordinary encoded-state advancement.
     *
     * The first projection seeds rounded decayed state in matrix. Each later
     * projection is formed during the preceding update in increasing key order.
     * matrix temporarily holds the next rounded decayed state and is never
     * published until update seven leaves the final canonical checkpoint.
     */
    template<class SIMD, int Vectors>
    inline void flushTile(const CPUGDNStateLayout &layout, float *matrix, const float *history, int first, const float *initial_source)
    {
        // Seed the first ordered projection while storing its explicitly
        // rounded decayed words in the exclusive destination. Exact aliasing
        // is safe: this pass never reads an earlier key after writing it.
        const float *raw = history;
        const auto first_decay = SIMD::broadcast(raw[layout.keyWidth() + layout.valueWidth()]);
        typename SIMD::Value sums[Vectors];
#pragma GCC unroll 4
        for (int z = 0; z < Vectors; ++z) sums[z] = SIMD::zero();
        for (int j = 0; j < layout.keyWidth(); ++j)
        {
            const auto key = SIMD::broadcast(raw[j]);
#pragma GCC unroll 4
            for (int z = 0; z < Vectors; ++z)
            {
                const auto decayed = SIMD::mul(SIMD::load(
                    initial_source + j * layout.valueWidth() + first + z * SIMD::width), first_decay);
                SIMD::store(matrix + j * layout.valueWidth() + first + z * SIMD::width, decayed);
                sums[z] = SIMD::fma(decayed, key, sums[z]);
            }
        }
        for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
        {
            raw = history + static_cast<size_t>(p) * layout.recordFloats();
            const auto beta = SIMD::broadcast(raw[layout.keyWidth() + layout.valueWidth() + 1]);
#pragma GCC unroll 4
            for (int z = 0; z < Vectors; ++z)
                sums[z] = SIMD::mul(SIMD::sub(SIMD::load(
                    raw + layout.keyWidth() + first + z * SIMD::width), sums[z]), beta);
            if (p + 1 < CPUGDNStateLayout::kPeriod)
            {
                const float *next = raw + layout.recordFloats();
                const auto next_decay = SIMD::broadcast(next[layout.keyWidth() + layout.valueWidth()]);
                typename SIMD::Value next_sums[Vectors];
#pragma GCC unroll 4
                for (int z = 0; z < Vectors; ++z) next_sums[z] = SIMD::zero();
                for (int j = 0; j < layout.keyWidth(); ++j)
                {
                    const auto key = SIMD::broadcast(raw[j]);
                    const auto next_key = SIMD::broadcast(next[j]);
#pragma GCC unroll 4
                    for (int z = 0; z < Vectors; ++z)
                    {
                        float *target = matrix + j * layout.valueWidth() + first + z * SIMD::width;
                        const auto updated = SIMD::fma(key, sums[z], SIMD::load(target));
                        const auto decayed = SIMD::mul(updated, next_decay);
                        next_sums[z] = SIMD::fma(decayed, next_key, next_sums[z]);
                        SIMD::store(target, decayed);
                    }
                }
#pragma GCC unroll 4
                for (int z = 0; z < Vectors; ++z) sums[z] = next_sums[z];
            }
            else
            {
                // Only the terminal update becomes a canonical checkpoint.
                // No reader may observe this exclusive tile before completion.
                for (int j = 0; j < layout.keyWidth(); ++j)
                {
                    const auto key = SIMD::broadcast(raw[j]);
#pragma GCC unroll 4
                    for (int z = 0; z < Vectors; ++z)
                    {
                        float *target = matrix + j * layout.valueWidth() + first + z * SIMD::width;
                        SIMD::store(target, SIMD::fma(key, sums[z], SIMD::load(target)));
                    }
                }
            }
        }
    }

    /**
     * @brief Advance exactly eight raw updates into an exclusively owned checkpoint.
     * @param layout Validated physical head geometry.
     * @param matrix Mutable key-major checkpoint; may be a retained next-epoch slot.
     * @param history Eight immutable raw records in increasing position order.
     * @param initial_source Predecessor matrix, possibly equal to matrix. The
     *        first projection reads this source and seeds matrix. Pipelined
     *        updates retain the next rounded decayed state in that exclusive
     *        destination; only update seven publishes canonical checkpoint bits.
     *        SIMD lanes and scalar value tails execute the same FP32 sequence.
     */
    /**
     * @brief L1d-staged variant of @ref flushTile for keyWidth <= 128 that eliminates
     *        power-of-two L1d set-conflict thrashing across the 9 passes of an 8-update epoch.
     *
     * Copies the `keyWidth x (Vectors * SIMD::width)` slice (<= 16 KiB contiguous for
     * `Vectors == 2, SIMD512`) once into a compact stack tile on pass 0, executes all 7
     * intermediate updates purely in L1d, and writes the canonical checkpoint back to
     * `matrix` once on update 7 with 100% bit-identical FP32 rounding and order.
     */
    template<class SIMD, int Vectors>
    inline void flushTileL1(const CPUGDNStateLayout &layout, float *matrix, const float *history, int first, const float *initial_source)
    {
        constexpr int kTileWidth = Vectors * SIMD::width;
        alignas(64) float local[128 * kTileWidth];
        const int kw = layout.keyWidth();
        const int vw = layout.valueWidth();
        const float *raw = history;
        const auto first_decay = SIMD::broadcast(raw[kw + vw]);
        typename SIMD::Value sums[Vectors];
#pragma GCC unroll 4
        for (int z = 0; z < Vectors; ++z) sums[z] = SIMD::zero();
        for (int j = 0; j < kw; ++j)
        {
            const auto key = SIMD::broadcast(raw[j]);
            const float *src = initial_source + j * vw + first;
            float *dst = local + j * kTileWidth;
#pragma GCC unroll 4
            for (int z = 0; z < Vectors; ++z)
            {
                const auto decayed = SIMD::mul(SIMD::load(src + z * SIMD::width), first_decay);
                SIMD::store(dst + z * SIMD::width, decayed);
                sums[z] = SIMD::fma(decayed, key, sums[z]);
            }
        }
        for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
        {
            raw = history + static_cast<size_t>(p) * layout.recordFloats();
            const auto beta = SIMD::broadcast(raw[kw + vw + 1]);
#pragma GCC unroll 4
            for (int z = 0; z < Vectors; ++z)
                sums[z] = SIMD::mul(SIMD::sub(SIMD::load(
                    raw + kw + first + z * SIMD::width), sums[z]), beta);
            if (p + 1 < CPUGDNStateLayout::kPeriod)
            {
                const float *next = raw + layout.recordFloats();
                const auto next_decay = SIMD::broadcast(next[kw + vw]);
                typename SIMD::Value next_sums[Vectors];
#pragma GCC unroll 4
                for (int z = 0; z < Vectors; ++z) next_sums[z] = SIMD::zero();
                for (int j = 0; j < kw; ++j)
                {
                    const auto key = SIMD::broadcast(raw[j]);
                    const auto next_key = SIMD::broadcast(next[j]);
                    float *row = local + j * kTileWidth;
#pragma GCC unroll 4
                    for (int z = 0; z < Vectors; ++z)
                    {
                        float *target = row + z * SIMD::width;
                        const auto updated = SIMD::fma(key, sums[z], SIMD::load(target));
                        const auto decayed = SIMD::mul(updated, next_decay);
                        next_sums[z] = SIMD::fma(decayed, next_key, next_sums[z]);
                        SIMD::store(target, decayed);
                    }
                }
#pragma GCC unroll 4
                for (int z = 0; z < Vectors; ++z) sums[z] = next_sums[z];
            }
            else
            {
                for (int j = 0; j < kw; ++j)
                {
                    const auto key = SIMD::broadcast(raw[j]);
                    const float *row = local + j * kTileWidth;
                    float *out = matrix + j * vw + first;
#pragma GCC unroll 4
                    for (int z = 0; z < Vectors; ++z)
                        SIMD::store(out + z * SIMD::width, SIMD::fma(key, sums[z], SIMD::load(row + z * SIMD::width)));
                }
            }
        }
    }

    inline void flushCheckpointRange(const CPUGDNStateLayout &layout, float *matrix, const float *history, const float *initial_source, int v_begin, int v_end)
    {
        int vi = v_begin;
#if defined(__AVX512F__)
        if (activeISALevel() == ISALevel::AVX512)
        {
            if (layout.keyWidth() <= 128)
            {
                for (; vi + 32 <= v_end; vi += 32) flushTileL1<SIMD512, 2>(layout, matrix, history, vi, initial_source);
            }
            for (; vi + 64 <= v_end; vi += 64) flushTile<SIMD512, 4>(layout, matrix, history, vi, initial_source);
            for (; vi + 16 <= v_end; vi += 16) flushTile<SIMD512, 1>(layout, matrix, history, vi, initial_source);
        }
#endif
#if defined(__AVX2__)
        if (activeISALevel() >= ISALevel::AVX2)
        {
            if (layout.keyWidth() <= 128)
            {
                for (; vi + 32 <= v_end; vi += 32) flushTileL1<SIMD256, 4>(layout, matrix, history, vi, initial_source);
            }
            for (; vi + 32 <= v_end; vi += 32) flushTile<SIMD256, 4>(layout, matrix, history, vi, initial_source);
            for (; vi + 8 <= v_end; vi += 8) flushTile<SIMD256, 1>(layout, matrix, history, vi, initial_source);
        }
#endif
#if LLAMINAR_COMPILED_WITH_NEON
        for (; vi+16 <= v_end; vi+=16)
            flushTile<Probe128,4>(layout,matrix,history,vi,initial_source);
        for (; vi+4 <= v_end; vi+=4)
            flushTile<Probe128,1>(layout,matrix,history,vi,initial_source);
#endif
        for (; vi < v_end; ++vi)
        {
            const float *raw = history;
            const float first_decay = raw[layout.keyWidth() + layout.valueWidth()];
            float projection = 0.0f;
            for (int j = 0; j < layout.keyWidth(); ++j)
            {
                const float decayed = initial_source[j * layout.valueWidth() + vi] * first_decay;
                matrix[j * layout.valueWidth() + vi] = decayed;
                projection = std::fma(decayed, raw[j], projection);
            }
            for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
            {
                raw = history + static_cast<size_t>(p) * layout.recordFloats();
                const float delta = (raw[layout.keyWidth() + vi] - projection) *
                    raw[layout.keyWidth() + layout.valueWidth() + 1];
                if (p + 1 < CPUGDNStateLayout::kPeriod)
                {
                    const float *next = raw + layout.recordFloats();
                    const float next_decay = next[layout.keyWidth() + layout.valueWidth()];
                    float next_projection = 0.0f;
                    for (int j = 0; j < layout.keyWidth(); ++j)
                    {
                        float *target = matrix + j * layout.valueWidth() + vi;
                        const float updated = std::fma(raw[j], delta, *target);
                        const float decayed = updated * next_decay;
                        next_projection = std::fma(decayed, next[j], next_projection);
                        *target = decayed;
                    }
                    projection = next_projection;
                }
                else
                    for (int j = 0; j < layout.keyWidth(); ++j)
                    {
                        float *target = matrix + j * layout.valueWidth() + vi;
                        *target = std::fma(raw[j], delta, *target);
                    }
            }
        }
    }

    inline void flushCheckpoint(const CPUGDNStateLayout &layout, float *matrix, const float *history, const float *initial_source)
    {
        flushCheckpointRange(layout, matrix, history, initial_source, 0, layout.valueWidth());
    }

    /**
     * @brief Advance an encoded ordinary state and retire its completed history.
     * @param layout Validated complete-state geometry.
     * @param state Exclusive encoded head with exactly eight pending records.
     */
    inline void flush(const CPUGDNStateLayout &layout, float *state)
    {
        flushCheckpoint(layout, state + 1, layout.record(state, 0), state + 1);
        std::fill(layout.record(state, 0), state + layout.headFloats(), 0.0f);
        state[0] = 0;
    }

    /**
     * @brief Publish one complete state, clearing inactive raw history.
     * @param layout Validated physical layout.
     * @param source Immutable source checkpoint/history with at least phase records.
     * @param target Snapshot destination, or the exact source for the terminal row.
     * @param phase Live history length in the published value.
     */
    inline void publish(const CPUGDNStateLayout &layout, const float *source, float *target, int phase)
    {
        if (target != source)
        {
            const int live = layout.matrixFloats() + phase * layout.recordFloats();
            std::memcpy(target + 1, source + 1, static_cast<std::size_t>(live) * sizeof(float));
            std::fill(target + 1 + live, target + layout.headFloats(), 0.0f);
        }
        target[0] = static_cast<float>(phase);
    }

    /**
     * @brief Execute a complete head's live rows with common serial arithmetic.
     * @param layout Validated geometry; all spans were admitted by the caller.
     * @param initial Immutable initial head, possibly equal to working.
     * @param working Mutable complete head; the last snapshot may own this bank.
     * @param q Prepared queries, with qk_stride between rows.
     * @param k Prepared keys, with qk_stride between rows.
     * @param v Raw values, with v_stride between rows.
     * @param decay Rounded decay factors, with gate_stride between rows.
     * @param beta Rounded write strengths, with gate_stride between rows.
     * @param rows Positive number of live candidate rows.
     * @param qk_stride Physical query/key row stride.
     * @param v_stride Physical raw-value row stride.
     * @param gate_stride Physical gate row stride.
     * @param output First output row.
     * @param output_stride Physical output row stride.
     * @param snapshots Optional first post-row snapshot for this head.
     * @param snapshot_stride Complete bank stride between dense oracle rows.
     * @return Actual completed head work for the existing caller team to aggregate.
     */
    inline CPUFixedEpochObservations run(const CPUGDNStateLayout &layout, const float *initial, float *working,
        const float *q, const float *k, const float *v, const float *decay, const float *beta,
        int rows, int qk_stride, int v_stride, int gate_stride, float *output, int output_stride,
        float *snapshots = nullptr, int snapshot_stride = 0)
    {
        if (initial != working)
            std::memcpy(working, initial, static_cast<std::size_t>(layout.headFloats()) * sizeof(float));
        alignas(64) float x[4 * 512], coefficients[4 * CPUGDNStateLayout::kPeriod];
        int projection_groups = 0, grouped_rows = 0, checkpoint_flushes = 0;
        for (int first = 0; first < rows;)
        {
            const int phase = static_cast<int>(working[0]);
            const int count = std::min({4, rows - first, CPUGDNStateLayout::kPeriod - phase});
            for (int r = 0; r < count; ++r)
            {
                const int row = first + r;
                float *raw = layout.record(working, phase + r);
                std::memcpy(raw, k + static_cast<std::size_t>(row) * qk_stride, layout.keyWidth() * sizeof(float));
                std::memcpy(raw + layout.keyWidth(), v + static_cast<std::size_t>(row) * v_stride, layout.valueWidth() * sizeof(float));
                raw[layout.keyWidth() + layout.valueWidth()] = decay[row * gate_stride];
                raw[layout.keyWidth() + layout.valueWidth() + 1] = beta[row * gate_stride];
            }
            const float *queries=q+static_cast<size_t>(first)*qk_stride;
            switch(count) {
                case 1: contractQueries<1>(layout,layout.record(working,0),queries,qk_stride,phase,x,coefficients); break;
                case 2: contractQueries<2>(layout,layout.record(working,0),queries,qk_stride,phase,x,coefficients); break;
                case 3: contractQueries<3>(layout,layout.record(working,0),queries,qk_stride,phase,x,coefficients); break;
                case 4: contractQueries<4>(layout,layout.record(working,0),queries,qk_stride,phase,x,coefficients); break;
            }
            float *out = output + static_cast<std::size_t>(first) * output_stride;
            switch (count)
            {
                case 1: project<1>(layout, working+1, layout.record(working,0), x, coefficients, phase, out, output_stride); break;
                case 2: project<2>(layout, working+1, layout.record(working,0), x, coefficients, phase, out, output_stride); break;
                case 3: project<3>(layout, working+1, layout.record(working,0), x, coefficients, phase, out, output_stride); break;
                case 4: project<4>(layout, working+1, layout.record(working,0), x, coefficients, phase, out, output_stride); break;
            }
            ++projection_groups;
            if (count > 1) grouped_rows += count;
            // Publish before flushing: every non-boundary row owns the old
            // checkpoint plus exactly its own prefix of raw history.
            if (snapshots)
                for (int r = 0; r < count; ++r)
                    if (phase + r + 1 < CPUGDNStateLayout::kPeriod)
                        publish(layout, working, snapshots + static_cast<std::size_t>(first + r) * snapshot_stride, phase + r + 1);
            if (phase + count == CPUGDNStateLayout::kPeriod)
            {
                flush(layout, working);
                ++checkpoint_flushes;
                if (snapshots)
                    publish(layout, working, snapshots + static_cast<std::size_t>(first + count - 1) * snapshot_stride, 0);
            }
            else working[0] = static_cast<float>(phase + count);
            first += count;
        }
        return {.heads=1u,
            .projection_groups=static_cast<std::uint64_t>(projection_groups),
            .grouped_rows=static_cast<std::uint64_t>(grouped_rows),
            .checkpoint_flushes=static_cast<std::uint64_t>(checkpoint_flushes)};
    }

    /** @brief Maximum key width supported by L1d-private value-slice parallel prefill. */
    inline constexpr int kMaxValueSliceKeyWidth = 128;
    /** @brief Maximum value-column width per core-private value slice (128x64 = 32 KiB). */
    inline constexpr int kMaxValueSliceCols = 64;
    /** @brief Maximum recordFloats for the compact slice layout (kw + 64 + 2 <= 194). */
    inline constexpr int kMaxValueSliceRecordFloats = kMaxValueSliceKeyWidth + kMaxValueSliceCols + 2;

#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
    namespace subnormal_safe_avx512
    {
        /** @brief Exact FP32->FP64 widening for 8 lanes with zero x86 FP32 subnormal assists. */
        inline __m512d cvtFP32ToFP64NoTrap(__m256 x) noexcept
        {
            const __m256i xi = _mm256_castps_si256(x);
            const __m256i absi = _mm256_and_si256(xi, _mm256_set1_epi32(0x7FFFFFFF));
            const __mmask8 is_sub = static_cast<__mmask8>(
                _mm256_cmplt_epu32_mask(absi, _mm256_set1_epi32(0x00800000)) &
                _mm256_cmpneq_epi32_mask(absi, _mm256_setzero_si256()));
            if (__builtin_expect(is_sub == 0, 1))
                return _mm512_cvtps_pd(x);
            const __m512d d_norm = _mm512_cvtps_pd(_mm256_maskz_mov_ps(static_cast<__mmask8>(~is_sub), x));
            const __m512d d_mag = _mm512_mul_pd(_mm512_cvtepi32_pd(absi), _mm512_set1_pd(0x1p-149));
            const __mmask8 is_neg = _mm256_cmplt_epi32_mask(xi, _mm256_setzero_si256());
            return _mm512_mask_mov_pd(d_norm, is_sub, _mm512_mask_xor_pd(d_mag, is_neg, d_mag, _mm512_set1_pd(-0.0)));
        }

        /** @brief Exact IEEE-754 RNE FP64->FP32 narrowing for 8 lanes with zero subnormal assists. */
        inline __m256 cvtFP64ToFP32NoTrap(__m512d d) noexcept
        {
            const __m512i di = _mm512_castpd_si512(d);
            const __m512i absd = _mm512_and_si512(di, _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL));
            const __mmask8 is_sub = static_cast<__mmask8>(
                _mm512_cmpneq_epi64_mask(absd, _mm512_setzero_si512()) &
                _mm512_cmplt_epu64_mask(absd, _mm512_set1_epi64(0x3810000000000000LL)));
            if (__builtin_expect(is_sub == 0, 1))
                return _mm512_cvtpd_ps(d);
            const __m256 f_norm = _mm512_cvtpd_ps(_mm512_maskz_mov_pd(static_cast<__mmask8>(~is_sub), d));
            const __m512d d_scaled = _mm512_mul_pd(_mm512_castsi512_pd(absd), _mm512_set1_pd(0x1p+149));
            const __m256i mant = _mm512_cvt_roundpd_epi32(d_scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __mmask8 is_neg = _mm512_cmplt_epi64_mask(di, _mm512_setzero_si512());
            const __m256i sub_bits = _mm256_mask_or_epi32(
                mant, is_neg, mant, _mm256_set1_epi32(static_cast<int>(0x80000000u)));
            return _mm256_mask_mov_ps(f_norm, is_sub, _mm256_castsi256_ps(sub_bits));
        }

        /** @brief Round normal FP64 lanes to exact IEEE-754 RNE FP32 values kept in FP64 (zero traps). */
        inline __m512d roundToFP32AsDouble(__m512d d) noexcept
        {
            const __m512i di = _mm512_castpd_si512(d);
            const __m512i absd = _mm512_and_si512(di, _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL));
            const __mmask8 is_sub = static_cast<__mmask8>(
                _mm512_cmpneq_epi64_mask(absd, _mm512_setzero_si512()) &
                _mm512_cmplt_epu64_mask(absd, _mm512_set1_epi64(0x3810000000000000LL)));
            if (__builtin_expect(is_sub == 0, 1))
                return _mm512_cvtps_pd(_mm512_cvtpd_ps(d));
            if (is_sub == 0xFF)
            {
                return _mm512_mul_pd(
                    _mm512_roundscale_pd(_mm512_mul_pd(d, _mm512_set1_pd(0x1p+149)),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                    _mm512_set1_pd(0x1p-149));
            }
            const __m512d d_norm = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_maskz_mov_pd(static_cast<__mmask8>(~is_sub), d)));
            const __m512d d_sub = _mm512_mul_pd(
                _mm512_roundscale_pd(_mm512_mul_pd(d, _mm512_set1_pd(0x1p+149)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                _mm512_set1_pd(0x1p-149));
            return _mm512_mask_mov_pd(d_norm, is_sub, d_sub);
        }

        /** @brief Boldo-Melquiond Round-To-Odd exact FP32 FMA via Knuth TwoSum (zero double rounding). */
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        inline __m512d fmaAsDoubleRTOFallback(__m512d da, __m512d db, __m512d dc) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const __m512d p = _mm512_mul_pd(da, db);
            const __m512d s = _mm512_add_pd(p, dc);
            const __m512d v = _mm512_sub_pd(s, p);
            const __m512d e = _mm512_add_pd(_mm512_sub_pd(p, _mm512_sub_pd(s, v)), _mm512_sub_pd(dc, v));
            const __m512i si = _mm512_castpd_si512(s);
            const __m512i ei = _mm512_castpd_si512(e);
            const __m512i abs_s = _mm512_and_si512(si, _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL));
            const __m512i abs_e = _mm512_and_si512(ei, _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL));
            const __mmask8 finite_s = _mm512_cmplt_epu64_mask(abs_s, _mm512_set1_epi64(0x7FF0000000000000LL));
            const __mmask8 nz_e = _mm512_cmpneq_epi64_mask(abs_e, _mm512_setzero_si512());
            const __mmask8 even_s = _mm512_cmpeq_epi64_mask(
                _mm512_and_si512(si, _mm512_set1_epi64(1)), _mm512_setzero_si512());
            const __mmask8 adj = static_cast<__mmask8>(finite_s & nz_e & even_s);
            __m512d s_rto = s;
            if (adj != 0)
            {
                const __mmask8 opp_sign = _mm512_cmplt_epi64_mask(_mm512_xor_si512(si, ei), _mm512_setzero_si512());
                const __m512i delta = _mm512_mask_mov_epi64(_mm512_set1_epi64(1), opp_sign, _mm512_set1_epi64(-1));
                s_rto = _mm512_castsi512_pd(_mm512_mask_add_epi64(si, adj, si, delta));
            }
            return roundToFP32AsDouble(s_rto);
        }

        /** @brief Fast exact IEEE-754 RNE FP32 FMA in FP64 with inline normal/subnormal/mixed paths. */
        inline __m512d fmaAsDoubleExact(__m512d da, __m512d db, __m512d dc) noexcept
        {
            const __m512d s = _mm512_fmadd_pd(da, db, dc);
            const __m512i si = _mm512_castpd_si512(s);
            const __m512i abs_s = _mm512_and_si512(si, _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL));
            const __mmask8 is_sub = static_cast<__mmask8>(
                _mm512_cmpneq_epi64_mask(abs_s, _mm512_setzero_si512()) &
                _mm512_cmplt_epu64_mask(abs_s, _mm512_set1_epi64(0x3810000000000000LL)));
            if (__builtin_expect(is_sub == 0, 1))
            {
                const __mmask8 tie = _mm512_cmpeq_epi64_mask(
                    _mm512_and_si512(si, _mm512_set1_epi64(0x1FFFFFFFLL)), _mm512_set1_epi64(0x10000000LL));
                if (__builtin_expect(tie == 0, 1))
                    return _mm512_cvtps_pd(_mm512_cvtpd_ps(s));
                return fmaAsDoubleRTOFallback(da, db, dc);
            }
            const __m512d sc = _mm512_mul_pd(_mm512_castsi512_pd(abs_s), _mm512_set1_pd(0x1p+149));
            const __m512d tr = _mm512_roundscale_pd(sc, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __mmask8 tie_sub = static_cast<__mmask8>(
                is_sub & _mm512_cmp_pd_mask(_mm512_sub_pd(sc, tr), _mm512_set1_pd(0.5), _CMP_EQ_OQ));
            const __mmask8 not_sub = static_cast<__mmask8>(~is_sub);
            const __mmask8 tie_norm = static_cast<__mmask8>(
                not_sub & _mm512_cmpeq_epi64_mask(
                    _mm512_and_si512(si, _mm512_set1_epi64(0x1FFFFFFFLL)), _mm512_set1_epi64(0x10000000LL)));
            if (__builtin_expect((tie_sub | tie_norm) == 0, 1))
            {
                const __m512d r_sub = _mm512_mul_pd(
                    _mm512_roundscale_pd(_mm512_mul_pd(s, _mm512_set1_pd(0x1p+149)),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                    _mm512_set1_pd(0x1p-149));
                if (is_sub == 0xFF)
                    return r_sub;
                const __m512d r_norm = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_maskz_mov_pd(not_sub, s)));
                return _mm512_mask_mov_pd(r_norm, is_sub, r_sub);
            }
            return fmaAsDoubleRTOFallback(da, db, dc);
        }

        /** @brief Return minimum unbiased binary exponent among nonzero floats in [src, src+n), or 128 if all zero. */
        inline int minNonzeroExpFP32(const float *src, int n) noexcept
        {
            const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
            const __m512i zero_i = _mm512_setzero_si512();
            __m512i min_nz = _mm512_set1_epi32(0x7F800000);
            int i = 0;
            for (; i + 16 <= n; i += 16)
            {
                const __m512i absv = _mm512_and_si512(
                    _mm512_castps_si512(_mm512_loadu_ps(src + i)), abs_mask);
                const __mmask16 nz = _mm512_cmpneq_epi32_mask(absv, zero_i);
                min_nz = _mm512_mask_min_epu32(min_nz, nz, min_nz, absv);
            }
            std::uint32_t m = static_cast<std::uint32_t>(_mm512_reduce_min_epu32(min_nz));
            for (; i < n; ++i)
            {
                std::uint32_t u = 0;
                std::memcpy(&u, src + i, sizeof(u));
                u &= 0x7FFFFFFFu;
                if (u != 0u && u < m)
                    m = u;
            }
            if (m >= 0x7F800000u)
                return 128;
            const int exp_field = static_cast<int>((m >> 23) & 0xFFu);
            return (exp_field == 0) ? -149 : (exp_field - 127);
        }

        inline int minNonzeroExpFromAbs32(std::uint32_t m) noexcept
        {
            if (m >= 0x7F800000u)
                return 128;
            const int exp_field = static_cast<int>((m >> 23) & 0xFFu);
            return (exp_field == 0) ? -149 : (exp_field - 127);
        }

        inline int minNonzeroExpFromAbs64(std::uint64_t m) noexcept
        {
            if (m >= 0x7FF0000000000000ULL)
                return 128;
            const int exp_field = static_cast<int>((m >> 52) & 0x7FFu);
            return exp_field - 1023;
        }

        inline void promoteSliceToFP64(const float *src, double *dst, int n) noexcept
        {
            for (int i = 0; i < n; i += 8)
                _mm512_store_pd(dst + i, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(src + i)));
        }

        inline void demoteSliceToFP32(const double *src, float *dst, int n) noexcept
        {
            for (int i = 0; i < n; i += 8)
                _mm256_storeu_ps(dst + i, cvtFP64ToFP32NoTrap(_mm512_load_pd(src + i)));
        }

        /** @brief Contract all 1..8 queries of one epoch in FP64 with zero subnormal assists. */
        inline void contractEpochQueriesSubnormalSafe(
            int kw,
            const float *const *k_rows,
            const float *decays,
            const float *betas,
            const float *q_base,
            int q_stride,
            int init_phase,
            int count,
            float *x_out,
            float *coeff_out) noexcept
        {
            alignas(64) double transposed[kMaxValueSliceKeyWidth * 8];
            for (int j = 0; j < kw; ++j)
            {
                alignas(32) float q8[8] = {};
                for (int r = 0; r < count; ++r)
                    q8[r] = q_base[static_cast<std::size_t>(r) * q_stride + j];
                _mm512_store_pd(transposed + j * 8, cvtFP32ToFP64NoTrap(_mm256_load_ps(q8)));
            }
            const __m512d neg_zero = _mm512_set1_pd(-0.0);
            for (int p = init_phase + count - 1; p >= 0; --p)
            {
                const float *kp = k_rows[p];
                __m512d dot = _mm512_setzero_pd();
                for (int j = 0; j < kw; ++j)
                {
                    const __m512d kv = _mm512_set1_pd(static_cast<double>(kp[j]));
                    dot = fmaAsDoubleExact(kv, _mm512_load_pd(transposed + j * 8), dot);
                }
                const __m512d eta = roundToFP32AsDouble(
                    _mm512_mul_pd(dot, _mm512_set1_pd(static_cast<double>(betas[p]))));
                alignas(32) float eta_f[8];
                _mm256_store_ps(eta_f, cvtFP64ToFP32NoTrap(eta));
                for (int r = 0; r < count; ++r)
                    if (p <= init_phase + r)
                        coeff_out[r * CPUGDNStateLayout::kPeriod + p] = eta_f[r];

                const __m512d neg_eta = _mm512_xor_pd(eta, neg_zero);
                const __m512d dec = _mm512_set1_pd(static_cast<double>(decays[p]));
                __mmask8 active = 0;
                for (int r = 0; r < count; ++r)
                    if (p <= init_phase + r)
                        active |= static_cast<__mmask8>(1u << r);
                for (int j = 0; j < kw; ++j)
                {
                    const __m512d orig = _mm512_load_pd(transposed + j * 8);
                    const __m512d kv = _mm512_set1_pd(static_cast<double>(kp[j]));
                    const __m512d inner = fmaAsDoubleExact(neg_eta, kv, orig);
                    const __m512d adj = roundToFP32AsDouble(_mm512_mul_pd(dec, inner));
                    _mm512_store_pd(transposed + j * 8, _mm512_mask_mov_pd(orig, active, adj));
                }
            }
            for (int j = 0; j < kw; ++j)
            {
                alignas(32) float x8[8];
                _mm256_store_ps(x8, cvtFP64ToFP32NoTrap(_mm512_load_pd(transposed + j * 8)));
                for (int r = 0; r < count; ++r)
                    x_out[r * kw + j] = x8[r];
            }
        }

        template <int Rows>
        inline void projectPrecomputedSubnormalSafe(
            int kw,
            int slice_cols,
            const double *d_slice_matrix,
            const float *const *v_rows,
            const float *x,
            const float *c,
            int phase,
            float *output,
            int output_stride) noexcept
        {
            static_assert(Rows >= 1 && Rows <= 8);
            int col = 0;
            if constexpr (Rows <= 4)
            {
                for (; col + 16 <= slice_cols; col += 16)
                {
                    __m512d sums[Rows][2];
#pragma GCC unroll 4
                    for (int r = 0; r < Rows; ++r)
                    {
                        sums[r][0] = _mm512_setzero_pd();
                        sums[r][1] = _mm512_setzero_pd();
                    }
                    for (int j = 0; j < kw; ++j)
                    {
                        const double *row_ptr = d_slice_matrix + static_cast<std::size_t>(j) * slice_cols + col;
                        const __m512d s0 = _mm512_load_pd(row_ptr);
                        const __m512d s1 = _mm512_load_pd(row_ptr + 8);
#pragma GCC unroll 4
                        for (int r = 0; r < Rows; ++r)
                        {
                            const __m512d xv = _mm512_set1_pd(static_cast<double>(x[r * kw + j]));
                            sums[r][0] = fmaAsDoubleExact(s0, xv, sums[r][0]);
                            sums[r][1] = fmaAsDoubleExact(s1, xv, sums[r][1]);
                        }
                    }
#pragma GCC unroll 4
                    for (int r = 0; r < Rows; ++r)
                    {
                        for (int p = 0; p <= phase + r; ++p)
                        {
                            const __m512d cv = _mm512_set1_pd(static_cast<double>(c[r * CPUGDNStateLayout::kPeriod + p]));
                            const float *vp = v_rows[p] + col;
                            sums[r][0] = fmaAsDoubleExact(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(vp)), sums[r][0]);
                            sums[r][1] = fmaAsDoubleExact(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(vp + 8)), sums[r][1]);
                        }
                        float *dst = output + static_cast<std::size_t>(r) * output_stride + col;
                        _mm256_storeu_ps(dst, cvtFP64ToFP32NoTrap(sums[r][0]));
                        _mm256_storeu_ps(dst + 8, cvtFP64ToFP32NoTrap(sums[r][1]));
                    }
                }
            }
            for (; col + 8 <= slice_cols; col += 8)
            {
                __m512d sums[Rows];
#pragma GCC unroll 8
                for (int r = 0; r < Rows; ++r)
                    sums[r] = _mm512_setzero_pd();
                for (int j = 0; j < kw; ++j)
                {
                    const __m512d s0 = _mm512_load_pd(d_slice_matrix + static_cast<std::size_t>(j) * slice_cols + col);
#pragma GCC unroll 8
                    for (int r = 0; r < Rows; ++r)
                        sums[r] = fmaAsDoubleExact(s0, _mm512_set1_pd(static_cast<double>(x[r * kw + j])), sums[r]);
                }
#pragma GCC unroll 8
                for (int r = 0; r < Rows; ++r)
                {
                    for (int p = 0; p <= phase + r; ++p)
                    {
                        const __m512d cv = _mm512_set1_pd(static_cast<double>(c[r * CPUGDNStateLayout::kPeriod + p]));
                        sums[r] = fmaAsDoubleExact(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(v_rows[p] + col)), sums[r]);
                    }
                    _mm256_storeu_ps(output + static_cast<std::size_t>(r) * output_stride + col, cvtFP64ToFP32NoTrap(sums[r]));
                }
            }
        }

        template <int Vecs64>
        inline void flushTileSubnormalSafe(
            int kw,
            int slice_cols,
            double *d_slice_matrix,
            const float *const *k_rows,
            const float *const *v_rows,
            const float *decays,
            const float *betas,
            std::uint64_t &min_nonzero_abs64_out) noexcept
        {
            const __m512d first_decay = _mm512_set1_pd(static_cast<double>(decays[0]));
            const __m512d neg_one = _mm512_set1_pd(-1.0);
            __m512d sums[Vecs64];
#pragma GCC unroll 4
            for (int z = 0; z < Vecs64; ++z)
                sums[z] = _mm512_setzero_pd();
            for (int j = 0; j < kw; ++j)
            {
                const __m512d key = _mm512_set1_pd(static_cast<double>(k_rows[0][j]));
                double *row = d_slice_matrix + static_cast<std::size_t>(j) * slice_cols;
#pragma GCC unroll 4
                for (int z = 0; z < Vecs64; ++z)
                {
                    const __m512d decayed = roundToFP32AsDouble(_mm512_mul_pd(_mm512_load_pd(row + z * 8), first_decay));
                    _mm512_store_pd(row + z * 8, decayed);
                    sums[z] = fmaAsDoubleExact(decayed, key, sums[z]);
                }
            }
            for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
            {
                const __m512d beta = _mm512_set1_pd(static_cast<double>(betas[p]));
#pragma GCC unroll 4
                for (int z = 0; z < Vecs64; ++z)
                {
                    const __m512d vp = cvtFP32ToFP64NoTrap(_mm256_loadu_ps(v_rows[p] + z * 8));
                    const __m512d diff = fmaAsDoubleExact(neg_one, sums[z], vp);
                    sums[z] = roundToFP32AsDouble(_mm512_mul_pd(diff, beta));
                }
                if (p + 1 < CPUGDNStateLayout::kPeriod)
                {
                    const __m512d next_decay = _mm512_set1_pd(static_cast<double>(decays[p + 1]));
                    __m512d next_sums[Vecs64];
#pragma GCC unroll 4
                    for (int z = 0; z < Vecs64; ++z)
                        next_sums[z] = _mm512_setzero_pd();
                    for (int j = 0; j < kw; ++j)
                    {
                        const __m512d key = _mm512_set1_pd(static_cast<double>(k_rows[p][j]));
                        const __m512d next_key = _mm512_set1_pd(static_cast<double>(k_rows[p + 1][j]));
                        double *row = d_slice_matrix + static_cast<std::size_t>(j) * slice_cols;
#pragma GCC unroll 4
                        for (int z = 0; z < Vecs64; ++z)
                        {
                            const __m512d updated = fmaAsDoubleExact(key, sums[z], _mm512_load_pd(row + z * 8));
                            const __m512d decayed = roundToFP32AsDouble(_mm512_mul_pd(updated, next_decay));
                            next_sums[z] = fmaAsDoubleExact(decayed, next_key, next_sums[z]);
                            _mm512_store_pd(row + z * 8, decayed);
                        }
                    }
#pragma GCC unroll 4
                    for (int z = 0; z < Vecs64; ++z)
                        sums[z] = next_sums[z];
                }
                else
                {
                    const __m512i abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
                    const __m512i zero_i = _mm512_setzero_si512();
                    __m512i min_nz = _mm512_set1_epi64(0x7FF0000000000000LL);
                    for (int j = 0; j < kw; ++j)
                    {
                        const __m512d key = _mm512_set1_pd(static_cast<double>(k_rows[p][j]));
                        double *row = d_slice_matrix + static_cast<std::size_t>(j) * slice_cols;
#pragma GCC unroll 4
                        for (int z = 0; z < Vecs64; ++z)
                        {
                            const __m512d updated = fmaAsDoubleExact(key, sums[z], _mm512_load_pd(row + z * 8));
                            _mm512_store_pd(row + z * 8, updated);
                            const __m512i absv = _mm512_and_si512(_mm512_castpd_si512(updated), abs_mask);
                            const __mmask8 nz = _mm512_cmpneq_epi64_mask(absv, zero_i);
                            min_nz = _mm512_mask_min_epu64(min_nz, nz, min_nz, absv);
                        }
                    }
                    min_nonzero_abs64_out = static_cast<std::uint64_t>(_mm512_reduce_min_epu64(min_nz));
                }
            }
        }
    } // namespace subnormal_safe_avx512
#endif

    /**
     * @brief Contract all 1..8 queries of one epoch once per head (shared by all value slices).
     *
     * Runs all 8 queries in parallel in one AVX2 `__m256` vector (or trap-free AVX-512 FP64-RTO
     * `__m512d` when `subnormal_risk` is set) with bit-identical backward history order.
     */
    inline void contractEpochQueries(
        int kw,
        const float *const *k_rows,
        const float *decays,
        const float *betas,
        const float *q_base,
        int q_stride,
        int init_phase,
        int count,
        float *x_out,
        float *coeff_out,
        bool subnormal_risk) noexcept
    {
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
        if (subnormal_risk && activeISALevel() >= ISALevel::AVX512 && kw <= kMaxValueSliceKeyWidth)
        {
            subnormal_safe_avx512::contractEpochQueriesSubnormalSafe(
                kw, k_rows, decays, betas, q_base, q_stride, init_phase, count, x_out, coeff_out);
            return;
        }
#else
        (void)subnormal_risk;
#endif
#if defined(__AVX2__)
        if (count > 1 && activeISALevel() >= ISALevel::AVX2 && kw <= kMaxValueSliceKeyWidth)
        {
            alignas(32) float transposed[kMaxValueSliceKeyWidth * 8];
            for (int j = 0; j < kw; ++j)
            {
                for (int r = 0; r < 8; ++r)
                    transposed[j * 8 + r] = (r < count) ? q_base[static_cast<std::size_t>(r) * q_stride + j] : 0.0f;
            }
            const __m256 neg_zero = _mm256_set1_ps(-0.0f);
            for (int p = init_phase + count - 1; p >= 0; --p)
            {
                const float *kp = k_rows[p];
                __m256 dot = _mm256_setzero_ps();
                for (int j = 0; j < kw; ++j)
                    dot = _mm256_fmadd_ps(_mm256_set1_ps(kp[j]), _mm256_load_ps(transposed + j * 8), dot);
                const __m256 eta = _mm256_mul_ps(dot, _mm256_set1_ps(betas[p]));
                alignas(32) float lanes[8];
                _mm256_store_ps(lanes, eta);
                for (int r = 0; r < count; ++r)
                    if (p <= init_phase + r)
                        coeff_out[r * CPUGDNStateLayout::kPeriod + p] = lanes[r];
                const __m256 neg_eta = _mm256_xor_ps(eta, neg_zero);
                const __m256 dec = _mm256_set1_ps(decays[p]);
                const __m256 active = _mm256_castsi256_ps(_mm256_setr_epi32(
                    (0 < count && p <= init_phase + 0) ? -1 : 0,
                    (1 < count && p <= init_phase + 1) ? -1 : 0,
                    (2 < count && p <= init_phase + 2) ? -1 : 0,
                    (3 < count && p <= init_phase + 3) ? -1 : 0,
                    (4 < count && p <= init_phase + 4) ? -1 : 0,
                    (5 < count && p <= init_phase + 5) ? -1 : 0,
                    (6 < count && p <= init_phase + 6) ? -1 : 0,
                    (7 < count && p <= init_phase + 7) ? -1 : 0));
                for (int j = 0; j < kw; ++j)
                {
                    const __m256 orig = _mm256_load_ps(transposed + j * 8);
                    const __m256 adj = _mm256_mul_ps(dec, _mm256_fmadd_ps(neg_eta, _mm256_set1_ps(kp[j]), orig));
                    _mm256_store_ps(transposed + j * 8, _mm256_blendv_ps(orig, adj, active));
                }
            }
            for (int j = 0; j < kw; ++j)
                for (int r = 0; r < count; ++r)
                    x_out[r * kw + j] = transposed[j * 8 + r];
            return;
        }
#endif
        for (int r = 0; r < count; ++r)
        {
            float *query = x_out + static_cast<std::size_t>(r) * kw;
            std::memcpy(query, q_base + static_cast<std::size_t>(r) * q_stride,
                        static_cast<std::size_t>(kw) * sizeof(float));
            for (int p = init_phase + r; p >= 0; --p)
            {
                coeff_out[r * CPUGDNStateLayout::kPeriod + p] =
                    prepareAdjustedGDNReadout(query, k_rows[p], decays[p], betas[p], kw, query);
            }
        }
    }

    /** @brief Project 1..4 precomputed queries directly over a compact L1d checkpoint slice. */
    template <class SIMD, int Rows, int Vectors>
    inline void projectPrecomputedTile(
        int kw,
        int slice_cols,
        const float *slice_matrix,
        const float *const *v_rows,
        const float *x,
        const float *c,
        int phase,
        int first,
        float *output,
        int output_stride) noexcept
    {
        typename SIMD::Value sums[Rows][Vectors];
#pragma GCC unroll 4
        for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
                sums[r][z] = SIMD::zero();
        for (int j = 0; j < kw; ++j)
        {
            const float *m_row = slice_matrix + static_cast<std::size_t>(j) * slice_cols + first;
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
            {
                const auto s = SIMD::load(m_row + z * SIMD::width);
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
                    sums[r][z] = SIMD::fma(s, SIMD::broadcast(x[r * kw + j]), sums[r][z]);
            }
        }
#pragma GCC unroll 4
        for (int r = 0; r < Rows; ++r)
        {
            for (int p = 0; p <= phase + r; ++p)
            {
                const auto coeff = SIMD::broadcast(c[r * CPUGDNStateLayout::kPeriod + p]);
                const float *vp = v_rows[p] + first;
#pragma GCC unroll 8
                for (int z = 0; z < Vectors; ++z)
                    sums[r][z] = SIMD::fma(coeff, SIMD::load(vp + z * SIMD::width), sums[r][z]);
            }
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
                SIMD::store(output + static_cast<std::size_t>(r) * output_stride + first + z * SIMD::width, sums[r][z]);
        }
    }

    template <int Rows>
    inline void projectPrecomputedSlice(
        int kw,
        int slice_cols,
        const float *slice_matrix,
        const float *const *v_rows,
        const float *x,
        const float *c,
        int phase,
        float *output,
        int output_stride) noexcept
    {
        int vi = 0;
#if defined(__AVX512F__)
        if (activeISALevel() == ISALevel::AVX512)
        {
            constexpr int v512 = Rows <= 2 ? 4 : 2;
            for (; vi + v512 * 16 <= slice_cols; vi += v512 * 16)
                projectPrecomputedTile<SIMD512, Rows, v512>(kw, slice_cols, slice_matrix, v_rows, x, c, phase, vi, output, output_stride);
            for (; vi + 32 <= slice_cols; vi += 32)
                projectPrecomputedTile<SIMD512, Rows, 2>(kw, slice_cols, slice_matrix, v_rows, x, c, phase, vi, output, output_stride);
            for (; vi + 16 <= slice_cols; vi += 16)
                projectPrecomputedTile<SIMD512, Rows, 1>(kw, slice_cols, slice_matrix, v_rows, x, c, phase, vi, output, output_stride);
        }
#endif
#if defined(__AVX2__)
        if (activeISALevel() >= ISALevel::AVX2)
        {
            constexpr int v256 = Rows <= 2 ? 4 : 2;
            for (; vi + v256 * 8 <= slice_cols; vi += v256 * 8)
                projectPrecomputedTile<SIMD256, Rows, v256>(kw, slice_cols, slice_matrix, v_rows, x, c, phase, vi, output, output_stride);
            for (; vi + 8 <= slice_cols; vi += 8)
                projectPrecomputedTile<SIMD256, Rows, 1>(kw, slice_cols, slice_matrix, v_rows, x, c, phase, vi, output, output_stride);
        }
#endif
#if LLAMINAR_COMPILED_WITH_NEON
        constexpr int nz = Rows <= 2 ? 8 : 4;
        for (; vi + nz * 4 <= slice_cols; vi += nz * 4)
            projectPrecomputedTile<Probe128, Rows, nz>(kw, slice_cols, slice_matrix, v_rows, x, c, phase, vi, output, output_stride);
        for (; vi + 4 <= slice_cols; vi += 4)
            projectPrecomputedTile<Probe128, Rows, 1>(kw, slice_cols, slice_matrix, v_rows, x, c, phase, vi, output, output_stride);
#endif
        for (; vi < slice_cols; ++vi)
        {
            for (int r = 0; r < Rows; ++r)
            {
                float sum = 0.0f;
                for (int j = 0; j < kw; ++j)
                    sum = std::fma(slice_matrix[static_cast<std::size_t>(j) * slice_cols + vi], x[r * kw + j], sum);
                for (int p = 0; p <= phase + r; ++p)
                    sum = std::fma(c[r * CPUGDNStateLayout::kPeriod + p], v_rows[p][vi], sum);
                output[static_cast<std::size_t>(r) * output_stride + vi] = sum;
            }
        }
    }

    /** @brief Flush an L1d-resident checkpoint slice reading k/v directly (zero record copies) + track min nonzero magnitude. */
    template <class SIMD, int Vectors>
    inline void flushCompactTile(
        int kw,
        int slice_cols,
        float *slice_matrix,
        const float *const *k_rows,
        const float *const *v_rows,
        const float *decays,
        const float *betas,
        int first,
        std::uint32_t &min_nonzero_abs32_out) noexcept
    {
        const auto first_decay = SIMD::broadcast(decays[0]);
        typename SIMD::Value sums[Vectors];
#pragma GCC unroll 4
        for (int z = 0; z < Vectors; ++z)
            sums[z] = SIMD::zero();
        for (int j = 0; j < kw; ++j)
        {
            const auto key = SIMD::broadcast(k_rows[0][j]);
            float *row = slice_matrix + static_cast<std::size_t>(j) * slice_cols + first;
#pragma GCC unroll 4
            for (int z = 0; z < Vectors; ++z)
            {
                const auto decayed = SIMD::mul(SIMD::load(row + z * SIMD::width), first_decay);
                SIMD::store(row + z * SIMD::width, decayed);
                sums[z] = SIMD::fma(decayed, key, sums[z]);
            }
        }
        for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
        {
            const auto beta = SIMD::broadcast(betas[p]);
            const float *vp = v_rows[p] + first;
#pragma GCC unroll 4
            for (int z = 0; z < Vectors; ++z)
                sums[z] = SIMD::mul(SIMD::sub(SIMD::load(vp + z * SIMD::width), sums[z]), beta);
            if (p + 1 < CPUGDNStateLayout::kPeriod)
            {
                const auto next_decay = SIMD::broadcast(decays[p + 1]);
                typename SIMD::Value next_sums[Vectors];
#pragma GCC unroll 4
                for (int z = 0; z < Vectors; ++z)
                    next_sums[z] = SIMD::zero();
                for (int j = 0; j < kw; ++j)
                {
                    const auto key = SIMD::broadcast(k_rows[p][j]);
                    const auto next_key = SIMD::broadcast(k_rows[p + 1][j]);
                    float *row = slice_matrix + static_cast<std::size_t>(j) * slice_cols + first;
#pragma GCC unroll 4
                    for (int z = 0; z < Vectors; ++z)
                    {
                        float *target = row + z * SIMD::width;
                        const auto updated = SIMD::fma(key, sums[z], SIMD::load(target));
                        const auto decayed = SIMD::mul(updated, next_decay);
                        next_sums[z] = SIMD::fma(decayed, next_key, next_sums[z]);
                        SIMD::store(target, decayed);
                    }
                }
#pragma GCC unroll 4
                for (int z = 0; z < Vectors; ++z)
                    sums[z] = next_sums[z];
            }
            else
            {
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                if constexpr (std::is_same_v<SIMD, SIMD512>)
                {
                    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
                    const __m512i zero_i = _mm512_setzero_si512();
                    __m512i min_nz = _mm512_set1_epi32(0x7F800000);
                    for (int j = 0; j < kw; ++j)
                    {
                        const auto key = SIMD::broadcast(k_rows[p][j]);
                        float *row = slice_matrix + static_cast<std::size_t>(j) * slice_cols + first;
#pragma GCC unroll 4
                        for (int z = 0; z < Vectors; ++z)
                        {
                            float *target = row + z * SIMD::width;
                            const __m512 updated = SIMD::fma(key, sums[z], SIMD::load(target));
                            SIMD::store(target, updated);
                            const __m512i absv = _mm512_and_si512(_mm512_castps_si512(updated), abs_mask);
                            const __mmask16 nz = _mm512_cmpneq_epi32_mask(absv, zero_i);
                            min_nz = _mm512_mask_min_epu32(min_nz, nz, min_nz, absv);
                        }
                    }
                    const std::uint32_t tile_min = static_cast<std::uint32_t>(_mm512_reduce_min_epu32(min_nz));
                    if (tile_min < min_nonzero_abs32_out)
                        min_nonzero_abs32_out = tile_min;
                    continue;
                }
#endif
                (void)min_nonzero_abs32_out;
                for (int j = 0; j < kw; ++j)
                {
                    const auto key = SIMD::broadcast(k_rows[p][j]);
                    float *row = slice_matrix + static_cast<std::size_t>(j) * slice_cols + first;
#pragma GCC unroll 4
                    for (int z = 0; z < Vectors; ++z)
                    {
                        float *target = row + z * SIMD::width;
                        SIMD::store(target, SIMD::fma(key, sums[z], SIMD::load(target)));
                    }
                }
            }
        }
    }

    /**
     * @brief Advance one independent value slice `[v_begin, v_end)` using precomputed head queries
     *        and zero-trap FP64-exact subnormal acceleration on AVX-512.
     */
    inline CPUFixedEpochObservations runValueSlicePrecomputed(
        const CPUGDNStateLayout &layout,
        const float *initial,
        float *working,
        const float *k,
        const float *v,
        const float *decay,
        const float *beta,
        const float *precomputed_x,
        const float *precomputed_coeff,
        const std::uint8_t *epoch_subnormal_flags,
        int rows,
        int qk_stride,
        int v_stride,
        int gate_stride,
        float *output,
        int output_stride,
        int v_begin,
        int v_end) noexcept
    {
        const int kw = layout.keyWidth();
        const int vw = layout.valueWidth();
        const int slice_cols = v_end - v_begin;
        const int init_phase = static_cast<int>(initial[0]);

        alignas(64) float slice_matrix[kMaxValueSliceKeyWidth * kMaxValueSliceCols];
        const float *src_mat = initial + 1;
        for (int j = 0; j < kw; ++j)
        {
            std::memcpy(slice_matrix + static_cast<std::size_t>(j) * slice_cols,
                        src_mat + static_cast<std::size_t>(j) * vw + v_begin,
                        static_cast<std::size_t>(slice_cols) * sizeof(float));
        }

#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
        const bool can_subnormal_avx512 =
            (activeISALevel() >= ISALevel::AVX512) &&
            (slice_cols == 8 || slice_cols == 16 || slice_cols == 32 || slice_cols == 64);
        alignas(64) double d_slice_matrix[kMaxValueSliceKeyWidth * kMaxValueSliceCols];
        bool in_fp64 = false;
        int min_state_exp = can_subnormal_avx512
                                ? subnormal_safe_avx512::minNonzeroExpFP32(slice_matrix, kw * slice_cols)
                                : 128;
        if (can_subnormal_avx512 && min_state_exp < -122)
        {
            subnormal_safe_avx512::promoteSliceToFP64(slice_matrix, d_slice_matrix, kw * slice_cols);
            in_fp64 = true;
        }
#endif

        int projection_groups = 0, grouped_rows = 0, checkpoint_flushes = 0;
        int phase = init_phase;
        int epoch_idx = 0;
        for (int epoch_first = 0; epoch_first < rows; ++epoch_idx)
        {
            const int epoch_len = std::min(rows - epoch_first, CPUGDNStateLayout::kPeriod - phase);
            const float *k_rows[CPUGDNStateLayout::kPeriod];
            const float *v_rows[CPUGDNStateLayout::kPeriod];
            float decays[CPUGDNStateLayout::kPeriod];
            float betas[CPUGDNStateLayout::kPeriod];
            for (int p = 0; p < phase; ++p)
            {
                const float *rec = layout.record(initial, p);
                k_rows[p] = rec;
                v_rows[p] = rec + kw + v_begin;
                decays[p] = rec[kw + vw];
                betas[p] = rec[kw + vw + 1];
            }
            for (int r = 0; r < epoch_len; ++r)
            {
                const int row = epoch_first + r;
                const int p = phase + r;
                k_rows[p] = k + static_cast<std::size_t>(row) * qk_stride;
                v_rows[p] = v + static_cast<std::size_t>(row) * v_stride + v_begin;
                decays[p] = decay[row * gate_stride];
                betas[p] = beta[row * gate_stride];
            }

#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
            // epoch_subnormal_flags[e] encodes the exact binary exponent drop of epoch decays:
            //   0..254 = ceil(-log2(prod_nonzero_decays)), 255 = unconditional tiny decay (< 2^-30 or prod < 2^-200).
            const int epoch_drop = (can_subnormal_avx512 && epoch_subnormal_flags)
                                       ? static_cast<int>(epoch_subnormal_flags[epoch_idx])
                                       : 0;
            const bool epoch_needs_fp64 =
                can_subnormal_avx512 &&
                (epoch_drop >= 255 || (min_state_exp < 128 && (min_state_exp - epoch_drop) < -122));
            if (!in_fp64 && epoch_needs_fp64)
            {
                subnormal_safe_avx512::promoteSliceToFP64(slice_matrix, d_slice_matrix, kw * slice_cols);
                in_fp64 = true;
            }
#endif

            int local_phase = phase;
            for (int off = 0; off < epoch_len;)
            {
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                const int max_group = (in_fp64 && slice_cols == 8) ? 8 : 4;
#else
                const int max_group = 4;
#endif
                const int count = std::min(max_group, epoch_len - off);
                const int row0 = epoch_first + off;
                const float *x_ptr = precomputed_x + static_cast<std::size_t>(row0) * kw;
                const float *c_ptr = precomputed_coeff + static_cast<std::size_t>(row0) * CPUGDNStateLayout::kPeriod;
                float *out_ptr = output + static_cast<std::size_t>(row0) * output_stride + v_begin;
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                if (in_fp64)
                {
                    switch (count)
                    {
                        case 1: subnormal_safe_avx512::projectPrecomputedSubnormalSafe<1>(kw, slice_cols, d_slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 2: subnormal_safe_avx512::projectPrecomputedSubnormalSafe<2>(kw, slice_cols, d_slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 3: subnormal_safe_avx512::projectPrecomputedSubnormalSafe<3>(kw, slice_cols, d_slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 4: subnormal_safe_avx512::projectPrecomputedSubnormalSafe<4>(kw, slice_cols, d_slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 5: subnormal_safe_avx512::projectPrecomputedSubnormalSafe<5>(kw, slice_cols, d_slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 6: subnormal_safe_avx512::projectPrecomputedSubnormalSafe<6>(kw, slice_cols, d_slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 7: subnormal_safe_avx512::projectPrecomputedSubnormalSafe<7>(kw, slice_cols, d_slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 8: subnormal_safe_avx512::projectPrecomputedSubnormalSafe<8>(kw, slice_cols, d_slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                    }
                }
                else
#endif
                {
                    switch (count)
                    {
                        case 1: projectPrecomputedSlice<1>(kw, slice_cols, slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 2: projectPrecomputedSlice<2>(kw, slice_cols, slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 3: projectPrecomputedSlice<3>(kw, slice_cols, slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                        case 4: projectPrecomputedSlice<4>(kw, slice_cols, slice_matrix, v_rows, x_ptr, c_ptr, local_phase, out_ptr, output_stride); break;
                    }
                }
                ++projection_groups;
                if (count > 1)
                    grouped_rows += count;
                local_phase += count;
                off += count;
            }

            if (phase + epoch_len == CPUGDNStateLayout::kPeriod)
            {
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                if (in_fp64)
                {
                    std::uint64_t min_nz64 = 0x7FF0000000000000ULL;
                    if (slice_cols == 32)
                        subnormal_safe_avx512::flushTileSubnormalSafe<4>(kw, slice_cols, d_slice_matrix, k_rows, v_rows, decays, betas, min_nz64);
                    else if (slice_cols == 64)
                        subnormal_safe_avx512::flushTileSubnormalSafe<8>(kw, slice_cols, d_slice_matrix, k_rows, v_rows, decays, betas, min_nz64);
                    else if (slice_cols == 16)
                        subnormal_safe_avx512::flushTileSubnormalSafe<2>(kw, slice_cols, d_slice_matrix, k_rows, v_rows, decays, betas, min_nz64);
                    else
                        subnormal_safe_avx512::flushTileSubnormalSafe<1>(kw, slice_cols, d_slice_matrix, k_rows, v_rows, decays, betas, min_nz64);
                    min_state_exp = subnormal_safe_avx512::minNonzeroExpFromAbs64(min_nz64);
                    const int next_drop = (epoch_first + epoch_len < rows && epoch_subnormal_flags)
                                              ? static_cast<int>(epoch_subnormal_flags[epoch_idx + 1])
                                              : 0;
                    const bool next_safe = (next_drop < 255) &&
                                           (min_state_exp >= -118) &&
                                           (min_state_exp >= 128 || (min_state_exp - next_drop) >= -122);
                    if (next_safe)
                    {
                        subnormal_safe_avx512::demoteSliceToFP32(d_slice_matrix, slice_matrix, kw * slice_cols);
                        in_fp64 = false;
                    }
                }
                else
#endif
                {
                    std::uint32_t min_nz32 = 0x7F800000u;
                    int vi = 0;
#if defined(__AVX512F__)
                    if (activeISALevel() == ISALevel::AVX512)
                    {
                        for (; vi + 32 <= slice_cols; vi += 32)
                            flushCompactTile<SIMD512, 2>(kw, slice_cols, slice_matrix, k_rows, v_rows, decays, betas, vi, min_nz32);
                        for (; vi + 16 <= slice_cols; vi += 16)
                            flushCompactTile<SIMD512, 1>(kw, slice_cols, slice_matrix, k_rows, v_rows, decays, betas, vi, min_nz32);
                    }
#endif
#if defined(__AVX2__)
                    if (activeISALevel() >= ISALevel::AVX2)
                    {
                        for (; vi + 32 <= slice_cols; vi += 32)
                            flushCompactTile<SIMD256, 4>(kw, slice_cols, slice_matrix, k_rows, v_rows, decays, betas, vi, min_nz32);
                        for (; vi + 8 <= slice_cols; vi += 8)
                            flushCompactTile<SIMD256, 1>(kw, slice_cols, slice_matrix, k_rows, v_rows, decays, betas, vi, min_nz32);
                    }
#endif
#if LLAMINAR_COMPILED_WITH_NEON
                    for (; vi + 16 <= slice_cols; vi += 16)
                        flushCompactTile<Probe128, 4>(kw, slice_cols, slice_matrix, k_rows, v_rows, decays, betas, vi, min_nz32);
                    for (; vi + 4 <= slice_cols; vi += 4)
                        flushCompactTile<Probe128, 1>(kw, slice_cols, slice_matrix, k_rows, v_rows, decays, betas, vi, min_nz32);
#endif
                    for (; vi < slice_cols; ++vi)
                    {
                        float projection = 0.0f;
                        for (int j = 0; j < kw; ++j)
                        {
                            const float decayed = slice_matrix[static_cast<std::size_t>(j) * slice_cols + vi] * decays[0];
                            slice_matrix[static_cast<std::size_t>(j) * slice_cols + vi] = decayed;
                            projection = std::fma(decayed, k_rows[0][j], projection);
                        }
                        for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
                        {
                            const float delta = (v_rows[p][vi] - projection) * betas[p];
                            if (p + 1 < CPUGDNStateLayout::kPeriod)
                            {
                                float next_proj = 0.0f;
                                for (int j = 0; j < kw; ++j)
                                {
                                    float *target = slice_matrix + static_cast<std::size_t>(j) * slice_cols + vi;
                                    const float updated = std::fma(k_rows[p][j], delta, *target);
                                    const float decayed = updated * decays[p + 1];
                                    next_proj = std::fma(decayed, k_rows[p + 1][j], next_proj);
                                    *target = decayed;
                                }
                                projection = next_proj;
                            }
                            else
                            {
                                for (int j = 0; j < kw; ++j)
                                {
                                    float *target = slice_matrix + static_cast<std::size_t>(j) * slice_cols + vi;
                                    *target = std::fma(k_rows[p][j], delta, *target);
                                }
                            }
                        }
                    }
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                    if (can_subnormal_avx512)
                    {
                        min_state_exp = subnormal_safe_avx512::minNonzeroExpFromAbs32(min_nz32);
                        if (min_state_exp < -122)
                        {
                            subnormal_safe_avx512::promoteSliceToFP64(slice_matrix, d_slice_matrix, kw * slice_cols);
                            in_fp64 = true;
                        }
                    }
#endif
                }
                phase = 0;
                ++checkpoint_flushes;
            }
            else
            {
                phase += epoch_len;
            }
            epoch_first += epoch_len;
        }

#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
        if (in_fp64)
            subnormal_safe_avx512::demoteSliceToFP32(d_slice_matrix, slice_matrix, kw * slice_cols);
#endif

        float *dst_mat = working + 1;
        for (int j = 0; j < kw; ++j)
        {
            std::memcpy(dst_mat + static_cast<std::size_t>(j) * vw + v_begin,
                        slice_matrix + static_cast<std::size_t>(j) * slice_cols,
                        static_cast<std::size_t>(slice_cols) * sizeof(float));
        }

        return {.heads = 1u,
                .projection_groups = static_cast<std::uint64_t>(projection_groups),
                .grouped_rows = static_cast<std::uint64_t>(grouped_rows),
                .checkpoint_flushes = static_cast<std::uint64_t>(checkpoint_flushes)};
    }

    /**
     * @brief Advance one independent value slice `[v_begin, v_end)` in core-private storage.
     *
     * Stages the head's `[kw x slice_cols]` checkpoint slice (`<= 32 KiB`) once from `initial + 1`
     * into a core-private stack buffer, executes all epochs locally (eliminating cross-core MESIF
     * coherency bouncing), and writes the terminal slice back to `working + 1` once. Preserves
     * exact bit-for-bit FP32 arithmetic and IEEE subnormals.
     */
    inline CPUFixedEpochObservations runValueSlice(const CPUGDNStateLayout &layout, const float *initial, float *working,
        const float *q, const float *k, const float *v, const float *decay, const float *beta,
        int rows, int qk_stride, int v_stride, int gate_stride, float *output, int output_stride,
        int v_begin, int v_end)
    {
        const int kw = layout.keyWidth();
        const int vw = layout.valueWidth();
        const int slice_cols = v_end - v_begin;
        const CPUGDNStateLayout slice_layout(1, kw, slice_cols);
        const int srf = slice_layout.recordFloats();

        alignas(64) float slice_matrix[kMaxValueSliceKeyWidth * kMaxValueSliceCols];
        alignas(64) float local_records[CPUGDNStateLayout::kPeriod * kMaxValueSliceRecordFloats];
        alignas(64) float x[4 * 512], coefficients[4 * CPUGDNStateLayout::kPeriod];

        // Stage initial checkpoint slice once from shared state into core-private L1d.
        const float *src_mat = initial + 1;
        for (int j = 0; j < kw; ++j)
            std::memcpy(slice_matrix + static_cast<size_t>(j) * slice_cols,
                src_mat + static_cast<size_t>(j) * vw + v_begin,
                static_cast<size_t>(slice_cols) * sizeof(float));

        int phase = static_cast<int>(initial[0]);
        for (int p = 0; p < phase; ++p)
        {
            const float *src_rec = layout.record(initial, p);
            float *dst_rec = local_records + static_cast<size_t>(p) * srf;
            std::memcpy(dst_rec, src_rec, static_cast<size_t>(kw) * sizeof(float));
            std::memcpy(dst_rec + kw, src_rec + kw + v_begin, static_cast<size_t>(slice_cols) * sizeof(float));
            dst_rec[kw + slice_cols] = src_rec[kw + vw];
            dst_rec[kw + slice_cols + 1] = src_rec[kw + vw + 1];
        }

        int projection_groups = 0, grouped_rows = 0, checkpoint_flushes = 0;
        for (int first = 0; first < rows;)
        {
            const int count = std::min({4, rows - first, CPUGDNStateLayout::kPeriod - phase});
            for (int r = 0; r < count; ++r)
            {
                const int row = first + r;
                float *raw = local_records + static_cast<size_t>(phase + r) * srf;
                std::memcpy(raw, k + static_cast<std::size_t>(row) * qk_stride, kw * sizeof(float));
                std::memcpy(raw + kw, v + static_cast<std::size_t>(row) * v_stride + v_begin,
                    static_cast<std::size_t>(slice_cols) * sizeof(float));
                raw[kw + slice_cols] = decay[row * gate_stride];
                raw[kw + slice_cols + 1] = beta[row * gate_stride];
            }
            const float *queries = q + static_cast<size_t>(first) * qk_stride;
            switch (count)
            {
                case 1: contractQueries<1>(slice_layout, local_records, queries, qk_stride, phase, x, coefficients); break;
                case 2: contractQueries<2>(slice_layout, local_records, queries, qk_stride, phase, x, coefficients); break;
                case 3: contractQueries<3>(slice_layout, local_records, queries, qk_stride, phase, x, coefficients); break;
                case 4: contractQueries<4>(slice_layout, local_records, queries, qk_stride, phase, x, coefficients); break;
            }
            float *out = output + static_cast<std::size_t>(first) * output_stride + v_begin;
            switch (count)
            {
                case 1: projectRange<1>(slice_layout, slice_matrix, local_records, x, coefficients, phase, out, output_stride, 0, slice_cols); break;
                case 2: projectRange<2>(slice_layout, slice_matrix, local_records, x, coefficients, phase, out, output_stride, 0, slice_cols); break;
                case 3: projectRange<3>(slice_layout, slice_matrix, local_records, x, coefficients, phase, out, output_stride, 0, slice_cols); break;
                case 4: projectRange<4>(slice_layout, slice_matrix, local_records, x, coefficients, phase, out, output_stride, 0, slice_cols); break;
            }
            ++projection_groups;
            if (count > 1) grouped_rows += count;
            if (phase + count == CPUGDNStateLayout::kPeriod)
            {
                // slice_matrix is already contiguous 16 KiB in L1d — flush in place with zero copy.
#if defined(__AVX512F__)
                if (activeISALevel() == ISALevel::AVX512 && slice_cols == 16)
                    flushTile<SIMD512, 1>(slice_layout, slice_matrix, local_records, 0, slice_matrix);
                else if (activeISALevel() == ISALevel::AVX512 && slice_cols == 32)
                    flushTile<SIMD512, 2>(slice_layout, slice_matrix, local_records, 0, slice_matrix);
                else
#endif
#if defined(__AVX2__)
                if (activeISALevel() >= ISALevel::AVX2 && slice_cols == 32)
                    flushTile<SIMD256, 4>(slice_layout, slice_matrix, local_records, 0, slice_matrix);
                else
#endif
                    flushCheckpointRange(slice_layout, slice_matrix, local_records, slice_matrix, 0, slice_cols);
                phase = 0;
                ++checkpoint_flushes;
            }
            else
                phase += count;
            first += count;
        }

        // Publish final checkpoint slice once back to shared state.
        float *dst_mat = working + 1;
        for (int j = 0; j < kw; ++j)
            std::memcpy(dst_mat + static_cast<size_t>(j) * vw + v_begin,
                slice_matrix + static_cast<size_t>(j) * slice_cols,
                static_cast<size_t>(slice_cols) * sizeof(float));

        return {.heads = 1u,
            .projection_groups = static_cast<std::uint64_t>(projection_groups),
            .grouped_rows = static_cast<std::uint64_t>(grouped_rows),
            .checkpoint_flushes = static_cast<std::uint64_t>(checkpoint_flushes)};
    }

    /**
     * @brief Publish a head's terminal epoch phase and pending raw history after all value slices join.
     */
    inline void finalizeValueSliceState(const CPUGDNStateLayout &layout, float *working,
        const float *k, const float *v, const float *decay, const float *beta,
        int rows, int qk_stride, int v_stride, int gate_stride)
    {
        const int initial_phase = static_cast<int>(working[0]);
        const int final_phase = (initial_phase + rows) % CPUGDNStateLayout::kPeriod;
        const int kw = layout.keyWidth();
        const int vw = layout.valueWidth();
        if (final_phase == 0)
        {
            std::fill(layout.record(working, 0), working + layout.headFloats(), 0.0f);
        }
        else if (rows < final_phase)
        {
            // No epoch boundary was crossed; existing [0..initial_phase) records remain valid.
            for (int r = 0; r < rows; ++r)
            {
                float *raw = layout.record(working, initial_phase + r);
                std::memcpy(raw, k + static_cast<std::size_t>(r) * qk_stride, kw * sizeof(float));
                std::memcpy(raw + kw, v + static_cast<std::size_t>(r) * v_stride, vw * sizeof(float));
                raw[kw + vw] = decay[r * gate_stride];
                raw[kw + vw + 1] = beta[r * gate_stride];
            }
            std::fill(layout.record(working, final_phase), working + layout.headFloats(), 0.0f);
        }
        else
        {
            // At least one epoch flushed; retain exactly the terminal `final_phase` rows.
            const int start_row = rows - final_phase;
            for (int r = 0; r < final_phase; ++r)
            {
                const int row = start_row + r;
                float *raw = layout.record(working, r);
                std::memcpy(raw, k + static_cast<std::size_t>(row) * qk_stride, kw * sizeof(float));
                std::memcpy(raw + kw, v + static_cast<std::size_t>(row) * v_stride, vw * sizeof(float));
                raw[kw + vw] = decay[row * gate_stride];
                raw[kw + vw + 1] = beta[row * gate_stride];
            }
            std::fill(layout.record(working, final_phase), working + layout.headFloats(), 0.0f);
        }
        working[0] = static_cast<float>(final_phase);
    }
    /**
     * @brief Execute compact capture directly in retained checkpoint/log slots.
     * @param layout Validated per-head physical and arithmetic geometry.
     * @param initial Immutable canonical input head; never modified or cloned by a separate pass.
     * @param q Prepared query rows, separated by qk_stride floats.
     * @param k Prepared key rows, separated by qk_stride floats.
     * @param v Raw value rows, separated by v_stride floats.
     * @param decay Rounded decay factors separated by gate_stride floats.
     * @param beta Rounded write strengths separated by gate_stride floats.
     * @param rows Positive live candidate count admitted by shared storage.
     * @param qk_stride Prepared query/key physical row stride in floats.
     * @param v_stride Raw value physical row stride in floats.
     * @param gate_stride Rounded gate physical row stride in floats.
     * @param output First live output row, overwritten completely.
     * @param output_stride Output row stride in floats.
     * @param shared Exclusive unpublished retained transaction; begin retains the
     *        initial history once; the synchronous first readout retains cp0
     *        before complete can publish any candidate.
     * @return Actual completed retained work; no observation escapes on failure.
     *
     * Current checkpoints are immutable. A fixed epoch boundary derives its
     * next retained slot directly from the predecessor using exactly eight raw
     * updates, without a separate matrix clone. Queries and projections borrow
     * the same numeric helpers as ordinary encoded-state execution. No mutable canonical bank,
     * row serialization, inactive-history clearing, or partial flush is needed.
     */
    inline CPUFixedEpochObservations runShared(const CPUGDNStateLayout &layout, const float *initial,
        const float *q, const float *k, const float *v, const float *decay, const float *beta,
        int rows, int qk_stride, int v_stride, int gate_stride, float *output, int output_stride,
        CPUSharedGDNSnapshots &shared)
    {
        if (rows <= 0)
            throw std::invalid_argument("CPU GDN retained readout requires live rows; empty participants retire metadata");
        alignas(64) float x[4 * 512], coefficients[4 * CPUGDNStateLayout::kPeriod];
        int initial_phase = 0, first = 0;
        int projection_groups = 0, grouped_rows = 0, checkpoint_flushes = 0;
        // Both first-retaining and later readouts execute this one FP32 program.
        // Retain is compile-time so ordinary readouts carry no conditional store
        // inside the key loop. Scratch remains bounded and thread-private.
        auto readout_group = [&]<bool Retain>(const float *matrix, float *retained)
        {
            const int prefix = initial_phase + first;
            const int epoch = prefix / CPUGDNStateLayout::kPeriod;
            const int phase = prefix % CPUGDNStateLayout::kPeriod;
            const int count = std::min({4, rows - first, CPUGDNStateLayout::kPeriod - phase});
            const float *const history = shared.record(epoch * CPUGDNStateLayout::kPeriod);
            for (int r = 0; r < count; ++r)
            {
                const int row = first + r;
                float *const raw = shared.record(initial_phase + row);
                std::memcpy(raw, k + static_cast<size_t>(row) * qk_stride, layout.keyWidth() * sizeof(float));
                std::memcpy(raw + layout.keyWidth(), v + static_cast<size_t>(row) * v_stride, layout.valueWidth() * sizeof(float));
                raw[layout.keyWidth() + layout.valueWidth()] = decay[row * gate_stride];
                raw[layout.keyWidth() + layout.valueWidth() + 1] = beta[row * gate_stride];
            }
            const float *const queries = q + static_cast<size_t>(first) * qk_stride;
            switch (count)
            {
                case 1: contractQueries<1>(layout, history, queries, qk_stride, phase, x, coefficients); break;
                case 2: contractQueries<2>(layout, history, queries, qk_stride, phase, x, coefficients); break;
                case 3: contractQueries<3>(layout, history, queries, qk_stride, phase, x, coefficients); break;
                case 4: contractQueries<4>(layout, history, queries, qk_stride, phase, x, coefficients); break;
            }
            float *const out = output + static_cast<size_t>(first) * output_stride;
            switch (count)
            {
                case 1: project<1, Retain>(layout, matrix, history, x, coefficients, phase, out, output_stride, retained); break;
                case 2: project<2, Retain>(layout, matrix, history, x, coefficients, phase, out, output_stride, retained); break;
                case 3: project<3, Retain>(layout, matrix, history, x, coefficients, phase, out, output_stride, retained); break;
                case 4: project<4, Retain>(layout, matrix, history, x, coefficients, phase, out, output_stride, retained); break;
            }
            ++projection_groups;
            if (count > 1) grouped_rows += count;
            first += count;
        };
        // The callback runs after phase/span validation. Its successful return
        // proves every initial matrix value was retained through the first full
        // projection, including scalar tails, before publication is permitted.
        shared.beginWithInitialReadout(initial, rows,
            [&](const float *source, float *retained)
            {
                initial_phase = static_cast<int>(initial[0]);
                readout_group.template operator()<true>(source, retained);
            });
        auto advance_completed_epoch = [&]()
        {
            const int prefix = initial_phase + first;
            if (prefix % CPUGDNStateLayout::kPeriod != 0) return;
            const int epoch = prefix / CPUGDNStateLayout::kPeriod;
            // Update zero reads the immutable predecessor and writes the next
            // checkpoint directly. Updates one through seven are in place on
            // that next slot, with the same rounded products and FMA order.
            flushCheckpoint(layout, shared.checkpoint(epoch),
                shared.record((epoch - 1) * CPUGDNStateLayout::kPeriod), shared.checkpoint(epoch - 1));
            ++checkpoint_flushes;
        };
        advance_completed_epoch();
        while (first < rows)
        {
            const int epoch = (initial_phase + first) / CPUGDNStateLayout::kPeriod;
            readout_group.template operator()<false>(shared.checkpoint(epoch), nullptr);
            advance_completed_epoch();
        }
        shared.complete();
        return {.heads=1u, .shared_heads=1u,
            .projection_groups=static_cast<std::uint64_t>(projection_groups),
            .grouped_rows=static_cast<std::uint64_t>(grouped_rows),
            .checkpoint_flushes=static_cast<std::uint64_t>(checkpoint_flushes),
            .shared_flushes=static_cast<std::uint64_t>(checkpoint_flushes),
            .raw_records=static_cast<std::uint64_t>(initial_phase + rows),
            .candidate_rows=static_cast<std::uint64_t>(rows)};
    }
}
