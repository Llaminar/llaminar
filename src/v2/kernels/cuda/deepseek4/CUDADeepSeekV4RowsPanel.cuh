/** @file CUDADeepSeekV4RowsPanel.cuh
 * @brief The products of CUDADeepSeekV4FlowPanel.cuh for up to four rows at once, on the panel that a block holds.
 *
 * A tensor instruction multiplies sixteen code rows with eight input rows. One row with K = 4096 fills all eight, but every code row belongs to one quarter
 * of the inputs, so only two of its eight results count and each row reads the whole panel from shared memory again. Three blocks per SM share that
 * bandwidth. Here a warp takes the code rows of one quarter and one half of the inputs, and the eight input rows are both limbs of four rows. A panel is
 * read once for four rows. Every result still is the same chain of the same products, so its bits are those of the one-row product.
 *
 * Six rows of a panel with K = 4096, three blocks on every SM of an H100 NVL, isolated: 17.9 us row after row, 5.2 us like this.
 */
#pragma once
#include "CUDADeepSeekV4FlowPanel.cuh"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
namespace llaminar2::deepseek4::cuda::rows_panel
{
    using held_panel::kRowBytes;
    using held_panel::Panel;
    using held_panel::thread;
    using RowInputs = decode_flow::PreAttentionRowInputs;
    constexpr unsigned kTogether = 4; ///< Rows of one product.

    /** @return Offset like held_panel::place(), for warps that read every fourth code row. */
    __device__ __forceinline__ unsigned placeWide(unsigned row, unsigned piece) { return row * kRowBytes + ((piece & ~7u) | ((piece ^ (row >> 2)) & 7u)) * 16u; }
    /** @brief held_panel::hold() for projectWide(). */
    template <unsigned InFlight>
    __device__ __forceinline__ void holdWide(const std::uint8_t *codes, unsigned rows, Panel &s)
    {
        const unsigned piece = thread() & 63u;
#pragma unroll 1
        for (unsigned row = thread() >> 6; row < rows; row += 4u)
        {
            held_panel::copy16(s.code[0] + placeWide(row, piece), codes + std::size_t(row) * kRowBytes + piece * 16u);
            held_panel::closeGroup();
            held_panel::awaitAllBut<InFlight - 1u>();
        }
    }
    /** @brief Non-blocking panel preload for projectWide(): issues all cp.async rows in 1 group with zero in-loop stalls. */
    __device__ __forceinline__ void holdWideAsync(const std::uint8_t *codes, unsigned rows, Panel &s)
    {
        const unsigned piece = thread() & 63u;
#pragma unroll 1
        for (unsigned row = thread() >> 6; row < rows; row += 4u)
            held_panel::copy16(s.code[0] + placeWide(row, piece), codes + std::size_t(row) * kRowBytes + piece * 16u);
        held_panel::closeGroup();
    }

    /**
     * @brief Store the limbs of inputs 16t .. 16t + 15 where the warps of projectWide() read them.
     * 1 KB per quarter and half of the inputs, in it 128 bytes per two steps of the product, in these four words for each of the four lanes and both limbs.
     * One load instruction of a warp covers whole lines. With the words of a lane side by side it touched 32 lines, and the loads took eight times as long.
     */
    __device__ __forceinline__ void storeWide(uint4 first, uint4 second, std::uint8_t *limbs)
    {
        const unsigned t = thread(), piece = t & 31u;
        unsigned *const to = reinterpret_cast<unsigned *>(limbs + (t >> 5) * 1024u + (piece >> 2) * 128u) + (piece & 3u);
        to[0] = first.x;
        to[4] = first.y;
        to[8] = first.z;
        to[12] = first.w;
        to[16] = second.x;
        to[20] = second.y;
        to[24] = second.z;
        to[28] = second.w;
    }
    /** @brief Request 16 bytes now. The compiler neither moves nor sinks it to its use. */
    __device__ __forceinline__ uint4 issue16(const std::uint8_t *from)
    {
        uint4 v;
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from));
        return v;
    }
    /** @return Chains of this lane: code rows l / 4 and l / 4 + 8 of its quarter with both limbs of row first + l mod 4. @param limbs limbs(row, offset) is byte @p offset of the operand of storeWide(). */
    template <class Limbs>
    __device__ __forceinline__ void multiplyWide(const Limbs &limbs, unsigned first, unsigned count, const Panel &s, float (&c)[4])
    {
        const unsigned lane = thread() & 31u, warp = thread() >> 5, own = lane >> 3;
        uint4 b[8];
        // Without a fourth row its columns repeat the first one, and nobody reads them.
        const auto from = [&](unsigned i) { return limbs(first + (own < count ? own : 0u), warp * 1024u + (lane & 7u) * 16u + 128u * i); };
        // The last operand follows when the first ones are used up. All eight at once leave no register for an address, and the compiler would spill it.
        constexpr unsigned kEarly = 7u, kLateStep = 4u;
        {
            const std::uint8_t *const rows = from(0u);
#pragma unroll
            for (unsigned i = 0; i < kEarly; ++i) b[i] = issue16(rows + 128u * i);
        }
        const unsigned codes = static_cast<unsigned>(__cvta_generic_to_shared(s.code));
        c[0] = c[1] = c[2] = c[3] = 0.f;
#pragma unroll
        for (unsigned step = 0; step < 16; ++step)
        {
            if (step == kLateStep) b[kEarly] = issue16(from(kEarly));
            unsigned a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(codes + placeWide(4u * (lane & 15u) + (warp >> 1), (warp & 1u) * 32u + 2u * step + (lane >> 4))));
            const unsigned low = step & 1u ? b[step >> 1].z : b[step >> 1].x, high = step & 1u ? b[step >> 1].w : b[step >> 1].y;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(low), "r"(high));
        }
    }
    /** @brief 8-row shared-ldmatrix multiplyWide with 2-pair-ahead scalar prefetch: halves ldmatrix/barriers, 0 local mem, 0 spills, 0-ULP. */
    template <class Limbs>
    __device__ __forceinline__ void multiplyWide8(const Limbs &limbs, unsigned first, unsigned count, const Panel &s, float (&c0)[4], float (&c1)[4])
    {
        const unsigned lane = thread() & 31u, warp = thread() >> 5, own = lane >> 3;
        const unsigned c1Count = count > 4u ? count - 4u : 0u;
        const std::uint8_t *const base0 = limbs(first + (own < count ? own : 0u), warp * 1024u + (lane & 7u) * 16u);
        const std::uint8_t *const base1 = c1Count ? limbs(first + 4u + (own < c1Count ? own : 0u), warp * 1024u + (lane & 7u) * 16u) : base0;
        uint4 b0 = issue16(base0), b1 = issue16(base1);
        uint4 m0 = issue16(base0 + 128u), m1 = issue16(base1 + 128u);
        const unsigned codes = static_cast<unsigned>(__cvta_generic_to_shared(s.code));
        c0[0] = c0[1] = c0[2] = c0[3] = 0.f;
        c1[0] = c1[1] = c1[2] = c1[3] = 0.f;
#pragma unroll 1
        for (unsigned pair = 0; pair < 8; ++pair)
        {
            uint4 n0{}, n1{};
            if (pair + 2u < 8u)
            {
                n0 = issue16(base0 + 128u * (pair + 2u));
                n1 = issue16(base1 + 128u * (pair + 2u));
            }
            const unsigned step0 = pair * 2u;
#pragma unroll
            for (unsigned sub = 0; sub < 2; ++sub)
            {
                const unsigned step = step0 + sub;
                unsigned a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"(codes + placeWide(4u * (lane & 15u) + (warp >> 1), (warp & 1u) * 32u + 2u * step + (lane >> 4))));
                const unsigned lo0 = sub ? b0.z : b0.x, hi0 = sub ? b0.w : b0.y;
                const unsigned lo1 = sub ? b1.z : b1.x, hi1 = sub ? b1.w : b1.y;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo0), "r"(hi0));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo1), "r"(hi1));
            }
            b0 = m0;
            b1 = m1;
            m0 = n0;
            m1 = n1;
        }
    }
    /**
     * @brief Multiply the held panel of a matrix with K = 4096 with all rows.
     * @param limbs limbs(row, offset) is byte @p offset of the operand of storeWide(). @param scale scale(row) is the power of two of its products.
     * @param publish publish(row, column, y) runs in the thread that owns the result: sixteen columns of up to four (or eight when Wide8) rows.
     */
    template <bool Wide8 = false, class Limbs, class Scale, class Publish>
    __device__ __forceinline__ void projectWide(unsigned rows, const Limbs &limbs, const Scale &scale, const Publish &publish, Panel &s)
    {
        if constexpr (Wide8)
        {
            float (&part)[2][8][8][16] = *reinterpret_cast<float (*)[2][8][8][16]>(s.input); // 8,192 B == sizeof(s.input): double-buffered -> 1 barrier per 8 rows!
            static_assert(sizeof(part) <= sizeof(s.input));
#pragma unroll 1
            for (unsigned first = 0; first < rows; first += 8u)
            {
                const unsigned buf = (first >> 3) & 1u;
                {
                    float c0[4], c1[4];
                    multiplyWide8(limbs, first, rows - first, s, c0, c1);
                    float *const to0 = part[buf][thread() >> 5][thread() & 3u] + (thread() >> 2 & 7u);
                    to0[0] = c0[0] + c0[1];
                    to0[8] = c0[2] + c0[3];
                    float *const to1 = part[buf][thread() >> 5][4u + (thread() & 3u)] + (thread() >> 2 & 7u);
                    to1[0] = c1[0] + c1[1];
                    to1[8] = c1[2] + c1[3];
                }
                __syncthreads();
                if (const unsigned row = thread() >> 4, column = thread() & 15u; row < 8u && first + row < rows)
                {
                    float q[4];
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j) q[j] = part[buf][2u * j][row][column] + part[buf][2u * j + 1u][row][column];
                    publish(first + row, column, ((q[0] + q[1]) + (q[2] + q[3])) * scale(first + row));
                }
            }
            return;
        }
        float (&part)[8][kTogether][16] = *reinterpret_cast<float (*)[8][kTogether][16]>(s.input); // The operands need no shared memory.
#pragma unroll 1
        for (unsigned first = 0; first < rows; first += kTogether)
        {
            {
                float c[4];
                multiplyWide(limbs, first, rows - first, s, c);
                float *const to = part[thread() >> 5][thread() & 3u] + (thread() >> 2 & 7u);
                to[0] = c[0] + c[1];
                to[8] = c[2] + c[3];
            }
            __syncthreads();
            if (const unsigned row = thread() >> 4, column = thread() & 15u; row < kTogether && first + row < rows)
            {
                float q[4];
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) q[j] = part[2u * j][row][column] + part[2u * j + 1u][row][column];
                publish(first + row, column, ((q[0] + q[1]) + (q[2] + q[3])) * scale(first + row));
            }
            __syncthreads(); // The next rows overwrite the partial sums.
        }
    }

    /**
     * @brief Multiply the held panel of a matrix with K = 1024 with all rows, four at a time. The panel lies like held_panel::hold() leaves it.
     * @param input input(row) is the normalized row in global memory. @param exponents Factors of the eight weight blocks of this panel.
     * @param publish publish(row, column, y) runs in the thread that owns the result: 64 columns of four rows.
     */
    template <class Input, class Publish>
    __device__ __forceinline__ void projectNarrow(unsigned rows, const Input &input, const std::uint8_t *exponents, const Publish &publish, Panel &s)
    {
        const unsigned exponent = exponents[thread() >> 3 & 7u];
#pragma unroll 1
        for (unsigned first = 0; first < rows; first += kTogether)
        {
            const auto live = [&] { return first + (thread() >> 6) < rows; };
            {
                // held_panel::round() for the row t / 64 of this thread. Every row has its own power of two.
                float v[16];
                unsigned peak = 0u;
                const float4 *const from = reinterpret_cast<const float4 *>(input(first + (live() ? thread() >> 6 : 0u))) + 4u * (thread() & 63u);
                const float f = __uint_as_float(exponent << 23);
#pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                {
                    const float4 x = from[i];
                    v[4u * i] = x.x;
                    v[4u * i + 1u] = x.y;
                    v[4u * i + 2u] = x.z;
                    v[4u * i + 3u] = x.w;
                }
#pragma unroll
                for (unsigned i = 0; i < 16; ++i)
                {
                    v[i] *= f;
                    peak = max(peak, __float_as_uint(fabsf(v[i])));
                }
                peak = __reduce_max_sync(0xffffffffu, peak);
                if (!(thread() & 31u)) s.peak[thread() >> 5] = peak;
                __syncthreads();
                uint4 a, b;
                held_panel::encode(v, held_panel::exponentOf(max(s.peak[thread() >> 6 << 1], s.peak[(thread() >> 6 << 1) + 1u])), a, b);
                held_panel::placeLimbs(a, b, s);
            }
            held_panel::awaitAllBut<0>();
            __syncthreads(); // Codes and limbs are complete.
            float c[4];
            held_panel::multiply(s, held_panel::kRows, c);
            __syncthreads(); // The limbs are used up. The partial sums take their place.
            float (&part)[kTogether][2][held_panel::kRows] = *reinterpret_cast<float (*)[kTogether][2][held_panel::kRows]>(s.input);
            {
                float *const to = part[thread() & 3u][thread() >> 7] + (thread() >> 5 & 3u) * 16u + (thread() >> 2 & 7u);
                to[0] = c[0] + c[1];
                to[8] = c[2] + c[3];
            }
            __syncthreads();
            if (live())
            {
                const float *const own = part[thread() >> 6][0] + (thread() & 63u);
                publish(first + (thread() >> 6), thread() & 63u, (own[0] + own[held_panel::kRows]) * held_panel::powerOf(held_panel::exponentOf(max(s.peak[thread() >> 6 << 1], s.peak[(thread() >> 6 << 1) + 1u]))));
            }
            __syncthreads();
        }
    }

    /** @return Offset of 16-byte piece @p piece (0..31) of 512-byte half-row @p row (0..15) inside 8 KB s.input (zero bank conflicts). */
    __device__ __forceinline__ unsigned placeHalf(unsigned row, unsigned piece)
    {
        return row * 512u + ((piece & ~7u) | ((piece ^ row) & 7u)) * 16u;
    }

    /**
     * @brief 8-row batched K=1024 panel multiply split across 2 K-halves (8 rows x 2 limbs x 512 B == 8 KB s.input).
     * Warp-local __reduce_max_sync peak (no s.peak barrier), pre-encoded Half-1 limbs in 8 regs, direct register publish
     * (zero part SMEM round-trip), 0-ULP bitwise identical to projectNarrow().
     */
    template <class Input, class Publish>
    __device__ __forceinline__ void projectNarrow8(unsigned rows, const Input &input, const std::uint8_t *exponents, const Publish &publish, Panel &s)
    {
        const unsigned warp = thread() >> 5, lane = thread() & 31u;
        const float f0 = __uint_as_float(unsigned(exponents[lane >> 3]) << 23);
        const float f1 = __uint_as_float(unsigned(exponents[4u + (lane >> 3)]) << 23);
        const unsigned codes = static_cast<unsigned>(__cvta_generic_to_shared(s.code));
        const unsigned inputs = static_cast<unsigned>(__cvta_generic_to_shared(s.input));
        const unsigned colGroup = (warp & 3u) * 16u, rowBase = (warp >> 2) * 8u;
#pragma unroll 1
        for (unsigned first = 0; first < rows; first += 8u)
        {
            const unsigned rLoad = first + (first + warp < rows ? warp : 0u);
            uint4 a0, b0, a1, b1;
            unsigned eRow;
            {
                const float4 *const base = reinterpret_cast<const float4 *>(input(rLoad));
                float v0[16], v1[16];
                unsigned peak = 0u;
#pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                {
                    const float4 x0 = base[4u * lane + i];
                    v0[4u * i] = x0.x * f0;
                    v0[4u * i + 1u] = x0.y * f0;
                    v0[4u * i + 2u] = x0.z * f0;
                    v0[4u * i + 3u] = x0.w * f0;
                    const float4 x1 = base[128u + 4u * lane + i];
                    v1[4u * i] = x1.x * f1;
                    v1[4u * i + 1u] = x1.y * f1;
                    v1[4u * i + 2u] = x1.z * f1;
                    v1[4u * i + 3u] = x1.w * f1;
                }
#pragma unroll
                for (unsigned i = 0; i < 16; ++i)
                {
                    peak = max(peak, __float_as_uint(fabsf(v0[i])));
                    peak = max(peak, __float_as_uint(fabsf(v1[i])));
                }
                peak = __reduce_max_sync(0xffffffffu, peak);
                eRow = held_panel::exponentOf(peak);
                held_panel::encode(v0, eRow, a0, b0);
                held_panel::encode(v1, eRow, a1, b1);
            }
            if (first) __syncthreads();
            if (!lane) s.peak[warp] = eRow;
            *reinterpret_cast<uint4 *>(s.input[0] + placeHalf(2u * warp, lane)) = a0;
            *reinterpret_cast<uint4 *>(s.input[0] + placeHalf(2u * warp + 1u, lane)) = b0;
            if (!first) held_panel::awaitAllBut<0>();
            __syncthreads();
            float lo0, lo1;
            {
                float c[4] = {};
#pragma unroll 4
                for (unsigned step = 0; step < 16; ++step)
                {
                    const unsigned piece = 2u * step;
                    unsigned a[4], b[2];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                                 : "r"(codes + held_panel::place(colGroup + (lane & 15u), piece + (lane >> 4))));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b[0]), "=r"(b[1])
                                 : "r"(inputs + placeHalf(rowBase + (lane & 7u), piece + ((lane >> 3) & 1u))));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
                }
                lo0 = c[0] + c[1];
                lo1 = c[2] + c[3];
            }
            __syncthreads();
            *reinterpret_cast<uint4 *>(s.input[0] + placeHalf(2u * warp, lane)) = a1;
            *reinterpret_cast<uint4 *>(s.input[0] + placeHalf(2u * warp + 1u, lane)) = b1;
            __syncthreads();
            float c[4] = {};
#pragma unroll 4
            for (unsigned step = 0; step < 16; ++step)
            {
                const unsigned piece = 2u * step;
                unsigned a[4], b[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"(codes + held_panel::place(colGroup + (lane & 15u), 32u + piece + (lane >> 4))));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1])
                             : "r"(inputs + placeHalf(rowBase + (lane & 7u), piece + ((lane >> 3) & 1u))));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            }
            const unsigned rowLocal = (warp >> 2) * 4u + (lane & 3u);
            if (first + rowLocal < rows)
            {
                const float scale = held_panel::powerOf(s.peak[rowLocal]);
                const unsigned col0 = colGroup + (lane >> 2);
                publish(first + rowLocal, col0, (lo0 + (c[0] + c[1])) * scale);
                publish(first + rowLocal, col0 + 8u, (lo1 + (c[2] + c[3])) * scale);
            }
        }
    }
}
#endif
