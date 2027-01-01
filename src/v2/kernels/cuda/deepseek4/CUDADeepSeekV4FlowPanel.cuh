/** @file CUDADeepSeekV4FlowPanel.cuh
 * @brief Exact FP8 matrices times one row on tensor cores, by blocks that hold their weights before the row exists.
 *
 * The checkpoint stores these matrices as E4M3 codes with one power of two per block of 128 x 128. A block takes one panel: 64 KB of codes that lie next
 * to each other. These are 64 columns of a matrix with K = 1024 or sixteen columns with K = 4096, and all of them share one row of weight factors.
 *
 * The row is multiplied with the factors of its weight blocks and becomes a sum of two E4M3 values per input with one power of two S for the whole row:
 * v = S (a + b), where b rounds what a leaves over. Both limbs together round more finely than BF16. Weights are never rounded. Tensor cores sum the products
 * of the codes in FP32. No factor stands inside a sum, so it runs over all inputs of a column, or over a quarter of them, without a break.
 *
 * Shape of the products: 64 rows of 1024 codes times eight rows of 1024 input codes. With K = 1024 every code row is a column, and two input rows hold
 * a and b. With K = 4096 four code rows form a column, and the eight input rows hold a and b of every quarter.
 *
 * All folds have a fixed order. The result depends on the row and the weights only, never on the grid.
 */
#pragma once
#include "CUDADeepSeekV4FlowColumns.cuh"

namespace llaminar2::deepseek4::cuda::held_panel
{
    using held_columns::awaitAllBut;
    using held_columns::closeGroup;
    using held_columns::copy16;
    using held_columns::decodeCodes;
    using held_columns::thread;
    using decode_flow::ExactMatrix;

    constexpr unsigned kRows = 64, kRowBytes = 1024, kBytes = kRows * kRowBytes;
    static_assert(kBytes == decode_flow::kPanelBytes);

    struct Panel
    {
        alignas(16) unsigned char code[kRows][kRowBytes];
        unsigned char input[8][kRowBytes];
        union {
            float sum[256];       ///< Reduction of a norm, before the products.
            float part[2][kRows]; ///< Sums over both halves of the inputs.
        };
        unsigned peak[41];

        /** @return Place for a row of 1024 FP32 values. Panels with K = 1024 use only the first two input rows. */
        __device__ __forceinline__ float (&row())[1024] { return *reinterpret_cast<float (*)[1024]>(input[4]); }
    };

    /** @return Offset of 16-byte piece @p piece of row @p row. Tensor operands read eight neighbouring rows at once, so these lie in different banks. */
    __device__ __forceinline__ unsigned place(unsigned row, unsigned piece) { return row * kRowBytes + ((piece & ~7u) | ((piece ^ row) & 7u)) * 16u; }

    /** @brief Load @p rows code rows (a multiple of four). @tparam InFlight Pieces of 4 KB that may travel at the same time. */
    template <unsigned InFlight>
    __device__ __forceinline__ void hold(const std::uint8_t *codes, unsigned rows, Panel &s)
    {
        const unsigned piece = thread() & 63u;
#pragma unroll 1
        for (unsigned row = thread() >> 6; row < rows; row += 4u)
        {
            copy16(s.code[0] + place(row, piece), codes + std::size_t(row) * kRowBytes + piece * 16u);
            closeGroup();
            awaitAllBut<InFlight - 1u>();
        }
    }
    /** @brief Non-blocking panel preload for K=1024: issues all cp.async rows in 1 group with zero in-loop stalls. */
    __device__ __forceinline__ void holdAsync(const std::uint8_t *codes, unsigned rows, Panel &s)
    {
        const unsigned piece = thread() & 63u;
#pragma unroll 1
        for (unsigned row = thread() >> 6; row < rows; row += 4u)
            copy16(s.code[0] + place(row, piece), codes + std::size_t(row) * kRowBytes + piece * 16u);
        closeGroup();
    }
    /**
     * @return Biased exponent of the weight block that multiplies inputs 16t .. 16t + 15 of this thread. Request it before the row exists.
     * @param column First column of the panel. @tparam Width Inputs of a column.
     */
    template <unsigned Width>
    __device__ __forceinline__ unsigned factor(const ExactMatrix &m, unsigned column)
    {
        const unsigned t = thread();
        return m.exponents[(column >> 7) * (Width / 128u) + (t < Width / 16u ? t >> 3 : 0u)];
    }

    /**
     * @brief Load inputs 16t .. 16t + 15 of thread t from global memory, 16 bytes at a time.
     * Hundreds of blocks read the same 16 KB row as soon as it exists. With one load per value, as the compiler emits them for a float pointer, that took
     * 3.3 us of the 5.7 us of a product with K = 4096 (two H100s, isolated). A row without the alignment of its vectors keeps the single loads.
     */
    __device__ __forceinline__ void loadInputs(const float *row, float (&v)[16])
    {
        const float *const from = row + 16u * thread();
        if (!(reinterpret_cast<std::uintptr_t>(row) & 15u))
        {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
            {
                const float4 x = reinterpret_cast<const float4 *>(from)[i];
                v[4u * i] = x.x;
                v[4u * i + 1u] = x.y;
                v[4u * i + 2u] = x.z;
                v[4u * i + 3u] = x.w;
            }
            return;
        }
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) v[i] = from[i];
    }

    /** @brief Round two FP32 values inside +-448 to E4M3. The first one goes to the lower byte. */
    __device__ __forceinline__ unsigned encodePair(float low, float high)
    {
        unsigned short codes;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(codes) : "f"(low), "f"(high));
        return codes;
    }
    /** @return Exponent of a row whose largest magnitude has these bits. Its power of two is S = 2^(e - 134) for a peak in [2^(e - 127), 2^(e - 126)): quotients
     *  stay below 256. Rows of tiny values keep a finite reciprocal. */
    __device__ __forceinline__ unsigned exponentOf(unsigned peak)
    {
        if (peak >= 0x7f800000u) __trap();
        return max(peak >> 23, 8u);
    }
    /** @return S. */
    __device__ __forceinline__ float powerOf(unsigned e) { return __uint_as_float((e - 7u) << 23); }
    /** @brief The two limbs of sixteen values. @param e exponentOf() their row. */
    __device__ __forceinline__ void encode(const float (&v)[16], unsigned e, uint4 &first, uint4 &second)
    {
        const float down = __uint_as_float((261u - e) << 23);
        unsigned a[4], b[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
        {
            a[i] = b[i] = 0u;
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
            {
                const float x = v[4u * i + 2u * j] * down, y = v[4u * i + 2u * j + 1u] * down;
                const unsigned codes = encodePair(x, y);
                const float2 back = decodeCodes(codes);
                a[i] |= codes << 16u * j;
                b[i] |= encodePair(x - back.x, y - back.y) << 16u * j; // The differences are exact.
            }
        }
        first = make_uint4(a[0], a[1], a[2], a[3]);
        second = make_uint4(b[0], b[1], b[2], b[3]);
    }
    /**
     * @brief Round the row to two limbs.
     * @param v Inputs 16t .. 16t + 15 of thread t. Only the first Width / 16 threads have any.
     * @param exponent factor() of these inputs.
     * @param store store(first, second) takes the codes of both limbs of this thread.
     * @return S, the power of two that multiplies the products.
     */
    template <unsigned Width, class Store>
    __device__ __forceinline__ float round(float (&v)[16], unsigned exponent, Panel &s, const Store &store)
    {
        const unsigned t = thread(), warp = t >> 5;
        const bool live = t < Width / 16u;
        unsigned peak = 0u;
        if (live)
        {
            const float f = __uint_as_float(exponent << 23);
#pragma unroll
            for (unsigned i = 0; i < 16; ++i)
            {
                v[i] *= f;
                peak = max(peak, __float_as_uint(fabsf(v[i]))); // The integers have the order of the values, and NaN is the largest.
            }
        }
        peak = __reduce_max_sync(0xffffffffu, peak);
        if (!(t & 31u)) s.peak[warp] = peak;
        __syncthreads();
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) peak = max(peak, s.peak[w]);
        const unsigned e = exponentOf(peak);
        if (live)
        {
            uint4 a, b;
            encode(v, e, a, b);
            store(a, b);
        }
        return powerOf(e);
    }
    /** @brief Write the limbs of this thread for the product. @param pair Input rows 2 pair and 2 pair + 1 get the first quarter. */
    __device__ __forceinline__ void placeLimbs(uint4 first, uint4 second, Panel &s, unsigned pair = 0u)
    {
        const unsigned t = thread(), quarter = (t >> 6) + pair, piece = t & 63u;
        *reinterpret_cast<uint4 *>(s.input[0] + place(2u * quarter, piece)) = first;
        *reinterpret_cast<uint4 *>(s.input[0] + place(2u * quarter + 1u, piece)) = second;
    }
    /** @brief round() into the operands of the product. @param pair Rows with Width 1024 can share a product this way, see placeLimbs(). */
    template <unsigned Width>
    __device__ __forceinline__ float stage(float (&v)[16], unsigned exponent, Panel &s, unsigned pair = 0u)
    {
        return round<Width>(v, exponent, s, [&](uint4 first, uint4 second) { placeLimbs(first, second, s, pair); });
    }

    /**
     * @brief Products of this warp: sixteen code rows from 16 (warp mod 4) on, the first or the second half of the inputs.
     * @param c Lane l has the results of rows l / 4 and l / 4 + 8 with input rows 2 (l mod 4) and 2 (l mod 4) + 1.
     */
    __device__ __forceinline__ void multiply(const Panel &s, unsigned rows, float (&c)[4])
    {
        const unsigned lane = thread() & 31u, warp = thread() >> 5, first = (warp & 3u) * 16u;
        const unsigned codes = static_cast<unsigned>(__cvta_generic_to_shared(s.code)), inputs = static_cast<unsigned>(__cvta_generic_to_shared(s.input));
        c[0] = c[1] = c[2] = c[3] = 0.f;
        if (first >= rows) return;
#pragma unroll 4
        for (unsigned step = 0; step < 16; ++step)
        {
            const unsigned piece = (warp >> 2) * 32u + 2u * step;
            unsigned a[4], b[2];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(codes + place(first + (lane & 15u), piece + (lane >> 4))));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[0]), "=r"(b[1]) : "r"(inputs + place(lane & 7u, piece + (lane >> 3 & 1u))));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
    /** @return Thread n: column n of the panel. There are 64 with Width 1024 and sixteen with Width 4096. */
    template <unsigned Width>
    __device__ __forceinline__ float fold(const float (&c)[4], float scale, Panel &s)
    {
        const unsigned t = thread(), warp = t >> 5, row = t >> 2 & 7u, pair = t & 3u;
        // A code row meets the input rows of its own quarter: with K = 4096 the last two bits of its number, with K = 1024 always the first pair.
        if (pair == (Width == 1024u ? 0u : row & 3u))
        {
            float *const to = s.part[warp >> 2] + (warp & 3u) * 16u + row;
            to[0] = c[0] + c[1];
            to[8] = c[2] + c[3];
        }
        __syncthreads();
        if constexpr (Width == 1024u) return t < 64u ? (s.part[0][t] + s.part[1][t]) * scale : 0.f;
        if (t >= 16u) return 0.f;
        float q[4];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) q[j] = s.part[0][4u * t + j] + s.part[1][4u * t + j];
        return ((q[0] + q[1]) + (q[2] + q[3])) * scale;
    }
    /** @brief fold<1024>() for two rows that share a product. @return Thread n < 128: column n % 64 of row n / 64. */
    __device__ __forceinline__ float foldRows(const float (&c)[4], const float (&scale)[2], Panel &s)
    {
        const unsigned t = thread(), warp = t >> 5, pair = t & 3u;
        float (&part)[2][2][kRows] = *reinterpret_cast<float (*)[2][2][kRows]>(s.sum);
        if (pair < 2u)
        {
            float *const to = part[pair][warp >> 2] + (warp & 3u) * 16u + (t >> 2 & 7u);
            to[0] = c[0] + c[1];
            to[8] = c[2] + c[3];
        }
        __syncthreads();
        const float *const own = part[t >> 6 & 1u][0] + (t & 63u);
        return t < 128u ? (own[0] + own[kRows]) * (t < 64u ? scale[0] : scale[1]) : 0.f; // Indexed, the factors would go to the stack.
    }
    /** @brief The whole product. @param rows Code rows that hold() was asked for. @return See fold(). */
    template <unsigned Width>
    __device__ __forceinline__ float project(float (&v)[16], unsigned exponent, unsigned rows, Panel &s)
    {
        static_assert(Width == 1024u || Width == 4096u);
        const float scale = stage<Width>(v, exponent, s);
        awaitAllBut<0>();
        __syncthreads(); // Codes and limbs are complete.
        float c[4];
        multiply(s, rows, c);
        return fold<Width>(c, scale, s);
    }
}
