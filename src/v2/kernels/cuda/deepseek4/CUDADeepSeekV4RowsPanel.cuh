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
    /**
     * @brief Multiply the held panel of a matrix with K = 4096 with all rows.
     * @param limbs limbs(row, offset) is byte @p offset of the operand of storeWide(). @param scale scale(row) is the power of two of its products.
     * @param publish publish(row, column, y) runs in the thread that owns the result: sixteen columns of up to four rows.
     */
    template <class Limbs, class Scale, class Publish>
    __device__ __forceinline__ void projectWide(unsigned rows, const Limbs &limbs, const Scale &scale, const Publish &publish, Panel &s)
    {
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
}
#endif
