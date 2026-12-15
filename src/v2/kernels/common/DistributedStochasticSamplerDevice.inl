/**
 * @file DistributedStochasticSamplerDevice.inl
 * @brief Shared CUDA/ROCm device math for Zero-AllGather distributed stochastic sampling (Wave-3 H-5).
 *
 * Provides identical IEEE-754 ordered key mapping, exact commutative `2^-44` fixed-point
 * exponential lattice quantization, 128-bit overflow-safe arithmetic (without `__udivti3`
 * or register spills), 256-thread block bitonic sorting for `<= 1024` candidates, and
 * exact shifted-log `min_p` filtering across both CUDA (`sm_86`) and ROCm (`gfx906`/`gfx1100`).
 */
#pragma once

#include "SamplingMath.h"
#include "SamplingPenaltyRead.h"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::dist_sampling_dev
{
    inline constexpr unsigned kLatticeShift = 44u;
    inline constexpr std::uint64_t kLatticeUnit = 1ULL << kLatticeShift;

#if defined(__CUDACC__) || defined(__HIPCC__)
    struct UInt128
    {
        std::uint64_t lo;
        std::uint64_t hi;
    };

    __device__ __forceinline__ UInt128 u128From64(std::uint64_t v) noexcept
    {
        return UInt128{v, 0ULL};
    }

    __device__ __forceinline__ UInt128 u128Add64(UInt128 a, std::uint64_t b) noexcept
    {
        const std::uint64_t lo = a.lo + b;
        const std::uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
        return UInt128{lo, a.hi + carry};
    }

    __device__ __forceinline__ UInt128 u128Add(UInt128 a, UInt128 b) noexcept
    {
        const std::uint64_t lo = a.lo + b.lo;
        const std::uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
        return UInt128{lo, a.hi + b.hi + carry};
    }

    __device__ __forceinline__ UInt128 u128Sub(UInt128 a, UInt128 b) noexcept
    {
        const std::uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
        return UInt128{a.lo - b.lo, a.hi - b.hi - borrow};
    }

    __device__ __forceinline__ bool u128Ge(UInt128 a, UInt128 b) noexcept
    {
        return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
    }

    __device__ __forceinline__ bool u128Gt(UInt128 a, UInt128 b) noexcept
    {
        return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
    }

    __device__ __forceinline__ bool u128IsZero(UInt128 a) noexcept
    {
        return (a.hi | a.lo) == 0ULL;
    }

    __device__ __forceinline__ UInt128 u128Mul64x64(std::uint64_t a, std::uint64_t b) noexcept
    {
        return UInt128{a * b, __umul64hi(a, b)};
    }

    __device__ __forceinline__ UInt128 u128MulBy32(UInt128 a, std::uint32_t m) noexcept
    {
        const UInt128 p_lo = u128Mul64x64(a.lo, static_cast<std::uint64_t>(m));
        const std::uint64_t p_hi = a.hi * static_cast<std::uint64_t>(m);
        return UInt128{p_lo.lo, p_lo.hi + p_hi};
    }

    __device__ __forceinline__ UInt128 u128Shr(UInt128 a, unsigned shift) noexcept
    {
        if (shift == 0u)
            return a;
        if (shift >= 128u)
            return UInt128{0ULL, 0ULL};
        if (shift >= 64u)
            return UInt128{a.hi >> (shift - 64u), 0ULL};
        return UInt128{(a.lo >> shift) | (a.hi << (64u - shift)), a.hi >> shift};
    }

    __device__ __forceinline__ UInt128 u128Shl1(unsigned shift) noexcept
    {
        if (shift >= 128u)
            return UInt128{0ULL, 0ULL};
        if (shift >= 64u)
            return UInt128{0ULL, 1ULL << (shift - 64u)};
        return UInt128{1ULL << shift, 0ULL};
    }

    /** @brief Exact binary-rational `ceil(total * f)` for finite FP32 `f in (0, 1)`. */
    __device__ __forceinline__ UInt128 computeNucleusTarget(UInt128 total, float top_p) noexcept
    {
        if (u128IsZero(total))
            return UInt128{0ULL, 0ULL};
        if (top_p >= 1.0f)
            return total;
        if (top_p <= 0.0f)
            return UInt128{1ULL, 0ULL};
        const std::uint32_t bits = __float_as_uint(top_p);
        const int exp_bits = static_cast<int>((bits >> 23) & 0xFFu);
        std::uint32_t mant = bits & 0x7FFFFFu;
        int rshift = 0;
        if (exp_bits == 0)
        {
            // Subnormal FP32: value = mant * 2^-149
            if (mant == 0u)
                return UInt128{1ULL, 0ULL};
            rshift = 149;
        }
        else
        {
            mant |= 0x800000u;
            rshift = 150 - exp_bits; // mant * 2^(-rshift) == top_p
        }
        if (rshift <= 0)
            return total;
        if (rshift >= 127)
            return UInt128{1ULL, 0ULL};
        const UInt128 numer = u128MulBy32(total, mant);
        const UInt128 denom_m1 = u128Sub(u128Shl1(static_cast<unsigned>(rshift)), UInt128{1ULL, 0ULL});
        UInt128 res = u128Shr(u128Add(numer, denom_m1), static_cast<unsigned>(rshift));
        if (u128IsZero(res))
            res = UInt128{1ULL, 0ULL};
        if (u128Gt(res, total))
            res = total;
        return res;
    }

    /** @brief Exact binary-rational `floor(total * clamp(u))` clamped to `[0, total - 1]`. */
    __device__ __forceinline__ UInt128 computeCdfTarget(UInt128 total, float threshold) noexcept
    {
        if (u128IsZero(total))
            return UInt128{0ULL, 0ULL};
        const float u = sampling_math::clamp_unit_threshold(threshold);
        if (!(u > 0.0f))
            return UInt128{0ULL, 0ULL};
        const std::uint32_t bits = __float_as_uint(u);
        const int exp_bits = static_cast<int>((bits >> 23) & 0xFFu);
        std::uint32_t mant = bits & 0x7FFFFFu;
        int rshift = 0;
        if (exp_bits == 0)
        {
            if (mant == 0u)
                return UInt128{0ULL, 0ULL};
            rshift = 149;
        }
        else
        {
            mant |= 0x800000u;
            rshift = 150 - exp_bits;
        }
        if (rshift <= 0)
            return u128Sub(total, UInt128{1ULL, 0ULL});
        if (rshift >= 127)
            return UInt128{0ULL, 0ULL};
        const UInt128 numer = u128MulBy32(total, mant);
        UInt128 res = u128Shr(numer, static_cast<unsigned>(rshift));
        const UInt128 max_idx = u128Sub(total, UInt128{1ULL, 0ULL});
        if (u128Gt(res, max_idx))
            res = max_idx;
        return res;
    }

    /** @brief Exact least `q in [0, max_count]` such that `q * unit_weight >= deficit` (zero 128-bit division). */
    __device__ __forceinline__ std::uint64_t computeTieQuota(
        UInt128 deficit, std::uint64_t unit_weight, std::uint64_t max_count) noexcept
    {
        if (u128IsZero(deficit) || max_count == 0ULL)
            return 0ULL;
        if (unit_weight == 0ULL)
            return max_count;
        std::uint64_t lo = 0ULL;
        std::uint64_t hi = max_count;
        while (lo < hi)
        {
            const std::uint64_t mid = lo + ((hi - lo) >> 1);
            if (u128Ge(u128Mul64x64(mid, unit_weight), deficit))
                hi = mid;
            else
                lo = mid + 1ULL;
        }
        return lo;
    }

    __device__ __forceinline__ std::uint32_t fp32ToOrderedKey(float value) noexcept
    {
        if (value == 0.0f)
            value = 0.0f;
        const std::uint32_t bits = __float_as_uint(value);
        return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    }

    __device__ __forceinline__ float orderedKeyToFp32(std::uint32_t key) noexcept
    {
        const std::uint32_t bits = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
        return __uint_as_float(bits);
    }

    __device__ __forceinline__ std::uint64_t quantizeNormalizedExpWeight(double w) noexcept
    {
        if (!(w > 0.0) || !isfinite(w))
            return 0ULL;
        if (w >= 1.0)
            return kLatticeUnit;
        const double scaled = w * static_cast<double>(kLatticeUnit);
        const auto rounded = static_cast<std::uint64_t>(rint(scaled));
        return (rounded > kLatticeUnit) ? kLatticeUnit : rounded;
    }

    __device__ __forceinline__ bool passesMinP(double x, double m, float min_p) noexcept
    {
        if (min_p <= 0.0f)
            return true;
        if (min_p >= 1.0f)
            return x >= m;
        return (x - m) >= log(static_cast<double>(min_p));
    }

    /** @brief Exact total order for candidates: finite score desc, global_id asc; negative id is bottom. */
    __device__ __forceinline__ bool isBetterCand(float v1, int id1, float v2, int id2) noexcept
    {
        if (id1 < 0)
            return false;
        if (id2 < 0)
            return true;
        if (v1 != v2)
            return v1 > v2;
        return id1 < id2;
    }

    /**
     * @brief 256-thread block bitonic sort in descending `(value desc, id asc)` order for `N in {512, 1024}`.
     *
     * Operates entirely in shared memory with zero thread-private arrays (`0B` spills).
     */
    __device__ __forceinline__ void blockBitonicSortDesc(
        float *vals, int *ids, int n_pow2) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int half_n = n_pow2 >> 1;
        for (int size = 2; size <= n_pow2; size <<= 1)
        {
            for (int stride = size >> 1; stride > 0; stride >>= 1)
            {
                __syncthreads();
                for (int pair = tid; pair < half_n; pair += static_cast<int>(blockDim.x))
                {
                    const int block_offset = (pair / stride) * (stride << 1);
                    const int i = block_offset + (pair % stride);
                    const int j = i + stride;
                    const bool want_desc = ((i & size) == 0);
                    const float vi = vals[i];
                    const int idi = ids[i];
                    const float vj = vals[j];
                    const int idj = ids[j];
                    const bool i_better = isBetterCand(vi, idi, vj, idj);
                    const bool j_better = isBetterCand(vj, idj, vi, idi);
                    const bool do_swap = want_desc ? j_better : i_better;
                    if (do_swap)
                    {
                        vals[i] = vj;
                        ids[i] = idj;
                        vals[j] = vi;
                        ids[j] = idi;
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
} // namespace llaminar2::dist_sampling_dev
