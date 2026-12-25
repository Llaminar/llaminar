/**
 * @file ROCmRetainedPrefillFastFloat.cuh
 * @brief Shared 3-CTA/CU (<= 17.5 KB LDS, 0B spills on gfx906 & gfx1100) double-buffered
 *        64x64 and 32x64 FP32-FMA BF16/FP16/FP32 prefill GEMM primitives for ROCm
 *        persistent megakernels (GDN, QSA Pre/Post, HCFFN, SP-HC).
 *
 * Uses pure FP32 FMA (`v_fma_f32`) with exact BF16/FP16-to-FP32 unpacking so BF16 dynamic
 * range (exponent up to 3.4e38) never overflows FP16 intermediates while sustaining 10+ TFLOP/s
 * on MI50 (`gfx906`) with 3 resident CTAs/CU (180 CTAs) and zero register spills.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace llaminar2::rocm::prefill_fast_float
{
#if defined(__HIPCC__)

    inline constexpr int kThreads = 256;

    /** @brief Exact 17,408 B double-buffered 64x64 FP32/BF16/FP16 GEMM LDS (fits 3 CTAs/CU on MI50). */
    struct alignas(16) FloatGemm64x64Shared
    {
        alignas(16) float4 sA[2][16][17]; // 8,704 B (64 rows x 16 K, bank-padded stride 68 floats)
        alignas(16) float4 sB[2][16][17]; // 8,704 B (64 cols x 16 K, bank-padded stride 68 floats)
    };
    static_assert(sizeof(FloatGemm64x64Shared) == 17408u,
                  "FloatGemm64x64Shared must be 17,408 B (<= 21,504 B for 3 CTAs/CU on gfx906)");

    /** @brief Compact 11,776 B double-buffered 16x32 fused Routed Gate+Up LDS (fits 3 CTAs/CU on MI50). */
    struct alignas(16) FloatRoutedGateUpShared
    {
        alignas(16) float sA[2][16][20];   // 2,560 B (16 tokens x 16 K, stride 20)
        alignas(16) float sBg[2][16][36];  // 4,608 B (32 gate cols x 16 K, stride 36)
        alignas(16) float sBu[2][16][36];  // 4,608 B (32 up cols x 16 K, stride 36)
        std::int32_t sRowIds[16];          //    64 B
        std::int32_t sSlotIds[16];         //    64 B
        std::uint32_t sTileIdx;            //     4 B
    };
    static_assert(sizeof(FloatRoutedGateUpShared) <= 13312u,
                  "FloatRoutedGateUpShared must fit easily inside 21,504 B LDS");

    /** @brief Compact 13,056 B double-buffered 24x64 Routed Down LDS (fits 3 CTAs/CU on MI50). */
    struct alignas(16) FloatRoutedDownShared
    {
        alignas(16) float sA[2][16][28];   // 3,584 B (24 tokens x 16 K, stride 28)
        alignas(16) float4 sB[2][16][17];  // 8,704 B (64 cols x 16 K, stride 68)
        std::int32_t sSlotIds[24];         //    96 B
        float sWeights[24];                //    96 B
        std::uint32_t sTileIdx;            //     4 B
    };
    static_assert(sizeof(FloatRoutedDownShared) <= 13312u,
                  "FloatRoutedDownShared must fit easily inside 21,504 B LDS");

    enum class FloatWeightDtype : std::uint8_t
    {
        FP16 = 0,
        BF16 = 1,
        FP32 = 2,
    };

    namespace detail
    {
        __device__ __forceinline__ int freshTid() noexcept
        {
            int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
            __asm__("" : "+v"(t));
#endif
            return t;
        }

        template <typename T>
        __device__ __forceinline__ const T *readfirstlanePtr(const T *p) noexcept
        {
            const std::uint64_t raw = reinterpret_cast<std::uintptr_t>(p);
            const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw)));
            const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw >> 32)));
            return reinterpret_cast<const T *>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
        }

        __device__ __forceinline__ uint4 loadSAddrU4(const void *base, std::uint32_t off) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__)
            using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
            const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(base));
            const u32x4 v = *reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off);
            return make_uint4(v[0], v[1], v[2], v[3]);
#else
            return *reinterpret_cast<const uint4 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
        }

        __device__ __forceinline__ uint2 loadSAddrU2(const void *base, std::uint32_t off) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__)
            using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
            const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(base));
            const u32x2 v = *reinterpret_cast<const u32x2 __attribute__((address_space(1))) *>(p + off);
            return make_uint2(v[0], v[1]);
#else
            return *reinterpret_cast<const uint2 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
        }

        __device__ __forceinline__ float4 unpackBF16x4(uint2 u) noexcept
        {
            return make_float4(
                __uint_as_float((u.x & 0xFFFFu) << 16u),
                __uint_as_float(u.x & 0xFFFF0000u),
                __uint_as_float((u.y & 0xFFFFu) << 16u),
                __uint_as_float(u.y & 0xFFFF0000u));
        }

        __device__ __forceinline__ float4 unpackFP16x4(uint2 u) noexcept
        {
            __half2 h0{}, h1{};
            std::memcpy(&h0, &u.x, sizeof(h0));
            std::memcpy(&h1, &u.y, sizeof(h1));
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        }

        __device__ __forceinline__ float4 loadWeight4(
            const std::uint8_t *b_s, std::uint32_t lin_vec4, std::uint32_t enc) noexcept
        {
            if (enc == static_cast<std::uint32_t>(FloatWeightDtype::FP32))
            {
                const uint4 u = loadSAddrU4(b_s, lin_vec4 * 16u);
                return make_float4(
                    __uint_as_float(u.x), __uint_as_float(u.y),
                    __uint_as_float(u.z), __uint_as_float(u.w));
            }
            const uint2 u2 = loadSAddrU2(b_s, lin_vec4 * 8u);
            return (enc == static_cast<std::uint32_t>(FloatWeightDtype::BF16))
                       ? unpackBF16x4(u2)
                       : unpackFP16x4(u2);
        }
    } // namespace detail

    /** @brief Total tiles for phasePrefillFloatGemm64x64 with optional Split-K. */
    __host__ __device__ __forceinline__ int floatGemm64x64TileCount(int M, int N, int SK = 1) noexcept
    {
        return ((M + 63) >> 6) * ((N + 63) >> 6) * (SK > 0 ? SK : 1);
    }

    /**
     * @brief Double-buffered 64x64 FP32-FMA floating prefill GEMM (`C = A @ B^T`).
     *
     * Supports `BF16`, `FP16`, `FP32` weights, optional Split-K (`SK >= 1`), and optional
     * `SplitQGate` epilogue (`C_q` + `C_gate` split per 512-element Q/Gate head pair).
     */
    template <bool SplitQGate, FloatWeightDtype Dtype>
    __device__ __forceinline__ void phasePrefillFloatGemm64x64Typed(
        FloatGemm64x64Shared &smem,
        const float *__restrict__ A,
        const void *__restrict__ B,
        float *__restrict__ C,
        float *__restrict__ C_gate,
        int M,
        int N,
        int K,
        int SK,
        int tile_begin,
        int tile_end,
        int plane_stride_rows) noexcept
    {
        using namespace detail;
        constexpr int BM = 64;
        constexpr int BN = 64;
        constexpr int BK = 16;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int mnTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const int kTiles = __builtin_amdgcn_readfirstlane(K >> 4);
        const int k4 = __builtin_amdgcn_readfirstlane(K >> 2);
        const auto *a_s = readfirstlanePtr(A);
        const auto *b_s = readfirstlanePtr(static_cast<const std::uint8_t *>(B));
        const int half_n = __builtin_amdgcn_readfirstlane(N >> 1);
        const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += gdim)
        {
            if (tile < tile_begin)
                continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (local / mnTiles) : 0);
            const int mn = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (local - sk_id * mnTiles) : local);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / SK);
            const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / SK);
            if (kt0 >= kt1)
                continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 a_u4{};
            uint4 b_u4{};
            uint2 b_u2{};

            auto issueRaw = [&](int kt) __attribute__((always_inline)) {
                const int t = freshTid();
                const int r64 = t >> 2;
                const int g4 = t & 3;
                const int gk4 = (kt << 2) + g4;
                const int gm = m0 + r64;
                const int gn = n0 + r64;
                if (mFull)
                {
                    const std::uint32_t lin =
                        static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(k4) +
                        static_cast<std::uint32_t>(gk4);
                    a_u4 = loadSAddrU4(a_s, lin * 16u);
                }
                else if (gm < M && gk4 < k4)
                {
                    const std::uint32_t lin =
                        static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(k4) +
                        static_cast<std::uint32_t>(gk4);
                    a_u4 = loadSAddrU4(a_s, lin * 16u);
                }
                else
                {
                    a_u4 = make_uint4(0u, 0u, 0u, 0u);
                }
                if (nFull)
                {
                    const std::uint32_t lin =
                        static_cast<std::uint32_t>(gn) * static_cast<std::uint32_t>(k4) +
                        static_cast<std::uint32_t>(gk4);
                    if constexpr (Dtype == FloatWeightDtype::FP32)
                        b_u4 = loadSAddrU4(b_s, lin * 16u);
                    else
                        b_u2 = loadSAddrU2(b_s, lin * 8u);
                }
                else if (gn < N && gk4 < k4)
                {
                    const std::uint32_t lin =
                        static_cast<std::uint32_t>(gn) * static_cast<std::uint32_t>(k4) +
                        static_cast<std::uint32_t>(gk4);
                    if constexpr (Dtype == FloatWeightDtype::FP32)
                        b_u4 = loadSAddrU4(b_s, lin * 16u);
                    else
                        b_u2 = loadSAddrU2(b_s, lin * 8u);
                }
                else
                {
                    if constexpr (Dtype == FloatWeightDtype::FP32)
                        b_u4 = make_uint4(0u, 0u, 0u, 0u);
                    else
                        b_u2 = make_uint2(0u, 0u);
                }
            };

            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                const int r64 = t >> 2;
                const int kOff = (t & 3) * 4;
                float4 b_ld{};
                if constexpr (Dtype == FloatWeightDtype::FP32)
                    b_ld = make_float4(__uint_as_float(b_u4.x), __uint_as_float(b_u4.y),
                                       __uint_as_float(b_u4.z), __uint_as_float(b_u4.w));
                else if constexpr (Dtype == FloatWeightDtype::BF16)
                    b_ld = unpackBF16x4(b_u2);
                else
                    b_ld = unpackFP16x4(b_u2);
                auto *sAF = reinterpret_cast<float (*)[16][68]>(smem.sA);
                auto *sBF = reinterpret_cast<float (*)[16][68]>(smem.sB);
                sAF[buf][kOff + 0][r64] = __uint_as_float(a_u4.x);
                sAF[buf][kOff + 1][r64] = __uint_as_float(a_u4.y);
                sAF[buf][kOff + 2][r64] = __uint_as_float(a_u4.z);
                sAF[buf][kOff + 3][r64] = __uint_as_float(a_u4.w);
                sBF[buf][kOff + 0][r64] = b_ld.x;
                sBF[buf][kOff + 1][r64] = b_ld.y;
                sBF[buf][kOff + 2][r64] = b_ld.z;
                sBF[buf][kOff + 3][r64] = b_ld.w;
            };

            float acc[4][4]{};
            issueRaw(kt0);
            stage(0);
            __syncthreads();
            int cur = 0;

#pragma unroll 1
            for (int kt = kt0; kt < kt1; ++kt)
            {
                const bool hasNext = (kt + 1 < kt1);
                if (hasNext)
                    issueRaw(kt + 1);
                const int tc = freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                float4 av0 = smem.sA[cur][0][mr4];
                float4 bv0 = smem.sB[cur][0][nc4];
#pragma unroll 4
                for (int kk = 0; kk < BK; ++kk)
                {
                    float4 av1{}, bv1{};
                    if (kk + 1 < BK)
                    {
                        av1 = smem.sA[cur][kk + 1][mr4];
                        bv1 = smem.sB[cur][kk + 1][nc4];
                    }
                    acc[0][0] = fmaf(av0.x, bv0.x, acc[0][0]); acc[0][1] = fmaf(av0.x, bv0.y, acc[0][1]);
                    acc[0][2] = fmaf(av0.x, bv0.z, acc[0][2]); acc[0][3] = fmaf(av0.x, bv0.w, acc[0][3]);
                    acc[1][0] = fmaf(av0.y, bv0.x, acc[1][0]); acc[1][1] = fmaf(av0.y, bv0.y, acc[1][1]);
                    acc[1][2] = fmaf(av0.y, bv0.z, acc[1][2]); acc[1][3] = fmaf(av0.y, bv0.w, acc[1][3]);
                    acc[2][0] = fmaf(av0.z, bv0.x, acc[2][0]); acc[2][1] = fmaf(av0.z, bv0.y, acc[2][1]);
                    acc[2][2] = fmaf(av0.z, bv0.z, acc[2][2]); acc[2][3] = fmaf(av0.z, bv0.w, acc[2][3]);
                    acc[3][0] = fmaf(av0.w, bv0.x, acc[3][0]); acc[3][1] = fmaf(av0.w, bv0.y, acc[3][1]);
                    acc[3][2] = fmaf(av0.w, bv0.z, acc[3][2]); acc[3][3] = fmaf(av0.w, bv0.w, acc[3][3]);
                    av0 = av1;
                    bv0 = bv1;
                }
                if (hasNext)
                {
                    cur ^= 1;
                    stage(cur);
                    __syncthreads();
                }
            }

            const int te = freshTid();
            const int mr_out = (te & 15) * 4;
            const int nc_out = (te >> 4) * 4;
            const std::size_t sk_off = (SK > 1)
                ? static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(plane_stride_rows) * static_cast<std::size_t>(N)
                : 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_out + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc_out;
                    if constexpr (SplitQGate)
                    {
                        const int head = gn >> 9;
                        const int in_pair = gn & 511;
                        const bool is_gate = (in_pair >= 256);
                        const int dst_col = head * 256 + (is_gate ? (in_pair - 256) : in_pair);
                        float *dst_base = (is_gate ? C_gate : C) +
                            static_cast<std::size_t>(gm) * static_cast<std::size_t>(half_n) +
                            static_cast<std::size_t>(dst_col);
                        if (nFull || gn + 3 < N)
                        {
                            *reinterpret_cast<float4 *>(dst_base) =
                                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                        }
                        else
                        {
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N)
                                    dst_base[j] = acc[i][j];
                        }
                    }
                    else
                    {
                        float *row_dst = C + sk_off +
                            static_cast<std::size_t>(gm) * static_cast<std::size_t>(N) +
                            static_cast<std::size_t>(gn);
                        if ((nFull || gn + 3 < N) && ((N & 3) == 0))
                        {
                            *reinterpret_cast<float4 *>(row_dst) =
                                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                        }
                        else
                        {
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N)
                                    row_dst[j] = acc[i][j];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    template <bool SplitQGate = false>
    __device__ __forceinline__ void phasePrefillFloatGemm64x64(
        FloatGemm64x64Shared &smem,
        const float *__restrict__ A,
        const void *__restrict__ B,
        FloatWeightDtype b_dtype,
        float *__restrict__ C,
        float *__restrict__ C_gate,
        int M,
        int N,
        int K,
        int SK,
        int tile_begin,
        int tile_end,
        int plane_stride_rows) noexcept
    {
        const int enc = __builtin_amdgcn_readfirstlane(static_cast<int>(b_dtype));
        if (__builtin_expect(enc == static_cast<int>(FloatWeightDtype::BF16), 1))
            phasePrefillFloatGemm64x64Typed<SplitQGate, FloatWeightDtype::BF16>(
                smem, A, B, C, C_gate, M, N, K, SK, tile_begin, tile_end, plane_stride_rows);
        else if (enc == static_cast<int>(FloatWeightDtype::FP16))
            phasePrefillFloatGemm64x64Typed<SplitQGate, FloatWeightDtype::FP16>(
                smem, A, B, C, C_gate, M, N, K, SK, tile_begin, tile_end, plane_stride_rows);
        else
            phasePrefillFloatGemm64x64Typed<SplitQGate, FloatWeightDtype::FP32>(
                smem, A, B, C, C_gate, M, N, K, SK, tile_begin, tile_end, plane_stride_rows);
    }

    /**
     * @brief Dynamic-claimed fused 16x32 floating Routed Gate+Up -> FP32 SwiGLU GEMM.
     *
     * Unpacks canonical `phase4cBuildCompactDirectory` tile words (`eid = packed & 0xFFFF`,
     * `local_off = packed >> 16`) with `tok_start = expert_offsets[eid] + local_off` and
     * writes FP32 `silu(gate) * up` into `routed_act_fp32[tok * Fr + col]`.
     */
    template <bool IsBF16, typename GetGatePtrFn, typename GetUpPtrFn>
    __device__ __forceinline__ void phasePrefillFloatRoutedGateUpImpl(
        FloatRoutedGateUpShared &smem,
        const float *__restrict__ mixed_fp32,
        GetGatePtrFn get_gate_ptr,
        GetUpPtrFn get_up_ptr,
        FloatWeightDtype w_dtype,
        const std::uint32_t *__restrict__ compact_tiles,
        const std::int32_t *__restrict__ expert_offsets,
        const std::int32_t *__restrict__ grouped_slot_ids,
        std::uint32_t *__restrict__ tile_counter,
        float *__restrict__ routed_act_fp32,
        int num_tiles,
        int Fr,
        int H,
        int top_k) noexcept
    {
        using namespace detail;
        if (num_tiles <= 0)
            return;
        const int n_chunks = __builtin_amdgcn_readfirstlane((Fr + 31) >> 5);
        const int total_work = __builtin_amdgcn_readfirstlane(num_tiles * n_chunks);
        const int kTiles = __builtin_amdgcn_readfirstlane(H >> 4);
        const int k4 = __builtin_amdgcn_readfirstlane(H >> 2);
        const auto *a_s = readfirstlanePtr(mixed_fp32);
        const std::uint32_t enc = static_cast<std::uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<int>(w_dtype)));

#pragma unroll 1
        while (true)
        {
            if (threadIdx.x == 0u)
                smem.sTileIdx = atomicAdd(tile_counter, 1u);
            __syncthreads();
            const int work = __builtin_amdgcn_readfirstlane(static_cast<int>(smem.sTileIdx));
            if (work >= total_work)
                break;

            const int tile_idx = __builtin_amdgcn_readfirstlane(work / n_chunks);
            const int n_chunk = __builtin_amdgcn_readfirstlane(work - tile_idx * n_chunks);
            const int n0 = __builtin_amdgcn_readfirstlane(n_chunk * 32);
            const std::uint32_t packed = __builtin_amdgcn_readfirstlane(compact_tiles[tile_idx]);
            const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(packed & 0xFFFFu));
            const int local_off = __builtin_amdgcn_readfirstlane(static_cast<int>(packed >> 16u));
            const int e_start = __builtin_amdgcn_readfirstlane(expert_offsets[eid]);
            const int e_end = __builtin_amdgcn_readfirstlane(expert_offsets[eid + 1]);
            const int tok_start = __builtin_amdgcn_readfirstlane(e_start + local_off);
            const int rem_tok = e_end - tok_start;
            const int tok_cnt = __builtin_amdgcn_readfirstlane(rem_tok < 16 ? rem_tok : 16);
            if (tok_cnt <= 0)
                continue;

            const auto *bg_s = readfirstlanePtr(static_cast<const std::uint8_t *>(get_gate_ptr(eid)));
            const auto *bu_s = readfirstlanePtr(static_cast<const std::uint8_t *>(get_up_ptr(eid)));

            if (static_cast<int>(threadIdx.x) < tok_cnt)
            {
                const int sl = grouped_slot_ids[tok_start + static_cast<int>(threadIdx.x)];
                smem.sSlotIds[threadIdx.x] = sl;
                smem.sRowIds[threadIdx.x] = sl / top_k;
            }
            __syncthreads();

            uint4 a_u4{};
            uint4 b_u4{};
            uint2 b_u2{};
            const bool is_fp32 = (!IsBF16 && enc == static_cast<std::uint32_t>(FloatWeightDtype::FP32));
            auto issueRaw = [&](int kt) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 64)
                {
                    const int r16 = t >> 2;
                    const int gk4 = (kt << 2) + (t & 3);
                    if (r16 < tok_cnt && gk4 < k4)
                    {
                        const int src_row = smem.sRowIds[r16];
                        const std::uint32_t lin =
                            static_cast<std::uint32_t>(src_row) * static_cast<std::uint32_t>(k4) +
                            static_cast<std::uint32_t>(gk4);
                        a_u4 = loadSAddrU4(a_s, lin * 16u);
                    }
                    else
                    {
                        a_u4 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                const bool is_up = (t >= 128);
                const int bt = is_up ? (t - 128) : t;
                const int c32 = bt >> 2;
                const int gk4 = (kt << 2) + (bt & 3);
                const int gn = n0 + c32;
                if (gn < Fr && gk4 < k4)
                {
                    const std::uint32_t lin =
                        static_cast<std::uint32_t>(gn) * static_cast<std::uint32_t>(k4) +
                        static_cast<std::uint32_t>(gk4);
                    const auto *bw_s = is_up ? bu_s : bg_s;
                    if constexpr (IsBF16)
                        b_u2 = loadSAddrU2(bw_s, lin * 8u);
                    else if (is_fp32)
                        b_u4 = loadSAddrU4(bw_s, lin * 16u);
                    else
                        b_u2 = loadSAddrU2(bw_s, lin * 8u);
                }
                else
                {
                    if constexpr (IsBF16)
                        b_u2 = make_uint2(0u, 0u);
                    else if (is_fp32)
                        b_u4 = make_uint4(0u, 0u, 0u, 0u);
                    else
                        b_u2 = make_uint2(0u, 0u);
                }
            };

            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 64)
                {
                    const int r16 = t >> 2;
                    const int kOff = (t & 3) * 4;
                    smem.sA[buf][kOff + 0][r16] = __uint_as_float(a_u4.x);
                    smem.sA[buf][kOff + 1][r16] = __uint_as_float(a_u4.y);
                    smem.sA[buf][kOff + 2][r16] = __uint_as_float(a_u4.z);
                    smem.sA[buf][kOff + 3][r16] = __uint_as_float(a_u4.w);
                }
                float4 b_ld{};
                if constexpr (IsBF16)
                    b_ld = unpackBF16x4(b_u2);
                else
                    b_ld = is_fp32
                        ? make_float4(__uint_as_float(b_u4.x), __uint_as_float(b_u4.y),
                                      __uint_as_float(b_u4.z), __uint_as_float(b_u4.w))
                        : unpackFP16x4(b_u2);
                const bool is_up = (t >= 128);
                const int bt = is_up ? (t - 128) : t;
                const int c32 = bt >> 2;
                const int kOff = (bt & 3) * 4;
                auto &dstB = is_up ? smem.sBu[buf] : smem.sBg[buf];
                dstB[kOff + 0][c32] = b_ld.x;
                dstB[kOff + 1][c32] = b_ld.y;
                dstB[kOff + 2][c32] = b_ld.z;
                dstB[kOff + 3][c32] = b_ld.w;
            };

            float acc_g[2] = {0.0f, 0.0f};
            float acc_u[2] = {0.0f, 0.0f};
            issueRaw(0);
            stage(0);
            __syncthreads();
            int cur = 0;

#pragma unroll 1
            for (int kt = 0; kt < kTiles; ++kt)
            {
                const bool hasNext = (kt + 1 < kTiles);
                if (hasNext)
                    issueRaw(kt + 1);
                const int tc = freshTid();
                const int r16 = tc & 15;
                const int c2 = (tc >> 4) * 2;
#pragma unroll 1
                for (int kk = 0; kk < 16; ++kk)
                {
                    const float av = smem.sA[cur][kk][r16];
                    const float bg0 = smem.sBg[cur][kk][c2 + 0];
                    const float bg1 = smem.sBg[cur][kk][c2 + 1];
                    const float bu0 = smem.sBu[cur][kk][c2 + 0];
                    const float bu1 = smem.sBu[cur][kk][c2 + 1];
                    acc_g[0] = fmaf(av, bg0, acc_g[0]);
                    acc_g[1] = fmaf(av, bg1, acc_g[1]);
                    acc_u[0] = fmaf(av, bu0, acc_u[0]);
                    acc_u[1] = fmaf(av, bu1, acc_u[1]);
                }
                if (hasNext)
                {
                    cur ^= 1;
                    stage(cur);
                    __syncthreads();
                }
            }

            const int te = freshTid();
            const int r16 = te & 15;
            const int c2 = (te >> 4) * 2;
            if (r16 < tok_cnt)
            {
                const int tok = tok_start + r16;
                float *dst = routed_act_fp32 + static_cast<std::size_t>(tok) * static_cast<std::size_t>(Fr) + n0 + c2;
#pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    if (n0 + c2 + j < Fr)
                    {
                        const float g = acc_g[j];
                        dst[j] = (g / (1.0f + __expf(-g))) * acc_u[j];
                    }
                }
            }
            __syncthreads();
        }
    }

    template <typename GetGatePtrFn, typename GetUpPtrFn>
    __device__ __forceinline__ void phasePrefillFloatRoutedGateUp(
        FloatRoutedGateUpShared &smem,
        const float *__restrict__ mixed_fp32,
        GetGatePtrFn get_gate_ptr,
        GetUpPtrFn get_up_ptr,
        FloatWeightDtype w_dtype,
        const std::uint32_t *__restrict__ compact_tiles,
        const std::int32_t *__restrict__ expert_offsets,
        const std::int32_t *__restrict__ grouped_slot_ids,
        std::uint32_t *__restrict__ tile_counter,
        float *__restrict__ routed_act_fp32,
        int num_tiles,
        int Fr,
        int H,
        int top_k) noexcept
    {
        if (__builtin_expect(__builtin_amdgcn_readfirstlane(static_cast<int>(w_dtype)) ==
                             static_cast<int>(FloatWeightDtype::BF16), 1))
            phasePrefillFloatRoutedGateUpImpl<true>(
                smem, mixed_fp32, get_gate_ptr, get_up_ptr, w_dtype,
                compact_tiles, expert_offsets, grouped_slot_ids, tile_counter,
                routed_act_fp32, num_tiles, Fr, H, top_k);
        else
            phasePrefillFloatRoutedGateUpImpl<false>(
                smem, mixed_fp32, get_gate_ptr, get_up_ptr, w_dtype,
                compact_tiles, expert_offsets, grouped_slot_ids, tile_counter,
                routed_act_fp32, num_tiles, Fr, H, top_k);
    }

    /**
     * @brief Dynamic-claimed 24x64 (or 16x64 for ShortChunk) floating Routed Down GEMM -> route_partials.
     */
    template <int DownTM, bool IsBF16, typename GetWeightPtrFn>
    __device__ __forceinline__ void phasePrefillFloatRoutedDownImpl(
        FloatRoutedDownShared &smem,
        const float *__restrict__ routed_act_fp32,
        GetWeightPtrFn get_down_ptr,
        FloatWeightDtype w_dtype,
        const std::uint32_t *__restrict__ compact_tiles,
        const std::int32_t *__restrict__ expert_offsets,
        const std::int32_t *__restrict__ grouped_slot_ids,
        const float *__restrict__ routing_weights,
        std::uint32_t *__restrict__ tile_counter,
        float *__restrict__ route_partials,
        int num_tiles,
        int H,
        int Fr,
        bool unweighted) noexcept
    {
        using namespace detail;
        static_assert(DownTM == 16 || DownTM == 24);
        if (num_tiles <= 0)
            return;
        const int n_chunks = __builtin_amdgcn_readfirstlane((H + 63) >> 6);
        const int total_work = __builtin_amdgcn_readfirstlane(num_tiles * n_chunks);
        const int kTiles = __builtin_amdgcn_readfirstlane(Fr >> 4);
        const int k4 = __builtin_amdgcn_readfirstlane(Fr >> 2);
        const auto *a_s = readfirstlanePtr(routed_act_fp32);
        const std::uint32_t enc = static_cast<std::uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<int>(w_dtype)));

#pragma unroll 1
        while (true)
        {
            if (threadIdx.x == 0u)
                smem.sTileIdx = atomicAdd(tile_counter, 1u);
            __syncthreads();
            const int work = __builtin_amdgcn_readfirstlane(static_cast<int>(smem.sTileIdx));
            if (work >= total_work)
                break;

            const int tile_idx = __builtin_amdgcn_readfirstlane(work / n_chunks);
            const int n_chunk = __builtin_amdgcn_readfirstlane(work - tile_idx * n_chunks);
            const int n0 = __builtin_amdgcn_readfirstlane(n_chunk * 64);
            const std::uint32_t packed = __builtin_amdgcn_readfirstlane(compact_tiles[tile_idx]);
            const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(packed & 0xFFFFu));
            const int local_off = __builtin_amdgcn_readfirstlane(static_cast<int>(packed >> 16u));
            const int e_start = __builtin_amdgcn_readfirstlane(expert_offsets[eid]);
            const int e_end = __builtin_amdgcn_readfirstlane(expert_offsets[eid + 1]);
            const int tok_start = __builtin_amdgcn_readfirstlane(e_start + local_off);
            const int rem_tok = e_end - tok_start;
            const int tok_cnt = __builtin_amdgcn_readfirstlane(rem_tok < DownTM ? rem_tok : DownTM);
            if (tok_cnt <= 0)
                continue;

            const auto *bd_s = readfirstlanePtr(static_cast<const std::uint8_t *>(get_down_ptr(eid)));

            if (static_cast<int>(threadIdx.x) < tok_cnt)
            {
                const int sl = grouped_slot_ids[tok_start + static_cast<int>(threadIdx.x)];
                smem.sSlotIds[threadIdx.x] = sl;
                smem.sWeights[threadIdx.x] = unweighted ? 1.0f : routing_weights[sl];
            }
            __syncthreads();

            uint4 a_u4{};
            uint4 b_u4{};
            uint2 b_u2{};
            const bool is_fp32 = (!IsBF16 && enc == static_cast<std::uint32_t>(FloatWeightDtype::FP32));
            auto issueRaw = [&](int kt) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 96)
                {
                    const int r24 = t >> 2;
                    const int gk4 = (kt << 2) + (t & 3);
                    if (r24 < tok_cnt && gk4 < k4)
                    {
                        const std::uint32_t lin =
                            static_cast<std::uint32_t>(tok_start + r24) * static_cast<std::uint32_t>(k4) +
                            static_cast<std::uint32_t>(gk4);
                        a_u4 = loadSAddrU4(a_s, lin * 16u);
                    }
                    else
                    {
                        a_u4 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                const int c64 = t >> 2;
                const int gk4 = (kt << 2) + (t & 3);
                const int gn = n0 + c64;
                if (gn < H && gk4 < k4)
                {
                    const std::uint32_t lin =
                        static_cast<std::uint32_t>(gn) * static_cast<std::uint32_t>(k4) +
                        static_cast<std::uint32_t>(gk4);
                    if constexpr (IsBF16)
                        b_u2 = loadSAddrU2(bd_s, lin * 8u);
                    else if (is_fp32)
                        b_u4 = loadSAddrU4(bd_s, lin * 16u);
                    else
                        b_u2 = loadSAddrU2(bd_s, lin * 8u);
                }
                else
                {
                    if constexpr (IsBF16)
                        b_u2 = make_uint2(0u, 0u);
                    else if (is_fp32)
                        b_u4 = make_uint4(0u, 0u, 0u, 0u);
                    else
                        b_u2 = make_uint2(0u, 0u);
                }
            };

            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 96)
                {
                    const int r24 = t >> 2;
                    const int kOff = (t & 3) * 4;
                    smem.sA[buf][kOff + 0][r24] = __uint_as_float(a_u4.x);
                    smem.sA[buf][kOff + 1][r24] = __uint_as_float(a_u4.y);
                    smem.sA[buf][kOff + 2][r24] = __uint_as_float(a_u4.z);
                    smem.sA[buf][kOff + 3][r24] = __uint_as_float(a_u4.w);
                }
                float4 b_ld{};
                if constexpr (IsBF16)
                    b_ld = unpackBF16x4(b_u2);
                else
                    b_ld = is_fp32
                        ? make_float4(__uint_as_float(b_u4.x), __uint_as_float(b_u4.y),
                                      __uint_as_float(b_u4.z), __uint_as_float(b_u4.w))
                        : unpackFP16x4(b_u2);
                const int c64 = t >> 2;
                const int kOff = (t & 3) * 4;
                auto *sBF = reinterpret_cast<float (*)[16][68]>(smem.sB);
                sBF[buf][kOff + 0][c64] = b_ld.x;
                sBF[buf][kOff + 1][c64] = b_ld.y;
                sBF[buf][kOff + 2][c64] = b_ld.z;
                sBF[buf][kOff + 3][c64] = b_ld.w;
            };

            float acc[2][4]{};
            issueRaw(0);
            stage(0);
            __syncthreads();
            int cur = 0;

#pragma unroll 1
            for (int kt = 0; kt < kTiles; ++kt)
            {
                const bool hasNext = (kt + 1 < kTiles);
                if (hasNext)
                    issueRaw(kt + 1);
                const int tc = freshTid();
                const int r_lo = tc & 15;
                const int nc4 = tc >> 4;
#pragma unroll 1
                for (int kk = 0; kk < 16; ++kk)
                {
                    const float a0 = smem.sA[cur][kk][r_lo];
                    const float a1 = (r_lo < 8) ? smem.sA[cur][kk][r_lo + 16] : 0.0f;
                    const float4 bv = smem.sB[cur][kk][nc4];
                    const float bf[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        acc[0][j] = fmaf(a0, bf[j], acc[0][j]);
                        acc[1][j] = fmaf(a1, bf[j], acc[1][j]);
                    }
                }
                if (hasNext)
                {
                    cur ^= 1;
                    stage(cur);
                    __syncthreads();
                }
            }

            const int te = freshTid();
            const int r_lo = te & 15;
            const int gn = n0 + (te >> 4) * 4;
            auto emitRow = [&](int r_idx, int a_slot) __attribute__((always_inline)) {
                if (r_idx >= tok_cnt)
                    return;
                const int sl = smem.sSlotIds[r_idx];
                const float wt = smem.sWeights[r_idx];
                float *dst = route_partials + static_cast<std::size_t>(sl) * static_cast<std::size_t>(H) + gn;
                if (gn + 3 < H && (H & 3) == 0)
                {
                    *reinterpret_cast<float4 *>(dst) = make_float4(
                        acc[a_slot][0] * wt, acc[a_slot][1] * wt,
                        acc[a_slot][2] * wt, acc[a_slot][3] * wt);
                }
                else
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (gn + j < H)
                            dst[j] = acc[a_slot][j] * wt;
                }
            };
            emitRow(r_lo, 0);
            if (r_lo < 8)
                emitRow(r_lo + 16, 1);
            __syncthreads();
        }
    }

    template <int DownTM = 24, typename GetWeightPtrFn>
    __device__ __forceinline__ void phasePrefillFloatRoutedDown(
        FloatRoutedDownShared &smem,
        const float *__restrict__ routed_act_fp32,
        GetWeightPtrFn get_down_ptr,
        FloatWeightDtype w_dtype,
        const std::uint32_t *__restrict__ compact_tiles,
        const std::int32_t *__restrict__ expert_offsets,
        const std::int32_t *__restrict__ grouped_slot_ids,
        const float *__restrict__ routing_weights,
        std::uint32_t *__restrict__ tile_counter,
        float *__restrict__ route_partials,
        int num_tiles,
        int H,
        int Fr,
        bool unweighted) noexcept
    {
        if (__builtin_expect(__builtin_amdgcn_readfirstlane(static_cast<int>(w_dtype)) ==
                             static_cast<int>(FloatWeightDtype::BF16), 1))
            phasePrefillFloatRoutedDownImpl<DownTM, true>(
                smem, routed_act_fp32, get_down_ptr, w_dtype,
                compact_tiles, expert_offsets, grouped_slot_ids, routing_weights,
                tile_counter, route_partials, num_tiles, H, Fr, unweighted);
        else
            phasePrefillFloatRoutedDownImpl<DownTM, false>(
                smem, routed_act_fp32, get_down_ptr, w_dtype,
                compact_tiles, expert_offsets, grouped_slot_ids, routing_weights,
                tile_counter, route_partials, num_tiles, H, Fr, unweighted);
    }

    /**
     * @brief Compact, zero-LDS, zero-spill Q8_0 TwoTermQ8 HC_Up (`read_logits_out = TwoTermQ8(down) @ W_up^T`).
     *
     * Keeps VGPR/SGPR pressure minimal inside Float-mixed shards (where `hc_up` is normally BF16)
     * while preserving 0-ULP exact Q8_0 TwoTermQ8 arithmetic whenever `hc_up` is Q8_0.
     */
    __device__ __forceinline__ void phasePrefillQ8TwoTermHCUp(
        const std::int8_t *__restrict__ p_base,
        const float *__restrict__ p_sc_base,
        const std::int8_t *__restrict__ r_base,
        const float *__restrict__ r_sc_base,
        const std::uint8_t *__restrict__ w_payload,
        const void *__restrict__ w_scales,
        float *__restrict__ read_logits_out,
        int live_rows,
        int N4,
        int bpr) noexcept
    {
        auto dot4S8 = [](unsigned a, unsigned b, int acc) __attribute__((always_inline)) -> int {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), acc, false);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), acc, false);
#else
            const int a0 = static_cast<std::int8_t>(a & 0xFFu);
            const int a1 = static_cast<std::int8_t>((a >> 8) & 0xFFu);
            const int a2 = static_cast<std::int8_t>((a >> 16) & 0xFFu);
            const int a3 = static_cast<std::int8_t>((a >> 24) & 0xFFu);
            const int b0 = static_cast<std::int8_t>(b & 0xFFu);
            const int b1 = static_cast<std::int8_t>((b >> 8) & 0xFFu);
            const int b2 = static_cast<std::int8_t>((b >> 16) & 0xFFu);
            const int b3 = static_cast<std::int8_t>((b >> 24) & 0xFFu);
            return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
        };
        const int gtid = static_cast<int>(blockIdx.x) * kThreads + detail::freshTid();
        const int gstride = static_cast<int>(gridDim.x) * kThreads;
        const int total = live_rows * N4;
        const auto *ws_u16 = static_cast<const std::uint16_t *>(w_scales);
        #pragma unroll 1
        for (int idx = gtid; idx < total; idx += gstride)
        {
            const int row = idx / N4;
            const int col = idx - row * N4;
            float sp = 0.0f;
            float sr = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const std::size_t ab = static_cast<std::size_t>(row) * static_cast<std::size_t>(bpr) +
                                       static_cast<std::size_t>(b);
                const std::size_t wb = static_cast<std::size_t>(b) * static_cast<std::size_t>(N4) +
                                       static_cast<std::size_t>(col);
                const uint4 w0 = *reinterpret_cast<const uint4 *>(w_payload + (wb << 5u));
                const uint4 w1 = *reinterpret_cast<const uint4 *>(w_payload + ((wb << 5u) | 16u));
                const uint4 p0 = *reinterpret_cast<const uint4 *>(p_base + (ab << 5u));
                const uint4 p1 = *reinterpret_cast<const uint4 *>(p_base + ((ab << 5u) | 16u));
                const uint4 r0 = *reinterpret_cast<const uint4 *>(r_base + (ab << 5u));
                const uint4 r1 = *reinterpret_cast<const uint4 *>(r_base + ((ab << 5u) | 16u));
                int dp = dot4S8(p0.x, w0.x, 0);
                dp = dot4S8(p0.y, w0.y, dp);
                dp = dot4S8(p0.z, w0.z, dp);
                dp = dot4S8(p0.w, w0.w, dp);
                dp = dot4S8(p1.x, w1.x, dp);
                dp = dot4S8(p1.y, w1.y, dp);
                dp = dot4S8(p1.z, w1.z, dp);
                dp = dot4S8(p1.w, w1.w, dp);
                int dr = dot4S8(r0.x, w0.x, 0);
                dr = dot4S8(r0.y, w0.y, dr);
                dr = dot4S8(r0.z, w0.z, dr);
                dr = dot4S8(r0.w, w0.w, dr);
                dr = dot4S8(r1.x, w1.x, dr);
                dr = dot4S8(r1.y, w1.y, dr);
                dr = dot4S8(r1.z, w1.z, dr);
                dr = dot4S8(r1.w, w1.w, dr);
                const float ws = __half2float(__ushort_as_half(ws_u16[wb]));
                sp = __fadd_rn(sp, __fmul_rn(static_cast<float>(dp), __fmul_rn(ws, p_sc_base[ab])));
                sr = __fadd_rn(sr, __fmul_rn(static_cast<float>(dr), __fmul_rn(ws, r_sc_base[ab])));
            }
            read_logits_out[idx] = __fadd_rn(sp, sr);
        }
    }

#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::prefill_fast_float
