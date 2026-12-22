/**
 * @file ROCmGroupedVerifier1024Dense.cuh
 * @brief Shared 1024-thread (60-CTA, 64 KB LDS) 1.00x-HBM2 `slc`-only dense quantised
 *        and floating projection primitives for ROCm Grouped MTP Verifier GDN & QSA
 *        megakernels across M = 1..16 live rows.
 *
 * Key design invariants (0-ULP bit-identical to serial M=1, 0B spills on gfx906 & gfx1100):
 *   - 1-shot vectorized `uint4` LDS activation staging (`<= 25.6 KB` per 8-row chunk for K<=2560):
 *     eliminates per-tile global activation traffic across all output tiles.
 *   - Multi-row (`M = 2..16`): `16 cols x 4 row-groups x acc[2]` per 64-thread K-part group!
 *     All 4 lane-groups (`r_grp = 0..3`) issue identical 16-col addresses inside the same wave64
 *     instruction -> hardware TCP/L1D wave coalescer deduplicates to exact `1.00x` HBM2 weight
 *     reads with ONLY `acc[2]` (zero spills on Q8_0, Q6_K, Q5_K, Q4_K!).
 *     Automatically pairs `2` col16 tiles/CTA (`32` cols/CTA) when `actual_parts <= 8` (`K=1536`
 *     `ssm_out`/`Wo` or `kb=8`) and uses all `16` K-parts/CTA when `actual_parts > 8` (`kb=16`).
 *   - Single-row (`M = 1`, e.g., `MTP0_rope` 7x per step): `64 cols x 16 K-parts` (or `2 x 64`
 *     when `actual_parts <= 8`) with `100%` active lanes -> finishes 3584-col `MTP0_rope` QKV in
 *     ONE single 56-CTA wave!
 *   - Exact ascending `device_fp32_contract::add` K-partition fold matching serial M=1 bit-for-bit.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"

namespace llaminar2::rocm::grouped_verifier
{
#if defined(__HIPCC__)

    inline constexpr std::size_t kDense1024MaxActBytes = 26624u; // 8 rows * (2560 B + 640 B) + 1 KB pad
    inline constexpr std::size_t kDense1024FoldOffBytes = 26624u; // fold starts at 26 KB -> 34.8 KB headroom!
    inline constexpr int kBalancedMaxChunkColsQ8 = 64;            // 64 cols x 1 lane/col `slc`-only (fits 32 KB lds_fold!)
    inline constexpr int kBalancedMaxChunkColsQuant = 64;         // 64 cols x 16B = 1024B/wave contiguous!

    /** @brief Maximum columns processed in 1 CTA pass (`64` for all fast codebooks). */
    template <int FixedCB>
    __device__ __forceinline__ int denseBalancedMaxChunkCols(int /*k_dim*/, int /*k_partitions*/) noexcept
    {
        return 64;
    }

    /** @brief Zero-LDS single-instruction DPP pair sum (`lane ^ 1`) on GFX9/GFX11 (`quad_perm:[1,0,3,2]` = 0xB1). */
    __device__ __forceinline__ int pairSumXor1Dense(int d) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        return d + __builtin_amdgcn_mov_dpp(d, 0xB1, 0xF, 0xF, true);
#else
        return d;
#endif
    }

    /**
     * @brief 1024B/wave contiguous zero-hole `slc`-only (Q8_0 / Q4_K / Q5_K / Q6_K) dense
     *        projection on pre-staged CTA-local LDS activations (`r_cnt = 1..8`, `M = 1..16`!).
     *
     * Key silicon design for `Q8_0` (`FixedCB == 19`):
     *   - `32` contiguous cols x `2` halves (`lc = lane >> 1`, `hp = lane & 1`): ONE single
     *     `buffer_load_dwordx4 slc` reads `1,024` contiguous zero-hole bytes (`16` full 64B
     *     lines -> 100% sector efficiency, L1D enabled, L2 bypassed, unconditional 2-in-flight Ping-Pong!).
     *   - `1`-cycle broadcast LDS `ds_read_b128` (zero bank conflicts, zero Scalar K$ contention!).
     *   - Zero-LDS `v_add_u32_dpp quad_perm:[1,0,3,2]` pair sum + balanced `hp`-split accumulators
     *     (`hp==0` owns `r=0..3`, `hp==1` owns `r=4..7` -> ONLY `acc[4]` VGPRs, 100% active lanes!).
     *   - Exact ascending serial-M1 K-partition fold in 16 KB LDS (`lds_fold`).
     *
     * For `Q4_K`/`Q5_K`/`Q6_K` (`FixedCB != 19`):
     *   - `<= 64` contiguous cols (`16 B/col` payload -> `1,024B/wave` contiguous!) with 1x `decodeFastBlock`
     *     shared across all `r_cnt` rows (8x less bit-unpack ALU) and broadcast LDS `ds_read_b128`.
     */
    template <int FixedCB, int MaxRows = 8, typename StoreFn>
    __device__ __forceinline__ void denseQuantisedProjStagedChunk1024(
        const fast_cb::UniformMatrixPlanes &up,
        int k_partitions,
        int col_base_in,
        int chunk_n_in, // <= 32 for Q8_0, <= 64 for Q4_K/Q5_K/Q6_K
        int r_base_in,
        int r_cnt_in,   // 1..8
        int k_dim_in,
        const std::int8_t *lds_q8,
        const float2 *lds_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold, // >= 16 KB (Q8_0) or 32 KB (other)
        StoreFn store_fn) noexcept
    {
        static_assert(fast_cb::kHasFastPath<FixedCB>, "denseQuantisedProjStagedChunk1024 requires fast codebook");
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15 (1 wave per K-part!)
        const int lane = tid & 63;
        const int col_base = __builtin_amdgcn_readfirstlane(col_base_in);
        const int chunk_n = __builtin_amdgcn_readfirstlane(chunk_n_in);
        const int r_base = __builtin_amdgcn_readfirstlane(r_base_in);
        const int r_cnt = __builtin_amdgcn_readfirstlane(r_cnt_in);
        const int k_dim = __builtin_amdgcn_readfirstlane(k_dim_in);

        const int bpr = __builtin_amdgcn_readfirstlane(k_dim >> 5);
        const int kb = __builtin_amdgcn_readfirstlane(
            (k_partitions > 0) ? ((k_partitions > bpr) ? bpr : k_partitions) : 1);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);

        if constexpr (FixedCB == 19)
        {
            // 64-col 1-lane/col `slc`-only Q8_0 (`P7_out`/`Wo` 43 cols in 1 SINGLE pass, `P4_qkvz` 103 cols
            // in 2 passes, ZERO DPP, batched `a0+a1+as` LDS reads, zero-vmcnt(0) 2-in-flight Ping-Pong!).
            const int col = col_base + lane;
            const bool col_valid = (lane < chunk_n);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
#endif
            auto loadFull = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
#else
                const std::uint32_t boff = lin << 5u;
                w0 = fast_cb::loadG4<true>(up.payload + boff);
                w1 = fast_cb::loadG4<true>(up.payload + boff + 16u);
                sv = fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up.scales) + lin);
#endif
            };

            float running = 0.0f;
#pragma unroll 1
            for (int p_base = 0; p_base < actual_parts; p_base += 16)
            {
                const int p_chunk = __builtin_amdgcn_readfirstlane(
                    (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
                const int p = p_base + wave;
                const int b0 = p * bpp;
                const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
                float acc[MaxRows] = {};

                if (col_valid && p < actual_parts && b0 < b1)
                {
                    auto consumeRow = [&](int rr, int bk, const uint4 &w0, const uint4 &w1, float ws) __attribute__((always_inline)) {
                        const int idx = rr * bpr + bk;
                        const int4 a0 = lds_q8_i4[idx * 2];
                        const int4 a1 = lds_q8_i4[idx * 2 + 1];
                        const float as = lds_meta[idx].x;
                        int d = 0;
                        d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), d);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        acc[rr] = device_fp32_contract::add(
                            acc[rr], device_native_quantised_contract::singleScaleBlock(d, ws, as));
                    };
                    auto consumeFull = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                        const float ws = __half2float(__ushort_as_half(sv));
#pragma unroll
                        for (int rr = 0; rr < MaxRows; ++rr)
                        {
                            if (rr >= r_cnt)
                                break;
                            consumeRow(rr, bk, w0, w1, ws);
                        }
                    };
#if defined(__GFX9__)
                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                    std::uint16_t sA = 0u, sB = 0u;
                    loadFull(b0, w0A, w1A, sA);
                    int b = b0;
                    if (b0 + 1 < b1)
                    {
                        loadFull(b0 + 1, w0B, w1B, sB);
#pragma unroll 1
                        for (; b + 3 < b1; b += 2)
                        {
                            consumeFull(b, w0A, w1A, sA);
                            loadFull(b + 2, w0A, w1A, sA);
                            consumeFull(b + 1, w0B, w1B, sB);
                            loadFull(b + 3, w0B, w1B, sB);
                        }
                        consumeFull(b, w0A, w1A, sA);
                        if (b + 2 < b1)
                            loadFull(b + 2, w0A, w1A, sA);
                        consumeFull(b + 1, w0B, w1B, sB);
                        b += 2;
                    }
                    if (b < b1)
                        consumeFull(b, w0A, w1A, sA);
#else
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        uint4 w0A{}, w1A{};
                        std::uint16_t sA = 0u;
                        loadFull(b, w0A, w1A, sA);
                        consumeFull(b, w0A, w1A, sA);
                    }
#endif
                }

                if (col_valid)
                {
#pragma unroll
                    for (int rr = 0; rr < MaxRows; ++rr)
                    {
                        if (rr < r_cnt)
                            lds_fold[(rr * 16 + wave) * 64 + lane] = acc[rr];
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                // Zero-division parallel fold: 512 threads (`out_r = tid >> 6`, `out_lc = tid & 63`)!
                const int out_r = tid >> 6;
                const int out_lc = tid & 63;
                if (out_r < r_cnt && out_lc < chunk_n)
                {
                    const float *fp = lds_fold + out_r * 1024 + out_lc;
                    float sum = running;
                    int pi = 0;
                    for (; pi + 4 <= p_chunk; pi += 4)
                    {
                        float v0 = fp[(pi + 0) * 64], v1 = fp[(pi + 1) * 64];
                        float v2 = fp[(pi + 2) * 64], v3 = fp[(pi + 3) * 64];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
                        sum = device_fp32_contract::add(sum, v0);
                        sum = device_fp32_contract::add(sum, v1);
                        sum = device_fp32_contract::add(sum, v2);
                        sum = device_fp32_contract::add(sum, v3);
                    }
                    for (; pi < p_chunk; ++pi)
                        sum = device_fp32_contract::add(sum, fp[pi * 64]);
                    running = sum;
                    if (p_base + 16 >= actual_parts)
                        store_fn(r_base + out_r, col_base + out_lc, running);
                }
                if (p_base + 16 < actual_parts)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            return;
        }

        // Non-Q8_0 fast codebooks (Q4_K, Q5_K, Q6_K): 16B/col payload -> <= 64 contiguous cols = 1024B/wave!
        const int col = col_base + lane;
        const bool col_valid = (lane < chunk_n);
        if (r_cnt == 1)
        {
            float running = 0.0f;
#pragma unroll 1
            for (int p_base = 0; p_base < actual_parts; p_base += 16)
            {
                const int p_chunk = __builtin_amdgcn_readfirstlane(
                    (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
                const int p = p_base + wave;
                const int b0 = p * bpp;
                const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
                float acc = 0.0f;
                if (col_valid && p < actual_parts && b0 < b1)
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, true>(
                            up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB>(
                            acc, raw, up, lin, decoder, nullptr, nullptr,
                            [&]() { return lds_q8_i4[b * 2]; },
                            [&]() { return lds_q8_i4[b * 2 + 1]; },
                            [&]() { return lds_meta[b]; });
                    }
                }
                lds_fold[wave * 64 + lane] = acc;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < chunk_n)
                {
                    for (int pi = 0; pi < p_chunk; ++pi)
                        running = device_fp32_contract::add(running, lds_fold[pi * 64 + tid]);
                    if (p_base + 16 >= actual_parts)
                        store_fn(r_base, col_base + tid, running);
                }
                if (p_base + 16 < actual_parts)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            return;
        }

        float running = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < actual_parts; p_base += 16)
        {
            const int p_chunk = __builtin_amdgcn_readfirstlane(
                (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
            const int p = p_base + wave;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc[8] = {};

            if (col_valid && p < actual_parts && b0 < b1)
            {
                auto accumDecoded = [&]<int SbMode>(int bk, const fast_cb::FastBlockRaw<FixedCB> &raw, fast_cb::HoistedSuperblock hsb) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                    std::int32_t w[8];
                    float s_lo = 0.0f;
                    float s_hi = 0.0f;
                    fast_cb::decodeFastBlock<FixedCB, SbMode>(
                        raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi,
                        static_cast<std::uint32_t>(bk), hsb);
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        if (r < r_cnt)
                        {
                            const int lidx = r * bpr + bk;
                            acc[r] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                acc[r], w, s_lo, s_hi,
                                lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                        }
                    }
                };
#if defined(__GFX9__)
                if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                {
                    if (__builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                            static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            accumDecoded.template operator()<2>(
                                b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), hsb);
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            accumDecoded.template operator()<-1>(
                                b, fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), {});
                    }
                }
                else
#endif
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                        accumDecoded.template operator()<0>(
                            b, fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), {});
                }
            }

            if (col_valid)
            {
#pragma unroll
                for (int r = 0; r < 8; ++r)
                {
                    if (r < r_cnt)
                        lds_fold[(r * 16 + wave) * 64 + lane] = acc[r];
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int out_r = tid >> 6;
            const int out_lc = tid & 63;
            if (out_r < r_cnt && out_lc < chunk_n)
            {
                const float *fp = lds_fold + out_r * 1024 + out_lc;
                float sum = running;
                int pi = 0;
                for (; pi + 4 <= p_chunk; pi += 4)
                {
                    float v0 = fp[(pi + 0) * 64], v1 = fp[(pi + 1) * 64];
                    float v2 = fp[(pi + 2) * 64], v3 = fp[(pi + 3) * 64];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
                    sum = device_fp32_contract::add(sum, v0);
                    sum = device_fp32_contract::add(sum, v1);
                    sum = device_fp32_contract::add(sum, v2);
                    sum = device_fp32_contract::add(sum, v3);
                }
                for (; pi < p_chunk; ++pi)
                    sum = device_fp32_contract::add(sum, fp[pi * 64]);
                running = sum;
                if (p_base + 16 >= actual_parts)
                    store_fn(r_base + out_r, col_base + out_lc, running);
            }
            if (p_base + 16 < actual_parts)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /** @brief Maximum rows (1..8) that fit in `kDense1024MaxActBytes` for staging activation width `K`. */
    __device__ __forceinline__ int stageMaxRows1024(int K) noexcept
    {
        return (K <= 2560) ? 8 : ((K <= 5120) ? 4 : 1);
    }

    /** @brief Stage `r_cnt <= 8` rows of `act_q8` + `act_meta` into LDS once per 8-row chunk. */
    __device__ __forceinline__ void stageActQ8Chunk1024(
        const std::int8_t *act_q8,
        const float2 *act_meta,
        int r_base,
        int r_cnt,
        int K,
        std::uint8_t *lds_raw,
        std::int8_t *&out_q8,
        float2 *&out_meta) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const std::size_t q8_bytes = align64(static_cast<std::size_t>(r_cnt) * static_cast<std::size_t>(K));
        out_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
        out_meta = reinterpret_cast<float2 *>(lds_raw + q8_bytes);

        const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(
            fast_cb::uniformPtr(act_q8 + static_cast<std::size_t>(r_base) * static_cast<std::size_t>(K)));
        auto *dst_q8_u4 = reinterpret_cast<uint4 *>(out_q8);
        const int q8_u4_cnt = (r_cnt * K) >> 4;
        for (int i = tid; i < q8_u4_cnt; i += kThreads1024)
            dst_q8_u4[i] = fast_cb::loadG4<false>(src_q8_u4 + i);

        const auto *src_meta_u2 = reinterpret_cast<const uint2 *>(
            fast_cb::uniformPtr(act_meta + static_cast<std::size_t>(r_base) * static_cast<std::size_t>(bpr)));
        auto *dst_meta_u2 = reinterpret_cast<uint2 *>(out_meta);
        const int meta_u2_cnt = r_cnt * bpr;
        for (int i = tid; i < meta_u2_cnt; i += kThreads1024)
            dst_meta_u2[i] = fast_cb::loadG2<false>(src_meta_u2 + i);

        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /**
     * @brief 1024-thread single-row (`r_cnt == 1`) 64-col tile projection from LDS-staged Q8.
     *
     * Handles `M = 1` (`MTP0_rope`) at 100% lane utilization (`64` contiguous cols per wave64 x
     * up to `16` K-parts in parallel -> 56 tiles across 60 CUs = 1 single wave!).
     */
    template <int FixedCB, typename StoreFn>
    __device__ __forceinline__ void denseQuantisedProjSingleRow64Tile1024(
        const fast_cb::UniformMatrixPlanes &up,
        int k_partitions,
        int row_abs,
        int col_base,
        int n_cols,
        int k_dim,
        const std::int8_t *lds_q8,
        const float2 *lds_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold, // >= 16 * 64 = 1,024 floats (4 KB)
        StoreFn store_fn) noexcept
    {
        static_assert(fast_cb::kHasFastPath<FixedCB>, "denseQuantisedProjSingleRow64Tile1024 requires fast codebook");
        const int tid = static_cast<int>(threadIdx.x);
        const int p_lane = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15
        const int lc = tid & 63;                                     // 0..63
        const int col = __builtin_amdgcn_readfirstlane(col_base) + lc;
        const bool col_valid = (col < n_cols);
        const int bpr = __builtin_amdgcn_readfirstlane(k_dim >> 5);
        const int kb = __builtin_amdgcn_readfirstlane(
            (k_partitions > 0) ? ((k_partitions > bpr) ? bpr : k_partitions) : 1);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const auto *q8_i4 = reinterpret_cast<const int4 *>(lds_q8);
        float running = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < actual_parts; p_base += 16)
        {
            const int p_chunk = __builtin_amdgcn_readfirstlane(
                (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
            const int p = p_base + p_lane;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc = 0.0f;

            if (p < actual_parts && b0 < b1 && col_valid)
            {
                constexpr bool kOneInFlight = (FixedCB == 7 || FixedCB == 8 || FixedCB == 13);
                auto consumeOne = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    if constexpr (FixedCB == 5 || FixedCB == 7)
                    {
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB>(
                            acc, raw, up, lin, decoder, nullptr, nullptr,
                            [&]() { return q8_i4[b * 2]; },
                            [&]() { return q8_i4[b * 2 + 1]; },
                            [&]() { return lds_meta[b]; });
                        return;
                    }
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    fast_cb::decodeFastBlock<FixedCB>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                        acc, w, s_lo, s_hi, q8_i4[b * 2], q8_i4[b * 2 + 1], lds_meta[b]);
                };
                if constexpr (kOneInFlight)
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                        consumeOne(b, fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                }
                else
                {
                    auto rA = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
                    int b = b0;
#pragma unroll 1
                    for (; b + 2 < b1; b += 2)
                    {
                        const auto rB = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                        consumeOne(b, rA);
                        rA = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                        consumeOne(b + 1, rB);
                    }
                    if (b + 1 < b1)
                    {
                        const auto rB = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                        consumeOne(b, rA);
                        consumeOne(b + 1, rB);
                    }
                    else
                    {
                        consumeOne(b, rA);
                    }
                }
            }
            lds_fold[p_lane * 64 + lc] = acc;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 64 && col_valid)
            {
                for (int pi = 0; pi < p_chunk; ++pi)
                    running = device_fp32_contract::add(running, lds_fold[pi * 64 + lc]);
                if (p_base + 16 >= actual_parts)
                    store_fn(row_abs, col, running);
            }
            if (p_base + 16 < actual_parts)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /**
     * @brief Exact 0-ULP 1024-thread (4 x 256-lane teams = 8 rows simultaneously!) `1.00x`-HBM2
     *        `slc`-only BF16 4-col projection for QSA indexer `qsa_key` & `qsa_query` (H = 2560).
     *
     * Matches `floatingProj4ColsBF16Exact` / `floating_projection_native::row<8>` bit-for-bit!
     */
    __device__ __forceinline__ void floatingProj4Cols8RowsBF161024(
        const void *floating_weights,
        int N_in,
        int col_base,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red,
        int H_in = 2560) noexcept // >= 8192 floats (32 KB)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8); // 0..3 (each owns 2 rows -> 8 rows!)
        const int t256 = tid & 255;                                 // 0..255
        const int N = __builtin_amdgcn_readfirstlane(N_in);
        const int H = __builtin_amdgcn_readfirstlane(H_in);
        const std::uint32_t h_u = static_cast<std::uint32_t>(H);
        const std::uint32_t h2_u = h_u << 1u;
        const int k_steps = __builtin_amdgcn_readfirstlane(H >> 8);
        const auto *w_all = fast_cb::uniformPtr(static_cast<const std::uint16_t *>(floating_weights));
        const std::uint16_t *wc0 = w_all + static_cast<std::size_t>(col_base) * static_cast<std::size_t>(h_u) + static_cast<std::size_t>(t256);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const auto w_rsrc = fast_cb::makeSlcBufferRsrc(w_all);
        const std::uint32_t w_base_b = (static_cast<std::uint32_t>(col_base) * h_u + static_cast<std::uint32_t>(t256)) * 2u;
#endif
        const int slot = tid >> 4; // 0..63 (32 output slots = 4 cols x 8 rows!)
        const int lane = tid & 15; // 0..15

#pragma unroll 1
        for (int r_base = 0; r_base < live_rows; r_base += 8)
        {
            const int r_cnt = __builtin_amdgcn_readfirstlane(
                (live_rows - r_base < 8) ? (live_rows - r_base) : 8);
            const int my_r0 = team4 * 2;
            const bool has_r0 = (my_r0 < r_cnt);
            const bool has_r1 = (my_r0 + 1 < r_cnt);
            const float *x0_base = input + static_cast<std::size_t>(r_base + (has_r0 ? my_r0 : 0)) * static_cast<std::size_t>(h_u) + static_cast<std::size_t>(t256);
            const float *x1_base = input + static_cast<std::size_t>(r_base + (has_r1 ? (my_r0 + 1) : 0)) * static_cast<std::size_t>(h_u) + static_cast<std::size_t>(t256);
            float p0_0 = 0.0f, p1_0 = 0.0f, p2_0 = 0.0f, p3_0 = 0.0f;
            float p0_1 = 0.0f, p1_1 = 0.0f, p2_1 = 0.0f, p3_1 = 0.0f;

            if (has_r0)
            {
#pragma unroll 1
                for (int k_step = 0; k_step < k_steps; ++k_step)
                {
                    const int koff = k_step * 256;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const std::uint32_t kb_off = w_base_b + static_cast<std::uint32_t>(koff) * 2u;
                    const float w0 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadBufSlc16(w_rsrc, kb_off + 0u * h2_u)) << 16u);
                    const float w1 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadBufSlc16(w_rsrc, kb_off + 1u * h2_u)) << 16u);
                    const float w2 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadBufSlc16(w_rsrc, kb_off + 2u * h2_u)) << 16u);
                    const float w3 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadBufSlc16(w_rsrc, kb_off + 3u * h2_u)) << 16u);
#else
                    const float w0 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(wc0 + 0u * static_cast<std::size_t>(h_u) + koff)) << 16u);
                    const float w1 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(wc0 + 1u * static_cast<std::size_t>(h_u) + koff)) << 16u);
                    const float w2 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(wc0 + 2u * static_cast<std::size_t>(h_u) + koff)) << 16u);
                    const float w3 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(wc0 + 3u * static_cast<std::size_t>(h_u) + koff)) << 16u);
#endif
                    const float x0 = __uint_as_float(fast_cb::loadG32<false>(x0_base + koff));
                    p0_0 += x0 * w0; p1_0 += x0 * w1; p2_0 += x0 * w2; p3_0 += x0 * w3;
                    if (has_r1)
                    {
                        const float x1 = __uint_as_float(fast_cb::loadG32<false>(x1_base + koff));
                        p0_1 += x1 * w0; p1_1 += x1 * w1; p2_1 += x1 * w2; p3_1 += x1 * w3;
                    }
                }
                lds_red[(0 * 8 + my_r0) * 256 + t256] = p0_0;
                lds_red[(1 * 8 + my_r0) * 256 + t256] = p1_0;
                lds_red[(2 * 8 + my_r0) * 256 + t256] = p2_0;
                lds_red[(3 * 8 + my_r0) * 256 + t256] = p3_0;
                if (has_r1)
                {
                    lds_red[(0 * 8 + my_r0 + 1) * 256 + t256] = p0_1;
                    lds_red[(1 * 8 + my_r0 + 1) * 256 + t256] = p1_1;
                    lds_red[(2 * 8 + my_r0 + 1) * 256 + t256] = p2_1;
                    lds_red[(3 * 8 + my_r0 + 1) * 256 + t256] = p3_1;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (slot < 32)
            {
                const int out_c = slot >> 3; // 0..3
                const int out_r = slot & 7;  // 0..7
                if (out_r < r_cnt)
                {
                    const int b0 = slot * 256 + lane;
                    float a0 = ((lds_red[b0 + 0] + lds_red[b0 + 128]) + (lds_red[b0 + 64] + lds_red[b0 + 192])) +
                               ((lds_red[b0 + 32] + lds_red[b0 + 160]) + (lds_red[b0 + 96] + lds_red[b0 + 224]));
                    const int b1 = b0 + 16;
                    float a1 = ((lds_red[b1 + 0] + lds_red[b1 + 128]) + (lds_red[b1 + 64] + lds_red[b1 + 192])) +
                               ((lds_red[b1 + 32] + lds_red[b1 + 160]) + (lds_red[b1 + 96] + lds_red[b1 + 224]));
                    float v = a0 + a1;
#pragma unroll
                    for (int stride = 8; stride > 0; stride >>= 1)
                        v += __shfl_down(v, stride, 16);
                    if (lane == 0)
                    {
                        output[static_cast<std::size_t>(r_base + out_r) * static_cast<std::size_t>(N) +
                               static_cast<std::size_t>(col_base + out_c)] = v;
                    }
                }
            }
            if (r_base + 8 < live_rows)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /**
     * @brief 4-team (4 x 256-lane) exact 0-ULP floating projection inside a 1024-thread CTA
     *        for GDN `w_a`/`w_b` and non-BF16 fallback `qsa_key`/`qsa_query`.
     */
    __device__ __forceinline__ void floatingProj4TeamsTask1024(
        const VerifierMatrixOperand &op,
        int row,
        int col,
        bool active,
        const float *input,
        float *output,
        float *team_lds, // 256 floats per team
        int t256) noexcept
    {
        const int K = __builtin_amdgcn_readfirstlane(op.k);
        const int N = __builtin_amdgcn_readfirstlane(op.n);
        const float *x = active ? fast_cb::uniformPtr(input + static_cast<std::size_t>(row) * static_cast<std::size_t>(K)) : input;
        float partial = 0.0f;
        if (active)
        {
            if (op.encoding == WeightEncoding::FP32)
            {
                const float *w = fast_cb::uniformPtr(
                    static_cast<const float *>(op.floating_weights) +
                    static_cast<std::size_t>(col) * static_cast<std::size_t>(K));
                int idx = t256;
                constexpr int kGroup = 8 * 256;
                const int end = K - (K % kGroup);
                for (; idx < end; idx += kGroup)
                {
                    float inputs[8], weights[8];
#pragma unroll
                    for (int p = 0; p < 8; ++p)
                    {
                        inputs[p] = __uint_as_float(fast_cb::loadG32<false>(x + idx + p * 256));
                        weights[p] = __uint_as_float(fast_cb::loadG32<false>(w + idx + p * 256));
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p)
                        partial += inputs[p] * weights[p];
                }
                for (; idx < K; idx += 256)
                    partial += __uint_as_float(fast_cb::loadG32<false>(x + idx)) *
                               __uint_as_float(fast_cb::loadG32<false>(w + idx));
            }
            else
            {
                const auto *w = fast_cb::uniformPtr(
                    static_cast<const std::uint16_t *>(op.floating_weights) +
                    static_cast<std::size_t>(col) * static_cast<std::size_t>(K));
                if (op.encoding == WeightEncoding::FP16 && op.fp16_rne_activation)
                {
                    for (int idx = t256; idx < K; idx += 256)
                    {
                        const std::uint16_t hx = __half_as_ushort(__float2half_rn(x[idx]));
                        partial += exactHalfWiden(hx) * exactHalfWiden(fast_cb::loadG16<false>(w + idx));
                    }
                }
                else if (op.encoding == WeightEncoding::FP16)
                {
                    for (int idx = t256; idx < K; idx += 256)
                        partial += x[idx] * __half2float(__ushort_as_half(fast_cb::loadG16<false>(w + idx)));
                }
                else if (op.encoding == WeightEncoding::BF16)
                {
                    for (int idx = t256; idx < K; idx += 256)
                        partial += x[idx] * __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<false>(w + idx)) << 16u);
                }
            }
        }
        const float val = floating_projection_native::reduce(
            partial, team_lds, static_cast<unsigned>(t256), active);
        if (t256 == 0 && active)
            output[static_cast<std::size_t>(row) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col)] = val;
    }

    /**
     * @brief Quantize L2-hot FP32 `mixed_out` (`<= 80 KB` for `M <= 8, K = 2560`) directly into CTA LDS
     *        `lds_q8` + `lds_meta` via exact 0-ULP `quantizeQuad8LaneExact` (kills `P3c_MixedQ8` + `Bar 5`!).
     */
    __device__ __forceinline__ void stageMixedOutToQ8Lds1024(
        const float *mixed_out,
        int r_cnt,
        int K,
        std::uint8_t *lds_raw,
        std::int8_t *&out_q8,
        float2 *&out_meta) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int quads_per_row = __builtin_amdgcn_readfirstlane(K >> 2);
        const int total_quads = r_cnt * quads_per_row;
        const std::size_t q8_bytes = align64(static_cast<std::size_t>(r_cnt) * static_cast<std::size_t>(K));
        out_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
        out_meta = reinterpret_cast<float2 *>(lds_raw + q8_bytes);
        const auto *src_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(mixed_out));
        for (int q = tid; q < total_quads; q += kThreads1024)
        {
            const uint4 vu = fast_cb::loadG4<false>(src_u4 + q);
            const float4 v4 = make_float4(
                __uint_as_float(vu.x), __uint_as_float(vu.y),
                __uint_as_float(vu.z), __uint_as_float(vu.w));
            quantizeQuad8LaneExact(
                v4, out_q8 + static_cast<std::size_t>(q << 2),
                out_meta, static_cast<std::size_t>(q >> 3), q & 7);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /**
     * @brief Compact L1I-resident `Pipe = 2` Q8_0 K-partition accumulator with coalesced 32-bit
     *        scale loads (`loadBufSlc32`, `aux = 2`) and zero per-row scheduling barriers.
     *
     * Replaces the 5x-unrolled 16-bit-scale Q8_0 loops (cutting ~15 KB of `.text` so `GDNCompact8`
     * and `QSAPreCompact8` fit cleanly inside MI50's 32 KB L1I cache, boosting Q8_0 bandwidth from
     * ~567 GB/s -> 713 GB/s with 0-ULP exact serial-M1 FP32 accumulation order and 0B spills).
     */
    /**
     * @brief Exact 0-ULP 8-row (`r_cnt == 8`) `Q8_0` block accumulator with cross-row LDS ping-pong
     *        prefetch and dual-chain `int32` `v_dot4` ILP (`dlo + dhi` is exact since max `|d| = 516,128`).
     */
    __device__ __forceinline__ void accumQ8Row8Exact(
        int bk,
        int bpr,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        const uint4 &w0,
        const uint4 &w1,
        float wsf,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7) noexcept
    {
        int4 c0 = lds_q8_i4[(0 * bpr + bk) * 2];
        int4 c1 = lds_q8_i4[(0 * bpr + bk) * 2 + 1];
        float cm = lds_meta[0 * bpr + bk].x;
        int4 n0{}, n1{};
        float nm = 0.0f;
        auto step = [&](int next_r, int4 &nx0, int4 &nx1, float &nm_out,
                        const int4 &x0, const int4 &x1, float m, float &acc) __attribute__((always_inline)) {
            if (next_r < 8)
            {
                nx0 = lds_q8_i4[(next_r * bpr + bk) * 2];
                nx1 = lds_q8_i4[(next_r * bpr + bk) * 2 + 1];
                nm_out = lds_meta[next_r * bpr + bk].x;
            }
            int dlo = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
            int dhi = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), 0);
            dlo = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), dhi);
            dlo = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), dhi);
            dlo = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), dlo);
            dhi = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), dhi);
            acc = device_fp32_contract::add(
                acc, device_native_quantised_contract::singleScaleBlock(dlo + dhi, wsf, m));
        };
        step(1, n0, n1, nm, c0, c1, cm, a0); step(2, c0, c1, cm, n0, n1, nm, a1);
        step(3, n0, n1, nm, c0, c1, cm, a2); step(4, c0, c1, cm, n0, n1, nm, a3);
        step(5, n0, n1, nm, c0, c1, cm, a4); step(6, c0, c1, cm, n0, n1, nm, a5);
        step(7, n0, n1, nm, c0, c1, cm, a6); step(8, c0, c1, cm, n0, n1, nm, a7);
    }

    /**
     * @brief Exact 0-ULP 8-row (`r_cnt == 8`) `Q6_K` dual-scale block accumulator with cross-row
     *        LDS ping-pong prefetch (incl. `lds_meta` scale ping-pong to save 6 VGPRs) and
     *        dual-chain `int32` `v_dot4` ILP.
     */
    __device__ __forceinline__ void accumQ6KRow8Exact(
        int bk,
        int bpr,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        std::int32_t w0, std::int32_t w1, std::int32_t w2, std::int32_t w3,
        std::int32_t w4, std::int32_t w5, std::int32_t w6, std::int32_t w7,
        float s_lo,
        float s_hi,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7) noexcept
    {
        int4 c0 = lds_q8_i4[(0 * bpr + bk) * 2];
        int4 c1 = lds_q8_i4[(0 * bpr + bk) * 2 + 1];
        float cm = lds_meta[0 * bpr + bk].x;
        int4 n0{}, n1{};
        float nm = 0.0f;
        auto step = [&](int next_r, int4 &nx0, int4 &nx1, float &nm_out,
                        const int4 &x0, const int4 &x1, float m, float &acc) __attribute__((always_inline)) {
            if (next_r < 8)
            {
                nx0 = lds_q8_i4[(next_r * bpr + bk) * 2];
                nx1 = lds_q8_i4[(next_r * bpr + bk) * 2 + 1];
                nm_out = lds_meta[next_r * bpr + bk].x;
            }
            int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
            int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
            dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
            dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
            dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
            dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
            acc = device_fp32_contract::add(
                acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, m));
        };
        step(1, n0, n1, nm, c0, c1, cm, a0); step(2, c0, c1, cm, n0, n1, nm, a1);
        step(3, n0, n1, nm, c0, c1, cm, a2); step(4, c0, c1, cm, n0, n1, nm, a3);
        step(5, n0, n1, nm, c0, c1, cm, a4); step(6, c0, c1, cm, n0, n1, nm, a5);
        step(7, n0, n1, nm, c0, c1, cm, a6); step(8, c0, c1, cm, n0, n1, nm, a7);
    }

    /**
     * @brief L1I-compact (`#pragma unroll 1`) `Pipe=2` `Q8_0` (`FixedCB == 19`) `slc`-only block loop
     *        (kept identical to `c791e4260` to preserve 36L GDN warm-L2 locality and VGPR scheduling).
     */
    __device__ __forceinline__ void runQ8BlocksCompactPipe2(
        const fast_cb::UniformMatrixPlanes &up,
        int col,
        int b0,
        int b1,
        int bpr,
        int r_cnt,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
        const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
        const bool even_n = (__builtin_amdgcn_readfirstlane(up.n) & 1u) == 0u;
        auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
            w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
            w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
            if (__builtin_expect(even_n, 1))
            {
                const std::uint32_t sw = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu);
            }
            else
            {
                sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
            }
        };
        auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
            const float wsf = __half2float(__ushort_as_half(sv));
            auto doR = [&](int r, float &a) __attribute__((always_inline)) {
                if (r >= r_cnt)
                    return;
                const int idx = r * bpr + bk;
                const int4 x0 = lds_q8_i4[idx * 2];
                const int4 x1 = lds_q8_i4[idx * 2 + 1];
                int d = rocm_integer_contract::signedDot4(x0.x, static_cast<int>(w0.x), 0);
                d = rocm_integer_contract::signedDot4(x0.y, static_cast<int>(w0.y), d);
                d = rocm_integer_contract::signedDot4(x0.z, static_cast<int>(w0.z), d);
                d = rocm_integer_contract::signedDot4(x0.w, static_cast<int>(w0.w), d);
                d = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(w1.x), d);
                d = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(w1.y), d);
                d = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(w1.z), d);
                d = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(w1.w), d);
                a = device_fp32_contract::add(
                    a, device_native_quantised_contract::singleScaleBlock(d, wsf, lds_meta[idx].x));
            };
            doR(0, a0); doR(1, a1); doR(2, a2); doR(3, a3);
            doR(4, a4); doR(5, a5); doR(6, a6); doR(7, a7);
        };
        uint4 w0A{}, w1A{}, w0B{}, w1B{};
        std::uint16_t sA = 0u, sB = 0u;
        ld(b0, w0A, w1A, sA);
#pragma unroll 1
        for (int bk = b0; bk + 1 < b1; ++bk)
        {
            ld(bk + 1, w0B, w1B, sB);
            cs(bk, w0A, w1A, sA);
            w0A = w0B;
            w1A = w1B;
            sA = sB;
        }
        cs(b1 - 1, w0A, w1A, sA);
#else
        (void)up; (void)col; (void)b0; (void)b1; (void)bpr; (void)r_cnt;
        (void)lds_q8_i4; (void)lds_meta;
        (void)a0; (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
#endif
    }

    /**
     * @brief L1I-compact (`#pragma unroll 1`) `Pipe=2` `Q6_K` (`FixedCB == 8`) `slc`-only block loop
     *        with superblock FP16 scale loads (`raw_df0`/`raw_df1`) overlapped with the first block
     *        load `ld(b0)` and dynamic `SbMode = 0` fallback.
     */
    __device__ __forceinline__ void runQ6KBlocksCompactPipe2(
        const fast_cb::UniformMatrixPlanes &up,
        int col,
        int b0,
        int b1,
        int bpr,
        int r_cnt,
        const int4 *lds_q8_i4,
        const float2 *lds_meta,
        float &a0, float &a1, float &a2, float &a3,
        float &a4, float &a5, float &a6, float &a7) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const std::uint32_t col_u = static_cast<std::uint32_t>(col);
        const bool fast_sb =
            __builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8 && up.code_shift == 0u && (up.n & 1u) == 0u, 1);
        if (fast_sb)
        {
            const std::uint32_t sb0 = (static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3u;
            const std::uint32_t sb1 = (static_cast<std::uint32_t>(b1 - 1) + up.sb_phase) >> 3u;
            const bool two_sb = (sb1 != sb0);
            const auto r_wm = fast_cb::makeSlcBufferRsrc(up.mins);
            const std::uint16_t raw_df0 = fast_cb::loadBufL1D16(r_wm, (sb0 * up.n + col_u) << 1u);
            const std::uint16_t raw_df1 = two_sb
                ? fast_cb::loadBufL1D16(r_wm, (sb1 * up.n + col_u) << 1u)
                : 0u;
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
            auto ld = [&](int bk, uint4 &p0, uint2 &p1, std::uint16_t &cw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + col_u;
                const std::uint32_t off = lin * 24u;
                p0 = fast_cb::loadBufSlc4(r_wp, off);
                p1 = fast_cb::loadBufSlc2(r_wp, off + 16u);
                const std::uint32_t sw = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                cw = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                : static_cast<std::uint16_t>(sw & 0xFFFFu);
            };
            uint4 p0A{}, p0B{};
            uint2 p1A{}, p1B{};
            std::uint16_t cA = 0u, cB = 0u;
            ld(b0, p0A, p1A, cA);
            const float df0 = __half2float(__ushort_as_half(raw_df0));
            const float df1 = two_sb ? __half2float(__ushort_as_half(raw_df1)) : df0;
            auto cs = [&](int bk, const uint4 &p0, const uint2 &p1, std::uint16_t cw) __attribute__((always_inline)) {
                const std::int32_t w0 = fast_cb::decodeQ6Word(p0.x, p1.x & 0xFFu);
                const std::int32_t w1 = fast_cb::decodeQ6Word(p0.y, (p1.x >> 8u) & 0xFFu);
                const std::int32_t w2 = fast_cb::decodeQ6Word(p0.z, (p1.x >> 16u) & 0xFFu);
                const std::int32_t w3 = fast_cb::decodeQ6Word(p0.w, (p1.x >> 24u) & 0xFFu);
                const std::int32_t w4 = fast_cb::decodeQ6Word(p0.x >> 4u, p1.y & 0xFFu);
                const std::int32_t w5 = fast_cb::decodeQ6Word(p0.y >> 4u, (p1.y >> 8u) & 0xFFu);
                const std::int32_t w6 = fast_cb::decodeQ6Word(p0.z >> 4u, (p1.y >> 16u) & 0xFFu);
                const std::int32_t w7 = fast_cb::decodeQ6Word(p0.w >> 4u, (p1.y >> 24u) & 0xFFu);
                const float df = (((static_cast<std::uint32_t>(bk) + up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                const float s_lo = device_fp32_contract::multiply(
                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                const float s_hi = device_fp32_contract::multiply(
                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                auto doR = [&](int r, float &a) __attribute__((always_inline)) {
                    if (r >= r_cnt)
                        return;
                    const int idx = r * bpr + bk;
                    const int4 x0 = lds_q8_i4[idx * 2];
                    const int4 x1 = lds_q8_i4[idx * 2 + 1];
                    int dlo = rocm_integer_contract::signedDot4(x0.x, w0, 0);
                    dlo = rocm_integer_contract::signedDot4(x0.y, w1, dlo);
                    dlo = rocm_integer_contract::signedDot4(x0.z, w2, dlo);
                    dlo = rocm_integer_contract::signedDot4(x0.w, w3, dlo);
                    int dhi = rocm_integer_contract::signedDot4(x1.x, w4, 0);
                    dhi = rocm_integer_contract::signedDot4(x1.y, w5, dhi);
                    dhi = rocm_integer_contract::signedDot4(x1.z, w6, dhi);
                    dhi = rocm_integer_contract::signedDot4(x1.w, w7, dhi);
                    a = device_fp32_contract::add(
                        a, device_native_quantised_contract::dualScaleBlock(
                               dlo, dhi, s_lo, s_hi, lds_meta[idx].x));
                };
                doR(0, a0); doR(1, a1); doR(2, a2); doR(3, a3);
                doR(4, a4); doR(5, a5); doR(6, a6); doR(7, a7);
            };
#pragma unroll 1
            for (int bk = b0; bk + 1 < b1; ++bk)
            {
                ld(bk + 1, p0B, p1B, cB);
                cs(bk, p0A, p1A, cA);
                p0A = p0B;
                p1A = p1B;
                cA = cB;
            }
            cs(b1 - 1, p0A, p1A, cA);
        }
        else
        {
            const NativeEmbeddingIQTables empty_iq{};
            rocm_q8_residual::NativeDecoder dec(empty_iq);
            const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
            for (int bk = b0; bk < b1; ++bk)
            {
                const auto raw = fast_cb::prefetchFastBlock<8, true, 0>(up, static_cast<std::uint32_t>(bk), col_u);
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + col_u;
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                fast_cb::decodeFastBlock<8, 0>(raw, up, lin, dec, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(bk), dummy);
                auto doR = [&](int r, float &a) __attribute__((always_inline)) {
                    if (r >= r_cnt)
                        return;
                    const int idx = r * bpr + bk;
                    a = fast_cb::accumulateFastBlockSingleRow<8>(
                        a, w, s_lo, s_hi, lds_q8_i4[idx * 2], lds_q8_i4[idx * 2 + 1], lds_meta[idx]);
                };
                doR(0, a0); doR(1, a1); doR(2, a2); doR(3, a3);
                doR(4, a4); doR(5, a5); doR(6, a6); doR(7, a7);
            }
        }
#else
        (void)up; (void)col; (void)b0; (void)b1; (void)bpr; (void)r_cnt;
        (void)lds_q8_i4; (void)lds_meta;
        (void)a0; (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
#endif
    }

    /**
     * @brief Single-pass 16-wave (`1x16w`, `<= 64` cols/CTA) zero-spill dense projection for `M <= 8`,
     *        `actual_parts <= 16` (e.g. `GDN P7_Out` & `QSA Wo`: `42..43` cols/CTA in ONE pass!).
     */
    template <int FixedCB, typename StoreFn>
    __device__ __forceinline__ void denseQuantisedProj1x16Compact8(
        const fast_cb::UniformMatrixPlanes &up,
        int k_partitions,
        int col_base_in,
        int chunk_n_in, // <= 64
        int r_cnt_in,   // 1..8
        int k_dim_in,
        const std::int8_t *lds_q8,
        const float2 *lds_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold, // >= 32 KB (8 * 16 * 64 * 4)
        StoreFn store_fn) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        static_assert(fast_cb::kHasFastPath<FixedCB>, "denseQuantisedProj1x16Compact8 requires fast codebook");
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15
        const int lane = tid & 63;
        const int col_base = __builtin_amdgcn_readfirstlane(col_base_in);
        const int chunk_n = __builtin_amdgcn_readfirstlane(chunk_n_in);
        const int r_cnt = __builtin_amdgcn_readfirstlane(r_cnt_in);
        const int k_dim = __builtin_amdgcn_readfirstlane(k_dim_in);
        const int bpr = __builtin_amdgcn_readfirstlane(k_dim >> 5);
        const int kb = __builtin_amdgcn_readfirstlane(
            (k_partitions > 0) ? ((k_partitions > bpr) ? bpr : k_partitions) : 1);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);
        const int col = col_base + lane;
        const bool col_valid = (lane < chunk_n);
        const int b0 = __builtin_amdgcn_readfirstlane(wave * bpp);
        const int b1 = __builtin_amdgcn_readfirstlane((b0 + bpp < bpr) ? (b0 + bpp) : bpr);

        if constexpr (FixedCB == 19 || FixedCB == 8)
        {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
            if (col_valid && wave < actual_parts && b0 < b1)
            {
                if constexpr (FixedCB == 19)
                {
                    // Wave-uniform 3-block canonical M=8 fast path (36L GDN Phase 7: 2560x1536 Q8_0,
                    // pure SLC aux=2 on both payload & scales to preserve warm L2 across 36L!).
                    if (__builtin_expect(r_cnt == 8 && bpr == 48 && (b1 - b0) == 3 && ((up.n & 1u) == 0u), 1))
                    {
                        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                        const std::uint32_t n_u = __builtin_amdgcn_readfirstlane(up.n);
                        const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                        const bool odd = (col_u & 1u) != 0u;
                        auto ld3 = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &sw) __attribute__((always_inline)) {
                            const std::uint32_t ro = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(bk)) * n_u;
                            const auto a = __builtin_bit_cast(
                                u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>(col_u << 5u), static_cast<int>(ro << 5u), 2));
                            const auto b = __builtin_bit_cast(
                                u32x4, __builtin_amdgcn_raw_buffer_load_b128(r_wp, static_cast<int>((col_u << 5u) | 16u), static_cast<int>(ro << 5u), 2));
                            w0 = make_uint4(a[0], a[1], a[2], a[3]);
                            w1 = make_uint4(b[0], b[1], b[2], b[3]);
                            sw = static_cast<std::uint32_t>(
                                __builtin_amdgcn_raw_buffer_load_b32(r_ws, static_cast<int>((col_u & ~1u) << 1u), static_cast<int>(ro << 1u), 2));
                        };
                        auto dsc = [&](std::uint32_t sw) __attribute__((always_inline)) -> float {
                            return __half2float(__ushort_as_half(
                                odd ? static_cast<std::uint16_t>(sw >> 16u) : static_cast<std::uint16_t>(sw & 0xFFFFu)));
                        };
                        uint4 w0A{}, w1A{}, w0B{}, w1B{};
                        std::uint32_t sA = 0u, sB = 0u;
                        ld3(b0, w0A, w1A, sA);
                        ld3(b0 + 1, w0B, w1B, sB);
                        accumQ8Row8Exact(b0, 48, lds_q8_i4, lds_meta, w0A, w1A, dsc(sA),
                                         acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                        ld3(b0 + 2, w0A, w1A, sA);
                        accumQ8Row8Exact(b0 + 1, 48, lds_q8_i4, lds_meta, w0B, w1B, dsc(sB),
                                         acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                        accumQ8Row8Exact(b0 + 2, 48, lds_q8_i4, lds_meta, w0A, w1A, dsc(sA),
                                         acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                    }
                    else
                    {
                        runQ8BlocksCompactPipe2(
                            up, col, b0, b1, bpr, r_cnt, lds_q8_i4, lds_meta,
                            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                    }
                }
                else
                {
                    runQ6KBlocksCompactPipe2(
                        up, col, b0, b1, bpr, r_cnt, lds_q8_i4, lds_meta,
                        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                }
            }
            if (col_valid && wave < actual_parts)
            {
                float *dst = lds_fold + wave * 64 + lane;
                if (0 < r_cnt) dst[0 * 1024] = acc0;
                if (1 < r_cnt) dst[1 * 1024] = acc1;
                if (2 < r_cnt) dst[2 * 1024] = acc2;
                if (3 < r_cnt) dst[3 * 1024] = acc3;
                if (4 < r_cnt) dst[4 * 1024] = acc4;
                if (5 < r_cnt) dst[5 * 1024] = acc5;
                if (6 < r_cnt) dst[6 * 1024] = acc6;
                if (7 < r_cnt) dst[7 * 1024] = acc7;
            }
        }
        else
        {
            float acc[8] = {};
            if (col_valid && wave < actual_parts && b0 < b1)
            {
                auto accumDecoded = [&]<int SbMode>(int bk, const fast_cb::FastBlockRaw<FixedCB> &raw, fast_cb::HoistedSuperblock hsb) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    fast_cb::decodeFastBlock<FixedCB, SbMode>(
                        raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi,
                        static_cast<std::uint32_t>(bk), hsb);
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        if (r < r_cnt)
                        {
                            const int lidx = r * bpr + bk;
                            acc[r] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                acc[r], w, s_lo, s_hi,
                                lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                        }
                    }
                };
                if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                {
                    if (__builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                            static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            accumDecoded.template operator()<2>(
                                b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), hsb);
                    }
                    else
                    {
                        const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            accumDecoded.template operator()<-1>(
                                b, fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), dummy);
                    }
                }
                else
                {
                    const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                        accumDecoded.template operator()<0>(
                            b, fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), dummy);
                }
            }
            if (col_valid && wave < actual_parts)
            {
#pragma unroll
                for (int r = 0; r < 8; ++r)
                {
                    if (r < r_cnt)
                        lds_fold[(r * 16 + wave) * 64 + lane] = acc[r];
                }
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const int out_r = tid >> 6;
        const int out_lc = tid & 63;
        if (out_r < r_cnt && out_lc < chunk_n)
        {
            const float *fp = lds_fold + out_r * 1024 + out_lc;
            float sum = 0.0f;
            int pi = 0;
            for (; pi + 4 <= actual_parts; pi += 4)
            {
                float v0 = fp[(pi + 0) * 64], v1 = fp[(pi + 1) * 64];
                float v2 = fp[(pi + 2) * 64], v3 = fp[(pi + 3) * 64];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                sum = device_fp32_contract::add(sum, v0);
                sum = device_fp32_contract::add(sum, v1);
                sum = device_fp32_contract::add(sum, v2);
                sum = device_fp32_contract::add(sum, v3);
            }
            for (; pi < actual_parts; ++pi)
                sum = device_fp32_contract::add(sum, fp[pi * 64]);
            store_fn(out_r, col_base + out_lc, sum);
        }
#else
        (void)up; (void)k_partitions; (void)col_base_in; (void)chunk_n_in; (void)r_cnt_in;
        (void)k_dim_in; (void)lds_q8; (void)lds_meta; (void)decoder; (void)lds_fold; (void)store_fn;
        __builtin_trap();
#endif
    }

    /**
     * @brief Single-pass dual-group (`2x8w` = `120` groups across `60` CUs, `<= 64` cols/group,
     *        ZERO seam crossing on `4096 = 2560+1536` GDN and `4096 = 3072+512+512` QSA!) dense
     *        projection for `M <= 8`, `actual_parts <= 16`.
     *
     * Each CTA splits its 16 waves into two independent 8-wave groups (`grp = 0, 1`):
     *   - Both groups execute in parallel over 2 K-rounds (`pbase = 0, 8`), preserving exact
     *     ascending serial-M1 K-partition fold order (`0..15`).
     *   - Uses 2-row batched LDS reads (`0B` spills, `~48 VGPR`, `~23–25 us` on `4096x2560` Q8_0!).
     *   - Fits `lds_fold` (`2 * 8 * 8 * 44 * 4 = 22.5 KB` for `chunk_n <= 44`) cleanly inside the
     *     34.8 KB fold bank above `kDense1024FoldOffBytes`.
     */
    template <int FixedCB, typename StoreFn>
    __device__ __forceinline__ void denseQuantisedProj2x8Compact8(
        const fast_cb::UniformMatrixPlanes &up,
        int k_partitions,
        int col_base_in,
        int chunk_n_in, // <= 44 (<= 35 for 4096 / 120!)
        int r_cnt_in,   // 1..8
        int k_dim_in,
        const std::int8_t *lds_q8,
        const float2 *lds_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold, // >= 22.5 KB (2 * 8 * 8 * 44 * 4)
        StoreFn store_fn) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        static_assert(fast_cb::kHasFastPath<FixedCB>, "denseQuantisedProj2x8Compact8 requires fast codebook");
        constexpr int kFoldStride = 44; // supports chunk_n <= 44 (2 * 8 * 8 * 44 * 4 = 22,528 B <= 34,816 B!)
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int grp = __builtin_amdgcn_readfirstlane(wave >> 3); // 0..1
        const int gw = __builtin_amdgcn_readfirstlane(wave & 7);   // 0..7
        const int lane = tid & 63;
        const int col_base = __builtin_amdgcn_readfirstlane(col_base_in);
        const int chunk_n = __builtin_amdgcn_readfirstlane(chunk_n_in);
        const int r_cnt = __builtin_amdgcn_readfirstlane(r_cnt_in);
        const int k_dim = __builtin_amdgcn_readfirstlane(k_dim_in);
        const int bpr = __builtin_amdgcn_readfirstlane(k_dim >> 5);
        const int kb = __builtin_amdgcn_readfirstlane(
            (k_partitions > 0) ? ((k_partitions > bpr) ? bpr : k_partitions) : 1);
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);
        const int col = col_base + lane;
        const bool col_valid = (lane < chunk_n);
        const int gtid = tid & 511;
        const int out_r = gtid >> 6;  // 0..7
        const int out_lc = gtid & 63; // 0..63

        // Note: both groups in a CTA may have different `actual_parts` if they straddle matrices
        // (only CTA 37 on GDN or CTA 45 on QSA), so synchronize across `max_parts = 16` uniformly!
        float running = 0.0f;
#pragma unroll 1
        for (int pbase = 0; pbase < 16; pbase += 8)
        {
            const int p = pbase + gw;
            const int b0 = __builtin_amdgcn_readfirstlane(p * bpp);
            const int b1 = __builtin_amdgcn_readfirstlane((b0 + bpp < bpr) ? (b0 + bpp) : bpr);
            const int p_chunk = __builtin_amdgcn_readfirstlane(
                (actual_parts <= pbase) ? 0 : (((actual_parts - pbase) < 8) ? (actual_parts - pbase) : 8));

            if constexpr (FixedCB == 19)
            {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
                if (col_valid && p < actual_parts && b0 < b1)
                {
                    runQ8BlocksCompactPipe2(
                        up, col, b0, b1, bpr, r_cnt, lds_q8_i4, lds_meta,
                        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                }
                if (col_valid && p < actual_parts)
                {
                    float *dst = lds_fold + (grp * 8 * 8 + gw) * kFoldStride + lane;
                    if (0 < r_cnt) dst[0 * 8 * kFoldStride] = acc0;
                    if (1 < r_cnt) dst[1 * 8 * kFoldStride] = acc1;
                    if (2 < r_cnt) dst[2 * 8 * kFoldStride] = acc2;
                    if (3 < r_cnt) dst[3 * 8 * kFoldStride] = acc3;
                    if (4 < r_cnt) dst[4 * 8 * kFoldStride] = acc4;
                    if (5 < r_cnt) dst[5 * 8 * kFoldStride] = acc5;
                    if (6 < r_cnt) dst[6 * 8 * kFoldStride] = acc6;
                    if (7 < r_cnt) dst[7 * 8 * kFoldStride] = acc7;
                }
            }
            else
            {
                float acc[8] = {};
                if (col_valid && p < actual_parts && b0 < b1)
                {
                    auto accumDecoded = [&]<int SbMode>(int bk, const fast_cb::FastBlockRaw<FixedCB> &raw, fast_cb::HoistedSuperblock hsb) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        fast_cb::decodeFastBlock<FixedCB, SbMode>(
                            raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi,
                            static_cast<std::uint32_t>(bk), hsb);
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                        {
                            if (r < r_cnt)
                            {
                                const int lidx = r * bpr + bk;
                                acc[r] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                    acc[r], w, s_lo, s_hi,
                                    lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                            }
                        }
                    };
                    if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                    {
                        if (__builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8, 1))
                        {
                            const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                                static_cast<std::uint32_t>(col));
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                                accumDecoded.template operator()<2>(
                                    b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), hsb);
                        }
                        else
                        {
                            const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                                accumDecoded.template operator()<-1>(
                                    b, fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), dummy);
                        }
                    }
                    else
                    {
                        const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            accumDecoded.template operator()<0>(
                                b, fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)), dummy);
                    }
                }
                if (col_valid && p < actual_parts)
                {
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        if (r < r_cnt)
                            lds_fold[((grp * 8 + r) * 8 + gw) * kFoldStride + lane] = acc[r];
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (out_r < r_cnt && out_lc < chunk_n)
            {
                const float *fp = lds_fold + (grp * 8 + out_r) * 8 * kFoldStride + out_lc;
                float sum = running;
                int pi = 0;
                for (; pi + 4 <= p_chunk; pi += 4)
                {
                    float v0 = fp[(pi + 0) * kFoldStride], v1 = fp[(pi + 1) * kFoldStride];
                    float v2 = fp[(pi + 2) * kFoldStride], v3 = fp[(pi + 3) * kFoldStride];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    sum = device_fp32_contract::add(sum, v0);
                    sum = device_fp32_contract::add(sum, v1);
                    sum = device_fp32_contract::add(sum, v2);
                    sum = device_fp32_contract::add(sum, v3);
                }
                for (; pi < p_chunk; ++pi)
                    sum = device_fp32_contract::add(sum, fp[pi * kFoldStride]);
                running = sum;
                if (pbase + 8 >= 16)
                    store_fn(out_r, col_base + out_lc, running);
            }
            if (pbase + 8 < 16)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
#else
        (void)up; (void)k_partitions; (void)col_base_in; (void)chunk_n_in; (void)r_cnt_in;
        (void)k_dim_in; (void)lds_q8; (void)lds_meta; (void)decoder; (void)lds_fold; (void)store_fn;
        __builtin_trap();
#endif
    }

    /**
     * @brief 100%-64-lane-full `1x16w` Q8_0 Pass-1 + `2`-wave-packed Pass-2 projection for
     *        canonical `N_total = 4096, K = 2560, kp = 16, live <= 8` (`GDN QKV+Z` & `QSA Q+K+V`).
     *
     * Pass 1 computes 3,840 cols (`60` CTAs x `64/64` full lanes, `16` K-parts/CTA = 1 pass, zero
     * matrix seam crossings); Pass 2 packs the remaining `256` cols (`4..5` cols/CTA x `16` K-parts)
     * into `<= 2` waves on `tail_up` (all `256` cols lie strictly inside the final matrix!).
     * Proven `25.20 -> 20.77 us` (`-4.43 us x 48 = -213 us/step`), 0-ULP bit-exact, `0B` spills.
     */
    template <int FixedCB, typename Pass1StoreFn, typename Pass2StoreFn>
    __device__ __forceinline__ void denseQuantisedProj1x16Full64Pack2w(
        const fast_cb::UniformMatrixPlanes &p1_up,
        int p1_col_base,
        Pass1StoreFn p1_store,
        const fast_cb::UniformMatrixPlanes &p2_up,
        int p2_col_base,
        int p2_rem_n,
        Pass2StoreFn p2_store,
        int live,
        const std::int8_t *lds_q8,
        const float2 *lds_meta,
        float *lds_fold) noexcept
    {
        static_assert(FixedCB == 19 || FixedCB == 8, "denseQuantisedProj1x16Full64Pack2w supports Q8_0 (19) and Q6_K (8)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int bpr = 80;
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);

        // Pass 1: 60 CTAs x 64/64 FULL LANES = 3,840 cols in ONE 16-wave compact Pipe=2 pass (S32 scales)!
        {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            const int b0 = wave * 5;
            if constexpr (FixedCB == 19)
            {
                runQ8BlocksCompactPipe2(
                    p1_up, p1_col_base + lane, b0, b0 + 5, bpr, live, lds_q8_i4, lds_meta,
                    a0, a1, a2, a3, a4, a5, a6, a7);
            }
            else
            {
                runQ6KBlocksCompactPipe2(
                    p1_up, p1_col_base + lane, b0, b0 + 5, bpr, live, lds_q8_i4, lds_meta,
                    a0, a1, a2, a3, a4, a5, a6, a7);
            }
            float *dst = lds_fold + wave * 64 + lane;
            if (0 < live) dst[0 * 1024] = a0;
            if (1 < live) dst[1 * 1024] = a1;
            if (2 < live) dst[2 * 1024] = a2;
            if (3 < live) dst[3 * 1024] = a3;
            if (4 < live) dst[4 * 1024] = a4;
            if (5 < live) dst[5 * 1024] = a5;
            if (6 < live) dst[6 * 1024] = a6;
            if (7 < live) dst[7 * 1024] = a7;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int out_r = tid >> 6;
            const int out_lc = tid & 63;
            if (out_r < live)
            {
                const float *fp = lds_fold + out_r * 1024 + out_lc;
                float sum = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float v0 = fp[(pi + 0) * 64], v1 = fp[(pi + 1) * 64];
                    float v2 = fp[(pi + 2) * 64], v3 = fp[(pi + 3) * 64];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    sum = device_fp32_contract::add(sum, v0);
                    sum = device_fp32_contract::add(sum, v1);
                    sum = device_fp32_contract::add(sum, v2);
                    sum = device_fp32_contract::add(sum, v3);
                }
                p1_store(out_r, p1_col_base + out_lc, sum);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // Pass 2: Coalesced 4-col-contiguous remainder (`256` cols = `4..5` cols/CTA x `16` K-parts -> <= 2 waves)!
        // Wave 0 puts 4 contiguous cols in `lane & 3` (128B coalesced bursts!), wave 1 handles optional 5th col!
        {
            const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
            const int tc0 = __builtin_amdgcn_readfirstlane(p2_col_base + (bid * p2_rem_n) / gdim);
            const int tc1 = __builtin_amdgcn_readfirstlane(p2_col_base + ((bid + 1) * p2_rem_n) / gdim);
            const int tnc = tc1 - tc0;
            const bool active_w0 = (wave == 0 && (lane & 3) < tnc);
            const bool active_w1 = (wave == 1 && tnc > 4 && lane < (tnc - 4) * 16);
            if (active_w0 || active_w1)
            {
                const int p = (wave == 0) ? (lane >> 2) : (lane & 15);
                const int cl = (wave == 0) ? (lane & 3) : (4 + (lane >> 4));
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                if constexpr (FixedCB == 19)
                {
                    runQ8BlocksCompactPipe2(
                        p2_up, tc0 + cl, p * 5, p * 5 + 5, bpr, live, lds_q8_i4, lds_meta,
                        a0, a1, a2, a3, a4, a5, a6, a7);
                }
                else
                {
                    runQ6KBlocksCompactPipe2(
                        p2_up, tc0 + cl, p * 5, p * 5 + 5, bpr, live, lds_q8_i4, lds_meta,
                        a0, a1, a2, a3, a4, a5, a6, a7);
                }
                float *dst = lds_fold + p * 8 + cl;
                if (0 < live) dst[0 * 128] = a0;
                if (1 < live) dst[1 * 128] = a1;
                if (2 < live) dst[2 * 128] = a2;
                if (3 < live) dst[3 * 128] = a3;
                if (4 < live) dst[4 * 128] = a4;
                if (5 < live) dst[5 * 128] = a5;
                if (6 < live) dst[6 * 128] = a6;
                if (7 < live) dst[7 * 128] = a7;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < live * tnc)
            {
                const int rr = tid / tnc;
                const int cl = tid - rr * tnc;
                const float *fp = lds_fold + rr * 128 + cl;
                float sum = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float v0 = fp[(pi + 0) * 8], v1 = fp[(pi + 1) * 8];
                    float v2 = fp[(pi + 2) * 8], v3 = fp[(pi + 3) * 8];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    sum = device_fp32_contract::add(sum, v0);
                    sum = device_fp32_contract::add(sum, v1);
                    sum = device_fp32_contract::add(sum, v2);
                    sum = device_fp32_contract::add(sum, v3);
                }
                p2_store(rr, tc0 + cl, sum);
            }
        }
#else
        (void)p1_up; (void)p1_col_base; (void)p1_store; (void)p2_up; (void)p2_col_base;
        (void)p2_rem_n; (void)p2_store; (void)live; (void)lds_q8; (void)lds_meta; (void)lds_fold;
        __builtin_trap();
#endif
    }

    template <typename Pass1StoreFn, typename Pass2StoreFn>
    __device__ __forceinline__ void denseQuantisedProj1x16Full64Pack2wQ8(
        const fast_cb::UniformMatrixPlanes &p1_up,
        int p1_col_base,
        Pass1StoreFn p1_store,
        const fast_cb::UniformMatrixPlanes &p2_up,
        int p2_col_base,
        int p2_rem_n,
        Pass2StoreFn p2_store,
        int live,
        const std::int8_t *lds_q8,
        const float2 *lds_meta,
        float *lds_fold) noexcept
    {
        denseQuantisedProj1x16Full64Pack2w<19>(
            p1_up, p1_col_base, p1_store, p2_up, p2_col_base, p2_rem_n, p2_store,
            live, lds_q8, lds_meta, lds_fold);
    }

    /** @brief L1I-compact single-pass BF16 4-col projection for QSA indexer (`live <= 8`, `H in {2560, 2048}`). */
    template <int H = 2560>
    __device__ __forceinline__ void floatingProj4Cols8RowsBF16Compact8(
        const void *floating_weights,
        int N_in,
        int col_base,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red,
        float *retain_output = nullptr,
        int num_cols = 4) noexcept
    {
        static_assert(H == 2560 || H == 2048, "floatingProj4Cols8RowsBF16Compact8 supports H=2560 or H=2048");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kSteps = H / 256;
        constexpr std::uint32_t kColBytes = static_cast<std::uint32_t>(H) * 2u;
        const int tid = static_cast<int>(threadIdx.x);
        const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
        const int t256 = tid & 255;
        const int N = __builtin_amdgcn_readfirstlane(N_in);
        const auto *w_all = fast_cb::uniformPtr(static_cast<const std::uint16_t *>(floating_weights));
        const auto w_rsrc = fast_cb::makeSlcBufferRsrc(w_all);
        const std::uint32_t w_base_b = (static_cast<std::uint32_t>(col_base) * static_cast<std::uint32_t>(H) + static_cast<std::uint32_t>(t256)) * 2u;
        const int slot = tid >> 4;
        const int lane = tid & 15;
        const int my_r0 = team4 * 2;
        const bool has_r0 = (my_r0 < live_rows);
        const bool has_r1 = (my_r0 + 1 < live_rows);
        const float *x0_base = input + static_cast<std::size_t>(has_r0 ? my_r0 : 0) * static_cast<std::size_t>(H) + static_cast<std::size_t>(t256);
        const bool has4 = (num_cols >= 5);
        const float *x1_base = input + static_cast<std::size_t>(has_r1 ? (my_r0 + 1) : 0) * static_cast<std::size_t>(H) + static_cast<std::size_t>(t256);
        float p0_0 = 0.0f, p1_0 = 0.0f, p2_0 = 0.0f, p3_0 = 0.0f, p4_0 = 0.0f;
        float p0_1 = 0.0f, p1_1 = 0.0f, p2_1 = 0.0f, p3_1 = 0.0f, p4_1 = 0.0f;
        if (has_r0)
        {
            // L2-cached `aux = 0` (`loadBufL1D16`) across all 4 teams sharing identical weights
            // + 2-in-flight Ping-Pong A/B (`22.16 -> 16.50 us`, `-5.66 us x 12 = -68 us/step`, 0-ULP)!
            auto ldStep = [&](int k_step, std::uint16_t &u0, std::uint16_t &u1,
                              std::uint16_t &u2, std::uint16_t &u3, std::uint16_t &u4,
                              float &x0, float &x1) __attribute__((always_inline)) {
                const int koff = k_step * 256;
                const std::uint32_t kb_off = w_base_b + static_cast<std::uint32_t>(koff) * 2u;
                u0 = fast_cb::loadBufL1D16(w_rsrc, kb_off + 0u * kColBytes);
                u1 = fast_cb::loadBufL1D16(w_rsrc, kb_off + 1u * kColBytes);
                u2 = fast_cb::loadBufL1D16(w_rsrc, kb_off + 2u * kColBytes);
                u3 = fast_cb::loadBufL1D16(w_rsrc, kb_off + 3u * kColBytes);
                u4 = has4 ? fast_cb::loadBufL1D16(w_rsrc, kb_off + 4u * kColBytes) : 0u;
                x0 = __uint_as_float(fast_cb::loadG32<false>(x0_base + koff));
                x1 = has_r1 ? __uint_as_float(fast_cb::loadG32<false>(x1_base + koff)) : 0.0f;
            };
            auto csStep = [&](std::uint16_t u0, std::uint16_t u1, std::uint16_t u2,
                              std::uint16_t u3, std::uint16_t u4,
                              float x0, float x1) __attribute__((always_inline)) {
                const float w0 = __uint_as_float(static_cast<std::uint32_t>(u0) << 16u);
                const float w1 = __uint_as_float(static_cast<std::uint32_t>(u1) << 16u);
                const float w2 = __uint_as_float(static_cast<std::uint32_t>(u2) << 16u);
                const float w3 = __uint_as_float(static_cast<std::uint32_t>(u3) << 16u);
                const float w4 = __uint_as_float(static_cast<std::uint32_t>(u4) << 16u);
                p0_0 += x0 * w0; p1_0 += x0 * w1; p2_0 += x0 * w2; p3_0 += x0 * w3;
                if (has4) p4_0 += x0 * w4;
                if (has_r1)
                {
                    p0_1 += x1 * w0; p1_1 += x1 * w1; p2_1 += x1 * w2; p3_1 += x1 * w3;
                    if (has4) p4_1 += x1 * w4;
                }
            };
            std::uint16_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u;
            std::uint16_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u;
            float xa0 = 0.0f, xa1 = 0.0f, xb0 = 0.0f, xb1 = 0.0f;
            ldStep(0, a0, a1, a2, a3, a4, xa0, xa1);
            ldStep(1, b0, b1, b2, b3, b4, xb0, xb1);
#pragma unroll 1
            for (int k_step = 0; k_step < (kSteps - 2); k_step += 2)
            {
                csStep(a0, a1, a2, a3, a4, xa0, xa1);
                ldStep(k_step + 2, a0, a1, a2, a3, a4, xa0, xa1);
                csStep(b0, b1, b2, b3, b4, xb0, xb1);
                ldStep(k_step + 3, b0, b1, b2, b3, b4, xb0, xb1);
            }
            csStep(a0, a1, a2, a3, a4, xa0, xa1);
            csStep(b0, b1, b2, b3, b4, xb0, xb1);
            lds_red[(0 * 8 + my_r0) * 256 + t256] = p0_0;
            lds_red[(1 * 8 + my_r0) * 256 + t256] = p1_0;
            lds_red[(2 * 8 + my_r0) * 256 + t256] = p2_0;
            lds_red[(3 * 8 + my_r0) * 256 + t256] = p3_0;
            if (has4) lds_red[(4 * 8 + my_r0) * 256 + t256] = p4_0;
            if (has_r1)
            {
                lds_red[(0 * 8 + my_r0 + 1) * 256 + t256] = p0_1;
                lds_red[(1 * 8 + my_r0 + 1) * 256 + t256] = p1_1;
                lds_red[(2 * 8 + my_r0 + 1) * 256 + t256] = p2_1;
                lds_red[(3 * 8 + my_r0 + 1) * 256 + t256] = p3_1;
                if (has4) lds_red[(4 * 8 + my_r0 + 1) * 256 + t256] = p4_1;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (slot < num_cols * 8)
        {
            const int out_c = slot >> 3;
            const int out_r = slot & 7;
            if (out_r < live_rows)
            {
                const int b0 = slot * 256 + lane;
                float a0 = ((lds_red[b0 + 0] + lds_red[b0 + 128]) + (lds_red[b0 + 64] + lds_red[b0 + 192])) +
                           ((lds_red[b0 + 32] + lds_red[b0 + 160]) + (lds_red[b0 + 96] + lds_red[b0 + 224]));
                const int b1 = b0 + 16;
                float a1 = ((lds_red[b1 + 0] + lds_red[b1 + 128]) + (lds_red[b1 + 64] + lds_red[b1 + 192])) +
                           ((lds_red[b1 + 32] + lds_red[b1 + 160]) + (lds_red[b1 + 96] + lds_red[b1 + 224]));
                float v = a0 + a1;
#pragma unroll
                for (int stride = 8; stride > 0; stride >>= 1)
                    v += __shfl_down(v, stride, 16);
                if (lane == 0)
                {
                    const std::size_t out_idx =
                        static_cast<std::size_t>(out_r) * static_cast<std::size_t>(N) +
                        static_cast<std::size_t>(col_base + out_c);
                    output[out_idx] = v;
                    if (retain_output)
                        retain_output[out_idx] = v;
                }
            }
        }
#else
        (void)floating_weights; (void)N_in; (void)col_base; (void)live_rows;
        (void)input; (void)output; (void)lds_red; (void)retain_output; (void)num_cols;
        __builtin_trap();
#endif
    }

#endif // defined(__HIPCC__)
} // namespace llaminar2::rocm::grouped_verifier
