/**
 * @file ROCmRetainedPrefillPLE.hip.inc
 * @brief Persistent cooperative ROCm Layer-1 PLE Prefill megakernel body.
 *
 * Included ONLY by ROCmRetainedPrefillQSAShardQ8.hip (Q8_0 + BF16/FP16 fast paths),
 * ROCmRetainedPrefillQSAShardQ4.hip (IQ4_NL fast path), and
 * ROCmRetainedPrefillQSAShardGen.hip (universal all-19-codebook + floating path),
 * reusing `PrefillQSAShared`, `phaseQ8GemmDispatch`, `phaseGeneralQuantisedGemm`,
 * `phaseFloatingGemm64x64`, `quantizeFloat4Group8`, and `prefillGridSync`.
 *
 * Eliminates padded bucket rows (`C - live_rows`), deduplicates identical 16-tuple
 * n-gram rows (`live_rows - U`) with exact collision verification (0 differing FP32 bits),
 * shares a single Q8 embedding quantization across `W_key` and `W_value`, and fuses
 * `key_norm`, `query_norm`, `gate`, `conv_norm`, and `convolution` inside one resident launch.
 */
#pragma once

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/rocm/ops/ROCmSwiGLUDecodeEquivalentMath.h"

namespace llaminar2::rocm::retained_prefill_qsa
{
namespace
{
    __device__ __forceinline__ std::uint64_t pleSplitMix64(std::uint64_t x) noexcept
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31u);
    }

    __device__ __forceinline__ float pleSigmoid(float v) noexcept
    {
        return 1.0f / (1.0f + expf(-v));
    }

    /**
     * @brief Exact serial-M1 partition-equivalent 64x64 Q8_0 GEMM for Layer-1 PLE.
     *
     * Mirrors `native_quantised_q8_direct_64x64_b1_mb3_kernel` bit-for-bit:
     *   - Exact `device_native_quantised_contract::singleScaleBlock(dot, bf, af)`
     *     (non-FMA `multiply(multiply(af, bf), float(dot))` + `__fadd_rn` into `part_acc`),
     *   - Exact left-associative `__fadd_rn` fold from `part_acc` into `reg_tot` every
     *     `bpp = ceil((K/32) / serial_m1_kblocks)` K32 blocks -> 0 differing FP32 bits!
     */
    __device__ __forceinline__ void phasePLEQ8GemmExact64x64(
        PrefillQSAShared &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst,
        int M, int N, int K,
        int bpp_in, int tile_begin, int tile_end,
        void *dyn_scr = nullptr, unsigned dyn_slot = 0u, int *carry_tile = nullptr)
    {
        constexpr int Rows = 64, Cols = 64, Words = 8;
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const int bpp = __builtin_amdgcn_readfirstlane(
            (bpp_in > 0 && static_cast<unsigned>(bpp_in) <= kBlocks) ? bpp_in : static_cast<int>(kBlocks));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uM + Rows - 1u) >> 6);
        if (kBlocks == 0u || uM == 0u || nCols == 0u) return;

        int gtile = (dyn_scr && carry_tile) ? *carry_tile : static_cast<int>(blockIdx.x);
        #pragma unroll 1
        while (gtile < tile_end)
        {
            const bool active_tile = (gtile >= tile_begin);
            if (active_tile)
            {
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
            const bool mFull = (rowBase + Rows <= uM);
            const bool nFull = (colBase + Cols <= nCols);

            uint4 d0, d1;
            unsigned sc_raw;
            const auto *ap_s = readfirstlanePtr(a_q8);
            const auto *as_s = readfirstlanePtr(a_scales);
            const auto *wp_s = readfirstlanePtr(W.payload);
            const auto *ws_s = readfirstlanePtr(W.scales);
            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1u < kBlocks);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    if ((kFull && mFull) || (gb < kBlocks && gm < uM))
                    {
                        const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(kBlocks) + static_cast<std::uint32_t>(gb);
                        d0 = loadSAddrU4(ap_s, ab * 32u);
                        d1 = loadSAddrU4(ap_s, ab * 32u + 16u);
                        sc_raw = loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if ((kFull && nFull) || (gb < kBlocks && gn < nCols))
                    {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(nCols) + static_cast<std::uint32_t>(gn);
                        d0 = loadSAddrU4(wp_s, wb * 32u);
                        d1 = loadSAddrU4(wp_s, wb * 32u + 16u);
                        sc_raw = loadSAddrU16(ws_s, wb * 2u);
                    }
                    else
                    {
                        d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8_gemm.sB);
                auto *sASF = reinterpret_cast<float (*)[2][80]>(smem.q8_gemm.sAS);
                auto *sBSF = reinterpret_cast<float (*)[2][64]>(smem.q8_gemm.sBS);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(bp ? smem.q8_gemm.sA[buf].b1 : smem.q8_gemm.sA[buf].b0);
                    sA32[0][idx64] = static_cast<int32_t>(d0.x);
                    sA32[1][idx64] = static_cast<int32_t>(d0.y);
                    sA32[2][idx64] = static_cast<int32_t>(d0.z);
                    sA32[3][idx64] = static_cast<int32_t>(d0.w);
                    sA32[4][idx64] = static_cast<int32_t>(d1.x);
                    sA32[5][idx64] = static_cast<int32_t>(d1.y);
                    sA32[6][idx64] = static_cast<int32_t>(d1.z);
                    sA32[7][idx64] = static_cast<int32_t>(d1.w);
                    sASF[buf][bp][idx64] = __uint_as_float(sc_raw);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * Words;
                    sB32[buf][kg + 0][idx64] = static_cast<int32_t>(d0.x);
                    sB32[buf][kg + 1][idx64] = static_cast<int32_t>(d0.y);
                    sB32[buf][kg + 2][idx64] = static_cast<int32_t>(d0.z);
                    sB32[buf][kg + 3][idx64] = static_cast<int32_t>(d0.w);
                    sB32[buf][kg + 4][idx64] = static_cast<int32_t>(d1.x);
                    sB32[buf][kg + 5][idx64] = static_cast<int32_t>(d1.y);
                    sB32[buf][kg + 6][idx64] = static_cast<int32_t>(d1.z);
                    sB32[buf][kg + 7][idx64] = static_cast<int32_t>(d1.w);
                    sBSF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_raw)));
                }
            };

            float reg_tot[4][4]{}, part_acc[4][4]{};
            issue(0u);
            stage(0);
            __syncthreads();
            int cur = 0, part_cnt = 0;

            #pragma unroll 1
            for (unsigned gb = 0u; gb < kBlocks; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kBlocks);
                if (hasNext) issue(gb + 2u);
                const int ctid = freshTid();
                const int lr4 = ctid & 15;
                const int lc4 = ctid >> 4;
                auto doSlot = [&](int slot) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(slot) >= kBlocks) return;
                    int dot[4][4];
                    const int4 (*sAsel)[17] = (slot == 0) ? smem.q8_gemm.sA[cur].b0 : smem.q8_gemm.sA[cur].b1;
                    int4 av_cur = sAsel[0][lr4];
                    int4 bv_cur = smem.q8_gemm.sB[cur][slot * Words + 0][lc4];
                    float4 asv{}, bsv{};
                    #pragma unroll
                    for (int word = 0; word < Words; ++word)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (word < Words - 1)
                        {
                            av_nxt = sAsel[word + 1][lr4];
                            bv_nxt = smem.q8_gemm.sB[cur][slot * Words + word + 1][lc4];
                        }
                        else
                        {
                            asv = smem.q8_gemm.sAS[cur][slot][lr4];
                            bsv = smem.q8_gemm.sBS[cur][slot][lc4];
                        }
                        const int a[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int b[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dot[r][c] = (word == 0)
                                    ? rocm_integer_contract::signedDot4(a[r], b[c], 0)
                                    : rocm_integer_contract::signedDot4(a[r], b[c], dot[r][c]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {asv.x, asv.y, asv.z, asv.w};
                    const float bf[4] = {bsv.x, bsv.y, bsv.z, bsv.w};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            part_acc[r][c] = device_native_quantised_contract::accumulate(
                                part_acc[r][c],
                                device_native_quantised_contract::singleScaleBlock(dot[r][c], bf[c], af[r]));
                    if (++part_cnt == bpp || gb + static_cast<unsigned>(slot) + 1u == kBlocks)
                    {
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                reg_tot[r][c] = __fadd_rn(reg_tot[r][c], part_acc[r][c]);
                                part_acc[r][c] = 0.0f;
                            }
                        part_cnt = 0;
                    }
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            const int otid = freshTid();
            const unsigned rBase4 = static_cast<unsigned>((otid & 15) * 4);
            const unsigned cBase4 = static_cast<unsigned>((otid >> 4) * 4);
            #pragma unroll
            for (unsigned r = 0u; r < 4u; ++r)
            {
                const unsigned gm = rowBase + rBase4 + r;
                if (mFull || gm < uM)
                {
                    const unsigned gn = colBase + cBase4;
                    float *out_ptr = dst + static_cast<std::size_t>(gm) * nCols + gn;
                    if (nFull || gn + 4u <= nCols)
                    {
                        using f32x4 = float __attribute__((ext_vector_type(4)));
                        const f32x4 v{reg_tot[r][0], reg_tot[r][1], reg_tot[r][2], reg_tot[r][3]};
                        __builtin_nontemporal_store(v, reinterpret_cast<f32x4 *>(out_ptr));
                    }
                    else
                    {
                        #pragma unroll
                        for (unsigned c = 0u; c < 4u; ++c)
                            if (gn + c < nCols) out_ptr[c] = reg_tot[r][c];
                    }
                }
            }
            if (!dyn_scr) __syncthreads();
            }
            gtile = dyn_scr
                ? fetchNextDynTile(dyn_scr, dyn_slot, &smem.q8_gemm.sA[0].b0[0][0])
                : (gtile + static_cast<int>(gridDim.x));
            if (dyn_scr && carry_tile) *carry_tile = gtile;
        }
    }

    /**
     * @brief Exact serial-M1 partition-equivalent 32x64 Q8_0 GEMM for ShortChunk Layer-1 PLE.
     *
     * Uses identical sequential K32 `singleScaleBlock` + `bpp` fold order as
     * `phasePLEQ8GemmExact64x64` (0 differing FP32 bits!) while eliminating half-empty
     * 64-row tiles on short chunks (`U <= 128`) and halving accumulator VGPRs (`2x4`).
     */
    __device__ __forceinline__ void phasePLEQ8GemmExact32x64(
        PrefillQSAShared &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst,
        int M, int N, int K,
        int bpp_in, int tile_begin, int tile_end)
    {
        constexpr int Rows = 32, Cols = 64, Words = 8;
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const int bpp = __builtin_amdgcn_readfirstlane(
            (bpp_in > 0 && static_cast<unsigned>(bpp_in) <= kBlocks) ? bpp_in : static_cast<int>(kBlocks));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uM + Rows - 1u) >> 5);
        if (kBlocks == 0u || uM == 0u || nCols == 0u) return;

        #pragma unroll 1
        for (int gtile = static_cast<int>(blockIdx.x); gtile < tile_end; gtile += static_cast<int>(gridDim.x))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
            const bool mFull = (rowBase + Rows <= uM);
            const bool nFull = (colBase + Cols <= nCols);

            uint4 d0{}, d1{};
            unsigned sc_raw = 0u;
            const auto *ap_s = readfirstlanePtr(a_q8);
            const auto *as_s = readfirstlanePtr(a_scales);
            const auto *wp_s = readfirstlanePtr(W.payload);
            const auto *ws_s = readfirstlanePtr(W.scales);
            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1u < kBlocks);
                if (t < 64)
                {
                    const int bp = t & 1;
                    const int idx32 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx32);
                    if ((kFull && mFull) || (gb < kBlocks && gm < uM))
                    {
                        const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(kBlocks) + static_cast<std::uint32_t>(gb);
                        d0 = loadSAddrU4(ap_s, ab * 32u);
                        d1 = loadSAddrU4(ap_s, ab * 32u + 16u);
                        sc_raw = loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                    }
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if ((kFull && nFull) || (gb < kBlocks && gn < nCols))
                    {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(nCols) + static_cast<std::uint32_t>(gn);
                        d0 = loadSAddrU4(wp_s, wb * 32u);
                        d1 = loadSAddrU4(wp_s, wb * 32u + 16u);
                        sc_raw = loadSAddrU16(ws_s, wb * 2u);
                    }
                    else
                    {
                        d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8_gemm.sB);
                auto *sASF = reinterpret_cast<float (*)[2][80]>(smem.q8_gemm.sAS);
                auto *sBSF = reinterpret_cast<float (*)[2][64]>(smem.q8_gemm.sBS);
                if (t < 64)
                {
                    const int bp = t & 1;
                    const int idx32 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(bp ? smem.q8_gemm.sA[buf].b1 : smem.q8_gemm.sA[buf].b0);
                    sA32[0][idx32] = static_cast<int32_t>(d0.x);
                    sA32[1][idx32] = static_cast<int32_t>(d0.y);
                    sA32[2][idx32] = static_cast<int32_t>(d0.z);
                    sA32[3][idx32] = static_cast<int32_t>(d0.w);
                    sA32[4][idx32] = static_cast<int32_t>(d1.x);
                    sA32[5][idx32] = static_cast<int32_t>(d1.y);
                    sA32[6][idx32] = static_cast<int32_t>(d1.z);
                    sA32[7][idx32] = static_cast<int32_t>(d1.w);
                    sASF[buf][bp][idx32] = __uint_as_float(sc_raw);
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * Words;
                    sB32[buf][kg + 0][idx64] = static_cast<int32_t>(d0.x);
                    sB32[buf][kg + 1][idx64] = static_cast<int32_t>(d0.y);
                    sB32[buf][kg + 2][idx64] = static_cast<int32_t>(d0.z);
                    sB32[buf][kg + 3][idx64] = static_cast<int32_t>(d0.w);
                    sB32[buf][kg + 4][idx64] = static_cast<int32_t>(d1.x);
                    sB32[buf][kg + 5][idx64] = static_cast<int32_t>(d1.y);
                    sB32[buf][kg + 6][idx64] = static_cast<int32_t>(d1.z);
                    sB32[buf][kg + 7][idx64] = static_cast<int32_t>(d1.w);
                    sBSF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_raw)));
                }
            };

            float reg_tot[2][4]{}, part_acc[2][4]{};
            issue(0u);
            stage(0);
            __syncthreads();
            int cur = 0, part_cnt = 0;

            #pragma unroll 1
            for (unsigned gb = 0u; gb < kBlocks; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kBlocks);
                if (hasNext) issue(gb + 2u);
                const int ctid = freshTid();
                const int lr2 = ctid & 15;
                const int lc4 = ctid >> 4;
                auto doSlot = [&](int slot) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(slot) >= kBlocks) return;
                    int dot[2][4];
                    const int4 (*sAsel)[17] = (slot == 0) ? smem.q8_gemm.sA[cur].b0 : smem.q8_gemm.sA[cur].b1;
                    int2 av_cur = reinterpret_cast<const int2 *>(sAsel[0])[lr2];
                    int4 bv_cur = smem.q8_gemm.sB[cur][slot * Words + 0][lc4];
                    float2 asv{};
                    float4 bsv{};
                    #pragma unroll
                    for (int word = 0; word < Words; ++word)
                    {
                        int2 av_nxt{};
                        int4 bv_nxt{};
                        if (word < Words - 1)
                        {
                            av_nxt = reinterpret_cast<const int2 *>(sAsel[word + 1])[lr2];
                            bv_nxt = smem.q8_gemm.sB[cur][slot * Words + word + 1][lc4];
                        }
                        else
                        {
                            asv = reinterpret_cast<const float2 *>(smem.q8_gemm.sAS[cur][slot])[lr2];
                            bsv = smem.q8_gemm.sBS[cur][slot][lc4];
                        }
                        const int a[2] = {av_cur.x, av_cur.y};
                        const int b[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dot[r][c] = (word == 0)
                                    ? rocm_integer_contract::signedDot4(a[r], b[c], 0)
                                    : rocm_integer_contract::signedDot4(a[r], b[c], dot[r][c]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[2] = {asv.x, asv.y};
                    const float bf[4] = {bsv.x, bsv.y, bsv.z, bsv.w};
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            part_acc[r][c] = device_native_quantised_contract::accumulate(
                                part_acc[r][c],
                                device_native_quantised_contract::singleScaleBlock(dot[r][c], bf[c], af[r]));
                    if (++part_cnt == bpp || gb + static_cast<unsigned>(slot) + 1u == kBlocks)
                    {
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                reg_tot[r][c] = __fadd_rn(reg_tot[r][c], part_acc[r][c]);
                                part_acc[r][c] = 0.0f;
                            }
                        part_cnt = 0;
                    }
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            const int otid = freshTid();
            const unsigned rBase2 = static_cast<unsigned>((otid & 15) * 2);
            const unsigned cBase4 = static_cast<unsigned>((otid >> 4) * 4);
            #pragma unroll
            for (unsigned r = 0u; r < 2u; ++r)
            {
                const unsigned gm = rowBase + rBase2 + r;
                if (mFull || gm < uM)
                {
                    const unsigned gn = colBase + cBase4;
                    float *out_ptr = dst + static_cast<std::size_t>(gm) * nCols + gn;
                    if (nFull || gn + 4u <= nCols)
                        *reinterpret_cast<float4 *>(out_ptr) = make_float4(
                            reg_tot[r][0], reg_tot[r][1], reg_tot[r][2], reg_tot[r][3]);
                    else
                    {
                        #pragma unroll
                        for (unsigned c = 0u; c < 4u; ++c)
                            if (gn + c < nCols) out_ptr[c] = reg_tot[r][c];
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Exact 0-ULP 3-CTA/CU 128x64 BF16/FP16 GEMM for Layer-1 PLE (`FloatFast` shard).
     *
     * Consumes once-pre-packed `half2` unique rows (with +64 B row padding stored inside
     * the existing `uniq_emb_fp32` scratch region) and runs single-buffered register-prefetched
     * `BK=32` (`16` `half2` pairs, 12,800 B LDS) tiles using the exact sequential
     * `packHalf2` + `bf2ToH2` + `fdot2Pair` order of `phaseFloatingGemm64x64` (0 differing bits).
     * Halves `W_key`/`W_value` traffic (1.00x W reads for `U <= 128`, 4x vs 8x for `U = 512`) and
     * skips the upper 64-row half via a uniform scalar branch when `m0 + 64 >= U`.
     */
    template <bool NtOut>
    __device__ __forceinline__ void phasePLEFloatGemmExact128x64(
        PrefillQSAShared &smem,
        void *dyn_scr, unsigned dyn_slot, int &carry_tile,
        const std::uint32_t *__restrict__ a_h2, int a_pair_stride,
        const MatrixOperand &W,
        float *__restrict__ dst,
        int M, int N, int K,
        int tile_begin, int tile_end)
    {
        constexpr unsigned kBM = 128u, kBN = 64u, kBkPairs = 16u;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned uN = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned uK = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K));
        const unsigned aStr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(a_pair_stride));
        const unsigned kTiles = __builtin_amdgcn_readfirstlane(uK >> 5u);
        const unsigned mTiles = __builtin_amdgcn_readfirstlane((uM + kBM - 1u) >> 7u);
        const bool is_bf16 = (__builtin_amdgcn_readfirstlane(W.encoding == WeightEncoding::BF16 ? 1 : 0) != 0);
        if (kTiles == 0u || uM == 0u || uN == 0u) return;

        const auto *w_base_all = static_cast<const std::uint16_t *>(W.floating_weights);
        auto *sh_x = reinterpret_cast<std::uint32_t (*)[132]>(smem.ple_f128x64.sA);
        auto *sh_w = reinterpret_cast<std::uint32_t (*)[68]>(smem.ple_f128x64.sB);
        using f32x4 = float __attribute__((ext_vector_type(4)));
        auto bf2ToH2 = [](std::uint32_t pair) __attribute__((always_inline)) -> std::uint32_t {
            const float lo = __uint_as_float(pair << 16u);
            const float hi = __uint_as_float(pair & 0xFFFF0000u);
            return packHalf2(lo, hi);
        };

        #pragma unroll 1
        while (carry_tile < tile_end)
        {
            if (carry_tile >= tile_begin)
            {
                const unsigned tile = static_cast<unsigned>(carry_tile - tile_begin);
                const unsigned m0 = __builtin_amdgcn_readfirstlane((tile % mTiles) * kBM);
                const unsigned n0 = __builtin_amdgcn_readfirstlane((tile / mTiles) * kBN);
                const bool mFull = (m0 + kBM <= uM);
                const bool hasHi = (__builtin_amdgcn_readfirstlane((m0 + 64u < uM) ? 1 : 0) != 0);
                const bool nFull = (n0 + kBN <= uN);
                const auto *ap = readfirstlanePtr(a_h2 + static_cast<std::size_t>(m0) * aStr);
                const auto *wp = readfirstlanePtr(w_base_all + static_cast<std::size_t>(n0) * uK);

                uint4 a0{}, a1{}, w0{};
                auto issue = [&](unsigned kt) __attribute__((always_inline)) {
                    const int t = freshTid();
                    const unsigned r64 = static_cast<unsigned>(t >> 2);
                    const unsigned kp4 = static_cast<unsigned>((t & 3) * 4);
                    const std::uint32_t ka = (kt * kBkPairs + kp4) * 4u;
                    const std::uint32_t kw = (kt * 32u + kp4 * 2u) * 2u;
                    a0 = (mFull || hasHi || (m0 + r64 < uM))
                        ? loadSAddrU4(ap, r64 * aStr * 4u + ka)
                        : make_uint4(0u, 0u, 0u, 0u);
                    if (hasHi)
                    {
                        a1 = (mFull || (m0 + r64 + 64u < uM))
                            ? loadSAddrU4(ap, (r64 + 64u) * aStr * 4u + ka)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    w0 = (nFull || (n0 + r64 < uN))
                        ? loadSAddrU4(wp, r64 * uK * 2u + kw)
                        : make_uint4(0u, 0u, 0u, 0u);
                };
                auto stage = [&]() __attribute__((always_inline)) {
                    const int t = freshTid();
                    const int r64 = t >> 2;
                    const int kp4 = (t & 3) * 4;
                    sh_x[kp4 + 0][r64] = a0.x;
                    sh_x[kp4 + 1][r64] = a0.y;
                    sh_x[kp4 + 2][r64] = a0.z;
                    sh_x[kp4 + 3][r64] = a0.w;
                    if (hasHi)
                    {
                        sh_x[kp4 + 0][r64 + 64] = a1.x;
                        sh_x[kp4 + 1][r64 + 64] = a1.y;
                        sh_x[kp4 + 2][r64 + 64] = a1.z;
                        sh_x[kp4 + 3][r64 + 64] = a1.w;
                    }
                    if (is_bf16)
                    {
                        sh_w[kp4 + 0][r64] = bf2ToH2(w0.x);
                        sh_w[kp4 + 1][r64] = bf2ToH2(w0.y);
                        sh_w[kp4 + 2][r64] = bf2ToH2(w0.z);
                        sh_w[kp4 + 3][r64] = bf2ToH2(w0.w);
                    }
                    else
                    {
                        sh_w[kp4 + 0][r64] = w0.x;
                        sh_w[kp4 + 1][r64] = w0.y;
                        sh_w[kp4 + 2][r64] = w0.z;
                        sh_w[kp4 + 3][r64] = w0.w;
                    }
                };

                float acc[8][4]{};
                issue(0u);
                stage();
                __syncthreads();
                #pragma unroll 1
                for (unsigned kt = 0u; kt < kTiles; ++kt)
                {
                    const bool hasNext = (kt + 1u < kTiles);
                    if (hasNext) issue(kt + 1u);
                    const int ctid = freshTid();
                    const int mr4 = ctid & 15;
                    const int nc4 = ctid >> 4;
                    if (hasHi)
                    {
#if defined(__GFX9__)
                        #pragma unroll 8
#else
                        #pragma unroll 2
#endif
                        for (int kk = 0; kk < static_cast<int>(kBkPairs); ++kk)
                        {
                            const uint4 x0 = smem.ple_f128x64.sA[kk][mr4];
                            const uint4 x1 = smem.ple_f128x64.sA[kk][mr4 + 16];
                            const uint4 b0 = smem.ple_f128x64.sB[kk][nc4];
                            const std::uint32_t xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                            const std::uint32_t wb[4] = {b0.x, b0.y, b0.z, b0.w};
                            #pragma unroll
                            for (int i = 0; i < 8; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    acc[i][j] = fdot2Pair(xa[i], wb[j], acc[i][j]);
                        }
                    }
                    else
                    {
                        #pragma unroll 4
                        for (int kk = 0; kk < static_cast<int>(kBkPairs); ++kk)
                        {
                            const uint4 x0 = smem.ple_f128x64.sA[kk][mr4];
                            const uint4 b0 = smem.ple_f128x64.sB[kk][nc4];
                            const std::uint32_t xa[4] = {x0.x, x0.y, x0.z, x0.w};
                            const std::uint32_t wb[4] = {b0.x, b0.y, b0.z, b0.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    acc[i][j] = fdot2Pair(xa[i], wb[j], acc[i][j]);
                        }
                    }
                    if (hasNext)
                    {
                        __syncthreads();
                        stage();
                        __syncthreads();
                    }
                }

                const int etid = freshTid();
                const unsigned mr = static_cast<unsigned>((etid & 15) * 4);
                const unsigned nc = static_cast<unsigned>((etid >> 4) * 4);
                const unsigned h_lim = hasHi ? 2u : 1u;
                for (unsigned h = 0u; h < h_lim; ++h)
                {
                    #pragma unroll
                    for (unsigned i = 0u; i < 4u; ++i)
                    {
                        const unsigned gm = m0 + h * 64u + mr + i;
                        if (mFull || gm < uM)
                        {
                            const unsigned gn = n0 + nc;
                            float *row_dst = dst + static_cast<std::size_t>(gm) * uN + gn;
                            const unsigned r = h * 4u + i;
                            if (nFull || gn + 3u < uN)
                            {
                                if constexpr (NtOut)
                                    __builtin_nontemporal_store(
                                        f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]},
                                        reinterpret_cast<f32x4 *>(row_dst));
                                else
                                    *reinterpret_cast<float4 *>(row_dst) = make_float4(
                                        acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                            else
                            {
                                #pragma unroll
                                for (unsigned j = 0u; j < 4u; ++j)
                                    if (gn + j < uN) row_dst[j] = acc[r][j];
                            }
                        }
                    }
                }
            }
            carry_tile = fetchNextDynTile(dyn_scr, dyn_slot, &smem.ple_f128x64.sA[0][0]);
        }
    }

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
    /**
     * @brief Exact 0-ULP 3-CTA/CU IQ4_NL GEMM (64x64 dynamic for long, 32x64 static for short)
     *        for Layer-1 PLE (`IQ4Fast` shard).
     *
     * Matches `phaseUniversalDenseGemm64x64` (`kKindSingleSym`) bit-for-bit via
     * `device_fp32_contract::add(acc, device_native_quantised_contract::singleScaleBlock(dot, bf, af))`
     * in exact sequential `gb = 0..kBlocks-1` order while decoding each 32-elem IQ4_NL block
     * once per 64 (or 32) rows using `v_perm_b32`.
     */
    template <bool ShortChunk>
    __device__ __forceinline__ void phasePLEIQ4NLGemmExact(
        PrefillQSAShared &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst,
        int M, int N, int K,
        int tile_begin, int tile_end,
        void *dyn_scr = nullptr, unsigned dyn_slot = 0u, int *carry_tile = nullptr)
    {
        constexpr unsigned kRows = ShortChunk ? 32u : 64u;
        constexpr int kRReg = ShortChunk ? 2 : 4;
        constexpr int kWords = 8;
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uM + kRows - 1u) >> (ShortChunk ? 5u : 6u));
        if (kBlocks == 0u || uM == 0u || nCols == 0u) return;

        const auto *ap_s = readfirstlanePtr(a_q8);
        const auto *as_s = readfirstlanePtr(a_scales);
        const auto *wp_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        using f32x4 = float __attribute__((ext_vector_type(4)));

        int gtile = (dyn_scr && carry_tile) ? *carry_tile : static_cast<int>(blockIdx.x);
        #pragma unroll 1
        while (gtile < tile_end)
        {
            if (gtile >= tile_begin)
            {
                const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
                const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * kRows);
                const unsigned colBase = __builtin_amdgcn_readfirstlane((tile / rowTiles) * 64u);
                const bool mFull = (rowBase + kRows <= uM);
                const bool nFull = (colBase + 64u <= nCols);

                uint4 d0{}, d1{};
                unsigned sc_raw = 0u;
                auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                    const int t = freshTid();
                    const bool kFull = (blkBase + 1u < kBlocks);
                    if (t < (ShortChunk ? 64 : 128))
                    {
                        const int bp = t & 1;
                        const int idx = t >> 1;
                        const unsigned gb = blkBase + static_cast<unsigned>(bp);
                        const unsigned gm = rowBase + static_cast<unsigned>(idx);
                        if ((kFull && mFull) || (gb < kBlocks && gm < uM))
                        {
                            const std::uint32_t ab = gm * kBlocks + gb;
                            d0 = loadSAddrU4(ap_s, ab * 32u);
                            d1 = loadSAddrU4(ap_s, ab * 32u + 16u);
                            sc_raw = loadSAddrU32(as_s, ab * 4u);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u);
                            d1 = make_uint4(0u, 0u, 0u, 0u);
                            sc_raw = 0u;
                        }
                    }
                    else if (t >= 128)
                    {
                        const int lw = t - 128;
                        const int bp = lw >> 6;
                        const int idx64 = lw & 63;
                        const unsigned gb = blkBase + static_cast<unsigned>(bp);
                        const unsigned gn = colBase + static_cast<unsigned>(idx64);
                        if ((kFull && nFull) || (gb < kBlocks && gn < nCols))
                        {
                            const std::uint32_t wb = gb * nCols + gn;
                            d0 = loadSAddrU4(wp_s, wb * 16u);
                            sc_raw = loadSAddrU16(ws_s, wb * 2u);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u);
                            sc_raw = 0u;
                        }
                    }
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8_gemm.sB);
                    auto *sASF = reinterpret_cast<float (*)[2][80]>(smem.q8_gemm.sAS);
                    auto *sBSF = reinterpret_cast<float (*)[2][64]>(smem.q8_gemm.sBS);
                    if (t < (ShortChunk ? 64 : 128))
                    {
                        const int bp = t & 1;
                        const int idx = t >> 1;
                        auto *sA32 = reinterpret_cast<int32_t (*)[68]>(
                            bp ? smem.q8_gemm.sA[buf].b1 : smem.q8_gemm.sA[buf].b0);
                        sA32[0][idx] = static_cast<int32_t>(d0.x);
                        sA32[1][idx] = static_cast<int32_t>(d0.y);
                        sA32[2][idx] = static_cast<int32_t>(d0.z);
                        sA32[3][idx] = static_cast<int32_t>(d0.w);
                        sA32[4][idx] = static_cast<int32_t>(d1.x);
                        sA32[5][idx] = static_cast<int32_t>(d1.y);
                        sA32[6][idx] = static_cast<int32_t>(d1.z);
                        sA32[7][idx] = static_cast<int32_t>(d1.w);
                        sASF[buf][bp][idx] = __uint_as_float(sc_raw);
                    }
                    else if (t >= 128)
                    {
                        const int lw = t - 128;
                        const int bp = lw >> 6;
                        const int idx64 = lw & 63;
                        const int kg = bp * kWords;
                        const std::uint32_t rw[4] = {d0.x, d0.y, d0.z, d0.w};
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            std::uint32_t lo = 0u, hi = 0u;
                            prefill_fast_dense::decodeIQ4NLWord(rw[g], lo, hi);
                            sB32[buf][kg + g][idx64] = static_cast<int32_t>(lo);
                            sB32[buf][kg + g + 4][idx64] = static_cast<int32_t>(hi);
                        }
                        sBSF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_raw)));
                    }
                };

                float acc[kRReg][4]{};
                issue(0u);
                stage(0);
                __syncthreads();
                int cur = 0;
                #pragma unroll 1
                for (unsigned gb = 0u; gb < kBlocks; gb += 2u)
                {
                    const bool hasNext = (gb + 2u < kBlocks);
                    if (hasNext) issue(gb + 2u);
                    const int ctid = freshTid();
                    const int lr = ctid & 15;
                    const int lc4 = ctid >> 4;
                    auto doSlot = [&](int slot) __attribute__((always_inline)) {
                        if (gb + static_cast<unsigned>(slot) >= kBlocks) return;
                        int dot[kRReg][4];
                        const int4 (*sAsel)[17] = (slot == 0) ? smem.q8_gemm.sA[cur].b0 : smem.q8_gemm.sA[cur].b1;
                        if constexpr (!ShortChunk)
                        {
                            int4 av_cur = sAsel[0][lr];
                            int4 bv_cur = smem.q8_gemm.sB[cur][slot * kWords + 0][lc4];
                            float4 asv{}, bsv{};
                            #pragma unroll
                            for (int w = 0; w < kWords; ++w)
                            {
                                int4 av_nxt{}, bv_nxt{};
                                if (w < kWords - 1)
                                {
                                    av_nxt = sAsel[w + 1][lr];
                                    bv_nxt = smem.q8_gemm.sB[cur][slot * kWords + w + 1][lc4];
                                }
                                else
                                {
                                    asv = smem.q8_gemm.sAS[cur][slot][lr];
                                    bsv = smem.q8_gemm.sBS[cur][slot][lc4];
                                }
                                const int a[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                                const int b[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                                #pragma unroll
                                for (int r = 0; r < 4; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 4; ++c)
                                        dot[r][c] = (w == 0)
                                            ? rocm_integer_contract::signedDot4(a[r], b[c], 0)
                                            : rocm_integer_contract::signedDot4(a[r], b[c], dot[r][c]);
                                av_cur = av_nxt;
                                bv_cur = bv_nxt;
                            }
                            const float af[4] = {asv.x, asv.y, asv.z, asv.w};
                            const float bf[4] = {bsv.x, bsv.y, bsv.z, bsv.w};
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    acc[r][c] = device_fp32_contract::add(
                                        acc[r][c], device_native_quantised_contract::singleScaleBlock(dot[r][c], bf[c], af[r]));
                        }
                        else
                        {
                            int2 av_cur = reinterpret_cast<const int2 *>(sAsel[0])[lr];
                            int4 bv_cur = smem.q8_gemm.sB[cur][slot * kWords + 0][lc4];
                            float2 asv{};
                            float4 bsv{};
                            #pragma unroll
                            for (int w = 0; w < kWords; ++w)
                            {
                                int2 av_nxt{};
                                int4 bv_nxt{};
                                if (w < kWords - 1)
                                {
                                    av_nxt = reinterpret_cast<const int2 *>(sAsel[w + 1])[lr];
                                    bv_nxt = smem.q8_gemm.sB[cur][slot * kWords + w + 1][lc4];
                                }
                                else
                                {
                                    asv = reinterpret_cast<const float2 *>(smem.q8_gemm.sAS[cur][slot])[lr];
                                    bsv = smem.q8_gemm.sBS[cur][slot][lc4];
                                }
                                const int a[2] = {av_cur.x, av_cur.y};
                                const int b[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 4; ++c)
                                        dot[r][c] = (w == 0)
                                            ? rocm_integer_contract::signedDot4(a[r], b[c], 0)
                                            : rocm_integer_contract::signedDot4(a[r], b[c], dot[r][c]);
                                av_cur = av_nxt;
                                bv_cur = bv_nxt;
                            }
                            const float af[2] = {asv.x, asv.y};
                            const float bf[4] = {bsv.x, bsv.y, bsv.z, bsv.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    acc[r][c] = device_fp32_contract::add(
                                        acc[r][c], device_native_quantised_contract::singleScaleBlock(dot[r][c], bf[c], af[r]));
                        }
                    };
                    doSlot(0);
                    doSlot(1);
                    if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                const int otid = freshTid();
                const unsigned rBase = static_cast<unsigned>((otid & 15) * kRReg);
                const unsigned cBase4 = static_cast<unsigned>((otid >> 4) * 4);
                #pragma unroll
                for (unsigned r = 0u; r < static_cast<unsigned>(kRReg); ++r)
                {
                    const unsigned gm = rowBase + rBase + r;
                    if (mFull || gm < uM)
                    {
                        const unsigned gn = colBase + cBase4;
                        float *out_ptr = dst + static_cast<std::size_t>(gm) * nCols + gn;
                        if (nFull || gn + 4u <= nCols)
                        {
                            if constexpr (!ShortChunk)
                                __builtin_nontemporal_store(
                                    f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]},
                                    reinterpret_cast<f32x4 *>(out_ptr));
                            else
                                *reinterpret_cast<float4 *>(out_ptr) = make_float4(
                                    acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                        }
                        else
                        {
                            #pragma unroll
                            for (unsigned c = 0u; c < 4u; ++c)
                                if (gn + c < nCols) out_ptr[c] = acc[r][c];
                        }
                    }
                }
                if (!dyn_scr) __syncthreads();
            }
            gtile = dyn_scr
                ? fetchNextDynTile(dyn_scr, dyn_slot, &smem.q8_gemm.sA[0].b0[0][0])
                : (gtile + static_cast<int>(gridDim.x));
            if (dyn_scr && carry_tile) *carry_tile = gtile;
        }
    }
#endif

    template <detail::QSAKernelMode Mode, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, (Mode == detail::QSAKernelMode::General) ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, 1)
#endif
    void rocmRetainedPrefillPLEKernel(
        PrefillPLEInvocation inv)
    {
        __shared__ PrefillQSAShared smem;
        const int live_rows_raw = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(
            max(0, min(live_rows_raw, inv.row_capacity)));
        if (live_rows <= 0) return;

        auto *sbase = static_cast<std::uint8_t *>(inv.scratch);
        auto *ctrl = reinterpret_cast<std::int32_t *>(sbase + inv.scratch_off[kPLEOffCtrl]);
        auto *row_to_uniq = reinterpret_cast<std::int32_t *>(sbase + inv.scratch_off[kPLEOffRowToUniq]);
        auto *uniq_to_row = reinterpret_cast<std::int32_t *>(sbase + inv.scratch_off[kPLEOffUniqToRow]);
        auto *emb_q8 = reinterpret_cast<std::int8_t *>(sbase + inv.scratch_off[kPLEOffEmbQ8]);
        auto *emb_scales = reinterpret_cast<float *>(sbase + inv.scratch_off[kPLEOffEmbScales]);
        auto *uniq_emb_fp32 = reinterpret_cast<float *>(sbase + inv.scratch_off[kPLEOffUniqEmbFP32]);

        const int tid = freshTid();
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const unsigned uH = static_cast<unsigned>(H);

        // --- Phase 0a: Exact live-row trim + 16-tuple n-gram deduplication (CTA 0, LDS-resident!) ---
        if (blockIdx.x == 0u)
        {
            if (inv.ngram_ids != nullptr && live_rows <= 1024)
            {
                for (int i = tid; i < 2048; i += kThreads)
                    smem.ple_dedup.htab[i] = -1;
                for (int r = tid; r < live_rows; r += kThreads)
                {
                    const std::int64_t *id_row = inv.ngram_ids + static_cast<std::size_t>(r) * 16u;
                    std::uint64_t acc = 0x243f6a8885a308d3ULL;
                    #pragma unroll 4
                    for (int k = 0; k < 16; ++k)
                        acc = pleSplitMix64(acc ^ static_cast<std::uint64_t>(id_row[k]));
                    smem.ple_dedup.h0[r] = static_cast<std::uint32_t>(acc & 0xFFFFFFFFu);
                    smem.ple_dedup.h1[r] = static_cast<std::uint32_t>(acc >> 32u);
                }
                __syncthreads();
                if (tid == 0)
                {
                    int uniq_cnt = 0;
                    for (int r = 0; r < live_rows; ++r)
                    {
                        const std::uint32_t fh0 = smem.ple_dedup.h0[r];
                        const std::uint32_t fh1 = smem.ple_dedup.h1[r];
                        std::uint32_t slot = fh0 & 2047u;
                        const std::int64_t *id_r = inv.ngram_ids + static_cast<std::size_t>(r) * 16u;
                        int found = -1;
                        while (true)
                        {
                            const int cand_u = smem.ple_dedup.htab[slot];
                            if (cand_u < 0)
                            {
                                found = uniq_cnt++;
                                smem.ple_dedup.htab[slot] = found;
                                smem.ple_dedup.u2r[found] = static_cast<std::uint16_t>(r);
                                break;
                            }
                            const int orig_r = static_cast<int>(smem.ple_dedup.u2r[cand_u]);
                            if (smem.ple_dedup.h0[orig_r] == fh0 && smem.ple_dedup.h1[orig_r] == fh1)
                            {
                                const std::int64_t *id_o = inv.ngram_ids + static_cast<std::size_t>(orig_r) * 16u;
                                bool eq = true;
                                #pragma unroll 4
                                for (int k = 0; k < 16; ++k)
                                {
                                    if (id_o[k] != id_r[k]) { eq = false; break; }
                                }
                                if (eq)
                                {
                                    found = cand_u;
                                    break;
                                }
                            }
                            slot = (slot + 1u) & 2047u;
                        }
                        smem.ple_dedup.r2u[r] = static_cast<std::uint16_t>(found);
                    }
                    ctrl[0] = uniq_cnt;
                }
                __syncthreads();
                const int uc = __builtin_amdgcn_readfirstlane(ctrl[0]);
                for (int r = tid; r < live_rows; r += kThreads)
                    row_to_uniq[r] = static_cast<std::int32_t>(smem.ple_dedup.r2u[r]);
                for (int u = tid; u < uc; u += kThreads)
                    uniq_to_row[u] = static_cast<std::int32_t>(smem.ple_dedup.u2r[u]);
                __syncthreads();
            }
            else
            {
                for (int r = tid; r < live_rows; r += kThreads)
                {
                    row_to_uniq[r] = r;
                    uniq_to_row[r] = r;
                }
                if (tid == 0) ctrl[0] = live_rows;
                __syncthreads();
            }
        }
        prefillGridSync<0u>(inv.scratch);

        const int U = __builtin_amdgcn_readfirstlane(ctrl[0]);
        if (U <= 0) return;

        // --- Phase 0b: Single-Q8 quantization, pre-packed half2, and/or FP32 compaction on U unique rows ONLY ---
        const bool need_q8 = (Mode == detail::QSAKernelMode::Q8Only) ||
                             (Mode == detail::QSAKernelMode::IQ4Fast) ||
                             ((Mode == detail::QSAKernelMode::General) &&
                              ((inv.w_key.encoding == WeightEncoding::NativeQuantised) ||
                               (inv.w_value.encoding == WeightEncoding::NativeQuantised)));
        const bool need_fp32 = (Mode == detail::QSAKernelMode::General) &&
                               ((inv.w_key.encoding != WeightEncoding::NativeQuantised) ||
                                (inv.w_value.encoding != WeightEncoding::NativeQuantised));
        // For FloatFast (H % 64 == 0 >= 64), (H/2 + 16) * 4 B = 2H + 64 B <= 4H B (fits inside uniq_emb_fp32).
        const int h2_pair_stride = (H >> 1) + 16;
        auto *uniq_emb_h2 = reinterpret_cast<std::uint32_t *>(uniq_emb_fp32);
        {
            const int vec4_per_row = H >> 2;
            const int total_vec4 = U * vec4_per_row;
            const int total_ctas = (total_vec4 + kThreads - 1) / kThreads;
            auto *q8_u32 = reinterpret_cast<std::uint32_t *>(emb_q8);
            for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
            {
                const int idx = c * kThreads + tid;
                if (idx < total_vec4)
                {
                    const int u = idx / vec4_per_row;
                    const int v4 = idx - u * vec4_per_row;
                    const int src_r = uniq_to_row[u];
                    const float4 ev = *reinterpret_cast<const float4 *>(
                        inv.embedding + static_cast<std::size_t>(src_r) * uH + static_cast<std::size_t>(v4) * 4u);
                    if constexpr (Mode == detail::QSAKernelMode::FloatFast)
                    {
                        const uint2 h2 = make_uint2(packHalf2(ev.x, ev.y), packHalf2(ev.z, ev.w));
                        *reinterpret_cast<uint2 *>(
                            uniq_emb_h2 + static_cast<std::size_t>(u) * static_cast<std::size_t>(h2_pair_stride) +
                            static_cast<std::size_t>(v4) * 2u) = h2;
                    }
                    if (need_q8)
                    {
                        // Exact canonical Q8 publication matching ROCmQuantisedGemmKernel::quantizeActivationsQ8_register_blocks_kernel
                        // (binary16-rounded positive scale + 1.0f/scale + RNE-before-clamp quantizeQ8 -> 0-ULP parity!).
                        float amax = fmaxf(fmaxf(fabsf(ev.x), fabsf(ev.y)), fmaxf(fabsf(ev.z), fabsf(ev.w)));
                        amax = fmaxf(amax, fastXorF32<4>(amax));
                        amax = fmaxf(amax, fastXorF32<2>(amax));
                        amax = fmaxf(amax, fastXorF32<1>(amax));
                        const float scale = llaminar2::rocm::decode_equivalent::q8Scale(amax);
                        const float inv_scale = 1.0f / scale;
                        const int q0 = llaminar2::rocm::decode_equivalent::quantizeQ8(ev.x, inv_scale);
                        const int q1 = llaminar2::rocm::decode_equivalent::quantizeQ8(ev.y, inv_scale);
                        const int q2 = llaminar2::rocm::decode_equivalent::quantizeQ8(ev.z, inv_scale);
                        const int q3 = llaminar2::rocm::decode_equivalent::quantizeQ8(ev.w, inv_scale);
                        q8_u32[static_cast<std::size_t>(idx)] =
                            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8u) |
                            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16u) |
                            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24u);
                        if ((tid & 7) == 0)
                            emb_scales[static_cast<std::size_t>(idx) >> 3u] = scale;
                    }
                    if (need_fp32)
                    {
                        *reinterpret_cast<float4 *>(
                            uniq_emb_fp32 + static_cast<std::size_t>(u) * uH + static_cast<std::size_t>(v4) * 4u) = ev;
                    }
                }
            }
        }
        if constexpr (Mode == detail::QSAKernelMode::FloatFast ||
                      (!ShortChunk && (Mode == detail::QSAKernelMode::Q8Only || Mode == detail::QSAKernelMode::IQ4Fast)))
        {
            resetDynTileCounter<0u>(inv.scratch, gridDim.x);
        }
        prefillGridSync<1u>(inv.scratch);

        // --- Phase 1: Unified W_key [4H, H] + W_value [H, H] projection on U unique rows ONLY ---
        if constexpr (Mode == detail::QSAKernelMode::Q8Only)
        {
            if constexpr (ShortChunk)
            {
                const int mTiles = (U + 31) >> 5;
                const int kTiles = mTiles * ((4 * H + 63) >> 6);
                const int vTiles = mTiles * ((H + 63) >> 6);
                phasePLEQ8GemmExact32x64(
                    smem, emb_q8, emb_scales, inv.w_key.quantised,
                    inv.key_buf, U, 4 * H, H, inv.key_bpp, 0, kTiles);
                phasePLEQ8GemmExact32x64(
                    smem, emb_q8, emb_scales, inv.w_value.quantised,
                    inv.value_buf, U, H, H, inv.value_bpp, kTiles, kTiles + vTiles);
            }
            else
            {
                const int mTiles = (U + 63) >> 6;
                const int kTiles = mTiles * ((4 * H + 63) >> 6);
                const int vTiles = mTiles * ((H + 63) >> 6);
                int ple_tile = static_cast<int>(blockIdx.x);
                phasePLEQ8GemmExact64x64(
                    smem, emb_q8, emb_scales, inv.w_key.quantised,
                    inv.key_buf, U, 4 * H, H, inv.key_bpp, 0, kTiles,
                    inv.scratch, 0u, &ple_tile);
                phasePLEQ8GemmExact64x64(
                    smem, emb_q8, emb_scales, inv.w_value.quantised,
                    inv.value_buf, U, H, H, inv.value_bpp, kTiles, kTiles + vTiles,
                    inv.scratch, 0u, &ple_tile);
            }
        }
        else if constexpr (Mode == detail::QSAKernelMode::FloatFast)
        {
            const int mTiles = (U + 127) >> 7;
            const int kTiles = mTiles * ((4 * H + 63) >> 6);
            const int vTiles = mTiles * ((H + 63) >> 6);
            int ple_tile = static_cast<int>(blockIdx.x);
            #pragma unroll 1
            for (int pi = 0; pi < 2; ++pi)
            {
                const MatrixOperand &op = (pi == 0) ? inv.w_key : inv.w_value;
                float *dst = (pi == 0) ? inv.key_buf : inv.value_buf;
                const int N = (pi == 0) ? (4 * H) : H;
                const int tb = (pi == 0) ? 0 : kTiles;
                const int te = (pi == 0) ? kTiles : (kTiles + vTiles);
                phasePLEFloatGemmExact128x64<!ShortChunk>(
                    smem, inv.scratch, 0u, ple_tile,
                    uniq_emb_h2, h2_pair_stride, op, dst, U, N, H, tb, te);
            }
        }
        else if constexpr (Mode == detail::QSAKernelMode::IQ4Fast)
        {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
            const int mTiles = ShortChunk ? ((U + 31) >> 5) : ((U + 63) >> 6);
            const int kTiles = mTiles * ((4 * H + 63) >> 6);
            const int vTiles = mTiles * ((H + 63) >> 6);
            int ple_tile = static_cast<int>(blockIdx.x);
            void *dyn_s = ShortChunk ? nullptr : inv.scratch;
            int *carry_p = ShortChunk ? nullptr : &ple_tile;
            phasePLEIQ4NLGemmExact<ShortChunk>(
                smem, emb_q8, emb_scales, inv.w_key.quantised,
                inv.key_buf, U, 4 * H, H, 0, kTiles, dyn_s, 0u, carry_p);
            phasePLEIQ4NLGemmExact<ShortChunk>(
                smem, emb_q8, emb_scales, inv.w_value.quantised,
                inv.value_buf, U, H, H, kTiles, kTiles + vTiles, dyn_s, 0u, carry_p);
#endif
        }
        else
        {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
            QSADecoder decoder = makeQSADecoder(inv.iq_tables);
            int tile_off = 0;
            #pragma unroll 1
            for (int pi = 0; pi < 2; ++pi)
            {
                const MatrixOperand &op = (pi == 0) ? inv.w_key : inv.w_value;
                float *dst = (pi == 0) ? inv.key_buf : inv.value_buf;
                const int N = (pi == 0) ? (4 * H) : H;
                const int bpp = (pi == 0) ? inv.key_bpp : inv.value_bpp;
                if (op.encoding == WeightEncoding::NativeQuantised)
                {
                    if (op.quantised.codebook_id == 19)
                    {
                        const int nt = ((U + 63) >> 6) * ((N + 63) >> 6);
                        phasePLEQ8GemmExact64x64(
                            smem, emb_q8, emb_scales, op.quantised,
                            dst, U, N, H, bpp, tile_off, tile_off + nt);
                        tile_off += nt;
                    }
                    else
                    {
                        const int nt = prefill_universal::universalDenseTileCount(U, N, 1);
                        phaseGeneralQuantisedGemm<false>(
                            smem, decoder, emb_q8, emb_scales, op.quantised,
                            dst, nullptr, U, N, H, 1, U, tile_off);
                        tile_off += nt;
                    }
                }
                else
                {
                    const int nt = ((U + 63) >> 6) * ((N + 63) >> 6);
                    phaseFloatingGemm64x64(smem, uniq_emb_fp32, op, dst, U, N, H, 1, U, tile_off);
                    tile_off += nt;
                }
            }
#endif
        }
        prefillGridSync<2u>(inv.scratch);

        // --- Phase 2: Exact 256-lane key_norm on U unique rows ONLY (4U tasks, register-cached!) ---
        {
            const int total_tasks = U * 4;
            const bool reg_fit = (uH <= 2560u);
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int br = task & 3;
                float *k_row = inv.key_buf + static_cast<std::size_t>(task) * uH;
                const float *gain = inv.key_norm_gain + static_cast<std::size_t>(br) * uH;
                if (reg_fit)
                {
                    float kv[10];
                    float partial = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 10; ++k)
                    {
                        const unsigned c = static_cast<unsigned>(tid) + static_cast<unsigned>(k) * kThreads;
                        const float v = (c < uH) ? k_row[c] : 0.0f;
                        kv[k] = v;
                        if (c < uH) partial = fmaf(v, v, partial);
                    }
                    const float total = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, smem.norm_red.sums0, static_cast<unsigned>(tid), true);
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total, H, inv.eps);
                    #pragma unroll
                    for (int k = 0; k < 10; ++k)
                    {
                        const unsigned c = static_cast<unsigned>(tid) + static_cast<unsigned>(k) * kThreads;
                        if (c < uH)
                            k_row[c] = qwen4exp::branch_norm_native::normalizedElement(kv[k], inv_rms, gain[c]);
                    }
                }
                else
                {
                    float partial = 0.0f;
                    for (unsigned c = static_cast<unsigned>(tid); c < uH; c += kThreads)
                    {
                        const float v = k_row[c];
                        partial = fmaf(v, v, partial);
                    }
                    const float total = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, smem.norm_red.sums0, static_cast<unsigned>(tid), true);
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total, H, inv.eps);
                    for (unsigned c = static_cast<unsigned>(tid); c < uH; c += kThreads)
                        k_row[c] = qwen4exp::branch_norm_native::normalizedElement(k_row[c], inv_rms, gain[c]);
                }
                __syncthreads();
            }
        }
        prefillGridSync<3u>(inv.scratch);

        // --- Phase 3: Fused query_norm + PLEGate + conv_norm on live_rows ONLY (register-cached, 0-ULP exact!) ---
        {
            const int total_tasks = live_rows * 4;
            const float sqrt_h = sqrtf(static_cast<float>(H));
            const bool reg_fit = (uH <= 2560u);
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int row = task >> 2;
                const int br = task & 3;
                const int u = __builtin_amdgcn_readfirstlane(row_to_uniq[row]);
                const float *t_row = inv.trunk_in_out + static_cast<std::size_t>(task) * uH;
                const float *q_gain = inv.query_norm_gain + static_cast<std::size_t>(br) * uH;
                const float *k_row = inv.key_buf + static_cast<std::size_t>(u * 4 + br) * uH;
                const float *v_row = inv.value_buf + static_cast<std::size_t>(u) * uH;
                const float *c_gain = inv.conv_norm_gain + static_cast<std::size_t>(br) * uH;
                float *g_row = inv.gated_buf + static_cast<std::size_t>(task) * uH;
                float *n_row = inv.normalized_out + static_cast<std::size_t>(task) * uH;

                if (reg_fit)
                {
                    float reg[10];
                    // 3a. query_norm RMS (single global read of t_row into registers, exact 256-lane order)
                    float sq_q = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 10; ++k)
                    {
                        const unsigned c = static_cast<unsigned>(tid) + static_cast<unsigned>(k) * kThreads;
                        const float tv = (c < uH) ? t_row[c] : 0.0f;
                        reg[k] = tv;
                        if (c < uH) sq_q = fmaf(tv, tv, sq_q);
                    }
                    const float total_q = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        sq_q, smem.norm_red.sums0, static_cast<unsigned>(tid), true);
                    const float inv_rms_q = qwen4exp::branch_norm_native::normalizationInverse(total_q, H, inv.eps);

                    // 3b. PLEGate similarity dot product (reuses reg[10], ZERO t_row re-read!)
                    float dot = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 10; ++k)
                    {
                        const unsigned c = static_cast<unsigned>(tid) + static_cast<unsigned>(k) * kThreads;
                        if (c < uH)
                        {
                            const float qv = qwen4exp::branch_norm_native::normalizedElement(reg[k], inv_rms_q, q_gain[c]);
                            dot = fmaf(k_row[c], qv, dot);
                        }
                    }
                    const float total_dot = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        dot, smem.norm_red.sums1, static_cast<unsigned>(tid), true);
                    const float similarity = total_dot / sqrt_h;
                    const float sign = similarity > 0.0f ? 1.0f : (similarity < 0.0f ? -1.0f : 0.0f);
                    const float gate = pleSigmoid(sign * sqrtf(fmaxf(fabsf(similarity), 1e-6f)));

                    // 3c. gated = gate * value + conv_norm RMS (caches gv in reg[10], ZERO g_row re-read!)
                    float sq_g = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 10; ++k)
                    {
                        const unsigned c = static_cast<unsigned>(tid) + static_cast<unsigned>(k) * kThreads;
                        if (c < uH)
                        {
                            const float gv = gate * v_row[c];
                            reg[k] = gv;
                            g_row[c] = gv;
                            sq_g = fmaf(gv, gv, sq_g);
                        }
                    }
                    const float total_g = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        sq_g, smem.norm_red.sums0, static_cast<unsigned>(tid), true);
                    const float inv_rms_c = qwen4exp::branch_norm_native::normalizationInverse(total_g, H, inv.eps);
                    #pragma unroll
                    for (int k = 0; k < 10; ++k)
                    {
                        const unsigned c = static_cast<unsigned>(tid) + static_cast<unsigned>(k) * kThreads;
                        if (c < uH)
                            n_row[c] = qwen4exp::branch_norm_native::normalizedElement(reg[k], inv_rms_c, c_gain[c]);
                    }
                }
                else
                {
                    float sq_q = 0.0f;
                    for (unsigned c = static_cast<unsigned>(tid); c < uH; c += kThreads)
                    {
                        const float tv = t_row[c];
                        sq_q = fmaf(tv, tv, sq_q);
                    }
                    const float total_q = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        sq_q, smem.norm_red.sums0, static_cast<unsigned>(tid), true);
                    const float inv_rms_q = qwen4exp::branch_norm_native::normalizationInverse(total_q, H, inv.eps);

                    float dot = 0.0f;
                    for (unsigned c = static_cast<unsigned>(tid); c < uH; c += kThreads)
                    {
                        const float qv = qwen4exp::branch_norm_native::normalizedElement(t_row[c], inv_rms_q, q_gain[c]);
                        dot = fmaf(k_row[c], qv, dot);
                    }
                    const float total_dot = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        dot, smem.norm_red.sums1, static_cast<unsigned>(tid), true);
                    const float similarity = total_dot / sqrt_h;
                    const float sign = similarity > 0.0f ? 1.0f : (similarity < 0.0f ? -1.0f : 0.0f);
                    const float gate = pleSigmoid(sign * sqrtf(fmaxf(fabsf(similarity), 1e-6f)));

                    float sq_g = 0.0f;
                    for (unsigned c = static_cast<unsigned>(tid); c < uH; c += kThreads)
                    {
                        const float gv = gate * v_row[c];
                        g_row[c] = gv;
                        sq_g = fmaf(gv, gv, sq_g);
                    }
                    const float total_g = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        sq_g, smem.norm_red.sums0, static_cast<unsigned>(tid), true);
                    const float inv_rms_c = qwen4exp::branch_norm_native::normalizationInverse(total_g, H, inv.eps);
                    for (unsigned c = static_cast<unsigned>(tid); c < uH; c += kThreads)
                        n_row[c] = qwen4exp::branch_norm_native::normalizedElement(g_row[c], inv_rms_c, c_gain[c]);
                }
                __syncthreads();
            }
        }
        prefillGridSync<4u>(inv.scratch);

        // --- Phase 4: Exact 4-tap dilated PLEConv with float4 weights & 3-stride sliding window (0-ULP!) ---
        {
            const std::size_t channels = 4u * static_cast<std::size_t>(uH);
            const int ch_tiles = __builtin_amdgcn_readfirstlane(static_cast<int>((channels + kThreads - 1u) / kThreads));
            constexpr int kSteps = ShortChunk ? 2 : 4;
            constexpr int kRowsPerBlk = 3 * kSteps;
            const int row_blks = __builtin_amdgcn_readfirstlane((live_rows + kRowsPerBlk - 1) / kRowsPerBlk);
            const int total_tasks = __builtin_amdgcn_readfirstlane(ch_tiles * row_blks);
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int ct = __builtin_amdgcn_readfirstlane(task % ch_tiles);
                const int rb = __builtin_amdgcn_readfirstlane(task / ch_tiles);
                const std::size_t ch = static_cast<std::size_t>(ct) * kThreads + static_cast<std::size_t>(tid);
                if (ch >= channels) continue;
                const float4 w = reinterpret_cast<const float4 *>(inv.conv_weights)[ch];
                const int r0 = rb * kRowsPerBlk;
                auto loadTap = [&](std::ptrdiff_t src) __attribute__((always_inline)) -> float {
                    return (src < 0)
                        ? inv.prior_conv_history[static_cast<std::size_t>(src + 9) * channels + ch]
                        : inv.normalized_out[static_cast<std::size_t>(src) * channels + ch];
                };
                #pragma unroll
                for (int p = 0; p < 3; ++p)
                {
                    const int row_init = r0 + p;
                    if (row_init >= live_rows) continue;
                    float h0 = loadTap(static_cast<std::ptrdiff_t>(row_init) - 9);
                    float h1 = loadTap(static_cast<std::ptrdiff_t>(row_init) - 6);
                    float h2 = loadTap(static_cast<std::ptrdiff_t>(row_init) - 3);
                    #pragma unroll
                    for (int s = 0; s < kSteps; ++s)
                    {
                        const int row = row_init + 3 * s;
                        if (row >= live_rows) break;
                        const std::size_t idx = static_cast<std::size_t>(row) * channels + ch;
                        const float h3 = inv.normalized_out[idx];
                        float sum = 0.0f;
                        sum = fmaf(h0, w.x, sum);
                        sum = fmaf(h1, w.y, sum);
                        sum = fmaf(h2, w.z, sum);
                        sum = fmaf(h3, w.w, sum);
                        const float ple = __fadd_rn(inv.gated_buf[idx], sum * pleSigmoid(sum));
                        inv.trunk_in_out[idx] = __fadd_rn(inv.trunk_in_out[idx], ple);
                        h0 = h1; h1 = h2; h2 = h3;
                    }
                }
            }
        }
    }
} // namespace
} // namespace llaminar2::rocm::retained_prefill_qsa
