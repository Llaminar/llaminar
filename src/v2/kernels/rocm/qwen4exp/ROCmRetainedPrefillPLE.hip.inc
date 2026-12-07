/**
 * @file ROCmRetainedPrefillPLE.hip.inc
 * @brief Persistent cooperative ROCm Layer-1 PLE Prefill megakernel body.
 *
 * Included ONLY by ROCmRetainedPrefillQSAShardQ8.hip (Q8_0 fast path) and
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
        int bpp_in, int tile_begin, int tile_end)
    {
        constexpr int Rows = 64, Cols = 64, Words = 8;
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const int bpp = __builtin_amdgcn_readfirstlane(
            (bpp_in > 0 && static_cast<unsigned>(bpp_in) <= kBlocks) ? bpp_in : static_cast<int>(kBlocks));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uM + Rows - 1u) >> 6);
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

    template <detail::QSAKernelMode Mode, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 2)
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

        // --- Phase 0a: Exact live-row trim + 16-tuple n-gram deduplication (CTA 0) ---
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
                                uniq_to_row[found] = r;
                                break;
                            }
                            const int orig_r = uniq_to_row[cand_u];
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
                        row_to_uniq[r] = found;
                    }
                    ctrl[0] = uniq_cnt;
                }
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

        // --- Phase 0b: Single-Q8 quantization and/or FP32 compaction on U unique rows ONLY ---
        const bool need_q8 = (Mode == detail::QSAKernelMode::Q8Only) ||
                             (inv.w_key.encoding == WeightEncoding::NativeQuantised) ||
                             (inv.w_value.encoding == WeightEncoding::NativeQuantised);
        const bool need_fp32 = (Mode != detail::QSAKernelMode::Q8Only) &&
                               ((inv.w_key.encoding != WeightEncoding::NativeQuantised) ||
                                (inv.w_value.encoding != WeightEncoding::NativeQuantised));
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
        prefillGridSync<1u>(inv.scratch);

        // --- Phase 1: Unified W_key [4H, H] + W_value [H, H] projection on U unique rows ONLY ---
        // Exact serial-M1 partition-equivalent Q8_0 GEMM (`singleScaleBlock` + `bpp` fold -> 0 differing bits!).
        if constexpr (Mode == detail::QSAKernelMode::Q8Only)
        {
            const int mTiles = (U + 63) >> 6;
            const int kTiles = mTiles * ((4 * H + 63) >> 6);
            const int vTiles = mTiles * ((H + 63) >> 6);
            phasePLEQ8GemmExact64x64(
                smem, emb_q8, emb_scales, inv.w_key.quantised,
                inv.key_buf, U, 4 * H, H, inv.key_bpp, 0, kTiles);
            phasePLEQ8GemmExact64x64(
                smem, emb_q8, emb_scales, inv.w_value.quantised,
                inv.value_buf, U, H, H, inv.value_bpp, kTiles, kTiles + vTiles);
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

        // --- Phase 2: Exact 256-lane key_norm on U unique rows ONLY (4U tasks) ---
        {
            const int total_tasks = U * 4;
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int br = task & 3;
                float *k_row = inv.key_buf + static_cast<std::size_t>(task) * uH;
                const float *gain = inv.key_norm_gain + static_cast<std::size_t>(br) * uH;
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
                __syncthreads();
            }
        }
        prefillGridSync<3u>(inv.scratch);

        // --- Phase 3: Fused query_norm + PLEGate + conv_norm on live_rows ONLY (0-ULP exact!) ---
        {
            const int total_tasks = live_rows * 4;
            const float inv_sqrt_h = 1.0f / sqrtf(static_cast<float>(H));
            (void)inv_sqrt_h;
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

                // 3a. query_norm RMS (exact 256-lane order)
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

                // 3b. PLEGate similarity dot product (exact 256-lane order)
                float dot = 0.0f;
                for (unsigned c = static_cast<unsigned>(tid); c < uH; c += kThreads)
                {
                    const float qv = qwen4exp::branch_norm_native::normalizedElement(t_row[c], inv_rms_q, q_gain[c]);
                    dot = fmaf(k_row[c], qv, dot);
                }
                const float total_dot = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    dot, smem.norm_red.sums1, static_cast<unsigned>(tid), true);
                const float similarity = total_dot / sqrtf(static_cast<float>(H));
                const float sign = similarity > 0.0f ? 1.0f : (similarity < 0.0f ? -1.0f : 0.0f);
                const float gate = pleSigmoid(sign * sqrtf(fmaxf(fabsf(similarity), 1e-6f)));

                // 3c. gated = gate * value + conv_norm RMS (exact 256-lane order)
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
                __syncthreads();
            }
        }
        prefillGridSync<4u>(inv.scratch);

        // --- Phase 4: Exact 4-tap dilated PLEConv on live_rows ONLY ---
        {
            const std::size_t channels = 4u * static_cast<std::size_t>(uH);
            const std::size_t total = static_cast<std::size_t>(live_rows) * channels;
            const std::size_t total_ctas = (total + kThreads - 1u) / kThreads;
            for (std::size_t c = static_cast<std::size_t>(blockIdx.x); c < total_ctas; c += static_cast<std::size_t>(gridDim.x))
            {
                const std::size_t i = c * kThreads + static_cast<std::size_t>(tid);
                if (i >= total) continue;
                const std::size_t ch = i % channels;
                const std::ptrdiff_t row = static_cast<std::ptrdiff_t>(i / channels);
                float sum = 0.0f;
                #pragma unroll
                for (int tap = 0; tap < 4; ++tap)
                {
                    const std::ptrdiff_t src = row - 9 + 3 * tap;
                    const float val = (src < 0)
                        ? inv.prior_conv_history[static_cast<std::size_t>(src + 9) * channels + ch]
                        : inv.normalized_out[static_cast<std::size_t>(src) * channels + ch];
                    sum = fmaf(val, inv.conv_weights[ch * 4u + static_cast<std::size_t>(tap)], sum);
                }
                const float ple = __fadd_rn(inv.gated_buf[i], sum * pleSigmoid(sum));
                inv.trunk_in_out[i] = __fadd_rn(inv.trunk_in_out[i], ple);
            }
        }
    }
} // namespace
} // namespace llaminar2::rocm::retained_prefill_qsa
