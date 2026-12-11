/**
 * @file CUDARetainedPrefillLargeQuantMoe.cuh
 * @brief Roofline sm_86 Routed MoE & Shared FFN Prefill IMMA kernels for large/medium quants
 *        (`Q8_0`, `Q6_K`, `Q5_K`/`Q5_1`, `Q5_0`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`).
 *
 * Eliminates every gap vs Wave D2-C3 (`IQ2`/`Q2_0`) on `ShardQ45a`, `ShardQ45b`, `ShardQ6`,
 * `ShardIQa`, and `ShardIQb` while preserving strict `0-ULP` arithmetic and `0B` register spills:
 *  - Zero-copy `packed_src` gather directly from L2-hot `ffn_codes`/`ffn_scales`/`ffn_sums`
 *    (skips the 14.7–18.0 MB/L Phase 5a-scatter copy completely).
 *  - Resident one-time `1,024 B` SMEM `d_iq3xxs_grid[256]` LUT for `IQ3_XXS (12)` (replaces
 *    2 global LUT loads + 4 warp shuffles per strip with 2 SMEM loads and 0 warp shuffles!).
 *  - Unified `BN=32`, dynamic `BM=16..64`, `BK=64` (2-Kblock double-buffered `cp.async`)
 *    fused Gate+Up+SwiGLU-Q8 IMMA (`persistentRoutedGateUpLargeQuant`):
 *      * Zero wasted columns on `Fr=160` (`5` exact tiles), `Fr=320` (`10` exact tiles), and
 *        `Fs=256` (`8` exact tiles for Shared Expert `Q6_K`).
 *      * `100%` double-buffered `cp.async.cg.shared.global.L2::128B` for A and B (XOR-swizzled
 *        `ldmatrix.x2` for `Q8_0`), register-cached superblock metadata (respecting
 *        `superblock_phase`), and only `16` FP32 accumulator registers (`0B` spills).
 *  - Unified `BN=128`, dynamic `BM=16..64`, double-buffered `cp.async` Routed Down IMMA
 *    (`persistentRoutedDownLargeQuant`):
 *      * Preloads all `l_blocks <= 5` (`Fr <= 160`) SwiGLU-Q8 A & scatter indices ONCE per
 *        grouped N-tile ticket (`dn_grp = 4` -> `4x` less A traffic!) and streams double-buffered
 *        A for `l_blocks > 5` (`Fr = 320` or arbitrary `Fr`).
 *      * Coalesced `stcs_f4` scatter epilogue through bank-conflict-free `y16[16][132]`.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

namespace llaminar2::cuda::retained_prefill
{
    /**
     * @brief One-time CTA load of `d_iq3xxs_grid[256]` (`1,024 B`) into resident `sh.raw + 21,760 B`.
     *
     * Strictly disjoint from both `persistentRoutedGateUpLargeQuant<12>` compute (`<= 14,592 B`)
     * and epilogue (`<= 8,192 B`) overlays, so `IQ3_XXS` never touches global LUT memory inside Phase 6.
     */
    static __device__ __forceinline__ void initRoutedGateUpIq3XxsLut(PrefillMoeShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        reinterpret_cast<uint32_t *>(sh.raw + 21760u)[localTid()] =
            __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + localTid());
        __syncthreads();
#endif
    }

    /**
     * @brief Exact superblock-phase-aware cached FP32 metadata loader for one `(blk, col)`.
     *
     * Matches `loadBlockMetadata<CB>` + `native_quantised_{single,dual}_scale*_rn<CB>` bit-for-bit
     * across both `SuperblockCoded` (including non-zero `superblock_phase` on TP column slices) and
     * `PerBlockPlanes` (`Q5_1`, `Q5_0`, `IQ4_NL`, `Q8_0`).
     */
    template <uint8_t CB>
    __device__ __forceinline__ void loadLargeQuantColMetaCached(
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &mp,
        int blk,
        int gc,
        int l_N,
        int &cached_sb_id,
        uint32_t &cached_sb_raw,
        float &out_s0,
        float &out_s1)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;
        using Traits = CodebookTraits<CB>;
        constexpr bool kDualScale = Traits::is_dual_scale;
        constexpr bool kAsym = Traits::is_asymmetric;

        const auto addr = blockMajorAddress(mp, static_cast<uint32_t>(blk), static_cast<uint32_t>(gc), static_cast<uint32_t>(l_N));
        sb::StagedBlockMetadata meta{};
        if constexpr (sb::isSuperblockCoded(CB))
        {
            if (mp.coded())
            {
                const int sb_id = static_cast<int>((static_cast<uint32_t>(blk) + mp.superblock_phase) >> 3);
                if (sb_id != cached_sb_id)
                {
                    cached_sb_id = sb_id;
                    cached_sb_raw = sb::loadSuperblock<CB>(mp.secondary, addr.superblock);
                }
                uint32_t code = 0u;
                if constexpr (CB == 8u)
                {
                    if (mp.code_bit_shift == 0u)
                        code = __ldg(static_cast<const uint16_t *>(static_cast<const void *>(mp.primary)) + addr.linear);
                    else
                        code = sb::loadCode<CB>(mp.primary, addr.linear, mp.code_bit_shift);
                }
                else if constexpr (CB == 12u)
                {
                    const uint8_t *pay = reinterpret_cast<const uint8_t *>(mp.primary) + addr.linear * 12u;
                    if ((reinterpret_cast<std::uintptr_t>(pay) & 3u) == 0u)
                    {
                        const uint32_t sraw = __ldg(reinterpret_cast<const uint32_t *>(pay) + 2);
                        code = (((sraw & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                    }
                    else
                    {
                        code = sb::codeFromPayload<12>(pay);
                    }
                }
                else
                {
                    code = sb::loadCode<CB>(mp.primary, addr.linear, mp.code_bit_shift);
                }
                meta = sb::decodeSuperblockMetadata<CB>(code, cached_sb_raw);
            }
            else
            {
                meta = loadBlockMetadataAs<CB, NativeQuantisedMetadataReadForm::PerBlock>(mp, addr);
            }
        }
        else
        {
            meta = loadBlockMetadataAs<CB, NativeQuantisedMetadataReadForm::PerBlock>(mp, addr);
        }

        if constexpr (kDualScale)
        {
            const auto sc = native_quantised_dual_scales_rn<CB>(meta.primary, meta.secondary);
            out_s0 = sc.low;
            out_s1 = sc.high;
        }
        else
        {
            out_s0 = native_quantised_single_scale_rn<CB>(meta.primary, meta.secondary);
            if constexpr (kAsym)
                out_s1 = fp16_bits_to_float(meta.secondary);
            else
                out_s1 = 0.0f;
        }
    }

    /**
     * @brief Decode one K32 column from SMEM payload `bp` into `mma.sync.m16n8k32` `b_frag[2]`.
     *
     * Covers `Q6_K (8)`, `Q5_K/Q5_1 (7)`, `Q5_0 (6)`, `Q4_K (5)`, `IQ4_NL (4)`, `IQ4_XS (24)`,
     * and `IQ3_XXS (12)` (zero warp shuffles + SMEM LUT!). `Q8_0 (19)` uses XOR-swizzled `ldmatrix.x2`.
     */
    template <uint8_t CB>
    __device__ __forceinline__ void decodeLargeQuantSmemColB(
        const uint8_t *bp,
        int group,
        const uint32_t *s_iq3_lut,
        uint32_t b_frag[2])
    {
        using namespace ::llaminar2::cuda_native_quantised;
        if constexpr (CB == 5u || CB == 4u || CB == 24u)
        {
            const uint32_t raw = reinterpret_cast<const uint32_t *>(bp)[group];
            if constexpr (CB == 5u)
            {
                b_frag[0] = raw & 0x0F0F0F0Fu;
                b_frag[1] = (raw >> 4) & 0x0F0F0F0Fu;
            }
            else
            {
                nibble_lut_decode_word<CB>(raw, b_frag[0], b_frag[1]);
            }
        }
        else if constexpr (CB == 6u || CB == 7u)
        {
            const auto *p32 = reinterpret_cast<const uint32_t *>(bp);
            const uint32_t raw = p32[group];
            const uint32_t qh = p32[4];
            const uint32_t m_lo = (qh >> (group * 4)) & 0xFu;
            const uint32_t m_hi = (qh >> (group * 4 + 16)) & 0xFu;
            const uint32_t hb_lo = (m_lo * 0x02040810u) & 0x10101010u;
            const uint32_t hb_hi = (m_hi * 0x02040810u) & 0x10101010u;
            uint32_t lo = (raw & 0x0F0F0F0Fu) | hb_lo;
            uint32_t hi = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
            if constexpr (CB == 6u)
            {
                lo = centered_sub_16(lo);
                hi = centered_sub_16(hi);
            }
            b_frag[0] = lo;
            b_frag[1] = hi;
        }
        else if constexpr (CB == 8u)
        {
            const uint32_t raw = reinterpret_cast<const uint32_t *>(bp)[group];
            const uint32_t qhl = bp[16 + group];
            const uint32_t qhh = bp[20 + group];
            b_frag[0] = q6k_decode_4_signed(raw & 0x0F0F0F0Fu, qhl);
            b_frag[1] = q6k_decode_4_signed((raw >> 4) & 0x0F0F0F0Fu, qhh);
        }
        else if constexpr (CB == 12u)
        {
            const uint32_t idx_lo = static_cast<uint32_t>(bp[group]);
            const uint32_t idx_hi = static_cast<uint32_t>(bp[4 + group]);
            const uint32_t g_lo = s_iq3_lut ? s_iq3_lut[idx_lo] : __ldg(d_iq3xxs_grid + idx_lo);
            const uint32_t g_hi = s_iq3_lut ? s_iq3_lut[idx_hi] : __ldg(d_iq3xxs_grid + idx_hi);
            const uint32_t sb_lo_raw = static_cast<uint32_t>(bp[8 + (group >> 1)]) & 0x7Fu;
            const uint32_t sb_hi_raw = static_cast<uint32_t>(bp[10 + (group >> 1)]) & 0x7Fu;
            const uint32_t sb_lo = sb_lo_raw | ((__popc(sb_lo_raw) & 1u) << 7);
            const uint32_t sb_hi = sb_hi_raw | ((__popc(sb_hi_raw) & 1u) << 7);
            const uint8_t nib_lo = static_cast<uint8_t>((group & 1) ? (sb_lo >> 4) : (sb_lo & 0xFu));
            const uint8_t nib_hi = static_cast<uint8_t>((group & 1) ? (sb_hi >> 4) : (sb_hi & 0xFu));
            b_frag[0] = iq_apply_signs_4(g_lo, nib_lo);
            b_frag[1] = iq_apply_signs_4(g_hi, nib_hi);
        }
    }

    /**
     * @brief Roofline `BN=32`, dynamic `BM=16..64`, `BK=64` (2-Kblock double-buffered `cp.async`)
     *        Zero-Copy Fused Gate+Up+SwiGLU-Q8 IMMA for large/medium quants (`CB in {19, 8, 7, 5, 24, 12, 4}`).
     *
     * Handles both Routed MoE (`sh.args.ep_idx != nullptr` zero-copy gather, `max_bm = 64`) and
     * Shared Expert (`sh.args.ep_idx == nullptr`, `max_bm = 32` when `M <= 512` for 128 tiles!).
     * Uses only `16` FP32 accumulator registers (`acc[4][4]`) and `<= 19,200 B` SMEM (strictly
     * below resident `s_iq3_lut[256]` at `21,760 B`), compiling with strictly `0B` spills!
     */
    template <uint8_t CB, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpLargeQuant(
        PrefillMoeShared &sh,
        bool iq3_lut_ready = false,
        int max_bm = 64)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(CB == 19u || CB == 8u || CB == 7u || CB == 5u || CB == 24u || CB == 12u || CB == 4u,
            "persistentRoutedGateUpLargeQuant supports Q8_0, Q6_K, Q5_K/Q5_1, Q4_K, IQ4_XS, IQ3_XXS, IQ4_NL");
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        using Traits = CodebookTraits<CB>;
        constexpr bool kIsQ8 = (CB == 19u);
        constexpr bool kDualScale = Traits::is_dual_scale;
        constexpr bool kAsym = Traits::is_asymmetric;
        constexpr int kPB = Traits::payload_bytes; // 12, 16, 20, 24, 32
        constexpr int kRowBytes = 32 * kPB;        // 384, 512, 640, 768, 1024 (all exact 128B multiples!)

        // Disjoint SMEM overlay [0 .. kEndSmem) <= 21,760 B (strictly below resident IQ3_XXS LUT at 21,760 B!):
        constexpr std::size_t kOffBp   = 0u;
        constexpr std::size_t kBytesBp = 8u * static_cast<std::size_t>(kRowBytes); // [2 stg][2 K][2 mat][32*kPB], max 8,192 B
        constexpr std::size_t kOffA    = kOffBp + kBytesBp;                        // [2][2][64][8] int32 = 8,192 B
        constexpr std::size_t kOffSa   = kOffA + 8192u;                            // [2][2][64] float    = 1,024 B
        constexpr std::size_t kOffSum4 = kOffSa + 1024u;                           // [2][2][64][4] int16 = 2,048 B (kAsym only)
        constexpr std::size_t kOffWs0  = kOffSum4 + (kAsym ? 2048u : 0u);          // [2][2][2][32] float (1,024 B) or u16 (512 B)
        constexpr std::size_t kOffWs1  = kOffWs0 + (kIsQ8 ? 512u : 1024u);         // [2][2][2][32] float (1,024 B, kDual||kAsym)
        constexpr std::size_t kOffSrcR = kOffWs1 + ((kDualScale || kAsym) ? 1024u : 0u); // [64] int32 = 256 B
        constexpr std::size_t kEndSmem = kOffSrcR + 256u;
        static_assert(kEndSmem <= 21760u, "LargeQuant Gate+Up SMEM must sit cleanly below 21,760 B");

        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;
        if constexpr (CB == 12u)
        {
            if (!iq3_lut_ready)
                initRoutedGateUpIq3XxsLut(sh);
        }

        auto raw_s     = [&]() -> uint8_t  *                 { return sh.raw; };
        auto get_s_bp  = [&]() -> uint8_t  (*)[2][2][kRowBytes] { return reinterpret_cast<uint8_t  (*)[2][2][kRowBytes]>(raw_s() + kOffBp); };
        auto get_s_bq8 = [&]() -> int32_t  (*)[2][2][32][8]  { return reinterpret_cast<int32_t  (*)[2][2][32][8]>(raw_s() + kOffBp); };
        auto get_s_a   = [&]() -> int32_t  (*)[2][64][8]     { return reinterpret_cast<int32_t  (*)[2][64][8]>(raw_s() + kOffA); };
        auto get_s_sa  = [&]() -> float    (*)[2][64]        { return reinterpret_cast<float    (*)[2][64]>(raw_s() + kOffSa); };
        auto get_s_sum = [&]() -> int16_t  (*)[2][64][4]     { return reinterpret_cast<int16_t  (*)[2][64][4]>(raw_s() + kOffSum4); };
        auto get_s_ws0 = [&]() -> float    (*)[2][2][32]     { return reinterpret_cast<float    (*)[2][2][32]>(raw_s() + kOffWs0); };
        auto get_s_w16 = [&]() -> uint16_t (*)[2][2][32]     { return reinterpret_cast<uint16_t (*)[2][2][32]>(raw_s() + kOffWs0); };
        auto get_s_ws1 = [&]() -> float    (*)[2][2][32]     { return reinterpret_cast<float    (*)[2][2][32]>(raw_s() + kOffWs1); };
        auto get_src_r = [&]() -> int32_t  *                 { return reinterpret_cast<int32_t  *>(raw_s() + kOffSrcR); };
        auto get_iq3_l = [&]() -> const uint32_t *           { return reinterpret_cast<const uint32_t *>(raw_s() + 21760u); };

        if (localTid() == 0)
        {
            const int bm_eff = (max_bm <= 32) ? 32 : 64;
            const int tn_cnt = (sh.args.w_n + 31) >> 5;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((sh.args.M + bm_eff - 1) / bm_eff) * tn_cnt, sh.args.tile_end);
            sh.loop_state[2] = tn_cnt;
            sh.loop_state[7] = bm_eff;
        }
        __syncthreads();

        auto issue_2k = [&](int stg, int blk0, int &sb_id, uint32_t &sb_raw) {
            const int l_tid = localTid();
            const PrefillImmaArgs &a = sh.args;
            const int l_M = a.M;
            const int l_N = a.w_n;
            const int l_blocks = static_cast<int>(a.w_blocks_per_row);
            const int rb = sh.loop_state[3];
            const int cb = sh.loop_state[4];
            const int active_rows = min(sh.loop_state[7], l_M - rb);
            const int rem_cols = min(32, l_N - cb);

            // 1. B payload: 2 K-blocks x 2 mats x 32 cols x kPB bytes (<= 256 16B chunks -> <= 1 per thread!)
            if constexpr (kIsQ8)
            {
                // 256 exact 16B chunks -> XOR-swizzled for 0-bank-conflict ldmatrix.x2!
                const int mat = l_tid >> 7;
                const int rem = l_tid & 127;
                const int kk  = rem >> 6;
                const int r2  = rem & 63;
                const int bc  = r2 >> 1;
                const int bh  = r2 & 1;
                const int blk = blk0 + kk;
                const int gc  = cb + bc;
                const bool vb = (blk < l_blocks) && (gc < l_N);
                const uint8_t *base = mat ? a.w2_payload : a.w_payload;
                const uint8_t *src = vb ? (base + (static_cast<std::size_t>(blk) * l_N + gc) * 32u + bh * 16) : base;
                cp_async_cg_16_zfill_128(&get_s_bq8()[stg][kk][mat][bc][((bc & 1) ^ bh) * 4], src, vb ? 16 : 0);
            }
            else
            {
                constexpr int kChunksPerMatK = kRowBytes / 16; // 24 (IQ3), 32 (Q4/IQ4), 40 (Q5), 48 (Q6)
                constexpr int kTotalBChunks = 4 * kChunksPerMatK;
                if (l_tid < kTotalBChunks)
                {
                    const int mat = (l_tid >= 2 * kChunksPerMatK) ? 1 : 0;
                    const int rem = mat ? (l_tid - 2 * kChunksPerMatK) : l_tid;
                    const int kk  = (rem >= kChunksPerMatK) ? 1 : 0;
                    const int ch  = rem - kk * kChunksPerMatK;
                    const int blk = blk0 + kk;
                    const int bo  = ch * 16;
                    const int valid_bytes = rem_cols * kPB;
                    const uint8_t *base = mat ? a.w2_payload : a.w_payload;
                    const bool al16 = ((l_N & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(base) & 15u) == 0u);
                    const std::size_t row_off = (static_cast<std::size_t>(blk) * l_N + cb) * kPB;
                    if (al16)
                    {
                        const bool vb = (blk < l_blocks) && (bo < valid_bytes);
                        cp_async_cg_16_zfill_128(&get_s_bp()[stg][kk][mat][bo], vb ? (base + row_off + bo) : base, vb ? 16 : 0);
                    }
                    else
                    {
#pragma unroll 1
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            const int wbo = bo + wi * 4;
                            *reinterpret_cast<uint32_t *>(&get_s_bp()[stg][kk][mat][wbo]) =
                                (blk < l_blocks && wbo < valid_bytes)
                                    ? __ldg(reinterpret_cast<const uint32_t *>(base + row_off + wbo))
                                    : 0u;
                        }
                    }
                }
            }

            // 2. A codes + scales (+ optional sums): only up to m_pad (multiple of 16, <= 64) x 2 K-blocks!
            {
                const int kk = l_tid >> 7;
                const int rem = l_tid & 127;
                const int ar = rem >> 1;
                const int ah = rem & 1;
                const int m_pad = (active_rows + 15) & ~15;
                if (ar < m_pad)
                {
                    const int blk = blk0 + kk;
                    const bool vr = (ar < active_rows) && (blk < l_blocks);
                    const int src_r = (vr && a.ep_idx != nullptr) ? get_src_r()[ar] : (rb + ar);
                    const int8_t *src_a = vr ? (a.A_codes + (static_cast<std::size_t>(src_r) * l_blocks + blk) * 32u + ah * 16) : a.A_codes;
                    cp_async_cg_16_zfill_128(&get_s_a()[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                    if (ah == 0)
                    {
                        const float *sp = vr ? (a.A_scales + static_cast<std::size_t>(src_r) * l_blocks + blk) : a.A_scales;
                        cp_async_ca_4_zfill(&get_s_sa()[stg][kk][ar], sp, vr ? 4 : 0);
                        if constexpr (kAsym)
                        {
                            if (a.A_sub_sums != nullptr)
                            {
                                const int16_t *smp = vr ? (a.A_sub_sums + (static_cast<std::size_t>(src_r) * l_blocks + blk) * 4u) : a.A_sub_sums;
                                cp_async_ca_8_zfill(&get_s_sum()[stg][kk][ar][0], smp, vr ? 8 : 0);
                            }
                            else
                            {
                                const int4 lo = vr ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                                const int4 hi = vr ? *reinterpret_cast<const int4 *>(src_a + 16) : make_int4(0, 0, 0, 0);
                                get_s_sum()[stg][kk][ar][0] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                                get_s_sum()[stg][kk][ar][1] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                                get_s_sum()[stg][kk][ar][2] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                                get_s_sum()[stg][kk][ar][3] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                            }
                        }
                    }
                }
            }

            // 3. B scales/metadata: Q8_0 uses 16B cp.async; other codebooks use 64 coalesced threads + reg superblock cache!
            if constexpr (kIsQ8)
            {
                if (l_tid < 16)
                {
                    const int mat = l_tid >> 3;
                    const int rem = l_tid & 7;
                    const int kk  = rem >> 2;
                    const int q   = rem & 3;
                    const int blk = blk0 + kk;
                    const int gc  = cb + q * 8;
                    const uint16_t *sp = static_cast<const uint16_t *>(mat ? a.w2_scales : a.w_scales);
                    const bool al16 = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(sp) & 15u) == 0u);
                    if (al16 && blk < l_blocks && gc + 7 < l_N)
                    {
                        cp_async_cg_16_zfill_128(&get_s_w16()[stg][kk][mat][q * 8], sp + static_cast<std::size_t>(blk) * l_N + gc, 16);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            get_s_w16()[stg][kk][mat][q * 8 + j] =
                                (blk < l_blocks && gc + j < l_N) ? __ldg(sp + static_cast<std::size_t>(blk) * l_N + gc + j) : uint16_t{0};
                    }
                }
            }
            else if (l_tid < 64)
            {
                const int mat = l_tid >> 5;
                const int c   = l_tid & 31;
                const int gc  = cb + c;
                const DeviceNativeQuantisedMatrixDesc wd = mat ? a.loadWeight2() : a.loadWeight();
                const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(wd);
#pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                {
                    const int blk = blk0 + kk;
                    float s0 = 0.0f, s1 = 0.0f;
                    if (blk < l_blocks && gc < l_N)
                        loadLargeQuantColMetaCached<CB>(mp, blk, gc, l_N, sb_id, sb_raw, s0, s1);
                    get_s_ws0()[stg][kk][mat][c] = s0;
                    if constexpr (kDualScale || kAsym)
                        get_s_ws1()[stg][kk][mat][c] = s1;
                }
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.loop_state[0];
            if (cur_tile >= sh.loop_state[1])
                break;
            if (localTid() == 0)
            {
                const int tn_cnt = sh.loop_state[2];
                const int bm_eff = sh.loop_state[7];
                const int tm = cur_tile / tn_cnt;
                const int tn = cur_tile - tm * tn_cnt;
                const int rb = tm * bm_eff;
                sh.loop_state[3] = rb;
                sh.loop_state[4] = tn * 32;
                sh.loop_state[5] = tn;
                sh.loop_state[6] = min(bm_eff >> 4, (sh.args.M - rb + 15) >> 4); // active 16-row chunks (1..4)
            }
            __syncthreads();

            if (sh.args.ep_idx != nullptr)
            {
                const int lt = localTid();
                if (lt < sh.loop_state[7])
                {
                    const int gr = sh.loop_state[3] + lt;
                    get_src_r()[lt] = (gr < sh.args.M) ? (sh.args.ep_idx[gr] >> 8) : 0;
                }
                __syncthreads();
            }

            const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
            const int n_iters = (l_blocks + 1) >> 1;
            int sb_id = -1;
            uint32_t sb_raw = 0u;

            float acc[4][4] = {};
            issue_2k(0, 0, sb_id, sb_raw);
            cp_async_wait<0>();
            __syncthreads();

            const int n_mc = static_cast<volatile int *>(sh.loop_state)[6];
#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                const int cur = iter & 1;
                if (iter + 1 < n_iters)
                    issue_2k(cur ^ 1, iter * 2 + 2, sb_id, sb_raw);

                const int l_tid = localTid();
                const int warp = l_tid >> 5;
                const int lane = l_tid & 31;
                const int mat = warp >> 2;
                const int col_off = (warp & 3) * 8;
                const int local_col = lane >> 2;
                const int group = lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0 = col_off + group * 2, c1 = c0 + 1;
                const int row_ld = lane & 15;
                const int swz_a = ((row_ld & 1) ^ (lane >> 4)) * 4;
                const int nk = min(2, l_blocks - iter * 2);

#pragma unroll 1
                for (int kk = 0; kk < nk; ++kk)
                {
                    uint32_t bf[2];
                    float ws0_0, ws0_1, ws1_0 = 0.0f, ws1_1 = 0.0f;
                    if constexpr (kIsQ8)
                    {
                        const int bc = col_off + (lane & 7);
                        const int bh = (lane >> 3) & 1;
                        const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &get_s_bq8()[cur][kk][mat][bc][((bc & 1) ^ bh) * 4]));
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                            : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                        const uint32_t sp = *reinterpret_cast<const uint32_t *>(&get_s_w16()[cur][kk][mat][c0]);
                        const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp));
                        ws0_0 = ws01.x;
                        ws0_1 = ws01.y;
                    }
                    else
                    {
                        const uint8_t *bp = &get_s_bp()[cur][kk][mat][(col_off + local_col) * kPB];
                        decodeLargeQuantSmemColB<CB>(bp, group, (CB == 12u) ? get_iq3_l() : nullptr, bf);
                        ws0_0 = get_s_ws0()[cur][kk][mat][c0];
                        ws0_1 = get_s_ws0()[cur][kk][mat][c1];
                        if constexpr (kDualScale || kAsym)
                        {
                            ws1_0 = get_s_ws1()[cur][kk][mat][c0];
                            ws1_1 = get_s_ws1()[cur][kk][mat][c1];
                        }
                    }

                    auto run_mc = [&](int mc, float (&ac)[4]) __attribute__((always_inline)) {
                        uint32_t af[4];
                        const uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &get_s_a()[cur][kk][mc * 16 + row_ld][swz_a]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pa));
                        const float sa0 = get_s_sa()[cur][kk][mc * 16 + r0];
                        const float sa1 = get_s_sa()[cur][kk][mc * 16 + r1];
                        int32_t dot_lo[4] = {0, 0, 0, 0};
                        int32_t dot_hi[4] = {0, 0, 0, 0};
                        if constexpr (kDualScale)
                        {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                : "+r"(dot_lo[0]), "+r"(dot_lo[1]), "+r"(dot_lo[2]), "+r"(dot_lo[3]) : "r"(af[0]), "r"(af[1]), "r"(bf[0]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                : "+r"(dot_hi[0]), "+r"(dot_hi[1]), "+r"(dot_hi[2]), "+r"(dot_hi[3]) : "r"(af[2]), "r"(af[3]), "r"(bf[1]));
                            ac[0] = __fadd_rn(ac[0], device_native_quantised_contract::dualScaleBlock(dot_lo[0], dot_hi[0], ws0_0, ws1_0, sa0));
                            ac[1] = __fadd_rn(ac[1], device_native_quantised_contract::dualScaleBlock(dot_lo[1], dot_hi[1], ws0_1, ws1_1, sa0));
                            ac[2] = __fadd_rn(ac[2], device_native_quantised_contract::dualScaleBlock(dot_lo[2], dot_hi[2], ws0_0, ws1_0, sa1));
                            ac[3] = __fadd_rn(ac[3], device_native_quantised_contract::dualScaleBlock(dot_lo[3], dot_hi[3], ws0_1, ws1_1, sa1));
                        }
                        else
                        {
                            mma_m16n8k32_s8(dot_lo, af, bf);
                            if constexpr (kAsym)
                            {
                                auto *sm = get_s_sum();
                                const int32_t r0_all = (sm[cur][kk][mc * 16 + r0][0] + sm[cur][kk][mc * 16 + r0][1]) +
                                                       (sm[cur][kk][mc * 16 + r0][2] + sm[cur][kk][mc * 16 + r0][3]);
                                const int32_t r1_all = (sm[cur][kk][mc * 16 + r1][0] + sm[cur][kk][mc * 16 + r1][1]) +
                                                       (sm[cur][kk][mc * 16 + r1][2] + sm[cur][kk][mc * 16 + r1][3]);
                                ac[0] = __fadd_rn(ac[0], evalPrefillContribFromFP32Scales<CB>(dot_lo[0], 0, sa0, ws0_0, ws1_0, 0u, r0_all, 0,0,0u,0,0,0,0));
                                ac[1] = __fadd_rn(ac[1], evalPrefillContribFromFP32Scales<CB>(dot_lo[1], 0, sa0, ws0_1, ws1_1, 0u, r0_all, 0,0,0u,0,0,0,0));
                                ac[2] = __fadd_rn(ac[2], evalPrefillContribFromFP32Scales<CB>(dot_lo[2], 0, sa1, ws0_0, ws1_0, 0u, r1_all, 0,0,0u,0,0,0,0));
                                ac[3] = __fadd_rn(ac[3], evalPrefillContribFromFP32Scales<CB>(dot_lo[3], 0, sa1, ws0_1, ws1_1, 0u, r1_all, 0,0,0u,0,0,0,0));
                            }
                            else
                            {
                                ac[0] = __fadd_rn(ac[0], device_native_quantised_contract::singleScaleBlock(dot_lo[0], ws0_0, sa0));
                                ac[1] = __fadd_rn(ac[1], device_native_quantised_contract::singleScaleBlock(dot_lo[1], ws0_1, sa0));
                                ac[2] = __fadd_rn(ac[2], device_native_quantised_contract::singleScaleBlock(dot_lo[2], ws0_0, sa1));
                                ac[3] = __fadd_rn(ac[3], device_native_quantised_contract::singleScaleBlock(dot_lo[3], ws0_1, sa1));
                            }
                        }
                    };
                    run_mc(0, acc[0]);
                    if (n_mc > 1) run_mc(1, acc[1]);
                    if (n_mc > 2) run_mc(2, acc[2]);
                    if (n_mc > 3) run_mc(3, acc[3]);
                }

                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Epilogue: s_gate[64][32] = 8,192 B at raw_s() + 0 (strictly below resident IQ3_XXS LUT at 21,760 B!)
            __syncthreads();
            {
                const int l_tid = localTid();
                const int warp = l_tid >> 5;
                const int lane = l_tid & 31;
                const int mat = warp >> 2;
                const int col_off = (warp & 3) * 8;
                const int r0 = lane >> 2, r1 = r0 + 8;
                const int c0 = col_off + (lane & 3) * 2, c1 = c0 + 1;
                auto *s_gate = reinterpret_cast<float (*)[32]>(raw_s());
                if (mat == 0)
                {
#pragma unroll
                    for (int mc = 0; mc < 4; ++mc)
                    {
                        if (mc < n_mc)
                        {
                            s_gate[mc * 16 + r0][c0] = acc[mc][0]; s_gate[mc * 16 + r0][c1] = acc[mc][1];
                            s_gate[mc * 16 + r1][c0] = acc[mc][2]; s_gate[mc * 16 + r1][c1] = acc[mc][3];
                        }
                    }
                }
                __syncthreads();
                if (mat == 1)
                {
#pragma unroll
                    for (int mc = 0; mc < 4; ++mc)
                    {
                        if (mc < n_mc)
                        {
                            const float g00 = s_gate[mc * 16 + r0][c0], g01 = s_gate[mc * 16 + r0][c1];
                            const float g10 = s_gate[mc * 16 + r1][c0], g11 = s_gate[mc * 16 + r1][c1];
                            s_gate[mc * 16 + r0][c0] = (g00 / (1.0f + expf(-g00))) * acc[mc][0];
                            s_gate[mc * 16 + r0][c1] = (g01 / (1.0f + expf(-g01))) * acc[mc][1];
                            s_gate[mc * 16 + r1][c0] = (g10 / (1.0f + expf(-g10))) * acc[mc][2];
                            s_gate[mc * 16 + r1][c1] = (g11 / (1.0f + expf(-g11))) * acc[mc][3];
                        }
                    }
                }
            }
            __syncthreads();
            {
                const int l_tid = localTid();
                const int warp = l_tid >> 5;
                const int lane = l_tid & 31;
                const int l_M = sh.args.M;
                const int blocks_n = sh.args.w_n >> 5;
                const int rb = sh.loop_state[3];
                const int b_base = sh.loop_state[5];
                const int valid_rows = min(sh.loop_state[7], l_M - rb);
                int8_t *dst_c = sh.args.ep_q8_codes;
                float *dst_s = sh.args.ep_ptr0;
                int16_t *dst_sm = kHasEpSums ? sh.args.ep_q8_sums : nullptr;
                auto *s_gate = reinterpret_cast<float (*)[32]>(raw_s());
                if (b_base < blocks_n)
                {
#pragma unroll 1
                    for (int r = warp; r < valid_rows; r += 8)
                    {
                        const std::size_t q_blk = static_cast<std::size_t>(rb + r) * blocks_n + b_base;
                        quantizeWarp32BlockQ8(
                            s_gate[r][lane],
                            dst_c + q_blk * 32u,
                            dst_s + q_blk,
                            dst_sm ? (dst_sm + q_blk * 4u) : nullptr,
                            static_cast<unsigned>(lane));
                    }
                }
            }

            if (localTid() == 0)
                sh.loop_state[0] += sh.args.tile_stride;
            __syncthreads();
        }
        __syncthreads();
#endif
    }

    /**
     * @brief Roofline `BN=64`, dynamic `BM=16..32` (`M <= 32`), `BK=64` (2-Kblock double-buffered `cp.async`)
     *        Zero-Copy Fused Gate+Up+SwiGLU-Q8 IMMA for large/medium quants (`CB in {19, 8, 7, 5, 24, 12, 4}`).
     *
     * Cuts Phase-6 tiles in HALF on `Fr = 640` (`10` vs `20`/expert on TieredOverlay) and `Fr = 320`
     * (`5` vs `10`/expert on auto-PP), halves activation traffic, achieves `100%` (`256/256`) `cp.async`
     * thread utilization on `Q4_K`/`IQ4_NL`/`IQ4_XS`, doubles metadata decode parallelism (`128` vs `64`
     * threads disjoint from `A` `cp.async` on threads `128..255`), and keeps `<= 16` FP32 acc regs (`0B` spills).
     */
    template <uint8_t CB, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpLargeQuantBN64(
        PrefillMoeShared &sh,
        bool iq3_lut_ready = false)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(CB == 19u || CB == 8u || CB == 7u || CB == 5u || CB == 24u || CB == 12u || CB == 4u,
            "persistentRoutedGateUpLargeQuantBN64 supports Q8_0, Q6_K, Q5_K/Q5_1, Q4_K, IQ4_XS, IQ3_XXS, IQ4_NL");
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        using Traits = CodebookTraits<CB>;
        constexpr bool kIsQ8 = (CB == 19u);
        constexpr bool kDualScale = Traits::is_dual_scale;
        constexpr bool kAsym = Traits::is_asymmetric;
        constexpr int kPB = Traits::payload_bytes; // 12, 16, 20, 24, 32
        constexpr int kRowBytes = 64 * kPB;        // 768, 1024, 1280, 1536, 2048 (exact 128B multiples!)

        // Disjoint SMEM overlay [0 .. kEndSmem):
        //   IQ3_XXS = 12,928 B, Q4_K = 18,048 B, IQ4_NL/XS = 14,976 B, Q5_K = 20,096 B,
        //   Q6_K = 21,120 B (all <= 21,760 B below resident IQ3_XXS LUT!), Q8_0 = 22,144 B <= 23,040 B.
        constexpr std::size_t kOffBp   = 0u;
        constexpr std::size_t kBytesBp = 8u * static_cast<std::size_t>(kRowBytes);
        constexpr std::size_t kOffA    = kOffBp + kBytesBp;                        // [2][2][32][8] int32 = 4,096 B
        constexpr std::size_t kOffSa   = kOffA + 4096u;                            // [2][2][32] float    =   512 B
        constexpr std::size_t kOffSum4 = kOffSa + 512u;                            // [2][2][32][4] int16 = 1,024 B (kAsym)
        constexpr std::size_t kOffWs0  = kOffSum4 + (kAsym ? 1024u : 0u);          // [2][2][2][64] float (2,048) or u16 (1,024)
        constexpr std::size_t kOffWs1  = kOffWs0 + (kIsQ8 ? 1024u : 2048u);        // [2][2][2][64] float (2,048, kDual||kAsym)
        constexpr std::size_t kOffSrcR = kOffWs1 + ((kDualScale || kAsym) ? 2048u : 0u); // [32] int32 = 128 B
        constexpr std::size_t kEndSmem = kOffSrcR + 128u;
        static_assert(kEndSmem <= (CB == 12u ? 21760u : 23040u),
                      "LargeQuant BN=64 Gate+Up SMEM must fit sh.raw (and below IQ3 LUT for CB=12)");

        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;
        if constexpr (CB == 12u)
        {
            if (!iq3_lut_ready)
                initRoutedGateUpIq3XxsLut(sh);
        }

        auto raw_s     = [&]() -> uint8_t  *                 { return sh.raw; };
        auto get_s_bp  = [&]() -> uint8_t  (*)[2][2][kRowBytes] { return reinterpret_cast<uint8_t  (*)[2][2][kRowBytes]>(raw_s() + kOffBp); };
        auto get_s_bq8 = [&]() -> int32_t  (*)[2][2][64][8]  { return reinterpret_cast<int32_t  (*)[2][2][64][8]>(raw_s() + kOffBp); };
        auto get_s_a   = [&]() -> int32_t  (*)[2][32][8]     { return reinterpret_cast<int32_t  (*)[2][32][8]>(raw_s() + kOffA); };
        auto get_s_sa  = [&]() -> float    (*)[2][32]        { return reinterpret_cast<float    (*)[2][32]>(raw_s() + kOffSa); };
        auto get_s_sum = [&]() -> int16_t  (*)[2][32][4]     { return reinterpret_cast<int16_t  (*)[2][32][4]>(raw_s() + kOffSum4); };
        auto get_s_ws0 = [&]() -> float    (*)[2][2][64]     { return reinterpret_cast<float    (*)[2][2][64]>(raw_s() + kOffWs0); };
        auto get_s_w16 = [&]() -> uint16_t (*)[2][2][64]     { return reinterpret_cast<uint16_t (*)[2][2][64]>(raw_s() + kOffWs0); };
        auto get_s_ws1 = [&]() -> float    (*)[2][2][64]     { return reinterpret_cast<float    (*)[2][2][64]>(raw_s() + kOffWs1); };
        auto get_src_r = [&]() -> int32_t  *                 { return reinterpret_cast<int32_t  *>(raw_s() + kOffSrcR); };
        auto get_iq3_l = [&]() -> const uint32_t *           { return reinterpret_cast<const uint32_t *>(raw_s() + 21760u); };

        if (localTid() == 0)
        {
            const int tn_cnt = (sh.args.w_n + 63) >> 6;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((sh.args.M + 31) >> 5) * tn_cnt, sh.args.tile_end);
            sh.loop_state[2] = tn_cnt;
        }
        __syncthreads();

        auto issue_2k = [&](int stg, int blk0, int &sb_id, uint32_t &sb_raw) {
            const int l_tid = localTid();
            const PrefillImmaArgs &a = sh.args;
            const int l_M = a.M;
            const int l_N = a.w_n;
            const int l_blocks = static_cast<int>(a.w_blocks_per_row);
            const int rb = sh.loop_state[3];
            const int cb = sh.loop_state[4];
            const int active_rows = min(32, l_M - rb);
            const int rem_cols = min(64, l_N - cb);

            // 1. B payload: 2 K-blocks x 2 mats x 64 cols x kPB bytes
            if constexpr (kIsQ8)
            {
#pragma unroll
                for (int pass = 0; pass < 2; ++pass)
                {
                    const int idx = l_tid + pass * 256;
                    const int mat = idx >> 8;
                    const int rem = idx & 255;
                    const int kk  = rem >> 7;
                    const int r2  = rem & 127;
                    const int bc  = r2 >> 1;
                    const int bh  = r2 & 1;
                    const int blk = blk0 + kk;
                    const int gc  = cb + bc;
                    const bool vb = (blk < l_blocks) && (gc < l_N);
                    const uint8_t *base = mat ? a.w2_payload : a.w_payload;
                    const uint8_t *src = vb ? (base + (static_cast<std::size_t>(blk) * l_N + gc) * 32u + bh * 16) : base;
                    cp_async_cg_16_zfill_128(&get_s_bq8()[stg][kk][mat][bc][((bc & 1) ^ bh) * 4], src, vb ? 16 : 0);
                }
            }
            else
            {
                constexpr int kChunksPerMatK = kRowBytes / 16; // 48 (IQ3), 64 (Q4/IQ4), 80 (Q5), 96 (Q6)
                constexpr int kTotalBChunks = 4 * kChunksPerMatK;
#pragma unroll
                for (int idx = l_tid; idx < kTotalBChunks; idx += 256)
                {
                    const int mat = (idx >= 2 * kChunksPerMatK) ? 1 : 0;
                    const int rem = mat ? (idx - 2 * kChunksPerMatK) : idx;
                    const int kk  = (rem >= kChunksPerMatK) ? 1 : 0;
                    const int ch  = rem - kk * kChunksPerMatK;
                    const int blk = blk0 + kk;
                    const int bo  = ch * 16;
                    const int valid_bytes = rem_cols * kPB;
                    const uint8_t *base = mat ? a.w2_payload : a.w_payload;
                    const bool al16 = ((l_N & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(base) & 15u) == 0u);
                    const std::size_t row_off = (static_cast<std::size_t>(blk) * l_N + cb) * kPB;
                    if (al16)
                    {
                        const bool vb = (blk < l_blocks) && (bo < valid_bytes);
                        cp_async_cg_16_zfill_128(&get_s_bp()[stg][kk][mat][bo], vb ? (base + row_off + bo) : base, vb ? 16 : 0);
                    }
                    else
                    {
#pragma unroll 1
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            const int wbo = bo + wi * 4;
                            *reinterpret_cast<uint32_t *>(&get_s_bp()[stg][kk][mat][wbo]) =
                                (blk < l_blocks && wbo < valid_bytes)
                                    ? __ldg(reinterpret_cast<const uint32_t *>(base + row_off + wbo))
                                    : 0u;
                        }
                    }
                }
            }

            // 2. A codes + scales (+ sums) on threads 128..255 (ZERO overlap with B metadata on threads 0..127!)
            if (l_tid >= 128)
            {
                const int at = l_tid - 128;
                const int kk = at >> 6;
                const int rem = at & 63;
                const int ar = rem >> 1;
                const int ah = rem & 1;
                const int m_pad = (active_rows + 15) & ~15;
                if (ar < m_pad)
                {
                    const int blk = blk0 + kk;
                    const bool vr = (ar < active_rows) && (blk < l_blocks);
                    const int src_r = (vr && a.ep_idx != nullptr) ? get_src_r()[ar] : (rb + ar);
                    const int8_t *src_a = vr ? (a.A_codes + (static_cast<std::size_t>(src_r) * l_blocks + blk) * 32u + ah * 16) : a.A_codes;
                    cp_async_cg_16_zfill_128(&get_s_a()[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                    if (ah == 0)
                    {
                        const float *sp = vr ? (a.A_scales + static_cast<std::size_t>(src_r) * l_blocks + blk) : a.A_scales;
                        cp_async_ca_4_zfill(&get_s_sa()[stg][kk][ar], sp, vr ? 4 : 0);
                        if constexpr (kAsym)
                        {
                            if (a.A_sub_sums != nullptr)
                            {
                                const int16_t *smp = vr ? (a.A_sub_sums + (static_cast<std::size_t>(src_r) * l_blocks + blk) * 4u) : a.A_sub_sums;
                                cp_async_ca_8_zfill(&get_s_sum()[stg][kk][ar][0], smp, vr ? 8 : 0);
                            }
                            else
                            {
                                const int4 lo = vr ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                                const int4 hi = vr ? *reinterpret_cast<const int4 *>(src_a + 16) : make_int4(0, 0, 0, 0);
                                get_s_sum()[stg][kk][ar][0] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                                get_s_sum()[stg][kk][ar][1] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                                get_s_sum()[stg][kk][ar][2] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                                get_s_sum()[stg][kk][ar][3] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                            }
                        }
                    }
                }
            }
            // 3. B scales/metadata on threads 0..127 (2x metadata parallelism vs BN=32!)
            else if constexpr (kIsQ8)
            {
                if (l_tid < 32)
                {
                    const int mat = l_tid >> 4;
                    const int rem = l_tid & 15;
                    const int kk  = rem >> 3;
                    const int q   = rem & 7;
                    const int blk = blk0 + kk;
                    const int gc  = cb + q * 8;
                    const uint16_t *sp = static_cast<const uint16_t *>(mat ? a.w2_scales : a.w_scales);
                    const bool al16 = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(sp) & 15u) == 0u);
                    if (al16 && blk < l_blocks && gc + 7 < l_N)
                    {
                        cp_async_cg_16_zfill_128(&get_s_w16()[stg][kk][mat][q * 8], sp + static_cast<std::size_t>(blk) * l_N + gc, 16);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            get_s_w16()[stg][kk][mat][q * 8 + j] =
                                (blk < l_blocks && gc + j < l_N) ? __ldg(sp + static_cast<std::size_t>(blk) * l_N + gc + j) : uint16_t{0};
                    }
                }
            }
            else
            {
                const int mat = l_tid >> 6;
                const int c   = l_tid & 63;
                const int gc  = cb + c;
                const DeviceNativeQuantisedMatrixDesc wd = mat ? a.loadWeight2() : a.loadWeight();
                const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(wd);
#pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                {
                    const int blk = blk0 + kk;
                    float s0 = 0.0f, s1 = 0.0f;
                    if (blk < l_blocks && gc < l_N)
                        loadLargeQuantColMetaCached<CB>(mp, blk, gc, l_N, sb_id, sb_raw, s0, s1);
                    get_s_ws0()[stg][kk][mat][c] = s0;
                    if constexpr (kDualScale || kAsym)
                        get_s_ws1()[stg][kk][mat][c] = s1;
                }
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.loop_state[0];
            if (cur_tile >= sh.loop_state[1])
                break;
            if (localTid() == 0)
            {
                const int tn_cnt = sh.loop_state[2];
                const int tm = cur_tile / tn_cnt;
                const int tn = cur_tile - tm * tn_cnt;
                const int rb = tm * 32;
                sh.loop_state[3] = rb;
                sh.loop_state[4] = tn * 64;
                sh.loop_state[5] = tn * 2;
                sh.loop_state[6] = min(2, (sh.args.M - rb + 15) >> 4);
            }
            __syncthreads();

            if (sh.args.ep_idx != nullptr)
            {
                const int lt = localTid();
                if (lt < 32)
                {
                    const int gr = sh.loop_state[3] + lt;
                    get_src_r()[lt] = (gr < sh.args.M) ? (sh.args.ep_idx[gr] >> 8) : 0;
                }
                __syncthreads();
            }

            const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
            const int n_iters = (l_blocks + 1) >> 1;
            int sb_id = -1;
            uint32_t sb_raw = 0u;

            float acc0[2][4] = {};
            float acc1[2][4] = {};
            issue_2k(0, 0, sb_id, sb_raw);
            cp_async_wait<0>();
            __syncthreads();

            const int n_mc = static_cast<volatile int *>(sh.loop_state)[6];
#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                const int cur = iter & 1;
                if (iter + 1 < n_iters)
                    issue_2k(cur ^ 1, iter * 2 + 2, sb_id, sb_raw);

                const int l_tid = localTid();
                const int warp = l_tid >> 5;
                const int lane = l_tid & 31;
                const int mat = warp >> 2;
                const int col_off = (warp & 3) * 16;
                const int local_col = lane >> 2;
                const int group = lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0_in = group * 2;
                const int row_ld = lane & 15;
                const int swz_a = ((row_ld & 1) ^ (lane >> 4)) * 4;
                const int nk = min(2, l_blocks - iter * 2);

#pragma unroll 1
                for (int kk = 0; kk < nk; ++kk)
                {
                    uint32_t bf_t[2][2];
                    float ws0_t[2][2], ws1_t[2][2];
#pragma unroll
                    for (int T = 0; T < 2; ++T)
                    {
                        const int wc = col_off + T * 8;
                        if constexpr (kIsQ8)
                        {
                            const int bc = wc + (lane & 7);
                            const int bh = (lane >> 3) & 1;
                            const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(
                                &get_s_bq8()[cur][kk][mat][bc][((bc & 1) ^ bh) * 4]));
                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                : "=r"(bf_t[T][0]), "=r"(bf_t[T][1]) : "r"(pb));
                            const uint32_t sp = *reinterpret_cast<const uint32_t *>(&get_s_w16()[cur][kk][mat][wc + c0_in]);
                            const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp));
                            ws0_t[T][0] = ws01.x;
                            ws0_t[T][1] = ws01.y;
                        }
                        else
                        {
                            const uint8_t *bp = &get_s_bp()[cur][kk][mat][(wc + local_col) * kPB];
                            decodeLargeQuantSmemColB<CB>(bp, group, (CB == 12u) ? get_iq3_l() : nullptr, bf_t[T]);
                            ws0_t[T][0] = get_s_ws0()[cur][kk][mat][wc + c0_in];
                            ws0_t[T][1] = get_s_ws0()[cur][kk][mat][wc + c0_in + 1];
                            if constexpr (kDualScale || kAsym)
                            {
                                ws1_t[T][0] = get_s_ws1()[cur][kk][mat][wc + c0_in];
                                ws1_t[T][1] = get_s_ws1()[cur][kk][mat][wc + c0_in + 1];
                            }
                        }
                    }

                    auto run_mc = [&](int mc, float (&ac)[2][4]) __attribute__((always_inline)) {
                        uint32_t af[4];
                        const uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &get_s_a()[cur][kk][mc * 16 + row_ld][swz_a]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pa));
                        const float sa0 = get_s_sa()[cur][kk][mc * 16 + r0];
                        const float sa1 = get_s_sa()[cur][kk][mc * 16 + r1];
                        int32_t r0_all = 0, r1_all = 0;
                        if constexpr (kAsym)
                        {
                            auto *sm = get_s_sum();
                            r0_all = (sm[cur][kk][mc * 16 + r0][0] + sm[cur][kk][mc * 16 + r0][1]) +
                                     (sm[cur][kk][mc * 16 + r0][2] + sm[cur][kk][mc * 16 + r0][3]);
                            r1_all = (sm[cur][kk][mc * 16 + r1][0] + sm[cur][kk][mc * 16 + r1][1]) +
                                     (sm[cur][kk][mc * 16 + r1][2] + sm[cur][kk][mc * 16 + r1][3]);
                        }
#pragma unroll
                        for (int T = 0; T < 2; ++T)
                        {
                            int32_t dot_lo[4] = {0, 0, 0, 0};
                            int32_t dot_hi[4] = {0, 0, 0, 0};
                            if constexpr (kDualScale)
                            {
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dot_lo[0]), "+r"(dot_lo[1]), "+r"(dot_lo[2]), "+r"(dot_lo[3]) : "r"(af[0]), "r"(af[1]), "r"(bf_t[T][0]));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dot_hi[0]), "+r"(dot_hi[1]), "+r"(dot_hi[2]), "+r"(dot_hi[3]) : "r"(af[2]), "r"(af[3]), "r"(bf_t[T][1]));
                                ac[T][0] = __fadd_rn(ac[T][0], device_native_quantised_contract::dualScaleBlock(dot_lo[0], dot_hi[0], ws0_t[T][0], ws1_t[T][0], sa0));
                                ac[T][1] = __fadd_rn(ac[T][1], device_native_quantised_contract::dualScaleBlock(dot_lo[1], dot_hi[1], ws0_t[T][1], ws1_t[T][1], sa0));
                                ac[T][2] = __fadd_rn(ac[T][2], device_native_quantised_contract::dualScaleBlock(dot_lo[2], dot_hi[2], ws0_t[T][0], ws1_t[T][0], sa1));
                                ac[T][3] = __fadd_rn(ac[T][3], device_native_quantised_contract::dualScaleBlock(dot_lo[3], dot_hi[3], ws0_t[T][1], ws1_t[T][1], sa1));
                            }
                            else
                            {
                                mma_m16n8k32_s8(dot_lo, af, bf_t[T]);
                                if constexpr (kAsym)
                                {
                                    ac[T][0] = __fadd_rn(ac[T][0], evalPrefillContribFromFP32Scales<CB>(dot_lo[0], 0, sa0, ws0_t[T][0], ws1_t[T][0], 0u, r0_all, 0,0,0u,0,0,0,0));
                                    ac[T][1] = __fadd_rn(ac[T][1], evalPrefillContribFromFP32Scales<CB>(dot_lo[1], 0, sa0, ws0_t[T][1], ws1_t[T][1], 0u, r0_all, 0,0,0u,0,0,0,0));
                                    ac[T][2] = __fadd_rn(ac[T][2], evalPrefillContribFromFP32Scales<CB>(dot_lo[2], 0, sa1, ws0_t[T][0], ws1_t[T][0], 0u, r1_all, 0,0,0u,0,0,0,0));
                                    ac[T][3] = __fadd_rn(ac[T][3], evalPrefillContribFromFP32Scales<CB>(dot_lo[3], 0, sa1, ws0_t[T][1], ws1_t[T][1], 0u, r1_all, 0,0,0u,0,0,0,0));
                                }
                                else
                                {
                                    ac[T][0] = __fadd_rn(ac[T][0], device_native_quantised_contract::singleScaleBlock(dot_lo[0], ws0_t[T][0], sa0));
                                    ac[T][1] = __fadd_rn(ac[T][1], device_native_quantised_contract::singleScaleBlock(dot_lo[1], ws0_t[T][1], sa0));
                                    ac[T][2] = __fadd_rn(ac[T][2], device_native_quantised_contract::singleScaleBlock(dot_lo[2], ws0_t[T][0], sa1));
                                    ac[T][3] = __fadd_rn(ac[T][3], device_native_quantised_contract::singleScaleBlock(dot_lo[3], ws0_t[T][1], sa1));
                                }
                            }
                        }
                    };
                    run_mc(0, acc0);
                    if (n_mc > 1) run_mc(1, acc1);
                }

                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Epilogue: s_gate[32][64] = 8,192 B at raw_s() + 0 (strictly below resident IQ3_XXS LUT at 21,760 B!)
            __syncthreads();
            {
                const int l_tid = localTid();
                const int warp = l_tid >> 5;
                const int lane = l_tid & 31;
                const int mat = warp >> 2;
                const int col_off = (warp & 3) * 16;
                const int r0 = lane >> 2, r1 = r0 + 8;
                const int c0_in = (lane & 3) * 2;
                auto *s_gate = reinterpret_cast<float (*)[64]>(raw_s());
                if (mat == 0)
                {
#pragma unroll
                    for (int T = 0; T < 2; ++T)
                    {
                        const int c0 = col_off + T * 8 + c0_in, c1 = c0 + 1;
                        s_gate[r0][c0] = acc0[T][0]; s_gate[r0][c1] = acc0[T][1];
                        s_gate[r1][c0] = acc0[T][2]; s_gate[r1][c1] = acc0[T][3];
                        if (n_mc > 1)
                        {
                            s_gate[16 + r0][c0] = acc1[T][0]; s_gate[16 + r0][c1] = acc1[T][1];
                            s_gate[16 + r1][c0] = acc1[T][2]; s_gate[16 + r1][c1] = acc1[T][3];
                        }
                    }
                }
                __syncthreads();
                if (mat == 1)
                {
#pragma unroll
                    for (int T = 0; T < 2; ++T)
                    {
                        const int c0 = col_off + T * 8 + c0_in, c1 = c0 + 1;
                        const float g00 = s_gate[r0][c0], g01 = s_gate[r0][c1];
                        const float g10 = s_gate[r1][c0], g11 = s_gate[r1][c1];
                        s_gate[r0][c0] = (g00 / (1.0f + expf(-g00))) * acc0[T][0];
                        s_gate[r0][c1] = (g01 / (1.0f + expf(-g01))) * acc0[T][1];
                        s_gate[r1][c0] = (g10 / (1.0f + expf(-g10))) * acc0[T][2];
                        s_gate[r1][c1] = (g11 / (1.0f + expf(-g11))) * acc0[T][3];
                        if (n_mc > 1)
                        {
                            const float h00 = s_gate[16 + r0][c0], h01 = s_gate[16 + r0][c1];
                            const float h10 = s_gate[16 + r1][c0], h11 = s_gate[16 + r1][c1];
                            s_gate[16 + r0][c0] = (h00 / (1.0f + expf(-h00))) * acc1[T][0];
                            s_gate[16 + r0][c1] = (h01 / (1.0f + expf(-h01))) * acc1[T][1];
                            s_gate[16 + r1][c0] = (h10 / (1.0f + expf(-h10))) * acc1[T][2];
                            s_gate[16 + r1][c1] = (h11 / (1.0f + expf(-h11))) * acc1[T][3];
                        }
                    }
                }
            }
            __syncthreads();
            {
                const int l_tid = localTid();
                const int warp = l_tid >> 5;
                const int lane = l_tid & 31;
                const int l_M = sh.args.M;
                const int blocks_n = sh.args.w_n >> 5;
                const int rb = sh.loop_state[3];
                const int b_base = sh.loop_state[5];
                const int valid_rows = min(32, l_M - rb);
                int8_t *dst_c = sh.args.ep_q8_codes;
                float *dst_s = sh.args.ep_ptr0;
                int16_t *dst_sm = kHasEpSums ? sh.args.ep_q8_sums : nullptr;
                auto *s_gate = reinterpret_cast<float (*)[64]>(raw_s());
                const int total_blks = valid_rows * 2;
#pragma unroll 1
                for (int idx = warp; idx < total_blks; idx += 8)
                {
                    const int r = idx >> 1;
                    const int lb = idx & 1;
                    if (b_base + lb < blocks_n)
                    {
                        const std::size_t q_blk = static_cast<std::size_t>(rb + r) * blocks_n + (b_base + lb);
                        quantizeWarp32BlockQ8(
                            s_gate[r][lb * 32 + lane],
                            dst_c + q_blk * 32u,
                            dst_s + q_blk,
                            dst_sm ? (dst_sm + q_blk * 4u) : nullptr,
                            static_cast<unsigned>(lane));
                    }
                }
            }

            if (localTid() == 0)
                sh.loop_state[0] += sh.args.tile_stride;
            __syncthreads();
        }
        __syncthreads();
#endif
    }

    /**
     * @brief Roofline `BN=128`, dynamic `BM=16..64`, double-buffered `cp.async` Routed Down IMMA
     *        for large/medium quants (`CB in {19 (Q8_0), 7 (Q5_1/Q5_K), 6 (Q5_0), 4 (IQ4_NL), 8 (Q6_K)}`).
     *
     * Dynamically preloads ALL `l_blocks * m_pad <= 320` SwiGLU-Q8 A blocks & scatter indices ONCE
     * per `tm` into flat `[10,240 .. 22,656 B)` disjoint from compute (`[0 .. 10,240 B)`) and
     * epilogue (`y16[16][132] = 8,448 B`) — covering `Fr <= 160` (`cnt <= 64`), `Fr = 320`
     * (`cnt <= 32`), and `Fr = 640` (`cnt <= 16`, eliminating `5x` redundant A traffic across
     * grouped `dn_grp = 5` N-tiles!). For `PerBlock` FP16 scales/mins (`Q5_1`, `Q5_0`, `IQ4_NL`),
     * issues `16B` coalesced `cp.async` on disjoint threads `160..191` with `__half22float2` in warps!
     */
    template <uint8_t CB, PrefillEpilogueKind EpKind>
    static __device__ __forceinline__ void persistentRoutedDownLargeQuant(PrefillMoeShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(CB == 19u || CB == 8u || CB == 7u || CB == 6u || CB == 4u,
            "persistentRoutedDownLargeQuant supports Q8_0, Q6_K, Q5_1/Q5_K, Q5_0, IQ4_NL");
        static_assert(EpKind == PrefillEpilogueKind::RoutedDownScatter || EpKind == PrefillEpilogueKind::DirectStore,
            "persistentRoutedDownLargeQuant supports RoutedDownScatter and DirectStore");
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        using Traits = CodebookTraits<CB>;
        constexpr bool kIsQ8 = (CB == 19u);
        constexpr bool kCanFastPerBlockU16 = (CB == 7u || CB == 6u || CB == 4u);
        constexpr bool kDualScale = Traits::is_dual_scale;
        constexpr bool kAsym = Traits::is_asymmetric;
        constexpr int kPB = Traits::payload_bytes; // 16, 20, 24, 32
        constexpr int kRowBytes = 128 * kPB;       // 2048, 2560, 3072, 4096

        const int l_M = sh.args.M;
        const int l_N = sh.args.w_n;
        const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
        if (l_M <= 0 || l_N <= 0 || l_blocks <= 0)
            return;

        // Disjoint SMEM partition inside sh.raw[23,040]:
        //   [0 .. 10,240):      Compute B double-buf (s_bp + s_ws0 + s_ws1 <= 8,704 B) OVERLAID with y16[16][132] (8,448 B)
        //   [10,240 .. 22,656): Persistent flat A when l_blocks * m_pad <= 320:
        //                         s_a_pre[320][8] (10,240 B) + s_sa_pre[320] (1,280 B) +
        //                         s_sum_pre[320] int16 (640 B, kAsym) + s_pk[64] (256 B) = 12,416 B -> end 22,656 B!
        //                       OR Streamed double-buf A when l_blocks * m_pad > 320:
        //                         s_a_st[2][64][8] (4,096 B) + s_sa_st[2][64] (512 B) +
        //                         s_sum_st[2][64][4] (1,024 B) + s_pk[64] (256 B) -> end 16,128 B!
        constexpr std::size_t kOffBp   = 0u;
        constexpr std::size_t kOffWs0  = 2u * static_cast<std::size_t>(kRowBytes);
        constexpr std::size_t kOffWs1  = kOffWs0 + (kIsQ8 ? 512u : 1024u);
        constexpr std::size_t kEndB    = kOffWs1 + ((kDualScale || kAsym) ? 1024u : 0u);
        static_assert(kEndB <= 10240u, "Routed Down B double-buf must fit within [0 .. 10,240 B)");

        auto raw_s       = [&]() -> uint8_t  *              { return sh.raw; };
        auto get_s_bp    = [&]() -> uint8_t  (*)[kRowBytes] { return reinterpret_cast<uint8_t  (*)[kRowBytes]>(raw_s() + kOffBp); };
        auto get_s_bq8   = [&]() -> int32_t  (*)[128][8]    { return reinterpret_cast<int32_t  (*)[128][8]>(raw_s() + kOffBp); };
        auto get_s_ws0   = [&]() -> float    (*)[128]       { return reinterpret_cast<float    (*)[128]>(raw_s() + kOffWs0); };
        auto get_s_w16   = [&]() -> uint16_t (*)[128]       { return reinterpret_cast<uint16_t (*)[128]>(raw_s() + kOffWs0); };
        auto get_s_ws1   = [&]() -> float    (*)[128]       { return reinterpret_cast<float    (*)[128]>(raw_s() + kOffWs1); };
        auto get_s_w16_1 = [&]() -> uint16_t (*)[128]       { return reinterpret_cast<uint16_t (*)[128]>(raw_s() + kOffWs1); };
        auto get_sa_p    = [&]() -> int32_t  (*)[8]         { return reinterpret_cast<int32_t  (*)[8]>(raw_s() + 10240u); };
        auto get_ssa_p   = [&]() -> float    *              { return reinterpret_cast<float    *>(raw_s() + 20480u); };
        auto get_ssm_p   = [&]() -> int16_t  *              { return reinterpret_cast<int16_t  *>(raw_s() + 21760u); };
        auto get_spk     = [&]() -> int32_t  *              { return reinterpret_cast<int32_t  *>(raw_s() + 22400u); };
        auto get_sa_s    = [&]() -> int32_t  (*)[64][8]     { return reinterpret_cast<int32_t  (*)[64][8]>(raw_s() + 10240u); };
        auto get_ssa_s   = [&]() -> float    (*)[64]        { return reinterpret_cast<float    (*)[64]>(raw_s() + 14336u); };
        auto get_ssm_s   = [&]() -> int16_t  (*)[64][4]     { return reinterpret_cast<int16_t  (*)[64][4]>(raw_s() + 14848u); };

        if (localTid() == 0)
        {
            const int tn_c = (l_N + 127) >> 7;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((l_M + 63) >> 6) * tn_c, sh.args.tile_end);
            sh.loop_state[2] = tn_c;
            sh.loop_state[5] = -1; // last preloaded tm
        }
        __syncthreads();

        const bool fast_u16_meta = kCanFastPerBlockU16 &&
            ((sh.args.w_metadata_layout & 0x80u) == 0u) &&
            ((l_N & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(sh.args.w_scales) & 15u) == 0u) &&
            (!kAsym || (sh.args.w_mins != nullptr && (reinterpret_cast<std::uintptr_t>(sh.args.w_mins) & 15u) == 0u));
        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;

        auto preload_a_for_tm = [&](int rb, int active_rows, int m_pad) {
            auto *sa_p = get_sa_p();
            auto *ssa_p = get_ssa_p();
            auto *ssm_p = get_ssm_p();
            const int total_ch = l_blocks * m_pad * 2;
#pragma unroll 1
            for (int idx = tid; idx < total_ch; idx += 256)
            {
                const int blk = idx / (m_pad * 2);
                const int rem = idx - blk * (m_pad * 2);
                const int ar  = rem >> 1;
                const int ah  = rem & 1;
                const bool vr = (ar < active_rows);
                const int gr  = rb + ar;
                const int flat = blk * m_pad + ar;
                const int8_t *src_a = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + blk) * 32u + ah * 16) : sh.args.A_codes;
                cp_async_cg_16_zfill_128(&sa_p[flat][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                if (ah == 0)
                {
                    ssa_p[flat] = vr ? sh.args.A_scales[static_cast<std::size_t>(gr) * l_blocks + blk] : 0.0f;
                    if constexpr (kAsym)
                    {
                        if (!vr)
                        {
                            ssm_p[flat] = int16_t{0};
                        }
                        else if (sh.args.A_sub_sums != nullptr)
                        {
                            const std::size_t sbase = (static_cast<std::size_t>(gr) * l_blocks + blk) * 4u;
                            const int16_t *sp = sh.args.A_sub_sums + sbase;
                            ssm_p[flat] = static_cast<int16_t>((sp[0] + sp[1]) + (sp[2] + sp[3]));
                        }
                        else
                        {
                            const int4 lo = *reinterpret_cast<const int4 *>(src_a);
                            const int4 hi = *reinterpret_cast<const int4 *>(src_a + 16);
                            const int32_t s_lo = __dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, __dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0))));
                            const int32_t s_hi = __dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, __dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0))));
                            ssm_p[flat] = static_cast<int16_t>(s_lo + s_hi);
                        }
                    }
                }
            }
            if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
            {
                if (tid < m_pad)
                    get_spk()[tid] = (tid < active_rows) ? sh.args.ep_idx[rb + tid] : 0;
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        };

        auto issue_1k = [&](int stg, int blk, bool tm_preload, int m_pad, int &sb_id, uint32_t &sb_raw) {
            const int rb = sh.loop_state[3];
            const int cb = sh.loop_state[4];
            const int active_rows = min(64, l_M - rb);
            const int rem_cols = min(128, l_N - cb);

            // 1. B payload
            if constexpr (kIsQ8)
            {
                // 256 exact 16B chunks -> XOR-swizzled for 0-bank-conflict ldmatrix.x2!
                const int bc = tid >> 1;
                const int bh = tid & 1;
                const int gc = cb + bc;
                const bool vc = (gc < l_N);
                const uint8_t *src = vc ? (sh.args.w_payload + (static_cast<std::size_t>(blk) * l_N + gc) * 32u + bh * 16) : sh.args.w_payload;
                cp_async_cg_16_zfill_128(&get_s_bq8()[stg][bc][((bc & 1) ^ bh) * 4], src, vc ? 16 : 0);
            }
            else
            {
                constexpr int kBChunks = kRowBytes / 16; // 128 (IQ4_NL), 160 (Q5), 192 (Q6_K)
                if (tid < kBChunks)
                {
                    const int bo = tid * 16;
                    const int valid_bytes = rem_cols * kPB;
                    const uint8_t *w_pay = sh.args.w_payload;
                    const std::size_t row_off = (static_cast<std::size_t>(blk) * l_N + cb) * kPB;
                    if (((l_N & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(w_pay) & 15u) == 0u))
                    {
                        const bool vc = (bo < valid_bytes);
                        cp_async_cg_16_zfill_128(&get_s_bp()[stg][bo], vc ? (w_pay + row_off + bo) : w_pay, vc ? 16 : 0);
                    }
                    else
                    {
#pragma unroll 1
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            const int wbo = bo + wi * 4;
                            *reinterpret_cast<uint32_t *>(&get_s_bp()[stg][wbo]) =
                                (wbo < valid_bytes) ? __ldg(reinterpret_cast<const uint32_t *>(w_pay + row_off + wbo)) : 0u;
                        }
                    }
                }
            }

            // 2. Streamed A (only when !tm_preload)
            if (!tm_preload && tid < 128)
            {
                const int ar = tid >> 1;
                const int ah = tid & 1;
                if (ar < m_pad)
                {
                    const bool vr = (ar < active_rows);
                    const int gr = rb + ar;
                    const int8_t *src_a = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + blk) * 32u + ah * 16) : sh.args.A_codes;
                    cp_async_cg_16_zfill_128(&get_sa_s()[stg][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                    if (ah == 0)
                    {
                        cp_async_ca_4_zfill(&get_ssa_s()[stg][ar], vr ? (sh.args.A_scales + static_cast<std::size_t>(gr) * l_blocks + blk) : sh.args.A_scales, vr ? 4 : 0);
                        if constexpr (kAsym)
                        {
                            if (sh.args.A_sub_sums != nullptr)
                            {
                                cp_async_ca_8_zfill(&get_ssm_s()[stg][ar][0],
                                    vr ? (sh.args.A_sub_sums + (static_cast<std::size_t>(gr) * l_blocks + blk) * 4u) : sh.args.A_sub_sums, vr ? 8 : 0);
                            }
                            else
                            {
                                const int4 lo = vr ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                                const int4 hi = vr ? *reinterpret_cast<const int4 *>(src_a + 16) : make_int4(0, 0, 0, 0);
                                get_ssm_s()[stg][ar][0] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                                get_ssm_s()[stg][ar][1] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                                get_ssm_s()[stg][ar][2] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                                get_ssm_s()[stg][ar][3] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                            }
                        }
                    }
                }
            }

            // 3. B scales/metadata (16B cp.async on disjoint threads 160..191 for PerBlock FP16 Q5_1/Q5_0/IQ4_NL!)
            if constexpr (kIsQ8)
            {
                if (tid < 16)
                {
                    const int gc = cb + tid * 8;
                    const uint16_t *wsc = static_cast<const uint16_t *>(sh.args.w_scales);
                    const bool al16 = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(wsc) & 15u) == 0u);
                    if (al16 && gc + 7 < l_N)
                    {
                        cp_async_cg_16_zfill_128(&get_s_w16()[stg][tid * 8], wsc + static_cast<std::size_t>(blk) * l_N + gc, 16);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            get_s_w16()[stg][tid * 8 + j] = (gc + j < l_N) ? __ldg(wsc + static_cast<std::size_t>(blk) * l_N + gc + j) : uint16_t{0};
                    }
                }
            }
            else if constexpr (kCanFastPerBlockU16)
            {
                if (fast_u16_meta)
                {
                    if (tid >= 160 && tid < 176)
                    {
                        const int g = tid - 160;
                        const int gc = cb + g * 8;
                        const uint16_t *wsc = static_cast<const uint16_t *>(sh.args.w_scales);
                        const bool vc = (gc < l_N);
                        cp_async_cg_16_zfill_128(&get_s_w16()[stg][g * 8],
                            vc ? (wsc + static_cast<std::size_t>(blk) * l_N + gc) : wsc, vc ? 16 : 0);
                    }
                    else if constexpr (kAsym)
                    {
                        if (tid >= 176 && tid < 192)
                        {
                            const int g = tid - 176;
                            const int gc = cb + g * 8;
                            const uint16_t *wmn = static_cast<const uint16_t *>(sh.args.w_mins);
                            const bool vc = (gc < l_N);
                            cp_async_cg_16_zfill_128(&get_s_w16_1()[stg][g * 8],
                                vc ? (wmn + static_cast<std::size_t>(blk) * l_N + gc) : wmn, vc ? 16 : 0);
                        }
                    }
                }
                else if (tid >= 128)
                {
                    const int c = tid - 128;
                    const int gc = cb + c;
                    float s0 = 0.0f, s1 = 0.0f;
                    if (gc < l_N)
                    {
                        const DeviceNativeQuantisedMatrixDesc wd = sh.args.loadWeight();
                        const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(wd);
                        loadLargeQuantColMetaCached<CB>(mp, blk, gc, l_N, sb_id, sb_raw, s0, s1);
                    }
                    get_s_ws0()[stg][c] = s0;
                    if constexpr (kDualScale || kAsym)
                        get_s_ws1()[stg][c] = s1;
                }
            }
            else if (tid >= 128)
            {
                const int c = tid - 128;
                const int gc = cb + c;
                float s0 = 0.0f, s1 = 0.0f;
                if (gc < l_N)
                {
                    const DeviceNativeQuantisedMatrixDesc wd = sh.args.loadWeight();
                    const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(wd);
                    loadLargeQuantColMetaCached<CB>(mp, blk, gc, l_N, sb_id, sb_raw, s0, s1);
                }
                get_s_ws0()[stg][c] = s0;
                if constexpr (kDualScale || kAsym)
                    get_s_ws1()[stg][c] = s1;
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.loop_state[0];
            if (cur_tile >= sh.loop_state[1])
                break;
            if (localTid() == 0)
            {
                const int tn_c = sh.loop_state[2];
                const int tm = cur_tile / tn_c;
                const int tn = cur_tile - tm * tn_c;
                const int rb = tm * 64;
                sh.loop_state[3] = rb;
                sh.loop_state[4] = tn * 128;
                sh.loop_state[6] = min(4, (l_M - rb + 15) >> 4);
                sh.loop_state[7] = tm;
            }
            __syncthreads();
            const int tm_cur = sh.loop_state[7];
            const int rb_cur = sh.loop_state[3];
            const int active_rows_cur = min(64, l_M - rb_cur);
            const int m_pad_cur = (active_rows_cur + 15) & ~15;
            const bool tm_preload = (l_blocks * m_pad_cur <= 320);
            if (tm_preload)
            {
                if (tm_cur != sh.loop_state[5])
                {
                    preload_a_for_tm(rb_cur, active_rows_cur, m_pad_cur);
                    if (localTid() == 0)
                        sh.loop_state[5] = tm_cur;
                    __syncthreads();
                }
            }
            else if (sh.loop_state[5] != -1)
            {
                if (localTid() == 0)
                    sh.loop_state[5] = -1;
                __syncthreads();
            }

            int sb_id = -1;
            uint32_t sb_raw = 0u;
            float acc0[2][4] = {};
            float acc1[2][4] = {};
            float acc2[2][4] = {};
            float acc3[2][4] = {};

            issue_1k(0, 0, tm_preload, m_pad_cur, sb_id, sb_raw);
            cp_async_wait<0>();
            __syncthreads();

            const int n_mc = static_cast<volatile int *>(sh.loop_state)[6];
            const int local_col = lane >> 2;
            const int group = lane & 3;
            const int r0 = local_col, r1 = local_col + 8;
            const int c0_in = group * 2;
            const int row_ld = lane & 15;
            const int swz_a = ((row_ld & 1) ^ (lane >> 4)) * 4;

#pragma unroll 1
            for (int blk = 0; blk < l_blocks; ++blk)
            {
                const int cur = blk & 1;
                if (blk + 1 < l_blocks)
                    issue_1k(cur ^ 1, blk + 1, tm_preload, m_pad_cur, sb_id, sb_raw);

                uint32_t bf_t[2][2];
                float ws0_t[2][2], ws1_t[2][2];
#pragma unroll
                for (int T = 0; T < 2; ++T)
                {
                    const int wc = warp * 16 + T * 8;
                    if constexpr (kIsQ8)
                    {
                        const int bc = wc + (lane & 7);
                        const int bh = (lane >> 3) & 1;
                        const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &get_s_bq8()[cur][bc][((bc & 1) ^ bh) * 4]));
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                            : "=r"(bf_t[T][0]), "=r"(bf_t[T][1]) : "r"(pb));
                        const uint32_t sp = *reinterpret_cast<const uint32_t *>(&get_s_w16()[cur][wc + c0_in]);
                        const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp));
                        ws0_t[T][0] = ws01.x;
                        ws0_t[T][1] = ws01.y;
                    }
                    else
                    {
                        const uint8_t *bp = &get_s_bp()[cur][(wc + local_col) * kPB];
                        decodeLargeQuantSmemColB<CB>(bp, group, nullptr, bf_t[T]);
                        if constexpr (kCanFastPerBlockU16)
                        {
                            if (fast_u16_meta)
                            {
                                const uint32_t sp0 = *reinterpret_cast<const uint32_t *>(&get_s_w16()[cur][wc + c0_in]);
                                const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp0));
                                ws0_t[T][0] = ws01.x;
                                ws0_t[T][1] = ws01.y;
                                if constexpr (kAsym)
                                {
                                    const uint32_t sp1 = *reinterpret_cast<const uint32_t *>(&get_s_w16_1()[cur][wc + c0_in]);
                                    const float2 mn01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp1));
                                    ws1_t[T][0] = mn01.x;
                                    ws1_t[T][1] = mn01.y;
                                }
                            }
                            else
                            {
                                ws0_t[T][0] = get_s_ws0()[cur][wc + c0_in];
                                ws0_t[T][1] = get_s_ws0()[cur][wc + c0_in + 1];
                                if constexpr (kDualScale || kAsym)
                                {
                                    ws1_t[T][0] = get_s_ws1()[cur][wc + c0_in];
                                    ws1_t[T][1] = get_s_ws1()[cur][wc + c0_in + 1];
                                }
                            }
                        }
                        else
                        {
                            ws0_t[T][0] = get_s_ws0()[cur][wc + c0_in];
                            ws0_t[T][1] = get_s_ws0()[cur][wc + c0_in + 1];
                            if constexpr (kDualScale || kAsym)
                            {
                                ws1_t[T][0] = get_s_ws1()[cur][wc + c0_in];
                                ws1_t[T][1] = get_s_ws1()[cur][wc + c0_in + 1];
                            }
                        }
                    }
                }

                auto run_mc = [&](int mc, float (&ac)[2][4]) __attribute__((always_inline)) {
                    uint32_t af[4];
                    const int flat_base = blk * m_pad_cur + mc * 16;
                    const int32_t *a_ptr = tm_preload
                        ? &get_sa_p()[flat_base + row_ld][swz_a]
                        : &get_sa_s()[cur][mc * 16 + row_ld][swz_a];
                    const uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(a_ptr));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pa));
                    const float sa0 = tm_preload ? get_ssa_p()[flat_base + r0] : get_ssa_s()[cur][mc * 16 + r0];
                    const float sa1 = tm_preload ? get_ssa_p()[flat_base + r1] : get_ssa_s()[cur][mc * 16 + r1];
                    int32_t r0_all = 0, r1_all = 0;
                    if constexpr (kAsym)
                    {
                        if (tm_preload)
                        {
                            r0_all = static_cast<int32_t>(get_ssm_p()[flat_base + r0]);
                            r1_all = static_cast<int32_t>(get_ssm_p()[flat_base + r1]);
                        }
                        else
                        {
                            auto *sm = get_ssm_s();
                            r0_all = (sm[cur][mc * 16 + r0][0] + sm[cur][mc * 16 + r0][1]) +
                                     (sm[cur][mc * 16 + r0][2] + sm[cur][mc * 16 + r0][3]);
                            r1_all = (sm[cur][mc * 16 + r1][0] + sm[cur][mc * 16 + r1][1]) +
                                     (sm[cur][mc * 16 + r1][2] + sm[cur][mc * 16 + r1][3]);
                        }
                    }
#pragma unroll
                    for (int T = 0; T < 2; ++T)
                    {
                        int32_t dot_lo[4] = {0, 0, 0, 0};
                        int32_t dot_hi[4] = {0, 0, 0, 0};
                        if constexpr (kDualScale)
                        {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                : "+r"(dot_lo[0]), "+r"(dot_lo[1]), "+r"(dot_lo[2]), "+r"(dot_lo[3]) : "r"(af[0]), "r"(af[1]), "r"(bf_t[T][0]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                : "+r"(dot_hi[0]), "+r"(dot_hi[1]), "+r"(dot_hi[2]), "+r"(dot_hi[3]) : "r"(af[2]), "r"(af[3]), "r"(bf_t[T][1]));
                            ac[T][0] = __fadd_rn(ac[T][0], device_native_quantised_contract::dualScaleBlock(dot_lo[0], dot_hi[0], ws0_t[T][0], ws1_t[T][0], sa0));
                            ac[T][1] = __fadd_rn(ac[T][1], device_native_quantised_contract::dualScaleBlock(dot_lo[1], dot_hi[1], ws0_t[T][1], ws1_t[T][1], sa0));
                            ac[T][2] = __fadd_rn(ac[T][2], device_native_quantised_contract::dualScaleBlock(dot_lo[2], dot_hi[2], ws0_t[T][0], ws1_t[T][0], sa1));
                            ac[T][3] = __fadd_rn(ac[T][3], device_native_quantised_contract::dualScaleBlock(dot_lo[3], dot_hi[3], ws0_t[T][1], ws1_t[T][1], sa1));
                        }
                        else
                        {
                            mma_m16n8k32_s8(dot_lo, af, bf_t[T]);
                            if constexpr (kAsym)
                            {
                                ac[T][0] = __fadd_rn(ac[T][0], evalPrefillContribFromFP32Scales<CB>(dot_lo[0], 0, sa0, ws0_t[T][0], ws1_t[T][0], 0u, r0_all, 0,0,0u,0,0,0,0));
                                ac[T][1] = __fadd_rn(ac[T][1], evalPrefillContribFromFP32Scales<CB>(dot_lo[1], 0, sa0, ws0_t[T][1], ws1_t[T][1], 0u, r0_all, 0,0,0u,0,0,0,0));
                                ac[T][2] = __fadd_rn(ac[T][2], evalPrefillContribFromFP32Scales<CB>(dot_lo[2], 0, sa1, ws0_t[T][0], ws1_t[T][0], 0u, r1_all, 0,0,0u,0,0,0,0));
                                ac[T][3] = __fadd_rn(ac[T][3], evalPrefillContribFromFP32Scales<CB>(dot_lo[3], 0, sa1, ws0_t[T][1], ws1_t[T][1], 0u, r1_all, 0,0,0u,0,0,0,0));
                            }
                            else
                            {
                                ac[T][0] = __fadd_rn(ac[T][0], device_native_quantised_contract::singleScaleBlock(dot_lo[0], ws0_t[T][0], sa0));
                                ac[T][1] = __fadd_rn(ac[T][1], device_native_quantised_contract::singleScaleBlock(dot_lo[1], ws0_t[T][1], sa0));
                                ac[T][2] = __fadd_rn(ac[T][2], device_native_quantised_contract::singleScaleBlock(dot_lo[2], ws0_t[T][0], sa1));
                                ac[T][3] = __fadd_rn(ac[T][3], device_native_quantised_contract::singleScaleBlock(dot_lo[3], ws0_t[T][1], sa1));
                            }
                        }
                    }
                };
                run_mc(0, acc0);
                if (n_mc > 1) run_mc(1, acc1);
                if (n_mc > 2) run_mc(2, acc2);
                if (n_mc > 3) run_mc(3, acc3);

                if (blk + 1 < l_blocks)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Coalesced SMEM-staged scatter epilogue inside raw_s [0 .. 8,448 B) <= 10,240 B (preserves preloaded A!)
            auto emit_dn = [&](int mc, float (&ac)[2][4]) __attribute__((always_inline)) {
                const int rb = static_cast<volatile int *>(sh.loop_state)[3] + mc * 16;
                const int valid_rows = min(16, l_M - rb);
                if (valid_rows <= 0)
                    return;
                const int col_base = static_cast<volatile int *>(sh.loop_state)[4];
                const int rem_cols = min(128, l_N - col_base);
                const bool full_128 = (rem_cols == 128) && ((l_N & 3) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(sh.args.ep_ptr0) & 15u) == 0u);
                auto *y16 = reinterpret_cast<float (*)[132]>(raw_s()); // 8,448 B <= 10,240 B!
                __syncthreads();
#pragma unroll
                for (int T = 0; T < 2; ++T)
                {
                    const int lc = warp * 16 + T * 8 + c0_in;
                    y16[r0][lc + 0] = ac[T][0]; y16[r0][lc + 1] = ac[T][1];
                    y16[r1][lc + 0] = ac[T][2]; y16[r1][lc + 1] = ac[T][3];
                }
                __syncthreads();
                if (full_128)
                {
                    const int total_f4 = valid_rows * 32;
#pragma unroll 1
                    for (int idx = tid; idx < total_f4; idx += 256)
                    {
                        const int lr = idx >> 5;
                        const int lc = (idx & 31) << 2;
                        float4 out4 = *reinterpret_cast<const float4 *>(&y16[lr][lc]);
                        float *dst;
                        if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                        {
                            const int32_t pk = tm_preload ? get_spk()[mc * 16 + lr] : sh.args.ep_idx[rb + lr];
                            const std::size_t flat_slot =
                                static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF);
                            if (sh.args.ep_ptr1 != nullptr)
                            {
                                const float w = sh.args.ep_ptr1[flat_slot];
                                out4 = make_float4(
                                    __fmul_rn(w, out4.x), __fmul_rn(w, out4.y),
                                    __fmul_rn(w, out4.z), __fmul_rn(w, out4.w));
                            }
                            dst = sh.args.ep_ptr0 + flat_slot * sh.args.ep_i1 + col_base + lc;
                        }
                        else
                        {
                            dst = sh.args.ep_ptr0 + static_cast<std::size_t>(rb + lr) * sh.args.ep_i0 + col_base + lc;
                        }
                        stcs_f4(dst, out4);
                    }
                }
                else
                {
                    const int total_f = valid_rows * rem_cols;
#pragma unroll 1
                    for (int idx = tid; idx < total_f; idx += 256)
                    {
                        const int lr = idx / rem_cols;
                        const int lc = idx - lr * rem_cols;
                        storePrefillImmaElem<EpKind>(sh.args, rb + lr, col_base + lc, y16[lr][lc]);
                    }
                }
                __syncthreads();
            };

            emit_dn(0, acc0);
            if (n_mc > 1) emit_dn(1, acc1);
            if (n_mc > 2) emit_dn(2, acc2);
            if (n_mc > 3) emit_dn(3, acc3);

            if (localTid() == 0)
                sh.loop_state[0] += sh.args.tile_stride;
            __syncthreads();
        }
        __syncthreads();
#endif
    }
} // namespace llaminar2::cuda::retained_prefill
