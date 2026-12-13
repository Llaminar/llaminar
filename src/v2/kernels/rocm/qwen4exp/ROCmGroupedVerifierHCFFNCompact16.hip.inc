/**
 * @file ROCmGroupedVerifierHCFFNCompact16.hip.inc
 * @brief L1I-compact, 0-spill, PRIV=0, RMax=16 persistent cooperative MI50 (`gfx906`)
 *        megakernel for canonical QFN grouped MTP verification (`M in 9..16`, `H = 2560`,
 *        `R = 320`, `E = 512`, `top_k = 10`, `Fr = 160`, `Fs = 160`, `gdim = 60`, `FP16` router).
 *
 * Structural advances over monolithic `groupedVerifierHCFFNKernel` (`30,250` ISA lines,
 * `~200 KB` `.text`, `345` SGPR spills) while strictly preserving 0-ULP serial-M1 equivalence:
 *   - Eliminates all dead fallback codegen (FP32/BF16 router, fallback HC prefix/down/up,
 *     portable Top-K, non-hybrid32 P5, fallback Down/P7) and loads late-phase pointers via
 *     `phaseKernargField<Inv, T, offsetof(...)>()` (`0` VGPR spills, `PRIV = 0`, `~3x` fewer
 *     SGPR spills across all codebooks).
 *   - Phase 4bc: Zero-51KB-staging 40-CTA Scalar-K$ Shared Gate+Up+SwiGLU+Q8 (`Q8_0`/`Q6_K`,
 *     `32` cols x `2` rows/CTA) directly producing `shared_q8`/`shared_meta` (eliminating
 *     `2.05 MB` L2->LDS staging, `shared_sw_tmp`, and post-Bar4bc quantization) overlapped with
 *     16-CTA exact 512 Top-K.
 *   - Phase 5: Zero-atomic Multi-Round Wave-Split Scalar-K$ (`480` 2W-Pair + `<=120` 8W-Oct /
 *     `<=240` 4W-Quad -> eliminates the `80`-block Tier-3 straggler cliff across all codebooks)
 *     plus 0-spill rolling `Pipe = 5` `IQ2_XXS` surgery (`ds_read` before `s_load`, 1-SGPR `mtx`).
 *   - Phase 6: Unified Dynamic LPT Chunked `1HT` Direct Down (`40` waves per `<= 8`-row chunk,
 *     `<= 4` for `Q6_K`/`IQ2_S`/`IQ2_XS`, 1 KB `lds_q2_lut` for `Q2_0`), splitting hot
 *     `count > 8` experts across `80+` waves with zero tail skew and `~60 KB` `.text` (`59..62` VGPRs).
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024Common.hip.inc"
#include "kernels/rocm/common/ROCmKernargField.h"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /**
     * @brief Zero-51KB-staging 40-CTA 16-wave 32-col x 2-row Scalar-K$ Shared Gate+Up+SwiGLU+Q8.
     *
     * Runs on `bid < 5 * ((live + 1) >> 1)` (`<= 40` CTAs for `live <= 16`). Each wave owns one
     * exact K-partition (`5` blocks) with `lanes 0..31 = Gate` and `lanes 32..63 = Up`. Produces
     * 0-ULP serial-M1 bit-identical `shared_q8`/`shared_meta` directly (plus optional
     * `shared_gate_scratch`/`shared_up_scratch` when non-null).
     */
    template <int ShGuCB>
    __device__ __forceinline__ void fusedSharedGateUp32Col2RowScalarK16(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int bid,
        int live,
        const std::int8_t *mixed_q8,
        const float2 *mixed_meta,
        float *lds_fold, // >= 2 * 1024 floats = 8,192 B
        std::int8_t *shared_q8,
        float2 *shared_meta,
        float *shared_gate_scratch,
        float *shared_up_scratch) noexcept
    {
        using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
        using SmemU8 = const U8 __attribute__((address_space(4))) *;
        using SmemU1 = const std::uint32_t __attribute__((address_space(4))) *;

        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15 = exact K-part p
        const int wlane = tid & 63;
        const bool is_up = (wlane >= 32);
        const int cl = wlane & 31;
        const int rg = bid / 5;
        const int blk = bid - rg * 5;
        const int col = (blk << 5) + cl;
        const int r0 = rg << 1;
        const int rc = (live - r0 < 2) ? (live - r0) : 2;
        const auto *s_q8 = toPrefixSmemPtr(mixed_q8);
        const auto *s_mt = toPrefixSmemPtr(mixed_meta);
        const int b0 = wave * 5;
        const std::uint32_t cu = static_cast<std::uint32_t>(col);
        float a[2]{};

        if constexpr (ShGuCB == 19)
        {
            const std::uint8_t *wp_base = is_up ? up_desc.payload : gate_desc.payload;
            const auto *ws_base = reinterpret_cast<const std::uint16_t *>(is_up ? up_desc.scales : gate_desc.scales);
            auto ldQ8 = [&](int bk, uint4 &wa, uint4 &wb, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::size_t lin = static_cast<std::size_t>(bk) * 160u + cu;
                wa = fast_cb::loadG4<false>(wp_base + (lin << 5u));
                wb = fast_cb::loadG4<false>(wp_base + ((lin << 5u) | 16u));
                sv = fast_cb::loadG16<false>(ws_base + lin);
            };
            auto csQ8 = [&](int bk, const uint4 &wa, const uint4 &wb, std::uint16_t sv) __attribute__((always_inline)) {
                const float wsf = __half2float(__ushort_as_half(sv));
                const std::uint32_t qbo = static_cast<std::uint32_t>(bk) * 32u;
                const std::uint32_t mbo = static_cast<std::uint32_t>(bk) * 8u;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    if (r < rc)
                    {
                        const std::uint32_t rr = static_cast<std::uint32_t>(r0 + r);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + rr * 2560u + qbo);
                        const std::uint32_t mtx_u = *reinterpret_cast<SmemU1>(s_mt + rr * 640u + mbo);
                        int dv = prefixSignedDot4SV(xq[0], wa.x, 0);
                        dv = prefixSignedDot4SV(xq[1], wa.y, dv);
                        dv = prefixSignedDot4SV(xq[2], wa.z, dv);
                        dv = prefixSignedDot4SV(xq[3], wa.w, dv);
                        dv = prefixSignedDot4SV(xq[4], wb.x, dv);
                        dv = prefixSignedDot4SV(xq[5], wb.y, dv);
                        dv = prefixSignedDot4SV(xq[6], wb.z, dv);
                        dv = prefixSignedDot4SV(xq[7], wb.w, dv);
                        a[r] = device_fp32_contract::add(
                            a[r], device_native_quantised_contract::singleScaleBlock(dv, wsf, __uint_as_float(mtx_u)));
                    }
                }
            };
            uint4 w0a{}, w0b{}, w1a{}, w1b{}, w2a{}, w2b{};
            std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
            ldQ8(b0 + 0, w0a, w0b, s0);
            ldQ8(b0 + 1, w1a, w1b, s1);
            ldQ8(b0 + 2, w2a, w2b, s2);
            csQ8(b0 + 0, w0a, w0b, s0); ldQ8(b0 + 3, w0a, w0b, s0);
            csQ8(b0 + 1, w1a, w1b, s1); ldQ8(b0 + 4, w1a, w1b, s1);
            csQ8(b0 + 2, w2a, w2b, s2);
            csQ8(b0 + 3, w0a, w0b, s0);
            csQ8(b0 + 4, w1a, w1b, s1);
        }
        else if constexpr (ShGuCB == 8)
        {
            const auto up_g = fast_cb::hoistUniformPlanes(gate_desc, 160u);
            const auto up_u = fast_cb::hoistUniformPlanes(up_desc, 160u);
            const int sb_phase = static_cast<int>(is_up ? up_u.sb_phase : up_g.sb_phase);
            const std::uint8_t *p_mat = is_up ? up_u.payload : up_g.payload;
            const auto *s_mat = static_cast<const std::uint8_t *>(is_up ? up_u.scales : up_g.scales);
            const auto *m_mat = static_cast<const std::uint8_t *>(is_up ? up_u.mins : up_g.mins);
            const int sb0 = (b0 + sb_phase) >> 3;
            const int sb1 = (b0 + 4 + sb_phase) >> 3;
            const std::uint16_t d0h = ldG64L1_16(m_mat, (static_cast<std::uint32_t>(sb0) * 160u + cu) * 2u);
            const std::uint16_t d1h = (sb1 != sb0)
                ? ldG64L1_16(m_mat, (static_cast<std::uint32_t>(sb1) * 160u + cu) * 2u)
                : d0h;
            const float d0 = __half2float(__ushort_as_half(d0h));
            const float d1 = __half2float(__ushort_as_half(d1h));
            auto ldQ6 = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint16_t &cw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 160u + cu;
                const std::uint32_t off = lin * 24u;
                p0v = ldG64A1_4(p_mat, off);
                p1v = ldG64A1_2(p_mat, off + 16u);
                cw = ldG64L1_16(s_mat, lin * 2u);
            };
            auto csQ6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint16_t cw) __attribute__((always_inline)) {
                const float df = (((bk + sb_phase) >> 3) == sb0) ? d0 : d1;
                const float s_lo = device_fp32_contract::multiply(
                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                const float s_hi = device_fp32_contract::multiply(
                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                const std::int32_t w0 = fast_cb::decodeQ6Word(p0v.x, p1v.x & 0xFFu);
                const std::int32_t w1 = fast_cb::decodeQ6Word(p0v.y, (p1v.x >> 8u) & 0xFFu);
                const std::int32_t w2 = fast_cb::decodeQ6Word(p0v.z, (p1v.x >> 16u) & 0xFFu);
                const std::int32_t w3 = fast_cb::decodeQ6Word(p0v.w, (p1v.x >> 24u) & 0xFFu);
                const std::int32_t w4 = fast_cb::decodeQ6Word(p0v.x >> 4u, p1v.y & 0xFFu);
                const std::int32_t w5 = fast_cb::decodeQ6Word(p0v.y >> 4u, (p1v.y >> 8u) & 0xFFu);
                const std::int32_t w6 = fast_cb::decodeQ6Word(p0v.z >> 4u, (p1v.y >> 16u) & 0xFFu);
                const std::int32_t w7 = fast_cb::decodeQ6Word(p0v.w >> 4u, (p1v.y >> 24u) & 0xFFu);
                const std::uint32_t qbo = static_cast<std::uint32_t>(bk) * 32u;
                const std::uint32_t mbo = static_cast<std::uint32_t>(bk) * 8u;
#pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    if (r < rc)
                    {
                        const std::uint32_t rr = static_cast<std::uint32_t>(r0 + r);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + rr * 2560u + qbo);
                        const std::uint32_t mtx_u = *reinterpret_cast<SmemU1>(s_mt + rr * 640u + mbo);
                        int dlo = prefixSignedDot4SV(xq[0], static_cast<std::uint32_t>(w0), 0);
                        dlo = prefixSignedDot4SV(xq[1], static_cast<std::uint32_t>(w1), dlo);
                        dlo = prefixSignedDot4SV(xq[2], static_cast<std::uint32_t>(w2), dlo);
                        dlo = prefixSignedDot4SV(xq[3], static_cast<std::uint32_t>(w3), dlo);
                        int dhi = prefixSignedDot4SV(xq[4], static_cast<std::uint32_t>(w4), 0);
                        dhi = prefixSignedDot4SV(xq[5], static_cast<std::uint32_t>(w5), dhi);
                        dhi = prefixSignedDot4SV(xq[6], static_cast<std::uint32_t>(w6), dhi);
                        dhi = prefixSignedDot4SV(xq[7], static_cast<std::uint32_t>(w7), dhi);
                        a[r] = device_fp32_contract::add(
                            a[r], device_native_quantised_contract::dualScaleBlock(
                                      dlo, dhi, s_lo, s_hi, __uint_as_float(mtx_u)));
                    }
                }
            };
            uint4 p0a{}, p0b{};
            uint2 p1a{}, p1b{};
            std::uint16_t cwa = 0u, cwb = 0u;
            ldQ6(b0 + 0, p0a, p1a, cwa);
            ldQ6(b0 + 1, p0b, p1b, cwb); csQ6(b0 + 0, p0a, p1a, cwa);
            ldQ6(b0 + 2, p0a, p1a, cwa); csQ6(b0 + 1, p0b, p1b, cwb);
            ldQ6(b0 + 3, p0b, p1b, cwb); csQ6(b0 + 2, p0a, p1a, cwa);
            ldQ6(b0 + 4, p0a, p1a, cwa); csQ6(b0 + 3, p0b, p1b, cwb);
            csQ6(b0 + 4, p0a, p1a, cwa);
        }

#pragma unroll
        for (int r = 0; r < 2; ++r)
        {
            if (r < rc)
                lds_fold[r * 1024 + wave * 64 + wlane] = a[r];
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        if (wave < rc)
        {
            const int rr = r0 + wave;
            const float *rp = lds_fold + wave * 1024 + wlane;
            float v = 0.0f;
#pragma unroll
            for (int p = 0; p < 16; p += 4)
            {
                float v0 = rp[(p + 0) * 64], v1 = rp[(p + 1) * 64];
                float v2 = rp[(p + 2) * 64], v3 = rp[(p + 3) * 64];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                v = rocm_native_quantised_accumulate_rn(v, v0);
                v = rocm_native_quantised_accumulate_rn(v, v1);
                v = rocm_native_quantised_accumulate_rn(v, v2);
                v = rocm_native_quantised_accumulate_rn(v, v3);
            }
            const float uv = __shfl_xor(v, 32, 64);
            if (!is_up)
            {
                const std::size_t eoff = static_cast<std::size_t>(rr) * 160u + static_cast<std::size_t>(col);
                const std::size_t boff = static_cast<std::size_t>(rr) * 5u + static_cast<std::size_t>(blk);
                if (__builtin_expect(shared_gate_scratch != nullptr, 0))
                    shared_gate_scratch[eoff] = v;
                if (__builtin_expect(shared_up_scratch != nullptr, 0))
                    shared_up_scratch[eoff] = uv;
                const float sw = rocm::decode_equivalent::swigluValue(v, uv);
                quantizeBlock32MoE1024(sw, shared_q8, shared_meta, eoff, boff);
            }
        }
    }

    /**
     * @brief 0-spill rolling `Pipe = 5` `IQ2_XXS` (`CB == 15`) Scalar-K$ core (`lanes 0..31 = Gate`,
     *        `lanes 32..63 = Up`):
     *        - Keeps only `uint2 pv[5]` (`10` VGPRs -> `0` VGPR spills!), refilling each slot
     *          immediately after consuming it (`5 x 8 B = 40 B/lane` in flight across K).
     *        - Issues all `8` LDS reads (`iq2_p32_lds` + `iq2_s32_lds`) BEFORE `s_load_dwordx8`
     *          (`xq`) and `s_load_dword` (`mtx` only — 1 SGPR!) so `lgkmcnt` never serializes
     *          scalar K$ fetches behind LDS weight decode.
     */
    template <int RMax>
    __device__ __forceinline__ void wave32ColIQ2XXSRollingPipe5(
        bool is_up,
        int wlane,
        int n_parts_u,
        int sub_u,
        bool store_parts_u,
        int row_stride_u,
        const fast_cb::UniformMatrixPlanes &up_g,
        const fast_cb::UniformMatrixPlanes &up_u,
        int col,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *mixed_q8_g,
        const float2 *mixed_meta_g,
        float (&lo_out)[RMax],
        float *tile_lds,
        const std::uint32_t *iq2_p32_lds,
        const std::uint32_t *iq2_s32_lds) noexcept
    {
        using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
        using SmemU8 = const U8 __attribute__((address_space(4))) *;
        using SmemU1 = const std::uint32_t __attribute__((address_space(4))) *;

        const auto *s_q8_base = toPrefixSmemPtr(mixed_q8_g);
        const auto *s_mt_base = toPrefixSmemPtr(mixed_meta_g);
        constexpr std::uint32_t kN = 160u;
        const std::uint32_t col_u = static_cast<std::uint32_t>(col);
        const int n_blk = n_parts_u * 5;
        const int b_start = sub_u * n_blk;
        const std::uint32_t lin_base = static_cast<std::uint32_t>(b_start) * kN + col_u;
        const bool store_hi_u = store_parts_u && (sub_u > 0);
        const int slot_base_u = 1 + (sub_u - 1) * n_parts_u;

        const int sb_phase_i = static_cast<int>(is_up ? up_u.sb_phase : up_g.sb_phase);
        const int sb_u0 = (b_start + sb_phase_i) >> 3;
        const int sb_max = (b_start + n_blk - 1 + sb_phase_i) >> 3;
        const std::uint8_t *const p_mat = is_up ? up_u.payload : up_g.payload;
        const std::uint8_t *const m_mat = static_cast<const std::uint8_t *>(is_up ? up_u.mins : up_g.mins);

        const std::uint8_t *const p_base = p_mat + static_cast<std::size_t>(lin_base) * 8u;
        constexpr std::uint32_t kPStep = kN * 8u;
        const std::uint8_t *const m_base =
            m_mat + static_cast<std::size_t>(static_cast<std::uint32_t>(sb_u0) * kN + col_u) * 2u;
        constexpr std::uint32_t kMStep = kN * 2u;

#pragma unroll
        for (int r = 0; r < RMax; ++r) lo_out[r] = 0.0f;

        auto clampSb = [&](int sb) __attribute__((always_inline)) -> std::uint32_t {
            return static_cast<std::uint32_t>((sb <= sb_max ? sb : sb_max) - sb_u0);
        };

        std::uint16_t db_sb0 = ldG64L1_16(m_base, 0u);
        std::uint16_t db_sb1 = ldG64L1_16(m_base, clampSb(sb_u0 + 1) * kMStep);

        uint2 pv[5]{};
#pragma unroll
        for (int bi = 0; bi < 5; ++bi)
            pv[bi] = ldG64Nt2(p_base, static_cast<std::uint32_t>(bi) * kPStep);

#pragma unroll 1
        for (int pi = 0; pi < n_parts_u; ++pi)
        {
            const int bo0 = pi * 5;
            const int pi_sb0 = (b_start + bo0 + sb_phase_i) >> 3;
            const bool pi_non_nan =
                (__ballot(((db_sb0 & 0x7FFFu) > 0x7C00u) || ((db_sb1 & 0x7FFFu) > 0x7C00u)) == 0ull);
            const float d0 = __half2float(__ushort_as_half(db_sb0));
            const float d1 = __half2float(__ushort_as_half(db_sb1));
            const bool has_nxt = (pi + 1 < n_parts_u);
            if (has_nxt)
            {
                const int nxt_sb0 = (b_start + bo0 + 5 + sb_phase_i) >> 3;
                db_sb0 = ldG64L1_16(m_base, clampSb(nxt_sb0) * kMStep);
                db_sb1 = ldG64L1_16(m_base, clampSb(nxt_sb0 + 1) * kMStep);
            }

            float pacc[RMax]{};
#pragma unroll
            for (int bi = 0; bi < 5; ++bi)
            {
                const int b = b_start + bo0 + bi;
                const std::uint32_t idx_w = pv[bi].x;
                const std::uint32_t raw_signs = pv[bi].y;
                if (has_nxt)
                    pv[bi] = ldG64Nt2(p_base, static_cast<std::uint32_t>(bo0 + 5 + bi) * kPStep);

                const std::uint32_t g0 = iq2_p32_lds[idx_w & 0xFFu];
                const std::uint32_t g1 = iq2_p32_lds[(idx_w >> 8u) & 0xFFu];
                const std::uint32_t g2 = iq2_p32_lds[(idx_w >> 16u) & 0xFFu];
                const std::uint32_t g3 = iq2_p32_lds[(idx_w >> 24u) & 0xFFu];
                const std::uint32_t s0 = iq2_s32_lds[raw_signs & 0x7Fu];
                const std::uint32_t s1 = iq2_s32_lds[(raw_signs >> 8u) & 0x7Fu];
                const std::uint32_t s2 = iq2_s32_lds[(raw_signs >> 16u) & 0x7Fu];
                const std::uint32_t s3 = iq2_s32_lds[(raw_signs >> 24u) & 0x7Fu];

                const float cur_d = (((b + sb_phase_i) >> 3) == pi_sb0) ? d0 : d1;
                const std::uint32_t code = fast_cb::fastCode4FromSigns(raw_signs);
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code)), 0.25f);
                const float s_lo = fast_cb::fastPreparedHalfScale(raw_sc, pi_non_nan);

                std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                decodeIQ2Perm32Pair(g0 | s0, w0, w1);
                decodeIQ2Perm32Pair(g1 | s1, w2, w3);
                decodeIQ2Perm32Pair(g2 | s2, w4, w5);
                decodeIQ2Perm32Pair(g3 | s3, w6, w7);

                const std::uint32_t q8_boff = static_cast<std::uint32_t>(b) * 32u;
                const std::uint32_t mt_boff = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_base + sr * 2560u + q8_boff);
                        const std::uint32_t mtx_u = *reinterpret_cast<SmemU1>(s_mt_base + sr * 640u + mt_boff);
                        int dv = prefixSignedDot4SV(xq[0], w0, 0);
                        dv = prefixSignedDot4SV(xq[1], w1, dv);
                        dv = prefixSignedDot4SV(xq[2], w2, dv);
                        dv = prefixSignedDot4SV(xq[3], w3, dv);
                        dv = prefixSignedDot4SV(xq[4], w4, dv);
                        dv = prefixSignedDot4SV(xq[5], w5, dv);
                        dv = prefixSignedDot4SV(xq[6], w6, dv);
                        dv = prefixSignedDot4SV(xq[7], w7, dv);
                        pacc[r] = device_fp32_contract::add(
                            pacc[r], device_native_quantised_contract::singleScaleBlock(
                                         dv, s_lo, __uint_as_float(mtx_u)));
                    }
                }
            }

            if (store_hi_u)
            {
                const int slot_off = ((slot_base_u + pi) << 6) + wlane;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) tile_lds[r * row_stride_u + slot_off] = pacc[r];
            }
            else
            {
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) lo_out[r] = rocm_native_quantised_accumulate_rn(lo_out[r], pacc[r]);
            }
        }

        if (store_parts_u && sub_u == 0)
        {
#pragma unroll
            for (int r = 0; r < RMax; ++r)
                if (r < r_count) tile_lds[r * row_stride_u + wlane] = lo_out[r];
        }
    }

    /**
     * @brief Zero-atomic Multi-Round Wave-Split Scalar-K$ Phase 5 (`Fr = 160`, `gdim = 60`, `M <= 16`).
     *
     * Eliminates the Tier-3 `80`-block straggler cliff across all fast codebooks by splitting
     * `total_tiles` into balanced wave-split rounds (`<= 120`: 8W-Oct `10` blks; `<= 240`: 4W-Quad
     * `20` blks; `> 240`: 2W-Pair `40` blks for `480` tiles + tail round), with an exact runtime
     * LDS row-capacity guard falling back to 4W-Quad if ever exceeded.
     */
    template <int CB>
    __device__ __forceinline__ void runP5MultiRoundScalarK16(
        const DeviceMoEPlacementBankView &bank,
        int n_active,
        int bid,
        int tid,
        std::uint8_t *raw_lds,
        const std::uint16_t *csr_eid,
        const std::uint8_t *csr_cnt,
        const std::uint8_t *csr_off,
        const std::uint16_t *csr_slots,
        const std::int8_t *mixed_q8_g,
        const float2 *mixed_meta_g,
        const rocm_q8_residual::NativeDecoder &decoder,
        std::int8_t *routed_q8,
        float2 *routed_meta) noexcept
    {
        if (n_active <= 0)
            return;

        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int wlane = tid & 63;
        const bool is_up = (wlane >= 32);
        const int cl = wlane & 31;

        constexpr int kMultiRMax = (CB == 7 || CB == 4 || CB == 8 || CB == 13 || CB == 14 || CB == 24) ? 3 : 4;
        constexpr int kPipeC1 = (CB == 8 || CB == 19) ? 2 : 3;
        constexpr std::uint32_t kIQReserve =
            (CB == 13) ? 5120u : ((CB == 14) ? 2560u : ((CB == 15) ? 1536u : ((CB == 12) ? 1024u : 0u)));

        const std::uint32_t *iq3_eff = reinterpret_cast<const std::uint32_t *>(raw_lds);
        const std::uint32_t *iq2_p32_eff = reinterpret_cast<const std::uint32_t *>(raw_lds);
        const std::uint32_t *iq2_s32_eff = (CB == 13 || CB == 14 || CB == 15)
            ? reinterpret_cast<const std::uint32_t *>(raw_lds + ((CB == 13) ? 4096u : ((CB == 14) ? 2048u : 1024u)))
            : nullptr;

        if constexpr (CB == 12)
        {
            if (tid < 256)
                reinterpret_cast<std::uint32_t *>(raw_lds)[tid] = fast_cb::loadG32<false>(decoder.d_iq3xxs_grid + tid);
        }
        else if constexpr (CB == 13)
        {
            reinterpret_cast<std::uint32_t *>(raw_lds)[tid] = packIQ2Grid64ToPerm32(decoder.d_iq2s_grid[tid]);
            if (tid < 256)
                reinterpret_cast<std::uint32_t *>(raw_lds + 4096u)[tid] = packIQ2Sign8ToPerm32(static_cast<std::uint32_t>(tid));
        }
        else if constexpr (CB == 14)
        {
            if (tid < 512)
                reinterpret_cast<std::uint32_t *>(raw_lds)[tid] = packIQ2Grid64ToPerm32(decoder.d_iq2xs_grid[tid]);
            if (tid < 128)
            {
                const std::uint32_t s8 = static_cast<std::uint32_t>(tid) | ((__popc(static_cast<std::uint32_t>(tid)) & 1u) << 7u);
                reinterpret_cast<std::uint32_t *>(raw_lds + 2048u)[tid] = packIQ2Sign8ToPerm32(s8);
            }
        }
        else if constexpr (CB == 15)
        {
            if (tid < 256)
                reinterpret_cast<std::uint32_t *>(raw_lds)[tid] = packIQ2Grid64ToPerm32(decoder.d_iq2xxs_grid[tid]);
            if (tid < 128)
            {
                const std::uint32_t s8 = static_cast<std::uint32_t>(tid) | ((__popc(static_cast<std::uint32_t>(tid)) & 1u) << 7u);
                reinterpret_cast<std::uint32_t *>(raw_lds + 1024u)[tid] = packIQ2Sign8ToPerm32(s8);
            }
        }

        auto *ec_u = raw_lds + kIQReserve;                                                  // [160]
        auto *ec_r0rc = raw_lds + kIQReserve + 160u;                                        // [160]
        auto *n_ec_lds = reinterpret_cast<std::uint32_t *>(raw_lds + kIQReserve + 320u);
        auto *grp_row_off = reinterpret_cast<std::uint32_t *>(raw_lds + kIQReserve + 384u); // [16]
        auto *fold_base = reinterpret_cast<float *>(raw_lds + kIQReserve + 448u);
        constexpr int kMaxFoldRowsPair = static_cast<int>((64000u - kIQReserve - 448u) / (576u * 4u));

        auto divR = [](int cnt) __attribute__((always_inline)) -> int {
            if constexpr (kMultiRMax == 4) return cnt >> 2;
            else return (cnt * 43) >> 7; // exact cnt / 3 for cnt <= 16
        };

        if (wave == 0)
        {
            auto *tmp_off = reinterpret_cast<std::uint8_t *>(fold_base); // 576 B
            int totH = 0, totM = 0, tot1 = 0;
#pragma unroll 1
            for (int seg = 0; seg < 3; ++seg)
            {
                const int u = (seg << 6) + wlane;
                const int cnt = (u < n_active) ? static_cast<int>(csr_cnt[u]) : 0;
                const int full = divR(cnt);
                const int rem = cnt - full * kMultiRMax;
                const int fH = full, fM = (rem >= 2) ? 1 : 0, f1 = (rem == 1) ? 1 : 0;
                int sH = fH, sM = fM, s1 = f1;
#pragma unroll
                for (int d = 1; d < 64; d <<= 1)
                {
                    const int uH = __shfl_up(sH, d, 64), uM = __shfl_up(sM, d, 64), u1 = __shfl_up(s1, d, 64);
                    if (wlane >= d) { sH += uH; sM += uM; s1 += u1; }
                }
                tmp_off[u] = static_cast<std::uint8_t>(totH + (sH - fH));
                tmp_off[192 + u] = static_cast<std::uint8_t>(totM + (sM - fM));
                tmp_off[384 + u] = static_cast<std::uint8_t>(tot1 + (s1 - f1));
                totH += __shfl(sH, 63, 64);
                totM += __shfl(sM, 63, 64);
                tot1 += __shfl(s1, 63, 64);
            }
#pragma unroll 1
            for (int seg = 0; seg < 3; ++seg)
            {
                const int u = (seg << 6) + wlane;
                if (u < n_active)
                {
                    const int cnt = static_cast<int>(csr_cnt[u]);
                    const int full = divR(cnt);
                    const int rem = cnt - full * kMultiRMax;
                    const int oH = static_cast<int>(tmp_off[u]);
                    for (int k = 0; k < full; ++k)
                    {
                        ec_u[oH + k] = static_cast<std::uint8_t>(u);
                        ec_r0rc[oH + k] = static_cast<std::uint8_t>(((k * kMultiRMax) << 4) | kMultiRMax);
                    }
                    const int r0_rem = full * kMultiRMax;
                    if (rem >= 2)
                    {
                        const int idx = totH + static_cast<int>(tmp_off[192 + u]);
                        ec_u[idx] = static_cast<std::uint8_t>(u);
                        ec_r0rc[idx] = static_cast<std::uint8_t>((r0_rem << 4) | rem);
                    }
                    else if (rem == 1)
                    {
                        const int idx = totH + totM + static_cast<int>(tmp_off[384 + u]);
                        ec_u[idx] = static_cast<std::uint8_t>(u);
                        ec_r0rc[idx] = static_cast<std::uint8_t>((r0_rem << 4) | 1);
                    }
                }
            }
            if (wlane == 0)
                *n_ec_lds = static_cast<std::uint32_t>(totH + totM + tot1);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const int n_ec = __builtin_amdgcn_readfirstlane(static_cast<int>(*n_ec_lds));
        const int total_tiles = n_ec * 5;

        auto execCore = [&](int rt_tile, int n_parts_u, int sub_u, int row_stride_u,
                            float *tile_lds, int &blk_o, int &u_o, int &r0_o, int &rc_o) __attribute__((always_inline)) {
            const int ec = rt_tile / 5;
            blk_o = rt_tile - ec * 5;
            const int col_base = blk_o << 5;
            u_o = __builtin_amdgcn_readfirstlane(static_cast<int>(ec_u[ec]));
            const int pk = __builtin_amdgcn_readfirstlane(static_cast<int>(ec_r0rc[ec]));
            r0_o = pk >> 4;
            rc_o = pk & 15;
            const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(csr_eid[u_o]));
            const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
            const auto up_g = fast_cb::hoistUniformPlanes(ed.gate, 160u);
            const auto up_u = fast_cb::hoistUniformPlanes(ed.up, 160u);

            if (rc_o == 1)
            {
                const int sl = __builtin_amdgcn_readfirstlane(static_cast<int>(csr_slots[static_cast<int>(csr_off[u_o]) + r0_o]));
                int srows1[1] = {sl / 10};
                float lo1[1]{};
                if constexpr (CB == 15)
                {
                    wave32ColIQ2XXSRollingPipe5<1>(
                        is_up, wlane, n_parts_u, sub_u, true, row_stride_u,
                        up_g, up_u, col_base + cl, 1, srows1,
                        mixed_q8_g, mixed_meta_g, lo1, tile_lds, iq2_p32_eff, iq2_s32_eff);
                }
                else
                {
                    wave32ColGUScalarKCoreCompact<CB, 1, kPipeC1>(
                        is_up, wlane, n_parts_u, sub_u, true, row_stride_u,
                        up_g, up_u, col_base + cl, 160, 1, srows1,
                        mixed_q8_g, mixed_meta_g, iq3_eff, nullptr, lo1, tile_lds, iq2_p32_eff, iq2_s32_eff);
                }
            }
            else
            {
                int srowsM[kMultiRMax]{};
#pragma unroll
                for (int r = 0; r < kMultiRMax; ++r)
                {
                    if (r < rc_o)
                    {
                        const int sl = __builtin_amdgcn_readfirstlane(
                            static_cast<int>(csr_slots[static_cast<int>(csr_off[u_o]) + r0_o + r]));
                        srowsM[r] = sl / 10;
                    }
                }
                float loM[kMultiRMax]{};
                if constexpr (CB == 15)
                {
                    wave32ColIQ2XXSRollingPipe5<kMultiRMax>(
                        is_up, wlane, n_parts_u, sub_u, true, row_stride_u,
                        up_g, up_u, col_base + cl, rc_o, srowsM,
                        mixed_q8_g, mixed_meta_g, loM, tile_lds, iq2_p32_eff, iq2_s32_eff);
                }
                else
                {
                    wave32ColGUScalarKCoreCompact<CB, kMultiRMax, 2>(
                        is_up, wlane, n_parts_u, sub_u, true, row_stride_u,
                        up_g, up_u, col_base + cl, 160, rc_o, srowsM,
                        mixed_q8_g, mixed_meta_g, iq3_eff, nullptr, loM, tile_lds, iq2_p32_eff, iq2_s32_eff);
                }
            }
        };

        int done = 0;
#pragma unroll 1
        while (done < total_tiles)
        {
            const int rem = total_tiles - done;
            int wpt = (rem <= 120) ? 8 : ((rem <= 240) ? 4 : 2);
            int take = (wpt == 8) ? rem : ((wpt == 4) ? ((rem < 240) ? rem : 240) : ((rem < 480) ? rem : 480));
            int n_grp = 16 / wpt;
            int last_g = (take - 1) / 60;

            if (wave == 0 && wlane < n_grp)
            {
                const int g_bid = (wlane == last_g && (wlane & 1)) ? bid : ((wlane & 1) ? (59 - bid) : bid);
                const int lt = wlane * 60 + g_bid;
                int prc = 0;
                if (lt < take)
                {
                    const int ec = (done + lt) / 5;
                    prc = static_cast<int>(ec_r0rc[ec]) & 15;
                }
                int inc = prc;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1)
                {
                    const int up_v = __shfl_up(inc, d, 8);
                    if (wlane >= d) inc += up_v;
                }
                grp_row_off[wlane] = static_cast<std::uint32_t>(inc - prc);
                if (wlane == n_grp - 1) grp_row_off[8] = static_cast<std::uint32_t>(inc);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (__builtin_expect(wpt == 2 && __builtin_amdgcn_readfirstlane(static_cast<int>(grp_row_off[8])) > kMaxFoldRowsPair, 0))
            {
                wpt = 4;
                take = (rem < 240) ? rem : 240;
                n_grp = 4;
                last_g = (take - 1) / 60;
                if (wave == 0 && wlane < 4)
                {
                    const int g_bid = (wlane == last_g && (wlane & 1)) ? bid : ((wlane & 1) ? (59 - bid) : bid);
                    const int lt = wlane * 60 + g_bid;
                    int prc = (lt < take) ? (static_cast<int>(ec_r0rc[(done + lt) / 5]) & 15) : 0;
                    int inc = prc;
#pragma unroll
                    for (int d = 1; d < 4; d <<= 1)
                    {
                        const int up_v = __shfl_up(inc, d, 4);
                        if (wlane >= d) inc += up_v;
                    }
                    grp_row_off[wlane] = static_cast<std::uint32_t>(inc - prc);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            const int n_parts_u = 16 / wpt;
            const int n_hi_parts = 16 - n_parts_u;
            const int row_stride_u = (1 + n_hi_parts) * 64;
            const int grp_id = __builtin_amdgcn_readfirstlane(wave / wpt);
            const int sub_u = __builtin_amdgcn_readfirstlane(wave - grp_id * wpt);
            const int g_bid = (grp_id == last_g && (grp_id & 1)) ? bid : ((grp_id & 1) ? (59 - bid) : bid);
            const int lt = grp_id * 60 + g_bid;
            const int rt_tile = (lt < take) ? (done + lt) : -1;
            float *my_tile_lds = fold_base + __builtin_amdgcn_readfirstlane(static_cast<int>(grp_row_off[grp_id])) * row_stride_u;

            int blk_s = 0, u_s = 0, r0_s = 0, rc_s = 0;
            if (rt_tile >= 0)
                execCore(rt_tile, n_parts_u, sub_u, row_stride_u, my_tile_lds, blk_s, u_s, r0_s, rc_s);
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (rt_tile >= 0 && sub_u == 0)
            {
                const int col_base_s = blk_s << 5;
#pragma unroll 1
                for (int r = 0; r < rc_s; ++r)
                {
                    const float *row_p = my_tile_lds + r * row_stride_u + wlane;
                    float run = row_p[0];
#pragma unroll 1
                    for (int k = 1; k <= n_hi_parts; ++k)
                        run = rocm_native_quantised_accumulate_rn(run, row_p[k * 64]);
                    const float up_v = __shfl_xor(run, 32, 64);
                    if (!is_up)
                    {
                        const int sl = __builtin_amdgcn_readfirstlane(
                            static_cast<int>(csr_slots[static_cast<int>(csr_off[u_s]) + r0_s + r]));
                        const float sw = rocm::decode_equivalent::swigluValue(run, up_v);
                        const std::size_t elem_off = static_cast<std::size_t>(sl) * 160u + static_cast<std::size_t>(col_base_s + cl);
                        const std::size_t blk_off = static_cast<std::size_t>(sl) * 5u + static_cast<std::size_t>(blk_s);
                        quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                    }
                }
            }
            done += take;
            if (done < total_tiles)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

#endif

    /**
     * @brief L1I-Compact 60-CU persistent cooperative HCFFN megakernel for `M in 9..16` (`gfx906`).
     */
    template <int HcCB, int ShGuCB, int ShDnCB, int RoutedGuCB, int RoutedDnCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNCompact16Kernel(GroupedVerifierHCFFNInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        static_assert(HcCB == 19 || HcCB == 4, "Compact16 requires Q8_0 or IQ4_NL HC prefix");
        static_assert(ShGuCB == 19 || ShGuCB == 8, "Compact16 requires Q8_0 or Q6_K Shared GU");
        static_assert(fast_cb::kHasFastPath<ShDnCB> && fast_cb::kHasFastPath<RoutedDnCB>,
                      "Compact16 requires fast Down codebooks");
        static_assert(RoutedGuCB == 4 || RoutedGuCB == 5 || RoutedGuCB == 7 || RoutedGuCB == 8 ||
                          RoutedGuCB == 12 || RoutedGuCB == 13 || RoutedGuCB == 14 ||
                          RoutedGuCB == 15 || RoutedGuCB == 19 || RoutedGuCB == 24,
                      "Compact16 requires Scalar-K$-capable Routed GU codebook");

        using Inv = GroupedVerifierHCFFNInvocation;
        constexpr int kGrid = 60;
        constexpr int kH = 2560;
        constexpr int kR = 320;
        constexpr int kE = 512;
        constexpr int kTopK = 10;
        constexpr int kFr = 160;
        constexpr int kFs = 160;
        constexpr bool kNeedsIQ =
            (RoutedGuCB == 12 || RoutedGuCB == 13 || RoutedGuCB == 14 || RoutedGuCB == 15);

        __shared__ VerifierHCFFN1024Shared shared;
        static_assert(sizeof(VerifierHCFFN1024Shared) + 1040u <= 65536u,
                      "Compact16 shared + lds_csr must fit in 64 KiB GFX9 LDS");
        __shared__ alignas(16) std::uint8_t lds_csr[1040];

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int wlane = tid & 63;

        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int live = readLiveRows(inv.live_rows, cap);

        const auto *rt_init = fast_cb::uniformPtr(reinterpret_cast<const DeviceMoELayerRuntimeView *>(
            phaseKernargField<Inv, DeviceMoELayerRuntime *, offsetof(Inv, runtime_layer)>()));
        const std::uint32_t exec_bank_idx = __builtin_amdgcn_readfirstlane(
            router_native::runtime_require_decode_execution_bank(rt_init));
        const DeviceMoEPlacementBankView *banks_init = fast_cb::uniformPtr(router_native::runtime_placement_banks(rt_init));
        if (!banks_init)
            __builtin_trap();

        if (__builtin_expect(live == 0, 0))
        {
            auto *z_routed = phaseKernargField<Inv, float *, offsetof(Inv, routed_out)>();
            auto *z_shared = phaseKernargField<Inv, float *, offsetof(Inv, shared_output)>();
            auto *z_combined = phaseKernargField<Inv, float *, offsetof(Inv, combined_out)>();
            const std::size_t total = static_cast<std::size_t>(cap) * static_cast<std::size_t>(kH);
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                if (z_routed) z_routed[idx] = 0.0f;
                if (z_shared) z_shared[idx] = 0.0f;
                z_combined[idx] = 0.0f;
            }
            return;
        }

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, kH, kR, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, cap, kH, kE, kTopK, kFr, kFs};
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1..3: Canonical 60x1024 HC Prefix (pre-packs mixedHalf2 for P4a)
        // =====================================================================
        if constexpr (HcCB == 19)
            executeGDNQSAPrefix1024Fast<16, false, 0, true>(inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);
        else
            (void)tryExecuteVerifierHCPrefix1024ForHCFFN<4, true, false>(inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);

        // =====================================================================
        // Phase 4a: 1-Pass 2-Stage Pre-Packed FP16 Router || SharedGateDot || mixed_q8 Quant
        // =====================================================================
        {
            const int e_begin = __builtin_amdgcn_readfirstlane((bid * kE) / kGrid);
            const int e_end = __builtin_amdgcn_readfirstlane(((bid + 1) * kE) / kGrid);
            const int nl = __builtin_amdgcn_readfirstlane(e_end - e_begin); // 8 or 9
            const float *mixed_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const auto *mixed_h2_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixedHalf2()));
            const auto *gate_base = fast_cb::uniformPtr(
                static_cast<const std::uint32_t *>(inv.router_weights.floating_weights));
            auto *lds_h2 = reinterpret_cast<uint4 *>(shared.u.raw);
            auto *lds_w = reinterpret_cast<uint4 *>(shared.u.raw + 49152u);
            float *lds_aux = reinterpret_cast<float *>(shared.u.raw + 58368u);

            const int p_loc = wlane >> 3;
            const int r_loc = wlane & 7;
            const int r0_safe = (r_loc < live) ? r_loc : 0;
            const int r1_safe = (r_loc + 8 < live) ? (r_loc + 8) : 0;
            const int w_swz = (p_loc << 3) | (r_loc ^ p_loc);
            const std::uint32_t wb = static_cast<std::uint32_t>(p_loc * 40 + r_loc) * 16u;
            const auto r_wbuf = fast_cb::makeSlcBufferRsrc(
                gate_base + static_cast<std::size_t>((wave < nl) ? (e_begin + wave) : 0) * 1280u);
            float acc0 = 0.0f, acc1 = 0.0f;
            uint4 w3{}, w4{};

            // Stage 0: c = 0, 1, 2
            {
                const int total0 = live * 192;
                auto mapS0 = [&](unsigned u, unsigned &dst_idx, std::size_t &src_idx) __attribute__((always_inline)) {
                    const unsigned r = ((u >> 6u) * 21846u) >> 16u;
                    const unsigned rem = u - r * 192u;
                    const unsigned pp = ((rem >> 3u) * 21846u) >> 16u;
                    const unsigned kj = pp * 40u + (rem - pp * 24u);
                    dst_idx = rem * 16u + ((r ^ rem) & 15u);
                    src_idx = static_cast<std::size_t>(r) * 320u + kj;
                };
                const unsigned u0 = static_cast<unsigned>(tid);
                const unsigned u1 = u0 + 1024u;
                const unsigned u2 = u0 + 2048u;
                unsigned d0 = 0u, d1 = 0u, d2 = 0u;
                std::size_t s0 = 0u, s1 = 0u, s2 = 0u;
                uint4 v0{}, v1{}, v2{};
                const bool h0 = (static_cast<int>(u0) < total0);
                const bool h1 = (static_cast<int>(u1) < total0);
                const bool h2 = (static_cast<int>(u2) < total0);
                if (h0) { mapS0(u0, d0, s0); v0 = fast_cb::loadG4<false>(mixed_h2_u4 + s0); }
                if (h1) { mapS0(u1, d1, s1); v1 = fast_cb::loadG4<false>(mixed_h2_u4 + s1); }
                if (h2) { mapS0(u2, d2, s2); v2 = fast_cb::loadG4<false>(mixed_h2_u4 + s2); }
                if (h0) lds_h2[d0] = v0;
                if (h1) lds_h2[d1] = v1;
                if (h2) lds_h2[d2] = v2;
                if (tid == 0)
                {
                    reinterpret_cast<std::uint32_t *>(lds_aux + 4)[0] = 0u;
                    if (bid == 0)
                    {
                        *sc.phase6TileCounter() = 0u;
                        *sc.sbLayoutBadFlag() = 0u;
                    }
                }
                uint4 w0{}, w1{}, w2{};
                if (wave < nl)
                {
                    w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 0u);
                    w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 128u);
                    w2 = fast_cb::loadBufSlc4(r_wbuf, wb + 256u);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                if (wave < nl)
                {
                    uint4 *my_w = lds_w + wave * 64;
#pragma unroll 1
                    for (int c = 0; c < 3; ++c)
                    {
                        my_w[w_swz] = make_uint4(
                            (c == 0) ? w0.x : ((c == 1) ? w1.x : w2.x),
                            (c == 0) ? w0.y : ((c == 1) ? w1.y : w2.y),
                            (c == 0) ? w0.z : ((c == 1) ? w1.z : w2.z),
                            (c == 0) ? w0.w : ((c == 1) ? w1.w : w2.w));
                        __builtin_amdgcn_wave_barrier();
                        const int rem_base = p_loc * 24 + (c << 3);
#pragma unroll 1
                        for (int k = 0; k < 8; ++k)
                        {
                            const int rem = rem_base + k;
                            const uint4 ww = my_w[(p_loc << 3) | (k ^ p_loc)];
                            const uint4 xv0 = lds_h2[rem * 16 + ((r0_safe ^ rem) & 15)];
                            const uint4 xv1 = lds_h2[rem * 16 + ((r1_safe ^ rem) & 15)];
                            acc0 = router_native::router_fp16_fdot2_pair(xv0.x, ww.x, acc0);
                            acc0 = router_native::router_fp16_fdot2_pair(xv0.y, ww.y, acc0);
                            acc0 = router_native::router_fp16_fdot2_pair(xv0.z, ww.z, acc0);
                            acc0 = router_native::router_fp16_fdot2_pair(xv0.w, ww.w, acc0);
                            acc1 = router_native::router_fp16_fdot2_pair(xv1.x, ww.x, acc1);
                            acc1 = router_native::router_fp16_fdot2_pair(xv1.y, ww.y, acc1);
                            acc1 = router_native::router_fp16_fdot2_pair(xv1.z, ww.z, acc1);
                            acc1 = router_native::router_fp16_fdot2_pair(xv1.w, ww.w, acc1);
                        }
                    }
                    w3 = fast_cb::loadBufSlc4(r_wbuf, wb + 384u);
                    w4 = fast_cb::loadBufSlc4(r_wbuf, wb + 512u);
                }
                else if (wave >= 9)
                {
                    if (bid < live && wave >= 12)
                    {
                        const auto *sh_gate_inp = fast_cb::uniformPtr(
                            phaseKernargField<Inv, const float *, offsetof(Inv, shared_gate_inp)>());
                        runRouterOverlapAux1024(
                            bid, kGrid, live, mixed_base, sh_gate_inp,
                            sc.sharedGateVals(), sc.hc.mixed_q8, sc.hc.mixed_meta, lds_aux);
                    }
                    else
                    {
                        const int tot_sw = live * 6 + (kGrid - live) * 14;
                        const int w_off = (bid < live)
                            ? (bid * 3 + (wave - 9))
                            : (live * 3 + (bid - live) * 7 + (wave - 9));
                        const int sw_id = w_off * 2 + (wlane >> 5);
                        const int wl32 = wlane & 31;
                        const int total_h_blks = live * 80;
                        for (int b = sw_id; b < total_h_blks; b += tot_sw)
                        {
                            const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl32);
                            const float mv = __uint_as_float(fast_cb::loadG32<false>(mixed_base + eoff));
                            quantizeBlock32MoE1024(mv, sc.hc.mixed_q8, sc.hc.mixed_meta, eoff, static_cast<std::size_t>(b));
                        }
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            // Stage 1: c = 3, 4
            {
                const int total1 = live * 128;
                const unsigned u0 = static_cast<unsigned>(tid);
                const unsigned u1 = u0 + 1024u;
                const bool h0 = (static_cast<int>(u0) < total1);
                const bool h1 = (static_cast<int>(u1) < total1);
                unsigned d0 = 0u, d1 = 0u;
                uint4 v0{}, v1{};
                if (h0)
                {
                    const unsigned r = u0 >> 7u, rem = u0 & 127u;
                    const unsigned kj = (rem >> 4u) * 40u + 24u + (rem & 15u);
                    d0 = rem * 16u + ((r ^ rem) & 15u);
                    v0 = fast_cb::loadG4<false>(mixed_h2_u4 + static_cast<std::size_t>(r) * 320u + kj);
                }
                if (h1)
                {
                    const unsigned r = u1 >> 7u, rem = u1 & 127u;
                    const unsigned kj = (rem >> 4u) * 40u + 24u + (rem & 15u);
                    d1 = rem * 16u + ((r ^ rem) & 15u);
                    v1 = fast_cb::loadG4<false>(mixed_h2_u4 + static_cast<std::size_t>(r) * 320u + kj);
                }
                if (h0) lds_h2[d0] = v0;
                if (h1) lds_h2[d1] = v1;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                if (wave < nl)
                {
                    uint4 *my_w = lds_w + wave * 64;
#pragma unroll 1
                    for (int c = 0; c < 2; ++c)
                    {
                        my_w[w_swz] = make_uint4(
                            (c == 0) ? w3.x : w4.x,
                            (c == 0) ? w3.y : w4.y,
                            (c == 0) ? w3.z : w4.z,
                            (c == 0) ? w3.w : w4.w);
                        __builtin_amdgcn_wave_barrier();
                        const int rem_base = p_loc * 16 + (c << 3);
#pragma unroll 1
                        for (int k = 0; k < 8; ++k)
                        {
                            const int rem = rem_base + k;
                            const uint4 ww = my_w[(p_loc << 3) | (k ^ p_loc)];
                            const uint4 xv0 = lds_h2[rem * 16 + ((r0_safe ^ rem) & 15)];
                            const uint4 xv1 = lds_h2[rem * 16 + ((r1_safe ^ rem) & 15)];
                            acc0 = router_native::router_fp16_fdot2_pair(xv0.x, ww.x, acc0);
                            acc0 = router_native::router_fp16_fdot2_pair(xv0.y, ww.y, acc0);
                            acc0 = router_native::router_fp16_fdot2_pair(xv0.z, ww.z, acc0);
                            acc0 = router_native::router_fp16_fdot2_pair(xv0.w, ww.w, acc0);
                            acc1 = router_native::router_fp16_fdot2_pair(xv1.x, ww.x, acc1);
                            acc1 = router_native::router_fp16_fdot2_pair(xv1.y, ww.y, acc1);
                            acc1 = router_native::router_fp16_fdot2_pair(xv1.z, ww.z, acc1);
                            acc1 = router_native::router_fp16_fdot2_pair(xv1.w, ww.w, acc1);
                        }
                    }
                    float t0 = acc0, t1 = acc1;
#pragma unroll
                    for (int p = 1; p < 8; ++p)
                    {
                        t0 = __fadd_rn(t0, __shfl(acc0, (p << 3) | r_loc, 64));
                        t1 = __fadd_rn(t1, __shfl(acc1, (p << 3) | r_loc, 64));
                    }
                    if (p_loc == 0)
                    {
                        if (r_loc < live)
                            sc.routerLogits()[static_cast<std::size_t>(r_loc) * 512u + static_cast<std::size_t>(e_begin + wave)] = t0;
                        if (r_loc + 8 < live)
                            sc.routerLogits()[static_cast<std::size_t>(r_loc + 8) * 512u + static_cast<std::size_t>(e_begin + wave)] = t1;
                    }
                }
            }
        }
        gridBarrier1024<true>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 4bc: Zero-51KB-Staging 40-CTA Scalar-K$ SharedGU (`bid < 5 * ((live+1)>>1)`)
        //            || 16-CTA Wave-0 Exact 512 Top-K (`bid >= 60 - live`)
        // =====================================================================
        const auto *rt = fast_cb::uniformPtr(reinterpret_cast<const DeviceMoELayerRuntimeView *>(
            phaseKernargField<Inv, DeviceMoELayerRuntime *, offsetof(Inv, runtime_layer)>()));
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(
            &fast_cb::uniformPtr(router_native::runtime_placement_banks(rt))[exec_bank_idx]);

        const int sh_ctas = 5 * ((live + 1) >> 1); // <= 40
        const int tk_base = kGrid - live;          // >= 44
        bool p4bc_wrote = false;
        if (bid < sh_ctas)
        {
            p4bc_wrote = true;
            auto *sh_g_scr = phaseKernargField<Inv, float *, offsetof(Inv, shared_gate_scratch)>();
            auto *sh_u_scr = phaseKernargField<Inv, float *, offsetof(Inv, shared_up_scratch)>();
            fusedSharedGateUp32Col2RowScalarK16<ShGuCB>(
                inv.shared_gate.quantised, inv.shared_up.quantised, bid, live,
                sc.hc.mixed_q8, sc.hc.mixed_meta,
                reinterpret_cast<float *>(shared.u.raw),
                sc.sharedQ8(), sc.sharedMeta(), sh_g_scr, sh_u_scr);
        }
        else if (bid >= tk_base)
        {
            p4bc_wrote = true;
            if (wave == 0)
            {
                const int my_row = bid - tk_base;
                const bool norm_tk = phaseKernargField<Inv, bool, offsetof(Inv, norm_topk_prob)>();
                auto *r_idx_out = phaseKernargField<Inv, float *, offsetof(Inv, routing_indices_out)>();
                auto *r_w_out = phaseKernargField<Inv, float *, offsetof(Inv, routing_weights_out)>();
                const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);
                (void)selectExact512Wave1PerRow(
                    sc.routerLogits() + static_cast<std::size_t>(my_row) * 512u,
                    my_row, kTopK, norm_tk, local_mask_ptr,
                    r_idx_out, r_w_out,
                    sc.slotExpertId(), sc.slotWeight(), sc.slotIsLocal(),
                    reinterpret_cast<std::uint32_t *>(shared.u.raw),
                    reinterpret_cast<std::uint16_t *>(shared.u.raw + 256u));
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, p4bc_wrote);

        // =====================================================================
        // Phase 5a: Parallel 60-CTA Deterministic 3-Bucket LPT CSR ActiveDir in `lds_csr[1040]`
        // =====================================================================
        const auto *scratch_origin = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.scratch));
        const auto r_scratch = fast_cb::makeSlcBufferRsrc(scratch_origin);
        auto scLoad32 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint32_t {
            return fast_cb::loadBufL1D32(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + (idx << 2u));
        };
        auto scLoad8 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint8_t {
            return fast_cb::loadBufL1D8(
                r_scratch, static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + idx);
        };

        auto *csr_eid = reinterpret_cast<std::uint16_t *>(lds_csr);
        auto *csr_cnt = reinterpret_cast<std::uint8_t *>(lds_csr + 320u);
        auto *csr_off = reinterpret_cast<std::uint8_t *>(lds_csr + 480u);
        auto *csr_slots = reinterpret_cast<std::uint16_t *>(lds_csr + 640u);
        auto *csr_mask_all = reinterpret_cast<std::uint32_t *>(lds_csr + 960u);
        auto *csr_n_act = reinterpret_cast<std::uint32_t *>(lds_csr + 1024u);
        int n_active = 0;
        {
            auto *tb = shared.u.raw;
            auto *cnt32 = reinterpret_cast<std::uint32_t *>(tb);
            auto *m_any = reinterpret_cast<std::uint32_t *>(tb + 1088u);
            auto *m_2p = reinterpret_cast<std::uint32_t *>(tb + 1152u);
            auto *m_5p = reinterpret_cast<std::uint32_t *>(tb + 1216u);
            auto *off_5p = reinterpret_cast<std::uint32_t *>(tb + 1280u);
            auto *off_24 = reinterpret_cast<std::uint32_t *>(tb + 1344u);
            auto *off_1 = reinterpret_cast<std::uint32_t *>(tb + 1408u);
            auto *s_pack = reinterpret_cast<std::uint16_t *>(tb + 1472u);
            const int total_slots = live * kTopK;

            if (tid < 256) cnt32[tid] = 0u;
            if (tid < 16) { m_any[tid] = 0u; m_2p[tid] = 0u; m_5p[tid] = 0u; csr_mask_all[tid] = 0u; }
            int se_l = 0;
            std::uint8_t sl_l = 0u;
            if (tid < total_slots)
            {
                se_l = static_cast<int>(scLoad32(sc.slotExpertId(), static_cast<std::uint32_t>(tid)));
                sl_l = scLoad8(sc.slotIsLocal(), static_cast<std::uint32_t>(tid));
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < total_slots)
            {
                s_pack[tid] = static_cast<std::uint16_t>((se_l & 0x7FFF) | ((sl_l != 0u) ? 0x8000 : 0));
                const std::uint32_t bit = 1u << (se_l & 31);
                atomicOr(&csr_mask_all[se_l >> 5], bit);
                if (sl_l != 0u)
                {
                    const int r = (tid * 6554) >> 16; // exact tid / 10 for tid < 160
                    const int sh = (se_l & 1) << 4;
                    const std::uint32_t prev_w = atomicOr(&cnt32[se_l >> 1], 1u << (sh + r));
                    const int prev_c = __popc((prev_w >> sh) & 0xFFFFu);
                    if (prev_c == 0) atomicOr(&m_any[se_l >> 5], bit);
                    else if (prev_c == 1) atomicOr(&m_2p[se_l >> 5], bit);
                    else if (prev_c == 4) atomicOr(&m_5p[se_l >> 5], bit);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < 16)
            {
                const std::uint32_t w5 = m_5p[tid];
                const std::uint32_t w24 = m_2p[tid] & ~w5;
                const std::uint32_t w1 = m_any[tid] & ~m_2p[tid];
                const std::uint32_t c5 = __popc(w5), c24 = __popc(w24), c1 = __popc(w1);
                std::uint32_t s5 = c5, s24 = c24, s1 = c1;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t u5 = __shfl_up(s5, d, 16);
                    const std::uint32_t u24 = __shfl_up(s24, d, 16);
                    const std::uint32_t u1 = __shfl_up(s1, d, 16);
                    if (tid >= d) { s5 += u5; s24 += u24; s1 += u1; }
                }
                const std::uint32_t n5 = __shfl(s5, 15, 16);
                const std::uint32_t n24 = __shfl(s24, 15, 16);
                off_5p[tid] = s5 - c5;
                off_24[tid] = n5 + (s24 - c24);
                off_1[tid] = n5 + n24 + (s1 - c1);
                if (tid == 15) *csr_n_act = n5 + n24 + s1;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            n_active = __builtin_amdgcn_readfirstlane(static_cast<int>(*csr_n_act));

            if (tid < kE)
            {
                const std::uint32_t rm = (cnt32[tid >> 1] >> ((tid & 1) << 4)) & 0xFFFFu;
                if (rm != 0u)
                {
                    const int wi = tid >> 5, bit = tid & 31;
                    const std::uint32_t bmask = (1u << bit) - 1u;
                    const std::uint32_t w5 = m_5p[wi], w24 = m_2p[wi] & ~w5, w1 = m_any[wi] & ~m_2p[wi];
                    const int b = ((w5 >> bit) & 1u)
                        ? (static_cast<int>(off_5p[wi]) + __popc(w5 & bmask))
                        : (((w24 >> bit) & 1u)
                            ? (static_cast<int>(off_24[wi]) + __popc(w24 & bmask))
                            : (static_cast<int>(off_1[wi]) + __popc(w1 & bmask)));
                    csr_eid[b] = static_cast<std::uint16_t>(tid);
                    csr_cnt[b] = static_cast<std::uint8_t>(__popc(rm));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (wave == 0)
            {
                int running = 0;
#pragma unroll 1
                for (int base = 0; base < n_active; base += 64)
                {
                    const int u = base + wlane;
                    const int c = (u < n_active) ? static_cast<int>(csr_cnt[u]) : 0;
                    int s = c;
#pragma unroll
                    for (int d = 1; d < 64; d <<= 1)
                    {
                        const int uv = __shfl_up(s, d, 64);
                        if (wlane >= d) s += uv;
                    }
                    if (u < n_active) csr_off[u] = static_cast<std::uint8_t>(running + s - c);
                    running += __shfl(s, 63, 64);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < total_slots)
            {
                const std::uint16_t pk = s_pack[tid];
                if (pk & 0x8000u)
                {
                    const int e = static_cast<int>(pk & 0x7FFFu);
                    const int wi = e >> 5, bit = e & 31;
                    const std::uint32_t bmask = (1u << bit) - 1u;
                    const std::uint32_t w5 = m_5p[wi], w24 = m_2p[wi] & ~w5, w1 = m_any[wi] & ~m_2p[wi];
                    const int b = ((w5 >> bit) & 1u)
                        ? (static_cast<int>(off_5p[wi]) + __popc(w5 & bmask))
                        : (((w24 >> bit) & 1u)
                            ? (static_cast<int>(off_24[wi]) + __popc(w24 & bmask))
                            : (static_cast<int>(off_1[wi]) + __popc(w1 & bmask)));
                    const int r = (tid * 6554) >> 16;
                    const std::uint32_t rm = (cnt32[e >> 1] >> ((e & 1) << 4)) & 0xFFFFu;
                    const int pos = __popc(rm & ((1u << r) - 1u));
                    csr_slots[static_cast<int>(csr_off[b]) + pos] = static_cast<std::uint16_t>(tid);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 5b: Multi-Round Wave-Split Scalar-K$ Routed Gate+Up+SwiGLU+Q8
        // =====================================================================
        const NativeEmbeddingIQTables empty_iq{};
        rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
        runP5MultiRoundScalarK16<RoutedGuCB>(
            bank, n_active, bid, tid, shared.u.raw,
            csr_eid, csr_cnt, csr_off, csr_slots,
            sc.hc.mixed_q8, sc.hc.mixed_meta, decoder,
            sc.routedQ8(), sc.routedMeta());

        constexpr bool kP6UsesScalarK =
            (RoutedDnCB == 4 || RoutedDnCB == 6 || RoutedDnCB == 7 || RoutedDnCB == 8 || RoutedDnCB == 19 || RoutedDnCB == 26 ||
             ShDnCB == 4 || ShDnCB == 6 || ShDnCB == 7 || ShDnCB == 8 || ShDnCB == 19 || ShDnCB == 26);
        gridBarrier1024<kP6UsesScalarK>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 6: Zero-Atomic Serpentine 2HT Direct Down (`Q2_0`, `Q5_1/Q5_K`, `IQ4_NL`)
        //          || Clean 1HT `directDownProj256Fast` (`Q8_0`, `Q6_K`, `Q5_0`, etc.)
        //          + Distributed `selectMoEIntermediateShardRow` validation on wave 15.
        // =====================================================================
        {
            if (__builtin_expect(wave == 15 && wlane < 16, 0))
            {
                const int eid_v = bid + wlane * kGrid;
                if (eid_v < kE && (((csr_mask_all[eid_v >> 5] >> (eid_v & 31)) & 1u) != 0u))
                {
                    const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                    const int participant_id = __builtin_amdgcn_readfirstlane(
                        static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                    MoEIntermediateShardRowSelection sel{};
                    [[clang::always_inline]] sel =
                        selectMoEIntermediateShardRow(binding, bank, eid_v, participant_id);
                    const bool expect_loc = (fast_cb::uniformPtr(bank.local_compute_mask)[eid_v] != 0u);
                    if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                        (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                        __builtin_trap();
                }
            }

            const float *slot_wt = fast_cb::uniformPtr(sc.slotWeight());
            const std::int8_t *routed_q8 = fast_cb::uniformPtr(sc.routedQ8());
            const float2 *routed_meta = fast_cb::uniformPtr(sc.routedMeta());
            const std::int8_t *shared_q8 = fast_cb::uniformPtr(sc.sharedQ8());
            const float2 *shared_meta = fast_cb::uniformPtr(sc.sharedMeta());
            float *shared_raw = sc.sharedRaw();
            auto *p6_route_partials = phaseKernargField<Inv, float *, offsetof(Inv, route_partials)>();

            constexpr std::size_t kP6WaveLdsBytes = 3840u;
            constexpr int kP6ShRMax = (ShDnCB == 19) ? 8 : 4;
            constexpr int kTotalWaves = kGrid * 16; // 960
            const std::uint32_t *lds_q2_lut = nullptr;
            if constexpr (ShDnCB == 26 || RoutedDnCB == 26)
            {
                auto *q2l = reinterpret_cast<std::uint32_t *>(shared.u.raw + 16u * kP6WaveLdsBytes);
                if (tid < 256)
                {
                    const std::uint32_t bv = static_cast<std::uint32_t>(tid);
                    const std::uint32_t u =
                        (bv & 0x03u) | ((bv & 0x0Cu) << 6u) | ((bv & 0x30u) << 12u) | ((bv & 0xC0u) << 18u);
                    q2l[tid] = (u + 0x7F7F7F7Fu) ^ 0x80808080u;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                lds_q2_lut = q2l;
            }
            std::uint8_t *my_wave_lds = shared.u.raw + static_cast<std::size_t>(wave) * kP6WaveLdsBytes;
            const int sh_dn_rg = (live + kP6ShRMax - 1) / kP6ShRMax;
            const int sh_dn_tiles = 40 * sh_dn_rg; // 80 for Q8_0 live=16
            const int wave_gid = (wave >> 2) * 240 + bid * 4 + (wave & 3);

            auto runShDnTile = [&](int tile) __attribute__((always_inline)) {
                int lw = wlane;
                asm volatile("" : "+v"(lw));
                const int rh = tile / 40;
                const int ht = tile - rh * 40;
                const int col = ht * 64 + lw;
                const int r0 = rh * kP6ShRMax;
                const int rc = (live - r0 < kP6ShRMax) ? (live - r0) : kP6ShRMax;
                int rows_sh[kP6ShRMax]{};
#pragma unroll
                for (int r = 0; r < kP6ShRMax; ++r) rows_sh[r] = r0 + r;
                directDownProj256Fast<ShDnCB, false, kP6ShRMax>(
                    inv.shared_down.quantised, col, kH, kFs, rc, rows_sh, shared_q8, shared_meta,
                    lw, 64, my_wave_lds, decoder,
                    [&](int r, int c, float raw) __attribute__((always_inline)) {
                        const float val = rocm_native_quantised_accumulate_rn(
                            0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                        shared_raw[static_cast<std::size_t>(r0 + r) * 2560u + c] = val;
                    },
                    lds_q2_lut);
            };

            // Unified Dynamic LPT Chunked 1HT Direct Down (`<= kP6RtRMax` rows/chunk, 40 waves/chunk).
            // Splits hot `count > kP6RtRMax` experts across `80+` waves with zero tail skew and keeps
            // `.text` compact (~60 KB) at `59..62` VGPRs (`0B` spills).
            constexpr int kP6RtRMax = (RoutedDnCB == 8 || RoutedDnCB == 13 || RoutedDnCB == 14) ? 4 : 8;
            constexpr std::size_t kP6ChunkBase = 16u * kP6WaveLdsBytes + 1024u; // 62,464 B (after lds_q2_lut)
            static_assert(kP6ChunkBase + 160u + 160u + 16u <= sizeof(VerifierHCFFN1024Shared),
                          "Compact16 P6 chunk tables must fit inside VerifierHCFFN1024Shared");
            auto *t_u = shared.u.raw + kP6ChunkBase;
            auto *t_r0rc = shared.u.raw + kP6ChunkBase + 160u;
            auto *t_nchunks = reinterpret_cast<std::uint32_t *>(shared.u.raw + kP6ChunkBase + 320u);
            if (wave == 0 && wlane == 0)
            {
                int nc = 0;
#pragma unroll 1
                for (int u = 0; u < n_active; ++u)
                {
                    const int cnt = static_cast<int>(csr_cnt[u]);
                    for (int r0 = 0; r0 < cnt; r0 += kP6RtRMax)
                    {
                        const int rc = (cnt - r0 < kP6RtRMax) ? (cnt - r0) : kP6RtRMax;
                        t_u[nc] = static_cast<std::uint8_t>(u);
                        t_r0rc[nc] = static_cast<std::uint8_t>((r0 << 4) | rc);
                        ++nc;
                    }
                }
                *t_nchunks = static_cast<std::uint32_t>(nc);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int n_chunks = __builtin_amdgcn_readfirstlane(static_cast<int>(*t_nchunks));
            const int routed_tiles = n_chunks * 40;
            std::uint32_t *p6_ctr = sc.phase6TileCounter();
            const int init_routed = (kTotalWaves > sh_dn_tiles) ? (kTotalWaves - sh_dn_tiles) : 0;
            auto claimP6Tile = [&]() __attribute__((always_inline)) -> int {
                if (init_routed >= routed_tiles) return -1;
                std::uint32_t tok = 0u;
                if (wlane == 0) tok = atomicAdd(p6_ctr, 1u);
                const int nxt = init_routed + static_cast<int>(__builtin_amdgcn_readfirstlane(tok));
                return (nxt < routed_tiles) ? nxt : -1;
            };
            int rt_tile = -1;
            if (wave_gid < sh_dn_tiles)
            {
                runShDnTile(wave_gid);
                rt_tile = claimP6Tile();
            }
            else
            {
                const int first_rt = wave_gid - sh_dn_tiles;
                rt_tile = (first_rt < routed_tiles) ? first_rt : -1;
            }
#pragma unroll 1
            while (rt_tile >= 0)
            {
                const int ch = rt_tile / 40;
                const int ht = rt_tile - ch * 40;
                const int u = __builtin_amdgcn_readfirstlane(static_cast<int>(t_u[ch]));
                const int pk = __builtin_amdgcn_readfirstlane(static_cast<int>(t_r0rc[ch]));
                const int r0 = pk >> 4;
                const int rc = pk & 15;
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(csr_eid[u]));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                int lw = wlane;
                asm volatile("" : "+v"(lw));
                const int col = ht * 64 + lw;
                int slots_k[kP6RtRMax]{};
                auto *slots_lds = reinterpret_cast<int *>(my_wave_lds + kP6WaveLdsBytes - 32u);
#pragma unroll
                for (int r = 0; r < kP6RtRMax; ++r)
                {
                    if (r < rc)
                    {
                        const int sl_r = __builtin_amdgcn_readfirstlane(
                            static_cast<int>(csr_slots[static_cast<int>(csr_off[u]) + r0 + r]));
                        slots_k[r] = sl_r;
                        if (lw == r) slots_lds[r] = sl_r;
                    }
                }
                __builtin_amdgcn_wave_barrier();
                directDownProj256Fast<RoutedDnCB, true, kP6RtRMax>(
                    ed.down, col, kH, kFr, rc, slots_k, routed_q8, routed_meta,
                    lw, 64, my_wave_lds, decoder,
                    [&](int r, int c, float raw) __attribute__((always_inline)) {
                        const int sl = __builtin_amdgcn_readfirstlane(slots_lds[r]);
                        const float wt = __uint_as_float(__builtin_amdgcn_readfirstlane(
                            scLoad32(slot_wt, static_cast<std::uint32_t>(sl))));
                        p6_route_partials[static_cast<std::size_t>(sl) * 2560u + c] =
                            rocm_native_quantised_weight_route_rn(wt, raw);
                    },
                    lds_q2_lut);
                rt_tile = claimP6Tile();
            }
        }
        gridBarrier1024<false>(sc.hc.bar, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 7: Balanced All-60-CU Wave-Major 10-Wide Prefetched RouteFold + SharedGateAdd
        // =====================================================================
        {
            const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
            const float *shared_gate_vals = fast_cb::uniformPtr(sc.sharedGateVals());
            const float *shared_raw = fast_cb::uniformPtr(sc.sharedRaw());
            const float *p7_route_partials = phaseKernargField<Inv, float *, offsetof(Inv, route_partials)>();
            auto *p7_routed_out = phaseKernargField<Inv, float *, offsetof(Inv, routed_out)>();
            auto *p7_shared_out = phaseKernargField<Inv, float *, offsetof(Inv, shared_output)>();
            auto *p7_combined_out = phaseKernargField<Inv, float *, offsetof(Inv, combined_out)>();

            const int total_w = cap * 40;
            const int w_gid = wave * kGrid + bid;
            if (w_gid < total_w)
            {
                const int row = static_cast<int>((static_cast<unsigned>(w_gid) * 1639u) >> 16u);
                const int col = (w_gid - row * 40) * 64 + wlane;
                const int idx = row * 2560 + col;
                if (row < live)
                {
                    const int slot_base = row * kTopK;
                    const float sh_raw_v = __uint_as_float(fast_cb::loadG32<false>(shared_raw + idx));
                    const float sh_gate_v = __uint_as_float(__builtin_amdgcn_readfirstlane(
                        scLoad32(shared_gate_vals, static_cast<std::uint32_t>(row))));
                    std::uint32_t loc_mask = 0u;
#pragma unroll
                    for (int route = 0; route < kTopK; ++route)
                    {
                        if (__builtin_amdgcn_readfirstlane(
                                scLoad8(slot_loc, static_cast<std::uint32_t>(slot_base + route))) != 0u)
                            loc_mask |= (1u << static_cast<unsigned>(route));
                    }
                    const float *rp_base = p7_route_partials +
                        static_cast<std::size_t>(slot_base) * 2560u + static_cast<std::size_t>(col);
                    float c0, c1, c2, c3, c4, c5, c6, c7, c8, c9;
                    if (__builtin_expect(loc_mask == 0x3FFu, 1))
                    {
                        c0 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 0u * 2560u));
                        c1 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 1u * 2560u));
                        c2 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 2u * 2560u));
                        c3 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 3u * 2560u));
                        c4 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 4u * 2560u));
                        c5 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 5u * 2560u));
                        c6 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 6u * 2560u));
                        c7 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 7u * 2560u));
                        c8 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 8u * 2560u));
                        c9 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 9u * 2560u));
                    }
                    else
                    {
                        auto loadRoute = [&](int rt_i) __attribute__((always_inline)) -> float {
                            return ((loc_mask >> static_cast<unsigned>(rt_i)) & 1u)
                                ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(rt_i) * 2560u))
                                : 0.0f;
                        };
                        c0 = loadRoute(0); c1 = loadRoute(1); c2 = loadRoute(2); c3 = loadRoute(3);
                        c4 = loadRoute(4); c5 = loadRoute(5); c6 = loadRoute(6); c7 = loadRoute(7);
                        c8 = loadRoute(8); c9 = loadRoute(9);
                    }
                    asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3), "+v"(c4),
                                      "+v"(c5), "+v"(c6), "+v"(c7), "+v"(c8), "+v"(c9));
                    float routed = rocm_native_quantised_accumulate_rn(0.0f, c0);
                    routed = rocm_native_quantised_accumulate_rn(routed, c1);
                    routed = rocm_native_quantised_accumulate_rn(routed, c2);
                    routed = rocm_native_quantised_accumulate_rn(routed, c3);
                    routed = rocm_native_quantised_accumulate_rn(routed, c4);
                    routed = rocm_native_quantised_accumulate_rn(routed, c5);
                    routed = rocm_native_quantised_accumulate_rn(routed, c6);
                    routed = rocm_native_quantised_accumulate_rn(routed, c7);
                    routed = rocm_native_quantised_accumulate_rn(routed, c8);
                    routed = rocm_native_quantised_accumulate_rn(routed, c9);
                    const float sh_gated = device_fp32_contract::multiply(sh_gate_v, sh_raw_v);
                    if (p7_routed_out) p7_routed_out[idx] = routed;
                    if (p7_shared_out) p7_shared_out[idx] = sh_gated;
                    p7_combined_out[idx] = device_fp32_contract::add(routed, sh_gated);
                }
                else
                {
                    if (p7_routed_out) p7_routed_out[idx] = 0.0f;
                    if (p7_shared_out) p7_shared_out[idx] = 0.0f;
                    p7_combined_out[idx] = 0.0f;
                }
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
