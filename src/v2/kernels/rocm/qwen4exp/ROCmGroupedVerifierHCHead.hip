/**
 * @file ROCmGroupedVerifierHCHead.hip
 * @brief Persistent 60x1024 cooperative ROCm terminal HC Head megakernel (TwoTermQ8 + SingleQ8)
 *        plus complete 19-codebook generic fallback for M = 1..16 live rows.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCHead.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"
#include "kernels/common/GPUHCShortKBlockBody.cuh"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_hc_head
{
namespace detail
{
    const void *getHCHeadVerifierKernelFloat() noexcept;
} // namespace detail
namespace
{
    using namespace grouped_verifier;

    /**
     * @brief L1I-resident (< 8 KB), 1-barrier, 100%-balanced M=1 Q8_0 terminal HC Head megakernel.
     *
     * Targets 60-CU GFX906 (`row_capacity == 1`, `H = 2560`, `R = 320`, `down_kb = 16`, `Q8_0`):
     *   - Phase 1+2 (ZERO Bar 1!): Every CTA owns `pc in [pc0, pc1)` strictly within one branch
     *     `br = bid / 15` (`15` CTAs/branch, zero cross-branch splits), runs in-CTA BranchRMSNorm
     *     directly into `lds_q8`/`lds_sc` (4 owner CTAs flush `trunk_out`/`normalized_out`), then
     *     executes 15-wave 5x3 even-aligned `Pipe=3` S32 `HC_Down` -> `hcDownPartials`.
     *   - Phase 3 (ZERO Bar 3!): Every CTA folds L2-hot 20 KB `down_partials` -> `/4-SiLU` +
     *     `TwoTermQ8` directly into LDS, followed by 16-wave (4x4) 128B-aligned `Pipe=3` S32
     *     `HC_Up` (zero extra LDS fold/join) + exact `ResidualRead -> mixed_out`.
     */
    template <bool TwoTermUp, int H = 2560, int R = 320>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCHead1024M1Q8Kernel(GroupedVerifierHCHeadInvocation inv)
    {
        static_assert((H == 2560 && R == 320) || (H == 2048 && R == 256),
                      "groupedVerifierHCHead1024M1Q8Kernel supports (2560,320) and (2048,256)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kHQuads = H >> 2;
        constexpr int kH4 = H << 2;
        constexpr int kBppDown = H >> 7;
        constexpr int kHalfPc = R << 3;
        constexpr int kRBlks = R >> 5;
        constexpr int kDownWG = kBppDown >> 2;
        constexpr int kGrid = 56;
        __shared__ alignas(64) std::uint8_t lds_raw[16384];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        std::size_t tail_off = 0;
        const VerifierHCScratch sc = bindHCScratch(inv.scratch, 1, H, R, tail_off);
        unsigned bp = 0u;

        // =====================================================================
        // Phase 1+2 (ZERO Bar 1!): In-CTA single-branch BranchRMSNorm -> lds_q8/lds_sc
        //   + (kDownWG*2)-wave even-aligned Pipe=3 S32 HC_Down (0-ULP exact!).
        // Every CTA's even-aligned part-column slice [pc0, pc1) lies strictly inside
        // one branch br = bid / 14 (14 * kHalfPc / 56 * 2 = 4 * R exactly!).
        // Deferred trunk_out write: prev_write_residual may alias trunk_out in-place,
        // so owner CTAs flush def_p4 to trunk_out strictly AFTER Bar 2 (zero race!).
        // =====================================================================
        const int norm_br = __builtin_amdgcn_readfirstlane(bid / 14);
        const bool is_br_owner = (bid == norm_br * 14);
        const std::size_t norm_base = static_cast<std::size_t>(norm_br) * static_cast<std::size_t>(H);
        float4 def_p4{};
        {
            constexpr int kDownStride = 93;
            const int br = norm_br;

            auto *lds_q8_u32 = reinterpret_cast<unsigned *>(lds_raw);       // [0..2560)    <= 2,560 B
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2560u);     // [2560..2880) <=   320 B
            float *lds_red = reinterpret_cast<float *>(lds_raw + 2880u);    // [2880..3904)    1,024 B
            float *lds_vals = reinterpret_cast<float *>(lds_raw + 4096u);   // [4096..14336) <= 10,240 B
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);

            float4 my_g4{};
            if (tid < kHQuads)
            {
                const float *bg = fast_cb::uniformPtr(inv.hc.norm_gain + norm_base);
                const uint4 gu = fast_cb::loadG4<false>(bg + (tid << 2));
                my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                    __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (inv.hc.has_previous_write)
                {
                    const float *rb = fast_cb::uniformPtr(inv.hc.prev_write_residual + norm_base);
                    const float *bb = fast_cb::uniformPtr(inv.hc.prev_write_block);
                    const uint4 rvu = fast_cb::loadG4<false>(rb + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(bb + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(inv.hc.prev_write_gates + br))));
                    def_p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    def_p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    def_p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    def_p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(inv.hc.trunk_out + norm_base) + (tid << 2));
                    def_p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                         __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                lds_vals4[tid] = def_p4;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            float partial = 0.0f;
            if (tid < 256)
            {
                float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                if constexpr (H == 2560)
                {
                    float v8 = lds_vals[tid + 8 * 256], v9 = lds_vals[tid + 9 * 256];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                      "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
                    partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                    partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                    partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                    partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                    partial = fmaf(v8, v8, partial); partial = fmaf(v9, v9, partial);
                }
                else
                {
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),
                                      "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                    partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                    partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                    partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                    partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                }
            }
            (void)qwen4exp::branch_norm_native::squareSum<
                qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                partial, lds_red, static_cast<unsigned>(tid), tid < 256);
            if (tid < kHQuads)
            {
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                    lds_red[0], H, inv.hc.hc_eps);
                float4 n4{};
                n4.x = qwen4exp::branch_norm_native::normalizedElement(def_p4.x, inv_rms, my_g4.x);
                n4.y = qwen4exp::branch_norm_native::normalizedElement(def_p4.y, inv_rms, my_g4.y);
                n4.z = qwen4exp::branch_norm_native::normalizedElement(def_p4.z, inv_rms, my_g4.z);
                n4.w = qwen4exp::branch_norm_native::normalizedElement(def_p4.w, inv_rms, my_g4.w);
                if (is_br_owner)
                    reinterpret_cast<float4 *>(inv.hc.normalized_out + norm_base)[tid] = n4;
                float m = fmaxf(fmaxf(fabsf(n4.x), fabsf(n4.z)), fmaxf(fabsf(n4.y), fabsf(n4.w)));
#if defined(__gfx906__)
                float r;
                __asm__ volatile(
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
                    "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                    "s_nop 1\n\t"
                    "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                    : "=&v"(r) : "v"(m));
                m = r;
#else
                m = fmaxf(m, __shfl_xor(m, 4, 8));
                m = fmaxf(m, __shfl_xor(m, 2, 8));
                m = fmaxf(m, __shfl_xor(m, 1, 8));
#endif
                const float scale = fastCanonicalQ8Scale(m);
                const float inv_s = 1.0f / scale;
                const int q0 = rocm::decode_equivalent::quantizeQ8(n4.x, inv_s);
                const int q1 = rocm::decode_equivalent::quantizeQ8(n4.y, inv_s);
                const int q2 = rocm::decode_equivalent::quantizeQ8(n4.z, inv_s);
                const int q3 = rocm::decode_equivalent::quantizeQ8(n4.w, inv_s);
                lds_q8_u32[tid] =
                    (static_cast<unsigned>(q0) & 0xFFu) |
                    ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                    ((static_cast<unsigned>(q2) & 0xFFu) << 16u) |
                    ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                if ((tid & 7) == 0)
                    lds_sc[tid >> 3] = scale;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            // Phase 2: (kDownWG*2)-wave Pipe=3 HC_Down!
            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2880u);
            const int pc0 = __builtin_amdgcn_readfirstlane(((bid * kHalfPc) / kGrid) << 1);
            const int pc1 = __builtin_amdgcn_readfirstlane((((bid + 1) * kHalfPc) / kGrid) << 1);
            const int pc_cnt = pc1 - pc0;
            const int wg = __builtin_amdgcn_readfirstlane(wave >> 1);
            const int wc = __builtin_amdgcn_readfirstlane(wave & 1);
            const int pc_loc = wc * 46 + lane;
            if (wave < (kDownWG * 2) && lane < 46 && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / R;
                const int col = pc - part * R;
                const int b_off = (part - (br << 2)) * kBppDown + (wg << 2);
                const int g_blk0 = part * kBppDown + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
                const bool odd = (col & 1) != 0;
                auto ld = [&](int j, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * static_cast<std::uint32_t>(R) + static_cast<std::uint32_t>(col);
                    w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                    w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                    s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                    const int4 a0 = lds_q8_i4[(b_off + j) << 1];
                    const int4 a1 = lds_q8_i4[((b_off + j) << 1) | 1];
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    const std::uint16_t sv = odd
                        ? static_cast<std::uint16_t>(s32 >> 16u)
                        : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                    const float term = device_native_quantised_contract::singleScaleBlock(
                        d, __half2float(__ushort_as_half(sv)), lds_sc[b_off + j]);
                    if (wg == 0)
                        acc = device_fp32_contract::add(acc, term);
                    else
                        lds_terms[((wg << 2) + j - 3) * kDownStride + pc_loc] = term;
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA);
                ld(1, w0B, w1B, sB);
                ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB);
                cs(2, w0C, w1C, sC);
                cs(3, w0A, w1A, sA);
                if (wg == 0)
                    lds_terms[pc_loc] = acc;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < pc_cnt)
            {
                const float *fp = lds_terms + tid;
                float s = fp[0];
#pragma unroll 1
                for (int k = 1; k < (kBppDown - 3); k += 4)
                {
                    float v0 = fp[(k + 0) * kDownStride], v1 = fp[(k + 1) * kDownStride];
                    float v2 = fp[(k + 2) * kDownStride], v3 = fp[(k + 3) * kDownStride];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    s = device_fp32_contract::add(s, v0); s = device_fp32_contract::add(s, v1);
                    s = device_fp32_contract::add(s, v2); s = device_fp32_contract::add(s, v3);
                }
                sc.hcDownPartials()[pc0 + tid] = s;
            }
        }
        gridBarrier1024<false, true>(sc.bar, kGrid, bp, true);
        if (is_br_owner && inv.hc.has_previous_write && tid < kHQuads)
            reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = def_p4;

        // Phase 3 (ZERO Bar 3!): In-CTA L2-hot 2x8 batched fold + /4-SiLU + SingleQ8/TwoTermQ8 ->
        //   4-wave 1-lane/col Pipe=3 S32 HC_Up + ResidualRead!
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);

            const int sg = tid >> 5;
            const int wl = tid & 31;
            if (sg < kRBlks)
            {
                const int col = (sg << 5) | wl;
                const float *dp = fast_cb::uniformPtr(sc.hcDownPartials()) + col;
                float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + 0 * R));
                float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + 1 * R));
                float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + 2 * R));
                float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + 3 * R));
                float v4 = __uint_as_float(fast_cb::loadG32<false>(dp + 4 * R));
                float v5 = __uint_as_float(fast_cb::loadG32<false>(dp + 5 * R));
                float v6 = __uint_as_float(fast_cb::loadG32<false>(dp + 6 * R));
                float v7 = __uint_as_float(fast_cb::loadG32<false>(dp + 7 * R));
                float w0 = __uint_as_float(fast_cb::loadG32<false>(dp + 8 * R));
                float w1 = __uint_as_float(fast_cb::loadG32<false>(dp + 9 * R));
                float w2 = __uint_as_float(fast_cb::loadG32<false>(dp + 10 * R));
                float w3 = __uint_as_float(fast_cb::loadG32<false>(dp + 11 * R));
                float w4 = __uint_as_float(fast_cb::loadG32<false>(dp + 12 * R));
                float w5 = __uint_as_float(fast_cb::loadG32<false>(dp + 13 * R));
                float w6 = __uint_as_float(fast_cb::loadG32<false>(dp + 14 * R));
                float w7 = __uint_as_float(fast_cb::loadG32<false>(dp + 15 * R));
                float raw = 0.0f;
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7));
                raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                raw = device_fp32_contract::add(raw, v4); raw = device_fp32_contract::add(raw, v5);
                raw = device_fp32_contract::add(raw, v6); raw = device_fp32_contract::add(raw, v7);
                asm volatile("" : "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3), "+v"(w4), "+v"(w5), "+v"(w6), "+v"(w7));
                raw = device_fp32_contract::add(raw, w0); raw = device_fp32_contract::add(raw, w1);
                raw = device_fp32_contract::add(raw, w2); raw = device_fp32_contract::add(raw, w3);
                raw = device_fp32_contract::add(raw, w4); raw = device_fp32_contract::add(raw, w5);
                raw = device_fp32_contract::add(raw, w6); raw = device_fp32_contract::add(raw, w7);
                if (bid == 0 && inv.hc.raw_down_out)
                    inv.hc.raw_down_out[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out)
                    inv.hc.activated_down_out[col] = val;
                if constexpr (TwoTermUp)
                {
                    quantizeTwoTermBlock32ToLds(val, lds_p, lds_ps, lds_r, lds_rs, sg, wl);
                }
                else
                {
                    float mx = fabsf(val);
                    mx = fmaxf(mx, swizzleXorFloat1024<16>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<8>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                    const float d = fastCanonicalQ8Scale(mx);
                    lds_p[(sg << 5) | wl] = static_cast<std::int8_t>(
                        rocm::decode_equivalent::quantizeQ8FromScale(val, d));
                    if (wl == 0)
                        lds_ps[sg] = d;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            float *lds_logits = reinterpret_cast<float *>(lds_raw + 768u);
            const int ch0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / kGrid) << 1);
            const int ch1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / kGrid) << 1);
            const int n_ch = ch1 - ch0;
            if (wave < 4 && lane < n_ch)
            {
                const int br = wave;
                const int col = br * H + ch0 + lane;
                const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                const std::uint32_t pv0 = col_u << 5u;
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                    const std::uint32_t po = bku * (static_cast<std::uint32_t>(kH4) << 5u);
                    w0 = fast_cb::loadBufSlc4(r_wp, pv0, po);
                    w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, po);
                    s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * (static_cast<std::uint32_t>(kH4) << 1u));
                };
                float sp = 0.0f;
                float sr = 0.0f;
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                    const int4 pa0 = lds_p_i4[bk << 1], pa1 = lds_p_i4[(bk << 1) | 1];
                    int dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), 0);
                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                    int dq = 0;
                    if constexpr (TwoTermUp)
                    {
                        const int4 ra0 = lds_r_i4[bk << 1], ra1 = lds_r_i4[(bk << 1) | 1];
                        dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), 0);
                        dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                        dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                        dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                        dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                    }
                    const std::uint16_t sv = odd
                        ? static_cast<std::uint16_t>(s32 >> 16u)
                        : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                    const float wsf = __half2float(__ushort_as_half(sv));
                    sp = device_fp32_contract::add(
                        sp, device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[bk]));
                    if constexpr (TwoTermUp)
                    {
                        sr = device_fp32_contract::add(
                            sr, device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[bk]));
                    }
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA); ld(1, w0B, w1B, sB); ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                cs(2, w0C, w1C, sC); ld(5, w0C, w1C, sC);
                cs(3, w0A, w1A, sA); ld(6, w0A, w1A, sA);
                cs(4, w0B, w1B, sB); ld(7, w0B, w1B, sB);
                if constexpr (kRBlks == 10)
                {
                    cs(5, w0C, w1C, sC); ld(8, w0C, w1C, sC);
                    cs(6, w0A, w1A, sA); ld(9, w0A, w1A, sA);
                    cs(7, w0B, w1B, sB);
                    cs(8, w0C, w1C, sC);
                    cs(9, w0A, w1A, sA);
                }
                else
                {
                    cs(5, w0C, w1C, sC);
                    cs(6, w0A, w1A, sA);
                    cs(7, w0B, w1B, sB);
                }
                const float lg_v = TwoTermUp ? device_fp32_contract::add(sp, sr) : sp;
                lds_logits[br * 48 + lane] = lg_v;
                if (inv.hc.read_logits_out != nullptr)
                    inv.hc.read_logits_out[col] = lg_v;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < n_ch)
            {
                const int ch = ch0 + tid;
                const float *nr = inv.hc.normalized_out + ch;
                float n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                float n1 = __uint_as_float(fast_cb::loadG32<false>(nr + H));
                float n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 2 * H));
                float n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 3 * H));
                asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lds_logits[0 * 48 + tid], n0);
                m = appendReadBranch0ULP(m, lds_logits[1 * 48 + tid], n1);
                m = appendReadBranch0ULP(m, lds_logits[2 * 48 + tid], n2);
                m = appendReadBranch0ULP(m, lds_logits[3 * 48 + tid], n3);
                inv.hc.mixed_out[ch] = m * 0.25f;
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief Topology-flexible 1024-thread persistent SLC cooperative terminal HC Head megakernel
     *        supporting `IQ4_NL (cb=4)` and mixed `{IQ4_NL, Q8_0}` projections for `M = 1..16` live rows.
     *
     * Replaces the 256-thread generic 5-barrier kernel on `IQ4_NL` (`H=2560, R=320, down_kb=16`) with
     * a 2-grid-barrier 1.00x-HBM2 SLC (`aux=2`) design using inline 3-insn `v_perm_b32` IQ4_NL unpack
     * (`hc_short_k_native::decodeIQ4NLHalfWord`), zero lookup-table global traffic, and exact 0-ULP
     * ascending block and K-partition accumulation matching `groupedVerifierHCHeadGenericKernel`.
     */
    template <bool TwoTermUp, bool DownIQ4, bool UpIQ4>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCHead1024IQ4Kernel(GroupedVerifierHCHeadInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kDownChunk = 44; // 16 rows * 17 slots * 44 cols * 4 B = 47,872 B <= 49,152 B
        constexpr int kUpChunk = 48;   // 16 rows * 4 branches * 48 ch * 4 B = 12,288 B
        __shared__ alignas(64) std::uint8_t lds_raw[49152];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        std::size_t tail_off = 0;
        const VerifierHCScratch sc = bindHCScratch(inv.scratch, inv.row_capacity, H, R, tail_off);
        unsigned bp = 0u;

        // =====================================================================
        // Phase 1: Vectorized 640-quad optional PrevWrite + BranchRMSNorm + normQ8
        // Each (row, branch) task belongs to one CTA, so in-place prev_write_residual
        // == trunk_out aliasing is race-free with zero cross-CTA writes.
        // =====================================================================
        {
            float *lds_red = reinterpret_cast<float *>(lds_raw);           // 1,024 B
            float *lds_vals = reinterpret_cast<float *>(lds_raw + 1024u);  // 10,240 B
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
            auto *norm_q8_u32 = reinterpret_cast<unsigned *>(sc.normQ8());
            float2 *norm_meta = sc.normMeta();
            const int total_tasks = live * 4;
            bool wrote_p1 = false;

            for (int task = bid; task < total_tasks; task += gdim)
            {
                wrote_p1 = true;
                const int row = task >> 2;
                const int br = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const std::size_t gain_base = static_cast<std::size_t>(br) * static_cast<std::size_t>(H);
                float4 p4{};
                float4 g4{};
                if (tid < 640)
                {
                    const uint4 gu = fast_cb::loadG4<false>(
                        fast_cb::uniformPtr(inv.hc.norm_gain + gain_base) + (tid << 2));
                    g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                     __uint_as_float(gu.z), __uint_as_float(gu.w));
                    if (inv.hc.has_previous_write)
                    {
                        const uint4 rvu = fast_cb::loadG4<false>(
                            fast_cb::uniformPtr(inv.hc.prev_write_residual + base) + (tid << 2));
                        const uint4 bvu = fast_cb::loadG4<false>(
                            fast_cb::uniformPtr(inv.hc.prev_write_block + static_cast<std::size_t>(row) * H) + (tid << 2));
                        const float gate = qwen4exp::branch_norm_native::residualGate(
                            __uint_as_float(__builtin_amdgcn_readfirstlane(
                                fast_cb::loadG32<false>(inv.hc.prev_write_gates + task))));
                        p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                        p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                        p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                        p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                        reinterpret_cast<float4 *>(inv.hc.trunk_out + base)[tid] = p4;
                    }
                    else
                    {
                        const uint4 svu = fast_cb::loadG4<false>(
                            fast_cb::uniformPtr(inv.hc.trunk_out + base) + (tid << 2));
                        p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                         __uint_as_float(svu.z), __uint_as_float(svu.w));
                    }
                    lds_vals4[tid] = p4;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                float partial = 0.0f;
                if (tid < 256)
                {
                    float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                    float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                    float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                    float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                    float v8 = lds_vals[tid + 8 * 256], v9 = lds_vals[tid + 9 * 256];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                      "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
                    partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                    partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                    partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                    partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                    partial = fmaf(v8, v8, partial); partial = fmaf(v9, v9, partial);
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_red, static_cast<unsigned>(tid), tid < 256);
                if (tid < 640)
                {
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                        lds_red[0], H, inv.hc.hc_eps);
                    float4 n4{};
                    n4.x = qwen4exp::branch_norm_native::normalizedElement(p4.x, inv_rms, g4.x);
                    n4.y = qwen4exp::branch_norm_native::normalizedElement(p4.y, inv_rms, g4.y);
                    n4.z = qwen4exp::branch_norm_native::normalizedElement(p4.z, inv_rms, g4.z);
                    n4.w = qwen4exp::branch_norm_native::normalizedElement(p4.w, inv_rms, g4.w);
                    reinterpret_cast<float4 *>(inv.hc.normalized_out + base)[tid] = n4;

                    float m = fmaxf(fmaxf(fabsf(n4.x), fabsf(n4.z)), fmaxf(fabsf(n4.y), fabsf(n4.w)));
#if defined(__gfx906__)
                    float r;
                    __asm__ volatile(
                        "s_nop 1\n\t"
                        "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
                        "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
                        "s_nop 1\n\t"
                        "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                        "s_nop 1\n\t"
                        "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                        : "=&v"(r) : "v"(m));
                    m = r;
#else
                    m = fmaxf(m, __shfl_xor(m, 4, 8));
                    m = fmaxf(m, __shfl_xor(m, 2, 8));
                    m = fmaxf(m, __shfl_xor(m, 1, 8));
#endif
                    const float scale = fastCanonicalQ8Scale(m);
                    const float inv_s = 1.0f / scale;
                    const int q0 = rocm::decode_equivalent::quantizeQ8(n4.x, inv_s);
                    const int q1 = rocm::decode_equivalent::quantizeQ8(n4.y, inv_s);
                    const int q2 = rocm::decode_equivalent::quantizeQ8(n4.z, inv_s);
                    const int q3 = rocm::decode_equivalent::quantizeQ8(n4.w, inv_s);
                    norm_q8_u32[static_cast<std::size_t>(task) * 640u + static_cast<std::size_t>(tid)] =
                        (static_cast<unsigned>(q0) & 0xFFu) |
                        ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
                        ((static_cast<unsigned>(q2) & 0xFFu) << 16u) |
                        ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
                    if ((tid & 7) == 0)
                        norm_meta[static_cast<std::size_t>(task) * 80u + static_cast<std::size_t>(tid >> 3)] =
                            make_float2(scale, 0.0f);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024<false>(sc.bar, static_cast<unsigned>(gdim), bp, wrote_p1);
        }

        // =====================================================================
        // Phase 2: Coalesced 1.00x-HBM2 SLC HC_Down [R=320, 4*H=10240], 16 parts x 20 blks.
        // Waves 0..9 = 5 K-groups (4 blks/group) x 2 row-halves (<=8 rows/wave) share the
        // identical weight block via 16 KB TCP L1D (`loadBufSlc*`, L2-bypass) and commit
        // individual block terms to `lds_terms` for strict ascending 0-ULP fold.
        // =====================================================================
        {
            float *lds_terms = reinterpret_cast<float *>(lds_raw); // [live][17][kDownChunk]
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / gdim);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / gdim);
            const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
            const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
            const auto r_nq8 = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(sc.normQ8()));
            const auto r_nmeta = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(sc.normMeta()));
            float *down_partials = sc.hcDownPartials();
            const int wg = __builtin_amdgcn_readfirstlane(wave >> 1);
            const int wr = __builtin_amdgcn_readfirstlane(wave & 1);
            const int r_base = wr * 8;
            const int r_cnt = (r_base < live) ? ((live - r_base < 8) ? (live - r_base) : 8) : 0;

            for (int c_pc = pc0; c_pc < pc1; c_pc += kDownChunk)
            {
                const int cw = (pc1 - c_pc < kDownChunk) ? (pc1 - c_pc) : kDownChunk;
                if (wave < 10 && lane < cw && r_cnt > 0)
                {
                    const int pc = c_pc + lane;
                    const int part = pc / R;
                    const int col = pc - part * R;
                    const int g_blk0 = part * 20 + wg * 4;
                    const bool odd = (col & 1) != 0;
                    auto ld = [&](int j, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * static_cast<std::uint32_t>(R) +
                                                  static_cast<std::uint32_t>(col);
                        if constexpr (DownIQ4)
                        {
                            w0 = fast_cb::loadBufSlc4(r_wp, lin << 4u);
                            (void)w1;
                        }
                        else
                        {
                            w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                            w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                        }
                        s32 = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                    };
                    auto cs = [&](int j, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                        const int lx = DownIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.x, 0u) : static_cast<int>(w0.x);
                        const int ly = DownIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.y, 0u) : static_cast<int>(w0.y);
                        const int lz = DownIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.z, 0u) : static_cast<int>(w0.z);
                        const int lw = DownIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.w, 0u) : static_cast<int>(w0.w);
                        const int hx = DownIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.x, 1u) : static_cast<int>(w1.x);
                        const int hy = DownIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.y, 1u) : static_cast<int>(w1.y);
                        const int hz = DownIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.z, 1u) : static_cast<int>(w1.z);
                        const int hw = DownIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.w, 1u) : static_cast<int>(w1.w);
                        const std::uint16_t sv = odd
                            ? static_cast<std::uint16_t>(s32 >> 16u)
                            : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        const float wsf = __half2float(__ushort_as_half(sv));
                        const int g_blk = g_blk0 + j;
                        const int slot = (wg * 4) + j - 3;
#pragma unroll 1
                        for (int ri = 0; ri < r_cnt; ++ri)
                        {
                            const int r = r_base + ri;
                            const std::uint32_t b_idx = static_cast<std::uint32_t>(r * 320 + g_blk);
                            const uint4 a0 = fast_cb::loadBufL1D4(r_nq8, b_idx << 5u);
                            const uint4 a1 = fast_cb::loadBufL1D4(r_nq8, (b_idx << 5u) | 16u);
                            const float act_sc = __uint_as_float(fast_cb::loadBufL1D32(r_nmeta, b_idx << 3u));
                            int d = rocm_integer_contract::signedDot4(static_cast<int>(a0.x), lx, 0);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a0.y), ly, d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a0.z), lz, d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a0.w), lw, d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a1.x), hx, d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a1.y), hy, d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a1.z), hz, d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a1.w), hw, d);
                            const float term = device_native_quantised_contract::singleScaleBlock(
                                d, wsf, act_sc);
                            if (wg == 0)
                            {
                                float *slot0 = lds_terms + r * 17 * kDownChunk + lane;
                                *slot0 = (j == 0) ? term : device_fp32_contract::add(*slot0, term);
                            }
                            else
                            {
                                lds_terms[(r * 17 + slot) * kDownChunk + lane] = term;
                            }
                        }
                    };
                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                    std::uint32_t sA = 0u, sB = 0u;
                    ld(0, w0A, w1A, sA);
                    ld(1, w0B, w1B, sB); cs(0, w0A, w1A, sA);
                    ld(2, w0A, w1A, sA); cs(1, w0B, w1B, sB);
                    ld(3, w0B, w1B, sB); cs(2, w0A, w1A, sA);
                    cs(3, w0B, w1B, sB);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int tot_rc = live * cw;
                for (int idx = tid; idx < tot_rc; idx += kThreads1024)
                {
                    const int r = idx / cw;
                    const int cl = idx - r * cw;
                    const float *fp = lds_terms + r * 17 * kDownChunk + cl;
                    float s = fp[0];
#pragma unroll 1
                    for (int k = 1; k < 17; k += 4)
                    {
                        float v0 = fp[(k + 0) * kDownChunk], v1 = fp[(k + 1) * kDownChunk];
                        float v2 = fp[(k + 2) * kDownChunk], v3 = fp[(k + 3) * kDownChunk];
                        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                        s = device_fp32_contract::add(s, v0);
                        s = device_fp32_contract::add(s, v1);
                        s = device_fp32_contract::add(s, v2);
                        s = device_fp32_contract::add(s, v3);
                    }
                    down_partials[r * 5120 + c_pc + cl] = s;
                }
                if (c_pc + kDownChunk < pc1)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024<false>(sc.bar, static_cast<unsigned>(gdim), bp, pc0 < pc1);
        }

        // =====================================================================
        // Phase 3 (ZERO Bar 3!): In-CTA L2-hot fold + /4-SiLU + TwoTermQ8/SingleQ8
        //   -> 16-wave (4 branches x 4 row-quads) L1D-shared SLC HC_Up + ResidualRead.
        // =====================================================================
        {
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);                    //  5,120 B
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 5120u);            //  5,120 B
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 10240u);               //    640 B
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 10880u);               //    640 B
            float *lds_logits = reinterpret_cast<float *>(lds_raw + 11520u);           // 12,288 B
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_p);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_r);

            const int sg = tid >> 5;   // 0..31
            const int wl = tid & 31;
            const int total_blks = live * 10;
            const float *dp_base = fast_cb::uniformPtr(sc.hcDownPartials());
            for (int rb = sg; rb < total_blks; rb += 32)
            {
                const int r = rb / 10;
                const int blk = rb - r * 10;
                const int col = (blk << 5) | wl;
                const float *dp = dp_base + r * 5120 + col;
                float raw = 0.0f;
#pragma unroll 1
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 0) * R));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 1) * R));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 2) * R));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 3) * R));
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    raw = device_fp32_contract::add(raw, v0);
                    raw = device_fp32_contract::add(raw, v1);
                    raw = device_fp32_contract::add(raw, v2);
                    raw = device_fp32_contract::add(raw, v3);
                }
                if (bid == 0 && inv.hc.raw_down_out)
                    inv.hc.raw_down_out[r * R + col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out)
                    inv.hc.activated_down_out[r * R + col] = val;
                if constexpr (TwoTermUp)
                {
                    quantizeTwoTermBlock32ToLds(
                        val, lds_p + r * R, lds_ps + r * 10, lds_r + r * R, lds_rs + r * 10, blk, wl);
                }
                else
                {
                    float mx = fabsf(val);
                    mx = fmaxf(mx, swizzleXorFloat1024<16>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<8>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                    const float ps = fastCanonicalQ8Scale(mx);
                    const int pq = rocm::decode_equivalent::quantizeQ8(val, 1.0f / ps);
                    lds_p[r * R + col] = static_cast<std::int8_t>(pq);
                    if (wl == 0)
                        lds_ps[r * 10 + blk] = ps;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / gdim);
            const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / gdim);
            const int br = __builtin_amdgcn_readfirstlane(wave >> 2);
            const int rg = __builtin_amdgcn_readfirstlane(wave & 3);
            const int r_base = rg * 4;
            const int r_cnt = (r_base < live) ? ((live - r_base < 4) ? (live - r_base) : 4) : 0;
            const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
            const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));

            for (int cb = ch0; cb < ch1; cb += kUpChunk)
            {
                const int cw = (ch1 - cb < kUpChunk) ? (ch1 - cb) : kUpChunk;
                if (lane < cw && r_cnt > 0)
                {
                    const int ch = cb + lane;
                    const int col = br * H + ch;
                    const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                    const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                    const bool odd = (col_u & 1u) != 0u;
                    auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                        const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                        if constexpr (UpIQ4)
                        {
                            w0 = fast_cb::loadBufSlc4(r_wp, col_u << 4u, bku * (10240u << 4u));
                            (void)w1;
                        }
                        else
                        {
                            w0 = fast_cb::loadBufSlc4(r_wp, col_u << 5u, bku * (10240u << 5u));
                            w1 = fast_cb::loadBufSlc4(r_wp, (col_u << 5u) | 16u, bku * (10240u << 5u));
                        }
                        s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * (10240u << 1u));
                    };
                    float sp[4]{};
                    float sr[4]{};
                    auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                        const int lx = UpIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.x, 0u) : static_cast<int>(w0.x);
                        const int ly = UpIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.y, 0u) : static_cast<int>(w0.y);
                        const int lz = UpIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.z, 0u) : static_cast<int>(w0.z);
                        const int lw = UpIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.w, 0u) : static_cast<int>(w0.w);
                        const int hx = UpIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.x, 1u) : static_cast<int>(w1.x);
                        const int hy = UpIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.y, 1u) : static_cast<int>(w1.y);
                        const int hz = UpIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.z, 1u) : static_cast<int>(w1.z);
                        const int hw = UpIQ4 ? hc_short_k_native::decodeIQ4NLHalfWord(w0.w, 1u) : static_cast<int>(w1.w);
                        const std::uint16_t sv = odd
                            ? static_cast<std::uint16_t>(s32 >> 16u)
                            : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        const float wsf = __half2float(__ushort_as_half(sv));
#pragma unroll
                        for (int ri = 0; ri < 4; ++ri)
                        {
                            if (ri < r_cnt)
                            {
                                const int r = r_base + ri;
                                const int bidx = r * 10 + bk;
                                const int4 pa0 = lds_p_i4[bidx << 1];
                                const int4 pa1 = lds_p_i4[(bidx << 1) | 1];
                                int dp = rocm_integer_contract::signedDot4(pa0.x, lx, 0);
                                dp = rocm_integer_contract::signedDot4(pa0.y, ly, dp);
                                dp = rocm_integer_contract::signedDot4(pa0.z, lz, dp);
                                dp = rocm_integer_contract::signedDot4(pa0.w, lw, dp);
                                dp = rocm_integer_contract::signedDot4(pa1.x, hx, dp);
                                dp = rocm_integer_contract::signedDot4(pa1.y, hy, dp);
                                dp = rocm_integer_contract::signedDot4(pa1.z, hz, dp);
                                dp = rocm_integer_contract::signedDot4(pa1.w, hw, dp);
                                sp[ri] = device_fp32_contract::add(
                                    sp[ri], device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[bidx]));
                                if constexpr (TwoTermUp)
                                {
                                    const int4 ra0 = lds_r_i4[bidx << 1];
                                    const int4 ra1 = lds_r_i4[(bidx << 1) | 1];
                                    int dq = rocm_integer_contract::signedDot4(ra0.x, lx, 0);
                                    dq = rocm_integer_contract::signedDot4(ra0.y, ly, dq);
                                    dq = rocm_integer_contract::signedDot4(ra0.z, lz, dq);
                                    dq = rocm_integer_contract::signedDot4(ra0.w, lw, dq);
                                    dq = rocm_integer_contract::signedDot4(ra1.x, hx, dq);
                                    dq = rocm_integer_contract::signedDot4(ra1.y, hy, dq);
                                    dq = rocm_integer_contract::signedDot4(ra1.z, hz, dq);
                                    dq = rocm_integer_contract::signedDot4(ra1.w, hw, dq);
                                    sr[ri] = device_fp32_contract::add(
                                        sr[ri], device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[bidx]));
                                }
                            }
                        }
                    };
                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                    std::uint32_t sA = 0u, sB = 0u;
                    ld(0, w0A, w1A, sA);
#pragma unroll 1
                    for (int bk = 0; bk < 9; bk += 2)
                    {
                        ld(bk + 1, w0B, w1B, sB);
                        cs(bk, w0A, w1A, sA);
                        if (bk + 2 < 10)
                            ld(bk + 2, w0A, w1A, sA);
                        cs(bk + 1, w0B, w1B, sB);
                    }
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri)
                    {
                        if (ri < r_cnt)
                        {
                            const int r = r_base + ri;
                            const float lg_v = TwoTermUp ? device_fp32_contract::add(sp[ri], sr[ri]) : sp[ri];
                            lds_logits[(r * 4 + br) * kUpChunk + lane] = lg_v;
                            if (inv.hc.read_logits_out != nullptr)
                                inv.hc.read_logits_out[static_cast<std::size_t>(r) * 10240u + static_cast<std::size_t>(col)] = lg_v;
                        }
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int tot_rc = live * cw;
                for (int idx = tid; idx < tot_rc; idx += kThreads1024)
                {
                    const int r = idx / cw;
                    const int cl = idx - r * cw;
                    const int ch = cb + cl;
                    const float *nr = inv.hc.normalized_out + static_cast<std::size_t>(r) * 10240u + static_cast<std::size_t>(ch);
                    float n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                    float n1 = __uint_as_float(fast_cb::loadG32<false>(nr + H));
                    float n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 2 * H));
                    float n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 3 * H));
                    asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                    const float *lg = lds_logits + r * 4 * kUpChunk + cl;
                    float m = 0.0f;
                    m = appendReadBranch0ULP(m, lg[0 * kUpChunk], n0);
                    m = appendReadBranch0ULP(m, lg[1 * kUpChunk], n1);
                    m = appendReadBranch0ULP(m, lg[2 * kUpChunk], n2);
                    m = appendReadBranch0ULP(m, lg[3 * kUpChunk], n3);
                    inv.hc.mixed_out[static_cast<std::size_t>(r) * static_cast<std::size_t>(H) + static_cast<std::size_t>(ch)] = m * 0.25f;
                }
                if (cb + kUpChunk < ch1)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    template <int HcDownCB, int HcUpCB, bool TwoTermUp>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCHead1024CBKernel(GroupedVerifierHCHeadInvocation inv)
    {
        __shared__ float lds_prefix[kPrefix1024LdsFloats];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;
        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        unsigned barrier_phase = 0u;
        executeVerifierHCPrefix1024CB<HcDownCB, HcUpCB, false, false, TwoTermUp>(
            inv.hc, hc_sc, live, lds_prefix, barrier_phase);
    }

    template <bool TwoTermUp>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCHead1024Q8Kernel(GroupedVerifierHCHeadInvocation inv)
    {
        __shared__ float lds_prefix[kPrefix1024LdsFloats];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;
        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        unsigned barrier_phase = 0u;
        executeVerifierHCPrefix1024Q8<false, false, TwoTermUp>(
            inv.hc, hc_sc, live, lds_prefix, barrier_phase);
    }

    /** @brief Complete 19-codebook generic terminal HC Head kernel (TwoTermQ8 or SingleQ8). */
    __global__ __launch_bounds__(kThreads, 1)
    void groupedVerifierHCHeadGenericKernel(GroupedVerifierHCHeadInvocation inv)
    {
        __shared__ float lds_buf[4096];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;
        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        if (inv.two_term_up)
        {
            executeVerifierHCPrefix<-1, -1, false>(inv.hc, hc_sc, live, decoder, lds_buf, barrier_phase);
            return;
        }

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const int blocks_r = R >> 5;

        // Phase 1: Optional PrevWrite + BranchRMSNorm + normQ8
        {
            const int total_branches = live * 4;
            for (int task = bid; task < total_branches; task += gdim)
            {
                const int row = task >> 2;
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const float *branch_gain = inv.hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H);
                float partial = 0.0f;
                if (inv.hc.has_previous_write)
                {
                    const float gate = qwen4exp::branch_norm_native::residualGate(inv.hc.prev_write_gates[task]);
                    const float *res = inv.hc.prev_write_residual + base;
                    const float *blk = inv.hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                    for (int c = tid; c < H; c += kThreads)
                    {
                        const float x = qwen4exp::branch_norm_native::residualValue(res[c], gate, blk[c]);
                        inv.hc.trunk_out[base + static_cast<std::size_t>(c)] = x;
                        partial = fmaf(x, x, partial);
                    }
                }
                else
                {
                    const float *src = inv.hc.trunk_out + base;
                    for (int c = tid; c < H; c += kThreads)
                    {
                        const float x = src[c];
                        partial = fmaf(x, x, partial);
                    }
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_buf, static_cast<unsigned>(tid), true);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, inv.hc.hc_eps);
                for (int c = tid; c < H; c += kThreads)
                {
                    inv.hc.normalized_out[base + static_cast<std::size_t>(c)] =
                        qwen4exp::branch_norm_native::normalizedElement(
                            inv.hc.trunk_out[base + static_cast<std::size_t>(c)], inv_rms, branch_gain[c]);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int b_per_h = H >> 5;
                const int sg = tid >> 5;
                const int wl = tid & 31;
                for (int b = sg; b < b_per_h; b += 8)
                {
                    const std::size_t off = base + static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const std::size_t blk = static_cast<std::size_t>(task) * static_cast<std::size_t>(b_per_h) + static_cast<std::size_t>(b);
                    quantizeBlock32Exact<false>(inv.hc.normalized_out[off], hc_sc.normQ8(), hc_sc.normMeta(), off, blk);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier(hc_sc.bar, grid_size, barrier_phase);
        }

        // Phase 2: Complete 19-codebook hc_down [R, 4*H]
        float *raw_down_dst = inv.hc.raw_down_out ? inv.hc.raw_down_out : hc_sc.hcDownPartials();
        orderedQuantisedProjMultiRow<-1, false>(
            inv.hc.hc_down.quantised, inv.hc.hc_down.k_partitions, live, R, 4 * H,
            hc_sc.normQ8(), hc_sc.normMeta(), decoder, lds_buf,
            DirectRowMajorStore{raw_down_dst, R});
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // Phase 3a: /4-SiLU + SingleQ8
        {
            const int total_r_blks = live * blocks_r;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            for (int b = bid * 8 + sg; b < total_r_blks; b += gdim * 8)
            {
                const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                const float scaled = raw_down_dst[off] * 0.25f;
                const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (inv.hc.activated_down_out) inv.hc.activated_down_out[off] = value;
                if (!isfinite(value)) __builtin_trap();
                quantizeBlock32Exact<false>(value, hc_sc.downP(), hc_sc.downPMeta(), off, static_cast<std::size_t>(b));
            }
            gridBarrier(hc_sc.bar, grid_size, barrier_phase);
        }

        // Phase 3b: Complete 19-codebook SingleQ8 hc_up [4*H, R]
        orderedQuantisedProjMultiRow<-1, false>(
            inv.hc.hc_up.quantised, inv.hc.hc_up.k_partitions, live, 4 * H, R,
            hc_sc.downP(), hc_sc.downPMeta(), decoder, lds_buf,
            DirectRowMajorStore{inv.hc.read_logits_out, 4 * H});
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // Phase 3c: ResidualRead -> mixed_out
        const int total_out = live * H;
        for (int idx = bid * kThreads + tid; idx < total_out; idx += gdim * kThreads)
        {
            const int row = idx / H;
            const int ch = idx - row * H;
            const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
            float mixed = 0.0f;
            for (int br = 0; br < 4; ++br)
            {
                const std::size_t off = row4 + static_cast<std::size_t>(br * H + ch);
                mixed = appendReadBranch0ULP(mixed, inv.hc.read_logits_out[off], inv.hc.normalized_out[off]);
            }
            inv.hc.mixed_out[idx] = mixed * 0.25f;
        }
    }
} // namespace

std::size_t groupedVerifierHCHeadScratchBytes(int row_capacity, int hidden, int low_rank) noexcept
{
    return hcPrefixScratchBytes(row_capacity, hidden, low_rank);
}

hipError_t prepareROCmGroupedVerifierHCHead(
    const GroupedVerifierHCHeadInvocation &invocation,
    int device_ordinal,
    GroupedVerifierHCHeadAdmission &admission) noexcept
{
    const auto isValidHeadOp = [](const VerifierMatrixOperand &op) noexcept {
        if (op.encoding == WeightEncoding::NativeQuantised)
            return true;
        return op.floating_weights != nullptr &&
               (op.encoding == WeightEncoding::FP16 ||
                op.encoding == WeightEncoding::BF16 ||
                op.encoding == WeightEncoding::FP32);
    };
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hc.hidden <= 0 || (invocation.hc.hidden % 64) != 0 ||
        invocation.hc.low_rank <= 0 || (invocation.hc.low_rank % 32) != 0 ||
        !invocation.hc.trunk_out || !invocation.hc.norm_gain || !invocation.hc.normalized_out ||
        !invocation.hc.mixed_out ||
        !isValidHeadOp(invocation.hc.hc_down) ||
        !isValidHeadOp(invocation.hc.hc_up) ||
        !invocation.scratch ||
        invocation.scratch_bytes < groupedVerifierHCHeadScratchBytes(
            invocation.row_capacity, invocation.hc.hidden, invocation.hc.low_rank))
    {
        return hipErrorInvalidValue;
    }

    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess) return st;

    int cu_count = 0;
    int arch_major = 0;
    int warp_size = 0;
    try
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device_ordinal);
        cu_count = hw.compute_units;
        arch_major = llaminar2::rocmHardwareArchMajor(hw);
        warp_size = hw.native_wave_width;
        st = (cu_count > 0 && warp_size > 0) ? hipSuccess : hipErrorInvalidDevice;
    }
    catch (...)
    {
        st = hipErrorInvalidDevice;
    }

    const bool has_floating =
        (invocation.hc.hc_down.encoding != WeightEncoding::NativeQuantised) ||
        (invocation.hc.hc_up.encoding != WeightEncoding::NativeQuantised);
    const int down_cb = invocation.hc.hc_down.quantised.codebook_id;
    const int up_cb = invocation.hc.hc_up.quantised.codebook_id;
    const bool fast_q8 = !has_floating && (down_cb == 19) && (up_cb == 19);
    const bool down_iq4 = !has_floating && (down_cb == 4);
    const bool up_iq4 = !has_floating && (up_cb == 4);
    const bool fast_geom_ok =
        (arch_major == 9) && (warp_size == 64) &&
        (invocation.hc.hidden == 2560) && (invocation.hc.low_rank == 320) &&
        (invocation.hc.hc_down.k_partitions == 16) &&
        (invocation.two_term_up || invocation.hc.hc_up.k_partitions <= 1 ||
         invocation.hc.hc_up.k_partitions == (invocation.hc.low_rank >> 5));
    const bool fast_geom_2048_ok =
        (arch_major == 9) && (warp_size == 64) &&
        (invocation.hc.hidden == 2048) && (invocation.hc.low_rank == 256) &&
        (invocation.hc.hc_down.k_partitions == 16) &&
        (invocation.two_term_up || invocation.hc.hc_up.k_partitions <= 1 ||
         invocation.hc.hc_up.k_partitions == (invocation.hc.low_rank >> 5));
    const bool fast_iq4 =
        !has_floating && !fast_q8 && fast_geom_ok &&
        (down_cb == 4 || down_cb == 19) && (up_cb == 4 || up_cb == 19);
    const bool fast_q456 =
        !has_floating && !fast_q8 && !fast_iq4 &&
        ((down_cb == 7 && up_cb == 7) || (down_cb == 5 && up_cb == 5) ||
         (down_cb == 8 && up_cb == 8) || (down_cb == 19 && up_cb == 8));
    const bool fast_1024 = has_floating || fast_q8 || fast_iq4 || fast_q456;
    const bool fast_m1 =
        fast_q8 && fast_geom_ok && (cu_count == 60) && (invocation.row_capacity == 1);
    const bool fast_m1_2048 =
        fast_q8 && fast_geom_2048_ok && (cu_count == 60) && (invocation.row_capacity == 1);
    const void *fn = nullptr;
    int launch_threads = kThreads;
    if (has_floating)
    {
        if (invocation.hc.hc_up.encoding != WeightEncoding::NativeQuantised && !invocation.hc.read_logits_out)
        {
            if (prev_device >= 0 && prev_device != device_ordinal)
                (void)hipSetDevice(prev_device);
            return hipErrorInvalidValue;
        }
        fn = detail::getHCHeadVerifierKernelFloat();
        launch_threads = kThreads1024;
    }
    else if (fast_m1)
    {
        fn = invocation.two_term_up
            ? reinterpret_cast<const void *>(&groupedVerifierHCHead1024M1Q8Kernel<true, 2560, 320>)
            : reinterpret_cast<const void *>(&groupedVerifierHCHead1024M1Q8Kernel<false, 2560, 320>);
        launch_threads = kThreads1024;
    }
    else if (fast_m1_2048)
    {
        fn = invocation.two_term_up
            ? reinterpret_cast<const void *>(&groupedVerifierHCHead1024M1Q8Kernel<true, 2048, 256>)
            : reinterpret_cast<const void *>(&groupedVerifierHCHead1024M1Q8Kernel<false, 2048, 256>);
        launch_threads = kThreads1024;
    }
    else if (fast_q8)
    {
        fn = invocation.two_term_up
            ? reinterpret_cast<const void *>(&groupedVerifierHCHead1024Q8Kernel<true>)
            : reinterpret_cast<const void *>(&groupedVerifierHCHead1024Q8Kernel<false>);
        launch_threads = kThreads1024;
    }
    else if (fast_iq4)
    {
        auto select_iq4 = [&]<bool TT>() -> const void * {
            if (down_iq4 && up_iq4)
                return reinterpret_cast<const void *>(&groupedVerifierHCHead1024IQ4Kernel<TT, true, true>);
            if (down_iq4)
                return reinterpret_cast<const void *>(&groupedVerifierHCHead1024IQ4Kernel<TT, true, false>);
            return reinterpret_cast<const void *>(&groupedVerifierHCHead1024IQ4Kernel<TT, false, true>);
        };
        fn = invocation.two_term_up
            ? select_iq4.template operator()<true>()
            : select_iq4.template operator()<false>();
        launch_threads = kThreads1024;
    }
    else if (fast_q456)
    {
        auto select_q456 = [&]<bool TT>() -> const void * {
            if (down_cb == 7 && up_cb == 7)
                return reinterpret_cast<const void *>(&groupedVerifierHCHead1024CBKernel<7, 7, TT>);
            if (down_cb == 5 && up_cb == 5)
                return reinterpret_cast<const void *>(&groupedVerifierHCHead1024CBKernel<5, 5, TT>);
            if (down_cb == 8 && up_cb == 8)
                return reinterpret_cast<const void *>(&groupedVerifierHCHead1024CBKernel<8, 8, TT>);
            return reinterpret_cast<const void *>(&groupedVerifierHCHead1024CBKernel<19, 8, TT>);
        };
        fn = invocation.two_term_up
            ? select_q456.template operator()<true>()
            : select_q456.template operator()<false>();
        launch_threads = kThreads1024;
    }
    else
    {
        if (!invocation.hc.read_logits_out)
        {
            if (prev_device >= 0 && prev_device != device_ordinal)
                (void)hipSetDevice(prev_device);
            return hipErrorInvalidValue;
        }
        fn = reinterpret_cast<const void *>(&groupedVerifierHCHeadGenericKernel);
        launch_threads = kThreads;
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmGroupedVerifierHCHead",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device_ordinal),
            "down=" + std::to_string(down_cb) + " up=" + std::to_string(up_cb));
    }

    int max_blocks_per_cu = 0;
    if (st == hipSuccess && cu_count > 0)
        st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    GroupedVerifierHCHeadInvocation bound = invocation;
    bound.hc.injection = {};
    bound.hc.injection_out = nullptr;
    if (bound.hc.optional_read_logits_omittable && fast_1024 && !has_floating && (bound.hc.low_rank >> 5) <= 10)
        bound.hc.read_logits_out = nullptr;
    if (!fast_1024 || has_floating)
    {
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidDevice;
    }

    admission.invocation = bound;
    admission.function = fn;
    admission.block_dim = static_cast<unsigned>(launch_threads);
    const int per_cu = fast_1024 ? 1 : std::min(max_blocks_per_cu, 4);
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
    // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with cross-CTA barriers.
    const int usable_cus = (per_cu == 1)
        ? llaminar2::rocmSafe1WGPerCUPersistentCUs(arch_major, warp_size, cu_count)
        : cu_count;
    admission.grid_dim = static_cast<unsigned>(usable_cus * per_cu);
    return hipSuccess;
}

hipError_t launchROCmGroupedVerifierHCHead(
    const GroupedVerifierHCHeadAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!stream || !admission.function || admission.grid_dim == 0u || admission.block_dim == 0u)
        return hipErrorInvalidValue;
    GroupedVerifierHCHeadInvocation arg = admission.invocation;
    void *params[] = {&arg};
    return hipLaunchKernel(
        admission.function,
        dim3(admission.grid_dim, 1u, 1u),
        dim3(admission.block_dim, 1u, 1u),
        params,
        0u,
        stream);
}
} // namespace llaminar2::rocm::grouped_verifier_hc_head
