/**
 * @file CUDARetainedPrefillHCUp.cuh
 * @brief Fused 96-layer HyperConnection Up (Two-Term Q8_0/Q4_0) + ResidualRead + FP16/SingleQ8 megakernel stage.
 *
 * Eliminates BOTH the 20.97 MB `normalized_out` write in Phase 1 AND the 41.94 MB `read_logits_out` R+W +
 * 20.97 MB `normalized_out` read + Phase 3b `grid_sync()` across all 48 HCFFN + 36 GDN + 12 QSA layers
 * (`-6.04 GB` DRAM traffic per PF595 pass!).
 *
 * Tile geometry: `BM = 32` rows x `BN = 32` hidden cols x all `4` HC branches simultaneously (`128` output cols),
 * `BK = 32` (`10` K-blocks for `low_rank = 320`), `1,280` tiles on `M = 512` (`8.0` exact waves on `160` CTAs)
 * and `240` tiles on `M = 83` (`1.5` waves).
 *
 * Arithmetic contract:
 *  - Preserves exact two-term Q8 IMMA separation (`sum0` primary + `sum1` residual -> `__fadd_rn(sum0, sum1)`).
 *  - Recomputes `normalizedElement(trunk_out[r, br, ch], inv_rms[r, br], norm_gain[br, ch])` on the fly
 *    using Phase 1's 8 KB `inv_rms` table stored in unused `sptr(2)`.
 *  - Folds branches in exact canonical `0 -> 1 -> 2 -> 3` `appendReadBranch` order, scales by `0.25f`, and
 *    emits `mixed_out`, `fp16_out`, and/or warp-32 Q8 `(codes, scales, sums)` directly from registers.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

namespace llaminar2::cuda::retained_prefill
{
    struct alignas(16) FusedHCUpArgs
    {
        const int8_t *prim_codes;
        const float *prim_scales;
        const int8_t *res_codes;
        const float *res_scales;
        const uint8_t *w_payload;
        const uint16_t *w_scales;
        const float *trunk_out;
        const float *norm_gain;
        const float *inv_rms_buf;
        float *mixed_out;
        __half *fp16_out;
        int8_t *q8_codes_out;
        float *q8_scales_out;
        int16_t *q8_sums_out;
        int M;
        int hidden;
        int blocks;
        int N;
        int cta_id;
        int num_ctas;
    };

    /**
     * @brief Inlined 1-arg body for Fused Two-Term HC Up (`Q8_0`) + ResidualRead + FP16/SingleQ8.
     *
     * Args live in `sh` offset `16,384` (outside `s_rl[4][32][32]`) so 20+ base pointers stay in SMEM
     * instead of registers -> `0B` spills across all 25 targets at 2 CTAs/SM.
     */
    static __device__ __forceinline__ void persistentFusedHCUpReadQ8Body(PrefillTwoTermImmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(sizeof(PrefillTwoTermImmaShared) >= 16384u + sizeof(FusedHCUpArgs),
            "PrefillTwoTermImmaShared must fit 16,384 B s_rl[4][32][32] overlay + FusedHCUpArgs");

        using namespace ::llaminar2::cuda::prefill;
        auto *raw  = reinterpret_cast<uint8_t *>(&sh);
        const auto &a = *reinterpret_cast<const FusedHCUpArgs *>(raw + 16384u);
        if (a.M <= 0 || a.hidden <= 0 || a.blocks <= 0 || a.N != 4 * a.hidden)
            return;

        // Single-stage zero-overlap SMEM layout (12,800 B <= 16,384 B; 2 CTAs/SM hides cp.async latency!):
        //   s_ap[32][8]  (int32_t)  =  2,048 B (offset      0)
        //   s_ar[32][8]  (int32_t)  =  2,048 B (offset  2,048)
        //   s_b[128][8]  (int32_t)  =  8,192 B (offset  4,096)
        //   s_sp[32]     (float)    =    128 B (offset 12,288)
        //   s_sr[32]     (float)    =    128 B (offset 12,416)
        //   s_sb[128]    (uint16_t) =    256 B (offset 12,544 -> end 12,800 B)
        auto *s_ap = reinterpret_cast<int32_t  (*)[8]>(raw);            //  2,048 B
        auto *s_ar = reinterpret_cast<int32_t  (*)[8]>(raw + 2048u);    //  2,048 B
        auto *s_b  = reinterpret_cast<int32_t  (*)[8]>(raw + 4096u);    //  8,192 B
        auto *s_sp = reinterpret_cast<float    *>(raw + 12288u);        //    128 B
        auto *s_sr = reinterpret_cast<float    *>(raw + 12416u);        //    128 B
        auto *s_sb = reinterpret_cast<uint16_t *>(raw + 12544u);        //    256 B -> 12,800 B total
        auto *s_rl = reinterpret_cast<float    (*)[32][32]>(raw);       // 16,384 B epilogue overlay

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int tiles_n = a.hidden >> 5;   // hidden / 32
        const int total_tiles = ((a.M + 31) >> 5) * tiles_n;

#pragma unroll 1
        for (int tile = a.cta_id; tile < total_tiles; tile += a.num_ctas)
        {
            const int tm = tile / tiles_n;
            const int tn = tile - tm * tiles_n;
            const int rb = tm * 32;
            const int cb = tn * 32;
            const int blocks = a.blocks;
            const int hidden = a.hidden;
            const int N = a.N;
            const int M = a.M;

            float sum[4][4] = {};

#pragma unroll 1
            for (int blk = 0; blk < blocks; ++blk)
            {
                if (tid < 64)
                {
                    const int r = tid >> 1, h = tid & 1, gr = rb + r;
                    const bool vr = gr < M;
                    const std::size_t off = (static_cast<std::size_t>(gr) * blocks + blk) * 32u + h * 16u;
                    const int sw = ((r & 1) ^ h) * 4;
                    cp_async_cg_16_zfill_128(&s_ap[r][sw], vr ? (a.prim_codes + off) : a.prim_codes, vr ? 16 : 0);
                    cp_async_cg_16_zfill_128(&s_ar[r][sw], vr ? (a.res_codes + off) : a.res_codes, vr ? 16 : 0);
                    if (h == 0)
                    {
                        const std::size_t soff = static_cast<std::size_t>(gr) * blocks + blk;
                        cp_async_ca_4_zfill(&s_sp[r], vr ? (a.prim_scales + soff) : a.prim_scales, vr ? 4 : 0);
                        cp_async_ca_4_zfill(&s_sr[r], vr ? (a.res_scales + soff) : a.res_scales, vr ? 4 : 0);
                    }
                }
                {
                    const int cf = tid >> 1;      // 0..127 (br*32 + c)
                    const int br = cf >> 5;       // 0..3
                    const int c  = cf & 31;       // 0..31
                    const int h  = tid & 1;       // 0..1
                    const int gc = br * hidden + cb + c;
                    const std::size_t elem = static_cast<std::size_t>(blk) * N + gc;
                    cp_async_cg_16_zfill_128(
                        &s_b[cf][((cf & 1) ^ h) * 4],
                        a.w_payload + elem * 32u + h * 16u, 16);
                }
                if (tid >= 64 && tid < 80)
                {
                    const int si = tid - 64;
                    const int br = si >> 2;
                    const int q  = si & 3;
                    const int gc = br * hidden + cb + q * 8;
                    const uint16_t *wsc = a.w_scales;
                    const bool sc_aligned16 = ((hidden & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(wsc) & 15u) == 0u);
                    if (sc_aligned16)
                    {
                        cp_async_cg_16_zfill_128(&s_sb[br * 32 + q * 8], wsc + static_cast<std::size_t>(blk) * N + gc, 16);
                    }
                    else
                    {
#pragma unroll 1
                        for (int j = 0; j < 8; ++j)
                            s_sb[br * 32 + q * 8 + j] = __ldg(wsc + static_cast<std::size_t>(blk) * N + gc + j);
                    }
                }
                cp_async_commit();
                cp_async_wait<0>();
                __syncthreads();

                const int wm = warp >> 2;
                const int br_w = warp & 3;
                const int row_ld = wm * 16 + (lane & 15);
                const int swz_a = ((row_ld & 1) ^ (lane >> 4)) * 4;
                const int r0 = wm * 16 + (lane >> 2);
                const int r1 = r0 + 8;
                const int c0 = (lane & 3) * 2;
                const int col_ld_off = lane & 7;
                const int bhalf_ld = (lane >> 3) & 1;

                uint32_t ap[4], ar[4];
                const uint32_t pap = static_cast<uint32_t>(__cvta_generic_to_shared(&s_ap[row_ld][swz_a]));
                const uint32_t par = static_cast<uint32_t>(__cvta_generic_to_shared(&s_ar[row_ld][swz_a]));
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(ap[0]), "=r"(ap[1]), "=r"(ap[2]), "=r"(ap[3]) : "r"(pap));
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(ar[0]), "=r"(ar[1]), "=r"(ar[2]), "=r"(ar[3]) : "r"(par));
                const float sp0 = s_sp[r0], sp1 = s_sp[r1];
                const float sr0 = s_sr[r0], sr1 = s_sr[r1];

#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int bc = br_w * 32 + nf * 8 + col_ld_off;
                    const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[bc][((bc & 1) ^ bhalf_ld) * 4]));
                    uint32_t bf[2];
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                    const int sc_off = br_w * 32 + nf * 8 + c0;
                    const uint32_t spair = *reinterpret_cast<const uint32_t *>(&s_sb[sc_off]);
                    const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&spair));
                    const float ws0 = ws01.x, ws1 = ws01.y;

                    int32_t dp[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(dp, ap, bf);
                    int32_t dr[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(dr, ar, bf);
                    sum[nf][0] = __fadd_rn(sum[nf][0], __fadd_rn(
                        device_native_quantised_contract::singleScaleBlock(dp[0], ws0, sp0),
                        device_native_quantised_contract::singleScaleBlock(dr[0], ws0, sr0)));
                    sum[nf][1] = __fadd_rn(sum[nf][1], __fadd_rn(
                        device_native_quantised_contract::singleScaleBlock(dp[1], ws1, sp0),
                        device_native_quantised_contract::singleScaleBlock(dr[1], ws1, sr0)));
                    sum[nf][2] = __fadd_rn(sum[nf][2], __fadd_rn(
                        device_native_quantised_contract::singleScaleBlock(dp[2], ws0, sp1),
                        device_native_quantised_contract::singleScaleBlock(dr[2], ws0, sr1)));
                    sum[nf][3] = __fadd_rn(sum[nf][3], __fadd_rn(
                        device_native_quantised_contract::singleScaleBlock(dp[3], ws1, sp1),
                        device_native_quantised_contract::singleScaleBlock(dr[3], ws1, sr1)));
                }
                __syncthreads();
            }

            // Publish read_logits into s_rl[4][32][32] overlay (16,384 B)
            {
                const int wm = warp >> 2;
                const int br_w = warp & 3;
                const int r0 = wm * 16 + (lane >> 2);
                const int r1 = r0 + 8;
                const int c0 = (lane & 3) * 2;
#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int cc = nf * 8 + c0;
                    s_rl[br_w][r0][cc]     = sum[nf][0];
                    s_rl[br_w][r0][cc + 1] = sum[nf][1];
                    s_rl[br_w][r1][cc]     = sum[nf][2];
                    s_rl[br_w][r1][cc + 1] = sum[nf][3];
                }
            }
            __syncthreads();

            // Fused ResidualRead (exact 0->1->2->3 appendReadBranch) + FP16 / SingleQ8 publication directly from regs!
            const int ch = cb + lane;
            const float ng0 = __ldg(a.norm_gain + 0 * hidden + ch);
            const float ng1 = __ldg(a.norm_gain + 1 * hidden + ch);
            const float ng2 = __ldg(a.norm_gain + 2 * hidden + ch);
            const float ng3 = __ldg(a.norm_gain + 3 * hidden + ch);
#pragma unroll 1
            for (int r = warp; r < 32; r += 8)
            {
                const int gr = rb + r;
                if (gr < M)
                {
                    const std::size_t r4 = static_cast<std::size_t>(gr) * N;
                    const std::size_t r1_off = static_cast<std::size_t>(gr) * hidden + ch;
                    const float ir0 = a.inv_rms_buf[static_cast<std::size_t>(gr) * 4u + 0u];
                    const float ir1 = a.inv_rms_buf[static_cast<std::size_t>(gr) * 4u + 1u];
                    const float ir2 = a.inv_rms_buf[static_cast<std::size_t>(gr) * 4u + 2u];
                    const float ir3 = a.inv_rms_buf[static_cast<std::size_t>(gr) * 4u + 3u];
                    const float tr0 = ldcs_f32(a.trunk_out + r4 + 0u * hidden + ch);
                    const float tr1 = ldcs_f32(a.trunk_out + r4 + 1u * hidden + ch);
                    const float tr2 = ldcs_f32(a.trunk_out + r4 + 2u * hidden + ch);
                    const float tr3 = ldcs_f32(a.trunk_out + r4 + 3u * hidden + ch);
                    float sum_v = 0.0f;
                    sum_v = qwen4exp::branch_norm_native::appendReadBranch(
                        sum_v, s_rl[0][r][lane], qwen4exp::branch_norm_native::normalizedElement(tr0, ir0, ng0));
                    sum_v = qwen4exp::branch_norm_native::appendReadBranch(
                        sum_v, s_rl[1][r][lane], qwen4exp::branch_norm_native::normalizedElement(tr1, ir1, ng1));
                    sum_v = qwen4exp::branch_norm_native::appendReadBranch(
                        sum_v, s_rl[2][r][lane], qwen4exp::branch_norm_native::normalizedElement(tr2, ir2, ng2));
                    sum_v = qwen4exp::branch_norm_native::appendReadBranch(
                        sum_v, s_rl[3][r][lane], qwen4exp::branch_norm_native::normalizedElement(tr3, ir3, ng3));
                    sum_v = __fmul_rn(sum_v, 0.25f);
                    if (a.mixed_out != nullptr)
                        a.mixed_out[r1_off] = sum_v;
                    if (a.fp16_out != nullptr)
                        a.fp16_out[r1_off] = __float2half_rn(sum_v);
                    if (a.q8_codes_out != nullptr)
                    {
                        const std::size_t q_blk = static_cast<std::size_t>(gr) * tiles_n + tn;
                        quantizeWarp32BlockQ8(
                            sum_v,
                            a.q8_codes_out + q_blk * 32u,
                            a.q8_scales_out + q_blk,
                            a.q8_sums_out ? (a.q8_sums_out + q_blk * 4u) : nullptr,
                            static_cast<unsigned>(lane));
                    }
                }
            }
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Fused Two-Term HC Up (`Q8_0`) + ResidualRead + FP16/SingleQ8 publication wrapper.
     */
    static __device__ __forceinline__ void persistentFusedHCUpReadQ8(
        PrefillTwoTermImmaShared &sh,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        int hidden,
        const float *__restrict__ trunk_out,
        const float *__restrict__ norm_gain,
        const float *__restrict__ inv_rms_buf,
        float *__restrict__ mixed_out,
        __half *__restrict__ fp16_out,
        int8_t *__restrict__ q8_codes_out,
        float *__restrict__ q8_scales_out,
        int16_t *__restrict__ q8_sums_out,
        int cta_id,
        int num_ctas)
    {
        if (threadIdx.x == 0u)
        {
            auto &a = *reinterpret_cast<FusedHCUpArgs *>(reinterpret_cast<uint8_t *>(&sh) + 16384u);
            a.prim_codes = prim_codes;
            a.prim_scales = prim_scales;
            a.res_codes = res_codes;
            a.res_scales = res_scales;
            a.w_payload = w.payload;
            a.w_scales = static_cast<const uint16_t *>(w.scales);
            a.trunk_out = trunk_out;
            a.norm_gain = norm_gain;
            a.inv_rms_buf = inv_rms_buf;
            a.mixed_out = mixed_out;
            a.fp16_out = fp16_out;
            a.q8_codes_out = q8_codes_out;
            a.q8_scales_out = q8_scales_out;
            a.q8_sums_out = q8_sums_out;
            a.M = M;
            a.hidden = hidden;
            a.blocks = static_cast<int>(w.blocks_per_row);
            a.N = w.n;
            a.cta_id = cta_id;
            a.num_ctas = num_ctas;
        }
        __syncthreads();
        persistentFusedHCUpReadQ8Body(sh);
    }

    /**
     * @brief Lightweight deterministic 1-warp-per-row Shared Expert Gate Dot (`sigmoid(dot(mixed, gate_vec))`).
     *
     * Runs on L2-hot `hc_mixed_out` (`5.24 MB` < `6 MB` L2) right before Phase 4b (~2.5 us, 0 extra grid_sync!).
     */
    __device__ __forceinline__ void phasePrefillSharedGateDotOnly(
        int live_rows,
        int hidden,
        const float *__restrict__ x,
        const float *__restrict__ shared_gate_vec,
        float *__restrict__ shared_gate_out,
        int cta_id,
        int num_ctas)
    {
        if (shared_gate_vec == nullptr || shared_gate_out == nullptr)
            return;
        const int warp = static_cast<int>(threadIdx.x >> 5);
        const int lane = static_cast<int>(threadIdx.x & 31u);
        const int total_warps = num_ctas * 8;
        const int hidden4 = hidden >> 2;
        const bool aligned4 = ((hidden & 3) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(shared_gate_vec) & 15u) == 0u);
#pragma unroll 1
        for (int row = cta_id * 8 + warp; row < live_rows; row += total_warps)
        {
            const float *xr = x + static_cast<std::size_t>(row) * hidden;
            float acc = 0.0f;
            if (aligned4)
            {
                const auto *x4 = reinterpret_cast<const float4 *>(xr);
                const auto *g4 = reinterpret_cast<const float4 *>(shared_gate_vec);
#pragma unroll 1
                for (int i = lane; i < hidden4; i += 32)
                {
                    const float4 xv = x4[i];
                    const float4 gv = __ldg(g4 + i);
                    acc = fmaf(xv.x, gv.x, fmaf(xv.y, gv.y, fmaf(xv.z, gv.z, fmaf(xv.w, gv.w, acc))));
                }
            }
            else
            {
#pragma unroll 1
                for (int c = lane; c < hidden; c += 32)
                    acc = fmaf(xr[c], __ldg(shared_gate_vec + c), acc);
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, m));
            if (lane == 0)
                shared_gate_out[row] = 1.0f / (1.0f + expf(-acc));
        }
    }
} // namespace llaminar2::cuda::retained_prefill
