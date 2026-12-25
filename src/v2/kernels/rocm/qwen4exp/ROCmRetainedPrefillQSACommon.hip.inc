/**
 * @file ROCmRetainedPrefillQSACommon.hip.inc
 * @brief Device phase implementations and persistent QSA Pre/Post prefill megakernel templates.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSALayout.hip.inc"

namespace llaminar2::rocm::retained_prefill_qsa
{
namespace
{
    // =========================================================================
    // Subgroup-32 and Float4-Group-8 Q8 Quantization Helpers
    // =========================================================================
    template <int XorMask>
    __device__ __forceinline__ float fastXorF32(float v)
    {
#if defined(__GFX9__)
        return __uint_as_float(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(__float_as_uint(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    template <int XorMask>
    __device__ __forceinline__ std::int32_t fastXorI32(std::int32_t v)
    {
#if defined(__GFX9__)
        return static_cast<std::int32_t>(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(static_cast<unsigned>(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    /** @brief Exhaustively 0-ULP (0 / 2^32 diffs) HC read branch update skipping v_div_scale on the hot path. */
    __device__ __forceinline__ float appendReadBranch0ULP(float sum, float logit, float normalized)
    {
        const float d = 1.0f + expf(-logit);
        float gate;
        if (__builtin_expect(d < 4.2535295865117308e37f, 1))
        {
            float r = __builtin_amdgcn_rcpf(d);
            r = fmaf(fmaf(-d, r, 1.0f), r, r);
            gate = fmaf(fmaf(-d, r, 1.0f), r, r);
        }
        else
        {
            gate = 1.0f / d;
        }
        return fmaf(gate, normalized, sum);
    }

    __device__ __forceinline__ void quantizeFloat4Group8(
        float4 v,
        std::uint32_t *__restrict__ out_q8_u32,
        float *__restrict__ out_scales,
        std::size_t vec_idx,
        std::size_t blk_idx)
    {
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = max(-127, min(127, static_cast<int>(rintf(v.x * inv))));
        const int q1 = max(-127, min(127, static_cast<int>(rintf(v.y * inv))));
        const int q2 = max(-127, min(127, static_cast<int>(rintf(v.z * inv))));
        const int q3 = max(-127, min(127, static_cast<int>(rintf(v.w * inv))));
        const std::uint32_t packed =
            (static_cast<std::uint32_t>(q0 & 0xFF)) |
            (static_cast<std::uint32_t>(q1 & 0xFF) << 8u) |
            (static_cast<std::uint32_t>(q2 & 0xFF) << 16u) |
            (static_cast<std::uint32_t>(q3 & 0xFF) << 24u);
        out_q8_u32[vec_idx] = packed;
        if ((threadIdx.x & 7u) == 0u)
            out_scales[blk_idx] = scale;
    }

    /** @brief Bit-exact 16-lane x 2-float Q8_0 quantization (32 floats/block) for ShortChunk 32x32 P3_Up. */
    __device__ __forceinline__ void quantizeFloat2Group16(
        float2 v,
        std::uint16_t *__restrict__ out_q8_u16,
        float *__restrict__ out_scales,
        std::size_t vec2_idx,
        std::size_t blk_idx)
    {
        float amax = fmaxf(fabsf(v.x), fabsf(v.y));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = max(-127, min(127, static_cast<int>(rintf(v.x * inv))));
        const int q1 = max(-127, min(127, static_cast<int>(rintf(v.y * inv))));
        out_q8_u16[vec2_idx] = static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(q0 & 0xFF)) |
            (static_cast<std::uint32_t>(q1 & 0xFF) << 8u));
        if ((threadIdx.x & 15u) == 0u)
            out_scales[blk_idx] = scale;
    }

    __device__ __forceinline__ void quantizeSubgroup32(
        float val,
        int8_t *__restrict__ out_q8,
        float *__restrict__ out_scales,
        std::size_t elem_off,
        std::size_t blk_off)
    {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, static_cast<int>(rintf(val * inv))));
        out_q8[elem_off] = static_cast<int8_t>(q);
        if (lane == 0) out_scales[blk_off] = scale;
    }

    __device__ __forceinline__ uint32_t packHalf2(float a, float b)
    {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&h);
    }

    __device__ __forceinline__ float fdot2Pair(uint32_t a_h2, uint32_t b_h2, float acc)
    {
#if defined(__GFX9__) || defined(__GFX11__) || defined(__GFX12__)
        using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
        Half2Vec av, bv;
        *reinterpret_cast<uint32_t *>(&av) = a_h2;
        *reinterpret_cast<uint32_t *>(&bv) = b_h2;
        return __builtin_amdgcn_fdot2(av, bv, acc, false);
#else
        const float2 af = __half22float2(*reinterpret_cast<const __half2 *>(&a_h2));
        const float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&b_h2));
        return __fadd_rn(acc, __fadd_rn(__fmul_rn(af.x, bf.x), __fmul_rn(af.y, bf.y)));
#endif
    }

    __device__ __forceinline__ void quantizeTwoTermSubgroup32(
        float val,
        int8_t *__restrict__ p_q8, float *__restrict__ p_scale,
        int8_t *__restrict__ r_q8, float *__restrict__ r_scale,
        std::size_t elem_off, std::size_t blk_off)
    {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float ps = amax * (1.0f / 127.0f);
        const float pinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qp = max(-127, min(127, static_cast<int>(rintf(val * pinv))));
        {
            const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<int8_t>(qp)));
            const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
            const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
            const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
            const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
            if ((lane & 3) == 0)
                *reinterpret_cast<std::uint32_t *>(p_q8 + elem_off) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) p_scale[blk_off] = ps;

        const float res = val - static_cast<float>(qp) * ps;
        float ramax = fabsf(res);
        ramax = fmaxf(ramax, fastXorF32<16>(ramax));
        ramax = fmaxf(ramax, fastXorF32<8>(ramax));
        ramax = fmaxf(ramax, fastXorF32<4>(ramax));
        ramax = fmaxf(ramax, fastXorF32<2>(ramax));
        ramax = fmaxf(ramax, fastXorF32<1>(ramax));
        const float rs = ramax * (1.0f / 127.0f);
        const float rinv = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
        const int qr = max(-127, min(127, static_cast<int>(rintf(res * rinv))));
        {
            const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<int8_t>(qr)));
            const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
            const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
            const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
            const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
            if ((lane & 3) == 0)
                *reinterpret_cast<std::uint32_t *>(r_q8 + elem_off) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) r_scale[blk_off] = rs;
    }

    // =========================================================================
    // Phase 0: QSA PrepareReplay (replay_out + row_params_out[0..row_capacity-1])
    // =========================================================================
    __device__ __forceinline__ void phase0PrepareReplay(
        const PrefillQSAPreInvocation &inv,
        int live_rows)
    {
        const int prefix = __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens);
        const int cursor = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
        const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
        const int first_pos = __builtin_amdgcn_readfirstlane(
            inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position);
        if (cursor < 0 || cursor >= cap || prefix < 0 || prefix > cap ||
            static_cast<long long>(prefix) + live_rows > cap || first_pos < prefix)
            __builtin_trap();
        const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);

        const int tid = freshTid();
        const int gtid = static_cast<int>(blockIdx.x) * kThreads + tid;
        if (gtid == 0)
            *inv.replay_out = {prefix, live_rows, first_pos - prefix};
        const int stride = static_cast<int>(gridDim.x) * kThreads;
        for (int row = gtid; row < inv.row_capacity; row += stride)
        {
            if (row >= live_rows)
            {
                inv.row_params_out[row] = {};
            }
            else
            {
                const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (first_pos + row);
                inv.row_params_out[row] = {prefix + row + 1, cap, pos, 0, origin, cap};
            }
        }
    }

    // =========================================================================
    // Phase 1: Optional HC Write + BranchRMSNorm + SingleQ8(norm) + FP32 Inj
    //   Single-pass float4 register cache; emits inv_rms_out and skips normalized_out
    //   write on the fast path (saving 20.97 MB/layer HBM traffic!).
    // =========================================================================
    template <bool ShortChunk, bool SkipNormStore>
    __device__ __forceinline__ void phase1HCWriteNormQ8Inj(
        const PrefillQSAPreInvocation &inv,
        PrefillQSAShared &smem,
        int live_rows,
        int8_t *__restrict__ norm_q8,
        float *__restrict__ norm_scales,
        float *__restrict__ inj_partials,
        float *__restrict__ inv_rms_out,
        bool skip_norm_fp32_store,
        unsigned norm_pad_bytes = 0u)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const unsigned lane = static_cast<unsigned>(freshTid());
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const unsigned uH = static_cast<unsigned>(H);
        const unsigned vh = uH >> 2;
        const std::size_t k4 = static_cast<std::size_t>(4u) * uH;
        const std::size_t vh4 = k4 >> 2;
        const std::size_t q8_row_stride = ShortChunk ? k4 : (k4 + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(norm_pad_bytes))));
        const bool do_inj_fp32 = (inv.injection.encoding == WeightEncoding::FP32 && inv.injection_out != nullptr);
        const float *w_inj = do_inj_fp32 ? static_cast<const float *>(inv.injection.floating_weights) : nullptr;
        const int total_tasks = live_rows * 4;
        const bool fast_2row = (H <= 3072 && (H % 64) == 0 && live_rows >= 2);
        const bool fast_reg = (H <= 3072 && (H % 64) == 0);

#if defined(__GFX9__)
        if constexpr (SkipNormStore && !ShortChunk)
        {
            if ((H == 2560 || H == 2048) && live_rows >= 2)
            {
                const bool has_k4 = __builtin_amdgcn_readfirstlane(H == 2560 ? 1 : 0) != 0;
                const unsigned half = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(lane >> 7)));
                const unsigned l128 = lane & 127u;
                const int row_pairs = __builtin_amdgcn_readfirstlane((live_rows + 1) >> 1);
                const int pair_tasks = __builtin_amdgcn_readfirstlane(row_pairs * 4);
                const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                constexpr bool kUseNtRes = !ShortChunk;
                const bool has_prev = __builtin_amdgcn_readfirstlane(inv.has_previous_write ? 1 : 0) != 0;

                int iter = 0;
                #pragma unroll 1
                for (int ptask = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
                     ptask < pair_tasks;
                     ptask += __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x)), ++iter)
                {
                    const int db = iter & 1;
                    const unsigned branch = static_cast<unsigned>(ptask & 3);
                    const int row = (ptask >> 2) * 2 + static_cast<int>(half);
                    const bool valid = (row < live_rows);
                    const int t0 = row * 4 + static_cast<int>(branch);
                    const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                    float4 c[5];
                    float p_even = 0.0f, p_odd = 0.0f;
                    if (valid)
                    {
                        const auto *res0 = reinterpret_cast<const float4 *>(
                            (has_prev ? inv.prev_write_residual : inv.trunk_out) + b0);
                        if (has_prev)
                        {
                            const float raw_gate = inv.prev_write_gates[t0];
                            const float4 *__restrict__ blk0 = reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(row) * uH);
                            f32x4 *__restrict__ out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                if (k == 4u && !has_k4) continue;
                                const unsigned idx = k * 128u + l128;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + idx));
                                    c[k] = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    c[k] = res0[idx];
                                }
                            }
                            float4 bv0 = blk0[l128];
                            float4 bv1 = blk0[128u + l128];
                            const float g0 = qwen4exp::branch_norm_native::residualGate(raw_gate);
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                if (k == 4u && !has_k4) continue;
                                const unsigned idx = k * 128u + l128;
                                float4 bv_new{};
                                if (k + 2u < 4u || (k + 2u == 4u && has_k4)) bv_new = blk0[(k + 2u) * 128u + l128];
                                float4 v0 = c[k];
                                v0 = make_float4(
                                    qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv0.x),
                                    qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv0.y),
                                    qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv0.z),
                                    qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv0.w));
                                __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, out0 + idx);
                                c[k] = v0;
                                if ((k & 1u) == 0u)
                                {
                                    p_even = fmaf(v0.x, v0.x, p_even); p_even = fmaf(v0.y, v0.y, p_even);
                                    p_even = fmaf(v0.z, v0.z, p_even); p_even = fmaf(v0.w, v0.w, p_even);
                                }
                                else
                                {
                                    p_odd = fmaf(v0.x, v0.x, p_odd); p_odd = fmaf(v0.y, v0.y, p_odd);
                                    p_odd = fmaf(v0.z, v0.z, p_odd); p_odd = fmaf(v0.w, v0.w, p_odd);
                                }
                                bv0 = bv1;
                                bv1 = bv_new;
                            }
                        }
                        else
                        {
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                if (k == 4u && !has_k4) continue;
                                const unsigned idx = k * 128u + l128;
                                float4 v0;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + idx));
                                    v0 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    v0 = res0[idx];
                                }
                                c[k] = v0;
                                if ((k & 1u) == 0u)
                                {
                                    p_even = fmaf(v0.x, v0.x, p_even); p_even = fmaf(v0.y, v0.y, p_even);
                                    p_even = fmaf(v0.z, v0.z, p_even); p_even = fmaf(v0.w, v0.w, p_even);
                                }
                                else
                                {
                                    p_odd = fmaf(v0.x, v0.x, p_odd); p_odd = fmaf(v0.y, v0.y, p_odd);
                                    p_odd = fmaf(v0.z, v0.z, p_odd); p_odd = fmaf(v0.w, v0.w, p_odd);
                                }
                            }
                        }
                    }
                    smem.norm_red.sums2w[db][half][l128] = __fadd_rn(p_even, p_odd);
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    if (l128 < 64u && valid)
                    {
                        float sum = __fadd_rn(smem.norm_red.sums2w[db][half][l128], smem.norm_red.sums2w[db][half][l128 + 64u]);
                        {
                            const float p32 = __shfl_down(sum, 32, 64);
                            if (l128 < 32u) sum = __fadd_rn(sum, p32);
                        }
                        {
                            const float p16 = fastXorF32<16>(sum);
                            if (l128 < 16u) sum = __fadd_rn(sum, p16);
                        }
                        {
                            const float p8 = fastXorF32<8>(sum);
                            if (l128 < 8u) sum = __fadd_rn(sum, p8);
                        }
                        {
                            const float p4 = fastXorF32<4>(sum);
                            if (l128 < 4u) sum = __fadd_rn(sum, p4);
                        }
                        {
                            const float p2 = fastXorF32<2>(sum);
                            if (l128 < 2u) sum = __fadd_rn(sum, p2);
                        }
                        {
                            const float p1 = fastXorF32<1>(sum);
                            if (l128 < 1u) sum = __fadd_rn(sum, p1);
                        }
                        if (l128 == 0u) smem.norm_red.sums2w[db][half][0] = sum;
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    const unsigned elane = static_cast<unsigned>(freshTid());
                    const unsigned ehalf = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(elane >> 7)));
                    const unsigned el128 = elane & 127u;
                    const float4 *__restrict__ gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                    float4 g_cur{};
                    if (valid) g_cur = gain4[el128];
                    const float ir = valid
                        ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm_red.sums2w[db][ehalf][0], H, inv.hc_eps)
                        : 0.0f;
                    if (valid && el128 == 0u) inv_rms_out[t0] = ir;

                    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
                    float ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
                    if (valid)
                    {
                        const std::size_t q8_b0 = ShortChunk ? b0 : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                        std::uint32_t *__restrict__ code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_b0);
                        float *__restrict__ sc0 = norm_scales + (q8_b0 >> 5);
                        const float4 *__restrict__ w_b0 = w_inj4 + static_cast<std::size_t>(branch) * vh;
                        const float4 *__restrict__ w_b1 = w_b0 + vh4;
                        const float4 *__restrict__ w_b2 = w_b1 + vh4;
                        const float4 *__restrict__ w_b3 = w_b2 + vh4;
                        #pragma unroll
                        for (unsigned k = 0u; k < 5u; ++k)
                        {
                            if (k == 4u && !has_k4) continue;
                            const unsigned idx = k * 128u + el128;
                            const float4 q0 = c[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir, g_cur.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir, g_cur.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir, g_cur.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir, g_cur.w));
                            if (k + 1u < 4u || (k + 1u == 4u && has_k4)) g_cur = gain4[(k + 1u) * 128u + el128];
                            float4 w0{}, w1{}, w2{}, w3{};
                            if (do_inj_fp32)
                            {
                                w0 = w_b0[idx];
                                w1 = w_b1[idx];
                                w2 = w_b2[idx];
                                w3 = w_b3[idx];
                            }
                            quantizeFloat4Group8(n0, code0 + k * 128u, sc0 + k * 16u, el128, el128 >> 3);
                            if (do_inj_fp32)
                            {
                                if ((k & 1u) == 0u)
                                {
                                    ae0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, ae0))));
                                    ae1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, ae1))));
                                    ae2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, ae2))));
                                    ae3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, ae3))));
                                }
                                else
                                {
                                    ao0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, ao0))));
                                    ao1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, ao1))));
                                    ao2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, ao2))));
                                    ao3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, ao3))));
                                }
                            }
                        }
                    }
                    if (do_inj_fp32)
                    {
                        const unsigned sg = el128 >> 5;
                        auto redSg = [&](float v, int j, unsigned sg_off) __attribute__((always_inline)) {
                            v += fastXorF32<16>(v); v += fastXorF32<8>(v);
                            v += fastXorF32<4>(v);  v += fastXorF32<2>(v); v += fastXorF32<1>(v);
                            if ((el128 & 31u) == 0u) smem.norm_red.inj2w[db][ehalf][j][sg + sg_off] = v;
                        };
                        redSg(ae0, 0, 0u); redSg(ae1, 1, 0u); redSg(ae2, 2, 0u); redSg(ae3, 3, 0u);
                        redSg(ao0, 0, 4u); redSg(ao1, 1, 4u); redSg(ao2, 2, 4u); redSg(ao3, 3, 4u);
                        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        if (valid && el128 < 4u)
                        {
                            float t = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) t += smem.norm_red.inj2w[db][ehalf][el128][s];
                            inj_partials[static_cast<std::size_t>(t0) * 4u + el128] = t;
                        }
                    }
                }
                return;
            }
        }
#endif

        if (fast_2row)
        {
            const int row_pairs = (live_rows + 1) >> 1;
            const int pair_tasks = row_pairs * 4;
            const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
            constexpr bool kUseNtRes = !ShortChunk;
            #pragma unroll 1
            for (int ptask = static_cast<int>(blockIdx.x); ptask < pair_tasks; ptask += static_cast<int>(gridDim.x))
            {
                const unsigned branch = static_cast<unsigned>(ptask & 3);
                const int r0 = (ptask >> 2) * 2;
                const bool has_r1 = (r0 + 1 < live_rows);
                const int t0 = r0 * 4 + static_cast<int>(branch);
                const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                float4 c0[3], c1[3];
                float p0 = 0.0f, p1 = 0.0f;
                {
                    const float g0 = inv.has_previous_write
                        ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0]) : 0.0f;
                    const float g1 = (has_r1 && inv.has_previous_write)
                        ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0 + 4]) : 0.0f;
                    const auto *res0 = reinterpret_cast<const float4 *>(
                        (inv.has_previous_write ? inv.prev_write_residual : inv.trunk_out) + b0);
                    const auto *res1 = res0 + vh4;
                    const auto *blk0 = inv.has_previous_write
                        ? reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(r0) * uH) : nullptr;
                    const auto *blk1 = blk0 ? (blk0 + vh) : nullptr;
                    auto *out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                    auto *out1 = out0 + vh4;
                    #pragma unroll
                    for (unsigned k = 0u; k < 3u; ++k)
                    {
                        const unsigned koff = k * kThreads;
                        if (lane + koff < vh)
                        {
                            float4 v0;
                            if constexpr (kUseNtRes)
                            {
                                const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + koff) + lane);
                                v0 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                            }
                            else
                            {
                                v0 = (res0 + koff)[lane];
                            }
                            if (inv.has_previous_write)
                            {
                                const float4 bv = (blk0 + koff)[lane];
                                v0 = make_float4(
                                    qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv.x),
                                    qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv.y),
                                    qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv.z),
                                    qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv.w));
                                __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, (out0 + koff) + lane);
                            }
                            c0[k] = v0;
                            p0 = fmaf(v0.x, v0.x, p0);
                            p0 = fmaf(v0.y, v0.y, p0);
                            p0 = fmaf(v0.z, v0.z, p0);
                            p0 = fmaf(v0.w, v0.w, p0);

                            if (has_r1)
                            {
                                float4 v1;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res1 + koff) + lane);
                                    v1 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    v1 = (res1 + koff)[lane];
                                }
                                if (inv.has_previous_write)
                                {
                                    const float4 bv = (blk1 + koff)[lane];
                                    v1 = make_float4(
                                        qwen4exp::branch_norm_native::residualValue(v1.x, g1, bv.x),
                                        qwen4exp::branch_norm_native::residualValue(v1.y, g1, bv.y),
                                        qwen4exp::branch_norm_native::residualValue(v1.z, g1, bv.z),
                                        qwen4exp::branch_norm_native::residualValue(v1.w, g1, bv.w));
                                    __builtin_nontemporal_store(f32x4{v1.x, v1.y, v1.z, v1.w}, (out1 + koff) + lane);
                                }
                                c1[k] = v1;
                                p1 = fmaf(v1.x, v1.x, p1);
                                p1 = fmaf(v1.y, v1.y, p1);
                                p1 = fmaf(v1.z, v1.z, p1);
                                p1 = fmaf(v1.w, v1.w, p1);
                            }
                        }
                    }
                }
                // Parallel 0-ULP WaveOwnsBothRoots reduction for BOTH rows in 2 LDS-only barriers (zero vmcnt drain!)
                smem.norm_red.sums0[lane] = p0;
                smem.norm_red.sums1[lane] = p1;
#if defined(__GFX9__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                if (lane < 64u)
                {
                    const float left = __fadd_rn(smem.norm_red.sums0[lane], smem.norm_red.sums0[lane + 128u]);
                    const float right = __fadd_rn(smem.norm_red.sums0[lane + 64u], smem.norm_red.sums0[lane + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (lane < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (lane == 0u) smem.norm_red.sums0[0] = sum;
                }
                else if (lane < 128u && has_r1)
                {
                    const unsigned l = lane - 64u;
                    const float left = __fadd_rn(smem.norm_red.sums1[l], smem.norm_red.sums1[l + 128u]);
                    const float right = __fadd_rn(smem.norm_red.sums1[l + 64u], smem.norm_red.sums1[l + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (l < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (l == 0u) smem.norm_red.sums1[0] = sum;
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(smem.norm_red.sums0[0], H, inv.hc_eps);
                const float ir1 = has_r1
                    ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm_red.sums1[0], H, inv.hc_eps)
                    : 0.0f;
#else
                const float sq0 = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    p0, smem.norm_red.sums0, lane, true);
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(sq0, H, inv.hc_eps);
                float ir1 = 0.0f;
                if (has_r1)
                {
                    const float sq1 = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        p1, smem.norm_red.sums1, lane, true);
                    ir1 = qwen4exp::branch_norm_native::normalizationInverse(sq1, H, inv.hc_eps);
                }
                __syncthreads();
#endif
                if (lane == 0u)
                {
                    inv_rms_out[t0] = ir0;
                    if (has_r1) inv_rms_out[t0 + 4] = ir1;
                }

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                {
                    const auto *gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                    const std::size_t q8_b0 = ShortChunk ? b0 : (static_cast<std::size_t>(r0) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                    auto *code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_b0);
                    auto *code1 = ShortChunk ? (code0 + vh4) : (code0 + (q8_row_stride >> 2));
                    float *sc0 = norm_scales + (q8_b0 >> 5);
                    float *sc1 = ShortChunk ? (sc0 + (vh4 >> 3)) : (sc0 + (q8_row_stride >> 5));
                    const auto *w_b = w_inj4 + static_cast<std::size_t>(branch) * vh;

                    #pragma unroll
                    for (unsigned k = 0u; k < 3u; ++k)
                    {
                        const unsigned koff = k * kThreads;
                        if (lane + koff < vh)
                        {
                            const float4 g = (gain4 + koff)[lane];
                            const float4 q0 = c0[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir0, g.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir0, g.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir0, g.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir0, g.w));
                            if constexpr (!SkipNormStore)
                            {
                                if (!skip_norm_fp32_store)
                                    __builtin_nontemporal_store(f32x4{n0.x, n0.y, n0.z, n0.w},
                                        (reinterpret_cast<f32x4 *>(inv.normalized_out + b0) + koff) + lane);
                            }
                            quantizeFloat4Group8(n0, code0 + koff, sc0 + (koff >> 3), lane, lane >> 3);

                            float4 n1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (has_r1)
                            {
                                const float4 q1 = c1[k];
                                n1 = make_float4(
                                    qwen4exp::branch_norm_native::normalizedElement(q1.x, ir1, g.x),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.y, ir1, g.y),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.z, ir1, g.z),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.w, ir1, g.w));
                                if constexpr (!SkipNormStore)
                                {
                                    if (!skip_norm_fp32_store)
                                        __builtin_nontemporal_store(f32x4{n1.x, n1.y, n1.z, n1.w},
                                            (reinterpret_cast<f32x4 *>(inv.normalized_out + b0) + vh4 + koff) + lane);
                                }
                                quantizeFloat4Group8(n1, code1 + koff, sc1 + (koff >> 3), lane, lane >> 3);
                            }
                            if (do_inj_fp32)
                            {
                                const auto *wk = w_b + koff;
                                const float4 w0 = (wk + 0u * vh4)[lane];
                                const float4 w1 = (wk + 1u * vh4)[lane];
                                const float4 w2 = (wk + 2u * vh4)[lane];
                                const float4 w3 = (wk + 3u * vh4)[lane];
                                a0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, a0))));
                                a1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, a1))));
                                a2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, a2))));
                                a3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, a3))));
                                if (has_r1)
                                {
                                    d0 = fmaf(n1.x, w0.x, fmaf(n1.y, w0.y, fmaf(n1.z, w0.z, fmaf(n1.w, w0.w, d0))));
                                    d1 = fmaf(n1.x, w1.x, fmaf(n1.y, w1.y, fmaf(n1.z, w1.z, fmaf(n1.w, w1.w, d1))));
                                    d2 = fmaf(n1.x, w2.x, fmaf(n1.y, w2.y, fmaf(n1.z, w2.z, fmaf(n1.w, w2.w, d2))));
                                    d3 = fmaf(n1.x, w3.x, fmaf(n1.y, w3.y, fmaf(n1.z, w3.z, fmaf(n1.w, w3.w, d3))));
                                }
                            }
                        }
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned elane = static_cast<unsigned>(freshTid());
                    const unsigned sg = elane >> 5;
                    auto redSg = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((elane & 31u) == 0u) smem.norm_red.inj[j][sg] = v;
                    };
                    redSg(a0, 0); redSg(a1, 1); redSg(a2, 2); redSg(a3, 3);
                    if (has_r1) { redSg(d0, 4); redSg(d1, 5); redSg(d2, 6); redSg(d3, 7); }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (elane < (has_r1 ? 8u : 4u))
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm_red.inj[elane][s];
                        const int dst_t = (elane < 4u) ? t0 : (t0 + 4);
                        inj_partials[static_cast<std::size_t>(dst_t) * 4u + (elane & 3u)] = t;
                    }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                }
                else
                {
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                }
            }
            return;
        }

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task >> 2;
            const unsigned branch = static_cast<unsigned>(task & 3);
            const std::size_t base = static_cast<std::size_t>(task) * uH;
            const float gate = inv.has_previous_write
                ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[task])
                : 0.0f;

            if (fast_reg)
            {
                const auto *res4 = reinterpret_cast<const float4 *>(
                    (inv.has_previous_write ? inv.prev_write_residual : inv.trunk_out) + base);
                const auto *blk4 = inv.has_previous_write
                    ? reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(row) * uH)
                    : nullptr;
                auto *out4 = reinterpret_cast<float4 *>(inv.trunk_out + base);

                float4 cache[3];
                float partial = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        float4 v = res4[i];
                        if (inv.has_previous_write)
                        {
                            const float4 bv = blk4[i];
                            v = make_float4(
                                qwen4exp::branch_norm_native::residualValue(v.x, gate, bv.x),
                                qwen4exp::branch_norm_native::residualValue(v.y, gate, bv.y),
                                qwen4exp::branch_norm_native::residualValue(v.z, gate, bv.z),
                                qwen4exp::branch_norm_native::residualValue(v.w, gate, bv.w));
                            __builtin_nontemporal_store(f32x4{v.x, v.y, v.z, v.w}, reinterpret_cast<f32x4 *>(&out4[i]));
                        }
                        cache[k] = v;
                        partial = fmaf(v.x, v.x, partial);
                        partial = fmaf(v.y, v.y, partial);
                        partial = fmaf(v.z, v.z, partial);
                        partial = fmaf(v.w, v.w, partial);
                    }
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, smem.norm_red.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;

                const auto *gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                auto *norm4 = reinterpret_cast<float4 *>(inv.normalized_out + base);
                const std::size_t q8_base = ShortChunk ? base : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                auto *code4 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_base);
                float *sc_out = norm_scales + (q8_base >> 5);
                const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                const std::size_t wv_off = static_cast<std::size_t>(branch) * vh;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        const float4 p = cache[k], g = gain4[i];
                        const float4 nv = make_float4(
                            qwen4exp::branch_norm_native::normalizedElement(p.x, inv_rms, g.x),
                            qwen4exp::branch_norm_native::normalizedElement(p.y, inv_rms, g.y),
                            qwen4exp::branch_norm_native::normalizedElement(p.z, inv_rms, g.z),
                            qwen4exp::branch_norm_native::normalizedElement(p.w, inv_rms, g.w));
                        if (!skip_norm_fp32_store)
                            __builtin_nontemporal_store(f32x4{nv.x, nv.y, nv.z, nv.w}, reinterpret_cast<f32x4 *>(&norm4[i]));
                        quantizeFloat4Group8(nv, code4, sc_out, i, i >> 3);
                        if (do_inj_fp32)
                        {
                            const float4 w0 = w_inj4[0u * vh4 + wv_off + i];
                            const float4 w1 = w_inj4[1u * vh4 + wv_off + i];
                            const float4 w2 = w_inj4[2u * vh4 + wv_off + i];
                            const float4 w3 = w_inj4[3u * vh4 + wv_off + i];
                            inj0 = fmaf(nv.x, w0.x, fmaf(nv.y, w0.y, fmaf(nv.z, w0.z, fmaf(nv.w, w0.w, inj0))));
                            inj1 = fmaf(nv.x, w1.x, fmaf(nv.y, w1.y, fmaf(nv.z, w1.z, fmaf(nv.w, w1.w, inj1))));
                            inj2 = fmaf(nv.x, w2.x, fmaf(nv.y, w2.y, fmaf(nv.z, w2.z, fmaf(nv.w, w2.w, inj2))));
                            inj3 = fmaf(nv.x, w3.x, fmaf(nv.y, w3.y, fmaf(nv.z, w3.z, fmaf(nv.w, w3.w, inj3))));
                        }
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned sg = lane >> 5;
                    auto reduceInj = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((lane & 31u) == 0u) smem.norm_red.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm_red.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
            else
            {
                const float *blk_row = inv.has_previous_write
                    ? (inv.prev_write_block + static_cast<std::size_t>(row) * uH) : nullptr;
                float sum_sq = 0.0f;
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    float v = inv.has_previous_write
                        ? qwen4exp::branch_norm_native::residualValue(inv.prev_write_residual[base + c], gate, blk_row[c])
                        : inv.trunk_out[base + c];
                    if (inv.has_previous_write) inv.trunk_out[base + c] = v;
                    sum_sq = fmaf(v, v, sum_sq);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sum_sq, smem.norm_red.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;
                const float *gain_b = inv.norm_gain + static_cast<std::size_t>(branch) * uH;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
                const std::size_t q8_base = ShortChunk ? base : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    const float nv = qwen4exp::branch_norm_native::normalizedElement(inv.trunk_out[base + c], inv_rms, gain_b[c]);
                    if (!skip_norm_fp32_store) inv.normalized_out[base + c] = nv;
                    quantizeSubgroup32(nv, norm_q8, norm_scales, q8_base + c, (q8_base + c) >> 5);
                    if (do_inj_fp32)
                    {
                        const std::size_t ch4 = static_cast<std::size_t>(branch) * uH + c;
                        inj0 = fmaf(nv, w_inj[0u * k4 + ch4], inj0);
                        inj1 = fmaf(nv, w_inj[1u * k4 + ch4], inj1);
                        inj2 = fmaf(nv, w_inj[2u * k4 + ch4], inj2);
                        inj3 = fmaf(nv, w_inj[3u * k4 + ch4], inj3);
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned sg = lane >> 5;
                    auto reduceInj = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((lane & 31u) == 0u) smem.norm_red.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm_red.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
        }
    }

    __device__ __forceinline__ void phase1bReduceInject(
        const PrefillQSAPreInvocation &inv,
        const float *__restrict__ inj_partials,
        int live_rows)
    {
        if (inv.injection.encoding != WeightEncoding::FP32 || !inv.injection_out)
            return;
        const int total_elems = live_rows * 4;
        const int total_ctas = (total_elems + kThreads - 1) / kThreads;
        const int tid = freshTid();
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int idx = c * kThreads + tid;
            if (idx >= total_elems) continue;
            const int row = idx >> 2;
            const int j = idx & 3;
            const std::size_t rb = static_cast<std::size_t>(row) * 16u + static_cast<std::size_t>(j);
            inv.injection_out[idx] =
                (inj_partials[rb + 0u] + inj_partials[rb + 4u]) +
                (inj_partials[rb + 8u] + inj_partials[rb + 12u]);
        }
    }

    /** @brief Promote a wave-uniform 64-bit device pointer into SGPRs via split 32-bit readfirstlane. */
    template <typename T>
    __device__ __forceinline__ const T *readfirstlanePtr(const T *p) noexcept
    {
        const std::uint64_t raw = reinterpret_cast<std::uintptr_t>(p);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw >> 32)));
        return reinterpret_cast<const T *>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
    }

    /** @brief Explicit addrspace(1) + 32-bit byte-offset loads enabling GFX9/GFX11 saddr addressing. */
    __device__ __forceinline__ uint4 loadSAddrU4(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4 v = *reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *reinterpret_cast<const uint4 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint32_t loadSAddrU32(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint32_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint16_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    // =========================================================================
    // Reusable Fast Double-Buffered 64x64 Q8_0 GEMM (optional Wq Q/gate split!)
    // =========================================================================
    template <bool SplitQGate, bool DirectFP16V = false, bool NtOut = false>
    __device__ __forceinline__ void phaseQ8Gemm64x64(
        PrefillQSAShared &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int row_cap,
        const PrefillQSAPreInvocation *kv_inv = nullptr,
        int kv_old_head = 0,
        int a_bpr_stride = 0,
        void *dyn_scr = nullptr,
        unsigned dyn_slot = 0u,
        int *carry_tile = nullptr)
    {
        constexpr int Rows = 64, Cols = 64, Words = 8, BPT = 2;
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned aBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((a_bpr_stride > 0) ? a_bpr_stride : (K >> 5)));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uM + Rows - 1u) >> 6);
        const unsigned colTiles = __builtin_amdgcn_readfirstlane((nCols + Cols - 1u) >> 6);
        const unsigned mnTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTiles);
        const unsigned sk = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_k));
        const unsigned qCols = SplitQGate ? __builtin_amdgcn_readfirstlane(nCols >> 1) : nCols;

        #pragma unroll 1
        for (int gtile = (dyn_scr && carry_tile) ? *carry_tile : static_cast<int>(blockIdx.x);
             gtile < tile_end;
             (([&]() __attribute__((always_inline)) { gtile = dyn_scr ? fetchNextDynTile(dyn_scr, dyn_slot, &smem.q8_gemm.sA[0].b0[0][0]) : (gtile + static_cast<int>(gridDim.x)); if (dyn_scr && carry_tile) *carry_tile = gtile; })()))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned sk_id = __builtin_amdgcn_readfirstlane((sk > 1u && mnTiles > 0u) ? (tile / mnTiles) : 0u);
            const unsigned mn = __builtin_amdgcn_readfirstlane((sk > 1u && mnTiles > 0u) ? (tile - sk_id * mnTiles) : tile);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((mn % rowTiles) * Rows);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((mn / rowTiles) * Cols);
            const unsigned kBegin = __builtin_amdgcn_readfirstlane((kBlocks * sk_id) / sk);
            const unsigned kEnd   = __builtin_amdgcn_readfirstlane((kBlocks * (sk_id + 1u)) / sk);
            if (kBegin >= kEnd) continue;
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
                const bool kFull = (blkBase + 1u < kEnd);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    if (kFull && mFull)
                    {
                        const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(aBpr) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = ab * 32u;
                        d0 = loadSAddrU4(ap_s, aoff);
                        d1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc_raw = loadSAddrU32(as_s, ab * 4u);
                    }
                    else if (gb < kEnd && gm < uM)
                    {
                        const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(aBpr) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = ab * 32u;
                        d0 = loadSAddrU4(ap_s, aoff);
                        d1 = loadSAddrU4(ap_s, aoff + 16u);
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
                    if (kFull && nFull)
                    {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(nCols) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t woff = wb * 32u;
                        d0 = loadSAddrU4(wp_s, woff);
                        d1 = loadSAddrU4(wp_s, woff + 16u);
                        sc_raw = loadSAddrU16(ws_s, wb * 2u);
                    }
                    else if (gb < kEnd && gn < nCols)
                    {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(nCols) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t woff = wb * 32u;
                        d0 = loadSAddrU4(wp_s, woff);
                        d1 = loadSAddrU4(wp_s, woff + 16u);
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

            float sum[4][4]{};
            issue(kBegin);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (unsigned gb = kBegin; gb < kEnd; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kEnd);
                if (hasNext) issue(gb + 2u);
                const int ctid = freshTid();
                const int lr4 = ctid & 15;
                const int lc4 = ctid >> 4;
                auto doSlot = [&](int slot) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(slot) >= kEnd) return;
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
                            // Overlap scale LDS fetch with the final 16 v_dot4 instructions.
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
                            sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(dot[r][c]), sum[r][c]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            {
                const int etid = freshTid();
                const int lr = (etid & 15) * 4;
                const int lc = (etid >> 4) * 4;
                if constexpr (SplitQGate)
                {
                    // colBase is a multiple of 64 and head_dim == 256 -> entire 64-col tile belongs to Q or fa_gate!
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    using f32x4 = float __attribute__((ext_vector_type(4)));
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            float *dst_ptr = base_dst + static_cast<std::size_t>(gr) * qCols + dst_col;
                            // fa_gate is only consumed later in QSAPost -> NT store preserves 4 MB L2 for q_out + Wq!
                            if (NtOut && is_gate)
                                __builtin_nontemporal_store(f32x4{sum[r][0], sum[r][1], sum[r][2], sum[r][3]},
                                                            reinterpret_cast<f32x4 *>(dst_ptr));
                            else
                                *reinterpret_cast<float4 *>(dst_ptr) = make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
                        }
                    }
                }
                else if constexpr (DirectFP16V)
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    const unsigned kv_h = gc >> 8u;
                    const unsigned col4 = (gc & 255u) >> 2u;
                    const int cap = __builtin_amdgcn_readfirstlane(kv_inv->kv_token_capacity);
                    const std::size_t tok_stride = kv_inv->kv_token_stride_bytes;
                    auto *v_base = static_cast<unsigned char *>(kv_inv->kv_values_data) +
                                   static_cast<std::size_t>(kv_h) * kv_inv->kv_head_stride_bytes;
                    using f16x4 = _Float16 __attribute__((ext_vector_type(4)));
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            const int slot = (kv_old_head + static_cast<int>(gr)) % cap;
                            const f16x4 vh{
                                static_cast<_Float16>(sum[r][0]), static_cast<_Float16>(sum[r][1]),
                                static_cast<_Float16>(sum[r][2]), static_cast<_Float16>(sum[r][3])};
                            __builtin_nontemporal_store(
                                vh, reinterpret_cast<f16x4 *>(v_base + static_cast<std::size_t>(slot) * tok_stride) + col4);
                        }
                    }
                }
                else
                {
                    using f32x4 = float __attribute__((ext_vector_type(4)));
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(row_cap) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                            {
                                if constexpr (NtOut)
                                    __builtin_nontemporal_store(f32x4{sum[r][0], sum[r][1], sum[r][2], sum[r][3]},
                                                                reinterpret_cast<f32x4 *>(row_dst + gc));
                                else
                                    *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
                            }
                            else
                            {
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = sum[r][c];
                            }
                        }
                    }
                }
            }
            if (!dyn_scr) __syncthreads();
        }
    }


    /**
     * @brief Persistent 32x64 K-parallel (BPT=2) Q8_0 GEMM for short chunks (M <= 128).
     *
     * Supports fused Q/fa_gate output splitting when SplitQGate == true.
     */
    template <bool SplitQGate, bool DirectFP16V = false, typename SmemT = PrefillQSAShared>
    __device__ __forceinline__ void phaseQ8Gemm32x64K2(
        SmemT &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int row_cap,
        const PrefillQSAPreInvocation *kv_inv = nullptr,
        int kv_old_head = 0)
    {
        constexpr int BM = 32, BN = 64, BPT = 2;
        const unsigned uM = static_cast<unsigned>(M);
        const unsigned nCols = static_cast<unsigned>(N);
        const unsigned bpr = static_cast<unsigned>(K >> 5);
        const unsigned qCols = nCols >> 1;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % split_k);
            const int mn = __builtin_amdgcn_readfirstlane(local / split_k);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const unsigned rowBase = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(mt * BM));
            const unsigned colBase = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(nt * BN));
            const int b0 = __builtin_amdgcn_readfirstlane((static_cast<int>(bpr) * sk_id) / split_k);
            const int b1 = __builtin_amdgcn_readfirstlane((static_cast<int>(bpr) * (sk_id + 1)) / split_k);
            if (b0 >= b1) continue;
            const bool mFull = (rowBase + static_cast<unsigned>(BM) <= uM);
            const bool nFull = (colBase + static_cast<unsigned>(BN) <= nCols);

            uint4 v0{}, v1{};
            uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < b1);
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const unsigned gm = rowBase + static_cast<unsigned>(idx32);
                    if ((kFull || gb < b1) && (mFull || gm < uM))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = lin * 32u;
                        const auto *ap = readfirstlanePtr(a_q8);
                        v0 = loadSAddrU4(ap, aoff);
                        v1 = loadSAddrU4(ap, aoff + 16u);
                        sc = loadSAddrU32(readfirstlanePtr(a_scales), lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if ((kFull || gb < b1) && (nFull || gn < nCols))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(nCols) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t woff = lin * 32u;
                        const auto *wp = readfirstlanePtr(W.payload);
                        v0 = loadSAddrU4(wp, woff);
                        v1 = loadSAddrU4(wp, woff + 16u);
                        sc = loadSAddrU16(readfirstlanePtr(W.scales), lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sA[buf][bp_st]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sAs[buf][bp_st][idx32] = __uint_as_float(sc);
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    auto *sB32 = reinterpret_cast<int32_t (*)[68]>(smem.q8_32.sB[buf][bp_st]);
                    sB32[0][idx64] = static_cast<int32_t>(v0.x);
                    sB32[1][idx64] = static_cast<int32_t>(v0.y);
                    sB32[2][idx64] = static_cast<int32_t>(v0.z);
                    sB32[3][idx64] = static_cast<int32_t>(v0.w);
                    sB32[4][idx64] = static_cast<int32_t>(v1.x);
                    sB32[5][idx64] = static_cast<int32_t>(v1.y);
                    sB32[6][idx64] = static_cast<int32_t>(v1.z);
                    sB32[7][idx64] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sBs[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float sum[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int ks = tc >> 7;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 15;
                if (blk + ks < b1)
                {
                    int32_t dot[4][4];
                    int4 av_cur = smem.q8_32.sA[cur][ks][0][mr4];
                    int4 bv_cur = smem.q8_32.sB[cur][ks][0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int kg = 0; kg < 8; ++kg)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (kg < 7)
                        {
                            av_nxt = smem.q8_32.sA[cur][ks][kg + 1][mr4];
                            bv_nxt = smem.q8_32.sB[cur][ks][kg + 1][nc4];
                        }
                        else
                        {
                            as4 = reinterpret_cast<const float4 *>(smem.q8_32.sAs[cur][ks])[mr4];
                            bs4 = reinterpret_cast<const float4 *>(smem.q8_32.sBs[cur][ks])[nc4];
                        }
                        const int32_t ax[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t bx[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dot[r][c] = (kg == 0)
                                    ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                    : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(dot[r][c]), sum[r][c]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[64]>(&smem.q8_32);
            const int etid = freshTid();
            const int ks_out = etid >> 7;
            const int lr = (etid & 7) * 4;
            const int lc = ((etid >> 3) & 15) * 4;
            if (ks_out == 1)
            {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<float4 *>(&sRed[lr + r][lc]) =
                        make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                if constexpr (SplitQGate)
                {
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                            *reinterpret_cast<float4 *>(base_dst + static_cast<std::size_t>(gr) * qCols + dst_col) =
                                make_float4(sum[r][0] + r1.x, sum[r][1] + r1.y, sum[r][2] + r1.z, sum[r][3] + r1.w);
                        }
                    }
                }
                else if constexpr (DirectFP16V)
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    const unsigned kv_h = gc >> 8u;
                    const unsigned col4 = (gc & 255u) >> 2u;
                    const int cap = __builtin_amdgcn_readfirstlane(kv_inv->kv_token_capacity);
                    const std::size_t tok_stride = kv_inv->kv_token_stride_bytes;
                    auto *v_base = static_cast<unsigned char *>(kv_inv->kv_values_data) +
                                   static_cast<std::size_t>(kv_h) * kv_inv->kv_head_stride_bytes;
                    using f16x4 = _Float16 __attribute__((ext_vector_type(4)));
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                            const int slot = (kv_old_head + static_cast<int>(gr)) % cap;
                            const f16x4 vh{
                                static_cast<_Float16>(sum[r][0] + r1.x), static_cast<_Float16>(sum[r][1] + r1.y),
                                static_cast<_Float16>(sum[r][2] + r1.z), static_cast<_Float16>(sum[r][3] + r1.w)};
                            __builtin_nontemporal_store(
                                vh, reinterpret_cast<f16x4 *>(v_base + static_cast<std::size_t>(slot) * tok_stride) + col4);
                        }
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(row_cap) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                            const float o0 = sum[r][0] + r1.x;
                            const float o1 = sum[r][1] + r1.y;
                            const float o2 = sum[r][2] + r1.z;
                            const float o3 = sum[r][3] + r1.w;
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                                *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(o0, o1, o2, o3);
                            else
                            {
                                const float ov[4] = {o0, o1, o2, o3};
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = ov[c];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    template <bool SplitQGate, bool ShortChunk, bool DirectFP16V = false, bool NtOut = false, typename SmemT = PrefillQSAShared>
    __device__ __forceinline__ void phaseQ8GemmDispatch(
        SmemT &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int row_cap,
        const PrefillQSAPreInvocation *kv_inv = nullptr,
        int kv_old_head = 0,
        int a_bpr_stride = 0,
        void *dyn_scr = nullptr,
        unsigned dyn_slot = 0u,
        int *carry_tile = nullptr)
    {
        if constexpr (ShortChunk)
            phaseQ8Gemm32x64K2<SplitQGate, DirectFP16V>(smem, a_q8, a_scales, W, dst_primary, dst_gate,
                M, N, K, split_k, tile_begin, tile_end, row_cap, kv_inv, kv_old_head);
        else
            phaseQ8Gemm64x64<SplitQGate, DirectFP16V, NtOut>(smem, a_q8, a_scales, W, dst_primary, dst_gate,
                M, N, K, split_k, tile_begin, tile_end, row_cap, kv_inv, kv_old_head, a_bpr_stride,
                dyn_scr, dyn_slot, carry_tile);
    }

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
    /** @brief Private 64x64 BPT=2 Q6_K GEMM with padded A row stride, integer dynamic tile queue, and optional NT store. */
    template <bool SplitQGate = false>
    __device__ __forceinline__ void phaseQSAQ6KGemm64x64Dyn(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int total_m_stride,
        int custom_bid = -1, int custom_gdim = -1,
        void *dyn_scr = nullptr, unsigned dyn_slot = 0u, int *carry_tile = nullptr,
        int a_bpr_stride = 0, bool nt_out = false)
    {
        using namespace prefill_fast_q6k;
        auto &q6 = *reinterpret_cast<Q6KGemm64x64Shared *>(raw_smem);
        constexpr int BM = 64, BN = 64, BPT = 2;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned aBpr = __builtin_amdgcn_readfirstlane(
            static_cast<unsigned>((a_bpr_stride > 0) ? a_bpr_stride : (K >> 5)));
        const bool use_nt = (__builtin_amdgcn_readfirstlane(nt_out ? 1 : 0) != 0);
        const unsigned mTiles = __builtin_amdgcn_readfirstlane((uM + BM - 1u) >> 6);
        const unsigned nTiles = __builtin_amdgcn_readfirstlane((nCols + BN - 1u) >> 6);
        const unsigned mnTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const unsigned sk = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_k));
        const unsigned qCols = (SplitQGate || dst_gate != nullptr) ? __builtin_amdgcn_readfirstlane(nCols >> 1) : nCols;

        const auto *ap_s = prefill_fast_q6k::readfirstlanePtr(a_q8);
        const auto *as_s = prefill_fast_q6k::readfirstlanePtr(a_scales);
        const auto *wp_s = prefill_fast_q6k::readfirstlanePtr(W.payload);
        const auto *ws_s = prefill_fast_q6k::readfirstlanePtr(W.scales);
        const auto *wm_s = prefill_fast_q6k::readfirstlanePtr(W.mins);
        const std::uint8_t layout = prefill_fast_q6k::loadUniformMetadataLayout(W);
        const bool q6_coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                               ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t q6_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);

#if defined(__GFX9__)
        // Populate 256-entry qh_byte -> 4x signed high-nibble {0xE0,0xF0,0x00,0x10} LUT once per phase (0 HBM reads).
        {
            const std::uint32_t lt = static_cast<std::uint32_t>(prefill_fast_q6k::freshTid());
            constexpr std::uint32_t kLut4 = 0x1000F0E0u;
            q6.sQhLut[lt] = ((kLut4 >> ((lt & 3u) * 8u)) & 0xFFu) |
                            (((kLut4 >> (((lt >> 2u) & 3u) * 8u)) & 0xFFu) << 8u) |
                            (((kLut4 >> (((lt >> 4u) & 3u) * 8u)) & 0xFFu) << 16u) |
                            (((kLut4 >> (((lt >> 6u) & 3u) * 8u)) & 0xFFu) << 24u);
            __syncthreads();
        }
#endif

        const int eff_bid = (custom_bid >= 0) ? custom_bid : static_cast<int>(blockIdx.x);
        const int eff_gdim = (custom_gdim > 0) ? custom_gdim : static_cast<int>(gridDim.x);
        #pragma unroll 1
        for (int gtile = (dyn_scr && carry_tile) ? *carry_tile : eff_bid;
             gtile < tile_end;
             (([&]() __attribute__((always_inline)) { gtile = dyn_scr ? fetchNextDynTile(dyn_scr, dyn_slot, &q6.sA[0][0]) : (gtile + eff_gdim); if (dyn_scr && carry_tile) *carry_tile = gtile; })()))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned sk_id = __builtin_amdgcn_readfirstlane((sk > 1u && mnTiles > 0u) ? (tile / mnTiles) : 0u);
            const unsigned mn = __builtin_amdgcn_readfirstlane((sk > 1u && mnTiles > 0u) ? (tile - sk_id * mnTiles) : tile);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
            const unsigned kBegin = __builtin_amdgcn_readfirstlane((kBlocks * sk_id) / sk);
            const unsigned kEnd   = __builtin_amdgcn_readfirstlane((kBlocks * (sk_id + 1u)) / sk);
            if (kBegin >= kEnd) continue;
            const bool mFull = (rowBase + BM <= uM);
            const bool nFull = (colBase + BN <= nCols);

            // In-flight prefetch regs (unconditionally written in both arms -> ZERO loop-carried PHIs, ZERO vmcnt(0) in issue()!):
            //   tf < 128 (A): v0, v1 = 32B Q8, sc_raw = FP32 scale bits.
            //   tf >= 128 (W): v0 = {ql0..3}, v1 = {qh_lo, qh_hi, ws_u16, wm_u16}.
            // XORing threadIdx.x with (blockIdx.x & 1) << 7 balances Q6_K stage(W) 50/50 across SIMDs 0..1 and 2..3!
            const int aw_flip = (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)) & 1) << 7;
            uint4 v0{}, v1{};
            std::uint32_t sc_or_base = 0u; // t < 128: FP32 A scale bits; t >= 128: cached FP32 Q6_K superblock d bits!

            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = prefill_fast_q6k::freshTid() ^ aw_flip;
                const bool kFull = __builtin_amdgcn_readfirstlane((blkBase + 1u < kEnd) ? 1 : 0) != 0;
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    // Separate wave-uniform interior arm prevents LLVM from emitting unconditional
                    // v_mov_b32 0 + s_waitcnt vmcnt(0) before prefetch loads on every K-iteration!
                    if (__builtin_expect(kFull && mFull, 1))
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = prefill_fast_q6k::loadSAddrU4(ap_s, aoff);
                        v1 = prefill_fast_q6k::loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_base = prefill_fast_q6k::loadSAddrU32(as_s, ab * 4u);
                    }
                    else if (gb < kEnd && gm < uM)
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = prefill_fast_q6k::loadSAddrU4(ap_s, aoff);
                        v1 = prefill_fast_q6k::loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_base = prefill_fast_q6k::loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc_or_base = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if (__builtin_expect(kFull && nFull, 1))
                    {
                        const std::uint32_t wb = gb * nCols + gn;
                        const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                        const std::uint32_t cur_sb = (gb + q6_phase) >> 3u;
                        const bool load_d = (!q6_coded) || (blkBase == kBegin) || (((gb + q6_phase) & 7u) < 2u);
                        v0 = loadSAddrU4Align4(wp_s, woff);
                        const uint2 qh01 = loadSAddrU2(wp_s, woff + 16u);
                        const std::uint32_t ws_val = prefill_fast_q6k::loadSAddrU16(ws_s, wb * 2u);
                        std::uint32_t wm_val = 0u;
                        if (load_d)
                        {
                            const std::uint32_t m_idx = q6_coded ? (cur_sb * nCols + gn) : wb;
                            wm_val = prefill_fast_q6k::loadSAddrU16(wm_s, m_idx * 2u);
                        }
                        v1 = make_uint4(qh01.x, qh01.y, ws_val, wm_val);
                    }
                    else if (gb < kEnd && gn < nCols)
                    {
                        const std::uint32_t wb = gb * nCols + gn;
                        const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                        const std::uint32_t cur_sb = (gb + q6_phase) >> 3u;
                        const bool load_d = (!q6_coded) || (blkBase == kBegin) || (((gb + q6_phase) & 7u) < 2u);
                        v0 = loadSAddrU4Align4(wp_s, woff);
                        const uint2 qh01 = loadSAddrU2(wp_s, woff + 16u);
                        const std::uint32_t ws_val = prefill_fast_q6k::loadSAddrU16(ws_s, wb * 2u);
                        std::uint32_t wm_val = 0u;
                        if (load_d)
                        {
                            const std::uint32_t m_idx = q6_coded ? (cur_sb * nCols + gn) : wb;
                            wm_val = prefill_fast_q6k::loadSAddrU16(wm_s, m_idx * 2u);
                        }
                        v1 = make_uint4(qh01.x, qh01.y, ws_val, wm_val);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            auto stage = [&](int buf, unsigned blkBase) __attribute__((always_inline)) {
                const int t = prefill_fast_q6k::freshTid() ^ aw_flip;
                auto *sB32 = reinterpret_cast<std::int32_t (*)[16][64]>(q6.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(q6.sAs);
                auto *sBsLoF = reinterpret_cast<float (*)[2][64]>(q6.sBsLo);
                auto *sBsHiF = reinterpret_cast<float (*)[2][64]>(q6.sBsHi);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[64]>(q6.sA[buf][bp].rows);
                    sA32[0][idx64] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<std::int32_t>(v1.w);
                    sAsF[buf][bp][idx64] = __uint_as_float(sc_or_base);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * 8;
                    const std::uint32_t qh_lo = v1.x;
                    const std::uint32_t qh_hi = v1.y;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const bool load_d = (!q6_coded) || (blkBase == kBegin) || (((gb + q6_phase) & 7u) < 2u);
                    const std::uint16_t c16 = static_cast<std::uint16_t>(q6_coded ? v1.z : v1.w);
                    if (load_d)
                    {
                        const std::uint16_t d16 = static_cast<std::uint16_t>(q6_coded ? v1.w : v1.z);
                        sc_or_base = __float_as_uint(__half2float(__ushort_as_half(d16)));
                    }
                    const float base_f = __uint_as_float(sc_or_base);
                    sBsLoF[buf][bp][idx64] = base_f * static_cast<float>(static_cast<std::int8_t>(c16 & 0xFFu));
                    sBsHiF[buf][bp][idx64] = base_f * static_cast<float>(static_cast<std::int8_t>(c16 >> 8u));
#if defined(__GFX9__)
                    // Batch all 8 1-cycle LDS qh LUT gathers up front -> saturates LDS pipes, 0B spills at 72 VGPRs!
                    const std::uint32_t h0 = q6.sQhLut[qh_lo & 0xFFu];
                    const std::uint32_t h1 = q6.sQhLut[(qh_lo >> 8u) & 0xFFu];
                    const std::uint32_t h2 = q6.sQhLut[(qh_lo >> 16u) & 0xFFu];
                    const std::uint32_t h3 = q6.sQhLut[qh_lo >> 24u];
                    const std::uint32_t h4 = q6.sQhLut[qh_hi & 0xFFu];
                    const std::uint32_t h5 = q6.sQhLut[(qh_hi >> 8u) & 0xFFu];
                    const std::uint32_t h6 = q6.sQhLut[(qh_hi >> 16u) & 0xFFu];
                    const std::uint32_t h7 = q6.sQhLut[qh_hi >> 24u];
                    sB32[buf][kg + 0][idx64] = static_cast<std::int32_t>((v0.x & 0x0F0F0F0Fu) | h0);
                    sB32[buf][kg + 1][idx64] = static_cast<std::int32_t>((v0.y & 0x0F0F0F0Fu) | h1);
                    sB32[buf][kg + 2][idx64] = static_cast<std::int32_t>((v0.z & 0x0F0F0F0Fu) | h2);
                    sB32[buf][kg + 3][idx64] = static_cast<std::int32_t>((v0.w & 0x0F0F0F0Fu) | h3);
                    sB32[buf][kg + 4][idx64] = static_cast<std::int32_t>(((v0.x >> 4u) & 0x0F0F0F0Fu) | h4);
                    sB32[buf][kg + 5][idx64] = static_cast<std::int32_t>(((v0.y >> 4u) & 0x0F0F0F0Fu) | h5);
                    sB32[buf][kg + 6][idx64] = static_cast<std::int32_t>(((v0.z >> 4u) & 0x0F0F0F0Fu) | h6);
                    sB32[buf][kg + 7][idx64] = static_cast<std::int32_t>(((v0.w >> 4u) & 0x0F0F0F0Fu) | h7);
#else
                    sB32[buf][kg + 0][idx64] = decodeQ6WordFromQh<0>(v0.x, qh_lo);
                    sB32[buf][kg + 4][idx64] = decodeQ6WordFromQh<0>(v0.x >> 4u, qh_hi);
                    sB32[buf][kg + 1][idx64] = decodeQ6WordFromQh<1>(v0.y, qh_lo);
                    sB32[buf][kg + 5][idx64] = decodeQ6WordFromQh<1>(v0.y >> 4u, qh_hi);
                    sB32[buf][kg + 2][idx64] = decodeQ6WordFromQh<2>(v0.z, qh_lo);
                    sB32[buf][kg + 6][idx64] = decodeQ6WordFromQh<2>(v0.z >> 4u, qh_hi);
                    sB32[buf][kg + 3][idx64] = decodeQ6WordFromQh<3>(v0.w, qh_lo);
                    sB32[buf][kg + 7][idx64] = decodeQ6WordFromQh<3>(v0.w >> 4u, qh_hi);
#endif
                }
            };

            float acc[4][4]{};
            issue(kBegin);
            stage(0, kBegin);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (unsigned gb = kBegin; gb < kEnd; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kEnd);
                if (hasNext) issue(gb + 2u);
                const int tc = prefill_fast_q6k::freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(s) >= kEnd) return;
#if defined(__GFX9__)
                    // Continuous g=0..7 SW-pipelined 4x4 direct epilogue: 72 VGPRs (0B spills!), ~22 TFLOP/s, 0-ULP exact!
                    int4 av = q6.sA[cur][s].rows[0][mr4];
                    int4 bv = q6.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs_lo4{}, bs_hi4{};
                    {
                        std::int32_t d[4][4];
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const int4 an = q6.sA[cur][s].rows[g + 1][mr4];
                            const int4 bn = q6.sB[cur][s * 8 + g + 1][nc4];
                            if (g == 3)
                            {
                                bs_lo4 = q6.sBsLo[cur][s][nc4];
                                as4 = q6.sAs[cur][s][mr4];
                            }
                            const std::int32_t a4[4] = {av.x, av.y, av.z, av.w};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 0)
                                        ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                            av = an;
                            bv = bn;
                        }
                        const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * b_lo[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
                    {
                        std::int32_t d[4][4];
                        #pragma unroll
                        for (int g = 4; g < 8; ++g)
                        {
                            int4 an{}, bn{};
                            if (g < 7)
                            {
                                an = q6.sA[cur][s].rows[g + 1][mr4];
                                bn = q6.sB[cur][s * 8 + g + 1][nc4];
                            }
                            else
                            {
                                bs_hi4 = q6.sBsHi[cur][s][nc4];
                            }
                            const std::int32_t a4[4] = {av.x, av.y, av.z, av.w};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 4)
                                        ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                            av = an;
                            bv = bn;
                        }
                        const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * b_hi[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
#else
                    const float4 bs_lo4 = q6.sBsLo[cur][s][nc4];
                    const float4 bs_hi4 = q6.sBsHi[cur][s][nc4];
                    const float4 as4 = q6.sAs[cur][s][mr4];
                    const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                    const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    #pragma unroll
                    for (int rp = 0; rp < 2; ++rp)
                    {
                        const int r0 = rp * 2;
                        std::int32_t d[2][4];
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&q6.sA[cur][s].rows[g][mr4])[rp];
                            const int4 bv = q6.sB[cur][s * 8 + g][nc4];
                            const std::int32_t a2[2] = {av2.x, av2.y};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 0)
                                        ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        }
                        float lo_f[2][4];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                lo_f[i][j] = device_fp32_contract::multiply(b_lo[j], static_cast<float>(d[i][j]));

                        #pragma unroll
                        for (int g = 4; g < 8; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&q6.sA[cur][s].rows[g][mr4])[rp];
                            const int4 bv = q6.sB[cur][s * 8 + g][nc4];
                            const std::int32_t a2[2] = {av2.x, av2.y};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 4)
                                        ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                const float paired = device_fp32_contract::add(
                                    lo_f[i][j],
                                    device_fp32_contract::multiply(b_hi[j], static_cast<float>(d[i][j])));
                                acc[r0 + i][j] = device_fp32_contract::add(
                                    acc[r0 + i][j], device_fp32_contract::multiply(af[r0 + i], paired));
                            }
                    }
#endif
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur, gb + 2u); __syncthreads(); }
            }

            {
                const int te = prefill_fast_q6k::freshTid();
                const int lr = (te & 15) * 4;
                const int lc = (te >> 4) * 4;
                if (SplitQGate || dst_gate != nullptr)
                {
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                float *p_out = base_dst + static_cast<std::size_t>(gr) * qCols + dst_col;
                                if (use_nt)
                                    __builtin_nontemporal_store(f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]}, reinterpret_cast<f32x4 *>(p_out));
                                else
                                    *reinterpret_cast<float4 *>(p_out) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                if (use_nt)
                                    __builtin_nontemporal_store(f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]}, reinterpret_cast<f32x4 *>(row_dst + gc));
                                else
                                    *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                            else
                            {
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = acc[r][c];
                            }
                        }
                    }
                }
            }
            if (!dyn_scr) __syncthreads();
        }
    }
#endif

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
    /** @brief Private 64x64 BPT=2 dense GEMM (Q5_K/Q4_K/IQ4_NL) with padded A stride, integer dynamic queue, and optional NT store. */
    template <int CB, bool SplitQGate = false>
    __device__ __forceinline__ void phaseQSAFastDenseGemm64x64Dyn(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int total_m_stride,
        void *dyn_scr = nullptr, unsigned dyn_slot = 0u, int *carry_tile = nullptr,
        int a_bpr_stride = 0, bool nt_out = false)
    {
        using namespace prefill_fast_dense;
        static_assert(CB == 4 || CB == 5 || CB == 7);
        constexpr bool kAsym = (CB == 5 || CB == 7);
        auto &sm = *reinterpret_cast<DenseGemm64x64Shared *>(raw_smem);
        constexpr int BM = 64, BN = 64;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned aBpr = __builtin_amdgcn_readfirstlane(
            static_cast<unsigned>((a_bpr_stride > 0) ? a_bpr_stride : (K >> 5)));
        const bool use_nt = (__builtin_amdgcn_readfirstlane(nt_out ? 1 : 0) != 0);
        const unsigned mTiles = __builtin_amdgcn_readfirstlane((uM + BM - 1u) >> 6);
        const unsigned sk = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_k));
        const unsigned qCols = (SplitQGate || dst_gate != nullptr) ? __builtin_amdgcn_readfirstlane(nCols >> 1) : nCols;

        const auto *ap_s = prefill_fast_dense::readfirstlanePtr(a_q8);
        const auto *as_s = prefill_fast_dense::readfirstlanePtr(a_scales);
        const auto *wp_s = prefill_fast_dense::readfirstlanePtr(W.payload);
        const auto *ws_s = prefill_fast_dense::readfirstlanePtr(W.scales);
        const auto *wm_s = prefill_fast_dense::readfirstlanePtr(W.mins);
        const std::uint8_t layout = prefill_fast_dense::loadUniformMetadataLayout(W);
        const bool coded = kAsym && (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                                     ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
        const std::uint32_t code_bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);

        #pragma unroll 1
        for (int gtile = (dyn_scr && carry_tile) ? *carry_tile : static_cast<int>(blockIdx.x);
             gtile < tile_end;
             (([&]() __attribute__((always_inline)) { gtile = dyn_scr ? fetchNextDynTile(dyn_scr, dyn_slot, &sm.sA[0][0]) : (gtile + static_cast<int>(gridDim.x)); if (dyn_scr && carry_tile) *carry_tile = gtile; })()))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned sk_id = __builtin_amdgcn_readfirstlane(sk > 1u ? (tile % sk) : 0u);
            const unsigned mn = __builtin_amdgcn_readfirstlane(sk > 1u ? (tile / sk) : tile);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
            const unsigned kBegin = __builtin_amdgcn_readfirstlane((kBlocks * sk_id) / sk);
            const unsigned kEnd   = __builtin_amdgcn_readfirstlane((kBlocks * (sk_id + 1u)) / sk);
            if (kBegin >= kEnd) continue;
            const bool mFull = (rowBase + BM <= uM);
            const bool nFull = (colBase + BN <= nCols);

            const int aw_flip = (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)) & 1) << 7;
            uint4 v0{}, v1{};
            std::uint32_t sc_or_sb = 0u; // t < 128: FP32 A scale; t >= 128: cached SB word (d16 | dmin16<<16)

            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = prefill_fast_dense::freshTid() ^ aw_flip;
                const bool kFull = __builtin_amdgcn_readfirstlane((blkBase + 1u < kEnd) ? 1 : 0) != 0;
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    if (__builtin_expect(kFull && mFull, 1))
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = prefill_fast_dense::loadSAddrU4(ap_s, aoff);
                        v1 = prefill_fast_dense::loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_sb = prefill_fast_dense::loadSAddrU32(as_s, ab * 4u);
                    }
                    else if (gb < kEnd && gm < uM)
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = prefill_fast_dense::loadSAddrU4(ap_s, aoff);
                        v1 = prefill_fast_dense::loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_sb = prefill_fast_dense::loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc_or_sb = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    auto loadW = [&]() __attribute__((always_inline)) {
                        const std::uint32_t wb = gb * nCols + gn;
                        std::uint32_t qh_w = 0u, ws_w = 0u, wm_w = 0u;
                        if constexpr (CB == 7)
                        {
                            const std::uint32_t woff = (wb << 4u) + (wb << 2u);
                            v0 = prefill_fast_dense::loadSAddrU4Align4(wp_s, woff);
                            qh_w = prefill_fast_dense::loadSAddrU32(wp_s, woff + 16u);
                        }
                        else
                        {
                            v0 = prefill_fast_dense::loadSAddrU4(wp_s, wb * 16u);
                        }
                        if constexpr (kAsym)
                        {
                            if (coded)
                            {
                                const std::uint32_t bit_off = code_bshift + wb * 12u;
                                ws_w = prefill_fast_dense::loadSAddrU32Unaligned(ws_s, bit_off >> 3u);
                                const bool load_sb = (blkBase == kBegin) || (((gb + sb_phase) & 7u) < 2u);
                                if (load_sb)
                                {
                                    const std::uint32_t cur_sb = (gb + sb_phase) >> 3u;
                                    wm_w = prefill_fast_dense::loadSAddrU32(wm_s, (cur_sb * nCols + gn) * 4u);
                                }
                            }
                            else
                            {
                                ws_w = prefill_fast_dense::loadSAddrU16(ws_s, wb * 2u);
                                wm_w = prefill_fast_dense::loadSAddrU16(wm_s, wb * 2u);
                            }
                        }
                        else
                        {
                            ws_w = prefill_fast_dense::loadSAddrU16(ws_s, wb * 2u);
                        }
                        v1 = make_uint4(qh_w, ws_w, wm_w, 1u);
                    };
                    if (__builtin_expect(kFull && nFull, 1))
                        loadW();
                    else if (gb < kEnd && gn < nCols)
                        loadW();
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            auto stage = [&](int buf, unsigned blkBase) __attribute__((always_inline)) {
                const int t = prefill_fast_dense::freshTid() ^ aw_flip;
                auto *sB32 = reinterpret_cast<std::int32_t (*)[16][64]>(sm.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(sm.sAs);
                auto *sAsumF = reinterpret_cast<float (*)[2][64]>(sm.sAsum);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(sm.sBs);
                auto *sBmF = reinterpret_cast<float (*)[2][64]>(sm.sBm);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[64]>(sm.sA[buf][bp].rows);
                    sA32[0][idx64] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<std::int32_t>(v1.w);
                    sAsF[buf][bp][idx64] = __uint_as_float(sc_or_sb);
                    if constexpr (kAsym)
                    {
                        constexpr std::int32_t ones = 0x01010101;
                        std::int32_t asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.x), ones, 0);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.w), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.x), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.w), ones, asum);
                        sAsumF[buf][bp][idx64] = static_cast<float>(asum);
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * 8;
                    const bool valid_w = (v1.w != 0u);
                    if constexpr (kAsym)
                    {
                        if (valid_w)
                        {
                            if (coded)
                            {
                                const unsigned gb = blkBase + static_cast<unsigned>(bp);
                                const unsigned gn = colBase + static_cast<unsigned>(idx64);
                                const std::uint32_t wb = gb * nCols + gn;
                                const bool load_sb = (blkBase == kBegin) || (((gb + sb_phase) & 7u) < 2u);
                                if (load_sb) sc_or_sb = v1.z;
                                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_or_sb & 0xFFFFu)));
                                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_or_sb >> 16u)));
                                const std::uint32_t shift = (code_bshift + wb * 12u) & 7u;
                                const std::uint32_t code = (v1.y >> shift) & 0xFFFu;
                                sBsF[buf][bp][idx64] = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                                sBmF[buf][bp][idx64] = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                            }
                            else
                            {
                                sBsF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.y & 0xFFFFu)));
                                sBmF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.z & 0xFFFFu)));
                            }
                        }
                        else
                        {
                            sBsF[buf][bp][idx64] = 0.0f;
                            sBmF[buf][bp][idx64] = 0.0f;
                        }
                    }
                    else
                    {
                        sBsF[buf][bp][idx64] = valid_w
                            ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.y & 0xFFFFu)))
                            : 0.0f;
                    }
                    std::int32_t w[8];
                    prefill_fast_dense::unpackDenseBlock<CB>(v0, v1.x, w);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                        sB32[buf][kg + g][idx64] = w[g];
                }
            };

            float acc[4][4]{};
            issue(kBegin);
            stage(0, kBegin);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (unsigned gb = kBegin; gb < kEnd; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kEnd);
                if (hasNext) issue(gb + 2u);
                const int tc = prefill_fast_dense::freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(s) >= kEnd) return;
#if defined(__GFX9__)
                    int4 av = sm.sA[cur][s].rows[0][mr4];
                    int4 bv = sm.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{}, bm4{}, asum4{};
                    std::int32_t d[4][4];
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 an{}, bn{};
                        if (g < 7)
                        {
                            an = sm.sA[cur][s].rows[g + 1][mr4];
                            bn = sm.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            bs4 = sm.sBs[cur][s][nc4];
                            as4 = sm.sAs[cur][s][mr4];
                            if constexpr (kAsym)
                            {
                                bm4 = sm.sBm[cur][s][nc4];
                                asum4 = sm.sAsum[cur][s][mr4];
                            }
                        }
                        const std::int32_t a4[4] = {av.x, av.y, av.z, av.w};
                        const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av = an;
                        bv = bn;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    if constexpr (kAsym)
                    {
                        const float mf[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                        const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i], fmaf(bf[j], static_cast<float>(d[i][j]), mf[j] * sf[i]), acc[i][j]);
                    }
                    else
                    {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
#else
                    const float4 as4 = sm.sAs[cur][s][mr4];
                    const float4 bs4 = sm.sBs[cur][s][nc4];
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    float4 bm4{}, asum4{};
                    if constexpr (kAsym)
                    {
                        bm4 = sm.sBm[cur][s][nc4];
                        asum4 = sm.sAsum[cur][s][mr4];
                    }
                    const float mf[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                    const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                    #pragma unroll
                    for (int rp = 0; rp < 2; ++rp)
                    {
                        const int r0 = rp * 2;
                        std::int32_t d[2][4];
                        #pragma unroll
                        for (int g = 0; g < 8; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&sm.sA[cur][s].rows[g][mr4])[rp];
                            const int4 bv = sm.sB[cur][s * 8 + g][nc4];
                            const std::int32_t a2[2] = {av2.x, av2.y};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 0)
                                        ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                if constexpr (kAsym)
                                    acc[r0 + i][j] = fmaf(af[r0 + i], fmaf(bf[j], static_cast<float>(d[i][j]), mf[j] * sf[r0 + i]), acc[r0 + i][j]);
                                else
                                    acc[r0 + i][j] = fmaf(af[r0 + i] * bf[j], static_cast<float>(d[i][j]), acc[r0 + i][j]);
                            }
                    }
#endif
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur, gb + 2u); __syncthreads(); }
            }

            {
                const int te = prefill_fast_dense::freshTid();
                const int lr = (te & 15) * 4;
                const int lc = (te >> 4) * 4;
                if (SplitQGate || dst_gate != nullptr)
                {
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                float *p_out = base_dst + static_cast<std::size_t>(gr) * qCols + dst_col;
                                if (use_nt)
                                    __builtin_nontemporal_store(f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]}, reinterpret_cast<f32x4 *>(p_out));
                                else
                                    *reinterpret_cast<float4 *>(p_out) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                if (use_nt)
                                    __builtin_nontemporal_store(f32x4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]}, reinterpret_cast<f32x4 *>(row_dst + gc));
                                else
                                    *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            }
                            else
                            {
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = acc[r][c];
                            }
                        }
                    }
                }
            }
            if (!dyn_scr) __syncthreads();
        }
    }
#endif

    template <bool SplitQGate, detail::QSAKernelMode Mode, bool ShortChunk, typename SmemT>
    __device__ __forceinline__ void phaseFastDenseGemmDispatch(
        SmemT &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int row_cap,
        int a_bpr_stride = 0)
    {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
        if constexpr (Mode != detail::QSAKernelMode::Q8Only)
        {
            if (__builtin_amdgcn_readfirstlane(static_cast<int>(W.codebook_id)) == 8)
            {
                if constexpr (ShortChunk)
                    prefill_fast_q6k::phaseQ6KGemm32x64K2<SplitQGate>(
                        &smem, a_q8, a_scales, W, dst_primary, dst_gate,
                        M, N, K, split_k, tile_begin, tile_end, row_cap);
                else
                    prefill_fast_q6k::phaseQ6KGemm64x64<SplitQGate>(
                        &smem, a_q8, a_scales, W, dst_primary, dst_gate,
                        M, N, K, split_k, tile_begin, tile_end, row_cap);
                return;
            }
        }
#endif
        phaseQ8GemmDispatch<SplitQGate, ShortChunk>(
            smem, a_q8, a_scales, W, dst_primary, dst_gate,
            M, N, K, split_k, tile_begin, tile_end, row_cap, nullptr, 0, a_bpr_stride);
    }

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
    // Universal all-19-codebook 64x64 LDS-tiled GEMM (only instantiated in GeneralCodebooks == true kernel)
    template <bool SplitQGate, typename SmemT>
    __device__ __forceinline__ void phaseGeneralQuantisedGemm(
        SmemT &smem,
        QSADecoder &decoder,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int row_cap,
        int tile_begin = 0)
    {
        static_assert(sizeof(SmemT) >= sizeof(prefill_universal::UniversalGemmShared),
                      "Universal GEMM requires >= 13,312 B shared memory");
        prefill_universal::phaseUniversalDenseGemm64x64<SplitQGate>(
            &smem, decoder, a_q8, a_scales, W, dst_primary, dst_gate,
            M, N, K, split_k, row_cap, tile_begin);
    }
#endif

    // =========================================================================
    // Phase 2b: HC Down Split-K Reduce + /4-SiLU + Two-Term Q8
    // =========================================================================
    __device__ __forceinline__ void phase2bDownReducePublish(
        const PrefillQSAPreInvocation &inv,
        const float *__restrict__ partials,
        int live_rows, int sk,
        int8_t *__restrict__ down_p, float *__restrict__ down_ps,
        int8_t *__restrict__ down_r, float *__restrict__ down_rs)
    {
        const int R = __builtin_amdgcn_readfirstlane(inv.low_rank);
        const int bpr = R >> 5;
        const int total_blocks = live_rows * bpr;
        const int tid = freshTid();
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;

        const std::size_t plane_stride = static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(R);
        #pragma unroll 1
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk = c * 8 + sg;
            if (blk >= total_blocks) continue;
            const int row = (__builtin_expect(bpr == 10, 1))
                ? static_cast<int>(static_cast<std::uint32_t>(blk) / 10u)
                : (blk / bpr);
            const int b = blk - row * bpr;
            const int col = b * 32 + lane;
            const std::size_t eoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(R) + static_cast<std::size_t>(col);
            float acc = 0.0f;
            if (__builtin_expect(sk == 6, 1))
            {
                const float p0 = partials[eoff + 0u * plane_stride];
                const float p1 = partials[eoff + 1u * plane_stride];
                const float p2 = partials[eoff + 2u * plane_stride];
                const float p3 = partials[eoff + 3u * plane_stride];
                const float p4 = partials[eoff + 4u * plane_stride];
                const float p5 = partials[eoff + 5u * plane_stride];
                acc = device_fp32_contract::add(
                    device_fp32_contract::add(
                        device_fp32_contract::add(
                            device_fp32_contract::add(
                                device_fp32_contract::add(p0, p1), p2), p3), p4), p5);
            }
            else
            {
                for (int s = 0; s < sk; ++s)
                    acc = device_fp32_contract::add(
                        acc, partials[eoff + static_cast<std::size_t>(s) * plane_stride]);
            }
            if (inv.raw_down_out && inv.raw_down_out != inv.activated_down_out)
                inv.raw_down_out[eoff] = acc;
            const float x = acc * 0.25f;
            const float act = x / (1.0f + __expf(-x));
            if (inv.activated_down_out)
                inv.activated_down_out[eoff] = act;
            quantizeTwoTermSubgroup32(act, down_p, down_ps, down_r, down_rs, eoff, static_cast<std::size_t>(row) * bpr + b);
        }
    }

    // =========================================================================
    // Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8(mixed)
    // Eliminates 20.97MB normalized_out write + 41.94MB read_logits_out R+W + P3b barrier!
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk, bool AllowHcUp4 = ShortChunk>
    __device__ __forceinline__ bool phase3FusedHCUpReadQ8(
        const PrefillQSAPreInvocation &inv,
        PrefillQSAShared &smem,
        QSADecoder &decoder,
        int live_rows,
        const int8_t *__restrict__ pBase, const float *__restrict__ pScBase,
        const int8_t *__restrict__ rBase, const float *__restrict__ rScBase,
        const float *__restrict__ inv_rms_buf,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        unsigned mixed_pad_bytes = 0u)
    {
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const std::size_t q8_mixed_stride = ShortChunk
            ? static_cast<std::size_t>(H)
            : (static_cast<std::size_t>(H) + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(mixed_pad_bytes))));
        const int N4 = __builtin_amdgcn_readfirstlane(H * 4);
        const int R = __builtin_amdgcn_readfirstlane(inv.low_rank);
        const int bpr = R >> 5;

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
        if constexpr (GeneralCodebooks)
        {
            if (inv.hc_up.quantised.codebook_id != 19 || (H & 63) != 0)
            {
                prefill_universal::phaseUniversalHCUp32x64(
                    &smem, decoder, pBase, pScBase, rBase, rScBase,
                    inv.hc_up.quantised, inv.read_logits_out, live_rows, N4, bpr);
                return false;
            }
        }
#else
        (void)decoder;
#endif

        // ShortChunk fast path: Q8_0 32x32 4-branch (1 wave <= 160 tiles for live_rows <= 64,
        // 10 barriers vs 20, zero sMix LDS; for live_rows > 64 use 64x64 1-wave = 160 tiles!).
        if constexpr (AllowHcUp4)
        if (live_rows <= 64)
        {
            constexpr int Rows = 32, Cols = 32, Words = 8;
            const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
            const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
            const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
            const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
            const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
            const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 5);
            const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);

            #pragma unroll 1
            for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
            {
                const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
                const unsigned colBaseH = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
                const bool mFull = (rowBase + Rows <= uLive);

                uint4 d0{}, d1{};
                unsigned sc_raw = 0u;
                auto issue = [&](unsigned blk) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const bool isR = (t >= 32);
                        const unsigned gm = rowBase + static_cast<unsigned>(mi);
                        if (mFull || gm < uLive)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t aoff = ab * 32u;
                            const auto *ap = isR ? rBase : pBase;
                            d0 = loadSAddrU4(ap, aoff);
                            d1 = loadSAddrU4(ap, aoff + 16u);
                            sc_raw = loadSAddrU32(isR ? rScBase : pScBase, ab * 4u);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                        const std::uint32_t wb = static_cast<std::uint32_t>(blk) * static_cast<std::uint32_t>(nCols) +
                            (static_cast<std::uint32_t>(br) * static_cast<std::uint32_t>(uH) + static_cast<std::uint32_t>(colBaseH) + static_cast<std::uint32_t>(ni));
                        const std::uint32_t woff = wb * 32u;
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
                        sc_raw = loadSAddrU16(readfirstlanePtr(inv.hc_up.quantised.scales), wb * 2u);
                    }
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const int isR = (t >= 32) ? 2 : 0;
                        const int dw_idx = ((mi >> 1) << 2) + isR + (mi & 1);
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up4.sPR[buf]);
                        auto *dstS = reinterpret_cast<float *>(smem.hc_up4.sPRS[buf]);
                        dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                        dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                        dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                        dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                        dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                        dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                        dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                        dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                        dstS[dw_idx] = __uint_as_float(sc_raw);
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                        auto *dst = reinterpret_cast<int32_t (*)[32]>(smem.hc_up4.sW[buf][br]);
                        auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up4.sWS[buf][br]);
                        dst[0][ni] = static_cast<int32_t>(d0.x);
                        dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z);
                        dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x);
                        dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z);
                        dst[7][ni] = static_cast<int32_t>(d1.w);
                        dstS[ni] = static_cast<uint16_t>(sc_raw);
                    }
                };

                float sum[4][2][2]{};
                if (uBpr > 0u)
                {
                    issue(0u);
                    stage(0);
                    __syncthreads();
                }
                int cur = 0;

                #pragma unroll 1
                for (unsigned blk = 0u; blk < uBpr; ++blk)
                {
                    if (blk + 1u < uBpr) issue(blk + 1u);
                    {
                        const int ctid = freshTid();
                        const int localRow2 = ctid >> 4;
                        const int localCol2 = ctid & 15;
                        const float4 prs4 = smem.hc_up4.sPRS[cur][localRow2];
                        const float pf[2] = {prs4.x, prs4.y};
                        const float rf[2] = {prs4.z, prs4.w};
                        #pragma unroll
                        for (int bp = 0; bp < 4; ++bp)
                        {
                            int dp[2][2]{}, dr[2][2]{};
                            #pragma unroll 4
                            for (int word = 0; word < Words; ++word)
                            {
                                const int4 prv = smem.hc_up4.sPR[cur][word][localRow2];
                                const int2 w0 = smem.hc_up4.sW[cur][bp][word][localCol2];
                                const int pa[2] = {prv.x, prv.y};
                                const int ra[2] = {prv.z, prv.w};
                                const int w0a[2] = {w0.x, w0.y};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        dp[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], dp[r][c]);
                                        dr[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], dr[r][c]);
                                    }
                            }
                            const float2 wf0 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp][localCol2]));
                            const float w0f[2] = {wf0.x, wf0.y};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 2; ++c)
                                {
                                    sum[bp][r][c] = fmaf(w0f[c], fmaf(pf[r], static_cast<float>(dp[r][c]), rf[r] * static_cast<float>(dr[r][c])), sum[bp][r][c]);
                                }
                        }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline 4-branch ResidualRead + SingleQ8(mixed) in exact 0->1->2->3 order (zero sMix LDS!)
                {
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 2;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    const float2 gv0 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(0) * uH + gc_h);
                    const float2 gv1 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(1) * uH + gc_h);
                    const float2 gv2 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(2) * uH + gc_h);
                    const float2 gv3 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(3) * uH + gc_h);
                    const std::size_t q_i2 = static_cast<std::size_t>(gc_h >> 1);
                    const std::size_t q_blk = static_cast<std::size_t>(gc_h >> 5);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u;
                            float2 acc = make_float2(0.0f, 0.0f);
                            auto addBr = [&](unsigned br, const float2 &gv, float s0, float s1) __attribute__((always_inline)) {
                                const float2 tv = *reinterpret_cast<const float2 *>(inv.trunk_out + (bt0 + br) * uH + gc_h);
                                const float ir = inv_rms_buf[bt0 + br];
                                acc.x = appendReadBranch0ULP(acc.x, s0, qwen4exp::branch_norm_native::normalizedElement(tv.x, ir, gv.x));
                                acc.y = appendReadBranch0ULP(acc.y, s1, qwen4exp::branch_norm_native::normalizedElement(tv.y, ir, gv.y));
                            };
                            addBr(0u, gv0, sum[0][r][0], sum[0][r][1]);
                            addBr(1u, gv1, sum[1][r][0], sum[1][r][1]);
                            addBr(2u, gv2, sum[2][r][0], sum[2][r][1]);
                            addBr(3u, gv3, sum[3][r][0], sum[3][r][1]);
                            const float2 mv = make_float2(acc.x * 0.25f, acc.y * 0.25f);
                            const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                            const std::size_t q8_base = static_cast<std::size_t>(gr) * q8_mixed_stride;
                            *reinterpret_cast<float2 *>(inv.mixed_out + out_base + gc_h) = mv;
                            quantizeFloat2Group16(mv, reinterpret_cast<std::uint16_t *>(mixed_q8 + q8_base),
                                mixed_scales + (q8_base >> 5), q_i2, q_blk);
                        }
                    }
                }
                __syncthreads();
            }
            return true;
        }

        // Fast Q8_0 32x64 2-branch fused HC_Up + ResidualRead + Q8_0 (0B spills, 0-ULP exact!)
        constexpr int Rows = 32, Cols = 64, Words = 8;
        const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
        const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
        const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
        const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 6);
        const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
        {
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
            const unsigned colBaseH = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
            const bool mFull = (rowBase + Rows <= uLive);

            #pragma unroll 1
            for (unsigned bp_br = 0u; bp_br < 4u; bp_br += 2u)
            {
                const unsigned cb0 = __builtin_amdgcn_readfirstlane(bp_br * uH + colBaseH);
                const unsigned cb1 = __builtin_amdgcn_readfirstlane((bp_br + 1u) * uH + colBaseH);
                uint4 d0{}, d1{};
                unsigned sc_raw = 0u;
                auto issue = [&](unsigned blk) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const bool isR = (t >= 32);
                        const unsigned gm = rowBase + static_cast<unsigned>(mi);
                        if (mFull || gm < uLive)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t pr_delta = static_cast<std::uint32_t>(
                                __builtin_amdgcn_readfirstlane(static_cast<int>(inv.scratch_off[kPreOffDownR] - inv.scratch_off[kPreOffDownP])));
                            const std::uint32_t prs_delta = static_cast<std::uint32_t>(
                                __builtin_amdgcn_readfirstlane(static_cast<int>(inv.scratch_off[kPreOffDownRs] - inv.scratch_off[kPreOffDownPs])));
                            const std::uint32_t aoff = ab * 32u + (isR ? pr_delta : 0u);
                            const std::uint32_t soff = ab * 4u + (isR ? prs_delta : 0u);
                            const auto *pb = readfirstlanePtr(pBase);
                            const auto *psb = readfirstlanePtr(pScBase);
                            d0 = loadSAddrU4(pb, aoff);
                            d1 = loadSAddrU4(pb, aoff + 16u);
                            sc_raw = loadSAddrU32(psb, soff);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, bi = lw >> 6, ni = lw & 63;
                        const std::uint32_t w_blk = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(blk)) * static_cast<std::uint32_t>(nCols);
                        const std::uint32_t wb = w_blk + static_cast<std::uint32_t>((bi ? cb1 : cb0) + static_cast<unsigned>(ni));
                        const std::uint32_t woff = wb * 32u;
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
                        sc_raw = loadSAddrU16(readfirstlanePtr(inv.hc_up.quantised.scales), wb * 2u);
                    }
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const int isR = (t >= 32) ? 2 : 0;
                        const int dw_idx = ((mi >> 1) << 2) + isR + (mi & 1);
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sPR[buf]);
                        auto *dstS = reinterpret_cast<float *>(smem.hc_up.sPRS[buf]);
                        dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                        dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                        dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                        dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                        dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                        dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                        dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                        dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                        dstS[dw_idx] = __uint_as_float(sc_raw);
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, bi = lw >> 6, ni = lw & 63;
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sW[buf][bi]);
                        auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up.sWS[buf][bi]);
                        dst[0][ni] = static_cast<int32_t>(d0.x);
                        dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z);
                        dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x);
                        dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z);
                        dst[7][ni] = static_cast<int32_t>(d1.w);
                        dstS[ni] = static_cast<uint16_t>(sc_raw);
                    }
                };

                float sum0[2][4]{}, sum1[2][4]{};
                if (uBpr > 0u)
                {
                    issue(0u);
                    stage(0);
                    __syncthreads();
                }
                int cur = 0;

                #pragma unroll 1
                for (unsigned blk = 0u; blk < uBpr; ++blk)
                {
                    if (blk + 1u < uBpr) issue(blk + 1u);
                    {
                        const int ctid = freshTid();
                        const int localRow2 = ctid >> 4;
                        const int localCol4 = ctid & 15;
                        int d0p[2][4], d0r[2][4], d1p[2][4], d1r[2][4];
                        {
                            const int4 prv = smem.hc_up.sPR[cur][0][localRow2];
                            const int4 wv0 = smem.hc_up.sW[cur][0][0][localCol4];
                            const int4 wv1 = smem.hc_up.sW[cur][1][0][localCol4];
                            const int pa[2] = {prv.x, prv.y}, ra[2] = {prv.z, prv.w};
                            const int w0a[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, w1a[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], 0);
                                    d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], 0);
                                }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], 0);
                                    d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], 0);
                                }
                        }
                        #pragma unroll 1
                        for (int word = 1; word < Words; ++word)
                        {
                            const int4 prv = smem.hc_up.sPR[cur][word][localRow2];
                            const int4 wv0 = smem.hc_up.sW[cur][0][word][localCol4];
                            const int4 wv1 = smem.hc_up.sW[cur][1][word][localCol4];
                            const int pa[2] = {prv.x, prv.y}, ra[2] = {prv.z, prv.w};
                            const int w0a[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, w1a[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], d0p[r][c]);
                                    d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], d0r[r][c]);
                                }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], d1p[r][c]);
                                    d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], d1r[r][c]);
                                }
                        }
                        const float4 prs4 = smem.hc_up.sPRS[cur][localRow2];
                        const uint2 ws0u = smem.hc_up.sWS[cur][0][localCol4];
                        const uint2 ws1u = smem.hc_up.sWS[cur][1][localCol4];
                        const float2 ws0a = __half22float2(__builtin_bit_cast(half2, ws0u.x));
                        const float2 ws0b = __half22float2(__builtin_bit_cast(half2, ws0u.y));
                        const float2 ws1a = __half22float2(__builtin_bit_cast(half2, ws1u.x));
                        const float2 ws1b = __half22float2(__builtin_bit_cast(half2, ws1u.y));
                        const float pf[2] = {prs4.x, prs4.y};
                        const float rf[2] = {prs4.z, prs4.w};
                        const float wf0[4] = {ws0a.x, ws0a.y, ws0b.x, ws0b.y};
                        const float wf1[4] = {ws1a.x, ws1a.y, ws1b.x, ws1b.y};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                sum0[r][c] = fmaf(wf0[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum0[r][c]);
                                sum1[r][c] = fmaf(wf1[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum1[r][c]);
                            }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline ResidualRead accumulation for branches `bp_br` then `bp_br + 1` (0-ULP exact order!)
                {
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 4;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    const float4 gv0 = *reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(bp_br) * uH + gc_h);
                    const float4 gv1 = *reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(bp_br + 1u) * uH + gc_h);
                    const std::size_t q_i = static_cast<std::size_t>(gc_h >> 2);
                    const std::size_t q_blk = static_cast<std::size_t>(gc_h >> 5);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            using f32x4 = float __attribute__((ext_vector_type(4)));
                            float4 acc = (bp_br == 0u) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : smem.hc_up.sMix[r][etid];
                            const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u + bp_br;
                            float4 tv0, tv1;
                            if (uLive > 128u)
                            {
                                const f32x4 raw0 = __builtin_nontemporal_load(
                                    reinterpret_cast<const f32x4 *>(inv.trunk_out + bt0 * uH + gc_h));
                                const f32x4 raw1 = __builtin_nontemporal_load(
                                    reinterpret_cast<const f32x4 *>(inv.trunk_out + (bt0 + 1u) * uH + gc_h));
                                tv0 = make_float4(raw0[0], raw0[1], raw0[2], raw0[3]);
                                tv1 = make_float4(raw1[0], raw1[1], raw1[2], raw1[3]);
                            }
                            else
                            {
                                tv0 = *reinterpret_cast<const float4 *>(inv.trunk_out + bt0 * uH + gc_h);
                                tv1 = *reinterpret_cast<const float4 *>(inv.trunk_out + (bt0 + 1u) * uH + gc_h);
                            }
                            const float2 ir01 = *reinterpret_cast<const float2 *>(inv_rms_buf + bt0);
                            acc.x = appendReadBranch0ULP(acc.x, sum0[r][0], qwen4exp::branch_norm_native::normalizedElement(tv0.x, ir01.x, gv0.x));
                            acc.y = appendReadBranch0ULP(acc.y, sum0[r][1], qwen4exp::branch_norm_native::normalizedElement(tv0.y, ir01.x, gv0.y));
                            acc.z = appendReadBranch0ULP(acc.z, sum0[r][2], qwen4exp::branch_norm_native::normalizedElement(tv0.z, ir01.x, gv0.z));
                            acc.w = appendReadBranch0ULP(acc.w, sum0[r][3], qwen4exp::branch_norm_native::normalizedElement(tv0.w, ir01.x, gv0.w));
                            acc.x = appendReadBranch0ULP(acc.x, sum1[r][0], qwen4exp::branch_norm_native::normalizedElement(tv1.x, ir01.y, gv1.x));
                            acc.y = appendReadBranch0ULP(acc.y, sum1[r][1], qwen4exp::branch_norm_native::normalizedElement(tv1.y, ir01.y, gv1.y));
                            acc.z = appendReadBranch0ULP(acc.z, sum1[r][2], qwen4exp::branch_norm_native::normalizedElement(tv1.z, ir01.y, gv1.z));
                            acc.w = appendReadBranch0ULP(acc.w, sum1[r][3], qwen4exp::branch_norm_native::normalizedElement(tv1.w, ir01.y, gv1.w));

                            if (bp_br == 0u)
                            {
                                smem.hc_up.sMix[r][etid] = acc;
                            }
                            else
                            {
                                const float4 mv = make_float4(acc.x * 0.25f, acc.y * 0.25f, acc.z * 0.25f, acc.w * 0.25f);
                                const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                                if (uLive > 128u)
                                {
                                    __builtin_nontemporal_store(
                                        f32x4{mv.x, mv.y, mv.z, mv.w},
                                        reinterpret_cast<f32x4 *>(inv.mixed_out + out_base + gc_h));
                                }
                                else
                                {
                                    *reinterpret_cast<float4 *>(inv.mixed_out + out_base + gc_h) = mv;
                                }
                                const std::size_t q8_base = static_cast<std::size_t>(gr) * q8_mixed_stride;
                                auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + q8_base);
                                float *sc_out = mixed_scales + (q8_base >> 5);
                                quantizeFloat4Group8(mv, q8_u32, sc_out, q_i, q_blk);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        return true;
    }

    // =========================================================================
    // Phase 3b: Deterministic HC ResidualRead + SingleQ8(mixed)
    // =========================================================================
    __device__ __forceinline__ void phase3bResidualReadQ8(
        const PrefillQSAPreInvocation &inv,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        unsigned mixed_pad_bytes = 0u)
    {
        const int tid = freshTid();
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int vh = H >> 2;
        const std::size_t q8_mixed_stride = static_cast<std::size_t>(H) +
            static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(mixed_pad_bytes)));
        const int total_vec = live_rows * vh;
        const int total_ctas = (total_vec + kThreads - 1) / kThreads;

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int vi = c * kThreads + tid;
            if (vi >= total_vec) continue;
            const int row = vi / vh;
            const int col4 = vi - row * vh;
            const std::size_t rbase = static_cast<std::size_t>(row) * 4u * vh + col4;
            const float4 *n4 = reinterpret_cast<const float4 *>(inv.normalized_out) + rbase;
            const float4 *l4 = reinterpret_cast<const float4 *>(inv.read_logits_out) + rbase;

            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int b = 0; b < 4; ++b)
            {
                const float4 g = l4[static_cast<std::size_t>(b) * vh];
                const float4 n = n4[static_cast<std::size_t>(b) * vh];
                s.x = appendReadBranch0ULP(s.x, g.x, n.x);
                s.y = appendReadBranch0ULP(s.y, g.y, n.y);
                s.z = appendReadBranch0ULP(s.z, g.z, n.z);
                s.w = appendReadBranch0ULP(s.w, g.w, n.w);
            }
            const float4 mv = make_float4(s.x * 0.25f, s.y * 0.25f, s.z * 0.25f, s.w * 0.25f);
            reinterpret_cast<float4 *>(inv.mixed_out)[vi] = mv;
            const std::size_t q8_base = static_cast<std::size_t>(row) * q8_mixed_stride;
            quantizeFloat4Group8(mv, reinterpret_cast<std::uint32_t *>(mixed_q8 + q8_base),
                                 mixed_scales + (q8_base >> 5),
                                 static_cast<std::size_t>(col4), static_cast<std::size_t>(col4 >> 3));
        }
    }

    /** @brief Sequence-parallel HC entry: quantize already-allgathered FP32 `mixed_out` to SingleQ8 (0-ULP). */
    __device__ __forceinline__ void phaseSkipHCPrefixQuantizeMixed(
        const PrefillQSAPreInvocation &inv,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        unsigned mixed_pad_bytes = 0u)
    {
        const int tid = freshTid();
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int vh = H >> 2;
        const int n_iters = (vh + kThreads - 1) / kThreads;
        const std::size_t q8_mixed_stride = static_cast<std::size_t>(H) +
            static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(mixed_pad_bytes)));

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < live_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t out_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
            const std::size_t q8_base = static_cast<std::size_t>(row) * q8_mixed_stride;
            const auto *in4 = reinterpret_cast<const float4 *>(inv.mixed_out + out_base);
            auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + q8_base);
            float *sc_out = mixed_scales + (q8_base >> 5);

            #pragma unroll 1
            for (int it = 0; it < n_iters; ++it)
            {
                const int i = it * kThreads + tid;
                if (i < vh)
                {
                    const float4 val = in4[i];
                    quantizeFloat4Group8(val, q8_u32, sc_out, static_cast<std::size_t>(i), static_cast<std::size_t>(i >> 3));
                }
            }
        }
    }

    // =========================================================================
    // Phase 4b: Double-Buffered 64x64 BK=16 Floating GEMM (BF16/FP16/FP32)
    //           for qsa_key_proj [128, H] and optional qsa_query_proj [512, H]
    // =========================================================================
    __device__ __forceinline__ float4 loadWeightFloat4(const void *ptr, WeightEncoding enc, std::size_t elem_off)
    {
        if (enc == WeightEncoding::BF16)
        {
            const uint2 v = *reinterpret_cast<const uint2 *>(static_cast<const __hip_bfloat16 *>(ptr) + elem_off);
            const __hip_bfloat162 b0 = *reinterpret_cast<const __hip_bfloat162 *>(&v.x);
            const __hip_bfloat162 b1 = *reinterpret_cast<const __hip_bfloat162 *>(&v.y);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        if (enc == WeightEncoding::FP16)
        {
            const uint2 v = *reinterpret_cast<const uint2 *>(static_cast<const __half *>(ptr) + elem_off);
            const __half2 h0 = *reinterpret_cast<const __half2 *>(&v.x);
            const __half2 h1 = *reinterpret_cast<const __half2 *>(&v.y);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        return *reinterpret_cast<const float4 *>(static_cast<const float *>(ptr) + elem_off);
    }

    /** @brief Exact 4-token linear commutation row map for pre-pooled `qsa_key` projections. */
    struct PrepoolRowMap
    {
        int lead = 0;
        int full_blocks = 0;
        int tail = 0;
        int live_rows = 0;
        bool active = false;
    };

    __device__ __forceinline__ int prepoolDstRow(int compact_row, const PrepoolRowMap &pm) noexcept
    {
        if (pm.active && pm.full_blocks > 0 && compact_row >= pm.lead + pm.full_blocks)
            return pm.live_rows - pm.tail + (compact_row - pm.lead - pm.full_blocks);
        return compact_row;
    }

    __device__ __forceinline__ void loadFloatingRowPair(
        const float *__restrict__ A,
        int gm,
        int K,
        int k_elem,
        const PrepoolRowMap &pm,
        float4 &a0,
        float4 &a1)
    {
        if (!__builtin_amdgcn_readfirstlane(pm.active ? 1 : 0))
        {
            const float4 *ap = reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(gm) * K + k_elem);
            a0 = ap[0]; a1 = ap[1];
            return;
        }
        const int lead = __builtin_amdgcn_readfirstlane(pm.lead);
        const int full_blocks = __builtin_amdgcn_readfirstlane(pm.full_blocks);
        if (gm < lead)
        {
            const float4 *ap = reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(gm) * K + k_elem);
            a0 = ap[0]; a1 = ap[1];
        }
        else if (gm < lead + full_blocks)
        {
            const int r0 = lead + (gm - lead) * 4;
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll 1
            for (int m = 0; m < 4; ++m)
            {
                const float4 *ap = reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(r0 + m) * K + k_elem);
                const float4 t0 = ap[0];
                const float4 t1 = ap[1];
                s0.x += t0.x; s0.y += t0.y; s0.z += t0.z; s0.w += t0.w;
                s1.x += t1.x; s1.y += t1.y; s1.z += t1.z; s1.w += t1.w;
            }
            a0 = make_float4(s0.x * 0.25f, s0.y * 0.25f, s0.z * 0.25f, s0.w * 0.25f);
            a1 = make_float4(s1.x * 0.25f, s1.y * 0.25f, s1.z * 0.25f, s1.w * 0.25f);
        }
        else
        {
            const int src_r = lead + full_blocks * 4 + (gm - lead - full_blocks);
            const float4 *ap = reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(src_r) * K + k_elem);
            a0 = ap[0]; a1 = ap[1];
        }
    }

    __device__ __forceinline__ float4 loadFloatingRowSingle(
        const float *__restrict__ A,
        int gm,
        int K,
        int k_elem,
        const PrepoolRowMap &pm)
    {
        if (!__builtin_amdgcn_readfirstlane(pm.active ? 1 : 0))
            return *reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(gm) * K + k_elem);
        const int lead = __builtin_amdgcn_readfirstlane(pm.lead);
        const int full_blocks = __builtin_amdgcn_readfirstlane(pm.full_blocks);
        if (gm < lead)
            return *reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(gm) * K + k_elem);
        if (gm < lead + full_blocks)
        {
            const int r0 = lead + (gm - lead) * 4;
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll 1
            for (int m = 0; m < 4; ++m)
            {
                const float4 t0 = *reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(r0 + m) * K + k_elem);
                s0.x += t0.x; s0.y += t0.y; s0.z += t0.z; s0.w += t0.w;
            }
            return make_float4(s0.x * 0.25f, s0.y * 0.25f, s0.z * 0.25f, s0.w * 0.25f);
        }
        const int src_r = lead + full_blocks * 4 + (gm - lead - full_blocks);
        return *reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(src_r) * K + k_elem);
    }

    __device__ __forceinline__ void phaseFloatingGemm64x64(
        PrefillQSAShared &smem,
        const float *__restrict__ A,
        const MatrixOperand &W,
        float *__restrict__ dst,
        int M, int N, int K,
        int split_k, int row_cap,
        int tile_begin = 0,
        PrepoolRowMap prepool = {},
        void *dyn_scr = nullptr,
        unsigned dyn_slot = 0u,
        int *carry_tile = nullptr)
    {
        constexpr int BM = 64, BN = 64;
        const WeightEncoding enc = W.encoding;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int sk = __builtin_amdgcn_readfirstlane(split_k);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * sk);
        const int tile_end = __builtin_amdgcn_readfirstlane(tile_begin + totalTiles);
        const bool use_dyn = (dyn_scr != nullptr && carry_tile != nullptr);

        if ((enc == WeightEncoding::FP16 || enc == WeightEncoding::BF16) && (K & 31) == 0)
        {
            constexpr int BK_PAIRS = 16; // 32 FP16/BF16 elems/tile via v_dot2_f32_f16 (2x FLOP/cycle!)
            const int kTiles = __builtin_amdgcn_readfirstlane(K / (BK_PAIRS * 2));
            const uint16_t *w_f16 = static_cast<const uint16_t *>(W.floating_weights);
            auto *sh_x = reinterpret_cast<uint32_t (*)[BK_PAIRS][68]>(smem.f_gemm.sA);
            auto *sh_w = reinterpret_cast<uint32_t (*)[BK_PAIRS][68]>(smem.f_gemm.sB);

            #pragma unroll 1
            for (int gtile = use_dyn ? __builtin_amdgcn_readfirstlane(*carry_tile) : static_cast<int>(blockIdx.x);
                 gtile < tile_end;
                 (([&]() __attribute__((always_inline)) {
                     gtile = use_dyn ? fetchNextDynTile(dyn_scr, dyn_slot, &smem.f_gemm.sA[0][0][0])
                                     : (gtile + static_cast<int>(gridDim.x));
                     if (use_dyn) *carry_tile = gtile;
                 })()))
            {
                if (gtile < tile_begin) continue;
                const int tile = __builtin_amdgcn_readfirstlane(gtile - tile_begin);
                const int sk_id = __builtin_amdgcn_readfirstlane(sk > 1 ? (tile % sk) : 0);
                const int mn = __builtin_amdgcn_readfirstlane(sk > 1 ? (tile / sk) : tile);
                const int m0 = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
                const int n0 = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
                const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / sk);
                const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / sk);
                if (kt0 >= kt1) continue;
                const bool mFull = (m0 + BM <= M);
                const bool nFull = (n0 + BN <= N);

                float4 a0{}, a1{};
                uint4 w4{};
                auto issue = [&](int kt) __attribute__((always_inline)) {
                    const int t = freshTid();
                    const int row64 = t >> 2;
                    const int kp4 = (t & 3) * 4;
                    const int k_elem = kt * (BK_PAIRS * 2) + kp4 * 2;
                    const int gm = m0 + row64;
                    const int gn = n0 + row64;
                    if (mFull || gm < M)
                    {
                        loadFloatingRowPair(A, gm, K, k_elem, prepool, a0, a1);
                    }
                    else
                    {
                        a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    if (nFull || gn < N)
                        w4 = *reinterpret_cast<const uint4 *>(w_f16 + static_cast<std::size_t>(gn) * K + k_elem);
                    else
                        w4 = make_uint4(0u, 0u, 0u, 0u);
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    const int row64 = t >> 2;
                    const int kp4 = (t & 3) * 4;
                    sh_x[buf][kp4 + 0][row64] = packHalf2(a0.x, a0.y);
                    sh_x[buf][kp4 + 1][row64] = packHalf2(a0.z, a0.w);
                    sh_x[buf][kp4 + 2][row64] = packHalf2(a1.x, a1.y);
                    sh_x[buf][kp4 + 3][row64] = packHalf2(a1.z, a1.w);
                    if (enc == WeightEncoding::FP16)
                    {
                        sh_w[buf][kp4 + 0][row64] = w4.x;
                        sh_w[buf][kp4 + 1][row64] = w4.y;
                        sh_w[buf][kp4 + 2][row64] = w4.z;
                        sh_w[buf][kp4 + 3][row64] = w4.w;
                    }
                    else
                    {
                        auto bf2ToH2 = [](uint32_t pair) __attribute__((always_inline)) -> uint32_t {
                            const float lo = __uint_as_float((pair & 0xFFFFu) << 16);
                            const float hi = __uint_as_float(pair & 0xFFFF0000u);
                            return packHalf2(lo, hi);
                        };
                        sh_w[buf][kp4 + 0][row64] = bf2ToH2(w4.x);
                        sh_w[buf][kp4 + 1][row64] = bf2ToH2(w4.y);
                        sh_w[buf][kp4 + 2][row64] = bf2ToH2(w4.z);
                        sh_w[buf][kp4 + 3][row64] = bf2ToH2(w4.w);
                    }
                };

                float acc[4][4]{};
                issue(kt0); stage(0); __syncthreads();
                int cur = 0;

                #pragma unroll 1
                for (int kt = kt0; kt < kt1; ++kt)
                {
                    const bool hasNext = (kt + 1 < kt1);
                    if (hasNext) issue(kt + 1);
                    const int ctid = freshTid();
                    const int mr4 = ctid & 15;
                    const int nc4 = ctid >> 4;
                    float4 xv_cur = smem.f_gemm.sA[cur][0][mr4];
                    float4 wv_cur = smem.f_gemm.sB[cur][0][nc4];
                    #pragma unroll 2
                    for (int kk = 0; kk < BK_PAIRS; ++kk)
                    {
                        float4 xv_nxt{}, wv_nxt{};
                        if (kk < BK_PAIRS - 1)
                        {
                            xv_nxt = smem.f_gemm.sA[cur][kk + 1][mr4];
                            wv_nxt = smem.f_gemm.sB[cur][kk + 1][nc4];
                        }
                        const uint32_t xa[4] = {__float_as_uint(xv_cur.x), __float_as_uint(xv_cur.y), __float_as_uint(xv_cur.z), __float_as_uint(xv_cur.w)};
                        const uint32_t wb[4] = {__float_as_uint(wv_cur.x), __float_as_uint(wv_cur.y), __float_as_uint(wv_cur.z), __float_as_uint(wv_cur.w)};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fdot2Pair(xa[i], wb[j], acc[i][j]);
                        xv_cur = xv_nxt;
                        wv_cur = wv_nxt;
                    }
                    if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                {
                    const int etid = freshTid();
                    const int mr = (etid & 15) * 4;
                    const int nc = (etid >> 4) * 4;
                    float *plane = dst + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(row_cap) * N;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const int gm = m0 + mr + i;
                        if (mFull || gm < M)
                        {
                            const int gn = n0 + nc;
                            const int out_row = (sk == 1) ? prepoolDstRow(gm, prepool) : gm;
                            float *row_dst = plane + static_cast<std::size_t>(out_row) * N;
                            if (nFull || gn + 3 < N)
                                *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                            else
                            {
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    if (gn + j < N) row_dst[gn + j] = acc[i][j];
                            }
                        }
                    }
                }
                if (!use_dyn) __syncthreads();
            }
            return;
        }

        constexpr int BK = 16;
        const int kTiles = __builtin_amdgcn_readfirstlane(K / BK);

        #pragma unroll 1
        for (int gtile = use_dyn ? __builtin_amdgcn_readfirstlane(*carry_tile) : static_cast<int>(blockIdx.x);
             gtile < tile_end;
             (([&]() __attribute__((always_inline)) {
                 gtile = use_dyn ? fetchNextDynTile(dyn_scr, dyn_slot, &smem.f_gemm.sA[0][0][0])
                                 : (gtile + static_cast<int>(gridDim.x));
                 if (use_dyn) *carry_tile = gtile;
             })()))
        {
            if (gtile < tile_begin) continue;
            const int tile = __builtin_amdgcn_readfirstlane(gtile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(sk > 1 ? (tile % sk) : 0);
            const int mn = __builtin_amdgcn_readfirstlane(sk > 1 ? (tile / sk) : tile);
            const int m0 = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
            const int n0 = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
            const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / sk);
            const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / sk);
            if (kt0 >= kt1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            float4 ar{}, br{};
            auto issue = [&](int kt) __attribute__((always_inline)) {
                const int t = freshTid();
                const int row64 = t >> 2;
                const int k4 = (t & 3) * 4;
                const int k_elem = kt * BK + k4;
                const int gm = m0 + row64;
                const int gn = n0 + row64;
                ar = (mFull || gm < M)
                    ? loadFloatingRowSingle(A, gm, K, k_elem, prepool)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                br = (nFull || gn < N)
                    ? loadWeightFloat4(W.floating_weights, enc, static_cast<std::size_t>(gn) * K + k_elem)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                const int row64 = t >> 2;
                const int k4 = (t & 3) * 4;
                auto *sAf = reinterpret_cast<float (*)[16][68]>(smem.f_gemm.sA);
                auto *sBf = reinterpret_cast<float (*)[16][68]>(smem.f_gemm.sB);
                sAf[buf][k4 + 0][row64] = ar.x; sAf[buf][k4 + 1][row64] = ar.y;
                sAf[buf][k4 + 2][row64] = ar.z; sAf[buf][k4 + 3][row64] = ar.w;
                sBf[buf][k4 + 0][row64] = br.x; sBf[buf][k4 + 1][row64] = br.y;
                sBf[buf][k4 + 2][row64] = br.z; sBf[buf][k4 + 3][row64] = br.w;
            };

            float acc[4][4]{};
            issue(kt0); stage(0); __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int kt = kt0; kt < kt1; ++kt)
            {
                const bool hasNext = (kt + 1 < kt1);
                if (hasNext) issue(kt + 1);
                const int ctid = freshTid();
                const int mr4 = ctid & 15;
                const int nc4 = ctid >> 4;
                float4 av_cur = smem.f_gemm.sA[cur][0][mr4];
                float4 bv_cur = smem.f_gemm.sB[cur][0][nc4];
                #pragma unroll 2
                for (int kk = 0; kk < BK; ++kk)
                {
                    float4 av_nxt{}, bv_nxt{};
                    if (kk < BK - 1)
                    {
                        av_nxt = smem.f_gemm.sA[cur][kk + 1][mr4];
                        bv_nxt = smem.f_gemm.sB[cur][kk + 1][nc4];
                    }
                    const float af[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                    const float bf[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
                    av_cur = av_nxt;
                    bv_cur = bv_nxt;
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            {
                const int etid = freshTid();
                const int mr = (etid & 15) * 4;
                const int nc = (etid >> 4) * 4;
                float *plane = dst + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(row_cap) * N;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr + i;
                    if (mFull || gm < M)
                    {
                        const int gn = n0 + nc;
                        const int out_row = (sk == 1) ? prepoolDstRow(gm, prepool) : gm;
                        float *row_dst = plane + static_cast<std::size_t>(out_row) * N;
                        if (nFull || gn + 3 < N)
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                        else
                        {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N) row_dst[gn + j] = acc[i][j];
                        }
                    }
                }
            }
            if (!use_dyn) __syncthreads();
        }
    }

    __device__ __forceinline__ void phaseReduceSplitK(
        const float *__restrict__ partials,
        float *__restrict__ out,
        int M, int N, int sk, int row_cap,
        PrepoolRowMap prepool = {})
    {
        if (sk <= 1) return;
        const int tid = freshTid();
        const int vn = N >> 2;
        const int total_vec = M * vn;
        const int total_ctas = (total_vec + kThreads - 1) / kThreads;
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int vi = c * kThreads + tid;
            if (vi >= total_vec) continue;
            const int row = vi / vn;
            const int col4 = (vi - row * vn) * 4;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < sk; ++s)
            {
                const float4 p = *reinterpret_cast<const float4 *>(
                    partials + (static_cast<std::size_t>(s) * row_cap + row) * N + col4);
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            const int dst_row = prepoolDstRow(row, prepool);
            *reinterpret_cast<float4 *>(out + static_cast<std::size_t>(dst_row) * N + col4) = acc;
        }
    }

    // =========================================================================
    // Phase 5: Fused Q/K RMSNorm + 64-dim Split-Half RoPE + FP16 KV Ring Append
    //          + Canonical Device ring_head / cached_tokens Advance
    // =========================================================================
    __device__ __forceinline__ float4 wave64NormAndRoPE256(
        float4 v,
        const float *gamma,
        float eps,
        bool do_rope,
        int pos,
        unsigned rotary_dim,
        float4 inv_freq,
        unsigned lane)
    {
        if (gamma)
        {
            float sum_sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            sum_sq += __shfl_xor(sum_sq, 32);
            sum_sq += __shfl_xor(sum_sq, 16);
            sum_sq += __shfl_xor(sum_sq, 8);
            sum_sq += __shfl_xor(sum_sq, 4);
            sum_sq += __shfl_xor(sum_sq, 2);
            sum_sq += __shfl_xor(sum_sq, 1);
            const float inv_rms = rsqrtf(sum_sq * (1.0f / 256.0f) + eps);
            const float4 g = reinterpret_cast<const float4 *>(gamma)[lane];
            v.x = v.x * inv_rms * g.x; v.y = v.y * inv_rms * g.y;
            v.z = v.z * inv_rms * g.z; v.w = v.w * inv_rms * g.w;
        }
        if (do_rope)
        {
            const unsigned half_rotary = rotary_dim >> 1;
            const unsigned half_lanes = half_rotary >> 2;
            const unsigned partner = (lane < half_lanes)
                ? (lane + half_lanes)
                : ((lane < 2u * half_lanes) ? (lane - half_lanes) : lane);
            const float px = __shfl(v.x, static_cast<int>(partner), 64);
            const float py = __shfl(v.y, static_cast<int>(partner), 64);
            const float pz = __shfl(v.z, static_cast<int>(partner), 64);
            const float pw = __shfl(v.w, static_cast<int>(partner), 64);
            if (lane < 2u * half_lanes)
            {
                const bool is_low = lane < half_lanes;
                const float fpos = static_cast<float>(pos);
                auto rot = [&](float cur, float par, float freq) __attribute__((always_inline)) {
                    const float angle = fpos * freq;
                    const float cv = __cosf(angle);
                    const float sv = __sinf(angle);
                    return is_low ? (cur * cv - par * sv) : (par * sv + cur * cv);
                };
                v = make_float4(
                    rot(v.x, px, inv_freq.x),
                    rot(v.y, py, inv_freq.y),
                    rot(v.z, pz, inv_freq.z),
                    rot(v.w, pw, inv_freq.w));
            }
        }
        return v;
    }

    /**
     * @brief Exact 32-bit diagonal sign mask words matching `KVHadamardQ81Contract.h::diagonalSignMaskWord`.
     *
     * Stored in a 32-byte `.rodata` table so GFX9 loads 1 dword via L1$/K$ without hoisting 8 SGPR
     * constants or 64-bit VGPR pairs (`PRIV=0`). Verified bit-for-bit against `diagonalSignBit(0..255)`
     * in `QSAPreHadamardQ81KVAppendBitExactAndCapturedReplay`.
     */
    __device__ __forceinline__ std::uint32_t loadHadamardSignWord256(unsigned word_idx) noexcept
    {
        static constexpr std::uint32_t kWords[8] = {
            0x7f4a7c15u, 0x9e3779b9u,
            0x1ce4e5b9u, 0xbf58476du,
            0x133111ebu, 0x94d049bbu,
            0x6659fd93u, 0xd6e8feb8u};
        return kWords[word_idx & 7u];
    }

    /**
     * @brief Store one 256-dim head from wave64 float4 registers into FP16 or canonical Hadamard Q8_1 KV bank.
     *
     * Lane `lane in [0..63]` holds dims `[lane*4 .. lane*4+3]`. All 64 lanes MUST enter uniformly.
     * Zero LDS, zero CTA barriers, and exact canonical butterfly order `stride = 1, 2, 4, 8, 16, 32, [64, 128]`
     * matching `llaminar2::kv_hadamard::quantizeHeadToQ81Host` bit-for-bit (`0-ULP`).
     */
    __device__ __forceinline__ void storeHead256ToKVBankWave64(
        float4 v,
        unsigned lane,
        unsigned char *dst_row_head,
        bool kv_is_q8_1,
        llaminar2::kv_hadamard::KVHadamardBasis basis,
        int rotary_dim)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        if (!kv_is_q8_1)
        {
            using f16x4 = _Float16 __attribute__((ext_vector_type(4)));
            const f16x4 h{
                static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
                static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
            __builtin_nontemporal_store(h, reinterpret_cast<f16x4 *>(dst_row_head) + lane);
            return;
        }
        static_assert(sizeof(Q8_1Block) == 36u && offsetof(Q8_1Block, qs) == 4u,
                      "Q8_1Block layout must be 4-byte aligned with qs at offset 4");
        namespace fp = llaminar2::device_fp32_contract;
        namespace kh = llaminar2::kv_hadamard;
        float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
        const int d0 = static_cast<int>(lane * 4u);
        if (basis != kh::KVHadamardBasis::None)
        {
            const bool split = (basis == kh::KVHadamardBasis::SplitNoPE64);
            const bool active = (!split) || (d0 >= rotary_dim);
            if (active)
            {
                const std::uint32_t sw = loadHadamardSignWord256(lane >> 3);
                const unsigned sb = (lane & 7u) * 4u;
                a0 = __uint_as_float(__float_as_uint(a0) ^ (((sw >> (sb + 0u)) & 1u) << 31u));
                a1 = __uint_as_float(__float_as_uint(a1) ^ (((sw >> (sb + 1u)) & 1u) << 31u));
                a2 = __uint_as_float(__float_as_uint(a2) ^ (((sw >> (sb + 2u)) & 1u) << 31u));
                a3 = __uint_as_float(__float_as_uint(a3) ^ (((sw >> (sb + 3u)) & 1u) << 31u));
                // Stage stride = 1
                {
                    const float s0 = fp::add(a0, a1), dm0 = fp::add(a0, -a1);
                    const float s2 = fp::add(a2, a3), dm2 = fp::add(a2, -a3);
                    a0 = s0; a1 = dm0; a2 = s2; a3 = dm2;
                }
                // Stage stride = 2
                {
                    const float s0 = fp::add(a0, a2), dm0 = fp::add(a0, -a2);
                    const float s1 = fp::add(a1, a3), dm1 = fp::add(a1, -a3);
                    a0 = s0; a2 = dm0; a1 = s1; a3 = dm1;
                }
            }
            const int max_lmask = split ? 8 : 32;
            const bool hi_base = active;
            #pragma unroll 1
            for (int lmask = 1; lmask <= max_lmask; lmask <<= 1)
            {
                const bool hi = (static_cast<int>(lane) & lmask) != 0;
                float o = __shfl_xor(a0, lmask, 64);
                if (hi_base) a0 = hi ? fp::add(o, -a0) : fp::add(a0, o);
                o = __shfl_xor(a1, lmask, 64);
                if (hi_base) a1 = hi ? fp::add(o, -a1) : fp::add(a1, o);
                o = __shfl_xor(a2, lmask, 64);
                if (hi_base) a2 = hi ? fp::add(o, -a2) : fp::add(a2, o);
                o = __shfl_xor(a3, lmask, 64);
                if (hi_base) a3 = hi ? fp::add(o, -a3) : fp::add(a3, o);
            }
            if (active)
            {
                const float inv_s = split ? 0.125f : 0.0625f;
                a0 = fp::multiply(a0, inv_s);
                a1 = fp::multiply(a1, inv_s);
                a2 = fp::multiply(a2, inv_s);
                a3 = fp::multiply(a3, inv_s);
            }
        }
        float absmax = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(a0, a1);
        absmax = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(absmax, a2);
        absmax = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(absmax, a3);
        absmax = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(absmax, __shfl_xor(absmax, 1, 64));
        absmax = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(absmax, __shfl_xor(absmax, 2, 64));
        absmax = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(absmax, __shfl_xor(absmax, 4, 64));
        std::uint16_t d_bits = 0u;
        float inv_d = 0.0f;
        kh::deriveQ81BlockScale(absmax, d_bits, inv_d);
        int sum_q = 0;
        std::uint32_t packed = 0u;
        if (d_bits != 0u)
        {
            int q = kh::quantizeScaledInt8(a0, inv_d);
            sum_q += q;
            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
            q = kh::quantizeScaledInt8(a1, inv_d);
            sum_q += q;
            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q))) << 8u;
            q = kh::quantizeScaledInt8(a2, inv_d);
            sum_q += q;
            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q))) << 16u;
            q = kh::quantizeScaledInt8(a3, inv_d);
            sum_q += q;
            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q))) << 24u;
        }
        sum_q += __shfl_xor(sum_q, 1, 64);
        sum_q += __shfl_xor(sum_q, 2, 64);
        sum_q += __shfl_xor(sum_q, 4, 64);
        const unsigned blk = lane >> 3;
        const unsigned sub = lane & 7u;
        Q8_1Block *dst = reinterpret_cast<Q8_1Block *>(dst_row_head) + blk;
        if (sub == 0u)
        {
            dst->d = d_bits;
            dst->sum_qs = static_cast<std::int16_t>(sum_q);
        }
        __builtin_nontemporal_store(packed, reinterpret_cast<std::uint32_t *>(dst->qs) + sub);
#else
        (void)v; (void)lane; (void)dst_row_head; (void)kv_is_q8_1; (void)basis; (void)rotary_dim;
#endif
    }

    // =========================================================================
    // Track 6 K4a: Direct-to-FP16 / Hadamard-Q8_1 KV Staging Fusion
    //   [16, 256] per-head tiles fuse Wk -> per-head RMSNorm -> RoPE -> direct
    //   NT FP16/Q8_1 ring store (in registers on GFX9 wave64, 0 LDS!) and Wv ->
    //   direct NT FP16/Q8_1 ring store across ALL 19 NativeQuantised codebooks.
    // =========================================================================
    __device__ __forceinline__ void emitDirectKV16x256Epilogue(
        const PrefillQSAPreInvocation &inv,
        PrefillQSAShared &smem,
        const float (&sum)[4][4],
        unsigned rowBase,
        unsigned uM,
        unsigned kv_h,
        int old_head,
        bool is_k)
    {
        const int etid = freshTid();
        const unsigned w = static_cast<unsigned>(etid >> 6);
        const unsigned lane = static_cast<unsigned>(etid & 63);
        const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
        const std::size_t tok_stride = inv.kv_token_stride_bytes;
        const std::size_t head_off = static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
        auto *ring_base = static_cast<unsigned char *>(is_k ? inv.kv_keys_data : inv.kv_values_data) + head_off;
        const bool kv_q8_1 = (__builtin_amdgcn_readfirstlane(inv.kv_is_q8_1 ? 1 : 0) != 0);
        using f16x4 = _Float16 __attribute__((ext_vector_type(4)));
#if defined(__GFX9__)
        if (!kv_q8_1)
        {
            if (!is_k)
            {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                    const unsigned gm = rowBase + w * 4u + static_cast<unsigned>(r);
                    if (gm < uM)
                    {
                        const int slot = (old_head + static_cast<int>(gm)) % cap;
                        const f16x4 vh{
                            static_cast<_Float16>(sum[r][0]), static_cast<_Float16>(sum[r][1]),
                            static_cast<_Float16>(sum[r][2]), static_cast<_Float16>(sum[r][3])};
                        __builtin_nontemporal_store(
                            vh, reinterpret_cast<f16x4 *>(ring_base + static_cast<std::size_t>(slot) * tok_stride) + lane);
                    }
                }
            }
            else
            {
                const unsigned rotary_dim = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(inv.rotary_dim));
                float4 inv_freq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (!inv.skip_k_rope)
                {
                    const unsigned half_lanes = rotary_dim >> 3;
                    const unsigned pair_base = ((lane < half_lanes) ? lane : (lane - half_lanes)) * 4u;
                    if (lane < 2u * half_lanes)
                    {
                        const float inv_rdim = 2.0f / static_cast<float>(rotary_dim);
                        inv_freq.x = expf(inv.rope_neg_log_theta * (static_cast<float>(pair_base + 0u) * inv_rdim));
                        inv_freq.y = expf(inv.rope_neg_log_theta * (static_cast<float>(pair_base + 1u) * inv_rdim));
                        inv_freq.z = expf(inv.rope_neg_log_theta * (static_cast<float>(pair_base + 2u) * inv_rdim));
                        inv_freq.w = expf(inv.rope_neg_log_theta * (static_cast<float>(pair_base + 3u) * inv_rdim));
                    }
                }
                #pragma unroll 1
                for (int r = 0; r < 4; ++r)
                {
                    const unsigned gm = rowBase + w * 4u + static_cast<unsigned>(r);
                    if (gm < uM)
                    {
                        const int pos = inv.position_ids_device
                            ? inv.position_ids_device[gm]
                            : (inv.first_position + static_cast<int>(gm));
                        const float4 v = wave64NormAndRoPE256(
                            make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]),
                            inv.k_norm_gamma, inv.qk_norm_eps,
                            !inv.skip_k_rope, pos, rotary_dim, inv_freq, lane);
                        const int slot = (old_head + static_cast<int>(gm)) % cap;
                        const f16x4 kh{
                            static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
                            static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
                        __builtin_nontemporal_store(
                            kh, reinterpret_cast<f16x4 *>(ring_base + static_cast<std::size_t>(slot) * tok_stride) + lane);
                    }
                }
            }
        }
        else
        {
            // Stage sum[4][4] into free PrefillQSAShared smem to release all 16 accumulator VGPRs
            // before K-norm/RoPE + storeHead256ToKVBankWave64 -> guaranteed PRIV=0 on gfx906!
            __syncthreads();
            auto *sOut = reinterpret_cast<float (*)[256]>(&smem);
            float *sTmp = reinterpret_cast<float *>(&smem) + 16 * 256;
            #pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                reinterpret_cast<float4 *>(sOut[w * 4u + static_cast<unsigned>(r)])[lane] =
                    make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
            }
            __syncthreads();
            const unsigned rotary_dim = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(inv.rotary_dim));
            const auto basis = is_k ? inv.kv_k_hadamard_basis : inv.kv_v_hadamard_basis;
            const int rdim = is_k ? static_cast<int>(rotary_dim) : 0;
            const int half_r = rdim >> 1;
            const int tid = freshTid();
            #pragma unroll 1
            for (unsigned r = 0u; r < 16u; ++r)
            {
                const unsigned gm = rowBase + r;
                if (gm >= uM) break;
                float val = sOut[r][tid];
                if (is_k)
                {
                    if (inv.k_norm_gamma)
                    {
                        sTmp[tid] = val * val;
                        __syncthreads();
                        for (int s = 128; s > 0; s >>= 1) { if (tid < s) sTmp[tid] += sTmp[tid + s]; __syncthreads(); }
                        const float inv_rms = rsqrtf(sTmp[0] * (1.0f / 256.0f) + inv.qk_norm_eps);
                        val = val * inv_rms * inv.k_norm_gamma[tid];
                    }
                    if (!inv.skip_k_rope)
                    {
                        sTmp[tid] = val;
                        __syncthreads();
                        if (tid < rdim)
                        {
                            const int pos = inv.position_ids_device
                                ? inv.position_ids_device[gm]
                                : (inv.first_position + static_cast<int>(gm));
                            const bool is_low = (tid < half_r);
                            const int pair = is_low ? tid : (tid - half_r);
                            const float partner = sTmp[is_low ? (tid + half_r) : (tid - half_r)];
                            const float angle = static_cast<float>(pos) *
                                expf(inv.rope_neg_log_theta * (2.0f * pair) / static_cast<float>(rdim));
                            const float cv = __cosf(angle), sv = __sinf(angle);
                            val = is_low ? (val * cv - partner * sv) : (partner * sv + val * cv);
                        }
                        __syncthreads();
                    }
                }
                sTmp[tid] = val;
                __syncthreads();
                if (tid < 64)
                {
                    const int slot = (old_head + static_cast<int>(gm)) % cap;
                    storeHead256ToKVBankWave64(
                        reinterpret_cast<const float4 *>(sTmp)[tid], static_cast<unsigned>(tid),
                        ring_base + static_cast<std::size_t>(slot) * tok_stride,
                        true, basis, rdim);
                }
                __syncthreads();
            }
        }
#else
        if (!is_k)
        {
            #pragma unroll 1
            for (int r = 0; r < 4; ++r)
            {
                const unsigned gm = rowBase + w * 4u + static_cast<unsigned>(r);
                if (gm < uM)
                {
                    const int slot = (old_head + static_cast<int>(gm)) % cap;
                    if (__builtin_amdgcn_wavefrontsize() == 64)
                    {
                        storeHead256ToKVBankWave64(
                            make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]),
                            lane, ring_base + static_cast<std::size_t>(slot) * tok_stride,
                            kv_q8_1, inv.kv_v_hadamard_basis, 0);
                    }
                    else
                    {
                        const f16x4 vh{
                            static_cast<_Float16>(sum[r][0]), static_cast<_Float16>(sum[r][1]),
                            static_cast<_Float16>(sum[r][2]), static_cast<_Float16>(sum[r][3])};
                        __builtin_nontemporal_store(
                            vh, reinterpret_cast<f16x4 *>(ring_base + static_cast<std::size_t>(slot) * tok_stride) + lane);
                    }
                }
            }
        }
        else
        {
            __syncthreads();
            auto *sOut = reinterpret_cast<float (*)[256]>(&smem);
            float *sTmp = reinterpret_cast<float *>(&smem) + 16 * 256;
            #pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                sOut[w * 4u + static_cast<unsigned>(r)][lane * 4u + 0u] = sum[r][0];
                sOut[w * 4u + static_cast<unsigned>(r)][lane * 4u + 1u] = sum[r][1];
                sOut[w * 4u + static_cast<unsigned>(r)][lane * 4u + 2u] = sum[r][2];
                sOut[w * 4u + static_cast<unsigned>(r)][lane * 4u + 3u] = sum[r][3];
            }
            __syncthreads();
            const int tid = freshTid();
            const int half_r = inv.rotary_dim >> 1;
            #pragma unroll 1
            for (unsigned r = 0u; r < 16u; ++r)
            {
                const unsigned gm = rowBase + r;
                if (gm >= uM) break;
                float val = sOut[r][tid];
                if (inv.k_norm_gamma)
                {
                    sTmp[tid] = val * val;
                    __syncthreads();
                    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sTmp[tid] += sTmp[tid + s]; __syncthreads(); }
                    const float inv_rms = rsqrtf(sTmp[0] * (1.0f / 256.0f) + inv.qk_norm_eps);
                    val = val * inv_rms * inv.k_norm_gamma[tid];
                }
                if (!inv.skip_k_rope)
                {
                    sTmp[tid] = val;
                    __syncthreads();
                    if (tid < inv.rotary_dim)
                    {
                        const int pos = inv.position_ids_device
                            ? inv.position_ids_device[gm]
                            : (inv.first_position + static_cast<int>(gm));
                        const bool is_low = (tid < half_r);
                        const int pair = is_low ? tid : (tid - half_r);
                        const float partner = sTmp[is_low ? (tid + half_r) : (tid - half_r)];
                        const float angle = static_cast<float>(pos) *
                            expf(inv.rope_neg_log_theta * (2.0f * pair) / static_cast<float>(inv.rotary_dim));
                        const float cv = __cosf(angle), sv = __sinf(angle);
                        val = is_low ? (val * cv - partner * sv) : (partner * sv + val * cv);
                    }
                    __syncthreads();
                }
                const int slot = (old_head + static_cast<int>(gm)) % cap;
                unsigned char *dst_row = ring_base + static_cast<std::size_t>(slot) * tok_stride;
                if (kv_q8_1)
                {
                    if (__builtin_amdgcn_wavefrontsize() == 64)
                    {
                        sTmp[tid] = val;
                        __syncthreads();
                        if (tid < 64)
                        {
                            storeHead256ToKVBankWave64(
                                reinterpret_cast<const float4 *>(sTmp)[tid], static_cast<unsigned>(tid),
                                dst_row, true, inv.kv_k_hadamard_basis, inv.rotary_dim);
                        }
                        __syncthreads();
                    }
                    else
                    {
                        val = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                            val, sTmp, tid, 256, inv.kv_k_hadamard_basis, inv.rotary_dim);
                        llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(
                            val, reinterpret_cast<Q8_1Block *>(dst_row) + (tid >> 5), tid & 31);
                    }
                }
                else
                {
                    reinterpret_cast<_Float16 *>(dst_row)[tid] = static_cast<_Float16>(val);
                }
            }
        }
#endif
    }

    template <int CB>
    __device__ __forceinline__ void phaseDirectKV16x256(
        const PrefillQSAPreInvocation &inv,
        PrefillQSAShared &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        int live_rows,
        int old_head,
        bool is_k,
        int tile_begin,
        int tile_end,
        int a_bpr_stride = 0,
        void *dyn_scr = nullptr,
        unsigned dyn_slot = 0u,
        int *carry_tile = nullptr)
    {
        static_assert(CB == 19 || CB == 8 || CB == 7 || CB == 5);
        constexpr bool kQ8 = (CB == 19);
        constexpr bool kQ6 = (CB == 8);
        constexpr bool kAsym = (CB == 7 || CB == 5);
        const bool use_dyn = (dyn_scr != nullptr && carry_tile != nullptr);
        if (use_dyn && __builtin_amdgcn_readfirstlane(*carry_tile) >= tile_end)
            return;

        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(W.n));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(W.k >> 5));
        const unsigned aBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>((a_bpr_stride > 0) ? a_bpr_stride : (W.k >> 5)));
        const unsigned mTiles16 = __builtin_amdgcn_readfirstlane((uM + 15u) >> 4);
        const bool is_k_u = (__builtin_amdgcn_readfirstlane(is_k ? 1 : 0) != 0);

        const auto *ap_s = readfirstlanePtr(a_q8);
        const auto *as_s = readfirstlanePtr(a_scales);
        const auto *wp_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        const auto *wm_s = readfirstlanePtr(W.mins);

        bool coded = false;
        std::uint32_t sb_phase = 0u;
        std::uint32_t code_bshift = 0u;
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
        if constexpr (kQ6)
        {
            const std::uint8_t layout = prefill_fast_q6k::loadUniformMetadataLayout(W);
            coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                     ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
            sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
#if defined(__GFX9__)
            const std::uint32_t lt = static_cast<std::uint32_t>(freshTid());
            constexpr std::uint32_t kLut4 = 0x1000F0E0u;
            smem.direct_kv.sQhLut[lt] =
                ((kLut4 >> ((lt & 3u) * 8u)) & 0xFFu) |
                (((kLut4 >> (((lt >> 2u) & 3u) * 8u)) & 0xFFu) << 8u) |
                (((kLut4 >> (((lt >> 4u) & 3u) * 8u)) & 0xFFu) << 16u) |
                (((kLut4 >> (((lt >> 6u) & 3u) * 8u)) & 0xFFu) << 24u);
            __syncthreads();
#endif
        }
#endif
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
        if constexpr (kAsym)
        {
            const std::uint8_t layout = prefill_fast_dense::loadUniformMetadataLayout(W);
            coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                     ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
            sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
            code_bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
        }
#endif

        #pragma unroll 1
        for (int gtile = use_dyn ? __builtin_amdgcn_readfirstlane(*carry_tile) : static_cast<int>(blockIdx.x);
             gtile < tile_end;
             (([&]() __attribute__((always_inline)) {
                 gtile = use_dyn ? fetchNextDynTile(dyn_scr, dyn_slot, &smem.direct_kv.sA[0][0][0])
                                 : (gtile + static_cast<int>(gridDim.x));
                 if (use_dyn) *carry_tile = gtile;
             })()))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned mt = __builtin_amdgcn_readfirstlane(tile % mTiles16);
            const unsigned kv_h = __builtin_amdgcn_readfirstlane(tile / mTiles16);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane(mt * 16u);
            const unsigned colBase = __builtin_amdgcn_readfirstlane(kv_h * 256u);
            const bool mFull = (rowBase + 16u <= uM);

            uint4 w0{}, w1{};
            std::uint32_t sc_cached = 0u;

            auto issueW = [&](unsigned gb) __attribute__((always_inline)) {
                const unsigned t = static_cast<unsigned>(freshTid());
                const unsigned gn = colBase + t;
                const std::uint32_t wb = gb * nCols + gn;
                if constexpr (kQ8)
                {
                    const std::uint32_t woff = wb * 32u;
                    w0 = loadSAddrU4(wp_s, woff);
                    w1 = loadSAddrU4(wp_s, woff + 16u);
                    sc_cached = loadSAddrU16(ws_s, wb * 2u);
                }
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
                else if constexpr (kQ6)
                {
                    const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                    const std::uint32_t cur_sb = (gb + sb_phase) >> 3u;
                    const bool load_d = (!coded) || (gb == 0u) || (((gb + sb_phase) & 7u) == 0u);
                    w0 = prefill_fast_q6k::loadSAddrU4Align4(wp_s, woff);
                    const uint2 qh01 = prefill_fast_q6k::loadSAddrU2(wp_s, woff + 16u);
                    const std::uint32_t ws_val = loadSAddrU16(ws_s, wb * 2u);
                    std::uint32_t wm_val = 0u;
                    if (load_d)
                    {
                        const std::uint32_t m_idx = coded ? (cur_sb * nCols + gn) : wb;
                        wm_val = loadSAddrU16(wm_s, m_idx * 2u);
                    }
                    w1 = make_uint4(qh01.x, qh01.y, ws_val, wm_val);
                }
#endif
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
                else if constexpr (kAsym)
                {
                    std::uint32_t qh_w = 0u, ws_w = 0u, wm_w = 0u;
                    if constexpr (CB == 7)
                    {
                        const std::uint32_t woff = (wb << 4u) + (wb << 2u);
                        w0 = prefill_fast_dense::loadSAddrU4Align4(wp_s, woff);
                        qh_w = loadSAddrU32(wp_s, woff + 16u);
                    }
                    else
                    {
                        w0 = loadSAddrU4(wp_s, wb * 16u);
                    }
                    if (coded)
                    {
                        const std::uint32_t bit_off = code_bshift + wb * 12u;
                        ws_w = prefill_fast_dense::loadSAddrU32Unaligned(ws_s, bit_off >> 3u);
                        const bool load_sb = (gb == 0u) || (((gb + sb_phase) & 7u) == 0u);
                        if (load_sb)
                        {
                            const std::uint32_t cur_sb = (gb + sb_phase) >> 3u;
                            wm_w = loadSAddrU32(wm_s, (cur_sb * nCols + gn) * 4u);
                        }
                    }
                    else
                    {
                        ws_w = loadSAddrU16(ws_s, wb * 2u);
                        wm_w = loadSAddrU16(wm_s, wb * 2u);
                    }
                    w1 = make_uint4(qh_w, ws_w, wm_w, 0u);
                }
#endif
            };

            auto stageAW = [&](int buf, unsigned gb) __attribute__((always_inline)) {
                const unsigned t = static_cast<unsigned>(freshTid());
                auto *sA32 = reinterpret_cast<std::int32_t (*)[8][16]>(smem.direct_kv.sA);
                auto *sAsF = reinterpret_cast<float (*)[16]>(smem.direct_kv.sAs);
                auto *sAsumF = reinterpret_cast<float (*)[16]>(smem.direct_kv.sAsum);
                auto *sB32 = reinterpret_cast<std::int32_t (*)[8][256]>(smem.direct_kv.sB);
                auto *sBm0_16 = reinterpret_cast<std::uint16_t (*)[256]>(smem.direct_kv.sBm0);
                auto *sBm1_16 = reinterpret_cast<std::uint16_t (*)[256]>(smem.direct_kv.sBm1);

                if (t < 16u)
                {
                    const unsigned gm = rowBase + t;
                    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
                    std::uint32_t asc = 0u;
                    if (mFull || gm < uM)
                    {
                        const std::uint32_t ab = gm * aBpr + gb;
                        const std::uint32_t aoff = ab * 32u;
                        a0 = loadSAddrU4(ap_s, aoff);
                        a1 = loadSAddrU4(ap_s, aoff + 16u);
                        asc = loadSAddrU32(as_s, ab * 4u);
                    }
                    sA32[buf][0][t] = static_cast<std::int32_t>(a0.x);
                    sA32[buf][1][t] = static_cast<std::int32_t>(a0.y);
                    sA32[buf][2][t] = static_cast<std::int32_t>(a0.z);
                    sA32[buf][3][t] = static_cast<std::int32_t>(a0.w);
                    sA32[buf][4][t] = static_cast<std::int32_t>(a1.x);
                    sA32[buf][5][t] = static_cast<std::int32_t>(a1.y);
                    sA32[buf][6][t] = static_cast<std::int32_t>(a1.z);
                    sA32[buf][7][t] = static_cast<std::int32_t>(a1.w);
                    sAsF[buf][t] = __uint_as_float(asc);
                    if constexpr (kAsym)
                    {
                        constexpr std::int32_t ones = 0x01010101;
                        std::int32_t asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a0.x), ones, 0);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a0.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a0.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a0.w), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a1.x), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a1.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a1.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(a1.w), ones, asum);
                        sAsumF[buf][t] = static_cast<float>(asum);
                    }
                }

                if constexpr (kQ8)
                {
                    sB32[buf][0][t] = static_cast<std::int32_t>(w0.x);
                    sB32[buf][1][t] = static_cast<std::int32_t>(w0.y);
                    sB32[buf][2][t] = static_cast<std::int32_t>(w0.z);
                    sB32[buf][3][t] = static_cast<std::int32_t>(w0.w);
                    sB32[buf][4][t] = static_cast<std::int32_t>(w1.x);
                    sB32[buf][5][t] = static_cast<std::int32_t>(w1.y);
                    sB32[buf][6][t] = static_cast<std::int32_t>(w1.z);
                    sB32[buf][7][t] = static_cast<std::int32_t>(w1.w);
                    sBm0_16[buf][t] = static_cast<std::uint16_t>(sc_cached);
                }
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
                else if constexpr (kQ6)
                {
                    const std::uint32_t qh_lo = w1.x;
                    const std::uint32_t qh_hi = w1.y;
                    const bool load_d = (!coded) || (gb == 0u) || (((gb + sb_phase) & 7u) == 0u);
                    const std::uint16_t c16 = static_cast<std::uint16_t>(coded ? w1.z : w1.w);
                    if (load_d) sc_cached = coded ? w1.w : w1.z;
                    sBm0_16[buf][t] = static_cast<std::uint16_t>(sc_cached);
                    sBm1_16[buf][t] = c16;
#if defined(__GFX9__)
                    const std::uint32_t h0 = smem.direct_kv.sQhLut[qh_lo & 0xFFu];
                    const std::uint32_t h1 = smem.direct_kv.sQhLut[(qh_lo >> 8u) & 0xFFu];
                    const std::uint32_t h2 = smem.direct_kv.sQhLut[(qh_lo >> 16u) & 0xFFu];
                    const std::uint32_t h3 = smem.direct_kv.sQhLut[qh_lo >> 24u];
                    const std::uint32_t h4 = smem.direct_kv.sQhLut[qh_hi & 0xFFu];
                    const std::uint32_t h5 = smem.direct_kv.sQhLut[(qh_hi >> 8u) & 0xFFu];
                    const std::uint32_t h6 = smem.direct_kv.sQhLut[(qh_hi >> 16u) & 0xFFu];
                    const std::uint32_t h7 = smem.direct_kv.sQhLut[qh_hi >> 24u];
                    sB32[buf][0][t] = static_cast<std::int32_t>((w0.x & 0x0F0F0F0Fu) | h0);
                    sB32[buf][1][t] = static_cast<std::int32_t>((w0.y & 0x0F0F0F0Fu) | h1);
                    sB32[buf][2][t] = static_cast<std::int32_t>((w0.z & 0x0F0F0F0Fu) | h2);
                    sB32[buf][3][t] = static_cast<std::int32_t>((w0.w & 0x0F0F0F0Fu) | h3);
                    sB32[buf][4][t] = static_cast<std::int32_t>(((w0.x >> 4u) & 0x0F0F0F0Fu) | h4);
                    sB32[buf][5][t] = static_cast<std::int32_t>(((w0.y >> 4u) & 0x0F0F0F0Fu) | h5);
                    sB32[buf][6][t] = static_cast<std::int32_t>(((w0.z >> 4u) & 0x0F0F0F0Fu) | h6);
                    sB32[buf][7][t] = static_cast<std::int32_t>(((w0.w >> 4u) & 0x0F0F0F0Fu) | h7);
#else
                    sB32[buf][0][t] = prefill_fast_q6k::decodeQ6WordFromQh<0>(w0.x, qh_lo);
                    sB32[buf][4][t] = prefill_fast_q6k::decodeQ6WordFromQh<0>(w0.x >> 4u, qh_hi);
                    sB32[buf][1][t] = prefill_fast_q6k::decodeQ6WordFromQh<1>(w0.y, qh_lo);
                    sB32[buf][5][t] = prefill_fast_q6k::decodeQ6WordFromQh<1>(w0.y >> 4u, qh_hi);
                    sB32[buf][2][t] = prefill_fast_q6k::decodeQ6WordFromQh<2>(w0.z, qh_lo);
                    sB32[buf][6][t] = prefill_fast_q6k::decodeQ6WordFromQh<2>(w0.z >> 4u, qh_hi);
                    sB32[buf][3][t] = prefill_fast_q6k::decodeQ6WordFromQh<3>(w0.w, qh_lo);
                    sB32[buf][7][t] = prefill_fast_q6k::decodeQ6WordFromQh<3>(w0.w >> 4u, qh_hi);
#endif
                }
#endif
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
                else if constexpr (kAsym)
                {
                    if (coded)
                    {
                        const std::uint32_t wb = gb * nCols + (colBase + t);
                        const bool load_sb = (gb == 0u) || (((gb + sb_phase) & 7u) == 0u);
                        if (load_sb) sc_cached = w1.z;
                        const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_cached & 0xFFFFu)));
                        const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_cached >> 16u)));
                        const std::uint32_t shift = (code_bshift + wb * 12u) & 7u;
                        const std::uint32_t code = (w1.y >> shift) & 0xFFFu;
                        sBm0_16[buf][t] = __half_as_ushort(__float2half_rn(d * static_cast<float>(code & 63u)));
                        sBm1_16[buf][t] = __half_as_ushort(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u)));
                    }
                    else
                    {
                        sBm0_16[buf][t] = static_cast<std::uint16_t>(w1.y & 0xFFFFu);
                        sBm1_16[buf][t] = static_cast<std::uint16_t>(w1.z & 0xFFFFu);
                    }
                    std::int32_t uw[8];
                    prefill_fast_dense::unpackDenseBlock<CB>(w0, w1.x, uw);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                        sB32[buf][g][t] = uw[g];
                }
#endif
            };

            float sum[4][4]{};
            issueW(0u);
            stageAW(0, 0u);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (unsigned gb = 0u; gb < kBlocks; ++gb)
            {
                const bool hasNext = (gb + 1u < kBlocks);
                if (hasNext) issueW(gb + 1u);

                const int tc = freshTid();
                const int w = tc >> 6;
                const int lane = tc & 63;

                if constexpr (kQ6)
                {
                    #pragma unroll 1
                    for (int half_idx = 0; half_idx < 2; ++half_idx)
                    {
                        std::int32_t d[4][4]{};
                        const int g0 = half_idx * 4;
                        #pragma unroll 1
                        for (int g = 0; g < 4; g += 2)
                        {
                            const int4 av0 = smem.direct_kv.sA[cur][g0 + g][w];
                            const int4 bv0 = smem.direct_kv.sB[cur][g0 + g][lane];
                            const int4 av1 = smem.direct_kv.sA[cur][g0 + g + 1][w];
                            const int4 bv1 = smem.direct_kv.sB[cur][g0 + g + 1][lane];
                            const std::int32_t a0[4] = {av0.x, av0.y, av0.z, av0.w};
                            const std::int32_t b0[4] = {bv0.x, bv0.y, bv0.z, bv0.w};
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    d[r][c] = rocm_integer_contract::signedDot4(a0[r], b0[c], d[r][c]);
                            const std::int32_t a1[4] = {av1.x, av1.y, av1.z, av1.w};
                            const std::int32_t b1[4] = {bv1.x, bv1.y, bv1.z, bv1.w};
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    d[r][c] = rocm_integer_contract::signedDot4(a1[r], b1[c], d[r][c]);
                        }
                        const float4 as4 = smem.direct_kv.sAs[cur][w];
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        const uint2 bm0_p = reinterpret_cast<const uint2 *>(smem.direct_kv.sBm0[cur])[lane];
                        const uint2 bm1_p = reinterpret_cast<const uint2 *>(smem.direct_kv.sBm1[cur])[lane];
                        const std::uint16_t m0[4] = {
                            static_cast<std::uint16_t>(bm0_p.x & 0xFFFFu), static_cast<std::uint16_t>(bm0_p.x >> 16u),
                            static_cast<std::uint16_t>(bm0_p.y & 0xFFFFu), static_cast<std::uint16_t>(bm0_p.y >> 16u)};
                        const std::uint16_t m1[4] = {
                            static_cast<std::uint16_t>(bm1_p.x & 0xFFFFu), static_cast<std::uint16_t>(bm1_p.x >> 16u),
                            static_cast<std::uint16_t>(bm1_p.y & 0xFFFFu), static_cast<std::uint16_t>(bm1_p.y >> 16u)};
                        float bf[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                        {
                            const float base_f = __half2float(__ushort_as_half(m0[c]));
                            const std::int8_t sub = static_cast<std::int8_t>(
                                (half_idx == 0) ? (m1[c] & 0xFFu) : (m1[c] >> 8u));
                            bf[c] = base_f * static_cast<float>(sub);
                        }
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(d[r][c]), sum[r][c]);
                    }
                }
                else
                {
                    std::int32_t d[4][4]{};
                    #pragma unroll 1
                    for (int g = 0; g < 8; g += 2)
                    {
                        const int4 av0 = smem.direct_kv.sA[cur][g][w];
                        const int4 bv0 = smem.direct_kv.sB[cur][g][lane];
                        const int4 av1 = smem.direct_kv.sA[cur][g + 1][w];
                        const int4 bv1 = smem.direct_kv.sB[cur][g + 1][lane];
                        const std::int32_t a0[4] = {av0.x, av0.y, av0.z, av0.w};
                        const std::int32_t b0[4] = {bv0.x, bv0.y, bv0.z, bv0.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                d[r][c] = rocm_integer_contract::signedDot4(a0[r], b0[c], d[r][c]);
                        const std::int32_t a1[4] = {av1.x, av1.y, av1.z, av1.w};
                        const std::int32_t b1[4] = {bv1.x, bv1.y, bv1.z, bv1.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                d[r][c] = rocm_integer_contract::signedDot4(a1[r], b1[c], d[r][c]);
                    }
                    const float4 as4 = smem.direct_kv.sAs[cur][w];
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const uint2 bm0_p = reinterpret_cast<const uint2 *>(smem.direct_kv.sBm0[cur])[lane];
                    const std::uint16_t m0[4] = {
                        static_cast<std::uint16_t>(bm0_p.x & 0xFFFFu), static_cast<std::uint16_t>(bm0_p.x >> 16u),
                        static_cast<std::uint16_t>(bm0_p.y & 0xFFFFu), static_cast<std::uint16_t>(bm0_p.y >> 16u)};
                    if constexpr (kAsym)
                    {
                        const uint2 bm1_p = reinterpret_cast<const uint2 *>(smem.direct_kv.sBm1[cur])[lane];
                        const std::uint16_t m1[4] = {
                            static_cast<std::uint16_t>(bm1_p.x & 0xFFFFu), static_cast<std::uint16_t>(bm1_p.x >> 16u),
                            static_cast<std::uint16_t>(bm1_p.y & 0xFFFFu), static_cast<std::uint16_t>(bm1_p.y >> 16u)};
                        const float4 asum4 = smem.direct_kv.sAsum[cur][w];
                        const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                        float bf[4], mf[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                        {
                            bf[c] = __fadd_rn(__half2float(__ushort_as_half(m0[c])), 0.0f);
                            mf[c] = __fadd_rn(__half2float(__ushort_as_half(m1[c])), 0.0f);
                        }
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                sum[r][c] = fmaf(af[r], fmaf(bf[c], static_cast<float>(d[r][c]), mf[c] * sf[r]), sum[r][c]);
                    }
                    else
                    {
                        float bf[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            bf[c] = __half2float(__ushort_as_half(m0[c]));
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(d[r][c]), sum[r][c]);
                    }
                }

                if (hasNext) { cur ^= 1; stageAW(cur, gb + 1u); __syncthreads(); }
            }

            emitDirectKV16x256Epilogue(inv, smem, sum, rowBase, uM, kv_h, old_head, is_k_u);
            if (!use_dyn) __syncthreads();
        }
    }

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
    __device__ __forceinline__ void phaseDirectKVGeneral16x256(
        const PrefillQSAPreInvocation &inv,
        PrefillQSAShared &smem,
        QSADecoder &decoder,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        int live_rows,
        int old_head,
        bool is_k,
        int tile_begin,
        int tile_end)
    {
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(W.n));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(W.k >> 5));
        const unsigned mTiles16 = __builtin_amdgcn_readfirstlane((uM + 15u) >> 4);
        const bool is_k_u = (__builtin_amdgcn_readfirstlane(is_k ? 1 : 0) != 0);
        const std::uint32_t kind = __builtin_amdgcn_readfirstlane(
            prefill_universal::codebookContributionKind(W.codebook_id));
        const bool need_sum = (kind != prefill_universal::kKindSingleSym &&
                               kind != prefill_universal::kKindDualSym);
        constexpr std::int32_t ones = 0x01010101;

        #pragma unroll 1
        for (int gtile = static_cast<int>(blockIdx.x); gtile < tile_end; gtile += static_cast<int>(gridDim.x))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned mt = __builtin_amdgcn_readfirstlane(tile % mTiles16);
            const unsigned kv_h = __builtin_amdgcn_readfirstlane(tile / mTiles16);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane(mt * 16u);
            const unsigned colBase = __builtin_amdgcn_readfirstlane(kv_h * 256u);

            float sum[4][4]{};
            #pragma unroll 1
            for (unsigned gb = 0u; gb < kBlocks; ++gb)
            {
                const unsigned t = static_cast<unsigned>(freshTid());
                if (t < 32u)
                {
                    const unsigned ar = t >> 1u;
                    const unsigned ah = t & 1u;
                    const unsigned gm = rowBase + ar;
                    if (gm < uM)
                    {
                        const std::size_t alin = static_cast<std::size_t>(gm) * kBlocks + gb;
                        const int4 av = reinterpret_cast<const int4 *>(a_q8 + alin * 32u)[ah];
                        smem.direct_kv_gen.sA[ar][ah] = av;
                        if (need_sum)
                        {
                            smem.direct_kv_gen.sAsum[ar][ah * 2u + 0u] = rocm_integer_contract::signedDot4(
                                av.y, ones, rocm_integer_contract::signedDot4(av.x, ones, 0));
                            smem.direct_kv_gen.sAsum[ar][ah * 2u + 1u] = rocm_integer_contract::signedDot4(
                                av.w, ones, rocm_integer_contract::signedDot4(av.z, ones, 0));
                        }
                        if (ah == 0u) smem.direct_kv_gen.sAs[ar] = a_scales[alin];
                    }
                    else
                    {
                        smem.direct_kv_gen.sA[ar][ah] = make_int4(0, 0, 0, 0);
                        if (need_sum)
                        {
                            smem.direct_kv_gen.sAsum[ar][ah * 2u + 0u] = 0;
                            smem.direct_kv_gen.sAsum[ar][ah * 2u + 1u] = 0;
                        }
                        if (ah == 0u) smem.direct_kv_gen.sAs[ar] = 0.0f;
                    }
                }
                {
                    const prefill_universal::UniversalDecodedBlock blk =
                        prefill_universal::decodeUniversalWeightBlock(decoder, W, gb, colBase + t, nCols);
                    smem.direct_kv_gen.sWLo[t] = make_int4(blk.w[0], blk.w[1], blk.w[2], blk.w[3]);
                    smem.direct_kv_gen.sWHi[t] = make_int4(blk.w[4], blk.w[5], blk.w[6], blk.w[7]);
                    smem.direct_kv_gen.sWsLo[t] = blk.s_lo;
                    if (kind >= prefill_universal::kKindDualSym) smem.direct_kv_gen.sWsHi[t] = blk.s_hi;
                    if (kind == prefill_universal::kKindSingleAsym || kind == prefill_universal::kKindDualAsym)
                        smem.direct_kv_gen.sWmLo[t] = blk.m_lo;
                    if (kind == prefill_universal::kKindDualAsym) smem.direct_kv_gen.sWmHi[t] = blk.m_hi;
                    if (kind == prefill_universal::kKindIQ1M) smem.direct_kv_gen.sWf[t] = blk.flags_qh;
                }
                __syncthreads();

                const unsigned tc = static_cast<unsigned>(freshTid());
                const unsigned w = tc >> 6u;
                const unsigned lane = tc & 63u;
                #pragma unroll
                for (unsigned c = 0u; c < 4u; ++c)
                {
                    const unsigned lc = lane * 4u + c;
                    const int4 w0 = smem.direct_kv_gen.sWLo[lc];
                    const int4 w1 = smem.direct_kv_gen.sWHi[lc];
                    const float slo = smem.direct_kv_gen.sWsLo[lc];
                    const float shi = (kind >= prefill_universal::kKindDualSym) ? smem.direct_kv_gen.sWsHi[lc] : 0.0f;
                    const float mlo = (kind == prefill_universal::kKindSingleAsym || kind == prefill_universal::kKindDualAsym)
                        ? smem.direct_kv_gen.sWmLo[lc] : 0.0f;
                    const float mhi = (kind == prefill_universal::kKindDualAsym) ? smem.direct_kv_gen.sWmHi[lc] : 0.0f;
                    const std::uint32_t fqh = (kind == prefill_universal::kKindIQ1M) ? smem.direct_kv_gen.sWf[lc] : 0u;

                    #pragma unroll
                    for (unsigned r = 0u; r < 4u; ++r)
                    {
                        const unsigned rr = w * 4u + r;
                        if (rowBase + rr >= uM) continue;
                        const int4 a0 = smem.direct_kv_gen.sA[rr][0];
                        const int4 a1 = smem.direct_kv_gen.sA[rr][1];
                        const float asc = smem.direct_kv_gen.sAs[rr];
                        std::int32_t dlo = rocm_integer_contract::signedDot4(a0.x, w0.x, 0);
                        dlo = rocm_integer_contract::signedDot4(a0.y, w0.y, dlo);
                        dlo = rocm_integer_contract::signedDot4(a0.z, w0.z, dlo);
                        dlo = rocm_integer_contract::signedDot4(a0.w, w0.w, dlo);
                        std::int32_t dhi = rocm_integer_contract::signedDot4(a1.x, w1.x, 0);
                        dhi = rocm_integer_contract::signedDot4(a1.y, w1.y, dhi);
                        dhi = rocm_integer_contract::signedDot4(a1.z, w1.z, dhi);
                        dhi = rocm_integer_contract::signedDot4(a1.w, w1.w, dhi);
                        float contrib = 0.0f;
                        if (kind == prefill_universal::kKindSingleSym)
                        {
                            contrib = device_native_quantised_contract::singleScaleBlock(dlo + dhi, slo, asc);
                        }
                        else if (kind == prefill_universal::kKindDualSym)
                        {
                            contrib = device_native_quantised_contract::dualScaleBlock(dlo, dhi, slo, shi, asc);
                        }
                        else if (kind == prefill_universal::kKindSingleAsym)
                        {
                            const std::int32_t sa =
                                (smem.direct_kv_gen.sAsum[rr][0] + smem.direct_kv_gen.sAsum[rr][1]) +
                                (smem.direct_kv_gen.sAsum[rr][2] + smem.direct_kv_gen.sAsum[rr][3]);
                            contrib = device_native_quantised_contract::singleScaleBlock(dlo + dhi, slo, asc);
                            contrib = device_native_quantised_contract::accumulate(
                                contrib, device_native_quantised_contract::singleScaleCorrection(sa, mlo, asc));
                        }
                        else if (kind == prefill_universal::kKindDualAsym)
                        {
                            const std::int32_t sg0 = smem.direct_kv_gen.sAsum[rr][0];
                            const std::int32_t sg1 = smem.direct_kv_gen.sAsum[rr][1];
                            const std::int32_t sg2 = smem.direct_kv_gen.sAsum[rr][2];
                            const std::int32_t sg3 = smem.direct_kv_gen.sAsum[rr][3];
                            contrib = device_native_quantised_contract::dualScaleBlock(dlo, dhi, slo, shi, asc);
                            contrib = device_native_quantised_contract::accumulate(
                                contrib, device_native_quantised_contract::dualScaleCorrection(
                                    sg0 + sg1, sg2 + sg3, mlo, mhi, asc));
                        }
                        else
                        {
                            const std::int32_t sg0 = smem.direct_kv_gen.sAsum[rr][0];
                            const std::int32_t sg1 = smem.direct_kv_gen.sAsum[rr][1];
                            const std::int32_t sg2 = smem.direct_kv_gen.sAsum[rr][2];
                            const std::int32_t sg3 = smem.direct_kv_gen.sAsum[rr][3];
                            constexpr float kIQ1MDelta = 0.125f;
                            const std::uint8_t qh0 = static_cast<std::uint8_t>(fqh & 0xFFu);
                            const std::uint8_t qh1 = static_cast<std::uint8_t>((fqh >> 8u) & 0xFFu);
                            const float d0 = (qh0 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
                            const float d1 = (qh0 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
                            const float d2 = (qh1 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
                            const float d3 = (qh1 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
                            contrib = device_native_quantised_contract::dualScaleBlock(dlo, dhi, slo, shi, asc);
                            contrib = device_native_quantised_contract::accumulate(
                                contrib, device_native_quantised_contract::iq1MDeltaCorrection(
                                    sg0, sg1, sg2, sg3, d0, d1, d2, d3, slo, shi, asc));
                        }
                        sum[r][c] = device_fp32_contract::add(sum[r][c], contrib);
                    }
                }
                __syncthreads();
            }

            emitDirectKV16x256Epilogue(inv, smem, sum, rowBase, uM, kv_h, old_head, is_k_u);
            __syncthreads();
        }
    }
#endif

    /**
     * @brief Compute a disjoint Overlay-B byte offset for direct-KV FP32 K/V staging (0 = unavailable).
     *
     * Runs independently in Phase 4 and Phase 5 so zero staging pointers remain live across
     * the Phase 4 indexer/reduce region (preserving S <= 100, PRIV = 0 on gfx906).
     * Reserves the upper bound of active indexer split-K partials first so K/V staging never
     * overlaps either qsa_key or qsa_query partials at any context length (PF595..PF64K+).
     */
    template <bool MayStageKOnly>
    __device__ __forceinline__ std::size_t computeOverlayBKVStageOffset(
        const PrefillQSAPreInvocation &inv, int live_rows) noexcept
    {
        if (!inv.direct_fp16_kv_only) return 0u;
        const bool stage_k_only = MayStageKOnly && !inv.kv_is_q8_1;
        const int prefix = __builtin_amdgcn_readfirstlane(inv.replay_out->prefix_tokens);
        int key_rows = live_rows;
        if (inv.prepool_qsa_keys &&
            inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
            inv.qsa_key.encoding != WeightEncoding::Absent)
        {
            const int p_rem = prefix & 3;
            const int lead = min(live_rows, (4 - p_rem) & 3);
            const int rem = live_rows - lead;
            key_rows = __builtin_amdgcn_readfirstlane(lead + (rem >> 2) + (rem & 3));
        }
        const int k_tiles16 = inv.hidden >> 4;
        const int key_sk_ub = (inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
                               inv.qsa_key.encoding != WeightEncoding::Absent)
            ? selectIndexerSplitK(key_rows, inv.qsa_key.n, k_tiles16) : 0;
        const bool run_qry = (inv.qsa_query.encoding != WeightEncoding::Absent && inv.qsa_query_out != nullptr) &&
            (!inv.qsa_query_ranking_only ||
             (prefix + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
        const int qry_sk_ub = (run_qry && inv.qsa_query.encoding != WeightEncoding::NativeQuantised)
            ? selectIndexerSplitK(live_rows, inv.qsa_query.n, k_tiles16) : 0;
        const int q_rows = inv.terminal_row_only ? 1 : live_rows;
        const std::size_t key_bytes = (key_sk_ub > 1)
            ? static_cast<std::size_t>(key_sk_ub) * static_cast<std::size_t>(key_rows) *
              static_cast<std::size_t>(inv.qsa_key.n) * sizeof(float) : 0u;
        const std::size_t qry_bytes = (qry_sk_ub > 1)
            ? static_cast<std::size_t>(qry_sk_ub) * static_cast<std::size_t>(q_rows) *
              static_cast<std::size_t>(inv.qsa_query.n) * sizeof(float) : 0u;
        const std::size_t idx_res = align64(key_bytes > qry_bytes ? key_bytes : qry_bytes);
        const std::size_t off = static_cast<std::size_t>(inv.scratch_off[kPreOffIdxPartials]) + idx_res;
        const std::size_t k_bytes = align64(static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.wk.n) * sizeof(float));
        const std::size_t v_bytes = stage_k_only ? 0u
            : align64(static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.wv.n) * sizeof(float));
        return (off + k_bytes + v_bytes <= inv.scratch_bytes) ? off : 0u;
    }

    template <bool MayStageKOnly, bool AllowStagedKV = true>
    __device__ __forceinline__ void phase5QKNormRoPEKVAppend(
        const PrefillQSAPreInvocation &inv,
        PrefillQSAShared &smem,
        int live_rows)
    {
        const int tid = freshTid();
        const int prefix = __builtin_amdgcn_readfirstlane(inv.replay_out->prefix_tokens);
        const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
        const int origin = __builtin_amdgcn_readfirstlane(inv.row_params_out[0].ring_row_origin);
        const int old_head = __builtin_amdgcn_readfirstlane((origin + prefix) % cap);
        const int n_q = __builtin_amdgcn_readfirstlane(inv.local_q_heads);
        const int n_kv = __builtin_amdgcn_readfirstlane(inv.local_kv_heads);
        const bool kv_q8_1 = (__builtin_amdgcn_readfirstlane(inv.kv_is_q8_1 ? 1 : 0) != 0);
        const bool stage_k_only = MayStageKOnly && !kv_q8_1;
        const std::size_t kv_stage_off = AllowStagedKV
            ? computeOverlayBKVStageOffset<MayStageKOnly>(inv, live_rows) : 0u;
        const bool staged_kv = (kv_stage_off != 0u);
        const float *const k_stage_ptr = staged_kv
            ? reinterpret_cast<const float *>(static_cast<const std::uint8_t *>(inv.scratch) + kv_stage_off) : nullptr;
        const std::size_t kv_k_bytes = align64(static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.wk.n) * sizeof(float));
        const float *const v_stage_ptr = (staged_kv && !stage_k_only)
            ? reinterpret_cast<const float *>(static_cast<const std::uint8_t *>(inv.scratch) + kv_stage_off + kv_k_bytes) : nullptr;
        const bool direct_kv = (__builtin_amdgcn_readfirstlane(inv.direct_fp16_kv_only ? 1 : 0) != 0) && !staged_kv;
        const bool term_only = (__builtin_amdgcn_readfirstlane(inv.terminal_row_only ? 1 : 0) != 0);
        const int heads_per_row = __builtin_amdgcn_readfirstlane(direct_kv ? n_q : (n_q + n_kv));
        const int total_head_tasks = __builtin_amdgcn_readfirstlane(
            (term_only && direct_kv) ? n_q : (live_rows * heads_per_row));

        if (blockIdx.x == 0u && tid == 0)
        {
            *inv.d_ring_head = (old_head + live_rows) % cap;
            const int next_count = prefix + live_rows;
            *inv.d_cached_tokens = (next_count > cap) ? cap : next_count;
        }

#if defined(__GFX9__)
        // 4 wave64s per CTA -> 1 wave64 per (row, head) of 256 dims = 64 float4s!
        const unsigned wave = static_cast<unsigned>(tid >> 6);
        const unsigned lane = static_cast<unsigned>(tid & 63);
        const int global_wave = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(wave);
        const int wave_stride = static_cast<int>(gridDim.x) * 4;
        const unsigned rotary_dim = static_cast<unsigned>(inv.rotary_dim);
        const unsigned half_lanes = rotary_dim >> 3;
        const unsigned pair_base = ((lane < half_lanes) ? lane : (lane - half_lanes)) * 4u;
        float4 inv_freq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane < 2u * half_lanes)
        {
            const float inv_rdim = 2.0f / static_cast<float>(rotary_dim);
            inv_freq.x = expf(inv.rope_neg_log_theta * (static_cast<float>(pair_base + 0u) * inv_rdim));
            inv_freq.y = expf(inv.rope_neg_log_theta * (static_cast<float>(pair_base + 1u) * inv_rdim));
            inv_freq.z = expf(inv.rope_neg_log_theta * (static_cast<float>(pair_base + 2u) * inv_rdim));
            inv_freq.w = expf(inv.rope_neg_log_theta * (static_cast<float>(pair_base + 3u) * inv_rdim));
        }

        #pragma unroll 1
        for (int ht = global_wave; ht < total_head_tasks; ht += wave_stride)
        {
            const int row = (term_only && direct_kv) ? (live_rows - 1) : (ht / heads_per_row);
            const int h = (term_only && direct_kv) ? ht : (ht - row * heads_per_row);
            if (term_only && !direct_kv && h < n_q && row != (live_rows - 1)) continue;
            const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
            if (h < n_q)
            {
                auto *q4 = reinterpret_cast<float4 *>(
                    inv.Q + (static_cast<std::size_t>(row) * n_q + h) * kHeadDim);
                q4[lane] = wave64NormAndRoPE256(
                    q4[lane], inv.q_norm_gamma, inv.qk_norm_eps,
                    true, pos, rotary_dim, inv_freq, lane);
            }
            else
            {
                const int kv_h = h - n_q;
                const std::size_t kv_off = (static_cast<std::size_t>(row) * n_kv + kv_h) * kHeadDim;
                const auto *k4_in = reinterpret_cast<const float4 *>((staged_kv ? k_stage_ptr : inv.K) + kv_off);
                const float4 kv = wave64NormAndRoPE256(
                    k4_in[lane], inv.k_norm_gamma, inv.qk_norm_eps,
                    !inv.skip_k_rope, pos, rotary_dim, inv_freq, lane);
                if (!staged_kv)
                    reinterpret_cast<float4 *>(inv.K + kv_off)[lane] = kv;

                const int ring_slot = (old_head + row) % cap;
                const std::size_t byte_off =
                    static_cast<std::size_t>(ring_slot) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                if (!kv_q8_1)
                {
                    using f16x4 = _Float16 __attribute__((ext_vector_type(4)));
                    const f16x4 kh{
                        static_cast<_Float16>(kv.x), static_cast<_Float16>(kv.y),
                        static_cast<_Float16>(kv.z), static_cast<_Float16>(kv.w)};
                    __builtin_nontemporal_store(
                        kh, reinterpret_cast<f16x4 *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off) + lane);
                    if (!staged_kv || !stage_k_only)
                    {
                        const float4 vv = reinterpret_cast<const float4 *>((staged_kv ? v_stage_ptr : inv.V) + kv_off)[lane];
                        const f16x4 vh{
                            static_cast<_Float16>(vv.x), static_cast<_Float16>(vv.y),
                            static_cast<_Float16>(vv.z), static_cast<_Float16>(vv.w)};
                        __builtin_nontemporal_store(
                            vh, reinterpret_cast<f16x4 *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off) + lane);
                    }
                }
                else
                {
                    // Stage wave-private K float4 into free PrefillQSAShared smem (4 KB, 0 barriers)
                    // so LLVM never allocates a 16-byte private stack slot across the K/V Q8_1 store loop.
                    auto *sKV = reinterpret_cast<float4 *>(&smem);
                    sKV[wave * 64u + lane] = kv;
                    const int n_passes = (!staged_kv || !stage_k_only) ? 2 : 1;
                    #pragma unroll 1
                    for (int kv_sel = 0; kv_sel < n_passes; ++kv_sel)
                    {
                        const float4 cur_v = (kv_sel == 0)
                            ? sKV[wave * 64u + lane]
                            : reinterpret_cast<const float4 *>((staged_kv ? v_stage_ptr : inv.V) + kv_off)[lane];
                        unsigned char *dst = static_cast<unsigned char *>(
                            (kv_sel == 0) ? inv.kv_keys_data : inv.kv_values_data) + byte_off;
                        const auto basis = (kv_sel == 0) ? inv.kv_k_hadamard_basis : inv.kv_v_hadamard_basis;
                        const int rdim = (kv_sel == 0) ? static_cast<int>(rotary_dim) : 0;
                        storeHead256ToKVBankWave64(cur_v, lane, dst, true, basis, rdim);
                    }
                }
            }
        }
#else
        // RDNA wave32 fallback: 1 CTA per (row, head) with 256 threads (1 float per thread)
        __shared__ float sBuf[256];
        for (int ht = static_cast<int>(blockIdx.x); ht < total_head_tasks; ht += static_cast<int>(gridDim.x))
        {
            const int row = (term_only && direct_kv) ? (live_rows - 1) : (ht / heads_per_row);
            const int h = (term_only && direct_kv) ? ht : (ht - row * heads_per_row);
            if (term_only && !direct_kv && h < n_q && row != (live_rows - 1)) continue;
            const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
            const bool is_q = (h < n_q);
            const int kv_h = h - n_q;
            const std::size_t kv_off = (static_cast<std::size_t>(row) * n_kv + kv_h) * kHeadDim;
            const float *src_in = is_q
                ? (inv.Q + (static_cast<std::size_t>(row) * n_q + h) * kHeadDim)
                : ((staged_kv ? k_stage_ptr : inv.K) + kv_off);
            float val = src_in[tid];
            const float *gamma = is_q ? inv.q_norm_gamma : inv.k_norm_gamma;
            if (gamma)
            {
                sBuf[tid] = val * val;
                __syncthreads();
                for (int s = 128; s > 0; s >>= 1) { if (tid < s) sBuf[tid] += sBuf[tid + s]; __syncthreads(); }
                const float inv_rms = rsqrtf(sBuf[0] * (1.0f / 256.0f) + inv.qk_norm_eps);
                val = val * inv_rms * gamma[tid];
            }
            const bool do_rope = is_q || !inv.skip_k_rope;
            if (do_rope)
            {
                sBuf[tid] = val;
                __syncthreads();
                const int half_r = inv.rotary_dim >> 1;
                if (tid < inv.rotary_dim)
                {
                    const bool is_low = (tid < half_r);
                    const int pair = is_low ? tid : (tid - half_r);
                    const float partner = sBuf[is_low ? (tid + half_r) : (tid - half_r)];
                    const float angle = static_cast<float>(pos) * expf(inv.rope_neg_log_theta * (2.0f * pair) / static_cast<float>(inv.rotary_dim));
                    const float cv = __cosf(angle), sv = __sinf(angle);
                    val = is_low ? (val * cv - partner * sv) : (partner * sv + val * cv);
                }
                __syncthreads();
            }
            if (is_q)
                inv.Q[(static_cast<std::size_t>(row) * n_q + h) * kHeadDim + tid] = val;
            else
            {
                if (!staged_kv) inv.K[kv_off + tid] = val;
                const int ring_slot = (old_head + row) % cap;
                const std::size_t byte_off =
                    static_cast<std::size_t>(ring_slot) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                const int n_passes = (!staged_kv || !stage_k_only) ? 2 : 1;
                #pragma unroll 1
                for (int kv_sel = 0; kv_sel < n_passes; ++kv_sel)
                {
                    const float cur_v = (kv_sel == 0)
                        ? val
                        : (staged_kv ? v_stage_ptr : inv.V)[kv_off + tid];
                    unsigned char *dst = static_cast<unsigned char *>(
                        (kv_sel == 0) ? inv.kv_keys_data : inv.kv_values_data) + byte_off;
                    if (kv_q8_1)
                    {
                        const auto basis = (kv_sel == 0) ? inv.kv_k_hadamard_basis : inv.kv_v_hadamard_basis;
                        const int rdim = (kv_sel == 0) ? inv.rotary_dim : 0;
                        if (__builtin_amdgcn_wavefrontsize() == 64)
                        {
                            sBuf[tid] = cur_v;
                            __syncthreads();
                            if (tid < 64)
                            {
                                storeHead256ToKVBankWave64(
                                    reinterpret_cast<const float4 *>(sBuf)[tid], static_cast<unsigned>(tid),
                                    dst, true, basis, rdim);
                            }
                            __syncthreads();
                        }
                        else
                        {
                            const float rot_v = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                                cur_v, sBuf, tid, 256, basis, rdim);
                            llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(
                                rot_v, reinterpret_cast<Q8_1Block *>(dst) + (tid >> 5), tid & 31);
                        }
                    }
                    else
                    {
                        reinterpret_cast<_Float16 *>(dst)[tid] = static_cast<_Float16>(cur_v);
                    }
                }
            }
        }
#endif
    }


    // =========================================================================
    // Complete Persistent Cooperative QSA Pre-Attention Prefill Megakernel
    // =========================================================================
    template <detail::QSAKernelMode Mode, bool ShortChunk, bool SkipHC = false>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, (Mode == detail::QSAKernelMode::General) ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, (Mode == detail::QSAKernelMode::General) ? 1 : 2)
#endif
    void rocmRetainedPrefillQSAPreKernel(PrefillQSAPreInvocation inv)
    {
        constexpr bool GeneralCodebooks = (Mode == detail::QSAKernelMode::General);
        __shared__ PrefillQSAShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0) return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        // Phase 0: Replay + row_params_out publication (uses pre-append KV cursor/count!)
        phase0PrepareReplay(inv, live_rows);

        constexpr unsigned kMixedPadBlocks = (!ShortChunk && Mode != detail::QSAKernelMode::General) ? 2u : 0u;
        if constexpr (SkipHC)
        {
            auto *skip_scratch = static_cast<std::uint8_t *>(inv.scratch);
            phaseSkipHCPrefixQuantizeMixed(inv, live_rows,
                reinterpret_cast<int8_t *>(skip_scratch + inv.scratch_off[kPreOffMixedQ8]),
                reinterpret_cast<float *>(skip_scratch + inv.scratch_off[kPreOffMixedScales]),
                kMixedPadBlocks * 32u);
        }
        else
        {
        auto *inj_partials = reinterpret_cast<float *>(sp(kPreOffInjPartials));
        auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
        const bool skip_norm_fp32_store = (!GeneralCodebooks) &&
            (inv.injection.encoding == WeightEncoding::Absent || inv.injection.encoding == WeightEncoding::FP32);

        // Phase 1: Previous HC write (optional) + BranchRMSNorm + SingleQ8(norm) + FP32 injection partials
        const bool pad_norm_q8 = (!GeneralCodebooks && !ShortChunk &&
            __builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_down.quantised.codebook_id)) == 19);
        const unsigned norm_pad_blocks = pad_norm_q8 ? 2u : 0u;
        phase1HCWriteNormQ8Inj<ShortChunk, !GeneralCodebooks>(inv, smem, live_rows,
            reinterpret_cast<int8_t *>(sp(kPreOffNormQ8)),
            reinterpret_cast<float *>(sp(kPreOffNormScales)),
            inj_partials, inv_rms_buf, skip_norm_fp32_store, norm_pad_blocks * 32u);
        prefillGridSync<0u>(inv.scratch);

        // Phase 1b: Injection completion
        if (inv.injection.encoding == WeightEncoding::FP32 && inv.injection_out)
        {
            phase1bReduceInject(inv, inj_partials, live_rows);
        }
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
        else if constexpr (GeneralCodebooks)
        {
            if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out)
            {
                QSADecoder decoder = makeQSADecoder(inv.iq_tables);
                phaseGeneralQuantisedGemm<false>(smem, decoder,
                    reinterpret_cast<const int8_t *>(sp(kPreOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kPreOffNormScales)),
                    inv.injection.quantised, inv.injection_out, nullptr,
                    live_rows, 4, inv.hidden * 4, 1, inv.row_capacity);
                prefillGridSync<1u>(inv.scratch);
            }
            else if (inv.injection.encoding != WeightEncoding::Absent && inv.injection_out)
            {
                phaseFloatingGemm64x64(smem, inv.normalized_out, inv.injection, inv.injection_out,
                    live_rows, 4, inv.hidden * 4, 1, inv.row_capacity);
                prefillGridSync<1u>(inv.scratch);
            }
        }
#endif

        // Phase 2: HC Down
        const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
        {
            auto *norm_q8 = reinterpret_cast<const int8_t *>(sp(kPreOffNormQ8));
            auto *norm_scales = reinterpret_cast<const float *>(sp(kPreOffNormScales));
            auto *down_partials = reinterpret_cast<float *>(sp(kPreOffDownPartials));
            if constexpr (!GeneralCodebooks)
            {
                const int tiles = q8MTiles<ShortChunk>(live_rows) * ((inv.low_rank + 63) >> 6) * sk_down;
                const int norm_bpr_stride = ((inv.hidden * 4) >> 5) + static_cast<int>(norm_pad_blocks);
                phaseFastDenseGemmDispatch<false, Mode, ShortChunk>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                    down_partials, nullptr, live_rows, inv.low_rank, inv.hidden * 4, sk_down, 0, tiles, live_rows, norm_bpr_stride);
            }
            else
            {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
                const int cb = inv.hc_down.quantised.codebook_id;
                if (cb == 19)
                {
                    const int tiles = q8MTiles<ShortChunk>(live_rows) * ((inv.low_rank + 63) >> 6) * sk_down;
                    phaseFastDenseGemmDispatch<false, Mode, ShortChunk>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, nullptr, live_rows, inv.low_rank, inv.hidden * 4, sk_down, 0, tiles, live_rows);
                }
                else
                {
                    QSADecoder decoder = makeQSADecoder(inv.iq_tables);
                    phaseGeneralQuantisedGemm<false>(smem, decoder, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, nullptr, live_rows, inv.low_rank, inv.hidden * 4, sk_down, live_rows);
                }
#endif
            }
        }
        prefillGridSync<2u>(inv.scratch);

        // Phase 2b: HC Down Split-K Reduce + /4-SiLU + Two-Term Q8 Publication
        phase2bDownReducePublish(inv, reinterpret_cast<const float *>(sp(kPreOffDownPartials)), live_rows, sk_down,
            reinterpret_cast<int8_t *>(sp(kPreOffDownP)), reinterpret_cast<float *>(sp(kPreOffDownPs)),
            reinterpret_cast<int8_t *>(sp(kPreOffDownR)), reinterpret_cast<float *>(sp(kPreOffDownRs)));
        prefillGridSync<3u>(inv.scratch);

        // Phase 3: Fused HC Up Two-Term + ResidualRead + SingleQ8(mixed)
        {
            QSADecoder decoder = makeQSADecoder(inv.iq_tables);
            const bool fused_done = phase3FusedHCUpReadQ8<GeneralCodebooks, ShortChunk,
                ShortChunk && (Mode == detail::QSAKernelMode::Q8Only)>(inv, smem, decoder, live_rows,
                reinterpret_cast<const int8_t *>(sp(kPreOffDownP)), reinterpret_cast<const float *>(sp(kPreOffDownPs)),
                reinterpret_cast<const int8_t *>(sp(kPreOffDownR)), reinterpret_cast<const float *>(sp(kPreOffDownRs)),
                inv_rms_buf,
                reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                reinterpret_cast<float *>(sp(kPreOffMixedScales)),
                kMixedPadBlocks * 32u);
            if (!fused_done)
            {
                prefillGridSync<4u>(inv.scratch);
                phase3bResidualReadQ8(inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kPreOffMixedScales)),
                    kMixedPadBlocks * 32u);
            }
        }
        }
        if constexpr (!ShortChunk && Mode != detail::QSAKernelMode::General)
            resetDynTileCounter<0u>(inv.scratch, gridDim.x);
        prefillGridSync<5u>(inv.scratch);

        // Phase 4: Barrier-free Wq (split Q/fa_gate) + Wk + Wv + qsa_key + optional qsa_query
        {
            auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kPreOffMixedQ8));
            auto *mixed_scales = reinterpret_cast<const float *>(sp(kPreOffMixedScales));
            const int mixed_bpr_stride = (inv.hidden >> 5) + static_cast<int>(kMixedPadBlocks);
            const int mTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
            const bool term_only = (__builtin_amdgcn_readfirstlane(inv.terminal_row_only ? 1 : 0) != 0);
            const int last_r = __builtin_amdgcn_readfirstlane(live_rows - 1);
            const int q_rows = term_only ? 1 : live_rows;
            const int q_mTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(q_rows));
            const int q_row_cap = term_only ? 1 : inv.row_capacity;
            const int8_t *q_mixed_q8 = mixed_q8 + (term_only ? static_cast<std::size_t>(last_r) * (static_cast<std::size_t>(mixed_bpr_stride) * 32u) : 0u);
            const float *q_mixed_scales = mixed_scales + (term_only ? static_cast<std::size_t>(last_r) * static_cast<std::size_t>(mixed_bpr_stride) : 0u);
            float *q_dst = inv.Q + (term_only ? static_cast<std::size_t>(last_r) * (inv.wq.n >> 1) : 0u);
            float *gate_dst = inv.fa_gate + (term_only ? static_cast<std::size_t>(last_r) * (inv.wq.n >> 1) : 0u);
            auto computeDirectKvOldHead = [&]() __attribute__((always_inline)) -> int {
                const int kv_prefix = __builtin_amdgcn_readfirstlane(inv.replay_out->prefix_tokens);
                const int kv_cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
                const int kv_origin = __builtin_amdgcn_readfirstlane(inv.row_params_out[0].ring_row_origin);
                return __builtin_amdgcn_readfirstlane((kv_origin + kv_prefix) % kv_cap);
            };
            int qkv_tiles = 0;
            constexpr bool kMayStageKOnly = (Mode == detail::QSAKernelMode::Q8Only);
            const std::size_t kv_stage_off = (!GeneralCodebooks)
                ? computeOverlayBKVStageOffset<kMayStageKOnly>(inv, live_rows) : 0u;
            const bool use_staged_kv = (kv_stage_off != 0u);
            const std::size_t kv_k_bytes = align64(static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.wk.n) * sizeof(float));
            float *const k_stage_ptr = use_staged_kv
                ? reinterpret_cast<float *>(static_cast<std::uint8_t *>(inv.scratch) + kv_stage_off) : nullptr;
            float *const v_stage_ptr = (use_staged_kv && (!kMayStageKOnly || inv.kv_is_q8_1))
                ? reinterpret_cast<float *>(static_cast<std::uint8_t *>(inv.scratch) + kv_stage_off + kv_k_bytes) : nullptr;
            const bool run_direct_kv_16x256 = inv.direct_fp16_kv_only && !use_staged_kv;

            int p4_tile = static_cast<int>(blockIdx.x);
            void *p4_dyn_s = nullptr;
            int *p4_carry_p = nullptr;
            if constexpr (!ShortChunk && !GeneralCodebooks)
            {
                p4_dyn_s = inv.scratch;
                p4_carry_p = &p4_tile;
            }
            if constexpr (Mode == detail::QSAKernelMode::Q8Only)
            {
                const int q_tiles = q_mTiles * ((inv.wq.n + 63) >> 6);
                const int k_tiles = mTiles * ((inv.wk.n + 63) >> 6);
                const int v_tiles = mTiles * ((inv.wv.n + 63) >> 6);
                phaseQ8GemmDispatch<true, ShortChunk, false, true>(smem, q_mixed_q8, q_mixed_scales, inv.wq.quantised,
                    q_dst, gate_dst, q_rows, inv.wq.n, inv.hidden, 1, 0, q_tiles, q_row_cap, nullptr, 0,
                    mixed_bpr_stride, p4_dyn_s, 0u, p4_carry_p);
                if (use_staged_kv || run_direct_kv_16x256)
                {
                    const int kv_old_head = computeDirectKvOldHead();
                    int kv_cur = q_tiles;
                    if (use_staged_kv)
                    {
                        const int k_tiles_eff = ShortChunk ? (((live_rows + 63) >> 6) * ((inv.wk.n + 63) >> 6)) : k_tiles;
                        const int v_tiles_eff = ShortChunk ? (((live_rows + 63) >> 6) * ((inv.wv.n + 63) >> 6)) : v_tiles;
                        const int n_staged = inv.kv_is_q8_1 ? 2 : 1;
                        #pragma unroll 1
                        for (int spass = 0; spass < n_staged; ++spass)
                        {
                            DeviceNativeQuantisedMatrixDesc w_desc{};
                            w_desc.payload = (spass == 0) ? inv.wk.quantised.payload : inv.wv.quantised.payload;
                            w_desc.scales = (spass == 0) ? inv.wk.quantised.scales : inv.wv.quantised.scales;
                            const int wn = (spass == 0) ? inv.wk.n : inv.wv.n;
                            float *dst = (spass == 0) ? k_stage_ptr : v_stage_ptr;
                            const int pt = (spass == 0) ? k_tiles_eff : v_tiles_eff;
                            phaseQ8GemmDispatch<false, false>(smem, mixed_q8, mixed_scales, w_desc,
                                dst, nullptr, live_rows, wn, inv.hidden, 1, kv_cur, kv_cur + pt,
                                live_rows, nullptr, 0, mixed_bpr_stride, p4_dyn_s, 0u, p4_carry_p);
                            kv_cur += pt;
                        }
                    }
                    else
                    {
                        const int kv_direct_tiles = __builtin_amdgcn_readfirstlane(((live_rows + 15) >> 4) * inv.local_kv_heads);
                        const int n_direct = inv.kv_is_q8_1 ? 2 : 1;
                        #pragma unroll 1
                        for (int dpass = 0; dpass < n_direct; ++dpass)
                        {
                            const auto &op = (dpass == 0) ? inv.wk : inv.wv;
                            phaseDirectKV16x256<19>(inv, smem, mixed_q8, mixed_scales, op.quantised,
                                live_rows, kv_old_head, dpass == 0, kv_cur, kv_cur + kv_direct_tiles, mixed_bpr_stride,
                                p4_dyn_s, 0u, p4_carry_p);
                            kv_cur += kv_direct_tiles;
                        }
                    }
                    if (!inv.kv_is_q8_1)
                    {
                        phaseQ8GemmDispatch<false, ShortChunk, true>(smem, mixed_q8, mixed_scales, inv.wv.quantised,
                            nullptr, nullptr, live_rows, inv.wv.n, inv.hidden, 1,
                            kv_cur, kv_cur + v_tiles,
                            inv.row_capacity, &inv, kv_old_head, mixed_bpr_stride,
                            p4_dyn_s, 0u, p4_carry_p);
                        kv_cur += v_tiles;
                    }
                    qkv_tiles = kv_cur;
                }
                else
                {
                    int kv_cur = q_tiles;
                    #pragma unroll 1
                    for (int kv_pass = 0; kv_pass < 2; ++kv_pass)
                    {
                        const auto &op = (kv_pass == 0) ? inv.wk : inv.wv;
                        float *dst = (kv_pass == 0) ? inv.K : inv.V;
                        const int pt = (kv_pass == 0) ? k_tiles : v_tiles;
                        phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, op.quantised,
                            dst, nullptr, live_rows, op.n, inv.hidden, 1, kv_cur, kv_cur + pt,
                            inv.row_capacity, nullptr, 0, mixed_bpr_stride, p4_dyn_s, 0u, p4_carry_p);
                        kv_cur += pt;
                    }
                    qkv_tiles = kv_cur;
                }
            }
            else if constexpr (Mode == detail::QSAKernelMode::Q6Fast)
            {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
                // Single rolled Q6_K loop (Wq split-Q/gate, plus staged Wk/Wv): keep tile bounds inside
                // the LongChunk loop to minimize live SGPRs across phaseQSAQ6KGemm64x64Dyn -> PRIV=0!
                if constexpr (ShortChunk)
                {
                    const int qt = q_mTiles * ((inv.wq.n + 63) >> 6);
                    prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                        &smem, q_mixed_q8, q_mixed_scales, inv.wq.quantised,
                        q_dst, gate_dst, q_rows, inv.wq.n, inv.hidden, 1, 0, qt, q_row_cap);
                    if (!run_direct_kv_16x256)
                    {
                        const int mT64 = __builtin_amdgcn_readfirstlane((live_rows + 63) >> 6);
                        const int kt = mT64 * ((inv.wk.n + 63) >> 6);
                        const int vt = mT64 * ((inv.wv.n + 63) >> 6);
                        #pragma unroll 1
                        for (int pi = 1; pi < 3; ++pi)
                        {
                            const auto &op = (pi == 1) ? inv.wk : inv.wv;
                            float *dst = (pi == 1) ? (use_staged_kv ? k_stage_ptr : inv.K) : (use_staged_kv ? v_stage_ptr : inv.V);
                            const int rcap = use_staged_kv ? live_rows : inv.row_capacity;
                            const int tb = (pi == 1) ? qt : (qt + kt);
                            const int te = (pi == 1) ? (qt + kt) : (qt + kt + vt);
                            phaseQSAQ6KGemm64x64Dyn<false>(
                                &smem, mixed_q8, mixed_scales, op.quantised,
                                dst, nullptr, live_rows, op.n, inv.hidden, 1, tb, te, rcap,
                                -1, -1, nullptr, 0u, nullptr, mixed_bpr_stride, false);
                        }
                    }
                }
                else
                {
                    #pragma unroll 1
                    for (int pi = 0; pi < 3; ++pi)
                    {
                        if (run_direct_kv_16x256 && pi > 0) break;
                        const int qt = q_mTiles * ((inv.wq.n + 63) >> 6);
                        const int kt = mTiles * ((inv.wk.n + 63) >> 6);
                        const int vt = mTiles * ((inv.wv.n + 63) >> 6);
                        const auto &op = (pi == 0) ? inv.wq : ((pi == 1) ? inv.wk : inv.wv);
                        const int8_t *a_p = (pi == 0) ? q_mixed_q8 : mixed_q8;
                        const float *a_s = (pi == 0) ? q_mixed_scales : mixed_scales;
                        float *dst = (pi == 0) ? q_dst : ((pi == 1) ? (use_staged_kv ? k_stage_ptr : inv.K) : (use_staged_kv ? v_stage_ptr : inv.V));
                        float *gate = (pi == 0) ? gate_dst : nullptr;
                        const int mr = (pi == 0) ? q_rows : live_rows;
                        const int rcap = (pi == 0) ? q_row_cap : (use_staged_kv ? live_rows : inv.row_capacity);
                        const int tb = (pi == 0) ? 0 : ((pi == 1) ? qt : (qt + kt));
                        const int te = (pi == 0) ? qt : ((pi == 1) ? (qt + kt) : (qt + kt + vt));
                        phaseQSAQ6KGemm64x64Dyn<false>(
                            &smem, a_p, a_s, op.quantised,
                            dst, gate, mr, op.n, inv.hidden, 1, tb, te, rcap,
                            -1, -1, inv.scratch, 0u, &p4_tile, mixed_bpr_stride, pi == 0);
                    }
                }
                const int q_tiles = q_mTiles * ((inv.wq.n + 63) >> 6);
                if (run_direct_kv_16x256)
                {
                    const int kv_old_head = computeDirectKvOldHead();
                    const int kv_direct_tiles = __builtin_amdgcn_readfirstlane(((live_rows + 15) >> 4) * inv.local_kv_heads);
                    #pragma unroll 1
                    for (int kv_pass = 0; kv_pass < 2; ++kv_pass)
                    {
                        const auto &op = (kv_pass == 0) ? inv.wk : inv.wv;
                        const int tb = q_tiles + kv_pass * kv_direct_tiles;
                        phaseDirectKV16x256<8>(inv, smem, mixed_q8, mixed_scales, op.quantised,
                            live_rows, kv_old_head, kv_pass == 0, tb, tb + kv_direct_tiles, mixed_bpr_stride,
                            p4_dyn_s, 0u, p4_carry_p);
                    }
                    qkv_tiles = q_tiles + 2 * kv_direct_tiles;
                }
                else
                {
                    const int kv_mT = ShortChunk ? __builtin_amdgcn_readfirstlane((live_rows + 63) >> 6) : mTiles;
                    qkv_tiles = q_tiles + kv_mT * (((inv.wk.n + 63) >> 6) + ((inv.wv.n + 63) >> 6));
                }
#endif
            }
            else if constexpr (Mode == detail::QSAKernelMode::Q5Fast || Mode == detail::QSAKernelMode::Q4Fast)
            {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
                constexpr int kCB = (Mode == detail::QSAKernelMode::Q5Fast) ? 7 : 5;
                if constexpr (ShortChunk)
                {
                    const int qt = q_mTiles * ((inv.wq.n + 63) >> 6);
                    prefill_fast_dense::phaseFastDenseGemm32x64K2<kCB, false>(
                        &smem, q_mixed_q8, q_mixed_scales, inv.wq.quantised,
                        q_dst, gate_dst, q_rows, inv.wq.n, inv.hidden, 1, 0, qt, q_row_cap);
                    if (!run_direct_kv_16x256)
                    {
                        const int mT64 = __builtin_amdgcn_readfirstlane((live_rows + 63) >> 6);
                        const int kt = mT64 * ((inv.wk.n + 63) >> 6);
                        const int vt = mT64 * ((inv.wv.n + 63) >> 6);
                        #pragma unroll 1
                        for (int pi = 1; pi < 3; ++pi)
                        {
                            const auto &op = (pi == 1) ? inv.wk : inv.wv;
                            float *dst = (pi == 1) ? (use_staged_kv ? k_stage_ptr : inv.K) : (use_staged_kv ? v_stage_ptr : inv.V);
                            const int rcap = use_staged_kv ? live_rows : inv.row_capacity;
                            const int tb = (pi == 1) ? qt : (qt + kt);
                            const int te = (pi == 1) ? (qt + kt) : (qt + kt + vt);
                            phaseQSAFastDenseGemm64x64Dyn<kCB, false>(
                                &smem, mixed_q8, mixed_scales, op.quantised,
                                dst, nullptr, live_rows, op.n, inv.hidden, 1, tb, te, rcap,
                                nullptr, 0u, nullptr, mixed_bpr_stride, false);
                        }
                    }
                }
                else
                {
                    #pragma unroll 1
                    for (int pi = 0; pi < 3; ++pi)
                    {
                        if (run_direct_kv_16x256 && pi > 0) break;
                        const int qt = q_mTiles * ((inv.wq.n + 63) >> 6);
                        const int kt = mTiles * ((inv.wk.n + 63) >> 6);
                        const int vt = mTiles * ((inv.wv.n + 63) >> 6);
                        const auto &op = (pi == 0) ? inv.wq : ((pi == 1) ? inv.wk : inv.wv);
                        const int8_t *a_p = (pi == 0) ? q_mixed_q8 : mixed_q8;
                        const float *a_s = (pi == 0) ? q_mixed_scales : mixed_scales;
                        float *dst = (pi == 0) ? q_dst : ((pi == 1) ? (use_staged_kv ? k_stage_ptr : inv.K) : (use_staged_kv ? v_stage_ptr : inv.V));
                        float *gate = (pi == 0) ? gate_dst : nullptr;
                        const int mr = (pi == 0) ? q_rows : live_rows;
                        const int rcap = (pi == 0) ? q_row_cap : (use_staged_kv ? live_rows : inv.row_capacity);
                        const int tb = (pi == 0) ? 0 : ((pi == 1) ? qt : (qt + kt));
                        const int te = (pi == 0) ? qt : ((pi == 1) ? (qt + kt) : (qt + kt + vt));
                        phaseQSAFastDenseGemm64x64Dyn<kCB, false>(
                            &smem, a_p, a_s, op.quantised,
                            dst, gate, mr, op.n, inv.hidden, 1, tb, te, rcap,
                            inv.scratch, 0u, &p4_tile, mixed_bpr_stride, pi == 0);
                    }
                }
                const int q_tiles = q_mTiles * ((inv.wq.n + 63) >> 6);
                if (run_direct_kv_16x256)
                {
                    const int kv_old_head = computeDirectKvOldHead();
                    const int kv_direct_tiles = __builtin_amdgcn_readfirstlane(((live_rows + 15) >> 4) * inv.local_kv_heads);
                    #pragma unroll 1
                    for (int kv_pass = 0; kv_pass < 2; ++kv_pass)
                    {
                        const auto &op = (kv_pass == 0) ? inv.wk : inv.wv;
                        const int tb = q_tiles + kv_pass * kv_direct_tiles;
                        phaseDirectKV16x256<kCB>(inv, smem, mixed_q8, mixed_scales, op.quantised,
                            live_rows, kv_old_head, kv_pass == 0, tb, tb + kv_direct_tiles, mixed_bpr_stride,
                            p4_dyn_s, 0u, p4_carry_p);
                    }
                    qkv_tiles = q_tiles + 2 * kv_direct_tiles;
                }
                else
                {
                    const int kv_mT = ShortChunk ? __builtin_amdgcn_readfirstlane((live_rows + 63) >> 6) : mTiles;
                    qkv_tiles = q_tiles + kv_mT * (((inv.wk.n + 63) >> 6) + ((inv.wv.n + 63) >> 6));
                }
#endif
            }
            else
            {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
                const int q_tiles = q_mTiles * ((inv.wq.n + 63) >> 6);
                const int k_tiles = mTiles * ((inv.wk.n + 63) >> 6);
                const int v_tiles = mTiles * ((inv.wv.n + 63) >> 6);
                QSADecoder decoder = makeQSADecoder(inv.iq_tables);
                int qkv_cur = 0;
                const int cb_q = inv.wq.quantised.codebook_id;
                if (cb_q == 19)
                {
                    phaseFastDenseGemmDispatch<true, Mode, ShortChunk>(smem, q_mixed_q8, q_mixed_scales, inv.wq.quantised,
                        q_dst, gate_dst, q_rows, inv.wq.n, inv.hidden, 1, 0, q_tiles, q_row_cap);
                    qkv_cur += q_tiles;
                }
                else
                {
                    const int gt = prefill_universal::universalDenseTileCount(q_rows, inv.wq.n, 1);
                    phaseGeneralQuantisedGemm<true>(smem, decoder, q_mixed_q8, q_mixed_scales, inv.wq.quantised,
                        q_dst, gate_dst, q_rows, inv.wq.n, inv.hidden, 1, q_row_cap, qkv_cur);
                    qkv_cur += gt;
                }

                if (inv.direct_fp16_kv_only)
                {
                    const int kv_old_head = computeDirectKvOldHead();
                    const int kv_direct_tiles = __builtin_amdgcn_readfirstlane(((live_rows + 15) >> 4) * inv.local_kv_heads);
                    #pragma unroll 1
                    for (int kv_pass = 0; kv_pass < 2; ++kv_pass)
                    {
                        const auto &op = (kv_pass == 0) ? inv.wk : inv.wv;
                        phaseDirectKVGeneral16x256(inv, smem, decoder, mixed_q8, mixed_scales, op.quantised,
                            live_rows, kv_old_head, kv_pass == 0, qkv_cur, qkv_cur + kv_direct_tiles);
                        qkv_cur += kv_direct_tiles;
                    }
                    qkv_tiles = qkv_cur;
                }
                else
                {
                    const int cb_k = inv.wk.quantised.codebook_id;
                    if (cb_k == 19)
                    {
                        phaseFastDenseGemmDispatch<false, Mode, ShortChunk>(smem, mixed_q8, mixed_scales, inv.wk.quantised,
                            inv.K, nullptr, live_rows, inv.wk.n, inv.hidden, 1, qkv_cur, qkv_cur + k_tiles, inv.row_capacity);
                        qkv_cur += k_tiles;
                    }
                    else
                    {
                        const int gt = prefill_universal::universalDenseTileCount(live_rows, inv.wk.n, 1);
                        phaseGeneralQuantisedGemm<false>(smem, decoder, mixed_q8, mixed_scales, inv.wk.quantised,
                            inv.K, nullptr, live_rows, inv.wk.n, inv.hidden, 1, inv.row_capacity, qkv_cur);
                        qkv_cur += gt;
                    }

                    const int cb_v = inv.wv.quantised.codebook_id;
                    if (cb_v == 19)
                    {
                        phaseFastDenseGemmDispatch<false, Mode, ShortChunk>(smem, mixed_q8, mixed_scales, inv.wv.quantised,
                            inv.V, nullptr, live_rows, inv.wv.n, inv.hidden, 1, qkv_cur, qkv_cur + v_tiles, inv.row_capacity);
                    }
                    else
                    {
                        phaseGeneralQuantisedGemm<false>(smem, decoder, mixed_q8, mixed_scales, inv.wv.quantised,
                            inv.V, nullptr, live_rows, inv.wv.n, inv.hidden, 1, inv.row_capacity, qkv_cur);
                    }
                    qkv_tiles = q_tiles + k_tiles + v_tiles;
                }
#endif
            }

            // qsa_key_proj [128, H]: pack into Wave-3 / Wave-1 idle CTAs left over by Q+K+V!
            bool qkv_packed = true;
            if constexpr (GeneralCodebooks)
            {
                const int cb_q = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.wq.quantised.codebook_id));
                const int cb_k = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.wk.quantised.codebook_id));
                const int cb_v = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.wv.quantised.codebook_id));
                qkv_packed = (!inv.direct_fp16_kv_only) && ((cb_q == 19) && (cb_k == 19) && (cb_v == 19));
            }
            const int key_tb = qkv_packed ? qkv_tiles : 0;
            const int prefix_tokens = __builtin_amdgcn_readfirstlane(inv.replay_out->prefix_tokens);
            PrepoolRowMap key_prepool{};
            int key_rows = live_rows;
            if (inv.prepool_qsa_keys &&
                inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
                inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                const int p_rem = prefix_tokens & 3;
                const int lead = min(live_rows, (4 - p_rem) & 3);
                const int rem_after_lead = live_rows - lead;
                const int full_blocks = rem_after_lead >> 2;
                const int tail = rem_after_lead & 3;
                key_prepool = {lead, full_blocks, tail, live_rows, true};
                key_rows = __builtin_amdgcn_readfirstlane(lead + full_blocks + tail);
            }
            int key_sk = 1;
            if (inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
                inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                const bool key_fdot2_fast = ((inv.qsa_key.encoding == WeightEncoding::FP16 || inv.qsa_key.encoding == WeightEncoding::BF16) && (inv.hidden & 31) == 0);
                const int k_tiles_key = key_fdot2_fast ? (inv.hidden / 32) : (inv.hidden / 16);
                key_sk = selectIndexerSplitK(key_rows, inv.qsa_key.n, k_tiles_key);
                if (qkv_packed && key_fdot2_fast)
                {
                    const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
                    // Preserve exact full-row key_sk partition count under terminal_row_only so
                    // qsa_key_out stays 100% bit-identical to full-row prefill!
                    const int full_qkv_tiles = qkv_tiles + (mTiles - q_mTiles) * ((inv.wq.n + 63) >> 6);
                    const int rem = full_qkv_tiles % gdim;
                    const int idle_ctas = (rem > 0) ? (gdim - rem) : 0;
                    const int base_tiles = ((key_rows + 63) >> 6) * ((inv.qsa_key.n + 63) >> 6);
                    if (base_tiles > 0 && idle_ctas >= base_tiles * 4)
                    {
                        const int fit_sk = idle_ctas / base_tiles;
                        if (fit_sk < key_sk) key_sk = fit_sk;
                    }
                }
            }
            if (inv.qsa_key.encoding == WeightEncoding::NativeQuantised)
            {
                const int kt = mTiles * ((inv.qsa_key.n + 63) >> 6);
                if constexpr (!GeneralCodebooks)
                {
                    phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.qsa_key.quantised,
                        inv.qsa_key_out, nullptr, live_rows, inv.qsa_key.n, inv.hidden, 1, key_tb, key_tb + kt, inv.row_capacity,
                        nullptr, 0, mixed_bpr_stride, p4_dyn_s, 0u, p4_carry_p);
                }
                else
                {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
                    const int cb = inv.qsa_key.quantised.codebook_id;
                    if (cb == 19)
                        phaseFastDenseGemmDispatch<false, Mode, ShortChunk>(smem, mixed_q8, mixed_scales, inv.qsa_key.quantised,
                            inv.qsa_key_out, nullptr, live_rows, inv.qsa_key.n, inv.hidden, 1, key_tb, key_tb + kt, inv.row_capacity);
                    else
                    {
                        QSADecoder decoder = makeQSADecoder(inv.iq_tables);
                        phaseGeneralQuantisedGemm<false>(smem, decoder, mixed_q8, mixed_scales, inv.qsa_key.quantised,
                            inv.qsa_key_out, nullptr, live_rows, inv.qsa_key.n, inv.hidden, 1, inv.row_capacity);
                    }
#endif
                }
            }
            else if (inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                const int key_plane_stride = splitKCompactPlaneStrideRows(key_rows);
                float *dst = (key_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : inv.qsa_key_out;
                phaseFloatingGemm64x64(smem, inv.mixed_out, inv.qsa_key, dst,
                    key_rows, inv.qsa_key.n, inv.hidden, key_sk, key_plane_stride, key_tb, key_prepool,
                    p4_dyn_s, 0u, p4_carry_p);
            }

            // Optional qsa_query_proj [512, H]
            // Preserve exact `qry_sk = selectIndexerSplitK(live_rows, ...)` even under `term_only`
            // so the K-reduction tree on `row = last_r` is 100% bit-identical to full-row execution!
            const bool run_query = (inv.qsa_query.encoding != WeightEncoding::Absent && inv.qsa_query_out != nullptr) &&
                (!inv.qsa_query_ranking_only ||
                 (prefix_tokens + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
            const bool qry_fdot2_fast = ((inv.qsa_query.encoding == WeightEncoding::FP16 || inv.qsa_query.encoding == WeightEncoding::BF16) && (inv.hidden & 31) == 0);
            const int qry_sk = (run_query && inv.qsa_query.encoding != WeightEncoding::NativeQuantised)
                ? selectIndexerSplitK(live_rows, inv.qsa_query.n, qry_fdot2_fast ? (inv.hidden / 32) : (inv.hidden / 16)) : 1;
            const float *q_mixed_fp32 = inv.mixed_out + (term_only ? static_cast<std::size_t>(last_r) * inv.hidden : 0u);
            float *q_idx_out = inv.qsa_query_out + (term_only ? static_cast<std::size_t>(last_r) * inv.qsa_query.n : 0u);

            auto runQueryQuant = [&]() __attribute__((always_inline)) {
                const int qt = q_mTiles * ((inv.qsa_query.n + 63) >> 6);
                if constexpr (!GeneralCodebooks)
                {
                    phaseQ8GemmDispatch<false, ShortChunk>(smem, q_mixed_q8, q_mixed_scales, inv.qsa_query.quantised,
                        q_idx_out, nullptr, q_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, q_row_cap,
                        nullptr, 0, mixed_bpr_stride);
                }
                else
                {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
                    const int cb = inv.qsa_query.quantised.codebook_id;
                    if (cb == 19)
                        phaseFastDenseGemmDispatch<false, Mode, ShortChunk>(smem, q_mixed_q8, q_mixed_scales, inv.qsa_query.quantised,
                            q_idx_out, nullptr, q_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, q_row_cap);
                    else
                    {
                        QSADecoder decoder = makeQSADecoder(inv.iq_tables);
                        phaseGeneralQuantisedGemm<false>(smem, decoder, q_mixed_q8, q_mixed_scales, inv.qsa_query.quantised,
                            q_idx_out, nullptr, q_rows, inv.qsa_query.n, inv.hidden, 1, q_row_cap);
                    }
#endif
                }
            };

            const int idx_plane_stride = splitKCompactPlaneStrideRows(q_rows);
            const int key_plane_stride = splitKCompactPlaneStrideRows(key_rows);
            if (key_sk > 1)
            {
                prefillGridSync<6u>(inv.scratch);
                phaseReduceSplitK(reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                    inv.qsa_key_out, key_rows, inv.qsa_key.n, key_sk, key_plane_stride, key_prepool);
                if (run_query)
                {
                    if (inv.qsa_query.encoding == WeightEncoding::NativeQuantised)
                    {
                        runQueryQuant();
                    }
                    else
                    {
                        prefillGridSync<7u>(inv.scratch);
                        float *qdst = (qry_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : q_idx_out;
                        phaseFloatingGemm64x64(smem, q_mixed_fp32, inv.qsa_query, qdst,
                            q_rows, inv.qsa_query.n, inv.hidden, qry_sk, idx_plane_stride);
                        if (qry_sk > 1)
                        {
                            prefillGridSync<0u>(inv.scratch);
                            phaseReduceSplitK(reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                                q_idx_out, q_rows, inv.qsa_query.n, qry_sk, idx_plane_stride);
                        }
                    }
                }
            }
            else
            {
                if (run_query)
                {
                    if (inv.qsa_query.encoding == WeightEncoding::NativeQuantised)
                    {
                        runQueryQuant();
                    }
                    else
                    {
                        float *qdst = (qry_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : q_idx_out;
                        phaseFloatingGemm64x64(smem, q_mixed_fp32, inv.qsa_query, qdst,
                            q_rows, inv.qsa_query.n, inv.hidden, qry_sk, idx_plane_stride);
                    }
                }
                prefillGridSync<6u>(inv.scratch);
                if (run_query && qry_sk > 1)
                {
                    phaseReduceSplitK(reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                        q_idx_out, q_rows, inv.qsa_query.n, qry_sk, idx_plane_stride);
                }
            }
        }

        // Phase 5: Q/K RMSNorm + RoPE + FP16 / Hadamard Q8_1 KV Ring Append + ring_head/cached_tokens advance
        phase5QKNormRoPEKVAppend<Mode == detail::QSAKernelMode::Q8Only, !GeneralCodebooks>(inv, smem, live_rows);
    }

    // =========================================================================
    // Complete Persistent Cooperative QSA Post-Attention Prefill Megakernel
    // (Fused attn_output_gate + SingleQ8 + Wo 64x64/32x64 + optional Split-K Reduce)
    // =========================================================================
    template <detail::QSAKernelMode Mode, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, (Mode == detail::QSAKernelMode::General) ? 2 : ((Mode == detail::QSAKernelMode::Q8Only && ShortChunk) ? 4 : 3))
#else
    __global__ __launch_bounds__(kThreads, (Mode == detail::QSAKernelMode::General) ? 1 : 2)
#endif
    void rocmRetainedPrefillQSAPostKernel(PrefillQSAPostInvocation inv)
    {
        constexpr bool GeneralCodebooks = (Mode == detail::QSAKernelMode::General);
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
        using PostSmem = std::conditional_t<
            (Mode == detail::QSAKernelMode::Q8Only && ShortChunk),
            PrefillQSAPostShortShared,
            std::conditional_t<
                (Mode == detail::QSAKernelMode::Q6Fast && ShortChunk),
                prefill_fast_q6k::Q6KGemm32x64K2Shared,
                PrefillQSAShared>>;
#elif defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
        using PostSmem = std::conditional_t<
            (Mode == detail::QSAKernelMode::Q8Only && ShortChunk),
            PrefillQSAPostShortShared,
            std::conditional_t<
                ((Mode == detail::QSAKernelMode::Q5Fast || Mode == detail::QSAKernelMode::Q4Fast) && ShortChunk),
                prefill_fast_dense::DenseGemm32x64K2Shared,
                PrefillQSAShared>>;
#else
        using PostSmem = std::conditional_t<(Mode == detail::QSAKernelMode::Q8Only && ShortChunk), PrefillQSAPostShortShared, PrefillQSAShared>;
#endif
        __shared__ PostSmem smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0) return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        auto *attn_q8 = reinterpret_cast<int8_t *>(sp(kPostOffAttnQ8));
        auto *attn_scales = reinterpret_cast<float *>(sp(kPostOffAttnScales));
        const bool term_only = (__builtin_amdgcn_readfirstlane(inv.terminal_row_only ? 1 : 0) != 0);
        const int last_r = __builtin_amdgcn_readfirstlane(live_rows - 1);
        const int post_rows = term_only ? 1 : live_rows;

        // Phase 1: Fused sigmoid(fa_gate) * attn_in_out + SingleQ8 (zero integer division!)
        {
            const int tid = freshTid();
            const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
            const int vf = F >> 2;
            const int bpr = F >> 5;
            const std::size_t row_off = term_only ? static_cast<std::size_t>(last_r) * static_cast<std::size_t>(F) : 0u;
            auto *a4 = reinterpret_cast<float4 *>(inv.attn_in_out + row_off);
            const auto *g4 = reinterpret_cast<const float4 *>(inv.fa_gate + row_off);
            const int ctas_per_row = (vf + kThreads - 1) / kThreads;
            const int total_tasks = post_rows * ctas_per_row;
            if ((vf & (kThreads - 1)) == 0 && (ctas_per_row & (ctas_per_row - 1)) == 0)
            {
                const int cpr_shift = __ffs(ctas_per_row) - 1;
                const int cpr_mask = ctas_per_row - 1;
                #pragma unroll 1
                for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
                {
                    const int row = task >> cpr_shift;
                    const int col4 = ((task & cpr_mask) << 8) + tid;
                    const int vi = row * vf + col4;
                    const float4 av = a4[vi];
                    const float4 gv = g4[vi];
                    const float4 out_v = make_float4(
                        av.x / (1.0f + __expf(-gv.x)),
                        av.y / (1.0f + __expf(-gv.y)),
                        av.z / (1.0f + __expf(-gv.z)),
                        av.w / (1.0f + __expf(-gv.w)));
                    if constexpr (GeneralCodebooks)
                        a4[vi] = out_v;
                    quantizeFloat4Group8(out_v, reinterpret_cast<std::uint32_t *>(attn_q8), attn_scales,
                                         vi, static_cast<std::size_t>(row) * bpr + (col4 >> 3));
                }
            }
            else
            {
                const int total_vec = post_rows * vf;
                const int total_ctas = (total_vec + kThreads - 1) / kThreads;
                for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
                {
                    const int vi = c * kThreads + tid;
                    if (vi >= total_vec) continue;
                    const float4 av = a4[vi];
                    const float4 gv = g4[vi];
                    const float4 out_v = make_float4(
                        av.x / (1.0f + __expf(-gv.x)),
                        av.y / (1.0f + __expf(-gv.y)),
                        av.z / (1.0f + __expf(-gv.z)),
                        av.w / (1.0f + __expf(-gv.w)));
                    if constexpr (GeneralCodebooks)
                        a4[vi] = out_v;
                    const int row = vi / vf;
                    const int col4 = vi - row * vf;
                    quantizeFloat4Group8(out_v, reinterpret_cast<std::uint32_t *>(attn_q8), attn_scales,
                                         vi, static_cast<std::size_t>(row) * bpr + (col4 >> 3));
                }
            }
        }
        if constexpr (!ShortChunk && Mode != detail::QSAKernelMode::General)
            resetDynTileCounter<0u>(inv.scratch, gridDim.x);
        prefillGridSync<0u>(inv.scratch);

        // Phase 2: Wo projection [H, F]
        // Keep exact `sk = selectWoSplitK(live_rows, ...)` under `term_only` so the K-reduction
        // order for the terminal row is 100% bit-identical to full-row execution; write row 0 directly!
        const int sk = selectWoSplitK(live_rows, inv.feature_dim >> 5);
        const int wo_plane_stride = splitKCompactPlaneStrideRows(post_rows);
        float *dst = (sk > 1) ? reinterpret_cast<float *>(sp(kPostOffWoPartials)) : inv.wo_out;
        if constexpr (Mode == detail::QSAKernelMode::Q8Only)
        {
            const int tiles = q8MTiles<ShortChunk>(post_rows) * ((inv.hidden + 63) >> 6) * sk;
            // Non-temporal stores on 5.24 MB wo_out avoid dirty 4 MB L2 writeback stalls before RCCL AllReduce.
            phaseQ8GemmDispatch<false, ShortChunk, false, true>(smem, attn_q8, attn_scales, inv.wo.quantised,
                dst, nullptr, post_rows, inv.hidden, inv.feature_dim, sk, 0, tiles, wo_plane_stride,
                nullptr, 0, 0, ShortChunk ? nullptr : inv.scratch, 0u, nullptr);
        }
        else if constexpr (Mode == detail::QSAKernelMode::Q6Fast)
        {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
            const int tiles = q8MTiles<ShortChunk>(post_rows) * ((inv.hidden + 63) >> 6) * sk;
            if constexpr (ShortChunk)
                prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                    &smem, attn_q8, attn_scales, inv.wo.quantised,
                    dst, nullptr, post_rows, inv.hidden, inv.feature_dim, sk, 0, tiles, wo_plane_stride);
            else
                phaseQSAQ6KGemm64x64Dyn<false>(
                    &smem, attn_q8, attn_scales, inv.wo.quantised,
                    dst, nullptr, post_rows, inv.hidden, inv.feature_dim, sk, 0, tiles, wo_plane_stride,
                    -1, -1, inv.scratch, 0u, nullptr, 0, sk == 1);
#endif
        }
        else if constexpr (Mode == detail::QSAKernelMode::Q5Fast || Mode == detail::QSAKernelMode::Q4Fast)
        {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
            constexpr int kCB = (Mode == detail::QSAKernelMode::Q5Fast) ? 7 : 5;
            const int tiles = q8MTiles<ShortChunk>(post_rows) * ((inv.hidden + 63) >> 6) * sk;
            if constexpr (ShortChunk)
                prefill_fast_dense::phaseFastDenseGemm32x64K2<kCB, false>(
                    &smem, attn_q8, attn_scales, inv.wo.quantised,
                    dst, nullptr, post_rows, inv.hidden, inv.feature_dim, sk, 0, tiles, wo_plane_stride);
            else
                phaseQSAFastDenseGemm64x64Dyn<kCB, false>(
                    &smem, attn_q8, attn_scales, inv.wo.quantised,
                    dst, nullptr, post_rows, inv.hidden, inv.feature_dim, sk, 0, tiles, wo_plane_stride,
                    inv.scratch, 0u, nullptr, 0, sk == 1);
#endif
        }
        else
        {
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
            const int cb = inv.wo.quantised.codebook_id;
            if (cb == 19)
            {
                const int tiles = q8MTiles<ShortChunk>(post_rows) * ((inv.hidden + 63) >> 6) * sk;
                phaseFastDenseGemmDispatch<false, Mode, ShortChunk>(smem, attn_q8, attn_scales, inv.wo.quantised,
                    dst, nullptr, post_rows, inv.hidden, inv.feature_dim, sk, 0, tiles, wo_plane_stride);
            }
            else
            {
                QSADecoder decoder = makeQSADecoder(inv.iq_tables);
                phaseGeneralQuantisedGemm<false>(smem, decoder, attn_q8, attn_scales, inv.wo.quantised,
                    dst, nullptr, post_rows, inv.hidden, inv.feature_dim, sk, wo_plane_stride);
            }
#endif
        }
        if (sk > 1)
        {
            prefillGridSync<1u>(inv.scratch);
            phaseReduceSplitK(dst, inv.wo_out, post_rows, inv.hidden, sk, wo_plane_stride);
        }
    }

} // namespace
} // namespace llaminar2::rocm::retained_prefill_qsa
