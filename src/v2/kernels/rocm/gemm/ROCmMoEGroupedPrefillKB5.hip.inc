/**
 * @file ROCmMoEGroupedPrefillKB5.hip.inc
 * @brief Standalone partition-aligned KB=5 fused Gate+Up grouped prefill kernel (TM=8/12/16, TN=64/256).
 *
 * Isolates the exact 5-blocks/partition hot loop (e.g., K=2560 with 16 serial-M1 partitions)
 * from the general multi-path grouped Gate+Up kernel so LLVM keeps gfx906 register allocation
 * at <=63 VGPRs / 0B spills (4 waves/SIMD = 16 waves/CU on MI50) while preserving 0-ULP
 * serial-M1 partition arithmetic, SGPR-hoisted wave-uniform descriptors, vectorized 128-bit
 * Q5 payload/sA loads, packed uint2 activation metadata, hybrid LDS totals for TM=12 single-buf,
 * non-temporal weight streaming on GFX9, and unpack-before-prefetch hiding.
 */

template <int N, typename Fn, int... Is>
__device__ __forceinline__ void moe_prefill_static_for_impl(Fn&& fn, std::integer_sequence<int, Is...>)
{
    (fn(std::integral_constant<int, Is>{}), ...);
}

/**
 * @brief Compile-time unrolled loop so AMDGPU LLVM keeps per-row accumulators in static scalar VGPRs
 *        instead of lowering runtime-bounded arrays to `s_set_gpr_idx_on/off` pipeline stalls on GFX9.
 */
template <int N, typename Fn>
__device__ __forceinline__ void moe_prefill_static_for(Fn&& fn)
{
    moe_prefill_static_for_impl<N>(std::forward<Fn>(fn), std::make_integer_sequence<int, N>{});
}

template <NativeQuantisedFormatPrefill FMT, bool NT_LOAD>
__device__ __forceinline__ MoEPrefillRawWeightBlock<FMT>
moe_prefill_fetch_raw_weight_block_kb5(
    const DeviceNativeQuantisedMatrixDesc& desc,
    size_t linear,
    int b,
    int n,
    int N)
{
#if defined(__GFX9__)
    if constexpr (NT_LOAD)
    {
        using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
        using Traits = PrefillNATIVE_QUANTISEDTraits<FMT>;
        MoEPrefillRawWeightBlock<FMT> raw{};
        const uint8_t* payload = desc.payload + linear * static_cast<size_t>(Traits::payload_bytes);
        if constexpr (FMT == NATIVE_QUANTISED_PF_Q4_0 || FMT == NATIVE_QUANTISED_PF_Q4_1)
        {
            const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(payload));
            raw.p4_0 = make_uint4(v[0], v[1], v[2], v[3]);
        }
        else if constexpr (FMT == NATIVE_QUANTISED_PF_Q5_0 || FMT == NATIVE_QUANTISED_PF_Q5_1)
        {
            const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(payload));
            raw.p4_0 = make_uint4(v[0], v[1], v[2], v[3]);
            raw.qh = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(payload + 16u));
        }
        else if constexpr (FMT == NATIVE_QUANTISED_PF_Q8_0)
        {
            const u32x4* pv = reinterpret_cast<const u32x4*>(payload);
            const u32x4 v0 = __builtin_nontemporal_load(pv + 0);
            const u32x4 v1 = __builtin_nontemporal_load(pv + 1);
            raw.p4_0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
            raw.p4_1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
        }
        if constexpr (::llaminar2::nativeQuantisedSuperblockCodable(static_cast<uint8_t>(FMT)))
        {
            if (desc.metadata_layout != 0u)
            {
                const auto words = ::llaminar2::rocm_native_metadata::blockMetadataAs<static_cast<uint8_t>(FMT), true>(
                    ::llaminar2::native_quantised_scale::metadataPlanes(desc),
                    linear, static_cast<uint32_t>(b), static_cast<uint32_t>(n), static_cast<uint32_t>(N));
                raw.sc = words.primary;
                if constexpr (Traits::is_asymmetric)
                    raw.mn = words.secondary;
                return raw;
            }
        }
        raw.sc = __builtin_nontemporal_load(static_cast<const uint16_t*>(desc.scales) + linear);
        if constexpr (Traits::is_asymmetric)
        {
            raw.mn = __builtin_nontemporal_load(static_cast<const uint16_t*>(desc.mins) + linear);
        }
        return raw;
    }
#endif
    return moe_prefill_fetch_raw_weight_block<FMT>(desc, linear, b, n, N);
}

template <NativeQuantisedFormatPrefill FMT, int TM = 8, int TN = 64, bool SINGLE_BUF = false>
#if defined(__GFX9__)
__global__ __launch_bounds__(TN, (TN == 256) ? (TM >= 12 ? 3 : 4) : ((TM <= 8 || SINGLE_BUF) ? 16 : 12))
#else
__global__ __launch_bounds__(TN, 2)
#endif
void moe_grouped_gate_up_kb5_prefill_kernel(
    const int8_t* __restrict__ A_int8,
    const float* __restrict__ scales_A_blockwise,
    const int* __restrict__ group_token_indices,
    const int* __restrict__ group_counts,
    const int* __restrict__ group_offsets,
    const uint32_t* __restrict__ work_directory,
    const DeviceNativeQuantisedMatrixDesc* __restrict__ gate_descs,
    const DeviceNativeQuantisedMatrixDesc* __restrict__ up_descs,
    float* __restrict__ gate_out,
    float* __restrict__ up_out,
    int max_directory_tiles, int seq_len, int top_k, int grouped_indices_are_route_slots,
    int N, int K, int k_partitions, int num_experts, ROCmMoEGroupedRouteAdmission admission)
{
    static_assert(moe_prefill_supports_weight_prefetch<FMT>() &&
                  ((TN == 64 && (TM == 8 || TM == 12)) ||
                   (TN == 256 && (TM == 8 || TM == 12 || TM == 16))));
    if (!admission.allows(ROCmMoEGroupedPrefillRouteStrategy::ExpertTiled)) return;
    constexpr int KB = 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int vcol = static_cast<int>(blockIdx.x) * TN + tid;
    // Dispatcher guarantees (N % 64) == 0 when TN == 256 (and N % 32 == 0 when TN == 64);
    // hoisting wave-uniform role/tile/descriptor fields into SGPRs keeps TM=12/16 at <=63 VGPRs (0B spills).
    const int u_role = (TN == 256 || (N & 63) == 0)
        ? __builtin_amdgcn_readfirstlane((vcol >= N) ? 1 : 0)
        : ((vcol >= N) ? 1 : 0);
    const int n = u_role ? (vcol - N) : vcol;
    const bool owns = (vcol < 2 * N) && (n < N);
    const int didx = static_cast<int>(blockIdx.y);
    if (didx >= max_directory_tiles) return;
    const uint32_t pt = __builtin_amdgcn_readfirstlane(work_directory[didx]);
    if (pt == kMoEPrefillUnusedTile) return;
    const int eid = static_cast<int>(pt & kMoEPrefillExpertMask);
    const int frow = static_cast<int>(pt >> kMoEPrefillExpertBits);
    if (eid < 0 || eid >= num_experts) { moe_prefill_fail_fast_invalid_grouped_index(); return; }
    const int cnt = __builtin_amdgcn_readfirstlane(group_counts[eid]);
    const int off = __builtin_amdgcn_readfirstlane(group_offsets[eid]);
    if (frow < 0 || frow >= cnt || off < 0) { moe_prefill_fail_fast_invalid_grouped_index(); return; }
    // Validate Gate/Up descriptors CTA-uniformly so mixed-codebook layers never diverge across barriers.
    const int cta_col_begin = static_cast<int>(blockIdx.x) * TN;
    const bool cta_has_gate = (cta_col_begin < N);
    const bool cta_has_up   = (cta_col_begin + TN > N);
    const DeviceNativeQuantisedMatrixDesc gate_d = cta_has_gate ? gate_descs[eid] : DeviceNativeQuantisedMatrixDesc{};
    const DeviceNativeQuantisedMatrixDesc up_d   = cta_has_up   ? up_descs[eid]   : DeviceNativeQuantisedMatrixDesc{};
    const bool gate_ok = cta_has_gate && prefill_native_quantised_desc_shape_ok<FMT>(gate_d, N, K);
    const bool up_ok   = cta_has_up   && prefill_native_quantised_desc_shape_ok<FMT>(up_d, N, K);
    if (!gate_ok && !up_ok) return;
    const DeviceNativeQuantisedMatrixDesc desc = u_role ? up_d : gate_d;
    const bool lane_owns = owns && (u_role ? up_ok : gate_ok);
    float* __restrict__ out = u_role ? up_out : gate_out;
    const int u_rows = min(TM, cnt - frow);
    const int u_off = off + frow;
    const int u_bpr = K >> 5;
    const int u_kp = k_partitions;
    using Traits = PrefillNATIVE_QUANTISEDTraits<FMT>;

    constexpr int BUFS = SINGLE_BUF ? 1 : 2;
    // Compile-time static_for<TM> eliminates dynamic VGPR indexing (s_set_gpr_idx) and allows
    // all TM<=12 accumulators to live in static VGPRs (<=64 VGPRs, 0B spills, 16 waves/CU on gfx906).
    constexpr int REG_R = TM;
    __shared__ __align__(16) int32_t sA[BUFS][KB][TM * 8];
    __shared__ __align__(8) uint2 sMeta[BUFS][KB][TM];
    __shared__ int sRow[TM];
    if (tid < u_rows) {
        const int src = group_token_indices[u_off + tid];
        const int r = grouped_indices_are_route_slots ? (src / top_k) : src;
        if (r < 0 || r >= seq_len) { moe_prefill_fail_fast_invalid_grouped_index(); return; }
        sRow[tid] = r;
    }
    moe_prefill_block_barrier<TN>();

    auto stage5 = [&](int b0, int buf) __attribute__((always_inline)) {
        for (int idx = tid; idx < KB * TM; idx += TN) {
            const int kb = idx / TM, r = idx - kb * TM;
            if (r < u_rows) {
                const int row = sRow[r], b = b0 + kb;
                const int4* p = reinterpret_cast<const int4*>(
                    A_int8 + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u);
                const int4 lo = p[0], hi = p[1];
                int4* d = reinterpret_cast<int4*>(sA[buf][kb] + r * 8);
                d[0] = lo; d[1] = hi;
                const float sc_a = scales_A_blockwise[static_cast<size_t>(row) * static_cast<size_t>(u_bpr) + b];
                float sum_f = 0.0f;
                if constexpr (Traits::is_asymmetric) {
                    constexpr int32_t ones = 0x01010101;
                    const int32_t s0 = ::llaminar2::rocm_integer_contract::signedDot4(lo.y, ones, ::llaminar2::rocm_integer_contract::signedDot4(lo.x, ones, 0));
                    const int32_t s1 = ::llaminar2::rocm_integer_contract::signedDot4(lo.w, ones, ::llaminar2::rocm_integer_contract::signedDot4(lo.z, ones, 0));
                    const int32_t s2 = ::llaminar2::rocm_integer_contract::signedDot4(hi.y, ones, ::llaminar2::rocm_integer_contract::signedDot4(hi.x, ones, 0));
                    const int32_t s3 = ::llaminar2::rocm_integer_contract::signedDot4(hi.w, ones, ::llaminar2::rocm_integer_contract::signedDot4(hi.z, ones, 0));
                    sum_f = static_cast<float>((s0 + s1) + (s2 + s3));
                }
                sMeta[buf][kb][r] = make_uint2(__float_as_uint(sc_a), __float_as_uint(sum_f));
            }
        }
    };

    float reg_tot[REG_R] = {};
    stage5(0, 0);
    int lin = n;
    MoEPrefillRawWeightBlock<FMT> pf_raw{};
    if (lane_owns) pf_raw = moe_prefill_fetch_raw_weight_block_kb5<FMT, SINGLE_BUF>(desc, static_cast<size_t>(lin), 0, n, N);
    moe_prefill_block_barrier<TN>();
    int cur = 0;

#pragma unroll 1
    for (int part = 0; part < u_kp; ++part) {
        if constexpr (!SINGLE_BUF) {
            if (part + 1 < u_kp) stage5((part + 1) * 5, cur ^ 1);
        }
        const int rbuf = SINGLE_BUF ? 0 : cur;
        float partials[TM] = {};
        if (lane_owns) {
#pragma unroll 1
            for (int kb = 0; kb < 5; ++kb) {
                int32_t pg[8];
                MoEPrefillDecodedBlockWeights<FMT> bw{};
                moe_prefill_unpack_raw_weight_block<FMT>(pf_raw, pg, bw);
                lin += N;
                if (kb < 4 || part + 1 < u_kp)
                    pf_raw = moe_prefill_fetch_raw_weight_block_kb5<FMT, SINGLE_BUF>(desc, static_cast<size_t>(lin), part * 5 + kb + 1, n, N);
                const int4* a_base = reinterpret_cast<const int4*>(sA[rbuf][kb]);
                const uint2* m_base = sMeta[rbuf][kb];
                moe_prefill_static_for<TM>([&](auto ir) __attribute__((always_inline)) {
                    constexpr int r = ir.value;
                    if (r < u_rows) {
                        const int4 alo = a_base[r * 2];
                        const int4 ahi = a_base[r * 2 + 1];
                        const uint2 mt = m_base[r];
                        int32_t dot = ::llaminar2::rocm_integer_contract::signedDot4(alo.x, pg[0], 0);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(alo.y, pg[1], dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(alo.z, pg[2], dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(alo.w, pg[3], dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(ahi.x, pg[4], dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(ahi.y, pg[5], dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(ahi.z, pg[6], dot);
                        dot = ::llaminar2::rocm_integer_contract::signedDot4(ahi.w, pg[7], dot);
                        const float sa = __uint_as_float(mt.x);
                        if constexpr (Traits::is_asymmetric) {
                            const float sd = ::llaminar2::device_fp32_contract::multiply(
                                ::llaminar2::device_fp32_contract::multiply(sa, bw.s0),
                                static_cast<float>(dot));
                            const float mc = ::llaminar2::device_fp32_contract::multiply(
                                ::llaminar2::device_fp32_contract::multiply(sa, bw.s1),
                                __uint_as_float(mt.y));
                            partials[r] = ::llaminar2::device_fp32_contract::add(
                                partials[r], ::llaminar2::device_fp32_contract::add(sd, mc));
                        } else {
                            partials[r] = rocm_native_quantised_commit_single_scale_block(partials[r], dot, bw.s0, sa);
                        }
                    }
                });
            }
            moe_prefill_static_for<TM>([&](auto ir) __attribute__((always_inline)) {
                constexpr int r = ir.value;
                if (r < u_rows) {
                    reg_tot[r] = (u_kp == 1) ? partials[r] : rocm_native_quantised_accumulate_rn(reg_tot[r], partials[r]);
                }
            });
        }
        if (part + 1 < u_kp) {
            if constexpr (SINGLE_BUF) {
                moe_prefill_block_barrier<TN>();
                stage5((part + 1) * 5, 0);
                moe_prefill_block_barrier<TN>();
            } else {
                moe_prefill_block_barrier<TN>();
                cur ^= 1;
            }
        }
    }
    if (lane_owns) {
        const int n_out = lin - u_bpr * N;
        moe_prefill_static_for<TM>([&](auto ir) __attribute__((always_inline)) {
            constexpr int r = ir.value;
            if (r < u_rows) {
                float* dst = out + static_cast<size_t>(u_off + r) * static_cast<size_t>(N) + n_out;
                const float val = reg_tot[r];
#if defined(__GFX9__)
                __builtin_nontemporal_store(val, dst);
#else
                *dst = val;
#endif
            }
        });
    }
}

#if LLAMINAR_ROCM_MOE_PREFILL_SHARD < 0
/**
 * @brief Zero only inactive/remote canonical route slots when direct Down wrote all live local slots.
 *
 * Replaces the full 104 MB down_partials -> route_output copy+scale kernel when fast single-stage
 * Q5/Q8 Down kernels scatter weighted contributions directly into `d_canonical_route_contributions`.
 */
__global__ __launch_bounds__(256, 4)
void moe_grouped_down_canonical_zero_inactive_slots_kernel(
    const int* __restrict__ original_to_grouped,
    float* __restrict__ route_output,
    int total_slots,
    int d_model,
    ROCmMoEGroupedRouteAdmission admission)
{
    if (!admission.allows(ROCmMoEGroupedPrefillRouteStrategy::ExpertTiled))
        return;
    constexpr int TILE_N = 256;
    const int n = static_cast<int>(blockIdx.x) * TILE_N + static_cast<int>(threadIdx.x);
    if (n >= d_model)
        return;
    for (int original_slot = static_cast<int>(blockIdx.y); original_slot < total_slots;
         original_slot += static_cast<int>(gridDim.y))
    {
        if (original_to_grouped[original_slot] < 0)
        {
            route_output[static_cast<size_t>(original_slot) * static_cast<size_t>(d_model) +
                         static_cast<size_t>(n)] = 0.0f;
        }
    }
}
#endif
