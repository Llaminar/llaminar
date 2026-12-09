// Specialized extra fast MoE GateUp/Down phases for:
//   - Mixed {IQ2_S(13), IQ2_XXS(15)} Gate/Up layers (UD-IQ1_S layer 47)
//   - Compile-time specialized Q2_K(10) DualAsym & IQ1_M(17) routed GateUp & Down
// Included ONLY by ROCmRetainedPrefillHCFFNShardIQ2.hip and ROCmRetainedPrefillHCFFNShardIQ1.hip.

    // =========================================================================
    // Mixed {IQ2_S(13), IQ2_XXS(15)} Persistent HalfWave Gate+Up (UD-IQ1_S!)
    //   - Stages full 8,192 B iq2s_grid into smem.moe_iq2s.sGrid (KB=4, 1-cycle ds_read_b64)
    //   - Keeps 2,048 B iq2xxs_grid hot in L1
    //   - Inline HalfWave SwiGLU + Q8_0 + A_sum on GFX9 (zero Phase 7a HBM round-trip!)
    // =========================================================================
    template <bool ShortChunk>
    __device__ __forceinline__ bool phase6bRoutedGateUpMixed13_15(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles)
    {
        (void)ShortChunk;
#if defined(__GFX9__)
        constexpr bool kFusedHalfWave = true;
        constexpr int kMixKB = 4;
#else
        constexpr bool kFusedHalfWave = false;
        constexpr int kMixKB = kMoEGUKB;
#endif
        if (num_tiles <= 0) return kFusedHalfWave;
        bank_experts = readfirstlanePtr(bank_experts);
        const std::uint64_t *iq2s_grid = readfirstlanePtr(inv.iq_tables.iq2s);
        const std::uint64_t *iq2xxs_grid = readfirstlanePtr(inv.iq_tables.iq2xxs);
#if defined(__GFX9__)
        {
            // Stage BOTH iq2s_grid (8,192 B @ sGrid) AND iq2xxs_grid (2,048 B @ sIq2xxsGrid) ONCE into LDS!
            const int gt = freshTid();
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                smem.moe_iq2s.sGrid[i * 256 + gt] = loadSAddrU2(iq2s_grid, static_cast<std::uint32_t>(i * 256 + gt) * 8u);
            smem.moe_iq2s.sIq2xxsGrid[gt] = loadSAddrU2(iq2xxs_grid, static_cast<std::uint32_t>(gt) * 8u);
            __syncthreads();
        }
#endif
        const int N = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int K = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const auto *sb_const = static_cast<const std::uint8_t *>(inv.scratch);
        const int tid = freshTid();
        const int wave = __builtin_amdgcn_readfirstlane(tid / kMoEWave);
        const int lane = tid % kMoEWave;
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

#if defined(__GFX9__)
        {
            // Wave-uniform DualGU (64 cols/wave, zero CB=13/15 warp divergence, zero LDS SwiGLU swap!)
            // + upgraded dual-LDS HalfWave 32-col tail (for N % 64 != 0, e.g. TP4 N=160 -> 2 Dual + 1 Tail).
            const int n_dual = __builtin_amdgcn_readfirstlane(N >> 6);
            const int has_tail = __builtin_amdgcn_readfirstlane(((N & 63) != 0) ? 1 : 0);
            const int n_chunks = __builtin_amdgcn_readfirstlane(n_dual + has_tail);
            const int total_work = __builtin_amdgcn_readfirstlane(num_tiles * n_chunks);
            const auto *mq8 = readfirstlanePtr(reinterpret_cast<const int8_t *>(sb_const + inv.scratch_off[1]));
            const auto *msc = readfirstlanePtr(reinterpret_cast<const float *>(sb_const + inv.scratch_off[2]));

            auto stageMixA = [&](int rows, int b0, int kb_len) __attribute__((always_inline)) {
                const int sl = freshTid() & 63;
                const int total_m = rows * kb_len;
                if (sl < total_m)
                {
                    const int kb0 = (kb_len == 4) ? (sl & 3) : (sl % kb_len);
                    const int r0i = (kb_len == 4) ? (sl >> 2) : (sl / kb_len);
                    const std::uint32_t alin =
                        static_cast<std::uint32_t>(smem.moe_iq2s.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) +
                        static_cast<std::uint32_t>(b0 + kb0);
                    const uint4 u0 = loadSAddrU4(mq8, alin * 32u);
                    const uint4 u1 = loadSAddrU4(mq8, alin * 32u + 16u);
                    const float sc0 = __uint_as_float(loadSAddrU32(msc, alin * 4u));
                    smem.moe_iq2s.sA[wave][kb0].a[r0i][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                    smem.moe_iq2s.sA[wave][kb0].a[r0i][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                    smem.moe_iq2s.sScale[wave][kb0][r0i] = sc0;
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            };

            // Cold non-0x80 / same-CB helper (PerBlockPlanes, nonzero phase, etc.): minimal live state -> PRIV=0 VS=0!
            auto runOneMatCold = [&](const DeviceNativeQuantisedMatrixDesc &desc, int col, int rows,
                                     int b0, int kb_len, float (&acc)[kMoETM], bool is_13) __attribute__((always_inline)) {
                const uint8_t *wp = readfirstlanePtr(desc.payload);
                const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(desc.scales));
                const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(desc.mins));
                const std::uint8_t lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.metadata_layout));
                #pragma unroll 1
                for (int kb = 0; kb < kb_len; ++kb)
                {
                    const std::uint32_t b = static_cast<std::uint32_t>(b0 + kb);
                    const std::uint32_t lin = b * uN + static_cast<std::uint32_t>(col);
                    int32_t w[8];
                    float wf_sc = 0.0f, wf_mn = 0.0f;
                    if (is_13)
                    {
                        FastWeightBlock<13> raw13{};
                        fetchFastWeightBlockPtrsU32<13, true, true, false, false>(wp, ws, wm, lay, lin, b, uN, raw13);
                        unpackFastWeightBlock<13, false, false, false, false, true, false>(
                            raw13, w, wf_sc, wf_mn, wm, lay, lin, b, uN, false, 0u,
                            nullptr, iq2s_grid, smem.moe_iq2s.sGrid);
                    }
                    else
                    {
                        FastWeightBlock<15> raw15{};
                        fetchFastWeightBlockPtrsU32<15, true, true, false, false>(wp, ws, wm, lay, lin, b, uN, raw15);
                        unpackFastWeightBlock<15, false, false, false, false, true, false>(
                            raw15, w, wf_sc, wf_mn, wm, lay, lin, b, uN, false, 0u,
                            nullptr, iq2xxs_grid, smem.moe_iq2s.sIq2xxsGrid);
                    }
                    int r_lim = rows;
                    __asm__("" : "+s"(r_lim));
                    staticFor<kMoETM>([&](auto R) {
                        constexpr int r = R.value;
                        if (r_lim > r)
                        {
                            const int4 a0 = smem.moe_iq2s.sA[wave][kb].a[r][0];
                            int32_t dlo = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                            dlo = rocm_integer_contract::signedDot4(a0.y, w[1], dlo);
                            dlo = rocm_integer_contract::signedDot4(a0.z, w[2], dlo);
                            dlo = rocm_integer_contract::signedDot4(a0.w, w[3], dlo);
                            const int4 a1 = smem.moe_iq2s.sA[wave][kb].a[r][1];
                            int32_t dhi = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                            dhi = rocm_integer_contract::signedDot4(a1.y, w[5], dhi);
                            dhi = rocm_integer_contract::signedDot4(a1.z, w[6], dhi);
                            dhi = rocm_integer_contract::signedDot4(a1.w, w[7], dhi);
                            const float sc_a = smem.moe_iq2s.sScale[wave][kb][r];
                            if (is_13)
                            {
                                acc[r] = fmaf(sc_a * wf_sc, static_cast<float>(dlo), acc[r]);
                                acc[r] = fmaf(sc_a * wf_mn, static_cast<float>(dhi), acc[r]);
                            }
                            else
                            {
                                acc[r] = fmaf(sc_a * wf_sc, static_cast<float>(dlo + dhi), acc[r]);
                            }
                        }
                    });
                }
            };

            #pragma unroll 1
            while (true)
            {
                int wi = 0;
                if (lane == 0)
                {
                    auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
                    wi = atomicAdd(nt, 1);
                }
                wi = __builtin_amdgcn_readfirstlane(wi);
                if (wi >= total_work) break;

                const int ch = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) % static_cast<std::uint32_t>(n_chunks)));
                const int ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / static_cast<std::uint32_t>(n_chunks)));
                const std::uint32_t pt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
                const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
                const int cnt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
                const int off = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
                const int rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
                if (lane < rows)
                {
                    const std::uint32_t orig_slot = static_cast<std::uint32_t>(
                        reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane]);
                    smem.moe_iq2s.sIdx[wave][lane] = static_cast<int>(orig_slot / static_cast<std::uint32_t>(top_k));
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                const bool is_dual = (ch < n_dual);
                const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
                std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
                const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                const std::size_t q8_bytes = align64(max_slots * N);
                const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
                auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);

                auto emitRowQ8 = [&](int r_abs, int nc_out, int ecol, int l32, float g, float u) __attribute__((always_inline)) {
                    const float val = (g / (1.0f + __expf(-g))) * u;
                    float amax = fabsf(val);
                    amax = fmaxf(amax, fastXorF32<16>(amax));
                    amax = fmaxf(amax, fastXorF32<8>(amax));
                    amax = fmaxf(amax, fastXorF32<4>(amax));
                    amax = fmaxf(amax, fastXorF32<2>(amax));
                    amax = fmaxf(amax, fastXorF32<1>(amax));
                    const float sc = fastCanonicalQ8Scale(amax);
                    const float inv_s = exactNormalRcp(sc);
                    const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv_s));
                    std::int32_t s = static_cast<std::int32_t>(q);
                    s += fastXorI32<16>(s);
                    s += fastXorI32<8>(s);
                    s += fastXorI32<4>(s);
                    s += fastXorI32<2>(s);
                    s += fastXorI32<1>(s);
                    const std::size_t slot = static_cast<std::size_t>(off + frow + r_abs);
                    const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                    const std::uint32_t pk = static_cast<std::uint32_t>(qi) |
                        (static_cast<std::uint32_t>(fastXorI32<1>(qi)) << 8u) |
                        (static_cast<std::uint32_t>(fastXorI32<2>(qi)) << 16u) |
                        (static_cast<std::uint32_t>(fastXorI32<3>(qi)) << 24u);
                    if ((l32 & 3) == 0)
                        *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) = pk;
                    if (l32 == 0)
                    {
                        const std::size_t blk = slot * bpr_n + nc_out;
                        act_sc[blk] = sc;
                        act_sm[blk] = s;
                    }
                };

                // Direct static array references (NEVER ternary `cond ? accG : accU` -> forces stack alloca PRIV=96!).
                const int col = is_dual ? (ch * 64 + lane) : (n_dual * 64 + (lane & 31));
                const DeviceNativeQuantisedMatrixDesc gdesc_w = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
                const DeviceNativeQuantisedMatrixDesc udesc_w = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];
                const std::uint8_t g_cb = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gdesc_w.codebook_id));
                const std::uint8_t u_cb = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(udesc_w.codebook_id));
                if ((g_cb != 13u && g_cb != 15u) || (u_cb != 13u && u_cb != 15u)) __builtin_trap();

                if (is_dual)
                {
                    float accG[kMoETM], accU[kMoETM];
                    staticFor<kMoETM>([&](auto R) { accG[R.value] = 0.0f; accU[R.value] = 0.0f; });
                    const std::uint8_t g_lay_u = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gdesc_w.metadata_layout));
                    const std::uint8_t u_lay_u = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(udesc_w.metadata_layout));
                    bool swapped_13_15 = false;
                    if (__builtin_expect(g_cb != u_cb && g_lay_u == 0x80u && u_lay_u == 0x80u, 1))
                    {
                        // Single-instantiation cross-b0 pipelined 0x80 {IQ2_S(13), IQ2_XXS(15)} DualGU:
                        //   - Always stores CB=13 in accG & CB=15 in accU, swapping only at emitRowQ8 (0 duplication!)
                        //   - Recomputes ucol from freshTid() to avoid live lin/lin*2/lin*8/lin*9 VGPR spills -> PRIV=0!
                        //   - Continuous 1-ahead slc prefetch across b0=0..bpr-1 + hoisted preconverted FP32 d13/d15!
                        const bool gate_is_13 = (g_cb == 13u);
                        swapped_13_15 = !gate_is_13;
                        const DeviceNativeQuantisedMatrixDesc &d13 = gate_is_13 ? gdesc_w : udesc_w;
                        const DeviceNativeQuantisedMatrixDesc &d15 = gate_is_13 ? udesc_w : gdesc_w;
                        const uint8_t *wp13 = readfirstlanePtr(d13.payload);
                        const uint16_t *ws13 = readfirstlanePtr(static_cast<const uint16_t *>(d13.scales));
                        const uint16_t *wm13 = readfirstlanePtr(static_cast<const uint16_t *>(d13.mins));
                        const uint8_t *wp15 = readfirstlanePtr(d15.payload);
                        const uint16_t *wm15 = readfirstlanePtr(static_cast<const uint16_t *>(d15.mins));
                        FastWeightBlock<13> r13{};
                        FastWeightBlock<15> r15{};
                        if (bpr > 0)
                        {
                            const std::uint32_t c0 = static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63));
                            fetchFastWeightBlockPtrsU32<13, true, true, false, true>(wp13, ws13, wm13, 0x80u, c0, 0u, uN, r13);
                            fetchFastWeightBlockPtrsU32<15, true, true, false, true>(wp15, nullptr, wm15, 0x80u, c0, 0u, uN, r15);
                        }
                        float sc_d13 = 0.0f, sc_d15 = 0.0f;
                        #pragma unroll 1
                        for (int b0 = 0; b0 < bpr; b0 += kMixKB)
                        {
                            const int kb_len = __builtin_amdgcn_readfirstlane(min(kMixKB, bpr - b0));
                            std::uint16_t h13 = 0u, h15 = 0u;
                            const bool load_sb = ((b0 & 4) == 0);
                            if (load_sb)
                            {
                                const std::uint32_t cu = static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63));
                                const std::uint32_t sbo = ((static_cast<std::uint32_t>(b0) >> 3u) * uN + cu) * 2u;
                                h13 = loadSAddrU16(wm13, sbo);
                                h15 = loadSAddrU16(wm15, sbo);
                            }
                            stageMixA(rows, b0, kb_len);
                            if (load_sb)
                            {
                                sc_d13 = __half2float(__ushort_as_half(h13));
                                sc_d15 = __half2float(__ushort_as_half(h15));
                            }
                            #pragma unroll 1
                            for (int kb = 0; kb < kb_len; ++kb)
                            {
                                const int b = b0 + kb;
                                const bool hn = (b + 1 < bpr);
                                const std::uint32_t nb = static_cast<std::uint32_t>(b + 1);
                                // Anchor r_lim per kb so LLVM does NOT hoist 16x s_cmp_gt_i32 into 32 SGPRs!
                                int r_lim = rows;
                                __asm__("" : "+s"(r_lim));
                                {
                                    int32_t w4[4];
                                    float wf = 0.0f;
                                    unpackFastIQ2SHalf<0, true>(r13, w4, wf, 0x80u, 0u, smem.moe_iq2s.sGrid, sc_d13);
                                    staticFor<kMoETM / 2>([&](auto P) {
                                        constexpr int r0 = P.value * 2;
                                        if (r_lim > r0)
                                        {
                                            const int4 x0 = smem.moe_iq2s.sA[wave][kb].a[r0][0];
                                            const int4 x1 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][0];
                                            int32_t t0 = rocm_integer_contract::signedDot4(x0.x, w4[0], 0);
                                            int32_t t1 = rocm_integer_contract::signedDot4(x1.x, w4[0], 0);
                                            t0 = rocm_integer_contract::signedDot4(x0.y, w4[1], t0); t1 = rocm_integer_contract::signedDot4(x1.y, w4[1], t1);
                                            t0 = rocm_integer_contract::signedDot4(x0.z, w4[2], t0); t1 = rocm_integer_contract::signedDot4(x1.z, w4[2], t1);
                                            t0 = rocm_integer_contract::signedDot4(x0.w, w4[3], t0); t1 = rocm_integer_contract::signedDot4(x1.w, w4[3], t1);
                                            const float2 ms = *reinterpret_cast<const float2 *>(&smem.moe_iq2s.sScale[wave][kb][r0]);
                                            accG[r0]     = fmaf(ms.x * wf, static_cast<float>(t0), accG[r0]);
                                            accG[r0 + 1] = fmaf(ms.y * wf, static_cast<float>(t1), accG[r0 + 1]);
                                        }
                                    });
                                    unpackFastIQ2SHalf<1, true>(r13, w4, wf, 0x80u, 0u, smem.moe_iq2s.sGrid, sc_d13);
                                    __asm__ volatile("" : "+v"(w4[0]), "+v"(w4[1]), "+v"(w4[2]), "+v"(w4[3]), "+v"(wf));
                                    if (hn)
                                    {
                                        const std::uint32_t nlin = nb * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63));
                                        fetchFastWeightBlockPtrsU32<13, true, true, false, true>(wp13, ws13, wm13, 0x80u, nlin, nb, uN, r13);
                                    }
                                    staticFor<kMoETM / 2>([&](auto P) {
                                        constexpr int r0 = P.value * 2;
                                        if (r_lim > r0)
                                        {
                                            const int4 x0 = smem.moe_iq2s.sA[wave][kb].a[r0][1];
                                            const int4 x1 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][1];
                                            int32_t t0 = rocm_integer_contract::signedDot4(x0.x, w4[0], 0);
                                            int32_t t1 = rocm_integer_contract::signedDot4(x1.x, w4[0], 0);
                                            t0 = rocm_integer_contract::signedDot4(x0.y, w4[1], t0); t1 = rocm_integer_contract::signedDot4(x1.y, w4[1], t1);
                                            t0 = rocm_integer_contract::signedDot4(x0.z, w4[2], t0); t1 = rocm_integer_contract::signedDot4(x1.z, w4[2], t1);
                                            t0 = rocm_integer_contract::signedDot4(x0.w, w4[3], t0); t1 = rocm_integer_contract::signedDot4(x1.w, w4[3], t1);
                                            const float2 ms = *reinterpret_cast<const float2 *>(&smem.moe_iq2s.sScale[wave][kb][r0]);
                                            accG[r0]     = fmaf(ms.x * wf, static_cast<float>(t0), accG[r0]);
                                            accG[r0 + 1] = fmaf(ms.y * wf, static_cast<float>(t1), accG[r0 + 1]);
                                        }
                                    });
                                }
                                {
                                    int32_t w[8];
                                    float wf_sc = 0.0f, wf_mn = 0.0f;
                                    unpackFastWeightBlock<15, true, true, false, false, true, true>(
                                        r15, w, wf_sc, wf_mn, wm15, 0x80u, 0u, static_cast<std::uint32_t>(b), uN,
                                        true, 0u, nullptr, iq2xxs_grid, smem.moe_iq2s.sIq2xxsGrid, sc_d15, 0.0f);
                                    __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                          "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(wf_sc));
                                    if (hn)
                                    {
                                        const std::uint32_t nlin = nb * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63));
                                        fetchFastWeightBlockPtrsU32<15, true, true, false, true>(wp15, nullptr, wm15, 0x80u, nlin, nb, uN, r15);
                                    }
                                    staticFor<kMoETM>([&](auto R) {
                                        constexpr int r = R.value;
                                        if (r_lim > r)
                                        {
                                            const int4 x0 = smem.moe_iq2s.sA[wave][kb].a[r][0];
                                            int32_t t0 = rocm_integer_contract::signedDot4(x0.x, w[0], 0);
                                            t0 = rocm_integer_contract::signedDot4(x0.y, w[1], t0);
                                            t0 = rocm_integer_contract::signedDot4(x0.z, w[2], t0);
                                            t0 = rocm_integer_contract::signedDot4(x0.w, w[3], t0);
                                            const int4 x1 = smem.moe_iq2s.sA[wave][kb].a[r][1];
                                            t0 = rocm_integer_contract::signedDot4(x1.x, w[4], t0);
                                            t0 = rocm_integer_contract::signedDot4(x1.y, w[5], t0);
                                            t0 = rocm_integer_contract::signedDot4(x1.z, w[6], t0);
                                            t0 = rocm_integer_contract::signedDot4(x1.w, w[7], t0);
                                            const float ms = smem.moe_iq2s.sScale[wave][kb][r];
                                            accU[r] = fmaf(ms * wf_sc, static_cast<float>(t0), accU[r]);
                                        }
                                    });
                                }
                            }
                        }
                    }
                    else
                    {
                        #pragma unroll 1
                        for (int b0 = 0; b0 < bpr; b0 += kMixKB)
                        {
                            const int kb_len = __builtin_amdgcn_readfirstlane(min(kMixKB, bpr - b0));
                            stageMixA(rows, b0, kb_len);
                            const DeviceNativeQuantisedMatrixDesc gd = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
                            runOneMatCold(gd, col, rows, b0, kb_len, accG, g_cb == 13u);
                            const DeviceNativeQuantisedMatrixDesc ud = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];
                            runOneMatCold(ud, col, rows, b0, kb_len, accU, u_cb == 13u);
                        }
                    }
                    const int el = freshTid() & 63;
                    const int nc_out = ch * 2 + (el >> 5);
                    const int l32 = el & 31;
                    const int ecol = nc_out * 32 + l32;
                    staticFor<kMoETM>([&](auto R) {
                        if (R.value < rows)
                        {
                            const float gv = swapped_13_15 ? accU[R.value] : accG[R.value];
                            const float uv = swapped_13_15 ? accG[R.value] : accU[R.value];
                            emitRowQ8(R.value, nc_out, ecol, l32, gv, uv);
                        }
                    });
                }
                else
                {
                    float accT[kMoETM];
                    staticFor<kMoETM>([&](auto R) { accT[R.value] = 0.0f; });
                    const bool tail_up = (lane >= 32);
                    const std::uint8_t g_lay_u = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gdesc_w.metadata_layout));
                    const std::uint8_t u_lay_u = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(udesc_w.metadata_layout));
                    if (__builtin_expect(g_cb != u_cb && g_lay_u == 0x80u && u_lay_u == 0x80u, 1))
                    {
                        const bool gate_is_13 = (g_cb == 13u);
                        const bool is_my_13 = (tail_up != gate_is_13);
                        const DeviceNativeQuantisedMatrixDesc &d13 = gate_is_13 ? gdesc_w : udesc_w;
                        const DeviceNativeQuantisedMatrixDesc &d15 = gate_is_13 ? udesc_w : gdesc_w;
                        const uint8_t *wp13 = readfirstlanePtr(d13.payload);
                        const uint16_t *ws13 = readfirstlanePtr(static_cast<const uint16_t *>(d13.scales));
                        const uint16_t *wm13 = readfirstlanePtr(static_cast<const uint16_t *>(d13.mins));
                        const uint8_t *wp15 = readfirstlanePtr(d15.payload);
                        const uint16_t *wm15 = readfirstlanePtr(static_cast<const uint16_t *>(d15.mins));
                        const std::uint32_t tcol = static_cast<std::uint32_t>(n_dual * 64 + (freshTid() & 31));
                        FastWeightBlock<13> r13{};
                        FastWeightBlock<15> r15{};
                        if (bpr > 0)
                        {
                            if (is_my_13) fetchFastWeightBlockPtrsU32<13, true, true, false, true>(wp13, ws13, wm13, 0x80u, tcol, 0u, uN, r13);
                            else          fetchFastWeightBlockPtrsU32<15, true, true, false, true>(wp15, nullptr, wm15, 0x80u, tcol, 0u, uN, r15);
                        }
                        float my_d = 0.0f;
                        #pragma unroll 1
                        for (int b0 = 0; b0 < bpr; b0 += kMixKB)
                        {
                            const int kb_len = __builtin_amdgcn_readfirstlane(min(kMixKB, bpr - b0));
                            std::uint16_t hd = 0u;
                            const bool load_sb = ((b0 & 4) == 0);
                            if (load_sb)
                            {
                                const std::uint32_t sbo = ((static_cast<std::uint32_t>(b0) >> 3u) * uN + tcol) * 2u;
                                hd = is_my_13 ? loadSAddrU16(wm13, sbo) : loadSAddrU16(wm15, sbo);
                            }
                            stageMixA(rows, b0, kb_len);
                            if (load_sb) my_d = __half2float(__ushort_as_half(hd));
                            #pragma unroll 1
                            for (int kb = 0; kb < kb_len; ++kb)
                            {
                                const int b = b0 + kb;
                                const bool hn = (b + 1 < bpr);
                                const std::uint32_t nb = static_cast<std::uint32_t>(b + 1);
                                const std::uint32_t nlin = nb * uN + tcol;
                                int r_lim = rows;
                                __asm__("" : "+s"(r_lim));
                                if (is_my_13)
                                {
                                    int32_t w4[4];
                                    float wf = 0.0f;
                                    unpackFastIQ2SHalf<0, true>(r13, w4, wf, 0x80u, 0u, smem.moe_iq2s.sGrid, my_d);
                                    staticFor<kMoETM / 2>([&](auto P) {
                                        constexpr int r0 = P.value * 2;
                                        if (r_lim > r0)
                                        {
                                            const int4 x0 = smem.moe_iq2s.sA[wave][kb].a[r0][0];
                                            const int4 x1 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][0];
                                            int32_t t0 = rocm_integer_contract::signedDot4(x0.x, w4[0], 0);
                                            int32_t t1 = rocm_integer_contract::signedDot4(x1.x, w4[0], 0);
                                            t0 = rocm_integer_contract::signedDot4(x0.y, w4[1], t0); t1 = rocm_integer_contract::signedDot4(x1.y, w4[1], t1);
                                            t0 = rocm_integer_contract::signedDot4(x0.z, w4[2], t0); t1 = rocm_integer_contract::signedDot4(x1.z, w4[2], t1);
                                            t0 = rocm_integer_contract::signedDot4(x0.w, w4[3], t0); t1 = rocm_integer_contract::signedDot4(x1.w, w4[3], t1);
                                            const float2 ms = *reinterpret_cast<const float2 *>(&smem.moe_iq2s.sScale[wave][kb][r0]);
                                            accT[r0]     = fmaf(ms.x * wf, static_cast<float>(t0), accT[r0]);
                                            accT[r0 + 1] = fmaf(ms.y * wf, static_cast<float>(t1), accT[r0 + 1]);
                                        }
                                    });
                                    unpackFastIQ2SHalf<1, true>(r13, w4, wf, 0x80u, 0u, smem.moe_iq2s.sGrid, my_d);
                                    __asm__ volatile("" : "+v"(w4[0]), "+v"(w4[1]), "+v"(w4[2]), "+v"(w4[3]), "+v"(wf));
                                    if (hn) fetchFastWeightBlockPtrsU32<13, true, true, false, true>(wp13, ws13, wm13, 0x80u, nlin, nb, uN, r13);
                                    staticFor<kMoETM / 2>([&](auto P) {
                                        constexpr int r0 = P.value * 2;
                                        if (r_lim > r0)
                                        {
                                            const int4 x0 = smem.moe_iq2s.sA[wave][kb].a[r0][1];
                                            const int4 x1 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][1];
                                            int32_t t0 = rocm_integer_contract::signedDot4(x0.x, w4[0], 0);
                                            int32_t t1 = rocm_integer_contract::signedDot4(x1.x, w4[0], 0);
                                            t0 = rocm_integer_contract::signedDot4(x0.y, w4[1], t0); t1 = rocm_integer_contract::signedDot4(x1.y, w4[1], t1);
                                            t0 = rocm_integer_contract::signedDot4(x0.z, w4[2], t0); t1 = rocm_integer_contract::signedDot4(x1.z, w4[2], t1);
                                            t0 = rocm_integer_contract::signedDot4(x0.w, w4[3], t0); t1 = rocm_integer_contract::signedDot4(x1.w, w4[3], t1);
                                            const float2 ms = *reinterpret_cast<const float2 *>(&smem.moe_iq2s.sScale[wave][kb][r0]);
                                            accT[r0]     = fmaf(ms.x * wf, static_cast<float>(t0), accT[r0]);
                                            accT[r0 + 1] = fmaf(ms.y * wf, static_cast<float>(t1), accT[r0 + 1]);
                                        }
                                    });
                                }
                                else
                                {
                                    int32_t w[8];
                                    float wf_sc = 0.0f, wf_mn = 0.0f;
                                    unpackFastWeightBlock<15, true, true, false, false, true, true>(
                                        r15, w, wf_sc, wf_mn, wm15, 0x80u, 0u, static_cast<std::uint32_t>(b), uN,
                                        true, 0u, nullptr, iq2xxs_grid, smem.moe_iq2s.sIq2xxsGrid, my_d, 0.0f);
                                    __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                          "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(wf_sc));
                                    if (hn) fetchFastWeightBlockPtrsU32<15, true, true, false, true>(wp15, nullptr, wm15, 0x80u, nlin, nb, uN, r15);
                                    staticFor<kMoETM>([&](auto R) {
                                        constexpr int r = R.value;
                                        if (r_lim > r)
                                        {
                                            const int4 x0 = smem.moe_iq2s.sA[wave][kb].a[r][0];
                                            int32_t t0 = rocm_integer_contract::signedDot4(x0.x, w[0], 0);
                                            t0 = rocm_integer_contract::signedDot4(x0.y, w[1], t0);
                                            t0 = rocm_integer_contract::signedDot4(x0.z, w[2], t0);
                                            t0 = rocm_integer_contract::signedDot4(x0.w, w[3], t0);
                                            const int4 x1 = smem.moe_iq2s.sA[wave][kb].a[r][1];
                                            t0 = rocm_integer_contract::signedDot4(x1.x, w[4], t0);
                                            t0 = rocm_integer_contract::signedDot4(x1.y, w[5], t0);
                                            t0 = rocm_integer_contract::signedDot4(x1.z, w[6], t0);
                                            t0 = rocm_integer_contract::signedDot4(x1.w, w[7], t0);
                                            const float ms = smem.moe_iq2s.sScale[wave][kb][r];
                                            accT[r] = fmaf(ms * wf_sc, static_cast<float>(t0), accT[r]);
                                        }
                                    });
                                }
                            }
                        }
                    }
                    else
                    {
                        #pragma unroll 1
                        for (int b0 = 0; b0 < bpr; b0 += kMixKB)
                        {
                            const int kb_len = __builtin_amdgcn_readfirstlane(min(kMixKB, bpr - b0));
                            stageMixA(rows, b0, kb_len);
                            if (!tail_up)
                            {
                                const DeviceNativeQuantisedMatrixDesc gd = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
                                runOneMatCold(gd, col, rows, b0, kb_len, accT, g_cb == 13u);
                            }
                            if (tail_up)
                            {
                                const DeviceNativeQuantisedMatrixDesc ud = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];
                                runOneMatCold(ud, col, rows, b0, kb_len, accT, u_cb == 13u);
                            }
                        }
                    }
                    auto *sEx = reinterpret_cast<float (*)[8][32]>(static_cast<void *>(smem.moe_iq2s.sA[wave]));
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int el32 = el & 31;
                    const int nc_out = n_dual * 2;
                    const int ecol = nc_out * 32 + el32;
                    #pragma unroll 1
                    for (int grp = 0; grp < 2; ++grp)
                    {
                        const int rbase = grp * 8;
                        if (rbase >= rows) break;
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        if (grp == 0) { staticFor<8>([&](auto R) { if (R.value < rows) sEx[half][R.value][el32] = accT[R.value]; }); }
                        else          { staticFor<8>([&](auto R) { if (8 + R.value < rows) sEx[half][R.value][el32] = accT[8 + R.value]; }); }
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const int glim = min(8, rows - rbase);
                        #pragma unroll 1
                        for (int r = half; r < glim; r += 2)
                            emitRowQ8(rbase + r, nc_out, ecol, el32, sEx[0][r][el32], sEx[1][r][el32]);
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
            }
            return true;
        }
#else
        const int n_chunks = __builtin_amdgcn_readfirstlane((2 * N + kMoEWave - 1) / kMoEWave);
        const int total_work = __builtin_amdgcn_readfirstlane(num_tiles * n_chunks);

        #pragma unroll 1
        while (true)
        {
            int wi = 0;
            if (lane == 0)
            {
                auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
                wi = atomicAdd(nt, 1);
            }
            wi = __builtin_amdgcn_readfirstlane(wi);
            if (wi >= total_work) break;

            const int nc = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) % static_cast<std::uint32_t>(n_chunks)));
            const int ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / static_cast<std::uint32_t>(n_chunks)));
            const std::uint32_t pt = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
            const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
            const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
            const int cnt = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
            const int off = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
            const int rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
            if (lane < rows)
            {
                const std::uint32_t orig_slot = static_cast<std::uint32_t>(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane]);
                const int src_row = static_cast<int>(orig_slot / static_cast<std::uint32_t>(top_k));
#if defined(__GFX9__)
                smem.moe_iq2s.sIdx[wave][lane] = src_row;
#else
                smem.moe.sIdx[wave][lane] = src_row;
#endif
            }
#if defined(__GFX9__)
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            __syncwarp();
#endif

            const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
            const DeviceNativeQuantisedMatrixDesc udesc = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];
            const bool is_up = kFusedHalfWave ? (lane >= 32) : ((nc * kMoEWave + lane) >= N);
            const int col = kFusedHalfWave
                ? (nc * 32 + (lane & 31))
                : (is_up ? (nc * kMoEWave + lane - N) : (nc * kMoEWave + lane));
            const bool owns = kFusedHalfWave ? true : ((nc * kMoEWave + lane) < 2 * N);
            const DeviceNativeQuantisedMatrixDesc sel = is_up ? udesc : gdesc;
            const std::uint8_t sel_cb = sel.codebook_id;
            if (owns && sel_cb != 13u && sel_cb != 15u) __builtin_trap();

            float acc[kMoETM];
            staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

            const auto *mq8 = reinterpret_cast<const int8_t *>(sb_const + inv.scratch_off[1]);
            const auto *msc = reinterpret_cast<const float *>(sb_const + inv.scratch_off[2]);
            std::uint32_t lin = static_cast<std::uint32_t>(col);

            #pragma unroll 1
            for (int b0 = 0; b0 < bpr; b0 += kMixKB)
            {
                const int kb_len = __builtin_amdgcn_readfirstlane(min(kMixKB, bpr - b0));
                const int total_m = rows * kb_len;
#if defined(__GFX9__)
                if (lane < total_m)
                {
                    const int kb0 = (kb_len == 4) ? (lane & 3) : (lane % kb_len);
                    const int r0i = (kb_len == 4) ? (lane >> 2) : (lane / kb_len);
                    const std::uint32_t alin =
                        static_cast<std::uint32_t>(smem.moe_iq2s.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) +
                        static_cast<std::uint32_t>(b0 + kb0);
                    const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                    const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                    smem.moe_iq2s.sA[wave][kb0].a[r0i][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                    smem.moe_iq2s.sA[wave][kb0].a[r0i][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                    smem.moe_iq2s.sScale[wave][kb0][r0i] = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                for (int idx = lane; idx < total_m; idx += kMoEWave)
                {
                    const int kb0 = idx % kb_len;
                    const int r0i = idx / kb_len;
                    const std::size_t alin =
                        static_cast<std::size_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::size_t>(bpr) +
                        static_cast<std::size_t>(b0 + kb0);
                    const int4 *ap = reinterpret_cast<const int4 *>(mq8 + alin * 32u);
                    smem.moe.sA[wave][kb0][r0i][0] = ap[0];
                    smem.moe.sA[wave][kb0][r0i][1] = ap[1];
                    smem.moe.sym.sScale[wave][kb0][r0i] = msc[alin];
                }
                __syncwarp();
#endif

                #pragma unroll 1
                for (int kb = 0; kb < kb_len; ++kb)
                {
                    const int b = b0 + kb;
                    int32_t w[8]{};
                    float wf_sc = 0.0f, wf_mn = 0.0f;
                    const bool is_cb13 = (sel_cb == 13u);
                    if (owns)
                    {
                        if (is_cb13)
                        {
                            FastWeightBlock<13> raw13{};
                            fetchFastWeightBlockPtrsU32<13, true, false>(
                                sel.payload, static_cast<const uint16_t *>(sel.scales),
                                static_cast<const uint16_t *>(sel.mins), sel.metadata_layout,
                                lin, static_cast<std::uint32_t>(b), uN, raw13);
#if defined(__GFX9__)
                            unpackFastWeightBlock<13, false, false, false, false, true, false>(
                                raw13, w, wf_sc, wf_mn, static_cast<const uint16_t *>(sel.mins), sel.metadata_layout,
                                lin, static_cast<std::uint32_t>(b), uN, false, 0u,
                                nullptr, iq2s_grid, smem.moe_iq2s.sGrid);
#else
                            unpackFastWeightBlock<13, false, false, false, false, false, false>(
                                raw13, w, wf_sc, wf_mn, static_cast<const uint16_t *>(sel.mins), sel.metadata_layout,
                                lin, static_cast<std::uint32_t>(b), uN, false, 0u,
                                nullptr, iq2s_grid, nullptr);
#endif
                        }
                        else
                        {
                            FastWeightBlock<15> raw15{};
                            fetchFastWeightBlockPtrsU32<15, true, false>(
                                sel.payload, static_cast<const uint16_t *>(sel.scales),
                                static_cast<const uint16_t *>(sel.mins), sel.metadata_layout,
                                lin, static_cast<std::uint32_t>(b), uN, raw15);
                            unpackFastWeightBlock<15, false, false, false, false, false, false>(
                                raw15, w, wf_sc, wf_mn, static_cast<const uint16_t *>(sel.mins), sel.metadata_layout,
                                lin, static_cast<std::uint32_t>(b), uN, false, 0u,
                                nullptr, iq2xxs_grid, nullptr);
                        }
                    }
                    lin += uN;

                    staticFor<kMoETM>([&](auto R) {
                        constexpr int r = R.value;
                        if (rows > r)
                        {
#if defined(__GFX9__)
                            const int4 a0 = smem.moe_iq2s.sA[wave][kb].a[r][0];
                            const int4 a1 = smem.moe_iq2s.sA[wave][kb].a[r][1];
                            const float sc_a = smem.moe_iq2s.sScale[wave][kb][r];
#else
                            const int4 a0 = smem.moe.sA[wave][kb][r][0];
                            const int4 a1 = smem.moe.sA[wave][kb][r][1];
                            const float sc_a = smem.moe.sym.sScale[wave][kb][r];
#endif
                            int32_t dlo = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                            dlo = rocm_integer_contract::signedDot4(a0.y, w[1], dlo);
                            dlo = rocm_integer_contract::signedDot4(a0.z, w[2], dlo);
                            dlo = rocm_integer_contract::signedDot4(a0.w, w[3], dlo);
                            int32_t dhi = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                            dhi = rocm_integer_contract::signedDot4(a1.y, w[5], dhi);
                            dhi = rocm_integer_contract::signedDot4(a1.z, w[6], dhi);
                            dhi = rocm_integer_contract::signedDot4(a1.w, w[7], dhi);
                            if (is_cb13)
                            {
                                acc[r] = fmaf(sc_a * wf_sc, static_cast<float>(dlo), acc[r]);
                                acc[r] = fmaf(sc_a * wf_mn, static_cast<float>(dhi), acc[r]);
                            }
                            else
                            {
                                acc[r] = fmaf(sc_a * wf_sc, static_cast<float>(dlo + dhi), acc[r]);
                            }
                        }
                    });
                }
            }

            if constexpr (kFusedHalfWave)
            {
#if defined(__GFX9__)
                std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
                const int bpr_n = N >> 5;
                const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                const std::size_t q8_bytes = align64(max_slots * N);
                const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
                auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                auto *sEx = reinterpret_cast<float (*)[8][32]>(static_cast<void *>(smem.moe_iq2s.sA[wave]));
                const int el = freshTid() & 63;
                const int half = el >> 5;
                const int l32 = el & 31;
                const int ecol = nc * 32 + l32;
                #pragma unroll 1
                for (int grp = 0; grp < 2; ++grp)
                {
                    const int rbase = grp * 8;
                    if (rbase >= rows) break;
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    if (grp == 0)
                    {
                        staticFor<8>([&](auto R) { if (R.value < rows) sEx[half][R.value][l32] = acc[R.value]; });
                    }
                    else
                    {
                        staticFor<8>([&](auto R) { if (8 + R.value < rows) sEx[half][R.value][l32] = acc[8 + R.value]; });
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    const int glim = min(8, rows - rbase);
                    #pragma unroll 1
                    for (int r = half; r < glim; r += 2)
                    {
                        const float g = sEx[0][r][l32];
                        const float u = sEx[1][r][l32];
                        const float val = (g / (1.0f + __expf(-g))) * u;
                        float amax = fabsf(val);
                        amax = fmaxf(amax, fastXorF32<16>(amax));
                        amax = fmaxf(amax, fastXorF32<8>(amax));
                        amax = fmaxf(amax, fastXorF32<4>(amax));
                        amax = fmaxf(amax, fastXorF32<2>(amax));
                        amax = fmaxf(amax, fastXorF32<1>(amax));
                        const float sc = fastCanonicalQ8Scale(amax);
                        const float inv_s = exactNormalRcp(sc);
                        const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv_s));
                        std::int32_t s = static_cast<std::int32_t>(q);
                        s += fastXorI32<16>(s);
                        s += fastXorI32<8>(s);
                        s += fastXorI32<4>(s);
                        s += fastXorI32<2>(s);
                        s += fastXorI32<1>(s);
                        const std::size_t slot = static_cast<std::size_t>(off + frow + rbase + r);
                        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                        const std::uint32_t b0v = static_cast<std::uint32_t>(qi);
                        const std::uint32_t b1v = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                        const std::uint32_t b2v = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                        const std::uint32_t b3v = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                        if ((l32 & 3) == 0)
                            *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) = b0v | (b1v << 8) | (b2v << 16) | (b3v << 24);
                        if (l32 == 0)
                        {
                            const std::size_t blk = slot * bpr_n + nc;
                            act_sc[blk] = sc;
                            act_sm[blk] = s;
                        }
                    }
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
            }
            else if (owns)
            {
                auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                const std::size_t gu_bytes = align64(static_cast<std::size_t>(inv.row_capacity) * top_k * N * sizeof(float));
                float *dst = reinterpret_cast<float *>(sb + inv.scratch_off[23] + (is_up ? gu_bytes : 0u));
                staticFor<kMoETM>([&](auto R) {
                    if (R.value < rows)
                        dst[static_cast<std::size_t>(off + frow + R.value) * N + col] = acc[R.value];
                });
            }
        }
        return kFusedHalfWave;
#endif
    }

    // =========================================================================
    // Compile-Time Specialized Q2_K (10, DualAsym) & IQ1_M (17, IQ1M) Decoders
    // =========================================================================
    struct SpecialDecodedBlock
    {
        int32_t w[8];
        float s_lo;
        float s_hi;
        float m_lo;
        float m_hi;
        std::uint16_t iq1m_qh;
    };

    template <int CB>
    __device__ __forceinline__ SpecialDecodedBlock decodeSpecialWeightBlock(
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::uint32_t blk,
        std::uint32_t col,
        std::uint32_t uN,
        const std::uint64_t *iq1s_grid) noexcept
    {
        static_assert(CB == 10 || CB == 17);
        SpecialDecodedBlock out{};
        const std::uint32_t lin = blk * uN + col;
        const std::uint8_t layout = desc.metadata_layout;
        const bool coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                            ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        if constexpr (CB == 10)
        {
            (void)iq1s_grid;
            const uint2 v = loadSAddrU2(desc.payload, lin * 8u);
            const std::uint32_t words[2] = {v.x, v.y};
            #pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                    out.w[half * 4 + g] = static_cast<int32_t>((words[half] >> (g * 2)) & 0x03030303u);
            }
            if (coded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t byte_off = (bshift + (lin << 4u)) >> 3u;
                const std::uint32_t code = (loadSAddrU32Unaligned(desc.scales, byte_off) >> (bshift & 7u)) & 0xFFFFu;
                const std::uint32_t sb_idx = ((blk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3u) * uN + col;
                const std::uint32_t sb_word = loadSAddrU32(desc.mins, sb_idx * 4u);
                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16u)));
                const std::uint32_t lo = code & 0xFFu;
                const std::uint32_t hi = (code >> 8u) & 0xFFu;
                out.s_lo = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(d * static_cast<float>(lo & 15u))));
                out.s_hi = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(d * static_cast<float>(hi & 15u))));
                out.m_lo = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits((-dmin) * static_cast<float>(lo >> 4u))));
                out.m_hi = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits((-dmin) * static_cast<float>(hi >> 4u))));
            }
            else
            {
                out.s_lo = __half2float(__ushort_as_half(loadSAddrU16(desc.scales, lin * 2u)));
                out.s_hi = __half2float(__ushort_as_half(loadSAddrU16(desc.mins, lin * 2u)));
                const std::uint32_t em = desc.emins ? loadSAddrU32(desc.emins, lin * 4u) : 0u;
                out.m_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(em & 0xFFFFu)));
                out.m_hi = __half2float(__ushort_as_half(static_cast<std::uint16_t>(em >> 16u)));
            }
        }
        else // CB == 17 (IQ1_M)
        {
            const std::uint32_t off_p = (lin << 2u) + (lin << 1u);
            const std::uint32_t p_lo = loadSAddrU32Unaligned(desc.payload, off_p);
            const std::uint16_t qh = loadSAddrU16(desc.payload, off_p + 4u);
            out.iq1m_qh = qh;
            const std::uint32_t qh0 = qh & 0xFFu;
            const std::uint32_t qh1 = (qh >> 8u) & 0xFFu;
            const std::uint32_t idxs[4] = {
                (p_lo & 0xFFu) | ((qh0 & 7u) << 8u),
                ((p_lo >> 8u) & 0xFFu) | (((qh0 >> 4u) & 7u) << 8u),
                ((p_lo >> 16u) & 0xFFu) | ((qh1 & 7u) << 8u),
                ((p_lo >> 24u) & 0xFFu) | (((qh1 >> 4u) & 7u) << 8u)
            };
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const uint2 g8 = loadSAddrU2(iq1s_grid, idxs[l] * 8u);
                out.w[l * 2] = static_cast<int32_t>(g8.x);
                out.w[l * 2 + 1] = static_cast<int32_t>(g8.y);
            }
            if (coded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t bit = bshift + (lin << 2u) + (lin << 1u);
                const std::uint32_t code = (loadSAddrU16Unaligned(desc.scales, bit >> 3u) >> (bit & 7u)) & 63u;
                const std::uint32_t sb_idx = ((blk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3u) * uN + col;
                const float d = __half2float(__ushort_as_half(loadSAddrU16(desc.mins, sb_idx * 2u)));
                out.s_lo = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(
                    d * static_cast<float>(2u * (code & 7u) + 1u))));
                out.s_hi = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(
                    d * static_cast<float>(2u * ((code >> 3u) & 7u) + 1u))));
            }
            else
            {
                out.s_lo = __half2float(__ushort_as_half(loadSAddrU16(desc.scales, lin * 2u)));
                out.s_hi = __half2float(__ushort_as_half(loadSAddrU16(desc.mins, lin * 2u)));
            }
        }
        return out;
    }

    template <int CB>
    __device__ __forceinline__ float specialBlockContribution(
        const int4 a0, const int4 a1, float a_scale, const SpecialDecodedBlock &blk) noexcept
    {
        static_assert(CB == 10 || CB == 17);
        int32_t dlo = rocm_integer_contract::signedDot4(a0.x, blk.w[0], 0);
        dlo = rocm_integer_contract::signedDot4(a0.y, blk.w[1], dlo);
        dlo = rocm_integer_contract::signedDot4(a0.z, blk.w[2], dlo);
        dlo = rocm_integer_contract::signedDot4(a0.w, blk.w[3], dlo);
        int32_t dhi = rocm_integer_contract::signedDot4(a1.x, blk.w[4], 0);
        dhi = rocm_integer_contract::signedDot4(a1.y, blk.w[5], dhi);
        dhi = rocm_integer_contract::signedDot4(a1.z, blk.w[6], dhi);
        dhi = rocm_integer_contract::signedDot4(a1.w, blk.w[7], dhi);
        constexpr std::int32_t ones = 0x01010101;
        const std::int32_t sg0 = rocm_integer_contract::signedDot4(a0.y, ones, rocm_integer_contract::signedDot4(a0.x, ones, 0));
        const std::int32_t sg1 = rocm_integer_contract::signedDot4(a0.w, ones, rocm_integer_contract::signedDot4(a0.z, ones, 0));
        const std::int32_t sg2 = rocm_integer_contract::signedDot4(a1.y, ones, rocm_integer_contract::signedDot4(a1.x, ones, 0));
        const std::int32_t sg3 = rocm_integer_contract::signedDot4(a1.w, ones, rocm_integer_contract::signedDot4(a1.z, ones, 0));
        const float base = device_native_quantised_contract::dualScaleBlock(dlo, dhi, blk.s_lo, blk.s_hi, a_scale);
        if constexpr (CB == 10)
        {
            return device_native_quantised_contract::accumulate(
                base, device_native_quantised_contract::dualScaleCorrection(
                    sg0 + sg1, sg2 + sg3, blk.m_lo, blk.m_hi, a_scale));
        }
        else
        {
            constexpr float kIQ1MDelta = 0.125f;
            const std::uint8_t qh0 = static_cast<std::uint8_t>(blk.iq1m_qh & 0xFFu);
            const std::uint8_t qh1 = static_cast<std::uint8_t>((blk.iq1m_qh >> 8u) & 0xFFu);
            const float d0 = (qh0 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
            const float d1 = (qh0 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
            const float d2 = (qh1 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta;
            const float d3 = (qh1 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta;
            return device_native_quantised_contract::accumulate(
                base, device_native_quantised_contract::iq1MDeltaCorrection(
                    sg0, sg1, sg2, sg3, d0, d1, d2, d3, blk.s_lo, blk.s_hi, a_scale));
        }
    }

    template <bool ShortChunk, int GateUpCB>
    __device__ __forceinline__ bool phase6bRoutedGateUpSpecial(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles)
    {
        (void)ShortChunk;
        static_assert(GateUpCB == 10 || GateUpCB == 17);
#if defined(__GFX9__)
        constexpr bool kFusedHalfWave = true;
#else
        constexpr bool kFusedHalfWave = false;
#endif
        if (num_tiles <= 0) return kFusedHalfWave;
        bank_experts = readfirstlanePtr(bank_experts);
        const std::uint64_t *iq1s_grid = (GateUpCB == 17) ? readfirstlanePtr(inv.iq_tables.iq1s) : nullptr;
        const int N = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int K = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const auto *sb_const = static_cast<const std::uint8_t *>(inv.scratch);
        const int tid = freshTid();
        const int wave = __builtin_amdgcn_readfirstlane(tid / kMoEWave);
        const int lane = tid % kMoEWave;
        const int n_chunks = kFusedHalfWave
            ? __builtin_amdgcn_readfirstlane(N >> 5)
            : __builtin_amdgcn_readfirstlane((2 * N + kMoEWave - 1) / kMoEWave);
        const int total_work = __builtin_amdgcn_readfirstlane(num_tiles * n_chunks);
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

        #pragma unroll 1
        while (true)
        {
            int wi = 0;
            if (lane == 0)
            {
                auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
                wi = atomicAdd(nt, 1);
            }
            wi = __builtin_amdgcn_readfirstlane(wi);
            if (wi >= total_work) break;

            const int nc = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) % static_cast<std::uint32_t>(n_chunks)));
            const int ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / static_cast<std::uint32_t>(n_chunks)));
            const std::uint32_t pt = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
            const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
            const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
            const int cnt = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
            const int off = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
            const int rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
            if (lane < rows)
            {
                const std::uint32_t orig_slot = static_cast<std::uint32_t>(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane]);
                smem.moe.sIdx[wave][lane] = static_cast<int>(orig_slot / static_cast<std::uint32_t>(top_k));
            }
#if defined(__GFX9__)
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            __syncwarp();
#endif

            const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
            const DeviceNativeQuantisedMatrixDesc udesc = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];
            const bool is_up = kFusedHalfWave ? (lane >= 32) : ((nc * kMoEWave + lane) >= N);
            const int col = kFusedHalfWave
                ? (nc * 32 + (lane & 31))
                : (is_up ? (nc * kMoEWave + lane - N) : (nc * kMoEWave + lane));
            const bool owns = kFusedHalfWave ? true : ((nc * kMoEWave + lane) < 2 * N);
            const DeviceNativeQuantisedMatrixDesc sel = is_up ? udesc : gdesc;
            if (owns && sel.codebook_id != GateUpCB) __builtin_trap();

            float acc[kMoETM];
            staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

            const auto *mq8 = reinterpret_cast<const int8_t *>(sb_const + inv.scratch_off[1]);
            const auto *msc = reinterpret_cast<const float *>(sb_const + inv.scratch_off[2]);

            #pragma unroll 1
            for (int b0 = 0; b0 < bpr; b0 += kMoEGUKB)
            {
                const int kb_len = __builtin_amdgcn_readfirstlane(min(kMoEGUKB, bpr - b0));
                const int total_m = rows * kb_len;
#if defined(__GFX9__)
                for (int idx = lane; idx < total_m; idx += 64)
                {
                    const int kb0 = (kb_len == 8) ? (idx & 7) : (idx % kb_len);
                    const int r0i = (kb_len == 8) ? (idx >> 3) : (idx / kb_len);
                    const std::uint32_t alin =
                        static_cast<std::uint32_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) +
                        static_cast<std::uint32_t>(b0 + kb0);
                    const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                    const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                    smem.moe.sA[wave][kb0].a[r0i][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                    smem.moe.sA[wave][kb0].a[r0i][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                    smem.moe.sym.sScale[wave][kb0][r0i] = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                for (int idx = lane; idx < total_m; idx += kMoEWave)
                {
                    const int kb0 = idx % kb_len;
                    const int r0i = idx / kb_len;
                    const std::size_t alin =
                        static_cast<std::size_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::size_t>(bpr) +
                        static_cast<std::size_t>(b0 + kb0);
                    const int4 *ap = reinterpret_cast<const int4 *>(mq8 + alin * 32u);
                    smem.moe.sA[wave][kb0][r0i][0] = ap[0];
                    smem.moe.sA[wave][kb0][r0i][1] = ap[1];
                    smem.moe.sym.sScale[wave][kb0][r0i] = msc[alin];
                }
                __syncwarp();
#endif
                if (owns)
                {
                    #pragma unroll 1
                    for (int kb = 0; kb < kb_len; ++kb)
                    {
                        const SpecialDecodedBlock blk = decodeSpecialWeightBlock<GateUpCB>(
                            sel, static_cast<std::uint32_t>(b0 + kb), static_cast<std::uint32_t>(col), uN, iq1s_grid);
                        staticFor<kMoETM>([&](auto R) {
                            constexpr int r = R.value;
                            if (rows > r)
                            {
#if defined(__GFX9__)
                                const int4 a0 = smem.moe.sA[wave][kb].a[r][0];
                                const int4 a1 = smem.moe.sA[wave][kb].a[r][1];
#else
                                const int4 a0 = smem.moe.sA[wave][kb][r][0];
                                const int4 a1 = smem.moe.sA[wave][kb][r][1];
#endif
                                const float sc_a = smem.moe.sym.sScale[wave][kb][r];
                                acc[r] = device_fp32_contract::add(acc[r], specialBlockContribution<GateUpCB>(a0, a1, sc_a, blk));
                            }
                        });
                    }
                }
#if defined(__GFX9__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                __syncwarp();
#endif
            }

            if constexpr (kFusedHalfWave)
            {
#if defined(__GFX9__)
                auto *sEx = reinterpret_cast<float (*)[16][32]>(static_cast<void *>(smem.moe.sA[wave]));
                const int el = freshTid() & 63;
                const int half = el >> 5;
                const int l32 = el & 31;
                const int ecol = nc * 32 + l32;
                const int bpr_n = N >> 5;
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                staticFor<kMoETM>([&](auto R) { if (R.value < rows) sEx[half][R.value][l32] = acc[R.value]; });
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
                const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                const std::size_t q8_bytes = align64(max_slots * N);
                const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
                auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);

                #pragma unroll 1
                for (int r = half; r < rows; r += 2)
                {
                    const float g = sEx[0][r][l32];
                    const float u = sEx[1][r][l32];
                    const float val = (g / (1.0f + __expf(-g))) * u;
                    float amax = fabsf(val);
                    amax = fmaxf(amax, fastXorF32<16>(amax));
                    amax = fmaxf(amax, fastXorF32<8>(amax));
                    amax = fmaxf(amax, fastXorF32<4>(amax));
                    amax = fmaxf(amax, fastXorF32<2>(amax));
                    amax = fmaxf(amax, fastXorF32<1>(amax));
                    const float sc = fastCanonicalQ8Scale(amax);
                    const float inv_s = exactNormalRcp(sc);
                    const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv_s));
                    std::int32_t s = static_cast<std::int32_t>(q);
                    s += fastXorI32<16>(s);
                    s += fastXorI32<8>(s);
                    s += fastXorI32<4>(s);
                    s += fastXorI32<2>(s);
                    s += fastXorI32<1>(s);
                    const std::size_t slot = static_cast<std::size_t>(off + frow + r);
                    const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                    const std::uint32_t b0v = static_cast<std::uint32_t>(qi);
                    const std::uint32_t b1v = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                    const std::uint32_t b2v = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                    const std::uint32_t b3v = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                    if ((l32 & 3) == 0)
                        *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) = b0v | (b1v << 8) | (b2v << 16) | (b3v << 24);
                    if (l32 == 0)
                    {
                        const std::size_t blk_i = slot * bpr_n + nc;
                        act_sc[blk_i] = sc;
                        act_sm[blk_i] = s;
                    }
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
            }
            else if (owns)
            {
                auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                const std::size_t gu_bytes = align64(static_cast<std::size_t>(inv.row_capacity) * top_k * N * sizeof(float));
                float *dst = reinterpret_cast<float *>(sb + inv.scratch_off[23] + (is_up ? gu_bytes : 0u));
                staticFor<kMoETM>([&](auto R) {
                    if (R.value < rows)
                        dst[static_cast<std::size_t>(off + frow + R.value) * N + col] = acc[R.value];
                });
            }
        }
        return kFusedHalfWave;
    }

    template <bool ShortChunk, int DownCB>
    __device__ __forceinline__ void phase8RoutedDownSpecial(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles_16,
        int num_tiles_24)
    {
        (void)ShortChunk; (void)num_tiles_24;
        static_assert(DownCB == 10 || DownCB == 17);
        if (num_tiles_16 <= 0) return;
        bank_experts = readfirstlanePtr(bank_experts);
        const std::uint64_t *iq1s_grid = (DownCB == 17) ? readfirstlanePtr(inv.iq_tables.iq1s) : nullptr;
        const int N = inv.hidden;
        const int K = inv.routed_intermediate;
        const int bpr = K >> 5;
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
        const int kDownChunkCols = kThreads * 5;
        const int n_col_chunks = (N + kDownChunkCols - 1) / kDownChunkCols;
        const int total_work = num_tiles_16 * n_col_chunks;

        #pragma unroll 1
        while (true)
        {
            const int tid0 = freshTid();
            if (tid0 == 0)
            {
                auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]) + 1;
                smem.moe_dn.ti = atomicAdd(nt, 1);
            }
            __syncthreads();
            const int wi = __builtin_amdgcn_readfirstlane(smem.moe_dn.ti);
            if (wi >= total_work) break;

            const int cc = wi % n_col_chunks;
            const int ti = wi / n_col_chunks;
            const int col_start = cc * kDownChunkCols;
            const int col_end = min(N, col_start + kDownChunkCols);

            auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
            const std::uint32_t pt = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::uint32_t *>(sb + inv.scratch_off[16])[ti]);
            const int eid = static_cast<int>(pt & 0xFFFFu);
            const int frow = static_cast<int>(pt >> 16u);
            const int cnt = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[13])[eid]);
            const int off = __builtin_amdgcn_readfirstlane(
                reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[14])[eid]);
            const int rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
            if (tid0 < rows)
            {
                const int orig_slot = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[17])[off + frow + tid0];
                smem.moe_dn.sSlot[tid0] = orig_slot;
                if (!inv.route_partials_internal_fp16)
                    smem.moe_dn.sW[tid0] = inv.route_partials_unweighted ? 1.0f : inv.routing_weights_out[orig_slot];
            }
            const DeviceNativeQuantisedMatrixDesc desc = bank_experts ? bank_experts[eid].down : inv.direct_down_descs[eid];
            if (desc.codebook_id != DownCB) __builtin_trap();

            const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
            const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, K);
            const std::size_t q8_bytes = align64(max_slots * K);
            const auto *b2 = sb + inv.scratch_off[23];
            const auto *act_q8 = reinterpret_cast<const int8_t *>(b2 + 2u * gu_bytes);
            const auto *act_scales = reinterpret_cast<const float *>(b2 + 2u * gu_bytes + q8_bytes);
            const bool preload_all = (bpr <= kMoEKB);

            if (preload_all)
            {
                const int total_m = rows * bpr;
                for (int idx = tid0; idx < total_m; idx += kThreads)
                {
                    const int kb = idx % bpr;
                    const int r = idx / bpr;
                    const std::size_t alin = static_cast<std::size_t>(off + frow + r) * bpr + kb;
                    const int4 *ap = reinterpret_cast<const int4 *>(act_q8 + alin * 32u);
                    smem.moe_dn.sA[kb].a[r][0] = ap[0];
                    smem.moe_dn.sA[kb].a[r][1] = ap[1];
                    smem.moe_dn.sMeta[kb][r] = make_float2(act_scales[alin], 0.0f);
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (int col0 = col_start; col0 < col_end; col0 += kThreads)
            {
                const int tid = freshTid();
                const int col = col0 + tid;
                const bool owns = (col < col_end);
                float acc[kMoETM];
                staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

                if (preload_all)
                {
                    if (owns && bpr > 0)
                    {
                        #pragma unroll 1
                        for (int kb = 0; kb < bpr; ++kb)
                        {
                            const SpecialDecodedBlock blk = decodeSpecialWeightBlock<DownCB>(
                                desc, static_cast<std::uint32_t>(kb), static_cast<std::uint32_t>(col), uN, iq1s_grid);
                            staticFor<kMoETM>([&](auto R) {
                                constexpr int r = R.value;
                                if (r < rows)
                                {
                                    acc[r] = device_fp32_contract::add(
                                        acc[r], specialBlockContribution<DownCB>(
                                            smem.moe_dn.sA[kb].a[r][0], smem.moe_dn.sA[kb].a[r][1],
                                            smem.moe_dn.sMeta[kb][r].x, blk));
                                }
                            });
                        }
                    }
                }
                else
                {
                    #pragma unroll 1
                    for (int b0 = 0; b0 < bpr; b0 += kMoEKB)
                    {
                        const int kb_len = min(kMoEKB, bpr - b0);
                        const int total_m = rows * kb_len;
                        for (int idx = tid; idx < total_m; idx += kThreads)
                        {
                            const int kb = idx % kb_len;
                            const int r = idx / kb_len;
                            const std::size_t alin = static_cast<std::size_t>(off + frow + r) * bpr + (b0 + kb);
                            const int4 *ap = reinterpret_cast<const int4 *>(act_q8 + alin * 32u);
                            smem.moe_dn.sA[kb].a[r][0] = ap[0];
                            smem.moe_dn.sA[kb].a[r][1] = ap[1];
                            smem.moe_dn.sMeta[kb][r] = make_float2(act_scales[alin], 0.0f);
                        }
                        __syncthreads();
                        if (owns)
                        {
                            #pragma unroll 1
                            for (int kb = 0; kb < kb_len; ++kb)
                            {
                                const SpecialDecodedBlock blk = decodeSpecialWeightBlock<DownCB>(
                                    desc, static_cast<std::uint32_t>(b0 + kb), static_cast<std::uint32_t>(col), uN, iq1s_grid);
                                staticFor<kMoETM>([&](auto R) {
                                    constexpr int r = R.value;
                                    if (r < rows)
                                    {
                                        acc[r] = device_fp32_contract::add(
                                            acc[r], specialBlockContribution<DownCB>(
                                                smem.moe_dn.sA[kb].a[r][0], smem.moe_dn.sA[kb].a[r][1],
                                                smem.moe_dn.sMeta[kb][r].x, blk));
                                    }
                                });
                            }
                        }
                        __syncthreads();
                    }
                }

                if (owns)
                {
                    __asm__ volatile("" ::: "memory");
                    if (inv.route_partials_internal_fp16)
                    {
                        auto *rp_h = reinterpret_cast<std::uint16_t *>(inv.route_partials);
                        staticFor<kMoETM>([&](auto R) {
                            if (R.value < rows)
                            {
                                const int orig_slot = smem.moe_dn.sSlot[R.value];
                                const __half hv = __float2half_rn(acc[R.value]);
                                std::uint16_t bits;
                                std::memcpy(&bits, &hv, sizeof(bits));
                                __builtin_nontemporal_store(bits, &rp_h[static_cast<std::size_t>(orig_slot) * N + col]);
                            }
                        });
                    }
                    else
                    {
                        staticFor<kMoETM>([&](auto R) {
                            if (R.value < rows)
                            {
                                const int orig_slot = smem.moe_dn.sSlot[R.value];
                                const float rw = smem.moe_dn.sW[R.value];
                                const float val = device_fp32_contract::multiply(acc[R.value], rw);
                                __builtin_nontemporal_store(val, &inv.route_partials[static_cast<std::size_t>(orig_slot) * N + col]);
                            }
                        });
                    }
                }
            }
            __syncthreads();
        }
    }
