// Universal all-19-codebook routed MoE GateUp & Down phases.
// Included ONLY by ROCmRetainedPrefillHCFFNShardGen.hip.
    template <bool ShortChunk>
    __device__ __forceinline__ bool phase6bRoutedGateUpGen(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        PrefillDecoder &decoder,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles)
    {
#if defined(__GFX9__)
        constexpr bool kFusedHalfWave = true;
#else
        constexpr bool kFusedHalfWave = false;
#endif
        if (num_tiles <= 0) return kFusedHalfWave;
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

            const int nc = __builtin_amdgcn_readfirstlane(wi % n_chunks);
            const int ti = __builtin_amdgcn_readfirstlane(wi / n_chunks);
            int eid, frow, off, rows;
            {
                const std::uint32_t pt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
                eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
                frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
                const int cnt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
                off = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
                rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
                if (lane < rows)
                    smem.moe.sIdx[wave][lane] = reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane] / top_k;
            }
#if defined(__GFX9__)
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            __syncwarp();
#endif

            const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
            const DeviceNativeQuantisedMatrixDesc udesc = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];

            {
                // Universal all-19-codebook LDS-staged Gate+Up (16x weight & decode reuse,
                // hoisted kind, burst KB=8 GFX9 staging, 2-row interleaved branchless v_dot4,
                // plus fused HalfWave SwiGLU+Q8_0+A_sum on GFX9 eliminating 13.1MB/layer HBM!).
                const bool is_up = kFusedHalfWave ? (lane >= 32) : ((nc * kMoEWave + lane) >= N);
                const int col = kFusedHalfWave
                    ? (nc * 32 + (lane & 31))
                    : (is_up ? (nc * kMoEWave + lane - N) : (nc * kMoEWave + lane));
                const bool owns = kFusedHalfWave ? true : ((nc * kMoEWave + lane) < 2 * N);
                const DeviceNativeQuantisedMatrixDesc desc = is_up ? udesc : gdesc;
                const std::uint32_t gkind = __builtin_amdgcn_readfirstlane(
                    prefill_universal::codebookContributionKind(gdesc.codebook_id));
                const std::uint32_t ukind = __builtin_amdgcn_readfirstlane(
                    prefill_universal::codebookContributionKind(udesc.codebook_id));
                const std::uint32_t kind = is_up ? ukind : gkind;
                const bool need_sum = (gkind == prefill_universal::kKindSingleAsym ||
                                       ukind == prefill_universal::kKindSingleAsym);

                auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                const auto *mq8 = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[1]);
                const auto *msc = reinterpret_cast<const float *>(sb + inv.scratch_off[2]);
                const auto *msm = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[3]);

                float acc[kMoETM];
                staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

                #pragma unroll 1
                for (int b0 = 0; b0 < bpr; b0 += kMoEGUKB)
                {
                    const int kb_len = __builtin_amdgcn_readfirstlane(min(kMoEGUKB, bpr - b0));
                    const int total_m = rows * kb_len;
#if defined(__GFX9__)
                    {
                        const int slane = freshTid() & 63;
                        int4 p0_0{}, p1_0{}, p0_1{}, p1_1{};
                        float sc0 = 0.0f, sc1 = 0.0f;
                        std::int32_t sm0 = 0, sm1 = 0;
                        int kb0 = 0, r0i = 0, kb1 = 0, r1i = 0;
                        const bool v0 = (slane < total_m);
                        const bool v1 = (slane + 64 < total_m);
                        if (v0)
                        {
                            kb0 = (kb_len == 8) ? (slane & 7) : (slane % kb_len);
                            r0i = (kb_len == 8) ? (slane >> 3) : (slane / kb_len);
                            const std::uint32_t alin =
                                static_cast<std::uint32_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) +
                                static_cast<std::uint32_t>(b0 + kb0);
                            const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                            const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                            p0_0 = make_int4(u0.x, u0.y, u0.z, u0.w);
                            p1_0 = make_int4(u1.x, u1.y, u1.z, u1.w);
                            sc0 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                            if (need_sum)
                                sm0 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                        }
                        if (v1)
                        {
                            const int i1 = slane + 64;
                            kb1 = (kb_len == 8) ? (i1 & 7) : (i1 % kb_len);
                            r1i = (kb_len == 8) ? (i1 >> 3) : (i1 / kb_len);
                            const std::uint32_t alin =
                                static_cast<std::uint32_t>(smem.moe.sIdx[wave][r1i]) * static_cast<std::uint32_t>(bpr) +
                                static_cast<std::uint32_t>(b0 + kb1);
                            const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                            const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                            p0_1 = make_int4(u0.x, u0.y, u0.z, u0.w);
                            p1_1 = make_int4(u1.x, u1.y, u1.z, u1.w);
                            sc1 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                            if (need_sum)
                                sm1 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                        }
                        if (v0)
                        {
                            smem.moe.sA[wave][kb0].a[r0i][0] = p0_0;
                            smem.moe.sA[wave][kb0].a[r0i][1] = p1_0;
                            smem.moe.sMeta[wave][kb0][r0i] = make_float2(sc0, static_cast<float>(sm0));
                        }
                        if (v1)
                        {
                            smem.moe.sA[wave][kb1].a[r1i][0] = p0_1;
                            smem.moe.sA[wave][kb1].a[r1i][1] = p1_1;
                            smem.moe.sMeta[wave][kb1][r1i] = make_float2(sc1, static_cast<float>(sm1));
                        }
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                    for (int idx = lane; idx < total_m; idx += kMoEWave)
                    {
                        const int kb = (kb_len == kMoEGUKB) ? (idx & (kMoEGUKB - 1)) : (idx % kb_len);
                        const int r_i = (kb_len == kMoEGUKB) ? (idx / kMoEGUKB) : (idx / kb_len);
                        const std::size_t alin =
                            static_cast<std::size_t>(smem.moe.sIdx[wave][r_i]) * static_cast<std::size_t>(bpr) +
                            static_cast<std::size_t>(b0 + kb);
                        const int4 *ap = reinterpret_cast<const int4 *>(mq8 + alin * 32u);
                        smem.moe.sA[wave][kb][r_i][0] = ap[0];
                        smem.moe.sA[wave][kb][r_i][1] = ap[1];
                        smem.moe.sMeta[wave][kb][r_i] = make_float2(
                            msc[alin], need_sum ? static_cast<float>(msm[alin]) : 0.0f);
                    }
                    __syncwarp();
#endif

                    if (owns && kb_len > 0)
                    {
                        #pragma unroll 1
                        for (int kb = 0; kb < kb_len; ++kb)
                        {
                            const prefill_universal::UniversalDecodedBlock blk =
                                prefill_universal::decodeUniversalWeightBlock<true, false>(
                                    decoder, desc, static_cast<std::uint32_t>(b0 + kb),
                                    static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                            prefill_universal::universalAccumulateRows<kMoETM>(
                                acc, rows, blk, kind,
                                [&](int r) __attribute__((always_inline)) -> int4 {
#if defined(__GFX9__)
                                    return smem.moe.sA[wave][kb].a[r][0];
#else
                                    return smem.moe.sA[wave][kb][r][0];
#endif
                                },
                                [&](int r) __attribute__((always_inline)) -> int4 {
#if defined(__GFX9__)
                                    return smem.moe.sA[wave][kb].a[r][1];
#else
                                    return smem.moe.sA[wave][kb][r][1];
#endif
                                },
                                [&](int r) __attribute__((always_inline)) -> float2 {
                                    return smem.moe.sMeta[wave][kb][r];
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
                    auto *sEx = reinterpret_cast<float (*)[16][32]>(smem.moe.sA[wave]);
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int l32 = el & 31;
                    const int ecol = nc * 32 + l32;
                    const int bpr_n = N >> 5;
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    staticFor<kMoETM>([&](auto R) {
                        if (R.value < rows) sEx[half][R.value][l32] = acc[R.value];
                    });
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                    const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                    const std::size_t q8_bytes = align64(max_slots * N);
                    const std::size_t sc_bytes = align64(max_slots * (N >> 5) * sizeof(float));
                    auto *b2 = sb + inv.scratch_off[23];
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
                            *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) =
                                b0v | (b1v << 8) | (b2v << 16) | (b3v << 24);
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
                    __asm__ volatile("" ::: "memory");
                    const std::size_t gu_bytes = align64(static_cast<std::size_t>(inv.row_capacity) * top_k * N * sizeof(float));
                    float *dst = reinterpret_cast<float *>(sb + inv.scratch_off[23] + (is_up ? gu_bytes : 0u));
                    staticFor<kMoETM>([&](auto R) {
                        if (R.value < rows)
                            dst[static_cast<std::size_t>(off + frow + R.value) * N + col] = acc[R.value];
                    });
                }
            }
        }
        return kFusedHalfWave;
    }

    template <bool ShortChunk>
    __device__ __forceinline__ void phase8RoutedDownGen(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        PrefillDecoder &decoder,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles_16,
        int num_tiles_24)
    {
        (void)num_tiles_24;
        const int N = inv.hidden;
        const int K = inv.routed_intermediate;
        const int bpr = K >> 5;
        const bool use_tm24 = false;
        const int num_tiles = use_tm24 ? num_tiles_24 : num_tiles_16;
        if (num_tiles <= 0) return;
        const std::size_t tile_stride = static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.top_k) +
                                        static_cast<std::size_t>(inv.num_experts);
        // 1280 cols/work-item (5x256): cuts act_q8 staging from 5x(C1)/10x(C2) -> 2x while preserving full grid balance!
        const int kDownChunkCols = kThreads * 5;
        const int n_col_chunks = (N + kDownChunkCols - 1) / kDownChunkCols;
        const int total_work = num_tiles * n_col_chunks;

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

            constexpr int kFastTM = kMoETM;
            const int cur_tm = use_tm24 ? kFastTM : kMoETM;
            int eid, frow, off, rows;
            {
                auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
                const auto *tiles_ptr = reinterpret_cast<const std::uint32_t *>(sb + inv.scratch_off[16]) +
                                        (use_tm24 ? tile_stride : 0u);
                const std::uint32_t pt = __builtin_amdgcn_readfirstlane(tiles_ptr[ti]);
                eid = static_cast<int>(pt & 0xFFFFu);
                frow = static_cast<int>(pt >> 16u);
                const int cnt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[13])[eid]);
                off = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[14])[eid]);
                rows = __builtin_amdgcn_readfirstlane(min(cur_tm, cnt - frow));
                if (tid0 < rows)
                {
                    const int orig_slot = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[17])[off + frow + tid0];
                    smem.moe_dn.sSlot[tid0] = orig_slot;
                    if (!inv.route_partials_internal_fp16)
                        smem.moe_dn.sW[tid0] = inv.route_partials_unweighted ? 1.0f : inv.routing_weights_out[orig_slot];
                }
            }
            const DeviceNativeQuantisedMatrixDesc desc = bank_experts ? bank_experts[eid].down : inv.direct_down_descs[eid];

            {
                // Universal all-19-codebook LDS-staged Routed Down (TM=24 on C1 / TM=16 on C2,
                // hoisted kind, NT cross-col0/kb software-pipelined UniversalRawBlock fetch,
                // 2-row interleaved branchless v_dot4, single-pass LDS staging across all 1,280 cols!).
                const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
                const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, K);
                const std::size_t q8_bytes = align64(max_slots * K);
                const std::size_t sc_bytes = align64(max_slots * (K >> 5) * sizeof(float));
                const auto *b2 = static_cast<const std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                const auto *act_q8 = reinterpret_cast<const int8_t *>(b2 + 2u * gu_bytes);
                const auto *act_scales = reinterpret_cast<const float *>(b2 + 2u * gu_bytes + q8_bytes);
                const auto *act_sums = reinterpret_cast<const std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                const std::uint32_t kind = __builtin_amdgcn_readfirstlane(
                    prefill_universal::codebookContributionKind(desc.codebook_id));
                const bool need_sum = (kind == prefill_universal::kKindSingleAsym);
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
                        const int4 a0 = ap[0], a1 = ap[1];
                        const float sc = act_scales[alin];
                        const float sm = need_sum ? static_cast<float>(act_sums[alin]) : 0.0f;
                        smem.moe_dn.sA[kb].a[r][0] = a0;
                        smem.moe_dn.sA[kb].a[r][1] = a1;
                        smem.moe_dn.sMeta[kb][r] = make_float2(sc, sm);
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
                                const prefill_universal::UniversalDecodedBlock blk =
                                    prefill_universal::decodeUniversalWeightBlock<true>(
                                        decoder, desc, static_cast<std::uint32_t>(kb),
                                        static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                                prefill_universal::universalAccumulateRows<kMoETM>(
                                    acc, rows, blk, kind,
                                    [&](int r) __attribute__((always_inline)) -> int4 { return smem.moe_dn.sA[kb].a[r][0]; },
                                    [&](int r) __attribute__((always_inline)) -> int4 { return smem.moe_dn.sA[kb].a[r][1]; },
                                    [&](int r) __attribute__((always_inline)) -> float2 { return smem.moe_dn.sMeta[kb][r]; });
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
                                const int4 a0 = ap[0], a1 = ap[1];
                                const float sc = act_scales[alin];
                                const float sm = need_sum ? static_cast<float>(act_sums[alin]) : 0.0f;
                                smem.moe_dn.sA[kb].a[r][0] = a0;
                                smem.moe_dn.sA[kb].a[r][1] = a1;
                                smem.moe_dn.sMeta[kb][r] = make_float2(sc, sm);
                            }
                            __syncthreads();
                            if (owns)
                            {
                                #pragma unroll 1
                                for (int kb = 0; kb < kb_len; ++kb)
                                {
                                    const prefill_universal::UniversalDecodedBlock blk =
                                        prefill_universal::decodeUniversalWeightBlock(
                                            decoder, desc, static_cast<std::uint32_t>(b0 + kb),
                                            static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                                    prefill_universal::universalAccumulateRows<kMoETM>(
                                        acc, rows, blk, kind,
                                        [&](int r) __attribute__((always_inline)) -> int4 { return smem.moe_dn.sA[kb].a[r][0]; },
                                        [&](int r) __attribute__((always_inline)) -> int4 { return smem.moe_dn.sA[kb].a[r][1]; },
                                        [&](int r) __attribute__((always_inline)) -> float2 { return smem.moe_dn.sMeta[kb][r]; });
                                }
                            }
                            __syncthreads();
                        }
                    }

                    if (owns)
                    {
                        // Prevent LLVM from hoisting sSlot/sW LDS loads across the kb loop (0B spills on gfx906 & gfx1100!).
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
    }
