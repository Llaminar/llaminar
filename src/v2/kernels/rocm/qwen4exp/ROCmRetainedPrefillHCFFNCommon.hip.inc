    /** @brief Stateless compile-time phase grid barrier (zero live SGPRs/VGPRs across phases). */
    template <unsigned Phase>
    __device__ __forceinline__ void prefillGridSync(void *scratch_base)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(Phase < kMaxBarrierPhases);
        static constexpr unsigned kStride = 65536u;
        static constexpr unsigned kMask = kStride - 1u;
        auto *counter = reinterpret_cast<std::uint32_t *>(scratch_base) + kBarrierWordsPerPhase * Phase;
        const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
#if defined(__GFX9__)
        __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __asm__ volatile("s_barrier" ::: "memory");
        if (threadIdx.x < 64u)
        {
            unsigned old = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(old) : "s"(counter) : "memory");
            const unsigned before = old & ~kMask;
            while (true)
            {
                unsigned cur = 0u;
                __asm__ volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                 : "=s"(cur) : "s"(counter) : "memory");
                if ((cur & ~kMask) != before)
                    break;
                __builtin_amdgcn_s_sleep(1);
            }
            __asm__ volatile("buffer_wbinvl1_vol" ::: "memory");
        }
        __asm__ volatile("s_barrier" ::: "memory");
#else
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            const unsigned inc = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            const unsigned old = atomicAdd(counter, inc);
            const unsigned before = old & ~kMask;
            while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~kMask) == before)
            {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __threadfence();
#endif
#else
        (void)scratch_base;
#endif
    }

    /** @brief Phase-exclusive static LDS union strictly <= 21,504 B (42 * 512B = exact 3 CTAs/CU on gfx906). */
    union alignas(16) PrefillHCFFNShared
    {
        struct
        {
            std::int32_t rp[512];           // 2,048 B: cached bank.route_participants (E<=512)
            std::int32_t row_ids[64];       //   256 B
            std::int32_t entry_offsets[64]; //   256 B
            std::uint32_t row_off[64];      //   256 B
            std::uint32_t ent_off[64];      //   256 B
            std::uint16_t row_cnt[64];      //   128 B
            std::uint32_t meta[8];          //    32 B
            std::int32_t expert_ids[1024];  // 4,096 B
            float route_weights[1024];      // 4,096 B
            std::int32_t orig_slots[1024];  // 4,096 B
            std::int32_t compact_slots[1024]; // 4,096 B
        } disp; // 19,616 B (<= 21,504 B -> ZERO extra LDS bytes!)
        struct
        {
            union {
                struct {
                    float sums0[kThreads];         // 1,024 B (parallel Wave0+Wave1 0-ULP reduction!)
                    float sums1[kThreads];         // 1,024 B
                    float inj[8][8];               //   256 B (disjoint from sums -> zero union barrier!)
                };
                struct {
                    float sums2w[2][2][128];       // 2,048 B (double-buffered 2-wave-per-row 0-ULP reduction!)
                    float inj2w[2][2][4][8];       //   512 B (double-buffered 0-ULP 8-subgroup inj reduction!)
                };
            };
        } norm; // 2,304 B (<< 21,504 B; both rows stay in VGPRs -> ZERO sV LDS traffic!)
        struct
        {
            struct {
                alignas(16) int4 b0[8][17];
                alignas(16) int4 pad[4]; // +16 dwords -> zero bank conflicts for bp = t & 1 coalesced A staging!
                alignas(16) int4 b1[8][17];
            } sA[2];
            alignas(16) int4 sB[2][16][17];
            alignas(16) float4 sAs[2][2][20];
            alignas(16) float4 sBs[2][2][16];
        } q8; // 19,584 B (native alignas(16) int4/float4 -> ds_read_b128, zero bank conflicts -> 3 CTAs/CU!)
        struct
        {
            alignas(16) int4 sA[2][4][8][9];   // 9,216 B
            alignas(16) int4 sB[2][4][8][9];   // 9,216 B
            alignas(16) float sAs[2][4][32];   // 1,024 B
            alignas(16) float sBs[2][4][32];   // 1,024 B
        } q8_32; // 20,480 B (32x32 K-parallel BPT=4 tile for M<=128)
        struct
        {
            alignas(16) int4 sPR[2][8][16];    // 4,096 B: {p[2r], p[2r+1], r[2r], r[2r+1]}, 0 bank conflicts!
            alignas(16) int4 sW[2][2][8][16];  // 8,192 B: 2 branches simultaneously, 0 bank conflicts!
            alignas(16) float4 sPRS[2][16];    //   512 B
            alignas(8)  uint2 sWS[2][2][16];   //   512 B: 4 packed FP16 weight scales per uint2
            alignas(16) float4 sMix[2][256];   // 8,192 B: holds partial br0+br1 sum across bp_br=0 -> bp_br=2 (saves 8 VGPRs!)
        } hc_up; // 21,504 B == 42 * 512 B (exact 3 CTAs/CU on gfx906, 0B spills!)
        struct
        {
            alignas(16) int4 sPR[2][8][16];      // 4,096 B
            alignas(8)  int2 sW[2][4][8][16];    // 8,192 B: all 4 branches simultaneously (32 cols)
            alignas(16) float4 sPRS[2][16];      //   512 B
            alignas(4)  uint32_t sWS[2][4][16];  //   512 B: 2 packed FP16 scales per uint32
        } hc_up4; // 13,312 B (ShortChunk 32x32 4-branch: zero sMix, 2x tiles, 10 barriers!)
        struct
        {
            alignas(16) float4 sA[2][16][17];
            alignas(16) float4 sB[2][16][17];
        } router; // 17,408 B (native alignas(16) float4 -> ds_read_b128, double-buffered 64x64 BK=16!)
        struct
        {
            float sm[8];
            float ss[8];
            float sv[2][8];
            int se[2][8];
            float wv[4][kDeviceMoEMaxTopK];
            int wi[4][kDeviceMoEMaxTopK];
            float sw[kDeviceMoEMaxTopK];
            int si[kDeviceMoEMaxTopK];
        } topk; // 832 B
        struct
        {
            int wave_tok[8];
            std::uint32_t w16[8][4];
            std::uint32_t w24[8][4];
            std::uint32_t w32[8];
            std::uint32_t wrem[8];
            int bbase16[9];
            int bbase24[9];
            int bbase32[3];
            int bbaserem[3];
        } scan; // 448 B (1-pass 2-barrier packed 8-bucket + Hot32 tile directory scan)
        struct
        {
#if defined(__GFX9__)
            struct MoESABlock {
                alignas(16) int4 a[kMoETM][2];
                alignas(16) int4 pad; // 33*16B = 528B = 16B mod 128B -> zero bank conflicts on kb=lane&7 staging!
            };
            MoESABlock sA[kMoENumWaves][kMoEGUKB];
#else
            int4 sA[kMoENumWaves][kMoEGUKB][kMoETM][2];
#endif
            union {
                float2 sMeta[kMoENumWaves][kMoEGUKB][kMoETM];
                struct {
                    float sScale[kMoENumWaves][kMoEGUKB][kMoETM]; // 2,048 B (symmetric/DualSym GateUpCB needs no A_sum!)
                    union {
                        alignas(16) std::uint32_t sIq3Grid[256];  // 1,024 B (IQ3_XXS LUT / Q6_K sQhLut in LDS!)
                        alignas(16) std::uint32_t sIq3sGrid[512]; // 2,048 B (IQ3_S 512-entry LUT in LDS!)
                        alignas(16) uint2 sIq2xxsGrid[256];       // 2,048 B (IQ2_XXS 256-entry LUT in LDS!)
                    };
                } sym;
            };
            int sIdx[kMoENumWaves][kMoETM];
            int wi;
        } moe; // 21,264 B on gfx906 (KB=8, bank-conflict-free +16B stride), 21,008 B on gfx1100 <= 21,504 B
#if defined(__GFX9__)
        struct
        {
            struct MoESABlock {
                alignas(16) int4 a[kMoETM][2];
                alignas(16) int4 pad; // 33*16B = 528B -> zero bank conflicts on kb=lane&3 staging!
            };
            MoESABlock sA[kMoENumWaves][4];           // 8,448 B (KB=4 -> 2,112 B/wave)
            float sScale[kMoENumWaves][4][kMoETM];    // 1,024 B
            int sIdx[kMoENumWaves][kMoETM];           //   256 B (end = 9,728 B)
            alignas(16) uint2 sIq2xxsGrid[256];       // 2,048 B (Mixed {13,15} dual-LDS grid, end = 11,776 B)
            std::uint8_t sGridPad[1536];              // 1,536 B (aligns sGrid to 13,312 B, disjoint from moe32_iq2s!)
            alignas(16) uint2 sGrid[1024];            // 8,192 B (13,312..21,504 B; IQ2_XS uses +512 -> 17,408..21,504 B!)
        } moe_iq2s; // 21,504 B <= 21,504 B
        struct
        {
            union
            {
                struct
                {
                    struct MoE32SABlock
                    {
                        alignas(16) int4 a[32][2];
                        alignas(16) int4 pad; // 65*16B = 1,040B = 16B mod 128B -> bank-conflict-free!
                    };
                    MoE32SABlock sA[8];              // 8,320 B (shared across all 4 CTA waves!)
                    union
                    {
                        alignas(16) float2 sMeta[8][32]; // 2,048 B (asymmetric Q4_K / Q5_K)
                        alignas(16) float sScale[8][32]; // 1,024 B (symmetric IQ4_XS / IQ3_XXS / IQ2_*)
                    };
                } comp;                              // 10,368 B
                alignas(16) float sExch[4][16][64];  // 16,384 B (disjoint from moe.sym grids @ 18,944 & IQ2_XS @ 17,408!)
            };
            int sIdx[32];                            // 128 B
            int wi;                                  // 4 B
        } moe32; // 16,528 B <= 21,504 B (CTA-cooperative TM=32 hot-expert Gate/Up path!)
        struct
        {
            union
            {
                struct
                {
                    struct MoE32Iq2sSABlock
                    {
                        alignas(16) int4 a[32][2];
                        alignas(16) int4 pad; // 65*16B = 1,040B = 16B mod 128B -> bank-conflict-free!
                    };
                    MoE32Iq2sSABlock sA[8];          // 8,320 B (shared across all 4 CTA waves!)
                    alignas(16) float sScale[8][32]; // 1,024 B (IQ2_S is symmetric -> 9,344 B total)
                } comp;                              // 9,344 B
                alignas(16) float sExch[4][8][64];   // 8,192 B (4x8 rows -> <= 9,344 B!)
            };
            int sIdx[32];                            // 128 B @ 9,344..9,472
            int wi;                                  //   4 B @ 9,472..9,476 (< 13,312 B -> 100% disjoint from moe_iq2s.sGrid!)
        } moe32_iq2s; // 9,488 B << 13,312 B (IQ2_S Hot32 path preserving resident 8 KB sGrid @ 13,312..21,504 B!)
#endif
        struct
        {
            struct MoEDnSABlock {
                alignas(16) int4 a[kMoEDnTM][2];
                alignas(16) int4 pad; // +16B bank-conflict-free stride for KB=5 staging & reads
            };
            MoEDnSABlock sA[kMoEKB];
            float2 sMeta[kMoEKB][kMoEDnTM];
            int sSlot[kMoEDnTM];
            float sW[kMoEDnTM];
            int ti;
            union
            {
                alignas(16) std::uint16_t sOut[kMoEDnTM][kThreads]; // 12,288 B -> legacy CTA transpose
                alignas(16) std::uint16_t sOutW[4][kMoEDnTM][64];   // 12,288 B -> wave64 barrier-free 128B NT stores!
            };
        } moe_dn; // 18,352 B <= 21,504 B (supports TM=24 on C1 and TM=16 on C2 for bpr=1..6!)
#if defined(__GFX9__)
        struct
        {
            struct MoEDn16SABlock
            {
                alignas(16) int4 a[kMoETM][2];
                alignas(16) int4 pad;
            };
            union
            {
                struct
                {
                    struct
                    {
                        MoEDn16SABlock sA[kMoEKB];        // 3,168 B (kMoEKB=6 -> covers Fr <= 192, bpr=1..6!)
                        alignas(16) float2 sMeta[kMoEKB][kMoETM]; // 768 B (16B-aligned pairs for ds_read_b128)
                    } comp;
                    alignas(16) std::uint16_t sOutDual[2][4][kMoETM][64]; // 16,384 B (disjoint from sA -> multi-pass 0-barrier DualOut!)
                };
                struct
                {
                    MoEDn16SABlock sA[16];                    // 8,448 B (same offset 0 & stride as comp.sA for bpr=7..16!)
                    alignas(16) float2 sMeta[16][kMoETM];     // 2,048 B
                } comp_wide;                                  // 10,496 B <= 20,320 B (overlay w/ sOutDual when passes_per_wi==1!)
            };
            int sSlot[kMoETM];
            int ti;
            alignas(16) std::int32_t sQ2Lut[256]; // 1,024 B pure-ALU Q2_0 signed byte LUT (21,424 B <= 21,504 B!)
        } moe_dn2; // 21,424 B <= 21,504 B (multi-pass 2Col x TM16 Down for bpr=1..6 & 1-pass wide DualOut for bpr=7..16!)
#endif
        struct
        {
            int eid[kDeviceMoEMaxTopK];
            float rw[kDeviceMoEMaxTopK];
            uint8_t owned[kDeviceMoEMaxTopK];
        } fold; // 144 B
    };
    static_assert(sizeof(PrefillHCFFNShared) <= 21504u, "PrefillHCFFNShared must fit 42*512B = 21,504B (3 CTAs/CU on gfx906)");
#if defined(__GFX9__)
    static_assert(sizeof(decltype(PrefillHCFFNShared::moe32)) <=
                  offsetof(decltype(PrefillHCFFNShared::moe), sym),
                  "moe32 must stay disjoint from moe.sym.sScale and LUT grids");
    static_assert(sizeof(decltype(PrefillHCFFNShared::moe32)) <=
                  offsetof(decltype(PrefillHCFFNShared::moe_iq2s), sGrid) + 512u * sizeof(uint2),
                  "moe32 must stay disjoint from IQ2_XS grid at moe_iq2s.sGrid + 512");
#endif
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K
    static_assert(sizeof(PrefillHCFFNShared) >= sizeof(prefill_fast_q6k::Q6KGemm64x64Shared),
                  "PrefillHCFFNShared must overlay Q6KGemm64x64Shared");
    static_assert(sizeof(PrefillHCFFNShared) >= sizeof(prefill_fast_q6k::Q6KGemm32x64K2Shared),
                  "PrefillHCFFNShared must overlay Q6KGemm32x64K2Shared");
#endif
#if (defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K) || \
    (defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC)
    static_assert(sizeof(PrefillHCFFNShared) >= sizeof(prefill_fast_dense::DenseGemm64x64Shared),
                  "PrefillHCFFNShared must overlay DenseGemm64x64Shared");
    static_assert(sizeof(PrefillHCFFNShared) >= sizeof(prefill_fast_dense::DenseGemm32x64K2Shared),
                  "PrefillHCFFNShared must overlay DenseGemm32x64K2Shared");
#endif
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
    static_assert(sizeof(PrefillHCFFNShared) >= sizeof(prefill_universal::UniversalGemmShared),
                  "PrefillHCFFNShared must overlay UniversalGemmShared");
#endif

    // =========================================================================
    // Helper: Portable 32-lane reductions & exact decode-equivalent Q8 packers
    // =========================================================================
    /** @brief Prevent cross-phase CSE of cheap threadIdx.x bit-extractions across grid barriers. */
    __device__ __forceinline__ int freshTid()
    {
        int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__("" : "+v"(t));
#endif
        return t;
    }


    /** @brief 1-cycle GFX9 ds_swizzle_b32 XOR lane exchange (replaces 24-cycle ds_bpermute!). */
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

    /** @brief Canonical 2-insn hardware half Q8 scale (0-ULP bit-identical to q8Scale on GFX9/11!). */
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

    __device__ __forceinline__ float fastCanonicalQ8Scale(float amax)
    {
        return device_q8_activation_contract::publishPositiveFiniteHalfScale(
            device_q8_activation_contract::boundedScale(amax));
    }

    /** @brief Exact placement-invariant FP32 reciprocal matching CPU/CUDA/Stage-0 Q8 contract (0-ULP). */
    __device__ __forceinline__ float exactNormalRcp(float scale)
    {
        return device_fp32_contract::reciprocalPositive(scale);
    }

    __device__ __forceinline__ void quantizeFloat4Group8(
        float4 v, std::uint32_t *dst_q8_u32, float *dst_sc,
        std::size_t vec4_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        if ((threadIdx.x & 7u) == 0u)
            dst_sc[blk_off] = scale;
        const std::uint32_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.x, inv_s)));
        const std::uint32_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.y, inv_s)));
        const std::uint32_t q2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.z, inv_s)));
        const std::uint32_t q3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.w, inv_s)));
        dst_q8_u32[vec4_off] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    __device__ __forceinline__ void quantizeFloat4Group8WithSum(
        float4 v, std::uint32_t *dst_q8_u32, float *dst_sc, std::int32_t *dst_sum,
        std::size_t vec4_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        const std::int8_t iq0 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.x, inv_s));
        const std::int8_t iq1 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.y, inv_s));
        const std::int8_t iq2 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.z, inv_s));
        const std::int8_t iq3 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.w, inv_s));
        std::int32_t s4 = static_cast<std::int32_t>(iq0) + static_cast<std::int32_t>(iq1) +
                          static_cast<std::int32_t>(iq2) + static_cast<std::int32_t>(iq3);
        s4 += fastXorI32<4>(s4);
        s4 += fastXorI32<2>(s4);
        s4 += fastXorI32<1>(s4);
        if ((threadIdx.x & 7u) == 0u)
        {
            dst_sc[blk_off] = scale;
            dst_sum[blk_off] = s4;
        }
        const std::uint32_t q0 = static_cast<std::uint8_t>(iq0);
        const std::uint32_t q1 = static_cast<std::uint8_t>(iq1);
        const std::uint32_t q2 = static_cast<std::uint8_t>(iq2);
        const std::uint32_t q3 = static_cast<std::uint8_t>(iq3);
        dst_q8_u32[vec4_off] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    __device__ __forceinline__ void quantizeFloat2Group16WithSum(
        float2 v, std::uint16_t *dst_q8_u16, float *dst_sc, std::int32_t *dst_sum,
        std::size_t vec2_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fabsf(v.x), fabsf(v.y));
        maximum = fmaxf(maximum, fastXorF32<8>(maximum));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        const std::int8_t iq0 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.x, inv_s));
        const std::int8_t iq1 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.y, inv_s));
        std::int32_t s2 = static_cast<std::int32_t>(iq0) + static_cast<std::int32_t>(iq1);
        s2 += fastXorI32<8>(s2);
        s2 += fastXorI32<4>(s2);
        s2 += fastXorI32<2>(s2);
        s2 += fastXorI32<1>(s2);
        if ((threadIdx.x & 15u) == 0u)
        {
            dst_sc[blk_off] = scale;
            dst_sum[blk_off] = s2;
        }
        const std::uint16_t q0 = static_cast<std::uint8_t>(iq0);
        const std::uint16_t q1 = static_cast<std::uint8_t>(iq1);
        dst_q8_u16[vec2_off] = static_cast<std::uint16_t>(q0 | (q1 << 8));
    }

    __device__ __forceinline__ void quantizeSubgroup32(
        float val, int8_t *dst_q8, float *dst_sc, std::int32_t *dst_sum,
        std::size_t elem_off, std::size_t blk_off)
    {
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float sc = fastCanonicalQ8Scale(amax);
        const float inv = exactNormalRcp(sc);
        const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv));
        dst_q8[elem_off] = q;
        if (dst_sum)
        {
            std::int32_t s = static_cast<std::int32_t>(q);
            s += fastXorI32<16>(s);
            s += fastXorI32<8>(s);
            s += fastXorI32<4>(s);
            s += fastXorI32<2>(s);
            s += fastXorI32<1>(s);
            if ((threadIdx.x & 31u) == 0u)
                dst_sum[blk_off] = s;
        }
        if ((threadIdx.x & 31u) == 0u)
            dst_sc[blk_off] = sc;
    }

    // =========================================================================
    // Persistent Q8_0 64x64 GEMM (Double-Buffered BPT=2, 19,456 B LDS -> 3 CTAs/CU = 180 CTAs)
    // =========================================================================
    template <bool NtOut = false, bool IsIQ4NL = false>
    __device__ __forceinline__ void phaseQ8Gemm64x64(
        PrefillHCFFNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride,
        int a_bpr_stride = 0,
        int custom_bid = -1,
        int custom_gdim = -1)
    {
        constexpr int BM = 64, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int mnTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const int eff_bid = (custom_bid >= 0) ? custom_bid : static_cast<int>(blockIdx.x);
        const int eff_gdim = (custom_gdim > 0) ? custom_gdim : static_cast<int>(gridDim.x);

        #pragma unroll 1
        for (int tile = eff_bid; tile < tile_end; tile += eff_gdim)
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (local / mnTiles) : 0);
            const int mn = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (local - sk_id * mnTiles) : local);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0, v1;
            uint32_t sc;
            const auto *ab_s = readfirstlanePtr(A);
            const auto *as_s = readfirstlanePtr(As);
            const auto *wb_s = readfirstlanePtr(W.payload);
            const auto *ws_s = readfirstlanePtr(W.scales);
            const std::uint32_t uBpr_q8 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>((a_bpr_stride > 0) ? a_bpr_stride : bpr));
            const std::uint32_t uN_q8 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
            auto issue = [&](int blk) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blk + 1 < b1);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    const int gb = blk + bp_st;
                    const int gm = m0 + idx64;
                    if (kFull && mFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr_q8 + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else if (gb < b1 && gm < M)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr_q8 + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blk + bp_st;
                    const int gn = n0 + idx64;
                    if (kFull && nFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN_q8 + static_cast<std::uint32_t>(gn);
                        if constexpr (IsIQ4NL)
                        {
                            v0 = loadSAddrU4(wb_s, lin * 16u);
                            v1 = make_uint4(0u, 0u, 0u, 0u);
                        }
                        else
                        {
                            const std::uint32_t off = lin * 32u;
                            v0 = loadSAddrU4(wb_s, off);
                            v1 = loadSAddrU4(wb_s, off + 16u);
                        }
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else if (gb < b1 && gn < N)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN_q8 + static_cast<std::uint32_t>(gn);
                        if constexpr (IsIQ4NL)
                        {
                            v0 = loadSAddrU4(wb_s, lin * 16u);
                            v1 = make_uint4(0u, 0u, 0u, 0u);
                        }
                        else
                        {
                            const std::uint32_t off = lin * 32u;
                            v0 = loadSAddrU4(wb_s, off);
                            v1 = loadSAddrU4(wb_s, off + 16u);
                        }
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(smem.q8.sAs);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sBs);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(bp_st ? smem.q8.sA[buf].b1 : smem.q8.sA[buf].b0);
                    sA32[0][idx64] = static_cast<int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<int32_t>(v1.w);
                    sAsF[buf][bp_st][idx64] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg_st = bp_st * 8;
                    if constexpr (IsIQ4NL)
                    {
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
                        const std::uint32_t rw[4] = {v0.x, v0.y, v0.z, v0.w};
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            std::uint32_t lo = 0u, hi = 0u;
                            prefill_fast_dense::decodeIQ4NLWord(rw[g], lo, hi);
                            sB32[buf][kg_st + g][idx64] = static_cast<int32_t>(lo);
                            sB32[buf][kg_st + g + 4][idx64] = static_cast<int32_t>(hi);
                        }
#endif
                    }
                    else
                    {
                        sB32[buf][kg_st + 0][idx64] = static_cast<int32_t>(v0.x);
                        sB32[buf][kg_st + 1][idx64] = static_cast<int32_t>(v0.y);
                        sB32[buf][kg_st + 2][idx64] = static_cast<int32_t>(v0.z);
                        sB32[buf][kg_st + 3][idx64] = static_cast<int32_t>(v0.w);
                        sB32[buf][kg_st + 4][idx64] = static_cast<int32_t>(v1.x);
                        sB32[buf][kg_st + 5][idx64] = static_cast<int32_t>(v1.y);
                        sB32[buf][kg_st + 6][idx64] = static_cast<int32_t>(v1.z);
                        sB32[buf][kg_st + 7][idx64] = static_cast<int32_t>(v1.w);
                    }
                    sBsF[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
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
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (blk + s >= b1) return;
                    int32_t d[4][4];
                    const int4 (*sAsel)[17] = (s == 0) ? smem.q8.sA[cur].b0 : smem.q8.sA[cur].b1;
                    int4 av_cur = sAsel[0][mr4];
                    int4 bv_cur = smem.q8.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (g < 7)
                        {
                            av_nxt = sAsel[g + 1][mr4];
                            bv_nxt = smem.q8.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            // Overlap scale LDS fetch with the final 16 v_dot4 instructions.
                            as4 = smem.q8.sAs[cur][s][mr4];
                            bs4 = smem.q8.sBs[cur][s][nc4];
                        }
                        const int32_t a4[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }
            const int te = freshTid();
            const int mr_loc = (te & 15) * 4;
            const int nc_loc = (te >> 4) * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_loc + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc_loc;
                    float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                    if (nFull || gn + 3 < N)
                    {
                        if constexpr (NtOut)
                        {
                            using f32x4 = float __attribute__((ext_vector_type(4)));
                            const f32x4 v{acc[i][0], acc[i][1], acc[i][2], acc[i][3]};
                            __builtin_nontemporal_store(v, reinterpret_cast<f32x4 *>(row_dst + gn));
                        }
                        else
                        {
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                        }
                    }
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N) row_dst[gn + j] = acc[i][j];
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Persistent 64x64 BPT=2 packed Shared Gate+Up Q8_0 GEMM for narrow tail N (1 <= N%64 <= 32).
     *
     * Packs the trailing <=32 columns of both shared_gate (lanes 0..31) and shared_up (lanes 32..63)
     * into a single 64-column tile, eliminating 50%-idle tail tiles (e.g. N=160: 144 -> 120 tiles)
     * with bit-for-bit identical K-reduction and FP32 accumulation order.
     */
    __device__ __forceinline__ void phaseQ8Gemm64x64PackedGateUp(
        PrefillHCFFNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W_gate,
        float *__restrict__ C_gate,
        const DeviceNativeQuantisedMatrixDesc &W_up,
        float *__restrict__ C_up,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride,
        int custom_bid = -1,
        int custom_gdim = -1)
    {
        constexpr int BM = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nFull = __builtin_amdgcn_readfirstlane(N >> 6);
        const int nTail = __builtin_amdgcn_readfirstlane(N & 63);
        const int tail_base = __builtin_amdgcn_readfirstlane(nFull << 6);
        const int vNTiles = __builtin_amdgcn_readfirstlane(2 * nFull + 1);
        const int mnTiles = __builtin_amdgcn_readfirstlane(mTiles * vNTiles);
        const int eff_bid = (custom_bid >= 0) ? custom_bid : static_cast<int>(blockIdx.x);
        const int eff_gdim = (custom_gdim > 0) ? custom_gdim : static_cast<int>(gridDim.x);

        const auto *ab_s = readfirstlanePtr(A);
        const auto *as_s = readfirstlanePtr(As);
        const auto *wgp_s = readfirstlanePtr(W_gate.payload);
        const auto *wgs_s = readfirstlanePtr(W_gate.scales);
        const auto *wup_s = readfirstlanePtr(W_up.payload);
        const auto *wus_s = readfirstlanePtr(W_up.scales);
        const std::uint32_t uBpr = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bpr));
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

        #pragma unroll 1
        for (int tile = eff_bid; tile < tile_end; tile += eff_gdim)
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (local / mnTiles) : 0);
            const int mn = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (local - sk_id * mnTiles) : local);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int vt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool is_tail = (vt == 2 * nFull);
            const bool is_up_full = (!is_tail && vt >= nFull);
            const int n0_full = __builtin_amdgcn_readfirstlane((is_up_full ? (vt - nFull) : vt) << 6);

            uint4 v0, v1;
            uint32_t sc;
            auto issue = [&](int blk) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blk + 1 < b1);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    const int gb = blk + bp_st;
                    const int gm = m0 + idx64;
                    if (kFull && mFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else if (gb < b1 && gm < M)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blk + bp_st;
                    const bool use_up = is_tail ? (idx64 >= 32) : is_up_full;
                    const int sub = is_tail ? (idx64 & 31) : idx64;
                    const int gn = is_tail ? (tail_base + sub) : (n0_full + idx64);
                    const bool valid_col = is_tail ? (sub < nTail) : true;
                    if ((kFull || gb < b1) && valid_col)
                    {
                        const auto *wp = use_up ? wup_s : wgp_s;
                        const auto *ws = use_up ? wus_s : wgs_s;
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(wp, off);
                        v1 = loadSAddrU4(wp, off + 16u);
                        sc = loadSAddrU16(ws, lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(smem.q8.sAs);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sBs);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(bp_st ? smem.q8.sA[buf].b1 : smem.q8.sA[buf].b0);
                    sA32[0][idx64] = static_cast<int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<int32_t>(v1.w);
                    sAsF[buf][bp_st][idx64] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg_st = bp_st * 8;
                    sB32[buf][kg_st + 0][idx64] = static_cast<int32_t>(v0.x);
                    sB32[buf][kg_st + 1][idx64] = static_cast<int32_t>(v0.y);
                    sB32[buf][kg_st + 2][idx64] = static_cast<int32_t>(v0.z);
                    sB32[buf][kg_st + 3][idx64] = static_cast<int32_t>(v0.w);
                    sB32[buf][kg_st + 4][idx64] = static_cast<int32_t>(v1.x);
                    sB32[buf][kg_st + 5][idx64] = static_cast<int32_t>(v1.y);
                    sB32[buf][kg_st + 6][idx64] = static_cast<int32_t>(v1.z);
                    sB32[buf][kg_st + 7][idx64] = static_cast<int32_t>(v1.w);
                    sBsF[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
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
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (blk + s >= b1) return;
                    int32_t d[4][4];
                    const int4 (*sAsel)[17] = (s == 0) ? smem.q8.sA[cur].b0 : smem.q8.sA[cur].b1;
                    int4 av_cur = sAsel[0][mr4];
                    int4 bv_cur = smem.q8.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (g < 7)
                        {
                            av_nxt = sAsel[g + 1][mr4];
                            bv_nxt = smem.q8.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            as4 = smem.q8.sAs[cur][s][mr4];
                            bs4 = smem.q8.sBs[cur][s][nc4];
                        }
                        const int32_t a4[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            const int te = freshTid();
            const int mr_loc = (te & 15) * 4;
            const int nc_loc = (te >> 4) * 4;
            const bool out_up = is_tail ? (nc_loc >= 32) : is_up_full;
            const int sub_out = is_tail ? (nc_loc & 31) : nc_loc;
            const int gn = is_tail ? (tail_base + sub_out) : (n0_full + nc_loc);
            float *C_dst = out_up ? C_up : C_gate;
            const bool col_full4 = is_tail ? (sub_out + 3 < nTail) : true;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_loc + i;
                if (mFull || gm < M)
                {
                    float *row_dst = C_dst + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                    if (col_full4)
                    {
                        *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    }
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (sub_out + j < nTail) row_dst[gn + j] = acc[i][j];
                    }
                }
            }
            __syncthreads();
        }
    }


    /**
     * @brief Persistent 32x32 K-parallel (BPT=4) Q8_0 GEMM for short chunks (M <= 128).
     *
     * Four quarter-CTAs accumulate 4 consecutive K-blocks in parallel with full 4x4
     * outer-product intensity and 100% 256-thread load utilization, preserving
     * deterministic fixed arithmetic order `(acc + r1) + (r2 + r3)`.
     */
    template <bool NtOut = false>
    __device__ __forceinline__ void phaseQ8Gemm32x32K4(
        PrefillHCFFNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        constexpr int BM = 32, BN = 32, BPT = 4;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % SK);
            const int mn = __builtin_amdgcn_readfirstlane(local / SK);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0{}, v1{};
            uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 3 < b1);
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    const int gb = blkBase + bp;
                    const int gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        const auto *ab = readfirstlanePtr(A);
                        v0 = loadSAddrU4(ab, off);
                        v1 = loadSAddrU4(ab, off + 16u);
                        sc = loadSAddrU32(readfirstlanePtr(As), lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    const int gb = blkBase + bp;
                    const int gn = n0 + idx32;
                    if ((kFull || gb < b1) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(N) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        const auto *wb = readfirstlanePtr(W.payload);
                        v0 = loadSAddrU4(wb, off);
                        v1 = loadSAddrU4(wb, off + 16u);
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
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sA[buf][bp]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sAs[buf][bp][idx32] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    auto *sB32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sB[buf][bp]);
                    sB32[0][idx32] = static_cast<int32_t>(v0.x);
                    sB32[1][idx32] = static_cast<int32_t>(v0.y);
                    sB32[2][idx32] = static_cast<int32_t>(v0.z);
                    sB32[3][idx32] = static_cast<int32_t>(v0.w);
                    sB32[4][idx32] = static_cast<int32_t>(v1.x);
                    sB32[5][idx32] = static_cast<int32_t>(v1.y);
                    sB32[6][idx32] = static_cast<int32_t>(v1.z);
                    sB32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sBs[buf][bp][idx32] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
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
                const int ks = tc >> 6;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 7;
                if (blk + ks < b1)
                {
                    int32_t d[4][4];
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
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (kg == 0)
                                    ? rocm_integer_contract::signedDot4(ax[i], bx[j], 0)
                                    : rocm_integer_contract::signedDot4(ax[i], bx[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[32][32]>(&smem.q8_32);
            const int te = freshTid();
            const int ks_out = te >> 6;
            const int mr_loc = (te & 7) * 4;
            const int nc_loc = ((te >> 3) & 7) * 4;
            if (ks_out > 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    *reinterpret_cast<float4 *>(&sRed[ks_out - 1][mr_loc + i][nc_loc]) =
                        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr_loc + i;
                    if (mFull || gm < M)
                    {
                        const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[0][mr_loc + i][nc_loc]);
                        const float4 r2 = *reinterpret_cast<const float4 *>(&sRed[1][mr_loc + i][nc_loc]);
                        const float4 r3 = *reinterpret_cast<const float4 *>(&sRed[2][mr_loc + i][nc_loc]);
                        const float o0 = (acc[i][0] + r1.x) + (r2.x + r3.x);
                        const float o1 = (acc[i][1] + r1.y) + (r2.y + r3.y);
                        const float o2 = (acc[i][2] + r1.z) + (r2.z + r3.z);
                        const float o3 = (acc[i][3] + r1.w) + (r2.w + r3.w);
                        const int gn = n0 + nc_loc;
                        float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                        if (nFull || gn + 3 < N)
                        {
                            if constexpr (NtOut)
                            {
                                using f32x4 = float __attribute__((ext_vector_type(4)));
                                const f32x4 v{o0, o1, o2, o3};
                                __builtin_nontemporal_store(v, reinterpret_cast<f32x4 *>(row_dst + gn));
                            }
                            else
                            {
                                *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(o0, o1, o2, o3);
                            }
                        }
                        else
                        {
                            const float ov[4] = {o0, o1, o2, o3};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N) row_dst[gn + j] = ov[j];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    template <bool ShortChunk, bool NtOut = false>
    __device__ __forceinline__ void phaseQ8GemmDispatch(
        PrefillHCFFNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride,
        int a_bpr_stride = 0,
        int custom_bid = -1,
        int custom_gdim = -1)
    {
        if constexpr (ShortChunk)
            phaseQ8Gemm32x32K4<NtOut>(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride);
        else
            phaseQ8Gemm64x64<NtOut>(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride,
                                    a_bpr_stride, custom_bid, custom_gdim);
    }

#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
    /** @brief Persistent all-19-codebook LDS-tiled general GEMM (64x64 M>128 / 32x32 M<=128, 0B spills). */
    __device__ __forceinline__ void phaseGeneralGemm(
        PrefillHCFFNShared &smem,
        PrefillDecoder &decoder,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK, int total_m_stride,
        int tile_begin = 0)
    {
        prefill_universal::phaseUniversalDenseGemm64x64<false>(
            &smem, decoder, A, As, W, C, nullptr, M, N, K, SK, total_m_stride, tile_begin);
    }
#endif

    template <bool GeneralCodebooks, bool ShortChunk>
    __device__ __forceinline__ void phaseDenseGemm(
        PrefillHCFFNShared &smem,
        PrefillDecoder &decoder,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK, int total_m_stride,
        int tile_begin = 0,
        int a_bpr_stride = 0)
    {
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
        if constexpr (GeneralCodebooks)
        {
            if (W.codebook_id != 19)
            {
                phaseGeneralGemm(smem, decoder, A, As, W, C, M, N, K, SK, total_m_stride, tile_begin);
                return;
            }
        }
#else
        (void)decoder;
#endif
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
        if constexpr (!GeneralCodebooks)
        {
            if (__builtin_amdgcn_readfirstlane(W.codebook_id) == 4)
            {
                if constexpr (ShortChunk)
                {
                    // 32x32 BPT=4 K2-ordered IQ4_NL GEMM: 180 full tiles on M=83 N=320 SK=6 (vs 90 on 32x64!),
                    // all 256 threads active on load/stage, 2x fewer barriers, exact even/odd K2 0-ULP order!
                    constexpr int BM = 32, BN = 32, BPT = 4;
                    const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
                    const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);
                    const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 5);
                    const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * SK);
                    const int tile_end = tile_begin + totalTiles;
                    const auto *ab_s = readfirstlanePtr(A);
                    const auto *as_s = readfirstlanePtr(As);
                    const auto *wb_s = readfirstlanePtr(W.payload);
                    const auto *ws_s = readfirstlanePtr(W.scales);
                    const std::uint32_t uBpr = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>((a_bpr_stride > 0) ? a_bpr_stride : bpr));
                    const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                    #pragma unroll 1
                    for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
                    {
                        if (tile < tile_begin) continue;
                        const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
                        const int sk_id = __builtin_amdgcn_readfirstlane(local % SK);
                        const int mn = __builtin_amdgcn_readfirstlane(local / SK);
                        const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
                        const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
                        const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
                        const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
                        const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
                        const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
                        if (b0 >= b1) continue;
                        const bool mFull = (m0 + BM <= M);
                        const bool nFull = (n0 + BN <= N);
                        uint4 v0{}, v1{};
                        std::uint32_t sc = 0u;
                        auto issue = [&](int blkBase) __attribute__((always_inline)) {
                            const int t = freshTid();
                            const bool kFull = (blkBase + 3 < b1);
                            if (t < 128)
                            {
                                const int bp = t & 3, idx32 = t >> 2;
                                const int gb = blkBase + bp, gm = m0 + idx32;
                                if ((kFull || gb < b1) && (mFull || gm < M))
                                {
                                    const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr + static_cast<std::uint32_t>(gb);
                                    v0 = loadSAddrU4(ab_s, lin * 32u);
                                    v1 = loadSAddrU4(ab_s, lin * 32u + 16u);
                                    sc = loadSAddrU32(as_s, lin * 4u);
                                }
                                else { v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u; }
                            }
                            else
                            {
                                const int lw = t - 128, bp = lw >> 5, idx32 = lw & 31;
                                const int gb = blkBase + bp, gn = n0 + idx32;
                                if ((kFull || gb < b1) && (nFull || gn < N))
                                {
                                    const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN + static_cast<std::uint32_t>(gn);
                                    v0 = loadSAddrU4(wb_s, lin * 16u);
                                    sc = loadSAddrU16(ws_s, lin * 2u);
                                }
                                else { v0 = make_uint4(0u, 0u, 0u, 0u); sc = 0u; }
                            }
                        };
                        auto stage = [&](int buf) __attribute__((always_inline)) {
                            const int t = freshTid();
                            if (t < 128)
                            {
                                const int bp = t & 3, idx32 = t >> 2;
                                auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sA[buf][bp]);
                                sA32[0][idx32] = static_cast<int32_t>(v0.x); sA32[1][idx32] = static_cast<int32_t>(v0.y);
                                sA32[2][idx32] = static_cast<int32_t>(v0.z); sA32[3][idx32] = static_cast<int32_t>(v0.w);
                                sA32[4][idx32] = static_cast<int32_t>(v1.x); sA32[5][idx32] = static_cast<int32_t>(v1.y);
                                sA32[6][idx32] = static_cast<int32_t>(v1.z); sA32[7][idx32] = static_cast<int32_t>(v1.w);
                                smem.q8_32.sAs[buf][bp][idx32] = __uint_as_float(sc);
                            }
                            else
                            {
                                const int lw = t - 128, bp = lw >> 5, idx32 = lw & 31;
                                auto *sB32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sB[buf][bp]);
                                const std::uint32_t rw[4] = {v0.x, v0.y, v0.z, v0.w};
                                #pragma unroll
                                for (int g = 0; g < 4; ++g)
                                {
                                    std::uint32_t lo = 0u, hi = 0u;
                                    prefill_fast_dense::decodeIQ4NLWord(rw[g], lo, hi);
                                    sB32[g][idx32] = static_cast<int32_t>(lo);
                                    sB32[g + 4][idx32] = static_cast<int32_t>(hi);
                                }
                                smem.q8_32.sBs[buf][bp][idx32] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                            }
                        };
                        float sum[2][4]{};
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
                            const int mr2 = tc & 15;
                            const int nc4 = (tc >> 4) & 7;
                            #pragma unroll
                            for (int p = 0; p < 2; ++p)
                            {
                                const int bp = ks + p * 2;
                                if (blk + bp < b1)
                                {
                                    auto *sA2 = reinterpret_cast<const int2 (*)[18]>(smem.q8_32.sA[cur][bp]);
                                    int2 av = sA2[0][mr2];
                                    int4 bv = smem.q8_32.sB[cur][bp][0][nc4];
                                    float2 as2{};
                                    float4 bs4{};
                                    int32_t dot[2][4];
                                    #pragma unroll
                                    for (int kg = 0; kg < 8; ++kg)
                                    {
                                        int2 an{}; int4 bn{};
                                        if (kg < 7) { an = sA2[kg + 1][mr2]; bn = smem.q8_32.sB[cur][bp][kg + 1][nc4]; }
                                        else { as2 = reinterpret_cast<const float2 *>(smem.q8_32.sAs[cur][bp])[mr2];
                                               bs4 = reinterpret_cast<const float4 *>(smem.q8_32.sBs[cur][bp])[nc4]; }
                                        const int32_t ax[2] = {av.x, av.y};
                                        const int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                                        #pragma unroll
                                        for (int r = 0; r < 2; ++r)
                                            #pragma unroll
                                            for (int c = 0; c < 4; ++c)
                                                dot[r][c] = (kg == 0)
                                                    ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                                    : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                                        av = an; bv = bn;
                                    }
                                    const float af[2] = {as2.x, as2.y};
                                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                                    #pragma unroll
                                    for (int r = 0; r < 2; ++r)
                                        #pragma unroll
                                        for (int c = 0; c < 4; ++c)
                                            sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(dot[r][c]), sum[r][c]);
                                }
                            }
                            if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
                        }
                        __syncthreads();
                        auto *sRed = reinterpret_cast<float (*)[32]>(&smem);
                        const int etid = freshTid();
                        const int ks_out = etid >> 7;
                        const int lr = (etid & 15) * 2;
                        const int lc = ((etid >> 4) & 7) * 4;
                        if (ks_out == 1)
                        {
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                *reinterpret_cast<float4 *>(&sRed[lr + r][lc]) =
                                    make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
                        }
                        __syncthreads();
                        if (ks_out == 0)
                        {
                            const int gn = n0 + lc;
                            float *plane = C + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * N;
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                            {
                                const int gm = m0 + lr + r;
                                if (mFull || gm < M)
                                {
                                    const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                                    const float o0 = sum[r][0] + r1.x, o1 = sum[r][1] + r1.y;
                                    const float o2 = sum[r][2] + r1.z, o3 = sum[r][3] + r1.w;
                                    float *row_dst = plane + static_cast<std::size_t>(gm) * N;
                                    if (nFull || gn + 3 < N)
                                        *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(o0, o1, o2, o3);
                                    else
                                    {
                                        const float ov[4] = {o0, o1, o2, o3};
                                        #pragma unroll
                                        for (int c = 0; c < 4; ++c)
                                            if (gn + c < N) row_dst[gn + c] = ov[c];
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
                else
                {
                    const int mTiles = __builtin_amdgcn_readfirstlane((M + 63) >> 6);
                    const int nTiles = __builtin_amdgcn_readfirstlane((N + 63) >> 6);
                    const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * SK);
                    phaseQ8Gemm64x64<false, true>(
                        smem, A, As, W, C, M, N, K, SK, tile_begin, tile_begin + totalTiles, total_m_stride, a_bpr_stride);
                }
                return;
            }
        }
#endif
        const int totalTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(M) * q8NTiles<ShortChunk>(N) * SK);
        phaseQ8GemmDispatch<ShortChunk>(
            smem, A, As, W, C, M, N, K, SK, tile_begin, tile_begin + totalTiles, total_m_stride, a_bpr_stride);
    }

    // =========================================================================
    // Phase 1: Fused HC_Attn_Write + HC_FFN_BranchRMSNorm + SingleQ8 + Injection
    // =========================================================================
    template <bool ShortChunk, bool SkipNormStore>
    __device__ __forceinline__ void phase1HCWriteNormQ8Inj(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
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
        const bool do_inj_fp32 = (inv.hc_injection.encoding == WeightEncoding::FP32 && inv.hc_injection_out != nullptr);
        const float *w_inj = do_inj_fp32 ? static_cast<const float *>(inv.hc_injection.floating_weights) : nullptr;
        const int total_tasks = live_rows * 4;
        const bool fast_2row = SkipNormStore && (H <= 3072 && (H % 64) == 0 && live_rows >= 2);
        const bool fast_reg = (H <= 3072 && (H % 64) == 0);

#if defined(__GFX9__)
        if constexpr (SkipNormStore)
        {
            if ((H == 2560 || H == 2048) && live_rows >= 2)
            {
                const bool has_k4 = __builtin_amdgcn_readfirstlane(H == 2560 ? 1 : 0) != 0;
                // 2-wave-per-row (128 threads/row x 2 rows/CTA, same branch):
                //   Wave-uniform half/row/valid/t0/b0 -> 100% saddr global_load/store (zero 64-bit vaddr!),
                //   burst 10-load res0[0..4]+blk0[0..4] overlapping residualGate, burst gain4[0..4] overlapping
                //   normalizationInverse, and w_inj[0..3] issued before quantizeFloat4Group8 to hide L2 latency.
                //   Preserves exact 0-ULP WaveOwnsBothRoots inv_rms, norm_q8, and inj_partials!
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
                            // Burst-issue all 5 res[] + 2-deep blk0[0..1] via wave-uniform saddr (0B spills on gfx906 & gfx1100!)
                            // so 7 HBM2/L2 loads overlap residualGate(raw_gate) and blk0[k+2] stays 2-ahead!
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
                    // Exact 0-ULP WaveOwnsBothRoots: left = p_even(l<64)+p_odd(l<64), right = p_even(l>=64)+p_odd(l>=64).
                    smem.norm.sums2w[db][half][l128] = __fadd_rn(p_even, p_odd);
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    if (l128 < 64u && valid)
                    {
                        float sum = __fadd_rn(smem.norm.sums2w[db][half][l128], smem.norm.sums2w[db][half][l128 + 64u]);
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
                        if (l128 == 0u) smem.norm.sums2w[db][half][0] = sum;
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    // Preload gain4[0] BEFORE 45-cycle normalizationInverse(), then overlap gain4[k+1]+w0/w1 with
                    // quantizeFloat4Group8 and w2/w3 with w0/w1 FMAs -> zero serialized stalls & 0B spills on gfx906/gfx1100!
                    const unsigned elane = static_cast<unsigned>(freshTid());
                    const unsigned ehalf = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(elane >> 7)));
                    const unsigned el128 = elane & 127u;
                    const float4 *__restrict__ gain4 = reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH);
                    float4 g_cur{};
                    if (valid) g_cur = gain4[el128];
                    const float ir = valid
                        ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums2w[db][ehalf][0], H, inv.hc_eps)
                        : 0.0f;
                    if (valid && el128 == 0u) inv_rms_out[t0] = ir;

                    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
                    float ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
                    if (valid)
                    {
                        const std::size_t q8_b0 = ShortChunk ? b0 : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                        std::uint32_t *__restrict__ code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_b0);
                        float *__restrict__ sc0 = norm_scales + (q8_b0 >> 5);
                        const float4 *__restrict__ w_b = w_inj4 + static_cast<std::size_t>(branch) * vh;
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
                            float4 w0{}, w1{};
                            if (do_inj_fp32)
                            {
                                w0 = (w_b + 0u * vh4)[idx];
                                w1 = (w_b + 1u * vh4)[idx];
                            }
                            quantizeFloat4Group8(n0, code0 + k * 128u, sc0 + k * 16u, el128, el128 >> 3);
                            if (do_inj_fp32)
                            {
                                const float4 w2 = (w_b + 2u * vh4)[idx];
                                const float4 w3 = (w_b + 3u * vh4)[idx];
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
                        const unsigned sg = l128 >> 5;
                        auto redSg = [&](float v, int j, unsigned sg_off) __attribute__((always_inline)) {
                            v += fastXorF32<16>(v); v += fastXorF32<8>(v);
                            v += fastXorF32<4>(v);  v += fastXorF32<2>(v); v += fastXorF32<1>(v);
                            if ((l128 & 31u) == 0u) smem.norm.inj2w[db][half][j][sg + sg_off] = v;
                        };
                        redSg(ae0, 0, 0u); redSg(ae1, 1, 0u); redSg(ae2, 2, 0u); redSg(ae3, 3, 0u);
                        redSg(ao0, 0, 4u); redSg(ao1, 1, 4u); redSg(ao2, 2, 4u); redSg(ao3, 3, 4u);
                        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        if (valid && l128 < 4u)
                        {
                            float t = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) t += smem.norm.inj2w[db][half][l128][s];
                            inj_partials[static_cast<std::size_t>(t0) * 4u + l128] = t;
                        }
                    }
                }
                return;
            }
        }
#endif

        if (fast_2row)
        {
            // 2-row-per-CTA register-cached (c0[3] + c1[3] -> ZERO sV LDS traffic!) + parallel Wave0+Wave1
            // 0-ULP squareSum + CACHED norm_q8 writes (keeps norm_q8 hot in L2 for Phase 2a HC_Down!).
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
                smem.norm.sums0[lane] = p0;
                smem.norm.sums1[lane] = p1;
#if defined(__GFX9__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                if (lane < 64u)
                {
                    const float left = __fadd_rn(smem.norm.sums0[lane], smem.norm.sums0[lane + 128u]);
                    const float right = __fadd_rn(smem.norm.sums0[lane + 64u], smem.norm.sums0[lane + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (lane < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (lane == 0u) smem.norm.sums0[0] = sum;
                }
                else if (lane < 128u && has_r1)
                {
                    const unsigned l = lane - 64u;
                    const float left = __fadd_rn(smem.norm.sums1[l], smem.norm.sums1[l + 128u]);
                    const float right = __fadd_rn(smem.norm.sums1[l + 64u], smem.norm.sums1[l + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (l < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (l == 0u) smem.norm.sums1[0] = sum;
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums0[0], H, inv.hc_eps);
                const float ir1 = has_r1
                    ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums1[0], H, inv.hc_eps)
                    : 0.0f;
#else
                const float sq0 = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    p0, smem.norm.sums0, lane, true);
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(sq0, H, inv.hc_eps);
                float ir1 = 0.0f;
                if (has_r1)
                {
                    const float sq1 = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        p1, smem.norm.sums1, lane, true);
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
                    const auto *gain4 = reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH);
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
                                        (reinterpret_cast<f32x4 *>(inv.hc_normalized_out + b0) + koff) + lane);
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
                                            (reinterpret_cast<f32x4 *>(inv.hc_normalized_out + b0) + vh4 + koff) + lane);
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
                        if ((elane & 31u) == 0u) smem.norm.inj[j][sg] = v;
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
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[elane][s];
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
                        float4 v;
                        if (live_rows > 128)
                        {
                            const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(&res4[i]));
                            v = make_float4(rv[0], rv[1], rv[2], rv[3]);
                        }
                        else
                        {
                            v = res4[i];
                        }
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
                    partial, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;

                const auto *gain4 = reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH);
                auto *norm4 = reinterpret_cast<float4 *>(inv.hc_normalized_out + base);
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
                        if ((lane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[lane][s];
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
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sum_sq, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;
                const float *gain_b = inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
                const std::size_t q8_base = ShortChunk ? base : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    const float nv = qwen4exp::branch_norm_native::normalizedElement(inv.trunk_out[base + c], inv_rms, gain_b[c]);
                    if (!skip_norm_fp32_store) inv.hc_normalized_out[base + c] = nv;
                    quantizeSubgroup32(nv, norm_q8, norm_scales, nullptr, q8_base + c, (q8_base + c) >> 5);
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
                        if ((lane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
        }
    }

    __device__ __forceinline__ float phase1bInjectQuantInline(
        const DeviceNativeQuantisedMatrixDesc &q,
        const int8_t *__restrict__ norm_q8,
        const float *__restrict__ norm_scales,
        int row, int col, int bpr, int stride_b, int lane)
    {
        float sum = 0.0f;
        const auto *wp = q.payload;
        const auto *ws = static_cast<const std::uint16_t *>(q.scales);
        if (q.codebook_id == 19u)
        {
            #pragma unroll 1
            for (int b = lane; b < bpr; b += 32)
            {
                const std::size_t alin = static_cast<std::size_t>(row) * stride_b + b;
                const int4 *ap = reinterpret_cast<const int4 *>(norm_q8 + alin * 32u);
                const std::size_t wlin = static_cast<std::size_t>(b) * 4u + static_cast<std::size_t>(col);
                const int4 *wptr = reinterpret_cast<const int4 *>(wp + wlin * 32u);
                std::int32_t dot = 0;
                {
                    const int4 a0 = ap[0], w0 = wptr[0];
                    dot = rocm_integer_contract::signedDot4(a0.x, w0.x, dot);
                    dot = rocm_integer_contract::signedDot4(a0.y, w0.y, dot);
                    dot = rocm_integer_contract::signedDot4(a0.z, w0.z, dot);
                    dot = rocm_integer_contract::signedDot4(a0.w, w0.w, dot);
                }
                {
                    const int4 a1 = ap[1], w1 = wptr[1];
                    dot = rocm_integer_contract::signedDot4(a1.x, w1.x, dot);
                    dot = rocm_integer_contract::signedDot4(a1.y, w1.y, dot);
                    dot = rocm_integer_contract::signedDot4(a1.z, w1.z, dot);
                    dot = rocm_integer_contract::signedDot4(a1.w, w1.w, dot);
                }
                const float wsc = __half2float(__ushort_as_half(ws[wlin]));
                sum = device_fp32_contract::add(
                    sum, device_native_quantised_contract::singleScaleBlock(dot, wsc, norm_scales[alin]));
            }
        }
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
        else if (q.codebook_id == 4u)
        {
            #pragma unroll 1
            for (int b = lane; b < bpr; b += 32)
            {
                const std::size_t alin = static_cast<std::size_t>(row) * stride_b + b;
                const int4 *ap = reinterpret_cast<const int4 *>(norm_q8 + alin * 32u);
                const std::size_t wlin = static_cast<std::size_t>(b) * 4u + static_cast<std::size_t>(col);
                const uint4 wp0 = *reinterpret_cast<const uint4 *>(wp + wlin * 16u);
                const std::uint32_t rw[4] = {wp0.x, wp0.y, wp0.z, wp0.w};
                const int4 a0 = ap[0], a1 = ap[1];
                const std::int32_t ax[4] = {a0.x, a0.y, a0.z, a0.w};
                const std::int32_t bx[4] = {a1.x, a1.y, a1.z, a1.w};
                std::int32_t dot = 0;
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    std::uint32_t lo = 0u, hi = 0u;
                    prefill_fast_dense::decodeIQ4NLWord(rw[g], lo, hi);
                    dot = rocm_integer_contract::signedDot4(ax[g], static_cast<std::int32_t>(lo), dot);
                    dot = rocm_integer_contract::signedDot4(bx[g], static_cast<std::int32_t>(hi), dot);
                }
                const float wsc = __half2float(__ushort_as_half(ws[wlin]));
                sum = device_fp32_contract::add(
                    sum, device_native_quantised_contract::singleScaleBlock(dot, wsc, norm_scales[alin]));
            }
        }
#endif
        return sum;
    }

    template <bool GeneralCodebooks, bool EnableQuantInj = false>
    __device__ __forceinline__ void phase1bInjectExport(
        const PrefillHCFFNInvocation &inv,
        PrefillDecoder &decoder,
        const float *__restrict__ inj_partials,
        const int8_t *__restrict__ norm_q8,
        const float *__restrict__ norm_scales,
        int live_rows,
        int norm_bpr_stride = 0)
    {
        if (!inv.hc_injection_out || inv.hc_injection.encoding == WeightEncoding::Absent)
            return;
        const int tid = freshTid();
        if (inv.hc_injection.encoding == WeightEncoding::FP32)
        {
            const int total_elems = live_rows * 4;
            const int total_ctas = (total_elems + kThreads - 1) / kThreads;
            for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
            {
                const int idx = c * kThreads + tid;
                if (idx >= total_elems) continue;
                const int row = idx >> 2;
                const int j = idx & 3;
                const std::size_t rb = static_cast<std::size_t>(row) * 16u + static_cast<std::size_t>(j);
                inv.hc_injection_out[idx] =
                    (inj_partials[rb + 0u] + inj_partials[rb + 4u]) +
                    (inj_partials[rb + 8u] + inj_partials[rb + 12u]);
            }
            return;
        }
        // General FP16/BF16/NativeQuantised injection
        const int K4 = inv.hidden * 4;
        const int bpr = K4 >> 5;
        const int stride_b = (norm_bpr_stride > 0) ? norm_bpr_stride : bpr;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_elems = live_rows * 4;
        const int total_ctas = (total_elems + 7) / 8;
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int elem = c * 8 + sg;
            if (elem >= total_elems) continue;
            const int row = elem >> 2;
            const int col = elem & 3;
            float sum = 0.0f;
            if (inv.hc_injection.encoding == WeightEncoding::FP16)
            {
                const uint16_t *wrow = static_cast<const uint16_t *>(inv.hc_injection.floating_weights) + static_cast<std::size_t>(col) * K4;
                const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                for (int k = lane * 4; k < K4; k += 128)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(arow + k);
                    const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + k);
                    sum = fmaf(av.x, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu))), sum);
                    sum = fmaf(av.y, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16))), sum);
                    sum = fmaf(av.z, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu))), sum);
                    sum = fmaf(av.w, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16))), sum);
                }
            }
            else if (inv.hc_injection.encoding == WeightEncoding::BF16)
            {
                const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(inv.hc_injection.floating_weights) + static_cast<std::size_t>(col) * K4;
                const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                for (int k = lane; k < K4; k += 32)
                    sum = fmaf(arow[k], __bfloat162float(wrow[k]), sum);
            }
            else if constexpr (EnableQuantInj)
            {
                if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised &&
                    (inv.hc_injection.quantised.codebook_id == 19u
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
                     || inv.hc_injection.quantised.codebook_id == 4u
#endif
                     ))
                {
                    sum = phase1bInjectQuantInline(inv.hc_injection.quantised, norm_q8, norm_scales, row, col, bpr, stride_b, lane);
                }
            }
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
            else if constexpr (GeneralCodebooks)
            {
                if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised)
                {
                    for (int b = lane; b < bpr; b += 32)
                    {
                        const std::size_t alin = static_cast<std::size_t>(row) * stride_b + b;
                        const int4 *ap = reinterpret_cast<const int4 *>(norm_q8 + alin * 32u);
                        const auto blk = prefill_universal::decodeUniversalWeightBlock(
                            decoder, inv.hc_injection.quantised, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(col), 4u);
                        sum = device_fp32_contract::add(
                            sum, prefill_universal::universalBlockContributionInlineSums(
                                     ap[0], ap[1], norm_scales[alin], blk));
                    }
                }
            }
#else
            (void)decoder; (void)norm_q8; (void)norm_scales; (void)bpr;
#endif
            sum += shflXor32(sum, 16); sum += shflXor32(sum, 8);
            sum += shflXor32(sum, 4);  sum += shflXor32(sum, 2); sum += shflXor32(sum, 1);
            if (lane == 0) inv.hc_injection_out[elem] = sum;
        }
    }

    // =========================================================================
    // Phase 2b: HC Down Split-K Reduce + /4-SiLU + Two-Term Q8 Publication
    // =========================================================================
    __device__ __forceinline__ void phase2bDownReducePublish(
        const PrefillHCFFNInvocation &inv,
        const float *__restrict__ down_partials,
        int live_rows, int sk,
        int8_t *__restrict__ p_out, float *__restrict__ ps_out,
        int8_t *__restrict__ r_out, float *__restrict__ rs_out)
    {
        const int tid = freshTid();
        const int R = __builtin_amdgcn_readfirstlane(inv.low_rank);
        const int blocks_per_row = R >> 5;
        const int total_blocks = live_rows * blocks_per_row;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;
        const std::size_t plane_stride = static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(R);

        #pragma unroll 1
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk_idx = c * 8 + sg;
            if (blk_idx >= total_blocks) continue;
            const int row = (__builtin_expect(blocks_per_row == 10, 1))
                ? static_cast<int>(static_cast<std::uint32_t>(blk_idx) / 10u)
                : (blk_idx / blocks_per_row);
            const int b = blk_idx - row * blocks_per_row;
            const int col = b * 32 + lane;
            const std::uint64_t off = static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(R) + static_cast<std::uint64_t>(col);
            float sum = 0.0f;
            if (__builtin_expect(sk == 6, 1))
            {
                const float p0 = down_partials[off + 0u * plane_stride];
                const float p1 = down_partials[off + 1u * plane_stride];
                const float p2 = down_partials[off + 2u * plane_stride];
                const float p3 = down_partials[off + 3u * plane_stride];
                const float p4 = down_partials[off + 4u * plane_stride];
                const float p5 = down_partials[off + 5u * plane_stride];
                sum = ((((p0 + p1) + p2) + p3) + p4) + p5;
            }
            else
            {
                for (int s = 0; s < sk; ++s)
                    sum += down_partials[off + static_cast<std::size_t>(s) * plane_stride];
            }
            if (inv.hc_raw_down_out && inv.hc_raw_down_out != inv.hc_activated_down_out)
                inv.hc_raw_down_out[off] = sum;

            const float scaled = sum * 0.25f;
            const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
            inv.hc_activated_down_out[off] = value;
            if (!isfinite(value)) __builtin_trap();

            float maximum = fabsf(value);
            maximum = fmaxf(maximum, fastXorF32<16>(maximum));
            maximum = fmaxf(maximum, fastXorF32<8>(maximum));
            maximum = fmaxf(maximum, fastXorF32<4>(maximum));
            maximum = fmaxf(maximum, fastXorF32<2>(maximum));
            maximum = fmaxf(maximum, fastXorF32<1>(maximum));
            const float stored = hc_down_publication::NativePositiveHalfScalePublication{}(maximum);
            const int primary = hc_down_publication::quantize(value, stored);
            {
                const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<signed char>(primary)));
                const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                if ((lane & 3) == 0)
                    *reinterpret_cast<std::uint32_t *>(p_out + off) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            const float residual = device_fp32_contract::add(
                value, -device_fp32_contract::multiply(stored, static_cast<float>(primary)));
            if (!isfinite(residual)) __builtin_trap();
            float residualMaximum = fabsf(residual);
            residualMaximum = fmaxf(residualMaximum, fastXorF32<16>(residualMaximum));
            residualMaximum = fmaxf(residualMaximum, fastXorF32<8>(residualMaximum));
            residualMaximum = fmaxf(residualMaximum, fastXorF32<4>(residualMaximum));
            residualMaximum = fmaxf(residualMaximum, fastXorF32<2>(residualMaximum));
            residualMaximum = fmaxf(residualMaximum, fastXorF32<1>(residualMaximum));
            const float residualScale = hc_down_publication::NativePositiveHalfScalePublication{}(residualMaximum);
            const int res_q = hc_down_publication::quantize(residual, residualScale);
            {
                const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<signed char>(res_q)));
                const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                if ((lane & 3) == 0)
                    *reinterpret_cast<std::uint32_t *>(r_out + off) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            if (lane == 0)
            {
                ps_out[off >> 5] = stored;
                rs_out[off >> 5] = residualScale;
            }
        }
    }

    __device__ __forceinline__ uint32_t packRouterHalf2(float h0, float h1)
    {
        const __half2 h = make_half2(__float2half_rn(h0), __float2half_rn(h1));
        return *reinterpret_cast<const uint32_t *>(&h);
    }

    // =========================================================================
    // Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8 + A_sum + SharedGateDot partials
    //   Eliminates 20.97MB normalized_out write + 41.94MB read_logits_out R+W + P3b phase & barrier!
    // =========================================================================
    template <bool ShortChunk, bool IsIQ4NL>
    __device__ __forceinline__ void phase3FusedHCUpReadQ8SumBody(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int H,
        int N4,
        int bpr)
    {
        // ShortChunk fast path: Q8_0/IQ4_NL 32x32 4-branch (2x tiles = 240 on M=83, 10 barriers vs 20, zero sMix LDS!)
        if constexpr (ShortChunk)
        {
            constexpr int Rows = 32, Cols = 32, Words = 8;
            const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
            const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
            const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
            const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
            const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
            const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 5);
            const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);
            const auto *sb0 = readfirstlanePtr(static_cast<const std::uint8_t *>(inv.scratch));
            const auto *pBase = reinterpret_cast<const int8_t *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownP]));
            const auto *rBase = reinterpret_cast<const int8_t *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownR]));
            const auto *pScBase = reinterpret_cast<const float *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownPs]));
            const auto *rScBase = reinterpret_cast<const float *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownRs]));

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
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        if constexpr (IsIQ4NL)
                        {
                            d0 = loadSAddrU4(wp, wb * 16u);
                        }
                        else
                        {
                            const std::uint32_t woff = wb * 32u;
                            d0 = loadSAddrU4(wp, woff);
                            d1 = loadSAddrU4(wp, woff + 16u);
                        }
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
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
                        if constexpr (IsIQ4NL)
                        {
                            std::int32_t w[8];
                            prefill_fast_dense::unpackDenseBlock<4>(d0, 0u, w);
                            #pragma unroll
                            for (int g = 0; g < 8; ++g) dst[g][ni] = w[g];
                        }
                        else
#endif
                        {
                            dst[0][ni] = static_cast<int32_t>(d0.x);
                            dst[1][ni] = static_cast<int32_t>(d0.y);
                            dst[2][ni] = static_cast<int32_t>(d0.z);
                            dst[3][ni] = static_cast<int32_t>(d0.w);
                            dst[4][ni] = static_cast<int32_t>(d1.x);
                            dst[5][ni] = static_cast<int32_t>(d1.y);
                            dst[6][ni] = static_cast<int32_t>(d1.z);
                            dst[7][ni] = static_cast<int32_t>(d1.w);
                        }
                        dstS[ni] = static_cast<uint16_t>(sc_raw);
                    }
                };

                float sum0[2][2]{}, sum1[2][2]{}, sum2[2][2]{}, sum3[2][2]{};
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
                        #pragma unroll 1
                        for (int bp = 0; bp < 4; bp += 2)
                        {
                            int d0p[2][2]{}, d0r[2][2]{}, d1p[2][2]{}, d1r[2][2]{};
                            #pragma unroll 4
                            for (int word = 0; word < Words; ++word)
                            {
                                const int4 prv = smem.hc_up4.sPR[cur][word][localRow2];
                                const int2 w0 = smem.hc_up4.sW[cur][bp][word][localCol2];
                                const int2 w1 = smem.hc_up4.sW[cur][bp + 1][word][localCol2];
                                const int pa[2] = {prv.x, prv.y};
                                const int ra[2] = {prv.z, prv.w};
                                const int w0a[2] = {w0.x, w0.y};
                                const int w1a[2] = {w1.x, w1.y};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], d0p[r][c]);
                                        d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], d0r[r][c]);
                                        d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], d1p[r][c]);
                                        d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], d1r[r][c]);
                                    }
                            }
                            const float2 wf0 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp][localCol2]));
                            const float2 wf1 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp + 1][localCol2]));
                            const float w0f[2] = {wf0.x, wf0.y};
                            const float w1f[2] = {wf1.x, wf1.y};
                            if (bp == 0)
                            {
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        if constexpr (IsIQ4NL)
                                        {
                                            sum0[r][c] = device_fp32_contract::add(
                                                device_fp32_contract::add(sum0[r][c], device_native_quantised_contract::singleScaleBlock(d0p[r][c], w0f[c], pf[r])),
                                                device_native_quantised_contract::singleScaleBlock(d0r[r][c], w0f[c], rf[r]));
                                            sum1[r][c] = device_fp32_contract::add(
                                                device_fp32_contract::add(sum1[r][c], device_native_quantised_contract::singleScaleBlock(d1p[r][c], w1f[c], pf[r])),
                                                device_native_quantised_contract::singleScaleBlock(d1r[r][c], w1f[c], rf[r]));
                                        }
                                        else
                                        {
                                            sum0[r][c] = fmaf(w0f[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum0[r][c]);
                                            sum1[r][c] = fmaf(w1f[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum1[r][c]);
                                        }
                                    }
                            }
                            else
                            {
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        if constexpr (IsIQ4NL)
                                        {
                                            sum2[r][c] = device_fp32_contract::add(
                                                device_fp32_contract::add(sum2[r][c], device_native_quantised_contract::singleScaleBlock(d0p[r][c], w0f[c], pf[r])),
                                                device_native_quantised_contract::singleScaleBlock(d0r[r][c], w0f[c], rf[r]));
                                            sum3[r][c] = device_fp32_contract::add(
                                                device_fp32_contract::add(sum3[r][c], device_native_quantised_contract::singleScaleBlock(d1p[r][c], w1f[c], pf[r])),
                                                device_native_quantised_contract::singleScaleBlock(d1r[r][c], w1f[c], rf[r]));
                                        }
                                        else
                                        {
                                            sum2[r][c] = fmaf(w0f[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum2[r][c]);
                                            sum3[r][c] = fmaf(w1f[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum3[r][c]);
                                        }
                                    }
                            }
                        }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline 4-branch ResidualRead + SingleQ8 + A_sum + SharedGateDot partials (zero sMix LDS!)
                {
                    auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                    const auto *inv_rms_buf = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffInjPartials]) +
                        static_cast<std::size_t>(inv.row_capacity) * 16u;
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 2;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    float2 res[2]{};
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u;
                            float2 acc = make_float2(0.0f, 0.0f);
                            auto addBr = [&](unsigned br, float s0, float s1) __attribute__((always_inline)) {
                                const float2 gv = *reinterpret_cast<const float2 *>(inv.hc_norm_gain + static_cast<std::size_t>(br) * uH + gc_h);
                                const float2 tv = *reinterpret_cast<const float2 *>(inv.trunk_out + (bt0 + br) * uH + gc_h);
                                const float ir = inv_rms_buf[bt0 + br];
                                acc.x = appendReadBranch0ULP(acc.x, s0, qwen4exp::branch_norm_native::normalizedElement(tv.x, ir, gv.x));
                                acc.y = appendReadBranch0ULP(acc.y, s1, qwen4exp::branch_norm_native::normalizedElement(tv.y, ir, gv.y));
                            };
                            addBr(0u, sum0[r][0], sum0[r][1]);
                            addBr(1u, sum1[r][0], sum1[r][1]);
                            addBr(2u, sum2[r][0], sum2[r][1]);
                            addBr(3u, sum3[r][0], sum3[r][1]);
                            res[r] = acc;
                        }
                    }
                    auto *mixed_q8 = reinterpret_cast<int8_t *>(sb + inv.scratch_off[kOffMixedQ8]);
                    auto *mixed_scales = reinterpret_cast<float *>(sb + inv.scratch_off[kOffMixedScales]);
                    auto *mixed_sums = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[kOffMixedSums]);
                    auto *gdot_partials = reinterpret_cast<float *>(sb + inv.scratch_off[kOffSharedGateSc]) +
                        static_cast<std::size_t>(inv.row_capacity);
                    const float2 shg = inv.shared_gate_inp
                        ? *reinterpret_cast<const float2 *>(inv.shared_gate_inp + gc_h)
                        : make_float2(0.0f, 0.0f);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            const float2 mv = make_float2(res[r].x * 0.25f, res[r].y * 0.25f);
                            const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                            if (inv.router_weights.encoding != WeightEncoding::NativeQuantised)
                            {
                                if (inv.hc_mixed_internal_fp16)
                                {
                                    // Pad FP16 row stride by +32 elems (+64 B) inside existing FP32 hc_mixed_out
                                    // (5,184 B = 81*64 B for H=2560, gcd(81,64)=1 -> 0 GFX9 L1 set conflicts!).
                                    const std::size_t f16_base = static_cast<std::size_t>(gr) * (static_cast<std::size_t>(uH) + 32u);
                                    reinterpret_cast<uint32_t *>(inv.hc_mixed_out)[(f16_base + gc_h) >> 1] =
                                        packRouterHalf2(mv.x, mv.y);
                                }
                                else
                                {
                                    *reinterpret_cast<float2 *>(inv.hc_mixed_out + out_base + gc_h) = mv;
                                }
                            }
                            quantizeFloat2Group16WithSum(
                                mv,
                                reinterpret_cast<std::uint16_t *>(mixed_q8 + out_base),
                                mixed_scales + (out_base >> 5),
                                mixed_sums + (out_base >> 5),
                                static_cast<std::size_t>(gc_h >> 1),
                                static_cast<std::size_t>(gc_h >> 5));
                            if (inv.shared_gate_inp)
                            {
                                if constexpr (IsIQ4NL)
                                {
                                    // Stage exact FP32 mixed row in dead inv.shared_output (overwritten in Phase 6a
                                    // Shared Down after prefillGridSync<6u>) so Phase 4b runs exact phase3b FMA order (0-ULP!).
                                    *reinterpret_cast<float2 *>(inv.shared_output + out_base + gc_h) = mv;
                                }
                                else
                                {
                                    // Explicit deterministic FMA order (matches SkipHC ShortChunk 0-ULP regardless of register scheduling).
                                    float gd = fmaf(mv.y, shg.y, __fmul_rn(mv.x, shg.x));
                                    gd += fastXorF32<8>(gd);
                                    gd += fastXorF32<4>(gd);
                                    gd += fastXorF32<2>(gd);
                                    gd += fastXorF32<1>(gd);
                                    if ((etid & 15) == 0)
                                        gdot_partials[static_cast<std::size_t>(gr) * colTilesH + (colBaseH >> 5)] = gd;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
            return;
        }

        // Fast Q8_0/IQ4_NL 32x64 2-branch fused HC_Up + ResidualRead + Q8_0 + A_sum + SharedGateDot (256B trunk bursts, 0B spills, 0-ULP exact!)
        constexpr int Rows = 32, Cols = 64, Words = 8;
        const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
        const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
        const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
        const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 6);
        const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);
        const auto *sb0 = readfirstlanePtr(static_cast<const std::uint8_t *>(inv.scratch));
        const auto *pBase = reinterpret_cast<const int8_t *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownP]));
        const auto *rBase = reinterpret_cast<const int8_t *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownR]));
        const auto *pScBase = reinterpret_cast<const float *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownPs]));
        const auto *rScBase = reinterpret_cast<const float *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownRs]));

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
                                __builtin_amdgcn_readfirstlane(static_cast<int>(inv.scratch_off[kOffDownR] - inv.scratch_off[kOffDownP])));
                            const std::uint32_t prs_delta = static_cast<std::uint32_t>(
                                __builtin_amdgcn_readfirstlane(static_cast<int>(inv.scratch_off[kOffDownRs] - inv.scratch_off[kOffDownPs])));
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
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        if constexpr (IsIQ4NL)
                        {
                            d0 = loadSAddrU4(wp, wb * 16u);
                        }
                        else
                        {
                            const std::uint32_t woff = wb * 32u;
                            d0 = loadSAddrU4(wp, woff);
                            d1 = loadSAddrU4(wp, woff + 16u);
                        }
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
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
                        if constexpr (IsIQ4NL)
                        {
                            std::int32_t w[8];
                            prefill_fast_dense::unpackDenseBlock<4>(d0, 0u, w);
                            #pragma unroll
                            for (int g = 0; g < 8; ++g) dst[g][ni] = w[g];
                        }
                        else
#endif
                        {
                            dst[0][ni] = static_cast<int32_t>(d0.x);
                            dst[1][ni] = static_cast<int32_t>(d0.y);
                            dst[2][ni] = static_cast<int32_t>(d0.z);
                            dst[3][ni] = static_cast<int32_t>(d0.w);
                            dst[4][ni] = static_cast<int32_t>(d1.x);
                            dst[5][ni] = static_cast<int32_t>(d1.y);
                            dst[6][ni] = static_cast<int32_t>(d1.z);
                            dst[7][ni] = static_cast<int32_t>(d1.w);
                        }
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
                                if constexpr (IsIQ4NL)
                                {
                                    sum0[r][c] = device_fp32_contract::add(
                                        device_fp32_contract::add(sum0[r][c], device_native_quantised_contract::singleScaleBlock(d0p[r][c], wf0[c], pf[r])),
                                        device_native_quantised_contract::singleScaleBlock(d0r[r][c], wf0[c], rf[r]));
                                    sum1[r][c] = device_fp32_contract::add(
                                        device_fp32_contract::add(sum1[r][c], device_native_quantised_contract::singleScaleBlock(d1p[r][c], wf1[c], pf[r])),
                                        device_native_quantised_contract::singleScaleBlock(d1r[r][c], wf1[c], rf[r]));
                                }
                                else
                                {
                                    sum0[r][c] = fmaf(wf0[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum0[r][c]);
                                    sum1[r][c] = fmaf(wf1[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum1[r][c]);
                                }
                            }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline ResidualRead accumulation for branches `bp_br` then `bp_br + 1` (0-ULP exact order!)
                {
                    using f32x4 = float __attribute__((ext_vector_type(4)));
                    auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                    const auto *inv_rms_buf = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffInjPartials]) +
                        static_cast<std::size_t>(inv.row_capacity) * 16u;
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 4;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    const float4 gv0 = *reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(bp_br) * uH + gc_h);
                    const float4 gv1 = *reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(bp_br + 1u) * uH + gc_h);
                    float4 res[2]{};
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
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
                            res[r] = acc;
                        }
                    }
                    if (bp_br == 0u)
                    {
                        smem.hc_up.sMix[0][etid] = res[0];
                        smem.hc_up.sMix[1][etid] = res[1];
                    }
                    else
                    {
                        auto *mixed_q8 = reinterpret_cast<int8_t *>(sb + inv.scratch_off[kOffMixedQ8]);
                        auto *mixed_scales = reinterpret_cast<float *>(sb + inv.scratch_off[kOffMixedScales]);
                        auto *mixed_sums = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[kOffMixedSums]);
                        auto *gdot_partials = reinterpret_cast<float *>(sb + inv.scratch_off[kOffSharedGateSc]) +
                            static_cast<std::size_t>(inv.row_capacity);
                        const float4 shg = inv.shared_gate_inp
                            ? *reinterpret_cast<const float4 *>(inv.shared_gate_inp + gc_h)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                        {
                            const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                            if (mFull || gr < uLive)
                            {
                                const float4 mv = make_float4(res[r].x * 0.25f, res[r].y * 0.25f, res[r].z * 0.25f, res[r].w * 0.25f);
                                const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                                if (inv.router_weights.encoding != WeightEncoding::NativeQuantised)
                                {
                                    if (inv.hc_mixed_internal_fp16)
                                    {
                                        // L2-cached packed FP16 with +32-elem (+64 B) row pad (0 GFX9 L1 set conflicts, 0-ULP exact!).
                                        const std::size_t f16_base = static_cast<std::size_t>(gr) * (static_cast<std::size_t>(uH) + 32u);
                                        const uint2 pk = make_uint2(
                                            packRouterHalf2(mv.x, mv.y),
                                            packRouterHalf2(mv.z, mv.w));
                                        *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(inv.hc_mixed_out) + f16_base + gc_h) = pk;
                                    }
                                    else if (uLive <= 128u)
                                    {
                                        *reinterpret_cast<float4 *>(inv.hc_mixed_out + out_base + gc_h) = mv;
                                    }
                                    else
                                    {
                                        __builtin_nontemporal_store(
                                            f32x4{mv.x, mv.y, mv.z, mv.w},
                                            reinterpret_cast<f32x4 *>(inv.hc_mixed_out + out_base + gc_h));
                                    }
                                }
                                auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + out_base);
                                float *sc_out = mixed_scales + (out_base >> 5);
                                std::int32_t *sm_out = mixed_sums + (out_base >> 5);
                                quantizeFloat4Group8WithSum(mv, q8_u32, sc_out, sm_out,
                                    static_cast<std::size_t>(gc_h >> 2), static_cast<std::size_t>(gc_h >> 5));
                                if (inv.shared_gate_inp)
                                {
                                    if constexpr (IsIQ4NL)
                                    {
                                        // Stage exact FP32 mixed row in dead inv.shared_output (overwritten in Phase 6a
                                        // Shared Down after prefillGridSync<6u>) so Phase 4b runs exact phase3b FMA order (0-ULP!).
                                        if (uLive > 128u)
                                            __builtin_nontemporal_store(
                                                f32x4{mv.x, mv.y, mv.z, mv.w},
                                                reinterpret_cast<f32x4 *>(inv.shared_output + out_base + gc_h));
                                        else
                                            *reinterpret_cast<float4 *>(inv.shared_output + out_base + gc_h) = mv;
                                    }
                                    else
                                    {
                                        // Explicit deterministic FMA order (matches baseline 0-ULP regardless of register scheduling).
                                        float gd = fmaf(mv.w, shg.w, fmaf(mv.z, shg.z, fmaf(mv.y, shg.y, mv.x * shg.x)));
                                        gd += fastXorF32<8>(gd);
                                        gd += fastXorF32<4>(gd);
                                        gd += fastXorF32<2>(gd);
                                        gd += fastXorF32<1>(gd);
                                        if ((etid & 15) == 0)
                                            gdot_partials[static_cast<std::size_t>(gr) * colTilesH + (colBaseH >> 6)] = gd;
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    template <bool GeneralCodebooks, bool ShortChunk, bool AllowIQ4NLHC = false>
    __device__ __forceinline__ bool phase3FusedHCUpReadQ8Sum(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        PrefillDecoder &decoder,
        int live_rows)
    {
        const int H = inv.hidden;
        const int N4 = H * 4;
        const int bpr = inv.low_rank >> 5;
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
        if constexpr (GeneralCodebooks)
        {
            if (inv.hc_up.quantised.codebook_id != 19 || (H & 63) != 0)
            {
                const auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
                const auto *pBase = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[kOffDownP]);
                const auto *pScBase = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffDownPs]);
                const auto *rBase = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[kOffDownR]);
                const auto *rScBase = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffDownRs]);
                prefill_universal::phaseUniversalHCUp32x64(
                    &smem, decoder, pBase, pScBase, rBase, rScBase,
                    inv.hc_up.quantised, inv.hc_read_logits_out, live_rows, N4, bpr);
                return false;
            }
        }
#else
        (void)decoder;
#endif
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
        if constexpr (!GeneralCodebooks && AllowIQ4NLHC)
        {
            if (__builtin_amdgcn_readfirstlane(inv.hc_up.quantised.codebook_id) == 4)
            {
                if ((H & 63) == 0)
                {
                    phase3FusedHCUpReadQ8SumBody<ShortChunk, true>(inv, smem, live_rows, H, N4, bpr);
                    return true;
                }
                const auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
                const auto *pBase = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[kOffDownP]);
                const auto *pScBase = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffDownPs]);
                const auto *rBase = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[kOffDownR]);
                const auto *rScBase = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffDownRs]);
                prefill_fast_dense::phaseFastIQ4NLHCUp32x64(
                    &smem, pBase, pScBase, rBase, rScBase,
                    inv.hc_up.quantised, inv.hc_read_logits_out, live_rows, N4, bpr);
                return false;
            }
        }
#endif
        phase3FusedHCUpReadQ8SumBody<ShortChunk, false>(inv, smem, live_rows, H, N4, bpr);
        return true;
    }

    // =========================================================================
    // Phase 3b: Fused HC_FFN_ResidualRead + SingleQ8(mixed) + A_sum(mixed)
    //           + SharedGateDot(mixed . shared_gate_inp) -> sigmoid
    //           + Zero expert_counts & ctrl[0..3] (zero extra barrier!)
    // =========================================================================
    __device__ __forceinline__ void phase3bResidualReadQ8SumSharedGate(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        std::int32_t *__restrict__ mixed_sums,
        float *__restrict__ shared_gate_sc,
        std::int32_t *__restrict__ expert_counts,
        std::int32_t *__restrict__ ctrl)
    {
        const int tid = freshTid();
        // Zero expert_counts and dynamic tile counters on CTA 0 (free!)
        if (blockIdx.x == 0u)
        {
            for (int e = tid; e < inv.num_experts; e += kThreads)
                expert_counts[e] = 0;
            if (tid < 6)
                ctrl[tid] = 0;
        }

        const int H = inv.hidden;
        const int vh = H >> 2;
        const auto *gate4 = reinterpret_cast<const float4 *>(inv.shared_gate_inp);

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < live_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t base4 = static_cast<std::size_t>(row) * 4u * H;
            const auto *n_base = reinterpret_cast<const float4 *>(inv.hc_normalized_out + base4);
            const auto *l_base = reinterpret_cast<const float4 *>(inv.hc_read_logits_out + base4);
            const std::size_t out_base = static_cast<std::size_t>(row) * H;
            auto *out4 = reinterpret_cast<float4 *>(inv.hc_mixed_out + out_base);
            auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + out_base);
            float *sc_out = mixed_scales + (out_base >> 5);
            std::int32_t *sum_out = mixed_sums + (out_base >> 5);

            float gdot = 0.0f;
            const int n_iters = (vh + kThreads - 1) / kThreads;
            #pragma unroll 1
            for (int it = 0; it < n_iters; ++it)
            {
                const int i = it * kThreads + tid;
                if (i < vh)
                {
                    float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const float4 a = n_base[i + br * vh];
                        const float4 b = l_base[i + br * vh];
                        m.x = appendReadBranch0ULP(m.x, b.x, a.x);
                        m.y = appendReadBranch0ULP(m.y, b.y, a.y);
                        m.z = appendReadBranch0ULP(m.z, b.z, a.z);
                        m.w = appendReadBranch0ULP(m.w, b.w, a.w);
                    }
                    m = make_float4(m.x * 0.25f, m.y * 0.25f, m.z * 0.25f, m.w * 0.25f);
                    if (inv.hc_mixed_internal_fp16)
                    {
                        const std::size_t f16_base = static_cast<std::size_t>(row) * (static_cast<std::size_t>(H) + 32u);
                        const uint2 pk = make_uint2(packRouterHalf2(m.x, m.y), packRouterHalf2(m.z, m.w));
                        reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(inv.hc_mixed_out) + f16_base)[i] = pk;
                    }
                    else
                    {
                        out4[i] = m;
                    }
                    quantizeFloat4Group8WithSum(m, q8_u32, sc_out, sum_out, static_cast<std::size_t>(i), static_cast<std::size_t>(i >> 3));
                    if (gate4)
                    {
                        const float4 gv = gate4[i];
                        gdot += m.x * gv.x + m.y * gv.y + m.z * gv.z + m.w * gv.w;
                    }
                }
            }
            if (gate4)
            {
                gdot += shflXor32(gdot, 16);
                gdot += shflXor32(gdot, 8);
                gdot += shflXor32(gdot, 4);
                gdot += shflXor32(gdot, 2);
                gdot += shflXor32(gdot, 1);
                const int sg = tid >> 5;
                if ((tid & 31) == 0) smem.norm.sums0[sg] = gdot;
                __syncthreads();
                if (tid == 0)
                {
                    float tot = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) tot += smem.norm.sums0[s];
                    shared_gate_sc[row] = tot;
                }
                __syncthreads();
            }
        }
    }

    /**
     * @brief Sequence-parallel HC entry for HCFFN: quantize already-allgathered FP32
     *        `hc_mixed_out` to SingleQ8 + A_sum, produce exact 0-ULP `gdot_partials` or
     *        `shared_gate_sc` matching Phase 3/3b, and zero `expert_counts` & `ctrl`.
     * @return Exact `p3_fused` flag expected by Phase 4b's `gdot_partials` reducer.
     */
    template <bool GeneralCodebooks, bool ShortChunk, bool AllowIQ4NLHC = false>
    __device__ __forceinline__ bool phaseSkipHCPrefixQuantizeMixedSumGate(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        std::int32_t *__restrict__ mixed_sums,
        float *__restrict__ shared_gate_sc,
        float *__restrict__ gdot_partials,
        std::int32_t *__restrict__ expert_counts,
        std::int32_t *__restrict__ ctrl)
    {
        const int tid = freshTid();
        if (blockIdx.x == 0u)
        {
            for (int e = tid; e < inv.num_experts; e += kThreads)
                expert_counts[e] = 0;
            if (tid < 6)
                ctrl[tid] = 0;
        }

        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int hcu_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_up.quantised.codebook_id));
        const bool p3_fused =
            (GeneralCodebooks ? (hcu_cb == 19 && (H & 63) == 0)
                              : (AllowIQ4NLHC && hcu_cb == 4 ? ((H & 63) == 0) : true));
        const bool iq4nl_p3b_gdot = AllowIQ4NLHC && p3_fused && (hcu_cb == 4);

        if (ShortChunk && p3_fused && !iq4nl_p3b_gdot)
        {
            const int h2 = H >> 1;
            const int colTilesH = H >> 5;
            const int n_iters = (h2 + kThreads - 1) / kThreads;
            const auto *gate2 = reinterpret_cast<const float2 *>(inv.shared_gate_inp);
            #pragma unroll 1
            for (int row = static_cast<int>(blockIdx.x); row < live_rows; row += static_cast<int>(gridDim.x))
            {
                const std::size_t out_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                const auto *in2 = reinterpret_cast<const float2 *>(inv.hc_mixed_out + out_base);
                auto *q8_u16 = reinterpret_cast<std::uint16_t *>(mixed_q8 + out_base);
                float *sc_out = mixed_scales + (out_base >> 5);
                std::int32_t *sum_out = mixed_sums + (out_base >> 5);
                #pragma unroll 1
                for (int it = 0; it < n_iters; ++it)
                {
                    const int i2 = it * kThreads + tid;
                    if (i2 < h2)
                    {
                        const float2 mv = in2[i2];
                        quantizeFloat2Group16WithSum(
                            mv, q8_u16, sc_out, sum_out,
                            static_cast<std::size_t>(i2), static_cast<std::size_t>(i2 >> 4));
                        if (gate2)
                        {
                            const float2 shg = gate2[i2];
                            // Explicit deterministic FMA order (matches phase3FusedHCUpReadQ8SumBody ShortChunk 0-ULP!).
                            float gd = fmaf(mv.y, shg.y, __fmul_rn(mv.x, shg.x));
                            gd += fastXorF32<8>(gd);
                            gd += fastXorF32<4>(gd);
                            gd += fastXorF32<2>(gd);
                            gd += fastXorF32<1>(gd);
                            if ((tid & 15) == 0)
                                gdot_partials[static_cast<std::size_t>(row) * colTilesH + (i2 >> 4)] = gd;
                        }
                    }
                }
            }
            return true;
        }

        const int vh = H >> 2;
        const int colTilesH = H >> 6;
        const int n_iters = (vh + kThreads - 1) / kThreads;
        const auto *gate4 = reinterpret_cast<const float4 *>(inv.shared_gate_inp);

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < live_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t out_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
            const auto *in4 = reinterpret_cast<const float4 *>(inv.hc_mixed_out + out_base);
            auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + out_base);
            float *sc_out = mixed_scales + (out_base >> 5);
            std::int32_t *sum_out = mixed_sums + (out_base >> 5);
            float gdot = 0.0f;

            #pragma unroll 1
            for (int it = 0; it < n_iters; ++it)
            {
                const int i = it * kThreads + tid;
                if (i < vh)
                {
                    const float4 mv = in4[i];
                    quantizeFloat4Group8WithSum(
                        mv, q8_u32, sc_out, sum_out,
                        static_cast<std::size_t>(i), static_cast<std::size_t>(i >> 3));
                    if (gate4)
                    {
                        if (p3_fused && iq4nl_p3b_gdot)
                        {
                            reinterpret_cast<float4 *>(inv.shared_output + out_base)[i] = mv;
                        }
                        else if (p3_fused)
                        {
                            const float4 shg = gate4[i];
                            float gd = fmaf(mv.w, shg.w, fmaf(mv.z, shg.z, fmaf(mv.y, shg.y, mv.x * shg.x)));
                            gd += fastXorF32<8>(gd);
                            gd += fastXorF32<4>(gd);
                            gd += fastXorF32<2>(gd);
                            gd += fastXorF32<1>(gd);
                            if ((tid & 15) == 0)
                                gdot_partials[static_cast<std::size_t>(row) * colTilesH + (i >> 4)] = gd;
                        }
                        else
                        {
                            const float4 gv = gate4[i];
                            gdot += mv.x * gv.x + mv.y * gv.y + mv.z * gv.z + mv.w * gv.w;
                        }
                    }
                }
            }
            if (!p3_fused && gate4)
            {
                gdot += shflXor32(gdot, 16);
                gdot += shflXor32(gdot, 8);
                gdot += shflXor32(gdot, 4);
                gdot += shflXor32(gdot, 2);
                gdot += shflXor32(gdot, 1);
                const int sg = tid >> 5;
                if ((tid & 31) == 0) smem.norm.sums0[sg] = gdot;
                __syncthreads();
                if (tid == 0)
                {
                    float tot = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) tot += smem.norm.sums0[s];
                    shared_gate_sc[row] = tot;
                }
                __syncthreads();
            }
        }
        return p3_fused;
    }

    __device__ __forceinline__ float fdot2RouterPair(uint32_t a_h2, uint32_t b_h2, float acc)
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

    // =========================================================================
    // Phase 4a (FP16 Fast Path): Double-Buffered 64x64 BK=32 v_dot2_f32_f16 Router GEMM
    //   Compile-time XIsFP16 eliminates runtime branch/cvt in hot loop; peeled unroll-2
    //   ping-pong overlaps ds_read_b128(kk+1) with 16x v_dot2_f32_f16(kk) (0B spills, 0-ULP exact!).
    // =========================================================================
    template <bool XIsFP16>
    __device__ __forceinline__ void phase4aRouterGemmFP16Dot2Impl(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        float *__restrict__ router_partials)
    {
        constexpr int BM = 64, BN = 64, BK_PAIRS = 16; // 32 FP16 elems per K tile
        const int tid = freshTid();
        const int M = live_rows;
        const int N = inv.num_experts;
        const int K = inv.hidden;
        const int kTiles = K / (BK_PAIRS * 2);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) / BN);
        const int mnTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mnTiles * router_sk);
        const int mr4 = tid & 15;
        const int nc4 = tid >> 4;
        const int mr = mr4 * 4;
        const int nc = nc4 * 4;
        const int row64 = tid >> 2;
        const int kp4 = (tid & 3) * 4; // 4 half2 pairs = 8 floats per thread
        const uint16_t *w_f16 = static_cast<const uint16_t *>(inv.router_weights.floating_weights);
        const uint16_t *x_f16_ptr = reinterpret_cast<const uint16_t *>(inv.hc_mixed_out);
        const auto *x_f16_s = readfirstlanePtr(x_f16_ptr);
        const auto *w_f16_s = readfirstlanePtr(w_f16);
        const std::uint32_t uK_f16 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(K));
        const std::uint32_t uXStride_f16 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(K + 32));
        auto *sh_x = reinterpret_cast<uint32_t (*)[BK_PAIRS][68]>(smem.router.sA);
        auto *sh_w = reinterpret_cast<uint32_t (*)[BK_PAIRS][68]>(smem.router.sB);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            // Order sk_id slowest so all mTiles*nTiles CTAs sharing a K-slice run concurrently
            // (1.75 MB working set << 4 MB L2 -> 8x L2 reuse on both x_f16 and w_f16!).
            const int sk_id = __builtin_amdgcn_readfirstlane((router_sk > 1 && mnTiles > 0) ? (tile / mnTiles) : 0);
            const int mn = __builtin_amdgcn_readfirstlane((router_sk > 1 && mnTiles > 0) ? (tile - sk_id * mnTiles) : tile);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / router_sk);
            const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / router_sk);
            if (kt0 >= kt1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 x4_reg{};
            float4 a0{}, a1{};
            uint4 w4{};
            auto issue = [&](int kt) __attribute__((always_inline)) {
                const std::uint32_t k_elem = static_cast<std::uint32_t>(kt * (BK_PAIRS * 2) + kp4 * 2);
                const int gm = m0 + row64;
                const int gn = n0 + row64;
                if (mFull || gm < M)
                {
                    if constexpr (XIsFP16)
                    {
                        // Single L2-cached 16B saddr load (padded +32-elem row stride -> 0 L1 conflicts, 0-ULP exact!)
                        const std::uint32_t xoff = (static_cast<std::uint32_t>(gm) * uXStride_f16 + k_elem) * 2u;
                        x4_reg = loadSAddrU4(x_f16_s, xoff);
                    }
                    else
                    {
                        const float4 *ap = reinterpret_cast<const float4 *>(inv.hc_mixed_out + static_cast<std::size_t>(gm) * K + k_elem);
                        a0 = ap[0]; a1 = ap[1];
                    }
                }
                else
                {
                    if constexpr (XIsFP16)
                        x4_reg = make_uint4(0u, 0u, 0u, 0u);
                    else
                    {
                        a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
                if (nFull || gn < N)
                {
                    const std::uint32_t woff = (static_cast<std::uint32_t>(gn) * uK_f16 + k_elem) * 2u;
                    w4 = loadSAddrU4(w_f16_s, woff);
                }
                else
                    w4 = make_uint4(0u, 0u, 0u, 0u);
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                if constexpr (XIsFP16)
                {
                    sh_x[buf][kp4 + 0][row64] = x4_reg.x;
                    sh_x[buf][kp4 + 1][row64] = x4_reg.y;
                    sh_x[buf][kp4 + 2][row64] = x4_reg.z;
                    sh_x[buf][kp4 + 3][row64] = x4_reg.w;
                }
                else
                {
                    sh_x[buf][kp4 + 0][row64] = packRouterHalf2(a0.x, a0.y);
                    sh_x[buf][kp4 + 1][row64] = packRouterHalf2(a0.z, a0.w);
                    sh_x[buf][kp4 + 2][row64] = packRouterHalf2(a1.x, a1.y);
                    sh_x[buf][kp4 + 3][row64] = packRouterHalf2(a1.z, a1.w);
                }
                sh_w[buf][kp4 + 0][row64] = w4.x;
                sh_w[buf][kp4 + 1][row64] = w4.y;
                sh_w[buf][kp4 + 2][row64] = w4.z;
                sh_w[buf][kp4 + 3][row64] = w4.w;
            };

            float acc[4][4]{};
            issue(kt0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int kt = kt0; kt < kt1; ++kt)
            {
                const bool hasNext = (kt + 1 < kt1);
                if (hasNext) issue(kt + 1);
                auto mac4x4 = [&](const float4 &xfv, const float4 &wfv) __attribute__((always_inline)) {
                    const uint32_t xa[4] = {__float_as_uint(xfv.x), __float_as_uint(xfv.y), __float_as_uint(xfv.z), __float_as_uint(xfv.w)};
                    const uint32_t wb[4] = {__float_as_uint(wfv.x), __float_as_uint(wfv.y), __float_as_uint(wfv.z), __float_as_uint(wfv.w)};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fdot2RouterPair(xa[i], wb[j], acc[i][j]);
                };
                float4 x0 = smem.router.sA[cur][0][mr4];
                float4 w0 = smem.router.sB[cur][0][nc4];
                #pragma unroll 1
                for (int kk = 0; kk < BK_PAIRS - 2; kk += 2)
                {
                    const float4 x1 = smem.router.sA[cur][kk + 1][mr4];
                    const float4 w1 = smem.router.sB[cur][kk + 1][nc4];
                    mac4x4(x0, w0);
                    x0 = smem.router.sA[cur][kk + 2][mr4];
                    w0 = smem.router.sB[cur][kk + 2][nc4];
                    mac4x4(x1, w1);
                }
                {
                    const float4 x1 = smem.router.sA[cur][BK_PAIRS - 1][mr4];
                    const float4 w1 = smem.router.sB[cur][BK_PAIRS - 1][nc4];
                    mac4x4(x0, w0);
                    mac4x4(x1, w1);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            const std::size_t plane_stride_rows = static_cast<std::size_t>(splitKCompactPlaneStrideRows(M));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc;
                    float *dst = router_partials + (static_cast<std::size_t>(sk_id) * plane_stride_rows + gm) * N;
                    if (nFull || gn + 3 < N)
                        *reinterpret_cast<float4 *>(dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N) dst[gn + j] = acc[i][j];
                    }
                }
            }
            __syncthreads();
        }
    }

    __device__ __forceinline__ void phase4aRouterGemmFP16Dot2(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        float *__restrict__ router_partials)
    {
        if (__builtin_expect(__builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_mixed_internal_fp16)) != 0, 1))
            phase4aRouterGemmFP16Dot2Impl<true>(inv, smem, live_rows, router_sk, router_partials);
        else
            phase4aRouterGemmFP16Dot2Impl<false>(inv, smem, live_rows, router_sk, router_partials);
    }

    // =========================================================================
    // Phase 4a: Double-Buffered 64x64 BK=16 Split-K Router GEMM (FP32 / BF16)
    // =========================================================================
    template <WeightEncoding Enc>
    __device__ __forceinline__ void phase4aRouterGemmTyped(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        float *__restrict__ router_partials)
    {
        constexpr int BM = 64, BN = 64, BK = 16;
        const int tid = freshTid();
        const int M = live_rows;
        const int N = inv.num_experts;
        const int K = inv.hidden;
        const int kTiles = K / BK;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = (N + BN - 1) / BN;
        const int totalTiles = mTiles * nTiles * router_sk;
        const int mr = (tid & 15) * 4;
        const int nc = (tid >> 4) * 4;
        const int row64 = tid >> 2;
        const int k4 = (tid & 3) * 4;
        const float *w_f32 = static_cast<const float *>(inv.router_weights.floating_weights);
        const uint16_t *w_f16 = static_cast<const uint16_t *>(inv.router_weights.floating_weights);
        const __hip_bfloat16 *w_bf16 = static_cast<const __hip_bfloat16 *>(inv.router_weights.floating_weights);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int sk_id = __builtin_amdgcn_readfirstlane(tile % router_sk);
            const int mn = __builtin_amdgcn_readfirstlane(tile / router_sk);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / router_sk);
            const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / router_sk);
            if (kt0 >= kt1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            float4 a_reg{}, b_reg{};
            auto issue = [&](int kt) __attribute__((always_inline)) {
                const int kbase = kt * BK + k4;
                const int gm = m0 + row64;
                const int gn = n0 + row64;
                if (mFull || gm < M)
                    a_reg = *reinterpret_cast<const float4 *>(inv.hc_mixed_out + static_cast<std::size_t>(gm) * K + kbase);
                else
                    a_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (nFull || gn < N)
                {
                    const std::size_t woff = static_cast<std::size_t>(gn) * K + kbase;
                    if constexpr (Enc == WeightEncoding::FP32)
                        b_reg = *reinterpret_cast<const float4 *>(w_f32 + woff);
                    else if (inv.router_weights.encoding == WeightEncoding::FP16)
                    {
                        const uint2 u = *reinterpret_cast<const uint2 *>(w_f16 + woff);
                        b_reg = make_float4(
                            __half2float(__ushort_as_half(static_cast<uint16_t>(u.x & 0xFFFFu))),
                            __half2float(__ushort_as_half(static_cast<uint16_t>(u.x >> 16))),
                            __half2float(__ushort_as_half(static_cast<uint16_t>(u.y & 0xFFFFu))),
                            __half2float(__ushort_as_half(static_cast<uint16_t>(u.y >> 16))));
                    }
                    else
                    {
                        b_reg = make_float4(
                            __bfloat162float(w_bf16[woff + 0]), __bfloat162float(w_bf16[woff + 1]),
                            __bfloat162float(w_bf16[woff + 2]), __bfloat162float(w_bf16[woff + 3]));
                    }
                }
                else
                    b_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                auto *sAf = reinterpret_cast<float (*)[16][68]>(smem.router.sA);
                auto *sBf = reinterpret_cast<float (*)[16][68]>(smem.router.sB);
                sAf[buf][k4 + 0][row64] = a_reg.x;
                sAf[buf][k4 + 1][row64] = a_reg.y;
                sAf[buf][k4 + 2][row64] = a_reg.z;
                sAf[buf][k4 + 3][row64] = a_reg.w;
                sBf[buf][k4 + 0][row64] = b_reg.x;
                sBf[buf][k4 + 1][row64] = b_reg.y;
                sBf[buf][k4 + 2][row64] = b_reg.z;
                sBf[buf][k4 + 3][row64] = b_reg.w;
            };

            float acc[4][4]{};
            issue(kt0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int kt = kt0; kt < kt1; ++kt)
            {
                const bool hasNext = (kt + 1 < kt1);
                if (hasNext) issue(kt + 1);
                const int mr4 = mr >> 2;
                const int nc4 = nc >> 2;
                #pragma unroll 2
                for (int kk = 0; kk < BK; ++kk)
                {
                    const float4 av = smem.router.sA[cur][kk][mr4];
                    const float4 bv = smem.router.sB[cur][kk][nc4];
                    const float af[4] = {av.x, av.y, av.z, av.w};
                    const float bf[4] = {bv.x, bv.y, bv.z, bv.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            const std::size_t plane_stride_rows = static_cast<std::size_t>(splitKCompactPlaneStrideRows(M));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc;
                    float *dst = router_partials + (static_cast<std::size_t>(sk_id) * plane_stride_rows + gm) * N;
                    if (nFull || gn + 3 < N)
                        *reinterpret_cast<float4 *>(dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N) dst[gn + j] = acc[i][j];
                    }
                }
            }
            __syncthreads();
        }
    }

    __device__ __forceinline__ void phase4aRouterGemm(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        float *__restrict__ router_partials)
    {
        if (inv.router_weights.encoding == WeightEncoding::FP16)
            phase4aRouterGemmFP16Dot2(inv, smem, live_rows, router_sk, router_partials);
        else if (inv.router_weights.encoding == WeightEncoding::FP32)
            phase4aRouterGemmTyped<WeightEncoding::FP32>(inv, smem, live_rows, router_sk, router_partials);
        else
            phase4aRouterGemmTyped<WeightEncoding::BF16>(inv, smem, live_rows, router_sk, router_partials);
    }

    // =========================================================================
    // Phase 4b: Fused Router Split-K Reduce + Exact Softmax + Top-K + Local Count
    //           + Deterministic SharedGateDot Partial Reduction (1 Wave64/row on GFX9!)
    // =========================================================================
    template <bool ShortChunk, bool AllowIQ4NLGdot = false>
    __device__ __forceinline__ void phase4bRouterTopKCount(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        const float *__restrict__ router_partials,
        const uint8_t *__restrict__ local_mask,
        std::int32_t *__restrict__ expert_counts,
        float *__restrict__ shared_gate_sc,
        const float *__restrict__ gdot_partials,
        bool reduce_gdot_partials,
        bool iq4nl_p3b_gdot = false)
    {
        const int tid = freshTid();
        const int E = __builtin_amdgcn_readfirstlane(inv.num_experts);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const int colTilesH = __builtin_amdgcn_readfirstlane(ShortChunk ? (inv.hidden >> 5) : (inv.hidden >> 6));
        const std::size_t sk_stride = static_cast<std::size_t>(splitKCompactPlaneStrideRows(live_rows)) * E;

#if defined(__GFX9__)
        if (E <= 512 && top_k <= 64)
        {
            // 1 Wave64 per row (4 waves/CTA = 720 concurrent rows on MI50 -> all 512 rows in 1 single wave, ZERO __syncthreads()!)
            const int w = tid >> 6;
            const int l = tid & 63;
            const int wave_id = static_cast<int>(blockIdx.x) * 4 + w;
            const int total_waves = static_cast<int>(gridDim.x) * 4;
            const int n_chunks = (E + 63) >> 6; // <= 8

            #pragma unroll 1
            for (int row = wave_id; row < inv.row_capacity; row += total_waves)
            {
                if (row >= live_rows)
                {
                    if (l < top_k)
                    {
                        const std::size_t o = static_cast<std::size_t>(row) * top_k + l;
                        inv.routing_indices_out[o] = -1.0f;
                        inv.routing_weights_out[o] = 0.0f;
                    }
                    continue;
                }
                if constexpr (AllowIQ4NLGdot)
                {
                    if (iq4nl_p3b_gdot && inv.shared_gate_inp)
                    {
                        const int vh = __builtin_amdgcn_readfirstlane(inv.hidden >> 2);
                        const auto *m4_row = reinterpret_cast<const float4 *>(inv.shared_output + static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.hidden));
                        const auto *gate4 = reinterpret_cast<const float4 *>(inv.shared_gate_inp);
                        float tot = 0.0f;
                        #pragma unroll 1
                        for (int s = 0; s < 4; ++s)
                        {
                            const int vtid = s * 64 + l;
                            float gd = 0.0f;
                            #pragma unroll 1
                            for (int i = vtid; i < vh; i += 256)
                            {
                                const float4 m = m4_row[i];
                                const float4 gv = gate4[i];
                                gd += m.x * gv.x + m.y * gv.y + m.z * gv.z + m.w * gv.w;
                            }
                            gd += shflXor32(gd, 16);
                            gd += shflXor32(gd, 8);
                            gd += shflXor32(gd, 4);
                            gd += shflXor32(gd, 2);
                            gd += shflXor32(gd, 1);
                            const float lo = __shfl(gd, 0, 64);
                            const float hi = __shfl(gd, 32, 64);
                            tot = (tot + lo) + hi;
                        }
                        if (l == 0) shared_gate_sc[row] = tot;
                    }
                }
                if (reduce_gdot_partials && (!AllowIQ4NLGdot || !iq4nl_p3b_gdot) && inv.shared_gate_inp && l == 0)
                {
                    // Vectorized float4 left-to-right sum over colTilesH (10 or 20 float4 loads for H=2560).
                    const float *gp = gdot_partials + static_cast<std::size_t>(row) * colTilesH;
                    float tot = 0.0f;
                    if (__builtin_expect(colTilesH == 40, 1))
                    {
                        const auto *gp4 = reinterpret_cast<const float4 *>(gp);
                        const float4 v0 = gp4[0], v1 = gp4[1], v2 = gp4[2], v3 = gp4[3], v4 = gp4[4];
                        const float4 v5 = gp4[5], v6 = gp4[6], v7 = gp4[7], v8 = gp4[8], v9 = gp4[9];
                        tot = (((tot + v0.x) + v0.y) + v0.z) + v0.w;
                        tot = (((tot + v1.x) + v1.y) + v1.z) + v1.w;
                        tot = (((tot + v2.x) + v2.y) + v2.z) + v2.w;
                        tot = (((tot + v3.x) + v3.y) + v3.z) + v3.w;
                        tot = (((tot + v4.x) + v4.y) + v4.z) + v4.w;
                        tot = (((tot + v5.x) + v5.y) + v5.z) + v5.w;
                        tot = (((tot + v6.x) + v6.y) + v6.z) + v6.w;
                        tot = (((tot + v7.x) + v7.y) + v7.z) + v7.w;
                        tot = (((tot + v8.x) + v8.y) + v8.z) + v8.w;
                        tot = (((tot + v9.x) + v9.y) + v9.z) + v9.w;
                    }
                    else if ((colTilesH & 3) == 0)
                    {
                        const auto *gp4 = reinterpret_cast<const float4 *>(gp);
                        const int n4 = colTilesH >> 2;
                        #pragma unroll 4
                        for (int ct4 = 0; ct4 < n4; ++ct4)
                        {
                            const float4 v = gp4[ct4];
                            tot = (((tot + v.x) + v.y) + v.z) + v.w;
                        }
                    }
                    else
                    {
                        for (int ct = 0; ct < colTilesH; ++ct) tot += gp[ct];
                    }
                    shared_gate_sc[row] = tot;
                }

                float s[8];
                const std::size_t row_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(E);
                // Burst-issue all 8 expert chunks per plane (8x HBM MLP, exact 0-ULP left-to-right sum, compact .text!).
                if (__builtin_expect(E == 512, 1))
                {
                    const float *rp = router_partials + row_base + l;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c)
                        s[c] = rp[c * 64];
                    #pragma unroll 1
                    for (int p = 1; p < router_sk; ++p)
                    {
                        const float *rpp = rp + static_cast<std::size_t>(p) * sk_stride;
                        float t[8];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                            t[c] = rpp[c * 64];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                            s[c] = __fadd_rn(s[c], t[c]);
                    }
                }
                else
                {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c)
                    {
                        const int e = c * 64 + l;
                        s[c] = (c < n_chunks && e < E)
                            ? router_partials[row_base + static_cast<std::size_t>(e)]
                            : -FLT_MAX;
                    }
                    #pragma unroll 1
                    for (int p = 1; p < router_sk; ++p)
                    {
                        const std::size_t p_base = static_cast<std::size_t>(p) * sk_stride + row_base;
                        float t[8];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                        {
                            const int e = c * 64 + l;
                            t[c] = (c < n_chunks && e < E)
                                ? router_partials[p_base + static_cast<std::size_t>(e)]
                                : 0.0f;
                        }
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                        {
                            const int e = c * 64 + l;
                            if (c < n_chunks && e < E) s[c] = __fadd_rn(s[c], t[c]);
                        }
                    }
                }
                float my_bv = -FLT_MAX;
                int my_be = 0x7fffffff;
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                {
                    const int e = c * 64 + l;
                    if (c < n_chunks && e < E && s[c] > my_bv) { my_bv = s[c]; my_be = e; }
                }

                const int xor32_addr = (l ^ 32) << 2;
                auto xor32F = [&](float v) __attribute__((always_inline)) -> float {
                    return __uint_as_float(__builtin_amdgcn_ds_bpermute(xor32_addr, static_cast<int>(__float_as_uint(v))));
                };
                auto xor32I = [&](int v) __attribute__((always_inline)) -> int {
                    return __builtin_amdgcn_ds_bpermute(xor32_addr, v);
                };

                float lm = my_bv;
                lm = fmaxf(lm, xor32F(lm));
                lm = fmaxf(lm, fastXorF32<16>(lm));
                lm = fmaxf(lm, fastXorF32<8>(lm));
                lm = fmaxf(lm, fastXorF32<4>(lm));
                lm = fmaxf(lm, fastXorF32<2>(lm));
                lm = fmaxf(lm, fastXorF32<1>(lm));

                float ls = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                {
                    const int e = c * 64 + l;
                    if (c < n_chunks && e < E)
                    {
                        const float ev = expf(s[c] - lm);
                        s[c] = ev;
                        ls += ev;
                    }
                    else
                    {
                        s[c] = -1.0f;
                    }
                }
                ls += xor32F(ls);
                ls += fastXorF32<16>(ls);
                ls += fastXorF32<8>(ls);
                ls += fastXorF32<4>(ls);
                ls += fastXorF32<2>(ls);
                ls += fastXorF32<1>(ls);
                const float inv_s = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
                my_bv = -1.0f;
                my_be = 0x7fffffff;
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                {
                    const int e = c * 64 + l;
                    if (c < n_chunks && e < E)
                    {
                        s[c] *= inv_s;
                        if (s[c] > my_bv) { my_bv = s[c]; my_be = e; }
                    }
                }

                float my_w = 0.0f;
                int my_e = -1;
                #pragma unroll 1
                for (int k = 0; k < top_k; ++k)
                {
                    float bv = my_bv;
                    int be = my_be;
                    auto mergeStep = [&](float ov, int oe) __attribute__((always_inline)) {
                        const bool take = (ov > bv) | ((ov == bv) & (oe < be));
                        bv = take ? ov : bv;
                        be = take ? oe : be;
                    };
                    { const float ov = xor32F(bv);        const int oe = xor32I(be);        mergeStep(ov, oe); }
                    { const float ov = fastXorF32<16>(bv); const int oe = fastXorI32<16>(be); mergeStep(ov, oe); }
                    { const float ov = fastXorF32<8>(bv);  const int oe = fastXorI32<8>(be);  mergeStep(ov, oe); }
                    { const float ov = fastXorF32<4>(bv);  const int oe = fastXorI32<4>(be);  mergeStep(ov, oe); }
                    { const float ov = fastXorF32<2>(bv);  const int oe = fastXorI32<2>(be);  mergeStep(ov, oe); }
                    { const float ov = fastXorF32<1>(bv);  const int oe = fastXorI32<1>(be);  mergeStep(ov, oe); }
                    if (l == k) { my_w = bv; my_e = be; }
                    if ((be & 63) == l)
                    {
                        const int win_c = be >> 6;
                        my_bv = -1.0f;
                        my_be = 0x7fffffff;
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                        {
                            if (c == win_c) s[c] = -1.0f;
                            if (s[c] > my_bv) { my_bv = s[c]; my_be = c * 64 + l; }
                        }
                    }
                }
                float ts = (l < top_k) ? my_w : 0.0f;
                ts += fastXorF32<16>(ts);
                ts += fastXorF32<8>(ts);
                ts += fastXorF32<4>(ts);
                ts += fastXorF32<2>(ts);
                ts += fastXorF32<1>(ts);
                const float ti = (inv.norm_topk_prob && ts > 0.0f) ? (1.0f / ts) : 1.0f;
                if (l < top_k)
                {
                    const std::size_t o = static_cast<std::size_t>(row) * top_k + l;
                    inv.routing_indices_out[o] = static_cast<float>(my_e);
                    inv.routing_weights_out[o] = my_w * ti;
                    // Count all E <= 512 experts into L2-resident 32-bit expert_counts; phase4c filters
                    // local_mask and publishes prefill_histogram once per expert with zero 64-bit atomics!
                    atomicAdd(&expert_counts[my_e], 1);
                }
            }
            return;
        }
#endif
        const int lane = tid & 31;
        const int sg = tid >> 5; // 0..7

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < inv.row_capacity; row += static_cast<int>(gridDim.x))
        {
            if (row >= live_rows)
            {
                for (int k = tid; k < top_k; k += kThreads)
                {
                    const std::size_t o = static_cast<std::size_t>(row) * top_k + k;
                    inv.routing_indices_out[o] = -1.0f;
                    inv.routing_weights_out[o] = 0.0f;
                }
                continue;
            }
            if constexpr (AllowIQ4NLGdot)
            {
                if (iq4nl_p3b_gdot && inv.shared_gate_inp)
                {
                    const int vh = inv.hidden >> 2;
                    const auto *m4_row = reinterpret_cast<const float4 *>(inv.shared_output + static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.hidden));
                    const auto *gate4 = reinterpret_cast<const float4 *>(inv.shared_gate_inp);
                    float gd = 0.0f;
                    #pragma unroll 1
                    for (int i = tid; i < vh; i += kThreads)
                    {
                        const float4 m = m4_row[i];
                        const float4 gv = gate4[i];
                        gd += m.x * gv.x + m.y * gv.y + m.z * gv.z + m.w * gv.w;
                    }
                    gd += shflXor32(gd, 16);
                    gd += shflXor32(gd, 8);
                    gd += shflXor32(gd, 4);
                    gd += shflXor32(gd, 2);
                    gd += shflXor32(gd, 1);
                    if (lane == 0) smem.topk.sm[sg] = gd;
                    __syncthreads();
                    if (tid == 0)
                    {
                        float tot = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) tot += smem.topk.sm[s];
                        shared_gate_sc[row] = tot;
                    }
                    __syncthreads();
                }
            }
            if (reduce_gdot_partials && (!AllowIQ4NLGdot || !iq4nl_p3b_gdot) && inv.shared_gate_inp && tid == 0)
            {
                const float *gp = gdot_partials + static_cast<std::size_t>(row) * colTilesH;
                float tot = 0.0f;
                for (int ct = 0; ct < colTilesH; ++ct) tot += gp[ct];
                shared_gate_sc[row] = tot;
            }
            const bool has0 = (tid < E);
            const bool has1 = (tid + 256 < E);
            float s0 = -FLT_MAX, s1 = -FLT_MAX;
            if (has0)
            {
                const std::size_t i0 = static_cast<std::size_t>(row) * E + tid;
                s0 = router_partials[i0];
                for (int p = 1; p < router_sk; ++p)
                    s0 = __fadd_rn(s0, router_partials[static_cast<std::size_t>(p) * sk_stride + i0]);
            }
            if (has1)
            {
                const std::size_t i1 = static_cast<std::size_t>(row) * E + (tid + 256);
                s1 = router_partials[i1];
                for (int p = 1; p < router_sk; ++p)
                    s1 = __fadd_rn(s1, router_partials[static_cast<std::size_t>(p) * sk_stride + i1]);
            }

#if defined(__GFX9__)
            const int w = tid >> 6;
            const int l = tid & 63;
            float lm = fmaxf(s0, s1);
            #pragma unroll
            for (int o = 32; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor(lm, o, 64));
            if (l == 0) smem.topk.sm[w] = lm;
            __syncthreads();
            const float gmax = fmaxf(fmaxf(smem.topk.sm[0], smem.topk.sm[1]), fmaxf(smem.topk.sm[2], smem.topk.sm[3]));

            float v0 = has0 ? expf(s0 - gmax) : 0.0f;
            float v1 = has1 ? expf(s1 - gmax) : 0.0f;
            float ls = v0 + v1;
            #pragma unroll
            for (int o = 32; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 64);
            if (l == 0) smem.topk.ss[w] = ls;
            __syncthreads();
            const float gsum = (smem.topk.ss[0] + smem.topk.ss[1]) + (smem.topk.ss[2] + smem.topk.ss[3]);
            const float inv_s = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            v0 = has0 ? (v0 * inv_s) : -1.0f;
            v1 = has1 ? (v1 * inv_s) : -1.0f;

            // Each of 4 waves extracts its local top_k with ZERO __syncthreads()!
            #pragma unroll 1
            for (int k = 0; k < top_k; ++k)
            {
                float bv = (v0 >= v1) ? v0 : v1;
                int be = (v0 >= v1) ? tid : (256 + tid);
                #pragma unroll
                for (int o = 32; o > 0; o >>= 1)
                {
                    const float ov = __shfl_xor(bv, o, 64);
                    const int oe = __shfl_xor(be, o, 64);
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                }
                if (l == 0) { smem.topk.wv[w][k] = bv; smem.topk.wi[w][k] = be; }
                if (be == tid) v0 = -1.0f;
                else if (be == 256 + tid) v1 = -1.0f;
            }
            __syncthreads();

            // Wave 0 merges 4*top_k (<=64) wave winners in 1 wave64 pass (ZERO barriers!)
            if (w == 0)
            {
                const int total_cand = 4 * top_k;
                float cv = (l < total_cand) ? smem.topk.wv[l / top_k][l % top_k] : -1.0f;
                int ce = (l < total_cand) ? smem.topk.wi[l / top_k][l % top_k] : 0x7fffffff;
                float my_w = 0.0f;
                int my_e = -1;
                #pragma unroll 1
                for (int k = 0; k < top_k; ++k)
                {
                    float bv = cv;
                    int be = ce;
                    #pragma unroll
                    for (int o = 32; o > 0; o >>= 1)
                    {
                        const float ov = __shfl_xor(bv, o, 64);
                        const int oe = __shfl_xor(be, o, 64);
                        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                    }
                    if (l == k) { my_w = bv; my_e = be; }
                    if (ce == be) { cv = -1.0f; ce = 0x7fffffff; }
                }
                float ts = (l < top_k) ? my_w : 0.0f;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ts += __shfl_xor(ts, o, 64);
                const float ti = (inv.norm_topk_prob && ts > 0.0f) ? (1.0f / ts) : 1.0f;
                if (l < top_k)
                {
                    const std::size_t o = static_cast<std::size_t>(row) * top_k + l;
                    inv.routing_indices_out[o] = static_cast<float>(my_e);
                    inv.routing_weights_out[o] = my_w * ti;
                    const bool is_local = (!local_mask || local_mask[my_e] != 0u);
                    if (is_local)
                        atomicAdd(&expert_counts[my_e], 1);
                    else if (inv.record_prefill_demand && inv.runtime_layer)
                        atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[my_e]), 1ull);
                }
            }
            __syncthreads();
#else
            float lm = fmaxf(s0, s1);
            lm = fmaxf(lm, shflXor32(lm, 16)); lm = fmaxf(lm, shflXor32(lm, 8));
            lm = fmaxf(lm, shflXor32(lm, 4));  lm = fmaxf(lm, shflXor32(lm, 2)); lm = fmaxf(lm, shflXor32(lm, 1));
            if (lane == 0) smem.topk.sm[sg] = lm;
            __syncthreads();
            if (tid < 8)
            {
                float t = smem.topk.sm[tid];
                t = fmaxf(t, __shfl_xor(t, 4, 8));
                t = fmaxf(t, __shfl_xor(t, 2, 8));
                t = fmaxf(t, __shfl_xor(t, 1, 8));
                smem.topk.sm[0] = t;
            }
            __syncthreads();
            const float gmax = smem.topk.sm[0];

            float v0 = has0 ? expf(s0 - gmax) : 0.0f;
            float v1 = has1 ? expf(s1 - gmax) : 0.0f;
            float ls = v0 + v1;
            ls += shflXor32(ls, 16); ls += shflXor32(ls, 8);
            ls += shflXor32(ls, 4);  ls += shflXor32(ls, 2); ls += shflXor32(ls, 1);
            if (lane == 0) smem.topk.ss[sg] = ls;
            __syncthreads();
            if (tid < 8)
            {
                float t = smem.topk.ss[tid];
                t += __shfl_xor(t, 4, 8);
                t += __shfl_xor(t, 2, 8);
                t += __shfl_xor(t, 1, 8);
                smem.topk.ss[0] = t;
            }
            __syncthreads();
            const float inv_s = (smem.topk.ss[0] > 0.0f) ? (1.0f / smem.topk.ss[0]) : 0.0f;
            v0 = has0 ? (v0 * inv_s) : -1.0f;
            v1 = has1 ? (v1 * inv_s) : -1.0f;

            #pragma unroll 1
            for (int k = 0; k < top_k; ++k)
            {
                const int pb = k & 1;
                float bv = (v0 >= v1) ? v0 : v1;
                int be = (v0 >= v1) ? tid : (256 + tid);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                {
                    const float ov = __shfl_xor(bv, o, 32);
                    const int oe = __shfl_xor(be, o, 32);
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                }
                if (lane == 0) { smem.topk.sv[pb][sg] = bv; smem.topk.se[pb][sg] = be; }
                __syncthreads();
                float gv = smem.topk.sv[pb][0];
                int ge = smem.topk.se[pb][0];
                #pragma unroll
                for (int j = 1; j < 8; ++j)
                {
                    if (smem.topk.sv[pb][j] > gv || (smem.topk.sv[pb][j] == gv && smem.topk.se[pb][j] < ge))
                    { gv = smem.topk.sv[pb][j]; ge = smem.topk.se[pb][j]; }
                }
                if (tid == 0) { smem.topk.sw[k] = gv; smem.topk.si[k] = ge; }
                if (ge == tid) v0 = -1.0f;
                else if (ge == 256 + tid) v1 = -1.0f;
            }
            __syncthreads();
            if (tid == 0)
            {
                float ti = 1.0f;
                if (inv.norm_topk_prob)
                {
                    float ts = 0.0f;
                    for (int k = 0; k < top_k; ++k) ts += smem.topk.sw[k];
                    if (ts > 0.0f) ti = 1.0f / ts;
                }
                for (int k = 0; k < top_k; ++k)
                {
                    const int eid = smem.topk.si[k];
                    const std::size_t o = static_cast<std::size_t>(row) * top_k + k;
                    inv.routing_indices_out[o] = static_cast<float>(eid);
                    inv.routing_weights_out[o] = smem.topk.sw[k] * ti;
                    if (E <= 512)
                    {
                        atomicAdd(&expert_counts[eid], 1);
                    }
                    else
                    {
                        const bool is_local = (!local_mask || local_mask[eid] != 0u);
                        if (is_local)
                            atomicAdd(&expert_counts[eid], 1);
                        else if (inv.record_prefill_demand && inv.runtime_layer)
                            atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[eid]), 1ull);
                    }
                }
            }
            __syncthreads();
#endif
        }
    }

    // =========================================================================
    // Phase 4c: Single-CTA 1-Pass 2-Barrier Prefix Sum + 8-Bucket Heavy-First
    //           Active-Expert Tile Directories (TM=16 -> ctrl[2], TM=24 -> ctrl[4])
    //   Uses GFX9 single-cycle DPP inclusive scan (0 ds_bpermute!) + batched single-writer
    //   prefill_histogram publication (0 64-bit atomics!), producing bit-for-bit identical
    //   expert_offsets, write_heads, and compact_tiles order!
    // =========================================================================
    template <bool ShortChunk>
    __device__ __forceinline__ void phase4cBuildCompactDirectory(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        const uint8_t *__restrict__ local_mask,
        std::int32_t *__restrict__ expert_counts,
        std::int32_t *__restrict__ expert_offsets,
        std::int32_t *__restrict__ write_heads,
        std::uint32_t *__restrict__ compact_tiles,
        std::int32_t *__restrict__ ctrl)
    {
        if (blockIdx.x != 0u) return;
        const int tid = freshTid();
        const int E = inv.num_experts;
        const int e0 = tid * 2;
        const int e1 = e0 + 1;
        const int raw_c0 = (e0 < E) ? expert_counts[e0] : 0;
        const int raw_c1 = (e1 < E) ? expert_counts[e1] : 0;
        const bool loc0 = (e0 < E) && (!local_mask || local_mask[e0] != 0u);
        const bool loc1 = (e1 < E) && (!local_mask || local_mask[e1] != 0u);
        const int c0 = loc0 ? raw_c0 : 0;
        const int c1 = loc1 ? raw_c1 : 0;
        if (!loc0 && raw_c0 > 0) expert_counts[e0] = 0;
        if (!loc1 && raw_c1 > 0) expert_counts[e1] = 0;

        auto bucketOf = [](int c) __attribute__((always_inline)) -> int {
            if (c >= 32) return 0;
            if (c >= 16) return 1;
            if (c >= 12) return 2;
            if (c >= 8)  return 3;
            if (c >= 5)  return 4;
            if (c >= 3)  return 5;
            if (c == 2)  return 6;
            if (c == 1)  return 7;
            return -1;
        };
        const int b0_id = (e0 < E) ? bucketOf(c0) : -1;
        const int b1_id = (e1 < E) ? bucketOf(c1) : -1;
        const int t16_0 = (b0_id >= 0) ? ((c0 + kMoETM - 1) / kMoETM) : 0;
        const int t16_1 = (b1_id >= 0) ? ((c1 + kMoETM - 1) / kMoETM) : 0;
        const int t24_0 = (!ShortChunk && b0_id >= 0) ? ((c0 + kMoEDnTM - 1) / kMoEDnTM) : 0;
        const int t24_1 = (!ShortChunk && b1_id >= 0) ? ((c1 + kMoEDnTM - 1) / kMoEDnTM) : 0;
        const int t32_0 = (!ShortChunk && c0 >= 17) ? ((c0 + 15) >> 5) : 0;
        const int t32_1 = (!ShortChunk && c1 >= 17) ? ((c1 + 15) >> 5) : 0;
        const int rem0 = ShortChunk ? 0 : (c0 - t32_0 * 32);
        const int rem1 = ShortChunk ? 0 : (c1 - t32_1 * 32);
        const int trem_0 = (rem0 > 0) ? 1 : 0;
        const int trem_1 = (rem1 > 0) ? 1 : 0;
        const int b32_0 = (t32_0 > 0) ? ((c0 >= 32) ? 0 : 1) : -1;
        const int b32_1 = (t32_1 > 0) ? ((c1 >= 32) ? 0 : 1) : -1;
        const int brem_0 = (rem0 >= 8) ? 0 : ((rem0 > 0) ? 1 : -1);
        const int brem_1 = (rem1 >= 8) ? 0 : ((rem1 > 0) ? 1 : -1);

        int p_tok = c0 + c1;
        std::uint32_t p16[4] = {0u, 0u, 0u, 0u};
        std::uint32_t p24[4] = {0u, 0u, 0u, 0u};
        std::uint32_t p32 = 0u, prem = 0u;
        if (b0_id >= 0)
        {
            p16[b0_id >> 1] += static_cast<std::uint32_t>(t16_0) << ((b0_id & 1) * 16);
            if constexpr (!ShortChunk)
                p24[b0_id >> 1] += static_cast<std::uint32_t>(t24_0) << ((b0_id & 1) * 16);
        }
        if (b1_id >= 0)
        {
            p16[b1_id >> 1] += static_cast<std::uint32_t>(t16_1) << ((b1_id & 1) * 16);
            if constexpr (!ShortChunk)
                p24[b1_id >> 1] += static_cast<std::uint32_t>(t24_1) << ((b1_id & 1) * 16);
        }
        if constexpr (!ShortChunk)
        {
            if (b32_0 >= 0) p32 += static_cast<std::uint32_t>(t32_0) << (b32_0 * 16);
            if (b32_1 >= 0) p32 += static_cast<std::uint32_t>(t32_1) << (b32_1 * 16);
            if (brem_0 >= 0) prem += static_cast<std::uint32_t>(trem_0) << (brem_0 * 16);
            if (brem_1 >= 0) prem += static_cast<std::uint32_t>(trem_1) << (brem_1 * 16);
        }

        const int sg = tid >> 5;
        const int ln = tid & 31;
#if defined(__GFX9__)
        auto scan32 = [](std::uint32_t x) __attribute__((always_inline)) -> std::uint32_t {
            x += __builtin_amdgcn_update_dpp(0u, x, 0x111, 0xf, 0xf, false);
            x += __builtin_amdgcn_update_dpp(0u, x, 0x112, 0xf, 0xf, false);
            x += __builtin_amdgcn_update_dpp(0u, x, 0x114, 0xf, 0xf, false);
            x += __builtin_amdgcn_update_dpp(0u, x, 0x118, 0xf, 0xf, false);
            x += __builtin_amdgcn_update_dpp(0u, x, 0x142, 0xa, 0xf, false);
            return x;
        };
        p_tok = static_cast<int>(scan32(static_cast<std::uint32_t>(p_tok)));
        #pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            p16[k] = scan32(p16[k]);
            if constexpr (!ShortChunk) p24[k] = scan32(p24[k]);
        }
        if constexpr (!ShortChunk)
        {
            p32 = scan32(p32);
            prem = scan32(prem);
        }
#else
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1)
        {
            const int nt = __shfl_up(p_tok, off, 32);
            if (ln >= off) p_tok += nt;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const std::uint32_t n16 = __shfl_up(p16[k], off, 32);
                if (ln >= off) p16[k] += n16;
                if constexpr (!ShortChunk)
                {
                    const std::uint32_t n24 = __shfl_up(p24[k], off, 32);
                    if (ln >= off) p24[k] += n24;
                }
            }
            if constexpr (!ShortChunk)
            {
                const std::uint32_t n32 = __shfl_up(p32, off, 32);
                const std::uint32_t nrm = __shfl_up(prem, off, 32);
                if (ln >= off) { p32 += n32; prem += nrm; }
            }
        }
#endif
        if (ln == 31)
        {
            smem.scan.wave_tok[sg] = p_tok;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                smem.scan.w16[sg][k] = p16[k];
                if constexpr (!ShortChunk) smem.scan.w24[sg][k] = p24[k];
            }
            if constexpr (!ShortChunk)
            {
                smem.scan.w32[sg] = p32;
                smem.scan.wrem[sg] = prem;
            }
        }
        __syncthreads();

        if (tid < 8)
        {
            int wt = smem.scan.wave_tok[tid];
            std::uint32_t w16[4], w24[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                w16[k] = smem.scan.w16[tid][k];
                if constexpr (!ShortChunk) w24[k] = smem.scan.w24[tid][k];
            }
            std::uint32_t w32v = ShortChunk ? 0u : smem.scan.w32[tid];
            std::uint32_t wremv = ShortChunk ? 0u : smem.scan.wrem[tid];
#if defined(__GFX9__)
            auto scan8 = [](std::uint32_t x) __attribute__((always_inline)) -> std::uint32_t {
                x += __builtin_amdgcn_update_dpp(0u, x, 0x111, 0xf, 0xf, false);
                x += __builtin_amdgcn_update_dpp(0u, x, 0x112, 0xf, 0xf, false);
                x += __builtin_amdgcn_update_dpp(0u, x, 0x114, 0xf, 0xf, false);
                return x;
            };
            wt = static_cast<int>(scan8(static_cast<std::uint32_t>(wt)));
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                w16[k] = scan8(w16[k]);
                if constexpr (!ShortChunk) w24[k] = scan8(w24[k]);
            }
            if constexpr (!ShortChunk)
            {
                w32v = scan8(w32v);
                wremv = scan8(wremv);
            }
#else
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1)
            {
                const int nt = __shfl_up(wt, off, 8);
                if (tid >= off) wt += nt;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    const std::uint32_t n16 = __shfl_up(w16[k], off, 8);
                    if (tid >= off) w16[k] += n16;
                    if constexpr (!ShortChunk)
                    {
                        const std::uint32_t n24 = __shfl_up(w24[k], off, 8);
                        if (tid >= off) w24[k] += n24;
                    }
                }
                if constexpr (!ShortChunk)
                {
                    const std::uint32_t n32 = __shfl_up(w32v, off, 8);
                    const std::uint32_t nrm = __shfl_up(wremv, off, 8);
                    if (tid >= off) { w32v += n32; wremv += nrm; }
                }
            }
#endif
            smem.scan.wave_tok[tid] = wt;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                smem.scan.w16[tid][k] = w16[k];
                if constexpr (!ShortChunk) smem.scan.w24[tid][k] = w24[k];
            }
            if constexpr (!ShortChunk)
            {
                smem.scan.w32[tid] = w32v;
                smem.scan.wrem[tid] = wremv;
            }
            if (tid == 7)
            {
                int b16 = 0, b24 = 0;
                #pragma unroll
                for (int b = 0; b < 8; ++b)
                {
                    smem.scan.bbase16[b] = b16;
                    b16 += static_cast<int>((w16[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu);
                    if constexpr (!ShortChunk)
                    {
                        smem.scan.bbase24[b] = b24;
                        b24 += static_cast<int>((w24[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu);
                    }
                }
                smem.scan.bbase16[8] = b16;
                if constexpr (!ShortChunk)
                {
                    smem.scan.bbase24[8] = b24;
                    const int n32_0 = static_cast<int>(w32v & 0xFFFFu);
                    const int n32_1 = static_cast<int>((w32v >> 16) & 0xFFFFu);
                    smem.scan.bbase32[0] = 0;
                    smem.scan.bbase32[1] = n32_0;
                    smem.scan.bbase32[2] = n32_0 + n32_1;
                    const int nrm_0 = static_cast<int>(wremv & 0xFFFFu);
                    const int nrm_1 = static_cast<int>((wremv >> 16) & 0xFFFFu);
                    smem.scan.bbaserem[0] = 0;
                    smem.scan.bbaserem[1] = nrm_0;
                    smem.scan.bbaserem[2] = nrm_0 + nrm_1;
                }
            }
        }
        __syncthreads();

        const int base_tok = (sg > 0) ? smem.scan.wave_tok[sg - 1] : 0;
        const int off0 = base_tok + p_tok - (c0 + c1);
        const int off1 = off0 + c0;
        if (e0 < E)
        {
            expert_offsets[e0] = off0;
            write_heads[e0] = off0;
            if (raw_c0 > 0 && inv.record_prefill_demand && inv.runtime_layer)
            {
                inv.runtime_layer->prefill_histogram[e0] += static_cast<std::uint64_t>(raw_c0);
                if (loc0)
                    inv.runtime_layer->prefill_local_histogram[e0] += static_cast<std::uint64_t>(raw_c0);
            }
        }
        if (e1 < E)
        {
            expert_offsets[e1] = off1;
            write_heads[e1] = off1;
            if (raw_c1 > 0 && inv.record_prefill_demand && inv.runtime_layer)
            {
                inv.runtime_layer->prefill_histogram[e1] += static_cast<std::uint64_t>(raw_c1);
                if (loc1)
                    inv.runtime_layer->prefill_local_histogram[e1] += static_cast<std::uint64_t>(raw_c1);
            }
        }

        const std::size_t tile_stride = static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.top_k) +
                                        static_cast<std::size_t>(E);
        std::uint32_t *compact_tiles_dn = compact_tiles + tile_stride;
        auto extractPacked = [](const std::uint32_t arr[4], int b) __attribute__((always_inline)) -> int {
            return static_cast<int>((arr[b >> 1] >> ((b & 1) * 16)) & 0xFFFFu);
        };
        auto extract2 = [](std::uint32_t word, int b) __attribute__((always_inline)) -> int {
            return static_cast<int>((word >> (b * 16)) & 0xFFFFu);
        };
        int s16_0 = 0, s24_0 = 0;
        if (b0_id >= 0)
        {
            const int sg_p16 = (sg > 0) ? extractPacked(smem.scan.w16[sg - 1], b0_id) : 0;
            const int in16 = extractPacked(p16, b0_id);
            s16_0 = smem.scan.bbase16[b0_id] + sg_p16 + in16 - (t16_0 + ((b1_id == b0_id) ? t16_1 : 0));
            for (int t = 0; t < t16_0; ++t)
                compact_tiles[s16_0 + t] = static_cast<std::uint32_t>(e0) | (static_cast<std::uint32_t>(t * kMoETM) << 16u);
            if constexpr (!ShortChunk)
            {
                const int sg_p24 = (sg > 0) ? extractPacked(smem.scan.w24[sg - 1], b0_id) : 0;
                const int in24 = extractPacked(p24, b0_id);
                s24_0 = smem.scan.bbase24[b0_id] + sg_p24 + in24 - (t24_0 + ((b1_id == b0_id) ? t24_1 : 0));
                for (int t = 0; t < t24_0; ++t)
                    compact_tiles_dn[s24_0 + t] = static_cast<std::uint32_t>(e0) | (static_cast<std::uint32_t>(t * kMoEDnTM) << 16u);
            }
        }
        if (b1_id >= 0)
        {
            const int s16_1 = (b1_id == b0_id)
                ? (s16_0 + t16_0)
                : (smem.scan.bbase16[b1_id] + ((sg > 0) ? extractPacked(smem.scan.w16[sg - 1], b1_id) : 0) +
                   extractPacked(p16, b1_id) - t16_1);
            for (int t = 0; t < t16_1; ++t)
                compact_tiles[s16_1 + t] = static_cast<std::uint32_t>(e1) | (static_cast<std::uint32_t>(t * kMoETM) << 16u);
            if constexpr (!ShortChunk)
            {
                const int s24_1 = (b1_id == b0_id)
                    ? (s24_0 + t24_0)
                    : (smem.scan.bbase24[b1_id] + ((sg > 0) ? extractPacked(smem.scan.w24[sg - 1], b1_id) : 0) +
                       extractPacked(p24, b1_id) - t24_1);
                for (int t = 0; t < t24_1; ++t)
                    compact_tiles_dn[s24_1 + t] = static_cast<std::uint32_t>(e1) | (static_cast<std::uint32_t>(t * kMoEDnTM) << 16u);
            }
        }
        if constexpr (!ShortChunk)
        {
            std::uint32_t *ct32 = compact_tiles + smem.scan.bbase16[8];
            std::uint32_t *ctrem = ct32 + smem.scan.bbase32[2];
            int s32_0 = 0, srem_0 = 0;
            if (b32_0 >= 0)
            {
                const int sg_p32 = (sg > 0) ? extract2(smem.scan.w32[sg - 1], b32_0) : 0;
                s32_0 = smem.scan.bbase32[b32_0] + sg_p32 + extract2(p32, b32_0) - (t32_0 + ((b32_1 == b32_0) ? t32_1 : 0));
                for (int t = 0; t < t32_0; ++t)
                    ct32[s32_0 + t] = static_cast<std::uint32_t>(e0) | (static_cast<std::uint32_t>(t * 32) << 16u);
            }
            if (b32_1 >= 0)
            {
                const int s32_1 = (b32_1 == b32_0)
                    ? (s32_0 + t32_0)
                    : (smem.scan.bbase32[b32_1] + ((sg > 0) ? extract2(smem.scan.w32[sg - 1], b32_1) : 0) +
                       extract2(p32, b32_1) - t32_1);
                for (int t = 0; t < t32_1; ++t)
                    ct32[s32_1 + t] = static_cast<std::uint32_t>(e1) | (static_cast<std::uint32_t>(t * 32) << 16u);
            }
            if (brem_0 >= 0)
            {
                const int sg_prm = (sg > 0) ? extract2(smem.scan.wrem[sg - 1], brem_0) : 0;
                srem_0 = smem.scan.bbaserem[brem_0] + sg_prm + extract2(prem, brem_0) - (trem_0 + ((brem_1 == brem_0) ? trem_1 : 0));
                ctrem[srem_0] = static_cast<std::uint32_t>(e0) | (static_cast<std::uint32_t>(t32_0 * 32) << 16u);
            }
            if (brem_1 >= 0)
            {
                const int srem_1 = (brem_1 == brem_0)
                    ? (srem_0 + trem_0)
                    : (smem.scan.bbaserem[brem_1] + ((sg > 0) ? extract2(smem.scan.wrem[sg - 1], brem_1) : 0) +
                       extract2(prem, brem_1) - trem_1);
                ctrem[srem_1] = static_cast<std::uint32_t>(e1) | (static_cast<std::uint32_t>(t32_1 * 32) << 16u);
            }
        }
        if (tid == 255)
        {
            const int tot_tok = smem.scan.wave_tok[7];
            expert_offsets[E] = tot_tok;
            ctrl[3] = tot_tok;
            ctrl[2] = smem.scan.bbase16[8];
            ctrl[4] = ShortChunk ? 0 : smem.scan.bbase24[8];
            ctrl[5] = ShortChunk ? 0 : smem.scan.bbase32[2];
            ctrl[6] = ShortChunk ? 0 : smem.scan.bbaserem[2];
            ctrl[7] = 0;
        }
        __syncthreads();
    }

    // =========================================================================
    // Phase 5a: Lightweight Slot-Index Scatter (only 20 KB, zero A_q8 copy!)
    // =========================================================================
    __device__ __forceinline__ void phase5aScatterSlotIds(
        const PrefillHCFFNInvocation &inv,
        int live_rows,
        const uint8_t *__restrict__ local_mask)
    {
        const int total_slots = live_rows * inv.top_k;
        const int total_ctas = (total_slots + kThreads - 1) / kThreads;
        const int tid = freshTid();
        #pragma unroll 1
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int slot = c * kThreads + tid;
            if (slot < total_slots)
            {
                const int eid = static_cast<int>(inv.routing_indices_out[slot]);
                if (eid >= 0 && eid < inv.num_experts && (!local_mask || local_mask[eid] != 0u))
                {
                    auto *sbase = static_cast<std::uint8_t *>(inv.scratch);
                    auto *write_heads = reinterpret_cast<std::int32_t *>(sbase + inv.scratch_off[15]);
                    auto *grouped_slot_ids = reinterpret_cast<std::int32_t *>(sbase + inv.scratch_off[17]);
                    const int pos = atomicAdd(&write_heads[eid], 1);
                    grouped_slot_ids[pos] = slot;
                }
            }
        }
    }

    // =========================================================================
    // Phase 6a: Shared Expert Split-K Reduce + SwiGLU + SingleQ8
    // =========================================================================
    __device__ __forceinline__ void phase6aSharedSwiGLUQ8(
        const PrefillHCFFNInvocation &inv,
        const float *__restrict__ gate_partials,
        const float *__restrict__ up_partials,
        int live_rows, int sh_sk,
        int8_t *__restrict__ act_q8,
        float *__restrict__ act_scales)
    {
        const int tid = freshTid();
        const int Fs = inv.shared_intermediate;
        const int bpr = Fs >> 5;
        const int total_blocks = live_rows * bpr;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;
        // Offset CTA start past P4b active CTAs so P4b and P6a execute concurrently on disjoint CTAs!
        const int gdim = static_cast<int>(gridDim.x);
        const int cta_off = ((inv.row_capacity + 3) >> 2) % gdim;
        const int c0 = (static_cast<int>(blockIdx.x) + gdim - cta_off) % gdim;

        for (int c = c0; c < total_ctas; c += gdim)
        {
            const int blk = c * 8 + sg;
            if (blk >= total_blocks) continue;
            const int row = blk / bpr;
            const int b = blk - row * bpr;
            const int col = b * 32 + lane;
            float g = 0.0f, u = 0.0f;
            const std::size_t sh_plane_stride = static_cast<std::size_t>(splitKCompactPlaneStrideRows(live_rows)) * static_cast<std::size_t>(Fs);
            const std::size_t base_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) + static_cast<std::size_t>(col);
            if (__builtin_expect(sh_sk == 3, 1))
            {
                const float g0 = gate_partials[base_off + 0u * sh_plane_stride];
                const float u0 = up_partials[base_off + 0u * sh_plane_stride];
                const float g1 = gate_partials[base_off + 1u * sh_plane_stride];
                const float u1 = up_partials[base_off + 1u * sh_plane_stride];
                const float g2 = gate_partials[base_off + 2u * sh_plane_stride];
                const float u2 = up_partials[base_off + 2u * sh_plane_stride];
                g = (g0 + g1) + g2;
                u = (u0 + u1) + u2;
            }
            else
            {
                #pragma unroll 1
                for (int s = 0; s < sh_sk; ++s)
                {
                    const std::size_t off = base_off + static_cast<std::size_t>(s) * sh_plane_stride;
                    g += gate_partials[off];
                    u += up_partials[off];
                }
            }
            const float silu_g = g / (1.0f + __expf(-g));
            const float val = silu_g * u;
            const std::size_t eoff = static_cast<std::size_t>(row) * Fs + col;
            quantizeSubgroup32(val, act_q8, act_scales, nullptr, eoff, static_cast<std::size_t>(row) * bpr + b);
        }
    }

    // =========================================================================
    // Helper: Fast NT-Streamed Routed MoE Weight Block Fetch & Dot (Q4_1 / Q5_1 / Q8_0)
    // =========================================================================
