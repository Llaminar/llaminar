/**
 * @file ROCmFlashAttentionDecodeGQA.cuh
 * @brief CU-Wave 32-Lane Sub-Wave GQA-Grouped Native-KV Flash-Decode for ROCm.
 *
 * Designed from gfx906 (MI50) & gfx1100 ISA physics for long-context (`> 4096`)
 * high-GQA Flash-Decode (`M=1` draft/decode AND `M=2..16` grouped verifier):
 *
 * 1. **32-Lane Sub-Wave Decomposition (`8` sub-waves / 256-thread WG = `2` tokens
 *    simultaneously per `wave64`):**
 *    - Eliminates ALL `ds_bpermute_b32` crossbar stalls! Every 32-lane XOR-butterfly
 *      reduction uses 3 conflict-free `ds_swizzle_b32` (`SWAP 16, 8, 4`) + 2
 *      single-cycle `v_add_f32_dpp` (`quad_perm` `2, 1`) on BOTH `gfx906` and
 *      `gfx1100`, batched across all `GQA_SUB` heads (`3` `s_waitcnt lgkmcnt(0)`
 *      total for `2 × GQA_SUB` head-tokens!).
 *    - `HD=256 FP16`: each lane owns 8 contiguous halves (`1 × global_load_dwordx4`),
 *      so 32 lanes read one complete 512B K/V row in ONE coalesced 128-bit load
 *      (`1024B` across the 64-lane wave!).
 * 2. **`B_c = 2` FlashAttention-2 Mini-Tile (for `FP16` `GQA_SUB <= 6`):**
 *    - Loads 2 KV tokens per sub-wave iteration (`4 × global_load_dwordx4` ILP),
 *      reuses each `ds_read_b128` Q vector across BOTH tokens (`2×` less Q LDS),
 *      rescales `O_lane` ONCE per 2 tokens (`1.5×` less O VALU), and unpacks each
 *      V vector ONCE across all `GQA_SUB` heads.
 * 3. **Single-Instruction Hardware `v_exp_f32`:**
 *    - Softmax arguments (`m_old - m_new`, `score - m_new`) are strictly `<= 0.0f`
 *      and `l >= 1.0f`, so subnormal outputs `< 1.17e-38` add 0 ULPs. Emitting
 *      direct `v_exp_f32` cuts exp ALU from 10 instructions (OCML `exp2f`) to 2.
 * 4. **Unified `M=1` & `M=2..16` Execution + Split-Outer L2 Grid:**
 *    - `M=1` and `SharedKVVerifier` (`M=2..16`) execute the exact same kernel body
 *      and exact same `selectDecodeRowConfig` split count -> guaranteed `0-ULP`
 *      (`memcmp == 0`) serial-row byte-equivalence by construction!
 *    - Split-outer grid `(row_count, num_subgroups, num_splits)` on `SharedKVVerifier`
 *      keeps all `M` continuation rows of one `559 KB` split hot in MI50's 4 MB L2.
 *
 * Included inside the anonymous namespace of `ROCmFlashAttentionKernels.hip`.
 */

#pragma once

namespace rocm_gqa_decode_detail
{
    constexpr int kSubWaveSize = 32;

    /** @brief Direct single-instruction hardware `v_exp_f32(x * log2(e))` for `x <= 0`. */
    __device__ __forceinline__ float fastExpHW(float x)
    {
        const float scaled = x * 1.4426950408889634f;
        float r;
        asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(scaled));
        return r;
    }

    /** @brief Exact 32-lane XOR-butterfly sum using `ds_swizzle` (16,8,4) + `DPP` (2,1), zero `ds_bpermute`. */
    __device__ __forceinline__ float subwave32ReduceSum(float v)
    {
        v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 0x1F));
        v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (8 << 10) | 0x1F));
        v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (4 << 10) | 0x1F));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false));
        return v;
    }

    /** @brief Exact 32-lane XOR-butterfly max using `ds_swizzle` (16,8,4) + `DPP` (2,1), zero `ds_bpermute`. */
    __device__ __forceinline__ float subwave32ReduceMax(float v)
    {
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 0x1F)));
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (8 << 10) | 0x1F)));
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (4 << 10) | 0x1F)));
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, false)));
        v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xF, 0xF, false)));
        return v;
    }

    /** @brief Batched 32-lane XOR-butterfly reduction across N values (only 3 `lgkmcnt` waits total!). */
    template <int N>
    __device__ __forceinline__ void subwave32ReduceSumBatch(float (&vals)[N])
    {
        int tmp[N];
        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (16 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);

        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (8 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);

        #pragma unroll
        for (int i = 0; i < N; ++i)
            tmp[i] = __builtin_amdgcn_ds_swizzle(__float_as_int(vals[i]), (4 << 10) | 0x1F);
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(tmp[i]);

        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(vals[i]), 0x4E, 0xF, 0xF, false));
        #pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(vals[i]), 0xB1, 0xF, 0xF, false));
    }

    /** @brief Vectorized 32-lane contiguous loader for K and V (`HEAD_DIM / 32` elems per lane). */
    template <KVTypeTag KV_TYPE, int HEAD_DIM>
    struct SubWave32Vec;

    template <>
    struct SubWave32Vec<KVTypeTag::FP16, 256>
    {
        using Raw = uint4; // 8 contiguous __half = 4 __half2 = 16B (`global_load_dwordx4`)
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            return reinterpret_cast<const uint4 *>(p)[slane];
        }
        static __device__ __forceinline__ float dot(const Raw &q, const Raw &k)
        {
            const __half2 *qh = reinterpret_cast<const __half2 *>(&q);
            const __half2 *kh = reinterpret_cast<const __half2 *>(&k);
            float d = __builtin_amdgcn_fdot2(qh[0], kh[0], 0.0f, false);
            d = __builtin_amdgcn_fdot2(qh[1], kh[1], d, false);
            d = __builtin_amdgcn_fdot2(qh[2], kh[2], d, false);
            d = __builtin_amdgcn_fdot2(qh[3], kh[3], d, false);
            return d;
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[8])
        {
            const __half2 *vh = reinterpret_cast<const __half2 *>(&v);
            const float2 f0 = __half22float2(vh[0]);
            const float2 f1 = __half22float2(vh[1]);
            const float2 f2 = __half22float2(vh[2]);
            const float2 f3 = __half22float2(vh[3]);
            out[0] = f0.x; out[1] = f0.y;
            out[2] = f1.x; out[3] = f1.y;
            out[4] = f2.x; out[5] = f2.y;
            out[6] = f3.x; out[7] = f3.y;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP16, 128>
    {
        using Raw = uint64_t; // 4 contiguous __half = 2 __half2 = 8B (`global_load_dwordx2`)
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            return reinterpret_cast<const uint64_t *>(p)[slane];
        }
        static __device__ __forceinline__ float dot(const Raw &q, const Raw &k)
        {
            const __half2 *qh = reinterpret_cast<const __half2 *>(&q);
            const __half2 *kh = reinterpret_cast<const __half2 *>(&k);
            float d = __builtin_amdgcn_fdot2(qh[0], kh[0], 0.0f, false);
            d = __builtin_amdgcn_fdot2(qh[1], kh[1], d, false);
            return d;
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[4])
        {
            const __half2 *vh = reinterpret_cast<const __half2 *>(&v);
            const float2 f0 = __half22float2(vh[0]);
            const float2 f1 = __half22float2(vh[1]);
            out[0] = f0.x; out[1] = f0.y;
            out[2] = f1.x; out[3] = f1.y;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP16, 64>
    {
        using Raw = uint32_t; // 2 contiguous __half = 1 __half2 = 4B (`global_load_dword`)
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            return reinterpret_cast<const uint32_t *>(p)[slane];
        }
        static __device__ __forceinline__ float dot(const Raw &q, const Raw &k)
        {
            const __half2 qh = *reinterpret_cast<const __half2 *>(&q);
            const __half2 kh = *reinterpret_cast<const __half2 *>(&k);
            return __builtin_amdgcn_fdot2(qh, kh, 0.0f, false);
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[2])
        {
            const __half2 vh = *reinterpret_cast<const __half2 *>(&v);
            const float2 f0 = __half22float2(vh);
            out[0] = f0.x; out[1] = f0.y;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::BF16, 256>
    {
        using Raw = uint4; // 8 contiguous hip_bfloat16 = 16B
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            return reinterpret_cast<const uint4 *>(p)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[8])
        {
            const hip_bfloat16 *vb = reinterpret_cast<const hip_bfloat16 *>(&v);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                out[i] = static_cast<float>(vb[i]);
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::BF16, 128>
    {
        using Raw = uint64_t; // 4 contiguous hip_bfloat16 = 8B
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            return reinterpret_cast<const uint64_t *>(p)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[4])
        {
            const hip_bfloat16 *vb = reinterpret_cast<const hip_bfloat16 *>(&v);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                out[i] = static_cast<float>(vb[i]);
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::BF16, 64>
    {
        using Raw = uint32_t; // 2 contiguous hip_bfloat16 = 4B
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            return reinterpret_cast<const uint32_t *>(p)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[2])
        {
            const hip_bfloat16 *vb = reinterpret_cast<const hip_bfloat16 *>(&v);
            out[0] = static_cast<float>(vb[0]);
            out[1] = static_cast<float>(vb[1]);
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP32, 256>
    {
        struct Raw { float4 a, b; };
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            const float4 *pf = reinterpret_cast<const float4 *>(p);
            return {pf[2 * slane], pf[2 * slane + 1]};
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[8])
        {
            out[0] = v.a.x; out[1] = v.a.y; out[2] = v.a.z; out[3] = v.a.w;
            out[4] = v.b.x; out[5] = v.b.y; out[6] = v.b.z; out[7] = v.b.w;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP32, 128>
    {
        using Raw = float4;
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            return reinterpret_cast<const float4 *>(p)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[4])
        {
            out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
        }
    };

    template <>
    struct SubWave32Vec<KVTypeTag::FP32, 64>
    {
        using Raw = float2;
        static __device__ __forceinline__ Raw load(const char *p, int slane)
        {
            return reinterpret_cast<const float2 *>(p)[slane];
        }
        static __device__ __forceinline__ void unpack(const Raw &v, float out[2])
        {
            out[0] = v.x; out[1] = v.y;
        }
    };

    /** @brief Stage one head's FP32 Q vector as packed FP16 into 32-lane LDS row. */
    template <int HEAD_DIM>
    static __device__ __forceinline__ typename SubWave32Vec<KVTypeTag::FP16, HEAD_DIM>::Raw
    packQFP16Lane(const float *Q_head, int slane)
    {
        constexpr int DIMS = HEAD_DIM / kSubWaveSize;
        typename SubWave32Vec<KVTypeTag::FP16, HEAD_DIM>::Raw out{};
        __half2 *dst = reinterpret_cast<__half2 *>(&out);
        const float2 *src = reinterpret_cast<const float2 *>(Q_head + slane * DIMS);
        #pragma unroll
        for (int i = 0; i < DIMS / 2; ++i)
        {
            const float2 qv = src[i];
            dst[i] = __halves2half2(__float2half(qv.x), __float2half(qv.y));
        }
        return out;
    }

    /** @brief Store lane's `HEAD_DIM / 32` contiguous O elements into epilogue LDS row. */
    template <int HEAD_DIM>
    static __device__ __forceinline__ void storeSubWaveOToLDS(
        float *__restrict__ sub_dst,
        const float *__restrict__ O_lane,
        int slane)
    {
        if constexpr (HEAD_DIM == 256)
        {
            float4 *dst4 = reinterpret_cast<float4 *>(sub_dst + slane * 8);
            dst4[0] = make_float4(O_lane[0], O_lane[1], O_lane[2], O_lane[3]);
            dst4[1] = make_float4(O_lane[4], O_lane[5], O_lane[6], O_lane[7]);
        }
        else if constexpr (HEAD_DIM == 128)
        {
            *reinterpret_cast<float4 *>(sub_dst + slane * 4) =
                make_float4(O_lane[0], O_lane[1], O_lane[2], O_lane[3]);
        }
        else
        {
            *reinterpret_cast<float2 *>(sub_dst + slane * 2) =
                make_float2(O_lane[0], O_lane[1]);
        }
    }

    /** @brief Resolve kv_len/stride/ring geometry for one row from device params or direct count. */
    static __device__ __forceinline__ void resolveRowKVParams(
        int kv_len_fallback,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        int param_row,
        bool row_local_params,
        const int *__restrict__ direct_post_append_cached_tokens,
        const int *__restrict__ direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        int &kv_len_runtime,
        int &kv_batch_stride,
        int &ring_row_origin,
        int &ring_row_capacity)
    {
        kv_len_runtime = kv_len_fallback;
        kv_batch_stride = kv_len_fallback;
        ring_row_origin = 0;
        ring_row_capacity = 0;
        if (device_params)
        {
            kv_len_runtime = device_params[param_row].kv_len;
            kv_batch_stride = device_params[param_row].kv_stride;
            ring_row_origin = device_params[param_row].ring_row_origin;
            ring_row_capacity = device_params[param_row].ring_row_capacity;
        }
        else if (direct_post_append_cached_tokens && !row_local_params)
        {
            const int raw_kv_len = *direct_post_append_cached_tokens;
            kv_len_runtime = raw_kv_len > 1 ? raw_kv_len : 1;
            kv_batch_stride =
                direct_kv_stride > kv_len_runtime ? direct_kv_stride : kv_len_runtime;
            if (direct_ring_head && direct_ring_capacity > 0)
            {
                const int diff = *direct_ring_head - kv_len_runtime;
                if ((direct_ring_capacity & (direct_ring_capacity - 1)) == 0)
                {
                    ring_row_origin = diff & (direct_ring_capacity - 1);
                }
                else
                {
                    ring_row_origin = diff % direct_ring_capacity;
                    if (ring_row_origin < 0)
                        ring_row_origin += direct_ring_capacity;
                }
                ring_row_capacity = direct_ring_capacity;
            }
        }
    }

    /**
     * @brief Unified 32-Lane Sub-Wave GQA-Grouped Flash-Decode Kernel.
     *
     * Executes both M=1 decode/draft AND M=2..16 grouped verifier (`SharedKVVerifier`)
     * / `IndependentRequest` rows through the exact same arithmetic stream, ensuring
     * `0-ULP` (`memcmp == 0`) serial-row byte-equivalence by construction.
     */
    template <KVTypeTag KV_TYPE, int HEAD_DIM, int GQA_SUB>
    __global__ __launch_bounds__(
        256,
        (HEAD_DIM <= 128 || (KV_TYPE == KVTypeTag::FP16 && GQA_SUB <= 6) || GQA_SUB <= 4) ? 2 : 1)
    void flash_decoding_gqa_rocm_kernel(
        const float *__restrict__ Q,
        const void *__restrict__ K_cache,
        const void *__restrict__ V_cache,
        float *__restrict__ O_partial,
        float *__restrict__ m_partial,
        float *__restrict__ l_partial,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        FlashDecodeRowMode row_mode,
        int query_rows_per_request,
        int num_cus,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb,
        int head_start,
        int gqa_n_rep,
        const int *__restrict__ direct_post_append_cached_tokens,
        const int *__restrict__ direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride)
    {
        static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256,
                      "ROCm GQA Flash-Decode requires HEAD_DIM in {64, 128, 256}");
        static_assert(GQA_SUB >= 2 && GQA_SUB <= 12,
                      "ROCm GQA Flash-Decode subgroup width must be in [2, 12]");

        constexpr int DIMS_PER_LANE = HEAD_DIM / kSubWaveSize;
        constexpr bool kUseTile2 = (KV_TYPE == KVTypeTag::FP16 && GQA_SUB <= 6);
        using Vec = SubWave32Vec<KV_TYPE, HEAD_DIM>;
        using FP16Vec = SubWave32Vec<KVTypeTag::FP16, HEAD_DIM>;

        const bool row_local_params = (row_mode != FlashDecodeRowMode::OrdinaryBatch);
        const bool shared_kv = (row_mode == FlashDecodeRowMode::SharedKVVerifier);

        // Split-outer grid ordering on SharedKVVerifier keeps all M rows of one
        // 559 KB split hot together inside MI50's 4 MB L2 cache.
        const int batch_idx = shared_kv ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.z);
        const int sub_idx = shared_kv ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
        const int split_idx = shared_kv ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);

        const int first_head = sub_idx * GQA_SUB;
        const int param_row = row_local_params ? batch_idx : 0;

        int kv_len_runtime = 0;
        int kv_batch_stride = 0;
        int ring_row_origin = 0;
        int ring_row_capacity = 0;
        resolveRowKVParams(
            kv_len, device_params, param_row, row_local_params,
            direct_post_append_cached_tokens, direct_ring_head,
            direct_ring_capacity, direct_kv_stride,
            kv_len_runtime, kv_batch_stride, ring_row_origin, ring_row_capacity);

        const FlashDecodeRowConfig row_config = selectDecodeRowConfig(
            kv_len_runtime,
            HEAD_DIM,
            n_heads,
            num_cus,
            num_splits,
            forced_splits_present,
            forced_splits,
            forced_tpb_present,
            forced_tpb);
        const int row_num_splits = row_config.splits;
        const int logical_threads = row_config.threads_per_block;

        if (split_idx >= row_num_splits)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const bool active_thread = (tid < logical_threads);
        const int sub_id = tid / kSubWaveSize;       // 0..7
        const int slane = tid & (kSubWaveSize - 1);  // 0..31
        const int num_subwaves =
            (logical_threads / kSubWaveSize > 0) ? (logical_threads / kSubWaveSize) : 1;

        const int effective_gqa_ratio = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
        const int kv_head_idx = (gqa_n_rep > 0)
            ? (head_start + first_head) / effective_gqa_ratio
            : first_head / effective_gqa_ratio;

        const int split_size = (kv_len_runtime + row_num_splits - 1) / row_num_splits;
        const int kv_start = split_idx * split_size;
        const int kv_end = min(kv_start + split_size, kv_len_runtime);

        if (kv_start >= kv_len_runtime)
        {
            for (int g = 0; g < GQA_SUB; ++g)
            {
                const int partial_idx = (batch_idx * n_heads + first_head + g) * num_splits + split_idx;
                if (tid == 0)
                {
                    m_partial[partial_idx] = -FLT_MAX;
                    l_partial[partial_idx] = 0.0f;
                }
                float *O_split_out = O_partial + static_cast<size_t>(partial_idx) * HEAD_DIM;
                if (tid < HEAD_DIM)
                    O_split_out[tid] = 0.0f;
            }
            return;
        }

        // Overlaid shared memory (<= 8 KB total for FP16/BF16/FP32 -> 8 WGs/CU LDS limit!).
        constexpr int kQF32Heads = (KV_TYPE == KVTypeTag::FP16) ? 1 : GQA_SUB;
        constexpr int kQFP16Heads = (KV_TYPE == KVTypeTag::FP16) ? GQA_SUB : 1;
        __shared__ union
        {
            typename FP16Vec::Raw q_fp16[kQFP16Heads][kSubWaveSize];
            float q_f32[kQF32Heads][HEAD_DIM];
            float epilogue_O[8][HEAD_DIM];
        } smem;
        __shared__ float sub_m[GQA_SUB][8];
        __shared__ float sub_l[GQA_SUB][8];
        __shared__ float sub_scales[GQA_SUB][8];

        int cache_batch_idx = batch_idx;
        if (shared_kv)
        {
            cache_batch_idx = 0;
        }
        else if (row_mode == FlashDecodeRowMode::IndependentRequest)
        {
            cache_batch_idx =
                batch_idx / (query_rows_per_request > 0 ? query_rows_per_request : 1);
        }

        constexpr size_t kElemBytes =
            (KV_TYPE == KVTypeTag::FP32) ? sizeof(float) : sizeof(uint16_t);
        const size_t row_byte_stride = static_cast<size_t>(n_kv_heads) * HEAD_DIM * kElemBytes;
        const size_t base_byte_off =
            static_cast<size_t>(cache_batch_idx) * static_cast<size_t>(kv_batch_stride) * row_byte_stride +
            static_cast<size_t>(kv_head_idx) * HEAD_DIM * kElemBytes;
        const char *K_base = reinterpret_cast<const char *>(K_cache) + base_byte_off;
        const char *V_base = reinterpret_cast<const char *>(V_cache) + base_byte_off;

        // Cooperatively stage Q for all GQA_SUB heads into conflict-free 32-lane LDS.
        if constexpr (KV_TYPE == KVTypeTag::FP16)
        {
            for (int idx = tid; idx < GQA_SUB * kSubWaveSize; idx += 256)
            {
                const int g = idx >> 5;
                const int l = idx & 31;
                const float *Q_head =
                    Q + static_cast<size_t>(batch_idx * n_heads + first_head + g) * HEAD_DIM;
                smem.q_fp16[g][l] = packQFP16Lane<HEAD_DIM>(Q_head, l);
            }
        }
        else
        {
            for (int idx = tid; idx < GQA_SUB * (HEAD_DIM / 2); idx += 256)
            {
                const int g = idx / (HEAD_DIM / 2);
                const int d2 = idx % (HEAD_DIM / 2);
                const float2 *Q_ptr2 = reinterpret_cast<const float2 *>(
                    Q + static_cast<size_t>(batch_idx * n_heads + first_head + g) * HEAD_DIM);
                reinterpret_cast<float2 *>(smem.q_f32[g])[d2] = Q_ptr2[d2];
            }
        }
        __syncthreads();

        float O_lane[GQA_SUB][DIMS_PER_LANE];
        float m_local[GQA_SUB];
        float l_local[GQA_SUB];
        #pragma unroll
        for (int g = 0; g < GQA_SUB; ++g)
        {
            m_local[g] = -FLT_MAX;
            l_local[g] = 0.0f;
            #pragma unroll
            for (int k = 0; k < DIMS_PER_LANE; ++k)
                O_lane[g][k] = 0.0f;
        }

        const unsigned ring_capacity = static_cast<unsigned>(ring_row_capacity);
        const bool ring_pow2 =
            ring_row_capacity > 0 && ((ring_capacity & (ring_capacity - 1u)) == 0u);
        const unsigned physical_stride = ring_row_capacity > 0
            ? (ring_pow2
                   ? (static_cast<unsigned>(num_subwaves) & (ring_capacity - 1u))
                   : (static_cast<unsigned>(num_subwaves) % ring_capacity))
            : static_cast<unsigned>(num_subwaves);
        unsigned physical_kv_pos = ring_row_capacity > 0
            ? (ring_pow2
                   ? ((static_cast<unsigned>(ring_row_origin) + kv_start + sub_id) &
                      (ring_capacity - 1u))
                   : ((static_cast<unsigned>(ring_row_origin) + kv_start + sub_id) %
                      ring_capacity))
            : static_cast<unsigned>(kv_start + sub_id);

        int kv_pos = kv_start + sub_id;

        if constexpr (kUseTile2)
        {
            // B_c = 2 FlashAttention-2 mini-tile: 2 KV tokens per sub-wave step,
            // 1 Q LDS load reused across both tokens, 1 O rescale per 2 tokens!
            const int kv_end_pair = kv_end - num_subwaves;
            for (; active_thread && kv_pos < kv_end_pair; kv_pos += 2 * num_subwaves)
            {
                const unsigned phys0 = physical_kv_pos;
                unsigned phys1 = phys0 + physical_stride;
                if (ring_row_capacity > 0 && phys1 >= ring_capacity)
                    phys1 -= ring_capacity;
                unsigned phys_next = phys1 + physical_stride;
                if (ring_row_capacity > 0 && phys_next >= ring_capacity)
                    phys_next -= ring_capacity;
                physical_kv_pos = phys_next;

                const char *K0_pos = K_base + static_cast<size_t>(phys0) * row_byte_stride;
                const char *K1_pos = K_base + static_cast<size_t>(phys1) * row_byte_stride;
                const char *V0_pos = V_base + static_cast<size_t>(phys0) * row_byte_stride;
                const char *V1_pos = V_base + static_cast<size_t>(phys1) * row_byte_stride;

                // Issue all 4 coalesced loads up front (`4 × global_load_dwordx4/x2`)
                // and pin scheduling so LLVM never sinks V0/V1 loads behind softmax.
                const typename Vec::Raw k0 = Vec::load(K0_pos, slane);
                const typename Vec::Raw k1 = Vec::load(K1_pos, slane);
                const typename Vec::Raw v0 = Vec::load(V0_pos, slane);
                const typename Vec::Raw v1 = Vec::load(V1_pos, slane);
                __builtin_amdgcn_sched_barrier(0);

                float dots[2 * GQA_SUB];
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const typename FP16Vec::Raw qv = smem.q_fp16[g][slane];
                    dots[g] = Vec::dot(qv, k0);
                    dots[GQA_SUB + g] = Vec::dot(qv, k1);
                }

                // Single batched 32-lane reduction for all 2*GQA_SUB scores (3 lgkmcnt waits total!)
                subwave32ReduceSumBatch(dots);

                float sc_arr[GQA_SUB];
                float p0_arr[GQA_SUB];
                float p1_arr[GQA_SUB];
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float s0 = dots[g] * softmax_scale;
                    const float s1 = dots[GQA_SUB + g] * softmax_scale;
                    const float m_tile = fmaxf(s0, s1);
                    const float m_new = fmaxf(m_local[g], m_tile);
                    const float sc = fastExpHW(m_local[g] - m_new);
                    const float p0 = fastExpHW(s0 - m_new);
                    const float p1 = fastExpHW(s1 - m_new);
                    l_local[g] = l_local[g] * sc + (p0 + p1);
                    m_local[g] = m_new;
                    sc_arr[g] = sc;
                    p0_arr[g] = p0;
                    p1_arr[g] = p1;
                }

                // Unpack V0 once -> rescale O + accumulate V0 across all GQA_SUB heads
                float vf[DIMS_PER_LANE];
                Vec::unpack(v0, vf);
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float sc = sc_arr[g];
                    const float p0 = p0_arr[g];
                    #pragma unroll
                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                        O_lane[g][k] = fmaf(p0, vf[k], O_lane[g][k] * sc);
                }

                // Unpack V1 once -> pure FMA across all GQA_SUB heads (zero rescale!)
                Vec::unpack(v1, vf);
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float p1 = p1_arr[g];
                    #pragma unroll
                    for (int k = 0; k < DIMS_PER_LANE; ++k)
                        O_lane[g][k] = fmaf(p1, vf[k], O_lane[g][k]);
                }
            }
        }

        // General single-token loop (handles B_c=2 leftover tail, FP16 GQA_SUB>=8, BF16, FP32)
        for (; active_thread && kv_pos < kv_end;
             kv_pos += num_subwaves, physical_kv_pos += physical_stride)
        {
            if (ring_row_capacity > 0 && physical_kv_pos >= ring_capacity)
                physical_kv_pos -= ring_capacity;
            const char *K_pos = K_base + static_cast<size_t>(physical_kv_pos) * row_byte_stride;
            const char *V_pos = V_base + static_cast<size_t>(physical_kv_pos) * row_byte_stride;

            const typename Vec::Raw k_raw = Vec::load(K_pos, slane);
            const typename Vec::Raw v_raw = Vec::load(V_pos, slane);

            float dots[GQA_SUB];
            if constexpr (KV_TYPE == KVTypeTag::FP16)
            {
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const typename FP16Vec::Raw qv = smem.q_fp16[g][slane];
                    dots[g] = Vec::dot(qv, k_raw);
                }
            }
            else
            {
                float kf[DIMS_PER_LANE];
                Vec::unpack(k_raw, kf);
                #pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    const float *q_ptr = smem.q_f32[g] + slane * DIMS_PER_LANE;
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < DIMS_PER_LANE; ++i)
                        d = fmaf(q_ptr[i], kf[i], d);
                    dots[g] = d;
                }
            }

            subwave32ReduceSumBatch(dots);

            float vf[DIMS_PER_LANE];
            Vec::unpack(v_raw, vf);

            #pragma unroll
            for (int g = 0; g < GQA_SUB; ++g)
            {
                const float score = dots[g] * softmax_scale;
                const float m_new = fmaxf(m_local[g], score);
                const float sc = fastExpHW(m_local[g] - m_new);
                const float pv = fastExpHW(score - m_new);
                l_local[g] = l_local[g] * sc + pv;
                m_local[g] = m_new;
                #pragma unroll
                for (int k = 0; k < DIMS_PER_LANE; ++k)
                    O_lane[g][k] = fmaf(pv, vf[k], O_lane[g][k] * sc);
            }
        }

        // Stage (m, l) for all GQA_SUB heads once before reusing Q LDS for epilogue_O.
        if (active_thread && slane == 0)
        {
            #pragma unroll
            for (int g = 0; g < GQA_SUB; ++g)
            {
                sub_m[g][sub_id] = m_local[g];
                sub_l[g][sub_id] = l_local[g];
            }
        }
        __syncthreads();

        // Compute deterministic O(8) max/scales/l_sum across all GQA_SUB heads in parallel.
        if (tid < GQA_SUB)
        {
            const int g = tid;
            float final_m = sub_m[g][0];
            for (int s = 1; s < num_subwaves; ++s)
                final_m = fmaxf(final_m, sub_m[g][s]);
            float final_l = 0.0f;
            for (int s = 0; s < num_subwaves; ++s)
            {
                const float ms = sub_m[g][s];
                const float sc = (ms > -FLT_MAX * 0.5f) ? fastExpHW(ms - final_m) : 0.0f;
                sub_scales[g][s] = sc;
                final_l = fmaf(sc, sub_l[g][s], final_l);
            }
            const int partial_idx = (batch_idx * n_heads + first_head + g) * num_splits + split_idx;
            m_partial[partial_idx] = final_m;
            l_partial[partial_idx] = final_l;
        }

        // Deterministic ascending 8-subwave epilogue merge into Split-Major O_partial.
        for (int g = 0; g < GQA_SUB; ++g)
        {
            if (active_thread)
                storeSubWaveOToLDS<HEAD_DIM>(smem.epilogue_O[sub_id], O_lane[g], slane);
            __syncthreads();

            if (tid < HEAD_DIM)
            {
                const int partial_idx = (batch_idx * n_heads + first_head + g) * num_splits + split_idx;
                float *O_split_out = O_partial + static_cast<size_t>(partial_idx) * HEAD_DIM;
                float sum = sub_scales[g][0] * smem.epilogue_O[0][tid];
                for (int s = 1; s < num_subwaves; ++s)
                    sum = fmaf(sub_scales[g][s], smem.epilogue_O[s][tid], sum);
                O_split_out[tid] = sum;
            }
            if (g + 1 < GQA_SUB)
                __syncthreads();
        }
    }

    /**
     * @brief 4-Wave Split-Parallel Deterministic Reducer for ROCm GQA Flash-Decode (`num_splits > 32`).
     *
     * Grid `(n_heads, row_count, head_dim / 64)`, Block `256` (4 logical 64-lane groups).
     * Eliminates `ds_bpermute`, OCML `expf`, and `tid==0` serial `l_sum`, and cuts per-wave
     * `O_partial` loop depth by 4× (`<= 30` splits/wave at 120 splits) while keeping a fixed
     * deterministic chunk-tree order (`M=1 == M=2..16` strict `0-ULP` on both `gfx906` & `gfx1100`).
     */
    __global__ __launch_bounds__(256, 4)
    void flash_decoding_gqa_reduce_rocm_kernel(
        const float *__restrict__ O_partial,
        const float *__restrict__ m_partial,
        const float *__restrict__ l_partial,
        float *__restrict__ O,
        int n_heads,
        int head_dim,
        int num_splits,
        int kv_len,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        FlashDecodeRowMode row_mode,
        int num_cus,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb,
        const int *__restrict__ direct_post_append_cached_tokens)
    {
        const int head_idx = static_cast<int>(blockIdx.x);
        const int batch_idx = static_cast<int>(blockIdx.y);
        const int tile_idx = static_cast<int>(blockIdx.z);
        const int tid = static_cast<int>(threadIdx.x);
        const int grp = tid >> 6;     // 0..3 (split partition)
        const int lane = tid & 63;    // 0..63 (contiguous dim within 64-dim tile)
        const int sub = tid >> 5;     // 0..7 (32-lane sub-wave)
        const int slane = tid & 31;   // 0..31

        const int param_row = (row_mode != FlashDecodeRowMode::OrdinaryBatch) ? batch_idx : 0;
        int row_kv_len = kv_len;
        if (device_params)
        {
            row_kv_len = device_params[param_row].kv_len;
        }
        else if (direct_post_append_cached_tokens &&
                 row_mode == FlashDecodeRowMode::OrdinaryBatch)
        {
            const int raw_kv_len = *direct_post_append_cached_tokens;
            row_kv_len = raw_kv_len > 1 ? raw_kv_len : 1;
        }

        const int row_num_splits =
            selectDecodeRowConfig(
                row_kv_len, head_dim, n_heads, num_cus, num_splits,
                forced_splits_present, forced_splits,
                forced_tpb_present, forced_tpb)
                .splits;
        const int clamped_splits =
            row_num_splits <= FD_MAX_SPLITS_SUPPORTED ? row_num_splits : FD_MAX_SPLITS_SUPPORTED;
        const int base_idx = (batch_idx * n_heads + head_idx) * num_splits;

        __shared__ float sub_max[4];
        __shared__ float sub_lsum[4];
        __shared__ float split_scales[FD_MAX_SPLITS_SUPPORTED];
        __shared__ float grp_O[4][64];

        // Parallel 128-split m_max across subwaves 0..3 (zero ds_bpermute!).
        float local_m = -FLT_MAX;
        if (tid < 128)
        {
            if (tid < clamped_splits)
                local_m = m_partial[base_idx + tid];
            const float sm = subwave32ReduceMax(local_m);
            if (slane == 0)
                sub_max[sub] = sm;
        }
        __syncthreads();

        const float m_max = fmaxf(fmaxf(sub_max[0], sub_max[1]), fmaxf(sub_max[2], sub_max[3]));

        // Parallel 128-split hardware v_exp_f32 + deterministic tree l_sum (zero tid==0 serial loop!).
        if (tid < 128)
        {
            float l_term = 0.0f;
            if (tid < clamped_splits)
            {
                const float sc = (local_m > -FLT_MAX * 0.5f) ? fastExpHW(local_m - m_max) : 0.0f;
                split_scales[tid] = sc;
                l_term = sc * l_partial[base_idx + tid];
            }
            const float sl = subwave32ReduceSum(l_term);
            if (slane == 0)
                sub_lsum[sub] = sl;
        }
        __syncthreads();

        const float global_l = (sub_lsum[0] + sub_lsum[1]) + (sub_lsum[2] + sub_lsum[3]);
        const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

        const int d = tile_idx * 64 + lane;
        const int chunk = (clamped_splits + 3) >> 2;
        const int s_begin = min(grp * chunk, clamped_splits);
        const int s_end = min(s_begin + chunk, clamped_splits);

        const float *O_split =
            O_partial + static_cast<size_t>(base_idx) * head_dim + d;
        float acc = 0.0f;
        int s = s_begin;
        for (; s + 3 < s_end; s += 4)
        {
            const float v0 = O_split[static_cast<size_t>(s + 0) * head_dim];
            const float v1 = O_split[static_cast<size_t>(s + 1) * head_dim];
            const float v2 = O_split[static_cast<size_t>(s + 2) * head_dim];
            const float v3 = O_split[static_cast<size_t>(s + 3) * head_dim];
            acc = fmaf(split_scales[s + 0], v0, acc);
            acc = fmaf(split_scales[s + 1], v1, acc);
            acc = fmaf(split_scales[s + 2], v2, acc);
            acc = fmaf(split_scales[s + 3], v3, acc);
        }
        for (; s < s_end; ++s)
            acc = fmaf(split_scales[s], O_split[static_cast<size_t>(s) * head_dim], acc);

        grp_O[grp][lane] = acc;
        __syncthreads();

        if (grp == 0)
        {
            const float sum = (grp_O[0][lane] + grp_O[1][lane]) + (grp_O[2][lane] + grp_O[3][lane]);
            O[static_cast<size_t>(batch_idx * n_heads + head_idx) * head_dim + d] = sum * inv_l;
        }
    }

    static void launchROCmGQADecodeReduce(
        const float *O_partial,
        const float *m_partial,
        const float *l_partial,
        float *O,
        int row_count,
        int n_heads,
        int head_dim,
        int num_splits,
        int kv_len,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        FlashDecodeRowMode row_mode,
        int num_cus,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb,
        const int *direct_post_append_cached_tokens,
        hipStream_t hip_stream)
    {
        const int output_tiles = head_dim / 64;
        const dim3 grid(n_heads, row_count, output_tiles);
        hipLaunchKernelGGL(
            flash_decoding_gqa_reduce_rocm_kernel,
            grid, dim3(256), 0, hip_stream,
            O_partial, m_partial, l_partial, O,
            n_heads, head_dim, num_splits, kv_len,
            device_params, row_mode, num_cus,
            forced_splits_present, forced_splits,
            forced_tpb_present, forced_tpb,
            direct_post_append_cached_tokens);
    }

    /** @brief Dispatch `flash_decoding_gqa_rocm_kernel` across compiled `(HEAD_DIM, GQA_SUB)`. */
    template <KVTypeTag KV_TYPE, int HEAD_DIM>
    static bool launchGQASubgroupDispatch(
        int gqa_sub,
        dim3 grid,
        hipStream_t hip_stream,
        const float *Q, const void *K_cache, const void *V_cache,
        float *O_partial, float *m_partial, float *l_partial,
        int kv_len, int n_heads, int n_kv_heads, int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        FlashDecodeRowMode row_mode, int query_rows_per_request, int num_cus,
        bool forced_splits_present, int forced_splits,
        bool forced_tpb_present, int forced_tpb,
        int head_start, int gqa_n_rep,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride)
    {
        auto launch = [&](auto gqa_tag)
        {
            constexpr int SUB = decltype(gqa_tag)::value;
            hipLaunchKernelGGL(
                (flash_decoding_gqa_rocm_kernel<KV_TYPE, HEAD_DIM, SUB>),
                grid, dim3(256), 0, hip_stream,
                Q, K_cache, V_cache, O_partial, m_partial, l_partial,
                kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
                device_params, row_mode, query_rows_per_request, num_cus,
                forced_splits_present, forced_splits,
                forced_tpb_present, forced_tpb,
                head_start, gqa_n_rep,
                direct_post_append_cached_tokens, direct_ring_head,
                direct_ring_capacity, direct_kv_stride);
        };
        switch (gqa_sub)
        {
        case 2: launch(std::integral_constant<int, 2>{}); return true;
        case 3: launch(std::integral_constant<int, 3>{}); return true;
        case 4: launch(std::integral_constant<int, 4>{}); return true;
        case 6: launch(std::integral_constant<int, 6>{}); return true;
        case 8:
            if constexpr (KV_TYPE != KVTypeTag::FP16)
            {
                launch(std::integral_constant<int, 8>{});
                return true;
            }
            return false;
        default:
            return false;
        }
    }

    /**
     * @brief Launch the CU-wave 32-lane sub-wave GQA-grouped Flash-Decode kernel.
     *
     * Activates exclusively on long-context (`num_splits > FD_LEGACY_MAX_SPLITS`,
     * i.e. `kv_capacity > 4096`) high-GQA shapes across FP16/BF16/FP32 and
     * HEAD_DIM in {64, 128, 256}. Short-context (`<= 4096`, L2-resident) shapes
     * remain on `flash_decoding_mi50_kernel` for zero regression and exact `0-ULP`
     * short-context parity. Always followed by parallel `flash_decoding_reduce_mi50_kernel<true>`.
     */
    template <KVTypeTag KV_TYPE>
    static bool tryLaunchROCmGQADecode(
        const float *Q, const void *K_cache, const void *V_cache,
        float *O_partial, float *m_partial, float *l_partial,
        int row_count, int kv_len,
        int n_heads, int n_kv_heads, int head_dim, int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        FlashDecodeRowMode row_mode, int query_rows_per_request, int num_cus,
        bool forced_splits_present, int forced_splits,
        bool forced_tpb_present, int forced_tpb,
        int head_start, int gqa_n_rep,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        hipStream_t hip_stream)
    {
        if constexpr (KV_TYPE == KVTypeTag::Q8_1)
        {
            return false;
        }
        else
        {
            if (num_splits <= FD_LEGACY_MAX_SPLITS)
                return false;
            if (head_dim != 64 && head_dim != 128 && head_dim != 256)
                return false;

            const bool shared_kv = (row_mode == FlashDecodeRowMode::SharedKVVerifier);
            // Identical max_sub across M=1 and M=2..16 (<=6 on FP16 so every ratio uses
            // B_c=2 and VGPR<=128 -> 2 WGs/CU; <=8 on BF16/FP32), guaranteeing strict
            // 0-ULP serial-row byte-equivalence across all GQA ratios (4:1, 6:1, 8:1, 12:1).
            const int max_sub_for_type = (KV_TYPE == KVTypeTag::FP16) ? 6 : 8;
            const int gqa_sub =
                llaminar2::rocm::fa2_policy::selectROCmGQADecodeSubgroupWidth(
                    n_heads, n_kv_heads, head_start, gqa_n_rep, max_sub_for_type);
            if (gqa_sub < 2)
                return false;

            const int num_subgroups = n_heads / gqa_sub;
            const dim3 grid = shared_kv
                                  ? dim3(row_count, num_subgroups, num_splits)
                                  : dim3(num_subgroups, num_splits, row_count);

            if (head_dim == 256)
            {
                return launchGQASubgroupDispatch<KV_TYPE, 256>(
                    gqa_sub, grid, hip_stream,
                    Q, K_cache, V_cache, O_partial, m_partial, l_partial,
                    kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
                    device_params, row_mode, query_rows_per_request, num_cus,
                    forced_splits_present, forced_splits,
                    forced_tpb_present, forced_tpb,
                    head_start, gqa_n_rep,
                    direct_post_append_cached_tokens, direct_ring_head,
                    direct_ring_capacity, direct_kv_stride);
            }
            if (head_dim == 128)
            {
                return launchGQASubgroupDispatch<KV_TYPE, 128>(
                    gqa_sub, grid, hip_stream,
                    Q, K_cache, V_cache, O_partial, m_partial, l_partial,
                    kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
                    device_params, row_mode, query_rows_per_request, num_cus,
                    forced_splits_present, forced_splits,
                    forced_tpb_present, forced_tpb,
                    head_start, gqa_n_rep,
                    direct_post_append_cached_tokens, direct_ring_head,
                    direct_ring_capacity, direct_kv_stride);
            }
            return launchGQASubgroupDispatch<KV_TYPE, 64>(
                gqa_sub, grid, hip_stream,
                Q, K_cache, V_cache, O_partial, m_partial, l_partial,
                kv_len, n_heads, n_kv_heads, num_splits, softmax_scale,
                device_params, row_mode, query_rows_per_request, num_cus,
                forced_splits_present, forced_splits,
                forced_tpb_present, forced_tpb,
                head_start, gqa_n_rep,
                direct_post_append_cached_tokens, direct_ring_head,
                direct_ring_capacity, direct_kv_stride);
        }
    }
} // namespace rocm_gqa_decode_detail
