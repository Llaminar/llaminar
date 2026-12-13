/**
 * @file CUDAFlashAttentionDecodeGQA.cuh
 * @brief Vectorized `LDS.128`-Q, `cp.async.cg`, chunk-ILP GQA-grouped SM-wave CUDA Flash-Decode (Shard 6).
 *
 * Groups up to 12 consecutive local query heads sharing one physical `kv_head_idx`
 * into a single 256-thread (8-warp) CTA so each KV byte is read from DRAM once
 * instead of `GQA_SUB` times.
 *
 * Microarchitecture (sm_86 Ampere MIO + DRAM roofline):
 * - Query vectors (`<= 12 KB` at GQA_SUB=12, HD=256) are cooperatively packed once
 *   at CTA start into conflict-free `float4`/`float2` per-lane vectors in shared
 *   memory (`q_vec[G][v][lane_id]`, matching `d = lane_id + o * 32`), cutting hot-loop
 *   Q SMEM ops by 4x (`96 -> 24` `LDS.128` at HD256 G12, `48 -> 12` at HD256 G6) with
 *   zero bank conflicts and exact ascending FMA order.
 * - K/V rows stream directly from global memory into warp-private SMEM via Ampere
 *   `cp.async.cg` (3 stages for HD256 GQA>=8 FP16/BF16, 2 stages for HD256 FP32,
 *   4 stages otherwise — fits inside 48 KB static SMEM with zero opt-in).
 * - Per-warp softmax state `(m_local, l_local)` stays in registers (zero hot-loop
 *   `block_m`/`block_l` SMEM traffic for `GQA_SUB <= 8`, and `m_local` in registers
 *   for `GQA_SUB == 12`!), while `uint4` packed V caching on FP16/BF16 HD256 keeps
 *   all `63/63` kernels strictly `STACK:0 LOCAL:0`.
 * - Epilogue folds `EPILOGUE_BATCH` heads in parallel inside the reused `smem.block_O`
 *   overlay (cutting `GQA_SUB=12` epilogue barriers from 24 to 6 for fast short-KV `p595`).
 *
 * Preserves the exact split partition, 8-warp KV stride, ascending FMA order,
 * online softmax recurrence, and ordered 0..7 warp fold of
 * `flash_decoding_nativekv_kernel` for strict 0-ULP byte-equivalence at matched
 * split counts and between serial M=1 decode and grouped M=2..16 MTP verifiers.
 */

#pragma once

    /** @brief Compile-time unroller for register-resident arrays and interleaved chunk ILP. */
    template <int N, typename Fn>
    __device__ __forceinline__ void gqaStaticFor(Fn &&fn)
    {
        [&]<int... Is>(std::integer_sequence<int, Is...>) {
            (fn.template operator()<Is>(), ...);
        }(std::make_integer_sequence<int, N>{});
    }

    /** @brief Convert two packed native 16-bit cache elements to exact FP32. */
    template <NativeKVType KV_TYPE>
    __device__ __forceinline__ float2 unpackNativeKV16Pair(uint32_t packed)
    {
        if constexpr (KV_TYPE == NativeKVType::FP16)
        {
            __half2 h2;
            memcpy(&h2, &packed, sizeof(h2));
            return __half22float2(h2);
        }
        else
        {
            __nv_bfloat162 b2;
            memcpy(&b2, &packed, sizeof(b2));
            return __bfloat1622float2(b2);
        }
    }

    /** @brief Compute initial physical KV row index with optional ring wrap (called once before loop). */
    __device__ __forceinline__ int kvDecodeInitialPhysPos(
        int kv_pos,
        int ring_row_origin,
        int ring_row_capacity)
    {
        if (ring_row_capacity > 0)
        {
            return (ring_row_origin + kv_pos) % ring_row_capacity;
        }
        return kv_pos;
    }

    /** @brief Advance physical KV row index by warp stride without integer division/modulo. */
    __device__ __forceinline__ int kvDecodeAdvancePhysPos(
        int phys_pos,
        int step,
        int ring_row_capacity)
    {
        phys_pos += step;
        if (ring_row_capacity > 0)
        {
            while (phys_pos >= ring_row_capacity)
            {
                phys_pos -= ring_row_capacity;
            }
        }
        return phys_pos;
    }

    /**
     * @brief Issue a coalesced Ampere `cp.async` transfer of one full KV head row into warp-private SMEM.
     */
    template <NativeKVType KV_TYPE, int HEAD_DIM>
    __device__ __forceinline__ void cpAsyncKVDecodeRow(
        NativeKVElement<KV_TYPE> *__restrict__ dst_row,
        const NativeKVElement<KV_TYPE> *__restrict__ src_row,
        int lane_id)
    {
        constexpr int DIMS_PER_LANE = HEAD_DIM / WARP_SIZE;
        constexpr int BYTES_PER_LANE = DIMS_PER_LANE * static_cast<int>(sizeof(NativeKVElement<KV_TYPE>));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if constexpr (BYTES_PER_LANE == 32)
        {
            const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(dst_row + lane_id * 8));
            const uint32_t s1 = static_cast<uint32_t>(__cvta_generic_to_shared(dst_row + lane_id * 8 + 4));
            const void *g0 = src_row + lane_id * 8;
            const void *g1 = src_row + lane_id * 8 + 4;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s0), "l"(g0) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s1), "l"(g1) : "memory");
        }
        else if constexpr (BYTES_PER_LANE == 16)
        {
            const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(dst_row + lane_id * DIMS_PER_LANE));
            const void *g0 = src_row + lane_id * DIMS_PER_LANE;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s0), "l"(g0) : "memory");
        }
        else if constexpr (BYTES_PER_LANE == 8)
        {
            const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(dst_row + lane_id * DIMS_PER_LANE));
            const void *g0 = src_row + lane_id * DIMS_PER_LANE;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(s0), "l"(g0) : "memory");
        }
        else
        {
            const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(dst_row + lane_id * DIMS_PER_LANE));
            const void *g0 = src_row + lane_id * DIMS_PER_LANE;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s0), "l"(g0) : "memory");
        }
#else
#pragma unroll
        for (int j = 0; j < DIMS_PER_LANE; ++j)
        {
            dst_row[lane_id * DIMS_PER_LANE + j] = src_row[lane_id * DIMS_PER_LANE + j];
        }
#endif
    }

    /** @brief Read lane-owned contiguous V elements from warp-private SMEM in one vector load. */
    template <NativeKVType KV_TYPE, int HEAD_DIM>
    __device__ __forceinline__ void loadSharedVDecodeRow(
        const NativeKVElement<KV_TYPE> *__restrict__ v_row,
        int lane_id,
        float (&v_reg)[HEAD_DIM / WARP_SIZE])
    {
        if constexpr (KV_TYPE == NativeKVType::FP32)
        {
            if constexpr (HEAD_DIM == 256)
            {
                const float4 *p = reinterpret_cast<const float4 *>(v_row) + lane_id * 2;
                const float4 a = p[0];
                const float4 b = p[1];
                v_reg[0] = a.x; v_reg[1] = a.y; v_reg[2] = a.z; v_reg[3] = a.w;
                v_reg[4] = b.x; v_reg[5] = b.y; v_reg[6] = b.z; v_reg[7] = b.w;
            }
            else if constexpr (HEAD_DIM == 128)
            {
                const float4 a = reinterpret_cast<const float4 *>(v_row)[lane_id];
                v_reg[0] = a.x; v_reg[1] = a.y; v_reg[2] = a.z; v_reg[3] = a.w;
            }
            else
            {
                const float2 a = reinterpret_cast<const float2 *>(v_row)[lane_id];
                v_reg[0] = a.x; v_reg[1] = a.y;
            }
        }
        else
        {
            if constexpr (HEAD_DIM == 256)
            {
                const uint4 raw = reinterpret_cast<const uint4 *>(v_row)[lane_id];
                const float2 f0 = unpackNativeKV16Pair<KV_TYPE>(raw.x);
                const float2 f1 = unpackNativeKV16Pair<KV_TYPE>(raw.y);
                const float2 f2 = unpackNativeKV16Pair<KV_TYPE>(raw.z);
                const float2 f3 = unpackNativeKV16Pair<KV_TYPE>(raw.w);
                v_reg[0] = f0.x; v_reg[1] = f0.y; v_reg[2] = f1.x; v_reg[3] = f1.y;
                v_reg[4] = f2.x; v_reg[5] = f2.y; v_reg[6] = f3.x; v_reg[7] = f3.y;
            }
            else if constexpr (HEAD_DIM == 128)
            {
                const uint2 raw = reinterpret_cast<const uint2 *>(v_row)[lane_id];
                const float2 f0 = unpackNativeKV16Pair<KV_TYPE>(raw.x);
                const float2 f1 = unpackNativeKV16Pair<KV_TYPE>(raw.y);
                v_reg[0] = f0.x; v_reg[1] = f0.y; v_reg[2] = f1.x; v_reg[3] = f1.y;
            }
            else
            {
                const uint32_t raw = reinterpret_cast<const uint32_t *>(v_row)[lane_id];
                const float2 f0 = unpackNativeKV16Pair<KV_TYPE>(raw);
                v_reg[0] = f0.x; v_reg[1] = f0.y;
            }
        }
    }

    /**
     * @brief GQA-grouped, `LDS.128`-Q `cp.async.cg`-pipelined native-KV flash-decode phase.
     */
    template <NativeKVType KV_TYPE, int HEAD_DIM, int GQA_SUB>
    __global__ __launch_bounds__(
        256,
        (HEAD_DIM * GQA_SUB > 1024)
            ? 1
            : ((HEAD_DIM * GQA_SUB >= 512 || GQA_SUB >= 4)
                   ? 2
                   : ((HEAD_DIM * GQA_SUB >= 256 || GQA_SUB >= 3) ? 3 : 4)))
    void flash_decoding_nativekv_gqa_kernel(
        const float *__restrict__ Q,
        const NativeKVElement<KV_TYPE> *__restrict__ K_cache,
        const NativeKVElement<KV_TYPE> *__restrict__ V_cache,
        float *__restrict__ O_partial,
        float *__restrict__ m_partial,
        float *__restrict__ l_partial,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        int query_rows_per_request,
        int head_start,
        int gqa_n_rep,
        int row_mode)
    {
        static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256);
        static_assert(GQA_SUB >= 1 && GQA_SUB <= 12);

        constexpr int DIMS_PER_LANE = HEAD_DIM / WARP_SIZE;
        constexpr int STAGES = (KV_TYPE == NativeKVType::FP32 && HEAD_DIM == 256)
                                   ? 2
                                   : ((HEAD_DIM == 256 && GQA_SUB >= 8) ? 3 : 4);
        constexpr int CHUNK = (GQA_SUB % 4 == 0)
                                  ? 4
                                  : ((GQA_SUB % 3 == 0) ? 3 : ((GQA_SUB % 2 == 0) ? 2 : 1));
        constexpr int NUM_CHUNKS = GQA_SUB / CHUNK;
        constexpr int KV_SMEM_STRIDE = HEAD_DIM + HEAD_DIM / WARP_SIZE;
        constexpr int EPILOGUE_BATCH =
            (GQA_SUB % 4 == 0 && (HEAD_DIM < 256 || GQA_SUB >= 4))
                ? 4
                : ((GQA_SUB % 3 == 0) ? 3 : ((GQA_SUB % 2 == 0) ? 2 : 1));
        constexpr int EPILOGUE_PASSES = GQA_SUB / EPILOGUE_BATCH;
        // Keep (m_local, l_local) in registers on all shapes with callee-saved headroom across
        // -rdc=true SHFL; on the 3 tightest shapes (HD256 G12, HD128 G8, HD64 G12 — all GQA_SUB % 4 == 0),
        // use 16-byte-aligned float4 LDS.128/STS.128 block_m/block_l (4x fewer SMEM ops, 0B spills).
        constexpr bool kRegML =
            !((HEAD_DIM == 256 && GQA_SUB == 12) ||
              (HEAD_DIM == 128 && GQA_SUB == 8) ||
              (HEAD_DIM == 64 && GQA_SUB == 12));
        constexpr int kRowModeOrdinary = 0;
        constexpr int kRowModeSharedKVVerifier = 1;
        constexpr int kRowModeIndependentRequest = 2;

        const bool row_local_params = (row_mode != kRowModeOrdinary);
        const bool shared_kv = (row_mode == kRowModeSharedKVVerifier);
        const int sub_idx = blockIdx.x;
        // For SharedKVVerifier, grid.y carries rows and grid.z carries splits so all
        // verifier rows for the same split execute concurrently and share KV in L2.
        const int split_idx = shared_kv ? blockIdx.z : blockIdx.y;
        const int batch_idx = shared_kv ? blockIdx.y : blockIdx.z;

        int kv_stride = kv_len;
        int kv_len_runtime = kv_len;
        int ring_row_origin = 0;
        int ring_row_capacity = 0;
        if (device_params)
        {
            const int param_row = row_local_params ? batch_idx : 0;
            kv_len_runtime = device_params[param_row].kv_len;
            kv_stride = device_params[param_row].kv_stride;
            ring_row_origin = device_params[param_row].ring_row_origin;
            ring_row_capacity = device_params[param_row].ring_row_capacity;
        }

        const int row_num_splits =
            activeDecodeSplits(kv_len_runtime, num_splits, 16);
        if (split_idx >= row_num_splits)
        {
            return;
        }

        const int head_base = sub_idx * GQA_SUB;
        const int effective_gqa = (gqa_n_rep > 0)
                                      ? gqa_n_rep
                                      : ((n_heads == n_kv_heads) ? 1 : (n_heads / n_kv_heads));
        const int kv_head_idx = (gqa_n_rep > 0)
                                    ? (head_start + head_base) / effective_gqa
                                    : head_base / effective_gqa;

        const int split_size =
            (kv_len_runtime + row_num_splits - 1) / row_num_splits;
        const int kv_start = split_idx * split_size;
        const int kv_end = min(kv_start + split_size, kv_len_runtime);

        const int tid = threadIdx.x;
        const int warp_id = tid / WARP_SIZE;
        const int lane_id = tid % WARP_SIZE;

        using QVecT = std::conditional_t<HEAD_DIM == 64, float2, float4>;
        constexpr int Q_VECS_PER_HEAD = (HEAD_DIM == 256) ? 2 : 1;

        union SharedStorage
        {
            struct
            {
                alignas(16) NativeKVElement<KV_TYPE> k[STAGES][8][HEAD_DIM];
                alignas(16) NativeKVElement<KV_TYPE> v[STAGES][8][HEAD_DIM];
                // Bank-conflict-free per-lane vector Q: lane_id reads float4/float2 in 1 LDS.128/LDS.64!
                alignas(16) QVecT q_vec[GQA_SUB][Q_VECS_PER_HEAD][WARP_SIZE];
            } loop;
            float block_O[EPILOGUE_BATCH][8 * KV_SMEM_STRIDE];
        };
        __shared__ SharedStorage smem;
        // [warp][g] layout makes every CHUNK=4 group 16-byte aligned for float4 LDS.128/STS.128.
        __shared__ alignas(16) float block_m[8][GQA_SUB];
        __shared__ alignas(16) float block_l[8][GQA_SUB];
        __shared__ float warp_scales[GQA_SUB][8];

        // Cooperatively pack Q_group once per CTA into conflict-free q_vec[g][v][lane].
        const float *Q_group = Q + (batch_idx * n_heads + head_base) * HEAD_DIM;
        constexpr int TOTAL_Q_VECS = GQA_SUB * Q_VECS_PER_HEAD * WARP_SIZE;
        for (int idx = tid; idx < TOTAL_Q_VECS; idx += 256)
        {
            const int lane = idx & 31;
            const int gv = idx >> 5;
            const int g = gv / Q_VECS_PER_HEAD;
            const int v = gv % Q_VECS_PER_HEAD;
            const float *qh = Q_group + g * HEAD_DIM;
            if constexpr (HEAD_DIM == 256)
            {
                const int base = v * 128 + lane;
                smem.loop.q_vec[g][v][lane] = make_float4(
                    qh[base], qh[base + 32], qh[base + 64], qh[base + 96]);
            }
            else if constexpr (HEAD_DIM == 128)
            {
                smem.loop.q_vec[g][0][lane] = make_float4(
                    qh[lane], qh[lane + 32], qh[lane + 64], qh[lane + 96]);
            }
            else
            {
                smem.loop.q_vec[g][0][lane] = make_float2(qh[lane], qh[lane + 32]);
            }
        }
        if constexpr (!kRegML)
        {
            if (lane_id == 0)
            {
#pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    block_m[warp_id][g] = -FLT_MAX;
                    block_l[warp_id][g] = 0.0f;
                }
            }
        }
        __syncthreads();

        float O_lane[GQA_SUB][DIMS_PER_LANE];
        float m_local[kRegML ? GQA_SUB : 1];
        float l_local[kRegML ? GQA_SUB : 1];
#pragma unroll
        for (int g = 0; g < GQA_SUB; ++g)
        {
            if constexpr (kRegML)
            {
                m_local[g] = -FLT_MAX;
                l_local[g] = 0.0f;
            }
#pragma unroll
            for (int o = 0; o < DIMS_PER_LANE; ++o)
            {
                O_lane[g][o] = 0.0f;
            }
        }

        int request_idx = batch_idx;
        if (row_mode == kRowModeIndependentRequest)
        {
            request_idx = batch_idx / max(1, query_rows_per_request);
        }
        const size_t kv_batch_offset =
            shared_kv
                ? 0
                : static_cast<size_t>(request_idx) *
                      static_cast<size_t>(kv_stride) *
                      static_cast<size_t>(n_kv_heads) *
                      static_cast<size_t>(HEAD_DIM);
        const size_t kv_head_offset =
            kv_batch_offset + static_cast<size_t>(kv_head_idx) * HEAD_DIM;
        const uint32_t kv_row_stride =
            static_cast<uint32_t>(n_kv_heads) * static_cast<uint32_t>(HEAD_DIM);

        // Prime STAGES asynchronous (K, V) transfers into warp-private SMEM ring buffer.
        int pref_phys = (kv_start + warp_id < kv_end)
                            ? kvDecodeInitialPhysPos(kv_start + warp_id, ring_row_origin, ring_row_capacity)
                            : 0;
#pragma unroll
        for (int s = 0; s < STAGES; ++s)
        {
            const int init_pos = kv_start + warp_id + s * 8;
            if (init_pos < kv_end)
            {
                const size_t off = kv_head_offset + static_cast<size_t>(pref_phys) * kv_row_stride;
                cpAsyncKVDecodeRow<KV_TYPE, HEAD_DIM>(smem.loop.k[s][warp_id], K_cache + off, lane_id);
                cpAsyncKVDecodeRow<KV_TYPE, HEAD_DIM>(smem.loop.v[s][warp_id], V_cache + off, lane_id);
                if (init_pos + 8 < kv_end)
                {
                    pref_phys = kvDecodeAdvancePhysPos(pref_phys, 8, ring_row_capacity);
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" ::);
#endif
        }

        int stage = 0;
        for (int kv_pos = kv_start + warp_id; kv_pos < kv_end; kv_pos += 8)
        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1) : "memory");
#endif
            // 1-cycle hardware warp barrier ensuring cross-lane visibility of k[stage].
            asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");

            // On 60/63 shapes (kThreePhaseSplit == true), run Q·K -> SHFL -> single V load
            // so V is read and unpacked exactly once per token with zero k_reg/v_reg live across SHFL.
            // On HD256 GQA_SUB=12 (3/63), run 3x4 chunked Q·K -> SHFL -> V with LDS.128 Q and
            // float4 block_m/l (47 SMEM ops/iter vs 155 scalar) to guarantee 0B spills under -rdc=true.
            constexpr bool kThreePhaseSplit = !(HEAD_DIM == 256 && GQA_SUB == 12);
            const NativeKVElement<KV_TYPE> *k_row = smem.loop.k[stage][warp_id];
            float k_reg[DIMS_PER_LANE];
#pragma unroll
            for (int o = 0; o < DIMS_PER_LANE; ++o)
            {
                k_reg[o] = nativeKVLoad(k_row[lane_id + o * WARP_SIZE]);
            }

            if constexpr (kThreePhaseSplit)
            {
                float dot[GQA_SUB];
                if constexpr (HEAD_DIM == 256)
                {
                    gqaStaticFor<GQA_SUB>([&]<int G>() {
                        const float4 q0 = smem.loop.q_vec[G][0][lane_id];
                        const float4 q1 = smem.loop.q_vec[G][1][lane_id];
                        float acc = fmaf(q0.x, k_reg[0], 0.0f);
                        acc = fmaf(q0.y, k_reg[1], acc);
                        acc = fmaf(q0.z, k_reg[2], acc);
                        acc = fmaf(q0.w, k_reg[3], acc);
                        acc = fmaf(q1.x, k_reg[4], acc);
                        acc = fmaf(q1.y, k_reg[5], acc);
                        acc = fmaf(q1.z, k_reg[6], acc);
                        acc = fmaf(q1.w, k_reg[7], acc);
                        dot[G] = acc;
                    });
                }
                else if constexpr (HEAD_DIM == 128)
                {
                    gqaStaticFor<GQA_SUB>([&]<int G>() {
                        const float4 q0 = smem.loop.q_vec[G][0][lane_id];
                        float acc = fmaf(q0.x, k_reg[0], 0.0f);
                        acc = fmaf(q0.y, k_reg[1], acc);
                        acc = fmaf(q0.z, k_reg[2], acc);
                        acc = fmaf(q0.w, k_reg[3], acc);
                        dot[G] = acc;
                    });
                }
                else
                {
                    gqaStaticFor<GQA_SUB>([&]<int G>() {
                        const float2 q0 = smem.loop.q_vec[G][0][lane_id];
                        float acc = fmaf(q0.x, k_reg[0], 0.0f);
                        acc = fmaf(q0.y, k_reg[1], acc);
                        dot[G] = acc;
                    });
                }

                gqaStaticFor<NUM_CHUNKS>([&]<int C_IDX>() {
                    constexpr int G0 = C_IDX * CHUNK;
                    gqaStaticFor<5>([&]<int STEP>() {
                        constexpr int kMask = 16 >> STEP;
                        gqaStaticFor<CHUNK>([&]<int C>() {
                            dot[G0 + C] += __shfl_xor_sync(0xffffffff, dot[G0 + C], kMask);
                        });
                    });
                });

                int v_stage = stage;
                asm volatile("" : "+r"(v_stage) : "f"(dot[GQA_SUB - 1]));
                float v_reg[DIMS_PER_LANE];
                loadSharedVDecodeRow<KV_TYPE, HEAD_DIM>(smem.loop.v[v_stage][warp_id], lane_id, v_reg);

                gqaStaticFor<NUM_CHUNKS>([&]<int C_IDX>() {
                    constexpr int G0 = C_IDX * CHUNK;
                    float scale_old[CHUNK];
                    float p_val[CHUNK];
                    if constexpr (kRegML)
                    {
                        gqaStaticFor<CHUNK>([&]<int C>() {
                            const float score = dot[G0 + C] * softmax_scale;
                            const float m_old = m_local[G0 + C];
                            const float m_new = fmaxf(m_old, score);
                            const float s_old = __expf(m_old - m_new);
                            const float pv = __expf(score - m_new);
                            scale_old[C] = s_old;
                            p_val[C] = pv;
                            l_local[G0 + C] = l_local[G0 + C] * s_old + pv;
                            m_local[G0 + C] = m_new;
                        });
                    }
                    else
                    {
                        static_assert(CHUNK == 4);
                        const float4 m_old4 = *reinterpret_cast<const float4 *>(&block_m[warp_id][G0]);
                        const float m_olds[4] = {m_old4.x, m_old4.y, m_old4.z, m_old4.w};
                        float m_news[4];
                        gqaStaticFor<4>([&]<int C>() {
                            const float score = dot[G0 + C] * softmax_scale;
                            const float m_new = fmaxf(m_olds[C], score);
                            scale_old[C] = __expf(m_olds[C] - m_new);
                            p_val[C] = __expf(score - m_new);
                            m_news[C] = m_new;
                        });
                        if (lane_id == 0)
                        {
                            const float4 l_old4 = *reinterpret_cast<const float4 *>(&block_l[warp_id][G0]);
                            const float4 l_new4 = make_float4(
                                l_old4.x * scale_old[0] + p_val[0],
                                l_old4.y * scale_old[1] + p_val[1],
                                l_old4.z * scale_old[2] + p_val[2],
                                l_old4.w * scale_old[3] + p_val[3]);
                            *reinterpret_cast<float4 *>(&block_l[warp_id][G0]) = l_new4;
                            *reinterpret_cast<float4 *>(&block_m[warp_id][G0]) = make_float4(
                                m_news[0], m_news[1], m_news[2], m_news[3]);
                        }
                    }
                    gqaStaticFor<CHUNK>([&]<int C>() {
                        const float s = scale_old[C];
                        const float p = p_val[C];
                        gqaStaticFor<DIMS_PER_LANE>([&]<int J>() {
                            O_lane[G0 + C][J] = fmaf(s, O_lane[G0 + C][J], p * v_reg[J]);
                        });
                    });
                });
            }
            else
            {
                static_assert(HEAD_DIM == 256 && GQA_SUB == 12 && CHUNK == 4 && !kRegML);
                gqaStaticFor<NUM_CHUNKS>([&]<int C_IDX>() {
                    constexpr int G0 = C_IDX * 4;
                    float dot[4];
                    gqaStaticFor<4>([&]<int C>() {
                        const float4 q0 = smem.loop.q_vec[G0 + C][0][lane_id];
                        const float4 q1 = smem.loop.q_vec[G0 + C][1][lane_id];
                        float acc = fmaf(q0.x, k_reg[0], 0.0f);
                        acc = fmaf(q0.y, k_reg[1], acc);
                        acc = fmaf(q0.z, k_reg[2], acc);
                        acc = fmaf(q0.w, k_reg[3], acc);
                        acc = fmaf(q1.x, k_reg[4], acc);
                        acc = fmaf(q1.y, k_reg[5], acc);
                        acc = fmaf(q1.z, k_reg[6], acc);
                        acc = fmaf(q1.w, k_reg[7], acc);
                        dot[C] = acc;
                    });
                    gqaStaticFor<5>([&]<int STEP>() {
                        constexpr int kMask = 16 >> STEP;
                        gqaStaticFor<4>([&]<int C>() {
                            dot[C] += __shfl_xor_sync(0xffffffff, dot[C], kMask);
                        });
                    });
                    float scale_old[4];
                    float p_val[4];
                    const float4 m_old4 = *reinterpret_cast<const float4 *>(&block_m[warp_id][G0]);
                    const float m_olds[4] = {m_old4.x, m_old4.y, m_old4.z, m_old4.w};
                    float m_news[4];
                    gqaStaticFor<4>([&]<int C>() {
                        const float score = dot[C] * softmax_scale;
                        const float m_new = fmaxf(m_olds[C], score);
                        scale_old[C] = __expf(m_olds[C] - m_new);
                        p_val[C] = __expf(score - m_new);
                        m_news[C] = m_new;
                    });
                    if (lane_id == 0)
                    {
                        const float4 l_old4 = *reinterpret_cast<const float4 *>(&block_l[warp_id][G0]);
                        const float4 l_new4 = make_float4(
                            l_old4.x * scale_old[0] + p_val[0],
                            l_old4.y * scale_old[1] + p_val[1],
                            l_old4.z * scale_old[2] + p_val[2],
                            l_old4.w * scale_old[3] + p_val[3]);
                        *reinterpret_cast<float4 *>(&block_l[warp_id][G0]) = l_new4;
                        *reinterpret_cast<float4 *>(&block_m[warp_id][G0]) = make_float4(
                            m_news[0], m_news[1], m_news[2], m_news[3]);
                    }
                    float v_reg[DIMS_PER_LANE];
                    loadSharedVDecodeRow<KV_TYPE, HEAD_DIM>(smem.loop.v[stage][warp_id], lane_id, v_reg);
                    gqaStaticFor<4>([&]<int C>() {
                        const float s = scale_old[C];
                        const float p = p_val[C];
                        gqaStaticFor<DIMS_PER_LANE>([&]<int J>() {
                            O_lane[G0 + C][J] = fmaf(s, O_lane[G0 + C][J], p * v_reg[J]);
                        });
                    });
                });
            }

            // All 32 lanes synchronized via SHFL and v[stage] is lane-private;
            // immediately refill stage slot asynchronously.
            const int next_pref_pos = kv_pos + STAGES * 8;
            if (next_pref_pos < kv_end)
            {
                const size_t off = kv_head_offset + static_cast<size_t>(pref_phys) * kv_row_stride;
                cpAsyncKVDecodeRow<KV_TYPE, HEAD_DIM>(smem.loop.k[stage][warp_id], K_cache + off, lane_id);
                cpAsyncKVDecodeRow<KV_TYPE, HEAD_DIM>(smem.loop.v[stage][warp_id], V_cache + off, lane_id);
                if (next_pref_pos + 8 < kv_end)
                {
                    pref_phys = kvDecodeAdvancePhysPos(pref_phys, 8, ring_row_capacity);
                }
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" ::);
#endif
            if constexpr ((STAGES & (STAGES - 1)) == 0)
            {
                stage = (stage + 1) & (STAGES - 1);
            }
            else
            {
                stage = (stage + 1 == STAGES) ? 0 : (stage + 1);
            }
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        __syncthreads();

        // Publish register-held softmax metadata and first EPILOGUE_BATCH heads into reused block_O.
        if constexpr (kRegML)
        {
            if (lane_id == 0)
            {
#pragma unroll
                for (int g = 0; g < GQA_SUB; ++g)
                {
                    block_m[warp_id][g] = m_local[g];
                    block_l[warp_id][g] = l_local[g];
                }
            }
        }

        const int o_d_base = lane_id * DIMS_PER_LANE;
        const int o_smem_base = o_d_base + (o_d_base >> 5);
        gqaStaticFor<EPILOGUE_BATCH>([&]<int B>() {
            float *warp_O_smem = smem.block_O[B] + warp_id * KV_SMEM_STRIDE;
            gqaStaticFor<DIMS_PER_LANE>([&]<int J>() {
                warp_O_smem[o_smem_base + J] = O_lane[B][J];
            });
        });
        __syncthreads();

        // Re-derive epilogue CTA indices from hardware S2R registers so head_base/batch_idx/split_idx
        // do not occupy callee-saved registers across the main KV loop.
        const int epi_head_base = static_cast<int>(blockIdx.x) * GQA_SUB;
        const int epi_split_idx = (row_mode == kRowModeSharedKVVerifier)
                                      ? static_cast<int>(blockIdx.z)
                                      : static_cast<int>(blockIdx.y);
        const int epi_batch_idx = (row_mode == kRowModeSharedKVVerifier)
                                      ? static_cast<int>(blockIdx.y)
                                      : static_cast<int>(blockIdx.z);

        if (tid < GQA_SUB)
        {
            const int g = tid;
            float final_m = block_m[0][g];
            float final_l = block_l[0][g];
            warp_scales[g][0] = 1.0f;

            for (int w = 1; w < 8; ++w)
            {
                const float other_m = block_m[w][g];
                const float other_l = block_l[w][g];

                const float m_new = fmaxf(final_m, other_m);
                const float scale_self = __expf(final_m - m_new);
                const float scale_other = __expf(other_m - m_new);

                for (int prev = 0; prev < w; ++prev)
                {
                    warp_scales[g][prev] *= scale_self;
                }
                warp_scales[g][w] = scale_other;

                final_l = scale_self * final_l + scale_other * other_l;
                final_m = m_new;
            }

            const int partial_idx =
                (epi_batch_idx * n_heads + epi_head_base + g) * num_splits + epi_split_idx;
            m_partial[partial_idx] = final_m;
            l_partial[partial_idx] = final_l;
        }
        __syncthreads();

        // Batched epilogue: fold EPILOGUE_BATCH heads per barrier pair (4x fewer barriers at GQA_SUB=12!).
        const int tid_smem = tid + (tid >> 5);
        gqaStaticFor<EPILOGUE_PASSES>([&]<int PASS>() {
            constexpr int G0 = PASS * EPILOGUE_BATCH;
            if constexpr (PASS > 0)
            {
                __syncthreads();
                gqaStaticFor<EPILOGUE_BATCH>([&]<int B>() {
                    float *warp_O_smem = smem.block_O[B] + warp_id * KV_SMEM_STRIDE;
                    gqaStaticFor<DIMS_PER_LANE>([&]<int J>() {
                        warp_O_smem[o_smem_base + J] = O_lane[G0 + B][J];
                    });
                });
                __syncthreads();
            }

            if (tid < HEAD_DIM)
            {
                gqaStaticFor<EPILOGUE_BATCH>([&]<int B>() {
                    const int partial_idx =
                        (epi_batch_idx * n_heads + epi_head_base + G0 + B) * num_splits + epi_split_idx;
                    float sum = 0.0f;
                    for (int w = 0; w < 8; ++w)
                    {
                        sum += warp_scales[G0 + B][w] * smem.block_O[B][w * KV_SMEM_STRIDE + tid_smem];
                    }
                    O_partial[partial_idx * HEAD_DIM + tid] = sum;
                });
            }
        });
    }

    /** @brief Pack two FP32 values into one native 16-bit pair (FP16 or BF16) for SM80+ MMA. */
    template <NativeKVType KV_TYPE>
    __device__ __forceinline__ uint32_t gqaPack2fToKV16(float a, float b)
    {
        uint32_t u = 0u;
        if constexpr (KV_TYPE == NativeKVType::FP16)
        {
            const __half2 h2 = __floats2half2_rn(a, b);
            memcpy(&u, &h2, sizeof(u));
        }
        else
        {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
            memcpy(&u, &b2, sizeof(u));
        }
        return u;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    /** @brief SM80+ native FP16/BF16 `m16n8k16` tensor-core MMA with FP32 accumulation. */
    template <NativeKVType KV_TYPE>
    __device__ __forceinline__ void gqaMmaM16N8K16(
        float &d0, float &d1, float &d2, float &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1)
    {
        if constexpr (KV_TYPE == NativeKVType::FP16)
        {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        else
        {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
#endif

    /**
     * @brief SM80+ 4-warp split-D `m16n8k16` Tensor-Core GQA Flash-Decode kernel (`FP16`/`BF16` KV).
     *
     * Architecture (saturates `sm_86` DRAM roofline at 94%+ of pure `cp.async.cg` ceiling):
     * - 128 threads (4 warps) split `HEAD_DIM` evenly (`DIMS_PER_WARP = HEAD_DIM / 4`).
     * - Query vectors `Q[0..GQA_SUB-1]` live 100% in FP16/BF16 MMA `A`-fragment registers
     *   (zero `Q` shared-memory reads in the KV loop!).
     * - 2-stage `cp.async.cg` streams `16` KV keys per iteration into bank-conflict-free
     *   `K_STRIDE = HEAD_DIM + 8` shared memory (`<= 37.9 KB` static SMEM, zero opt-in).
     * - Each warp runs `K_STEPS` `m16n8k16` MMAs for `Q·K^T`, reduces across warps `0..3`
     *   in fixed ascending order, executes 1 online softmax per 16 keys (16x fewer `MUFU.EX2`
     *   and `O` rescales), packs `P` directly in registers (zero SMEM round-trip), and runs
     *   `N_TILES` `m16n8k16` MMAs via `ldmatrix.x2.trans` for `P·V`.
     * - Every query row `0..15` in `m16n8k16` is arithmetically independent (unused rows padded
     *   with `0`), preserving strict 0-ULP byte equivalence between `GQA_SUB=1` and `GQA_SUB=2..12`,
     *   between serial `M=1` and grouped `M=2..16`, and between linear and ring-wrapped KV caches.
     */
    template <NativeKVType KV_TYPE>
    __device__ __forceinline__ void gqaPack2fSplitKV16(float a, float b, uint32_t &hi, uint32_t &lo)
    {
        if constexpr (KV_TYPE == NativeKVType::FP16)
        {
            const __half ah = __float2half_rn(a);
            const __half bh = __float2half_rn(b);
            const __half al = __float2half_rn(a - __half2float(ah));
            const __half bl = __float2half_rn(b - __half2float(bh));
            const __half2 h2 = __halves2half2(ah, bh);
            const __half2 l2 = __halves2half2(al, bl);
            hi = *reinterpret_cast<const uint32_t *>(&h2);
            lo = *reinterpret_cast<const uint32_t *>(&l2);
        }
        else
        {
            const __nv_bfloat16 ah = __float2bfloat16_rn(a);
            const __nv_bfloat16 bh = __float2bfloat16_rn(b);
            const __nv_bfloat16 al = __float2bfloat16_rn(a - __bfloat162float(ah));
            const __nv_bfloat16 bl = __float2bfloat16_rn(b - __bfloat162float(bh));
            const __nv_bfloat162 h2 = __halves2bfloat162(ah, bh);
            const __nv_bfloat162 l2 = __halves2bfloat162(al, bl);
            hi = *reinterpret_cast<const uint32_t *>(&h2);
            lo = *reinterpret_cast<const uint32_t *>(&l2);
        }
    }

    template <NativeKVType KV_TYPE, int HEAD_DIM, int GQA_SUB>
    __global__ __launch_bounds__(
        128,
        (HEAD_DIM == 256) ? 1 : ((HEAD_DIM == 128) ? 2 : 4))
    void flash_decoding_nativekv_gqa_kernel_tc(
        const float *__restrict__ Q,
        const NativeKVElement<KV_TYPE> *__restrict__ K_cache,
        const NativeKVElement<KV_TYPE> *__restrict__ V_cache,
        float *__restrict__ O_partial,
        float *__restrict__ m_partial,
        float *__restrict__ l_partial,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        int query_rows_per_request,
        int head_start,
        int gqa_n_rep,
        int row_mode)
    {
        static_assert(KV_TYPE == NativeKVType::FP16 || KV_TYPE == NativeKVType::BF16);
        static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256);
        static_assert(GQA_SUB >= 1 && GQA_SUB <= 12);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        constexpr int DIMS_PER_WARP = HEAD_DIM / 4;
        constexpr int K_STEPS = DIMS_PER_WARP / 16;
        constexpr int N_TILES = DIMS_PER_WARP / 8;
        constexpr int STAGES = 2;
        constexpr int K_STRIDE = HEAD_DIM + 8; // 4-bank row stride -> zero ldmatrix bank conflicts!
        constexpr int VECS_PER_ROW = HEAD_DIM / 8;
        constexpr int ROWS_PER_ITER = 128 / VECS_PER_ROW;
        constexpr int ROW_ITERS = 16 / ROWS_PER_ITER;
        constexpr bool kHasHiRows = (GQA_SUB > 8);
        constexpr int S_ROWS = kHasHiRows ? 16 : 8;
        constexpr int kRowModeOrdinary = 0;
        constexpr int kRowModeSharedKVVerifier = 1;
        constexpr int kRowModeIndependentRequest = 2;

        const bool row_local_params = (row_mode != kRowModeOrdinary);
        const bool shared_kv = (row_mode == kRowModeSharedKVVerifier);
        const int sub_idx = static_cast<int>(blockIdx.x);
        const int split_idx = shared_kv ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);
        const int batch_idx = shared_kv ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.z);

        int kv_stride = kv_len;
        int kv_len_runtime = kv_len;
        int ring_row_origin = 0;
        int ring_row_capacity = 0;
        if (device_params)
        {
            const int param_row = row_local_params ? batch_idx : 0;
            kv_len_runtime = device_params[param_row].kv_len;
            kv_stride = device_params[param_row].kv_stride;
            ring_row_origin = device_params[param_row].ring_row_origin;
            ring_row_capacity = device_params[param_row].ring_row_capacity;
        }

        const int row_num_splits = activeDecodeSplits(kv_len_runtime, num_splits, 16);
        if (split_idx >= row_num_splits)
        {
            return;
        }

        const int head_base = sub_idx * GQA_SUB;
        const int effective_gqa = (gqa_n_rep > 0)
                                      ? gqa_n_rep
                                      : ((n_heads == n_kv_heads) ? 1 : (n_heads / n_kv_heads));
        const int kv_head_idx = (gqa_n_rep > 0)
                                    ? (head_start + head_base) / effective_gqa
                                    : head_base / effective_gqa;

        const int split_size = (kv_len_runtime + row_num_splits - 1) / row_num_splits;
        const int kv_start = split_idx * split_size;
        const int kv_end = min(kv_start + split_size, kv_len_runtime);

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int gid = lane >> 2;
        const int t4 = lane & 3;

        const float *Q_group = Q + (static_cast<size_t>(batch_idx) * n_heads + head_base) * HEAD_DIM;
        uint32_t q_a[K_STEPS][4];
        uint32_t q_alo[K_STEPS][4];
        gqaStaticFor<K_STEPS>([&]<int KS>() {
            const int k0 = warp * DIMS_PER_WARP + KS * 16 + t4 * 2;
            const int r0 = gid;
            if (r0 < GQA_SUB)
            {
                const float *qr0 = Q_group + r0 * HEAD_DIM + k0;
                gqaPack2fSplitKV16<KV_TYPE>(qr0[0], qr0[1], q_a[KS][0], q_alo[KS][0]);
                gqaPack2fSplitKV16<KV_TYPE>(qr0[8], qr0[9], q_a[KS][2], q_alo[KS][2]);
            }
            else
            {
                q_a[KS][0] = 0u; q_alo[KS][0] = 0u;
                q_a[KS][2] = 0u; q_alo[KS][2] = 0u;
            }
            if constexpr (kHasHiRows)
            {
                const int r1 = gid + 8;
                if (r1 < GQA_SUB)
                {
                    const float *qr1 = Q_group + r1 * HEAD_DIM + k0;
                    gqaPack2fSplitKV16<KV_TYPE>(qr1[0], qr1[1], q_a[KS][1], q_alo[KS][1]);
                    gqaPack2fSplitKV16<KV_TYPE>(qr1[8], qr1[9], q_a[KS][3], q_alo[KS][3]);
                }
                else
                {
                    q_a[KS][1] = 0u; q_alo[KS][1] = 0u;
                    q_a[KS][3] = 0u; q_alo[KS][3] = 0u;
                }
            }
            else
            {
                q_a[KS][1] = 0u; q_alo[KS][1] = 0u;
                q_a[KS][3] = 0u; q_alo[KS][3] = 0u;
            }
        });

        __shared__ alignas(16) uint16_t sm_k[STAGES][16][K_STRIDE];
        __shared__ alignas(16) uint16_t sm_v[STAGES][16][K_STRIDE];
        __shared__ float sm_s[4][S_ROWS][16];

        float O_acc[N_TILES][4];
        gqaStaticFor<N_TILES>([&]<int NT>() {
            O_acc[NT][0] = 0.0f;
            O_acc[NT][1] = 0.0f;
            O_acc[NT][2] = 0.0f;
            O_acc[NT][3] = 0.0f;
        });
        float m0 = -FLT_MAX, l0 = 0.0f;
        float m1 = -FLT_MAX, l1 = 0.0f;

        if (kv_start < kv_end)
        {
            int request_idx = batch_idx;
            if (row_mode == kRowModeIndependentRequest)
            {
                request_idx = batch_idx / max(1, query_rows_per_request);
            }
            const size_t kv_batch_offset =
                shared_kv
                    ? 0
                    : static_cast<size_t>(request_idx) *
                          static_cast<size_t>(kv_stride) *
                          static_cast<size_t>(n_kv_heads) *
                          static_cast<size_t>(HEAD_DIM);
            const size_t kv_head_offset =
                kv_batch_offset + static_cast<size_t>(kv_head_idx) * HEAD_DIM;
            const uint32_t kv_row_stride =
                static_cast<uint32_t>(n_kv_heads) * static_cast<uint32_t>(HEAD_DIM);
            const auto *k_u16 = reinterpret_cast<const uint16_t *>(K_cache);
            const auto *v_u16 = reinterpret_cast<const uint16_t *>(V_cache);

            const int col8 = (tid & (VECS_PER_ROW - 1)) * 8;
            const int r_base = tid / VECS_PER_ROW;
            int phys_r[ROW_ITERS];
            gqaStaticFor<ROW_ITERS>([&]<int RR>() {
                const int r = r_base + RR * ROWS_PER_ITER;
                phys_r[RR] = (kv_start + r < kv_end)
                                 ? kvDecodeInitialPhysPos(kv_start + r, ring_row_origin, ring_row_capacity)
                                 : 0;
            });

            auto issue_tile = [&](int st, int base_pos) __attribute__((always_inline)) {
                gqaStaticFor<ROW_ITERS>([&]<int RR>() {
                    const int r = r_base + RR * ROWS_PER_ITER;
                    const int pos = base_pos + r;
                    const uint32_t dk = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[st][r][col8]));
                    const uint32_t dv = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[st][r][col8]));
                    if (pos < kv_end)
                    {
                        const size_t off = kv_head_offset + static_cast<size_t>(phys_r[RR]) * kv_row_stride + col8;
                        const void *gk = k_u16 + off;
                        const void *gv = v_u16 + off;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk), "l"(gk) : "memory");
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dv), "l"(gv) : "memory");
                        if (pos + 16 < kv_end)
                        {
                            phys_r[RR] = kvDecodeAdvancePhysPos(phys_r[RR], 16, ring_row_capacity);
                        }
                    }
                    else
                    {
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dk), "l"(k_u16 + kv_head_offset) : "memory");
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dv), "l"(v_u16 + kv_head_offset) : "memory");
                    }
                });
                asm volatile("cp.async.commit_group;\n" ::);
            };

            issue_tile(0, kv_start);
            if (kv_start + 16 < kv_end)
            {
                issue_tile(1, kv_start + 16);
            }
            else
            {
                asm volatile("cp.async.commit_group;\n" ::);
            }

            int st = 0;
            for (int base_pos = kv_start; base_pos < kv_end; base_pos += 16)
            {
                asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1) : "memory");
                __syncthreads();

                float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
                float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
                const int r_ld = lane & 7;
                const int c_ld = ((lane >> 3) & 1) * 8;
                gqaStaticFor<K_STEPS>([&]<int KS>() {
                    const int k_off = warp * DIMS_PER_WARP + KS * 16;
                    uint32_t b0, b1, b2, b3;
                    const uint32_t addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[st][r_ld][k_off + c_ld]));
                    const uint32_t addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[st][8 + r_ld][k_off + c_ld]));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr0));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(addr1));
                    gqaMmaM16N8K16<KV_TYPE>(s00, s01, s02, s03, q_a[KS][0], q_a[KS][1], q_a[KS][2], q_a[KS][3], b0, b1);
                    gqaMmaM16N8K16<KV_TYPE>(s00, s01, s02, s03, q_alo[KS][0], q_alo[KS][1], q_alo[KS][2], q_alo[KS][3], b0, b1);
                    gqaMmaM16N8K16<KV_TYPE>(s10, s11, s12, s13, q_a[KS][0], q_a[KS][1], q_a[KS][2], q_a[KS][3], b2, b3);
                    gqaMmaM16N8K16<KV_TYPE>(s10, s11, s12, s13, q_alo[KS][0], q_alo[KS][1], q_alo[KS][2], q_alo[KS][3], b2, b3);
                });

                sm_s[warp][gid][t4 * 2 + 0] = s00;
                sm_s[warp][gid][t4 * 2 + 1] = s01;
                sm_s[warp][gid][8 + t4 * 2 + 0] = s10;
                sm_s[warp][gid][8 + t4 * 2 + 1] = s11;
                if constexpr (kHasHiRows)
                {
                    sm_s[warp][gid + 8][t4 * 2 + 0] = s02;
                    sm_s[warp][gid + 8][t4 * 2 + 1] = s03;
                    sm_s[warp][gid + 8][8 + t4 * 2 + 0] = s12;
                    sm_s[warp][gid + 8][8 + t4 * 2 + 1] = s13;
                }
                __syncthreads();

                const int valid_k = min(16, kv_end - base_pos);
                auto sum_sc = [&](int r, int c) __attribute__((always_inline)) -> float {
                    if (c >= valid_k)
                        return -FLT_MAX;
                    const float v = ((sm_s[0][r][c] + sm_s[1][r][c]) + sm_s[2][r][c]) + sm_s[3][r][c];
                    return v * softmax_scale;
                };

                const float r0_0 = sum_sc(gid, t4 * 2);
                const float r0_1 = sum_sc(gid, t4 * 2 + 1);
                const float r0_2 = sum_sc(gid, 8 + t4 * 2);
                const float r0_3 = sum_sc(gid, 8 + t4 * 2 + 1);

                float mx0 = fmaxf(fmaxf(r0_0, r0_1), fmaxf(r0_2, r0_3));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                const float m0_new = fmaxf(m0, mx0);
                const float sc0 = __expf(m0 - m0_new);

                const float p0_0 = (t4 * 2 < valid_k) ? __expf(r0_0 - m0_new) : 0.0f;
                const float p0_1 = (t4 * 2 + 1 < valid_k) ? __expf(r0_1 - m0_new) : 0.0f;
                const float p0_2 = (8 + t4 * 2 < valid_k) ? __expf(r0_2 - m0_new) : 0.0f;
                const float p0_3 = (8 + t4 * 2 + 1 < valid_k) ? __expf(r0_3 - m0_new) : 0.0f;

                float s_l0 = (p0_0 + p0_1) + (p0_2 + p0_3);
                s_l0 += __shfl_xor_sync(0xffffffffu, s_l0, 1);
                s_l0 += __shfl_xor_sync(0xffffffffu, s_l0, 2);
                l0 = l0 * sc0 + s_l0;
                m0 = m0_new;

                uint32_t pa0 = 0u, pa2 = 0u, pa1 = 0u, pa3 = 0u;
                uint32_t palo0 = 0u, palo2 = 0u, palo1 = 0u, palo3 = 0u;
                gqaPack2fSplitKV16<KV_TYPE>(p0_0, p0_1, pa0, palo0);
                gqaPack2fSplitKV16<KV_TYPE>(p0_2, p0_3, pa2, palo2);
                float sc1 = 1.0f;

                if constexpr (kHasHiRows)
                {
                    const float r1_0 = sum_sc(gid + 8, t4 * 2);
                    const float r1_1 = sum_sc(gid + 8, t4 * 2 + 1);
                    const float r1_2 = sum_sc(gid + 8, 8 + t4 * 2);
                    const float r1_3 = sum_sc(gid + 8, 8 + t4 * 2 + 1);

                    float mx1 = fmaxf(fmaxf(r1_0, r1_1), fmaxf(r1_2, r1_3));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                    const float m1_new = fmaxf(m1, mx1);
                    sc1 = __expf(m1 - m1_new);

                    const float p1_0 = (t4 * 2 < valid_k) ? __expf(r1_0 - m1_new) : 0.0f;
                    const float p1_1 = (t4 * 2 + 1 < valid_k) ? __expf(r1_1 - m1_new) : 0.0f;
                    const float p1_2 = (8 + t4 * 2 < valid_k) ? __expf(r1_2 - m1_new) : 0.0f;
                    const float p1_3 = (8 + t4 * 2 + 1 < valid_k) ? __expf(r1_3 - m1_new) : 0.0f;

                    float s_l1 = (p1_0 + p1_1) + (p1_2 + p1_3);
                    s_l1 += __shfl_xor_sync(0xffffffffu, s_l1, 1);
                    s_l1 += __shfl_xor_sync(0xffffffffu, s_l1, 2);
                    l1 = l1 * sc1 + s_l1;
                    m1 = m1_new;

                    gqaPack2fSplitKV16<KV_TYPE>(p1_0, p1_1, pa1, palo1);
                    gqaPack2fSplitKV16<KV_TYPE>(p1_2, p1_3, pa3, palo3);
                }

                gqaStaticFor<N_TILES>([&]<int NT>() {
                    O_acc[NT][0] *= sc0;
                    O_acc[NT][1] *= sc0;
                    if constexpr (kHasHiRows)
                    {
                        O_acc[NT][2] *= sc1;
                        O_acc[NT][3] *= sc1;
                    }
                });

                const int vr = lane & 15;
                gqaStaticFor<N_TILES>([&]<int NT>() {
                    const int d_off = warp * DIMS_PER_WARP + NT * 8;
                    uint32_t vb0, vb1;
                    const uint32_t vaddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[st][vr][d_off]));
                    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(vaddr));
                    gqaMmaM16N8K16<KV_TYPE>(
                        O_acc[NT][0], O_acc[NT][1], O_acc[NT][2], O_acc[NT][3],
                        pa0, pa1, pa2, pa3, vb0, vb1);
                    gqaMmaM16N8K16<KV_TYPE>(
                        O_acc[NT][0], O_acc[NT][1], O_acc[NT][2], O_acc[NT][3],
                        palo0, palo1, palo2, palo3, vb0, vb1);
                });

                __syncthreads();
                const int next_base = base_pos + STAGES * 16;
                if (next_base < kv_end)
                {
                    issue_tile(st, next_base);
                }
                else
                {
                    asm volatile("cp.async.commit_group;\n" ::);
                }
                st ^= 1;
            }
            asm volatile("cp.async.wait_all;\n" ::: "memory");
        }

        const int partial_base = (batch_idx * n_heads + head_base) * num_splits + split_idx;
        if (warp == 0 && t4 == 0)
        {
            if (gid < GQA_SUB)
            {
                const int pidx = partial_base + gid * num_splits;
                m_partial[pidx] = m0;
                l_partial[pidx] = l0;
            }
            if constexpr (kHasHiRows)
            {
                if (gid + 8 < GQA_SUB)
                {
                    const int pidx = partial_base + (gid + 8) * num_splits;
                    m_partial[pidx] = m1;
                    l_partial[pidx] = l1;
                }
            }
        }
        gqaStaticFor<N_TILES>([&]<int NT>() {
            const int d0 = warp * DIMS_PER_WARP + NT * 8 + t4 * 2;
            if (gid < GQA_SUB)
            {
                const int pidx = partial_base + gid * num_splits;
                O_partial[static_cast<size_t>(pidx) * HEAD_DIM + d0] = O_acc[NT][0];
                O_partial[static_cast<size_t>(pidx) * HEAD_DIM + d0 + 1] = O_acc[NT][1];
            }
            if constexpr (kHasHiRows)
            {
                if (gid + 8 < GQA_SUB)
                {
                    const int pidx = partial_base + (gid + 8) * num_splits;
                    O_partial[static_cast<size_t>(pidx) * HEAD_DIM + d0] = O_acc[NT][2];
                    O_partial[static_cast<size_t>(pidx) * HEAD_DIM + d0 + 1] = O_acc[NT][3];
                }
            }
        });
#else
        (void)Q; (void)K_cache; (void)V_cache; (void)O_partial; (void)m_partial; (void)l_partial;
        (void)kv_len; (void)n_heads; (void)n_kv_heads; (void)num_splits; (void)softmax_scale;
        (void)device_params; (void)query_rows_per_request; (void)head_start; (void)gqa_n_rep; (void)row_mode;
        __trap();
#endif
    }

    template <NativeKVType KV_TYPE, int HEAD_DIM>
    static inline void launchGQADecodeBySubgroup(
        int gqa_sub,
        int row_mode,
        int n_heads,
        int n_kv_heads,
        int num_splits,
        int total_rows,
        int query_rows,
        int kv_len,
        float scale,
        const float *Q,
        const NativeKVElement<KV_TYPE> *K,
        const NativeKVElement<KV_TYPE> *V,
        float *O_partial,
        float *m_partial,
        float *l_partial,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        int head_start,
        int gqa_n_rep,
        bool use_tc_sm80,
        cudaStream_t cuda_stream)
    {
        const int n_subgroups = n_heads / gqa_sub;
        const dim3 phase_grid = (row_mode == 1)
                                    ? dim3(n_subgroups, total_rows, num_splits)
                                    : dim3(n_subgroups, num_splits, total_rows);
        auto launch = [&]<int SUB>() {
            if constexpr (KV_TYPE != NativeKVType::FP32)
            {
                if (use_tc_sm80)
                {
                    flash_decoding_nativekv_gqa_kernel_tc<KV_TYPE, HEAD_DIM, SUB>
                        <<<phase_grid, 128, 0, cuda_stream>>>(
                            Q, K, V, O_partial, m_partial, l_partial,
                            kv_len, n_heads, n_kv_heads, num_splits, scale,
                            device_params, query_rows, head_start, gqa_n_rep, row_mode);
                    return;
                }
            }
            (void)use_tc_sm80;
            flash_decoding_nativekv_gqa_kernel<KV_TYPE, HEAD_DIM, SUB>
                <<<phase_grid, 256, 0, cuda_stream>>>(
                    Q, K, V, O_partial, m_partial, l_partial,
                    kv_len, n_heads, n_kv_heads, num_splits, scale,
                    device_params, query_rows, head_start, gqa_n_rep, row_mode);
        };
        switch (gqa_sub)
        {
        case 12: launch.template operator()<12>(); break;
        case 8: launch.template operator()<8>(); break;
        case 6: launch.template operator()<6>(); break;
        case 4: launch.template operator()<4>(); break;
        case 3: launch.template operator()<3>(); break;
        case 2: launch.template operator()<2>(); break;
        default: launch.template operator()<1>(); break;
        }
    }

    // =========================================================================
    // Q8_1 KV Cache Ozaki Double-FP16 Tensor Core GQA Flash-Decode (SM80+)
    // =========================================================================

    /**
     * @brief Unpack two signed int8 Q8_1 elements (packed in low 16 bits) into packed FP16x2
     *        using the exact 2-instruction IEEE-754 FP16 magic-bias trick (0x6400 = 1024,
     *        +128 via XOR 0x8080, subtract 1152 = 0xe480e480 -> exact for all int8 in [-128, 127]).
     */
    __device__ __forceinline__ uint32_t q81DecodeI8x2ToH2(uint32_t u_lo16)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const uint32_t u_x80 = u_lo16 ^ 0x8080u;
        uint32_t h2_bias;
        asm volatile("prmt.b32 %0, %1, 0x64646464, 0x4140;" : "=r"(h2_bias) : "r"(u_x80));
        constexpr uint32_t kNeg1152 = 0xe480e480u;
        uint32_t res;
        asm volatile("add.f16x2 %0, %1, %2;" : "=r"(res) : "r"(h2_bias), "r"(kNeg1152));
        return res;
#else
        const int8_t b0 = static_cast<int8_t>(u_lo16 & 0xffu);
        const int8_t b1 = static_cast<int8_t>((u_lo16 >> 8) & 0xffu);
        const __half2 h = __halves2half2(__int2half_rn(static_cast<int>(b0)), __int2half_rn(static_cast<int>(b1)));
        uint32_t res;
        memcpy(&res, &h, sizeof(res));
        return res;
#endif
    }

    /**
     * @brief Split two FP32 values into exact Ozaki Double-FP16 (hi + residual lo) pairs.
     */
    __device__ __forceinline__ void q81DecodeSplitOzakiPair(
        float x0,
        float x1,
        uint32_t &hi_u,
        uint32_t &lo_u)
    {
        const __half2 h_hi = __floats2half2_rn(x0, x1);
        const float2 f_hi = __half22float2(h_hi);
        const __half2 h_lo = __floats2half2_rn(x0 - f_hi.x, x1 - f_hi.y);
        memcpy(&hi_u, &h_hi, sizeof(hi_u));
        memcpy(&lo_u, &h_lo, sizeof(lo_u));
    }

    /**
     * @brief SM80+ Ozaki Double-FP16 Tensor Core GQA Flash-Decode for Q8_1 KV cache.
     *
     * Architecture (2 CTAs/SM at HD=256/128, 4 CTAs/SM at HD=64, 0B spills):
     * - 128 threads (4 warps/CTA) stream raw 36-byte Q8_1 blocks directly from global
     *   DRAM into 2-stage double-buffered SMEM via zero-division precomputed `cp.async`
     *   (`23.4 KB` total static SMEM at HD=256 -> 2 CTAs/SM with zero opt-in!).
     * - Queries are pre-split once into Ozaki `(q_hi, q_lo)` register fragments (pre-scaled
     *   by `softmax_scale`), eliminating all Q loads and splits from the KV loop.
     * - Both `Q * K^T` and `P * V` use `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
     *   with per-32-element Q8_1 FP16 scales applied in FP32 and 2-insn `0x6400` FP16
     *   magic-bias int8 unpack, achieving `L2 ~ 1e-6` vs FP64 reference and exact `G1 == Gn`
     *   bitwise equivalence across all GQA subgroup sizes `1..12`.
     */
    template <int HEAD_DIM, int GQA_SUB>
    __global__ __launch_bounds__(128, (HEAD_DIM == 64 && GQA_SUB <= 8) ? 3 : 2)
    void flash_decoding_q81_gqa_kernel_tc(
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
        int head_start,
        int gqa_n_rep,
        llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
        int rotary_dim = 0)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        static_assert(HEAD_DIM == 256 || HEAD_DIM == 128 || HEAD_DIM == 64);
        static_assert(GQA_SUB >= 1 && GQA_SUB <= 12);

        constexpr int BPH = HEAD_DIM / 32;
        constexpr int ACTIVE_WARPS = (HEAD_DIM == 64) ? 2 : 4;
        constexpr int BLKS_PER_WARP = BPH / ACTIVE_WARPS;
        constexpr int DIMS_PER_WARP = BLKS_PER_WARP * 32;
        constexpr int K_STEPS = BLKS_PER_WARP * 2;
        constexpr int N_TILES = DIMS_PER_WARP / 8;
        constexpr int ROW_BYTES = BPH * 36;
        constexpr int ROW_STRIDE = (ROW_BYTES == 288) ? 304 : ((ROW_BYTES == 144) ? 160 : 80);
        constexpr int TILE_KV = 16;
        constexpr int STAGES = 2;
        constexpr bool kHasHi = (GQA_SUB > 8);
        constexpr int S_ROWS = kHasHi ? 16 : 8;

        int kv_len_runtime = kv_len;
        int kv_stride = kv_len;
        int ring_row_origin = 0;
        int ring_row_capacity = 0;
        if (device_params)
        {
            kv_len_runtime = device_params->kv_len;
            kv_stride = device_params->kv_stride;
            ring_row_origin = device_params->ring_row_origin;
            ring_row_capacity = device_params->ring_row_capacity;
        }

        const int sub_idx = static_cast<int>(blockIdx.x);
        const int split_idx = static_cast<int>(blockIdx.y);
        const int batch_idx = static_cast<int>(blockIdx.z);

        const int row_num_splits = activeDecodeSplits(kv_len_runtime, num_splits, 16);
        if (split_idx >= row_num_splits)
        {
            return;
        }

        const int head_base = sub_idx * GQA_SUB;
        const int effective_gqa = (gqa_n_rep > 0)
                                      ? gqa_n_rep
                                      : ((n_heads == n_kv_heads) ? 1 : (n_heads / n_kv_heads));
        const int kv_head_idx = (gqa_n_rep > 0)
                                    ? (head_start + head_base) / effective_gqa
                                    : head_base / effective_gqa;

        const int split_size = (kv_len_runtime + row_num_splits - 1) / row_num_splits;
        const int kv_start = split_idx * split_size;
        const int kv_end = min(kv_start + split_size, kv_len_runtime);

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int gid = lane >> 2;
        const int t4 = lane & 3;

        // NaN-safe empty-split exit BEFORE touching Q, K, or V buffers.
        if (kv_start >= kv_end)
        {
            if (tid < GQA_SUB)
            {
                const int pidx = (batch_idx * n_heads + head_base + tid) * num_splits + split_idx;
                m_partial[pidx] = -FLT_MAX;
                l_partial[pidx] = 0.0f;
            }
            for (int h = 0; h < GQA_SUB; ++h)
            {
                const int pidx = (batch_idx * n_heads + head_base + h) * num_splits + split_idx;
                for (int d = tid; d < HEAD_DIM; d += 128)
                {
                    O_partial[static_cast<size_t>(pidx) * HEAD_DIM + d] = 0.0f;
                }
            }
            return;
        }

        union Q81SharedKVOrQ
        {
            struct
            {
                alignas(16) uint8_t raw_k[STAGES][TILE_KV][ROW_STRIDE];
                alignas(16) uint8_t raw_v[STAGES][TILE_KV][ROW_STRIDE];
            } kv;
            alignas(16) float q_rot[GQA_SUB][HEAD_DIM];
        };
        __shared__ Q81SharedKVOrQ sm_buf;
        auto &sm_raw_k = sm_buf.kv.raw_k;
        auto &sm_raw_v = sm_buf.kv.raw_v;
        __shared__ alignas(16) float sm_s[ACTIVE_WARPS][S_ROWS][16];

        uint32_t q_hi[K_STEPS][4];
        uint32_t q_lo[K_STEPS][4];
        const float *Q_group = Q + (static_cast<size_t>(batch_idx) * n_heads + head_base) * HEAD_DIM;
        const bool rotate_q = (k_basis != llaminar2::kv_hadamard::KVHadamardBasis::None);
        if (rotate_q)
        {
            for (int g = warp; g < GQA_SUB; g += 4)
            {
                const float *qh = Q_group + g * HEAD_DIM;
                float q_reg[BPH];
                gqaStaticFor<BPH>([&]<int S>() { q_reg[S] = qh[S * 32 + lane]; });
                llaminar2::kv_hadamard::applyForwardHadamardWarpRegs<BPH>(q_reg, lane, k_basis, rotary_dim);
                gqaStaticFor<BPH>([&]<int S>() { sm_buf.q_rot[g][S * 32 + lane] = q_reg[S]; });
            }
            __syncthreads();
        }
        if (warp < ACTIVE_WARPS)
        {
            const float *qr0 = (gid < GQA_SUB)
                                   ? (rotate_q ? sm_buf.q_rot[gid] : (Q_group + gid * HEAD_DIM))
                                   : nullptr;
            const float *qr1 = (kHasHi && (gid + 8 < GQA_SUB))
                                   ? (rotate_q ? sm_buf.q_rot[gid + 8] : (Q_group + (gid + 8) * HEAD_DIM))
                                   : nullptr;
            gqaStaticFor<K_STEPS>([&]<int KS>() {
                const int k0 = warp * DIMS_PER_WARP + KS * 16 + t4 * 2;
                if (qr0)
                {
                    q81DecodeSplitOzakiPair(qr0[k0] * softmax_scale, qr0[k0 + 1] * softmax_scale, q_hi[KS][0], q_lo[KS][0]);
                    q81DecodeSplitOzakiPair(qr0[k0 + 8] * softmax_scale, qr0[k0 + 9] * softmax_scale, q_hi[KS][2], q_lo[KS][2]);
                }
                else
                {
                    q_hi[KS][0] = 0u; q_lo[KS][0] = 0u;
                    q_hi[KS][2] = 0u; q_lo[KS][2] = 0u;
                }
                if constexpr (kHasHi)
                {
                    if (qr1)
                    {
                        q81DecodeSplitOzakiPair(qr1[k0] * softmax_scale, qr1[k0 + 1] * softmax_scale, q_hi[KS][1], q_lo[KS][1]);
                        q81DecodeSplitOzakiPair(qr1[k0 + 8] * softmax_scale, qr1[k0 + 9] * softmax_scale, q_hi[KS][3], q_lo[KS][3]);
                    }
                    else
                    {
                        q_hi[KS][1] = 0u; q_lo[KS][1] = 0u;
                        q_hi[KS][3] = 0u; q_lo[KS][3] = 0u;
                    }
                }
                else
                {
                    q_hi[KS][1] = 0u; q_lo[KS][1] = 0u;
                    q_hi[KS][3] = 0u; q_lo[KS][3] = 0u;
                }
            });
        }
        if (rotate_q)
        {
            __syncthreads();
        }

        float O_acc[N_TILES][4];
        gqaStaticFor<N_TILES>([&]<int NT>() {
            O_acc[NT][0] = 0.0f;
            O_acc[NT][1] = 0.0f;
            O_acc[NT][2] = 0.0f;
            O_acc[NT][3] = 0.0f;
        });
        float m0 = -FLT_MAX, l0 = 0.0f;
        float m1 = -FLT_MAX, l1 = 0.0f;

        const size_t row_byte_stride = static_cast<size_t>(n_kv_heads) * ROW_BYTES;
        const size_t batch_head_byte_off =
            static_cast<size_t>(batch_idx) * static_cast<size_t>(kv_stride) * row_byte_stride +
            static_cast<size_t>(kv_head_idx) * ROW_BYTES;
        const uint8_t *K_base = static_cast<const uint8_t *>(K_cache) + batch_head_byte_off;
        const uint8_t *V_base = static_cast<const uint8_t *>(V_cache) + batch_head_byte_off;

        constexpr int CHUNK_B = (ROW_BYTES % 16 == 0) ? 16 : 8;
        constexpr int CHUNKS_PER_ROW = ROW_BYTES / CHUNK_B;
        constexpr int TOTAL_CHUNKS = TILE_KV * CHUNKS_PER_ROW;
        constexpr int ITERS_CP = (TOTAL_CHUNKS + 127) / 128;
        int cp_r[ITERS_CP];
        int cp_boff[ITERS_CP];
        int phys_r[ITERS_CP];
        gqaStaticFor<ITERS_CP>([&]<int IT>() {
            const int idx = tid + IT * 128;
            if (idx < TOTAL_CHUNKS)
            {
                cp_r[IT] = idx / CHUNKS_PER_ROW;
                cp_boff[IT] = (idx - cp_r[IT] * CHUNKS_PER_ROW) * CHUNK_B;
                phys_r[IT] = (kv_start + cp_r[IT] < kv_end)
                                 ? kvDecodeInitialPhysPos(kv_start + cp_r[IT], ring_row_origin, ring_row_capacity)
                                 : 0;
            }
            else
            {
                cp_r[IT] = -1;
                cp_boff[IT] = 0;
                phys_r[IT] = 0;
            }
        });

        auto issue_tile = [&](int st, int base_pos) __attribute__((always_inline)) {
            gqaStaticFor<ITERS_CP>([&]<int IT>() {
                const int r = cp_r[IT];
                if (r >= 0)
                {
                    const int boff = cp_boff[IT];
                    const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_raw_k[st][r][boff]));
                    const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_raw_v[st][r][boff]));
                    const int pos = base_pos + r;
                    if (pos < kv_end)
                    {
                        const size_t off = static_cast<size_t>(phys_r[IT]) * row_byte_stride + boff;
                        const void *gk = K_base + off;
                        const void *gv = V_base + off;
                        if constexpr (CHUNK_B == 16)
                        {
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sk), "l"(gk) : "memory");
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sv), "l"(gv) : "memory");
                        }
                        else
                        {
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sk), "l"(gk) : "memory");
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sv), "l"(gv) : "memory");
                        }
                        if (pos + TILE_KV < kv_end)
                        {
                            phys_r[IT] = kvDecodeAdvancePhysPos(phys_r[IT], TILE_KV, ring_row_capacity);
                        }
                    }
                    else
                    {
                        if constexpr (CHUNK_B == 16)
                        {
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sk), "l"(K_base) : "memory");
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(sv), "l"(V_base) : "memory");
                        }
                        else
                        {
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 8, 0;\n" :: "r"(sk), "l"(K_base) : "memory");
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 8, 0;\n" :: "r"(sv), "l"(V_base) : "memory");
                        }
                    }
                }
            });
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        auto mma_f16 = [&](float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) __attribute__((always_inline)) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        };

        // Prime BOTH cp.async pipeline stages before entering the KV loop.
        issue_tile(0, kv_start);
        if (kv_start + TILE_KV < kv_end)
        {
            issue_tile(1, kv_start + TILE_KV);
        }
        else
        {
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        int st = 0;
        for (int base_pos = kv_start; base_pos < kv_end; base_pos += TILE_KV)
        {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            __syncthreads();

            // Step 1: Q * K^T (rows 0..7 -> s0, rows 8..15 -> s1) directly from sm_raw_k[st].
            if (warp < ACTIVE_WARPS)
            {
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                gqaStaticFor<BLKS_PER_WARP>([&]<int LB>() {
                    const int blk = warp * BLKS_PER_WARP + LB;
                    const int blk_off = blk * 36;
                    uint16_t d0_u16, d1_u16;
                    memcpy(&d0_u16, &sm_raw_k[st][gid][blk_off], sizeof(d0_u16));
                    memcpy(&d1_u16, &sm_raw_k[st][gid + 8][blk_off], sizeof(d1_u16));
                    const float dk0_g = __half2float(__ushort_as_half(d0_u16));
                    const float dk1_g = __half2float(__ushort_as_half(d1_u16));
                    const float dk0_a = __shfl_sync(0xffffffffu, dk0_g, (t4 * 2) * 4);
                    const float dk0_b = __shfl_sync(0xffffffffu, dk0_g, (t4 * 2 + 1) * 4);
                    const float dk1_a = __shfl_sync(0xffffffffu, dk1_g, (t4 * 2) * 4);
                    const float dk1_b = __shfl_sync(0xffffffffu, dk1_g, (t4 * 2 + 1) * 4);

                    float bd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float bd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const uint8_t *qs0 = &sm_raw_k[st][gid][blk_off + 4];
                    const uint8_t *qs1 = &sm_raw_k[st][gid + 8][blk_off + 4];
                    gqaStaticFor<2>([&]<int KH>() {
                        constexpr int KS = LB * 2 + KH;
                        uint16_t u0a, u0b, u1a, u1b;
                        memcpy(&u0a, qs0 + KH * 16 + t4 * 2, sizeof(u0a));
                        memcpy(&u0b, qs0 + KH * 16 + t4 * 2 + 8, sizeof(u0b));
                        memcpy(&u1a, qs1 + KH * 16 + t4 * 2, sizeof(u1a));
                        memcpy(&u1b, qs1 + KH * 16 + t4 * 2 + 8, sizeof(u1b));
                        uint32_t b0[2] = {q81DecodeI8x2ToH2(uint32_t(u0a)), q81DecodeI8x2ToH2(uint32_t(u0b))};
                        uint32_t b1[2] = {q81DecodeI8x2ToH2(uint32_t(u1a)), q81DecodeI8x2ToH2(uint32_t(u1b))};
                        mma_f16(bd0, q_hi[KS], b0);
                        mma_f16(bd0, q_lo[KS], b0);
                        mma_f16(bd1, q_hi[KS], b1);
                        mma_f16(bd1, q_lo[KS], b1);
                    });
                    s0[0] = fmaf(bd0[0], dk0_a, s0[0]);
                    s0[1] = fmaf(bd0[1], dk0_b, s0[1]);
                    s1[0] = fmaf(bd1[0], dk1_a, s1[0]);
                    s1[1] = fmaf(bd1[1], dk1_b, s1[1]);
                    if constexpr (kHasHi)
                    {
                        s0[2] = fmaf(bd0[2], dk0_a, s0[2]);
                        s0[3] = fmaf(bd0[3], dk0_b, s0[3]);
                        s1[2] = fmaf(bd1[2], dk1_a, s1[2]);
                        s1[3] = fmaf(bd1[3], dk1_b, s1[3]);
                    }
                });
                sm_s[warp][gid][t4 * 2 + 0] = s0[0];
                sm_s[warp][gid][t4 * 2 + 1] = s0[1];
                sm_s[warp][gid][8 + t4 * 2 + 0] = s1[0];
                sm_s[warp][gid][8 + t4 * 2 + 1] = s1[1];
                if constexpr (kHasHi)
                {
                    sm_s[warp][gid + 8][t4 * 2 + 0] = s0[2];
                    sm_s[warp][gid + 8][t4 * 2 + 1] = s0[3];
                    sm_s[warp][gid + 8][8 + t4 * 2 + 0] = s1[2];
                    sm_s[warp][gid + 8][8 + t4 * 2 + 1] = s1[3];
                }
            }
            __syncthreads();

            // Step 2: Online Softmax + P * V directly from sm_raw_v[st].
            if (warp < ACTIVE_WARPS)
            {
                const int valid_k = min(TILE_KV, kv_end - base_pos);
                const int r0 = t4 * 2;
                const int r1 = t4 * 2 + 1;
                const int r2 = 8 + t4 * 2;
                const int r3 = 8 + t4 * 2 + 1;
                auto sum_sc = [&](int q, int r) __attribute__((always_inline)) -> float {
                    if (r >= valid_k)
                    {
                        return -FLT_MAX;
                    }
                    if constexpr (ACTIVE_WARPS == 4)
                    {
                        return ((sm_s[0][q][r] + sm_s[1][q][r]) + sm_s[2][q][r]) + sm_s[3][q][r];
                    }
                    else
                    {
                        return sm_s[0][q][r] + sm_s[1][q][r];
                    }
                };

                float sc0 = 1.0f, p00 = 0.0f, p01 = 0.0f, p02 = 0.0f, p03 = 0.0f;
                {
                    const float x0 = sum_sc(gid, r0);
                    const float x1 = sum_sc(gid, r1);
                    const float x2 = sum_sc(gid, r2);
                    const float x3 = sum_sc(gid, r3);
                    float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float mn = fmaxf(m0, mx);
                    sc0 = (m0 > -FLT_MAX * 0.5f) ? __expf(m0 - mn) : 0.0f;
                    p00 = (r0 < valid_k) ? __expf(x0 - mn) : 0.0f;
                    p01 = (r1 < valid_k) ? __expf(x1 - mn) : 0.0f;
                    p02 = (r2 < valid_k) ? __expf(x2 - mn) : 0.0f;
                    p03 = (r3 < valid_k) ? __expf(x3 - mn) : 0.0f;
                    float lt = (p00 + p01) + (p02 + p03);
                    lt += __shfl_xor_sync(0xffffffffu, lt, 1);
                    lt += __shfl_xor_sync(0xffffffffu, lt, 2);
                    l0 = l0 * sc0 + lt;
                    m0 = mn;
                }
                float sc1 = 1.0f, p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
                if constexpr (kHasHi)
                {
                    const float x0 = sum_sc(gid + 8, r0);
                    const float x1 = sum_sc(gid + 8, r1);
                    const float x2 = sum_sc(gid + 8, r2);
                    const float x3 = sum_sc(gid + 8, r3);
                    float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    const float mn = fmaxf(m1, mx);
                    sc1 = (m1 > -FLT_MAX * 0.5f) ? __expf(m1 - mn) : 0.0f;
                    p10 = (r0 < valid_k) ? __expf(x0 - mn) : 0.0f;
                    p11 = (r1 < valid_k) ? __expf(x1 - mn) : 0.0f;
                    p12 = (r2 < valid_k) ? __expf(x2 - mn) : 0.0f;
                    p13 = (r3 < valid_k) ? __expf(x3 - mn) : 0.0f;
                    float lt = (p10 + p11) + (p12 + p13);
                    lt += __shfl_xor_sync(0xffffffffu, lt, 1);
                    lt += __shfl_xor_sync(0xffffffffu, lt, 2);
                    l1 = l1 * sc1 + lt;
                    m1 = mn;
                }

                gqaStaticFor<N_TILES>([&]<int NT>() {
                    O_acc[NT][0] *= sc0;
                    O_acc[NT][1] *= sc0;
                    if constexpr (kHasHi)
                    {
                        O_acc[NT][2] *= sc1;
                        O_acc[NT][3] *= sc1;
                    }
                });

                gqaStaticFor<BLKS_PER_WARP>([&]<int LB>() {
                    const int blk = warp * BLKS_PER_WARP + LB;
                    const int blk_off = blk * 36;
                    auto read_dv = [&](int r) __attribute__((always_inline)) -> float {
                        if (r >= valid_k)
                        {
                            return 0.0f;
                        }
                        uint16_t u;
                        memcpy(&u, &sm_raw_v[st][r][blk_off], sizeof(u));
                        return __half2float(__ushort_as_half(u));
                    };
                    const float dv0 = read_dv(r0);
                    const float dv1 = read_dv(r1);
                    const float dv2 = read_dv(r2);
                    const float dv3 = read_dv(r3);
                    uint32_t a_hi[4] = {0u, 0u, 0u, 0u};
                    uint32_t a_lo[4] = {0u, 0u, 0u, 0u};
                    q81DecodeSplitOzakiPair(p00 * dv0, p01 * dv1, a_hi[0], a_lo[0]);
                    q81DecodeSplitOzakiPair(p02 * dv2, p03 * dv3, a_hi[2], a_lo[2]);
                    if constexpr (kHasHi)
                    {
                        q81DecodeSplitOzakiPair(p10 * dv0, p11 * dv1, a_hi[1], a_lo[1]);
                        q81DecodeSplitOzakiPair(p12 * dv2, p13 * dv3, a_hi[3], a_lo[3]);
                    }
                    const int v_qs_off = blk_off + 4;
                    gqaStaticFor<4>([&]<int CT>() {
                        const int col = v_qs_off + CT * 8 + gid;
                        const uint32_t u01 =
                            static_cast<uint32_t>(sm_raw_v[st][r0][col]) |
                            (static_cast<uint32_t>(sm_raw_v[st][r1][col]) << 8);
                        const uint32_t u23 =
                            static_cast<uint32_t>(sm_raw_v[st][r2][col]) |
                            (static_cast<uint32_t>(sm_raw_v[st][r3][col]) << 8);
                        uint32_t b_reg[2] = {q81DecodeI8x2ToH2(u01), q81DecodeI8x2ToH2(u23)};
                        constexpr int NT = LB * 4 + CT;
                        mma_f16(O_acc[NT], a_hi, b_reg);
                        mma_f16(O_acc[NT], a_lo, b_reg);
                    });
                });
            }

            // Wait for all warps to finish reading sm_raw_{k,v}[st] before refilling st.
            __syncthreads();
            const int next_prefetch = base_pos + STAGES * TILE_KV;
            if (next_prefetch < kv_end)
            {
                issue_tile(st, next_prefetch);
            }
            else
            {
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            st ^= 1;
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");

        if (warp < ACTIVE_WARPS)
        {
            const int partial_base = (batch_idx * n_heads + head_base) * num_splits + split_idx;
            if (warp == 0 && t4 == 0)
            {
                if (gid < GQA_SUB)
                {
                    const int pidx = partial_base + gid * num_splits;
                    m_partial[pidx] = m0;
                    l_partial[pidx] = l0;
                }
                if constexpr (kHasHi)
                {
                    if (gid + 8 < GQA_SUB)
                    {
                        const int pidx = partial_base + (gid + 8) * num_splits;
                        m_partial[pidx] = m1;
                        l_partial[pidx] = l1;
                    }
                }
            }
            const int col_base = warp * DIMS_PER_WARP;
            if (gid < GQA_SUB)
            {
                const int pidx = partial_base + gid * num_splits;
                float *dst = O_partial + static_cast<size_t>(pidx) * HEAD_DIM + col_base;
                gqaStaticFor<N_TILES>([&]<int NT>() {
                    dst[NT * 8 + t4 * 2] = O_acc[NT][0];
                    dst[NT * 8 + t4 * 2 + 1] = O_acc[NT][1];
                });
            }
            if constexpr (kHasHi)
            {
                if (gid + 8 < GQA_SUB)
                {
                    const int pidx = partial_base + (gid + 8) * num_splits;
                    float *dst = O_partial + static_cast<size_t>(pidx) * HEAD_DIM + col_base;
                    gqaStaticFor<N_TILES>([&]<int NT>() {
                        dst[NT * 8 + t4 * 2] = O_acc[NT][2];
                        dst[NT * 8 + t4 * 2 + 1] = O_acc[NT][3];
                    });
                }
            }
        }
#else
        (void)Q; (void)K_cache; (void)V_cache; (void)O_partial; (void)m_partial; (void)l_partial;
        (void)kv_len; (void)n_heads; (void)n_kv_heads; (void)num_splits; (void)softmax_scale;
        (void)device_params; (void)head_start; (void)gqa_n_rep; (void)k_basis; (void)rotary_dim;
        __trap();
#endif
    }

    template <int HEAD_DIM>
    static inline void launchQ81GQADecodeBySubgroup(
        int gqa_sub,
        int n_heads,
        int n_kv_heads,
        int num_splits,
        int batch_size,
        int kv_len,
        float scale,
        const float *Q,
        const void *K_cache_q8,
        const void *V_cache_q8,
        float *O_partial,
        float *m_partial,
        float *l_partial,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        int head_start,
        int gqa_n_rep,
        llaminar2::kv_hadamard::KVHadamardBasis k_basis,
        int rotary_dim,
        cudaStream_t cuda_stream)
    {
        const int n_subgroups = n_heads / gqa_sub;
        const dim3 phase_grid(n_subgroups, num_splits, batch_size);
        auto launch = [&]<int SUB>() {
            flash_decoding_q81_gqa_kernel_tc<HEAD_DIM, SUB>
                <<<phase_grid, 128, 0, cuda_stream>>>(
                    Q, K_cache_q8, V_cache_q8, O_partial, m_partial, l_partial,
                    kv_len, n_heads, n_kv_heads, num_splits, scale,
                    device_params, head_start, gqa_n_rep, k_basis, rotary_dim);
        };
        switch (gqa_sub)
        {
        case 12: launch.template operator()<12>(); break;
        case 8: launch.template operator()<8>(); break;
        case 6: launch.template operator()<6>(); break;
        case 4: launch.template operator()<4>(); break;
        case 3: launch.template operator()<3>(); break;
        case 2: launch.template operator()<2>(); break;
        default: launch.template operator()<1>(); break;
        }
    }
