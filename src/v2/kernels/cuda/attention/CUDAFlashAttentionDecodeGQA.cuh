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
        cudaStream_t cuda_stream)
    {
        const int n_subgroups = n_heads / gqa_sub;
        const dim3 phase_grid = (row_mode == 1)
                                    ? dim3(n_subgroups, total_rows, num_splits)
                                    : dim3(n_subgroups, num_splits, total_rows);
        auto launch = [&]<int SUB>() {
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
