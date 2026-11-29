/**
 * @file ROCmMoERouterPrefillFP16.hip.inc
 * @brief Pre-converted FP16 hidden-state router GEMM for gfx906/gfx1100 prefill.
 *
 * Converts the live `[eff_rows, d_model]` FP32 hidden rows to packed RNE FP16 pairs
 * once into the router's `ParticipantExecution` scratch (`ROCM_ROUTER_FP16_HIDDEN`),
 * then runs a 0-ULP bit-identical `K_SPLIT` `v_dot2_f32_f16` GEMM reading half as
 * many global activation bytes per expert tile (0B spills, 66 VGPRs, 3 waves/SIMD on MI50).
 */
#pragma once

/**
 * @brief Split-K K-major FP16 router GEMM (`v_dot2_f32_f16`) producing `[K_SPLIT, local_capacity, num_experts]`.
 *
 * Bit-identical to the M=1 decode, MTP verifier, and fused HC+FFN `K_PART=8` `v_dot2_f32_f16` router contract.
 */
template<int BM, int BN, int BK_PAIRS, int TM, int TN, int K_SPLIT, bool Partitioned = false>
__global__ __launch_bounds__((BM / TM) * (BN / TN), 2)
void rocm_moe_gate_logits_fp16_fdot2_kmajor_splitk_kernel(
    const float *__restrict__ hidden,
    const __half *__restrict__ gate_weights,
    float *__restrict__ partials,
    int seq_len,
    int local_capacity,
    int d_model,
    int num_experts,
    const int *__restrict__ live_rows,
    llaminar2::DeviceRowPartition partition = {})
{
    int eff_rows = seq_len;
    if constexpr (Partitioned)
    {
        const auto rows = partition.resolve(seq_len, live_rows);
        hidden += static_cast<size_t>(rows.first) * d_model;
        eff_rows = rows.count;
    }
    else if (live_rows)
    {
        const int count = *live_rows;
        if (count < 0 || count > seq_len) __builtin_trap();
        eff_rows = count;
    }

    constexpr int TX = BN / TN;
    constexpr int TY = BM / TM;
    constexpr int BLOCK = TX * TY;
    static_assert(TM == 4 && TN == 4);

    const int e_base = static_cast<int>(blockIdx.x) * BN;
    const int r_base = static_cast<int>(blockIdx.y) * BM;
    const int k_part = static_cast<int>(blockIdx.z);
    if (e_base >= num_experts || r_base >= eff_rows) return;
    const int rows_in_block = min(BM, eff_rows - r_base);

    __shared__ __align__(16) uint32_t sh_w[2][BK_PAIRS][BN + 4];
    __shared__ __align__(16) uint32_t sh_x[2][BK_PAIRS][BM + 4];

    const int tid = static_cast<int>(threadIdx.x);
    const int te = tid % TX;
    const int tr = tid / TX;

    const int pair_count = d_model >> 1;
    const int part_pairs = (pair_count + K_SPLIT - 1) / K_SPLIT;
    const int k_begin = k_part * part_pairs;
    const int k_end = min(k_begin + part_pairs, pair_count);

    constexpr int W_LOADS = (BN * (BK_PAIRS / 4)) / BLOCK;
    constexpr int X_LOADS = (BM * (BK_PAIRS / 2)) / BLOCK;

    auto issue = [&](int k0, uint4 (&lw)[W_LOADS], float4 (&lx)[X_LOADS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int p = 0; p < W_LOADS; ++p)
        {
            const int idx = p * BLOCK + tid;
            const int wr = idx / (BK_PAIRS / 4);
            const int wc = (idx % (BK_PAIRS / 4)) * 4;
            const int eg = e_base + wr;
            const int kp = k0 + wc;
            lw[p] = (eg < num_experts && kp + 3 < k_end)
                ? *reinterpret_cast<const uint4 *>(gate_weights + static_cast<size_t>(eg) * d_model + static_cast<size_t>(kp) * 2u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < X_LOADS; ++p)
        {
            const int idx = p * BLOCK + tid;
            const int xr = idx / (BK_PAIRS / 2);
            const int xc = idx % (BK_PAIRS / 2);
            const int kq = (k0 >> 1) + xc;
            lx[p] = (xr < rows_in_block && kq < (k_end >> 1))
                ? *reinterpret_cast<const float4 *>(hidden + static_cast<size_t>(r_base + xr) * d_model + static_cast<size_t>(kq) * 4u)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto stage = [&](int buf, const uint4 (&lw)[W_LOADS], const float4 (&lx)[X_LOADS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int p = 0; p < W_LOADS; ++p)
        {
            const int idx = p * BLOCK + tid;
            const int wr = idx / (BK_PAIRS / 4);
            const int wc = (idx % (BK_PAIRS / 4)) * 4;
            sh_w[buf][wc + 0][wr] = lw[p].x;
            sh_w[buf][wc + 1][wr] = lw[p].y;
            sh_w[buf][wc + 2][wr] = lw[p].z;
            sh_w[buf][wc + 3][wr] = lw[p].w;
        }
        #pragma unroll
        for (int p = 0; p < X_LOADS; ++p)
        {
            const int idx = p * BLOCK + tid;
            const int xr = idx / (BK_PAIRS / 2);
            const int xc = idx % (BK_PAIRS / 2);
            sh_x[buf][xc * 2 + 0][xr] = router_fp16_pack_hidden_pair(lx[p].x, lx[p].y);
            sh_x[buf][xc * 2 + 1][xr] = router_fp16_pack_hidden_pair(lx[p].z, lx[p].w);
        }
    };

    float acc[TN][TM] = {};
    uint4 lw[W_LOADS];
    float4 lx[X_LOADS];
    if (k_begin < k_end)
    {
        issue(k_begin, lw, lx);
        stage(0, lw, lx);
    }
    __syncthreads();

    int cur = 0;
    const int n_tiles = (k_end - k_begin + BK_PAIRS - 1) / BK_PAIRS;
    #pragma unroll 1
    for (int t = 0; t < n_tiles; ++t)
    {
        if (t + 1 < n_tiles)
            issue(k_begin + (t + 1) * BK_PAIRS, lw, lx);
        #pragma unroll 2
        for (int k = 0; k < BK_PAIRS; ++k)
        {
            const uint4 xv4 = *reinterpret_cast<const uint4 *>(&sh_x[cur][k][tr * 4]);
            const uint32_t xv[4] = {xv4.x, xv4.y, xv4.z, xv4.w};
            const uint4 wv0 = *reinterpret_cast<const uint4 *>(&sh_w[cur][k][te * TN]);
            const uint32_t w0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[e][r] = router_fp16_fdot2_pair(xv[r], w0[e], acc[e][r]);
        }
        if (t + 1 < n_tiles)
        {
            stage(cur ^ 1, lw, lx);
            __syncthreads();
            cur ^= 1;
        }
    }

    float *out = partials + static_cast<size_t>(k_part) * static_cast<size_t>(local_capacity) * static_cast<size_t>(num_experts);
    #pragma unroll
    for (int r = 0; r < TM; ++r)
    {
        const int rg = r_base + tr * TM + r;
        if (rg < eff_rows)
        {
            const int eg = e_base + te * TN;
            if ((num_experts & 3) == 0 && eg + 3 < num_experts)
            {
                *reinterpret_cast<float4 *>(out + static_cast<size_t>(rg) * num_experts + eg) =
                    make_float4(acc[0][r], acc[1][r], acc[2][r], acc[3][r]);
            }
            else
            {
                #pragma unroll
                for (int e = 0; e < TN; ++e)
                    if (eg + e < num_experts)
                        out[static_cast<size_t>(rg) * num_experts + eg + e] = acc[e][r];
            }
        }
    }
}

/** @brief Pack live FP32 hidden rows into RNE FP16 pairs (8 floats -> uint4 per thread). */
__global__ __launch_bounds__(256, 4)
void rocm_moe_router_convert_hidden_fp16_kernel(
    const float *__restrict__ hidden,
    uint32_t *__restrict__ hidden_fp16_pairs,
    int seq_len,
    int d_model,
    const int *__restrict__ live_rows)
{
    int eff_rows = seq_len;
    if (live_rows)
    {
        const int count = *live_rows;
        if (count < 0 || count > seq_len) __builtin_trap();
        eff_rows = count;
    }
    const size_t total_v4 = (static_cast<size_t>(eff_rows) * static_cast<size_t>(d_model)) >> 3;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= total_v4) return;
    const float4 *f4 = reinterpret_cast<const float4 *>(hidden);
    const float4 a = f4[idx * 2u];
    const float4 b = f4[idx * 2u + 1u];
    reinterpret_cast<uint4 *>(hidden_fp16_pairs)[idx] = make_uint4(
        router_fp16_pack_hidden_pair(a.x, a.y),
        router_fp16_pack_hidden_pair(a.z, a.w),
        router_fp16_pack_hidden_pair(b.x, b.y),
        router_fp16_pack_hidden_pair(b.z, b.w));
}

/**
 * @brief 0-ULP decode-equivalent `K_SPLIT` FP16 router GEMM consuming pre-converted FP16 hidden pairs.
 *
 * Eliminates redundant 8x FP32 loads and `v_cvt_pkrtz_f16_f32` conversions across expert N-tiles
 * while preserving the exact `K_SPLIT=8` `v_dot2_f32_f16` accumulation order of
 * `rocm_moe_gate_logits_fp16_fdot2_kmajor_splitk_kernel`.
 */
template<int BM, int BN, int BK_PAIRS, int TM, int TN, int K_SPLIT>
#if defined(__GFX9__)
__global__ __launch_bounds__((BM / TM) * (BN / TN), 3)
#else
__global__ __launch_bounds__((BM / TM) * (BN / TN), 2)
#endif
void rocm_moe_gate_logits_fp16_preconverted_splitk_kernel(
    const uint32_t *__restrict__ hidden_fp16_pairs,
    const __half *__restrict__ gate_weights,
    float *__restrict__ partials,
    int seq_len,
    int d_model,
    int num_experts,
    const int *__restrict__ live_rows)
{
    int eff_rows = seq_len;
    if (live_rows)
    {
        const int count = *live_rows;
        if (count < 0 || count > seq_len) __builtin_trap();
        eff_rows = count;
    }

    constexpr int TX = BN / TN;
    constexpr int TY = BM / TM;
    constexpr int BLOCK = TX * TY;
    static_assert(TM == 4 && TN == 4);

    const int e_base = static_cast<int>(blockIdx.x) * BN;
    const int r_base = static_cast<int>(blockIdx.y) * BM;
    const int k_part = static_cast<int>(blockIdx.z);
    if (e_base >= num_experts || r_base >= eff_rows) return;
    const int rows_in_block = min(BM, eff_rows - r_base);

    __shared__ __align__(16) uint32_t sh_w[2][BK_PAIRS][BN + 4];
    __shared__ __align__(16) uint32_t sh_x[2][BK_PAIRS][BM + 4];

    const int tid = static_cast<int>(threadIdx.x);
    const int te = tid % TX;
    const int tr = tid / TX;

    const int pair_count = d_model >> 1;
    const int part_pairs = (pair_count + K_SPLIT - 1) / K_SPLIT;
    const int k_begin = k_part * part_pairs;
    const int k_end = min(k_begin + part_pairs, pair_count);

    constexpr int W_LOADS = (BN * (BK_PAIRS / 4)) / BLOCK;
    constexpr int X_LOADS = (BM * (BK_PAIRS / 4)) / BLOCK;
    const uint32_t *w_pairs = reinterpret_cast<const uint32_t *>(gate_weights);

    auto issue = [&](int k0, uint4 (&lw)[W_LOADS], uint4 (&lx)[X_LOADS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int p = 0; p < W_LOADS; ++p)
        {
            const int idx = p * BLOCK + tid;
            const int wr = idx / (BK_PAIRS / 4);
            const int wc = (idx % (BK_PAIRS / 4)) * 4;
            const int eg = e_base + wr;
            const int kp = k0 + wc;
            lw[p] = (eg < num_experts && kp + 3 < k_end)
                ? *reinterpret_cast<const uint4 *>(w_pairs + static_cast<size_t>(eg) * pair_count + kp)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < X_LOADS; ++p)
        {
            const int idx = p * BLOCK + tid;
            const int xr = idx / (BK_PAIRS / 4);
            const int xc = (idx % (BK_PAIRS / 4)) * 4;
            const int kp = k0 + xc;
            lx[p] = (xr < rows_in_block && kp + 3 < k_end)
                ? *reinterpret_cast<const uint4 *>(hidden_fp16_pairs + static_cast<size_t>(r_base + xr) * pair_count + kp)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stage = [&](int buf, const uint4 (&lw)[W_LOADS], const uint4 (&lx)[X_LOADS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int p = 0; p < W_LOADS; ++p)
        {
            const int idx = p * BLOCK + tid;
            const int wr = idx / (BK_PAIRS / 4);
            const int wc = (idx % (BK_PAIRS / 4)) * 4;
            sh_w[buf][wc + 0][wr] = lw[p].x;
            sh_w[buf][wc + 1][wr] = lw[p].y;
            sh_w[buf][wc + 2][wr] = lw[p].z;
            sh_w[buf][wc + 3][wr] = lw[p].w;
        }
        #pragma unroll
        for (int p = 0; p < X_LOADS; ++p)
        {
            const int idx = p * BLOCK + tid;
            const int xr = idx / (BK_PAIRS / 4);
            const int xc = (idx % (BK_PAIRS / 4)) * 4;
            sh_x[buf][xc + 0][xr] = lx[p].x;
            sh_x[buf][xc + 1][xr] = lx[p].y;
            sh_x[buf][xc + 2][xr] = lx[p].z;
            sh_x[buf][xc + 3][xr] = lx[p].w;
        }
    };

    float acc[TN][TM] = {};
    uint4 lw[W_LOADS];
    uint4 lx[X_LOADS];
    if (k_begin < k_end)
    {
        issue(k_begin, lw, lx);
        stage(0, lw, lx);
    }
    __syncthreads();

    int cur = 0;
    const int n_tiles = (k_end - k_begin + BK_PAIRS - 1) / BK_PAIRS;
    #pragma unroll 1
    for (int t = 0; t < n_tiles; ++t)
    {
        if (t + 1 < n_tiles)
            issue(k_begin + (t + 1) * BK_PAIRS, lw, lx);
        #pragma unroll 4
        for (int k = 0; k < BK_PAIRS; ++k)
        {
            const uint4 xv4 = *reinterpret_cast<const uint4 *>(&sh_x[cur][k][tr * 4]);
            const uint32_t xv[4] = {xv4.x, xv4.y, xv4.z, xv4.w};
            const uint4 wv0 = *reinterpret_cast<const uint4 *>(&sh_w[cur][k][te * 4]);
            const uint32_t w0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[e][r] = router_fp16_fdot2_pair(xv[r], w0[e], acc[e][r]);
        }
        if (t + 1 < n_tiles)
        {
            stage(cur ^ 1, lw, lx);
            __syncthreads();
            cur ^= 1;
        }
    }

    float *out = partials + static_cast<size_t>(k_part) * static_cast<size_t>(seq_len) * static_cast<size_t>(num_experts);
    #pragma unroll
    for (int r = 0; r < TM; ++r)
    {
        const int rg = r_base + tr * TM + r;
        if (rg < eff_rows)
        {
            const int eg = e_base + te * TN;
            if ((num_experts & 3) == 0 && eg + 3 < num_experts)
            {
                *reinterpret_cast<float4 *>(out + static_cast<size_t>(rg) * num_experts + eg) =
                    make_float4(acc[0][r], acc[1][r], acc[2][r], acc[3][r]);
            }
            else
            {
                #pragma unroll
                for (int e = 0; e < TN; ++e)
                    if (eg + e < num_experts)
                        out[static_cast<size_t>(rg) * num_experts + eg + e] = acc[e][r];
            }
        }
    }
}
