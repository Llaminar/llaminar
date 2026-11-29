/**
 * @file ROCmGatedDeltaNetWYPrefill.hip.inc
 * @brief Chunkwise parallel WY Gated DeltaNet prefill kernels (C=64, DK=DV=128) for ROCm.
 *
 * Replaces the O(M) serial per-token state loop on long prefill buckets (M >= 192)
 * with three fully capture-safe, zero-spill FP32 kernels operating on ValueMajorKeyContiguous
 * state storage and pre-normalized/scaled Q, K planes:
 *   1. rocm_gdn_wy_prep64_kernel: parallel per-(head, chunk) Gram matrices (K@K^T, Q@K^T),
 *      parallel inclusive decay scan, 3-level block-triangular inversion of (I + L),
 *      and WY factor materialization W = L^-1 (beta * expG * K), U0 = L^-1 (beta * V).
 *   2. rocm_gdn_wy_state_only_bv16_kernel: double-buffered BK=16, BV=16, 256-thread
 *      inter-chunk state propagation S_{c+1} = exp(g_end) S_c + K_dec^T @ U_corr
 *      with U_corr = U0 - W @ S_c and K-major S_hist publication.
 *   3. rocm_gdn_wy_output_parallel_kernel: 100% chunk-parallel 4x4 register-tiled
 *      output computation O = expG * (Q @ S_hist) + (Q@K^T * decay) @ U_corr.
 *
 * All kernels honor device-owned live row counts without host readbacks or hot-path
 * allocations, and compile with 0B register spills on both gfx906 and gfx1100.
 */

namespace
{
constexpr int kROCmGdnWyChunkSize = 64;
constexpr int kROCmGdnWyGMetaStride = 132; ///< 2*C+1=129 padded to 4-float (16B) alignment.

/**
 * @brief Stage 1 of chunkwise WY GDN prefill: parallel per-(head, chunk) WY factor preparation.
 *
 * Computes chunk-local cumulative log-decay, lower-triangular (I + L)^-1 via 16->32->64
 * block inversion, causal QK^T decay-weighted attention scores, and WY factors W and U0.
 */
#if defined(__GFX9__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 2)
#endif
void rocm_gdn_wy_prep64_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ W_out,
    float* __restrict__ U0_out,
    float* __restrict__ QKT_out,
    float* __restrict__ G_meta,
    const int* __restrict__ length_owner,
    int seq_len,
    int n_heads)
{
    constexpr int C = kROCmGdnWyChunkSize;
    constexpr int DK = 128;
    constexpr int DV = 128;
    const int h = static_cast<int>(blockIdx.x);
    const int cid = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int raw_live = length_owner ? *length_owner : seq_len;
    const int live_len = max(0, min(seq_len, raw_live));
    const int t0 = cid * C;
    const int clen = min(C, live_len - t0);
    if (clen <= 0)
        return;

    const int qk_stride = n_heads * DK;
    const int v_stride = n_heads * DV;
    const size_t ch_idx = static_cast<size_t>(cid) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);

    __shared__ __align__(16) float sKt[16][C + 4];
    __shared__ __align__(16) float sQt[16][C + 4];
    __shared__ __align__(16) float sL[C][C + 4];
    __shared__ float sG[C];
    __shared__ float sBeta[C];
    __shared__ float sExpG[C];

    if (tid < C)
    {
        float g_val = 0.0f;
        if (tid < clen)
        {
            const int row = t0 + tid;
            const float x = alpha[static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h] + dt_bias[h];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            g_val = A_log[h] * sp;
            sBeta[tid] = 1.0f / (1.0f + expf(-beta_raw[static_cast<size_t>(row) * static_cast<size_t>(n_heads) + h]));
        }
        else
        {
            sBeta[tid] = 0.0f;
        }
#if defined(__GFX9__)
        // Wave64 Hillis-Steele inclusive prefix sum in 6 shuffles with zero barriers.
        #pragma unroll
        for (int off = 1; off < C; off <<= 1)
        {
            const float up = __shfl_up(g_val, off, 64);
            if (tid >= off)
                g_val += up;
        }
        const float gend = __shfl(g_val, clen - 1, 64);
        if (tid < clen)
        {
            sG[tid] = g_val;
            const float eg = expf(g_val);
            sExpG[tid] = eg;
            float* gm = G_meta + ch_idx * static_cast<size_t>(kROCmGdnWyGMetaStride);
            gm[tid] = eg;
            gm[C + tid] = expf(gend - g_val);
            if (tid == clen - 1)
                gm[2 * C] = eg;
        }
#else
        sG[tid] = g_val;
#endif
    }
    __syncthreads();
#if !defined(__GFX9__)
    // Portable wave32 fallback for gfx1100: compute inclusive prefix sum and G_meta cleanly.
    if (tid == 0)
    {
        float acc = 0.0f;
        for (int i = 0; i < clen; ++i)
        {
            acc += sG[i];
            sG[i] = acc;
            sExpG[i] = expf(acc);
        }
    }
    __syncthreads();
    if (tid < clen)
    {
        float* gm = G_meta + ch_idx * static_cast<size_t>(kROCmGdnWyGMetaStride);
        const float gend = sG[clen - 1];
        gm[tid] = sExpG[tid];
        gm[C + tid] = expf(gend - sG[tid]);
        if (tid == clen - 1)
            gm[2 * C] = sExpG[clen - 1];
    }
    __syncthreads();
#endif

    const int i0 = (tid >> 4) * 4;
    const int j0 = (tid & 15) * 4;
    const bool active_tri = (i0 < clen && j0 <= i0 + 3);
    float kk[4][4]{};
    float qk[4][4]{};
    for (int kb = 0; kb < DK; kb += 16)
    {
        const int r = tid >> 2;
        const int c4 = (tid & 3) * 4;
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < clen)
        {
            const size_t base = static_cast<size_t>(t0 + r) * static_cast<size_t>(qk_stride) +
                                static_cast<size_t>(h) * DK + static_cast<size_t>(kb + c4);
            kv = *reinterpret_cast<const float4*>(K + base);
            qv = *reinterpret_cast<const float4*>(Q + base);
        }
        sKt[c4 + 0][r] = kv.x; sKt[c4 + 1][r] = kv.y; sKt[c4 + 2][r] = kv.z; sKt[c4 + 3][r] = kv.w;
        sQt[c4 + 0][r] = qv.x; sQt[c4 + 1][r] = qv.y; sQt[c4 + 2][r] = qv.z; sQt[c4 + 3][r] = qv.w;
        __syncthreads();
        if (active_tri)
        {
            #pragma unroll 2
            for (int k = 0; k < 16; ++k)
            {
                const float4 ki = *reinterpret_cast<const float4*>(&sKt[k][i0]);
                const float4 qi = *reinterpret_cast<const float4*>(&sQt[k][i0]);
                const float4 kj = *reinterpret_cast<const float4*>(&sKt[k][j0]);
                const float a[4] = {ki.x, ki.y, ki.z, ki.w};
                const float qa[4] = {qi.x, qi.y, qi.z, qi.w};
                const float b[4] = {kj.x, kj.y, kj.z, kj.w};
                #pragma unroll
                for (int di = 0; di < 4; ++di)
                    #pragma unroll
                    for (int dj = 0; dj < 4; ++dj)
                    {
                        kk[di][dj] = fmaf(a[di], b[dj], kk[di][dj]);
                        qk[di][dj] = fmaf(qa[di], b[dj], qk[di][dj]);
                    }
            }
        }
        __syncthreads();
    }

    float* qkt_dst = QKT_out + ch_idx * static_cast<size_t>(C * C);
    #pragma unroll
    for (int di = 0; di < 4; ++di)
    {
        const int i = i0 + di;
        const float gi = (i < clen) ? sG[i] : 0.0f;
        const float bi = (i < clen) ? sBeta[i] : 0.0f;
        float4 qrow = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int dj = 0; dj < 4; ++dj)
        {
            const int j = j0 + dj;
            if (i < clen && j < clen && i >= j)
            {
                const float gd = expf(gi - sG[j]);
                sL[i][j] = (i > j) ? (bi * gd * kk[di][dj]) : 1.0f;
                const float qv = gd * qk[di][dj];
                if (dj == 0) qrow.x = qv;
                else if (dj == 1) qrow.y = qv;
                else if (dj == 2) qrow.z = qv;
                else qrow.w = qv;
            }
            else
            {
                sL[i][j] = (i == j) ? 1.0f : 0.0f;
            }
        }
        *reinterpret_cast<float4*>(qkt_dst + i * C + j0) = qrow;
    }
    __syncthreads();

    // Level 1: invert four 16x16 unit lower-triangular diagonal blocks in parallel.
    if (tid < 64)
    {
        const int blk = tid >> 4;
        const int j = tid & 15;
        const int b0 = blk * 16;
        for (int i = 1; i < 16; ++i)
        {
            if (j < i)
            {
                float sum = -sL[b0 + i][b0 + j];
                #pragma unroll 4
                for (int m = j + 1; m < i; ++m)
                    sum = fmaf(-sL[b0 + i][b0 + m], sL[b0 + m][b0 + j], sum);
                sL[b0 + i][b0 + j] = sum;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    }
    __syncthreads();

    // Level 2: combine pairs of 16x16 inverses into two 32x32 inverses.
    {
        const int blk = tid >> 7;
        const int loc = tid & 127;
        const int r0 = loc >> 4;
        const int c = loc & 15;
        const int rb = blk * 32 + 16;
        const int cb = blk * 32;
        float t0 = 0.0f;
        float t1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k)
        {
            const float l0 = (k <= r0) ? sL[rb + r0][rb + k] : 0.0f;
            const float l1 = (k <= r0 + 8) ? sL[rb + r0 + 8][rb + k] : 0.0f;
            const float a = sL[rb + k][cb + c];
            t0 = fmaf(l0, a, t0);
            t1 = fmaf(l1, a, t1);
        }
        sKt[r0][blk * 16 + c] = t0;
        sKt[r0 + 8][blk * 16 + c] = t1;
        __syncthreads();
        float f0 = 0.0f;
        float f1 = 0.0f;
        #pragma unroll
        for (int k = c; k < 16; ++k)
        {
            const float l = sL[cb + k][cb + c];
            f0 = fmaf(-sKt[r0][blk * 16 + k], l, f0);
            f1 = fmaf(-sKt[r0 + 8][blk * 16 + k], l, f1);
        }
        sL[rb + r0][cb + c] = f0;
        sL[rb + r0 + 8][cb + c] = f1;
    }
    __syncthreads();

    // Level 3: combine two 32x32 inverses into the full 64x64 inverse.
    {
        const int r = (tid >> 4) * 2;
        const int c = (tid & 15) * 2;
        float t[2][2]{};
        #pragma unroll 4
        for (int k = 0; k < 32; ++k)
        {
            const float l0 = (k <= r) ? sL[32 + r][32 + k] : 0.0f;
            const float l1 = (k <= r + 1) ? sL[32 + r + 1][32 + k] : 0.0f;
            const float a0 = sL[32 + k][c];
            const float a1 = sL[32 + k][c + 1];
            t[0][0] = fmaf(l0, a0, t[0][0]); t[0][1] = fmaf(l0, a1, t[0][1]);
            t[1][0] = fmaf(l1, a0, t[1][0]); t[1][1] = fmaf(l1, a1, t[1][1]);
        }
        sL[r][32 + c] = t[0][0];     sL[r][32 + c + 1] = t[0][1];
        sL[r + 1][32 + c] = t[1][0]; sL[r + 1][32 + c + 1] = t[1][1];
        __syncthreads();
        float f[2][2]{};
        #pragma unroll 4
        for (int k = c; k < 32; ++k)
        {
            const float l0 = sL[k][c];
            const float l1 = (k >= c + 1) ? sL[k][c + 1] : 0.0f;
            const float tr0 = sL[r][32 + k];
            const float tr1 = sL[r + 1][32 + k];
            f[0][0] = fmaf(-tr0, l0, f[0][0]); f[0][1] = fmaf(-tr0, l1, f[0][1]);
            f[1][0] = fmaf(-tr1, l0, f[1][0]); f[1][1] = fmaf(-tr1, l1, f[1][1]);
        }
        __syncthreads();
        sL[32 + r][c] = f[0][0];     sL[32 + r][c + 1] = f[0][1];
        sL[32 + r + 1][c] = f[1][0]; sL[32 + r + 1][c + 1] = f[1][1];
        sL[r][32 + c] = 0.0f;        sL[r][32 + c + 1] = 0.0f;
        sL[r + 1][32 + c] = 0.0f;    sL[r + 1][32 + c + 1] = 0.0f;
    }
    __syncthreads();

    // Materialize W = L^-1 @ (beta * expG * K) and U0 = L^-1 @ (beta * V).
    float* w_dst = W_out + ch_idx * static_cast<size_t>(C * DK);
    float* u0_dst = U0_out + ch_idx * static_cast<size_t>(C * DV);
    for (int col_base = 0; col_base < 128; col_base += 64)
    {
        float accW[4][4]{};
        float accU[4][4]{};
        for (int jb = 0; jb < clen; jb += 16)
        {
            const int jr = tid >> 4;
            const int jc4 = (tid & 15) * 4;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (jb + jr < clen)
            {
                const float b = sBeta[jb + jr];
                const float beg = b * sExpG[jb + jr];
                const size_t k_off = static_cast<size_t>(t0 + jb + jr) * static_cast<size_t>(qk_stride) +
                                     static_cast<size_t>(h) * DK + static_cast<size_t>(col_base + jc4);
                const size_t v_off = static_cast<size_t>(t0 + jb + jr) * static_cast<size_t>(v_stride) +
                                     static_cast<size_t>(h) * DV + static_cast<size_t>(col_base + jc4);
                kv = *reinterpret_cast<const float4*>(K + k_off);
                vv = *reinterpret_cast<const float4*>(V + v_off);
                kv.x *= beg; kv.y *= beg; kv.z *= beg; kv.w *= beg;
                vv.x *= b;   vv.y *= b;   vv.z *= b;   vv.w *= b;
            }
            *reinterpret_cast<float4*>(&sKt[jr][jc4]) = kv;
            *reinterpret_cast<float4*>(&sQt[jr][jc4]) = vv;
            __syncthreads();
            if (i0 + 3 >= jb)
            {
                const int jlim = min(16, clen - jb);
                #pragma unroll 2
                for (int j = 0; j < jlim; ++j)
                {
                    const float4 k4 = *reinterpret_cast<const float4*>(&sKt[j][j0]);
                    const float4 v4 = *reinterpret_cast<const float4*>(&sQt[j][j0]);
                    const float lv[4] = {sL[i0 + 0][jb + j], sL[i0 + 1][jb + j], sL[i0 + 2][jb + j], sL[i0 + 3][jb + j]};
                    const float ka[4] = {k4.x, k4.y, k4.z, k4.w};
                    const float va[4] = {v4.x, v4.y, v4.z, v4.w};
                    #pragma unroll
                    for (int di = 0; di < 4; ++di)
                        #pragma unroll
                        for (int dj = 0; dj < 4; ++dj)
                        {
                            accW[di][dj] = fmaf(lv[di], ka[dj], accW[di][dj]);
                            accU[di][dj] = fmaf(lv[di], va[dj], accU[di][dj]);
                        }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int di = 0; di < 4; ++di)
        {
            if (i0 + di < clen)
            {
                *reinterpret_cast<float4*>(w_dst + (i0 + di) * DK + col_base + j0) =
                    make_float4(accW[di][0], accW[di][1], accW[di][2], accW[di][3]);
                *reinterpret_cast<float4*>(u0_dst + (i0 + di) * DV + col_base + j0) =
                    make_float4(accU[di][0], accU[di][1], accU[di][2], accU[di][3]);
            }
        }
    }
}

/**
 * @brief Stage 2 of chunkwise WY GDN prefill: double-buffered inter-chunk state propagation.
 *
 * Propagates S_{c+1} = exp(g_end) * S_c + K_dec^T @ (U0 - W @ S_c) across live chunks,
 * stores K-major S_hist for Stage 3, overwrites U_inout in-place with U_corr, and writes
 * final updated ValueMajorKeyContiguous state S_out_all.
 */
template <GdnRecurrenceEndpointAccess Access>
__global__ __launch_bounds__(256, 2)
void rocm_gdn_wy_state_only_bv16_kernel(
    const float* __restrict__ K,
    const float* __restrict__ W_in,
    float* __restrict__ U_inout,
    const float* __restrict__ G_meta,
    float* __restrict__ S_hist,
    const float* __restrict__ S_in_all,
    float* __restrict__ S_out_all,
    const int* __restrict__ length_owner,
    int seq_len,
    int n_heads)
{
    constexpr int C = kROCmGdnWyChunkSize;
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int BV = 16;
    constexpr int BK = 16;
    const int h = static_cast<int>(blockIdx.x);
    const int v_blk = static_cast<int>(blockIdx.y) * BV;
    const int tid = static_cast<int>(threadIdx.x);
    const int raw_live = length_owner ? *length_owner : seq_len;
    const int live_len = max(0, min(seq_len, raw_live));
    const int qk_stride = n_heads * DK;
    const float* S_in = S_in_all + static_cast<size_t>(h) * DV * DK;
    float* S_out = S_out_all + static_cast<size_t>(h) * DV * DK;

    __shared__ __align__(16) float sS[DK][BV];
    __shared__ __align__(16) float sU[C][BV];
    __shared__ __align__(16) float sXt[2][BK][128];

    // Load initial ValueMajorKeyContiguous state S_in[v, k] -> sS[k][v].
    if constexpr (Access == GdnRecurrenceEndpointAccess::VectorAligned)
    {
        for (int idx = tid; idx < BV * (DK / 4); idx += 256)
        {
            const int v = idx >> 5;
            const int k4 = (idx & 31) * 4;
            const float4 sv = *reinterpret_cast<const float4*>(S_in + static_cast<size_t>(v_blk + v) * DK + k4);
            sS[k4 + 0][v] = sv.x; sS[k4 + 1][v] = sv.y; sS[k4 + 2][v] = sv.z; sS[k4 + 3][v] = sv.w;
        }
    }
    else
    {
        for (int idx = tid; idx < BV * DK; idx += 256)
        {
            const int v = idx / DK;
            const int k = idx % DK;
            sS[k][v] = S_in[static_cast<size_t>(v_blk + v) * DK + k];
        }
    }
    __syncthreads();

    const int w_r = tid >> 2;
    const int w_c0 = (tid & 3) * 4;
    const int s_k0 = (tid >> 2) * 2;
    const int nchunks = (live_len + C - 1) / C;

    #pragma clang loop unroll(disable)
    for (int cid = 0; cid < nchunks; ++cid)
    {
        const int t0 = cid * C;
        const int clen = min(C, live_len - t0);
        const size_t ch_idx = static_cast<size_t>(cid) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
        const float* w_src = W_in + ch_idx * static_cast<size_t>(C * DK);
        float* u_ptr = U_inout + ch_idx * static_cast<size_t>(C * DV);
        const float* gm = G_meta + ch_idx * static_cast<size_t>(kROCmGdnWyGMetaStride);

        // Publish S_hist[ch_idx, k, v_blk..+15] (K-major float4 coalesced for Stage 3).
        float* sh_dst = S_hist + ch_idx * static_cast<size_t>(DK * DV);
        #pragma unroll
        for (int idx = tid; idx < DK * (BV / 4); idx += 256)
        {
            const int k = idx >> 2;
            const int v4 = (idx & 3) * 4;
            *reinterpret_cast<float4*>(sh_dst + k * DV + v_blk + v4) = *reinterpret_cast<const float4*>(&sS[k][v4]);
        }

        // Phase A: U_corr = U0 - W @ S (double-buffered BK=16, 1x4 register tile).
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        auto loadW = [&](int kb) __attribute__((always_inline)) -> float4 {
            const int r = tid >> 2;
            const int k4 = (tid & 3) * 4;
            return (r < clen) ? *reinterpret_cast<const float4*>(w_src + r * DK + kb + k4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        };
        auto stageW = [&](int buf, float4 v) __attribute__((always_inline)) {
            const int r = tid >> 2;
            const int k4 = (tid & 3) * 4;
            sXt[buf][k4 + 0][r] = v.x; sXt[buf][k4 + 1][r] = v.y; sXt[buf][k4 + 2][r] = v.z; sXt[buf][k4 + 3][r] = v.w;
        };
        float4 pf = loadW(0);
        stageW(0, pf);
        __syncthreads();
        int cur = 0;
        for (int kb = 0; kb < DK; kb += BK)
        {
            if (kb + BK < DK)
                pf = loadW(kb + BK);
            #pragma unroll 4
            for (int k = 0; k < BK; ++k)
            {
                const float wv = sXt[cur][k][w_r];
                const float4 s4 = *reinterpret_cast<const float4*>(&sS[kb + k][w_c0]);
                acc0 = fmaf(wv, s4.x, acc0);
                acc1 = fmaf(wv, s4.y, acc1);
                acc2 = fmaf(wv, s4.z, acc2);
                acc3 = fmaf(wv, s4.w, acc3);
            }
            if (kb + BK < DK)
            {
                cur ^= 1;
                stageW(cur, pf);
                __syncthreads();
            }
        }
        if (w_r < clen)
        {
            const float4 u0 = *reinterpret_cast<const float4*>(u_ptr + w_r * DV + v_blk + w_c0);
            const float4 uc = make_float4(u0.x - acc0, u0.y - acc1, u0.z - acc2, u0.w - acc3);
            *reinterpret_cast<float4*>(&sU[w_r][w_c0]) = uc;
            *reinterpret_cast<float4*>(u_ptr + w_r * DV + v_blk + w_c0) = uc;
        }
        else
        {
            *reinterpret_cast<float4*>(&sU[w_r][w_c0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        // Phase B: S = exp(g_end) * S + K_dec^T @ U_corr (double-buffered BK=16, 2x4 register tile).
        const float cdec = gm[2 * C];
        const float4 s0 = *reinterpret_cast<const float4*>(&sS[s_k0][w_c0]);
        const float4 s1 = *reinterpret_cast<const float4*>(&sS[s_k0 + 1][w_c0]);
        float sr00 = s0.x * cdec, sr01 = s0.y * cdec, sr02 = s0.z * cdec, sr03 = s0.w * cdec;
        float sr10 = s1.x * cdec, sr11 = s1.y * cdec, sr12 = s1.z * cdec, sr13 = s1.w * cdec;
        auto loadK = [&](int jb, float4& v0, float4& v1) __attribute__((always_inline)) {
            const int r0 = tid >> 5;
            const int k4 = (tid & 31) * 4;
            if (jb + r0 < clen)
            {
                const float kd = gm[C + jb + r0];
                v0 = *reinterpret_cast<const float4*>(
                    K + static_cast<size_t>(t0 + jb + r0) * static_cast<size_t>(qk_stride) + static_cast<size_t>(h) * DK + k4);
                v0.x *= kd; v0.y *= kd; v0.z *= kd; v0.w *= kd;
            }
            else
            {
                v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (jb + r0 + 8 < clen)
            {
                const float kd = gm[C + jb + r0 + 8];
                v1 = *reinterpret_cast<const float4*>(
                    K + static_cast<size_t>(t0 + jb + r0 + 8) * static_cast<size_t>(qk_stride) + static_cast<size_t>(h) * DK + k4);
                v1.x *= kd; v1.y *= kd; v1.z *= kd; v1.w *= kd;
            }
            else
            {
                v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        };
        auto stageK = [&](int buf, float4 v0, float4 v1) __attribute__((always_inline)) {
            const int r0 = tid >> 5;
            const int k4 = (tid & 31) * 4;
            *reinterpret_cast<float4*>(&sXt[buf][r0][k4]) = v0;
            *reinterpret_cast<float4*>(&sXt[buf][r0 + 8][k4]) = v1;
        };
        float4 k0v, k1v;
        loadK(0, k0v, k1v);
        stageK(0, k0v, k1v);
        __syncthreads();
        cur = 0;
        for (int jb = 0; jb < clen; jb += BK)
        {
            if (jb + BK < clen)
                loadK(jb + BK, k0v, k1v);
            const int jlim = min(BK, clen - jb);
            #pragma unroll 4
            for (int j = 0; j < jlim; ++j)
            {
                const float2 k2 = *reinterpret_cast<const float2*>(&sXt[cur][j][s_k0]);
                const float4 u4 = *reinterpret_cast<const float4*>(&sU[jb + j][w_c0]);
                sr00 = fmaf(k2.x, u4.x, sr00); sr01 = fmaf(k2.x, u4.y, sr01);
                sr02 = fmaf(k2.x, u4.z, sr02); sr03 = fmaf(k2.x, u4.w, sr03);
                sr10 = fmaf(k2.y, u4.x, sr10); sr11 = fmaf(k2.y, u4.y, sr11);
                sr12 = fmaf(k2.y, u4.z, sr12); sr13 = fmaf(k2.y, u4.w, sr13);
            }
            if (jb + BK < clen)
            {
                cur ^= 1;
                stageK(cur, k0v, k1v);
                __syncthreads();
            }
        }
        *reinterpret_cast<float4*>(&sS[s_k0][w_c0]) = make_float4(sr00, sr01, sr02, sr03);
        *reinterpret_cast<float4*>(&sS[s_k0 + 1][w_c0]) = make_float4(sr10, sr11, sr12, sr13);
        __syncthreads();
    }

    // Store final ValueMajorKeyContiguous state sS[k][v] -> S_out[v, k].
    if constexpr (Access == GdnRecurrenceEndpointAccess::VectorAligned)
    {
        for (int idx = tid; idx < BV * (DK / 4); idx += 256)
        {
            const int v = idx >> 5;
            const int k4 = (idx & 31) * 4;
            *reinterpret_cast<float4*>(S_out + static_cast<size_t>(v_blk + v) * DK + k4) =
                make_float4(sS[k4 + 0][v], sS[k4 + 1][v], sS[k4 + 2][v], sS[k4 + 3][v]);
        }
    }
    else
    {
        for (int idx = tid; idx < BV * DK; idx += 256)
        {
            const int v = idx / DK;
            const int k = idx % DK;
            S_out[static_cast<size_t>(v_blk + v) * DK + k] = sS[k][v];
        }
    }
}

/**
 * @brief Stage 3 of chunkwise WY GDN prefill: 100% chunk-parallel output synthesis.
 *
 * Computes O[cid] = expG * (Q @ S_hist[cid]) + QKT @ U_corr[cid] using a 4x4
 * register-tiled double-buffered BK=16 GEMM across (head, chunk, v_half) CTAs.
 */
__global__ __launch_bounds__(256, 3)
void rocm_gdn_wy_output_parallel_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ S_hist,
    const float* __restrict__ QKT_in,
    const float* __restrict__ U_in,
    const float* __restrict__ G_meta,
    float* __restrict__ output,
    const int* __restrict__ length_owner,
    int seq_len,
    int n_heads)
{
    constexpr int C = kROCmGdnWyChunkSize;
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int BN = 64;
    constexpr int BK = 16;
    const int h = static_cast<int>(blockIdx.x);
    const int cid = static_cast<int>(blockIdx.y);
    const int v_blk = static_cast<int>(blockIdx.z) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int raw_live = length_owner ? *length_owner : seq_len;
    const int live_len = max(0, min(seq_len, raw_live));
    const int t0 = cid * C;
    const int clen = min(C, live_len - t0);
    if (clen <= 0)
        return;

    const int qk_stride = n_heads * DK;
    const int v_stride = n_heads * DV;
    const size_t ch_idx = static_cast<size_t>(cid) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
    const float* sh_src = S_hist + ch_idx * static_cast<size_t>(DK * DV);
    const float* qkt_src = QKT_in + ch_idx * static_cast<size_t>(C * C);
    const float* u_src = U_in + ch_idx * static_cast<size_t>(C * DV);
    const float* gm = G_meta + ch_idx * static_cast<size_t>(kROCmGdnWyGMetaStride);

    __shared__ __align__(16) float sA[2][BK][68];
    __shared__ __align__(16) float sB[2][BK][68];

    const int grp = tid >> 6;
    const int lane = tid & 63;
    const int r0 = ((grp & 1) * 8 + (lane & 7)) * 4;
    const int c0 = ((grp >> 1) * 8 + (lane >> 3)) * 4;

    float acc[4][4]{};
    auto loadQS = [&](int kb, float4& qv, float4& sv) __attribute__((always_inline)) {
        const int r = tid >> 2;
        const int k4 = (tid & 3) * 4;
        qv = (r < clen)
            ? *reinterpret_cast<const float4*>(
                Q + static_cast<size_t>(t0 + r) * static_cast<size_t>(qk_stride) + static_cast<size_t>(h) * DK + kb + k4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int sr = tid >> 4;
        const int sc4 = (tid & 15) * 4;
        sv = *reinterpret_cast<const float4*>(sh_src + (kb + sr) * DV + v_blk + sc4);
    };
    auto stageQS = [&](int buf, float4 qv, float4 sv) __attribute__((always_inline)) {
        const int r = tid >> 2;
        const int k4 = (tid & 3) * 4;
        sA[buf][k4 + 0][r] = qv.x; sA[buf][k4 + 1][r] = qv.y; sA[buf][k4 + 2][r] = qv.z; sA[buf][k4 + 3][r] = qv.w;
        const int sr = tid >> 4;
        const int sc4 = (tid & 15) * 4;
        *reinterpret_cast<float4*>(&sB[buf][sr][sc4]) = sv;
    };
    float4 pq, ps;
    loadQS(0, pq, ps);
    stageQS(0, pq, ps);
    __syncthreads();
    int cur = 0;
    for (int kb = 0; kb < DK; kb += BK)
    {
        if (kb + BK < DK)
            loadQS(kb + BK, pq, ps);
        #pragma unroll 2
        for (int k = 0; k < BK; ++k)
        {
            const float4 a4 = *reinterpret_cast<const float4*>(&sA[cur][k][r0]);
            const float4 b4 = *reinterpret_cast<const float4*>(&sB[cur][k][c0]);
            const float a[4] = {a4.x, a4.y, a4.z, a4.w};
            const float b[4] = {b4.x, b4.y, b4.z, b4.w};
            #pragma unroll
            for (int di = 0; di < 4; ++di)
                #pragma unroll
                for (int dj = 0; dj < 4; ++dj)
                    acc[di][dj] = fmaf(a[di], b[dj], acc[di][dj]);
        }
        if (kb + BK < DK)
        {
            cur ^= 1;
            stageQS(cur, pq, ps);
            __syncthreads();
        }
    }
    #pragma unroll
    for (int di = 0; di < 4; ++di)
    {
        const float eg = (r0 + di < clen) ? gm[r0 + di] : 0.0f;
        #pragma unroll
        for (int dj = 0; dj < 4; ++dj)
            acc[di][dj] *= eg;
    }

    auto loadMU = [&](int jb, float4& mv, float4& uv) __attribute__((always_inline)) {
        const int r = tid >> 2;
        const int j4 = (tid & 3) * 4;
        mv = (r < clen) ? *reinterpret_cast<const float4*>(qkt_src + r * C + jb + j4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int ur = tid >> 4;
        const int uc4 = (tid & 15) * 4;
        uv = (jb + ur < clen)
            ? *reinterpret_cast<const float4*>(u_src + (jb + ur) * DV + v_blk + uc4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    __syncthreads();
    loadMU(0, pq, ps);
    stageQS(0, pq, ps);
    __syncthreads();
    cur = 0;
    for (int jb = 0; jb < clen; jb += BK)
    {
        if (jb + BK < clen)
            loadMU(jb + BK, pq, ps);
        const int jlim = min(BK, clen - jb);
        #pragma unroll 2
        for (int j = 0; j < jlim; ++j)
        {
            const float4 a4 = *reinterpret_cast<const float4*>(&sA[cur][j][r0]);
            const float4 b4 = *reinterpret_cast<const float4*>(&sB[cur][j][c0]);
            const float a[4] = {a4.x, a4.y, a4.z, a4.w};
            const float b[4] = {b4.x, b4.y, b4.z, b4.w};
            #pragma unroll
            for (int di = 0; di < 4; ++di)
                #pragma unroll
                for (int dj = 0; dj < 4; ++dj)
                    acc[di][dj] = fmaf(a[di], b[dj], acc[di][dj]);
        }
        if (jb + BK < clen)
        {
            cur ^= 1;
            stageQS(cur, pq, ps);
            __syncthreads();
        }
    }
    #pragma unroll
    for (int di = 0; di < 4; ++di)
    {
        if (r0 + di < clen)
        {
            *reinterpret_cast<float4*>(
                output + static_cast<size_t>(t0 + r0 + di) * static_cast<size_t>(v_stride) +
                static_cast<size_t>(h) * DV + v_blk + c0) =
                make_float4(acc[di][0], acc[di][1], acc[di][2], acc[di][3]);
        }
    }
}

/**
 * @brief Enqueue the 3-stage chunkwise parallel WY prefill pipeline for ValueMajor DK=DV=128.
 */
template <GdnRecurrenceEndpointAccess Access>
bool enqueueGdnWYPrefill128(const llaminar2::gdn::PlanarRecurrenceInput& p, hipStream_t hs)
{
    constexpr int C = kROCmGdnWyChunkSize;
    constexpr int DK = 128;
    constexpr int DV = 128;
    const int seq_len = p.rows.rowsPerRequest();
    const int n_heads = p.heads;
    const int nc = (seq_len + C - 1) / C;
    const size_t ch_total = static_cast<size_t>(nc) * static_cast<size_t>(n_heads);

    float* d_W = p.wy_workspace;
    float* d_U = d_W + ch_total * static_cast<size_t>(C * DK);
    float* d_QKT = d_U + ch_total * static_cast<size_t>(C * DV);
    float* d_Sh = d_QKT + ch_total * static_cast<size_t>(C * C);
    float* d_G = d_Sh + ch_total * static_cast<size_t>(DK * DV);

    hipLaunchKernelGGL(
        rocm_gdn_wy_prep64_kernel,
        dim3(n_heads, nc, 1), dim3(256), 0, hs,
        p.query, p.key, p.value, p.alpha, p.beta_raw, p.A_log, p.dt_bias,
        d_W, d_U, d_QKT, d_G, p.rows.lengthOwner(), seq_len, n_heads);
    if (hipGetLastError() != hipSuccess)
        return false;

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(rocm_gdn_wy_state_only_bv16_kernel<Access>),
        dim3(n_heads, DV / 16, 1), dim3(256), 0, hs,
        p.key, d_W, d_U, d_G, d_Sh, p.initial_state, p.updated_state,
        p.rows.lengthOwner(), seq_len, n_heads);
    if (hipGetLastError() != hipSuccess)
        return false;

    hipLaunchKernelGGL(
        rocm_gdn_wy_output_parallel_kernel,
        dim3(n_heads, nc, DV / 64), dim3(256), 0, hs,
        p.query, d_Sh, d_QKT, d_U, d_G, p.output,
        p.rows.lengthOwner(), seq_len, n_heads);
    return hipGetLastError() == hipSuccess;
}
} // anonymous namespace
