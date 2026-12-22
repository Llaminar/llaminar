/**
 * @file ROCmGatedDeltaNetWYPrefill.hip.inc
 * @brief Chunkwise parallel WY Gated DeltaNet prefill kernels (C=64, DK=DV=128) for ROCm.
 *
 * Replaces the O(M) serial per-token state loop on long prefill buckets (M >= 192)
 * with two fully capture-safe, zero-spill FP32 kernels operating on ValueMajorKeyContiguous
 * state storage and pre-normalized/scaled Q, K planes:
 *   1. rocm_gdn_wy_prep64_kernel: parallel per-(head, chunk) Gram matrices (K@K^T, Q@K^T),
 *      parallel inclusive decay scan, 3-level block-triangular inversion of (I + L),
 *      and WY factor materialization W = L^-1 (beta * expG * K), U0 = L^-1 (beta * V).
 *   2. rocm_gdn_wy_fused_carry_output_bv16_kernel: zero-S_hist BV=16 256-thread fused
 *      inter-chunk carry and output synthesis that emits O_c = expG * (Q @ S_c) + M_c @ U_corr
 *      (strictly over j <= i, eliding 2,016/4,096 dead upper-triangle products) while S_c and
 *      U_corr are LDS-resident, before updating S_{c+1} = exp(g_end) * S_c + K_dec^T @ U_corr.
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
 * @brief Stage 2 of chunkwise WY GDN prefill: zero-S_hist fused inter-chunk carry and readout.
 *
 * Emits O_c = expG * (Q @ S_c) + QKT @ U_corr while incoming S_c and U_corr = U0 - W @ S_c
 * are LDS-resident (eliminating all S_hist and U_corr global round-trips, the separate Stage 3
 * launch, and all 2,016/4,096 dead upper-triangle M_c @ U_corr products), then propagates
 * S_{c+1} = exp(g_end) * S_c + K_dec^T @ U_corr and stores final ValueMajorKeyContiguous state.
 */
template <GdnRecurrenceEndpointAccess Access>
__global__ __launch_bounds__(256, 3)
void rocm_gdn_wy_fused_carry_output_bv8_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ W_in,
    const float* __restrict__ U0_in,
    const float* __restrict__ QKT_in,
    const float* __restrict__ G_meta,
    const float* __restrict__ S_in_all,
    float* __restrict__ S_out_all,
    float* __restrict__ output,
    const int* __restrict__ length_owner,
    int seq_len,
    int n_heads)
{
    constexpr int C = kROCmGdnWyChunkSize;
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int BV = 8;
    const int h = static_cast<int>(blockIdx.x);
    const int v_blk = static_cast<int>(blockIdx.y) * BV;
    const int tid = static_cast<int>(threadIdx.x);
    const int raw_live = length_owner ? *length_owner : seq_len;
    const int live_len = max(0, min(seq_len, raw_live));
    const int qk_stride = n_heads * DK;
    const int v_stride = n_heads * DV;
    const float* S_in = S_in_all + static_cast<size_t>(h) * DV * DK;
    float* S_out = S_out_all + static_cast<size_t>(h) * DV * DK;

    union alignas(16) WyFusedShared
    {
        struct
        {
            alignas(16) float sS[DK][BV];          //  4,096 B (BV=8 -> 2x CTA parallelism)
            alignas(16) float2 sWQ[2][16][68];     // 17,408 B (BK=16 packed {W, Q}, 0 bank conflicts)
        } a; // 21,504 B == 42 * 512 B (3 CTAs/CU on gfx906!)
        struct
        {
            alignas(16) float2 sU[C][5];           //  2,560 B (U_corr[64][8] padded to 10 floats = 5 float2)
            union
            {
                alignas(16) float sQKT[C][65];     // 16,640 B (lower-tri M_c[64][65], 0 bank conflicts)
                alignas(16) float4 sK[2][16][32];  // 16,384 B (double-buffered BJ=16 K_dec)
            };
        } b; // 19,200 B <= 21,504 B
    };
    __shared__ WyFusedShared smem;

    // Load initial ValueMajorKeyContiguous state S_in[v, k] -> sS[k][v].
    const int sv_io = tid >> 5;
    const int sk4_io = (tid & 31) * 4;
    if constexpr (Access == GdnRecurrenceEndpointAccess::VectorAligned)
    {
        const float4 sv = *reinterpret_cast<const float4*>(S_in + static_cast<size_t>(v_blk + sv_io) * DK + sk4_io);
        smem.a.sS[sk4_io + 0][sv_io] = sv.x; smem.a.sS[sk4_io + 1][sv_io] = sv.y;
        smem.a.sS[sk4_io + 2][sv_io] = sv.z; smem.a.sS[sk4_io + 3][sv_io] = sv.w;
    }
    else
    {
        for (int idx = tid; idx < BV * DK; idx += 256)
        {
            const int v = idx / DK;
            const int k = idx % DK;
            smem.a.sS[k][v] = S_in[static_cast<size_t>(v_blk + v) * DK + k];
        }
    }
    __syncthreads();

    const int pair = tid >> 3;
    const int vc = tid & 7;
    const int r_lo = pair;
    const int r_hi = (C - 1) - pair;
    const int kp = tid >> 2;
    const int bvc = tid & 3;
    const int nchunks = (live_len + C - 1) / C;

    #pragma clang loop unroll(disable)
    for (int cid = 0; cid < nchunks; ++cid)
    {
        const int t0 = cid * C;
        const int clen = min(C, live_len - t0);
        const size_t ch_idx = static_cast<size_t>(cid) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
        const float* w_src = W_in + ch_idx * static_cast<size_t>(C * DK);
        const float* u0_src = U0_in + ch_idx * static_cast<size_t>(C * DV);
        const float* qkt_src = QKT_in + ch_idx * static_cast<size_t>(C * C);
        const float* gm = G_meta + ch_idx * static_cast<size_t>(kROCmGdnWyGMetaStride);

        // Phase A: Joint W @ S and Q @ S (double-buffered BK=16 packed float2 sWQ, exact sequential k=0..127!).
        auto loadWQ16 = [&](int kb, float4& wv, float4& qv) __attribute__((always_inline)) {
            const int r = tid >> 2;
            const int k4 = (tid & 3) * 4;
            if (r < clen)
            {
                wv = *reinterpret_cast<const float4*>(w_src + r * DK + kb + k4);
                qv = *reinterpret_cast<const float4*>(
                    Q + static_cast<size_t>(t0 + r) * static_cast<size_t>(qk_stride) +
                    static_cast<size_t>(h) * DK + kb + k4);
            }
            else
            {
                wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        };
        auto stageWQ16 = [&](int buf, float4 wv, float4 qv) __attribute__((always_inline)) {
            const int r = tid >> 2;
            const int k4 = (tid & 3) * 4;
            smem.a.sWQ[buf][k4 + 0][r] = make_float2(wv.x, qv.x);
            smem.a.sWQ[buf][k4 + 1][r] = make_float2(wv.y, qv.y);
            smem.a.sWQ[buf][k4 + 2][r] = make_float2(wv.z, qv.z);
            smem.a.sWQ[buf][k4 + 3][r] = make_float2(wv.w, qv.w);
        };
        float4 pw{}, pq{};
        loadWQ16(0, pw, pq);
        stageWQ16(0, pw, pq);
        __syncthreads();
        int cur = 0;

        float a_lo = 0.0f, o_lo = 0.0f, a_hi = 0.0f, o_hi = 0.0f;
        #pragma unroll 1
        for (int kb = 0; kb < DK; kb += 16)
        {
            if (kb + 16 < DK)
                loadWQ16(kb + 16, pw, pq);
            #pragma unroll 4
            for (int k = 0; k < 16; ++k)
            {
                const float sv = smem.a.sS[kb + k][vc];
                const float2 wq_lo = smem.a.sWQ[cur][k][r_lo];
                const float2 wq_hi = smem.a.sWQ[cur][k][r_hi];
                a_lo = fmaf(wq_lo.x, sv, a_lo);
                o_lo = fmaf(wq_lo.y, sv, o_lo);
                a_hi = fmaf(wq_hi.x, sv, a_hi);
                o_hi = fmaf(wq_hi.y, sv, o_hi);
            }
            if (kb + 16 < DK)
            {
                cur ^= 1;
                stageWQ16(cur, pw, pq);
                __syncthreads();
            }
        }

        float u_lo = 0.0f, u_hi = 0.0f;
        if (r_lo < clen)
        {
            u_lo = u0_src[r_lo * DV + v_blk + vc] - a_lo;
            o_lo *= gm[r_lo];
        }
        if (r_hi < clen)
        {
            u_hi = u0_src[r_hi * DV + v_blk + vc] - a_hi;
            o_hi *= gm[r_hi];
        }

        // Snapshot incoming S into 4 VGPRs before overlaying smem.a with smem.b.
        const float cdec = gm[2 * C];
        const float2 s0 = reinterpret_cast<const float2*>(smem.a.sS[kp * 2 + 0])[bvc];
        const float2 s1 = reinterpret_cast<const float2*>(smem.a.sS[kp * 2 + 1])[bvc];
        float sr00 = s0.x * cdec, sr01 = s0.y * cdec;
        float sr10 = s1.x * cdec, sr11 = s1.y * cdec;
        __syncthreads();

        // Phase O: Resident U_corr + 100%-balanced lower-triangular M_c @ U_corr (skips 2,016/4,096 dead products!).
        auto* sUf = reinterpret_cast<float (*)[10]>(smem.b.sU);
        sUf[r_lo][vc] = u_lo;
        sUf[r_hi][vc] = u_hi;
        {
            const int qkt_c4 = tid & 15;
            const int qkt_r0 = tid >> 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p)
            {
                const int r = qkt_r0 + p * 16;
                if (r < clen && (qkt_c4 * 4) <= r)
                {
                    const float4 m4 = *reinterpret_cast<const float4*>(qkt_src + r * C + qkt_c4 * 4);
                    smem.b.sQKT[r][qkt_c4 * 4 + 0] = m4.x;
                    smem.b.sQKT[r][qkt_c4 * 4 + 1] = m4.y;
                    smem.b.sQKT[r][qkt_c4 * 4 + 2] = m4.z;
                    smem.b.sQKT[r][qkt_c4 * 4 + 3] = m4.w;
                }
            }
        }
        __syncthreads();

        if (clen == C)
        {
            #pragma unroll 4
            for (int step = 0; step < C; ++step)
            {
                const bool is_lo = (step <= r_lo);
                const int row = is_lo ? r_lo : r_hi;
                const int j = is_lo ? step : (step - r_lo - 1);
                const float m = smem.b.sQKT[row][j];
                const float u = sUf[j][vc];
                float acc = is_lo ? o_lo : o_hi;
                acc = fmaf(m, u, acc);
                o_lo = is_lo ? acc : o_lo;
                o_hi = is_lo ? o_hi : acc;
            }
            o_hi = fmaf(smem.b.sQKT[r_hi][r_hi], sUf[r_hi][vc], o_hi);
            output[static_cast<size_t>(t0 + r_lo) * static_cast<size_t>(v_stride) +
                   static_cast<size_t>(h) * DV + v_blk + vc] = o_lo;
            output[static_cast<size_t>(t0 + r_hi) * static_cast<size_t>(v_stride) +
                   static_cast<size_t>(h) * DV + v_blk + vc] = o_hi;
        }
        else
        {
            if (r_lo < clen)
            {
                for (int j = 0; j <= r_lo; ++j)
                    o_lo = fmaf(smem.b.sQKT[r_lo][j], sUf[j][vc], o_lo);
                output[static_cast<size_t>(t0 + r_lo) * static_cast<size_t>(v_stride) +
                       static_cast<size_t>(h) * DV + v_blk + vc] = o_lo;
            }
            if (r_hi < clen)
            {
                for (int j = 0; j <= r_hi; ++j)
                    o_hi = fmaf(smem.b.sQKT[r_hi][j], sUf[j][vc], o_hi);
                output[static_cast<size_t>(t0 + r_hi) * static_cast<size_t>(v_stride) +
                       static_cast<size_t>(h) * DV + v_blk + vc] = o_hi;
            }
        }

        // Phase B: S = exp(g_end) * S + K_dec^T @ U_corr (zero-stall double-buffered BJ=16, 2x2 register tile).
        // Defer `kd` multiply into stageK16 so global_load_dwordx4 overlaps the j-loop without vmcnt(0) stalls.
        const int kr0 = tid >> 5;
        const int kk4 = tid & 31;
        auto loadK16Raw = [&](int jb, float4& v0, float4& v1, float& kd0, float& kd1) __attribute__((always_inline)) {
            if (jb + kr0 < clen)
            {
                kd0 = gm[C + jb + kr0];
                v0 = *reinterpret_cast<const float4*>(
                    K + static_cast<size_t>(t0 + jb + kr0) * static_cast<size_t>(qk_stride) + static_cast<size_t>(h) * DK + kk4 * 4);
            }
            else
            {
                kd0 = 0.0f;
                v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (jb + kr0 + 8 < clen)
            {
                kd1 = gm[C + jb + kr0 + 8];
                v1 = *reinterpret_cast<const float4*>(
                    K + static_cast<size_t>(t0 + jb + kr0 + 8) * static_cast<size_t>(qk_stride) + static_cast<size_t>(h) * DK + kk4 * 4);
            }
            else
            {
                kd1 = 0.0f;
                v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        };
        auto stageK16 = [&](int buf, const float4& v0, const float4& v1, float kd0, float kd1) __attribute__((always_inline)) {
            smem.b.sK[buf][kr0][kk4] = make_float4(v0.x * kd0, v0.y * kd0, v0.z * kd0, v0.w * kd0);
            smem.b.sK[buf][kr0 + 8][kk4] = make_float4(v1.x * kd1, v1.y * kd1, v1.z * kd1, v1.w * kd1);
        };
        float4 k0v{}, k1v{};
        float kd0 = 0.0f, kd1 = 0.0f;
        loadK16Raw(0, k0v, k1v, kd0, kd1);
        __syncthreads();
        stageK16(0, k0v, k1v, kd0, kd1);
        __syncthreads();
        cur = 0;
        #pragma unroll 1
        for (int jb = 0; jb < clen; jb += 16)
        {
            if (jb + 16 < clen)
                loadK16Raw(jb + 16, k0v, k1v, kd0, kd1);
            const int jlim = min(16, clen - jb);
            #pragma unroll 4
            for (int j = 0; j < jlim; ++j)
            {
                const float2 k2 = reinterpret_cast<const float2*>(smem.b.sK[cur][j])[kp];
                const float2 u2 = smem.b.sU[jb + j][bvc];
                sr00 = fmaf(k2.x, u2.x, sr00); sr01 = fmaf(k2.x, u2.y, sr01);
                sr10 = fmaf(k2.y, u2.x, sr10); sr11 = fmaf(k2.y, u2.y, sr11);
            }
            if (jb + 16 < clen)
            {
                cur ^= 1;
                stageK16(cur, k0v, k1v, kd0, kd1);
                __syncthreads();
            }
        }
        __syncthreads();
        reinterpret_cast<float2*>(smem.a.sS[kp * 2 + 0])[bvc] = make_float2(sr00, sr01);
        reinterpret_cast<float2*>(smem.a.sS[kp * 2 + 1])[bvc] = make_float2(sr10, sr11);
        __syncthreads();
    }

    // Store final ValueMajorKeyContiguous state sS[k][v] -> S_out[v, k].
    if constexpr (Access == GdnRecurrenceEndpointAccess::VectorAligned)
    {
        *reinterpret_cast<float4*>(S_out + static_cast<size_t>(v_blk + sv_io) * DK + sk4_io) =
            make_float4(smem.a.sS[sk4_io + 0][sv_io], smem.a.sS[sk4_io + 1][sv_io],
                        smem.a.sS[sk4_io + 2][sv_io], smem.a.sS[sk4_io + 3][sv_io]);
    }
    else
    {
        for (int idx = tid; idx < BV * DK; idx += 256)
        {
            const int v = idx / DK;
            const int k = idx % DK;
            S_out[static_cast<size_t>(v_blk + v) * DK + k] = smem.a.sS[k][v];
        }
    }
}

/**
 * @brief Enqueue the 2-stage zero-S_hist chunkwise parallel WY prefill pipeline for ValueMajor DK=DV=128.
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
    float* d_G = d_QKT + ch_total * static_cast<size_t>(C * C);

    hipLaunchKernelGGL(
        rocm_gdn_wy_prep64_kernel,
        dim3(n_heads, nc, 1), dim3(256), 0, hs,
        p.query, p.key, p.value, p.alpha, p.beta_raw, p.A_log, p.dt_bias,
        d_W, d_U, d_QKT, d_G, p.rows.lengthOwner(), seq_len, n_heads);
    if (hipGetLastError() != hipSuccess)
        return false;

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(rocm_gdn_wy_fused_carry_output_bv8_kernel<Access>),
        dim3(n_heads, DV / 8, 1), dim3(256), 0, hs,
        p.query, p.key, d_W, d_U, d_QKT, d_G, p.initial_state, p.updated_state, p.output,
        p.rows.lengthOwner(), seq_len, n_heads);
    return hipGetLastError() == hipSuccess;
}
} // anonymous namespace
