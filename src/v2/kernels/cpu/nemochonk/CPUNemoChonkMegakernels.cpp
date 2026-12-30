/**
 * @file CPUNemoChonkMegakernels.cpp
 * @brief Exact CPU/OpenMP implementation of all four NemoChonk megakernel families.
 */
#include "CPUNemoChonkMegakernels.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../common/DeviceFP32NumericalContract.h"
#include "../../../tensors/MXFP4Format.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace llaminar2::cpu::nemochonk
{
    namespace
    {
        using namespace llaminar2::nemochonk;

        inline float fp16ToFloat(uint16_t bits) noexcept
        {
            const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
            const uint32_t exp = (bits >> 10) & 0x1Fu;
            const uint32_t mant = bits & 0x3FFu;
            uint32_t f32 = 0;
            if (exp == 0)
            {
                if (mant == 0)
                    f32 = sign;
                else
                {
                    float val = static_cast<float>(mant) * (1.0f / 16777216.0f);
                    return sign ? -val : val;
                }
            }
            else if (exp == 31)
            {
                f32 = sign | 0x7F800000u | (mant << 13);
            }
            else
            {
                f32 = sign | ((exp + 112u) << 23) | (mant << 13);
            }
            float out = 0.0f;
            std::memcpy(&out, &f32, sizeof(float));
            return out;
        }

        inline float bf16ToFloat(uint16_t bits) noexcept
        {
            const uint32_t f32 = static_cast<uint32_t>(bits) << 16;
            float out = 0.0f;
            std::memcpy(&out, &f32, sizeof(float));
            return out;
        }

        inline float clampedReluSqr(float x, float limit) noexcept
        {
            if (limit > 0.0f)
                x = std::tanh(x / limit) * limit;
            const float r = x > 0.0f ? x : 0.0f;
            return r * r;
        }

        inline float silu(float x) noexcept
        {
            return x / (1.0f + std::exp(-x));
        }

        inline float softplus(float x) noexcept
        {
            if (x > 20.0f)
                return x;
            return std::log1p(std::exp(x));
        }

        void rmsNormRow(const float *in, const float *gamma, float *out, int dim, float eps) noexcept
        {
            double ss = 0.0;
            for (int i = 0; i < dim; ++i)
                ss += static_cast<double>(in[i]) * static_cast<double>(in[i]);
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
            for (int i = 0; i < dim; ++i)
                out[i] = in[i] * inv * gamma[i];
        }

        void layerNormRow(const float *in, const float *gamma, const float *beta, float *out, int dim, float eps) noexcept
        {
            double mean = 0.0;
            for (int i = 0; i < dim; ++i)
                mean += static_cast<double>(in[i]);
            mean /= static_cast<double>(dim);
            double var = 0.0;
            for (int i = 0; i < dim; ++i)
            {
                const double d = static_cast<double>(in[i]) - mean;
                var += d * d;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(var / dim) + eps);
            const float mf = static_cast<float>(mean);
            for (int i = 0; i < dim; ++i)
                out[i] = (in[i] - mf) * inv * gamma[i] + beta[i];
        }

        void l2NormRow(float *vec, int dim, float eps) noexcept
        {
            double ss = 0.0;
            for (int i = 0; i < dim; ++i)
                ss += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
            const float scale = 1.0f / std::fmax(std::sqrt(static_cast<float>(ss)), eps);
            for (int i = 0; i < dim; ++i)
                vec[i] *= scale;
        }

        /** @brief Exact linear projection supporting FP32, FP16, BF16, and NativeQuantised Q8_0/MXFP4/Q4_0. */
        void matmulRows(const float *x, const MatrixDesc &w, float *y, int M, bool accumulate = false, float alpha = 1.0f)
        {
            const int N = w.rows;
            const int K = w.cols;
            if (N <= 0 || K <= 0 || M <= 0)
                return;

            if (w.encoding == MatrixEncoding::FP32)
            {
                const auto *wf = static_cast<const float *>(w.floating_data);
                auto do_fp32 = [&]() {
                    #pragma omp for schedule(static)
                    for (int m = 0; m < M; ++m)
                    {
                        const float *xm = x + static_cast<std::size_t>(m) * K;
                        float *ym = y + static_cast<std::size_t>(m) * N;
                        for (int n = 0; n < N; ++n)
                        {
                            const float *wn = wf + static_cast<std::size_t>(n) * K;
                            double acc = 0.0;
                            for (int k = 0; k < K; ++k)
                                acc += static_cast<double>(xm[k]) * static_cast<double>(wn[k]);
                            const float val = static_cast<float>(acc) * alpha;
                            ym[n] = accumulate ? (ym[n] + val) : val;
                        }
                    }
                };
                OMP_WORKSHARE_REGION(do_fp32);
                return;
            }
            if (w.encoding == MatrixEncoding::FP16 || w.encoding == MatrixEncoding::BF16)
            {
                const auto *wh = static_cast<const uint16_t *>(w.floating_data);
                const bool is_bf16 = (w.encoding == MatrixEncoding::BF16);
                auto do_fp16 = [&]() {
                    #pragma omp for schedule(static)
                    for (int m = 0; m < M; ++m)
                    {
                        const float *xm = x + static_cast<std::size_t>(m) * K;
                        float *ym = y + static_cast<std::size_t>(m) * N;
                        for (int n = 0; n < N; ++n)
                        {
                            const uint16_t *wn = wh + static_cast<std::size_t>(n) * K;
                            double acc = 0.0;
                            for (int k = 0; k < K; ++k)
                                acc += static_cast<double>(xm[k]) * static_cast<double>(is_bf16 ? bf16ToFloat(wn[k]) : fp16ToFloat(wn[k]));
                            const float val = static_cast<float>(acc) * alpha;
                            ym[n] = accumulate ? (ym[n] + val) : val;
                        }
                    }
                };
                OMP_WORKSHARE_REGION(do_fp16);
                return;
            }

            // NativeQuantised CPU exact path (Q8_0=19, MXFP4=25, Q4_0=0)
            const auto &d = w.nq;
            const uint32_t nb = d.blocks_per_row;
            const auto *scales_u16 = static_cast<const uint16_t *>(d.scales);
            const auto *scales_u8 = static_cast<const uint8_t *>(d.scales);
            auto do_nq = [&]() {
                #pragma omp for schedule(static)
                for (int m = 0; m < M; ++m)
                {
                    const float *xm = x + static_cast<std::size_t>(m) * K;
                    float *ym = y + static_cast<std::size_t>(m) * N;
                    for (int n = 0; n < N; ++n)
                    {
                        float sum = 0.0f;
                        for (uint32_t b = 0; b < nb; ++b)
                        {
                            const std::size_t linear = static_cast<std::size_t>(b) * N + n;
                            const float *xb = xm + static_cast<std::size_t>(b) * 32u;
                            if (d.codebook_id == 19u)
                            {
                                const float sc = fp16ToFloat(scales_u16[linear]);
                                const auto *q = reinterpret_cast<const int8_t *>(d.payload + linear * 32u);
                                float bdot = 0.0f;
                                for (int i = 0; i < 32; ++i)
                                    bdot += xb[i] * static_cast<float>(q[i]);
                                sum += bdot * sc;
                            }
                            else if (d.codebook_id == 25u)
                            {
                                // MXFP4: 1-byte E8M0 scale plane (or FP16) + 16 nibble bytes
                                const uint8_t e = scales_u8[linear];
                                const uint32_t bits = (e >= 2u) ? (static_cast<uint32_t>(e - 1u) << 23) : 0u;
                                float sc = 0.0f;
                                std::memcpy(&sc, &bits, sizeof(float));
                                const uint8_t *qs = d.payload + linear * 16u;
                                float bdot = 0.0f;
                                for (int i = 0; i < 16; ++i)
                                {
                                    bdot += xb[i] * static_cast<float>(mxfp4::kValues[qs[i] & 0x0Fu]);
                                    bdot += xb[i + 16] * static_cast<float>(mxfp4::kValues[qs[i] >> 4]);
                                }
                                sum += bdot * sc;
                            }
                            else if (d.codebook_id == 0u)
                            {
                                const float sc = fp16ToFloat(scales_u16[linear]);
                                const uint8_t *qs = d.payload + linear * 16u;
                                float bdot = 0.0f;
                                for (int i = 0; i < 16; ++i)
                                {
                                    bdot += xb[i] * static_cast<float>(static_cast<int>(qs[i] & 0x0Fu) - 8);
                                    bdot += xb[i + 16] * static_cast<float>(static_cast<int>(qs[i] >> 4) - 8);
                                }
                                sum += bdot * sc;
                            }
                            else
                            {
                                throw std::invalid_argument("CPUNemoChonkMegakernels: unsupported NativeQuantised codebook " +
                                                            std::to_string(d.codebook_id));
                            }
                        }
                        const float val = sum * alpha;
                        ym[n] = accumulate ? (ym[n] + val) : val;
                    }
                }
            };
            OMP_WORKSHARE_REGION(do_nq);
        }

        void applyWideResWrite(float *streams, const float *mix, const float *write_w,
                               const float *update, int M, int H) noexcept
        {
            for (int m = 0; m < M; ++m)
            {
                float *sm = streams + static_cast<std::size_t>(m) * 3 * H;
                const float *um = update + static_cast<std::size_t>(m) * H;
                for (int c = 0; c < H; ++c)
                {
                    const float s0 = sm[0 * H + c];
                    const float s1 = sm[1 * H + c];
                    const float s2 = sm[2 * H + c];
                    const float u = um[c];
                    for (int d = 0; d < 3; ++d)
                    {
                        sm[d * H + c] = mix[d * 3 + 0] * s0 + mix[d * 3 + 1] * s1 + mix[d * 3 + 2] * s2 + write_w[d] * u;
                    }
                }
            }
        }

        void applyWideResReadNorm(const float *streams, const float *read_w, const float *norm_w,
                                  float *out, int M, int H, float eps) noexcept
        {
            const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
            for (int m = 0; m < M; ++m)
            {
                const float *sm = streams + static_cast<std::size_t>(m) * 3 * H;
                float *om = out + static_cast<std::size_t>(m) * H;
                for (int c = 0; c < H; ++c)
                    om[c] = w0 * sm[0 * H + c] + w1 * sm[1 * H + c] + w2 * sm[2 * H + c];
                rmsNormRow(om, norm_w, om, H, eps);
            }
        }

        void applyPrevEpilogue(const PrevEpilogueDesc &ep, float *streams, int M, int H)
        {
            if (ep.kind == PrevEpilogueKind::None)
                return;
            if (ep.kind == PrevEpilogueKind::InitWideResFromEmbed)
            {
                for (int m = 0; m < M; ++m)
                {
                    const float *src = ep.prev_ar_buf + static_cast<std::size_t>(m) * H;
                    float *dst = streams + static_cast<std::size_t>(m) * 3 * H;
                    std::memcpy(dst + 0 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                    std::memcpy(dst + 1 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                    std::memcpy(dst + 2 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                }
                return;
            }
            if (ep.kind == PrevEpilogueKind::PlainWideResWrite)
            {
                applyWideResWrite(streams, ep.hc_mix, ep.hc_write, ep.prev_ar_buf, M, H);
                return;
            }
            if (ep.kind == PrevEpilogueKind::MoELatentUpWideResWrite ||
                ep.kind == PrevEpilogueKind::MTPPlainResidualMoELatentUp)
            {
                const int D_latent = ep.latent_up.cols;
                const int stride = H + D_latent;
                std::vector<float> normed_latent(static_cast<std::size_t>(M) * D_latent);
                for (int m = 0; m < M; ++m)
                {
                    const float *routed_in = ep.prev_ar_buf + static_cast<std::size_t>(m) * stride + H;
                    rmsNormRow(routed_in, ep.routed_norm_w, normed_latent.data() + static_cast<std::size_t>(m) * D_latent,
                               D_latent, ep.rms_eps);
                }
                std::vector<float> ffn_out(static_cast<std::size_t>(M) * H);
                matmulRows(normed_latent.data(), ep.latent_up, ffn_out.data(), M);
                for (int m = 0; m < M; ++m)
                {
                    const float *shared = ep.prev_ar_buf + static_cast<std::size_t>(m) * stride;
                    float *dst = ffn_out.data() + static_cast<std::size_t>(m) * H;
                    for (int c = 0; c < H; ++c)
                        dst[c] += shared[c];
                }
                if (ep.kind == PrevEpilogueKind::MoELatentUpWideResWrite)
                {
                    applyWideResWrite(streams, ep.hc_mix, ep.hc_write, ffn_out.data(), M, H);
                }
                else
                {
                    for (int m = 0; m < M; ++m)
                    {
                        float *res = streams + static_cast<std::size_t>(m) * H;
                        const float *add = ffn_out.data() + static_cast<std::size_t>(m) * H;
                        for (int c = 0; c < H; ++c)
                            res[c] += add[c];
                    }
                }
            }
        }
    } // namespace

    void executeGDP(const GDPMegakernelInvocation &inv)
    {
        const GDPRequest only{.rows = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows,
            .conv_state = inv.conv_state, .ssm_state = inv.ssm_state};
        executeGDP(inv, {&only, 1});
    }

    void executeGDP(const GDPMegakernelInvocation &inv, std::span<const GDPRequest> requests)
    {
        const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        if (M <= 0)
            return;
        const int H = inv.d_model;
        const int hl = inv.h_local;
        const int dk = inv.d_k;
        const int dv = inv.d_v;
        const int q_dim = hl * dk;
        const int v_dim = hl * dv;
        const int local_ch = q_dim + 3 * (q_dim + v_dim);

        applyPrevEpilogue(inv.prev_epilogue, inv.streams, M, H);

        std::vector<float> cur(static_cast<std::size_t>(M) * H);
        applyWideResReadNorm(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur.data(), M, H, inv.rms_eps);
        if (inv.has_moe_shortcut)
            applyWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w, inv.shortcut_out, M, H, inv.rms_eps);

        std::vector<float> q_raw(static_cast<std::size_t>(M) * q_dim);
        std::vector<float> k_raw[3], v_raw[3];
        for (int p = 0; p < 3; ++p)
        {
            k_raw[p].resize(static_cast<std::size_t>(M) * q_dim);
            v_raw[p].resize(static_cast<std::size_t>(M) * v_dim);
        }
        std::vector<float> gate(static_cast<std::size_t>(M) * v_dim);
        std::vector<float> alpha(static_cast<std::size_t>(M) * hl);
        std::vector<float> beta[3];
        for (int p = 0; p < 3; ++p)
            beta[p].resize(static_cast<std::size_t>(M) * hl);

        matmulRows(cur.data(), inv.wq, q_raw.data(), M);
        for (int p = 0; p < 3; ++p)
        {
            matmulRows(cur.data(), inv.wk[p], k_raw[p].data(), M);
            matmulRows(cur.data(), inv.wv[p], v_raw[p].data(), M);
            matmulRows(cur.data(), inv.ssm_beta[p], beta[p].data(), M);
        }
        matmulRows(cur.data(), inv.wg, gate.data(), M);
        matmulRows(cur.data(), inv.ssm_alpha, alpha.data(), M);

        // Depthwise causal conv1d (k=4) + SiLU + 3-step Householder DeltaProduct recurrence
        auto conv_step = [&](int ch_offset, int width, const float *conv_w, float *data) {
            const std::size_t conv_stride = static_cast<std::size_t>(3) * local_ch;
            for (const auto &request : requests)
            for (int c = 0; c < width; ++c)
            {
                const int gc = ch_offset + c;
                float h0 = request.conv_state[0 * local_ch + gc];
                float h1 = request.conv_state[1 * local_ch + gc];
                float h2 = request.conv_state[2 * local_ch + gc];
                const float w0 = conv_w[c * 4 + 0];
                const float w1 = conv_w[c * 4 + 1];
                const float w2 = conv_w[c * 4 + 2];
                const float w3 = conv_w[c * 4 + 3];
                for (int t = request.first_row; t < request.first_row + request.rows; ++t)
                {
                    const float xt = data[static_cast<std::size_t>(t) * width + c];
                    const float y = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
                    data[static_cast<std::size_t>(t) * width + c] = silu(y);
                    h0 = h1;
                    h1 = h2;
                    h2 = xt;
                    if (inv.save_mtp_snapshot && inv.conv_snapshot)
                    {
                        float *snap_t = inv.conv_snapshot + static_cast<std::size_t>(t) * conv_stride;
                        snap_t[0 * local_ch + gc] = h0;
                        snap_t[1 * local_ch + gc] = h1;
                        snap_t[2 * local_ch + gc] = h2;
                    }
                }
                request.conv_state[0 * local_ch + gc] = h0;
                request.conv_state[1 * local_ch + gc] = h1;
                request.conv_state[2 * local_ch + gc] = h2;
            }
        };

        conv_step(0, q_dim, inv.conv_q_w, q_raw.data());
        for (int p = 0; p < 3; ++p)
            conv_step(q_dim + p * q_dim, q_dim, inv.conv_k_w[p], k_raw[p].data());
        for (int p = 0; p < 3; ++p)
            conv_step(4 * q_dim + p * v_dim, v_dim, inv.conv_v_w[p], v_raw[p].data());

        std::vector<float> gdp_out(static_cast<std::size_t>(M) * v_dim);
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));

        auto do_gdp = [&]() {
            #pragma omp for schedule(static)
            for (int head = 0; head < hl; ++head)
            for (const auto &request : requests)
            {
                float *S = request.ssm_state + static_cast<std::size_t>(head) * dk * dv;
                std::vector<float> proj(dv);
                for (int t = request.first_row; t < request.first_row + request.rows; ++t)
                {
                    float *qt = q_raw.data() + static_cast<std::size_t>(t) * q_dim + head * dk;
                    l2NormRow(qt, dk, 1e-6f);

                    float g = softplus(alpha[static_cast<std::size_t>(t) * hl + head] + inv.ssm_dt_bias[head]) * inv.ssm_a[head];
                    if (inv.decay_min < 0.0f)
                        g = std::fmax(inv.decay_min, std::fmin(0.0f, g));
                    const float decay = std::exp(g);
                    for (int i = 0; i < dk * dv; ++i)
                        S[i] *= decay;

                    for (int step = 0; step < 3; ++step)
                    {
                        float *kt = k_raw[step].data() + static_cast<std::size_t>(t) * q_dim + head * dk;
                        l2NormRow(kt, dk, 1e-6f);
                        const float *vt = v_raw[step].data() + static_cast<std::size_t>(t) * v_dim + head * dv;
                        const float bt = 1.0f / (1.0f + std::exp(-beta[step][static_cast<std::size_t>(t) * hl + head]));
                        std::fill(proj.begin(), proj.end(), 0.0f);
                        for (int d = 0; d < dk; ++d)
                        {
                            const float kd = kt[d];
                            const float *Sd = S + d * dv;
                            for (int v = 0; v < dv; ++v)
                                proj[v] += Sd[v] * kd;
                        }
                        for (int v = 0; v < dv; ++v)
                            proj[v] = (vt[v] - proj[v]) * bt;
                        for (int d = 0; d < dk; ++d)
                        {
                            const float kd = kt[d];
                            float *Sd = S + d * dv;
                            for (int v = 0; v < dv; ++v)
                                Sd[v] += kd * proj[v];
                        }
                    }

                    float *ot = gdp_out.data() + static_cast<std::size_t>(t) * v_dim + head * dv;
                    std::fill(ot, ot + dv, 0.0f);
                    for (int d = 0; d < dk; ++d)
                    {
                        const float qd = qt[d] * q_scale;
                        const float *Sd = S + d * dv;
                        for (int v = 0; v < dv; ++v)
                            ot[v] += Sd[v] * qd;
                    }
                    // Gate BEFORE per-head RMSNorm (NemoChonk exact order!)
                    const float *gt = gate.data() + static_cast<std::size_t>(t) * v_dim + head * dv;
                    for (int v = 0; v < dv; ++v)
                        ot[v] *= silu(gt[v]);
                    rmsNormRow(ot, inv.ssm_norm_w + head * dv, ot, dv, inv.rms_eps);
                    if (inv.save_mtp_snapshot && inv.ssm_snapshot)
                    {
                        const std::size_t ssm_layer_floats = static_cast<std::size_t>(hl) * dk * dv;
                        float *snap_s = inv.ssm_snapshot + static_cast<std::size_t>(t) * ssm_layer_floats +
                                        static_cast<std::size_t>(head) * dk * dv;
                        std::memcpy(snap_s, S, static_cast<std::size_t>(dk) * dv * sizeof(float));
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(do_gdp);

        matmulRows(gdp_out.data(), inv.wo, inv.mixer_out, M);
    }

    void restoreGDPSnapshotRow(
        float *conv_state,
        const float *conv_snapshot,
        std::size_t conv_floats,
        float *ssm_state,
        const float *ssm_snapshot,
        std::size_t ssm_floats,
        int row)
    {
        if (row < 0 || !conv_state || !conv_snapshot || !ssm_state || !ssm_snapshot)
            return;
        std::memcpy(conv_state, conv_snapshot + static_cast<std::size_t>(row) * conv_floats,
                    conv_floats * sizeof(float));
        std::memcpy(ssm_state, ssm_snapshot + static_cast<std::size_t>(row) * ssm_floats,
                    ssm_floats * sizeof(float));
    }

    void executeMQADSA(const MQADSAMegakernelInvocation &inv)
    {
        const int rows = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        const int past = inv.device_past_len ? *inv.device_past_len : inv.past_len;
        std::byte *const banks[] = {reinterpret_cast<std::byte *>(inv.kv_k_cache),
            reinterpret_cast<std::byte *>(inv.kv_v_cache), reinterpret_cast<std::byte *>(inv.idx_k_cache)};
        const auto bank = [&](int index, int width) { // A contiguous bank is one long page.
            return CPUPagedRows(&banks[index], 0, static_cast<std::size_t>(width) * sizeof(float),
                std::numeric_limits<int>::max(), past + rows, past);
        };
        const MQARequest only{.rows = rows, .key = bank(0, inv.head_dim), .value = bank(1, inv.head_dim),
            .index = bank(2, inv.idx_dim)};
        executeMQADSA(inv, {&only, 1});
        if (rows > 0 && inv.device_cached_tokens_mut)
        {
            const int next = *inv.device_cached_tokens_mut + rows;
            *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
            if (inv.device_ring_head_mut && inv.max_ctx > 0)
                *inv.device_ring_head_mut = (*inv.device_ring_head_mut + rows) % inv.max_ctx;
        }
    }

    void executeMQADSA(const MQADSAMegakernelInvocation &inv, std::span<const MQARequest> requests)
    {
        const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        if (M <= 0)
            return;
        const int H = inv.d_model;
        const int qh = inv.local_q_heads;
        const int hd = inv.head_dim;

        applyPrevEpilogue(inv.prev_epilogue, inv.streams, M, H);

        std::vector<float> cur(static_cast<std::size_t>(M) * H);
        if (inv.is_mtp_plain_residual)
        {
            for (int m = 0; m < M; ++m)
                rmsNormRow(inv.streams + static_cast<std::size_t>(m) * H, inv.attn_norm_w,
                           cur.data() + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
            if (inv.has_moe_shortcut)
            {
                for (int m = 0; m < M; ++m)
                    rmsNormRow(inv.streams + static_cast<std::size_t>(m) * H, inv.ffn_pre_exp_norm_w,
                               inv.shortcut_out + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
            }
        }
        else
        {
            applyWideResReadNorm(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur.data(), M, H, inv.rms_eps);
            if (inv.has_moe_shortcut)
                applyWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w, inv.shortcut_out, M, H, inv.rms_eps);
        }

        std::vector<float> Q(static_cast<std::size_t>(M) * qh * hd);
        std::vector<float> K(static_cast<std::size_t>(M) * hd);
        std::vector<float> V(static_cast<std::size_t>(M) * hd);
        std::vector<float> idx_k_raw(static_cast<std::size_t>(M) * inv.idx_dim);
        matmulRows(cur.data(), inv.wq, Q.data(), M);
        matmulRows(cur.data(), inv.wk, K.data(), M);
        matmulRows(cur.data(), inv.wv, V.data(), M);
        matmulRows(cur.data(), inv.idx_k, idx_k_raw.data(), M);

        // Append K, V, and LayerNormed idx_k
        for (const auto &request : requests)
            for (int row = 0; row < request.rows; ++row)
            {
                const auto t = static_cast<std::size_t>(request.first_row + row);
                const int pos = request.key.firstFresh() + row;
                std::memcpy(request.key.fresh(pos), K.data() + t * hd, hd * sizeof(float));
                std::memcpy(request.value.fresh(pos), V.data() + t * hd, hd * sizeof(float));
                layerNormRow(idx_k_raw.data() + t * inv.idx_dim, inv.idx_k_norm_w, inv.idx_k_norm_b,
                             reinterpret_cast<float *>(request.index.fresh(pos)), inv.idx_dim, inv.ln_eps);
            }
        if (inv.kv_cache_only)
            return;

        const bool use_sparse = std::any_of(requests.begin(), requests.end(),
            [&](const MQARequest &request) { return request.key.rows() > inv.idx_top_k; });
        std::vector<float> idx_q;
        std::vector<float> idx_w;
        if (use_sparse)
        {
            std::vector<float> q_ln(static_cast<std::size_t>(M) * H);
            for (int t = 0; t < M; ++t)
                layerNormRow(cur.data() + static_cast<std::size_t>(t) * H, inv.idx_q_norm_w, inv.idx_q_norm_b,
                             q_ln.data() + static_cast<std::size_t>(t) * H, H, inv.ln_eps);
            idx_q.resize(static_cast<std::size_t>(M) * inv.idx_heads * inv.idx_dim);
            idx_w.resize(static_cast<std::size_t>(M) * inv.idx_heads);
            matmulRows(q_ln.data(), inv.idx_q_b, idx_q.data(), M);
            matmulRows(cur.data(), inv.idx_proj, idx_w.data(), M, false,
                       1.0f / std::sqrt(static_cast<float>(inv.idx_heads * inv.idx_dim)));
        }

        std::vector<float> attn_out(static_cast<std::size_t>(M) * qh * hd, 0.0f);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        for (const auto &request : requests)
        for (int t = request.first_row; t < request.first_row + request.rows; ++t)
        {
            const int causal_len = request.key.firstFresh() + t - request.first_row + 1;
            std::vector<int> selected_kv;
            if (use_sparse && causal_len > inv.idx_top_k)
            {
                std::vector<std::pair<float, int>> scored(causal_len);
                const float *iq_t = idx_q.data() + static_cast<std::size_t>(t) * inv.idx_heads * inv.idx_dim;
                const float *iw_t = idx_w.data() + static_cast<std::size_t>(t) * inv.idx_heads;
                for (int ik = 0; ik < causal_len; ++ik)
                {
                    const auto *ik_vec = reinterpret_cast<const float *>(request.index(ik));
                    float sc = 0.0f;
                    for (int h = 0; h < inv.idx_heads; ++h)
                    {
                        float dot = 0.0f;
                        const float *iq_h = iq_t + h * inv.idx_dim;
                        for (int d = 0; d < inv.idx_dim; ++d)
                            dot += iq_h[d] * ik_vec[d];
                        sc += (dot > 0.0f ? dot : 0.0f) * iw_t[h];
                    }
                    scored[ik] = {sc, ik};
                }
                std::partial_sort(scored.begin(), scored.begin() + inv.idx_top_k, scored.end(),
                                  [](const auto &a, const auto &b) {
                                      return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                                  });
                selected_kv.resize(inv.idx_top_k);
                for (int i = 0; i < inv.idx_top_k; ++i)
                    selected_kv[i] = scored[i].second;
                std::sort(selected_kv.begin(), selected_kv.end());
            }

            const int n_attend = selected_kv.empty() ? causal_len : static_cast<int>(selected_kv.size());
            auto do_attn = [&]() {
                #pragma omp for schedule(static)
                for (int h = 0; h < qh; ++h)
                {
                    const float *qh_vec = Q.data() + (static_cast<std::size_t>(t) * qh + h) * hd;
                    float *oh_vec = attn_out.data() + (static_cast<std::size_t>(t) * qh + h) * hd;
                    std::vector<float> logits(n_attend);
                    float max_v = -std::numeric_limits<float>::infinity();
                    for (int i = 0; i < n_attend; ++i)
                    {
                        const int ik = selected_kv.empty() ? i : selected_kv[i];
                        const auto *kv_k = reinterpret_cast<const float *>(request.key(ik));
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d)
                            dot += qh_vec[d] * kv_k[d];
                        const float s = dot * attn_scale;
                        logits[i] = s;
                        if (s > max_v)
                            max_v = s;
                    }
                    double sum_e = 0.0;
                    for (int i = 0; i < n_attend; ++i)
                    {
                        logits[i] = std::exp(logits[i] - max_v);
                        sum_e += logits[i];
                    }
                    const float inv_sum = 1.0f / static_cast<float>(sum_e);
                    std::fill(oh_vec, oh_vec + hd, 0.0f);
                    for (int i = 0; i < n_attend; ++i)
                    {
                        const float w = logits[i] * inv_sum;
                        const int ik = selected_kv.empty() ? i : selected_kv[i];
                        const auto *kv_v = reinterpret_cast<const float *>(request.value(ik));
                        for (int d = 0; d < hd; ++d)
                            oh_vec[d] += w * kv_v[d];
                    }
                }
            };
            OMP_WORKSHARE_REGION(do_attn);
        }

        matmulRows(attn_out.data(), inv.wo, inv.mixer_out, M);
    }

    void executeFFNMoE(const FFNMoEMegakernelInvocation &inv)
    {
        const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        if (M <= 0)
            return;
        const int H = inv.d_model;

        std::vector<float> cur(static_cast<std::size_t>(M) * H);
        if (inv.is_mtp_plain_residual)
        {
            for (int m = 0; m < M; ++m)
            {
                float *res = inv.streams + static_cast<std::size_t>(m) * H;
                const float *ao = inv.attn_out + static_cast<std::size_t>(m) * H;
                for (int c = 0; c < H; ++c)
                    res[c] += ao[c];
                rmsNormRow(res, inv.ffn_norm_w, cur.data() + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
            }
        }
        else
        {
            applyWideResWrite(inv.streams, inv.hc_attn_mix, inv.hc_attn_write, inv.attn_out, M, H);
            applyWideResReadNorm(inv.streams, inv.hc_ffn_read, inv.ffn_norm_w, cur.data(), M, H, inv.rms_eps);
        }

        if (!inv.is_moe)
        {
            const int f = inv.dense_up.rows;
            std::vector<float> hidden(static_cast<std::size_t>(M) * f);
            matmulRows(cur.data(), inv.dense_up, hidden.data(), M);
            for (float &v : hidden)
                v = clampedReluSqr(v, inv.relu_clamp);
            matmulRows(hidden.data(), inv.dense_down, inv.output_buf, M);
            return;
        }

        // Latent Shortcut MoE:
        // Output layout per row: [shared_partial (H) | routed_partial (D_latent)] for ONE fused AllReduce!
        const int D = inv.d_latent;
        const int stride = H + D;
        std::memset(inv.output_buf, 0, static_cast<std::size_t>(M) * stride * sizeof(float));

        // 1. Shared expert
        const int f_sh = inv.shared_up.rows;
        std::vector<float> sh_h(static_cast<std::size_t>(M) * f_sh);
        std::vector<float> sh_out(static_cast<std::size_t>(M) * H);
        matmulRows(cur.data(), inv.shared_up, sh_h.data(), M);
        for (float &v : sh_h)
            v = clampedReluSqr(v, inv.relu_clamp);
        matmulRows(sh_h.data(), inv.shared_down, sh_out.data(), M);
        for (int m = 0; m < M; ++m)
            std::memcpy(inv.output_buf + static_cast<std::size_t>(m) * stride,
                        sh_out.data() + static_cast<std::size_t>(m) * H, H * sizeof(float));

        // 2. Router + TopK
        const float *sc_in = inv.shortcut_in ? inv.shortcut_in : cur.data();
        const int E = inv.num_experts;
        const int K = inv.top_k;
        std::vector<float> logits(static_cast<std::size_t>(M) * E);
        matmulRows(sc_in, inv.router_w, logits.data(), M);

        std::vector<float> latent(static_cast<std::size_t>(M) * D);
        matmulRows(sc_in, inv.latent_down, latent.data(), M);

        std::vector<float> exp_h;
        for (int m = 0; m < M; ++m)
        {
            const float *lm = logits.data() + static_cast<std::size_t>(m) * E;
            std::vector<std::pair<float, int>> scored(E);
            std::vector<float> probs(E);
            for (int e = 0; e < E; ++e)
            {
                const float p = 1.0f / (1.0f + std::exp(-lm[e]));
                probs[e] = p;
                const float base = inv.router_bias_on_logits ? lm[e] : p;
                scored[e] = {base + (inv.router_bias ? inv.router_bias[e] : 0.0f), e};
            }
            std::partial_sort(scored.begin(), scored.begin() + K, scored.end(),
                              [](const auto &a, const auto &b) {
                                  return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                              });
            float w_sum = 0.0f;
            for (int k = 0; k < K; ++k)
                w_sum += probs[scored[k].second];
            const float inv_w_sum = inv.expert_norm ? (1.0f / std::fmax(w_sum, 1e-20f)) : 1.0f;

            float *routed_dst = inv.output_buf + static_cast<std::size_t>(m) * stride + H;
            const float *lat_m = latent.data() + static_cast<std::size_t>(m) * D;
            for (int k = 0; k < K; ++k)
            {
                const int eid = scored[k].second;
                const float wk = probs[eid] * inv_w_sum * inv.expert_scale;
                const auto &up_e = inv.routed_up_exps[eid];
                const auto &dn_e = inv.routed_down_exps[eid];
                if (up_e.rows <= 0)
                    continue;
                exp_h.resize(up_e.rows);
                matmulRows(lat_m, up_e, exp_h.data(), 1);
                for (float &v : exp_h)
                    v = clampedReluSqr(v, inv.relu_clamp);
                matmulRows(exp_h.data(), dn_e, routed_dst, 1, /*accumulate=*/true, wk);
            }
        }
    }

    void executeHeadMTP(const HeadMTPMegakernelInvocation &inv)
    {
        const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        if (M <= 0)
            return;
        const int H = inv.d_model;

        if (inv.mode == HeadMTPMegakernelInvocation::Mode::TrunkFinalReadout)
        {
            applyPrevEpilogue(inv.prev_epilogue, inv.streams, M, H);
            if (inv.pre_norm_hidden_out)
            {
                const float w0 = inv.hc_head_read[0], w1 = inv.hc_head_read[1], w2 = inv.hc_head_read[2];
                for (int m = 0; m < M; ++m)
                {
                    const float *sm = inv.streams + static_cast<std::size_t>(m) * 3 * H;
                    float *pm = inv.pre_norm_hidden_out + static_cast<std::size_t>(m) * H;
                    for (int c = 0; c < H; ++c)
                        pm[c] = w0 * sm[0 * H + c] + w1 * sm[1 * H + c] + w2 * sm[2 * H + c];
                    rmsNormRow(pm, inv.norm_w, inv.output + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
                    std::memcpy(pm, inv.output + static_cast<std::size_t>(m) * H, static_cast<std::size_t>(H) * sizeof(float));
                }
            }
            else
            {
                applyWideResReadNorm(inv.streams, inv.hc_head_read, inv.norm_w, inv.output, M, H, inv.rms_eps);
            }
            return;
        }
        if (inv.mode == HeadMTPMegakernelInvocation::Mode::MTPInputMix)
        {
            std::vector<float> eh(static_cast<std::size_t>(M) * 2 * H);
            for (int m = 0; m < M; ++m)
            {
                rmsNormRow(inv.embd_in + static_cast<std::size_t>(m) * H, inv.norm_w,
                           eh.data() + static_cast<std::size_t>(m) * 2 * H, H, inv.rms_eps);
                rmsNormRow(inv.hidden_in + static_cast<std::size_t>(m) * H, inv.hnorm_w,
                           eh.data() + static_cast<std::size_t>(m) * 2 * H + H, H, inv.rms_eps);
            }
            matmulRows(eh.data(), inv.eh_proj, inv.output, M);
            return;
        }
        if (inv.mode == HeadMTPMegakernelInvocation::Mode::MTPFinalReadout)
        {
            applyPrevEpilogue(inv.prev_epilogue, inv.streams, M, H);
            for (int m = 0; m < M; ++m)
                rmsNormRow(inv.streams + static_cast<std::size_t>(m) * H, inv.norm_w,
                           inv.output + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
        }
    }

} // namespace llaminar2::cpu::nemochonk
