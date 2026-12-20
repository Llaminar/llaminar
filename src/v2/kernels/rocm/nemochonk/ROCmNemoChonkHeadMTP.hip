/**
 * @file ROCmNemoChonkHeadMTP.hip
 * @brief Persistent cooperative ROCm/HIP megakernel for NemoChonk trunk final
 *        Wide-Res readout and MTP blk.40 input-mix / final readout.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "ROCmNemoChonkMegakernels.h"
#include "ROCmNemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::rocm::nemochonk
{
    namespace
    {
        constexpr int kHeadThreads = 256;

        __global__ __launch_bounds__(kHeadThreads, 2)
        void rocmNemoChonkHeadMTPKernel(HeadMTPMegakernelInvocation inv, ::llaminar2::NativeEmbeddingIQTables iq_tables)
        {
            __shared__ float s_reduce[16];
            ROCmGridSync grid{inv.grid_barrier};

            const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
            if (M <= 0)
                return;

            const int H = inv.d_model;
            float *scratch = static_cast<float *>(inv.scratch);

            if (inv.mode == HeadMTPMegakernelInvocation::Mode::TrunkFinalReadout)
            {
                cooperativePrevEpilogue(grid, iq_tables, inv.prev_epilogue, inv.streams, M, H, inv.d_latent, scratch, s_reduce);
                if (inv.pre_norm_hidden_out)
                {
                    const float w0 = inv.hc_head_read[0], w1 = inv.hc_head_read[1], w2 = inv.hc_head_read[2];
                    for (int m = blockIdx.x; m < M; m += gridDim.x)
                    {
                        const float *sm = inv.streams + static_cast<size_t>(m) * 3 * H;
                        float *pm = inv.pre_norm_hidden_out + static_cast<size_t>(m) * H;
                        float *om = inv.output + static_cast<size_t>(m) * H;
                        float local_ss = 0.0f;
                        for (int c = threadIdx.x; c < H; c += blockDim.x)
                        {
                            const float v = w0 * sm[0 * H + c] + w1 * sm[1 * H + c] + w2 * sm[2 * H + c];
                            pm[c] = v;
                            local_ss += v * v;
                        }
                        const float inv_rms = rsqrtf(blockReduceSum(local_ss, s_reduce) / static_cast<float>(H) + inv.rms_eps);
                        for (int c = threadIdx.x; c < H; c += blockDim.x)
                        {
                            const float norm_v = pm[c] * inv_rms * inv.norm_w[c];
                            om[c] = norm_v;
                            pm[c] = norm_v;
                        }
                    }
                }
                else
                {
                    cooperativeWideResReadNorm(inv.streams, inv.hc_head_read, inv.norm_w, inv.output, M, H, inv.rms_eps, s_reduce);
                }
                if (inv.device_cached_tokens_mut && blockIdx.x == 0 && threadIdx.x == 0)
                {
                    const int prev = *inv.device_cached_tokens_mut;
                    const int next = prev + M;
                    *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
                    if (inv.device_ring_head_mut && inv.max_ctx > 0)
                        *inv.device_ring_head_mut = (*inv.device_ring_head_mut + M) % inv.max_ctx;
                }
                return;
            }

            if (inv.mode == HeadMTPMegakernelInvocation::Mode::MTPFinalReadout)
            {
                cooperativePrevEpilogue(grid, iq_tables, inv.prev_epilogue, inv.streams, M, H, inv.d_latent, scratch, s_reduce);
                cooperativeRMSNorm(inv.streams, inv.norm_w, inv.output, M, H, inv.rms_eps, s_reduce);
                if (inv.device_cached_tokens_mut && blockIdx.x == 0 && threadIdx.x == 0)
                {
                    const int prev = *inv.device_cached_tokens_mut;
                    const int next = prev + M;
                    *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
                    if (inv.device_ring_head_mut && inv.max_ctx > 0)
                        *inv.device_ring_head_mut = (*inv.device_ring_head_mut + M) % inv.max_ctx;
                }
                return;
            }

            const int two_h = 2 * H;
            float *eh = scratch;
            for (int m = blockIdx.x; m < M; m += gridDim.x)
            {
                const float *em = inv.embd_in + static_cast<size_t>(m) * H;
                const float *hm = inv.hidden_in + static_cast<size_t>(m) * H;
                float *dst = eh + static_cast<size_t>(m) * two_h;

                float ess = 0.0f;
                for (int c = threadIdx.x; c < H; c += blockDim.x)
                    ess += em[c] * em[c];
                const float einv = rsqrtf(blockReduceSum(ess, s_reduce) / static_cast<float>(H) + inv.rms_eps);
                for (int c = threadIdx.x; c < H; c += blockDim.x)
                    dst[c] = em[c] * einv * inv.norm_w[c];

                float hss = 0.0f;
                for (int c = threadIdx.x; c < H; c += blockDim.x)
                    hss += hm[c] * hm[c];
                const float hinv = rsqrtf(blockReduceSum(hss, s_reduce) / static_cast<float>(H) + inv.rms_eps);
                for (int c = threadIdx.x; c < H; c += blockDim.x)
                    dst[H + c] = hm[c] * hinv * inv.hnorm_w[c];
            }
            grid.sync();

            int8_t *q8_codes = reinterpret_cast<int8_t *>(eh + static_cast<size_t>(M) * two_h);
            const int nb = two_h >> 5;
            float *q8_scales = reinterpret_cast<float *>(q8_codes + static_cast<size_t>(M) * two_h);
            int32_t *q8_sums = reinterpret_cast<int32_t *>(q8_scales + static_cast<size_t>(M) * nb);

            cooperativeQuantizeRowsQ8(eh, q8_codes, q8_scales, q8_sums, M, two_h);
            grid.sync();
            cooperativeMatmul<false>(iq_tables, eh, q8_codes, q8_scales, q8_sums, inv.eh_proj, inv.output, M, H);
        }
    } // namespace

    void launchNemoChonkHeadMTP(const HeadMTPMegakernelInvocation &inv, void *stream_ptr)
    {
        const hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
        if (!stream)
            throw std::invalid_argument("launchNemoChonkHeadMTP requires an explicit non-null HIP stream");
        int device = 0;
        (void)hipGetDevice(&device);
        int cu_count = 0;
        cu_count = rocmHardwareMetadata().at(device).compute_units; // Immutable startup hardware authority
        int max_blocks_per_cu = 0;
        (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, rocmNemoChonkHeadMTPKernel, kHeadThreads, 0);
        const int max_coop = max(1, cu_count * max(1, max_blocks_per_cu));
        const int grid_blocks = max_coop;

        if (!inv.grid_barrier)
            throw std::invalid_argument("launchNemoChonkHeadMTP requires non-null zero-initialized grid_barrier");
        ::llaminar2::NativeEmbeddingIQTables iq_tables{};
        if (!rocmNativeEmbeddingIQTableView(device, &iq_tables))
            throw std::runtime_error("launchNemoChonkHeadMTP: rocmNativeEmbeddingIQTableView failed");
        hipLaunchKernelGGL(rocmNemoChonkHeadMTPKernel, dim3(grid_blocks), dim3(kHeadThreads), 0, stream, inv, iq_tables);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess)
            throw std::runtime_error(std::string("rocmNemoChonkHeadMTPKernel launch failed: ") + hipGetErrorString(err));
    }

} // namespace llaminar2::rocm::nemochonk
