/**
 * @file CUDANemoChonkHeadMTP.cu
 * @brief Persistent cooperative CUDA megakernel for NemoChonk trunk final Wide-Res
 *        readout and MTP blk.40 input-mix / final readout.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "CUDANemoChonkMegakernels.h"
#include "CUDANemoChonkCommon.cuh"
#include <mutex>
#include <stdexcept>

namespace llaminar2::cuda::nemochonk
{
    namespace
    {
        constexpr int kHeadThreads = 256;

        __global__ __launch_bounds__(kHeadThreads, 2)
        void cudaNemoChonkHeadMTPKernel(const __grid_constant__ HeadMTPMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            cg::grid_group grid = cg::this_grid();

            const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
            if (M <= 0)
                return;

            const int H = inv.d_model;
            float *scratch = static_cast<float *>(inv.scratch);

            if (inv.mode == HeadMTPMegakernelInvocation::Mode::TrunkFinalReadout)
            {
                cooperativePrevEpilogue(grid, inv.prev_epilogue, inv.streams, M, H, inv.d_latent, scratch, s_reduce);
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
                cooperativePrevEpilogue(grid, inv.prev_epilogue, inv.streams, M, H, inv.d_latent, scratch, s_reduce);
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

            // MTPInputMix: eh = concat(RMSNorm(embd, enorm), RMSNorm(hidden, hnorm)) [M, 2*H] -> @ eh_proj -> output [M, H]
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

            int8_t *q8_codes = alignUp16Ptr<int8_t>(eh + static_cast<size_t>(M) * two_h);
            const int nb = two_h >> 5;
            float *q8_scales = alignUp16Ptr<float>(q8_codes + static_cast<size_t>(M) * two_h);
            int32_t *q8_sums = alignUp16Ptr<int32_t>(q8_scales + static_cast<size_t>(M) * nb);

            cooperativeQuantizeRowsQ8(eh, q8_codes, q8_scales, q8_sums, M, two_h);
            grid.sync();
            cooperativeMatmul<false>(eh, q8_codes, q8_scales, q8_sums, inv.eh_proj, inv.output, M, H);
        }
    } // namespace

    void ensureIQTablesInitialized(int device_ordinal)
    {
        static std::mutex mu;
        static std::uint64_t initialized_mask = 0;
        if (device_ordinal < 0 || device_ordinal >= 64)
            throw std::invalid_argument("ensureIQTablesInitialized: invalid CUDA device ordinal");
        std::lock_guard<std::mutex> lock(mu);
        const std::uint64_t bit = std::uint64_t{1} << static_cast<unsigned>(device_ordinal);
        if ((initialized_mask & bit) != 0)
            return;
        int prev_dev = -1;
        (void)cudaGetDevice(&prev_dev);
        const cudaError_t set_err = cudaSetDevice(device_ordinal);
        if (set_err != cudaSuccess)
            throw std::runtime_error(std::string("ensureIQTablesInitialized cudaSetDevice failed: ") + cudaGetErrorString(set_err));
        const bool ok = ::llaminar2::cuda_native_quantised::initIQGridTables();
        if (prev_dev >= 0 && prev_dev != device_ordinal)
            (void)cudaSetDevice(prev_dev);
        if (!ok)
            throw std::runtime_error("ensureIQTablesInitialized: initIQGridTables failed on CUDA device " + std::to_string(device_ordinal));
        initialized_mask |= bit;
    }

    void launchNemoChonkHeadMTP(const HeadMTPMegakernelInvocation &inv, void *stream_ptr)
    {
        const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
        if (!stream)
            throw std::invalid_argument("launchNemoChonkHeadMTP requires an explicit non-null CUDA stream");
        int device = 0;
        cudaGetDevice(&device);
        int sm_count = 0;
        sm_count = cudaHardwareMetadata().at(device).sm_count; // Immutable startup hardware authority
        int max_blocks_per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, cudaNemoChonkHeadMTPKernel, kHeadThreads, 0);
        const int grid_blocks = max(1, sm_count * max(1, max_blocks_per_sm));

        HeadMTPMegakernelInvocation arg = inv;
        void *args[] = {&arg};
        const cudaError_t err = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void *>(cudaNemoChonkHeadMTPKernel),
            dim3(grid_blocks), dim3(kHeadThreads), args, 0, stream);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("cudaNemoChonkHeadMTPKernel launch failed: ") + cudaGetErrorString(err));
    }

} // namespace llaminar2::cuda::nemochonk
