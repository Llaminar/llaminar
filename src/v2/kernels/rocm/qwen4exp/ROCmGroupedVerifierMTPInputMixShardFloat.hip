/**
 * @file ROCmGroupedVerifierMTPInputMixShardFloat.hip
 * @brief 1024-thread zero-spill BF16/FP16/FP32 MTP InputMix megakernel shard.
 *
 * Isolates floating-weight `fc` (`BF16`/`FP16`/`FP32`) in its own translation unit so
 * `ROCmGroupedVerifierMTPInputMix.hip` stays strictly within its 98,304 B `.text` budget
 * while delivering 0-ULP serial-row-equivalent MTP InputMix on `UD-Q8_K_XL` & full `BF16`.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierMTPInputMix.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Float.cuh"

namespace llaminar2::rocm::grouped_verifier_mtp_input_mix
{
namespace
{
    using namespace grouped_verifier;

    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierMTPInputMix1024FloatKernel(GroupedVerifierMTPInputMixInvocation inv)
    {
        __shared__ alignas(64) float lds_buf[kPrefix1024LdsFloats];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int K = H << 1;
        const std::size_t h_u = static_cast<std::size_t>(H);
        const int cols4 = H >> 2;
        auto *bar = static_cast<std::uint32_t *>(inv.scratch);
        unsigned barrier_phase = 0u;

        // Phase 1: Exact BranchRMSNorm(hidden_in) + Exact RMSNorm(embedding_in) + Concat
        const int n_hidden_tasks = live * 4;
        const int total_p1_tasks = n_hidden_tasks + live;
#pragma unroll 1
        for (int task = bid; task < total_p1_tasks; task += gdim)
        {
            if (task < n_hidden_tasks)
            {
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * h_u;
                const float *src = fast_cb::uniformPtr(inv.hidden_in + base);
                const float *gain = fast_cb::uniformPtr(
                    inv.hidden_norm_gamma + static_cast<std::size_t>(branch) * h_u);
                float *nh_dst = inv.norm_hidden_out + base;
                float *cc_hi = inv.concat_out
                    ? (inv.concat_out + (static_cast<std::size_t>(task) * 2u + 1u) * h_u)
                    : nullptr;

                const int k_steps = H >> 8;
                float *lds_vals = lds_buf + 256;
                auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                for (int q = tid; q < cols4; q += kThreads1024)
                {
                    const uint4 pu = fast_cb::loadG4<false>(src + (q << 2));
                    lds_vals4[q] = make_float4(
                        __uint_as_float(pu.x), __uint_as_float(pu.y),
                        __uint_as_float(pu.z), __uint_as_float(pu.w));
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                float partial = 0.0f;
                if (tid < 256)
                {
                    for (int k = 0; k < k_steps; ++k)
                    {
                        const float vk = lds_vals[tid + k * 256];
                        partial = fmaf(vk, vk, partial);
                    }
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                    lds_buf[0], H, inv.eps);
                for (int q = tid; q < cols4; q += kThreads1024)
                {
                    const float4 p4 = lds_vals4[q];
                    const uint4 gu = fast_cb::loadG4<false>(gain + (q << 2));
                    float4 n4;
                    n4.x = qwen4exp::branch_norm_native::normalizedElement(p4.x, inv_rms, __uint_as_float(gu.x));
                    n4.y = qwen4exp::branch_norm_native::normalizedElement(p4.y, inv_rms, __uint_as_float(gu.y));
                    n4.z = qwen4exp::branch_norm_native::normalizedElement(p4.z, inv_rms, __uint_as_float(gu.z));
                    n4.w = qwen4exp::branch_norm_native::normalizedElement(p4.w, inv_rms, __uint_as_float(gu.w));
                    reinterpret_cast<float4 *>(nh_dst)[q] = n4;
                    if (cc_hi)
                        reinterpret_cast<float4 *>(cc_hi)[q] = n4;
                }
            }
            else
            {
                const int row = task - n_hidden_tasks;
                const std::size_t row_off = static_cast<std::size_t>(row) * h_u;
                const auto *in4 = reinterpret_cast<const float4 *>(inv.embedding_in + row_off);
                const auto *g4 = reinterpret_cast<const float4 *>(inv.embedding_norm_gamma);
                auto *out4 = reinterpret_cast<float4 *>(inv.norm_embedding_out + row_off);
                float *warp_sums = lds_buf;

                if (tid < 256)
                {
                    float sum_sq = 0.0f;
                    for (int i = tid; i < cols4; i += 256)
                    {
                        const uint4 vu = fast_cb::loadG4<false>(in4 + i);
                        const float vx = __uint_as_float(vu.x);
                        const float vy = __uint_as_float(vu.y);
                        const float vz = __uint_as_float(vu.z);
                        const float vw = __uint_as_float(vu.w);
                        sum_sq += vx * vx + vy * vy + vz * vz + vw * vw;
                    }
#if defined(__GFX9__)
                    sum_sq += __shfl_xor(sum_sq, 32);
                    sum_sq += __shfl_xor(sum_sq, 16);
                    sum_sq += __shfl_xor(sum_sq, 8);
                    sum_sq += __shfl_xor(sum_sq, 4);
                    sum_sq += __shfl_xor(sum_sq, 2);
                    sum_sq += __shfl_xor(sum_sq, 1);
                    if ((tid & 63) == 0)
                        warp_sums[tid >> 6] = sum_sq;
#else
                    sum_sq += __shfl_xor(sum_sq, 16, 32);
                    sum_sq += __shfl_xor(sum_sq, 8, 32);
                    sum_sq += __shfl_xor(sum_sq, 4, 32);
                    sum_sq += __shfl_xor(sum_sq, 2, 32);
                    sum_sq += __shfl_xor(sum_sq, 1, 32);
                    if ((tid & 31) == 0)
                        warp_sums[tid >> 5] = sum_sq;
#endif
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#if defined(__GFX9__)
                if (tid < 4)
                {
                    float ts = warp_sums[tid];
                    ts += __shfl_xor(ts, 2);
                    ts += __shfl_xor(ts, 1);
                    if (tid == 0)
                        warp_sums[0] = ts;
                }
#else
                if (tid == 0)
                {
                    const float w0 = warp_sums[0] + warp_sums[1];
                    const float w1 = warp_sums[2] + warp_sums[3];
                    const float w2 = warp_sums[4] + warp_sums[5];
                    const float w3 = warp_sums[6] + warp_sums[7];
                    warp_sums[0] = (w0 + w2) + (w1 + w3);
                }
#endif
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const float inv_rms = rsqrtf(warp_sums[0] * (1.0f / static_cast<float>(H)) + inv.eps);
                for (int i = tid; i < cols4; i += kThreads1024)
                {
                    const uint4 vu = fast_cb::loadG4<false>(in4 + i);
                    const uint4 gu = fast_cb::loadG4<false>(g4 + i);
                    const float4 res = make_float4(
                        __uint_as_float(vu.x) * inv_rms * __uint_as_float(gu.x),
                        __uint_as_float(vu.y) * inv_rms * __uint_as_float(gu.y),
                        __uint_as_float(vu.z) * inv_rms * __uint_as_float(gu.z),
                        __uint_as_float(vu.w) * inv_rms * __uint_as_float(gu.w));
                    out4[i] = res;
                    if (inv.concat_out)
                    {
#pragma unroll
                        for (int br = 0; br < 4; ++br)
                        {
                            reinterpret_cast<float4 *>(
                                inv.concat_out + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u)[i] = res;
                        }
                    }
                }
            }
            if (task + gdim < total_p1_tasks)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        gridBarrier1024<true>(bar, grid_size, barrier_phase, bid < total_p1_tasks);

        // Phase 2: 0-ULP 1024-thread Floating fc [H, 2*H] across 4 * live rows
        const int m_eff = live * 4;
        if (inv.concat_out != nullptr)
        {
            denseFloatingProjGrid1024<2>(
                inv.fc, m_eff, inv.concat_out, lds_buf,
                DirectRowMajorStore{inv.projected_out, H});
            return;
        }

        // Virtual-concat path when concat_out is omitted: stage [norm_embedding[r/4], norm_hidden[r]] into LDS
        const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / gdim);
        const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / gdim);
        if (c0 >= c1)
            return;
        const bool is_fp32 = (inv.fc.encoding == WeightEncoding::FP32);
        const int enc_mode = (inv.fc.encoding == WeightEncoding::FP16) ? (inv.fc.fp16_rne_activation ? 2 : 1) : 0;
        const auto *w_raw = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.fc.floating_weights));
        const int team = tid >> 8;
        const int lane256 = tid & 255;
        float *my_red = lds_buf + team * 256;
        float *lds_act = lds_buf + 1024;
        const std::uint32_t w_stride = is_fp32 ? (static_cast<std::uint32_t>(K) << 2u) : (static_cast<std::uint32_t>(K) << 1u);
#pragma unroll 1
        for (int r_eff = 0; r_eff < m_eff; ++r_eff)
        {
            const auto *emb4 = reinterpret_cast<const float4 *>(
                inv.norm_embedding_out + static_cast<std::size_t>(r_eff >> 2) * h_u);
            const auto *hid4 = reinterpret_cast<const float4 *>(
                inv.norm_hidden_out + static_cast<std::size_t>(r_eff) * h_u);
            auto *dst4 = reinterpret_cast<float4 *>(lds_act);
            for (int i = tid; i < cols4; i += kThreads1024)
            {
                dst4[i] = emb4[i];
                dst4[cols4 + i] = hid4[i];
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#pragma unroll 1
            for (int c_base = c0; c_base < c1; c_base += 4)
            {
                const int col = c_base + team;
                const bool cvalid = (col < c1);
                float acc = 0.0f;
                if (cvalid)
                {
                    const std::uint8_t *col_ptr =
                        w_raw + static_cast<std::uint64_t>(col) * static_cast<std::uint64_t>(w_stride);
                    for (int k = lane256; k < K; k += 256)
                    {
                        const float wv = is_fp32
                            ? __uint_as_float(fast_cb::loadG32<true>(reinterpret_cast<const float *>(col_ptr) + k))
                            : decodeFloat16WeightBits(
                                  fast_cb::loadG16<true>(reinterpret_cast<const std::uint16_t *>(col_ptr) + k), enc_mode);
                        acc += lds_act[k] * wv;
                    }
                }
                const float val = reduceFloating256Team(acc, my_red, lane256);
                if (cvalid && lane256 == 0)
                    inv.projected_out[static_cast<std::size_t>(r_eff) * h_u + static_cast<std::size_t>(col)] = val;
            }
            if (r_eff + 1 < m_eff)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }
} // namespace

namespace detail
{
    const void *getMTPInputMixVerifierKernelFloat() noexcept
    {
        return reinterpret_cast<const void *>(&groupedVerifierMTPInputMix1024FloatKernel);
    }
} // namespace detail
} // namespace llaminar2::rocm::grouped_verifier_mtp_input_mix
