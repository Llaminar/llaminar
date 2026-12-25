/**
 * @file ROCmGroupedVerifierMTPInputMix.hip
 * @brief Persistent 60x1024 cooperative ROCm MTP InputMix megakernel (`norm_hidden` +
 *        `norm_embedding` + `concat` + `fc` across `4*live` rows) with `Q8_0` fast path
 *        and complete 19-codebook general entry point.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierMTPInputMix.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_mtp_input_mix
{
namespace detail
{
    const void *getMTPInputMixVerifierKernelFloat() noexcept;
} // namespace detail
namespace
{
    using namespace grouped_verifier;

    /** @brief Exact 0-ULP `rocm_rmsnorm_fp32_kernel` (256-thread float4 + warp_reduce_sum + 4-warp xor). */
    template <int BlockThreads>
    __device__ __forceinline__ void runExactEmbeddingRMSNormRow(
        const float *row_in,
        const float *gamma,
        float *row_out,
        std::int8_t *q8_out,
        float2 *meta_out,
        int H,
        float eps,
        float *lds_buf,
        int tid) noexcept
    {
        float *warp_sums = lds_buf;
        float *lds_norm = lds_buf + 64;
        const int cols4 = H >> 2;
        const auto *in4 = reinterpret_cast<const float4 *>(row_in);
        const auto *g4 = reinterpret_cast<const float4 *>(gamma);
        auto *out4 = reinterpret_cast<float4 *>(row_out);
        auto *lds_norm4 = reinterpret_cast<float4 *>(lds_norm);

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
            const int tail_start = cols4 << 2;
            for (int i = tail_start + tid; i < H; i += 256)
            {
                const float v = row_in[i];
                sum_sq += v * v;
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
        const float inv_cols = 1.0f / static_cast<float>(H);
        const float inv_rms = rsqrtf(warp_sums[0] * inv_cols + eps);

        if constexpr (BlockThreads == kThreads1024)
        {
            if (H == 2560 || H == 2048)
            {
                if (tid < cols4)
                {
                    const uint4 vu = fast_cb::loadG4<false>(in4 + tid);
                    const uint4 gu = fast_cb::loadG4<false>(g4 + tid);
                    const float4 res = make_float4(
                        __uint_as_float(vu.x) * inv_rms * __uint_as_float(gu.x),
                        __uint_as_float(vu.y) * inv_rms * __uint_as_float(gu.y),
                        __uint_as_float(vu.z) * inv_rms * __uint_as_float(gu.z),
                        __uint_as_float(vu.w) * inv_rms * __uint_as_float(gu.w));
                    out4[tid] = res;
                    quantizeQuad8LaneExact(
                        res, q8_out + static_cast<std::size_t>(tid << 2),
                        meta_out, static_cast<std::size_t>(tid >> 3), tid & 7);
                }
                return;
            }
        }
        for (int i = tid; i < cols4; i += BlockThreads)
        {
            const uint4 vu = fast_cb::loadG4<false>(in4 + i);
            const uint4 gu = fast_cb::loadG4<false>(g4 + i);
            const float4 res = make_float4(
                __uint_as_float(vu.x) * inv_rms * __uint_as_float(gu.x),
                __uint_as_float(vu.y) * inv_rms * __uint_as_float(gu.y),
                __uint_as_float(vu.z) * inv_rms * __uint_as_float(gu.z),
                __uint_as_float(vu.w) * inv_rms * __uint_as_float(gu.w));
            out4[i] = res;
            lds_norm4[i] = res;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        const int b_per_h = H >> 5;
        const int sg = tid >> 5;
        const int wl = tid & 31;
        const int sg_stride = BlockThreads >> 5;
        for (int b = sg; b < b_per_h; b += sg_stride)
        {
            const int off = (b << 5) + wl;
            quantizeBlock32Exact<false>(lds_norm[off], q8_out, meta_out, static_cast<std::size_t>(off), static_cast<std::size_t>(b));
        }
    }

    template <int BlockThreads, bool CompactM1Layout = false>
    __device__ __forceinline__ void runMTPInputMixPhase1(
        const GroupedVerifierMTPInputMixInvocation &inv,
        int live,
        std::int8_t *concat_q8,
        float2 *concat_meta,
        float *lds_buf) noexcept
    {
        int tid = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(tid));
#endif
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int b_per_h = H >> 5;
        const std::size_t h_u = static_cast<std::size_t>(H);
        const std::size_t bh_u = static_cast<std::size_t>(b_per_h);

        const int n_hidden_tasks = live * 4;
        const int total_p1_tasks = n_hidden_tasks + live;
        for (int task = bid; task < total_p1_tasks; task += gdim)
        {
            if (task < n_hidden_tasks)
            {
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * h_u;
                const float *src = fast_cb::uniformPtr(inv.hidden_in + base);
                const float *gain = fast_cb::uniformPtr(inv.hidden_norm_gamma + static_cast<std::size_t>(branch) * h_u);
                float *nh_dst = inv.norm_hidden_out + base;
                float *cc_hi = inv.concat_out
                    ? (inv.concat_out + (static_cast<std::size_t>(task) * 2u + 1u) * h_u)
                    : nullptr;
                const std::size_t q8_slot = CompactM1Layout
                    ? static_cast<std::size_t>(task + 1)
                    : (static_cast<std::size_t>(task) * 2u + 1u);
                std::int8_t *q8_hi = concat_q8 + q8_slot * h_u;
                float2 *meta_hi = concat_meta + q8_slot * bh_u;

                if constexpr (BlockThreads == kThreads1024 || BlockThreads == 512)
                {
                    const int cols4 = __builtin_amdgcn_readfirstlane(H >> 2);
                    const int k_steps = __builtin_amdgcn_readfirstlane(H >> 8);
                    float *lds_vals = lds_buf + 256;
                    auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                    for (int q = tid; q < cols4; q += BlockThreads)
                    {
                        const uint4 pu = fast_cb::loadG4<false>(src + (q << 2));
                        lds_vals4[q] = make_float4(__uint_as_float(pu.x), __uint_as_float(pu.y),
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
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, inv.eps);
                    for (int q = tid; q < cols4; q += BlockThreads)
                    {
                        const float4 my_p4 = lds_vals4[q];
                        const uint4 gu = fast_cb::loadG4<false>(gain + (q << 2));
                        float4 n4;
                        n4.x = qwen4exp::branch_norm_native::normalizedElement(my_p4.x, inv_rms, __uint_as_float(gu.x));
                        n4.y = qwen4exp::branch_norm_native::normalizedElement(my_p4.y, inv_rms, __uint_as_float(gu.y));
                        n4.z = qwen4exp::branch_norm_native::normalizedElement(my_p4.z, inv_rms, __uint_as_float(gu.z));
                        n4.w = qwen4exp::branch_norm_native::normalizedElement(my_p4.w, inv_rms, __uint_as_float(gu.w));
                        reinterpret_cast<float4 *>(nh_dst)[q] = n4;
                        if (cc_hi)
                            reinterpret_cast<float4 *>(cc_hi)[q] = n4;
                        quantizeQuad8LaneExact(
                            n4, q8_hi + static_cast<std::size_t>(q << 2),
                            meta_hi, static_cast<std::size_t>(q >> 3), q & 7);
                    }
                }
                else
                {
                    float partial = 0.0f;
                    if (tid < 256)
                    {
                        for (int c = tid; c < H; c += 256)
                        {
                            const float x = src[c];
                            partial = fmaf(x, x, partial);
                        }
                    }
                    (void)qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, inv.eps);
                    for (int c = tid; c < H; c += BlockThreads)
                    {
                        const float nv = qwen4exp::branch_norm_native::normalizedElement(src[c], inv_rms, gain[c]);
                        nh_dst[c] = nv;
                        if (cc_hi) cc_hi[c] = nv;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int sg = tid >> 5;
                    const int wl = tid & 31;
                    const int sg_stride = BlockThreads >> 5;
                    for (int b = sg; b < b_per_h; b += sg_stride)
                    {
                        const std::size_t c_off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                        quantizeBlock32Exact<false>(nh_dst[c_off], q8_hi, meta_hi, c_off, static_cast<std::size_t>(b));
                    }
                }
            }
            else
            {
                const int row = task - n_hidden_tasks;
                const std::size_t row_off = static_cast<std::size_t>(row) * h_u;
                const std::size_t b0_q8 = CompactM1Layout ? 0u : (static_cast<std::size_t>(row) * 8u) * h_u;
                const std::size_t b0_meta = CompactM1Layout ? 0u : (static_cast<std::size_t>(row) * 8u) * bh_u;
                runExactEmbeddingRMSNormRow<BlockThreads>(
                    inv.embedding_in + row_off,
                    inv.embedding_norm_gamma,
                    inv.norm_embedding_out + row_off,
                    concat_q8 + b0_q8,
                    concat_meta + b0_meta,
                    H, inv.eps, lds_buf, tid);
                if constexpr (!CompactM1Layout)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int h_u4 = H >> 4;
                    const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(concat_q8 + b0_q8);
                    const float *ne_row = inv.norm_embedding_out + row_off;
                    const int h_f4 = H >> 2;
#pragma unroll 1
                    for (int br = 1; br < 4; ++br)
                    {
                        auto *dst_q8_u4 = reinterpret_cast<uint4 *>(
                            concat_q8 + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u);
                        for (int i = tid; i < h_u4; i += BlockThreads)
                            dst_q8_u4[i] = src_q8_u4[i];
                        auto *dst_meta = concat_meta + (static_cast<std::size_t>(row * 4 + br) * 2u) * bh_u;
                        for (int b = tid; b < b_per_h; b += BlockThreads)
                            dst_meta[b] = concat_meta[b0_meta + static_cast<std::size_t>(b)];
                    }
                    if (inv.concat_out)
                    {
                        const auto *ne4 = reinterpret_cast<const float4 *>(ne_row);
#pragma unroll 1
                        for (int br = 0; br < 4; ++br)
                        {
                            auto *cc_lo4 = reinterpret_cast<float4 *>(
                                inv.concat_out + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u);
                            for (int i = tid; i < h_f4; i += BlockThreads)
                                cc_lo4[i] = ne4[i];
                        }
                    }
                }
                else if (inv.concat_out)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const auto *ne4 = reinterpret_cast<const float4 *>(inv.norm_embedding_out + row_off);
                    const int h_f4 = H >> 2;
#pragma unroll 1
                    for (int br = 0; br < 4; ++br)
                    {
                        auto *cc_lo4 = reinterpret_cast<float4 *>(
                            inv.concat_out + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u);
                        for (int i = tid; i < h_f4; i += BlockThreads)
                            cc_lo4[i] = ne4[i];
                    }
                }
            }
            if (task + gdim < total_p1_tasks)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /**
     * @brief L1I-resident 2-CTA/CU 512-thread (`120x512` on 60-CU MI50) M=1 Q8_0 MTP InputMix megakernel.
     *
     * Targets GFX9 (`cu_count >= 40`, `row_capacity == 1`, `H = 2560`, `fc == Q8_0`, `fc.k_partitions == 16`):
     *   - Phase 1: Lean 5-CTA vectorized RMSNorm + Q8 (`bid = 0..3` hidden branches -> compact slots 1..4,
     *     `bid = 4` single-load embedding -> compact slot 0), followed by zero-division coalesced 5-half LDS staging.
     *   - Phase 2: 2-CTA/CU (`120` CTAs on 60 CUs, `20..22` even cols/CTA) 8-wave `2`-lane/col contiguous 16B/lane
     *     (`40..44` active lanes/wave, ZERO 16B `slc` cache-line gaps!) `Pipe=3` for BOTH shared `norm_embedding`
     *     (`pi = wave`) AND 4-branch `norm_hidden[0..3]` (`pi = 8 + wave`), preserving exact `pi = 0..15` FP32 fold (0-ULP).
     */
    __global__ __launch_bounds__(512, 2)
    void groupedVerifierMTPInputMix1024M1Q8Kernel(GroupedVerifierMTPInputMixInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int K = 5120;
        constexpr int kBlock = 512;
        // 5 * 2560 B q8 (12,800 B) + 5 * 80 floats meta (1,600 B) + 40 * 32 floats fold (5,120 B) = 19,584 B (2 CTAs/CU <= 64 KB!).
        __shared__ alignas(64) std::uint8_t lds[19584];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        int tid = static_cast<int>(threadIdx.x);
        asm volatile("" : "+v"(tid));
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
        auto *concat_meta = reinterpret_cast<float2 *>(
            raw + align64(kBarrierBytes) + align64(4u * 2u * static_cast<std::size_t>(H) * sizeof(std::int8_t)));
        {
            unsigned barrier_phase = 0u;
            if (bid < 4)
            {
                const std::size_t base = static_cast<std::size_t>(bid) * 2560u;
                const float *src = fast_cb::uniformPtr(inv.hidden_in + base);
                const float *gain = fast_cb::uniformPtr(inv.hidden_norm_gamma + base);
                float *nh_dst = inv.norm_hidden_out + base;
                float *cc_hi = inv.concat_out
                    ? (inv.concat_out + (static_cast<std::size_t>(bid) * 2u + 1u) * 2560u)
                    : nullptr;
                std::int8_t *q8_hi = concat_q8 + static_cast<std::size_t>(bid + 1) * 2560u;
                float2 *meta_hi = concat_meta + static_cast<std::size_t>(bid + 1) * 80u;
                float *lds_red = reinterpret_cast<float *>(lds);
                float *lds_vals = reinterpret_cast<float *>(lds + 1024u);
                auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                for (int q = tid; q < 640; q += kBlock)
                {
                    const uint4 pu = fast_cb::loadG4<false>(src + (q << 2));
                    lds_vals4[q] = make_float4(__uint_as_float(pu.x), __uint_as_float(pu.y),
                                               __uint_as_float(pu.z), __uint_as_float(pu.w));
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                float partial = 0.0f;
                if (tid < 256)
                {
                    float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                    float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                    float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                    float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                    float v8 = lds_vals[tid + 8 * 256], v9 = lds_vals[tid + 9 * 256];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                      "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
                    partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                    partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                    partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                    partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                    partial = fmaf(v8, v8, partial); partial = fmaf(v9, v9, partial);
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_red, static_cast<unsigned>(tid), tid < 256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_red[0], 2560, inv.eps);
                for (int q = tid; q < 640; q += kBlock)
                {
                    const float4 my_p4 = lds_vals4[q];
                    const uint4 gu = fast_cb::loadG4<false>(gain + (q << 2));
                    float4 n4;
                    n4.x = qwen4exp::branch_norm_native::normalizedElement(my_p4.x, inv_rms, __uint_as_float(gu.x));
                    n4.y = qwen4exp::branch_norm_native::normalizedElement(my_p4.y, inv_rms, __uint_as_float(gu.y));
                    n4.z = qwen4exp::branch_norm_native::normalizedElement(my_p4.z, inv_rms, __uint_as_float(gu.z));
                    n4.w = qwen4exp::branch_norm_native::normalizedElement(my_p4.w, inv_rms, __uint_as_float(gu.w));
                    reinterpret_cast<float4 *>(nh_dst)[q] = n4;
                    if (cc_hi)
                        reinterpret_cast<float4 *>(cc_hi)[q] = n4;
                    quantizeQuad8LaneExact(
                        n4, q8_hi + static_cast<std::size_t>(q << 2),
                        meta_hi, static_cast<std::size_t>(q >> 3), q & 7);
                }
            }
            else if (bid == 4)
            {
                // Single-load exact 0-ULP `rocm_rmsnorm_fp32_kernel` for embedding -> compact slot 0!
                float *warp_sums = reinterpret_cast<float *>(lds);
                auto *lds_vals4 = reinterpret_cast<float4 *>(lds + 256u);
                for (int q = tid; q < 640; q += kBlock)
                {
                    const uint4 vu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.embedding_in) + (q << 2));
                    lds_vals4[q] = make_float4(__uint_as_float(vu.x), __uint_as_float(vu.y),
                                               __uint_as_float(vu.z), __uint_as_float(vu.w));
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 256)
                {
                    float sum_sq = 0.0f;
                    for (int i = tid; i < 640; i += 256)
                    {
                        const float4 v = lds_vals4[i];
                        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                    }
                    sum_sq += __shfl_xor(sum_sq, 32);
                    sum_sq += __shfl_xor(sum_sq, 16);
                    sum_sq += __shfl_xor(sum_sq, 8);
                    sum_sq += __shfl_xor(sum_sq, 4);
                    sum_sq += __shfl_xor(sum_sq, 2);
                    sum_sq += __shfl_xor(sum_sq, 1);
                    if ((tid & 63) == 0)
                        warp_sums[tid >> 6] = sum_sq;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 4)
                {
                    float ts = warp_sums[tid];
                    ts += __shfl_xor(ts, 2);
                    ts += __shfl_xor(ts, 1);
                    if (tid == 0)
                        warp_sums[0] = ts;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const float inv_rms = rsqrtf(warp_sums[0] * (1.0f / 2560.0f) + inv.eps);
                for (int q = tid; q < 640; q += kBlock)
                {
                    const float4 my_v4 = lds_vals4[q];
                    const uint4 gu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.embedding_norm_gamma) + (q << 2));
                    const float4 res = make_float4(
                        my_v4.x * inv_rms * __uint_as_float(gu.x),
                        my_v4.y * inv_rms * __uint_as_float(gu.y),
                        my_v4.z * inv_rms * __uint_as_float(gu.z),
                        my_v4.w * inv_rms * __uint_as_float(gu.w));
                    reinterpret_cast<float4 *>(inv.norm_embedding_out)[q] = res;
                    quantizeQuad8LaneExact(
                        res, concat_q8 + static_cast<std::size_t>(q << 2),
                        concat_meta, static_cast<std::size_t>(q >> 3), q & 7);
                    if (inv.concat_out)
                    {
#pragma unroll
                        for (int br = 0; br < 4; ++br)
                        {
                            reinterpret_cast<float4 *>(
                                inv.concat_out + static_cast<std::size_t>(br * 2) * 2560u)[q] = res;
                        }
                    }
                }
            }
            gridBarrier1024<false>(bar, gridDim.x, barrier_phase, bid < 5);
        }

        // Zero-division coalesced 5-half LDS stage: slot 0 = shared norm_embedding, slots 1..4 = norm_hidden[0..3].
        auto *lds_u4 = reinterpret_cast<uint4 *>(lds);                  // 5 * 2560 = 12,800 B (800 uint4)
        const auto *lds_i4 = reinterpret_cast<const int4 *>(lds);
        float *lds_sc = reinterpret_cast<float *>(lds + 12800u);        // 5 * 80 * 4 = 1,600 B (400 floats)
        float *lds_fold = reinterpret_cast<float *>(lds + 14464u);      // 40 * 32 * 4 = 5,120 B (ends 19,584 B!)
        const auto *src_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(concat_q8));
        for (int i = tid; i < 800; i += kBlock)
            lds_u4[i] = fast_cb::loadG4<false>(src_u4 + i);
        const float2 *src_m = fast_cb::uniformPtr(concat_meta);
        if (tid < 400)
            lds_sc[tid] = src_m[tid].x;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        // 2-CTA/CU (`120` CTAs on MI50 -> `20` or `22` even cols/CTA, `<= 32` for any `gdim >= 80`),
        // 8 K-waves x 2-lane/col contiguous 16B/lane (`40..44` active lanes/wave, Pipe=3 for BOTH emb & hid!).
        const int c0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / gdim) << 1);
        const int c1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / gdim) << 1);
        const int nc = c1 - c0;
        const int lc = lane >> 1;
        const int hp = lane & 1;
        if (lc < nc)
        {
            const auto up = fast_cb::hoistUniformPlanes(inv.fc.quantised, static_cast<std::uint32_t>(H));
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
            const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lc);
            const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
            const std::uint32_t sv0 = (col_u & ~1u) << 1u;
            const bool odd = (col_u & 1u) != 0u;
            auto ld = [&](int bk, uint4 &wv, std::uint32_t &s32) __attribute__((always_inline)) {
                const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                wv = fast_cb::loadBufSlc4(r_wp, pv0, bku * (2560u << 5u));
                s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * (2560u << 1u));
            };
            auto dot4 = [](const int4 &a, const uint4 &w) __attribute__((always_inline)) -> int {
                int acc = rocm_integer_contract::signedDot4(a.x, static_cast<int>(w.x), 0);
                acc = rocm_integer_contract::signedDot4(a.y, static_cast<int>(w.y), acc);
                acc = rocm_integer_contract::signedDot4(a.z, static_cast<int>(w.z), acc);
                return rocm_integer_contract::signedDot4(a.w, static_cast<int>(w.w), acc);
            };

            // Part A: shared `norm_embedding` partition `pi = wave` (`bk = wave*10 .. wave*10+9`), Pipe=3!
            {
                const int b0 = wave * 10;
                float ac = 0.0f;
                auto cs1 = [&](int bk, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                    const int dm = pairSumXor1Prefix(dot4(lds_i4[(bk << 1) | hp], wv));
                    if (hp == 0)
                    {
                        const std::uint16_t sv = odd
                            ? static_cast<std::uint16_t>(s32 >> 16u)
                            : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        ac = device_fp32_contract::add(
                            ac, device_native_quantised_contract::singleScaleBlock(
                                    dm, __half2float(__ushort_as_half(sv)), lds_sc[bk]));
                    }
                };
                uint4 wA{}, wB{}, wC{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(b0 + 0, wA, sA);
                ld(b0 + 1, wB, sB);
                ld(b0 + 2, wC, sC);
#pragma unroll 1
                for (int j = 0; j < 6; j += 3)
                {
                    cs1(b0 + j + 0, wA, sA); ld(b0 + j + 3, wA, sA);
                    cs1(b0 + j + 1, wB, sB); ld(b0 + j + 4, wB, sB);
                    cs1(b0 + j + 2, wC, sC); ld(b0 + j + 5, wC, sC);
                }
                cs1(b0 + 6, wA, sA); ld(b0 + 9, wA, sA);
                cs1(b0 + 7, wB, sB);
                cs1(b0 + 8, wC, sC);
                cs1(b0 + 9, wA, sA);
                if (hp == 0)
                    lds_fold[wave * 32 + lc] = ac;
            }

            // Part B: 4-branch `norm_hidden[0..3]` partition `pi = 8 + wave` (`bk = 80+wave*10 .. 89+wave*10`), Pipe=3!
            {
                const int b0 = 80 + wave * 10;
                float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
                auto cs4 = [&](int bk, const uint4 &wv, std::uint32_t s32) __attribute__((always_inline)) {
                    const int i0 = bk, i1 = bk + 80, i2 = bk + 160, i3 = bk + 240;
                    const int d0 = pairSumXor1Prefix(dot4(lds_i4[(i0 << 1) | hp], wv));
                    const int d1 = pairSumXor1Prefix(dot4(lds_i4[(i1 << 1) | hp], wv));
                    const int d2 = pairSumXor1Prefix(dot4(lds_i4[(i2 << 1) | hp], wv));
                    const int d3 = pairSumXor1Prefix(dot4(lds_i4[(i3 << 1) | hp], wv));
                    if (hp == 0)
                    {
                        const std::uint16_t sv = odd
                            ? static_cast<std::uint16_t>(s32 >> 16u)
                            : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        const float wsf = __half2float(__ushort_as_half(sv));
                        ac0 = device_fp32_contract::add(ac0, device_native_quantised_contract::singleScaleBlock(d0, wsf, lds_sc[i0]));
                        ac1 = device_fp32_contract::add(ac1, device_native_quantised_contract::singleScaleBlock(d1, wsf, lds_sc[i1]));
                        ac2 = device_fp32_contract::add(ac2, device_native_quantised_contract::singleScaleBlock(d2, wsf, lds_sc[i2]));
                        ac3 = device_fp32_contract::add(ac3, device_native_quantised_contract::singleScaleBlock(d3, wsf, lds_sc[i3]));
                    }
                };
                uint4 wA{}, wB{}, wC{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(b0 + 0, wA, sA);
                ld(b0 + 1, wB, sB);
                ld(b0 + 2, wC, sC);
#pragma unroll 1
                for (int j = 0; j < 6; j += 3)
                {
                    cs4(b0 + j + 0, wA, sA); ld(b0 + j + 3, wA, sA);
                    cs4(b0 + j + 1, wB, sB); ld(b0 + j + 4, wB, sB);
                    cs4(b0 + j + 2, wC, sC); ld(b0 + j + 5, wC, sC);
                }
                cs4(b0 + 6, wA, sA); ld(b0 + 9, wA, sA);
                cs4(b0 + 7, wB, sB);
                cs4(b0 + 8, wC, sC);
                cs4(b0 + 9, wA, sA);
                if (hp == 0)
                {
                    lds_fold[(8 + 0 * 8 + wave) * 32 + lc] = ac0;
                    lds_fold[(8 + 1 * 8 + wave) * 32 + lc] = ac1;
                    lds_fold[(8 + 2 * 8 + wave) * 32 + lc] = ac2;
                    lds_fold[(8 + 3 * 8 + wave) * 32 + lc] = ac3;
                }
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (wave < 4 && lane < nc)
        {
            const float *fp_emb = lds_fold + lane;
            const float *fp_hid = lds_fold + (8 + wave * 8) * 32 + lane;
            float s = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 8; ++pi)
                s = device_fp32_contract::add(s, fp_emb[pi * 32]);
#pragma unroll
            for (int pi = 0; pi < 8; ++pi)
                s = device_fp32_contract::add(s, fp_hid[pi * 32]);
            inv.projected_out[static_cast<std::size_t>(wave) * static_cast<std::size_t>(H) +
                              static_cast<std::size_t>(c0 + lane)] = s;
        }
        (void)K;
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    template <int FixedCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierMTPInputMix1024Kernel(GroupedVerifierMTPInputMixInvocation inv)
    {
        __shared__ float lds_buf[kPrefix1024LdsFloats];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        unsigned barrier_phase = 0u;
        {
            const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
            const std::size_t h_u = static_cast<std::size_t>(H);
            auto *raw = static_cast<std::uint8_t *>(inv.scratch);
            auto *bar = reinterpret_cast<std::uint32_t *>(raw);
            auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
            auto *concat_meta = reinterpret_cast<float2 *>(
                raw + align64(kBarrierBytes) + align64(m_cap * 4u * 2u * h_u * sizeof(std::int8_t)));
            runMTPInputMixPhase1<kThreads1024>(inv, live, concat_q8, concat_meta, lds_buf);
            gridBarrier1024(bar, grid_size, barrier_phase, true);
        }

        // Phase 2: 60x1024 `slc`-Only `FixedCB` `fc` Projection `[H, 2*H]` across `M_eff = 4 * live` rows!
        {
            const int bid = static_cast<int>(blockIdx.x);
            const int gdim = static_cast<int>(gridDim.x);
            const int K = 2 * H;
            const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
            const std::size_t h_u = static_cast<std::size_t>(H);
            auto *raw = static_cast<std::uint8_t *>(inv.scratch);
            auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
            auto *concat_meta = reinterpret_cast<float2 *>(
                raw + align64(kBarrierBytes) + align64(m_cap * 4u * 2u * h_u * sizeof(std::int8_t)));
            NativeEmbeddingIQTables empty_iq{};
            rocm_q8_residual::NativeDecoder decoder(empty_iq);
            const int m_eff = live * 4;
            const int c0 = (bid * H) / gdim;
            const int c1 = ((bid + 1) * H) / gdim;
            const int my_cols = c1 - c0;
            if (my_cols > 0)
            {
                const int max_chunk = denseBalancedMaxChunkCols<FixedCB>(K, inv.fc.k_partitions);
                const int n_sub = (my_cols + max_chunk - 1) / max_chunk;
                const int step = (my_cols + n_sub - 1) / n_sub;
                const auto up_fc = fast_cb::hoistUniformPlanes(inv.fc.quantised, static_cast<std::uint32_t>(H));
                const DirectRowMajorStore st{inv.projected_out, H};
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
                auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
                const int raw_r_step = stageMaxRows1024(K);
                const int r_step = (raw_r_step < 4) ? raw_r_step : 4;
#pragma unroll 1
                for (int r_base = 0; r_base < m_eff; r_base += r_step)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (m_eff - r_base < r_step) ? (m_eff - r_base) : r_step);
                    std::int8_t *lds_q8 = nullptr;
                    float2 *lds_meta = nullptr;
                    stageActQ8Chunk1024(concat_q8, concat_meta, r_base, r_cnt, K, lds_raw, lds_q8, lds_meta);
#pragma unroll 1
                    for (int sc = c0; sc < c1; sc += step)
                    {
                        const int chunk_n = (c1 - sc < step) ? (c1 - sc) : step;
                        denseQuantisedProjStagedChunk1024<FixedCB, 4>(
                            up_fc, inv.fc.k_partitions, sc, chunk_n, r_base, r_cnt, K,
                            lds_q8, lds_meta, decoder, lds_fold, st);
                        if (sc + step < c1)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (r_base + r_step < m_eff)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
    }

    /** @brief Complete 19-codebook general MTP InputMix kernel. */
    __global__ __launch_bounds__(kThreads, 1)
    void groupedVerifierMTPInputMixGenericKernel(GroupedVerifierMTPInputMixInvocation inv)
    {
        __shared__ float lds_buf[4096];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int K = 2 * H;
        const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
        const std::size_t h_u = static_cast<std::size_t>(H);
        const std::size_t bh_u = static_cast<std::size_t>(H >> 5);

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        std::size_t off = 0u;
        auto *bar = reinterpret_cast<std::uint32_t *>(raw + off);
        off += align64(kBarrierBytes);
        auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(m_cap * 4u * 2u * h_u * sizeof(std::int8_t));
        auto *concat_meta = reinterpret_cast<float2 *>(raw + off);

        unsigned barrier_phase = 0u;
        runMTPInputMixPhase1<kThreads>(inv, live, concat_q8, concat_meta, lds_buf);
        gridBarrier(bar, grid_size, barrier_phase);

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        orderedQuantisedProjMultiRow<-1, false>(
            inv.fc.quantised, inv.fc.k_partitions, live * 4, H, K,
            concat_q8, concat_meta, decoder, lds_buf,
            DirectRowMajorStore{inv.projected_out, H});
    }
} // namespace

std::size_t groupedVerifierMTPInputMixScratchBytes(int row_capacity, int hidden) noexcept
{
    const std::size_t m = static_cast<std::size_t>(row_capacity > 0 ? row_capacity : 1);
    const std::size_t h = static_cast<std::size_t>(hidden > 0 ? hidden : 64);
    std::size_t off = align64(kBarrierBytes);
    off += align64(m * 4u * 2u * h * sizeof(std::int8_t));
    off += align64(m * 4u * 2u * (h / 32u) * sizeof(float2));
    return off;
}

hipError_t prepareROCmGroupedVerifierMTPInputMix(
    const GroupedVerifierMTPInputMixInvocation &invocation,
    int device_ordinal,
    GroupedVerifierMTPInputMixAdmission &admission) noexcept
{
    const bool fc_is_float =
        (invocation.fc.floating_weights != nullptr) &&
        (invocation.fc.encoding == WeightEncoding::FP16 ||
         invocation.fc.encoding == WeightEncoding::BF16 ||
         invocation.fc.encoding == WeightEncoding::FP32);
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        !invocation.hidden_in || !invocation.hidden_norm_gamma || !invocation.norm_hidden_out ||
        !invocation.embedding_in || !invocation.embedding_norm_gamma || !invocation.norm_embedding_out ||
        !invocation.projected_out ||
        (invocation.fc.encoding != WeightEncoding::NativeQuantised && !fc_is_float) ||
        !invocation.scratch ||
        invocation.scratch_bytes < groupedVerifierMTPInputMixScratchBytes(
            invocation.row_capacity, invocation.hidden))
    {
        return hipErrorInvalidValue;
    }

    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess) return st;

    int cu_count = 0;
    int arch_major = 0;
    int warp_size = 0;
    try
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device_ordinal);
        cu_count = hw.compute_units;
        arch_major = llaminar2::rocmHardwareArchMajor(hw);
        warp_size = hw.native_wave_width;
        st = (cu_count > 0 && warp_size > 0) ? hipSuccess : hipErrorInvalidDevice;
    }
    catch (...)
    {
        st = hipErrorInvalidDevice;
    }

    const int fc_cb = invocation.fc.quantised.codebook_id;
    const bool fast_geom = (invocation.hidden == 2560 || invocation.hidden == 2048);
    const bool fast_cb = fc_is_float || (fast_geom && (fc_cb == 19 || fc_cb == 8 || fc_cb == 7 || fc_cb == 5));
    const bool try_m1_1024 =
        !fc_is_float && (fc_cb == 19) && (invocation.hidden == 2560) && (arch_major == 9) && (warp_size == 64) &&
        (cu_count >= 40) && (invocation.row_capacity == 1) && (invocation.fc.k_partitions == 16);
    const void *fn = nullptr;
    int launch_threads = kThreads;
    int max_blocks_per_cu = 0;
    bool use_m1_1024 = false;
    if (st == hipSuccess && try_m1_1024)
    {
        const void *m1_fn = reinterpret_cast<const void *>(&groupedVerifierMTPInputMix1024M1Q8Kernel);
        int m1_per_cu = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&m1_per_cu, m1_fn, 512, 0) == hipSuccess &&
            m1_per_cu >= 2)
        {
            fn = m1_fn;
            launch_threads = 512;
            max_blocks_per_cu = m1_per_cu;
            use_m1_1024 = true;
        }
    }
    if (!use_m1_1024)
    {
        if (fc_is_float)
        {
            fn = detail::getMTPInputMixVerifierKernelFloat();
        }
        else if (fast_cb)
        {
            fn = (fc_cb == 19) ? reinterpret_cast<const void *>(&groupedVerifierMTPInputMix1024Kernel<19>)
               : (fc_cb == 8)  ? reinterpret_cast<const void *>(&groupedVerifierMTPInputMix1024Kernel<8>)
               : (fc_cb == 7)  ? reinterpret_cast<const void *>(&groupedVerifierMTPInputMix1024Kernel<7>)
                               : reinterpret_cast<const void *>(&groupedVerifierMTPInputMix1024Kernel<5>);
        }
        else
        {
            fn = reinterpret_cast<const void *>(&groupedVerifierMTPInputMixGenericKernel);
        }
        launch_threads = fast_cb ? kThreads1024 : kThreads;
        if (st == hipSuccess && cu_count > 0)
            st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    }
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    GroupedVerifierMTPInputMixInvocation bound = invocation;
    if (!fast_cb)
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmGroupedVerifierMTPInputMix",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device_ordinal),
            "fc=" + std::to_string(fc_cb));
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidDevice;
    }

    admission.invocation = bound;
    admission.function = fn;
    admission.block_dim = static_cast<unsigned>(launch_threads);
    const int per_cu = use_m1_1024 ? 2 : (fast_cb ? 1 : std::min(max_blocks_per_cu, 4));
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
    // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with cross-CTA barriers.
    const int usable_cus = (per_cu == 1)
        ? llaminar2::rocmSafe1WGPerCUPersistentCUs(arch_major, warp_size, cu_count)
        : cu_count;
    admission.grid_dim = static_cast<unsigned>(usable_cus * per_cu);
    return hipSuccess;
}

hipError_t launchROCmGroupedVerifierMTPInputMix(
    const GroupedVerifierMTPInputMixAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!stream || !admission.function || admission.grid_dim == 0u || admission.block_dim == 0u)
        return hipErrorInvalidValue;
    GroupedVerifierMTPInputMixInvocation arg = admission.invocation;
    void *params[] = {&arg};
    return hipLaunchKernel(
        admission.function,
        dim3(admission.grid_dim, 1u, 1u),
        dim3(admission.block_dim, 1u, 1u),
        params,
        0u,
        stream);
}
} // namespace llaminar2::rocm::grouped_verifier_mtp_input_mix
