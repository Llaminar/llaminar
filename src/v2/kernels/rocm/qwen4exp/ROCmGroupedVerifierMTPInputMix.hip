/**
 * @file ROCmGroupedVerifierMTPInputMix.hip
 * @brief Persistent 60x1024 cooperative ROCm MTP InputMix megakernel (`norm_hidden` +
 *        `norm_embedding` + `concat` + `fc` across `4*live` rows) with `Q8_0` fast path
 *        and complete 19-codebook general entry point.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierMTPInputMix.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_mtp_input_mix
{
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
            if (H == 2560)
            {
                if (tid < 640)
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
                    float *lds_vals = lds_buf + 256;
                    auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                    for (int q = tid; q < 640; q += BlockThreads)
                    {
                        const uint4 pu = fast_cb::loadG4<false>(src + (q << 2));
                        lds_vals4[q] = make_float4(__uint_as_float(pu.x), __uint_as_float(pu.y),
                                                   __uint_as_float(pu.z), __uint_as_float(pu.w));
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    float partial = 0.0f;
                    if (tid < 256)
                    {
#pragma unroll
                        for (int k = 0; k < 10; ++k)
                        {
                            const float vk = lds_vals[tid + k * 256];
                            partial = fmaf(vk, vk, partial);
                        }
                    }
                    (void)qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], 2560, inv.eps);
                    for (int q = tid; q < 640; q += BlockThreads)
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
     * @brief L1I-resident 1-CTA/CU 1024-thread M=1 Q8_0 MTP InputMix megakernel.
     *
     * Targets GFX9 (`cu_count >= 40`, `row_capacity == 1`, `H = 2560`, `fc == Q8_0`, `fc.k_partitions == 16`):
     *   - Phase 1: 5-CTA vectorized RMSNorm + Q8 (`bid = 0..3` hidden branches, `bid = 4` embedding),
     *     followed by one deduplicated 5-half LDS load (`norm_embedding` once + `norm_hidden[0..3]`).
     *   - Phase 2: 64B-aligned even-column (`42..44` cols/CTA on 60 CUs) 16-wave 1-lane/col S32 coalesced
     *     `fc [2560, 5120]` in FIFO `w0 -> w1 -> s32` consume order:
     *       * `waves 0..7` (`bk = 0..79`, shared `norm_embedding`): 1-branch `Pipe=3` (4x less LDS & VALU!).
     *       * `waves 8..15` (`bk = 80..159`, `norm_hidden[0..3]`): 4-branch `Pipe=2` with `w0`-first FIFO dots.
     *     Preserves exact 16-partition `pi = 0..15` FP32 fold order (0-ULP bit-identical, 24.6 KB LDS).
     */
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierMTPInputMix1024M1Q8Kernel(GroupedVerifierMTPInputMixInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int K = 5120;
        // 5 * 2560 B q8 (12,800 B) + 5 * 80 floats meta (1,600 B) + 40 * 64 floats fold / Phase 1 sums (10,240 B) = 24,640 B!
        __shared__ alignas(64) std::uint8_t lds[24704];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
        auto *concat_meta = reinterpret_cast<float2 *>(
            raw + align64(kBarrierBytes) + align64(4u * 2u * static_cast<std::size_t>(H) * sizeof(std::int8_t)));
        {
            unsigned barrier_phase = 0u;
            runMTPInputMixPhase1<kThreads1024>(inv, live, concat_q8, concat_meta, reinterpret_cast<float *>(lds));
            gridBarrier1024<false>(bar, gridDim.x, barrier_phase, static_cast<int>(blockIdx.x) < 5);
        }

        int tid = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(tid));
#endif
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        // Deduplicated 5-half LDS stage: slot 0 = shared norm_embedding (half 0), slots 1..4 = norm_hidden[0..3] (halves 1,3,5,7).
        auto *lds_u4 = reinterpret_cast<uint4 *>(lds);                  // 5 * 2560 = 12,800 B (800 uint4)
        const auto *lds_i4 = reinterpret_cast<const int4 *>(lds);
        float *lds_sc = reinterpret_cast<float *>(lds + 12800u);        // 5 * 80 * 4 = 1,600 B (400 floats)
        float *lds_fold = reinterpret_cast<float *>(lds + 14464u);      // 40 * 64 * 4 = 10,240 B
        const auto *src_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(concat_q8));
        if (tid < 800)
        {
            const int slot = tid / 160;
            const int rem = tid - slot * 160;
            const int src_half = (slot == 0) ? 0 : (slot * 2 - 1);
            lds_u4[tid] = fast_cb::loadG4<false>(src_u4 + src_half * 160 + rem);
        }
        const float2 *src_m = fast_cb::uniformPtr(concat_meta);
        if (tid < 400)
        {
            const int slot = tid / 80;
            const int rem = tid - slot * 80;
            const int src_half = (slot == 0) ? 0 : (slot * 2 - 1);
            lds_sc[tid] = src_m[src_half * 80 + rem].x;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        // Even 64B-aligned column partition (`42` or `44` cols/CTA on 60 CUs, `<= 64` for all `gdim >= 40`).
        const int c0 = __builtin_amdgcn_readfirstlane(((bid * (H >> 1)) / gdim) << 1);
        const int c1 = __builtin_amdgcn_readfirstlane((((bid + 1) * (H >> 1)) / gdim) << 1);
        const int nc = c1 - c0;
        if (lane < nc)
        {
            const auto up = fast_cb::hoistUniformPlanes(inv.fc.quantised, static_cast<std::uint32_t>(H));
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
            const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
            const std::uint32_t pv0 = col_u << 5u;
            const std::uint32_t sv0 = (col_u & ~1u) << 1u;
            const bool odd = (col_u & 1u) != 0u;
            const int b0 = wave * 10;
            auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint32_t &s32) __attribute__((always_inline)) {
                const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                w0 = fast_cb::loadBufSlc4(r_wp, pv0, bku * (2560u << 5u));
                w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, bku * (2560u << 5u));
                s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * (2560u << 1u));
            };
            if (wave < 8)
            {
                // Shared `norm_embedding` half (`bk = 0..79`): 1 branch (4x less LDS & VALU!), Pipe=3 FIFO!
                float ac = 0.0f;
                auto cs1 = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                    const int4 a0 = lds_i4[bk << 1];
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    const int4 a1 = lds_i4[(bk << 1) | 1];
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    const std::uint16_t sv = odd
                        ? static_cast<std::uint16_t>(s32 >> 16u)
                        : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                    const float wsf = __half2float(__ushort_as_half(sv));
                    ac = device_fp32_contract::add(
                        ac, device_native_quantised_contract::singleScaleBlock(d, wsf, lds_sc[bk]));
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint32_t sA = 0u, sB = 0u, sC = 0u;
                ld(b0 + 0, w0A, w1A, sA);
                ld(b0 + 1, w0B, w1B, sB);
                ld(b0 + 2, w0C, w1C, sC);
#pragma unroll 1
                for (int j = 0; j < 6; j += 3)
                {
                    cs1(b0 + j + 0, w0A, w1A, sA); ld(b0 + j + 3, w0A, w1A, sA);
                    cs1(b0 + j + 1, w0B, w1B, sB); ld(b0 + j + 4, w0B, w1B, sB);
                    cs1(b0 + j + 2, w0C, w1C, sC); ld(b0 + j + 5, w0C, w1C, sC);
                }
                cs1(b0 + 6, w0A, w1A, sA); ld(b0 + 9, w0A, w1A, sA);
                cs1(b0 + 7, w0B, w1B, sB);
                cs1(b0 + 8, w0C, w1C, sC);
                cs1(b0 + 9, w0A, w1A, sA);
                lds_fold[wave * 64 + lane] = ac;
            }
            else
            {
                // Branch-specific `norm_hidden[0..3]` half (`bk = 80..159`, LDS rows 1..4): Pipe=2 FIFO `w0 -> w1 -> s32`!
                float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
                auto cs4 = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint32_t s32) __attribute__((always_inline)) {
                    const int lb = bk - 80;
                    const int i0 = 80 + lb, i1 = 160 + lb, i2 = 240 + lb, i3 = 320 + lb;
                    auto dot4 = [](const int4 &a, const uint4 &w, int acc) __attribute__((always_inline)) -> int {
                        acc = rocm_integer_contract::signedDot4(a.x, static_cast<int>(w.x), acc);
                        acc = rocm_integer_contract::signedDot4(a.y, static_cast<int>(w.y), acc);
                        acc = rocm_integer_contract::signedDot4(a.z, static_cast<int>(w.z), acc);
                        acc = rocm_integer_contract::signedDot4(a.w, static_cast<int>(w.w), acc);
                        return acc;
                    };
                    // Consume w0 across all 4 branches while w1 & s32 are still in flight!
                    int d0 = dot4(lds_i4[i0 << 1], w0, 0);
                    int d1 = dot4(lds_i4[i1 << 1], w0, 0);
                    int d2 = dot4(lds_i4[i2 << 1], w0, 0);
                    int d3 = dot4(lds_i4[i3 << 1], w0, 0);
                    // Consume w1 across all 4 branches while s32 is still in flight!
                    d0 = dot4(lds_i4[(i0 << 1) | 1], w1, d0);
                    d1 = dot4(lds_i4[(i1 << 1) | 1], w1, d1);
                    d2 = dot4(lds_i4[(i2 << 1) | 1], w1, d2);
                    d3 = dot4(lds_i4[(i3 << 1) | 1], w1, d3);
                    // Unpack s32 LAST after all 32 sdot4s complete!
                    const std::uint16_t sv = odd
                        ? static_cast<std::uint16_t>(s32 >> 16u)
                        : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                    const float wsf = __half2float(__ushort_as_half(sv));
                    ac0 = device_fp32_contract::add(ac0, device_native_quantised_contract::singleScaleBlock(d0, wsf, lds_sc[i0]));
                    ac1 = device_fp32_contract::add(ac1, device_native_quantised_contract::singleScaleBlock(d1, wsf, lds_sc[i1]));
                    ac2 = device_fp32_contract::add(ac2, device_native_quantised_contract::singleScaleBlock(d2, wsf, lds_sc[i2]));
                    ac3 = device_fp32_contract::add(ac3, device_native_quantised_contract::singleScaleBlock(d3, wsf, lds_sc[i3]));
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{};
                std::uint32_t sA = 0u, sB = 0u;
                ld(b0 + 0, w0A, w1A, sA);
#pragma unroll 1
                for (int j = 0; j < 8; j += 2)
                {
                    ld(b0 + j + 1, w0B, w1B, sB); cs4(b0 + j + 0, w0A, w1A, sA);
                    ld(b0 + j + 2, w0A, w1A, sA); cs4(b0 + j + 1, w0B, w1B, sB);
                }
                ld(b0 + 9, w0B, w1B, sB);
                cs4(b0 + 8, w0A, w1A, sA);
                cs4(b0 + 9, w0B, w1B, sB);
                const int hw = wave - 8;
                lds_fold[(8 + 0 * 8 + hw) * 64 + lane] = ac0;
                lds_fold[(8 + 1 * 8 + hw) * 64 + lane] = ac1;
                lds_fold[(8 + 2 * 8 + hw) * 64 + lane] = ac2;
                lds_fold[(8 + 3 * 8 + hw) * 64 + lane] = ac3;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (wave < 4 && lane < nc)
        {
            const float *fp_emb = lds_fold + lane;
            const float *fp_hid = lds_fold + (8 + wave * 8) * 64 + lane;
            float s = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 8; ++pi)
                s = device_fp32_contract::add(s, fp_emb[pi * 64]);
#pragma unroll
            for (int pi = 0; pi < 8; ++pi)
                s = device_fp32_contract::add(s, fp_hid[pi * 64]);
            inv.projected_out[static_cast<std::size_t>(wave) * static_cast<std::size_t>(H) +
                              static_cast<std::size_t>(c0 + lane)] = s;
        }
        (void)K;
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierMTPInputMix1024Q8Kernel(GroupedVerifierMTPInputMixInvocation inv)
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

        // Phase 2: 60x1024 `slc`-Only Q8_0 `fc` Projection `[H, 2*H]` across `M_eff = 4 * live` rows!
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
                const int max_chunk = denseBalancedMaxChunkCols<19>(K, inv.fc.k_partitions);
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
                        denseQuantisedProjStagedChunk1024<19, 4>(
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
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        !invocation.hidden_in || !invocation.hidden_norm_gamma || !invocation.norm_hidden_out ||
        !invocation.embedding_in || !invocation.embedding_norm_gamma || !invocation.norm_embedding_out ||
        !invocation.projected_out ||
        invocation.fc.encoding != WeightEncoding::NativeQuantised ||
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
    st = hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device_ordinal);
    if (st == hipSuccess)
        st = hipDeviceGetAttribute(&arch_major, hipDeviceAttributeComputeCapabilityMajor, device_ordinal);
    if (st == hipSuccess)
        st = hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, device_ordinal);

    const bool fast_q8 = (invocation.fc.quantised.codebook_id == 19) && (invocation.hidden == 2560);
    const bool try_m1_1024 =
        fast_q8 && (arch_major == 9) && (warp_size == 64) && (cu_count >= 40) &&
        (invocation.row_capacity == 1) && (invocation.fc.k_partitions == 16);
    const void *fn = nullptr;
    int launch_threads = kThreads;
    int max_blocks_per_cu = 0;
    bool use_m1_1024 = false;
    if (st == hipSuccess && try_m1_1024)
    {
        const void *m1_fn = reinterpret_cast<const void *>(&groupedVerifierMTPInputMix1024M1Q8Kernel);
        int m1_per_cu = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&m1_per_cu, m1_fn, kThreads1024, 0) == hipSuccess &&
            m1_per_cu >= 1)
        {
            fn = m1_fn;
            launch_threads = kThreads1024;
            max_blocks_per_cu = m1_per_cu;
            use_m1_1024 = true;
        }
    }
    if (!use_m1_1024)
    {
        fn = fast_q8
            ? reinterpret_cast<const void *>(&groupedVerifierMTPInputMix1024Q8Kernel)
            : reinterpret_cast<const void *>(&groupedVerifierMTPInputMixGenericKernel);
        launch_threads = fast_q8 ? kThreads1024 : kThreads;
        if (st == hipSuccess && cu_count > 0)
            st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    }
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    GroupedVerifierMTPInputMixInvocation bound = invocation;
    if (!fast_q8)
    {
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidDevice;
    }

    admission.invocation = bound;
    admission.function = fn;
    admission.block_dim = static_cast<unsigned>(launch_threads);
    admission.grid_dim = use_m1_1024
        ? static_cast<unsigned>(cu_count)
        : static_cast<unsigned>(cu_count * (fast_q8 ? 1 : std::min(max_blocks_per_cu, 4)));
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
