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

    template <int BlockThreads>
    __device__ __forceinline__ void runMTPInputMixPhase1(
        const GroupedVerifierMTPInputMixInvocation &inv,
        int live,
        std::int8_t *concat_q8,
        float2 *concat_meta,
        float *lds_buf) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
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
                std::int8_t *q8_hi = concat_q8 + (static_cast<std::size_t>(task) * 2u + 1u) * h_u;
                float2 *meta_hi = concat_meta + (static_cast<std::size_t>(task) * 2u + 1u) * bh_u;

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
                const std::size_t b0_q8 = (static_cast<std::size_t>(row) * 8u) * h_u;
                const std::size_t b0_meta = (static_cast<std::size_t>(row) * 8u) * bh_u;
                runExactEmbeddingRMSNormRow<BlockThreads>(
                    inv.embedding_in + row_off,
                    inv.embedding_norm_gamma,
                    inv.norm_embedding_out + row_off,
                    concat_q8 + b0_q8,
                    concat_meta + b0_meta,
                    H, inv.eps, lds_buf, tid);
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
            if (task + gdim < total_p1_tasks)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /**
     * @brief L1I-resident 80x512 (2 CTAs/CU, 31,232 B LDS) M=1 Q8_0 MTP InputMix megakernel.
     *
     * Targets GFX906 (`row_capacity == 1`, `H = 2560`, `fc == Q8_0`, `fc.k_partitions == 16`):
     *   - Phase 1: 5-CTA vectorized RMSNorm + Q8 (`bid = 0..3` hidden branches, `bid = 4` embedding).
     *   - Phase 2: 80x512 2-lane/col `loadBufNt4` `Pipe=2` `fc [2560, 5120]` (`440 GB/s`, 0-ULP exact).
     */
    __global__ __launch_bounds__(512, 2)
    void groupedVerifierMTPInputMix512M1Q8Kernel(GroupedVerifierMTPInputMixInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int K = 5120;
        __shared__ alignas(64) std::uint8_t lds[31232];

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
        auto *concat_meta = reinterpret_cast<float2 *>(
            raw + align64(kBarrierBytes) + align64(4u * 2u * static_cast<std::size_t>(H) * sizeof(std::int8_t)));

        unsigned barrier_phase = 0u;
        runMTPInputMixPhase1<512>(inv, live, concat_q8, concat_meta, reinterpret_cast<float *>(lds));
        gridBarrier1024<false>(bar, gridDim.x, barrier_phase, bid < 5);

        // Phase 2: 80x512 2-lane/col loadBufNt4 Pipe=2 Q8_0 fc [2560, 5120], M_eff = 4, kp = 16!
        auto *lds_u4 = reinterpret_cast<uint4 *>(lds);
        const auto *lds_i4 = reinterpret_cast<const int4 *>(lds);
        float *lds_sc = reinterpret_cast<float *>(lds + 20480u);
        float *lds_fold = reinterpret_cast<float *>(lds + 23040u);
        const auto *src_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(concat_q8));
        for (int i = tid; i < 4 * 320; i += 512)
            lds_u4[i] = fast_cb::loadG4<false>(src_u4 + i);
        const float2 *src_m = fast_cb::uniformPtr(concat_meta);
        for (int i = tid; i < 4 * 160; i += 512)
            lds_sc[i] = src_m[i].x;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const auto up = fast_cb::hoistUniformPlanes(inv.fc.quantised, static_cast<std::uint32_t>(H));
        const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
        const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
        const int lc = lane >> 1;
        const int hp = lane & 1;
        const int col = (bid << 5) + lc;
        auto ld = [&](int bk, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 2560u + static_cast<std::uint32_t>(col);
            wv = fast_cb::loadBufNt4(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
            sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
        };
        auto cs = [&](int bk, const uint4 &wv, std::uint16_t sv, float (&acc)[2]) __attribute__((always_inline)) {
            const float wsf = __half2float(__ushort_as_half(sv));
            const int w0 = static_cast<int>(wv.x), w1 = static_cast<int>(wv.y);
            const int w2 = static_cast<int>(wv.z), w3 = static_cast<int>(wv.w);
#pragma unroll
            for (int rp = 0; rp < 2; ++rp)
            {
                const int r0 = rp << 1;
                const int r1 = r0 | 1;
                const int4 a0 = lds_i4[((r0 * 160 + bk) << 1) + hp];
                const int4 a1 = lds_i4[((r1 * 160 + bk) << 1) + hp];
                int d0 = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                d0 = rocm_integer_contract::signedDot4(a0.y, w1, d0);
                d0 = rocm_integer_contract::signedDot4(a0.z, w2, d0);
                d0 = rocm_integer_contract::signedDot4(a0.w, w3, d0);
                int d1 = rocm_integer_contract::signedDot4(a1.x, w0, 0);
                d1 = rocm_integer_contract::signedDot4(a1.y, w1, d1);
                d1 = rocm_integer_contract::signedDot4(a1.z, w2, d1);
                d1 = rocm_integer_contract::signedDot4(a1.w, w3, d1);
                const int f0 = pairSumXor1Prefix(d0);
                const int f1 = pairSumXor1Prefix(d1);
                const int dm = (hp == 0) ? f0 : f1;
                const int rm = (hp == 0) ? r0 : r1;
                acc[rp] = device_fp32_contract::add(
                    acc[rp], device_native_quantised_contract::singleScaleBlock(dm, wsf, lds_sc[rm * 160 + bk]));
            }
        };
        const int b0 = wave * 20;
        float a0[2]{}, a1[2]{};
        uint4 wA{}, wB{};
        std::uint16_t sA = 0u, sB = 0u;
        ld(b0, wA, sA);
#pragma unroll 1
        for (int j = 0; j < 10; j += 2)
        {
            ld(b0 + j + 1, wB, sB); cs(b0 + j, wA, sA, a0);
            ld(b0 + j + 2, wA, sA); cs(b0 + j + 1, wB, sB, a0);
        }
#pragma unroll 1
        for (int j = 10; j < 18; j += 2)
        {
            ld(b0 + j + 1, wB, sB); cs(b0 + j, wA, sA, a1);
            ld(b0 + j + 2, wA, sA); cs(b0 + j + 1, wB, sB, a1);
        }
        ld(b0 + 19, wB, sB);
        cs(b0 + 18, wA, sA, a1);
        cs(b0 + 19, wB, sB, a1);
#pragma unroll
        for (int rp = 0; rp < 2; ++rp)
        {
            const int rm = (rp << 1) | hp;
            lds_fold[rm * 512 + (wave * 2 + 0) * 32 + lc] = a0[rp];
            lds_fold[rm * 512 + (wave * 2 + 1) * 32 + lc] = a1[rp];
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < 128)
        {
            const int rf = tid >> 5;
            const int cf = tid & 31;
            const float *fp = lds_fold + rf * 512 + cf;
            float s = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 16; ++pi)
                s = device_fp32_contract::add(s, fp[pi * 32]);
            inv.projected_out[static_cast<std::size_t>(rf) * static_cast<std::size_t>(H) +
                              static_cast<std::size_t>((bid << 5) + cf)] = s;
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
    const bool try_m1_512 =
        fast_q8 && (arch_major == 9) && (warp_size == 64) && (cu_count >= 40) &&
        (invocation.row_capacity == 1) && (invocation.fc.k_partitions == 16);
    const void *fn = nullptr;
    int launch_threads = kThreads;
    int max_blocks_per_cu = 0;
    bool use_m1_512 = false;
    if (st == hipSuccess && try_m1_512)
    {
        const void *m1_fn = reinterpret_cast<const void *>(&groupedVerifierMTPInputMix512M1Q8Kernel);
        int m1_per_cu = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&m1_per_cu, m1_fn, 512, 0) == hipSuccess &&
            cu_count * m1_per_cu >= 80)
        {
            fn = m1_fn;
            launch_threads = 512;
            max_blocks_per_cu = m1_per_cu;
            use_m1_512 = true;
        }
    }
    if (!use_m1_512)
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
    admission.grid_dim = use_m1_512
        ? 80u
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
