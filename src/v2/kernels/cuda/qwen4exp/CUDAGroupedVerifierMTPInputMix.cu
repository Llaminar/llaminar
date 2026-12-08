/**
 * @file CUDAGroupedVerifierMTPInputMix.cu
 * @brief Persistent cooperative CUDA MTP InputMix megakernels (`M = 1` Q8_0 4-CTA/SM fast path,
 *        multi-row `M = 1..16` Q8_0 fast path, and complete all-19-codebook general path).
 *
 * Arithmetic contracts (0-ULP bit-identical to unfused standalone CUDA stages):
 * - `norm_hidden`: exact 256-lane `qwen4exp::branch_norm_native` tree (`normKernel`).
 * - `norm_embedding`: exact `rmsnorm_fp32_kernel` reduction tree (virtual 1024-thread / 32-warp
 *   stride when `H > 256`, 256-thread / 8-warp stride when `H <= 256`).
 * - SingleQ8: exact `original_single_q8::cudaScale` / `cudaCode` warp-32 blockwise quantization.
 * - `fc` (`[H, 2*H]` across `4 * live` rows): exploits shared `norm_embedding` across all 4
 *   branch rows (`K = 0..H-1`) and single streaming weight reads (`ld.global.cs`) across all 4
 *   `norm_hidden` branches (`K = H..2*H-1`), folding K-partitions in strict ascending `__fadd_rn`
 *   order matching `cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule`.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMTPInputMix.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/OriginalSingleQ8Block32.cuh"
#include "kernels/cuda/moe/CUDARetainedHCPrefix.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::grouped_verifier_mtp_input_mix
{
namespace
{
    constexpr unsigned kThreads = 256u;
    constexpr unsigned kMaxFastHidden = 2560u;
    constexpr unsigned kPartChunk = 16u;

    __device__ __forceinline__ int2 ldGlobalCsInt2(const int2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        int2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint16_t ldGlobalCsU16(const uint16_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    /** @brief Exact 0-ULP `rmsnorm_fp32_kernel` row emulation inside a 256-thread CTA + SingleQ8. */
    __device__ __forceinline__ void runExactCUDAEmbeddingRMSNormRow(
        const float *__restrict__ row_in,
        const float *__restrict__ gamma,
        float *__restrict__ row_out,
        float *__restrict__ concat_row_base,
        std::int8_t *__restrict__ q8_dst,
        float *__restrict__ sc_dst,
        int H,
        float eps,
        float *__restrict__ sh_buf,
        unsigned tid)
    {
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const int v_stride = (H <= 256) ? 256 : 1024;
        const int v_groups = v_stride >> 8; // 1 or 4
        const int v_warps = v_stride >> 5;  // 8 or 32

        // Emulate exact `rmsnorm_fp32_kernel` virtual thread assignment (stride = 256 or 1024).
#pragma unroll 1
        for (int g = 0; g < v_groups; ++g)
        {
            const int vtid = (g << 8) + static_cast<int>(tid);
            float sum_sq = 0.0f;
            for (int i = vtid; i < H; i += v_stride)
            {
                const float v = row_in[i];
                sum_sq += v * v;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
            if (lane == 0u)
                sh_buf[static_cast<unsigned>(g) * 8u + warp] = sum_sq;
        }
        __syncthreads();

        if (tid < 32u)
        {
            float v = (static_cast<int>(tid) < v_warps) ? sh_buf[tid] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            if (tid == 0u)
                sh_buf[0] = v;
        }
        __syncthreads();

        const float inv_rms = rsqrtf(sh_buf[0] / static_cast<float>(H) + eps);
        const unsigned blocks_h = static_cast<unsigned>(H) >> 5;
        const std::size_t h_sz = static_cast<std::size_t>(H);

        // Normalize + quantize in complete warp-32 K32 blocks (no extra CTA barrier needed).
#pragma unroll 1
        for (unsigned blk = warp; blk < blocks_h; blk += 8u)
        {
            const unsigned c = (blk << 5) | lane;
            const float out = row_in[c] * inv_rms * gamma[c];
            row_out[c] = out;
            if (concat_row_base != nullptr)
            {
                const std::uint32_t bits = __float_as_uint(out);
                reinterpret_cast<std::uint32_t *>(concat_row_base + 0u * h_sz)[c] = bits;
                reinterpret_cast<std::uint32_t *>(concat_row_base + 2u * h_sz)[c] = bits;
                reinterpret_cast<std::uint32_t *>(concat_row_base + 4u * h_sz)[c] = bits;
                reinterpret_cast<std::uint32_t *>(concat_row_base + 6u * h_sz)[c] = bits;
            }
            original_single_q8::publish(out, true, q8_dst + (blk << 5), sc_dst + blk, nullptr, lane);
        }
    }

    /** @brief Exact 0-ULP `normKernel` (256-lane branch RMSNorm) + concat hi-half + SingleQ8. */
    __device__ __forceinline__ void runExactBranchRMSNormTask(
        const float *__restrict__ src,
        const float *__restrict__ gain,
        float *__restrict__ nh_dst,
        float *__restrict__ cc_hi,
        std::int8_t *__restrict__ q8_dst,
        float *__restrict__ sc_dst,
        int H,
        float eps,
        float *__restrict__ sh_norm256,
        unsigned tid)
    {
        float partial = 0.0f;
        for (int c = static_cast<int>(tid); c < H; c += static_cast<int>(kThreads))
        {
            const float v = src[c];
            partial = fmaf(v, v, partial);
        }
        const float total = qwen4exp::branch_norm_native::squareSum(partial, sh_norm256, tid, true);
        const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total, H, eps);

        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned blocks_h = static_cast<unsigned>(H) >> 5;
#pragma unroll 1
        for (unsigned blk = warp; blk < blocks_h; blk += 8u)
        {
            const unsigned c = (blk << 5) | lane;
            const float nv = qwen4exp::branch_norm_native::normalizedElement(src[c], inv_rms, gain[c]);
            nh_dst[c] = nv;
            if (cc_hi != nullptr)
                reinterpret_cast<std::uint32_t *>(cc_hi)[c] = __float_as_uint(nv);
            original_single_q8::publish(nv, true, q8_dst + (blk << 5), sc_dst + blk, nullptr, lane);
        }
    }

    /** @brief Run Phase 1 norms across all `5 * live` tasks into compact Q8 scratch slots. */
    __device__ __forceinline__ void runInputMixPhase1(
        const GroupedVerifierMTPInputMixInvocation &inv,
        int live,
        std::int8_t *__restrict__ compact_q8,
        float *__restrict__ compact_sc,
        float *__restrict__ sh_norm256)
    {
        const unsigned tid = threadIdx.x;
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int H = inv.hidden;
        const std::size_t h_sz = static_cast<std::size_t>(H);
        const std::size_t bh_sz = h_sz >> 5;
        const int n_hidden = live * 4;
        const int total_tasks = live * 5;

#pragma unroll 1
        for (int task = bid; task < total_tasks; task += gdim)
        {
            if (task < n_hidden)
            {
                const int row = task >> 2;
                const int br = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * h_sz;
                const std::size_t slot = static_cast<std::size_t>(row) * 5u + static_cast<std::size_t>(br + 1);
                float *cc_hi = inv.concat_out
                    ? (inv.concat_out + (static_cast<std::size_t>(task) * 2u + 1u) * h_sz)
                    : nullptr;
                runExactBranchRMSNormTask(
                    inv.hidden_in + base,
                    inv.hidden_norm_gamma + static_cast<std::size_t>(br) * h_sz,
                    inv.norm_hidden_out + base,
                    cc_hi,
                    compact_q8 + slot * h_sz,
                    compact_sc + slot * bh_sz,
                    H, inv.eps, sh_norm256, tid);
            }
            else
            {
                const int row = task - n_hidden;
                const std::size_t row_off = static_cast<std::size_t>(row) * h_sz;
                const std::size_t slot = static_cast<std::size_t>(row) * 5u;
                float *cc_row = inv.concat_out
                    ? (inv.concat_out + static_cast<std::size_t>(row) * 8u * h_sz)
                    : nullptr;
                runExactCUDAEmbeddingRMSNormRow(
                    inv.embedding_in + row_off,
                    inv.embedding_norm_gamma,
                    inv.norm_embedding_out + row_off,
                    cc_row,
                    compact_q8 + slot * h_sz,
                    compact_sc + slot * bh_sz,
                    H, inv.eps, sh_norm256, tid);
            }
            if (task + gdim < total_tasks)
                __syncthreads();
        }
    }

    /** @brief Phase-exclusive SMEM for 4-CTA/SM M=1 Q8_0 MTP InputMix (17,280 B <= 25 KB on sm_86 MaxShared). */
    struct MTPInputMixM1Q8Shared
    {
        alignas(16) std::int8_t act_codes[5u * kMaxFastHidden];       // 12,800 B (flat stride = H)
        alignas(16) float act_scales[5u * (kMaxFastHidden / 32u)];    //  1,600 B (flat stride = H/32)
        union
        {
            float norm256[256];                                       //  1,024 B
            struct
            {
                float emb_part[kPartChunk][8];                        //    512 B
                float hid_part[4][kPartChunk][8];                     //  2,048 B
                float emb_acc[8];                                     //     32 B
                float br_acc[4][8];                                   //    128 B
            } fold;                                                   //  2,720 B
        };
    };
    static_assert(sizeof(MTPInputMixM1Q8Shared) <= 17408u);

    /**
     * @brief Persistent 4-CTA/SM M=1 Q8_0 MTP InputMix megakernel (1 grid.sync(), 1-pass weight stream).
     *
     * Stages compact 5-slot Q8 activations (`[emb, hid0..3]`) in SMEM (<= 14.4 KB) once per CTA,
     * then executes exact 8-column tiles (`320` tiles = 1.000 exact wave on 82-SM sm_86 with 2-SM reserve):
     * - `4` lanes/col x `int2` = `256 B` contiguous coalesced `ld.global.cs.v2.u32` streaming loads.
     * - Shared `norm_embedding` half (`b < H/32`) runs 1 dot product broadcast across all 4 branches.
     * - 4-branch `norm_hidden` half (`b >= H/32`) reads each weight once and runs 4 DP4A dots.
     */
    __global__ __launch_bounds__(kThreads, 4)
    void cudaGroupedVerifierMTPInputMixM1Q8Kernel(
        const __grid_constant__ GroupedVerifierMTPInputMixInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > inv.row_capacity)
            __trap();

        __shared__ MTPInputMixM1Q8Shared sh;
        auto grid = cooperative_groups::this_grid();
        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *compact_q8 = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *compact_sc = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        // Phase 1: Parallel 4-branch hidden norm + exact embedding norm + concat + SingleQ8.
        runInputMixPhase1(inv, 1, compact_q8, compact_sc, sh.norm256);
        grid.sync();

        // Phase 2: Vectorized stage of all 5 compact Q8 slots into CTA SMEM (stride = H / blocks_h).
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned blocks_h = H >> 5;
        const unsigned total_q8_u4 = (5u * H) >> 4;
        const auto *src_u4 = reinterpret_cast<const uint4 *>(compact_q8);
        auto *dst_u4 = reinterpret_cast<uint4 *>(sh.act_codes);
#pragma unroll 1
        for (unsigned i = tid; i < total_q8_u4; i += kThreads)
            dst_u4[i] = src_u4[i];
        const unsigned total_sc = 5u * blocks_h;
        for (unsigned i = tid; i < total_sc; i += kThreads)
            sh.act_scales[i] = compact_sc[i];
        __syncthreads();

        const auto &w = inv.fc.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned total_blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(inv.fc.k_partitions);
        const unsigned bps = static_cast<unsigned>(inv.fc.blocks_per_partition);
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
        float *out = inv.fc.output;

        const unsigned col_in_tile = lane >> 2; // 0..7
        const unsigned q_part = lane & 3u;      // 0..3
        const unsigned num_tiles = (n + 7u) >> 3;
        const bool even_split = ((kb & 1u) == 0u) && ((kb >> 1) * bps == blocks_h);

#pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < num_tiles; tile += gridDim.x)
        {
            const unsigned col_base = tile << 3;
            const unsigned col = col_base + col_in_tile;
            const bool valid_col = (col < n);

            if (even_split)
            {
                const unsigned half_kb = kb >> 1;
                if (tid < 8u)
                    sh.fold.emb_acc[tid] = 0.0f;

                // Part A: Shared embedding half (partitions 0 .. half_kb - 1), 1 dot product reused 4x.
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < half_kb; p_base += kPartChunk)
                {
                    const unsigned chunk = min(kPartChunk, half_kb - p_base);
#pragma unroll 1
                    for (unsigned dp = warp; dp < chunk; dp += 8u)
                    {
                        const unsigned b_begin = (p_base + dp) * bps;
                        const unsigned b_end = min(blocks_h, b_begin + bps);
                        float acc = 0.0f;
                        if (b_begin < b_end)
                        {
                            unsigned elem = b_begin * n + col;
                            int2 w_cur = valid_col
                                ? ldGlobalCsInt2(reinterpret_cast<const int2 *>(
                                      w.payload + static_cast<std::size_t>(elem) * 32u) + q_part)
                                : make_int2(0, 0);
                            uint16_t sc_cur = (q_part == 0u && valid_col) ? ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                int2 w_nxt = make_int2(0, 0);
                                uint16_t sc_nxt = 0u;
                                if (b + 1u < b_end && valid_col)
                                {
                                    const unsigned ne = elem + n;
                                    w_nxt = ldGlobalCsInt2(reinterpret_cast<const int2 *>(
                                        w.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                                    if (q_part == 0u)
                                        sc_nxt = ldGlobalCsU16(w_scales + ne);
                                }
                                const int2 a2 = reinterpret_cast<const int2 *>(
                                    sh.act_codes + b * 32u)[q_part];
                                int d = __dp4a(w_cur.x, a2.x, 0);
                                d = __dp4a(w_cur.y, a2.y, d);
                                d += __shfl_xor_sync(0xffffffffu, d, 1);
                                d += __shfl_xor_sync(0xffffffffu, d, 2);
                                if (q_part == 0u && valid_col)
                                {
                                    const float ws = __half2float(__ushort_as_half(sc_cur));
                                    acc = __fadd_rn(acc,
                                        device_native_quantised_contract::singleScaleBlock(
                                            d, ws, sh.act_scales[b]));
                                }
                                w_cur = w_nxt;
                                sc_cur = sc_nxt;
                                elem += n;
                            }
                        }
                        if (q_part == 0u)
                            sh.fold.emb_part[dp][col_in_tile] = acc;
                    }
                    __syncthreads();
                    if (tid < 8u && (col_base + tid) < n)
                    {
                        float s = sh.fold.emb_acc[tid];
#pragma unroll 1
                        for (unsigned dp = 0u; dp < chunk; ++dp)
                            s = __fadd_rn(s, sh.fold.emb_part[dp][tid]);
                        sh.fold.emb_acc[tid] = s;
                    }
                    __syncthreads();
                }

                if (tid < 32u)
                    sh.fold.br_acc[tid >> 3][tid & 7u] = sh.fold.emb_acc[tid & 7u];

                // Part B: 4-branch hidden half (partitions half_kb .. kb - 1), 1 weight read for 4 branches.
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < half_kb; p_base += kPartChunk)
                {
                    const unsigned chunk = min(kPartChunk, half_kb - p_base);
#pragma unroll 1
                    for (unsigned dp = warp; dp < chunk; dp += 8u)
                    {
                        const unsigned b_begin = (half_kb + p_base + dp) * bps;
                        const unsigned b_end = min(total_blocks, b_begin + bps);
                        float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
                        if (b_begin < b_end)
                        {
                            unsigned elem = b_begin * n + col;
                            int2 w_cur = valid_col
                                ? ldGlobalCsInt2(reinterpret_cast<const int2 *>(
                                      w.payload + static_cast<std::size_t>(elem) * 32u) + q_part)
                                : make_int2(0, 0);
                            uint16_t sc_cur = (q_part == 0u && valid_col) ? ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                int2 w_nxt = make_int2(0, 0);
                                uint16_t sc_nxt = 0u;
                                if (b + 1u < b_end && valid_col)
                                {
                                    const unsigned ne = elem + n;
                                    w_nxt = ldGlobalCsInt2(reinterpret_cast<const int2 *>(
                                        w.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                                    if (q_part == 0u)
                                        sc_nxt = ldGlobalCsU16(w_scales + ne);
                                }
                                const unsigned lb = b - blocks_h;
                                const int2 a0 = reinterpret_cast<const int2 *>(sh.act_codes + 1u * H + lb * 32u)[q_part];
                                const int2 a1 = reinterpret_cast<const int2 *>(sh.act_codes + 2u * H + lb * 32u)[q_part];
                                const int2 a2 = reinterpret_cast<const int2 *>(sh.act_codes + 3u * H + lb * 32u)[q_part];
                                const int2 a3 = reinterpret_cast<const int2 *>(sh.act_codes + 4u * H + lb * 32u)[q_part];
                                int d0 = __dp4a(w_cur.y, a0.y, __dp4a(w_cur.x, a0.x, 0));
                                int d1 = __dp4a(w_cur.y, a1.y, __dp4a(w_cur.x, a1.x, 0));
                                int d2 = __dp4a(w_cur.y, a2.y, __dp4a(w_cur.x, a2.x, 0));
                                int d3 = __dp4a(w_cur.y, a3.y, __dp4a(w_cur.x, a3.x, 0));
                                d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                                d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
                                d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
                                d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
                                d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
                                d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
                                d3 += __shfl_xor_sync(0xffffffffu, d3, 1);
                                d3 += __shfl_xor_sync(0xffffffffu, d3, 2);
                                if (q_part == 0u && valid_col)
                                {
                                    const float ws = __half2float(__ushort_as_half(sc_cur));
                                    ac0 = __fadd_rn(ac0, device_native_quantised_contract::singleScaleBlock(d0, ws, sh.act_scales[1u * blocks_h + lb]));
                                    ac1 = __fadd_rn(ac1, device_native_quantised_contract::singleScaleBlock(d1, ws, sh.act_scales[2u * blocks_h + lb]));
                                    ac2 = __fadd_rn(ac2, device_native_quantised_contract::singleScaleBlock(d2, ws, sh.act_scales[3u * blocks_h + lb]));
                                    ac3 = __fadd_rn(ac3, device_native_quantised_contract::singleScaleBlock(d3, ws, sh.act_scales[4u * blocks_h + lb]));
                                }
                                w_cur = w_nxt;
                                sc_cur = sc_nxt;
                                elem += n;
                            }
                        }
                        if (q_part == 0u)
                        {
                            sh.fold.hid_part[0][dp][col_in_tile] = ac0;
                            sh.fold.hid_part[1][dp][col_in_tile] = ac1;
                            sh.fold.hid_part[2][dp][col_in_tile] = ac2;
                            sh.fold.hid_part[3][dp][col_in_tile] = ac3;
                        }
                    }
                    __syncthreads();
                    if (tid < 32u)
                    {
                        const unsigned br = tid >> 3;
                        const unsigned c = tid & 7u;
                        if (col_base + c < n)
                        {
                            float s = sh.fold.br_acc[br][c];
#pragma unroll 1
                            for (unsigned dp = 0u; dp < chunk; ++dp)
                                s = __fadd_rn(s, sh.fold.hid_part[br][dp][c]);
                            sh.fold.br_acc[br][c] = s;
                        }
                    }
                    __syncthreads();
                }

                if (tid < 32u)
                {
                    const unsigned br = tid >> 3;
                    const unsigned c = tid & 7u;
                    if (col_base + c < n)
                        out[static_cast<std::size_t>(br) * n + col_base + c] = sh.fold.br_acc[br][c];
                }
            }
            else
            {
                // Arbitrary partition split (odd kb or partition crossing block H/32): exact ascending order.
                if (tid < 32u)
                    sh.fold.br_acc[tid >> 3][tid & 7u] = 0.0f;
                __syncthreads();
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += kPartChunk)
                {
                    const unsigned chunk = min(kPartChunk, kb - p_base);
#pragma unroll 1
                    for (unsigned dp = warp; dp < chunk; dp += 8u)
                    {
                        const unsigned b_begin = (p_base + dp) * bps;
                        const unsigned b_end = min(total_blocks, b_begin + bps);
                        float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            const unsigned elem = b * n + col;
                            const int2 w2 = valid_col
                                ? ldGlobalCsInt2(reinterpret_cast<const int2 *>(
                                      w.payload + static_cast<std::size_t>(elem) * 32u) + q_part)
                                : make_int2(0, 0);
                            const float ws = (q_part == 0u && valid_col)
                                ? __half2float(__ushort_as_half(ldGlobalCsU16(w_scales + elem)))
                                : 0.0f;
                            if (b < blocks_h)
                            {
                                const int2 ae = reinterpret_cast<const int2 *>(sh.act_codes + b * 32u)[q_part];
                                int d = __dp4a(w2.y, ae.y, __dp4a(w2.x, ae.x, 0));
                                d += __shfl_xor_sync(0xffffffffu, d, 1);
                                d += __shfl_xor_sync(0xffffffffu, d, 2);
                                if (q_part == 0u && valid_col)
                                {
                                    const float t = device_native_quantised_contract::singleScaleBlock(
                                        d, ws, sh.act_scales[b]);
                                    ac0 = __fadd_rn(ac0, t);
                                    ac1 = __fadd_rn(ac1, t);
                                    ac2 = __fadd_rn(ac2, t);
                                    ac3 = __fadd_rn(ac3, t);
                                }
                            }
                            else
                            {
                                const unsigned lb = b - blocks_h;
                                const int2 a0 = reinterpret_cast<const int2 *>(sh.act_codes + 1u * H + lb * 32u)[q_part];
                                const int2 a1 = reinterpret_cast<const int2 *>(sh.act_codes + 2u * H + lb * 32u)[q_part];
                                const int2 a2 = reinterpret_cast<const int2 *>(sh.act_codes + 3u * H + lb * 32u)[q_part];
                                const int2 a3 = reinterpret_cast<const int2 *>(sh.act_codes + 4u * H + lb * 32u)[q_part];
                                int d0 = __dp4a(w2.y, a0.y, __dp4a(w2.x, a0.x, 0));
                                int d1 = __dp4a(w2.y, a1.y, __dp4a(w2.x, a1.x, 0));
                                int d2 = __dp4a(w2.y, a2.y, __dp4a(w2.x, a2.x, 0));
                                int d3 = __dp4a(w2.y, a3.y, __dp4a(w2.x, a3.x, 0));
                                d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                                d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
                                d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
                                d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
                                d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
                                d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
                                d3 += __shfl_xor_sync(0xffffffffu, d3, 1);
                                d3 += __shfl_xor_sync(0xffffffffu, d3, 2);
                                if (q_part == 0u && valid_col)
                                {
                                    ac0 = __fadd_rn(ac0, device_native_quantised_contract::singleScaleBlock(d0, ws, sh.act_scales[1u * blocks_h + lb]));
                                    ac1 = __fadd_rn(ac1, device_native_quantised_contract::singleScaleBlock(d1, ws, sh.act_scales[2u * blocks_h + lb]));
                                    ac2 = __fadd_rn(ac2, device_native_quantised_contract::singleScaleBlock(d2, ws, sh.act_scales[3u * blocks_h + lb]));
                                    ac3 = __fadd_rn(ac3, device_native_quantised_contract::singleScaleBlock(d3, ws, sh.act_scales[4u * blocks_h + lb]));
                                }
                            }
                        }
                        if (q_part == 0u)
                        {
                            sh.fold.hid_part[0][dp][col_in_tile] = ac0;
                            sh.fold.hid_part[1][dp][col_in_tile] = ac1;
                            sh.fold.hid_part[2][dp][col_in_tile] = ac2;
                            sh.fold.hid_part[3][dp][col_in_tile] = ac3;
                        }
                    }
                    __syncthreads();
                    if (tid < 32u)
                    {
                        const unsigned br = tid >> 3;
                        const unsigned c = tid & 7u;
                        if (col_base + c < n)
                        {
                            float s = sh.fold.br_acc[br][c];
#pragma unroll 1
                            for (unsigned dp = 0u; dp < chunk; ++dp)
                                s = __fadd_rn(s, sh.fold.hid_part[br][dp][c]);
                            sh.fold.br_acc[br][c] = s;
                        }
                    }
                    __syncthreads();
                }
                if (tid < 32u)
                {
                    const unsigned br = tid >> 3;
                    const unsigned c = tid & 7u;
                    if (col_base + c < n)
                        out[static_cast<std::size_t>(br) * n + col_base + c] = sh.fold.br_acc[br][c];
                }
            }
            if (tile + gridDim.x < num_tiles)
                __syncthreads();
        }
    }

    /**
     * @brief Complete all-19-codebook + multi-row (M = 1..16, 4*M <= 64) cooperative MTP InputMix.
     *
     * FastQ8=true accelerates ShiftedPrefill (`M = 2..16`) Q8_0 by sharing each weight load across
     * all 4 branches; FastQ8=false routes every K32 block through `retainedNativeQuantisedBlockDynamic`
     * covering all 19 supported NativeQuantised codebooks with compact `.text` and 0B spills.
     */
    template <bool FastQ8>
    __global__ __launch_bounds__(kThreads, 2)
    void cudaGroupedVerifierMTPInputMixGeneralKernel(
        const __grid_constant__ GroupedVerifierMTPInputMixInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > inv.row_capacity)
            __trap();

        __shared__ union
        {
            float norm256[256];
            float parts[4][8][32]; // 4 branches x 8 warps/chunk x 32 cols = 4,096 B
        } sh;

        auto grid = cooperative_groups::this_grid();
        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *compact_q8 = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *compact_sc = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        runInputMixPhase1(inv, live, compact_q8, compact_sc, sh.norm256);
        grid.sync();

        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const auto &w = inv.fc.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned blocks_h = H >> 5;
        const unsigned total_blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(inv.fc.k_partitions);
        const unsigned bps = static_cast<unsigned>(inv.fc.blocks_per_partition);
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
        float *out = inv.fc.output;

        const unsigned col_tiles = (n + 31u) >> 5;
        const unsigned total_tasks = static_cast<unsigned>(live) * col_tiles;
#pragma unroll 1
        for (unsigned task = blockIdx.x; task < total_tasks; task += gridDim.x)
        {
            const unsigned row = task / col_tiles;
            const unsigned tile = task - row * col_tiles;
            const unsigned col_base = tile << 5;
            const unsigned col = col_base + lane;
            const bool valid_col = (col < n);

            const std::size_t row_slot_q8 = static_cast<std::size_t>(row) * 5u * H;
            const std::size_t row_slot_sc = static_cast<std::size_t>(row) * 5u * blocks_h;
            const std::int8_t *q8_emb = compact_q8 + row_slot_q8;
            const float *sc_emb = compact_sc + row_slot_sc;

            float total_br = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
            {
                const unsigned chunk = min(8u, kb - p_base);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (warp < chunk && valid_col)
                {
                    const unsigned b_begin = (p_base + warp) * bps;
                    const unsigned b_end = min(total_blocks, b_begin + bps);
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        if (b < blocks_h)
                        {
                            float t = 0.0f;
                            if constexpr (FastQ8)
                            {
                                const std::size_t lin = static_cast<std::size_t>(b) * n + col;
                                const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(w_scales + lin)));
                                t = moe::retainedHCQ8Contribution(
                                    w.payload + lin * 32u, q8_emb + b * 32u, ws, sc_emb[b]);
                            }
                            else
                            {
                                t = moe::retainedNativeQuantisedBlockDynamic(
                                    w, b, col, q8_emb + b * 32u, sc_emb[b]);
                            }
                            a0 = __fadd_rn(a0, t);
                            a1 = __fadd_rn(a1, t);
                            a2 = __fadd_rn(a2, t);
                            a3 = __fadd_rn(a3, t);
                        }
                        else
                        {
                            const unsigned lb = b - blocks_h;
                            if constexpr (FastQ8)
                            {
                                const std::size_t lin = static_cast<std::size_t>(b) * n + col;
                                const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(w_scales + lin)));
                                const uint8_t *wp = w.payload + lin * 32u;
                                a0 = __fadd_rn(a0, moe::retainedHCQ8Contribution(wp, q8_emb + 1u * H + lb * 32u, ws, sc_emb[1u * blocks_h + lb]));
                                a1 = __fadd_rn(a1, moe::retainedHCQ8Contribution(wp, q8_emb + 2u * H + lb * 32u, ws, sc_emb[2u * blocks_h + lb]));
                                a2 = __fadd_rn(a2, moe::retainedHCQ8Contribution(wp, q8_emb + 3u * H + lb * 32u, ws, sc_emb[3u * blocks_h + lb]));
                                a3 = __fadd_rn(a3, moe::retainedHCQ8Contribution(wp, q8_emb + 4u * H + lb * 32u, ws, sc_emb[4u * blocks_h + lb]));
                            }
                            else
                            {
                                a0 = __fadd_rn(a0, moe::retainedNativeQuantisedBlockDynamic(w, b, col, q8_emb + 1u * H + lb * 32u, sc_emb[1u * blocks_h + lb]));
                                a1 = __fadd_rn(a1, moe::retainedNativeQuantisedBlockDynamic(w, b, col, q8_emb + 2u * H + lb * 32u, sc_emb[2u * blocks_h + lb]));
                                a2 = __fadd_rn(a2, moe::retainedNativeQuantisedBlockDynamic(w, b, col, q8_emb + 3u * H + lb * 32u, sc_emb[3u * blocks_h + lb]));
                                a3 = __fadd_rn(a3, moe::retainedNativeQuantisedBlockDynamic(w, b, col, q8_emb + 4u * H + lb * 32u, sc_emb[4u * blocks_h + lb]));
                            }
                        }
                    }
                }
                if (warp < chunk)
                {
                    sh.parts[0][warp][lane] = a0;
                    sh.parts[1][warp][lane] = a1;
                    sh.parts[2][warp][lane] = a2;
                    sh.parts[3][warp][lane] = a3;
                }
                __syncthreads();
                if (warp < 4u && valid_col)
                {
#pragma unroll 1
                    for (unsigned dp = 0u; dp < chunk; ++dp)
                        total_br = __fadd_rn(total_br, sh.parts[warp][dp][lane]);
                }
                __syncthreads();
            }
            if (warp < 4u && valid_col)
                out[(static_cast<std::size_t>(row) * 4u + warp) * n + col] = total_br;
        }
    }
} // namespace

GroupedVerifierMTPInputMixAdmission prepareCUDAGroupedVerifierMTPInputMix(
    DeviceId device,
    GroupedVerifierMTPInputMixInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierMTPInputMix requires a valid CUDA device and workspace generation");

    const std::size_t req_scratch = populateCUDAGroupedVerifierMTPInputMixScratchOffsets(
        inv.row_capacity, inv.hidden, inv.scratch_off);
    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        !std::isfinite(inv.eps) || inv.eps <= 0.0f ||
        !inv.hidden_in || !inv.hidden_norm_gamma || !inv.norm_hidden_out ||
        !inv.embedding_in || !inv.embedding_norm_gamma || !inv.norm_embedding_out ||
        !inv.fc.weights.valid() || inv.fc.weights.n != inv.hidden || inv.fc.weights.k != 2 * inv.hidden ||
        !inv.fc.output || inv.fc.k_partitions <= 0 || inv.fc.blocks_per_partition <= 0 ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierMTPInputMix received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierMTPInputMix failed to initialize device IQ lookup tables");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::uint8_t fc_cb = inv.fc.weights.codebook_id;
    VerifierMTPInputMixMode mode = VerifierMTPInputMixMode::GeneralCompat;
    const void *entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixGeneralKernel<false>);
    if (fc_cb == 19u)
    {
        if (inv.row_capacity == 1 && static_cast<unsigned>(inv.hidden) <= kMaxFastHidden)
        {
            mode = VerifierMTPInputMixMode::M1Q8Fast;
            entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixM1Q8Kernel);
            (void)cudaFuncSetAttribute(
                entry, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }
        else
        {
            mode = VerifierMTPInputMixMode::MultiRowQ8Fast;
            entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixGeneralKernel<true>);
        }
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierMTPInputMix requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierMTPInputMix requires at least 4 resident CTAs");

    if (isVerifierMTPInputMixCompatMode(mode))
    {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed))
            LOG_WARN("[CUDAGroupedVerifierMTPInputMix] Dispatching all-codebook general kernel for fc_cb="
                     << int(fc_cb));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_mtp_input_mix_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"fc_cb", std::to_string(fc_cb)}});
    }

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierMTPInputMix(
    const GroupedVerifierMTPInputMixAdmission &admission,
    void *stream,
    std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierMTPInputMix received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::grouped_verifier_mtp_input_mix
