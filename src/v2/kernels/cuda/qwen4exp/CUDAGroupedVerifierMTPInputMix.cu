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
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierFloat.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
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
    constexpr unsigned kM1Threads = 320u; // 10 warps/CTA -> exact 1:1 balance for half_kb=10 (eh_proj kb=20)!
    constexpr unsigned kM1Warps = kM1Threads >> 5;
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
        if (tid < 256u)
        {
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
        const unsigned n_warps = blockDim.x >> 5;

        // Normalize + quantize in complete warp-32 K32 blocks (no extra CTA barrier needed).
#pragma unroll 1
        for (unsigned blk = warp; blk < blocks_h; blk += n_warps)
        {
            const unsigned c = (blk << 5) | lane;
            const float out = row_in[c] * inv_rms * gamma[c];
            row_out[c] = out;
            if (concat_row_base != nullptr)
            {
                const std::uint32_t bits = __float_as_uint(out);
                auto *cp = reinterpret_cast<std::uint32_t *>(concat_row_base) + c;
                const unsigned step = static_cast<unsigned>(h_sz) << 1;
                *cp = bits; cp += step;
                *cp = bits; cp += step;
                *cp = bits; cp += step;
                *cp = bits;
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
        const bool member = (tid < 256u);
        float partial = 0.0f;
        if (member)
        {
            for (int c = static_cast<int>(tid); c < H; c += 256)
            {
                const float v = src[c];
                partial = fmaf(v, v, partial);
            }
        }
        (void)qwen4exp::branch_norm_native::squareSum(partial, sh_norm256, tid, member);
        // Note: squareSum returns 0.0f for non-members (tid >= 256), while sh_norm256[0] is published to all warps!
        const float total = sh_norm256[0];
        const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total, H, eps);

        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned blocks_h = static_cast<unsigned>(H) >> 5;
        const unsigned n_warps = blockDim.x >> 5;
#pragma unroll 1
        for (unsigned blk = warp; blk < blocks_h; blk += n_warps)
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

    /** @brief Phase-exclusive SMEM for 4-CTA/SM 10-warp M=1 Q8_0 MTP InputMix (2,720 B -> full 100 KB L1!). */
    union MTPInputMixM1Q8Shared
    {
        float norm256[256];                                       // 1,024 B
        struct
        {
            float emb_part[kPartChunk][8];                        //   512 B
            float hid_part[4][kPartChunk][8];                     // 2,048 B
            float emb_acc[8];                                     //    32 B
            float br_acc[4][8];                                   //   128 B
        } fold;                                                   // 2,720 B
    };
    static_assert(sizeof(MTPInputMixM1Q8Shared) <= 3072u);

    /**
     * @brief Persistent 4-CTA/SM 10-warp (320T) M=1 Q8_0 MTP InputMix megakernel (1 grid.sync(), 1-pass weight stream).
     *
     * Leaves the compact 5-slot Q8 activation vector (`14.4 KB` for `H=2560`) in the full 100 KB L1 cache
     * (no 4.6 MB L2->SMEM copy, no MaxShared carveout!), and launches 10 warps/CTA x 320 CTAs (`83.3%` SM
     * occupancy on 82-SM sm_86 with 2-SM reserve):
     * - For `half_kb == 10` (`eh_proj kb=20`), every warp owns 1 exact embedding partition AND 1 exact
     *   4-branch hidden partition (`100.0%` warp & CTA utilization, ZERO tail wave, SINGLE `__syncthreads()`!).
     * - `4` lanes/col x `int2` = `256 B` contiguous coalesced `ld.global.cs.v2.u32` streaming loads.
     */
    __global__ __launch_bounds__(kM1Threads, 4)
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
        {
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            auto *compact_q8_p1 = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
            auto *compact_sc_p1 = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            // Phase 1: Parallel 4-branch hidden norm + exact embedding norm + concat + SingleQ8,
            //          while idle CTAs warm up to 4.5 MB of eh_proj into L2!
            if (blockIdx.x < 5u)
            {
                runInputMixPhase1(inv, 1, compact_q8_p1, compact_sc_p1, sh.norm256);
            }
            else if (gridDim.x > 5u)
            {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const std::size_t elems = static_cast<std::size_t>(inv.fc.weights.blocks_per_row) *
                                          static_cast<std::size_t>(inv.fc.weights.n);
                const std::size_t p_bytes = elems * 32u;
                const std::size_t capped = (p_bytes <= (4608u * 1024u)) ? p_bytes : (4608u * 1024u);
                const unsigned lines = static_cast<unsigned>(capped >> 7);
                const unsigned pid = blockIdx.x - 5u;
                const unsigned pctas = gridDim.x - 5u;
                for (unsigned li = pid * kM1Threads + threadIdx.x; li < lines; li += pctas * kM1Threads)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(inv.fc.weights.payload + (static_cast<std::size_t>(li) << 7)));
#endif
            }
        }
        grid.sync();

        // Phase 2: Streaming eh_proj reading compact Q8 activations directly from L1 cache (14.4 KB << 100 KB L1!).
        auto *sb = static_cast<unsigned char *>(inv.scratch);
        const auto *compact_q8 = reinterpret_cast<const std::int8_t *>(sb + inv.scratch_off[0]);
        const auto *compact_sc = reinterpret_cast<const float *>(sb + inv.scratch_off[1]);
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned blocks_h = H >> 5;
        const unsigned n = static_cast<unsigned>(inv.fc.weights.n);
        const unsigned total_blocks = static_cast<unsigned>(inv.fc.weights.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(inv.fc.k_partitions);
        const unsigned bps = static_cast<unsigned>(inv.fc.blocks_per_partition);
        const unsigned col_in_tile = lane >> 2; // 0..7
        const unsigned q_part = lane & 3u;      // 0..3
        const unsigned num_tiles = (n + 7u) >> 3;
        const unsigned half_kb = kb >> 1;

#pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < num_tiles; tile += gridDim.x)
        {
            const unsigned col_base = tile << 3;
            const unsigned col = col_base + col_in_tile;
            const bool valid_col = (col < n);

            // Part A: Shared embedding half (partitions 0 .. half_kb - 1), 1 dot reused 4x.
#pragma unroll 1
            for (unsigned dp = warp; dp < half_kb; dp += kM1Warps)
            {
                const unsigned b_begin = dp * bps;
                const unsigned b_end = min(blocks_h, b_begin + bps);
                float acc = 0.0f;
                if (b_begin < b_end && valid_col)
                {
                    const unsigned elem0 = b_begin * n + col;
                    const int2 *pw = reinterpret_cast<const int2 *>(
                        inv.fc.weights.payload + static_cast<std::size_t>(elem0) * 32u) + q_part;
                    const uint16_t *ps = static_cast<const uint16_t *>(inv.fc.weights.scales) + elem0;
                    const int2 *pa = reinterpret_cast<const int2 *>(compact_q8 + b_begin * 32u) + q_part;
                    const float *psc = compact_sc + b_begin;
                    const unsigned row_i2_stride = n << 2;
                    int2 w_cur = ldGlobalCsInt2(pw);
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        int2 w_nxt{};
                        if (b + 1u < b_end)
                            w_nxt = ldGlobalCsInt2(pw + row_i2_stride);
                        const int2 av = *pa;
                        int d = __dp4a(w_cur.y, av.y, __dp4a(w_cur.x, av.x, 0));
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        d += __shfl_xor_sync(0xffffffffu, d, 2);
                        if (q_part == 0u)
                        {
                            const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(ps)));
                            acc = __fadd_rn(acc,
                                device_native_quantised_contract::singleScaleBlock(d, ws, *psc));
                        }
                        pw += row_i2_stride;
                        ps += n;
                        pa += 4u;
                        ++psc;
                        w_cur = w_nxt;
                    }
                }
                if (q_part == 0u)
                    sh.fold.emb_part[dp][col_in_tile] = acc;
            }

            // Part B: 4-branch hidden half immediately (no intermediate barrier!), 1 weight read for 4 branches.
#pragma unroll 1
            for (unsigned dp = warp; dp < half_kb; dp += kM1Warps)
            {
                const unsigned b_begin = (half_kb + dp) * bps;
                const unsigned b_end = min(total_blocks, b_begin + bps);
                float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
                if (b_begin < b_end && valid_col)
                {
                    unsigned elem = b_begin * n + col;
                    unsigned lb = b_begin - blocks_h;
                    const unsigned slot_b = H;
                    const auto *w_sc_base = static_cast<const uint16_t *>(inv.fc.weights.scales);
                    int2 w_cur = ldGlobalCsInt2(
                        reinterpret_cast<const int2 *>(
                            inv.fc.weights.payload + static_cast<std::size_t>(elem) * 32u) + q_part);
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        int2 w_nxt{};
                        if (b + 1u < b_end)
                        {
                            const unsigned ne = elem + n;
                            w_nxt = ldGlobalCsInt2(
                                reinterpret_cast<const int2 *>(
                                    inv.fc.weights.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                        }
                        const float ws = (q_part == 0u) ? __half2float(__ushort_as_half(ldGlobalCsU16(w_sc_base + elem))) : 0.0f;
                        const unsigned aoff = lb * 32u;
                        auto stepBr = [&](unsigned s, float &ac) __attribute__((always_inline)) {
                            const int2 av = reinterpret_cast<const int2 *>(
                                compact_q8 + s * slot_b + aoff)[q_part];
                            int d = __dp4a(w_cur.y, av.y, __dp4a(w_cur.x, av.x, 0));
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            if (q_part == 0u)
                                ac = __fadd_rn(ac, device_native_quantised_contract::singleScaleBlock(
                                    d, ws, compact_sc[s * blocks_h + lb]));
                        };
                        stepBr(1u, ac0);
                        stepBr(2u, ac1);
                        stepBr(3u, ac2);
                        stepBr(4u, ac3);
                        elem += n;
                        ++lb;
                        w_cur = w_nxt;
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

            // Single exact ascending fold: emb_part[0..half_kb-1] then hid_part[br][0..half_kb-1] (0-ULP!).
            if (tid < 32u)
            {
                const unsigned br = tid >> 3;
                const unsigned c = tid & 7u;
                if (col_base + c < n)
                {
                    float s = 0.0f;
#pragma unroll 1
                    for (unsigned dp = 0u; dp < half_kb; ++dp)
                        s = __fadd_rn(s, sh.fold.emb_part[dp][c]);
#pragma unroll 1
                    for (unsigned dp = 0u; dp < half_kb; ++dp)
                        s = __fadd_rn(s, sh.fold.hid_part[br][dp][c]);
                    inv.fc.output[static_cast<std::size_t>(br) * n + col_base + c] = s;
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
    template <std::uint8_t CodebookId>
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
                            if constexpr (CodebookId == 19u)
                            {
                                const std::size_t lin = static_cast<std::size_t>(b) * n + col;
                                const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(w_scales + lin)));
                                t = moe::retainedHCQ8Contribution(
                                    w.payload + lin * 32u, q8_emb + b * 32u, ws, sc_emb[b]);
                            }
                            else if constexpr (CodebookId != 0u)
                            {
                                t = ::llaminar2::cuda::retained_projection::retainedNativeQuantisedBlockContribution<CodebookId>(
                                    w, b, col, q8_emb + b * 32u, sc_emb[b]);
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
                            if constexpr (CodebookId == 19u)
                            {
                                const std::size_t lin = static_cast<std::size_t>(b) * n + col;
                                const float ws = __half2float(__ushort_as_half(ldGlobalCsU16(w_scales + lin)));
                                const uint8_t *wp = w.payload + lin * 32u;
                                a0 = __fadd_rn(a0, moe::retainedHCQ8Contribution(wp, q8_emb + 1u * H + lb * 32u, ws, sc_emb[1u * blocks_h + lb]));
                                a1 = __fadd_rn(a1, moe::retainedHCQ8Contribution(wp, q8_emb + 2u * H + lb * 32u, ws, sc_emb[2u * blocks_h + lb]));
                                a2 = __fadd_rn(a2, moe::retainedHCQ8Contribution(wp, q8_emb + 3u * H + lb * 32u, ws, sc_emb[3u * blocks_h + lb]));
                                a3 = __fadd_rn(a3, moe::retainedHCQ8Contribution(wp, q8_emb + 4u * H + lb * 32u, ws, sc_emb[4u * blocks_h + lb]));
                            }
                            else if constexpr (CodebookId != 0u)
                            {
                                a0 = __fadd_rn(a0, ::llaminar2::cuda::retained_projection::retainedNativeQuantisedBlockContribution<CodebookId>(w, b, col, q8_emb + 1u * H + lb * 32u, sc_emb[1u * blocks_h + lb]));
                                a1 = __fadd_rn(a1, ::llaminar2::cuda::retained_projection::retainedNativeQuantisedBlockContribution<CodebookId>(w, b, col, q8_emb + 2u * H + lb * 32u, sc_emb[2u * blocks_h + lb]));
                                a2 = __fadd_rn(a2, ::llaminar2::cuda::retained_projection::retainedNativeQuantisedBlockContribution<CodebookId>(w, b, col, q8_emb + 3u * H + lb * 32u, sc_emb[3u * blocks_h + lb]));
                                a3 = __fadd_rn(a3, ::llaminar2::cuda::retained_projection::retainedNativeQuantisedBlockContribution<CodebookId>(w, b, col, q8_emb + 4u * H + lb * 32u, sc_emb[4u * blocks_h + lb]));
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

    /** @brief Roofline 0-ULP M=1..16 Floating (BF16/FP16/FP32) MTP InputMix megakernel. */
    __global__ __launch_bounds__(kThreads, 2)
    void cudaGroupedVerifierMTPInputMixFloatKernel(
        const __grid_constant__ GroupedVerifierMTPInputMixInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > inv.row_capacity)
            __trap();

        __shared__ float norm256[256];
        auto grid = cooperative_groups::this_grid();
        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *compact_q8 = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *compact_sc = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        runInputMixPhase1(inv, live, compact_q8, compact_sc, norm256);
        grid.sync();

        grouped_verifier::verifierFloatMTPInputMixBody(
            inv.norm_embedding_out, inv.norm_hidden_out,
            inv.fc.floating_weights, static_cast<std::uint8_t>(inv.fc.encoding),
            inv.fc.output, live, inv.hidden,
            static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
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
        !inv.fc.validFor(inv.hidden, 2 * inv.hidden) || !inv.fc.output ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierMTPInputMix received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierMTPInputMix failed to initialize device IQ lookup tables");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::uint8_t fc_cb = inv.fc.weights.codebook_id;
    VerifierMTPInputMixMode mode = VerifierMTPInputMixMode::GeneralCompat;
    const void *entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixGeneralKernel<0u>);
    const unsigned blocks_h = static_cast<unsigned>(inv.hidden) >> 5;
    const unsigned fc_kb = static_cast<unsigned>(inv.fc.k_partitions);
    const unsigned fc_bps = static_cast<unsigned>(inv.fc.blocks_per_partition);
    const bool even_m1_split = ((fc_kb & 1u) == 0u) && ((fc_kb >> 1) <= kPartChunk) &&
                               ((fc_kb >> 1) * fc_bps == blocks_h);
    unsigned launch_threads = kThreads;
    if (inv.fc.isFloating())
    {
        mode = VerifierMTPInputMixMode::FloatFast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixFloatKernel);
    }
    else if (fc_cb == 19u)
    {
        if (inv.row_capacity == 1 && even_m1_split)
        {
            mode = VerifierMTPInputMixMode::M1Q8Fast;
            entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixM1Q8Kernel);
            launch_threads = kM1Threads;
        }
        else
        {
            mode = VerifierMTPInputMixMode::MultiRowQ8Fast;
            entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixGeneralKernel<19u>);
        }
    }
    else if (fc_cb == 8u)
    {
        mode = VerifierMTPInputMixMode::MultiRowQ6Fast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixGeneralKernel<8u>);
    }
    else if (fc_cb == 7u)
    {
        mode = VerifierMTPInputMixMode::MultiRowQ5Fast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixGeneralKernel<7u>);
    }
    else if (fc_cb == 5u)
    {
        mode = VerifierMTPInputMixMode::MultiRowQ4Fast;
        entry = reinterpret_cast<const void *>(&cudaGroupedVerifierMTPInputMixGeneralKernel<5u>);
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, launch_threads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierMTPInputMix requires zero register spills");
    unsigned grid = admitted.maximumGrid();
    if (mode == VerifierMTPInputMixMode::M1Q8Fast)
    {
        const unsigned num_tiles = (static_cast<unsigned>(inv.fc.weights.n) + 7u) >> 3;
        if (num_tiles >= 4u && grid > num_tiles)
            grid = num_tiles;
    }
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierMTPInputMix requires at least 4 resident CTAs");

    if (isVerifierMTPInputMixCompatMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDAGroupedVerifierMTPInputMix",
            device.toString(),
            "fc=" + std::to_string(int(fc_cb)));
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
