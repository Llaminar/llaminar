/**
 * @file CUDANativeQuantisedGemvDispatch.cu
 * @brief Public CUDA NativeQuantised GEMV dispatch across physical format shards.
 *
 * This translation unit intentionally owns no expensive device templates.  A
 * runtime codebook maps directly to exactly one two-format shard, preserving
 * the former public ABI while allowing Ninja to compile all eight template
 * groups concurrently.  Trainer controls fan out to every shard because they
 * are semantic execution state, not per-format preferences.
 * IQ4_XS physical format 24 preserves the original half base and raw six-bit
 * coefficient in separate 16-bit planes. Its LUT payload and source4 reduction
 * schedule are unchanged; the coefficient is storage metadata, never a minimum.
 */

#include "CUDANativeQuantisedGemvShard.h"
#include "CUDANativeQuantisedDirectPublishFast.cuh"
#include "CUDAGroupedVerifierLaunch.h"
#include "kernels/common/ProjectionWorkLaunch.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "backends/cuda/CUDADriverApi.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{
/** Map every supported runtime codebook to exactly one physical source TU. */
constexpr int shardIndexForCodebook(uint8_t codebook_id)
{
    switch (codebook_id)
    {
    case 0: return 0;
    case 4: return 1;
    case llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook: return 2;
    case 5: return 3;
    case 6: return 4;
    case 7: return 5;
    case 8: return 6;
    case 9: return 7;
    case 10: return 8;
    case 11: return 9;
    case 12: return 10;
    case 13: return 11;
    case 14: return 12;
    case 15: return 13;
    case 16: return 14;
    case 17: return 15;
    case 19: return 16;
    case llaminar2::kNativeQuantisedMXFP4Codebook:
    case llaminar2::kNativeQuantisedQ2_0Codebook:
        return 17;
    default:
        return -1;
    }
}

#define LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(SYMBOL, FALLBACK, ...) \
    do { \
        switch (shardIndexForCodebook(codebook_id)) { \
        case 0: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 0)(__VA_ARGS__); \
        case 1: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 1)(__VA_ARGS__); \
        case 2: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 2)(__VA_ARGS__); \
        case 3: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 3)(__VA_ARGS__); \
        case 4: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 4)(__VA_ARGS__); \
        case 5: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 5)(__VA_ARGS__); \
        case 6: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 6)(__VA_ARGS__); \
        case 7: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 7)(__VA_ARGS__); \
        case 8: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 8)(__VA_ARGS__); \
        case 9: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 9)(__VA_ARGS__); \
        case 10: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 10)(__VA_ARGS__); \
        case 11: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 11)(__VA_ARGS__); \
        case 12: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 12)(__VA_ARGS__); \
        case 13: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 13)(__VA_ARGS__); \
        case 14: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 14)(__VA_ARGS__); \
        case 15: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 15)(__VA_ARGS__); \
        case 16: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 16)(__VA_ARGS__); \
        case 17: return LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 17)(__VA_ARGS__); \
        default: return FALLBACK; \
        } \
    } while (false)

#define LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD(SYMBOL, ...) \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 0)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 1)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 2)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 3)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 4)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 5)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 6)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 7)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 8)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 9)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 10)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 11)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 12)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 13)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 14)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 15)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 16)(__VA_ARGS__); \
    LLAMINAR_CUDA_NATIVE_QUANTISED_SHARD_SYMBOL(SYMBOL, 17)(__VA_ARGS__);

/**
 * @brief 1-launch fused Q6_K (`CB = 8`) M=1 coalesced LMHead + shard-local argmax -> `(best_val, __int_as_float(global_idx))`.
 *
 * Eliminates the full-vocab FP32 logit DRAM write+read and both separate argmax kernel launches
 * while preserving 100% bit-exact Q6_K arithmetic (`nativeQuantisedGemvDirectPublishQ6M1Coalesced`)
 * and exact serial tie-break (`val > best || (val == best && idx < best_idx)`). Self-resets the
 * `completion_counter` on the last arriving CTA for capture-safe infinite graph replay.
 */
__global__ __launch_bounds__(128, 6) void nativeQuantisedGemvDirectPublishQ6M1CoalescedFusedArgmax(
    const int8_t *__restrict__ d_A_int8,
    const uint8_t *__restrict__ d_payload,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
    const float *__restrict__ d_scales_A,
    int N,
    int K,
    int kb,
    int vocab_offset,
    float *__restrict__ partial_vals,
    int32_t *__restrict__ partial_idxs,
    uint32_t *__restrict__ completion_counter,
    float *__restrict__ out_pairs)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace ::llaminar2::cuda_native_quantised;
    using namespace ::llaminar2::native_quantised_scale;
    using ::llaminar2::cuda_native_quantised_dp_fast::dpExpandQ6HighByte;
    namespace sb = ::llaminar2::native_quantised_superblock;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned n = static_cast<unsigned>(N);
    const unsigned num_tiles = (n + 127u) >> 7;
    const unsigned blocks_per_row = static_cast<unsigned>(K >> 5);
    const unsigned blocks_per_split =
        (blocks_per_row + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb);
    const bool pay_aligned16 = ((n & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(d_payload) & 15u) == 0u);

    __shared__ alignas(16) uint32_t s_pay[4][192]; // 3,072 B (4 warps x 768 B, 0 bank conflicts)
    __shared__ float s_warp_v[4];
    __shared__ int32_t s_warp_i[4];
    __shared__ uint32_t s_is_last;

    uint32_t *const w_pay = s_pay[warp];
    uint4 *const w_pay4 = reinterpret_cast<uint4 *>(w_pay);

    auto ld_cs_v4 = [](const uint4 *ptr) __attribute__((always_inline)) -> uint4 {
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr));
        return v;
    };

    float best_val = -FLT_MAX;
    int32_t best_idx = INT_MAX;

    auto update_best = [&](float v, int32_t idx) __attribute__((always_inline)) {
        if (v > best_val || (v == best_val && idx < best_idx))
        {
            best_val = v;
            best_idx = idx;
        }
    };

    auto run_form = [&](auto form_tag) __attribute__((always_inline)) {
        constexpr auto kForm = form_tag.value;
#pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < num_tiles; tile += gridDim.x)
        {
            const unsigned col_base32 = tile * 128u + warp * 32u;
            const unsigned col = col_base32 + lane;
            const bool valid_col = col < n;
            const bool full_warp_coalesced = pay_aligned16 && (col_base32 + 32u <= n);
            float total_acc = 0.0f;

            if (full_warp_coalesced)
            {
                [[maybe_unused]] std::size_t cached_sb_idx = ~std::size_t{0};
                [[maybe_unused]] uint16_t cached_sb_raw = 0u;

                auto load_meta_fast = [&](unsigned blk) __attribute__((always_inline)) -> StagedBlockMetadata {
                    const BlockAddress addr = blockMajorAddress(d_meta, blk, col, n);
                    if constexpr (kForm == NativeQuantisedMetadataReadForm::CodedByteAligned)
                    {
                        uint16_t code_u16;
                        const uint16_t *code_ptr =
                            static_cast<const uint16_t *>(static_cast<const void *>(d_meta.primary)) + addr.linear;
                        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(code_u16) : "l"(code_ptr));
                        if (addr.superblock != cached_sb_idx)
                        {
                            cached_sb_idx = addr.superblock;
                            cached_sb_raw = static_cast<const uint16_t *>(d_meta.secondary)[addr.superblock];
                        }
                        return sb::decodeSuperblockMetadata<8>(static_cast<uint32_t>(code_u16), cached_sb_raw);
                    }
                    else
                    {
                        return loadBlockMetadataAs<8, kForm>(d_meta, addr);
                    }
                };

                auto prefetch_pay = [&](unsigned blk, uint4 &p0, uint4 &p1) __attribute__((always_inline)) {
                    const std::size_t elem0 = static_cast<std::size_t>(blk) * n + col_base32;
                    const uint4 *base4 = reinterpret_cast<const uint4 *>(d_payload + elem0 * 24u);
                    p0 = ld_cs_v4(base4 + lane);
                    if (lane < 16u)
                        p1 = ld_cs_v4(base4 + 32u + lane);
                };

                unsigned b = 0u;
                uint4 cur_p0{}, cur_p1{};
                StagedBlockMetadata cur_meta{};
                if (blocks_per_row > 0u)
                {
                    prefetch_pay(0u, cur_p0, cur_p1);
                    cur_meta = load_meta_fast(0u);
                }

#pragma unroll 1
                for (int split_index = 0; split_index < kb; ++split_index)
                {
                    const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
                    float acc = 0.0f;
#pragma unroll 1
                    for (; b < b_end; ++b)
                    {
                        w_pay4[lane] = cur_p0;
                        if (lane < 16u)
                            w_pay4[32u + lane] = cur_p1;
                        const StagedBlockMetadata meta = cur_meta;
                        __syncwarp();

                        const uint2 q0 = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 0u);
                        const uint2 q1 = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 2u);
                        const uint2 qh = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 4u);

                        const unsigned b_next = b + 1u;
                        if (b_next < blocks_per_row)
                        {
                            prefetch_pay(b_next, cur_p0, cur_p1);
                            cur_meta = load_meta_fast(b_next);
                        }

                        const int4 *a_ptr128 = reinterpret_cast<const int4 *>(d_A_int8 + b * 32u);
                        const int4 al = __ldg(a_ptr128);
                        const int4 ah = __ldg(a_ptr128 + 1);
                        const float scale_a = __ldg(d_scales_A + b);

                        const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                        const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                        int32_t ww[8];
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                            const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                            ww[g]     = static_cast<int32_t>(__vsub4((raw[g] & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhl), 0x20202020u));
                            ww[g + 4] = static_cast<int32_t>(__vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhh), 0x20202020u));
                        }
                        const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                        const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                        acc = __fadd_rn(acc,
                            ::llaminar2::device_native_quantised_contract::dualScaleBlock(dl, dh, ds.low, ds.high, scale_a));
                        __syncwarp();
                    }
                    total_acc = __fadd_rn(total_acc, __fmul_rn(1.0f, acc));
                }
            }
            else if (valid_col)
            {
                unsigned b = 0u;
#pragma unroll 1
                for (int split_index = 0; split_index < kb; ++split_index)
                {
                    const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
                    float acc = 0.0f;
#pragma unroll 1
                    for (; b < b_end; ++b)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        const uint2 *p2 = reinterpret_cast<const uint2 *>(d_payload + elem * 24u);
                        uint2 q0, q1, qh;
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(q0.x), "=r"(q0.y) : "l"(p2));
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(q1.x), "=r"(q1.y) : "l"(p2 + 1));
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(qh.x), "=r"(qh.y) : "l"(p2 + 2));
                        const StagedBlockMetadata meta =
                            loadBlockMetadataAs<8, kForm>(d_meta, blockMajorAddress(d_meta, b, col, n));
                        const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                        const int4 *a_ptr128 = reinterpret_cast<const int4 *>(d_A_int8 + b * 32u);
                        const int4 al = __ldg(a_ptr128);
                        const int4 ah = __ldg(a_ptr128 + 1);
                        const float scale_a = __ldg(d_scales_A + b);
                        const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                        int32_t ww[8];
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                            const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                            ww[g]     = static_cast<int32_t>(__vsub4((raw[g] & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhl), 0x20202020u));
                            ww[g + 4] = static_cast<int32_t>(__vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhh), 0x20202020u));
                        }
                        const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                        const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                        acc = __fadd_rn(acc,
                            ::llaminar2::device_native_quantised_contract::dualScaleBlock(dl, dh, ds.low, ds.high, scale_a));
                    }
                    total_acc = __fadd_rn(total_acc, __fmul_rn(1.0f, acc));
                }
            }

            if (valid_col)
                update_best(total_acc, vocab_offset + static_cast<int32_t>(col));
        }
    };

    if (d_meta.coded())
    {
        if (d_meta.code_bit_shift == 0u)
            run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::CodedByteAligned>{});
        else
            run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
    }
    else
    {
        run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        const float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx))
        {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0u)
    {
        s_warp_v[warp] = best_val;
        s_warp_i[warp] = best_idx;
    }
    __syncthreads();

    if (tid == 0u)
    {
        float bv = s_warp_v[0];
        int32_t bi = s_warp_i[0];
#pragma unroll
        for (int w = 1; w < 4; ++w)
        {
            const float ov = s_warp_v[w];
            const int32_t oi = s_warp_i[w];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        partial_vals[blockIdx.x] = bv;
        partial_idxs[blockIdx.x] = bi;
        __threadfence();
        const uint32_t arrived = atomicAdd(completion_counter, 1u) + 1u;
        s_is_last = (arrived == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();

    if (s_is_last != 0u)
    {
        float fv = -FLT_MAX;
        int32_t fi = INT_MAX;
        for (unsigned i = tid; i < gridDim.x; i += 128u)
        {
            const float v = __ldcg(partial_vals + i);
            const int32_t idx = __ldcg(partial_idxs + i);
            if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, fv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0u)
        {
            s_warp_v[warp] = fv;
            s_warp_i[warp] = fi;
        }
        __syncthreads();
        if (tid == 0u)
        {
            float gv = s_warp_v[0];
            int32_t gi = s_warp_i[0];
#pragma unroll
            for (int w = 1; w < 4; ++w)
            {
                const float ov = s_warp_v[w];
                const int32_t oi = s_warp_i[w];
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            out_pairs[0] = gv;
            out_pairs[1] = __int_as_float(gi);
            *completion_counter = 0u;
        }
    }
#else
    (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_scales_A;
    (void)N; (void)K; (void)kb; (void)vocab_offset;
    (void)partial_vals; (void)partial_idxs; (void)completion_counter; (void)out_pairs;
#endif
}

/**
 * @brief 1-launch fused Q8_0 (`CB = 19`) M=1 coalesced LMHead + shard-local argmax -> `(best_val, __int_as_float(global_idx))`.
 *
 * Uses zero weight SMEM and zero inner-loop `__syncwarp()` via 2-lane-pair coalesced 16B streaming loads
 * (`ld.global.cs.v4.u32`, 512 B contiguous per warp per column group = 100% 32B/128B sector efficiency),
 * 2 columns per lane-pair (128 columns/CTA, 2x activation reuse & memory ILP), 1-block-ahead register
 * prefetch, and exact canonical FP32 accumulation (both `OrderedKpar = false` WIDE/DIRECT and
 * `OrderedKpar = true` KPAR reduction trees -> strict 0-ULP bit-identity to canonical 1-pass Q8_0 GEMV).
 * Self-resets `completion_counter` on the last retiring CTA for capture-safe infinite graph replay.
 */
template <bool OrderedKpar>
__global__ __launch_bounds__(128, 6) void nativeQuantisedGemvDirectPublishQ8M1CoalescedFusedArgmax(
    const int8_t *__restrict__ d_A_int8,
    const uint8_t *__restrict__ d_payload,
    const uint16_t *__restrict__ d_scales,
    const float *__restrict__ d_scales_A,
    int N,
    int K,
    int kb,
    int vocab_offset,
    float *__restrict__ partial_vals,
    int32_t *__restrict__ partial_idxs,
    uint32_t *__restrict__ completion_counter,
    float *__restrict__ out_pairs)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned pair = lane >> 1;
    const unsigned half = lane & 1u;
    const unsigned n = static_cast<unsigned>(N);
    const unsigned num_tiles = (n + 127u) >> 7;
    const unsigned blocks_per_row = static_cast<unsigned>(K >> 5);
    const unsigned blocks_per_split = OrderedKpar
        ? ((blocks_per_row + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb))
        : blocks_per_row;

    __shared__ float s_warp_v[4];
    __shared__ int32_t s_warp_i[4];
    __shared__ uint32_t s_is_last;

    auto ld_cs_i4 = [](const int4 *ptr) __attribute__((always_inline)) -> int4 {
        int4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr));
        return v;
    };
    auto ld_cs_u16 = [](const uint16_t *ptr) __attribute__((always_inline)) -> uint16_t {
        uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
        return v;
    };

    float best_val = -FLT_MAX;
    int32_t best_idx = INT_MAX;

    auto update_best = [&](float v, int32_t idx) __attribute__((always_inline)) {
        if (v > best_val || (v == best_val && idx < best_idx))
        {
            best_val = v;
            best_idx = idx;
        }
    };

#pragma unroll 1
    for (unsigned tile = blockIdx.x; tile < num_tiles; tile += gridDim.x)
    {
        const unsigned col_base32 = tile * 128u + warp * 32u;
        const unsigned col0 = col_base32 + pair;
        const unsigned col1 = col_base32 + 16u + pair;
        const bool valid0 = (col0 < n);
        const bool valid1 = (col1 < n);

        auto prefetch_blk = [&](unsigned blk, int4 &w0, int4 &w1, uint16_t &s0, uint16_t &s1)
            __attribute__((always_inline)) {
            const std::size_t row_off = static_cast<std::size_t>(blk) * n;
            if (valid0)
            {
                const std::size_t elem0 = row_off + col0;
                w0 = ld_cs_i4(reinterpret_cast<const int4 *>(d_payload + elem0 * 32u + half * 16u));
                if (half == 0u)
                    s0 = ld_cs_u16(d_scales + elem0);
            }
            if (valid1)
            {
                const std::size_t elem1 = row_off + col1;
                w1 = ld_cs_i4(reinterpret_cast<const int4 *>(d_payload + elem1 * 32u + half * 16u));
                if (half == 0u)
                    s1 = ld_cs_u16(d_scales + elem1);
            }
        };

        int4 cur_w0{}, cur_w1{};
        uint16_t cur_s0 = 0u, cur_s1 = 0u;
        if (blocks_per_row > 0u)
            prefetch_blk(0u, cur_w0, cur_w1, cur_s0, cur_s1);

        float tot0 = 0.0f;
        float tot1 = 0.0f;

        if constexpr (OrderedKpar)
        {
            unsigned b = 0u;
#pragma unroll 1
            for (int split_index = 0; split_index < kb; ++split_index)
            {
                const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
                float acc0 = 0.0f;
                float acc1 = 0.0f;
#pragma unroll 1
                for (; b < b_end; ++b)
                {
                    int4 next_w0{}, next_w1{};
                    uint16_t next_s0 = 0u, next_s1 = 0u;
                    const unsigned b_next = b + 1u;
                    if (b_next < blocks_per_row)
                        prefetch_blk(b_next, next_w0, next_w1, next_s0, next_s1);

                    const int4 a4 = __ldg(reinterpret_cast<const int4 *>(d_A_int8 + b * 32u) + half);
                    const float scale_a = __ldg(d_scales_A + b);

                    int32_t dot0 = 0;
                    if (valid0)
                    {
                        dot0 = __dp4a(a4.x, cur_w0.x, 0);
                        dot0 = __dp4a(a4.y, cur_w0.y, dot0);
                        dot0 = __dp4a(a4.z, cur_w0.z, dot0);
                        dot0 = __dp4a(a4.w, cur_w0.w, dot0);
                    }
                    int32_t dot1 = 0;
                    if (valid1)
                    {
                        dot1 = __dp4a(a4.x, cur_w1.x, 0);
                        dot1 = __dp4a(a4.y, cur_w1.y, dot1);
                        dot1 = __dp4a(a4.z, cur_w1.z, dot1);
                        dot1 = __dp4a(a4.w, cur_w1.w, dot1);
                    }
                    const int32_t peer0 = __shfl_xor_sync(0xffffffffu, dot0, 1);
                    const int32_t peer1 = __shfl_xor_sync(0xffffffffu, dot1, 1);
                    if (half == 0u)
                    {
                        if (valid0)
                        {
                            const float ws0 = __half2float(__ushort_as_half(cur_s0));
                            acc0 = __fadd_rn(acc0,
                                ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot0 + peer0, ws0, scale_a));
                        }
                        if (valid1)
                        {
                            const float ws1 = __half2float(__ushort_as_half(cur_s1));
                            acc1 = __fadd_rn(acc1,
                                ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot1 + peer1, ws1, scale_a));
                        }
                    }
                    cur_w0 = next_w0;
                    cur_w1 = next_w1;
                    cur_s0 = next_s0;
                    cur_s1 = next_s1;
                }
                if (half == 0u)
                {
                    tot0 = __fadd_rn(tot0, __fmul_rn(1.0f, acc0));
                    tot1 = __fadd_rn(tot1, __fmul_rn(1.0f, acc1));
                }
            }
        }
        else
        {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
#pragma unroll 1
            for (unsigned b = 0u; b < blocks_per_row; ++b)
            {
                int4 next_w0{}, next_w1{};
                uint16_t next_s0 = 0u, next_s1 = 0u;
                const unsigned b_next = b + 1u;
                if (b_next < blocks_per_row)
                    prefetch_blk(b_next, next_w0, next_w1, next_s0, next_s1);

                const int4 a4 = __ldg(reinterpret_cast<const int4 *>(d_A_int8 + b * 32u) + half);
                const float scale_a = __ldg(d_scales_A + b);

                int32_t dot0 = 0;
                if (valid0)
                {
                    dot0 = __dp4a(a4.x, cur_w0.x, 0);
                    dot0 = __dp4a(a4.y, cur_w0.y, dot0);
                    dot0 = __dp4a(a4.z, cur_w0.z, dot0);
                    dot0 = __dp4a(a4.w, cur_w0.w, dot0);
                }
                int32_t dot1 = 0;
                if (valid1)
                {
                    dot1 = __dp4a(a4.x, cur_w1.x, 0);
                    dot1 = __dp4a(a4.y, cur_w1.y, dot1);
                    dot1 = __dp4a(a4.z, cur_w1.z, dot1);
                    dot1 = __dp4a(a4.w, cur_w1.w, dot1);
                }
                const int32_t peer0 = __shfl_xor_sync(0xffffffffu, dot0, 1);
                const int32_t peer1 = __shfl_xor_sync(0xffffffffu, dot1, 1);
                if (half == 0u)
                {
                    if (valid0)
                    {
                        const float ws0 = __half2float(__ushort_as_half(cur_s0));
                        acc0 = __fadd_rn(acc0,
                            ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot0 + peer0, ws0, scale_a));
                    }
                    if (valid1)
                    {
                        const float ws1 = __half2float(__ushort_as_half(cur_s1));
                        acc1 = __fadd_rn(acc1,
                            ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot1 + peer1, ws1, scale_a));
                    }
                }
                cur_w0 = next_w0;
                cur_w1 = next_w1;
                cur_s0 = next_s0;
                cur_s1 = next_s1;
            }
            if (half == 0u)
            {
                tot0 = __fmul_rn(1.0f, acc0);
                tot1 = __fmul_rn(1.0f, acc1);
            }
        }

        if (half == 0u)
        {
            if (valid0)
                update_best(tot0, vocab_offset + static_cast<int32_t>(col0));
            if (valid1)
                update_best(tot1, vocab_offset + static_cast<int32_t>(col1));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        const float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx))
        {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0u)
    {
        s_warp_v[warp] = best_val;
        s_warp_i[warp] = best_idx;
    }
    __syncthreads();

    if (tid == 0u)
    {
        float bv = s_warp_v[0];
        int32_t bi = s_warp_i[0];
#pragma unroll
        for (int w = 1; w < 4; ++w)
        {
            const float ov = s_warp_v[w];
            const int32_t oi = s_warp_i[w];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        partial_vals[blockIdx.x] = bv;
        partial_idxs[blockIdx.x] = bi;
        __threadfence();
        const uint32_t arrived = atomicAdd(completion_counter, 1u) + 1u;
        s_is_last = (arrived == gridDim.x) ? 1u : 0u;
    }
    __syncthreads();

    if (s_is_last != 0u)
    {
        float fv = -FLT_MAX;
        int32_t fi = INT_MAX;
        for (unsigned i = tid; i < gridDim.x; i += 128u)
        {
            const float v = __ldcg(partial_vals + i);
            const int32_t idx = __ldcg(partial_idxs + i);
            if (v > fv || (v == fv && idx < fi)) { fv = v; fi = idx; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, fv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0u)
        {
            s_warp_v[warp] = fv;
            s_warp_i[warp] = fi;
        }
        __syncthreads();
        if (tid == 0u)
        {
            float gv = s_warp_v[0];
            int32_t gi = s_warp_i[0];
#pragma unroll
            for (int w = 1; w < 4; ++w)
            {
                const float ov = s_warp_v[w];
                const int32_t oi = s_warp_i[w];
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            out_pairs[0] = gv;
            out_pairs[1] = __int_as_float(gi);
            *completion_counter = 0u;
        }
    }
#else
    (void)d_A_int8; (void)d_payload; (void)d_scales; (void)d_scales_A;
    (void)N; (void)K; (void)kb; (void)vocab_offset;
    (void)partial_vals; (void)partial_idxs; (void)completion_counter; (void)out_pairs;
#endif
}
/**
 * @brief Roofline 64-col/CTA (4 warps x 16 cols) true-pipelined `cp.async` + `mma.sync.m16n8k16.s8` Q6_K DirectPublish (0-ULP!).
 *
 * Zero-stall software pipeline:
 * - Hardware `cp.async.cg.shared.global` (16 B) streams 384 B/warp (`24 x 16 B`) directly into double-buffered
 *   `s_pay[4][2][96]` (3 KB/CTA) with zero register staging and `cp.async.wait_group 1` overlap.
 * - Raw `uint16_t` scale codes are prefetched via `ld.global.cs.u16` for `b + 1` and decoded ONLY on the next iteration
 *   (zero load-to-use stall before MMA!).
 * - Full-utilization `m16n8k16` (2x IMMA throughput vs zero-padded `m16n8k32`), hoisted `a`/`sc` across `g = 0..1`,
 *   single weight pass for all `M <= 32`, and exact canonical `split_index = 0..kb-1` reduction bit-for-bit.
 */
template <class Rows = ::llaminar2::DeviceRowRange>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__global__ __launch_bounds__(128, 4) void nativeQuantisedGemvDirectPublishQ6MmaCoalesced(
#else
__global__ __launch_bounds__(128, 2) void nativeQuantisedGemvDirectPublishQ6MmaCoalesced(
#endif
    const int8_t *__restrict__ d_A_int8,
    const uint8_t *__restrict__ d_payload,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
    float *__restrict__ d_C,
    const float *__restrict__ d_scales_A,
    const float *__restrict__ d_C_existing,
    const float *__restrict__ d_bias,
    int N,
    int K,
    int kb,
    float alpha,
    float beta,
    Rows rows)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace ::llaminar2::cuda_native_quantised;
    using namespace ::llaminar2::native_quantised_scale;
    using ::llaminar2::cuda_native_quantised_dp_fast::dpExpandQ6HighByte;
    namespace sb = ::llaminar2::native_quantised_superblock;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned lane_row = lane >> 2;
    const unsigned kword = lane & 3u;
    const unsigned c_lo = kword * 2u;
    const unsigned c_hi = c_lo + 1u;
    const unsigned col_base16 = static_cast<unsigned>(blockIdx.y) * 64u + warp * 16u;
    const unsigned n = static_cast<unsigned>(N);
    if (col_base16 >= n)
        return;

    const unsigned blocks_per_row = static_cast<unsigned>(K >> 5);
    const unsigned blocks_per_split =
        (blocks_per_row + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb);
    const auto *act_w = reinterpret_cast<const uint32_t *>(d_A_int8);
    const auto *code_plane = static_cast<const uint16_t *>(static_cast<const void *>(d_meta.primary));
    const auto *sb_plane = static_cast<const uint16_t *>(d_meta.secondary);

    __shared__ alignas(16) uint32_t s_pay[4][2][96]; // 3,072 B/CTA (double-buffered 4 warps x 16 cols x 24 B)
    __shared__ alignas(16) float s_tot[4][2][2][4][32]; // 8,192 B/CTA (split_index fold bank, 0 bank conflicts)

    auto mma16x8x16 = [](int32_t d[4], uint32_t a0, uint32_t a1, uint32_t b0) __attribute__((always_inline)) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a0), "r"(a1), "r"(b0));
    };

    auto publish = [&](int r, unsigned col, float sum) __attribute__((always_inline)) {
        const std::size_t out_idx = static_cast<std::size_t>(r) * n + col;
        if (beta != 0.0f && d_C_existing)
            sum = __fadd_rn(sum, __fmul_rn(beta, d_C_existing[out_idx]));
        if (d_bias)
            sum = __fadd_rn(sum, d_bias[col]);
        d_C[out_idx] = sum;
    };

    const unsigned meta_col = col_base16 + lane;
    const bool v_meta = (lane < 16u);
    const std::size_t k_words = static_cast<std::size_t>(blocks_per_row) * 8u;

    auto run_tile = [&](auto row_tiles_tag, int row_base, int active_m, int tile_m) __attribute__((always_inline)) {
        constexpr int kRowTiles = row_tiles_tag.value;
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int t = 0; t < kRowTiles; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    s_tot[warp][g][t][i][lane] = 0.0f;

        uint16_t next_code_u16 = 0u;
        uint16_t next_sb_raw = 0u;

        auto issue_meta = [&](unsigned blk) __attribute__((always_inline)) {
            if (!v_meta) return;
            const std::size_t lin = static_cast<std::size_t>(blk) * n + meta_col;
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(next_code_u16) : "l"(code_plane + lin));
            if ((blk & 7u) == 0u)
            {
                const std::size_t sb_idx = static_cast<std::size_t>(blk >> 3) * n + meta_col;
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(next_sb_raw) : "l"(sb_plane + sb_idx));
            }
        };

        auto issue_pay_async = [&](unsigned blk, unsigned buf) __attribute__((always_inline)) {
            if (lane < 24u)
            {
                const std::size_t elem0 = static_cast<std::size_t>(blk) * n + col_base16;
                const void *gptr = d_payload + elem0 * 24u + static_cast<std::size_t>(lane) * 16u;
                const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(s_pay[warp][buf] + lane * 4u));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(gptr) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        unsigned b = 0u;
        unsigned buf = 0u;
        if (blocks_per_row > 0u)
        {
            issue_pay_async(0u, 0u);
            issue_meta(0u);
        }

#pragma unroll 1
        for (int split_index = 0; split_index < kb; ++split_index)
        {
            const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
            float acc[2][kRowTiles][4];
#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int t = 0; t < kRowTiles; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        acc[g][t][i] = 0.0f;

#pragma unroll 1
            for (; b < b_end; ++b, buf ^= 1u)
            {
                const uint16_t cur_code = next_code_u16;
                const uint16_t cur_sb = next_sb_raw;

                const unsigned b_next = b + 1u;
                if (b_next < blocks_per_row)
                {
                    issue_pay_async(b_next, buf ^ 1u);
                    issue_meta(b_next);
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                }
                else
                {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncwarp();

                float my_lo = 0.0f, my_hi = 0.0f;
                if (v_meta)
                {
                    const auto ds = native_quantised_dual_scales_rn<8>(cur_sb, cur_code);
                    my_lo = ds.low;
                    my_hi = ds.high;
                }

                const uint32_t *const w_pay = s_pay[warp][buf];
                const unsigned sh8 = kword * 8u;
                const unsigned a_off = b * 8u + kword;

                // Outer g = 0..1 decodes Q6_K weights & shuffles scales ONCE, reused across all kRowTiles!
#pragma unroll
                for (int g = 0; g < 2; ++g)
                {
                    const unsigned c_idx = static_cast<unsigned>(g) * 8u + lane_row;
                    const uint32_t raw = w_pay[c_idx * 6u + kword];
                    const uint2 qh = *reinterpret_cast<const uint2 *>(w_pay + c_idx * 6u + 4u);
                    const uint32_t bm0 = __vsub4((raw & 0x0F0F0F0Fu) | dpExpandQ6HighByte((qh.x >> sh8) & 0xFFu), 0x20202020u);
                    const uint32_t bm1 = __vsub4(((raw >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte((qh.y >> sh8) & 0xFFu), 0x20202020u);

                    const int g_base = g * 8;
                    const float ws0_lo = __shfl_sync(0xffffffffu, my_lo, g_base + static_cast<int>(c_lo));
                    const float ws0_hi = __shfl_sync(0xffffffffu, my_hi, g_base + static_cast<int>(c_lo));
                    const float ws1_lo = __shfl_sync(0xffffffffu, my_lo, g_base + static_cast<int>(c_hi));
                    const float ws1_hi = __shfl_sync(0xffffffffu, my_hi, g_base + static_cast<int>(c_hi));

#pragma unroll
                    for (int t = 0; t < kRowTiles; ++t)
                    {
                        const bool has_hi_t = (tile_m > t * 16 + 8);
                        const int r0 = min(row_base + t * 16 + static_cast<int>(lane_row), active_m - 1);
                        const int r1 = has_hi_t ? min(row_base + t * 16 + static_cast<int>(lane_row) + 8, active_m - 1) : r0;
                        const std::size_t ab0 = static_cast<std::size_t>(r0) * k_words + a_off;
                        const std::size_t ab1 = static_cast<std::size_t>(r1) * k_words + a_off;
                        const uint32_t a_lo0 = __ldg(act_w + ab0);
                        const uint32_t a_lo1 = has_hi_t ? __ldg(act_w + ab1) : 0u;
                        const uint32_t a_hi0 = __ldg(act_w + ab0 + 4u);
                        const uint32_t a_hi1 = has_hi_t ? __ldg(act_w + ab1 + 4u) : 0u;
                        const float sc0 = __ldg(d_scales_A + static_cast<std::size_t>(r0) * blocks_per_row + b);
                        const float sc1 = has_hi_t ? __ldg(d_scales_A + static_cast<std::size_t>(r1) * blocks_per_row + b) : 0.0f;

                        int32_t dot_lo[4] = {0, 0, 0, 0};
                        int32_t dot_hi[4] = {0, 0, 0, 0};
                        mma16x8x16(dot_lo, a_lo0, a_lo1, bm0);
                        mma16x8x16(dot_hi, a_hi0, a_hi1, bm1);

                        acc[g][t][0] = __fadd_rn(acc[g][t][0],
                            ::llaminar2::device_native_quantised_contract::dualScaleBlock(dot_lo[0], dot_hi[0], ws0_lo, ws0_hi, sc0));
                        acc[g][t][1] = __fadd_rn(acc[g][t][1],
                            ::llaminar2::device_native_quantised_contract::dualScaleBlock(dot_lo[1], dot_hi[1], ws1_lo, ws1_hi, sc0));
                        if (has_hi_t)
                        {
                            acc[g][t][2] = __fadd_rn(acc[g][t][2],
                                ::llaminar2::device_native_quantised_contract::dualScaleBlock(dot_lo[2], dot_hi[2], ws0_lo, ws0_hi, sc1));
                            acc[g][t][3] = __fadd_rn(acc[g][t][3],
                                ::llaminar2::device_native_quantised_contract::dualScaleBlock(dot_lo[3], dot_hi[3], ws1_lo, ws1_hi, sc1));
                        }
                    }
                }
                __syncwarp();
            }

#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int t = 0; t < kRowTiles; ++t)
                {
                    s_tot[warp][g][t][0][lane] = __fadd_rn(s_tot[warp][g][t][0][lane], __fmul_rn(alpha, acc[g][t][0]));
                    s_tot[warp][g][t][1][lane] = __fadd_rn(s_tot[warp][g][t][1][lane], __fmul_rn(alpha, acc[g][t][1]));
                    if (tile_m > t * 16 + 8)
                    {
                        s_tot[warp][g][t][2][lane] = __fadd_rn(s_tot[warp][g][t][2][lane], __fmul_rn(alpha, acc[g][t][2]));
                        s_tot[warp][g][t][3][lane] = __fadd_rn(s_tot[warp][g][t][3][lane], __fmul_rn(alpha, acc[g][t][3]));
                    }
                }
        }

#pragma unroll
        for (int g = 0; g < 2; ++g)
        {
            const unsigned out_col = col_base16 + static_cast<unsigned>(g) * 8u + c_lo;
#pragma unroll
            for (int t = 0; t < kRowTiles; ++t)
            {
                const int r_lo = row_base + t * 16 + static_cast<int>(lane_row);
                if (r_lo < active_m)
                {
                    publish(r_lo, out_col, s_tot[warp][g][t][0][lane]);
                    publish(r_lo, out_col + 1u, s_tot[warp][g][t][1][lane]);
                }
                if (tile_m > t * 16 + 8)
                {
                    const int r_hi = r_lo + 8;
                    if (r_hi < active_m)
                    {
                        publish(r_hi, out_col, s_tot[warp][g][t][2][lane]);
                        publish(r_hi, out_col + 1u, s_tot[warp][g][t][3][lane]);
                    }
                }
            }
        }
    };

    ::llaminar2::ProjectionWorkCursor rowWork(rows, int(blockIdx.x), int(gridDim.x), 32);
    int row_base, active_m;
    while (rowWork.next(row_base, active_m))
    {
        const int tile_m = min(32, active_m - row_base);
        if (tile_m <= 16)
            run_tile(std::integral_constant<int, 1>{}, row_base, active_m, tile_m);
        else
            run_tile(std::integral_constant<int, 2>{}, row_base, active_m, tile_m);
    }
#else
    (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C; (void)d_scales_A;
    (void)d_C_existing; (void)d_bias; (void)N; (void)K; (void)kb;
    (void)alpha; (void)beta; (void)rows;
#endif
}

static bool g_dispatch_grouped_rows_override = false;
static bool g_dispatch_tensor_core_override = false;

bool tryLaunchQ6MmaCoalesced(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
    float *d_C_fp32,
    const float *d_scales_A_block,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    const float *d_C_existing,
    const float *d_bias,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    int cuda_device_id,
    void *stream,
    CUDAGemvContext *gemv_ctx,
    const llaminar2::DeviceRowRange *row_range,
    bool &launch_ok)
{
    if (codebook_id != 8u || M < 2 || N < 32768 || (N & 63) != 0 || K < 2048 || (K & 31) != 0 ||
        !d_A_int8 || !d_payload || !d_meta.primary || !d_C_fp32 || !d_scales_A_block ||
        !gemv_ctx || !stream || cuda_device_id < 0 ||
        !d_meta.coded() || !d_meta.secondary || d_meta.code_bit_shift != 0u ||
        d_meta.superblock_phase != 0u ||
        (reinterpret_cast<uintptr_t>(d_payload) & 15u) != 0u ||
        (row_range && row_range->physicalRows() != M) ||
        cudaNativeQuantisedGemvSweep_isActive_shard_0() ||
        g_dispatch_grouped_rows_override ||
        g_dispatch_tensor_core_override ||
        cudaNativeQuantisedGemvTuned_getSerialPartitionN_shard_0() != 0)
    {
        return false;
    }
    const auto &hw = llaminar2::cudaHardwareMetadata().at(cuda_device_id);
    if (hw.sm_major < 8)
        return false;
    const int num_sms = std::max(1, hw.sm_count);
    int ordered_kpar = 0;
    int kb_capped = 0;
    const uint8_t policy_cb = llaminar2::nativeQuantisedPolicyCodebook(arithmetic_policy_codebook_id);
    const auto query_sched = [&]() -> bool {
        const uint8_t codebook_id = policy_cb;
        LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
            cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule,
            false,
            policy_cb, N, K, num_sms, &ordered_kpar, &kb_capped);
    };
    if (!query_sched() || ordered_kpar == 0 || kb_capped <= 0)
    {
        return false;
    }
    const int row_tiles = (M + 31) / 32;
    const int col_tiles = (N + 63) / 64;
    if (col_tiles > 65535 ||
        static_cast<size_t>(col_tiles) * static_cast<size_t>(row_tiles) < static_cast<size_t>(num_sms) * 4u)
    {
        return false;
    }
    if (cudaSetDevice(cuda_device_id) != cudaSuccess)
    {
        launch_ok = false;
        return true;
    }
    cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    launch_ok = llaminar2::dispatchProjectionRows(M, row_range, [&](auto rows) {
        nativeQuantisedGemvDirectPublishQ6MmaCoalesced<<<
            dim3(row_tiles, col_tiles, 1), 128, 0, cuda_stream>>>(
            d_A_int8, d_payload, d_meta, d_C_fp32, d_scales_A_block,
            d_C_existing, d_bias, N, K, kb_capped, alpha, beta, rows);
        return cudaGetLastError() == cudaSuccess;
    });
    if (launch_ok && llaminar2::PerfStatsCollector::isDomainEnabled("kernel"))
    {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool captured = (cudaStreamIsCapturing(cuda_stream, &cap_status) == cudaSuccess) &&
                              (cap_status != cudaStreamCaptureStatusNone);
        llaminar2::PerfStatsCollector::addCounter(
            "kernel",
            "cuda_native_quantised_gemv_dispatch",
            1.0,
            "decode",
            "cuda:" + std::to_string(cuda_device_id),
            llaminar2::PerfStatsCollector::Tags{
                {"codebook", "8"},
                {"arithmetic_policy_codebook", std::to_string(static_cast<int>(arithmetic_policy_codebook_id))},
                {"m", std::to_string(M)},
                {"n", std::to_string(N)},
                {"k", std::to_string(K)},
                {"execution_mode", captured ? "graph_captured" : "eager"},
                {"semantic_contract", "verifier_serial_m1_bitwise"},
                {"effective_candidate_id", "cuda.native_quantised.decode.verifier.q6_mma_coalesced"},
                {"route", "tensor_core"},
                {"effective_kb", std::to_string(kb_capped)},
                {"force_two_phase", "0"},
                {"publication", row_range ? "ordered_counted_single_partition" : "ordered_single_partition"},
                {"rowmajor_available", "false"}});
    }
    return true;
}
} // namespace

extern "C"
{
/**
 * @brief Validate capture-safe stream ownership once, then route the exact candidate.
 * @details The full buffer/epilogue contract is declared in CUDACanonicalKpartFold.h.
 */
bool cudaNativeQuantisedGemvTuned_fusedKpar_fp32(
    const int8_t *activations, const uint8_t *payload, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes metadata, float *output,
    const float *activation_scales, int n, float alpha, float beta,
    const float *existing, const float *bias, uint8_t codebook_id, int device,
    void *raw_stream, const llaminar2::CUDACanonicalKpartFoldPlan &plan)
{
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
        !activations || !payload || !metadata.primary || !output || !activation_scales ||
        n <= 0 || device < 0 || (beta != 0.0f && !existing) ||
        reinterpret_cast<uintptr_t>(activations) % alignof(int4) != 0)
        return false;
    int current_device = -1;
    CUcontext current_context = nullptr, stream_context = nullptr;
    // cudaStreamGetDevice invalidates active capture. These driver metadata
    // queries are capture-safe and prove stronger, exact context ownership.
    // Nothing is downloaded, synchronized, or remembered in a shadow cache.
    if (cudaGetDevice(&current_device) != cudaSuccess || current_device != device ||
        llaminar2::CUDADriverApi::instance().ctxGetCurrent(&current_context) != CUDA_SUCCESS || !current_context ||
        llaminar2::CUDADriverApi::instance().streamGetCtx(stream, &stream_context) != CUDA_SUCCESS ||
        stream_context != current_context)
        return false;
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_fusedKpar_fp32, false,
        activations, payload, metadata, output,
        activation_scales, n, alpha, beta, existing, bias, codebook_id,
        device, stream, plan);
}

/** @brief Route the header-declared resource query to its one template owner. */
bool cudaNativeQuantisedGemvTuned_fusedKpar_resources(
    uint8_t codebook_id, const llaminar2::CUDACanonicalKpartFoldPlan &plan,
    llaminar2::CUDACanonicalKpartFoldResources &resources)
{
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_fusedKpar_resources, false,
        codebook_id, plan, resources);
}

bool cudaNativeQuantisedGemvTuned_supportsCodebook(uint8_t codebook_id)
{
    return shardIndexForCodebook(codebook_id) >= 0;
}

bool cudaNativeQuantisedGemvTuned_queryGeneratedDispatch(
    uint8_t codebook_id,
    int graph_captured,
    int m,
    int n,
    int k,
    int *shape_id,
    int *tile_n,
    int *cpt,
    int *exact_kb)
{
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_queryGeneratedDispatch,
        false,
        codebook_id,
        graph_captured,
        m,
        n,
        k,
        shape_id,
        tile_n,
        cpt,
        exact_kb);
}

/**
 * @brief Resolve a complete source arithmetic policy on its owning shard.
 *
 * Routing arithmetic lookup to the source shard avoids multiplying generated
 * selector instantiations for the explicit physical-19 representation.
 */
bool cudaNativeQuantisedGemvTuned_resolveArithmeticPolicy(
    uint8_t codebook_id,
    int graph_captured,
    int m,
    int n,
    int k,
    int *shape_id,
    int *tile_n,
    int *cpt,
    int *target_waves,
    int *mkg,
    int *max_kb,
    int *force_two_phase,
    int *exact_kb)
{
    // Resolve arithmetic family before the physical shard switch. Source
    // provenance remains in the descriptor; Q8_1/Q8_K need no new decoder.
    codebook_id = llaminar2::nativeQuantisedPolicyCodebook(codebook_id);
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_queryCompleteGeneratedDispatch,
        false,
        codebook_id,
        graph_captured,
        m,
        n,
        k,
        shape_id,
        tile_n,
        cpt,
        target_waves,
        mkg,
        max_kb,
        force_two_phase,
        exact_kb);
}

/** Resolve a source codebook's grouped-row policy on its owning shard. */
bool cudaNativeQuantisedGemvTuned_resolveGroupedArithmeticPolicy(
    const llaminar2::native_quantised::NativeQuantisedArchitecture &architecture,
    uint8_t codebook_id,
    int graph_captured,
    int m,
    int n,
    int k,
    int *kernel,
    int *grouped_rows)
{
    codebook_id = llaminar2::nativeQuantisedPolicyCodebook(codebook_id);
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_queryGeneratedGroupedDispatch,
        false,
        architecture,
        codebook_id,
        graph_captured,
        m,
        n,
        k,
        kernel,
        grouped_rows);
}

bool cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
    uint8_t codebook_id,
    int n,
    int k,
    int sm_count,
    int *uses_ordered_reducer,
    int *k_partitions)
{
    codebook_id = llaminar2::nativeQuantisedPolicyCodebook(codebook_id);
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule,
        false,
        codebook_id,
        n,
        k,
        sm_count,
        uses_ordered_reducer,
        k_partitions);
}

double cudaNativeQuantisedGemvTuned_measureGeneratedDispatchNs(
    uint8_t codebook_id,
    int graph_captured,
    int m,
    const int *ns,
    const int *ks,
    int query_count,
    int iterations,
    uint64_t *out_checksum)
{
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_measureGeneratedDispatchNs,
        -1.0,
        codebook_id,
        graph_captured,
        m,
        ns,
        ks,
        query_count,
        iterations,
        out_checksum);
}

bool cudaNativeQuantisedGemvTuned_fp32(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
    float *d_C_fp32,
    const float *d_scales_A_block,
    int N,
    int K,
    float alpha,
    float beta,
    const float *d_C_existing,
    const float *d_bias,
    uint8_t codebook_id,
    int cuda_device_id,
    void *stream,
    CUDAGemvContext *gemv_ctx,
    CUDARowMajorWeights **rm_slot)
{
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_fp32,
        false,
        d_A_int8,
        d_payload,
        d_meta,
        d_C_fp32,
        d_scales_A_block,
        N,
        K,
        alpha,
        beta,
        d_C_existing,
        d_bias,
        codebook_id,
        cuda_device_id,
        stream,
        gemv_ctx,
        rm_slot);
}

/**
 * @brief Route a physical CUDA decoder with an independent arithmetic policy.
 *
 * The physical codebook selects the decoder shard; the policy codebook selects
 * the original source format’s generated launch and reduction tree.
 */
bool cudaNativeQuantisedGemvTuned_fp32_withPolicy(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
    float *d_C_fp32,
    const float *d_scales_A_block,
    int N,
    int K,
    float alpha,
    float beta,
    const float *d_C_existing,
    const float *d_bias,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    int cuda_device_id,
    void *stream,
    CUDAGemvContext *gemv_ctx,
    CUDARowMajorWeights **rm_slot)
{
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_fp32_withPolicy,
        false,
        d_A_int8,
        d_payload,
        d_meta,
        d_C_fp32,
        d_scales_A_block,
        N,
        K,
        alpha,
        beta,
        d_C_existing,
        d_bias,
        codebook_id,
        arithmetic_policy_codebook_id,
        cuda_device_id,
        stream,
        gemv_ctx,
        rm_slot);
}

bool cudaNativeQuantisedGemvTuned_small_m_fp32(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
    float *d_C_fp32,
    const float *d_scales_A_block,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    const float *d_C_existing,
    const float *d_bias,
    uint8_t codebook_id,
    int cuda_device_id,
    void *stream,
    CUDAGemvContext *gemv_ctx,
    CUDARowMajorWeights **rm_slot)
{
    bool q6_ok = false;
    if (tryLaunchQ6MmaCoalesced(
            d_A_int8, d_payload, d_meta, d_C_fp32, d_scales_A_block,
            M, N, K, alpha, beta, d_C_existing, d_bias,
            codebook_id, codebook_id, cuda_device_id, stream, gemv_ctx, nullptr, q6_ok))
    {
        return q6_ok;
    }
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_small_m_fp32,
        false,
        d_A_int8,
        d_payload,
        d_meta,
        d_C_fp32,
        d_scales_A_block,
        M,
        N,
        K,
        alpha,
        beta,
        d_C_existing,
        d_bias,
        codebook_id,
        cuda_device_id,
        stream,
        gemv_ctx,
        rm_slot);
}

/**
 * @brief Route grouped CUDA decode with source-format arithmetic identity.
 * @see CUDAGroupedVerifierLaunch.h for the canonical operand/count contract.
 *
 * The dispatcher forwards immutable launch metadata; it never reads the live
 * device count or changes the selected physical codebook shard.
 */
bool cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
    float *d_C_fp32,
    const float *d_scales_A_block,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    const float *d_C_existing,
    const float *d_bias,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    int cuda_device_id,
    void *stream,
    CUDAGemvContext *gemv_ctx,
    CUDARowMajorWeights **rm_slot,
    const llaminar2::DeviceRowRange *row_range)
{
    bool q6_ok = false;
    if (tryLaunchQ6MmaCoalesced(
            d_A_int8, d_payload, d_meta, d_C_fp32, d_scales_A_block,
            M, N, K, alpha, beta, d_C_existing, d_bias,
            codebook_id, arithmetic_policy_codebook_id, cuda_device_id, stream, gemv_ctx, row_range, q6_ok))
    {
        return q6_ok;
    }
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy,
        false,
        d_A_int8,
        d_payload,
        d_meta,
        d_C_fp32,
        d_scales_A_block,
        M,
        N,
        K,
        alpha,
        beta,
        d_C_existing,
        d_bias,
        codebook_id,
        arithmetic_policy_codebook_id,
        cuda_device_id,
        stream,
        gemv_ctx,
        rm_slot,
        row_range);
}

bool cudaNativeQuantisedInitIQGridTables_tuned()
{
    /* Device symbols are shared across the linked CUDA module. */
    return cudaNativeQuantisedInitIQGridTables_tuned_shard_0();
}

void cudaNativeQuantisedGemvSweep_setConfig(
    int kernel_family,
    int tile_n,
    int cpt,
    int target_waves,
    int mkg,
    int max_kb,
    int exact_kb,
    int force_two_phase)
{
    LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvSweep_setConfig,
        kernel_family,
        tile_n,
        cpt,
        target_waves,
        mkg,
        max_kb,
        exact_kb,
        force_two_phase);
}

void cudaNativeQuantisedGemvSweep_clearConfig()
{
    g_dispatch_grouped_rows_override = false;
    LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvSweep_clearConfig);
}

void cudaNativeQuantisedGemvSweep_setGroupedRows(int rows_per_tile)
{
    g_dispatch_grouped_rows_override = (rows_per_tile != 0);
    LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvSweep_setGroupedRows,
        rows_per_tile);
}

void cudaNativeQuantisedGroupedVerifier_setTensorCoreOverride(int enabled)
{
    g_dispatch_tensor_core_override = (enabled != 0);
    LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGroupedVerifier_setTensorCoreOverride,
        enabled);
}

bool cudaNativeQuantisedGemvSweep_isActive()
{
    /* Every public mutation fans out before returning. */
    return cudaNativeQuantisedGemvSweep_isActive_shard_0();
}

void cudaNativeQuantisedGemvTuned_clearStaticState()
{
    g_dispatch_grouped_rows_override = false;
    g_dispatch_tensor_core_override = false;
    LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_clearStaticState);
}

CUDAGemvContext *cudaGemvContext_create(int cuda_device_id)
{
    return cudaGemvContext_create_shard_0(cuda_device_id);
}

void cudaGemvContext_destroy(CUDAGemvContext *ctx)
{
    cudaGemvContext_destroy_shard_0(ctx);
}

void cudaGemvContext_bindWorkspace(
    CUDAGemvContext *ctx,
    float *kpar_partials,
    size_t kpar_partials_bytes)
{
    cudaGemvContext_bindWorkspace_shard_0(
        ctx,
        kpar_partials,
        kpar_partials_bytes);
}

CUDARowMajorWeights *cudaRowMajorWeights_createForCodebook(
    const uint8_t *d_payload_col,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta_col,
    int N,
    int K,
    uint8_t codebook_id,
    int cuda_device_id,
    void *stream)
{
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaRowMajorWeights_createForCodebook,
        nullptr,
        d_payload_col,
        meta_col,
        N,
        K,
        codebook_id,
        cuda_device_id,
        stream);
}

bool cudaNativeQuantisedGemvTuned_policyRequiresRowMajor(
    uint8_t codebook_id,
    int N,
    int K)
{
    LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_policyRequiresRowMajor,
        false,
        codebook_id,
        N,
        K);
}

void cudaRowMajorWeights_destroy(CUDARowMajorWeights *rm)
{
    cudaRowMajorWeights_destroy_shard_0(rm);
}

void cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(int enabled)
{
    LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config,
        enabled);
}

int cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config()
{
    return cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config_shard_0();
}

void cudaNativeQuantisedGemvTuned_setSerialPartitionN(int n)
{
    LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD(
        cudaNativeQuantisedGemvTuned_setSerialPartitionN,
        n);
}

int cudaNativeQuantisedGemvTuned_getSerialPartitionN()
{
    return cudaNativeQuantisedGemvTuned_getSerialPartitionN_shard_0();
}

/**
 * @brief Launch 1-kernel fused wide Q6_K (`CB = 8`) or Q8_0 (`CB = 19`) M=1 LMHead + shard-local argmax -> `(best_val, __int_as_float(global_idx))`.
 * @return 1 if fused kernel launched, 0 if shape/codebook requires general two-stage path, -1 on CUDA error.
 */
int cudaNativeQuantisedGemv_m1_fused_shard_local_argmax_fp32(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
    const float *d_scales_A,
    int N,
    int K,
    int vocab_offset,
    uint8_t codebook_id,
    uint8_t arithmetic_policy_codebook_id,
    float *partial_vals,
    int32_t *partial_idxs,
    int partial_capacity,
    uint32_t *completion_counter,
    float *out_pairs,
    int cuda_device_id,
    void *raw_stream)
{
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
        !d_A_int8 || !d_payload || !d_meta.primary || !d_scales_A ||
        !partial_vals || !partial_idxs || !completion_counter || !out_pairs ||
        N <= 0 || K <= 0 || vocab_offset < 0 || partial_capacity < 1 || cuda_device_id < 0)
    {
        return -1;
    }
    const bool is_q6 = (codebook_id == 8u);
    const bool is_q8 = (codebook_id == 19u);
    if ((!is_q6 && !is_q8) || N < 32768 || K < 2048 || (K & 31) != 0 ||
        cudaNativeQuantisedGemvSweep_isActive() ||
        cudaNativeQuantisedGemvTuned_getSerialPartitionN() != 0)
    {
        return 0;
    }
    if (is_q8 && ((reinterpret_cast<uintptr_t>(d_payload) & 15u) != 0u))
        return 0;

    const auto &hw = llaminar2::cudaHardwareMetadata().at(cuda_device_id);
    const int num_sms = std::max(1, hw.sm_count);
    int kb_capped = 0;
    int ordered_kpar = 0;
    if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
            arithmetic_policy_codebook_id, N, K, num_sms, &ordered_kpar, &kb_capped) ||
        kb_capped <= 0)
    {
        return 0;
    }

    const int num_tiles = (N + 127) / 128;
    if (is_q6)
    {
        if (ordered_kpar == 0 || static_cast<size_t>(num_tiles) < static_cast<size_t>(num_sms) * 4u)
            return 0;
        const int grid_x = std::min(num_tiles, partial_capacity);
        if (cudaSetDevice(cuda_device_id) != cudaSuccess)
            return -1;
        nativeQuantisedGemvDirectPublishQ6M1CoalescedFusedArgmax<<<
            static_cast<unsigned>(grid_x), 128u, 0u, stream>>>(
            d_A_int8, d_payload, d_meta, d_scales_A,
            N, K, kb_capped, vocab_offset,
            partial_vals, partial_idxs, completion_counter, out_pairs);
        return (cudaGetLastError() == cudaSuccess) ? 1 : -1;
    }

    if (static_cast<size_t>(num_tiles) < static_cast<size_t>(num_sms))
        return 0;
    const int grid_x = std::min(num_tiles, std::min(num_sms * 6, partial_capacity));
    if (cudaSetDevice(cuda_device_id) != cudaSuccess)
        return -1;
    const auto *d_scales = static_cast<const uint16_t *>(d_meta.primary);
    if (ordered_kpar != 0)
    {
        nativeQuantisedGemvDirectPublishQ8M1CoalescedFusedArgmax<true><<<
            static_cast<unsigned>(grid_x), 128u, 0u, stream>>>(
            d_A_int8, d_payload, d_scales, d_scales_A,
            N, K, kb_capped, vocab_offset,
            partial_vals, partial_idxs, completion_counter, out_pairs);
    }
    else
    {
        nativeQuantisedGemvDirectPublishQ8M1CoalescedFusedArgmax<false><<<
            static_cast<unsigned>(grid_x), 128u, 0u, stream>>>(
            d_A_int8, d_payload, d_scales, d_scales_A,
            N, K, 1, vocab_offset,
            partial_vals, partial_idxs, completion_counter, out_pairs);
    }
    return (cudaGetLastError() == cudaSuccess) ? 1 : -1;
}
} // extern "C"

#undef LLAMINAR_FOR_EACH_CUDA_NATIVE_QUANTISED_SHARD
#undef LLAMINAR_ROUTE_CUDA_NATIVE_QUANTISED_SHARD
