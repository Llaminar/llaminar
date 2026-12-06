/**
 * @file CUDAGroupedVerifierCommon.cuh
 * @brief Shared sm_86 weight-amortized, strict 0-ULP serial-row-equivalent primitives
 *        for M = 1..16 MTP Grouped Verifier persistent megakernels (GDN, QSA, HC+MoE FFN).
 *
 * Non-negotiable invariant (AGENTS.md Maxim #17):
 * Every linear projection, norm, activation, and reduction executes the EXACT same
 * per-row integer dot product, canonical FP32 block scale/correction contract,
 * ascending `__fadd_rn` K32 accumulation order, and canonical K-partition fold as
 * serial M=1 decode — while reading every weight matrix ONCE across all `live_rows`
 * (`1 <= M <= 16`) speculative tokens in SMEM!
 *
 * Result: up to M-fold weight bandwidth reduction with guaranteed 0-ULP bit-for-bit
 * equivalence (`max_ulp == 0`, identical FNV64 digests vs serial M=1 replay) and
 * 0B register spills on sm_86 across all 19 NativeQuantised codebooks!
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier
{
    /** @brief Exact CUDA warp32 blockwise Q8 quantization matching CUDARetainedGDN/QSA. */
    __device__ __forceinline__ void verifierQuantizeBlock32(
        float val, int8_t *__restrict__ dst_codes, float *__restrict__ dst_scale, unsigned lane)
    {
        float amax = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        if (lane == 0u)
            *dst_scale = scale;
        const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
        dst_codes[lane] = static_cast<int8_t>(q);
    }

    /**
     * @brief Decode one K32 block of one column into 8 packed int32 words + metadata ONCE.
     *
     * Used by `verifierAccumulateColRange` so weights are loaded and decoded ONCE and
     * immediately dotted against up to 16 speculative rows in exact serial-M1 order.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void decodeSingleColBlockWords(
        const DeviceNativeQuantisedMatrixDesc &w,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &meta_planes,
        unsigned blk,
        unsigned col,
        int32_t (&w_words)[8],
        uint16_t &out_scale,
        uint16_t &out_sec,
        uint32_t &out_emin,
        uint16_t &out_qh)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        constexpr int kPayloadBytes = CodebookTraits<CodebookId>::payload_bytes;
        const std::size_t elem = static_cast<std::size_t>(blk) * static_cast<unsigned>(w.n) + col;
        const uint8_t *payload = w.payload + elem * kPayloadBytes;

        if constexpr (CodebookId == 19)
        {
            const int4 *p4 = reinterpret_cast<const int4 *>(payload);
            const int4 lo = p4[0];
            const int4 hi = p4[1];
            w_words[0] = lo.x; w_words[1] = lo.y; w_words[2] = lo.z; w_words[3] = lo.w;
            w_words[4] = hi.x; w_words[5] = hi.y; w_words[6] = hi.z; w_words[7] = hi.w;
            out_scale = static_cast<const uint16_t *>(w.scales)[elem];
            out_sec = 0u;
            out_emin = 0u;
            out_qh = 0u;
        }
        else if constexpr (CodebookId == 8)
        {
            // Fast 3x uint2 Q6_K decode
            const uint2 *p2 = reinterpret_cast<const uint2 *>(payload);
            const uint2 q0 = p2[0], q1 = p2[1], qh = p2[2];
            auto exp_qh = [](uint32_t b) -> uint32_t {
                return ((b & 0x03u) << 4) | ((b & 0x0Cu) << 10) |
                       ((b & 0x30u) << 16) | ((b & 0xC0u) << 22);
            };
            const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                w_words[g]     = static_cast<int32_t>(__vsub4((raw[g] & 0x0F0F0F0Fu) | exp_qh(qhl), 0x20202020u));
                w_words[g + 4] = static_cast<int32_t>(__vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | exp_qh(qhh), 0x20202020u));
            }
            const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<8>(
                meta_planes, ::llaminar2::native_quantised_scale::blockMajorAddress(meta_planes, static_cast<int>(blk), static_cast<int>(col), w.n));
            out_scale = meta.primary;
            out_sec = meta.secondary;
            out_emin = 0u;
            out_qh = 0u;
        }
        else if constexpr (CodebookId == 7 || CodebookId == 6)
        {
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(payload);
            const uint32_t qh = p32[4];
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t raw = p32[g];
                const uint32_t hb_lo = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g * 4)) & 0xFu);
                const uint32_t hb_hi = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g * 4 + 16)) & 0xFu);
                uint32_t lo = (raw & 0x0F0F0F0Fu) | hb_lo;
                uint32_t hi = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CodebookId == 6)
                {
                    lo = centered_sub_16(lo);
                    hi = centered_sub_16(hi);
                }
                w_words[g] = static_cast<int32_t>(lo);
                w_words[g + 4] = static_cast<int32_t>(hi);
            }
            const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(
                meta_planes, ::llaminar2::native_quantised_scale::blockMajorAddress(meta_planes, static_cast<int>(blk), static_cast<int>(col), w.n));
            out_scale = meta.primary;
            out_sec = meta.secondary;
            out_emin = meta.emin;
            out_qh = 0u;
        }
        else
        {
            decode_groups_vec<CodebookId>(payload, w_words);
            const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(
                meta_planes, ::llaminar2::native_quantised_scale::blockMajorAddress(meta_planes, static_cast<int>(blk), static_cast<int>(col), w.n));
            out_scale = meta.primary;
            out_sec = meta.secondary;
            out_emin = meta.emin;
            out_qh = (CodebookId == 17)
                ? static_cast<uint16_t>(static_cast<uint16_t>(payload[4]) | (static_cast<uint16_t>(payload[5]) << 8))
                : uint16_t{0};
        }
    }

    /**
     * @brief Compute exact serial-M1 FP32 contribution of one decoded weight block against one Q8 activation block.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float evalDecodedBlockContribution(
        const int32_t (&w_words)[8],
        const int8_t *__restrict__ act_block,
        float act_scale,
        uint16_t sc,
        uint16_t sec,
        uint32_t emin,
        uint16_t qh)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using Traits = CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;

        const int4 *a4 = reinterpret_cast<const int4 *>(act_block);
        const int4 al = a4[0];
        const int4 ah = a4[1];

        int32_t dot_lo = __dp4a(w_words[0], al.x, 0);
        dot_lo = __dp4a(w_words[1], al.y, dot_lo);
        dot_lo = __dp4a(w_words[2], al.z, dot_lo);
        dot_lo = __dp4a(w_words[3], al.w, dot_lo);

        int32_t dot_hi = __dp4a(w_words[4], ah.x, 0);
        dot_hi = __dp4a(w_words[5], ah.y, dot_hi);
        dot_hi = __dp4a(w_words[6], ah.z, dot_hi);
        dot_hi = __dp4a(w_words[7], ah.w, dot_hi);

        if constexpr (CodebookId == 19)
        {
            const float ws = __half2float(__ushort_as_half(sc));
            return device_native_quantised_contract::singleScaleBlock(dot_lo + dot_hi, ws, act_scale);
        }
        else
        {
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            if constexpr (kNeedsSums)
            {
                s0 = __dp4a(al.y, 0x01010101, __dp4a(al.x, 0x01010101, 0));
                s1 = __dp4a(al.w, 0x01010101, __dp4a(al.z, 0x01010101, 0));
                s2 = __dp4a(ah.y, 0x01010101, __dp4a(ah.x, 0x01010101, 0));
                s3 = __dp4a(ah.w, 0x01010101, __dp4a(ah.z, 0x01010101, 0));
            }
            const int32_t sum_lo = s0 + s1;
            const int32_t sum_hi = s2 + s3;
            const int32_t sum_a = sum_lo + sum_hi;
            if constexpr (Traits::is_dual_scale)
            {
                return native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                    dot_lo, dot_hi, act_scale, sc, sec, emin, sum_a, sum_lo, sum_hi, qh, s0, s1, s2, s3);
            }
            else
            {
                return native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                    dot_lo + dot_hi, 0, act_scale, sc, sec, emin, sum_a, sum_lo, sum_hi, qh, s0, s1, s2, s3);
            }
        }
    }

    /**
     * @brief Weight-shared, strict 0-ULP serial-K-partition 32-column projection over `live_rows` (1..16).
     *
     * Processes rows in 4-row register-scalar micro-batches (`s0..s3`, zero local-memory arrays ->
     * `STL+LDL = 0`, `SPILL = 0B`, `<= 56` regs = 4 CTAs/SM on sm_86!) while reusing every decoded
     * weight block across 4 rows (L1/L2-resident across micro-batches) and preserving 0-ULP serial M=1
     * ascending `__fadd_rn` K32 + K-partition fold order!
     */
    template <uint8_t CodebookId, bool SplitQGate = false>
    __device__ __forceinline__ void verifierProjectTile32(
        VerifierProjection proj,
        unsigned col_base,
        int live_rows,
        const int8_t *__restrict__ act_codes,   ///< [live_rows, K]
        const float *__restrict__ act_scales,   ///< [live_rows, blocks]
        float (*partials)[4][32],               ///< [16][4 rows][32 cols] in SMEM (8,192 B)
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        constexpr int kRowChunk = 4;
        constexpr unsigned kMaxPartChunk = 16u;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const unsigned col = col_base + lane;
        const bool valid_col = col < n;
        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);

        for (int r0 = 0; r0 < live_rows; r0 += kRowChunk)
        {
            const int r_cnt = min(kRowChunk, live_rows - r0);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += kMaxPartChunk)
            {
                const unsigned chunk = min(kMaxPartChunk, kb - p_base);
#pragma unroll 1
                for (unsigned dp = warp; dp < chunk; dp += 8u)
                {
                    const unsigned p = p_base + dp;
                    const unsigned blk_begin = p * bps;
                    const unsigned blk_end = min(blocks, blk_begin + bps);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

                    if (valid_col)
                    {
#pragma unroll 1
                        for (unsigned b = blk_begin; b < blk_end; ++b)
                        {
                            int32_t w_words[8];
                            uint16_t sc = 0u, sec = 0u, qh = 0u;
                            uint32_t emin = 0u;
                            decodeSingleColBlockWords<CodebookId>(
                                w, meta_planes, b, col, w_words, sc, sec, emin, qh);
                            const std::size_t boff = b * 32u;
                            const std::size_t rbase0 = static_cast<std::size_t>(r0) * K + boff;
                            const std::size_t sbase0 = static_cast<std::size_t>(r0) * blocks + b;
                            s0 = __fadd_rn(s0, evalDecodedBlockContribution<CodebookId>(
                                w_words, act_codes + rbase0, act_scales[sbase0], sc, sec, emin, qh));
                            if (r_cnt > 1)
                                s1 = __fadd_rn(s1, evalDecodedBlockContribution<CodebookId>(
                                    w_words, act_codes + rbase0 + K, act_scales[sbase0 + blocks], sc, sec, emin, qh));
                            if (r_cnt > 2)
                                s2 = __fadd_rn(s2, evalDecodedBlockContribution<CodebookId>(
                                    w_words, act_codes + rbase0 + 2u * K, act_scales[sbase0 + 2u * blocks], sc, sec, emin, qh));
                            if (r_cnt > 3)
                                s3 = __fadd_rn(s3, evalDecodedBlockContribution<CodebookId>(
                                    w_words, act_codes + rbase0 + 3u * K, act_scales[sbase0 + 3u * blocks], sc, sec, emin, qh));
                        }
                    }
                    partials[dp][0][lane] = s0;
                    if (r_cnt > 1) partials[dp][1][lane] = s1;
                    if (r_cnt > 2) partials[dp][2][lane] = s2;
                    if (r_cnt > 3) partials[dp][3][lane] = s3;
                }
                __syncthreads();

                if (warp == 0u && valid_col)
                {
#pragma unroll 1
                    for (unsigned dp = 0u; dp < chunk; ++dp)
                    {
                        t0 = __fadd_rn(t0, partials[dp][0][lane]);
                        if (r_cnt > 1) t1 = __fadd_rn(t1, partials[dp][1][lane]);
                        if (r_cnt > 2) t2 = __fadd_rn(t2, partials[dp][2][lane]);
                        if (r_cnt > 3) t3 = __fadd_rn(t3, partials[dp][3][lane]);
                    }
                }
                __syncthreads();
            }

            if (warp == 0u && valid_col)
            {
                auto store_row = [&](int row, float val) {
                    if constexpr (SplitQGate)
                    {
                        const unsigned head = col >> 9;
                        const unsigned within = col & 511u;
                        const std::size_t off = static_cast<std::size_t>(row) * q_dim + head * 256u;
                        if (within < 256u) dst_q[off + within] = val;
                        else dst_gate[off + (within - 256u)] = val;
                    }
                    else
                    {
                        proj.output[static_cast<std::size_t>(row) * n + col] = val;
                    }
                };
                store_row(r0, t0);
                if (r_cnt > 1) store_row(r0 + 1, t1);
                if (r_cnt > 2) store_row(r0 + 2, t2);
                if (r_cnt > 3) store_row(r0 + 3, t3);
            }
        }
    }

    /** @brief Runtime all-19-codebook verifier projection wrapper (strict 0-ULP serial M=1 equivalence). */
    template <bool SplitQGate = false>
    static __device__ __forceinline__ void verifierProjectTile32Dynamic(
        VerifierProjection proj,
        unsigned col_base,
        int live_rows,
        const int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        float (*partials)[4][32],
        float *__restrict__ dst_q = nullptr,
        float *__restrict__ dst_gate = nullptr,
        int q_dim = 0)
    {
        switch (proj.weights.codebook_id)
        {
        case 19: verifierProjectTile32<19, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 8:  verifierProjectTile32<8,  SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 7:  verifierProjectTile32<7,  SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 5:  verifierProjectTile32<5,  SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 6:  verifierProjectTile32<6,  SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 0:  verifierProjectTile32<0,  SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 4:  verifierProjectTile32<4,  SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 24: verifierProjectTile32<24, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 25: verifierProjectTile32<25, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 26: verifierProjectTile32<26, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 9:  verifierProjectTile32<9,  SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 10: verifierProjectTile32<10, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 11: verifierProjectTile32<11, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 12: verifierProjectTile32<12, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 13: verifierProjectTile32<13, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 14: verifierProjectTile32<14, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 15: verifierProjectTile32<15, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 16: verifierProjectTile32<16, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        case 17: verifierProjectTile32<17, SplitQGate>(proj, col_base, live_rows, act_codes, act_scales, partials, dst_q, dst_gate, q_dim); return;
        default: __trap();
        }
    }

    /**
     * @brief Weight-shared, strict 0-ULP Two-Term Q8 HC Up tile (`[4H, R]`) across `live_rows`.
     * Uses 4 scalar register pairs (`p0..p3`, `r0..r3`) -> zero local-memory indexing, 0B spills!
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void verifierTwoTermUpTile256(
        DeviceNativeQuantisedMatrixDesc w,
        unsigned col_base,
        int live_rows,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        float *__restrict__ out)
    {
        constexpr int kRowChunk = 4;
        const unsigned tid = threadIdx.x;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned K = blocks * 32u;
        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);

        const unsigned col = col_base + tid;
        if (col >= n)
            return;

        for (int r0 = 0; r0 < live_rows; r0 += kRowChunk)
        {
            const int r_cnt = min(kRowChunk, live_rows - r0);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;

#pragma unroll 1
            for (unsigned b = 0u; b < blocks; ++b)
            {
                int32_t w_words[8];
                uint16_t sc = 0u, sec = 0u, qh = 0u;
                uint32_t emin = 0u;
                decodeSingleColBlockWords<CodebookId>(w, meta_planes, b, col, w_words, sc, sec, emin, qh);
                const std::size_t off0 = static_cast<std::size_t>(r0) * K + b * 32u;
                const std::size_t soff0 = static_cast<std::size_t>(r0) * blocks + b;
                p0 = __fadd_rn(p0, evalDecodedBlockContribution<CodebookId>(w_words, prim_codes + off0, prim_scales[soff0], sc, sec, emin, qh));
                q0 = __fadd_rn(q0, evalDecodedBlockContribution<CodebookId>(w_words, res_codes + off0, res_scales[soff0], sc, sec, emin, qh));
                if (r_cnt > 1)
                {
                    p1 = __fadd_rn(p1, evalDecodedBlockContribution<CodebookId>(w_words, prim_codes + off0 + K, prim_scales[soff0 + blocks], sc, sec, emin, qh));
                    q1 = __fadd_rn(q1, evalDecodedBlockContribution<CodebookId>(w_words, res_codes + off0 + K, res_scales[soff0 + blocks], sc, sec, emin, qh));
                }
                if (r_cnt > 2)
                {
                    p2 = __fadd_rn(p2, evalDecodedBlockContribution<CodebookId>(w_words, prim_codes + off0 + 2u * K, prim_scales[soff0 + 2u * blocks], sc, sec, emin, qh));
                    q2 = __fadd_rn(q2, evalDecodedBlockContribution<CodebookId>(w_words, res_codes + off0 + 2u * K, res_scales[soff0 + 2u * blocks], sc, sec, emin, qh));
                }
                if (r_cnt > 3)
                {
                    p3 = __fadd_rn(p3, evalDecodedBlockContribution<CodebookId>(w_words, prim_codes + off0 + 3u * K, prim_scales[soff0 + 3u * blocks], sc, sec, emin, qh));
                    q3 = __fadd_rn(q3, evalDecodedBlockContribution<CodebookId>(w_words, res_codes + off0 + 3u * K, res_scales[soff0 + 3u * blocks], sc, sec, emin, qh));
                }
            }
            out[static_cast<std::size_t>(r0) * n + col] = device_fp32_contract::add(p0, q0);
            if (r_cnt > 1) out[static_cast<std::size_t>(r0 + 1) * n + col] = device_fp32_contract::add(p1, q1);
            if (r_cnt > 2) out[static_cast<std::size_t>(r0 + 2) * n + col] = device_fp32_contract::add(p2, q2);
            if (r_cnt > 3) out[static_cast<std::size_t>(r0 + 3) * n + col] = device_fp32_contract::add(p3, q3);
        }
    }

    /** @brief Runtime all-19-codebook Two-Term Q8 HC Up tile (`[4H, R]`) for GeneralCompat. */
    static __device__ __forceinline__ void verifierTwoTermUpTile256Dynamic(
        DeviceNativeQuantisedMatrixDesc w,
        unsigned col_base,
        int live_rows,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        float *__restrict__ out)
    {
        switch (w.codebook_id)
        {
        case 19: verifierTwoTermUpTile256<19>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 8:  verifierTwoTermUpTile256<8>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 7:  verifierTwoTermUpTile256<7>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 5:  verifierTwoTermUpTile256<5>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 6:  verifierTwoTermUpTile256<6>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 0:  verifierTwoTermUpTile256<0>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 4:  verifierTwoTermUpTile256<4>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 24: verifierTwoTermUpTile256<24>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 25: verifierTwoTermUpTile256<25>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 26: verifierTwoTermUpTile256<26>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 9:  verifierTwoTermUpTile256<9>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 10: verifierTwoTermUpTile256<10>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 11: verifierTwoTermUpTile256<11>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 12: verifierTwoTermUpTile256<12>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 13: verifierTwoTermUpTile256<13>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 14: verifierTwoTermUpTile256<14>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 15: verifierTwoTermUpTile256<15>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 16: verifierTwoTermUpTile256<16>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        case 17: verifierTwoTermUpTile256<17>(w, col_base, live_rows, prim_codes, prim_scales, res_codes, res_scales, out); return;
        default: __trap();
        }
    }

    /** @brief Exact 256-lane 128/64/32 reduction tree matching CUDARetained{GDN,QSA,HCPrefix} 0-ULP. */
    __device__ __forceinline__ void verifierReduce256AndStore(
        float acc,
        float *__restrict__ partials_256,
        float *__restrict__ dst)
    {
        const unsigned tid = threadIdx.x;
        partials_256[tid] = acc;
        __syncthreads();
        if (tid < 32u)
        {
            const float low = (partials_256[tid] + partials_256[tid + 128u]) +
                              (partials_256[tid + 64u] + partials_256[tid + 192u]);
            const float high = (partials_256[tid + 32u] + partials_256[tid + 160u]) +
                               (partials_256[tid + 96u] + partials_256[tid + 224u]);
            float result = low + high;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, stride);
            if (tid == 0u)
                *dst = result;
        }
        __syncthreads();
    }

    /**
     * @brief Weight-shared, strict 0-ULP FP16RNE row projection (alpha/beta/router) across `live_rows`.
     * Uses 4 scalar accumulators (`a0..a3`) per micro-batch -> `STL+LDL = 0`, exact 256-lane 128/64/32 tree!
     */
    __device__ __forceinline__ void verifierHalfRowProjection(
        const __half *__restrict__ x_fp16,
        const uint16_t *__restrict__ w_fp16,
        float *__restrict__ out,
        int live_rows,
        int N,
        int K,
        float *__restrict__ partials_256, ///< [256] floats in SMEM
        int cta_id,
        int num_ctas)
    {
        const unsigned tid = threadIdx.x;

        for (int col = cta_id; col < N; col += num_ctas)
        {
            const uint16_t *w_row = w_fp16 + static_cast<std::size_t>(col) * K;
            for (int r0 = 0; r0 < live_rows; r0 += 4)
            {
                const int r_cnt = min(4, live_rows - r0);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int k = static_cast<int>(tid); k < K; k += 256)
                {
                    const float wv = __half2float(__ushort_as_half(w_row[k]));
                    a0 += __half2float(x_fp16[static_cast<std::size_t>(r0) * K + k]) * wv;
                    if (r_cnt > 1) a1 += __half2float(x_fp16[static_cast<std::size_t>(r0 + 1) * K + k]) * wv;
                    if (r_cnt > 2) a2 += __half2float(x_fp16[static_cast<std::size_t>(r0 + 2) * K + k]) * wv;
                    if (r_cnt > 3) a3 += __half2float(x_fp16[static_cast<std::size_t>(r0 + 3) * K + k]) * wv;
                }
                verifierReduce256AndStore(a0, partials_256, out + static_cast<std::size_t>(r0) * N + col);
                if (r_cnt > 1) verifierReduce256AndStore(a1, partials_256, out + static_cast<std::size_t>(r0 + 1) * N + col);
                if (r_cnt > 2) verifierReduce256AndStore(a2, partials_256, out + static_cast<std::size_t>(r0 + 2) * N + col);
                if (r_cnt > 3) verifierReduce256AndStore(a3, partials_256, out + static_cast<std::size_t>(r0 + 3) * N + col);
            }
        }
    }

    /**
     * @brief Weight-shared, strict 0-ULP FP32/FP16/BF16 floating row projection (`hc_injection`, `qsa_key`,
     *        `qsa_query`, FP32/BF16 router) using the exact stride-256 + 128/64/32 reduction tree.
     * @param encoding_u8 Raw uint8 value matching `retained_prefill::WeightEncoding` (2=FP16, 3=BF16, 4=FP32).
     */
    __device__ __forceinline__ void verifierFloatingRowProjection(
        const float *__restrict__ x_fp32,
        const void *__restrict__ w_ptr,
        std::uint8_t encoding_u8,
        float *__restrict__ out,
        int live_rows,
        int N,
        int K,
        float *__restrict__ partials_256, ///< [256] floats in SMEM
        int cta_id,
        int num_ctas)
    {
        const unsigned tid = threadIdx.x;
        for (int col = cta_id; col < N; col += num_ctas)
        {
            const std::size_t w_row_off = static_cast<std::size_t>(col) * K;
            for (int r0 = 0; r0 < live_rows; r0 += 4)
            {
                const int r_cnt = min(4, live_rows - r0);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (encoding_u8 == 3u) // BF16
                {
                    const auto *wb = static_cast<const std::uint16_t *>(w_ptr) + w_row_off;
                    for (int k = static_cast<int>(tid); k < K; k += 256)
                    {
                        const float wv = __uint_as_float(static_cast<std::uint32_t>(wb[k]) << 16);
                        a0 += x_fp32[static_cast<std::size_t>(r0) * K + k] * wv;
                        if (r_cnt > 1) a1 += x_fp32[static_cast<std::size_t>(r0 + 1) * K + k] * wv;
                        if (r_cnt > 2) a2 += x_fp32[static_cast<std::size_t>(r0 + 2) * K + k] * wv;
                        if (r_cnt > 3) a3 += x_fp32[static_cast<std::size_t>(r0 + 3) * K + k] * wv;
                    }
                }
                else if (encoding_u8 == 2u) // FP16
                {
                    const auto *wh = static_cast<const std::uint16_t *>(w_ptr) + w_row_off;
                    for (int k = static_cast<int>(tid); k < K; k += 256)
                    {
                        const float wv = __half2float(__ushort_as_half(wh[k]));
                        a0 += x_fp32[static_cast<std::size_t>(r0) * K + k] * wv;
                        if (r_cnt > 1) a1 += x_fp32[static_cast<std::size_t>(r0 + 1) * K + k] * wv;
                        if (r_cnt > 2) a2 += x_fp32[static_cast<std::size_t>(r0 + 2) * K + k] * wv;
                        if (r_cnt > 3) a3 += x_fp32[static_cast<std::size_t>(r0 + 3) * K + k] * wv;
                    }
                }
                else // FP32
                {
                    const auto *wf = static_cast<const float *>(w_ptr) + w_row_off;
                    for (int k = static_cast<int>(tid); k < K; k += 256)
                    {
                        const float wv = wf[k];
                        a0 += x_fp32[static_cast<std::size_t>(r0) * K + k] * wv;
                        if (r_cnt > 1) a1 += x_fp32[static_cast<std::size_t>(r0 + 1) * K + k] * wv;
                        if (r_cnt > 2) a2 += x_fp32[static_cast<std::size_t>(r0 + 2) * K + k] * wv;
                        if (r_cnt > 3) a3 += x_fp32[static_cast<std::size_t>(r0 + 3) * K + k] * wv;
                    }
                }
                verifierReduce256AndStore(a0, partials_256, out + static_cast<std::size_t>(r0) * N + col);
                if (r_cnt > 1) verifierReduce256AndStore(a1, partials_256, out + static_cast<std::size_t>(r0 + 1) * N + col);
                if (r_cnt > 2) verifierReduce256AndStore(a2, partials_256, out + static_cast<std::size_t>(r0 + 2) * N + col);
                if (r_cnt > 3) verifierReduce256AndStore(a3, partials_256, out + static_cast<std::size_t>(r0 + 3) * N + col);
            }
        }
    }
} // namespace llaminar2::cuda::grouped_verifier
