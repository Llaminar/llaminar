/**
 * @file CUDAGroupedVerifierHCFFN.cuh
 * @brief Persistent cooperative per-layer CUDA M = 1..16 MTP Grouped Verifier HC+MoE FFN megakernel.
 *
 * Covers BOTH the 48-layer `main_verifier` AND the `1L` `mtp_decode_sidecar`/`chained`
 * FFN stage in ONE resident cooperative CUDA launch across arbitrary live speculative rows
 * (`1 <= live_rows <= 16`) with strict 0-ULP serial-row byte equivalence (`384/384 ord == mtp`)!
 *
 * Key sm_86 economy:
 * - Dense HC Down, HC Up (Two-Term Q8), Router, and Shared Expert weights are read ONCE
 *   across micro-batches of all `live_rows` tokens (`4-16x` weight traffic reduction).
 * - Routed MoE tokens across all `live_rows * top_k` selections are compacted by expert ID so
 *   every expert selected by multiple speculative tokens loads its Gate/Up/Down weights ONCE
 *   across all tokens that selected it, while executing exact serial-M1 ascending K32 `__fadd_rn`
 *   reductions (zero MMA rounding divergence -> guaranteed 0-ULP bit identity!).
 * - Supports heterogeneous `gate_cb != up_cb` (e.g. UD-IQ1_S L18 IQ2_S/IQ2_XXS + Q2_0) natively.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_hc_ffn
{
    namespace detail
    {
        union VerifierHCFFNShared
        {
            float norm_256[256];
            float partials[16][4][32]; // 8,192 B (16 K-partitions x 4 rows x 32 cols)
            struct
            {
                float top_val[16];
                int32_t top_idx[16];
                float warp_max[8];
                int32_t warp_idx[8];
            } router;
        };
        static_assert(sizeof(VerifierHCFFNShared) <= 12288u);

        /**
         * @brief Exact 0-ULP weight-shared expert Gate/Up or Down over an expert's compact list of token rows.
         *
         * Loads each weight column block ONCE across up to 4 rows in the active expert's bucket
         * (`packed_src[start_row .. start_row+cnt-1]`), computing exact ascending serial-M1 K-partition
         * reductions (`0-ULP` bit-exact to serial decode!).
         */
        template <uint8_t CodebookId>
        static __device__ __forceinline__ void verifierExpertColTile32(
            DeviceNativeQuantisedMatrixDesc w,
            unsigned col_base,
            int cnt,
            int kb,
            const std::int32_t *__restrict__ packed_rows, ///< null => sequential [0..cnt)
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            int act_stride_k,
            int act_stride_blocks,
            float *__restrict__ dst_out,
            int dst_stride_n,
            bool scatter_route_partials,
            int top_k,
            float (*partials)[4][32])
        {
            constexpr unsigned kMaxPartChunk = 16u;
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned bps = (blocks + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb);
            const unsigned col = col_base + lane;
            const bool valid_col = col < n;
            const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);

            for (int r0 = 0; r0 < cnt; r0 += 4)
            {
                const int r_cnt = min(4, cnt - r0);
                const bool gather_input = (packed_rows != nullptr) && !scatter_route_partials;
                const int src0 = gather_input ? (packed_rows[r0] >> 8) : r0;
                const int src1 = (r_cnt > 1) ? (gather_input ? (packed_rows[r0 + 1] >> 8) : (r0 + 1)) : 0;
                const int src2 = (r_cnt > 2) ? (gather_input ? (packed_rows[r0 + 2] >> 8) : (r0 + 2)) : 0;
                const int src3 = (r_cnt > 3) ? (gather_input ? (packed_rows[r0 + 3] >> 8) : (r0 + 3)) : 0;

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < static_cast<unsigned>(kb); p_base += kMaxPartChunk)
                {
                    const unsigned chunk = min(kMaxPartChunk, static_cast<unsigned>(kb) - p_base);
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
                                grouped_verifier::decodeSingleColBlockWords<CodebookId>(
                                    w, meta_planes, b, col, w_words, sc, sec, emin, qh);
                                s0 = __fadd_rn(s0, grouped_verifier::evalDecodedBlockContribution<CodebookId>(
                                    w_words, act_codes + static_cast<std::size_t>(src0) * act_stride_k + b * 32u,
                                    act_scales[static_cast<std::size_t>(src0) * act_stride_blocks + b], sc, sec, emin, qh));
                                if (r_cnt > 1)
                                    s1 = __fadd_rn(s1, grouped_verifier::evalDecodedBlockContribution<CodebookId>(
                                        w_words, act_codes + static_cast<std::size_t>(src1) * act_stride_k + b * 32u,
                                        act_scales[static_cast<std::size_t>(src1) * act_stride_blocks + b], sc, sec, emin, qh));
                                if (r_cnt > 2)
                                    s2 = __fadd_rn(s2, grouped_verifier::evalDecodedBlockContribution<CodebookId>(
                                        w_words, act_codes + static_cast<std::size_t>(src2) * act_stride_k + b * 32u,
                                        act_scales[static_cast<std::size_t>(src2) * act_stride_blocks + b], sc, sec, emin, qh));
                                if (r_cnt > 3)
                                    s3 = __fadd_rn(s3, grouped_verifier::evalDecodedBlockContribution<CodebookId>(
                                        w_words, act_codes + static_cast<std::size_t>(src3) * act_stride_k + b * 32u,
                                        act_scales[static_cast<std::size_t>(src3) * act_stride_blocks + b], sc, sec, emin, qh));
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
                    auto write_out = [&](int idx_in_e, float val) {
                        if (scatter_route_partials)
                        {
                            const int32_t pk = packed_rows[idx_in_e];
                            const int row = pk >> 8;
                            const int slot = pk & 0xFF;
                            dst_out[(static_cast<std::size_t>(row) * top_k + slot) * dst_stride_n + col] = val;
                        }
                        else
                        {
                            dst_out[static_cast<std::size_t>(idx_in_e) * dst_stride_n + col] = val;
                        }
                    };
                    write_out(r0, t0);
                    if (r_cnt > 1) write_out(r0 + 1, t1);
                    if (r_cnt > 2) write_out(r0 + 2, t2);
                    if (r_cnt > 3) write_out(r0 + 3, t3);
                }
            }
        }

        /** @brief Shard-specialized verifier expert projection dispatch (narrow compile-time codebook sets, 0B spills). */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void dispatchVerifierExpertTile32(
            DeviceNativeQuantisedMatrixDesc w,
            unsigned col_base,
            int cnt,
            int kb,
            const std::int32_t *__restrict__ packed_rows,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            int act_stride_k,
            int act_stride_blocks,
            float *__restrict__ dst_out,
            int dst_stride_n,
            bool scatter_route_partials,
            int top_k,
            float (*partials)[4][32])
        {
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
            {
                if (w.codebook_id == 5u)      verifierExpertColTile32<5>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 7u) verifierExpertColTile32<7>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                          verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                if (w.codebook_id == 7u)      verifierExpertColTile32<7>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                          verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
            {
                if (w.codebook_id == 12u)     verifierExpertColTile32<12>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 6u) verifierExpertColTile32<6>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 4u) verifierExpertColTile32<4>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u) verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                          verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                if (w.codebook_id == 24u)     verifierExpertColTile32<24>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 6u) verifierExpertColTile32<6>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 4u) verifierExpertColTile32<4>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u) verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                          verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
            {
                if (w.codebook_id == 13u)      verifierExpertColTile32<13>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 26u) verifierExpertColTile32<26>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 4u)  verifierExpertColTile32<4>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u)  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                if (w.codebook_id == 8u)       verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 7u)  verifierExpertColTile32<7>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 5u)  verifierExpertColTile32<5>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (w.codebook_id == 13u)      verifierExpertColTile32<13>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 6u)  verifierExpertColTile32<6>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 12u) verifierExpertColTile32<12>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 26u) verifierExpertColTile32<26>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 4u)  verifierExpertColTile32<4>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u)  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if (w.codebook_id == 15u)      verifierExpertColTile32<15>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 14u) verifierExpertColTile32<14>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 13u) verifierExpertColTile32<13>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 26u) verifierExpertColTile32<26>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 4u)  verifierExpertColTile32<4>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u)  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (w.codebook_id == 0u)       verifierExpertColTile32<0>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 5u)  verifierExpertColTile32<5>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 6u)  verifierExpertColTile32<6>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 7u)  verifierExpertColTile32<7>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u)  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                if (w.codebook_id == 24u)      verifierExpertColTile32<24>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 25u) verifierExpertColTile32<25>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 26u) verifierExpertColTile32<26>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u)  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB1)
            {
                if (w.codebook_id == 9u)       verifierExpertColTile32<9>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 11u) verifierExpertColTile32<11>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 12u) verifierExpertColTile32<12>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u)  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB2)
            {
                if (w.codebook_id == 13u)      verifierExpertColTile32<13>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 14u) verifierExpertColTile32<14>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 15u) verifierExpertColTile32<15>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u)  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
            {
                if (w.codebook_id == 10u)      verifierExpertColTile32<10>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 16u) verifierExpertColTile32<16>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 17u) verifierExpertColTile32<17>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else if (w.codebook_id == 8u)  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
                else                           verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials);
            }
            else
            {
                switch (w.codebook_id)
                {
                case 19: verifierExpertColTile32<19>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 8:  verifierExpertColTile32<8>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 7:  verifierExpertColTile32<7>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 5:  verifierExpertColTile32<5>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 6:  verifierExpertColTile32<6>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 0:  verifierExpertColTile32<0>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 4:  verifierExpertColTile32<4>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 24: verifierExpertColTile32<24>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 25: verifierExpertColTile32<25>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 26: verifierExpertColTile32<26>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 9:  verifierExpertColTile32<9>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 10: verifierExpertColTile32<10>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 11: verifierExpertColTile32<11>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 12: verifierExpertColTile32<12>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 13: verifierExpertColTile32<13>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 14: verifierExpertColTile32<14>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 15: verifierExpertColTile32<15>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 16: verifierExpertColTile32<16>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                case 17: verifierExpertColTile32<17>(w, col_base, cnt, kb, packed_rows, act_codes, act_scales, act_stride_k, act_stride_blocks, dst_out, dst_stride_n, scatter_route_partials, top_k, partials); return;
                default: __trap();
                }
            }
        }
    } // namespace detail

    /**
     * @brief Resident cooperative sm_86 M = 1..16 MTP Grouped Verifier HC+MoE FFN megakernel.
     *
     * Strictly 0-ULP serial-row byte equivalent to M1 `CUDARetainedHCFFN`, with 1 single launch
     * per layer across both 48L `main_verifier` and `1L` `mtp_decode_sidecar`/`chained`!
     */
    template <PrefillHCFFNCodebookShard Shard>
    __global__ __launch_bounds__(256, 2)
    void cudaGroupedVerifierHCFFNKernel(const __grid_constant__ GroupedVerifierHCFFNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::VerifierHCFFNShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);

        auto sptr = [&](int idx) -> unsigned char * {
            return static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[idx];
        };

        {
            const unsigned tid = threadIdx.x;
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sptr(11));
            auto *counters      = reinterpret_cast<std::int32_t *>(sptr(14));
            for (int e = cta_id * 256 + static_cast<int>(tid); e < inv.num_experts; e += num_ctas * 256)
                expert_counts[e] = 0u;
            if (cta_id == 0 && tid < 8u)
                counters[tid] = 0;
        }

        // ---------------------------------------------------------------------
        // Phase 1: Weight-shared exact 0-ULP HC Prefix + optional FFN RMSNorm + SingleQ8 + SharedGateDot
        // ---------------------------------------------------------------------
        constexpr bool kCompat = (Shard == PrefillHCFFNCodebookShard::GeneralCompat);
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sptr(0));
            auto *norm_scales = reinterpret_cast<float *>(sptr(1));
            const PrefillMatrixOperand no_inj{};
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_256, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                norm_codes, norm_scales, nullptr, no_inj, nullptr, cta_id, num_ctas);
            grid.sync();

            if (inv.hc_injection_out != nullptr)
            {
                if (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                    inv.hc_injection.encoding == WeightEncoding::FP16 ||
                    inv.hc_injection.encoding == WeightEncoding::BF16)
                {
                    grouped_verifier::verifierFloatingRowProjection(
                        inv.hc_normalized_out, inv.hc_injection.floating_weights,
                        static_cast<std::uint8_t>(inv.hc_injection.encoding),
                        inv.hc_injection_out, live_rows, 4, inv.hidden * 4, sh.norm_256, cta_id, num_ctas);
                }
                else if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && cta_id == 0)
                {
                    if constexpr (kCompat)
                        grouped_verifier::verifierProjectTile32Dynamic(
                            inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.partials);
                    else if (inv.hc_injection_quant.weights.codebook_id == 19u)
                        grouped_verifier::verifierProjectTile32<19>(
                            inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.partials);
                    else
                        __trap();
                }
            }

            const unsigned down_tiles = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
            for (unsigned tile = static_cast<unsigned>(cta_id); tile < down_tiles; tile += static_cast<unsigned>(num_ctas))
            {
                if constexpr (kCompat)
                    grouped_verifier::verifierProjectTile32Dynamic(
                        inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.partials);
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                {
                    if (inv.hc_down.weights.codebook_id == 4u)
                        grouped_verifier::verifierProjectTile32<4>(
                            inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.partials);
                    else
                        grouped_verifier::verifierProjectTile32<19>(
                            inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.partials);
                }
                else
                    grouped_verifier::verifierProjectTile32<19>(
                        inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.partials);
            }
            grid.sync();
        }

        {
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(2));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(3));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(4));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(5));
            retained_prefill::phasePrefillHCDownSiluTwoTerm(
                live_rows, inv.low_rank, inv.hc_down.output, inv.hc_activated_down_out,
                down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            grid.sync();

            const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
            for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
            {
                if constexpr (kCompat)
                    grouped_verifier::verifierTwoTermUpTile256Dynamic(
                        inv.hc_up_weights, tile << 8, live_rows,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.hc_read_logits_out);
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                {
                    if (inv.hc_up_weights.codebook_id == 4u)
                        grouped_verifier::verifierTwoTermUpTile256<4>(
                            inv.hc_up_weights, tile << 8, live_rows,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.hc_read_logits_out);
                    else
                        grouped_verifier::verifierTwoTermUpTile256<19>(
                            inv.hc_up_weights, tile << 8, live_rows,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.hc_read_logits_out);
                }
                else
                    grouped_verifier::verifierTwoTermUpTile256<19>(
                        inv.hc_up_weights, tile << 8, live_rows,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.hc_read_logits_out);
            }
            grid.sync();
        }

        // Phase 1c + 2: HC Read + optional FFN Norm + Router + Top-K + Compact Worklist + Zero Non-Local
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            auto *ffn_codes      = reinterpret_cast<int8_t *>(sptr(6));
            auto *ffn_scales     = reinterpret_cast<float *>(sptr(7));
            auto *ffn_fp16       = reinterpret_cast<__half *>(sptr(8));
            auto *sh_gate_fac    = reinterpret_cast<float *>(sptr(9));
            auto *router_logits  = reinterpret_cast<float *>(sptr(10));
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sptr(11));
            auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sptr(12));
            auto *active_experts = reinterpret_cast<std::int32_t *>(sptr(13));
            auto *counters       = reinterpret_cast<std::int32_t *>(sptr(14));
            auto *packed_src     = counters + 8;

            const bool apply_ffn_norm = (inv.ffn_norm_gain != nullptr);
            const float *ffn_in = apply_ffn_norm ? inv.ffn_normalized_out : inv.hc_mixed_out;

            retained_prefill::phasePrefillHCReadNormQ8(
                sh.norm_256, live_rows, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                apply_ffn_norm, inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                ffn_codes, ffn_scales, nullptr, inv.shared_gate_inp, sh_gate_fac, cta_id, num_ctas,
                (inv.router_weights_fp16 != nullptr) ? ffn_fp16 : nullptr);
            grid.sync();

            if (inv.router_weights_fp16 != nullptr)
            {
                grouped_verifier::verifierHalfRowProjection(
                    ffn_fp16, inv.router_weights_fp16, router_logits, live_rows,
                    inv.num_experts, inv.hidden, sh.norm_256, cta_id, num_ctas);
            }
            else
            {
                grouped_verifier::verifierFloatingRowProjection(
                    ffn_in, inv.router_weights_alt.floating_weights,
                    static_cast<std::uint8_t>(inv.router_weights_alt.encoding),
                    router_logits, live_rows, inv.num_experts, inv.hidden, sh.norm_256, cta_id, num_ctas);
            }
            grid.sync();

            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;

            for (int r = cta_id; r < live_rows; r += num_ctas)
            {
                float *logits = router_logits + static_cast<std::size_t>(r) * inv.num_experts;
                float rmax = -INFINITY;
                for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    rmax = fmaxf(rmax, logits[e]);
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                if (lane == 0u) sh.router.warp_max[warp] = rmax;
                __syncthreads();
                float max_val = sh.router.warp_max[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                __syncthreads();

                float rsum = 0.0f;
                for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                {
                    const float p = expf(logits[e] - max_val);
                    logits[e] = p;
                    rsum += p;
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                if (lane == 0u) sh.router.warp_max[warp] = rsum;
                __syncthreads();
                float gs = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    logits[e] *= inv_sum;
                __syncthreads();

                for (int k = 0; k < inv.top_k; ++k)
                {
                    float bv = -1.0f;
                    int32_t bi = inv.num_experts;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    {
                        const float v = logits[e];
                        if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                    __syncthreads();
                    if (tid == 0u)
                    {
                        float gv = -1.0f; int32_t gi = inv.num_experts;
                        for (int w = 0; w < 8; ++w)
                        {
                            if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                            { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                        }
                        sh.router.top_val[k] = gv;
                        sh.router.top_idx[k] = gi;
                        logits[gi] = -2.0f;
                    }
                    __syncthreads();
                }

                if (static_cast<int>(tid) < inv.top_k)
                {
                    const int32_t eid = sh.router.top_idx[tid];
                    float w = sh.router.top_val[tid];
                    if (inv.norm_topk_prob)
                    {
                        float ts = 0.0f;
                        for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                        if (ts > 0.0f) w /= ts;
                    }
                    inv.routing_indices_out[static_cast<std::size_t>(r) * inv.top_k + tid] = static_cast<float>(eid);
                    inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + tid] = w;
                    if (local_mask == nullptr || local_mask[eid] != 0u)
                        atomicAdd(&expert_counts[eid], 1u);
                }
                __syncthreads();
            }
            grid.sync();

            if (cta_id == 0 && tid == 0u)
            {
                std::uint32_t running = 0u;
                int n_active = 0;
                for (int e = 0; e < inv.num_experts; ++e)
                {
                    expert_offsets[e] = running;
                    const std::uint32_t cnt = expert_counts[e];
                    if (cnt > 0u)
                    {
                        active_experts[n_active++] = e;
                        running += cnt;
                    }
                    expert_counts[e] = 0u;
                }
                expert_offsets[inv.num_experts] = running;
                counters[0] = n_active;
                for (int r = 0; r < live_rows; ++r)
                {
                    for (int slot = 0; slot < inv.top_k; ++slot)
                    {
                        const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[r * inv.top_k + slot]);
                        if (local_mask == nullptr || local_mask[eid] != 0u)
                        {
                            const std::uint32_t pos = expert_offsets[eid] + expert_counts[eid]++;
                            packed_src[pos] = (r << 8) | slot;
                        }
                    }
                }
            }
            grid.sync();

            const int total_pairs = live_rows * inv.top_k;
            for (int p = cta_id; p < total_pairs; p += num_ctas)
            {
                const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                if (local_mask != nullptr && local_mask[eid] == 0u)
                {
                    float *dst = inv.route_partials + static_cast<std::size_t>(p) * inv.hidden;
                    for (int c = static_cast<int>(tid); c < inv.hidden; c += 256)
                        dst[c] = 0.0f;
                }
            }
        }

        // Phase 3a: Weight-shared Shared Expert FFN (Gate/Up -> SwiGLU-Q8 -> Down)
        if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
        {
            const unsigned sh_gu_tiles = (static_cast<unsigned>(inv.shared_intermediate) + 31u) >> 5;
            for (unsigned t = static_cast<unsigned>(cta_id); t < sh_gu_tiles * 2u; t += static_cast<unsigned>(num_ctas))
            {
                const bool is_up = (t >= sh_gu_tiles);
                const unsigned cb = (is_up ? (t - sh_gu_tiles) : t) << 5;
                const VerifierProjection &proj = is_up ? inv.shared_up : inv.shared_gate;
                const std::size_t gu_span = max(
                    static_cast<std::size_t>(live_rows) * inv.shared_intermediate,
                    static_cast<std::size_t>(live_rows) * inv.top_k * inv.routed_intermediate);
                float *dst = reinterpret_cast<float *>(sptr(17)) + (is_up ? gu_span : 0u);
                detail::dispatchVerifierExpertTile32<Shard>(
                    proj.weights, cb, live_rows, proj.k_partitions, nullptr,
                    reinterpret_cast<int8_t *>(sptr(6)), reinterpret_cast<float *>(sptr(7)),
                    inv.hidden, inv.hidden / 32, dst, inv.shared_intermediate, false, inv.top_k, sh.partials);
            }
            grid.sync();

            {
                const unsigned warp = threadIdx.x >> 5;
                const unsigned lane = threadIdx.x & 31u;
                const int Fs = inv.shared_intermediate;
                const std::size_t gu_span = max(
                    static_cast<std::size_t>(live_rows) * Fs,
                    static_cast<std::size_t>(live_rows) * inv.top_k * inv.routed_intermediate);
                auto *gate_buf      = reinterpret_cast<float *>(sptr(17));
                auto *up_buf        = gate_buf + gu_span;
                auto *swiglu_codes  = reinterpret_cast<int8_t *>(sptr(15));
                auto *swiglu_scales = reinterpret_cast<float *>(sptr(16));
                const int sh_blocks = live_rows * (Fs / 32);
                for (int blk = cta_id * 8 + static_cast<int>(warp); blk < sh_blocks; blk += num_ctas * 8)
                {
                    const std::size_t off = static_cast<std::size_t>(blk) * 32u + lane;
                    const float gv = gate_buf[off];
                    const float y = (gv / (1.0f + expf(-gv))) * up_buf[off];
                    grouped_verifier::verifierQuantizeBlock32(
                        y, swiglu_codes + static_cast<std::size_t>(blk) * 32u, swiglu_scales + blk, lane);
                }
            }
            grid.sync();

            const unsigned sh_dn_tiles = (static_cast<unsigned>(inv.hidden) + 31u) >> 5;
            for (unsigned t = static_cast<unsigned>(cta_id); t < sh_dn_tiles; t += static_cast<unsigned>(num_ctas))
            {
                detail::dispatchVerifierExpertTile32<Shard>(
                    inv.shared_down.weights, t << 5, live_rows, inv.shared_down.k_partitions, nullptr,
                    reinterpret_cast<int8_t *>(sptr(15)), reinterpret_cast<float *>(sptr(16)),
                    inv.shared_intermediate, inv.shared_intermediate / 32,
                    inv.shared_output, inv.hidden, false, inv.top_k, sh.partials);
            }
        }
        grid.sync();

        // Phase 3b: Expert-Grouped Routed MoE Gate/Up -> SwiGLU-Q8 -> Down (100% SM saturated!)
        {
            const int total_gu_tasks = reinterpret_cast<std::int32_t *>(sptr(14))[0] * 2 * ((inv.routed_intermediate + 31) / 32);
            for (int task = cta_id; task < total_gu_tasks; task += num_ctas)
            {
                const int Fr = inv.routed_intermediate;
                const int gu_col_tiles = (Fr + 31) / 32;
                const int ct = task % gu_col_tiles;
                const int tmp = task / gu_col_tiles;
                const bool is_up = (tmp & 1) != 0;
                const int ae = tmp >> 1;
                const int32_t eid = reinterpret_cast<std::int32_t *>(sptr(13))[ae];
                const auto *e_off = reinterpret_cast<std::uint32_t *>(sptr(12));
                const std::uint32_t start = e_off[eid];
                const int cnt = static_cast<int>(e_off[eid + 1] - start);
                const auto *rt_experts = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                const DeviceNativeQuantisedMatrixDesc desc = is_up
                    ? (rt_experts ? rt_experts[eid].up   : inv.direct_up_descs[eid])
                    : (rt_experts ? rt_experts[eid].gate : inv.direct_gate_descs[eid]);
                const std::size_t gu_span = max(
                    static_cast<std::size_t>(live_rows) * inv.shared_intermediate,
                    static_cast<std::size_t>(live_rows) * inv.top_k * Fr);
                float *dst = reinterpret_cast<float *>(sptr(17)) + (is_up ? gu_span : 0u) + static_cast<std::size_t>(start) * Fr;
                detail::dispatchVerifierExpertTile32<Shard>(
                    desc, static_cast<unsigned>(ct * 32), cnt, inv.routed_gate_up_k_partitions,
                    reinterpret_cast<std::int32_t *>(sptr(14)) + 8 + start,
                    reinterpret_cast<int8_t *>(sptr(6)), reinterpret_cast<float *>(sptr(7)),
                    inv.hidden, inv.hidden / 32, dst, Fr, false, inv.top_k, sh.partials);
            }
        }
        grid.sync();

        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const int Fr = inv.routed_intermediate;
            const std::size_t gu_span = max(
                static_cast<std::size_t>(live_rows) * inv.shared_intermediate,
                static_cast<std::size_t>(live_rows) * inv.top_k * Fr);
            auto *gate_buf      = reinterpret_cast<float *>(sptr(17));
            auto *up_buf        = gate_buf + gu_span;
            auto *swiglu_codes  = reinterpret_cast<int8_t *>(sptr(15));
            auto *swiglu_scales = reinterpret_cast<float *>(sptr(16));
            const int total_active_rows = static_cast<int>(reinterpret_cast<std::uint32_t *>(sptr(12))[inv.num_experts]);
            const int routed_sw_blocks = total_active_rows * (Fr / 32);
            for (int blk = cta_id * 8 + static_cast<int>(warp); blk < routed_sw_blocks; blk += num_ctas * 8)
            {
                const std::size_t off = static_cast<std::size_t>(blk) * 32u + lane;
                const float gv = gate_buf[off];
                const float y = (gv / (1.0f + expf(-gv))) * up_buf[off];
                grouped_verifier::verifierQuantizeBlock32(
                    y, swiglu_codes + static_cast<std::size_t>(blk) * 32u, swiglu_scales + blk, lane);
            }
        }
        grid.sync();

        {
            const int total_dn_tasks = reinterpret_cast<std::int32_t *>(sptr(14))[0] * ((inv.hidden + 31) / 32);
            for (int task = cta_id; task < total_dn_tasks; task += num_ctas)
            {
                const int Fr = inv.routed_intermediate;
                const int dn_col_tiles = (inv.hidden + 31) / 32;
                const int ae = task / dn_col_tiles;
                const int ct = task - ae * dn_col_tiles;
                const int32_t eid = reinterpret_cast<std::int32_t *>(sptr(13))[ae];
                const auto *e_off = reinterpret_cast<std::uint32_t *>(sptr(12));
                const std::uint32_t start = e_off[eid];
                const int cnt = static_cast<int>(e_off[eid + 1] - start);
                const auto *rt_experts = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                const DeviceNativeQuantisedMatrixDesc d_desc = rt_experts ? rt_experts[eid].down : inv.direct_down_descs[eid];
                detail::dispatchVerifierExpertTile32<Shard>(
                    d_desc, static_cast<unsigned>(ct * 32), cnt, inv.routed_down_k_partitions,
                    reinterpret_cast<std::int32_t *>(sptr(14)) + 8 + start,
                    reinterpret_cast<int8_t *>(sptr(15)) + static_cast<std::size_t>(start) * Fr,
                    reinterpret_cast<float *>(sptr(16))  + static_cast<std::size_t>(start) * (Fr / 32),
                    Fr, Fr / 32, inv.route_partials, inv.hidden, true, inv.top_k, sh.partials);
            }
        }
        grid.sync();

        // Phase 4: Exact deterministic RouteFold (slot 0..top_k-1) + SharedGateAdd
        {
            const unsigned tid = threadIdx.x;
            auto *sh_gate_fac = reinterpret_cast<float *>(sptr(9));
            const int total_elems = live_rows * inv.hidden;
            for (int idx = cta_id * 256 + static_cast<int>(tid); idx < total_elems; idx += num_ctas * 256)
            {
                const int r = idx / inv.hidden;
                const int col = idx - r * inv.hidden;
                float sum = 0.0f;
                for (int slot = 0; slot < inv.top_k; ++slot)
                {
                    const float w = inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + slot];
                    const float p = inv.route_partials[(static_cast<std::size_t>(r) * inv.top_k + slot) * inv.hidden + col];
                    sum = __fadd_rn(sum, __fmul_rn(w, p));
                }
                if (inv.routed_out != nullptr)
                    inv.routed_out[idx] = sum;
                if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                    sum = __fadd_rn(sum, __fmul_rn(sh_gate_fac[r], inv.shared_output[idx]));
                inv.combined_out[idx] = sum;
            }
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn
