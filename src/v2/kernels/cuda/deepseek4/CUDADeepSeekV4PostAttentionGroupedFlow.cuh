/** @file CUDADeepSeekV4PostAttentionGroupedFlow.cuh
 * @brief 4-CTA/SM grouped unique-expert post-attention megakernel for 4..32 decode rows.
 *
 * Keeps the strict two-megakernel-per-layer architecture (one single persistent launch per layer)
 * while eliminating the scaling walls of per-row RowsFlow:
 *   1. Compact shared memory (<= 56 KB) and <= 64 regs/thread so Hopper runs 4 resident CTAs/SM
 *      (528 blocks on H100 vs 396).
 *   2. Dedicated idle block (G - 1) deduplicates all (row, rank) routes across 256 experts into
 *      unique-expert chunks of up to 4 rows (R=1..4), cutting HBM3 expert reads by ~60% at 24 rows.
 *   3. Warp-K-outer Gate+Up (4 warps Gate + 4 warps Up = 128 cols/block, UNROLL=4 4x int4 ILP,
 *      zero mid-loop barriers, one barrier for SwiGLU handoff) and warp-K-outer Down (256 cols/block,
 *      UNROLL=4 4x int4 ILP) with exact fixed-order accumulation for bitwise equivalence to serial decode.
 */
#pragma once
#include <cstdio>
#include "CUDADeepSeekV4PostAttentionRowsFlow.cuh"

namespace llaminar2::deepseek4::cuda
{
/** @brief Device-resident group plan and L2-resident Down route partials shared serially across layers. */
struct WideGroupScratch
{
    static constexpr unsigned kMaxRows = decode_flow::kMaxWideBodyRows;
    static constexpr unsigned kRoutes = decode_flow::PostAttentionSchedule::kRoutes;
    static constexpr unsigned kMaxPairs = kMaxRows * kRoutes; // 384
    static constexpr unsigned kMaxChunks = kMaxPairs;
    static constexpr unsigned kChunkRows = 8u;
    unsigned numUnique;
    unsigned numChunks;
    unsigned chunkExpert[kMaxChunks];
    unsigned chunkCount[kMaxChunks];
    unsigned chunkPairs[kMaxChunks][kChunkRows];
    unsigned chunkGuDone[kMaxChunks];
    unsigned long long uniquePayload[kMaxPairs][3];
    unsigned long long uniqueExponent[kMaxPairs][3];
    alignas(16) float downRoutes[kMaxRows][kRoutes][4096];
};
static_assert(offsetof(WideGroupScratch, downRoutes) <= 49152u, "WideGroupScratch header must fit groupedScratchBytes() overhead");

namespace
{
    namespace post_attention_grouped
    {
        using namespace post_attention_flow;
        using Rows = decode_flow::PostAttentionRowsSchedule;
        constexpr unsigned kGroupedResidents = 4u;
        constexpr unsigned kGroupedMaxGrid = 528u;
        constexpr unsigned kGroupedSharedBytes = decode_flow::kGroupedPostSharedBytes; // 54 KB dynamic SMEM: 4 * 54 KB = 216 KB <= 227 KB on H100

        /** @brief Compact 28 KB 5-row batched residual scratch (reuses 12 KB double-buffered mixer weights across up to 5 rows!). */
        struct ResidualGroupedScratch
        {
            static constexpr unsigned kMaxBatch = 5u; // 8 groups x 32 workers = 256 stripes -> up to 40 rows in 1 single wave!
            float weight[2][8][residual::kMixers][residual::kChains];
            float stream[kMaxBatch][residual::kSteps][residual::kChains];
            float hidden[16][residual::kChains];
            float fold[5][256];
            float coefficient[8];
        };

        // Event slots (0..7 are EventCount from post_attention_flow).
        constexpr unsigned SharedOut  = EventCount + 0u; ///< 256 stripes finished Shared Down.
        constexpr unsigned Grouped    = EventCount + 1u; ///< Planner block finished building WideGroupScratch.
        constexpr unsigned Dealt      = EventCount + 2u; ///< Atomic counter for warp-K-outer Gate+Up jobs.
        constexpr unsigned GateUpDone = EventCount + 3u; ///< Unused legacy slot (per-chunk chunkGuDone replaces grid barrier).
        constexpr unsigned DownDealt  = EventCount + 4u; ///< Atomic counter for warp-K-outer Down jobs.
        constexpr unsigned DownDone   = EventCount + 5u; ///< All gridDim.x blocks finished Down.
        constexpr unsigned FoldDealt  = EventCount + 6u; ///< Atomic counter for Final Fold jobs.
        static_assert(FoldDealt < flow::Signals::kEvents);

        /** @brief 8-row batched FP8 WGMMA (MMA_64x64x32) activation & partial bank (21,248 B). */
        struct alignas(128) SharedActivation8
        {
            unsigned char bytes[64 * 128];
        };
        struct SharedPartials8
        {
            SharedActivation8 bank[2]; // 16,384 B (one 64x128 bank per warpgroup)
            float raw[8][16][8];       //  4,096 B (16 panels per pass)
            float factor[8][16];       //    512 B
            float partialSum[8][8];    //    256 B (carries pass-0 K=0..2047 FMA sum into pass-1)
        };

        /** @brief Compact <= 54 KB block scratch (dynamic SMEM) so 4 CTAs/SM (528 blocks) stay resident on Hopper. */
        struct GroupedScratch
        {
            union
            {
                ResidualGroupedScratch residual;
                struct
                {
                    union
                    {
                        unsigned char gateUp[8][4096 + kRowSkew];
                        unsigned char sharedDown[16][1024 + kRowSkew];
                    };
                    SharedPartials8 panel;
                } shared;
                struct
                {
                    unsigned char weights[kRowsPerRouter][8192];
                    float chains[256];
                    float gain[4096];
                    float row[WideGroupScratch::kMaxRows];
                } router;
                struct
                {
                    union
                    {
                        Team team;
                        pa::ScoredPostAttentionScratch<1024, 16, kThreads> routing;
                        rank_experts::plan_body::DescriptorTile selected;
                    };
                } rank;
                struct
                {
                    float chains[256];
                    float fold[8][256];
                } pack;
                struct
                {
                    unsigned slotExp[WideGroupScratch::kMaxPairs];
                    unsigned cnt[kExperts];
                    unsigned off[kExperts];
                    unsigned pairTmp[WideGroupScratch::kMaxPairs];
                    unsigned warpSum[8];
                    unsigned bucketCnt[WideGroupScratch::kMaxRows + 1u];
                    unsigned bucketOff[WideGroupScratch::kMaxRows + 1u];
                    unsigned lptExp[kExperts];
                    unsigned bankLo, bankHi, numUnique;
                    unsigned long long allPayload[kExperts][3];  // 6,144 B (preloaded during 0..50us before Ranked!)
                    unsigned long long allExponent[kExperts][3]; // 6,144 B
                } plan;
                struct
                {
                    unsigned input[128][2][WideGroupScratch::kChunkRows][4]; // 32,768 B (linear IMMA B, 0-way bank conflict)
                    float scale[128][WideGroupScratch::kChunkRows];          //  4,096 B
                    union
                    {
                        float part[WideGroupScratch::kChunkRows][16][32];    // 16,384 B (8 rows x 16 K-parts x 32 cols: 1 sync/matrix!)
                        float part1[2][16][32];                              //  4,096 B (c == 1 fused Gate+Up fast path)
                    };
                    float gate[WideGroupScratch::kChunkRows][32];            //  1,024 B (reduced Gate[0..31]; Up publishes straight to SwiGLU)
                } gu;
                struct
                {
                    unsigned input[32][2][WideGroupScratch::kChunkRows][4];  //  8,192 B (linear IMMA B)
                    float scale[32][WideGroupScratch::kChunkRows];           //  1,024 B
                    float part1[16][128];                                    //  8,192 B (c==1 128-col pair-split buffer)
                } dn;
            };
            unsigned ticket[4]; ///< Parked [blockIdx, tag, wave1, rows].
            unsigned job;       ///< Parked current job index.
            unsigned lastChunk; ///< Cached chunk index whose activations are resident in SMEM.
            unsigned done;      ///< Parked completed job count for one-shot release publication.
            unsigned long long tableAddr; ///< Parked table pointer (splits cross-phase live range cleanly).
        };
        static_assert(sizeof(GroupedScratch) <= kGroupedSharedBytes, "GroupedScratch must fit 4 CTAs/SM on H100");

        __device__ __forceinline__ unsigned parkedU32(const unsigned &word)
        {
            unsigned v;
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&word))) : "memory");
            return v;
        }

        __device__ __forceinline__ const PackedDecodePostArguments *parkedTable(const GroupedScratch &gs)
        {
            unsigned long long v;
            asm volatile("ld.shared.u64 %0,[%1];" : "=l"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&gs.tableAddr))) : "memory");
            return reinterpret_cast<const PackedDecodePostArguments *>(v);
        }

        /** @brief Coalesced 8-step cp.async preload (6 KB) into double-buffer slot (chunk & 1) by all 256 threads. */
        __device__ __forceinline__ void preloadMixChunk8(const float *weights, unsigned worker, unsigned chunk, ResidualGroupedScratch &s)
        {
            const unsigned step = threadIdx.x >> 5, sub = threadIdx.x & 31u, half = sub & 1u, mBase = (sub >> 1);
            const unsigned slot = chunk & 1u;
            const float *const from = weights + (chunk * 8u + step) * 256u + worker * residual::kChains + half * 4u;
            // 256 threads = 8 steps * 16 pairs * 2 halves; first 16 pairs copy mixer 0..15, first 8 pairs also copy mixer 16..23.
            held_columns::copy16(s.weight[slot][step][mBase] + half * 4u, from + std::size_t(mBase) * 16384u);
            if (mBase < 8u)
                held_columns::copy16(s.weight[slot][step][mBase + 16u] + half * 4u, from + std::size_t(mBase + 16u) * 16384u);
            held_columns::closeGroup();
        }

        /** @brief Coalesced 8-step cp.async preload of chunk 0 by upper half (t >= 128) overlapped with update(). */
        __device__ __forceinline__ void preloadMixChunk0Upper(const float *weights, unsigned worker, ResidualGroupedScratch &s)
        {
            const unsigned u = threadIdx.x - 128u, step = u >> 4, half = u & 1u, mBase = ((u >> 1) & 7u) * 3u;
            const float *const from = weights + std::size_t(mBase) * 16384u + step * 256u + worker * residual::kChains + half * 4u;
            float *const to = s.weight[0][step][mBase] + half * 4u;
#pragma unroll
            for (unsigned k = 0; k < 3u; ++k)
                held_columns::copy16(to + k * residual::kChains, from + std::size_t(k) * 16384u);
            held_columns::closeGroup();
        }

        /** @brief Compact exact residual::update for one row inside a 4-row group, optionally overlapping chunk-0 preload. */
        __device__ __forceinline__ void residualUpdateGroupedSlot(const HCWriteArgs &a, const float *weights, unsigned worker,
            unsigned slot, bool preloadChunk0, ResidualGroupedScratch &s, const residual::Arriving &block)
        {
            const unsigned t = threadIdx.x, q = t >> 3, j = t & 7u, column = 256u * q + residual::kChains * worker + j;
            float x[4], coefficient = 0.f;
            residual::Arriving::Request request;
            if (t < 20u) coefficient = t < 4u ? a.post[t] : a.comb[t - 4u];
            if (t < 128u)
            {
#pragma unroll
                for (unsigned k = 0; k < 4; ++k) x[k] = a.trunk[k * 4096u + column];
                request = block.request(column);
            }
            else if (preloadChunk0) preloadMixChunk0Upper(weights, worker, s);
            const float *const post = s.fold[0], *const comb = s.fold[0] + 4;
            if (t < 20u) s.fold[0][t] = coefficient;
            if (t < 128u)
            {
                asm volatile("bar.sync 1,128;" ::: "memory");
                const float value = block.receive(column, request);
                float y[4];
#pragma unroll
                for (unsigned k = 0; k < 4; ++k)
                {
                    y[k] = post[k] * value;
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i) y[k] = fmaf(comb[4u * i + k], x[i], y[k]);
                    s.stream[slot][16u * k + q][j] = y[k];
                }
#pragma unroll
                for (unsigned k = 0; k < 4; ++k) a.output[k * 4096u + column] = y[k];
            }
            __syncthreads();
        }

        /** @brief Up to kBatchCap-row batched double-buffered SMEM residual::mix: reads 1.57 MB mixer weights ONCE per group (0-ULP). */
        template <unsigned kBatchCap>
        __device__ __forceinline__ void residualMixGroupedBatch(const float *weights, Bank *banks, unsigned rBase, unsigned count,
            unsigned tag, unsigned worker, ResidualGroupedScratch &s)
        {
            const unsigned c = threadIdx.x >> 3, j = threadIdx.x & 7u;
            float acc[kBatchCap] = {};
            preloadMixChunk8(weights, worker, 1u, s);
#pragma unroll 1
            for (unsigned chunk = 0; chunk < 8u; ++chunk)
            {
                if (chunk + 1u < 8u) held_columns::awaitAllBut<1>();
                else held_columns::awaitAllBut<0>();
                __syncthreads();
                if (c <= residual::kNorm)
                {
                    const unsigned slot = chunk & 1u, base = chunk * 8u;
#pragma unroll 4
                    for (unsigned step = 0; step < 8u; ++step)
                    {
                        const float w = c < residual::kMixers ? s.weight[slot][step][c][j] : 0.f;
#pragma unroll
                        for (unsigned rr = 0u; rr < kBatchCap; ++rr)
                        {
                            if (rr < count)
                            {
                                const float x = s.stream[rr][base + step][j];
                                acc[rr] = fmaf(x, c < residual::kMixers ? w : x, acc[rr]);
                            }
                        }
                    }
                }
                __syncthreads();
                if (chunk + 2u < 8u) preloadMixChunk8(weights, worker, chunk + 2u, s);
            }
            if (c <= residual::kNorm)
            {
#pragma unroll
                for (unsigned rr = 0u; rr < kBatchCap; ++rr)
                    if (rr < count) flow::send(banks[rBase + rr].residual.partial[c] + residual::kChains * worker + j, tag, acc[rr]);
            }
        }

        /** @brief Compact exact residual::collapse using stream slot @p slot in ResidualGroupedScratch. */
        __device__ __forceinline__ void residualCollapseGrouped(const HCReadArgs &a, residual::Packets &packets, unsigned tag,
            unsigned worker, unsigned slot, ResidualGroupedScratch &s)
        {
            const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
            float v[5];
            flow::collect(v, tag, [&](unsigned n) { return packets.partial[n < 4u ? n : residual::kNorm] + t; });
#pragma unroll
            for (unsigned n = 0; n < 5; ++n) s.fold[n][t] = v[n];
            __syncthreads();
            if (warp < 5u)
            {
                const float sum = residual::foldRow(s.fold[warp]);
                if (!lane) s.coefficient[warp] = sum;
            }
            __syncthreads();
            if (t < 4u)
            {
                const float rs = cuda_detail::originalRMSInverse(s.coefficient[4], 16384, a.normEps);
                s.fold[0][t] = math::sigmoid(s.coefficient[t] * rs * a.scale[0] + a.base[t]) + a.hcEps;
            }
            __syncthreads();
            if (t < 128u)
            {
                const unsigned q = t >> 3, j = t & 7u;
                float z = 0.f;
#pragma unroll
                for (unsigned k = 0; k < 4; ++k) z = fmaf(s.fold[0][k], s.stream[slot][16u * k + q][j], z);
                packets.collapsed[256u * q + residual::kChains * worker + j] = s.hidden[q][j] = z;
            }
            __syncthreads();
            if (t < residual::kChains)
            {
                float sq = 0.f;
#pragma unroll
                for (unsigned q = 0; q < 16; ++q) { const float z = s.hidden[q][t]; sq = fmaf(z, z, sq); }
                packets.square[residual::kChains * worker + t] = sq;
            }
            __syncthreads();
        }

        __device__ __forceinline__ void holdSharedGateUpGrouped(const PackedDecodePostArguments &a, unsigned stripe, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x;
            const unsigned char *const gateUp = a.sharedFP8.gate.codes;
#pragma unroll
            for (unsigned row = 0; row < 8u; ++row)
                held_columns::copy16(gs.shared.gateUp[row] + t * 16u, gateUp + (std::size_t(stripe) * 8u + row) * 4096u + t * 16u);
            held_columns::closeGroup();
        }

        __device__ __forceinline__ void holdSharedDownGrouped(const PackedDecodePostArguments &a, unsigned stripe, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x;
            const unsigned char *const down = a.sharedFP8.down.codes;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
                held_columns::copy16(gs.shared.sharedDown[k * 4u + t / 64u] + t % 64u * 16u,
                    down + (std::size_t(stripe) * 16u + k * 4u + t / 64u) * 1024u + t % 64u * 16u);
            held_columns::closeGroup();
        }

        __device__ __forceinline__ void holdRouterRowsGrouped(const __nv_bfloat16 *gate, unsigned first, GroupedScratch &gs)
        {
#pragma unroll
            for (unsigned r = 0; r < kRowsPerRouter; ++r)
            {
                if (first + r < kExperts)
#pragma unroll
                    for (unsigned k = 0; k < 2; ++k)
                        held_columns::copy16(gs.router.weights[r] + (threadIdx.x + 256u * k) * 16u,
                            reinterpret_cast<const char *>(gate) + std::size_t(first + r) * 8192u + (threadIdx.x + 256u * k) * 16u);
            }
            held_columns::closeGroup();
        }

        /** @brief 4-row batched exact router scoring: reads held BF16 weights & gain ONCE per 4 rows (0 spills, 0-ULP). */
        __device__ __forceinline__ void scoreRowsGrouped4(unsigned first, Bank *banks,
            unsigned r0, unsigned stride, unsigned totalRows, unsigned tag, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
            const unsigned r1 = r0 + stride, r2 = r0 + 2u * stride, r3 = r0 + 3u * stride;
            const bool h1 = r1 < totalRows, h2 = r2 < totalRows, h3 = r3 < totalRows;
            const float inv0 = gs.router.row[r0];
            const float inv1 = h1 ? gs.router.row[r1] : 0.f;
            const float inv2 = h2 ? gs.router.row[r2] : 0.f;
            const float inv3 = h3 ? gs.router.row[r3] : 0.f;
            float s0[kRowsPerRouter] = {}, s1[kRowsPerRouter] = {}, s2[kRowsPerRouter] = {}, s3[kRowsPerRouter] = {};
#pragma unroll 4
            for (unsigned j = 0; j < 16; ++j)
            {
                const unsigned idx = t + 256u * j;
                const float g = gs.router.gain[idx];
                const float x0 = __ldg(banks[r0].residual.collapsed + idx) * inv0 * g;
                const float x1 = h1 ? (__ldg(banks[r1].residual.collapsed + idx) * inv1 * g) : 0.f;
                const float x2 = h2 ? (__ldg(banks[r2].residual.collapsed + idx) * inv2 * g) : 0.f;
                const float x3 = h3 ? (__ldg(banks[r3].residual.collapsed + idx) * inv3 * g) : 0.f;
#pragma unroll
                for (unsigned r = 0; r < kRowsPerRouter; ++r)
                {
                    const float w = __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(gs.router.weights[r])[idx]);
                    s0[r] += x0 * w;
                    s1[r] += x1 * w;
                    s2[r] += x2 * w;
                    s3[r] += x3 * w;
                }
            }
#pragma unroll
            for (unsigned r = 0; r < kRowsPerRouter; ++r)
            {
                float v0 = s0[r], v1 = s1[r], v2 = s2[r], v3 = s3[r];
#pragma unroll
                for (int d = 16; d; d >>= 1)
                {
                    v0 += __shfl_down_sync(0xffffffffu, v0, d);
                    v1 += __shfl_down_sync(0xffffffffu, v1, d);
                    v2 += __shfl_down_sync(0xffffffffu, v2, d);
                    v3 += __shfl_down_sync(0xffffffffu, v3, d);
                }
                if (!lane)
                {
                    gs.router.chains[r * 8u + warp] = v0;
                    gs.router.chains[(kRowsPerRouter + r) * 8u + warp] = v1;
                    gs.router.chains[(2u * kRowsPerRouter + r) * 8u + warp] = v2;
                    gs.router.chains[(3u * kRowsPerRouter + r) * 8u + warp] = v3;
                }
            }
            __syncthreads();
            if (t < 128u)
            {
                const unsigned slot = t >> 3, sub = t & 7u;
                const bool valid = slot < 4u * kRowsPerRouter;
                const unsigned q = slot / kRowsPerRouter, r = slot - q * kRowsPerRouter;
                float v = valid ? gs.router.chains[slot * 8u + sub] : 0.f;
                v += __shfl_down_sync(0xffffffffu, v, 4, 8);
                v += __shfl_down_sync(0xffffffffu, v, 2, 8);
                v += __shfl_down_sync(0xffffffffu, v, 1, 8);
                const unsigned rowTarget = r0 + q * stride;
                if (!sub && valid && rowTarget < totalRows && first + r < kExperts)
                    flow::send(banks[rowTarget].logit + first + r, tag, v);
            }
            __syncthreads();
        }

        __device__ __forceinline__ void packHiddenGrouped(const PackedDecodePostArguments &a, Bank &memory, const float (&gain)[4], unsigned packer)
        {
            const unsigned lane = threadIdx.x & 31u, group = packer * 8u + (threadIdx.x >> 5);
            const float *const collapsed = memory.residual.collapsed;
            float value[4];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) value[i] = collapsed[group * 128u + lane + i * 32u];
            const float sq = __shfl_sync(0xffffffffu, residual::foldRow(memory.residual.square), 0);
            const float inverse = cuda_detail::originalRMSInverse(sq, 4096, a.read.outputEps);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) value[i] = value[i] * inverse * gain[i];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                ::llaminar2::cuda::moe::publishExpertK32(value[i], a.experts.hiddenCodes + group * 128u + i * 32u, a.experts.hiddenScales + group * 4u + i, lane);
            float peak = 1e-4f;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
            {
                value[i] = __bfloat162float(__float2bfloat16_rn(value[i]));
                peak = fmaxf(peak, fabsf(value[i]));
            }
            if (__any_sync(0xffffffffu, !isfinite(value[0]) || !isfinite(value[1]) || !isfinite(value[2]) || !isfinite(value[3]))) __trap();
            for (unsigned step = 16; step != 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
            const auto bits = __float_as_uint(__fdiv_rn(peak, 448.f));
            const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
            if (!lane) memory.hiddenFactors[group] = scale;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                memory.hiddenCodes[group * 128u + lane + i * 32u] = __nv_cvt_float_to_fp8(fminf(448.f, fmaxf(-448.f, __fdiv_rn(value[i], scale))), __NV_SATFINITE, __NV_E4M3);
        }

        __device__ __forceinline__ unsigned blockExclScan256(unsigned val, unsigned (&warpSum)[8], unsigned &totalOut)
        {
            const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
            unsigned x = val;
#pragma unroll
            for (unsigned d = 1u; d < 32u; d <<= 1)
            {
                const unsigned y = __shfl_up_sync(0xffffffffu, x, d);
                if (lane >= d) x += y;
            }
            if (lane == 31u) warpSum[warp] = x;
            __syncthreads();
            if (warp == 0u)
            {
                unsigned w = lane < 8u ? warpSum[lane] : 0u;
#pragma unroll
                for (unsigned d = 1u; d < 8u; d <<= 1)
                {
                    const unsigned y = __shfl_up_sync(0xffffffffu, w, d);
                    if (lane >= d) w += y;
                }
                if (lane < 8u) warpSum[lane] = w;
            }
            __syncthreads();
            totalOut = warpSum[7];
            const unsigned prevWarp = warp ? warpSum[warp - 1u] : 0u;
            return prevWarp + x - val;
        }

        /** @brief Low-register single-matrix descriptor lookup (avoids 30-reg word[3][5] array). */
        __device__ __forceinline__ Pointers lookUpMatrixGrouped(unsigned long long bank, unsigned expert, unsigned m)
        {
            using Matrix = DeviceNativeQuantisedMatrixDesc;
            constexpr unsigned book = offsetof(Matrix, codebook_id), layout = offsetof(Matrix, metadata_layout), shape = offsetof(Matrix, n);
            const auto *const d = reinterpret_cast<const unsigned char *>(bank + std::size_t(expert) * sizeof(::DeviceMoEExpertDescriptorView)) + m * sizeof(Matrix);
            const unsigned long long w0 = issue8(d + offsetof(Matrix, payload));
            const unsigned long long w1 = issue8(d + offsetof(Matrix, scales));
            const unsigned long long w2 = issue8(d + shape);
            const unsigned long long w3 = issue8(d + book / 8u * 8u);
            const unsigned long long w4 = issue8(d + layout / 8u * 8u);
            const unsigned long long size = m == 2u ? (4096ull | (unsigned long long)(kMiddlePitch) << 32) : (kMiddlePitch | 4096ull << 32);
            const bool usable = (unsigned(w3 >> (book % 8u * 8u)) & 255u) == kMX && !(unsigned(w4 >> (layout % 8u * 8u)) & 255u) && w2 == size && !((w0 | w1) & 15u);
            return {usable ? w0 : 0ull, usable ? w1 : 0ull};
        }

        /** @brief 8-row batched Shared FFN WGMMA (MMA_64x64x32): 0-ULP bit-exact to 1-row projectHeld, 8x fewer barriers/SMEM reads, 0 spills. */
        template <unsigned K>
        __device__ __forceinline__ void projectHeldGrouped8(GroupedScratch &gs, Bank *banks)
        {
            using namespace cute;
            using E = float_e4m3_t;
            using Op = SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_RS_TN<>;
            using Layout = decltype(tile_to_shape(SM90::GMMA::Layout_K_SW128_Atom<E>{}, Shape<_64, _128>{}));
            static_assert(K == 4096 || K == 1024);
            constexpr unsigned passes = K == 4096u ? 2u : 1u;
            if (!threadIdx.x) gs.job = 0u;
            __syncthreads();
#pragma unroll 1
            for (;;)
            {
                const unsigned curPass = parkedU32(gs.job);
                if (curPass >= passes) break;
                {
                    const unsigned tid = flow::again(threadIdx.x), lane = tid & 127u, group = tid >> 7;
                    const unsigned p = K == 4096u ? (group + curPass * 2u) * 8u : 0u;
                    const unsigned rBase = parkedU32(gs.done);
                    const unsigned count = min(8u, parkedU32(gs.ticket[3]) - rBase);
                    const auto *const tbl = parkedTable(gs);
                    auto &s = gs.shared.panel;
                    auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.bank[K == 1024u ? 0u : group].bytes)), Layout{});
                    const unsigned pCol = lane >> 4, off = (lane & 15u) * 8u;
                    const unsigned stripeNow = blockIdx.x - Rows::kFirstStripe;
                    const auto w0 = post_attention_rows::waveOf(tbl[0], banks[0]);
                    const unsigned char *const exponents = (K == 4096u)
                        ? (w0.gateUpExponents + (stripeNow * 8u / 64u) * 32u)
                        : (w0.downExponents + (stripeNow * 16u / 128u) * 8u);
                    const float expScale = lane < 8u ? __uint_as_float(unsigned(exponents[p + lane]) << 23u) : 0.f;
#pragma unroll 1
                    for (unsigned r = (K == 1024u ? group : 0u); r < count; r += (K == 1024u ? 2u : 1u))
                    {
                        const auto wave = post_attention_rows::waveOf(tbl[rBase + r], banks[rBase + r]);
                        const unsigned char *codes;
                        const float *scales;
                        if constexpr (K == 4096u)
                        {
                            codes = wave.activationCodes;
                            scales = wave.activationScales;
                        }
                        else
                        {
                            const shared_fp8::SharedDownInput live(wave.gate);
                            codes = live.codes;
                            scales = live.scales;
                        }
                        const unsigned dstAddr = static_cast<unsigned>(__cvta_generic_to_shared(&b(r * 8u + pCol, off)));
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dstAddr), "l"(codes + p * 128u + lane * 8u) : "memory");
                        if (lane < 8u)
                        {
                            if constexpr (K == 1024u)
                            {
                                const float sc = scales[lane] * expScale;
                                s.factor[r][lane] = sc;
                                s.factor[r][8u + lane] = sc;
                            }
                            else s.factor[r][group * 8u + lane] = scales[p + lane] * expScale;
                        }
                    }
                    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\nfence.proxy.async.shared::cta;" ::: "memory");
                    if constexpr (K == 1024u) __syncthreads();
                    else asm volatile("bar.sync %0,128;" :: "r"(group + 1u) : "memory");
                }
                {
                    const unsigned tid = flow::again(threadIdx.x), lane = tid & 127u, group = tid >> 7;
                    const unsigned pNow = K == 4096u ? (group + parkedU32(gs.job) * 2u) * 8u : 0u;
                    const unsigned char (*rows)[K + kRowSkew];
                    if constexpr (K == 4096u) rows = gs.shared.gateUp;
                    else rows = gs.shared.sharedDown + group * 8u;
                    auto &s = gs.shared.panel;
                    auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.bank[K == 1024u ? 0u : group].bytes)), Layout{});
                    auto thr = make_tiled_mma(Op{}).get_slice(lane);
                    auto ac = thr.partition_A(make_identity_tensor(Shape<_64, _32>{}));
                    float part[32] = {};
#pragma unroll
                    for (auto &v : part) warpgroup_fence_operand(v);
#pragma unroll 1
                    for (int j = 0; j < 4; ++j)
                    {
                        unsigned w[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            auto [row, inner] = ac(i * 4);
                            const auto *line = rows[int(row) & 7] + (pNow + (unsigned(int(row)) >> 3)) * 128u + int(inner);
                            w[i] = *reinterpret_cast<const unsigned *>(line + j * 32);
                        }
                        auto fb = thr.make_fragment_B(thr.partition_B(b));
                        warpgroup_arrive();
                        Op::fma(w[0], w[1], w[2], w[3], fb(0, 0, j),
                            part[0], part[1], part[2], part[3], part[4], part[5], part[6], part[7],
                            part[8], part[9], part[10], part[11], part[12], part[13], part[14], part[15],
                            part[16], part[17], part[18], part[19], part[20], part[21], part[22], part[23],
                            part[24], part[25], part[26], part[27], part[28], part[29], part[30], part[31]);
                        warpgroup_commit_batch();
                        warpgroup_wait<0>();
                    }
#pragma unroll
                    for (auto &v : part) warpgroup_fence_operand(v);
                    auto cc = thr.partition_C(make_identity_tensor(Shape<_64, _64>{}));
                    const unsigned localBase = (flow::again(threadIdx.x) >> 7) * 8u;
                    const unsigned count = min(8u, parkedU32(gs.ticket[3]) - parkedU32(gs.done));
#pragma unroll
                    for (int i = 0; i < 32; ++i)
                    {
                        auto [row, c] = cc(i);
                        const unsigned rBatch = unsigned(int(c)) >> 3, pIn = unsigned(int(c)) & 7u;
                        if ((unsigned(int(row)) >> 3) == pIn && rBatch < count)
                            s.raw[rBatch][localBase + pIn][unsigned(int(row)) & 7u] = part[i];
                    }
                }
                if constexpr (K == 4096u)
                {
                    __syncthreads();
                    const unsigned tid = flow::again(threadIdx.x);
                    if (tid < 64u)
                    {
                        const unsigned rBase = parkedU32(gs.done);
                        const unsigned count = min(8u, parkedU32(gs.ticket[3]) - rBase);
                        const unsigned passNow = parkedU32(gs.job);
                        const unsigned rBatch = tid >> 3, cOut = tid & 7u;
                        if (rBatch < count)
                        {
                            auto &s = gs.shared.panel;
                            float sum = passNow ? s.partialSum[rBatch][cOut] : 0.f;
#pragma unroll
                            for (unsigned q = 0; q < 16u; ++q) sum = __fmaf_rn(s.raw[rBatch][q][cOut], s.factor[rBatch][q], sum);
                            if (passNow == 0u) s.partialSum[rBatch][cOut] = sum;
                            else
                            {
                                const unsigned stripeNow = blockIdx.x - Rows::kFirstStripe;
                                const auto wave = post_attention_rows::waveOf(parkedTable(gs)[rBase + rBatch], banks[rBase + rBatch]);
                                float *const dst = ((stripeNow * 8u) & 64u ? wave.up : wave.gate) + (stripeNow * 8u / 128u) * 64u + (stripeNow * 8u) % 64u;
                                dst[cOut] = __bfloat162float(__float2bfloat16_rn(sum));
                            }
                        }
                    }
                    __syncthreads();
                }
                if constexpr (passes > 1u)
                {
                    if (!threadIdx.x) gs.job = parkedU32(gs.job) + 1u;
                    __syncthreads();
                }
                else break;
            }
            if constexpr (K == 1024u)
            {
                const unsigned tid = flow::again(threadIdx.x), lane = tid & 127u, group = tid >> 7, rowBase = group * 8u;
                asm volatile("bar.sync %0,128;" :: "r"(group + 1u) : "memory");
                if (lane < 64u)
                {
                    const unsigned rBase = parkedU32(gs.done);
                    const unsigned count = min(8u, parkedU32(gs.ticket[3]) - rBase);
                    const unsigned rBatch = lane >> 3, cOut = lane & 7u;
                    if (rBatch < count)
                    {
                        auto &s = gs.shared.panel;
                        float sum = 0.f;
#pragma unroll
                        for (unsigned q = 0; q < 8u; ++q) sum = __fmaf_rn(s.raw[rBatch][rowBase + q][cOut], s.factor[rBatch][rowBase + q], sum);
                        const unsigned stripeNow = blockIdx.x - Rows::kFirstStripe;
                        parkedTable(gs)[rBase + rBatch].sharedFloating.output[stripeNow * 16u + rowBase + cOut] = __bfloat162float(__float2bfloat16_rn(sum));
                    }
                }
                __syncthreads();
            }
        }

        /** @brief Build LPT (m_e-descending) unique-expert chunks (R=1..8 rows/chunk) and look up each unique expert's MXFP4 pointers once. */
        template <class Experts>
        __device__ __forceinline__ void buildGroupPlan(const PackedDecodePostArguments *table, unsigned rows, WideGroupScratch *plan, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x;
            const unsigned S = rows * kRoutes;
            static_assert(WideGroupScratch::kMaxPairs <= 512u, "buildGroupPlan assumes S <= 512");
#pragma unroll 1
            for (unsigned idx = t; idx < S; idx += 256u)
            {
                const unsigned row = idx / kRoutes, slot = idx % kRoutes;
                const unsigned eid = static_cast<unsigned>(table[row].routes.ids[slot]);
                if (eid >= kExperts) __trap();
                gs.plan.slotExp[idx] = eid;
            }
            gs.plan.cnt[t] = 0u;
            if (t <= WideGroupScratch::kMaxRows) gs.plan.bucketCnt[t] = 0u;
            __syncthreads();
            unsigned posInExp0 = 0u, posInExp1 = 0u;
            if (t < S) posInExp0 = atomicAdd(&gs.plan.cnt[gs.plan.slotExp[t]], 1u);
            if (t + 256u < S) posInExp1 = atomicAdd(&gs.plan.cnt[gs.plan.slotExp[t + 256u]], 1u);
            __syncthreads();
            const unsigned c = gs.plan.cnt[t];
            if (c)
            {
                const unsigned clamped = c <= rows ? c : rows;
                atomicAdd(&gs.plan.bucketCnt[clamped], 1u);
            }
            unsigned totalPairs = 0u;
            const unsigned pairBase = blockExclScan256(gs.plan.cnt[t], gs.plan.warpSum, totalPairs);
            gs.plan.off[t] = pairBase;
            __syncthreads();
            if (t < S)
            {
                const unsigned row = t / kRoutes, slot = t % kRoutes;
                gs.plan.pairTmp[gs.plan.off[gs.plan.slotExp[t]] + posInExp0] = (row << 3) | slot;
            }
            if (t + 256u < S)
            {
                const unsigned idx = t + 256u;
                const unsigned row = idx / kRoutes, slot = idx % kRoutes;
                gs.plan.pairTmp[gs.plan.off[gs.plan.slotExp[idx]] + posInExp1] = (row << 3) | slot;
            }
            if (!t)
            {
                unsigned rank = 0u;
#pragma unroll 1
                for (int b = int(rows); b >= 1; --b)
                {
                    gs.plan.bucketOff[b] = rank;
                    rank += gs.plan.bucketCnt[b];
                }
                plan->numUnique = rank;
                gs.plan.numUnique = rank;
            }
            __syncthreads();
            if (const unsigned c = gs.plan.cnt[t]; c)
            {
                const unsigned clamped = c <= rows ? c : rows;
                const unsigned pos = atomicAdd(&gs.plan.bucketOff[clamped], 1u);
                gs.plan.lptExp[pos] = t;
            }
            __syncthreads();
            const unsigned numUnique = gs.plan.numUnique;
            const unsigned chunkShift = (rows <= 12u && numUnique <= 8u) ? 2u : 3u;
            const unsigned chunkCap = 1u << chunkShift;
            const unsigned lptCnt = t < numUnique ? gs.plan.cnt[gs.plan.lptExp[t]] : 0u;
            const unsigned nChunks = (lptCnt + chunkCap - 1u) >> chunkShift;
            unsigned numChunks = 0u;
            const unsigned chunkBase = blockExclScan256(nChunks, gs.plan.warpSum, numChunks);
            if (!t) plan->numChunks = numChunks;
#pragma unroll 1
            for (unsigned ci = t; ci < numChunks; ci += 256u) plan->chunkGuDone[ci] = 0u;
            if (t < numUnique)
            {
                const unsigned eid = gs.plan.lptExp[t];
                const unsigned pBase = gs.plan.off[eid];
                for (unsigned ci = 0; ci < nChunks; ++ci)
                {
                    const unsigned pIdx = pBase + ci * chunkCap;
                    const unsigned rem = lptCnt - ci * chunkCap;
                    const unsigned cnt = rem < chunkCap ? rem : chunkCap;
                    plan->chunkExpert[chunkBase + ci] = t;
                    plan->chunkCount[chunkBase + ci] = cnt;
#pragma unroll
                    for (unsigned r = 0; r < WideGroupScratch::kChunkRows; ++r)
                        plan->chunkPairs[chunkBase + ci][r] = (r < cnt) ? gs.plan.pairTmp[pIdx + r] : 0u;
                }
            }
#pragma unroll 1
            for (unsigned idx = t; idx < numUnique * 3u; idx += 256u)
            {
                const unsigned u = idx / 3u, m = idx % 3u, eid = gs.plan.lptExp[u];
                plan->uniquePayload[u][m] = gs.plan.allPayload[eid][m];
                plan->uniqueExponent[u][m] = gs.plan.allExponent[eid][m];
            }
        }

        /** @brief Low-register normalized hidden publication (2 regs instead of 32-reg x[16]/gain[16]). */
        __device__ __forceinline__ void publishHiddenGrouped(const HCReadArgs &a, const residual::Packets &packets, float (&scratch)[256])
        {
            const unsigned t = threadIdx.x;
            const float inverse = residual::inverseRMS(a, packets.square[t], scratch);
#pragma unroll 1
            for (unsigned k = 0; k < 16u; ++k)
            {
                const unsigned idx = t + 256u * k;
                a.output[idx] = __ldg(packets.collapsed + idx) * inverse * __ldg(a.gain + idx);
            }
        }

        /** @brief Release-publish @p delta completed jobs in one reduction (no return register or per-job MEMBAR.GL). */
        __device__ __forceinline__ void addReleaseN(std::uint32_t *p, unsigned delta)
        {
            asm volatile("red.release.gpu.global.add.u32 [%0],%1;" :: "l"(p), "r"(delta) : "memory");
        }

        /** @brief Streaming 128-bit weight packet load (512 B/warp in 1 LDG.E.128, evict-first for L2 activations). */
        __device__ __forceinline__ int4 loadWeightStream16(const int4 *p)
        {
            int4 v;
            asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
            return v;
        }

        /** @brief Streaming 32-bit weight word load for coalesced 128B warp reads into IMMA A fragments. */
        __device__ __forceinline__ unsigned loadWeightWordStream(const unsigned *p)
        {
            unsigned v;
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
            return v;
        }

        /** @brief Exact signed K32 INT8 Tensor-Core dot: A = 16 weight cols x 32, B = 32 x 8 rows (col-major). */
        __device__ __forceinline__ void immaM16N8K32(int (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1)
        {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
        }

        /** @brief Convert MXFP4 E8M0 exponent byte once per column for shared reuse across row pairs. */
        __device__ __forceinline__ float mxWeightScale(unsigned exponent)
        {
            return ::llaminar2::native_quantised_scale::stagedNativeScale(
                ::llaminar2::mxfp4::powerOfTwoBF16Word(static_cast<std::uint8_t>(exponent)));
        }

        /** @brief Exact canonical MXFP4 K32 block fold into FP32 accumulator (0-ULP bitwise equal to serial decode). */
        __device__ __forceinline__ float foldBlockScaled(float acc, int dot, float actScale, float weightScale)
        {
            return __fadd_rn(acc, ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot, weightScale, actScale));
        }

        /** @brief Low-register exact K32 contribution for 1 row using linear SMEM layout (8 DP4As, zero stagePacket). */
        __device__ __forceinline__ float contrib1Linear(const unsigned (&inLo)[4], const unsigned (&inHi)[4], float s0, int4 packed, unsigned exponent)
        {
            const unsigned data[4] = {unsigned(packed.x), unsigned(packed.y), unsigned(packed.z), unsigned(packed.w)};
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                unsigned wLo, wHi;
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(data[j], wLo, wHi);
                dot = __dp4a(int(inLo[j]), int(wLo), dot);
                dot = __dp4a(int(inHi[j]), int(wHi), dot);
            }
            return ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot, mxWeightScale(exponent), s0);
        }

        /** @brief Continuous 2x-MLP software-pipelined c==1 32-col Gate+Up+SwiGLU across half=0->half=1 (zero cold stalls, 0-ULP). */
        __device__ __forceinline__ void gateAndUpSwiGLU1(const WideGroupScratch *plan, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u;
            const unsigned cj0 = parkedU32(gs.job);
            const unsigned u = plan->chunkExpert[cj0 >> 5];
            const unsigned col = (cj0 & 31u) * 32u + lane;
            const Plane wG = plane(Pointers{plan->uniquePayload[u][0], plan->uniqueExponent[u][0]});
            const Plane wU = plane(Pointers{plan->uniquePayload[u][1], plan->uniqueExponent[u][1]});
            const auto stepOff = [&](unsigned s) -> std::size_t {
                return std::size_t((warp + (s >> 3) * 8u) * 8u + (s & 7u)) * kMiddlePitch + col;
            };
            std::size_t off0 = stepOff(0u);
            int4 pG = loadWeightStream16(wG.payload + off0);
            int4 pU = loadWeightStream16(wU.payload + off0);
            unsigned eG = __ldg(wG.exponent + off0);
            unsigned eU = __ldg(wU.exponent + off0);
            float psG = 0.f, psU = 0.f;
#pragma unroll 1
            for (unsigned step = 0u; step < 16u; ++step)
            {
                const unsigned half = step >> 3, h = step & 7u;
                const unsigned part = warp + half * 8u, k = part * 8u + h;
                unsigned inLo[4], inHi[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    inLo[j] = gs.gu.input[k][0][0][j];
                    inHi[j] = gs.gu.input[k][1][0][j];
                }
                const float s0 = gs.gu.scale[k][0];
                const std::size_t nextOff = (step + 1u < 16u) ? stepOff(step + 1u) : 0u;
                int4 nG = {};
                unsigned neG = 0u;
                if (step + 1u < 16u)
                {
                    nG = loadWeightStream16(wG.payload + nextOff);
                    neG = __ldg(wG.exponent + nextOff);
                }
                psG = __fadd_rn(psG, contrib1Linear(inLo, inHi, s0, pG, eG));
                pG = nG; eG = neG;
                int4 nU = {};
                unsigned neU = 0u;
                if (step + 1u < 16u)
                {
                    nU = loadWeightStream16(wU.payload + nextOff);
                    neU = __ldg(wU.exponent + nextOff);
                }
                psU = __fadd_rn(psU, contrib1Linear(inLo, inHi, s0, pU, eU));
                pU = nU; eU = neU;
                if (h == 7u)
                {
                    gs.gu.part1[0][part][lane] = psG;
                    gs.gu.part1[1][part][lane] = psU;
                    psG = 0.f;
                    psU = 0.f;
                }
            }
            __syncthreads();
            if (t < 32u)
            {
                float vG = 0.f, vU = 0.f;
#pragma unroll
                for (int part = 0; part < 16; ++part)
                {
                    vG = ::moe_accumulate_rn(vG, gs.gu.part1[0][part][t]);
                    vU = ::moe_accumulate_rn(vU, gs.gu.part1[1][part][t]);
                }
                const unsigned cj = parkedU32(gs.job);
                const unsigned pair = plan->chunkPairs[cj >> 5][0];
                const auto &ro = parkedTable(gs)[pair >> 3].experts.routed;
                const std::size_t off = std::size_t(pair & 7u) * 1024u + (cj & 31u) * 32u;
                rank_experts::publishExpertDecodeSwiGLUK32(vG, vU, ro.codes + off, ro.scales + off / 32u, int(t), ro.operandLimit);
            }
        }

        /**
         * @brief Contiguous 32-col Gate or Up IMMA tile for c=2..8 with continuous 2-step-ahead prefetch across half=0->half=1
         *        (1024 B/warp in flight = 2x HBM3 MLP, zero half=0->half=1 cold stall, 1x warp-coalesced exp, 0 B spills, 0-ULP).
         */
        __device__ __forceinline__ void gateOrUpTileGrouped(const Pointers &mat, unsigned c, GroupedScratch &gs, bool storeGate)
        {
            {
                const Plane w = plane(mat);
                const unsigned t = flow::again(threadIdx.x), warp = t >> 5, lane = t & 31u;
                const unsigned colBase = (parkedU32(gs.job) & 31u) * 32u;
                const unsigned g = lane >> 2, j = lane & 3u, r0 = 2u * j, r1 = r0 + 1u;
                const unsigned *wpBase = reinterpret_cast<const unsigned *>(w.payload + std::size_t(warp * 8u) * kMiddlePitch + colBase);
                const std::uint8_t *epBase = w.exponent + std::size_t(warp * 8u) * kMiddlePitch + colBase;
                const auto stepOff = [](unsigned s) -> std::size_t {
                    return std::size_t((s >> 3) * 64u + (s & 7u)) * kMiddlePitch;
                };
                // Prime 2 steps ahead (step 0 and step 1 -> 1024 B/warp in flight from HBM3!)
                unsigned w0L = loadWeightWordStream(wpBase + g * 4u + j);
                unsigned w0H = loadWeightWordStream(wpBase + (g + 8u) * 4u + j);
                unsigned w1L = loadWeightWordStream(wpBase + (g + 16u) * 4u + j);
                unsigned w1H = loadWeightWordStream(wpBase + (g + 24u) * 4u + j);
                unsigned e0 = __ldg(epBase + lane);
                const unsigned *wp1 = wpBase + std::size_t(kMiddlePitch) * 4u;
                const std::uint8_t *ep1 = epBase + kMiddlePitch;
                unsigned m0L = loadWeightWordStream(wp1 + g * 4u + j);
                unsigned m0H = loadWeightWordStream(wp1 + (g + 8u) * 4u + j);
                unsigned m1L = loadWeightWordStream(wp1 + (g + 16u) * 4u + j);
                unsigned m1H = loadWeightWordStream(wp1 + (g + 24u) * 4u + j);
                unsigned e1 = __ldg(ep1 + lane);
                float acc0[4] = {}, acc1[4] = {};
#pragma unroll 1
                for (unsigned step = 0u; step < 16u; ++step)
                {
                    const unsigned half = step >> 3, h = step & 7u;
                    const unsigned part = warp + half * 8u, k = part * 8u + h;
                    unsigned n0L = 0u, n0H = 0u, n1L = 0u, n1H = 0u, e2 = 0u;
                    if (step + 2u < 16u)
                    {
                        const std::size_t off2 = stepOff(step + 2u);
                        const unsigned *wp2 = wpBase + off2 * 4u;
                        n0L = loadWeightWordStream(wp2 + g * 4u + j);
                        n0H = loadWeightWordStream(wp2 + (g + 8u) * 4u + j);
                        n1L = loadWeightWordStream(wp2 + (g + 16u) * 4u + j);
                        n1H = loadWeightWordStream(wp2 + (g + 24u) * 4u + j);
                        e2 = __ldg(epBase + off2 + lane);
                    }
                    const unsigned in0 = gs.gu.input[k][0][g][j], in1 = gs.gu.input[k][1][g][j];
                    const float s0 = (r0 < c) ? gs.gu.scale[k][r0] : 0.f;
                    const float s1 = (r1 < c) ? gs.gu.scale[k][r1] : 0.f;
                    const float ws = mxWeightScale(e0);
                    unsigned a0, a1, a2, a3;
                    int d[4];
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(w0L, a0, a2);
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(w0H, a1, a3);
                    immaM16N8K32(d, a0, a1, a2, a3, in0, in1);
                    {
                        const float ws0L = __shfl_sync(0xffffffffu, ws, g);
                        acc0[0] = foldBlockScaled(acc0[0], d[0], s0, ws0L);
                        acc0[1] = foldBlockScaled(acc0[1], d[1], s1, ws0L);
                        const float ws0H = __shfl_sync(0xffffffffu, ws, g + 8u);
                        acc0[2] = foldBlockScaled(acc0[2], d[2], s0, ws0H);
                        acc0[3] = foldBlockScaled(acc0[3], d[3], s1, ws0H);
                    }
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(w1L, a0, a2);
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(w1H, a1, a3);
                    immaM16N8K32(d, a0, a1, a2, a3, in0, in1);
                    {
                        const float ws1L = __shfl_sync(0xffffffffu, ws, g + 16u);
                        acc1[0] = foldBlockScaled(acc1[0], d[0], s0, ws1L);
                        acc1[1] = foldBlockScaled(acc1[1], d[1], s1, ws1L);
                        const float ws1H = __shfl_sync(0xffffffffu, ws, g + 24u);
                        acc1[2] = foldBlockScaled(acc1[2], d[2], s0, ws1H);
                        acc1[3] = foldBlockScaled(acc1[3], d[3], s1, ws1H);
                    }
                    w0L = m0L; w0H = m0H; w1L = m1L; w1H = m1H; e0 = e1;
                    m0L = n0L; m0H = n0H; m1L = n1L; m1H = n1H; e1 = e2;
                    if (h == 7u)
                    {
                        if (r0 < c)
                        {
                            gs.gu.part[r0][part][g] = acc0[0];
                            gs.gu.part[r0][part][g + 8u] = acc0[2];
                            gs.gu.part[r0][part][g + 16u] = acc1[0];
                            gs.gu.part[r0][part][g + 24u] = acc1[2];
                        }
                        if (r1 < c)
                        {
                            gs.gu.part[r1][part][g] = acc0[1];
                            gs.gu.part[r1][part][g + 8u] = acc0[3];
                            gs.gu.part[r1][part][g + 16u] = acc1[1];
                            gs.gu.part[r1][part][g + 24u] = acc1[3];
                        }
                        acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.f;
                        acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.f;
                    }
                }
            }
            __syncthreads();
            if (storeGate)
            {
                const unsigned t = flow::again(threadIdx.x), warp = t >> 5, lane = t & 31u;
                if (warp < c)
                {
                    float v = 0.f;
#pragma unroll
                    for (unsigned p = 0u; p < 16u; ++p) v = ::moe_accumulate_rn(v, gs.gu.part[warp][p][lane]);
                    gs.gu.gate[warp][lane] = v;
                }
                __syncthreads();
            }
        }

        /** @brief Fine-grained 128-col Warp-K-outer Down sweep (32 jobs/chunk): 2-ahead pipelined DP4A (c==1) + 2x-MLP IMMA (c=2..8). */
        __device__ __forceinline__ void executeDownJobGrouped(const Plane &w, unsigned c,
            WideGroupScratch *plan, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x;
            const unsigned cj = parkedU32(gs.job);
            const unsigned chNow = cj >> 5;
            const unsigned colBlock = cj & 31u;
            if (c == 1u)
            {
                const unsigned half = t >> 7, colOff = t & 127u, col = colBlock * 128u + colOff;
                const unsigned pair0 = half * 8u;
                std::size_t off = std::size_t(pair0 * 2u) * 4096u + col;
                int4 p0 = loadWeightStream16(w.payload + off);
                unsigned e0 = __ldg(w.exponent + off);
                int4 p1 = loadWeightStream16(w.payload + off + 4096u);
                unsigned e1 = __ldg(w.exponent + off + 4096u);
#pragma unroll 1
                for (unsigned q = 0u; q < 8u; ++q)
                {
                    const unsigned pair = pair0 + q, k = pair * 2u;
                    const float a0 = __fadd_rn(0.f, contrib1Linear(gs.dn.input[k][0][0], gs.dn.input[k][1][0], gs.dn.scale[k][0], p0, e0));
                    if (q + 1u < 8u)
                    {
                        off += 8192u;
                        p0 = loadWeightStream16(w.payload + off);
                        e0 = __ldg(w.exponent + off);
                    }
                    const float a1 = __fadd_rn(a0, contrib1Linear(gs.dn.input[k + 1u][0][0], gs.dn.input[k + 1u][1][0], gs.dn.scale[k + 1u][0], p1, e1));
                    if (q + 1u < 8u)
                    {
                        p1 = loadWeightStream16(w.payload + off + 4096u);
                        e1 = __ldg(w.exponent + off + 4096u);
                    }
                    gs.dn.part1[pair][colOff] = a1;
                }
                __syncthreads();
                if (t < 128u)
                {
                    float acc = 0.f;
#pragma unroll
                    for (unsigned pair = 0u; pair < 16u; ++pair) acc = ::moe_accumulate_rn(acc, gs.dn.part1[pair][t]);
                    const unsigned p = plan->chunkPairs[chNow][0];
                    plan->downRoutes[p >> 3][p & 7u][colBlock * 128u + t] = acc;
                }
                return;
            }
            const unsigned warp = t >> 5, lane = t & 31u, g = lane >> 2, j = lane & 3u, r0 = 2u * j, r1 = r0 + 1u;
            const unsigned colBase = colBlock * 128u + warp * 16u;
            float acc0[4] = {};
            const unsigned *wp0 = reinterpret_cast<const unsigned *>(w.payload + colBase);
            const std::uint8_t *ep0 = w.exponent + colBase + (lane < 16u ? lane : (4096u + lane - 16u));
            unsigned wL0 = loadWeightWordStream(wp0 + g * 4u + j);
            unsigned wH0 = loadWeightWordStream(wp0 + (g + 8u) * 4u + j);
            unsigned wL1 = loadWeightWordStream(wp0 + 4096u * 4u + g * 4u + j);
            unsigned wH1 = loadWeightWordStream(wp0 + 4096u * 4u + (g + 8u) * 4u + j);
            unsigned eCur = __ldg(ep0);
            wp0 += 8192u * 4u;
            ep0 += 8192u;
            unsigned mL0 = loadWeightWordStream(wp0 + g * 4u + j);
            unsigned mH0 = loadWeightWordStream(wp0 + (g + 8u) * 4u + j);
            unsigned mL1 = loadWeightWordStream(wp0 + 4096u * 4u + g * 4u + j);
            unsigned mH1 = loadWeightWordStream(wp0 + 4096u * 4u + (g + 8u) * 4u + j);
            unsigned eMid = __ldg(ep0);
#pragma unroll 1
            for (unsigned pair = 0u; pair < 16u; ++pair)
            {
                const unsigned k0 = pair * 2u, k1 = k0 + 1u;
                unsigned nL0 = 0u, nH0 = 0u, nL1 = 0u, nH1 = 0u, eNext = 0u;
                if (pair + 2u < 16u)
                {
                    wp0 += 8192u * 4u;
                    ep0 += 8192u;
                    nL0 = loadWeightWordStream(wp0 + g * 4u + j);
                    nH0 = loadWeightWordStream(wp0 + (g + 8u) * 4u + j);
                    nL1 = loadWeightWordStream(wp0 + 4096u * 4u + g * 4u + j);
                    nH1 = loadWeightWordStream(wp0 + 4096u * 4u + (g + 8u) * 4u + j);
                    eNext = __ldg(ep0);
                }
                const float ws = mxWeightScale(eCur);
                unsigned a0, a1, a2, a3;
                int d[4];
                float tp[4] = {};
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(wL0, a0, a2);
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(wH0, a1, a3);
                immaM16N8K32(d, a0, a1, a2, a3, gs.dn.input[k0][0][g][j], gs.dn.input[k0][1][g][j]);
                {
                    const float s0 = (r0 < c) ? gs.dn.scale[k0][r0] : 0.f, s1 = (r1 < c) ? gs.dn.scale[k0][r1] : 0.f;
                    const float wsL0 = __shfl_sync(0xffffffffu, ws, g);
                    tp[0] = foldBlockScaled(0.f, d[0], s0, wsL0);
                    tp[1] = foldBlockScaled(0.f, d[1], s1, wsL0);
                    const float wsH0 = __shfl_sync(0xffffffffu, ws, g + 8u);
                    tp[2] = foldBlockScaled(0.f, d[2], s0, wsH0);
                    tp[3] = foldBlockScaled(0.f, d[3], s1, wsH0);
                }
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(wL1, a0, a2);
                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<kMX>(wH1, a1, a3);
                immaM16N8K32(d, a0, a1, a2, a3, gs.dn.input[k1][0][g][j], gs.dn.input[k1][1][g][j]);
                {
                    const float s0b = (r0 < c) ? gs.dn.scale[k1][r0] : 0.f, s1b = (r1 < c) ? gs.dn.scale[k1][r1] : 0.f;
                    const float wsL1 = __shfl_sync(0xffffffffu, ws, g + 16u);
                    acc0[0] = ::moe_accumulate_rn(acc0[0], foldBlockScaled(tp[0], d[0], s0b, wsL1));
                    acc0[1] = ::moe_accumulate_rn(acc0[1], foldBlockScaled(tp[1], d[1], s1b, wsL1));
                    const float wsH1 = __shfl_sync(0xffffffffu, ws, g + 24u);
                    acc0[2] = ::moe_accumulate_rn(acc0[2], foldBlockScaled(tp[2], d[2], s0b, wsH1));
                    acc0[3] = ::moe_accumulate_rn(acc0[3], foldBlockScaled(tp[3], d[3], s1b, wsH1));
                }
                wL0 = mL0; wH0 = mH0; wL1 = mL1; wH1 = mH1; eCur = eMid;
                mL0 = nL0; mH0 = nH0; mL1 = nL1; mH1 = nH1; eMid = eNext;
            }
            if (r0 < c)
            {
                const unsigned p = plan->chunkPairs[chNow][r0];
                float *dst = plan->downRoutes[p >> 3][p & 7u] + colBase;
                dst[g] = acc0[0];
                dst[g + 8u] = acc0[2];
            }
            if (r1 < c)
            {
                const unsigned p = plan->chunkPairs[chNow][r1];
                float *dst = plan->downRoutes[p >> 3][p & 7u] + colBase;
                dst[g] = acc0[1];
                dst[g + 8u] = acc0[3];
            }
        }

        template <class Experts>
        __device__ __forceinline__ void execute(const PackedDecodePostArguments *table, Bank *banks, WideGroupScratch *plan, unsigned rows, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x;
            flow::require([&] {
                const PackedDecodePostArguments *tReq = table;
                asm volatile("" : "+l"(tReq));
                return rows >= 1u && rows <= WideGroupScratch::kMaxRows && gridDim.x >= Rows::kGrid &&
                    admitsPostAttentionArguments(tReq[0], Rows::kGrid) && (Experts::kPlaced || !tReq[0].routes.selection.hashTable);
            });
            constexpr unsigned kRouter2Start = Rows::kFirstSingle + Rows::kKinds * Rows::kMaxRows; // 391
            constexpr unsigned kRouter2End = kRouter2Start + kRouters;                             // 477
            constexpr unsigned kExtraRankStart = kRouter2End;                                      // 477
            constexpr unsigned kExtraRankCount = 16u;                                              // 8 + 16 = 24 parallel rankers
            constexpr unsigned kExtraSwiGLUStart = kExtraRankStart + kExtraRankCount;              // 493
            constexpr unsigned kExtraSwiGLUCount = 16u;                                            // 8 + 16 = 24 parallel SwiGLUs
            constexpr unsigned kExtraPackStart = kExtraSwiGLUStart;                                // 493..524 = 32 extra packers (64 total)
            constexpr unsigned kExtraPackCount = 32u;                                              // 4 quarters x 8 extra rows (525 < 528)
            {
                const unsigned b = blockIdx.x, G = gridDim.x;
                const unsigned tag = flow::launchTag(banks[0].signals);
                const flow::Phase phase{banks[0].signals, tag};
                if (!t)
                {
                    gs.ticket[0] = b;
                    gs.ticket[1] = tag;
                    gs.ticket[2] = G;
                    gs.ticket[3] = rows;
                    gs.tableAddr = reinterpret_cast<unsigned long long>(table);
                }
                __syncthreads();
                phase.arrive(Opened);
                const bool stripeBlock = b >= Rows::kFirstStripe && b < Rows::kFirstRouter;
                const bool router0 = b >= Rows::kFirstRouter && b < Rows::kFirstSingle;
                const bool router1 = G > kRouter2End && b >= kRouter2Start && b < kRouter2End;
                const unsigned stripe = b - Rows::kFirstStripe;
                // Expand residual pool across idle non-Coefficients/non-Router0/non-Planner blocks on Hopper (G >= 528 -> 13 groups = 416 blocks!):
                // cuts residual rounds at rows=24 from 3->2 (-33%), rows=32 from 4->3 (-25%), and Draft rows=40 from 5->4 (-20%)!
                constexpr unsigned kCoeffStart = Rows::kFirstSingle + Rows::kCoefficients * Rows::kMaxRows; // 383
                const unsigned maxResGroups = (G >= 528u) ? 13u : (kStripes / residual::kWorkers);
                unsigned resId = ~0u;
                if (stripeBlock) resId = stripe;                                                                             // 0..255   (256 blocks)
                else if (G >= 528u)
                {
                    constexpr unsigned kMaxExtraResBlocks = 50u; // Caps extra pool to resId 297..346 so router1 starts cleanly at 347 even if G > 528.
                    const unsigned extraResEnd = min(G - 1u, kExtraRankStart + kMaxExtraResBlocks);
                    if (b == 0u) resId = kStripes;                                                                           // 256      (  1 block )
                    else if (b >= Rows::kFirstSingle && b < kCoeffStart) resId = kStripes + 1u + (b - Rows::kFirstSingle);   // 257..296 ( 40 blocks)
                    else if (b >= kExtraRankStart && b < extraResEnd) resId = kStripes + 41u + (b - kExtraRankStart);        // 297..346 (<=50 blocks)
                    else if (router1) resId = kStripes + 91u + (b - kRouter2Start);                                          // 347..432 ( 86 blocks)
                }
                const unsigned resBatch = (rows + maxResGroups - 1u) / maxResGroups;
                const unsigned resGroups = (rows + resBatch - 1u) / resBatch;
                const bool streamBlock = resId < residual::kWorkers * resGroups;

                // ---- Preload shared weights / router rows + gain for blocks not currently in residual!
                const auto *const tbl0 = parkedTable(gs);
                if (stripeBlock && !streamBlock) holdSharedGateUpGrouped(tbl0[0], stripe, gs);
                else if ((router0 || router1) && !streamBlock)
                {
                    const unsigned rIdx = router0 ? (b - Rows::kFirstRouter) : (b - kRouter2Start);
                    holdRouterRowsGrouped(tbl0[0].routerGate, rIdx * kRowsPerRouter, gs);
                    const float4 *const gSrc = reinterpret_cast<const float4 *>(tbl0[0].read.gain);
                    float4 *const gDst = reinterpret_cast<float4 *>(gs.router.gain);
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j) gDst[t + 256u * j] = __ldg(gSrc + t + 256u * j);
                }

                // ---- Adaptive Batched Residual (chunked at kResCap so rows up to 64 keep REG<=64 STACK=0, 0-ULP!)
                if (streamBlock)
                {
                    constexpr unsigned kResCap = Experts::kPlaced ? 4u : ResidualGroupedScratch::kMaxBatch;
                    const unsigned group = resId / residual::kWorkers, worker = resId % residual::kWorkers;
                    const unsigned rBase = group * resBatch, groupCount = min(resBatch, rows - rBase);
                    const float *const mixW = static_cast<const float *>(tbl0[0].mix.floatingWeights);
#pragma unroll 1
                    for (unsigned sub = 0u; sub < groupCount; sub += kResCap)
                    {
                        const unsigned subBase = rBase + sub;
                        const unsigned count = min(kResCap, groupCount - sub);
#pragma unroll 1
                        for (unsigned rr = 0u; rr < count; ++rr)
                        {
                            const auto &a = tbl0[subBase + rr];
                            residualUpdateGroupedSlot(a.output.hc, mixW, worker, rr, rr == 0u, gs.residual,
                                residual::Arriving{a.output.sum, a.output.hc.block});
                        }
                        residualMixGroupedBatch<kResCap>(mixW, banks, subBase, count, tag, worker, gs.residual);
#pragma unroll 1
                        for (unsigned rr = 0u; rr < count; ++rr)
                        {
                            residualCollapseGrouped(tbl0[subBase + rr].read, banks[subBase + rr].residual, tag, worker, rr, gs.residual);
                            phase.arrive(Hidden);
                        }
                    }
                    if (stripeBlock) holdSharedGateUpGrouped(parkedTable(gs)[0], parkedU32(gs.ticket[0]) - Rows::kFirstStripe, gs);
                    else if (router1)
                    {
                        // router0 already cached the 2 MB routerGate + 16 KB gain in L2!
                        __syncthreads();
                        const auto *const tR = parkedTable(gs);
                        holdRouterRowsGrouped(tR[0].routerGate, (parkedU32(gs.ticket[0]) - kRouter2Start) * kRowsPerRouter, gs);
                        const float4 *const gSrc = reinterpret_cast<const float4 *>(tR[0].read.gain);
                        float4 *const gDst = reinterpret_cast<float4 *>(gs.router.gain);
#pragma unroll
                        for (unsigned j = 0; j < 4; ++j) gDst[t + 256u * j] = __ldg(gSrc + t + 256u * j);
                    }
                }
            }

            // ---- Dual-team Router scoring (172 blocks = 2x86 teams splitting even/odd rows, warp-parallel inverseRMS!)
            if (const unsigned bb = parkedU32(gs.ticket[0]);
                (bb >= Rows::kFirstRouter && bb < Rows::kFirstSingle) || (parkedU32(gs.ticket[2]) > kRouter2End && bb >= kRouter2Start && bb < kRouter2End))
            {
                held_columns::awaitAllBut<0>();
                __syncthreads();
                const unsigned curTag = parkedU32(gs.ticket[1]);
                const flow::Phase p{banks[0].signals, curTag};
                const unsigned totalRows = parkedU32(gs.ticket[3]);
                const bool hasTeam2 = parkedU32(gs.ticket[2]) > kRouter2End;
                const unsigned team = bb >= kRouter2Start ? 1u : 0u;
                const unsigned stride = hasTeam2 ? 2u : 1u;
                const unsigned firstExp = (team ? (bb - kRouter2Start) : (bb - Rows::kFirstRouter)) * kRowsPerRouter;
                p.await(Hidden, residual::kWorkers * totalRows);
                {
                    const unsigned warp = t >> 5, lane = t & 31u;
                    const unsigned r = warp;
                    const auto *const tbl = parkedTable(gs);
                    (void)r;
#pragma unroll 1
                    for (unsigned rr = warp; rr < totalRows; rr += 8u)
                    {
                        const float sq = residual::foldRow(banks[rr].residual.square);
                        if (!lane) gs.router.row[rr] = cuda_detail::originalRMSInverse(sq, 4096, tbl[rr].read.outputEps);
                    }
                    __syncthreads();
                }
#pragma unroll 1
                for (unsigned r = team; r < totalRows; r += stride * 4u)
                    scoreRowsGrouped4(firstExp, banks, r, stride, totalRows, curTag, gs);
            }

            // ---- Rankers (24 parallel blocks on H100: 8 base + 16 extra -> 1 block per row at rows=24!)
            {
                const unsigned bb = parkedU32(gs.ticket[0]);
                const bool hasExtraRank = parkedU32(gs.ticket[2]) > kExtraRankStart + kExtraRankCount;
                const bool baseRanker = bb >= Rows::kFirstSingle && bb < Rows::kFirstSingle + Rows::kMaxRows;
                const bool extraRanker = hasExtraRank && bb >= kExtraRankStart && bb < kExtraRankStart + kExtraRankCount;
                if (baseRanker || extraRanker)
                {
                    if (!threadIdx.x)
                    {
                        gs.done = baseRanker ? (bb - Rows::kFirstSingle) : (Rows::kMaxRows + (bb - kExtraRankStart));
                        gs.lastChunk = hasExtraRank ? (Rows::kMaxRows + kExtraRankCount) : Rows::kMaxRows;
                        gs.job = gs.done;
                    }
                    __syncthreads();
#pragma unroll 1
                    for (;;)
                    {
                        const unsigned row = parkedU32(gs.job);
                        if (row >= parkedU32(gs.ticket[3])) break;
                        const unsigned tid = flow::again(threadIdx.x);
                        const auto *const tbl = parkedTable(gs);
                        const auto &a = tbl[row];
                        if (!Experts::kPlaced || !a.routes.selection.hashTable)
                        {
                            const float bias = expertBias(a.routes);
                            float x[1];
                            flow::collect(x, parkedU32(gs.ticket[1]), [&](unsigned) { return banks[row].logit + tid; });
                            selectTeam(a.routes, gs.rank.team, bias, x[0], [] {});
                        }
                        else
                        {
                            float x[1];
                            flow::collect(x, parkedU32(gs.ticket[1]), [&](unsigned) { return banks[row].logit + tid; });
                            a.routes.logits[tid] = x[0];
                            __syncthreads();
                            pa::routing::transformScoredRouterRow<pa::routing::ScoredRouterRanking::WarpTournament>(a.routes.logits, 0, a.routes.selection, gs.rank.routing.scored);
                            __syncthreads();
                            pa::routing::publishOriginalRouterTopKRow(a.routes.logits, a.routes.selection.experts, a.routes.selection.topK, true, gs.rank.routing.selected,
                                [&](int k, int expert, float probability) {
                                    const auto &dst = parkedTable(gs)[parkedU32(gs.job)].routes;
                                    dst.ids[k] = static_cast<float>(expert);
                                    dst.weights[k] = dst.routeScale == 1.f ? probability : __fmul_rn(probability, dst.routeScale);
                                });
                        }
                        flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.arrive(Ranked);
                        if (!tid) gs.job = row + parkedU32(gs.lastChunk);
                        __syncthreads();
                    }
                    if constexpr (Experts::kPlaced)
                    {
                        flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.await(Ranked, parkedU32(gs.ticket[3]));
                        if (!threadIdx.x) gs.job = parkedU32(gs.done);
                        __syncthreads();
#pragma unroll 1
                        for (;;)
                        {
                            const unsigned row = parkedU32(gs.job);
                            if (row >= parkedU32(gs.ticket[3])) break;
                            const auto &a = parkedTable(gs)[row];
                            const auto held = rank_experts::plan_body::acquire(a.experts.routes);
                            rank_experts::plan_body::publishWarps(a.experts.routes, held, gs.rank.selected, [](int, const void *, const auto &) {});
                            if (!threadIdx.x) gs.job = row + parkedU32(gs.lastChunk);
                            __syncthreads();
                        }
                    }
                }
            }

            // ---- Unified 64-way Parallel Packers (32 base + 32 extra)
            {
                const unsigned bb = parkedU32(gs.ticket[0]);
                const bool hasExtraPack = parkedU32(gs.ticket[2]) > kExtraPackStart + kExtraPackCount;
                const bool isBasePack = bb >= Rows::kFirstSingle + Rows::kMaxRows && bb < Rows::kFirstSingle + Rows::kCoefficients * Rows::kMaxRows;
                const bool isExtraPack = hasExtraPack && bb >= kExtraPackStart && bb < kExtraPackStart + kExtraPackCount;
                if (isBasePack || isExtraPack)
                {
                    const unsigned idx = isBasePack ? (bb - (Rows::kFirstSingle + Rows::kMaxRows)) : (bb - kExtraPackStart);
                    const unsigned packer = idx / Rows::kMaxRows;
                    const unsigned baseRow = (isBasePack ? 0u : Rows::kMaxRows) + (idx % Rows::kMaxRows);
                    const unsigned totalRows = parkedU32(gs.ticket[3]);
                    const unsigned packStride = hasExtraPack ? (Rows::kMaxRows * 2u) : Rows::kMaxRows;
                    if (baseRow < totalRows)
                    {
                        const auto *const tbl = parkedTable(gs);
                        float gain[4];
#pragma unroll
                        for (unsigned i = 0; i < 4; ++i)
                            gain[i] = tbl[0].read.gain[(packer * 8u + (t >> 5)) * 128u + (t & 31u) + i * 32u];
                        const flow::Phase p{banks[0].signals, parkedU32(gs.ticket[1])};
                        p.await(Hidden, residual::kWorkers * totalRows);
#pragma unroll 1
                        for (unsigned row = baseRow; row < totalRows; row += packStride)
                        {
                            packHiddenGrouped(tbl[row], banks[row], gain, packer);
                            p.arrive(Packed);
                        }
                    }
                }
            }

            // ---- Unified 24-way Parallel Shared SwiGLU (8 base packer-0 blocks + 16 extra blocks)
            {
                const unsigned bb = parkedU32(gs.ticket[0]);
                const bool hasExtraSwi = parkedU32(gs.ticket[2]) > kExtraSwiGLUStart + kExtraSwiGLUCount;
                const bool isBaseSwi = bb >= Rows::kFirstSingle + Rows::kSwiGLU * Rows::kMaxRows &&
                                       bb < Rows::kFirstSingle + (Rows::kSwiGLU + 1u) * Rows::kMaxRows;
                const bool isExtraSwi = hasExtraSwi && bb >= kExtraSwiGLUStart && bb < kExtraSwiGLUStart + kExtraSwiGLUCount;
                if (isBaseSwi || isExtraSwi)
                {
                    const unsigned swiSlot = isBaseSwi
                        ? (bb - (Rows::kFirstSingle + Rows::kSwiGLU * Rows::kMaxRows))
                        : (Rows::kMaxRows + (bb - kExtraSwiGLUStart));
                    const unsigned swiStride = hasExtraSwi ? (Rows::kMaxRows + kExtraSwiGLUCount) : Rows::kMaxRows;
                    const unsigned totalRows = parkedU32(gs.ticket[3]);
                    if (swiSlot < totalRows)
                    {
                        const flow::Phase p{banks[0].signals, parkedU32(gs.ticket[1])};
                        const auto *const tbl = parkedTable(gs);
                        p.await(SharedGates, kStripes);
#pragma unroll 1
                        for (unsigned row = swiSlot; row < totalRows; row += swiStride)
                        {
                            const auto waveCtx = post_attention_rows::waveOf(tbl[row], banks[row]);
                            const shared_fp8::SharedDownInput live(waveCtx.gate);
                            packSharedRow(waveCtx, live);
                            p.arrive(SharedRow);
                        }
                    }
                }
            }

            // ---- Coefficients & Hidden Publication (8 blocks)
            if (const unsigned bb = parkedU32(gs.ticket[0]);
                bb >= Rows::kFirstSingle + Rows::kCoefficients * Rows::kMaxRows &&
                bb < Rows::kFirstSingle + Rows::kKinds * Rows::kMaxRows)
            {
                const unsigned baseRow = bb - (Rows::kFirstSingle + Rows::kCoefficients * Rows::kMaxRows);
                const unsigned curTag = parkedU32(gs.ticket[1]);
                const flow::Phase p{banks[0].signals, curTag};
                const unsigned totalRows = parkedU32(gs.ticket[3]);
                const auto *const tbl = parkedTable(gs);
#pragma unroll 1
                for (unsigned row = baseRow; row < totalRows; row += Rows::kMaxRows)
                {
                    const auto &a = tbl[row];
                    residual::finish(a.read, banks[row].residual, curTag, a.mix.output, gs.pack.fold);
                    if (a.output.sum.endpoints) ::llaminar2::cuda::inline_rank_sum::retire(a.output.sum, 4096u);
                    p.arrive(Coefficients);
                    p.await(Hidden, residual::kWorkers * totalRows);
                    publishHiddenGrouped(a.read, banks[row].residual, gs.pack.fold[0]);
                }
            }

            // ---- Dedicated idle planner block (G - 1): verifies placement bank + preloads all 256x3 descriptors BEFORE Ranked!
            if (parkedU32(gs.ticket[0]) == parkedU32(gs.ticket[2]) - 1u)
            {
                const flow::Phase p{banks[0].signals, parkedU32(gs.ticket[1])};
                const unsigned totalRows = parkedU32(gs.ticket[3]);
                const unsigned long long bankAddr = Experts::table(parkedTable(gs)[0]);
                if (!t)
                {
                    if constexpr (Experts::kPlaced)
                        if (reinterpret_cast<unsigned long long>(rank_experts::plan_body::acquire(parkedTable(gs)[0].experts.routes).source) != bankAddr) __trap();
                    gs.plan.bankLo = unsigned(bankAddr);
                    gs.plan.bankHi = unsigned(bankAddr >> 32);
                }
#pragma unroll 1
                for (unsigned idx = t; idx < kExperts * 3u; idx += 256u)
                {
                    const unsigned e = idx / 3u, m = idx % 3u;
                    const Pointers ep = lookUpMatrixGrouped(bankAddr, e, m);
                    gs.plan.allPayload[e][m] = ep.payload;
                    gs.plan.allExponent[e][m] = ep.exponent;
                }
                p.await(Ranked, totalRows);
                buildGroupPlan<Experts>(parkedTable(gs), totalRows, plan, gs);
                p.arrive(Grouped);
                p.await(Opened, parkedU32(gs.ticket[2]));
                p.close();
            }

            // ---- Shared Gate/Up on stripe blocks (8-row batched MMA_64x64x32); Shared Down deferred after Phase 1 to eliminate SharedRow spin-wait!
            if (blockIdx.x >= Rows::kFirstStripe && blockIdx.x < Rows::kFirstRouter)
            {
                flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.await(Packed, kPackers * parkedU32(gs.ticket[3]));
                held_columns::awaitAllBut<0>();
                if (!threadIdx.x) gs.done = 0u;
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    if (parkedU32(gs.done) >= parkedU32(gs.ticket[3])) break;
                    projectHeldGrouped8<4096>(gs, banks);
                    if (!threadIdx.x) gs.done = parkedU32(gs.done) + 8u;
                    __syncthreads();
                }
                flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.arrive(SharedGates);
            }

            // ---- Phase 1: Fine-grained 32-col Fused Routed Gate+Up across ALL gridDim.x blocks (32 jobs/chunk, R=1..8)
            {
                const unsigned tid = flow::again(threadIdx.x);
                flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.awaitBoth(Grouped, 1u, Packed, kPackers * parkedU32(gs.ticket[3]));
                if (!tid) { gs.lastChunk = ~0u; gs.done = 0u; }
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    if (!tid) gs.job = atomicAdd(flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.counter(Dealt), 1u);
                    __syncthreads();
                    const unsigned j = parkedU32(gs.job);
                    if (j >= plan->numChunks * 32u) break;
                    const unsigned chunk = j >> 5;
                    if (parkedU32(gs.lastChunk) != chunk)
                    {
                        const unsigned cLoad = plan->chunkCount[chunk];
#pragma unroll 1
                        for (unsigned r = 0u; r < cLoad; ++r)
                        {
                            const unsigned rowIdx = plan->chunkPairs[chunk][r] >> 3;
                            const auto &ex = parkedTable(gs)[rowIdx].experts;
                            const unsigned dstAddr = static_cast<unsigned>(__cvta_generic_to_shared(gs.gu.input[tid >> 1][tid & 1u][r]));
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstAddr),
                                "l"(reinterpret_cast<const int4 *>(ex.hiddenCodes) + tid) : "memory");
                            if (tid < 128u) gs.gu.scale[tid][r] = ex.hiddenScales[tid];
                        }
                        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
                        if (!tid) gs.lastChunk = chunk;
                        __syncthreads();
                    }
                    {
                        const unsigned c = plan->chunkCount[parkedU32(gs.job) >> 5];
                        if (c == 1u) gateAndUpSwiGLU1(plan, gs);
                        else
                        {
                            {
                                const unsigned u = plan->chunkExpert[parkedU32(gs.job) >> 5];
                                gateOrUpTileGrouped(Pointers{plan->uniquePayload[u][0], plan->uniqueExponent[u][0]}, c, gs, true);
                            }
                            {
                                const unsigned u = plan->chunkExpert[parkedU32(gs.job) >> 5];
                                gateOrUpTileGrouped(Pointers{plan->uniquePayload[u][1], plan->uniqueExponent[u][1]}, c, gs, false);
                            }
                            if (const unsigned rw = tid >> 5, lane = tid & 31u; rw < c)
                            {
                                float vUp = 0.f;
#pragma unroll
                                for (unsigned p = 0u; p < 16u; ++p) vUp = ::moe_accumulate_rn(vUp, gs.gu.part[rw][p][lane]);
                                const unsigned cj = parkedU32(gs.job);
                                const unsigned pair = plan->chunkPairs[cj >> 5][rw];
                                const auto &ro = parkedTable(gs)[pair >> 3].experts.routed;
                                const std::size_t off = std::size_t(pair & 7u) * 1024u + (cj & 31u) * 32u;
                                rank_experts::publishExpertDecodeSwiGLUK32(gs.gu.gate[rw][lane], vUp,
                                    ro.codes + off, ro.scales + off / 32u, int(lane), ro.operandLimit);
                            }
                        }
                        __syncthreads();
                        if (!tid) addReleaseN(&plan->chunkGuDone[parkedU32(gs.job) >> 5], 1u);
                    }
                }
            }

            // ---- Shared Down on stripe blocks after Phase 1 (SharedRow already complete -> zero spin-wait; finishes long before Phase 3!)
            if (blockIdx.x >= Rows::kFirstStripe && blockIdx.x < Rows::kFirstRouter)
            {
                __syncthreads();
                holdSharedDownGrouped(parkedTable(gs)[0], blockIdx.x - Rows::kFirstStripe, gs);
                flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.await(SharedRow, parkedU32(gs.ticket[3]));
                held_columns::awaitAllBut<0>();
                if (!threadIdx.x) gs.done = 0u;
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    if (parkedU32(gs.done) >= parkedU32(gs.ticket[3])) break;
                    projectHeldGrouped8<1024>(gs, banks);
                    if (!threadIdx.x) gs.done = parkedU32(gs.done) + 8u;
                    __syncthreads();
                }
                flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.arrive(SharedOut);
            }

            // ---- Phase 2: Barrier-Free Per-Chunk 128-col Routed Down across ALL gridDim.x blocks (32 jobs/chunk, R=1..8)
            {
                const unsigned tid = flow::again(threadIdx.x);
                if (!tid) { gs.lastChunk = ~0u; gs.done = 0u; }
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    if (!tid) gs.job = atomicAdd(flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.counter(DownDealt), 1u);
                    __syncthreads();
                    const unsigned j = parkedU32(gs.job);
                    if (j >= plan->numChunks * 32u) break;
                    const unsigned chunk = j >> 5;
                    if (parkedU32(gs.lastChunk) != chunk)
                    {
                        if (!tid)
                        {
                            for (unsigned polls = 0; flow::loadAcquire(&plan->chunkGuDone[chunk]) < 32u; ++polls)
                                if (polls > flow::kPollLimit) __trap();
                        }
                        __syncthreads();
                        const unsigned cLoad = plan->chunkCount[chunk];
                        const unsigned lt = tid & 63u;
#pragma unroll 1
                        for (unsigned rBase = 0u; rBase < cLoad; rBase += 4u)
                        {
                            const unsigned rIdx = rBase + (tid >> 6);
                            if (rIdx < cLoad)
                            {
                                const unsigned pair = plan->chunkPairs[chunk][rIdx];
                                const auto &ro = parkedTable(gs)[pair >> 3].experts.routed;
                                const unsigned slot = pair & 7u;
                                const unsigned dstAddr = static_cast<unsigned>(__cvta_generic_to_shared(gs.dn.input[lt >> 1][lt & 1u][rIdx]));
                                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstAddr),
                                    "l"(reinterpret_cast<const int4 *>(ro.codes + std::size_t(slot) * 1024u) + lt) : "memory");
                                if (lt < 32u) gs.dn.scale[lt][rIdx] = ro.scales[slot * 32u + lt];
                            }
                        }
                        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
                        if (!tid) gs.lastChunk = chunk;
                        __syncthreads();
                    }
                    {
                        const unsigned cj = parkedU32(gs.job), ch = cj >> 5, u = plan->chunkExpert[ch], c = plan->chunkCount[ch];
                        const Plane w = plane(Pointers{plan->uniquePayload[u][2], plan->uniqueExponent[u][2]});
                        executeDownJobGrouped(w, c, plan, gs);
                        if (!tid) ++gs.done;
                        __syncthreads();
                    }
                }
                if (!tid && gs.done)
                    addReleaseN(flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.counter(DownDone), gs.done);
            }

            // ---- Phase 3: Exact router-rank fold + shared add + inline P2P send (L2-resident, 256 cols/job)
            {
                const unsigned tid = flow::again(threadIdx.x);
                const auto *const tbl = parkedTable(gs);
                const flow::Phase p{banks[0].signals, parkedU32(gs.ticket[1])};
                const unsigned totalRows = parkedU32(gs.ticket[3]);
                p.await(DownDone, plan->numChunks * 32u);
                p.awaitBoth(SharedOut, kStripes, Coefficients, totalRows);
                const unsigned totalFold = totalRows * 16u;
#pragma unroll 1
                for (;;)
                {
                    if (!tid) gs.job = atomicAdd(p.counter(FoldDealt), 1u);
                    __syncthreads();
                    const unsigned j = parkedU32(gs.job);
                    if (j >= totalFold) break;
                    const unsigned row = j >> 4, colBlock = j & 15u, col = colBlock * 256u + tid;
                    const auto &a = tbl[row];
                    float routed = 0.f;
#pragma unroll
                    for (unsigned r = 0; r < kRoutes; ++r)
                        routed = device_fp32_contract::add(routed, ::moe_weight_route_rn(a.routes.weights[r], plan->downRoutes[row][r][col]));
                    const float combined = a.terminal.shared ? __fadd_rn(a.sharedFloating.output[col], routed) : routed;
                    a.terminal.routed[col] = routed;
                    a.terminal.combined[col] = combined;
                    if (a.terminal.trunk.output)
                        cuda_detail::publishHCColumn(a.terminal.trunk, 0u, static_cast<int>(col), combined);
                    if (a.experts.ffnSum.endpoints)
                    {
                        const unsigned epoch = pa::openDecodeFFNSum(a.experts.ffnSum, colBlock * 256u);
                        ::llaminar2::cuda::inline_rank_sum::send(a.experts.ffnSum, col, combined, epoch);
                    }
                    __syncthreads();
                }
            }
        }
    } // namespace post_attention_grouped

    /** @brief 4-CTA/SM grouped unique-expert post-attention megakernel for up to 64 target rows (optionally device-counted via @p liveRows). */
    __global__ __launch_bounds__(decode_flow::kThreads, post_attention_grouped::kGroupedResidents) void postAttentionGroupedRowsFlowKernel(
        const PackedDecodePostArguments *table, decode_flow::PostAttentionBank *banks, WideGroupScratch *plan, unsigned rows,
        const std::uint32_t *liveRows)
    {
        if (liveRows)
        {
            const unsigned live = *liveRows;
            if (!live || live > rows) __trap();
            rows = live;
        }
        {
            const PackedDecodePostArguments *tVisit = table;
            asm volatile("" : "+l"(tVisit));
            visitGrid<GridRegion::Post>(tVisit[0].visit, rows);
        }
        extern __shared__ __align__(128) std::uint8_t storage[];
        auto &scratch = *reinterpret_cast<post_attention_grouped::GroupedScratch *>(storage);
        post_attention_grouped::execute<post_attention_flow::PlacedExperts>(table, banks, plan, rows, scratch);
    }

    /** @brief 4-CTA/SM grouped unique-expert post-attention megakernel for batched DSpark draft layers. */
    __global__ __launch_bounds__(decode_flow::kThreads, post_attention_grouped::kGroupedResidents) void postAttentionGroupedDraftRowsFlowKernel(
        const PackedDecodePostArguments *table, decode_flow::PostAttentionBank *banks, WideGroupScratch *plan, unsigned rows,
        const std::uint32_t *liveRows)
    {
        if (liveRows)
        {
            const unsigned live = *liveRows;
            if (!live || live > rows) __trap();
            rows = live;
        }
        {
            const PackedDecodePostArguments *tVisit = table;
            asm volatile("" : "+l"(tVisit));
            visitGrid<GridRegion::Post>(tVisit[0].visit, rows);
        }
        extern __shared__ __align__(128) std::uint8_t storage[];
        auto &scratch = *reinterpret_cast<post_attention_grouped::GroupedScratch *>(storage);
        post_attention_grouped::execute<post_attention_flow::StaticExpertTable>(table, banks, plan, rows, scratch);
    }
}
} // namespace llaminar2::deepseek4::cuda
