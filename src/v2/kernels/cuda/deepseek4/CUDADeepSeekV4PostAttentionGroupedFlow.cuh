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
    static constexpr unsigned kMaxRows = 40u;
    static constexpr unsigned kRoutes = decode_flow::PostAttentionSchedule::kRoutes;
    static constexpr unsigned kMaxPairs = kMaxRows * kRoutes; // 240
    static constexpr unsigned kMaxChunks = kMaxPairs;
    static constexpr unsigned kChunkRows = 4u;
    unsigned numUnique;
    unsigned numChunks;
    unsigned chunkExpert[kMaxChunks];
    unsigned chunkCount[kMaxChunks];
    unsigned chunkPairs[kMaxChunks][kChunkRows];
    unsigned long long uniquePayload[kMaxPairs][3];
    unsigned long long uniqueExponent[kMaxPairs][3];
    float downRoutes[kMaxRows][kRoutes][4096];
};

namespace
{
    namespace post_attention_grouped
    {
        using namespace post_attention_flow;
        using Rows = decode_flow::PostAttentionRowsSchedule;
        constexpr unsigned kGroupedResidents = 4u;
        constexpr unsigned kGroupedMaxGrid = 528u;
        constexpr unsigned kGroupedSharedBytes = 48128u; // <= 47 KB static SMEM: 4 * 47 KB = 188 KB << 228 KB on H100

        /** @brief Compact 20 KB residual scratch (double-buffered 2x8-step coalesced cp.async chunks). */
        struct ResidualGroupedScratch
        {
            float weight[2][8][residual::kMixers][residual::kChains];
            float stream[residual::kSteps][residual::kChains];
            float hidden[16][residual::kChains];
            float fold[5][256];
            float coefficient[8];
        };

        // Event slots (0..7 are EventCount from post_attention_flow).
        constexpr unsigned SharedOut  = EventCount + 0u; ///< 256 stripes finished Shared Down.
        constexpr unsigned Grouped    = EventCount + 1u; ///< Planner block finished building WideGroupScratch.
        constexpr unsigned Dealt      = EventCount + 2u; ///< Atomic counter for warp-K-outer Gate+Up jobs.
        constexpr unsigned GateUpDone = EventCount + 3u; ///< All gridDim.x blocks finished Gate+Up.
        constexpr unsigned DownDealt  = EventCount + 4u; ///< Atomic counter for warp-K-outer Down jobs.
        constexpr unsigned DownDone   = EventCount + 5u; ///< All gridDim.x blocks finished Down.
        constexpr unsigned FoldDealt   = EventCount + 6u; ///< Atomic counter for Final Fold jobs.
        constexpr unsigned HiddenWave1 = EventCount + 7u; ///< Exact arrival for wave-1 residual rows (0..streamParallelRows-1).
        static_assert(HiddenWave1 < flow::Signals::kEvents);

        __device__ unsigned long long g_postProf[33][8] = {};
        __device__ __forceinline__ unsigned long long postTimerNs()
        {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            return t;
        }

        /** @brief Compact <= 46 KB block scratch so 4 CTAs/SM fit cleanly in standard static SMEM on Hopper. */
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
                    shared_fp8::diagonal::Partials panel;
                } shared;
                struct
                {
                    unsigned char weights[kRowsPerRouter][8192];
                    float chains[256];
                    float gain[4096];
                    float row[32];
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
                } plan;
                struct
                {
                    unsigned input[WideGroupScratch::kChunkRows][128][8]; // 32,768 B
                    float scale[WideGroupScratch::kChunkRows][128];       //  4,096 B
                    union
                    {
                        float part[WideGroupScratch::kChunkRows][8][32];  //  8,192 B (8 warps x 32 cols x 8 rows)
                        float part1[16][32];                              //  2,048 B (c == 1 fast 32-col path)
                    };
                    float gate[WideGroupScratch::kChunkRows][32];         //  1,024 B
                    float up[WideGroupScratch::kChunkRows][32];           //  1,024 B
                } gu;
                struct
                {
                    unsigned input[WideGroupScratch::kChunkRows][32][8];  //  8,192 B
                    float scale[WideGroupScratch::kChunkRows][32];        //  1,024 B
                } dn;
            };
            unsigned ticket[2]; ///< Parked [blockIdx, tag].
            unsigned job;       ///< Parked current job index.
            unsigned lastChunk; ///< Cached chunk index whose activations are resident in SMEM.
            unsigned long long profT[5];
        };
        static_assert(sizeof(GroupedScratch) <= kGroupedSharedBytes, "GroupedScratch must fit 4 CTAs/SM on H100");

        __device__ __forceinline__ unsigned parkedU32(const unsigned &word)
        {
            unsigned v;
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&word))) : "memory");
            return v;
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

        /** @brief Compact exact residual::update overlapping coalesced 6 KB mixer chunk-0 preload on upper half. */
        __device__ __forceinline__ void residualUpdateGrouped(const HCWriteArgs &a, const float *weights, unsigned worker, ResidualGroupedScratch &s, const residual::Arriving &block)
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
            else preloadMixChunk0Upper(weights, worker, s);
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
                    s.stream[16u * k + q][j] = y[k];
                }
#pragma unroll
                for (unsigned k = 0; k < 4; ++k) a.output[k * 4096u + column] = y[k];
            }
            __syncthreads();
        }

        /** @brief Double-buffered 8x8-step SMEM residual::mix (overlaps next cp.async chunk with current FMA). */
        __device__ __forceinline__ void residualMixGrouped(const float *weights, residual::Packets &packets, unsigned tag, unsigned worker, ResidualGroupedScratch &s)
        {
            const unsigned c = threadIdx.x >> 3, j = threadIdx.x & 7u;
            float acc = 0.f;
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
                        const float x = s.stream[base + step][j];
                        acc = fmaf(x, c < residual::kMixers ? s.weight[slot][step][c][j] : x, acc);
                    }
                }
                __syncthreads();
                if (chunk + 2u < 8u) preloadMixChunk8(weights, worker, chunk + 2u, s);
            }
            if (c <= residual::kNorm) flow::send(packets.partial[c] + residual::kChains * worker + j, tag, acc);
        }

        /** @brief Compact exact residual::collapse using ResidualGroupedScratch. */
        __device__ __forceinline__ void residualCollapseGrouped(const HCReadArgs &a, residual::Packets &packets, unsigned tag, unsigned worker, ResidualGroupedScratch &s)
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
                for (unsigned k = 0; k < 4; ++k) z = fmaf(s.fold[0][k], s.stream[16u * k + q][j], z);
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
            for (unsigned part = 0; part < 4; ++part)
            {
#pragma unroll
                for (unsigned k = 0; k < 2; ++k)
                {
                    const unsigned row = 2u * part + k;
                    held_columns::copy16(gs.shared.gateUp[row] + t * 16u, gateUp + (std::size_t(stripe) * 8u + row) * 4096u + t * 16u);
                }
                held_columns::closeGroup();
                held_columns::awaitAllBut<0>();
            }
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
                held_columns::closeGroup();
                if (r + 1u < kRowsPerRouter) held_columns::awaitAllBut<0>();
            }
        }

        /** @brief Low-register exact router scoring: reads gain from SMEM and streams x one scalar at a time. */
        __device__ __forceinline__ void scoreRowsGrouped(const HCReadArgs &h, unsigned first, Bank &memory, unsigned tag, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5;
            const float inverse = residual::inverseRMS(h, memory.residual.square[t], gs.router.chains);
            held_columns::awaitAllBut<0>();
            __syncthreads();
            float sum[kRowsPerRouter] = {};
#pragma unroll 4
            for (unsigned j = 0; j < 16; ++j)
            {
                const unsigned idx = t + 256u * j;
                const float x = __ldg(memory.residual.collapsed + idx) * inverse * gs.router.gain[idx];
#pragma unroll
                for (unsigned r = 0; r < kRowsPerRouter; ++r)
                {
                    const auto *w = reinterpret_cast<const __nv_bfloat16 *>(gs.router.weights[r]);
                    sum[r] += x * __bfloat162float(w[idx]);
                }
            }
            const auto fold = [](float v) {
#pragma unroll
                for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
                return v;
            };
#pragma unroll
            for (unsigned r = 0; r < kRowsPerRouter; ++r)
            {
                const float ws = fold(sum[r]);
                if (!lane) gs.router.row[r * 8u + warp] = ws;
            }
            __syncthreads();
            if (warp < kRowsPerRouter && first + warp < kExperts)
            {
                const float logit = fold(lane < 8u ? gs.router.row[warp * 8u + lane] : 0.f);
                if (!lane) flow::send(memory.logit + first + warp, tag, logit);
            }
            __syncthreads();
        }

        __device__ __forceinline__ void packHiddenGrouped(const PackedDecodePostArguments &a, Bank &memory, const float (&gain)[4], unsigned packer, GroupedScratch &gs)
        {
            const unsigned lane = threadIdx.x & 31u, group = packer * 8u + (threadIdx.x >> 5);
            const float *const collapsed = memory.residual.collapsed;
            float value[4], x[4], peak = 1e-4f;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) value[i] = collapsed[group * 128u + lane + i * 32u];
            const float inverse = residual::inverseRMS(a.read, memory.residual.square[threadIdx.x], gs.pack.chains);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) value[i] = value[i] * inverse * gain[i];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
            {
                gs.pack.fold[i][threadIdx.x] = value[i];
                x[i] = __bfloat162float(__float2bfloat16_rn(value[i]));
                peak = fmaxf(peak, fabsf(x[i]));
            }
#pragma unroll 1
            for (unsigned i = 0; i < 4; ++i)
                ::llaminar2::cuda::moe::publishExpertK32(gs.pack.fold[i][threadIdx.x], a.experts.hiddenCodes + group * 128u + i * 32u, a.experts.hiddenScales + group * 4u + i, lane);
            if (__any_sync(0xffffffffu, !isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2]) || !isfinite(x[3]))) __trap();
            for (unsigned step = 16; step != 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
            const auto bits = __float_as_uint(__fdiv_rn(peak, 448.f));
            const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
            if (!lane) memory.hiddenFactors[group] = scale;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                memory.hiddenCodes[group * 128u + lane + i * 32u] = __nv_cvt_float_to_fp8(fminf(448.f, fmaxf(-448.f, __fdiv_rn(x[i], scale))), __NV_SATFINITE, __NV_E4M3);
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

        /** @brief Low-register projectHeld<K>: loads 4 words per wgmma step instead of 16, freeing 12 regs for 4 CTAs/SM. */
        template <unsigned K>
        __device__ __forceinline__ void projectHeldGrouped(shared_fp8::diagonal::Partials &s, const HeldInput<K> &input,
            const unsigned char (*weights)[K + kRowSkew], float *out)
        {
            using namespace cute;
            using E = float_e4m3_t;
            using Op = SM90::GMMA::MMA_64x8x32_F32E4M3E4M3_RS_TN<>;
            using Layout = decltype(tile_to_shape(SM90::GMMA::Layout_K_SW128_Atom<E>{}, Shape<_8, _128>{}));
            static_assert(K == 4096 || K == 1024);
            constexpr unsigned panels = K / 128u, passes = K == 4096u ? 2u : 1u;
            const unsigned lane = threadIdx.x % 128u, group = threadIdx.x / 128u, rowBase = K == 1024u ? group * 8u : 0u;
            auto thr = make_tiled_mma(Op{}).get_slice(lane);
            auto ac = thr.partition_A(make_identity_tensor(Shape<_64, _32>{}));
            auto cc = thr.partition_C(make_identity_tensor(Shape<_64, _8>{}));
            const auto *const rows = weights + rowBase;
#pragma unroll
            for (unsigned pass = 0; pass < passes; ++pass)
            {
                const unsigned slot = group + pass * 2u, p = K == 4096u ? slot * 8u : 0u;
                auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.bank[slot].bytes)), Layout{});
                const unsigned col = lane / 16u, off = (lane % 16u) * 8u;
                *reinterpret_cast<uint2 *>(&b(col, off)) = input.codes[pass];
                if (lane < 8u) s.factor[rowBase + p + lane] = input.factor[pass];
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("bar.sync %0,128;" :: "r"(group + 1u) : "memory");
#pragma unroll 1
            for (unsigned pass = 0; pass < passes; ++pass)
            {
                const unsigned slot = group + pass * 2u, p = K == 4096u ? slot * 8u : 0u;
                auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.bank[slot].bytes)), Layout{});
                auto fb = thr.make_fragment_B(thr.partition_B(b));
                float part[4] = {};
#pragma unroll 1
                for (int j = 0; j < 4; ++j)
                {
                    unsigned w[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        auto [row, inner] = ac(i * 4);
                        const auto *line = rows[int(row) % 8] + (p + unsigned(int(row)) / 8u) * 128u + int(inner);
                        w[i] = *reinterpret_cast<const unsigned *>(line + j * 32);
                    }
#pragma unroll
                    for (auto &v : part) warpgroup_fence_operand(v);
                    warpgroup_arrive();
                    Op::fma(w[0], w[1], w[2], w[3], fb(0, 0, j), part[0], part[1], part[2], part[3]);
                    warpgroup_commit_batch();
                    warpgroup_wait<0>();
#pragma unroll
                    for (auto &v : part) warpgroup_fence_operand(v);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    auto [row, c] = cc(i);
                    if (int(row) / 8 == int(c)) s.raw[rowBase + p + int(c)][int(row) % 8] = part[i];
                }
            }
            if constexpr (K == 1024) asm volatile("bar.sync %0,128;" :: "r"(group + 1u) : "memory");
            else __syncthreads();
            if ((K == 1024 ? lane : threadIdx.x) < 8u)
            {
                float sum = 0;
#pragma unroll
                for (unsigned p = 0; p < panels; ++p) sum = __fmaf_rn(s.raw[rowBase + p][lane], s.factor[rowBase + p], sum);
                out[rowBase + lane] = __bfloat162float(__float2bfloat16_rn(sum));
            }
            __syncthreads();
        }

        /** @brief Build LPT (m_e-descending) unique-expert chunks (R=1..8 rows/chunk) and look up each unique expert's MXFP4 pointers once. */
        template <class Experts>
        __device__ __forceinline__ void buildGroupPlan(const PackedDecodePostArguments *table, unsigned rows, WideGroupScratch *plan, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x;
            const unsigned S = rows * kRoutes;
            if (t < S)
            {
                const unsigned row = t / kRoutes, slot = t % kRoutes;
                const unsigned eid = static_cast<unsigned>(table[row].routes.ids[slot]);
                if (eid >= kExperts) __trap();
                gs.plan.slotExp[t] = eid;
            }
            gs.plan.cnt[t] = 0u;
            if (t <= WideGroupScratch::kMaxRows) gs.plan.bucketCnt[t] = 0u;
            __syncthreads();
            unsigned posInExp = 0u;
            if (t < S) posInExp = atomicAdd(&gs.plan.cnt[gs.plan.slotExp[t]], 1u);
            __syncthreads();
            const unsigned c = gs.plan.cnt[t];
            if (c)
            {
                const unsigned clamped = c <= WideGroupScratch::kMaxRows ? c : WideGroupScratch::kMaxRows;
                atomicAdd(&gs.plan.bucketCnt[clamped], 1u);
            }
            unsigned totalPairs = 0u;
            const unsigned pairBase = blockExclScan256(c, gs.plan.warpSum, totalPairs);
            gs.plan.off[t] = pairBase;
            __syncthreads();
            if (t < S)
            {
                const unsigned row = t / kRoutes, slot = t % kRoutes;
                gs.plan.pairTmp[gs.plan.off[gs.plan.slotExp[t]] + posInExp] = (row << 3) | slot;
            }
            if (!t)
            {
                unsigned rank = 0u;
                for (int b = int(WideGroupScratch::kMaxRows); b >= 1; --b)
                {
                    gs.plan.bucketOff[b] = rank;
                    rank += gs.plan.bucketCnt[b];
                }
                plan->numUnique = rank;
                const unsigned long long bankAddr = Experts::table(table[0]);
                if constexpr (Experts::kPlaced)
                    if (reinterpret_cast<unsigned long long>(rank_experts::plan_body::acquire(table[0].experts.routes).source) != bankAddr) __trap();
                gs.plan.bankLo = unsigned(bankAddr);
                gs.plan.bankHi = unsigned(bankAddr >> 32);
                gs.plan.numUnique = rank;
            }
            __syncthreads();
            if (c)
            {
                const unsigned clamped = c <= WideGroupScratch::kMaxRows ? c : WideGroupScratch::kMaxRows;
                const unsigned pos = atomicAdd(&gs.plan.bucketOff[clamped], 1u);
                gs.plan.lptExp[pos] = t;
            }
            __syncthreads();
            const unsigned numUnique = gs.plan.numUnique;
            const unsigned long long bankAddr = static_cast<unsigned long long>(gs.plan.bankLo) | (static_cast<unsigned long long>(gs.plan.bankHi) << 32);
            const unsigned lptCnt = t < numUnique ? gs.plan.cnt[gs.plan.lptExp[t]] : 0u;
            const unsigned nChunks = (lptCnt + WideGroupScratch::kChunkRows - 1u) / WideGroupScratch::kChunkRows;
            unsigned numChunks = 0u;
            const unsigned chunkBase = blockExclScan256(nChunks, gs.plan.warpSum, numChunks);
            if (!t) plan->numChunks = numChunks;
            if (t < numUnique)
            {
                const unsigned eid = gs.plan.lptExp[t];
                const unsigned pBase = gs.plan.off[eid];
#pragma unroll 1
                for (unsigned m = 0; m < 3u; ++m)
                {
                    const Pointers ep = lookUpMatrixGrouped(bankAddr, eid, m);
                    plan->uniquePayload[t][m] = ep.payload;
                    plan->uniqueExponent[t][m] = ep.exponent;
                }
                for (unsigned ci = 0; ci < nChunks; ++ci)
                {
                    const unsigned pIdx = pBase + ci * WideGroupScratch::kChunkRows;
                    const unsigned rem = lptCnt - ci * WideGroupScratch::kChunkRows;
                    const unsigned cnt = rem < WideGroupScratch::kChunkRows ? rem : WideGroupScratch::kChunkRows;
                    plan->chunkExpert[chunkBase + ci] = t;
                    plan->chunkCount[chunkBase + ci] = cnt;
#pragma unroll
                    for (unsigned r = 0; r < WideGroupScratch::kChunkRows; ++r)
                        plan->chunkPairs[chunkBase + ci][r] = (r < cnt) ? gs.plan.pairTmp[pIdx + r] : 0u;
                }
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

        /** @brief Low-register exact K32 contribution for 1 row (streams SMEM input 1 word at a time). */
        __device__ __forceinline__ float contrib1(const unsigned (&in0)[8], float s0, int4 packed, unsigned exponent)
        {
            constexpr unsigned lo = 0x03020100u, hi = 0x0c080604u;
            const unsigned data[4] = {unsigned(packed.x), unsigned(packed.y), unsigned(packed.z), unsigned(packed.w)};
            int pos0 = 0, neg0 = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const unsigned idx = data[j >> 1] >> ((j & 1) * 16);
                unsigned pos, neg;
                asm("prmt.b32 %0,%1,%2,%3;" : "=r"(pos) : "r"(lo), "r"(hi), "r"(idx));
                asm("prmt.b32 %0,%1,%2,%3;" : "=r"(neg) : "r"(lo), "r"(hi), "r"(idx ^ 0x8888u));
                const int a0 = static_cast<int>(in0[j]);
                pos0 = __dp4a(a0, int(pos), pos0);
                neg0 = __dp4a(a0, int(neg), neg0);
            }
            return ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kMX>(
                pos0 - neg0, 0, s0, ::llaminar2::mxfp4::powerOfTwoBF16Word(static_cast<std::uint8_t>(exponent)),
                0, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
        }

        /** @brief Streaming load of a single-use MXFP4 weight packet (evicts first from L1/L2 to preserve activations in H100's 50 MB L2). */
        __device__ __forceinline__ int4 loadWeightStream16(const int4 *p)
        {
            int4 v;
            asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
            return v;
        }

        /** @brief Fine-grained 32-col Gate or Up tile: UNROLL=4 streaming MLP, zero SMEM weight bounce, 1x weight load for c<=8 rows. */

        /** @brief Low-register exact K32 contribution for up to 4 rows sharing one decoded MXFP4 weight packet (2-row inner pair avoids spilling). */
        template <unsigned KBlocks>
        __device__ __forceinline__ void accum4(const unsigned (&input)[WideGroupScratch::kChunkRows][KBlocks][8],
            const float (&scale)[WideGroupScratch::kChunkRows][KBlocks], unsigned rb, unsigned c, unsigned k,
            int4 packed, unsigned exponent, float &a0, float &a1, float &a2, float &a3)
        {
            constexpr unsigned lo = 0x03020100u, hi = 0x0c080604u;
            const auto ew = ::llaminar2::mxfp4::powerOfTwoBF16Word(static_cast<std::uint8_t>(exponent));
            const unsigned d0 = unsigned(packed.x), d1 = unsigned(packed.y), d2 = unsigned(packed.z), d3 = unsigned(packed.w);
            const auto one = [&](unsigned r, float &acc) {
                if (r >= c) return;
                int p = 0, n = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const unsigned word = (j < 4) ? ((j < 2) ? d0 : d1) : ((j < 6) ? d2 : d3);
                    const unsigned idx = word >> ((j & 1) * 16);
                    unsigned pos, neg;
                    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(pos) : "r"(lo), "r"(hi), "r"(idx));
                    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(neg) : "r"(lo), "r"(hi), "r"(idx ^ 0x8888u));
                    const int x = int(input[r][k][j]);
                    p = __dp4a(x, int(pos), p);
                    n = __dp4a(x, int(neg), n);
                }
                acc = __fadd_rn(acc, ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kMX>(p - n, 0, scale[r][k], ew, 0, 0u, 0, 0, 0, 0u, 0, 0, 0, 0));
            };
            one(rb + 0u, a0);
            one(rb + 1u, a1);
            one(rb + 2u, a2);
            one(rb + 3u, a3);
        }

        /** @brief Fine-grained 32-col Gate or Up tile: UNROLL=4 streaming MLP, zero SMEM weight bounce, 1x weight load for c<=8 rows. */
        __device__ __forceinline__ void gateOrUpTileGrouped(const Pointers &mat, unsigned c, GroupedScratch &gs,
            float (&outBuf)[WideGroupScratch::kChunkRows][32])
        {
            const Plane w = plane(mat);
            const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u;
            const unsigned col = (parkedU32(gs.job) & 31u) * 32u + lane;
            if (c == 1u)
            {
#pragma unroll 1
                for (unsigned half = 0u; half < 2u; ++half)
                {
                    const unsigned part = warp + half * 8u, kBase = part * 8u;
                    float ps = 0.f;
#pragma unroll 1
                    for (unsigned h = 0u; h < 2u; ++h)
                    {
                        const unsigned k = kBase + h * 4u;
                        const std::size_t off = std::size_t(k) * kMiddlePitch + col;
                        const int4 p0 = loadWeightStream16(w.payload + off);
                        const int4 p1 = loadWeightStream16(w.payload + off + kMiddlePitch);
                        const int4 p2 = loadWeightStream16(w.payload + off + 2u * kMiddlePitch);
                        const unsigned e0 = __ldg(w.exponent + off);
                        const unsigned e1 = __ldg(w.exponent + off + kMiddlePitch);
                        const unsigned e2 = __ldg(w.exponent + off + 2u * kMiddlePitch);
                        ps = __fadd_rn(ps, contrib1(gs.gu.input[0][k], gs.gu.scale[0][k], p0, e0));
                        const int4 p3 = loadWeightStream16(w.payload + off + 3u * kMiddlePitch);
                        const unsigned e3 = __ldg(w.exponent + off + 3u * kMiddlePitch);
                        ps = __fadd_rn(ps, contrib1(gs.gu.input[0][k + 1u], gs.gu.scale[0][k + 1u], p1, e1));
                        ps = __fadd_rn(ps, contrib1(gs.gu.input[0][k + 2u], gs.gu.scale[0][k + 2u], p2, e2));
                        ps = __fadd_rn(ps, contrib1(gs.gu.input[0][k + 3u], gs.gu.scale[0][k + 3u], p3, e3));
                    }
                    gs.gu.part1[part][lane] = ps;
                }
                __syncthreads();
                if (t < 32u)
                {
                    float v = 0.f;
#pragma unroll
                    for (int part = 0; part < 16; ++part) v = ::moe_accumulate_rn(v, gs.gu.part1[part][t]);
                    outBuf[0][t] = v;
                }
                __syncthreads();
                return;
            }
#pragma unroll 1
            for (unsigned half = 0u; half < 2u; ++half)
            {
                const unsigned part = warp + half * 8u, kBase = part * 8u;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 1
                for (unsigned h = 0u; h < 2u; ++h)
                {
                    const unsigned k = kBase + h * 4u;
                    const std::size_t off = std::size_t(k) * kMiddlePitch + col;
                    const int4 p0 = loadWeightStream16(w.payload + off);
                    const int4 p1 = loadWeightStream16(w.payload + off + kMiddlePitch);
                    const unsigned e0 = __ldg(w.exponent + off);
                    const unsigned e1 = __ldg(w.exponent + off + kMiddlePitch);
                    accum4<128>(gs.gu.input, gs.gu.scale, 0u, c, k, p0, e0, a0, a1, a2, a3);
                    const int4 p2 = loadWeightStream16(w.payload + off + 2u * kMiddlePitch);
                    const unsigned e2 = __ldg(w.exponent + off + 2u * kMiddlePitch);
                    accum4<128>(gs.gu.input, gs.gu.scale, 0u, c, k + 1u, p1, e1, a0, a1, a2, a3);
                    const int4 p3 = loadWeightStream16(w.payload + off + 3u * kMiddlePitch);
                    const unsigned e3 = __ldg(w.exponent + off + 3u * kMiddlePitch);
                    accum4<128>(gs.gu.input, gs.gu.scale, 0u, c, k + 2u, p2, e2, a0, a1, a2, a3);
                    accum4<128>(gs.gu.input, gs.gu.scale, 0u, c, k + 3u, p3, e3, a0, a1, a2, a3);
                }
                if (0u < c) gs.gu.part[0u][warp][lane] = a0;
                if (1u < c) gs.gu.part[1u][warp][lane] = a1;
                if (2u < c) gs.gu.part[2u][warp][lane] = a2;
                if (3u < c) gs.gu.part[3u][warp][lane] = a3;
                __syncthreads();
                if (const unsigned rw = t >> 5; rw < c)
                {
                    float v = half ? outBuf[rw][lane] : 0.f;
#pragma unroll
                    for (unsigned p = 0u; p < 8u; ++p) v = ::moe_accumulate_rn(v, gs.gu.part[rw][p][lane]);
                    outBuf[rw][lane] = v;
                }
                __syncthreads();
            }
        }

        /** @brief Warp-K-outer Down sweep (256 cols/job): UNROLL=4 streaming MLP, zero SMEM weight bounce, 1x weight load for c<=8 rows. */
        __device__ __forceinline__ void executeDownJobGrouped(const Plane &w, unsigned c,
            WideGroupScratch *plan, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x;
            const unsigned cj = parkedU32(gs.job);
            const unsigned col = (cj & 15u) * 256u + t;
            const unsigned chNow = cj >> 4;
            if (c == 1u)
            {
                float acc = 0.f;
#pragma unroll 1
                for (unsigned pair = 0u; pair < 8u; ++pair)
                {
                    const unsigned k = pair * 4u;
                    const std::size_t off = std::size_t(k) * 4096u + col;
                    const int4 p0 = loadWeightStream16(w.payload + off);
                    const int4 p1 = loadWeightStream16(w.payload + off + 4096u);
                    const int4 p2 = loadWeightStream16(w.payload + off + 8192u);
                    const unsigned e0 = __ldg(w.exponent + off);
                    const unsigned e1 = __ldg(w.exponent + off + 4096u);
                    const unsigned e2 = __ldg(w.exponent + off + 8192u);
                    const float a0 = __fadd_rn(0.f, contrib1(gs.dn.input[0][k], gs.dn.scale[0][k], p0, e0));
                    const int4 p3 = loadWeightStream16(w.payload + off + 12288u);
                    const unsigned e3 = __ldg(w.exponent + off + 12288u);
                    acc = ::moe_accumulate_rn(acc, __fadd_rn(a0, contrib1(gs.dn.input[0][k + 1u], gs.dn.scale[0][k + 1u], p1, e1)));
                    const float a2 = __fadd_rn(0.f, contrib1(gs.dn.input[0][k + 2u], gs.dn.scale[0][k + 2u], p2, e2));
                    acc = ::moe_accumulate_rn(acc, __fadd_rn(a2, contrib1(gs.dn.input[0][k + 3u], gs.dn.scale[0][k + 3u], p3, e3)));
                }
                const unsigned pair = plan->chunkPairs[chNow][0];
                plan->downRoutes[pair >> 3][pair & 7u][col] = acc;
                return;
            }
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 1
            for (unsigned h = 0u; h < 8u; ++h)
            {
                const unsigned k = h * 4u;
                const std::size_t off = std::size_t(k) * 4096u + col;
                const int4 p0 = loadWeightStream16(w.payload + off);
                const int4 p1 = loadWeightStream16(w.payload + off + 4096u);
                const unsigned e0 = __ldg(w.exponent + off);
                const unsigned e1 = __ldg(w.exponent + off + 4096u);
                float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
                accum4<32>(gs.dn.input, gs.dn.scale, 0u, c, k, p0, e0, t0, t1, t2, t3);
                const int4 p2 = loadWeightStream16(w.payload + off + 8192u);
                const unsigned e2 = __ldg(w.exponent + off + 8192u);
                accum4<32>(gs.dn.input, gs.dn.scale, 0u, c, k + 1u, p1, e1, t0, t1, t2, t3);
                a0 = ::moe_accumulate_rn(a0, t0); a1 = ::moe_accumulate_rn(a1, t1); a2 = ::moe_accumulate_rn(a2, t2); a3 = ::moe_accumulate_rn(a3, t3);
                const int4 p3 = loadWeightStream16(w.payload + off + 12288u);
                const unsigned e3 = __ldg(w.exponent + off + 12288u);
                t0 = 0.f; t1 = 0.f; t2 = 0.f; t3 = 0.f;
                accum4<32>(gs.dn.input, gs.dn.scale, 0u, c, k + 2u, p2, e2, t0, t1, t2, t3);
                accum4<32>(gs.dn.input, gs.dn.scale, 0u, c, k + 3u, p3, e3, t0, t1, t2, t3);
                a0 = ::moe_accumulate_rn(a0, t0); a1 = ::moe_accumulate_rn(a1, t1); a2 = ::moe_accumulate_rn(a2, t2); a3 = ::moe_accumulate_rn(a3, t3);
            }
            if (0u < c) { const unsigned p = plan->chunkPairs[chNow][0u]; plan->downRoutes[p >> 3][p & 7u][col] = a0; }
            if (1u < c) { const unsigned p = plan->chunkPairs[chNow][1u]; plan->downRoutes[p >> 3][p & 7u][col] = a1; }
            if (2u < c) { const unsigned p = plan->chunkPairs[chNow][2u]; plan->downRoutes[p >> 3][p & 7u][col] = a2; }
            if (3u < c) { const unsigned p = plan->chunkPairs[chNow][3u]; plan->downRoutes[p >> 3][p & 7u][col] = a3; }
        }

        template <class Experts>
        __device__ __forceinline__ void execute(const PackedDecodePostArguments *table, Bank *banks, WideGroupScratch *plan, unsigned rows, GroupedScratch &gs)
        {
            const unsigned t = threadIdx.x, b = blockIdx.x, G = gridDim.x;
            flow::require([&] {
                return rows >= 1u && rows <= WideGroupScratch::kMaxRows && G >= Rows::kGrid &&
                    admitsPostAttentionArguments(table[0], Rows::kGrid) && (Experts::kPlaced || !table[0].routes.selection.hashTable);
            });
            const unsigned tag = flow::launchTag(banks[0].signals);
            const flow::Phase phase{banks[0].signals, tag};
            if (!t)
            {
                gs.ticket[0] = b;
                gs.ticket[1] = tag;
                if (b == gridDim.x - 1u) gs.profT[0] = postTimerNs();
            }
            phase.arrive(Opened);

            const bool stripeBlock = b >= Rows::kFirstStripe && b < Rows::kFirstRouter;
            const bool routerBlock = b >= Rows::kFirstRouter && b < Rows::kFirstSingle;
            const bool singleBlock = b >= Rows::kFirstSingle && b < Rows::kFirstSingle + Rows::kKinds * Rows::kMaxRows;
            constexpr unsigned kExtraStreamStart = Rows::kFirstSingle + Rows::kKinds * Rows::kMaxRows;
            const unsigned extraStreamRows = (G > kExtraStreamStart + 1u) ? min(4u, (G - 1u - kExtraStreamStart) / residual::kWorkers) : 0u;
            const unsigned streamParallelRows = Rows::kMaxRows + extraStreamRows; // 12 rows in parallel on H100 (528 blocks)!
            const unsigned stripe = b - Rows::kFirstStripe;
            const bool extraStreamBlock = extraStreamRows > 0u && b >= kExtraStreamStart && b < kExtraStreamStart + extraStreamRows * residual::kWorkers;
            const unsigned streamSlot = stripeBlock ? stripe : (extraStreamBlock ? (Rows::kMaxRows * residual::kWorkers + (b - kExtraStreamStart)) : ~0u);
            const bool streamBlock = streamSlot < residual::kWorkers * min(rows, streamParallelRows);

            // ---- Preload shared weights / router rows + gain
            if (stripeBlock && !streamBlock) holdSharedGateUpGrouped(table[0], stripe, gs);
            else if (routerBlock)
            {
                holdRouterRowsGrouped(table[0].routerGate, (b - Rows::kFirstRouter) * kRowsPerRouter, gs);
#pragma unroll
                for (unsigned j = 0; j < 16; ++j) gs.router.gain[t + 256u * j] = table[0].read.gain[t + 256u * j];
            }

            // ---- Residual stream updates (wave-looped over up to 12 rows in parallel!)
            if (streamBlock)
            {
#pragma unroll 1
                for (unsigned row = streamSlot / residual::kWorkers; row < rows; row += streamParallelRows)
                {
                    const unsigned bb = parkedU32(gs.ticket[0]);
                    const unsigned ss = (bb < Rows::kFirstRouter) ? (bb - Rows::kFirstStripe) : (Rows::kMaxRows * residual::kWorkers + (bb - kExtraStreamStart));
                    const unsigned worker = ss % residual::kWorkers;
                    const auto &a = table[row];
                    residualUpdateGrouped(a.output.hc, static_cast<const float *>(a.mix.floatingWeights), worker, gs.residual, residual::Arriving{a.output.sum, a.output.hc.block});
                    residualMixGrouped(static_cast<const float *>(a.mix.floatingWeights), banks[row].residual, tag, worker, gs.residual);
                    residualCollapseGrouped(a.read, banks[row].residual, tag, worker, gs.residual);
                    if (row < streamParallelRows) phase.arrive(HiddenWave1);
                    phase.arrive(Hidden);
                }
                if (stripeBlock) holdSharedGateUpGrouped(table[0], parkedU32(gs.ticket[0]) - Rows::kFirstStripe, gs);
            }

            // ---- Router scoring (overlaps wave-1 scoring with residual wave 2!)
            if (routerBlock)
            {
                const unsigned wave1 = min(rows, streamParallelRows);
                phase.await(HiddenWave1, residual::kWorkers * wave1);
#pragma unroll 1
                for (unsigned row = 0; row < wave1; ++row)
                    scoreRowsGrouped(table[row].read, (parkedU32(gs.ticket[0]) - Rows::kFirstRouter) * kRowsPerRouter, banks[row], tag, gs);
                if (wave1 < rows)
                {
                    phase.await(Hidden, residual::kWorkers * rows);
#pragma unroll 1
                    for (unsigned row = wave1; row < rows; ++row)
                        scoreRowsGrouped(table[row].read, (parkedU32(gs.ticket[0]) - Rows::kFirstRouter) * kRowsPerRouter, banks[row], tag, gs);
                }
            }

            // ---- Single-block roles (Ranker, Packers, Coefficients, SwiGLU)
            if (singleBlock)
            {
                const unsigned single = b - Rows::kFirstSingle, kind = single / Rows::kMaxRows, baseRow = single % Rows::kMaxRows;
                if (kind == Rows::kRanker)
                {
#pragma unroll 1
                    for (unsigned row = baseRow; row < rows; row += Rows::kMaxRows)
                    {
                        const auto &a = table[row];
                        if (!Experts::kPlaced || !a.routes.selection.hashTable)
                        {
                            const float bias = expertBias(a.routes);
                            float x[1];
                            flow::collect(x, tag, [&](unsigned) { return banks[row].logit + t; });
                            selectTeam(a.routes, gs.rank.team, bias, x[0], [] {});
                        }
                        else
                        {
                            float x[1];
                            flow::collect(x, tag, [&](unsigned) { return banks[row].logit + t; });
                            a.routes.logits[t] = x[0];
                            __syncthreads();
                            pa::routing::transformScoredRouterRow<pa::routing::ScoredRouterRanking::WarpTournament>(a.routes.logits, 0, a.routes.selection, gs.rank.routing.scored);
                            __syncthreads();
                            pa::routing::publishOriginalRouterTopKRow(a.routes.logits, a.routes.selection.experts, a.routes.selection.topK, true, gs.rank.routing.selected,
                                [&](int k, int expert, float probability) {
                                    a.routes.ids[k] = static_cast<float>(expert);
                                    a.routes.weights[k] = a.routes.routeScale == 1.f ? probability : __fmul_rn(probability, a.routes.routeScale);
                                });
                        }
                        phase.arrive(Ranked);
                    }
                    if constexpr (Experts::kPlaced)
                    {
                        phase.await(Ranked, rows);
#pragma unroll 1
                        for (unsigned row = baseRow; row < rows; row += Rows::kMaxRows)
                        {
                            const auto &a = table[row];
                            const auto held = rank_experts::plan_body::acquire(a.experts.routes);
                            rank_experts::plan_body::publishWarps(a.experts.routes, held, gs.rank.selected, [](int, const void *, const auto &) {});
                        }
                    }
                }
                else if (kind < Rows::kCoefficients)
                {
                    const unsigned packer = kind - Rows::kFirstPacker;
                    phase.await(Hidden, residual::kWorkers * rows);
#pragma unroll 1
                    for (unsigned row = baseRow; row < rows; row += Rows::kMaxRows)
                    {
                        const auto &a = table[row];
                        float gain[4];
#pragma unroll
                        for (unsigned i = 0; i < 4; ++i) gain[i] = a.read.gain[(packer * 8u + (t >> 5)) * 128u + (t & 31u) + i * 32u];
                        packHiddenGrouped(a, banks[row], gain, packer, gs);
                        phase.arrive(Packed);
                    }
                    if (kind == Rows::kSwiGLU)
                    {
                        phase.await(SharedGates, kStripes);
#pragma unroll 1
                        for (unsigned row = baseRow; row < rows; row += Rows::kMaxRows)
                        {
                            const auto waveCtx = post_attention_rows::waveOf(table[row], banks[row]);
                            const shared_fp8::SharedDownInput live(waveCtx.gate);
                            packSharedRow(waveCtx, live);
                            phase.arrive(SharedRow);
                        }
                    }
                }
                else if (kind == Rows::kCoefficients)
                {
#pragma unroll 1
                    for (unsigned row = baseRow; row < rows; row += Rows::kMaxRows)
                    {
                        const auto &a = table[row];
                        residual::finish(a.read, banks[row].residual, tag, a.mix.output, gs.pack.fold);
                        if (a.output.sum.endpoints) ::llaminar2::cuda::inline_rank_sum::retire(a.output.sum, 4096u);
                        phase.arrive(Coefficients);
                        phase.await(Hidden, residual::kWorkers * rows);
                        publishHiddenGrouped(a.read, banks[row].residual, gs.pack.fold[0]);
                    }
                }
            }

            // ---- Dedicated idle planner block (G - 1) builds unique-expert dedup plan immediately after Ranked
            if (b == gridDim.x - 1u)
            {
                phase.await(Ranked, rows);
                buildGroupPlan<Experts>(table, rows, plan, gs);
                if (!t) gs.profT[1] = postTimerNs();
                phase.arrive(Grouped);
                phase.await(Opened, G);
                phase.close();
            }

            // ---- Shared Gate/Up + Shared Down on stripe blocks (non-stripe blocks start Routed Gate+Up concurrently!)
            if (stripeBlock)
            {
                phase.await(Packed, kPackers * rows);
                held_columns::awaitAllBut<0>();
                __syncthreads();
                const unsigned col = (parkedU32(gs.ticket[0]) - Rows::kFirstStripe) * 8u;
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                {
                    const auto wave = post_attention_rows::waveOf(table[row], banks[row]);
                    const auto own = requestHeld<4096>(wave.activationCodes, wave.activationScales, wave.gateUpExponents + (col / 64u) * 32u);
                    projectHeldGrouped<4096>(gs.shared.panel, own, gs.shared.gateUp, (col & 64u ? wave.up : wave.gate) + (col / 128u) * 64u + col % 64u);
                }
                flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.arrive(SharedGates);
                holdSharedDownGrouped(table[0], parkedU32(gs.ticket[0]) - Rows::kFirstStripe, gs);
                flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.await(SharedRow, rows);
                held_columns::awaitAllBut<0>();
                __syncthreads();
                const unsigned downCol = (parkedU32(gs.ticket[0]) - Rows::kFirstStripe) * 16u;
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                {
                    const auto wave = post_attention_rows::waveOf(table[row], banks[row]);
                    const shared_fp8::SharedDownInput live(wave.gate);
                    const auto own = requestHeld<1024>(live.codes, live.scales, wave.downExponents + (downCol / 128u) * 8u);
                    projectHeldGrouped<1024>(gs.shared.panel, own, gs.shared.sharedDown, table[row].sharedFloating.output + downCol);
                }
                flow::Phase{banks[0].signals, parkedU32(gs.ticket[1])}.arrive(SharedOut);
            }

            // ---- Phase 1: Fine-grained 32-col Fused Routed Gate+Up across ALL gridDim.x blocks (32 jobs/chunk, R=1..4)
            {
                const flow::Phase p{banks[0].signals, parkedU32(gs.ticket[1])};
                p.awaitBoth(Grouped, 1u, Packed, kPackers * rows);
                const unsigned totalJobs = plan->numChunks * 32u;
                if (!t) gs.lastChunk = ~0u;
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    if (!t) gs.job = atomicAdd(p.counter(Dealt), 1u);
                    __syncthreads();
                    const unsigned j = parkedU32(gs.job);
                    if (j >= totalJobs) break;
                    const unsigned chunk = j >> 5;
                    if (parkedU32(gs.lastChunk) != chunk)
                    {
                        const unsigned cLoad = plan->chunkCount[chunk];
#pragma unroll 1
                        for (unsigned r = 0u; r < cLoad; ++r)
                        {
                            const unsigned rowIdx = plan->chunkPairs[chunk][r] >> 3;
                            const HiddenPart h = requestHidden(table[rowIdx]);
                            stagePacket(h.half, t & 1u, gs.gu.input[r][t >> 1]);
                            if (t < 128u) gs.gu.scale[r][t] = h.scale;
                        }
                        if (!t) gs.lastChunk = chunk;
                        __syncthreads();
                    }
                    {
                        const unsigned cj = parkedU32(gs.job), ch = cj >> 5, u = plan->chunkExpert[ch], c = plan->chunkCount[ch];
                        gateOrUpTileGrouped(Pointers{plan->uniquePayload[u][0], plan->uniqueExponent[u][0]}, c, gs, gs.gu.gate);
                    }
                    {
                        const unsigned cj = parkedU32(gs.job), ch = cj >> 5, u = plan->chunkExpert[ch], c = plan->chunkCount[ch];
                        gateOrUpTileGrouped(Pointers{plan->uniquePayload[u][1], plan->uniqueExponent[u][1]}, c, gs, gs.gu.up);
                        if (const unsigned rw = t >> 5, lane = t & 31u; rw < c)
                        {
                            const unsigned pair = plan->chunkPairs[ch][rw];
                            const auto &ro = table[pair >> 3].experts.routed;
                            const std::size_t off = std::size_t(pair & 7u) * 1024u + (cj & 31u) * 32u;
                            rank_experts::publishExpertDecodeSwiGLUK32(gs.gu.gate[rw][lane], gs.gu.up[rw][lane],
                                ro.codes + off, ro.scales + off / 32u, int(lane), ro.operandLimit);
                        }
                        __syncthreads();
                    }
                }
                p.arrive(GateUpDone);
            }

            // ---- Phase 2: Warp-K-Outer Routed Down across ALL gridDim.x blocks (256 cols/job, R=1..4)
            {
                const flow::Phase p{banks[0].signals, parkedU32(gs.ticket[1])};
                p.await(GateUpDone, G);
                if (!t && parkedU32(gs.ticket[0]) == G - 1u) gs.profT[2] = postTimerNs();
                const unsigned totalDown = plan->numChunks * 16u;
                if (!t) gs.lastChunk = ~0u;
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    if (!t) gs.job = atomicAdd(p.counter(DownDealt), 1u);
                    __syncthreads();
                    const unsigned j = parkedU32(gs.job);
                    if (j >= totalDown) break;
                    const unsigned chunk = j >> 4;
                    if (parkedU32(gs.lastChunk) != chunk)
                    {
                        const unsigned cLoad = plan->chunkCount[chunk];
                        const unsigned lt = t & 63u;
#pragma unroll 1
                        for (unsigned rBase = 0u; rBase < cLoad; rBase += 4u)
                        {
                            const unsigned rIdx = rBase + (t >> 6);
                            if (rIdx < cLoad)
                            {
                                const unsigned pair = plan->chunkPairs[chunk][rIdx];
                                const auto &ro = table[pair >> 3].experts.routed;
                                const unsigned slot = pair & 7u;
                                const int4 half = load16(reinterpret_cast<const int4 *>(ro.codes + std::size_t(slot) * 1024u) + lt);
                                stagePacket(half, lt & 1u, gs.dn.input[rIdx][lt >> 1]);
                                if (lt < 32u) gs.dn.scale[rIdx][lt] = ro.scales[slot * 32u + lt];
                            }
                        }
                        if (!t) gs.lastChunk = chunk;
                        __syncthreads();
                    }
                    {
                        const unsigned cj = parkedU32(gs.job), ch = cj >> 4, u = plan->chunkExpert[ch], c = plan->chunkCount[ch];
                        const Plane w = plane(Pointers{plan->uniquePayload[u][2], plan->uniqueExponent[u][2]});
                        executeDownJobGrouped(w, c, plan, gs);
                        __syncthreads();
                    }
                }
                p.arrive(DownDone);
            }

            // ---- Phase 3: Exact router-rank fold + shared add + inline P2P send (L2-resident, 256 cols/job)
            {
                const flow::Phase p{banks[0].signals, parkedU32(gs.ticket[1])};
                p.await(DownDone, G);
                if (!t && parkedU32(gs.ticket[0]) == G - 1u) gs.profT[3] = postTimerNs();
                p.awaitBoth(SharedOut, kStripes, Coefficients, rows);
                const unsigned totalFold = rows * 16u;
#pragma unroll 1
                for (;;)
                {
                    if (!t) gs.job = atomicAdd(p.counter(FoldDealt), 1u);
                    __syncthreads();
                    const unsigned j = parkedU32(gs.job);
                    if (j >= totalFold) break;
                    const unsigned row = j >> 4, colBlock = j & 15u, col = colBlock * 256u + t;
                    const auto &a = table[row];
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
                if (!t && parkedU32(gs.ticket[0]) == G - 1u && rows <= 32u)
                {
                    const unsigned long long t4 = postTimerNs();
                    auto &acc = g_postProf[rows];
                    acc[0] += 1ull;
                    acc[1] += gs.profT[1] - gs.profT[0];
                    acc[2] += gs.profT[2] - gs.profT[1];
                    acc[3] += gs.profT[3] - gs.profT[2];
                    acc[4] += t4 - gs.profT[3];
                    acc[5] += t4 - gs.profT[0];
                    acc[6] += plan->numUnique;
                    acc[7] += plan->numChunks;
                }
            }
        }
    } // namespace post_attention_grouped

    extern "C" void llaminarDumpPostProf(int ordinal)
    {
        unsigned long long host[33][8] = {};
        if (cudaMemcpyFromSymbol(host, post_attention_grouped::g_postProf, sizeof(host)) != cudaSuccess) return;
        for (unsigned r = 0; r <= 32u; ++r)
        {
            if (!host[r][0]) continue;
            const double inv = 1.0 / (1000.0 * static_cast<double>(host[r][0]));
            std::fprintf(stderr, "[DSV4_POST_PROF] dev=%d rows=%u cnt=%llu uniq=%.1f ch=%.1f pre=%.1f gu=%.1f dn=%.1f fold=%.1f tot=%.1f us (x43=%.2f ms)\n",
                ordinal, r, host[r][0],
                static_cast<double>(host[r][6]) / static_cast<double>(host[r][0]),
                static_cast<double>(host[r][7]) / static_cast<double>(host[r][0]),
                static_cast<double>(host[r][1]) * inv, static_cast<double>(host[r][2]) * inv,
                static_cast<double>(host[r][3]) * inv, static_cast<double>(host[r][4]) * inv,
                static_cast<double>(host[r][5]) * inv, static_cast<double>(host[r][5]) * inv * 43.0 / 1000.0);
        }
        std::fflush(stderr);
    }

    /** @brief 4-CTA/SM grouped unique-expert post-attention megakernel for 4..32 target rows. */
    __global__ __launch_bounds__(decode_flow::kThreads, post_attention_grouped::kGroupedResidents) void postAttentionGroupedRowsFlowKernel(
        const PackedDecodePostArguments *table, decode_flow::PostAttentionBank *banks, WideGroupScratch *plan, unsigned rows)
    {
        visitGrid<GridRegion::Post>(table[0].visit, rows);
        __shared__ post_attention_grouped::GroupedScratch scratch;
        post_attention_grouped::execute<post_attention_flow::PlacedExperts>(table, banks, plan, rows, scratch);
    }

    /** @brief 4-CTA/SM grouped unique-expert post-attention megakernel for batched DSpark draft layers. */
    __global__ __launch_bounds__(decode_flow::kThreads, post_attention_grouped::kGroupedResidents) void postAttentionGroupedDraftRowsFlowKernel(
        const PackedDecodePostArguments *table, decode_flow::PostAttentionBank *banks, WideGroupScratch *plan, unsigned rows)
    {
        visitGrid<GridRegion::Post>(table[0].visit, rows);
        __shared__ post_attention_grouped::GroupedScratch scratch;
        post_attention_grouped::execute<post_attention_flow::StaticExpertTable>(table, banks, plan, rows, scratch);
    }
}
} // namespace llaminar2::deepseek4::cuda
