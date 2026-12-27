#pragma once

#include "CUDADeepSeekV4IndexerFP8Tile.cuh"
#include "CUDADeepSeekV4CountedPreAttention.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4ShortlistStripe.cuh"

namespace llaminar2::deepseek4::cuda::indexer_fp8
{
inline constexpr unsigned kQueryGroup = 4;
inline constexpr unsigned kThreads = 128 * kQueryGroup;
inline constexpr unsigned kKeys = 64;
inline constexpr unsigned kQueryBytes = 64 * 128;

inline constexpr unsigned kGroupRows = 2; ///< Query rows resident per warpgroup.
inline constexpr unsigned kIssueRows = 2; ///< Query rows per WGMMA issue (one N = 64 * kIssueRows B operand).
/** @brief Participant-local scratch of the row-group owner; reused by the selector after the grid join. */
inline constexpr unsigned kRoundTiles = 8; ///< Key tiles staged per CTA join.
template<unsigned Groups> struct alignas(1024) GroupStorage
{
    std::uint8_t keys[kRoundTiles][kKeys * 128];
    std::uint8_t query[Groups][kGroupRows * kQueryBytes];
    float scales[kRoundTiles][kKeys];
    float weights[Groups][kGroupRows][64];
};
using GroupBank = GroupStorage<kQueryGroup>;
inline constexpr unsigned kGroupSharedBytes = sizeof(GroupBank);
using GroupDot = cute::SM90::GMMA::MMA_64x128x32_F32E4M3E4M3_SS_TN<>;
template<std::size_t... I>
__device__ __forceinline__ void issueGroup(std::uint64_t a, std::uint64_t b, float (&v)[32 * kIssueRows],
                                           bool accumulate, std::index_sequence<I...>)
{
    GroupDot::fma(a, b, v[I]..., accumulate ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero);
}

/** @brief Convert a float-head image once into the swizzled per-row score operand. */
__device__ __forceinline__ void prepareGroupQuery(const IndexerTopKArgs &args, unsigned row, GroupBank &bank)
{
    const unsigned tid = threadIdx.x;
    auto *query = const_cast<float *>(args.query) + std::size_t(row) * kQueryBytes;
    static_assert(kQueryBytes == IndexQuerySlot::codeBytes);
    // Only a FloatHeads producer reaches this in-place conversion.
    for (unsigned h = tid / 32; h < 64; h += kThreads / 32)
        stageQueryHead(query + h * 128, 1.0f, h, tid % 32, bank.query[0], bank.weights[0][0]); // weights := scales
    __syncthreads();
    auto *dst = reinterpret_cast<uint4 *>(query);
    const auto *src = reinterpret_cast<const uint4 *>(bank.query[0]);
    for (unsigned i = tid; i < kQueryBytes / sizeof(uint4); i += kThreads)
        dst[i] = src[i];
    if (tid < IndexQuerySlot::heads)
        reinterpret_cast<float *>(reinterpret_cast<std::uint8_t *>(query) + IndexQuerySlot::scaleOffset)[tid] = bank.weights[0][0][tid];
    __syncthreads();
}

/**
 * @brief Score one pass span. A CTA owns Groups * kGroupRows consecutive prepared rows and walks their causal key tiles.
 * @param base First chunk row of the pass; @p span its competitive part. Scores keep the pass-slab layout.
 */
template<unsigned Groups>
__device__ __forceinline__ void scoreRowGroups(const IndexerTopKArgs &args, unsigned start, unsigned base,
    unsigned skipped, unsigned spanRows, unsigned pitch, GroupStorage<Groups> &bank, const ShortlistStripe &stripe)
{
    static_assert(Groups == 2 || Groups == kQueryGroup);
    constexpr unsigned G = Groups * kGroupRows;
    // Avoid holding coordinates across the long-lived cooperative joins.
    constexpr bool joined = Groups == 2;
    const unsigned tid = joined ? pre_attention::thread() : threadIdx.x, wg = tid / 128u, lane = tid % 128u;
    const unsigned h = (lane & 3u) * 2u, slot = (lane / 32u) * 16u + (lane % 32u) / 4u;
    for (unsigned r = (joined ? pre_attention::block() : blockIdx.x) * G; r < spanRows;
         r += (joined ? pre_attention::stride() : gridDim.x) * G)
    {
        const unsigned count = min(G, spanRows - r);
        const unsigned first = joined && args.stripeDegree ? stripe.query(base+r) : base + skipped + r;
#pragma unroll
        for (unsigned q = 0; q < kGroupRows; ++q)
        {
            const unsigned g = wg * kGroupRows + q;
            auto *dst = reinterpret_cast<uint4 *>(bank.query[wg] + q * kQueryBytes);
            const auto *src = reinterpret_cast<const uint4 *>(args.query) + std::size_t(first + min(g, count - 1u)) * (IndexQuerySlot::strideBytes / sizeof(uint4));
            // A dead tail row receives defined zero operands; its scores are never published.
            for (unsigned i = lane; i < 512u; i += 128u) dst[i] = g < count ? src[i] : make_uint4(0u, 0u, 0u, 0u);
            if (lane < 64u)
                bank.weights[wg][q][lane] = g < count ? (args.weights[std::size_t(first + g) * 64u + lane] * args.weightScale) *
                    reinterpret_cast<const float *>(reinterpret_cast<const std::uint8_t *>(args.query) +
                        std::size_t(first + g) * IndexQuerySlot::strideBytes + IndexQuerySlot::scaleOffset)[lane] : 0.f;
        }
        const unsigned extent = min((start + first + count) / 4u, static_cast<unsigned>(args.poolRows));
        for (unsigned round = 0; round < extent; round += kRoundTiles * kKeys)
        {
            for (unsigned i = tid; i < kRoundTiles * kKeys * 16u; i += Groups * 128u)
            {
                const unsigned k = i / 16u, tile = k / kKeys;
                if (round + tile * kKeys >= extent) break; // tiles past the causal extent are neither staged nor scored
                stageSelectorKey(round + k < extent ? args.paged.entry(args.pool, round + k, kHopperIndexerFormat.entryBytes()) : nullptr,
                                 k % kKeys, i % 16u, bank.keys[tile], bank.scales[tile]);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
#pragma unroll 1
            for (unsigned tile = 0; tile < kRoundTiles; ++tile)
            {
            const unsigned key = round + tile * kKeys;
            if (key >= extent) break;
            const std::uint8_t *const keys = bank.keys[tile];
            const float *const scales = bank.scales[tile];
#pragma unroll
            for (unsigned part = 0; part < kGroupRows / kIssueRows; ++part)
            {
            float v[32 * kIssueRows]{};
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (unsigned k = 0; k < 128u; k += 32u)
                issueGroup(descriptor(keys + k), descriptor(bank.query[wg] + part * kIssueRows * kQueryBytes + k), v, k != 0,
                           std::make_index_sequence<32 * kIssueRows>{});
            asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
            for (unsigned i = 0; i < kIssueRows; ++i)
            {
                const unsigned q = part * kIssueRows + i;
                const unsigned g = wg * kGroupRows + q;
                const float *weight = bank.weights[wg][q];
                float sum[4]{};
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                {
                    sum[0] += fmaxf(v[32*i+4*j],0.f)*weight[8*j+h];
                    sum[1] += fmaxf(v[32*i+4*j+1],0.f)*weight[8*j+h+1];
                    sum[2] += fmaxf(v[32*i+4*j+2],0.f)*weight[8*j+h];
                    sum[3] += fmaxf(v[32*i+4*j+3],0.f)*weight[8*j+h+1];
                }
                float lo = (sum[0]+sum[1])*scales[slot], hi = (sum[2]+sum[3])*scales[slot+8];
#pragma unroll
                for (int mask = 1; mask <= 2; mask <<= 1)
                {
                    lo += __shfl_xor_sync(0xffffffffu,lo,mask);
                    hi += __shfl_xor_sync(0xffffffffu,hi,mask);
                }
                const unsigned visible = min((start + first + g + 1u) / 4u, static_cast<unsigned>(args.poolRows));
                const unsigned live = g < count && key < visible ? min(kKeys, visible - key) : 0u;
                if (!h && live)
                {
                    float *scores = args.scores + std::size_t(skipped + r + g) * pitch + key;
                    if (slot < live) scores[slot] = lo;
                    if (slot + 8u < live) scores[slot + 8u] = hi;
                }
            }
            }
            }
            __syncthreads();
        }
    }
}
}
