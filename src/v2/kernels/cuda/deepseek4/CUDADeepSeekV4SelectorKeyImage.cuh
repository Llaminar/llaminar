/** @file CUDADeepSeekV4SelectorKeyImage.cuh
 * @brief Prefill scoring over a contiguous image of the visible selector keys, delivered by the copy engine while earlier keys are scored.
 *
 * A persistent key record is 132 bytes and only four-byte aligned, so its readers fetch eight bytes per instruction and wait. One pass over
 * the visible records per chunk writes the codes at a 128-byte pitch and the scales behind them. Scores, their order and their rounding
 * are those of scoreRowGroups. The image borrows the ingress activation bank: its last reader retires before the scorer starts, and the
 * attention phase that reuses the region starts after the last score.
 */
#pragma once
#include "CUDADeepSeekV4IndexerFP8Group.cuh"
#include "CUDADeepSeekV4PrefillIngressHopper.h"
#include <cute/arch/copy_sm90_tma.hpp>

namespace llaminar2::deepseek4::cuda::indexer_fp8
{
inline constexpr unsigned kImageSlots = 8, kImageRefill = 4;
struct alignas(1024) KeyImageStorage
{
    std::uint8_t keys[kImageSlots][kKeys * 128];
    std::uint8_t query[2][kGroupRows * kQueryBytes];
    float scales[kImageSlots][kKeys];
    float weights[2][kGroupRows][64];
    std::uint64_t arrived[kImageSlots];
};

/** @brief Codes of the first @p keys records at a 128-byte pitch, then one float per key from byte 128 * capacity on. The caller joins the grid. */
__device__ __forceinline__ void publishKeyImage(const IndexerTopKArgs &args, unsigned keys, const ingress::HopperIngressMaps::SelectorKeys &image)
{
    const unsigned tid = pre_attention::thread(), lane = tid & 31u;
    // One warp copies one record: 32 words and, by lane 0, the scale.
    for (unsigned k = pre_attention::block() * 8u + tid / 32u; k < keys; k += pre_attention::stride() * 8u)
    {
        const auto *const from = reinterpret_cast<const unsigned *>(args.paged.entry(args.pool, k, kHopperIndexerFormat.entryBytes()));
        reinterpret_cast<unsigned *>(image.codes + std::size_t(k) * 128u)[lane] = from[lane];
        if (!lane) reinterpret_cast<unsigned *>(image.codes + std::size_t(image.capacity) * 128u)[k] = from[kHopperIndexerFormat.scaleOffset() / 4];
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ unsigned shared32(const void *p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

/** @brief scoreRowGroups<2> over the key image, whose map has [64 keys][128 bytes] boxes with a 128-byte swizzle. */
__device__ __forceinline__ void scoreRowGroupsImage(const IndexerTopKArgs &args, unsigned start, unsigned base, unsigned skipped,
    unsigned spanRows, unsigned pitch, KeyImageStorage &bank, const ShortlistStripe &stripe,
    const ingress::HopperIngressMaps::SelectorKeys &image)
{
    constexpr unsigned G = 2u * kGroupRows;
    const unsigned tid = pre_attention::thread(), wg = tid / 128u, lane = tid % 128u;
    const unsigned h = (lane & 3u) * 2u, slot = (lane / 32u) * 16u + (lane % 32u) / 4u;
    if (!tid)
    {
#pragma unroll
        for (unsigned i = 0; i < kImageSlots; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(shared32(bank.arrived + i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    unsigned phase = 0u; // One bit per slot: the parity its next arrival completes.
    for (unsigned r = pre_attention::block() * G; r < spanRows; r += pre_attention::stride() * G)
    {
        const unsigned count = min(G, spanRows - r);
        const unsigned first = args.stripeDegree ? stripe.query(base+r) : base + skipped + r;
        const unsigned extent = min((start + first + count) / 4u, static_cast<unsigned>(args.poolRows)), tiles = (extent + kKeys - 1u) / kKeys;
        const auto request = [&](unsigned from, unsigned to) {
            unsigned issuer; // Opaque: no predicate stays live across the scoring loop.
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(issuer));
            if (issuer) return;
#pragma unroll 1
            for (unsigned t = from; t < min(to, tiles); ++t)
            {
                const unsigned s = t % kImageSlots;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(shared32(bank.arrived + s)), "r"(kKeys * 132u) : "memory");
                cute::SM90_TMA_LOAD_2D::copy(&image.map, bank.arrived + s, 0, bank.keys[s], 0, static_cast<int>(t * kKeys));
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                    :: "r"(shared32(bank.scales[s])), "l"(image.codes + std::size_t(image.capacity) * 128u + t * kKeys * 4u), "r"(kKeys * 4u),
                       "r"(shared32(bank.arrived + s)) : "memory");
            }
        };
        request(0u, kImageSlots);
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
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
#pragma unroll 1
        for (unsigned t = 0; t < tiles; ++t)
        {
            const unsigned s = t % kImageSlots, key = t * kKeys;
            unsigned done;
            do {
                asm volatile("{ .reg .pred p;\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p; }"
                    : "=r"(done) : "r"(shared32(bank.arrived + s)), "r"((phase >> s) & 1u) : "memory");
            } while (!done);
            phase ^= 1u << s;
            const std::uint8_t *const keys = bank.keys[s];
            const float *const scales = bank.scales[s];
            float v[32 * kIssueRows]{};
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (unsigned k = 0; k < 128u; k += 32u)
                issueGroup(descriptor(keys + k), descriptor(bank.query[wg] + k), v, k != 0, std::make_index_sequence<32 * kIssueRows>{});
            asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
            for (unsigned q = 0; q < kIssueRows; ++q)
            {
                const unsigned g = wg * kGroupRows + q;
                const float *weight = bank.weights[wg][q];
                float sum[4]{};
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                {
                    sum[0] += fmaxf(v[32*q+4*j],0.f)*weight[8*j+h];
                    sum[1] += fmaxf(v[32*q+4*j+1],0.f)*weight[8*j+h+1];
                    sum[2] += fmaxf(v[32*q+4*j+2],0.f)*weight[8*j+h];
                    sum[3] += fmaxf(v[32*q+4*j+3],0.f)*weight[8*j+h+1];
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
            if (t % kImageRefill == kImageRefill - 1u || t + 1u == tiles)
            {
                __syncthreads(); // Both warpgroups have read these slots.
                if (t + 1u < tiles) request(t + 1u + kImageSlots - kImageRefill, t + 1u + kImageSlots);
            }
        }
    }
    __syncthreads();
    if (!tid)
#pragma unroll
        for (unsigned i = 0; i < kImageSlots; ++i)
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(shared32(bank.arrived + i)) : "memory");
}
}
