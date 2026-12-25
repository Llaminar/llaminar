/**
 * @file CUDADeepSeekV4PrefillPostAttentionPrefix.cuh
 * @brief Participant-local prefill output, HC/FFN read and complete scored router roles.
 *
 * The original router and counted Hopper TP tensor router publish the same
 * FP32 logits view. Both use the same route selection and publication before
 * participant-local expert compute. This is an in-grid phase, not a kernel.
 */
#pragma once

#include "CUDADeepSeekV4VerifierRowTile.cuh"
#include "CUDADeepSeekV4PrefillOutputTiles.cuh"
#include "CUDADeepSeekV4PrefillHCReadWarp.cuh"
#include "CUDADeepSeekV4PrefillInlineDense.cuh"
#include "CUDADeepSeekV4PostAttentionRouting.cuh"
#include "CUDADeepSeekV4PrefillRouterTile.cuh"
#include "CUDADeepSeekV4PrefillScored256.cuh"
#include "config/DeepSeekV4FastArithmeticAdmission.h"

namespace llaminar2::deepseek4::cuda::post_attention
{
    /** @brief Whether the participant owns the projection here or consumes a prior FP32 collective. */
    enum class AttentionHCProducer : std::uint8_t { LocalProjection, Reduced };
    /** @brief stored form of the residual trunk around this owner's attention write. */
    enum class PrefillHCTrunk : std::uint8_t { FP32, BF16, BF16ToFP32 };

    /** @brief The original weights and observations upstream of expert placement. */
    struct PrefillBF16PostAttentionPrefix
    {
        PrefillOutputTiles attention;
        AttentionHCProducer producer;
        // Seal the selector policy in the existing alignment gap. The next
        // field, enclosing packet and following `resident` argument keep
        // their exact offsets for the original verifier and decode work.
        CountedPostArithmetic arithmetic = CountedPostArithmetic::Original;
        PrefillHCTrunk hcTrunk = PrefillHCTrunk::FP32;
        bool attentionBlock16 = false; ///< the reduced attention block is compact BF16.
        wave::ResidentDenseK32Bank mixBank;
        wave::ResidentProjectionWave<1u> ffnMix;
        HCReadArgs ffnRead;
        const __nv_bfloat16 *routerGate;
        ScoredPostAttentionRoutes routes;
    };

    static_assert(offsetof(PrefillBF16PostAttentionPrefix, mixBank) ==
        (offsetof(PrefillBF16PostAttentionPrefix, producer) + sizeof(AttentionHCProducer) +
            alignof(wave::ResidentDenseK32Bank) - 1) / alignof(wave::ResidentDenseK32Bank) * alignof(wave::ResidentDenseK32Bank));

    // A tile reuses each original BF16 weight across rows and each hidden
    // word across experts. The same geometry sizes the graph and its live
    // per-CTA work; there is no request-dependent arithmetic selector.
    inline constexpr unsigned kRouterRows = 8, kRouterExperts = 8;
    static_assert(cuda_detail::kThreads == prefill_router::kThreads);
    // The FFN HC mixer's position-major tile owns one original chain per thread.
    static_assert(cuda_detail::kThreads == wave::position_major::kChains);

    /** @brief Exclusive CTA scratch. Every physical view is live only until the next grid join. */
    template<int ExpertCapacity, int TopKCapacity> union PrefillBF16PostAttentionScratch
    {
        PrefillOutputScratch attention;
        wave::ResidentProjectionScratch projection;
        cuda_detail::HCReadScratch ffnRead;
        hc_warp::Scratch ffnReadWarp;
        prefill_router::FoldBank<kRouterRows, kRouterExperts> router;
        ScoredPostAttentionScratch<ExpertCapacity, TopKCapacity, cuda_detail::kThreads> routing;
    };

    /** @return One CTA task per positive token/expert rectangle. */
    __device__ __host__ inline unsigned prefillBF16RouterWork(unsigned rows, unsigned experts)
    {
        return tiles::residentBK64Tiles(rows, kRouterRows) * tiles::residentBK64Tiles(experts, kRouterExperts);
    }

    /** @return Largest active prefix role; caller further restricts to resources of its full kernel. */
    __device__ __host__ inline unsigned prefillBF16PostAttentionPrefixWork(const PrefillBF16PostAttentionPrefix &a,
        unsigned rows, bool roundedRouter = false)
    {
        const auto output = a.producer == AttentionHCProducer::LocalProjection ? prefillOutputWork(a.attention, rows)
            : tiles::residentBK64Tiles(rows * a.attention.trunk.hidden, cuda_detail::kThreads);
        const auto mix = wave::residentProjectionWavePeak(a.ffnMix, rows);
        const auto experts = static_cast<unsigned>(a.routes.selection.experts);
        const auto scores = roundedRouter ? inline_dense::tasks(rows, experts) : prefillBF16RouterWork(rows, experts);
        const auto projection = output > mix ? output : mix;
        return projection > scores ? projection : scores;
    }

    /**
     * @brief Publish the complete original post-attention trunk and live router planes inside the parent grid.
     * @param a Original output/HC and prepared BF16 routing roles for one participant.
     * @param rows The exact active prefix from the parent, not bucket or expert capacity.
     * @param scratch CTA-private projection, HC and router state.
     * @param grid Caller-owned cooperative group; joins order every cross-CTA consumer.
     * @pre The FFN trunk is the output attention HC wrote. The FFN read's
     *      bank is the original hidden operand of the BF16 router. Its mix wave
     *      reuses the already admitted K32 bank (not additional storage).
     * @tparam MixerDelivery Position-major FFN HC mixer pass rows and lookahead fixed by the
     *         composing owner's register budget; operand delivery only.
     */
    template<tiles::ResidentBK64TileDomain Domain, AttentionHCProducer Producer, bool RoundInThisMember, bool PairedShared,
        int ExpertCapacity, int TopKCapacity, wave::position_major::Delivery MixerDelivery = wave::position_major::Delivery{},
        bool ExactRows = false>
    __device__ __forceinline__ void publishPrefillBF16PostAttentionPrefix(const PrefillBF16PostAttentionPrefix &a,
        unsigned rows, PrefillBF16PostAttentionScratch<ExpertCapacity, TopKCapacity> &scratch,
        cooperative_groups::grid_group grid, inline_dense::Scratch *dense, std::uint16_t *plane)
    {
        if (a.hcTrunk != PrefillHCTrunk::FP32) cuda_detail::invalidDeviceState(); // only the grouped BF16 owner
        if constexpr (Producer == AttentionHCProducer::LocalProjection)
            publishPrefillAttentionOutput<Domain>(a.attention, rows, scratch.attention, grid);
        else
            publishResidentAttentionHC(a.attention.trunk, rows, grid);
        // The FFN HC mixer (hc*hidden = 16384 by 24 for the released model) keeps
        // its ordered FP32 cell arithmetic; the position-major form only removes
        // the shared staging and per-step joins of its K loop. Every owner of this
        // prefix is a 256-thread CTA, so the full-block phase spans the 256 chains.
        constexpr auto mixerForm = wave::ResidentFloatingTileForm::PositionMajor;
        const auto mix = [&] {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            wave::publishResidentProjectionWave<Domain, PairedShared, mixerForm, MixerDelivery>(a.ffnMix, a.mixBank, rows,
                scratch.projection, grid);
#else
            wave::publishResidentProjectionWave<Domain, false, mixerForm, MixerDelivery>(a.ffnMix, a.mixBank, rows,
                scratch.projection, grid);
#endif
        };
        if constexpr (ExactRows)
        {
            // The mixer is one matrix. A verifier's few rows share one read of each BF16 column.
            const auto &p = a.ffnMix.projections[0];
            if (p.kind == wave::ResidentProjectionEncoding::BF16 && verifier_rows::fits(a.ffnMix.input, p.floating, a.ffnMix.reduction))
            {
                verifier_rows::publish(a.ffnMix, rows);
                grid.sync();
            }
            else mix();
        }
        else mix();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        hc_warp::publishRows<PairedShared>(a.ffnRead, rows, scratch.ffnReadWarp);
#else
        hc_warp::publishRows(a.ffnRead, rows, scratch.ffnReadWarp);
#endif
        grid.sync();
        const auto experts = static_cast<unsigned>(a.routes.selection.experts);
        const auto hidden = static_cast<unsigned>(a.ffnRead.hidden);
        constexpr bool roundRouter = RoundInThisMember && countedPostRoundsRouter(kCountedPostInlineArithmetic);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        if constexpr (roundRouter && PairedShared)
        {
            if (hidden == 4096 && experts == 256 && a.routes.selection.topK == 6 &&
                !a.routes.selection.hashTable && !(reinterpret_cast<std::uintptr_t>(a.routerGate) & 15u) &&
                !(reinterpret_cast<std::uintptr_t>(a.ffnRead.output) & 15u))
            {
                for (unsigned i = blockIdx.x * 256 + threadIdx.x; i < rows * 512; i += gridDim.x * 256)
                {
                    const auto *p = reinterpret_cast<const float4 *>(a.ffnRead.output) + i * 2;
                    const float4 l = p[0], h = p[1];
                    reinterpret_cast<uint4 *>(plane)[i] = make_uint4(inline_dense::pairRN(l.x,l.y),
                        inline_dense::pairRN(l.z,l.w), inline_dense::pairRN(h.x,h.y), inline_dense::pairRN(h.z,h.w));
                }
                grid.sync();
                for (unsigned t = blockIdx.x; t < 4 * ((rows + 127) / 128); t += gridDim.x)
                {
                    const unsigned r = t / 4 * 128, e = t % 4 * 64;
                    scored256::project(reinterpret_cast<scored256::Stage *>(dense), plane + r * 4096,
                        reinterpret_cast<const std::uint16_t *>(a.routerGate) + e * 4096,
                        a.routes.logits + r * 256 + e, rows - r);
                }
                grid.sync();
                scored256::select(a.routes, rows);
                grid.sync();
                return;
            }
        }
#endif
        if constexpr (roundRouter)
            inline_dense::publishRounded(a.ffnRead.output, plane, hidden, rows, grid);
        if constexpr (roundRouter)
        {
            const inline_dense::Projection p{reinterpret_cast<const std::uint16_t *>(a.routerGate),
                a.routes.logits, experts, hidden};
            for (auto task = blockIdx.x; task < inline_dense::tasks(rows, experts); task += gridDim.x)
                inline_dense::project(p, *dense, task, rows, plane);
        }
        else
        {
            const auto columns = tiles::residentBK64Tiles(experts, kRouterExperts);
            const auto scores = prefillBF16RouterWork(rows, experts);
            for (auto task = blockIdx.x; task < scores; task += gridDim.x)
            {
                const auto row = (task / columns) * kRouterRows, expert = (task % columns) * kRouterExperts;
                prefill_router::publish(a.ffnRead.output + static_cast<std::size_t>(row) * hidden,
                    a.routerGate + static_cast<std::size_t>(expert) * hidden,
                    a.routes.logits + static_cast<std::size_t>(row) * experts + expert,
                    hidden, experts, min(rows - row, kRouterRows), min(experts - expert, kRouterExperts), scratch.router);
            }
        }
        grid.sync(); // Router scratch is dead before grouping or routed work begins.
        publishScoredPostAttentionRoutes(a.routes, rows, scratch.routing, grid);
    }
} // namespace llaminar2::deepseek4::cuda::post_attention
