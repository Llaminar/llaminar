/**
 * @file DeepSeekV4PrefillIngressPlan.h
 * @brief Device-free ownership and arithmetic for the Hopper ingress waves.
 *
 * The plan identifies a complete cold member. It does not repair or retry
 * failed prepared bindings. Rows and workspace addresses are supplied later,
 * without renegotiating the original source formats.
 */
#pragma once

#include "DeepSeekV4PrefillArithmetic.h"
#include "DeepSeekV4PrefillIngressWorkspace.h"
#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    /** @brief Stable role identity, including distinct main and indexer Q-B operands. */
    enum class HopperIngressRole : std::uint8_t
    {
        HCMixer, MainQueryA, RawKV, CompressorKV, CompressorGate,
        IndexerKV, IndexerGate, IndexerWeight, MainQueryB, IndexerQueryB, Count
    };

    /** @brief The physical packing and arithmetic owed by one original projection. */
    enum class HopperIngressLeaf : std::uint8_t
    {
        RoundedFP32HCMixer,
        BF16Tma,
        OriginalFP32,
        OriginalFP16,
        OriginalPackedK32
    };

    enum class HopperIngressKernel : std::uint8_t { HotBF16, General };
    enum class HopperIngressPhase : std::uint8_t { Mixer, Normalized, Bottleneck };

    [[nodiscard]] constexpr HopperIngressPhase hopperIngressPhase(HopperIngressRole role)
    {
        switch (role)
        {
        case HopperIngressRole::HCMixer: return HopperIngressPhase::Mixer;
        case HopperIngressRole::MainQueryB: case HopperIngressRole::IndexerQueryB: return HopperIngressPhase::Bottleneck;
        default: return HopperIngressPhase::Normalized;
        }
    }

    /** @brief One physical owner; the HC and later K32 views have disjoint lifetimes. */
    struct HopperIngressWorkspacePlan
    {
        PrefillIngressSplitLayout split;
        std::optional<PrefillIngressK32Overlay> hcK32;
        std::optional<PrefillIngressK32Overlay> laterK32;
        std::size_t selectorKeys = 0; ///< Selector key image of a layer with an indexer. It starts after every ingress wave has retired.

        /** @return One physical extent for all lifetimes; a short chunk with a long context is ruled by the selector keys. */
        [[nodiscard]] std::size_t bytes() const noexcept { return split.bytes() > selectorKeys ? split.bytes() : selectorKeys; }
    };

    /** @brief Resolve a present production role from its original scalar/source encoding. */
    [[nodiscard]] constexpr HopperIngressLeaf resolveHopperIngressLeaf(HopperIngressRole role, HopperIngressWeight format)
    {
        if (role >= HopperIngressRole::Count)
            throw std::invalid_argument("DeepSeek-V4 Hopper ingress requires a known original projection role");
        switch (format)
        {
        case HopperIngressWeight::FP32: return role == HopperIngressRole::HCMixer
            ? HopperIngressLeaf::RoundedFP32HCMixer : HopperIngressLeaf::OriginalFP32;
        case HopperIngressWeight::BF16: return HopperIngressLeaf::BF16Tma;
        case HopperIngressWeight::FP16: return HopperIngressLeaf::OriginalFP16;
        case HopperIngressWeight::Packed: return HopperIngressLeaf::OriginalPackedK32;
        case HopperIngressWeight::Unsupported: break;
        }
        throw std::invalid_argument("DeepSeek-V4 Hopper ingress cannot resolve the original source encoding");
    }

    /** @brief Phase-owned facts; no row values or device addresses participate in the dispatch decision. */
    class HopperIngressPlan final
    {
        using Leaf = HopperIngressLeaf;
        using Role = HopperIngressRole;
        using Weight = HopperIngressWeight;
        static constexpr auto kRoleCount = static_cast<std::size_t>(Role::Count);
    public:
        using Formats = std::array<std::optional<Weight>, kRoleCount>;

        /** @brief Quote and bind the same role selection; optional roles describe one layer's real compressor/CSA roster. */
        [[nodiscard]] static constexpr HopperIngressPlan resolve(const Formats &formats)
        {
            HopperIngressPlan out;
            for (std::size_t i = 0; i < kRoleCount; ++i)
                if (formats[i]) out.leaves_[i] = resolveHopperIngressLeaf(static_cast<Role>(i), *formats[i]);
            for (auto role : {Role::HCMixer, Role::MainQueryA, Role::RawKV, Role::MainQueryB})
                if (!out.leaf(role)) throw std::invalid_argument("DeepSeek-V4 Hopper ingress lost a mandatory original projection");
            if (bool(out.leaf(Role::CompressorKV)) != bool(out.leaf(Role::CompressorGate)))
                throw std::invalid_argument("DeepSeek-V4 Hopper ingress compressor pair is incomplete");
            const bool csa = out.leaf(Role::IndexerQueryB).has_value();
            for (auto role : {Role::IndexerKV, Role::IndexerGate, Role::IndexerWeight})
                if (out.leaf(role).has_value() != csa)
                    throw std::invalid_argument("DeepSeek-V4 Hopper ingress indexer role roster is incomplete");
            if (csa && !out.leaf(Role::CompressorKV))
                throw std::invalid_argument("DeepSeek-V4 Hopper ingress indexer requires a main compressor");
            return out;
        }

        [[nodiscard]] constexpr std::optional<Leaf> leaf(Role role) const { return leaves_.at(static_cast<std::size_t>(role)); }

        [[nodiscard]] constexpr HopperIngressKernel kernel() const
        {
            for (std::size_t i=0; i<kRoleCount; ++i)
            {
                if (!leaves_[i]) continue;
                const auto hot = i == static_cast<std::size_t>(Role::HCMixer) ? Leaf::RoundedFP32HCMixer : Leaf::BF16Tma;
                if (*leaves_[i] != hot) return HopperIngressKernel::General;
            }
            return HopperIngressKernel::HotBF16;
        }
        [[nodiscard]] constexpr bool packs(HopperIngressPhase phase) const
        {
            for (std::size_t i=0; i<kRoleCount; ++i)
                if (hopperIngressPhase(static_cast<Role>(i)) == phase && leaves_[i] == Leaf::OriginalPackedK32)
                    return true;
            return false;
        }

        /** @brief The interval certificate participates in PMA quotation and again in retained binding.
         * @param selectorRows Index pool rows whose keys the scorer stages in this bank; zero without an indexer or
         * if the ingress does not own the pool state. */
        [[nodiscard]] HopperIngressWorkspacePlan workspace(unsigned rows, unsigned trunkK,
            unsigned normalizedK, unsigned queryK, unsigned mixN, int selectorRows) const
        {
            if (selectorRows < 0 || (selectorRows && !leaf(Role::IndexerQueryB)))
                throw std::invalid_argument("DeepSeek-V4 Hopper ingress workspace has a foreign index pool extent");
            HopperIngressWorkspacePlan out{prefillIngressSplitLayout(rows,trunkK,normalizedK,queryK,mixN)};
            if (selectorRows > 0) out.selectorKeys = selectorKeyImageBytes(selectorRows);
            if (packs(HopperIngressPhase::Mixer)) out.hcK32 = prefillIngressHCK32Overlay(out.split,rows,trunkK);
            const auto laterK = std::max(packs(HopperIngressPhase::Normalized) ? normalizedK : 0u,
                packs(HopperIngressPhase::Bottleneck) ? queryK : 0u);
            if (laterK) out.laterK32 = prefillIngressK32Overlay(out.split,rows,normalizedK,queryK,laterK);
            return out;
        }
    private:
        std::array<std::optional<Leaf>,kRoleCount> leaves_{};
    };
}
