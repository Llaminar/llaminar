#pragma once
/** @file DeepSeekV4PrefillSparseRecipe.h
 * @brief Private counted R4 sparse recipe and its storage/identity contract.
 */
#include <cstddef>
#include <cstdint>
#include "config/DeepSeekV4FastArithmeticAdmission.h"
#include <stdexcept>
#include <string_view>
#include <vector>

namespace llaminar2::deepseek4
{
    enum class CountedSparseRecipe : std::uint8_t { Original, HopperR4K64 };
    inline constexpr unsigned kR4K64PhysicalRows = 4096;
    inline constexpr unsigned kR4K64Threads = 384;
    inline constexpr unsigned kR4K64TailFloatsPerCTA = 64u*128u;

    /** @brief Stable byte identity; changing partition order or rounding needs a new revision. */
    inline constexpr std::string_view kR4K64ByteIdentity = "r4-k64-wgmma-parity-merge-bf16-rope-v1";
    inline constexpr std::uint64_t kR4K64CaptureDiscriminator = 0x52344b36345f7631ull;

    /** @brief Freeze startup opt-in. No hot-path environment lookup. */
    inline CountedSparseRecipe requestedCountedSparseRecipe()
    {
        static const auto recipe = [] {
            const auto value=startupFastArithmeticValue(FastArithmeticSwitch::R4K64);
            if (value=="0") return CountedSparseRecipe::Original;
            if (value=="1") return CountedSparseRecipe::HopperR4K64;
            throw std::invalid_argument("LLAMINAR_DSV4_PREFILL_R4_K64 requires 0 or 1");
        }();
        return recipe;
    }

    /** @brief Only the original fused counted R4 boundary owns this fast member. */
    [[nodiscard]] constexpr CountedSparseRecipe countedSparseRecipe(CountedSparseRecipe requested,
        bool countedFusedTP, int ratio) noexcept
    {
        return countedFusedTP && ratio==4 ? requested : CountedSparseRecipe::Original;
    }

    /** @brief The terminal publication layer always retains Original; seal the ordered recipe once. */
    template<class Ratio>
    [[nodiscard]] std::vector<CountedSparseRecipe> countedSparseLayerRecipes(
        CountedSparseRecipe requested, int first, int layers, Ratio ratio)
    {
        if (requested == CountedSparseRecipe::Original) return {};
        std::vector<CountedSparseRecipe> out;
        for (int local = 0; local < layers; ++local)
            out.push_back(countedSparseRecipe(requested, local + 1 < layers, ratio(first + local)));
        return out;
    }

    /** @brief Encode the ordered absolute layer roster, not just the presence of K64. */
    template<class Fields>
    void appendCountedSparseLayerRecipes(Fields &fields, int first, const std::vector<CountedSparseRecipe> &recipes)
    {
        std::string layers;
        for (std::size_t i = 0; i < recipes.size(); ++i)
            if (recipes[i] == CountedSparseRecipe::HopperR4K64)
                layers += ":" + std::to_string(first + i);
        if (!layers.empty())
            fields.push_back({"deepseek4_prefill_sparse_r4_recipe", std::string(kR4K64ByteIdentity) + layers});
    }

    /** @brief The physical specialization also handles every nonempty partial live extent. */
    [[nodiscard]] constexpr bool r4K64Geometry(unsigned rows, unsigned heads, unsigned headDim,
        unsigned ropeDim, unsigned window, unsigned topK, unsigned woGroups, unsigned woReduction) noexcept
    {
        return rows==kR4K64PhysicalRows && heads==32 && headDim==512 && ropeDim==64 &&
            window==128 && topK==512 && woGroups==4 && woReduction==4096;
    }

    /** @brief Replace no live work by no compute node, never launch bucket capacity. */
#if defined(__CUDACC__)
    __host__ __device__
#endif
    [[nodiscard]] constexpr unsigned r4K64Grid(unsigned liveRows, unsigned resident) noexcept
    { return liveRows < resident ? liveRows : resident; }

    /** @brief Preserve the default capture identity and distinguish the private member. */
    [[nodiscard]] constexpr std::uint64_t mixCountedSparseRecipeCapture(std::uint64_t hash, CountedSparseRecipe recipe) noexcept
    { return recipe==CountedSparseRecipe::Original ? hash : (hash^kR4K64CaptureDiscriminator)*1099511628211ull; }

    /** @brief Each resident CTA owns a disjoint FP32 tail before the Wo-a grid join. */
    [[nodiscard]] constexpr bool r4K64TailFits(unsigned resident, std::size_t woResultBytes) noexcept
    {
        return resident && resident<=woResultBytes/(sizeof(float)*kR4K64TailFloatsPerCTA);
    }
}
