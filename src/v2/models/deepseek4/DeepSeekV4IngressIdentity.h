/**
 * @file DeepSeekV4IngressIdentity.h
 * @brief Host-only capture and durable identity of the original ingress roster.
 *
 * Selection groups all packed sources into one execution leaf. The leaf is
 * not the arithmetic identity: the prepared decoder still uses the original
 * codebook. Keep that information until both identities have been emitted.
 */
#pragma once

#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"

namespace llaminar2::deepseek4
{
/** @brief An original role roster, independent of temporary descriptor addresses. */
class IngressSources final
{
    static constexpr auto count = static_cast<std::size_t>(HopperIngressRole::Count);
    std::array<std::optional<TensorType>, count> types_{};

public:
    void bind(HopperIngressRole role, TensorType type)
    {
        auto &slot = types_.at(static_cast<std::size_t>(role));
        if (slot) throw std::invalid_argument("Duplicate DeepSeek-V4 ingress identity role");
        slot = type;
    }

    [[nodiscard]] HopperIngressPlan::Formats formats() const
    {
        HopperIngressPlan::Formats out{};
        for (std::size_t i = 0; i < count; ++i)
            if (types_[i]) out[i] = hopperIngressSourceEncoding(*types_[i]);
        return out;
    }

    /** @brief Extend the recording's FNV state; preserve the unique original hot signature. */
    [[nodiscard]] std::uint64_t captureSignature(std::uint64_t seed, std::size_t bytes) const
    {
        const auto plan = HopperIngressPlan::resolve(formats());
        const bool general = plan.kernel() == HopperIngressKernel::General;
        const auto mix = [&](std::uint64_t value) { seed = (seed ^ value) * 1099511628211ull; };
        mix(general ? 0x44535634494e0005ull : 0x44535634494e0003ull);
        mix(bytes);
        if (general)
            for (std::size_t i = 0; i < count; ++i)
            {
                // The slot index fixes the role. Zero is reserved for an absent projection.
                mix(types_[i] ? 1ull + static_cast<unsigned>(*types_[i]) : 0ull);
            }
        return seed;
    }

    /** @brief Keep the hot archive unchanged and serialize general layers by stable source names. */
    template<class LayerSources>
    static void appendPrefix(std::vector<PrefixFingerprintField> &runtime, int layers, LayerSources sources)
    {
        std::string general;
        for (int layer = 0; layer < layers; ++layer)
        {
            const IngressSources roster = sources(layer);
            if (HopperIngressPlan::resolve(roster.formats()).kernel() == HopperIngressKernel::HotBF16) continue;
            general += ";" + std::to_string(layer);
            for (std::size_t i = 0; i < count; ++i)
                if (roster.types_[i])
                    general += "/" + std::to_string(i) + "=" + tensorTypeName(*roster.types_[i]);
        }
        if (!general.empty())
            runtime.push_back({"deepseek4_prefill_ingress_general_arithmetic", "role-typed-native-k32-bk64-v2" + general});
    }
};
} // namespace llaminar2::deepseek4
