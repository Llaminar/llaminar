/**
 * @file DeepSeekV4PlanningGeometry.cpp
 * @brief DeepSeek-V4 planning geometry validation, GGUF extraction, and wire codec.
 */
#include "DeepSeekV4PlanningGeometry.h"
#include "DeepSeekV4Config.h"
#include "../ModelCapabilities.h"
#include "../../loaders/ModelLoader.h"

#include <array>
#include <cstring>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    namespace
    {
        constexpr std::array<uint32_t DeepSeekV4MemoryGeometry::*, 18> kDeepSeekV4Fields{
            &DeepSeekV4MemoryGeometry::layers,
            &DeepSeekV4MemoryGeometry::hidden,
            &DeepSeekV4MemoryGeometry::hc,
            &DeepSeekV4MemoryGeometry::heads,
            &DeepSeekV4MemoryGeometry::head_dim,
            &DeepSeekV4MemoryGeometry::q_rank,
            &DeepSeekV4MemoryGeometry::o_groups,
            &DeepSeekV4MemoryGeometry::o_rank,
            &DeepSeekV4MemoryGeometry::window,
            &DeepSeekV4MemoryGeometry::index_heads,
            &DeepSeekV4MemoryGeometry::index_head_dim,
            &DeepSeekV4MemoryGeometry::index_topk,
            &DeepSeekV4MemoryGeometry::experts,
            &DeepSeekV4MemoryGeometry::experts_used,
            &DeepSeekV4MemoryGeometry::csa_layers,
            &DeepSeekV4MemoryGeometry::hca_layers,
            &DeepSeekV4MemoryGeometry::rope_dim,
            &DeepSeekV4MemoryGeometry::image_bank_rows,
        };

        template <typename T>
        void writeVal(std::vector<uint8_t> &buf, T value)
        {
            const auto *p = reinterpret_cast<const uint8_t *>(&value);
            buf.insert(buf.end(), p, p + sizeof(T));
        }

        template <typename T>
        T readVal(const uint8_t *&ptr, const uint8_t *end)
        {
            if (static_cast<size_t>(end - ptr) < sizeof(T))
                throw std::runtime_error("ModelMemoryProfile deserialization: buffer underflow");
            T v;
            std::memcpy(&v, ptr, sizeof(T));
            ptr += sizeof(T);
            return v;
        }

        class DeepSeekV4PlanningGeometryCodec final : public IPlanningGeometryCodec
        {
        public:
            const char *architectureName() const noexcept override { return "deepseek4"; }

            bool matchesArchitecture(const std::string &architecture) const override
            {
                return modelCapabilitiesOf(architecture).memory_geometry == ModelMemoryGeometry::DeepSeekV4;
            }

            bool populateFromGGUF(const GGUFModel & /*model*/, ModelMemoryProfile & /*profile*/) const override
            {
                // Generic scalar parsing populates base fields; finalizeFromGGUF attaches geometry and MoE d_ff.
                return false;
            }

            void finalizeFromGGUF(const GGUFModel &model, ModelMemoryProfile &profile) const override
            {
                auto pg = std::make_shared<DeepSeekV4PlanningGeometry>();
                pg->geometry = DeepSeekV4MemoryGeometry::fromConfig(DeepSeekV4Config(model));
                profile.model_geometry = std::move(pg);
                // Every DeepSeek-V4 FFN is MoE: the routed/shared expert width is the
                // only dense projection width (the router tensor is not an FFN shape).
                const auto &ff = model.metadata.at("deepseek4.expert_feed_forward_length");
                profile.d_ff = static_cast<int>(ff.asUInt64Checked());
                profile.expert_shared_feed_forward_length = profile.d_ff;
            }

            std::vector<uint8_t> serialize(const IModelPlanningGeometry &base) const override
            {
                const auto *pg = dynamic_cast<const DeepSeekV4PlanningGeometry *>(&base);
                if (!pg)
                    throw std::runtime_error("DeepSeek-V4 codec received foreign planning geometry");
                std::vector<uint8_t> buf;
                buf.reserve(sizeof(uint32_t) * (kDeepSeekV4Fields.size() + 1 + pg->geometry.compress_ratios.size()));
                for (const auto field : kDeepSeekV4Fields)
                    writeVal<uint32_t>(buf, pg->geometry.*field);
                writeVal<uint32_t>(buf, static_cast<uint32_t>(pg->geometry.compress_ratios.size()));
                for (const auto ratio : pg->geometry.compress_ratios)
                    writeVal<uint32_t>(buf, ratio);
                return buf;
            }

            std::shared_ptr<const IModelPlanningGeometry> deserialize(
                const uint8_t *data, size_t size, const ModelMemoryProfile & /*profile*/) const override
            {
                const uint8_t *ptr = data;
                const uint8_t *end = data + size;
                auto pg = std::make_shared<DeepSeekV4PlanningGeometry>();
                auto &g = pg->geometry;
                for (const auto field : kDeepSeekV4Fields)
                    g.*field = readVal<uint32_t>(ptr, end);
                const auto ratio_count = readVal<uint32_t>(ptr, end);
                if ((ratio_count != 0u && ratio_count != g.layers) ||
                    static_cast<size_t>(end - ptr) / sizeof(uint32_t) < ratio_count)
                    throw std::runtime_error("ModelMemoryProfile deserialization: invalid deepseek4 compress_ratios extent");
                g.compress_ratios.reserve(ratio_count);
                for (uint32_t i = 0; i < ratio_count; ++i)
                    g.compress_ratios.push_back(readVal<uint32_t>(ptr, end));
                if (ptr != end)
                    throw std::runtime_error("ModelMemoryProfile deserialization: trailing deepseek4 payload bytes");
                return pg;
            }
        };
    } // namespace

    void DeepSeekV4PlanningGeometry::validate(const ModelMemoryProfile &profile) const
    {
        if (modelCapabilitiesOf(profile.architecture).memory_geometry != ModelMemoryGeometry::DeepSeekV4)
            throw std::runtime_error("ModelMemoryProfile deepseek4 geometry attached to foreign architecture");
        if (!geometry.compress_ratios.empty() && geometry.compress_ratios.size() != geometry.layers)
            throw std::runtime_error("ModelMemoryProfile deepseek4 compress_ratios size disagrees with layers");
    }

    std::shared_ptr<const IPlanningGeometryCodec> makePlanningGeometryCodec()
    {
        return std::make_shared<DeepSeekV4PlanningGeometryCodec>();
    }
} // namespace llaminar2::deepseek4
