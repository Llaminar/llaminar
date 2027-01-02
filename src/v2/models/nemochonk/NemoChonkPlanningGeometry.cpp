/**
 * @file NemoChonkPlanningGeometry.cpp
 * @brief NemoChonk planning geometry validation, GGUF extraction, and wire codec.
 */
#include "NemoChonkPlanningGeometry.h"
#include "NemoChonkConfig.h"
#include "NemoChonkSidecarManifest.h"
#include "../../loaders/ModelLoader.h"

#include <array>
#include <cstring>
#include <stdexcept>

namespace llaminar2::nemochonk
{
    namespace
    {
        constexpr std::array<uint32_t NemoChonkMemoryGeometry::*, 16> kNemoChonkFields{
            &NemoChonkMemoryGeometry::hidden,
            &NemoChonkMemoryGeometry::latent,
            &NemoChonkMemoryGeometry::gdp_heads,
            &NemoChonkMemoryGeometry::gdp_key_dim,
            &NemoChonkMemoryGeometry::gdp_value_dim,
            &NemoChonkMemoryGeometry::query_heads,
            &NemoChonkMemoryGeometry::head_dim,
            &NemoChonkMemoryGeometry::index_heads,
            &NemoChonkMemoryGeometry::index_dim,
            &NemoChonkMemoryGeometry::index_top_k,
            &NemoChonkMemoryGeometry::experts,
            &NemoChonkMemoryGeometry::experts_used,
            &NemoChonkMemoryGeometry::expert_width,
            &NemoChonkMemoryGeometry::dense_width,
            &NemoChonkMemoryGeometry::gdp_layers,
            &NemoChonkMemoryGeometry::mqa_layers,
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

        class NemoChonkPlanningGeometryCodec final : public IPlanningGeometryCodec
        {
        public:
            const char *architectureName() const noexcept override { return "nemochonk"; }

            bool matchesArchitecture(const std::string &architecture) const override
            {
                return architecture == "nemochonk";
            }

            bool hasSeparatePredictorLayersWithoutGeometry() const noexcept override { return true; }

            bool populateFromGGUF(const GGUFModel &model, ModelMemoryProfile &profile) const override
            {
                const NemoChonkConfig config(model);
                profile.n_layers = static_cast<int>(config.mainLayers());
                profile.d_model = static_cast<int>(config.activations().compute);
                profile.d_ff = static_cast<int>(config.moe().dense_intermediate);
                profile.n_heads = static_cast<int>(config.mqa().query_heads);
                profile.n_kv_heads = static_cast<int>(config.mqa().kv_heads);
                profile.head_dim = static_cast<int>(config.mqa().head_dim);
                profile.rope_dimension_count = 0;
                profile.vocab_size = static_cast<int>(config.vocabularySize());
                profile.max_seq_len = static_cast<int>(config.contextLength());
                profile.expert_count = static_cast<int>(config.moe().expert_count);
                profile.expert_used_count = static_cast<int>(config.moe().top_k);
                profile.expert_feed_forward_length = static_cast<int>(config.moe().expert_intermediate);
                profile.expert_shared_feed_forward_length = static_cast<int>(config.moe().expert_intermediate);
                profile.mtp_layer_count = static_cast<int>(config.predictorLayers());
                profile.full_attention_interval = 5;
                profile.gdn_conv_kernel_size = static_cast<int>(config.gdp().conv_kernel);
                profile.gdn_state_size = static_cast<int>(config.gdp().key_head_dim);
                profile.gdn_inner_size = static_cast<int>(config.gdp().inner_size);
                profile.gdn_group_count = static_cast<int>(config.gdp().num_heads);
                profile.gdn_time_step_rank = static_cast<int>(config.gdp().num_heads);

                auto pg = std::make_shared<NemoChonkPlanningGeometry>();
                pg->geometry = NemoChonkMemoryGeometry::fromConfig(config);
                profile.model_geometry = std::move(pg);
                return true;
            }

            void applySidecarPredictor(
                const GGUFModel &main,
                const GGUFModel &predictor,
                SharedPredictorMaterialization materialization,
                bool /*predictor_repack_q4_0*/,
                ModelMemoryProfile &profile,
                const std::function<void(const GGUFTensorInfo &)> &append_tensor) const override
            {
                const NemoChonkSidecarManifest manifest(main, predictor);
                profile.mtp_layer_count = 1;
                if (materialization == SharedPredictorMaterialization::Active)
                {
                    for (const auto &source : manifest.sources())
                    {
                        if (source.source == NemoChonkTensorSource::Predictor)
                            append_tensor(source.tensor);
                    }
                }
            }

            std::vector<uint8_t> serialize(const IModelPlanningGeometry &base) const override
            {
                const auto *pg = dynamic_cast<const NemoChonkPlanningGeometry *>(&base);
                if (!pg)
                    throw std::runtime_error("NemoChonk codec received foreign planning geometry");
                std::vector<uint8_t> buf;
                buf.reserve(sizeof(uint32_t) * kNemoChonkFields.size());
                for (const auto field : kNemoChonkFields)
                    writeVal<uint32_t>(buf, pg->geometry.*field);
                return buf;
            }

            std::shared_ptr<const IModelPlanningGeometry> deserialize(
                const uint8_t *data, size_t size, const ModelMemoryProfile & /*profile*/) const override
            {
                const uint8_t *ptr = data;
                const uint8_t *end = data + size;
                auto pg = std::make_shared<NemoChonkPlanningGeometry>();
                for (const auto field : kNemoChonkFields)
                    pg->geometry.*field = readVal<uint32_t>(ptr, end);
                if (ptr != end)
                    throw std::runtime_error("ModelMemoryProfile deserialization: trailing nemochonk payload bytes");
                return pg;
            }
        };
    } // namespace

    PlanningLayerStateKind NemoChonkPlanningGeometry::layerStateKind(
        int layer, int main_layers, int total_layers) const
    {
        if (layer < 0 || layer >= total_layers)
            throw std::invalid_argument("NemoChonk layer kind exceeds declared source interval");
        if (layer >= main_layers)
            return PlanningLayerStateKind::SparseAttention;
        return ((layer + 1) % 5 == 0) ? PlanningLayerStateKind::SparseAttention
                                      : PlanningLayerStateKind::Recurrent;
    }

    void NemoChonkPlanningGeometry::validate(const ModelMemoryProfile &profile) const
    {
        if (profile.architecture != "nemochonk")
            throw std::runtime_error("ModelMemoryProfile nemochonk geometry attached to foreign architecture");
    }

    std::shared_ptr<const IPlanningGeometryCodec> makePlanningGeometryCodec()
    {
        return std::make_shared<NemoChonkPlanningGeometryCodec>();
    }
} // namespace llaminar2::nemochonk
