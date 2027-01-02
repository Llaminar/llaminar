/**
 * @file ModelMemoryProfile.h
 * @brief Declares the compact, serializable model geometry used by memory planning.
 *
 * A ModelMemoryProfile contains only metadata and tensor inventory facts. It
 * deliberately owns no loaded weights, runtime graph objects, or backend
 * handles, which allows rank zero to parse GGUF once and broadcast an exact
 * planning description to every participant before device allocation begins.
 *
 * Architecture-specific planning geometries are attached through the open
 * IModelPlanningGeometry extension and serialized via IPlanningGeometryCodec,
 * keeping this header strictly model-neutral.
 */

#pragma once
#include "ModelPlanningGeometry.h"
#include "loaders/SharedPredictorGGUFSource.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
    // Forward declarations
    struct GGUFModel;
    class ModelLoader;
    class IModelContext;

    struct TensorSizeInfo
    {
        std::string name;
        size_t native_bytes = 0;
        std::string quant_type; // "F32", "Q8_0", "Q4_0", "IQ4_NL", etc.
        size_t elements = 0;
        /**
         * @brief Inner dimension of one logical matrix.
         *
         * This is the normalized second axis for ordinary 2-D weights and the
         * first GGUF axis for a 3-D routed-expert parent `[K, N, experts]`.
         * It is deliberately not just `dimensions.back()`: that axis is the
         * expert count for routed parents.
         */
        size_t K = 0;
        int layer_index = -1; // -1 for non-layer tensors (embedding, lm_head, norms)
    };

    /**
     * @brief Backend-neutral model geometry and native-weight inventory.
     *
     * Every field is sourced from GGUF metadata or the GGUF tensor directory.
     * Memory estimators use this structure before graph construction, so any
     * geometry that changes a persistent or workspace allocation belongs here
     * rather than in a late graph-specific heuristic.
     */
    struct ModelMemoryProfile
    {
        // Architecture
        std::string architecture;
        int n_layers = 0;
        int d_model = 0;
        int d_ff = 0;
        int n_heads = 0;
        int n_kv_heads = 0;
        int head_dim = 0;
        /** @brief Source RoPE width (`<arch>.rope.dimension_count`); 0 when undeclared. */
        int rope_dimension_count = 0;
        int vocab_size = 0;
        int max_seq_len = 0;

        /** Opaque immutable model-owned planning geometry (null for generic/synthetic models). */
        std::shared_ptr<const IModelPlanningGeometry> model_geometry;

        /** @return Typed pointer to the concrete model planning geometry, or nullptr when absent/different. */
        template <typename GeometryT>
        [[nodiscard]] const GeometryT *modelGeometryAs() const noexcept
        {
            return dynamic_cast<const GeometryT *>(model_geometry.get());
        }

        /**
         * @brief Copy-on-write update of the model-owned planning geometry attached to this profile.
         * @throws std::invalid_argument When a different model family's geometry is already bound.
         */
        template <typename GeometryT, typename Fn>
        void updateModelGeometry(Fn &&fn)
        {
            std::shared_ptr<GeometryT> next;
            if (const auto *existing = dynamic_cast<const GeometryT *>(model_geometry.get()))
                next = std::make_shared<GeometryT>(*existing);
            else if (!model_geometry)
                next = std::make_shared<GeometryT>();
            else
                throw std::invalid_argument("Conflicting model planning geometries on ModelMemoryProfile");
            fn(*next);
            model_geometry = std::move(next);
        }

        /** @return What a serving request keeps, for models that do not keep K and V in a selectable codec. */
        [[nodiscard]] std::optional<ModelServingState> servingState() const
        {
            return model_geometry ? model_geometry->servingState(n_layers) : std::nullopt;
        }

        /** @return What a serving request keeps beside K and V, for models with sparse attention. */
        [[nodiscard]] std::optional<SparseServingState> sparseServingState() const
        {
            return model_geometry ? model_geometry->sparseServingState(n_layers) : std::nullopt;
        }

        /** @return Model-neutral layer state classification for @p layer in [0, totalLayerCount()). */
        [[nodiscard]] PlanningLayerStateKind layerStateKind(int layer) const
        {
            return model_geometry
                       ? model_geometry->layerStateKind(layer, mainLayerCount(), totalLayerCount())
                       : PlanningLayerStateKind::Dense;
        }

        /** @return True when this model owns an immutable row table (e.g. PLE/n-gram table). */
        [[nodiscard]] bool hasImmutableRowTable() const noexcept
        {
            return model_geometry && model_geometry->hasImmutableRowTable();
        }

        /** @return Number of reserved vision/image bank rows (0 when absent). */
        [[nodiscard]] uint32_t imageBankRows() const noexcept
        {
            return model_geometry ? model_geometry->imageBankRows() : 0u;
        }

        /** @brief Number of routed experts addressable by each MoE router. */
        int expert_count = 0;
        /** @brief Number of routed experts selected for each token. */
        int expert_used_count = 0;
        /** @brief Intermediate width of one routed expert FFN. */
        int expert_feed_forward_length = 0;
        /** @brief Intermediate width of the optional shared expert FFN. */
        int expert_shared_feed_forward_length = 0;

        /**
         * @brief Hybrid recurrent and MTP geometry copied from GGUF metadata.
         */
        int mtp_layer_count = 0;

        /**
         * @brief Rotated width of a full-attention head, as RoPE stages execute it.
         * @return The declared RoPE width when it is a proper prefix of the head,
         *         otherwise the complete head width (full rotation).
         */
        [[nodiscard]] int effectiveRotaryDimension() const noexcept
        {
            return rope_dimension_count > 0 && rope_dimension_count < head_dim ? rope_dimension_count : head_dim;
        }

        /**
         * @brief Full residual trunk width carried between pipeline stages.
         */
        [[nodiscard]] int residualWidth() const noexcept
        {
            return model_geometry ? model_geometry->residualWidth(d_model) : d_model;
        }

        /** @return Main decoder blocks under the architecture's explicit GGUF block-count contract. */
        [[nodiscard]] int mainLayerCount() const;
        /** @return Main plus separately declared trailing predictor blocks, without double counting. */
        [[nodiscard]] int totalLayerCount() const;
        int full_attention_interval = 0;
        int gdn_conv_kernel_size = 0;
        int gdn_state_size = 0;
        int gdn_inner_size = 0;
        int gdn_group_count = 0;
        int gdn_time_step_rank = 0;

        // Weight sizing
        size_t total_native_bytes = 0;
        std::vector<TensorSizeInfo> tensors;

        /**
         * @brief Count immutable serving query programs over the complete main model.
         */
        [[nodiscard]] std::size_t sparseQueryProgramCount() const;

        /** @return Number of sparse attention layers in an inclusive interval. */
        [[nodiscard]] std::size_t sparseLayerCount(int first_layer, int last_layer) const;

        /**
         * @brief Authenticate original main and separate predictor directories and project active native roles.
         */
        static ModelMemoryProfile fromGGUF(const GGUFModel &main, const GGUFModel &predictor,
            SharedPredictorMaterialization materialization,
            bool predictor_repack_q4_0 = false);

        /**
         * @brief Project one sealed loader source set into graph-consumed native BOM inventory.
         */
        static ModelMemoryProfile fromLoader(const ModelLoader &loader);

        /**
         * @brief Project the original source sealed by a production model context.
         */
        static ModelMemoryProfile fromOriginalModelContext(const IModelContext &context);

        /**
         * @brief Build an exact planning profile from parsed GGUF metadata.
         */
        static ModelMemoryProfile fromGGUF(const GGUFModel &model);

        // Query helpers
        size_t weightBytesForLayers(int first_layer, int last_layer) const;
        size_t embeddingBytes() const;
        size_t lmHeadBytes() const;
        size_t normBytes() const;
        size_t layerWeightBytes(int layer) const;

        /**
         * @brief Serialize this profile using the current versioned wire format.
         * @return Byte buffer suitable for MPI broadcast or explicit plan storage.
         */
        std::vector<uint8_t> serialize() const;

        /**
         * @brief Deserialize one current-version profile.
         * @param data First byte of the serialized profile.
         * @param size Number of available bytes.
         * @return Reconstructed profile.
         * @throws std::runtime_error for truncation, bad magic, or stale versions.
         */
        static ModelMemoryProfile deserialize(const uint8_t *data, size_t size);
    };

} // namespace llaminar2
