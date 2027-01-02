/**
 * @file ModelGraphExtension.h
 * @brief Model-neutral extension interfaces for GraphConfig and model/layer weight bundles.
 *
 * Replaces closed per-model config pointers, candidate flags, and inline weight
 * structs in GraphTypes.{h,cpp} with open, model-owned polymorphic extensions.
 */
#pragma once

#include "../execution/mtp/MTPShiftedCacheOrigin.h"
#include "../execution/serving/ModelServingState.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace llaminar2
{
    class FrozenModelWeightSet;
    struct WeightBinding;

    /**
     * @brief Immutable model-owned extension attached to GraphConfig.
     *
     * Exposes generic graph-wide queries consumed by model-neutral engine and
     * planning code without leaking concrete model config headers into GraphTypes.h.
     */
    class IModelGraphExtension
    {
    public:
        virtual ~IModelGraphExtension() = default;

        /** @return Canonical architecture name owning this extension (e.g. "qwen4exp", "deepseek4", "nemochonk"). */
        [[nodiscard]] virtual const char *architectureName() const noexcept = 0;

        /** @return Residual/PP transport width, validating compute width consistency against @p d_model. */
        [[nodiscard]] virtual int residualWidth(int d_model) const { return d_model; }

        /** @return Vocabulary projection input width after any terminal mixer. */
        [[nodiscard]] virtual int terminalHeadWidth(int d_model) const { return d_model; }

        /** @return True when the residual stream is a widened multi-branch trunk. */
        [[nodiscard]] virtual bool usesResidualTrunk() const noexcept { return false; }

        /** @return Serving state geometry for models that do not store K/V in a selectable codec. */
        [[nodiscard]] virtual std::optional<ModelServingState> servingState() const { return std::nullopt; }

        /** @return Sparse-attention serving state kept beside K/V. */
        [[nodiscard]] virtual std::optional<SparseServingState> sparseServingState() const { return std::nullopt; }

        /** @return Shifted-MTP cache origin rule for this architecture. */
        [[nodiscard]] virtual MTPShiftedCacheOrigin mtpShiftedCacheOrigin() const noexcept
        {
            return MTPShiftedCacheOrigin::SuccessorPairsOnly;
        }

        /** @return True when a model-owned speculative verifier workspace is bound on this graph. */
        [[nodiscard]] virtual bool hasActiveModelVerifierWorkspace() const noexcept { return false; }
    };

    /** @brief Opaque model-owned per-layer legacy tensor weights attached to LayerWeights. */
    class IModelLayerWeights
    {
    public:
        virtual ~IModelLayerWeights() = default;
    };

    /** @brief Opaque model-owned per-layer frozen weight bindings attached to LayerWeightBindings. */
    class IModelLayerWeightBindings
    {
    public:
        virtual ~IModelLayerWeightBindings() = default;
        [[nodiscard]] virtual std::shared_ptr<const IModelLayerWeights> toLegacy() const = 0;
    };

    /** @brief Opaque model-owned model/depth-level legacy tensor weights attached to ModelWeights / MTPDepthWeights. */
    class IModelWeightBundle
    {
    public:
        virtual ~IModelWeightBundle() = default;
    };

    /** @brief Opaque model-owned model/depth-level frozen bindings attached to ModelWeightBindings / MTPDepthWeightBindings. */
    class IModelWeightBundleBindings
    {
    public:
        virtual ~IModelWeightBundleBindings() = default;
        [[nodiscard]] virtual std::shared_ptr<const IModelWeightBundle> toLegacy() const = 0;
    };

    using WeightBindingLookup = std::function<const WeightBinding *(const std::string &)>;

    /**
     * @brief Registry-dispatched model weight-binding loader used by makeModelWeightBindings().
     */
    class IModelWeightBindingLoader
    {
    public:
        virtual ~IModelWeightBindingLoader() = default;

        [[nodiscard]] virtual std::shared_ptr<const IModelWeightBundleBindings> tryLoadModelWeights(
            const FrozenModelWeightSet &weight_set) const
        {
            (void)weight_set;
            return nullptr;
        }

        [[nodiscard]] virtual std::shared_ptr<const IModelWeightBundleBindings> tryLoadNextNDepthWeights(
            const WeightBindingLookup &get) const
        {
            (void)get;
            return nullptr;
        }

        [[nodiscard]] virtual std::shared_ptr<const IModelLayerWeightBindings> tryLoadLayerWeights(
            const WeightBindingLookup &get,
            bool architecture_explicit = false) const
        {
            (void)get;
            (void)architecture_explicit;
            return nullptr;
        }
    };

    /**
     * @brief Global registry of model-owned weight-binding loaders (populated by registerBuiltinModels()).
     *
     * When a non-empty @p architecture is supplied, lookup dispatches strictly to the
     * loader registered for that architecture (returning nullptr if none is registered).
     * When @p architecture is empty, all registered loaders are probed and ambiguous
     * multi-loader matches throw std::logic_error rather than depending on registration order.
     */
    class ModelWeightBindingLoaderRegistry
    {
    public:
        static void registerLoader(std::string architecture,
                                   std::shared_ptr<const IModelWeightBindingLoader> loader);

        [[nodiscard]] static std::shared_ptr<const IModelWeightBundleBindings> loadModelWeights(
            const FrozenModelWeightSet &weight_set,
            std::string_view architecture = {});

        [[nodiscard]] static std::shared_ptr<const IModelWeightBundleBindings> loadNextNDepthWeights(
            const WeightBindingLookup &get,
            std::string_view architecture = {});

        [[nodiscard]] static std::shared_ptr<const IModelLayerWeightBindings> loadLayerWeights(
            const WeightBindingLookup &get,
            std::string_view architecture = {});
    };

} // namespace llaminar2
