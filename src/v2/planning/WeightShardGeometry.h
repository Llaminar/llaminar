/**
 * @file WeightShardGeometry.h
 * @brief Schema-owned TP geometry shared by physical sizing and work estimation.
 *
 * This metadata-only contract retains the N/K distinction that an element
 * fraction loses. It owns no capacity, allocation, tensor, or device state.
 * Source offsets are deliberately not implied: fused QKV/GDN shapes can be
 * assembled from disjoint source intervals and must use the production slicer
 * when materialized. Expert residency counts are not routed-token frequencies.
 */
#pragma once
#include "backends/DeviceId.h"
#include "config/TensorParallelConfig.h"
#include "execution/local_execution/graph/GraphSchema.h"
#include "loaders/WeightIdentity.h"
#include "tensors/NativeWeightSourceWindow.h"
#include <cstddef>
#include <optional>

namespace llaminar2
{
    class PlanningClassifiedTensor;
    struct ModelMemoryProfile;
    struct TensorSizeInfo;
    class MoEExpertProjectionOwnership;

    /** @brief Exact logical matrix shape, before native packing or padding. */
    struct WeightShardMatrix
    {
        size_t rows;
        size_t columns;
        size_t instances; ///< One for ordinary weights, resident cardinality for expert parents.
        /** @brief Value comparison includes the independent expert axis. */
        bool operator==(const WeightShardMatrix &) const = default;
    };

    /**
     * @brief Identify the original shared intermediate axis of one source matrix.
     * @param role Original schema weight role.
     * @param rows Complete logical output dimension.
     * @param columns Complete logical input dimension.
     * @param native_shared_ffn_width Axis authenticated by the original native TP binder, if present.
     * @return Native axis for a bound shared projection, or no override for a logical FFN interval.
     * @throws std::invalid_argument If a shared source matrix disagrees with the bound axis.
     */
    [[nodiscard]] std::optional<int> originalSharedFFNWidth(WeightRole role, size_t rows, size_t columns,
        std::optional<int> native_shared_ffn_width);

    /** @brief Validated participant-local geometry, with no memory-admission authority. */
    class WeightShardGeometry final
    {
    public:
        /** @return Logical elements, not allocated bytes or per-token memory traffic. */
        size_t elements() const noexcept { return elements_; }
        /** @return Exact matrix geometry if the source describes a matrix, otherwise absence. */
        const std::optional<WeightShardMatrix> &matrix() const noexcept { return matrix_; }
        /** @return Exact original native window when the schema requires indivisible encoded blocks. */
        const std::optional<NativeWeightSourceWindow> &nativeWindow() const noexcept { return native_window_; }
    private:
        friend class WeightShardGeometryResolver;
        /** @brief Only the validating resolver may publish complete geometry. */
        WeightShardGeometry(size_t elements, std::optional<WeightShardMatrix> matrix,
                            std::optional<NativeWeightSourceWindow> native_window = {})
            : elements_(elements), matrix_(matrix), native_window_(native_window) {}
        size_t elements_;
        std::optional<WeightShardMatrix> matrix_;
        std::optional<NativeWeightSourceWindow> native_window_;
    };

    /** @brief Original source identity is distinct from equal logical matrix dimensions. */
    enum class WeightSourceStorageView { WholeOriginal, DeclaredSlice };

    /**
     * @brief Participant-bound compiler that resolves schema rules once, not per tensor.
     *
     * The borrowed profile must outlive this setup-only compiler. Results retain
     * no profile reference, allocation owner, device handle or admission ledger.
     */
    class WeightShardGeometryResolver final
    {
    public:
        /**
         * @brief Bind exact TP ownership and the canonical model schema.
         * @param profile Immutable model metadata, borrowed for this compiler's lifetime.
         * @param device Exact physical participant.
         * @param shard_index Local TP coordinate, not discovery or execution rank.
         * @param total_shards Positive TP degree.
         * @param assignment Exact local assignment, absent for equal semantic partitions.
         * @throws std::invalid_argument for mismatched or invalid ownership.
         */
        WeightShardGeometryResolver(const ModelMemoryProfile &profile, DeviceId device,
            int shard_index = 0, int total_shards = 1,
            const std::optional<DeviceShardingAssignment> &assignment = {});
        /**
         * @brief Preserve source N/K/expert axes through schema-directed partitioning.
         * @param tensor One original native tensor inventory entry.
         * @param resident_experts Explicit overlay residency; replaces ordinary
         *        expert-axis apportionment without dividing individual experts.
         * @return Validated shape; vectors and element-only metadata have no matrix.
         * @throws std::exception for malformed ownership, geometry or overflow.
         *
         * A GEMM consumer must reject absent matrix geometry. Source intervals
         * are not implied by shape: fused QKV/GDN can use disjoint source spans.
         */
        WeightShardGeometry resolve(const TensorSizeInfo &tensor,
            std::optional<size_t> resident_experts = {}) const;
        /**
         * @brief Resolve one source-bound retained classification without parsing its name again.
         * @param tensor View minted only by the exact immutable metadata profile borrowed by this resolver.
         * @param resident_experts Same explicit residency contract as the original source API.
         * @return Canonical schema-directed geometry, byte-identical to original source resolution.
         * @throws std::invalid_argument for a view from another metadata authority.
         */
        WeightShardGeometry resolve(const PlanningClassifiedTensor &tensor,
            std::optional<size_t> resident_experts = {}) const;
        /**
         * @brief Resolve an explicit projection layout without applying TP twice.
         * @param tensor Complete original routed projection inventory.
         * @param ownership Immutable source/slice contract used by preparation.
         * @param owned_experts Exact owner count, not a count of down replicas.
         * @return Local N/K and the role's independently resolved expert cardinality.
         * @throws std::invalid_argument when source metadata and the contract disagree.
         */
        WeightShardGeometry resolve(const TensorSizeInfo &tensor,
            const MoEExpertProjectionOwnership &ownership, size_t owned_experts) const;
        /** @brief Apply original projection ownership using a role sealed by this same immutable source. */
        WeightShardGeometry resolve(const PlanningClassifiedTensor &tensor,
            const MoEExpertProjectionOwnership &ownership,size_t owned_experts) const;
        /**
         * @brief Project the actual schema's source-loading declaration, not just shape equality.
         * @param tensor Original source whose TP policy is being resolved.
         * @return Whole original source for an unsharded/replicated view, otherwise a declared slice.
         *
         * A full coordinate range under a slicing policy may still carry
         * presliced runtime metadata and cannot donate a full-source alias.
         */
        WeightSourceStorageView sourceStorageView(const TensorSizeInfo &tensor) const;
    private:
        /** @brief Shared canonical arithmetic; callers supply either original inference or sealed source classification. */
        WeightShardGeometry resolveClassified(const TensorSizeInfo &tensor,WeightRole role,
            std::optional<size_t> resident_experts) const;
        /** @brief Shared original projection arithmetic after role/source authentication. */
        WeightShardGeometry resolveProjectionClassified(const TensorSizeInfo &tensor,WeightRole role,
            const MoEExpertProjectionOwnership &ownership,size_t owned_experts) const;
        const ModelMemoryProfile &profile_;
        int shard_index_, total_shards_;
        std::optional<DeviceShardingAssignment> assignment_;
        std::optional<WeightShardingConfig> sharding_;
    };
}
