/**
 * @file PooledKVAppendStage.h
 * @brief Write one participant-local layer of a pre-admitted CPU KV block suffix.
 *
 * This graph node never allocates, admits frames or publishes a root. It
 * writes its own projected rows into the original forward transaction; the
 * following attention node consumes the completed native layer.
 */
#pragma once
#include "../IComputeStage.h"
#include "../StageParamsBase.h"

namespace llaminar2
{
class ActivationRotation;
class TurboQuantContext;
class PooledKVBlockForward;

class PooledKVAppendStage final : public IComputeStage
{
public:
    /** @brief Declarative binding of exact projected rows to an original CPU serving seat. */
    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        const ITensor *K = nullptr; ///< CPU FP32 keys after position encoding.
        const ITensor *V = nullptr; ///< CPU FP32 values of the same projection.
        PooledKVBlockForward *forward = nullptr; ///< Owner of the pre-admitted all-layer suffix.
        int layer_idx = -1; ///< Section of the pages that holds K and V of this layer.
        int live_rows = 1;  ///< Live token rows belonging to this request.
        int row_offset = 0; ///< First token row of this request in the projection.
        const ActivationRotation *kv_rotation = nullptr; ///< Original graph Q16_1 basis retained by its runner.
        const TurboQuantContext *turboquant_ctx = nullptr; ///< Value rotations of a tq4 or tq cache.
        /**
         * The graph has no attention reader of this layer (a KV-only MTP
         * predictor row): the append completes the layer itself so the
         * transaction can commit.
         */
        bool completes_layer = false;
    };

    /** @brief Bind a packed block append node. */
    explicit PooledKVAppendStage(Params params);
    /** @brief Write the exact layer into the original prepared transaction. */
    bool execute(IDeviceContext *ctx) override;
    /** @return The common cache-append scheduler classification. */
    ComputeStageType type() const override { return ComputeStageType::KV_CACHE_APPEND; }
    /** @return Admission is currently CPU-only; no other backend silently substitutes. */
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
    /** @return The diagnostic name of this packed append node. */
    std::string name() const override { return "PooledKVAppend"; }
    /** @return Projection geometry and the exact written layer for diagnostic capture. */
    StageDumpInfo buildDumpInfoImpl() const override;
private:
    Params params_;
};
} // namespace llaminar2
