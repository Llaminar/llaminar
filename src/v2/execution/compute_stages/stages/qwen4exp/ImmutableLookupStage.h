/**
 * @file ImmutableLookupStage.h
 * @brief Backend-neutral selected native-row gather at an explicit storage boundary.
 *
 * CPU execution calls the immutable RAM/mmap table directly. Hosted GPU lookup
 * uses its exact retained I/O boundary. Resident GPU lookup reads the admitted
 * original-format device table directly and owns no host protocol or native-row
 * scratch. All modes retain their exact source and prepared operand identities.
 */
#pragma once
#include "Qwen4ExpPrimitiveStage.h"
#include "../../../qwen4exp/ImmutableLookupExecutionBoundary.h"
#include "../../../qwen4exp/Qwen4ExpPreparedStorage.h"
#include "../../../mtp/DeviceGenerationControlBinding.h"
#include "../../../../collective/IGlobalTPContext.h"
#include "../../../../loaders/ResidentImmutableRowTable.h"
#include <cstddef>
#include <memory>
#include <variant>
#include <vector>

namespace llaminar2
{
/** @brief One native immutable lookup operation with participant-local output. */
class Qwen4ExpEarlyLookupFrame;
class ImmutableLookupStage final : public IComputeStage
{
public:
    /** @brief CPU execution directly borrows the model-owned native row table. */
    struct CPUStorage
    {
        std::shared_ptr<HostImmutableRowProvider> table;
        Qwen4ExpIntBinding nativeRows; ///< Exact host-gather scratch, absent from resident GPU mode.
        const IGlobalTPContext *global_tp_ctx = nullptr; ///< Non-null only for CPU fixed-head sharded PLE.
        std::size_t shard_first_head = 0; ///< First n-gram head owned by this rank when sharded.
        std::size_t shard_head_count = 0; ///< 0 => whole table; >0 => CPU fixed-head shard head count.
        int shard_index = 0;
        int total_shards = 1;
    };
    /** @brief GPU execution retains its explicit I/O boundary and protocol arena. */
    struct GPUStorage
    {
        std::shared_ptr<qwen4exp::ImmutableLookupExecutionBoundary> boundary;
        Qwen4ExpIntBinding state; ///< Exact 64-byte persistent protocol owner.
        Qwen4ExpIntBinding nativeRows; ///< Exact device response scratch for the explicit host service.
    };
    /** @brief Direct device lookup retains the admitted model owner and original controller words. */
    struct ResidentGPUStorage
    {
        std::shared_ptr<const ResidentImmutableRowTable> table;
        DeviceGenerationControlBinding control;
    };
    using Storage = std::variant<CPUStorage, GPUStorage, ResidentGPUStorage>;
    /** @brief Immutable storage policy, exact extents and typed output views. */
    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        Qwen4ExpStageRows rows;
        Qwen4ExpIntBinding ids; ///< [M,16] INT64 packed in INT32 arena backing.
        Qwen4ExpFloatBinding output; ///< [M,16,rowElements] decoded values.
        TensorType format; ///< Authenticated GGUF source type.
        int rowElements; ///< Logical values per lookup row.
        std::size_t rowBytes; ///< Native bytes per lookup row.
        Storage storage;
    };
    /** @brief Authenticate storage/device identity and all admitted view capacities. */
    explicit ImmutableLookupStage(Params params);
    /** @brief Execute direct CPU I/O or record the retained GPU protocol and decoder. */
    bool execute(IDeviceContext *context) override;
    /** @brief Seal already-prepared roots and join resident upload completion on the exact capture stream. */
    bool prepareGraphLaunch(IDeviceContext *context, void *stream) override;
    /** @brief Event joins and pointer seals happen once before capture, never on each replay. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    { return GraphLaunchPreparationPolicy::CaptureOnly; }
    /** @brief Include source/tier/control/geometry identity and reject drift in prepared operands. */
    std::uint64_t graphCaptureVariantSignature() const override;
    /** @brief Stable semantic operation shared by all backends. */
    ComputeStageType type() const override { return ComputeStageType::QWEN4EXP_NGRAM_LOOKUP; }
    /** @brief Native decoding is linear in the exact gathered values. */
    std::size_t estimatedFlops() const override;
    /** @brief Return declared maximum read/write traffic, excluding unused table bytes. */
    std::size_t estimatedMemoryBytes() const override;
    /** @brief Only the explicitly bound participant backend can execute this stage. */
    bool supportsBackend(ComputeBackendType backend) const override;
    /** @brief Publish canonical output and arena dependencies without host device reads. */
    StageDumpInfo buildDumpInfoImpl() const override;
    /** @brief All storage is admitted before stage construction. */
    StageBufferRequirements getBufferRequirements() const override { return {}; }
    /** @brief Declare exact arena identities; table/channel lifetime is retained by Params. */
    StageBufferContract bufferContract() const override;
    /** @brief CPU M=1 immutable table lookups run gather on one thread and decode collectively in team. */
    CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override;
    /** @brief Seal CPU prepared pointers once on master before collective team entry. */
    void prepareForRetainedTeam(IDeviceContext *context) override;
private:
    friend class Qwen4ExpEarlyLookupFrame;
    /** @brief Split operations are constructible only through the graph-local exact-once frame. */
    enum class Operation { Complete, Publish, Consume };
    /** @brief Bind one operation-specific immutable preparation and arena contract. */
    ImmutableLookupStage(Params params,Operation operation);
    Operation operation_=Operation::Complete;
    /** @brief Resolve a prebound arena view on the exact execution participant. */
    template<typename T,TensorType Type> T *pointer(Qwen4ExpArenaBinding<Type> binding) const;
    /** @brief Resolve an optional live count without reading GPU contents on the host. */
    const std::int32_t *liveCount() const;
    /** @return The explicit host-service scratch, or no scratch for direct resident lookup. */
    std::optional<Qwen4ExpIntBinding> nativeRows() const;
    Params params_;
    std::optional<Qwen4ExpPreparedStorage> prepared_; ///< Immutable arena pointer/runtime seal.
    std::unique_ptr<qwen4exp::IImmutableResidentLookupKernels> resident_kernels_; ///< Setup-owned codebook bundle.
    std::optional<ImmutableNativeDeviceRead> resident_read_; ///< Exact-stream setup event acquire.
    std::vector<std::int64_t> sharded_local_ids_; ///< Pre-allocated per-rank ID slice for CPU fixed-head gather.
    std::vector<std::byte> sharded_local_native_; ///< Pre-allocated per-rank gathered native rows before allgather.
    std::vector<std::byte> sharded_gathered_native_; ///< Pre-allocated allgather destination across shards.
    bool team_gather_ok_ = true;
};
} // namespace llaminar2
