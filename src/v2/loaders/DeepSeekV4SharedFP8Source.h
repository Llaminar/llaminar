#pragma once
/** @file DeepSeekV4SharedFP8Source.h
 * @brief Authenticate and pack a TP-local shared expert from original BF16 operands.
 */
#include "DeepSeekV4SharedFP8WeightRole.h"
#include "gpu_pipeline/DeviceLoadPipeline.h"
#include "gpu_pipeline/LoadOrchestrator.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8PreparedPlanes.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8WeightEncoding.h"
#include <array>
#include <cstring>
#include <functional>
#include "memory/CPUStorageRoot.h"

namespace llaminar2::deepseek4 {
/** @brief Collect the three logical jobs for one admitted layer and device. */
class SharedFP8TripletJobs {
public:
    void add(WeightRole role, unsigned output, unsigned reduction, std::size_t job)
    {
        const auto matrix = sharedFP8MatrixRole(role);
        if (!matrix || !sharedFP8MatrixShape(*matrix, output, reduction))
            throw std::invalid_argument("DeepSeek-V4 shared FP8 job has invalid role or shape");
        auto &slot = jobs_[static_cast<unsigned>(*matrix)];
        if (slot) throw std::invalid_argument("DeepSeek-V4 shared FP8 has a duplicate logical job");
        slot = job;
    }

    [[nodiscard]] std::array<std::size_t, 3> ordered() const
    {
        if (!jobs_[0] || !jobs_[1] || !jobs_[2])
            throw std::invalid_argument("DeepSeek-V4 shared FP8 missing a logical job");
        return {*jobs_[0], *jobs_[1], *jobs_[2]};
    }

private:
    std::array<std::optional<std::size_t>, 3> jobs_{};
};

/** @brief Reject triplets assembled across distinct model or placement scopes. */
inline void requireSharedFP8Scope(const WeightIdentity &gate, const WeightIdentity &peer)
{
    if (gate.model_id != peer.model_id || gate.layer < 0 || gate.layer != peer.layer ||
        gate.pp_stage != peer.pp_stage || gate.tp_domain != peer.tp_domain ||
        gate.tp_rank_or_device_index != peer.tp_rank_or_device_index ||
        gate.overlay_domain != peer.overlay_domain ||
        gate.overlay_participant_index != peer.overlay_participant_index ||
        gate.overlay_participant_world_rank != peer.overlay_participant_world_rank)
        throw std::invalid_argument("DeepSeek-V4 shared FP8 triplet crosses a frozen placement scope");
}

/** @brief Plan only the physical payloads, with the same record geometry used by upload. */
template<class Planner>
inline void planSharedFP8Payloads(Planner &planner, int device,
    const std::string &gateName, const std::string &downName)
{
    using G = SharedFP8Geometry;
    if (gateName.empty() || downName.empty() || gateName == downName)
        throw std::invalid_argument("DeepSeek-V4 shared FP8 requires two distinct payload identities");
    const auto plan = [&](const std::string &name, G::Matrix role) {
        planner.planRawWeight(device, name, static_cast<int>(G::payloadRecords(role)),
            G::payloadRecordBytes, G::ownerPayloadBytes(role));
    };
    plan(gateName, G::Matrix::Gate);
    plan(downName, G::Matrix::Down);
}

/** @brief Submit an already prepared payload through the existing byte-for-byte uploader.
 * The caller retains the staging bytes until the orchestrator drains the job. */
[[nodiscard]] inline WeightJob sharedFP8UploadJob(std::string name,
    SharedFP8Geometry::Matrix matrix, std::span<const std::uint8_t> payload)
{
    using G = SharedFP8Geometry;
    const auto records = G::payloadRecords(matrix);
    if (!records || payload.size() != G::ownerPayloadBytes(matrix) || !payload.data())
        throw std::invalid_argument("DeepSeek-V4 shared FP8 upload payload extent");
    WeightJob job{};
    job.name = std::move(name);
    job.host_raw_data = payload.data();
    job.raw_bytes = payload.size();
    job.format = RepackFormat::RAW_FP;
    job.N = static_cast<int>(records);
    job.K = G::payloadRecordBytes;
    return job;
}

/** @brief Resolve the two uploaded slots and retain their allocating orchestrator. */
[[nodiscard]] inline std::shared_ptr<const SharedFP8PreparedOwner> bindSharedFP8PoolOwner(
    const std::shared_ptr<LoadOrchestrator> &owner, int device, const std::string &gateName,
    const std::string &downName)
{
    const auto *pool = owner ? owner->getPool(device) : nullptr;
    if (!pool || !pool->isAllocated())
        throw std::invalid_argument("DeepSeek-V4 shared FP8 requires an allocated weight pool");
    const auto gate = pool->getSlot(gateName), down = pool->getSlot(downName);
    if (!gate || !down)
        throw std::invalid_argument("DeepSeek-V4 shared FP8 missing uploaded payload slot");
    return std::make_shared<const SharedFP8PreparedOwner>(SharedFP8PreparedOwner::bind(
        {gate->d_native_quantised_payload, gate->payload_bytes},
        {down->d_native_quantised_payload, down->payload_bytes}, owner));
}

/** @brief Produce directly into the uploader's pinned slot. The producer owns
 * its source lifetimes and must acquire accounted cold scratch per call. */
class SharedFP8UploadSource final : public WeightJobSource {
public:
    using Producer = std::function<void(std::span<std::uint8_t>)>;

    SharedFP8UploadSource(SharedFP8Geometry::Matrix matrix, Producer producer)
        : WeightJobSource(SharedFP8Geometry::ownerPayloadBytes(matrix)), producer_(std::move(producer))
    {
        if (!producer_) throw std::invalid_argument("DeepSeek-V4 shared FP8 missing upload producer");
    }

private:
    void readRange(std::size_t offset, std::span<std::byte> destination) const override
    {
        if (offset || destination.size() != sizeBytes())
            throw std::invalid_argument("DeepSeek-V4 shared FP8 requires a whole payload upload slot");
        producer_({reinterpret_cast<std::uint8_t *>(destination.data()), destination.size()});
    }
    const Producer producer_;
};

/** @brief Queue a whole-payload producer, never an unowned host pointer. */
[[nodiscard]] inline WeightJob sharedFP8UploadJob(std::string name,
    SharedFP8Geometry::Matrix matrix, SharedFP8UploadSource::Producer produce)
{
    using G = SharedFP8Geometry;
    auto source = std::make_shared<SharedFP8UploadSource>(matrix, std::move(produce));
    WeightJob job{};
    job.name = std::move(name);
    job.raw_bytes = source->sizeBytes();
    job.format = RepackFormat::RAW_FP;
    job.N = static_cast<int>(G::payloadRecords(matrix));
    job.K = G::payloadRecordBytes;
    job.bounded_source = std::move(source);
    return job;
}

/** @brief Serialize actual host scratch materialization against the original PMA owner. */
template<class Consumer>
inline void withSharedFP8HostScratch(const std::shared_ptr<PhysicalMemoryAuthority> &memory,
    DeviceId host, std::size_t words, Consumer &&consume)
{
    const auto transaction = memory->acquireCPUWeightSourceTransaction(host);
    const CPUStorageRoot<std::uint16_t> root(words, PhysicalMemoryOwner::WeightLoadStaging,
        host, CPUStoragePlacement::local(), CPUStorageInitialization::Uninitialized);
    auto storage = root.allocate(memory);
    consume(std::span<std::uint16_t>(storage.data(), words));
}

struct SharedFP8SourcePlane {
    WeightRole role;
    int layer;
    unsigned output, reduction;
    std::span<const std::uint16_t> bf16;
};

/** @brief Copy one exact native source into caller-owned aligned BF16 staging.
 * A bounded reader provides the same bytes as the mapped-source arm. */
template<class Reader>
inline void readSharedFP8BF16(std::span<std::uint16_t> destination, const void *mapped,
    std::size_t nativeBytes, Reader &&readBounded)
{
    auto bytes = std::as_writable_bytes(destination);
    if (bytes.empty() || nativeBytes != bytes.size())
        throw std::invalid_argument("DeepSeek-V4 shared FP8 BF16 source byte extent");
    if (mapped)
        std::memmove(bytes.data(), mapped, bytes.size());
    else
        readBounded(bytes);
}

inline void prepareSharedFP8Payloads(const std::array<SharedFP8SourcePlane, 3> &source,
    std::span<std::uint8_t> gateUp, std::span<std::uint8_t> down,
    std::span<std::uint8_t> staging)
{
    using M = SharedFP8Geometry::Matrix;
    constexpr std::array roles{M::Gate, M::Up, M::Down};
    const int layer = source.front().layer;
    for (std::size_t i = 0; i < roles.size(); ++i) {
        const auto &p = source[i];
        if (layer < 0 || p.layer != layer || sharedFP8MatrixRole(p.role) != roles[i] ||
            !sharedFP8MatrixShape(roles[i], p.output, p.reduction) ||
            !p.bf16.data() || p.bf16.size() != std::size_t(p.output) * p.reduction)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 requires an ordered rank-local BF16 triplet from one layer");
    }
    SharedFP8WeightEncoding::packPayloads(source[0].bf16, source[1].bf16, source[2].bf16,
        gateUp, down, staging);
}
}
