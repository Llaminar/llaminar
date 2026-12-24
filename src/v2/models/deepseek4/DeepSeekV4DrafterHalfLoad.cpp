/** @file DeepSeekV4DrafterHalfLoad.cpp @brief See DeepSeekV4DrafterHalfLoad.h. */
#include "DeepSeekV4DrafterHalfLoad.h"

#include "DeepSeekV4PreparedDrafter.h"
#include "loaders/DeepSeekV4SharedFP8Source.h"
#include "loaders/gpu_pipeline/LoadOrchestrator.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4
{
namespace
{
using P = DrafterHalfPlane;
using L = DrafterHalfLayout;
using S = DrafterStageWeight;
constexpr int kRecordBytes = 16; ///< Granularity of the byte-for-byte uploader.
constexpr std::array<std::pair<P, S>, 8> kSources{{{P::QueryA, S::QueryA}, {P::KV, S::KV}, {P::QueryB, S::QueryB}, {P::OutputA, S::AttentionOutputA},
    {P::OutputB, S::AttentionOutputB}, {P::SharedGateUp, S::SharedGate}, {P::SharedGateUp, S::SharedUp}, {P::SharedDown, S::SharedDown}}};

std::string slotName(std::size_t stage, P which) { return "drafter." + std::to_string(stage) + ".half_e4m3." + std::to_string(static_cast<int>(which)); }

constexpr std::size_t largestPlane()
{
    std::size_t most = 0;
    for (std::size_t i = 0; i < L::kPlanes; ++i) most = std::max(most, L::plane(static_cast<P>(i)).bytes());
    return most;
}

void planSlots(LoadOrchestrator &pool, int device, std::size_t stages)
{
    for (std::size_t stage = 0; stage < stages; ++stage)
        for (std::size_t i = 0; i < L::kPlanes; ++i)
        {
            const auto which = static_cast<P>(i);
            const auto bytes = L::plane(which).bytes();
            if (bytes % kRecordBytes) throw std::logic_error("DeepSeek-V4 drafter half does not fill whole upload records");
            pool.planRawWeight(device, slotName(stage, which), static_cast<int>(bytes / kRecordBytes), kRecordBytes, bytes);
        }
}

/** @brief Packs one operand into the pinned slot of the uploader. */
class HalfSource final : public WeightJobSource
{
public:
    HalfSource(const DrafterHalfSources &sources, unsigned half, P which, std::shared_ptr<PhysicalMemoryAuthority> memory)
        : WeightJobSource(L::plane(which).bytes()), sources_(sources), half_(half), which_(which), memory_(std::move(memory)) {}

private:
    void readRange(std::size_t offset, std::span<std::byte> destination) const override
    {
        if (offset || destination.size() != sizeBytes()) throw std::invalid_argument("DeepSeek-V4 drafter half requires one complete upload slot");
        const std::span output(reinterpret_cast<std::uint8_t *>(destination.data()), destination.size());
        const auto words = drafterHalfScratchWords(which_);
        if (!words) return packDrafterHalfPlane(sources_, half_, which_, output, {});
        withSharedFP8HostScratch(memory_, DeviceId::cpu(), words, [&](std::span<std::uint16_t> scratch) { packDrafterHalfPlane(sources_, half_, which_, output, scratch); });
    }
    const DrafterHalfSources sources_; ///< Views of the mapped file, which the drafter's loader keeps open.
    const unsigned half_;
    const P which_;
    const std::shared_ptr<PhysicalMemoryAuthority> memory_;
};
} // namespace

bool hasDrafterHalves(const DeepSeekV4DrafterManifest &m)
{
    for (std::size_t stage = 0; stage < m.stages(); ++stage)
        for (const auto &[which, role] : kSources)
        {
            const auto &source = m.stage(stage, role).tensor;
            const auto cut = L::cut(which, 0u);
            if (ggufToTensorType(source.type) != TensorType::BF16 || source.dimensions != std::vector<std::size_t>{cut.rows, cut.width}) return false;
        }
    return true;
}

DrafterHalfQuote quoteDrafterHalves(std::size_t stages, DeviceId device)
{
    LoadOrchestrator pool; // Planning only: it cannot allocate.
    pool.addDevice(device.ordinal);
    planSlots(pool, device.ordinal, stages);
    DrafterHalfQuote quote;
    quote.retainedBytes = pool.getPool(device.ordinal)->totalPlannedBytes();
    quote.staging = resolveGPUWeightLoadMemoryGeometry(largestPlane(), configuredGPUWeightLoadMemoryPolicy());
    std::size_t scratch = 0;
    for (std::size_t i = 0; i < L::kPlanes; ++i) scratch = std::max(scratch, drafterHalfScratchWords(static_cast<P>(i)) * sizeof(std::uint16_t));
    quote.hostStagingBytes = quote.staging.host_staging_bytes + scratch;
    if (quote.staging.staging_slot_bytes < largestPlane())
        throw std::invalid_argument("DeepSeek-V4 drafter halves need a weight staging slot of " + std::to_string(largestPlane()) + " bytes");
    return quote;
}

std::shared_ptr<const DrafterHalves> DrafterHalves::load(const DeepSeekV4PreparedDrafter &drafter, unsigned half, IBackend &backend,
    const std::shared_ptr<PhysicalMemoryAuthority> &memory)
{
    const auto &m = drafter.manifest();
    const int device = drafter.device().ordinal;
    if (!drafter.device().is_cuda() || !memory || !hasDrafterHalves(m)) throw std::invalid_argument("DeepSeek-V4 drafter halves need a CUDA participant and BF16 matrices");
    const auto geometry = quoteDrafterHalves(m.stages(), drafter.device()).staging;
    auto pool = std::make_shared<LoadOrchestrator>(&backend, memory, PhysicalMemoryOwner::AdditionalModelWeights);
    pool->addDevice(device);
    planSlots(*pool, device, m.stages());
    pool->allocate(geometry.staging_slot_bytes, geometry.staging_stream_count);
    for (std::size_t stage = 0; stage < m.stages(); ++stage)
    {
        const auto words = [&](S role) {
            const auto *tensor = drafter.stage(stage, role).tensor;
            const auto *data = static_cast<const std::uint16_t *>(tensor->raw_data());
            if (!data || tensor->native_type() != TensorType::BF16) throw std::logic_error("DeepSeek-V4 drafter half lost its BF16 source");
            return std::span<const std::uint16_t>(data, tensor->size_bytes() / sizeof(std::uint16_t));
        };
        const DrafterHalfSources sources{words(S::QueryA), words(S::KV), words(S::QueryB), words(S::AttentionOutputA), words(S::AttentionOutputB),
            words(S::SharedGate), words(S::SharedUp), words(S::SharedDown)};
        for (std::size_t i = 0; i < L::kPlanes; ++i)
        {
            const auto which = static_cast<P>(i);
            WeightJob job{};
            job.name = slotName(stage, which);
            job.format = RepackFormat::RAW_FP;
            job.raw_bytes = L::plane(which).bytes();
            job.N = static_cast<int>(job.raw_bytes / kRecordBytes);
            job.K = kRecordBytes;
            job.bounded_source = std::make_shared<HalfSource>(sources, half, which, memory);
            pool->addWeightJob(device, job);
        }
    }
    pool->load();
    pool->finalize();
    return std::shared_ptr<const DrafterHalves>(new DrafterHalves(std::move(pool), device, half));
}

const std::uint8_t *DrafterHalves::data(std::size_t stage, DrafterHalfPlane which) const
{
    const auto slot = pool_->getPool(device_)->getSlot(slotName(stage, which));
    if (!slot || slot->payload_bytes != L::plane(which).bytes()) throw std::out_of_range("DeepSeek-V4 drafter half is missing");
    return reinterpret_cast<const std::uint8_t *>(slot->d_native_quantised_payload);
}

decode_flow::ExactMatrix DrafterHalves::matrix(std::size_t stage, DrafterHalfPlane which) const
{
    if (which >= P::SharedGateUp) throw std::invalid_argument("DeepSeek-V4 drafter: the shared expert is no plain FP8 matrix");
    const auto *const base = data(stage, which);
    return {base, base + L::plane(which).codes};
}

std::shared_ptr<const SharedFP8PreparedOwner> DrafterHalves::shared(std::size_t stage) const
{
    const auto plane = [&](P which) { return std::span<const unsigned char>{data(stage, which), L::plane(which).bytes()}; };
    return std::make_shared<const SharedFP8PreparedOwner>(SharedFP8PreparedOwner::bind(plane(P::SharedGateUp), plane(P::SharedDown), pool_));
}
} // namespace llaminar2::deepseek4
