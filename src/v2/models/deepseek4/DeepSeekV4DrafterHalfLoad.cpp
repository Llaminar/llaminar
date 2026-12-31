/** @file DeepSeekV4DrafterHalfLoad.cpp @brief See DeepSeekV4DrafterHalfLoad.h. */
#include "DeepSeekV4DrafterHalfLoad.h"

#include "DeepSeekV4PreparedDrafter.h"
#include "loaders/DeepSeekV4SharedFP8Source.h"
#include "loaders/GPUPreparedWeightPoolLayout.h"
#include "loaders/gpu_pipeline/LoadOrchestrator.h"
#include "tensors/BlockStructures.h"
#include "tensors/NativeQuantisedFormatInfo.h"

#include <algorithm>
#include <array>
#include <cstring>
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

/** @brief One participant's part of the routed experts of a stage, as [rows, width] of a single expert. */
struct ExpertHalf
{
    S source;
    int rows, width;
    bool byRows; ///< Whether whole rows are dropped. Otherwise every row is cut.
    [[nodiscard]] constexpr std::size_t rowBytes() const { return std::size_t(width) / 32u * sizeof(MXFP4Block); }
    [[nodiscard]] constexpr std::size_t run() const { return byRows ? rows * rowBytes() : rowBytes(); }
    [[nodiscard]] std::vector<std::size_t> wholeShape(int experts) const
    {
        return {std::size_t(byRows ? width : 2 * width), std::size_t(byRows ? 2 * rows : rows), std::size_t(experts)};
    }
};
constexpr int kHiddenWidth = L::kHidden, kHalfMiddle = L::kMiddle / L::kParticipants;
constexpr std::array<ExpertHalf, kDrafterExpertMatrices> kExperts{{{S::ExpertGate, kHalfMiddle, kHiddenWidth, true},
    {S::ExpertUp, kHalfMiddle, kHiddenWidth, true}, {S::ExpertDown, kHiddenWidth, kHalfMiddle, false}}};

std::string expertSlot(std::size_t stage, std::size_t role) { return "drafter." + std::to_string(stage) + ".half_experts." + std::to_string(role); }

/** @brief Reads one participant's experts from the mapped tensor of all experts. */
class ExpertHalfSource final : public WeightJobSource
{
public:
    ExpertHalfSource(std::span<const std::byte> whole, std::size_t run, unsigned half) : WeightJobSource(whole.size() / L::kParticipants), whole_(whole), run_(run), half_(half) {}

private:
    void readRange(std::size_t offset, std::span<std::byte> destination) const override { copyDrafterExpertHalves(whole_, run_, half_, offset, destination); }
    const std::span<const std::byte> whole_; ///< View of the mapped file, which the drafter's loader keeps open.
    const std::size_t run_;
    const unsigned half_;
};

constexpr std::size_t largestPlane()
{
    std::size_t most = 0;
    for (std::size_t i = 0; i < L::kPlanes; ++i) most = std::max(most, L::plane(static_cast<P>(i)).bytes());
    return most;
}

void planSlots(LoadOrchestrator &pool, int device, std::size_t stages, int experts, bool withDensePlanes = true)
{
    const auto *const format = native_quantised_formats::forQuantType("MXFP4");
    if (!format || experts < 1) throw std::logic_error("DeepSeek-V4 drafter halves need MXFP4 experts");
    const auto allocation = gpuPreparedWeightPoolAllocation(*format, GPUPreparedWeightPoolLayout::SourceNative);
    for (std::size_t stage = 0; stage < stages; ++stage)
        for (std::size_t role = 0; role < kExperts.size(); ++role)
        {
            const auto &e = kExperts[role];
            pool.planWeight(device, expertSlot(stage, role), experts * e.rows, e.width, allocation.payload_bytes_per_block, allocation.has_mins, allocation.has_emins,
                nativeQuantisedScalePlaneWidth(kNativeQuantisedMXFP4Codebook), std::size_t(experts) * e.rows * e.rowBytes());
        }
    if (!withDensePlanes) return;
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

bool hasDrafterExpertHalves(const DeepSeekV4DrafterManifest &m)
{
    for (std::size_t stage = 0; stage < m.stages(); ++stage)
        for (const auto &e : kExperts)
        {
            const auto &source = m.stage(stage, e.source).tensor;
            if (ggufToTensorType(source.type) != TensorType::MXFP4 || source.dimensions != e.wholeShape(m.block().experts)) return false;
        }
    return true;
}

bool hasDrafterHalves(const DeepSeekV4DrafterManifest &m)
{
    if (!hasDrafterExpertHalves(m)) return false;
    for (std::size_t stage = 0; stage < m.stages(); ++stage)
        for (const auto &[which, role] : kSources)
        {
            const auto &source = m.stage(stage, role).tensor;
            const auto cut = L::cut(which, 0u);
            if (ggufToTensorType(source.type) != TensorType::BF16 || source.dimensions != std::vector<std::size_t>{cut.rows, cut.width}) return false;
        }
    return true;
}

void copyDrafterExpertHalves(std::span<const std::byte> whole, std::size_t run, unsigned half, std::size_t offset, std::span<std::byte> output)
{
    if (!run || half >= L::kParticipants || whole.size() % (L::kParticipants * run) || offset > whole.size() / L::kParticipants ||
        output.size() > whole.size() / L::kParticipants - offset)
        throw std::invalid_argument("DeepSeek-V4 drafter: a part of the experts lies outside their tensor");
    while (!output.empty())
    {
        const std::size_t index = offset / run, within = offset % run, bytes = std::min(run - within, output.size());
        std::memcpy(output.data(), whole.data() + (L::kParticipants * index + half) * run + within, bytes);
        output = output.subspan(bytes);
        offset += bytes;
    }
}

DrafterHalfQuote quoteDrafterHalves(std::size_t stages, int experts, DeviceId device)
{
    LoadOrchestrator pool; // Planning only: it cannot allocate.
    pool.addDevice(device.ordinal);
    planSlots(pool, device.ordinal, stages, experts);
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

DrafterHalfQuote quoteDrafterExpertHalves(std::size_t stages, int experts, DeviceId device)
{
    LoadOrchestrator pool; // Planning only: it cannot allocate.
    pool.addDevice(device.ordinal);
    planSlots(pool, device.ordinal, stages, experts, /*withDensePlanes=*/false);
    DrafterHalfQuote quote;
    quote.retainedBytes = pool.getPool(device.ordinal)->totalPlannedBytes();
    quote.staging = resolveGPUWeightLoadMemoryGeometry(pool.getPool(device.ordinal)->maximumPlannedStagingBytes(), configuredGPUWeightLoadMemoryPolicy());
    quote.hostStagingBytes = quote.staging.host_staging_bytes;
    return quote;
}

std::shared_ptr<const DrafterHalves> DrafterHalves::load(const DeepSeekV4PreparedDrafter &drafter, unsigned half, IBackend &backend,
    const std::shared_ptr<PhysicalMemoryAuthority> &memory, bool withDensePlanes)
{
    const auto &m = drafter.manifest();
    const int device = drafter.device().ordinal;
    if (!drafter.device().is_cuda() || !memory || (withDensePlanes ? !hasDrafterHalves(m) : !hasDrafterExpertHalves(m)))
        throw std::invalid_argument(withDensePlanes ? "DeepSeek-V4 drafter halves need a CUDA participant and BF16 matrices"
                                                    : "DeepSeek-V4 drafter expert halves need a CUDA participant and MXFP4 experts");
    const auto geometry = (withDensePlanes ? quoteDrafterHalves(m.stages(), m.block().experts, drafter.device())
                                           : quoteDrafterExpertHalves(m.stages(), m.block().experts, drafter.device())).staging;
    auto pool = std::make_shared<LoadOrchestrator>(&backend, memory, PhysicalMemoryOwner::AdditionalModelWeights);
    pool->addDevice(device);
    planSlots(*pool, device, m.stages(), m.block().experts, withDensePlanes);
    pool->allocate(geometry.staging_slot_bytes, geometry.staging_stream_count);
    for (std::size_t stage = 0; stage < m.stages(); ++stage)
    {
        if (withDensePlanes)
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
        for (std::size_t role = 0; role < kExperts.size(); ++role)
        {
            const auto &e = kExperts[role];
            const auto *tensor = drafter.stage(stage, e.source).tensor;
            const auto bytes = std::size_t(m.block().experts) * e.rows * e.rowBytes();
            if (!tensor || !tensor->raw_data() || tensor->native_type() != TensorType::MXFP4 || tensor->size_bytes() != L::kParticipants * bytes)
                throw std::logic_error("DeepSeek-V4 drafter halves lost the MXFP4 source of the experts");
            WeightJob job{};
            job.name = expertSlot(stage, role);
            job.format = RepackFormat::MXFP4;
            job.raw_bytes = bytes;
            job.N = m.block().experts * e.rows;
            job.K = e.width;
            job.packed_group_rows = e.rows; // Every expert keeps the layout of a matrix of its own.
            job.bounded_source = std::make_shared<ExpertHalfSource>(std::span(static_cast<const std::byte *>(tensor->raw_data()), L::kParticipants * bytes), e.run(), half);
            pool->addWeightJob(device, job);
        }
    }
    pool->load();
    pool->finalize();
    return std::shared_ptr<const DrafterHalves>(new DrafterHalves(std::move(pool), device, half, m.block().experts, withDensePlanes));
}

const std::uint8_t *DrafterHalves::data(std::size_t stage, DrafterHalfPlane which) const
{
    if (!hasDensePlanes_) throw std::logic_error("DeepSeek-V4 drafter expert halves have no dense FP8 planes");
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

DeviceNativeQuantisedMatrixDesc DrafterHalves::expert(std::size_t stage, std::size_t role, int expert) const
{
    if (role >= kExperts.size() || expert < 0 || expert >= experts_) throw std::out_of_range("DeepSeek-V4 drafter has no such expert matrix");
    const auto &e = kExperts[role];
    const auto slot = pool_->getPool(device_)->getSlot(expertSlot(stage, role));
    const std::size_t blocks = std::size_t(e.rows) * e.width / 32u, payload = blocks * sizeof(MXFP4Block::qs);
    if (!slot || slot->payload_bytes < payload * experts_ || slot->scales_bytes < blocks * experts_) throw std::out_of_range("DeepSeek-V4 drafter experts are missing");
    DeviceNativeQuantisedMatrixDesc d{};
    d.payload = slot->d_native_quantised_payload + payload * expert;
    d.scales = static_cast<const std::uint8_t *>(slot->d_native_quantised_scales) + blocks * expert; // One exponent byte per block.
    d.n = e.rows;
    d.k = e.width;
    d.blocks_per_row = static_cast<std::uint32_t>(e.width) / 32u;
    d.codebook_id = kNativeQuantisedMXFP4Codebook;
    d.allocation_payload_bytes_per_block = sizeof(MXFP4Block::qs);
    d.metadata_layout = slot->metadata_layout;
    return d;
}

std::shared_ptr<const SharedFP8PreparedOwner> DrafterHalves::shared(std::size_t stage) const
{
    const auto plane = [&](P which) { return std::span<const unsigned char>{data(stage, which), L::plane(which).bytes()}; };
    return std::make_shared<const SharedFP8PreparedOwner>(SharedFP8PreparedOwner::bind(plane(P::SharedGateUp), plane(P::SharedDown), pool_));
}
} // namespace llaminar2::deepseek4
