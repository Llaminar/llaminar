/**
 * @file Test__DeepSeekV41StageContracts.cpp
 * @brief Who writes and who reads the state that crosses DeepSeek-V4.1 layers, as the attention stages declare it.
 *
 * Every layer of the small directory gets its production stage over the arena that planning prices. The contracts then
 * have to agree with the layer policy, and every read must name the region that its source layer wrote last.
 */
#include "DeepSeekV41MetadataFixture.h"
#include "execution/compute_stages/stages/CPULMHeadShadowScreen.h"
#include "execution/compute_stages/stages/deepseek41/DeepSeekV41PreAttentionStage.h"
#include "execution/compute_stages/stages/deepseek41/DeepSeekV41StreamStage.h"
#include "kernels/KernelFactory.h"
#include "loaders/HostImmutableRowProvider.h"
#include "loaders/PreparedWeightStore.h"
#include "memory/BufferArena.h"
#include "memory/GraphArenaStorageLayout.h"
#include "models/deepseek41/DeepSeekV41EngramLookup.h"
#include "planning/ActivationMemoryEstimator.h"
#include "planning/ModelMemoryProfile.h"
#include "tensors/Tensors.h"
#include "utils/HostPageSize.h"
#include "utils/PreparedWeightTestHarness.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <unistd.h>

using namespace llaminar2;
using namespace llaminar2::test;
using Kind = DeepSeekV41AttentionKind;

namespace
{
constexpr int kChunk = 8, kContext = 64;

std::shared_ptr<PhysicalMemoryAuthority> admitted(PhysicalMemoryOwner owner, std::size_t bytes)
{
    PhysicalMemoryPlanBuilder plan;
    plan.add({0, DeviceId::cpu(), 1ull << 30, 1ull << 30}, owner, bytes);
    return std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
}

/** @brief The admitted table of the fixture; its values do not matter here. */
std::shared_ptr<HostImmutableRowProvider> table(const DeepSeekV41EngramGeometry &geometry)
{
    const auto path = std::filesystem::temp_directory_path() / ("dsv41-contracts-" + std::to_string(::getpid()) + ".bin");
    std::ofstream(path, std::ios::binary) << std::string(geometry.rows * geometry.rowBytes, '\0');
    const ImmutableRowTableSource source{.path = path.string(), .tensor_name = "per_layer_token_embd.weight", .file_offset = 0, .rows = geometry.rows,
                                         .row_elements = static_cast<std::uint32_t>(geometry.rowElements), .format = GGUFTensorType::F32};
    const auto policy = ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM, hostPageBytes(), 2);
    const auto memory = admitted(PhysicalMemoryOwner::ImmutableTableStorage, ImmutableRowTable::physicalBytes(source, policy));
    auto provider = HostImmutableRowProvider::fromWholeTable(
        std::make_unique<ImmutableRowTable>(source, policy, DeviceId::cpu(), memory, ImmutableRowTableHostPlacement::taskPolicy()));
    std::filesystem::remove(path);
    return provider;
}

/** @brief Zero weights, prepared engines and the arena of one CPU participant. */
class Participant
{
public:
    Participant()
    {
        ActivationGraphMemoryGeometry geometry;
        const auto profile = ModelMemoryProfile::fromGGUF(directory_);
        geometry.batch_size = 1;
        geometry.resident_graph_rows = kChunk;
        geometry.context_tokens = kContext;
        geometry.local_d_ff = profile.d_ff;
        geometry.local_n_heads = profile.n_heads;
        geometry.local_n_kv_heads = profile.n_kv_heads;
        const auto layout = ActivationMemoryEstimator::declareCPUStorage(profile, geometry, DeviceId::cpu());
        for (const auto &entry : layout.entries())
            if (!arena_.registerBuffer(entry.id, entry.descriptor)) throw std::runtime_error("arena root was refused");
        if (!arena_.allocate()) throw std::runtime_error("arena has no storage");
        lookup_ = std::make_shared<const DeepSeekV41EngramLookup>(model_->engram, table(model_->engram));
        std::iota(positions_.begin(), positions_.end(), 0);
    }

    std::unique_ptr<DeepSeekV41PreAttentionStage> stage(int layer, deepseek41::LayerRows rows = {kChunk, kChunk, kChunk})
    {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        const auto matrix = [&](const std::string &name) { return DeepSeekV41PreparedMatrix{tensor(prefix + name), prepared(prefix + name)}; };
        DeepSeekV41PreAttentionStage::Params params{
            .device = DeviceId::cpu(), .arena = &arena_, .store = &store_, .model = model_, .layer = layer, .rows = rows, .contextTokens = kContext,
            .norm = tensor(prefix + "attn_norm.weight"), .weights = loadDeepSeekV41LayerWeights(matrix), .positions = positions_.data()};
        if (model_->layer(layer).engramIndex >= 0)
            params.engram = {.lookup = lookup_, .tokens = tokens_.data(), .storesHistory = layer == model_->engram.layers.back()};
        return std::make_unique<DeepSeekV41PreAttentionStage>(std::move(params));
    }
    /** @brief The first stage of every graph, for a vocabulary of another size. */
    std::unique_ptr<DeepSeekV41StreamStage> expansion(int vocab)
    {
        auto model = std::make_shared<DeepSeekV41Config>(*model_);
        model->vocab = vocab;
        return std::make_unique<DeepSeekV41StreamStage>(DeepSeekV41StreamStage::Params{
            .device = DeviceId::cpu(), .arena = &arena_, .store = &store_, .model = model, .chunkRows = kChunk, .rows = kChunk,
            .operation = DeepSeekV41StreamStage::Expand{}});
    }
    const DeepSeekV41Config &model() const { return *model_; }

private:
    TensorBase *tensor(const std::string &name)
    {
        const auto *info = directory_.findTensor(name);
        if (!info) return nullptr;
        auto &owner = weights_[name];
        if (!owner) owner = std::make_shared<FP32Tensor>(std::vector<std::size_t>(info->dimensions.begin(), info->dimensions.end()));
        return owner.get();
    }
    PreparedWeightRef prepared(const std::string &name)
    {
        using Factory = llaminar::v2::kernels::KernelFactory;
        auto *weight = tensor(name);
        if (!weight || weight->shape().size() != 2) return {};
        if (const auto found = refs_.find(name); found != refs_.end()) return found->second;
        auto weights = std::make_shared<Factory::PreparedGemmWeights>();
        weights->kind = Factory::GemmPreparationKind::FLOATING_POINT;
        weights->owned_kernel = weight->createGemm();
        weights->kernel = weights->owned_kernel.get();
        auto handle = std::make_shared<Factory::PreparedGemmHandle>();
        handle->tensor = weight;
        handle->device_id = DeviceId::cpu();
        handle->kind = weights->kind;
        handle->prepared_weights = std::move(weights);
        return refs_[name] = store_.registerPreparedGemmHandle(makePreparedWeightTestBinding(weight, DeviceId::cpu(), name, ModelContextId{41}),
                                                               PreparedWeightKind::CpuPackedGemm, DeviceId::cpu(), std::move(handle));
    }

    GGUFModel directory_ = deepSeekV41MetadataFixture();
    std::shared_ptr<const DeepSeekV41Config> model_ = std::make_shared<const DeepSeekV41Config>(directory_);
    std::map<std::string, std::shared_ptr<TensorBase>> weights_;
    std::map<std::string, PreparedWeightRef> refs_;
    BufferArena arena_{ArenaConfig{.physical_memory_authority = admitted(PhysicalMemoryOwner::ActivationArena, 64u << 20)}};
    PreparedWeightStore store_{ModelContextId{41}};
    std::shared_ptr<const DeepSeekV41EngramLookup> lookup_;
    std::array<std::int32_t, kChunk> positions_{}, tokens_{};
};

/** @brief How a contract uses a root; nullopt when it does not name it. */
std::optional<BufferAccess> use(const StageBufferContract &contract, BufferId root)
{
    for (const auto *bindings : {&contract.inputs, &contract.outputs, &contract.inouts})
        if (const auto found = std::ranges::find(*bindings, root, &BufferBinding::id); found != bindings->end()) return found->access;
    return std::nullopt;
}

/** @brief First byte and length that a stage declares under @p name. */
using Region = std::pair<std::size_t, std::size_t>;
template <typename Buffers> std::optional<Region> region(const Buffers &buffers, const std::string &name)
{
    for (const auto &buffer : buffers)
        if (name == buffer.name) return Region{buffer.tensor_byte_offset, buffer.byte_size};
    return std::nullopt;
}
constexpr auto kRead = std::optional(BufferAccess::READ), kWrite = std::optional(BufferAccess::WRITE), kBoth = std::optional(BufferAccess::READWRITE);
constexpr std::optional<BufferAccess> kNone;
} // namespace

TEST(DeepSeekV41StageContracts, EveryLayerDeclaresTheSharedStateOfItsKind)
{
    Participant participant;
    std::array<int, 4> seen{};
    for (int layer = 0; layer < participant.model().layers; ++layer)
    {
        SCOPED_TRACE("layer " + std::to_string(layer));
        const auto &policy = participant.model().layer(layer);
        const auto contract = participant.stage(layer)->bufferContract();
        const bool source = policy.kind == Kind::Source, select = policy.kind == Kind::Select, reuse = policy.kind == Kind::Reuse;
        ++seen[static_cast<std::size_t>(policy.kind)];
        EXPECT_EQ(use(contract, BufferId::DSV41_KV_POOL), source ? kBoth : select || reuse ? kRead : kNone);
        EXPECT_EQ(use(contract, BufferId::DSV41_INDEX_POOL), source ? kBoth : select ? kRead : kNone);
        EXPECT_EQ(use(contract, BufferId::DSV41_SHORTLIST), source || select ? kWrite : reuse ? kRead : kNone);
        EXPECT_EQ(use(contract, BufferId::DSV41_CANDIDATES), policy.publishesCandidates ? kWrite : policy.usesCandidates ? kRead : kNone);
        EXPECT_EQ(use(contract, BufferId::DSV41_CARRY_KV), source && policy.ratio > 1 ? kBoth : kNone);
        EXPECT_EQ(use(contract, BufferId::DSV41_CARRY_SCORE), source && policy.ratio > 1 ? kBoth : kNone);
        EXPECT_EQ(use(contract, BufferId::DSV41_TOKEN_HISTORY), policy.engramIndex >= 0 ? kBoth : kNone);
        EXPECT_EQ(use(contract, BufferId::DSV41_RING), kBoth);
    }
    for (const int layers : seen) EXPECT_GT(layers, 0) << "the directory must contain every kind";
}

/** @brief Roots are banks of several sources, so the region decides whose state a layer reads. */
TEST(DeepSeekV41StageContracts, EveryReadNamesTheRegionThatItsSourceWroteLast)
{
    Participant participant;
    struct Written
    {
        int layer;
        Region region;
    };
    std::map<std::string, std::vector<Written>> writers;
    std::vector<Region> rings;
    for (int layer = 0; layer < participant.model().layers; ++layer)
    {
        SCOPED_TRACE("layer " + std::to_string(layer));
        const auto &policy = participant.model().layer(layer);
        const auto stage = participant.stage(layer);
        const auto dump = stage->buildDumpInfoImpl();
        const auto comesFrom = [&](const char *name, int source) {
            const auto read = region(dump.inputs, name);
            if (!read || region(dump.outputs, name)) return; // The owner reads its own earlier entries.
            const auto &all = writers[name];
            const auto last = std::ranges::find_if(all.rbegin(), all.rend(), [&](const Written &w) { return w.region == *read; });
            ASSERT_NE(last, all.rend()) << name << " has no writer";
            EXPECT_EQ(last->layer, source) << name;
        };
        comesFrom("compressed_kv", policy.kvSource);
        comesFrom("index_keys", policy.kvSource);
        comesFrom("shortlist", policy.shortlistSource);
        comesFrom("candidates", participant.model().candidateSource);
        for (const char *name : {"compressed_kv", "index_keys", "shortlist", "candidates"})
            if (const auto written = region(dump.outputs, name)) writers[name].push_back({layer, *written});
        rings.push_back(region(dump.outputs, "window_ring").value());
    }
    // Pools and rings of different owners are disjoint.
    const auto disjoint = [](std::vector<Region> regions) {
        std::ranges::sort(regions);
        for (std::size_t i = 0; i + 1 < regions.size(); ++i) EXPECT_LE(regions[i].first + regions[i].second, regions[i + 1].first);
    };
    disjoint(rings);
    for (const char *name : {"compressed_kv", "index_keys"})
    {
        std::vector<Region> pools;
        for (const auto &written : writers[name]) pools.push_back(written.region);
        EXPECT_EQ(pools.size(), 3u);
        disjoint(pools);
    }
}

/** @brief In a prompt chunk before the last one the last source stores its rows, but has no query and selects nothing. */
TEST(DeepSeekV41StageContracts, ASourceWithoutQueriesWritesItsPoolsOnly)
{
    Participant participant;
    const auto contract = participant.stage(participant.model().lastKVSource(), {kChunk, kChunk, 0})->bufferContract();
    EXPECT_EQ(use(contract, BufferId::DSV41_KV_POOL), kBoth);
    EXPECT_EQ(use(contract, BufferId::DSV41_INDEX_POOL), kBoth);
    EXPECT_EQ(use(contract, BufferId::DSV41_RING), kBoth);
    for (const auto root : {BufferId::DSV41_SHORTLIST, BufferId::DSV41_CANDIDATES, BufferId::DSV41_POST, BufferId::DSV41_COMB, BufferId::ATTN_PROJ})
        EXPECT_EQ(use(contract, root), kNone);
}

/** @brief The first graph of a long prompt has no head, but it fixes the workspace in which the last chunk runs its head. */
TEST(DeepSeekV41StageContracts, EveryGraphDeclaresTheWorkspaceThatTheHeadKeeps)
{
    Participant participant;
    for (const int vocab : {50, 129280})
    {
        const auto head = cpu::lm_head_shadow::terminalWorkspaceRequirements(vocab, false, false);
        EXPECT_EQ(head.buffers.empty(), vocab == 50);
        const auto declared = participant.expansion(vocab)->getWorkspaceRequirements(kChunk, 0, 0);
        for (const auto &buffer : head.buffers)
        {
            const auto found = std::ranges::find(declared.buffers, buffer.name, &WorkspaceDescriptor::name);
            ASSERT_NE(found, declared.buffers.end()) << buffer.name;
            EXPECT_GE(found->size_bytes, buffer.size_bytes);
            EXPECT_EQ(found->content_lifetime, buffer.content_lifetime);
        }
    }
}
