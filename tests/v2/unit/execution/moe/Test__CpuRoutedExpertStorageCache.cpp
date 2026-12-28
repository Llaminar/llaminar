/**
 * @file Test__CpuRoutedExpertStorageCache.cpp
 * @brief Unit and controller-replay tests for Issue #76 SSD-backed CPU MoE routed-expert cache.
 *
 * Model-free, host-only tests registered in `ProductionTestPreflight` and `AMX`:
 * - Exact PhysicalMemoryAuthority (PMA) admission and working-floor rejection diagnostics
 * - Multi-wave prefill chunking (`max_cached_experts == top_k` < unique active experts) with 0-ULP parity
 * - M=1 decode miss + hot-set hit reuse with 0-ULP parity
 * - M=6 decode-equivalent grouped verifier parity with 0-ULP parity
 * - Replay reset (`resetForReplay`) with zero leaked pins
 * - Deterministic fatal I/O fault injection (`setFaultInjectorForTest`) poisoning without silent fallback
 * - 3-tier predictive prefetch (Tier 1 hash, Tier 2 exact, Tier 3 speculative hidden-state) + PerfStats
 * - Real file-backed `O_DIRECT` + `pread` vs `readNativeWeightSourceWindow` fallback parity
 * - Declarative `Storage` tier parsing/validation and CLI config flag validation
 */

#include "backends/BackendManager.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "config/ExpertTierDefinition.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedWeightPacker.h"
#include "kernels/cpu/moe/CPUMoEKernel.h"
#include "loaders/IModelLoader.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/FP16Utils.h"
#include "tensors/TensorFactory.h"
#include "tensors/Tensors.h"
#include "utils/PerfStatsCollector.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace llaminar2::test
{
namespace
{
using cpu::native_quantised::CPUNativeQuantisedGemmKernel;
using cpu::native_quantised::CPUNativeQuantisedPackedWeights;

struct Q8_0DiskBlock
{
    std::uint16_t d;
    std::int8_t qs[32];
};
static_assert(sizeof(Q8_0DiskBlock) == 34);

std::uint16_t fp32ToFp16Bits(float f) noexcept
{
    return fp32_to_fp16(f);
}

std::vector<std::byte> makeDeterministicQ8_0ExpertTensor(
    int num_experts, int rows_n, int cols_k, std::uint32_t seed)
{
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols_k) / 32u;
    const std::size_t row_bytes = blocks_per_row * sizeof(Q8_0DiskBlock);
    const std::size_t expert_bytes = static_cast<std::size_t>(rows_n) * row_bytes;
    std::vector<std::byte> raw(static_cast<std::size_t>(num_experts) * expert_bytes);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> scale_dist(0.004f, 0.025f);
    std::uniform_int_distribution<int> q_dist(-60, 60);

    for (int e = 0; e < num_experts; ++e)
    {
        for (int r = 0; r < rows_n; ++r)
        {
            std::byte *row_dst = raw.data() + static_cast<std::size_t>(e) * expert_bytes +
                                 static_cast<std::size_t>(r) * row_bytes;
            for (std::size_t b = 0; b < blocks_per_row; ++b)
            {
                Q8_0DiskBlock blk{};
                blk.d = fp32ToFp16Bits(scale_dist(rng));
                for (int i = 0; i < 32; ++i)
                    blk.qs[i] = static_cast<std::int8_t>(q_dist(rng));
                std::memcpy(row_dst + b * sizeof(Q8_0DiskBlock), &blk, sizeof(blk));
            }
        }
    }
    return raw;
}

std::vector<std::byte> makeDeterministicFP32ExpertTensor(
    int num_experts, int rows_n, int cols_k, std::uint32_t seed)
{
    const std::size_t elems = static_cast<std::size_t>(num_experts) *
                              static_cast<std::size_t>(rows_n) *
                              static_cast<std::size_t>(cols_k);
    std::vector<std::byte> raw(elems * sizeof(float));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto *dst = reinterpret_cast<float *>(raw.data());
    for (std::size_t i = 0; i < elems; ++i)
        dst[i] = dist(rng);
    return raw;
}

/**
 * @brief Self-contained synthetic loader supporting both real file-backed O_DIRECT/pread
 *        coordinates and in-memory `readNativeWeightSourceWindow` fallback.
 */
class SyntheticRoutedMoELoader final : public IModelLoader
{
public:
    struct Entry
    {
        std::string name;
        TensorType type = TensorType::Q8_0;
        std::vector<std::size_t> shape; // GGUF [K, N, E]
        std::size_t group_elements = 32;
        std::size_t group_bytes = 34;
        std::vector<std::byte> bytes;
        std::uint64_t file_offset = 0;
    };

    explicit SyntheticRoutedMoELoader(bool expose_file_coords)
        : expose_file_coords_(expose_file_coords)
    {
        if (expose_file_coords_)
        {
            const auto unique = std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count());
            backing_path_ = std::filesystem::temp_directory_path() /
                            ("llaminar_ssd_moe_test_" + unique + ".bin");
        }
    }

    ~SyntheticRoutedMoELoader() override
    {
        if (!backing_path_.empty())
        {
            std::error_code ec;
            std::filesystem::remove(backing_path_, ec);
        }
    }

    void addQ8_0Tensor(const std::string &name, int k, int n, int e, std::uint32_t seed)
    {
        Entry entry;
        entry.name = name;
        entry.type = TensorType::Q8_0;
        entry.shape = {static_cast<std::size_t>(k), static_cast<std::size_t>(n), static_cast<std::size_t>(e)};
        entry.group_elements = 32;
        entry.group_bytes = 34;
        entry.bytes = makeDeterministicQ8_0ExpertTensor(e, n, k, seed);
        entries_.emplace(name, std::move(entry));
    }

    void addFP32Tensor(const std::string &name, int k, int n, int e, std::uint32_t seed)
    {
        Entry entry;
        entry.name = name;
        entry.type = TensorType::FP32;
        entry.shape = {static_cast<std::size_t>(k), static_cast<std::size_t>(n), static_cast<std::size_t>(e)};
        entry.group_elements = 1;
        entry.group_bytes = 4;
        entry.bytes = makeDeterministicFP32ExpertTensor(e, n, k, seed);
        entries_.emplace(name, std::move(entry));
    }

    void finalizeBackingFile()
    {
        if (!expose_file_coords_)
            return;
        std::ofstream out(backing_path_, std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("Failed to create temp backing file: " + backing_path_.string());
        std::uint64_t cursor = 0;
        constexpr std::uint64_t kAlign = 4096;
        std::vector<char> pad(kAlign, 0);
        for (auto &[name, entry] : entries_)
        {
            const std::uint64_t rem = cursor % kAlign;
            if (rem != 0)
            {
                const std::uint64_t need = kAlign - rem;
                out.write(pad.data(), static_cast<std::streamsize>(need));
                cursor += need;
            }
            entry.file_offset = cursor;
            out.write(reinterpret_cast<const char *>(entry.bytes.data()),
                      static_cast<std::streamsize>(entry.bytes.size()));
            cursor += entry.bytes.size();
        }
        // Pad EOF to 4096-byte boundary for strict O_DIRECT alignment.
        const std::uint64_t tail = cursor % kAlign;
        if (tail != 0)
        {
            const std::uint64_t need = kAlign - tail;
            out.write(pad.data(), static_cast<std::streamsize>(need));
        }
        out.flush();
    }

    const Entry &entryAt(const std::string &name) const { return entries_.at(name); }

    CPUStoragePlacement nativeWeightSourcePlacement() const override { return CPUStoragePlacement::local(); }

    NativeWeightSourceGeometry nativeWeightSourceGeometry(const std::string &name) override
    {
        const auto &e = entries_.at(name);
        return NativeWeightSourceGeometry{
            .original_shape = e.shape,
            .original_type = e.type,
            .native_group_elements = e.group_elements,
            .native_group_bytes = e.group_bytes,
        };
    }

    std::optional<NativeWeightSourceFileLocation> nativeWeightSourceFileLocation(
        const std::string &name) const override
    {
        if (!expose_file_coords_)
            return std::nullopt;
        const auto it = entries_.find(name);
        if (it == entries_.end())
            return std::nullopt;
        return NativeWeightSourceFileLocation{
            .file_path = backing_path_.string(),
            .data_offset = it->second.file_offset,
            .byte_size = it->second.bytes.size(),
        };
    }

    void readNativeWeightSourceWindow(
        const std::string &name,
        const NativeWeightSourceWindow &window,
        std::span<std::byte> destination) override
    {
        const auto &e = entries_.at(name);
        const std::size_t row_bytes = (e.shape[0] / e.group_elements) * e.group_bytes;
        const std::size_t expert_bytes = e.shape[1] * row_bytes;
        const std::size_t src_off = window.original_expert * expert_bytes + window.first_row * row_bytes;
        const std::size_t copy_bytes = window.nativeBytes();
        if (destination.size() < copy_bytes || src_off + copy_bytes > e.bytes.size())
            throw std::runtime_error("SyntheticRoutedMoELoader window out of bounds");
        std::memcpy(destination.data(), e.bytes.data() + src_off, copy_bytes);
    }

    bool isLoaded() const override { return true; }
    std::shared_ptr<TensorBase> loadTensor(const std::string &, DeviceId, WeightPrecision) override { return nullptr; }
    std::shared_ptr<TensorBase> loadTensorRowSlice(const std::string &, size_t, size_t, DeviceId, WeightPrecision) override { return nullptr; }
    std::shared_ptr<TensorBase> loadTensorColumnSlice(const std::string &, size_t, size_t, DeviceId, WeightPrecision) override { return nullptr; }
    bool hasTensor(const std::string &name) const override { return entries_.count(name) > 0; }
    std::optional<std::vector<size_t>> getTensorShape(const std::string &name) const override
    {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            return std::nullopt;
        return it->second.shape;
    }
    std::vector<std::string> tensorNames() const override
    {
        std::vector<std::string> names;
        names.reserve(entries_.size());
        for (const auto &[k, _] : entries_)
            names.push_back(k);
        return names;
    }
    std::string architecture() const override { return "deepseek4"; }
    size_t tensorCount() const override { return entries_.size(); }
    size_t totalBytes() const override
    {
        size_t total = 0;
        for (const auto &[_, e] : entries_)
            total += e.bytes.size();
        return total;
    }
    int getInt(const std::string &, int def) const override { return def; }
    uint64_t getUInt64(const std::string &, uint64_t def) const override { return def; }
    float getFloat(const std::string &, float def) const override { return def; }
    std::string getString(const std::string &, const std::string &def) const override { return def; }
    uint64_t blockCount() const override { return 2; }
    uint64_t embeddingLength() const override { return 128; }
    uint64_t headCount() const override { return 4; }
    uint64_t headCountKV() const override { return 4; }
    uint64_t vocabSize() const override { return 64; }
    uint64_t contextLength() const override { return 256; }
    uint64_t feedForwardLength() const override { return 64; }
    uint64_t keyLength() const override { return 32; }
    float ropeTheta() const override { return 10000.0f; }
    float rmsNormEps() const override { return 1e-6f; }

private:
    bool expose_file_coords_ = true;
    std::filesystem::path backing_path_;
    std::unordered_map<std::string, Entry> entries_;
};

std::unique_ptr<CPUNativeQuantisedGemmKernel> buildResidentQ8Expert(
    const SyntheticRoutedMoELoader::Entry &entry,
    int expert_id,
    int n,
    int k)
{
    const std::size_t row_bytes = (static_cast<std::size_t>(k) / 32u) * 34u;
    const std::size_t expert_bytes = static_cast<std::size_t>(n) * row_bytes;
    const auto *src = reinterpret_cast<const std::uint8_t *>(
        entry.bytes.data() + static_cast<std::size_t>(expert_id) * expert_bytes);
    std::vector<std::uint8_t> raw(src, src + expert_bytes);
    Q8_0Tensor q8({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, raw);
    return std::make_unique<CPUNativeQuantisedGemmKernel>(
        &q8, 0, -1, CPUProjectionNumericalPolicy::GPUAlignedExpert);
}

struct ResidentLayerEngines
{
    std::vector<std::unique_ptr<CPUNativeQuantisedGemmKernel>> gate;
    std::vector<std::unique_ptr<CPUNativeQuantisedGemmKernel>> up;
    std::vector<std::unique_ptr<CPUNativeQuantisedGemmKernel>> down;
};

ResidentLayerEngines buildResidentLayer(
    const SyntheticRoutedMoELoader &loader, int layer_idx, int num_experts, int d_model, int inter)
{
    ResidentLayerEngines res;
    const std::string p = "blk." + std::to_string(layer_idx) + ".";
    const auto &ge = loader.entryAt(p + "ffn_gate_exps.weight");
    const auto &ue = loader.entryAt(p + "ffn_up_exps.weight");
    const auto &de = loader.entryAt(p + "ffn_down_exps.weight");
    for (int e = 0; e < num_experts; ++e)
    {
        res.gate.push_back(buildResidentQ8Expert(ge, e, inter, d_model));
        res.up.push_back(buildResidentQ8Expert(ue, e, inter, d_model));
        res.down.push_back(buildResidentQ8Expert(de, e, d_model, inter));
    }
    return res;
}

std::vector<float> runMoEStage(
    int layer_idx,
    int seq_len,
    int d_model,
    int inter,
    int num_experts,
    int top_k,
    FP32Tensor &input,
    FP32Tensor &route_ids,
    FP32Tensor &route_weights,
    const ResidentLayerEngines *resident,
    std::shared_ptr<CpuRoutedExpertStorageCache> storage_cache,
    bool verifier_mode = false)
{
    FP32Tensor output({static_cast<std::size_t>(seq_len), static_cast<std::size_t>(d_model)});
    std::memset(output.mutable_data(), 0, output.size_bytes());

    MoEExpertComputeStage::Params params;
    params.device_id = DeviceId::cpu();
    params.input = &input;
    params.routing_indices = &route_ids;
    params.routing_weights = &route_weights;
    params.output = &output;
    params.seq_len = seq_len;
    params.d_model = d_model;
    params.num_experts = num_experts;
    params.top_k = top_k;
    params.expert_intermediate = inter;
    params.layer_idx = layer_idx;
    params.force_decode_equivalent_verifier_prefill = verifier_mode;
    if (storage_cache)
    {
        params.cpu_expert_storage_cache = std::move(storage_cache);
    }
    else
    {
        for (int e = 0; e < num_experts; ++e)
        {
            params.prepared_gate_gemm.push_back(resident->gate[e].get());
            params.prepared_up_gemm.push_back(resident->up[e].get());
            params.prepared_down_gemm.push_back(resident->down[e].get());
        }
    }

    MoEExpertComputeStage stage(std::move(params));
    const auto req = stage.getWorkspaceRequirements(seq_len, d_model, inter);
    const auto ws_plan = DeviceWorkspaceManager::planSerialFamily({req});
    EXPECT_TRUE(ws_plan.valid()) << ws_plan.error;
    const std::size_t ws_bytes = std::max<std::size_t>(ws_plan.totalPhysicalBytes(), 1024u * 1024u);
    PhysicalMemoryResource ws_res{
        .world_rank = 0,
        .device = DeviceId::cpu(),
        .total_bytes = ws_bytes,
        .admission_available_bytes = ws_bytes};
    PhysicalMemoryPlanBuilder ws_bom;
    ws_bom.add(ws_res, PhysicalMemoryOwner::ExecutionWorkspace, ws_bytes);
    auto ws_pma = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(ws_bom.build()), 0);
    DeviceWorkspaceManager workspace(DeviceId::cpu(), ws_bytes, ws_pma);
    EXPECT_TRUE(workspace.allocateSerialFamily(ws_plan));
    stage.bindWorkspace(&workspace);

    CPUMoEKernel cpu_moe_kernel;
    {
        const std::size_t q8_blocks =
            static_cast<std::size_t>(seq_len) * static_cast<std::size_t>((d_model + 31) / 32);
        cpu_moe_kernel.bindRouterQ8HiddenStorage(AlignedVector<Q8_1Block>(q8_blocks));
        EXPECT_TRUE(cpu_moe_kernel.publishTransportedRouterQ8Hidden(input.data(), seq_len, d_model));
        stage.setMoEKernelForTesting(&cpu_moe_kernel);
    }

    CPUDeviceContext ctx(DeviceId::cpu());
    EXPECT_TRUE(stage.execute(&ctx));

    return std::vector<float>(output.data(), output.data() + output.numel());
}

std::shared_ptr<PhysicalMemoryAuthority> makePMAForGeometry(
    const CpuRoutedExpertStorageCacheGeometry &geom)
{
    const std::size_t total = geom.totalAdmittedBytes();
    PhysicalMemoryResource res{
        .world_rank = 0,
        .device = DeviceId::cpu(),
        .total_bytes = total,
        .admission_available_bytes = total};
    auto plan = geom.bom(res);
    return std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(std::move(plan)), 0);
}

} // namespace

TEST(Test__CpuRoutedExpertStorageCache, PMAAdmissionAndWorkingFloorRejection)
{
    initCPUBackend(-1);
    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    // Layer 0: Q8_0, Layer 1: FP32 (tests mixed-precision size-class partitioning).
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", 128, 64, 8, 101);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", 128, 64, 8, 102);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", 64, 128, 8, 103);
    loader.addFP32Tensor("blk.1.ffn_gate_exps.weight", 128, 64, 8, 201);
    loader.addFP32Tensor("blk.1.ffn_up_exps.weight", 128, 64, 8, 202);
    loader.addFP32Tensor("blk.1.ffn_down_exps.weight", 64, 128, 8, 203);
    loader.finalizeBackingFile();

    const auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, /*first_layer=*/0, /*num_layers=*/2, /*num_experts=*/8,
        /*d_model=*/128, /*expert_intermediate=*/64, /*top_k=*/2);
    ASSERT_EQ(specs.size(), 2u);

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.io_threads = 2;

    // 1. Budget strictly below working floor must throw an explicit working-floor diagnostic.
    EXPECT_THROW(
        {
            try
            {
                (void)CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, /*available_ram_bytes=*/1024u);
            }
            catch (const std::runtime_error &err)
            {
                EXPECT_NE(std::string(err.what()).find("working floor"), std::string::npos) << err.what();
                throw;
            }
        },
        std::runtime_error);

    // 2. Generous budget admits BOTH size classes and accounts every byte through PMA.
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    EXPECT_EQ(geom.classes().size(), 2u);
    EXPECT_GE(geom.workingFloorSlots(), 4u); // 2 size classes * top_k=2
    EXPECT_GT(geom.slotPoolBytes(), 0u);
    EXPECT_GT(geom.stagingBytes(), 0u);

    auto pma = makePMAForGeometry(geom);
    const std::size_t planned_weights = geom.slotPoolBytes();
    const std::size_t planned_staging = geom.stagingBytes();
    const std::size_t planned_meta = geom.metadataBytes();

    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());
    ASSERT_NE(cache, nullptr);
    EXPECT_TRUE(cache->managesLayer(0));
    EXPECT_TRUE(cache->managesLayer(1));
    EXPECT_FALSE(cache->managesLayer(2));

    EXPECT_EQ(pma->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::RoutedExpertWeights,
                                PhysicalMemoryMaterializationKind::NewAllocation),
              planned_weights);
    EXPECT_EQ(pma->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExpertMigrationStaging,
                                PhysicalMemoryMaterializationKind::NewAllocation),
              planned_staging);
    EXPECT_EQ(pma->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::RetainedHostServiceStorage,
                                PhysicalMemoryMaterializationKind::NewAllocation),
              planned_meta);
}

TEST(Test__CpuRoutedExpertStorageCache, PrefillWaveChunkingDecodeVerifierAndReplayZeroUlpParity)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 11);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 12);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 13);
    loader.finalizeBackingFile();

    const auto resident = buildResidentLayer(loader, 0, kExperts, kDModel, kInter);

    // Force working-floor cache cap: max_cached_experts == top_k == 2, strictly smaller than 8 unique active experts!
    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = kTopK;
    policy.io_threads = 2;
    policy.use_direct_io = true;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::ExactOnly;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    EXPECT_EQ(geom.totalSlots(), static_cast<std::size_t>(kTopK));
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    // 1. Prefill (seq_len=8, activating ALL 8 experts -> 4 waves at slot cap 2).
    {
        constexpr int kSeq = 8;
        FP32Tensor input({kSeq, kDModel});
        FP32Tensor route_ids({kSeq, kTopK});
        FP32Tensor route_weights({kSeq, kTopK});
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (std::size_t i = 0; i < input.numel(); ++i)
            input.mutable_data()[i] = dist(rng);
        for (int t = 0; t < kSeq; ++t)
        {
            route_ids.mutable_data()[t * kTopK + 0] = static_cast<float>(t % kExperts);
            route_ids.mutable_data()[t * kTopK + 1] = static_cast<float>((t + 3) % kExperts);
            route_weights.mutable_data()[t * kTopK + 0] = 0.65f;
            route_weights.mutable_data()[t * kTopK + 1] = 0.35f;
        }

        const auto ref = runMoEStage(0, kSeq, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, &resident, nullptr);
        const auto ssd = runMoEStage(0, kSeq, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, nullptr, cache);
        ASSERT_EQ(ssd.size(), ref.size());
        EXPECT_EQ(std::memcmp(ssd.data(), ref.data(), ref.size() * sizeof(float)), 0)
            << "Wave-chunked SSD prefill must be 0-ULP bit-identical to resident CPU experts";

        const auto st = cache->stats();
        EXPECT_GT(st.working_floor_wave_splits, 0u);
        EXPECT_GT(st.totalMisses(), 0u);
        EXPECT_GT(st.evictions, 0u);
        EXPECT_GT(st.storage_bytes_read, 0u);
    }

    // 2. Decode (M=1): first step misses/evicts, second step targeting same experts hits 100%.
    {
        FP32Tensor input({1, kDModel});
        FP32Tensor route_ids({1, kTopK});
        FP32Tensor route_weights({1, kTopK});
        for (int i = 0; i < kDModel; ++i)
            input.mutable_data()[i] = std::sin(static_cast<float>(i) * 0.1f);
        route_ids.mutable_data()[0] = 1.0f;
        route_ids.mutable_data()[1] = 5.0f;
        route_weights.mutable_data()[0] = 0.7f;
        route_weights.mutable_data()[1] = 0.3f;

        const auto ref = runMoEStage(0, 1, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, &resident, nullptr);
        const auto ssd1 = runMoEStage(0, 1, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, nullptr, cache);
        EXPECT_EQ(std::memcmp(ssd1.data(), ref.data(), ref.size() * sizeof(float)), 0);

        const auto hits_before = cache->stats().totalHits();
        const auto misses_before = cache->stats().totalMisses();
        const auto ssd2 = runMoEStage(0, 1, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, nullptr, cache);
        EXPECT_EQ(std::memcmp(ssd2.data(), ref.data(), ref.size() * sizeof(float)), 0);
        EXPECT_EQ(cache->stats().totalHits(), hits_before + kTopK);
        EXPECT_EQ(cache->stats().totalMisses(), misses_before);
    }

    // 3. Verifier (M=6 decode-equivalent grouped verifier rows) + 0-ULP parity.
    {
        constexpr int kVerM = 6;
        FP32Tensor input({kVerM, kDModel});
        FP32Tensor route_ids({kVerM, kTopK});
        FP32Tensor route_weights({kVerM, kTopK});
        for (std::size_t i = 0; i < input.numel(); ++i)
            input.mutable_data()[i] = std::cos(static_cast<float>(i) * 0.03f);
        for (int t = 0; t < kVerM; ++t)
        {
            route_ids.mutable_data()[t * kTopK + 0] = static_cast<float>((t * 2) % kExperts);
            route_ids.mutable_data()[t * kTopK + 1] = static_cast<float>((t * 2 + 1) % kExperts);
            route_weights.mutable_data()[t * kTopK + 0] = 0.55f;
            route_weights.mutable_data()[t * kTopK + 1] = 0.45f;
        }
        const auto ref = runMoEStage(0, kVerM, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, &resident, nullptr, /*verifier_mode=*/true);
        const auto ssd = runMoEStage(0, kVerM, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, nullptr, cache, /*verifier_mode=*/true);
        EXPECT_EQ(std::memcmp(ssd.data(), ref.data(), ref.size() * sizeof(float)), 0);

        // 4. Replay reset: clear slots (verifies 0 leaked pins) and re-verify exact determinism.
        EXPECT_NO_THROW(cache->resetForReplay(/*clear_cached_slots=*/true));
        const auto misses_after_reset = cache->stats().totalMisses();
        const auto ssd_replay = runMoEStage(0, kVerM, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, nullptr, cache, /*verifier_mode=*/true);
        EXPECT_EQ(std::memcmp(ssd_replay.data(), ref.data(), ref.size() * sizeof(float)), 0);
        EXPECT_GT(cache->stats().totalMisses(), misses_after_reset);
    }
}

TEST(Test__CpuRoutedExpertStorageCache, DirectIOAndWindowFallbackMatchResidentZeroUlp)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 4;
    constexpr int kTopK = 2;

    // Non-file-backed loader forces the readNativeWeightSourceWindow fallback path.
    SyntheticRoutedMoELoader window_loader(/*expose_file_coords=*/false);
    window_loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 31);
    window_loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 32);
    window_loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 33);

    const auto resident = buildResidentLayer(window_loader, 0, kExperts, kDModel, kInter);

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = 4;
    policy.use_direct_io = false;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::Off;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        window_loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(window_loader, std::move(geom), pma, DeviceId::cpu());

    FP32Tensor input({4, kDModel});
    FP32Tensor route_ids({4, kTopK});
    FP32Tensor route_weights({4, kTopK});
    for (std::size_t i = 0; i < input.numel(); ++i)
        input.mutable_data()[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.07f;
    for (int t = 0; t < 4; ++t)
    {
        route_ids.mutable_data()[t * 2 + 0] = static_cast<float>(t % kExperts);
        route_ids.mutable_data()[t * 2 + 1] = static_cast<float>((t + 1) % kExperts);
        route_weights.mutable_data()[t * 2 + 0] = 0.6f;
        route_weights.mutable_data()[t * 2 + 1] = 0.4f;
    }

    const auto ref = runMoEStage(0, 4, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, &resident, nullptr);
    const auto win = runMoEStage(0, 4, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, nullptr, cache);
    EXPECT_EQ(std::memcmp(win.data(), ref.data(), ref.size() * sizeof(float)), 0);
}

TEST(Test__CpuRoutedExpertStorageCache, FatalReadErrorPoisonsCacheWithoutSilentFallback)
{
    initCPUBackend(-1);
    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", 128, 64, 6, 41);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", 128, 64, 6, 42);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", 64, 128, 6, 43);
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = 4;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::Off;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(loader, 0, 1, 6, 128, 64, 2);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    // Warm expert 0 first.
    {
        const std::array<int, 1> e0{0};
        auto batch = cache->acquireLayerExperts(0, e0, CpuRoutedExpertAccessPhase::Decode);
        EXPECT_EQ(batch.experts().size(), 1u);
    }

    // Inject deterministic fatal storage error on expert 3 gate load.
    cache->setFaultInjectorForTest([](int layer, int expert, const char *role) {
        if (layer == 0 && expert == 3 && std::strcmp(role, "gate") == 0)
            throw std::runtime_error("injected deterministic EIO");
    });

    const std::array<int, 1> e3{3};
    EXPECT_THROW((void)cache->acquireLayerExperts(0, e3, CpuRoutedExpertAccessPhase::Decode), std::runtime_error);
    EXPECT_GE(cache->stats().storage_io_errors, 1u);
    EXPECT_TRUE(cache->stats().poisoned);

    // Once poisoned, even previously cached expert 0 must fail fatally (never silent fallback).
    const std::array<int, 1> e0{0};
    EXPECT_THROW((void)cache->acquireLayerExperts(0, e0, CpuRoutedExpertAccessPhase::Decode), std::runtime_error);
}

TEST(Test__CpuRoutedExpertStorageCache, ThreeTierPrefetchAndPerfStats)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    for (int l = 0; l < 2; ++l)
    {
        const std::string p = "blk." + std::to_string(l) + ".";
        loader.addQ8_0Tensor(p + "ffn_gate_exps.weight", kDModel, kInter, kExperts, 50 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_up_exps.weight", kDModel, kInter, kExperts, 51 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_down_exps.weight", kInter, kDModel, kExperts, 52 + l * 10);
    }
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = 16;
    policy.io_threads = 2;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(loader, 0, 2, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    // Tier 1: hash-routed layer 0 table.
    std::vector<std::int32_t> hash_table(16u * kTopK, 0);
    hash_table[5 * kTopK + 0] = 2;
    hash_table[5 * kTopK + 1] = 6;
    cache->registerHashRoutedLayer(0, hash_table.data(), 16, kTopK);

    // Tier 3: score-routed layer 1 router weight.
    FP32Tensor gate_w({kExperts, kDModel});
    std::memset(gate_w.mutable_data(), 0, gate_w.size_bytes());
    // Make experts 4 and 7 strongly preferred for positive hidden[0].
    gate_w.mutable_data()[4 * kDModel + 0] = 5.0f;
    gate_w.mutable_data()[7 * kDModel + 0] = 4.0f;
    cache->registerScoreRoutedLayer(1, &gate_w, nullptr, kTopK, /*use_sigmoid=*/true);

    // Fire Tier 1 (hash), Tier 2 (exact), and Tier 3 (speculative hidden).
    const std::array<std::int32_t, 1> tok{5};
    cache->prefetchHashRoutedLayers(tok);
    const std::array<int, 2> exact_l0{0, 1};
    cache->prefetchExact(0, exact_l0);
    std::vector<float> hidden(kDModel, 0.0f);
    hidden[0] = 1.0f;
    cache->prefetchSpeculativeFromHidden(1, hidden.data(), /*rows=*/1, kDModel);

    // Wait briefly for async worker pool to materialize prefetched experts.
    for (int wait = 0; wait < 100; ++wait)
    {
        const auto s = cache->stats();
        if (s.resident_slots >= 6u)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    // Consume prefetched experts to credit prefetch hits.
    {
        const std::array<int, 2> l0_hash{2, 6};
        auto b0 = cache->acquireLayerExperts(0, l0_hash, CpuRoutedExpertAccessPhase::Decode);
        EXPECT_EQ(b0.experts().size(), 2u);
        const std::array<int, 2> l1_spec{4, 7};
        auto b1 = cache->acquireLayerExperts(1, l1_spec, CpuRoutedExpertAccessPhase::Decode);
        EXPECT_EQ(b1.experts().size(), 2u);
    }

    const auto st = cache->stats();
    EXPECT_GE(st.prefetch_exact_issued, 4u);
    EXPECT_GE(st.prefetch_speculative_issued, 2u);
    EXPECT_GT(st.prefetch_exact_hits + st.prefetch_speculative_hits, 0u);

    // Publish to PerfStatsCollector and verify no exceptions.
    EXPECT_NO_THROW(cache->publishPerfStats("cpu:0"));
}

TEST(Test__CpuRoutedExpertStorageCache, StorageTierDeclarativeAndCLIConfigValidation)
{
    // 1. Declarative Storage tier parsing.
    const auto parsed_tier = ExpertTierDefinition::parse("ssd_cold=storage;priority=1");
    EXPECT_EQ(parsed_tier.tier.kind, RoutedExpertTierKind::Storage);
    EXPECT_TRUE(parsed_tier.domain.participants.empty());
    EXPECT_EQ(parsed_tier.tier.priority, 1);
    EXPECT_TRUE(parsed_tier.tier.fallback);

    // Storage tier must reject compute options.
    EXPECT_THROW((void)ExpertTierDefinition::parse("ssd_cold=storage;compute=apportioned;priority=1"),
                 std::invalid_argument);

    // 2. Placement plan validation: Storage tier must be fallback, priority > 0, no compute domain.
    MoERoutedExpertPlacementPlan plan;
    plan.enabled = true;
    plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
    plan.continuation_domain = "cpu_hot";
    plan.shared_expert_domain = "cpu_hot";
    plan.residency_policy = RoutedExpertResidencyPolicy::HistogramTieredCache;

    RoutedExpertDomain dom;
    dom.name = "cpu_hot";
    dom.scope = ExecutionDomainScope::SINGLE;
    dom.participants = {GlobalDeviceAddress::cpu(0)};
    dom.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
    plan.domains = {dom};

    RoutedExpertTier hot;
    hot.name = "hot";
    hot.domain = "cpu_hot";
    hot.priority = 0;
    hot.kind = RoutedExpertTierKind::Compute;

    RoutedExpertTier storage;
    storage.name = "storage";
    storage.priority = 1;
    storage.fallback = true;
    storage.kind = RoutedExpertTierKind::Storage;

    plan.routed_tiers = {hot, storage};
    plan.placements = {RoutedExpertLayerPlacement{.layer = 0, .routed_expert_tier = {0, 0, 1, 1}}};

    MoERoutedExpertPlacementValidationOptions opts;
    opts.layer_count = 1;
    opts.routed_expert_count = 4;
    EXPECT_TRUE(validateMoERoutedExpertPlacementPlan(plan, opts).ok());

    // Invalid: storage tier at priority 0.
    plan.routed_tiers[1].priority = 0;
    EXPECT_FALSE(validateMoERoutedExpertPlacementPlan(plan, opts).ok());
    plan.routed_tiers[1].priority = 1;

    // Invalid: non-fallback storage tier.
    plan.routed_tiers[1].fallback = false;
    EXPECT_FALSE(validateMoERoutedExpertPlacementPlan(plan, opts).ok());

    // 3. CLI config parsing.
    std::vector<std::string> args = {
        "test", "-m", "dummy.gguf",
        "--moe-expert-storage", "ssd",
        "--moe-expert-storage-cache-mb", "512",
        "--moe-expert-storage-io-threads", "3",
        "--moe-expert-storage-direct-io", "off",
        "--moe-expert-storage-prefetch", "exact"};
    std::vector<char *> argv;
    for (auto &s : args)
        argv.push_back(s.data());
    const auto cfg = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    EXPECT_EQ(cfg.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::StorageBackedSSD);
    EXPECT_EQ(cfg.moe_expert_storage_policy.cache_budget_bytes, 512u * 1024u * 1024u);
    EXPECT_EQ(cfg.moe_expert_storage_policy.io_threads, 3);
    EXPECT_FALSE(cfg.moe_expert_storage_policy.use_direct_io);
    EXPECT_EQ(cfg.moe_expert_storage_policy.prefetch_mode, MoERoutedExpertPrefetchMode::ExactOnly);

    // Invalid storage mode must fail explicitly.
    std::vector<std::string> bad_args = {"test", "-m", "dummy.gguf", "--moe-expert-storage", "invalid_mode"};
    std::vector<char *> bad_argv;
    for (auto &s : bad_args)
        bad_argv.push_back(s.data());
    EXPECT_THROW((void)OrchestrationConfigParser{}.parseArgs(static_cast<int>(bad_argv.size()), bad_argv.data()),
                 std::invalid_argument);
}

TEST(Test__CpuRoutedExpertStorageCache, FastRepackBitExactParityAcrossAllHotFormats)
{
    using namespace cpu::native_quantised;

    const auto makeRawMatrix = [](TensorType type, int n, int k, std::uint32_t seed) -> std::vector<std::byte> {
        const auto *fmt = native_quantised_formats::forQuantType(tensorTypeName(type));
        EXPECT_NE(fmt, nullptr);
        const std::size_t group_elems = nativeQuantisedSourceBlockElements(*fmt);
        const std::size_t group_bytes = native_block_bytes_for_format(fmt->codebook_id, fmt->is_superblock);
        const std::size_t groups = static_cast<std::size_t>(n) * (static_cast<std::size_t>(k) / group_elems);
        std::vector<std::byte> raw(groups * group_bytes);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> scale_dist(-0.5f, 0.5f);

        auto *dst = reinterpret_cast<std::uint8_t *>(raw.data());
        for (std::size_t g = 0; g < groups; ++g)
        {
            std::uint8_t *blk = dst + g * group_bytes;
            for (std::size_t i = 0; i < group_bytes; ++i)
                blk[i] = static_cast<std::uint8_t>(byte_dist(rng));

            if (type == TensorType::IQ2_XS)
            {
                const std::uint16_t d = fp32_to_fp16(scale_dist(rng));
                std::memcpy(blk, &d, 2);
                // Ensure all 128 7-bit sign indices are covered deterministically.
                for (int q = 0; q < 32; ++q)
                {
                    const std::uint16_t entry = static_cast<std::uint16_t>(
                        ((g * 32u + static_cast<std::size_t>(q)) & 0x1FFu) |
                        (((g * 32u + static_cast<std::size_t>(q)) & 0x7Fu) << 9));
                    std::memcpy(blk + 2 + q * 2, &entry, 2);
                }
            }
            else if (type == TensorType::IQ3_XXS)
            {
                const std::uint16_t d = fp32_to_fp16(scale_dist(rng));
                std::memcpy(blk, &d, 2);
            }
            else if (type == TensorType::MXFP4)
            {
                if ((g % 19u) == 0u)
                {
                    // Zero block with e=0 is admitted by blockFitsNativeE8M0.
                    std::memset(blk, 0, group_bytes);
                }
                else
                {
                    blk[0] = static_cast<std::uint8_t>(2u + (rng() % 251u));
                }
            }
            else if (type == TensorType::Q4_K)
            {
                const std::uint16_t d = fp32_to_fp16(scale_dist(rng));
                const std::uint16_t dmin = fp32_to_fp16(scale_dist(rng));
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 2, &dmin, 2);
            }
            else if (type == TensorType::Q8_0)
            {
                const std::uint16_t d = fp32_to_fp16(scale_dist(rng));
                std::memcpy(blk, &d, 2);
            }
        }
        return raw;
    };

    const std::array<TensorType, 5> types = {
        TensorType::IQ2_XS,
        TensorType::IQ3_XXS,
        TensorType::MXFP4,
        TensorType::Q4_K,
        TensorType::Q8_0,
    };
    const std::array<int, 4> ns = {63, 64, 65, 128};
    constexpr int k = 512;

    for (TensorType type : types)
    {
        const auto *fmt = native_quantised_formats::forQuantType(tensorTypeName(type));
        ASSERT_NE(fmt, nullptr);
        const std::size_t group_elems = nativeQuantisedSourceBlockElements(*fmt);
        const std::size_t groups_per_row = static_cast<std::size_t>(k) / group_elems;
        const auto scratch_layout = NativePackGroupScratch::checked(*fmt);

        for (int n : ns)
        {
            const auto raw_dirty = makeRawMatrix(type, n, k, 1000u + static_cast<std::uint32_t>(n));
            const auto raw_target = makeRawMatrix(type, n, k, 2000u + static_cast<std::uint32_t>(n));
            std::vector<std::byte> ref_scratch(static_cast<std::size_t>(n) * groups_per_row * scratch_layout.bytes);
            std::vector<std::byte> fast_scratch(64u * groups_per_row * scratch_layout.bytes);

            // Reference: canonical appendNativeWeightGroups via TensorFactory.
            CPUNativeQuantisedPackedWeights ref_packed;
            initializeNativeWindowOutput(*fmt, n, k, CPUWeightStoragePlacement::local(), ref_packed);
            TensorFactory::visitNativeWeightWindow(
                type, static_cast<std::size_t>(n), static_cast<std::size_t>(k), raw_target,
                [&](const TensorBase &source) {
                    const auto *codec = dynamic_cast<const IINT8Unpackable *>(&source);
                    ASSERT_NE(codec, nullptr);
                    appendNativeWeightGroups(
                        *codec, *fmt, k, 0, 0, n, k / 32, 0, 0, ref_scratch, ref_packed, false);
                });
            ref_packed.normalizePaddingMetadata();
            ref_packed.sealPublication();

            for (bool allow_omp : {false, true})
            {
                CPUNativeQuantisedPackedWeights slot_packed;
                initializeNativeWindowOutput(*fmt, n, k, CPUWeightStoragePlacement::local(), slot_packed);
                {
                    auto bytes = slot_packed.native_interleaved.beginRewrite();
                    std::memset(bytes.data(), 0, bytes.size());
                    slot_packed.normalizePaddingMetadata();
                    slot_packed.sealPublication();
                }
                CPUNativeQuantisedGemmKernel kernel(std::move(slot_packed), CPUProjectionNumericalPolicy::BackendNative);
                // First repack with different data to verify full overwrite on slot reuse (no stale bits).
                kernel.repackInPlaceFromRawNative(type, n, k, raw_dirty, fast_scratch, allow_omp);
                // Second repack with target data must match canonical bytes bit-for-bit!
                kernel.repackInPlaceFromRawNative(type, n, k, raw_target, fast_scratch, allow_omp);

                const auto &got = kernel.packedWeights().native_interleaved;
                const auto &exp = ref_packed.native_interleaved;
                ASSERT_EQ(got.size(), exp.size())
                    << "type=" << tensorTypeName(type) << " n=" << n << " omp=" << allow_omp;
                EXPECT_EQ(std::memcmp(got.data(), exp.data(), exp.size()), 0)
                    << "Bitwise mismatch for type=" << tensorTypeName(type)
                    << " n=" << n << " omp=" << allow_omp;
            }
        }
    }

    // Verify invalid MXFP4 exponent (> 252 with non-zero payload) is rejected by the fast path.
    {
        const auto *fmt = native_quantised_formats::forQuantType(tensorTypeName(TensorType::MXFP4));
        ASSERT_NE(fmt, nullptr);
        constexpr int n = 64;
        auto raw_bad = makeRawMatrix(TensorType::MXFP4, n, k, 9999u);
        raw_bad[0] = std::byte{255};
        raw_bad[1] = std::byte{0x11};
        const auto scratch_layout = NativePackGroupScratch::checked(*fmt);
        std::vector<std::byte> fast_scratch(64u * (static_cast<std::size_t>(k) / 32u) * scratch_layout.bytes);
        CPUNativeQuantisedPackedWeights slot_packed;
        initializeNativeWindowOutput(*fmt, n, k, CPUWeightStoragePlacement::local(), slot_packed);
        {
            auto bytes = slot_packed.native_interleaved.beginRewrite();
            std::memset(bytes.data(), 0, bytes.size());
            slot_packed.normalizePaddingMetadata();
            slot_packed.sealPublication();
        }
        CPUNativeQuantisedGemmKernel kernel(std::move(slot_packed), CPUProjectionNumericalPolicy::BackendNative);
        EXPECT_THROW(kernel.repackInPlaceFromRawNative(TensorType::MXFP4, n, k, raw_bad, fast_scratch, false),
                     std::runtime_error);
        EXPECT_THROW(kernel.repackInPlaceFromRawNative(TensorType::MXFP4, n, k, raw_bad, fast_scratch, true),
                     std::runtime_error);
    }
}

} // namespace llaminar2::test
