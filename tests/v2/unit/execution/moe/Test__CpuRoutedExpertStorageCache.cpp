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
#include "kernels/cpu/gemm/CPUNativeQuantisedFastRepack.h"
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

TEST(Test__CpuRoutedExpertStorageCache, FastRepackBitExactParityAcrossAll23Codebooks)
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

        const auto nextFp16 = [&](std::size_t g) -> std::uint16_t {
            // Exercise signed zero (-0.0 = 0x8000) and +0.0 canonicalization along with normal values.
            if ((g % 31u) == 0u)
                return 0x8000u;
            if ((g % 37u) == 0u)
                return 0x0000u;
            return fp32_to_fp16(scale_dist(rng));
        };

        auto *dst = reinterpret_cast<std::uint8_t *>(raw.data());
        for (std::size_t g = 0; g < groups; ++g)
        {
            std::uint8_t *blk = dst + g * group_bytes;
            for (std::size_t i = 0; i < group_bytes; ++i)
                blk[i] = static_cast<std::uint8_t>(byte_dist(rng));

            switch (type)
            {
            case TensorType::Q4_0:
            case TensorType::IQ4_NL:
            case TensorType::Q2_0:
            case TensorType::Q5_0:
            case TensorType::Q8_0:
            case TensorType::Q8_1:
            case TensorType::IQ4_XS:
            case TensorType::IQ3_S:
            case TensorType::IQ3_XXS:
            case TensorType::IQ2_S:
            case TensorType::IQ2_XXS:
            case TensorType::IQ1_S:
            {
                const std::uint16_t d = nextFp16(g);
                std::memcpy(blk, &d, 2);
                break;
            }
            case TensorType::IQ2_XS:
            {
                const std::uint16_t d = nextFp16(g);
                std::memcpy(blk, &d, 2);
                // Ensure all 128 7-bit sign indices are covered deterministically.
                for (int q = 0; q < 32; ++q)
                {
                    const std::uint16_t entry = static_cast<std::uint16_t>(
                        ((g * 32u + static_cast<std::size_t>(q)) & 0x1FFu) |
                        (((g * 32u + static_cast<std::size_t>(q)) & 0x7Fu) << 9));
                    std::memcpy(blk + 2 + q * 2, &entry, 2);
                }
                break;
            }
            case TensorType::Q4_1:
            case TensorType::Q5_1:
            case TensorType::Q4_K:
            case TensorType::Q5_K:
            {
                const std::uint16_t d = nextFp16(g);
                const std::uint16_t m = nextFp16(g + 1u);
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 2, &m, 2);
                break;
            }
            case TensorType::Q2_K:
            {
                const std::uint16_t d = nextFp16(g);
                const std::uint16_t dmin = nextFp16(g + 1u);
                std::memcpy(blk + 80, &d, 2);
                std::memcpy(blk + 82, &dmin, 2);
                break;
            }
            case TensorType::Q3_K:
            {
                const std::uint16_t d = nextFp16(g);
                std::memcpy(blk + 108, &d, 2);
                break;
            }
            case TensorType::Q6_K:
            {
                const std::uint16_t d = nextFp16(g);
                std::memcpy(blk + 208, &d, 2);
                break;
            }
            case TensorType::Q8_K:
            {
                const float d = ((g % 31u) == 0u) ? -0.0f : scale_dist(rng);
                std::memcpy(blk, &d, 4);
                break;
            }
            case TensorType::IQ1_M:
            {
                // Top 4 bits of each uint16_t in scales[8] reconstruct the 16-bit FP16 scale d.
                const std::uint16_t d = nextFp16(g);
                std::uint16_t sc[4];
                std::memcpy(sc, blk + 48, 8);
                sc[0] = static_cast<std::uint16_t>((sc[0] & 0x0FFFu) | ((d & 0x000Fu) << 12));
                sc[1] = static_cast<std::uint16_t>((sc[1] & 0x0FFFu) | ((d & 0x00F0u) << 8));
                sc[2] = static_cast<std::uint16_t>((sc[2] & 0x0FFFu) | ((d & 0x0F00u) << 4));
                sc[3] = static_cast<std::uint16_t>((sc[3] & 0x0FFFu) | (d & 0xF000u));
                std::memcpy(blk + 48, sc, 8);
                break;
            }
            case TensorType::MXFP4:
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
                break;
            }
            default:
                break;
            }
        }
        return raw;
    };

    const std::array<TensorType, 23> all_types = {
        TensorType::IQ4_NL,
        TensorType::Q8_0,
        TensorType::Q8_1,
        TensorType::Q4_0,
        TensorType::Q4_1,
        TensorType::Q5_0,
        TensorType::Q5_1,
        TensorType::Q6_K,
        TensorType::Q2_K,
        TensorType::Q5_K,
        TensorType::Q3_K,
        TensorType::Q4_K,
        TensorType::Q8_K,
        TensorType::IQ4_XS,
        TensorType::IQ2_XXS,
        TensorType::IQ2_XS,
        TensorType::IQ3_XXS,
        TensorType::IQ2_S,
        TensorType::IQ3_S,
        TensorType::IQ1_S,
        TensorType::IQ1_M,
        TensorType::MXFP4,
        TensorType::Q2_0,
    };

    // Enforce exhaustive totality against the canonical kAllSourceFormats catalog.
    static_assert(native_quantised_formats::kAllSourceFormats.size() == 23u,
                  "Update all_types and tryFastRepackInPlaceFromRawNative when adding a new codebook");
    for (std::size_t idx = 0; idx < native_quantised_formats::kAllSourceFormats.size(); ++idx)
    {
        ASSERT_EQ(std::string_view(tensorTypeName(all_types[idx])),
                  native_quantised_formats::kAllSourceFormats[idx].quant_type)
            << "Catalog order mismatch at index " << idx;
    }

    const std::array<int, 4> ns = {63, 64, 65, 128};
    constexpr int k = 512;

    for (TensorType type : all_types)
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

            const auto &exp = ref_packed.native_interleaved;

            for (bool allow_omp : {false, true})
            {
                // 1. Directly assert the fast path handles this codebook (zero silent fallback!)
                //    even when overwriting a 0xA5-poisoned buffer (detects any unwritten nibble/crumb).
                std::vector<std::uint8_t> poisoned_dst(ref_packed.preparedBytes(), std::uint8_t{0xA5});
                const bool fast_ok = tryFastRepackInPlaceFromRawNative(
                    type, n, k, raw_target, ref_packed, poisoned_dst, allow_omp);
                ASSERT_TRUE(fast_ok)
                    << "Fast repack silently fell back for type=" << tensorTypeName(type)
                    << " n=" << n << " omp=" << allow_omp;
                ASSERT_EQ(poisoned_dst.size(), exp.size());
                EXPECT_EQ(std::memcmp(poisoned_dst.data(), exp.data(), exp.size()), 0)
                    << "Direct fast repack mismatch for type=" << tensorTypeName(type)
                    << " n=" << n << " omp=" << allow_omp;

                // 2. Full kernel slot birth + dirty-slot reuse -> target overwrite -> sealed publication.
                auto kernel = CPUNativeQuantisedGemmKernel::createPreallocatedSlot(
                    *fmt, n, k, CPUWeightStoragePlacement::local(), CPUProjectionNumericalPolicy::BackendNative);
                kernel->repackInPlaceFromRawNative(type, n, k, raw_dirty, fast_scratch, allow_omp);
                kernel->repackInPlaceFromRawNative(type, n, k, raw_target, fast_scratch, allow_omp);

                const auto &got = kernel->packedWeights().native_interleaved;
                ASSERT_EQ(got.size(), exp.size())
                    << "type=" << tensorTypeName(type) << " n=" << n << " omp=" << allow_omp;
                EXPECT_EQ(std::memcmp(got.data(), exp.data(), exp.size()), 0)
                    << "Kernel slot reuse mismatch for type=" << tensorTypeName(type)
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
        auto kernel = CPUNativeQuantisedGemmKernel::createPreallocatedSlot(
            *fmt, n, k, CPUWeightStoragePlacement::local(), CPUProjectionNumericalPolicy::BackendNative);
        EXPECT_THROW(kernel->repackInPlaceFromRawNative(TensorType::MXFP4, n, k, raw_bad, fast_scratch, false),
                     std::runtime_error);
        EXPECT_THROW(kernel->repackInPlaceFromRawNative(TensorType::MXFP4, n, k, raw_bad, fast_scratch, true),
                     std::runtime_error);
    }
}

TEST(Test__CpuRoutedExpertStorageCache, MultiRowRouterBatchAndPooledRingPrefetchParity)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 16;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    for (int l = 0; l < 3; ++l)
    {
        const std::string p = "blk." + std::to_string(l) + ".";
        loader.addQ8_0Tensor(p + "ffn_gate_exps.weight", kDModel, kInter, kExperts, 100 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_up_exps.weight", kDModel, kInter, kExperts, 101 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_down_exps.weight", kInter, kDModel, kExperts, 102 + l * 10);
    }
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = 32;
    policy.io_threads = 2;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(loader, 0, 3, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    // Register FP32 (layer 0), BF16 (layer 1), and FP16 (layer 2) routers to exercise all 3 SIMD batch paths.
    FP32Tensor gate_fp32({kExperts, kDModel});
    std::memset(gate_fp32.mutable_data(), 0, gate_fp32.size_bytes());
    gate_fp32.mutable_data()[3 * kDModel + 0] = 6.0f;
    gate_fp32.mutable_data()[9 * kDModel + 1] = 6.0f;
    cache->registerScoreRoutedLayer(0, &gate_fp32, nullptr, kTopK, /*use_sigmoid=*/false);

    std::vector<std::uint16_t> bf16_raw(static_cast<std::size_t>(kExperts * kDModel), 0u);
    bf16_raw[5 * kDModel + 0] = simd::fp32_to_bf16(6.0f);
    bf16_raw[11 * kDModel + 1] = simd::fp32_to_bf16(6.0f);
    BF16Tensor gate_bf16({kExperts, kDModel}, std::move(bf16_raw));
    cache->registerScoreRoutedLayer(1, &gate_bf16, nullptr, kTopK, /*use_sigmoid=*/true);

    std::vector<std::uint16_t> fp16_raw(static_cast<std::size_t>(kExperts * kDModel), 0u);
    fp16_raw[2 * kDModel + 0] = fp32_to_fp16(6.0f);
    fp16_raw[14 * kDModel + 1] = fp32_to_fp16(6.0f);
    FP16Tensor gate_fp16({kExperts, kDModel}, std::move(fp16_raw));
    cache->registerScoreRoutedLayer(2, &gate_fp16, nullptr, kTopK, /*use_sigmoid=*/false);

    // 4-row hidden batch activates distinct experts across rows 0..3 for all 3 router dtypes.
    std::vector<float> hidden(4u * kDModel, 0.0f);
    hidden[0 * kDModel + 0] = 1.0f;
    hidden[1 * kDModel + 1] = 1.0f;
    hidden[2 * kDModel + 0] = 1.0f;
    hidden[3 * kDModel + 1] = 1.0f;
    cache->prefetchSpeculativeFromHidden(0, hidden.data(), /*rows=*/4, kDModel);
    cache->prefetchSpeculativeFromHidden(1, hidden.data(), /*rows=*/4, kDModel);
    cache->prefetchSpeculativeFromHidden(2, hidden.data(), /*rows=*/4, kDModel);

    for (int wait = 0; wait < 100; ++wait)
    {
        if (cache->stats().resident_slots >= 6u)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    // Also exercise pooled io_uring sliding window (> ring_buf_count ops: 12 experts = 36 reads!).
    const std::array<int, 12> big_wave{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    auto batch = cache->acquireLayerExperts(0, big_wave, CpuRoutedExpertAccessPhase::Prefill);
    EXPECT_EQ(batch.experts().size(), 12u);
    batch.release();

    const std::array<int, 2> l1_pair{5, 11};
    auto b1 = cache->acquireLayerExperts(1, l1_pair, CpuRoutedExpertAccessPhase::Verifier);
    EXPECT_EQ(b1.experts().size(), 2u);
    b1.release();

    const std::array<int, 2> l2_pair{2, 14};
    auto b2 = cache->acquireLayerExperts(2, l2_pair, CpuRoutedExpertAccessPhase::Verifier);
    EXPECT_EQ(b2.experts().size(), 2u);
    b2.release();

    EXPECT_GE(cache->stats().prefetch_speculative_hits, 4u);
}

TEST(Test__CpuRoutedExpertStorageCache, HoptThreeTierNextUseEvictionOrderAndStrictStepEligibility)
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
        loader.addQ8_0Tensor(p + "ffn_gate_exps.weight", kDModel, kInter, kExperts, 70 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_up_exps.weight", kDModel, kInter, kExperts, 71 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_down_exps.weight", kInter, kDModel, kExperts, 72 + l * 10);
    }
    loader.finalizeBackingFile();

    // Part A: Verify exact 3-tier next-use eviction order (Tier 0 Unforecast -> Tier 1 Secondary -> Tier 2 farthest nu_top).
    {
        MoERoutedExpertStoragePolicy policy;
        policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
        policy.max_cached_experts = 4; // Exact 4-slot cache (working floor = max(2*top_k, 4) = 4).
        policy.io_threads = 1;
        policy.prefetch_mode = MoERoutedExpertPrefetchMode::Off;

        auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(loader, 0, 2, kExperts, kDModel, kInter, kTopK);
        auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
        ASSERT_EQ(geom.totalSlots(), 4u);
        auto pma = makePMAForGeometry(geom);
        auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

        // Hash table for layer 0: tok 10 -> {0,1} (j=0), tok 11 -> {2,3} (j=1), tok 12 -> {4,5} (j=2).
        std::vector<std::int32_t> hash_table(16u * kTopK, 0);
        hash_table[10 * kTopK + 0] = 0;
        hash_table[10 * kTopK + 1] = 1;
        hash_table[11 * kTopK + 0] = 2;
        hash_table[11 * kTopK + 1] = 3;
        hash_table[12 * kTopK + 0] = 4;
        hash_table[12 * kTopK + 1] = 5;
        cache->registerHashRoutedLayer(0, hash_table.data(), 16, kTopK);

        // Fill all 4 slots: (0,6) Unforecast, (1,7) Secondary via Signal 3 persistence, (0,2) Top-K j=1, (0,4) Top-K j=2.
        {
            const std::array<int, 3> l0_init{6, 2, 4};
            auto b0 = cache->acquireLayerExperts(0, l0_init, CpuRoutedExpertAccessPhase::Decode);
            EXPECT_EQ(b0.experts().size(), 3u);
        }
        {
            const std::array<int, 1> l1_init{7};
            auto b1 = cache->acquireLayerExperts(1, l1_init, CpuRoutedExpertAccessPhase::Decode);
            EXPECT_EQ(b1.experts().size(), 1u);
            const std::array<int, 2> l1_route{7, 7};
            cache->observeLayerRouting(1, l1_route.data(), /*rows=*/1, kTopK, CpuRoutedExpertAccessPhase::Decode);
        }
        ASSERT_TRUE(cache->isResidentForTest(0, 6));
        ASSERT_TRUE(cache->isResidentForTest(1, 7));
        ASSERT_TRUE(cache->isResidentForTest(0, 2));
        ASSERT_TRUE(cache->isResidentForTest(0, 4));

        // Publish horizon with K_v = 0, K_d = 2: tok 10 (step 10), tok 11 (step 11), tok 12 (step 12).
        const std::array<std::int32_t, 3> horizon{10, 11, 12};
        cache->publishDraftHorizon(/*step_id=*/10u, /*verify_depth=*/0, horizon);
        EXPECT_EQ(cache->stats().hopt_horizons_published, 1u);

        // Miss 1: acquire (0, 0) -> must evict Tier 0 Unforecast (0, 6) first.
        {
            const std::array<int, 1> req{0};
            auto b = cache->acquireLayerExperts(0, req, CpuRoutedExpertAccessPhase::Decode);
            EXPECT_EQ(b.experts().size(), 1u);
        }
        EXPECT_FALSE(cache->isResidentForTest(0, 6));
        EXPECT_TRUE(cache->isResidentForTest(1, 7));
        EXPECT_TRUE(cache->isResidentForTest(0, 2));
        EXPECT_TRUE(cache->isResidentForTest(0, 4));
        EXPECT_TRUE(cache->isResidentForTest(0, 0));

        // Miss 2: acquire (0, 1) -> must evict Tier 1 Secondary (1, 7) before Tier 2 Top-K (0, 2)/(0, 4).
        {
            const std::array<int, 1> req{1};
            auto b = cache->acquireLayerExperts(0, req, CpuRoutedExpertAccessPhase::Decode);
            EXPECT_EQ(b.experts().size(), 1u);
        }
        EXPECT_FALSE(cache->isResidentForTest(1, 7));
        EXPECT_TRUE(cache->isResidentForTest(0, 2));
        EXPECT_TRUE(cache->isResidentForTest(0, 4));
        EXPECT_TRUE(cache->isResidentForTest(0, 0));
        EXPECT_TRUE(cache->isResidentForTest(0, 1));

        // Miss 3: acquire (0, 3) -> all 4 residents are Tier 2 Top-K with nu: (0,0)=20, (0,1)=20, (0,2)=22, (0,4)=24.
        // Belady OPT (Tier 2) must evict farthest nu_top = (0, 4)!
        {
            const std::array<int, 1> req{3};
            auto b = cache->acquireLayerExperts(0, req, CpuRoutedExpertAccessPhase::Decode);
            EXPECT_EQ(b.experts().size(), 1u);
        }
        EXPECT_FALSE(cache->isResidentForTest(0, 4));
        EXPECT_TRUE(cache->isResidentForTest(0, 0));
        EXPECT_TRUE(cache->isResidentForTest(0, 1));
        EXPECT_TRUE(cache->isResidentForTest(0, 2));
        EXPECT_TRUE(cache->isResidentForTest(0, 3));
    }

    // Part B: Verify strict step victim eligibility refuses to evict current-step residents for future-step prefetch.
    {
        MoERoutedExpertStoragePolicy policy;
        policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
        policy.max_cached_experts = 4;
        policy.io_threads = 1;
        policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;

        auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(loader, 0, 2, kExperts, kDModel, kInter, kTopK);
        auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
        ASSERT_EQ(geom.totalSlots(), 4u);
        auto pma = makePMAForGeometry(geom);
        auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

        std::vector<std::int32_t> hash_table(16u * kTopK, 0);
        hash_table[10 * kTopK + 0] = 0;
        hash_table[10 * kTopK + 1] = 1;
        hash_table[11 * kTopK + 0] = 2;
        hash_table[11 * kTopK + 1] = 3;
        cache->registerHashRoutedLayer(0, hash_table.data(), 16, kTopK);

        // Train online prior (confirmations >= 2) so layer 1 experts {0, 1} are Tier 2 Top-K at step base_step for tok 10.
        const std::array<std::int32_t, 1> tok10{10};
        const std::array<int, 2> l1_exps{0, 1};
        cache->setActiveStepTokens(tok10, CpuRoutedExpertAccessPhase::Prefill);
        cache->observeLayerRouting(1, l1_exps.data(), /*rows=*/1, kTopK, CpuRoutedExpertAccessPhase::Prefill);
        cache->observeLayerRouting(1, l1_exps.data(), /*rows=*/1, kTopK, CpuRoutedExpertAccessPhase::Prefill);

        // Load all 4 current-step experts into the 4 slots.
        {
            const std::array<int, 2> l0_req{0, 1};
            auto b0 = cache->acquireLayerExperts(0, l0_req, CpuRoutedExpertAccessPhase::Decode);
            const std::array<int, 2> l1_req{0, 1};
            auto b1 = cache->acquireLayerExperts(1, l1_req, CpuRoutedExpertAccessPhase::Decode);
        }

        // Publish horizon: tok 10 (j=0, step 20) -> {(0,0),(0,1),(1,0),(1,1)}, tok 11 (j=1, step 21) -> {(0,2),(0,3)}.
        const std::array<std::int32_t, 2> horizon{10, 11};
        cache->publishDraftHorizon(/*step_id=*/20u, /*verify_depth=*/0, horizon);

        // Trigger end-of-step prefetch for future step 21 candidates (0,2) and (0,3) under strict step eligibility.
        std::vector<float> dummy_hidden(kDModel, 0.0f);
        cache->prefetchSpeculativeFromHidden(/*next_layer=*/2, dummy_hidden.data(), /*rows=*/1, kDModel);
        cache->resetForReplay(/*clear_cached_slots=*/false); // Drain background queues cleanly without clearing slots.

        // All 4 current-step residents (step 20 <= candidate_step 21) must remain protected and skip counter must rise!
        EXPECT_TRUE(cache->isResidentForTest(0, 0));
        EXPECT_TRUE(cache->isResidentForTest(0, 1));
        EXPECT_TRUE(cache->isResidentForTest(1, 0));
        EXPECT_TRUE(cache->isResidentForTest(1, 1));
        EXPECT_FALSE(cache->isResidentForTest(0, 2));
        EXPECT_FALSE(cache->isResidentForTest(0, 3));
        EXPECT_GE(cache->stats().hopt_prefetch_step_skips, 1u);
    }
}

TEST(Test__CpuRoutedExpertStorageCache, HoptDraftBeyondVerificationAndEndOfStepPrefetch)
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
        loader.addQ8_0Tensor(p + "ffn_gate_exps.weight", kDModel, kInter, kExperts, 90 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_up_exps.weight", kDModel, kInter, kExperts, 91 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_down_exps.weight", kInter, kDModel, kExperts, 92 + l * 10);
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

    std::vector<std::int32_t> hash_table(16u * kTopK, 0);
    hash_table[1 * kTopK + 0] = 0;
    hash_table[1 * kTopK + 1] = 1;
    hash_table[2 * kTopK + 0] = 2;
    hash_table[2 * kTopK + 1] = 3;
    hash_table[3 * kTopK + 0] = 4;
    hash_table[3 * kTopK + 1] = 5;
    cache->registerHashRoutedLayer(0, hash_table.data(), 16, kTopK);

    // Train online zero-sidecar token prior for layer 1 on tok 2 -> {6, 7} (confirmations >= 2).
    const std::array<std::int32_t, 1> tok2{2};
    const std::array<int, 2> l1_tok2_exps{6, 7};
    cache->setActiveStepTokens(tok2, CpuRoutedExpertAccessPhase::Prefill);
    cache->observeLayerRouting(1, l1_tok2_exps.data(), /*rows=*/1, kTopK, CpuRoutedExpertAccessPhase::Prefill);
    cache->observeLayerRouting(1, l1_tok2_exps.data(), /*rows=*/1, kTopK, CpuRoutedExpertAccessPhase::Prefill);

    // Publish DSpark-style K_v = 0, K_d = 2 horizon [1, 2, 3] with confidences [1.0, 0.85, 0.70].
    const std::array<std::int32_t, 3> horizon{1, 2, 3};
    const std::array<float, 3> confs{1.0f, 0.85f, 0.70f};
    cache->publishDraftHorizon(/*step_id=*/1u, /*verify_depth=*/0, horizon, confs);

    // Wait for immediate j == 0 exact hash prefetch of (0, 0) and (0, 1).
    for (int wait = 0; wait < 100; ++wait)
    {
        if (cache->isResidentForTest(0, 0) && cache->isResidentForTest(0, 1))
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(cache->isResidentForTest(0, 0));
    EXPECT_TRUE(cache->isResidentForTest(0, 1));

    // Trigger end-of-step horizon prefetch (next_layer == 2, past final layer) exploiting LMHead+Drafter window.
    std::vector<float> hidden(kDModel, 0.0f);
    cache->prefetchSpeculativeFromHidden(/*next_layer=*/2, hidden.data(), /*rows=*/1, kDModel);
    for (int wait = 0; wait < 100; ++wait)
    {
        if (cache->isResidentForTest(0, 2) && cache->isResidentForTest(0, 3) &&
            cache->isResidentForTest(1, 6) && cache->isResidentForTest(1, 7))
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(cache->isResidentForTest(0, 2));
    EXPECT_TRUE(cache->isResidentForTest(0, 3));
    EXPECT_TRUE(cache->isResidentForTest(1, 6));
    EXPECT_TRUE(cache->isResidentForTest(1, 7));

    const auto st = cache->stats();
    EXPECT_EQ(st.hopt_horizons_published, 1u);
    EXPECT_GE(st.hopt_horizon_prefetch_issued, 4u);
}

TEST(Test__CpuRoutedExpertStorageCache, DecoupledIoRingAndParallelRepackZeroUlpParity)
{
    initCPUBackend(-1);
    constexpr int kDModel = 256;
    constexpr int kInter = 256;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 111);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 112);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 113);
    loader.finalizeBackingFile();

    // Build resident reference engines on the exact same Q8_0 weights.
    const auto resident = buildResidentLayer(loader, 0, kExperts, kDModel, kInter);

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = 8;
    policy.io_threads = 2;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    EXPECT_GE(geom.repackScratchSlots(), 1u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    // Stream 6 cold experts through decoupled io_uring + demand-turbo parallel repack pool.
    {
        const std::array<int, 6> cold_exps{0, 1, 2, 3, 4, 5};
        auto split = cache->acquireLayerExpertsSplit(0, cold_exps, CpuRoutedExpertAccessPhase::Verifier);
        EXPECT_TRUE(split.ready_hits.empty());
        EXPECT_FALSE(split.pending_misses.empty());
        auto materialized = split.pending_misses.wait();
        EXPECT_EQ(materialized.experts().size(), 6u);
    }

    const auto st = cache->stats();
    EXPECT_GE(st.repack_worker_count, 1u);
    EXPECT_GE(st.repack_parallel_tasks, 18u); // 6 experts * 3 matrices (gate/up/down).

    // Verify 0-ULP bit-exact MoE parity after parallel repack + resetForReplay(true) + re-stream.
    cache->resetForReplay(/*clear_cached_slots=*/true);
    EXPECT_EQ(cache->stats().resident_slots, 0u);

    FP32Tensor input({4, kDModel});
    FP32Tensor route_ids({4, kTopK});
    FP32Tensor route_weights({4, kTopK});
    for (std::size_t i = 0; i < input.numel(); ++i)
        input.mutable_data()[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.05f;
    for (int t = 0; t < 4; ++t)
    {
        route_ids.mutable_data()[t * 2 + 0] = static_cast<float>(t);
        route_ids.mutable_data()[t * 2 + 1] = static_cast<float>(t + 2);
        route_weights.mutable_data()[t * 2 + 0] = 0.65f;
        route_weights.mutable_data()[t * 2 + 1] = 0.35f;
    }

    const auto ref = runMoEStage(0, 4, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, &resident, nullptr);
    const auto streamed = runMoEStage(0, 4, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, nullptr, cache);
    EXPECT_EQ(std::memcmp(streamed.data(), ref.data(), ref.size() * sizeof(float)), 0);
}

} // namespace llaminar2::test
