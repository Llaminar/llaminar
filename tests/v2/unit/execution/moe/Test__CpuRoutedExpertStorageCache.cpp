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
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedFastRepack.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedWeightPacker.h"
#include "kernels/cpu/moe/CPUMoEKernel.h"
#include "loaders/IModelLoader.h"
#include "loaders/PreparedWeightStore.h"
#include "loaders/WeightManager.h"
#include "loaders/WeightPlan.h"
#include "memory/CPUStorageRoot.h"
#include "planning/AutomaticOrchestrationCandidates.h"
#include "planning/AutomaticOrchestrationPlanner.h"
#include "planning/AutomaticPlanningStartup.h"
#include "planning/ClusterInventoryGatherer.h"
#include "planning/ImmutableRowTablePlacementPlanner.h"
#include "planning/MemoryPlanner.h"
#include "planning/ModelMemoryProfile.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/FP16Utils.h"
#include "tensors/TensorFactory.h"
#include "tensors/Tensors.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"
#include "../../../utils/PlanningGGUFFixture.h"
#include "../../../utils/PlanningHostServiceFixture.h"

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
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

std::vector<std::byte> makeDeterministicMXFP4ExpertTensor(
    int num_experts, int rows_n, int cols_k, std::uint32_t seed,
    bool plant_zero_e0_block = false, bool plant_invalid_e253_block = false)
{
    static_assert(sizeof(MXFP4Block) == 17);
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols_k) / 32u;
    const std::size_t row_bytes = blocks_per_row * sizeof(MXFP4Block);
    const std::size_t expert_bytes = static_cast<std::size_t>(rows_n) * row_bytes;
    std::vector<std::byte> raw(static_cast<std::size_t>(num_experts) * expert_bytes);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> exp_dist(120, 134);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    for (int e = 0; e < num_experts; ++e)
    {
        for (int r = 0; r < rows_n; ++r)
        {
            std::byte *row_dst = raw.data() + static_cast<std::size_t>(e) * expert_bytes +
                                 static_cast<std::size_t>(r) * row_bytes;
            for (std::size_t b = 0; b < blocks_per_row; ++b)
            {
                MXFP4Block blk{};
                blk.e = static_cast<std::uint8_t>(exp_dist(rng));
                for (int i = 0; i < 16; ++i)
                    blk.qs[i] = static_cast<std::uint8_t>(byte_dist(rng));
                if (plant_zero_e0_block && e == 0 && r == 0 && b == 0)
                {
                    blk.e = 0u;
                    std::memset(blk.qs, 0, sizeof(blk.qs));
                }
                if (plant_invalid_e253_block && e == 0 && r == 1 && b == 0)
                {
                    blk.e = 253u;
                    blk.qs[0] = 0x31u; // Non-zero nibbles with out-of-range E8M0 exponent
                }
                std::memcpy(row_dst + b * sizeof(MXFP4Block), &blk, sizeof(blk));
            }
        }
    }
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

    void addMXFP4Tensor(const std::string &name, int k, int n, int e, std::uint32_t seed,
                        bool plant_zero_e0_block = false, bool plant_invalid_e253_block = false)
    {
        Entry entry;
        entry.name = name;
        entry.type = TensorType::MXFP4;
        entry.shape = {static_cast<std::size_t>(k), static_cast<std::size_t>(n), static_cast<std::size_t>(e)};
        entry.group_elements = 32;
        entry.group_bytes = sizeof(MXFP4Block);
        entry.bytes = makeDeterministicMXFP4ExpertTensor(e, n, k, seed, plant_zero_e0_block, plant_invalid_e253_block);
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

    void finalizeBackingFile(bool pad_eof_4k = true, std::uint64_t align_bytes = 4096)
    {
        if (!expose_file_coords_)
            return;
        std::ofstream out(backing_path_, std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("Failed to create temp backing file: " + backing_path_.string());
        std::uint64_t cursor = 0;
        const std::uint64_t kAlign = std::max<std::uint64_t>(1u, align_bytes);
        std::vector<char> pad(std::max<std::uint64_t>(4096u, kAlign), 0);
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
        if (pad_eof_4k)
        {
            // Pad EOF to 4096-byte boundary when explicitly requested.
            const std::uint64_t tail = cursor % 4096u;
            if (tail != 0)
            {
                const std::uint64_t need = 4096u - tail;
                out.write(pad.data(), static_cast<std::streamsize>(need));
            }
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
    bool verifier_mode = false,
    MoEOverlayServicePhaseHint service_phase = MoEOverlayServicePhaseHint::Auto)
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
    params.service_phase = service_phase;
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
    EXPECT_EQ(st.storage_reads, 6u);
    if (st.io_ring_active)
    {
        EXPECT_GE(st.repack_worker_count, 1u);
        EXPECT_GE(st.repack_parallel_tasks, 18u); // 6 experts * 3 matrices (gate/up/down).
    }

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

// Regression #3: Unpadded 32-byte-aligned GGUF files whose EOF is NOT a multiple of 4096 bytes
// must succeed cleanly under O_DIRECT (both io_uring and pread) without EINVAL / unexpected EOF poisoning.
TEST(Test__CpuRoutedExpertStorageCache, UnpaddedGgufEofTailReadSucceedsUnderDirectIO)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 6;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 301);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 302);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 303);
    // Real GGUF v3 uses 32-byte alignment and does NOT pad EOF to 4096 bytes.
    loader.finalizeBackingFile(/*pad_eof_4k=*/false, /*align_bytes=*/32);

    const auto loc = loader.nativeWeightSourceFileLocation("blk.0.ffn_down_exps.weight");
    ASSERT_TRUE(loc.has_value());
    const auto file_size = std::filesystem::file_size(loc->file_path);
    ASSERT_NE(file_size % 4096u, 0u) << "Test backing file must not be 4 KiB-aligned at EOF";

    const auto resident = buildResidentLayer(loader, 0, kExperts, kDModel, kInter);

    FP32Tensor input({2, kDModel});
    FP32Tensor route_ids({2, kTopK});
    FP32Tensor route_weights({2, kTopK});
    for (std::size_t i = 0; i < input.numel(); ++i)
        input.mutable_data()[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.06f;
    // Include the very last expert (expert 5) whose down matrix ends right at unpadded EOF.
    route_ids.mutable_data()[0] = 0.0f;
    route_ids.mutable_data()[1] = static_cast<float>(kExperts - 1);
    route_ids.mutable_data()[2] = static_cast<float>(kExperts - 2);
    route_ids.mutable_data()[3] = static_cast<float>(kExperts - 1);
    route_weights.mutable_data()[0] = 0.55f;
    route_weights.mutable_data()[1] = 0.45f;
    route_weights.mutable_data()[2] = 0.40f;
    route_weights.mutable_data()[3] = 0.60f;
    const auto ref = runMoEStage(0, 2, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, &resident, nullptr);

    for (int io_threads : {1, 2})
    {
        MoERoutedExpertStoragePolicy policy;
        policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
        policy.use_direct_io = true;
        policy.io_threads = io_threads;
        policy.max_cached_experts = kExperts;
        policy.prefetch_mode = MoERoutedExpertPrefetchMode::Off;

        auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
            loader, 0, 1, kExperts, kDModel, kInter, kTopK);
        auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
        auto pma = makePMAForGeometry(geom);
        auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

        const auto streamed = runMoEStage(
            0, 2, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights, nullptr, cache);
        EXPECT_FALSE(cache->stats().poisoned) << "io_threads=" << io_threads;
        EXPECT_EQ(std::memcmp(streamed.data(), ref.data(), ref.size() * sizeof(float)), 0)
            << "io_threads=" << io_threads;
    }
}

// Regression #2, #10, #11: Concurrent cache poisoning must never publish stale unrepacked slots,
// wait() must unconditionally throw once poisoned, and resetForReplay() must drain cleanly without spinning.
TEST(Test__CpuRoutedExpertStorageCache, ConcurrentPoisonNeverPublishesStaleWeightsOrDeadlocksReset)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 401);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 402);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 403);
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.io_threads = 2;
    policy.max_cached_experts = kExperts;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    // Inject a deterministic fatal I/O error on expert 3 while concurrently requesting experts 0..5.
    cache->setFaultInjectorForTest([](int, int expert_id, const char *) {
        if (expert_id == 3)
            throw std::runtime_error("injected fatal NVMe read error on expert 3");
    });

    const std::array<int, 6> req{0, 1, 2, 3, 4, 5};
    auto split = cache->acquireLayerExpertsSplit(0, req, CpuRoutedExpertAccessPhase::Verifier);
    EXPECT_THROW((void)split.pending_misses.wait(), std::runtime_error);
    EXPECT_TRUE(cache->stats().poisoned);

    // Subsequent calls while poisoned must also throw (never silently serve stale weights).
    const std::array<int, 1> probe{0};
    EXPECT_THROW((void)cache->acquireLayerExperts(0, probe, CpuRoutedExpertAccessPhase::Decode), std::runtime_error);

    // Clear fault injector and verify resetForReplay drains any queued/retry state promptly without hanging,
    // while keeping terminal poison state sticky so stale/corrupt storage can never be served.
    cache->setFaultInjectorForTest({});
    EXPECT_NO_THROW(cache->resetForReplay(/*clear_cached_slots=*/true));
    EXPECT_TRUE(cache->stats().poisoned);
    EXPECT_EQ(cache->stats().resident_slots, 0u);
    EXPECT_THROW((void)cache->acquireLayerExperts(0, probe, CpuRoutedExpertAccessPhase::Decode), std::runtime_error);
}

// Regression #12: O_DIRECT staging buffers must be explicitly >= 4 KiB-aligned even when logical
// buffer size is below 64 KiB (covering 64 KiB-page ARM64 Linux and non-Linux POSIX).
TEST(Test__CpuRoutedExpertStorageCache, DirectIOReadBuffersGuarantee4KiBAlignmentBelowPageSize)
{
    constexpr std::size_t kSmallDirectIOSize = 20480u; // < 64 KiB
    constexpr std::size_t kDirectAlign = 4096u;
    const auto placement = CPUStoragePlacement::local();
    const std::size_t phys = placement.physicalBytes<std::uint8_t>(kSmallDirectIOSize, kDirectAlign);
    EXPECT_GE(phys, kSmallDirectIOSize);

    EXPECT_THROW(
        (void)CPUWeightStoragePlacement::local().allocateAligned<std::uint8_t>(kSmallDirectIOSize, kDirectAlign),
        std::runtime_error);

    PhysicalMemoryResource res{0, DeviceId::cpu(), phys * 2u, phys * 2u};
    PhysicalMemoryPlanBuilder bom;
    bom.add(res, PhysicalMemoryOwner::ExpertMigrationStaging, phys * 2u);
    auto pma = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(bom.build()), 0);
    const auto accounted = CPUWeightStoragePlacement::accounted(
        pma, DeviceId::cpu(), PhysicalMemoryOwner::ExpertMigrationStaging, CPUWeightStoragePlacement::local());
    auto buf = accounted.allocateAligned<std::uint8_t>(kSmallDirectIOSize, kDirectAlign);
    EXPECT_EQ(buf.size(), kSmallDirectIOSize);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(buf.data()) % kDirectAlign, 0u);

    const CPUStorageRoot<std::uint8_t> root(
        kSmallDirectIOSize, PhysicalMemoryOwner::ExpertMigrationStaging, DeviceId::cpu(),
        placement, CPUStorageInitialization::Uninitialized, kDirectAlign);
    auto owned = root.allocate(pma);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(owned.data()) % kDirectAlign, 0u);
}

// Regression #21: Concurrent callers acquiring overlapping cold experts on a tight-slot cache must
// re-check resident/inflight maps after waiting for a victim slot and never double-load or corrupt pins.
TEST(Test__CpuRoutedExpertStorageCache, ConcurrentAcquireSameColdExpertAndResetWithLivePin)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 6;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 501);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 502);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 503);
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.io_threads = 2;
    policy.max_cached_experts = 4; // Tight capacity forces eviction waits under concurrent callers.
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    // Two concurrent threads repeatedly acquire overlapping cold experts on the same tight cache.
    std::vector<std::thread> threads;
    std::atomic<int> successes{0};
    for (int t = 0; t < 2; ++t)
    {
        threads.emplace_back([&cache, &successes, t]() {
            for (int iter = 0; iter < 12; ++iter)
            {
                const std::array<int, 2> pair{(iter + t) % kExperts, (iter + t + 1) % kExperts};
                auto batch = cache->acquireLayerExperts(0, pair, CpuRoutedExpertAccessPhase::Decode);
                EXPECT_EQ(batch.experts().size(), 2u);
                for (const auto &ex : batch.experts())
                {
                    EXPECT_NE(ex.gate, nullptr);
                    EXPECT_NE(ex.up, nullptr);
                    EXPECT_NE(ex.down, nullptr);
                }
                ++successes;
            }
        });
    }
    for (auto &th : threads)
        th.join();
    EXPECT_EQ(successes.load(), 24);
    EXPECT_EQ(cache->stats().pinned_slots, 0u);

    // Calling resetForReplay(false) while a caller still holds a live pin must not corrupt free_slots;
    // calling resetForReplay(true) while pinned enforces the leaked-pin invariant via std::logic_error.
    {
        const std::array<int, 2> held{0, 1};
        auto live_pin = cache->acquireLayerExperts(0, held, CpuRoutedExpertAccessPhase::Decode);
        EXPECT_EQ(cache->stats().pinned_slots, 2u);
        EXPECT_NO_THROW(cache->resetForReplay(/*clear_cached_slots=*/false));
        EXPECT_EQ(cache->stats().pinned_slots, 2u);
        EXPECT_THROW(cache->resetForReplay(/*clear_cached_slots=*/true), std::logic_error);
        EXPECT_EQ(cache->stats().pinned_slots, 2u);
    }
    EXPECT_EQ(cache->stats().pinned_slots, 0u);
    EXPECT_NO_THROW(cache->resetForReplay(/*clear_cached_slots=*/true));
    const std::array<int, 2> after{2, 3};
    auto reloaded = cache->acquireLayerExperts(0, after, CpuRoutedExpertAccessPhase::Decode);
    EXPECT_EQ(reloaded.experts().size(), 2u);
}

// Regression #5: resolveWithinOwnerBudgets() enforces independent per-owner PMA caps without
// shifting unrelated owner headroom into RoutedExpertWeights, and bindLoaderFileLocations()
// preserves exact byte counts and CPUStoragePlacement.
TEST(Test__CpuRoutedExpertStorageCache, ResolveWithinOwnerBudgetsEnforcesPerOwnerCapsAndBindLoader)
{
    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.2.ffn_gate_exps.weight", 128, 64, 8, 601);
    loader.addQ8_0Tensor("blk.2.ffn_up_exps.weight", 128, 64, 8, 602);
    loader.addQ8_0Tensor("blk.2.ffn_down_exps.weight", 64, 128, 8, 603);
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.io_threads = 2;

    // Planner-side specs have no open loader file locations yet.
    const std::vector<MoERoutedExpertStorageLayerSpec> planned_specs{
        CpuRoutedExpertStorageCacheGeometry::makeLayerSpec(
            /*layer_idx=*/2, /*num_experts=*/8, /*d_model=*/128, /*expert_intermediate=*/64, /*top_k=*/2,
            TensorType::Q8_0, TensorType::Q8_0, TensorType::Q8_0)};
    const auto planned = CpuRoutedExpertStorageCacheGeometry::resolve(
        planned_specs, policy, 4u * 1024u * 1024u, CPUStoragePlacement::local());
    EXPECT_FALSE(planned.layers().front().gate_file.has_value());

    // bindLoaderFileLocations attaches file coordinates without altering a single admitted byte or slot.
    const auto bound = planned.bindLoaderFileLocations(loader);
    EXPECT_TRUE(bound.layers().front().gate_file.has_value());
    EXPECT_EQ(bound.slotPoolBytes(), planned.slotPoolBytes());
    EXPECT_EQ(bound.stagingBytes(), planned.stagingBytes());
    EXPECT_EQ(bound.metadataBytes(), planned.metadataBytes());
    EXPECT_EQ(bound.totalSlots(), planned.totalSlots());
    EXPECT_EQ(bound.placement(), planned.placement());

    // Independent per-owner resolution: even if RetainedHostServiceStorage has +64 MiB of unrelated
    // host services, slotPoolBytes() must NEVER exceed routed_cap (preventing PMA over-claim).
    const std::size_t routed_cap = planned.workingFloorBytes();
    const std::size_t staging_cap = planned.stagingBytes();
    const std::size_t inflated_metadata_cap = planned.metadataBytes() + 64u * 1024u * 1024u;
    const auto owner_bounded = CpuRoutedExpertStorageCacheGeometry::resolveWithinOwnerBudgets(
        planned_specs, policy, routed_cap, staging_cap, inflated_metadata_cap, CPUStoragePlacement::local());
    EXPECT_LE(owner_bounded.slotPoolBytes(), routed_cap);
    EXPECT_LE(owner_bounded.stagingBytes(), staging_cap);
    EXPECT_LE(owner_bounded.metadataBytes(), inflated_metadata_cap);
    EXPECT_EQ(owner_bounded.totalSlots(), planned.workingFloorSlots());
}

// Regression #6: Auto-sized CPU SSD cache in MemoryPlanner must defer until after all fixed device
// BOMs (including sibling GPU host staging) and reserve mandatory post-plan host admissions
// (n-gram/PLE tables and VisionHostTower) so post-plan selection succeeds without OOM.
TEST(Test__CpuRoutedExpertStorageCache, MemoryPlannerAutoSizedSsdCacheReservesNgramAndSiblingHostBoms)
{
    ModelMemoryProfile profile;
    profile.architecture = "qwen4exp";
    profile.n_layers = 2;
    profile.d_model = 256;
    profile.n_heads = 4;
    profile.n_kv_heads = 2;
    profile.head_dim = 64;
    profile.d_ff = 256;
    profile.vocab_size = 1024;
    profile.max_seq_len = 128;
    profile.expert_count = 16;
    profile.expert_used_count = 2;
    profile.expert_feed_forward_length = 128;
    profile.full_attention_interval = 2;
    profile.gdn_conv_kernel_size = 4;
    profile.gdn_state_size = 64;
    profile.gdn_inner_size = 256;
    profile.gdn_group_count = 2;
    profile.gdn_time_step_rank = 4;

    const auto add_tensor = [&](const std::string &name, const std::string &qtype, int layer,
                                std::size_t elements, std::size_t k_dim, std::size_t bytes) {
        TensorSizeInfo info;
        info.name = name;
        info.quant_type = qtype;
        info.layer_index = layer;
        info.elements = elements;
        info.K = k_dim;
        info.native_bytes = bytes;
        profile.tensors.push_back(std::move(info));
    };
    add_tensor("token_embd.weight", "Q8_0", -1, 256u * 1024u, 256u, (256u / 32u) * 34u * 1024u);
    add_tensor("output_norm.weight", "F32", -1, 256u, 256u, 256u * 4u);
    add_tensor("output.weight", "Q8_0", -1, 256u * 1024u, 256u, (256u / 32u) * 34u * 1024u);
    for (int l = 0; l < 2; ++l)
    {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_tensor(p + "attn_norm.weight", "F32", l, 256u, 256u, 256u * 4u);
        add_tensor(p + "ffn_norm.weight", "F32", l, 256u, 256u, 256u * 4u);
        add_tensor(p + "ffn_gate_inp.weight", "F32", l, 256u * 16u, 256u, 256u * 16u * 4u);
        add_tensor(p + "ffn_gate_exps.weight", "Q8_0", l, 256u * 128u * 16u, 256u, (256u / 32u) * 34u * 128u * 16u);
        add_tensor(p + "ffn_up_exps.weight", "Q8_0", l, 256u * 128u * 16u, 256u, (256u / 32u) * 34u * 128u * 16u);
        add_tensor(p + "ffn_down_exps.weight", "Q8_0", l, 128u * 256u * 16u, 128u, (128u / 32u) * 34u * 256u * 16u);
    }

    // Attach PLE / n-gram metadata requiring 64 MiB under MemoryMapped (4 x 16 MiB windows).
    Qwen4ExpMemoryGeometry fn;
    fn.residual_width = 256;
    fn.terminal_head_width = 256;
    fn.residual_branches = 1;
    fn.residual_gate_rank = 16;
    fn.compression_ratio = 4;
    fn.ple_decoder_layer = 0;
    fn.ple_heads = 2;
    fn.ple_row_elements = 256;
    fn.ple_convolution_kernel = 1;
    fn.ple_convolution_dilation = 1;
    fn.ple_convolution_history = 1;
    fn.ple_hash_history_tokens = 1;
    fn.ple_table_gguf_type = 0;
    fn.ple_table_rows = 65536;
    fn.ple_table_row_bytes = 2048;
    fn.ple_table_native_bytes = 65536ull * 2048ull; // 128 MiB native RAM, 64 MiB mmap windows
    fn.ple_head_offsets = {0, 32768};
    fn.ple_head_vocab_sizes = {32768, 32768};
    qwen4exp::setMemoryGeometry(profile, fn);

    // CPU config with auto-sized SSD cache (cache_budget_bytes=0, max_cached_experts=0)
    // and explicit post-plan VisionHostTower reservation (16 MiB), plus tight host RAM (256 MiB)
    // so greedy 100% exhaustion would deterministically break post-plan admissions.
    constexpr std::size_t kHostRam = 256ull * 1024ull * 1024ull;
    constexpr std::size_t kVisionHostReserve = 16ull * 1024ull * 1024ull;

    DevicePlanConfig cpu_cfg;
    cpu_cfg.world_rank = 0;
    cpu_cfg.device = DeviceId::cpu();
    cpu_cfg.device_compute_units = 8;
    cpu_cfg.cpu_execution = CPUExecutionGeometry{
        .cache = {1u << 20, 32u << 20, 16, 16},
        .maximum_native_row_tile = 4,
        .projection_abi = CPUProjectionScheduleABI::X86SharedK,
        .compiled_isa = ISALevel::AVX512,
        .active_isa = ISALevel::AVX512};
    cpu_cfg.device_total_bytes = kHostRam;
    cpu_cfg.device_free_bytes = kHostRam;
    cpu_cfg.max_seq_len = 64;
    cpu_cfg.activation_seq_len = 32;
    cpu_cfg.first_layer = 0;
    cpu_cfg.last_layer = 1;
    cpu_cfg.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    cpu_cfg.moe_expert_storage_policy.cache_budget_bytes = 0;
    cpu_cfg.moe_expert_storage_policy.max_cached_experts = 0;
    cpu_cfg.moe_expert_storage_policy.io_threads = 2;
    cpu_cfg.post_plan_host_admission_reserve_bytes = kVisionHostReserve;
    cpu_cfg.ngram_execution_policy = ImmutableRowTablePolicy{
        ImmutableRowStoragePreference::Automatic, 16u * 1024u * 1024u, 4u};

    const auto mem_plan = MemoryPlanner::plan(profile, {cpu_cfg});
    ASSERT_TRUE(mem_plan.fits()) << mem_plan.renderTable();
    ASSERT_EQ(mem_plan.cpu_expert_storage_geometries.size(), 1u);
    EXPECT_EQ(mem_plan.cpu_expert_storage_geometries.front().first_layer, 0);
    EXPECT_EQ(mem_plan.cpu_expert_storage_geometries.front().last_layer, 1);

    // Post-plan ImmutableRowTablePlacementPlanner must succeed and select MemoryMapped (explicit SSD flag).
    const std::vector<std::vector<DevicePlanConfig>> groups{{cpu_cfg}};
    const auto req = MemoryPlanner::immutableRowTableAdmissionRequest(
        profile, *cpu_cfg.ngram_execution_policy, groups, {}, ImmutableRowTableHostPlacement::taskPolicy());
    ASSERT_TRUE(req.has_value());
    EXPECT_TRUE(req->input.cpuRoutedExpertsStreamingFromSsd());
    const auto selected = ImmutableRowTablePlacementPlanner::select(*req, mem_plan.physicalPlan());
    EXPECT_EQ(selected.placement->storage(), ImmutableRowStorage::MemoryMapped);
    ASSERT_TRUE(selected.physical_plan.fits());

    // Post-plan VisionHostTower reservation must ALSO fit on top of the selected n-gram plan!
    PhysicalMemoryPlanBuilder with_vision(selected.physical_plan);
    with_vision.add(cpu_cfg.deviceResource(), PhysicalMemoryOwner::VisionHostTower, kVisionHostReserve);
    EXPECT_TRUE(with_vision.build().fits());
}

// Regression #13: Declarative Storage expert tiers parsed via CLI (--expert-tier name=storage;priority=N)
// or @storage placement syntax must pass validation AND resolveMoEOverlayAuthorityExecutionKind().
TEST(Test__CpuRoutedExpertStorageCache, DeclarativeStorageTierCliAndOverlayAuthorityExecutionKind)
{
    const auto placed = ExpertTierDefinition::parsePlacement("ssd_cold@storage;priority=2");
    EXPECT_EQ(placed.kind, RoutedExpertTierKind::Storage);
    EXPECT_TRUE(placed.domain.empty());
    EXPECT_EQ(placed.priority, 2);
    EXPECT_TRUE(placed.fallback);

    std::vector<std::string> args = {
        "test", "-m", "dummy.gguf",
        "--expert-tier", "hot=cpu:0;priority=0",
        "--expert-tier", "ssd=storage;priority=1"};
    std::vector<char *> argv;
    for (auto &s : args)
        argv.push_back(s.data());

    const auto cfg = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    ASSERT_TRUE(cfg.moe_routed_expert_plan != nullptr);
    // Storage tier must NOT push an empty domain into plan->domains.
    ASSERT_EQ(cfg.moe_routed_expert_plan->domains.size(), 1u);
    ASSERT_EQ(cfg.moe_routed_expert_plan->routed_tiers.size(), 2u);
    EXPECT_EQ(cfg.moe_routed_expert_plan->routed_tiers[1].kind, RoutedExpertTierKind::Storage);

    MoERoutedExpertPlacementPlan plan = *cfg.moe_routed_expert_plan;
    plan.continuation_domain = "hot";
    plan.shared_expert_domain = "hot";
    plan.placements = {RoutedExpertLayerPlacement{.layer = 0, .routed_expert_tier = {0, 0, 1, 1}}};
    MoERoutedExpertPlacementValidationOptions opts;
    opts.layer_count = 1;
    opts.routed_expert_count = 4;
    const auto validation = validateMoERoutedExpertPlacementPlan(plan, opts);
    EXPECT_TRUE(validation.ok());

    // Must not throw on empty storage-tier domain and must classify execution as HostResident.
    EXPECT_EQ(
        resolveMoEOverlayAuthorityExecutionKind(plan),
        MoEOverlayAuthorityExecutionKind::HostResident);
}

// Regression #15: 1-token Prefill on an SSD-cached CPU MoE stage bypasses tryExecuteStandaloneMoEOneRow()
// and falls through to ordered-partials projections; workspace declaration must declare kCPUProjectionPartials.
TEST(Test__CpuRoutedExpertStorageCache, SingleTokenPrefillOnSsdCachedMoEStageDeclaresOrderedPartials)
{
    initCPUBackend(-1);
    constexpr int kDModel = 256;
    constexpr int kInter = 256;
    constexpr int kExperts = 6;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 701);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 702);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 703);
    loader.finalizeBackingFile();

    const auto resident = buildResidentLayer(loader, 0, kExperts, kDModel, kInter);

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = kExperts;
    policy.io_threads = 2;
    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    FP32Tensor input({1, kDModel});
    FP32Tensor route_ids({1, kTopK});
    FP32Tensor route_weights({1, kTopK});
    for (std::size_t i = 0; i < input.numel(); ++i)
        input.mutable_data()[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.04f;
    route_ids.mutable_data()[0] = 1.0f;
    route_ids.mutable_data()[1] = 4.0f;
    route_weights.mutable_data()[0] = 0.6f;
    route_weights.mutable_data()[1] = 0.4f;

    const auto ref = runMoEStage(
        0, 1, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights,
        &resident, nullptr, /*verifier_mode=*/false, MoEOverlayServicePhaseHint::Prefill);
    const auto streamed = runMoEStage(
        0, 1, kDModel, kInter, kExperts, kTopK, input, route_ids, route_weights,
        nullptr, cache, /*verifier_mode=*/false, MoEOverlayServicePhaseHint::Prefill);
    EXPECT_EQ(std::memcmp(streamed.data(), ref.data(), ref.size() * sizeof(float)), 0);
}

// Regression #16: clearDraftHorizon() must cancel any previously published H-OPT draft horizon
// so subsequent forced steps or new requests do not issue stale horizon prefetches.
TEST(Test__CpuRoutedExpertStorageCache, ClearDraftHorizonCancelsActiveHoptHorizon)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 801);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 802);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 803);
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = kExperts;
    policy.io_threads = 2;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    std::vector<std::int32_t> hash_table(16u * kTopK, 0);
    hash_table[4 * kTopK + 0] = 5;
    hash_table[4 * kTopK + 1] = 6;
    cache->registerHashRoutedLayer(0, hash_table.data(), 16, kTopK);

    // Publish a draft horizon and then clear it immediately.
    const std::array<std::int32_t, 1> draft_tokens{4};
    const std::array<float, 1> draft_probs{0.99f};
    cache->publishDraftHorizon(/*step_id=*/1u, /*verify_depth=*/0, draft_tokens, draft_probs);
    cache->clearDraftHorizon();
    // Wait briefly and reset; verify no subsequent horizon prefetch fires on layer step completion.
    cache->resetForReplay(/*clear_cached_slots=*/true);
    const auto before = cache->stats().hopt_horizon_prefetch_issued;
    {
        const std::array<int, 2> step_exps{0, 1};
        auto batch = cache->acquireLayerExperts(0, step_exps, CpuRoutedExpertAccessPhase::Decode);
        EXPECT_EQ(batch.experts().size(), 2u);
    }
    EXPECT_EQ(cache->stats().hopt_horizon_prefetch_issued, before);
}

// Regression #24: MoERoutingStage::executeDecodeEquivalentVerifierPrefill() must issue Tier-2
// prefetchExact() for routed experts when cpu_expert_storage_cache is attached.
TEST(Test__CpuRoutedExpertStorageCache, MoERoutingStageVerifierPrefillTriggersTier2ExactPrefetch)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;
    constexpr int kSeqLen = 4;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 901);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 902);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 903);
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = kExperts;
    policy.io_threads = 2;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::ExactOnly;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    FP32Tensor input({kSeqLen, kDModel});
    FP32Tensor gate_w({kExperts, kDModel});
    FP32Tensor out_indices({kSeqLen, kTopK});
    FP32Tensor out_weights({kSeqLen, kTopK});
    std::memset(input.mutable_data(), 0, input.size_bytes());
    std::memset(gate_w.mutable_data(), 0, gate_w.size_bytes());
    for (int t = 0; t < kSeqLen; ++t)
        input.mutable_data()[t * kDModel + (t % kDModel)] = 1.0f;
    for (int e = 0; e < kExperts; ++e)
        gate_w.mutable_data()[e * kDModel + (e % kSeqLen)] = static_cast<float>(e + 1);

    MoERoutingStage::Params params;
    params.device_id = DeviceId::cpu();
    params.input = &input;
    params.gate_weights = &gate_w;
    params.output_indices = &out_indices;
    params.output_weights = &out_weights;
    params.seq_len = kSeqLen;
    params.d_model = kDModel;
    params.num_experts = kExperts;
    params.top_k = kTopK;
    params.layer_idx = 0;
    params.force_decode_equivalent_verifier_prefill = true;
    params.cpu_expert_storage_cache = cache;

    MoERoutingStage routing_stage(std::move(params));
    const auto req = routing_stage.getWorkspaceRequirements(kSeqLen, kDModel, kInter);
    const auto ws_plan = DeviceWorkspaceManager::planSerialFamily({req});
    ASSERT_TRUE(ws_plan.valid()) << ws_plan.error;
    const std::size_t ws_bytes = std::max<std::size_t>(ws_plan.totalPhysicalBytes(), 1024u * 1024u);
    PhysicalMemoryResource ws_res{0, DeviceId::cpu(), ws_bytes, ws_bytes};
    PhysicalMemoryPlanBuilder ws_bom;
    ws_bom.add(ws_res, PhysicalMemoryOwner::ExecutionWorkspace, ws_bytes);
    auto ws_pma = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(ws_bom.build()), 0);
    DeviceWorkspaceManager ws(DeviceId::cpu(), ws_bytes, ws_pma);
    ASSERT_TRUE(ws.allocateSerialFamily(ws_plan));
    routing_stage.bindWorkspace(&ws);

    CPUDeviceContext ctx(DeviceId::cpu());
    ASSERT_TRUE(routing_stage.execute(&ctx));
    EXPECT_GT(cache->stats().prefetch_exact_issued, 0u);
}

// Regression #4: WeightManager::prepareCPUWeightSourceBatch() must size against live unclaimed
// PMA WeightLoadStaging headroom (not static plannedBytes) and fall back to single-slot staging
// when sibling GPUs share (DeviceId::cpu(), WeightLoadStaging) for host upload rings.
TEST(Test__CpuRoutedExpertStorageCache, WeightManagerBatchStagingRespectsSiblingGpuAndLiveHeadroom)
{
    initCPUBackend(-1);
    constexpr int kDModel = 256;
    constexpr int kInter = 128;
    constexpr int kExperts = 8;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 1001);
    loader.finalizeBackingFile();

    const std::size_t one_expert_raw = loader.entryAt("blk.0.ffn_gate_exps.weight").bytes.size() / kExperts;
    const std::size_t staging_slot_est =
        CPUStoragePlacement::local().physicalBytes<std::uint8_t>(one_expert_raw + 65536u);
    const std::size_t persistent_budget = 64u * 1024u * 1024u;

    // Case A: CPU-only PMA plan where 3/4 of WeightLoadStaging is already claimed before materialize().
    // Previously plannedBytes() saw the full 4x total and crashed PMA with an over-claim std::logic_error.
    {
        const std::size_t total_staging = staging_slot_est * 4u;
        const std::size_t host_cap = persistent_budget + total_staging;
        PhysicalMemoryResource cpu_res{0, DeviceId::cpu(), host_cap, host_cap};
        PhysicalMemoryPlanBuilder bom;
        bom.add(cpu_res, PhysicalMemoryOwner::PrimaryModelWeights, persistent_budget);
        bom.add(cpu_res, PhysicalMemoryOwner::WeightLoadStaging, total_staging);
        auto pma = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(bom.build()), 0);

        // Pre-claim 3 slots so only 1 slot of unclaimed WeightLoadStaging remains.
        const CPUStorageRoot<std::uint8_t> pre_claim_root(
            staging_slot_est * 3u, PhysicalMemoryOwner::WeightLoadStaging, DeviceId::cpu(),
            CPUStoragePlacement::local(), CPUStorageInitialization::Uninitialized);
        auto pre_claimed = pre_claim_root.allocate(pma);
        ASSERT_GE(pma->remainingAdmittedNewAllocationBytes(DeviceId::cpu(), PhysicalMemoryOwner::WeightLoadStaging),
                  staging_slot_est);

        auto store = std::make_shared<PreparedWeightStore>();
        WeightManager mgr(loader);
        mgr.setPreparedWeightStore(store);
        mgr.installPhysicalMemoryAuthority(pma);

        InferenceStrategy strategy;
        strategy.model_id = ModelContextId{101};
        WeightPlan plan(strategy, PhysicalMemoryOwner::PrimaryModelWeights);
        WeightRequirement req;
        req.canonical_name = "blk.0.ffn_gate_exps.weight";
        req.source_name = req.canonical_name;
        req.role = WeightRole::MoEExpertGate;
        req.layer = 0;
        req.target_device = DeviceId::cpu();
        req.expected_prepared_kind = PreparedWeightKind::CpuPackedGemm;
        plan.add(std::move(req));

        EXPECT_NO_THROW((void)mgr.materialize(plan));
    }

    // Case B: Sibling GPU in the same rank's PMA plan sharing (DeviceId::cpu(), WeightLoadStaging).
    // Even if the GPU claims its host upload ring concurrently, CPU stays on single-slot staging
    // and never steals GPU upload ring bytes.
    {
        const std::size_t gpu_ring_bytes = staging_slot_est * 3u;
        const std::size_t total_staging = staging_slot_est + gpu_ring_bytes;
        const std::size_t host_cap = persistent_budget + total_staging;
        PhysicalMemoryResource cpu_res{0, DeviceId::cpu(), host_cap, host_cap};
        PhysicalMemoryResource gpu_res{0, DeviceId::cuda(0), 1024u * 1024u, 1024u * 1024u};
        PhysicalMemoryPlanBuilder bom;
        bom.add(cpu_res, PhysicalMemoryOwner::PrimaryModelWeights, persistent_budget);
        bom.add(cpu_res, PhysicalMemoryOwner::WeightLoadStaging, total_staging);
        bom.add(gpu_res, PhysicalMemoryOwner::WeightLoadStaging, 1024u * 1024u);
        auto pma = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(bom.build()), 0);

        auto store = std::make_shared<PreparedWeightStore>();
        WeightManager mgr(loader);
        mgr.setPreparedWeightStore(store);
        mgr.installPhysicalMemoryAuthority(pma);

        InferenceStrategy strategy;
        strategy.model_id = ModelContextId{102};
        WeightPlan plan(strategy, PhysicalMemoryOwner::PrimaryModelWeights);
        WeightRequirement req;
        req.canonical_name = "blk.0.ffn_gate_exps.weight";
        req.source_name = req.canonical_name;
        req.role = WeightRole::MoEExpertGate;
        req.layer = 0;
        req.target_device = DeviceId::cpu();
        req.expected_prepared_kind = PreparedWeightKind::CpuPackedGemm;
        plan.add(std::move(req));

        // Simulate sibling GPU holding its full host upload ring concurrently on (cpu, WeightLoadStaging).
        const CPUStorageRoot<std::uint8_t> gpu_host_ring(
            gpu_ring_bytes, PhysicalMemoryOwner::WeightLoadStaging, DeviceId::cpu(),
            CPUStoragePlacement::local(), CPUStorageInitialization::Uninitialized);
        auto ring_lease = gpu_host_ring.allocate(pma);
        EXPECT_NO_THROW((void)mgr.materialize(plan));
    }
}

// Regression #8: Non-first CPU pipeline stage [first_layer, last_layer) must manage only its
// exact global main layer indices (excluding earlier stages and trailing MTP layers).
TEST(Test__CpuRoutedExpertStorageCache, PipelineStageNonZeroGlobalLayerOwnershipExcludesExactRange)
{
    initCPUBackend(-1);
    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    for (int l = 0; l < 5; ++l)
    {
        const std::string p = "blk." + std::to_string(l) + ".";
        loader.addQ8_0Tensor(p + "ffn_gate_exps.weight", 128, 64, 4, 1100 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_up_exps.weight", 128, 64, 4, 1101 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_down_exps.weight", 64, 128, 4, 1102 + l * 10);
    }
    loader.finalizeBackingFile();

    // Stage 1 owns global main layers [2, 4); layer 4 is an MTP layer and [0, 2) belong to stage 0.
    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = 8;
    policy.io_threads = 2;
    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, /*first_layer=*/2, /*num_layers=*/2, /*num_experts=*/4,
        /*d_model=*/128, /*expert_intermediate=*/64, /*top_k=*/2);
    ASSERT_EQ(specs.size(), 2u);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    EXPECT_FALSE(cache->managesLayer(0));
    EXPECT_FALSE(cache->managesLayer(1));
    EXPECT_TRUE(cache->managesLayer(2));
    EXPECT_TRUE(cache->managesLayer(3));
    EXPECT_FALSE(cache->managesLayer(4));
}

TEST(Test__CpuRoutedExpertStorageCache, QFNGeometryTopK10LiveIoEstimateAndBoundedLruScan)
{
    initCPUBackend(-1);
    constexpr int kDModel = 64;
    constexpr int kInter = 64;
    constexpr int kExperts = 32;
    constexpr int kTopK = 10; // QFN top_k=10 (> legacy TokenPriorSlot::kMaxExperts=8)

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    for (int l = 0; l < 2; ++l)
    {
        const std::string p = "blk." + std::to_string(l) + ".";
        loader.addQ8_0Tensor(p + "ffn_gate_exps.weight", kDModel, kInter, kExperts, 200 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_up_exps.weight", kDModel, kInter, kExperts, 201 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_down_exps.weight", kInter, kDModel, kExperts, 202 + l * 10);
    }
    loader.finalizeBackingFile();

    // 1. Tight SSD cache (32 slots across 64 logical experts, top_k_per_step = 20):
    //    0.42 * 32 / 20 = 0.672 <= 1.0 => max_safe_draft_depth MUST cap to 1 to avoid thrashing!
    {
        MoERoutedExpertStoragePolicy policy;
        policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
        policy.max_cached_experts = 32;
        policy.io_threads = 2;
        policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;

        auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
            loader, 0, 2, kExperts, kDModel, kInter, kTopK);
        auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
        auto pma = makePMAForGeometry(geom);
        auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

        // Publish a draft horizon and execute two confirmed steps for token 42 routing all 10 experts.
        const std::array<std::int32_t, 2> horizon{42, 43};
        const std::array<float, 2> confs{1.0f, 0.90f};
        const std::array<int, 10> exps10{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        const std::array<int, 20> verifier_exps{
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            4, 5, 6, 7, 8, 9, 10, 11, 12, 13};

        cache->publishDraftHorizon(/*step_id=*/1u, /*verify_depth=*/1, horizon, confs);
        cache->setActiveStepTokens(horizon, CpuRoutedExpertAccessPhase::Verifier);
        {
            auto b0 = cache->acquireLayerExperts(0, exps10, CpuRoutedExpertAccessPhase::Decode);
            EXPECT_EQ(b0.experts().size(), 10u);
            b0.release();
        }
        cache->observeLayerRouting(0, verifier_exps.data(), /*rows=*/2, kTopK, CpuRoutedExpertAccessPhase::Verifier);

        cache->publishDraftHorizon(/*step_id=*/2u, /*verify_depth=*/1, horizon, confs);
        cache->setActiveStepTokens(std::span<const std::int32_t>{horizon.data(), 1}, CpuRoutedExpertAccessPhase::Decode);
        {
            auto b1 = cache->acquireLayerExperts(0, exps10, CpuRoutedExpertAccessPhase::Decode);
            EXPECT_EQ(b1.experts().size(), 10u);
            b1.release();
        }
        cache->observeLayerRouting(0, exps10.data(), /*rows=*/1, kTopK, CpuRoutedExpertAccessPhase::Decode);

        // Verify liveStepIoEstimate() produces valid portable latency, cross-row dedup, and tight safe cap.
        const auto est = cache->liveStepIoEstimate();
        EXPECT_TRUE(est.valid);
        EXPECT_GT(est.avg_expert_io_us, 0.0);
        EXPECT_GT(est.base_step_io_us, 0.0);
        EXPECT_GT(est.marginal_row_io_us, 0.0);
        EXPECT_GE(est.row_dedup_factor, 0.10);
        EXPECT_LE(est.row_dedup_factor, 1.0);
        EXPECT_EQ(est.max_safe_draft_depth, 1);

        // Verify all 10 experts (including indices 8 and 9 beyond legacy kMaxExperts=8) survive eviction protection
        // when token 42 is republished in the H-OPT horizon after 2 confirmations.
        cache->publishDraftHorizon(/*step_id=*/3u, /*verify_depth=*/0, std::span<const std::int32_t>{horizon.data(), 1},
                                   std::span<const float>{confs.data(), 1});
        // Stream 12 unrelated experts on layer 1; none of layer 0's 10 confirmed horizon experts should be evicted
        // while non-horizon slots remain available.
        const std::array<int, 12> other_l1{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        auto bl1 = cache->acquireLayerExperts(1, other_l1, CpuRoutedExpertAccessPhase::Decode);
        EXPECT_EQ(bl1.experts().size(), 12u);
        bl1.release();
        for (int e : exps10)
            EXPECT_TRUE(cache->isResidentForTest(0, e)) << "Confirmed top_k=10 horizon expert " << e << " evicted";
    }

    // 2. Generous cache covering all 64 logical experts => max_safe_draft_depth == 15 (unrestricted).
    {
        MoERoutedExpertStoragePolicy policy;
        policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
        policy.max_cached_experts = 64;
        policy.io_threads = 2;
        policy.prefetch_mode = MoERoutedExpertPrefetchMode::ExactOnly;

        auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
            loader, 0, 2, kExperts, kDModel, kInter, kTopK);
        auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
        auto pma = makePMAForGeometry(geom);
        auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

        const std::array<int, 10> exps10{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        auto b = cache->acquireLayerExperts(0, exps10, CpuRoutedExpertAccessPhase::Decode);
        EXPECT_EQ(b.experts().size(), 10u);
        b.release();

        const auto est = cache->liveStepIoEstimate();
        EXPECT_TRUE(est.valid);
        EXPECT_EQ(est.max_safe_draft_depth, 15);
    }
}

TEST(Test__CpuRoutedExpertStorageCache, NonGatedLatentMXFP4StreamingFastRepackAndExponentValidation)
{
    initCPUBackend(-1);
    constexpr int kDLatent = 128;
    constexpr int kInter = 192;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;

    // Part A: Non-gated 2-matrix (UP + DOWN only, no GATE) MXFP4 experts with an all-zero e=0 block
    //         and unpadded 32B GGUF alignment under O_DIRECT + SIMD 4x4 transpose repack.
    {
        SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
        loader.addMXFP4Tensor("blk.0.ffn_up_exps.weight", kDLatent, kInter, kExperts, 501,
                              /*plant_zero_e0_block=*/true, /*plant_invalid_e253_block=*/false);
        loader.addMXFP4Tensor("blk.0.ffn_down_exps.weight", kInter, kDLatent, kExperts, 502,
                              /*plant_zero_e0_block=*/true, /*plant_invalid_e253_block=*/false);
        loader.finalizeBackingFile(/*pad_eof_4k=*/false, /*align_bytes=*/32);

        auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
            loader, /*first_layer=*/0, /*num_layers=*/1, kExperts, kDLatent, kInter, kTopK,
            CPUProjectionNumericalPolicy::BackendNative);
        ASSERT_EQ(specs.size(), 1u);
        EXPECT_FALSE(specs[0].has_gate);
        EXPECT_EQ(specs[0].d_model, kDLatent);
        EXPECT_EQ(specs[0].expert_intermediate, kInter);
        EXPECT_EQ(specs[0].gate_prepared_bytes_per_expert, 0u);
        EXPECT_EQ(specs[0].up_type, TensorType::MXFP4);
        EXPECT_EQ(specs[0].down_type, TensorType::MXFP4);

        MoERoutedExpertStoragePolicy policy;
        policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
        policy.use_direct_io = true;
        policy.io_threads = 2;
        policy.max_cached_experts = 6;
        policy.prefetch_mode = MoERoutedExpertPrefetchMode::ExactOnly;

        auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
        ASSERT_EQ(geom.classes().size(), 1u);
        EXPECT_FALSE(geom.classes()[0].has_gate);
        EXPECT_EQ(geom.classes()[0].gate_alloc_bytes, 0u);
        EXPECT_GT(geom.classes()[0].up_alloc_bytes, 0u);
        EXPECT_GT(geom.classes()[0].down_alloc_bytes, 0u);

        auto pma = makePMAForGeometry(geom);
        auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

        // Build resident MXFP4 reference kernels from the exact same raw bytes
        const auto &up_entry = loader.entryAt("blk.0.ffn_up_exps.weight");
        const auto &dn_entry = loader.entryAt("blk.0.ffn_down_exps.weight");
        auto buildResidentMXFP4 = [](const SyntheticRoutedMoELoader::Entry &entry, int e, int n, int k) {
            const std::size_t row_bytes = (static_cast<std::size_t>(k) / 32u) * sizeof(MXFP4Block);
            const std::size_t exp_bytes = static_cast<std::size_t>(n) * row_bytes;
            const auto *src = reinterpret_cast<const std::uint8_t *>(
                entry.bytes.data() + static_cast<std::size_t>(e) * exp_bytes);
            std::vector<std::uint8_t> raw(src, src + exp_bytes);
            MXFP4Tensor t({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, raw);
            return std::make_unique<CPUNativeQuantisedGemmKernel>(
                &t, 0, -1, CPUProjectionNumericalPolicy::BackendNative);
        };

        // Pre-warm experts {0, 1} so split acquisition exercises BOTH ready_hits and pending_misses!
        {
            const std::array<int, 2> warm{0, 1};
            auto bw = cache->acquireLayerExperts(0, warm, CpuRoutedExpertAccessPhase::Decode);
            ASSERT_EQ(bw.experts().size(), 2u);
            for (const auto &tr : bw.experts())
            {
                EXPECT_EQ(tr.gate, nullptr);
                EXPECT_NE(tr.up, nullptr);
                EXPECT_NE(tr.down, nullptr);
            }
        }

        const std::array<int, 4> req{0, 1, 2, 7};
        auto split = cache->acquireLayerExpertsSplit(0, req, CpuRoutedExpertAccessPhase::Decode);
        EXPECT_EQ(split.ready_hits.experts().size(), 2u);
        EXPECT_FALSE(split.pending_misses.empty());
        auto missed = split.pending_misses.wait();
        EXPECT_EQ(missed.experts().size(), 2u);

        std::vector<float> x_lat(kDLatent);
        for (int i = 0; i < kDLatent; ++i)
            x_lat[i] = static_cast<float>((i % 19) - 9) * 0.07f;

        auto verifyTriple = [&](const PinnedRoutedExpertTriple &tr) {
            EXPECT_EQ(tr.gate, nullptr);
            ASSERT_NE(tr.up, nullptr);
            ASSERT_NE(tr.down, nullptr);
            auto ref_up = buildResidentMXFP4(up_entry, tr.expert_id, kInter, kDLatent);
            auto ref_dn = buildResidentMXFP4(dn_entry, tr.expert_id, kDLatent, kInter);

            const auto *s_up = tr.up->exportCPUNativeQuantisedPackedWeights();
            const auto *s_dn = tr.down->exportCPUNativeQuantisedPackedWeights();
            const auto *r_up = ref_up->exportCPUNativeQuantisedPackedWeights();
            const auto *r_dn = ref_dn->exportCPUNativeQuantisedPackedWeights();
            ASSERT_NE(s_up, nullptr);
            ASSERT_NE(s_dn, nullptr);
            ASSERT_NE(r_up, nullptr);
            ASSERT_NE(r_dn, nullptr);

            // Fast SIMD 4x4 transpose repack must match canonical packer byte-for-byte!
            ASSERT_EQ(s_up->native_interleaved.size(), r_up->native_interleaved.size());
            EXPECT_EQ(std::memcmp(s_up->interleavedBase(), r_up->interleavedBase(),
                                  r_up->native_interleaved.size()), 0)
                << "MXFP4 UP packed bytes mismatch for expert " << tr.expert_id;
            ASSERT_EQ(s_dn->native_interleaved.size(), r_dn->native_interleaved.size());
            EXPECT_EQ(std::memcmp(s_dn->interleavedBase(), r_dn->interleavedBase(),
                                  r_dn->native_interleaved.size()), 0)
                << "MXFP4 DOWN packed bytes mismatch for expert " << tr.expert_id;

            // And GEMV projection outputs must match 0-ULP!
            std::vector<float> out_stream(kInter, 0.0f), out_ref(kInter, 0.0f);
            std::vector<float> dn_stream(kDLatent, 0.0f), dn_ref(kDLatent, 0.0f);
            const CPUNativeQuantisedPackedWeights *sp_up[1] = {s_up};
            const CPUNativeQuantisedPackedWeights *rp_up[1] = {r_up};
            float *so_up[1] = {out_stream.data()};
            float *ro_up[1] = {out_ref.data()};
            ASSERT_TRUE(CPUNativeQuantisedGemmKernel::projectRawMulti(
                x_lat.data(), 1, kDLatent, sp_up, so_up, 1, false, nullptr, {},
                CPUProjectionNumericalPolicy::BackendNative));
            ASSERT_TRUE(CPUNativeQuantisedGemmKernel::projectRawMulti(
                x_lat.data(), 1, kDLatent, rp_up, ro_up, 1, false, nullptr, {},
                CPUProjectionNumericalPolicy::BackendNative));
            EXPECT_EQ(std::memcmp(out_stream.data(), out_ref.data(), out_ref.size() * sizeof(float)), 0);

            const CPUNativeQuantisedPackedWeights *sp_dn[1] = {s_dn};
            const CPUNativeQuantisedPackedWeights *rp_dn[1] = {r_dn};
            float *so_dn[1] = {dn_stream.data()};
            float *ro_dn[1] = {dn_ref.data()};
            ASSERT_TRUE(CPUNativeQuantisedGemmKernel::projectRawMulti(
                out_stream.data(), 1, kInter, sp_dn, so_dn, 1, false, nullptr, {},
                CPUProjectionNumericalPolicy::BackendNative));
            ASSERT_TRUE(CPUNativeQuantisedGemmKernel::projectRawMulti(
                out_ref.data(), 1, kInter, rp_dn, ro_dn, 1, false, nullptr, {},
                CPUProjectionNumericalPolicy::BackendNative));
            EXPECT_EQ(std::memcmp(dn_stream.data(), dn_ref.data(), dn_ref.size() * sizeof(float)), 0);
        };

        for (const auto &tr : split.ready_hits.experts())
            verifyTriple(tr);
        for (const auto &tr : missed.experts())
            verifyTriple(tr);
        EXPECT_FALSE(cache->stats().poisoned);
    }

    // Part B: Invalid MXFP4 E8M0 exponent (e = 253 with non-zero nibbles) must throw and poison the cache cleanly.
    {
        SyntheticRoutedMoELoader bad_loader(/*expose_file_coords=*/true);
        bad_loader.addMXFP4Tensor("blk.0.ffn_up_exps.weight", kDLatent, kInter, 4, 601,
                                  /*plant_zero_e0_block=*/false, /*plant_invalid_e253_block=*/true);
        bad_loader.addMXFP4Tensor("blk.0.ffn_down_exps.weight", kInter, kDLatent, 4, 602,
                                  /*plant_zero_e0_block=*/false, /*plant_invalid_e253_block=*/false);
        bad_loader.finalizeBackingFile();

        MoERoutedExpertStoragePolicy policy;
        policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
        policy.io_threads = 1;
        policy.max_cached_experts = 4;
        policy.prefetch_mode = MoERoutedExpertPrefetchMode::Off;

        auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
            bad_loader, 0, 1, 4, kDLatent, kInter, kTopK, CPUProjectionNumericalPolicy::BackendNative);
        auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
        auto pma = makePMAForGeometry(geom);
        auto cache = CpuRoutedExpertStorageCache::create(bad_loader, std::move(geom), pma, DeviceId::cpu());

        const std::array<int, 1> bad_req{0};
        EXPECT_THROW((void)cache->acquireLayerExperts(0, bad_req, CpuRoutedExpertAccessPhase::Decode),
                     std::runtime_error);
        EXPECT_TRUE(cache->stats().poisoned);
    }
}

TEST(Test__CpuRoutedExpertStorageCache, AutomaticPlannerCandidatesAndCliAutoMode)
{
    // 1. Default CLI mode is Automatic; explicit resident/ssd/auto and prefix RAM flag parse cleanly.
    {
        std::vector<std::string> args = {"test", "-m", "dummy.gguf"};
        std::vector<char *> argv;
        for (auto &s : args) argv.push_back(s.data());
        const auto cfg = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
        EXPECT_EQ(cfg.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::Automatic);
        EXPECT_FALSE(cfg.prefix_cache.ram_budget_authored);
    }
    {
        std::vector<std::string> args = {
            "test", "-m", "dummy.gguf",
            "--moe-expert-storage", "auto",
            "--prefix-cache-ram-budget-mb", "1024"};
        std::vector<char *> argv;
        for (auto &s : args) argv.push_back(s.data());
        const auto cfg = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
        EXPECT_EQ(cfg.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::Automatic);
        EXPECT_TRUE(cfg.prefix_cache.ram_budget_authored);
        EXPECT_EQ(cfg.prefix_cache.ram_budget_bytes, 1024ULL * 1024ULL * 1024ULL);
    }

    // 2. Automatic candidate enumeration for CPU single-device MoE models.
    test::PlanningGGUFFixture fixture(/*moe=*/true, /*mtp=*/false, GGUFTensorType::Q4_K, 256);
    const auto metadata = readPlanningModelMetadata(fixture.path());

    ClusterInventory inventory;
    inventory.world_size = 1;
    RankInventory rank0;
    rank0.rank = 0;
    rank0.node_id = 0;
    rank0.local_rank = 0;
    rank0.hostname = "cpu-host";
    rank0.cpu.numa_node = 0;
    rank0.cpu_cores = 4;
    rank0.cpu_worker_threads = 4;
    rank0.numa_nodes = 1;
    rank0.cpu.memory_bytes = 32ULL << 30;
    rank0.cpu.free_memory_bytes = 30ULL << 30;
    rank0.cpu_memory_bytes = rank0.cpu.memory_bytes;
    inventory.ranks.push_back(rank0);
    inventory.buildNodeAggregations();

    auto collect = [&](const OrchestrationConfig &req) {
        std::vector<AutomaticOrchestrationCandidate> out;
        visitAutomaticOrchestrationCandidates(req, metadata, inventory, [&](auto c) {
            out.push_back(std::move(c));
        });
        return out;
    };

    // Automatic mode + untouched default 4 GiB prefix RAM => Resident + SSD(4 GiB) + SSD(256 MiB).
    {
        OrchestrationConfig req;
        req.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::CPU};
        req.automatic_planning.only_strategies = std::vector<OrchestrationStrategy>{OrchestrationStrategy::SingleDevice};
        const auto proposals = collect(req);
        ASSERT_EQ(proposals.size(), 3u);
        EXPECT_EQ(proposals[0].config.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::Resident);
        EXPECT_EQ(proposals[1].config.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::StorageBackedSSD);
        EXPECT_EQ(proposals[1].config.prefix_cache.ram_budget_bytes, kDefaultPrefixCacheRamBudgetBytes);
        EXPECT_EQ(proposals[2].config.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::StorageBackedSSD);
        EXPECT_EQ(proposals[2].config.prefix_cache.ram_budget_bytes, 256ULL * 1024ULL * 1024ULL);
        for (const auto &p : proposals)
            EXPECT_NE(p.config.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::Automatic);
    }

    // Explicit Resident mode => strictly 1 Resident candidate (never auto-spills to SSD).
    {
        OrchestrationConfig req;
        req.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::CPU};
        req.automatic_planning.only_strategies = std::vector<OrchestrationStrategy>{OrchestrationStrategy::SingleDevice};
        req.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::Resident;
        const auto proposals = collect(req);
        ASSERT_EQ(proposals.size(), 1u);
        EXPECT_EQ(proposals[0].config.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::Resident);
    }

    // Explicit user prefix RAM budget => never emits a trimmed prefix variant.
    {
        OrchestrationConfig req;
        req.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::CPU};
        req.automatic_planning.only_strategies = std::vector<OrchestrationStrategy>{OrchestrationStrategy::SingleDevice};
        req.prefix_cache.ram_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
        req.prefix_cache.ram_budget_authored = true;
        const auto proposals = collect(req);
        ASSERT_EQ(proposals.size(), 2u);
        EXPECT_EQ(proposals[0].config.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::Resident);
        EXPECT_EQ(proposals[1].config.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::StorageBackedSSD);
        EXPECT_EQ(proposals[1].config.prefix_cache.ram_budget_bytes, 2048ULL * 1024ULL * 1024ULL);
    }
}

TEST(Test__CpuRoutedExpertStorageCache, NemoChonkWorkspaceOmissionAndBoundedOsHeadroom)
{
    // NemoChonk CPU execution lowers every MoE layer into NEMOCHONK_MEGAKERNEL_SCRATCH
    // (never CPUGroupedMoEStorageLayout). Verify MemoryPlanner does not reserve phantom
    // grouped workspace, bounds activation rows to prefill bucket size under SSD streaming,
    // and leaves safe 5% OS headroom on >= 4 GiB hosts when auto-sizing expert RAM cache.
    ModelMemoryProfile profile;
    profile.architecture = "nemochonk";
    profile.n_layers = 4;
    profile.d_model = 3072;
    profile.d_ff = 6144;
    profile.n_heads = 24;
    profile.n_kv_heads = 1;
    profile.head_dim = 256;
    profile.vocab_size = 262144;
    profile.max_seq_len = 4096;
    profile.expert_count = 64;
    profile.expert_used_count = 10;
    profile.expert_feed_forward_length = 2560;
    profile.expert_shared_feed_forward_length = 2560;
    profile.gdn_group_count = 24;
    profile.gdn_state_size = 128;
    profile.gdn_inner_size = 1536;
    profile.gdn_time_step_rank = 24;

    auto addTensor = [&](const std::string &name, int layer, std::size_t elems, std::size_t k,
                         std::size_t bytes, const std::string &qtype) {
        TensorSizeInfo info;
        info.name = name;
        info.layer_index = layer;
        info.elements = elems;
        info.K = k;
        info.native_bytes = bytes;
        info.quant_type = qtype;
        profile.tensors.push_back(std::move(info));
    };
    addTensor("token_embd.weight", -1, 262144ULL * 3072ULL, 3072, 262144ULL * 3072ULL * 2ULL, "BF16");
    addTensor("output.weight", -1, 262144ULL * 3072ULL, 3072, 262144ULL * 3072ULL * 17ULL / 16ULL, "Q8_0");
    for (int l = 0; l < 4; ++l)
    {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        addTensor(pfx + "ssm_a.weight", l, 24, 24, 96, "F32");
        addTensor(pfx + "ffn_latent_down.weight", l, 768ULL * 3072ULL, 3072, 768ULL * 3072ULL * 2ULL, "BF16");
        addTensor(pfx + "ffn_gate_inp.weight", l, 64ULL * 3072ULL, 3072, 64ULL * 3072ULL * 4ULL, "F32");
        addTensor(pfx + "ffn_up_exps.weight", l, 64ULL * 2560ULL * 768ULL, 768,
                  64ULL * 2560ULL * (768ULL / 256ULL) * 144ULL, "Q4_K");
        addTensor(pfx + "ffn_down_exps.weight", l, 64ULL * 768ULL * 2560ULL, 2560,
                  64ULL * 768ULL * (2560ULL / 256ULL) * 144ULL, "Q4_K");
    }

    constexpr std::size_t kHostRam = 16ULL << 30;
    DevicePlanConfig cfg;
    cfg.world_rank = 0;
    cfg.device = DeviceId::cpu();
    cfg.device_compute_units = 4;
    cfg.cpu_execution = CPUExecutionGeometry::local();
    cfg.device_total_bytes = kHostRam;
    cfg.device_free_bytes = kHostRam;
    cfg.max_seq_len = 4096;
    cfg.activation_seq_len = 4096;
    cfg.first_layer = 0;
    cfg.last_layer = 3;
    cfg.prefix_cache.ram_budget_bytes = 256ULL << 20;
    cfg.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    cfg.moe_expert_storage_policy.cache_budget_bytes = 0;
    cfg.moe_expert_storage_policy.max_cached_experts = 0;

    const auto selected = MemoryPlanner::planLargestFittingResidentGraphRows(
        profile, {cfg}, {64, 128, 256, 384, 448, 512});
    ASSERT_TRUE(selected.memory_plan.fits()) << selected.memory_plan.renderTable();
    // Bounded CPU prefill rows for SSD MoE streaming (512 instead of 4096).
    EXPECT_EQ(selected.resident_graph_rows, 512);
    ASSERT_FALSE(selected.memory_plan.devices.empty());
    const auto &dev = selected.memory_plan.devices.front();
    // No phantom 2.71 GiB CPUGroupedMoEStorageLayout workspace!
    EXPECT_LT(dev.workspace_bytes(), 1ULL << 20);
    // Safe 5% OS headroom (~819 MiB on 16 GiB host) left unallocated when auto-sizing.
    const auto *row = selected.memory_plan.physicalPlan().find({0, DeviceId::cpu()});
    ASSERT_NE(row, nullptr);
    EXPECT_GE(row->remainingBytes(), 700ULL << 20);
    EXPECT_GT(row->bytes(PhysicalMemoryOwner::RoutedExpertWeights), 0u);
}

TEST(Test__CpuRoutedExpertStorageCache, AutomaticPlannerSelectsResidentWhenFitsAndSsdTrimmedPrefixWhenSpilling)
{
    // Real sparse GGUF with 4 layers x 64 experts (d_model=512, F_exp=1024, Q4_K):
    // ~240 MiB routed experts on disk so we can cleanly bracket Resident vs SSD fit
    // using observed host free RAM.
    test::PlanningGGUFFixture fixture(
        /*moe=*/true, /*mtp=*/false, GGUFTensorType::Q4_K, /*expert_width=*/1024,
        /*gdn_projection=*/std::nullopt, /*attention_heads=*/8,
        test::PlanningGGUFFixture::Geometry::Directory, /*main_layers=*/4, /*expert_count=*/64);

    const auto real_inv = gatherClusterInventory(nullptr);
    ASSERT_TRUE(real_inv != nullptr && !real_inv->ranks.empty());
    auto makeInventory = [&](std::size_t free_ram_bytes) {
        ClusterInventory inv = *real_inv;
        inv.world_size = 1;
        inv.ranks.resize(1);
        auto &r = inv.ranks.front();
        r.gpus.clear();
        r.cpu.memory_bytes = free_ram_bytes;
        r.cpu.free_memory_bytes = free_ram_bytes;
        r.cpu_memory_bytes = free_ram_bytes;
        inv.buildNodeAggregations();
        return inv;
    };

    const auto host_services = [](const AutomaticPlanningPreparation &) {
        return test::planningHostServiceBudgets(1);
    };
    const auto native_contexts = [](const AutomaticPlanningPreparation &) {
        return PlanningNativeContextBudgets{};
    };

    // Measure exact resident vs SSD footprint on this fixture first.
    OrchestrationConfig base_req;
    base_req.model_path = fixture.path();
    base_req.max_seq_len = 512;
    base_req.automatic_planning.only_backends = std::vector<DeviceType>{DeviceType::CPU};
    base_req.automatic_planning.only_strategies = std::vector<OrchestrationStrategy>{OrchestrationStrategy::SingleDevice};

    // Case A: Generous RAM (16 GiB) -> Resident fits and strictly beats SSD.
    std::size_t resident_total_bytes = 0;
    {
        const auto inv = makeInventory(16ULL << 30);
        const auto res = AutomaticPlanningStartup::run(
            base_req, inv, nullptr, AutomaticPlanningStartup::preparation(), host_services, native_contexts);
        ASSERT_TRUE(res.root_selection.has_value());
        EXPECT_EQ(res.applied.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::Resident);
        const auto *row = res.root_selection->candidate().physicalAdmission().plan().find({0, DeviceId::cpu()});
        ASSERT_NE(row, nullptr);
        resident_total_bytes = row->totalBytes();
    }

    // Case B: Tight CPU memory cap (512 MiB) where Resident (with default 4 GiB prefix
    // cache) cannot fit, while SSD streaming with auto-trimmed 256 MiB prefix cache fits cleanly!
    ASSERT_GT(resident_total_bytes, 4ULL << 30);
    {
        auto tight_req = base_req;
        tight_req.max_cpu_memory_mb = 512;
        const auto inv = makeInventory(16ULL << 30);
        const auto res = AutomaticPlanningStartup::run(
            tight_req, inv, nullptr, AutomaticPlanningStartup::preparation(), host_services, native_contexts);
        ASSERT_TRUE(res.root_selection.has_value());
        EXPECT_EQ(res.applied.moe_expert_storage_policy.mode, MoERoutedExpertStorageMode::StorageBackedSSD);
        EXPECT_EQ(res.applied.prefix_cache.ram_budget_bytes, 256ULL * 1024ULL * 1024ULL);
        const auto &evidence = res.root_selection->cost().evidence();
        EXPECT_NE(evidence.find("cpu_ssd_expert_slots="), std::string::npos) << evidence;
        EXPECT_NE(evidence.find("cpu_ssd_cache_coverage="), std::string::npos) << evidence;
        EXPECT_NE(evidence.find("measured cold random-read storage service"), std::string::npos) << evidence;
    }

    // Case C: Same tight cap with explicit --moe-expert-storage resident -> MUST fail closed!
    {
        auto strict_req = base_req;
        strict_req.max_cpu_memory_mb = 512;
        strict_req.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::Resident;
        const auto inv = makeInventory(16ULL << 30);
        EXPECT_THROW(
            {
                try
                {
                    (void)AutomaticPlanningStartup::run(
                        strict_req, inv, nullptr, AutomaticPlanningStartup::preparation(), host_services, native_contexts);
                }
                catch (const std::runtime_error &err)
                {
                    EXPECT_NE(std::string(err.what()).find("Physical memory topology admission failed"),
                              std::string::npos)
                        << err.what();
                    throw;
                }
            },
            std::runtime_error);
    }
}

TEST(Test__CpuRoutedExpertStorageCache, ProjectPrequantizedSingleThreadZeroForkAndParityAcrossCodebooks)
{
    initCPUBackend(-1);
    std::mt19937 rng(4242);
    constexpr int K = 256;
    constexpr int N = 192;
    constexpr int kBlocks = K / Q8_1Block::BLOCK_SIZE;

    // 1. Q8_0 packed matrix
    std::unique_ptr<CPUNativeQuantisedGemmKernel> q8_kern;
    {
        const std::size_t row_bytes = static_cast<std::size_t>(kBlocks) * 34u;
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
        std::uniform_real_distribution<float> sdist(0.002f, 0.015f);
        std::uniform_int_distribution<int> qdist(-48, 48);
        for (int r = 0; r < N; ++r)
        {
            std::uint8_t *rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
            for (int b = 0; b < kBlocks; ++b)
            {
                const std::uint16_t d = fp32_to_fp16(sdist(rng));
                std::memcpy(rp + static_cast<std::size_t>(b) * 34u, &d, 2u);
                auto *qs = reinterpret_cast<std::int8_t *>(rp + static_cast<std::size_t>(b) * 34u + 2u);
                for (int i = 0; i < 32; ++i)
                    qs[i] = static_cast<std::int8_t>(qdist(rng));
            }
        }
        Q8_0Tensor t({static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, raw);
        q8_kern = std::make_unique<CPUNativeQuantisedGemmKernel>(&t, 0, -1, CPUProjectionNumericalPolicy::BackendNative);
    }

    // 2. MXFP4 packed matrix
    std::unique_ptr<CPUNativeQuantisedGemmKernel> mxfp4_kern;
    {
        const std::size_t row_bytes = static_cast<std::size_t>(kBlocks) * sizeof(MXFP4Block);
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
        std::uniform_int_distribution<int> edist(121, 130);
        std::uniform_int_distribution<int> bdist(0, 255);
        for (int r = 0; r < N; ++r)
        {
            std::uint8_t *rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
            for (int b = 0; b < kBlocks; ++b)
            {
                MXFP4Block blk{};
                blk.e = static_cast<std::uint8_t>(edist(rng));
                for (int i = 0; i < 16; ++i)
                    blk.qs[i] = static_cast<std::uint8_t>(bdist(rng));
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(MXFP4Block), &blk, sizeof(blk));
            }
        }
        MXFP4Tensor t({static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, raw);
        mxfp4_kern = std::make_unique<CPUNativeQuantisedGemmKernel>(&t, 0, -1, CPUProjectionNumericalPolicy::BackendNative);
    }

    // 2b. MXFP4 GPUAlignedExpert (exercises k_tiles > 1 single-pass E8M0 GEMV and fused small-bpt AMX)
    std::unique_ptr<CPUNativeQuantisedGemmKernel> mxfp4_gpu_kern;
    {
        constexpr int kSmallK = 768; // 24 blocks -> k_tiles=16, bpt=2 (exact NemoChonk routed-up geometry)
        const int small_blocks = kSmallK / Q8_1Block::BLOCK_SIZE;
        const std::size_t row_bytes = static_cast<std::size_t>(small_blocks) * sizeof(MXFP4Block);
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
        std::uniform_int_distribution<int> edist(121, 130);
        std::uniform_int_distribution<int> bdist(0, 255);
        for (int r = 0; r < N; ++r)
        {
            std::uint8_t *rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
            for (int b = 0; b < small_blocks; ++b)
            {
                MXFP4Block blk{};
                blk.e = static_cast<std::uint8_t>(edist(rng));
                for (int i = 0; i < 16; ++i)
                    blk.qs[i] = static_cast<std::uint8_t>(bdist(rng));
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(MXFP4Block), &blk, sizeof(blk));
            }
        }
        MXFP4Tensor t({static_cast<std::size_t>(N), static_cast<std::size_t>(kSmallK)}, raw);
        mxfp4_gpu_kern = std::make_unique<CPUNativeQuantisedGemmKernel>(&t, 0, -1, CPUProjectionNumericalPolicy::GPUAlignedExpert);
    }

    // 3. Q4_K packed matrix
    std::unique_ptr<CPUNativeQuantisedGemmKernel> q4k_kern;
    {
        const std::size_t sb_per_row = static_cast<std::size_t>(K) / Q4_KBlock::BLOCK_SIZE;
        const std::size_t row_bytes = sb_per_row * sizeof(Q4_KBlock);
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(N) * row_bytes);
        std::uniform_real_distribution<float> sdist(0.002f, 0.012f);
        std::uniform_int_distribution<int> bdist(0, 255);
        for (int r = 0; r < N; ++r)
        {
            std::uint8_t *rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
            for (std::size_t sb = 0; sb < sb_per_row; ++sb)
            {
                Q4_KBlock blk{};
                blk.d = fp32_to_fp16(sdist(rng));
                blk.dmin = fp32_to_fp16(sdist(rng) * 0.5f);
                for (int i = 0; i < 12; ++i)
                    blk.scales[i] = static_cast<std::uint8_t>(bdist(rng) & 0x3F);
                for (int i = 0; i < 128; ++i)
                    blk.qs[i] = static_cast<std::uint8_t>(bdist(rng));
                std::memcpy(rp + sb * sizeof(Q4_KBlock), &blk, sizeof(blk));
            }
        }
        Q4_KTensor t({static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, raw);
        q4k_kern = std::make_unique<CPUNativeQuantisedGemmKernel>(&t, 0, -1, CPUProjectionNumericalPolicy::BackendNative);
    }

    const std::array<std::pair<const char *, const CPUNativeQuantisedPackedWeights *>, 3> matrices{{
        {"Q8_0", q8_kern->exportCPUNativeQuantisedPackedWeights()},
        {"MXFP4", mxfp4_kern->exportCPUNativeQuantisedPackedWeights()},
        {"Q4_K", q4k_kern->exportCPUNativeQuantisedPackedWeights()},
    }};

    std::uniform_real_distribution<float> adist(-0.5f, 0.5f);
    for (const int m : {1, 2, 3, 5, 6, 8, 12, 16, 20})
    {
        std::vector<float> a_fp32(static_cast<std::size_t>(m) * K);
        for (float &v : a_fp32)
            v = adist(rng);
        std::vector<Q8_1Block> a_q8(static_cast<std::size_t>(m) * kBlocks);
        CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(a_fp32.data(), a_q8.data(), m, K);

        for (const auto &[name, packed] : matrices)
        {
            ASSERT_NE(packed, nullptr) << name;
            std::vector<float> ref(static_cast<std::size_t>(m) * N, 0.0f);
            std::vector<float> st_out(static_cast<std::size_t>(m) * N, 0.0f);
            float *ref_ptr = ref.data();
            ASSERT_TRUE(CPUNativeQuantisedGemmKernel::projectRawMulti(
                a_fp32.data(), m, K, &packed, &ref_ptr, 1, /*verifier_serial_mode=*/true,
                nullptr, {}, CPUProjectionNumericalPolicy::BackendNative));

            {
                const llaminar::v2::OpenMPTeamForkScope scope;
                ASSERT_TRUE(CPUNativeQuantisedGemmKernel::projectPrequantizedSingleThread(
                    a_q8.data(), m, K, *packed, st_out.data(), /*caller_holds_amx_guard=*/false));
                EXPECT_EQ(scope.forks(), 0u) << name << " m=" << m;
            }

            float max_diff = 0.0f;
            for (std::size_t i = 0; i < ref.size(); ++i)
                max_diff = std::max(max_diff, std::fabs(ref[i] - st_out[i]));
            EXPECT_LT(max_diff, 1e-4f) << "codebook=" << name << " m=" << m;
        }

        // Exact 0-ULP parity on GPUAlignedExpert MXFP4 (K=768, k_tiles=16, bpt=2)
        {
            constexpr int kSmallK = 768;
            const int small_blocks = kSmallK / Q8_1Block::BLOCK_SIZE;
            std::vector<float> a_small(static_cast<std::size_t>(m) * kSmallK);
            for (float &v : a_small)
                v = adist(rng);
            std::vector<Q8_1Block> a_small_q8(static_cast<std::size_t>(m) * small_blocks);
            CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(a_small.data(), a_small_q8.data(), m, kSmallK);
            const auto *packed = mxfp4_gpu_kern->exportCPUNativeQuantisedPackedWeights();
            ASSERT_NE(packed, nullptr);
            std::vector<float> ref(static_cast<std::size_t>(m) * N, 0.0f);
            std::vector<float> st_out(static_cast<std::size_t>(m) * N, 0.0f);
            float *ref_ptr = ref.data();
            ASSERT_TRUE(CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                a_small_q8.data(), m, kSmallK, &packed, &ref_ptr, 1, /*verifier_serial_mode=*/true, std::span<float>{}));
            {
                const llaminar::v2::OpenMPTeamForkScope scope;
                ASSERT_TRUE(CPUNativeQuantisedGemmKernel::projectPrequantizedSingleThread(
                    a_small_q8.data(), m, kSmallK, *packed, st_out.data(), /*caller_holds_amx_guard=*/false));
                EXPECT_EQ(scope.forks(), 0u) << "MXFP4_GPUAligned m=" << m;
            }
            for (std::size_t i = 0; i < ref.size(); ++i)
            {
                ASSERT_EQ(std::bit_cast<std::uint32_t>(ref[i]), std::bit_cast<std::uint32_t>(st_out[i]))
                    << "0-ULP mismatch on MXFP4_GPUAligned m=" << m << " idx=" << i
                    << " ref=" << ref[i] << " got=" << st_out[i];
            }
        }
    }
}

TEST(Test__CpuRoutedExpertStorageCache, PendingExpertBatchWaitNextBatchDrainsMicroWavesAndRespectsPoison)
{
    initCPUBackend(-1);
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kExperts = 12;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    loader.addQ8_0Tensor("blk.0.ffn_gate_exps.weight", kDModel, kInter, kExperts, 1201);
    loader.addQ8_0Tensor("blk.0.ffn_up_exps.weight", kDModel, kInter, kExperts, 1202);
    loader.addQ8_0Tensor("blk.0.ffn_down_exps.weight", kInter, kDModel, kExperts, 1203);
    loader.finalizeBackingFile();

    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = kExperts;
    policy.io_threads = 2;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::Off;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, 0, 1, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    std::vector<int> all_eids(kExperts);
    for (int e = 0; e < kExperts; ++e)
        all_eids[static_cast<std::size_t>(e)] = e;

    auto split = cache->acquireLayerExpertsSplit(0, all_eids, CpuRoutedExpertAccessPhase::Prefill);
    EXPECT_TRUE(split.ready_hits.empty());
    EXPECT_FALSE(split.pending_misses.empty());

    std::vector<bool> seen(kExperts, false);
    std::size_t waves = 0u;
    while (!split.pending_misses.empty())
    {
        auto wave = split.pending_misses.waitNextBatch(/*min_batch=*/2u, /*max_batch=*/4u);
        ASSERT_FALSE(wave.empty());
        EXPECT_LE(wave.experts().size(), 4u);
        for (const auto &tr : wave.experts())
        {
            ASSERT_GE(tr.expert_id, 0);
            ASSERT_LT(tr.expert_id, kExperts);
            EXPECT_FALSE(seen[static_cast<std::size_t>(tr.expert_id)]);
            seen[static_cast<std::size_t>(tr.expert_id)] = true;
            EXPECT_NE(tr.up, nullptr);
            EXPECT_NE(tr.down, nullptr);
        }
        ++waves;
    }
    EXPECT_GE(waves, 3u);
    for (int e = 0; e < kExperts; ++e)
        EXPECT_TRUE(seen[static_cast<std::size_t>(e)]);
    EXPECT_EQ(cache->stats().pinned_slots, 0u);

    // Fatal I/O poison must surface cleanly from waitNextBatch without leaking pins.
    cache->resetForReplay(/*clear_cached_slots=*/true);
    cache->setFaultInjectorForTest([](int, int expert_id, const char *) {
        if (expert_id == 5)
            throw std::runtime_error("injected fatal read failure on expert 5");
    });
    auto bad_split = cache->acquireLayerExpertsSplit(0, all_eids, CpuRoutedExpertAccessPhase::Prefill);
    EXPECT_THROW(
        {
            while (!bad_split.pending_misses.empty())
                (void)bad_split.pending_misses.waitNextBatch(2u, 4u);
        },
        std::runtime_error);
    EXPECT_TRUE(cache->stats().poisoned);
    cache->setFaultInjectorForTest({});
    EXPECT_NO_THROW(cache->resetForReplay(/*clear_cached_slots=*/true));
    EXPECT_EQ(cache->stats().pinned_slots, 0u);
}

TEST(Test__CpuRoutedExpertStorageCache, PrefillBeladyCyclicScanResistancePreservesEarlyLayersAcrossChunks)
{
    initCPUBackend(-1);
    constexpr int kLayers = 4;
    constexpr int kExperts = 4;
    constexpr int kDModel = 128;
    constexpr int kInter = 64;
    constexpr int kTopK = 2;

    SyntheticRoutedMoELoader loader(/*expose_file_coords=*/true);
    for (int l = 0; l < kLayers; ++l)
    {
        const std::string p = "blk." + std::to_string(l) + ".";
        loader.addQ8_0Tensor(p + "ffn_gate_exps.weight", kDModel, kInter, kExperts, 1300 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_up_exps.weight", kDModel, kInter, kExperts, 1301 + l * 10);
        loader.addQ8_0Tensor(p + "ffn_down_exps.weight", kInter, kDModel, kExperts, 1302 + l * 10);
    }
    loader.finalizeBackingFile();

    // Cache holds 8 slots = 2 of the 4 layers (50% residency):
    // Under pure LRU, a 4-layer prefill chunk evicts layer 0 when loading layer 2 -> 0% hit rate on Chunk 1.
    // Under Belady cyclic prefill eviction, layer 2/3 evict just-finished layers (L-1) first, preserving layer 0!
    MoERoutedExpertStoragePolicy policy;
    policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
    policy.max_cached_experts = 8;
    policy.io_threads = 1;
    policy.prefetch_mode = MoERoutedExpertPrefetchMode::Off;

    auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
        loader, 0, kLayers, kExperts, kDModel, kInter, kTopK);
    auto geom = CpuRoutedExpertStorageCacheGeometry::resolve(specs, policy, 64u * 1024u * 1024u);
    auto pma = makePMAForGeometry(geom);
    auto cache = CpuRoutedExpertStorageCache::create(loader, std::move(geom), pma, DeviceId::cpu());

    const std::array<int, 4> all_exps{0, 1, 2, 3};
    // Chunk 0: scan all 4 layers in Prefill phase
    for (int l = 0; l < kLayers; ++l)
    {
        auto pin = cache->acquireLayerExperts(l, all_exps, CpuRoutedExpertAccessPhase::Prefill);
        ASSERT_EQ(pin.experts().size(), 4u);
    }
    const auto st_after_chunk0 = cache->stats();
    EXPECT_EQ(st_after_chunk0.storage_reads, 16u);

    // Chunk 1: re-enter layer 0 — Belady cyclic eviction must have preserved layer 0's experts!
    {
        auto split_l0 = cache->acquireLayerExpertsSplit(0, all_exps, CpuRoutedExpertAccessPhase::Prefill);
        EXPECT_EQ(split_l0.ready_hits.experts().size(), 4u);
        EXPECT_TRUE(split_l0.pending_misses.empty());
    }
}

} // namespace llaminar2::test
