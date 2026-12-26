/**
 * @file Test__DeepSeekV4SpeculativeAdmission.cpp
 * @brief Admit published targets with their embedded drafters on the tensor-parallel placements.
 *
 * Only GGUF metadata is read. The two cards and the host are a recorded
 * inventory, so no device is opened and no weight is loaded. While
 * ModelCapabilities.h keeps a placement closed, the same request must fail.
 * Only a build with CUDA can size the CUDA programs, so another build must
 * refuse the request too.
 */
#include "config/OrchestrationConfigParser.h"
#include "fixtures/backends/NativeGraphObjectGeometryRecordedAccess.h"
#include "models/ModelCapabilities.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.h"
#include "models/deepseek4/DeepSeekV4SpeculativePlan.h"
#include "planning/OrchestrationCandidateAdmission.h"
#include "utils/CPUExecutionTestGeometry.h"
#include "utils/PlanningHostServiceFixture.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

#if defined(HAVE_CUDA) && defined(__linux__)
#include "fixtures/backends/RecordedCUDAHardware.h"

namespace llaminar2
{
/** @brief The same two sm_86 cards as recordedInventory(), for the weightless graphs that admission builds. */
const CUDAHardwareInventory &cudaHardwareMetadata()
{
    static const auto inventory = test::recordedCUDAHardware(2, 8, 6, "recorded card");
    return inventory;
}
} // namespace llaminar2
#endif

namespace llaminar2::test
{
namespace
{
#ifdef HAVE_CUDA
constexpr bool kSizesCUDAPrograms = true;
#else
constexpr bool kSizesCUDAPrograms = false;
#endif

/** @return Two 96 GiB cards on rank 0 and one NUMA node with 512 GiB per rank. */
ClusterInventory recordedInventory(int ranks)
{
    ClusterInventory out;
    out.world_size = ranks;
    for (int rank = 0; rank < ranks; ++rank)
    {
        RankInventory record;
        record.rank = record.local_rank = rank;
        record.node_id = 0;
        record.hostname = "node";
        record.numa_nodes = ranks;
        record.cpu.numa_node = rank;
        record.cpu.memory_bytes = 512ull << 30;
        record.cpu.free_memory_bytes = 500ull << 30;
        record.cpu.compute_units = record.cpu_cores = record.cpu_worker_threads = 32;
        record.cpu_execution = kSyntheticCPUExecutionGeometry;
        for (int card = 0; rank == 0 && card < 2; ++card)
        {
            DeviceInfo gpu;
            gpu.type = DeviceType::CUDA;
            gpu.local_device_id = card;
            gpu.memory_bytes = 96ull << 30;
            gpu.free_memory_bytes = 94ull << 30;
            gpu.compute_units = 84;
            gpu.compute_capability_major = 8;
            gpu.compute_capability_minor = 6;
            gpu.uuid = "recorded-" + std::to_string(card);
            gpu.name = "recorded card";
            gpu.numa_node = 0;
            record.gpus.push_back(std::move(gpu));
        }
        record.p2p_cuda_count = static_cast<int>(record.gpus.size());
        record.p2p_cuda.assign(record.gpus.size() * record.gpus.size(), false);
        out.ranks.push_back(std::move(record));
    }
    out.buildNodeAggregations();
    return out;
}
} // namespace

/**
 * @test Every member is charged for a whole drafter and whole vocabulary tables, and an expert-only rank for neither. The prefix tier on a
 * card is planned in blocks that contain the drafter's context: smaller blocks gave a plan that the runtime could exceed by rounding.
 */
TEST(DeepSeekV4SpeculativeAdmission, PublishedPairFitsBothTensorParallelPlacements)
{
    const char *directory = std::getenv("LLAMINAR_DSV4_REAL_DRAFTER_DIRECTORY");
    ASSERT_TRUE(directory && *directory);
    std::ifstream source(std::filesystem::path(directory) / "real-sources.json");
    ASSERT_TRUE(source);
    const auto target = nlohmann::json::parse(source).at("target").get<std::string>();
    const PlanningModelSource model(target, {}, false, PlanningPairPublication::IncludeDrafterCapability);
    ASSERT_TRUE(model.metadata().drafterPair());
    const auto capabilities = modelCapabilitiesOf(kDeepSeekV4Architecture);
    const auto &backends = model.metadata().drafterPair()->method == DrafterMethod::DSparkBlock ? capabilities.dspark : capabilities.nextn;
    const std::string gpus = "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded";
    for (const int ranks : {1, 2})
    {
        SCOPED_TRACE(ranks);
        const auto admit = [&](bool speculative, int prefixMiB = 0, const char *maintenance = "off") {
            // Whole experts of the published checkpoints do not fit two cards beside a drafter, so one rank gets larger ones.
            auto inventory = recordedInventory(ranks);
            if (ranks == 1)
                for (auto &gpu : inventory.ranks.front().gpus) gpu.memory_bytes = 200ull << 30, gpu.free_memory_bytes = 198ull << 30;
            std::vector<std::string> arguments{"llaminar2", "--model", target, "--context-length", "4096",
                "--tp-allreduce-precision", "fp32", "--moe-continuation-dense-policy", "tensor-parallel",
                "--moe-residency-maintenance", maintenance, "--expert-tier", ranks == 1 ? gpus : gpus + ";max-experts-per-layer=64"};
            if (ranks == 2)
                arguments.insert(arguments.end(), {"--moe-routed-expert-residency", "rebalanced", "--expert-tier",
                    "capacity=cpu:0,cpu:1;priority=10;scope=node_local;expert_compute=tensor-sharded"});
            if (prefixMiB) arguments.insert(arguments.end(), {"--prefix-cache-storage", "tiered", "--prefix-cache-vram-budget-mb", std::to_string(prefixMiB)});
            else arguments.push_back("--no-prefix-cache");
            if (speculative) arguments.insert(arguments.end(), {"--mtp", "--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "3"});
            else arguments.push_back("--no-mtp");
            std::vector<char *> argv;
            for (auto &argument : arguments) argv.push_back(argument.data());
            std::vector<int> members(static_cast<std::size_t>(ranks));
            for (int rank = 0; rank < ranks; ++rank) members[static_cast<std::size_t>(rank)] = rank;
            return AdmittedOrchestrationCandidate::admit(
                {OrchestrationStrategy::ExpertOverlay, ExecutionRankMembership(inventory, members),
                    OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data())},
                model, {.prefill_bucket_rows = {256, 1024}, .minimum_prefill_sequence_rows = 1, .maximum_cached_prefill_buckets = 8,
                    .retained_host_services = planningHostServiceBudgets(ranks),
                    .native_graph_objects = NativeGraphObjectGeometryRecordedAccess::uniform()});
        };
        const auto ordinary = admit(false);
        if (!kSizesCUDAPrograms || !backends.cuda || capabilities.drafter_cuda_tensor_parallel_members != 2 || (ranks == 2 && !capabilities.drafter_cuda_cpu_experts))
        {
            EXPECT_THROW((void)admit(true), std::invalid_argument);
            continue;
        }
        const auto paired = admit(true);
        int drafters = 0;
        for (const auto &device : paired.devicePlans())
        {
            if (!device.dspark_cuda) continue;
            ++drafters;
            EXPECT_EQ(device.world_rank, 0);
            EXPECT_EQ(device.dspark_cuda->members(), 2);
            const PhysicalMemoryAllocatorIdentity owner{device.world_rank, device.device};
            constexpr auto additional = PhysicalMemoryOwner::AdditionalModelWeights;
            const auto *plan = paired.physicalAdmission().plan().find(owner);
            ASSERT_NE(plan, nullptr);
            EXPECT_GT(plan->bytes(additional), device.dspark_cuda->weights().retainedBytes());
            // What a member needs with and without its drafter decides whether a real card can hold the pair.
            const auto gib = [](std::size_t bytes) { return static_cast<double>(bytes) / static_cast<double>(1ull << 30); };
            std::cout << "ranks " << ranks << " cuda:" << device.device.ordinal << " GiB: ordinary "
                << gib(ordinary.physicalAdmission().plan().find(owner)->totalBytes()) << ", speculative " << gib(plan->totalBytes())
                << ", drafter " << gib(device.dspark_cuda->weights().retainedBytes()) << '\n';
            const auto *before = ordinary.physicalAdmission().plan().find(owner);
            ASSERT_NE(before, nullptr);
            EXPECT_GT(plan->bytes(PhysicalMemoryOwner::ExecutionWorkspace), 0u);
            EXPECT_GE(plan->bytes(additional), before->bytes(additional) + device.dspark_cuda->weights().retainedBytes());
        }
        EXPECT_EQ(drafters, 2);
        // Dynamic maintenance is the default. It must not keep the drafter off where no expert can move, and must where one can.
        EXPECT_THROW((void)admit(true, 0, "observe"), std::invalid_argument);
        if (ranks == 1) EXPECT_TRUE(admit(true, 0, "dynamic").rankPlans().front().speculation);
        else EXPECT_THROW((void)admit(true, 0, "dynamic"), std::invalid_argument);
        if (ranks == 1)
        {
            const PhysicalMemoryAllocatorIdentity card{0, DeviceId::cuda(0)};
            const auto tier = [&](const AdmittedOrchestrationCandidate &candidate) {
                return candidate.physicalAdmission().plan().find(card)->bytes(PhysicalMemoryOwner::PrefixDeviceTier); };
            // The first doubled budget that holds a block holds exactly one, so the tier shows the size of a block.
            int budget = 1;
            std::size_t block = 0;
            while (!(block = tier(admit(false, budget))) && budget < 1024) budget *= 2;
            ASSERT_GT(block, 0u);
            const auto drafter = std::ranges::find_if(paired.devicePlans(), [](const auto &device) { return static_cast<bool>(device.dspark_cuda); });
            const auto context = drafter->dspark_cuda->weights().manifest().contextLayout().endpoint(4096).totalBytes;
            ASSERT_GT(context, 0u);
            for (const int mebibytes : {4 * budget, 64 * budget})
                EXPECT_EQ(tier(admit(true, mebibytes)), prefixCacheWholeBlockReservationBytes(static_cast<std::size_t>(mebibytes) << 20, block + context))
                    << mebibytes << " MiB, block " << block << ", drafter context " << context;
        }
        for (const auto &plan : paired.rankPlans())
        {
            EXPECT_EQ(static_cast<bool>(plan.speculation), plan.rank == 0);
            EXPECT_EQ(plan.speculative_target_rows, 4);
        }
    }
}
} // namespace llaminar2::test
