/**
 * @file Test__Qwen36MoE_CPU_SingleDevice_PrefixMTP_Parity.cpp
 * @brief Native MPI fixture with an explicit process-entry backing owner.
 *
 * The executable enters the shared ancestor session before parsing arguments,
 * starting test environments, or initializing MPI. Direct binary runs retain
 * their actual descendants and runtime backing through terminal retirement.
 */
#include "backends/GPUDeviceProcessLifetime.h"
#include "utils/MPISessionOwner.h"
#include "Qwen36MoEParityTestBase.h"

#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "collective/BackendRouter.h"

#include <unistd.h>

using namespace llaminar2;
using namespace llaminar2::test::parity::qwen36;

namespace
{
    MoEPrefixRestoreParityCase cpuSingleDeviceCase()
    {
        auto test_case = qwen36MoEPrefixParityCase(
            "Qwen3.6 MoE CPU SingleDevice parity",
            MoEPrefixParityTopology::SingleDevice);
        test_case.devices = {GlobalDeviceAddress::cpu()};
        test_case.required_cuda_devices = 0;
        test_case.required_rocm_devices = 0;
        test_case.decode_steps = 2;
        return test_case;
    }

    MoEPrefixRestoreParityCase cpuSingleDeviceBenchmarkPromptCase()
    {
        auto test_case = cpuSingleDeviceCase();
        test_case.name = "Qwen3.6 MoE CPU SingleDevice benchmark-prompt MTP diagnostic";
        test_case.prompt = qwen36MoEBenchmarkPrompt();
        test_case.metadata_envs = {
            "LLAMINAR_QWEN36_MOE_MTP_DIAGNOSTIC_METADATA"};
        test_case.default_metadata_path =
            "pytorch_qwen36_moe_mtp_diagnostic_snapshots/metadata.txt";
        test_case.decode_steps = 4;
        test_case.max_seq_len = 768;
        return test_case;
    }

    MoEPrefixRestoreParityCase cpuSingleDeviceDepth3Case()
    {
        auto test_case = cpuSingleDeviceBenchmarkPromptCase();
        test_case.name = "Qwen3.6 MoE CPU SingleDevice depth-3 MTP parity";
        test_case.decode_steps = 4;
        return test_case;
    }
} // namespace

#define QWEN36_MOE_PREFIX_MTP_SUITE Qwen36MoECPUSingleDevicePrefixMTPParity
#define QWEN36_MOE_PREFIX_MTP_CASE cpuSingleDeviceCase
#define QWEN36_MOE_PREFIX_MTP_BENCHMARK_CASE cpuSingleDeviceBenchmarkPromptCase
#define QWEN36_MOE_PREFIX_MTP_DEPTH3_CASE cpuSingleDeviceDepth3Case
#define QWEN36_MOE_PREFIX_MTP_EXPECTS_DIRECT_PUBLICATION 0
#define QWEN36_MOE_PREFIX_MTP_EXPECTS_SIDECAR_MAIN_STATE_PRESERVED 1
#include "Qwen36MoESingleDevicePrefixMTPParityTests.inc"
#include <iostream>

int main(int argc, char **argv)
{
    if (auto terminal = llaminar2::MPISessionOwner::enterProcess(argc, argv))
        return *terminal;
    llaminar2::GPUDeviceProcessLifetime gpu_process_lifetime;

    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    /*
     * The parity binary invokes OrchestrationRunner directly rather than the
     * application RuntimeInitPhase. Declare the aggregate CPU allocation
     * domain before any workspace-owning graph is constructed; production MPI
     * ranks perform the equivalent initialization with their exact NUMA node.
     */
    initCPUBackend(-1);
    ::testing::InitGoogleTest(&argc, argv);
    int result = RUN_ALL_TESTS();

    std::string retirement_error;
    if (!releaseMoEMTPModelContextCampaignCache(&retirement_error))
    {
        std::cerr << retirement_error << '\n';
        result = 1;
    }

    GlobalBackendRouter::shutdown();
    llaminar2::GPUDeviceProcessLifetime::retireActive();

    MPI_Finalize();
    std::cout.flush();
    std::cerr.flush();
    _exit(result);
}
