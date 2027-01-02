/**
 * @file Test__TPAllreduceStage.cpp
 * @brief Unit tests for TPAllreduceStage (unified LOCAL + GLOBAL TP allreduce)
 * @author David Sanftenberg
 * @date February 2026
 *
 * Tests for TP all-reduce stage supporting both LOCAL and GLOBAL TP:
 * - Stage construction and properties
 * - Stage type and name
 * - Buffer requirements
 * - Parameter validation
 * - Single-device no-op behavior
 * - LOCAL TP context tests
 *
 * Note: Global TP tests requiring MPI are in the integration test:
 *       tests/v2/integration/execution/compute_stages/stages/Test__TPAllreduceStage_MPI.cpp
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "collective/LocalTPContext.h"
#include "collective/ITPContext.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "tensors/TensorFactory.h"
#include "tensors/Tensors.h"
#include "backends/GlobalDeviceAddress.h"
#include "utils/DebugEnv.h"
#include "utils/MPIContext.h"
#include "utils/PerfStatsCollector.h"
#include "../../../../mocks/MockComputeStage.h"
#include "../../../../mocks/MockLocalTPContext.h"

using namespace llaminar2;
using namespace llaminar2::testing;

namespace
{
    class ScopedEnv
    {
    public:
        ScopedEnv(const char *name, const char *value)
            : name_(name)
        {
            const char *old = std::getenv(name);
            if (old)
                old_value_ = std::string(old);
            if (value)
                ::setenv(name_.c_str(), value, 1);
            else
                ::unsetenv(name_.c_str());
            mutableDebugEnv().reload();
        }

        ~ScopedEnv()
        {
            if (old_value_)
                ::setenv(name_.c_str(), old_value_->c_str(), 1);
            else
                ::unsetenv(name_.c_str());
            mutableDebugEnv().reload();
        }

        ScopedEnv(const ScopedEnv &) = delete;
        ScopedEnv &operator=(const ScopedEnv &) = delete;

    private:
        std::string name_;
        std::optional<std::string> old_value_;
    };

    std::string readTextFile(const char *path)
    {
        std::ifstream input(path);
        if (!input)
            return {};

        std::ostringstream buffer;
        buffer << input.rdbuf();
        return buffer.str();
    }
} // namespace

// =============================================================================
// Test Fixture
// =============================================================================

class Test__TPAllreduceStage : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Create test devices for LOCAL TP
        cuda0_ = GlobalDeviceAddress::cuda(0, 0);
        cuda1_ = GlobalDeviceAddress::cuda(1, 0);

        // Create MPI context (mock - no real MPI needed for unit tests)
        mpi_ctx_ = std::make_shared<MPIContext>(0, 1, MPI_COMM_NULL);

        // Create device context
        ctx_ = std::make_unique<MockDeviceContext>(DeviceId::cpu(), ComputeBackendType::CPU);

        // Create tensor factory
        TensorFactory factory(*mpi_ctx_);
        test_tensor_ = factory.createFP32({4, 128}, DeviceId::cpu());
    }

    GlobalDeviceAddress cuda0_;
    GlobalDeviceAddress cuda1_;
    std::shared_ptr<IMPIContext> mpi_ctx_;
    std::unique_ptr<MockDeviceContext> ctx_;
    std::unique_ptr<FP32Tensor> test_tensor_;
};

// =============================================================================
// Stage Type and Properties Tests
// =============================================================================

/**
 * @test Stage type is ALLREDUCE
 */
TEST_F(Test__TPAllreduceStage, StageTypeIsAllreduce)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = test_tensor_.get();

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_EQ(stage->type(), ComputeStageType::ALLREDUCE);
}

/**
 * @test Stage name is TPAllreduce
 */
TEST_F(Test__TPAllreduceStage, StageNameCorrect)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = test_tensor_.get();

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_EQ(stage->name(), "TPAllreduce");
}

/**
 * @test Stage requires allreduce
 */
TEST_F(Test__TPAllreduceStage, RequiresAllreduce)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_TRUE(stage->requiresAllreduce());
}

/**
 * @test Coherence policy is OUTPUT
 *
 * Collective stages use OUTPUT policy so the executor marks outputs dirty
 * (flags only) after execution. The stage itself records a completion event
 * via mark_device_dirty_with_event() for fine-grained synchronization.
 */
TEST_F(Test__TPAllreduceStage, CoherencePolicyIsOutput)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_EQ(stage->coherencePolicy(), CoherencePolicy::OUTPUT);
}

TEST_F(Test__TPAllreduceStage,
       RootedCollectiveContractsEncodeEveryParticipantRole)
{
    llaminar2::test::MockLocalTPContext tp_ctx;
    tp_ctx.setDevices({cuda0_, cuda1_});
    tp_ctx.setBackend(CollectiveBackendType::NCCL);

    struct ExpectedRole
    {
        TPLocalRootedCollectiveOperation operation;
        int participant;
        const char *precision;
        TPLocalRootedCollectiveTensorRole tensor_role;
        BufferRole buffer_role;
        size_t input_count;
        size_t output_count;
        size_t inout_count;
    };

    constexpr ExpectedRole cases[] = {
        {.operation = TPLocalRootedCollectiveOperation::ReduceSum,
         .participant = 1,
         .precision = "",
         .tensor_role =
             TPLocalRootedCollectiveTensorRole::ReduceRootInOut,
         .buffer_role = BufferRole::INOUT,
         .input_count = 0,
         .output_count = 0,
         .inout_count = 1},
        {.operation = TPLocalRootedCollectiveOperation::ReduceSum,
         .participant = 0,
         .precision = "",
         .tensor_role =
             TPLocalRootedCollectiveTensorRole::ReduceContributorInput,
         .buffer_role = BufferRole::INPUT,
         .input_count = 1,
         .output_count = 0,
         .inout_count = 0},
        {.operation = TPLocalRootedCollectiveOperation::Broadcast,
         .participant = 1,
         .precision = "fp32",
         .tensor_role =
             TPLocalRootedCollectiveTensorRole::BroadcastRootInput,
         .buffer_role = BufferRole::INPUT,
         .input_count = 1,
         .output_count = 0,
         .inout_count = 0},
        {.operation = TPLocalRootedCollectiveOperation::Broadcast,
         .participant = 1,
         .precision = "",
         .tensor_role =
             TPLocalRootedCollectiveTensorRole::BroadcastRootInput,
         .buffer_role = BufferRole::INOUT,
         .input_count = 0,
         .output_count = 0,
         .inout_count = 1},
        {.operation = TPLocalRootedCollectiveOperation::Broadcast,
         .participant = 0,
         .precision = "",
         .tensor_role =
             TPLocalRootedCollectiveTensorRole::BroadcastReceiverOutput,
         .buffer_role = BufferRole::OUTPUT,
         .input_count = 0,
         .output_count = 1,
         .inout_count = 0},
    };

    for (const auto &expected : cases)
    {
        SCOPED_TRACE(
            std::string(toString(expected.operation)) + "/participant=" +
            std::to_string(expected.participant) + "/precision=" +
            expected.precision);

        TPLocalRootedCollectiveStage::Params params;
        params.device_id = DeviceId::cuda(expected.participant);
        params.tp_ctx = &tp_ctx;
        params.tensor = test_tensor_.get();
        params.count = 129;
        params.dtype = CollectiveDataType::FLOAT32;
        params.operation = expected.operation;
        params.root_device_index = 1;
        params.participant_device_index = expected.participant;
        params.stage_name = "canonical_routes_rooted_collective";
        params.precision = expected.precision;
        params.tensor_buffer_id =
            BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;

        TPLocalRootedCollectiveStage stage(std::move(params));
        EXPECT_EQ(stage.type(), ComputeStageType::ROOTED_COLLECTIVE);
        EXPECT_EQ(stage.name(), "tp_local_rooted_collective");
        EXPECT_TRUE(stage.requiresAllreduce());
        EXPECT_EQ(stage.coherencePolicy(), CoherencePolicy::OUTPUT);
        EXPECT_FALSE(stage.supportsGraphCaptureAfterLaunchPreparation())
            << "Rooted collectives expose their complete static capture contract directly.";
        EXPECT_TRUE(stage.isGraphCapturable());
        EXPECT_EQ(stage.tensorRole(), expected.tensor_role);

        const auto requirements = stage.getBufferRequirements();
        ASSERT_EQ(requirements.buffers.size(), 1u);
        EXPECT_EQ(requirements.buffers.front().role, expected.buffer_role);

        const auto contract = stage.bufferContract();
        EXPECT_EQ(contract.inputs.size(), expected.input_count);
        EXPECT_EQ(contract.outputs.size(), expected.output_count);
        EXPECT_EQ(contract.inouts.size(), expected.inout_count);
        EXPECT_EQ(contract.bindingCount(), 1u);

        if (!contract.inouts.empty())
        {
            EXPECT_FALSE(contract.inouts.front().prepare_write_storage)
                << "The reduce root consumes the producer's existing allocation";
        }
        if (!contract.outputs.empty())
        {
            EXPECT_TRUE(contract.outputs.front().prepare_write_storage)
                << "A broadcast receiver owns a newly prepared destination";
        }
    }
}

TEST_F(Test__TPAllreduceStage,
       RootedCollectiveSidebandsRequireCapturableNativeSupport)
{
    llaminar2::test::MockLocalTPContext tp_ctx;
    tp_ctx.setDevices({cuda0_, cuda1_});
    tp_ctx.setBackend(CollectiveBackendType::NCCL);

    TPLocalRootedCollectiveStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.tp_ctx = &tp_ctx;
    params.tensor = test_tensor_.get();
    params.count = 128;
    params.root_device_index = 0;
    params.participant_device_index = 0;
    params.sideband_workspace_bindings.push_back(
        TPAllreduceSidebandWorkspaceBinding{
            .kind = LocalTPCollectiveSidebandKind::Allgather,
            .send_buffer_name = "local_histogram",
            .recv_buffer_name = "gathered_histogram",
            .element_count = 32,
            .dtype = CollectiveDataType::INT32,
            .root_device_index = 0,
            .name = "rebalance_histogram"});

    TPLocalRootedCollectiveStage stage(std::move(params));
    EXPECT_FALSE(stage.supportsGraphCaptureAfterLaunchPreparation());
    EXPECT_FALSE(stage.isGraphCapturable());

    tp_ctx.setRawAllgatherGraphCaptureSupported(true);
    EXPECT_FALSE(stage.supportsGraphCaptureAfterLaunchPreparation());
    EXPECT_TRUE(stage.isGraphCapturable())
        << "The same-stream sideband becomes directly capturable when the LocalTP context exposes its native primitive";
}

TEST_F(Test__TPAllreduceStage, SidebandsExecuteOnSameExplicitStreamAfterPrimaryAllreduce)
{
    const std::string source = readTextFile(LLAMINAR_TP_ALLREDUCE_STAGE_SOURCE);
    ASSERT_FALSE(source.empty());

    const size_t execute_fn = source.find("bool TPAllreduceStage::execute(");
    ASSERT_NE(execute_fn, std::string::npos);
    const size_t workspace_fn = source.find(
        "WorkspaceRequirements TPAllreduceStage::getWorkspaceRequirements(",
        execute_fn);
    ASSERT_NE(workspace_fn, std::string::npos);
    const std::string body = source.substr(execute_fn, workspace_fn - execute_fn);

    EXPECT_NE(body.find("params_.sidebands"), std::string::npos);
    EXPECT_NE(body.find("params_.sideband_workspace_bindings"), std::string::npos);
    EXPECT_NE(body.find("bound_workspace_->getBuffer"), std::string::npos)
        << "Workspace-backed sidebands must resolve buffers at capture/execution time.";
    EXPECT_NE(body.find("workspace sidebands require a bound workspace"), std::string::npos);
    EXPECT_NE(body.find("missing sideband send workspace buffer"), std::string::npos);
    EXPECT_NE(body.find("missing sideband recv workspace buffer"), std::string::npos);
    EXPECT_NE(body.find("dynamic_cast<ILocalTPContext *>"), std::string::npos);
    EXPECT_NE(body.find("allreduceWithSidebandsOnStream"), std::string::npos);
    EXPECT_EQ(body.find("collectiveSidebandOnStream"), std::string::npos)
        << "Production TP sidebands must be grouped with the anchor allreduce, not launched after it.";
    EXPECT_NE(body.find("stage_stream"), std::string::npos);
    EXPECT_NE(body.find("params_.sideband_device_index"), std::string::npos);
    EXPECT_NE(body.find("recordAllreduceSidebandBillOfMaterials(params_, sidebands, true)"), std::string::npos)
        << "Sideband attachment must be visible in tp_allreduce_bom perfstats.";
    EXPECT_NE(source.find("sideband_grouped_with_anchor_collective_calls"), std::string::npos);
    EXPECT_NE(source.find("\"fused_with_anchor\", grouped_with_anchor ? \"true\" : \"false\""), std::string::npos);
    EXPECT_NE(source.find("\"physical_fusion\", grouped_with_anchor ? \"grouped_with_anchor_collective\" : \"separate_backend_collective\""), std::string::npos);
    EXPECT_NE(source.find("\"launch_relation\", grouped_with_anchor ? \"same_group_as_anchor\" : \"same_stream_after_anchor\""), std::string::npos);
}

/**
 * @test Stage supports all backends
 */
TEST_F(Test__TPAllreduceStage, SupportsAllBackends)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_TRUE(stage->supportsBackend(ComputeBackendType::CPU));
    EXPECT_TRUE(stage->supportsBackend(ComputeBackendType::GPU_CUDA));
    EXPECT_TRUE(stage->supportsBackend(ComputeBackendType::GPU_ROCM));
}

// =============================================================================
// Accessor Tests
// =============================================================================

/**
 * @test getTPContext returns correct LOCAL context
 */
TEST_F(Test__TPAllreduceStage, GetTPContextReturnsLocalContext)
{
    // Use HOST backend for unit tests - no GPU initialization needed
    auto tp_ctx = createLocalTPContext({cuda0_, cuda1_}, {}, CollectiveBackendType::HOST);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_EQ(stage->getTPContext(), tp_ctx.get());
    EXPECT_EQ(stage->getTPContext()->degree(), 2);
    EXPECT_FALSE(stage->getTPContext()->isGlobal());
}

/**
 * @test getTensor returns correct tensor
 */
TEST_F(Test__TPAllreduceStage, GetTensorReturnsCorrect)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);
    auto *tensor = test_tensor_.get();

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = tensor;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_EQ(stage->getTensor(), tensor);
}

// =============================================================================
// ITPContext Interface Polymorphism Tests
// =============================================================================

/**
 * @test Stage works with ITPContext* pointing to LocalTPContext
 */
TEST_F(Test__TPAllreduceStage, WorksWithLocalTPContextViaInterface)
{
    auto local_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);
    ITPContext *tp_ctx = local_ctx.get(); // Upcast to base interface

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx;
    params.tensor = test_tensor_.get();

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_FALSE(stage->getTPContext()->isGlobal());
    // Note: AUTO gets resolved to NCCL for CUDA devices
    EXPECT_NE(stage->getTPContext()->backend(), CollectiveBackendType::UPI);

    // Single device no-op should succeed
    EXPECT_TRUE(stage->execute(ctx_.get()));
}

// =============================================================================
// Buffer Requirements Tests
// =============================================================================

/**
 * @test Buffer requirements with valid tensor
 */
TEST_F(Test__TPAllreduceStage, BufferRequirementsWithTensor)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);
    auto *tensor = test_tensor_.get();

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = tensor;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    auto reqs = stage->getBufferRequirements();

    ASSERT_GE(reqs.buffers.size(), 1);
    EXPECT_EQ(reqs.buffers[0].role, BufferRole::INOUT);
    ASSERT_GE(reqs.buffers[0].shape.size(), 2);
    EXPECT_EQ(reqs.buffers[0].shape[0], 4);   // rows
    EXPECT_EQ(reqs.buffers[0].shape[1], 128); // cols
}

/**
 * @test Buffer requirements with null tensor
 */
TEST_F(Test__TPAllreduceStage, BufferRequirementsWithNullTensor)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = nullptr;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    auto reqs = stage->getBufferRequirements();

    EXPECT_TRUE(reqs.buffers.empty());
}

// =============================================================================
// Execute Tests
// =============================================================================

/**
 * @test Execute fails with null tp_ctx
 */
TEST_F(Test__TPAllreduceStage, ExecuteFailsWithNullContext)
{
    TPAllreduceStage::Params params;
    params.tp_ctx = nullptr;
    params.tensor = test_tensor_.get();

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_FALSE(stage->execute(ctx_.get()));
}

/**
 * @test Execute fails with null tensor
 */
TEST_F(Test__TPAllreduceStage, ExecuteFailsWithNullTensor)
{
    // Use HOST backend for unit tests - no GPU initialization needed
    auto tp_ctx = createLocalTPContext({cuda0_, cuda1_}, {}, CollectiveBackendType::HOST);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = nullptr;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_FALSE(stage->execute(ctx_.get()));
}

/**
 * @test Execute succeeds for single device LOCAL TP (no-op)
 */
TEST_F(Test__TPAllreduceStage, ExecuteSucceedsSingleDeviceLocalTP)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    // Initialize tensor with known values
    auto *tensor = test_tensor_.get();
    float *data = tensor->mutable_data();
    for (size_t i = 0; i < tensor->numel(); ++i)
    {
        data[i] = static_cast<float>(i);
    }

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = tensor;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    // Single device - should be no-op and succeed
    EXPECT_TRUE(stage->execute(ctx_.get()));

    // Data should be unchanged
    for (size_t i = 0; i < tensor->numel(); ++i)
    {
        EXPECT_FLOAT_EQ(data[i], static_cast<float>(i));
    }
}

TEST_F(Test__TPAllreduceStage, GpuAllreduceFailsFastWithoutExplicitStream)
{
    auto tp_ctx = createLocalTPContext({cuda0_, cuda1_}, {}, CollectiveBackendType::HOST);
    auto *tensor = test_tensor_.get();

    TPAllreduceStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.tp_ctx = tp_ctx.get();
    params.tensor = tensor;
    params.count = tensor->numel();
    params.stage_name = "layer0_wo_allreduce";
    params.precision = "fp16";

    TPAllreduceStage stage(params);
    MockDeviceContext cuda_ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    EXPECT_THROW((void)stage.execute(&cuda_ctx), std::logic_error);
}

TEST_F(Test__TPAllreduceStage, EmptyPrecisionResolvesBeforeOnStreamCollective)
{
    llaminar2::test::MockLocalTPContext tp_ctx;
    tp_ctx.setDevices({cuda0_, cuda1_});
    tp_ctx.setBackend(CollectiveBackendType::HOST);

    auto *tensor = test_tensor_.get();
    TPAllreduceStage::Params params;
    params.device_id = DeviceId::cpu();
    params.tp_ctx = &tp_ctx;
    params.tensor = tensor;
    params.count = 256;
    params.stage_name = "embedding_allreduce";
    params.precision = "";

    TPAllreduceStage stage(params);
    void *explicit_stream = reinterpret_cast<void *>(0x1234);
    stage.setGPUStream(explicit_stream);

    ASSERT_TRUE(stage.execute(ctx_.get()));

    const auto calls = tp_ctx.getAllreduceCalls();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls.front().stage_name, "embedding_allreduce");
    EXPECT_EQ(calls.front().count, 256u);
    EXPECT_EQ(calls.front().stream, explicit_stream);
    EXPECT_EQ(calls.front().precision, "fp32");
}

/** @test Unset GPU selectors publish FP16 for serial and grouped rows on both backends. */
TEST_F(Test__TPAllreduceStage, GlobalGPUDefaultIsFP16ForSerialAndGroupedRows)
{
    ScopedEnv precision("LLAMINAR_ALLREDUCE_PRECISION", nullptr);
    ScopedEnv threshold("LLAMINAR_ALLREDUCE_FP16_MIN_ELEMENTS", nullptr);
    for (const bool cuda : {true, false})
    {
        const auto device = cuda ? DeviceId::cuda(0) : DeviceId::rocm(0);
        llaminar2::test::MockLocalTPContext tp_ctx;
        tp_ctx.setDevices(cuda
            ? std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)}
            : std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)});
        tp_ctx.setBackend(cuda ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL);
        for (const size_t rows : {1u, 3u, 16u})
        {
            FP32Tensor tensor({rows, 5120u});
            TPAllreduceStage::Params params;
            params.device_id = device;
            params.tp_ctx = &tp_ctx;
            params.tensor = &tensor;
            params.count = tensor.numel();
            params.stage_name = "layer0_wo_allreduce";
            TPAllreduceStage stage(params);
            void *const stream = reinterpret_cast<void *>(0x1234);
            stage.setGPUStream(stream);
            ASSERT_TRUE(stage.execute(nullptr));
            const auto calls = tp_ctx.getAllreduceCalls();
            ASSERT_FALSE(calls.empty());
            EXPECT_EQ(calls.back().precision, "fp16");
            EXPECT_EQ(calls.back().count, rows * 5120);
            EXPECT_EQ(calls.back().stream, stream);
        }
    }
}

// =============================================================================
// Dump Info Tests
// =============================================================================

// Note: The test "ExecuteLocalMultiDeviceFailsWhenTensorNotOnTPDevice" has been
// moved to integration tests (Test__TPAllreduceStage_LocalNCCL.cpp) because it
// requires NCCL backend initialization which touches real GPUs.

/**
 * @test buildDumpInfoImpl includes tensor info
 */
TEST_F(Test__TPAllreduceStage, DumpInfoIncludesTensor)
{
    // Use HOST backend for unit tests - no GPU initialization needed
    auto tp_ctx = createLocalTPContext({cuda0_, cuda1_}, {}, CollectiveBackendType::HOST);
    auto *tensor = test_tensor_.get();

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = tensor;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    auto dump_info = stage->buildDumpInfoImpl();

    // Should have tensor as both input and output (in-place)
    EXPECT_GE(dump_info.inputs.size(), 1);
    EXPECT_GE(dump_info.outputs.size(), 1);
}

/**
 * @test buildDumpInfoImpl includes scalars for LOCAL TP
 */
TEST_F(Test__TPAllreduceStage, DumpInfoIncludesScalarsLocalTP)
{
    // Use HOST backend for unit tests - no GPU initialization needed
    auto tp_ctx = createLocalTPContext({cuda0_, cuda1_}, {}, CollectiveBackendType::HOST);
    auto *tensor = test_tensor_.get();

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = tensor;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    auto dump_info = stage->buildDumpInfoImpl();

    // Should have tp_degree, backend, and tp_scope scalars
    EXPECT_GE(dump_info.scalars.size(), 3);

    // Find tp_scope scalar and verify it's LOCAL (0)
    bool found_tp_scope = false;
    for (const auto &scalar : dump_info.scalars)
    {
        if (scalar.name == std::string_view("tp_scope"))
        {
            found_tp_scope = true;
            EXPECT_EQ(static_cast<int>(scalar.value), static_cast<int>(TPScope::RANK_LOCAL));
        }
    }
    EXPECT_TRUE(found_tp_scope);
}

// =============================================================================
// setParams Tests
// =============================================================================

/**
 * @test setParams updates tensor
 */
TEST_F(Test__TPAllreduceStage, SetParamsUpdatesTensor)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = nullptr;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    EXPECT_EQ(stage->getTensor(), nullptr);

    // Update params with a tensor
    auto *tensor = test_tensor_.get();
    params.tensor = tensor;
    stage->setParams(params);

    EXPECT_EQ(stage->getTensor(), tensor);
}

// =============================================================================
// Custom Count Tests
// =============================================================================

/**
 * @test Custom count parameter is respected
 */
TEST_F(Test__TPAllreduceStage, CustomCountIsRespected)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);
    auto *tensor = test_tensor_.get();

    // Tensor has 4 * 128 = 512 elements, but we only want to reduce 256
    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = tensor;
    params.count = 256;

    auto stage = std::make_unique<TPAllreduceStage>(params);

    // Single device - no-op, but count should still be set correctly
    // We can verify via dump info
    auto dump_info = stage->buildDumpInfoImpl();

    // Input/output rows should be calculated based on custom count
    // With 128 cols and 256 count, rows = 256 / 128 = 2
    ASSERT_GE(dump_info.inputs.size(), 1);
    EXPECT_EQ(dump_info.inputs[0].rows, 2); // 256 / 128 cols
}

/**
 * @test Stage name parameter is stored
 */
TEST_F(Test__TPAllreduceStage, StageNameParameterStored)
{
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = test_tensor_.get();
    params.stage_name = "layer0_wo_proj_allreduce";

    auto stage = std::make_unique<TPAllreduceStage>(params);

    // Single device execute should succeed
    EXPECT_TRUE(stage->execute(ctx_.get()));
}

/**
 * @test Execute records a per-buffer bill of materials entry when perf stats are enabled
 */
TEST_F(Test__TPAllreduceStage, RecordsBillOfMaterialsForMoERoutedAllreduce)
{
    ScopedEnv enable_perf_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = test_tensor_.get();
    params.count = 256;
    params.stage_name = "layer0_moe_expert_overlay_fast_allreduce";
    params.precision = "fp16";

    auto stage = std::make_unique<TPAllreduceStage>(params);

    ASSERT_TRUE(stage->execute(ctx_.get()));

    const auto records = PerfStatsCollector::snapshot({"tp_allreduce_bom"});
    const PerfStatRecord *bytes = nullptr;
    const PerfStatRecord *stages = nullptr;
    for (const auto &record : records)
    {
        if (record.name == "bytes")
            bytes = &record;
        else if (record.name == "stages")
            stages = &record;
    }

    ASSERT_NE(bytes, nullptr);
    EXPECT_EQ(bytes->domain, "tp_allreduce_bom");
    EXPECT_DOUBLE_EQ(bytes->value, 256.0 * sizeof(float));
    EXPECT_EQ(bytes->tags.at("role"), "moe_routed_expert");
    EXPECT_EQ(bytes->tags.at("stage"), "layer0_moe_expert_overlay_fast_allreduce");
    EXPECT_EQ(bytes->tags.at("elements"), "256");
    EXPECT_EQ(bytes->tags.at("element_bytes"), std::to_string(sizeof(float)));
    EXPECT_EQ(bytes->tags.at("tensor_element_bytes"), std::to_string(sizeof(float)));
    EXPECT_EQ(bytes->tags.at("tensor_numel"), std::to_string(test_tensor_->numel()));
    EXPECT_EQ(bytes->tags.at("tensor_type"), "FP32");
    EXPECT_EQ(bytes->tags.at("precision"), "fp16");
    EXPECT_EQ(bytes->tags.at("requested_transport_precision"), "fp16");
    EXPECT_EQ(bytes->tags.at("transport_precision"), "fp32");
    EXPECT_EQ(bytes->tags.at("scope"), "rank_local");
    EXPECT_EQ(bytes->tags.at("degree"), "1");
    EXPECT_EQ(bytes->tags.at("no_op"), "true");

    ASSERT_NE(stages, nullptr);
    EXPECT_DOUBLE_EQ(stages->value, 1.0);
    EXPECT_EQ(stages->tags.at("role"), "moe_routed_expert");
    EXPECT_EQ(stages->tags.at("elements"), "256");
    EXPECT_EQ(stages->tags.at("precision"), "fp16");
    EXPECT_EQ(stages->tags.at("no_op"), "true");

    PerfStatsCollector::reset();
}

/**
 * @test FP16 transport threshold reports tiny allreduces as FP32 in the BOM
 */
TEST_F(Test__TPAllreduceStage, BillOfMaterialsHonorsFP16MinimumElementThreshold)
{
    ScopedEnv enable_perf_stats("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv fp16_min("LLAMINAR_ALLREDUCE_FP16_MIN_ELEMENTS", "1024");
    PerfStatsCollector::reset();

    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.tp_ctx = tp_ctx.get();
    params.tensor = test_tensor_.get();
    params.count = 256;
    params.stage_name = "layer0_moe_combined_allreduce";
    params.precision = "fp16";

    TPAllreduceStage stage(params);

    ASSERT_TRUE(stage.execute(ctx_.get()));

    const auto records = PerfStatsCollector::snapshot({"tp_allreduce_bom"});
    const PerfStatRecord *bytes = nullptr;
    for (const auto &record : records)
    {
        if (record.name == "bytes")
            bytes = &record;
    }

    ASSERT_NE(bytes, nullptr);
    EXPECT_DOUBLE_EQ(bytes->value, 256.0 * sizeof(float));
    EXPECT_EQ(bytes->tags.at("element_bytes"), std::to_string(sizeof(float)));
    EXPECT_EQ(bytes->tags.at("tensor_element_bytes"), std::to_string(sizeof(float)));
    EXPECT_EQ(bytes->tags.at("precision"), "fp16");
    EXPECT_EQ(bytes->tags.at("requested_transport_precision"), "fp16");
    EXPECT_EQ(bytes->tags.at("transport_precision"), "fp32");

    PerfStatsCollector::reset();
}

/**
 * @test Grouped rows cannot cross the FP16 threshold when one serial row does not.
 *
 * Qwen3.6 exposes this with a 5120-wide hidden state: serial decode reduces
 * 5120 elements, while a two-request grouped condition reduces 10240 elements.
 * Applying the 8192 cutoff to the aggregate silently changed the grouped path
 * to FP16 even though each row's serial witness used FP32.  The production
 * stage must make the choice from one logical row and publish that decision in
 * its bill of materials.
 */
TEST_F(Test__TPAllreduceStage,
       BillOfMaterialsFP16ThresholdIsInvariantToGroupedRowCount)
{
    ScopedEnv enable_perf_stats("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv fp16_min("LLAMINAR_ALLREDUCE_FP16_MIN_ELEMENTS", "8192");
    PerfStatsCollector::reset();

    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);
    auto grouped_tensor =
        std::make_unique<FP32Tensor>(std::vector<size_t>{2u, 5120u});

    TPAllreduceStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.tp_ctx = tp_ctx.get();
    params.tensor = grouped_tensor.get();
    params.count = grouped_tensor->numel();
    params.stage_name = "layer8_gdn_wo_allreduce";
    params.precision = "fp16";

    TPAllreduceStage stage(params);
    ASSERT_TRUE(stage.execute(ctx_.get()));

    const auto records = PerfStatsCollector::snapshot({"tp_allreduce_bom"});
    const PerfStatRecord *bytes = nullptr;
    for (const auto &record : records)
    {
        if (record.name == "bytes")
            bytes = &record;
    }

    ASSERT_NE(bytes, nullptr);
    EXPECT_EQ(bytes->tags.at("requested_transport_precision"), "fp16");
    EXPECT_EQ(bytes->tags.at("transport_precision"), "fp32");
    EXPECT_EQ(bytes->tags.at("logical_row_elements"), "5120");
    EXPECT_EQ(bytes->tags.at("precision_decision_elements"), "5120");
    EXPECT_EQ(bytes->tags.at("elements"), "10240");
    EXPECT_EQ(bytes->tags.at("element_bytes"), std::to_string(sizeof(float)));
    EXPECT_DOUBLE_EQ(bytes->value, 10240.0 * sizeof(float));

    PerfStatsCollector::reset();
}

/**
 * @test Explicit BF16 transport request on an FP32 tensor must price as submitted FP32.
 *
 * LocalTPContext converts FP32 sums only when FP16 transport is selected; an explicit
 * `"bf16"` override forwards FP32 to the collective backend (10,240 B for H = 2560,
 * not 5,120 B). Native BF16 tensors continue to price at 2 B/element, and GPU FP16
 * transport on FP32 tensors continues to price at 2 B/element.
 */
TEST_F(Test__TPAllreduceStage,
       BillOfMaterialsPricesExplicitBF16RequestOnFP32TensorAsSubmittedFP32)
{
    ScopedEnv enable_perf_stats("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv fp16_min("LLAMINAR_ALLREDUCE_FP16_MIN_ELEMENTS", "0");
    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    auto findBytes = []() -> const PerfStatRecord *
    {
        static std::vector<PerfStatRecord> snap;
        snap = PerfStatsCollector::snapshot({"tp_allreduce_bom"});
        for (const auto &record : snap)
        {
            if (record.name == "bytes")
                return &record;
        }
        return nullptr;
    };

    // 1. FP32 tensor (H = 2560) with explicit "bf16" request -> submitted as FP32 (10,240 B)
    {
        PerfStatsCollector::reset();
        auto fp32_hidden = std::make_unique<FP32Tensor>(std::vector<size_t>{1u, 2560u});
        TPAllreduceStage::Params params;
        params.device_id = DeviceId::cuda(0);
        params.tp_ctx = tp_ctx.get();
        params.tensor = fp32_hidden.get();
        params.count = 2560u;
        params.stage_name = "layer0_attn_out_allreduce";
        params.precision = "bf16";

        TPAllreduceStage stage(params);
        ASSERT_TRUE(stage.execute(ctx_.get()));
        const PerfStatRecord *bytes = findBytes();
        ASSERT_NE(bytes, nullptr);
        EXPECT_EQ(bytes->tags.at("requested_transport_precision"), "bf16");
        EXPECT_EQ(bytes->tags.at("transport_precision"), "fp32");
        EXPECT_EQ(bytes->tags.at("element_bytes"), std::to_string(sizeof(float)));
        EXPECT_DOUBLE_EQ(bytes->value, 2560.0 * sizeof(float));
    }

    // 2. Same FP32 tensor with explicit "fp16" request -> narrowed to FP16 (5,120 B)
    {
        PerfStatsCollector::reset();
        auto fp32_hidden = std::make_unique<FP32Tensor>(std::vector<size_t>{1u, 2560u});
        TPAllreduceStage::Params params;
        params.device_id = DeviceId::cuda(0);
        params.tp_ctx = tp_ctx.get();
        params.tensor = fp32_hidden.get();
        params.count = 2560u;
        params.stage_name = "layer0_attn_out_allreduce";
        params.precision = "fp16";

        TPAllreduceStage stage(params);
        ASSERT_TRUE(stage.execute(ctx_.get()));
        const PerfStatRecord *bytes = findBytes();
        ASSERT_NE(bytes, nullptr);
        EXPECT_EQ(bytes->tags.at("requested_transport_precision"), "fp16");
        EXPECT_EQ(bytes->tags.at("transport_precision"), "fp16");
        EXPECT_EQ(bytes->tags.at("element_bytes"), std::to_string(sizeof(uint16_t)));
        EXPECT_DOUBLE_EQ(bytes->value, 2560.0 * sizeof(uint16_t));
    }

    // 3. Native BF16 tensor (H = 2560) -> submitted as BF16 (5,120 B)
    {
        PerfStatsCollector::reset();
        auto bf16_hidden = std::make_unique<BF16Tensor>(std::vector<size_t>{1u, 2560u});
        TPAllreduceStage::Params params;
        params.device_id = DeviceId::cuda(0);
        params.tp_ctx = tp_ctx.get();
        params.tensor = bf16_hidden.get();
        params.count = 2560u;
        params.stage_name = "layer0_attn_out_allreduce";
        params.precision = "bf16";

        TPAllreduceStage stage(params);
        ASSERT_TRUE(stage.execute(ctx_.get()));
        const PerfStatRecord *bytes = findBytes();
        ASSERT_NE(bytes, nullptr);
        EXPECT_EQ(bytes->tags.at("requested_transport_precision"), "bf16");
        EXPECT_EQ(bytes->tags.at("transport_precision"), "bf16");
        EXPECT_EQ(bytes->tags.at("element_bytes"), std::to_string(sizeof(uint16_t)));
        EXPECT_DOUBLE_EQ(bytes->value, 2560.0 * sizeof(uint16_t));
    }

    PerfStatsCollector::reset();
}

/**
 * @test Graph construction records a static allreduce BOM descriptor
 */
TEST_F(Test__TPAllreduceStage, GraphConstructionRecordsBillOfMaterials)
{
    ScopedEnv enable_perf_stats("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto tp_ctx = createLocalTPContext({cuda0_}, {}, CollectiveBackendType::AUTO);

    TPAllreduceStage::Params params;
    params.tp_ctx = tp_ctx.get();
    params.tensor = test_tensor_.get();
    params.count = 128;
    params.stage_name = "layer0_moe_combined_allreduce";
    params.precision = "fp16";

    TPAllreduceStage stage(params);

    ASSERT_TRUE(stage.execute(nullptr));

    const auto records = PerfStatsCollector::snapshot({"tp_allreduce_bom"});
    const PerfStatRecord *bytes = nullptr;
    const PerfStatRecord *stages = nullptr;
    for (const auto &record : records)
    {
        if (record.name == "bytes")
            bytes = &record;
        else if (record.name == "stages")
            stages = &record;
    }

    ASSERT_NE(bytes, nullptr);
    EXPECT_DOUBLE_EQ(bytes->value, 128.0 * sizeof(float));
    EXPECT_EQ(bytes->tags.at("role"), "moe_combined");
    EXPECT_EQ(bytes->tags.at("stage"), "layer0_moe_combined_allreduce");
    EXPECT_EQ(bytes->tags.at("elements"), "128");
    EXPECT_EQ(bytes->tags.at("element_bytes"), std::to_string(sizeof(float)));
    EXPECT_EQ(bytes->tags.at("tensor_element_bytes"), std::to_string(sizeof(float)));
    EXPECT_EQ(bytes->tags.at("precision"), "fp16");
    EXPECT_EQ(bytes->tags.at("requested_transport_precision"), "fp16");
    EXPECT_EQ(bytes->tags.at("transport_precision"), "fp32");
    EXPECT_EQ(bytes->tags.at("no_op"), "true");
    EXPECT_EQ(bytes->tags.at("accounting"), "graph_template_or_eager_launch");
    EXPECT_EQ(
        bytes->tags.at("device_loop_multiplier"),
        "mtp.device_generation_terminal_transactions");

    ASSERT_NE(stages, nullptr);
    EXPECT_DOUBLE_EQ(stages->value, 1.0);
    EXPECT_EQ(stages->tags.at("role"), "moe_combined");
    EXPECT_EQ(stages->tags.at("elements"), "128");
    EXPECT_EQ(stages->tags.at("precision"), "fp16");

    PerfStatsCollector::reset();
}

/** @test A canonical single request lowers without changing native count or receipt ownership. */
TEST_F(Test__TPAllreduceStage, CanonicalSingleRequestLowersToExactLiveBank)
{
    std::int32_t count = 3;
    unsigned long long receipt = 0;
    TPAllreduceStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.tensor = test_tensor_.get();
    params.count = 4 * 128;
    params.sideband_device_index = 0;
    params.arithmetic_policy = TPAllreduceArithmeticPolicy::CanonicalRankOrder;
    params.request_rows = NativeAllreduceRequestRows(1, 4, 128, &count).withPayloadReceipt(&receipt);
    TPAllreduceStage stage(params);
    const auto &actual = stage.params();
    EXPECT_FALSE(actual.request_rows.has_value());
    ASSERT_TRUE(actual.live_rows.has_value());
    EXPECT_EQ(actual.arithmetic_policy, TPAllreduceArithmeticPolicy::CanonicalRankOrder);
    EXPECT_EQ(actual.live_rows->rows().countOwner(), &count);
    EXPECT_EQ(actual.live_rows->rows().capacity(), 4);
    EXPECT_EQ(actual.live_rows->elementsPerRow(), 128u);
    EXPECT_EQ(actual.live_rows->bankElements(), params.count);
    EXPECT_EQ(actual.live_rows->payloadReceipt(), &receipt);
    EXPECT_TRUE(params.request_rows.has_value()) << "Construction must not mutate the caller's declaration";
}

/** @test Unsupported banks and malformed row/participant declarations reject before execution. */
TEST_F(Test__TPAllreduceStage, CanonicalSingleRequestRejectsInvalidDeclarations)
{
    std::int32_t counts[2] = {1, 2};
    TPAllreduceStage::Params valid;
    valid.device_id = DeviceId::rocm(0);
    valid.tensor = test_tensor_.get();
    valid.count = 4 * 128;
    valid.sideband_device_index = 0;
    valid.arithmetic_policy = TPAllreduceArithmeticPolicy::CanonicalRankOrder;
    valid.request_rows = NativeAllreduceRequestRows(1, 4, 128, counts);
    auto invalid = valid;
    invalid.request_rows = NativeAllreduceRequestRows(2, 2, 128, counts);
    EXPECT_THROW({ TPAllreduceStage stage(invalid); }, std::invalid_argument);
    invalid = valid;
    invalid.count = 0;
    EXPECT_THROW({ TPAllreduceStage stage(invalid); }, std::invalid_argument);
    invalid = valid;
    invalid.count -= 1;
    EXPECT_THROW({ TPAllreduceStage stage(invalid); }, std::invalid_argument);
    invalid = valid;
    invalid.device_id = DeviceId::cpu();
    EXPECT_THROW({ TPAllreduceStage stage(invalid); }, std::invalid_argument);
    invalid = valid;
    invalid.sideband_device_index = -1;
    EXPECT_THROW({ TPAllreduceStage stage(invalid); }, std::invalid_argument);
    invalid = valid;
    invalid.live_rows = valid.request_rows->requestRows(0);
    EXPECT_THROW({ TPAllreduceStage stage(invalid); }, std::invalid_argument);
    invalid = valid;
    invalid.sideband_workspace_bindings.resize(1);
    EXPECT_THROW({ TPAllreduceStage stage(invalid); }, std::invalid_argument);
}

/** @test Rebinding shares constructor normalization and commits no partial state on failure. */
TEST_F(Test__TPAllreduceStage, CanonicalSingleRequestRebindNormalizesAndRejectsTransactionally)
{
    std::int32_t counts[2] = {4, 2};
    unsigned long long receipts[2] = {};
    TPAllreduceStage::Params initial;
    initial.device_id = DeviceId::rocm(0);
    initial.tensor = test_tensor_.get();
    initial.count = 4 * 128;
    initial.sideband_device_index = 0;
    initial.arithmetic_policy = TPAllreduceArithmeticPolicy::CanonicalRankOrder;
    initial.request_rows = NativeAllreduceRequestRows(1, 4, 128, counts).withPayloadReceipt(receipts);
    TPAllreduceStage stage(initial);
    auto replacement = initial;
    replacement.stage_name = "rebound";
    replacement.count = 3 * 128;
    replacement.request_rows = NativeAllreduceRequestRows(1, 3, 128, counts + 1).withPayloadReceipt(receipts + 1);
    stage.setParams(replacement);
    const auto verify = [&] {
        const auto &actual = stage.params();
        EXPECT_FALSE(actual.request_rows.has_value());
        ASSERT_TRUE(actual.live_rows.has_value());
        EXPECT_EQ(actual.live_rows->rows().countOwner(), counts + 1);
        EXPECT_EQ(actual.live_rows->rows().capacity(), 3);
        EXPECT_EQ(actual.live_rows->elementsPerRow(), 128u);
        EXPECT_EQ(actual.live_rows->bankElements(), 3u * 128);
        EXPECT_EQ(actual.live_rows->payloadReceipt(), receipts + 1);
        EXPECT_EQ(actual.tensor, test_tensor_.get());
        EXPECT_EQ(actual.count, 3u * 128);
        EXPECT_EQ(actual.stage_name, "rebound");
        EXPECT_EQ(actual.arithmetic_policy, TPAllreduceArithmeticPolicy::CanonicalRankOrder);
    };
    verify();
    auto invalid = replacement;
    invalid.stage_name = "must_not_commit";
    invalid.request_rows = NativeAllreduceRequestRows(2, 3, 64, counts);
    EXPECT_THROW(stage.setParams(invalid), std::invalid_argument);
    verify();
    invalid = replacement;
    invalid.stage_name = "bad_count_must_not_commit";
    --invalid.count;
    EXPECT_THROW(stage.setParams(invalid), std::invalid_argument);
    verify();
    EXPECT_TRUE(replacement.request_rows.has_value());
}

/** @test Cross-node GLOBAL CPU TP forwards FP16/BF16/FP32 wire precision on both normal and retained-team paths. */
TEST_F(Test__TPAllreduceStage, GlobalCPUTPUsesFP16AndBF16WirePrecisionAndReportsHalfBytesInBOM)
{
    class MockGlobalCPUTPContext final : public ITPContext
    {
    public:
        int degree() const override { return 4; }
        int myIndex() const override { return 0; }
        TPScope scope() const override { return TPScope::GLOBAL; }
        CollectiveBackendType backend() const override { return CollectiveBackendType::UPI; }
        bool allreduce(TensorBase *) override { last_precision = "fp32_legacy"; return true; }
        bool allreduce(TensorBase *, const std::string &, size_t) override { last_precision = "fp32_legacy"; return true; }
        bool allreduceFloats(float *, size_t) override { last_fast_precision = "fp32_legacy"; return true; }
        bool allreduceWithPrecision(TensorBase *, const std::string &, size_t, const std::string &precision) override
        {
            last_precision = precision;
            return true;
        }
        bool allreduceFloatsWithPrecision(float *, size_t, const std::string &precision) override
        {
            last_fast_precision = precision;
            return true;
        }
        bool broadcast(TensorBase *, int) override { return true; }
        bool allgather(const TensorBase *, TensorBase *) override { return true; }

        std::string last_precision;
        std::string last_fast_precision;
    };

    ScopedEnv enable_perf_stats("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv fp16_min("LLAMINAR_ALLREDUCE_FP16_MIN_ELEMENTS", "0");
    MockGlobalCPUTPContext global_ctx;
    auto hidden = std::make_unique<FP32Tensor>(std::vector<size_t>{4u, 256u});

    for (const auto &[req, expected_bytes] : std::vector<std::pair<std::string, size_t>>{
             {"fp16", sizeof(uint16_t)}, {"bf16", sizeof(uint16_t)}, {"fp32", sizeof(float)}})
    {
        PerfStatsCollector::reset();
        global_ctx.last_precision.clear();
        global_ctx.last_fast_precision.clear();

        TPAllreduceStage::Params params;
        params.device_id = DeviceId::cpu();
        params.tp_ctx = &global_ctx;
        params.tensor = hidden.get();
        params.count = hidden->numel();
        params.stage_name = "layer0_attn_out_allreduce";
        params.precision = req;

        TPAllreduceStage stage(params);
        ASSERT_TRUE(stage.execute(ctx_.get()));
        EXPECT_EQ(global_ctx.last_precision, req);

        const auto records = PerfStatsCollector::snapshot({"tp_allreduce_bom"});
        const PerfStatRecord *bytes = nullptr;
        for (const auto &record : records)
            if (record.name == "bytes") bytes = &record;
        ASSERT_NE(bytes, nullptr);
        EXPECT_EQ(bytes->tags.at("scope"), "global");
        EXPECT_EQ(bytes->tags.at("transport_precision"), req);
        EXPECT_EQ(bytes->tags.at("element_bytes"), std::to_string(expected_bytes));
        EXPECT_DOUBLE_EQ(bytes->value, static_cast<double>(hidden->numel() * expected_bytes));

        // Retained-team fast path (when BOM disabled) must forward the exact same cached wire precision.
        ScopedEnv disable_perf_stats("LLAMINAR_PERF_STATS_JSON", "0");
        PerfStatsCollector::reset();
        stage.prepareForRetainedTeam(ctx_.get());
        ASSERT_TRUE(stage.execute(ctx_.get()));
        EXPECT_EQ(global_ctx.last_fast_precision, req);
    }

    PerfStatsCollector::reset();
}

