/**
 * @file Test__NativeQ8SerialGeometry.cpp
 * @brief Captured full-output and partial-plane proof for fixed-arithmetic Q8 geometry.
 *
 * Real production preparation supplies each native-Q8 descriptor. The existing
 * serial entrypoint then consumes exactly represented Q8 activations and its
 * ordinary generated arithmetic policy. Only independent column ownership is
 * changed. Every captured replay poisons all live partial/output bytes first;
 * full-buffer comparison and untouched guards expose missing writes, CPT tails
 * and K640's six empty partition planes. Resources and captured native symbols
 * are authenticated independently of the host construction receipt. No timing
 * result or installed dispatch winner is produced by this focused regression.
 */
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/rocm/HIPGraphCapture.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "kernels/common/ProjectionRowWork.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedSerialGeometry.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "execution/compute_stages/stages/LMHeadStage.h"
#include "execution/compute_stages/stages/ShardLocalArgmaxStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "tensors/TensorClasses.h"
#include "transfer/TransferEngine.h"
#include "utils/GpuPreparedGemmHarness.h"
#include "utils/PerfStatsCollector.h"
#include "utils/TestTensorFactory.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

/** @brief Existing source-aware production serial entrypoint; no test implementation. */
extern "C" bool rocmGemv_native_quantised_fp32_with_policy(
    const int8_t *, const uint8_t *,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float *, const float *, float *, int, int, uint8_t, uint8_t, int, void *, const float *);
/** @brief Existing thread-local arithmetic-width lifecycle, separate from physical N. */
extern "C" void rocmGemv_native_quantised_set_serial_partition_n(int);
/** @brief Read the prior arithmetic-width binding for exact scope restoration. */
extern "C" int rocmGemv_native_quantised_get_serial_partition_n();
extern "C" void rocmGemv_native_quantised_set_tuning_overrides(int kb, int target_waves_per_cu);
extern "C" void rocmGemv_native_quantised_reset_tuning_overrides();

namespace llaminar2::test
{
namespace
{
using namespace llaminar2::rocm;
constexpr std::uint32_t kGuardBits = 0x7fc12345u;
constexpr int kGuardElements = 16;

/**
 * @brief Fail a fixture prerequisite before any later output can masquerade as a pass.
 * @param success Required operation result.
 * @param operation Stable diagnostic context.
 * @throws std::runtime_error when the operation failed.
 */
void require(bool success, const char *operation)
{
    if (!success) throw std::runtime_error(operation);
}

/**
 * @brief Prove a rejected public call recorded no native node of any kind.
 * @param graph Completed capture of only the rejected operation.
 * @throws std::runtime_error if native graph enumeration fails or finds work.
 */
void requireNoCapturedWork(const HIPGraphCapture &graph)
{
    std::size_t count = 1;
    require(hipGraphGetNodes(graph.graph(), nullptr, &count) == hipSuccess,
        "native-Q8 rejected-call native graph enumeration failed");
    require(count == 0 && graph.nodeCount() == 0,
        "native-Q8 rejected public call enqueued work");
}

/** @brief Restore the arithmetic-only N binding even if construction fails. */
class ArithmeticWidthScope final
{
public:
    /** @brief Set an intentionally different policy N without changing physical storage. */
    explicit ArithmeticWidthScope(int n) : previous_(rocmGemv_native_quantised_get_serial_partition_n())
    { rocmGemv_native_quantised_set_serial_partition_n(n); }
    /** @brief Restore the exact prior thread-local arithmetic binding. */
    ~ArithmeticWidthScope() { rocmGemv_native_quantised_set_serial_partition_n(previous_); }
    ArithmeticWidthScope(const ArithmeticWidthScope &) = delete;
    ArithmeticWidthScope &operator=(const ArithmeticWidthScope &) = delete;
private:
    int previous_;
};

/** @brief Retain fixture device work until graph/storage owners can retire safely. */
struct ObservationJoin
{
    IBackend *backend;
    DeviceId device;
    void *stream;
    /** @brief Join only at fixture teardown, never in captured execution. */
    ~ObservationJoin() { (void)backend->synchronizeStream(stream, device.ordinal); }
};

/** @brief Entire live output/partial bytes plus both allocation guards. */
struct Snapshot
{
    NativeQ8SerialLaunch launch;
    std::vector<std::uint32_t> output;
    std::vector<std::uint32_t> partials;
};

/**
 * @brief Compare a construction receipt with independent native graph inspection.
 * @param graph Completed native capture, inspected outside recording/timing.
 * @param receipt Actual typed launch observation from the same construction thread.
 * @param only_native Whether capture deliberately contains no activation preparation.
 * @throws std::runtime_error for a missing or mismatched symbol/grid/block/resource.
 */
void authenticateGraph(const HIPGraphCapture &graph, const NativeQ8SerialLaunch &receipt,
    bool only_native = true)
{
    std::vector<GPUGraphKernelNodeInfo> nodes;
    std::string error;
    require(graph.inspectKernelNodes(nodes, &error), "native-Q8 graph inspection failed");
    if (only_native)
        require(nodes.size() == (receipt.reducer.function ? 2u : 1u), "native-Q8 capture lost a kernel");
    for (const auto *launch : {&receipt.producer, &receipt.reducer})
    {
        if (!launch->function) continue;
        const auto match = std::find_if(nodes.begin(), nodes.end(), [&](const auto &node)
        { return node.function_identity == reinterpret_cast<std::uintptr_t>(launch->function); });
        require(match != nodes.end(), "native-Q8 captured symbol differs from launch receipt");
        require(match->valid() && match->local_memory_bytes_per_thread == 0 &&
            match->grid_x == static_cast<std::uint32_t>(launch->grid_x) &&
            match->grid_y == static_cast<std::uint32_t>(launch->grid_y) &&
            match->grid_z == static_cast<std::uint32_t>(launch->grid_z) &&
            match->block_x == static_cast<std::uint32_t>(launch->block_x) &&
            match->block_y == static_cast<std::uint32_t>(launch->block_y) &&
            match->block_z == static_cast<std::uint32_t>(launch->block_z),
            "native-Q8 captured geometry/resources differ from receipt");
    }
}

/**
 * @brief Prove the canonical public prepared call accepts scoped geometry/default flags.
 * @param device Actual device owning source weights and workspace.
 * @param stream Exact producer stream retained until fixture retirement.
 * @param admission Already authenticated nonbaseline geometry.
 * @throws std::runtime_error for preparation/capture/complete-byte failures.
 */
void provePreparedDefault(DeviceId device, void *stream,
    const NativeQ8SerialGeometryAdmission &admission)
{
    constexpr int n = 129, k = 640;
    auto *backend = getBackendFor(device);
    auto source = TestTensorFactory::createQ8_0Random({n, k}, 8282);
    auto prepared = makeGpuPreparedGemm(source.get(), device, "native_q8.serial_geometry.public_default");
    auto *kernel = dynamic_cast<ROCmQuantisedGemmKernel *>(prepared.kernel);
    require(kernel != nullptr, "native-Q8 public fixture needs the real prepared ROCm kernel");
    const auto requirements = kernel->getWorkspaceRequirements(1, n, k);
    DeviceWorkspaceManager workspace(device, requirements.total_bytes_with_alignment());
    require(workspace.allocate(requirements), "native-Q8 public workspace admission");
    auto input = TestTensorFactory::createFP32Random({1, k}, -0.25f, 0.25f, 82);
    auto output = TestTensorFactory::createFP32({1, n});
    TransferEngine::prepareDeviceInput(input.get(), device, stream);
    TransferEngine::requireDeviceInput(input.get(), device, stream);
    TransferEngine::prepareDeviceInput(output.get(), device, stream);
    TransferEngine::requireDeviceInput(output.get(), device, stream);
    kernel->setGPUStream(stream);
    kernel->bindWorkspace(&workspace);
    /** Join before borrowed workspace/tensors retire, including exception paths. */
    struct Binding
    {
        ROCmQuantisedGemmKernel *kernel;
        IBackend *backend;
        DeviceId device;
        void *stream;
        ~Binding()
        {
            (void)backend->synchronizeStream(stream, device.ordinal);
            kernel->unbindWorkspace();
            kernel->clearGPUStreamBinding();
        }
    } binding{kernel, backend, device, stream};
    // Both public overloads default transpose_B=true; the implementation
    // ignores that historical flag. A geometry scope must preserve that ABI.
    require(kernel->multiply_tensor(input.get(), output.get(), 1, n, k), "native-Q8 public unscoped primer");
    std::vector<std::uint32_t> baseline(n), candidate(n);
    require(backend->deviceToHost(baseline.data(), output->gpu_data_ptr(), n * sizeof(float),
        device.ordinal, stream) && backend->synchronizeStream(stream, device.ordinal),
        "native-Q8 public baseline observation");
    HIPGraphCapture graph(static_cast<hipStream_t>(stream), device.ordinal);
    NativeQ8SerialLaunch receipt;
    {
        ScopedNativeQ8SerialGeometry scope(admission);
        for (const auto [rows, alpha] : std::array{std::pair{2, 1.0f}, std::pair{1, 2.0f}})
        {
            // Seed a real successful receipt before EACH rejection. The
            // rejected transaction must clear it and record zero native nodes.
            require(kernel->multiply_tensor(input.get(), output.get(), 1, n, k) &&
                backend->synchronizeStream(stream, device.ordinal), "native-Q8 public rejection primer");
            require(lastNativeQ8SerialLaunch().has_value(), "native-Q8 rejection primer omitted receipt");
            HIPGraphCapture rejected_graph(static_cast<hipStream_t>(stream), device.ordinal);
            ScopedBackendGraphCapture rejected_capture(rejected_graph,
                "native-Q8 incompatible public call records no work");
            require(rejected_capture.begin(), "native-Q8 rejected-call capture begin");
            EXPECT_THROW((void)kernel->multiply_tensor(input.get(), output.get(), rows, n, k, true, alpha),
                std::logic_error);
            EXPECT_FALSE(lastNativeQ8SerialLaunch().has_value());
            rejected_capture.finish();
            requireNoCapturedWork(rejected_graph);
        }
        for (void *bad_stream : {static_cast<void *>(hipStreamLegacy),
                 static_cast<void *>(hipStreamPerThread)})
        {
            require(kernel->multiply_tensor(input.get(), output.get(), 1, n, k) &&
                backend->synchronizeStream(stream, device.ordinal), "native-Q8 public bad-stream rejection primer");
            require(lastNativeQ8SerialLaunch().has_value(), "native-Q8 bad-stream primer omitted receipt");
            kernel->setGPUStream(bad_stream);
            HIPGraphCapture rejected_graph(static_cast<hipStream_t>(stream), device.ordinal);
            ScopedBackendGraphCapture rejected_capture(rejected_graph,
                "native-Q8 default stream rejection precedes activation quantization");
            require(rejected_capture.begin(), "native-Q8 bad-stream rejection capture begin");
            EXPECT_THROW((void)kernel->multiply_tensor(input.get(), output.get(), 1, n, k), std::logic_error);
            EXPECT_FALSE(lastNativeQ8SerialLaunch().has_value());
            rejected_capture.finish();
            requireNoCapturedWork(rejected_graph);
            kernel->setGPUStream(stream);
        }
        ScopedBackendGraphCapture capture(graph, "native-Q8 canonical prepared M1 geometry");
        require(capture.begin(), "native-Q8 public capture begin");
        require(hipMemsetAsync(output->gpu_data_ptr(), 0xff, n * sizeof(float),
            static_cast<hipStream_t>(stream)) == hipSuccess, "native-Q8 public captured output poison");
        const bool enqueued = kernel->multiply_tensor(input.get(), output.get(), 1, n, k);
        capture.finish();
        require(enqueued, "native-Q8 public scoped default-flag capture");
        const auto observed = lastNativeQ8SerialLaunch();
        require(observed.has_value(), "native-Q8 public scoped call omitted receipt");
        receipt = *observed;
    }
    authenticateGraph(graph, receipt, false);
    require(graph.instantiate() && graph.launch(), "native-Q8 public replay after scope exit");
    require(backend->deviceToHost(candidate.data(), output->gpu_data_ptr(), n * sizeof(float),
        device.ordinal, stream) && backend->synchronizeStream(stream, device.ordinal),
        "native-Q8 public full-buffer observation");
    EXPECT_EQ(candidate, baseline);
    EXPECT_EQ(receipt.geometry, admission.geometry());
}

/**
 * @brief Prove one physical N/K using unchanged prepared native-Q8 bytes.
 * @param device Exact ROCm endpoint executing this fixture.
 * @param stream Exact non-null endpoint stream retained through graph retirement.
 * @param n Physical output columns, including deliberately odd CPT tails.
 * @param k Full reduction width; 640 exercises empty KB16 planes.
 * @param admissions Pre-capture native resource proofs for all five geometries.
 * @throws std::runtime_error for setup/capture/publication failures.
 */
void proveShape(DeviceId device, void *stream, int n, int k,
    const std::array<NativeQ8SerialGeometryAdmission, 5> &admissions)
{
    auto *backend = getBackendFor(device);
    require(backend && stream, "native-Q8 fixture requires an explicit-stream ROCm endpoint");
    auto source = TestTensorFactory::createQ8_0Random({std::size_t(n), std::size_t(k)}, 821u + n + k);
    auto prepared = makeGpuPreparedGemm(source.get(), device,
        "native_q8.serial_geometry." + std::to_string(n) + "." + std::to_string(k));
    DeviceNativeQuantisedMatrixDesc descriptor;
    require(prepared.kernel && prepared.kernel->exportNativeQuantisedMatrixDesc(descriptor) &&
        descriptor.valid() && descriptor.codebook_id == 19 && descriptor.n == n && descriptor.k == k,
        "native-Q8 fixture did not prepare the actual native19 descriptor");

    const int kb = MoEProjectionNumericalContract::orderedKPartitionsForWidth(k);
    const std::size_t partial_live = kb > 1 ? std::size_t(kb) * n : 0u;
    const auto floating = [&](std::size_t elements)
    {
        auto value = TestTensorFactory::createFP32({elements});
        std::fill_n(value->mutable_data(), elements, std::bit_cast<float>(kGuardBits));
        TransferEngine::prepareDeviceInput(value.get(), device, stream);
        TransferEngine::requireDeviceInput(value.get(), device, stream);
        return value;
    };
    std::vector<int8_t> activation_bytes(k);
    for (int index = 0; index < k; ++index)
        activation_bytes[index] = static_cast<int8_t>((index * 37 + 11) % 255 - 127);
    auto activations = std::make_unique<INT8Tensor>(std::vector<std::size_t>{std::size_t(k)},
        activation_bytes, 1.0f);
    TransferEngine::prepareDeviceInput(activations.get(), device, stream);
    TransferEngine::requireDeviceInput(activations.get(), device, stream);
    auto scales = floating(k / 32);
    std::vector<float> scale_values(k / 32);
    for (std::size_t index = 0; index < scale_values.size(); ++index)
        scale_values[index] = (index & 1u) ? 0.03125f : 0.0625f;
    require(backend->hostToDevice(scales->gpu_data_ptr(), scale_values.data(),
        scale_values.size() * sizeof(float), device.ordinal, stream), "native-Q8 activation-scale upload");
    auto output = floating(std::size_t(n) + kGuardElements);
    auto partials = floating(partial_live + kGuardElements);
    ObservationJoin shape_join{backend, device, stream};
    // No source topology change: the arithmetic selector sees a synthetic
    // original width, while every actual symbol/grid/stride retains physical n.
    ArithmeticWidthScope policy_n(4096);

    const auto captureAndObserve = [&](const NativeQ8SerialGeometryAdmission *admission) -> Snapshot
    {
        std::optional<ScopedNativeQ8SerialGeometry> geometry_scope;
        if (admission) geometry_scope.emplace(*admission);
        clearNativeQ8SerialLaunch();
        HIPGraphCapture graph(static_cast<hipStream_t>(stream), device.ordinal);
        ScopedBackendGraphCapture capture(graph, "native-Q8 fixed-arithmetic geometry regression");
        require(capture.begin(), "native-Q8 capture begin");
        // Poison live storage on EVERY replay. Guards outside those exact
        // extents keep their distinct payload and must never be overwritten.
        require(hipMemsetAsync(output->gpu_data_ptr(), 0xff, std::size_t(n) * sizeof(float),
            static_cast<hipStream_t>(stream)) == hipSuccess, "native-Q8 captured output poison");
        if (partial_live)
            require(hipMemsetAsync(partials->gpu_data_ptr(), 0xff, partial_live * sizeof(float),
                static_cast<hipStream_t>(stream)) == hipSuccess, "native-Q8 captured partial poison");
        const bool enqueued = rocmGemv_native_quantised_fp32_with_policy(
            static_cast<const int8_t *>(activations->gpu_data_ptr()), descriptor.payload, ::llaminar2::native_quantised_scale::metadataPlanes(descriptor),
            static_cast<float *>(output->gpu_data_ptr()), nullptr,
            static_cast<float *>(partials->gpu_data_ptr()), n, k, descriptor.codebook_id,
            descriptor.arithmeticPolicyCodebookId(), device.ordinal, stream,
            static_cast<const float *>(scales->gpu_data_ptr()));
        capture.finish();
        require(enqueued, "native-Q8 captured production launch");
        const auto receipt = lastNativeQ8SerialLaunch();
        require(receipt.has_value(), "native-Q8 capture did not publish an actual launch receipt");
        geometry_scope.reset();
        authenticateGraph(graph, *receipt);
        require(graph.instantiate(), "native-Q8 graph instantiate");
        Snapshot observed{*receipt, std::vector<std::uint32_t>(n + kGuardElements),
            std::vector<std::uint32_t>(partial_live + kGuardElements)};
        std::vector<std::uint32_t> first_output, first_partials;
        for (int replay = 0; replay < 3; ++replay)
        {
            require(graph.launch(), "native-Q8 retained graph replay");
            require(backend->synchronizeStream(stream, device.ordinal), "native-Q8 fixture observation join");
            require(backend->deviceToHost(observed.output.data(), output->gpu_data_ptr(),
                observed.output.size() * sizeof(float), device.ordinal, stream) &&
                backend->deviceToHost(observed.partials.data(), partials->gpu_data_ptr(),
                observed.partials.size() * sizeof(float), device.ordinal, stream) &&
                backend->synchronizeStream(stream, device.ordinal), "native-Q8 full-buffer observation");
            if (replay == 0)
            {
                first_output = observed.output;
                first_partials = observed.partials;
            }
            else require(observed.output == first_output && observed.partials == first_partials,
                "native-Q8 retained replay changed output/partial bytes");
            for (int column = 0; column < n; ++column)
                require(std::isfinite(std::bit_cast<float>(observed.output[column])), "native-Q8 output poison survived");
            for (std::size_t index = 0; index < partial_live; ++index)
                require(std::isfinite(std::bit_cast<float>(observed.partials[index])), "native-Q8 partial poison survived");
            for (std::size_t index = n; index < observed.output.size(); ++index)
                require(observed.output[index] == kGuardBits, "native-Q8 output guard overwritten");
            for (std::size_t index = partial_live; index < observed.partials.size(); ++index)
                require(observed.partials[index] == kGuardBits, "native-Q8 partial guard overwritten");
        }
        return observed;
    };

    const Snapshot baseline = captureAndObserve(nullptr);
    ASSERT_EQ(baseline.launch.geometry, NativeQ8SerialGeometry::TN128CPT1);
    for (const auto &admission : admissions)
    {
        const auto candidate = captureAndObserve(&admission);
        const auto spec = nativeQ8SerialGeometrySpec(admission.geometry());
        EXPECT_EQ(candidate.output, baseline.output);
        EXPECT_EQ(candidate.partials, baseline.partials);
        EXPECT_EQ(candidate.launch.geometry, admission.geometry());
        EXPECT_EQ(candidate.launch.physical_n, n);
        EXPECT_EQ(candidate.launch.arithmetic_policy_n, 4096);
        EXPECT_EQ(candidate.launch.k_partitions, kb);
        EXPECT_EQ(candidate.launch.blocks_per_partition, (k / 32 + kb - 1) / kb);
        EXPECT_EQ(candidate.launch.partial_elements, partial_live);
        EXPECT_EQ(candidate.launch.stream, stream);
        EXPECT_EQ(candidate.launch.producer.function, admission.producerResources().function);
        EXPECT_EQ(candidate.launch.producer.grid_x, (n + spec.tile_columns - 1) / spec.tile_columns);
        EXPECT_EQ(candidate.launch.producer.grid_y, kb);
        EXPECT_EQ(candidate.launch.producer.block_x, spec.block_threads);
        if (kb > 1)
            EXPECT_EQ(candidate.launch.reducer.function, admission.reducerResources().function);
        else EXPECT_EQ(candidate.launch.reducer.function, nullptr);
        if (k == 640)
        {
            ASSERT_EQ(candidate.launch.k_partitions, 16);
            ASSERT_EQ(candidate.launch.blocks_per_partition, 2);
            ASSERT_EQ(candidate.launch.nonempty_partitions, 10);
            for (std::size_t index = std::size_t(10) * n; index < partial_live; ++index)
                EXPECT_EQ(candidate.partials[index], 0u) << "Empty planes must publish positive zero";
        }
    }
}
} // namespace

/** @test Real captured Q8 symbols preserve full outputs and all partial planes. */
TEST(NativeQ8SerialGeometry, CapturedTailsAndEmptyPartitionsAreByteExact)
{
    GPUDeviceContextPool::instance().getAMDContext(0).submitAndWait([]
    {
        const auto device = DeviceId::rocm(0);
        auto &context = GPUDeviceContextPool::instance().getContext(device);
        void *stream = context.defaultStream();
        auto *backend = getBackendFor(device);
        ASSERT_NE(backend, nullptr);
        ASSERT_NE(stream, nullptr);
        ObservationJoin join{backend, device, stream};
        const std::array admissions{
            admitNativeQ8SerialGeometry(NativeQ8SerialGeometry::TN64CPT1, 0),
            admitNativeQ8SerialGeometry(NativeQ8SerialGeometry::TN128CPT1, 0),
            admitNativeQ8SerialGeometry(NativeQ8SerialGeometry::TN256CPT1, 0),
            admitNativeQ8SerialGeometry(NativeQ8SerialGeometry::TN128CPT2, 0),
            admitNativeQ8SerialGeometry(NativeQ8SerialGeometry::TN256CPT2, 0)};
        EXPECT_THROW((void)admitNativeQ8SerialGeometry(static_cast<NativeQ8SerialGeometry>(255), 0),
            std::invalid_argument);
        ASSERT_FALSE(currentNativeQ8SerialGeometry().has_value());
        {
            ScopedNativeQ8SerialGeometry outer(admissions[0]);
            EXPECT_EQ(currentNativeQ8SerialGeometry(), admissions[0].geometry());
            {
                ScopedNativeQ8SerialGeometry inner(admissions[4]);
                EXPECT_EQ(currentNativeQ8SerialGeometry(), admissions[4].geometry());
            }
            EXPECT_EQ(currentNativeQ8SerialGeometry(), admissions[0].geometry());
            bool child_started_unscoped = false;
            bool child_restored = false;
            std::thread child([&]
            {
                child_started_unscoped = !currentNativeQ8SerialGeometry();
                { ScopedNativeQ8SerialGeometry local(admissions[2]); }
                child_restored = !currentNativeQ8SerialGeometry();
            });
            child.join();
            EXPECT_TRUE(child_started_unscoped);
            EXPECT_TRUE(child_restored);
            EXPECT_EQ(currentNativeQ8SerialGeometry(), admissions[0].geometry());
        }
        EXPECT_FALSE(currentNativeQ8SerialGeometry().has_value());
        {
            ScopedNativeQ8SerialGeometry scope(admissions[0]);
            EXPECT_THROW((void)rocmGemv_native_quantised_fp32_with_policy(
                nullptr, nullptr, ::llaminar2::rocm_native_metadata::perBlockMetadataPlanes(nullptr, nullptr, nullptr), nullptr, nullptr, nullptr,
                1, 640, 5, 5, 0, stream, nullptr), std::logic_error);
            EXPECT_FALSE(lastNativeQ8SerialLaunch().has_value());
            EXPECT_THROW((void)rocmGemv_native_quantised_fp32_with_policy(
                nullptr, nullptr, ::llaminar2::rocm_native_metadata::perBlockMetadataPlanes(nullptr, nullptr, nullptr), nullptr, nullptr, nullptr,
                1, 640, 19, 19, 1, stream, nullptr), std::logic_error);
            EXPECT_FALSE(lastNativeQ8SerialLaunch().has_value());
            EXPECT_THROW(validateNativeQ8SerialScopeBinding(1, stream), std::logic_error);
            for (void *bad_stream : {static_cast<void *>(nullptr),
                     static_cast<void *>(hipStreamLegacy), static_cast<void *>(hipStreamPerThread)})
            {
                EXPECT_THROW((void)rocmGemv_native_quantised_fp32_with_policy(
                    nullptr, nullptr, ::llaminar2::rocm_native_metadata::perBlockMetadataPlanes(nullptr, nullptr, nullptr), nullptr, nullptr, nullptr,
                    1, 640, 19, 19, 0, bad_stream, nullptr), std::logic_error);
                EXPECT_FALSE(lastNativeQ8SerialLaunch().has_value());
            }
        }
        {
            HIPGraphCapture graph(static_cast<hipStream_t>(stream), 0);
            ScopedBackendGraphCapture capture(graph, "native-Q8 rejects capture-time admission");
            ASSERT_TRUE(capture.begin());
            EXPECT_THROW((void)admitNativeQ8SerialGeometry(NativeQ8SerialGeometry::TN64CPT1, 0),
                std::logic_error);
            EXPECT_THROW((void)ScopedNativeQ8SerialGeometry(admissions[0]), std::logic_error);
            capture.finish();
        }
        ASSERT_NO_FATAL_FAILURE(provePreparedDefault(device, stream, admissions[4]));
        for (const int k : {32, 160, 640, 2560})
            for (const int n : {1, 63, 65, 127, 129, 160, 257})
            {
                SCOPED_TRACE(::testing::Message() << "N=" << n << " K=" << k);
                ASSERT_NO_FATAL_FAILURE(proveShape(device, stream, n, k, admissions));
            }
    });
}

/** @test Persistent wide-N Q8_0 slab GEMV matches canonical serial TN128/CPT1 bit-for-bit across odd N, tails, row_scale, and kb=1..16. */
TEST(NativeQ8SerialGeometry, WideSlabCapturedReplayMatchesSerialAcrossPartitionsAndOddN)
{
    GPUDeviceContextPool::instance().getAMDContext(0).submitAndWait([]
    {
        const auto device = DeviceId::rocm(0);
        auto &context = GPUDeviceContextPool::instance().getContext(device);
        void *stream = context.defaultStream();
        auto *backend = getBackendFor(device);
        ASSERT_NE(backend, nullptr);
        ASSERT_NE(stream, nullptr);
        ObservationJoin join{backend, device, stream};

        const auto &hw = rocmHardwareMetadata().at(device.ordinal);
        const int cu_count = hw.compute_units;
        ASSERT_GT(cu_count, 0);
        const int min_slab_n = cu_count * 16 * 32;
        const auto tn128 = admitNativeQ8SerialGeometry(NativeQ8SerialGeometry::TN128CPT1, device.ordinal);

        struct TuningOverrideReset {
            ~TuningOverrideReset() { rocmGemv_native_quantised_reset_tuning_overrides(); }
        } reset_guard;

        auto proveWide = [&](int n, int k, bool use_block_scales, int forced_kb)
        {
            SCOPED_TRACE(::testing::Message()
                         << "N=" << n << " K=" << k
                         << " block_scales=" << use_block_scales
                         << " forced_kb=" << forced_kb);
            auto source = TestTensorFactory::createQ8_0Random({std::size_t(n), std::size_t(k)}, 991u + n + k);
            auto prepared = makeGpuPreparedGemm(source.get(), device,
                "native_q8.wide_slab." + std::to_string(n) + "." + std::to_string(k));
            DeviceNativeQuantisedMatrixDesc descriptor;
            require(prepared.kernel && prepared.kernel->exportNativeQuantisedMatrixDesc(descriptor) &&
                descriptor.valid() && descriptor.codebook_id == 19 && descriptor.n == n && descriptor.k == k,
                "wide-slab fixture requires native Q8_0 descriptor");

            std::vector<int8_t> act_bytes(k);
            for (int i = 0; i < k; ++i)
                act_bytes[i] = static_cast<int8_t>((i * 41 + 17) % 255 - 127);
            auto activations = std::make_unique<INT8Tensor>(std::vector<std::size_t>{std::size_t(k)}, act_bytes, 1.0f);
            TransferEngine::prepareDeviceInput(activations.get(), device, stream);
            TransferEngine::requireDeviceInput(activations.get(), device, stream);

            auto make_fp32 = [&](std::size_t count, float fill)
            {
                auto t = TestTensorFactory::createFP32({count});
                std::fill_n(t->mutable_data(), count, fill);
                TransferEngine::prepareDeviceInput(t.get(), device, stream);
                TransferEngine::requireDeviceInput(t.get(), device, stream);
                return t;
            };
            auto block_scales_t = make_fp32(std::size_t(k / 32), 0.0f);
            std::vector<float> bs_host(std::size_t(k / 32));
            for (std::size_t i = 0; i < bs_host.size(); ++i)
                bs_host[i] = (i & 1u) ? 0.03125f : 0.046875f;
            require(backend->hostToDevice(block_scales_t->gpu_data_ptr(), bs_host.data(),
                bs_host.size() * sizeof(float), device.ordinal, stream), "block scales upload");
            auto row_scale_t = make_fp32(1u, 0.0390625f);

            const int max_kb = 16;
            auto output = make_fp32(std::size_t(n) + kGuardElements, std::bit_cast<float>(kGuardBits));
            auto partials = make_fp32(std::size_t(max_kb) * std::size_t(n) + kGuardElements,
                                      std::bit_cast<float>(kGuardBits));
            ObservationJoin shape_join{backend, device, stream};

            const float *d_row_scale = use_block_scales ? nullptr : static_cast<const float *>(row_scale_t->gpu_data_ptr());
            const float *d_block_scales = use_block_scales ? static_cast<const float *>(block_scales_t->gpu_data_ptr()) : nullptr;

            auto captureLaunch = [&](const NativeQ8SerialGeometryAdmission *admission, int kb_override)
            {
                if (kb_override > 0)
                    rocmGemv_native_quantised_set_tuning_overrides(kb_override, -1);
                else
                    rocmGemv_native_quantised_reset_tuning_overrides();
                std::optional<ScopedNativeQ8SerialGeometry> scope;
                if (admission) scope.emplace(*admission);
                clearNativeQ8SerialLaunch();
                HIPGraphCapture graph(static_cast<hipStream_t>(stream), device.ordinal);
                ScopedBackendGraphCapture capture(graph, "wide-slab Q8_0 replay");
                require(capture.begin(), "wide-slab capture begin");
                require(hipMemsetAsync(output->gpu_data_ptr(), 0xff, std::size_t(n) * sizeof(float),
                    static_cast<hipStream_t>(stream)) == hipSuccess, "wide-slab output poison");
                const bool ok = rocmGemv_native_quantised_fp32_with_policy(
                    static_cast<const int8_t *>(activations->gpu_data_ptr()),
                    descriptor.payload,
                    ::llaminar2::native_quantised_scale::metadataPlanes(descriptor),
                    static_cast<float *>(output->gpu_data_ptr()),
                    d_row_scale,
                    static_cast<float *>(partials->gpu_data_ptr()),
                    n, k, descriptor.codebook_id, descriptor.arithmeticPolicyCodebookId(),
                    device.ordinal, stream, d_block_scales);
                capture.finish();
                require(ok, "wide-slab GEMV launch failed");
                const auto receipt = lastNativeQ8SerialLaunch();
                require(receipt.has_value(), "wide-slab missing launch receipt");
                scope.reset();
                rocmGemv_native_quantised_reset_tuning_overrides();
                authenticateGraph(graph, *receipt);
                require(graph.instantiate(), "wide-slab graph instantiate");
                std::vector<std::uint32_t> out_bits(std::size_t(n) + kGuardElements);
                std::vector<std::uint32_t> first_bits;
                for (int r = 0; r < 3; ++r)
                {
                    require(graph.launch(), "wide-slab graph replay");
                    require(backend->synchronizeStream(stream, device.ordinal), "wide-slab replay sync");
                    require(backend->deviceToHost(out_bits.data(), output->gpu_data_ptr(),
                        out_bits.size() * sizeof(float), device.ordinal, stream) &&
                        backend->synchronizeStream(stream, device.ordinal), "wide-slab D2H");
                    if (r == 0) first_bits = out_bits;
                    else require(out_bits == first_bits, "wide-slab non-deterministic replay");
                    for (int c = 0; c < n; ++c)
                        require(std::isfinite(std::bit_cast<float>(out_bits[c])), "wide-slab output poison survived");
                    for (std::size_t c = n; c < out_bits.size(); ++c)
                        require(out_bits[c] == kGuardBits, "wide-slab output guard overwritten");
                }
                return std::pair{*receipt, std::move(out_bits)};
            };

            const auto [slab_receipt, slab_bits] = captureLaunch(nullptr, forced_kb);
            if (n >= min_slab_n && hw.maximum_threads_per_block >= 256)
            {
                EXPECT_NE(std::string(slab_receipt.producer.specialization).find("gemv_native_q8_wide_slab_kernel_t"),
                          std::string::npos) << "actual=" << slab_receipt.producer.specialization;
                EXPECT_GT(slab_receipt.producer.grid_x, 0);
                // On 60-CU MI50 (gfx906), 1-WG/CU wide-slab grids cap at 56 CUs (kROCmMI50Safe1WGPerCUPersistentGrid)
                // to avoid the Vega20 KFD CWSR 59/60 deadlock, while multi-WG/CU grids remain multiples of cu_count.
                const int safe_1wg_cus = rocmSafe1WGPerCUPersistentCUs(hw);
                EXPECT_TRUE((slab_receipt.producer.grid_x % cu_count) == 0 ||
                            slab_receipt.producer.grid_x == safe_1wg_cus)
                    << "grid_x=" << slab_receipt.producer.grid_x
                    << " cu_count=" << cu_count << " safe_1wg_cus=" << safe_1wg_cus;
                EXPECT_GE(slab_receipt.producer.block_x, 256);
                EXPECT_LE(slab_receipt.producer.block_x, 1024);
                EXPECT_EQ(slab_receipt.producer.block_x % 64, 0);
                EXPECT_EQ(slab_receipt.reducer.function, nullptr);
            }
            if (forced_kb <= 0)
            {
                const auto [ref_receipt, ref_bits] = captureLaunch(&tn128, -1);
                EXPECT_EQ(ref_receipt.k_partitions, slab_receipt.k_partitions);
                EXPECT_EQ(slab_bits, ref_bits);
            }
            else
            {
                // Independent exact IEEE-754 CPU verification matching ascending kb-partition fold.
                std::vector<uint8_t> pay_h(std::size_t(k / 32) * std::size_t(n) * 32u);
                std::vector<uint16_t> sc_h(std::size_t(k / 32) * std::size_t(n));
                require(backend->deviceToHost(pay_h.data(), descriptor.payload, pay_h.size(), device.ordinal, stream) &&
                        backend->deviceToHost(sc_h.data(), descriptor.scales, sc_h.size() * sizeof(uint16_t), device.ordinal, stream) &&
                        backend->synchronizeStream(stream, device.ordinal), "wide-slab weight readback");
                const int blocks = k >> 5;
                const int per = (blocks + forced_kb - 1) / forced_kb;
                const float rscale = use_block_scales ? 1.0f : 0.0390625f;
                const auto fp16_to_f32 = [](uint16_t bits) -> float {
                    __half h;
                    std::memcpy(&h, &bits, 2);
                    return __half2float(h);
                };
                // Spot-check first 64, slab-boundary, tail, and final columns (covering all code paths).
                std::vector<int> check_cols;
                for (int c = 0; c < std::min(64, n); ++c) check_cols.push_back(c);
                for (int c = std::max(0, min_slab_n - 32); c < std::min(n, min_slab_n + 64); ++c) check_cols.push_back(c);
                for (int c = std::max(0, n - 96); c < n; ++c) check_cols.push_back(c);
                for (const int col : check_cols)
                {
                    float tot = 0.0f;
                    for (int p = 0; p < forced_kb; ++p)
                    {
                        const int b0 = p * per;
                        const int b1 = std::min(b0 + per, blocks);
                        float pacc = 0.0f;
                        for (int b = b0; b < b1; ++b)
                        {
                            int32_t dot = 0;
                            const auto *wptr = reinterpret_cast<const int8_t *>(
                                pay_h.data() + (std::size_t(b) * std::size_t(n) + std::size_t(col)) * 32u);
                            for (int j = 0; j < 32; ++j)
                                dot += static_cast<int32_t>(act_bytes[b * 32 + j]) * static_cast<int32_t>(wptr[j]);
                            const float ws = fp16_to_f32(sc_h[std::size_t(b) * std::size_t(n) + std::size_t(col)]);
                            const float as = use_block_scales ? bs_host[b] : 1.0f;
                            const volatile float scale_ab = ws * as;
                            const volatile float contrib = static_cast<float>(dot) * scale_ab;
                            pacc = pacc + contrib;
                        }
                        const volatile float scaled_part = pacc * rscale;
                        tot = (forced_kb == 1) ? static_cast<float>(scaled_part) : (tot + static_cast<float>(scaled_part));
                    }
                    ASSERT_EQ(slab_bits[col], std::bit_cast<std::uint32_t>(tot))
                        << "col=" << col << " kb=" << forced_kb;
                }
            }
        };

        const int wide_even = std::max(62080, min_slab_n + 640);
        const int wide_odd = wide_even + 1;
        const int single_slab_tail = std::max(31040, min_slab_n + 320);

        ASSERT_NO_FATAL_FAILURE(proveWide(wide_even, 2560, true, -1));
        ASSERT_NO_FATAL_FAILURE(proveWide(wide_even, 2560, false, -1));
        ASSERT_NO_FATAL_FAILURE(proveWide(wide_odd, 2560, true, -1));
        ASSERT_NO_FATAL_FAILURE(proveWide(single_slab_tail, 2560, true, -1));
        ASSERT_NO_FATAL_FAILURE(proveWide(wide_even, 640, true, -1));
        ASSERT_NO_FATAL_FAILURE(proveWide(wide_even, 2560, true, 1));
        ASSERT_NO_FATAL_FAILURE(proveWide(wide_even, 2560, true, 7));
    });
}

/** @test Single-launch fused LMHead + ShardLocalArgmax matches unfused LMHead + ShardLocalArgmax bit-for-bit across ties, odd N, 100x replay, and all codebooks. */
TEST(NativeQ8SerialGeometry, FusedLMHeadShardLocalArgmaxMatchesUnfusedAcrossTiesAndCodebooks)
{
    GPUDeviceContextPool::instance().getAMDContext(0).submitAndWait([]
    {
        const auto device = DeviceId::rocm(0);
        auto &context = GPUDeviceContextPool::instance().getContext(device);
        auto device_ctx = IDeviceContext::create(device, 1);
        ASSERT_NE(device_ctx, nullptr);
        void *stream = context.defaultStream();
        auto *backend = getBackendFor(device);
        ASSERT_NE(backend, nullptr);
        ASSERT_NE(stream, nullptr);
        ObservationJoin join{backend, device, stream};

        struct PerfStatsScope
        {
            std::optional<std::string> prev_perf;
            std::optional<std::string> prev_filter;
            PerfStatsScope()
            {
                if (const char *p = std::getenv("LLAMINAR_PERF_STATS_SUMMARY")) prev_perf = p;
                if (const char *f = std::getenv("LLAMINAR_PERF_STATS_FILTER")) prev_filter = f;
                setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
                setenv("LLAMINAR_PERF_STATS_FILTER", "lm_head", 1);
                PerfStatsCollector::reloadConfigurationFromEnvironment();
                PerfStatsCollector::reset();
            }
            ~PerfStatsScope()
            {
                if (prev_perf) setenv("LLAMINAR_PERF_STATS_SUMMARY", prev_perf->c_str(), 1);
                else unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
                if (prev_filter) setenv("LLAMINAR_PERF_STATS_FILTER", prev_filter->c_str(), 1);
                else unsetenv("LLAMINAR_PERF_STATS_FILTER");
                PerfStatsCollector::reloadConfigurationFromEnvironment();
            }
        } perf_scope;

        const auto &hw = rocmHardwareMetadata().at(device.ordinal);
        const int cu_count = hw.compute_units;
        ASSERT_GT(cu_count, 0);
        const int min_slab_n = cu_count * 16 * 32;
        constexpr int kArgmaxPartialCapacity = 1024;
        ASSERT_GE(kArgmaxPartialCapacity, cu_count);

        auto routeCount = [&](const std::string &route) -> double
        {
            double total = 0.0;
            for (const auto &rec : PerfStatsCollector::snapshot({"lm_head"}))
            {
                if (rec.name == "rocm_fused_shard_local_argmax")
                {
                    const auto it = rec.tags.find("route");
                    if (it != rec.tags.end() && it->second == route)
                        total += rec.value;
                }
            }
            return total;
        };

        auto proveCase = [&](TensorBase *weight,
                             int n,
                             int k,
                             int vocab_offset,
                             bool expect_fused_q8_slab,
                             int replays,
                             const std::string &label,
                             bool all_negative_input = false,
                             std::size_t expected_fused_nodes = 2u)
        {
            SCOPED_TRACE(::testing::Message() << label << " N=" << n << " K=" << k
                                              << " offset=" << vocab_offset
                                              << " expect_fused=" << expect_fused_q8_slab);
            auto prepared = makeGpuPreparedGemm(weight, device, "fused_lm_head_argmax." + label);
            ASSERT_NE(prepared.kernel, nullptr);
            ASSERT_NE(prepared.store, nullptr);

            auto hidden = TestTensorFactory::createFP32Random({1, std::size_t(k)}, -0.35f, 0.35f, 1337u + n + vocab_offset);
            if (all_negative_input)
            {
                for (int i = 0; i < k; ++i)
                    hidden->mutable_data()[i] = -std::fabs(hidden->mutable_data()[i]) - 0.05f;
            }
            auto logits = TestTensorFactory::createFP32({1, std::size_t(n)});
            auto ref_pairs = TestTensorFactory::createFP32({1, 4});
            auto fused_pairs = TestTensorFactory::createFP32({1, 4});
            auto partial_vals = TestTensorFactory::createFP32({1, std::size_t(kArgmaxPartialCapacity)});
            auto partial_idxs = TestTensorFactory::createINT32({1, std::size_t(kArgmaxPartialCapacity)});

            for (TensorBase *t : std::array<TensorBase *, 6>{
                     hidden.get(), logits.get(), ref_pairs.get(), fused_pairs.get(),
                     partial_vals.get(), partial_idxs.get()})
            {
                TransferEngine::prepareDeviceInput(t, device, stream);
                TransferEngine::requireDeviceInput(t, device, stream);
            }
            ObservationJoin case_join{backend, device, stream};

            // 1. Reference unfused LMHeadStage + ShardLocalArgmaxStage.
            LMHeadStage ref_lm({
                .device_id = device,
                .hidden_states = hidden.get(),
                .lm_head_weight = weight,
                .logits = logits.get(),
                .seq_len = 1,
                .d_model = k,
                .vocab_size = n,
                .use_prefill_replay_row_offset = false,
                .compute_all_positions = true,
                .prepared_ref = prepared.ref,
                .prepared_store = prepared.store.get(),
            });
            LMHeadStage fused_lm({
                .device_id = device,
                .hidden_states = hidden.get(),
                .lm_head_weight = weight,
                .logits = logits.get(),
                .seq_len = 1,
                .d_model = k,
                .vocab_size = n,
                .use_prefill_replay_row_offset = false,
                .compute_all_positions = true,
                .fused_shard_local_argmax = LMHeadStage::FusedShardLocalArgmax{
                    .pairs_output = fused_pairs.get(),
                    .vocab_offset = vocab_offset,
                    .argmax_partial_values_device = static_cast<float *>(partial_vals->gpu_data_ptr()),
                    .argmax_partial_indices_device = static_cast<int32_t *>(partial_idxs->gpu_data_ptr()),
                    .argmax_partial_capacity = kArgmaxPartialCapacity,
                    .pairs_output_buffer_id = BufferId::MTP_LOGITS_GATHERED,
                },
                .prepared_ref = prepared.ref,
                .prepared_store = prepared.store.get(),
            });

            // Allocate workspace via LMHeadStage::getWorkspaceRequirements (exact production WorkspaceAllocator path).
            const auto reqs = fused_lm.getWorkspaceRequirements(1, n, k);
            DeviceWorkspaceManager workspace(device, reqs.total_bytes_with_alignment());
            ASSERT_TRUE(workspace.allocate(reqs));

            ShardLocalArgmaxStage::Params ref_argmax_params;
            ref_argmax_params.device_id = device;
            ref_argmax_params.backend = backend;
            ref_argmax_params.local_logits = logits.get();
            ref_argmax_params.pairs_output = ref_pairs.get();
            ref_argmax_params.rows = DeviceRowRange::fullyActive(1);
            ref_argmax_params.local_vocabulary = n;
            ref_argmax_params.vocab_offset = vocab_offset;
            ref_argmax_params.argmax_partial_values_device = static_cast<float *>(partial_vals->gpu_data_ptr());
            ref_argmax_params.argmax_partial_indices_device = static_cast<int32_t *>(partial_idxs->gpu_data_ptr());
            ref_argmax_params.argmax_partial_capacity = kArgmaxPartialCapacity;
            ShardLocalArgmaxStage ref_argmax(std::move(ref_argmax_params));

            ref_lm.bindWorkspace(&workspace);
            ref_lm.setGPUStream(stream);
            ref_argmax.setGPUStream(stream);
            ASSERT_TRUE(ref_lm.execute(device_ctx.get()));
            ASSERT_TRUE(ref_argmax.execute(device_ctx.get()));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
            std::array<std::uint32_t, 2> ref_bits{};
            ASSERT_TRUE(backend->deviceToHost(ref_bits.data(), ref_pairs->gpu_data_ptr(),
                                              ref_bits.size() * sizeof(std::uint32_t), device.ordinal, stream));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
            ref_lm.unbindWorkspace();

            // 2. Fused LMHeadStage inside a real captured HIP graph.
            EXPECT_EQ(fused_lm.graphLaunchPreparationPolicy(), GraphLaunchPreparationPolicy::CaptureOnly);
            EXPECT_NE(fused_lm.graphCaptureVariantSignature(), 0ULL);

            fused_lm.bindWorkspace(&workspace);
            fused_lm.setGPUStream(stream);

            // Prove skipping prepareGraphLaunch() before capture fails fatally inside capture.
            if (expect_fused_q8_slab)
            {
                HIPGraphCapture unprepared_graph(static_cast<hipStream_t>(stream), device.ordinal);
                ScopedBackendGraphCapture unprepared_capture(unprepared_graph, "unprepared fused lm_head guard");
                ASSERT_TRUE(unprepared_capture.begin());
                EXPECT_FALSE(fused_lm.execute(device_ctx.get()));
                unprepared_capture.finish();
            }

            ASSERT_TRUE(fused_lm.prepareGraphLaunch(device_ctx.get(), stream));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

            const double before_fused = routeCount("fused_q8_slab");
            const double before_general = routeCount("general_two_stage");

            HIPGraphCapture graph(static_cast<hipStream_t>(stream), device.ordinal);
            ScopedBackendGraphCapture capture(graph, "fused lm_head shard argmax capture");
            ASSERT_TRUE(capture.begin());
            const int poison_entries = std::min(kArgmaxPartialCapacity, cu_count * 2);
            ASSERT_EQ(hipMemsetAsync(fused_pairs->gpu_data_ptr(), 0xff, 2u * sizeof(float),
                                     static_cast<hipStream_t>(stream)), hipSuccess);
            ASSERT_EQ(hipMemsetAsync(partial_vals->gpu_data_ptr(), 0xff,
                                     static_cast<std::size_t>(poison_entries) * sizeof(float),
                                     static_cast<hipStream_t>(stream)), hipSuccess);
            ASSERT_EQ(hipMemsetAsync(partial_idxs->gpu_data_ptr(), 0x7f,
                                     static_cast<std::size_t>(poison_entries) * sizeof(int32_t),
                                     static_cast<hipStream_t>(stream)), hipSuccess);
            const bool captured_ok = fused_lm.execute(device_ctx.get());
            capture.finish();
            ASSERT_TRUE(captured_ok);

            std::vector<GPUGraphKernelNodeInfo> nodes;
            std::string inspect_error;
            ASSERT_TRUE(graph.inspectKernelNodes(nodes, &inspect_error)) << inspect_error;
            if (expect_fused_q8_slab)
            {
                // Q8_0: 2 nodes (quantizeActivationsBlockwise + fused slab GEMV+argmax).
                // Q6_K: 1 node  (single-launch LEADER-Q quantize + fused slab GEMV+argmax).
                EXPECT_EQ(nodes.size(), expected_fused_nodes);
                EXPECT_EQ(routeCount("fused_q8_slab"), before_fused + 1.0);
                EXPECT_EQ(routeCount("general_two_stage"), before_general);
            }
            else
            {
                EXPECT_GE(nodes.size(), 3u);
                EXPECT_EQ(routeCount("general_two_stage"), before_general + 1.0);
            }
            for (const auto &node : nodes)
                EXPECT_EQ(node.local_memory_bytes_per_thread, 0u);

            ASSERT_TRUE(graph.instantiate());
            std::array<std::uint32_t, 2> observed_bits{};
            for (int r = 0; r < replays; ++r)
            {
                ASSERT_TRUE(graph.launch());
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                ASSERT_TRUE(backend->deviceToHost(observed_bits.data(), fused_pairs->gpu_data_ptr(),
                                                  observed_bits.size() * sizeof(std::uint32_t),
                                                  device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                ASSERT_EQ(observed_bits[0], ref_bits[0]) << "replay=" << r << " value bit mismatch";
                ASSERT_EQ(observed_bits[1], ref_bits[1]) << "replay=" << r << " global_id bit mismatch";
                const int32_t winner_global = std::bit_cast<int32_t>(observed_bits[1]);
                EXPECT_GE(winner_global, vocab_offset);
                EXPECT_LT(winner_global, vocab_offset + n);
            }
            fused_lm.unbindWorkspace();
        };

        const int wide_even = std::max(62080, min_slab_n + 640);
        const int wide_odd = wide_even + 1;
        const int single_slab_tail = std::max(31040, min_slab_n + 320);

        // 1. Standard 4xMI50 shard width with multiple vocab offsets and 100x captured replay.
        {
            auto q8_wide = TestTensorFactory::createQ8_0Random({std::size_t(wide_even), 2560}, 4242);
            ASSERT_NO_FATAL_FAILURE(proveCase(q8_wide.get(), wide_even, 2560, 0, true, 100, "q8_wide_off0_100x"));
            ASSERT_NO_FATAL_FAILURE(proveCase(q8_wide.get(), wide_even, 2560, 62080, true, 5, "q8_wide_off62080"));
            ASSERT_NO_FATAL_FAILURE(proveCase(q8_wide.get(), wide_even, 2560, 186240, true, 5, "q8_wide_off186240"));
        }

        // 2. Odd N tail + adversarial exact ties across slab/CTA/tail boundaries (lowest-global-ID tie-break).
        {
            auto q8_tie = TestTensorFactory::createQ8_0Random({std::size_t(wide_odd), 2560}, 7777);
            const std::size_t row_bytes = (2560u / Q8_0Block::BLOCK_SIZE) * sizeof(Q8_0Block);
            auto *raw = static_cast<uint8_t *>(q8_tie->raw_mutable_data());
            // Craft an identical winning positive row at cols {31, 1024, min_slab_n, wide_odd - 1}:
            // col 31 must strictly win every tie!
            std::vector<Q8_0Block> strong_row(2560u / Q8_0Block::BLOCK_SIZE);
            for (auto &blk : strong_row)
            {
                blk.d = 0x3c00u; // 1.0 in FP16
                std::fill_n(blk.qs, Q8_0Block::BLOCK_SIZE, int8_t{64});
            }
            for (const int col : {31, 1024, min_slab_n, wide_odd - 1})
                std::memcpy(raw + std::size_t(col) * row_bytes, strong_row.data(), row_bytes);
            ASSERT_NO_FATAL_FAILURE(proveCase(q8_tie.get(), wide_odd, 2560, 124160, true, 10, "q8_odd_exact_ties"));
        }

        // 3. All-negative logits (winning logit strictly < 0, tests -FLT_MAX init & tail column winner).
        {
            auto q8_neg = TestTensorFactory::createQ8_0Random({std::size_t(single_slab_tail), 2560}, 8888);
            const std::size_t blocks_per_row = 2560u / Q8_0Block::BLOCK_SIZE;
            auto *blocks = static_cast<Q8_0Block *>(q8_neg->raw_mutable_data());
            for (std::size_t r = 0; r < std::size_t(single_slab_tail); ++r)
            {
                for (std::size_t b = 0; b < blocks_per_row; ++b)
                {
                    auto &blk = blocks[r * blocks_per_row + b];
                    blk.d = (r == std::size_t(single_slab_tail - 1)) ? 0x2c00u : 0x3c00u; // smallest magnitude at last col
                    std::fill_n(blk.qs, Q8_0Block::BLOCK_SIZE, int8_t{32});
                }
            }
            ASSERT_NO_FATAL_FAILURE(proveCase(q8_neg.get(), single_slab_tail, 2560, 31040, true, 5, "q8_all_negative_tail", true));
        }

        // 4. Q6_K wide-N single-launch LEADER-Q fused slab + shard-local argmax (UD-IQ4_XS / Q6_K mixes):
        //    proves 1 single captured compute node (0 separate QuantQ8 launch!), 100x captured replay,
        //    multiple vocab offsets, odd N tail, exact ties, and all-negative logits.
        {
            auto q6_wide = TestTensorFactory::createQ6_KRandom({std::size_t(wide_even), 2560}, 6060);
            ASSERT_NO_FATAL_FAILURE(proveCase(q6_wide.get(), wide_even, 2560, 0, true, 100, "q6k_wide_off0_100x", false, 1u));
            ASSERT_NO_FATAL_FAILURE(proveCase(q6_wide.get(), wide_even, 2560, 62080, true, 5, "q6k_wide_off62080", false, 1u));
            ASSERT_NO_FATAL_FAILURE(proveCase(q6_wide.get(), wide_even, 2560, 186240, true, 5, "q6k_wide_off186240", false, 1u));
            ASSERT_NO_FATAL_FAILURE(proveCase(q6_wide.get(), wide_even, 2560, 62080, true, 5, "q6k_wide_all_negative", true, 1u));
        }
        {
            auto q6_odd = TestTensorFactory::createQ6_KRandom({std::size_t(wide_odd), 2560}, 6161);
            const std::size_t row_bytes = (2560u / Q6_KBlock::BLOCK_SIZE) * sizeof(Q6_KBlock);
            auto *raw = static_cast<uint8_t *>(q6_odd->raw_mutable_data());
            // Replicate col 31 across slab/CTA/tail boundaries to prove lowest-global-ID tie-breaking.
            for (const int col : {1024, min_slab_n, wide_odd - 1})
                std::memcpy(raw + std::size_t(col) * row_bytes, raw + std::size_t(31) * row_bytes, row_bytes);
            ASSERT_NO_FATAL_FAILURE(proveCase(q6_odd.get(), wide_odd, 2560, 124160, true, 10, "q6k_odd_exact_ties", false, 1u));
        }

        // 5. Complete codebook coverage: Q4_0 routes cleanly through general_two_stage with bit-exact parity.
        {
            auto q4_wide = TestTensorFactory::createQ4_0Random({std::size_t(single_slab_tail), 2560}, 9999);
            ASSERT_NO_FATAL_FAILURE(proveCase(q4_wide.get(), single_slab_tail, 2560, 62080, false, 3, "q4_general_two_stage"));
        }
    });
}

/** @test Wide-N Q6_K and Q8_0 M=1 slabs and M=2..16 small-M 64x1 (including 16-row single-pass, kb=1/16, and partial/odd rows) match serial M=1 at 0 diff bits. */
TEST(NativeQ8SerialGeometry, WideNQ6KSlabAndSmallMVerifierBitExactReplay)
{
    GPUDeviceContextPool::instance().getAMDContext(0).submitAndWait([]
    {
        const auto device = DeviceId::rocm(0);
        auto &context = GPUDeviceContextPool::instance().getContext(device);
        void *stream = context.defaultStream();
        auto *backend = getBackendFor(device);
        ASSERT_NE(backend, nullptr);
        ASSERT_NE(stream, nullptr);
        ObservationJoin join{backend, device, stream};

        const auto &hw = rocmHardwareMetadata().at(device.ordinal);
        const int cu_count = hw.compute_units;
        ASSERT_GT(cu_count, 0);
        const int min_slab_n = cu_count * 16 * 32;
        const int wide_even = std::max(62080, min_slab_n + 640);
        const int wide_odd = wide_even + 1;

        auto proveSmallM = [&](bool is_q8, int n, int k, int max_m, const std::vector<int> &m_sweep,
                               int forced_kb, const std::string &label)
        {
            SCOPED_TRACE(::testing::Message() << label << " N=" << n << " K=" << k << " kb=" << forced_kb);
            struct OverrideGuard
            {
                OverrideGuard(int kb) { rocmGemv_native_quantised_set_tuning_overrides(kb, -1); }
                ~OverrideGuard() { rocmGemv_native_quantised_set_tuning_overrides(-1, -1); }
            } kb_guard(forced_kb);

            std::unique_ptr<TensorBase> w_tensor = is_q8
                ? std::unique_ptr<TensorBase>(TestTensorFactory::createQ8_0Random({std::size_t(n), std::size_t(k)}, 9090u + n + forced_kb))
                : std::unique_ptr<TensorBase>(TestTensorFactory::createQ6_KRandom({std::size_t(n), std::size_t(k)}, 7070u + n + forced_kb));
            auto prepared = makeGpuPreparedGemm(w_tensor.get(), device, "wide_small_m." + label);
            auto *rocm_gemm = dynamic_cast<ROCmQuantisedGemmKernel *>(prepared.kernel);
            ASSERT_NE(rocm_gemm, nullptr);

            const auto reqs = rocm_gemm->getWorkspaceRequirements(max_m, n, k);
            DeviceWorkspaceManager workspace(device, reqs.total_bytes_with_alignment());
            ASSERT_TRUE(workspace.allocate(reqs));
            rocm_gemm->bindWorkspace(&workspace);
            rocm_gemm->setGPUStream(stream);

            auto input_all = TestTensorFactory::createFP32Random({std::size_t(max_m), std::size_t(k)}, -0.4f, 0.4f, 8080u + n);
            TransferEngine::prepareDeviceInput(input_all.get(), device, stream);
            TransferEngine::requireDeviceInput(input_all.get(), device, stream);

            // Compute serial M=1 reference logits for every row 0..max_m-1 (exercises wide-N Q6_K M=1 slab).
            std::vector<std::uint32_t> serial_bits(std::size_t(max_m) * std::size_t(n));
            auto row_in = TestTensorFactory::createFP32({1, std::size_t(k)});
            auto row_out = TestTensorFactory::createFP32({1, std::size_t(n)});
            TransferEngine::prepareDeviceInput(row_in.get(), device, stream);
            TransferEngine::requireDeviceInput(row_in.get(), device, stream);
            TransferEngine::prepareDeviceInput(row_out.get(), device, stream);
            TransferEngine::requireDeviceInput(row_out.get(), device, stream);
            for (int r = 0; r < max_m; ++r)
            {
                ASSERT_EQ(hipMemcpyAsync(
                    row_in->gpu_data_ptr(),
                    static_cast<const float *>(input_all->gpu_data_ptr()) + std::size_t(r) * k,
                    std::size_t(k) * sizeof(float),
                    hipMemcpyDeviceToDevice,
                    static_cast<hipStream_t>(stream)), hipSuccess);
                ASSERT_TRUE(rocm_gemm->multiply_tensor(row_in.get(), row_out.get(), 1, n, k));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                ASSERT_TRUE(backend->deviceToHost(
                    serial_bits.data() + std::size_t(r) * n,
                    row_out->gpu_data_ptr(),
                    std::size_t(n) * sizeof(std::uint32_t),
                    device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
            }

            // Prove grouped small-M (2, 3, 4, 7, 8, 9, 13, 16) matches serial M=1 at 0 diff bits.
            for (const int m : m_sweep)
            {
                SCOPED_TRACE(::testing::Message() << "M=" << m);
                auto in_m = TestTensorFactory::createFP32({std::size_t(m), std::size_t(k)});
                std::memcpy(in_m->mutable_data(), input_all->data(), std::size_t(m) * k * sizeof(float));
                auto out_m = TestTensorFactory::createFP32({std::size_t(m), std::size_t(n)});
                TransferEngine::prepareDeviceInput(in_m.get(), device, stream);
                TransferEngine::requireDeviceInput(in_m.get(), device, stream);
                TransferEngine::prepareDeviceInput(out_m.get(), device, stream);
                TransferEngine::requireDeviceInput(out_m.get(), device, stream);
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                ASSERT_EQ(hipMemsetAsync(out_m->gpu_data_ptr(), 0xff,
                                         std::size_t(m) * n * sizeof(float),
                                         static_cast<hipStream_t>(stream)), hipSuccess);
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

                HIPGraphCapture graph(static_cast<hipStream_t>(stream), device.ordinal);
                ScopedBackendGraphCapture capture(graph, "wide_q6k_small_m_capture");
                ASSERT_TRUE(capture.begin());
                auto verifier_scope = rocm_gemm->beginVerifierDecodeEquivalentScope();
                const bool ok = rocm_gemm->multiply_tensor(in_m.get(), out_m.get(), m, n, k);
                verifier_scope.reset();
                capture.finish();
                ASSERT_TRUE(ok);

                std::vector<GPUGraphKernelNodeInfo> nodes;
                std::string err;
                ASSERT_TRUE(graph.inspectKernelNodes(nodes, &err)) << err;
                const bool is_gfx906 =
                    (hw.isa_target == "gfx906" || hw.isa_target.starts_with("gfx906:")) &&
                    hw.native_wave_width == 64;
                bool saw_q8_64col_gemv = false;
                const uint32_t tiles64 = static_cast<uint32_t>((n + 63) / 64);
                const uint32_t persistent_tiles64 =
                    hw.compute_units > 0 ? std::min(tiles64, static_cast<uint32_t>(hw.compute_units)) : tiles64;
                for (const auto &node : nodes)
                {
                    EXPECT_EQ(node.local_memory_bytes_per_thread, 0u);
                    if (is_gfx906 &&
                        ((node.block_x == 64u && node.grid_x == tiles64 &&
                          node.name.find("64x1_fused_kb_kernel_t") != std::string::npos) ||
                         (m >= 4 && node.block_x == 1024u && node.grid_x == persistent_tiles64 &&
                          node.name.find("64x16w_kb_kernel_t") != std::string::npos)))
                    {
                        saw_q8_64col_gemv = true;
                    }
                }
                if (is_gfx906)
                    EXPECT_TRUE(saw_q8_64col_gemv)
                        << "Expected gfx906 Q8 64-col fused-KB kernel (64x1 or 64x16w) for M=" << m;

                ASSERT_TRUE(graph.instantiate());
                ASSERT_TRUE(graph.launch());
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

                std::vector<std::uint32_t> got_bits(std::size_t(m) * std::size_t(n));
                ASSERT_TRUE(backend->deviceToHost(
                    got_bits.data(), out_m->gpu_data_ptr(),
                    got_bits.size() * sizeof(std::uint32_t), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                for (std::size_t idx = 0; idx < got_bits.size(); ++idx)
                {
                    ASSERT_EQ(got_bits[idx], serial_bits[idx])
                        << "M=" << m << " row=" << (idx / std::size_t(n))
                        << " col=" << (idx % std::size_t(n));
                }
            }

            // Prove counted HasWork=true dynamic live-row replays (M=8 & M=16 captured graphs) match
            // serial M=1 at 0 diff bits on live rows and leave poisoned inactive tail rows untouched.
            for (const int cap_m : {8, 16})
            {
                if (cap_m > max_m)
                    continue;
                SCOPED_TRACE(::testing::Message() << "counted_haswork cap_m=" << cap_m);
                auto in_m = TestTensorFactory::createFP32({std::size_t(cap_m), std::size_t(k)});
                std::memcpy(in_m->mutable_data(), input_all->data(), std::size_t(cap_m) * k * sizeof(float));
                auto out_m = TestTensorFactory::createFP32({std::size_t(cap_m), std::size_t(n)});
                auto live_count_t = TestTensorFactory::createINT32({1});
                TransferEngine::prepareDeviceInput(in_m.get(), device, stream);
                TransferEngine::requireDeviceInput(in_m.get(), device, stream);
                TransferEngine::prepareDeviceInput(out_m.get(), device, stream);
                TransferEngine::requireDeviceInput(out_m.get(), device, stream);
                TransferEngine::prepareDeviceInput(live_count_t.get(), device, stream);
                TransferEngine::requireDeviceInput(live_count_t.get(), device, stream);
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

                const auto *d_live_ptr = static_cast<const std::int32_t *>(live_count_t->gpu_data_ptr());
                const auto counted_range = DeviceRowRange::deviceCounted(cap_m, d_live_ptr);

                HIPGraphCapture graph(static_cast<hipStream_t>(stream), device.ordinal);
                ScopedBackendGraphCapture capture(graph, "wide_small_m_counted_haswork");
                ASSERT_TRUE(capture.begin());
                auto verifier_scope = rocm_gemm->beginVerifierDecodeEquivalentScope(counted_range);
                ProjectionRowWorkScope work_scope(ProjectionRowWork::fromPrefix(counted_range));
                const bool ok = rocm_gemm->multiply_tensor(in_m.get(), out_m.get(), cap_m, n, k);
                capture.finish();
                ASSERT_TRUE(ok);
                ASSERT_TRUE(graph.instantiate());

                const std::vector<int> live_sweep = (cap_m == 8)
                    ? std::vector<int>{1, 3, 5, 7, 8}
                    : std::vector<int>{1, 7, 9, 13, 16};
                std::vector<std::uint32_t> got_bits(std::size_t(cap_m) * std::size_t(n));
                for (const int live : live_sweep)
                {
                    const std::int32_t live_i32 = live;
                    ASSERT_TRUE(backend->hostToDevice(live_count_t->gpu_data_ptr(), &live_i32,
                                                      sizeof(live_i32), device.ordinal, stream));
                    ASSERT_EQ(hipMemsetAsync(out_m->gpu_data_ptr(), 0xA5,
                                             std::size_t(cap_m) * n * sizeof(float),
                                             static_cast<hipStream_t>(stream)), hipSuccess);
                    ASSERT_TRUE(graph.launch());
                    ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                    ASSERT_TRUE(backend->deviceToHost(
                        got_bits.data(), out_m->gpu_data_ptr(),
                        got_bits.size() * sizeof(std::uint32_t), device.ordinal, stream));
                    ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                    for (int r = 0; r < cap_m; ++r)
                    {
                        for (int c = 0; c < n; ++c)
                        {
                            const std::size_t idx = std::size_t(r) * std::size_t(n) + std::size_t(c);
                            if (r < live)
                                ASSERT_EQ(got_bits[idx], serial_bits[idx])
                                    << "live=" << live << " r=" << r << " c=" << c;
                            else
                                ASSERT_EQ(got_bits[idx], 0xA5A5A5A5u)
                                    << "inactive tail overwritten live=" << live << " r=" << r << " c=" << c;
                        }
                    }
                }
            }
            rocm_gemm->unbindWorkspace();
        };

        ASSERT_NO_FATAL_FAILURE(proveSmallM(false, wide_even, 2560, 16, {2, 3, 4, 7, 8, 9, 13, 16}, 16, "q6_even_kb16"));
        ASSERT_NO_FATAL_FAILURE(proveSmallM(false, wide_even, 2560, 16, {2, 4, 8, 16}, 1, "q6_even_kb1"));
        ASSERT_NO_FATAL_FAILURE(proveSmallM(false, wide_odd, 2560, 16, {3, 8, 13, 16}, 1, "q6_odd_kb1"));
        ASSERT_NO_FATAL_FAILURE(proveSmallM(false, wide_odd, 2560, 16, {3, 8, 13, 16}, 16, "q6_odd_kb16"));
        ASSERT_NO_FATAL_FAILURE(proveSmallM(true, wide_even, 2560, 16, {2, 3, 4, 7, 8, 9, 13, 16}, 1, "q8_even_kb1"));
        ASSERT_NO_FATAL_FAILURE(proveSmallM(true, wide_even, 2560, 16, {2, 4, 8, 9, 13, 16}, 16, "q8_even_kb16"));
        ASSERT_NO_FATAL_FAILURE(proveSmallM(true, wide_odd, 2560, 16, {3, 8, 13, 16}, 1, "q8_odd_kb1"));
        ASSERT_NO_FATAL_FAILURE(proveSmallM(true, wide_odd, 2560, 16, {3, 8, 13, 16}, 16, "q8_odd_kb16"));
    });
}
} // namespace llaminar2::test
