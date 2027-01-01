/**
 * @file Test__MoEIntermediateProjectionGeometry.cpp
 * @brief Device-free source geometry and prepared-identity proofs for F slices.
 *
 * Explicit unequal original intermediate intervals must survive N/K projection,
 * compact raw-source viewing and existing prepared adoption. These metadata and
 * tiny CPU-storage fixtures grant no TensorSharded execution/admission support.
 * Static projections require source-bound registry publication; legacy aliases
 * cannot admit a partition merely because a caller supplies its geometry.
 * The GPU pool sizing sweep uses mock host backing; no native backend,
 * model, or kernel submission is needed.
 */
#include "execution/moe/MoEExpertProjectionOwnership.h"
#include "utils/SyntheticPlanningFixtureRegistration.h"
#include "execution/moe/MoEExpertShardCohort.h"
#include "execution/moe/MoEIntermediateShardArenaGeometry.h"
#include "execution/moe/ExpertPreparedMemoryGeometry.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/CPUPreparedWeightWriter.h"
#include "kernels/cpu/gemm/CPUWeightPreparationMemory.h"
#include "loaders/BoundedGPUExpertSource.h"
#include "loaders/ModelLoader.h"
#include "loaders/WeightManager.h"
#include "loaders/WeightPlan.h"
#include "mocks/MockBackend.h"
#include "mocks/MockMPIContext.h"
#include "execution/moe/DeviceMoEExpertDescriptorBuilder.h"
#include "loaders/MoEExpertSourceView.h"
#include "loaders/ExpertGemmRegistry.h"
#include "loaders/PreparedWeightStore.h"
#include "planning/ModelMemoryProfile.h"
#include "planning/PlanningForwardWeightWork.h"
#include "planning/WeightShardGeometry.h"
#include "tensors/NativeWeightSourceRange.h"
#include "tensors/TensorFactory.h"
#include "tensors/Tensors.h"
#include "tensors/TensorKernels.h"
#include "utils/PlanningGGUFFixture.h"
#include "utils/QuantizedVerifierFormats.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace llaminar2::test
{
namespace
{
using Ownership = MoEExpertProjectionOwnership;

/** @return Observed cuts expressed as ordinary checked intervals, not a partition algorithm. */
std::vector<Ownership::IntermediateInterval> unequalIntervals()
{
    return {{0, 128}, {128, 128}, {256, 128}, {384, 256}};
}

/**
 * @brief Declare exact original GGUF provenance for a compact physical parent.
 * @param projection Existing checked GEMM N/K rectangle.
 * @return The existing source binding's original [K,N,E] axis convention.
 */
WeightSliceSpec compactSource(const Ownership::Projection &projection)
{
    return {.source_rows = static_cast<size_t>(projection.source_columns),
        .source_cols = static_cast<size_t>(projection.source_rows),
        .row_start = static_cast<size_t>(projection.first_column),
        .row_count = static_cast<size_t>(projection.columns),
        .col_start = static_cast<size_t>(projection.first_row),
        .col_count = static_cast<size_t>(projection.rows),
        .expert_count = 2, .expert_ids = {1, 7}, .inner_is_presliced = true};
}

/** @brief Nonexecuting engine used only by the existing registry identity API. */
class GeometryEngine final : public ITensorGemm
{
public:
    mutable int descriptor_queries = 0;
    /** @brief Record a pure descriptor query without any native allocation. */
    bool exportNativeQuantisedMatrixDesc(DeviceNativeQuantisedMatrixDesc &out) override
    {
        ++descriptor_queries;
        out = {};
        return false;
    }
    /** @brief Record a pure floating descriptor query without dereferencing storage. */
    bool exportContiguousFloatingPointWeights(ContiguousFloatingPointWeightDescriptor &out) const override
    {
        ++descriptor_queries;
        out = {};
        return false;
    }
    /** @return Availability metadata only; no backend is constructed. */
    bool supports_device(int) const override { return true; }
    /** @return False: this identity fixture never performs arithmetic. */
    bool multiply_tensor(const TensorBase *, TensorBase *, int, int, int,
        bool, float, float, const TensorBase *, const IMPIContext *, int,
        DeviceWorkspaceManager *, int) override { return false; }
};
}

/** @test Original layer rotation changes the owner of wider tiles without splitting any source block. */
TEST(MoEIntermediateProjectionGeometry, BalancedNativeTilesMinimizeTheLargestPhysicalShard)
{
    for (const int native_group : {1, 32, 256}) {
        const int unit = std::max(32, native_group);
        for (const int blocks : {5, 12, 20}) {
            const int columns = blocks * unit;
            for (int degree = 1; degree <= blocks; ++degree) {
                for (int rotation = 0; rotation < degree; ++rotation) {
                    const auto cuts = Ownership::nativeIntermediateIntervals(columns, degree, native_group, rotation, 32);
                    ASSERT_EQ(cuts.size(), static_cast<size_t>(degree));
                    int frontier = 0;
                    for (int member = 0; member < degree; ++member) {
                        const auto& cut = cuts[member];
                        const int original = (member + degree - rotation) % degree;
                        const int extra = original >= degree - blocks % degree ? 1 : 0;
                        EXPECT_EQ(cut.first_column, frontier);
                        EXPECT_EQ(cut.columns, (blocks / degree + extra) * unit);
                        frontier += cut.columns;
                    }
                    EXPECT_EQ(frontier, columns);
                }
            }
        }
        EXPECT_THROW(Ownership::nativeIntermediateIntervals(unit, 2, native_group, 0, 32), std::invalid_argument);
    }
}

/** @test The process-wide GPU layout selection is honored by the same geometry used for reservations and materialization. */
TEST(MoEIntermediateProjectionGeometry, SelectedNativeTilesApplyToAllRoutedQFNMainLayers)
{
    const char* setting = std::getenv("LLAMINAR_GPU_EXPERT_BALANCE_NATIVE_TILES");
    const bool balanced = setting && std::strcmp(setting, "1") == 0;
    for (int layer = 0; layer < 48; ++layer) {
        const auto cuts = Ownership::nativeIntermediateIntervals(640, 4, 32, layer);
        ASSERT_EQ(cuts.size(), 4u);
        for (int member = 0; member < 4; ++member) {
            const int original_width = member == (layer + 3) % 4 ? 256 : 128;
            EXPECT_EQ(cuts[member].columns, balanced ? 160 : original_width);
        }
    }
}

/** @test Each participant retains all E, and gate/up N matches down K exactly. */
TEST(MoEIntermediateProjectionGeometry, UnequalIntervalsRetainOriginalAxesAndOldLayouts)
{
    const Ownership::Geometry geometry{512, 2560, 640};
    int frontier = 0;
    for (int participant = 0; participant < 4; ++participant)
    {
        const auto ownership = Ownership::withinExpertIntermediateSlices(geometry, participant, unequalIntervals());
        EXPECT_EQ(ownership.participants(), 4);
        const auto gate = ownership.projection(WeightRole::MoEExpertGate);
        const auto up = ownership.projection(WeightRole::MoEExpertUp);
        const auto down = ownership.projection(WeightRole::MoEExpertDown);
        EXPECT_EQ(gate, up);
        EXPECT_EQ(gate.source_rows, 640);
        EXPECT_EQ(gate.source_columns, 2560);
        EXPECT_EQ(gate.first_row, frontier);
        EXPECT_EQ(gate.first_column, 0);
        EXPECT_EQ(gate.columns, 2560);
        EXPECT_EQ(down.source_rows, 2560);
        EXPECT_EQ(down.source_columns, 640);
        EXPECT_EQ(down.first_row, 0);
        EXPECT_EQ(down.rows, 2560);
        EXPECT_EQ(down.first_column, gate.first_row);
        EXPECT_EQ(down.columns, gate.rows);
        frontier += gate.rows;
        for (const auto role : {WeightRole::MoEExpertGate, WeightRole::MoEExpertUp, WeightRole::MoEExpertDown})
        {
            for (const size_t owned : {0u, 128u, 512u})
                EXPECT_EQ(ownership.residentExperts(role, owned), 512u);
            for (int owner = 0; owner < 4; ++owner)
                EXPECT_TRUE(ownership.prepares(role, owner));
        }
        EXPECT_FALSE(ownership.hasMovableProjectionSet());
        EXPECT_THROW(ownership.movableProjections(), std::logic_error);
        DeviceMoEExpertDescriptor untouched{};
        std::array<unsigned char, sizeof(untouched)> before{};
        std::memcpy(before.data(), &untouched, sizeof(untouched));
        GeometryEngine untouched_engine;
        EXPECT_FALSE(exportDeviceMoEGateUpWeightDescriptors(&untouched_engine, &untouched_engine, ownership, untouched));
        EXPECT_EQ(untouched_engine.descriptor_queries, 0);
        EXPECT_EQ(std::memcmp(before.data(), &untouched, sizeof(untouched)), 0);
        const auto whole = Ownership::completeExperts(geometry, participant, 4);
        const auto old = Ownership::gateUpOwnedDownColumns(geometry, participant, 4);
        EXPECT_EQ(whole.projection(WeightRole::MoEExpertDown).columns, 640);
        EXPECT_EQ(old.projection(WeightRole::MoEExpertDown).columns, 640);
        EXPECT_EQ(old.projection(WeightRole::MoEExpertDown).first_column, 0);
        EXPECT_EQ(old.projection(WeightRole::MoEExpertDown).rows, 640);
        EXPECT_EQ(old.movableProjections(), DeviceMoEProjectionSet::GateUp);
        EXPECT_FALSE(exportDeviceMoEGateUpWeightDescriptors(&untouched_engine, &untouched_engine, old, untouched));
        EXPECT_GT(untouched_engine.descriptor_queries, 0); // Same pure engine is actually queried for the old representation.
    }
    EXPECT_EQ(frontier, 640);
    // Geometry is independent of QFN dimensions and does not silently balance.
    const auto small = Ownership::withinExpertIntermediateSlices({3, 7, 11}, 1, {{0, 2}, {2, 9}});
    EXPECT_EQ(small.projection(WeightRole::MoEExpertDown).columns, 9);
}

/** @test Gaps, overlap, empty intervals and foreign full-partition identities reject. */
TEST(MoEIntermediateProjectionGeometry, RejectsMalformedPartitionsAndRetainsWholePartitionIdentity)
{
    const Ownership::Geometry geometry{8, 16, 640};
    const std::vector<std::vector<Ownership::IntermediateInterval>> invalid{
        {}, {{1, 639}}, {{0, 0}, {0, 640}}, {{0, -1}}, {{0, 641}},
        {{0, 128}, {127, 513}}, {{0, 128}, {129, 511}}, {{0, 639}},
        {{0, 640}, {640, 1}}, {{0, std::numeric_limits<int>::max()}}};
    for (const auto &intervals : invalid)
        EXPECT_THROW(Ownership::withinExpertIntermediateSlices(geometry, 0, intervals), std::invalid_argument);
    EXPECT_THROW(Ownership::withinExpertIntermediateSlices(geometry, -1, unequalIntervals()), std::invalid_argument);
    EXPECT_THROW(Ownership::withinExpertIntermediateSlices(geometry, 4, unequalIntervals()), std::invalid_argument);
    const auto first = Ownership::withinExpertIntermediateSlices(geometry, 0, unequalIntervals());
    const auto different_peers = Ownership::withinExpertIntermediateSlices(geometry, 0,
        {{0, 128}, {128, 64}, {192, 192}, {384, 256}});
    EXPECT_EQ(first.projection(WeightRole::MoEExpertDown), different_peers.projection(WeightRole::MoEExpertDown));
    EXPECT_FALSE(first == different_peers); // Same local dimensions are not complete capture identity.
    EXPECT_THROW(first.projection(WeightRole::LMHead), std::invalid_argument);
}

/** @test N views remain zero-copy, while a narrow K requires genuine compact source provenance. */
TEST(MoEIntermediateProjectionGeometry, SourceViewRejectsFullParentKReinterpretationAndNeighbourOrigins)
{
    const auto ownership = Ownership::withinExpertIntermediateSlices({8, 16, 640}, 1, unequalIntervals());
    const MoEExpertSourceView gate(std::array<size_t, 3>{16, 640, 8}, {});
    const auto gate_matrix = gate.matrix(7, WeightRole::MoEExpertGate, &ownership);
    EXPECT_EQ(gate_matrix.element_offset, (7u * 640 + 128) * 16);
    EXPECT_EQ(gate_matrix.rows, 128u);
    EXPECT_EQ(gate_matrix.columns, 16u);
    const MoEExpertSourceView full_down(std::array<size_t, 3>{640, 16, 8}, {});
    EXPECT_THROW(full_down.matrix(7, WeightRole::MoEExpertDown, &ownership), std::invalid_argument);
    const auto projection = ownership.projection(WeightRole::MoEExpertDown);
    const auto identity = compactSource(projection);
    const MoEExpertSourceView compact(std::array<size_t, 3>{128, 16, 2}, identity);
    const auto matrix = compact.matrix(7, WeightRole::MoEExpertDown, &ownership);
    EXPECT_EQ(matrix.element_offset, 16u * 128);
    EXPECT_EQ(matrix.rows, 16u);
    EXPECT_EQ(matrix.columns, 128u);
    EXPECT_EQ(matrix.source_identity.source_rows, 16u); // Explicit GGUF-to-GEMM conversion.
    EXPECT_EQ(matrix.source_identity.source_cols, 640u);
    EXPECT_EQ(matrix.source_identity.col_start, 128u);
    EXPECT_EQ(matrix.source_identity.col_count, 128u);
    EXPECT_EQ(matrix.source_identity.expert_ids, (std::vector<int>{7}));
    for (int mutation = 0; mutation < 7; ++mutation)
    {
        auto foreign = identity;
        switch (mutation)
        {
        case 0: foreign.row_start = 256; break;
        case 1: foreign.source_rows = 0; break;
        case 2: foreign.row_count = 0; break;
        case 3: foreign.inner_is_presliced = false; break;
        case 4: foreign.source_cols = 17; break;
        case 5: foreign.col_start = 1; break;
        case 6: foreign.source_cols = 0; break;
        }
        const auto resolve = [&] {
            const MoEExpertSourceView wrong(std::array<size_t, 3>{128, 16, 2}, foreign);
            return wrong.matrix(7, WeightRole::MoEExpertDown, &ownership);
        };
        EXPECT_THROW((void)resolve(), std::invalid_argument) << mutation;
    }
}

/** @test Native compact views retain the real original block address and byte extent. */
TEST(MoEIntermediateProjectionGeometry, CompactViewsPreserveEveryNativeFormatWithoutRepacking)
{
    const auto prove = [](const char *label, int quantum, const auto &create) {
        SCOPED_TRACE(label);
        const int k = 4 * quantum;
        const auto ownership = Ownership::withinExpertIntermediateSlices({8, 4, 20 * quantum}, 1,
            {{0, k}, {k, k}, {2 * k, k}, {3 * k, 8 * quantum}});
        const auto projection = ownership.projection(WeightRole::MoEExpertDown);
        // This is an authored already compact source fixture, not loader/runtime proof.
        std::shared_ptr<TensorBase> source(create(std::vector<size_t>{8, static_cast<size_t>(k)}, 77));
        const MoEExpertSourceView compact(std::array<size_t, 3>{static_cast<size_t>(k), 4, 2},
            compactSource(projection));
        const auto matrix = compact.matrix(7, WeightRole::MoEExpertDown, &ownership);
        const auto view = source->create_view({matrix.rows, matrix.columns}, matrix.element_offset);
        ASSERT_NE(view, nullptr);
        EXPECT_EQ(view->native_type(), source->native_type());
        const auto *expected = static_cast<const uint8_t *>(source->raw_data()) + source->size_bytes() / 2;
        EXPECT_EQ(view->raw_data(), expected);
        EXPECT_EQ(view->size_bytes(), source->size_bytes() / 2);
        EXPECT_EQ(std::memcmp(view->raw_data(), expected, view->size_bytes()), 0);
    };
    for (const auto &format : quantizedVerifierFormats())
        prove(format.label, format.source_is_superblock ? 256 : 32, format.create);
    prove("FP32", 8, [](const auto &shape, uint32_t seed) {
        return TestTensorFactory::createFP32Random(shape, -1.f, 1.f, seed);
    });
    prove("FP16", 8, [](const auto &shape, uint32_t seed) {
        return TestTensorFactory::createFP16Random(shape, -1.f, 1.f, seed);
    });
    prove("BF16", 8, [](const auto &shape, uint32_t seed) {
        return TestTensorFactory::createBF16Random(shape, -1.f, 1.f, seed);
    });
}

/** @test Logical physical geometry and work retain local K and all E, without a second TP quotient. */
TEST(MoEIntermediateProjectionGeometry, SizingAndWorkUseExactLocalNKAndFullExpertInventory)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticMoEArch();
    profile.n_layers = 1;
    profile.expert_count = 512;
    profile.d_model = 2560;
    profile.expert_feed_forward_length = 640;
    const size_t elements = 512u * 2560 * 640;
    const std::array<TensorSizeInfo, 3> tensors{{
        {"blk.0.ffn_gate_exps.weight", 4 * elements, "F32", elements, 2560, 0},
        {"blk.0.ffn_up_exps.weight", 4 * elements, "F32", elements, 2560, 0},
        {"blk.0.ffn_down_exps.weight", 4 * elements, "F32", elements, 640, 0}}};
    const std::array roles{WeightRole::MoEExpertGate, WeightRole::MoEExpertUp, WeightRole::MoEExpertDown};
    const WeightShardGeometryResolver full(profile, DeviceId::cpu());
    for (int participant = 0; participant < 4; ++participant)
    {
        const auto ownership = Ownership::withinExpertIntermediateSlices({512, 2560, 640}, participant, unequalIntervals());
        const WeightShardGeometryResolver resolver(profile, DeviceId::cpu(), participant, 4);
        const auto operand = [&](size_t i) {
            return PlanningWeightOperand{tensors[i].name, roles[i], 0, tensors[i].quant_type,
                ModelPreparedWeightRepresentation::SourceNative, full.resolve(tensors[i], 1)};
        };
        const PlanningRoutedExpertWeightWork work{
            .layer = 0, .expert_count = 512, .routes_per_token = 10,
            .gate_up_down = {operand(0), operand(1), operand(2)},
            .execution_shares = {PlanningExpertExecutionShare(PlanningExpertExecution::ReplicatedExperts, 512)},
            .projection_ownership = ownership};
        for (size_t i = 0; i < roles.size(); ++i)
        {
            const auto projection = ownership.projection(roles[i]);
            const WeightShardMatrix local{static_cast<size_t>(projection.rows),
                static_cast<size_t>(projection.columns), 512};
            for (const size_t owned : {0u, 128u, 512u})
            {
                const auto resolved = resolver.resolve(tensors[i], ownership, owned);
                ASSERT_TRUE(resolved.matrix());
                EXPECT_EQ(*resolved.matrix(), local);
                EXPECT_EQ(resolved.elements(), local.rows * local.columns * 512);
            }
            EXPECT_EQ(work.projectionMatrix(roles[i]), (WeightShardMatrix{local.rows, local.columns, 1}));
            EXPECT_DOUBLE_EQ(work.projectionExpectation(roles[i], 3).routed_rows, 30);
            EXPECT_DOUBLE_EQ(work.projectionExpectation(roles[i], 0).routed_rows, 0);
        }
    }
}

/** @test Existing prepared adoption rejects a foreign equal-shape K interval. */
TEST(MoEIntermediateProjectionGeometry, PreparedStoreRetainsOriginalLocalInterval)
{
    using Factory = llaminar::v2::kernels::KernelFactory;
    FP32Tensor original(std::vector<size_t>{4, 128});
    FP32Tensor replacement(std::vector<size_t>{4, 128});
    PreparedWeightStore store(ModelContextId{99});
    const auto ownership = Ownership::withinExpertIntermediateSlices({8, 4, 640}, 1, unequalIntervals());
    const MoEExpertSourceView source(std::array<size_t, 3>{128, 4, 2},
        compactSource(ownership.projection(WeightRole::MoEExpertDown)));
    WeightBinding binding;
    binding.binding_id = 10;
    binding.identity = makeSourceWeightIdentity("blk.0.ffn_down_exps.weight", ModelContextId{99}, 10);
    binding.tensor = &original;
    binding.immutable = true;
    binding.slice = source.matrix(7, WeightRole::MoEExpertDown, &ownership).source_identity;
    auto handle = std::make_shared<Factory::PreparedGemmHandle>();
    handle->tensor = &original;
    handle->device_id = DeviceId::cpu();
    handle->kind = Factory::GemmPreparationKind::FLOATING_POINT;
    handle->prepared_weights = std::make_shared<Factory::PreparedGemmWeights>();
    handle->prepared_weights->kind = handle->kind;
    store.registerPreparedGemmHandle(binding, PreparedWeightKind::CpuPackedGemm, DeviceId::cpu(), std::move(handle));
    for (int mutation = 0; mutation < 4; ++mutation)
    {
        auto requested = binding;
        requested.binding_id = static_cast<uint64_t>(20 + mutation);
        requested.tensor = &replacement;
        requested.prepared = PreparedWeightRef{ModelContextId{99}, requested.binding_id,
            PreparedWeightKind::CpuPackedGemm, DeviceId::cpu()};
        switch (mutation)
        {
        case 0: requested.slice.col_start = 256; break;
        case 1: requested.slice.source_cols = 768; break;
        case 2: requested.slice.expert_ids = {6}; break;
        case 3: break;
        }
        EXPECT_EQ(store.adoptPreparedGemmForBinding(requested, DeviceId::cpu()), mutation == 3);
    }
}

/** @test Static geometry cannot bypass source-bound preparation through legacy registry APIs. */
TEST(MoEIntermediateProjectionGeometry, RegistryRejectsStaticProjectionWithoutOriginalSource)
{
    const auto ownership = Ownership::withinExpertIntermediateSlices({8, 16, 640}, 0, unequalIntervals());
    const auto different_peers = Ownership::withinExpertIntermediateSlices({8, 16, 640}, 0,
        {{0, 128}, {128, 64}, {192, 192}, {384, 256}});
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        ExpertGemmRegistry registry;
        auto engine = std::make_shared<GeometryEngine>();
        for (const auto &partition : {ownership, different_peers})
        {
            EXPECT_THROW(registry.registerEngineForParticipant("original_domain", device, 3, 0, 0, 7,
                ExpertGemmRegistry::WeightRole::DOWN, engine.get(), engine, partition), std::invalid_argument);
            EXPECT_THROW(registry.registerEngineForDomain("original_domain", device, 0, 7,
                ExpertGemmRegistry::WeightRole::DOWN, engine.get(), engine, partition), std::invalid_argument);
            EXPECT_EQ(registry.size(), 0u);
            EXPECT_EQ(engine->descriptor_queries, 0);
        }
    }
}
} // namespace llaminar2::test

namespace llaminar2::test
{
/**
 * @brief Compare admission against the persistent bytes materialized by the weight pool.
 *
 * Use the same typed metadata declaration as the loader on each backend,
 * including a source column slice that starts inside a superblock. The mock
 * allocation has no staging, so every counted byte belongs to the live slot.
 */
TEST(MoEIntermediateProjectionGeometry, PreparedPoolLayoutsMatchActualPoolPlans)
{
    using Layout = GPUPreparedWeightPoolLayout;
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        SCOPED_TRACE(device.toString());
        MockBackend backend(device.type);
        for (const auto &entry : native_quantised_formats::kAllSourceFormats)
        {
            const auto &source = *entry.metadata;
            const auto format = ExpertWeightFormat::nativeQuantised(
                {source.codebook_id, source.is_superblock, true});
            for (const int n : {1, 128, 256, 640})
            for (const int k : {256, 512, 2560})
            for (const auto layout : {Layout::SourceNative, Layout::MigrationReusable})
            for (const uint8_t phase : {0, 7})
            {
                const auto coded = gpuPreparedWeightCodedDeclaration(source, layout, device, phase);
                if (phase && !coded)
                    continue;
                SCOPED_TRACE(std::string(entry.quant_type));
                SCOPED_TRACE(n);
                SCOPED_TRACE(k);
                SCOPED_TRACE(static_cast<int>(layout));
                SCOPED_TRACE(static_cast<int>(phase));
                const auto physical = gpuPreparedWeightPoolAllocation(source, layout);
                WeightVRAMPool pool;
                pool.planWeight("original", n, k, physical.payload_bytes_per_block,
                    physical.has_mins, physical.has_emins,
                    nativeQuantisedScalePlaneWidth(canonicalDeviceVnniCodebookId(source)), 0, {}, coded);
                ASSERT_TRUE(pool.allocate(&backend, device.ordinal));
                const auto geometry = resolveExpertPreparedProjectionMemoryGeometry(n, k, format, layout, phase);
                EXPECT_EQ(geometry.gpu_live_bytes, backend.getTotalAllocatedBytes());
                EXPECT_EQ(pool.totalPlannedBytes(), backend.getTotalAllocatedBytes());
                EXPECT_EQ(geometry.cpu_bytes,
                    resolveExpertPreparedProjectionMemoryGeometry(n, k, format).cpu_bytes);
                if (layout == Layout::MigrationReusable && phase == 0)
                    EXPECT_EQ(geometry.gpu_live_bytes,
                        resolveExpertPreparedProjectionMemoryGeometry(n, k, format).gpu_live_bytes);
            }
        }
        for (const auto type : {TensorType::FP16, TensorType::BF16, TensorType::FP32})
        for (const auto layout : {Layout::SourceNative, Layout::MigrationReusable})
        {
            const auto format = ExpertWeightFormat::floating(type);
            WeightVRAMPool pool;
            constexpr int n = 3, k = 33; // Odd raw extent requires end-of-allocation padding.
            pool.planRawWeight("original", n, k, size_t{n} * k * format.floatingElementBytes());
            ASSERT_TRUE(pool.allocate(&backend, device.ordinal));
            EXPECT_EQ(resolveExpertPreparedProjectionMemoryGeometry(n, k, format, layout).gpu_live_bytes,
                backend.getTotalAllocatedBytes());
            EXPECT_EQ(pool.totalPlannedBytes(), backend.getTotalAllocatedBytes());
            EXPECT_THROW((void)resolveExpertPreparedProjectionMemoryGeometry(n, k, format,
                static_cast<Layout>(99)), std::invalid_argument);
        }
    }
    EXPECT_THROW((void)resolveExpertPreparedProjectionMemoryGeometry(128, 256,
        ExpertWeightFormat::nativeQuantised({native_quantised_formats::Q5_0.codebook_id, false, true}),
        static_cast<Layout>(99)), std::invalid_argument);
}

/**
 * @test Q2_0 (64-element source block) partitions cleanly on K32 cuts ([160x4] for F=640, TP=4),
 *       resolves minimal 64-element covers, and packs byte-identically to the whole tensor.
 */
TEST(MoEIntermediateProjectionGeometry, Q2_0PreparedK32IntermediateShardingBalancesAndMatchesWholePack)
{
    const auto q2_0 = ExpertWeightFormat::nativeQuantised(
        {native_quantised_formats::Q2_0.codebook_id, native_quantised_formats::Q2_0.is_superblock, true});
    const auto q4_k = ExpertWeightFormat::nativeQuantised(
        {native_quantised_formats::Q4_K.codebook_id, native_quantised_formats::Q4_K.is_superblock, true});
    MoEOverlayLayerWeightManifest manifest{};
    manifest.layer_idx = 0;
    manifest.projections = {{
        {.projection = ExpertTierWeightProjection::Gate, .N = 640, .K = 2560, .format = q4_k},
        {.projection = ExpertTierWeightProjection::Up, .N = 640, .K = 2560, .format = q4_k},
        {.projection = ExpertTierWeightProjection::Down, .N = 2560, .K = 640, .format = q2_0},
    }};
    EXPECT_TRUE(MoEExpertShardCohort::supportsIntermediateDegree(640, q2_0, 4, true));
    EXPECT_TRUE(MoEExpertShardCohort::supportsIntermediateDegree(640, q2_0, 4, false));
    EXPECT_FALSE(MoEExpertShardCohort::supportsIntermediateDegree(160, q2_0, 4, true)); // Whole source must respect 64-elem block.
    const auto cpu_cuts = MoEExpertShardCohort::balancedIntervals(manifest, 4);
    ASSERT_EQ(cpu_cuts.size(), 4u);
    for (int p = 0; p < 4; ++p)
    {
        EXPECT_EQ(cpu_cuts[p].first_column, p * 160);
        EXPECT_EQ(cpu_cuts[p].columns, 160);
    }
    for (int rot = 0; rot < 4; ++rot)
    {
        const auto gpu_cuts = MoEExpertShardCohort::gpuIntervals(manifest, 4, rot, 32);
        EXPECT_EQ(gpu_cuts, cpu_cuts) << "rotation=" << rot;
    }

    // Arena geometry for Q2_0 F=640 TP=4 shrinks routed scratch from 192 to 160.
    ModelMemoryProfile profile;
    profile.architecture = "qwen4exp";
    profile.n_layers = 1;
    profile.d_model = 2560;
    profile.expert_count = 512;
    profile.expert_used_count = 10;
    profile.expert_feed_forward_length = 640;
    const auto add_tensor = [&](const char *name, const char *fmt, size_t n, size_t k, size_t e) {
        profile.tensors.push_back({.name = name, .quant_type = fmt, .elements = n * k * e, .K = k, .layer_index = 0});
    };
    add_tensor("blk.0.ffn_gate_exps.weight", "Q4_K", 640, 2560, 512);
    add_tensor("blk.0.ffn_up_exps.weight", "Q4_K", 640, 2560, 512);
    add_tensor("blk.0.ffn_down_exps.weight", "Q2_0", 2560, 640, 512);
    add_tensor("blk.0.ffn_gate_shexp.weight", "Q8_0", 640, 2560, 1);
    add_tensor("blk.0.ffn_up_shexp.weight", "Q8_0", 640, 2560, 1);
    add_tensor("blk.0.ffn_down_shexp.weight", "Q8_0", 2560, 640, 1);
    for (int p = 0; p < 4; ++p)
    {
        DeviceShardingAssignment shared{};
        shared.local_rank = p;
        shared.device = DeviceId::rocm(p);
        shared.d_ff_start = p * 160;
        shared.d_ff_count = 160;
        const auto arena = MoEIntermediateShardArenaGeometry::resolve(
            profile, 4, p, shared, 0, 0, GPUExpertIntermediateTiling::BalancedNativeK32);
        EXPECT_EQ(arena.routedIntermediate(), 160);
    }

    // Minimal 64-elem encoded covers & CPU writer K32 packing match whole-tensor pack byte-for-byte.
    constexpr size_t N = 67, K = 640, E = 2;
    const NativeWeightSourceGeometry q2_geom{
        .original_shape = {K, N, E},
        .original_type = TensorType::Q2_0,
        .native_group_elements = Q2_0Block::BLOCK_SIZE,
        .native_group_bytes = sizeof(Q2_0Block)};
    std::vector<uint8_t> raw(N * (K / Q2_0Block::BLOCK_SIZE) * sizeof(Q2_0Block));
    auto *blocks = reinterpret_cast<Q2_0Block *>(raw.data());
    for (size_t row = 0; row < N; ++row)
    {
        for (size_t b = 0; b < K / Q2_0Block::BLOCK_SIZE; ++b)
        {
            auto &blk = blocks[row * (K / Q2_0Block::BLOCK_SIZE) + b];
            blk.d = fp32_to_fp16(0.125f * static_cast<float>(1 + ((row * 7 + b * 3) % 13)));
            for (size_t j = 0; j < 16; ++j)
                blk.qs[j] = static_cast<uint8_t>((row * 31 + b * 17 + j * 11 + 5) & 0xFFu);
        }
    }
    const auto whole_tensor = std::make_shared<Q2_0Tensor>(std::vector<size_t>{N, K}, raw);
    const cpu::native_quantised::CPUNativeQuantisedGemmKernel whole_kernel(whole_tensor.get());
    const auto &whole_packed = whole_kernel.packedWeights();

    // Superblocks (Q4_K) still reject sub-256 cuts.
    const NativeWeightSourceGeometry q4k_geom{
        .original_shape = {K, N, E},
        .original_type = TensorType::Q4_K,
        .native_group_elements = 256,
        .native_group_bytes = sizeof(Q4_KBlock)};
    WeightRequirement bad_req{};
    bad_req.canonical_name = "blk.0.ffn_down_exps.weight";
    bad_req.role = WeightRole::MoEExpertDown;
    bad_req.slice = {.source_rows = K, .source_cols = N, .row_start = 0, .row_count = 160,
        .col_start = 0, .col_count = N, .expert_start = 0, .expert_count = E, .inner_is_presliced = true};
    EXPECT_THROW((void)projectNativeWeightSource(bad_req, q4k_geom), std::invalid_argument);

    // TP=2 aligned [0,320) / [320,320) keeps columns absent (already 64-elem aligned).
    for (const size_t start : {size_t(0), size_t(320)})
    {
        WeightRequirement tp2{};
        tp2.canonical_name = "blk.0.ffn_down_exps.weight";
        tp2.role = WeightRole::MoEExpertDown;
        tp2.slice = {.source_rows = K, .source_cols = N, .row_start = start, .row_count = 320,
            .col_start = 0, .col_count = N, .expert_start = 0, .expert_count = E, .inner_is_presliced = true};
        const auto projs = projectNativeWeightSource(tp2, q2_geom);
        ASSERT_EQ(projs.size(), E);
        EXPECT_FALSE(projs.front().columns.has_value());
        EXPECT_EQ(projs.front().range.first_column, start);
        EXPECT_EQ(projs.front().range.columns, 320u);
    }

    // Check CPU preparation memory/staging quotes accept K=160 for Q2_0.
    const auto mem_q2 = CPUWeightPreparationMemory::sourceNative("Q2_0", N, 160);
    EXPECT_GT(mem_q2.persistent_bytes, 0u);
    const auto quote_q2 = quoteCPUWeightPreparation(TensorType::Q2_0, N, 160,
        WeightPrecision::NATIVE, CPUWeightConsumer::PreparedGemm);
    ASSERT_TRUE(quote_q2.has_value());
    EXPECT_EQ(quote_q2->maximum_units, N * 3u); // Minimal 64-elem cover for K=160 is 192 = 3 blocks/row.

    const std::array<size_t, 4> expected_cover_start{0, 128, 320, 448};
    const std::array<int, 4> expected_first_col{0, 32, 0, 32};
    for (int p = 0; p < 4; ++p)
    {
        WeightRequirement req{};
        req.canonical_name = "blk.0.ffn_down_exps.weight";
        req.role = WeightRole::MoEExpertDown;
        req.slice = {.source_rows = K, .source_cols = N,
            .row_start = static_cast<size_t>(p * 160), .row_count = 160,
            .col_start = 0, .col_count = N,
            .expert_start = 0, .expert_count = 1, .expert_ids = {0}, .inner_is_presliced = true};
        const auto projs = projectNativeWeightSource(req, q2_geom);
        ASSERT_EQ(projs.size(), 1u);
        const auto &proj = projs.front();
        ASSERT_TRUE(proj.columns.has_value());
        EXPECT_EQ(proj.range.first_column, expected_cover_start[p]);
        EXPECT_EQ(proj.range.columns, 192u);
        EXPECT_EQ(proj.range.native_row_bytes, 3u * sizeof(Q2_0Block));
        EXPECT_EQ(proj.columns->sourceColumns(), 192);
        EXPECT_EQ(proj.columns->firstColumn(), expected_first_col[p]);
        EXPECT_EQ(proj.columns->columns(), 160);
        EXPECT_EQ(proj.logicalFirstColumn(), static_cast<size_t>(p * 160));
        EXPECT_EQ(proj.finalColumns(), 160u);

        // Stream both as full-row cover windows and as single-64-elem-block strips.
        for (const size_t window_cap : {proj.range.nativeBytes(), sizeof(Q2_0Block)})
        {
            SCOPED_TRACE(::testing::Message() << "shard=" << p << " window_cap=" << window_cap);
            CPUPreparedWeightSource src{
                .original = proj.original,
                .range = proj.range,
                .matrix_count = 1,
                .destination_precision = WeightPrecision::NATIVE,
                .consumer = CPUWeightConsumer::PreparedGemm,
                .columns = proj.columns};
            auto writer = CPUPreparedWeightWriter::begin(src, CPUWeightStoragePlacement::local());
            const auto staging = writer->stagingRequest();
            ASSERT_TRUE(staging.has_value());
            EXPECT_EQ(staging->maximum_units, N * 3u);
            std::vector<std::byte> scratch(N * 3u * staging->scratch_bytes_per_unit + 64u);
            const size_t full_row_bytes = (K / Q2_0Block::BLOCK_SIZE) * sizeof(Q2_0Block);
            forEachNativeWeightSourceWindow(proj.original, proj.range, window_cap,
                [&](const NativeWeightSourceWindow &w) {
                    std::vector<std::byte> buf(w.nativeBytes());
                    const size_t col_off = (w.first_column / Q2_0Block::BLOCK_SIZE) * sizeof(Q2_0Block);
                    for (size_t r = 0; r < w.rows; ++r)
                    {
                        std::memcpy(buf.data() + r * w.native_row_bytes,
                            raw.data() + (w.first_row + r) * full_row_bytes + col_off,
                            w.native_row_bytes);
                    }
                    const size_t scratch_off = (64u - (reinterpret_cast<uintptr_t>(scratch.data()) & 63u)) & 63u;
                    const size_t needed = (w.rows * (w.columns / Q2_0Block::BLOCK_SIZE)) * staging->scratch_bytes_per_unit;
                    writer->append(w, buf, std::span<std::byte>(scratch).subspan(scratch_off, needed));
                });
            auto result = writer->finish();
            ASSERT_NE(result.kernel, nullptr);
            auto *shard_kernel = dynamic_cast<const cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(result.kernel.get());
            ASSERT_NE(shard_kernel, nullptr);
            const auto &shard_packed = shard_kernel->packedWeights();
            EXPECT_EQ(shard_packed.N, static_cast<int>(N));
            EXPECT_EQ(shard_packed.K, 160);
            EXPECT_EQ(shard_packed.blocks_per_row, 5);
            const int chunks = shard_packed.N_padded / 64;
            for (int c = 0; c < chunks; ++c)
            {
                for (int b = 0; b < 5; ++b)
                {
                    const auto *shard_blk = shard_packed.native_interleaved.data() + shard_packed.blockOffset(c, b);
                    const auto *whole_blk = whole_packed.native_interleaved.data() + whole_packed.blockOffset(c, p * 5 + b);
                    EXPECT_EQ(std::memcmp(shard_blk, whole_blk, shard_packed.interleaved_block_stride), 0)
                        << "shard=" << p << " chunk=" << c << " block=" << b;
                }
            }
        }
    }
}

TEST(MoEIntermediateProjectionGeometry, Q2_0BoundedGPUExpertSourceStaticRegistryValidatesMinimalK32Cover)
{
    /** @brief Metadata-only Q2_0 engine exposing exact prepared dimensions/identity without GPU memory. */
    class MockQ2_0PreparedEngine final : public ITensorGemm
    {
    public:
        MockQ2_0PreparedEngine(int n, int k) : n_(n), k_(k) {}
        bool weights_converted() const override { return true; }
        int get_n() const override { return n_; }
        int get_k() const override { return k_; }
        bool exportNativeQuantisedMatrixDesc(DeviceNativeQuantisedMatrixDesc &out) override
        {
            out = {};
            out.n = n_;
            out.k = k_;
            out.blocks_per_row = static_cast<uint32_t>(k_ / 32);
            out.allocation_payload_bytes_per_block = 8;
            out.codebook_id = kNativeQuantisedQ2_0Codebook;
            out.payload = reinterpret_cast<const uint8_t *>(uintptr_t{0x1000});
            out.scales = reinterpret_cast<const void *>(uintptr_t{0x2000});
            out.source_identity_present = 1;
            out.source_codebook_id = kNativeQuantisedQ2_0Codebook;
            out.source_is_superblock = 0;
            return true;
        }
        bool exportNativeQuantisedSourceIdentity(NativeQuantisedSourceIdentity &out) const override
        {
            out = {.codebook_id = kNativeQuantisedQ2_0Codebook, .is_superblock = false, .present = true};
            return true;
        }
        bool supports_device(int) const override { return true; }
        bool multiply_tensor(const TensorBase *, TensorBase *, int, int, int,
            bool, float, float, const TensorBase *, const IMPIContext *, int,
            DeviceWorkspaceManager *, int) override { return false; }
    private:
        int n_;
        int k_;
    };

    constexpr Ownership::Geometry geometry{8, 256, 640};
    constexpr std::array<WeightRole, 3> roles{
        WeightRole::MoEExpertGate, WeightRole::MoEExpertUp, WeightRole::MoEExpertDown};
    constexpr std::array<const char *, 3> names{
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"};
    const std::vector<Ownership::IntermediateInterval> tp4_intervals{
        {0, 160}, {160, 160}, {320, 160}, {480, 160}};
    const std::array<size_t, 4> expected_cover_start{0, 128, 320, 448};
    const std::array<int, 4> expected_first_col{0, 32, 0, 32};

    PlanningGGUFFixture file(true, false, PlanningGGUFFixture::sourceType(TensorType::Q2_0), 640);
    MockMPIContext mpi;
    TensorFactory factory(mpi);
    ModelLoader loader(&factory);
    ASSERT_TRUE(loader.loadModel(file.path()));

    auto makePlan = [&](const Ownership &ownership, DeviceId device) {
        WeightPlan plan(InferenceStrategy{.model_id = ModelContextId{9201}},
            PhysicalMemoryOwner::RoutedExpertWeights);
        for (size_t role = 0; role < roles.size(); ++role)
        {
            WeightRequirement req;
            req.canonical_name = names[role];
            req.role = roles[role];
            req.derivation = WeightDerivationKind::ExpertSlice;
            req.layer = 0;
            req.lookup_device = DeviceId::cpu();
            req.target_device = device;
            req.bypass_tensor_parallel = true;
            req.tp_rank_or_device_index = ownership.participant();
            req.overlay_domain = "static_q2_0_k32";
            req.overlay_participant_world_rank = 0;
            req.overlay_participant_index = ownership.participant();
            req.host_policy = WeightHostPolicy::RequiredUntilGraphMaterialized;
            req.projection_ownership = ownership;
            plan.add(std::move(req));
        }
        return plan;
    };

    for (const auto device : {DeviceId::rocm(0), DeviceId::cuda(0)})
    {
        for (int p = 0; p < 4; ++p)
        {
            SCOPED_TRACE(::testing::Message() << device.to_string() << " shard=" << p);
            WeightManager manager(loader);
            const auto ownership = Ownership::withinExpertIntermediateSlices(geometry, p, tp4_intervals);
            const auto parents = manager.materialize(makePlan(ownership, device));
            const auto frozen = parents.projectedExpertMatrices();
            ASSERT_EQ(frozen.bindings().size(), size_t(geometry.experts * 3));

            const auto scope = ExpertGemmRegistry::staticProjectionScope(frozen.bindings().front());
            ExpertGemmRegistry registry;
            EXPECT_FALSE(registry.acquireStaticProjectionLayer(scope, ownership, frozen.bindings()).has_value());

            for (const auto &binding : frozen.bindings())
            {
                EXPECT_NO_THROW(ExpertGemmRegistry::validateStaticProjectionSource(binding));
                const auto *bounded = dynamic_cast<const BoundedGPUExpertSource *>(binding.tensor);
                ASSERT_NE(bounded, nullptr);
                if (binding.identity.role == WeightRole::MoEExpertDown)
                {
                    ASSERT_TRUE(bounded->columns().has_value());
                    EXPECT_EQ(bounded->shape(), (std::vector<size_t>{256u, 160u}));
                    EXPECT_EQ(bounded->sourceBytes(), 256u * 3u * sizeof(Q2_0Block));
                    EXPECT_EQ(bounded->matrixSource().range.first_column, expected_cover_start[p]);
                    EXPECT_EQ(bounded->matrixSource().range.columns, 192u);
                    EXPECT_EQ(bounded->columns()->sourceColumns(), 192);
                    EXPECT_EQ(bounded->columns()->firstColumn(), expected_first_col[p]);
                    EXPECT_EQ(bounded->columns()->columns(), 160);
                }
                else
                {
                    EXPECT_FALSE(bounded->columns().has_value());
                }
                auto engine = std::make_shared<MockQ2_0PreparedEngine>(
                    static_cast<int>(binding.tensor->shape()[0]),
                    static_cast<int>(binding.tensor->shape()[1]));
                EXPECT_NO_THROW(registry.registerStaticProjection(binding, engine.get(), engine));
            }

            const auto acquired = registry.acquireStaticProjectionLayer(scope, ownership, frozen.bindings());
            ASSERT_TRUE(acquired.has_value());
            ASSERT_EQ(acquired->experts.size(), size_t(geometry.experts));
            for (const auto &triplet : acquired->experts)
            {
                ASSERT_TRUE(triplet.complete());
                EXPECT_EQ(triplet.gate->get_n(), 160);
                EXPECT_EQ(triplet.gate->get_k(), 256);
                EXPECT_EQ(triplet.up->get_n(), 160);
                EXPECT_EQ(triplet.up->get_k(), 256);
                EXPECT_EQ(triplet.down->get_n(), 256);
                EXPECT_EQ(triplet.down->get_k(), 160);
            }

            // Mismatched ownership interval must still be rejected by static source validation.
            if (p == 0)
            {
                auto tampered = frozen.bindings().back(); // Down binding for shard 0
                ASSERT_EQ(tampered.identity.role, WeightRole::MoEExpertDown);
                tampered.projection_ownership = Ownership::withinExpertIntermediateSlices(
                    geometry, 0, {{0, 128}, {128, 128}, {256, 192}, {448, 192}});
                EXPECT_THROW(ExpertGemmRegistry::validateStaticProjectionSource(tampered), std::invalid_argument);
            }
        }

        // 64-element-aligned TP=2 [0,320)/[320,320) keeps columns absent and validates cleanly.
        WeightManager tp2_manager(loader);
        const auto tp2_own = Ownership::withinExpertIntermediateSlices(geometry, 1, {{0, 320}, {320, 320}});
        const auto tp2_frozen = tp2_manager.materialize(makePlan(tp2_own, device)).projectedExpertMatrices();
        for (const auto &binding : tp2_frozen.bindings())
        {
            EXPECT_NO_THROW(ExpertGemmRegistry::validateStaticProjectionSource(binding));
            const auto *bounded = dynamic_cast<const BoundedGPUExpertSource *>(binding.tensor);
            ASSERT_NE(bounded, nullptr);
            EXPECT_FALSE(bounded->columns().has_value());
        }
    }
}
} // namespace llaminar2::test
