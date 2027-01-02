/**
 * @file Test__DeepSeekV4TensorParallelWeights.cpp
 * @brief Device-free qualification of native DSV4 TP sources and CPU/PMA retention.
 *
 * The original file is loaded by ModelLoader and materialized by WeightManager.
 * Synthetic endpoint IDs exercise weight metadata only; no accelerator or
 * remote participant is initialized. The CPU final-root test owns one real host
 * allocator and retires it only after the prepared Store releases the claims.
 */
#include "utils/DeepSeekV4TensorParallelFixture.h"
#include "loaders/PreparedWeightStore.h"
#include "loaders/WeightManager.h"
#include "models/deepseek4/DeepSeekV4PlanningGeometry.h"
#include "models/deepseek4/DeepSeekV4Schema.h"
#include "models/deepseek4/DeepSeekV4TensorParallelGeometry.h"
#include "planning/ModelMemoryProfile.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "planning/RankMemoryPlanInputs.h"
#include "loaders/GPUVramPreflight.h"
#include "loaders/BoundedGPUExpertSource.h"
#include "planning/WeightMemoryEstimator.h"
#include "planning/WeightShardGeometry.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/TensorSlice.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <set>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
constexpr DeepSeekV4FixtureAttentionWidths kWidths{64, 16, 128, 256, 8, 256, 2, 64};
// All serializable GGUF dense projection encodings. Q8_1 is an internal
// preparation format, and I32 is a routing-table operand, not a projection.
using GG = GGUFTensorType;
constexpr auto kSourceTypes = std::to_array<GG>({GG::F32, GG::F16, GG::BF16,
    GG::Q4_0, GG::Q4_1, GG::Q5_0, GG::Q5_1, GG::Q8_0, GG::Q2_K, GG::Q3_K,
    GG::Q4_K, GG::Q5_K, GG::Q6_K, GG::Q8_K, GG::IQ2_XXS, GG::IQ2_XS,
    GG::IQ3_XXS, GG::IQ1_S, GG::IQ4_NL, GG::IQ3_S, GG::IQ2_S,
    GG::IQ4_XS, GG::IQ1_M, GG::MXFP4, GG::Q2_0});

/** @return One filtered original planning inventory for a fixture's actually read operands. */
ModelMemoryProfile sourceProfile(ModelLoader &loader, std::span<const DeepSeekV4FixtureOperand> selected)
{
    auto profile = ModelMemoryProfile::fromGGUF(*loader.ggufDirectory());
    std::erase_if(profile.tensors, [&](const auto &t) {
        return std::none_of(selected.begin(), selected.end(), [&](const auto &s) { return s.name == t.name; });
    });
    return profile;
}

/** @return Endpoints for a metadata-only CUDA ownership plan, never GPU execution. */
std::vector<DeviceId> declarationMembers(int width)
{
    std::vector<DeviceId> devices;
    for (int i = 0; i < width; ++i) devices.push_back(DeviceId::cuda(2 * i + 1));
    return devices;
}

/** @brief Compare actual compact bytes against the original file's independent native-block recipe. */
void expectExactPayload(const TensorBase &tensor, const GGUFTensorInfo &source,
                        size_t n0, size_t n, size_t k0, size_t k)
{
    const bool vector = source.dimensions.size() == 1;
    const auto shape = vector ? std::vector<size_t>{k} : std::vector<size_t>{n,k};
    ASSERT_EQ(tensor.shape(), shape);
    ASSERT_EQ(tensor.native_type(), ggufToTensorType(source.type));
    const size_t group = std::max(size_t(1), source.getBlockSize()), bytes = source.getTypeSize();
    const auto payload = n * (k / group) * bytes;
    std::vector<std::byte> recorded;
    const auto *actual = static_cast<const uint8_t *>(tensor.raw_data());
    if (const auto *bounded = boundedGPUWeightSource(tensor))
    {
        // Observe what the existing upload ring would actually read from disk.
        ASSERT_EQ(tensor.size_bytes(),0u);
        ASSERT_EQ(actual,nullptr);
        ASSERT_EQ(bounded->sourceBytes(),payload);
        recorded.resize(payload);
        bounded->source()->read(bounded->sourceOffset(),recorded);
        actual = reinterpret_cast<const uint8_t *>(recorded.data());
    }
    else
    {
        ASSERT_EQ(tensor.size_bytes(),payload);
        ASSERT_NE(actual,nullptr);
    }
    std::vector<uint8_t> expected(bytes);
    for (size_t r = 0; r < n; ++r)
        for (size_t b = 0; b < k / group; ++b)
        {
            DeepSeekV4TensorParallelFile::blockBytes(source.type, n0 + r, k0 / group + b, expected);
            ASSERT_EQ(std::memcmp(actual, expected.data(), bytes), 0) << "original row " << n0 + r << ", native block " << k0 / group + b;
            actual += bytes;
        }
}
} // namespace

TEST(DeepSeekV4TensorParallelWeights, ExactSchemaDoesNotShardIndexerOrLatent)
{
    const auto schema = DeepSeekV4SchemaFactory().getWeightShardingConfig();
    using Mode = WeightShardingMode;
    using Dim = WeightDimensionType;
    EXPECT_EQ(schema.getModeAndDimension(std::string(kDSV4Query)), (std::pair{Mode::ColumnParallel, Dim::DeepSeekV4QueryRows}));
    EXPECT_EQ(schema.getModeAndDimension(std::string(kDSV4Sinks)), (std::pair{Mode::ColumnParallel, Dim::DeepSeekV4SinkElements}));
    EXPECT_EQ(schema.getModeAndDimension(std::string(kDSV4Grouped)), (std::pair{Mode::ColumnParallel, Dim::DeepSeekV4GroupedRows}));
    EXPECT_EQ(schema.getModeAndDimension(std::string(kDSV4Output)), (std::pair{Mode::InputParallel, Dim::DeepSeekV4OutputColumns}));
    for (const auto name : {kDSV4Indexer,kDSV4Latent,kDSV4Compressor,
                           std::string_view{"blk.1.attn_q_a.weight"}, std::string_view{"blk.1.attn_q_a_norm.weight"},
                           std::string_view{"blk.1.attn_q_b.weight.extra"}, std::string_view{"blk.invalid.attn_output_b.weight"}})
        EXPECT_EQ(schema.getModeAndDimension(std::string(name)), (std::pair{Mode::Replicate, Dim::None})) << name;
}

TEST(DeepSeekV4TensorParallelWeights, OriginalBlockBytesAndSourceIntervalsAgreeWithBOM)
{
    std::set<std::string_view> quantised;
    for (const auto type : kSourceTypes)
    {
        SCOPED_TRACE(tensorTypeName(ggufToTensorType(type)));
        if (const auto name = tensorTypeName(ggufToTensorType(type)); native_quantised_formats::forQuantType(name))
            quantised.insert(name);
        const std::array selected{DeepSeekV4FixtureOperand{kDSV4Query,type},
            DeepSeekV4FixtureOperand{kDSV4Output,type}};
        const DeepSeekV4TensorParallelFile file(kWidths, selected);
        ModelLoader loader;
        loader.setUseMmap(static_cast<unsigned>(type) % 2 == 0);
        ASSERT_TRUE(loader.loadModel(file.path()));
        const auto profile = sourceProfile(loader, selected);
        WeightManager manager(loader);
        manager.setWeightShardingConfig(DeepSeekV4SchemaFactory().getWeightShardingConfig());
        const auto geometry = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile), 3);
        const auto tp = std::make_shared<TensorParallelConfig>(geometry.bindParticipants(declarationMembers(3), 256, 32));
        manager.setTensorParallelConfig(tp);
        const std::array<size_t,3> start{0,3,6}, count{3,3,2}; // Original 8 groups, not equal individual heads.
        for (int rank = 0; rank < tp->worldSize(); ++rank)
        {
            const auto &assignment = tp->forRank(rank);
            WeightShardGeometryResolver resolver(profile, assignment.device, rank, 3, assignment);
            const auto q = manager.getWeightForDevice(std::string(kDSV4Query), assignment.device, 1);
            const auto b = manager.getWeightForDevice(std::string(kDSV4Output), assignment.device, 1);
            ASSERT_TRUE(q && b);
            expectExactPayload(*q,file.source(kDSV4Query),start[rank]*256,count[rank]*256,0,256);
            expectExactPayload(*b,file.source(kDSV4Output),0,64,start[rank]*256,count[rank]*256);
            for (const auto *tensor : {q.get(),b.get()})
            {
                const auto *slice = dynamic_cast<const TensorSlice *>(tensor);
                ASSERT_NE(slice,nullptr);
                EXPECT_EQ(slice->metadata().slice_start,start[rank]*256);
                EXPECT_EQ(slice->metadata().slice_end,(start[rank]+count[rank])*256);
                const auto metadata = manager.weightMetadataRegistry()->metadata(tensor);
                ASSERT_TRUE(metadata && metadata->slice.inner_is_presliced);
                EXPECT_EQ(metadata->slice.source_rows, tensor == q.get() ? 2048 : 64);
                EXPECT_EQ(metadata->slice.source_cols, tensor == q.get() ? 256 : 2048);
                EXPECT_EQ(metadata->slice.row_start, tensor == q.get() ? start[rank]*256 : 0);
                EXPECT_EQ(metadata->slice.col_start, tensor == q.get() ? 0 : start[rank]*256);
                EXPECT_EQ(metadata->identity.derivation, tensor == q.get() ? WeightDerivationKind::RowSlice : WeightDerivationKind::ColumnSlice);
                const auto iter = std::find_if(profile.tensors.begin(),profile.tensors.end(), [&](const auto &t) {
                    return t.name == metadata->identity.canonical_name;
                });
                ASSERT_NE(iter,profile.tensors.end());
                const auto bom = resolver.resolve(*iter);
                ASSERT_TRUE(bom.nativeWindow());
                const auto *bounded = boundedGPUWeightSource(*tensor);
                ASSERT_NE(bounded,nullptr);
                EXPECT_EQ(*bom.nativeWindow(),bounded->matrixSource().range);
                EXPECT_EQ(bom.nativeWindow()->nativeBytes(),bounded->sourceBytes());
                EXPECT_EQ(resolver.sourceStorageView(*iter), WeightSourceStorageView::DeclaredSlice);
            }
            const auto estimate = WeightMemoryEstimator::estimate(profile,assignment.device,rank,3,1,1,
                {},assignment,WeightComponentScope::LayersOnly);
            EXPECT_EQ(estimate.native_bytes,boundedGPUWeightSource(*q)->sourceBytes()+
                boundedGPUWeightSource(*b)->sourceBytes());
            EXPECT_EQ(manager.getWeightForDevice(std::string(kDSV4Query),assignment.device,1).get(),q.get());
        }
    }
    for (const auto &format : native_quantised_formats::kAllSourceFormats)
        if (format.quant_type != "Q8_1") EXPECT_TRUE(quantised.contains(format.quant_type)) << format.quant_type;
}

TEST(DeepSeekV4TensorParallelWeights, VectorsAndGroupedRowsAreExactWhileReplicasStayWhole)
{
    for (const auto grouped_type : {GG::F32,GG::BF16,GG::Q8_0})
    {
        const std::array<DeepSeekV4FixtureOperand,5> selected{{{kDSV4Sinks,GG::F32}, {kDSV4Grouped,grouped_type},
            {kDSV4Indexer,GG::F32}, {kDSV4Latent,GG::F32}, {kDSV4Compressor,GG::F32}}};
        const DeepSeekV4TensorParallelFile file(kWidths, selected);
        ModelLoader loader;
        ASSERT_TRUE(loader.loadModel(file.path()));
        const auto profile = sourceProfile(loader, selected);
        WeightManager manager(loader);
        manager.setWeightShardingConfig(DeepSeekV4SchemaFactory().getWeightShardingConfig());
        for (const int width : {1,3,5,8})
        {
            SCOPED_TRACE(width);
            const auto geometry = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile),width);
            const auto tp = std::make_shared<TensorParallelConfig>(geometry.bindParticipants(declarationMembers(width),256,32));
            manager.clearCache();
            manager.setTensorParallelConfig(tp);
            size_t start = 0;
            for (const auto &assignment : tp->assignments())
            {
                const int rank = assignment.local_rank;
                const size_t groups = 8 / width + (rank < 8 % width);
                const auto sink = manager.getWeightForDevice(std::string(kDSV4Sinks),assignment.device,1);
                const auto a = manager.getWeightForDevice(std::string(kDSV4Grouped),assignment.device,1);
                ASSERT_TRUE(sink && a);
                EXPECT_EQ(dynamic_cast<const TensorSlice *>(sink.get()) != nullptr,width > 1);
                expectExactPayload(*sink,file.source(kDSV4Sinks),0,1,start*2,groups*2);
                expectExactPayload(*a,file.source(kDSV4Grouped),start*256,groups*256,0,256);
                size_t replica_bytes = 0;
                for (const auto name : {kDSV4Indexer,kDSV4Latent,kDSV4Compressor})
                {
                    const auto replica = manager.getWeightForDevice(std::string(name),assignment.device,1);
                    ASSERT_TRUE(replica);
                    EXPECT_EQ(dynamic_cast<const TensorSlice *>(replica.get()),nullptr);
                    const auto &source = file.source(name);
                    expectExactPayload(*replica,source,0,source.dimensions[0],0,source.dimensions[1]);
                    replica_bytes += replica->size_bytes();
                }
                const auto estimate = WeightMemoryEstimator::estimate(profile,assignment.device,rank,width,1,1,{},
                    width == 1 ? std::nullopt : std::optional{assignment},WeightComponentScope::LayersOnly);
                EXPECT_EQ(estimate.native_bytes,replica_bytes+sink->size_bytes()+a->size_bytes());
                // The floating replicas in this fixture are pool-aligned.
                // They are charged in full on every consuming device, not
                // partitioned or declared as a per-token transfer.
                EXPECT_EQ(estimate.device_bytes,replica_bytes+sink->size_bytes()+a->size_bytes());
                start += groups;
            }
            EXPECT_EQ(start,8);
        }
    }
}

TEST(DeepSeekV4TensorParallelWeights, UnequalDomainsKeepIndependentNativeSourceOwners)
{
    const std::array selected{DeepSeekV4FixtureOperand{kDSV4Output,GG::Q8_0},
        DeepSeekV4FixtureOperand{kDSV4Indexer,GG::F32}};
    const DeepSeekV4TensorParallelFile file(kWidths, selected);
    ModelLoader loader;
    ASSERT_TRUE(loader.loadModel(file.path()));
    const auto profile = sourceProfile(loader, selected);
    WeightManager manager(loader);
    manager.setWeightShardingConfig(DeepSeekV4SchemaFactory().getWeightShardingConfig());

    // Two independent odd-width domains use the same ordinal and local rank.
    // The rank's original interval must follow the retained plan, not its key
    // alone. These endpoints are declaration-only, not an execution topology.
    const auto threeGeometry = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile), 3);
    const auto fiveGeometry = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile), 5);
    const auto three = std::make_shared<TensorParallelConfig>(threeGeometry.bindParticipants(declarationMembers(3), 256, 32));
    const auto five = std::make_shared<TensorParallelConfig>(fiveGeometry.bindParticipants(declarationMembers(5), 256, 32));
    const auto device = three->forRank(1).device;
    ASSERT_EQ(five->forRank(1).device, device);
    const std::string output(kDSV4Output), indexer(kDSV4Indexer);

    manager.setTensorParallelConfig(three);
    const auto first = manager.getWeightForDevice(output, device, 1);
    const auto firstReplica = manager.getWeightForDevice(indexer, device, 1);
    ASSERT_TRUE(first && firstReplica);
    manager.setTensorParallelConfig(five);
    const auto second = manager.getWeightForDevice(output, device, 1);
    const auto secondReplica = manager.getWeightForDevice(indexer, device, 1);
    ASSERT_TRUE(second && secondReplica);
    EXPECT_NE(first.get(), second.get());
    const auto &replica = file.source(kDSV4Indexer);
    expectExactPayload(*firstReplica, replica, 0, replica.dimensions[0], 0, replica.dimensions[1]);
    expectExactPayload(*secondReplica, replica, 0, replica.dimensions[0], 0, replica.dimensions[1]);
    const auto &original = file.source(kDSV4Output);
    expectExactPayload(*first, original, 0, 64, 768, 768);
    expectExactPayload(*second, original, 0, 64, 512, 512);

    const auto price = [&](const TensorParallelConfig &plan, const TensorBase &shard) {
        const auto bom = WeightMemoryEstimator::estimate(profile, device, 1, plan.worldSize(), 1, 1,
            {}, plan.forRank(1), WeightComponentScope::LayersOnly);
        const auto *bounded = boundedGPUWeightSource(shard);
        ASSERT_NE(bounded, nullptr);
        EXPECT_EQ(bom.native_bytes, bounded->sourceBytes() + firstReplica->size_bytes());
    };
    price(*three, *first);
    price(*five, *second);
    manager.setTensorParallelConfig(three);
    const auto rebound = manager.getWeightForDevice(output, device, 1);
    ASSERT_TRUE(rebound);
    expectExactPayload(*rebound, original, 0, 64, 768, 768);
    expectExactPayload(*second, original, 0, 64, 512, 512);
    EXPECT_THROW((void)threeGeometry.bindParticipants(declarationMembers(5), 256, 32), std::invalid_argument);
    EXPECT_THROW((void)threeGeometry.bindParticipants({device, DeviceId::cpu(), DeviceId::cuda(0)}, 256, 32),
        std::invalid_argument);
}

TEST(DeepSeekV4TensorParallelWeights, RejectsForeignPlansAxesBlocksAndByteExtents)
{
    const std::array selected{DeepSeekV4FixtureOperand{kDSV4Output,GG::Q4_K}};
    auto widths = kWidths;
    widths.o_rank = 128; // Full K is aligned; participant K at width 8 is not.
    const DeepSeekV4TensorParallelFile file(widths,selected);
    ModelLoader loader;
    ASSERT_TRUE(loader.loadModel(file.path()));
    const auto profile = sourceProfile(loader,selected);
    const auto geometry = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile),8);
    const auto plan = geometry.bindParticipants(declarationMembers(8),256,32);
    const auto source = loader.nativeWeightSourceGeometry(std::string(kDSV4Output));
    const auto &first = plan.forRank(0);
    EXPECT_THROW((void)geometry.weightWindow(WeightDimensionType::DeepSeekV4OutputColumns,first,source),std::invalid_argument);
    const auto fp32Shape = deepSeekV4AttentionNativeSource(TensorType::FP32,source.original_shape);
    EXPECT_NO_THROW((void)geometry.weightWindow(WeightDimensionType::DeepSeekV4OutputColumns,first,fp32Shape));
    const auto wrongSink = deepSeekV4AttentionNativeSource(TensorType::FP16,{16});
    EXPECT_THROW((void)geometry.weightWindow(WeightDimensionType::DeepSeekV4SinkElements,first,wrongSink),std::invalid_argument);
    EXPECT_THROW((void)WeightShardGeometryResolver(profile,first.device,0,8,first).resolve(profile.tensors.front()),std::invalid_argument);
    // One K32 tile is half a Q2_0 source block: it cannot own the shared scale.
    auto halfBlockModel = *deepseek4::memoryGeometry(profile);
    halfBlockModel.o_rank = 32;
    const auto halfBlock = DeepSeekV4TensorParallelGeometry::partition(halfBlockModel,8);
    const auto q2 = deepSeekV4AttentionNativeSource(TensorType::Q2_0,{256,64});
    EXPECT_EQ(q2.native_group_elements,64u);
    EXPECT_THROW((void)halfBlock.weightWindow(WeightDimensionType::DeepSeekV4OutputColumns,first,q2),std::invalid_argument);
    EXPECT_THROW((void)geometry.bindParticipants(std::vector<DeviceId>(8,DeviceId::cuda(0)),256,32),std::invalid_argument);
    const auto three = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile),3);
    const auto old = TensorParallelConfig::proportionalSplit(declarationMembers(3),{1.f,1.f,1.f},16,1,256,32);
    EXPECT_NE(old.forRank(1).head_count,three.shard(1).head_count);
    EXPECT_THROW((void)three.weightWindow(WeightDimensionType::DeepSeekV4OutputColumns,old.forRank(1),source),std::invalid_argument);
    const auto two = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile),2);
    const auto retained = two.bindParticipants(declarationMembers(2),256,32);
    EXPECT_NO_THROW((void)two.weightWindow(WeightDimensionType::DeepSeekV4OutputColumns,retained.forRank(0),source));
    auto t = profile.tensors.front();
    ++t.native_bytes;
    EXPECT_THROW((void)WeightShardGeometryResolver(profile,retained.forRank(0).device,0,2,retained.forRank(0)).resolve(t),std::invalid_argument);
    t = profile.tensors.front(); t.K /= 2;
    EXPECT_THROW((void)WeightShardGeometryResolver(profile,retained.forRank(0).device,0,2,retained.forRank(0)).resolve(t),std::invalid_argument);
    EXPECT_THROW((void)WeightShardGeometryResolver(profile,retained.forRank(0).device,0,2).resolve(profile.tensors.front()),std::invalid_argument);
    WeightManager manager(loader);
    manager.setWeightShardingConfig(DeepSeekV4SchemaFactory().getWeightShardingConfig());
    manager.setTensorParallelConfig(std::make_shared<TensorParallelConfig>(plan));
    EXPECT_THROW((void)manager.getWeightForDevice(std::string(kDSV4Output),first.device,1),std::invalid_argument);
    EXPECT_THROW((void)manager.getWeightForDevice(std::string(kDSV4Output),DeviceId::cuda(90),1),std::invalid_argument);
    manager.setTensorParallelConfig(std::make_shared<TensorParallelConfig>(retained));
    InferenceStrategy strategy;
    strategy.mode = WeightInferenceMode::LocalTP;
    strategy.model_id = ModelContextId{7312};
    strategy.devices = {retained.forRank(0).device};
    strategy.tp_degree = 2;
    WeightPlan forged(strategy);
    WeightRequirement forgedSlice;
    forgedSlice.canonical_name = kDSV4Output;
    forgedSlice.target_device = retained.forRank(0).device;
    forgedSlice.tp_domain = 0;
    forgedSlice.tp_rank_or_device_index = 0;
    forgedSlice.derivation = WeightDerivationKind::ColumnSlice;
    forgedSlice.slice = {.source_rows=64,.source_cols=1024,.row_count=64,
        .col_start=512,.col_count=512,.inner_is_presliced=true}; // valid native extent, wrong owner
    forged.add(std::move(forgedSlice));
    EXPECT_THROW((void)manager.materialize(forged),std::invalid_argument);
}

TEST(DeepSeekV4TensorParallelWeights, CPUPreparedShardUsesAndRetiresExactlyTheAdmittedPMABytes)
{
    const std::array<DeepSeekV4FixtureOperand,5> selected{{{kDSV4Query,GG::Q8_0}, {kDSV4Output,GG::Q8_0},
        {kDSV4Grouped,GG::Q8_0}, {kDSV4Sinks,GG::F32}, {kDSV4Indexer,GG::F32}}};
    const DeepSeekV4TensorParallelFile file(kWidths,selected);
    ModelLoader loader;
    loader.setUseMmap(false);
    ASSERT_TRUE(loader.loadModel(file.path()));
    const auto profile = sourceProfile(loader,selected);
    const auto device = DeviceId::cpu();
    // Logical CPU participants share one storage key. Only the middle
    // coordinate materializes on the actual local allocator in this test.
    const auto geometry = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile),3);
    auto tp = std::make_shared<TensorParallelConfig>(geometry.bindParticipants({device,device,device},256,32));
    DevicePlanConfig spec;
    spec.device = device;
    spec.shard_index = 1;
    spec.total_shards = 3;
    spec.first_layer = 1;
    spec.last_layer = 1;
    spec.bindTensorParallelAssignment(tp->forRank(1));
    const auto placement = loader.nativeWeightSourcePlacement();
    const auto estimate = WeightMemoryEstimator::estimate(profile,device,1,3,1,1,{},tp->forRank(1),
        WeightComponentScope::LayersOnly,placement);
    const auto staging = quoteCPUWeightSourceStaging(profile,spec,configuredGPUWeightLoadMemoryPolicy(),
        WeightPrecision::NATIVE,placement);
    ASSERT_TRUE(staging);
    const PhysicalMemoryResource host{.world_rank=0,.device=device,
        .total_bytes=64u<<20,.admission_available_bytes=64u<<20};
    PhysicalMemoryPlanBuilder memory;
    memory.add(host,PhysicalMemoryOwner::PrimaryModelWeights,estimate.device_bytes)
        .add(host,PhysicalMemoryOwner::WeightLoadStaging,staging->physical_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(memory.build()),0);
    constexpr auto owner = PhysicalMemoryOwner::PrimaryModelWeights;
    constexpr auto allocation = PhysicalMemoryMaterializationKind::NewAllocation;
    {
        WeightManager manager(loader);
        auto store = std::make_shared<PreparedWeightStore>(ModelContextId{7311});
        manager.setPreparedWeightStore(store);
        manager.setWeightShardingConfig(DeepSeekV4SchemaFactory().getWeightShardingConfig());
        manager.setTensorParallelConfig(tp);
        manager.installPhysicalMemoryAuthority(authority);
        InferenceStrategy strategy;
        strategy.mode = WeightInferenceMode::LocalTP;
        strategy.model_id = store->modelId();
        strategy.devices = {device};
        strategy.tp_degree = 3;
        WeightPlan plan(strategy);
        for (const auto &operand : selected)
        {
            WeightRequirement requirement;
            requirement.canonical_name = operand.name;
            requirement.target_device = device;
            requirement.layer = 1;
            requirement.tp_domain = 0;
            requirement.tp_rank_or_device_index = 1;
            plan.add(std::move(requirement));
        }
        const auto weights = manager.materialize(plan);
        ASSERT_EQ(weights.bindings().size(),selected.size());
        EXPECT_EQ(authority->claimedBytes(device,owner,allocation),estimate.device_bytes);
        for (const auto &binding : weights.bindings())
        {
            SCOPED_TRACE(binding.identity.canonical_name);
            ASSERT_TRUE(binding.native_source && binding.prepared && binding.tensor_owner);
            EXPECT_EQ(binding.identity.tp_rank_or_device_index,1);
            EXPECT_EQ(binding.identity.model_id,store->modelId());
            EXPECT_EQ(binding.prepared->binding_id,binding.binding_id);
            EXPECT_EQ(binding.prepared->device,device);
            const auto &range = binding.native_source->range;
            if (binding.identity.canonical_name == kDSV4Query || binding.identity.canonical_name == kDSV4Output)
            {
                const bool query = binding.identity.canonical_name == kDSV4Query;
                EXPECT_EQ(range.first_row,query ? 768 : 0);
                EXPECT_EQ(range.first_column,query ? 0 : 768);
                EXPECT_EQ(range.rows,query ? 768 : 64);
                EXPECT_EQ(range.columns,query ? 256 : 768);
                const auto engine = store->gemmKernelLifetime(*binding.prepared);
                ASSERT_TRUE(engine && engine->weights_converted());
            }
            else if (binding.identity.canonical_name == kDSV4Sinks)
                expectExactPayload(*binding.tensor,file.source(kDSV4Sinks),0,1,6,6);
            else if (binding.identity.canonical_name == kDSV4Grouped)
                expectExactPayload(*binding.tensor,file.source(kDSV4Grouped),768,768,0,256);
            else
                EXPECT_EQ(range.nativeBytes(),file.source(kDSV4Indexer).size_bytes);
        }
        const auto rebound = manager.materialize(plan);
        ASSERT_EQ(rebound.bindings().size(),weights.bindings().size());
        for (size_t i = 0; i < weights.bindings().size(); ++i)
        {
            EXPECT_EQ(rebound.bindings()[i].binding_id,weights.bindings()[i].binding_id);
            EXPECT_EQ(rebound.bindings()[i].tensor_owner,weights.bindings()[i].tensor_owner);
        }
        EXPECT_EQ(authority->claimedBytes(device,owner,allocation),estimate.device_bytes);
        EXPECT_EQ(authority->claimedBytes(device,PhysicalMemoryOwner::WeightLoadStaging,allocation),0);
    }
    EXPECT_EQ(authority->claimedBytes(device,owner,allocation),0);
}
