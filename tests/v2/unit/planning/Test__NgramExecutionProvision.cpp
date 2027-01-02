/**
 * @file Test__NgramExecutionProvision.cpp
 * @brief Real complete-source lookup execution admission before table/quota finalization.
 *
 * Only GGUF metadata and canonical planning functions execute. Sparse native
 * payload extents are never loaded; no device, graph, allocator or model runner
 * is started. The tests compare source-owned BOM lines, not duplicated sizing.
 * Predictor storage ownership survives setup serialization independently of main TP.
 */
#include "planning/MemoryPlanner.h"
#include "fixtures/planning/ImmutableRowTableAdmissionWireReplayAccess.h"
#include "fixtures/planning/RecordedNgramOrdering.h"
#include "execution/moe/MoEOverlayRowCandidateFinalization.h"
#include "planning/ImmutableRowTableAdmissionWire.h"
#include "planning/PhysicalMemoryCapacityExhausted.h"
#include "planning/RankMemoryPlanInputs.h"
#include "loaders/ImmutableRowTable.h"
#include "collective/NativeCountedAllGatherFrame.h"
#include "loaders/CpuAdaptiveImmutableRowCache.h"
#include <limits>
#include <algorithm>
#include <array>
#include "loaders/ModelLoader.h"
#include "models/qwen4exp/Qwen4ExpFixedHeadShards.h"
#include "models/qwen4exp/Qwen4ExpConfig.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "planning/PlanningModelMetadata.h"
#include "../../utils/Qwen4ExpPlanningGGUFFixture.h"
#include "../../utils/CPUExecutionTestGeometry.h"
#include <gtest/gtest.h>
#ifdef HAVE_ROCM
#include "kernels/common/FullNativeHCFFNBarrierLayout.h"
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "utils/DebugEnv.h"
#endif
using namespace llaminar2;
namespace {
/** @return One observed PLE consumer with explicit backend-specific execution and shared host authority. */
DevicePlanConfig consumer(DeviceType backend,ImmutableRowStoragePreference preference)
{
    DevicePlanConfig c;c.world_rank=0;c.device=DeviceId(backend,0);c.device_compute_units=64;
    if(c.device.is_cpu())
    {
        // This metadata fixture authors its participant geometry explicitly;
        // it must not borrow host CPUID or let the planner guess CPU defaults.
        c.device_compute_units=8;c.cpu_execution=test::kSyntheticCPUExecutionGeometry;
    }
    c.device_total_bytes=512ull<<30;c.device_free_bytes=500ull<<30;
    c.associated_host_memory=PhysicalMemoryResource{0,DeviceId::cpu(),512ull<<30,500ull<<30};
    c.max_seq_len=64;c.activation_seq_len=32;c.first_layer=0;c.last_layer=47;
    c.ngram_execution_policy=ImmutableRowTablePolicy{preference,65536,3};c.native_ordering_events=test::recordedNgramOrdering(c.device);test::declareRecordedNgramHostServices(c);return c;
}
/** @return Exact canonical owner line, with absent owners interpreted as zero. */
std::size_t bytes(const PhysicalMemoryPlan &plan,PhysicalMemoryAllocatorIdentity id,PhysicalMemoryOwner owner)
{const auto *bom=plan.find(id);return bom?bom->bytes(owner):0u;}
/** @return Production request preserving the declared exact NUMA policy. */
ImmutableRowTableAdmissionRequest request(const ModelMemoryProfile &profile,const std::vector<DevicePlanConfig> &configs)
{
    auto originalConfigs=configs;std::vector<DeviceId> originalDevices;
    for(const auto& cfg:configs)if(cfg.device.is_gpu() && std::find(originalDevices.begin(),originalDevices.end(),cfg.device)==originalDevices.end())originalDevices.push_back(cfg.device);
    const auto recorded=test::NativeOrderingEventGroupReplayAccess::projection(originalDevices);
    for(auto& cfg:originalConfigs)cfg.native_ordering_events=recorded;
    test::shareRecordedNgramHostServices(originalConfigs);
    const std::vector<std::vector<DevicePlanConfig>> groups{originalConfigs};
    auto result=MemoryPlanner::immutableRowTableAdmissionRequest(profile,*configs.front().ngram_execution_policy,
        groups,MemoryPlanner::immutableRowTableUploadBindings(profile,groups),ImmutableRowTableHostPlacement::onNode(3));
    if(!result)throw std::logic_error("Complete source omitted its actual PLE consumer");
    return std::move(*result);
}
}
/** @test Mandatory execution is paid exactly once before lowest-priority hosted table storage. */
TEST(NgramExecutionProvision, CompleteSourceBoundIsPrepricedAndFinalHostedOwnersAreNotDuplicated)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());
    const auto &profile=source.metadata().memoryProfile();
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})
    for(const auto preference:{ImmutableRowStoragePreference::RAM,ImmutableRowStoragePreference::MemoryMapped,
        ImmutableRowStoragePreference::Automatic})
    {
        SCOPED_TRACE(::testing::Message()<<int(backend)<<":"<<int(preference));
        auto c=consumer(backend,preference);auto incremental=c;incremental.ngram_execution_policy.reset();
        const auto old=MemoryPlanner::plan(profile,{incremental}).physicalPlan();
        const auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();
        const auto q=request(profile,{c});ASSERT_TRUE(q.execution_provision);
        EXPECT_EQ(q.execution_provision->source(),*qwen4exp::memoryGeometry(profile));
        EXPECT_EQ(q.execution_provision->requested(),*c.ngram_execution_policy);
        EXPECT_EQ(q.execution_provision->hostPlacement(),ImmutableRowTableHostPlacement::onNode(3));
        const auto &execution=q.execution_provision->executionPlan();
        EXPECT_GT(bytes(execution,{0,c.device},PhysicalMemoryOwner::ActivationArena),0u);
        EXPECT_GT(bytes(execution,{0,c.device},PhysicalMemoryOwner::NativeGraphExecutable),0u);
        EXPECT_GT(bytes(execution,{0,DeviceId::cpu()},PhysicalMemoryOwner::ImmutableLookupStaging),0u);
        EXPECT_EQ(q.contributions.ram.totalBytes(),0u);EXPECT_EQ(q.contributions.mmap.totalBytes(),0u);
        for(const auto &bom:execution.resources())for(std::size_t i=0;i<PhysicalMemoryBOM::ownerCount();++i)
        {
            const auto owner=PhysicalMemoryBOM::ownerAt(i);const auto id=PhysicalMemoryAllocatorIdentity{bom.resource().world_rank,bom.resource().device};
            EXPECT_EQ(bytes(frozen,id,owner),bytes(old,id,owner)+bom.bytes(owner));
        }
        const auto selected=ImmutableRowTablePlacementPlanner::select(q,frozen);
        EXPECT_TRUE(selected.physical_plan.fits());
        for(const auto &bom:frozen.resources())for(std::size_t i=0;i<PhysicalMemoryBOM::ownerCount();++i)
        {
            const auto owner=PhysicalMemoryBOM::ownerAt(i);if(owner==PhysicalMemoryOwner::ImmutableTableStorage)continue;
            const auto id=PhysicalMemoryAllocatorIdentity{bom.resource().world_rank,bom.resource().device};
            EXPECT_EQ(bytes(selected.physical_plan,id,owner),bom.bytes(owner));
        }
        EXPECT_GT(bytes(selected.physical_plan,{0,DeviceId::cpu()},PhysicalMemoryOwner::ImmutableTableStorage),0u);
        auto resolved=c;resolved.ngram_table_placement=selected.placement;
        const auto required=MemoryPlanner::plan(profile,{resolved}).physicalPlan();
        EXPECT_FALSE(selected.physical_plan.requiredFootprintMismatch(required));
        EXPECT_FALSE(required.requiredFootprintMismatch(selected.physical_plan));
    }
}
/** @test An unpriced/stale/foreign provision cannot hide behind common activation bytes. */
TEST(NgramExecutionProvision, MissingBaseForeignIdentityAndDuplicateExecutionRejectBeforeFinalAdmission)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    auto c=consumer(DeviceType::CUDA,ImmutableRowStoragePreference::RAM);const auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();
    const auto q=request(profile,{c});auto old=c;old.ngram_execution_policy.reset();
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(q,MemoryPlanner::plan(profile,{old}).physicalPlan()),std::invalid_argument);
    auto changed=q;changed.requested.storage=ImmutableRowStoragePreference::MemoryMapped;
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(changed,frozen),std::invalid_argument);
    changed=q;changed.input=ImmutableRowTablePlacementInput::forConsumers(q.input.extent(),q.input.host(),q.input.consumers(),ImmutableRowTableHostPlacement::taskPolicy());
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(changed,frozen),std::invalid_argument);
    changed=q;auto foreign=std::vector(q.input.consumers().begin(),q.input.consumers().end());foreign.front().device=DeviceId::cuda(1);
    changed.input=ImmutableRowTablePlacementInput::forConsumers(q.input.extent(),q.input.host(),foreign,q.input.hostPlacement());
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(changed,frozen),std::invalid_argument);
    changed=q;const auto extent=ImmutableRowTableExtent::fromNative(q.input.extent().format(),q.input.extent().rows()-1,q.input.extent().rowBytes());
    changed.input=ImmutableRowTablePlacementInput::forConsumers(extent,q.input.host(),q.input.consumers(),q.input.hostPlacement());
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(changed,frozen),std::invalid_argument);
    changed=q;changed.contributions.ram=q.execution_provision->executionPlan();
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(changed,frozen),std::invalid_argument);
    auto smaller=c;smaller.activation_seq_len=1;const auto small=request(profile,{smaller});
    EXPECT_NE(q.execution_provision->consumers(),small.execution_provision->consumers());
    auto missing=c;missing.ngram_execution_policy.reset();const std::vector<std::vector<DevicePlanConfig>> groups{{missing}};
    EXPECT_THROW((void)MemoryPlanner::immutableRowTableAdmissionRequest(profile,*c.ngram_execution_policy,groups,{},ImmutableRowTableHostPlacement::onNode(3)),std::invalid_argument);
}
/** @test Per-consumer execution is additive while one original host table remains rank-owned. */
TEST(NgramExecutionProvision, MultipleConsumersAndTemporalRowsRetainExactSourceOwnedProvision)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    auto a=consumer(DeviceType::CUDA,ImmutableRowStoragePreference::Automatic);auto b=consumer(DeviceType::ROCm,ImmutableRowStoragePreference::Automatic);
    auto q=request(profile,{a,b});ASSERT_TRUE(q.execution_provision);ASSERT_EQ(q.execution_provision->consumers().size(),2u);
    const auto one=request(profile,{a});
    EXPECT_EQ(bytes(q.execution_provision->executionPlan(),{0,DeviceId::cpu()},PhysicalMemoryOwner::ImmutableLookupStaging),
        2*bytes(one.execution_provision->executionPlan(),{0,DeviceId::cpu()},PhysicalMemoryOwner::ImmutableLookupStaging));
    const auto frozen=MemoryPlanner::plan(profile,{a,b}).physicalPlan();const auto selected=ImmutableRowTablePlacementPlanner::select(q,frozen);
    ASSERT_EQ(selected.placement->allocators().size(),1u);EXPECT_EQ(selected.placement->consumers().size(),2u);
    EXPECT_EQ(bytes(selected.physical_plan,{0,DeviceId::cpu()},PhysicalMemoryOwner::ImmutableTableStorage),
        ImmutableRowTable::physicalBytesForNativeExtent(q.input.extent().nativeBytes(),selected.placement->storagePolicy()));
}

/** @test Cross-rank metadata never drops prepaid owners or accepts sender-authored source claims. */
TEST(NgramExecutionProvision, WireRoundTripReauthenticatesSourceGeometryAndExactFinalCertificate)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})
    {
        auto c=consumer(backend,ImmutableRowStoragePreference::MemoryMapped);
        const auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();const auto q=request(profile,{c});
        const std::array requests{q};const auto wire=serializeImmutableRowTableAdmissionRequests(requests);
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,nullptr,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        const auto decoded=test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,&profile,q.native_ordering_events,q.retained_host_services);ASSERT_EQ(decoded.size(),1u);
        ASSERT_TRUE(decoded.front().execution_provision);
        EXPECT_EQ(decoded.front().execution_provision->consumers(),q.execution_provision->consumers());
        const auto& service=q.execution_provision->consumers().front();
        ASSERT_TRUE(service.host_service_declaration);
        EXPECT_EQ(decoded.front().execution_provision->consumers().front().host_service_declaration,
                  service.host_service_declaration);
        std::vector<std::uint8_t> descriptor;
        const auto& d=*service.host_service_declaration;
        for(const auto value:{d.stackBytes,d.guardBytes,d.pageBytes,d.objectBytes,d.objectAlignment,d.tlsBytes,d.opaqueBytes})
            for(unsigned byte=0;byte<8;++byte)descriptor.push_back(std::uint8_t(std::uint64_t(value)>>(byte*8)));
        const auto encoded=std::search(wire.begin(),wire.end(),descriptor.begin(),descriptor.end());
        ASSERT_NE(encoded,wire.end());
        auto forged=wire;
        forged.at(std::size_t(encoded-wire.begin())+48)^=1; // Coarse opaque budget must be derived, not sender-invented.
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(forged,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);

        EXPECT_EQ(decoded.front().execution_provision->source(),q.execution_provision->source());
        const auto local=ImmutableRowTablePlacementPlanner::select(q,frozen);
        const auto remote=ImmutableRowTablePlacementPlanner::select(decoded.front(),frozen);
        EXPECT_EQ(*local.placement,*remote.placement);EXPECT_EQ(local.physical_plan.summary(),remote.physical_plan.summary());
        // Required-base is the final framed plan. Corrupt only its GPU arena
        // line: retain all source/geometry/channel metadata and unrelated common
        // arena bytes, but omit the lookup arena contribution. Decode must
        // rederive common+execution and reject this otherwise well-formed frame.
        auto underpriced=wire;const auto &fixed=q.execution_provision->requiredBase();
        constexpr std::size_t resource_header=40u; // rank,type,ordinal,total,available,backing,pool
        constexpr std::size_t record=resource_header+16u*PhysicalMemoryBOM::ownerCount();
        const auto plan_start=underpriced.size()-(4u+record*fixed.resources().size());
        std::size_t resource_index=0;
        while(resource_index<fixed.resources().size() && fixed.resources()[resource_index].resource().device!=c.device)++resource_index;
        ASSERT_LT(resource_index,fixed.resources().size());
        std::size_t owner_index=0;
        while(PhysicalMemoryBOM::ownerAt(owner_index)!=PhysicalMemoryOwner::ActivationArena)++owner_index;
        const auto full_arena=fixed.resources()[resource_index].bytes(PhysicalMemoryOwner::ActivationArena);
        const auto lookup_arena=bytes(q.execution_provision->executionPlan(),{0,c.device},PhysicalMemoryOwner::ActivationArena);
        ASSERT_GT(full_arena,lookup_arena);const auto common_arena=full_arena-lookup_arena;
        EXPECT_GT(common_arena,lookup_arena); // An execution-only coverage test would wrongly pass.
        const auto offset=plan_start+4u+resource_index*record+resource_header+owner_index*16u;
        ASSERT_LE(offset+8u,underpriced.size());
        for(std::size_t b=0;b<8u;++b)underpriced[offset+b]=static_cast<std::uint8_t>(static_cast<std::uint64_t>(common_arena)>>(8u*b));
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(underpriced,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        auto foreign=profile;qwen4exp::updatePlanningGeometry(foreign,[](auto &pg){--pg.geometry.ple_table_rows;});
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,&foreign,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        foreign=profile;qwen4exp::updatePlanningGeometry(foreign,[](auto &pg){++pg.geometry.residual_gate_rank;});
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,&foreign,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        auto shrunken=q.execution_provision->consumers();shrunken.front().activation.local_vocab=1;
        auto unpriced=c;unpriced.ngram_execution_policy.reset();
        EXPECT_THROW((void)test::MemoryPlannerOrderingReplayAccess::restore(profile,q.requested,q.input,
            shrunken,q.execution_provision->executionPlan(),MemoryPlanner::plan(profile,{unpriced}).physicalPlan(),q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        auto geometry=q.execution_provision->consumers();geometry.front().rows=1;
        EXPECT_THROW((void)test::MemoryPlannerOrderingReplayAccess::restore(profile,q.requested,q.input,
            geometry,q.execution_provision->executionPlan(),q.execution_provision->requiredBase(),q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        EXPECT_THROW((void)test::MemoryPlannerOrderingReplayAccess::restore(profile,q.requested,q.input,
            q.execution_provision->consumers(),{},q.execution_provision->requiredBase(),q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        EXPECT_THROW((void)test::MemoryPlannerOrderingReplayAccess::restore(profile,q.requested,q.input,
            q.execution_provision->consumers(),q.execution_provision->executionPlan(),{},q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        EXPECT_THROW((void)test::MemoryPlannerOrderingReplayAccess::restore(profile,q.requested,q.input,
            q.execution_provision->consumers(),q.execution_provision->executionPlan(),q.execution_provision->executionPlan(),q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        auto old=c;old.ngram_execution_policy.reset();
        EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(decoded.front(),MemoryPlanner::plan(profile,{old}).physicalPlan()),std::invalid_argument);
    }
}

/** @test Concrete resident storage needs fit the frozen Auto envelope without hosted execution owners. */
TEST(NgramExecutionProvision, ResolvedVRAMFootprintFitsAutoEnvelopeAndHasNoHostedLookupOwners)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})
    {
        auto c=consumer(backend,ImmutableRowStoragePreference::Automatic);
        const auto original=resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(source.loader().getModel()),
            {.staging_stream_count=1,.staging_budget_bytes=1u<<20});
        c.ordinary_weight_load_geometry=original;c.weight_load_staging={original.staging_bytes,original.host_staging_bytes};
        const auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();const auto q=request(profile,{c});
        ASSERT_TRUE(q.contributions.vram);const auto selected=ImmutableRowTablePlacementPlanner::select(q,frozen);
        ASSERT_EQ(selected.placement->storage(),ImmutableRowStorage::VRAM);
        auto resolved=c;resolved.ngram_table_placement=selected.placement;
        const auto actual=MemoryPlanner::plan(profile,{resolved}).physicalPlan();
        const auto mismatch=selected.physical_plan.requiredFootprintMismatch(actual);
        EXPECT_FALSE(mismatch)<<mismatch.value_or("");
        EXPECT_EQ(bytes(actual,{0,DeviceId::cpu()},PhysicalMemoryOwner::ImmutableLookupStaging),0u);
        EXPECT_LT(bytes(actual,{0,c.device},PhysicalMemoryOwner::ActivationArena),bytes(frozen,{0,c.device},PhysicalMemoryOwner::ActivationArena));
        EXPECT_LT(bytes(actual,{0,c.device},PhysicalMemoryOwner::NativeGraphExecutable),bytes(frozen,{0,c.device},PhysicalMemoryOwner::NativeGraphExecutable));
        EXPECT_EQ(bytes(actual,{0,c.device},PhysicalMemoryOwner::ImmutableTableStorage),q.input.extent().nativeBytes());
        // This checks declared actual-mode requirements, not materialization;
        // the existing native resident-owner/stage suite proves allocation behavior.
    }
}

namespace {
/** @return An explicit host-owned cache request; original ceilings remain separate from admitted slots. */
DevicePlanConfig adaptiveConsumer(DeviceType backend,std::uint64_t slots=7,std::size_t ceiling=1u<<20)
{
    auto c=consumer(backend,ImmutableRowStoragePreference::HostAdaptiveRAMSSD);
    c.ngram_host_placement=ImmutableRowTableHostPlacement::onNode(3);
    c.ngram_execution_policy->host_adaptive={slots,ceiling,{}};
    return c;
}
/** @return Source-owned geometry for an already sealed adaptive placement, with no duplicate byte formulas. */
CpuAdaptiveImmutableRowCacheGeometry adaptiveGeometry(const ResolvedImmutableRowTablePlacement &p)
{
    return CpuAdaptiveImmutableRowCacheGeometry::fromLayout(p.hostAdaptiveLayout(),p.allocators().front(),
        p.hostAdaptiveMaximumLiveRows(),p.hostAdaptivePolicy());
}
}
/** @test A single checked source projection owns ordinary, verifier and retained-ID bounds and overflow. */
TEST(NgramExecutionProvision, AdaptiveMaximumLiveIdsUsesEveryTemporalEnvelope)
{
    EXPECT_EQ(immutableRowTableMaximumLiveIds(9,2,16,1,4),288u);
    EXPECT_EQ(immutableRowTableMaximumLiveIds(1,2,16,15,4),480u);
    EXPECT_EQ(immutableRowTableMaximumLiveIds(1,2,16,4,31),992u);
    EXPECT_THROW((void)immutableRowTableMaximumLiveIds(0,1,16,1,1),std::invalid_argument);
    EXPECT_THROW((void)immutableRowTableMaximumLiveIds(1,0,16,1,1),std::invalid_argument);
    EXPECT_THROW((void)immutableRowTableMaximumLiveIds(1,1,0,1,1),std::invalid_argument);
    EXPECT_THROW((void)immutableRowTableMaximumLiveIds(1,1,16,-1,1),std::invalid_argument);
    EXPECT_THROW((void)immutableRowTableMaximumLiveIds(2,2,std::numeric_limits<std::size_t>::max(),1,1),std::overflow_error);
}
/** @test Zero/full explicit ceilings seal truthful SSD/cache modes without changing frozen owner lines. */
TEST(NgramExecutionProvision, AdaptiveZeroAndFullSlotsMatchExactSourceBOM)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    for(const auto backend:{DeviceType::CPU,DeviceType::CUDA,DeviceType::ROCm})
    for(const std::uint64_t limit:{0u,1u,7u,17u})
    {
        auto c=adaptiveConsumer(backend,limit,limit?1u<<20:0u);
        const auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();const auto q=request(profile,{c});
        const auto selected=ImmutableRowTablePlacementPlanner::select(q,frozen);const auto &p=*selected.placement;
        ASSERT_TRUE(p.isHostAdaptive());EXPECT_EQ(p.hostAdaptiveRequest(),c.ngram_execution_policy->host_adaptive);
        EXPECT_EQ(p.hostPlacement(),c.ngram_host_placement);EXPECT_EQ(p.hostAdaptiveLayout().owners().front().cache_rows,limit);
        EXPECT_EQ(p.lookupForConsumer({0,c.device}),ImmutableRowLookupExecution::HostProvider);
        EXPECT_THROW((void)p.storage(),std::logic_error);
        EXPECT_THROW((void)p.storageForConsumer({0,c.device}),std::logic_error);
        const auto g=adaptiveGeometry(p);const auto host=PhysicalMemoryAllocatorIdentity{0,DeviceId::cpu()};
        EXPECT_EQ(bytes(selected.physical_plan,host,PhysicalMemoryOwner::ImmutableTableStorage),g.sourceBytes()+g.storageBytes());
        EXPECT_EQ(bytes(selected.physical_plan,host,PhysicalMemoryOwner::ImmutableLookupStaging),
            bytes(frozen,host,PhysicalMemoryOwner::ImmutableLookupStaging));
        for(const auto &bom:frozen.resources())for(std::size_t i=0;i<PhysicalMemoryBOM::ownerCount();++i)
        {
            const auto owner=PhysicalMemoryBOM::ownerAt(i);if(owner==PhysicalMemoryOwner::ImmutableTableStorage)continue;
            const auto id=PhysicalMemoryAllocatorIdentity{bom.resource().world_rank,bom.resource().device};
            EXPECT_EQ(bytes(selected.physical_plan,id,owner),bom.bytes(owner));
        }
        auto resolved=c;resolved.ngram_table_placement=selected.placement;
        const auto actual=MemoryPlanner::plan(profile,{resolved}).physicalPlan();
        EXPECT_FALSE(selected.physical_plan.requiredFootprintMismatch(actual));
        EXPECT_FALSE(actual.requiredFootprintMismatch(selected.physical_plan));
    }
}
/** @test The exact physical-byte ceiling crosses source-owned alignment/index jumps, never a payload-only estimate. */
TEST(NgramExecutionProvision, AdaptiveByteCeilingSelectsMaximumFittingSourceGeometry)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    auto c=adaptiveConsumer(DeviceType::CUDA,31);auto q=request(profile,{c});
    const auto live=q.execution_provision->maximumLiveIds();
    const auto geometry=[&](std::size_t n){return CpuAdaptiveImmutableRowCacheGeometry::fromLayout(
        q.input.hostAdaptiveLayout(*c.ngram_execution_policy,n,live),{0,DeviceId::cpu()},live,c.ngram_execution_policy->host_adaptive.policy);};
    for(const std::size_t probe:{1u,2u,7u,16u,31u})
    for(const bool below:{false,true})
    {
        const auto exact=geometry(probe).storageBytes();ASSERT_GT(exact,0u);
        c.ngram_execution_policy->host_adaptive.cache_physical_byte_limit=exact-(below?1u:0u);
        q=request(profile,{c});const auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();
        const auto selected=ImmutableRowTablePlacementPlanner::select(q,frozen);
        std::size_t expected=0;
        for(std::size_t n=1;n<=31;++n)if(geometry(n).storageBytes()<=c.ngram_execution_policy->host_adaptive.cache_physical_byte_limit)expected=n;
        EXPECT_EQ(selected.placement->hostAdaptiveLayout().owners().front().cache_rows,expected);
        EXPECT_TRUE(selected.physical_plan.fits());
    }
}
/** @test Adaptive final merge authenticates even zero-byte GPU resource observations, as whole-tier selection does. */
TEST(NgramExecutionProvision, AdaptiveConflictingFreeObservationCannotEvadeFinalMerge)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    auto c=adaptiveConsumer(DeviceType::CUDA,0,0);const auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();
    auto q=request(profile,{c});auto changed=std::vector(q.input.consumers().begin(),q.input.consumers().end());
    --changed.front().admission_available_bytes;
    q.input=ImmutableRowTablePlacementInput::forConsumers(q.input.extent(),q.input.host(),changed,q.input.hostPlacement());
    // Required footprint equality intentionally ignores free observations. The canonical builder merge must not.
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(q,frozen),std::invalid_argument);
}
/** @test One host provider cannot hide conflicting immutable requests or layouts behind first-owner deduplication. */
TEST(NgramExecutionProvision, AdaptiveRetainedRequestsAndSharedResolvedOwnersStayExact)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    auto c=adaptiveConsumer(DeviceType::CUDA,7,0);const auto q=request(profile,{c});
    const auto selected=ImmutableRowTablePlacementPlanner::select(q,MemoryPlanner::plan(profile,{c}).physicalPlan());
    EXPECT_EQ(selected.placement->hostAdaptiveLayout().owners().front().cache_rows,0u);
    auto changed=*c.ngram_execution_policy;++changed.host_adaptive.maximum_cache_rows;
    auto other=c;other.ngram_execution_policy=changed;
    const auto next=ImmutableRowTablePlacementPlanner::select(request(profile,{other}),MemoryPlanner::plan(profile,{other}).physicalPlan());
    EXPECT_EQ(next.placement->hostAdaptiveLayout().owners().front().cache_rows,0u);
    EXPECT_THROW(selected.placement->requireRequestedPolicy(changed),std::invalid_argument);
    EXPECT_NO_THROW(selected.placement->requireRequestedPolicy(*c.ngram_execution_policy));
    c.ngram_table_placement=selected.placement;other.ngram_table_placement=next.placement;
    {const std::vector<std::vector<DevicePlanConfig>> groups{{c},{other}};
        EXPECT_THROW((void)MemoryPlanner::planGroups(profile,groups),std::invalid_argument);}
    other=c;++other.activation_seq_len;
    {const std::vector<std::vector<DevicePlanConfig>> groups{{c},{other}};
        EXPECT_THROW((void)MemoryPlanner::planGroups(profile,groups),std::invalid_argument);}
    other=c;other.ngram_host_placement=ImmutableRowTableHostPlacement::onNode(4);
    {const std::vector<std::vector<DevicePlanConfig>> groups{{c},{other}};
        EXPECT_THROW((void)MemoryPlanner::planGroups(profile,groups),std::invalid_argument);}
}
/** @test Adaptive schema preserves original ceilings/locality and rederives mandatory execution from canonical geometry. */
TEST(NgramExecutionProvision, AdaptiveWireRoundTripRetainsZeroFullAndRejectsUnpricedMutation)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    for(const auto slots:{0u,17u})
    {
        auto c=adaptiveConsumer(DeviceType::CUDA,slots,slots?1u<<20:0u);c.ngram_execution_policy->host_adaptive.policy.aging_accesses=37;
        const auto q=request(profile,{c});const auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();
        const std::array values{q};const auto wire=serializeImmutableRowTableAdmissionRequests(values);
        const auto decoded=test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,&profile,q.native_ordering_events,q.retained_host_services);ASSERT_EQ(decoded.size(),1u);
        EXPECT_EQ(decoded.front().requested,q.requested);EXPECT_EQ(decoded.front().input.hostPlacement(),c.ngram_host_placement);
        EXPECT_EQ(decoded.front().execution_provision->maximumLiveIds(),q.execution_provision->maximumLiveIds());
        const auto local=ImmutableRowTablePlacementPlanner::select(q,frozen);
        const auto remote=ImmutableRowTablePlacementPlanner::select(decoded.front(),frozen);
        EXPECT_EQ(*local.placement,*remote.placement);EXPECT_EQ(local.physical_plan.summary(),remote.physical_plan.summary());
        for(const auto version:{1u,2u,3u,4u}){auto bad=wire;bad[4]=version;EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(bad,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);}
        for(std::size_t length=0;length<wire.size();++length)
            EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(std::span(wire).first(length),0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument)<<length;
        auto bad=wire;bad.push_back(0);EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(bad,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        bad=wire;bad[16]=static_cast<std::uint8_t>(ImmutableRowStoragePreference::RAM);
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(bad,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        // Byte56 is aging_accesses in schema5: zero rejects before any provision is restored.
        bad=wire;for(std::size_t i=56;i<64;++i)bad[i]=0;
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(bad,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        auto geometry=q.execution_provision->consumers();++geometry.front().rows;
        EXPECT_THROW((void)test::MemoryPlannerOrderingReplayAccess::restore(profile,q.requested,q.input,
            geometry,q.execution_provision->executionPlan(),q.execution_provision->requiredBase(),q.native_ordering_events,q.retained_host_services),std::invalid_argument);
    }
}

/** @test Optional cache slots consume only complete-PMA residual room after every frozen higher-priority owner. */
TEST(NgramExecutionProvision, AdaptiveFinalSlotsUseCanonicalFitsAfterAllFixedOwners)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    auto c=adaptiveConsumer(DeviceType::CUDA,31);auto frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();auto q=request(profile,{c});
    const auto maximum=q.execution_provision->maximumLiveIds();
    const auto g=CpuAdaptiveImmutableRowCacheGeometry::fromLayout(q.input.hostAdaptiveLayout(q.requested,7,maximum),
        {0,DeviceId::cpu()},maximum,q.requested.host_adaptive.policy);
    const auto *host=frozen.find({0,DeviceId::cpu()});ASSERT_NE(host,nullptr);
    // Author a fresh observed budget at one exact source-geometry boundary.
    // Production selection still delegates every candidate to complete PMA fits.
    c.associated_host_memory->admission_available_bytes=host->incrementalBytes()+g.storageBytes();
    frozen=MemoryPlanner::plan(profile,{c}).physicalPlan();q=request(profile,{c});
    const auto selected=ImmutableRowTablePlacementPlanner::select(q,frozen);
    std::size_t expected=0;
    for(std::size_t n=1;n<=31;++n)
    {
        const auto shape=CpuAdaptiveImmutableRowCacheGeometry::fromLayout(q.input.hostAdaptiveLayout(q.requested,n,maximum),
            {0,DeviceId::cpu()},maximum,q.requested.host_adaptive.policy);
        PhysicalMemoryPlanBuilder complete(frozen);const auto cache=shape.cacheBOM(q.input.host());
        for(const auto &line:cache.resources())complete.add(line);
        if(complete.build().fits())expected=n;
    }
    EXPECT_EQ(selected.placement->hostAdaptiveLayout().owners().front().cache_rows,expected);
    EXPECT_LT(expected,31u);EXPECT_GE(expected,7u);
    EXPECT_EQ(bytes(selected.physical_plan,{0,c.device},PhysicalMemoryOwner::RoutedExpertWeights),
        bytes(frozen,{0,c.device},PhysicalMemoryOwner::RoutedExpertWeights));
}

/** @test Native source shards price each actual local range once and reject full-copy retained credits. */
TEST(NgramExecutionProvision, FixedHeadOwnersPriceExactRangesAndRetainedNativeCredits)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());
    const auto &profile=source.metadata().memoryProfile();const Qwen4ExpConfig config(source.loader().getModel());
    const auto &g=config.ngrams();
    const auto extent=ImmutableRowTableExtent::fromNative(g.table.type,g.table.dimensions[0],g.row_bytes);
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})for(const int degree:{2,4,8})
    {
        std::vector<PhysicalMemoryAllocatorIdentity> owners;std::vector<PhysicalMemoryResource> resources;
        std::vector<DevicePlanConfig> configs;
        for(int n=0;n<degree;++n)
        {
            auto c=consumer(backend,ImmutableRowStoragePreference::VRAM);c.device=DeviceId(backend,n);
            // Direct declaration tests the materialization component separately
            // from the explicit production-request tests below; no Auto entry.
            c.ngram_execution_policy.reset();configs.push_back(c);owners.push_back({0,c.device});
            resources.push_back({0,c.device,c.device_total_bytes,c.device_free_bytes});
        }
        const auto placement=Qwen4ExpFixedHeadShards::declare(extent,g.head_offsets,g.head_vocab_sizes,owners);
        EXPECT_EQ(placement->terminalObservationMode(), ImmutableRowTableObservationMode::FixedHeadStandalone);
        const auto sourceBOM=placement->fixedHeadShardStorageBOM(resources);
        for(auto &c:configs)c.ngram_table_placement=placement;
        const auto complete=MemoryPlanner::plan(profile,configs).physicalPlan();
        std::size_t sum=0;
        for(auto &c:configs)
        {
            const PhysicalMemoryAllocatorIdentity owner{0,c.device};const auto *actual=complete.find(owner);ASSERT_TRUE(actual);
            const auto expected=placement->fixedHeadSourceRangeFor(owner).nativeBytes();sum+=expected;
            EXPECT_EQ(actual->bytes(PhysicalMemoryOwner::ImmutableTableStorage),sourceBOM.find(owner)->bytes(PhysicalMemoryOwner::ImmutableTableStorage));
            EXPECT_EQ(actual->bytes(PhysicalMemoryOwner::ImmutableTableStorage),expected);
            EXPECT_EQ(actual->bytes(PhysicalMemoryOwner::ImmutableLookupStaging),0u);
            c.retained_immutable_table_bytes=expected;
        }
        EXPECT_EQ(sum,extent.nativeBytes());
        EXPECT_EQ(bytes(complete,{0,DeviceId::cpu()},PhysicalMemoryOwner::ImmutableTableStorage),0u);
        const auto retained=MemoryPlanner::plan(profile,configs).physicalPlan();
        for(const auto &c:configs)
        {
            const auto *actual=retained.find({0,c.device});ASSERT_TRUE(actual);
            EXPECT_EQ(actual->charge(PhysicalMemoryOwner::ImmutableTableStorage).already_resident_bytes,
                placement->fixedHeadSourceRangeFor({0,c.device}).nativeBytes());
        }
        auto full_copy=configs;full_copy.front().retained_immutable_table_bytes=extent.nativeBytes();
        EXPECT_THROW((void)MemoryPlanner::plan(profile,full_copy),std::invalid_argument);
        auto foreign=configs;foreign.front().device=DeviceId(backend,99);
        EXPECT_THROW((void)MemoryPlanner::plan(profile,foreign),std::invalid_argument);
    }
}

namespace {
/** @return Explicit native TP consumers in declaration order, including reversed physical order. */
std::vector<DevicePlanConfig> fixedHeadConsumers(const ModelMemoryProfile &profile,DeviceType backend,
    int degree,bool reversed,const GPUWeightLoadMemoryGeometry &upload)
{
    RankExecutionPlan plan;plan.rank=0;plan.hostname="head-fixture";plan.first_layer=0;plan.last_layer=47;
    plan.runtime.max_seq_len=64;plan.runtime.batch_size=1;
    plan.runtime.mtp.enabled=false;plan.runtime.mtp.draft_tokens=0;plan.runtime.mtp.graph_capacity_draft_tokens=0;
    plan.runtime.ngram_table_policy={ImmutableRowStoragePreference::VRAM};
    plan.runtime.ngram_table_policy.distribution=ImmutableRowTableDistribution::FixedHeadSharded;
    RankInventory inventory;inventory.rank=0;inventory.cpu_worker_threads=8;inventory.cpu_cores=8;
    inventory.cpu_execution=test::kSyntheticCPUExecutionGeometry;
    inventory.cpu.memory_bytes=512ull<<30;inventory.cpu.free_memory_bytes=500ull<<30;
    for(int p=0;p<degree;++p)
    {
        const int ordinal=reversed?degree-1-p:p;
        plan.local_tp_devices.push_back(GlobalDeviceAddress::fromLocalDeviceId(DeviceId(backend,ordinal),plan.hostname,0));
        DeviceInfo gpu;gpu.type=backend;gpu.local_device_id=ordinal;
        gpu.memory_bytes=512ull<<30;gpu.free_memory_bytes=500ull<<30;gpu.compute_units=64;
        inventory.gpus.push_back(gpu);
    }
    plan.primary_device=plan.local_tp_devices.front();
    auto result=buildRankMemoryPlanInputs({.model=profile,.plan=plan,.inventory=inventory,
        .weight_load_geometry=upload,.snapshot_capacity=std::nullopt,.captured_prefill_buckets=std::nullopt});
    for(auto &c:result)c.activation_seq_len=32; // Explicit frozen test row envelope; never chosen by table admission.
    return result;
}
}
/** @test Final selection preserves source-order coordinates and exact unequal range payload, never replicated table bytes. */
TEST(NgramExecutionProvision, FixedHeadRequestSelectsOriginalRangesInActualCommunicatorOrder)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());
    const auto &profile=source.metadata().memoryProfile();
    const auto serialized_profile=profile.serialize();
    const auto restored=ModelMemoryProfile::deserialize(serialized_profile.data(),serialized_profile.size());
    ASSERT_NE(qwen4exp::memoryGeometry(restored),nullptr);
    ASSERT_NE(qwen4exp::memoryGeometry(profile),nullptr);
    const auto &fn=*qwen4exp::memoryGeometry(profile);
    EXPECT_EQ(*qwen4exp::memoryGeometry(restored),fn);
    auto old_profile=serialized_profile;old_profile[4]=5;
    EXPECT_THROW((void)ModelMemoryProfile::deserialize(old_profile.data(),old_profile.size()),std::runtime_error);
    ASSERT_EQ(fn.ple_head_offsets.size(),16u);
    const auto upload=resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(source.loader().getModel()),{});
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})for(const int degree:{2,4,8})for(const bool reverse:{false,true})
    {
        auto configs=fixedHeadConsumers(profile,backend,degree,reverse,upload);
        const auto frozen=MemoryPlanner::plan(profile,configs).physicalPlan();const auto q=request(profile,configs);
        const auto chosen=ImmutableRowTablePlacementPlanner::select(q,frozen);
        ASSERT_TRUE(chosen.placement->isFixedHeadShards());EXPECT_TRUE(chosen.physical_plan.fits());
        std::size_t total=0;
        for(int p=0;p<degree;++p)
        {
            const auto &c=configs[p];const PhysicalMemoryAllocatorIdentity owner{0,c.device};
            const auto a=Qwen4ExpFixedHeadShards::assignmentFor(*chosen.placement,owner);
            EXPECT_EQ(a.participant,static_cast<std::size_t>(p));
            EXPECT_EQ(a.first_head,static_cast<std::size_t>(p*16/degree));
            const auto begin=p?fn.ple_head_offsets[p*16/degree]:0;
            const auto end=p+1==degree?fn.ple_table_rows:fn.ple_head_offsets[(p+1)*16/degree];
            EXPECT_EQ(a.source.firstRow(),begin);EXPECT_EQ(a.source.rows(),end-begin);
            const auto native=chosen.placement->fixedHeadSourceRangeFor(owner).nativeBytes();total+=native;
            EXPECT_EQ(bytes(chosen.physical_plan,owner,PhysicalMemoryOwner::ImmutableTableStorage),native);
            // Only payload extends the frozen source-owned execution/weight/KV plan.
            for(std::size_t i=0;i<PhysicalMemoryBOM::ownerCount();++i)
            {
                const auto o=PhysicalMemoryBOM::ownerAt(i);if(o==PhysicalMemoryOwner::ImmutableTableStorage)continue;
                EXPECT_EQ(bytes(chosen.physical_plan,owner,o),bytes(frozen,owner,o));
            }
        }
        EXPECT_EQ(total,q.input.extent().nativeBytes());
        EXPECT_NO_THROW(chosen.placement->requireRequestedPolicy(q.requested));
        auto replicated=q.requested;replicated.distribution=ImmutableRowTableDistribution::Replicated;
        EXPECT_THROW(chosen.placement->requireRequestedPolicy(replicated),std::invalid_argument);
        const std::array requests{q};const auto wire=serializeImmutableRowTableAdmissionRequests(requests);
        auto old_wire=wire;old_wire[4]=4;
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(old_wire,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        auto wrong_policy=wire;wrong_policy[20]=0; // Schema5 distribution word; replicated cannot carry fixed provenance.
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(wrong_policy,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        const auto parsed=test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,&profile,q.native_ordering_events,q.retained_host_services);ASSERT_EQ(parsed.size(),1u);
        EXPECT_EQ(parsed.front().requested,q.requested);
        EXPECT_EQ(parsed.front().execution_provision->consumers(),q.execution_provision->consumers());
        EXPECT_EQ(*ImmutableRowTablePlacementPlanner::select(parsed.front(),frozen).placement,*chosen.placement);
        auto foreign=profile;qwen4exp::updatePlanningGeometry(foreign,[](auto &pg){++pg.geometry.ple_head_offsets[1];});
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,&foreign,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
    }
}
/** @test Complete PMA fit alone owns the final fixed table decision; a failed payload cannot shrink higher-priority rows. */
TEST(NgramExecutionProvision, FixedHeadExactFitAndOneByteShortKeepFrozenRowsAndOwners)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    const auto upload=resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(source.loader().getModel()),{});
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})
    {
        auto initial=fixedHeadConsumers(profile,backend,2,true,upload);
        const auto first=request(profile,initial);const auto full=ImmutableRowTablePlacementPlanner::select(first,MemoryPlanner::plan(profile,initial).physicalPlan());
        for(const bool short_by_one:{false,true})
        {
            auto c=initial;
            for(std::size_t p=0;p<c.size();++p)
            {
                const auto *bom=full.physical_plan.find({0,c[p].device});ASSERT_TRUE(bom);
                c[p].device_free_bytes=bom->totalBytes()-(short_by_one && p==0?1:0);
            }
            const auto before=c;const auto q=request(profile,c);const auto frozen=MemoryPlanner::plan(profile,c).physicalPlan();
            ASSERT_TRUE(frozen.fits());
            if(short_by_one)
            {
                try
                {
                    (void)ImmutableRowTablePlacementPlanner::select(q, frozen);
                    FAIL() << "One-byte-short fixed-head request unexpectedly admitted";
                }
                catch (const PhysicalMemoryCapacityExhausted &error)
                {
                    const std::string diagnostic = error.what();
                    const auto owner = PhysicalMemoryAllocatorIdentity{0, c.front().device};
                    const auto *expected = full.physical_plan.find(owner);
                    ASSERT_NE(expected, nullptr);
                    EXPECT_NE(diagnostic.find(c.front().device.toString()), std::string::npos);
                    EXPECT_NE(diagnostic.find("immutable_table_storage=" +
                        std::to_string(expected->bytes(PhysicalMemoryOwner::ImmutableTableStorage))), std::string::npos);
                    EXPECT_NE(diagnostic.find("total=" + std::to_string(expected->totalBytes())), std::string::npos);
                    EXPECT_NE(diagnostic.find("available=" + std::to_string(c.front().device_free_bytes)), std::string::npos);
                    EXPECT_NE(diagnostic.find("deficit_bytes=1"), std::string::npos);
                }
            }
            else EXPECT_TRUE(ImmutableRowTablePlacementPlanner::select(q,frozen).physical_plan.fits());
            for(std::size_t p=0;p<c.size();++p)
            {
                EXPECT_EQ(c[p].activation_seq_len,before[p].activation_seq_len);
                EXPECT_EQ(c[p].device_free_bytes,before[p].device_free_bytes);
                EXPECT_EQ(c[p].total_shards,before[p].total_shards);
            }
        }
    }
}
/**
 * @test Mandatory fixed-head ranges join row feasibility without changing grants.
 *
 * Metadata-only production planners retain the sixteen-row MTP ceiling. Exact
 * smaller-envelope capacity rejects the larger envelope; one byte less rejects
 * every legal candidate. No tensor allocation or backend context is created.
 */
TEST(NgramExecutionProvision, FixedHeadCompleteRowCandidatesPreserveGrantsAndMTPFloor)
{
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    const auto &profile = source.metadata().memoryProfile();
    const auto upload = resolveGPUWeightLoadMemoryGeometry(
        maximumGGUFTensorPayloadBytes(source.loader().getModel()), {});
    for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
    {
        auto original = fixedHeadConsumers(profile, backend, 2, true, upload);
        for (auto &config : original)
        {
            config.mtp_enabled = true;
            config.mtp_target_query_rows = 16;
            config.weight_residency = DeviceWeightResidency::continuationWithSelectedRoutedExperts(
                profile.expert_count, std::vector<int>(profile.n_layers, 8));
            config.activation_seq_len = 16;
        }
        // The production decision must not invoke lower-priority Automatic
        // placement while rows/grants are still candidates.
        ImmutableRowTablePolicy automatic{ImmutableRowStoragePreference::Automatic};
        int calls = 0;
        auto deferred = finalizeMoEOverlayRowCandidate(automatic, [&]() -> int
        {
            ++calls;
            throw std::logic_error("Automatic placement ran before rows froze");
        });
        EXPECT_TRUE(std::holds_alternative<MoEOverlayRowDeferred>(deferred));
        EXPECT_EQ(calls, 0);
        EXPECT_THROW((void)finalizeMoEOverlayRowCandidate(*original.front().ngram_execution_policy,
            []() -> int { throw std::invalid_argument("foreign head owner"); }), std::invalid_argument);
        const auto small_base = MemoryPlanner::plan(profile, original).physicalPlan();
        const auto small = ImmutableRowTablePlacementPlanner::select(request(profile, original), small_base);
        for (const bool impossible : {false, true})
        {
            std::optional<ImmutableRowTablePlacementSelection> admitted;
            int selected_rows = 0;
            int capacity_rejections = 0;
            for (const int rows : {64, 16})
            {
                auto configs = original;
                for (std::size_t i = 0; i < configs.size(); ++i)
                {
                    configs[i].activation_seq_len = rows;
                    const auto *bound = small.physical_plan.find({0, configs[i].device});
                    ASSERT_NE(bound, nullptr);
                    configs[i].device_free_bytes = bound->totalBytes() - (impossible && i == 0 ? 1u : 0u);
                }
                const auto frozen = MemoryPlanner::plan(profile, configs).physicalPlan();
                ASSERT_TRUE(frozen.fits()); // Native table storage is the limiting owner.
                auto finalized = finalizeMoEOverlayRowCandidate(*configs.front().ngram_execution_policy, [&]
                {
                    return ImmutableRowTablePlacementPlanner::select(request(profile, configs), frozen);
                });
                ASSERT_FALSE(std::holds_alternative<MoEOverlayRowDeferred>(finalized));
                if (const auto *rejected = std::get_if<MoEOverlayRowCapacityRejected>(&finalized))
                {
                    EXPECT_FALSE(rejected->diagnostic.empty());
                    ++capacity_rejections;
                    continue;
                }
                auto *complete = std::get_if<MoEOverlayRowAdmitted<ImmutableRowTablePlacementSelection>>(&finalized);
                ASSERT_NE(complete, nullptr);
                admitted = std::move(complete->value);
                selected_rows = rows;
                for (const auto &config : configs)
                {
                    EXPECT_EQ(config.mtp_target_query_rows, 16);
                    const PhysicalMemoryAllocatorIdentity owner{0, config.device};
                    EXPECT_EQ(bytes(admitted->physical_plan, owner, PhysicalMemoryOwner::PrimaryModelWeights),
                        bytes(small.physical_plan, owner, PhysicalMemoryOwner::PrimaryModelWeights));
                    EXPECT_EQ(admitted->placement->fixedHeadSourceRangeFor(owner),
                        small.placement->fixedHeadSourceRangeFor(owner));
                    EXPECT_EQ(bytes(admitted->physical_plan, owner, PhysicalMemoryOwner::ImmutableTableStorage),
                        bytes(small.physical_plan, owner, PhysicalMemoryOwner::ImmutableTableStorage));
                }
                EXPECT_EQ(*admitted->placement, *small.placement);
                break;
            }
            EXPECT_EQ(capacity_rejections, impossible ? 2 : 1);
            EXPECT_EQ(selected_rows, impossible ? 0 : 16);
            EXPECT_EQ(admitted.has_value(), !impossible);
        }
    }
}

/** @test Missing original source/TP/upload authority and conflicting temporal coordinates fail closed. */
TEST(NgramExecutionProvision, FixedHeadRejectsForeignTopologyCoordinatesSourceAndUpload)
{
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto &profile=source.metadata().memoryProfile();
    const auto upload=resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(source.loader().getModel()),{});
    const auto good=fixedHeadConsumers(profile,DeviceType::CUDA,2,false,upload);
    for(int failure=0;failure<8;++failure)
    {
        auto c=good;
        switch(failure)
        {
        case 0:c[0].ngram_tp_topology=ImmutableRowTableTPTopology::None;break;
        case 1:c[0].first_layer=1;break;
        case 2:c[0].device=DeviceId::cpu();break;
        case 3:c[0].local_tp_backend=CollectiveBackendType::HOST;break;
        case 4:c[0].shard_index=1;break;
        case 5:c[0].device=DeviceId::rocm(0);break;
        case 6:c[0].batch_size=2;break;
        case 7:c[0].ngram_execution_policy->storage=ImmutableRowStoragePreference::Automatic;break;
        }
        if(failure==7){
            // Both original VRAM participants correctly have no hosted worker.
            // Changed policy must reject before attempting to price that arm.
            try{(void)request(profile,c);FAIL()<<"Changed participant policy accepted";}
            catch(const std::invalid_argument& error){EXPECT_NE(std::string(error.what()).find("unchanged pre-quota execution policy"),std::string::npos);}
        }else EXPECT_THROW((void)request(profile,c),std::invalid_argument)<<failure;
    }
    auto missing=good;for(auto &c:missing){c.ordinary_weight_load_geometry.reset();c.weight_load_staging={};}
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(request(profile,missing),MemoryPlanner::plan(profile,missing).physicalPlan()),std::invalid_argument);
    auto source_missing=profile;qwen4exp::updatePlanningGeometry(source_missing,[](auto &pg){pg.geometry.ple_head_offsets.clear();});
    EXPECT_THROW((void)MemoryPlanner::plan(source_missing,good),std::invalid_argument);
    auto temporal=good;auto conflict=good.front();conflict.shard_index=1;temporal.push_back(conflict);
    EXPECT_THROW((void)request(profile,temporal),std::invalid_argument);
    const auto q=request(profile,good);
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(q.requested,q.input,
        MemoryPlanner::plan(profile,good).physicalPlan(),q.contributions),std::invalid_argument);
    // All current replicated/Auto source cells retain their original discriminator.
    EXPECT_EQ(ImmutableRowTablePolicy{}.distribution,ImmutableRowTableDistribution::Replicated);
}

/**
 * @test The exact admitted phase schedule survives wire7 and rejects old/unknown schemas.
 * @details Only metadata and the existing canonical provision run. A unique full
 * common-geometry word sequence identifies the field to corrupt; no payload or
 * native allocator is created and no hard-coded byte offset guesses a consumer.
 */
TEST(NgramExecutionProvision, AttentionPhaseScheduleWireRoundTripRejectsUnknownAndOldVersion)
{
    using Schedule=qwen4exp::QwenSparseAttentionPhaseSchedule;
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto& profile=source.metadata().memoryProfile();
    for(const auto schedule:{Schedule::Uniform,Schedule::Prefill8Decode33}){
        auto c = consumer(DeviceType::ROCm, ImmutableRowStoragePreference::MemoryMapped);
        c.attention_phase_schedule = schedule;
        c.attention_arithmetic = qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        const auto q=request(profile,{c});const std::array requests{q};const auto wire=serializeImmutableRowTableAdmissionRequests(requests);
        const auto decoded=test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,&profile,q.native_ordering_events,q.retained_host_services);
        ASSERT_EQ(decoded.size(),1u);ASSERT_TRUE(decoded.front().execution_provision);
        EXPECT_EQ(decoded.front().execution_provision->consumers(),q.execution_provision->consumers());
        const auto& consumers=q.execution_provision->consumers();ASSERT_EQ(consumers.size(),1u);
        const auto& a=consumers.front().activation;EXPECT_EQ(a.attention_phase_schedule,schedule);
        auto prior = wire;
        prior.at(4) = 7;
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(prior, 0, &profile,q.native_ordering_events,q.retained_host_services),
                     std::invalid_argument);
        std::vector<std::uint8_t> words;
        for(const auto value:{std::uint32_t(a.local_d_ff),std::uint32_t(a.local_n_heads),std::uint32_t(a.local_n_kv_heads),std::uint32_t(a.local_vocab),
            std::uint32_t(a.replicated_dense_decode),std::uint32_t(a.routed_compute_policy),std::uint32_t(a.mtp_terminal_logits_layout),std::uint32_t(schedule)})
            for(int shift=0;shift<32;shift+=8)words.push_back(std::uint8_t(value>>shift));
        const auto found=std::search(wire.begin(),wire.end(),words.begin(),words.end());ASSERT_NE(found,wire.end());
        ASSERT_EQ(std::search(found+1,wire.end(),words.begin(),words.end()),wire.end());
        const auto offset=std::size_t(found-wire.begin())+words.size()-4;
        for(const std::uint32_t invalid:{2u,255u,256u,0x7fffffffu}){
            auto bad=wire;for(int byte=0;byte<4;++byte)bad.at(offset+byte)=std::uint8_t(invalid>>(8*byte));
            try{(void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(bad,0,&profile,q.native_ordering_events,q.retained_host_services);FAIL()<<"Unknown schedule accepted";}
            catch(const std::invalid_argument& error){EXPECT_NE(std::string(error.what()).find("attention phase schedule"),std::string::npos);}
        }
    }
}
/** @test Consumer identity includes schedule and restore rejects unknown typed enum values. */
TEST(NgramExecutionProvision, AttentionPhaseScheduleIsPartOfConsumerAndRestoreIdentity)
{
    using Schedule=qwen4exp::QwenSparseAttentionPhaseSchedule;
    test::Qwen4ExpPlanningGGUFFixture file;PlanningModelSource source(file.path());const auto& profile=source.metadata().memoryProfile();
    auto c=consumer(DeviceType::ROCm,ImmutableRowStoragePreference::MemoryMapped);const auto q=request(profile,{c});
    const auto original=q.execution_provision->consumers();ASSERT_FALSE(original.empty());auto changed=original;
    changed.front().activation.attention_phase_schedule=Schedule::Prefill8Decode33;
    EXPECT_FALSE(changed.front()==original.front());
    changed.front().activation.attention_phase_schedule=static_cast<Schedule>(255);
    EXPECT_THROW((void)test::MemoryPlannerOrderingReplayAccess::restore(profile,q.requested,q.input,changed,
        q.execution_provision->executionPlan(),q.execution_provision->requiredBase(),q.native_ordering_events,q.retained_host_services),std::invalid_argument);
}

/** @test Predictor ownership is preserved and authenticated by source provision and wire identity. */
TEST(NgramExecutionProvision, PredictorStorageOwnershipSurvivesWireAndRejectsUnknownPolicies)
{
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    const auto &profile=source.metadata().memoryProfile();
    for (const auto policy : {MTPShiftedKVHeadLayout::PrimaryTensorParallelShard,
                             MTPShiftedKVHeadLayout::FullModelPerParticipant})
    {
        auto c=consumer(DeviceType::CPU,ImmutableRowStoragePreference::RAM);
        c.mtp_shifted_kv_head_layout=policy;
        const auto q=request(profile,{c});
        ASSERT_TRUE(q.execution_provision);
        ASSERT_EQ(q.execution_provision->consumers().size(),1u);
        const auto &original=q.execution_provision->consumers().front();
        EXPECT_EQ(original.activation.mtp_shifted_kv_head_layout,policy);
        const std::array requests{q};
        const auto wire=serializeImmutableRowTableAdmissionRequests(requests);
        const auto decoded=test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire,0,&profile,q.native_ordering_events,q.retained_host_services);
        ASSERT_EQ(decoded.size(),1u);
        EXPECT_EQ(decoded.front().execution_provision->consumers(),q.execution_provision->consumers());
        auto old=wire; old.at(4)=8;
        EXPECT_THROW(test::ImmutableRowTableAdmissionWireReplayAccess::parse(old,0,&profile,q.native_ordering_events,q.retained_host_services),std::invalid_argument);
        auto changed=q.execution_provision->consumers();
        changed.front().activation.mtp_shifted_kv_head_layout=policy==MTPShiftedKVHeadLayout::FullModelPerParticipant
            ? MTPShiftedKVHeadLayout::PrimaryTensorParallelShard : MTPShiftedKVHeadLayout::FullModelPerParticipant;
        EXPECT_NE(changed.front(),original);
        changed.front().activation.mtp_shifted_kv_head_layout=static_cast<MTPShiftedKVHeadLayout>(255);
        EXPECT_THROW(test::MemoryPlannerOrderingReplayAccess::restore(profile,q.requested,q.input,changed,
            q.execution_provision->executionPlan(),q.execution_provision->requiredBase(),q.native_ordering_events,q.retained_host_services),std::invalid_argument);
    }
}

/** @test Base arithmetic is a strict wire/cohort identity scalar, including values that would
 * narrow to valid enums. */
TEST(NgramExecutionProvision,
     AttentionBaseArithmeticWireAndRestoreRejectUnknownAndConflictingPrograms)
{
    using A = qwen4exp::QwenSparseAttentionArithmetic;
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    const auto &profile = source.metadata().memoryProfile();
    auto c = consumer(DeviceType::ROCm, ImmutableRowStoragePreference::MemoryMapped);
    c.attention_arithmetic = A::TileFP16WithFP32Totals;
    const auto q = request(profile, {c});
    const std::array requests{q};
    const auto wire = serializeImmutableRowTableAdmissionRequests(requests);
    const auto decoded = test::ImmutableRowTableAdmissionWireReplayAccess::parse(wire, 0, &profile,q.native_ordering_events,q.retained_host_services);
    ASSERT_EQ(decoded.size(), 1u);
    EXPECT_EQ(
        decoded.front().execution_provision->consumers().front().activation.attention_arithmetic,
        A::TileFP16WithFP32Totals);
    const auto &a = q.execution_provision->consumers().front().activation;
    std::vector<std::uint8_t> words;
    for (const auto value : {std::uint32_t(a.local_d_ff),
                             std::uint32_t(a.local_n_heads),
                             std::uint32_t(a.local_n_kv_heads),
                             std::uint32_t(a.local_vocab),
                             std::uint32_t(a.replicated_dense_decode),
                             std::uint32_t(a.routed_compute_policy),
                             std::uint32_t(a.mtp_terminal_logits_layout),
                             std::uint32_t(a.attention_phase_schedule),
                             std::uint32_t(a.attention_arithmetic)})
        for (int shift = 0; shift < 32; shift += 8)
            words.push_back(std::uint8_t(value >> shift));
    const auto found = std::search(wire.begin(), wire.end(), words.begin(), words.end());
    ASSERT_NE(found, wire.end());
    ASSERT_EQ(std::search(found + 1, wire.end(), words.begin(), words.end()), wire.end());
    const auto offset = std::size_t(found - wire.begin()) + words.size() - 4;
    for (const std::uint32_t invalid : {2u, 255u, 256u, 257u, 0x7fffffffu})
    {
        auto bad = wire;
        for (int byte = 0; byte < 4; ++byte)
            bad.at(offset + byte) = std::uint8_t(invalid >> (byte * 8));
        EXPECT_THROW((void)test::ImmutableRowTableAdmissionWireReplayAccess::parse(bad, 0, &profile,q.native_ordering_events,q.retained_host_services),
                     std::invalid_argument);
    }
    auto changed = q.execution_provision->consumers();
    const auto original = changed.front();
    changed.front().activation.attention_arithmetic = A::FixedFP32;
    EXPECT_FALSE(changed.front() == original);
    changed.front().activation.attention_arithmetic = static_cast<A>(255);
    EXPECT_THROW((void)test::MemoryPlannerOrderingReplayAccess::restore(
                     profile,
                     q.requested,
                     q.input,
                     changed,
                     q.execution_provision->executionPlan(),
                     q.execution_provision->requiredBase(),q.native_ordering_events,q.retained_host_services),
                 std::invalid_argument);
}

/** @test A CPU-only startup receiver restores remote GPU metadata using installed budgets, never a local worker. */
TEST(NgramExecutionProvision, CPUReceiverRestoresRemoteGPUInstalledPlanningWithoutNativeContext)
{
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    const auto& profile=source.metadata().memoryProfile();
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})
    for(const auto preference:{ImmutableRowStoragePreference::RAM,ImmutableRowStoragePreference::MemoryMapped}) {
        SCOPED_TRACE(::testing::Message()<<int(backend)<<":"<<int(preference));
        auto config=consumer(backend,preference);
        // Sender rank0's immutable installed budgeting is metadata. This CPU
        // receiver owns no prepared native GPU worker for that remote device.
        config.native_ordering_events=NativeOrderingEventBudgetProjection::installed();
        const std::vector<std::vector<DevicePlanConfig>> groups{{config}};
        const auto original=MemoryPlanner::immutableRowTableAdmissionRequest(profile,*config.ngram_execution_policy,
            groups,MemoryPlanner::immutableRowTableUploadBindings(profile,groups),ImmutableRowTableHostPlacement::onNode(3));
        ASSERT_TRUE(original);ASSERT_TRUE(original->execution_provision);
        const auto wire=serializeImmutableRowTableAdmissionRequests(std::array{*original});
        const auto restored=parseImmutableRowTableAdmissionRequests(wire,0,&profile);
        ASSERT_EQ(restored.size(),1u);const auto& actual=restored.front();
        ASSERT_TRUE(actual.execution_provision);
        EXPECT_EQ(actual.requested,original->requested);
        EXPECT_EQ(actual.input.extent(),original->input.extent());
        EXPECT_EQ(actual.input.hostPlacement(),original->input.hostPlacement());
        EXPECT_EQ(actual.execution_provision->source(),original->execution_provision->source());
        EXPECT_EQ(actual.execution_provision->consumers(),original->execution_provision->consumers());
        EXPECT_EQ(actual.execution_provision->executionPlan().summary(),original->execution_provision->executionPlan().summary());
        EXPECT_EQ(actual.execution_provision->requiredBase().summary(),original->execution_provision->requiredBase().summary());
        EXPECT_EQ(actual.contributions.ram.summary(),original->contributions.ram.summary());
        EXPECT_EQ(actual.contributions.mmap.summary(),original->contributions.mmap.summary());
        EXPECT_THROW(parseImmutableRowTableAdmissionRequests(wire,1,&profile),std::invalid_argument);
        auto foreign=profile;qwen4exp::updatePlanningGeometry(foreign,[](auto &pg){--pg.geometry.ple_table_rows;});
        EXPECT_THROW(parseImmutableRowTableAdmissionRequests(wire,0,&foreign),std::invalid_argument);
        auto truncated=wire;truncated.pop_back();
        EXPECT_THROW(parseImmutableRowTableAdmissionRequests(truncated,0,&profile),std::invalid_argument);
    }
}

/** @test Fixed storage and actual PLE reader widths are independent original pipeline coordinates. */
TEST(NgramExecutionProvision, PipelineFixedHeadProjectionPreservesOriginalRolesAndUnequalWidths)
{
    const auto roster = [](std::initializer_list<int> widths) {
        std::vector<std::vector<PhysicalMemoryAllocatorIdentity>> result;
        int ordinal = 19;
        for (const int width : widths) {
            auto& stage = result.emplace_back();
            for (int member = 0; member < width; ++member) {
                stage.push_back({3, DeviceId::rocm(ordinal)});
                ordinal -= 2;
            }
        }
        return result;
    };
    const auto q7 = roster({4, 4});
    const auto fixed = ImmutableFixedHeadPipelineProjection::checked(3, 0, 16, 9, q7);
    ASSERT_EQ(fixed.owners().size(), 8u);
    ASSERT_EQ(fixed.consumers().size(), 4u);
    for (std::size_t reader = 0; reader < q7.front().size(); ++reader) {
        const auto& local = fixed.owners()[2 * reader];
        const auto& remote = fixed.owners()[2 * reader + 1];
        EXPECT_EQ(local.allocator, q7[0][reader]);
        EXPECT_EQ(remote.allocator, q7[1][reader]);
        EXPECT_EQ(local.first_head, static_cast<int>(4 * reader));
        EXPECT_EQ(remote.first_head, local.first_head + 2);
        EXPECT_EQ(remote.head_count, 2);
        EXPECT_EQ(remote.consumer_index, static_cast<int>(reader));
        EXPECT_EQ(fixed.assembledHeadCount(reader), 4);
        EXPECT_EQ(fixed.endpointCount(local.allocator), 2u);
        EXPECT_EQ(fixed.endpointCount(remote.allocator), 2u);
        const auto request = fixed.edgeScratch(local.allocator, remote.allocator, 9, 33);
        const auto service = fixed.edgeScratch(remote.allocator, remote.allocator, 9, 33);
        EXPECT_EQ(request.ids_offset, 0u);
        EXPECT_EQ(request.ids_bytes, 9u * 2u * sizeof(std::int64_t));
        EXPECT_EQ(request.native_offset, request.ids_bytes);
        EXPECT_EQ(request.native_bytes, 9u * 2u * 33u);
        EXPECT_FALSE(request.service_rows_offset);
        ASSERT_TRUE(service.service_rows_offset);
        EXPECT_EQ(fixed.readerResponseRowsOffset(local.allocator, 9, 33), service.service_rows_offset);
        EXPECT_EQ(fixed.scratchBytes(local.allocator, 9, 33), *service.service_rows_offset + 8);
        EXPECT_EQ(fixed.gatheredHeadCount(reader), 16);
        EXPECT_EQ(fixed.scratchBytes(remote.allocator, 9, 33), *service.service_rows_offset + 8);
    }

    const auto unequal = roster({1, 3, 5});
    const auto split = ImmutableFixedHeadPipelineProjection::checked(3, 1, 16, 17, unequal);
    ASSERT_EQ(split.owners().size(), 9u);
    ASSERT_EQ(split.consumers().size(), 3u);
    EXPECT_EQ(split.consumerStage(), 1);
    EXPECT_EQ(split.maximumRows(), 17);
    int heads = 0;
    for (const auto& owner : split.owners()) {
        EXPECT_EQ(owner.first_head, heads);
        EXPECT_GT(owner.head_count, 0);
        EXPECT_EQ(owner.allocator, unequal.at(owner.stage_index).at(owner.participant_index));
        heads += owner.head_count;
    }
    EXPECT_EQ(heads, 16);
    EXPECT_EQ(split.assembledHeadCount(0) + split.assembledHeadCount(1) + split.assembledHeadCount(2), 16);
    EXPECT_EQ(split.endpointCount(unequal[1][0]), 4u);
    EXPECT_TRUE(split.requiresVariableGather());
    for (int reader = 0; reader < 3; ++reader)
        EXPECT_EQ(split.gatheredHeadCount(reader), 16 - split.assembledHeadCount(reader));
    const auto singleton_roster = roster({1, 1, 1});
    const auto singleton = ImmutableFixedHeadPipelineProjection::checked(3, 1, 16, 17, singleton_roster);
    EXPECT_FALSE(singleton.requiresVariableGather());
    EXPECT_EQ(singleton.gatheredHeadCount(0), 0);
    EXPECT_EQ(singleton.assembledHeadCount(0), 16);
    EXPECT_TRUE(singleton.readerResponseRowsOffset(singleton_roster[1][0], 17, 33));
    EXPECT_THROW((void)split.scratchBytes(unequal[1][0], 16, 33), std::invalid_argument);
    EXPECT_THROW((void)split.edgeScratch(unequal[1][0], unequal[2][1], 17, 33), std::invalid_argument);
    auto invalid = unequal;
    invalid[2][0] = invalid[1][0];
    EXPECT_THROW((void)ImmutableFixedHeadPipelineProjection::checked(3, 1, 16, 17, invalid), std::invalid_argument);
    invalid = unequal;
    invalid[2][0].world_rank = 4;
    EXPECT_THROW((void)ImmutableFixedHeadPipelineProjection::checked(3, 1, 16, 17, invalid), std::invalid_argument);
    invalid = unequal;
    invalid[2][0].device = DeviceId::cuda(0);
    EXPECT_THROW((void)ImmutableFixedHeadPipelineProjection::checked(3, 1, 16, 17, invalid), std::invalid_argument);
    EXPECT_THROW((void)ImmutableFixedHeadPipelineProjection::checked(3, 1, 8, 17, unequal), std::invalid_argument);
}

/** @test Complete prepriced fixed pipeline admission charges only final native ranges after the frozen base. */
TEST(NgramExecutionProvision, PipelineFixedHeadFinalAdmissionPricesAllOriginalStorageAndPreservesFrozenBase)
{
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    const auto& profile = source.metadata().memoryProfile();
    const auto upload = resolveGPUWeightLoadMemoryGeometry(
        maximumGGUFTensorPayloadBytes(source.loader().getModel()), {});
    const std::vector<std::vector<PhysicalMemoryAllocatorIdentity>> roster{
        {{0, DeviceId::rocm(7)}, {0, DeviceId::rocm(2)}, {0, DeviceId::rocm(9)}, {0, DeviceId::rocm(1)}},
        {{0, DeviceId::rocm(8)}, {0, DeviceId::rocm(3)}, {0, DeviceId::rocm(5)}, {0, DeviceId::rocm(0)}}};
    const auto &fn = *qwen4exp::memoryGeometry(profile);
    const auto projection = std::make_shared<const ImmutableFixedHeadPipelineProjection>(
        ImmutableFixedHeadPipelineProjection::checked(0, 0, fn.ple_heads, 32, roster));
    ImmutableRowTablePolicy policy{.storage = ImmutableRowStoragePreference::VRAM};
    policy.distribution = ImmutableRowTableDistribution::FixedHeadSharded;
    std::vector<DevicePlanConfig> flattened;
    for (std::size_t stage = 0; stage < roster.size(); ++stage) {
        std::vector<DeviceId> devices;
        for (const auto& member : roster[stage])
            devices.push_back(member.device);
        // A rank-local TP domain consumes the same explicit head/KV assignment
        // as loading. The four participants share two KV heads; a bare shard
        // fraction cannot describe that valid replicated KV ownership.
        const auto tp = TensorParallelConfig::equalSplit(
            static_cast<int>(devices.size()), profile.n_heads, profile.n_kv_heads,
            profile.d_ff, profile.vocab_size, devices, KVHeadCoveragePolicy::QueryInterval);
        for (std::size_t index = 0; index < roster[stage].size(); ++index) {
            auto config = consumer(DeviceType::ROCm, ImmutableRowStoragePreference::VRAM);
            config.device = roster[stage][index].device;
            config.first_layer = static_cast<int>(24 * stage);
            config.last_layer = config.first_layer + 23;
            config.total_shards = static_cast<int>(roster[stage].size());
            config.shard_index = static_cast<int>(index);
            config.bindTensorParallelAssignment(tp.forRank(config.shard_index));
            config.local_tp_backend = CollectiveBackendType::RCCL;
            config.local_pipeline_backend = CollectiveBackendType::RCCL;
            config.ngram_fixed_head_pipeline = projection;
            config.ordinary_weight_load_geometry = upload;
            config.weight_load_staging.host_bytes = upload.host_staging_bytes;
            config.weight_load_staging.device_bytes = upload.staging_bytes;
            if (stage == 0) {
                config.ngram_execution_policy = policy;
                config.ngram_tp_topology = ImmutableRowTableTPTopology::HomogeneousPipelineRankLocal;
            } else {
                config.ngram_execution_policy.reset();
            }
            flattened.push_back(std::move(config));
        }
    }
    test::shareRecordedNgramHostServices(flattened);
    std::vector<std::vector<DevicePlanConfig>> groups{
        {flattened.begin(), flattened.begin() + 4}, {flattened.begin() + 4, flattened.end()}};
    const auto frozenBase = [&](const auto& plan_groups) {
        PhysicalMemoryPlanBuilder base;
        const auto fixed = MemoryPlanner::planGroups(profile, plan_groups);
        for (const auto& group : fixed)
            for (const auto& line : group.physicalPlan().resources())
                base.add(line);
        return base.build();
    };
    const auto request = [&](const auto& plan_groups) {
        const auto uploads = MemoryPlanner::immutableRowTableUploadBindings(profile, plan_groups);
        EXPECT_EQ(uploads.size(), 8u);
        return MemoryPlanner::immutableRowTableAdmissionRequest(profile, policy, plan_groups, uploads,
            ImmutableRowTableHostPlacement::onNode(3)).value();
    };
    const auto base = frozenBase(groups);
    const auto admission = request(groups);
    const auto selected = ImmutableRowTablePlacementPlanner::select(admission, base);
    ASSERT_TRUE(selected.placement->isFixedHeadShards());
    ASSERT_EQ(selected.placement->fixedHeadPipeline(), projection.get());
    EXPECT_EQ(selected.placement->terminalObservationMode(), ImmutableRowTableObservationMode::FixedHeadPipeline);
    const auto standalone = Qwen4ExpFixedHeadShards::declare(selected.placement->extent(), fn.ple_head_offsets,
        fn.ple_head_vocab_sizes, roster.front());
    EXPECT_EQ(standalone->terminalObservationMode(), ImmutableRowTableObservationMode::FixedHeadStandalone);
    EXPECT_FALSE(standalone->fixedHeadPipeline());
    ASSERT_EQ(selected.placement->consumers().size(), 4u);
    ASSERT_EQ(selected.placement->allocators().size(), 8u);
    EXPECT_THROW((void)selected.placement->lookupForConsumer(roster[1][0]), std::invalid_argument);
    EXPECT_NO_THROW((void)selected.placement->lookupForConsumer(roster[0][0]));
    EXPECT_THROW((void)serializeImmutableRowTableAdmissionRequests(std::span(&admission, 1)),
        std::invalid_argument);
    std::uint64_t next = 0;
    for (const auto& member : projection->owners()) {
        // Every original shard holder is an allocator, including the later
        // stage that does not execute PLE. Storage ownership must not grant
        // permission to consume lookup output from that stage.
        EXPECT_TRUE(selected.placement->containsAllocator(member.allocator));
        if (member.stage_index == projection->consumerStage())
            EXPECT_NO_THROW((void)selected.placement->lookupForConsumer(member.allocator));
        else
            EXPECT_THROW((void)selected.placement->lookupForConsumer(member.allocator), std::invalid_argument);
        const auto range = selected.placement->fixedHeadSourceRangeFor(member.allocator);
        EXPECT_EQ(range.firstRow(), next);
        next += range.rows();
        EXPECT_EQ(bytes(base, member.allocator, PhysicalMemoryOwner::ImmutableTableStorage), 0u);
        EXPECT_EQ(bytes(selected.physical_plan, member.allocator, PhysicalMemoryOwner::ImmutableTableStorage),
            range.nativeBytes());
        EXPECT_GE(bytes(base, member.allocator, PhysicalMemoryOwner::ActivationTransportStaging),
            projection->endpointCount(member.allocator) * NativeCountedAllGatherLayout(1).bytes());
        for (std::size_t index = 0; index < PhysicalMemoryBOM::ownerCount(); ++index) {
            const auto owner = PhysicalMemoryBOM::ownerAt(index);
            if (owner != PhysicalMemoryOwner::ImmutableTableStorage)
                EXPECT_EQ(bytes(base, member.allocator, owner), bytes(selected.physical_plan, member.allocator, owner));
        }
    }
    EXPECT_EQ(next, admission.input.extent().rows());

    auto short_groups = groups;
    const auto* tail = selected.physical_plan.find(roster[1].front());
    ASSERT_NE(tail, nullptr);
    short_groups[1][0].device_free_bytes = tail->totalBytes() - 1;
    const auto short_base = frozenBase(short_groups);
    ASSERT_TRUE(short_base.fits());
    EXPECT_THROW((void)ImmutableRowTablePlacementPlanner::select(request(short_groups), short_base),
        PhysicalMemoryCapacityExhausted);
}

/** @test Startup wire replay retains each real TP4 fragment coordinate used by the activation arena. */
TEST(NgramExecutionProvision, TensorShardedTP4WireRetainsOriginalSharedAssignment)
{
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    auto profile=source.metadata().memoryProfile();
    // The generic QFN fixture records square-compatible projection metadata.
    // Give its non-square shared triplet the exact current native K axes.
    for(auto& tensor:profile.tensors)
    {
        if(tensor.name.ends_with("ffn_gate_shexp.weight") ||
           tensor.name.ends_with("ffn_up_shexp.weight"))
            tensor.K=profile.d_model;
        if(tensor.name.ends_with("ffn_down_shexp.weight"))
            tensor.K=profile.expert_shared_feed_forward_length;
    }
    auto configs=fixedHeadConsumers(profile,DeviceType::ROCm,4,false,
        resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(source.loader().getModel()),{}));
    for(auto& config:configs)
    {
        config.routed_compute_policy=RoutedExpertComputePolicy::TensorSharded;
        config.ngram_execution_policy->distribution=ImmutableRowTableDistribution::Replicated;
    }
    const auto original=request(profile,configs);
    const std::array requests{original};
    const auto frame=ImmutableRowTableAdmissionSendFrame::prepare(requests,0,&profile);
    const auto parsed=test::ImmutableRowTableAdmissionWireReplayAccess::parse(
        frame.bytes(),0,&profile,original.native_ordering_events,original.retained_host_services);
    ASSERT_EQ(parsed.size(),1u);
    const auto& consumers=parsed.front().execution_provision->consumers();
    ASSERT_EQ(consumers.size(),4u);
    for(const auto& consumer:consumers)
    {
        const auto position=consumer.activation.shard_index;
        ASSERT_GE(position,0);
        ASSERT_LT(position,4);
        const auto& config=configs.at(position);
        EXPECT_EQ(consumer.resource.device,config.device);
        EXPECT_EQ(consumer.activation.shared_tp_assignment,config.tensor_parallel_assignment);
        ASSERT_TRUE(consumer.activation.shared_tp_assignment);
        EXPECT_EQ(consumer.activation.shared_tp_assignment->d_ff_start,position*160);
        EXPECT_EQ(consumer.activation.shared_tp_assignment->d_ff_count,160);
    }
    auto absent=configs;
    absent.back().tensor_parallel_assignment.reset();
    EXPECT_THROW((void)request(profile,absent),std::invalid_argument);
}
#ifdef HAVE_ROCM
/** @test PMA includes the same exact retained serial-family requirement declared by the graph. */
TEST(RetainedM1WorkspaceAdmission, OriginalTP4ContinuationPricesSealedWorkspace)
{
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    auto profile=source.metadata().memoryProfile();
    for(auto& tensor:profile.tensors)
    {
        if(tensor.name.ends_with("ffn_gate_shexp.weight") ||
           tensor.name.ends_with("ffn_up_shexp.weight"))
            tensor.K=profile.d_model;
        if(tensor.name.ends_with("ffn_down_shexp.weight"))
            tensor.K=profile.expert_shared_feed_forward_length;
    }
    auto configs=fixedHeadConsumers(profile,DeviceType::ROCm,4,false,
        resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(source.loader().getModel()),{}));
    for(auto& config:configs)
    {
        config.routed_compute_policy=RoutedExpertComputePolicy::TensorSharded;
        config.ngram_execution_policy->distribution=ImmutableRowTableDistribution::Replicated;
    }
    WorkspaceRequirements requirement;
    MoEWorkspaceBuffers::add(requirement, MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
        FullNativeHCFFNBarrierLayout::bytes * MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
        WorkspaceContentLifetime::SerialGraphFamily);
    ASSERT_NE(requirement.find(MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER),nullptr);
    const auto extent=requirement.total_bytes_with_alignment();
    ASSERT_GT(extent,0u);
    const auto plan=MemoryPlanner::plan(profile,configs).physicalPlan();
    auto fixture_without_fragments=configs;
    for(auto& config:fixture_without_fragments)
        config.routed_compute_policy=RoutedExpertComputePolicy::Replicated;
    const auto staged=MemoryPlanner::plan(profile,fixture_without_fragments).physicalPlan();
    for(const auto& config:configs)
    {
        const auto* retained=plan.find({config.world_rank,config.device});
        const auto* ordinary=staged.find({config.world_rank,config.device});
        ASSERT_NE(retained,nullptr);
        ASSERT_NE(ordinary,nullptr);
        EXPECT_EQ(retained->bytes(PhysicalMemoryOwner::ExecutionWorkspace),
            ordinary->bytes(PhysicalMemoryOwner::ExecutionWorkspace)+
                (qfnRetainedM1HCFFNEnabled(false)?extent:0));
    }
}
#endif

/** @test Cross-node CPU FixedHeadSharded + RAM admits exact half-head source ranges and round-trips over the admission wire. */
TEST(NgramExecutionProvision, CPUFixedHeadShardedRAMAdmitsExactHalfRangesAndWireRoundTrips)
{
    test::Qwen4ExpPlanningGGUFFixture file;
    PlanningModelSource source(file.path());
    const auto &profile = source.metadata().memoryProfile();
    ASSERT_NE(qwen4exp::memoryGeometry(profile), nullptr);
    const auto &fn = *qwen4exp::memoryGeometry(profile);
    ASSERT_EQ(fn.ple_heads, 16u);

    ImmutableRowTablePolicy policy;
    policy.storage = ImmutableRowStoragePreference::RAM;
    policy.distribution = ImmutableRowTableDistribution::FixedHeadSharded;
    EXPECT_TRUE(policy.isCPUFixedHeadSharded());
    EXPECT_FALSE(policy.isGPUFixedHeadSharded());
    EXPECT_NO_THROW(policy.validate());

    std::size_t sum_native_bytes = 0;
    for (int shard = 0; shard < 2; ++shard)
    {
        RankExecutionPlan plan;
        plan.rank = shard;
        plan.hostname = shard == 0 ? "amx-host-0" : "amx-host-1";
        plan.primary_device = GlobalDeviceAddress::cpu(0, plan.hostname);
        plan.first_layer = 0;
        plan.last_layer = profile.mainLayerCount() - 1;
        plan.has_embedding = true;
        plan.has_lm_head = true;
        plan.global_tp_domain_id = 0;
        plan.global_tp_domain_size = 2;
        plan.global_tp_rank_in_domain = shard;
        plan.weight_shard.total_shards = 2;
        plan.weight_shard.shard_index = shard;
        plan.runtime.max_seq_len = 64;
        plan.runtime.batch_size = 1;
        plan.runtime.mtp.enabled = false;
        plan.runtime.mtp.draft_tokens = 0;
        plan.runtime.mtp.graph_capacity_draft_tokens = 0;
        plan.runtime.ngram_table_policy = policy;

        RankInventory inventory;
        inventory.rank = shard;
        inventory.hostname = plan.hostname;
        inventory.cpu_worker_threads = 4;
        inventory.cpu_cores = 4;
        inventory.cpu_execution = test::kSyntheticCPUExecutionGeometry;
        inventory.cpu.memory_bytes = 64ull << 30;
        inventory.cpu.free_memory_bytes = 60ull << 30;

        auto configs = buildRankMemoryPlanInputs({
            .model = profile,
            .plan = plan,
            .inventory = inventory,
            .weight_load_geometry = std::nullopt,
            .snapshot_capacity = std::nullopt,
            .captured_prefill_buckets = std::nullopt});
        ASSERT_EQ(configs.size(), 1u);
        configs[0].activation_seq_len = 32;
        EXPECT_EQ(configs[0].ngram_tp_topology, ImmutableRowTableTPTopology::HomogeneousFullMainGlobalCPU);

        const auto frozen = MemoryPlanner::plan(profile, configs).physicalPlan();
        ASSERT_TRUE(frozen.fits());
        const std::vector<std::vector<DevicePlanConfig>> groups{configs};
        const auto req = MemoryPlanner::immutableRowTableAdmissionRequest(
            profile, policy, groups, {}, ImmutableRowTableHostPlacement::taskPolicy());
        ASSERT_TRUE(req.has_value());

        // Verify admission wire serialization & parsing on sender_rank == shard.
        const auto frame = ImmutableRowTableAdmissionSendFrame::prepare(
            std::span<const ImmutableRowTableAdmissionRequest>(&*req, 1u), shard, &profile);
        const auto decoded = parseImmutableRowTableAdmissionRequests(frame.bytes(), shard, &profile);
        ASSERT_EQ(decoded.size(), 1u);

        const auto chosen = ImmutableRowTablePlacementPlanner::select(decoded.front(), frozen);
        ASSERT_TRUE(chosen.placement->isCPUFixedHeadShard());
        EXPECT_FALSE(chosen.placement->isFixedHeadShards());
        EXPECT_TRUE(chosen.physical_plan.fits());
        EXPECT_EQ(chosen.placement->lookupForConsumer({shard, DeviceId::cpu()}),
                  ImmutableRowLookupExecution::FixedHeadShardCPU);

        const auto coords = chosen.placement->cpuFixedHeadCoordinates();
        EXPECT_EQ(coords.shard_index, shard);
        EXPECT_EQ(coords.total_shards, 2);
        EXPECT_EQ(coords.first_head, static_cast<std::size_t>(shard * 8));
        EXPECT_EQ(coords.head_count, 8u);

        const auto range = chosen.placement->cpuFixedHeadSourceRange();
        const std::uint64_t expected_begin = shard == 0 ? 0 : fn.ple_head_offsets[8];
        const std::uint64_t expected_end = shard == 0
            ? fn.ple_head_offsets[8]
            : fn.ple_table_rows;
        EXPECT_EQ(range.firstRow(), expected_begin);
        EXPECT_EQ(range.rows(), expected_end - expected_begin);
        sum_native_bytes += range.nativeBytes();

        const auto *host_bom = chosen.physical_plan.find({shard, DeviceId::cpu()});
        ASSERT_NE(host_bom, nullptr);
        const auto expected_ram = ImmutableRowTable::physicalBytesForNativeExtent(
            range.nativeBytes(), ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM));
        EXPECT_EQ(host_bom->bytes(PhysicalMemoryOwner::ImmutableTableStorage), expected_ram);
    }
    EXPECT_EQ(sum_native_bytes, fn.ple_table_native_bytes);
}
