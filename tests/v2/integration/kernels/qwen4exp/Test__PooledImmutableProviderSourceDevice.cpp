/**
 * @file Test__PooledImmutableProviderSourceDevice.cpp
 * @brief Retained real-provider pooled graph for the full loadable native-format inventory and sparse high-row IQ4_NL.
 *
 * Original canonical-format rows and sparse IQ4_NL high rows use the real subordinate service. The
 * production graph builder records every owner/coordinator/source operation;
 * no diagnostic delivery producer substitutes bytes or ACKs. Input uploads and
 * terminal readbacks below are test boundaries, never inference fallbacks.
 * Rejection traces add only a recorded invalid-input producer before original
 * captured phases; their scalar oracle and recorded resets grant no recovery claim.
 * Cold-declaration replay leaves original ID/output storage unprepared through
 * production graph creation and identity/contract queries; the actual executor
 * then materializes storage before capture-only seals retain its allocations.
 * Original local gates remain; new cross-vendor reader component gates retain
 * the same real-provider/root authorities through independent complete captures.
 */
#include "fixtures/qwen4exp/PooledImmutableNativeReplayBytes.h"
#include "fixtures/execution/RetainedHostServiceFixture.h"
#include "planning/ClusterInventoryGatherer.h"
#include "fixtures/qwen4exp/ImmutableLookupWorkerGateReplayAccess.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPLEBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "memory/CPUMappedPublicationRoot.h"
#include <numeric>
#include <atomic>
#ifdef LLAMINAR_POOLED_NATIVE_PROGRAM_DIAGNOSTIC
#include "fixtures/execution/RetainedHostServiceCalibrationAccess.h"
#endif
#include "execution/qwen4exp/PooledImmutableLocalLookupGraph.h"
#include "execution/qwen4exp/PooledImmutableParticipantReadGraph.h"
#include "execution/qwen4exp/PooledImmutableCompleteCohort.h"
#include "execution/qwen4exp/PooledImmutableParticipantRetirementGraph.h"
#include "PooledACKReadyCancellation.h"
#include "kernels/qwen4exp/PooledImmutableSourcePreparedStorage.h"
#include "kernels/qwen4exp/ImmutableLookupDecode.h"
#include "memory/CPUTensorStorageDeclaration.h"
#include "tensors/NativeTensorExtent.h"
#include "backends/BackendManager.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/GPUGraphMemoryContract.h"
#include "fixtures/backends/PreparedNativeLookupFixture.h"
#include "fixtures/qwen4exp/PooledImmutableFactoryReplayAccess.h"
#include "execution/qwen4exp/PooledImmutableDirectedLookupGraph.h"
#include "fixtures/backends/RetainedParticipantGraphExecutableFixtureAccess.h"
#include "backends/NativeOrderingEventGroup.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "transfer/TransferEngine.h"
#include "utils/EmbeddingVerifierFormats.h"
#include "fixtures/qwen4exp/PooledFormatReplayGroup.h"
#include "utils/PooledNgramReplayTrace.h"
#include "fixtures/qwen4exp/PooledImmutableNativeSourceFixture.h"
#include "execution/compute_stages/stages/qwen4exp/PooledImmutableNativePhaseStage.h"
#include "kernels/qwen4exp/PooledImmutableNativeOps.h"
#define LLAMINAR_POOLED_IDENTITY_REJECTION_TESTS 1
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <array>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <map>
#include <type_traits>
#include <unistd.h>
namespace llaminar2::test {
namespace {
namespace q=qwen4exp;namespace n=q::pooled_native;namespace p=n::p;
#include "PooledImmutableProviderReplay.inc"
/** @brief Actual native source-only/positive-owner successful cycle and request reset, serially on one explicit participant. */
void providerReplay(DeviceId device, unsigned slots){
    if(!hasCPUBackend())initCPUBackend(-1);
    std::vector<ProviderReplaySpec> specs;
    for(auto maximum:{32u,513u})specs.push_back({std::make_shared<ProviderFile>(),maximum,slots,slots?2u:0u,maximum<=512?n::OriginalIdWidth::UInt32:n::OriginalIdWidth::UInt64});
    ProviderReplayPrograms programs(specs);programs.prepare(device);
    for(std::size_t i=0;i<specs.size();++i)programs.run(i,[&](ProviderReplay& replay){const auto maximum=replay.maximum;
        replay.admit(1);replay.replay(std::array<std::uint64_t,2>{101,102});replay.fullSourceCapacity();replay.replay(std::array<std::uint64_t,2>{101,102});
        const auto hot=maximum<=512?900:ProviderFile::High;std::vector<std::uint64_t> large(maximum,hot);large[0]=700;large[1]=701;
        replay.replay(large);replay.replay(std::array<std::uint64_t,1>{hot});replay.replay({});replay.close();
        replay.admit(2);replay.replay(std::array<std::uint64_t,1>{hot});replay.replay(large);replay.close();replay.rejectUniqueOverflow();
    });programs.retire();
}
/** @brief Use the same original retained graph for real provider failure and GPU-owned exact I/O abort. */
void providerFailureReplay(DeviceId device, unsigned slots){
    if(!hasCPUBackend())initCPUBackend(-1);
    std::vector<ProviderReplaySpec> specs;std::vector<bool> aborts;
    for(const bool abort:{false,true}){specs.push_back({std::make_shared<ProviderFile>(),513,slots,slots?2u:0u,n::OriginalIdWidth::UInt64});aborts.push_back(abort);}
    ProviderReplayPrograms programs(specs);programs.prepare(device);
    for(std::size_t i=0;i<specs.size();++i)programs.run(i,[&](ProviderReplay& replay){const bool abortBeforePublication=aborts[i];
        replay.admit(1);replay.replay(std::array<std::uint64_t,2>{101,102});replay.close();
            replay.admit(2);std::vector<std::uint64_t> original(513,ProviderFile::High);original[0]=700;original[1]=701;
            replay.replayFailure(original,abortBeforePublication);
    });programs.retire();
}
#include "PooledCrossVendorReadReplay.inc"
#include "PooledExactIdentityBoundaryReplay.inc"
#include "PooledCrossVendorMultiOwnerReplay.inc"
#include <chrono>

/** @brief Cross the canonical original-native inventory through the new actual pooled source consumer on one backend. */
void providerAllFormatsReplay(DeviceId device, bool productionPLE, unsigned slots, PooledFormatReplayGroup group){
    if(!hasCPUBackend())initCPUBackend(-1);std::vector<ProviderReplaySpec> specs;std::vector<std::string> labels;
    std::size_t supported=0,unsupported=0;
    for(const auto& entry:embeddingVerifierFormats()){
        const std::size_t columns=entry.prepared_native_quantized?768:257;
        auto original=entry.create({97,columns},1701);const auto format=providerFormat(original->native_type());
        if(!format){requireProvider(original->native_type()==TensorType::Q8_1,"Canonical embedding format has no supported original GGUF provider descriptor");
            EXPECT_THROW((void)ggufToTensorType(static_cast<GGUFTensorType>(9)),std::invalid_argument);
            std::cout<<"POOLED_PROVIDER_FORMAT_UNSUPPORTED format="<<entry.label<<" reason=no_original_GGUF_provider_descriptor\n";++unsupported;continue;}
        if (!group.includes(supported++)) continue;
        specs.push_back({std::make_shared<ProviderFile>(*original,*format,columns),productionPLE?64u:33u,slots,slots?2u:0u,productionPLE?n::OriginalIdWidth::UInt64:n::OriginalIdWidth::UInt32,productionPLE});
        labels.emplace_back(entry.label);
    }
    ProviderReplayPrograms programs(specs);programs.prepare(device);
    for(std::size_t i=0;i<specs.size();++i)programs.run(i,[&](ProviderReplay& replay){auto& file=replay.file;const auto columns=file.columns,slots=std::size_t(replay.slots);const auto& label=labels[i];
                    std::cout<<"POOLED_PROVIDER_FORMAT format="<<label<<" columns="<<columns<<" row_bytes="<<file.row_bytes<<" slots="<<slots
                        <<" source_row_key_bits=32 original_id_bits="<<(productionPLE?64:32)<<" production_ple="<<productionPLE<<'\n';
                    if(productionPLE){
                        std::vector<std::uint64_t> large(64,81),small(16,81),first(16,1);
                        large[0]=79;large[1]=80;first[1]=2;
                        replay.admit(1);replay.replay(first);replay.fullSourceCapacity(16);
                        replay.replay(large);replay.replay(small);replay.replay({});replay.close();
                        replay.admit(2);replay.replay(first);replay.replay(large);replay.replay({});replay.close();
                    }else{
                        replay.admit(1);replay.replay(std::array<std::uint64_t,2>{1,2});replay.fullSourceCapacity(16);
                        std::vector<std::uint64_t> large(33,81);large[0]=79;large[1]=80;
                        replay.replay(large);replay.replay(std::array<std::uint64_t,1>{81});replay.replay({});replay.close();
                        replay.admit(2);replay.replay(std::array<std::uint64_t,3>{1,2,1});replay.replay(large);
                        std::array<std::uint64_t,16> fresh;for(std::size_t i=0;i<fresh.size();++i)fresh[i]=48+i;replay.replay(fresh);replay.replay({});replay.close();
                    }
    });programs.retire();
    EXPECT_EQ(unsupported,1u);EXPECT_EQ(supported+unsupported,embeddingVerifierFormats().size());
    std::cout<<"POOLED_PROVIDER_FORMAT_INVENTORY supported="<<supported<<" unsupported="<<unsupported<<" source_only_and_positive_owner=1 capture_reset_empty_tail=1\n";
}
/** @brief Execute the model builder's exact INT64/token-count lookup helper through retained native capture. */
void productionPLELookupReplay(DeviceId device){
    if(!hasCPUBackend())initCPUBackend(-1);std::vector<ProviderReplaySpec> specs;
    for(auto slots:{0u,4u})specs.push_back({std::make_shared<ProviderFile>(),64,slots,slots?2u:0u,n::OriginalIdWidth::UInt64,true});
    ProviderReplayPrograms programs(specs);programs.prepare(device);
    for(std::size_t i=0;i<specs.size();++i)programs.run(i,[&](ProviderReplay& replay){auto& file=replay.file;
        const auto signature=replay.boundary->captureIdentity();
        const auto ids=replay.arena->getSharedTensor(BufferId::QFN_NGRAM_ROW_IDS),count=replay.arena->getSharedTensor(BufferId::PREFILL_CHUNK_GEOMETRY);
        const auto output=replay.arena->getSharedTensor(BufferId::QFN_PLE_EMBEDDING);
        const auto tokens=DeviceRowRange::deviceCounted(4,static_cast<const std::int32_t*>(count->gpu_data_ptr()));
        ComputeGraph narrowed,missing;
        EXPECT_THROW(appendPooledImmutablePLELookupGraph(narrowed,*replay.arena,replay.boundary,replay.code,tokens,
            (q::PooledNativeTensorSpan{ids,BufferId::QFN_NGRAM_ROW_IDS,0,64*sizeof(std::uint32_t)}),
            (q::PooledNativeTensorSpan{count,BufferId::PREFILL_CHUNK_GEOMETRY,0,4}),*replay.control,
            (q::PooledNativeTensorSpan{output,BufferId::QFN_PLE_EMBEDDING,0,output->size_bytes()}),"narrowed","narrowed_gather"),std::invalid_argument);
        EXPECT_THROW(appendPooledImmutablePLELookupGraph(missing,*replay.arena,replay.boundary,replay.code,tokens,
            (q::PooledNativeTensorSpan{ids,BufferId::QFN_NGRAM_ROW_IDS,0,64*sizeof(std::uint64_t)}),std::nullopt,*replay.control,
            (q::PooledNativeTensorSpan{output,BufferId::QFN_PLE_EMBEDDING,0,output->size_bytes()}),"missing","missing_gather"),std::invalid_argument);
        EXPECT_TRUE(narrowed.getExecutionOrder().empty());EXPECT_TRUE(missing.getExecutionOrder().empty());
        const auto* reader=replay.compute.getNode("ple_gather");ASSERT_TRUE(reader);
        EXPECT_EQ(reader->stage->type(),ComputeStageType::QWEN4EXP_NGRAM_LOOKUP);
        const auto dump=reader->stage->getDumpInfo();ASSERT_EQ(dump.outputs.size(),1u);
        EXPECT_EQ(dump.outputs.front().rows,4u);EXPECT_EQ(dump.outputs.front().cols,16*file.columns);
        std::vector<std::uint64_t> large(64,ProviderFile::High),small(16,900);
        for(std::size_t i=0;i<large.size();++i){if(i%4==1)large[i]=7;else if(i%4==2)large[i]=700;}
        EXPECT_NE(std::memcmp(file.original(ProviderFile::High).data(),file.original(7).data(),file.row_bytes),0);
        for(std::size_t i=0;i<small.size();++i)if(i%2)small[i]=ProviderFile::High;
        replay.admit(1);replay.replay(large);replay.replay(small);replay.replay({});replay.close();
        replay.admit(2);replay.replay(large);replay.replay(small);replay.close();
        EXPECT_EQ(replay.boundary->captureIdentity(),signature);
        const auto observation=replay.boundary->pooledStorage()->retainedOwnerObservation();
        EXPECT_EQ(observation.authority().get(),replay.memory.get());
        EXPECT_EQ(observation.lookupStagingBytes(),replay.memory->claimedBytes(device,PhysicalMemoryOwner::ImmutableLookupStaging,
            PhysicalMemoryMaterializationKind::NewAllocation));
    });programs.retire();
}
/** @brief Disjoint ACK cancellation frontier cases so each process admits one spec (<= 4 GiB host graph budget). */
enum class ProviderACKReadyCase : unsigned { C0Cancel = 0, PositiveCancel = 1, OriginalUncheckedControl = 2 };
/** @brief Replay full/partial/empty and request reset through one actual ACK/fill/cancellation frontier twenty times. */
void pooledACKReadyCancellation(DeviceId device, ProviderACKReadyCase mode){
    if(!hasCPUBackend())initCPUBackend(-1);
    const unsigned slots=(mode==ProviderACKReadyCase::C0Cancel)?0u:2u;
    const auto interleaving=(mode==ProviderACKReadyCase::OriginalUncheckedControl)
        ?ACKInterleaving::OriginalUnchecked900
        :ACKInterleaving::Cancel900BeforeReady;
    std::vector<ProviderReplaySpec> specs{
        {std::make_shared<ProviderFile>(),64,slots,0,n::OriginalIdWidth::UInt64,false,OwnerAdmission::Original,interleaving}
    };
    ProviderReplayPrograms programs(specs);programs.prepare(device);
    if(mode==ProviderACKReadyCase::OriginalUncheckedControl){
        programs.run(0,[&](ProviderReplay& original){
            const std::vector<std::uint64_t> warm(64,7);original.admit(1);original.replay(warm);original.close();
            std::vector<std::uint64_t> cancelled(17,7);cancelled.back()=900;
            original.admit(2);original.cancelledACK(cancelled);original.close();
            std::cout<<"POOLED_ACK_ORIGINAL_UNCHECKED_CONTROL expected_ready900=1 expected_promotions=1 expected_consumed_witness=1\n";
        });
    }else{
        programs.run(0,[&](ProviderReplay& replay){
            auto* retained=replay.graph;const auto identity=replay.identity;std::uint64_t epoch=0;
            for(unsigned iteration=0;iteration<20;++iteration){
                const std::vector<std::uint64_t> warm(64,7);
                replay.admit(++epoch);replay.replay(warm);replay.replay({});replay.close();
                const auto count=iteration%3==0?64u:iteration%3==1?17u:1u;
                std::vector<std::uint64_t> cancelled(count,7);cancelled.back()=900;
                replay.admit(++epoch);replay.cancelledACK(cancelled);replay.close();
                replay.admit(++epoch);replay.replay(warm);replay.replay({});replay.close();
                EXPECT_EQ(replay.graph,retained);EXPECT_EQ(replay.boundary->captureIdentity(),identity);
            }
        });
    }
    programs.retire();
}
/**
 * @brief Replay original cold declarations, exact arena materialization and strict post-capture root seals.
 * @param device Explicit CUDA or ROCm participant; no backend substitution is admitted.
 * @param slots Admitted owner cache slot capacity (0 or 4).
 * @param highEnvelope False runs {16, 64}; true runs {256, 1024}, bounding each process to <= 2 specs (<= 8 GiB).
 * @note C0 and positive cache ownership share the real RAM/SSD provider. Full,
 * partial, empty and repeated request resets reuse the same retained graph.
 */
void productionColdArenaSealReplay(DeviceId device, unsigned slots, bool highEnvelope){
    if(!hasCPUBackend())initCPUBackend(-1);std::vector<ProviderReplaySpec> specs;
    const std::array<unsigned, 2> maxima = highEnvelope ? std::array<unsigned, 2>{256u, 1024u}
                                                        : std::array<unsigned, 2>{16u, 64u};
    for(auto maximum:maxima)specs.push_back({std::make_shared<ProviderFile>(),maximum,slots,slots?2u:0u,n::OriginalIdWidth::UInt64,true,OwnerAdmission::Original,ACKInterleaving::None,ActivationPreparation::ColdGraph});
    ProviderReplayPrograms programs(specs);programs.prepare(device);
    for(std::size_t i=0;i<specs.size();++i)programs.run(i,[&](ProviderReplay& replay){const auto maximum=replay.maximum;
        std::vector<std::uint64_t> large(maximum,ProviderFile::High),small(16,700);
        for(std::uint64_t generation=1;generation<=3;++generation){
            replay.admit(generation);replay.replay(large);replay.replay(small);replay.replay({});replay.close();
        }
        const auto ids=replay.arena->getSharedTensor(BufferId::QFN_NGRAM_ROW_IDS);
        const auto output=replay.arena->getSharedTensor(BufferId::QFN_PLE_EMBEDDING);
        // Retained shared arena roles reject substitution before a stage could
        // acquire another owner's pointer, including rebinding the same root.
        EXPECT_FALSE(replay.arena->bindExternalBuffer(BufferId::QFN_NGRAM_ROW_IDS,ids.get()));
        EXPECT_FALSE(replay.arena->bindExternalBuffer(BufferId::QFN_PLE_EMBEDDING,output.get()));
        auto* reader=replay.compute.getNode("ple_gather")->stage.get();
        EXPECT_NO_THROW(reader->graphCaptureVariantSignature());
        replay.join();
        // Real allocator leases reject retirement while the retained executable
        // owns these original activation pointers. No fake pointer or runtime
        // generation is installed to manufacture a physically invalid state.
        EXPECT_THROW(replay.backend->free(output->gpu_data_ptr(),device.ordinal),std::logic_error);
        EXPECT_THROW(replay.backend->free(ids->gpu_data_ptr(),device.ordinal),std::logic_error);
        EXPECT_NO_THROW(reader->graphCaptureVariantSignature());
        auto* begin=replay.compute.getNode(replay.compute.getExecutionOrder().front())->stage.get();
        EXPECT_NO_THROW(begin->graphCaptureVariantSignature());
    });programs.retire();
}
/** @brief Reject actual foreign equal-sized owner leases before source roots publish. */
void productionSourceAuthorityRejection(DeviceId device){
    if(!hasCPUBackend())initCPUBackend(-1);std::vector<ProviderReplaySpec> specs;
    for(auto slots:{0u,4u})specs.push_back({std::make_shared<ProviderFile>(),64,slots,slots?2u:0u,n::OriginalIdWidth::UInt64,true,OwnerAdmission::RejectForeignAuthority});
    ProviderReplayPrograms programs(specs);programs.prepare(device);
    for(std::size_t i=0;i<specs.size();++i)programs.run(i,[](ProviderReplay&){});programs.retire();
}
}
/** @brief The actual source file belongs to the original process guardian, including abrupt-exit cleanup. */
TEST(PooledImmutableProviderSourceDevice,ProviderBackingUsesOwnedTemporaryRoot){
    const auto* declared=std::getenv("TMPDIR");ASSERT_NE(declared,nullptr);ASSERT_NE(*declared,'\0');
    const auto owner=std::filesystem::canonical(declared);ASSERT_NE(owner,std::filesystem::path("/tmp"));
    const std::array<std::uint64_t,2> rows{1,65537};std::string path;
    {ProviderFile file(1048576,rows);path=file.path;
        EXPECT_EQ(std::filesystem::canonical(path).parent_path(),owner);
        EXPECT_TRUE(std::filesystem::exists(path));EXPECT_EQ(file.descriptor().path,path);}
    EXPECT_FALSE(std::filesystem::exists(path));
}
/** @brief One original cache capacity and one disjoint group of source formats. */
class ProviderFormatReplay : public ::testing::TestWithParam<std::tuple<unsigned, unsigned>> {};
INSTANTIATE_TEST_SUITE_P(CapacityAndFormats, ProviderFormatReplay,
    ::testing::Combine(::testing::Values(0u, 3u), ::testing::Range(0u, PooledFormatReplayGroup::Count)),
    [](const ::testing::TestParamInfo<ProviderFormatReplay::ParamType>& info) {
        const auto slots = std::get<0>(info.param);
        const auto group = std::get<1>(info.param);
        return std::string(slots == 0u ? "C0Group" : "PositiveGroup") + std::to_string(group);
    });

/** @brief One original cache capacity (C0 or positive) per process (<= 2 specs, <= 6 GiB). */
class ProviderCapacityReplay : public ::testing::TestWithParam<unsigned> {};
INSTANTIATE_TEST_SUITE_P(Capacity, ProviderCapacityReplay, ::testing::Values(0u, 4u),
    [](const ::testing::TestParamInfo<ProviderCapacityReplay::ParamType>& info) {
        return info.param == 0u ? "C0" : "Positive";
    });

/** @brief Disjoint ACK cancellation frontier cases (1 spec, <= 4 GiB per process). */
class ProviderACKReadyCancellation : public ::testing::TestWithParam<ProviderACKReadyCase> {};
INSTANTIATE_TEST_SUITE_P(ACKCase, ProviderACKReadyCancellation,
    ::testing::Values(ProviderACKReadyCase::C0Cancel,
                      ProviderACKReadyCase::PositiveCancel,
                      ProviderACKReadyCase::OriginalUncheckedControl),
    [](const ::testing::TestParamInfo<ProviderACKReadyCancellation::ParamType>& info) {
        switch (info.param) {
            case ProviderACKReadyCase::C0Cancel: return std::string("C0Cancel");
            case ProviderACKReadyCase::PositiveCancel: return std::string("PositiveCancel");
            case ProviderACKReadyCase::OriginalUncheckedControl: return std::string("OriginalUncheckedControl");
        }
        return std::string("Unknown");
    });

/** @brief Cold arena sealing retains each row envelope pair (<= 2 specs, <= 8 GiB) for one cache capacity. */
class ProviderColdArenaSeal : public ::testing::TestWithParam<std::tuple<unsigned, bool>> {};
INSTANTIATE_TEST_SUITE_P(Capacity, ProviderColdArenaSeal,
    ::testing::Combine(::testing::Values(0u, 4u), ::testing::Values(false, true)),
    [](const ::testing::TestParamInfo<ProviderColdArenaSeal::ParamType>& info) {
        const auto slots = std::get<0>(info.param);
        const auto highEnvelope = std::get<1>(info.param);
        return std::string(slots == 0u ? "C0" : "Positive") + (highEnvelope ? "High" : "Low");
    });
#ifdef HAVE_CUDA
TEST_P(ProviderFormatReplay, CUDACapturedRealProviderAllFormatsReplay) {
    const auto [slots, group] = GetParam();
    providerAllFormatsReplay(DeviceId::cuda(0), false, slots, PooledFormatReplayGroup(group));
}
TEST_P(ProviderCapacityReplay, CUDACapturedRealProviderFailureReplay){providerFailureReplay(DeviceId::cuda(0), GetParam());}
TEST_P(ProviderCapacityReplay, CUDACapturedRealProviderResetReplay){providerReplay(DeviceId::cuda(0), GetParam());}
TEST(PooledImmutableProviderSourceDevice,CUDAProductionPLEInt64RepeatedTokenReplay){productionPLELookupReplay(DeviceId::cuda(0));}
TEST_P(ProviderFormatReplay, CUDAProductionPLEAllFormatsReplay) {
    const auto [slots, group] = GetParam();
    providerAllFormatsReplay(DeviceId::cuda(0), true, slots, PooledFormatReplayGroup(group));
}
TEST_P(ProviderACKReadyCancellation, CUDAACKReadyCancellationReplay){pooledACKReadyCancellation(DeviceId::cuda(0), GetParam());}
TEST_P(ProviderColdArenaSeal, CUDAProductionColdArenaSealReplay) {
    const auto [slots, highEnvelope] = GetParam();
    productionColdArenaSealReplay(DeviceId::cuda(0), slots, highEnvelope);
}
TEST(PooledImmutableProviderSourceDevice,CUDAProductionSourceAuthorityRejection){productionSourceAuthorityRejection(DeviceId::cuda(0));}
#endif
#ifdef HAVE_ROCM
TEST_P(ProviderFormatReplay, ROCmCapturedRealProviderAllFormatsReplay) {
    const auto [slots, group] = GetParam();
    providerAllFormatsReplay(DeviceId::rocm(0), false, slots, PooledFormatReplayGroup(group));
}
TEST_P(ProviderCapacityReplay, ROCmCapturedRealProviderFailureReplay){providerFailureReplay(DeviceId::rocm(0), GetParam());}
TEST_P(ProviderCapacityReplay, ROCmCapturedRealProviderResetReplay){providerReplay(DeviceId::rocm(0), GetParam());}
TEST(PooledImmutableProviderSourceDevice,ROCmProductionPLEInt64RepeatedTokenReplay){productionPLELookupReplay(DeviceId::rocm(0));}
TEST_P(ProviderFormatReplay, ROCmProductionPLEAllFormatsReplay) {
    const auto [slots, group] = GetParam();
    providerAllFormatsReplay(DeviceId::rocm(0), true, slots, PooledFormatReplayGroup(group));
}
TEST_P(ProviderACKReadyCancellation, ROCmACKReadyCancellationReplay){pooledACKReadyCancellation(DeviceId::rocm(0), GetParam());}
TEST_P(ProviderColdArenaSeal, ROCmProductionColdArenaSealReplay) {
    const auto [slots, highEnvelope] = GetParam();
    productionColdArenaSealReplay(DeviceId::rocm(0), slots, highEnvelope);
}
TEST(PooledImmutableProviderSourceDevice,ROCmProductionSourceAuthorityRejection){productionSourceAuthorityRejection(DeviceId::rocm(0));}
#endif
#ifdef HAVE_CUDA
/** @test Explicit observed NoPeer mode reuses production capture, live-byte and reset oracles. */
TEST(PooledImmutableProviderSourceDevice,NoPeerCapturedCUDAConsumerCUDAStorageC0ReadAllFormats){crossVendorReadFormats(DeviceId::cuda(0),DeviceId::cuda(1),0);}
TEST(PooledImmutableProviderSourceDevice,NoPeerCapturedCUDAConsumerCUDAStoragePositiveReadAllFormats){crossVendorReadFormats(DeviceId::cuda(0),DeviceId::cuda(1),3);}
#endif
#ifdef HAVE_ROCM
/** @test Symmetric ROCm NoPeer mode rejects incompatible hardware rather than substituting transport. */
TEST(PooledImmutableProviderSourceDevice,NoPeerCapturedROCmConsumerROCmStorageC0ReadAllFormats){crossVendorReadFormats(DeviceId::rocm(0),DeviceId::rocm(1),0);}
TEST(PooledImmutableProviderSourceDevice,NoPeerCapturedROCmConsumerROCmStoragePositiveReadAllFormats){crossVendorReadFormats(DeviceId::rocm(0),DeviceId::rocm(1),3);}
#endif
#if defined(HAVE_CUDA) && defined(HAVE_ROCM)
/** @brief Each process admits one 4-slot cross-vendor cold-prefill lifecycle case. */
class CrossVendorColdPrefillReplay : public ::testing::TestWithParam<CrossVendorColdPrefillCase> {};
/** @test Actual cold reset words, response admission, repeated captured reset and sticky failure across opposite-vendor source owners. */
TEST_P(CrossVendorColdPrefillReplay, CUDAConsumerROCmStorage) {
    crossVendorColdPrefillLifecycle(DeviceId::cuda(0), DeviceId::rocm(0), GetParam());
}
/** @test Symmetric actual ROCm source/CUDA owner first-error lifecycle. */
TEST_P(CrossVendorColdPrefillReplay, ROCmConsumerCUDAStorage) {
    crossVendorColdPrefillLifecycle(DeviceId::rocm(0), DeviceId::cuda(0), GetParam());
}
INSTANTIATE_TEST_SUITE_P(ColdPrefillCase, CrossVendorColdPrefillReplay,
    ::testing::Values(CrossVendorColdPrefillCase::C0Lifecycle,
                      CrossVendorColdPrefillCase::PositiveLifecycle,
                      CrossVendorColdPrefillCase::PreLookupException),
    [](const ::testing::TestParamInfo<CrossVendorColdPrefillReplay::ParamType>& info) {
        switch (info.param) {
            case CrossVendorColdPrefillCase::C0Lifecycle: return std::string("C0");
            case CrossVendorColdPrefillCase::PositiveLifecycle: return std::string("Positive");
            case CrossVendorColdPrefillCase::PreLookupException: return std::string("PreLookupException");
        }
        return std::string("Unknown");
    });
/** @brief Each process admits and retires the original graph population for its format group. */
class CrossVendorCapturedReadFormats : public ::testing::TestWithParam<unsigned> {};

TEST_P(CrossVendorCapturedReadFormats, CUDAConsumerROCmStorageC0) {
    crossVendorReadFormats(DeviceId::cuda(0), DeviceId::rocm(0), 0, GetParam());
}
TEST_P(CrossVendorCapturedReadFormats, CUDAConsumerROCmStoragePositive) {
    crossVendorReadFormats(DeviceId::cuda(0), DeviceId::rocm(0), 3, GetParam());
}
TEST_P(CrossVendorCapturedReadFormats, ROCmConsumerCUDAStorageC0) {
    crossVendorReadFormats(DeviceId::rocm(0), DeviceId::cuda(0), 0, GetParam());
}
TEST_P(CrossVendorCapturedReadFormats, ROCmConsumerCUDAStoragePositive) {
    crossVendorReadFormats(DeviceId::rocm(0), DeviceId::cuda(0), 3, GetParam());
}
INSTANTIATE_TEST_SUITE_P(FormatGroups, CrossVendorCapturedReadFormats,
                         ::testing::Range(0u, PooledFormatReplayGroup::Count));
#endif

#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
using RejectionFault = identity_fixture::IdentityFault;
/** @brief Pin identities can duplicate a row, unique index or slot in the captured request. */
class CooperativePinRejection : public ::testing::TestWithParam<RejectionFault> {};
/** @brief Allocation identities can also name a foreign owner or interval. */
class CooperativeAllocationRejection : public ::testing::TestWithParam<RejectionFault> {};
INSTANTIATE_TEST_SUITE_P(OriginalFaults, CooperativePinRejection,
    ::testing::Values(RejectionFault::DuplicateRow, RejectionFault::DuplicateUnique,
                      RejectionFault::DuplicateSlot));
INSTANTIATE_TEST_SUITE_P(OriginalFaults, CooperativeAllocationRejection,
    ::testing::Values(RejectionFault::DuplicateRow, RejectionFault::DuplicateUnique,
                      RejectionFault::ForeignOwner, RejectionFault::ForeignInterval));

#ifdef HAVE_CUDA
/** @test Actual CUDA Pin live identity threshold 63, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin63){exactIdentityNativeBoundary(DeviceId::cuda(0),63,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA Pin live identity threshold 64, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin64){exactIdentityNativeBoundary(DeviceId::cuda(0),64,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA Pin live identity threshold 65, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin65){exactIdentityNativeBoundary(DeviceId::cuda(0),65,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA RetainedPinsAndAllocation live identity threshold 63, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation63){exactIdentityNativeBoundary(DeviceId::cuda(0),63,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual CUDA RetainedPinsAndAllocation live identity threshold 64, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation64){exactIdentityNativeBoundary(DeviceId::cuda(0),64,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual CUDA RetainedPinsAndAllocation live identity threshold 65, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation65){exactIdentityNativeBoundary(DeviceId::cuda(0),65,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
#endif
#ifdef HAVE_ROCM
/** @test Actual ROCm Pin live identity threshold 63, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin63){exactIdentityNativeBoundary(DeviceId::rocm(0),63,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm Pin live identity threshold 64, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin64){exactIdentityNativeBoundary(DeviceId::rocm(0),64,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm Pin live identity threshold 65, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin65){exactIdentityNativeBoundary(DeviceId::rocm(0),65,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm RetainedPinsAndAllocation live identity threshold 63, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation63){exactIdentityNativeBoundary(DeviceId::rocm(0),63,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual ROCm RetainedPinsAndAllocation live identity threshold 64, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation64){exactIdentityNativeBoundary(DeviceId::rocm(0),64,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual ROCm RetainedPinsAndAllocation live identity threshold 65, retained capture/reset and exact owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation65){exactIdentityNativeBoundary(DeviceId::rocm(0),65,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}

#endif
#ifdef HAVE_CUDA
/** @test Actual CUDA cooperative identity live127, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin127){exactIdentityNativeBoundary(DeviceId::cuda(0),127,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA cooperative identity live128, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin128){exactIdentityNativeBoundary(DeviceId::cuda(0),128,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA cooperative identity live129, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin129){exactIdentityNativeBoundary(DeviceId::cuda(0),129,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA cooperative identity live255, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin255){exactIdentityNativeBoundary(DeviceId::cuda(0),255,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA cooperative identity live256, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin256){exactIdentityNativeBoundary(DeviceId::cuda(0),256,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA cooperative identity live257, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin257){exactIdentityNativeBoundary(DeviceId::cuda(0),257,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA cooperative identity live513, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDAPin513){exactIdentityNativeBoundary(DeviceId::cuda(0),513,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual CUDA cooperative identity live127, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation127){exactIdentityNativeBoundary(DeviceId::cuda(0),127,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual CUDA cooperative identity live128, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation128){exactIdentityNativeBoundary(DeviceId::cuda(0),128,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual CUDA cooperative identity live129, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation129){exactIdentityNativeBoundary(DeviceId::cuda(0),129,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual CUDA cooperative identity live255, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation255){exactIdentityNativeBoundary(DeviceId::cuda(0),255,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual CUDA cooperative identity live256, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation256){exactIdentityNativeBoundary(DeviceId::cuda(0),256,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual CUDA cooperative identity live257, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation257){exactIdentityNativeBoundary(DeviceId::cuda(0),257,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual CUDA cooperative identity live513, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityCUDARetainedPinsAndAllocation513){exactIdentityNativeBoundary(DeviceId::cuda(0),513,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
#endif
#ifdef HAVE_ROCM
/** @test Actual ROCm cooperative identity live127, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin127){exactIdentityNativeBoundary(DeviceId::rocm(0),127,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm cooperative identity live128, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin128){exactIdentityNativeBoundary(DeviceId::rocm(0),128,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm cooperative identity live129, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin129){exactIdentityNativeBoundary(DeviceId::rocm(0),129,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm cooperative identity live255, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin255){exactIdentityNativeBoundary(DeviceId::rocm(0),255,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm cooperative identity live256, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin256){exactIdentityNativeBoundary(DeviceId::rocm(0),256,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm cooperative identity live257, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin257){exactIdentityNativeBoundary(DeviceId::rocm(0),257,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm cooperative identity live513, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmPin513){exactIdentityNativeBoundary(DeviceId::rocm(0),513,ExactIdentityBoundaryTrace::Pin);}
/** @test Actual ROCm cooperative identity live127, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation127){exactIdentityNativeBoundary(DeviceId::rocm(0),127,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual ROCm cooperative identity live128, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation128){exactIdentityNativeBoundary(DeviceId::rocm(0),128,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual ROCm cooperative identity live129, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation129){exactIdentityNativeBoundary(DeviceId::rocm(0),129,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual ROCm cooperative identity live255, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation255){exactIdentityNativeBoundary(DeviceId::rocm(0),255,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual ROCm cooperative identity live256, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation256){exactIdentityNativeBoundary(DeviceId::rocm(0),256,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual ROCm cooperative identity live257, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation257){exactIdentityNativeBoundary(DeviceId::rocm(0),257,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}
/** @test Actual ROCm cooperative identity live513, original capture/reset and complete owner evidence. */
TEST(PooledImmutableProviderSourceDevice,ExactIdentityROCmRetainedPinsAndAllocation513){exactIdentityNativeBoundary(DeviceId::rocm(0),513,ExactIdentityBoundaryTrace::RetainedPinsAndAllocation);}

#endif
#ifdef HAVE_CUDA
/** @test Actual captured CUDA Pin malformed65 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativePinRejection, CUDAPin65Row32){exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,false,GetParam());}
/** @test Actual captured CUDA Pin malformed65 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativePinRejection, CUDAPin65Row64){exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,true,GetParam());}
/** @test Actual captured CUDA Pin malformed257 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativePinRejection, CUDAPin257Row32){exactIdentityNativeRejection(DeviceId::cuda(0),257,n::OwnerAction::Pin,false,GetParam());}
/** @test Actual captured CUDA Pin malformed257 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativePinRejection, CUDAPin257Row64){exactIdentityNativeRejection(DeviceId::cuda(0),257,n::OwnerAction::Pin,true,GetParam());}
/** @test Actual captured CUDA Free malformed65 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, CUDAFree65Row32){exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::AcceptFree,false,GetParam());}
/** @test Actual captured CUDA Free malformed65 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, CUDAFree65Row64){exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::AcceptFree,true,GetParam());}
/** @test Actual captured CUDA Free malformed257 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, CUDAFree257Row32){exactIdentityNativeRejection(DeviceId::cuda(0),257,n::OwnerAction::AcceptFree,false,GetParam());}
/** @test Actual captured CUDA Free malformed257 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, CUDAFree257Row64){exactIdentityNativeRejection(DeviceId::cuda(0),257,n::OwnerAction::AcceptFree,true,GetParam());}
/** @test Actual captured CUDA Victim malformed65 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, CUDAVictim65Row32){exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::AcceptVictim,false,GetParam());}
/** @test Actual captured CUDA Victim malformed65 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, CUDAVictim65Row64){exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::AcceptVictim,true,GetParam());}
/** @test Actual captured CUDA Victim malformed257 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, CUDAVictim257Row32){exactIdentityNativeRejection(DeviceId::cuda(0),257,n::OwnerAction::AcceptVictim,false,GetParam());}
/** @test Actual captured CUDA Victim malformed257 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, CUDAVictim257Row64){exactIdentityNativeRejection(DeviceId::cuda(0),257,n::OwnerAction::AcceptVictim,true,GetParam());}
#endif
#ifdef HAVE_ROCM
/** @test Actual captured ROCm Pin malformed65 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativePinRejection, ROCmPin65Row32){exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,false,GetParam());}
/** @test Actual captured ROCm Pin malformed65 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativePinRejection, ROCmPin65Row64){exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,true,GetParam());}
/** @test Actual captured ROCm Pin malformed257 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativePinRejection, ROCmPin257Row32){exactIdentityNativeRejection(DeviceId::rocm(0),257,n::OwnerAction::Pin,false,GetParam());}
/** @test Actual captured ROCm Pin malformed257 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativePinRejection, ROCmPin257Row64){exactIdentityNativeRejection(DeviceId::rocm(0),257,n::OwnerAction::Pin,true,GetParam());}
/** @test Actual captured ROCm Free malformed65 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, ROCmFree65Row32){exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::AcceptFree,false,GetParam());}
/** @test Actual captured ROCm Free malformed65 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, ROCmFree65Row64){exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::AcceptFree,true,GetParam());}
/** @test Actual captured ROCm Free malformed257 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, ROCmFree257Row32){exactIdentityNativeRejection(DeviceId::rocm(0),257,n::OwnerAction::AcceptFree,false,GetParam());}
/** @test Actual captured ROCm Free malformed257 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, ROCmFree257Row64){exactIdentityNativeRejection(DeviceId::rocm(0),257,n::OwnerAction::AcceptFree,true,GetParam());}
/** @test Actual captured ROCm Victim malformed65 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, ROCmVictim65Row32){exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::AcceptVictim,false,GetParam());}
/** @test Actual captured ROCm Victim malformed65 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, ROCmVictim65Row64){exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::AcceptVictim,true,GetParam());}
/** @test Actual captured ROCm Victim malformed257 identities, physical Row32, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, ROCmVictim257Row32){exactIdentityNativeRejection(DeviceId::rocm(0),257,n::OwnerAction::AcceptVictim,false,GetParam());}
/** @test Actual captured ROCm Victim malformed257 identities, physical Row64, original scalar oracle. */
TEST_P(CooperativeAllocationRejection, ROCmVictim257Row64){exactIdentityNativeRejection(DeviceId::rocm(0),257,n::OwnerAction::AcceptVictim,true,GetParam());}

#endif
#endif

#if defined(HAVE_CUDA) && defined(HAVE_ROCM)
/** @test Complete actual cross-vendor 2-owner Positive trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorCUDAConsumer2ROCmOwnersPositiveReplay){crossVendorMultiOwnerTrajectory(DeviceId::cuda(0),{DeviceId::rocm(1),DeviceId::rocm(0)},{3,3});}
/** @test Complete actual cross-vendor 2-owner MixedC0 trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorCUDAConsumer2ROCmOwnersMixedC0Replay){crossVendorMultiOwnerTrajectory(DeviceId::cuda(0),{DeviceId::rocm(1),DeviceId::rocm(0)},{0,3});}
/** @test Complete actual cross-vendor 2-owner AllC0 trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorCUDAConsumer2ROCmOwnersAllC0Replay){crossVendorMultiOwnerTrajectory(DeviceId::cuda(0),{DeviceId::rocm(1),DeviceId::rocm(0)},{0,0});}
/** @test Complete actual cross-vendor 4-owner Positive trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorCUDAConsumer4ROCmOwnersPositiveReplay){crossVendorMultiOwnerTrajectory(DeviceId::cuda(0),{DeviceId::rocm(3),DeviceId::rocm(2),DeviceId::rocm(1),DeviceId::rocm(0)},{3,3,3,3});}
/** @test Complete actual cross-vendor 4-owner MixedC0 trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorCUDAConsumer4ROCmOwnersMixedC0Replay){crossVendorMultiOwnerTrajectory(DeviceId::cuda(0),{DeviceId::rocm(3),DeviceId::rocm(2),DeviceId::rocm(1),DeviceId::rocm(0)},{1,0,0,3});}
/** @test Complete actual cross-vendor 4-owner AllC0 trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorCUDAConsumer4ROCmOwnersAllC0Replay){crossVendorMultiOwnerTrajectory(DeviceId::cuda(0),{DeviceId::rocm(3),DeviceId::rocm(2),DeviceId::rocm(1),DeviceId::rocm(0)},{0,0,0,0});}
/** @test Complete actual cross-vendor 2-owner Positive trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorROCmConsumer2CUDAOwnersPositiveReplay){crossVendorMultiOwnerTrajectory(DeviceId::rocm(0),{DeviceId::cuda(1),DeviceId::cuda(0)},{3,3});}
/** @test Complete actual cross-vendor 2-owner MixedC0 trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorROCmConsumer2CUDAOwnersMixedC0Replay){crossVendorMultiOwnerTrajectory(DeviceId::rocm(0),{DeviceId::cuda(1),DeviceId::cuda(0)},{0,3});}
/** @test Complete actual cross-vendor 2-owner AllC0 trajectory; hardware absence fails explicitly. */
TEST(PooledImmutableProviderSourceDevice,CrossVendorROCmConsumer2CUDAOwnersAllC0Replay){crossVendorMultiOwnerTrajectory(DeviceId::rocm(0),{DeviceId::cuda(1),DeviceId::cuda(0)},{0,0});}

#endif

/** @test Immutable record rejection and ordered partial pin commit use the actual captured owner. */
#ifdef HAVE_CUDA
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinSlotBoundsEarlyRow32)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinSlotBounds,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinSlotBoundsEarlyRow64)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinSlotBounds,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinSlotBoundsLateRow32)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinSlotBounds,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinSlotBoundsLateRow64)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinSlotBounds,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinOrdinalEarlyRow32)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinOrdinal,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinOrdinalEarlyRow64)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinOrdinal,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinOrdinalLateRow32)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinOrdinal,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinOrdinalLateRow64)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinOrdinal,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinCommitFlagsEarlyRow32)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinCommitFlags,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinCommitFlagsEarlyRow64)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinCommitFlags,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinCommitFlagsLateRow32)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinCommitFlags,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsCUDAPinCommitFlagsLateRow64)
{
    exactIdentityNativeRejection(DeviceId::cuda(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinCommitFlags,false);
}
#endif
#ifdef HAVE_ROCM
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinSlotBoundsEarlyRow32)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinSlotBounds,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinSlotBoundsEarlyRow64)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinSlotBounds,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinSlotBoundsLateRow32)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinSlotBounds,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinSlotBoundsLateRow64)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinSlotBounds,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinOrdinalEarlyRow32)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinOrdinal,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinOrdinalEarlyRow64)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinOrdinal,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinOrdinalLateRow32)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinOrdinal,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinOrdinalLateRow64)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinOrdinal,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinCommitFlagsEarlyRow32)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinCommitFlags,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinCommitFlagsEarlyRow64)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinCommitFlags,true);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinCommitFlagsLateRow32)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,false,identity_fixture::IdentityFault::PinCommitFlags,false);
}
/** @test Actual captured immutable-field rejection or original partial-prefix commit. */
TEST(PooledImmutableProviderSourceDevice,CooperativeFieldsROCmPinCommitFlagsLateRow64)
{
    exactIdentityNativeRejection(DeviceId::rocm(0),65,n::OwnerAction::Pin,true,identity_fixture::IdentityFault::PinCommitFlags,false);
}
#endif

/**
 * @brief Causal native proof through the real ordinary PLE early-demand builder.
 * @param device Actual original native participant. @param backing Real SSD or RAM source.
 * @note No raw diagnostic parent or side lane is used. Useful original hash
 * work must complete while the original CPU worker is held, then unchanged
 * native bytes, ACKs and retirement complete after release. This is component
 * correctness, not model overlap speed or grouped-MTP qualification.
 */
void productionEarlyCurrentCausal(DeviceId device,AdaptiveImmutableRowBacking backing){
    if(!hasCPUBackend())initCPUBackend(-1);
    std::vector<std::uint64_t> authored(112);std::iota(authored.begin(),authored.end(),0);
    ProviderReplaySpec spec;spec.file=std::make_shared<ProviderFile>(4096,authored);spec.maximum=64;spec.uniqueCapacity=64;
    spec.slots=4;spec.hostSlots=backing==AdaptiveImmutableRowBacking::SSD?2:0;spec.width=n::OriginalIdWidth::UInt64;
    spec.tokenQueries=true;spec.sourceBacking=backing;spec.earlyCurrentCausal=true;
    ProviderReplayPrograms programs({spec});programs.prepare(device);
    programs.run(0,[&](ProviderReplay& replay){
        const auto wait=[&](const auto& predicate,const char* detail){
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
            while(!predicate()){requireProvider(std::chrono::steady_clock::now()<deadline,detail);std::this_thread::yield();}
        };
        for(std::uint64_t request=1;request<=2;++request){
            ImmutableLookupWorkerGateReplayAccess::Gate gate(replay.service);
            ImmutableLookupWorkerGateReplayAccess::begin(*replay.boundary,request,replay.stream,gate);
            replay.join();wait([&]{return gate.entered();},"Original delayed source worker never entered");
            bool firstFrame=true;
            for(const std::size_t rows:{4u,1u,0u,4u}){
                std::vector<std::uint64_t> expected(rows*16);for(std::size_t i=0;i<expected.size();++i)expected[i]=(i%16)*7;
                replay.prepareTiming(expected);
                const auto ids=replay.arena->getSharedTensor(BufferId::QFN_NGRAM_ROW_IDS);
                const auto trunk=replay.arena->getSharedTensor(BufferId::STOCHASTIC_DRAFT_TOKEN_IDS);
                for(const auto& output:{ids,trunk}){
                    requireProvider(replay.backend->memset(output->gpu_data_ptr(),0xff,output->size_bytes(),device.ordinal,replay.stream),"Causal output poison failed");
                    TransferEngine::publishDeviceWrite(output.get(),device,replay.stream);
                }
                auto& marker=*static_cast<std::uint32_t*>(replay.causalMarker->mutableHostData());
                std::atomic_ref<std::uint32_t>(marker).store(0,std::memory_order_release);
                replay.launchTiming();
                if(firstFrame){
                    EXPECT_TRUE(gate.held());
                    wait([&]{return std::atomic_ref<std::uint32_t>(marker).load(std::memory_order_acquire)==1;},"Useful trunk cannot retire before original delayed response");
                    EXPECT_TRUE(gate.held());EXPECT_FALSE(gate.timedOut());gate.release();firstFrame=false;
                }
                replay.join();replay.validateTiming(expected);
                const auto actual=replay.read<std::int64_t>(trunk->gpu_data_ptr(),64);
                for(std::size_t i=0;i<actual.size();++i)EXPECT_EQ(actual[i],i<expected.size()?static_cast<std::int64_t>(expected[i]):-1);
            }
            EXPECT_FALSE(gate.timedOut());replay.close();
        }
    });programs.retire();
}
#if defined(HAVE_CUDA)
/** @test Original CUDA source cannot delay useful captured trunk work; SSD backing is genuine. */
TEST(PooledImmutableProviderSourceDevice,ProductionEarlyCurrentCUDASSDCausal){productionEarlyCurrentCausal(DeviceId::cuda(0),AdaptiveImmutableRowBacking::SSD);}
/** @test Original CUDA RAM source uses the same causal captured handoff, without a redundant RAM cache. */
TEST(PooledImmutableProviderSourceDevice,ProductionEarlyCurrentCUDARAMCausal){productionEarlyCurrentCausal(DeviceId::cuda(0),AdaptiveImmutableRowBacking::RAM);}
#endif
#if defined(HAVE_ROCM)
/** @test Original ROCm source cannot delay useful captured trunk work; SSD backing is genuine. */
TEST(PooledImmutableProviderSourceDevice,ProductionEarlyCurrentROCmSSDCausal){productionEarlyCurrentCausal(DeviceId::rocm(0),AdaptiveImmutableRowBacking::SSD);}
/** @test Original ROCm RAM source uses the same causal captured handoff, without a redundant RAM cache. */
TEST(PooledImmutableProviderSourceDevice,ProductionEarlyCurrentROCmRAMCausal){productionEarlyCurrentCausal(DeviceId::rocm(0),AdaptiveImmutableRowBacking::RAM);}
#endif

}
