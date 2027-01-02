/**
 * @file PooledImmutableLocalLookupGraph.cpp
 * @brief Complete fixed provider/native-owner transaction with exact source branches and reader cleanup.
 *
 * Every node has a typed existing phase contract. Local directed allocation
 * consumers read bounded authoritative device offsets without copying/rewriting
 * original banks. Cross-device placement requires explicit transport instead;
 * this builder never hides a collective inside an ordinary compute stage.
 */
#include "PooledImmutableLocalLookupGraph.h"
#include "PooledImmutableParticipantPinGraph.h"
#include "PooledImmutableReplicatedReaderGraph.h"
#include "execution/compute_stages/stages/qwen4exp/PooledImmutableLocalHotPhaseStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "kernels/qwen4exp/PooledImmutableSourcePreparedStorage.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "models/qwen4exp/Qwen4ExpBufferId.h"
#include <stdexcept>
namespace llaminar2 {
namespace {
namespace q=qwen4exp;namespace n=q::pooled_native;namespace p=n::p;
/** @brief Install one exact nonempty original schema span, never a dynamic communication extent. */
void input(q::PooledNativeOperandSpans& spans,q::PooledNativeOperand role,std::shared_ptr<TensorBase> root,
    BufferId buffer,std::size_t offset,std::size_t bytes){
    if(bytes)spans[static_cast<std::size_t>(role)]=q::PooledNativeTensorSpan{std::move(root),buffer,offset,bytes};
}
}
PooledImmutableLookupGraphEndpoints appendPooledImmutableLocalLookupGraph(ComputeGraph& graph,BufferArena& arena,
    std::shared_ptr<q::ImmutableLookupExecutionBoundary> boundary,std::shared_ptr<const q::IPooledImmutableNativeKernels> code,
    n::OriginalRows original,q::PooledNativeOperandSpans begin,DeviceGenerationControlBinding control,
    q::PooledNativeTensorSpan output,const std::string& identity,const std::string& outputIdentity,
    std::shared_ptr<PooledImmutableLocalRetirementCompletion>* retirement){
    return appendPooledImmutableLocalLookupGraph(graph,arena,std::move(boundary),std::move(code),
        PooledImmutableOriginalLookupInput{original,std::move(begin),std::move(output),outputIdentity},
        control,identity,retirement);
}
PooledImmutableLookupGraphEndpoints appendPooledImmutableLocalLookupGraph(ComputeGraph& graph,BufferArena& arena,
    std::shared_ptr<q::ImmutableLookupExecutionBoundary> boundary,std::shared_ptr<const q::IPooledImmutableNativeKernels> code,
    PooledImmutableLookupInput request,DeviceGenerationControlBinding control,const std::string& identity,
    std::shared_ptr<PooledImmutableLocalRetirementCompletion>* retirement){
    const auto* decoded=std::get_if<PooledImmutableOriginalLookupInput>(&request);
    const auto* compact=std::get_if<PooledImmutableCompactLookupInput>(&request);
    if(isGraphCaptureActive() || !boundary || !boundary->isPooled() || !code || identity.empty())
        throw std::invalid_argument("Local pooled lookup graph requires its original real-provider boundary outside capture");
    const auto source=boundary->pooledStorage();const auto owner=source->owner();const auto coordinator=source->coordinator();
    const auto& o=owner->plan().parameters();const auto& c=coordinator->plan().parameters();const auto& so=source->geometry().parameters().offsets;
    if(o.owner.participants()!=1 || o.owner.coordinate()!=0 || o.device!=c.device || o.device!=boundary->device() || code->backend()!=o.device.type)
        throw std::invalid_argument("Pooled graph edge requires explicit directed owner transport; local wiring cannot represent its declared endpoints");
    if(decoded && !decoded->begin[static_cast<unsigned>(q::PooledNativeOperand::Ids)])
        throw std::invalid_argument("Local pooled lookup omitted its original ID operand");
    graph.setRetainedStorageBoundary(boundary);
    const auto own=owner->roots(),coord=coordinator->roots(),src=source->roots();
    const auto capacity=o.native.reply_capacity;PooledImmutableLookupGraphEndpoints endpoints;std::size_t ordinal=0;
    auto completion=std::shared_ptr<PooledImmutableLocalRetirementCompletion>(
        new PooledImmutableLocalRetirementCompletion(boundary,control,request));
    const auto append=[&](std::unique_ptr<IComputeStage> stage,const std::string& semanticName=std::string{}){
        const auto name=semanticName.empty()?identity+"/"+std::to_string(ordinal++):semanticName;graph.addNode(name,std::move(stage),boundary->device());
        if(endpoints.first.empty())endpoints.first=name;
        if(!endpoints.last.empty())graph.addDependency(name,endpoints.last);
        endpoints.last=name;
        const auto* node=graph.getNode(name);
        completion->phases.push_back({name,node->stage.get(),node->dependencies});
    };
    const auto sourceInput=[&](q::PooledNativeOperandSpans& spans,q::PooledNativeOperand role){
        input(spans,role,src.native,qwen4exp::QFN_POOLED_SOURCE_NATIVE,so.frontier,sizeof(n::SourceFrontier));
    };
    const auto ownerPhase=[&](n::OwnerAction action,n::SourceCondition condition=n::SourceCondition::Always){
        q::PooledNativeOperandSpans spans{};auto layout=n::RecordLayout::Compact;
        input(spans,q::PooledNativeOperand::Invocation,coord.native,qwen4exp::QFN_POOLED_COORDINATOR_NATIVE,c.native.invocation,sizeof(n::Invocation));
        switch(action){
        case n::OwnerAction::Pin:
            spans=q::PooledImmutablePinEdge::fromPlans(coordinator->plan(),owner->plan()).localPinInputs(*coordinator);break;
        case n::OwnerAction::AcquirePins:
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(p::PinHeader));break;
        case n::OwnerAction::AcceptFree:case n::OwnerAction::AcceptVictim:{
            const bool victim=action==n::OwnerAction::AcceptVictim;
            input(spans,q::PooledNativeOperand::Frontier,coord.native,qwen4exp::QFN_POOLED_COORDINATOR_NATIVE,
                victim?c.native.victim_headers:c.native.free_headers,victim?sizeof(n::VictimPlanHeader):sizeof(n::FreePlanHeader));
            if(capacity){layout=n::RecordLayout::DirectedAllocationBank;
                input(spans,q::PooledNativeOperand::Records,coord.frame,qwen4exp::QFN_POOLED_COORDINATOR_FRAME,c.frame.decisions,std::size_t{o.owner.maximumUnique()}*sizeof(p::AllocationDecision));
                input(spans,q::PooledNativeOperand::AllocationSlice,coord.native,qwen4exp::QFN_POOLED_COORDINATOR_NATIVE,victim?c.native.victim_slices:c.native.free_slices,sizeof(n::DirectedSlice));
            }break;
        }
        case n::OwnerAction::AcquireFree:
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(p::FreeAllocationReceipt));break;
        case n::OwnerAction::SealSource:case n::OwnerAction::CancelSource:
            sourceInput(spans,q::PooledNativeOperand::Frontier);break;
        case n::OwnerAction::ApplySourceDelivery:
            sourceInput(spans,q::PooledNativeOperand::Frontier);
            input(spans,q::PooledNativeOperand::Records,src.frame,qwen4exp::QFN_POOLED_SOURCE_FRAME,so.fills,std::size_t{capacity}*sizeof(n::Fill));
            input(spans,q::PooledNativeOperand::RecordBytes,src.native,qwen4exp::QFN_POOLED_SOURCE_NATIVE,so.record_bytes,capacity?8:0);
            input(spans,q::PooledNativeOperand::Payload,src.frame,qwen4exp::QFN_POOLED_SOURCE_FRAME,so.payload,std::size_t{capacity}*o.row_bytes);
            input(spans,q::PooledNativeOperand::PayloadBytes,src.native,qwen4exp::QFN_POOLED_SOURCE_NATIVE,so.payload_bytes,capacity?8:0);break;
        case n::OwnerAction::AcquirePublication:
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(p::PublishHeader));break;
        default:break;
        }
        if(condition!=n::SourceCondition::Always && action!=n::OwnerAction::ApplySourceDelivery && action!=n::OwnerAction::CancelSource)
            sourceInput(spans,q::PooledNativeOperand::Outcome);
        q::PooledImmutableOwnerOperands operands(action,owner->plan(),std::move(spans),condition,layout);
        append(std::make_unique<PooledImmutableNativePhaseStage>(arena,code,PooledImmutableNativePhaseStage::Owner{action,owner,std::move(operands)}));
    };
    const auto coordinatorPhase=[&](n::CoordinatorAction action,n::SourceCondition condition=n::SourceCondition::Always){
        q::PooledNativeOperandSpans spans{};std::optional<n::OriginalRows> rows;
        if(action==n::CoordinatorAction::Begin){
            if(compact) {
                compact->query.requireDeclaration(coordinator->plan());
                if(compact->query_ready.empty() || !graph.getNode(compact->query_ready))
                    throw std::invalid_argument("Compact local Begin lost its actual original union producer");
                append(std::make_unique<PooledImmutableLocalHotBeginStage>(arena,source,code,compact->query));
                graph.addDependency(endpoints.last,compact->query_ready);
                completion->phases.back().dependencies=graph.getNode(endpoints.last)->dependencies;
                requirePooledCompactQueryProducer(graph,compact->query,endpoints.last);
                return;
            }
            spans=decoded->begin;rows=decoded->rows;
        }
        switch(action){
        case n::CoordinatorAction::AcquirePins:case n::CoordinatorAction::AcquireFree:case n::CoordinatorAction::AcquireVictims:
            input(spans,q::PooledNativeOperand::Records,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.replies,std::size_t{capacity}*sizeof(p::Grant));
            input(spans,q::PooledNativeOperand::RecordBytes,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.progress+offsetof(n::OwnerProgress,reply_bytes),capacity?8:0);break;
        case n::CoordinatorAction::SealPins:
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(p::PinHeader));break;
        case n::CoordinatorAction::PlanFree:
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(n::Availability));break;
        case n::CoordinatorAction::CompleteFree:
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(p::FreeAllocationReceipt));break;
        case n::CoordinatorAction::CompleteVictims:
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(p::VictimAllocationReceipt));break;
        case n::CoordinatorAction::SealSource:sourceInput(spans,q::PooledNativeOperand::Source);break;
        case n::CoordinatorAction::Publish:
            sourceInput(spans,q::PooledNativeOperand::Source);
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(p::ReadyHeader));break;
        case n::CoordinatorAction::Cancel:
            sourceInput(spans,q::PooledNativeOperand::Source);
            input(spans,q::PooledNativeOperand::Records,own.frame,qwen4exp::QFN_POOLED_OWNER_FRAME,o.frame.release_receipts,std::size_t{capacity}*sizeof(p::ReleaseReceipt));
            input(spans,q::PooledNativeOperand::RecordBytes,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.progress+offsetof(n::OwnerProgress,release_bytes),capacity?8:0);break;
        case n::CoordinatorAction::Finish:
            input(spans,q::PooledNativeOperand::Frontier,own.native,qwen4exp::QFN_POOLED_OWNER_NATIVE,o.native.header,sizeof(p::RetiredHeader));break;
        default:break;
        }
        q::PooledImmutableCoordinatorOperands operands(action,coordinator->plan(),rows,std::move(spans),condition);
        append(std::make_unique<PooledImmutableNativePhaseStage>(arena,code,PooledImmutableNativePhaseStage::Coordinator{action,coordinator,std::move(operands)}));
    };
    const auto sourcePhase=[&](q::PooledSourceAction action,std::uint32_t ownerCoordinate=q::adaptive_lookup::None){
        const bool read=action==q::PooledSourceAction::Read;
        if(read && !decoded)throw std::logic_error("Compact source cannot materialize an unused decoded output");
        append(std::make_unique<PooledImmutableSourcePhaseStage>(arena,boundary,action,control,
            read?std::optional(decoded->output):std::nullopt,ownerCoordinate),read?decoded->output_identity:std::string{});
    };
    coordinatorPhase(n::CoordinatorAction::Begin);ownerPhase(n::OwnerAction::Begin);
    coordinatorPhase(n::CoordinatorAction::PinCommands);ownerPhase(n::OwnerAction::Pin);ownerPhase(n::OwnerAction::SealPins);
    coordinatorPhase(n::CoordinatorAction::AcquirePins);coordinatorPhase(n::CoordinatorAction::SealPins);ownerPhase(n::OwnerAction::AcquirePins);
    ownerPhase(n::OwnerAction::Availability);coordinatorPhase(n::CoordinatorAction::PlanFree);
    ownerPhase(n::OwnerAction::AcceptFree);ownerPhase(n::OwnerAction::ExecuteFree);coordinatorPhase(n::CoordinatorAction::AcquireFree);
    ownerPhase(n::OwnerAction::FreeReceipt);coordinatorPhase(n::CoordinatorAction::CompleteFree);ownerPhase(n::OwnerAction::AcquireFree);
    coordinatorPhase(n::CoordinatorAction::PlanVictims);ownerPhase(n::OwnerAction::AcceptVictim);ownerPhase(n::OwnerAction::ExecuteVictim);
    coordinatorPhase(n::CoordinatorAction::AcquireVictims);ownerPhase(n::OwnerAction::VictimReceipt);coordinatorPhase(n::CoordinatorAction::CompleteVictims);
    sourcePhase(q::PooledSourceAction::Plan);coordinatorPhase(n::CoordinatorAction::SealSource);ownerPhase(n::OwnerAction::SealSource);
    sourcePhase(q::PooledSourceAction::AcquireSeal,0);sourcePhase(q::PooledSourceAction::Publish);
    const auto published=endpoints.last;
    sourcePhase(q::PooledSourceAction::AcquireResponse);
    endpoints.demand=PooledImmutableDemandFrontier{PooledImmutableDemandRole::Source,published,endpoints.last};
    sourcePhase(q::PooledSourceAction::PackOwner,0);sourcePhase(q::PooledSourceAction::RetireResponse);
    ownerPhase(n::OwnerAction::ApplySourceDelivery,n::SourceCondition::AfterSuccess);
    ownerPhase(n::OwnerAction::ValidateFills,n::SourceCondition::AfterSuccess);ownerPhase(n::OwnerAction::AcquirePublication,n::SourceCondition::AfterSuccess);
    sourcePhase(q::PooledSourceAction::BeforeReady);
    ownerPhase(n::OwnerAction::MakeReady,n::SourceCondition::AfterSuccess);ownerPhase(n::OwnerAction::ReadyReceipt,n::SourceCondition::AfterSuccess);
    coordinatorPhase(n::CoordinatorAction::Publish,n::SourceCondition::AfterSuccess);
    if(compact) {
        completion->compact_delivery=appendPooledCompactNativeDelivery(graph,arena,compact->delivery,
            control,endpoints.last,identity+"/native_delivery");
        if(!completion->compact_delivery)throw std::logic_error("Compact local source has no actual delivery completion");
        endpoints.last=completion->compact_delivery->terminal;
    } else sourcePhase(q::PooledSourceAction::Read);
    completion->read=endpoints.last;
    sourcePhase(q::PooledSourceAction::ReadersRetired);completion->readersRetired=endpoints.last;
    ownerPhase(n::OwnerAction::CancelSource,n::SourceCondition::AfterFailure);ownerPhase(n::OwnerAction::Release);
    coordinatorPhase(n::CoordinatorAction::Cancel,n::SourceCondition::AfterFailure);
    ownerPhase(n::OwnerAction::Retire);coordinatorPhase(n::CoordinatorAction::Finish);
    sourcePhase(q::PooledSourceAction::ObserveRetired);
    completion->first=endpoints.first;completion->last=endpoints.last;
    requirePooledLocalRetirementCompletion(graph,*completion);
    if(retirement)*retirement=std::move(completion);
    return endpoints;
}
void requirePooledLocalRetirementCompletion(const ComputeGraph& graph,
    const PooledImmutableLocalRetirementCompletion& original){
    if(isGraphCaptureActive() || !original.boundary || !original.boundary->isPooled() ||
       original.phases.empty() || original.first!=original.phases.front().name ||
       original.last!=original.phases.back().name)
        throw std::invalid_argument("Local retirement lost its original complete graph inventory");
    const auto storage=original.boundary->pooledStorage();
    if(storage->originalOwners().size()!=1 || storage->owner()!=storage->originalOwners().front() ||
       storage->owner()->plan().allocator()!=storage->coordinator()->plan().allocator())
        throw std::invalid_argument("Local retirement changed its sole original physical owner");
    original.control.requireFor(original.boundary->device());
    for(const auto& phase:original.phases){
        const auto* node=graph.getNode(phase.name);
        if(!node || node->device!=original.boundary->device() || node->stage.get()!=phase.stage)
            throw std::invalid_argument("Local retirement replaced an original phase");
        auto expected=phase.dependencies;
        if(phase.name==original.first && std::holds_alternative<PooledImmutableCompactLookupInput>(original.input)) {
            const auto& compact=std::get<PooledImmutableCompactLookupInput>(original.input);
            requirePooledCompactQueryProducer(graph,compact.query,original.first);
            if(node->dependencies!=std::vector<std::string>{compact.query_ready})
                throw std::invalid_argument("Compact local retirement changed its original union producer");
        }
        else if(phase.name==original.first){
            const auto& inputIds=*std::get<PooledImmutableOriginalLookupInput>(original.input).begin[static_cast<unsigned>(q::PooledNativeOperand::Ids)];
            // The model inserts its original Hash after this fragment is built.
            // Admit only the exact typed producer of this Begin's ID subview.
            for(const auto& name:node->dependencies){
                const auto* producer=graph.getNode(name);
                const auto* hash=producer?dynamic_cast<const Qwen4ExpPrimitiveStage*>(producer->stage.get()):nullptr;
                if(!producer || producer->device!=original.boundary->device() || !hash || hash->device()!=original.boundary->device() ||
                   !hash->matchesNgramHashOutput(inputIds.root.get(),inputIds.buffer,
                       inputIds.offset,inputIds.bytes))
                    throw std::invalid_argument("Local retirement changed its original external query producer");
            }
            if(node->dependencies.size()>1)
                throw std::invalid_argument("Local retirement duplicated its original query producer");
            expected=node->dependencies;
        }
        if(const auto* source=dynamic_cast<const PooledImmutableSourcePhaseStage*>(node->stage.get());
           source && source->matchesDemand(original.boundary.get(),q::PooledSourceAction::AcquireResponse))
            expected.insert(expected.end(),source->currentDemandTrunk().begin(),source->currentDemandTrunk().end());
        if(phase.name==original.readersRetired && original.readers)
            for(const auto& reader:original.readers->readers)expected.push_back(reader.ackValidated);
        if(node->dependencies!=expected)
            throw std::invalid_argument("Local retirement changed an original phase dependency");
    }
    const auto sourcePhase=[&](const std::string& name,q::PooledSourceAction action){
        const auto* node=graph.getNode(name);
        const auto* stage=node?dynamic_cast<const PooledImmutableSourcePhaseStage*>(node->stage.get()):nullptr;
        if(!stage || !stage->matchesOriginal(original.boundary.get(),action,q::adaptive_lookup::None,original.control))
            throw std::invalid_argument("Local retirement changed its original source/control frontier");
    };
    if(const auto* decoded=std::get_if<PooledImmutableOriginalLookupInput>(&original.input)) {
        if(original.compact_delivery)throw std::invalid_argument("Decoded source acquired a second native consumer");
        sourcePhase(original.read,q::PooledSourceAction::Read);
        const auto* read=dynamic_cast<const PooledImmutableSourcePhaseStage*>(graph.getNode(original.read)->stage.get());
        if(!read->matchesReadOutput(decoded->output))
            throw std::invalid_argument("Local retirement replaced the original result span");
    } else {
        if(original.readers || !original.compact_delivery || original.compact_delivery->terminal!=original.read)
            throw std::invalid_argument("Compact local retirement omitted native delivery or acquired decoded readers");
        requirePooledCompactNativeDelivery(graph,*original.compact_delivery);
    }
    sourcePhase(original.readersRetired,q::PooledSourceAction::ReadersRetired);
    sourcePhase(original.last,q::PooledSourceAction::ObserveRetired);
    if(original.readers){
        if(original.readers->sourceRead!=original.read)
            throw std::invalid_argument("Local retirement changed its actual shared result producer");
        requirePooledReplicatedReaderCompletion(graph,*original.readers,original.readersRetired);
    }
}
PooledImmutableLookupGraphEndpoints appendPooledImmutablePLELookupGraph(ComputeGraph& graph,BufferArena& arena,
    std::shared_ptr<q::ImmutableLookupExecutionBoundary> boundary,std::shared_ptr<const q::IPooledImmutableNativeKernels> code,
    DeviceRowRange tokens,q::PooledNativeTensorSpan ids,std::optional<q::PooledNativeTensorSpan> count,
    DeviceGenerationControlBinding control,q::PooledNativeTensorSpan output,const std::string& identity,const std::string& outputIdentity){
    if(!boundary || !boundary->isPooled() || bool(count)!=bool(tokens.countOwner()))
        throw std::invalid_argument("PLE split lookup requires its exact original source and token-count authority");
    const auto expanded=tokens.repeatEachRow(16);const auto storage=boundary->pooledStorage();
    const auto& declared=storage->geometry().parameters();
    if(ids.bytes!=static_cast<std::size_t>(expanded.physicalRows())*sizeof(std::uint64_t) || ids.offset%alignof(std::uint64_t) ||
       output.bytes!=static_cast<std::size_t>(expanded.physicalRows())*declared.row_elements*sizeof(float))
        throw std::invalid_argument("PLE split lookup requires complete original INT64 hash IDs and matching embedding rows");
    q::PooledNativeOperandSpans begin{};
    begin[static_cast<unsigned>(q::PooledNativeOperand::Ids)]=std::move(ids);
    if(count)begin[static_cast<unsigned>(q::PooledNativeOperand::OriginalCount)]=std::move(*count);
    begin[static_cast<unsigned>(q::PooledNativeOperand::Admission)]=q::PooledNativeTensorSpan{
        storage->roots().native,qwen4exp::QFN_POOLED_SOURCE_NATIVE,
        declared.offsets.protocol+offsetof(q::ImmutableLookupDeviceState,admissionGeneration),sizeof(std::uint64_t)};
    return appendPooledImmutableLocalLookupGraph(graph,arena,std::move(boundary),std::move(code),
        {expanded,n::OriginalIdWidth::UInt64},std::move(begin),control,std::move(output),identity,outputIdentity);
}

}
