/**
 * @file MoECPUExpertShardRouteStage.cpp
 * @brief Exact original TP membership and source-native compact CPU shard publication.
 *
 * Ordinary sparse prefill retains its original replicated CPU cohort packet as
 * live-size transport authority. Decode/verifier and generic records keep their
 * original transport policy; no count exchange or alternate arithmetic is added.
 */
#include "MoECPUExpertShardRouteStage.h"
#include "../../moe/ExpertShardSourceSelection.h"
#include "../../moe/MoEOverlaySparseCollective.h"
#include "../../moe/MoEOverlayActivationEpochProtocol.h"
#include "../../moe/CanonicalMoERouteRecord.h"
#include "../../../kernels/cpu/moe/CPUCanonicalShardRouteRecords.h"
#include "../../../tensors/TensorClasses.h"
#include "../../../utils/PerfStatsCollector.h"
#include "../../../utils/Logger.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../collective/GlobalTPContext.h"
#include <omp.h>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <cmath>
#include <limits>
#include <chrono>
#include <array>
#include <stdexcept>
namespace llaminar2 {
namespace {
/**
 * @brief Measure the completed host interval without manufacturing a nonzero sample.
 * @param begin Start of the original operation in the steady-clock domain.
 * @return Elapsed nanoseconds, retaining an actual zero-length observation.
 */
std::uint64_t rootTimingElapsed(std::chrono::steady_clock::time_point begin) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-begin).count());
}

void accumulateWeightedFP32Row(
    float *__restrict__ dst,
    const float *__restrict__ src,
    float weight,
    size_t width,
    bool first_route,
    ISALevel isa) noexcept
{
    size_t c = 0u;
#if defined(__AVX512F__)
    if (isa == ISALevel::AVX512)
    {
        const __m512 vw = _mm512_set1_ps(weight);
        if (first_route)
        {
            for (; c + 16u <= width; c += 16u)
                _mm512_storeu_ps(dst + c, _mm512_mul_ps(_mm512_loadu_ps(src + c), vw));
        }
        else
        {
            for (; c + 16u <= width; c += 16u)
            {
                const __m512 prod = _mm512_mul_ps(_mm512_loadu_ps(src + c), vw);
                _mm512_storeu_ps(dst + c, _mm512_add_ps(_mm512_loadu_ps(dst + c), prod));
            }
        }
    }
#endif
#if defined(__AVX2__)
    if (isa == ISALevel::AVX2 || isa == ISALevel::AVX512)
    {
        const __m256 vw = _mm256_set1_ps(weight);
        if (first_route)
        {
            for (; c + 8u <= width; c += 8u)
                _mm256_storeu_ps(dst + c, _mm256_mul_ps(_mm256_loadu_ps(src + c), vw));
        }
        else
        {
            for (; c + 8u <= width; c += 8u)
            {
                const __m256 prod = _mm256_mul_ps(_mm256_loadu_ps(src + c), vw);
                _mm256_storeu_ps(dst + c, _mm256_add_ps(_mm256_loadu_ps(dst + c), prod));
            }
        }
    }
#endif
    (void)isa;
    if (first_route)
    {
        for (; c < width; ++c)
            dst[c] = src[c] * weight;
    }
    else
    {
        for (; c < width; ++c)
            dst[c] += src[c] * weight;
    }
}
}
MoECPUExpertShardRouteStage::RootTimingObservation::RootTimingObservation(
    MoECPUExpertShardRouteStage& stage,bool enabled) {
    if(!enabled || stage.params_.tp->myIndex()!=stage.params_.root_participant)return;
    if(stage.timing_observation_)throw std::logic_error("CPU root timing scope already borrowed");
    stage_=&stage;stage.timing_observation_=this;
}
MoECPUExpertShardRouteStage::RootTimingObservation::~RootTimingObservation() {
    if(stage_)stage_->timing_observation_=nullptr;
}

MoECPUExpertShardRouteStage::MoECPUExpertShardRouteStage(Params params)
    : IComputeStage(DeviceId::cpu()),params_(std::move(params)) {
    const auto &p=params_;
    if(p.original_sparse_routes && p.standalone_execution_phase)
        throw std::invalid_argument("CPU shard sparse execution already owns its original phase");
    if(!p.original_sparse_routes && (!p.standalone_execution_phase ||
        expertHistogramProductionSourceIndex(*p.standalone_execution_phase)==kExpertHistogramProductionSourceCount))
        throw std::invalid_argument("CPU shard standalone execution requires an explicit production phase");
    if(!p.original_source || !p.tp ||
       (p.tp->scope()!=TPScope::NODE_LOCAL && p.tp->scope()!=TPScope::GLOBAL) ||
       !p.packed_records ||
       (!p.original_sparse_routes && (!p.route_indices || !p.route_weights)) ||
       (p.original_sparse_routes && (p.route_indices || p.route_weights)) ||
       (p.tp->myIndex()==p.root_participant && !p.combined_routes) ||
       p.rows<=0 || p.top_k<=0 || p.columns<=0 || p.root_participant<0 ||
       p.root_participant>=p.tp->degree())
        throw std::invalid_argument("CPU expert shard publication requires original NODE_LOCAL or GLOBAL source/context/buffers");
    const auto &source=*p.original_source;
    const auto &cohort=source.cohort();
    if(!cohort || cohort->participants().size()!=static_cast<size_t>(p.tp->degree()) ||
       source.participantIndex()!=static_cast<size_t>(p.tp->myIndex()) ||
       p.tp->worldRanks().size()!=cohort->participants().size())
        throw std::invalid_argument("CPU expert shard publication has foreign original cohort membership");
    for(size_t member=0;member<cohort->participants().size();++member)
        if(p.tp->worldRanks()[member]!=cohort->participants()[member].world_rank)
            throw std::invalid_argument("CPU expert shard publication reordered original rank membership");
    const auto local=p.tp->localDevice();
    const auto &original=cohort->participants()[source.participantIndex()];
    if(!local.isCPU() || local.device_ordinal!=original.address.device_ordinal ||
       local.numa_node!=original.address.numa_node ||
       source.participant().participant_id!=original.participant_id ||
       source.ownership().geometry().model_columns!=p.columns)
        throw std::invalid_argument("CPU expert shard publication changed original rank/NUMA/source geometry");
    const size_t rows=static_cast<size_t>(p.rows),k=static_cast<size_t>(p.top_k),h=static_cast<size_t>(p.columns);
    const auto maximum=std::numeric_limits<size_t>::max(),degree=cohort->participants().size();
    if(rows>maximum/k || rows*k>maximum/h || rows*k*h>maximum/sizeof(float) ||
       rows*k>maximum/degree || rows*k*degree>maximum/sizeof(int32_t) ||
       rows*k>static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("CPU expert shard publication live geometry overflows original records");
    const auto slots=rows*k;
    for(const auto *tensor:{p.packed_records,p.route_indices,p.route_weights,p.combined_routes})
        if(tensor && (tensor->native_type()!=TensorType::FP32 || !tensor->home_device().is_cpu()))
            throw std::invalid_argument("CPU expert shard publication requires original host FP32 route tensors");
    const bool root=p.tp->myIndex()==p.root_participant;
    const auto capacity=canonical_moe_route_record::recordCapacity(p.packed_records->numel(),p.columns);
    if(capacity<(root?slots*degree:slots) ||
       (!p.original_sparse_routes && (p.route_indices->numel()<slots || p.route_weights->numel()<slots)) || (root && p.combined_routes->numel()<slots*h) ||
       (root && (p.source_ranges.size()!=degree || p.participant_route_maps.size()<degree*slots ||
                 p.required_route_weights.size()<slots)) || (!root && !p.source_ranges.empty()))
        throw std::invalid_argument("CPU expert shard publication lacks its original admitted live record/scratch capacity");
    // A receive may mutate its packed bank before the semantic validator runs.
    // Reject all aliases cold, so neither transport headers nor scratch can
    // overwrite original routing state while discovering malformed records.
    if(p.packed_records->numel()>maximum/sizeof(float))
        throw std::invalid_argument("CPU expert shard packed byte extent overflows");
    const auto *sparse=p.original_sparse_routes;
    if(sparse && (sparse->entry_capacity<slots || sparse->d_model!=p.columns || sparse->top_k!=p.top_k ||
       !sparse->original_route_slots_host || !sparse->expert_ids_host || !sparse->route_weights_host))
        throw std::invalid_argument("CPU shard gather requires exact original sparse route roots");
    const bool host_canonical=p.return_publication==OriginalReturnPublication::CanonicalHostRows;
    if(host_canonical && (!sparse || !p.original_return_rows || p.original_canonical_ticket || p.original_preweighted_routes ||
        !p.original_continuation_device.is_cpu() || p.original_return_rows->layout!=MoEOverlayReturnLayout::CanonicalExpertRoutes ||
        p.original_return_rows->d_model!=p.columns || p.original_return_rows->row_capacity<slots ||
        p.original_return_rows->row_capacity>maximum/h/sizeof(float) ||
        p.original_return_rows->row_capacity>maximum/sizeof(int32_t)))
        throw std::invalid_argument("CPU joint host return requires its exact original unweighted canonical packet");
    if(host_canonical) {
        const auto* native=dynamic_cast<GlobalTPContext*>(p.tp);
        if(!native || !p.original_tp_owner || !native->authenticatesOriginalCPUExpertBorrow(p.original_tp_owner))
            throw std::invalid_argument("CPU joint host return requires its original admitted native CPU domain");
    }
    if(sparse && (!p.original_return_rows || (root && !host_canonical && !p.original_canonical_ticket && (!p.original_preweighted_routes ||
       p.original_return_route_capacity<slots))))
        throw std::invalid_argument("CPU shard sparse return requires the exact original endpoint return bank");
    if(p.original_prepared_layer && (!p.original_prepared_layer->sourceSelection() ||
       p.original_prepared_layer->sourceSelection()!=p.original_source ||
       p.original_prepared_layer->participantId()!=source.participant().participant_id ||
       p.original_prepared_layer->layer()!=source.layer()))
        throw std::invalid_argument("CPU shard gather replaced its original prepared source publication");
    if(p.original_tp_owner && p.original_tp_owner.get()!=p.tp)
        throw std::invalid_argument("CPU shard gather has a foreign retained context owner");
    if(p.original_canonical_ticket && (!sparse || !p.original_prepared_layer || !p.original_tp_owner ||
       p.original_preweighted_routes || p.original_canonical_ticket->metadataOnly() == root ||
       !p.original_canonical_ticket->hasValidConstructionIdentity() ||
       p.original_canonical_ticket->layerIndex()!=p.original_source->layer() ||
       p.original_canonical_ticket->dModel()!=p.columns || !p.original_continuation_device.is_gpu() ||
       p.original_canonical_ticket->continuationDevice()!=p.original_continuation_device ||
       p.original_canonical_ticket->routeCapacity()<slots))
        throw std::invalid_argument("CPU joint canonical ticket requires its exact source/frame/context/layer/GPU binding");
    const std::array<std::pair<const void*,size_t>,13> regions{{
        {p.packed_records->data(),p.packed_records->numel()*sizeof(float)},
        {p.route_indices?p.route_indices->data():nullptr,p.route_indices?slots*sizeof(float):0},
        {p.route_weights?p.route_weights->data():nullptr,p.route_weights?slots*sizeof(float):0},
        {root?p.combined_routes->data():nullptr,root?slots*h*sizeof(float):0},
        {root?p.source_ranges.data():nullptr,root?degree*sizeof(RootedFloatRecordRange):0},
        {root?p.participant_route_maps.data():nullptr,root?degree*slots*sizeof(int32_t):0},
        {root?p.required_route_weights.data():nullptr,root?slots*sizeof(float):0},
        {sparse?sparse->original_route_slots_host:nullptr,sparse?slots*sizeof(int32_t):0},
        {sparse?sparse->expert_ids_host:nullptr,sparse?slots*sizeof(int32_t):0},
        {sparse?sparse->route_weights_host:nullptr,sparse?slots*sizeof(float):0},
        {root?p.original_preweighted_routes:nullptr,root && sparse && p.original_preweighted_routes?slots*h*sizeof(float):0},
        {root && host_canonical?p.original_return_rows->row_ids_host:nullptr,
            root && host_canonical?p.original_return_rows->row_capacity*sizeof(int32_t):0},
        {root && host_canonical?p.original_return_rows->output_rows_fp32:nullptr,
            root && host_canonical?p.original_return_rows->row_capacity*h*sizeof(float):0}}};
    for(size_t i=0;i<regions.size();++i) {
        const auto [pointer,bytes]=regions[i];
        if(!bytes)continue;
        const auto begin=reinterpret_cast<uintptr_t>(pointer);
        if(!pointer || bytes>std::numeric_limits<uintptr_t>::max()-begin)
            throw std::invalid_argument("CPU expert shard binding has no exact admitted byte extent");
        for(size_t prior=0;prior<i;++prior) {
            const auto [other,otherBytes]=regions[prior];
            const auto start=reinterpret_cast<uintptr_t>(other);
            if(otherBytes && begin<start+otherBytes && start<begin+bytes)
                throw std::invalid_argument("CPU expert shard original receive/router/scratch roots overlap");
        }
    }
    if (p.prefill_token_prefold_enabled)
    {
        const size_t rec_width = canonical_moe_route_record::recordWidth(p.columns);
        const size_t needed_floats = rows * rec_width;
        const size_t buf_floats = root
            ? (p.combined_routes ? p.combined_routes->numel() : 0u)
            : (p.prefold_scratch ? p.prefold_scratch->size() : 0u);
        if (k >= 2u && buf_floats < needed_floats)
        {
            throw std::invalid_argument(
                "CPU expert shard prefill token pre-fold requires admitted scratch capacity >= rows * (d_model + 1)");
        }
        local_slot_map_.resize(slots, -1);
        prefold_run_starts_.reserve(rows + 1u);
    }
}
bool MoECPUExpertShardRouteStage::execute(IDeviceContext* ctx)
{
    if(timing_observation_)timing_observation_->reset();
    const bool ok=executeWithBank(ctx,nullptr);
    if(ok && timing_observation_)timing_observation_->completed_=true;
    return ok;
}
bool MoECPUExpertShardRouteStage::executeWithBank(IDeviceContext *ctx,MoEOverlayParticipantBankLease* completed_bank) {
    auto &p=params_;
    std::optional<MoEOverlayCanonicalRouteReturnTicketStorage::Publication> publication;
    size_t local=0, gathered=0;
    MoEOverlayParticipantBankLease invocation_bank;
    const auto finish=[&](){if(completed_bank)*completed_bank=invocation_bank;return true;};
    const auto reject=[&](const char* reason){
        // Preserve the exact original rejection before requestAbort may terminate
        // the MPI job. These are borrowed host metadata, never runtime probes.
        const auto* input=p.original_sparse_routes;
        LOG_ERROR("[MoECPUExpertShardRouteStage] Rooted publication rejected: reason=" << reason
            << " stage=" << p.stage_name << " layer=" << p.original_source->layer()
            << " participant=" << p.original_source->participant().participant_id
            << " world_rank=" << p.original_source->participant().world_rank
            << " member=" << p.tp->myIndex() << " root=" << p.root_participant
            << " context=" << (ctx?ctx->deviceId().toString():"null")
            << " expected_epoch=" << (p.original_prepared_layer?p.original_prepared_layer->epoch():0u)
            << " packet_epoch=" << (input?input->residency_epoch:0u)
            << " live_rows=" << (input?input->live_row_count:0u)
            << " live_entries=" << (input?input->live_entry_count:0u)
            << " local_records=" << local << " gathered_records=" << gathered
            << " row_capacity=" << p.rows << " top_k=" << p.top_k);
        publication.reset(); // Cancel any armed lease before publishing the original abort.
        if(p.original_canonical_ticket && !p.original_canonical_ticket->publishAbort()) {
            LOG_ERROR("[MoECPUExpertShardRouteStage] Original ticket abort publication failed: stage=" << p.stage_name);
            std::terminate();
        }
        p.tp->requestAbort();return false;
    };
    if(p.original_sparse_routes) {
        if(!p.original_prepared_layer)return reject("original_prepared_layer_missing");
        auto epoch=p.original_prepared_layer->acquireEpoch(p.original_sparse_routes->residency_epoch);
        if(!epoch)return reject("original_sparse_epoch_bank");
        invocation_bank=epoch->bankLease();
    }
    if(p.original_canonical_ticket) {
        const auto* native=dynamic_cast<const GlobalTPContext*>(p.tp);
        const auto* input=p.original_sparse_routes;
        if(!hasOriginalCanonicalTicket())return reject("original_ticket_identity");
        if(!native)return reject("original_native_context_type");
        if(!native->authenticatesOriginalCPUExpertBorrow(p.original_tp_owner))return reject("original_native_context_borrow");
        if(!p.original_prepared_layer)return reject("original_prepared_layer_missing");
        if(!input)return reject("original_sparse_packet_missing");
        if(!invocation_bank || input->residency_epoch!=invocation_bank->epoch)return reject("original_sparse_epoch");
        if(input->key.layer_idx!=p.original_source->layer())return reject("original_sparse_layer");
        if(input->target_participant!=p.original_source->participant().participant_id)return reject("original_sparse_participant");
        publication.emplace(p.original_canonical_ticket->arm(input->residency_epoch));
        if(!*publication)return reject("original_ticket_arm");
    }
    if(!ctx)return reject("execution_context_missing");
    // This host service runs inside the original captured GPU parent. Its
    // scheduling context does not own CPU execution: source/NUMA and the exact
    // retained native CPU borrower were authenticated above. Only that same
    // ticket's continuation GPU may schedule it; ordinary followers stay CPU-only.
    const auto scheduling_device=ctx->deviceId();
    if(!acceptsSchedulingContext(scheduling_device))return reject("foreign_scheduling_context");
    if(p.tp->isAbortRequested())return reject("original_native_abort_requested");
    auto *records=p.packed_records->mutable_data();
    const size_t slots=static_cast<size_t>(p.rows)*static_cast<size_t>(p.top_k);
    local=canonical_moe_route_record::readRecordCount(records,p.packed_records->numel());
    if(local>slots) return reject("packed_count_exceeds_admission");
    const auto *sparse=p.original_sparse_routes;
    if(sparse && (!sparse->key.isValid() || sparse->key.layer_idx!=p.original_source->layer()))
        return reject("original_sparse_key");
    const auto source_phase=sparse?sparse->key.histogram_source:*p.standalone_execution_phase;
    const char *phase=nullptr;
    switch(source_phase) {
        case ExpertHistogramSource::DecodeToken: phase="decode";break;
        case ExpertHistogramSource::PrefillChunk: phase="prefill";break;
        case ExpertHistogramSource::GroupedVerifier: phase="grouped_verifier";break;
        case ExpertHistogramSource::SyntheticTest: return reject("original_execution_phase");
        default: return reject("original_execution_phase");
    }
    if(sparse && (sparse->live_entry_count>slots || sparse->live_entry_count>sparse->entry_capacity))return reject("sparse_count_exceeds_admission");
    if(sparse && local!=sparse->live_entry_count)return reject("packed_sparse_count_mismatch");
    if(sparse && sparse->target_participant!=p.original_source->participant().participant_id)return reject("sparse_participant_mismatch");
    const auto gather_begin=timing_observation_?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    if(timing_observation_)timing_observation_->sample_.source=source_phase;
    const size_t receive_capacity=slots*p.original_source->cohort()->participants().size();
    std::optional<CPURootedPublicationTransport> selected_transport;
    bool gathered_ok=false;
    const size_t rec_width = canonical_moe_route_record::recordWidth(p.columns);
    const bool use_prefill_token_prefold =
        p.prefill_token_prefold_enabled &&
        sparse != nullptr &&
        source_phase == ExpertHistogramSource::PrefillChunk &&
        sparse->key.key_namespace != MoEOverlayCollectiveNamespace::MTP &&
        sparse->live_row_count > 1u &&
        sparse->live_entry_count > sparse->live_row_count;
    size_t gathered_local_count = local;
    if (sparse && local == 0u)
    {
        // All cohort members receive the exact same live route set from the GPU
        // dispatcher; when live_entry_count == 0, every participant has zero
        // fragments to exchange, so skip the cross-socket ShmemSpin barrier.
        for (size_t i = 0u; i < p.source_ranges.size(); ++i)
            p.source_ranges[i] = {.participant = static_cast<int>(i), .first_record = 0u, .record_count = 0u};
        gathered = 0u;
        gathered_ok = true;
    }
    else if (use_prefill_token_prefold)
    {
        auto *native = dynamic_cast<GlobalTPContext *>(p.tp);
        if (!native || !native->authenticatesOriginalCPUExpertBorrow(p.original_tp_owner))
            return reject("original_replicated_cohort_context");
        const size_t count = sparse->live_entry_count;
        prefold_run_starts_.clear();
        int32_t prev_orig = -1;
        size_t next_entry = 0u;
        while (next_entry < count)
        {
            const int32_t slot0 = sparse->original_route_slots_host[next_entry];
            if (slot0 <= prev_orig || static_cast<size_t>(slot0) >= slots)
                return reject("prefold_sparse_slot_order");
            prefold_run_starts_.push_back(next_entry);
            const int32_t tok = slot0 / p.top_k;
            prev_orig = slot0;
            ++next_entry;
            while (next_entry < count)
            {
                const int32_t s = sparse->original_route_slots_host[next_entry];
                if (s <= prev_orig || static_cast<size_t>(s) >= slots)
                    return reject("prefold_sparse_slot_order");
                if (s / p.top_k != tok)
                    break;
                prev_orig = s;
                ++next_entry;
            }
        }
        prefold_run_starts_.push_back(count);
        const size_t num_runs = prefold_run_starts_.size() - 1u;
        if (num_runs == 0u || num_runs > static_cast<size_t>(p.rows))
            return reject("prefold_run_count_invalid");
        const int32_t max_slot = prev_orig;
        const size_t active_slots_bound = static_cast<size_t>(max_slot) + 1u;
        std::fill_n(local_slot_map_.data(), active_slots_bound, int32_t{-1});
        for (size_t rec = 0u; rec < local; ++rec)
        {
            const uint32_t slot = canonical_moe_route_record::readFlatRouteSlot(
                records + rec * rec_width, p.columns);
            if (slot >= active_slots_bound || local_slot_map_[slot] != -1)
                return reject("prefold_local_record_slot");
            local_slot_map_[slot] = static_cast<int32_t>(rec);
        }
        for (size_t e = 0u; e < count; ++e)
        {
            const int32_t slot = sparse->original_route_slots_host[e];
            if (local_slot_map_[static_cast<size_t>(slot)] < 0 ||
                !std::isfinite(sparse->route_weights_host[e]))
                return reject("prefold_missing_route_or_weight");
        }
        const bool is_root = (p.tp->myIndex() == p.root_participant);
        float *const folded_buf = is_root
            ? p.combined_routes->mutable_data()
            : p.prefold_scratch->data();
        const size_t width = static_cast<size_t>(p.columns);
        const ISALevel isa = activeISALevel();
        const auto fold_run = [&](size_t r) {
            const size_t begin = prefold_run_starts_[r];
            const size_t end = prefold_run_starts_[r + 1u];
            float *const dst = folded_buf + r * rec_width;
            for (size_t e = begin; e < end; ++e)
            {
                const size_t slot = static_cast<size_t>(sparse->original_route_slots_host[e]);
                const size_t rec = static_cast<size_t>(local_slot_map_[slot]);
                if (e + 1u < end)
                {
                    const size_t nslot = static_cast<size_t>(sparse->original_route_slots_host[e + 1u]);
                    const size_t nrec = static_cast<size_t>(local_slot_map_[nslot]);
                    __builtin_prefetch(records + nrec * rec_width, 0, 3);
                }
                accumulateWeightedFP32Row(
                    dst, records + rec * rec_width, sparse->route_weights_host[e],
                    width, e == begin, isa);
            }
            canonical_moe_route_record::writeFlatRouteSlot(
                dst, p.columns, static_cast<size_t>(sparse->original_route_slots_host[begin]));
        };
        constexpr size_t kParallelRuns = 8u;
        if (!omp_in_parallel() && num_runs >= kParallelRuns)
        {
            ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < static_cast<int64_t>(num_runs); ++r)
                fold_run(static_cast<size_t>(r));
        }
        else
        {
            for (size_t r = 0u; r < num_runs; ++r)
                fold_run(r);
        }

        CPURootedPublicationTransport selected;
        gathered_ok = native->gatherReplicatedCPUExpertRoutesToRoot(
            *p.original_source, *sparse, p.original_tp_owner, folded_buf, records, receive_capacity,
            p.root_participant, gathered, p.stage_name, p.source_ranges, selected,
            /*record_count_override=*/num_runs);
        selected_transport = selected;
        gathered_local_count = num_runs;
    }
    else if(sparse)
    {
        auto* native=dynamic_cast<GlobalTPContext*>(p.tp);
        if(!native || !native->authenticatesOriginalCPUExpertBorrow(p.original_tp_owner))
            return reject("original_replicated_cohort_context");
        CPURootedPublicationTransport selected;
        // Prepared bank, packet epoch, exact member and packed count were
        // authenticated above. All cohort members hold the exact same live
        // route set across prefill, decode, and grouped verifier regardless of
        // local root/follower buffer capacity, so select strictly from live bytes.
        gathered_ok=native->gatherReplicatedCPUExpertRoutesToRoot(
            *p.original_source,*sparse,p.original_tp_owner,records,records,receive_capacity,
            p.root_participant,gathered,p.stage_name,p.source_ranges,selected);
        selected_transport=selected;
    }
    else
        gathered_ok=p.tp->gatherVariableFloatRecordsToRoot(records,local,records,receive_capacity,
            canonical_moe_route_record::recordWidth(p.columns),p.root_participant,gathered,
            p.stage_name,p.source_ranges);
    if(!gathered_ok)return reject("original_rooted_gather");
    if(timing_observation_)timing_observation_->sample_.gather_ns=rootTimingElapsed(gather_begin);
    const auto publish=[&]() {
        if(!PerfStatsCollector::isDomainEnabled("moe_canonical_publication")) return;
        PerfStatsCollector::Tags tags{{"stage",p.stage_name},{"root",std::to_string(p.root_participant)},
            {"participant",std::to_string(p.tp->myIndex())},{"degree",std::to_string(p.tp->degree())},
            {"local_records",std::to_string(gathered_local_count)},
            {"record_width",std::to_string(canonical_moe_route_record::recordWidth(p.columns))},
            {"expert_compute","tensor_sharded"}};
        if(selected_transport)tags.emplace("transport",CPURootedPublicationTransportPolicy::name(*selected_transport));
        PerfStatsCollector::addCounter("moe_canonical_publication","cpu_packed_route_gather_calls",1.0,
            phase,DeviceId::cpu().to_string(),tags);
        PerfStatsCollector::addCounter("moe_canonical_publication","cpu_packed_route_gather_local_bytes",
            static_cast<double>(gathered_local_count*canonical_moe_route_record::recordWidth(p.columns)*sizeof(float)),
            phase,DeviceId::cpu().to_string(),tags);
    };
    if(p.tp->myIndex()!=p.root_participant) {
        if(publication && !publication->publish(0u))return reject("contributor_empty_ticket_publication");
        if(p.original_canonical_ticket || p.return_publication==OriginalReturnPublication::CanonicalHostRows) {
            p.original_return_rows->live_row_count=0u;
            p.original_return_rows->layout=MoEOverlayReturnLayout::CanonicalExpertRoutes;
        }
        publish();return finish();
    }
    if (use_prefill_token_prefold && publication)
    {
        const auto combine_begin = timing_observation_
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        if (!combineAndPublishMoEOverlayPrefoldedShardTokenRows(
                *p.original_canonical_ticket,
                *publication,
                *sparse,
                {records, gathered * rec_width},
                p.source_ranges,
                prefold_run_starts_))
        {
            return reject("canonical_prefolded_token_ticket_publication");
        }
        if (timing_observation_)
            timing_observation_->sample_.fused_combine_preweight_publication_ns = rootTimingElapsed(combine_begin);
        p.original_return_rows->live_row_count = 0u;
        p.original_return_rows->layout = MoEOverlayReturnLayout::CanonicalExpertRoutes;
        publish();
        return finish();
    }
    std::optional<cpu::moe::CanonicalShardSparseRouteView> sparse_view;
    int active_rows = p.rows;
    if(sparse) {
        sparse_view=cpu::moe::CanonicalShardSparseRouteView{
            {sparse->original_route_slots_host,sparse->live_entry_count},
            {sparse->expert_ids_host,sparse->live_entry_count},
            {sparse->route_weights_host,sparse->live_entry_count}};
        // Bound route-map/combine work to the actual live row prefix instead of
        // the full prefill arena capacity (e.g. 512 rows during M=1 decode).
        if (sparse->live_entry_count == 0u) {
            active_rows = 0;
        } else {
            int32_t max_slot = 0;
            for (size_t e = 0; e < sparse->live_entry_count; ++e) {
                if (sparse->original_route_slots_host[e] > max_slot)
                    max_slot = sparse->original_route_slots_host[e];
            }
            const int needed_rows = static_cast<int>(max_slot / p.top_k) + 1;
            if (needed_rows > 0 && needed_rows < active_rows)
                active_rows = needed_rows;
        }
    }
    const size_t active_slots = static_cast<size_t>(active_rows) * static_cast<size_t>(p.top_k);
    const auto combine_begin=timing_observation_?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    std::optional<cpu::moe::CanonicalRoutePreweightedOutput> fused_remote_preweight;
    bool fused_host_canonical = false;
    if (!publication && sparse && p.return_publication == OriginalReturnPublication::CanonicalHostRows &&
        p.original_return_rows)
    {
        auto &out = *p.original_return_rows;
        const size_t count = sparse->live_entry_count;
        const size_t width = static_cast<size_t>(p.columns);
        const bool header_ok =
            sparse->live_row_count <= sparse->row_capacity &&
            count <= sparse->entry_capacity &&
            (count == 0u || sparse->live_row_count > 0u) &&
            out.layout == MoEOverlayReturnLayout::CanonicalExpertRoutes &&
            out.d_model == p.columns &&
            count <= out.row_capacity &&
            (count == 0u || (sparse->original_route_slots_host && sparse->compact_route_slots_host &&
                             sparse->route_weights_host && out.output_rows_fp32 && out.row_ids_host));
        bool entries_ok = header_ok;
        if (entries_ok && count > 0u)
        {
            int32_t prev_orig = -1, prev_comp = -1;
            for (size_t e = 0; e < count; ++e)
            {
                const int32_t orig = sparse->original_route_slots_host[e];
                const int32_t comp = sparse->compact_route_slots_host[e];
                if (orig <= prev_orig || comp <= prev_comp ||
                    static_cast<size_t>(orig) >= active_slots ||
                    !std::isfinite(sparse->route_weights_host[e]))
                {
                    entries_ok = false;
                    break;
                }
                prev_orig = orig;
                prev_comp = comp;
            }
        }
        if (entries_ok)
        {
            if (count > 0u)
            {
                const size_t payload_bytes = count * width * sizeof(float);
                fused_remote_preweight = cpu::moe::CanonicalRoutePreweightedOutput{
                    {out.output_rows_fp32, out.row_capacity * width},
                    {sparse->original_route_slots_host, count},
                    {}, // Identity compact [0, count) destination slots
                    {sparse->route_weights_host, count},
                    payload_bytes >= (2u * 1024u * 1024u)
                        ? cpu::moe::PreweightedStoreLocality::CrossSocketStreaming
                        : cpu::moe::PreweightedStoreLocality::SameSocketDDIO,
                    /*skip_combined_store=*/true,
                    /*unweighted_exact_sum=*/true,
                };
            }
            fused_host_canonical = true;
        }
    }
    else if (!publication && sparse && p.original_preweighted_routes &&
        p.return_publication != OriginalReturnPublication::CanonicalHostRows)
    {
        const auto width = static_cast<size_t>(p.columns);
        bool slots_valid = true;
        for (size_t entry = 0; entry < sparse->live_entry_count; ++entry)
        {
            if (static_cast<size_t>(sparse->original_route_slots_host[entry]) >=
                p.original_return_route_capacity)
            {
                slots_valid = false;
                break;
            }
        }
        if (slots_valid)
        {
            fused_remote_preweight = cpu::moe::CanonicalRoutePreweightedOutput{
                {p.original_preweighted_routes, p.original_return_route_capacity * width},
                {sparse->original_route_slots_host, sparse->live_entry_count},
                {sparse->original_route_slots_host, sparse->live_entry_count},
                {sparse->route_weights_host, sparse->live_entry_count},
                cpu::moe::PreweightedStoreLocality::CrossSocketStreaming,
                /*skip_combined_store=*/true,
            };
        }
    }
    const cpu::moe::CanonicalShardRouteRecordArgs combine_args{
        {records,gathered*canonical_moe_route_record::recordWidth(p.columns)},p.source_ranges,
        {p.route_indices?p.route_indices->data():nullptr,p.route_indices?active_slots:0},
        {p.route_weights?p.route_weights->data():nullptr,p.route_weights?active_slots:0},
        invocation_bank?std::span<const int>(invocation_bank->layerForModelLayer(p.original_source->layer()).fragment_expert_ids):p.original_source->expertIds(),
        p.participant_route_maps,p.required_route_weights,
        {p.combined_routes->mutable_data(),active_slots*static_cast<size_t>(p.columns)},
        p.original_source->ownership().geometry().experts,active_rows,p.top_k,p.columns,sparse_view,
        fused_remote_preweight};
    if(publication) {
        if(!combineAndPublishMoEOverlayCanonicalShardRouteRows(*p.original_canonical_ticket,
            *publication,*sparse,combine_args))return reject("canonical_fused_combine_ticket_publication");
        if(timing_observation_)timing_observation_->sample_.fused_combine_preweight_publication_ns=rootTimingElapsed(combine_begin);
        // The mapped ticket owns these values. This protocol return carries
        // only completion metadata, never a duplicate weighted route payload.
        p.original_return_rows->live_row_count=0u;
        p.original_return_rows->layout=MoEOverlayReturnLayout::CanonicalExpertRoutes;
    } else {
        if(!cpu::moe::combineCanonicalShardRouteRecords(combine_args))return reject("canonical_fixed_order_combine");
        if(timing_observation_)timing_observation_->sample_.combine_ns=rootTimingElapsed(combine_begin);
        if(fused_host_canonical) {
            auto &out = *p.original_return_rows;
            const size_t count = sparse->live_entry_count;
            for (size_t e = 0; e < count; ++e)
                out.row_ids_host[e] = sparse->original_route_slots_host[e];
            out.key = sparse->key;
            out.residency_epoch = sparse->residency_epoch;
            out.source_participant = sparse->target_participant;
            out.target_participant = sparse->source_participant;
            out.live_row_count = count;
        } else if(p.return_publication==OriginalReturnPublication::CanonicalHostRows &&
            !copyMoEOverlayCanonicalRouteRowsToHostReturn(*sparse,
                {p.combined_routes->data(),slots*static_cast<size_t>(p.columns)},*p.original_return_rows))
            return reject("original_unweighted_host_return");
    }
    publish();
    return finish();
}
bool MoECPUExpertShardRouteStage::acceptsSchedulingContext(DeviceId scheduling_device) const noexcept {
    return scheduling_device.is_cpu() ||
        (hasOriginalCanonicalTicket() && scheduling_device==params_.original_continuation_device);
}
bool MoECPUExpertShardRouteStage::hasOriginalCanonicalTicket() const noexcept {
    const auto& ticket=params_.original_canonical_ticket;
    return ticket && ticket->hasValidBoundIdentity() && params_.original_source &&
        ticket->layerIndex()==params_.original_source->layer() && ticket->dModel()==params_.columns &&
        params_.original_continuation_device.is_gpu() && ticket->continuationDevice()==params_.original_continuation_device;
}
bool MoECPUExpertShardRouteStage::publishConcurrentManualFailure() noexcept {
    if(timing_observation_)timing_observation_->reset();
    LOG_ERROR("[MoECPUExpertShardRouteStage] Concurrent manual failure publication requested: stage="
        << params_.stage_name << " layer=" << params_.original_source->layer()
        << " participant=" << params_.original_source->participant().participant_id);
    if(!hasOriginalCanonicalTicket()) {
        LOG_ERROR("[MoECPUExpertShardRouteStage] Concurrent failure rejected: original_ticket_identity");
        return false;
    }
    const bool released=params_.original_canonical_ticket->publishAbort();
    if(!released)LOG_ERROR("[MoECPUExpertShardRouteStage] Concurrent failure rejected: original_ticket_abort_publication");
    if(released)params_.tp->requestAbort();
    return released;
}
std::optional<CPUExpertShardRouteCompletion> MoECPUExpertShardRouteStage::executeOriginalJointPublication(
    IDeviceContext *ctx,MoEOverlayActivationEpochProtocol &protocol,
    const MoEOverlayActivationEpochIdentity &identity,std::uint32_t stage) {
    if(timing_observation_)timing_observation_->reset();
    const auto &source=*params_.original_source;
    const auto expected = source.participantIndex() == static_cast<size_t>(params_.root_participant)
                              ? MoEOverlayActivationReturnRole::JointRoot
                              : MoEOverlayActivationReturnRole::JointContributor;
    const auto reject_original = [&](const char* reason) -> std::optional<CPUExpertShardRouteCompletion> {
        LOG_ERROR("[MoECPUExpertShardRouteStage] Original endpoint publication rejected: reason=" << reason
            << " stage=" << params_.stage_name << " ordinal=" << stage
            << " layer=" << source.layer() << " participant=" << source.participant().participant_id
            << " world_rank=" << source.participant().world_rank
            << " expected_role=" << static_cast<unsigned>(expected)
            << " received_role=" << identity.return_role);
        params_.tp->requestAbort();
        return std::nullopt;
    };
    const auto* native=dynamic_cast<const GlobalTPContext*>(params_.tp);
    const char* invalid = !native ? "original_native_context_type"
        : !params_.original_prepared_layer ? "original_prepared_layer_missing"
        : !params_.original_prepared_layer->sourceSelection() ? "original_prepared_source_missing"
        : params_.original_prepared_layer->sourceSelection()!=params_.original_source ? "original_source_lease"
        : !native->authenticatesOriginalCPUExpertBorrow(params_.original_tp_owner) ? "original_native_context_borrow"
        : !params_.original_tp_owner || params_.original_tp_owner.get()!=params_.tp ? "original_native_context_owner"
        : !protocol.matchesActiveIdentity(identity) ? "original_protocol_identity"
        : protocol.config_.return_role!=expected ? "original_protocol_return_role"
        : identity.return_role!=static_cast<std::uint32_t>(expected) ? "original_identity_return_role"
        : identity.target_participant_id!=source.participant().participant_id ? "original_identity_participant"
        : identity.target_world_rank!=source.participant().world_rank ? "original_identity_rank"
        : protocol.modelLayer(stage)!=source.layer() ? "original_protocol_layer"
        : protocol.endpointStatus(MoEOverlayActivationEndpoint::Follower).last_consumed_stage!=static_cast<int32_t>(stage)
            ? "original_consumed_stage" : nullptr;
    if(invalid)return reject_original(invalid);
    // The consumed packet's mathematical phase must be the same original
    // graph role already authenticated by the live endpoint protocol.
    const auto role=static_cast<MoEOverlayInferenceGraphRole>(identity.graph_role);
    const auto* original=params_.original_sparse_routes;
    const auto expected_phase=role==MoEOverlayInferenceGraphRole::MainPrefill
        ?ExpertHistogramSource::PrefillChunk:role==MoEOverlayInferenceGraphRole::MainDecode
        ?ExpertHistogramSource::DecodeToken:ExpertHistogramSource::GroupedVerifier;
    if(!original || role==MoEOverlayInferenceGraphRole::None ||
        (role!=MoEOverlayInferenceGraphRole::MainPrefill && role!=MoEOverlayInferenceGraphRole::MainDecode &&
         role!=MoEOverlayInferenceGraphRole::MTPDraft && role!=MoEOverlayInferenceGraphRole::MTPGroupedVerifier) ||
        original->key.histogram_source!=expected_phase)return reject_original("original_graph_phase");
    MoEOverlayParticipantBankLease completed_bank;
    if(!executeWithBank(ctx,&completed_bank))return std::nullopt; // Exact epoch retained through final return.
    if(!protocol.matchesActiveIdentity(identity)) {
        LOG_ERROR("[MoECPUExpertShardRouteStage] Original endpoint identity changed after execute: stage=" << params_.stage_name);
        return std::nullopt;
    }
    if(params_.original_sparse_routes) {
        const auto &input=*params_.original_sparse_routes;
        auto &output=*params_.original_return_rows;
        const auto &dispatch=protocol.control_->buffers[moeOverlayActivationBufferIndex(stage)].dispatch_descriptor;
        if(!completed_bank || input.residency_epoch!=completed_bank->epoch ||
           input.residency_epoch!=dispatch.placement_epoch || input.live_row_count!=dispatch.live_rows ||
           input.live_entry_count!=dispatch.live_entries || input.target_participant!=source.participant().participant_id ||
           output.residency_epoch!=input.residency_epoch || output.source_participant!=input.target_participant ||
           output.target_participant!=input.source_participant || input.live_row_count>output.row_capacity ||
           (input.live_row_count && (!input.row_ids_host || !output.row_ids_host))) {
            return reject_original("original_dispatch_return_tuple");
        }
        // One root publishes each combined route once. Contributors retire
        // metadata only; the continuation's original ordered fold still owns
        // top-k accumulation, after the fixed participant-order addition here.
        if (expected == MoEOverlayActivationReturnRole::JointRoot)
        {
            const auto publication_begin=timing_observation_?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
            for(size_t entry=0;entry<input.live_entry_count;++entry) {
                const auto slot=static_cast<size_t>(input.original_route_slots_host[entry]);
                if(slot>=params_.original_return_route_capacity) {
                    return reject_original("original_return_slot_capacity");
                }
            }
            // executeWithBank already fused combine + preweight directly into
            // original_preweighted_routes when original_preweighted_routes is bound.
            if (!params_.original_preweighted_routes)
            {
                const auto width=static_cast<size_t>(params_.columns);
                if(!preweightMoEOverlayCanonicalRouteRows(input,
                    {params_.combined_routes->data(),params_.combined_routes->numel()},
                    MoEOverlayCanonicalRouteSourceLayout::originalSlots(),
                    {params_.original_preweighted_routes,params_.original_return_route_capacity*width},
                    MoEOverlayCanonicalRouteSourceIndex::OriginalRouteSlot)) {
                    return reject_original("original_return_preweight");
                }
            }
            for(size_t row=0;row<input.live_row_count;++row)output.row_ids_host[row]=input.row_ids_host[row];
            output.live_row_count=input.live_row_count;
            if(timing_observation_)timing_observation_->sample_.preweight_publication_ns=rootTimingElapsed(publication_begin);
        }
        else
            output.live_row_count = 0;
    }
    if(timing_observation_)timing_observation_->completed_=true;
    return CPUExpertShardRouteCompletion(protocol.control_,identity,stage,params_.original_source,
        params_.original_tp_owner,params_.root_participant,params_.original_prepared_layer,std::move(completed_bank));
}
StageBufferRequirements MoECPUExpertShardRouteStage::getBufferRequirements() const {
    StageBufferRequirements r;
    r.addInout("packed_route_records",params_.packed_records->shape(),toBufferTensorType(TensorType::FP32));
    if(params_.route_indices)r.addInput("route_indices",params_.route_indices->shape(),toBufferTensorType(TensorType::FP32));
    if(params_.route_weights)r.addInput("route_weights",params_.route_weights->shape(),toBufferTensorType(TensorType::FP32));
    if(params_.combined_routes)
        r.addOutput("combined_routes",params_.combined_routes->shape(),toBufferTensorType(TensorType::FP32));
    return r;
}
StageDumpInfo MoECPUExpertShardRouteStage::buildDumpInfoImpl() const {
    StageDumpInfo info;
    info.addScalarInt("seq_len",params_.rows);info.addScalarInt("top_k",params_.top_k);
    info.addScalarInt("d_model",params_.columns);info.addScalarInt("root_participant",params_.root_participant);
    return info;
}
} // namespace llaminar2
