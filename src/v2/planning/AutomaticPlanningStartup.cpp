/**
 * @file AutomaticPlanningStartup.cpp
 * @brief One all-rank evidence phase followed by root-only cost selection.
 *
 * Publication authenticates the root request before reading the model. The
 * retained root source supplies both bounded measurement slices and admission
 * metadata; followers receive metadata and sample payloads through the existing
 * failure-atomic transport. Evidence preparation is outside the root-only
 * selection callback, so remote workers can contribute before membership narrows.
 */
#include "planning/AutomaticPlanningStartup.h"
#include "planning/PlanningPublication.h"
#include "backends/GPUDeviceContextPool.h"
#include "transfer/TransferEngine.h"
#include "planning/PlanningRequestCostModel.h"
#include "execution/mtp/MTPWeightManifest.h"
#include "loaders/ModelLoader.h"
#include "config/OrchestrationConfigDocument.h"
#include "config/OrchestrationStartupPolicy.h"
#include "interfaces/IMPIContext.h"
#include "utils/Logger.h"
#include <chrono>
#include <exception>
#include <stdexcept>

namespace llaminar2
{
    const PlanningModelSource &AutomaticPlanningPreparation::rootSource() const
    {
        if (!source_) throw std::logic_error("Only discovery root owns the automatic planning model source");
        return *source_;
    }

    AutomaticPlanningStartup::Prepare AutomaticPlanningStartup::preparation()
    {
        // Every discovery rank contributes before membership narrows. Both
        // frontends consume this one policy; only root retains the cost closure.
        return [](const AutomaticPlanningPreparation &context) {
            const auto rank = context.mpi() ? context.mpi()->rank() : 0;
            auto &pool = GPUDeviceContextPool::instance();
            std::vector<DeviceId> devices;
            std::optional<PlanningCUDAPeerPush> local_peers;
            std::optional<AutomaticOrchestrationPlanner::Evaluate> evaluator;
            std::exception_ptr error;
            try
            {
                acceptPlanningCostPreparation(context.mpi(), [&] {
                    auto measured = planningNativeContextDevices(context, rank);
                    for (const auto device : measured)
                        if (pool.findExistingContextProvenance(device))
                            throw std::logic_error("Automatic calibration requires an untouched GPU worker: " +
                                                   device.toString());
                    devices = std::move(measured);
                });
                evaluator = PlanningRequestCostModel::prepare(context);
                local_peers = PlanningCUDAPeerPush::observe(devices, context.inventory().ranks.at(rank));
            }
            catch (...)
            {
                error = std::current_exception();
            }

            acceptPlanningCostPreparation(context.mpi(), [&] {
                // Only workers created by this calibration can exist on the
                // measured roster after the clean entry check. The evaluator
                // retains host evidence only. The transfer authority verifies
                // that calibration PMA allocations, collective handles, and
                // graph borrows have retired before resetting those devices.
                const auto &transfer = TransferEngine::instance();
                std::vector<ExclusiveModelRetirementTicket> tickets;
                for (const auto device : devices)
                    if (const auto existing = pool.findExistingContextProvenance(device))
                        tickets.push_back(transfer.beginExclusiveNativeContextRetirement(*existing));
                if (!tickets.empty())
                    (void)transfer.completeExclusiveModelRetirements(std::move(tickets));
                if (error)
                    std::rethrow_exception(error);
            });
            // An observation or retirement failure has already reached consensus.
            // Publish only host facts, never an address or a retained context.
            context.peer_output_ = collectPlanningCUDAPeerPush(context, local_peers.value());
            return evaluator;
        };
    }

    AutomaticPlanningStartupResult AutomaticPlanningStartup::run(const OrchestrationConfig &request,
        const ClusterInventory &inventory, const std::shared_ptr<IMPIContext> &mpi, const Prepare &prepare,
        const PrepareHostServices &prepare_host_services,const PrepareNativeContexts &prepare_native_contexts)
    {
        // Wall clocks include setup, publication and retirement, not just native
        // timed samples. CLI discovery/bootstrap precedes this API and is reported
        // separately by the launcher; this total must never be called CLI wall time.
        const auto startup_begin = std::chrono::steady_clock::now();
        auto phase_begin = startup_begin;
        const auto phase = [&](const char *name) {
            const auto now = std::chrono::steady_clock::now();
            LOG_INFO("[AutomaticPlanningWall] discovery_rank=" << (mpi ? mpi->rank() : 0)
                << " phase=" << name << " seconds="
                << std::chrono::duration<double>(now-phase_begin).count());
            phase_begin = now;
        };
        OrchestrationConfig shared;
        std::optional<OrchestrationPlanningWorkload> workload;
        exchangePlanningArtifact(mpi, PlanningArtifact::AutomaticRequest, [&] {
            auto resolved = request;
            resolved.mpi_procs = inventory.world_size;
            const auto document = serializeOrchestrationConfig(resolved);
            return std::vector<uint8_t>(document.begin(), document.end());
        }, [&](std::span<const uint8_t> bytes) {
            if (!prepare || !prepare_host_services)
                throw std::invalid_argument("Automatic startup requires complete cost and CPU service evidence policies");
            const int count = mpi ? mpi->world_size() : 1;
            if (inventory.world_size != count || inventory.ranks.size() != static_cast<size_t>(count))
                throw std::invalid_argument("Automatic inventory does not cover the discovery communicator");
            shared = deserializeOrchestrationConfig(std::string(bytes.begin(), bytes.end()));
            if (!std::holds_alternative<AutomaticOrchestrationRequest>(resolveOrchestrationIntent(shared)) ||
                shared.model_path.empty() || shared.mpi_procs != count || shared.max_seq_len < 2)
                throw std::invalid_argument("Automatic startup requires a model, discovery-sized auto intent and context >= 2");
            const int serving_concurrency = shared.servesRequests() && !shared.benchmark_mode
                ? std::max(1, std::max(shared.parallel, shared.batch_size))
                : 1;
            if (shared.automatic_planning.workload)
            {
                const auto &w = *shared.automatic_planning.workload;
                workload = OrchestrationPlanningWorkload(
                    w.promptTokens(), w.generationTokens(),
                    w.concurrentRequests() > 1 ? w.concurrentRequests() : serving_concurrency);
                shared.automatic_planning.workload = *workload;
            }
            else
            {
                workload = OrchestrationPlanningWorkload::defaultsForContext(shared.max_seq_len, serving_concurrency);
            }
            workload->requireFitsContext(shared.max_seq_len);
        });

        phase("request_publication");

        // The root-only producer creates the sole source owner. It survives all
        // samples and the complete search, avoiding model-directory rereads and
        // avoiding any requirement for peers to mount the launcher's model path.
        std::optional<PlanningModelSource> source;
        const auto metadata = exchangePlanningModelMetadata(mpi, [&] {
            bool observed_cuda = false;
            for (const auto &rank_inv : inventory.ranks)
            {
                for (const auto &gpu : rank_inv.gpus)
                {
                    if (gpu.type == DeviceType::CUDA)
                        observed_cuda = true;
                }
            }
            const bool cuda_allowed =
                AutomaticOrchestrationRequest(shared.automatic_planning).allows(DeviceType::CUDA);
            const bool predictor_repack_q4_0 =
                resolveEffectiveMTPDraftDiet(shared.mtp_draft_diet, observed_cuda && cuda_allowed)
                    .repack_predictor_q4_0;
            source.emplace(shared.model_path, shared.shared_predictor, predictor_repack_q4_0,
                PlanningPairPublication::IncludeDrafterCapability);
            // Root authenticates learned weights before any hardware samples,
            // BOM search or rank selection. This fallible work stays inside the
            // metadata publication transaction so every discovery rank rejects
            // the same request rather than leaving followers in a collective.
            if (retainsMTPGraphCapacity(shared.mtp) && !source->metadata().drafterPair())
                (void)requireMTPWeightManifest(source->loader(),
                    source->loader().architecture(),
                    static_cast<int>(source->loader().blockCount()));
            return source->metadata();
        });
        // A drafter directory is resolved per candidate: only some placements support it.
        if (!metadata.drafterPair()) resolveMTPStartupPolicy(shared, metadata.memoryProfile());
        resolveModelCollectiveStartupPolicy(shared, metadata.memoryProfile(), !inventory.hasAnyGPU());
        resolveModelPlacementStartupPolicy(shared, metadata.memoryProfile());
        phase("model_read_and_metadata");
        std::optional<PlanningCUDAPeerPushBudgets> peer_output;
        const AutomaticPlanningPreparation context(shared, inventory, mpi, metadata,
            *workload, source ? &*source : nullptr, peer_output);
        std::optional<AutomaticOrchestrationPlanner::Evaluate> evaluate;
        std::exception_ptr preparation_error;
        try { evaluate = prepare(context); }
        catch (...) { preparation_error = std::current_exception(); }
        // Collectors already agree each distributed failure internally. This
        // final local edge also covers constructing the cost closure after the
        // last gather, and rejects an evaluator accidentally returned by a peer.
        acceptPlanningCostPreparation(mpi, [&] {
            if (preparation_error) std::rethrow_exception(preparation_error);
            if (context.isRoot() != evaluate.has_value() || (evaluate && !*evaluate))
                throw std::invalid_argument("Automatic cost evidence must produce one nonempty root-only evaluator");
        });

        phase("hardware_compute_memory_communication_evidence");

        // Every original process reports its own class before membership narrows.
        // As with cost preparation, the collector owns its internal collective
        // failure edges; the final vote covers only local result construction.
        PlanningHostServiceBudgets host_services;
        std::exception_ptr service_error;
        try { host_services = prepare_host_services(context); }
        catch (...) { service_error = std::current_exception(); }
        acceptPlanningCostPreparation(mpi, [&] {
            if (service_error) std::rethrow_exception(service_error);
            if (context.isRoot()) {
                if (host_services.size() != inventory.ranks.size())
                    throw std::invalid_argument("Automatic CPU service evidence omitted an original discovery rank");
                for (int rank = 0; rank < inventory.world_size; ++rank)
                    if (!host_services.contains(rank))
                        throw std::invalid_argument("Automatic CPU service evidence changed discovery membership");
            } else if (!host_services.empty()) {
                throw std::invalid_argument("Automatic CPU service evidence published root-only metadata on a follower");
            }
        });

        auto native_budgets=prepare_native_contexts(context);
        phase("host_and_native_budget_metadata");
        std::optional<SelectedAutomaticOrchestration> selected;
        auto applied = exchangeSelectedOrchestration(mpi, [&] {
            auto memory = OrchestrationCandidateMemoryPolicy::fromStartup();
            memory.retained_host_services = std::move(host_services);
            memory.native_context_budgets=std::move(native_budgets);
            memory.require_native_context_budgets=true;
            memory.cuda_peer_push = std::move(peer_output);
            selected.emplace(AutomaticOrchestrationPlanner::select(shared, *source, inventory,
                memory, *workload, *evaluate));
            return selected->candidate().config();
        });
        phase("candidate_admission_selection_publication");
        LOG_INFO("[AutomaticPlanningWall] discovery_rank=" << (mpi ? mpi->rank() : 0)
            << " phase=startup_api_total seconds="
            << std::chrono::duration<double>(std::chrono::steady_clock::now()-startup_begin).count());
        return {std::move(applied), std::move(selected)};
    }
}
