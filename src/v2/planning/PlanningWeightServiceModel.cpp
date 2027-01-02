/**
 * @file PlanningWeightServiceModel.cpp
 * @brief Source-family sampling and compute/streaming composition without model warmups.
 *
 * Selection is bounded by executed format families, not layer count, expert count
 * or candidate count. Timed cache-resident work never supplies DRAM bandwidth.
 * Predictions retain the observed operation family and extrapolate logical
 * shape explicitly. Host-source CPU streaming remains separate when CPU compute
 * is excluded; arithmetic and candidate backend eligibility are unchanged.
 * No vendor peak table, inferred topology, synthetic speed
 * bonus, live placement state or parallel physical-memory ledger is introduced.
 */
#include "utils/DebugEnv.h"
#include "PlanningWeightServiceModel.h"
#include "models/ModelCapabilities.h"
#include "execution/moe/MoEOverlayCapacityResolver.h"
#include "execution/moe/MoEExpertShardCohort.h"
#include "AutomaticPlanningStartup.h"
#include "loaders/ModelLoader.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace llaminar2
{
    namespace
    {
        /** @return Strictly finite positive prediction; overflow cannot silently win/lose a search. */
        double positive(double seconds)
        {
            if (!std::isfinite(seconds) || seconds <= 0)
                throw std::overflow_error("Weight service prediction is not finite and positive");
            return seconds;
        }

        /** @brief Retain exact shape frequency and stable source name, without holding payloads. */
        struct Representative
        {
            size_t count = 0;
            const TensorSizeInfo *source = nullptr;
        };

        /**
         * @brief Traffic in one executed GPU projection, using the loader's plane geometry.
         *
         * Alignment gaps and recyclable slot capacity are not reads. Each role
         * keeps its own source format, including asymmetric minima and effective
         * minima; down never borrows gate's bytes-per-element or physical K.
         * This is metadata-only work estimation, not a physical-memory ledger.
         */
        double gpuProjectionBytes(const PlanningWeightOperand &operand, WeightShardMatrix matrix)
        {
            const auto format = operand.executionFormat();
            if (const auto *native = native_quantised_formats::forQuantType(format))
            {
                if (matrix.columns % 32 != 0)
                    throw std::invalid_argument("GPU expert work requires complete native execution blocks");
                return nativeQuantisedPackedRegionSizes(matrix.rows, matrix.columns, *native).logicalBytes();
            }
            if (format != "F32" && format != "F16" && format != "BF16")
                throw std::invalid_argument("GPU expert work has an unsupported executed projection format");
            return static_cast<double>(matrix.rows) * matrix.columns * (format == "F32" ? 4 : 2);
        }
    }

    std::vector<PlanningWeightServiceSample> PlanningWeightServiceModel::samples(
        const PlanningModelMetadata &model, bool include_mtp_predictor)
    {
        const auto &profile = model.memoryProfile();
        const int layer_limit = include_mtp_predictor ? profile.totalLayerCount() : model.mainLayerCount();
        using Shape = std::pair<size_t, size_t>;
        std::map<std::pair<std::string, FloatingActivationOperandPrecision>, std::map<Shape, Representative>> ordinary;
        std::map<int, std::array<const TensorSizeInfo *, 3>> layers;
        for (const auto &tensor : profile.tensors)
        {
            if (tensor.layer_index >= layer_limit) continue;
            const auto role = inferWeightRole(tensor.name);
            const auto kind = planningOrdinaryWeightKind(role, tensor.name);
            if (isRoutedExpertRole(role))
            {
                auto &triplet = layers[tensor.layer_index];
                const size_t slot = role == WeightRole::MoEExpertGate ? 0 : role == WeightRole::MoEExpertUp ? 1 : 2;
                if (triplet[slot]) throw std::invalid_argument("Duplicate expert source in planning samples");
                triplet[slot] = &tensor;
            }
            // An embedding is also the source for a tied head. Including it
            // guarantees that the head's format is observed, without charging
            // an embedding lookup as a vocabulary-sized matrix multiply.
            else if (kind == PlanningOrdinaryWeightKind::Projection || kind == PlanningOrdinaryWeightKind::Router ||
                kind == PlanningOrdinaryWeightKind::Embedding)
            {
                if (!tensor.K || !tensor.elements || tensor.elements % tensor.K)
                    throw std::invalid_argument("Planning projection source has no matrix geometry");
                const auto representation = PreparedWeightRepresentationContract::resolve(role, tensor.quant_type,
                    tensor.name, profile.architecture, debugEnv().gemm.gdn_projection_arithmetic, debugEnv().gemm.moe_router_arithmetic);
                const auto execution_format = representation == ModelPreparedWeightRepresentation::FP32 ? std::string("F32") :
                    representation == ModelPreparedWeightRepresentation::FP16 ? std::string("F16") : tensor.quant_type;
                const auto operand = PreparedWeightRepresentationContract::operandPrecision(role, tensor.quant_type, tensor.name,
                    profile.architecture, debugEnv().gemm.gdn_projection_arithmetic, debugEnv().gemm.moe_router_arithmetic);
                auto &entry = ordinary[{execution_format, operand}][{tensor.elements / tensor.K, tensor.K}];
                ++entry.count;
                if (!entry.source || tensor.name < entry.source->name) entry.source = &tensor;
            }
        }
        std::vector<PlanningWeightServiceSample> result;
        constexpr size_t kMaximumSourceRows = 1024;
        for (const auto &[format, shapes] : ordinary)
        {
            // Weight frequency by arithmetic volume. Repeated tiny K/V or
            // router projections must not displace the substantial repeated
            // FFN work just because their source directory has more entries.
            // On an equal-volume tie (e.g. transpose-paired projections such as
            // (320, 10240) vs (10240, 320)), prefer wider sampled output rows
            // min(N, kMaximumSourceRows) so GPU calibration saturates SM/CU
            // tile waves instead of attributing skinny-N wave starvation to the
            // entire format family.
            const auto best = std::max_element(shapes.begin(), shapes.end(), [](const auto &a, const auto &b) {
                const long double left = static_cast<long double>(a.second.count) * a.first.first * a.first.second;
                const long double right = static_cast<long double>(b.second.count) * b.first.first * b.first.second;
                if (left != right) return left < right;
                const size_t left_n = std::min(a.first.first, size_t{kMaximumSourceRows});
                const size_t right_n = std::min(b.first.first, size_t{kMaximumSourceRows});
                if (left_n != right_n) return left_n < right_n;
                return a.first > b.first;
            });
            const auto &tensor = *best->second.source;
            const size_t n = tensor.elements / tensor.K;
            if (n <= kMaximumSourceRows) result.emplace_back(PlanningModelSampleRequest{tensor.name, PlanningWholeMatrix{}});
            else result.emplace_back(PlanningModelSampleRequest{tensor.name, PlanningMatrixRows{0, kMaximumSourceRows}});
        }

        using Formats = std::array<std::string, 3>;
        std::map<Formats, std::map<Shape, std::vector<int>>> experts;
        for (const auto &[layer, triplet] : layers)
        {
            const auto *gate_or_up = triplet[0] ? triplet[0] : (profile.architecture == "nemochonk" ? triplet[1] : nullptr);
            if (layer < 0 || !gate_or_up || !triplet[1] || !triplet[2] || profile.expert_count <= 0)
                throw std::invalid_argument("Planning samples require a complete main-layer expert triplet");
            const auto *gate = gate_or_up;
            if (!gate->K || !gate->elements || gate->elements % gate->K ||
                (gate->elements / gate->K) % profile.expert_count)
                throw std::invalid_argument("Planning expert sample has invalid source geometry");
            experts[{gate->quant_type, triplet[1]->quant_type, triplet[2]->quant_type}]
                [{gate->elements / gate->K / profile.expert_count, gate->K}].push_back(layer);
        }
        for (const auto &[formats, shapes] : experts)
        {
            const auto best = std::max_element(shapes.begin(), shapes.end(), [](const auto &a, const auto &b) {
                const long double left = static_cast<long double>(a.second.size()) * a.first.first * a.first.second;
                const long double right = static_cast<long double>(b.second.size()) * b.first.first * b.first.second;
                if (left != right) return left < right;
                return a.first > b.first;
            });
            const auto &triplet = layers.at(best->second.front());
            const auto *gate_or_up = triplet[0] ? triplet[0] : triplet[1];
            result.emplace_back(PlanningExpertSampleRequest{
                {gate_or_up->name, PlanningExpertMatrix{0}}, {triplet[1]->name, PlanningExpertMatrix{0}},
                {triplet[2]->name, PlanningExpertMatrix{0}}});
        }
        if (result.empty()) throw std::invalid_argument("Model has no main-forward source service samples");
        return result;
    }

    std::optional<PlanningWeightServiceModel> PlanningWeightServiceModel::collect(const AutomaticPlanningPreparation &context)
    {
        std::vector<PlanningWeightServiceSample> selected;
        std::optional<AutomaticOrchestrationRequest> request;
        bool separate_host_source = false;
        bool measure_storage_read = false;
        bool measure_expert_storage_read = false;
        std::string expert_storage_tensor_name;
        int expert_storage_count = 0;
        acceptPlanningCostPreparation(context.mpi(), [&] {
            const bool include_mtp_predictor =
                context.metadata().memoryProfile().mtp_layer_count > 0 &&
                (context.request().mtp.enabled ||
                 context.request().mtp_activation_policy == MTPActivationPolicy::Automatic);
            selected = samples(context.metadata(), include_mtp_predictor);
            request = std::get<AutomaticOrchestrationRequest>(resolveOrchestrationIntent(context.request()));
            const auto &policy=context.request().ngram_table_policy;
            const auto &profile = context.metadata().memoryProfile();
            const auto &tensors = profile.tensors;
            const bool immutable=std::any_of(tensors.begin(),tensors.end(),[](const auto &tensor) {
                return inferWeightRole(tensor.name)==WeightRole::ImmutableRowTable;
            });
            separate_host_source=immutable && !request->allows(DeviceType::CPU) &&
                !policy.isFixedHeadSharded() && policy.storage!=ImmutableRowStoragePreference::VRAM;
            measure_storage_read = immutable && !policy.isFixedHeadSharded() &&
                policy.storage != ImmutableRowStoragePreference::VRAM &&
                policy.storage != ImmutableRowStoragePreference::RAM &&
                !(policy.storage == ImmutableRowStoragePreference::Automatic &&
                  modelCapabilitiesOf(profile.architecture).automatic_row_table_in_ram);
            if (profile.expert_count > 0 && modelCapabilitiesOf(profile.architecture).routed_expert_ssd_storage &&
                request->allows(DeviceType::CPU) &&
                context.request().moe_expert_storage_policy.mode != MoERoutedExpertStorageMode::Resident)
            {
                for (const auto &tensor : tensors)
                {
                    const auto role = inferWeightRole(tensor.name);
                    if (role == WeightRole::MoEExpertDown ||
                        role == WeightRole::MoEExpertUp ||
                        role == WeightRole::MoEExpertGate)
                    {
                        expert_storage_tensor_name = tensor.name;
                        expert_storage_count = profile.expert_count;
                        measure_expert_storage_read = true;
                        break;
                    }
                }
            }
        });
        auto memory = PlanningKernelServiceCatalog::collect(context.mpi(), context.inventory(), *request,
            PlanningStreamingServicePlan{});
        // Host source ownership is independent of allowed COMPUTE backends.
        // This source-free CPU stream is a separate first-class measurement;
        // the original request still owns every projection/expert observer.
        std::optional<PlanningKernelServiceCatalog> host_source_memory;
        std::optional<AutomaticOrchestrationRequest> host_request;
        acceptPlanningCostPreparation(context.mpi(),[&] {
            if(separate_host_source)host_request.emplace(AutomaticOrchestrationOptions{
                .only_backends=std::vector<DeviceType>{DeviceType::CPU}});
        });
        if(host_request)host_source_memory=PlanningKernelServiceCatalog::collect(
            context.mpi(),context.inventory(),*host_request,PlanningStreamingServicePlan{});
        // Cold SSD/file random-read service is measured independently on the real
        // immutable-table artifact whenever mmap backing can be admitted; DRAM
        // streaming bandwidth is never used as a proxy for SSD reads.
        std::optional<PlanningStorageReadCatalog> storage_read;
        if (measure_storage_read)
        {
            storage_read = PlanningStorageReadCatalog::collect(
                context.mpi(), context.inventory(), [&]() {
                    return PlanningStorageReadRequest::fromSource(
                        context.rootSource().loader().immutableRowTableSource());
                });
        }
        // Cold SSD/file random-read service on a real routed-expert GGUF tensor
        // whenever CPU SSD MoE streaming is eligible, so cost selection uses
        // measured storage bandwidth rather than DRAM streaming.
        std::optional<PlanningStorageReadCatalog> expert_storage_read;
        if (measure_expert_storage_read)
        {
            expert_storage_read = PlanningStorageReadCatalog::collect(
                context.mpi(), context.inventory(), [&]() {
                    const auto loc = context.rootSource().loader().nativeWeightSourceFileLocation(
                        expert_storage_tensor_name);
                    if (!loc || loc->file_path.empty() || loc->byte_size == 0 || expert_storage_count <= 0)
                    {
                        throw std::invalid_argument(
                            "Routed expert storage read sampling requires an on-disk GGUF expert tensor: " +
                            expert_storage_tensor_name);
                    }
                    const std::uint64_t expert_bytes =
                        loc->byte_size / static_cast<std::uint64_t>(expert_storage_count);
                    if (expert_bytes == 0)
                    {
                        throw std::invalid_argument(
                            "Routed expert tensor has zero bytes per expert: " + expert_storage_tensor_name);
                    }
                    PlanningStorageReadRequest req{
                        .path = loc->file_path,
                        .file_offset = loc->data_offset,
                        .rows = static_cast<std::uint64_t>(expert_storage_count),
                        .row_bytes = static_cast<std::size_t>(expert_bytes),
                    };
                    req.validate();
                    return req;
                });
        }
        std::vector<PlanningKernelServiceCatalog> kernels;
        for (const auto &sample : selected)
        {
            auto catalog = std::visit([&](const auto &value) {
                using Sample = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<Sample, PlanningModelSampleRequest>)
                {
                    auto matrix = PlanningMatrixSamplePublication::describe(context.mpi(), [&] {
                        return PlanningMatrixSamplePlan::resolve(context.rootSource(), value);
                    });
                    // M=2048 is bounded setup work (32 BM=64 tiles x <=16 BN=64 tiles =
                    // up to 512 CTAs) so capped (N<=1024) GPU projections cross full
                    // SM/CU wave saturation on wide GPUs (e.g. 82-SM 328-CTA waves) rather
                    // than measuring partial-wave latency. Price other M via the family model.
                    const PlanningProjectionServicePlan plan(std::move(matrix), 2048);
                    return PlanningKernelServiceCatalog::collect(context.mpi(), context.inventory(), *request, plan,
                        [&](const auto &authority) -> PlanningLoadedKernelSample {
                            return plan.matrix().load(context.rootSource(), authority, DeviceId::cpu());
                        });
                }
                else
                {
                    const auto plan = PlanningExpertSamplePublication::describe(context.mpi(), [&] {
                        return PlanningExpertSamplePlan::resolve(context.rootSource(), value);
                    });
                    return PlanningKernelServiceCatalog::collect(context.mpi(), context.inventory(), *request, plan,
                        [&](const auto &authority) -> PlanningLoadedKernelSample {
                            return plan.load(context.rootSource(), authority, DeviceId::cpu());
                        });
                }
            }, sample);
            // Even root's vector growth is fallible. Finish that local edge in
            // consensus before anyone starts the next source publication.
            acceptPlanningCostPreparation(context.mpi(), [&] {
                if (context.isRoot()) kernels.push_back(std::move(*catalog));
            });
        }
        if (!context.isRoot()) return std::nullopt;
        return PlanningWeightServiceModel(std::move(*memory), std::move(kernels),
            std::move(host_source_memory), std::move(storage_read), std::move(expert_storage_read));
    }

    PlanningWeightServiceModel::PlanningWeightServiceModel(PlanningKernelServiceCatalog memory,
        std::vector<PlanningKernelServiceCatalog> kernels,
        std::optional<PlanningKernelServiceCatalog> host_source_memory,
        std::optional<PlanningStorageReadCatalog> storage_read,
        std::optional<PlanningStorageReadCatalog> expert_storage_read)
        : memory_(std::move(memory)), kernels_(std::move(kernels)),
          host_source_memory_(std::move(host_source_memory)),
          storage_read_(std::move(storage_read)),
          expert_storage_read_(std::move(expert_storage_read))
    {
        if (!std::holds_alternative<PlanningStreamingServicePlan>(memory_.source()) || kernels_.empty())
            throw std::invalid_argument("Weight service needs independent streaming and kernel catalogs");
        if(host_source_memory_) {
            if(!std::holds_alternative<PlanningStreamingServicePlan>(host_source_memory_->source()) ||
                host_source_memory_->records().empty() ||
                std::any_of(host_source_memory_->records().begin(),host_source_memory_->records().end(),
                    [](const auto &record){return !record.observer.device().is_cpu();}) ||
                std::any_of(memory_.records().begin(),memory_.records().end(),
                    [](const auto &record){return record.observer.device().is_cpu();}))
                throw std::invalid_argument("Immutable host-source memory needs a separate nonempty CPU-only streaming catalog");
        }
        std::set<std::pair<std::string, FloatingActivationOperandPrecision>> ordinary;
        std::set<std::array<std::string, 3>> experts;
        for (const auto &kernel : kernels_)
        {
            if (const auto *plan = std::get_if<PlanningProjectionServicePlan>(&kernel.source()))
            {
                if (plan->prefillRows() <= 1 || !ordinary.insert({plan->matrix().executionFormat(), plan->matrix().operandPrecision()}).second)
                    throw std::invalid_argument("Missing grouped rows or duplicate projection format evidence");
            }
            else if (const auto *plan = std::get_if<PlanningExpertSamplePlan>(&kernel.source()))
            {
                if (!experts.insert(plan->description().formats).second)
                    throw std::invalid_argument("Duplicate expert family evidence");
            }
            else throw std::invalid_argument("Streaming bandwidth is not arithmetic evidence");
            if (kernel.records().size() != memory_.records().size())
                throw std::invalid_argument("Kernel and memory evidence cover different endpoint sets");
            for (const auto &record : memory_.records())
            {
                const auto &observer = record.observer;
                const auto &measured = kernel.serviceFor(observer.discoveryRank(), observer.device());
                if (measured.observer != observer)
                    throw std::invalid_argument("Kernel and memory evidence disagree on physical observer identity");
                if (observer.device().is_cpu())
                {
                    // Identity is not workshare geometry. Two separately
                    // authenticated batches can observe the same rank/NUMA
                    // endpoint with different thread budgets; never combine
                    // their rates as if they measured one CPU configuration.
                    const auto &stream = std::get<PlanningMemoryBandwidthObservation>(record.observation).request;
                    if (const auto *expert = std::get_if<PlanningCPUExpertObservations>(&measured.observation))
                    {
                        if (expert->worker_threads != stream.workers())
                            throw std::invalid_argument("Expert and streaming service use different CPU workshares");
                    }
                    else
                    {
                        const auto &cpu = std::get<PlanningProjectionObservations>(measured.observation).cpu;
                        if (!cpu || cpu->workers != stream.workers() || cpu->execution != stream.cpuGeometry())
                            throw std::invalid_argument("Projection and streaming service use different CPU execution geometry");
                    }
                }
            }
        }
    }

    const PlanningKernelServiceCatalog &PlanningWeightServiceModel::projection(std::string_view format,
        FloatingActivationOperandPrecision operand_precision) const
    {
        for (const auto &kernel : kernels_)
            if (const auto *plan = std::get_if<PlanningProjectionServicePlan>(&kernel.source());
                plan && plan->matrix().executionFormat() == format &&
                plan->matrix().operandPrecision() == operand_precision) return kernel;
        throw std::invalid_argument("No observed ordinary projection service for execution format " + std::string(format));
    }

    const PlanningKernelServiceCatalog &PlanningWeightServiceModel::expert(const std::array<std::string, 3> &formats) const
    {
        for (const auto &kernel : kernels_)
            if (const auto *plan = std::get_if<PlanningExpertSamplePlan>(&kernel.source());
                plan && plan->description().formats == formats) return kernel;
        throw std::invalid_argument("No observed complete expert service for execution format triplet");
    }

    double PlanningWeightServiceModel::memorySeconds(int rank, DeviceId device, double bytes) const
    {
        const auto &catalog=device.is_cpu() && host_source_memory_ ? *host_source_memory_ : memory_;
        return std::get<PlanningMemoryBandwidthObservation>(catalog.serviceFor(rank, device).observation)
            .service.secondsFor(PlanningWorkUnit::Bytes, bytes);
    }

    bool PlanningWeightServiceModel::hasStorageReadService(int rank) const noexcept
    {
        return storage_read_.has_value() && storage_read_->hasRank(rank);
    }

    double PlanningWeightServiceModel::storageReadSeconds(int rank, size_t row_bytes, size_t queries) const
    {
        if (!storage_read_)
            throw std::invalid_argument(
                "Immutable lookup cold SSD read cost lacks measured storage/random-read service; DRAM bandwidth cannot price SSD");
        return storage_read_->secondsFor(rank, row_bytes, queries);
    }

    bool PlanningWeightServiceModel::hasExpertStorageReadService(int rank) const noexcept
    {
        return expert_storage_read_.has_value() && expert_storage_read_->hasRank(rank);
    }

    double PlanningWeightServiceModel::expertStorageReadSeconds(int rank, double bytes) const
    {
        if (!expert_storage_read_)
            throw std::invalid_argument(
                "CPU SSD routed-expert cost lacks measured storage read service; DRAM bandwidth cannot price SSD");
        return expert_storage_read_->secondsForBytes(rank, bytes);
    }

    double PlanningWeightServiceModel::projectionSeconds(int rank, DeviceId device,
        const PlanningWeightOperand &weight, size_t rows) const
    {
        const auto &shape = weight.geometry.matrix();
        if (!rows || !shape || shape->instances != 1 || !shape->rows || !shape->columns)
            throw std::invalid_argument("Projection service requires a positive single-matrix invocation");
        return projectionVolumeSeconds(rank, device, weight.executionFormat(), weight.operand_precision,
            static_cast<double>(shape->rows) * shape->columns,
            static_cast<double>(shape->rows + shape->columns), rows);
    }

    double PlanningWeightServiceModel::projectionVolumeSeconds(int rank, DeviceId device,
        std::string_view format, FloatingActivationOperandPrecision operand_precision,
        double total_elements, double activation_width_sum, size_t rows) const
    {
        if (!rows || !std::isfinite(total_elements) || total_elements <= 0 ||
            !std::isfinite(activation_width_sum) || activation_width_sum <= 0)
            throw std::invalid_argument("Projection volume service requires positive rows and matrix extent");
        const auto &catalog = projection(format, operand_precision);
        const auto &plan = std::get<PlanningProjectionServicePlan>(catalog.source());
        const auto &observed = std::get<PlanningProjectionObservations>(catalog.serviceFor(rank, device).observation);
        const auto &decode = observed.phases.at(0);
        const auto &prefill = observed.phases.at(1);
        const double ratio = total_elements / (static_cast<double>(plan.matrix().geometry().n) * plan.matrix().geometry().k);
        // A single projection (or fused same-format layer volume) larger than the
        // bounded calibration slice executes rows * ratio sample-equivalents in one
        // invocation. When prefill proves sublinear launch scaling, amortize fixed
        // per-launch latency across the actual work volume instead of multiplying
        // tiny-slice launch overhead linearly by ratio (e.g. 60x-242x on LMHead).
        const double effective_rows =
            prefill.service.unitsPerSecond() > decode.service.unitsPerSecond()
                ? static_cast<double>(rows) * std::max(1.0, ratio)
                : static_cast<double>(rows);
        const double arithmetic = planningArithmeticSeconds(decode.service, prefill.rows, prefill.service,
            effective_rows, 2.0 * rows * total_elements);
        // Prepared byte extent is an explicit traffic proxy, never an allocation
        // admission. Borrowing floating kernels report zero owned preparation;
        // their already-admitted runtime source still has to be read, including
        // the larger FP32 representation when the model contract promotes it.
        const double weight_bytes = (observed.prepared_bytes ? observed.prepared_bytes : plan.matrix().executionPayloadBytes()) * ratio;
        const double activation_bytes = sizeof(float) * static_cast<double>(rows) * activation_width_sum;
        return positive(std::max(arithmetic, memorySeconds(rank, device, weight_bytes + activation_bytes)));
    }

    double PlanningWeightServiceModel::expertSeconds(int rank, DeviceId device,
        const PlanningRoutedExpertWeightWork &work, size_t token_rows) const
    {
        return expertSecondsForExpectation(rank, device, work, token_rows, work.uniformExpectation(token_rows));
    }

    double PlanningWeightServiceModel::expertSecondsForExpectation(int rank, DeviceId device,
        const PlanningRoutedExpertWeightWork &work, size_t token_rows,
        PlanningExpertWorkExpectation expectation) const
    {
        if (token_rows == 0 || ((!work.projection_ownership || work.shard_work) && expectation.routed_rows == 0)) return 0;
        if (work.projection_ownership && !device.is_gpu() && !work.shard_work)
            throw std::invalid_argument("Projection-distributed expert service requires its admitted GPU endpoint");
        std::array<std::string, 3> formats;
        double elements = 0;
        for (size_t i = 0; i < formats.size(); ++i)
        {
            formats[i] = work.gate_up_down[i].executionFormat();
            const auto &shape = work.gate_up_down[i].geometry.matrix();
            if (!shape || shape->instances != 1 || !shape->rows || !shape->columns)
                throw std::invalid_argument("Expert service requires complete single-expert operands");
            elements += static_cast<double>(shape->rows) * shape->columns;
        }
        const auto &catalog = expert(formats);
        const auto &plan = std::get<PlanningExpertSamplePlan>(catalog.source());
        const auto &observation = catalog.serviceFor(rank, device).observation;
        return std::visit([&](const auto &observed) -> double {
            using Observation = std::decay_t<decltype(observed)>;
            if constexpr (std::is_same_v<Observation, PlanningCPUExpertObservations> ||
                std::is_same_v<Observation, PlanningGPUExpertObservations>)
            {
                const auto phase = [&](ExpertHistogramSource name) -> const auto & {
                    const auto found = std::find_if(observed.phases.begin(), observed.phases.end(),
                        [&](const auto &entry) { return entry.phase == name; });
                    if (found == observed.phases.end()) throw std::invalid_argument("Expert service lacks required phase");
                    return *found;
                };
                const auto &decode = phase(ExpertHistogramSource::DecodeToken);
                const auto &prefill = phase(ExpertHistogramSource::PrefillChunk);
                if (work.projection_ownership)
                {
                    double arithmetic = 0, traffic = 0;
                    if (device.is_cpu())
                    {
                        const auto &fragment = *work.shard_work;
                        const auto footprint = MoEOverlayCapacityResolver::preparedFootprints(
                            {fragment.cohort->localManifest(fragment.member)}).front();
                        traffic = footprint.cpu_live_bytes * expectation.nonempty_experts;
                    }
                    for (const auto &operand : work.gate_up_down)
                    {
                        const auto matrix = work.projectionMatrix(operand.role);
                        const bool replicated_role = work.projection_ownership->hasMovableProjectionSet() &&
                            work.projection_ownership->projection(operand.role).residence != MoEProjectionResidence::ExpertOwner;
                        const auto issued = replicated_role
                            ? work.projectionExpectation(operand.role, token_rows)
                            : expectation;
                        if (issued.routed_rows == 0) continue;
                        // The bounded witness timed this exact format triplet,
                        // not three independent projection rates. Attribute its
                        // effective operation rate to actual local N/K and
                        // per-role row populations, explicitly as a family
                        // extrapolation. Never divide complete FFNs by TP width:
                        // a zero gate/up owner still computes every down route.
                        const double grouped_rows = std::max(1.0, issued.routed_rows / issued.nonempty_experts);
                        const double effective_rows =
                            (work.shard_work && device.is_gpu() &&
                             prefill.service.unitsPerSecond() > decode.service.unitsPerSecond())
                                ? std::max(grouped_rows, issued.routed_rows)
                                : grouped_rows;
                        arithmetic += planningArithmeticSeconds(decode.service, prefill.rows, prefill.service,
                            effective_rows, 2.0 * issued.routed_rows * matrix.rows * matrix.columns);
                        if (device.is_gpu())
                            traffic += gpuProjectionBytes(operand, matrix) * issued.nonempty_experts;
                        traffic += sizeof(float) * issued.routed_rows * (matrix.rows + matrix.columns);
                    }
                    return positive(std::max(arithmetic, memorySeconds(rank, device, traffic)));
                }
                // A nonempty group necessarily contains at least one row.
                // log1p/expm1 hit probabilities can round a few ULPs above the
                // one-token expectation; preserve that mathematical boundary.
                // A TensorSharded GPU participant runs all active experts for the
                // layer inside one cooperative kernel launch rather than launching
                // one standalone single-expert stage per route; when prefill proves
                // sublinear launch scaling, amortize the single-expert launch floor
                // over the layer's live routed invocations.
                const double rows_per_group = std::max(1.0, expectation.routed_rows / expectation.nonempty_experts);
                const double effective_rows =
                    (work.shard_work && device.is_gpu() &&
                     prefill.service.unitsPerSecond() > decode.service.unitsPerSecond())
                        ? std::max(rows_per_group, expectation.routed_rows)
                        : rows_per_group;
                const double arithmetic = planningArithmeticSeconds(decode.service, prefill.rows, prefill.service,
                    effective_rows, 2 * expectation.routed_rows * elements);
                const double source_elements = 3.0 * observed.input_width * observed.intermediate_width;
                const double bytes = observed.prepared_bytes ? observed.prepared_bytes : plan.description().source_bytes;
                const double traffic = bytes * (elements / source_elements) * expectation.nonempty_experts +
                    2.0 * sizeof(float) * work.gate_up_down[0].geometry.matrix()->columns * expectation.routed_rows;
                return positive(std::max(arithmetic, memorySeconds(rank, device, traffic)));
            }
            else throw std::logic_error("Expert catalog contains a different operation family");
        }, observation);
    }
}
