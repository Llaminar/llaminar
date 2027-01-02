/**
 * @file DeviceGraphOrchestratorServingBodies.cpp
 * @brief The model graphs of a GPU serving session: one complete capture for each exact number of rows.
 *
 * A body uses the ordinary graph builder and the ordinary forward engine. Only its KV and recurrent state have another
 * owner: the page pool and the bank of all seats. The window composes the captures; this file never launches one.
 */
#include "DeviceGraphOrchestrator.h"

#include "backends/GPUDeviceContextPool.h"
#include "backends/GPUGraphComputeNodeBudget.h"
#include "utils/PerfStatsCollector.h"
#include "execution/serving/GPUServingCodecTables.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"
#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDACommittedContext.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftGraph.h"
#include "models/deepseek4/DeepSeekV4NextNCUDAGraph.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4ServingRows.h"
#include "models/deepseek4/DeepSeekV4VerifierUndoStage.h"

#if defined(HAVE_CUDA)
#include "execution/serving/CUDAServingWindowDevice.h"
#include "execution/serving/CUDAServingWindowGroup.h"
#endif

namespace llaminar2
{
IServingWindowDevice *DeviceGraphOrchestrator::gpuServingWindow() { return gpu_serving_window_.get(); }

MTPRuntimeConfig DeviceGraphOrchestrator::ringMTPConfig() const
{
    return gpu_serving_ || !graph_builder_ ? MTPRuntimeConfig{} : graph_builder_->config().mtp;
}

float *DeviceGraphOrchestrator::pairRows(int rows)
{
    const auto &tensor = state_.prefix_terminal_hidden;
    return tensor && rows > 0 && tensor->rows() >= static_cast<std::size_t>(rows) ? static_cast<float *>(tensor->gpu_data_ptr()) : nullptr;
}

GraphBuildResult DeviceGraphOrchestrator::buildServingPredictorGraph(const ForwardInput &input)
{
    const bool kv_only = input.serving_predictor == ForwardInput::ServingPredictor::KV;
    if (gpu_serving_ && gpu_serving_->block_drafts)
    {
        if (!dspark_cuda_cold_ || !dspark_cuda_sidecar_ || !input.paged_body || !input.paged_body->binding().model || !graph_builder_->config().deepseek_v4)
            return GraphBuildResult("DeepSeek-V4 serving drafter requires its prepared sidecar and seat state");
        const auto &m = dspark_cuda_sidecar_->manifest();
        const auto &binding = input.paged_body->binding();
        const auto &model_state = *binding.model;
        const auto geom = DeepSeekV4MemoryGeometry::fromConfig(*graph_builder_->config().deepseek_v4)
            .withIndexerStorage(deepseek4::indexerStorage(graph_builder_->config().deepseek_v4_routed_prefill_arithmetic))
            .withDrafterRings(static_cast<std::uint32_t>(m.stages()),
                m.method() == DrafterMethod::LearnedNextN ? m.contextLayout().ringBytes() : m.contextLayout().stageBytes());
        std::vector<std::uint8_t *> rings(m.stages());
        for (std::size_t stage = 0; stage < m.stages(); ++stage)
        {
            const std::size_t idx = geom.servingDrafterRegion(stage);
            if (idx >= model_state.regions.size() || !model_state.regions[idx])
                return GraphBuildResult("DeepSeek-V4 serving drafter lost its per-seat ring region");
            rings[stage] = reinterpret_cast<std::uint8_t *>(model_state.regions[idx]);
        }
        const bool is_nextn = m.method() == DrafterMethod::LearnedNextN;
        if (!kv_only)
        {
            const auto *frozen = dspark_cuda_cold_->members() > 1 ? decode_replicated_dense_weight_set_.get() : frozenWeightSet();
            if (!frozen) return GraphBuildResult("DeepSeek-V4 serving drafter has no target vocabulary weights");
            const deepseek4::DraftTensorParallel split{dynamic_cast<ILocalTPContext *>(graph_builder_->config().tp_ctx), graph_builder_->config().tp_device_idx};
            if (is_nextn)
            {
                const deepseek4::NextNCUDAGraph::ServingDraftBinding serving{
                    .frontier = static_cast<const std::int32_t *>(input.position_ids_device),
                    .anchor = static_cast<const std::int32_t *>(input.token_ids_device),
                    .seat = binding.seats,
                    .proposals = input.serving_block_drafter.sampled,
                    .rings = rings.front(),
                    .seatCount = gpu_serving_->seats};
                ComputeGraph graph = deepseek4::NextNCUDAGraph::buildServingGreedy(
                    dspark_cuda_sidecar_, *frozen, *arena_, input.serving_block_drafter.proposals, split, serving);
                return GraphBuildResult(std::move(graph), ForwardOutput{});
            }
            const deepseek4::DSparkCUDADraftGraph::ServingDraftBinding serving{
                .frontier = static_cast<const std::int32_t *>(input.position_ids_device),
                .anchor = static_cast<const std::int32_t *>(input.token_ids_device),
                .seat = binding.seats,
                .proposals = input.serving_block_drafter.sampled,
                .rings = std::move(rings),
                .requests = input.batch_size,
                .window = input.serving_block_drafter.window};
            ComputeGraph graph = deepseek4::DSparkCUDADraftGraph::buildServingGreedy(
                dspark_cuda_sidecar_, *frozen, *arena_, input.serving_block_drafter.proposals, split, serving);
            return GraphBuildResult(std::move(graph), ForwardOutput{});
        }
        const bool piece = input.execution_phase == ForwardExecutionPhase::Prefill;
        const int rows = input.batch_size * input.seq_len;
        const int width = piece ? 1 : input.seq_len;
        ComputeGraph graph;
        if (piece)
        {
            if (!binding.piece) return GraphBuildResult("DeepSeek-V4 serving drafter piece has no row count");
            std::unique_ptr<IComputeStage> stage;
            if (is_nextn)
            {
                const auto *frozen = dspark_cuda_cold_->members() > 1 ? decode_replicated_dense_weight_set_.get() : frozenWeightSet();
                if (!frozen) return GraphBuildResult("DeepSeek-V4 serving NextN has no target embedding weights");
                stage = deepseek4::NextNCUDAGraph::makeServingPieceStage(
                    dspark_cuda_sidecar_, *frozen, *arena_, rows, &binding.piece->rows,
                    static_cast<const std::int32_t *>(input.token_ids_device),
                    static_cast<const std::int32_t *>(input.position_ids_device),
                    binding.seats, gpu_serving_->seats, rings.front());
            }
            else
            {
                stage = deepseek4::DSparkCUDACommittedContext::makeServingPieceStage(
                    dspark_cuda_sidecar_, *arena_, rows, &binding.piece->rows,
                    static_cast<const std::int32_t *>(input.position_ids_device), binding.seats, gpu_serving_->seats, std::move(rings));
            }
            const auto name = stage->name();
            graph.addNode(name, std::move(stage), state_.device_id);
            graph.setTerminalNode(name);
            return GraphBuildResult(std::move(graph), ForwardOutput{});
        }
        std::unique_ptr<IComputeStage> commit;
        if (is_nextn)
        {
            const auto *frozen = dspark_cuda_cold_->members() > 1 ? decode_replicated_dense_weight_set_.get() : frozenWeightSet();
            if (!frozen) return GraphBuildResult("DeepSeek-V4 serving NextN has no target embedding weights");
            commit = deepseek4::NextNCUDAGraph::makeServingDecodeStage(
                dspark_cuda_sidecar_, *frozen, *arena_, rows, width, input.serving_block_drafter.window,
                static_cast<const std::int32_t *>(input.token_ids_device), gpu_serving_->seats, rings.front());
        }
        else
        {
            commit = deepseek4::DSparkCUDACommittedContext::makeServingDecodeStage(
                dspark_cuda_sidecar_, *arena_, rows, input.serving_block_drafter.window,
                input.serving_block_drafter.kept, gpu_serving_->seats, std::move(rings));
        }
        const auto commit_name = commit->name();
        const bool needs_undo = width > 1 || (gpu_serving_->mixed_block_verify && rows > 1);
        if (needs_undo)
        {
            auto *dsv4 = dynamic_cast<DeepSeekV4Graph *>(graph_builder_.get());
            const auto &serving_rows = graph_builder_->config().deepseek_v4_serving_rows;
            if (!dsv4 || !serving_rows || !dsv4->servingVerifierUndo())
                return GraphBuildResult("DeepSeek-V4 serving verifier undo has no declared registry or workspace");
            auto undo = deepseek4::makeDeepSeekV4ServingVerifierUndoStage(
                *arena_, *serving_rows->workspace(), dsv4->servingVerifierUndo(), state_.device_id,
                gpu_serving_->mixed_block_verify ? 1u : static_cast<unsigned>(width), input.serving_block_drafter.window);
            const auto undo_name = undo->name();
            graph.addNode(undo_name, std::move(undo), state_.device_id);
            graph.addNode(commit_name, std::move(commit), state_.device_id);
            graph.addDependency(commit_name, undo_name);
            graph.setTerminalNode(commit_name);
        }
        else
        {
            graph.addNode(commit_name, std::move(commit), state_.device_id);
            graph.setTerminalNode(commit_name);
        }
        return GraphBuildResult(std::move(graph), ForwardOutput{});
    }
    const auto *bindings = selectMTPDecodeWeightBindings("serving predictor");
    if (!bindings || bindings->mtp.depths.empty()) return GraphBuildResult("the model has no predictor weights");
    const auto extension = [&](BufferId id) -> TensorBase * {
        const auto found = state_.extension_buffers.find(id);
        return found == state_.extension_buffers.end() ? nullptr : found->second.get();
    };
    if (!graph_builder_->validateMTPSidecarBuffers(kv_only, [&](BufferId id) { return extension(id) != nullptr; }) || !state_.prefix_terminal_hidden)
        return GraphBuildResult("the predictor has no activation buffers");
    MTPForwardOutput output{.logits = extension(BufferId::MTP_LOGITS), .hidden = extension(BufferId::MTP_HIDDEN), .embedding = extension(BufferId::MTP_EMBEDDING),
        .norm_hidden = extension(BufferId::MTP_NORM_HIDDEN), .norm_embedding = extension(BufferId::MTP_NORM_EMBEDDING), .concat = extension(BufferId::MTP_CONCAT),
        .projected = extension(BufferId::MTP_PROJECTED), .q = extension(BufferId::MTP_Q_PROJ), .k = extension(BufferId::MTP_K_PROJ), .v = extension(BufferId::MTP_V_PROJ),
        .q_raw = extension(BufferId::MTP_FA_Q_RAW), .q_gate = extension(BufferId::MTP_FA_GATE), .attn_output = extension(BufferId::MTP_ATTN_OUTPUT),
        .attn_proj = extension(BufferId::MTP_ATTN_PROJ), .gate = extension(BufferId::MTP_GATE_PROJ), .up = extension(BufferId::MTP_UP_PROJ), .ffn_output = extension(BufferId::MTP_FFN_OUTPUT)};
    const int rows = input.batch_size * input.seq_len;
    for (const TensorBase *tensor : {static_cast<TensorBase *>(state_.prefix_terminal_hidden.get()), output.embedding, output.norm_hidden, output.norm_embedding, output.concat, output.projected, output.k, output.v})
        if (tensor->rows() < static_cast<std::size_t>(rows)) return GraphBuildResult("the buffers of the predictor are too small for " + std::to_string(rows) + " rows");
    const auto &depth = bindings->mtp.depths.front();
    if (!kv_only && depth.fa_block.moe_gate && graph_builder_->usesFragmentedMTPSidecarDiagnosticBuffers())
        output.moe = MoEActivationBindings::bind(graph_builder_->config().moe.routed_compute_policy, rows, extension);
    MTPForwardInput predictor;
    predictor.capture_role = kv_only ? MTPSidecarCaptureRole::KVOnly : MTPSidecarCaptureRole::Full;
    predictor.draft_token_ids_device = input.token_ids_device;
    predictor.terminal_hidden = state_.prefix_terminal_hidden.get();
    predictor.position_ids_device = input.position_ids_device;
    predictor.sequence_lengths_device = input.sequence_lengths_device;
    predictor.batch_size = input.batch_size;
    predictor.seq_len = input.seq_len;
    predictor.paged_body = input.paged_body;
    predictor.device_state_publication_stream = input.device_state_publication_stream;
    predictor.device = input.device;
    predictor.kv_cache_only = kv_only;
    predictor.graph_submission_intent = input.graph_submission_intent;
    const bool use_compact_draft_argmax =
        !kv_only && rows == 1 && !servesInGPUGroup() && state_.device_id.is_cuda() &&
        graph_builder_->architectureName() == "qwen4exp" &&
        argmax_partial_vals_dev_ != nullptr && argmax_partial_idxs_dev_ != nullptr &&
        argmax_partial_capacity_ >= 1;
    if (use_compact_draft_argmax)
    {
        predictor.compact_shard_argmax = true;
        predictor.argmax_partial_values_device = static_cast<float *>(argmax_partial_vals_dev_);
        predictor.argmax_partial_indices_device = static_cast<std::int32_t *>(argmax_partial_idxs_dev_);
        predictor.argmax_partial_capacity = argmax_partial_capacity_;
    }
    ComputeGraph graph = graph_builder_->buildMTPGraph(0, depth, predictor, output);
    if (!graph.size()) return GraphBuildResult("the model built no graph for its predictor");
    ForwardOutput result;
    result.logits = kv_only ? nullptr : output.logits;
    result.hidden = kv_only ? nullptr : output.hidden;
    return GraphBuildResult(std::move(graph), result);
}

bool DeviceGraphOrchestrator::declareServingPredictorBodies(
    std::vector<std::unique_ptr<ComputeGraph>> &owned,
    std::vector<WorkspaceGraphParticipantRole> &roles)
{
    if (!gpu_serving_->most_drafts) return true;
    void *const stream = explicitGPUStreamForOperation("serving_predictor_manifest");
    const int seats = static_cast<int>(gpu_serving_->seats), widest = static_cast<int>(gpu_serving_->most_drafts) + 1;
    using Kind = ServingBodyRequest::Kind;
    if (gpu_serving_->block_drafts)
    {
        static const serving_step::Window dummy_window{};
        static std::int32_t dummy_i32 = 0;
        static std::uint32_t dummy_u32 = 0;
        const serving_drafts::KeptRows dummy_kept{.count = &dummy_i32, .positions = &dummy_i32, .seats = &dummy_u32};
        const auto declare = [&](Kind kind, int rows, int width, bool piece, bool mixed = false) {
            auto body = declarePagedBody(gpu_serving_->declaredModelState(), rows, piece, piece ? 1 : width, kind == Kind::Predictor, true, mixed);
            auto result = buildForwardGraph(servingBodyInput({.kind = kind, .rows = rows, .width = piece ? rows : width, .seats = seats,
                .most_rows = static_cast<int>(gpu_serving_->mostRows()), .piece = piece,
                .tokens = static_cast<const std::int32_t *>(request_token_ids_dev_), .positions = static_cast<const std::int32_t *>(request_position_ids_dev_),
                .pages = body.get(), .stream = stream, .window = &dummy_window, .sampled = &dummy_i32, .kept = dummy_kept,
                .proposals = static_cast<int>(gpu_serving_->most_drafts)}, ForwardGraphSubmissionIntent::WorkspaceDeclaration));
            if (!result)
            {
                LOG_ERROR("[Serving] The block drafter for " << rows << " rows cannot be declared: " << result.error());
                return false;
            }
            declared_serving_bodies_.push_back(std::move(body));
            owned.push_back(std::make_unique<ComputeGraph>(std::move(result.graph())));
            roles.push_back(piece ? WorkspaceGraphParticipantRole::Prefill : WorkspaceGraphParticipantRole::Decode);
            return true;
        };
        const int most_draft = static_cast<int>(serving_step::mostDrafting(gpu_serving_->bodyLimits()));
        for (int requests = 1; requests <= most_draft; ++requests)
            if (!declare(Kind::Predictor, requests, 1, false)) return false;
        if (gpu_serving_->mixed_block_verify)
        {
            const int max_mixed = static_cast<int>(serving_step::mostMixedRows(gpu_serving_->bodyLimits(), gpu_serving_->most_drafts));
            for (int rows = 1; rows <= max_mixed; ++rows)
                if (!declare(Kind::PredictorKV, rows, 1, false, rows > 1)) return false;
        }
        else
        {
            const auto most = [&](int width) { return static_cast<int>(serving_step::mostRequests(gpu_serving_->bodyLimits(), static_cast<std::uint32_t>(width))); };
            for (int width = 1; width <= widest; ++width)
                for (int requests = 1; requests <= most(width); ++requests)
                    if (!declare(Kind::PredictorKV, requests * width, width, false)) return false;
        }
        for (int rows = static_cast<int>(gpu_serving_->bodyLimits().leastPiece()); rows <= static_cast<int>(gpu_serving_->most_chunk_rows); rows *= 2)
            if (!declare(Kind::PredictorKV, rows, rows, true)) return false;
        return true;
    }
    const std::vector<paged_attention::Layer> layers{gpu_serving_->pages.layers.back()};
    const auto declare = [&](ServingBodyRequest::Kind kind, int rows, int width, bool piece) {
        auto body = declarePagedBody(layers, rows, piece, piece ? 1 : width, kind == ServingBodyRequest::Kind::Predictor, true);
        auto result = buildForwardGraph(servingBodyInput({.kind = kind, .rows = rows, .width = piece ? rows : width, .seats = seats, .most_rows = static_cast<int>(gpu_serving_->mostRows()), .piece = piece,
            .tokens = static_cast<const std::int32_t *>(request_token_ids_dev_), .positions = static_cast<const std::int32_t *>(request_position_ids_dev_), .pages = body.get(), .stream = stream},
            ForwardGraphSubmissionIntent::WorkspaceDeclaration));
        if (!result)
        {
            LOG_ERROR("[Serving] The predictor for " << rows << " rows cannot be declared: " << result.error());
            return false;
        }
        declared_serving_bodies_.push_back(std::move(body));
        owned.push_back(std::make_unique<ComputeGraph>(std::move(result.graph())));
        roles.push_back(piece ? WorkspaceGraphParticipantRole::Prefill : WorkspaceGraphParticipantRole::Decode);
        return true;
    };
    const auto most = [&](int width) { return static_cast<int>(serving_step::mostRequests(gpu_serving_->bodyLimits(), static_cast<std::uint32_t>(width))); };
    for (int requests = 1; requests <= most(1); ++requests)
        if (!declare(Kind::Predictor, requests, 1, false)) return false;
    for (int width = 1; width <= widest; ++width)
        for (int requests = 1; requests <= most(width); ++requests)
            if (!declare(Kind::PredictorKV, requests * width, width, false)) return false;
    for (int rows = static_cast<int>(gpu_serving_->bodyLimits().leastPiece()); rows <= static_cast<int>(gpu_serving_->most_chunk_rows); rows *= 2)
        if (!declare(Kind::PredictorKV, rows, rows, true)) return false;
    return true;
}

TensorBase *DeviceGraphOrchestrator::servingBodyLogits(int rows, bool piece, int most_rows, std::string &error)
{
    // The decode bodies of a model that keeps its attention state itself share one builder, so they share one place as well.
    const bool own_state = gpu_serving_->pages.layers.empty();
    if (piece || (rows == 1 && !own_state)) return state_.logits.get();
    // One bank for every number of rows: only one body runs at a time.
    if (!serving_logits_)
        serving_logits_ = std::shared_ptr<TensorBase>(tensor_factory_->createFP32(
            {static_cast<std::size_t>(most_rows), static_cast<std::size_t>(state_.vocab_size)}, state_.device_id).release());
    if (!serving_logits_ || rows > most_rows || serving_logits_->shape().front() != static_cast<std::size_t>(most_rows) ||
        !arena_->bindExternalBuffer(BufferId::ALL_POSITION_LOGITS, serving_logits_.get()))
    {
        error = "the logits of " + std::to_string(rows) + " rows have no memory";
        return nullptr;
    }
    // That builder needs the address before the first graph exists.
    if (own_state && !serving_logits_->gpu_data_ptr())
        TransferEngine::prepareDeviceOutput(serving_logits_.get(), state_.device_id, explicitGPUStreamForOperation("serving_logits"));
    return serving_logits_.get();
}

ForwardInput DeviceGraphOrchestrator::servingBodyInput(const ServingBodyRequest &request, ForwardGraphSubmissionIntent intent) const
{
    ForwardInput input;
    input.token_ids_device = request.tokens;
    input.position_ids_device = request.positions;
    input.position_policy = ForwardPositionPolicy::ExplicitRows;
    input.execution_role = ForwardExecutionRole::MainInference;
    input.execution_phase = request.piece ? ForwardExecutionPhase::Prefill : ForwardExecutionPhase::Decode;
    input.graph_submission_intent = intent;
    input.batch_size = request.requests();
    input.seq_len = input.real_seq_len = request.rows / input.batch_size;
    using Kind = ServingBodyRequest::Kind;
    input.serving_predictor = request.kind == Kind::Model ? ForwardInput::ServingPredictor::None :
        request.kind == Kind::Predictor ? ForwardInput::ServingPredictor::Drafts : ForwardInput::ServingPredictor::KV;
    input.serving_block_drafter = {request.window, request.sampled, request.kept, request.proposals};
    // Not a position: it only says that the request may have a history, which is always possible.
    input.position_offset = input.token_offset = 1;
    input.device_state_publication_stream = request.stream;
    input.device = state_.device_id;
    input.paged_body = request.pages;
    input.gdn_live_state = gpu_serving_recurrent_bank_.get();
    if (request.piece && gpu_serving_->counted_pieces && request.pages &&
        request.pages->binding().piece && !request.pages->binding().model)
    {
        static_assert(sizeof(int) == sizeof(std::int32_t) && alignof(int) == alignof(std::int32_t));
        input.sequence_lengths_device = reinterpret_cast<const std::int32_t *>(&request.pages->binding().piece->rows);
        input.bucket_seq_len = request.rows;
    }
    return input;
}

std::optional<ServingBody> DeviceGraphOrchestrator::captureServingBody(const ServingBodyRequest &request, std::string &error)
{
    const auto fail = [&](std::string reason) -> std::optional<ServingBody> {
        error = std::move(reason);
        return std::nullopt;
    };
    if (!state_.device_id.is_gpu() || !graph_builder_ || !arena_ || !state_.logits) return fail("the model has no graph on a GPU");
    if (request.rows <= 0 || !request.tokens || !request.positions || !request.pages || !request.stream) return fail("the body has no rows, pages or stream");
    ForwardOutput output;
    const TensorBase *hidden = nullptr;
    if (request.kind == ServingBodyRequest::Kind::Model)
    {
        ModelBuffers buffers = state_.toModelBuffers();
        buffers.logits = servingBodyLogits(request.rows, request.piece, request.most_rows, error);
        if (!buffers.logits) return std::nullopt;
        setBuffers(buffers);
        output.logits = buffers.logits;
        output.hidden = state_.hidden.get();
        hidden = state_.hidden.get();
    }
    else if (request.kind == ServingBodyRequest::Kind::Predictor && !gpu_serving_->block_drafts)
    {
        output.logits = state_.extension_buffers.at(BufferId::MTP_LOGITS).get();
        output.hidden = state_.extension_buffers.at(BufferId::MTP_HIDDEN).get();
        hidden = state_.extension_buffers.at(BufferId::MTP_HIDDEN).get();
        if (output.logits->rows() < static_cast<std::size_t>(request.rows)) return fail("the predictor has no memory for the logits of " + std::to_string(request.rows) + " rows");
    }
    ensureForwardEngine();
    std::optional<ForwardGraphSignature> signature;
    if (!forward_engine_->execute(servingBodyInput(request, ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch), output, *this, &signature) || !signature)
        return fail("the forward graph could not be captured (see the error above)");
    std::string detail;
    const IGPUGraphCapture *capture = nullptr;
    std::optional<std::uint32_t> hosted;
    if (gpu_serving_->cpu_experts)
    {
        // The host serves the experts on CPUs while this graph runs, so no loop on the device can contain it.
        if (!forward_engine_->retainedDecodeGraph(*signature, &detail)) return fail("the forward graph was not retained: " + detail);
        hosted = static_cast<std::uint32_t>(hosted_serving_bodies_.size());
        hosted_serving_bodies_.push_back(*signature);
    }
    else
    {
        const auto body = forward_engine_->deviceLoopGraphTemplate(*signature, &detail);
        if (!body) return fail("the forward graph is not one complete capture: " + detail);
        capture = body->capture;
    }
    const auto at = [](const ITensor *tensor) { return static_cast<const float *>(dynamic_cast<const TensorBase &>(*tensor).gpu_data_ptr()); };
    if (request.kind == ServingBodyRequest::Kind::PredictorKV)
        return ServingBody{capture};
    if (request.kind == ServingBodyRequest::Kind::Predictor && gpu_serving_->block_drafts)
    {
        const float *conf = nullptr;
        if (dspark_cuda_sidecar_ && dspark_cuda_sidecar_->manifest().method() != DrafterMethod::LearnedNextN)
            if (const auto *tensor = arena_->getTensor(BufferId::DSPARK_CONFIDENCE)) conf = at(tensor);
        return ServingBody{capture, nullptr, nullptr, false, conf};
    }
    if (!output.logits || !at(output.logits)) return fail("the logits of the body have no device memory");
    const bool compact_argmax =
        request.kind == ServingBodyRequest::Kind::Predictor && !gpu_serving_->block_drafts &&
        request.rows == 1 && !servesInGPUGroup() && state_.device_id.is_cuda() &&
        graph_builder_->architectureName() == "qwen4exp" &&
        argmax_partial_vals_dev_ != nullptr && argmax_partial_idxs_dev_ != nullptr &&
        argmax_partial_capacity_ >= 1;
    std::size_t kernels = 0;
    if (hosted)
    {
        const auto counted = forward_engine_->retainedDecodeKernelCount(*signature);
        kernels = counted.all;
        const std::string what = request.piece ? "prompt piece" : "decode rows";
        const auto layers = static_cast<std::size_t>(graph_builder_->config().n_layers);
        PerfStatsCollector::addCounter("serving", "body_kernels", static_cast<double>(counted.all), "setup", state_.device_id.toString(),
            {{"body", what}, {"rows", std::to_string(request.rows)}, {"layers", std::to_string(layers)},
             {"most_per_layer", std::to_string(counted.units.size() > 2u ? *std::max_element(counted.units.begin() + 1, counted.units.end() - 1) : 0u)}});
        // For each layer, not only for all together: a check on a few layers must fail if the complete model would not start.
        enforceEachModelLayerComputeNodeBudget(counted.all, counted.units, layers, "CUDA", "serving body of " + std::to_string(request.rows) + " " + what);
    }
    return ServingBody{capture, at(output.logits), hidden ? at(hidden) : nullptr, compact_argmax, nullptr, hosted, kernels};
}

bool DeviceGraphOrchestrator::launchHostedBody(const HostedServingLaunch &launch, std::string &error)
{
    if (launch.body >= hosted_serving_bodies_.size() || launch.requests <= 0 || launch.rows % launch.requests || !launch.stream)
    {
        error = "a serving body with CPU experts was launched without its graph, rows or stream";
        return false;
    }
    using Role = MoEOverlayInferenceGraphRole;
    return replayExpertOverlayForward(hosted_serving_bodies_[launch.body],
        {.role = launch.piece ? Role::MainPrefill : Role::MainDecode, .requests = launch.requests, .rows_per_request = launch.rows / launch.requests},
        launch.stream, [&](void *) { return !launch.behind || launch.behind(); }, &error);
}

void DeviceGraphOrchestrator::abandonHostedBodies() noexcept
{
    // The bodies were all captured before the first window, so nobody changes these lists any more.
    for (const auto &signature : hosted_serving_bodies_) forward_engine_->abandonCapturedTickets(signature);
}

bool DeviceGraphOrchestrator::admitPromptRows(std::shared_ptr<const PromptEmbeddingRows> rows, void *stream, std::string &error)
{
    auto *const backend = getBackendFor(state_.device_id);
    if (backend && stagePromptEmbeddingRows(std::move(rows)) && admitPromptEmbeddingRowsOnDevice(*backend, stream)) return true;
    error = "the images of the prompt could not be brought to " + state_.device_id.toString() + " (see the preceding error)";
    return false;
}

GPUServingCodecParameters DeviceGraphOrchestrator::servingCodecParameters() const
{
    const auto &config = graph_builder_->config();
    return {.rope_theta = config.rope_theta, .rotary_width = static_cast<int>(static_cast<float>(config.head_dim) * config.partial_rotary_factor), .turboquant = config.turboquant_ctx};
}

bool DeviceGraphOrchestrator::servesInGPUGroup() const noexcept { return gpu_serving_ && gpu_serving_->cards > 1; }

#if defined(HAVE_CUDA)
void DeviceGraphOrchestrator::reportGPUServingWindow(const CUDAServingWindowDevice &window, double seconds) const
{
    LOG_INFO("[Serving] " << state_.device_id.toString() << " serves " << gpu_serving_->seats << " requests at once from " << gpu_serving_->frames << " pages of "
        << gpu_serving_->page_rows << " tokens (" << (gpu_serving_->frameBytes() >> 20) << " MiB); one step has at most " << window.kernels() << " kernels, captured in "
        << seconds << " s");
    std::size_t planned = 0;
    for (const auto &row : physical_memory_authority_->admission()->plan().resources())
        if (row.resource().device == state_.device_id) planned += row.bytes(PhysicalMemoryOwner::NativeGraphExecutable);
    // The driver decides what a graph takes; the plan can only estimate it. More than planned is memory that somebody else counts on.
    const auto message = "[Serving] The graphs of the window take " + std::to_string(window.graphBytes() >> 20) + " MiB of GPU memory; the plan has " +
        std::to_string(planned >> 20) + " MiB for them";
    if (window.graphBytes() > planned) LOG_WARN(message); else LOG_INFO(message);
}
#endif

std::unique_ptr<IServingWindowDevice> DeviceGraphOrchestrator::openGPUServingGroup(
    std::span<DeviceGraphOrchestrator *const> runners, ILocalTPContext &exchange)
{
#if defined(HAVE_CUDA)
    const auto started = std::chrono::steady_clock::now();
    std::vector<CUDAServingWindowGroup::Card> cards;
    for (auto *runner : runners)
    {
        if (!runner || !runner->servesInGPUGroup() || runner->gpu_serving_ != runners.front()->gpu_serving_ || !runner->state_.device_id.is_cuda())
            throw std::invalid_argument("the cards of a serving session were not set up for the same one");
        auto &card = cards.emplace_back();
        card.context = &GPUDeviceContextPool::instance().getNvidiaContext(runner->state_.device_id.cuda_ordinal());
        card.authority = runner->physical_memory_authority_;
        card.source = runner;
        card.recurrent = runner->gpu_serving_region_bank_.get();
        if (!exchange.exportPeerPushBinding(static_cast<int>(cards.size()) - 1, card.exchange))
            throw std::runtime_error("the cards have no direct access to each other");
    }
    auto group = std::make_unique<CUDAServingWindowGroup>(*runners.front()->gpu_serving_, std::move(cards), runners.front()->servingCodecParameters(),
        CUDAServingWindowGroup::Limits{.abort = [&exchange] { return exchange.signalNativeCompletionAbort(); }});
    if (runners.front()->gpu_serving_->most_drafts && !runners.front()->gpu_serving_->cost_target_base_us)
        (void)group->calibrateStepCostLedger();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    for (std::size_t i = 0; i < runners.size(); ++i) runners[i]->reportGPUServingWindow(group->card(i), seconds);
    return group;
#else
    (void)runners; (void)exchange;
    throw std::runtime_error("this build has no serving window for several GPUs");
#endif
}

bool DeviceGraphOrchestrator::openGPUServingWindow()
{
#if defined(HAVE_CUDA)
    if (!state_.device_id.is_cuda()) return false;
    if (servesInGPUGroup()) return gpu_serving_region_bank_ != nullptr;
    const auto started = std::chrono::steady_clock::now();
    try
    {
        prepareRetainedStorageBinding();
        ServingStorageBoundary storage{};
        if (retained_storage_boundary_ && device_generation_storage_.control_device)
        {
            storage.boundary = retained_storage_boundary_;
            storage.healthy = device_generation_storage_.control_device + sampling_math::kDeviceGenerationControlOk;
            storage.error = device_generation_storage_.control_device + sampling_math::kDeviceGenerationControlErrorCode;
        }
        GPUServingSeatStates *const seat_states = gpu_serving_region_bank_
            ? static_cast<GPUServingSeatStates *>(gpu_serving_region_bank_.get())
            : static_cast<GPUServingSeatStates *>(gpu_serving_recurrent_bank_.get());
        auto window = std::make_unique<CUDAServingWindowDevice>(*gpu_serving_, GPUDeviceContextPool::instance().getNvidiaContext(state_.device_id.cuda_ordinal()),
            physical_memory_authority_, servingCodecParameters(),
            *this, seat_states, PeerPushBinding{}, std::move(storage));
        if (gpu_serving_->most_drafts && !gpu_serving_->cost_target_base_us)
            (void)window->calibrateStepCostLedger();
        reportGPUServingWindow(*window, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        gpu_serving_window_ = std::move(window);
        return true;
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("[Serving] The serving window on " << state_.device_id.toString() << " could not be built: " << e.what());
        return false;
    }
#else
    LOG_ERROR("[Serving] This build has no serving window for " << state_.device_id.toString());
    return false;
#endif
}
} // namespace llaminar2
