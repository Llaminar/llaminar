/**
 * @file DeviceGraphOrchestratorServingBodies.cpp
 * @brief The model graphs of a GPU serving session: one complete capture for each exact number of rows.
 *
 * A body uses the ordinary graph builder and the ordinary forward engine. Only its KV and recurrent state have another
 * owner: the page pool and the bank of all seats. The window composes the captures; this file never launches one.
 */
#include "DeviceGraphOrchestrator.h"

#include "backends/GPUDeviceContextPool.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"
#include "kernels/common/PagedBodyRecorder.h"

#if defined(HAVE_CUDA)
#include "execution/serving/CUDAServingWindowDevice.h"
#endif

namespace llaminar2
{
IServingWindowDevice *DeviceGraphOrchestrator::gpuServingWindow() { return gpu_serving_window_.get(); }

TensorBase *DeviceGraphOrchestrator::servingBodyLogits(int rows, bool piece, int seats, std::string &error)
{
    if (piece || rows == 1) return state_.logits.get();
    // One bank for every number of requests: only one body runs at a time.
    if (!serving_logits_)
        serving_logits_ = std::shared_ptr<TensorBase>(tensor_factory_->createFP32(
            {static_cast<std::size_t>(seats), static_cast<std::size_t>(state_.vocab_size)}, state_.device_id).release());
    if (!serving_logits_ || rows > seats || serving_logits_->shape().front() != static_cast<std::size_t>(seats) ||
        !arena_->bindExternalBuffer(BufferId::ALL_POSITION_LOGITS, serving_logits_.get()))
    {
        error = "the logits of " + std::to_string(rows) + " requests have no memory";
        return nullptr;
    }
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
    input.batch_size = request.piece ? 1 : request.rows;
    input.seq_len = input.real_seq_len = request.piece ? request.rows : 1;
    // Not a position: it only says that the request may have a history, which is always possible.
    input.position_offset = input.token_offset = 1;
    input.device_state_publication_stream = request.stream;
    input.device = state_.device_id;
    input.paged_body = request.pages;
    input.gdn_live_state = gpu_serving_recurrent_bank_.get();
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
    ModelBuffers buffers = state_.toModelBuffers();
    buffers.logits = servingBodyLogits(request.rows, request.piece, request.seats, error);
    if (!buffers.logits) return std::nullopt;
    setBuffers(buffers);
    ensureForwardEngine();
    ForwardOutput output;
    output.logits = buffers.logits;
    output.hidden = state_.hidden.get();
    std::optional<ForwardGraphSignature> signature;
    if (!forward_engine_->execute(servingBodyInput(request, ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch), output, *this, &signature) || !signature)
        return fail("the forward graph could not be captured (see the error above)");
    std::string detail;
    const auto body = forward_engine_->deviceLoopGraphTemplate(*signature, &detail);
    if (!body) return fail("the forward graph is not one complete capture: " + detail);
    const auto *at = static_cast<const float *>(buffers.logits->gpu_data_ptr());
    if (!at) return fail("the logits of the body have no device memory");
    return ServingBody{body->capture, at};
}

bool DeviceGraphOrchestrator::openGPUServingWindow()
{
#if defined(HAVE_CUDA)
    if (!state_.device_id.is_cuda()) return false;
    const auto started = std::chrono::steady_clock::now();
    const auto &config = graph_builder_->config();
    try
    {
        auto window = std::make_unique<CUDAServingWindowDevice>(*gpu_serving_, GPUDeviceContextPool::instance().getNvidiaContext(state_.device_id.cuda_ordinal()),
            physical_memory_authority_, GPUServingCodecParameters{.rope_theta = config.rope_theta,
                .rotary_width = static_cast<int>(static_cast<float>(config.head_dim) * config.partial_rotary_factor), .turboquant = config.turboquant_ctx},
            *this, gpu_serving_recurrent_bank_.get());
        LOG_INFO("[Serving] " << state_.device_id.toString() << " serves " << gpu_serving_->seats << " requests at once from " << gpu_serving_->frames << " pages of "
            << gpu_serving_->page_rows << " tokens (" << (gpu_serving_->frameBytes() >> 20) << " MiB); one step has at most " << window->kernels() << " kernels, captured in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << " s");
        std::size_t planned = 0;
        for (const auto &row : physical_memory_authority_->admission()->plan().resources())
            if (row.resource().device == state_.device_id) planned += row.bytes(PhysicalMemoryOwner::NativeGraphExecutable);
        // The driver decides what a graph takes; the plan can only estimate it. More than planned is memory that somebody else counts on.
        const auto message = "[Serving] The graphs of the window take " + std::to_string(window->graphBytes() >> 20) + " MiB of GPU memory; the plan has " +
            std::to_string(planned >> 20) + " MiB for them";
        if (window->graphBytes() > planned) LOG_WARN(message); else LOG_INFO(message);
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
