/**
 * @file CUDAServingWindowDevice.cpp
 * @brief Memory, capture and launch of a serving window on CUDA.
 */
#include "execution/serving/CUDAServingWindowDevice.h"

#include "execution/PromptEmbeddingRows.h"

#include "backends/BackendManager.h"
#include "backends/IBackend.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/IRetainedGraphStorageBoundary.h"
#include "execution/local_execution/graph/RetainedStoragePerfStats.h"
#include "execution/serving/GPUServingSeatStates.h"
#include "execution/serving/ServingWindowCalibrator.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/cuda/serving/CUDAServingSampler.h"
#include "kernels/cuda/serving/CUDAServingWindow.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
using namespace cuda::serving;
using serving_step::Command;
using serving_step::Seat;
namespace rules = serving_pages;

WorkspaceRequirements requirementsOf(const std::vector<GPUServingGeometry::Array> &arrays)
{
    WorkspaceRequirements all;
    for (const auto &a : arrays) if (a.bytes) all.buffers.push_back({a.name, a.bytes, 256, true});
    return all;
}
std::size_t aligned(std::size_t bytes) { return (bytes + 255u) / 256u * 256u; }
void check(cudaError_t status, const char *what)
{
    if (status != cudaSuccess) throw std::runtime_error(std::string("serving window, ") + what + ": " + cudaGetErrorString(status));
}
} // namespace

struct CUDAServingWindowDevice::Impl
{
    GPUServingGeometry g;
    IWorkerGPUContext &context;
    IBackend *backend;
    GPUServingSeatStates *recurrent;
    int ordinal;
    void *stream;
    DeviceWorkspaceManager frames, control;
    std::unique_ptr<DeviceWorkspaceManager> images; ///< Saved recurrent states.
    IServingBodySource *source = nullptr;           ///< Outlives the window.
    std::unique_ptr<DeviceWorkspaceManager> exchange; ///< With a lower tier: what goes to the host and comes from it.
    ServingPageBuffer upward, downward;   ///< Pinned.
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::uint8_t *staging = nullptr;      ///< Pinned; everything the host uploads before a window.
    std::size_t staged = 0, staging_bytes = 0;
    std::uint8_t *report = nullptr;       ///< Pinned; what it reads after it.
    std::size_t report_bytes = 0;
    void *done = nullptr;                 ///< Event after the report.
    cudaEvent_t cal_start = nullptr;      ///< Timing event before calibration graph launch (lazy).
    cudaEvent_t cal_stop = nullptr;       ///< Timing event after calibration graph launch (lazy).
    std::optional<std::chrono::steady_clock::time_point> last_end; ///< Of the last window.
    std::chrono::steady_clock::time_point started;
    PeerPushBinding cards{};              ///< The exchange of a group.
    ServingStorageBoundary storage{};     ///< Optional retained host-storage service (Qwen4Exp off-GPU n-gram).
    RetainedStoragePerfStats storage_perf_stats;
    std::uint64_t storage_epoch = 0;
    std::optional<PagedModelState> model_state; ///< Of a model that keeps its attention state itself.
    serving_step::State *state_at = nullptr;
    WindowBinding window{};
    BodyInput input{};
    ReportBinding reporting{};
    DraftBinding drafts{};                ///< With a predictor.
    std::vector<std::unique_ptr<IGPUGraphCapture>> captures;
    std::vector<std::unique_ptr<IPagedBodyRecorder>> recorders;
    std::vector<std::string> names;
    std::unique_ptr<IGPUGraphCapture> graph;
    std::size_t graph_bytes = 0;
    /** @brief One body of a window that the host drives. */
    struct HostedBody
    {
        IGPUGraphCapture *before = nullptr, *behind = nullptr; ///< Its rows; then its tokens, and the step behind its last turn.
        std::optional<std::uint32_t> model{};                  ///< ServingBody::hosted; absent for the copy of staged rows.
        int requests = 1, rows = 0;
        bool piece = false;
        std::size_t kernels = 0;
    };
    /** @brief With CPU experts, instead of @c graph. */
    struct Hosted
    {
        IGPUGraphCapture *open = nullptr, *plan = nullptr, *close = nullptr;
        std::vector<HostedBody> bodies;       ///< By ServingTurn::body.
        ServingTurn *planned = nullptr;       ///< Pinned: the plan of the next turn.
    } hosted;

    Impl(GPUServingGeometry geometry, IWorkerGPUContext &gpu, std::shared_ptr<PhysicalMemoryAuthority> memory, GPUServingSeatStates *bank)
        : g(std::move(geometry)), context(gpu), backend(getBackendFor(DeviceId::cuda(gpu.deviceOrdinal()))), recurrent(bank), ordinal(gpu.deviceOrdinal()),
          stream(gpu.defaultStream()), frames(DeviceId::cuda(ordinal), aligned(g.frameBytes()), memory, PhysicalMemoryOwner::KVCache),
          control(DeviceId::cuda(ordinal), g.controlBytes(), memory, PhysicalMemoryOwner::SequenceMetadata), authority(std::move(memory))
    {
    }
    ~Impl()
    {
        if (storage.boundary && storage.boundary->hasActiveInterval())
        {
            try
            {
                storage.boundary->recordTerminalClose(stream);
                finishWindow();
                awaitAndPublishStorageTerminal();
            }
            catch (...) {}
        }
        // The graphs hold addresses of everything below.
        graph.reset();
        captures.clear();
        if (cal_start) cudaEventDestroy(cal_start);
        if (cal_stop) cudaEventDestroy(cal_stop);
        if (done) backend->destroyEvent(done, ordinal);
        if (staging) backend->freePinned(staging, ordinal);
        if (report) backend->freePinned(report, ordinal);
        if (hosted.planned) backend->freePinned(hosted.planned, ordinal);
        for (auto *memory : {upward.pages.data(), downward.pages.data()}) if (memory) backend->freePinned(memory, ordinal);
    }
    template <class T> T *at(const char *name) const { return static_cast<T *>(control.getBuffer(name)); }

    template <class T> T *exchangeAt(const char *name) const { return static_cast<T *>(exchange->getBuffer(name)); }

    /** @brief Copy host bytes to the device, in stream order. The staging memory is free again after the next report. */
    void upload(void *to, const void *from, std::size_t bytes)
    {
        const std::size_t first = staged;
        if (aligned(bytes) > staging_bytes - staged) throw std::runtime_error("the uploads of one window exceed their staging memory");
        staged += aligned(bytes);
        std::memcpy(staging + first, from, bytes);
        if (!backend->hostToDeviceOnStream(to, staging + first, bytes, ordinal, stream)) throw std::runtime_error("an upload to the GPU failed");
    }
    /** @brief Wait for the result of a window, or for what surrounds one. No captured work is open then. */
    void finishWindow()
    {
        if (!backend->recordEvent(done, ordinal, stream) || !backend->waitForEvent(done, ordinal)) throw std::runtime_error("the GPU did not finish a serving window");
        staged = 0;
    }
    /** @brief Join an active retained host-storage interval and publish its terminal PerfStats once. */
    void awaitAndPublishStorageTerminal()
    {
        if (!storage.boundary || !storage.boundary->hasActiveInterval()) return;
        std::exception_ptr failure;
        try { storage.boundary->awaitTerminal(); } catch (...) { failure = std::current_exception(); }
        try { storage_perf_stats.publish(storage.boundary->terminalObservation(), DeviceId::cuda(ordinal).toString()); }
        catch (...) { if (!failure) throw; }
        if (failure) std::rethrow_exception(failure);
    }

    /** @brief Join an active retained host-storage interval without publishing telemetry (calibration probes). */
    void awaitStorageTerminalQuiet()
    {
        if (!storage.boundary || !storage.boundary->hasActiveInterval()) return;
        storage.boundary->awaitTerminal();
    }

    /** @brief Construct the clean initial serving_step::State using current geometry and installed cost ledger. */
    serving_step::State initialState() const
    {
        serving_step::State state{};
        state.seats = at<Seat>("seats");
        state.tokens = at<std::int32_t>("tokens");
        state.pages = {at<rules::FrameRecord>("records"), at<std::uint32_t>("free"), at<rules::PageEntry>("table"), at<std::uint32_t>("rows"),
            g.frames, g.seats, g.pagesPerRequest(), g.page_rows, g.frames, 0u, 0u};
        state.seat_count = g.seats;
        state.context = g.context;
        state.most_chunk_rows = g.most_chunk_rows;
        state.most_body_rows = g.most_body_rows;
        state.counted_pieces = g.counted_pieces;
        state.one_row_pieces = g.bodyLimits().one_row_pieces;
        if (g.image_tokens) state.prompt_keys = at<std::int32_t>("prompt_keys");
        state.penalty_history = at<std::int32_t>("history");
        state.vocabulary = g.vocabulary;
        state.staging_rows = g.staging_pages * g.page_rows;
        state.away_pages = g.staging_pages ? g.away_pages : 0u;
        state.most_drafts = g.most_drafts;
        state.block_drafts = g.block_drafts;
        state.batched_block_drafts = g.batched_block_drafts;
        state.mixed_block_verify = g.mixed_block_verify;
        state.confidence_scheduled = g.confidence_scheduled;
        state.cost_target_base_us = g.cost_target_base_us;
        state.cost_target_row_us = g.cost_target_row_us;
        state.cost_draft_start_us = g.cost_draft_start_us;
        state.cost_draft_per_us = g.cost_draft_per_us;
        state.cost_target_knee_rows = g.cost_target_knee_rows;
        state.cost_target_row_hi_us = g.cost_target_row_hi_us;
        if (g.most_drafts) state.depth_policies = at<std::int32_t>("depth_policies");
        if (g.buckets())
        {
            state.prefixes = {at<rules::KeptPage>("kept"), at<std::int32_t>("kept_tokens"), at<std::uint32_t>("buckets"), g.buckets(), 0u, 0u};
            state.page_keys = at<std::uint64_t>("page_keys");
            state.prefixes.slot = g.checkpoints ? at<std::uint32_t>("checkpoint_entries") : nullptr;
            state.prefixes.slots = g.checkpoints;
            state.prefixes.needs_checkpoint = g.state_bytes != 0u;
        }
        return state;
    }

    /** @brief Reset all mutable control buffers, free-frame stack, initial state, and seat states cleanly. */
    void resetMutableState()
    {
        finishWindow();
        auto isReadOnly = [](const char *name) {
            return std::strcmp(name, "state_spans") == 0 || std::strcmp(name, "sections") == 0 ||
                std::strcmp(name, "rope_low") == 0 || std::strcmp(name, "rope_high") == 0 ||
                std::strcmp(name, "rotation") == 0 || std::strcmp(name, "codes") == 0 ||
                std::strcmp(name, "traced_states") == 0;
        };
        for (const auto &arr : g.arrays())
        {
            if (!arr.bytes || isReadOnly(arr.name)) continue;
            if (!backend->memset(control.getBuffer(arr.name), 0, arr.bytes, ordinal, stream))
                throw std::runtime_error(std::string("serving window reset failed on buffer ") + arr.name);
        }
        const auto state = initialState();
        upload(state_at, &state, sizeof(state));
        std::vector<std::uint32_t> free(g.frames);
        std::iota(free.rbegin(), free.rend(), 0u);
        upload(state.pages.free_frames, free.data(), free.size() * sizeof(std::uint32_t));
        if (recurrent)
        {
            for (std::uint32_t seat = 0u; seat < g.seats; ++seat)
                if (!recurrent->resetSeat(static_cast<int>(seat), stream))
                    throw std::runtime_error("serving window reset failed to clear recurrent seat state");
        }
        last_end.reset();
        finishWindow();
    }

    void allocate(const GPUServingCodecParameters &codec)
    {
        WorkspaceRequirements pool;
        pool.buffers.push_back({"frames", g.frameBytes(), 256, true});
        if (!frames.allocate(pool) || !control.allocate(requirementsOf(g.arrays()))) throw std::runtime_error("the GPU has no room for this serving session");
        if (!control.zeroAll(stream)) throw std::runtime_error("the memory of the serving session could not be cleared");
        if (g.checkpoints)
        {
            images = std::make_unique<DeviceWorkspaceManager>(DeviceId::cuda(ordinal), aligned(g.checkpointBytes()), authority, PhysicalMemoryOwner::RecurrentCheckpointState);
            WorkspaceRequirements saved;
            saved.buffers.push_back({"images", g.checkpointBytes(), 256, true});
            if (!images->allocate(saved)) throw std::runtime_error("the GPU has no room for saved recurrent states");
        }
        if (g.staging_pages)
        {
            exchange = std::make_unique<DeviceWorkspaceManager>(DeviceId::cuda(ordinal), g.stagingBytes(), authority, PhysicalMemoryOwner::PrefixArchiveStaging);
            if (!exchange->allocate(requirementsOf(g.stagingArrays()))) throw std::runtime_error("the GPU has no room for the staging memory of a lower tier");
            for (auto *side : {&upward, &downward})
            {
                const std::size_t pages = g.staging_pages * g.pages.frame_bytes, image = aligned(g.state_bytes);
                auto *memory = static_cast<std::uint8_t *>(backend->allocatePinned(pages + image + g.vocabulary * sizeof(float), ordinal));
                if (!memory) throw std::runtime_error("the host memory for the lower tier of a GPU could not be allocated");
                *side = {{memory, pages}, g.pages.frame_bytes, {memory + pages, g.state_bytes}, {reinterpret_cast<float *>(memory + pages + image), g.vocabulary}, 0u};
            }
        }
        const std::size_t seats = g.seats;
        // Tokens once for a prompt and once for outputs that a client chooses, then settings, commands and the tables of the start.
        staging_bytes = seats * (2 * aligned(serving_step::tokenStride(g.context) * sizeof(std::int32_t)) + 256 * GPUServingGeometry::kCommandsPerSeat + aligned(sizeof(SeatSampling)) +
                                 aligned(sizeof(serving_penalty::DrySettings)) + aligned(g.pagesPerRequest() * sizeof(std::uint64_t)) + aligned(GPUServingGeometry::kCommandsPerSeat * sizeof(Command))) +
            aligned(sizeof(WindowOrder)) + aligned(sizeof(serving_step::State)) + aligned(g.pages.sections.size() * sizeof(CopiedSection)) + aligned(g.state_spans * sizeof(StateSpan)) + aligned(g.state_spans * sizeof(serving_drafts::TracedState)) + aligned(g.frames * sizeof(std::uint32_t));
        report_bytes = sizeof(WindowReport) + seats * g.mostOutputs() * sizeof(std::int32_t);
        staging = static_cast<std::uint8_t *>(backend->allocatePinned(staging_bytes, ordinal));
        report = static_cast<std::uint8_t *>(backend->allocatePinned(report_bytes, ordinal));
        done = backend->createEvent(ordinal);
        if (!staging || !report || !done) throw std::runtime_error("the host memory of the serving session could not be allocated");

        const serving_step::State state = initialState();
        state_at = at<serving_step::State>("state");
        upload(state_at, &state, sizeof(state));
        std::vector<std::uint32_t> free(g.frames);
        std::iota(free.rbegin(), free.rend(), 0u); // The first page taken is the first in memory.
        upload(state.pages.free_frames, free.data(), free.size() * sizeof(std::uint32_t));
        std::vector<CopiedSection> sections;
        for (const auto &s : g.pages.sections) sections.push_back({s.offset, s.lead_bytes, s.row_bytes, s.row_tokens});
        upload(at<CopiedSection>("sections"), sections.data(), sections.size() * sizeof(CopiedSection));
        std::vector<StateSpan> spans;
        // Seats have state also where no memory is left to save any: a lower tier copies it from and to the seats.
        if (g.state_spans)
        {
            std::uint64_t offset = 0;
            for (const auto &span : recurrent->spans())
            {
                spans.push_back({reinterpret_cast<std::uint8_t *>(span.bank), span.bytes, offset});
                offset += span.bytes;
            }
            upload(at<StateSpan>("state_spans"), spans.data(), spans.size() * sizeof(StateSpan));
        }
        if (g.most_drafts && !g.block_drafts)
        {
            const auto &traced = recurrent->traced();
            auto *states = at<serving_drafts::TracedState>("traced_states");
            if (!traced.empty()) upload(states, traced.data(), traced.size() * sizeof(traced.front()));
            drafts = {.hidden = nullptr, .predicted = nullptr, .pending = recurrent->hidden(), .drafted = at<float>("drafted"), .pairs = nullptr, .width = g.hidden_width,
                .state_count = static_cast<std::uint32_t>(traced.size()), .blocks = traced.empty() ? 0u : traced.back().first_block + serving_drafts::blocksOf(traced.back()), .states = states};
        }
        finishWindow();

        auto *pool_at = static_cast<std::uint8_t *>(frames.getBuffer("frames"));
        window = {state_at, at<serving_step::Window>("window"), at<WindowOrder>("order"), at<std::int32_t>("sampled"), pool_at, g.pages.frame_bytes,
            at<CopiedSection>("sections"), static_cast<std::uint32_t>(g.pages.sections.size()),
            {at<serving_penalty::DrySettings>("dry"), at<std::uint32_t>("matches"), at<std::uint32_t>("penalties")}, {}, {},
            storage.healthy, storage.error, nullptr};
        if (g.state_spans)
            window.states = {at<StateSpan>("state_spans"), static_cast<std::uint32_t>(spans.size()), images ? static_cast<std::uint8_t *>(images->getBuffer("images")) : nullptr, g.state_bytes};
        if (g.cards > 1u) window.group = {at<serving_group::Words>("group"), at<float>("group_seen"), cards.abort, g.cards};
        input = {at<std::int32_t>("body_tokens"), at<std::int32_t>("body_positions"), at<std::uint32_t>("fed"), g.most_drafts ? at<std::int32_t>("body_drafts") : nullptr,
            at<paged_attention::DecodeWork>("decode"), at<paged_attention::PrefillWork>("piece")};
        reporting = {at<ReportBinding::Known>("known"), at<WindowReport>("report"),
            reinterpret_cast<std::int32_t *>(at<std::uint8_t>("report") + sizeof(WindowReport)), g.mostOutputs()};
        paged_attention::CodecTables tables{};
        std::size_t rotation_stride = 0;
        if (!g.pages.layers.empty())
        {
            const auto &layer = g.pages.layers.front();
            const auto host = GPUServingCodecTables::of(layer.codec, static_cast<int>(g.context), static_cast<int>(g.pages.layers.size()), layer.heads.keys, layer.heads.width, codec);
            const auto put = [&](const char *name, const std::vector<float> &values) -> const float * {
                if (values.empty()) return nullptr;
                auto *to = at<float>(name);
                // These tables can be larger than the staging memory of a window.
                const std::size_t most = (staging_bytes - 256) / 256 * 256 / sizeof(float);
                for (std::size_t first = 0; first < values.size(); first += most)
                {
                    upload(to + first, values.data() + first, std::min(most, values.size() - first) * sizeof(float));
                    finishWindow();
                }
                return to;
            };
            const float *codes = put("codes", host.codes);
            tables = {put("rope_low", host.rope_low), put("rope_high", host.rope_high), host.rope_pairs, put("rotation", host.rotation), codes, codes ? codes + 256 : nullptr};
            rotation_stride = host.rotation.size() / g.pages.layers.size();
        }
        for (auto &layer : g.pages.layers)
        {
            layer.tables = tables;
            if (tables.rotation) layer.tables.rotation += static_cast<std::size_t>(&layer - g.pages.layers.data()) * rotation_stride;
            layer.section.pool = pool_at;
            layer.section.table = state.pages.table;
            layer.section.frame_bytes = g.pages.frame_bytes;
            layer.section.pages_per_request = g.pagesPerRequest();
            layer.section.page_rows = g.page_rows;
        }
        if (g.pages.layers.empty() && recurrent)
        {
            PagedModelState own{.table = state.pages.table, .frame_bytes = g.pages.frame_bytes, .pages_per_request = g.pagesPerRequest(), .page_tokens = g.page_rows, .seats = g.seats};
            for (const auto &s : g.pages.sections) own.sections.push_back({pool_at + s.offset + s.lead_bytes, s.row_bytes, s.row_tokens});
            for (const auto &span : recurrent->spans()) own.regions.push_back(span.bank);
            model_state = std::move(own);
        }
    }

    IGPUGraphCapture *record(const char *what, const std::function<cudaError_t(cudaStream_t)> &work)
    {
        auto &capture = captures.emplace_back(context.createGraphCapture(stream));
        if (!capture || !capture->beginCapture()) throw std::runtime_error(std::string("serving window, ") + what + ": the capture did not begin");
        const cudaError_t status = work(static_cast<cudaStream_t>(stream));
        const bool ended = capture->endCapture();
        check(status, what);
        if (!ended) throw std::runtime_error(std::string("serving window, ") + what + ": the capture did not end");
        return capture.get();
    }

    LogitRecord logits() const { return {at<float>("recorded_logits"), g.mostOutputs() + g.most_drafts, g.vocabulary}; }

    /** @brief Draw the tokens behind a body, and keep its logits if the session records them. */
    cudaError_t drawWork(const SamplerBinding &sampler, int outputs, bool drafting, cudaStream_t s) const
    {
        const auto status = recordSampler(sampler, outputs, s);
        return status != cudaSuccess || !g.records_logits || drafting ? status : recordLogitRecord(window, logits(), sampler.logits, sampler.fed, outputs, s);
    }
    const IGPUGraphCapture *recordDraw(const SamplerBinding &sampler, int outputs, bool drafting = false)
    {
        return record("sampler", [&](cudaStream_t s) { return drawWork(sampler, outputs, drafting, s); });
    }
    /** @return The sampler without what depends on the body: logits and drafted tokens. */
    SamplerBinding samplerOfSeats() const
    {
        return {nullptr, static_cast<int>(g.vocabulary), at<SeatSampling>("settings"), at<std::int32_t>("history"), window.repeats.penalties, window.window->seat, input.fed,
            nullptr, {at<float>("candidates"), at<int>("candidate_tokens"), at<float>("mass")}, at<std::int32_t>("sampled")};
    }
    /** @brief Plan a turn. In a group, every card first sees what the others plan. */
    cudaError_t planWork(cudaStream_t s) const
    {
        if (!window.group.words) return recordNextBody(window, s);
        if (const auto status = recordProposedBody(window, s); status != cudaSuccess) return status;
        const float *digest = reinterpret_cast<const float *>(reinterpret_cast<const std::uint8_t *>(window.group.words) + offsetof(serving_group::Words, digest));
        if (!launchCUDAPeerPushAllGatherFP32(cards, digest, window.group.seen, nullptr, 1, serving_group::kDigestFields, nullptr, nullptr, s)) return cudaErrorInvalidValue;
        return recordAgreedBody(window, s);
    }
    /** @brief Plan the next turn and bring the plan to the host. */
    bool planTurn() { return hosted.plan->launch() && backend->deviceToHostOnStream(hosted.planned, window.window, sizeof(ServingTurn), ordinal, stream); }
    StagingBinding stagedRows() const
    {
        return {exchangeAt<std::uint8_t>("staged_pages"), g.state_bytes ? exchangeAt<std::uint8_t>("staged_image") : nullptr, exchangeAt<float>("staged_logits")};
    }

    /**
     * @brief The graphs of a window whose bodies need the host, one for each part of a turn.
     *
     * The order of the work is that of the captured loop: plan, rows of the body, model, tokens, commit. Without a predictor there
     * is one body for each number of requests and each size of a prompt piece.
     */
    void captureHosted(IServingBodySource &source)
    {
        const auto executable = [&](const char *what, const std::function<cudaError_t(cudaStream_t)> &work) {
            auto *const capture = record(what, work);
            if (!capture->instantiate()) throw std::runtime_error(std::string("serving window, ") + what + ": the graph could not be built");
            return capture;
        };
        static_assert(sizeof(ServingTurn) == offsetof(serving_step::Window, width) + sizeof(std::uint32_t) &&
            offsetof(ServingTurn, body) == offsetof(serving_step::Window, body) && offsetof(ServingTurn, following) == offsetof(serving_step::Window, following) &&
            offsetof(ServingTurn, requests) == offsetof(serving_step::Window, requests), "a turn is the beginning of the window");
        hosted.planned = static_cast<ServingTurn *>(backend->allocatePinned(sizeof(ServingTurn), ordinal));
        if (!hosted.planned) throw std::runtime_error("the host memory for the plan of a turn could not be allocated");
        hosted.open = executable("open", [&](cudaStream_t s) { return recordOpenWindow(window, s); });
        hosted.plan = executable("next body", [&](cudaStream_t s) { return planWork(s); });
        hosted.close = executable("close", [&](cudaStream_t s) { return recordCloseWindow(window, reporting, static_cast<int>(g.seats), s); });
        auto sampler = samplerOfSeats();
        std::map<std::pair<int, const float *>, IGPUGraphCapture *> samplers; // As in capture().
        const auto behind = [&](const float *logits, int outputs) {
            auto *&graph = samplers[{outputs, logits}];
            sampler.logits = logits;
            if (!graph) graph = executable("tokens", [&](cudaStream_t s) {
                auto status = drawWork(sampler, outputs, false, s);
                if (status == cudaSuccess && exchange) status = recordPromptLogits(window, exchangeAt<float>("prompt_logits"), s);
                return status == cudaSuccess ? recordAfterBody(window, s) : status;
            });
            return graph;
        };
        std::vector<Shape> shapes;
        for (std::uint32_t requests = 1; requests <= serving_step::mostRequests(g.bodyLimits(), 1u); ++requests) shapes.push_back({static_cast<int>(requests), 1, false});
        for (std::uint32_t rows = g.bodyLimits().leastPiece(); rows <= g.most_chunk_rows; rows *= 2) shapes.push_back({static_cast<int>(rows), static_cast<int>(rows), true});
        if (shapes.size() != serving_step::modelBodyCount(g.bodyLimits(), 0u)) throw std::logic_error("the shapes of a serving window differ from the bodies that its rules name");
        for (const Shape &shape : shapes)
        {
            names.push_back((shape.piece ? "serving piece of " : "serving requests: ") + std::to_string(shape.rows));
            const auto model = captureBody(source, ServingBodyRequest::Kind::Model, shape, g.pages.layers);
            auto *const before = executable("body input", [&](cudaStream_t s) { return recordBodyInput(window, input, shape.rows, shape.piece, model.logits, s); });
            auto *const after = behind(model.logits, shape.piece ? 1 : shape.rows);
            hosted.bodies.push_back({.before = before, .behind = after, .model = model.hosted, .requests = shape.piece ? 1 : shape.rows, .rows = shape.rows,
                .piece = shape.piece, .kernels = before->computeNodeCount() + model.kernels + after->computeNodeCount()});
        }
        if (!exchange) return;
        const auto staged = stagedRows();
        auto *const load = executable("load", [&](cudaStream_t s) { return recordLoad(window, staged, input.fed, s); });
        hosted.bodies.push_back({.before = load, .behind = behind(staged.logits, 1)});
    }

    struct Shape { int rows, width; bool piece; };
    /** @brief Let the model capture a body on its pages. @throws std::runtime_error if it cannot, or leaves out a part of it. */
    ServingBody captureBody(IServingBodySource &source, ServingBodyRequest::Kind kind, Shape shape, const std::vector<paged_attention::Layer> &of)
    {
        using Kind = ServingBodyRequest::Kind;
        const std::uint32_t *seat_of_row = window.window->seat, *owners = window.window->owner; // Addresses only.
        IPagedBodyRecorder *recorder = nullptr;
        if (!of.empty() || model_state)
        {
            const bool attends = kind != Kind::PredictorKV;
            const bool mixed_decode = g.mixed_block_verify && kind != Kind::Predictor && !shape.piece && shape.rows > 1;
            recorders.push_back(createCUDAPagedBodyRecorder({.layers = of, .decode = shape.piece ? nullptr : input.decode, .piece = shape.piece ? input.piece : nullptr,
                .summaries = shape.piece || !attends ? paged_attention::SummaryBank{}
                    : paged_attention::SummaryBank{at<float>("summary_sum"), at<float>("summary_highest"), at<float>("summary_total")},
                .seats = mixed_decode ? seat_of_row : owners,
                .row_req_first = mixed_decode ? window.window->row_req_first : nullptr,
                .row_req_width = mixed_decode ? window.window->row_req_width : nullptr,
                .rows = shape.rows, .width = shape.piece ? 1 : shape.width, .attends = attends, .predictor = kind != Kind::Model, .model = model_state}));
            recorder = recorders.back().get();
        }
        const serving_drafts::KeptRows kept_rows = g.block_drafts
            ? serving_drafts::KeptRows{.count = at<std::int32_t>("kept_count"), .positions = at<std::int32_t>("kept_positions"), .seats = at<std::uint32_t>("kept_seats")}
            : serving_drafts::KeptRows{};
        std::string error;
        const auto body = source.captureServingBody({.kind = kind, .rows = shape.rows, .width = shape.piece ? shape.rows : shape.width, .seats = static_cast<int>(g.seats),
            .most_rows = static_cast<int>(g.mostRows()), .piece = shape.piece, .tokens = input.tokens, .positions = input.positions, .pages = recorder, .stream = stream,
            .window = window.window, .sampled = at<std::int32_t>("sampled"), .kept = kept_rows, .proposals = static_cast<int>(g.most_drafts)}, error);
        const bool needs_logits = kind == Kind::Model || (kind == Kind::Predictor && !g.block_drafts);
        if (!body || (g.cpu_experts ? !body->hosted : !body->capture) || (needs_logits && !body->logits))
            throw std::runtime_error(names.back() + ": " + (error.empty() ? "the model gave no graph" : error));
        if (recorder && !recorder->complete()) throw std::runtime_error(names.back() + ": the model left out the append or the attention of a layer");
        return *body;
    }

    void capture(IServingBodySource &source)
    {
        const std::uint32_t *body_word = &window.window->body; // Address only.
        auto sampler = samplerOfSeats();
        const std::vector<DeviceControlledLoopEntryFragment> entry{{.name = "open serving window", .capture = record("open", [&](cudaStream_t s) { return recordOpenWindow(window, s); })}};
        std::vector<DeviceControlledLoopEntryFragment> terminal{{.name = "close serving window",
            .capture = record("close", [&](cudaStream_t s) { return recordCloseWindow(window, reporting, static_cast<int>(g.seats), s); })}};
        if (storage.boundary)
        {
            terminal.push_back({.name = "close immutable storage", .capture = record("close storage", [&](cudaStream_t s) {
                storage.boundary->recordTerminalClose(s);
                return cudaGetLastError();
            })});
        }
        std::vector<DeviceControlledLoopFragment> loop{{.name = "next serving body", .capture = record("next body", [&](cudaStream_t s) { return planWork(s); })}};
        // Bodies with the same number of outputs in the same place share a sampler.
        std::map<std::pair<int, const float *>, const IGPUGraphCapture *> samplers;
        const std::uint32_t bodies = serving_step::bodyCount(g.bodyLimits(), g.most_drafts), of_model = serving_step::modelBodyCount(g.bodyLimits(), g.most_drafts);
        // The predictor has the last page section, and its pages hold the same rows as those of the model.
        std::vector<paged_attention::Layer> layers = g.pages.layers, predictor;
        if (g.most_drafts && !g.block_drafts)
        {
            predictor.push_back(layers.back());
            layers.pop_back();
            const int pairs = static_cast<int>(std::max(g.mostRows(), g.most_chunk_rows));
            if (!(drafts.pairs = source.pairRows(pairs))) throw std::runtime_error("the model has no memory for the " + std::to_string(pairs) + " rows that its predictor reads");
        }
        names.reserve(bodies);
        const auto add = [&](std::uint32_t body, std::initializer_list<const IGPUGraphCapture *> parts) {
            for (const auto *part : parts)
                loop.push_back({.name = names.back().c_str(), .capture = part, .execution = DeviceControlledLoopFragmentExecution::CaseOfDeviceWord,
                    .condition_word_device = body_word, .case_index = static_cast<int>(body)});
        };
        using Kind = ServingBodyRequest::Kind;
        const auto captured = [&](Kind kind, Shape shape) { return captureBody(source, kind, shape, kind == Kind::Model ? layers : predictor); };
        const auto draws = [&](const float *logits, int outputs, bool drafting) {
            auto &draw = samplers[{outputs, logits}];
            sampler.logits = logits;
            // A single row of the model has no drafts before it, and a piece of a prompt does not write that list.
            sampler.drafted = drafting || outputs > 1 ? input.drafted : nullptr;
            if (!draw) draw = recordDraw(sampler, outputs, drafting);
            return draw;
        };
        /** All bodies must leave their hidden rows in the same place, because one kernel keeps them. */
        const auto keeps = [&](const float *&place, const float *hidden) {
            if (!hidden || (place && place != hidden)) throw std::runtime_error(names.back() + ": the hidden rows for the predictor have no fixed place");
            place = hidden;
        };
        std::vector<Shape> shapes;
        const std::uint32_t plain_decode = serving_step::mostRequests(g.bodyLimits(), 1u);
        for (std::uint32_t requests = 1; requests <= plain_decode; ++requests) shapes.push_back({static_cast<int>(requests), 1, false});
        for (std::uint32_t rows = g.bodyLimits().leastPiece(); rows <= g.most_chunk_rows; rows *= 2) shapes.push_back({static_cast<int>(rows), static_cast<int>(rows), true});
        if (g.mixed_block_verify)
        {
            const std::uint32_t max_mixed = serving_step::mostMixedRows(g.bodyLimits(), g.most_drafts);
            for (std::uint32_t rows = plain_decode + 1u; rows <= max_mixed; ++rows) shapes.push_back({static_cast<int>(rows), 1, false});
        }
        else
        {
            for (std::uint32_t width = 2; width <= g.most_drafts + 1u; ++width)
                for (std::uint32_t requests = 1; requests <= serving_step::mostRequests(g.bodyLimits(), width); ++requests) shapes.push_back({static_cast<int>(requests * width), static_cast<int>(width), false});
        }
        if (shapes.size() != of_model) throw std::logic_error("the shapes of a serving window differ from the bodies that its rules name");
        for (std::uint32_t body = 0; body < of_model; ++body)
        {
            const Shape shape = shapes[body];
            names.push_back((shape.piece ? "serving piece of " : g.mixed_block_verify ? "serving mixed rows: " : "serving requests: ") +
                std::to_string(shape.piece ? shape.rows : shape.rows / shape.width) +
                (!shape.piece && shape.width > 1 ? " with " + std::to_string(shape.width - 1) + " drafts" : ""));
            const auto model = captured(Kind::Model, shape);
            const auto *begin = record("body input", [&](cudaStream_t s) { return recordBodyInput(window, input, shape.rows, shape.piece, model.logits, s); });
            const auto *draw = draws(model.logits, shape.piece ? 1 : shape.rows, false);
            if (!g.most_drafts || g.block_drafts) { add(body, {begin, model.capture, draw}); continue; }
            keeps(drafts.hidden, model.hidden);
            const auto *pairs = record("pairs", [&](cudaStream_t s) { return recordPairs(window.window, drafts, PairSource::Model, shape.rows, s); });
            add(body, {begin, model.capture, pairs, draw});
        }
        const std::uint32_t drafting_bodies = serving_step::mostDrafting(g.bodyLimits());
        for (std::uint32_t body = of_model; body < bodies; ++body)
        {
            const std::uint32_t requests = body - of_model + 1u;
            if (requests <= drafting_bodies)
            {
                const Shape shape{static_cast<int>(requests), 1, false};
                names.push_back("serving drafts of " + std::to_string(requests));
                const auto model = captured(Kind::Predictor, shape);
                if (g.block_drafts)
                {
                    if (g.confidence_scheduled)
                    {
                        if (!model.confidence || (window.draft_confidence && window.draft_confidence != model.confidence))
                            throw std::runtime_error(names.back() + ": the block drafter confidence buffer has no fixed device address");
                        window.draft_confidence = model.confidence;
                    }
                    const auto *begin = record("draft input", [&](cudaStream_t s) {
                        return recordBodyInput(window, input, shape.rows, false, nullptr, s);
                    });
                    add(body, {begin, model.capture});
                    continue;
                }
                keeps(drafts.predicted, model.hidden);
                const auto *begin = record("draft input", [&](cudaStream_t s) {
                    const auto status = recordBodyInput(window, input, shape.rows, false, model.logits, s);
                    return status == cudaSuccess ? recordPairs(window.window, drafts, PairSource::Seats, shape.rows, s) : status;
                });
                const auto *draw = model.compact_argmax
                    ? record("compact argmax", [&](cudaStream_t s) { return recordCompactArgmax(model.logits, at<std::int32_t>("sampled"), s); })
                    : draws(model.logits, shape.rows, true);
                add(body, {begin, model.capture, draw});
                continue;
            }
            // Its tokens, positions and pages are still those of the body before it.
            const Shape shape = shapes[requests - drafting_bodies - 1u];
            names.push_back("predictor KV of " + std::to_string(shape.rows) + (shape.piece ? " rows" : shape.width > 1 ? " drafted rows" : " requests"));
            add(body, {captured(Kind::PredictorKV, shape).capture});
        }
        if (exchange)
        {
            // Behind the bodies: rows that the host has staged are copied, and the first output of a whole prompt is drawn from its logits.
            const StagingBinding staged = stagedRows();
            const auto *load = record("load", [&](cudaStream_t s) { return recordLoad(window, staged, input.fed, s); });
            sampler.logits = staged.logits;
            sampler.drafted = nullptr;
            const auto *draw = recordDraw(sampler, 1);
            for (const auto *part : {load, draw})
                loop.push_back({.name = "serving load", .capture = part, .execution = DeviceControlledLoopFragmentExecution::CaseOfDeviceWord,
                    .condition_word_device = body_word, .case_index = static_cast<int>(bodies)});
            loop.push_back({.name = "keep prompt logits", .capture = record("prompt logits", [&](cudaStream_t s) { return recordPromptLogits(window, exchangeAt<float>("prompt_logits"), s); })});
        }
        loop.push_back({.name = "after serving body", .capture = record("after body", [&](cudaStream_t s) { return (g.most_drafts && !g.block_drafts) ? recordAfterBody(window, drafts, s) : recordAfterBody(window, s); })});
        graph = context.createGraphCapture(stream);
        if (!graph || !graph->buildDeviceControlledWhileLoop({.entry = entry, .iteration = loop, .terminal = terminal},
                {.control_rows_device = &window.window->healthy, .control_stride = 2, .request_count = 1, .healthy_index = 0, .complete_index = 1}) ||
            !graph->instantiate())
            throw std::runtime_error("the serving window could not be built as one graph (see the error above)");
    }
};

CUDAServingWindowDevice::CUDAServingWindowDevice(GPUServingGeometry geometry, IWorkerGPUContext &context, std::shared_ptr<PhysicalMemoryAuthority> authority,
    const GPUServingCodecParameters &codec, IServingBodySource &source, GPUServingSeatStates *recurrent, const PeerPushBinding &exchange,
    ServingStorageBoundary storage)
{
    if (auto reason = geometry.refusal(); !reason.empty()) throw std::invalid_argument(reason);
    if (geometry.cpu_experts && storage.boundary) throw std::invalid_argument("a session with CPU experts has no place for a model that reads immutable storage in its bodies");
    if (geometry.most_drafts && !geometry.block_drafts && (!recurrent || !recurrent->hidden())) throw std::invalid_argument("a session with a predictor needs the hidden rows of its seats");
    if (recurrent ? recurrent->seats() < static_cast<int>(geometry.seats) || recurrent->seatBytes() != geometry.state_bytes || recurrent->spans().size() != geometry.state_spans
                  : geometry.state_bytes != 0u)
        throw std::invalid_argument("the recurrent state bank has another size than the session");
    if (geometry.cards > 1u ? !exchange.endpoints || !exchange.abort || exchange.layout.participants != static_cast<int>(geometry.cards) : exchange.endpoints != nullptr)
        throw std::invalid_argument("the exchange between the cards does not fit the session");
    impl_ = std::make_unique<Impl>(std::move(geometry), context, std::move(authority), recurrent);
    impl_->cards = exchange;
    impl_->storage = std::move(storage);
    impl_->allocate(codec);
    const auto free = [&] {
        std::size_t bytes = 0, all = 0;
        return cudaMemGetInfo(&bytes, &all) == cudaSuccess ? bytes : 0u;
    };
    const auto nonGraphMaterialized = [&] {
        std::size_t bytes = 0;
        if (!impl_->authority) return bytes;
        const auto dev = DeviceId::cuda(impl_->ordinal);
        for (const auto &row : impl_->authority->rankAttestation())
            if (row.identity.device == dev && row.owner != PhysicalMemoryOwner::NativeGraphExecutable)
                bytes += row.totalMaterializedNewBytes();
        return bytes;
    };
    const std::size_t before = free(), non_graph_before = nonGraphMaterialized();
    impl_->source = &source;
    if (impl_->g.cpu_experts) impl_->captureHosted(source); else impl_->capture(source);
    const std::size_t after = free(), non_graph_after = nonGraphMaterialized();
    if (after < before)
    {
        const std::size_t delta = before - after;
        const std::size_t non_graph_delta = non_graph_after > non_graph_before ? (non_graph_after - non_graph_before) : 0u;
        impl_->graph_bytes = delta > non_graph_delta ? (delta - non_graph_delta) : 0u;
    }
}
CUDAServingWindowDevice::~CUDAServingWindowDevice() = default;
const GPUServingGeometry &CUDAServingWindowDevice::geometry() const { return impl_->g; }
int CUDAServingWindowDevice::seats() const { return static_cast<int>(impl_->g.seats); }
int CUDAServingWindowDevice::context() const { return static_cast<int>(impl_->g.context); }
std::size_t CUDAServingWindowDevice::graphBytes() const { return impl_->graph_bytes; }
std::size_t CUDAServingWindowDevice::kernels() const
{
    const auto &d = *impl_;
    if (d.graph) return d.graph->computeNodeCount();
    std::size_t most = 0;
    for (const auto &body : d.hosted.bodies) most = std::max(most, body.kernels);
    return most + d.hosted.plan->computeNodeCount();
}

namespace
{
/** @brief The DRY settings of a request. @return False if its breakers do not fit. */
bool dryOf(const ServingBatchRequest &request, serving_penalty::DrySettings &d)
{
    const auto &p = request.sampling;
    d = {.multiplier = p.dry_multiplier, .base = p.dry_base, .allowed = p.dry_allowed_length, .last_n = p.dry_penalty_last_n, .breakers = 0, .end = {}, .token = {}};
    if (!d.enabled()) return true;
    return std::ranges::all_of(p.dry_breaker_tokens, [&](const auto &b) { return serving_penalty::addBreaker(d, b.data(), static_cast<std::uint32_t>(b.size())); });
}
} // namespace

std::string CUDAServingWindowDevice::refuses(const ServingBatchRequest &request) const
{
    if (const auto &rows = request.prompt_rows)
    {
        if (!impl_->g.image_tokens) return "the model takes no images";
        if (!rows->valid() || rows->position_rows.size() > request.prompt.size() || request.prompt_key.size() != request.prompt.size())
            return "the image rows of a request must lie inside its prompt";
        for (const auto &[first, last] : rows->atomic_spans)
        {
            if (last - first > static_cast<int>(impl_->g.most_chunk_rows))
                return "an image of " + std::to_string(last - first) + " tokens does not fit in one prompt chunk of " + std::to_string(impl_->g.most_chunk_rows) + " (--prefill-max-bucket-size)";
            for (int p = first + 1; p < last; ++p)
                if (request.prompt_key[static_cast<std::size_t>(p)] >= 0) return "an image has a token without a row";
        }
    }
    if ((request.record_logit_digests || request.record_logits) && !impl_->g.records_logits)
        return "this session does not record logits; ask the runner for it before it starts";
    serving_penalty::DrySettings dry;
    if (!dryOf(request, dry))
        return "the DRY sequence breakers of a request may have " + std::to_string(serving_penalty::kMaxBreakers) + " sequences with " +
            std::to_string(serving_penalty::kMaxBreakerTokens) + " tokens in total";
    for (const auto token : request.prompt)
        if (token < 0 || static_cast<std::uint32_t>(token) >= impl_->g.vocabulary) return "the prompt has a token outside the vocabulary: " + std::to_string(token);
    return {};
}
bool CUDAServingWindowDevice::usesPromptRows(const ServingBatchRequest &request) const
{
    // Text can contain the tokens of an image as well. Then nothing may replace them.
    const auto &g = impl_->g;
    return g.image_tokens && (request.prompt_rows || std::ranges::any_of(request.prompt, [&](std::int32_t token) {
        return token >= g.image_token && static_cast<std::uint32_t>(token - g.image_token) < g.image_tokens; }));
}
bool CUDAServingWindowDevice::prepareSeat(int seat, const ServingBatchRequest &request, std::span<const std::int32_t> depth, std::string &error)
{
    auto &d = *impl_;
    try
    {
        const auto &p = request.sampling;
        const SeatSampling settings{.seed = p.seed, .temperature = p.temperature, .top_p = p.top_p, .top_k = static_cast<std::uint32_t>(std::max(0, p.top_k)),
            .repetition = p.repetition_penalty, .presence = p.presence_penalty, .frequency = p.frequency_penalty,
            .penalized = p.has_penalties() ? 1u : 0u, .repeats = 0u};
        serving_penalty::DrySettings dry;
        if (!p.seed && !p.is_greedy()) throw std::invalid_argument("a sampled request needs a seed; the session resolves a random one");
        if (!dryOf(request, dry)) throw std::invalid_argument("the DRY sequence breakers of the request do not fit");
        SeatSampling resolved = settings;
        resolved.repeats = dry.enabled();
        std::int32_t *tokens = d.at<std::int32_t>("tokens") + static_cast<std::size_t>(seat) * serving_step::tokenStride(d.g.context);
        d.upload(tokens, request.prompt.data(), request.prompt.size() * sizeof(std::int32_t));
        d.upload(d.at<SeatSampling>("settings") + seat, &resolved, sizeof(resolved));
        if (dry.enabled()) d.upload(d.at<serving_penalty::DrySettings>("dry") + seat, &dry, sizeof(dry));
        if (d.g.most_drafts)
        {
            if (depth.size() != sampling_math::kDeviceGenerationControlCount) throw std::invalid_argument("a request of a session with a predictor needs a depth policy");
            d.upload(d.at<std::int32_t>("depth_policies") + static_cast<std::size_t>(seat) * depth.size(), depth.data(), depth.size_bytes());
        }
        const auto *known_as = &request.prompt;
        std::vector<std::int32_t> prompt_keys;
        if (d.g.image_tokens)
        {
            prompt_keys = request.prefixKey();
            // See serving_step::promptKey().
            for (auto &key : prompt_keys) if (key < 0) key &= ~1;
            if (request.prompt_rows)
                for (const auto &[first, last] : request.prompt_rows->atomic_spans)
                    for (int p = first + 1; p < last; ++p) prompt_keys[static_cast<std::size_t>(p)] |= 1;
            d.upload(d.at<std::int32_t>("prompt_keys") + static_cast<std::size_t>(seat) * d.g.context, prompt_keys.data(), prompt_keys.size() * sizeof(std::int32_t));
            known_as = &prompt_keys;
            if (usesPromptRows(request) && !d.source->admitPromptRows(request.prompt_rows, d.stream, error)) return false;
        }
        if (d.g.buckets())
        {
            // The device compares tokens; the keys only tell it where to look.
            std::vector<std::uint64_t> keys(request.prompt.size() / d.g.page_rows);
            std::uint64_t key = 0u;
            for (std::size_t page = 0; page < keys.size(); ++page) keys[page] = key = rules::pageKey(key, &(*known_as)[page * d.g.page_rows], d.g.page_rows);
            if (!keys.empty()) d.upload(d.at<std::uint64_t>("page_keys") + static_cast<std::size_t>(seat) * d.g.pagesPerRequest(), keys.data(), keys.size() * sizeof(std::uint64_t));
        }
        const int known = static_cast<int>(request.prompt.size());
        if (resolved.penalized)
            check(resetSeatPenalties(d.window, d.at<std::int32_t>("history"), tokens, static_cast<int>(d.g.vocabulary), seat, known, known, static_cast<cudaStream_t>(d.stream)),
                "penalties of a new request");
        if (d.recurrent && !d.recurrent->resetSeat(seat, d.stream)) throw std::runtime_error("the recurrent state of a seat could not be cleared");
        return true;
    }
    catch (const std::exception &e)
    {
        error = e.what();
        return false;
    }
}
bool CUDAServingWindowDevice::writeTokens(int seat, std::uint32_t first, std::span<const std::int32_t> tokens, std::string &error)
{
    auto &d = *impl_;
    try
    {
        d.upload(d.at<std::int32_t>("tokens") + static_cast<std::size_t>(seat) * serving_step::tokenStride(d.g.context) + first, tokens.data(), tokens.size_bytes());
        return true;
    }
    catch (const std::exception &e)
    {
        error = e.what();
        return false;
    }
}
ServingPageBuffer &CUDAServingWindowDevice::staging() { return impl_->upward; }
bool CUDAServingWindowDevice::stage(std::uint32_t rows, bool image, bool logits, std::string &error)
{
    auto &d = *impl_;
    const auto &from = d.upward;
    const std::size_t pages = (rows + d.g.page_rows - 1u) / d.g.page_rows;
    if (!rows || pages > from.capacity() || (image && from.image.empty())) { error = "more rows than the staging memory of the GPU holds"; return false; }
    const auto put = [&](const char *name, const void *bytes, std::size_t size) {
        return d.backend->hostToDeviceOnStream(d.exchangeAt<std::uint8_t>(name), bytes, size, d.ordinal, d.stream);
    };
    if (put("staged_pages", from.pages.data(), pages * from.page_bytes) && (!image || put("staged_image", from.image.data(), from.image.size())) &&
        (!logits || put("staged_logits", from.logits.data(), from.logits.size_bytes()))) return true;
    error = "staged rows could not be copied to the GPU";
    return false;
}
const ServingPageBuffer *CUDAServingWindowDevice::collect(int seat, std::uint32_t first_page, std::uint32_t rows, ServingStateSource state, bool logits, std::string &error)
{
    auto &d = *impl_;
    try
    {
        auto &to = d.downward;
        const auto stream = static_cast<cudaStream_t>(d.stream);
        const std::size_t pages = (rows + d.g.page_rows - 1u) / d.g.page_rows;
        if (pages > to.capacity() || (state != ServingStateSource::None && to.image.empty()))
            throw std::invalid_argument("rows of a request cannot be collected at once");
        // Without room for saved states there is none for this request, which is what zero image tokens say.
        if (state == ServingStateSource::Checkpoint && !d.images) state = ServingStateSource::None;
        const auto get = [&](void *bytes, const void *from, std::size_t size) {
            if (!d.backend->deviceToHostOnStream(bytes, from, size, d.ordinal, d.stream)) throw std::runtime_error("rows of a request could not be copied from the GPU");
        };
        auto *image = d.g.state_bytes ? d.exchangeAt<std::uint8_t>("collected_image") : nullptr;
        if (rows)
        {
            check(collectRows(d.window, seat, first_page, rows, d.g.page_rows, d.exchangeAt<std::uint8_t>("collected_pages"), stream), "collecting pages");
            get(to.pages.data(), d.exchangeAt<std::uint8_t>("collected_pages"), pages * to.page_bytes);
        }
        if (state == ServingStateSource::Seat) check(collectState(d.window, seat, image, stream), "collecting a recurrent state");
        else if (state == ServingStateSource::Checkpoint)
        {
            check(collectCheckpoint(d.window, seat, image, d.exchangeAt<std::uint32_t>("collected_tokens"), stream), "collecting a saved state");
            get(d.report, d.exchangeAt<std::uint32_t>("collected_tokens"), sizeof(std::uint32_t));
        }
        if (state != ServingStateSource::None) get(to.image.data(), image, to.image.size());
        if (logits) get(to.logits.data(), d.exchangeAt<float>("prompt_logits") + static_cast<std::size_t>(seat) * d.g.vocabulary, to.logits.size_bytes());
        d.finishWindow();
        to.image_tokens = 0u;
        if (state == ServingStateSource::Checkpoint) std::memcpy(&to.image_tokens, d.report, sizeof(std::uint32_t));
        return &to;
    }
    catch (const std::exception &e)
    {
        error = e.what();
        return nullptr;
    }
}
bool CUDAServingWindowDevice::run(std::span<const Command> commands, std::uint32_t steps, ServingWindowResult &result, std::string &error)
{
    return begin(commands, steps, error) && launch(error) && finish(result, error);
}
bool CUDAServingWindowDevice::begin(std::span<const Command> commands, std::uint32_t steps, std::string &error)
{
    auto &d = *impl_;
    try
    {
        if (steps > d.g.most_steps || commands.size() > GPUServingGeometry::kCommandsPerSeat * d.g.seats) throw std::invalid_argument("a serving window with more steps or commands than it was built for");
        auto *commands_at = d.at<Command>("commands");
        if (!commands.empty()) d.upload(commands_at, commands.data(), commands.size_bytes());
        const WindowOrder order{steps, static_cast<std::uint32_t>(commands.size()), 0u, 0u, commands_at};
        d.upload(d.window.order, &order, sizeof(order));
        return true;
    }
    catch (const std::exception &e)
    {
        error = e.what();
        return false;
    }
}
bool CUDAServingWindowDevice::launch(std::string &error)
{
    auto &d = *impl_;
    try
    {
        if (d.storage.boundary) d.storage.boundary->beginAdmission(++d.storage_epoch, d.stream);
        d.started = std::chrono::steady_clock::now();
        if (d.g.cpu_experts)
        {
            if (!d.hosted.open->launch() || !d.planTurn()) throw std::runtime_error("the serving window did not start");
            return true;
        }
        if (!d.graph->launch()) throw std::runtime_error("the serving window did not start");
        // The one thing the host reads: a small report, after everything the window did.
        if (!d.backend->deviceToHostOnStream(d.report, d.reporting.report, d.report_bytes, d.ordinal, d.stream)) throw std::runtime_error("the report of the serving window could not be read");
        return true;
    }
    catch (const std::exception &e)
    {
        if (d.storage.boundary && d.storage.boundary->hasActiveInterval())
        {
            try
            {
                d.storage.boundary->recordTerminalClose(d.stream);
                d.finishWindow();
                d.awaitAndPublishStorageTerminal();
            }
            catch (...) {}
        }
        error = e.what();
        return false;
    }
}
ServingTurn CUDAServingWindowDevice::planned() const { return *impl_->hosted.planned; }
bool CUDAServingWindowDevice::needsHost(const ServingTurn &turn) const { return turn.body < impl_->hosted.bodies.size() && impl_->hosted.bodies[turn.body].model; }
std::uint32_t CUDAServingWindowDevice::decodeRows(const ServingTurn &turn) const
{
    const auto &body = impl_->hosted.bodies.at(turn.body);
    return body.piece ? 0u : static_cast<std::uint32_t>(body.rows);
}
bool CUDAServingWindowDevice::runTurn(const ServingTurn &turn, std::string &error)
{
    auto &d = *impl_;
    try
    {
        if (!turn.runs() || turn.body >= d.hosted.bodies.size()) throw std::logic_error("the device planned a body that this window does not have");
        const auto &body = d.hosted.bodies[turn.body];
        const auto behind = [&] { return body.behind->launch() && d.planTurn(); };
        if (!body.before->launch()) throw std::runtime_error("the rows of a serving body could not be prepared");
        if (body.model)
            return d.source->launchHostedBody({.body = *body.model, .piece = body.piece, .requests = body.requests, .rows = body.rows, .stream = d.stream, .behind = behind}, error);
        if (!behind()) throw std::runtime_error("the work behind a serving body did not start");
        return true;
    }
    catch (const std::exception &e)
    {
        error = e.what();
        return false;
    }
}
bool CUDAServingWindowDevice::close(std::string &error)
{
    auto &d = *impl_;
    if (d.hosted.close->launch() && d.backend->deviceToHostOnStream(d.report, d.reporting.report, d.report_bytes, d.ordinal, d.stream)) return true;
    error = "the report of the serving window could not be read";
    return false;
}
bool CUDAServingWindowDevice::ended() { return cudaStreamQuery(static_cast<cudaStream_t>(impl_->stream)) != cudaErrorNotReady; }
bool CUDAServingWindowDevice::finish(ServingWindowResult &result, std::string &error, ServingGroupReport *group)
{
    auto &d = *impl_;
    try
    {
        d.finishWindow();
        d.awaitAndPublishStorageTerminal();
        const auto started = d.started;
        const auto ended = std::chrono::steady_clock::now();
        WindowReport report;
        std::memcpy(&report, d.report, sizeof(report));
        if (group) *group = {report.stop, report.failed, report.fingerprint};
        if (report.refused) throw std::runtime_error("the page bookkeeping of a serving window is wrong: " + std::to_string(report.refused) + " operations were refused");
        if (!report.healthy && group) throw std::runtime_error("the window ended early");
        if (!report.healthy) throw std::runtime_error("the GPU could not size the launches of a serving window");
        result.late = report.late;
        result.seats.assign(report.seat, report.seat + d.g.seats);
        result.outputs.clear();
        const auto *outputs = reinterpret_cast<const std::int32_t *>(d.report + sizeof(WindowReport));
        for (std::uint32_t seat = 0; seat < d.g.seats; ++seat)
        {
            if (report.count[seat] > d.reporting.most_outputs) throw std::runtime_error("a window produced more outputs than its report can hold");
            const auto *from = outputs + seat * d.reporting.most_outputs;
            result.outputs.emplace_back(from, from + report.count[seat]);
        }
        result.logits.assign(d.g.seats, {});
        if (d.g.records_logits)
            for (std::uint32_t seat = 0; seat < d.g.seats; ++seat)
            {
                const auto kept = d.logits();
                auto &to = result.logits[seat];
                to.resize(std::size_t(report.count[seat]) * kept.vocabulary);
                for (std::uint32_t i = 0; i < report.count[seat]; ++i)
                {
                    const std::uint32_t output = report.seat[seat].outputs() - report.count[seat] + i;
                    if (!d.backend->deviceToHostOnStream(&to[std::size_t(i) * kept.vocabulary], kept.values + (std::size_t(seat) * kept.places + output % kept.places) * kept.vocabulary,
                            kept.vocabulary * sizeof(float), d.ordinal, d.stream))
                        throw std::runtime_error("the recorded logits could not be read");
                }
            }
        if (d.g.records_logits) d.finishWindow();
        // Cards of a group run the same window, so the first one counts it.
        if (d.g.cards > 1u && d.cards.rank) return true;
        const auto since = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
        const auto produced = std::accumulate(report.count, report.count + d.g.seats, 0u);
        PerfStatsCollector::addCounter("serving_window", "launches", 1.0, "decode");
        PerfStatsCollector::addCounter("serving_window", "outputs", produced, "decode");
        PerfStatsCollector::addCounter("serving_window", "gpu_ms", since(started, ended), "decode");
        PerfStatsCollector::addCounter("serving_window", "between_ms", d.last_end ? since(*d.last_end, started) : 0.0, "decode");
        LOG_DEBUG("[ServingWindow] " << produced << " outputs in " << since(started, ended) << " ms, " << (d.last_end ? since(*d.last_end, started) : 0.0) << " ms after the last window");
        d.last_end = ended;
        return true;
    }
    catch (const std::exception &e)
    {
        error = e.what();
        return false;
    }
}
std::uint64_t CUDAServingWindowDevice::arithmeticIdentity() const
{
    const auto &hardware = cudaHardwareMetadata().at(impl_->ordinal);
    const std::int32_t words[]{1 /* CUDA */, hardware.sm_major, hardware.sm_minor, hardware.sm_count,
        static_cast<std::int32_t>(impl_->g.most_chunk_rows), static_cast<std::int32_t>(impl_->g.page_rows)};
    return serving_pages::pageKey(0u, words, static_cast<std::uint32_t>(std::size(words)));
}
bool CUDAServingWindowDevice::reusesPrefixes() const { return impl_->g.buckets() != 0u; }
int CUDAServingWindowDevice::pageTokens() const { return static_cast<int>(impl_->g.page_rows); }
int CUDAServingWindowDevice::mostDrafts() const { return static_cast<int>(impl_->g.most_drafts); }
std::uint32_t CUDAServingWindowDevice::freeFrames() const
{
    auto &d = *impl_;
    serving_step::State state{};
    if (!d.backend->deviceToHostOnStream(&state, d.state_at, sizeof(state), d.ordinal, d.stream)) throw std::runtime_error("the state of the serving session could not be read");
    d.finishWindow();
    return state.pages.free_count + state.pages.idle;
}

bool CUDAServingWindowDevice::launchCalibration(std::string &error)
{
    auto &d = *impl_;
    try
    {
        check(cudaSetDevice(d.ordinal), "selecting device for calibration launch");
        if (!d.cal_start) check(cudaEventCreate(&d.cal_start), "creating calibration start event");
        if (!d.cal_stop) check(cudaEventCreate(&d.cal_stop), "creating calibration stop event");
        if (d.storage.boundary) d.storage.boundary->beginAdmission(++d.storage_epoch, d.stream);
        const auto cu_stream = static_cast<cudaStream_t>(d.stream);
        check(cudaEventRecord(d.cal_start, cu_stream), "recording calibration start event");
        if (!d.graph->launch()) throw std::runtime_error("the calibration serving window did not start");
        check(cudaEventRecord(d.cal_stop, cu_stream), "recording calibration stop event");
        if (!d.backend->deviceToHostOnStream(d.report, d.reporting.report, sizeof(WindowReport), d.ordinal, d.stream))
            throw std::runtime_error("the calibration window report could not be read");
        return true;
    }
    catch (const std::exception &e)
    {
        if (d.storage.boundary && d.storage.boundary->hasActiveInterval())
        {
            try
            {
                d.storage.boundary->recordTerminalClose(d.stream);
                d.finishWindow();
                d.awaitStorageTerminalQuiet();
            }
            catch (...) {}
        }
        error = e.what();
        return false;
    }
}

bool CUDAServingWindowDevice::finishCalibration(double &elapsed_us, std::string &error, ServingGroupReport *group)
{
    auto &d = *impl_;
    try
    {
        check(cudaSetDevice(d.ordinal), "selecting device for calibration finish");
        d.finishWindow();
        d.awaitStorageTerminalQuiet();
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, d.cal_start, d.cal_stop), "reading calibration GPU elapsed time");
        elapsed_us = static_cast<double>(ms) * 1000.0;
        WindowReport report;
        std::memcpy(&report, d.report, sizeof(report));
        if (group) *group = {report.stop, report.failed, report.fingerprint};
        if (report.refused) throw std::runtime_error("calibration window page bookkeeping refused " + std::to_string(report.refused) + " ops");
        if (report.late) throw std::runtime_error("calibration window rejected " + std::to_string(report.late) + " commands");
        if (!report.healthy) throw std::runtime_error("calibration window ended unhealthy");
        return true;
    }
    catch (const std::exception &e)
    {
        error = e.what();
        return false;
    }
}

bool CUDAServingWindowDevice::runCalibrationWindow(std::span<const Command> commands, std::uint32_t steps, double &elapsed_us, std::string &error)
{
    return begin(commands, steps, error) && launchCalibration(error) && finishCalibration(elapsed_us, error);
}

void CUDAServingWindowDevice::setStepCostLedger(const serving_cost::StepCostLedger &ledger)
{
    auto &d = *impl_;
    d.g.cost_target_base_us = ledger.target_base_us;
    d.g.cost_target_row_us = ledger.target_row_us;
    d.g.cost_draft_start_us = ledger.draft_start_us;
    d.g.cost_draft_per_us = ledger.draft_per_us;
    d.g.cost_target_knee_rows = ledger.target_knee_rows;
    d.g.cost_target_row_hi_us = ledger.target_row_hi_us;
    const std::uint32_t costs[6]{
        ledger.target_base_us, ledger.target_row_us, ledger.draft_start_us, ledger.draft_per_us,
        ledger.target_knee_rows, ledger.target_row_hi_us};
    static_assert(offsetof(serving_step::State, cost_target_row_us) == offsetof(serving_step::State, cost_target_base_us) + 4u);
    static_assert(offsetof(serving_step::State, cost_draft_start_us) == offsetof(serving_step::State, cost_target_base_us) + 8u);
    static_assert(offsetof(serving_step::State, cost_draft_per_us) == offsetof(serving_step::State, cost_target_base_us) + 12u);
    static_assert(offsetof(serving_step::State, cost_target_knee_rows) == offsetof(serving_step::State, cost_target_base_us) + 16u);
    static_assert(offsetof(serving_step::State, cost_target_row_hi_us) == offsetof(serving_step::State, cost_target_base_us) + 20u);
    d.upload(reinterpret_cast<std::uint8_t *>(d.state_at) + offsetof(serving_step::State, cost_target_base_us), costs, sizeof(costs));
    d.finishWindow();
}

void CUDAServingWindowDevice::resetAfterCalibration()
{
    impl_->resetMutableState();
}

serving_cost::StepCostLedger CUDAServingWindowDevice::calibrateStepCostLedger()
{
    return serving_cost::calibrateServingWindow(*this, impl_->g);
}
} // namespace llaminar2
