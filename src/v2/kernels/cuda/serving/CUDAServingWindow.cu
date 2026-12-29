/**
 * @file CUDAServingWindow.cu
 * @brief The control kernels of a captured serving window.
 */
#include "kernels/cuda/serving/CUDAServingWindow.h"

#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/SamplingMath.h"

#include <cstdio>
#include <initializer_list>
#include <vector>

namespace llaminar2::cuda::serving
{
namespace
{
constexpr int kCopyLanes = 256, kRepeatLanes = 256;

__global__ void openWindowKernel(WindowBinding b)
{
    WindowOrder &order = *b.order;
    order.late = 0u;
    for (std::uint32_t i = 0; i < order.commands; ++i) order.late += !serving_step::apply(*b.state, order.command[i]);
    serving_step::openWindow(*b.window, order.steps);
    if (b.group.words) serving_group::open(*b.group.words);
}

/** Bytes of recurrent state that one block copies. */
constexpr std::uint32_t kStateBytes = 65536;
__host__ __device__ std::uint32_t stateBlocks(const WindowBinding &b) { return static_cast<std::uint32_t>((b.states.image_bytes + kStateBytes - 1u) / kStateBytes); }
/** @brief Run a launch with @p blocks blocks, or not at all. */
__device__ cudaError_t sizeLaunch(cudaGraphDeviceNode_t node, dim3 blocks, bool runs)
{
    const cudaError_t status = cudaGraphKernelNodeSetEnabled(node, runs);
    return status == cudaSuccess && runs ? cudaGraphKernelNodeSetGridDim(node, blocks) : status;
}

/** @brief A launch could not be sized. A window alone ends at once; a card in a group says so in its next digest. */
__device__ void failWindow(const WindowBinding &b)
{
    if (b.group.words) b.group.words->failed |= serving_group::Failure::kLaunchSize;
    else b.window->healthy = 0;
}

__device__ unsigned long long g_profTurnStart = 0ull;
__device__ unsigned g_profTurnBody = 0u, g_profTurnRows = 0u, g_profTurnDraft = 0u, g_profTurnVal = 0u, g_profCount[64] = {};
__device__ unsigned long long g_profNs[64] = {};
__device__ unsigned g_profMeta[64][3] = {};
__device__ __forceinline__ unsigned long long readGlobalTimerNs()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void profBeginTurn(const serving_step::Window &w)
{
    g_profTurnStart = readGlobalTimerNs();
    g_profTurnBody = w.body;
    g_profTurnRows = w.rows;
    g_profTurnDraft = w.drafting ? 1u : 0u;
    g_profTurnVal = w.turn;
}
__device__ __forceinline__ void profEndTurn(bool card0)
{
    const unsigned long long dt = readGlobalTimerNs() - g_profTurnStart;
    const unsigned b = g_profTurnBody < 64u ? g_profTurnBody : 63u;
    g_profCount[b] += 1u;
    g_profNs[b] += dt;
    g_profMeta[b][0] = g_profTurnRows;
    g_profMeta[b][1] = g_profTurnDraft;
    g_profMeta[b][2] = g_profTurnVal;
    if (card0 && (g_profCount[b] == 64u || (g_profTurnDraft && g_profCount[b] == 256u)))
    {
        printf("[SERVING_PROF] body=%u rows=%u draft=%u turn=%u cnt=%u avg_us=%.1f\n",
               b, g_profMeta[b][0], g_profMeta[b][1], g_profMeta[b][2], g_profCount[b],
               static_cast<double>(g_profNs[b]) / (1000.0 * static_cast<double>(g_profCount[b])));
    }
}

__device__ unsigned long long g_stagePrevT = 0ull;
__device__ int g_stagePrevTag = -1;
__device__ unsigned long long g_stageNs[33][8] = {};
__device__ unsigned long long g_stageCnt[33][8] = {};
__global__ void stageProfStampKernel(int tag, int rows)
{
    const unsigned long long now = readGlobalTimerNs();
    const int prev = g_stagePrevTag;
    const unsigned long long dt = now - g_stagePrevT;
    const int r = (rows >= 0 && rows <= 32) ? rows : 0;
    if (prev == 0 && tag == 1) { g_stageNs[r][0] += dt; g_stageCnt[r][0] += 1ull; }       // Pre-Attention
    else if (prev == 1 && tag == 2) { g_stageNs[r][1] += dt; g_stageCnt[r][1] += 1ull; }  // Attn AllReduce
    else if (prev == 2 && tag == 3) { g_stageNs[r][2] += dt; g_stageCnt[r][2] += 1ull; }  // Post-Attention
    else if (prev == 3 && tag == 0) { g_stageNs[r][3] += dt; g_stageCnt[r][3] += 1ull; }  // FFN AllReduce
    else if (prev == 3 && tag == 4) { g_stageNs[r][4] += dt; g_stageCnt[r][4] += 1ull; }  // Last FFN AR + HeadNorm
    else if (prev == 4 && tag == 5) { g_stageNs[r][5] += dt; g_stageCnt[r][5] += 1ull; }  // LM Head
    else if (prev == 5 && tag == 6) { g_stageNs[r][6] += dt; g_stageCnt[r][6] += 1ull; }  // AllGather + Sampler
    g_stagePrevT = now;
    g_stagePrevTag = tag;
}

/** @brief Plan. A saved state is copied to a seat in the turn that opens its step. */
__global__ void nextBodyKernel(WindowBinding b) { serving_step::next(*b.state, *b.window); profBeginTurn(*b.window); }
__global__ void nextBodyWithStateKernel(cudaGraphDeviceNode_t restore, WindowBinding b)
{
    const bool opens = !b.window->in_step;
    serving_step::next(*b.state, *b.window);
    profBeginTurn(*b.window);
    // A copy that cannot be sized must not run with an old size: the window ends as failed.
    if (sizeLaunch(restore, dim3(stateBlocks(b)), opens && b.window->in_step && b.window->step.restore) == cudaSuccess) return;
    b.window->healthy = 0;
    b.window->body = serving_step::caseCount(*b.state);
}

/** @brief The same for a card in a group: plan and say what is planned. The exchange of the digests follows. */
__global__ void proposeBodyKernel(WindowBinding b) { serving_group::propose(*b.state, *b.window, b.group); }
/** @brief Behind that exchange. If a copy cannot be sized the body still runs, because it runs on the other cards. */
__global__ void agreeBodyKernel(WindowBinding b) { (void)serving_group::agree(*b.state, *b.window, b.group); profBeginTurn(*b.window); }
__global__ void agreeBodyWithStateKernel(cudaGraphDeviceNode_t restore, WindowBinding b)
{
    const bool runs = serving_group::agree(*b.state, *b.window, b.group);
    profBeginTurn(*b.window);
    if (sizeLaunch(restore, dim3(stateBlocks(b)), runs && b.group.words->opens && b.window->step.restore) != cudaSuccess) failWindow(b);
}

/** @brief Copy the recurrent state of a seat into an image, or from one. A block has its range of the image. */
__device__ void copyState(const serving_window::StateBinding &states, std::uint32_t seat, std::uint8_t *image, bool saves)
{
    const std::uint64_t first = static_cast<std::uint64_t>(blockIdx.x) * kStateBytes, end = first + kStateBytes;
    for (std::uint32_t i = 0; i < states.span_count; ++i)
    {
        const StateSpan span = states.spans[i];
        const std::uint64_t from = span.offset > first ? span.offset : first, to = span.offset + span.bytes < end ? span.offset + span.bytes : end;
        std::uint8_t *state = span.bank + seat * span.bytes;
        for (std::uint64_t at = from + 4u * threadIdx.x; at < to; at += 4u * blockDim.x)
        {
            auto *seat_word = reinterpret_cast<std::uint32_t *>(state + (at - span.offset)), *image_word = reinterpret_cast<std::uint32_t *>(image + at);
            if (saves) *image_word = *seat_word; else *seat_word = *image_word;
        }
    }
}
/** @brief The prompt's seat gets a saved image before its first piece, or gives one after its last. */
__global__ void copyStateKernel(WindowBinding b, bool saves)
{
    const serving_step::Step &step = b.window->step;
    copyState(b.states, step.prompt.seat, b.states.images + ((saves ? step.save : step.restore) - 1u) * b.states.image_bytes, saves);
}
__global__ void loadStateKernel(WindowBinding b, StagingBinding staging) { copyState(b.states, b.window->seat[0], staging.image, false); }
__global__ void collectStateKernel(WindowBinding b, std::uint32_t seat, std::uint8_t *image) { copyState(b.states, seat, image, true); }

/** @brief One section of one page: its lead and the first @p rows rows. */
__device__ void copySection(std::uint8_t *to, const std::uint8_t *from, const CopiedSection &section, std::uint32_t rows)
{
    const std::uint64_t bytes = section.lead_bytes + static_cast<std::uint64_t>(rows / section.row_tokens) * section.row_bytes;
    const std::uint64_t whole = bytes / 16u;
    for (std::uint64_t i = threadIdx.x; i < whole; i += kCopyLanes)
        reinterpret_cast<uint4 *>(to)[i] = reinterpret_cast<const uint4 *>(from)[i];
    for (std::uint64_t i = whole * 16u + threadIdx.x; i < bytes; i += kCopyLanes) to[i] = from[i];
}
/** @return The frame of a page of a seat. */
__device__ std::uint8_t *pageAt(const WindowBinding &b, std::uint32_t seat, std::uint32_t page)
{
    return b.frames + serving_pages::entryOf(b.state->pages, seat, page).index() * b.frame_bytes;
}
/** @brief One block copies one section of one staged page into the frame that its request got for it. */
__global__ void loadPagesKernel(WindowBinding b, StagingBinding staging)
{
    const serving_step::Window &w = *b.window;
    const std::uint32_t page_rows = b.state->pages.page_rows, left = w.rows - blockIdx.x * page_rows;
    const CopiedSection section = b.sections[blockIdx.y];
    copySection(pageAt(b, w.seat[0], w.position[0] / page_rows + blockIdx.x) + section.offset, staging.pages + blockIdx.x * b.frame_bytes + section.offset, section,
        left < page_rows ? left : page_rows);
}
/** @brief The other way: @p rows rows of a request from the start of a page on. */
__global__ void collectPagesKernel(WindowBinding b, std::uint32_t seat, std::uint32_t first_page, std::uint32_t rows, std::uint8_t *pages)
{
    const std::uint32_t page_rows = b.state->pages.page_rows, left = rows - blockIdx.x * page_rows;
    const CopiedSection section = b.sections[blockIdx.y];
    copySection(pages + blockIdx.x * b.frame_bytes + section.offset, pageAt(b, seat, first_page + blockIdx.x) + section.offset, section, left < page_rows ? left : page_rows);
}
/** @brief Size the copies of a loading step: its pages, and the state only behind its last row. */
__device__ void prepareLoad(cudaGraphDeviceNode_t pages, const cudaGraphDeviceNode_t *image, WindowBinding &b, std::uint32_t *fed, const float *logits)
{
    const serving_step::Window &w = *b.window;
    const std::uint32_t end = w.position[0] + w.rows, page_rows = b.state->pages.page_rows;
    fed[0] = end;
    b.window->logits = logits;
    cudaError_t status = sizeLaunch(pages, dim3((w.rows + page_rows - 1u) / page_rows, b.section_count), w.rows != 0u);
    if (status == cudaSuccess && image) status = sizeLaunch(*image, dim3(stateBlocks(b)), serving_step::loadEnds(*b.state, w.seat[0], end));
    if (status != cudaSuccess) failWindow(b);
}
__global__ void prepareLoadKernel(cudaGraphDeviceNode_t pages, WindowBinding b, std::uint32_t *fed, const float *logits) { prepareLoad(pages, nullptr, b, fed, logits); }
__global__ void prepareLoadWithStateKernel(cudaGraphDeviceNode_t pages, cudaGraphDeviceNode_t image, WindowBinding b, std::uint32_t *fed, const float *logits)
{
    prepareLoad(pages, &image, b, fed, logits);
}
constexpr std::uint32_t kLogitsOfBlock = 4096;
/** @brief The logits behind a prompt go to its seat, from where the host can store them. */
__global__ void sizePromptLogitsKernel(cudaGraphDeviceNode_t copy, WindowBinding b)
{
    if (sizeLaunch(copy, dim3((b.state->vocabulary + kLogitsOfBlock - 1u) / kLogitsOfBlock), b.window->healthy && serving_step::endsPrompt(*b.window)) != cudaSuccess) failWindow(b);
}
__global__ void keepPromptLogitsKernel(WindowBinding b, float *of_seats)
{
    const std::uint32_t vocabulary = b.state->vocabulary;
    float *to = of_seats + static_cast<std::uint64_t>(b.window->seat[0]) * vocabulary;
    for (std::uint32_t i = blockIdx.x * kLogitsOfBlock + threadIdx.x; i < vocabulary && i < (blockIdx.x + 1u) * kLogitsOfBlock; i += blockDim.x) to[i] = b.window->logits[i];
}
/** @brief The recurrent state saved behind the last kept page of a request, and behind how many tokens that is; none if the slot has gone to another. */
__global__ void collectCheckpointKernel(WindowBinding b, std::uint32_t seat, std::uint8_t *image, std::uint32_t *tokens)
{
    const serving_step::Seat &request = b.state->seats[seat];
    const std::uint32_t slot = request.kept_entry ? b.state->prefixes.page[request.kept_entry - 1u].checkpoint : 0u;
    if (blockIdx.x == 0 && threadIdx.x == 0) *tokens = slot ? request.kept_pages * b.state->pages.page_rows : 0u;
    if (!slot) return;
    const std::uint64_t first = static_cast<std::uint64_t>(blockIdx.x) * kStateBytes, end = first + kStateBytes < b.states.image_bytes ? first + kStateBytes : b.states.image_bytes;
    const std::uint8_t *from = b.states.images + (slot - 1u) * b.states.image_bytes;
    for (std::uint64_t at = first + 4u * threadIdx.x; at < end; at += 4u * blockDim.x) *reinterpret_cast<std::uint32_t *>(image + at) = *reinterpret_cast<const std::uint32_t *>(from + at);
}

/** @brief One lane for each row; the lane of row zero writes what belongs to the body as a whole. */
__global__ void bodyInputKernel(WindowBinding b, BodyInput in, int rows, bool piece, const float *logits)
{
    serving_step::State &state = *b.state;
    serving_step::Window &window = *b.window;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (piece)
    {
        // A body that counts its rows can be larger than the piece.
        const int live = static_cast<int>(window.rows);
        if (live <= 0 || live > rows) __trap();
        rows = live;
    }
    if (row < rows)
    {
        const std::uint32_t seat = window.seat[piece ? 0 : row], position = window.position[piece ? 0 : row] + (piece ? row : 0);
        in.tokens[row] = serving_step::tokenAt(state, seat, position);
        in.positions[row] = static_cast<std::int32_t>(position);
        if (!piece) in.fed[row] = position + 1u;
        if (!piece && in.drafted)
        {
            // Drafts stand behind the known tokens of their request.
            const std::uint32_t known = state.seats[seat].tokens;
            for (std::uint32_t i = 0; i < serving_step::kMaxDrafts; ++i)
                in.drafted[row * serving_step::kMaxDrafts + i] = known + i <= position ? serving_step::tokenAt(state, seat, known + i) : -1;
        }
    }
    if (row) return;
    window.logits = logits;
    if (piece)
    {
        in.fed[0] = window.position[0] + rows;
        *in.piece = {{window.seat[0], window.position[0]}, rows};
        return;
    }
    in.decode->rows = rows;
    for (int i = 0; i < rows; ++i) in.decode->row[i] = {window.seat[i], window.position[i]};
    paged_attention::planDecodeWork(*in.decode);
}

/** @brief Commit the outputs, then size the search for repetitions to the requests that got one, and the kernel that keeps what counts to those that ran. */
__device__ void afterBody(cudaGraphDeviceNode_t repeats, const cudaGraphDeviceNode_t *save, WindowBinding &b, const cudaGraphDeviceNode_t *settle = nullptr, const DraftBinding *drafts = nullptr)
{
    if (b.group.words && !serving_group::counts(*b.window, b.group))
    {
        // Nothing of this turn may count, and nothing follows it.
        bool off = sizeLaunch(repeats, dim3(1), false) == cudaSuccess;
        if (save) off &= sizeLaunch(*save, dim3(1), false) == cudaSuccess;
        if (settle) off &= sizeLaunch(*settle, dim3(1), false) == cudaSuccess;
        if (!off) failWindow(b);
        return;
    }
    const bool ran = b.window->in_step;
    profEndTurn(true);
    if (g_stagePrevTag == 5)
    {
        const unsigned long long now = readGlobalTimerNs();
        const int r = (g_profTurnRows <= 32u) ? static_cast<int>(g_profTurnRows) : 0;
        g_stageNs[r][6] += now - g_stagePrevT;
        g_stageCnt[r][6] += 1ull;
        g_stagePrevTag = 6;
    }
    serving_step::after(*b.state, *b.window, b.sampled);
    cudaError_t status = sizeLaunch(repeats, dim3(b.window->repeats), b.window->repeats != 0u);
    if (status == cudaSuccess && save) status = sizeLaunch(*save, dim3(stateBlocks(b)), ran && !b.window->in_step && b.window->step.save);
    if (status == cudaSuccess && settle) status = sizeLaunch(*settle, dim3(settleBlocks(*b.window, *drafts), b.window->settled), b.window->settled != 0u);
    if (status != cudaSuccess) failWindow(b);
}
__global__ void afterBodyKernel(cudaGraphDeviceNode_t repeats, WindowBinding b) { afterBody(repeats, nullptr, b); }
__global__ void afterBodyWithStateKernel(cudaGraphDeviceNode_t repeats, cudaGraphDeviceNode_t save, WindowBinding b) { afterBody(repeats, &save, b); }
__global__ void afterBodyWithDraftsAloneKernel(cudaGraphDeviceNode_t repeats, cudaGraphDeviceNode_t settle, WindowBinding b, DraftBinding d) { afterBody(repeats, nullptr, b, &settle, &d); }
__global__ void afterBodyWithDraftsKernel(cudaGraphDeviceNode_t repeats, cudaGraphDeviceNode_t save, cudaGraphDeviceNode_t settle, WindowBinding b, DraftBinding d)
{
    afterBody(repeats, &save, b, &settle, &d);
}

/** @brief Smallest value among the lanes of the block. */
__device__ __forceinline__ std::uint32_t blockLeast(std::uint32_t mine, std::uint32_t (&shared)[kRepeatLanes / 32])
{
    for (int mask = 16; mask; mask /= 2)
    {
        const std::uint32_t other = __shfl_xor_sync(0xffffffffu, mine, mask);
        if (other < mine) mine = other;
    }
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = mine;
    __syncthreads();
    for (int w = 0; w < kRepeatLanes / 32; ++w) if (shared[w] < mine) mine = shared[w];
    __syncthreads();
    return mine;
}
/** @brief One block finds the DRY penalties of one request after its latest output. */
__global__ __launch_bounds__(kRepeatLanes) void findRepeatsKernel(WindowBinding b)
{
    __shared__ std::uint32_t shared[kRepeatLanes / 32];
    const serving_step::State &state = *b.state;
    const std::uint32_t seat = b.window->repeat_seat[blockIdx.x], vocabulary = state.vocabulary;
    const serving_step::Seat &request = state.seats[seat];
    const std::uint32_t n = request.outputs(), lane = threadIdx.x;
    const std::int32_t *outputs = state.tokens + static_cast<std::uint64_t>(seat) * serving_step::tokenStride(state.context) + request.prompt_tokens;
    const serving_penalty::DrySettings &d = b.repeats.settings[seat];
    std::uint32_t *matches = b.repeats.matches + static_cast<std::uint64_t>(seat) * 2u * state.context;
    std::uint32_t *now = matches + (n & 1u) * state.context;
    const std::uint32_t *before = matches + (~n & 1u) * state.context;
    std::uint32_t *penalties = b.repeats.penalties + static_cast<std::uint64_t>(seat) * vocabulary;

    // Every earlier penalty belongs to one of the outputs.
    for (std::uint32_t i = lane; i < n; i += kRepeatLanes)
        if (static_cast<std::uint32_t>(outputs[i]) < vocabulary) penalties[outputs[i]] = 0u;
    __syncthreads();

    const std::uint32_t window = d.window(n);
    std::uint32_t limit = window;
    if (d.breakers)
        for (std::uint32_t first = 0u; first < window; first += kRepeatLanes)
        {
            const std::uint32_t age = first + lane;
            const int longest = age < window ? serving_penalty::breakerAt(d, outputs, n, n - 1u - age) : -1;
            const std::uint32_t found = blockLeast(longest < 0 ? ~0u : age, shared);
            if (found == ~0u) continue;
            limit = serving_penalty::repeatLimit(found, blockLeast(found == age ? static_cast<std::uint32_t>(longest) : ~0u, shared));
            break;
        }
    // The last output is the end of the text itself, not an earlier place.
    for (std::uint32_t place = lane; place + 1u < n; place += kRepeatLanes)
    {
        const std::uint32_t match = serving_penalty::matchLength(outputs, n, place, before);
        now[place] = match;
        const std::int32_t follows = outputs[place + 1u];
        if (static_cast<std::uint32_t>(follows) >= vocabulary) continue;
        const float penalty = serving_penalty::repeatPenalty(d, n, place, match, limit);
        // The largest of some integers does not depend on their order.
        if (penalty != 0.0f && !serving_penalty::isBreaker(d, follows)) atomicMax(penalties + follows, __float_as_uint(penalty));
    }
}

/** @brief One block for each seat. */
__global__ void closeWindowKernel(WindowBinding b, ReportBinding r)
{
    const std::uint32_t seat = blockIdx.x;
    const serving_step::Seat &request = b.state->seats[seat];
    ReportBinding::Known &known = r.known[seat];
    const std::uint32_t from = known.id == request.id ? known.tokens : request.prompt_tokens;
    const std::uint32_t count = request.id ? request.tokens - from : 0u;
    const std::int32_t *tokens = &serving_step::tokenAt(*b.state, seat, from);
    for (std::uint32_t i = threadIdx.x; i < count && i < r.most_outputs; i += blockDim.x) r.outputs[seat * r.most_outputs + i] = tokens[i];
    __syncthreads(); // The lanes have read what the host knew before it changes.
    if (threadIdx.x) return;
    r.report->count[seat] = count;
    r.report->seat[seat] = request;
    known.id = request.id;
    known.tokens = request.tokens;
    if (seat) return;
    r.report->healthy = b.window->healthy;
    r.report->refused = b.state->pages.refused;
    r.report->late = b.order->late;
    if (!b.group.words) return;
    r.report->stop = b.group.words->stop;
    r.report->failed = b.group.words->failed;
    r.report->fingerprint = 0u;
}
/** @brief Behind the report of a card in a group. A sum of integers does not depend on the order of the lanes. */
__global__ void fingerprintKernel(WindowBinding b, WindowReport *report)
{
    const serving_step::State &s = *b.state;
    const auto &p = s.pages;
    const auto &x = s.prefixes;
    const std::uint64_t lane = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x, lanes = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    unsigned long long sum = 0;
    std::uint64_t array = 0;
    const auto add = [&](const void *from, std::uint64_t bytes) {
        ++array;
        for (std::uint64_t i = lane; from && i < bytes / 4u; i += lanes)
            sum += serving_group::mixed(serving_group::mixed((array << 56) + i) + static_cast<const std::uint32_t *>(from)[i]);
    };
    add(s.seats, s.seat_count * sizeof(serving_step::Seat));
    add(s.tokens, static_cast<std::uint64_t>(s.seat_count) * serving_step::tokenStride(s.context) * 4u);
    add(p.frames, p.frame_count * sizeof(serving_pages::FrameRecord));
    add(p.free_frames, p.free_count * 4u);
    add(p.table, static_cast<std::uint64_t>(p.requests) * p.pages_per_request * sizeof(serving_pages::PageEntry));
    add(p.rows, p.requests * 4u);
    if (x.buckets)
    {
        add(x.page, p.frame_count * sizeof(serving_pages::KeptPage));
        add(x.tokens, static_cast<std::uint64_t>(p.frame_count) * p.page_rows * 4u);
        add(x.bucket, x.buckets * 4u);
        add(x.slot, x.slots * 4u);
    }
    if (!lane)
        sum += serving_group::mixed(x.clock + 1u) + serving_group::mixed(p.free_count + 1u) * 3u + serving_group::mixed(p.idle + 1u) * 5u + serving_group::mixed(x.kept + 1u) * 7u;
    atomicAdd(reinterpret_cast<unsigned long long *>(&report->fingerprint), sum);
}

/** @brief One row of blocks for each output of the body. A row inside a prompt decides nothing. */
__global__ void keepLogitsKernel(WindowBinding b, LogitRecord record, const float *logits, const std::uint32_t *fed)
{
    const std::uint32_t row = blockIdx.y, seat = b.window->seat[row], prompt = b.state->seats[seat].prompt_tokens;
    if (fed[row] < prompt) return;
    float *to = record.values + (static_cast<std::uint64_t>(seat) * record.places + (fed[row] - prompt) % record.places) * record.vocabulary;
    const float *from = logits + static_cast<std::uint64_t>(row) * record.vocabulary;
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < record.vocabulary; i += gridDim.x * blockDim.x) to[i] = from[i];
}

__global__ void enterTokensKernel(std::int32_t *history, const std::int32_t *tokens, int vocabulary, int prompt_tokens, int known)
{
    using Counts = sampling_math::TokenPenaltyHistory;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= known || tokens[i] < 0 || tokens[i] >= vocabulary) return;
    // Integers: the sum and the flag do not depend on the order of the lanes.
    if (i < prompt_tokens) atomicOr(history + tokens[i], Counts::prompt_bit);
    else atomicAdd(history + tokens[i], 1);
}
} // namespace

cudaError_t recordOpenWindow(const WindowBinding &binding, cudaStream_t stream)
{
    openWindowKernel<<<1, 1, 0, stream>>>(binding);
    return cudaGetLastError();
}
namespace
{
/** @brief A launch whose grid a control kernel sets. */
struct ControlledWork { void *kernel; int lanes; void **arguments; };
/**
 * @brief Record a control kernel and the launches that it sizes, in this order.
 * @param arguments Of the control kernel, behind the handles of the launches.
 */
cudaError_t recordControlled(void *control_kernel, std::initializer_list<void *> arguments, std::initializer_list<ControlledWork> launches, cudaStream_t stream)
{
#if CUDART_VERSION < 13000
    (void)control_kernel; (void)arguments; (void)launches; (void)stream;
    return cudaErrorNotSupported;
#else
    std::vector<cudaGraphDeviceNode_t> unbound(launches.size());
    std::vector<CUDACapturedKernelWork> work(launches.size());
    std::vector<void *> control_arguments;
    for (auto &handle : unbound) control_arguments.push_back(&handle);
    control_arguments.insert(control_arguments.end(), arguments);
    std::size_t i = 0;
    for (const auto &launch : launches)
    {
        auto &p = work[i++].params;
        p.func = launch.kernel;
        p.gridDim = dim3(1);
        p.blockDim = dim3(launch.lanes);
        p.kernelParams = launch.arguments;
    }
    cudaKernelNodeParams control{};
    control.func = control_kernel;
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = control_arguments.data();
    const auto group = std::make_shared<const CUDASharedDeferredKernelGroup>(CUDASharedDeferredKernelGroup{work.size()});
    return appendCUDASharedDeferredKernelChain(stream, group, 0, &control, control_arguments.size(), work);
#endif
}
} // namespace

cudaError_t recordNextBody(const WindowBinding &binding, cudaStream_t stream)
{
    if (!binding.states.span_count)
    {
        nextBodyKernel<<<1, 1, 0, stream>>>(binding);
        return cudaGetLastError();
    }
    WindowBinding b = binding;
    bool saves = false;
    void *of_state[]{&b, &saves};
    return recordControlled(reinterpret_cast<void *>(nextBodyWithStateKernel), {&b}, {{reinterpret_cast<void *>(copyStateKernel), kCopyLanes, of_state}}, stream);
}
cudaError_t recordProposedBody(const WindowBinding &binding, cudaStream_t stream)
{
    if (!binding.group.words || !binding.group.seen || !binding.group.abort || binding.group.cards < 2u) return cudaErrorInvalidValue;
    proposeBodyKernel<<<1, 1, 0, stream>>>(binding);
    return cudaGetLastError();
}
cudaError_t recordAgreedBody(const WindowBinding &binding, cudaStream_t stream)
{
    if (!binding.group.words) return cudaErrorInvalidValue;
    if (!binding.states.span_count)
    {
        agreeBodyKernel<<<1, 1, 0, stream>>>(binding);
        return cudaGetLastError();
    }
    WindowBinding b = binding;
    bool saves = false;
    void *of_state[]{&b, &saves};
    return recordControlled(reinterpret_cast<void *>(agreeBodyWithStateKernel), {&b}, {{reinterpret_cast<void *>(copyStateKernel), kCopyLanes, of_state}}, stream);
}
cudaError_t recordBodyInput(const WindowBinding &binding, const BodyInput &input, int rows, bool piece, const float *logits, cudaStream_t stream)
{
    constexpr int kMostLanes = 256;
    if (rows <= 0 || (!piece && rows > paged_attention::DecodeWork::kMaxRows)) return cudaErrorInvalidValue;
    const int lanes = rows < kMostLanes ? rows : kMostLanes;
    bodyInputKernel<<<(rows + lanes - 1) / lanes, lanes, 0, stream>>>(binding, input, rows, piece, logits);
    return cudaGetLastError();
}
cudaError_t recordLoad(const WindowBinding &binding, const StagingBinding &staging, std::uint32_t *fed, cudaStream_t stream)
{
    if (!staging.pages || !staging.logits || !fed || !staging.image != !binding.states.span_count) return cudaErrorInvalidValue;
    WindowBinding b = binding;
    StagingBinding from = staging;
    const float *logits = staging.logits;
    void *copies[]{&b, &from};
    const ControlledWork pages{reinterpret_cast<void *>(loadPagesKernel), kCopyLanes, copies}, image{reinterpret_cast<void *>(loadStateKernel), kCopyLanes, copies};
    return staging.image ? recordControlled(reinterpret_cast<void *>(prepareLoadWithStateKernel), {&b, &fed, &logits}, {pages, image}, stream)
                         : recordControlled(reinterpret_cast<void *>(prepareLoadKernel), {&b, &fed, &logits}, {pages}, stream);
}
cudaError_t collectRows(const WindowBinding &binding, std::uint32_t seat, std::uint32_t first_page, std::uint32_t rows, std::uint32_t page_rows, std::uint8_t *pages, cudaStream_t stream)
{
    if (!rows || !page_rows || !pages || !stream) return cudaErrorInvalidValue;
    collectPagesKernel<<<dim3((rows + page_rows - 1u) / page_rows, binding.section_count), kCopyLanes, 0, stream>>>(binding, seat, first_page, rows, pages);
    return cudaGetLastError();
}
cudaError_t recordPromptLogits(const WindowBinding &binding, float *of_seats, cudaStream_t stream)
{
    if (!of_seats) return cudaErrorInvalidValue;
    WindowBinding b = binding;
    void *arguments[]{&b, &of_seats};
    return recordControlled(reinterpret_cast<void *>(sizePromptLogitsKernel), {&b}, {{reinterpret_cast<void *>(keepPromptLogitsKernel), kCopyLanes, arguments}}, stream);
}
cudaError_t collectCheckpoint(const WindowBinding &binding, std::uint32_t seat, std::uint8_t *image, std::uint32_t *tokens, cudaStream_t stream)
{
    if (!binding.states.images || !image || !tokens || !stream) return cudaErrorInvalidValue;
    collectCheckpointKernel<<<stateBlocks(binding), kCopyLanes, 0, stream>>>(binding, seat, image, tokens);
    return cudaGetLastError();
}
cudaError_t collectState(const WindowBinding &binding, std::uint32_t seat, std::uint8_t *image, cudaStream_t stream)
{
    if (!binding.states.span_count || !image || !stream) return cudaErrorInvalidValue;
    collectStateKernel<<<stateBlocks(binding), kCopyLanes, 0, stream>>>(binding, seat, image);
    return cudaGetLastError();
}
cudaError_t recordAfterBody(const WindowBinding &binding, cudaStream_t stream)
{
    WindowBinding b = binding;
    bool saves = true;
    void *of_repeats[]{&b}, *of_state[]{&b, &saves};
    const ControlledWork repeats{reinterpret_cast<void *>(findRepeatsKernel), kRepeatLanes, of_repeats};
    if (!binding.states.span_count) return recordControlled(reinterpret_cast<void *>(afterBodyKernel), {&b}, {repeats}, stream);
    return recordControlled(reinterpret_cast<void *>(afterBodyWithStateKernel), {&b}, {repeats, {reinterpret_cast<void *>(copyStateKernel), kCopyLanes, of_state}}, stream);
}
cudaError_t recordAfterBody(const WindowBinding &binding, const DraftBinding &drafts, cudaStream_t stream)
{
    if (!drafts.pending || !drafts.drafted || !drafts.hidden || !drafts.predicted || !drafts.width || (drafts.state_count && !drafts.states))
        return cudaErrorInvalidValue;
    WindowBinding b = binding;
    DraftBinding d = drafts;
    const serving_step::Window *window = binding.window;
    bool saves = true;
    void *of_repeats[]{&b}, *of_state[]{&b, &saves}, *of_settle[]{&window, &d};
    const ControlledWork repeats{reinterpret_cast<void *>(findRepeatsKernel), kRepeatLanes, of_repeats}, settle{settleKernel(), kSettleLanes, of_settle};
    // Without a prefix cache nobody saves a state.
    if (!binding.states.span_count) return recordControlled(reinterpret_cast<void *>(afterBodyWithDraftsAloneKernel), {&b, &d}, {repeats, settle}, stream);
    return recordControlled(reinterpret_cast<void *>(afterBodyWithDraftsKernel), {&b, &d},
        {repeats, {reinterpret_cast<void *>(copyStateKernel), kCopyLanes, of_state}, settle}, stream);
}
cudaError_t recordLogitRecord(const WindowBinding &binding, const LogitRecord &record, const float *logits, const std::uint32_t *fed, int rows, cudaStream_t stream)
{
    if (!record.values || !record.places || !record.vocabulary || !logits || !fed || rows <= 0) return cudaErrorInvalidValue;
    constexpr std::uint32_t kBlockValues = 4096;
    keepLogitsKernel<<<dim3((record.vocabulary + kBlockValues - 1u) / kBlockValues, rows), kCopyLanes, 0, stream>>>(binding, record, logits, fed);
    return cudaGetLastError();
}
cudaError_t recordCloseWindow(const WindowBinding &binding, const ReportBinding &report, int seats, cudaStream_t stream)
{
    if (seats <= 0 || seats > static_cast<int>(serving_step::kMaxSeats) || !report.known || !report.report || !report.outputs || !report.most_outputs)
        return cudaErrorInvalidValue;
    closeWindowKernel<<<seats, 32, 0, stream>>>(binding, report);
    if (binding.group.words) fingerprintKernel<<<16, 256, 0, stream>>>(binding, report.report);
    return cudaGetLastError();
}
cudaError_t resetSeatPenalties(const WindowBinding &binding, std::int32_t *history, const std::int32_t *tokens, int vocabulary, int seat,
                               int prompt_tokens, int known, cudaStream_t stream)
{
    if (!history || !tokens || !binding.repeats.penalties || !stream || vocabulary <= 0 || seat < 0 || prompt_tokens <= 0 || known < prompt_tokens)
        return cudaErrorInvalidValue;
    const std::size_t first = static_cast<std::size_t>(seat) * vocabulary, bytes = static_cast<std::size_t>(vocabulary) * sizeof(std::int32_t);
    cudaError_t status = cudaMemsetAsync(history + first, 0, bytes, stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(binding.repeats.penalties + first, 0, bytes, stream);
    if (status != cudaSuccess) return status;
    enterTokensKernel<<<(known + kRepeatLanes - 1) / kRepeatLanes, kRepeatLanes, 0, stream>>>(history + first, tokens, vocabulary, prompt_tokens, known);
    return cudaGetLastError();
}
} // namespace llaminar2::cuda::serving

extern "C" void llaminarProfStamp(int tag, int rows, void *stream)
{
    if (rows != 8 && rows != 12 && rows != 24) return;
    llaminar2::cuda::serving::stageProfStampKernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(tag, rows);
}

extern "C" void llaminarProfDump(int ordinal)
{
    if (ordinal != 0) return;
    int prev = -1;
    (void)cudaGetDevice(&prev);
    (void)cudaSetDevice(ordinal);
    unsigned long long ns[33][8] = {}, cnt[33][8] = {};
    if (cudaMemcpyFromSymbol(ns, llaminar2::cuda::serving::g_stageNs, sizeof(ns)) == cudaSuccess &&
        cudaMemcpyFromSymbol(cnt, llaminar2::cuda::serving::g_stageCnt, sizeof(cnt)) == cudaSuccess)
    {
        for (int r : {8, 12, 24})
        {
            if (!cnt[r][0]) continue;
            const auto ms = [&](int idx, double mult) { return cnt[r][idx] ? (static_cast<double>(ns[r][idx]) / (1e6 * static_cast<double>(cnt[r][idx]))) * mult : 0.0; };
            std::fprintf(stderr,
                "[DSV4_STAGE_PROF] rows=%d pre43=%.2fms attnAR43=%.2fms post43=%.2fms ffnAR42=%.2fms headNorm=%.2fms lmHead=%.2fms agSamp=%.2fms (preCnt=%llu lmCnt=%llu)\n",
                r, ms(0, 43.0), ms(1, 43.0), ms(2, 43.0), ms(3, 42.0), ms(4, 1.0), ms(5, 1.0), ms(6, 1.0), cnt[r][0], cnt[r][5]);
        }
        std::fflush(stderr);
    }
    if (prev >= 0 && prev != ordinal) (void)cudaSetDevice(prev);
}
