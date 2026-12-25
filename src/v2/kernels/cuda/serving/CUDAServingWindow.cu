/**
 * @file CUDAServingWindow.cu
 * @brief The control kernels of a captured serving window.
 */
#include "kernels/cuda/serving/CUDAServingWindow.h"

#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/SamplingMath.h"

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
}

/** Bytes of recurrent state that one block copies. */
constexpr std::uint32_t kStateBytes = 65536;
__device__ std::uint32_t stateBlocks(const WindowBinding &b) { return static_cast<std::uint32_t>((b.states.image_bytes + kStateBytes - 1u) / kStateBytes); }
/** @brief Run a launch with @p blocks blocks, or not at all. */
__device__ cudaError_t sizeLaunch(cudaGraphDeviceNode_t node, dim3 blocks, bool runs)
{
    const cudaError_t status = cudaGraphKernelNodeSetEnabled(node, runs);
    return status == cudaSuccess && runs ? cudaGraphKernelNodeSetGridDim(node, blocks) : status;
}

/** @brief Plan, then size the copy of shared pages to the pages of this step. @return Whether the step can run. */
__device__ void nextBody(cudaGraphDeviceNode_t copies, const cudaGraphDeviceNode_t *restore, WindowBinding &b)
{
    const bool opens = !b.window->in_step;
    serving_step::next(*b.state, *b.window);
    std::uint32_t pages = 0u;
    if (opens && b.window->in_step)
        for (std::uint32_t i = 0; i < b.window->step.copies; ++i) pages += b.window->step.copy[i].rows != 0u;
    // A copy that cannot be sized must not run with an old size: the window ends as failed.
    cudaError_t status = sizeLaunch(copies, dim3(pages, b.section_count), pages != 0u);
    if (status == cudaSuccess && restore) status = sizeLaunch(*restore, dim3(stateBlocks(b)), opens && b.window->in_step && b.window->step.restore);
    if (status != cudaSuccess)
    {
        b.window->healthy = 0;
        b.window->body = serving_step::bodyCount(b.state->seat_count, b.state->most_chunk_rows);
    }
}

__global__ void nextBodyKernel(cudaGraphDeviceNode_t copies, WindowBinding b) { nextBody(copies, nullptr, b); }
__global__ void nextBodyWithStateKernel(cudaGraphDeviceNode_t copies, cudaGraphDeviceNode_t restore, WindowBinding b) { nextBody(copies, &restore, b); }

/** @brief Copy the recurrent state of a prompt's seat from a saved image, or into one. A block has its range of the image. */
__global__ void copyStateKernel(WindowBinding b, bool saves)
{
    const serving_step::Step &step = b.window->step;
    std::uint8_t *image = b.states.images + ((saves ? step.save : step.restore) - 1u) * b.states.image_bytes;
    const std::uint64_t first = static_cast<std::uint64_t>(blockIdx.x) * kStateBytes, end = first + kStateBytes;
    for (std::uint32_t i = 0; i < b.states.span_count; ++i)
    {
        const StateSpan span = b.states.spans[i];
        const std::uint64_t from = span.offset > first ? span.offset : first, to = span.offset + span.bytes < end ? span.offset + span.bytes : end;
        std::uint8_t *state = span.bank + step.prompt.seat * span.bytes;
        for (std::uint64_t at = from + 4u * threadIdx.x; at < to; at += 4u * blockDim.x)
        {
            auto *seat_word = reinterpret_cast<std::uint32_t *>(state + (at - span.offset)), *image_word = reinterpret_cast<std::uint32_t *>(image + at);
            if (saves) *image_word = *seat_word; else *seat_word = *image_word;
        }
    }
}

/** @brief One block copies one section of one page: its lead and the rows that are in use. */
__global__ void copyPagesKernel(WindowBinding b)
{
    const serving_step::Step &step = b.window->step;
    std::uint32_t entry = 0u;
    for (std::uint32_t seen = 0u;; ++entry)
        if (step.copy[entry].rows && seen++ == blockIdx.x) break;
    const serving_pages::PageCopy copy = step.copy[entry];
    const CopiedSection section = b.sections[blockIdx.y];
    const std::uint8_t *from = b.frames + copy.from * b.frame_bytes + section.offset;
    std::uint8_t *to = b.frames + copy.to * b.frame_bytes + section.offset;
    const std::uint64_t bytes = section.lead_bytes + static_cast<std::uint64_t>(copy.rows / section.row_tokens) * section.row_bytes;
    const std::uint64_t whole = bytes / 16u;
    for (std::uint64_t i = threadIdx.x; i < whole; i += kCopyLanes)
        reinterpret_cast<uint4 *>(to)[i] = reinterpret_cast<const uint4 *>(from)[i];
    for (std::uint64_t i = whole * 16u + threadIdx.x; i < bytes; i += kCopyLanes) to[i] = from[i];
}

/** @brief One lane for each row; the lane of row zero writes what belongs to the body as a whole. */
__global__ void bodyInputKernel(WindowBinding b, BodyInput in, int rows, bool piece)
{
    serving_step::State &state = *b.state;
    const serving_step::Window &window = *b.window;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
    {
        const std::uint32_t seat = window.seat[piece ? 0 : row], position = window.position[piece ? 0 : row] + (piece ? row : 0);
        in.tokens[row] = serving_step::tokenAt(state, seat, position);
        in.positions[row] = static_cast<std::int32_t>(position);
        if (!piece) in.fed[row] = position + 1u;
    }
    if (row) return;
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

/** @brief Commit the outputs, then size the search for repetitions to the requests that got one. */
__device__ void afterBody(cudaGraphDeviceNode_t repeats, const cudaGraphDeviceNode_t *save, WindowBinding &b)
{
    const bool ran = b.window->in_step;
    serving_step::after(*b.state, *b.window, b.sampled);
    cudaError_t status = sizeLaunch(repeats, dim3(b.window->repeats), b.window->repeats != 0u);
    if (status == cudaSuccess && save) status = sizeLaunch(*save, dim3(stateBlocks(b)), ran && !b.window->in_step && b.window->step.save);
    if (status != cudaSuccess) b.window->healthy = 0;
}
__global__ void afterBodyKernel(cudaGraphDeviceNode_t repeats, WindowBinding b) { afterBody(repeats, nullptr, b); }
__global__ void afterBodyWithStateKernel(cudaGraphDeviceNode_t repeats, cudaGraphDeviceNode_t save, WindowBinding b) { afterBody(repeats, &save, b); }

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
    r.report->late = b.order->late;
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
/** @brief Record a control kernel and the launches that it sizes: one, and with recurrent state a copy of it behind that. */
cudaError_t recordControlled(const WindowBinding &binding, void *control_kernel, void *work_kernel, int work_lanes, bool saves, cudaStream_t stream)
{
#if CUDART_VERSION < 13000
    (void)binding; (void)control_kernel; (void)work_kernel; (void)work_lanes; (void)saves; (void)stream;
    return cudaErrorNotSupported;
#else
    WindowBinding b = binding;
    cudaGraphDeviceNode_t unbound[2]{};
    void *arguments[]{&b, &saves};
    CUDACapturedKernelWork work[2]{};
    work[0].params.func = work_kernel;
    work[0].params.gridDim = work[1].params.gridDim = dim3(1);
    work[0].params.blockDim = dim3(work_lanes);
    work[0].params.kernelParams = work[1].params.kernelParams = arguments;
    work[1].params.func = reinterpret_cast<void *>(copyStateKernel);
    work[1].params.blockDim = dim3(kCopyLanes);
    const std::size_t launches = binding.states.span_count ? 2u : 1u;
    void *control_arguments[]{&unbound[0], launches == 2u ? static_cast<void *>(&unbound[1]) : &b, &b};
    cudaKernelNodeParams control{};
    control.func = control_kernel;
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = control_arguments;
    const auto group = std::make_shared<const CUDASharedDeferredKernelGroup>(CUDASharedDeferredKernelGroup{launches});
    return appendCUDASharedDeferredKernelChain(stream, group, 0, &control, launches + 1u, {work, launches});
#endif
}
} // namespace

cudaError_t recordNextBody(const WindowBinding &binding, cudaStream_t stream)
{
    return recordControlled(binding, binding.states.span_count ? reinterpret_cast<void *>(nextBodyWithStateKernel) : reinterpret_cast<void *>(nextBodyKernel),
        reinterpret_cast<void *>(copyPagesKernel), kCopyLanes, false, stream);
}
cudaError_t recordBodyInput(const WindowBinding &binding, const BodyInput &input, int rows, bool piece, cudaStream_t stream)
{
    constexpr int kMostLanes = 256;
    if (rows <= 0 || (!piece && rows > paged_attention::DecodeWork::kMaxRows)) return cudaErrorInvalidValue;
    const int lanes = rows < kMostLanes ? rows : kMostLanes;
    bodyInputKernel<<<(rows + lanes - 1) / lanes, lanes, 0, stream>>>(binding, input, rows, piece);
    return cudaGetLastError();
}
cudaError_t recordAfterBody(const WindowBinding &binding, cudaStream_t stream)
{
    return recordControlled(binding, binding.states.span_count ? reinterpret_cast<void *>(afterBodyWithStateKernel) : reinterpret_cast<void *>(afterBodyKernel),
        reinterpret_cast<void *>(findRepeatsKernel), kRepeatLanes, true, stream);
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
