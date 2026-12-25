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

/** @brief Plan, then size the copy of shared pages to the pages of this step. */
__global__ void nextBodyKernel(cudaGraphDeviceNode_t copies, WindowBinding b)
{
    const bool opens = !b.window->in_step;
    serving_step::next(*b.state, *b.window);
    std::uint32_t pages = 0u;
    if (opens && b.window->in_step)
        for (std::uint32_t i = 0; i < b.window->step.copies; ++i) pages += b.window->step.copy[i].rows != 0u;
    // A copy that cannot be sized must not run with an old size: the window ends as failed.
    cudaError_t status = cudaGraphKernelNodeSetEnabled(copies, pages != 0u);
    if (status == cudaSuccess && pages) status = cudaGraphKernelNodeSetGridDim(copies, dim3(pages, b.section_count));
    if (status != cudaSuccess)
    {
        b.window->healthy = 0;
        b.window->body = serving_step::bodyCount(b.state->seat_count, b.state->most_chunk_rows);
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
__global__ void afterBodyKernel(cudaGraphDeviceNode_t repeats, WindowBinding b)
{
    serving_step::after(*b.state, *b.window, b.sampled);
    const std::uint32_t seats = b.window->repeats;
    cudaError_t status = cudaGraphKernelNodeSetEnabled(repeats, seats != 0u);
    if (status == cudaSuccess && seats) status = cudaGraphKernelNodeSetGridDim(repeats, dim3(seats));
    if (status != cudaSuccess) b.window->healthy = 0;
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
    r.report->late = b.order->late;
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
cudaError_t recordNextBody(const WindowBinding &binding, cudaStream_t stream)
{
#if CUDART_VERSION < 13000
    (void)binding; (void)stream;
    return cudaErrorNotSupported;
#else
    cudaGraphDeviceNode_t unbound{};
    WindowBinding b = binding;
    void *control_arguments[]{&unbound, &b}, *copy_arguments[]{&b};
    cudaKernelNodeParams control{}, copy{};
    control.func = reinterpret_cast<void *>(nextBodyKernel);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = control_arguments;
    copy.func = reinterpret_cast<void *>(copyPagesKernel);
    copy.gridDim = dim3(1);
    copy.blockDim = dim3(kCopyLanes);
    copy.kernelParams = copy_arguments;
    return appendCUDADeferredKernelLaunch(stream, control, 2u, copy);
#endif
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
#if CUDART_VERSION < 13000
    (void)binding; (void)stream;
    return cudaErrorNotSupported;
#else
    cudaGraphDeviceNode_t unbound{};
    WindowBinding b = binding;
    void *control_arguments[]{&unbound, &b}, *repeat_arguments[]{&b};
    cudaKernelNodeParams control{}, repeats{};
    control.func = reinterpret_cast<void *>(afterBodyKernel);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = control_arguments;
    repeats.func = reinterpret_cast<void *>(findRepeatsKernel);
    repeats.gridDim = dim3(1);
    repeats.blockDim = dim3(kRepeatLanes);
    repeats.kernelParams = repeat_arguments;
    return appendCUDADeferredKernelLaunch(stream, control, 2u, repeats);
#endif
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
