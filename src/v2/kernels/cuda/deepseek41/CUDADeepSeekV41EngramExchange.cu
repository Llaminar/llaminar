/**
 * @file CUDADeepSeekV41EngramExchange.cu
 * @brief CUDA half of the n-gram exchange: the launches around the CPU worker's copy.
 *
 * Mapped memory is touched for live words only. A payload writer fences before the release of its publication word; an acquired
 * publication precedes every read of its payload. A decode step uses one block, a chunk a cooperative grid of the size of its rows.
 */
#include "CUDADeepSeekV41ChunkSizing.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/SamplingMath.h"
#include "kernels/deepseek41/DeepSeekV41EngramExchange.h"

#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek41
{
namespace
{
namespace protocol = ::llaminar2::qwen4exp;
constexpr unsigned kThreads = 256;
constexpr std::uint64_t kTimeoutNanoseconds = 30'000'000'000ull;

__device__ __forceinline__ std::uint64_t acquire(std::uint64_t *word)
{
    return cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(*word).load(cuda::memory_order_acquire);
}
__device__ __forceinline__ void release(std::uint64_t *word, std::uint64_t value)
{
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(*word).store(value, cuda::memory_order_release);
}
__device__ __forceinline__ std::uint64_t nanoseconds()
{
    std::uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

/** @brief Write the request header of @p tokens tokens and open the transaction; one thread, after every id was written and fenced. */
__device__ __forceinline__ void publishRequest(const EngramExchangeArguments &a, int tokens)
{
    auto &state = *a.state;
    const std::uint64_t generation = *a.generation;
    if (generation == 0 || state.issuedSequence != state.consumedSequence) __trap();
    const std::uint64_t sequence = ++state.issuedSequence;
    state.generation = generation;
    state.idCount = static_cast<std::uint64_t>(a.hash.rows()) * static_cast<std::uint64_t>(tokens);
    state.nativeBytes = state.idCount * a.channel.rowBytes;
    state.status = 0;
    auto &request = *a.channel.request;
    request.sequenceComplement = ~sequence;
    request.generation = generation;
    request.generationComplement = ~generation;
    request.table = a.channel.table;
    request.tableComplement = ~a.channel.table;
    request.idCount = state.idCount;
    request.idCountComplement = ~state.idCount;
    request.idBytes = state.idCount * sizeof(std::int64_t);
    request.idBytesComplement = ~request.idBytes;
    request.rowBytes = a.channel.rowBytes;
    request.rowBytesComplement = ~a.channel.rowBytes;
    request.protocol = protocol::kImmutableLookupProtocol;
    request.protocolComplement = ~protocol::kImmutableLookupProtocol;
}
/** @brief Wait for the answer of the open transaction; one thread. @return the acquired sequence. */
__device__ __forceinline__ std::uint64_t awaitCompletion(const EngramExchangeArguments &a)
{
    const std::uint64_t start = nanoseconds(), issued = a.state->issuedSequence;
    std::uint64_t acquired;
    while ((acquired = acquire(&a.channel.completion->publication)) < issued && nanoseconds() - start < kTimeoutNanoseconds) __nanosleep(256);
    return acquired;
}
/** @brief Check the copied completion; one thread. A failure ends the generation. @return whether the rows may be read. */
__device__ __forceinline__ bool acceptCompletion(const EngramExchangeArguments &a, std::uint64_t acquired, const std::uint64_t *words, bool expected)
{
    auto &state = *a.state;
    const auto status = !expected ? protocol::ImmutableLookupStatus::InvalidExtent
        : acquired < state.issuedSequence
        ? protocol::ImmutableLookupStatus::TimedOut
        : protocol::ImmutableLookupProtocol::validateCompletion(*reinterpret_cast<const protocol::ImmutableLookupCompletion *>(words), acquired, state.issuedSequence,
                                                                state.generation, a.channel.table, state.idCount, a.channel.rowBytes);
    state.status = static_cast<std::uint64_t>(status);
    if (status == protocol::ImmutableLookupStatus::Success) return true;
    *a.healthy = 0;
    *a.error = static_cast<int>(sampling_math::DeviceGenerationError::ImmutableStorageFailure);
    return false;
}
/** @brief Close the transaction after the last read of its payload; one thread. */
__device__ __forceinline__ void acknowledge(const EngramExchangeArguments &a)
{
    a.state->consumedSequence = a.state->issuedSequence;
    release(&a.channel.acknowledgement->consumedSequence, a.state->consumedSequence);
}

__global__ __launch_bounds__(kThreads, 1) void requestEngramRows(const __grid_constant__ EngramExchangeArguments a)
{
    __shared__ std::int32_t newest[EngramHash::kMaxOrder];
    const int position = *a.position, slots = a.hash.order - 1, rows = a.hash.rows();
    // Position 0 has no predecessor; whatever an earlier request left in the history is never read.
    if (threadIdx.x == 0)
    {
        const std::int32_t token = *a.token;
        if (position < 0 || token < 0 || token >= a.hash.vocab) __trap();
        newest[0] = a.hash.tokenMap[token];
    }
    else if (threadIdx.x <= static_cast<unsigned>(slots))
        newest[threadIdx.x] = position < static_cast<int>(threadIdx.x) ? a.hash.compressedPad : a.history[(position - static_cast<int>(threadIdx.x)) % slots];
    __syncthreads();
    if (threadIdx.x < static_cast<unsigned>(rows)) a.channel.ids[threadIdx.x] = a.hash.row(newest, static_cast<int>(threadIdx.x));
    if (threadIdx.x == 0)
    {
        publishRequest(a, 1);
        a.history[position % slots] = newest[0];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) release(&a.channel.request->publication, a.state->issuedSequence);
}

__global__ __launch_bounds__(kThreads, 1) void receiveEngramRows(const __grid_constant__ EngramExchangeArguments a)
{
    alignas(64) __shared__ std::uint64_t words[sizeof(protocol::ImmutableLookupCompletion) / 8];
    __shared__ std::uint64_t acquired;
    __shared__ bool arrived;
    if (threadIdx.x == 0) acquired = awaitCompletion(a);
    __syncthreads();
    if (threadIdx.x < protocol::kLookupCompletionLiveBytes / 8) words[threadIdx.x] = __ldcv(reinterpret_cast<const std::uint64_t *>(a.channel.completion) + threadIdx.x);
    __syncthreads();
    if (threadIdx.x == 0) arrived = acceptCompletion(a, acquired, words, true);
    __syncthreads();
    // After a failure the grid behind still runs; it must not read what an earlier step left.
    const auto count = static_cast<std::size_t>(a.hash.rows()) * a.channel.rowBytes / 4;
    auto *const target = reinterpret_cast<std::uint32_t *>(a.nativeRows);
    const auto *const source = reinterpret_cast<const std::uint32_t *>(a.channel.nativeRows);
    for (std::size_t word = threadIdx.x; word < count; word += kThreads) target[word] = arrived ? __ldcv(source + word) : 0u;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) acknowledge(a);
}

/** @name Chunks
 * @{ */
/** @brief Tokens of a chunk that one block hashes: about one id per thread. */
constexpr int kHashTokens = 5;
/** @brief Hash the tokens [first, first + count) and publish their ids; the whole grid takes part. Earlier tokens come from the prompt or, before it, from the history. */
__device__ __forceinline__ void requestWindow(const EngramExchangeArguments &a, const std::int32_t *tokens, int first, int count, int promptFirst, const std::int32_t *prompt)
{
    const int ids = a.hash.rows(), slots = a.hash.order - 1;
#pragma unroll 1
    for (int i = static_cast<int>(blockIdx.x * kThreads + threadIdx.x); i < count * ids; i += static_cast<int>(gridDim.x * kThreads))
    {
        const int position = first + i / ids, index = i % ids, length = index % a.hash.rowsPerLayer() / a.hash.headsPerOrder + 2;
        const auto compressed = [&](int back) {
            const int p = position - back;
            if (p < 0) return a.hash.compressedPad;
            if (p < promptFirst) return a.history[p % slots];
            const std::int32_t token = p >= first ? tokens[p - first] : prompt[p - promptFirst];
            if (token < 0 || token >= a.hash.vocab) __trap();
            return a.hash.tokenMap[token];
        };
        // EngramHash::row with the ids of the n-gram read one by one; an array of them would be private memory.
        const int layer = index / a.hash.rowsPerLayer();
        std::int64_t rolling = compressed(0) * a.hash.multipliers[layer][0];
#pragma unroll 1
        for (int n = 1; n < length; ++n) rolling ^= compressed(n) * a.hash.multipliers[layer][n];
        a.channel.ids[i] = rolling % a.hash.primes[index] + a.hash.offsets[index];
    }
    __threadfence_system();
    auto grid = cooperative_groups::this_grid();
    grid.sync();
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (a.window.blocks) *a.window.blocks = static_cast<std::int32_t>(gridDim.x);
    publishRequest(a, count);
    a.window.asked[0] = first;
    a.window.asked[1] = count;
    __threadfence_system();
    release(&a.channel.request->publication, a.state->issuedSequence);
}
/** @brief Ids of the first chunk of a prompt. */
__global__ __launch_bounds__(kThreads, 1) void requestEngramChunk(const __grid_constant__ EngramExchangeArguments a)
{
    const auto &w = a.window;
    const int rows = w.rows ? *w.rows : w.capacity;
    if (rows <= 0 || rows > w.capacity) __trap();
    requestWindow(a, a.token, *a.position, rows, *a.position, a.token);
}
/** @brief Ids of the chunk behind this one, whose tokens the submitted prompt already holds. */
__global__ __launch_bounds__(kThreads, 1) void askEngramAhead(const __grid_constant__ EngramExchangeArguments a)
{
    const auto &w = a.window;
    const int promptFirst = *w.requestPosition, first = *a.position + (w.rows ? *w.rows : w.capacity), count = min(promptFirst + *w.requestRows - first, w.nextCapacity);
    if (count <= 0) __trap();
    requestWindow(a, w.requestTokens + (first - promptFirst), first, count, promptFirst, w.requestTokens);
}
/** @brief Rows of this chunk: asked for by the launch before it or by the chunk before it. */
__global__ __launch_bounds__(kThreads, 1) void receiveEngramChunk(const __grid_constant__ EngramExchangeArguments a)
{
    alignas(64) __shared__ std::uint64_t words[sizeof(protocol::ImmutableLookupCompletion) / 8];
    __shared__ std::uint64_t acquired;
    auto grid = cooperative_groups::this_grid();
    const auto &w = a.window;
    const int rows = w.rows ? *w.rows : w.capacity, first = *a.position;
    if (blockIdx.x == 0)
    {
        if (threadIdx.x == 0) acquired = awaitCompletion(a);
        __syncthreads();
        if (threadIdx.x < protocol::kLookupCompletionLiveBytes / 8) words[threadIdx.x] = __ldcv(reinterpret_cast<const std::uint64_t *>(a.channel.completion) + threadIdx.x);
        __syncthreads();
        // The rows must be those of this chunk: the schedule of the host and the card's own cursor have to agree.
        if (threadIdx.x == 0) (void)acceptCompletion(a, acquired, words, a.state->issuedSequence != a.state->consumedSequence && w.asked[0] == first && w.asked[1] == rows);
    }
    grid.sync();
    // After a failure the grids behind still run; they must not read what an earlier chunk left.
    const bool arrived = a.state->status == static_cast<std::uint64_t>(protocol::ImmutableLookupStatus::Success);
    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(a.hash.rows()) * a.channel.rowBytes / 16;
    auto *const target = reinterpret_cast<uint4 *>(a.nativeRows);
    const auto *const source = reinterpret_cast<const uint4 *>(a.channel.nativeRows);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x; i < count; i += static_cast<std::size_t>(gridDim.x) * kThreads)
        target[i] = arrived ? __ldcv(source + i) : make_uint4(0, 0, 0, 0);
    __threadfence();
    grid.sync();
    if (blockIdx.x != 0) return;
    if (threadIdx.x == 0 && w.blocks) *w.blocks = static_cast<std::int32_t>(gridDim.x);
    if (threadIdx.x == 0) acknowledge(a);
    // Position p of the prompt goes to slot p % slots, as in decode; only the last tokens are read again.
    const int slots = a.hash.order - 1, row = rows - 1 - static_cast<int>(threadIdx.x);
    if (row >= 0 && static_cast<int>(threadIdx.x) < slots) a.history[(first + row) % slots] = a.hash.tokenMap[a.token[row]];
}
/** @} */

class CUDAEngramExchange final : public IEngramExchange
{
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    static constexpr std::uint64_t kGeneration = 1;

public:
    CUDAEngramExchange(DeviceId device, const EngramExchangeArguments &arguments) : device_(device.ordinal), arguments_(arguments)
    {
        if (!arguments_.window.capacity) return;
        for (const auto kernel : {&requestEngramChunk, &receiveEngramChunk, &askEngramAhead})
            admitted_.push_back(Boundary::prepare(device, reinterpret_cast<const void *>(kernel), kThreads, 0, kGeneration));
    }
    void record(EngramStep step, void *stream, int rows) const override
    {
        if (!admitted_.empty())
        {
            auto arguments = arguments_;
            void *parameters[]{&arguments};
            Boundary::launch(admitted_[index(step)], parameters, static_cast<unsigned>(work(step).blocks(rows)), stream, kGeneration);
            return;
        }
        int current = -1;
        if (step == EngramStep::AskAhead || reinterpret_cast<std::uintptr_t>(stream) <= 2 || cudaGetDevice(&current) != cudaSuccess || current != device_)
            throw std::invalid_argument("DeepSeek-V4.1 n-gram exchange needs its own device and an explicit stream");
        (step == EngramStep::Request ? &requestEngramRows : &receiveEngramRows)<<<1, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(arguments_);
        if (const auto status = cudaGetLastError(); status != cudaSuccess)
            throw std::runtime_error(std::string("DeepSeek-V4.1 n-gram exchange: ") + cudaGetErrorString(status));
    }
    void record(EngramStep step, void *stream, IChunkSizing &sizing, int role) const override
    {
        if (admitted_.empty()) throw std::invalid_argument("DeepSeek-V4.1 n-gram exchange: a decode step has no sized launch");
        auto arguments = arguments_;
        void *parameters[]{&arguments};
        CUDACapturedKernelWork launch{};
        launch.params = {.func = const_cast<void *>(admitted_[index(step)].function()), .gridDim = dim3(1), .blockDim = dim3(kThreads), .kernelParams = parameters};
        launch.grid = CUDACapturedKernelGrid::Cooperative;
        dynamic_cast<cuda_grid::CUDAChunkSizing &>(sizing).append(role, launch, stream);
    }
    LaunchWork work(EngramStep step) const override
    {
        if (admitted_.empty()) return {.denseTiles = 1, .denseRows = 1, .rowTiles = 0, .resident = 1};
        const auto resident = static_cast<int>(admitted_[index(step)].maximumGrid());
        if (step != EngramStep::Receive) return {.denseTiles = 1, .denseRows = kHashTokens, .rowTiles = 0, .resident = resident};
        // Sixteen bytes per thread.
        const auto bytes = static_cast<std::size_t>(arguments_.hash.rows()) * arguments_.channel.rowBytes;
        return {.denseTiles = 1, .denseRows = 1, .rowTiles = static_cast<int>((bytes + 16 * kThreads - 1) / (16 * kThreads)), .resident = resident};
    }

private:
    static std::size_t index(EngramStep step) { return static_cast<std::size_t>(step); }
    int device_;
    EngramExchangeArguments arguments_;
    std::vector<NativeCooperativeKernelAdmission> admitted_; ///< By EngramStep; empty in decode.
};
} // namespace

std::unique_ptr<const IEngramExchange> prepareCUDAEngramExchange(DeviceId device, const EngramExchangeArguments &arguments)
{
    return std::make_unique<const CUDAEngramExchange>(device, arguments);
}
} // namespace llaminar2::deepseek41
