/**
 * @file CUDADeepSeekV41EngramExchange.cu
 * @brief CUDA half of the n-gram exchange: two one-block launches around the CPU worker's copy.
 *
 * Mapped memory is touched for live words only. A payload writer fences before the release of its publication word; an acquired
 * publication precedes every read of its payload.
 */
#include "kernels/common/SamplingMath.h"
#include "kernels/deepseek41/DeepSeekV41EngramExchange.h"

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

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
        auto &state = *a.state;
        const std::uint64_t generation = *a.generation;
        if (generation == 0 || state.issuedSequence != state.consumedSequence) __trap();
        const std::uint64_t sequence = ++state.issuedSequence;
        state.generation = generation;
        state.idCount = static_cast<std::uint64_t>(rows);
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
    if (threadIdx.x == 0)
    {
        const std::uint64_t start = nanoseconds(), issued = a.state->issuedSequence;
        while ((acquired = acquire(&a.channel.completion->publication)) < issued && nanoseconds() - start < kTimeoutNanoseconds) __nanosleep(256);
    }
    __syncthreads();
    if (threadIdx.x < protocol::kLookupCompletionLiveBytes / 8) words[threadIdx.x] = __ldcv(reinterpret_cast<const std::uint64_t *>(a.channel.completion) + threadIdx.x);
    __syncthreads();
    if (threadIdx.x == 0)
    {
        auto &state = *a.state;
        const auto status = acquired < state.issuedSequence
            ? protocol::ImmutableLookupStatus::TimedOut
            : protocol::ImmutableLookupProtocol::validateCompletion(*reinterpret_cast<const protocol::ImmutableLookupCompletion *>(words), acquired, state.issuedSequence,
                                                                    state.generation, a.channel.table, state.idCount, a.channel.rowBytes);
        state.status = static_cast<std::uint64_t>(status);
        arrived = status == protocol::ImmutableLookupStatus::Success;
        if (!arrived)
        {
            *a.healthy = 0;
            *a.error = static_cast<int>(sampling_math::DeviceGenerationError::ImmutableStorageFailure);
        }
    }
    __syncthreads();
    // After a failure the grid behind still runs; it must not read what an earlier step left.
    const auto count = static_cast<std::size_t>(a.hash.rows()) * a.channel.rowBytes / 4;
    auto *const target = reinterpret_cast<std::uint32_t *>(a.nativeRows);
    const auto *const source = reinterpret_cast<const std::uint32_t *>(a.channel.nativeRows);
    for (std::size_t word = threadIdx.x; word < count; word += kThreads) target[word] = arrived ? __ldcv(source + word) : 0u;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
    {
        a.state->consumedSequence = a.state->issuedSequence;
        release(&a.channel.acknowledgement->consumedSequence, a.state->consumedSequence);
    }
}

class CUDAEngramExchange final : public IEngramExchange
{
public:
    CUDAEngramExchange(DeviceId device, const EngramExchangeArguments &arguments) : device_(device.ordinal), arguments_(arguments) {}
    void request(void *stream) const override { launch(&requestEngramRows, stream); }
    void receive(void *stream) const override { launch(&receiveEngramRows, stream); }

private:
    void launch(void (*kernel)(EngramExchangeArguments), void *stream) const
    {
        int current = -1;
        if (reinterpret_cast<std::uintptr_t>(stream) <= 2 || cudaGetDevice(&current) != cudaSuccess || current != device_)
            throw std::invalid_argument("DeepSeek-V4.1 n-gram exchange needs its own device and an explicit stream");
        kernel<<<1, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(arguments_);
        if (const auto status = cudaGetLastError(); status != cudaSuccess)
            throw std::runtime_error(std::string("DeepSeek-V4.1 n-gram exchange: ") + cudaGetErrorString(status));
    }
    int device_;
    EngramExchangeArguments arguments_;
};
} // namespace

std::unique_ptr<const IEngramExchange> prepareCUDAEngramExchange(DeviceId device, const EngramExchangeArguments &arguments)
{
    return std::make_unique<const CUDAEngramExchange>(device, arguments);
}
} // namespace llaminar2::deepseek41
