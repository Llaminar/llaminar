/**
 * @file CUDADeepSeekV4SpeculativeBankPublish.cu
 * @brief Exact-width CUDA packing and device-sized publication of tentative DeepSeek-V4 records.
 *
 * Slot and pool coordinates come from the original controller receipt. A
 * scan of actual surviving copy tiles sets the retained work node's grid;
 * neither an empty bank nor an empty commit submits a copy CTA.
 */
#include "CUDADeepSeekV4VerifierRawPack.cuh"
#include "../../../backends/cuda/CUDADeferredKernelLaunch.h"
#include "../../deepseek4/DeepSeekV4SpeculativeBankPublish.h"
#include "../../deepseek4/DeepSeekV4VerifierSparseAttention.h"

#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2::deepseek4
{
namespace
{
constexpr unsigned kWordsPerBlock = kDeepSeekV4VerifierBankCopyTileWords;
constexpr unsigned kRawPackThreads = 128; ///< Four coalesced warp owners of independent 64-value scale groups.
static_assert(kFP8BlockSize == 64);

/** @brief Standalone original CUDA replay of the exact pending raw codec. */
__global__ void packPendingRaw(DeepSeekV4CUDAVerifierPackRaw a)
{
    cuda_detail::packPendingRawRow<kRawPackThreads>(a, blockIdx.x);
}

#if CUDART_VERSION >= 13000
/** @brief Bound device-owned receipt coordinates before they can address a physical native row. */
__device__ bool withinBank(DeepSeekV4VerifierCopyRun run, const DeepSeekV4VerifierBankDescriptor &bank)
{
    return run.rows >= 0 && run.sourceRow >= 0 && run.destinationRow >= 0 &&
        run.rows <= bank.pendingCapacityRows - run.sourceRow && run.rows <= bank.committedCapacityRows - run.destinationRow;
}

/** @brief Resolve live runs and set the one exact copy grid. Metadata work is bounded by the admitted inventory. */
__global__ void prepareAcceptedBankWork(cudaGraphDeviceNode_t work, DeepSeekV4CUDACommitBanks a)
{
    const int verifierRows = *a.verifierRows, commit = *a.acceptedInputRows;
    const auto frame = DeepSeekV4VerifierFrame::fromFrontier(*a.originalFrontier, verifierRows,
        a.geometry.contextLimit, a.geometry.rawWindow);
    if (!frame.admitsCommit(commit) || verifierRows > a.geometry.maxVerifierRows) __trap();
    using Scan = cub::BlockScan<unsigned, kWordsPerBlock, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ typename Scan::TempStorage scan;
    unsigned completedTiles = 0;
    for (std::size_t base = 0; base < static_cast<std::size_t>(a.bankCount); base += kWordsPerBlock)
    {
        const std::size_t slot = base + threadIdx.x;
        unsigned tiles = 0;
        DeepSeekV4VerifierCopyRuns runs{};
        if (slot < static_cast<std::size_t>(a.bankCount) && commit > 0)
        {
            const auto &bank = a.banks[slot];
            runs = frame.copyRuns(bank.bank, bank.ratio, commit);
            if (!withinBank(runs.first, bank) || !withinBank(runs.second, bank)) __trap();
            const auto words = static_cast<std::uint64_t>(runs.first.rows + runs.second.rows) * bank.wordsPerRecord;
            if (words) tiles = static_cast<unsigned>(1 + (words - 1) / kWordsPerBlock);
        }
        unsigned prefix = 0, batchTiles = 0;
        Scan(scan).ExclusiveSum(tiles, prefix, batchTiles);
        if (slot < static_cast<std::size_t>(a.bankCount)) a.schedule[slot] = {runs, completedTiles + prefix + tiles};
        completedTiles += batchTiles;
        // Scan temporary storage is shared across arbitrarily many admitted banks.
        __syncthreads();
    }
    if (threadIdx.x == 0 &&
        (cudaGraphKernelNodeSetEnabled(work, completedTiles != 0) != cudaSuccess ||
         (completedTiles != 0 && cudaGraphKernelNodeSetGridDim(work, dim3(completedTiles)) != cudaSuccess)))
        __trap();
}

/** @brief Copy one coalesced live word tile, crossing a ring wrap only at the two proven run boundaries. */
__global__ void publishAcceptedBanks(DeepSeekV4CUDACommitBanks a)
{
    __shared__ unsigned firstTile;
    __shared__ int owner;
    if (threadIdx.x == 0)
    {
        // Upper-bound skips every empty descriptor. No CTA can be assigned a
        // wholly inactive tile, including after an earlier larger replay.
        int lo = 0, hi = a.bankCount;
        while (lo < hi)
        {
            const int mid = lo + (hi - lo) / 2;
            if (blockIdx.x < a.schedule[mid].endBlock) hi = mid;
            else lo = mid + 1;
        }
        if (lo == a.bankCount || gridDim.x != a.schedule[a.bankCount - 1].endBlock) __trap();
        firstTile = lo == 0 ? 0 : a.schedule[lo - 1].endBlock;
        owner = lo;
    }
    __syncthreads();
    const auto &bank = a.banks[owner];
    const auto runs = a.schedule[owner].runs;
    const auto i = static_cast<std::uint64_t>(blockIdx.x - firstTile) * kWordsPerBlock + threadIdx.x;
    const auto row = i / static_cast<unsigned>(bank.wordsPerRecord);
    if (row >= static_cast<unsigned>(runs.first.rows + runs.second.rows)) return;
    const auto word = i % static_cast<unsigned>(bank.wordsPerRecord);
    const bool wrapped = row >= static_cast<unsigned>(runs.first.rows);
    const auto run = wrapped ? runs.second : runs.first;
    const auto localRow = wrapped ? row - runs.first.rows : row;
    bank.committed[(run.destinationRow + localRow) * bank.wordsPerRecord + word] =
        bank.pending[(run.sourceRow + localRow) * bank.wordsPerRecord + word];
}
#endif
} // namespace

void runCUDADeepSeekV4VerifierPackRaw(const DeepSeekV4CUDAVerifierPackRaw &a, void *stream)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 verifier raw packing requires an exact non-default CUDA stream");
    if (a.rows <= 0 || !a.format.valid() || a.format.headDim > kMaxHeadDim || !a.currentKeys || !a.pendingRaw)
        throw std::invalid_argument("DeepSeek-V4 verifier raw packing requires exact live rows and original packed format");
    const auto input = reinterpret_cast<std::uintptr_t>(a.currentKeys), output = reinterpret_cast<std::uintptr_t>(a.pendingRaw);
    const auto inputBytes = static_cast<std::uint64_t>(a.rows) * a.format.headDim * sizeof(float);
    const auto outputBytes = static_cast<std::uint64_t>(a.rows) * a.format.entryBytes();
    constexpr auto addressMax = std::numeric_limits<std::uintptr_t>::max();
    if (input % alignof(float) || inputBytes > addressMax - input || outputBytes > addressMax - output ||
        (input < output + outputBytes && output < input + inputBytes))
        throw std::invalid_argument("DeepSeek-V4 verifier raw packing must own a disjoint pending byte interval");
    packPendingRaw<<<a.rows, kRawPackThreads, 0, native>>>(a);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 verifier raw packing: ") + cudaGetErrorString(error));
}

void runCUDADeepSeekV4SpeculativeBankPublish(const DeepSeekV4CUDACommitBanks &a, void *stream)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 verifier commit requires an exact non-default CUDA stream");
    if (a.geometry.rawWindow <= 1 || a.geometry.maxVerifierRows <= 0 ||
        a.geometry.maxVerifierRows > a.geometry.contextLimit || a.bankCount <= 0)
        throw std::invalid_argument("DeepSeek-V4 verifier commit requires admitted geometry and bank regions");
    const auto extent = [](const void *p, std::size_t bytes, std::size_t align) {
        const auto begin = reinterpret_cast<std::uintptr_t>(p);
        if (!p || begin % align || bytes > std::numeric_limits<std::uintptr_t>::max() - begin)
            throw std::invalid_argument("DeepSeek-V4 verifier commit has a missing native table, scratch or receipt");
        return std::pair{begin, begin + bytes};
    };
    const auto count = static_cast<std::size_t>(a.bankCount);
    const std::array metadata{
        extent(a.banks, count * sizeof(*a.banks), alignof(DeepSeekV4VerifierBankDescriptor)),
        extent(a.schedule, count * sizeof(*a.schedule), alignof(DeepSeekV4VerifierBankScheduleEntry)),
        extent(a.originalFrontier, sizeof(std::int32_t), alignof(std::int32_t)),
        extent(a.verifierRows, sizeof(std::int32_t), alignof(std::int32_t)),
        extent(a.acceptedInputRows, sizeof(std::int32_t), alignof(std::int32_t))};
    for (std::size_t i = 0; i < metadata.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (metadata[i].first < metadata[j].second && metadata[j].first < metadata[i].second)
                throw std::invalid_argument("DeepSeek-V4 verifier commit control/scratch allocations overlap");
#if CUDART_VERSION >= 13000
    auto args = a;
    cudaGraphDeviceNode_t unbound{};
    void *controlArgs[]{&unbound, &args};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(prepareAcceptedBankWork);
    control.gridDim = dim3(1);
    control.blockDim = dim3(kWordsPerBlock);
    control.kernelParams = controlArgs;
    void *workArgs[]{&args};
    cudaKernelNodeParams work{};
    work.func = reinterpret_cast<void *>(publishAcceptedBanks);
    work.gridDim = dim3(1); // Definition only: the owning device chooses an exact prefix of actual tiles.
    work.blockDim = dim3(kWordsPerBlock);
    work.kernelParams = workArgs;
    const auto error = appendCUDADeferredKernelLaunch(native, control, std::size(controlArgs), work);
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 verifier bank publication needs an owned CUDA 13 live-launch capture: ") +
                                 cudaGetErrorString(error));
#else
    throw std::runtime_error("DeepSeek-V4 verifier bank publication requires CUDA 13 device-updatable graphs");
#endif
}
} // namespace llaminar2::deepseek4
