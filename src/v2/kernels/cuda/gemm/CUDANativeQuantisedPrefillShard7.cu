/**
 * @file CUDANativeQuantisedPrefillShard7.cu
 * @brief CUDA NativeQuantised codebooks 17/19 and the exact device-counted Q8_0 committed suffix.
 */
#define LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD 7
#define LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD_SYMBOL(NAME) \
    LLAMINAR_CUDA_NATIVE_QUANTISED_PREFILL_SHARD_INDEXED_SYMBOL(NAME, 7)
#include "CUDANativeQuantisedPrefillShardImpl.cu.inc"

#include "CUDADSparkCommittedQ8Projection.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include <climits>
#include <limits>
#include <stdexcept>

namespace llaminar2::cuda
{
namespace
{
// One original resource-eligible BK64 specialization, not a second heuristic
// dispatcher. All row extents retain the original public-M1 arithmetic plan.
constexpr int q8Codebook = 19, bm = 64, bn = 128, wm = 4, wn = 2;
constexpr auto staging = prefill::PrefillStagingSchedule::RegisterDecode;
constexpr int tcThreads = wm * wn * 32, foldThreads = 256;

/** @return True only for the existing symmetric native Q8_0 payload/metadata representation. */
[[nodiscard]] bool isCommittedQ8Weight(const DeviceNativeQuantisedMatrixDesc &matrix) noexcept
{
    return matrix.valid() && matrix.codebook_id == q8Codebook && matrix.arithmeticPolicyCodebookId() == q8Codebook &&
        matrix.k % 32 == 0 && matrix.blocks_per_row == static_cast<unsigned>(matrix.k / 32) && matrix.metadata_layout == 0 &&
        !matrix.mins && !matrix.emins;
}

/** @brief Select only genuine live TC tiles behind their completed activation pack. */
__global__ void setCommittedQ8TCGrid(cudaGraphDeviceNode_t work, DSparkCommittedQ8Rows rows, unsigned columns, unsigned partitions)
{
    const int live = rows.liveRows();
    if (cudaGraphKernelNodeSetEnabled(work, live != 0) != cudaSuccess ||
        (live && cudaGraphKernelNodeSetGridDim(work, dim3((live + bm - 1) / bm, columns, partitions)) != cudaSuccess))
        __trap();
}

/** @brief Disable empty work and select the exact live interval of the ordered fold. */
__global__ void setCommittedQ8FoldGrid(cudaGraphDeviceNode_t work, DSparkCommittedQ8Rows rows, int n)
{
    const unsigned elements = static_cast<unsigned>(rows.liveRows() * n);
    if (cudaGraphKernelNodeSetEnabled(work, elements != 0) != cudaSuccess ||
        (elements && cudaGraphKernelNodeSetGridDim(work, dim3((elements + foldThreads - 1) / foldThreads)) != cudaSuccess))
        __trap();
}

/** @brief Reuse the ordinary ascending FP32 fold at the immutable retained plane pitch. */
__global__ void foldCommittedQ8Planes(const float *__restrict__ partials, float *__restrict__ output,
    DSparkCommittedQ8Rows rows, int n, int partitions)
{
    const int element = blockIdx.x * blockDim.x + threadIdx.x;
    if (element < rows.liveRows() * n)
        output[element] = ::llaminar2::cuda::canonicalKpartSum(partials, element, static_cast<std::size_t>(rows.physicalRows()) * n, partitions);
}

/** @brief Hand both private definitions to the existing native deferred owner at this exact frontier. */
void recordCommittedQ8Pair(cudaStream_t stream, void *producer, void **producerArgs, std::size_t producerArgCount,
    void *consumer, void **consumerArgs, dim3 definitionGrid, unsigned consumerThreads)
{
    cudaKernelNodeParams control{};
    control.func = producer;
    control.gridDim = dim3(1);
    control.blockDim = dim3(1);
    control.kernelParams = producerArgs;
    cudaKernelNodeParams work{};
    work.func = consumer;
    work.gridDim = definitionGrid;
    work.blockDim = dim3(consumerThreads);
    work.kernelParams = consumerArgs;
    const auto status = appendCUDADeferredKernelLaunch(stream, control, producerArgCount, work);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 DSpark Q8_0 projection needs an owned deferred CUDA definition: ") + cudaGetErrorString(status));
}
} // namespace

DSparkCommittedQ8Geometry DSparkCommittedQ8Schedule::quote(int n, int k, int pitch, int sms)
{
    // Native CUDA grid Y/Z are 16-bit. Y is the row count in pack and
    // the column tile count in TC; Z holds the existing canonical partitions.
    constexpr int maxCudaGridYZ = 65535;
    if (n <= 0 || n > maxCudaGridYZ * bn || k <= 0 || k % 32 || pitch <= 0 || pitch > maxCudaGridYZ || sms <= 0 ||
        pitch > INT_MAX / n || pitch > INT_MAX / k)
        throw std::invalid_argument("DeepSeek-V4 DSpark Q8_0 projection exceeds admitted CUDA grid or plane geometry");
    int ordered = 0, partitions = 0;
    if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(q8Codebook, n, k, sms, &ordered, &partitions) ||
        partitions <= 0 || partitions > maxCudaGridYZ || (ordered != 0 && ordered != 1) || (!ordered && partitions != 1))
        throw std::invalid_argument("DeepSeek-V4 DSpark Q8_0 projection cannot resolve the existing canonical M1 tree");
    const auto plane = static_cast<std::size_t>(pitch) * n;
    if (plane > std::numeric_limits<std::size_t>::max() / sizeof(float) / partitions)
        throw std::overflow_error("DeepSeek-V4 DSpark Q8_0 pitched partial extent overflow");
    return {partitions, ordered != 0, ordered && partitions > 1 ? plane * partitions : 0u};
}

DSparkCommittedQ8Schedule DSparkCommittedQ8Schedule::resolve(const DeviceNativeQuantisedMatrixDesc &weight, int pitch, int sms)
{
    if (!isCommittedQ8Weight(weight))
        throw std::invalid_argument("DeepSeek-V4 DSpark committed projection requires the original native Q8_0 representation");
    return DSparkCommittedQ8Schedule(weight, pitch, quote(weight.n, weight.k, pitch, sms));
}

bool DSparkCommittedQ8Schedule::matches(const DeviceNativeQuantisedMatrixDesc &matrix) const noexcept
{
    return isCommittedQ8Weight(matrix) && matrix.payload == matrix_.payload && matrix.scales == matrix_.scales &&
        matrix.n == matrix_.n && matrix.k == matrix_.k && matrix.source_identity_present == matrix_.source_identity_present &&
        matrix.source_codebook_id == matrix_.source_codebook_id && matrix.source_is_superblock == matrix_.source_is_superblock;
}

DSparkCommittedQ8TileOutput recordDSparkCommittedQ8Tiles(DSparkCommittedQ8Rows rows,
    const DSparkCommittedQ8Schedule &schedule, const DSparkCommittedQ8Contraction &operand, int device, void *stream)
{
    const auto native = static_cast<cudaStream_t>(stream);
    int current = -1;
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        cudaGetDevice(&current) != cudaSuccess || current != device || !schedule.matches(operand.weight) ||
        rows.physicalRows() != schedule.physicalRows() || !operand.quantized || !operand.scales || !operand.output)
        throw std::invalid_argument("DeepSeek-V4 DSpark Q8_0 projection lost its prepared matrix or owning CUDA stream");
    int n = operand.weight.n, k = operand.weight.k;
    const auto pitch = static_cast<std::size_t>(rows.physicalRows());
    const auto requiredPartials = schedule.partialElements();
    if (operand.quantizedElements < pitch * k || operand.scaleElements < pitch * (k / 32) ||
        operand.outputElements < pitch * n || (requiredPartials && (!operand.partials || operand.partialElements < requiredPartials)))
        throw std::invalid_argument("DeepSeek-V4 DSpark Q8_0 projection has incomplete pitched arena/workspace intervals");
    if (requiredPartials)
    {
        const auto out = reinterpret_cast<std::uintptr_t>(operand.output);
        const auto partial = reinterpret_cast<std::uintptr_t>(operand.partials);
        if (out <= partial ? partial - out < pitch * n * sizeof(float) : out - partial < requiredPartials * sizeof(float))
            throw std::invalid_argument("DeepSeek-V4 DSpark Q8_0 pitched partials alias the finalized output");
    }

    auto *quantized = operand.quantized;
    auto *payload = operand.weight.payload;
    auto metadata = prefillMetadataPlanes<q8Codebook>({.primary = static_cast<const std::uint16_t *>(operand.weight.scales)});
    auto *destination = requiredPartials ? operand.partials : operand.output;
    auto *scales = operand.scales;
    const std::int32_t *sums = nullptr;
    const float *existing = nullptr, *bias = nullptr;
    float alpha = 1.f, beta = 0.f;
    int partitions = schedule.partitions(), ordered = schedule.ordered();
    prefill::CanonicalM1PartitionGeometry serial{.count = partitions, .blocks_per_partition = (k / 32 + partitions - 1) / partitions};
    void *tcArgs[]{&quantized, &payload, &metadata, &destination, &scales, &sums, &existing, &bias,
        &rows, &n, &k, &alpha, &beta, &serial, &ordered};
    unsigned columnTiles = (static_cast<unsigned>(n) + bn - 1) / bn;
    unsigned gridPartitions = requiredPartials ? partitions : 1;
    cudaGraphDeviceNode_t tcHandle{};
    void *tcControl[]{&tcHandle, &rows, &columnTiles, &gridPartitions};
    const auto emitTC = [&]<bool Split>() {
        constexpr int minBlocks = densePrefillMinBlocksHint<q8Codebook, bm, bn, wm, wn, Split>();
        static_assert(densePrefillTileIsResourceEligible<q8Codebook>(
            prefill_host::TileId::T64x128_w4x2, Split, staging));
        recordCommittedQ8Pair(native, reinterpret_cast<void *>(setCommittedQ8TCGrid), tcControl,
            sizeof(tcControl) / sizeof(*tcControl),
            reinterpret_cast<void *>(prefill::nativeQuantisedTC_BK64<q8Codebook, bm, bn, wm, wn,
                2, Split, tcThreads, minBlocks, staging, DSparkCommittedQ8Rows>),
            tcArgs, dim3(1, columnTiles, gridPartitions), tcThreads);
    };
    if (requiredPartials) emitTC.template operator()<true>();
    else emitTC.template operator()<false>();
    return {destination, static_cast<int>(gridPartitions)};
}

void recordDSparkCommittedQ8Contraction(DSparkCommittedQ8Rows rows, const DSparkCommittedQ8Schedule &schedule,
    const DSparkCommittedQ8Contraction &operand, int device, void *stream)
{
    auto tiles = recordDSparkCommittedQ8Tiles(rows, schedule, operand, device, stream);
    if (tiles.planes == 1) return;
    int n = operand.weight.n;
    cudaGraphDeviceNode_t foldHandle{};
    auto *output = operand.output;
    void *foldControl[]{&foldHandle, &rows, &n};
    void *foldArgs[]{&tiles.data, &output, &rows, &n, &tiles.planes};
    recordCommittedQ8Pair(static_cast<cudaStream_t>(stream), reinterpret_cast<void *>(setCommittedQ8FoldGrid), foldControl,
        sizeof(foldControl) / sizeof(*foldControl), reinterpret_cast<void *>(foldCommittedQ8Planes), foldArgs, dim3(1), foldThreads);
}
} // namespace llaminar2::cuda
