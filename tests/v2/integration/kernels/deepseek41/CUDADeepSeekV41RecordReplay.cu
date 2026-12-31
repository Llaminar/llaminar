/**
 * @file CUDADeepSeekV41RecordReplay.cu
 * @brief Runs the grids' record and rotation code on given head vectors, one warp per vector.
 */
#include "kernels/cuda/deepseek41/CUDADeepSeekV41Tiles.cuh"

#include <stdexcept>

namespace llaminar2::deepseek41::cuda_grid
{
namespace
{
/** @brief [vectors, Dim] values -> records; @p values receives what a reader of the record sees, or the unchanged input for the compressed record. */
template <int Dim, int Record> __global__ void packVectors(float *values, std::uint8_t *records, int bytes, int vectors)
{
    const int vector = static_cast<int>(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (vector >= vectors) return;
    HeadVector<Dim> x;
    x.load(values + static_cast<std::size_t>(vector) * Dim);
    std::uint8_t *record = records + static_cast<std::size_t>(vector) * bytes;
    if constexpr (Record == 0) x.roundWindow(record);
    else if constexpr (Record == 1) x.packCompressed(record);
    else x.roundIndex(record);
    x.store(values + static_cast<std::size_t>(vector) * Dim);
}
__global__ void cosines(const float *angles, float *cosine, float *sine, int count)
{
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < count; i += static_cast<int>(gridDim.x * blockDim.x))
    {
        const float2 turn = cosineSine(angles[i]);
        cosine[i] = turn.x;
        sine[i] = turn.y;
    }
}
} // namespace

void replayRecords(int dim, int record, float *values, std::uint8_t *records, int bytes, int vectors, void *stream)
{
    const auto run = [&](auto kernel) { kernel<<<(vectors + 7) / 8, 256, 0, static_cast<cudaStream_t>(stream)>>>(values, records, bytes, vectors); };
    if (dim == 512 && record == 0) run(packVectors<512, 0>);
    else if (dim == 512 && record == 1) run(packVectors<512, 1>);
    else if (dim == 128 && record == 2) run(packVectors<128, 2>);
    else throw std::invalid_argument("no such record");
}
void replayCosines(const float *angles, float *cosine, float *sine, int count, void *stream)
{
    cosines<<<256, 256, 0, static_cast<cudaStream_t>(stream)>>>(angles, cosine, sine, count);
}
} // namespace llaminar2::deepseek41::cuda_grid
