/** @file CUDADeepSeekV4RowArguments.cuh
 * @brief Store the argument images of the rows of a grouped forward in device memory.
 *
 * A kernel for several rows and layers reads its argument images from a table instead of its launch parameters. The table is written once, when the
 * program is prepared, by small launches on the stream that later runs the program. Nothing here runs inside a captured graph.
 */
#pragma once
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>
#include <type_traits>

namespace llaminar2::deepseek4::cuda::row_arguments
{
    /** @brief A piece of an image, small enough for the parameters of a launch. */
    struct Words
    {
        std::uint64_t word[64];
    };
    namespace
    {
        __global__ void storeWords(Words words, std::uint64_t *to, unsigned count)
        {
            for (unsigned i = threadIdx.x; i < count; i += blockDim.x) to[i] = words.word[i];
        }
    }
    /**
     * @brief Enqueue the copy of one image.
     * @param to Device memory for the image, aligned to eight bytes.
     * @throws std::runtime_error When a launch cannot be enqueued.
     */
    template <class Image>
    inline void store(const Image &image, Image *to, void *stream)
    {
        static_assert(sizeof(Image) % sizeof(std::uint64_t) == 0 && std::is_trivially_copyable_v<Image>);
        for (std::size_t offset = 0; offset < sizeof(Image); offset += sizeof(Words))
        {
            Words words{};
            const auto bytes = sizeof(Image) - offset < sizeof(Words) ? sizeof(Image) - offset : sizeof(Words);
            std::memcpy(&words, reinterpret_cast<const char *>(&image) + offset, bytes);
            storeWords<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(words, reinterpret_cast<std::uint64_t *>(to) + offset / sizeof(std::uint64_t),
                                                                       static_cast<unsigned>(bytes / sizeof(std::uint64_t)));
            if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 rows: an argument image could not be stored");
        }
    }
}
