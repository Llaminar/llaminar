/** @file CUDADeepSeekV4VerifierUndo.cuh
 * @brief Device copies between the committed attention state of a layer and the bank of DeepSeekV4VerifierUndo.h.
 * All threads of the calling block take part. The caller joins them afterwards.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4VerifierUndo.h"
#include <cuda_runtime.h>

namespace llaminar2::deepseek4::cuda::verifier_undo
{
    __device__ __forceinline__ void copyWords(std::uint32_t *to, const std::uint32_t *from, unsigned words)
    {
        for (unsigned i = threadIdx.x; i < words; i += blockDim.x) to[i] = from[i];
    }
    /** @tparam Save true: state to bank, false: bank to state. @param position Position of the row whose slots are copied. @param seat Its seat (zero for one request). */
    template <bool Save>
    __device__ __forceinline__ void copyRow(const VerifierUndoLayer &u, std::uint32_t *image, unsigned position, unsigned seat = 0u)
    {
        const auto move = [&](void *state, unsigned words) {
            auto *const live = static_cast<std::uint32_t *>(state);
            if constexpr (Save) copyWords(image, live, words);
            else copyWords(live, image, words);
            image += words;
        };
        move(u.ring + (std::size_t(seat) * u.window + std::size_t(position % u.window)) * u.entryBytes, u.entryBytes / 4u);
        image += ((u.entryBytes + 15u) / 16u * 16u - u.entryBytes) / 4u;
        if (u.attentionKV)
        {
            const auto slot = (std::size_t(seat) * u.attentionRows + std::size_t(position % u.attentionRows)) * u.attentionWidth;
            move(u.attentionKV + slot, u.attentionWidth);
            move(u.attentionScore + slot, u.attentionWidth);
        }
        if (u.indexerKV)
        {
            const auto slot = (std::size_t(seat) * u.indexerRows + std::size_t(position % u.indexerRows)) * u.indexerWidth;
            move(u.indexerKV + slot, u.indexerWidth);
            move(u.indexerScore + slot, u.indexerWidth);
        }
    }
    /** @brief Keep what row @p row of a forward will replace. @param position The position of that row. @param seat Its seat (zero for one request). */
    __device__ __forceinline__ void save(const VerifierUndoLayer &u, unsigned row, unsigned position, unsigned seat = 0u)
    {
        auto *const image = reinterpret_cast<std::uint32_t *>(u.saved + std::size_t(row) * u.stride());
        if (!threadIdx.x)
        {
            image[0] = position;
            image[1] = seat;
        }
        copyRow<true>(u, image + 4, position, seat);
    }
    /** @brief Write back what row @p row replaced. The position and seat are those that save() recorded. */
    __device__ __forceinline__ void restore(const VerifierUndoLayer &u, unsigned row)
    {
        auto *const image = reinterpret_cast<std::uint32_t *>(u.saved + std::size_t(row) * u.stride());
        copyRow<false>(u, image + 4, image[0], image[1]);
    }
}
