/**
 * @file CUDANextNStepEntry.h
 * @brief Everything in front of the draft layer of one NextN step, as one cooperative launch.
 *
 * It resolves the predecessor token, normalizes its embedding and the residual streams, and projects [embedding | stream] on the joint matrix. As a row publisher,
 * a normalization and a projection of the whole BF16 matrix this took 89 us per step. Here the joint matrix is an eight-bit copy (CUDADeepSeekV4DraftHead.h): what
 * comes out only shapes proposals, and the target verifies each of them. The embedding half is computed once for all streams.
 */
#pragma once
#include "CUDADeepSeekV4DraftHead.h"
#include "backends/DeviceId.h"
#include "kernels/cuda/ops/CUDANextNInput.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace llaminar2::deepseek4
{
struct CUDANextNStepEntryBinding
{
    CUDANextNStepSource source;
    CUDANextNJoin join;            ///< One row, not counted. `output` is unused.
    CUDADraftHeadPlane joint;      ///< All columns of the joint matrix, width 2 * hidden.
    std::span<std::byte> exchange; ///< exchangeBytes(): the rounded rows on their way from the blocks that make them to all blocks.
    float *output = nullptr;       ///< [hc, hidden] trunk of the draft layer. May be the residual streams of the previous step.
};

class CUDANextNStepEntryProgram final
{
public:
    static constexpr int kStreams = 4;
    /** @return Whether the program has this shape. Everything else keeps its separate kernels. */
    [[nodiscard]] static constexpr bool admits(int hidden, int hc, TensorType embedding) noexcept
    {
        return hidden == CUDADraftHeadPlane::kMaxWidth && hc == kStreams && (embedding == TensorType::BF16 || embedding == TensorType::FP32);
    }
    [[nodiscard]] static constexpr std::size_t exchangeBytes() noexcept
    {
        constexpr std::size_t blocks = CUDADraftHeadPlane::kMaxWidth / CUDADraftHeadPlane::kBlock, rows = kStreams + 1;
        return blocks * rows * (CUDADraftHeadPlane::kBlock + sizeof(float));
    }
    /** @throws std::invalid_argument For an incomplete binding or a device that cannot hold the grid. */
    [[nodiscard]] static CUDANextNStepEntryProgram prepare(DeviceId device, const CUDANextNStepEntryBinding &binding, std::uint64_t generation);
    void record(void *stream, std::uint64_t generation) const;

private:
    struct Impl;
    explicit CUDANextNStepEntryProgram(std::shared_ptr<const Impl> impl);
    std::shared_ptr<const Impl> impl_;
};
} // namespace llaminar2::deepseek4
