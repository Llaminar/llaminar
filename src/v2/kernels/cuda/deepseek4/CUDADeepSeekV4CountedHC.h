/**
 * @file CUDADeepSeekV4CountedHC.h
 * @brief Participant-local HC recording at explicit native collective boundaries.
 *
 * These record the original HC arithmetic against a device-owned live count,
 * without running compute during setup or owning an allocation.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <span>

namespace llaminar2::deepseek4::cuda
{
    /** @brief Import the original HC read with one native CTA per live row. */
    void recordCountedHCRead(const HCReadArgs &args, void *stream);
    /** @brief Import the original HC write with one thread per live hidden column. */
    void recordCountedHCWrite(const HCWriteArgs &args, void *stream);
    /** @brief One layer's lane-mean slice in the preallocated row-major target feature bank. */
    struct DSparkHCTape
    {
        std::span<float> bank; ///< Whole [retainedRows, layers, hidden] bank; only this ordinal is written.
        int retainedRows; ///< Exact retained bound, not a second live-count authority.
        int layers;
        int ordinal;
    };

    /**
     * @brief Publish the original in-place HC output and its compact draft slice in the same native kernel.
     * @param args Original target operands, including either the device live count or an exact static width.
     * @param tape Exact bank and ordinal; fixed-width verification must retain all rows.
     * @param stream Explicit original CUDA stream. The device-counted variant requires active owned recording.
     */
    void recordDSparkHCWrite(const HCWriteArgs &args, DSparkHCTape tape, void *stream);

    /** @brief Import the original embedding expansion for just the live rows. */
    void recordCountedHCExpand(const HCExpandArgs &args, void *stream);
}
