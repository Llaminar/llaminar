/**
 * @file CUDADeepSeekV4CountedHC.h
 * @brief Participant-local HC recording at explicit native collective boundaries.
 *
 * These record the original HC arithmetic against a device-owned live count,
 * without running compute during setup or owning an allocation.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4Kernels.h"

namespace llaminar2::deepseek4::cuda
{
    /** @brief Import the original HC read with one native CTA per live row. */
    void recordCountedHCRead(const HCReadArgs &args, void *stream);
    /** @brief Import the original HC write with one thread per live hidden column. */
    void recordCountedHCWrite(const HCWriteArgs &args, void *stream);
    /** @brief Import the original embedding expansion for just the live rows. */
    void recordCountedHCExpand(const HCExpandArgs &args, void *stream);
}
