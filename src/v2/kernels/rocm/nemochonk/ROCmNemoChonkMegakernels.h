/**
 * @file ROCmNemoChonkMegakernels.h
 * @brief Persistent cooperative per-layer ROCm/HIP megakernel launchers for NemoChonk.
 *
 * Backend-symmetric counterpart to CUDANemoChonkMegakernels.h targeting gfx906 (MI50)
 * and gfx1100 with 0B register spills, <=128 VGPRs (2 waves/SIMD on gfx906),
 * complete 20-codebook NativeQuantised + floating coverage, exact non-null hipStream_t,
 * full HIP graph capture compatibility, and 0-ULP MTP grouped verifier byte equivalence.
 */
#pragma once

#include "../../nemochonk/NemoChonkMegakernelABI.h"
#include <hip/hip_runtime.h>

namespace llaminar2::rocm::nemochonk
{
    void launchNemoChonkGDP(const llaminar2::nemochonk::GDPMegakernelInvocation &inv, hipStream_t stream);
    void launchNemoChonkGDPRestoreSnapshotRow(
        float *conv_state, const float *conv_snap, std::size_t conv_elems,
        float *ssm_state, const float *ssm_snap, std::size_t ssm_elems,
        int host_row, const int *device_row_ptr, int max_rows, hipStream_t stream);
    void launchNemoChonkMQADSA(const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv, hipStream_t stream);
    void launchNemoChonkFFNMoE(const llaminar2::nemochonk::FFNMoEMegakernelInvocation &inv, hipStream_t stream);
    void launchNemoChonkHeadMTP(const llaminar2::nemochonk::HeadMTPMegakernelInvocation &inv, hipStream_t stream);
} // namespace llaminar2::rocm::nemochonk
