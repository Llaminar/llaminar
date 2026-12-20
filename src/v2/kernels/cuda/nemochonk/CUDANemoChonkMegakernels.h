/**
 * @file CUDANemoChonkMegakernels.h
 * @brief Persistent cooperative per-layer CUDA megakernel launchers for NemoChonk.
 *
 * Every launcher requires an explicit non-null `cudaStream_t`, performs zero
 * allocations/syncs/host transfers, is 100% CUDA-graph capturable, compiles
 * with 0B register spills across all shipping CUDA architectures, supports all
 * 20+ NativeQuantised codebooks + floating weights, and enforces 0-ULP serial
 * row byte equivalence for MTP grouped verification (`M = 1..16`).
 */
#pragma once

#include "../../nemochonk/NemoChonkMegakernelABI.h"

namespace llaminar2::cuda::nemochonk
{
    /** @brief Initialize device-symbol IQ2/IQ3/IQ1 lookup tables once per CUDA device outside graph capture. */
    void ensureIQTablesInitialized(int device_ordinal);

    void launchNemoChonkGDP(const llaminar2::nemochonk::GDPMegakernelInvocation &inv, void *stream);
    void launchNemoChonkGDPRestoreSnapshotRow(
        float *conv_state, const float *conv_snap, std::size_t conv_elems,
        float *ssm_state, const float *ssm_snap, std::size_t ssm_elems,
        int host_row, const int *device_row_ptr, int max_rows, void *stream);
    void launchNemoChonkMQADSA(const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv, void *stream);
    void launchNemoChonkFFNMoE(const llaminar2::nemochonk::FFNMoEMegakernelInvocation &inv, void *stream);
    void launchNemoChonkHeadMTP(const llaminar2::nemochonk::HeadMTPMegakernelInvocation &inv, void *stream);
} // namespace llaminar2::cuda::nemochonk
