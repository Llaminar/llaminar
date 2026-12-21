/**
 * @file CPUNemoChonkMegakernels.h
 * @brief CPU backend implementation of the NemoChonk persistent megakernel ABI.
 *
 * Implements exact FP32 / NativeQuantised arithmetic for all four NemoChonk
 * megakernel families (GDP P=3, NoPE Sparse MQA+DSA, Dense FFN & Latent
 * Shortcut MoE, and Head/MTP mix) using OpenMP physical-core parallelism.
 * Serves both production CPU execution and bit-exact GPU replay verification.
 */
#pragma once

#include "../../nemochonk/NemoChonkMegakernelABI.h"

namespace llaminar2::cpu::nemochonk
{
    void executeGDP(const llaminar2::nemochonk::GDPMegakernelInvocation &inv);
    void restoreGDPSnapshotRow(
        float *conv_state,
        const float *conv_snapshot,
        std::size_t conv_floats,
        float *ssm_state,
        const float *ssm_snapshot,
        std::size_t ssm_floats,
        int row);
    void executeMQADSA(const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv);
    void executeFFNMoE(const llaminar2::nemochonk::FFNMoEMegakernelInvocation &inv);
    void executeHeadMTP(const llaminar2::nemochonk::HeadMTPMegakernelInvocation &inv);
} // namespace llaminar2::cpu::nemochonk
