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
#include "../attention/CPUPagedRows.h"

#include <span>

namespace llaminar2::cpu::nemochonk
{
    /** @brief Consecutive rows of one request in a step, and its recurrent state. */
    struct GDPRequest
    {
        int first_row = 0, rows = 0;
        float *conv_state = nullptr; ///< [3, local channels] before the first row, updated in place.
        float *ssm_state = nullptr;  ///< [local heads, d_k, d_v], updated in place.
    };
    /** @brief Consecutive rows of one request in a step, and its attention state. */
    struct MQARequest
    {
        int first_row = 0, rows = 0;
        CPUPagedRows key, value, index; ///< One row per token; the fresh ones belong to this step.
    };

    /** @brief The invocation's own state banks hold the only request. */
    void executeGDP(const llaminar2::nemochonk::GDPMegakernelInvocation &inv);
    /** @brief The rows of every request advance its own state; the state banks of @p inv are not used. */
    void executeGDP(const llaminar2::nemochonk::GDPMegakernelInvocation &inv, std::span<const GDPRequest> requests);
    void restoreGDPSnapshotRow(
        float *conv_state,
        const float *conv_snapshot,
        std::size_t conv_floats,
        float *ssm_state,
        const float *ssm_snapshot,
        std::size_t ssm_floats,
        int row);
    /** @brief The invocation's own state banks hold the only request. */
    void executeMQADSA(const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv);
    /** @brief The rows of every request attend to its own history; the state banks of @p inv are not used. */
    void executeMQADSA(const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv, std::span<const MQARequest> requests);
    void executeFFNMoE(const llaminar2::nemochonk::FFNMoEMegakernelInvocation &inv);
    void executeHeadMTP(const llaminar2::nemochonk::HeadMTPMegakernelInvocation &inv);
} // namespace llaminar2::cpu::nemochonk
