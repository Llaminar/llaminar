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
#include "../../../execution/moe/CpuRoutedExpertStoragePolicy.h"
#include "../attention/CPUPagedRows.h"

#include <memory>
#include <span>
#include <vector>

namespace llaminar2
{
    class CpuRoutedExpertStorageCache;
}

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

    /**
     * @brief Exact pre-mixer shortcut routing handoff between layer L's mixer and FFN/MoE stage.
     *
     * Because NemoChonk's Latent Shortcut MoE routes on `shortcut` (computed at the start of
     * GDP / MQA+DSA before the mixer runs), computing exact router top-K there launches 100%
     * exact SSD expert prefetch behind the entire mixer + shared-expert compute window and
     * avoids recomputing the router GEMM in the FFN/MoE stage.
     */
    struct CPUShortcutRouteHandoff
    {
        int layer_idx = -1;
        int rows = 0;
        int top_k = 0;
        bool valid = false;
        std::vector<int> expert_ids;     ///< [rows * top_k] exact selected expert IDs.
        std::vector<float> expert_weights; ///< [rows * top_k] exact normalized * scale weights.
    };

    /** @brief Optional CPU exact-shortcut SSD prefetch context for GDP / MQA+DSA mixer stages. */
    struct CPUShortcutPrefetchContext
    {
        CpuRoutedExpertStorageCache *storage_cache = nullptr;
        CPUShortcutRouteHandoff *handoff = nullptr;
        int layer_idx = -1;
        CpuRoutedExpertAccessPhase access_phase = CpuRoutedExpertAccessPhase::Decode;
        llaminar2::nemochonk::MatrixDesc router_w{};
        const float *router_bias = nullptr;
        int num_experts = 0;
        int top_k = 0;
        float expert_scale = 3.16f;
        bool expert_norm = true;
        bool router_bias_on_logits = false;
    };

    /** @brief Optional CPU SSD expert storage + H-OPT context for FFN/MoE stage. */
    struct CPUFFNMoEStorageContext
    {
        CpuRoutedExpertStorageCache *storage_cache = nullptr;
        CPUShortcutRouteHandoff *handoff = nullptr;
        int layer_idx = -1;
        int next_moe_layer_idx = -1;
        CpuRoutedExpertAccessPhase access_phase = CpuRoutedExpertAccessPhase::Decode;
    };

    /** @brief The invocation's own state banks hold the only request. */
    void executeGDP(
        const llaminar2::nemochonk::GDPMegakernelInvocation &inv,
        const CPUShortcutPrefetchContext *shortcut_prefetch = nullptr);
    /** @brief The rows of every request advance its own state; the state banks of @p inv are not used. */
    void executeGDP(
        const llaminar2::nemochonk::GDPMegakernelInvocation &inv,
        std::span<const GDPRequest> requests,
        const CPUShortcutPrefetchContext *shortcut_prefetch = nullptr);
    void restoreGDPSnapshotRow(
        float *conv_state,
        const float *conv_snapshot,
        std::size_t conv_floats,
        float *ssm_state,
        const float *ssm_snapshot,
        std::size_t ssm_floats,
        int row);
    /** @brief The invocation's own state banks hold the only request. */
    void executeMQADSA(
        const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv,
        const CPUShortcutPrefetchContext *shortcut_prefetch = nullptr);
    /** @brief The rows of every request attend to its own history; the state banks of @p inv are not used. */
    void executeMQADSA(
        const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv,
        std::span<const MQARequest> requests,
        const CPUShortcutPrefetchContext *shortcut_prefetch = nullptr);
    void executeFFNMoE(
        const llaminar2::nemochonk::FFNMoEMegakernelInvocation &inv,
        const CPUFFNMoEStorageContext *storage_ctx = nullptr);
    void executeHeadMTP(const llaminar2::nemochonk::HeadMTPMegakernelInvocation &inv);
} // namespace llaminar2::cpu::nemochonk
