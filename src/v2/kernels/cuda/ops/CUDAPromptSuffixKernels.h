/**
 * @file CUDAPromptSuffixKernels.h
 * @brief Explicit-stream CUDA entry points for device-resident H-14 prompt-suffix automaton.
 */

#pragma once

#include <cstdint>

extern "C"
{
    /**
     * @brief Post-admission initialization on CUDA: appends optional leading
     *        condition token `T_0` (when `AlreadyCommitted`) and initializes
     *        per-slot neural predicates for Transaction 0.
     */
    bool cudaOps_initialize_prompt_suffix_after_admission(
        void *sam_base_ptr,
        const int32_t *first_condition_token_device,
        const int *generation_control_device,
        int32_t *draft_tokens_device,
        int draft_token_capacity,
        int append_first_condition_token,
        int is_continue_response,
        int allow_initial_probe,
        int initial_draft_depth,
        int device_idx,
        void *stream);

    /**
     * @brief Captured per-transaction commit + Track 77C/D gate update + next-tx
     *        suffix probe on CUDA (`1` block × `1` thread, `0 B` spills).
     */
    bool cudaOps_commit_and_probe_prompt_suffix(
        void *sam_base_ptr,
        const int32_t *response_tokens_device,
        int response_token_capacity,
        const int *generation_control_device,
        const int *outcome_meta_device,
        int32_t *draft_tokens_device,
        int draft_token_capacity,
        int device_idx,
        void *stream);
}
