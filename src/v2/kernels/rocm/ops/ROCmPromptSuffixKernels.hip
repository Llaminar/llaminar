/**
 * @file ROCmPromptSuffixKernels.hip
 * @brief Zero-spill, explicit-stream ROCm kernels for device-resident H-14
 *        prompt-suffix automaton commit, Track 77C/D gate update, and probing.
 */

#include <hip/hip_runtime.h>
#include <cstdio>

#include "ROCmPromptSuffixKernels.h"
#include "kernels/common/DeviceMTPPromptSuffixMath.h"
#include "backends/rocm/HipDeviceGuard.h"

namespace
{
    __global__ void __launch_bounds__(64, 1)
    rocm_initialize_prompt_suffix_after_admission_kernel(
        void *sam_base_ptr,
        const int32_t *__restrict__ first_condition_token_device,
        const int *__restrict__ generation_control_device,
        int32_t *__restrict__ draft_tokens_device,
        int draft_token_capacity,
        int append_first_condition_token,
        int is_continue_response,
        int allow_initial_probe,
        int initial_draft_depth)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0)
            return;
        llaminar2::prompt_suffix::samInitializeAfterAdmission(
            sam_base_ptr,
            first_condition_token_device,
            generation_control_device,
            draft_tokens_device,
            draft_token_capacity,
            append_first_condition_token != 0,
            is_continue_response != 0,
            allow_initial_probe != 0,
            initial_draft_depth);
    }

    __global__ void __launch_bounds__(64, 1)
    rocm_commit_and_probe_prompt_suffix_kernel(
        void *sam_base_ptr,
        const int32_t *__restrict__ response_tokens_device,
        int response_token_capacity,
        const int *__restrict__ generation_control_device,
        const int *__restrict__ outcome_meta_device,
        int32_t *__restrict__ draft_tokens_device,
        int draft_token_capacity)
    {
        if (blockIdx.x != 0 || threadIdx.x != 0)
            return;
        llaminar2::prompt_suffix::samCommitTransactionAndProbeNext(
            sam_base_ptr,
            response_tokens_device,
            response_token_capacity,
            generation_control_device,
            outcome_meta_device,
            draft_tokens_device,
            draft_token_capacity);
    }
} // namespace

extern "C"
{
    bool rocmOps_initialize_prompt_suffix_after_admission(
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
        void *stream)
    {
        if (!sam_base_ptr || !stream || initial_draft_depth <= 0)
            return false;
        llaminar2::HipDeviceGuard::setDevice(device_idx);
        hipLaunchKernelGGL(
            rocm_initialize_prompt_suffix_after_admission_kernel,
            dim3(1),
            dim3(64),
            0,
            static_cast<hipStream_t>(stream),
            sam_base_ptr,
            first_condition_token_device,
            generation_control_device,
            draft_tokens_device,
            draft_token_capacity,
            append_first_condition_token,
            is_continue_response,
            allow_initial_probe,
            initial_draft_depth);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            std::fprintf(stderr,
                         "ROCm prompt-suffix post-admission init launch failed: %s\n",
                         hipGetErrorString(err));
            return false;
        }
        return true;
    }

    bool rocmOps_commit_and_probe_prompt_suffix(
        void *sam_base_ptr,
        const int32_t *response_tokens_device,
        int response_token_capacity,
        const int *generation_control_device,
        const int *outcome_meta_device,
        int32_t *draft_tokens_device,
        int draft_token_capacity,
        int device_idx,
        void *stream)
    {
        if (!sam_base_ptr || !generation_control_device || !outcome_meta_device || !stream)
            return false;
        llaminar2::HipDeviceGuard::setDevice(device_idx);
        hipLaunchKernelGGL(
            rocm_commit_and_probe_prompt_suffix_kernel,
            dim3(1),
            dim3(64),
            0,
            static_cast<hipStream_t>(stream),
            sam_base_ptr,
            response_tokens_device,
            response_token_capacity,
            generation_control_device,
            outcome_meta_device,
            draft_tokens_device,
            draft_token_capacity);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            std::fprintf(stderr,
                         "ROCm prompt-suffix commit/probe launch failed: %s\n",
                         hipGetErrorString(err));
            return false;
        }
        return true;
    }
}
