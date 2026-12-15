/**
 * @file CUDAPromptSuffixKernels.cu
 * @brief Zero-spill, explicit-stream CUDA kernels for device-resident H-14
 *        prompt-suffix automaton commit, Track 77C/D gate update, and probing.
 */

#include <cuda_runtime.h>
#include <cstdio>

#include "CUDAPromptSuffixKernels.h"
#include "kernels/common/DeviceMTPPromptSuffixMath.h"

namespace
{
    __global__ void __launch_bounds__(32, 1)
    cuda_initialize_prompt_suffix_after_admission_kernel(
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

    __global__ void __launch_bounds__(32, 1)
    cuda_commit_and_probe_prompt_suffix_kernel(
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
        void *stream)
    {
        if (!sam_base_ptr || !stream || initial_draft_depth <= 0)
            return false;
        if (cudaSetDevice(device_idx) != cudaSuccess)
            return false;
        cuda_initialize_prompt_suffix_after_admission_kernel<<<
            1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            sam_base_ptr,
            first_condition_token_device,
            generation_control_device,
            draft_tokens_device,
            draft_token_capacity,
            append_first_condition_token,
            is_continue_response,
            allow_initial_probe,
            initial_draft_depth);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::fprintf(stderr,
                         "CUDA prompt-suffix post-admission init launch failed: %s\n",
                         cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool cudaOps_commit_and_probe_prompt_suffix(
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
        if (cudaSetDevice(device_idx) != cudaSuccess)
            return false;
        cuda_commit_and_probe_prompt_suffix_kernel<<<
            1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            sam_base_ptr,
            response_tokens_device,
            response_token_capacity,
            generation_control_device,
            outcome_meta_device,
            draft_tokens_device,
            draft_token_capacity);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::fprintf(stderr,
                         "CUDA prompt-suffix commit/probe launch failed: %s\n",
                         cudaGetErrorString(err));
            return false;
        }
        return true;
    }
}
