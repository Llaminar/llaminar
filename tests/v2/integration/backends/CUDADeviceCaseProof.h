/**
 * @file CUDADeviceCaseProof.h
 * @brief State and schedule of the device-case test, shared by its kernels and its expectation.
 */
#pragma once

#include <cuda_runtime.h>

#if defined(__CUDACC__)
#define CASE_PROOF_RULE __host__ __device__ inline
#else
#define CASE_PROOF_RULE inline
#endif

inline constexpr unsigned kCaseProofBodies = 5;
struct CaseProofState
{
    int healthy, complete;
    unsigned steps, step, body, live;
    unsigned blocks[kCaseProofBodies];    ///< Blocks that ran in each body.
    unsigned failures[kCaseProofBodies];
};
/** @return The body of a step: every one of them in changing order, and sometimes a value that names none. */
CASE_PROOF_RULE unsigned caseProofBody(unsigned step) { return (step * 5u + step / 7u) % (kCaseProofBodies + 1u); }
/** @return Units of a step. They rise, fall and reach zero. */
CASE_PROOF_RULE unsigned caseProofLive(unsigned step) { return (step * step * 3u + 1u) % 9u; }

cudaError_t recordCaseProofBegin(cudaStream_t stream, CaseProofState *state);
cudaError_t recordCaseProofEnd(cudaStream_t stream, CaseProofState *state);
