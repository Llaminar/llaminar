/**
 * @file CUDADeviceCaseProof.cu
 * @brief The first and the last kernel of a loop step that chooses one of several captured bodies.
 */
#include "CUDADeviceCaseProof.h"

namespace
{
__global__ void beginStep(CaseProofState *s)
{
    s->body = caseProofBody(s->step);
    s->live = caseProofLive(s->step);
}
__global__ void endStep(CaseProofState *s)
{
    ++s->step;
    s->complete = s->step >= s->steps;
}
} // namespace

cudaError_t recordCaseProofBegin(cudaStream_t stream, CaseProofState *state)
{
    beginStep<<<1, 1, 0, stream>>>(state);
    return cudaGetLastError();
}
cudaError_t recordCaseProofEnd(cudaStream_t stream, CaseProofState *state)
{
    endStep<<<1, 1, 0, stream>>>(state);
    return cudaGetLastError();
}
