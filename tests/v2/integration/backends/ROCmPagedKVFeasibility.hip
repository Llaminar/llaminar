/**
 * @file ROCmPagedKVFeasibility.hip
 * @brief One step of the small page pool as two retained HIP graphs.
 *
 * The first graph plans and publishes a ticket. The second one was recorded
 * with exactly the numbers of blocks that the ticket names. Every block that
 * is launched has work and counts itself.
 */
#include <hip/hip_runtime.h>

#include "PagedKVStepKernels.inl"
#include "PagedKVTicket.h"

using namespace llaminar2::test::paged_kv;

namespace
{
__global__ void selectStep(State *state, const Ingress *ingress, Gate *gate, Ticket *ticket)
{
    Ticket next{};
    if (choose(*state, *ingress, *gate, next)) *ticket = next;
}
__global__ void enterStep(const State *state, Gate *gate, Shape shape) { enter(*state, *gate, shape); }
__global__ void appendRows(State *state, const Gate *gate, float *frames)
{
    if (gate->accepted) appendBlock(*state, frames);
}
__global__ void attendRow(State *state, const Gate *gate, const float *frames, float *output)
{
    __shared__ AttendScratch shared;
    if (gate->accepted) attendBlock(*state, frames, output, shared);
}
__global__ void endStep(State *state, const Gate *gate)
{
    if (gate->accepted) commit(*state);
}
}

/** @brief Record the graph that plans a step into the open capture of @p stream. */
hipError_t recordROCmPagedKVSelector(hipStream_t stream, State *state, const Ingress *ingress, Gate *gate, Ticket *ticket)
{
    selectStep<<<1, 1, 0, stream>>>(state, ingress, gate, ticket);
    return hipGetLastError();
}

/** @brief Record the graph of one shape into the open capture of @p stream. */
hipError_t recordROCmPagedKVStep(hipStream_t stream, Shape shape, State *state, Gate *gate, float *frames, float *output)
{
    enterStep<<<1, 1, 0, stream>>>(state, gate, shape);
    if (shape.appends) appendRows<<<shape.appends, kWidth, 0, stream>>>(state, gate, frames);
    if (shape.rows) attendRow<<<shape.rows, kWidth, 0, stream>>>(state, gate, frames, output);
    endStep<<<1, 1, 0, stream>>>(state, gate);
    return hipGetLastError();
}
