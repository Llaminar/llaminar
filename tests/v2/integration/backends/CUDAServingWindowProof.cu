/**
 * @file CUDAServingWindowProof.cu
 * @brief The bodies of the toy model. Each launches one block for each row it was captured for.
 */
#include "CUDAServingWindowProof.h"

namespace serving_window_proof
{
namespace
{
/** @brief Compare what the body was given with what the state says. */
__device__ void checkInput(const Toy &t, std::uint32_t rows, bool piece)
{
    bool wrong = false;
    for (std::uint32_t i = 0; i < rows; ++i)
    {
        const std::uint32_t seat = t.window->seat[piece ? 0 : i], position = t.window->position[piece ? 0 : i] + (piece ? i : 0);
        wrong |= t.input.tokens[i] != tokenAt(*t.state, seat, position) || t.input.positions[i] != static_cast<std::int32_t>(position);
        wrong |= !piece && (t.input.decode->row[i].request != seat || t.input.decode->row[i].position != position || t.input.fed[i] != position + 1u);
    }
    if (piece) wrong |= t.input.piece->first.request != t.window->seat[0] || t.input.piece->first.position != t.window->position[0] ||
        t.input.piece->rows != static_cast<int>(rows) || t.input.fed[0] != t.window->position[0] + rows;
    else
    {
        int parts = 0;
        for (std::uint32_t i = 0; i < rows; ++i)
        {
            wrong |= t.input.decode->first_part[i] != parts;
            parts += llaminar2::paged_attention::partsOf({t.window->seat[i], t.window->position[i]});
        }
        wrong |= t.input.decode->parts != parts || t.input.decode->rows != static_cast<int>(rows);
    }
    if (wrong) atomicAdd(t.faults, 1u);
}
__global__ void decodeRows(Toy t, std::uint32_t rows)
{
    if (t.window->rows != rows || !t.window->decoding) atomicAdd(t.faults, 1u);
    if (blockIdx.x == 0) checkInput(t, rows, false);
    t.sampled[blockIdx.x] = feed(t, t.window->seat[blockIdx.x], t.window->position[blockIdx.x], 1u);
}
__global__ void promptPiece(Toy t, std::uint32_t rows)
{
    // A piece of one row uses the body for one decoding request.
    if (t.window->rows != rows || t.window->decoding) atomicAdd(t.faults, 1u);
    checkInput(t, rows, true);
    t.sampled[0] = feed(t, t.window->seat[0], t.window->position[0], rows);
}
__global__ void oneRow(Toy t)
{
    if (t.window->rows != 1u) atomicAdd(t.faults, 1u);
    checkInput(t, 1u, false);
    t.sampled[0] = feed(t, t.window->seat[0], t.window->position[0], 1u);
}
} // namespace

cudaError_t recordToyBody(const Toy &toy, std::uint32_t rows, bool piece, cudaStream_t stream)
{
    if (rows == 1u) oneRow<<<1, 1, 0, stream>>>(toy);
    else if (piece) promptPiece<<<1, 1, 0, stream>>>(toy, rows);
    else decodeRows<<<rows, 1, 0, stream>>>(toy, rows);
    return cudaGetLastError();
}
} // namespace serving_window_proof
