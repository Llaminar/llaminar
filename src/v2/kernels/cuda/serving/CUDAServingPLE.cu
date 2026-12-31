/**
 * @file CUDAServingPLE.cu
 * @brief Zero-stack CUDA kernels for Qwen4Exp PLE n-gram hashing, dilated conv, and seat history commit/trace.
 */
#include "kernels/cuda/serving/CUDAServingPLE.h"

#include <cmath>
#include <cstddef>

namespace llaminar2::cuda::serving
{
namespace
{
constexpr int kLanes = 256;
constexpr int kNgramHeads = qwen4exp::kNgramHeads;
constexpr int kConvHistory = qwen4exp::kConvHistoryRows;

struct DeviceHashPolicy
{
    std::uint64_t multipliers[3];
    std::uint64_t moduli[kNgramHeads];
    std::uint64_t offsets[kNgramHeads];
    std::int64_t eos;
};

__device__ __forceinline__ int liveRows(const paged_attention::DecodeWork *decode, const paged_attention::PrefillWork *piece)
{
    return decode ? decode->rows : piece->rows;
}

__device__ __forceinline__ void rowOwner(const paged_attention::DecodeWork *decode, const paged_attention::PrefillWork *piece,
    int width, int row, std::uint32_t &seat, int &row_base, int &local_row)
{
    if (decode)
    {
        const int req = row / width;
        row_base = req * width;
        local_row = row - row_base;
        seat = decode->row[row_base].request;
    }
    else
    {
        row_base = 0;
        local_row = row;
        seat = piece->first.request;
    }
}

__global__ __launch_bounds__(kLanes, 2) void servingPLEHashKernel(
    const paged_attention::DecodeWork *decode, const paged_attention::PrefillWork *piece, int width,
    const std::int32_t *__restrict__ tokens, const std::int32_t *__restrict__ token_history_bank,
    std::int64_t *__restrict__ output_ids, const __grid_constant__ DeviceHashPolicy policy)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kLanes + threadIdx.x;
    const int live = liveRows(decode, piece);
    if (idx >= static_cast<std::size_t>(live) * kNgramHeads) return;
    const int row = static_cast<int>(idx / kNgramHeads);
    const int head = static_cast<int>(idx % kNgramHeads);
    std::uint32_t seat = 0u;
    int row_base = 0, local_row = 0;
    rowOwner(decode, piece, width, row, seat, row_base, local_row);

    const std::int32_t *prior = token_history_bank + static_cast<std::size_t>(seat) * 2u;
    const std::int32_t *req_tokens = tokens + row_base;
    const std::int32_t previous = local_row > 0 ? req_tokens[local_row - 1] : prior[1];
    std::int32_t second_previous = local_row > 1 ? req_tokens[local_row - 2] : prior[local_row];
    if (previous == policy.eos) second_previous = static_cast<std::int32_t>(policy.eos);
    std::uint64_t hash = (static_cast<std::uint64_t>(req_tokens[local_row]) * policy.multipliers[0]) ^
                         (static_cast<std::uint64_t>(previous) * policy.multipliers[1]);
    if (head >= 8) hash ^= static_cast<std::uint64_t>(second_previous) * policy.multipliers[2];
    output_ids[idx] = static_cast<std::int64_t>(hash % policy.moduli[head] + policy.offsets[head]);
}

__global__ __launch_bounds__(kLanes, 2) void servingPLEConvKernel(
    const paged_attention::DecodeWork *decode, const paged_attention::PrefillWork *piece, int width, int channels,
    const float *__restrict__ normalized, const float *__restrict__ conv_history_bank,
    const float *__restrict__ weights, const float *__restrict__ gated, const float *__restrict__ residual,
    float *__restrict__ output)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kLanes + threadIdx.x;
    const int live = liveRows(decode, piece);
    const std::size_t ch = static_cast<std::size_t>(channels);
    if (idx >= static_cast<std::size_t>(live) * ch) return;
    const int row = static_cast<int>(idx / ch);
    const std::size_t channel = idx % ch;
    std::uint32_t seat = 0u;
    int row_base = 0, local_row = 0;
    rowOwner(decode, piece, width, row, seat, row_base, local_row);

    const float *prior = conv_history_bank + static_cast<std::size_t>(seat) * kConvHistory * ch;
    const float *req_norm = normalized + static_cast<std::size_t>(row_base) * ch;
    float sum = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap)
    {
        const int src = local_row - kConvHistory + 3 * tap;
        const float value = src < 0
            ? prior[static_cast<std::size_t>(src + kConvHistory) * ch + channel]
            : req_norm[static_cast<std::size_t>(src) * ch + channel];
        sum = fmaf(value, weights[channel * 4u + static_cast<std::size_t>(tap)], sum);
    }
    const float ple = __fadd_rn(gated[idx], sum * (1.0f / (1.0f + expf(-sum))));
    output[idx] = __fadd_rn(residual[idx], ple);
}

/** @brief In-place update of per-seat PLE token [2] and conv [9, channels] histories (0-stack). */
__global__ __launch_bounds__(kLanes, 2) void servingPLECommitKernel(
    const paged_attention::DecodeWork *decode, const paged_attention::PrefillWork *piece, int width, int channels,
    const std::int32_t *__restrict__ tokens, const float *__restrict__ normalized,
    std::int32_t *__restrict__ token_history_bank, float *__restrict__ conv_history_bank)
{
    const int req = static_cast<int>(blockIdx.y);
    const int num_requests = decode ? (decode->rows / width) : 1;
    if (req >= num_requests) return;

    const int row_base = decode ? req * width : 0;
    const int req_rows = decode ? width : piece->rows;
    if (req_rows <= 0) return;
    const std::uint32_t seat = decode ? decode->row[row_base].request : piece->first.request;

    const int channel = static_cast<int>(blockIdx.x) * kLanes + static_cast<int>(threadIdx.x);
    if (channel == 0)
    {
        std::int32_t *tok_dst = token_history_bank + static_cast<std::size_t>(seat) * 2u;
        for (int i = 0; i < 2; ++i)
        {
            const int src = req_rows - 2 + i; // With req_rows >= 1, 2 + src = i + req_rows > i.
            tok_dst[i] = src >= 0 ? tokens[row_base + src] : tok_dst[2 + src];
        }
    }
    if (channel >= channels) return;
    const std::size_t ch = static_cast<std::size_t>(channels);
    float *conv_dst = conv_history_bank + static_cast<std::size_t>(seat) * kConvHistory * ch;
    const float *req_norm = normalized + static_cast<std::size_t>(row_base) * ch;
    for (int i = 0; i < kConvHistory; ++i)
    {
        const int src = req_rows - kConvHistory + i; // With req_rows >= 1, kConvHistory + src = i + req_rows > i.
        conv_dst[static_cast<std::size_t>(i) * ch + static_cast<std::size_t>(channel)] = src >= 0
            ? req_norm[static_cast<std::size_t>(src) * ch + static_cast<std::size_t>(channel)]
            : conv_dst[static_cast<std::size_t>(kConvHistory + src) * ch + static_cast<std::size_t>(channel)];
    }
}

/** @brief Copy live tokens and normalized rows to verifier trace banks for later settlement. */
__global__ __launch_bounds__(kLanes, 2) void servingPLETraceKernel(
    const paged_attention::DecodeWork *decode, const paged_attention::PrefillWork *piece, int channels,
    const std::int32_t *__restrict__ tokens, const float *__restrict__ normalized,
    std::int32_t *__restrict__ token_trace, float *__restrict__ conv_trace)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kLanes + threadIdx.x;
    const int live = liveRows(decode, piece);
    if (idx < static_cast<std::size_t>(live)) token_trace[idx] = tokens[idx];
    const std::size_t total = static_cast<std::size_t>(live) * static_cast<std::size_t>(channels);
    if (idx < total) conv_trace[idx] = normalized[idx];
}

bool validStream(cudaStream_t stream)
{
    return stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread;
}
} // namespace

cudaError_t launchServingPLEHash(const ServingPLEHashParams &p, cudaStream_t stream)
{
    if (!validStream(stream) || (p.decode == nullptr) == (p.piece == nullptr) || p.rows <= 0 || p.width <= 0 ||
        (p.decode && p.rows % p.width != 0) || !p.tokens || !p.token_history_bank || !p.output_ids)
        return cudaErrorInvalidValue;
    DeviceHashPolicy policy{};
    for (int i = 0; i < 3; ++i) policy.multipliers[i] = p.policy.multipliers[static_cast<std::size_t>(i)];
    for (int i = 0; i < kNgramHeads; ++i)
    {
        policy.moduli[i] = p.policy.moduli[static_cast<std::size_t>(i)];
        policy.offsets[i] = p.policy.offsets[static_cast<std::size_t>(i)];
    }
    policy.eos = p.policy.eosToken;
    const std::size_t count = static_cast<std::size_t>(p.rows) * kNgramHeads;
    const unsigned blocks = static_cast<unsigned>((count + kLanes - 1u) / kLanes);
    servingPLEHashKernel<<<blocks, kLanes, 0, stream>>>(p.decode, p.piece, p.width, p.tokens, p.token_history_bank, p.output_ids, policy);
    return cudaGetLastError();
}

cudaError_t launchServingPLEConv(const ServingPLEConvParams &p, cudaStream_t stream)
{
    if (!validStream(stream) || (p.decode == nullptr) == (p.piece == nullptr) || p.rows <= 0 || p.width <= 0 ||
        (p.decode && p.rows % p.width != 0) || p.channels <= 0 || !p.normalized || !p.conv_history_bank ||
        !p.weights || !p.gated || !p.residual || !p.output)
        return cudaErrorInvalidValue;
    const std::size_t count = static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(p.channels);
    const unsigned blocks = static_cast<unsigned>((count + kLanes - 1u) / kLanes);
    servingPLEConvKernel<<<blocks, kLanes, 0, stream>>>(p.decode, p.piece, p.width, p.channels, p.normalized,
        p.conv_history_bank, p.weights, p.gated, p.residual, p.output);
    return cudaGetLastError();
}

cudaError_t launchServingPLEHistory(const ServingPLEHistoryParams &p, cudaStream_t stream)
{
    if (!validStream(stream) || (p.decode == nullptr) == (p.piece == nullptr) || p.rows <= 0 || p.width <= 0 ||
        (p.decode && p.rows % p.width != 0) || p.channels <= 0 || !p.tokens || !p.normalized)
        return cudaErrorInvalidValue;
    if ((p.token_trace != nullptr) != (p.conv_trace != nullptr)) return cudaErrorInvalidValue;
    if (p.token_trace)
    {
        const std::size_t total = static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(p.channels);
        const unsigned blocks = static_cast<unsigned>((total + kLanes - 1u) / kLanes);
        servingPLETraceKernel<<<blocks, kLanes, 0, stream>>>(p.decode, p.piece, p.channels, p.tokens, p.normalized, p.token_trace, p.conv_trace);
        return cudaGetLastError();
    }
    if (!p.token_history_bank || !p.conv_history_bank) return cudaErrorInvalidValue;
    const int max_requests = p.decode ? (p.rows / p.width) : 1;
    const unsigned bx = static_cast<unsigned>((static_cast<std::size_t>(p.channels) + kLanes - 1u) / kLanes);
    servingPLECommitKernel<<<dim3(bx, static_cast<unsigned>(max_requests)), kLanes, 0, stream>>>(
        p.decode, p.piece, p.width, p.channels, p.tokens, p.normalized, p.token_history_bank, p.conv_history_bank);
    return cudaGetLastError();
}
} // namespace llaminar2::cuda::serving
