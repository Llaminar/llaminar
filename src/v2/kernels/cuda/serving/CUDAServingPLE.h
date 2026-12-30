/**
 * @file CUDAServingPLE.h
 * @brief Zero-stack CUDA kernels for Qwen4Exp PLE n-gram hashing, dilated conv, and seat history commit/trace in GPU serving.
 */
#pragma once

#include "kernels/common/PagedAttentionGeometry.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace llaminar2::cuda::serving
{
/** @brief Device-bound parameters for serving PLE n-gram suffix hashing. */
struct ServingPLEHashParams
{
    const paged_attention::DecodeWork *decode = nullptr;
    const paged_attention::PrefillWork *piece = nullptr;
    int rows = 0;
    int width = 1;
    const std::int32_t *tokens = nullptr;             ///< [rows] live body tokens.
    const std::int32_t *token_history_bank = nullptr; ///< [seats, 2] persistent per-seat token history (oldest, newest).
    std::int64_t *output_ids = nullptr;               ///< [rows, 16] absolute immutable-table row IDs.
    qwen4exp::NgramHashPolicy policy{};
};

/** @brief Device-bound parameters for serving PLE 4-tap dilation-3 convolution + residual add. */
struct ServingPLEConvParams
{
    const paged_attention::DecodeWork *decode = nullptr;
    const paged_attention::PrefillWork *piece = nullptr;
    int rows = 0;
    int width = 1;
    int channels = 0;                                ///< Residual trunk width (4 * d_model).
    const float *normalized = nullptr;               ///< [rows, channels] normalized gated values.
    const float *conv_history_bank = nullptr;        ///< [seats, 9, channels] persistent per-seat conv history.
    const float *weights = nullptr;                  ///< [channels, 4] immutable model conv weights.
    const float *gated = nullptr;                    ///< [rows, channels] unnormalized gated values.
    const float *residual = nullptr;                 ///< [rows, channels] pre-PLE trunk.
    float *output = nullptr;                         ///< [rows, channels] updated trunk (may alias residual/gated).
};

/** @brief Device-bound parameters for in-place per-seat PLE history commit or verifier trace publication. */
struct ServingPLEHistoryParams
{
    const paged_attention::DecodeWork *decode = nullptr;
    const paged_attention::PrefillWork *piece = nullptr;
    int rows = 0;
    int width = 1;
    int channels = 0;                                ///< Residual trunk width (4 * d_model).
    const std::int32_t *tokens = nullptr;            ///< [rows] live body tokens.
    const float *normalized = nullptr;               ///< [rows, channels] normalized gated values.
    std::int32_t *token_history_bank = nullptr;      ///< [seats, 2] persistent per-seat token history.
    float *conv_history_bank = nullptr;              ///< [seats, 9, channels] persistent per-seat conv history.
    std::int32_t *token_trace = nullptr;             ///< Non-null iff verifier (width > 1): [rows] token trace.
    float *conv_trace = nullptr;                     ///< Non-null iff verifier (width > 1): [rows, channels] conv trace.
};

cudaError_t launchServingPLEHash(const ServingPLEHashParams &params, cudaStream_t stream);
cudaError_t launchServingPLEConv(const ServingPLEConvParams &params, cudaStream_t stream);
cudaError_t launchServingPLEHistory(const ServingPLEHistoryParams &params, cudaStream_t stream);
} // namespace llaminar2::cuda::serving
