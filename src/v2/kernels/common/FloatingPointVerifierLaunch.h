/**
 * @file FloatingPointVerifierLaunch.h
 * @brief Canonical CUDA/HIP launch ABI for fixed-order floating verifier rows.
 *
 * All bridges borrow persistent matrices and exact non-null streams. Optional
 * row metadata is host recording data copied into GPU arguments; its device
 * count remains controller-owned and must be ordered before the launch.
 * Physical matrices and scratch never change shape when the count changes.
 */
#pragma once
#include "DeviceRequestRowRanges.h"

#include "kernels/common/DeviceRowRange.h"
#include "kernels/common/FixedHalfProjectionGroup.h"
#include "kernels/common/FixedFloatingProjectionGroup.h"

extern "C"
{
    /**
     * @brief Enqueue fixed-order floating projections.
     * @param d_A_array Persistent device pointers to FP32 input matrices [M,K].
     * @param d_B_array Persistent device pointers to native weight matrices [N,K].
     * @param d_C_array Persistent device pointers to FP32 result matrices [M,N].
     * @param M Physical matrix rows; independent of the device live count.
     * @param N Output columns.
     * @param K Reduction width.
     * @param batch_count Number of independent projections.
     * @param device_id Owning backend device ordinal.
     * @param stream Exact non-null producer/consumer stream.
     * @param row_range Borrowed launch metadata, or null for fully active physical rows.
     * @param request_rows Separate request-major holes; excludes row_range and is copied by value.
     * @return Whether validation and asynchronous submission succeeded.
     */
    bool cudaFp32_tiny_batched_projection(
        const float *const *d_A_array,
        const float *const *d_B_array,
        float *const *d_C_array,
        int M,
        int N,
        int K,
        int batch_count,
        int device_id,
        void *stream,
        const llaminar2::DeviceRowRange *row_range = nullptr,
        const llaminar2::DeviceRequestRowRanges *request_rows = nullptr);

    /**
     * @brief Enqueue fixed-order floating projections.
     * @param d_A_array Persistent device pointers to FP32 input matrices [M,K].
     * @param d_B_array Persistent device pointers to native weight matrices [N,K].
     * @param d_C_array Persistent device pointers to FP32 result matrices [M,N].
     * @param M Physical matrix rows; independent of the device live count.
     * @param N Output columns.
     * @param K Reduction width.
     * @param batch_count Number of independent projections.
     * @param weight_dtype Native weight encoding: FP16=0, BF16=1.
     * @param device_id Owning backend device ordinal.
     * @param stream Exact non-null producer/consumer stream.
     * @param row_range Borrowed launch metadata, or null for fully active physical rows.
     * @param request_rows Separate request-major holes; excludes row_range and is copied by value.
     * @return Whether validation and asynchronous submission succeeded.
     */
    bool cudaFp32x16_tiny_batched_projection(
        const float *const *d_A_array,
        const float *const *d_B_array,
        float *const *d_C_array,
        int M,
        int N,
        int K,
        int batch_count,
        int weight_dtype,
        int device_id,
        void *stream,
        const llaminar2::DeviceRowRange *row_range = nullptr,
        const llaminar2::DeviceRequestRowRanges *request_rows = nullptr);

    /**
     * @brief Enqueue fixed-order SwiGLU/down arithmetic.
     * @param d_gate FP32 gate activation matrix [M,K].
     * @param d_up FP32 up activation matrix [M,K].
     * @param d_weights Native weight matrix [N,K].
     * @param d_output FP32 result matrix [M,N].
     * @param M Physical matrix rows; independent of the device live count.
     * @param N Output columns.
     * @param K Reduction width.
     * @param weight_dtype Native weight encoding: FP32=0, FP16=1, BF16=2.
     * @param device_id Owning backend device ordinal.
     * @param stream Exact non-null producer/consumer stream.
     * @param row_range Borrowed launch metadata, or null for fully active physical rows.
     * @return Whether validation and asynchronous submission succeeded.
     */
    bool cudaFloating_swiglu_down_projection(
        const float *d_gate,
        const float *d_up,
        const void *d_weights,
        float *d_output,
        int M,
        int N,
        int K,
        int weight_dtype,
        int device_id,
        void *stream,
        const llaminar2::DeviceRowRange *row_range = nullptr);

    /**
     * @brief Enqueue fixed-order floating projections.
     * @param projections Checked immutable typed A/B/C addresses copied into native arguments.
     * @param M Physical matrix rows; independent of the device live count.
     * @param N Output columns.
     * @param K Reduction width.
     * @param device_id Owning backend device ordinal.
     * @param stream Exact non-null producer/consumer stream.
     * @param row_range Borrowed launch metadata, or null for fully active physical rows.
     * @param request_rows Separate request-major holes; excludes row_range and is copied by value.
     * @return Whether validation and asynchronous submission succeeded.
     */
    bool rocmFp32_small_n_batched_projection(
        llaminar2::FixedFP32ProjectionGroup projections,
        int M,
        int N,
        int K,
        int device_id,
        void *stream,
        const llaminar2::DeviceRowRange *row_range = nullptr,
        const llaminar2::DeviceRequestRowRanges *request_rows = nullptr);

    /**
     * @brief Enqueue fixed-order floating projections.
     * @param projections Checked immutable typed A/B/C addresses copied into native arguments.
     * @param M Physical matrix rows; independent of the device live count.
     * @param N Output columns.
     * @param K Reduction width.
     * @param weight_dtype Native weight encoding: FP16=0, BF16=1.
     * @param device_id Owning backend device ordinal.
     * @param stream Exact non-null producer/consumer stream.
     * @param row_range Borrowed launch metadata, or null for fully active physical rows.
     * @param request_rows Separate request-major holes; excludes row_range and is copied by value.
     * @return Whether validation and asynchronous submission succeeded.
     */
    bool rocmFp32x16_batched_projection(
        llaminar2::FixedFP32x16ProjectionGroup projections,
        int M,
        int N,
        int K,
        int weight_dtype,
        int device_id,
        void *stream,
        const llaminar2::DeviceRowRange *row_range = nullptr,
        const llaminar2::DeviceRequestRowRanges *request_rows = nullptr);

    /**
     * @brief Enqueue fixed-order SwiGLU/down arithmetic.
     * @param d_gate FP32 gate activation matrix [M,K].
     * @param d_up FP32 up activation matrix [M,K].
     * @param d_weights Native weight matrix [N,K].
     * @param d_output FP32 result matrix [M,N].
     * @param M Physical matrix rows; independent of the device live count.
     * @param N Output columns.
     * @param K Reduction width.
     * @param weight_dtype Native weight encoding: FP32=0, FP16=1, BF16=2.
     * @param device_id Owning backend device ordinal.
     * @param stream Exact non-null producer/consumer stream.
     * @param row_range Borrowed launch metadata, or null for fully active physical rows.
     * @return Whether validation and asynchronous submission succeeded.
     */
    bool rocmFloating_swiglu_down_projection(
        const float *d_gate,
        const float *d_up,
        const void *d_weights,
        float *d_output,
        int M,
        int N,
        int K,
        int weight_dtype,
        int device_id,
        void *stream,
        const llaminar2::DeviceRowRange *row_range = nullptr);

}

/** @brief CUDA actual-half fixed-order projection, opaque pointer-array ABI as existing x16 launcher.
 * @param a Half A device addresses. @param b Half B device addresses. @param c FP32 outputs.
 * @param m Physical rows. @param n Output columns. @param k Reduction width.
 * @param batches Projection count <=8. @param device Owning ordinal. @param stream Exact stream.
 * @param rows Optional device-owned live rows. @return Submission success.
 */
extern "C" bool cudaFp16_tiny_batched_projection(const float *const *a, const float *const *b,
    float *const *c, int m, int n, int k, int batches, int device, void *stream,
    const llaminar2::DeviceRowRange *rows = nullptr);

extern "C"
{
    /**
     * @brief Enqueue fixed-order physical FP16 A/B with FP32 accumulation/output.
     * @param d_A_array Persistent opaque pointers to half input matrices [M,K].
     * @param d_B_array Persistent opaque pointers to half weight matrices [N,K].
     * @param d_C_array Persistent FP32 outputs [M,N].
     * @param M Physical rows, independent of the device-owned live prefix.
     * @param N Output columns, independent of the fixed per-column reduction.
     * @param K Reduction width. @param batch_count Independent projections <=8.
     * @param device_id Exact owning ordinal. @param stream Exact non-null stream.
     * @param row_range Borrowed live metadata, or null for fully active rows.
     * @return Whether validation and asynchronous submission succeeded.
     */
    bool rocmFp16_batched_projection(
        const float *const *d_A_array, const float *const *d_B_array,
        float *const *d_C_array, int M, int N, int K, int batch_count,
        int device_id, void *stream,
        const llaminar2::DeviceRowRange *row_range = nullptr);
}

/**
 * @brief Enqueue one compact short-row half projection group without pointer staging.
 * @param group Validated persistent addresses and distinct output column strides.
 * @param m Physical rows in the measured short-row domain [1,31].
 * @param k Positive reduction width, including odd and unaligned tails.
 * @param device_id Owning native ordinal. @param stream Exact non-null stream.
 * @param rows Optional borrowed device-live range with physical capacity m.
 * @return Validation/submission success; no allocation, transfer or host count read.
 */
extern "C" bool cudaFp16_short_projection_group(
    const llaminar2::FixedHalfProjectionGroup &group, int m, int k,
    int device_id, void *stream, const llaminar2::DeviceRowRange *rows = nullptr);

/**
 * @brief Enqueue batch-invariant 3-limb exact BF16 Tensor-Core LM-head projection (sm_80+, 0-ULP M=1 == M=2..N).
 * @param d_A Persistent FP32 activations [M, K] (16-byte aligned).
 * @param d_B_bf16 Persistent BF16 weights [N, K] (16-byte aligned).
 * @param d_C Persistent FP32 outputs [M, N].
 * @param M Physical rows. @param N Output columns. @param K Reduction width (multiple of 32).
 * @param device_id Owning CUDA ordinal. @param stream Exact non-null CUDA stream.
 * @param row_range Optional borrowed prefix range. @param request_rows Optional request-major holes.
 * @return True when validated and submitted asynchronously.
 */
extern "C" bool cudaFp32xBf16_exact_3limb_tc_lmhead(
    const float *d_A,
    const void *d_B_bf16,
    float *d_C,
    int M,
    int N,
    int K,
    int device_id,
    void *stream,
    const llaminar2::DeviceRowRange *row_range = nullptr,
    const llaminar2::DeviceRequestRowRanges *request_rows = nullptr);

/**
 * @brief Enqueue one compact short-row half projection group without pointer staging.
 * @param group Validated persistent addresses and distinct output column strides.
 * @param m Physical rows in the measured short-row domain [1,31].
 * @param k Positive reduction width, including odd and unaligned tails.
 * @param device_id Owning native ordinal. @param stream Exact non-null stream.
 * @param rows Optional borrowed device-live range with physical capacity m.
 * @return Validation/submission success; no allocation, transfer or host count read.
 */
extern "C" bool rocmFp16_short_projection_group(
    const llaminar2::FixedHalfProjectionGroup &group, int m, int k,
    int device_id, void *stream, const llaminar2::DeviceRowRange *rows = nullptr);
