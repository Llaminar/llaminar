/**
 * @file CUDAQuantisedGemmKernel_CUTLASS.cu
 * @brief CUDA utility kernels and setup-time transfers for CUDAQuantisedGemmKernel
 *
 * After the NativeQuantised-only transition, this file retains:
 * - Blockwise activation quantization (FP32→INT8 per-block-of-32)
 * - Setup-time packed-weight upload through the canonical CUDA backend
 * - Device copy utilities
 * - Checked record/wait publication on exact context-owned stream/event handles
 *
 * The CUTLASS INT8 GEMM, row-wise quantization, output scaling, and
 * blockwise dp4a GEMM kernels have been removed — NativeQuantised is now
 * the sole CUDA GEMM execution path.
 * Activation scales remain row-major. Optional INT32 block sums are stored
 * block-major so a tensor-core consumer reads adjacent rows coalescently;
 * the producer writes that single representation directly, without a transpose.
 * Counted producers retain immutable DeviceRowRange metadata by value. Their
 * compile-time specialization rejects inactive rows before source/scratch access;
 * ordinary kernels compile out every live-count read and predicate.
 *
 * Projection work admission is copied independently of arithmetic dispatch.
 * Borrowed original request intervals guard native operand/partial/output
 * accesses; physical matrix strides and each row's reduction order stay fixed.
 */

#include "kernels/common/NativeQuantisedPrimaryPlaneUpload.h"
#include "kernels/common/ProjectionWorkLaunch.h"
#include <cuda_runtime.h>
#include "kernels/cuda/gemm/CUDAQuantisedActivationProducers.h"
#include "kernels/cuda/gemm/CUDADenseK32Activation.cuh"
#include "kernels/cuda/gemm/CUDADSparkCommittedQ8Projection.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <climits>

#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"

// =========================================================================
// CUDA Error Checking Macros
// =========================================================================

#include <stdexcept>
#include <sstream>

/**
 * @brief CUDA error check that throws on failure
 *
 * CUDA errors should never be silently ignored - they indicate serious problems
 * that will cascade if execution continues. Throwing ensures:
 * 1. Immediate failure with clear error message
 * 2. Stack trace in debug builds
 * 3. No corrupted state from partial execution
 */
#define CUDA_CHECK_THROW(call)                                               \
    do                                                                       \
    {                                                                        \
        cudaError_t err = call;                                              \
        if (err != cudaSuccess)                                              \
        {                                                                    \
            std::ostringstream oss;                                          \
            oss << "[CUDAQuantGemm] CUDA error: " << cudaGetErrorString(err) \
                << " at " << __FILE__ << ":" << __LINE__;                    \
            throw std::runtime_error(oss.str());                             \
        }                                                                    \
    } while (0)

// Legacy macro - returns false (being phased out)
#define CUDA_CHECK(call)                                                           \
    do                                                                             \
    {                                                                              \
        cudaError_t err = call;                                                    \
        if (err != cudaSuccess)                                                    \
        {                                                                          \
            std::cerr << "[CUDAQuantGemm] CUDA error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";            \
            return false;                                                          \
        }                                                                          \
    } while (0)

#define CUDA_CHECK_VOID(call)                                                      \
    do                                                                             \
    {                                                                              \
        cudaError_t err = call;                                                    \
        if (err != cudaSuccess)                                                    \
        {                                                                          \
            std::cerr << "[CUDAQuantGemm] CUDA error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";            \
            return;                                                                \
        }                                                                          \
    } while (0)

// =========================================================================
// CUDA Kernels
// =========================================================================

namespace
{
    static constexpr int BLOCKWISE_BLOCK_SIZE = 32;                        // Elements per quantization block

    /**
     * @brief Quantize FP32 activations to INT8 with per-block scales
     *
     * Warp-cooperative design: each warp of 32 threads processes one
     * quantization block of 32 elements with fully coalesced access.
     * Uses warp shuffle for max reduction (no shared memory needed).
     *
     * Uses 2D grid for K-parallel execution:
     * Grid:  (grid_x, M) — multiple CUDA blocks share K-blocks of each row
     * Block: (128, 1, 1) — 4 warps per block
     *
     * Each 32-element K-block is independently quantized, so K-parallelism is trivial.
     * Critical for decode (M=1) where a 1D grid wastes 81 of 82 SMs.
     *
     * @param A_fp32 Row-major FP32 input, M by K.
     * @param A_int8 Row-major INT8 output with the same extent.
     * @param scales_A_blockwise Row-major FP32 scales, M by K/32.
     * @param sums_A_blockwise Optional block-major INT32 sums, K/32 by M.
     * @param M Positive physical row count, also the sum buffer's row pitch.
     * @param K Positive input width divisible by 32.
          * @tparam Counted Read the device row authority only in the counted specialization.
     * @param activeRows Immutable physical/live descriptor copied into this launch.
    */
    template<bool Counted, class Rows>
    __global__ void quantize_activations_blockwise_kernel(
        const float *__restrict__ A_fp32,       // [M × K]
        int8_t *__restrict__ A_int8,            // [M × K] output
        float *__restrict__ scales_A_blockwise, // [M × num_blocks] output
        int32_t *__restrict__ sums_A_blockwise, // [num_blocks × M] optional quantized activation sums
        int M, int K, Rows activeRows)
    {
        const int row = blockIdx.y;
        if (row >= M)
            return;
        // Whole row/quantization subgroup agrees before any load, store or barrier.
        // Invalid interval publications trap before authored native row accesses.
        if constexpr (Counted)
        {
            if (!llaminar2::projectionRowIsActive(activeRows,row))
                return;
        }

        const int num_blocks = K / BLOCKWISE_BLOCK_SIZE;
        const int lane = threadIdx.x & 31;
        const int warp_id = threadIdx.x >> 5;
        const int num_warps = blockDim.x >> 5;

        // Global warp index across all blocks in this row
        const int global_warp = blockIdx.x * num_warps + warp_id;
        const int total_warps = gridDim.x * num_warps;

        const float *row_fp32 = A_fp32 + row * K;
        int8_t *row_int8 = A_int8 + row * K;
        float *row_scales = scales_A_blockwise + row * num_blocks;

        for (int b = global_warp; b < num_blocks; b += total_warps)
        {
            const int k_start = b * BLOCKWISE_BLOCK_SIZE;

            // The producer and resident projections publish the identical
            // original dense K32 rounding and physical layout.
            const int32_t q = llaminar2::cuda::retained_projection::quantizeDenseK32Warp(
                row_fp32[k_start + lane], row_int8 + k_start, row_scales + b, static_cast<unsigned>(lane));

            if (sums_A_blockwise)
            {
                int32_t sum_q = q;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1)
                    sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, mask);
                if (lane == 0)
                    // The captured producer and consumer share the same M.
                    // Adjacent consumer rows now share cache sectors instead
                    // of gathering one distant sum from each activation row.
                    sums_A_blockwise[b * M + row] = sum_q;
            }
        }
    }

    // NOTE: blockwise_gemm_dp4a_kernel, quantize_activations_kernel, and
    // apply_scaling_kernel have been removed — NativeQuantised-only mode.

    /** @brief Order the unchanged Q8 row pack behind the original live suffix count. */
    __global__ void setDSparkActivationPackGrid(cudaGraphDeviceNode_t pack, llaminar2::cuda::DSparkCommittedQ8Rows rows,
        unsigned kGrid)
    {
        const int live = rows.liveRows();
        if (cudaGraphKernelNodeSetEnabled(pack, live != 0) != cudaSuccess ||
            (live && cudaGraphKernelNodeSetGridDim(pack, dim3(kGrid, static_cast<unsigned>(live))) != cudaSuccess))
            __trap();
    }

} // anonymous namespace

void llaminar2::cuda::recordDSparkCommittedQ8Activation(DSparkCommittedQ8Rows rows,
    const DSparkCommittedQ8Activation &operand, int device, void *stream)
{
    const auto native = static_cast<cudaStream_t>(stream);
    const auto physical = static_cast<std::size_t>(rows.physicalRows());
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        !operand.source || !operand.quantized || !operand.scales || operand.k <= 0 || physical > 65535u ||
        operand.k % BLOCKWISE_BLOCK_SIZE || physical > static_cast<std::size_t>(INT_MAX) / operand.k ||
        operand.sourceElements < physical * operand.k || operand.quantizedElements < physical * operand.k ||
        operand.scaleElements < physical * (operand.k / BLOCKWISE_BLOCK_SIZE))
        throw std::invalid_argument("DeepSeek-V4 DSpark Q8_0 pack is not bound to its packed physical row/scale planes");
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != device)
        throw std::invalid_argument("DeepSeek-V4 DSpark Q8_0 pack was recorded outside its owning CUDA worker");
    constexpr int warps = 4;
    constexpr int threads = warps * 32;
    auto kGrid = static_cast<unsigned>(std::min(256, (operand.k / BLOCKWISE_BLOCK_SIZE + warps - 1) / warps));
    cudaGraphDeviceNode_t unbound{};
    void *controlArgs[]{&unbound, &rows, &kGrid};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(setDSparkActivationPackGrid);
    control.gridDim = dim3(1);
    control.blockDim = dim3(1);
    control.kernelParams = controlArgs;

    auto *source = operand.source;
    auto *quantized = operand.quantized;
    auto *scales = operand.scales;
    std::int32_t *sums = nullptr; // Symmetric Q8_0 never consumes asymmetric A sums.
    int mPitch = rows.physicalRows(), k = operand.k;
    auto originalRowABI = DeviceRowRange::fullyActive(mPitch);
    void *packArgs[]{&source, &quantized, &scales, &sums, &mPitch, &k, &originalRowABI};
    cudaKernelNodeParams work{};
    // Same symbol and original row pitch as the fixed-M symmetric path. Every
    // submitted grid row is live; a mask inside the producer is unnecessary.
    work.func = reinterpret_cast<void *>(quantize_activations_blockwise_kernel<false, DeviceRowRange>);
    work.gridDim = dim3(kGrid, 1);
    work.blockDim = dim3(threads);
    work.kernelParams = packArgs;
    const auto status = appendCUDADeferredKernelLaunch(native, control, sizeof(controlArgs) / sizeof(*controlArgs), work);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 DSpark Q8_0 pack needs an owned deferred CUDA definition: ") + cudaGetErrorString(status));
}

// =========================================================================
// Extern "C" API for .cpp adapter
// =========================================================================

/**
 * @brief Reject invalid immutable producer admission before any runtime submit.
 * @param m Positive retained physical row count.
 * @param k Positive original input width.
 * @param stream Exact ordinary stream; native legacy/per-thread sentinels reject.
 * @param rows Optional immutable descriptor; its live count is never host-read.
 */
static void validateCUDAActivationProducer(int m,int k,void* stream,const llaminar2::DeviceRowRange* rows)
{
    if (m <= 0 || k <= 0)
        throw std::invalid_argument("Activation producer requires positive M and K");
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("Activation producer requires an explicit non-default stream");
    if (rows && rows->physicalRows() != m)
        throw std::invalid_argument("Counted quantizer row extent differs from physical matrix");
}

extern "C"
{

    // NOTE: cudaQuantGemm_uploadWeights removed — NativeQuantised-only mode,
    // no Int8Expanded weight upload needed.

    /**
     * @brief Ensure work buffers are allocated for given M
     */
    // NOTE: cudaQuantGemm_execute, cudaQuantGemm_applyScaling,
    // cudaQuantGemm_quantizeActivations (row-wise), and cudaQuantGemm_blockwiseGemm
    // have been removed — NativeQuantised is now the sole CUDA GEMM execution path.
    // Only cudaQuantGemm_quantizeActivationsBlockwise is retained (used by NativeQuantised).

    /**
     * @brief Quantize FP32 activations to INT8 with per-block-of-32 scales
     */
    bool cudaQuantGemm_quantizeActivationsBlockwise_rows(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_A_blockwise,
        int M, int K,
        int cuda_device_id,
        void *stream, const llaminar2::DeviceRowRange* rowRange)
    {
        validateCUDAActivationProducer(M, K, stream, rowRange);
        return llaminar2::dispatchProjectionRows(M,rowRange,[&](auto rowAuthority) {

        const bool countedRows = (rowRange && rowRange->countOwner()) || llaminar2::currentProjectionRowWork(rowAuthority.physicalRows());

        if (!d_A_fp32 || !d_A_int8 || !d_scales_A_blockwise)
        {
            std::ostringstream oss;
            oss << "[CUDAQuantGemm::quantizeActivationsBlockwise] Null pointer: "
            << "d_A_fp32=" << (void *)d_A_fp32
            << " d_A_int8=" << (void *)d_A_int8
            << " d_scales_A_blockwise=" << (void *)d_scales_A_blockwise;
            throw std::runtime_error(oss.str());
        }

        CUDA_CHECK_THROW(cudaSetDevice(cuda_device_id));

        // 2D grid: blockIdx.x distributes K-blocks, blockIdx.y distributes rows.
        // For decode (M=1), this ensures all SMs participate instead of just 1.
        constexpr int NUM_WARPS = 4;
        constexpr int BLOCK_SIZE = NUM_WARPS * 32; // 128 threads
        const int num_k_blocks = K / BLOCKWISE_BLOCK_SIZE;
        int grid_x = (num_k_blocks + NUM_WARPS - 1) / NUM_WARPS;
        if (grid_x > 256)
            grid_x = 256;

        dim3 grid(grid_x, M);
        dim3 block(BLOCK_SIZE);

        cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
        if (countedRows) {
            quantize_activations_blockwise_kernel<true, decltype(rowAuthority)><<<grid, block, 0, cuda_stream>>>(
                d_A_fp32, d_A_int8, d_scales_A_blockwise, nullptr, M, K, rowAuthority);
        } else {
            quantize_activations_blockwise_kernel<false, decltype(rowAuthority)><<<grid, block, 0, cuda_stream>>>(
                d_A_fp32, d_A_int8, d_scales_A_blockwise, nullptr, M, K, rowAuthority);
        }

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::ostringstream oss;
            oss << "[CUDAQuantGemm] blockwise quantize kernel launch failed: "
            << cudaGetErrorString(err)
            << " (M=" << M << ", K=" << K << ")";
            throw std::runtime_error(oss.str());
        }

        return true;
    });
}

    /** @brief Preserve the ordinary producer ABI; no live-count predicate is selected. */
    bool cudaQuantGemm_quantizeActivationsBlockwise(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_A_blockwise,
        int M, int K,
        int cuda_device_id,
        void *stream)
    {
        return cudaQuantGemm_quantizeActivationsBlockwise_rows(d_A_fp32, d_A_int8, d_scales_A_blockwise, M, K, cuda_device_id, stream, nullptr);
    }

    /**
     * @brief Quantize FP32 activations and also emit per-32-block INT8 sums.
     * @param d_A_fp32 Row-major M by K source.
     * @param d_A_int8 Row-major quantized destination.
     * @param d_scales_A_blockwise Row-major M by K/32 FP32 scale destination.
     * @param d_sums_A_blockwise Optional block-major K/32 by M INT32 destination.
     * @param M Captured physical row count; consumers must use this same pitch.
     * @param K Input width divisible by 32.
     * @param cuda_device_id Owning CUDA device ordinal.
     * @param stream Exact caller-owned execution stream.
     * @return True after successfully submitting the quantization kernel.
     */
    bool cudaQuantGemm_quantizeActivationsBlockwiseWithSums_rows(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_A_blockwise,
        int32_t *d_sums_A_blockwise,
        int M, int K,
        int cuda_device_id,
        void *stream, const llaminar2::DeviceRowRange* rowRange)
    {

        if (!d_sums_A_blockwise)
        {
            return cudaQuantGemm_quantizeActivationsBlockwise_rows(
                d_A_fp32, d_A_int8, d_scales_A_blockwise,
                M, K, cuda_device_id, stream, rowRange);
        }
        validateCUDAActivationProducer(M, K, stream, rowRange);
        return llaminar2::dispatchProjectionRows(M,rowRange,[&](auto rowAuthority) {

        const bool countedRows = (rowRange && rowRange->countOwner()) || llaminar2::currentProjectionRowWork(rowAuthority.physicalRows());

        if (!d_A_fp32 || !d_A_int8 || !d_scales_A_blockwise)
        {
            std::ostringstream oss;
            oss << "[CUDAQuantGemm::quantizeActivationsBlockwiseWithSums] Null pointer: "
            << "d_A_fp32=" << (void *)d_A_fp32
            << " d_A_int8=" << (void *)d_A_int8
            << " d_scales_A_blockwise=" << (void *)d_scales_A_blockwise
            << " d_sums_A_blockwise=" << (void *)d_sums_A_blockwise;
            throw std::runtime_error(oss.str());
        }
        if ((K % BLOCKWISE_BLOCK_SIZE) != 0)
        {
            std::ostringstream oss;
            oss << "[CUDAQuantGemm::quantizeActivationsBlockwiseWithSums] K=" << K
            << " is not divisible by " << BLOCKWISE_BLOCK_SIZE;
            throw std::runtime_error(oss.str());
        }

        CUDA_CHECK_THROW(cudaSetDevice(cuda_device_id));

        constexpr int NUM_WARPS = 4;
        constexpr int BLOCK_SIZE = NUM_WARPS * 32;
        const int num_k_blocks = K / BLOCKWISE_BLOCK_SIZE;
        int grid_x = (num_k_blocks + NUM_WARPS - 1) / NUM_WARPS;
        if (grid_x > 256)
            grid_x = 256;

        dim3 grid(grid_x, M);
        dim3 block(BLOCK_SIZE);
        cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
        if (countedRows) {
            quantize_activations_blockwise_kernel<true, decltype(rowAuthority)><<<grid, block, 0, cuda_stream>>>(
                d_A_fp32, d_A_int8, d_scales_A_blockwise, d_sums_A_blockwise, M, K, rowAuthority);
        } else {
            quantize_activations_blockwise_kernel<false, decltype(rowAuthority)><<<grid, block, 0, cuda_stream>>>(
                d_A_fp32, d_A_int8, d_scales_A_blockwise, d_sums_A_blockwise, M, K, rowAuthority);
        }

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            std::ostringstream oss;
            oss << "[CUDAQuantGemm] blockwise quantize-with-sums kernel launch failed: "
            << cudaGetErrorString(err)
            << " (M=" << M << ", K=" << K << ")";
            throw std::runtime_error(oss.str());
        }

        return true;
    });
}

    /** @brief Preserve the ordinary producer ABI; no live-count predicate is selected. */
    bool cudaQuantGemm_quantizeActivationsBlockwiseWithSums(
        const float *d_A_fp32,
        int8_t *d_A_int8,
        float *d_scales_A_blockwise,
        int32_t *d_sums_A_blockwise,
        int M, int K,
        int cuda_device_id,
        void *stream)
    {
        return cudaQuantGemm_quantizeActivationsBlockwiseWithSums_rows(d_A_fp32, d_A_int8, d_scales_A_blockwise, d_sums_A_blockwise, M, K, cuda_device_id, stream, nullptr);
    }

    // NOTE: cudaQuantGemm_blockwiseGemm removed — NativeQuantised-only mode.

    /**
     * @brief Release setup-owned packed-weight storage through the CUDA backend.
     *
     * The explicit device ordinal is part of the ownership contract.  Teardown
     * must not infer ownership from whichever CUDA context happens to be active.
     */
    void cudaQuantGemm_freeDevice(void *d_ptr, int cuda_device_id)
    {
        if (!d_ptr)
            return;

        auto *backend = llaminar2::getCUDABackend();
        if (!backend)
            throw std::runtime_error(
                "[CUDAQuantGemm] CUDA backend unavailable while releasing packed weights");
        backend->free(d_ptr, cuda_device_id);
    }

    /**
     * @brief Allocate and upload a host-packed primary scale plane (setup only).
     *
     * Runs the shared uploadNativeQuantisedPrimaryPlane body: rounded word-aligned
     * capacity, exact live-byte transfers. This is the single CUDA setup copy
     * site for primary planes (dense and batched packed weights).
     * @return 0 uploaded, 1 allocation failed, 2 copy failed (memory published).
     */
    int cudaQuantGemm_uploadPrimaryPlane(
        uint8_t physical_codebook,
        size_t blocks_per_chunk,
        size_t chunks,
        const void *h_src,
        size_t host_bytes,
        void **d_dst,
        int cuda_device_id)
    {
        auto *backend = llaminar2::getCUDABackend();
        void *const setup_stream =
            llaminar2::GPUDeviceContextPool::instance()
                .getNvidiaContext(cuda_device_id)
                .defaultStream();
        if (!backend || !setup_stream)
            throw std::runtime_error(
                "[CUDAQuantGemm] Primary-plane upload has no CUDA backend or explicit setup stream");
        const auto status = llaminar2::uploadNativeQuantisedPrimaryPlane(
            physical_codebook, blocks_per_chunk, chunks, h_src, host_bytes, d_dst,
            [&](size_t bytes) { return backend->allocate(bytes, cuda_device_id); },
            [&](void *dst, const void *src, size_t bytes)
            { return backend->hostToDevice(dst, src, bytes, cuda_device_id, setup_stream); });
        return static_cast<int>(status);
    }

    /**
     * @brief Allocate and upload setup-owned packed weights through the backend.
     */
    bool cudaQuantGemm_uploadRawBytes(
        const void *h_src,
        void **d_dst,
        size_t bytes,
        int cuda_device_id)
    {
        *d_dst = nullptr;
        if (bytes == 0)
        {
            return true;
        }
        auto *backend = llaminar2::getCUDABackend();
        if (!backend)
            return false;

        *d_dst = backend->allocate(bytes, cuda_device_id);
        if (!*d_dst)
            return false;
        void *const setup_stream =
            llaminar2::GPUDeviceContextPool::instance()
                .getNvidiaContext(cuda_device_id)
                .defaultStream();
        if (!setup_stream)
        {
            backend->free(*d_dst, cuda_device_id);
            *d_dst = nullptr;
            throw std::runtime_error(
                "[CUDAQuantGemm] Packed-weight upload has no explicit setup stream");
        }
        if (!backend->hostToDevice(
                *d_dst,
                h_src,
                bytes,
                cuda_device_id,
                setup_stream))
        {
            backend->free(*d_dst, cuda_device_id);
            *d_dst = nullptr;
            return false;
        }
        return true;
    }

    /**
     * @brief Copy floats from host to device
     */
    bool cudaQuantGemm_copyHostToDevice(float *d_dst, const float *h_src, size_t count, int cuda_device_id)
    {
        CUDA_CHECK(cudaSetDevice(cuda_device_id));
        CUDA_CHECK(cudaMemcpy(d_dst, h_src, count * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    /**
     * @brief Copy floats from device to host
     */
    bool cudaQuantGemm_copyDeviceToHost(float *h_dst, const float *d_src, size_t count, int cuda_device_id)
    {
        CUDA_CHECK(cudaSetDevice(cuda_device_id));
        CUDA_CHECK(cudaMemcpy(h_dst, d_src, count * sizeof(float), cudaMemcpyDeviceToHost));
        return true;
    }

    /**
     * @brief Copy int32 from device to host
     */
    bool cudaQuantGemm_copyInt32DeviceToHost(int32_t *h_dst, const int32_t *d_src, size_t count, int cuda_device_id)
    {
        CUDA_CHECK(cudaSetDevice(cuda_device_id));
        CUDA_CHECK(cudaMemcpy(h_dst, d_src, count * sizeof(int32_t), cudaMemcpyDeviceToHost));
        return true;
    }

    /**
     * @brief Async device-to-device float copy (for mapped output redirect)
     */
    bool cudaQuantGemm_copyDeviceToDeviceAsync(float *d_dst, const float *d_src, size_t count, int cuda_device_id, void *stream)
    {
        if (!stream)
        {
            std::cerr << "[CUDAQuantGemm] Refusing async D2D copy on the CUDA default stream; "
                      << "callers must bind an explicit stream\n";
            return false;
        }
        CUDA_CHECK(cudaSetDevice(cuda_device_id));
        cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
        CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, count * sizeof(float),
                                   cudaMemcpyDeviceToDevice, cuda_stream));
        return true;
    }

    /**
     * @brief Set active CUDA device
     */
    bool cudaQuantGemm_setDevice(int cuda_device_id)
    {
        CUDA_CHECK(cudaSetDevice(cuda_device_id));
        return true;
    }

    /**
     * @brief Synchronize a CUDA stream (for diagnostics)
     */
    bool cudaQuantGemm_streamSync(int cuda_device_id, void *stream)
    {
        CUDA_CHECK(cudaSetDevice(cuda_device_id));
        if (stream)
        {
            CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        }
        else
        {
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        return true;
    }

    // ── Concurrent prefill stream/event helpers ─────────────────────────────

    bool cudaQuantGemm_recordEvent(void *event, void *stream)
    {
        if (!event || !stream) return false;
        CUDA_CHECK(cudaEventRecord(
            static_cast<cudaEvent_t>(event),
            static_cast<cudaStream_t>(stream)));
        return true;
    }

    bool cudaQuantGemm_streamWaitEvent(void *stream, void *event)
    {
        if (!event || !stream) return false;
        CUDA_CHECK(cudaStreamWaitEvent(
            static_cast<cudaStream_t>(stream),
            static_cast<cudaEvent_t>(event), 0));
        return true;
    }

    // NOTE: repack_weights_tc_blocked_kernel and cudaQuantGemm_prepareTensorCoreBlockedWeights
    // removed — TC-blocked weight format is no longer used (NativeQuantised-only mode).

} // extern "C"
