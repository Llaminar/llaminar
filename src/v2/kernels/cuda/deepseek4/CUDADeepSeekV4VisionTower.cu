/**
 * @file CUDADeepSeekV4VisionTower.cu
 * @brief CUDA DeepSeek-V4 vision tower: weight upload, tower kernels and bank-row encoding.
 *
 * Owner of DeepSeekV4DeviceVisionTower (declared device-free in
 * models/deepseek4/DeepSeekV4DeviceVisionTower.h). One TransferEngine device
 * allocation, claimed as PhysicalMemoryOwner::VisionDeviceTower, holds the BF16
 * weights and the one-image workspace laid out by VisionDeviceTowerLayout.
 *
 * Per image, on the caller's exact request-admission stream (no allocation,
 * no host synchronization):
 *  1. H2D of the host-prepared patches and the block order (perm), the only
 *     request bytes that cross the host boundary;
 *  2. patch embedding GEMM, then per block:
 *     RMSNorm -> QKV GEMM -> bias + 2D RoPE -> per-head score GEMM on
 *     query-row tiles -> softmax -> PV GEMM -> output GEMM -> residual + bias
 *     + RMSNorm -> gate|up GEMM -> SwiGLU -> down GEMM -> residual (+ next norm);
 *  3. final RMSNorm, 3x3 unfold, mm.1 GEMM + GELU(erf), mm.2 GEMM, and the
 *     bias + block-order permutation written straight into the bank rows.
 * GEMMs are cuBLAS BF16 x BF16 -> FP32 (CUBLAS_COMPUTE_32F, tensor cores).
 * Element-wise kernels cover exactly the image's live rows/elements; row
 * reductions use fixed 256-thread trees.
 *
 * The TU is compiled with the project's fast-math flags; norms use explicitly
 * rounded sqrt/division, and the RoPE tables evaluate cos/sin in double
 * precision so the angle tables match the host tower's std::cos/std::sin.
 */
#include "models/deepseek4/DeepSeekV4DeviceVisionTower.h"

#include "backends/GPUDeviceContextPool.h"
#include "backends/IWorkerGPUContext.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4
{
namespace
{
constexpr unsigned kThreads = 256;
constexpr float kNormEps = 1e-6f;
constexpr double kRopeTheta = 10000.0;

using bf16 = __nv_bfloat16;

void checkCuda(cudaError_t status, const char *what)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 device vision tower: ") + what + ": " +
                                 cudaGetErrorString(status));
}

void checkLaunch(const char *what) { checkCuda(cudaGetLastError(), what); }

void checkBlas(cublasStatus_t status, const char *what)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("DeepSeek-V4 device vision tower: cuBLAS ") + what + " failed (" +
                                 std::to_string(static_cast<int>(status)) + ")");
}

unsigned gridFor(std::size_t count) { return static_cast<unsigned>((count + kThreads - 1) / kThreads); }

// ------------------------------------------------------------------ reductions
/** @brief Fixed-tree CTA sum; every thread receives the total. */
__device__ float blockSum(float value, float *scratch)
{
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (unsigned stride = kThreads / 2; stride > 0; stride /= 2)
    {
        if (threadIdx.x < stride) scratch[threadIdx.x] = __fadd_rn(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        __syncthreads();
    }
    const float total = scratch[0];
    __syncthreads();
    return total;
}

/** @brief Fixed-tree CTA max; every thread receives the maximum. */
__device__ float blockMax(float value, float *scratch)
{
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (unsigned stride = kThreads / 2; stride > 0; stride /= 2)
    {
        if (threadIdx.x < stride) scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        __syncthreads();
    }
    const float total = scratch[0];
    __syncthreads();
    return total;
}

// --------------------------------------------------------------------- kernels
/** @brief Patches FP32 [rows, k] -> BF16 [rows, kp], zero-filling the K padding. */
__global__ __launch_bounds__(kThreads) void patchesToBF16Kernel(const float *in, int rows, int k, int kp, bf16 *out)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= static_cast<std::size_t>(rows) * kp) return;
    const int r = static_cast<int>(idx / kp), c = static_cast<int>(idx % kp);
    out[idx] = __float2bfloat16_rn(c < k ? in[static_cast<std::size_t>(r) * k + c] : 0.0f);
}

/**
 * @brief 2D rotary tables [n, half]: pair j < quarter follows the patch row, the rest the column.
 * @details f = pos * inv_freq is one FP32 product as on the host; cos/sin are
 * evaluated in double and rounded once, matching std::cos/std::sin(float).
 */
__global__ __launch_bounds__(kThreads) void ropeTableKernel(int n, int vit_w, int half, const float *inv_freq,
                                                            float *cos_t, float *sin_t)
{
    const int idx = static_cast<int>(blockIdx.x * kThreads + threadIdx.x);
    if (idx >= n * half) return;
    const int p = idx / half, j = idx % half, quarter = half / 2;
    const float pos = static_cast<float>(j < quarter ? p / vit_w : p % vit_w);
    const float f = __fmul_rn(pos, inv_freq[j % quarter]);
    cos_t[idx] = static_cast<float>(cos(static_cast<double>(f)));
    sin_t[idx] = static_cast<float>(sin(static_cast<double>(f)));
}

/**
 * @brief Residual update and RMSNorm of one row per CTA.
 * @details a = y + bias (bias optional); x = accumulate ? x + a : a (the host
 * order: linear output first, then the residual add). When @p gain is set,
 * out = bf16(gain * (x * rsqrt(mean(x^2) + eps))) with IEEE sqrt/division.
 */
__global__ __launch_bounds__(kThreads) void residualNormKernel(float *x, const float *y, const float *bias,
                                                               int accumulate, const float *gain, bf16 *out, int dim)
{
    __shared__ float scratch[kThreads];
    float *xr = x + static_cast<std::size_t>(blockIdx.x) * dim;
    const float *yr = y + static_cast<std::size_t>(blockIdx.x) * dim;
    float partial = 0.0f;
    for (int c = threadIdx.x; c < dim; c += kThreads)
    {
        const float a = bias ? __fadd_rn(yr[c], bias[c]) : yr[c];
        const float v = accumulate ? __fadd_rn(xr[c], a) : a;
        xr[c] = v;
        partial = fmaf(v, v, partial);
    }
    if (!gain) return;
    const float ss = blockSum(partial, scratch);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(dim)), kNormEps)));
    bf16 *o = out + static_cast<std::size_t>(blockIdx.x) * dim;
    for (int c = threadIdx.x; c < dim; c += kThreads) o[c] = __float2bfloat16_rn(gain[c] * (xr[c] * inv));
}

/** @brief QKV bias and rotate-half 2D RoPE on q and k; one CTA per patch row; writes BF16 [n, 3D]. */
__global__ __launch_bounds__(kThreads) void qkvBiasRopeKernel(const float *y, const float *bias, const float *cos_t,
                                                              const float *sin_t, bf16 *out, int dim, int hd)
{
    const int half = hd / 2;
    const std::size_t row = blockIdx.x;
    const float *yr = y + row * 3 * dim;
    const float *c = cos_t + row * half, *s = sin_t + row * half;
    bf16 *o = out + row * 3 * dim;
    for (int idx = threadIdx.x; idx < 3 * dim; idx += kThreads)
    {
        const int part = idx / dim, j = (idx % dim) % hd;
        if (part == 2)
        {
            o[idx] = __float2bfloat16_rn(__fadd_rn(yr[idx], bias[idx]));
            continue;
        }
        const int lo = idx - j + (j < half ? j : j - half), hi = lo + half, k = j < half ? j : j - half;
        const float x1 = __fadd_rn(yr[lo], bias[lo]), x2 = __fadd_rn(yr[hi], bias[hi]);
        const float v = j < half ? x1 * c[k] - x2 * s[k] : x2 * c[k] + x1 * s[k];
        o[idx] = __float2bfloat16_rn(v);
    }
}

/** @brief Exact max-subtracted softmax of one score row per CTA, normalized, rounded to BF16. */
__global__ __launch_bounds__(kThreads) void softmaxRowsKernel(const float *scores, bf16 *probs, int cols)
{
    __shared__ float scratch[kThreads];
    const float *s = scores + static_cast<std::size_t>(blockIdx.x) * cols;
    bf16 *p = probs + static_cast<std::size_t>(blockIdx.x) * cols;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += kThreads) m = fmaxf(m, s[c]);
    m = blockMax(m, scratch);
    float partial = 0.0f;
    for (int c = threadIdx.x; c < cols; c += kThreads) partial += expf(s[c] - m);
    const float inv = __fdiv_rn(1.0f, blockSum(partial, scratch));
    for (int c = threadIdx.x; c < cols; c += kThreads) p[c] = __float2bfloat16_rn(expf(s[c] - m) * inv);
}

/** @brief SwiGLU over the stacked gate|up GEMM output [rows, 2I] -> BF16 [rows, I]. */
__global__ __launch_bounds__(kThreads) void swigluKernel(const float *gu, int rows, int inter, bf16 *out)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= static_cast<std::size_t>(rows) * inter) return;
    const std::size_t r = idx / inter, j = idx % inter;
    const float g = gu[r * 2 * inter + j], u = gu[r * 2 * inter + inter + j];
    out[idx] = __float2bfloat16_rn(__fdiv_rn(g, 1.0f + expf(-g)) * u);
}

/** @brief Channel-major merge x merge unfold over the zero-padded patch grid -> BF16 [L, D*merge^2]. */
__global__ __launch_bounds__(kThreads) void unfoldKernel(const bf16 *normed, int vit_h, int vit_w, int llm_w, int dim,
                                                         int merge, int cells, bf16 *u)
{
    const int width = dim * merge * merge;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= static_cast<std::size_t>(cells) * width) return;
    const int cell = static_cast<int>(idx / width), e = static_cast<int>(idx % width);
    const int c = e / (merge * merge), k = e % (merge * merge);
    const int y = (cell / llm_w) * merge + k / merge, x = (cell % llm_w) * merge + k % merge;
    u[idx] = y < vit_h && x < vit_w ? normed[(static_cast<std::size_t>(y) * vit_w + x) * dim + c]
                                    : __float2bfloat16_rn(0.0f);
}

/** @brief Aligner hidden layer: bf16(gelu_erf(h + b)). */
__global__ __launch_bounds__(kThreads) void geluBiasKernel(const float *h, const float *bias, int rows, int cols,
                                                           bf16 *out)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= static_cast<std::size_t>(rows) * cols) return;
    const float v = __fadd_rn(h[idx], bias[idx % cols]);
    out[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * 0.70710678118654752440f)));
}

/** @brief Aligner output + bias, permuted into block order, written straight into the bank rows. */
__global__ __launch_bounds__(kThreads) void bankRowsKernel(const float *h, const float *bias, const std::int32_t *perm,
                                                           int slots, int cols, float *bank)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (idx >= static_cast<std::size_t>(slots) * cols) return;
    const int slot = static_cast<int>(idx / cols), c = static_cast<int>(idx % cols);
    const int src = perm[slot];
    if (src < 0 || src >= slots) __trap(); // host-validated; never a silent clamp
    bank[idx] = __fadd_rn(h[static_cast<std::size_t>(src) * cols + c], bias[c]);
}

// ------------------------------------------------------------------ host utils
/** @brief Round FP32 to BF16 bits (round to nearest even; NaN stays NaN). */
std::uint16_t toBF16Bits(float v)
{
    std::uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu)) return static_cast<std::uint16_t>((b >> 16) | 0x40u);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return static_cast<std::uint16_t>(b >> 16);
}

/** @brief Exact IEEE binary16 -> FP32 (for F16 projectors before BF16 rounding). */
float widenF16(std::uint16_t h)
{
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, u;
    if (exp == 0x1Fu) u = sign | 0x7F800000u | (mant << 13);
    else if (exp != 0) u = sign | ((exp + 112u) << 23) | (mant << 13);
    else if (mant == 0) u = sign;
    else
    {
        int e = -1;
        do { ++e; mant <<= 1; } while ((mant & 0x400u) == 0);
        u = sign | ((112u - static_cast<std::uint32_t>(e)) << 23) | ((mant & 0x3FFu) << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/**
 * @brief Row-major C[rows, out] (ldc) = alpha * A[rows, k] (lda, BF16) . W[out, k]^T (ldw, BF16).
 * @details Column-major cuBLAS view: C^T = W . A^T with op(W) = T. FP32 accumulation.
 */
void gemm(cublasHandle_t handle, int out, int rows, int k, const bf16 *w, int ldw, const bf16 *a, int lda, void *c,
          cudaDataType_t c_type, int ldc, float alpha = 1.0f)
{
    const float beta = 0.0f;
    checkBlas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, k, &alpha, w, CUDA_R_16BF, ldw, a, CUDA_R_16BF,
                           lda, &beta, c, c_type, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
              "GemmEx");
}
} // namespace

/** @brief Device-resident owner state; immutable after create() except the workspace and its event. */
struct DeepSeekV4DeviceVisionTower::State
{
    VisionDeviceTowerLayout layout;
    DeviceId device;
    std::uint64_t projector_identity = 0; ///< Host projector content identity (prefix-cache provenance).
    IWorkerGPUContext *worker = nullptr;
    PhysicalMemoryAllocationLease lease;
    std::shared_ptr<DeviceTransferBuffer> storage;
    cudaEvent_t workspace_idle = nullptr; ///< Recorded after each encode; the next encode waits on it.
    std::mutex submission;                ///< Serializes host enqueue of encodes sharing the workspace.

    template <typename T>
    T *at(const VisionDeviceRegion &region) const
    {
        return static_cast<T *>(storage->mutableDeviceData(region.offset));
    }

    /**
     * @brief Run @p work with the context's cuBLAS handle bound to @p stream and the tower workspace.
     * @details Serializes host enqueue (one workspace), orders this encode
     * after the previous one through workspace_idle, binds the tower's own
     * cuBLAS workspace (cublasSetStream resets it), selects default
     * (tensor-core) math and restores the caller's math mode afterwards.
     */
    template <typename Work>
    void submit(cudaStream_t stream, Work &&work)
    {
        std::lock_guard<std::mutex> lock(submission);
        checkCuda(cudaSetDevice(device.gpu_ordinal()), "set device");
        checkCuda(cudaStreamWaitEvent(stream, workspace_idle, 0), "workspace wait");
        {
            const auto blas_scope = worker->acquireBlasSubmission();
            auto *blas = static_cast<cublasHandle_t>(blas_scope.handle());
            checkBlas(cublasSetStream(blas, stream), "SetStream");
            checkBlas(cublasSetWorkspace(blas, at<void>(layout.blas_workspace), layout.blas_workspace.bytes),
                      "SetWorkspace");
            cublasMath_t math = CUBLAS_DEFAULT_MATH;
            checkBlas(cublasGetMathMode(blas, &math), "GetMathMode");
            checkBlas(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH), "SetMathMode");
            try
            {
                work(blas);
            }
            catch (...)
            {
                cublasSetMathMode(blas, math);
                throw;
            }
            checkBlas(cublasSetMathMode(blas, math), "SetMathMode restore");
        }
        checkCuda(cudaEventRecord(workspace_idle, stream), "workspace record");
    }

    /** @brief Enqueue one image; @p rows receives [L, T] FP32 aligner rows in block order. */
    void encodeImage(cublasHandle_t blas, const PromptImagePatches &img, float *rows, cudaStream_t stream,
                     const DeepSeekV4DeviceVisionTower::LayerObserver *observe) const;
};

void DeepSeekV4DeviceVisionTower::State::encodeImage(cublasHandle_t blas, const PromptImagePatches &img, float *rows,
                                                     cudaStream_t stream, const LayerObserver *observe) const
{
    const auto &l = layout;
    const auto &g = l.geometry;
    const int N = img.vit_h * img.vit_w, D = g.dim, I = g.inter, T = g.text_dim, H = g.heads, hd = g.headDim();
    const int K = g.patchWidth(), Kp = l.patch_k_padded, L = img.llm_h * img.llm_w, merge = g.preprocess.merge;
    const std::size_t ND = static_cast<std::size_t>(N) * D;
    float *x = at<float>(l.residual), *y = at<float>(l.gemm_out);
    bf16 *normed = at<bf16>(l.normed), *qkv = at<bf16>(l.qkv), *attn = at<bf16>(l.attention),
         *hidden = at<bf16>(l.hidden), *probs = at<bf16>(l.probs), *patches = at<bf16>(l.patches_bf16);
    float *scores = at<float>(l.scores), *cos_t = at<float>(l.rope_cos), *sin_t = at<float>(l.rope_sin);
    auto *perm = at<std::int32_t>(l.perm);
    // The only request bytes crossing the host boundary: patches and block order.
    checkCuda(cudaMemcpyAsync(at<float>(l.patches_f32), img.patches.data(), img.patches.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
              "patch H2D");
    checkCuda(cudaMemcpyAsync(perm, img.perm.data(), img.perm.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                              stream),
              "block-order H2D");
    patchesToBF16Kernel<<<gridFor(static_cast<std::size_t>(N) * Kp), kThreads, 0, stream>>>(
        at<float>(l.patches_f32), N, K, Kp, patches);
    checkLaunch("patch conversion");
    ropeTableKernel<<<gridFor(static_cast<std::size_t>(N) * (hd / 2)), kThreads, 0, stream>>>(
        N, img.vit_w, hd / 2, at<float>(l.inv_freq), cos_t, sin_t);
    checkLaunch("rope tables");

    // Patch embedding; the first block's ln1 follows in the same row pass.
    gemm(blas, D, N, Kp, at<bf16>(l.patch_w), Kp, patches, Kp, y, CUDA_R_32F, D);
    residualNormKernel<<<N, kThreads, 0, stream>>>(x, y, at<float>(l.patch_b), 0, at<float>(l.blocks.front().ln1),
                                                   normed, D);
    checkLaunch("patch embedding");

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (std::size_t b = 0; b < l.blocks.size(); ++b)
    {
        const auto &blk = l.blocks[b];
        gemm(blas, 3 * D, N, D, at<bf16>(blk.qkv_w), D, normed, D, y, CUDA_R_32F, 3 * D);
        qkvBiasRopeKernel<<<N, kThreads, 0, stream>>>(y, at<float>(blk.qkv_b), cos_t, sin_t, qkv, D, hd);
        checkLaunch("qkv rope");
        // Bidirectional attention, all heads per query-row tile:
        // scores[h, r, c] = scale * q_h[r] . k_h[c]; then softmax; then P . V.
        for (int r0 = 0; r0 < N; r0 += l.attention_rows)
        {
            const int rows_tile = std::min(l.attention_rows, N - r0);
            const float zero = 0.0f, one = 1.0f;
            checkBlas(cublasGemmStridedBatchedEx(
                          blas, CUBLAS_OP_T, CUBLAS_OP_N, N, rows_tile, hd, &scale, qkv + D, CUDA_R_16BF, 3 * D, hd,
                          qkv + static_cast<std::size_t>(r0) * 3 * D, CUDA_R_16BF, 3 * D, hd, &zero, scores,
                          CUDA_R_32F, N, static_cast<long long>(rows_tile) * N, H, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT),
                      "attention scores");
            softmaxRowsKernel<<<H * rows_tile, kThreads, 0, stream>>>(scores, probs, N);
            checkLaunch("attention softmax");
            checkBlas(cublasGemmStridedBatchedEx(
                          blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, rows_tile, N, &one, qkv + 2 * D, CUDA_R_16BF, 3 * D, hd,
                          probs, CUDA_R_16BF, N, static_cast<long long>(rows_tile) * N, &zero,
                          attn + static_cast<std::size_t>(r0) * D, CUDA_R_16BF, D, hd, H, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT),
                      "attention values");
        }
        gemm(blas, D, N, D, at<bf16>(blk.out_w), D, attn, D, y, CUDA_R_32F, D);
        residualNormKernel<<<N, kThreads, 0, stream>>>(x, y, at<float>(blk.out_b), 1, at<float>(blk.ln2), normed, D);
        checkLaunch("attention residual");
        gemm(blas, 2 * I, N, D, at<bf16>(blk.gate_up_w), D, normed, D, y, CUDA_R_32F, 2 * I);
        swigluKernel<<<gridFor(static_cast<std::size_t>(N) * I), kThreads, 0, stream>>>(y, N, I, hidden);
        checkLaunch("swiglu");
        gemm(blas, D, N, I, at<bf16>(blk.down_w), I, hidden, I, y, CUDA_R_32F, D);
        // Residual add, then the next block's ln1 (or the final post_ln).
        const float *next_gain =
            b + 1 < l.blocks.size() ? at<float>(l.blocks[b + 1].ln1) : at<float>(l.post_ln);
        residualNormKernel<<<N, kThreads, 0, stream>>>(x, y, nullptr, 1, next_gain, normed, D);
        checkLaunch("mlp residual");
        if (observe) (*observe)(x, ND, false);
    }
    if (observe) (*observe)(normed, ND, true);

    // Aligner: unfold -> mm.1 + GELU -> mm.2 -> bias + block order into the bank.
    const int U = g.unfoldWidth();
    unfoldKernel<<<gridFor(static_cast<std::size_t>(L) * U), kThreads, 0, stream>>>(normed, img.vit_h, img.vit_w,
                                                                                    img.llm_w, D, merge, L, hidden);
    checkLaunch("aligner unfold");
    gemm(blas, T, L, U, at<bf16>(l.mm1_w), U, hidden, U, y, CUDA_R_32F, T);
    geluBiasKernel<<<gridFor(static_cast<std::size_t>(L) * T), kThreads, 0, stream>>>(y, at<float>(l.mm1_b), L, T,
                                                                                      hidden);
    checkLaunch("aligner gelu");
    gemm(blas, T, L, T, at<bf16>(l.mm2_w), T, hidden, T, y, CUDA_R_32F, T);
    bankRowsKernel<<<gridFor(static_cast<std::size_t>(L) * T), kThreads, 0, stream>>>(y, at<float>(l.mm2_b), perm, L,
                                                                                      T, rows);
    checkLaunch("bank rows");
    if (observe) (*observe)(rows, static_cast<std::size_t>(L) * T, false);
}

DeepSeekV4DeviceVisionTower::DeepSeekV4DeviceVisionTower(std::unique_ptr<State> state) : state_(std::move(state)) {}

DeepSeekV4DeviceVisionTower::~DeepSeekV4DeviceVisionTower()
{
    // The owning participant retired its admission stream before the last
    // request payload (and with it this tower) is released; the event is the
    // only native object this owner created.
    if (state_ && state_->workspace_idle) cudaEventDestroy(state_->workspace_idle);
}

DeviceId DeepSeekV4DeviceVisionTower::device() const noexcept { return state_->device; }
std::uint64_t DeepSeekV4DeviceVisionTower::producerIdentity() const noexcept { return state_->projector_identity; }
int DeepSeekV4DeviceVisionTower::width() const noexcept { return state_->layout.geometry.text_dim; }
const VisionPreprocessConfig &DeepSeekV4DeviceVisionTower::preprocessConfig() const noexcept
{
    return state_->layout.geometry.preprocess;
}
const VisionDeviceTowerLayout &DeepSeekV4DeviceVisionTower::layout() const noexcept { return state_->layout; }
std::size_t DeepSeekV4DeviceVisionTower::claimedBytes() const noexcept { return state_->lease.bytes(); }

void DeepSeekV4DeviceVisionTower::validate(std::span<const PromptImagePatches> images) const
{
    const auto &l = state_->layout;
    const int K = l.geometry.patchWidth(), merge = l.geometry.preprocess.merge;
    if (images.size() > static_cast<std::size_t>(kMaxImagesPerRequest))
        throw std::invalid_argument("DeepSeek-V4 device vision tower: too many images");
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        const auto &img = images[i];
        const std::string who = "DeepSeek-V4 device vision image " + std::to_string(i);
        if (img.vit_h <= 0 || img.vit_w <= 0 || img.vit_h > l.max_patches || img.vit_w > l.max_patches ||
            img.vit_h * img.vit_w > l.max_patches)
            throw std::invalid_argument(who + " exceeds the admitted patch grid");
        if (img.llm_h != (img.vit_h + merge - 1) / merge || img.llm_w != (img.vit_w + merge - 1) / merge)
            throw std::invalid_argument(who + " has an aligner grid inconsistent with its patch grid");
        const int L = img.llm_h * img.llm_w;
        if (L > l.max_slots || img.perm.size() != static_cast<std::size_t>(L))
            throw std::invalid_argument(who + " block order does not cover its aligner grid");
        for (const auto p : img.perm)
            if (p < 0 || p >= L) throw std::invalid_argument(who + " block order is out of range");
        if (img.patches.size() != static_cast<std::size_t>(img.vit_h) * img.vit_w * K)
            throw std::invalid_argument(who + " has inconsistent patch pixels");
    }
}

void DeepSeekV4DeviceVisionTower::encodeIntoBank(std::span<const PromptImagePatches> images, float *bank_rows,
                                                 std::size_t bank_row_capacity, void *stream) const
{
    if (!stream) throw std::invalid_argument("DeepSeek-V4 device vision tower requires an exact non-null stream");
    if (!bank_rows) throw std::invalid_argument("DeepSeek-V4 device vision tower has no bank");
    validate(images);
    const auto &l = state_->layout;
    const std::size_t T = static_cast<std::size_t>(l.geometry.text_dim);
    if (bank_row_capacity < learnedRowCount())
        throw std::invalid_argument("DeepSeek-V4 bank cannot hold the sentinel rows");
    for (const auto &img : images)
        if (img.bank_row < learnedRowCount() || img.bank_row > bank_row_capacity ||
            img.slotCount() > bank_row_capacity - img.bank_row)
            throw std::invalid_argument("DeepSeek-V4 device vision image rows exceed the admitted bank");
    auto *native = static_cast<cudaStream_t>(stream);
    state_->submit(native, [&](cublasHandle_t blas) {
        // Learned sentinel rows [0, 5) come from the resident weights (D2D).
        checkCuda(cudaMemcpyAsync(bank_rows, state_->at<float>(l.sentinels), learnedRowCount() * T * sizeof(float),
                                  cudaMemcpyDeviceToDevice, native),
                  "sentinel rows");
        // Images run one after another on this stream, reusing the workspace.
        for (const auto &img : images) state_->encodeImage(blas, img, bank_rows + img.bank_row * T, native, nullptr);
    });
}

void DeepSeekV4DeviceVisionTower::encodeImageWithObserver(const PromptImagePatches &image, void *stream,
                                                          const LayerObserver &observe) const
{
    if (!stream) throw std::invalid_argument("DeepSeek-V4 device vision trace requires an exact non-null stream");
    if (!observe) throw std::invalid_argument("DeepSeek-V4 device vision trace requires an observer");
    validate(std::span<const PromptImagePatches>(&image, 1));
    const auto &l = state_->layout;
    // Rows land in the score region, dead after attention (L*T <= H*tile*N).
    if (image.slotCount() * static_cast<std::size_t>(l.geometry.text_dim) * sizeof(float) > l.scores.bytes)
        throw std::invalid_argument("DeepSeek-V4 device vision trace output does not fit its scratch");
    auto *native = static_cast<cudaStream_t>(stream);
    state_->submit(native, [&](cublasHandle_t blas) {
        state_->encodeImage(blas, image, state_->at<float>(l.scores), native, &observe);
    });
}

std::shared_ptr<const DeepSeekV4DeviceVisionTower> DeepSeekV4DeviceVisionTower::create(
    const DeepSeekV4VisionEncoder &host, DeviceId device, PhysicalMemoryAuthority &memory)
{
    if (!device.is_cuda()) throw std::invalid_argument("DeepSeek-V4 device vision tower requires a CUDA device");
    auto state = std::make_unique<State>();
    state->device = device;
    state->layout = VisionDeviceTowerLayout::plan(host.geometry());
    state->projector_identity = host.projectorIdentity();
    const auto &l = state->layout;
    const auto &g = l.geometry;
    // The admitted line must cover the complete allocation before it exists.
    state->lease = memory.claimNewAllocation(device, PhysicalMemoryOwner::VisionDeviceTower, l.totalBytes());
    state->worker = &GPUDeviceContextPool::instance().getContext(device);

    const std::size_t D = static_cast<std::size_t>(g.dim), I = static_cast<std::size_t>(g.inter),
                      T = static_cast<std::size_t>(g.text_dim), K = static_cast<std::size_t>(g.patchWidth()),
                      Kp = static_cast<std::size_t>(l.patch_k_padded);
    state->worker->submitAndWait([&] {
        state->storage = TransferEngine::instance().allocateDeviceTransferBuffer(l.totalBytes(), device);
        auto *stream = static_cast<cudaStream_t>(state->worker->defaultStream());
        if (!stream) throw std::logic_error("DeepSeek-V4 device vision tower load has no exact stream");
        checkCuda(cudaEventCreateWithFlags(&state->workspace_idle, cudaEventDisableTiming), "event create");
        // Upload one region at a time through a bounded host staging vector;
        // load is a setup lifecycle boundary, so each upload completes before
        // the staging is reused.
        std::vector<std::uint16_t> half;
        std::vector<float> full;
        const auto upload = [&](const VisionDeviceRegion &region, const void *src, std::size_t bytes)
        {
            if (bytes != region.bytes) throw std::logic_error("DeepSeek-V4 device vision weight extent mismatch");
            checkCuda(cudaMemcpyAsync(state->storage->mutableDeviceData(region.offset), src, bytes,
                                      cudaMemcpyHostToDevice, stream),
                      "weight upload");
            if (!state->worker->synchronizeStreamChecked(stream))
                throw std::runtime_error("DeepSeek-V4 device vision weight upload failed");
        };
        const auto vec = [&](const VisionDeviceRegion &region, const std::vector<float> &v)
        { upload(region, v.data(), v.size() * sizeof(float)); };
        // Append a matrix's rows as BF16 into `half`, padding columns to `cols`.
        const auto appendMatrix = [&](const VisionMatrix &m, std::size_t cols)
        {
            const std::size_t rows = static_cast<std::size_t>(m.rows), in = static_cast<std::size_t>(m.cols);
            const std::size_t base = half.size();
            half.resize(base + rows * cols, 0);
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t c = 0; c < in; ++c)
                {
                    const std::size_t i = r * in + c;
                    std::uint16_t bits;
                    switch (m.precision)
                    {
                    case VisionHostPrecision::BF16: bits = m.half_bits[i]; break;
                    case VisionHostPrecision::F16: bits = toBF16Bits(widenF16(m.half_bits[i])); break;
                    default: bits = toBF16Bits(m.f32[i]); break;
                    }
                    half[base + r * cols + c] = bits;
                }
        };
        const auto mat = [&](const VisionDeviceRegion &region, std::initializer_list<const VisionMatrix *> parts,
                             std::size_t cols)
        {
            half.clear();
            for (const auto *m : parts) appendMatrix(*m, cols);
            upload(region, half.data(), half.size() * sizeof(std::uint16_t));
        };
        if (host.patch_w_.rows != static_cast<int>(D) || host.patch_w_.cols != static_cast<int>(K))
            throw std::logic_error("DeepSeek-V4 device vision patch embedding geometry mismatch");
        mat(l.patch_w, {&host.patch_w_}, Kp);
        vec(l.patch_b, host.patch_b_);
        for (std::size_t b = 0; b < l.blocks.size(); ++b)
        {
            const auto &src = host.blocks_[b];
            const auto &dst = l.blocks[b];
            vec(dst.ln1, src.ln1);
            mat(dst.qkv_w, {&src.qkv_w}, D);
            vec(dst.qkv_b, src.qkv_b);
            mat(dst.out_w, {&src.out_w}, D);
            vec(dst.out_b, src.out_b);
            vec(dst.ln2, src.ln2);
            mat(dst.gate_up_w, {&src.gate_w, &src.up_w}, D); // stacked [gate; up] = [2I, D]
            mat(dst.down_w, {&src.down_w}, I);
        }
        vec(l.post_ln, host.post_ln_);
        mat(l.mm1_w, {&host.mm1_w_}, static_cast<std::size_t>(g.unfoldWidth()));
        vec(l.mm1_b, host.mm1_b_);
        mat(l.mm2_w, {&host.mm2_w_}, T);
        vec(l.mm2_b, host.mm2_b_);
        // Bank rows 0..4 by sentinel type; IMAGE repeats PAD and is never named
        // (DeepSeekV4PromptImageEncoder's host bank uses the same rows).
        full.clear();
        for (int t = 0; t < kImageSentinelCount; ++t)
        {
            const auto role = static_cast<ImageSentinel>(t);
            const auto &row = host.sentinel(role == ImageSentinel::Image ? ImageSentinel::Pad : role);
            full.insert(full.end(), row.begin(), row.end());
        }
        vec(l.sentinels, full);
        // Rotary inverse frequencies, computed exactly as the host tower does.
        const int half_dim = g.headDim() / 2;
        full.assign(static_cast<std::size_t>(g.headDim() / 4), 0.0f);
        for (std::size_t j = 0; j < full.size(); ++j)
            full[j] = static_cast<float>(1.0 / std::pow(kRopeTheta, (2.0 * static_cast<double>(j)) / half_dim));
        vec(l.inv_freq, full);
    });
    LOG_INFO("[Vision] DeepSeek-V4 device tower on " << device.toString() << ": weights "
             << (l.weight_bytes >> 20) << " MiB, workspace " << (l.workspace_bytes >> 20) << " MiB (BF16 tensor-core GEMMs)");
    return std::shared_ptr<const DeepSeekV4DeviceVisionTower>(new DeepSeekV4DeviceVisionTower(std::move(state)));
}

std::shared_ptr<const DeepSeekV4DeviceVisionTower> DeepSeekV4DeviceVisionTower::load(
    const std::string &path, const IMPIContext &mpi, int text_dim, DeviceId device, PhysicalMemoryAuthority &memory)
{
    // The parsed host tower is transient load staging (admitted on the host
    // VisionHostTower line); only the device copy outlives this call.
    const auto host = DeepSeekV4VisionEncoder::load(path, mpi, text_dim);
    return create(*host, device, memory);
}
} // namespace llaminar2::deepseek4
