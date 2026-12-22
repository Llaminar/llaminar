/**
 * @file ROCmSwiGLUDecodeEquivalentMath.h
 * @brief Canonical ROCm SwiGLU and Q8 publication arithmetic for decode.
 *
 * Serial M=1 decode computes SwiGLU into an FP32 row and then publishes that
 * row as 32-value Q8 blocks. Grouped MTP decode fuses those two operations so
 * several routed expert rows can be published economically in one launch.
 * The fused implementation must preserve every FP32 rounding boundary from
 * the serial implementation: changing the exponential, reciprocal, clamp, or
 * conversion sequence can change a Q8 byte or its scale and therefore change
 * all downstream verifier state.
 *
 * Keep the scalar operations in this header shared by standalone SwiGLU,
 * serial Q8 publication, fused prefill publication, and grouped MoE decode.
 * Kernel launch geometry and max reductions may differ, but no caller should
 * spell out an alternative mathematically-equivalent expression.
 */

#pragma once

#include <hip/hip_runtime.h>

#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/MoEProjectionNumericalContract.h"

#include <cmath>
#include <cstdint>

namespace llaminar2::rocm::decode_equivalent
{

/**
 * @brief Evaluate one FP32 SwiGLU element using serial-decode arithmetic.
 *
 * CUDA and ROCm must publish the same block scale when an expert changes
 * placement. The shared device contract therefore owns sigmoid range
 * reduction and its polynomial instead of delegating to vendor `expf()`
 * implementations. Grouped and serial kernels call this wrapper so neither
 * backend grows an alternative expression tree.
 *
 * @param gate One gate-projection value.
 * @param up The corresponding up-projection value.
 * @return `silu(gate) * up` with the serial-decode operation sequence.
 */
__device__ __forceinline__ float swigluValue(float gate, float up)
{
    return llaminar2::device_swiglu_contract::swigluValue(gate, up);
}

/**
 * @brief Clamped SwiGLU element for experts with a model operand limit.
 *
 * A separate overload, not a defaulted limit, so that unclamped callers keep
 * the exact two-operand program above (register-capped gfx906 megakernels
 * certify spill-free against it).
 *
 * @param gate One gate-projection value.
 * @param up The corresponding up-projection value.
 * @param limit Model operand clamp, or <= 0 for the unclamped value.
 * @return `silu(min(gate, limit)) * clamp(up, -limit, limit)`.
 */
__device__ __forceinline__ float swigluValue(float gate, float up, float limit)
{
    return llaminar2::device_swiglu_contract::swigluValue(gate, up, limit);
}

/**
 * @brief Derive the canonical symmetric Q8 scale for one 32-value block.
 *
 * @param maximum_absolute_value Maximum absolute FP32 value in the block.
 * @return FP32 scale used to map the block to the signed [-127, 127] range.
 */
__device__ __forceinline__ float q8Scale(float maximum_absolute_value)
{
    return llaminar2::device_q8_activation_contract::scale(
        maximum_absolute_value);
}

/**
 * @brief Quantize one value from its published Q8 block scale.
 * @param value FP32 activation value to quantize.
 * @param block_scale Positive scale returned by q8Scale().
 * @return Signed integer in the inclusive [-127, 127] range.
 */
__device__ __forceinline__ int32_t quantizeQ8FromScale(
    float value,
    float block_scale)
{
    return llaminar2::device_q8_activation_contract::quantize(
        value, block_scale);
}

/**
 * @brief Quantize one SwiGLU value with serial M=1 Q8 rounding semantics.
 *
 * Serial decode rounds the scaled FP32 value to an integral value first, then
 * saturates that rounded value before converting to integer storage. This
 * retains RNE-before-saturation without an out-of-range float-to-int cast.
 *
 * @param value FP32 activation value to quantize.
 * @param inverse_scale Reciprocal of the block's canonical Q8 scale.
 * @return Signed integer in the inclusive [-127, 127] range.
 */
__device__ __forceinline__ int32_t quantizeQ8(
    float value,
    float inverse_scale)
{
    // Preserve rounded-multiply/RNE order, then bound the rounded float before
    // integer conversion. Finite values can exceed INT32 under explicit Q8
    // half-range saturation; converting before saturation is not defined.
    const float rounded = rintf(value * inverse_scale);
    const float bounded = fminf(127.0f, fmaxf(-127.0f, rounded));
    return static_cast<int32_t>(bounded);
}

} // namespace llaminar2::rocm::decode_equivalent
