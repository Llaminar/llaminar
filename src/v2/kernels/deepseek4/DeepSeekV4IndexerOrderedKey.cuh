#pragma once
namespace llaminar2::deepseek4::cuda_detail {
__device__ inline unsigned orderedKey(float value)
{
    // Bit-level zero test (an FTZ compare would also map subnormals to zero);
    // -0 ties +0, as in the CPU comparator.
    const unsigned raw = __float_as_uint(value);
    const unsigned bits = (raw & 0x7FFFFFFFu) == 0 ? 0u : raw;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

}
