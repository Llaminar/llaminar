/**
 * @file ROCmGroupedVerifierHCHeadShardFloat.hip
 * @brief 1024-thread zero-spill BF16/FP16/FP32 + Q8_0 mixed terminal HC Head megakernel shard.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCHead.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Float.cuh"

namespace llaminar2::rocm::grouped_verifier_hc_head
{
namespace
{
    using namespace grouped_verifier;

    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCHead1024FloatKernel(GroupedVerifierHCHeadInvocation inv)
    {
        __shared__ alignas(64) float lds_buf[kPrefix1024LdsFloats];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;

        std::size_t tail_off = 0;
        const VerifierHCScratch sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;
        runHCPrefix1024Mixed<false, false, false>(
            inv.hc, sc, live, inv.two_term_up, decoder, lds_buf, gridDim.x, barrier_phase);
    }
} // namespace

namespace detail
{
    const void *getHCHeadVerifierKernelFloat() noexcept
    {
        return reinterpret_cast<const void *>(&groupedVerifierHCHead1024FloatKernel);
    }
} // namespace detail
} // namespace llaminar2::rocm::grouped_verifier_hc_head
