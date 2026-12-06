/**
 * @file ROCmGroupedVerifierHCHead.hip
 * @brief Persistent 60x1024 cooperative ROCm terminal HC Head megakernel (TwoTermQ8 + SingleQ8)
 *        plus complete 19-codebook generic fallback for M = 1..16 live rows.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCHead.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_hc_head
{
namespace
{
    using namespace grouped_verifier;

    template <bool TwoTermUp>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCHead1024Q8Kernel(GroupedVerifierHCHeadInvocation inv)
    {
        __shared__ float lds_prefix[kPrefix1024LdsFloats];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;
        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        unsigned barrier_phase = 0u;
        executeVerifierHCPrefix1024Q8<false, false, TwoTermUp>(
            inv.hc, hc_sc, live, lds_prefix, barrier_phase);
    }

    /** @brief Complete 19-codebook generic terminal HC Head kernel (TwoTermQ8 or SingleQ8). */
    __global__ __launch_bounds__(kThreads, 1)
    void groupedVerifierHCHeadGenericKernel(GroupedVerifierHCHeadInvocation inv)
    {
        __shared__ float lds_buf[4096];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live <= 0)
            return;
        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        if (inv.two_term_up)
        {
            executeVerifierHCPrefix<-1, -1, false>(inv.hc, hc_sc, live, decoder, lds_buf, barrier_phase);
            return;
        }

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const int blocks_r = R >> 5;

        // Phase 1: Optional PrevWrite + BranchRMSNorm + normQ8
        {
            const int total_branches = live * 4;
            for (int task = bid; task < total_branches; task += gdim)
            {
                const int row = task >> 2;
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const float *branch_gain = inv.hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H);
                float partial = 0.0f;
                if (inv.hc.has_previous_write)
                {
                    const float gate = qwen4exp::branch_norm_native::residualGate(inv.hc.prev_write_gates[task]);
                    const float *res = inv.hc.prev_write_residual + base;
                    const float *blk = inv.hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                    for (int c = tid; c < H; c += kThreads)
                    {
                        const float x = qwen4exp::branch_norm_native::residualValue(res[c], gate, blk[c]);
                        inv.hc.trunk_out[base + static_cast<std::size_t>(c)] = x;
                        partial = fmaf(x, x, partial);
                    }
                }
                else
                {
                    const float *src = inv.hc.trunk_out + base;
                    for (int c = tid; c < H; c += kThreads)
                    {
                        const float x = src[c];
                        partial = fmaf(x, x, partial);
                    }
                }
                (void)qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, lds_buf, static_cast<unsigned>(tid), true);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, inv.hc.hc_eps);
                for (int c = tid; c < H; c += kThreads)
                {
                    inv.hc.normalized_out[base + static_cast<std::size_t>(c)] =
                        qwen4exp::branch_norm_native::normalizedElement(
                            inv.hc.trunk_out[base + static_cast<std::size_t>(c)], inv_rms, branch_gain[c]);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int b_per_h = H >> 5;
                const int sg = tid >> 5;
                const int wl = tid & 31;
                for (int b = sg; b < b_per_h; b += 8)
                {
                    const std::size_t off = base + static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const std::size_t blk = static_cast<std::size_t>(task) * static_cast<std::size_t>(b_per_h) + static_cast<std::size_t>(b);
                    quantizeBlock32Exact<false>(inv.hc.normalized_out[off], hc_sc.normQ8(), hc_sc.normMeta(), off, blk);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier(hc_sc.bar, grid_size, barrier_phase);
        }

        // Phase 2: Complete 19-codebook hc_down [R, 4*H]
        float *raw_down_dst = inv.hc.raw_down_out ? inv.hc.raw_down_out : hc_sc.hcDownPartials();
        orderedQuantisedProjMultiRow<-1, false>(
            inv.hc.hc_down.quantised, inv.hc.hc_down.k_partitions, live, R, 4 * H,
            hc_sc.normQ8(), hc_sc.normMeta(), decoder, lds_buf,
            DirectRowMajorStore{raw_down_dst, R});
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // Phase 3a: /4-SiLU + SingleQ8
        {
            const int total_r_blks = live * blocks_r;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            for (int b = bid * 8 + sg; b < total_r_blks; b += gdim * 8)
            {
                const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                const float scaled = raw_down_dst[off] * 0.25f;
                const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (inv.hc.activated_down_out) inv.hc.activated_down_out[off] = value;
                if (!isfinite(value)) __builtin_trap();
                quantizeBlock32Exact<false>(value, hc_sc.downP(), hc_sc.downPMeta(), off, static_cast<std::size_t>(b));
            }
            gridBarrier(hc_sc.bar, grid_size, barrier_phase);
        }

        // Phase 3b: Complete 19-codebook SingleQ8 hc_up [4*H, R]
        orderedQuantisedProjMultiRow<-1, false>(
            inv.hc.hc_up.quantised, inv.hc.hc_up.k_partitions, live, 4 * H, R,
            hc_sc.downP(), hc_sc.downPMeta(), decoder, lds_buf,
            DirectRowMajorStore{inv.hc.read_logits_out, 4 * H});
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // Phase 3c: ResidualRead -> mixed_out
        const int total_out = live * H;
        for (int idx = bid * kThreads + tid; idx < total_out; idx += gdim * kThreads)
        {
            const int row = idx / H;
            const int ch = idx - row * H;
            const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
            float mixed = 0.0f;
            for (int br = 0; br < 4; ++br)
            {
                const std::size_t off = row4 + static_cast<std::size_t>(br * H + ch);
                mixed = appendReadBranch0ULP(mixed, inv.hc.read_logits_out[off], inv.hc.normalized_out[off]);
            }
            inv.hc.mixed_out[idx] = mixed * 0.25f;
        }
    }
} // namespace

std::size_t groupedVerifierHCHeadScratchBytes(int row_capacity, int hidden, int low_rank) noexcept
{
    return hcPrefixScratchBytes(row_capacity, hidden, low_rank);
}

hipError_t prepareROCmGroupedVerifierHCHead(
    const GroupedVerifierHCHeadInvocation &invocation,
    int device_ordinal,
    GroupedVerifierHCHeadAdmission &admission) noexcept
{
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hc.hidden <= 0 || (invocation.hc.hidden % 64) != 0 ||
        invocation.hc.low_rank <= 0 || (invocation.hc.low_rank % 32) != 0 ||
        !invocation.hc.trunk_out || !invocation.hc.norm_gain || !invocation.hc.normalized_out ||
        !invocation.hc.mixed_out ||
        invocation.hc.hc_down.encoding != WeightEncoding::NativeQuantised ||
        invocation.hc.hc_up.encoding != WeightEncoding::NativeQuantised ||
        !invocation.scratch ||
        invocation.scratch_bytes < groupedVerifierHCHeadScratchBytes(
            invocation.row_capacity, invocation.hc.hidden, invocation.hc.low_rank))
    {
        return hipErrorInvalidValue;
    }

    const bool fast_q8 =
        (invocation.hc.hc_down.quantised.codebook_id == 19) &&
        (invocation.hc.hc_up.quantised.codebook_id == 19);
    const void *fn = nullptr;
    int launch_threads = kThreads;
    if (fast_q8)
    {
        fn = invocation.two_term_up
            ? reinterpret_cast<const void *>(&groupedVerifierHCHead1024Q8Kernel<true>)
            : reinterpret_cast<const void *>(&groupedVerifierHCHead1024Q8Kernel<false>);
        launch_threads = kThreads1024;
    }
    else
    {
        if (!invocation.hc.read_logits_out)
            return hipErrorInvalidValue;
        fn = reinterpret_cast<const void *>(&groupedVerifierHCHeadGenericKernel);
        launch_threads = kThreads;
    }

    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess) return st;

    int cu_count = 0;
    st = hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device_ordinal);
    int max_blocks_per_cu = 0;
    if (st == hipSuccess && cu_count > 0)
        st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    GroupedVerifierHCHeadInvocation bound = invocation;
    bound.hc.injection = {};
    bound.hc.injection_out = nullptr;
    if (bound.hc.optional_read_logits_omittable && fast_q8 && (bound.hc.low_rank >> 5) <= 10)
        bound.hc.read_logits_out = nullptr;
    if (!fast_q8)
    {
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidDevice;
    }

    admission.invocation = bound;
    admission.function = fn;
    admission.block_dim = static_cast<unsigned>(launch_threads);
    admission.grid_dim = static_cast<unsigned>(cu_count * (fast_q8 ? 1 : std::min(max_blocks_per_cu, 4)));
    return hipSuccess;
}

hipError_t launchROCmGroupedVerifierHCHead(
    const GroupedVerifierHCHeadAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!stream || !admission.function || admission.grid_dim == 0u || admission.block_dim == 0u)
        return hipErrorInvalidValue;
    GroupedVerifierHCHeadInvocation arg = admission.invocation;
    void *params[] = {&arg};
    return hipLaunchKernel(
        admission.function,
        dim3(admission.grid_dim, 1u, 1u),
        dim3(admission.block_dim, 1u, 1u),
        params,
        0u,
        stream);
}
} // namespace llaminar2::rocm::grouped_verifier_hc_head
