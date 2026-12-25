/**
 * @file CUDARetainedPrefillSPHC.cu
 * @brief Fast Q8_0 IMMA persistent cooperative CUDA SP-HC megakernel, WriteOnly kernel,
 *        and host dispatcher (0-ULP, 0B spills).
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillSPHC.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"

#include <algorithm>
#include <array>
#include <mutex>

namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::retained_prefill_sp_hc
{
namespace
{
    constexpr std::size_t align256(std::size_t n) noexcept
    {
        return (n + 255u) & ~std::size_t(255u);
    }

    /** @brief Write-only terminal L47 FFN residual write (with optional fused PeerPush RS + Trunk AllGather). */
    __global__ __launch_bounds__(256, 2)
    void cudaRetainedPrefillSPHCWriteOnlyKernel(PrefillSPHCInvocation inv)
    {
        const int raw_live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        const int global_live = max(0, min(inv.row_capacity, raw_live));
        if (global_live <= 0)
            return;

        if (detail::phase0CUDAPeerPushReduceScatter(inv, global_live))
            return;

        const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
        const int local_live = slice.row_count;
        if (local_live > 0)
        {
            const int H = inv.hidden;
            const int vh = H >> 2;
            const int total_tasks = local_live * 4;
            const int tid = static_cast<int>(threadIdx.x);
            const float *res_base = inv.read_global_trunk_offset
                ? (inv.prev_write_residual + static_cast<std::size_t>(slice.row_start) * 4u * static_cast<std::size_t>(H))
                : inv.prev_write_residual;
            const float *blk_base = inv.read_global_block_offset
                ? (inv.prev_write_block + static_cast<std::size_t>(slice.row_start) * static_cast<std::size_t>(H))
                : inv.prev_write_block;

            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int row = task >> 2;
                const float g0 = qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[task]);
                const auto *res4 = reinterpret_cast<const float4 *>(res_base + static_cast<std::size_t>(task) * static_cast<std::size_t>(H));
                const auto *blk4 = reinterpret_cast<const float4 *>(blk_base + static_cast<std::size_t>(row) * static_cast<std::size_t>(H));
                auto *out4 = reinterpret_cast<float4 *>(inv.trunk_out + static_cast<std::size_t>(task) * static_cast<std::size_t>(H));
                for (int i = tid; i < vh; i += 256)
                {
                    const float4 rv = res4[i];
                    const float4 bv = blk4[i];
                    out4[i] = make_float4(
                        qwen4exp::branch_norm_native::residualValue(rv.x, g0, bv.x),
                        qwen4exp::branch_norm_native::residualValue(rv.y, g0, bv.y),
                        qwen4exp::branch_norm_native::residualValue(rv.z, g0, bv.z),
                        qwen4exp::branch_norm_native::residualValue(rv.w, g0, bv.w));
                }
            }
        }

        detail::phase4CUDAPeerPushAllGather(inv, inv.trunk_out, global_live);
    }

    int cachedCoopGrid(int device_ordinal, const void *kernel_fn) noexcept
    {
        if (device_ordinal < 0 || !kernel_fn)
            return 0;
        int prev_dev = -1;
        const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (prev_dev != device_ordinal && cudaSetDevice(device_ordinal) != cudaSuccess)
            return 0;

        int sm_count = 0;
        try
        {
            sm_count = llaminar2::cudaHardwareMetadata().at(device_ordinal).sm_count;
        }
        catch (...)
        {
            sm_count = 0;
        }
        int blocks_per_sm = 0;
        const bool ok =
            (sm_count > 0) &&
            (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel_fn, 256, 0) == cudaSuccess) &&
            (blocks_per_sm > 0);
        if (had_prev && prev_dev != device_ordinal)
            (void)cudaSetDevice(prev_dev);
        if (!ok)
            return 0;

        // Match NativeCoResidencyReservation::reserveProcessors(sm_count > 16 ? 2 : 0)
        // used by CUDARetainedPrefill{GDN,QSA,HCFFN} (e.g. 80 * 2 = 160 on RTX 3090).
        const int usable_sms = (sm_count > 16)
            ? (sm_count - 2)
            : sm_count;
        return usable_sms * blocks_per_sm;
    }

    const void *selectSPHCKernelFn(const PrefillSPHCInvocation &inv, bool &valid) noexcept
    {
        valid = true;
        if (inv.write_only)
            return reinterpret_cast<const void *>(cudaRetainedPrefillSPHCWriteOnlyKernel);
        const bool fast_q8 =
            inv.hc_down.encoding == WeightEncoding::NativeQuantised &&
            inv.hc_up.encoding == WeightEncoding::NativeQuantised &&
            inv.hc_down.quantised.codebook_id == 19u &&
            inv.hc_up.quantised.codebook_id == 19u &&
            (inv.hc_injection.encoding != WeightEncoding::NativeQuantised ||
             inv.hc_injection.quantised.codebook_id == 19u);
        if (fast_q8)
            return reinterpret_cast<const void *>(detail::cudaRetainedPrefillSPHCKernel<0>);
        const bool fast_iq4nl =
            inv.hc_down.encoding == WeightEncoding::NativeQuantised &&
            inv.hc_up.encoding == WeightEncoding::NativeQuantised &&
            inv.hc_down.quantised.codebook_id == 4u &&
            inv.hc_up.quantised.codebook_id == 4u &&
            (inv.hc_injection.encoding != WeightEncoding::NativeQuantised ||
             inv.hc_injection.quantised.codebook_id == 4u ||
             inv.hc_injection.quantised.codebook_id == 19u);
        if (fast_iq4nl)
            return reinterpret_cast<const void *>(detail::cudaRetainedPrefillSPHCKernel<1>);
        if (!inv.hc_normalized_out)
        {
            valid = false;
            return nullptr;
        }
        return detail::getCUDASPHCCompatKernelFn();
    }
} // namespace

    std::size_t prefillSPHCScratchBytes(int local_row_capacity, int hidden, int low_rank) noexcept
    {
        if (local_row_capacity <= 0 || hidden <= 0 || (hidden & 31) != 0 || low_rank <= 0 || (low_rank & 31) != 0)
            return 0u;
        const std::size_t M = static_cast<std::size_t>(local_row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        const std::size_t k4 = 4u * H;
        const std::size_t bpr4 = k4 >> 5;
        const std::size_t bprR = R >> 5;
        const std::size_t bprH = H >> 5;

        std::size_t off = 0u;
        off += align256(M * k4 * sizeof(int8_t));                          // 0: norm_q8
        off += align256(M * bpr4 * sizeof(float));                         // 1: norm_scales
        off += align256(std::max(M * bpr4 * 4u * sizeof(std::int16_t),
                                 M * 4u * sizeof(float)));                 // 2: norm_sums / inv_rms_buf
        off += align256(std::max(M * R * sizeof(int8_t),
                                 M * 16u * sizeof(float)));                // 3: down_p_codes / inj_partials
        off += align256(M * bprR * sizeof(float));                         // 4: down_p_sc
        off += align256(M * R * sizeof(int8_t));                           // 5: down_r_codes
        off += align256(M * bprR * sizeof(float));                         // 6: down_r_sc
        off += align256(M * H * sizeof(int8_t));                           // 7: compat mixed_q8
        off += align256(M * bprH * sizeof(float));                         // 8: compat mixed_scales
        off += align256(M * bprH * 4u * sizeof(std::int16_t));             // 9: compat mixed_sums
        return off;
    }

    bool preparePrefillSPHCInvocation(PrefillSPHCInvocation &inv) noexcept
    {
        if (inv.row_capacity <= 0 || inv.local_row_capacity <= 0 ||
            inv.participants < 2 || inv.rank < 0 || inv.rank >= inv.participants ||
            inv.hidden <= 0 || (inv.hidden & 31) != 0)
            return false;

        const bool has_fused_peer = (inv.peer_rs_input != nullptr) || (inv.peer_ag_output != nullptr);
        if (has_fused_peer)
        {
            const auto &pb = inv.peer_push;
            if (!pb.endpoints || !pb.abort ||
                pb.rank != inv.rank ||
                pb.layout.participants != inv.participants ||
                pb.layout.blocks == 0u ||
                pb.layout.bank_elements / PeerPushLayout::elements_per_block != pb.layout.blocks)
                return false;

            const auto rangesOverlap = [](const void *a_ptr, std::size_t a_bytes,
                                          const void *b_ptr, std::size_t b_bytes) noexcept {
                const auto a = reinterpret_cast<std::uintptr_t>(a_ptr);
                const auto b = reinterpret_cast<std::uintptr_t>(b_ptr);
                return (a > UINTPTR_MAX - a_bytes) || (b > UINTPTR_MAX - b_bytes) ||
                       (a < b + b_bytes && b < a + a_bytes);
            };
            if (inv.peer_rs_input)
            {
                if (!inv.has_previous_write || !inv.prev_write_block ||
                    (reinterpret_cast<std::uintptr_t>(inv.peer_rs_input) % alignof(float)) != 0u ||
                    (reinterpret_cast<std::uintptr_t>(inv.prev_write_block) % alignof(float)) != 0u)
                    return false;
                const std::size_t in_b = static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.hidden) * sizeof(float);
                const std::size_t out_b = static_cast<std::size_t>(inv.local_row_capacity) * static_cast<std::size_t>(inv.hidden) * sizeof(float);
                if (rangesOverlap(inv.peer_rs_input, in_b, inv.prev_write_block, out_b))
                    return false;
            }
            if (inv.peer_ag_output)
            {
                const float *ag_src = inv.write_only ? inv.trunk_out : inv.local_mixed_out;
                if (!ag_src || inv.peer_ag_columns == 0u ||
                    (reinterpret_cast<std::uintptr_t>(ag_src) % alignof(float)) != 0u ||
                    (reinterpret_cast<std::uintptr_t>(inv.peer_ag_output) % alignof(float)) != 0u)
                    return false;
                const std::size_t in_b = static_cast<std::size_t>(inv.local_row_capacity) * inv.peer_ag_columns * sizeof(float);
                const std::size_t out_b = static_cast<std::size_t>(inv.row_capacity) * inv.peer_ag_columns * sizeof(float);
                if (rangesOverlap(ag_src, in_b, inv.peer_ag_output, out_b))
                    return false;
            }
        }

        if (inv.write_only)
        {
            return inv.prev_write_residual && inv.prev_write_block && inv.prev_write_gates && inv.trunk_out;
        }
        const auto valid_hc_op = [](const retained_prefill::PrefillMatrixOperand &op) noexcept -> bool {
            if (op.encoding == WeightEncoding::NativeQuantised)
                return op.quantised.valid();
            if (retained_prefill::isFloatingWeightEncoding(op.encoding))
                return op.floating_weights != nullptr;
            return false;
        };
        if (inv.low_rank <= 0 || (inv.low_rank & 31) != 0 ||
            !inv.trunk_out || !inv.hc_norm_gain || !inv.local_mixed_out ||
            !inv.hc_raw_down_out || !inv.hc_activated_down_out || !inv.hc_read_logits_out ||
            !valid_hc_op(inv.hc_down) || !valid_hc_op(inv.hc_up))
            return false;

        const std::size_t M = static_cast<std::size_t>(inv.local_row_capacity);
        const std::size_t H = static_cast<std::size_t>(inv.hidden);
        const std::size_t R = static_cast<std::size_t>(inv.low_rank);
        const std::size_t k4 = 4u * H;
        const std::size_t bpr4 = k4 >> 5;
        const std::size_t bprR = R >> 5;
        const std::size_t bprH = H >> 5;

        std::size_t off = 0u;
        auto alloc = [&](int idx, std::size_t bytes) {
            inv.scratch_off[idx] = static_cast<std::uint32_t>(off);
            off += align256(bytes);
        };
        alloc(0, M * k4 * sizeof(int8_t));
        alloc(1, M * bpr4 * sizeof(float));
        alloc(2, std::max(M * bpr4 * 4u * sizeof(std::int16_t), M * 4u * sizeof(float)));
        alloc(3, std::max(M * R * sizeof(int8_t), M * 16u * sizeof(float)));
        alloc(4, M * bprR * sizeof(float));
        alloc(5, M * R * sizeof(int8_t));
        alloc(6, M * bprR * sizeof(float));
        alloc(7, M * H * sizeof(int8_t));
        alloc(8, M * bprH * sizeof(float));
        alloc(9, M * bprH * 4u * sizeof(std::int16_t));
        return inv.scratch && inv.scratch_bytes >= off;
    }

    bool prepareCUDARetainedPrefillSPHC(
        int device_ordinal,
        PrefillSPHCInvocation &invocation,
        int &out_grid)
    {
        out_grid = 0;
        if (device_ordinal < 0)
            return false;
        if (!preparePrefillSPHCInvocation(invocation))
            return false;
        if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device_ordinal))
            return false;
        bool valid_fn = false;
        const void *fn = selectSPHCKernelFn(invocation, valid_fn);
        if (!valid_fn || !fn)
            return false;
        const auto is_float_or_q8 = [](const retained_prefill::PrefillMatrixOperand &op) noexcept {
            return op.encoding == WeightEncoding::Absent ||
                   retained_prefill::isFloatingWeightEncoding(op.encoding) ||
                   (op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 19u);
        };
        if (!invocation.write_only && fn == detail::getCUDASPHCCompatKernelFn() &&
            !(is_float_or_q8(invocation.hc_down) && is_float_or_q8(invocation.hc_up) &&
              is_float_or_q8(invocation.hc_injection)))
        {
            llaminar2::kernels::warnGeneralCompatDispatch(
                "CUDARetainedPrefillSPHC",
                llaminar2::kernels::formatCompatDeviceLabel("CUDA", device_ordinal),
                "hc_down=" + std::to_string(int(invocation.hc_down.quantised.codebook_id)) +
                    " hc_up=" + std::to_string(int(invocation.hc_up.quantised.codebook_id)) +
                    " hc_inj=" + (invocation.hc_injection.encoding == WeightEncoding::NativeQuantised
                                      ? std::to_string(int(invocation.hc_injection.quantised.codebook_id))
                                      : std::string("non_quant")));
        }
        const int grid = cachedCoopGrid(device_ordinal, fn);
        if (grid <= 0)
            return false;
        if (!invocation.write_only)
        {
            const int fast_grid = cachedCoopGrid(
                device_ordinal, reinterpret_cast<const void *>(detail::cudaRetainedPrefillSPHCKernel<0>));
            invocation.ref_hc_down_ctas = (fast_grid > 0) ? fast_grid : grid;
        }
        out_grid = grid;
        return true;
    }

    bool launchCUDARetainedPrefillSPHC(
        const PrefillSPHCInvocation &invocation,
        int device_ordinal,
        cudaStream_t stream,
        int precomputed_grid)
    {
        if (!stream)
            return false;
        PrefillSPHCInvocation sealed = invocation;
        int grid = precomputed_grid;
        bool valid_fn = false;
        const void *fn = nullptr;
        if (grid <= 0)
        {
            if (!prepareCUDARetainedPrefillSPHC(device_ordinal, sealed, grid))
                return false;
            fn = selectSPHCKernelFn(sealed, valid_fn);
        }
        else
        {
            fn = selectSPHCKernelFn(sealed, valid_fn);
        }
        if (!valid_fn || !fn || grid <= 0)
            return false;

        void *args[] = {&sealed};
        const cudaError_t err = cudaLaunchCooperativeKernel(fn, dim3(static_cast<unsigned>(grid)), dim3(256u), args, 0, stream);
        if (err != cudaSuccess)
        {
            LOG_ERROR("[CUDARetainedPrefillSPHC] cudaLaunchCooperativeKernel failed: " << cudaGetErrorString(err));
            return false;
        }
        return true;
    }
} // namespace llaminar2::cuda::retained_prefill_sp_hc
