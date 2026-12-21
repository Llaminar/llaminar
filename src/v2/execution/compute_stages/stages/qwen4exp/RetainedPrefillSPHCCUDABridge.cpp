/**
 * @file RetainedPrefillSPHCCUDABridge.cpp
 * @brief CUDA backend bridge for RetainedPrefillSPHCStage (isolated from HIP headers).
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedPrefillSPHCBridge.h"

#ifdef HAVE_CUDA
#include "loaders/PreparedWeightStore.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillSPHC.h"
#include <cuda_runtime_api.h>

#include <stdexcept>

namespace llaminar2::sphc_bridge
{
    namespace
    {
        bool isSupportedCodebookId(int cb) noexcept
        {
            return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26;
        }

        bool exportMatrix(
            ITensorGemm *engine,
            int n,
            int k,
            bool allow_floating,
            cuda::retained_prefill_sp_hc::MatrixOperand &out)
        {
            if (!engine)
                return false;
            DeviceNativeQuantisedMatrixDesc qdesc{};
            if (engine->exportNativeQuantisedMatrixDesc(qdesc) &&
                qdesc.valid() && qdesc.n == n && qdesc.k == k &&
                isSupportedCodebookId(qdesc.codebook_id))
            {
                out.encoding = cuda::retained_prefill_sp_hc::WeightEncoding::NativeQuantised;
                out.quantised = qdesc;
                out.floating_weights = nullptr;
                out.n = n;
                out.k = k;
                return true;
            }
            if (allow_floating)
            {
                ContiguousFloatingPointWeightDescriptor fdesc{};
                if (engine->exportContiguousFloatingPointWeights(fdesc) &&
                    fdesc.valid() && fdesc.n == n && fdesc.k == k)
                {
                    if (fdesc.type == TensorType::FP16)
                        out.encoding = cuda::retained_prefill_sp_hc::WeightEncoding::FP16;
                    else if (fdesc.type == TensorType::BF16)
                        out.encoding = cuda::retained_prefill_sp_hc::WeightEncoding::BF16;
                    else if (fdesc.type == TensorType::FP32)
                        out.encoding = cuda::retained_prefill_sp_hc::WeightEncoding::FP32;
                    else
                        return false;
                    out.quantised = {};
                    out.floating_weights = fdesc.data;
                    out.n = n;
                    out.k = k;
                    return true;
                }
            }
            return false;
        }
    } // namespace

    struct CUDAHandle
    {
        cuda::retained_prefill_sp_hc::PrefillSPHCInvocation invocation{};
        int grid = 0;
    };

    void CUDAHandleDeleter::operator()(CUDAHandle *p) const noexcept { delete p; }

    std::size_t cudaScratchBytes(int local_row_capacity, int hidden, int low_rank) noexcept
    {
        return cuda::retained_prefill_sp_hc::prefillSPHCScratchBytes(
            local_row_capacity, hidden, low_rank);
    }

    CUDAHandlePtr prepareCUDA(const PrepareArgs &args)
    {
        namespace sp = cuda::retained_prefill_sp_hc;
        sp::PrefillSPHCInvocation inv{};
        inv.row_capacity = args.row_capacity;
        inv.local_row_capacity = args.local_row_capacity;
        inv.rank = args.rank;
        inv.participants = args.participants;
        inv.live_rows = args.live_rows;
        inv.hidden = args.hidden;
        inv.low_rank = args.low_rank;
        inv.hc_eps = args.hc_eps;
        inv.write_only = args.write_only;
        inv.read_global_trunk_offset = args.read_global_trunk_offset;
        inv.read_global_block_offset = args.read_global_block_offset;
        inv.iq4nl_hc_fast = args.iq4nl_hc_fast;
        inv.has_previous_write = args.has_previous_write;
        inv.prev_write_residual = args.prev_write_residual;
        inv.prev_write_block = args.prev_write_block;
        inv.prev_write_gates = args.prev_write_gates;
        inv.trunk_out = args.trunk_out;
        inv.local_mixed_out = args.local_mixed_out;
        if (!args.write_only)
        {
            inv.hc_norm_gain = args.hc_norm_gain;
            inv.hc_normalized_out = args.hc_normalized_out;
            inv.hc_read_logits_out = args.hc_read_logits_out;
            inv.hc_raw_down_out = args.hc_raw_down_out;
            inv.hc_activated_down_out = args.hc_activated_down_out;
            if (args.injection_gemm)
            {
                if (!exportMatrix(args.injection_gemm, 4, 4 * args.hidden, true, inv.hc_injection))
                    throw std::runtime_error("RetainedPrefillSPHC failed to export CUDA hc_injection");
                inv.hc_injection_out = args.hc_injection_out;
            }
            if (!exportMatrix(args.hc_down_gemm, args.low_rank, 4 * args.hidden, false, inv.hc_down))
                throw std::runtime_error("RetainedPrefillSPHC failed to export CUDA hc_down");
            if (!exportMatrix(args.hc_up_gemm, 4 * args.hidden, args.low_rank, false, inv.hc_up))
                throw std::runtime_error("RetainedPrefillSPHC failed to export CUDA hc_up");
        }
        inv.scratch = args.scratch;
        inv.scratch_bytes = args.scratch_bytes;
        inv.peer_push = args.peer_push;
        inv.peer_rs_input = args.peer_rs_input;
        inv.peer_rs_via_fp16 = args.peer_rs_via_fp16;
        inv.peer_ag_output = args.peer_ag_output;
        inv.peer_ag_columns = args.peer_ag_columns;

        int grid = 0;
        if (!sp::prepareCUDARetainedPrefillSPHC(args.device_ordinal, inv, grid))
            throw std::runtime_error("RetainedPrefillSPHC CUDA admission failed");
        auto handle = CUDAHandlePtr(new CUDAHandle());
        handle->invocation = inv;
        handle->grid = grid;
        return handle;
    }

    void launchCUDA(const CUDAHandle &handle, int device_ordinal, void *stream)
    {
        if (!cuda::retained_prefill_sp_hc::launchCUDARetainedPrefillSPHC(
                handle.invocation, device_ordinal, static_cast<cudaStream_t>(stream), handle.grid))
        {
            throw std::runtime_error("RetainedPrefillSPHC CUDA launch failed");
        }
    }
} // namespace llaminar2::sphc_bridge
#endif
