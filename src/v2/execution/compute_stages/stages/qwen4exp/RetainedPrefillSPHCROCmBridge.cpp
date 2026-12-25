/**
 * @file RetainedPrefillSPHCROCmBridge.cpp
 * @brief ROCm/HIP backend bridge for RetainedPrefillSPHCStage (isolated from CUDA headers).
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedPrefillSPHCBridge.h"

#ifdef HAVE_ROCM
#include "loaders/PreparedWeightStore.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHC.h"
#include <hip/hip_runtime_api.h>

#include <stdexcept>
#include <string>

namespace llaminar2::sphc_bridge
{
    namespace
    {
        constexpr std::size_t kROCmSPHCBarrierInitBytes = 1024u;

        bool isSupportedCodebookId(int cb) noexcept
        {
            return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26;
        }

        bool exportMatrix(
            ITensorGemm *engine,
            int n,
            int k,
            bool allow_floating,
            rocm::retained_prefill_sp_hc::MatrixOperand &out)
        {
            if (!engine)
                return false;
            DeviceNativeQuantisedMatrixDesc qdesc{};
            if (engine->exportNativeQuantisedMatrixDesc(qdesc) &&
                qdesc.valid() && qdesc.n == n && qdesc.k == k &&
                isSupportedCodebookId(qdesc.codebook_id))
            {
                out.encoding = rocm::retained_prefill_sp_hc::WeightEncoding::NativeQuantised;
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
                        out.encoding = rocm::retained_prefill_sp_hc::WeightEncoding::FP16;
                    else if (fdesc.type == TensorType::BF16)
                        out.encoding = rocm::retained_prefill_sp_hc::WeightEncoding::BF16;
                    else if (fdesc.type == TensorType::FP32)
                        out.encoding = rocm::retained_prefill_sp_hc::WeightEncoding::FP32;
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

    struct ROCmHandle
    {
        rocm::retained_prefill_sp_hc::PrefillSPHCAdmission admission{};
    };

    void ROCmHandleDeleter::operator()(ROCmHandle *p) const noexcept { delete p; }

    std::size_t rocmScratchBytes(int local_row_capacity, int hidden, int low_rank) noexcept
    {
        return rocm::retained_prefill_sp_hc::retainedROCmPrefillSPHCScratchBytes(
            local_row_capacity, hidden, low_rank);
    }

    ROCmHandlePtr prepareROCm(const PrepareArgs &args, void *stream)
    {
        namespace sp = rocm::retained_prefill_sp_hc;
        auto *hip_stream = static_cast<hipStream_t>(stream);
        if (hipMemsetAsync(args.scratch, 0, kROCmSPHCBarrierInitBytes, hip_stream) != hipSuccess)
            throw std::runtime_error("RetainedPrefillSPHC failed to zero ROCm barrier counters");

        sp::PrefillSPHCInvocation inv{};
        inv.row_capacity = args.row_capacity;
        inv.local_row_capacity = args.local_row_capacity;
        inv.rank = args.rank;
        inv.participants = args.participants;
        inv.live_rows = args.live_rows;
        inv.hidden = args.hidden;
        inv.low_rank = args.low_rank;
        inv.hc_eps = args.hc_eps;
        inv.site_kind = static_cast<sp::SPHCSiteKind>(static_cast<std::uint8_t>(args.site_kind));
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
                    throw std::runtime_error("RetainedPrefillSPHC failed to export ROCm hc_injection");
                inv.hc_injection_out = args.hc_injection_out;
            }
            if (!exportMatrix(args.hc_down_gemm, args.low_rank, 4 * args.hidden, true, inv.hc_down))
                throw std::runtime_error("RetainedPrefillSPHC failed to export ROCm hc_down");
            if (!exportMatrix(args.hc_up_gemm, 4 * args.hidden, args.low_rank, true, inv.hc_up))
                throw std::runtime_error("RetainedPrefillSPHC failed to export ROCm hc_up");
            inv.hc_up_two_term = (inv.hc_up.encoding == sp::WeightEncoding::NativeQuantised);
        }
        inv.scratch = args.scratch;
        inv.scratch_bytes = args.scratch_bytes;
        inv.peer_push = args.peer_push;
        inv.peer_rs_input = args.peer_rs_input;
        inv.peer_rs_via_fp16 = args.peer_rs_via_fp16;
        inv.dense_pub_fp16 = args.dense_pub_fp16;
        inv.dense_pub_control = args.dense_pub_control;
        inv.dense_pub_local_peer = args.dense_pub_local_peer;
        inv.dense_pub_payload = args.dense_pub_payload;
        inv.peer_ag_output = args.peer_ag_output;
        inv.peer_ag_columns = args.peer_ag_columns;

        auto handle = ROCmHandlePtr(new ROCmHandle());
        const hipError_t st = sp::prepareROCmRetainedPrefillSPHC(
            inv, args.device_ordinal, handle->admission, args.reserve_coresidency);
        if (st != hipSuccess)
        {
            throw std::runtime_error("RetainedPrefillSPHC ROCm admission failed: " +
                                     std::string(hipGetErrorString(st)));
        }
        return handle;
    }

    void launchROCm(const ROCmHandle &handle, void *stream)
    {
        const hipError_t st = rocm::retained_prefill_sp_hc::launchROCmRetainedPrefillSPHC(
            handle.admission, static_cast<hipStream_t>(stream));
        if (st != hipSuccess)
        {
            throw std::runtime_error("RetainedPrefillSPHC ROCm launch failed: " +
                                     std::string(hipGetErrorString(st)));
        }
    }

    bool rocmGeneralCodebooks(const ROCmHandle &handle) noexcept
    {
        return handle.admission.general_codebooks;
    }

    void rocmSignatureFields(const ROCmHandle &handle, std::uint64_t &fn_addr, unsigned &grid) noexcept
    {
        fn_addr = reinterpret_cast<std::uintptr_t>(handle.admission.function);
        grid = handle.admission.grid;
    }
} // namespace llaminar2::sphc_bridge
#endif
