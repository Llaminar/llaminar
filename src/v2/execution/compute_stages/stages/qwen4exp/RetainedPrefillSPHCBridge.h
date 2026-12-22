/**
 * @file RetainedPrefillSPHCBridge.h
 * @brief Backend-isolated host bridge separating HIP and CUDA runtime headers for RetainedPrefillSPHCStage.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "execution/compute_stages/stages/qwen4exp/PrefillSPHCContract.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace llaminar2
{
    class ITensorGemm;

    namespace sphc_bridge
    {
        struct PrepareArgs
        {
            int device_ordinal = -1;
            int row_capacity = 0;
            int local_row_capacity = 0;
            int rank = 0;
            int participants = 1;
            int hidden = 0;
            int low_rank = 0;
            float hc_eps = 1e-6f;
            PrefillSPHCSiteKind site_kind = PrefillSPHCSiteKind::GDN;
            bool write_only = false;
            bool read_global_trunk_offset = false;
            bool read_global_block_offset = false;
            bool has_previous_write = false;
            bool iq4nl_hc_fast = false;
            bool reserve_coresidency = false;
            const std::int32_t *live_rows = nullptr;
            const float *prev_write_residual = nullptr;
            const float *prev_write_block = nullptr;
            const float *prev_write_gates = nullptr;
            float *trunk_out = nullptr;
            float *local_mixed_out = nullptr;
            const float *hc_norm_gain = nullptr;
            float *hc_normalized_out = nullptr;
            float *hc_read_logits_out = nullptr;
            float *hc_raw_down_out = nullptr;
            float *hc_activated_down_out = nullptr;
            float *hc_injection_out = nullptr;
            ITensorGemm *injection_gemm = nullptr;
            ITensorGemm *hc_down_gemm = nullptr;
            ITensorGemm *hc_up_gemm = nullptr;
            void *scratch = nullptr;
            std::size_t scratch_bytes = 0u;

            // Optional fused row-sharded PeerPush Phase 0 (ReduceScatter) & Phase 4 (AllGather)
            PeerPushBinding peer_push{};
            const float *peer_rs_input = nullptr;
            bool peer_rs_via_fp16 = false;
            bool dense_pub_fp16 = false;
            const MoENodeLocalDensePublicationControl *dense_pub_control = nullptr;
            MoENodeLocalDensePublicationPeer *dense_pub_local_peer = nullptr;
            const float *dense_pub_payload = nullptr;
            float *peer_ag_output = nullptr;
            std::size_t peer_ag_columns = 0u;
        };

#ifdef HAVE_ROCM
        struct ROCmHandle;
        struct ROCmHandleDeleter { void operator()(ROCmHandle *p) const noexcept; };
        using ROCmHandlePtr = std::unique_ptr<ROCmHandle, ROCmHandleDeleter>;

        std::size_t rocmScratchBytes(int local_row_capacity, int hidden, int low_rank) noexcept;
        ROCmHandlePtr prepareROCm(const PrepareArgs &args, void *stream);
        void launchROCm(const ROCmHandle &handle, void *stream);
        bool rocmGeneralCodebooks(const ROCmHandle &handle) noexcept;
        void rocmSignatureFields(const ROCmHandle &handle, std::uint64_t &fn_addr, unsigned &grid) noexcept;
#endif

#ifdef HAVE_CUDA
        struct CUDAHandle;
        struct CUDAHandleDeleter { void operator()(CUDAHandle *p) const noexcept; };
        using CUDAHandlePtr = std::unique_ptr<CUDAHandle, CUDAHandleDeleter>;

        std::size_t cudaScratchBytes(int local_row_capacity, int hidden, int low_rank) noexcept;
        CUDAHandlePtr prepareCUDA(const PrepareArgs &args);
        void launchCUDA(const CUDAHandle &handle, int device_ordinal, void *stream);
#endif
    } // namespace sphc_bridge
} // namespace llaminar2
