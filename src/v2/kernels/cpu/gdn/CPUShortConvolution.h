/**
 * @file CPUShortConvolution.h
 * @brief CPU implementation of ITensorShortConvolution
 *
 * Causal depthwise conv1d + SiLU for GDN QKV preprocessing.
 * OpenMP-parallelized across channels.
 */

#pragma once

#include "kernels/common/HostRequestRows.h"
#include "../../../tensors/TensorKernels.h"

#include <vector>
#include "../../common/CPURequestStateBankView.h"

namespace llaminar2
{

    class CPUShortConvolution : public ITensorShortConvolution, public ICPURequestStateBankView
    {
    public:
        /** @brief Borrow the kernel's sole native CPU request-bank allocation for publication planning. */
        CPURequestStateBankView cpuRequestStateBankView()noexcept override
        {return {request_state_bank_,request_state_capacity_,request_state_size_};}
        bool supportsPaddedPrefillRealLength() const override { return true; }
        bool supportsRequestLiveStateBank(int request_count, int state_size) const override
        {
            return request_count > 0 && state_size > 0;
        }
        /**
         * @brief Reset CPU-owned request and speculative state.
         *
         * @param stream Unused on CPU; present for the common state-publication
         *        contract.
         * @return true after all CPU-owned transient state is cleared.
         */
        bool resetGPUState(void *stream) override;
        void bindVerifierStateCaptureWorkspace(float *workspace, int rows, int state_size) override;
        void bindSpeculativeStateWorkspace(float *workspace, int state_size) override;
        bool restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream) override;

        /**
         * @brief Commit one captured short-conv state per host request.
         *
         * The row vector is validated before any state is changed.  A
         * singleton vector commits directly to @p dst_state because ordinary
         * single-request MTP has no request-state bank.  True multi-request
         * vectors commit into the persistent request-owned bank and mirror
         * request zero into @p dst_state for prefix-cache compatibility.
         *
         * @param dst_state Public live state for request zero.
         * @param host_row_indices Flat capture row for every request; a
         *        negative row leaves that request unchanged.
         * @param request_count Number of entries in @p host_row_indices.
         * @param stream Unused on CPU; accepted for the common tensor API.
         * @return true when the complete publication transaction succeeds.
         */
        bool restoreVerifierStateCaptureRows(
            float *dst_state,
            const int *host_row_indices,
            int request_count,
            void *stream) override;

        bool forward(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            bool apply_silu = true) override;

        bool forwardWithStateSnapshots(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows,
            bool apply_silu = true) override;

        /** @brief Pre-size persistent in-place input copy scratch before entering a retained OpenMP team. */
        void prepareVerifierSnapshotsScratch(int max_rows, int channels);

        /**
         * @brief Execute grouped verifier short-conv + state snapshots inside an active OpenMP team.
         * @pre @ref prepareVerifierSnapshotsScratch was called on thread 0 when @p input == @p output.
         */
        bool forwardWithStateSnapshotsInTeam(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows,
            bool apply_silu = true);

        /**
         * @brief Execute unequal CPU requests in one channel-block workshare.
         *
         * Every request owns a persistent convolution-state slot.  Channels
         * are independent, so one OpenMP region distributes
         * `(request, SIMD-channel-block)` pairs while each pair walks its real
         * rows in serial decode order.
         */
        bool bindServingRowStates(const std::vector<float *> *states) override
        {
            serving_row_states_ = states;
            return true;
        }

        bool forwardBatchedRequestsWithHostSeqLens(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int request_count, int request_seq_len,
            int channels, int kernel_size,
            const int *host_request_seq_lens,
            bool apply_silu = true) override;

        bool restoreStateFromSnapshot(
            float *state, const float *state_snapshots,
            int snapshot_row, int snapshot_stride_floats,
            int state_floats, void *stream = nullptr) override;

        /**
         * @brief Execute one-token causal short-conv decode + state update on a contiguous channel
         *        slice `[c_begin, c_end)` directly on the calling thread (zero barrier, zero fork).
         * @details Preserves 0-ULP bit-exact equivalence with @ref forward for `seq_len == 1` across
         *          Scalar, AVX2, AVX-512, and ARM64 NEON when `[c_begin, c_end)` is ISA-block-aligned.
         */
        static void executeDecodeRange(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int c_begin, int c_end, int kernel_size,
            bool apply_silu) noexcept;

    private:
        bool executePrefillPreservingInPlaceTail(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            bool apply_silu);

        /** @brief Widest causal window the SIMD prefill programs hold in registers. */
        static constexpr int kMaxSIMDPrefillKernelSize = 8;

        /** @return False, before any write, for a window the SIMD programs cannot hold. */
        bool executePrefill(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            bool apply_silu);

        bool executeDecode(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int channels, int kernel_size,
            bool apply_silu);

        float *prepareSpeculativeState(float *live_state, int state_floats);
        bool ensureRequestStateBank(
            int request_count,
            int state_floats,
            const float *request_zero_state);

        float *verifier_state_capture_ = nullptr;
        int verifier_state_capture_rows_ = 0;
        int verifier_state_capture_size_ = 0;
        float *speculative_state_work_ = nullptr;
        int speculative_state_work_size_ = 0;
        std::vector<float> owned_speculative_state_work_;
        /// Serving-row states bound for the next request-batched call (not owned).
        const std::vector<float *> *serving_row_states_ = nullptr;
        std::vector<float> request_state_bank_;
        int request_state_size_ = 0;
        int request_state_capacity_ = 0;
        std::vector<float> request_input_copy_;
        std::vector<float> verifier_raw_input_copy_;
        std::vector<float> prefill_inplace_tail_;
    };

} // namespace llaminar2
