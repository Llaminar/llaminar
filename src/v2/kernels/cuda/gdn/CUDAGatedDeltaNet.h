/**
 * @file CUDAGatedDeltaNet.h
 * @brief CUDA implementation of ITensorGatedDeltaNet
 *
 * Wraps CUDA kernels for GDN delta-rule recurrence.
 * Consumes cache-owned, persistently bound GPU recurrence state.
 *
 * Device-pointer design: All input/output pointers passed to chunk_forward()
 * and recurrent_step() are expected to be DEVICE pointers (already on GPU).
 * DeviceGraphExecutor and TransferEngine establish storage and producer-event
 * ordering on the exact stage stream. No H2D/D2H copies are performed here.
 */

#pragma once

#include "../../../tensors/TensorKernels.h"
#include "kernels/common/SeatStateScope.h"
#include "../../../interfaces/IWorkspaceConsumer.h"
#include "../../../execution/local_execution/device/WorkspaceDescriptor.h"
#include "../../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../../utils/Logger.h"
#include "kernels/gdn/GDNDeinterleaveRows.h"
#include "kernels/gdn/GDNMergedRecurrence.h"
#include "kernels/gdn/GDNPlanarRecurrence.h"
#include "kernels/gdn/GDNPreparedRetainedInvocation.h"
#include "kernels/gdn/GDNCUDADenseCapturePlan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// Forward declarations of extern "C" kernel wrappers
extern "C"
{
    bool cudaGDN_recurrent_step(
        const float *q, const float *k, const float *v,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        int device_idx, void *stream);

    bool cudaGDN_chunk_forward(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int seq_len, int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream);

    bool cudaGDN_chunk_forward_effective(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int seq_len, int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        const int *device_effective_seq_len,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream);

    bool cudaGDN_chunk_forward_batched_effective(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int seq_len, int request_count, int request_seq_len,
        int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        const int *device_effective_seq_lens,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream);

    // GPU memory helpers (implemented in CUDAGatedDeltaNetKernels.cu)
    void cudaGDN_gpu_memset_zero(float *ptr, size_t count);
    void cudaGDN_gpu_memset_zero_async(float *ptr, size_t count, void *stream);
    void cudaGDN_gpu_memcpy(float *dst, const float *src, size_t count);
    void cudaGDN_gpu_memcpy_async(float *dst, const float *src, size_t count, void *stream);
    void cudaGDN_gpu_memcpy_d2h(float *host_dst, const float *device_src, size_t count);
    void cudaGDN_gpu_memcpy_d2h_async(float *host_dst, const float *device_src, size_t count, void *stream);
    void cudaGDN_gpu_set_device(int ordinal);
    void cudaGDN_stream_synchronize(void *stream);
    bool cudaGDN_gpu_copy_capture_row_from_device_index(
        float *dst,
        const float *capture,
        const int *device_row_index,
        int rows,
        int state_size,
        int device_idx,
        void *stream);
    bool cudaGDN_gpu_copy_capture_rows_from_device_indices(
        float *dst,
        const float *capture,
        const int *device_row_indices,
        int request_count,
        int row_index_stride,
        int rows,
        int state_size,
        int device_idx,
        void *stream);
    bool cudaGDN_gpu_copy_capture_terminal_rows_from_device_lengths(
        float *dst,
        const float *capture,
        const int *device_request_seq_lens,
        int request_count,
        int request_row_width,
        int rows,
        int state_size,
        int device_idx,
        void *stream);
    // QKV deinterleave on device
    bool cudaGDN_deinterleave_qkv(
        const float *merged, float *out_q, float *out_k, float *out_v,
        llaminar2::DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
        int d_k, int d_v, int global_v_offset,
        int device_idx, void *stream);
}

namespace llaminar2
{

    class CUDAGatedDeltaNet : public ITensorGatedDeltaNet, public IWorkspaceConsumer
    {
    public:
        /// Well-known workspace buffer names for GDN
        static constexpr const char *WS_GDN_DEINTERLEAVE = "gdn_deinterleave_scratch";

        explicit CUDAGatedDeltaNet(int device_ordinal)
            : device_ordinal_(device_ordinal) {}

        ~CUDAGatedDeltaNet() override = default;

        /**
         * @brief Adopt one cache-owned persistent state binding.
         *
         * Rebinding would let a captured kernel silently change addresses, so
         * even an otherwise valid second binding is rejected.
         */
        bool bindDraftTrace(float *trace) override { draft_trace_ = trace; return trace != nullptr; }
        float *borrowedDraftTrace() const noexcept { return draft_trace_; }
        bool bindDeviceState(const GDNDeviceStateBinding &binding) override
        {
            if (device_state_bound_ || !binding.valid() ||
                !validGDNRecurrenceStateLayout(binding.recurrence_layout))
                return false;

            gpu_state_ = binding.primary_state;
            state_size_ = binding.primary_state_floats;
            secondary_gpu_state_ = binding.secondary_state;
            secondary_state_size_ = binding.secondary_state_floats;
            request_state_bank_ = binding.request_state_bank;
            request_state_bank_floats_ = binding.request_state_bank_floats;
            request_state_bank_capacity_ = binding.request_capacity;
            recurrence_layout_ = binding.recurrence_layout;
            device_state_bound_ = true;
            return true;
        }

        /** @brief Return the immutable cache-owned physical recurrence format.
         * @return Format adopted by the one successful state binding. */
        GDNRecurrenceStateLayout recurrenceStateLayout() const noexcept override
        {
            return recurrence_layout_;
        }

        bool resetGPUState(void *stream) override { return resetState(stream); }
        void bindVerifierStateCaptureWorkspace(float *workspace, int rows, int state_size) override
        {
            verifier_state_capture_ = workspace;
            verifier_state_capture_rows_ = rows;
            verifier_state_capture_size_ = state_size;
        }
        void bindSpeculativeStateWorkspace(float *workspace, int state_size) override
        {
            speculative_state_work_ = workspace;
            speculative_state_work_size_ = state_size;
        }

        bool restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream) override
        {
            // GPU kernels own the only live state. The generic destination is a
            // CPU-backend concern and is intentionally ignored here.
            (void)dst_state;
            float *live_state = stateForSize(verifier_state_capture_size_);
            if (!live_state || !verifier_state_capture_ ||
                row < 0 || row >= verifier_state_capture_rows_ ||
                verifier_state_capture_size_ <= 0)
            {
                return false;
            }

            cudaGDN_gpu_set_device(device_ordinal_);
            const float *src =
                verifier_state_capture_ +
                static_cast<size_t>(row) * static_cast<size_t>(verifier_state_capture_size_);
            if (stream)
            {
                cudaGDN_gpu_memcpy_async(
                    live_state,
                    src,
                    static_cast<size_t>(verifier_state_capture_size_),
                    stream);
            }
            else
            {
                cudaGDN_gpu_memcpy(
                    live_state,
                    src,
                    static_cast<size_t>(verifier_state_capture_size_));
            }
            return publishLiveStateToRequestZero(
                live_state,
                verifier_state_capture_size_,
                stream);
        }

        bool restoreVerifierStateCaptureRowFromDeviceIndex(
            float *dst_state,
            const int *device_row_index,
            void *stream) override
        {
            // Accepted-row metadata and live recurrent state remain on device.
            (void)dst_state;
            float *live_state = stateForSize(verifier_state_capture_size_);
            if (!live_state || !verifier_state_capture_ || !device_row_index ||
                !stream ||
                verifier_state_capture_size_ <= 0)
            {
                return false;
            }

            const bool ok = cudaGDN_gpu_copy_capture_row_from_device_index(
                live_state,
                verifier_state_capture_,
                device_row_index,
                verifier_state_capture_rows_,
                verifier_state_capture_size_,
                device_ordinal_,
                stream);
            if (!ok)
                return false;
            if (!publishLiveStateToRequestZero(
                    live_state,
                    verifier_state_capture_size_,
                    stream))
            {
                return false;
            }
            return true;
        }

        bool restoreVerifierStateCaptureRowsFromDeviceIndices(
            float *dst_states,
            int dst_state_stride_floats,
            const int *device_row_indices,
            int request_count,
            int row_index_stride,
            void *stream) override
        {
            (void)dst_states;
            (void)dst_state_stride_floats;
            if (!request_state_bank_ ||
                request_state_bank_capacity_ < request_count ||
                !verifier_state_capture_ ||
                !device_row_indices ||
                request_count <= 0 ||
                row_index_stride <= 0 ||
                !stream ||
                verifier_state_capture_size_ <= 0 ||
                !hasState(verifier_state_capture_size_) ||
                request_state_bank_floats_ <
                    static_cast<size_t>(request_count) *
                        static_cast<size_t>(verifier_state_capture_size_))
            {
                return false;
            }

            if (!cudaGDN_gpu_copy_capture_rows_from_device_indices(
                    request_state_bank_,
                    verifier_state_capture_,
                    device_row_indices,
                    request_count,
                    row_index_stride,
                    verifier_state_capture_rows_,
                    verifier_state_capture_size_,
                    device_ordinal_,
                    stream))
            {
                return false;
            }
            return publishRequestZeroToLiveState(
                verifier_state_capture_size_,
                stream);
        }

        bool restoreVerifierStateCaptureRequestTerminalRows(
            float *dst_states,
            const int *device_request_seq_lens,
            int request_count,
            int request_row_width,
            void *stream) override
        {
            (void)dst_states;
            if (!request_state_bank_ ||
                request_state_bank_capacity_ < request_count ||
                !verifier_state_capture_ ||
                !device_request_seq_lens ||
                !stream ||
                verifier_state_capture_size_ <= 0 ||
                !hasState(verifier_state_capture_size_) ||
                request_state_bank_floats_ <
                    static_cast<size_t>(request_count) *
                        static_cast<size_t>(verifier_state_capture_size_))
            {
                return false;
            }
            if (!cudaGDN_gpu_copy_capture_terminal_rows_from_device_lengths(
                    request_state_bank_,
                    verifier_state_capture_,
                    device_request_seq_lens,
                    request_count,
                    request_row_width,
                    verifier_state_capture_rows_,
                    verifier_state_capture_size_,
                    device_ordinal_,
                    stream))
            {
                return false;
            }
            return publishRequestZeroToLiveState(
                verifier_state_capture_size_,
                stream);
        }

        bool isGPUStateReady(int required_state_size) const override
        {
            return hasState(required_state_size);
        }
        /** @brief Borrow the already-bound immutable device recurrence state for an enclosing native megakernel. */
        float *borrowedLiveDeviceState(int required_state_size) const noexcept
        {
            return stateForSize(required_state_size);
        }
        bool supportsPaddedPrefillRealLength() const override { return true; }
        /** @brief Prepare an immutable retained invocation without allocating or rebinding live state.
         * @param sources Frozen raw merged operands and device live-count owner.
         * @param binding Actual leased views, physical geometry, owner identity and exact capture stream.
         * @return Prepared backend program; all borrowed owners must outlive its graphs.
         * @throws std::invalid_argument For unsupported or incomplete immutable bindings. */
        std::unique_ptr<gdn::IGDNPreparedRetainedInvocation>
        prepareRetainedInvocation(const gdn::MergedRecurrenceInput &sources,
                                  const gdn::GDNRetainedInvocationBinding &binding) const override;
        bool supportsRequestLiveStateBank(int request_count, int state_size) const override
        {
            return device_state_bound_ &&
                   request_count > 0 &&
                   request_count <= request_state_bank_capacity_ &&
                   state_size > 0 &&
                   hasState(state_size) &&
                   request_state_bank_floats_ >=
                       static_cast<size_t>(request_count) *
                           static_cast<size_t>(state_size);
        }
        size_t stateBytes() const override
        {
            return state_size_ > 0 ? static_cast<size_t>(state_size_) * sizeof(float) : 0;
        }

        size_t largestStateBytes() const override
        {
            const int largest_state_size = std::max(state_size_, secondary_state_size_);
            return largest_state_size > 0 ? static_cast<size_t>(largest_state_size) * sizeof(float) : 0;
        }

        /// Reset every cache-owned GPU state bank on the producer stream.
        bool resetState(void *stream)
        {
            if (!device_state_bound_ || !stream)
                return false;

            cudaGDN_gpu_set_device(device_ordinal_);
            if (gpu_state_ != request_state_bank_)
                cudaGDN_gpu_memset_zero_async(gpu_state_, state_size_, stream);
            if (secondary_gpu_state_ && secondary_state_size_ > 0 &&
                secondary_gpu_state_ != request_state_bank_)
                cudaGDN_gpu_memset_zero_async(
                    secondary_gpu_state_, secondary_state_size_, stream);
            if (request_state_bank_ && request_state_bank_floats_ > 0)
            {
                cudaGDN_gpu_memset_zero_async(
                    request_state_bank_,
                    request_state_bank_floats_,
                    stream);
            }
            return true;
        }

        bool chunk_forward(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm) override
        {
            (void)chunk_size;
            cudaGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = n_heads * d_k * d_v;
            float *live_state = requireState(
                required_state_size,
                "CUDAGatedDeltaNet::chunk_forward");
            if (!live_state)
                return false;
            float *effective_state =
                resolveVerifierStateDestination(
                    required_state_size,
                    stream_);
            if (!effective_state)
                return false;

            // All pointers are device pointers — pass directly to CUDA kernel.
            // No H2D/D2H copies, no scratch buffer, no stream synchronization.
            // The stage handles coherence (ensureOnDevice/allocateOnDevice).
            const bool ok = launchPlanarRecurrence(
                Q, K, V, alpha, beta_raw, A_log, dt_bias,
                output, live_state, effective_state,
                DeviceRequestRowRanges::fullyActive(seq_len),
                n_heads, d_k, d_v, use_qk_l2norm,
                verifier_state_capture_, verifier_state_capture_size_,
                verifier_state_capture_rows_);
            return ok;
        }

        /**
         * @brief Execute ordinary merged-QKV input on its native CUDA layout path.
         *
         * Nonidentity M1 reads merged coordinates in one recurrence kernel.
         * Existing identity and multi-row paths retain their original transform
         * and recurrence implementation. State and optional verifier snapshots
         * stay bound to their original native authorities on the stage stream.
         * No host materialization, allocation or synchronization participates.
         */
        bool chunkForwardMergedQKV(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, int chunk_size,
            bool use_qk_l2norm) override
        {
            if (!merged_qkv || seq_len <= 0 || n_k_heads <= 0 ||
                n_heads <= 0 || d_k <= 0 || d_v <= 0)
                return false;
            const auto rows = DeviceRequestRowRanges::fullyActive(seq_len);
            if (gdnDeinterleaveElementsPerRequest(
                    rows, n_k_heads, n_heads, d_k, d_v) <= 0)
                return false;
            // Coordinate admission above proves these products and their sum.
            const int compact_stride =
                2 * n_k_heads * d_k + n_heads * d_v;
            if (qkv_stride != compact_stride)
                return false;

            if (seq_len == 1 &&
                (n_k_heads != n_heads || global_v_head_offset != 0))
            {
                cudaGDN_gpu_set_device(device_ordinal_);
                const std::int64_t state_floats =
                    std::int64_t{n_heads} * d_k * d_v;
                if (state_floats > std::numeric_limits<int>::max())
                    return false;
                const int required_state_size = static_cast<int>(state_floats);
                float *live_state = requireState(required_state_size,
                    "CUDAGatedDeltaNet::chunkForwardMergedQKV");
                if (!live_state)
                    return false;
                float *effective_state = resolveVerifierStateDestination(
                    required_state_size, stream_);
                if (!effective_state)
                    return false;
                return gdn::launchCUDAMergedRecurrence(
                    gdn::MergedRecurrenceInput{
                        .rows = rows,
                        .key_heads = n_k_heads,
                        .value_heads = n_heads,
                        .key_width = d_k,
                        .value_width = d_v,
                        .global_value_offset = global_v_head_offset,
                        .use_qk_l2norm = use_qk_l2norm,
                        .merged = merged_qkv,
                        .alpha = alpha,
                        .beta_raw = beta_raw,
                        .A_log = A_log,
                        .dt_bias = dt_bias,
                        .output = output,
                        .initial_state = live_state,
                        .updated_state = effective_state,
                        .snapshots = verifier_state_capture_,
                        .snapshot_stride_floats = verifier_state_capture_size_,
                        .max_snapshot_rows = verifier_state_capture_rows_,
                        .recurrence_layout = recurrence_layout_,
                    }, stream_);
            }

            float *q = nullptr;
            float *k = nullptr;
            float *v = nullptr;
            if (!deinterleave_qkv_device(
                    merged_qkv, q, k, v,
                    DeviceRequestRowRanges::fullyActive(seq_len), n_k_heads, n_heads,
                    d_k, d_v, global_v_head_offset))
            {
                return false;
            }

            if (seq_len == 1)
            {
                return recurrent_step(
                    q, k, v,
                    alpha, beta_raw, A_log, dt_bias,
                    output, state,
                    n_heads, d_k, d_v, use_qk_l2norm);
            }
            return chunk_forward(
                q, k, v,
                alpha, beta_raw, A_log, dt_bias,
                output, state,
                seq_len, n_heads, d_k, d_v,
                chunk_size, use_qk_l2norm);
        }

        bool chunkForwardWithEffectiveSeqLen(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm,
            const int *device_effective_seq_len) override
        {
            (void)chunk_size;
            cudaGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = n_heads * d_k * d_v;
            float *live_state = requireState(
                required_state_size,
                "CUDAGatedDeltaNet::chunkForwardWithEffectiveSeqLen");
            if (!live_state)
                return false;
            float *effective_state =
                resolveVerifierStateDestination(
                    required_state_size,
                    stream_);
            if (!effective_state)
                return false;

            if (!device_effective_seq_len) return false;
            const bool ok = launchPlanarRecurrence(
                Q, K, V, alpha, beta_raw, A_log, dt_bias,
                output, live_state, effective_state,
                DeviceRequestRowRanges::deviceCounted(1, seq_len, device_effective_seq_len),
                n_heads, d_k, d_v, use_qk_l2norm,
                verifier_state_capture_, verifier_state_capture_size_,
                verifier_state_capture_rows_);
            return ok;
        }

        bool chunkForwardBatchedRequests(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_heads, int head_dim_k, int head_dim_v,
            int chunk_size, bool use_qk_l2norm) override
        {
            (void)state;
            (void)chunk_size;
            cudaGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = n_heads * head_dim_k * head_dim_v;
            if (seq_len <= 0 || request_count <= 0 || request_seq_len <= 0 ||
                seq_len != request_count * request_seq_len ||
                required_state_size <= 0)
            {
                LOG_ERROR("[CUDAGatedDeltaNet] Invalid request-batched shape"
                          << " seq_len=" << seq_len
                          << " request_count=" << request_count
                          << " request_seq_len=" << request_seq_len
                          << " state_size=" << required_state_size);
                return false;
            }
            if (!ensureRequestStateBank(request_count, required_state_size))
                return false;

            const bool capture_active =
                verifier_state_capture_ != nullptr &&
                verifier_state_capture_rows_ >= request_count * request_seq_len &&
                verifier_state_capture_size_ == required_state_size;
            if (capture_active &&
                (!stream_ ||
                 !speculative_state_work_ ||
                 speculative_state_work_size_ < request_count * required_state_size))
            {
                LOG_ERROR("[CUDAGatedDeltaNet] Request-batched verifier requires "
                          "one speculative recurrence-state work slot per request");
                return false;
            }

            const int qk_stride = n_heads * head_dim_k;
            const int v_stride = n_heads * head_dim_v;
            for (int request = 0; request < request_count; ++request)
            {
                const size_t qk_offset =
                    static_cast<size_t>(request) *
                    static_cast<size_t>(request_seq_len) *
                    static_cast<size_t>(qk_stride);
                const size_t v_offset =
                    static_cast<size_t>(request) *
                    static_cast<size_t>(request_seq_len) *
                    static_cast<size_t>(v_stride);
                float *request_state =
                    request_state_bank_ +
                    static_cast<size_t>(request) *
                        static_cast<size_t>(required_state_size);
                float *updated_request_state = request_state;
                float *snapshots = nullptr;
                int snapshot_rows = 0;
                if (capture_active)
                {
                    updated_request_state =
                        speculative_state_work_ +
                        static_cast<size_t>(request) *
                            static_cast<size_t>(required_state_size);

                    const int snapshot_base = request * request_seq_len;
                    snapshots =
                        verifier_state_capture_ +
                        static_cast<size_t>(snapshot_base) *
                            static_cast<size_t>(required_state_size);
                    snapshot_rows =
                        std::min(request_seq_len, verifier_state_capture_rows_ - snapshot_base);
                }

                if (!launchPlanarRecurrence(
                        Q + qk_offset,
                        K + qk_offset,
                        V + v_offset,
                        alpha + static_cast<size_t>(request) *
                                    static_cast<size_t>(request_seq_len) *
                                    static_cast<size_t>(n_heads),
                        beta_raw + static_cast<size_t>(request) *
                                       static_cast<size_t>(request_seq_len) *
                                       static_cast<size_t>(n_heads),
                        A_log,
                        dt_bias,
                        output + v_offset,
                        request_state,
                        updated_request_state,
                        DeviceRequestRowRanges::fullyActive(request_seq_len),
                        n_heads, head_dim_k, head_dim_v, use_qk_l2norm,
                        snapshots, required_state_size, snapshot_rows))
                {
                    return false;
                }
            }
            return true;
        }

        /**
         * @brief Run variable-length request recurrence as one grouped launch.
         *
         * The low-level grouped launch encodes request identity directly and
         * retains serial timestep order inside each request block. Verifier
         * setup copies the contiguous live bank once, then the grouped kernel
         * writes the flat request-row snapshot namespace directly.
         */
        bool chunkForwardBatchedRequestsWithDeviceSeqLens(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_heads, int head_dim_k, int head_dim_v,
            int chunk_size, bool use_qk_l2norm,
            const int *device_request_seq_lens) override
        {
            (void)state;
            (void)chunk_size;
            cudaGDN_gpu_set_device(device_ordinal_);
            const int required_state_size =
                n_heads * head_dim_k * head_dim_v;
            if (!stream_ || !device_request_seq_lens ||
                seq_len <= 0 || request_count <= 0 || request_seq_len <= 0 ||
                seq_len != request_count * request_seq_len ||
                required_state_size <= 0)
            {
                LOG_ERROR("[CUDAGatedDeltaNet] Invalid device-length request-batched shape");
                return false;
            }
            if (!ensureRequestStateBank(request_count, required_state_size))
                return false;

            const bool capture_active =
                verifier_state_capture_ != nullptr &&
                verifier_state_capture_rows_ >= request_count * request_seq_len &&
                verifier_state_capture_size_ == required_state_size;
            float *effective_states = request_state_bank_;
            if (capture_active)
            {
                const int work_floats = request_count * required_state_size;
                if (!speculative_state_work_ ||
                    speculative_state_work_size_ < work_floats)
                {
                    LOG_ERROR("[CUDAGatedDeltaNet] Grouped verifier requires one speculative state slot per request");
                    return false;
                }
                effective_states = speculative_state_work_;
            }

            return launchPlanarRecurrence(
                Q, K, V, alpha, beta_raw, A_log, dt_bias,
                output, request_state_bank_, effective_states,
                DeviceRequestRowRanges::deviceCounted(
                    request_count, request_seq_len, device_request_seq_lens),
                n_heads, head_dim_k, head_dim_v, use_qk_l2norm,
                capture_active ? verifier_state_capture_ : nullptr,
                required_state_size,
                capture_active ? verifier_state_capture_rows_ : 0);
        }

        bool recurrent_step(
            const float *q, const float *k, const float *v,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int n_heads, int d_k, int d_v,
            bool use_qk_l2norm) override
        {
            cudaGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = n_heads * d_k * d_v;
            float *live_state = requireState(
                required_state_size,
                "CUDAGatedDeltaNet::recurrent_step");
            if (!live_state)
                return false;
            float *effective_state =
                resolveVerifierStateDestination(
                    required_state_size,
                    stream_);
            if (!effective_state)
                return false;

            // Keep one-token decode on the same row-split recurrence path as
            // verifier/prefill. The dedicated decode kernel accumulates a
            // slightly different GDN state over long generations, which can
            // flip near-tie Qwen3.6 tokens while the chunk-style verifier path
            // remains aligned with PyTorch.
            const bool ok = launchPlanarRecurrence(
                q, k, v, alpha, beta_raw, A_log, dt_bias,
                output, live_state, effective_state,
                DeviceRequestRowRanges::fullyActive(1),
                n_heads, d_k, d_v, use_qk_l2norm,
                verifier_state_capture_, verifier_state_capture_size_,
                verifier_state_capture_rows_);
            return ok;
        }

        void bindGPUStream(ExplicitGPUStream stream) override { stream_ = stream.get(); }
        void clearGPUStreamBinding() override { stream_ = nullptr; }

        /**
         * @brief Enqueue a diagnostic copy of the resident request-state bank.
         *
         * Integration tests use this to prove state byte equality before a
         * continuation row can amplify a hidden recurrence mismatch.  Runtime
         * execution remains fully device-owned and never consumes this host
         * observation.  The caller synchronizes the explicit stream.
         */
        bool exportRequestStateBank(
            void *dst_host,
            int request_count,
            int state_size,
            void *stream) const
        {
            if (!dst_host || !stream ||
                !request_state_bank_ ||
                request_count <= 0 || state_size <= 0 ||
                request_count > request_state_bank_capacity_ ||
                !hasState(state_size) ||
                request_state_bank_floats_ <
                    static_cast<size_t>(request_count) *
                        static_cast<size_t>(state_size))
            {
                return false;
            }

            cudaGDN_gpu_set_device(device_ordinal_);
            cudaGDN_gpu_memcpy_d2h_async(
                static_cast<float *>(dst_host),
                request_state_bank_,
                static_cast<size_t>(request_count) *
                    static_cast<size_t>(state_size),
                stream);
            return true;
        }

        bool exportState(void *dst_host, void *dst_device, void *stream) const override
        {
            if (stateBytes() == 0)
                return true;
            if ((!dst_host && !dst_device) || !gpu_state_)
                return false;

            cudaGDN_gpu_set_device(device_ordinal_);
            if (dst_device)
            {
                auto *dst = static_cast<float *>(dst_device);
                if (stream)
                    cudaGDN_gpu_memcpy_async(dst, gpu_state_, static_cast<size_t>(state_size_), stream);
                else
                    cudaGDN_gpu_memcpy(dst, gpu_state_, static_cast<size_t>(state_size_));
            }
            else
            {
                auto *dst = static_cast<float *>(dst_host);
                if (stream)
                    cudaGDN_gpu_memcpy_d2h_async(dst, gpu_state_, static_cast<size_t>(state_size_), stream);
                else
                    cudaGDN_gpu_memcpy_d2h(dst, gpu_state_, static_cast<size_t>(state_size_));
            }
            return true;
        }

        bool exportStateForSize(int target_state_size, void *dst_host, void *dst_device, void *stream) override
        {
            if (target_state_size <= 0)
                return true;
            if (!dst_host && !dst_device)
                return false;

            const float *src = nullptr;
            if (gpu_state_ && state_size_ == target_state_size)
                src = gpu_state_;
            else if (secondary_gpu_state_ && secondary_state_size_ == target_state_size)
                src = secondary_gpu_state_;
            if (!src)
                return false;

            cudaGDN_gpu_set_device(device_ordinal_);
            if (dst_device)
            {
                auto *dst = static_cast<float *>(dst_device);
                if (stream)
                    cudaGDN_gpu_memcpy_async(dst, src, static_cast<size_t>(target_state_size), stream);
                else
                    cudaGDN_gpu_memcpy(dst, src, static_cast<size_t>(target_state_size));
            }
            else
            {
                auto *dst = static_cast<float *>(dst_host);
                if (stream)
                    cudaGDN_gpu_memcpy_d2h_async(dst, src, static_cast<size_t>(target_state_size), stream);
                else
                    cudaGDN_gpu_memcpy_d2h(dst, src, static_cast<size_t>(target_state_size));
            }
            return true;
        }

        bool importState(const void *src_host, const void *src_device, void *stream) override
        {
            if (stateBytes() == 0)
                return true;
            const auto *src = static_cast<const float *>(src_host ? src_host : src_device);
            if (!src)
                return false;

            if (!gpu_state_)
                return false;

            cudaGDN_gpu_set_device(device_ordinal_);
            if (stream)
            {
                cudaGDN_gpu_memcpy_async(gpu_state_, src, static_cast<size_t>(state_size_), stream);
            }
            else
            {
                cudaGDN_gpu_memcpy(gpu_state_, src, static_cast<size_t>(state_size_));
            }
            return publishLiveStateToRequestZero(
                gpu_state_,
                state_size_,
                stream);
        }

        bool importStateForSize(int target_state_size, const void *src_host, const void *src_device, void *stream) override
        {
            if (target_state_size <= 0)
                return true;
            const auto *src = static_cast<const float *>(src_host ? src_host : src_device);
            if (!src)
                return false;
            float *target_state = requireState(
                target_state_size,
                "CUDAGatedDeltaNet::importStateForSize");
            if (!target_state)
                return false;

            cudaGDN_gpu_set_device(device_ordinal_);
            if (stream)
            {
                cudaGDN_gpu_memcpy_async(
                    target_state,
                    src,
                    static_cast<size_t>(target_state_size),
                    stream);
            }
            else
            {
                cudaGDN_gpu_memcpy(
                    target_state,
                    src,
                    static_cast<size_t>(target_state_size));
            }
            return publishLiveStateToRequestZero(
                target_state,
                target_state_size,
                stream);
        }

        void bindDeinterleaveWorkspace(float *scratch, size_t scratch_size) override
        {
            bound_deinterleave_scratch_ = scratch;
            bound_deinterleave_scratch_size_ = scratch_size;
        }

        /**
         * @brief Split live request rows into stable caller-owned Q/K/V planes.
         * @param d_merged_qkv Ordered device input on the bound stream.
         * @param d_q Output borrow of the physical Q plane.
         * @param d_k Output borrow of the physical K plane.
         * @param d_v Output borrow of the physical V plane.
         * @param rows Frozen request strides and borrowed device length authority.
         * @param n_k_heads Merged key/query head count.
         * @param n_v_heads Local value/output head count.
         * @param head_dim_k Key/query head dimension.
         * @param head_dim_v Value head dimension.
         * @param global_v_head_offset Global modular repeat coordinate.
         * @return True after enqueue; invalid geometry or absent stream/workspace fails.
         *
         * Capacity owns the plane addresses, while device lengths own copy
         * admission. Large-to-small and empty replays never rebind buffers,
         * read back lengths, synchronize a stream, or overwrite inactive rows.
         */
        bool deinterleave_qkv_device(
            const float *d_merged_qkv,
            float *&d_q, float *&d_k, float *&d_v,
            DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
            int head_dim_k, int head_dim_v, int global_v_head_offset) override
        {
            if (!stream_ || !d_merged_qkv || gdnDeinterleaveElementsPerRequest(
                    rows, n_k_heads, n_v_heads, head_dim_k, head_dim_v) <= 0)
                return false;
            cudaGDN_gpu_set_device(device_ordinal_);
            const int seq_len = rows.physicalRows();

            size_t q_elems = static_cast<size_t>(seq_len) * n_v_heads * head_dim_k;
            size_t k_elems = q_elems;
            size_t v_elems = static_cast<size_t>(seq_len) * n_v_heads * head_dim_v;
            size_t total = q_elems + k_elems + v_elems;

            float *scratch = bound_deinterleave_scratch_;
            if (scratch)
            {
                if (total > bound_deinterleave_scratch_size_)
                {
                    LOG_ERROR("[CUDAGatedDeltaNet] bound deinterleave workspace too small"
                              << " (requested=" << (total * sizeof(float)) << " bytes"
                              << ", available=" << (bound_deinterleave_scratch_size_ * sizeof(float)) << " bytes"
                              << ", seq_len=" << seq_len
                              << ", n_k_heads=" << n_k_heads
                              << ", n_v_heads=" << n_v_heads
                              << ", head_dim_k=" << head_dim_k
                              << ", head_dim_v=" << head_dim_v << ")");
                    return false;
                }
            }
            else
            {
                LOG_ERROR("[CUDAGatedDeltaNet] deinterleave_qkv_device requires bound graph workspace"
                          << " (requested=" << (total * sizeof(float)) << " bytes"
                          << ", seq_len=" << seq_len
                          << ", n_k_heads=" << n_k_heads
                          << ", n_v_heads=" << n_v_heads
                          << ", head_dim_k=" << head_dim_k
                          << ", head_dim_v=" << head_dim_v << ")");
                return false;
            }

            d_q = scratch;
            d_k = scratch + q_elems;
            d_v = scratch + q_elems + k_elems;

            return cudaGDN_deinterleave_qkv(
                d_merged_qkv, d_q, d_k, d_v,
                rows, n_k_heads, n_v_heads,
                head_dim_k, head_dim_v, global_v_head_offset,
                device_ordinal_, stream_);
        }

        /** @copydoc ITensorGatedDeltaNet::recurrentStepOfSeats */
        bool recurrentStepOfSeats(
            const float *merged_qkv, const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias, float *output,
            int requests, int rows_per_request, int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, bool use_qk_l2norm) override
        {
            if (!SeatStateScope::seats() || !stream_ || requests <= 0 || rows_per_request <= 0 || verifier_state_capture_ ||
                (SeatStateScope::drafts() && !draft_trace_))
            {
                LOG_ERROR("[CUDAGatedDeltaNet] a step by seat needs its seat list, a stream and no verifier");
                return false;
            }
            cudaGDN_gpu_set_device(device_ordinal_);
            // The list may name any seat, so the whole bank has to be there, whatever n is.
            if (!ensureRequestStateBank(request_state_bank_capacity_, n_heads * d_k * d_v))
                return false;
            return gdn::launchCUDAMergedRecurrence({
                .rows = DeviceRequestRowRanges::fullyActiveRequests(requests, rows_per_request),
                .key_heads = n_k_heads, .value_heads = n_heads, .key_width = d_k, .value_width = d_v,
                .global_value_offset = global_v_head_offset, .use_qk_l2norm = use_qk_l2norm,
                .merged = merged_qkv, .alpha = alpha, .beta_raw = beta_raw, .A_log = A_log, .dt_bias = dt_bias, .output = output,
                .initial_state = request_state_bank_, .updated_state = request_state_bank_,
                .recurrence_layout = recurrence_layout_, .trace = SeatStateScope::drafts() ? draft_trace_ : nullptr}, stream_);
        }

        /** @return Whether a chunk takes the route that splits, prepares and runs in two kernels. */
        bool supportsPreNormMergedPrefill(
            int requests, int per_request, int heads, int d_k, int d_v, bool use_qk_l2norm) const noexcept override
        {
            // Up to eight rows, and verifiers that keep every state, run the scalar recurrence on split rows.
            return use_qk_l2norm && !verifier_state_capture_ && requests > 0 && per_request > 8 &&
                   heads > 0 && d_v > 0 && (d_k == 64 || d_k == 128);
        }

        bool forwardPreNormMergedPrefill(
            const float *d_merged_qkv,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output,
            DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
            int d_k, int d_v, int global_v_head_offset) override
        {
            if (!stream_ || !d_merged_qkv ||
                !supportsPreNormMergedPrefill(rows.requests(), rows.rowsPerRequest(), n_v_heads, d_k, d_v, true) ||
                gdnDeinterleaveElementsPerRequest(rows, n_k_heads, n_v_heads, d_k, d_v) <= 0)
                return false;
            cudaGDN_gpu_set_device(device_ordinal_);
            const size_t heads = static_cast<size_t>(rows.physicalRows()) * n_v_heads;
            const size_t needed = heads * (2 * static_cast<size_t>(d_k) + d_v);
            if (!bound_deinterleave_scratch_ || needed > bound_deinterleave_scratch_size_)
            {
                LOG_ERROR("[CUDAGatedDeltaNet] merged prefill needs " << needed << " floats of split rows, has "
                          << (bound_deinterleave_scratch_ ? bound_deinterleave_scratch_size_ : 0));
                return false;
            }
            float *q = bound_deinterleave_scratch_, *k = q + heads * d_k, *v = k + heads * d_k;
            const int state_floats = n_v_heads * d_k * d_v;
            const float *initial_state = nullptr;
            float *updated_state = nullptr;
            if (rows.requests() > 1)
            {
                if (!ensureRequestStateBank(rows.requests(), state_floats))
                    return false;
                initial_state = updated_state = request_state_bank_;
            }
            else
            {
                initial_state = requireState(state_floats, "CUDAGatedDeltaNet::forwardPreNormMergedPrefill");
                updated_state = initial_state ? resolveVerifierStateDestination(state_floats, stream_) : nullptr;
                if (!updated_state)
                    return false;
            }
            return gdn::launchCUDAMergedPrefill(
                {rows, n_v_heads, d_k, d_v, /*normalize_qk=*/true, q, k, v, alpha, beta_raw, A_log, dt_bias, output,
                 initial_state, updated_state, nullptr, 0, 0, recurrence_layout_},
                {.merged = d_merged_qkv, .value = v, .key_heads = n_k_heads, .value_width = d_v,
                 .value_offset = global_v_head_offset}, stream_);
        }

        // =====================================================================
        // IWorkspaceConsumer Interface
        // =====================================================================

        WorkspaceRequirements getWorkspaceRequirements(int m, int n = 0, int k = 0) const override
        {
            WorkspaceRequirements reqs;
            // Deinterleave scratch: estimate based on typical usage (3 × seq × heads × head_dim)
            size_t scratch_bytes = (deinterleave_scratch_size_ > 0)
                                       ? deinterleave_scratch_size_ * sizeof(float)
                                       : static_cast<size_t>(m) * 3 * sizeof(float); // Conservative estimate
            if (scratch_bytes > 0)
                reqs.buffers.push_back({WS_GDN_DEINTERLEAVE, scratch_bytes, 256, false});

            return reqs;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override { workspace_ = workspace; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    private:
        /**
         * @brief Publish original planar operands with the immutable state layout.
         * @param Q Original raw planar queries; retained prefill scratch where applicable.
         * @param K Original raw planar keys with the same lifecycle.
         * @param V Original value rows.
         * @param alpha Original projected gate scratch.
         * @param beta_raw Original projected update-gate scratch.
         * @param A_log Read-only per-head learned decay scale.
         * @param dt_bias Read-only per-head learned time-step bias.
         * @param output Exclusive output rows.
         * @param initial_state Bound live request/head state.
         * @param updated_state Bound live or speculative terminal state.
         * @param rows Original request geometry and optional device length authority.
         * @param heads Participant-local value heads.
         * @param key_width Supported native64/128 key width.
         * @param value_width Positive value width, including tail columns.
         * @param normalize Original raw Q/K normalization policy.
         * @param snapshots Optional same-format physical post-row state bank.
         * @param snapshot_stride Exact admitted row stride, including odd padding.
         * @param snapshot_rows Physical snapshot capacity.
         * @return Exact typed native admission/enqueue result; no conversion.
         */
        bool launchPlanarRecurrence(
            const float* Q, const float* K, const float* V,
            const float* alpha, const float* beta_raw,
            const float* A_log, const float* dt_bias,
            float* output, const float* initial_state, float* updated_state,
            DeviceRequestRowRanges rows, int heads, int key_width, int value_width,
            bool normalize, float* snapshots, int snapshot_stride, int snapshot_rows) const
        {
            return gdn::launchCUDAPlanarRecurrence(gdn::PlanarRecurrenceInput{
                .rows=rows, .heads=heads, .key_width=key_width, .value_width=value_width,
                .normalize_qk=normalize, .query=Q, .key=K, .value=V,
                .alpha=alpha, .beta_raw=beta_raw, .A_log=A_log, .dt_bias=dt_bias,
                .output=output, .initial_state=initial_state, .updated_state=updated_state,
                .snapshots=snapshots, .snapshot_stride_floats=snapshot_stride,
                .max_snapshot_rows=snapshot_rows, .recurrence_layout=recurrence_layout_,
            }, stream_);
        }

        int device_ordinal_;
        void *stream_ = nullptr;
        float *gpu_state_ = nullptr;
        int state_size_ = 0;
        float *secondary_gpu_state_ = nullptr;
        int secondary_state_size_ = 0;
        float *request_state_bank_ = nullptr;
        float *draft_trace_ = nullptr; ///< What each row does to the state while it is open which rows count.
        size_t request_state_bank_floats_ = 0;
        int request_state_bank_capacity_ = 0;
        size_t deinterleave_scratch_size_ = 0;
        float *bound_deinterleave_scratch_ = nullptr;
        size_t bound_deinterleave_scratch_size_ = 0;
        float *verifier_state_capture_ = nullptr;
        int verifier_state_capture_rows_ = 0;
        int verifier_state_capture_size_ = 0;
        float *speculative_state_work_ = nullptr;
        int speculative_state_work_size_ = 0;
        DeviceWorkspaceManager *workspace_ = nullptr;
        bool device_state_bound_ = false;
        GDNRecurrenceStateLayout recurrence_layout_ =
            GDNRecurrenceStateLayout::KeyMajorValueContiguous; ///< Fixed by the one cache binding.


        bool hasState(int required_state_size) const
        {
            return stateForSize(required_state_size) != nullptr;
        }

        /**
         * @brief Resolve one immutable cache-owned state geometry.
         *
         * CUDA graph nodes retain the pointer value recorded at capture time.
         * Geometry lookup must therefore never mutate a shared "active" host
         * pointer whose value depends on whichever graph happened to build or
         * execute most recently.
         */
        float *stateForSize(int required_state_size) const noexcept
        {
            if (gpu_state_ && state_size_ == required_state_size)
                return gpu_state_;
            if (secondary_gpu_state_ &&
                secondary_state_size_ == required_state_size)
            {
                return secondary_gpu_state_;
            }
            return nullptr;
        }

        float *requireState(int required_state_size, const char *caller) const
        {
            if (float *state = stateForSize(required_state_size))
                return state;
            LOG_ERROR("["
                      << caller << "] Required cache-owned GPU state was not bound "
                      << "(need " << required_state_size
                      << " floats, have primary=" << state_size_
                      << " secondary=" << secondary_state_size_ << ")");
            return nullptr;
        }

        float *resolveVerifierStateDestination(
            int required_state_size,
            void *stream)
        {
            const bool verifier_capture_active =
                verifier_state_capture_ != nullptr &&
                verifier_state_capture_rows_ > 0 &&
                verifier_state_capture_size_ == required_state_size;
            if (!verifier_capture_active)
                return stateForSize(required_state_size);
            if (!stream)
            {
                LOG_ERROR("[CUDAGatedDeltaNet] Speculative verifier state requires an explicit stream");
                return nullptr;
            }
            if (!speculative_state_work_ ||
                speculative_state_work_size_ < required_state_size)
            {
                LOG_ERROR("[CUDAGatedDeltaNet] Speculative verifier state workspace was not bound: need "
                          << required_state_size << " floats, have "
                          << speculative_state_work_size_);
                return nullptr;
            }

            return speculative_state_work_;
        }

        /**
         * @brief Publish scalar live state into request zero on its producer stream.
         *
         * Single-geometry bindings alias scalar state to request zero, making
         * publication structurally complete with no operation. Distinct
         * LocalTP geometries enqueue one explicit stream-ordered device copy.
         */
        bool publishLiveStateToRequestZero(
            const float *live_state,
            int live_state_size,
            void *stream) const
        {
            if (!stream || !live_state ||
                live_state_size <= 0 ||
                !request_state_bank_ ||
                request_state_bank_capacity_ <= 0 ||
                request_state_bank_floats_ <
                    static_cast<size_t>(live_state_size))
            {
                LOG_ERROR("[CUDAGatedDeltaNet] Cannot publish live recurrence state to request zero"
                          << " state_size=" << live_state_size
                          << " request_capacity=" << request_state_bank_capacity_
                          << " request_floats=" << request_state_bank_floats_);
                return false;
            }

            if (live_state == request_state_bank_)
                return true;

            cudaGDN_gpu_set_device(device_ordinal_);
            cudaGDN_gpu_memcpy_async(
                request_state_bank_,
                live_state,
                static_cast<size_t>(live_state_size),
                stream);
            return true;
        }

        /**
         * @brief Publish accepted request zero back to the scalar live owner.
         *
         * Grouped publication writes every accepted request directly into the
         * packed request bank. Request zero also represents the scalar decode
         * sequence, so its accepted bytes must become the scalar live state on
         * the same stream before a later scalar or one-request grouped graph
         * may consume that owner. Keeping both device owners mutually
         * published removes the need for a host-side currentness flag.
         */
        bool publishRequestZeroToLiveState(
            int live_state_size,
            void *stream) const
        {
            float *live_state = stateForSize(live_state_size);
            if (!stream ||
                !live_state ||
                !request_state_bank_ ||
                live_state_size <= 0 ||
                request_state_bank_floats_ <
                    static_cast<size_t>(live_state_size))
            {
                LOG_ERROR("[CUDAGatedDeltaNet] Cannot publish accepted request-zero recurrence state"
                          << " state_size=" << live_state_size
                          << " request_floats=" << request_state_bank_floats_);
                return false;
            }

            if (live_state == request_state_bank_)
                return true;

            cudaGDN_gpu_set_device(device_ordinal_);
            cudaGDN_gpu_memcpy_async(
                live_state,
                request_state_bank_,
                static_cast<size_t>(live_state_size),
                stream);
            return true;
        }

        bool ensureRequestStateBank(int request_count, int required_state_size)
        {
            if (request_count <= 0 || required_state_size <= 0)
                return false;

            float *live_state = requireState(
                required_state_size,
                "CUDAGatedDeltaNet::ensureRequestStateBank");
            if (!live_state)
                return false;

            const size_t required_request_floats =
                static_cast<size_t>(request_count) *
                static_cast<size_t>(required_state_size);
            if (!request_state_bank_ ||
                request_count > request_state_bank_capacity_ ||
                required_request_floats > request_state_bank_floats_)
            {
                LOG_ERROR("[CUDAGatedDeltaNet] Cache-owned request recurrence-state bank is undersized"
                          << " requests=" << request_count
                          << " state_size=" << required_state_size
                          << " request_capacity=" << request_state_bank_capacity_
                          << " available_floats=" << request_state_bank_floats_);
                return false;
            }

            /*
             * A scalar live bank can authoritatively seed only request zero.
             * Multi-request grouped execution owns its packed states directly;
             * accepted-row publication updates those slots in place.
             */
            if (request_count == 1)
            {
                if (!stream_)
                {
                    LOG_ERROR("[CUDAGatedDeltaNet] request recurrence-state publication requires an explicit stream");
                    return false;
                }
                return publishLiveStateToRequestZero(
                    live_state,
                    required_state_size,
                    stream_);
            }
            return true;
        }

        /** @brief Immutable backend program; leases and source/kernel lifetimes remain with the stage. */
        class PreparedRetainedInvocation final : public gdn::IGDNPreparedRetainedInvocation
        {
          public:
            /** @brief Freeze validated canonical banks and native capture identity cold.
             * @param owner Existing immutable device-state owner.
             * @param sources Raw source tuple without legacy state/snapshot bindings.
             * @param binding Caller-leased exact workspace and capture stream.
             * @param state_size Exact per-request live image size from native geometry. */
            PreparedRetainedInvocation(const CUDAGatedDeltaNet &owner,
                                       const gdn::MergedRecurrenceInput &sources,
                                       const gdn::GDNRetainedInvocationBinding &binding, int state_size)
                : owner_(owner), binding_(binding), state_size_(state_size),
                  scalar_(owner.stateForSize(state_size)), packed_(owner.request_state_bank_),
                  input_(gdn::makeGDNRetainedCaptureInput(
                      sources, binding, binding.geometry.requests() == 1 ? scalar_ : packed_,
                      owner.recurrence_layout_,
                      gdn::GDNDenseCompactArithmetic::CUDAEightPartFusedUpdateV1)),
                  plan_(gdn::prepareCUDADenseRetentionCapturePlan(
                      binding.geometry, owner.recurrence_layout_, binding.terminal_kind,
                      owner.device_ordinal_, binding.capture_stream))
            {
                if (!gdn::retainedCaptureWritesDisjointFromState(
                        input_, {owner.gpu_state_, static_cast<std::size_t>(owner.state_size_)}) ||
                    !gdn::retainedCaptureWritesDisjointFromState(
                        input_, {owner.secondary_gpu_state_,
                                 static_cast<std::size_t>(owner.secondary_state_size_)}) ||
                    !gdn::retainedCaptureWritesDisjointFromState(
                        input_, {packed_, owner.request_state_bank_floats_}))
                    throw std::invalid_argument(
                        "Retained GDN speculative writes overlap canonical live state");
            }
            /** @return Frozen complete native input. */
            const gdn::GDNDenseCompactCaptureInput &captureInput() const noexcept override
            {
                return input_;
            }
            /** @return Frozen actual leased views and stable manager identity. */
            const gdn::GDNRetainedInvocationBinding &binding() const noexcept override { return binding_; }
            /** @return Exact canonical scalar or packed publication destination. */
            float *publicationDestination() const noexcept override
            {
                return binding_.geometry.requests() == 1 ? scalar_ : packed_;
            }
            /** @return Backend, terminal and compiled scheduling identity. */
            std::uint64_t captureProgramIdentity() const noexcept override
            {
                return 256ULL + (static_cast<std::uint64_t>(binding_.terminal_kind) << 4) +
                       static_cast<std::uint64_t>(plan_.schedule());
            }
            /** @brief Authenticate complete immutable backend/source/workspace identity.
             * @param candidate Proposed reused invocation.
             * @return Exact identity match, without inspecting device payload. */
            bool sameCaptureIdentity(
                const gdn::IGDNPreparedRetainedInvocation &candidate) const noexcept override
            {
                const auto *other = dynamic_cast<const PreparedRetainedInvocation *>(&candidate);
                return other && &owner_ == &other->owner_ && state_size_ == other->state_size_ &&
                       scalar_ == other->scalar_ && packed_ == other->packed_ &&
                       gdn::sameGDNRetainedBindingViews(binding_, other->binding_) &&
                       gdn::sameGDNRetainedCaptureInput(input_, other->input_) &&
                       plan_.sameBinding(other->plan_);
            }
            /** @brief Record the frozen recurrence on its authenticated capture stream.
             * @return Native submission succeeded; no shared kernel binding is modified. */
            bool capture() const override
            {
                if (!stateBindingCurrent())
                    return false;
                cudaGDN_gpu_set_device(owner_.device_ordinal_);
                return gdn::launchCUDADenseCompactRecurrence(input_, binding_.capture_stream, plan_);
            }
            /** @brief Publish under the existing exact device/event authority, possibly on another stream.
             * @param selection Immutable typed metadata view authenticated by the native whole-plan guard.
             * @param stream Explicit same-device publication stream with producer-event ordering
             * established.
             * @return Publication and the one necessary scalar/request-zero visibility edge succeeded. */
            bool publish(const gdn::GDNDenseAcceptedSelection &selection, void *stream) const override
            {
                if (reinterpret_cast<std::uintptr_t>(stream) <= 2 || !stateBindingCurrent() ||
                    !selection.matchesGeometry(binding_.geometry) ||
                    !gdn::retainedSelectionDisjointFromState(
                        selection, {owner_.gpu_state_, static_cast<std::size_t>(owner_.state_size_)}) ||
                    !gdn::retainedSelectionDisjointFromState(
                        selection, {owner_.secondary_gpu_state_,
                                    static_cast<std::size_t>(owner_.secondary_state_size_)}) ||
                    !gdn::retainedSelectionDisjointFromState(selection,
                                                             {packed_, owner_.request_state_bank_floats_}))
                    return false;
                const gdn::GDNDenseCompactAcceptedPrefixInput publication{input_.transaction, selection,
                                                                          publicationDestination()};
                cudaGDN_gpu_set_device(owner_.device_ordinal_);
                if (!gdn::launchCUDADenseCompactAcceptedPrefix(publication, stream))
                    return false;
                if (scalar_ != packed_)
                {
                    // R1 owns scalar; R>1 owns packed. Never seed R>1 from a stale scalar.
                    cudaGDN_gpu_memcpy_async(binding_.geometry.requests() == 1 ? packed_ : scalar_,
                                             binding_.geometry.requests() == 1 ? scalar_ : packed_,
                                             static_cast<std::size_t>(state_size_), stream);
                }
                return true;
            }

          private:
            /** @brief Reject any changed canonical state topology before enqueue.
             * @return Original immutable bound state owners and request capacity remain valid. */
            bool stateBindingCurrent() const noexcept
            {
                return owner_.device_state_bound_ && owner_.stateForSize(state_size_) == scalar_ &&
                       owner_.request_state_bank_ == packed_ &&
                       owner_.supportsRequestLiveStateBank(binding_.geometry.requests(), state_size_);
            }
            const CUDAGatedDeltaNet &owner_;
            const gdn::GDNRetainedInvocationBinding binding_;
            const int state_size_;
            float *const scalar_;
            float *const packed_;
            const gdn::GDNDenseCompactCaptureInput input_;
            const gdn::CUDADenseRetentionCapturePlan plan_;
        };
    };


    /** @brief Freeze native geometry over already-bound canonical GPU state.
     * @param sources Frozen raw inputs; no legacy speculative state bindings.
     * @param binding Actual workspace views, terminal requirement and exact cold stream.
     * @return Immutable borrowing invocation; unsupported state/geometry fails before recording.
     * @throws std::invalid_argument For absent device state or unsupported native dimensions. */
    inline std::unique_ptr<gdn::IGDNPreparedRetainedInvocation>
    CUDAGatedDeltaNet::prepareRetainedInvocation(const gdn::MergedRecurrenceInput &sources,
                                                 const gdn::GDNRetainedInvocationBinding &binding) const
    {
        const auto &g = binding.geometry;
        const auto state_size = g.denseBankFloats() / static_cast<std::size_t>(g.requests());
        if ((g.keyWidth() != 64 && g.keyWidth() != 128) ||
            state_size > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            !device_state_bound_ ||
            !supportsRequestLiveStateBank(g.requests(), static_cast<int>(state_size)))
            throw std::invalid_argument("Prepared retained GDN requires supported geometry and "
                                        "existing canonical device state");
        return std::make_unique<PreparedRetainedInvocation>(*this, sources, binding,
                                                            static_cast<int>(state_size));
    }

} // namespace llaminar2
