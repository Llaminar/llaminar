/**
 * @file ROCmGatedDeltaNet.h
 * @brief ROCm/HIP implementation of ITensorGatedDeltaNet
 *
 * Consumes cache-owned, persistently bound GPU recurrence state. The sole
 * successful device-state binding freezes its canonical physical layout;
 * planar/merged launchers carry that same value through decode, grouped rows,
 * long prefill and snapshots without conversion or a second state bank.
 *
 * Device-pointer design: All input/output pointers passed to chunk_forward()
 * and recurrent_step() are expected to be DEVICE pointers (already on GPU).
 * DeviceGraphExecutor and TransferEngine establish storage and producer-event
 * ordering on the stage stream before these methods are called.
 */

#pragma once

#include "../../../tensors/TensorKernels.h"
#include "../../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../../utils/Logger.h"
#include "kernels/gdn/GDNDeinterleaveRows.h"
#include "kernels/gdn/GDNMergedRecurrence.h"
#include "kernels/gdn/GDNPlanarRecurrence.h"
#include "kernels/gdn/GDNPreparedRetainedInvocation.h"

#include <algorithm>
#include <cstdint>
#include <limits>

extern "C"
{
    bool rocmGDN_recurrent_step(
        const float *q, const float *k, const float *v,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        int device_idx, void *stream);

    bool rocmGDN_chunk_forward(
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

    bool rocmGDN_chunk_forward_effective(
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

    bool rocmGDN_chunk_forward_batched_effective(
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

    // GPU memory helpers (implemented in ROCmGatedDeltaNetKernels.hip)
    void rocmGDN_gpu_memset_zero(float *ptr, size_t count);
    void rocmGDN_gpu_memset_zero_async(float *ptr, size_t count, void *stream);
    void rocmGDN_gpu_memcpy(float *dst, const float *src, size_t count);
    void rocmGDN_gpu_memcpy_async(float *dst, const float *src, size_t count, void *stream);
    void rocmGDN_gpu_memcpy_d2h(float *host_dst, const float *device_src, size_t count);
    void rocmGDN_gpu_memcpy_d2h_async(float *host_dst, const float *device_src, size_t count, void *stream);
    void rocmGDN_gpu_set_device(int ordinal);
    bool rocmGDN_gpu_publish_capture_row_from_device_index(
        float *live_state,
        float *request_zero_state,
        const float *capture,
        const int *device_row_index,
        int rows,
        int state_size,
        int device_idx,
        void *stream);
    bool rocmGDN_gpu_publish_capture_rows_from_device_indices(
        float *request_states,
        float *request_zero_live_state,
        const float *capture,
        const int *device_row_indices,
        int request_count,
        int row_index_stride,
        int rows,
        int state_size,
        int device_idx,
        void *stream);
    bool rocmGDN_gpu_publish_capture_terminal_rows_from_device_lengths(
        float *request_states,
        float *request_zero_live_state,
        const float *capture,
        const int *device_request_seq_lens,
        int request_count,
        int request_row_width,
        int rows,
        int state_size,
        int device_idx,
        void *stream);
    // QKV deinterleave on device
    bool rocmGDN_deinterleave_qkv(
        const float *merged, float *out_q, float *out_k, float *out_v,
        llaminar2::DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
        int d_k, int d_v, int global_v_offset,
        int device_idx, void *stream);
    // Fused QKV deinterleave + 0-ULP Q/K L2-norm + rsqrt(128) scaling for d_k=d_v=128
    bool rocmGDN_deinterleave_qkv_prenorm128(
        const float *merged, float *out_q, float *out_k, float *out_v,
        llaminar2::DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
        int global_v_offset,
        int device_idx, void *stream);
}

namespace llaminar2
{

    class ROCmGatedDeltaNet : public ITensorGatedDeltaNet
    {
    public:
        explicit ROCmGatedDeltaNet(int device_ordinal)
            : device_ordinal_(device_ordinal) {}

        ~ROCmGatedDeltaNet() override = default;

        bool bindDeviceState(const GDNDeviceStateBinding &binding) override
        {
            if (device_state_bound_ || !binding.valid())
                return false;

            recurrence_layout_ = binding.recurrence_layout;
            gpu_state_ = binding.primary_state;
            state_size_ = binding.primary_state_floats;
            secondary_gpu_state_ = binding.secondary_state;
            secondary_state_size_ = binding.secondary_state_floats;
            request_state_bank_ = binding.request_state_bank;
            request_state_bank_floats_ = binding.request_state_bank_floats;
            request_state_bank_capacity_ = binding.request_capacity;
            device_state_bound_ = true;
            return true;
        }

        /** @brief Return the layout frozen by the sole successful device-state binding. */
        GDNRecurrenceStateLayout recurrenceStateLayout() const noexcept override { return recurrence_layout_; }

        bool resetGPUState(void *stream) override { return resetState(stream); }
        /** @brief Borrow the immutable cache-owned device recurrence state pointer for retained megakernel execution. */
        float *borrowedLiveDeviceState(int required_state_size) const noexcept
        {
            return stateForSize(required_state_size);
        }
        /** @brief Extract validated accepted-prefix publication descriptor for cross-layer ROCm batching. */
        static bool extractPreparedAcceptedPrefixInput(
            const gdn::IGDNPreparedRetainedInvocation *invocation,
            const gdn::GDNDenseAcceptedSelection &selection,
            std::optional<gdn::GDNDenseCompactAcceptedPrefixInput> &out,
            bool &qualified_default,
            int &device_ordinal) noexcept;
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

            rocmGDN_gpu_set_device(device_ordinal_);
            const float *src =
                verifier_state_capture_ +
                static_cast<size_t>(row) * static_cast<size_t>(verifier_state_capture_size_);
            if (stream)
            {
                rocmGDN_gpu_memcpy_async(
                    live_state,
                    src,
                    static_cast<size_t>(verifier_state_capture_size_),
                    stream);
            }
            else
            {
                rocmGDN_gpu_memcpy(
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

            const bool ok = rocmGDN_gpu_publish_capture_row_from_device_index(
                live_state,
                request_state_bank_,
                verifier_state_capture_,
                device_row_index,
                verifier_state_capture_rows_,
                verifier_state_capture_size_,
                device_ordinal_,
                stream);
            if (!ok)
                return false;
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

            if (!rocmGDN_gpu_publish_capture_rows_from_device_indices(
                    request_state_bank_,
                    stateForSize(verifier_state_capture_size_),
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
            return true;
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
            if (!rocmGDN_gpu_publish_capture_terminal_rows_from_device_lengths(
                    request_state_bank_,
                    stateForSize(verifier_state_capture_size_),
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
            return true;
        }

        bool supportsPaddedPrefillRealLength() const override { return true; }
        bool isGPUStateReady(int required_state_size) const override
        {
            return hasState(required_state_size);
        }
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

        bool resetState(void *stream)
        {
            if (!device_state_bound_ || !stream)
                return false;

            rocmGDN_gpu_set_device(device_ordinal_);
            if (gpu_state_ != request_state_bank_)
                rocmGDN_gpu_memset_zero_async(gpu_state_, state_size_, stream);
            if (secondary_gpu_state_ && secondary_state_size_ > 0 &&
                secondary_gpu_state_ != request_state_bank_)
                rocmGDN_gpu_memset_zero_async(
                    secondary_gpu_state_, secondary_state_size_, stream);
            if (request_state_bank_ && request_state_bank_floats_ > 0)
            {
                rocmGDN_gpu_memset_zero_async(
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
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = n_heads * d_k * d_v;
            float *live_state = requireState(
                required_state_size,
                "ROCmGatedDeltaNet::chunk_forward");
            if (!live_state)
                return false;
            float *effective_state =
                resolveVerifierStateDestination(
                    required_state_size,
                    stream_);
            if (!effective_state)
                return false;

            // All pointers are device pointers — pass directly to HIP kernel.
            const bool ok = launchBoundPlanar(
                Q, K, V, alpha, beta_raw, A_log, dt_bias,
                output, live_state, effective_state,
                seq_len, n_heads, d_k, d_v, use_qk_l2norm,
                verifier_state_capture_,
                verifier_state_capture_size_,
                verifier_state_capture_rows_,
                device_ordinal_, stream_);
            return ok;
        }

        /**
         * @brief Consume the explicitly paired scalar convolution's compact Q/K activation.
         * @param input Original raw merged V/gates and exact immutable head mapping.
         * @return Native enqueue success; no alternate raw-input program is retried.
         * @throws std::invalid_argument For invalid original scalar head geometry.
         * @details The original cache binding remains the sole live, speculative
         * and snapshot state authority. Its physical layout must be ValueMajor.
         */
        bool chunkForwardPreparedQK(const gdn::ScalarPreparedQKRecurrence& input) override
        {
            if(recurrence_layout_!=GDNRecurrenceStateLayout::ValueMajorKeyContiguous)return false;
            (void)gdn::ScalarPreparedQKLayout::fromHeads(
                input.key_heads,input.value_heads,input.key_width,input.value_width);
            const auto state=std::int64_t(input.value_heads)*input.key_width*input.value_width;
            if(state<=0||state>std::numeric_limits<int>::max())return false;
            rocmGDN_gpu_set_device(device_ordinal_);
            const int size=static_cast<int>(state);
            const float* initial=requireState(size,"ROCmGatedDeltaNet::chunkForwardPreparedQK");
            float* destination=resolveVerifierStateDestination(size,stream_);
            if(!initial||!destination)return false;
            return gdn::launchROCmScalarPreparedQKRecurrence({{
                DeviceRequestRowRanges::fullyActive(1),input.key_heads,input.value_heads,
                input.key_width,input.value_width,input.global_value_offset,input.normalize_qk,
                input.merged,input.alpha,input.beta_raw,input.A_log,input.dt_bias,input.output,
                initial,destination,verifier_state_capture_,verifier_state_capture_size_,
                verifier_state_capture_rows_,recurrence_layout_},input.prepared},stream_);
        }

        /**
         * @brief Execute explicit merged M1 directly; retain optimized prefill layout preparation.
         *
         * Nonidentity M1 has one captured raw recurrence; ordinary prefill retains
         * its original transform and optimized recurrence on the exact stream. The
         * implementation performs no host materialization or synchronization.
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
            if (!merged_qkv || seq_len<=0 || n_k_heads<=0 || n_heads<=0 || d_k<=0 || d_v<=0)
                return false;
            const auto rows=DeviceRequestRowRanges::fullyActive(seq_len);
            if(gdnDeinterleaveElementsPerRequest(rows,n_k_heads,n_heads,d_k,d_v)<=0)
                return false;
            const auto compact_stride=2*std::int64_t(n_k_heads)*d_k+std::int64_t(n_heads)*d_v;
            if(qkv_stride!=compact_stride)return false;

            if (seq_len == 1 && (n_k_heads != n_heads || global_v_head_offset != 0))
            {
                // Resolve exactly the live/speculative banks used by recurrent_step.
                // The merged address specialization introduces no state authority.
                rocmGDN_gpu_set_device(device_ordinal_);
                const auto state_floats=std::int64_t(n_heads)*d_k*d_v;
                if(state_floats<=0 || state_floats>std::numeric_limits<int>::max()) return false;
                const int required_state_size=static_cast<int>(state_floats);
                float* live_state=requireState(required_state_size,"ROCmGatedDeltaNet::chunkForwardMergedQKV");
                if(!live_state)return false;
                float* destination=resolveVerifierStateDestination(required_state_size,stream_);
                if(!destination)return false;
                return gdn::launchROCmMergedRecurrence({
                    DeviceRequestRowRanges::fullyActive(1),n_k_heads,n_heads,d_k,d_v,global_v_head_offset,
                    use_qk_l2norm,merged_qkv,alpha,beta_raw,A_log,dt_bias,output,live_state,destination,
                    verifier_state_capture_,verifier_state_capture_size_,verifier_state_capture_rows_,recurrence_layout_},stream_);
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
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = n_heads * d_k * d_v;
            float *live_state = requireState(
                required_state_size,
                "ROCmGatedDeltaNet::chunkForwardWithEffectiveSeqLen");
            if (!live_state)
                return false;

            float *effective_state =
                resolveVerifierStateDestination(
                    required_state_size,
                    stream_);
            if (!effective_state)
                return false;

            const bool ok = launchBoundPlanarEffective(
                Q, K, V, alpha, beta_raw, A_log, dt_bias,
                output, live_state, effective_state,
                seq_len, n_heads, d_k, d_v, use_qk_l2norm,
                device_effective_seq_len,
                verifier_state_capture_,
                verifier_state_capture_size_,
                verifier_state_capture_rows_,
                device_ordinal_, stream_);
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
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = n_heads * head_dim_k * head_dim_v;
            if (seq_len <= 0 || request_count <= 0 || request_seq_len <= 0 ||
                seq_len != request_count * request_seq_len ||
                required_state_size <= 0)
            {
                LOG_ERROR("[ROCmGatedDeltaNet] Invalid request-batched shape"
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
                LOG_ERROR("[ROCmGatedDeltaNet] Request-batched verifier requires "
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

                if (!launchBoundPlanar(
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
                        request_seq_len, n_heads, head_dim_k, head_dim_v,
                        use_qk_l2norm,
                        snapshots,
                        required_state_size,
                        snapshot_rows,
                        device_ordinal_, stream_))
                {
                    return false;
                }
            }
            return true;
        }

        /**
         * @brief Run variable-length request recurrence as one HIP launch.
         *
         * The grouped launch encodes request identity directly while each
         * block preserves serial timestep order for its request-local state.
         * The kernel reads the canonical request bank and writes its distinct
         * transactional bank directly, so verifier entry needs no seed copy.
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
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size =
                n_heads * head_dim_k * head_dim_v;
            if (!stream_ || !device_request_seq_lens ||
                seq_len <= 0 || request_count <= 0 || request_seq_len <= 0 ||
                seq_len != request_count * request_seq_len ||
                required_state_size <= 0)
            {
                LOG_ERROR("[ROCmGatedDeltaNet] Invalid device-length request-batched shape");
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
                    LOG_ERROR("[ROCmGatedDeltaNet] Grouped verifier requires one speculative state slot per request");
                    return false;
                }
                effective_states = speculative_state_work_;
            }

            return launchBoundPlanarRequests(
                Q, K, V, alpha, beta_raw, A_log, dt_bias,
                output, request_state_bank_, effective_states,
                seq_len, request_count, request_seq_len,
                n_heads, head_dim_k, head_dim_v,
                use_qk_l2norm,
                device_request_seq_lens,
                capture_active ? verifier_state_capture_ : nullptr,
                required_state_size,
                capture_active ? verifier_state_capture_rows_ : 0,
                device_ordinal_, stream_);
        }

        bool recurrent_step(
            const float *q, const float *k, const float *v,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int n_heads, int d_k, int d_v,
            bool use_qk_l2norm) override
        {
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = n_heads * d_k * d_v;
            float *live_state = requireState(
                required_state_size,
                "ROCmGatedDeltaNet::recurrent_step");
            if (!live_state)
                return false;
            float *effective_state =
                resolveVerifierStateDestination(
                    required_state_size,
                    stream_);
            if (!effective_state)
                return false;

            /*
             * Keep ordinary one-token decode on the same row-split chunk
             * kernel used by all-position MTP verification.  Publication
             * restores verifier-captured GDN rows into the live state; if the
             * next decode step uses a mathematically different recurrent-step
             * kernel, the accepted prefix can match immediately and still drift
             * on the following continuation tokens.  CUDA already follows this
             * contract, so ROCm must do the same to make state publication a
             * true replay-equivalent handoff rather than a backend-specific
             * approximation.
             */
            const bool ok = launchBoundPlanar(
                q, k, v, alpha, beta_raw, A_log, dt_bias,
                output, live_state, effective_state,
                /*seq_len=*/1, n_heads, d_k, d_v, use_qk_l2norm,
                verifier_state_capture_,
                verifier_state_capture_size_,
                verifier_state_capture_rows_,
                device_ordinal_, stream_);
            return ok;
        }

        void bindGPUStream(ExplicitGPUStream stream) override { stream_ = stream.get(); }
        void clearGPUStreamBinding() override { stream_ = nullptr; }

        /**
         * @brief Enqueue a diagnostic copy of the resident request-state bank.
         *
         * This observation API exists for integration parity tests and state
         * diagnostics only; production execution never consumes the host copy.
         * The caller owns @p dst_host and must synchronize @p stream before
         * reading it.  Shape validation prevents a diagnostic from silently
         * reading beyond the persistent request allocation.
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

            rocmGDN_gpu_set_device(device_ordinal_);
            rocmGDN_gpu_memcpy_d2h_async(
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

            rocmGDN_gpu_set_device(device_ordinal_);
            if (dst_device)
            {
                auto *dst = static_cast<float *>(dst_device);
                if (stream)
                    rocmGDN_gpu_memcpy_async(dst, gpu_state_, static_cast<size_t>(state_size_), stream);
                else
                    rocmGDN_gpu_memcpy(dst, gpu_state_, static_cast<size_t>(state_size_));
            }
            else
            {
                auto *dst = static_cast<float *>(dst_host);
                if (stream)
                    rocmGDN_gpu_memcpy_d2h_async(dst, gpu_state_, static_cast<size_t>(state_size_), stream);
                else
                    rocmGDN_gpu_memcpy_d2h(dst, gpu_state_, static_cast<size_t>(state_size_));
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

            rocmGDN_gpu_set_device(device_ordinal_);
            if (dst_device)
            {
                auto *dst = static_cast<float *>(dst_device);
                if (stream)
                    rocmGDN_gpu_memcpy_async(dst, src, static_cast<size_t>(target_state_size), stream);
                else
                    rocmGDN_gpu_memcpy(dst, src, static_cast<size_t>(target_state_size));
            }
            else
            {
                auto *dst = static_cast<float *>(dst_host);
                if (stream)
                    rocmGDN_gpu_memcpy_d2h_async(dst, src, static_cast<size_t>(target_state_size), stream);
                else
                    rocmGDN_gpu_memcpy_d2h(dst, src, static_cast<size_t>(target_state_size));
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

            rocmGDN_gpu_set_device(device_ordinal_);
            if (stream)
            {
                rocmGDN_gpu_memcpy_async(gpu_state_, src, static_cast<size_t>(state_size_), stream);
            }
            else
            {
                rocmGDN_gpu_memcpy(gpu_state_, src, static_cast<size_t>(state_size_));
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
                "ROCmGatedDeltaNet::importStateForSize");
            if (!target_state)
                return false;

            rocmGDN_gpu_set_device(device_ordinal_);
            if (stream)
            {
                rocmGDN_gpu_memcpy_async(
                    target_state,
                    src,
                    static_cast<size_t>(target_state_size),
                    stream);
            }
            else
            {
                rocmGDN_gpu_memcpy(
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
         * @brief Split only live request rows into caller-owned physical planes.
         * @param d_merged_qkv Ordered merged input on the bound stream.
         * @param d_q Output borrow of the physical Q plane.
         * @param d_k Output borrow of the physical K plane.
         * @param d_v Output borrow of the physical V plane.
         * @param rows Frozen request strides and their borrowed length authority.
         * @param n_k_heads Merged key/query heads.
         * @param n_v_heads Local output heads.
         * @param head_dim_k Key/query head width.
         * @param head_dim_v Value head width.
         * @param global_v_head_offset Global modular head coordinate.
         * @return True after enqueue; absent stream/workspace or invalid geometry fails.
         *
         * Plane addresses are derived from physical capacity, never a replay's
         * length. Empty and shrinking requests retain pointers but touch no
         * inactive input/output; no allocation, host count or synchronization is used.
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
            rocmGDN_gpu_set_device(device_ordinal_);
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
                    LOG_ERROR("[ROCmGatedDeltaNet] bound deinterleave workspace too small"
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
                LOG_ERROR("[ROCmGatedDeltaNet] deinterleave_qkv_device requires bound graph workspace"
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

            return rocmGDN_deinterleave_qkv(
                d_merged_qkv, d_q, d_k, d_v,
                rows, n_k_heads, n_v_heads,
                head_dim_k, head_dim_v, global_v_head_offset,
                device_ordinal_, stream_);
        }

        bool supportsPreNormMergedPrefill(
            int requests, int per_request, int heads, int d_k, int d_v, bool use_qk_l2norm) const noexcept override
        {
            return recurrence_layout_ == GDNRecurrenceStateLayout::ValueMajorKeyContiguous &&
                   verifier_state_capture_ == nullptr &&
                   use_qk_l2norm &&
                   d_k == 128 && d_v == 128 &&
                   per_request > 8 &&
                   requests > 0 && heads > 0 &&
                   requests * heads <= 24;
        }

        bool forwardPreNormMergedPrefill(
            const float *d_merged_qkv,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output,
            DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
            int d_k, int d_v, int global_v_head_offset) override
        {
            if (!stream_ || !d_merged_qkv || d_k != 128 || d_v != 128 ||
                !supportsPreNormMergedPrefill(rows.requests(), rows.rowsPerRequest(), n_v_heads, d_k, d_v, true) ||
                gdnDeinterleaveElementsPerRequest(rows, n_k_heads, n_v_heads, d_k, d_v) <= 0)
                return false;
            rocmGDN_gpu_set_device(device_ordinal_);
            const int seq_len = rows.physicalRows();
            const size_t q_elems = static_cast<size_t>(seq_len) * n_v_heads * 128u;
            const size_t total = 3u * q_elems;
            if (!bound_deinterleave_scratch_ || total > bound_deinterleave_scratch_size_)
                return false;
            float *buf_q = bound_deinterleave_scratch_;
            float *buf_k = buf_q + q_elems;
            float *buf_v = buf_k + q_elems;
            if (!rocmGDN_deinterleave_qkv_prenorm128(
                    d_merged_qkv, buf_q, buf_k, buf_v,
                    rows, n_k_heads, n_v_heads, global_v_head_offset,
                    device_ordinal_, stream_))
                return false;

            const int required_state_size = n_v_heads * 128 * 128;
            const float *initial_state = nullptr;
            float *updated_state = nullptr;
            if (rows.requests() > 1)
            {
                if (!ensureRequestStateBank(rows.requests(), required_state_size))
                    return false;
                initial_state = request_state_bank_;
                updated_state = request_state_bank_;
            }
            else
            {
                float *live_state = requireState(
                    required_state_size, "ROCmGatedDeltaNet::forwardPreNormMergedPrefill");
                if (!live_state)
                    return false;
                float *effective_state = resolveVerifierStateDestination(required_state_size, stream_);
                if (!effective_state)
                    return false;
                initial_state = live_state;
                updated_state = effective_state;
            }
            float *wy_workspace = nullptr;
            size_t wy_floats = 0;
            if (rows.requests() == 1)
            {
                const size_t needed_wy = gdn::gdnWYPrefillWorkspaceFloats(
                    rows.rowsPerRequest(), n_v_heads, 128, 128);
                if (needed_wy > 0 && bound_deinterleave_scratch_size_ >= total + needed_wy)
                {
                    wy_workspace = bound_deinterleave_scratch_ + total;
                    wy_floats = needed_wy;
                }
            }
            return gdn::launchROCmPlanarRecurrence({
                rows, n_v_heads, 128, 128, /*normalize_qk=*/false,
                buf_q, buf_k, buf_v, alpha, beta_raw, A_log, dt_bias, output,
                initial_state, updated_state, nullptr, 0, 0,
                recurrence_layout_, /*qk_prenormalized_scaled=*/true,
                wy_workspace, wy_floats}, stream_);
        }

    private:
        // Written once by bindDeviceState before any snapshot binding/capture.
        GDNRecurrenceStateLayout recurrence_layout_=GDNRecurrenceStateLayout::KeyMajorValueContiguous;
        int device_ordinal_;

        /**
         * @brief Bind the immutable admitted state layout to a fully-active planar launch.
         * @param Q,K,V Original expanded planar inputs.
         * @param alpha,beta_raw Original projected gates.
         * @param A_log,dt_bias Original learned head gates.
         * @param output Exclusive activation destination.
         * @param initial_state,updated_state Same-layout state owners; exact alias is legal.
         * @param seq_len Physical rows in this request.
         * @param heads,dk,dv Original recurrence geometry.
         * @param normalize Original raw-input normalization policy.
         * @param snapshots Optional same-layout snapshot owner.
         * @param stride,maximum Full admitted snapshot envelope.
         * @param device Exact owner ordinal retained by this backend.
         * @param stream Exact caller-owned non-default stream.
         * @return Typed native admission/enqueue status.
         */
        bool launchBoundPlanar(const float* Q,const float* K,const float* V,
            const float* alpha,const float* beta_raw,const float* A_log,const float* dt_bias,
            float* output,const float* initial_state,float* updated_state,int seq_len,int heads,int dk,int dv,
            bool normalize,float* snapshots,int stride,int maximum,int device,void* stream)
        {
            if(seq_len<=0||device!=device_ordinal_||reinterpret_cast<std::uintptr_t>(stream)<=2)return false;
            return gdn::launchROCmPlanarRecurrence({DeviceRequestRowRanges::fullyActive(seq_len),heads,dk,dv,normalize,
                Q,K,V,alpha,beta_raw,A_log,dt_bias,output,initial_state,updated_state,snapshots,stride,maximum,recurrence_layout_},stream);
        }
        /**
         * @brief Bind one device-owned live prefix without reading it on the host.
         * @param Q,K,V Original expanded planar input planes.
         * @param alpha,beta_raw Original projected gates.
         * @param A_log,dt_bias Original learned gates.
         * @param output Original activation destination.
         * @param initial_state,updated_state Original same-layout state owners.
         * @param seq_len Physical request capacity.
         * @param heads,dk,dv Original head/key/value geometry.
         * @param normalize Original raw normalization flag.
         * @param count Original replay-owned live-prefix pointer.
         * @param snapshots Optional same-layout snapshots.
         * @param stride,maximum Full snapshot envelope.
         * @param device Exact owner ordinal.
         * @param stream Exact caller-owned stream.
         * @return Typed native admission/enqueue status.
         */
        bool launchBoundPlanarEffective(const float* Q,const float* K,const float* V,
            const float* alpha,const float* beta_raw,const float* A_log,const float* dt_bias,
            float* output,const float* initial_state,float* updated_state,int seq_len,int heads,int dk,int dv,
            bool normalize,const int* count,float* snapshots,int stride,int maximum,int device,void* stream)
        {
            if(seq_len<=0||!count||device!=device_ordinal_||reinterpret_cast<std::uintptr_t>(stream)<=2)return false;
            return gdn::launchROCmPlanarRecurrence({DeviceRequestRowRanges::deviceCounted(1,seq_len,count),heads,dk,dv,normalize,
                Q,K,V,alpha,beta_raw,A_log,dt_bias,output,initial_state,updated_state,snapshots,stride,maximum,recurrence_layout_},stream);
        }
        /**
         * @brief Bind independent original request counts to one native grid.
         * @param Q,K,V Original request-major expanded planes.
         * @param alpha,beta_raw Original projected gates.
         * @param A_log,dt_bias Original learned gates.
         * @param output Original activation destination.
         * @param initial_state,updated_state Original per-request same-layout state banks.
         * @param seq_len,requests,per_request Exact original physical row topology.
         * @param heads,dk,dv Original recurrence dimensions.
         * @param normalize Original raw normalization policy.
         * @param counts Original independent device prefix array.
         * @param snapshots Optional same-layout snapshots in flattened original row order.
         * @param stride,maximum Original snapshot envelope.
         * @param device Exact owner ordinal.
         * @param stream Exact non-default caller stream.
         * @return Typed native admission/enqueue status.
         */
        bool launchBoundPlanarRequests(const float* Q,const float* K,const float* V,
            const float* alpha,const float* beta_raw,const float* A_log,const float* dt_bias,
            float* output,const float* initial_state,float* updated_state,int seq_len,int requests,int per_request,
            int heads,int dk,int dv,bool normalize,const int* counts,float* snapshots,int stride,int maximum,int device,void* stream)
        {
            if(seq_len<=0||requests<=0||per_request<=0||std::int64_t(requests)*per_request!=seq_len||!counts||
                device!=device_ordinal_||reinterpret_cast<std::uintptr_t>(stream)<=2)return false;
            return gdn::launchROCmPlanarRecurrence({DeviceRequestRowRanges::deviceCounted(requests,per_request,counts),heads,dk,dv,
                normalize,Q,K,V,alpha,beta_raw,A_log,dt_bias,output,initial_state,updated_state,snapshots,stride,maximum,recurrence_layout_},stream);
        }


        void *stream_ = nullptr;
        float *gpu_state_ = nullptr;
        int state_size_ = 0;
        float *secondary_gpu_state_ = nullptr;
        int secondary_state_size_ = 0;
        float *request_state_bank_ = nullptr;
        size_t request_state_bank_floats_ = 0;
        int request_state_bank_capacity_ = 0;
        float *bound_deinterleave_scratch_ = nullptr;
        size_t bound_deinterleave_scratch_size_ = 0;
        float *verifier_state_capture_ = nullptr;
        int verifier_state_capture_rows_ = 0;
        int verifier_state_capture_size_ = 0;
        float *speculative_state_work_ = nullptr;
        int speculative_state_work_size_ = 0;
        bool device_state_bound_ = false;

        bool hasState(int required_state_size) const
        {
            return stateForSize(required_state_size) != nullptr;
        }

        /**
         * @brief Resolve one immutable cache-owned state geometry.
         *
         * HIP graph nodes retain the pointer arguments recorded during
         * capture. Geometry lookup is therefore side-effect free and cannot
         * depend on whichever graph was constructed most recently.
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
                LOG_ERROR("[ROCmGatedDeltaNet] Speculative verifier state requires an explicit stream");
                return nullptr;
            }
            if (!speculative_state_work_ ||
                speculative_state_work_size_ < required_state_size)
            {
                LOG_ERROR("[ROCmGatedDeltaNet] Speculative verifier state workspace was not bound: need "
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
                LOG_ERROR("[ROCmGatedDeltaNet] Cannot publish live recurrence state to request zero"
                          << " state_size=" << live_state_size
                          << " request_capacity=" << request_state_bank_capacity_
                          << " request_floats=" << request_state_bank_floats_);
                return false;
            }

            if (live_state == request_state_bank_)
                return true;

            rocmGDN_gpu_set_device(device_ordinal_);
            rocmGDN_gpu_memcpy_async(
                request_state_bank_,
                live_state,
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
                "ROCmGatedDeltaNet::ensureRequestStateBank");
            if (!live_state)
                return false;

            const size_t required_request_floats =
                static_cast<size_t>(request_count) *
                static_cast<size_t>(required_state_size);
            if (!request_state_bank_ ||
                request_count > request_state_bank_capacity_ ||
                required_request_floats > request_state_bank_floats_)
            {
                LOG_ERROR("[ROCmGatedDeltaNet] Cache-owned request recurrence-state bank is undersized"
                          << " requests=" << request_count
                          << " state_size=" << required_state_size
                          << " request_capacity=" << request_state_bank_capacity_
                          << " available_floats=" << request_state_bank_floats_);
                return false;
            }

            if (request_count == 1)
            {
                if (!stream_)
                {
                    LOG_ERROR("[ROCmGatedDeltaNet] request recurrence-state publication requires an explicit stream");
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
            PreparedRetainedInvocation(const ROCmGatedDeltaNet &owner,
                                       const gdn::MergedRecurrenceInput &sources,
                                       const gdn::GDNRetainedInvocationBinding &binding, int state_size)
                : owner_(owner), binding_(binding), state_size_(state_size),
                  scalar_(owner.stateForSize(state_size)), packed_(owner.request_state_bank_),
                  input_(gdn::makeGDNRetainedCaptureInput(
                      sources, binding, binding.geometry.requests() == 1 ? scalar_ : packed_,
                      owner.recurrence_layout_, gdn::GDNDenseCompactArithmetic::ROCmFourPartFusedUpdateV1))
            {
                if (!gdn::prepareROCmGDNRetainedCaptureStream(owner.device_ordinal_,
                                                              binding.capture_stream))
                    throw std::invalid_argument(
                        "ROCm retained capture requires its exact idle device stream");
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
                return 512ULL + (static_cast<std::uint64_t>(binding_.terminal_kind) << 4) +
                    (static_cast<std::uint64_t>(binding_.verifier_kernel_policy) << 10);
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
                       gdn::sameGDNRetainedCaptureInput(input_, other->input_);
            }
            /** @brief Record the frozen recurrence on its authenticated capture stream.
             * @return Native submission succeeded; no shared kernel binding is modified. */
            bool capture() const override
            {
                if (!stateBindingCurrent())
                    return false;
                rocmGDN_gpu_set_device(owner_.device_ordinal_);
                return gdn::launchROCmDenseCompactRecurrence(input_, binding_.capture_stream);
            }
            /** @brief Publish under the existing exact device/event authority, possibly on another stream.
             * @param selection Immutable typed metadata view authenticated by the native whole-plan guard.
             * @param stream Explicit same-device publication stream with producer-event ordering
             * established.
             * @return Publication and the one necessary scalar/request-zero visibility edge succeeded. */
            bool extractAcceptedPrefixInput(
                const gdn::GDNDenseAcceptedSelection &selection,
                std::optional<gdn::GDNDenseCompactAcceptedPrefixInput> &out,
                bool &qualified_default,
                int &device_ordinal) const noexcept
            {
                if (!stateBindingCurrent() ||
                    !selection.matchesGeometry(binding_.geometry) ||
                    !gdn::retainedSelectionDisjointFromState(
                        selection, {owner_.gpu_state_, static_cast<std::size_t>(owner_.state_size_)}) ||
                    !gdn::retainedSelectionDisjointFromState(
                        selection, {owner_.secondary_gpu_state_,
                                    static_cast<std::size_t>(owner_.secondary_state_size_)}) ||
                    !gdn::retainedSelectionDisjointFromState(selection,
                                                             {packed_, owner_.request_state_bank_floats_}))
                    return false;
                const auto mirror = scalar_ == packed_ ? gdn::GDNDenseCompactRequestZeroMirror::none() :
                    gdn::GDNDenseCompactRequestZeroMirror::borrow(binding_.geometry,
                        binding_.geometry.requests() == 1 ? packed_ : scalar_,
                        static_cast<std::size_t>(state_size_));
                out.emplace(gdn::GDNDenseCompactAcceptedPrefixInput{
                    input_.transaction, selection, publicationDestination(), mirror});
                qualified_default = usesGFX906MI50Kernels(binding_.verifier_kernel_policy);
                device_ordinal = owner_.device_ordinal_;
                return true;
            }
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
                const auto mirror = scalar_ == packed_ ? gdn::GDNDenseCompactRequestZeroMirror::none() :
                    gdn::GDNDenseCompactRequestZeroMirror::borrow(binding_.geometry,
                        binding_.geometry.requests() == 1 ? packed_ : scalar_,
                        static_cast<std::size_t>(state_size_));
                const gdn::GDNDenseCompactAcceptedPrefixInput publication{input_.transaction, selection,
                    publicationDestination(), mirror};
                rocmGDN_gpu_set_device(owner_.device_ordinal_);
                if (!gdn::launchROCmDenseCompactAcceptedPrefixWithPolicy(publication,stream,
                        usesGFX906MI50Kernels(binding_.verifier_kernel_policy)))
                    return false;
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
            const ROCmGatedDeltaNet &owner_;
            const gdn::GDNRetainedInvocationBinding binding_;
            const int state_size_;
            float *const scalar_;
            float *const packed_;
            const gdn::GDNDenseCompactCaptureInput input_;
        };
    };


    /** @brief Freeze native geometry over already-bound canonical GPU state.
     * @param sources Frozen raw inputs; no legacy speculative state bindings.
     * @param binding Actual workspace views, terminal requirement and exact cold stream.
     * @return Immutable borrowing invocation; unsupported state/geometry fails before recording.
     * @throws std::invalid_argument For absent device state or unsupported native dimensions. */
    inline std::unique_ptr<gdn::IGDNPreparedRetainedInvocation>
    ROCmGatedDeltaNet::prepareRetainedInvocation(const gdn::MergedRecurrenceInput &sources,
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

    inline bool ROCmGatedDeltaNet::extractPreparedAcceptedPrefixInput(
        const gdn::IGDNPreparedRetainedInvocation *invocation,
        const gdn::GDNDenseAcceptedSelection &selection,
        std::optional<gdn::GDNDenseCompactAcceptedPrefixInput> &out,
        bool &qualified_default,
        int &device_ordinal) noexcept
    {
        const auto *prepared = dynamic_cast<const PreparedRetainedInvocation *>(invocation);
        return prepared && prepared->extractAcceptedPrefixInput(
            selection, out, qualified_default, device_ordinal);
    }

} // namespace llaminar2
