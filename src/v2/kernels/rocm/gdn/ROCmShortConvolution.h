/**
 * @file ROCmShortConvolution.h
 * @brief ROCm/HIP implementation of ITensorShortConvolution
 *
 * Consumes cache-owned, persistently bound GPU convolution state.
 *
 * Device-pointer design: All input/output pointers passed to forward()
 * are expected to be DEVICE pointers (already on GPU). DeviceGraphExecutor and
 * TransferEngine establish storage and producer-event ordering on the stage
 * stream before this method is called.
 */

#pragma once

#include "execution/moe/GPUExpertIntermediateTiling.h"
#include <limits>
#include "../../../tensors/TensorKernels.h"
#include "../../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../../utils/Logger.h"
#include "kernels/gdn/GDNInPlaceShortConv.h"

#include <algorithm>

extern "C"
{
    bool rocmGDN_short_conv1d(
        const float *input, const float *weight, const float *bias,
        float *output,
        const float *initial_conv_state,
        float *updated_conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream);

    bool rocmGDN_short_conv1d_effective(
        const float *input, const float *weight, const float *bias,
        float *output,
        const float *initial_conv_state,
        float *updated_conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu,
        const int *device_effective_seq_len,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream);

    bool rocmGDN_short_conv1d_effective_with_policy(
        const float *input, const float *weight, const float *bias,
        float *output,
        const float *initial_conv_state,
        float *updated_conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu,
        const int *device_effective_seq_len,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream, bool qualified_default);

    bool rocmGDN_short_conv1d_batched(
        const float *input, const float *weight, const float *bias,
        float *output,
        const float *initial_request_states,
        float *updated_request_states,
        int request_count, int request_seq_len,
        int channels, int kernel_size,
        bool apply_silu,
        const int *device_request_seq_lens,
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
    struct ROCmBatchedShortConvRestoreEntry
    {
        float *live_state = nullptr;
        float *request_zero_state = nullptr;
        const float *capture = nullptr;
    };
    bool rocmGDN_gpu_publish_capture_row_batched(
        const ROCmBatchedShortConvRestoreEntry *entries,
        int count,
        const int *device_row_index,
        int rows,
        int state_size,
        int device_idx,
        void *stream);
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
}

namespace llaminar2
{

    class ROCmShortConvolution : public ITensorShortConvolution
    {
    public:
        explicit ROCmShortConvolution(int device_ordinal)
            : device_ordinal_(device_ordinal) {}

        ~ROCmShortConvolution() override = default;

        bool bindDeviceState(const GDNDeviceStateBinding &binding) override
        {
            if (device_state_bound_ || !binding.valid())
                return false;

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

        bool resetGPUState(void *stream) override { return resetState(stream); }
        /** @brief Borrow the immutable cache-owned device conv_state pointer for retained megakernel execution. */
        float *borrowedLiveDeviceState(int required_state_size) const noexcept
        {
            return stateForSize(required_state_size);
        }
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

        bool extractVerifierStateCapturePublishEntry(
            ROCmBatchedShortConvRestoreEntry &entry,
            int &rows,
            int &state_size,
            int &device_ordinal)
        {
            float *live_state = stateForSize(verifier_state_capture_size_);
            if (!live_state || !request_state_bank_ || !verifier_state_capture_ ||
                verifier_state_capture_rows_ <= 0 || verifier_state_capture_size_ <= 0)
                return false;
            entry = {live_state, request_state_bank_, verifier_state_capture_};
            rows = verifier_state_capture_rows_;
            state_size = verifier_state_capture_size_;
            device_ordinal = device_ordinal_;
            return true;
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

        /**
         * @brief Publish exact scalar raw convolution and compact prepared Q/K together.
         * @param input Original projection/weight/bias operands and arena activation.
         * @return Native enqueue success on the already bound exact stage stream.
         * @throws std::invalid_argument For invalid original scalar head geometry.
         * @details Reuses the original cache live state, speculative destination and
         * snapshot contract. It adds no allocation, state bank, transfer or seed copy.
         */
        bool forwardPreparedQK(const gdn::ScalarPreparedQKConvolution& input) override
        {
            const auto layout=gdn::ScalarPreparedQKLayout::fromHeads(
                input.key_heads,input.value_heads,input.key_width,input.value_width);
            const auto channels=layout.elements+std::size_t(input.value_heads)*input.value_width;
            if(channels>std::size_t(std::numeric_limits<int>::max())/3)return false;
            rocmGDN_gpu_set_device(device_ordinal_);
            const int size=static_cast<int>(channels*3);
            const float* initial=requireState(size,"ROCmShortConvolution::forwardPreparedQK");
            float* destination=resolveVerifierStateDestination(size,stream_);
            if(!initial||!destination)return false;
            return gdn::launchROCmScalarPreparedQKConvolution({input,initial,destination,
                verifier_state_capture_,verifier_state_capture_size_,verifier_state_capture_rows_},stream_);
        }

        bool forward(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            bool apply_silu = true) override
        {
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = channels * (kernel_size - 1);
            float *live_state = requireState(
                required_state_size,
                "ROCmShortConvolution::forward");
            if (!live_state)
                return false;
            float *updated_state =
                resolveVerifierStateDestination(
                    required_state_size,
                    stream_);
            if (!updated_state)
                return false;
            float *effective_output = output;

            // One scalar owner keeps the raw sample through its history update.
            // A complete snapshot producer keeps its original neighborhoods alive.
            const bool snapshot_producer = verifier_state_capture_ &&
                verifier_state_capture_size_ >= required_state_size &&
                verifier_state_capture_rows_ >= seq_len;
            const bool inplace_k4_prefill =
                input == output && kernel_size == 4 && seq_len > 4 && !snapshot_producer &&
                (reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u;
            const bool needs_scratch = input == output && seq_len != 1 && !snapshot_producer &&
                !gdn::usesInPlaceShortConvHistory(seq_len, kernel_size) && !inplace_k4_prefill;
            if (needs_scratch)
            {
                const int required_scratch_size = seq_len * channels;
                if (!scratchPointer() || scratchCapacity() < required_scratch_size)
                {
                    LOG_ERROR("[ROCmShortConvolution] In-place short-conv scratch was not preallocated: need "
                              << required_scratch_size << " floats, have " << scratchCapacity());
                    return false;
                }
                effective_output = scratchPointer();
            }

            // All pointers are device pointers — pass directly to HIP kernel.
            const bool ok = rocmGDN_short_conv1d(
                input, weight, bias, effective_output,
                live_state, updated_state,
                seq_len, channels, kernel_size, apply_silu,
                verifier_state_capture_,
                verifier_state_capture_size_,
                verifier_state_capture_rows_,
                device_ordinal_, stream_);
            if (!ok)
                return false;

            if (needs_scratch)
            {
                const size_t count = static_cast<size_t>(seq_len) * static_cast<size_t>(channels);
                rocmGDN_gpu_memcpy_async(output, scratchPointer(), count, stream_);
            }

            return true;
        }

        bool forwardWithEffectiveSeqLen(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            const int *device_effective_seq_len,
            bool apply_silu = true) override
        {
            return forwardCountedWithPolicy(LocalGPUExpertKernelPolicy::Generic,input,weight,bias,output,conv_state,
                seq_len,channels,kernel_size,device_effective_seq_len,apply_silu);
        }

        /** @brief Submit the original counted verifier convolution with its admitted local topology. */
        bool forwardCountedWithPolicy(LocalGPUExpertKernelPolicy policy,
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            const int *device_effective_seq_len,
            bool apply_silu)
        {
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = channels * (kernel_size - 1);
            float *live_state = requireState(
                required_state_size,
                "ROCmShortConvolution::forwardWithEffectiveSeqLen");
            if (!live_state)
                return false;

            float *updated_state =
                resolveVerifierStateDestination(
                    required_state_size,
                    stream_);
            if (!updated_state)
                return false;
            float *effective_output = output;
            const bool snapshot_producer = verifier_state_capture_ &&
                verifier_state_capture_size_ >= required_state_size &&
                verifier_state_capture_rows_ >= seq_len;
            const bool inplace_k4_prefill =
                input == output && kernel_size == 4 && seq_len > 4 && !snapshot_producer &&
                (reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u;
            const bool needs_scratch = input == output && seq_len != 1 && !snapshot_producer &&
                !gdn::usesInPlaceShortConvHistory(seq_len, kernel_size) && !inplace_k4_prefill;
            if (needs_scratch)
            {
                const int required_scratch_size = seq_len * channels;
                if (!scratchPointer() || scratchCapacity() < required_scratch_size)
                {
                    LOG_ERROR("[ROCmShortConvolution] In-place short-conv scratch was not preallocated: need "
                              << required_scratch_size << " floats, have " << scratchCapacity());
                    return false;
                }
                effective_output = scratchPointer();
            }

            const bool ok = rocmGDN_short_conv1d_effective_with_policy(
                input, weight, bias, effective_output,
                live_state, updated_state,
                seq_len, channels, kernel_size, apply_silu,
                device_effective_seq_len,
                verifier_state_capture_,
                verifier_state_capture_size_,
                verifier_state_capture_rows_,
                device_ordinal_, stream_,usesGFX906MI50Kernels(policy));
            if (!ok)
                return false;

            if (needs_scratch)
            {
                const size_t count = static_cast<size_t>(seq_len) * static_cast<size_t>(channels);
                rocmGDN_gpu_memcpy_async(output, scratchPointer(), count, stream_);
            }

            return true;
        }

        bool forwardBatchedRequests(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int request_count, int request_seq_len,
            int channels, int kernel_size,
            bool apply_silu = true) override
        {
            (void)conv_state;
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = channels * (kernel_size - 1);
            if (seq_len <= 0 || request_count <= 0 || request_seq_len <= 0 ||
                seq_len != request_count * request_seq_len ||
                required_state_size <= 0)
            {
                LOG_ERROR("[ROCmShortConvolution] Invalid request-batched shape"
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
                LOG_ERROR("[ROCmShortConvolution] Request-batched verifier requires "
                          "one speculative conv-state work slot per request");
                return false;
            }

            float *effective_output = output;
            const bool needs_scratch = (input == output);
            const int flattened_output_floats = seq_len * channels;
            if (needs_scratch)
            {
                if (!scratchPointer() || scratchCapacity() < flattened_output_floats)
                {
                    LOG_ERROR("[ROCmShortConvolution] Request-batched in-place scratch too small: need "
                              << flattened_output_floats << " floats, have "
                              << scratchCapacity());
                    return false;
                }
                effective_output = scratchPointer();
            }

            for (int request = 0; request < request_count; ++request)
            {
                const size_t row_offset =
                    static_cast<size_t>(request) *
                    static_cast<size_t>(request_seq_len) *
                    static_cast<size_t>(channels);
                float *initial_state =
                    request_state_bank_ +
                    static_cast<size_t>(request) *
                        static_cast<size_t>(required_state_size);
                float *updated_state = initial_state;
                float *snapshots = nullptr;
                int snapshot_rows = 0;
                if (capture_active)
                {
                    updated_state =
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

                if (!rocmGDN_short_conv1d(
                        input + row_offset,
                        weight,
                        bias,
                        effective_output + row_offset,
                        initial_state,
                        updated_state,
                        request_seq_len, channels, kernel_size, apply_silu,
                        snapshots,
                        required_state_size,
                        snapshot_rows,
                        device_ordinal_, stream_))
                {
                    return false;
                }
            }

            if (needs_scratch)
            {
                rocmGDN_gpu_memcpy_async(
                    output,
                    scratchPointer(),
                    static_cast<size_t>(flattened_output_floats),
                    stream_);
            }
            return true;
        }

        /**
         * @brief Execute one native grouped variable-length request matrix.
         *
         * The HIP launch owns the request dimension and reads all real row
         * counts from device memory. Live and speculative states are contiguous
         * request banks, so this path performs no scalar request replay.
         */
        bool forwardBatchedRequestsWithDeviceSeqLens(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int request_count, int request_seq_len,
            int channels, int kernel_size,
            const int *device_request_seq_lens,
            bool apply_silu = true) override
        {
            (void)conv_state;
            rocmGDN_gpu_set_device(device_ordinal_);
            const int required_state_size = channels * (kernel_size - 1);
            if (!stream_ || !device_request_seq_lens ||
                seq_len <= 0 || request_count <= 0 || request_seq_len <= 0 ||
                seq_len != request_count * request_seq_len ||
                required_state_size <= 0)
            {
                LOG_ERROR("[ROCmShortConvolution] Invalid device-length request-batched shape");
                return false;
            }
            if (!ensureRequestStateBank(request_count, required_state_size))
                return false;

            const bool capture_active =
                verifier_state_capture_ != nullptr &&
                verifier_state_capture_rows_ >= request_count * request_seq_len &&
                verifier_state_capture_size_ == required_state_size;
            float *updated_states = request_state_bank_;
            if (capture_active)
            {
                const int work_floats = request_count * required_state_size;
                if (!speculative_state_work_ ||
                    speculative_state_work_size_ < work_floats)
                {
                    LOG_ERROR("[ROCmShortConvolution] Grouped verifier requires one speculative state slot per request");
                    return false;
                }
                updated_states = speculative_state_work_;
            }

            float *effective_output = output;
            const bool needs_scratch = input == output;
            const int output_floats = seq_len * channels;
            if (needs_scratch)
            {
                if (!scratchPointer() || scratchCapacity() < output_floats)
                {
                    LOG_ERROR("[ROCmShortConvolution] Grouped request scratch is too small: need "
                              << output_floats << " floats, have " << scratchCapacity());
                    return false;
                }
                effective_output = scratchPointer();
            }

            if (!rocmGDN_short_conv1d_batched(
                    input, weight, bias,
                    effective_output,
                    request_state_bank_, updated_states,
                    request_count, request_seq_len,
                    channels, kernel_size, apply_silu,
                    device_request_seq_lens,
                    capture_active ? verifier_state_capture_ : nullptr,
                    required_state_size,
                    capture_active ? verifier_state_capture_rows_ : 0,
                    device_ordinal_, stream_))
            {
                return false;
            }

            if (needs_scratch)
            {
                rocmGDN_gpu_memcpy_async(
                    output,
                    scratchPointer(),
                    static_cast<size_t>(output_floats),
                    stream_);
            }
            return true;
        }

        void bindGPUStream(ExplicitGPUStream stream) override { stream_ = stream.get(); }
        void clearGPUStreamBinding() override { stream_ = nullptr; }

        /**
         * @brief Enqueue a diagnostic copy of the resident request-state bank.
         *
         * Integration tests use this opt-in observation to prove replayed
         * device publication. Production execution never consumes the host
         * destination.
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
                "ROCmShortConvolution::importStateForSize");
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

        void bindScratchWorkspace(float *scratch, int scratch_size) override
        {
            bound_scratch_ = scratch;
            bound_scratch_size_ = scratch_size;
        }

    private:
        int device_ordinal_;
        void *stream_ = nullptr;
        float *gpu_state_ = nullptr;
        int state_size_ = 0;
        float *secondary_gpu_state_ = nullptr;
        int secondary_state_size_ = 0;
        float *request_state_bank_ = nullptr;
        size_t request_state_bank_floats_ = 0;
        int request_state_bank_capacity_ = 0;
        float *bound_scratch_ = nullptr;
        int bound_scratch_size_ = 0;
        float *verifier_state_capture_ = nullptr;
        int verifier_state_capture_rows_ = 0;
        int verifier_state_capture_size_ = 0;
        float *speculative_state_work_ = nullptr;
        int speculative_state_work_size_ = 0;
        bool device_state_bound_ = false;

        /**
         * @brief Resolve one immutable cache-owned state geometry.
         *
         * Captured HIP graph nodes retain their pointer arguments. Geometry
         * lookup must not mutate shared host state based on graph build order.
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

        bool hasState(int required_state_size) const
        {
            return stateForSize(required_state_size) != nullptr;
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

        float *scratchPointer() const
        {
            return bound_scratch_;
        }

        int scratchCapacity() const
        {
            return bound_scratch_size_;
        }

        /**
         * @brief Resolve the state bank written by the next convolution launch.
         *
         * Ordinary execution updates the canonical state in place. Verifier
         * execution instead writes a transactional bank while reading the
         * canonical state directly. Keeping source and destination explicit in
         * the kernel ABI removes the former device-to-device seed copy without
         * changing convolution arithmetic or accepted-row publication.
         */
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
                LOG_ERROR("[ROCmShortConvolution] Speculative verifier state requires an explicit stream");
                return nullptr;
            }
            if (!speculative_state_work_ ||
                speculative_state_work_size_ < required_state_size)
            {
                LOG_ERROR("[ROCmShortConvolution] Speculative verifier state workspace was not bound: need "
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
                LOG_ERROR("[ROCmShortConvolution] Cannot publish live conv state to request zero"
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
                "ROCmShortConvolution::ensureRequestStateBank");
            if (!live_state)
                return false;

            const size_t required_request_floats =
                static_cast<size_t>(request_count) *
                static_cast<size_t>(required_state_size);
            if (!request_state_bank_ ||
                request_count > request_state_bank_capacity_ ||
                required_request_floats > request_state_bank_floats_)
            {
                LOG_ERROR("[ROCmShortConvolution] Cache-owned request conv-state bank is undersized"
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
                    LOG_ERROR("[ROCmShortConvolution] request conv-state publication requires an explicit stream");
                    return false;
                }
                return publishLiveStateToRequestZero(
                    live_state,
                    required_state_size,
                    stream_);
            }
            return true;
        }
    };

} // namespace llaminar2
