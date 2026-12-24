/**
 * @file CPUShortConvolution.cpp
 * @brief CPU implementation of causal depthwise conv1d + SiLU
 *
 * Two execution paths:
 *   Prefill (seq_len > 1): Full causal conv1d with zero-padding, stores tail in conv_state
 *   Decode  (seq_len == 1): Conv1d update using conv_state history
 *
 * Prefill is AVX-512 vectorized (16-wide) with pre-transposed weights for
 * contiguous SIMD loads across channels. Decode is AVX-512 vectorized across
 * the channel dimension.
 *
 * Reference: torch_causal_conv1d_update() and F.conv1d() in HuggingFace transformers
 */

#include "CPUShortConvolution.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../utils/PerfStatsCollector.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "../simd/AVX2Helpers.h"
#if LLAMINAR_COMPILED_WITH_NEON
#include "../simd/NEONHelpers.h"
#endif

namespace llaminar2
{
#ifdef __AVX512F__
    static inline __m512 avx512_silu(__m512 vx);
#endif

    /**
     * @brief Compute one causal short-conv decode channel and publish its state.
     *
     * The grouped verifier path and ordinary one-token decode both call this
     * helper so they share the exact same scalar accumulation and state-update
     * order.  Qwen3.6 GDN layers are sensitive enough that a few ULPs in the
     * short-conv output can be amplified by later recurrent/projection layers,
     * so verifier chunks must not carry a near-duplicate arithmetic sequence.
     */
    static inline float shortconv_decode_sum_and_update_channel(
        const float *input_row,
        const float *weight,
        const float *bias,
        float *conv_state,
        int channel,
        int kernel_size)
    {
        const int state_len = kernel_size - 1;
        const float *w = weight + static_cast<size_t>(channel) * kernel_size;
        float *state = conv_state + static_cast<size_t>(channel) * state_len;
        const float current_input = input_row[channel];

        // Explicit FMA chain in increasing tap order, the same program as the
        // SIMD prefill leaves. Implicit `sum += w * x` left contraction and SLP
        // vectorization of the products to each inlining site, so the serial
        // and verifier callers of this helper could round differently.
        float sum = bias ? bias[channel] : 0.0f;
        for (int k = 0; k < state_len; ++k)
            sum = std::fma(w[k], state[k], sum);
        sum = std::fma(w[state_len], current_input, sum);

        for (int k = 0; k < state_len - 1; ++k)
            state[k] = state[k + 1];
        if (state_len > 0)
            state[state_len - 1] = current_input;

        return sum;
    }

    bool CPUShortConvolution::resetGPUState(void *stream)
    {
        (void)stream;
        request_state_bank_.clear();
        request_state_size_ = 0;
        request_state_capacity_ = 0;
        request_input_copy_.clear();
        owned_speculative_state_work_.clear();
        return true;
    }

    bool CPUShortConvolution::ensureRequestStateBank(
        int request_count,
        int state_floats,
        const float *request_zero_state)
    {
        if (request_count <= 0 || state_floats <= 0 || !request_zero_state)
            return false;

        if (request_state_size_ != state_floats)
        {
            request_state_bank_.assign(
                static_cast<size_t>(request_count) * state_floats,
                0.0f);
            request_state_size_ = state_floats;
            request_state_capacity_ = request_count;
        }
        else if (request_state_capacity_ < request_count)
        {
            request_state_bank_.resize(
                static_cast<size_t>(request_count) * state_floats,
                0.0f);
            request_state_capacity_ = request_count;
        }

        /*
         * Request zero retains the public host-state ABI used by prefix-cache
         * import/export.  Re-adopting it at each grouped call also makes an
         * external prefix restore immediately visible without a second mirror.
         */
        std::memcpy(
            request_state_bank_.data(),
            request_zero_state,
            static_cast<size_t>(state_floats) * sizeof(float));
        return true;
    }

    /**
     * @brief Store a block of decode sums through the same SiLU path everywhere.
     *
     * The helper keeps grouped verifier rows concurrent over channel blocks but
     * makes their publication numerically identical to serial decode.  Full
     * AVX512/AVX2 blocks use the existing vector approximations; tails use the
     * scalar reference form used by ordinary decode tails.
     */
    static inline void shortconv_store_decode_block(
        const float *sums,
        float *output,
        int width,
        bool apply_silu)
    {
        if (!apply_silu)
        {
            for (int lane = 0; lane < width; ++lane)
                output[lane] = sums[lane];
            return;
        }

#if defined(__AVX512F__)
        if (width == 16)
        {
            __m512 vsum = _mm512_load_ps(sums);
            vsum = avx512_silu(vsum);
            _mm512_storeu_ps(output, vsum);
            return;
        }
#endif
#if defined(__AVX2__)
        if (width == 8)
        {
            __m256 vsum = _mm256_load_ps(sums);
            vsum = avx2::fast_silu(vsum);
            _mm256_storeu_ps(output, vsum);
            return;
        }
#endif

        for (int lane = 0; lane < width; ++lane)
        {
            const float sum = sums[lane];
            output[lane] = sum / (1.0f + std::exp(-sum));
        }
    }

    void CPUShortConvolution::bindVerifierStateCaptureWorkspace(float *workspace, int rows, int state_size)
    {
        verifier_state_capture_ = workspace;
        verifier_state_capture_rows_ = rows;
        verifier_state_capture_size_ = state_size;
    }

    void CPUShortConvolution::bindSpeculativeStateWorkspace(float *workspace, int state_size)
    {
        speculative_state_work_ = workspace;
        speculative_state_work_size_ = state_size;
    }

    bool CPUShortConvolution::restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream)
    {
        if (row < 0 || row >= verifier_state_capture_rows_)
            return false;
        return restoreStateFromSnapshot(
            dst_state,
            verifier_state_capture_,
            row,
            verifier_state_capture_size_,
            verifier_state_capture_size_,
            stream);
    }

    bool CPUShortConvolution::restoreVerifierStateCaptureRows(
        float *dst_state,
        const int *host_row_indices,
        int request_count,
        void *stream)
    {
        (void)stream;
        if (!dst_state || !host_row_indices || request_count <= 0 ||
            !verifier_state_capture_ || verifier_state_capture_size_ <= 0)
        {
            return false;
        }

        /*
         * Validate the complete publication vector before changing any live
         * request slot.  A malformed later row must not leave earlier requests
         * committed to a new speculative timeline while the caller observes a
         * failed transaction.
         */
        for (int request = 0; request < request_count; ++request)
        {
            const int row = host_row_indices[request];
            if (row >= verifier_state_capture_rows_)
                return false;
        }

        if (request_count == 1)
        {
            /*
             * The scheduler represents every host publication as a row vector,
             * including the common single-request case.  Ordinary grouped MTP
             * execution uses the public conv_state directly and therefore has
             * no reason to allocate or initialize a request-state bank.  Its
             * one selected snapshot can be committed straight into that live
             * state.  This is state publication only: no convolution row is
             * replayed and no floating-point operation is repeated.
             */
            const int row = host_row_indices[0];
            if (row >= 0)
            {
                std::memcpy(
                    dst_state,
                    verifier_state_capture_ +
                        static_cast<size_t>(row) * verifier_state_capture_size_,
                    static_cast<size_t>(verifier_state_capture_size_) * sizeof(float));
            }

            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_shortconv_request_batched_state_publications",
                1.0,
                "decode",
                "cpu",
                {{"request_count", "1"},
                 {"publication_policy", "single_request_snapshot_copy"}});
            return true;
        }

        if (request_count > request_state_capacity_ ||
            request_state_size_ <= 0 ||
            verifier_state_capture_size_ < request_state_size_)
        {
            return false;
        }

        for (int request = 0; request < request_count; ++request)
        {
            const int row = host_row_indices[request];
            if (row < 0)
                continue;
            float *destination =
                request_state_bank_.data() +
                static_cast<size_t>(request) * request_state_size_;
            const float *source =
                verifier_state_capture_ +
                static_cast<size_t>(row) * verifier_state_capture_size_;
            std::memcpy(
                destination,
                source,
                static_cast<size_t>(request_state_size_) * sizeof(float));
            if (request == 0)
            {
                std::memcpy(
                    dst_state,
                    destination,
                    static_cast<size_t>(request_state_size_) * sizeof(float));
            }
        }

        PerfStatsCollector::addCounter(
            "kernel",
            "cpu_shortconv_request_batched_state_publications",
            1.0,
            "decode",
            "cpu",
            {{"request_count", std::to_string(request_count)},
             {"publication_policy", "request_bank_snapshot_copy"}});
        return true;
    }

    float *CPUShortConvolution::prepareSpeculativeState(float *live_state, int state_floats)
    {
        if (!live_state || state_floats <= 0)
            return nullptr;

        float *work = nullptr;
        if (speculative_state_work_ && speculative_state_work_size_ >= state_floats)
        {
            work = speculative_state_work_;
        }
        else
        {
            owned_speculative_state_work_.resize(static_cast<size_t>(state_floats));
            work = owned_speculative_state_work_.data();
            speculative_state_work_size_ = std::max(speculative_state_work_size_, state_floats);
        }

        std::memcpy(work, live_state, static_cast<size_t>(state_floats) * sizeof(float));
        return work;
    }

    bool CPUShortConvolution::forward(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        const int state_len = kernel_size - 1;
        const int state_floats = channels * std::max(0, state_len);
        const bool grouped_verifier_capture_active =
            seq_len > 1 &&
            verifier_state_capture_ &&
            verifier_state_capture_rows_ > 0 &&
            verifier_state_capture_size_ >= state_floats &&
            state_floats > 0;
        if (grouped_verifier_capture_active)
        {
            /*
             * Capture slots mean "run this multi-row verifier chunk
             * speculatively."  They must not change ordinary one-token decode:
             * serial decode is the live-state oracle and must mutate
             * conv_state in-place even when a verifier graph previously bound
             * capture workspace on this shared kernel object.
             */
            float *speculative_state = prepareSpeculativeState(conv_state, state_floats);
            if (!speculative_state)
                return false;
            return forwardWithStateSnapshots(
                input, weight, bias, output, speculative_state,
                seq_len, channels, kernel_size,
                verifier_state_capture_,
                verifier_state_capture_size_,
                verifier_state_capture_rows_,
                apply_silu);
        }

        if (seq_len == 1)
        {
            return executeDecode(input, weight, bias, output, conv_state,
                                 channels, kernel_size, apply_silu);
        }
        else
        {
            const int state_len = kernel_size - 1;
            const int state_floats = channels * state_len;
            if (verifier_state_capture_ &&
                verifier_state_capture_rows_ > 0 &&
                verifier_state_capture_size_ >= state_floats)
            {
                return forwardWithStateSnapshots(
                    input, weight, bias,
                    output, conv_state,
                    seq_len, channels, kernel_size,
                    verifier_state_capture_,
                    verifier_state_capture_size_,
                    verifier_state_capture_rows_,
                    apply_silu);
            }

            const bool ok = executePrefillPreservingInPlaceTail(
                input, weight, bias, output, conv_state,
                seq_len, channels, kernel_size, apply_silu);
            return ok;
        }
    }

    bool CPUShortConvolution::forwardWithStateSnapshots(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        float *state_snapshots, int snapshot_stride_floats,
        int max_snapshot_rows,
        bool apply_silu)
    {
        if (!conv_state || !state_snapshots || seq_len <= 0 || channels <= 0 || kernel_size <= 0)
            return false;

        const int state_len = kernel_size - 1;
        const int state_floats = channels * state_len;
        if (state_len <= 0 || snapshot_stride_floats < state_floats || max_snapshot_rows <= 0)
            return false;

        PerfStatsCollector::addCounter(
            "kernel",
            "cpu_shortconv_grouped_verifier_rows_calls",
            1.0,
            "verifier",
            "cpu",
            {{"verifier_rows", std::to_string(seq_len)},
             {"channels", std::to_string(channels)},
             {"kernel_size", std::to_string(kernel_size)},
             {"snapshot_rows", std::to_string(std::min(seq_len, max_snapshot_rows))},
             {"execution_policy", "channel_block_grouped"}});

        std::vector<float> raw_input_copy;
        const float *raw_input = input;
        if (input == output)
        {
            raw_input_copy.assign(input, input + static_cast<size_t>(seq_len) * channels);
            raw_input = raw_input_copy.data();
        }

        /**
         * Publishable MTP verifier rows must be decode-equivalent, but calling
         * the one-token decode helper once per row repeatedly opens OpenMP
         * worksharing regions and is the wrong shape for M=2..4 verifier work.
         *
         * The causal dependency is per channel only.  This grouped path assigns
         * channel blocks to worker threads and then walks all verifier rows for
         * that block through the same mutable-state update order as ordinary
         * decode: compute from the current state, shift the state, append the
         * current input row, apply the ISA-specific SiLU path, then snapshot the
         * post-row state.  Keeping the mutable update sequence matters because
         * Qwen3.6 GDN layers can amplify even sub-ULP differences across later
         * attention and FFN stages.
         */
        int channel_block_width = 1;
#if defined(__AVX512F__)
        if (activeISALevel() == ISALevel::AVX512)
        {
            channel_block_width = 16;
        }
        else
#endif
#if defined(__AVX2__)
        if (activeISALevel() == ISALevel::AVX2)
        {
            channel_block_width = 8;
        }
#endif

        auto grouped_decode_equivalent = [&]()
        {
#pragma omp for schedule(static)
            for (int block = 0; block < (channels + channel_block_width - 1) / channel_block_width; ++block)
            {
                const int c_start = block * channel_block_width;
                const int c_width = std::min(channel_block_width, channels - c_start);
                alignas(64) float sums[16];

                for (int t = 0; t < seq_len; ++t)
                {
                    const float *input_row =
                        raw_input + static_cast<size_t>(t) * channels;
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int c = c_start + ci;
                        sums[ci] = shortconv_decode_sum_and_update_channel(
                            input_row, weight, bias, conv_state, c, kernel_size);
                    }

                    float *output_row =
                        output + static_cast<size_t>(t) * channels + c_start;
                    shortconv_store_decode_block(
                        sums, output_row, c_width, apply_silu);

                    if (t < max_snapshot_rows)
                    {
                        for (int ci = 0; ci < c_width; ++ci)
                        {
                            const int c = c_start + ci;
                            const float *state = conv_state + static_cast<size_t>(c) * state_len;
                            float *snapshot =
                                state_snapshots + static_cast<size_t>(t) * snapshot_stride_floats +
                                static_cast<size_t>(c) * state_len;
                            std::memcpy(snapshot, state, static_cast<size_t>(state_len) * sizeof(float));
                        }
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(grouped_decode_equivalent);
        return true;
    }

    void CPUShortConvolution::prepareVerifierSnapshotsScratch(int max_rows, int channels)
    {
        if (max_rows <= 0 || channels <= 0)
            return;
        const size_t need = static_cast<size_t>(max_rows) * static_cast<size_t>(channels);
        if (verifier_raw_input_copy_.size() < need)
            verifier_raw_input_copy_.resize(need);
    }

    bool CPUShortConvolution::forwardWithStateSnapshotsInTeam(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        float *state_snapshots, int snapshot_stride_floats,
        int max_snapshot_rows,
        bool apply_silu)
    {
        if (!conv_state || !state_snapshots || seq_len <= 0 || channels <= 0 || kernel_size <= 0)
            return false;

        const int state_len = kernel_size - 1;
        const int state_floats = channels * state_len;
        if (state_len <= 0 || snapshot_stride_floats < state_floats || max_snapshot_rows <= 0)
            return false;

        const size_t total_elems = static_cast<size_t>(seq_len) * static_cast<size_t>(channels);
        const float *raw_input = input;
        if (input == output)
        {
            if (verifier_raw_input_copy_.size() < total_elems)
                return false;
            constexpr size_t kCopyBlk = 256u;
            const size_t n_blks = (total_elems + kCopyBlk - 1u) / kCopyBlk;
#pragma omp for schedule(static)
            for (size_t b = 0; b < n_blks; ++b)
            {
                const size_t off = b * kCopyBlk;
                const size_t len = std::min(kCopyBlk, total_elems - off);
                std::memcpy(verifier_raw_input_copy_.data() + off, input + off, len * sizeof(float));
            }
            raw_input = verifier_raw_input_copy_.data();
        }

        int channel_block_width = 1;
#if defined(__AVX512F__)
        if (activeISALevel() == ISALevel::AVX512)
            channel_block_width = 16;
        else
#endif
#if defined(__AVX2__)
        if (activeISALevel() == ISALevel::AVX2)
            channel_block_width = 8;
#endif

        const int n_blocks = (channels + channel_block_width - 1) / channel_block_width;
        constexpr int kMaxInlineStateLen = 16;
        if (state_len > kMaxInlineStateLen)
            return false;
#pragma omp for schedule(static)
        for (int block = 0; block < n_blocks; ++block)
        {
            const int c_start = block * channel_block_width;
            const int c_width = std::min(channel_block_width, channels - c_start);
            alignas(64) float sums[16];
            alignas(64) float local_state[16][kMaxInlineStateLen];
            for (int ci = 0; ci < c_width; ++ci)
            {
                const int c = c_start + ci;
                std::memcpy(local_state[ci],
                            conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len),
                            static_cast<size_t>(state_len) * sizeof(float));
            }

            for (int t = 0; t < seq_len; ++t)
            {
                const float *input_row = raw_input + static_cast<size_t>(t) * static_cast<size_t>(channels);
                for (int ci = 0; ci < c_width; ++ci)
                {
                    const int c = c_start + ci;
                    const float *w = weight + static_cast<size_t>(c) * static_cast<size_t>(kernel_size);
                    float sum = bias ? bias[c] : 0.0f;
                    for (int k = 0; k < state_len; ++k)
                        sum += local_state[ci][k] * w[k];
                    const float cur = input_row[c];
                    sum += cur * w[state_len];
                    for (int k = 0; k < state_len - 1; ++k)
                        local_state[ci][k] = local_state[ci][k + 1];
                    local_state[ci][state_len - 1] = cur;
                    sums[ci] = sum;
                }

                float *output_row = output + static_cast<size_t>(t) * static_cast<size_t>(channels) + c_start;
                shortconv_store_decode_block(sums, output_row, c_width, apply_silu);

                if (t < max_snapshot_rows)
                {
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int c = c_start + ci;
                        float *snapshot =
                            state_snapshots + static_cast<size_t>(t) * static_cast<size_t>(snapshot_stride_floats) +
                            static_cast<size_t>(c) * static_cast<size_t>(state_len);
                        std::memcpy(snapshot, local_state[ci], static_cast<size_t>(state_len) * sizeof(float));
                    }
                }
            }
        }
        return true;
    }

    bool CPUShortConvolution::forwardBatchedRequestsWithHostSeqLens(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int request_count, int request_seq_len,
        int channels, int kernel_size,
        const int *host_request_seq_lens,
        bool apply_silu)
    {
        if (!input || !weight || !output || !conv_state ||
            !host_request_seq_lens || seq_len <= 0 || request_count <= 0 ||
            request_seq_len <= 0 || channels <= 0 || kernel_size <= 1 ||
            request_seq_len > std::numeric_limits<int>::max() / request_count ||
            seq_len != request_count * request_seq_len)
        {
            return false;
        }

        const int state_len = kernel_size - 1;
        const size_t state_floats_wide =
            static_cast<size_t>(channels) * static_cast<size_t>(state_len);
        if (state_floats_wide == 0 ||
            state_floats_wide >
                static_cast<size_t>(std::numeric_limits<int>::max()) ||
            state_floats_wide >
                static_cast<size_t>(std::numeric_limits<int>::max()) /
                    static_cast<size_t>(request_count))
        {
            return false;
        }
        const int state_floats = static_cast<int>(state_floats_wide);
        const int total_state_floats = request_count * state_floats;
        if (!ensureRequestStateBank(request_count, state_floats, conv_state))
        {
            return false;
        }

        const bool capture_active =
            verifier_state_capture_ != nullptr &&
            verifier_state_capture_rows_ >= seq_len &&
            verifier_state_capture_size_ >= state_floats;
        float *effective_states = request_state_bank_.data();
        if (capture_active)
        {
            if (speculative_state_work_)
            {
                if (speculative_state_work_size_ < total_state_floats)
                    return false;
                effective_states = speculative_state_work_;
            }
            else
            {
                owned_speculative_state_work_.resize(
                    static_cast<size_t>(total_state_floats));
                effective_states = owned_speculative_state_work_.data();
            }
            std::memcpy(
                effective_states,
                request_state_bank_.data(),
                static_cast<size_t>(total_state_floats) * sizeof(float));
        }

        const float *raw_input = input;
        if (input == output)
        {
            const size_t input_floats =
                static_cast<size_t>(seq_len) * static_cast<size_t>(channels);
            request_input_copy_.resize(input_floats);
            std::memcpy(
                request_input_copy_.data(), input,
                input_floats * sizeof(float));
            raw_input = request_input_copy_.data();
        }

        int channel_block_width = 1;
#if defined(__AVX512F__)
        if (activeISALevel() == ISALevel::AVX512)
            channel_block_width = 16;
        else
#endif
#if defined(__AVX2__)
        if (activeISALevel() == ISALevel::AVX2)
            channel_block_width = 8;
#endif

        PerfStatsCollector::addCounter(
            "kernel",
            "cpu_shortconv_request_batched_grouped_calls",
            1.0,
            "prefill",
            "cpu",
            {{"request_count", std::to_string(request_count)},
             {"request_row_width", std::to_string(request_seq_len)},
             {"channels", std::to_string(channels)},
             {"execution_policy", "request_channel_block_grouped"}});

        const int blocks_per_request =
            ((channels - 1) / channel_block_width) + 1;
        if (blocks_per_request <= 0 ||
            blocks_per_request >
                std::numeric_limits<int>::max() / request_count)
        {
            return false;
        }
        auto grouped_requests = [&]()
        {
#pragma omp for schedule(static)
            for (int work = 0;
                 work < request_count * blocks_per_request;
                 ++work)
            {
                const int request = work / blocks_per_request;
                const int block = work % blocks_per_request;
                const int c_start = block * channel_block_width;
                const int c_width =
                    std::min(channel_block_width, channels - c_start);
                const int real_rows = std::clamp(
                    host_request_seq_lens[request], 0, request_seq_len);
                float *request_state =
                    effective_states +
                    static_cast<size_t>(request) * state_floats;
                alignas(64) float sums[16];

                for (int row = 0; row < real_rows; ++row)
                {
                    const int flat_row = request * request_seq_len + row;
                    const float *input_row =
                        raw_input + static_cast<size_t>(flat_row) * channels;
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int channel = c_start + ci;
                        sums[ci] = shortconv_decode_sum_and_update_channel(
                            input_row, weight, bias, request_state,
                            channel, kernel_size);
                    }
                    shortconv_store_decode_block(
                        sums,
                        output + static_cast<size_t>(flat_row) * channels + c_start,
                        c_width,
                        apply_silu);

                    if (capture_active)
                    {
                        for (int ci = 0; ci < c_width; ++ci)
                        {
                            const int channel = c_start + ci;
                            const float *source =
                                request_state + static_cast<size_t>(channel) * state_len;
                            float *destination =
                                verifier_state_capture_ +
                                static_cast<size_t>(flat_row) * verifier_state_capture_size_ +
                                static_cast<size_t>(channel) * state_len;
                            std::memcpy(
                                destination, source,
                                static_cast<size_t>(state_len) * sizeof(float));
                        }
                    }
                }

                for (int row = real_rows; row < request_seq_len; ++row)
                {
                    const int flat_row = request * request_seq_len + row;
                    std::memset(
                        output + static_cast<size_t>(flat_row) * channels + c_start,
                        0,
                        static_cast<size_t>(c_width) * sizeof(float));
                    if (capture_active)
                    {
                        for (int ci = 0; ci < c_width; ++ci)
                        {
                            const int channel = c_start + ci;
                            std::memset(
                                verifier_state_capture_ +
                                    static_cast<size_t>(flat_row) * verifier_state_capture_size_ +
                                    static_cast<size_t>(channel) * state_len,
                                0,
                                static_cast<size_t>(state_len) * sizeof(float));
                        }
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(grouped_requests);

        if (!capture_active)
        {
            std::memcpy(
                conv_state,
                request_state_bank_.data(),
                static_cast<size_t>(state_floats) * sizeof(float));
        }
        return true;
    }

    bool CPUShortConvolution::executePrefillPreservingInPlaceTail(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        const int state_len = kernel_size - 1;
        const bool in_place_with_state =
            input == output && conv_state && state_len > 0;
        std::vector<float> raw_tail;
        if (in_place_with_state)
        {
            raw_tail.resize(static_cast<size_t>(channels) * state_len);
            for (int c = 0; c < channels; ++c)
            {
                for (int s = 0; s < state_len; ++s)
                {
                    const int src_t = seq_len - state_len + s;
                    raw_tail[static_cast<size_t>(c) * state_len + s] =
                        (src_t >= 0) ? input[static_cast<size_t>(src_t) * channels + c]
                                     : conv_state[c * state_len + state_len + src_t];
                }
            }
        }

        const bool ok = executePrefill(input, weight, bias, output, conv_state,
                                       seq_len, channels, kernel_size, apply_silu);
        if (ok && in_place_with_state)
        {
            std::memcpy(conv_state,
                        raw_tail.data(),
                        raw_tail.size() * sizeof(float));
        }
        return ok;
    }

    bool CPUShortConvolution::restoreStateFromSnapshot(
        float *state, const float *state_snapshots,
        int snapshot_row, int snapshot_stride_floats,
        int state_floats, void *stream)
    {
        (void)stream;
        if (!state || !state_snapshots || snapshot_row < 0 ||
            snapshot_stride_floats < state_floats || state_floats < 0)
            return false;

        std::memcpy(state,
                    state_snapshots + static_cast<size_t>(snapshot_row) * snapshot_stride_floats,
                    static_cast<size_t>(state_floats) * sizeof(float));
        return true;
    }

#ifdef __AVX512F__
    // Fast SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x)) using AVX-512.
    // Uses range-reduced exp polynomial: exp(x) = 2^n * P(f) where n = round(x*log2e).
    static inline __m512 avx512_silu(__m512 vx)
    {
        const __m512 vone = _mm512_set1_ps(1.0f);
        const __m512 vlog2e = _mm512_set1_ps(1.4426950408889634f);
        const __m512 vln2 = _mm512_set1_ps(0.6931471805599453f);

        // Clamp -x to [-88, 88] to avoid overflow in exp
        __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), vx);
        neg_x = _mm512_max_ps(_mm512_set1_ps(-88.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), neg_x));

        // Range reduction: exp(-x) = 2^n * 2^f
        __m512 neg_x_scaled = _mm512_mul_ps(neg_x, vlog2e);
        __m512 vn = _mm512_roundscale_ps(neg_x_scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 vf = _mm512_sub_ps(neg_x_scaled, vn);

        // Polynomial approximation of 2^f for f in [-0.5, 0.5]
        __m512 vp = _mm512_fmadd_ps(_mm512_set1_ps(0.0013333558146428f), vf, _mm512_set1_ps(0.0096181291076285f));
        vp = _mm512_fmadd_ps(vp, vf, _mm512_set1_ps(0.0555041086648216f));
        vp = _mm512_fmadd_ps(vp, vf, _mm512_set1_ps(0.2402265069591007f));
        vp = _mm512_fmadd_ps(vp, vf, vln2);
        vp = _mm512_fmadd_ps(vp, vf, vone);

        // Reconstruct 2^n via integer exponent
        __m512i vi_n = _mm512_add_epi32(_mm512_cvtps_epi32(vn), _mm512_set1_epi32(127));
        __m512 v2n = _mm512_castsi512_ps(_mm512_slli_epi32(vi_n, 23));
        __m512 vexp = _mm512_mul_ps(vp, v2n);

        // SiLU = x * sigmoid(x) = x / (1 + exp(-x))
        __m512 vsig = _mm512_div_ps(vone, _mm512_add_ps(vone, vexp));
        return _mm512_mul_ps(vx, vsig);
    }
#endif

    // ========================================================================
    // Named ISA implementations: executePrefill
    // ========================================================================

    static void shortconv_prefill_scalar(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        const int state_len = kernel_size - 1;

        auto do_work = [&]()
        {
#pragma omp for schedule(static)
            for (int c = 0; c < channels; ++c)
            {
                const float *w = weight + c * kernel_size;
                const float b = bias ? bias[c] : 0.0f;

                for (int t = seq_len - 1; t >= 0; --t)
                {
                    float sum = b;
                    for (int k = 0; k < kernel_size; ++k)
                    {
                        const int input_t = t - state_len + k;
                        // Explicit FMA in increasing tap order, as in the SIMD leaves.
                        if (input_t >= 0)
                            sum = std::fma(w[k], input[input_t * channels + c], sum);
                        else if (conv_state)
                            sum = std::fma(w[k], conv_state[c * state_len + state_len + input_t], sum);
                    }
                    if (apply_silu)
                    {
                        const float sig = 1.0f / (1.0f + std::exp(-sum));
                        output[t * channels + c] = sum * sig;
                    }
                    else
                    {
                        output[t * channels + c] = sum;
                    }
                }

                if (conv_state)
                {
                    float *state = conv_state + c * state_len;
                    for (int s = 0; s < state_len; ++s)
                    {
                        const int src_t = seq_len - state_len + s;
                        state[s] = (src_t >= 0) ? input[src_t * channels + c]
                                                 : state[state_len + src_t];
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }

#if defined(__AVX2__)
    static void shortconv_prefill_avx2(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        const int state_len = kernel_size - 1;

        std::vector<float> wt(static_cast<size_t>(kernel_size) * channels);
        for (int k = 0; k < kernel_size; ++k)
            for (int c = 0; c < channels; ++c)
                wt[k * channels + c] = weight[c * kernel_size + k];

        auto do_work = [&]()
        {
            const int n_blocks = (channels + 7) / 8;

#pragma omp for schedule(static)
            for (int blk = 0; blk < n_blocks; ++blk)
            {
                const int c_start = blk * 8;
                const int c_width = (c_start + 8 <= channels) ? 8 : (channels - c_start);

                if (c_width == 8)
                {
                    __m256 vbias = bias
                                       ? _mm256_loadu_ps(bias + c_start)
                                       : _mm256_setzero_ps();

                    __m256 vw[8];
                    for (int k = 0; k < kernel_size && k < 8; ++k)
                        vw[k] = _mm256_loadu_ps(&wt[k * channels + c_start]);

                    for (int t = seq_len - 1; t >= 0; --t)
                    {
                        __m256 vsum = vbias;

                        for (int k = 0; k < kernel_size; ++k)
                        {
                            const int input_t = t - state_len + k;
                            if (input_t >= 0)
                            {
                                __m256 vin = _mm256_loadu_ps(&input[input_t * channels + c_start]);
                                vsum = _mm256_fmadd_ps(vw[k], vin, vsum);
                            }
                            else if (conv_state)
                            {
                                alignas(32) float hist[8];
                                const int state_idx = state_len + input_t;
                                for (int lane = 0; lane < 8; ++lane)
                                    hist[lane] = conv_state[(c_start + lane) * state_len + state_idx];
                                __m256 vh = _mm256_load_ps(hist);
                                vsum = _mm256_fmadd_ps(vw[k], vh, vsum);
                            }
                        }

                        if (apply_silu)
                            vsum = avx2::fast_silu(vsum);

                        _mm256_storeu_ps(&output[t * channels + c_start], vsum);
                    }

                    if (conv_state)
                    {
                        for (int ci = 0; ci < c_width; ++ci)
                        {
                            const int c = c_start + ci;
                            float *state = conv_state + c * state_len;
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                state[s] = (src_t >= 0) ? input[src_t * channels + c]
                                                         : state[state_len + src_t];
                            }
                        }
                    }
                }
                else
                {
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int c = c_start + ci;
                        const float b = bias ? bias[c] : 0.0f;

                        for (int t = seq_len - 1; t >= 0; --t)
                        {
                            float sum = b;
                            for (int k = 0; k < kernel_size; ++k)
                            {
                                const int input_t = t - state_len + k;
                                if (input_t >= 0)
                                    sum += wt[k * channels + c] * input[input_t * channels + c];
                                else if (conv_state)
                                    sum += wt[k * channels + c] * conv_state[c * state_len + state_len + input_t];
                            }
                            if (apply_silu)
                            {
                                const float sig = 1.0f / (1.0f + std::exp(-sum));
                                output[t * channels + c] = sum * sig;
                            }
                            else
                            {
                                output[t * channels + c] = sum;
                            }
                        }

                        if (conv_state)
                        {
                            float *state = conv_state + c * state_len;
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                state[s] = (src_t >= 0) ? input[src_t * channels + c]
                                                         : state[state_len + src_t];
                            }
                        }
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }
#endif

#if defined(__AVX512F__)
    static void shortconv_prefill_avx512(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        const int state_len = kernel_size - 1;

        // Fast contiguous row-major path when output does not alias input (standard prefill):
        // Eliminates 16 KiB power-of-two L1d set-conflict thrashing and single-threaded weight
        // transpose by parallelizing across (t, c) with contiguous 16-wide channel sweeps and
        // preserving exact increasing-tap FMA order (k = 0..kernel_size-1) + exact avx512_silu.
        if (input != output && kernel_size <= 8 && (channels % 16) == 0 && seq_len >= 4)
        {
            // Small k-major weight view (<= 8 * channels floats = 128 KiB for C=4096)
            // filled in parallel by the active OpenMP team (zero single-threaded bottleneck).
            thread_local std::vector<float> wt_buf;
            const size_t wt_needed = static_cast<size_t>(kernel_size) * static_cast<size_t>(channels);
            if (wt_buf.size() < wt_needed)
                wt_buf.resize(wt_needed);
            float *const wt = wt_buf.data();

            auto do_contiguous = [&]()
            {
#pragma omp for schedule(static)
                for (int c = 0; c < channels; ++c)
                {
                    const float *w_src = weight + static_cast<size_t>(c) * static_cast<size_t>(kernel_size);
                    for (int k = 0; k < kernel_size; ++k)
                        wt[static_cast<size_t>(k) * static_cast<size_t>(channels) + static_cast<size_t>(c)] = w_src[k];
                }

                // Parallelize across rows with contiguous inner channel loop so every worker
                // streams consecutive cache lines with full L1/L2 hardware prefetching.
#pragma omp for schedule(static)
                for (int t = 0; t < seq_len; ++t)
                {
                    float *const out_row = output + static_cast<size_t>(t) * static_cast<size_t>(channels);
                    const bool all_in_bounds = (t >= state_len);
                    if (all_in_bounds)
                    {
                        const float *in_taps[8];
                        for (int k = 0; k < kernel_size; ++k)
                            in_taps[k] = input + static_cast<size_t>(t - state_len + k) * static_cast<size_t>(channels);
                        for (int c = 0; c < channels; c += 16)
                        {
                            __m512 vsum = bias ? _mm512_loadu_ps(bias + c) : _mm512_setzero_ps();
                            for (int k = 0; k < kernel_size; ++k)
                            {
                                const __m512 vw = _mm512_loadu_ps(wt + static_cast<size_t>(k) * static_cast<size_t>(channels) + c);
                                const __m512 vin = _mm512_loadu_ps(in_taps[k] + c);
                                vsum = _mm512_fmadd_ps(vw, vin, vsum);
                            }
                            if (apply_silu)
                                vsum = avx512_silu(vsum);
                            _mm512_storeu_ps(out_row + c, vsum);
                        }
                    }
                    else
                    {
                        for (int c = 0; c < channels; c += 16)
                        {
                            __m512 vsum = bias ? _mm512_loadu_ps(bias + c) : _mm512_setzero_ps();
                            for (int k = 0; k < kernel_size; ++k)
                            {
                                const int input_t = t - state_len + k;
                                const __m512 vw = _mm512_loadu_ps(wt + static_cast<size_t>(k) * static_cast<size_t>(channels) + c);
                                if (input_t >= 0)
                                {
                                    const __m512 vin = _mm512_loadu_ps(input + static_cast<size_t>(input_t) * static_cast<size_t>(channels) + c);
                                    vsum = _mm512_fmadd_ps(vw, vin, vsum);
                                }
                                else if (conv_state)
                                {
                                    alignas(64) float hist[16];
                                    const int state_idx = state_len + input_t;
                                    for (int lane = 0; lane < 16; ++lane)
                                        hist[lane] = conv_state[(c + lane) * state_len + state_idx];
                                    vsum = _mm512_fmadd_ps(vw, _mm512_load_ps(hist), vsum);
                                }
                            }
                            if (apply_silu)
                                vsum = avx512_silu(vsum);
                            _mm512_storeu_ps(out_row + c, vsum);
                        }
                    }
                }

                if (conv_state)
                {
#pragma omp for schedule(static)
                    for (int c = 0; c < channels; ++c)
                    {
                        float *state = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                        for (int s = 0; s < state_len; ++s)
                        {
                            const int src_t = seq_len - state_len + s;
                            state[s] = (src_t >= 0)
                                ? input[static_cast<size_t>(src_t) * static_cast<size_t>(channels) + static_cast<size_t>(c)]
                                : state[state_len + src_t];
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(do_contiguous);
            return;
        }

        std::vector<float> wt(static_cast<size_t>(kernel_size) * channels);
        for (int k = 0; k < kernel_size; ++k)
            for (int c = 0; c < channels; ++c)
                wt[k * channels + c] = weight[c * kernel_size + k];

        auto do_work = [&]()
        {
            const int n_blocks = (channels + 15) / 16;

#pragma omp for schedule(static)
            for (int blk = 0; blk < n_blocks; ++blk)
            {
                const int c_start = blk * 16;
                const int c_width = (c_start + 16 <= channels) ? 16 : (channels - c_start);

                if (c_width == 16)
                {
                    __m512 vbias = bias
                                       ? _mm512_loadu_ps(bias + c_start)
                                       : _mm512_setzero_ps();

                    __m512 vw[8];
                    for (int k = 0; k < kernel_size && k < 8; ++k)
                        vw[k] = _mm512_loadu_ps(&wt[k * channels + c_start]);

                    for (int t = seq_len - 1; t >= 0; --t)
                    {
                        __m512 vsum = vbias;

                        for (int k = 0; k < kernel_size; ++k)
                        {
                            const int input_t = t - state_len + k;
                            if (input_t >= 0)
                            {
                                __m512 vin = _mm512_loadu_ps(&input[input_t * channels + c_start]);
                                vsum = _mm512_fmadd_ps(vw[k], vin, vsum);
                            }
                            else if (conv_state)
                            {
                                alignas(64) float hist[16];
                                const int state_idx = state_len + input_t;
                                for (int lane = 0; lane < 16; ++lane)
                                    hist[lane] = conv_state[(c_start + lane) * state_len + state_idx];
                                __m512 vh = _mm512_load_ps(hist);
                                vsum = _mm512_fmadd_ps(vw[k], vh, vsum);
                            }
                        }

                        if (apply_silu)
                            vsum = avx512_silu(vsum);

                        _mm512_storeu_ps(&output[t * channels + c_start], vsum);
                    }

                    if (conv_state)
                    {
                        for (int ci = 0; ci < c_width; ++ci)
                        {
                            const int c = c_start + ci;
                            float *state = conv_state + c * state_len;
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                state[s] = (src_t >= 0) ? input[src_t * channels + c]
                                                         : state[state_len + src_t];
                            }
                        }
                    }
                }
                else
                {
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int c = c_start + ci;
                        const float b = bias ? bias[c] : 0.0f;

                        for (int t = seq_len - 1; t >= 0; --t)
                        {
                            float sum = b;
                            for (int k = 0; k < kernel_size; ++k)
                            {
                                const int input_t = t - state_len + k;
                                if (input_t >= 0)
                                    sum += wt[k * channels + c] * input[input_t * channels + c];
                                else if (conv_state)
                                    sum += wt[k * channels + c] * conv_state[c * state_len + state_len + input_t];
                            }
                            if (apply_silu)
                            {
                                const float sig = 1.0f / (1.0f + std::exp(-sum));
                                output[t * channels + c] = sum * sig;
                            }
                            else
                            {
                                output[t * channels + c] = sum;
                            }
                        }

                        if (conv_state)
                        {
                            float *state = conv_state + c * state_len;
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                state[s] = (src_t >= 0) ? input[src_t * channels + c]
                                                         : state[state_len + src_t];
                            }
                        }
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }
#endif

#if LLAMINAR_COMPILED_WITH_NEON
    /** @brief Native four-lane causal short-conv prefill program.
     * @param input Original prompt rows [seq_len, channels]; @param weight [channels, kernel_size].
     * @param bias Optional per-channel augmentation; @param output Original [seq_len, channels].
     * @param conv_state Optional tail history [channels, kernel_size-1]; @param seq_len Prompt length.
     * @param channels Per-row depth; @param kernel_size Causal window; @param apply_silu Whether to activate.
     * @details Lane-for-lane replication of the AVX2 prefill program: weights are
     * pre-transposed to k-major (wt[k*channels+c]) and each accumulated output is
     * an FMA in increasing k order (vfmaq_f32, same operand order as _mm256_fmadd_ps).
     * Boundary history gathers the same channel-strided state values; complete
     * four-lane blocks use the shared CPU polynomial SiLU (NEONHelpers fast_silu),
     * while partial channel tails retain the scalar tail program exactly as AVX2.
     * Every lane is independent of t and workshare ownership.
     */
    static void shortconv_prefill_neon(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        const int state_len = kernel_size - 1;

        std::vector<float> wt(static_cast<size_t>(kernel_size) * channels);
        for (int k = 0; k < kernel_size; ++k)
            for (int c = 0; c < channels; ++c)
                wt[k * channels + c] = weight[c * kernel_size + k];

        auto do_work = [&]()
        {
            const int n_blocks = (channels + 3) / 4;

#pragma omp for schedule(static)
            for (int blk = 0; blk < n_blocks; ++blk)
            {
                const int c_start = blk * 4;
                const int c_width = (c_start + 4 <= channels) ? 4 : (channels - c_start);

                if (c_width == 4)
                {
                    const float32x4_t vbias = bias
                                                  ? vld1q_f32(bias + c_start)
                                                  : vdupq_n_f32(0.0f);

                    float32x4_t vw[8];
                    for (int k = 0; k < kernel_size && k < 8; ++k)
                        vw[k] = vld1q_f32(&wt[k * channels + c_start]);

                    for (int t = seq_len - 1; t >= 0; --t)
                    {
                        float32x4_t vsum = vbias;

                        for (int k = 0; k < kernel_size; ++k)
                        {
                            const int input_t = t - state_len + k;
                            if (input_t >= 0)
                            {
                                const float32x4_t vin = vld1q_f32(&input[input_t * channels + c_start]);
                                vsum = vfmaq_f32(vsum, vw[k], vin);
                            }
                            else if (conv_state)
                            {
                                alignas(16) float hist[4];
                                const int state_idx = state_len + input_t;
                                for (int lane = 0; lane < 4; ++lane)
                                    hist[lane] = conv_state[(c_start + lane) * state_len + state_idx];
                                const float32x4_t vh = vld1q_f32(hist);
                                vsum = vfmaq_f32(vsum, vw[k], vh);
                            }
                        }

                        if (apply_silu)
                            vsum = llaminar2::neon::fast_silu(vsum);

                        vst1q_f32(&output[t * channels + c_start], vsum);
                    }

                    if (conv_state)
                    {
                        for (int ci = 0; ci < c_width; ++ci)
                        {
                            const int c = c_start + ci;
                            float *state = conv_state + c * state_len;
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                state[s] = (src_t >= 0) ? input[src_t * channels + c]
                                                         : state[state_len + src_t];
                            }
                        }
                    }
                }
                else
                {
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int c = c_start + ci;
                        const float b = bias ? bias[c] : 0.0f;

                        for (int t = seq_len - 1; t >= 0; --t)
                        {
                            float sum = b;
                            for (int k = 0; k < kernel_size; ++k)
                            {
                                const int input_t = t - state_len + k;
                                if (input_t >= 0)
                                    sum += wt[k * channels + c] * input[input_t * channels + c];
                                else if (conv_state)
                                    sum += wt[k * channels + c] * conv_state[c * state_len + state_len + input_t];
                            }
                            if (apply_silu)
                            {
                                const float sig = 1.0f / (1.0f + std::exp(-sum));
                                output[t * channels + c] = sum * sig;
                            }
                            else
                            {
                                output[t * channels + c] = sum;
                            }
                        }

                        if (conv_state)
                        {
                            float *state = conv_state + c * state_len;
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                state[s] = (src_t >= 0) ? input[src_t * channels + c]
                                                         : state[state_len + src_t];
                            }
                        }
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }
#endif

// Stubs for when ISA is unavailable at compile time
#if !defined(__AVX2__)
    static void shortconv_prefill_avx2(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        shortconv_prefill_scalar(input, weight, bias, output, conv_state, seq_len, channels, kernel_size, apply_silu);
    }
#endif
#if !defined(__AVX512F__)
    static void shortconv_prefill_avx512(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        shortconv_prefill_avx2(input, weight, bias, output, conv_state, seq_len, channels, kernel_size, apply_silu);
    }
#endif

    bool CPUShortConvolution::executePrefill(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        // The SIMD prefill leaves retain at most eight per-tap weight
        // vectors; a larger causal window would read unwritten registers.
        if (kernel_size < 1 || kernel_size > kMaxSIMDPrefillKernelSize)
            return false;
        ISA_DISPATCH_VOID(shortconv_prefill, input, weight, bias, output, conv_state, seq_len, channels, kernel_size, apply_silu);
        return true;
    }

    // ========================================================================
    // Named ISA implementations: executeDecode
    // ========================================================================

    static void shortconv_decode_scalar(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int channels, int kernel_size,
        bool apply_silu)
    {
        auto do_work = [&]()
        {
#pragma omp for schedule(static)
            for (int c = 0; c < channels; ++c)
            {
                const float sum = shortconv_decode_sum_and_update_channel(
                    input, weight, bias, conv_state, c, kernel_size);
                shortconv_store_decode_block(&sum, output + c, 1, apply_silu);
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }

#if defined(__AVX2__)
    static void shortconv_decode_avx2(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int channels, int kernel_size,
        bool apply_silu)
    {
        auto do_work = [&]()
        {
            const int n_blocks = (channels + 7) / 8;

#pragma omp for schedule(static)
            for (int blk = 0; blk < n_blocks; ++blk)
            {
                const int c_start = blk * 8;
                const int c_end = (c_start + 8 <= channels) ? c_start + 8 : channels;
                const int c_width = c_end - c_start;

                alignas(32) float sums[8];
                for (int ci = 0; ci < c_width; ++ci)
                {
                    const int c = c_start + ci;
                    sums[ci] = shortconv_decode_sum_and_update_channel(
                        input, weight, bias, conv_state, c, kernel_size);
                }

                shortconv_store_decode_block(
                    sums, output + c_start, c_width, apply_silu);
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }
#endif

#if defined(__AVX512F__)
    static void shortconv_decode_avx512(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int channels, int kernel_size,
        bool apply_silu)
    {
        auto do_work = [&]()
        {
            const int n_blocks = (channels + 15) / 16;

#pragma omp for schedule(static)
            for (int blk = 0; blk < n_blocks; ++blk)
            {
                const int c_start = blk * 16;
                const int c_end = (c_start + 16 <= channels) ? c_start + 16 : channels;
                const int c_width = c_end - c_start;

                alignas(64) float sums[16];
                for (int ci = 0; ci < c_width; ++ci)
                {
                    const int c = c_start + ci;
                    sums[ci] = shortconv_decode_sum_and_update_channel(
                        input, weight, bias, conv_state, c, kernel_size);
                }

                shortconv_store_decode_block(
                    sums, output + c_start, c_width, apply_silu);
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }
#endif

#if LLAMINAR_COMPILED_WITH_NEON
    /** @brief Native four-lane causal short-conv decode serving program.
     * @param input Original one-token row [channels]; @param weight [channels, kernel_size].
     * @param bias Optional per-channel augmentation; @param output One-token result [channels].
     * @param conv_state Required history [channels, kernel_size-1]; @param channels Depth.
     * @param kernel_size Causal window; @param apply_silu Whether to activate.
     * @details Mirrors the AVX2 decode serving structure exactly: each channel
     * run uses the shared scalar sum/state-update program (identical to AVX2's
     * per-channel sums), four channels are gathered per block, and the existing
     * block store applies the same SIMD SiLU policy for full blocks and the
     * scalar SiLU for partial tails. Per-channel arithmetic is independent of
     * the block width, so every lane matches the AVX2 per-element bytes.
     */
    static void shortconv_decode_neon(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int channels, int kernel_size,
        bool apply_silu)
    {
        auto do_work = [&]()
        {
            const int n_blocks = (channels + 3) / 4;

#pragma omp for schedule(static)
            for (int blk = 0; blk < n_blocks; ++blk)
            {
                const int c_start = blk * 4;
                const int c_end = (c_start + 4 <= channels) ? c_start + 4 : channels;
                const int c_width = c_end - c_start;

                alignas(16) float sums[4];
                for (int ci = 0; ci < c_width; ++ci)
                {
                    const int c = c_start + ci;
                    sums[ci] = shortconv_decode_sum_and_update_channel(
                        input, weight, bias, conv_state, c, kernel_size);
                }

                shortconv_store_decode_block(
                    sums, output + c_start, c_width, apply_silu);
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }
#endif

// Stubs for when ISA is unavailable at compile time
#if !defined(__AVX2__)
    static void shortconv_decode_avx2(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int channels, int kernel_size,
        bool apply_silu)
    {
        shortconv_decode_scalar(input, weight, bias, output, conv_state, channels, kernel_size, apply_silu);
    }
#endif
#if !defined(__AVX512F__)
    static void shortconv_decode_avx512(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int channels, int kernel_size,
        bool apply_silu)
    {
        shortconv_decode_avx2(input, weight, bias, output, conv_state, channels, kernel_size, apply_silu);
    }
#endif

    bool CPUShortConvolution::executeDecode(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int channels, int kernel_size,
        bool apply_silu)
    {
        if (!conv_state)
            return false;

        ISA_DISPATCH_VOID(shortconv_decode, input, weight, bias, output, conv_state, channels, kernel_size, apply_silu);
        return true;
    }

    void CPUShortConvolution::executeDecodeRange(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int c_begin, int c_end, int kernel_size,
        bool apply_silu) noexcept
    {
        if (!conv_state || c_begin >= c_end)
            return;
        const ISALevel isa = activeISALevel();
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            for (int c_start = c_begin; c_start < c_end; c_start += 16)
            {
                const int c_width = std::min(16, c_end - c_start);
                alignas(64) float sums[16];
                for (int ci = 0; ci < c_width; ++ci)
                    sums[ci] = shortconv_decode_sum_and_update_channel(
                        input, weight, bias, conv_state, c_start + ci, kernel_size);
                shortconv_store_decode_block(sums, output + c_start, c_width, apply_silu);
            }
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            for (int c_start = c_begin; c_start < c_end; c_start += 8)
            {
                const int c_width = std::min(8, c_end - c_start);
                alignas(32) float sums[8];
                for (int ci = 0; ci < c_width; ++ci)
                    sums[ci] = shortconv_decode_sum_and_update_channel(
                        input, weight, bias, conv_state, c_start + ci, kernel_size);
                shortconv_store_decode_block(sums, output + c_start, c_width, apply_silu);
            }
            return;
        }
#endif
        (void)isa;
        for (int c = c_begin; c < c_end; ++c)
        {
            const float sum = shortconv_decode_sum_and_update_channel(
                input, weight, bias, conv_state, c, kernel_size);
            output[c] = apply_silu ? (sum / (1.0f + std::exp(-sum))) : sum;
        }
    }

} // namespace llaminar2
