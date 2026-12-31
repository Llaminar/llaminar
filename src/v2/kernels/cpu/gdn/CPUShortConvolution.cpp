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
#include "../CPURetainedTeamBarrier.h"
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
#pragma omp for schedule(static) nowait
            for (size_t b = 0; b < n_blks; ++b)
            {
                const size_t off = b * kCopyBlk;
                const size_t len = std::min(kCopyBlk, total_elems - off);
                std::memcpy(verifier_raw_input_copy_.data() + off, input + off, len * sizeof(float));
            }
            cpu::retainedTeamBarrier();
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
#pragma omp for schedule(static) nowait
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
        cpu::retainedTeamBarrier();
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
        // Not a member: every thread of a calling team runs this function.
        HostRequestRows request_rows;
        if (!input || !weight || !output || !conv_state ||
            !host_request_seq_lens || seq_len <= 0 || request_count <= 0 ||
            channels <= 0 || kernel_size <= 1 ||
            !request_rows.assign(seq_len, request_seq_len, {host_request_seq_lens, static_cast<std::size_t>(request_count)}))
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
        const bool capture_active =
            verifier_state_capture_ != nullptr &&
            verifier_state_capture_rows_ >= seq_len &&
            verifier_state_capture_size_ >= state_floats;
        // Serving rows: each request advances its own persistent slot state in
        // place, or a copy of it while the states after its rows are kept.
        // There is no request bank and no request-zero mirror.
        const std::vector<float *> *row_states = serving_row_states_;
        if (row_states)
        {
            if (static_cast<int>(row_states->size()) != request_count)
                return false;
            for (float *slot_state : *row_states)
                if (!slot_state)
                    return false;
        }
        else if (!ensureRequestStateBank(request_count, state_floats, conv_state))
        {
            return false;
        }
        float *effective_states = row_states ? nullptr : request_state_bank_.data();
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
            for (int request = 0; request < request_count; ++request)
                std::memcpy(
                    effective_states + static_cast<size_t>(request) * state_floats,
                    row_states ? (*row_states)[static_cast<size_t>(request)]
                               : request_state_bank_.data() + static_cast<size_t>(request) * state_floats,
                    state_floats_wide * sizeof(float));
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
             {"request_row_width", std::to_string(request_rows.width())},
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
                const int real_rows = request_rows.live(request), first_row = request_rows.first(request);
                float *request_state =
                    effective_states ? effective_states + static_cast<size_t>(request) * state_floats
                                     : (*row_states)[static_cast<size_t>(request)];
                alignas(64) float sums[16];

                for (int row = 0; row < real_rows; ++row)
                {
                    const int flat_row = first_row + row;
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

                for (int row = real_rows; row < request_rows.extent(request); ++row)
                {
                    const int flat_row = first_row + row;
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

        if (!capture_active && !row_states)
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
        // Every shortconv_prefill_* leaf captures the pre-conv raw tail before
        // overwriting any in-place output element, so no extra host tail copy
        // or OMP_SINGLE synchronization round-trip is required.
        return executePrefill(input, weight, bias, output, conv_state,
                              seq_len, channels, kernel_size, apply_silu);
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
                const float *w = weight + static_cast<size_t>(c) * kernel_size;
                const float b = bias ? bias[c] : 0.0f;

                float new_state[7];
                if (conv_state && state_len > 0)
                {
                    const float *old_s = conv_state + static_cast<size_t>(c) * state_len;
                    for (int s = 0; s < state_len; ++s)
                    {
                        const int src_t = seq_len - state_len + s;
                        new_state[s] = (src_t >= 0) ? input[static_cast<size_t>(src_t) * channels + c]
                                                    : old_s[state_len + src_t];
                    }
                }

                for (int t = seq_len - 1; t >= 0; --t)
                {
                    float sum = b;
                    for (int k = 0; k < kernel_size; ++k)
                    {
                        const int input_t = t - state_len + k;
                        // Explicit FMA in increasing tap order, as in the SIMD leaves.
                        if (input_t >= 0)
                            sum = std::fma(w[k], input[static_cast<size_t>(input_t) * channels + c], sum);
                        else if (conv_state)
                            sum = std::fma(w[k], conv_state[static_cast<size_t>(c) * state_len + state_len + input_t], sum);
                    }
                    if (apply_silu)
                    {
                        const float sig = 1.0f / (1.0f + std::exp(-sum));
                        output[static_cast<size_t>(t) * channels + c] = sum * sig;
                    }
                    else
                    {
                        output[static_cast<size_t>(t) * channels + c] = sum;
                    }
                }

                if (conv_state && state_len > 0)
                {
                    float *state = conv_state + static_cast<size_t>(c) * state_len;
                    std::memcpy(state, new_state, static_cast<size_t>(state_len) * sizeof(float));
                }
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }

#if defined(__AVX2__)
    // Register-only 8x4 transpose of weight[c..c+7][0..3] into four tap-major YMM registers.
    static inline void load_weight_8x4_avx2(const float *weight, int c_start, __m256 vw[4]) noexcept
    {
        const float *wbase = weight + static_cast<size_t>(c_start) * 4u;
        const __m256 p0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(wbase + 0)),  _mm_loadu_ps(wbase + 16), 1);
        const __m256 p1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(wbase + 4)),  _mm_loadu_ps(wbase + 20), 1);
        const __m256 p2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(wbase + 8)),  _mm_loadu_ps(wbase + 24), 1);
        const __m256 p3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(wbase + 12)), _mm_loadu_ps(wbase + 28), 1);

        const __m256 t0 = _mm256_unpacklo_ps(p0, p1);
        const __m256 t1 = _mm256_unpackhi_ps(p0, p1);
        const __m256 t2 = _mm256_unpacklo_ps(p2, p3);
        const __m256 t3 = _mm256_unpackhi_ps(p2, p3);

        vw[0] = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
        vw[1] = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
        vw[2] = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
        vw[3] = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    }

    static inline void load_weight_8xK_avx2(
        const float *weight, int c_start, int kernel_size, __m256 vw[8]) noexcept
    {
        if (kernel_size == 4)
        {
            load_weight_8x4_avx2(weight, c_start, vw);
            return;
        }
        alignas(32) float tmp[8][8];
        for (int lane = 0; lane < 8; ++lane)
        {
            const float *ws = weight + static_cast<size_t>(c_start + lane) * static_cast<size_t>(kernel_size);
            for (int k = 0; k < kernel_size; ++k)
                tmp[k][lane] = ws[k];
        }
        for (int k = 0; k < kernel_size; ++k)
            vw[k] = _mm256_load_ps(tmp[k]);
    }

    static inline __m256 load_input_or_hist_8_avx2(
        const float *input, const float *conv_state,
        int input_t, int c_start, int channels, int state_len) noexcept
    {
        if (input_t >= 0)
            return _mm256_loadu_ps(input + static_cast<size_t>(input_t) * static_cast<size_t>(channels) + c_start);
        if (conv_state)
        {
            alignas(32) float hist[8];
            const int state_idx = state_len + input_t;
            for (int lane = 0; lane < 8; ++lane)
                hist[lane] = conv_state[static_cast<size_t>(c_start + lane) * static_cast<size_t>(state_len) + state_idx];
            return _mm256_load_ps(hist);
        }
        return _mm256_setzero_ps();
    }

    static void shortconv_prefill_avx2(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        const int state_len = kernel_size - 1;
        const size_t ch = static_cast<size_t>(channels);

        // Zero-allocation, L1d-channel-strip-tiled 4-row-unrolled AVX2 prefill:
        //  - For k=4 steady-state rows, tiles channels in 128-wide L1d strips (wt[4][128] = 2 KiB)
        //    so weights are transposed once per strip instead of every 4 tokens, and sliding
        //    7 input rows across consecutive t+=4 steps stay 100% L1d-resident.
        //  - Falls back to channel-stripe parallelism when seq_len < nt so short verifier
        //    batches saturate all cores.
        if (input != output && kernel_size <= 8 && (channels % 8) == 0 && seq_len >= 1)
        {
            auto do_sliding = [&]()
            {
                const int nt = std::max(1, omp_get_num_threads());
                const int tid = omp_get_thread_num();

                if (seq_len >= nt)
                {
                    const int t_begin = (tid * seq_len) / nt;
                    const int t_end = ((tid + 1) * seq_len) / nt;

                    int t = t_begin;
                    if (kernel_size == 4)
                    {
                        for (; t < t_end && t < 3; ++t)
                        {
                            float *out_row = output + static_cast<size_t>(t) * ch;
                            for (int c = 0; c < channels; c += 8)
                            {
                                __m256 vw[4];
                                load_weight_8x4_avx2(weight, c, vw);
                                __m256 s = bias ? _mm256_loadu_ps(bias + c) : _mm256_setzero_ps();
                                for (int k = 0; k < 4; ++k)
                                    s = _mm256_fmadd_ps(vw[k], load_input_or_hist_8_avx2(input, conv_state, t - 3 + k, c, channels, 3), s);
                                if (apply_silu) s = avx2::fast_silu(s);
                                _mm256_storeu_ps(out_row + c, s);
                            }
                        }
                        const int t_vec_begin = t;
                        const int t_vec_end = t_vec_begin + ((t_end - t_vec_begin) & ~1);
                        if (t_vec_end > t_vec_begin)
                        {
                            // Tile time in 16-row blocks (<= 35 4KiB pages < 64 L1 dTLB) with a
                            // register-sliding 3-row history window (1.0x input load, zero YMM spills).
                            constexpr int kStripT = 16;
                            for (int t0 = t_vec_begin; t0 < t_vec_end; t0 += kStripT)
                            {
                                const int t1 = std::min(t0 + kStripT, t_vec_end);
                                for (int c = 0; c < channels; c += 8)
                                {
                                    __m256 vw[4];
                                    load_weight_8x4_avx2(weight, c, vw);
                                    const __m256 w0 = vw[0];
                                    const __m256 w1 = vw[1];
                                    const __m256 w2 = vw[2];
                                    const __m256 w3 = vw[3];
                                    const __m256 vb = bias ? _mm256_loadu_ps(bias + c) : _mm256_setzero_ps();
                                    __m256 x0 = _mm256_loadu_ps(input + static_cast<size_t>(t0 - 3) * ch + c);
                                    __m256 x1 = _mm256_loadu_ps(input + static_cast<size_t>(t0 - 2) * ch + c);
                                    __m256 x2 = _mm256_loadu_ps(input + static_cast<size_t>(t0 - 1) * ch + c);
                                    for (int tt = t0; tt < t1; tt += 2)
                                    {
                                        const __m256 x3 = _mm256_loadu_ps(input + static_cast<size_t>(tt) * ch + c);
                                        const __m256 x4 = _mm256_loadu_ps(input + static_cast<size_t>(tt + 1) * ch + c);
                                        __m256 s0 = _mm256_fmadd_ps(w0, x0, vb);
                                        __m256 s1 = _mm256_fmadd_ps(w0, x1, vb);
                                        s0 = _mm256_fmadd_ps(w1, x1, s0);
                                        s1 = _mm256_fmadd_ps(w1, x2, s1);
                                        s0 = _mm256_fmadd_ps(w2, x2, s0);
                                        s1 = _mm256_fmadd_ps(w2, x3, s1);
                                        s0 = _mm256_fmadd_ps(w3, x3, s0);
                                        s1 = _mm256_fmadd_ps(w3, x4, s1);
                                        if (apply_silu)
                                        {
                                            s0 = avx2::fast_silu(s0);
                                            s1 = avx2::fast_silu(s1);
                                        }
                                        _mm256_storeu_ps(output + static_cast<size_t>(tt) * ch + c, s0);
                                        _mm256_storeu_ps(output + static_cast<size_t>(tt + 1) * ch + c, s1);
                                        x0 = x2;
                                        x1 = x3;
                                        x2 = x4;
                                    }
                                }
                            }
                            t = t_vec_end;
                        }
                    }
                    for (; t < t_end; ++t)
                    {
                        float *out_row = output + static_cast<size_t>(t) * ch;
                        const bool in_bounds = (t >= state_len);
                        for (int c = 0; c < channels; c += 8)
                        {
                            __m256 vw[8];
                            load_weight_8xK_avx2(weight, c, kernel_size, vw);
                            __m256 s = bias ? _mm256_loadu_ps(bias + c) : _mm256_setzero_ps();
                            if (in_bounds)
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                    s = _mm256_fmadd_ps(vw[k], _mm256_loadu_ps(input + static_cast<size_t>(t - state_len + k) * ch + c), s);
                            }
                            else
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                    s = _mm256_fmadd_ps(vw[k], load_input_or_hist_8_avx2(input, conv_state, t - state_len + k, c, channels, state_len), s);
                            }
                            if (apply_silu) s = avx2::fast_silu(s);
                            _mm256_storeu_ps(out_row + c, s);
                        }
                    }
                }
                else
                {
                    // Short seq_len (< nt): parallelize across contiguous channel stripes per row.
                    const int n_blocks = channels / 8;
                    const int b0 = (tid * n_blocks) / nt;
                    const int b1 = ((tid + 1) * n_blocks) / nt;
                    for (int t = 0; t < seq_len; ++t)
                    {
                        float *out_row = output + static_cast<size_t>(t) * ch;
                        const bool in_bounds = (t >= state_len);
                        for (int b = b0; b < b1; ++b)
                        {
                            const int c = b * 8;
                            __m256 vw[8];
                            load_weight_8xK_avx2(weight, c, kernel_size, vw);
                            __m256 s = bias ? _mm256_loadu_ps(bias + c) : _mm256_setzero_ps();
                            if (in_bounds)
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                    s = _mm256_fmadd_ps(vw[k], _mm256_loadu_ps(input + static_cast<size_t>(t - state_len + k) * ch + c), s);
                            }
                            else
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                    s = _mm256_fmadd_ps(vw[k], load_input_or_hist_8_avx2(input, conv_state, t - state_len + k, c, channels, state_len), s);
                            }
                            if (apply_silu) s = avx2::fast_silu(s);
                            _mm256_storeu_ps(out_row + c, s);
                        }
                    }
                }

                if (conv_state)
                {
                    // Synchronize before updating conv_state so t=0 readers never race with writers.
                    cpu::retainedTeamBarrier();
                    const int c0 = (tid * channels) / nt;
                    const int c1 = ((tid + 1) * channels) / nt;
                    for (int c = c0; c < c1; ++c)
                    {
                        float *state = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                        for (int s = 0; s < state_len; ++s)
                        {
                            const int src_t = seq_len - state_len + s;
                            state[s] = (src_t >= 0)
                                ? input[static_cast<size_t>(src_t) * ch + static_cast<size_t>(c)]
                                : state[state_len + src_t];
                        }
                    }
                }
                cpu::retainedTeamBarrier();
            };
            OMP_WORKSHARE_REGION(do_sliding);
            return;
        }

        // General / in-place (input == output) path: zero heap allocation, backward sliding window.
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
                    const __m256 vbias = bias ? _mm256_loadu_ps(bias + c_start) : _mm256_setzero_ps();
                    __m256 vw[8];
                    load_weight_8xK_avx2(weight, c_start, kernel_size, vw);

                    alignas(32) float new_state[8][7];
                    if (conv_state)
                    {
                        for (int ci = 0; ci < 8; ++ci)
                        {
                            const int c = c_start + ci;
                            const float *old_s = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                new_state[ci][s] = (src_t >= 0) ? input[static_cast<size_t>(src_t) * ch + c]
                                                                : old_s[state_len + src_t];
                            }
                        }
                    }

                    __m256 win[7]; // win[j] holds row (t - state_len + 1 + j) for j = 0..state_len-1
                    for (int j = 0; j < state_len; ++j)
                        win[j] = load_input_or_hist_8_avx2(input, conv_state, seq_len - state_len + j, c_start, channels, state_len);

                    for (int t = seq_len - 1; t >= 0; --t)
                    {
                        const __m256 oldest = load_input_or_hist_8_avx2(input, conv_state, t - state_len, c_start, channels, state_len);
                        __m256 vsum = _mm256_fmadd_ps(vw[0], oldest, vbias);
                        for (int k = 1; k < kernel_size; ++k)
                            vsum = _mm256_fmadd_ps(vw[k], win[k - 1], vsum);
                        if (apply_silu)
                            vsum = avx2::fast_silu(vsum);
                        _mm256_storeu_ps(output + static_cast<size_t>(t) * ch + c_start, vsum);
                        for (int j = state_len - 1; j > 0; --j) win[j] = win[j - 1];
                        if (state_len > 0) win[0] = oldest;
                    }

                    if (conv_state)
                    {
                        for (int ci = 0; ci < 8; ++ci)
                            std::memcpy(conv_state + static_cast<size_t>(c_start + ci) * static_cast<size_t>(state_len),
                                        new_state[ci], static_cast<size_t>(state_len) * sizeof(float));
                    }
                }
                else
                {
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int c = c_start + ci;
                        const float *wc = weight + static_cast<size_t>(c) * static_cast<size_t>(kernel_size);
                        const float b = bias ? bias[c] : 0.0f;

                        float new_state[7];
                        if (conv_state && state_len > 0)
                        {
                            const float *old_s = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                new_state[s] = (src_t >= 0) ? input[static_cast<size_t>(src_t) * ch + c]
                                                            : old_s[state_len + src_t];
                            }
                        }

                        for (int t = seq_len - 1; t >= 0; --t)
                        {
                            float sum = b;
                            for (int k = 0; k < kernel_size; ++k)
                            {
                                const int input_t = t - state_len + k;
                                if (input_t >= 0)
                                    sum = std::fma(wc[k], input[static_cast<size_t>(input_t) * ch + c], sum);
                                else if (conv_state)
                                    sum = std::fma(wc[k], conv_state[static_cast<size_t>(c) * static_cast<size_t>(state_len) + state_len + input_t], sum);
                            }
                            if (apply_silu)
                            {
                                const float sig = 1.0f / (1.0f + std::exp(-sum));
                                output[static_cast<size_t>(t) * ch + c] = sum * sig;
                            }
                            else
                            {
                                output[static_cast<size_t>(t) * ch + c] = sum;
                            }
                        }

                        if (conv_state && state_len > 0)
                        {
                            float *state = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                            std::memcpy(state, new_state, static_cast<size_t>(state_len) * sizeof(float));
                        }
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(do_work);
    }
#endif

#if defined(__AVX512F__)
    // Register-only 16x4 transpose of weight[c..c+15][0..3] into four tap-major ZMM registers.
    static inline void load_weight_16x4_avx512(const float *weight, int c_start, __m512 vw[4]) noexcept
    {
        const float *wbase = weight + static_cast<size_t>(c_start) * 4u;
        const __m512 r0 = _mm512_loadu_ps(wbase);
        const __m512 r1 = _mm512_loadu_ps(wbase + 16);
        const __m512 r2 = _mm512_loadu_ps(wbase + 32);
        const __m512 r3 = _mm512_loadu_ps(wbase + 48);

        const __m512 a0 = _mm512_unpacklo_ps(r0, r2);
        const __m512 a1 = _mm512_unpackhi_ps(r0, r2);
        const __m512 a2 = _mm512_unpacklo_ps(r1, r3);
        const __m512 a3 = _mm512_unpackhi_ps(r1, r3);

        const __m512 b0 = _mm512_unpacklo_ps(a0, a2);
        const __m512 b1 = _mm512_unpackhi_ps(a0, a2);
        const __m512 b2 = _mm512_unpacklo_ps(a1, a3);
        const __m512 b3 = _mm512_unpackhi_ps(a1, a3);

        const __m512i perm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        vw[0] = _mm512_permutexvar_ps(perm, b0);
        vw[1] = _mm512_permutexvar_ps(perm, b1);
        vw[2] = _mm512_permutexvar_ps(perm, b2);
        vw[3] = _mm512_permutexvar_ps(perm, b3);
    }

    static inline void load_weight_16xK_avx512(
        const float *weight, int c_start, int kernel_size, __m512 vw[8]) noexcept
    {
        if (kernel_size == 4)
        {
            load_weight_16x4_avx512(weight, c_start, vw);
            return;
        }
        alignas(64) float tmp[8][16];
        for (int lane = 0; lane < 16; ++lane)
        {
            const float *ws = weight + static_cast<size_t>(c_start + lane) * static_cast<size_t>(kernel_size);
            for (int k = 0; k < kernel_size; ++k)
                tmp[k][lane] = ws[k];
        }
        for (int k = 0; k < kernel_size; ++k)
            vw[k] = _mm512_load_ps(tmp[k]);
    }

    static inline __m512 load_input_or_hist_16_avx512(
        const float *input, const float *conv_state,
        int input_t, int c_start, int channels, int state_len) noexcept
    {
        if (input_t >= 0)
            return _mm512_loadu_ps(input + static_cast<size_t>(input_t) * static_cast<size_t>(channels) + c_start);
        if (conv_state)
        {
            alignas(64) float hist[16];
            const int state_idx = state_len + input_t;
            for (int lane = 0; lane < 16; ++lane)
                hist[lane] = conv_state[static_cast<size_t>(c_start + lane) * static_cast<size_t>(state_len) + state_idx];
            return _mm512_load_ps(hist);
        }
        return _mm512_setzero_ps();
    }

    static void shortconv_prefill_avx512(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu)
    {
        const int state_len = kernel_size - 1;
        const size_t ch = static_cast<size_t>(channels);

        // Zero-allocation, L1d-channel-strip-tiled 4-row-unrolled AVX-512 prefill:
        //  - For k=4 steady-state rows, tiles channels in 128-wide L1d strips (wt[4][128] = 2 KiB)
        //    so weights are transposed once per strip instead of every 4 tokens, and sliding
        //    7 input rows across consecutive t+=4 steps stay 100% L1d-resident.
        //  - Preserves exact increasing-tap FMA order (k=0..K-1) + exact avx512_silu (0-ULP).
        if (input != output && kernel_size <= 8 && (channels % 16) == 0 && seq_len >= 1)
        {
            auto do_sliding = [&]()
            {
                const int nt = std::max(1, omp_get_num_threads());
                const int tid = omp_get_thread_num();

                if (seq_len >= nt)
                {
                    const int t_begin = (tid * seq_len) / nt;
                    const int t_end = ((tid + 1) * seq_len) / nt;
                    int t = t_begin;
                    if (kernel_size == 4)
                    {
                        for (; t < t_end && t < 3; ++t)
                        {
                            float *out_row = output + static_cast<size_t>(t) * ch;
                            for (int c = 0; c < channels; c += 16)
                            {
                                __m512 vw[4];
                                load_weight_16x4_avx512(weight, c, vw);
                                __m512 s = bias ? _mm512_loadu_ps(bias + c) : _mm512_setzero_ps();
                                for (int k = 0; k < 4; ++k)
                                    s = _mm512_fmadd_ps(vw[k], load_input_or_hist_16_avx512(input, conv_state, t - 3 + k, c, channels, 3), s);
                                if (apply_silu) s = avx512_silu(s);
                                _mm512_storeu_ps(out_row + c, s);
                            }
                        }
                        const int t_vec_begin = t;
                        const int t_vec_end = t_vec_begin + ((t_end - t_vec_begin) & ~3);
                        if (t_vec_end > t_vec_begin)
                        {
                            // Tile time in 16-row blocks (<= 35 4KiB pages < 64 L1 dTLB, <= 1 MiB L2 at ch=8192)
                            // with a register-sliding 3-row history window so each input element is loaded 1.0x
                            // instead of 1.75x and only 8 cache lines touch any 4KiB L1d set (< 12-way).
                            constexpr int kStripT = 16;
                            for (int t0 = t_vec_begin; t0 < t_vec_end; t0 += kStripT)
                            {
                                const int t1 = std::min(t0 + kStripT, t_vec_end);
                                for (int c = 0; c < channels; c += 16)
                                {
                                    __m512 vw[4];
                                    load_weight_16x4_avx512(weight, c, vw);
                                    const __m512 w0 = vw[0];
                                    const __m512 w1 = vw[1];
                                    const __m512 w2 = vw[2];
                                    const __m512 w3 = vw[3];
                                    const __m512 vb = bias ? _mm512_loadu_ps(bias + c) : _mm512_setzero_ps();
                                    __m512 x0 = _mm512_loadu_ps(input + static_cast<size_t>(t0 - 3) * ch + c);
                                    __m512 x1 = _mm512_loadu_ps(input + static_cast<size_t>(t0 - 2) * ch + c);
                                    __m512 x2 = _mm512_loadu_ps(input + static_cast<size_t>(t0 - 1) * ch + c);
                                    for (int tt = t0; tt < t1; tt += 4)
                                    {
                                        const __m512 x3 = _mm512_loadu_ps(input + static_cast<size_t>(tt) * ch + c);
                                        const __m512 x4 = _mm512_loadu_ps(input + static_cast<size_t>(tt + 1) * ch + c);
                                        const __m512 x5 = _mm512_loadu_ps(input + static_cast<size_t>(tt + 2) * ch + c);
                                        const __m512 x6 = _mm512_loadu_ps(input + static_cast<size_t>(tt + 3) * ch + c);
                                        __m512 s0 = _mm512_fmadd_ps(w0, x0, vb);
                                        __m512 s1 = _mm512_fmadd_ps(w0, x1, vb);
                                        __m512 s2 = _mm512_fmadd_ps(w0, x2, vb);
                                        __m512 s3 = _mm512_fmadd_ps(w0, x3, vb);
                                        s0 = _mm512_fmadd_ps(w1, x1, s0);
                                        s1 = _mm512_fmadd_ps(w1, x2, s1);
                                        s2 = _mm512_fmadd_ps(w1, x3, s2);
                                        s3 = _mm512_fmadd_ps(w1, x4, s3);
                                        s0 = _mm512_fmadd_ps(w2, x2, s0);
                                        s1 = _mm512_fmadd_ps(w2, x3, s1);
                                        s2 = _mm512_fmadd_ps(w2, x4, s2);
                                        s3 = _mm512_fmadd_ps(w2, x5, s3);
                                        s0 = _mm512_fmadd_ps(w3, x3, s0);
                                        s1 = _mm512_fmadd_ps(w3, x4, s1);
                                        s2 = _mm512_fmadd_ps(w3, x5, s2);
                                        s3 = _mm512_fmadd_ps(w3, x6, s3);
                                        if (apply_silu)
                                        {
                                            s0 = avx512_silu(s0);
                                            s1 = avx512_silu(s1);
                                            s2 = avx512_silu(s2);
                                            s3 = avx512_silu(s3);
                                        }
                                        _mm512_storeu_ps(output + static_cast<size_t>(tt) * ch + c, s0);
                                        _mm512_storeu_ps(output + static_cast<size_t>(tt + 1) * ch + c, s1);
                                        _mm512_storeu_ps(output + static_cast<size_t>(tt + 2) * ch + c, s2);
                                        _mm512_storeu_ps(output + static_cast<size_t>(tt + 3) * ch + c, s3);
                                        x0 = x4;
                                        x1 = x5;
                                        x2 = x6;
                                    }
                                }
                            }
                            t = t_vec_end;
                        }
                    }
                    for (; t < t_end; ++t)
                    {
                        float *out_row = output + static_cast<size_t>(t) * ch;
                        const bool in_bounds = (t >= state_len);
                        for (int c = 0; c < channels; c += 16)
                        {
                            __m512 vw[8];
                            load_weight_16xK_avx512(weight, c, kernel_size, vw);
                            __m512 s = bias ? _mm512_loadu_ps(bias + c) : _mm512_setzero_ps();
                            if (in_bounds)
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                    s = _mm512_fmadd_ps(vw[k], _mm512_loadu_ps(input + static_cast<size_t>(t - state_len + k) * ch + c), s);
                            }
                            else
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                    s = _mm512_fmadd_ps(vw[k], load_input_or_hist_16_avx512(input, conv_state, t - state_len + k, c, channels, state_len), s);
                            }
                            if (apply_silu) s = avx512_silu(s);
                            _mm512_storeu_ps(out_row + c, s);
                        }
                    }
                }
                else
                {
                    // Short seq_len (< nt): parallelize across contiguous channel stripes per row.
                    const int n_blocks = channels / 16;
                    const int b0 = (tid * n_blocks) / nt;
                    const int b1 = ((tid + 1) * n_blocks) / nt;
                    for (int t = 0; t < seq_len; ++t)
                    {
                        float *out_row = output + static_cast<size_t>(t) * ch;
                        const bool in_bounds = (t >= state_len);
                        for (int b = b0; b < b1; ++b)
                        {
                            const int c = b * 16;
                            __m512 vw[8];
                            load_weight_16xK_avx512(weight, c, kernel_size, vw);
                            __m512 s = bias ? _mm512_loadu_ps(bias + c) : _mm512_setzero_ps();
                            if (in_bounds)
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                    s = _mm512_fmadd_ps(vw[k], _mm512_loadu_ps(input + static_cast<size_t>(t - state_len + k) * ch + c), s);
                            }
                            else
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                    s = _mm512_fmadd_ps(vw[k], load_input_or_hist_16_avx512(input, conv_state, t - state_len + k, c, channels, state_len), s);
                            }
                            if (apply_silu) s = avx512_silu(s);
                            _mm512_storeu_ps(out_row + c, s);
                        }
                    }
                }

                if (conv_state)
                {
                    // Barrier ensures t=0 workers have finished reading initial conv_state
                    // before tail channels overwrite conv_state for the next chunk/decode step.
                    cpu::retainedTeamBarrier();
                    const int c0 = (tid * channels) / nt;
                    const int c1 = ((tid + 1) * channels) / nt;
                    for (int c = c0; c < c1; ++c)
                    {
                        float *state = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                        for (int s = 0; s < state_len; ++s)
                        {
                            const int src_t = seq_len - state_len + s;
                            state[s] = (src_t >= 0)
                                ? input[static_cast<size_t>(src_t) * ch + static_cast<size_t>(c)]
                                : state[state_len + src_t];
                        }
                    }
                }
                cpu::retainedTeamBarrier();
            };
            OMP_WORKSHARE_REGION(do_sliding);
            return;
        }

        // General / in-place (input == output) path: zero heap allocation, zero single-threaded
        // weight transpose, backward register sliding window (1x input load vs 4x!).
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
                    const __m512 vbias = bias ? _mm512_loadu_ps(bias + c_start) : _mm512_setzero_ps();
                    __m512 vw[8];
                    load_weight_16xK_avx512(weight, c_start, kernel_size, vw);

                    alignas(64) float new_state[16][7];
                    if (conv_state)
                    {
                        for (int ci = 0; ci < 16; ++ci)
                        {
                            const int c = c_start + ci;
                            const float *old_s = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                new_state[ci][s] = (src_t >= 0) ? input[static_cast<size_t>(src_t) * ch + c]
                                                                : old_s[state_len + src_t];
                            }
                        }
                    }

                    if (kernel_size == 4)
                    {
                        __m512 w1 = load_input_or_hist_16_avx512(input, conv_state, seq_len - 3, c_start, channels, 3);
                        __m512 w2 = load_input_or_hist_16_avx512(input, conv_state, seq_len - 2, c_start, channels, 3);
                        __m512 w3 = load_input_or_hist_16_avx512(input, conv_state, seq_len - 1, c_start, channels, 3);
                        for (int t = seq_len - 1; t >= 0; --t)
                        {
                            const __m512 w0 = load_input_or_hist_16_avx512(input, conv_state, t - 3, c_start, channels, 3);
                            __m512 vsum = _mm512_fmadd_ps(vw[0], w0, vbias);
                            vsum = _mm512_fmadd_ps(vw[1], w1, vsum);
                            vsum = _mm512_fmadd_ps(vw[2], w2, vsum);
                            vsum = _mm512_fmadd_ps(vw[3], w3, vsum);
                            if (apply_silu)
                                vsum = avx512_silu(vsum);
                            _mm512_storeu_ps(output + static_cast<size_t>(t) * ch + c_start, vsum);
                            w3 = w2; w2 = w1; w1 = w0;
                        }
                    }
                    else
                    {
                        __m512 win[7];
                        for (int j = 0; j < state_len; ++j)
                            win[j] = load_input_or_hist_16_avx512(input, conv_state, seq_len - state_len + j, c_start, channels, state_len);

                        for (int t = seq_len - 1; t >= 0; --t)
                        {
                            const __m512 oldest = load_input_or_hist_16_avx512(input, conv_state, t - state_len, c_start, channels, state_len);
                            __m512 vsum = _mm512_fmadd_ps(vw[0], oldest, vbias);
                            for (int k = 1; k < kernel_size; ++k)
                                vsum = _mm512_fmadd_ps(vw[k], win[k - 1], vsum);
                            if (apply_silu)
                                vsum = avx512_silu(vsum);
                            _mm512_storeu_ps(output + static_cast<size_t>(t) * ch + c_start, vsum);
                            for (int j = state_len - 1; j > 0; --j) win[j] = win[j - 1];
                            if (state_len > 0) win[0] = oldest;
                        }
                    }

                    if (conv_state)
                    {
                        for (int ci = 0; ci < 16; ++ci)
                            std::memcpy(conv_state + static_cast<size_t>(c_start + ci) * static_cast<size_t>(state_len),
                                        new_state[ci], static_cast<size_t>(state_len) * sizeof(float));
                    }
                }
                else
                {
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int c = c_start + ci;
                        const float *wc = weight + static_cast<size_t>(c) * static_cast<size_t>(kernel_size);
                        const float b = bias ? bias[c] : 0.0f;

                        float new_state[7];
                        if (conv_state && state_len > 0)
                        {
                            const float *old_s = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                new_state[s] = (src_t >= 0) ? input[static_cast<size_t>(src_t) * ch + c]
                                                            : old_s[state_len + src_t];
                            }
                        }

                        for (int t = seq_len - 1; t >= 0; --t)
                        {
                            float sum = b;
                            for (int k = 0; k < kernel_size; ++k)
                            {
                                const int input_t = t - state_len + k;
                                if (input_t >= 0)
                                    sum = std::fma(wc[k], input[static_cast<size_t>(input_t) * ch + c], sum);
                                else if (conv_state)
                                    sum = std::fma(wc[k], conv_state[static_cast<size_t>(c) * static_cast<size_t>(state_len) + state_len + input_t], sum);
                            }
                            if (apply_silu)
                            {
                                const float sig = 1.0f / (1.0f + std::exp(-sum));
                                output[static_cast<size_t>(t) * ch + c] = sum * sig;
                            }
                            else
                            {
                                output[static_cast<size_t>(t) * ch + c] = sum;
                            }
                        }

                        if (conv_state && state_len > 0)
                        {
                            float *state = conv_state + static_cast<size_t>(c) * static_cast<size_t>(state_len);
                            std::memcpy(state, new_state, static_cast<size_t>(state_len) * sizeof(float));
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

                    float new_state[4][7];
                    if (conv_state && state_len > 0)
                    {
                        for (int ci = 0; ci < 4; ++ci)
                        {
                            const int c = c_start + ci;
                            const float *old_s = conv_state + static_cast<size_t>(c) * state_len;
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                new_state[ci][s] = (src_t >= 0) ? input[static_cast<size_t>(src_t) * channels + c]
                                                                : old_s[state_len + src_t];
                            }
                        }
                    }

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

                    if (conv_state && state_len > 0)
                    {
                        for (int ci = 0; ci < 4; ++ci)
                            std::memcpy(conv_state + static_cast<size_t>(c_start + ci) * state_len,
                                        new_state[ci], static_cast<size_t>(state_len) * sizeof(float));
                    }
                }
                else
                {
                    for (int ci = 0; ci < c_width; ++ci)
                    {
                        const int c = c_start + ci;
                        const float b = bias ? bias[c] : 0.0f;

                        float new_state[7];
                        if (conv_state && state_len > 0)
                        {
                            const float *old_s = conv_state + static_cast<size_t>(c) * state_len;
                            for (int s = 0; s < state_len; ++s)
                            {
                                const int src_t = seq_len - state_len + s;
                                new_state[s] = (src_t >= 0) ? input[static_cast<size_t>(src_t) * channels + c]
                                                            : old_s[state_len + src_t];
                            }
                        }

                        for (int t = seq_len - 1; t >= 0; --t)
                        {
                            float sum = b;
                            for (int k = 0; k < kernel_size; ++k)
                            {
                                const int input_t = t - state_len + k;
                                if (input_t >= 0)
                                    sum = std::fma(wt[k * channels + c], input[input_t * channels + c], sum);
                                else if (conv_state)
                                    sum = std::fma(wt[k * channels + c], conv_state[c * state_len + state_len + input_t], sum);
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

                        if (conv_state && state_len > 0)
                        {
                            float *state = conv_state + static_cast<size_t>(c) * state_len;
                            std::memcpy(state, new_state, static_cast<size_t>(state_len) * sizeof(float));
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
    static inline void shortconv_decode_8x4_avx2(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state, int c_start, bool apply_silu) noexcept
    {
        __m256 vw[4];
        load_weight_8x4_avx2(weight, c_start, vw);
        const __m256 vbias = bias ? _mm256_loadu_ps(bias + c_start) : _mm256_setzero_ps();
        const __m256 vcur = _mm256_loadu_ps(input + c_start);

        alignas(32) float s0_buf[8], s1_buf[8], s2_buf[8];
        float *st = conv_state + static_cast<size_t>(c_start) * 3u;
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i)
        {
            const float a = st[i * 3 + 0];
            const float b = st[i * 3 + 1];
            const float c = st[i * 3 + 2];
            s0_buf[i] = a;
            s1_buf[i] = b;
            s2_buf[i] = c;
            st[i * 3 + 0] = b;
            st[i * 3 + 1] = c;
            st[i * 3 + 2] = input[c_start + i];
        }

        // Exact increasing-tap FMA order matching shortconv_decode_sum_and_update_channel.
        __m256 vsum = _mm256_fmadd_ps(vw[0], _mm256_load_ps(s0_buf), vbias);
        vsum = _mm256_fmadd_ps(vw[1], _mm256_load_ps(s1_buf), vsum);
        vsum = _mm256_fmadd_ps(vw[2], _mm256_load_ps(s2_buf), vsum);
        vsum = _mm256_fmadd_ps(vw[3], vcur, vsum);
        if (apply_silu)
            vsum = avx2::fast_silu(vsum);
        _mm256_storeu_ps(output + c_start, vsum);
    }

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

                if (kernel_size == 4 && c_width == 8)
                {
                    shortconv_decode_8x4_avx2(input, weight, bias, output, conv_state, c_start, apply_silu);
                    continue;
                }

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
    // Register-only 16-channel k=4 decode: 3 contiguous ZMM state loads -> SoA permute ->
    // 4 increasing-tap FMAs (0-ULP vs scalar) -> avx512_silu -> shifted AoS permute -> 3 stores.
    static inline void shortconv_decode_16x4_avx512(
        const float *input, const float *weight, const float *bias,
        float *output, float *conv_state, int c_start, bool apply_silu) noexcept
    {
        __m512 vw[4];
        load_weight_16x4_avx512(weight, c_start, vw);
        const __m512 vbias = bias ? _mm512_loadu_ps(bias + c_start) : _mm512_setzero_ps();
        const __m512 vcur = _mm512_loadu_ps(input + c_start);

        float *st = conv_state + static_cast<size_t>(c_start) * 3u;
        const __m512 a0 = _mm512_loadu_ps(st + 0);
        const __m512 a1 = _mm512_loadu_ps(st + 16);
        const __m512 a2 = _mm512_loadu_ps(st + 32);

        const __m512i s0_01 = _mm512_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0, 0, 0, 0, 0);
        const __m512i s0_2  = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 20, 23, 26, 29);
        const __m512i s1_01 = _mm512_setr_epi32(1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0);
        const __m512i s1_2  = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30);
        const __m512i s2_01 = _mm512_setr_epi32(2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0, 0, 0, 0, 0, 0);
        const __m512i s2_2  = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 19, 22, 25, 28, 31);

        const __m512 vs0 = _mm512_permutex2var_ps(_mm512_permutex2var_ps(a0, s0_01, a1), s0_2, a2);
        const __m512 vs1 = _mm512_permutex2var_ps(_mm512_permutex2var_ps(a0, s1_01, a1), s1_2, a2);
        const __m512 vs2 = _mm512_permutex2var_ps(_mm512_permutex2var_ps(a0, s2_01, a1), s2_2, a2);

        __m512 vsum = _mm512_fmadd_ps(vw[0], vs0, vbias);
        vsum = _mm512_fmadd_ps(vw[1], vs1, vsum);
        vsum = _mm512_fmadd_ps(vw[2], vs2, vsum);
        vsum = _mm512_fmadd_ps(vw[3], vcur, vsum);
        if (apply_silu)
            vsum = avx512_silu(vsum);
        _mm512_storeu_ps(output + c_start, vsum);

        // Repack shifted state (vs1, vs2, vcur) back to [16][3] AoS layout.
        const __m512i o0_12  = _mm512_setr_epi32(0, 16, 0, 1, 17, 0, 2, 18, 0, 3, 19, 0, 4, 20, 0, 5);
        const __m512i o0_cur = _mm512_setr_epi32(0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0);
        const __m512i o1_12  = _mm512_setr_epi32(21, 0, 6, 22, 0, 7, 23, 0, 8, 24, 0, 9, 25, 0, 10, 26);
        const __m512i o1_cur = _mm512_setr_epi32(0, 5, 0, 0, 6, 0, 0, 7, 0, 0, 8, 0, 0, 9, 0, 0);
        const __m512i o2_12  = _mm512_setr_epi32(0, 11, 27, 0, 12, 28, 0, 13, 29, 0, 14, 30, 0, 15, 31, 0);
        const __m512i o2_cur = _mm512_setr_epi32(10, 0, 0, 11, 0, 0, 12, 0, 0, 13, 0, 0, 14, 0, 0, 15);

        const __m512 out0 = _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(vs1, o0_12, vs2), 0x4924u, o0_cur, vcur);
        const __m512 out1 = _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(vs1, o1_12, vs2), 0x2492u, o1_cur, vcur);
        const __m512 out2 = _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(vs1, o2_12, vs2), 0x9249u, o2_cur, vcur);
        _mm512_storeu_ps(st + 0, out0);
        _mm512_storeu_ps(st + 16, out1);
        _mm512_storeu_ps(st + 32, out2);
    }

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

                if (kernel_size == 4 && c_width == 16)
                {
                    shortconv_decode_16x4_avx512(input, weight, bias, output, conv_state, c_start, apply_silu);
                    continue;
                }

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
                if (kernel_size == 4 && c_width == 16)
                {
                    shortconv_decode_16x4_avx512(input, weight, bias, output, conv_state, c_start, apply_silu);
                    continue;
                }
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
                if (kernel_size == 4 && c_width == 8)
                {
                    shortconv_decode_8x4_avx2(input, weight, bias, output, conv_state, c_start, apply_silu);
                    continue;
                }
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
