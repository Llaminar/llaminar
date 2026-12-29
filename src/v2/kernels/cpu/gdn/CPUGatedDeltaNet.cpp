/**
 * @file CPUGatedDeltaNet.cpp
 * @brief CPU implementation of delta rule recurrence for GDN linear attention
 *
 * CPU state owns a fixed eight-position checkpoint, phase, and raw update log.
 * Serial and grouped queries use identical backwards contractions and increasing-
 * key FP32 FMAs. Grouped queries share checkpoint loads; rounded prefix updates
 * construct each required checkpoint once. Acceptance and snapshots preserve
 * pending history and never flush a partial epoch. Independent heads own the
 * same program for decode, prefill, merged-QKV and ragged request batches.
 * Per-head completed observations are integer-reduced by that same team and
 * published once per call, retaining both original counts and numeric sums.
 *
 * The kernel owns ALL preprocessing:
 * - Q/K normalization by sqrt(sum(x*x) + 1e-6) when use_qk_l2norm is true
 * - Query scaling by 1/sqrt(d_k)
 * - Gate computation: g = -exp(A_log) * softplus(alpha + dt_bias)
 * - Beta sigmoid: beta_sig = sigmoid(beta_raw)
 *
 * Reference: torch_recurrent_gated_delta_rule() and torch_chunk_gated_delta_rule()
 *            from HuggingFace transformers 5.4.0
 */

#include "CPUGatedDeltaNet.h"
#include "../CPURetainedTeamBarrier.h"
#include "CPUFixedEpochGDN.h"
#include "../../../backends/CPUExecutionGeometry.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if LLAMINAR_COMPILED_WITH_NEON
#include "NEONGDNNormalization.h"
#endif

#include <vector>

#include "../simd/AVX2Helpers.h"

namespace llaminar2
{
    CPUGatedDeltaNet::CPUGatedDeltaNet()
        : epoch_counter_identities_{
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_epoch_projection_groups", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_epoch_grouped_projection_rows", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_epoch_checkpoint_flushes", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_candidate_rows", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_checkpoint_copies", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_checkpoint_copy_bytes", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_initial_checkpoint_fused_stores", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_initial_checkpoint_fused_store_bytes", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_derived_checkpoint_writes", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_derived_checkpoint_write_bytes", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_explicit_checkpoint_copy_passes", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_explicit_checkpoint_copy_bytes", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_raw_log_records", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_raw_log_copy_bytes", "recurrence", "cpu"),
            PerfStatsCollector::bindCounter("kernel", "cpu_gdn_shared_mutable_bank_copy_bytes", "recurrence", "cpu")}
    {
    }

    bool CPUGatedDeltaNet::beginEpochCounterObservations()
    {
        // A concurrently published collector generation may differ between
        // arriving workers. Only this existing team owner selects the branch;
        // its implicit barrier makes one choice visible before any workshare.
        OMP_SINGLE([&]() {
            epoch_counter_collection_enabled_ = PerfStatsCollector::isDomainEnabled("kernel");
            if (epoch_counter_collection_enabled_) epoch_counter_observations_ = {};
        });
        return epoch_counter_collection_enabled_;
    }

    void CPUGatedDeltaNet::publishEpochCounterObservations(int dk, int dv) const
    {
        const auto &o = epoch_counter_observations_;
        if (o.heads == 0) return;
        const CPUGDNStateLayout layout(1, dk, dv);
        const double matrix_bytes = static_cast<double>(layout.matrixFloats()) * sizeof(float);
        const auto emit = [&](size_t index, std::uint64_t count, double value)
        {
            PerfStatsCollector::addCounter(epoch_counter_identities_[index],
                PerfStatsCollector::CounterObservationBatch{.observations=count, .value=value});
        };
        emit(0, o.heads, static_cast<double>(o.projection_groups));
        emit(1, o.heads, static_cast<double>(o.grouped_rows));
        emit(2, o.heads, static_cast<double>(o.checkpoint_flushes));
        if (o.shared_heads == 0) return;
        emit(3, o.shared_heads, static_cast<double>(o.candidate_rows));
        emit(4, o.shared_heads, static_cast<double>(o.shared_heads));
        emit(5, o.shared_heads, o.shared_heads * matrix_bytes);
        emit(6, o.shared_heads, static_cast<double>(o.shared_heads));
        emit(7, o.shared_heads, o.shared_heads * matrix_bytes);
        emit(8, o.shared_heads, static_cast<double>(o.shared_flushes));
        emit(9, o.shared_heads, o.shared_flushes * matrix_bytes);
        emit(10, o.shared_heads, 0.0);
        emit(11, o.shared_heads, 0.0);
        emit(12, o.shared_heads, static_cast<double>(o.raw_records));
        emit(13, o.shared_heads, static_cast<double>(o.raw_records) * layout.recordFloats() * sizeof(float));
        emit(14, o.shared_heads, 0.0);
    }

    /**
     * @brief Test two byte ranges for overlap and fail closed on address overflow.
     */
    static bool byteRangesOverlap(
        const void *left,
        size_t left_bytes,
        const void *right,
        size_t right_bytes)
    {
        const uintptr_t left_begin = reinterpret_cast<uintptr_t>(left);
        const uintptr_t right_begin = reinterpret_cast<uintptr_t>(right);
        if (left_bytes > std::numeric_limits<uintptr_t>::max() - left_begin ||
            right_bytes > std::numeric_limits<uintptr_t>::max() - right_begin)
        {
            return true;
        }

        const uintptr_t left_end = left_begin + left_bytes;
        const uintptr_t right_end = right_begin + right_bytes;
        return left_begin < right_end && right_begin < left_end;
    }

    bool CPUGatedDeltaNet::resetGPUState(void *stream)
    {
        (void)stream;
        invalidateSharedCaptureState();
        request_state_bank_.clear();
        request_state_size_ = 0;
        request_state_capacity_ = 0;
        return true;
    }

    bool CPUGatedDeltaNet::ensureRequestStateBank(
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

        /* Request zero remains the public host prefix-state representation. */
        std::memcpy(
            request_state_bank_.data(),
            request_zero_state,
            static_cast<size_t>(state_floats) * sizeof(float));
        return true;
    }

    void CPUGatedDeltaNet::bindVerifierStateCaptureWorkspace(float *workspace, int rows, int state_size)
    {
        invalidateSharedCaptureState();
        verifier_state_capture_ = workspace;
        verifier_state_capture_rows_ = rows;
        verifier_state_capture_size_ = state_size;
    }

    /**
     * @brief Borrow compact arena buffers and retire local publication eligibility.
     * @param slots Immutable checkpoint/raw-log payload, or null when clearing.
     * @param slot_floats Logical admitted payload extent in FP32-sized elements.
     * @param rows Fixed admitted flattened candidate capacity.
     * @throws std::invalid_argument for partial bindings or byte/prefix overflow.
     * A stage may own a completed capture when another graph rebinds this shared
     * backend; this operation therefore must not retire stage-owned slot headers.
     */
    void CPUGatedDeltaNet::bindCPUSharedStateCapture(float *slots,size_t slot_floats,int rows)
    {
        invalidateSharedCaptureState();
        if ((slots && (!slot_floats || rows<=0 || rows>std::numeric_limits<int>::max()-8)) ||
            (!slots && (slot_floats || rows)) || slot_floats>std::numeric_limits<size_t>::max()/sizeof(float))
            throw std::invalid_argument("CPU shared epoch capture requires complete admitted slot binding");
        shared_slots_=slots; shared_slot_floats_=slot_floats; shared_rows_=rows;
    }

    /**
     * @brief Authenticate logical capacity and geometry before recurrence writes.
     * @param requests Fixed number of graph request partitions.
     * @param width Live input-row width per request.
     * @param heads Local value-head count.
     * @param dk Key width of each canonical head.
     * @param dv Value width of each canonical head.
     * @return True for a complete immutable-slot binding with admitted capacity.
     * @throws std::invalid_argument for unsupported canonical state geometry.
     * @throws std::overflow_error if the canonical bank exceeds its INT ABI.
     * Physical spans retain admitted width; accepted indices retain live width.
     */
    bool CPUGatedDeltaNet::prepareShared(int requests,int width,int heads,int dk,int dv)
    {
        invalidateSharedCaptureState();
        const CPUGDNStateLayout l(heads,dk,dv);
        if (requests<=0 || shared_rows_<=0 || shared_rows_%requests || width>shared_rows_/requests) return false;
        shared_live_width_=width;
        width=shared_rows_/requests;
        if (!shared_slots_ || width<=0 || requests<=0 ||
            static_cast<size_t>(requests)*width>static_cast<size_t>(shared_rows_) ||
            CPUSharedGDNSnapshots::headFloats(l,width)>shared_slot_floats_/static_cast<size_t>(heads)/requests) return false;
        shared_heads_=heads; shared_dk_=dk; shared_dv_=dv;
        shared_width_=width; shared_requests_=requests;
        return true;
    }

    /**
     * @brief Check every head before publishing a locally bound candidate.
     * @param row Flattened candidate index using the current live request width.
     * @return True only for valid local lifecycle and complete candidate headers.
     * Invalid candidates leave the immutable payload and canonical state intact.
     */
    bool CPUGatedDeltaNet::validSharedRow(int row) const
    {
        if (!shared_valid_ || row<0 || row>=shared_requests_*shared_live_width_) return false;
        const CPUGDNStateLayout l(shared_heads_,shared_dk_,shared_dv_);
        const int request=row/shared_live_width_,local=row%shared_live_width_;
        const size_t span=CPUSharedGDNSnapshots::headFloats(l,shared_width_);
        for(int head=0;head<shared_heads_;++head)
            if (!CPUSharedGDNSnapshots(l,shared_slots_+(static_cast<size_t>(request)*shared_heads_+head)*span,shared_width_).validRow(local)) return false;
        return true;
    }

    /**
     * @brief Serialize one complete locally bound candidate without arithmetic.
     * @param destination Writable canonical bank, disjoint from retained slots.
     * @param row Flattened candidate index using the live request width.
     * @return True after every head is copied, or false before mutation on invalid
     *         lifecycle, candidate metadata, destination, or buffer overlap.
     */
    bool CPUGatedDeltaNet::materializeShared(float *destination,int row)
    {
        if (!destination || !validSharedRow(row)) return false;
        const size_t bytes=static_cast<size_t>(CPUGDNStateLayout(shared_heads_,shared_dk_,shared_dv_).floats())*sizeof(float);
        if (byteRangesOverlap(destination,bytes,shared_slots_,shared_slot_floats_*sizeof(float))) return false;
        const CPUGDNStateLayout l(shared_heads_,shared_dk_,shared_dv_);
        const int request=row/shared_live_width_,local=row%shared_live_width_;
        const size_t span=CPUSharedGDNSnapshots::headFloats(l,shared_width_);
        for(int head=0;head<shared_heads_;++head)
            CPUSharedGDNSnapshots(l,shared_slots_+(static_cast<size_t>(request)*shared_heads_+head)*span,shared_width_)
                .materialize(local,destination+static_cast<size_t>(head)*l.headFloats());
        return true;
    }

    /**
     * @copydoc ITensorGatedDeltaNet::restoreCPUSharedStateRows
     *
     * Validate the stage-owned generation and all selected head prefixes before
     * modifying the canonical request bank. Rejection preserves that request's
     * live bank. Explicit transactions borrow their stage's lifetime rather than
     * this backend's current binding, so unrelated kernel clears remain harmless.
     * No allocation, row replay, or partial checkpoint advancement occurs here.
     */
    bool CPUGatedDeltaNet::restoreCPUSharedStateRows(const CPUSharedGDNTransaction &t,
        float *destination,const int *rows)
    {
        // The owning stage authenticates lifetime independently of the shared
        // kernel binding. Another graph role may clear/rebind this backend while
        // a completed stage-owned transaction is still awaiting publication.
        if (!t.slots || !destination || !rows || t.requests<=0 || t.width<=0 || t.live_width<=0 || t.live_width>t.width ||
            !t.generation_authority || *t.generation_authority!=t.generation) return false;
        const CPUGDNStateLayout l(t.heads,t.dk,t.dv);
        const size_t span=CPUSharedGDNSnapshots::headFloats(l,t.width);
        if (span>t.slot_floats/static_cast<size_t>(t.heads)/t.requests ||
            (t.requests>1 && (t.requests>request_state_capacity_ || request_state_size_!=l.floats())) ||
            t.slot_floats>std::numeric_limits<size_t>::max()/sizeof(float) ||
            byteRangesOverlap(destination,static_cast<size_t>(l.floats())*sizeof(float),t.slots,t.slot_floats*sizeof(float))) return false;
        for(int request=0;request<t.requests;++request) {
            if (rows[request]<0) continue;
            if (rows[request]/t.live_width!=request) return false;
            const int row=rows[request]%t.live_width;
            for(int head=0;head<t.heads;++head)
                if (!CPUSharedGDNSnapshots(l,t.slots+(static_cast<size_t>(request)*t.heads+head)*span,t.width).validRow(row)) return false;
        }
        for(int request=0;request<t.requests;++request) {
            if (rows[request]<0) continue;
            float *target=t.requests==1 ? destination : request_state_bank_.data()+static_cast<size_t>(request)*l.floats();
            for(int head=0;head<t.heads;++head)
                CPUSharedGDNSnapshots(l,t.slots+(static_cast<size_t>(request)*t.heads+head)*span,t.width)
                    .materialize(rows[request]%t.live_width,target+static_cast<size_t>(head)*l.headFloats());
            if (request==0 && t.requests>1) std::memcpy(destination,target,static_cast<size_t>(l.floats())*sizeof(float));
            PerfStatsCollector::addCounter("kernel","cpu_gdn_shared_accepted_materializations",1,"publication","cpu");
            PerfStatsCollector::addCounter("kernel","cpu_gdn_shared_accepted_materialization_bytes",
                static_cast<double>(l.floats())*sizeof(float),"publication","cpu");
        }
        return true;
    }

    bool CPUGatedDeltaNet::restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream)
    {
        if (shared_slots_) return materializeShared(dst_state,row);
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

    bool CPUGatedDeltaNet::restoreVerifierStateCaptureRows(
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
         * Publication is one logical transaction across the request bank.
         * Reject every invalid row before copying any slot so callers never
         * inherit a partially committed speculative timeline.
         */
        for (int request = 0; request < request_count; ++request)
        {
            const int row = host_row_indices[request];
            if (row >= verifier_state_capture_rows_ ||
                (shared_slots_ && row>=0 && (!validSharedRow(row) || row/shared_live_width_!=request)))
                return false;
        }

        if (request_count == 1)
        {
            /*
             * A one-request transaction still arrives through the grouped row
             * vector API, but its live recurrence state is the public state
             * tensor rather than an internal request bank.  Commit the selected
             * post-row snapshot directly.  This is a native byte copy only; it
             * never replays a recurrent row or changes arithmetic ordering.
             */
            const int row = host_row_indices[0];
            if (row >= 0)
            {
                if (shared_slots_) { if (!materializeShared(dst_state,row)) return false; }
                else std::memcpy(
                    dst_state,
                    verifier_state_capture_ +
                        static_cast<size_t>(row) * verifier_state_capture_size_,
                    static_cast<size_t>(verifier_state_capture_size_) * sizeof(float));
            }

            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_gdn_request_batched_state_publications",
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
            const float *source = shared_slots_ ? nullptr :
                verifier_state_capture_ + static_cast<size_t>(row) * verifier_state_capture_size_;
            if (shared_slots_) { if (!materializeShared(destination,row)) return false; }
            else std::memcpy(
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
            "cpu_gdn_request_batched_state_publications",
            1.0,
            "decode",
            "cpu",
            {{"request_count", std::to_string(request_count)},
             {"publication_policy", "request_bank_snapshot_copy"}});
        return true;
    }

    // =========================================================================
    // Scratch buffer management (grow-only, eliminates per-call allocations)
    // =========================================================================

    void CPUGatedDeltaNet::ensureScratch(int seq_len, int qk_heads, int value_heads, int d_k)
    {
        const size_t qk_total = static_cast<size_t>(seq_len) * qk_heads * d_k;
        const size_t gate_total = static_cast<size_t>(seq_len) * value_heads;

        if (q_scratch_.size() < qk_total)
            q_scratch_.resize(qk_total);
        if (k_scratch_.size() < qk_total)
            k_scratch_.resize(qk_total);
        if (gate_scratch_.size() < gate_total)
            gate_scratch_.resize(gate_total);
        if (beta_sig_scratch_.size() < gate_total)
            beta_sig_scratch_.resize(gate_total);
    }

    // =========================================================================
    // Preprocessing helpers
    // =========================================================================

    void CPUGatedDeltaNet::computeGates(
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *g_out, float *beta_sig_out,
        int seq_len, int n_heads)
    {
        for (int t = 0; t < seq_len; ++t)
        {
            for (int h = 0; h < n_heads; ++h)
            {
                const int idx = t * n_heads + h;

                const float x = alpha[idx] + dt_bias[h];
                const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
                // GGUF stores -exp(A_log), so use it directly as the decay coefficient.
                // g = -exp(A_log) * softplus(alpha + dt_bias) = stored_value * softplus(...)
                g_out[idx] = A_log[h] * sp;

                beta_sig_out[idx] = 1.0f / (1.0f + std::exp(-beta_raw[idx]));
            }
        }
    }

    // Named ISA implementations: l2normalize_vec (single vector)
    static void l2normalize_vec_scalar(float *vec, int head_dim, float eps)
    {
        float norm_sq = 0.0f;
        for (int d = 0; d < head_dim; ++d)
            norm_sq += vec[d] * vec[d];
        const float inv_norm = 1.0f / std::sqrt(norm_sq + eps);
        for (int d = 0; d < head_dim; ++d)
            vec[d] *= inv_norm;
    }

#if defined(__AVX2__)
    static void l2normalize_vec_avx2(float *vec, int head_dim, float eps)
    {
        const int hd_vec = head_dim & ~7;
        __m256 vsum = _mm256_setzero_ps();
        int d = 0;
        for (; d < hd_vec; d += 8)
        {
            __m256 vv = _mm256_loadu_ps(vec + d);
            vsum = _mm256_fmadd_ps(vv, vv, vsum);
        }
        __m128 hi = _mm256_extractf128_ps(vsum, 1);
        __m128 lo = _mm256_castps256_ps128(vsum);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        float norm_sq = _mm_cvtss_f32(lo);
        for (; d < head_dim; ++d)
            norm_sq += vec[d] * vec[d];

        const float inv_norm = 1.0f / std::sqrt(norm_sq + eps);
        const __m256 vinv = _mm256_set1_ps(inv_norm);
        d = 0;
        for (; d < hd_vec; d += 8)
            _mm256_storeu_ps(vec + d, _mm256_mul_ps(_mm256_loadu_ps(vec + d), vinv));
        for (; d < head_dim; ++d)
            vec[d] *= inv_norm;
    }
#endif

#if defined(__AVX512F__)
    static void l2normalize_vec_avx512(float *vec, int head_dim, float eps)
    {
        const int hd_vec = head_dim & ~15;
        __m512 vsum = _mm512_setzero_ps();
        int d = 0;
        for (; d < hd_vec; d += 16)
        {
            __m512 vv = _mm512_loadu_ps(vec + d);
            vsum = _mm512_fmadd_ps(vv, vv, vsum);
        }
        float norm_sq = _mm512_reduce_add_ps(vsum);
        for (; d < head_dim; ++d)
            norm_sq += vec[d] * vec[d];

        const float inv_norm = 1.0f / std::sqrt(norm_sq + eps);
        const __m512 vinv = _mm512_set1_ps(inv_norm);
        d = 0;
        for (; d < hd_vec; d += 16)
            _mm512_storeu_ps(vec + d, _mm512_mul_ps(_mm512_loadu_ps(vec + d), vinv));
        for (; d < head_dim; ++d)
            vec[d] *= inv_norm;
    }
#endif

#if LLAMINAR_COMPILED_WITH_NEON
    using neon_gdn::norm_sq_avx2_program;
    using neon_gdn::scale_rows;

    /** @brief NEON in-place L2 normalization with the AVX2 reduction program. */
    static void l2normalize_vec_neon(float *vec, int head_dim, float eps)
    {
        const float inv_norm = 1.0f / std::sqrt(norm_sq_avx2_program(vec, head_dim) + eps);
        scale_rows(vec, vec, head_dim, inv_norm);
    }
#endif

// Stubs for when ISA is unavailable at compile time
#if !defined(__AVX2__)
    static void l2normalize_vec_avx2(float *vec, int head_dim, float eps)
    {
        l2normalize_vec_scalar(vec, head_dim, eps);
    }
#endif
#if !defined(__AVX512F__)
    static void l2normalize_vec_avx512(float *vec, int head_dim, float eps)
    {
        l2normalize_vec_avx2(vec, head_dim, eps);
    }
#endif

    static inline void l2normalize_vec(float *vec, int head_dim, float eps)
    {
        ISA_DISPATCH_VOID(l2normalize_vec, vec, head_dim, eps);
    }

    void CPUGatedDeltaNet::l2normalize(float *data, int seq_len, int n_heads, int head_dim)
    {
        constexpr float eps = 1e-6f;

        for (int t = 0; t < seq_len; ++t)
        {
            for (int h = 0; h < n_heads; ++h)
            {
                float *vec = data + t * n_heads * head_dim + h * head_dim;
                l2normalize_vec(vec, head_dim, eps);
            }
        }
    }

    // =========================================================================
    // Named ISA implementations: QK preprocessing helpers
    // (shared between recurrent_step and chunk_forward)
    // =========================================================================

    // Qwen/FLA adds epsilon to squared norm; clamping the norm itself
    // changes low-magnitude Q/K values and the recurrent state. Preserve the
    // existing ISA reduction trees and fused query scaling association.
    // L2-normalize Q with fused scale, L2-normalize K (no scale)
    static void gdn_preprocess_qk_l2norm_scalar(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale, float eps)
    {
        float nq = 0.0f;
        for (int d = 0; d < dim; ++d)
            nq += q_src[d] * q_src[d];
        const float inv_q = scale / std::sqrt(nq + eps);
        for (int d = 0; d < dim; ++d)
            q_dst[d] = q_src[d] * inv_q;

        float nk = 0.0f;
        for (int d = 0; d < dim; ++d)
            nk += k_src[d] * k_src[d];
        const float inv_k = 1.0f / std::sqrt(nk + eps);
        for (int d = 0; d < dim; ++d)
            k_dst[d] = k_src[d] * inv_k;
    }

#if defined(__AVX2__)
    static void gdn_preprocess_qk_l2norm_avx2(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale, float eps)
    {
        avx2::l2norm_scale(q_src, q_dst, dim, scale, eps);
        avx2::l2norm_scale(k_src, k_dst, dim, 1.0f, eps);
    }
#endif

#if defined(__AVX512F__)
    static void gdn_preprocess_qk_l2norm_avx512(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale, float eps)
    {
        const int hd_vec = dim & ~15;
        // Q: fused L2-normalize + scale
        {
            __m512 vsum = _mm512_setzero_ps();
            int d = 0;
            for (; d < hd_vec; d += 16)
            {
                __m512 vv = _mm512_loadu_ps(q_src + d);
                vsum = _mm512_fmadd_ps(vv, vv, vsum);
            }
            float norm_sq = _mm512_reduce_add_ps(vsum);
            for (; d < dim; ++d)
                norm_sq += q_src[d] * q_src[d];
            const float inv = scale / std::sqrt(norm_sq + eps);
            const __m512 vinv = _mm512_set1_ps(inv);
            d = 0;
            for (; d < hd_vec; d += 16)
                _mm512_storeu_ps(q_dst + d,
                                 _mm512_mul_ps(_mm512_loadu_ps(q_src + d), vinv));
            for (; d < dim; ++d)
                q_dst[d] = q_src[d] * inv;
        }
        // K: L2-normalize only
        {
            __m512 vsum = _mm512_setzero_ps();
            int d = 0;
            for (; d < hd_vec; d += 16)
            {
                __m512 vv = _mm512_loadu_ps(k_src + d);
                vsum = _mm512_fmadd_ps(vv, vv, vsum);
            }
            float norm_sq = _mm512_reduce_add_ps(vsum);
            for (; d < dim; ++d)
                norm_sq += k_src[d] * k_src[d];
            const float inv = 1.0f / std::sqrt(norm_sq + eps);
            const __m512 vinv = _mm512_set1_ps(inv);
            d = 0;
            for (; d < hd_vec; d += 16)
                _mm512_storeu_ps(k_dst + d,
                                 _mm512_mul_ps(_mm512_loadu_ps(k_src + d), vinv));
            for (; d < dim; ++d)
                k_dst[d] = k_src[d] * inv;
        }
    }
#endif

#if LLAMINAR_COMPILED_WITH_NEON
    /** @brief NEON Q (fused scale) and K L2 normalization, AVX2 program. */
    static void gdn_preprocess_qk_l2norm_neon(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale, float eps)
    {
        scale_rows(q_src, q_dst, dim, scale / std::sqrt(norm_sq_avx2_program(q_src, dim) + eps));
        scale_rows(k_src, k_dst, dim, 1.0f / std::sqrt(norm_sq_avx2_program(k_src, dim) + eps));
    }
#endif

// Stubs for when ISA is unavailable at compile time
#if !defined(__AVX2__)
    static void gdn_preprocess_qk_l2norm_avx2(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale, float eps)
    {
        gdn_preprocess_qk_l2norm_scalar(q_src, k_src, q_dst, k_dst, dim, scale, eps);
    }
#endif
#if !defined(__AVX512F__)
    static void gdn_preprocess_qk_l2norm_avx512(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale, float eps)
    {
        gdn_preprocess_qk_l2norm_avx2(q_src, k_src, q_dst, k_dst, dim, scale, eps);
    }
#endif

    static inline void gdn_preprocess_qk_l2norm(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale, float eps)
    {
        ISA_DISPATCH_VOID(gdn_preprocess_qk_l2norm, q_src, k_src, q_dst, k_dst, dim, scale, eps);
    }

    // Scale Q, copy K unchanged
    static void gdn_preprocess_qk_scale_scalar(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale)
    {
        for (int d = 0; d < dim; ++d)
            q_dst[d] = q_src[d] * scale;
        std::memcpy(k_dst, k_src, dim * sizeof(float));
    }

#if defined(__AVX2__)
    static void gdn_preprocess_qk_scale_avx2(
        const float *q_src, const float * /*k_src*/,
        float *q_dst, float *k_dst,
        int dim, float scale)
    {
        avx2::copy_scale(q_dst, q_src, scale, dim);
        // k_dst filled by caller via memcpy (passed through)
        (void)k_dst;
    }
#endif

#if defined(__AVX512F__)
    static void gdn_preprocess_qk_scale_avx512(
        const float *q_src, const float * /*k_src*/,
        float *q_dst, float * /*k_dst*/,
        int dim, float scale)
    {
        const int hd_vec = dim & ~15;
        const __m512 vscale = _mm512_set1_ps(scale);
        int d = 0;
        for (; d < hd_vec; d += 16)
            _mm512_storeu_ps(q_dst + d,
                             _mm512_mul_ps(_mm512_loadu_ps(q_src + d), vscale));
        for (; d < dim; ++d)
            q_dst[d] = q_src[d] * scale;
    }
#endif

// Stubs for when ISA is unavailable at compile time
#if !defined(__AVX2__)
    static void gdn_preprocess_qk_scale_avx2(
        const float *q_src, const float * /*k_src*/,
        float *q_dst, float *k_dst,
        int dim, float scale)
    {
        (void)k_dst;
        gdn_preprocess_qk_scale_scalar(q_src, nullptr, q_dst, k_dst, dim, scale);
    }
#endif
#if !defined(__AVX512F__)
    static void gdn_preprocess_qk_scale_avx512(
        const float *q_src, const float * /*k_src*/,
        float *q_dst, float * /*k_dst*/,
        int dim, float scale)
    {
        gdn_preprocess_qk_scale_avx2(q_src, nullptr, q_dst, nullptr, dim, scale);
    }
#endif

    static inline void gdn_preprocess_qk_scale(
        const float *q_src, const float *k_src,
        float *q_dst, float *k_dst,
        int dim, float scale)
    {
        switch (activeISALevel())
        {
        case ISALevel::AVX512:
            gdn_preprocess_qk_scale_avx512(q_src, k_src, q_dst, k_dst, dim, scale);
            std::memcpy(k_dst, k_src, dim * sizeof(float));
            break;
        case ISALevel::AVX2:
            gdn_preprocess_qk_scale_avx2(q_src, k_src, q_dst, k_dst, dim, scale);
            std::memcpy(k_dst, k_src, dim * sizeof(float));
            break;
        default:
            gdn_preprocess_qk_scale_scalar(q_src, k_src, q_dst, k_dst, dim, scale);
            break;
        }
    }

    bool CPUGatedDeltaNet::recurrent_step(
        const float *q, const float *k, const float *v,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int n_heads, int d_k, int d_v, bool use_qk_l2norm)
    {
        invalidateSharedCaptureState();
        if (!q || !k || !v || !alpha || !beta_raw || !A_log || !dt_bias || !output || !state ||
            n_heads <= 0 || d_k <= 0 || d_v <= 0 || d_k > 512 || d_v > 512)
            return false;
        const CPUGDNStateLayout layout(n_heads, d_k, d_v);
        if (!layout.valid(state)) return false;
        const bool capture = verifier_state_capture_ != nullptr;
        if (capture && (!shared_slots_ || verifier_state_capture_!=shared_slots_))
            throw std::invalid_argument("CPU GDN production verifier requires bound shared epoch slots; dense snapshots require explicit serialization API");
        if (capture && (verifier_state_capture_rows_ < 1 || verifier_state_capture_size_ < layout.floats() ||
            byteRangesOverlap(state, static_cast<size_t>(layout.floats()) * sizeof(float),
                verifier_state_capture_, shared_slot_floats_ * sizeof(float))))
            return false;
        if (capture && !prepareShared(1,1,n_heads,d_k,d_v)) return false;
        PerfStatsCollector::addCounter("kernel", "cpu_gdn_epoch_readout_rows",
            static_cast<double>(n_heads), "recurrence", "cpu");
        const float scale = 1.0f / std::sqrt(static_cast<float>(d_k));
        const bool observe_epoch = beginEpochCounterObservations();
        auto &observations = epoch_counter_observations_;
        // Each member keeps its returned local choice through publication;
        // subsequent collector reloads cannot change workshare control flow.
        const auto advance_head = [&](int h) -> CPUFixedEpochObservations
        {
                alignas(64) float query[512], key[512];
                if (use_qk_l2norm)
                    gdn_preprocess_qk_l2norm(q + h*d_k, k + h*d_k, query, key, d_k, scale, 1e-6f);
                else gdn_preprocess_qk_scale(q + h*d_k, k + h*d_k, query, key, d_k, scale);
                const float x = alpha[h] + dt_bias[h];
                const float decay = std::exp(A_log[h] * (x > 20.0f ? x : std::log1p(std::exp(x))));
                const float beta = 1.0f / (1.0f + std::exp(-beta_raw[h]));
                float *initial = state + static_cast<size_t>(h) * layout.headFloats();
                if (capture)
                {
                    CPUSharedGDNSnapshots shared(layout,shared_slots_+static_cast<size_t>(h)*CPUSharedGDNSnapshots::headFloats(layout,shared_width_),shared_width_);
                    return cpu_gdn_epoch::runShared(layout,initial,query,key,v+h*d_v,&decay,&beta,
                        1,d_k,d_v,1,output+h*d_v,d_v,shared);
                }
                else
                    return cpu_gdn_epoch::run(layout,initial,initial,query,key,v+h*d_v,
                        &decay,&beta,1,d_k,d_v,1,output+h*d_v,d_v);
        };
        auto work = [&]()
        {
            if (observe_epoch)
            {
#pragma omp for schedule(static) reduction(cpu_gdn_epoch_observations : observations)
                for (int h = 0; h < n_heads; ++h)
                    observations += advance_head(h);
            }
            else
            {
#pragma omp for schedule(static)
                for (int h = 0; h < n_heads; ++h)
                    (void)advance_head(h);
            }
        };
        OMP_WORKSHARE_REGION(work);
        if (observe_epoch) OMP_SINGLE([&]() { publishEpochCounterObservations(d_k, d_v); });
        if (capture)
        {
            shared_valid_ = true;
            shared_preserved_initial_bank_ = state;
            shared_preserved_slots_ = shared_slots_;
        }
        return true;
    }

    bool CPUGatedDeltaNet::chunk_forward(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int seq_len, int n_heads, int d_k, int d_v,
        int chunk_size, bool use_qk_l2norm)
    {
        invalidateSharedCaptureState();
        if (n_heads <= 0 || d_k <= 0 || d_v <= 0 || d_k > 512 || d_v > 512)
            return false;
        const int state_floats = CPUGDNStateLayout(n_heads, d_k, d_v).floats();
        if (verifier_state_capture_ && (!shared_slots_ || verifier_state_capture_!=shared_slots_))
            throw std::invalid_argument("CPU GDN production verifier requires bound shared epoch slots; dense snapshots require explicit serialization API");
        if (verifier_state_capture_ &&
            (verifier_state_capture_rows_ < seq_len || verifier_state_capture_size_ < state_floats))
            return false;
        float *state_snapshots = nullptr;
        int snapshot_stride_floats = 0;
        int max_snapshot_rows = 0;
        if (verifier_state_capture_ &&
            verifier_state_capture_rows_ > 0 &&
            verifier_state_capture_size_ >= state_floats)
        {
            state_snapshots = verifier_state_capture_;
            snapshot_stride_floats = verifier_state_capture_size_;
            max_snapshot_rows = verifier_state_capture_rows_;
        }
        const ChunkInputView input{
            .q = Q,
            .k = K,
            .v = V,
            .q_row_stride = n_heads * d_k,
            .k_row_stride = n_heads * d_k,
            .v_row_stride = n_heads * d_v,
            .n_k_heads = n_heads,
            .global_v_head_offset = 0,
            .layout_name = "separate_qkv"};
        return chunkForwardImpl(
            input, alpha, beta_raw, A_log, dt_bias, output, state,
            seq_len, n_heads, d_k, d_v, chunk_size, use_qk_l2norm,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            state_snapshots
                ? InputStateDisposition::PreserveInitialState
                : InputStateDisposition::PublishTerminalState);
    }

    bool CPUGatedDeltaNet::chunkForwardMergedQKV(
        const float *merged_qkv, int qkv_stride,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
        int global_v_head_offset, int chunk_size,
        bool use_qk_l2norm)
    {
        invalidateSharedCaptureState();
        if (!merged_qkv || seq_len <= 0 || n_k_heads <= 0 ||
            n_heads <= 0 || d_k <= 0 || d_v <= 0)
        {
            return false;
        }

        const int q_src_dim = n_k_heads * d_k;
        const int k_src_dim = n_k_heads * d_k;
        const int v_dim = n_heads * d_v;
        if (qkv_stride < q_src_dim + k_src_dim + v_dim)
            return false;

        if (n_heads <= 0 || d_k <= 0 || d_v <= 0 || d_k > 512 || d_v > 512)
            return false;
        const int state_floats = CPUGDNStateLayout(n_heads, d_k, d_v).floats();
        if (verifier_state_capture_ && (!shared_slots_ || verifier_state_capture_!=shared_slots_))
            throw std::invalid_argument("CPU GDN production verifier requires bound shared epoch slots; dense snapshots require explicit serialization API");
        if (verifier_state_capture_ &&
            (verifier_state_capture_rows_ < seq_len || verifier_state_capture_size_ < state_floats))
            return false;
        float *state_snapshots = nullptr;
        int snapshot_stride_floats = 0;
        int max_snapshot_rows = 0;
        if (verifier_state_capture_ &&
            verifier_state_capture_rows_ > 0 &&
            verifier_state_capture_size_ >= state_floats)
        {
            state_snapshots = verifier_state_capture_;
            snapshot_stride_floats = verifier_state_capture_size_;
            max_snapshot_rows = verifier_state_capture_rows_;
        }

        if (state_snapshots)
        {
            return chunkForwardMergedQKVWithStateSnapshots(
                merged_qkv, qkv_stride,
                alpha, beta_raw, A_log, dt_bias,
                output, state,
                seq_len, n_k_heads, n_heads, d_k, d_v,
                global_v_head_offset, chunk_size, use_qk_l2norm,
                state_snapshots, snapshot_stride_floats,
                max_snapshot_rows);
        }

        const ChunkInputView input{
            .q = merged_qkv,
            .k = merged_qkv + q_src_dim,
            .v = merged_qkv + q_src_dim + k_src_dim,
            .q_row_stride = qkv_stride,
            .k_row_stride = qkv_stride,
            .v_row_stride = qkv_stride,
            .n_k_heads = n_k_heads,
            .global_v_head_offset = global_v_head_offset,
            .layout_name = "merged_qkv"};
        return chunkForwardImpl(
            input, alpha, beta_raw, A_log, dt_bias, output, state,
            seq_len, n_heads, d_k, d_v, chunk_size, use_qk_l2norm,
            state_snapshots, snapshot_stride_floats, max_snapshot_rows,
            InputStateDisposition::PublishTerminalState);
    }

    bool CPUGatedDeltaNet::chunkForwardWithStateSnapshots(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int seq_len, int n_heads, int d_k, int d_v,
        int chunk_size, bool use_qk_l2norm,
        float *state_snapshots, int snapshot_stride_floats,
        int max_snapshot_rows)
    {
        const ChunkInputView input{
            .q = Q,
            .k = K,
            .v = V,
            .q_row_stride = n_heads * d_k,
            .k_row_stride = n_heads * d_k,
            .v_row_stride = n_heads * d_v,
            .n_k_heads = n_heads,
            .global_v_head_offset = 0,
            .layout_name = "separate_qkv"};
        return chunkForwardImpl(
            input, alpha, beta_raw, A_log, dt_bias, output, state,
            seq_len, n_heads, d_k, d_v, chunk_size, use_qk_l2norm,
            state_snapshots, snapshot_stride_floats, max_snapshot_rows,
            InputStateDisposition::PublishTerminalState);
    }

    bool CPUGatedDeltaNet::restoreStateFromSnapshot(
        float *state, const float *state_snapshots,
        int snapshot_row, int snapshot_stride_floats,
        int state_floats, void *stream)
    {
        (void)stream;
        if (shared_slots_ && state_snapshots==shared_slots_) return materializeShared(state,snapshot_row);
        if (!state || !state_snapshots || snapshot_row < 0 ||
            snapshot_stride_floats < state_floats || state_floats < 0)
            return false;

        std::memcpy(state,
                    state_snapshots + static_cast<size_t>(snapshot_row) * snapshot_stride_floats,
                    static_cast<size_t>(state_floats) * sizeof(float));
        return true;
    }

    bool CPUGatedDeltaNet::chunkForwardMergedQKVWithStateSnapshots(
        const float *merged_qkv, int qkv_stride,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
        int global_v_head_offset, int chunk_size, bool use_qk_l2norm,
        float *state_snapshots, int snapshot_stride_floats,
        int max_snapshot_rows)
    {
        if (!merged_qkv || seq_len <= 0 || n_k_heads <= 0 ||
            n_heads <= 0 || d_k <= 0 || d_v <= 0)
        {
            return false;
        }

        const int q_src_dim = n_k_heads * d_k;
        const int k_src_dim = n_k_heads * d_k;
        const int v_dim = n_heads * d_v;
        if (qkv_stride < q_src_dim + k_src_dim + v_dim)
            return false;

        /*
         * Snapshot publication is an output contract, not a distinct recurrence
         * algorithm.  Use the same source view and kernel as ordinary M=1 decode
         * so grouped verifier rows cannot drift into a second arithmetic path.
         */
        const ChunkInputView input{
            .q = merged_qkv,
            .k = merged_qkv + q_src_dim,
            .v = merged_qkv + q_src_dim + k_src_dim,
            .q_row_stride = qkv_stride,
            .k_row_stride = qkv_stride,
            .v_row_stride = qkv_stride,
            .n_k_heads = n_k_heads,
            .global_v_head_offset = global_v_head_offset,
            .layout_name = "merged_qkv"};
        return chunkForwardImpl(
            input, alpha, beta_raw, A_log, dt_bias, output, state,
            seq_len, n_heads, d_k, d_v, chunk_size, use_qk_l2norm,
            state_snapshots, snapshot_stride_floats, max_snapshot_rows,
            InputStateDisposition::PreserveInitialState);
    }

    template <typename RowAccessor>
    bool CPUGatedDeltaNet::chunkForwardBatchedDecodeEquivalentRows(
        RowAccessor &&row_accessor, int value_row_stride,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias, float *output, float *state,
        int seq_len, int request_count, int request_seq_len,
        int n_heads, int d_k, int d_v, bool use_qk_l2norm,
        const int *host_request_seq_lens)
    {
        invalidateSharedCaptureState();
        if (!alpha || !beta_raw || !A_log || !dt_bias || !output || !state || !host_request_seq_lens ||
            request_count <= 0 || request_seq_len <= 0 || n_heads <= 0 || d_k <= 0 || d_v <= 0 ||
            d_k > 512 || d_v > 512 || request_seq_len > std::numeric_limits<int>::max()/request_count ||
            seq_len != request_count * request_seq_len)
            return false;
        const CPUGDNStateLayout layout(n_heads, d_k, d_v);
        if (!layout.valid(state) || layout.floats() > std::numeric_limits<int>::max()/request_count ||
            n_heads > std::numeric_limits<int>::max()/request_count) return false;
        int64_t live_rows = 0;
        for (int request = 0; request < request_count; ++request)
        {
            if (host_request_seq_lens[request] < 0 || host_request_seq_lens[request] > request_seq_len) return false;
            live_rows += host_request_seq_lens[request];
        }
        if (verifier_state_capture_ && shared_slots_ &&
            byteRangesOverlap(state,static_cast<size_t>(layout.floats())*sizeof(float),shared_slots_,shared_slot_floats_*sizeof(float))) return false;
        if (!ensureRequestStateBank(request_count, layout.floats(), state)) return false;
        for (int request = 0; request < request_count; ++request)
            if (!layout.valid(request_state_bank_.data() + static_cast<size_t>(request)*layout.floats())) return false;
        const bool capture = verifier_state_capture_ != nullptr;
        if (capture && (!shared_slots_ || verifier_state_capture_!=shared_slots_))
            throw std::invalid_argument("CPU GDN production verifier requires bound shared epoch slots; dense snapshots require explicit serialization API");
        if (capture && (verifier_state_capture_rows_ < seq_len || verifier_state_capture_size_ < layout.floats())) return false;
        const bool shared_capture=capture && shared_slots_;
        if (shared_capture && !prepareShared(request_count,request_seq_len,n_heads,d_k,d_v)) return false;
        ensureScratch(seq_len, n_heads, n_heads, d_k);
        const int qk_stride = n_heads*d_k, output_stride = n_heads*d_v;
        const float scale = 1.0f/std::sqrt(static_cast<float>(d_k));
        std::atomic<bool> failed{false};
        PerfStatsCollector::addCounter("kernel", "cpu_gdn_epoch_readout_rows",
            static_cast<double>(live_rows*n_heads), "recurrence", "cpu");
        PerfStatsCollector::addCounter("kernel", "cpu_gdn_request_batched_grouped_calls", 1.0,
            "prefill", "cpu", {{"request_count", std::to_string(request_count)},
            {"request_row_width", std::to_string(request_seq_len)}, {"execution_policy", "request_head_fixed_epoch"}});
        const bool observe_epoch = beginEpochCounterObservations();
        auto &observations = epoch_counter_observations_;
        // Each member keeps its returned local choice through publication;
        // subsequent collector reloads cannot change workshare control flow.
        const auto advance_head = [&](int task) -> CPUFixedEpochObservations
        {
                if (failed.load(std::memory_order_relaxed)) return CPUFixedEpochObservations{};
                const int request=task/n_heads,head=task%n_heads,rows=host_request_seq_lens[request];
                const size_t first=static_cast<size_t>(request)*request_seq_len;
                float *initial=request_state_bank_.data()+static_cast<size_t>(request)*layout.floats()+static_cast<size_t>(head)*layout.headFloats();
                if (shared_capture && rows==0) {
                    const size_t span=CPUSharedGDNSnapshots::headFloats(layout,shared_width_);
                    CPUSharedGDNSnapshots(layout,shared_slots_+static_cast<size_t>(task)*span,shared_width_).retire();
                }
                CPUFixedEpochObservations observed{};
                if (rows > 0)
                {
                    const float *q=nullptr,*k=nullptr,*v=nullptr;
                    row_accessor(request,0,head,q,k,v);
                    const float *prepared_q=q_scratch_.data()+first*qk_stride+head*d_k;
                    const float *prepared_k=k_scratch_.data()+first*qk_stride+head*d_k;
                    float *out=output+first*output_stride+head*d_v;
                    if (shared_capture)
                    {
                        CPUSharedGDNSnapshots shared(layout,shared_slots_+static_cast<size_t>(task)*CPUSharedGDNSnapshots::headFloats(layout,shared_width_),shared_width_);
                        observed = cpu_gdn_epoch::runShared(layout,initial,prepared_q,prepared_k,v,
                            gate_scratch_.data()+first*n_heads+head,beta_sig_scratch_.data()+first*n_heads+head,
                            rows,qk_stride,value_row_stride,n_heads,out,output_stride,shared);
                    }
                    else
                        observed = cpu_gdn_epoch::run(layout,initial,initial,prepared_q,prepared_k,v,
                            gate_scratch_.data()+first*n_heads+head,beta_sig_scratch_.data()+first*n_heads+head,
                            rows,qk_stride,value_row_stride,n_heads,out,output_stride);
                }
                for (int row=rows;row<request_seq_len;++row)
                {
                    std::fill_n(output+(first+row)*output_stride+head*d_v,d_v,0.0f);
                }
                return observed;
        };
        auto work = [&]()
        {
#pragma omp for schedule(static)
            for (int flat = 0; flat < seq_len; ++flat)
            {
                const int request = flat/request_seq_len, row = flat%request_seq_len;
                if (row >= host_request_seq_lens[request]) continue;
                for (int head = 0; head < n_heads; ++head)
                {
                    const float *q=nullptr,*k=nullptr,*v=nullptr;
                    row_accessor(request,row,head,q,k,v);
                    if (!q || !k || !v) { failed.store(true, std::memory_order_relaxed); continue; }
                    float *qd=q_scratch_.data()+static_cast<size_t>(flat)*qk_stride+head*d_k;
                    float *kd=k_scratch_.data()+static_cast<size_t>(flat)*qk_stride+head*d_k;
                    if (use_qk_l2norm) gdn_preprocess_qk_l2norm(q,k,qd,kd,d_k,scale,1e-6f);
                    else gdn_preprocess_qk_scale(q,k,qd,kd,d_k,scale);
                    const size_t index=static_cast<size_t>(flat)*n_heads+head;
                    const float x=alpha[index]+dt_bias[head];
                    gate_scratch_[index]=std::exp(A_log[head]*(x>20.0f ? x : std::log1p(std::exp(x))));
                    beta_sig_scratch_[index]=1.0f/(1.0f+std::exp(-beta_raw[index]));
                }
            }
            if (observe_epoch)
            {
#pragma omp for schedule(static) reduction(cpu_gdn_epoch_observations : observations)
                for (int task = 0; task < request_count*n_heads; ++task)
                    observations += advance_head(task);
            }
            else
            {
#pragma omp for schedule(static)
                for (int task = 0; task < request_count*n_heads; ++task)
                    (void)advance_head(task);
            }
        };
        OMP_WORKSHARE_REGION(work);
        if (observe_epoch) OMP_SINGLE([&]() { publishEpochCounterObservations(d_k, d_v); });
        if (failed.load(std::memory_order_relaxed)) return false;
        if (shared_capture)
        {
            shared_valid_ = true;
            shared_preserved_initial_bank_ = request_state_bank_.data();
            shared_preserved_slots_ = shared_slots_;
        }
        if (!capture) std::memcpy(state,request_state_bank_.data(),static_cast<size_t>(layout.floats())*sizeof(float));
        return true;
    }

    bool CPUGatedDeltaNet::chunkForwardBatchedRequestsWithHostSeqLens(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int seq_len, int request_count, int request_seq_len,
        int n_heads, int d_k, int d_v,
        int chunk_size, bool use_qk_l2norm,
        const int *host_request_seq_lens)
    {
        (void)chunk_size;
        if (!Q || !K || !V)
            return false;

        const int qk_stride = n_heads * d_k;
        const int v_stride = n_heads * d_v;
        auto contiguous_rows =
            [=](int request, int row, int head,
                const float *&q_row,
                const float *&k_row,
                const float *&v_row)
        {
            const int flat_row = request * request_seq_len + row;
            q_row = Q + static_cast<size_t>(flat_row) * qk_stride + head * d_k;
            k_row = K + static_cast<size_t>(flat_row) * qk_stride + head * d_k;
            v_row = V + static_cast<size_t>(flat_row) * v_stride + head * d_v;
        };
        return chunkForwardBatchedDecodeEquivalentRows(
            contiguous_rows, v_stride,
            alpha, beta_raw, A_log, dt_bias, output, state,
            seq_len, request_count, request_seq_len,
            n_heads, d_k, d_v, use_qk_l2norm,
            host_request_seq_lens);
    }

    bool CPUGatedDeltaNet::chunkForwardBatchedMergedQKVWithHostSeqLens(
        const float *merged_qkv, int qkv_stride,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int seq_len, int request_count, int request_seq_len,
        int n_k_heads, int n_heads, int d_k, int d_v,
        int global_v_head_offset, bool use_qk_l2norm,
        const int *host_request_seq_lens)
    {
        if (!merged_qkv || n_k_heads <= 0 || n_heads <= 0 ||
            d_k <= 0 || d_v <= 0)
        {
            return false;
        }
        const int q_src_dim = n_k_heads * d_k;
        const int k_src_dim = n_k_heads * d_k;
        const int v_dim = n_heads * d_v;
        if (qkv_stride < q_src_dim + k_src_dim + v_dim)
            return false;

        auto merged_rows =
            [=](int request, int row, int head,
                const float *&q_row,
                const float *&k_row,
                const float *&v_row)
        {
            int qk_head = (head + global_v_head_offset) % n_k_heads;
            if (qk_head < 0)
                qk_head += n_k_heads;
            const int flat_row = request * request_seq_len + row;
            const float *source =
                merged_qkv + static_cast<size_t>(flat_row) * qkv_stride;
            q_row = source + static_cast<size_t>(qk_head) * d_k;
            k_row = source + q_src_dim + static_cast<size_t>(qk_head) * d_k;
            v_row = source + q_src_dim + k_src_dim +
                    static_cast<size_t>(head) * d_v;
        };
        return chunkForwardBatchedDecodeEquivalentRows(
            merged_rows, qkv_stride,
            alpha, beta_raw, A_log, dt_bias, output, state,
            seq_len, request_count, request_seq_len,
            n_heads, d_k, d_v, use_qk_l2norm,
            host_request_seq_lens);
    }

    bool CPUGatedDeltaNet::chunkForwardImpl(
        const ChunkInputView &input,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int seq_len, int n_heads, int d_k, int d_v,
        int /*chunk_size*/, bool use_qk_l2norm,
        float *state_snapshots, int snapshot_stride_floats,
        int max_snapshot_rows,
        InputStateDisposition input_state_disposition)
    {
        invalidateSharedCaptureState();
        if (!input.q || !input.k || !input.v || !input.layout_name ||
            input.q_row_stride <= 0 || input.k_row_stride <= 0 ||
            input.v_row_stride <= 0 || input.n_k_heads <= 0 ||
            !alpha || !beta_raw || !A_log || !dt_bias || !output || !state ||
            seq_len <= 0 || n_heads <= 0 || d_k <= 0 || d_v <= 0 ||
            d_k > 512 || d_v > 512)
        {
            return false;
        }

        const CPUGDNStateLayout layout(n_heads, d_k, d_v);
        const size_t state_floats_wide = layout.floats();
        if (!layout.valid(state)) return false;
        if (state_floats_wide >
            static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            return false;
        }
        const int state_floats = static_cast<int>(state_floats_wide);
        const bool capture_state_snapshots = state_snapshots != nullptr;
        const bool shared_capture = capture_state_snapshots && state_snapshots==shared_slots_;
        if (shared_capture) invalidateSharedCaptureState();
        if (capture_state_snapshots &&
            (snapshot_stride_floats < state_floats ||
             max_snapshot_rows < seq_len))
        {
            return false;
        }
        if (!capture_state_snapshots &&
            input_state_disposition == InputStateDisposition::PreserveInitialState)
        {
            return false;
        }
        if (capture_state_snapshots)
        {
            const size_t preceding_snapshot_rows =
                static_cast<size_t>(seq_len - 1);
            const size_t snapshot_stride =
                static_cast<size_t>(snapshot_stride_floats);
            if (preceding_snapshot_rows >
                (std::numeric_limits<size_t>::max() - state_floats_wide) /
                    snapshot_stride)
            {
                return false;
            }
            const size_t snapshot_span_floats =
                shared_capture ? shared_slot_floats_ : preceding_snapshot_rows * snapshot_stride + state_floats_wide;
            if (state_floats_wide >
                    std::numeric_limits<size_t>::max() / sizeof(float) ||
                snapshot_span_floats >
                    std::numeric_limits<size_t>::max() / sizeof(float) ||
                byteRangesOverlap(
                    state,
                    state_floats_wide * sizeof(float),
                    state_snapshots,
                    snapshot_span_floats * sizeof(float)))
            {
                return false;
            }
        }

        if (shared_capture && !prepareShared(1,seq_len,n_heads,d_k,d_v)) return false;
        const int prepared_qk_heads = std::min(input.n_k_heads, n_heads);
        ensureScratch(seq_len, prepared_qk_heads, n_heads, d_k);
        const bool use_v_slice_parallel =
            !capture_state_snapshots &&
            seq_len >= 16 &&
            d_k <= cpu_gdn_epoch::kMaxValueSliceKeyWidth &&
            d_v >= 128 &&
            (d_v % 64) == 0;
        const int prefill_max_epochs = (seq_len + CPUGDNStateLayout::kPeriod - 1) / CPUGDNStateLayout::kPeriod + 1;
        if (use_v_slice_parallel)
        {
            const size_t x_need = static_cast<size_t>(n_heads) * static_cast<size_t>(seq_len) * static_cast<size_t>(d_k);
            const size_t c_need = static_cast<size_t>(n_heads) * static_cast<size_t>(seq_len) * static_cast<size_t>(CPUGDNStateLayout::kPeriod);
            const size_t f_need = static_cast<size_t>(n_heads) * static_cast<size_t>(prefill_max_epochs);
            if (prefill_x_scratch_.size() < x_need) prefill_x_scratch_.resize(x_need);
            if (prefill_coeff_scratch_.size() < c_need) prefill_coeff_scratch_.resize(c_need);
            if (prefill_subnormal_flags_.size() < f_need) prefill_subnormal_flags_.resize(f_need);
        }

        PerfStatsCollector::addCounter("kernel", "cpu_gdn_epoch_readout_rows",
            static_cast<double>(seq_len * n_heads), "recurrence", "cpu");

        const float scale_val = 1.0f / std::sqrt(static_cast<float>(d_k));
        constexpr float l2_eps = 1e-6f;

        // One producer publishes each distinct normalized Q/K pair. All value
        // heads with that source read the same immutable pair after the team join.
        const int qk_stride = prepared_qk_heads * d_k;
        const int v_stride = n_heads * d_v;

        const int active_or_requested_workers = omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads();
        const int whole_head_worker_count = std::min(active_or_requested_workers, n_heads);

        if (capture_state_snapshots)
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_gdn_grouped_verifier_recurrence_calls",
                1.0,
                "verifier",
                "cpu",
                {{"verifier_rows", std::to_string(seq_len)},
                 {"n_heads", std::to_string(n_heads)},
                 {"d_k", std::to_string(d_k)},
                 {"d_v", std::to_string(d_v)},
                 {"snapshot_rows", std::to_string(seq_len)},
                 {"input_layout", input.layout_name},
                 {"parallel_axis", "independent_epoch_heads"},
                 {"active_or_requested_workers", std::to_string(active_or_requested_workers)},
                 {"whole_head_worker_count", std::to_string(whole_head_worker_count)},
                 {"execution_policy", "fixed_epoch_shared_checkpoint"},
                 {"kernel_variant", "epoch8_backward_shared_prefix"},
                 {"snapshot_materialization", shared_capture ? "shared_epoch_checkpoint_raw_log" : "explicit_dense_serialization"},
                 {"arithmetic_order", "serial_decode_per_head"}});
        }
        else
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_gdn_prefill_recurrence_calls",
                1.0,
                seq_len == 1 ? "decode" : "prefill",
                "cpu",
                {{"rows", std::to_string(seq_len)},
                 {"n_heads", std::to_string(n_heads)},
                 {"d_k", std::to_string(d_k)},
                 {"d_v", std::to_string(d_v)},
                 {"input_layout", input.layout_name},
                 {"parallel_axis", "independent_epoch_heads"},
                 {"active_or_requested_workers", std::to_string(active_or_requested_workers)},
                 {"whole_head_worker_count", std::to_string(whole_head_worker_count)},
                 {"arithmetic_order", "serial_decode_per_head"}});
        }

        const bool observe_epoch = beginEpochCounterObservations();
        auto &observations = epoch_counter_observations_;
        // Each member keeps its returned local choice through publication;
        // subsequent collector reloads cannot change workshare control flow.
        const auto advance_head = [&](int head) -> CPUFixedEpochObservations
        {
                const size_t offset = static_cast<size_t>(head) * layout.headFloats();
                const int prepared_offset = (head % prepared_qk_heads) * d_k;
                const float *prepared_q = q_scratch_.data() + prepared_offset;
                const float *prepared_k = k_scratch_.data() + prepared_offset;
                float *initial = state + offset;
                float *snapshots = capture_state_snapshots && !shared_capture ? state_snapshots + offset : nullptr;
                if (shared_capture)
                {
                    CPUSharedGDNSnapshots shared(layout,shared_slots_+static_cast<size_t>(head)*CPUSharedGDNSnapshots::headFloats(layout,shared_width_),shared_width_);
                    const auto observed = cpu_gdn_epoch::runShared(layout,initial,
                        prepared_q,prepared_k,input.v+head*d_v,
                        gate_scratch_.data()+head,beta_sig_scratch_.data()+head,
                        seq_len,qk_stride,input.v_row_stride,n_heads,output+head*d_v,v_stride,shared);
                    if (input_state_disposition==InputStateDisposition::PublishTerminalState)
                        shared.materialize(seq_len-1,initial);
                    return observed;
                }
                else
                {
                    float *working=capture_state_snapshots
                        ? snapshots+static_cast<size_t>(seq_len-1)*snapshot_stride_floats : initial;
                    const auto observed = cpu_gdn_epoch::run(layout,initial,working,
                        prepared_q,prepared_k,input.v+head*d_v,
                        gate_scratch_.data()+head,beta_sig_scratch_.data()+head,
                        seq_len,qk_stride,input.v_row_stride,n_heads,output+head*d_v,v_stride,
                        snapshots,snapshot_stride_floats);
                    if (capture_state_snapshots && input_state_disposition==InputStateDisposition::PublishTerminalState)
                        std::memcpy(initial,working,static_cast<size_t>(layout.headFloats())*sizeof(float));
                    return observed;
                }
        };
        auto do_work = [&]()
        {
        // ── Phase 1: Parallel preprocessing (across tokens) ──────────
#pragma omp for schedule(static)
            for (int t = 0; t < seq_len; ++t)
            {
                for (int head = 0; head < prepared_qk_heads; ++head)
                {
                    const size_t qk_off = static_cast<size_t>(t) * qk_stride + head * d_k;
                    float *q_dst = q_scratch_.data() + qk_off;
                    float *k_dst = k_scratch_.data() + qk_off;
                    int source_head = static_cast<int>(
                        (static_cast<int64_t>(head) + input.global_v_head_offset) % input.n_k_heads);
                    if (source_head < 0)
                        source_head += input.n_k_heads;
                    const float *q_src = input.q + static_cast<size_t>(t) * input.q_row_stride +
                        static_cast<size_t>(source_head) * d_k;
                    const float *k_src = input.k + static_cast<size_t>(t) * input.k_row_stride +
                        static_cast<size_t>(source_head) * d_k;
                    if (use_qk_l2norm)
                        gdn_preprocess_qk_l2norm(q_src, k_src, q_dst, k_dst, d_k, scale_val, l2_eps);
                    else
                        gdn_preprocess_qk_scale(q_src, k_src, q_dst, k_dst, d_k, scale_val);
                }

                for (int h = 0; h < n_heads; ++h)
                {
                    // Compute the exact decode gate expressions while tokens
                    // are already distributed across the OpenMP team. The old
                    // AVX fast-exp batch changed arithmetic between prefill and
                    // decode; keeping these canonical expressions here both
                    // preserves parallelism and removes a second head traversal.
                    const int gi = t * n_heads + h;
                    const float x = alpha[gi] + dt_bias[h];
                    const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
                    gate_scratch_[gi] = std::exp(A_log[h] * sp);
                    beta_sig_scratch_[gi] =
                        1.0f / (1.0f + std::exp(-beta_raw[gi]));

                    // Projection owns and overwrites every live output value.
                }

            }
            // implicit barrier between omp-for regions

            // Each head owns one canonical checkpoint and ordered raw log.
            // Groups share checkpoint actions; only fixed epoch boundaries flush.
            // Precompute per-head contracted epoch queries once across all value slices,
            // then split each head into core-private L1d value slices with zero-trap
            // FP64-exact subnormal acceleration on AVX-512.
            if (use_v_slice_parallel)
            {
                const int max_epochs = prefill_max_epochs;
                float *const pre_x_base = prefill_x_scratch_.data();
                float *const pre_c_base = prefill_coeff_scratch_.data();
                uint8_t *const pre_f_base = prefill_subnormal_flags_.data();
                const int total_epoch_tasks = n_heads * max_epochs;

                // Phase 1b: Precompute contracted queries (x, coefficients) and subnormal risk
                // ONCE per (head, epoch) across all workers (eliminates 4x redundant contractQueries
                // across value slices and runs all 8 epoch rows in one SIMD pass).
#pragma omp for schedule(static)
                for (int et = 0; et < total_epoch_tasks; ++et)
                {
                    const int head = et / max_epochs;
                    const int e = et % max_epochs;
                    const float *head_state = state + static_cast<size_t>(head) * layout.headFloats();
                    const int init_phase = static_cast<int>(head_state[0]);
                    const int first_epoch_cap = CPUGDNStateLayout::kPeriod - init_phase;
                    const int epoch_first = (e == 0) ? 0 : (first_epoch_cap + (e - 1) * CPUGDNStateLayout::kPeriod);
                    if (epoch_first >= seq_len)
                        continue;
                    const int epoch_phase = (e == 0) ? init_phase : 0;
                    const int epoch_len = std::min(seq_len - epoch_first, CPUGDNStateLayout::kPeriod - epoch_phase);
                    const int prepared_offset = (head % prepared_qk_heads) * d_k;
                    const float *prepared_q = q_scratch_.data() + prepared_offset;
                    const float *prepared_k = k_scratch_.data() + prepared_offset;
                    const float *k_rows[CPUGDNStateLayout::kPeriod];
                    float decays[CPUGDNStateLayout::kPeriod];
                    float betas[CPUGDNStateLayout::kPeriod];
                    for (int p = 0; p < epoch_phase; ++p)
                    {
                        const float *rec = layout.record(head_state, p);
                        k_rows[p] = rec;
                        decays[p] = rec[d_k + d_v];
                        betas[p] = rec[d_k + d_v + 1];
                    }
                    for (int r = 0; r < epoch_len; ++r)
                    {
                        const int row = epoch_first + r;
                        const int p = epoch_phase + r;
                        k_rows[p] = prepared_k + static_cast<size_t>(row) * qk_stride;
                        decays[p] = gate_scratch_[static_cast<size_t>(row) * n_heads + head];
                        betas[p] = beta_sig_scratch_[static_cast<size_t>(row) * n_heads + head];
                    }
                    double prod_d = 1.0;
                    bool tiny_d = false;
                    const int total_p = epoch_phase + epoch_len;
                    for (int p = 0; p < total_p; ++p)
                    {
                        const double dp = static_cast<double>(decays[p]);
                        if (dp > 0.0)
                        {
                            prod_d *= dp;
                            if (dp < 0x1p-30)
                                tiny_d = true;
                        }
                    }
                    uint8_t decay_drop = 0u;
                    if (tiny_d || prod_d < 0x1p-200)
                    {
                        decay_drop = 255u;
                    }
                    else if (prod_d < 1.0)
                    {
                        std::uint64_t bits = 0;
                        std::memcpy(&bits, &prod_d, sizeof(bits));
                        const int exp2 = static_cast<int>((bits >> 52) & 0x7FFu) - 1023;
                        const int drop = std::clamp(-exp2 + 1, 0, 254);
                        decay_drop = static_cast<uint8_t>(drop);
                    }
                    const bool query_subnormal_risk = (decay_drop >= 80u);
                    pre_f_base[static_cast<size_t>(head) * max_epochs + e] = decay_drop;
                    float *x_dst = pre_x_base + (static_cast<size_t>(head) * seq_len + epoch_first) * d_k;
                    float *c_dst = pre_c_base + (static_cast<size_t>(head) * seq_len + epoch_first) * CPUGDNStateLayout::kPeriod;
                    cpu_gdn_epoch::contractEpochQueries(
                        d_k, k_rows, decays, betas,
                        prepared_q + static_cast<size_t>(epoch_first) * qk_stride, qk_stride,
                        epoch_phase, epoch_len, x_dst, c_dst, query_subnormal_risk);
                }
                // Implicit barrier above publishes pre_x_base, pre_c_base, and pre_f_base.

                // Build an LPT-ordered slice list: subnormal-risk heads run FIRST with adaptive
                // column width (8-col when 1 head is subnormal; 16-col when >=2 heads are subnormal
                // for 2-ZMM flushTileSubnormalSafe<2> ILP); ordinary heads derive `normal_cols`
                // dynamically from runtime private L1d (`d_k * cols * sizeof(float) <= 40%` of L1d)
                // so slice_matrix fits comfortably in L1d across 32/48/64 KiB cores.
                struct VSliceTask { int head; int v_begin; int v_end; bool is_first_slice; };
                thread_local std::vector<VSliceTask> slice_tasks;
                slice_tasks.clear();
                const auto &cache_obs = cpu_cache_observation();
                const size_t raw_l1d = cache_obs.private_l1d_bytes
                    ? static_cast<size_t>(cache_obs.private_l1d_bytes)
                    : static_cast<size_t>(cpu_l1_cache_size());
                const size_t priv_l1d = raw_l1d > 0 ? raw_l1d : size_t{32u * 1024u};
                const size_t l1d_budget = (priv_l1d * 40u) / 100u;
                const size_t bytes_per_col = static_cast<size_t>(std::max(1, d_k)) * sizeof(float);
                int normal_cols = 16;
                for (int cand : {64, 32, 16})
                {
                    if (cand <= cpu_gdn_epoch::kMaxValueSliceCols &&
                        (d_v % cand) == 0 &&
                        static_cast<size_t>(cand) * bytes_per_col <= l1d_budget)
                    {
                        normal_cols = cand;
                        break;
                    }
                }
                bool use_fine_subnormal_split = false;
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                if (activeISALevel() >= ISALevel::AVX512)
                    use_fine_subnormal_split = ((d_v % 8) == 0);
#endif
                auto head_has_subnormal = [&](int head) noexcept {
                    const uint8_t *hf = pre_f_base + static_cast<size_t>(head) * max_epochs;
                    for (int e = 0; e < max_epochs; ++e)
                        if (hf[e] >= 80u)
                            return true;
                    return false;
                };
                int subnormal_head_count = 0;
                if (use_fine_subnormal_split)
                {
                    for (int head = 0; head < n_heads; ++head)
                        if (head_has_subnormal(head))
                            ++subnormal_head_count;
                }
                const int subnormal_cols =
                    (subnormal_head_count >= 2 && (d_v % 16) == 0) ? 16 : 8;
                for (int pass = 0; pass < 2; ++pass)
                {
                    for (int head = 0; head < n_heads; ++head)
                    {
                        const bool is_sub = use_fine_subnormal_split && head_has_subnormal(head);
                        if ((pass == 0) != is_sub)
                            continue;
                        const int cols = is_sub ? subnormal_cols : normal_cols;
                        const int v_slices = d_v / cols;
                        for (int s = 0; s < v_slices; ++s)
                            slice_tasks.push_back({head, s * cols, (s + 1) * cols, s == 0});
                    }
                }
                const int total_tasks = static_cast<int>(slice_tasks.size());
                auto run_slice = [&](int task) -> CPUFixedEpochObservations
                {
                    const auto &st = slice_tasks[task];
                    const int head = st.head;
                    const size_t offset = static_cast<size_t>(head) * layout.headFloats();
                    const int prepared_offset = (head % prepared_qk_heads) * d_k;
                    const float *prepared_k = k_scratch_.data() + prepared_offset;
                    float *head_state = state + offset;
                    const float *head_x = pre_x_base + static_cast<size_t>(head) * seq_len * d_k;
                    const float *head_c = pre_c_base + static_cast<size_t>(head) * seq_len * CPUGDNStateLayout::kPeriod;
                    const uint8_t *head_f = pre_f_base + static_cast<size_t>(head) * max_epochs;
                    const auto observed = cpu_gdn_epoch::runValueSlicePrecomputed(
                        layout, head_state, head_state,
                        prepared_k, input.v + head * d_v,
                        gate_scratch_.data() + head, beta_sig_scratch_.data() + head,
                        head_x, head_c, head_f,
                        seq_len, qk_stride, input.v_row_stride, n_heads,
                        output + head * d_v, v_stride, st.v_begin, st.v_end);
                    return st.is_first_slice ? observed : CPUFixedEpochObservations{};
                };
                if (observe_epoch)
                {
#pragma omp for schedule(dynamic, 1) reduction(cpu_gdn_epoch_observations : observations)
                    for (int task = 0; task < total_tasks; ++task)
                        observations += run_slice(task);
                }
                else
                {
#pragma omp for schedule(dynamic, 1)
                    for (int task = 0; task < total_tasks; ++task)
                        (void)run_slice(task);
                }
                // Implicit barrier above ensures every slice finished reading initial[0]
                // and initial raw history before each head publishes its terminal phase/log.
#pragma omp for schedule(static)
                for (int head = 0; head < n_heads; ++head)
                {
                    const size_t offset = static_cast<size_t>(head) * layout.headFloats();
                    const int prepared_offset = (head % prepared_qk_heads) * d_k;
                    const float *prepared_k = k_scratch_.data() + prepared_offset;
                    cpu_gdn_epoch::finalizeValueSliceState(
                        layout, state + offset,
                        prepared_k, input.v + head * d_v,
                        gate_scratch_.data() + head, beta_sig_scratch_.data() + head,
                        seq_len, qk_stride, input.v_row_stride, n_heads);
                }
            }
            else if (observe_epoch)
            {
#pragma omp for schedule(static) reduction(cpu_gdn_epoch_observations : observations)
                for (int head = 0; head < n_heads; ++head)
                    observations += advance_head(head);
            }
            else
            {
#pragma omp for schedule(static)
                for (int head = 0; head < n_heads; ++head)
                    (void)advance_head(head);
            }
        };
        /*
         * Use the stable process-wide team even when the number of recurrent
         * heads is smaller than the socket width. A bounded team looks cheaper
         * in an isolated kernel sample, but libgomp may retire every omitted
         * worker and make the following full-width projection recreate it.
         * The omp-for loops naturally leave workers without a head idle while
         * preserving the process-wide team for the next captured CPU stage.
         */
        OMP_WORKSHARE_REGION(do_work);
        if (observe_epoch) OMP_SINGLE([&]() { publishEpochCounterObservations(d_k, d_v); });
        if (shared_capture)
        {
            shared_valid_ = true;
            if (input_state_disposition == InputStateDisposition::PreserveInitialState)
            {
                shared_preserved_initial_bank_ = state;
                shared_preserved_slots_ = shared_slots_;
            }
            else
            {
                shared_preserved_initial_bank_ = nullptr;
                shared_preserved_slots_ = nullptr;
            }
        }

#if defined(__AVX512F__)
#undef GDN_PREFETCH_S
#endif

        return true;
    }

    void CPUGatedDeltaNet::prepareMergedDecodeScratch(
        int n_k_heads, int n_heads, int d_k, const float *state)
    {
        shared_valid_ = false;
        shared_preserved_initial_bank_ = nullptr;
        shared_preserved_slots_ = nullptr;
        const int prepared_qk_heads = std::min(n_k_heads, n_heads);
        if (prepared_qk_heads > 0 && n_heads > 0 && d_k > 0)
            ensureScratch(1, prepared_qk_heads, n_heads, d_k);
        if (state != nullptr)
        {
            const int entry_phase = static_cast<int>(state[0]);
            merged_decode_entry_phase_ = entry_phase;
            merged_decode_entry_exp_valid_ =
                merged_decode_stripe_exp_valid_ &&
                (state == merged_decode_last_state_) &&
                (merged_decode_last_phase_ >= 0) &&
                (entry_phase == ((merged_decode_last_phase_ + 1) % CPUGDNStateLayout::kPeriod));
        }
        else
        {
            merged_decode_entry_phase_ = -1;
            merged_decode_entry_exp_valid_ = false;
        }
        merged_decode_flush_cursor_.store(0, std::memory_order_relaxed);
    }

#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
    namespace
    {
        /** @brief Magic-number branchless-subnormal IEEE-754 RNE FP64->FP32 kept in FP64 (zero vrndscale, zero calls). */
        [[gnu::always_inline]] inline __m512d roundToFP32AsDoubleFast(__m512d d) noexcept
        {
            const __m512i kAbsMask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
            const __m512i kSignMask = _mm512_set1_epi64(static_cast<std::int64_t>(0x8000000000000000ULL));
            const __m512i di = _mm512_castpd_si512(d);
            const __m512i absd = _mm512_and_si512(di, kAbsMask);
            const __mmask8 is_sub = _mm512_cmplt_epu64_mask(absd, _mm512_set1_epi64(0x3810000000000000LL));
            const __mmask8 is_huge = _mm512_cmpge_epu64_mask(absd, _mm512_set1_epi64(0x47EFFFFFE0000000LL));
            if (__builtin_expect(is_huge != 0, 0))
            {
                const __m512d d_norm = _mm512_cvtps_pd(_mm512_cvtpd_ps(_mm512_maskz_mov_pd(static_cast<__mmask8>(~is_sub), d)));
                if (is_sub == 0)
                    return d_norm;
                const __m512d kMagic = _mm512_set1_pd(0x1.8p-97);
                const __m512d r_sub_raw = _mm512_sub_pd(_mm512_add_pd(_mm512_maskz_mov_pd(is_sub, d), kMagic), kMagic);
                const __m512d r_sub = _mm512_castsi512_pd(
                    _mm512_or_si512(_mm512_and_si512(_mm512_castpd_si512(r_sub_raw), kAbsMask),
                                    _mm512_and_si512(di, kSignMask)));
                return _mm512_mask_mov_pd(d_norm, is_sub, r_sub);
            }
            const __m512i lsb = _mm512_and_si512(_mm512_srli_epi64(di, 29), _mm512_set1_epi64(1));
            const __m512d r_norm = _mm512_castsi512_pd(
                _mm512_and_si512(_mm512_add_epi64(_mm512_add_epi64(di, _mm512_set1_epi64(0x0FFFFFFFLL)), lsb),
                                 _mm512_set1_epi64(~0x1FFFFFFFLL)));
            if (__builtin_expect(is_sub == 0, 1))
                return r_norm;
            const __m512d kMagic = _mm512_set1_pd(0x1.8p-97);
            const __m512d r_sub_raw = _mm512_sub_pd(_mm512_add_pd(_mm512_maskz_mov_pd(is_sub, d), kMagic), kMagic);
            const __m512d r_sub = _mm512_castsi512_pd(
                _mm512_or_si512(_mm512_and_si512(_mm512_castpd_si512(r_sub_raw), kAbsMask),
                                _mm512_and_si512(di, kSignMask)));
            return _mm512_mask_mov_pd(r_norm, is_sub, r_sub);
        }

        /** @brief Magic-number IEEE-754 RNE FP32-exact FMA in FP64 (2c integer-RNE normal, 8c magic-RNE subnormal). */
        [[gnu::always_inline]] inline __m512d fmaAsDoubleExactFast(__m512d da, __m512d db, __m512d dc) noexcept
        {
            const __m512i kAbsMask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
            const __m512i kSignMask = _mm512_set1_epi64(static_cast<std::int64_t>(0x8000000000000000ULL));
            const __m512i kHalfBit = _mm512_set1_epi64(0x10000000LL);
            const __m512d s = _mm512_fmadd_pd(da, db, dc);
            const __m512i si = _mm512_castpd_si512(s);
            const __m512i abs_s = _mm512_and_si512(si, kAbsMask);
            const __mmask8 is_sub = _mm512_cmplt_epu64_mask(abs_s, _mm512_set1_epi64(0x3810000000000000LL));
            const __mmask8 is_huge = _mm512_cmpge_epu64_mask(abs_s, _mm512_set1_epi64(0x47EFFFFFE0000000LL));
            if (__builtin_expect((is_sub | is_huge) == 0, 1))
            {
                const __mmask8 tie = _mm512_cmpeq_epi64_mask(
                    _mm512_and_si512(si, _mm512_set1_epi64(0x1FFFFFFFLL)), kHalfBit);
                if (__builtin_expect(tie != 0, 0))
                    return cpu_gdn_epoch::subnormal_safe_avx512::fmaAsDoubleRTOFallback(da, db, dc);
                return _mm512_castsi512_pd(
                    _mm512_and_si512(_mm512_add_epi64(si, kHalfBit), _mm512_set1_epi64(~0x1FFFFFFFLL)));
            }
            if (__builtin_expect(is_huge != 0, 0))
                return cpu_gdn_epoch::subnormal_safe_avx512::fmaAsDoubleRTOFallback(da, db, dc);
            const __m512d kMagic = _mm512_set1_pd(0x1.8p-97);
            const __m512d s_sub = _mm512_maskz_mov_pd(is_sub, s);
            const __m512d r_sub_raw = _mm512_sub_pd(_mm512_add_pd(s_sub, kMagic), kMagic);
            const __m512i err_abs = _mm512_and_si512(_mm512_castpd_si512(_mm512_sub_pd(s_sub, r_sub_raw)), kAbsMask);
            const __mmask8 tie_sub = static_cast<__mmask8>(
                is_sub & _mm512_cmpeq_epi64_mask(err_abs, _mm512_set1_epi64(0x3690000000000000LL)));
            const __mmask8 tie_norm = static_cast<__mmask8>(
                static_cast<__mmask8>(~is_sub) & _mm512_cmpeq_epi64_mask(
                    _mm512_and_si512(si, _mm512_set1_epi64(0x1FFFFFFFLL)), kHalfBit));
            if (__builtin_expect((tie_sub | tie_norm) != 0, 0))
                return cpu_gdn_epoch::subnormal_safe_avx512::fmaAsDoubleRTOFallback(da, db, dc);
            const __m512d r_sub = _mm512_castsi512_pd(
                _mm512_or_si512(_mm512_and_si512(_mm512_castpd_si512(r_sub_raw), kAbsMask),
                                _mm512_and_si512(si, kSignMask)));
            if (is_sub == 0xFF)
                return r_sub;
            const __m512d r_norm = _mm512_castsi512_pd(
                _mm512_and_si512(_mm512_add_epi64(si, kHalfBit), _mm512_set1_epi64(~0x1FFFFFFFLL)));
            return _mm512_mask_mov_pd(r_norm, is_sub, r_sub);
        }

        /**
         * @brief 1-ZMM (8-col) trap-free Magic-RNE projection + 8-step epoch flush (`~14 us`/strip).
         *
         * Keeps `d_local_tile` at 8 KiB (L1d-resident) and lets subnormal heads fan out across
         * 16 workers in LPT order instead of serializing 2..5 stripes onto 1 thread.
         */
        [[gnu::noinline]] int projectAndFlushStrip1x8SubnormalSafeMagicAVX512(
            int d_k,
            int d_v,
            int phase,
            int fi,
            float *mat,
            const float *const *k_rows,
            const float *const *v_rows,
            const float *decays,
            const float *betas,
            const float *q_contracted,
            const float *coeffs,
            float *out_head) noexcept
        {
            using cpu_gdn_epoch::subnormal_safe_avx512::cvtFP32ToFP64NoTrap;
            using cpu_gdn_epoch::subnormal_safe_avx512::cvtFP64ToFP32NoTrap;
            alignas(64) double d_local_tile[128 * 8];
            alignas(64) double q_d[128];
            int qj = 0;
            for (; qj + 8 <= d_k; qj += 8)
                _mm512_store_pd(q_d + qj, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(q_contracted + qj)));
            if (qj < d_k)
            {
                alignas(32) float q_tail[8] = {};
                std::memcpy(q_tail, q_contracted + qj, static_cast<size_t>(d_k - qj) * sizeof(float));
                alignas(64) double qd_tail[8];
                _mm512_store_pd(qd_tail, cvtFP32ToFP64NoTrap(_mm256_load_ps(q_tail)));
                for (int t = 0; qj + t < d_k; ++t)
                    q_d[qj + t] = qd_tail[t];
            }
            alignas(32) float c_pad[8] = {};
            for (int p = 0; p <= phase; ++p)
                c_pad[p] = coeffs[p];
            alignas(64) double c_d[8], dec_d[8], beta_d[8];
            _mm512_store_pd(c_d, cvtFP32ToFP64NoTrap(_mm256_load_ps(c_pad)));
            _mm512_store_pd(dec_d, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(decays)));
            _mm512_store_pd(beta_d, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(betas)));
            alignas(64) double k_d[CPUGDNStateLayout::kPeriod][128];
            for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
            {
                int kj = 0;
                for (; kj + 8 <= d_k; kj += 8)
                    _mm512_store_pd(&k_d[p][kj], cvtFP32ToFP64NoTrap(_mm256_loadu_ps(k_rows[p] + kj)));
                if (kj < d_k)
                {
                    alignas(32) float k_tail[8] = {};
                    std::memcpy(k_tail, k_rows[p] + kj, static_cast<size_t>(d_k - kj) * sizeof(float));
                    alignas(64) double kd_tail[8];
                    _mm512_store_pd(kd_tail, cvtFP32ToFP64NoTrap(_mm256_load_ps(k_tail)));
                    for (int t = 0; kj + t < d_k; ++t)
                        k_d[p][kj + t] = kd_tail[t];
                }
            }

            __m512d psum = _mm512_setzero_pd();
            for (int j = 0; j < d_k; ++j)
            {
                const float *src_r = mat + static_cast<size_t>(j) * static_cast<size_t>(d_v) + fi;
                const __m512d s0 = cvtFP32ToFP64NoTrap(_mm256_loadu_ps(src_r));
                _mm512_store_pd(d_local_tile + static_cast<size_t>(j) * 8u, s0);
                psum = fmaAsDoubleExactFast(s0, _mm512_set1_pd(q_d[j]), psum);
            }
            for (int p = 0; p <= phase; ++p)
            {
                const __m512d cv = _mm512_set1_pd(c_d[p]);
                psum = fmaAsDoubleExactFast(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(v_rows[p] + fi)), psum);
            }
            _mm256_storeu_ps(out_head + fi, cvtFP64ToFP32NoTrap(psum));

            const __m512d first_decay = _mm512_set1_pd(dec_d[0]);
            const __m512d neg_one = _mm512_set1_pd(-1.0);
            __m512d sums = _mm512_setzero_pd();
            for (int j = 0; j < d_k; ++j)
            {
                double *row = d_local_tile + static_cast<size_t>(j) * 8u;
                const __m512d d0 = roundToFP32AsDoubleFast(_mm512_mul_pd(_mm512_load_pd(row), first_decay));
                _mm512_store_pd(row, d0);
                sums = fmaAsDoubleExactFast(d0, _mm512_set1_pd(k_d[0][j]), sums);
            }
            std::uint64_t min_nz64 = 0x7FF0000000000000ULL;
            for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
            {
                const __m512d beta = _mm512_set1_pd(beta_d[p]);
                const __m512d vp = cvtFP32ToFP64NoTrap(_mm256_loadu_ps(v_rows[p] + fi));
                sums = roundToFP32AsDoubleFast(_mm512_mul_pd(fmaAsDoubleExactFast(neg_one, sums, vp), beta));
                if (p + 1 < CPUGDNStateLayout::kPeriod)
                {
                    const __m512d next_decay = _mm512_set1_pd(dec_d[p + 1]);
                    __m512d next = _mm512_setzero_pd();
                    for (int j = 0; j < d_k; ++j)
                    {
                        double *row = d_local_tile + static_cast<size_t>(j) * 8u;
                        const __m512d u0 = fmaAsDoubleExactFast(_mm512_set1_pd(k_d[p][j]), sums, _mm512_load_pd(row));
                        const __m512d d0 = roundToFP32AsDoubleFast(_mm512_mul_pd(u0, next_decay));
                        next = fmaAsDoubleExactFast(d0, _mm512_set1_pd(k_d[p + 1][j]), next);
                        _mm512_store_pd(row, d0);
                    }
                    sums = next;
                }
                else
                {
                    const __m512i abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
                    const __m512i zero_i = _mm512_setzero_si512();
                    __m512i min_nz = _mm512_set1_epi64(0x7FF0000000000000LL);
                    for (int j = 0; j < d_k; ++j)
                    {
                        const double *row = d_local_tile + static_cast<size_t>(j) * 8u;
                        float *dst_r = mat + static_cast<size_t>(j) * static_cast<size_t>(d_v) + fi;
                        const __m512d u0 = fmaAsDoubleExactFast(_mm512_set1_pd(k_d[p][j]), sums, _mm512_load_pd(row));
                        _mm256_storeu_ps(dst_r, cvtFP64ToFP32NoTrap(u0));
                        const __m512i a0 = _mm512_and_si512(_mm512_castpd_si512(u0), abs_mask);
                        min_nz = _mm512_mask_min_epu64(min_nz, _mm512_cmpneq_epi64_mask(a0, zero_i), min_nz, a0);
                    }
                    min_nz64 = static_cast<std::uint64_t>(_mm512_reduce_min_epu64(min_nz));
                }
            }
            return cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFromAbs64(min_nz64);
        }

        /**
         * @brief Zero-copy 1-pass M=1 trap-free FP64-exact 16-col projection directly from `mat`.
         *
         * Eliminates the 16 KiB `d_local_tile` stack copy on the 7/8 non-flush tokens and uses
         * single-cmp `fmaAsDoubleExactFast` + trap-free `q_d`/`c_d` widening (0-ULP IEEE-754 exact).
         */
        [[gnu::noinline]] void projectStripe1x16SubnormalSafeFastAVX512(
            int d_k,
            int d_v,
            int phase,
            int fi,
            const float *mat,
            const float *const *v_rows,
            const float *q_contracted,
            const float *coeffs,
            float *out_head) noexcept
        {
            using cpu_gdn_epoch::subnormal_safe_avx512::cvtFP32ToFP64NoTrap;
            using cpu_gdn_epoch::subnormal_safe_avx512::cvtFP64ToFP32NoTrap;
            alignas(64) double q_d[128];
            int qj = 0;
            for (; qj + 8 <= d_k; qj += 8)
                _mm512_store_pd(q_d + qj, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(q_contracted + qj)));
            if (qj < d_k)
            {
                alignas(32) float q_tail[8] = {};
                std::memcpy(q_tail, q_contracted + qj, static_cast<size_t>(d_k - qj) * sizeof(float));
                alignas(64) double qd_tail[8];
                _mm512_store_pd(qd_tail, cvtFP32ToFP64NoTrap(_mm256_load_ps(q_tail)));
                for (int t = 0; qj + t < d_k; ++t)
                    q_d[qj + t] = qd_tail[t];
            }
            alignas(32) float c_pad[8] = {};
            for (int p = 0; p <= phase; ++p)
                c_pad[p] = coeffs[p];
            alignas(64) double c_d[8];
            _mm512_store_pd(c_d, cvtFP32ToFP64NoTrap(_mm256_load_ps(c_pad)));

            __m512d sum0 = _mm512_setzero_pd();
            __m512d sum1 = _mm512_setzero_pd();
            for (int j = 0; j < d_k; ++j)
            {
                if (j + 4 < d_k)
                    _mm_prefetch(reinterpret_cast<const char *>(mat + static_cast<size_t>(j + 4) * static_cast<size_t>(d_v) + fi), _MM_HINT_T0);
                const float *src_r = mat + static_cast<size_t>(j) * static_cast<size_t>(d_v) + fi;
                const __m512d s0 = cvtFP32ToFP64NoTrap(_mm256_loadu_ps(src_r));
                const __m512d s1 = cvtFP32ToFP64NoTrap(_mm256_loadu_ps(src_r + 8));
                const __m512d xv = _mm512_set1_pd(q_d[j]);
                sum0 = fmaAsDoubleExactFast(s0, xv, sum0);
                sum1 = fmaAsDoubleExactFast(s1, xv, sum1);
            }
            for (int p = 0; p <= phase; ++p)
            {
                const __m512d cv = _mm512_set1_pd(c_d[p]);
                const float *vp = v_rows[p] + fi;
                sum0 = fmaAsDoubleExactFast(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(vp)), sum0);
                sum1 = fmaAsDoubleExactFast(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(vp + 8)), sum1);
            }
            _mm256_storeu_ps(out_head + fi, cvtFP64ToFP32NoTrap(sum0));
            _mm256_storeu_ps(out_head + fi + 8, cvtFP64ToFP32NoTrap(sum1));
        }

        /**
         * @brief Fast FP32 16-col matvec + trap-free FP64-exact `coeffs * v_rows` tail (`<= 8` steps).
         *
         * Used when `S` and `q_contracted` are normal (`min_q_exp > -127`) and only `coeffs[p]` is
         * subnormal — avoids running the entire 128-row matvec or 8-pass flush in FP64 (~0.05 us).
         */
        [[gnu::noinline]] void projectStripe1x16CTailFP64AVX512(
            int d_k,
            int d_v,
            int phase,
            int fi,
            const float *mat,
            const float *const *v_rows,
            const float *q_contracted,
            const float *coeffs,
            float *out_head) noexcept
        {
            using cpu_gdn_epoch::subnormal_safe_avx512::cvtFP32ToFP64NoTrap;
            using cpu_gdn_epoch::subnormal_safe_avx512::cvtFP64ToFP32NoTrap;
            __m512 psum = _mm512_setzero_ps();
            for (int j = 0; j < d_k; ++j)
            {
                const float *src_r = mat + static_cast<size_t>(j) * static_cast<size_t>(d_v) + fi;
                psum = _mm512_fmadd_ps(_mm512_loadu_ps(src_r), _mm512_set1_ps(q_contracted[j]), psum);
            }
            alignas(32) float c_pad[8] = {};
            for (int p = 0; p <= phase; ++p)
                c_pad[p] = coeffs[p];
            alignas(64) double c_d[8];
            _mm512_store_pd(c_d, cvtFP32ToFP64NoTrap(_mm256_load_ps(c_pad)));
            __m512d s0 = cvtFP32ToFP64NoTrap(_mm512_castps512_ps256(psum));
            __m512d s1 = cvtFP32ToFP64NoTrap(_mm512_extractf32x8_ps(psum, 1));
            for (int p = 0; p <= phase; ++p)
            {
                const __m512d cv = _mm512_set1_pd(c_d[p]);
                const float *vp = v_rows[p] + fi;
                s0 = fmaAsDoubleExactFast(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(vp)), s0);
                s1 = fmaAsDoubleExactFast(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(vp + 8)), s1);
            }
            _mm256_storeu_ps(out_head + fi, cvtFP64ToFP32NoTrap(s0));
            _mm256_storeu_ps(out_head + fi + 8, cvtFP64ToFP32NoTrap(s1));
        }

        /**
         * @brief Runtime cache-adaptive prefetched 0-ULP-identical AVX-512 single-row projection
         *        over key-major `mat` (`Vectors` in `{1, 2, 4, 8}`).
         *
         * Matches `cpu_gdn_epoch::projectPrecomputedTile<SIMD512, 1, Vectors>` bit-for-bit.
         * Using `Vectors == 8` (128 floats = 8 ZMMs, zero spills) streams an entire `d_v == 128`
         * GDN head in ONE linear contiguous pass across all 64 KiB with cache-adaptive L2 (`T1`)
         * or L1 (`T0`) 64B prefetching across 4 KiB page boundaries.
         */
        template <int Vectors>
        inline void projectPrecomputedTilePrefetchedAVX512(
            int kw,
            int slice_cols,
            const float *slice_matrix,
            const float *const *v_rows,
            const float *x,
            const float *c,
            int phase,
            int first,
            float *output) noexcept
        {
            static const std::size_t kL2Bytes = CPUExecutionGeometry::local().cache.private_l2_bytes;
            const bool use_t1 = (kL2Bytes >= std::size_t{1536u * 1024u});
            const std::size_t target_bytes = use_t1 ? std::size_t{8192u}
                                           : (kL2Bytes >= std::size_t{768u * 1024u}) ? std::size_t{4096u}
                                                                                     : std::size_t{2048u};
            const std::size_t row_bytes = std::max<std::size_t>(std::size_t{64u},
                static_cast<std::size_t>(slice_cols) * sizeof(float));
            const int pf_rows = std::clamp(
                static_cast<int>((target_bytes + row_bytes / 2u) / row_bytes), 4, 24);

            __m512 sums[Vectors];
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
                sums[z] = _mm512_setzero_ps();
            for (int j = 0; j < kw; ++j)
            {
                if (j + pf_rows < kw)
                {
                    const char *pf_r = reinterpret_cast<const char *>(
                        slice_matrix + static_cast<std::size_t>(j + pf_rows) * static_cast<std::size_t>(slice_cols) + first);
                    if (use_t1)
                    {
#pragma GCC unroll 8
                        for (int z = 0; z < Vectors; ++z)
                            _mm_prefetch(pf_r + static_cast<std::size_t>(z) * 64u, _MM_HINT_T1);
                    }
                    else
                    {
#pragma GCC unroll 8
                        for (int z = 0; z < Vectors; z += 2)
                            _mm_prefetch(pf_r + static_cast<std::size_t>(z) * 64u, _MM_HINT_T0);
                    }
                }
                const float *m_row =
                    slice_matrix + static_cast<std::size_t>(j) * static_cast<std::size_t>(slice_cols) + first;
                const __m512 xj = _mm512_set1_ps(x[j]);
#pragma GCC unroll 8
                for (int z = 0; z < Vectors; ++z)
                    sums[z] = _mm512_fmadd_ps(_mm512_loadu_ps(m_row + z * 16), xj, sums[z]);
            }
            for (int p = 0; p <= phase; ++p)
            {
                const __m512 coeff = _mm512_set1_ps(c[p]);
                const float *vp = v_rows[p] + first;
#pragma GCC unroll 8
                for (int z = 0; z < Vectors; ++z)
                    sums[z] = _mm512_fmadd_ps(coeff, _mm512_loadu_ps(vp + z * 16), sums[z]);
            }
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
                _mm512_storeu_ps(output + first + z * 16, sums[z]);
        }

        /**
         * @brief Fused single-read/single-write AVX-512 clean projection + 8-step epoch flush.
         *
         * Collapses `projectPrecomputedTile` + `memcpy(local, mat)` + step-0 decay/proj into ONE
         * pass over `mat`, and collapses step-7 update + `min_nz32` + `memcpy(mat, local)` into ONE
         * final store pass (12 -> 8 memory passes, zero `memcpy` calls, 0-ULP bit-exact).
         */
        template <int Vectors, bool ProjAlreadyDone>
        [[gnu::noinline]] std::uint32_t projectAndFlushCleanTileAVX512(
            int d_k,
            int d_v,
            int phase,
            int fi,
            float *mat,
            const float *const *k_rows,
            const float *const *v_rows,
            const float *decays,
            const float *betas,
            const float *q_contracted,
            const float *coeffs,
            float *out_head,
            bool c_tail_fp64) noexcept
        {
            constexpr int kCols = Vectors * 16;
            alignas(64) float local_tile[128 * kCols];

            const __m512 first_decay = _mm512_set1_ps(decays[0]);
            __m512 psum[Vectors];
            __m512 sums[Vectors];
#pragma GCC unroll 2
            for (int z = 0; z < Vectors; ++z)
            {
                if constexpr (!ProjAlreadyDone)
                    psum[z] = _mm512_setzero_ps();
                sums[z] = _mm512_setzero_ps();
            }
            for (int j = 0; j < d_k; ++j)
            {
                if (j + 4 < d_k)
                {
                    const char *pf_r = reinterpret_cast<const char *>(
                        mat + static_cast<size_t>(j + 4) * static_cast<size_t>(d_v) + fi);
                    _mm_prefetch(pf_r, _MM_HINT_T0);
                    if constexpr (Vectors == 2)
                        _mm_prefetch(pf_r + 64, _MM_HINT_T0);
                }
                const float *src_r = mat + static_cast<size_t>(j) * static_cast<size_t>(d_v) + fi;
                float *dst_r = local_tile + static_cast<size_t>(j) * static_cast<size_t>(kCols);
                const __m512 k0 = _mm512_set1_ps(k_rows[0][j]);
                if constexpr (!ProjAlreadyDone)
                {
                    const __m512 qv = _mm512_set1_ps(q_contracted[j]);
#pragma GCC unroll 2
                    for (int z = 0; z < Vectors; ++z)
                    {
                        const __m512 s = _mm512_loadu_ps(src_r + z * 16);
                        psum[z] = _mm512_fmadd_ps(s, qv, psum[z]);
                        const __m512 d = _mm512_mul_ps(s, first_decay);
                        _mm512_store_ps(dst_r + z * 16, d);
                        sums[z] = _mm512_fmadd_ps(d, k0, sums[z]);
                    }
                }
                else
                {
#pragma GCC unroll 2
                    for (int z = 0; z < Vectors; ++z)
                    {
                        const __m512 s = _mm512_loadu_ps(src_r + z * 16);
                        const __m512 d = _mm512_mul_ps(s, first_decay);
                        _mm512_store_ps(dst_r + z * 16, d);
                        sums[z] = _mm512_fmadd_ps(d, k0, sums[z]);
                    }
                }
            }
            if constexpr (!ProjAlreadyDone)
            {
                if (!c_tail_fp64)
                {
                    for (int p = 0; p <= phase; ++p)
                    {
                        const __m512 cv = _mm512_set1_ps(coeffs[p]);
                        const float *vp = v_rows[p] + fi;
#pragma GCC unroll 2
                        for (int z = 0; z < Vectors; ++z)
                            psum[z] = _mm512_fmadd_ps(cv, _mm512_loadu_ps(vp + z * 16), psum[z]);
                    }
#pragma GCC unroll 2
                    for (int z = 0; z < Vectors; ++z)
                        _mm512_storeu_ps(out_head + fi + z * 16, psum[z]);
                }
                else
                {
                    using cpu_gdn_epoch::subnormal_safe_avx512::cvtFP32ToFP64NoTrap;
                    using cpu_gdn_epoch::subnormal_safe_avx512::cvtFP64ToFP32NoTrap;
                    alignas(32) float c_pad[8] = {};
                    for (int p = 0; p <= phase; ++p)
                        c_pad[p] = coeffs[p];
                    alignas(64) double c_d[8];
                    _mm512_store_pd(c_d, cvtFP32ToFP64NoTrap(_mm256_load_ps(c_pad)));
                    for (int z = 0; z < Vectors; ++z)
                    {
                        __m512d s0 = cvtFP32ToFP64NoTrap(_mm512_castps512_ps256(psum[z]));
                        __m512d s1 = cvtFP32ToFP64NoTrap(_mm512_extractf32x8_ps(psum[z], 1));
                        for (int p = 0; p <= phase; ++p)
                        {
                            const __m512d cv = _mm512_set1_pd(c_d[p]);
                            const float *vp = v_rows[p] + fi + z * 16;
                            s0 = fmaAsDoubleExactFast(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(vp)), s0);
                            s1 = fmaAsDoubleExactFast(cv, cvtFP32ToFP64NoTrap(_mm256_loadu_ps(vp + 8)), s1);
                        }
                        _mm256_storeu_ps(out_head + fi + z * 16, cvtFP64ToFP32NoTrap(s0));
                        _mm256_storeu_ps(out_head + fi + z * 16 + 8, cvtFP64ToFP32NoTrap(s1));
                    }
                }
            }

            std::uint32_t tile_min32 = 0x7F800000u;
            for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
            {
                const __m512 beta = _mm512_set1_ps(betas[p]);
                const float *vp = v_rows[p] + fi;
#pragma GCC unroll 2
                for (int z = 0; z < Vectors; ++z)
                    sums[z] = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vp + z * 16), sums[z]), beta);
                if (p + 1 < CPUGDNStateLayout::kPeriod)
                {
                    const __m512 next_decay = _mm512_set1_ps(decays[p + 1]);
                    __m512 next_sums[Vectors];
#pragma GCC unroll 2
                    for (int z = 0; z < Vectors; ++z)
                        next_sums[z] = _mm512_setzero_ps();
                    for (int j = 0; j < d_k; ++j)
                    {
                        const __m512 key = _mm512_set1_ps(k_rows[p][j]);
                        const __m512 next_key = _mm512_set1_ps(k_rows[p + 1][j]);
                        float *row = local_tile + static_cast<size_t>(j) * static_cast<size_t>(kCols);
#pragma GCC unroll 2
                        for (int z = 0; z < Vectors; ++z)
                        {
                            const __m512 updated = _mm512_fmadd_ps(key, sums[z], _mm512_load_ps(row + z * 16));
                            const __m512 decayed = _mm512_mul_ps(updated, next_decay);
                            next_sums[z] = _mm512_fmadd_ps(decayed, next_key, next_sums[z]);
                            _mm512_store_ps(row + z * 16, decayed);
                        }
                    }
#pragma GCC unroll 2
                    for (int z = 0; z < Vectors; ++z)
                        sums[z] = next_sums[z];
                }
                else
                {
                    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
                    const __m512i zero_i = _mm512_setzero_si512();
                    __m512i min_nz = _mm512_set1_epi32(0x7F800000);
                    for (int j = 0; j < d_k; ++j)
                    {
                        const __m512 key = _mm512_set1_ps(k_rows[p][j]);
                        const float *row = local_tile + static_cast<size_t>(j) * static_cast<size_t>(kCols);
                        float *dst_r = mat + static_cast<size_t>(j) * static_cast<size_t>(d_v) + fi;
#pragma GCC unroll 2
                        for (int z = 0; z < Vectors; ++z)
                        {
                            const __m512 updated = _mm512_fmadd_ps(key, sums[z], _mm512_load_ps(row + z * 16));
                            _mm512_storeu_ps(dst_r + z * 16, updated);
                            const __m512i absv = _mm512_and_si512(_mm512_castps_si512(updated), abs_mask);
                            min_nz = _mm512_mask_min_epu32(min_nz, _mm512_cmpneq_epi32_mask(absv, zero_i), min_nz, absv);
                        }
                    }
                    tile_min32 = static_cast<std::uint32_t>(_mm512_reduce_min_epu32(min_nz));
                }
            }
            return tile_min32;
        }
    } // namespace
#endif

#if defined(__AVX2__)
    namespace
    {
        /**
         * @brief Runtime cache-adaptive prefetched 0-ULP-identical AVX2 single-row projection
         *        over key-major `mat` (`Vectors` in `{1, 4, 8}`).
         *
         * Matches `cpu_gdn_epoch::projectPrecomputedTile<SIMD256, 1, Vectors>` bit-for-bit.
         * Using `Vectors == 8` (64 floats = 8 YMMs, zero spills) cuts passes over a `d_v == 128`
         * GDN head from 4 strided passes down to 2 with cache-adaptive L2 (`T1`) / L1 (`T0`)
         * 64B prefetching across 4 KiB page boundaries.
         */
        template <int Vectors>
        inline void projectPrecomputedTilePrefetchedAVX2(
            int kw,
            int slice_cols,
            const float *slice_matrix,
            const float *const *v_rows,
            const float *x,
            const float *c,
            int phase,
            int first,
            float *output) noexcept
        {
            static const std::size_t kL2Bytes = CPUExecutionGeometry::local().cache.private_l2_bytes;
            const bool use_t1 = (kL2Bytes >= std::size_t{1536u * 1024u});
            const std::size_t target_bytes = use_t1 ? std::size_t{8192u}
                                           : (kL2Bytes >= std::size_t{512u * 1024u}) ? std::size_t{4096u}
                                                                                     : std::size_t{2048u};
            const std::size_t row_bytes = std::max<std::size_t>(std::size_t{64u},
                static_cast<std::size_t>(slice_cols) * sizeof(float));
            const int pf_rows = std::clamp(
                static_cast<int>((target_bytes + row_bytes / 2u) / row_bytes), 4, 24);

            __m256 sums[Vectors];
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
                sums[z] = _mm256_setzero_ps();
            for (int j = 0; j < kw; ++j)
            {
                if (j + pf_rows < kw)
                {
                    const char *pf_r = reinterpret_cast<const char *>(
                        slice_matrix + static_cast<std::size_t>(j + pf_rows) * static_cast<std::size_t>(slice_cols) + first);
                    if (use_t1)
                    {
#pragma GCC unroll 8
                        for (int z = 0; z < Vectors; z += 2)
                            _mm_prefetch(pf_r + static_cast<std::size_t>(z) * 32u, _MM_HINT_T1);
                    }
                    else
                    {
#pragma GCC unroll 8
                        for (int z = 0; z < Vectors; z += 2)
                            _mm_prefetch(pf_r + static_cast<std::size_t>(z) * 32u, _MM_HINT_T0);
                    }
                }
                const float *m_row =
                    slice_matrix + static_cast<std::size_t>(j) * static_cast<std::size_t>(slice_cols) + first;
                const __m256 xj = _mm256_set1_ps(x[j]);
#pragma GCC unroll 8
                for (int z = 0; z < Vectors; ++z)
                    sums[z] = _mm256_fmadd_ps(_mm256_loadu_ps(m_row + z * 8), xj, sums[z]);
            }
            for (int p = 0; p <= phase; ++p)
            {
                const __m256 coeff = _mm256_set1_ps(c[p]);
                const float *vp = v_rows[p] + first;
#pragma GCC unroll 8
                for (int z = 0; z < Vectors; ++z)
                    sums[z] = _mm256_fmadd_ps(coeff, _mm256_loadu_ps(vp + z * 8), sums[z]);
            }
#pragma GCC unroll 8
            for (int z = 0; z < Vectors; ++z)
                _mm256_storeu_ps(output + first + z * 8, sums[z]);
        }
    } // namespace
#endif

    bool CPUGatedDeltaNet::executeMergedDecodeInTeam(
        const float *merged_qkv, int qkv_stride,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int n_k_heads, int n_heads, int d_k, int d_v,
        int global_v_head_offset, bool use_qk_l2norm,
        void (*post_head_fn)(int head, void *user_ctx),
        void *post_head_ctx)
    {
        const int q_src_dim = n_k_heads * d_k;
        const int k_src_dim = n_k_heads * d_k;
        const int v_dim = n_heads * d_v;
        if (!merged_qkv || !alpha || !beta_raw || !A_log || !dt_bias || !output || !state ||
            n_k_heads <= 0 || n_heads <= 0 || d_k <= 0 || d_v <= 0 ||
            d_k > 512 || d_v > 512 || qkv_stride < q_src_dim + k_src_dim + v_dim)
        {
            return false;
        }
        const CPUGDNStateLayout layout(n_heads, d_k, d_v);
        if (!layout.valid(state))
            return false;

        const int prepared_qk_heads = std::min(n_k_heads, n_heads);
        const int qk_stride = prepared_qk_heads * d_k;
        const int v_stride = n_heads * d_v;
        const float scale_val = 1.0f / std::sqrt(static_cast<float>(d_k));
        constexpr float l2_eps = 1e-6f;
        const float *const q_base = merged_qkv;
        const float *const k_base = merged_qkv + q_src_dim;
        const float *const v_base = merged_qkv + q_src_dim + k_src_dim;

        // Fuse QK L2-norm / scaling inline per V-head (eliminates the separate `prepared_qk_heads`
        // OpenMP barrier = -30 full 28-core barriers/tok) while keeping `post_head_fn` (GatedRMSNorm
        // + out_proj_q8_ quantization) 100% L1d-hot inside the same per-head loop (0-ULP bit-exact!).
        // When `nt > n_heads` (e.g. 2xCPU TP=2: 16 heads on 28 cores), partition 16-column value
        // stripes across all `nt` workers directly in-place on key-major `state` with zero extra
        // global barriers (using per-head completion counters so the last worker finishing a head
        // publishes its raw record + runs `post_head_fn` immediately before the single exit barrier).
        const bool stripe_exp_cache_usable =
            n_heads <= kMaxMergedDecodeAtomicHeads &&
            (d_v % 16) == 0 && d_v >= 32 &&
            (d_v / 16) <= kMaxMergedDecodeStripesPerHead &&
            d_k <= 128;
        // Read immutable entry metadata latched on Thread 0 by prepareMergedDecodeScratch()
        // BEFORE the OpenMP team started (zero race with finalizeValueSliceState writing state[0]!).
        const int latched_phase = merged_decode_entry_phase_;
        const bool exp_cache_valid = stripe_exp_cache_usable && merged_decode_entry_exp_valid_;

        auto do_work = [&]()
        {
            const int nt = std::max(1, omp_get_num_threads());
            const int tid = omp_get_thread_num();
            if (n_heads <= kMaxMergedDecodeAtomicHeads &&
                (d_v % 16) == 0 && d_v >= 32)
            {
                const int stripes_per_head = d_v / 16;
                const int total_stripes = n_heads * stripes_per_head;
                if (total_stripes > n_heads)
                {
                    const int s_base = total_stripes / nt;
                    const int s_rem = total_stripes % nt;
                    const int s_begin = tid * s_base + std::min(tid, s_rem);
                    const int s_end = s_begin + s_base + (tid < s_rem ? 1 : 0);
                    auto compute_decay_drop = [](const float *d_arr, int count) noexcept -> int {
                        int drop = 0;
                        for (int p = 0; p < count; ++p)
                        {
                            std::uint32_t u = 0;
                            std::memcpy(&u, &d_arr[p], sizeof(u));
                            u &= 0x7FFFFFFFu;
                            if (u == 0u)
                                continue;
                            const int exp_field = static_cast<int>((u >> 23) & 0xFFu);
                            if (exp_field == 0)
                                return 255;
                            const int e = exp_field - 127;
                            if (e < -30)
                                return 255;
                            if (e < 0)
                                drop += -e;
                        }
                        return (drop >= 200) ? 255 : drop;
                    };
                    auto encode_stripe_exp = [](int exp) noexcept -> std::int8_t {
                        if (exp >= 127)
                            return static_cast<std::int8_t>(127);
                        if (exp <= -127)
                            return static_cast<std::int8_t>(-127);
                        return static_cast<std::int8_t>(exp);
                    };
                    const ISALevel isa = activeISALevel();
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                    const bool can_subnormal_avx512 =
                        (isa == ISALevel::AVX512) &&
                        (d_k <= cpu_gdn_epoch::kMaxValueSliceKeyWidth);
#endif
                    const bool use_lpt_flush =
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                        can_subnormal_avx512 && exp_cache_valid &&
                        (nt >= 8 || nt > n_heads / 2) &&
                        (latched_phase + 1 == CPUGDNStateLayout::kPeriod) &&
                        (d_v == 128) && (d_k <= 128) && (n_heads <= kMaxMergedDecodeAtomicHeads);
#else
                        false;
#endif
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                    if (use_lpt_flush)
                    {
                        // Phase 1: precompute all 16 heads' QK-norm + query contraction + fp64 mask
                        // ONCE in parallel across 16 cores (~2 us) instead of 4x redundantly per pair.
#pragma omp for schedule(static) nowait
                        for (int head = 0; head < n_heads; ++head)
                        {
                            alignas(64) float local_q[128];
                            float *const local_k = merged_flush_local_k_[head];
                            const int qk_head = head % prepared_qk_heads;
                            int source_head = static_cast<int>(
                                (static_cast<int64_t>(qk_head) + global_v_head_offset) % n_k_heads);
                            if (source_head < 0)
                                source_head += n_k_heads;
                            const float *q_src = q_base + static_cast<size_t>(source_head) * static_cast<size_t>(d_k);
                            const float *k_src = k_base + static_cast<size_t>(source_head) * static_cast<size_t>(d_k);
                            if (use_qk_l2norm)
                                gdn_preprocess_qk_l2norm(q_src, k_src, local_q, local_k, d_k, scale_val, l2_eps);
                            else
                                gdn_preprocess_qk_scale(q_src, k_src, local_q, local_k, d_k, scale_val);
                            const float x_alpha = alpha[head] + dt_bias[head];
                            const float sp = (x_alpha > 20.0f) ? x_alpha : std::log1p(std::exp(x_alpha));
                            const float g_val = std::exp(A_log[head] * sp);
                            const float beta_val = 1.0f / (1.0f + std::exp(-beta_raw[head]));
                            merged_flush_g_[head] = g_val;
                            merged_flush_beta_[head] = beta_val;

                            const float *const initial = state + static_cast<size_t>(head) * layout.headFloats();
                            const int phase = static_cast<int>(initial[0]);
                            const float *k_rows[CPUGDNStateLayout::kPeriod];
                            float decays[CPUGDNStateLayout::kPeriod];
                            float betas[CPUGDNStateLayout::kPeriod];
                            for (int p = 0; p < phase; ++p)
                            {
                                const float *rec = layout.record(initial, p);
                                k_rows[p] = rec;
                                decays[p] = rec[d_k + d_v];
                                betas[p] = rec[d_k + d_v + 1];
                            }
                            k_rows[phase] = local_k;
                            decays[phase] = g_val;
                            betas[phase] = beta_val;

                            float *const q_c = merged_flush_q_contracted_[head];
                            float *const c_out = merged_flush_coeffs_[head];
                            const int epoch_drop = compute_decay_drop(decays, phase + 1);
                            const int min_beta_exp =
                                cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFP32(betas, phase + 1);
                            bool contracted_fp64 = false;
                            if (epoch_drop > 0 || min_beta_exp <= -90)
                            {
                                const int min_q_in =
                                    cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFP32(local_q, d_k);
                                if (epoch_drop >= 255 || min_beta_exp <= -90 ||
                                    (min_q_in < 128 && (min_q_in - epoch_drop) < -100))
                                {
                                    cpu_gdn_epoch::subnormal_safe_avx512::contractEpochQueriesSubnormalSafe(
                                        d_k, k_rows, decays, betas, local_q, d_k, phase, 1, q_c, c_out);
                                    contracted_fp64 = true;
                                }
                            }
                            if (!contracted_fp64)
                            {
                                std::memcpy(q_c, local_q, static_cast<size_t>(d_k) * sizeof(float));
                                for (int p = phase; p >= 0; --p)
                                    c_out[p] = prepareAdjustedGDNReadout(q_c, k_rows[p], decays[p], betas[p], d_k, q_c);
                            }
                            const int min_q_exp =
                                cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFP32(q_c, d_k);
                            const int min_c_exp =
                                cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFP32(c_out, phase + 1);
                            // Separate 8-pass flush subnormal risk (`f_mask`) from 1-pass projection
                            // risk (`p_mask`) and <=8-step `coeffs * v_rows` tail risk (`c_tail`).
                            // `min_c_exp` and `min_q_exp` never enter the 8-step flush!
                            std::uint8_t f_mask = 0u;
                            std::uint8_t p_mask = 0u;
                            for (int k_s = 0; k_s < 8; ++k_s)
                            {
                                const int se = std::min(
                                    static_cast<int>(merged_decode_strip8_min_exp_[head][2 * k_s]),
                                    static_cast<int>(merged_decode_strip8_min_exp_[head][2 * k_s + 1]));
                                const bool flush_fp64 =
                                    (epoch_drop >= 255) || (se <= -127) || (min_beta_exp <= -90) ||
                                    (se < 127 && (se - epoch_drop) < -122);
                                const bool proj_fp64 =
                                    (min_q_exp <= -127) || (se <= -127) ||
                                    (se <= -100 && min_q_exp < 128 && (se + min_q_exp) < -126);
                                if (flush_fp64)
                                    f_mask |= static_cast<std::uint8_t>(1u << k_s);
                                else if (proj_fp64)
                                    p_mask |= static_cast<std::uint8_t>(1u << k_s);
                            }
                            merged_flush_fp64_mask_[head] = f_mask;
                            merged_flush_proj_fp64_mask_[head] = p_mask;
                            merged_flush_ctail_fp64_[head] = (min_c_exp <= -127) ? 1u : 0u;
                        }
                        cpu::retainedTeamBarrier();

                        // Phase 2: LPT dynamic work-stealing — subnormal 8-col flush strips FIRST
                        // (~14 us each) so 16+ workers drain them in parallel while clean 32-col
                        // pairs run single-read/single-write fused AVX-512!
                        struct FlushTask
                        {
                            std::uint8_t head;
                            std::uint8_t fi;
                            std::uint8_t width; // 8 (flush_fp64), 16 (clean/proj_fp64), or 32 (clean)
                            std::uint8_t mode;  // 0=clean, 1=flush_fp64, 2=proj_fp64_only_clean_flush
                        };
                        FlushTask tasks[kMaxMergedDecodeAtomicHeads * 16];
                        int n_tasks = 0;
                        for (int head = 0; head < n_heads; ++head)
                        {
                            const std::uint8_t f_mask = merged_flush_fp64_mask_[head];
                            if (f_mask == 0u)
                                continue;
                            for (int k_s = 0; k_s < 8; ++k_s)
                            {
                                if (f_mask & static_cast<std::uint8_t>(1u << k_s))
                                {
                                    tasks[n_tasks++] = {static_cast<std::uint8_t>(head), static_cast<std::uint8_t>(k_s * 16), 8u, 1u};
                                    tasks[n_tasks++] = {static_cast<std::uint8_t>(head), static_cast<std::uint8_t>(k_s * 16 + 8), 8u, 1u};
                                }
                            }
                        }
                        for (int head = 0; head < n_heads; ++head)
                        {
                            const std::uint8_t f_mask = merged_flush_fp64_mask_[head];
                            const std::uint8_t p_mask = merged_flush_proj_fp64_mask_[head];
                            const std::uint8_t any_mask = static_cast<std::uint8_t>(f_mask | p_mask);
                            for (int pair = 0; pair < 4; ++pair)
                            {
                                const std::uint8_t b0 = static_cast<std::uint8_t>(1u << (2 * pair));
                                const std::uint8_t b1 = static_cast<std::uint8_t>(1u << (2 * pair + 1));
                                if ((any_mask & (b0 | b1)) == 0u)
                                {
                                    tasks[n_tasks++] = {static_cast<std::uint8_t>(head), static_cast<std::uint8_t>(pair * 32), 32u, 0u};
                                }
                                else
                                {
                                    if ((f_mask & b0) == 0u)
                                        tasks[n_tasks++] = {static_cast<std::uint8_t>(head), static_cast<std::uint8_t>(pair * 32), 16u,
                                                            static_cast<std::uint8_t>((p_mask & b0) ? 2u : 0u)};
                                    if ((f_mask & b1) == 0u)
                                        tasks[n_tasks++] = {static_cast<std::uint8_t>(head), static_cast<std::uint8_t>(pair * 32 + 16), 16u,
                                                            static_cast<std::uint8_t>((p_mask & b1) ? 2u : 0u)};
                                }
                            }
                        }

                        for (;;)
                        {
                            const int idx = merged_decode_flush_cursor_.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= n_tasks)
                                break;
                            const FlushTask t = tasks[idx];
                            const int head = static_cast<int>(t.head);
                            const int fi = static_cast<int>(t.fi);
                            const int w = static_cast<int>(t.width);
                            float *const initial = state + static_cast<size_t>(head) * layout.headFloats();
                            float *const mat = initial + 1;
                            const float *const v_head = v_base + static_cast<size_t>(head) * static_cast<size_t>(d_v);
                            float *const out_head = output + static_cast<size_t>(head) * static_cast<size_t>(d_v);
                            const int phase = CPUGDNStateLayout::kPeriod - 1;
                            const float *k_rows[CPUGDNStateLayout::kPeriod];
                            const float *v_rows[CPUGDNStateLayout::kPeriod];
                            float decays[CPUGDNStateLayout::kPeriod];
                            float betas[CPUGDNStateLayout::kPeriod];
                            for (int p = 0; p < phase; ++p)
                            {
                                const float *rec = layout.record(initial, p);
                                k_rows[p] = rec;
                                v_rows[p] = rec + d_k;
                                decays[p] = rec[d_k + d_v];
                                betas[p] = rec[d_k + d_v + 1];
                            }
                            k_rows[phase] = merged_flush_local_k_[head];
                            v_rows[phase] = v_head;
                            decays[phase] = merged_flush_g_[head];
                            betas[phase] = merged_flush_beta_[head];

                            if (t.mode == 1u)
                            {
                                const int next_me = projectAndFlushStrip1x8SubnormalSafeMagicAVX512(
                                    d_k, d_v, phase, fi, mat, k_rows, v_rows, decays, betas,
                                    merged_flush_q_contracted_[head], merged_flush_coeffs_[head], out_head);
                                merged_decode_strip8_min_exp_[head][fi / 8] = encode_stripe_exp(next_me);
                            }
                            else
                            {
                                const bool proj_fp64_only = (t.mode == 2u);
                                const bool c_tail_fp64 = (merged_flush_ctail_fp64_[head] != 0u);
                                std::uint32_t tile_min32 = 0x7F800000u;
                                if (proj_fp64_only)
                                {
                                    projectStripe1x16SubnormalSafeFastAVX512(
                                        d_k, d_v, phase, fi, mat, v_rows,
                                        merged_flush_q_contracted_[head], merged_flush_coeffs_[head], out_head);
                                    tile_min32 = projectAndFlushCleanTileAVX512<1, true>(
                                        d_k, d_v, phase, fi, mat, k_rows, v_rows, decays, betas,
                                        merged_flush_q_contracted_[head], merged_flush_coeffs_[head], out_head,
                                        c_tail_fp64);
                                }
                                else if (w == 32)
                                {
                                    tile_min32 = projectAndFlushCleanTileAVX512<2, false>(
                                        d_k, d_v, phase, fi, mat, k_rows, v_rows, decays, betas,
                                        merged_flush_q_contracted_[head], merged_flush_coeffs_[head], out_head,
                                        c_tail_fp64);
                                }
                                else
                                {
                                    tile_min32 = projectAndFlushCleanTileAVX512<1, false>(
                                        d_k, d_v, phase, fi, mat, k_rows, v_rows, decays, betas,
                                        merged_flush_q_contracted_[head], merged_flush_coeffs_[head], out_head,
                                        c_tail_fp64);
                                }
                                const std::int8_t enc = encode_stripe_exp(
                                    cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFromAbs32(tile_min32));
                                for (int s8 = fi / 8; s8 < (fi + w) / 8; ++s8)
                                    merged_decode_strip8_min_exp_[head][s8] = enc;
                            }

                            if (merged_decode_head_done_[static_cast<size_t>(head)].count.fetch_add(
                                    w, std::memory_order_acq_rel) + w == d_v)
                            {
                                merged_decode_head_done_[static_cast<size_t>(head)].count.store(
                                    0, std::memory_order_relaxed);
                                cpu_gdn_epoch::finalizeValueSliceState(
                                    layout, initial, merged_flush_local_k_[head], v_head,
                                    &merged_flush_g_[head], &merged_flush_beta_[head],
                                    1, d_k, v_stride, 1);
                                if (post_head_fn)
                                    post_head_fn(head, post_head_ctx);
                            }
                        }
                        cpu::retainedTeamBarrier();
                        if (tid == 0 && stripe_exp_cache_usable && latched_phase >= 0)
                        {
                            merged_decode_stripe_exp_valid_ = true;
                            merged_decode_last_state_ = state;
                            merged_decode_last_phase_ = latched_phase;
                        }
                        return;
                    }
#endif
                    auto run_head_stripes = [&](int head, int stripe_lo, int stripe_hi) {
                        const int stripes_done_here = stripe_hi - stripe_lo;
                        const int v_begin = stripe_lo * 16;
                        const int v_end = stripe_hi * 16;

                        alignas(64) float local_q[512];
                        alignas(64) float local_k[512];
                        const int qk_head = head % prepared_qk_heads;
                        int source_head = static_cast<int>(
                            (static_cast<int64_t>(qk_head) + global_v_head_offset) % n_k_heads);
                        if (source_head < 0)
                            source_head += n_k_heads;
                        const float *q_src = q_base + static_cast<size_t>(source_head) * static_cast<size_t>(d_k);
                        const float *k_src = k_base + static_cast<size_t>(source_head) * static_cast<size_t>(d_k);
                        if (use_qk_l2norm)
                            gdn_preprocess_qk_l2norm(q_src, k_src, local_q, local_k, d_k, scale_val, l2_eps);
                        else
                            gdn_preprocess_qk_scale(q_src, k_src, local_q, local_k, d_k, scale_val);

                        const float x_alpha = alpha[head] + dt_bias[head];
                        const float sp = (x_alpha > 20.0f) ? x_alpha : std::log1p(std::exp(x_alpha));
                        const float g_val = std::exp(A_log[head] * sp);
                        const float beta_val = 1.0f / (1.0f + std::exp(-beta_raw[head]));
                        const size_t offset = static_cast<size_t>(head) * layout.headFloats();
                        float *const initial = state + offset;
                        const float *const v_head = v_base + static_cast<size_t>(head) * static_cast<size_t>(d_v);
                        float *const out_head = output + static_cast<size_t>(head) * static_cast<size_t>(d_v);

                        const int phase = static_cast<int>(initial[0]);
                        const bool is_flush = (phase + 1 == CPUGDNStateLayout::kPeriod);
                        const float *k_rows[CPUGDNStateLayout::kPeriod];
                        const float *v_rows[CPUGDNStateLayout::kPeriod];
                        float decays[CPUGDNStateLayout::kPeriod];
                        float betas[CPUGDNStateLayout::kPeriod];
                        for (int p = 0; p < phase; ++p)
                        {
                            const float *rec = layout.record(initial, p);
                            k_rows[p] = rec;
                            v_rows[p] = rec + d_k;
                            decays[p] = rec[d_k + d_v];
                            betas[p] = rec[d_k + d_v + 1];
                        }
                        k_rows[phase] = local_k;
                        v_rows[phase] = v_head;
                        decays[phase] = g_val;
                        betas[phase] = beta_val;

                        alignas(64) float q_contracted[512];
                        alignas(64) float coeffs[CPUGDNStateLayout::kPeriod];
                        const int epoch_drop = compute_decay_drop(decays, phase + 1);
                        bool contracted_fp64 = false;
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                        int min_beta_exp = 128;
                        if (can_subnormal_avx512)
                        {
                            min_beta_exp =
                                cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFP32(betas, phase + 1);
                            if (epoch_drop > 0 || min_beta_exp <= -90)
                            {
                                const int min_q_in =
                                    cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFP32(local_q, d_k);
                                if (epoch_drop >= 255 || min_beta_exp <= -90 ||
                                    (min_q_in < 128 && (min_q_in - epoch_drop) < -100))
                                {
                                    cpu_gdn_epoch::subnormal_safe_avx512::contractEpochQueriesSubnormalSafe(
                                        d_k, k_rows, decays, betas, local_q, d_k, phase, 1,
                                        q_contracted, coeffs);
                                    contracted_fp64 = true;
                                }
                            }
                        }
#endif
                        if (!contracted_fp64)
                        {
                            std::memcpy(q_contracted, local_q, static_cast<size_t>(d_k) * sizeof(float));
                            for (int p = phase; p >= 0; --p)
                            {
                                coeffs[p] = prepareAdjustedGDNReadout(
                                    q_contracted, k_rows[p], decays[p], betas[p], d_k, q_contracted);
                            }
                        }

                        // Per-(head, 16-col stripe) subnormal risk check with zero extra memory
                        // pass on the 7/8 non-flush tokens (since `initial + 1` is immutable
                        // between epoch flushes and updated for free from `min_nz32`/`min_nz64`).
                        bool handled_subnormal_safe = false;
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                        if (can_subnormal_avx512 && stripe_exp_cache_usable)
                        {
                            const int min_q_exp =
                                cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFP32(q_contracted, d_k);
                            const int min_c_exp =
                                cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFP32(coeffs, phase + 1);
                            const int n_stripes_here = stripe_hi - stripe_lo;
                            std::int8_t s_exp[kMaxMergedDecodeStripesPerHead];
                            if (exp_cache_valid)
                            {
                                for (int k_s = 0; k_s < n_stripes_here; ++k_s)
                                {
                                    const int st = stripe_lo + k_s;
                                    s_exp[k_s] = std::min(
                                        merged_decode_strip8_min_exp_[head][2 * st],
                                        merged_decode_strip8_min_exp_[head][2 * st + 1]);
                                }
                            }
                            else
                            {
                                const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
                                const __m512i zero_i = _mm512_setzero_si512();
                                __m512i min_nz[kMaxMergedDecodeStripesPerHead];
                                for (int k_s = 0; k_s < n_stripes_here; ++k_s)
                                    min_nz[k_s] = _mm512_set1_epi32(0x7F800000);
                                const float *const mat_ro = initial + 1;
                                for (int j = 0; j < d_k; ++j)
                                {
                                    const float *row =
                                        mat_ro + static_cast<size_t>(j) * static_cast<size_t>(d_v) + v_begin;
                                    for (int k_s = 0; k_s < n_stripes_here; ++k_s)
                                    {
                                        const __m512i absv = _mm512_and_si512(
                                            _mm512_castps_si512(_mm512_loadu_ps(row + k_s * 16)), abs_mask);
                                        const __mmask16 nz = _mm512_cmpneq_epi32_mask(absv, zero_i);
                                        min_nz[k_s] = _mm512_mask_min_epu32(min_nz[k_s], nz, min_nz[k_s], absv);
                                    }
                                }
                                for (int k_s = 0; k_s < n_stripes_here; ++k_s)
                                {
                                    const int me = cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFromAbs32(
                                        static_cast<std::uint32_t>(_mm512_reduce_min_epu32(min_nz[k_s])));
                                    const std::int8_t enc = encode_stripe_exp(me);
                                    s_exp[k_s] = enc;
                                    const int st = stripe_lo + k_s;
                                    merged_decode_strip8_min_exp_[head][2 * st] = enc;
                                    merged_decode_strip8_min_exp_[head][2 * st + 1] = enc;
                                }
                            }
                            std::uint8_t stripe_fp64_mask = 0u;
                            const bool c_tail_fp64 = (min_c_exp <= -127);
                            for (int k_s = 0; k_s < n_stripes_here; ++k_s)
                            {
                                const int se = static_cast<int>(s_exp[k_s]);
                                const bool p_fp64 =
                                    (min_q_exp <= -127) ||
                                    (se <= -127) ||
                                    (se <= -100 && min_q_exp < 128 && (se + min_q_exp) < -126);
                                const bool f_fp64 =
                                    is_flush &&
                                    ((epoch_drop >= 255) ||
                                     (se <= -127) ||
                                     (min_beta_exp <= -90) ||
                                     (se < 127 && (se - epoch_drop) < -122));
                                if (p_fp64 || f_fp64)
                                    stripe_fp64_mask |= static_cast<std::uint8_t>(1u << k_s);
                            }
                            if (stripe_fp64_mask != 0u || c_tail_fp64)
                            {
                                float *const mat = initial + 1;
                                for (int k_s = 0; k_s < n_stripes_here; ++k_s)
                                {
                                    const int fi = (stripe_lo + k_s) * 16;
                                    const int st = stripe_lo + k_s;
                                    if (stripe_fp64_mask & static_cast<std::uint8_t>(1u << k_s))
                                    {
                                        if (is_flush)
                                        {
                                            const int me0 = projectAndFlushStrip1x8SubnormalSafeMagicAVX512(
                                                d_k, d_v, phase, fi, mat, k_rows, v_rows, decays, betas,
                                                q_contracted, coeffs, out_head);
                                            const int me1 = projectAndFlushStrip1x8SubnormalSafeMagicAVX512(
                                                d_k, d_v, phase, fi + 8, mat, k_rows, v_rows, decays, betas,
                                                q_contracted, coeffs, out_head);
                                            merged_decode_strip8_min_exp_[head][2 * st] = encode_stripe_exp(me0);
                                            merged_decode_strip8_min_exp_[head][2 * st + 1] = encode_stripe_exp(me1);
                                        }
                                        else
                                        {
                                            projectStripe1x16SubnormalSafeFastAVX512(
                                                d_k, d_v, phase, fi, mat,
                                                v_rows, q_contracted, coeffs, out_head);
                                        }
                                    }
                                    else if (is_flush)
                                    {
                                        const std::uint32_t tile_min32 = projectAndFlushCleanTileAVX512<1, false>(
                                            d_k, d_v, phase, fi, mat, k_rows, v_rows, decays, betas,
                                            q_contracted, coeffs, out_head, c_tail_fp64);
                                        const std::int8_t enc = encode_stripe_exp(
                                            cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFromAbs32(tile_min32));
                                        merged_decode_strip8_min_exp_[head][2 * st] = enc;
                                        merged_decode_strip8_min_exp_[head][2 * st + 1] = enc;
                                    }
                                    else if (c_tail_fp64)
                                    {
                                        projectStripe1x16CTailFP64AVX512(
                                            d_k, d_v, phase, fi, mat, v_rows, q_contracted, coeffs, out_head);
                                    }
                                    else
                                    {
                                        projectPrecomputedTilePrefetchedAVX512<1>(
                                            d_k, d_v, mat, v_rows, q_contracted, coeffs,
                                            phase, fi, out_head);
                                    }
                                }
                                handled_subnormal_safe = true;
                            }
                        }
#endif
                        if (!handled_subnormal_safe)
                        {
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                        if (is_flush && can_subnormal_avx512 && stripe_exp_cache_usable && d_k <= 128 &&
                            ((v_end - v_begin) % 32) == 0 && (v_begin % 16) == 0)
                        {
                            float *const mat = initial + 1;
                            for (int fi = v_begin; fi < v_end; fi += 32)
                            {
                                const std::uint32_t tile_min32 = projectAndFlushCleanTileAVX512<2, false>(
                                    d_k, d_v, phase, fi, mat, k_rows, v_rows, decays, betas,
                                    q_contracted, coeffs, out_head, false);
                                if (stripe_exp_cache_usable)
                                {
                                    const std::int8_t enc = encode_stripe_exp(
                                        cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFromAbs32(tile_min32));
                                    for (int s8 = fi / 8; s8 < (fi + 32) / 8; ++s8)
                                        merged_decode_strip8_min_exp_[head][s8] = enc;
                                }
                            }
                            handled_subnormal_safe = true;
                        }
#endif
                        }
                        if (!handled_subnormal_safe)
                        {
                        // Project disjoint [v_begin, v_end) directly on key-major `initial + 1` (row stride d_v).
                        int vi = v_begin;
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                        if (isa == ISALevel::AVX512)
                        {
                            for (; vi + 128 <= v_end; vi += 128)
                                projectPrecomputedTilePrefetchedAVX512<8>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head);
                            for (; vi + 64 <= v_end; vi += 64)
                                projectPrecomputedTilePrefetchedAVX512<4>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head);
                            for (; vi + 32 <= v_end; vi += 32)
                                projectPrecomputedTilePrefetchedAVX512<2>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head);
                            for (; vi + 16 <= v_end; vi += 16)
                                projectPrecomputedTilePrefetchedAVX512<1>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head);
                        }
#elif defined(__AVX512F__)
                        if (isa == ISALevel::AVX512)
                        {
                            for (; vi + 64 <= v_end; vi += 64)
                                cpu_gdn_epoch::projectPrecomputedTile<cpu_gdn_epoch::SIMD512, 1, 4>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head, v_stride);
                            for (; vi + 32 <= v_end; vi += 32)
                                cpu_gdn_epoch::projectPrecomputedTile<cpu_gdn_epoch::SIMD512, 1, 2>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head, v_stride);
                            for (; vi + 16 <= v_end; vi += 16)
                                cpu_gdn_epoch::projectPrecomputedTile<cpu_gdn_epoch::SIMD512, 1, 1>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head, v_stride);
                        }
#endif
#if defined(__AVX2__)
                        if (isa >= ISALevel::AVX2)
                        {
                            for (; vi + 64 <= v_end; vi += 64)
                                projectPrecomputedTilePrefetchedAVX2<8>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head);
                            for (; vi + 32 <= v_end; vi += 32)
                                projectPrecomputedTilePrefetchedAVX2<4>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head);
                            for (; vi + 8 <= v_end; vi += 8)
                                projectPrecomputedTilePrefetchedAVX2<1>(
                                    d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head);
                        }
#endif
#if LLAMINAR_COMPILED_WITH_NEON
                        for (; vi + 32 <= v_end; vi += 32)
                            cpu_gdn_epoch::projectPrecomputedTile<cpu_gdn_epoch::Probe128, 1, 8>(
                                d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head, v_stride);
                        for (; vi + 4 <= v_end; vi += 4)
                            cpu_gdn_epoch::projectPrecomputedTile<cpu_gdn_epoch::Probe128, 1, 1>(
                                d_k, d_v, initial + 1, v_rows, q_contracted, coeffs, phase, vi, out_head, v_stride);
#endif
                        for (; vi < v_end; ++vi)
                        {
                            float sum = 0.0f;
                            for (int j = 0; j < d_k; ++j)
                                sum = std::fma((initial + 1)[static_cast<size_t>(j) * d_v + vi], q_contracted[j], sum);
                            for (int p = 0; p <= phase; ++p)
                                sum = std::fma(coeffs[p], v_rows[p][vi], sum);
                            out_head[vi] = sum;
                        }

                        // On epoch boundary (1 of every 8 tokens), flush disjoint [v_begin, v_end) in place.
                        // Stage each <=32-column tile (`<=16 KiB`) into contiguous L1d scratch so
                        // key-major `d_v=128` (512B power-of-2 stride!) never triggers 8-way L1d
                        // set-associativity thrashing across the 8 sequential flush passes!
                        if (is_flush)
                        {
                            float *const mat = initial + 1;
                            int fi = v_begin;
                            if (d_k <= 128)
                            {
                                alignas(64) float local_tile[128 * 32];
                                while (fi < v_end)
                                {
                                    std::uint32_t tile_min32 = 0x7F800000u;
                                    const int tile_w = (fi + 32 <= v_end) ? 32 : (v_end - fi);
                                    for (int j = 0; j < d_k; ++j)
                                    {
                                        std::memcpy(
                                            local_tile + static_cast<size_t>(j) * static_cast<size_t>(tile_w),
                                            mat + static_cast<size_t>(j) * static_cast<size_t>(d_v) + fi,
                                            static_cast<size_t>(tile_w) * sizeof(float));
                                    }
                                    const float *v_rows_shifted[CPUGDNStateLayout::kPeriod];
                                    for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
                                        v_rows_shifted[p] = v_rows[p] + fi;
                                    int lvi = 0;
#if defined(__AVX512F__)
                                    if (isa == ISALevel::AVX512)
                                    {
                                        for (; lvi + 32 <= tile_w; lvi += 32)
                                            cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::SIMD512, 2>(
                                                d_k, tile_w, local_tile, k_rows, v_rows_shifted, decays, betas, lvi, tile_min32);
                                        for (; lvi + 16 <= tile_w; lvi += 16)
                                            cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::SIMD512, 1>(
                                                d_k, tile_w, local_tile, k_rows, v_rows_shifted, decays, betas, lvi, tile_min32);
                                    }
#endif
#if defined(__AVX2__)
                                    if (isa >= ISALevel::AVX2)
                                    {
                                        for (; lvi + 32 <= tile_w; lvi += 32)
                                            cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::SIMD256, 4>(
                                                d_k, tile_w, local_tile, k_rows, v_rows_shifted, decays, betas, lvi, tile_min32);
                                        for (; lvi + 8 <= tile_w; lvi += 8)
                                            cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::SIMD256, 1>(
                                                d_k, tile_w, local_tile, k_rows, v_rows_shifted, decays, betas, lvi, tile_min32);
                                    }
#endif
#if LLAMINAR_COMPILED_WITH_NEON
                                    for (; lvi + 16 <= tile_w; lvi += 16)
                                        cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::Probe128, 4>(
                                            d_k, tile_w, local_tile, k_rows, v_rows_shifted, decays, betas, lvi, tile_min32);
                                    for (; lvi + 4 <= tile_w; lvi += 4)
                                        cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::Probe128, 1>(
                                            d_k, tile_w, local_tile, k_rows, v_rows_shifted, decays, betas, lvi, tile_min32);
#endif
                                    for (; lvi < tile_w; ++lvi)
                                    {
                                        float proj = 0.0f;
                                        for (int j = 0; j < d_k; ++j)
                                        {
                                            const float decayed = local_tile[static_cast<size_t>(j) * static_cast<size_t>(tile_w) + lvi] * decays[0];
                                            local_tile[static_cast<size_t>(j) * static_cast<size_t>(tile_w) + lvi] = decayed;
                                            proj = std::fma(decayed, k_rows[0][j], proj);
                                        }
                                        for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
                                        {
                                            const float delta = (v_rows_shifted[p][lvi] - proj) * betas[p];
                                            if (p + 1 < CPUGDNStateLayout::kPeriod)
                                            {
                                                float next_proj = 0.0f;
                                                for (int j = 0; j < d_k; ++j)
                                                {
                                                    float *target = local_tile + static_cast<size_t>(j) * static_cast<size_t>(tile_w) + lvi;
                                                    const float updated = std::fma(k_rows[p][j], delta, *target);
                                                    const float decayed = updated * decays[p + 1];
                                                    next_proj = std::fma(decayed, k_rows[p + 1][j], next_proj);
                                                    *target = decayed;
                                                }
                                                proj = next_proj;
                                            }
                                            else
                                            {
                                                for (int j = 0; j < d_k; ++j)
                                                {
                                                    float *target = local_tile + static_cast<size_t>(j) * static_cast<size_t>(tile_w) + lvi;
                                                    *target = std::fma(k_rows[p][j], delta, *target);
                                                }
                                            }
                                        }
                                    }
                                    for (int j = 0; j < d_k; ++j)
                                    {
                                        std::memcpy(
                                            mat + static_cast<size_t>(j) * static_cast<size_t>(d_v) + fi,
                                            local_tile + static_cast<size_t>(j) * static_cast<size_t>(tile_w),
                                            static_cast<size_t>(tile_w) * sizeof(float));
                                    }
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)
                                    if (can_subnormal_avx512 && stripe_exp_cache_usable)
                                    {
                                        const std::int8_t enc = encode_stripe_exp(
                                            cpu_gdn_epoch::subnormal_safe_avx512::minNonzeroExpFromAbs32(tile_min32));
                                        for (int s8 = fi / 8; s8 < (fi + tile_w) / 8; ++s8)
                                            merged_decode_strip8_min_exp_[head][s8] = enc;
                                    }
#endif
                                    fi += tile_w;
                                }
                            }
                            else
                            {
                                std::uint32_t dummy_min = 0x7F800000u;
#if defined(__AVX512F__)
                                if (isa == ISALevel::AVX512)
                                {
                                    for (; fi + 32 <= v_end; fi += 32)
                                        cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::SIMD512, 2>(
                                            d_k, d_v, mat, k_rows, v_rows, decays, betas, fi, dummy_min);
                                    for (; fi + 16 <= v_end; fi += 16)
                                        cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::SIMD512, 1>(
                                            d_k, d_v, mat, k_rows, v_rows, decays, betas, fi, dummy_min);
                                }
#endif
#if defined(__AVX2__)
                                if (isa >= ISALevel::AVX2)
                                {
                                    for (; fi + 32 <= v_end; fi += 32)
                                        cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::SIMD256, 4>(
                                            d_k, d_v, mat, k_rows, v_rows, decays, betas, fi, dummy_min);
                                    for (; fi + 8 <= v_end; fi += 8)
                                        cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::SIMD256, 1>(
                                            d_k, d_v, mat, k_rows, v_rows, decays, betas, fi, dummy_min);
                                }
#endif
#if LLAMINAR_COMPILED_WITH_NEON
                                for (; fi + 16 <= v_end; fi += 16)
                                    cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::Probe128, 4>(
                                        d_k, d_v, mat, k_rows, v_rows, decays, betas, fi, dummy_min);
                                for (; fi + 4 <= v_end; fi += 4)
                                    cpu_gdn_epoch::flushCompactTile<cpu_gdn_epoch::Probe128, 1>(
                                        d_k, d_v, mat, k_rows, v_rows, decays, betas, fi, dummy_min);
#endif
                                for (; fi < v_end; ++fi)
                                {
                                    float proj = 0.0f;
                                    for (int j = 0; j < d_k; ++j)
                                    {
                                        const float decayed = mat[static_cast<size_t>(j) * d_v + fi] * decays[0];
                                        mat[static_cast<size_t>(j) * d_v + fi] = decayed;
                                        proj = std::fma(decayed, k_rows[0][j], proj);
                                    }
                                    for (int p = 0; p < CPUGDNStateLayout::kPeriod; ++p)
                                    {
                                        const float delta = (v_rows[p][fi] - proj) * betas[p];
                                        if (p + 1 < CPUGDNStateLayout::kPeriod)
                                        {
                                            float next_proj = 0.0f;
                                            for (int j = 0; j < d_k; ++j)
                                            {
                                                float *target = mat + static_cast<size_t>(j) * d_v + fi;
                                                const float updated = std::fma(k_rows[p][j], delta, *target);
                                                const float decayed = updated * decays[p + 1];
                                                next_proj = std::fma(decayed, k_rows[p + 1][j], next_proj);
                                                *target = decayed;
                                            }
                                            proj = next_proj;
                                        }
                                        else
                                        {
                                            for (int j = 0; j < d_k; ++j)
                                            {
                                                float *target = mat + static_cast<size_t>(j) * d_v + fi;
                                                *target = std::fma(k_rows[p][j], delta, *target);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        } // !handled_subnormal_safe

                        if (stripes_done_here >= stripes_per_head ||
                            merged_decode_head_done_[static_cast<size_t>(head)].count.fetch_add(
                                stripes_done_here, std::memory_order_acq_rel) + stripes_done_here == stripes_per_head)
                        {
                            if (stripes_done_here < stripes_per_head)
                                merged_decode_head_done_[static_cast<size_t>(head)].count.store(
                                    0, std::memory_order_relaxed);
                            cpu_gdn_epoch::finalizeValueSliceState(
                                layout, initial, local_k, v_head, &g_val, &beta_val,
                                1, d_k, v_stride, 1);
                            if (post_head_fn)
                                post_head_fn(head, post_head_ctx);
                        }
                    };
                    for (int s = s_begin; s < s_end;)
                    {
                        const int head = s / stripes_per_head;
                        const int head_s_begin = head * stripes_per_head;
                        const int head_s_end = head_s_begin + stripes_per_head;
                        const int run_end = std::min(s_end, head_s_end);
                        run_head_stripes(head, s - head_s_begin, run_end - head_s_begin);
                        s = run_end;
                    }
                    cpu::retainedTeamBarrier();
                    // Update cache state AFTER the team barrier so no thread can read
                    // merged_decode_last_phase_ or state[0] concurrently with this write.
                    if (tid == 0 && stripe_exp_cache_usable && latched_phase >= 0)
                    {
                        merged_decode_stripe_exp_valid_ = true;
                        merged_decode_last_state_ = state;
                        merged_decode_last_phase_ = latched_phase;
                    }
                    return;
                }
            }
#pragma omp for schedule(static) nowait
            for (int head = 0; head < n_heads; ++head)
            {
                alignas(64) float local_q[512];
                alignas(64) float local_k[512];
                const int qk_head = head % prepared_qk_heads;
                int source_head = static_cast<int>(
                    (static_cast<int64_t>(qk_head) + global_v_head_offset) % n_k_heads);
                if (source_head < 0)
                    source_head += n_k_heads;
                const float *q_src = q_base + static_cast<size_t>(source_head) * static_cast<size_t>(d_k);
                const float *k_src = k_base + static_cast<size_t>(source_head) * static_cast<size_t>(d_k);
                if (use_qk_l2norm)
                    gdn_preprocess_qk_l2norm(q_src, k_src, local_q, local_k, d_k, scale_val, l2_eps);
                else
                    gdn_preprocess_qk_scale(q_src, k_src, local_q, local_k, d_k, scale_val);

                const float x = alpha[head] + dt_bias[head];
                const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
                const float g_val = std::exp(A_log[head] * sp);
                const float beta_val = 1.0f / (1.0f + std::exp(-beta_raw[head]));
                const size_t offset = static_cast<size_t>(head) * layout.headFloats();
                float *initial = state + offset;
                (void)cpu_gdn_epoch::run(
                    layout, initial, initial,
                    local_q, local_k, v_base + static_cast<size_t>(head) * static_cast<size_t>(d_v),
                    &g_val, &beta_val,
                    1, d_k, qkv_stride, n_heads,
                    output + static_cast<size_t>(head) * static_cast<size_t>(d_v), v_stride,
                    nullptr, 0);
                if (post_head_fn)
                    post_head_fn(head, post_head_ctx);
            }
            cpu::retainedTeamBarrier();
        };
        OMP_WORKSHARE_REGION(do_work);
        return true;
    }

    bool CPUGatedDeltaNet::prepareMergedVerifierScratch(
        int live_rows, int n_k_heads, int n_heads, int d_k, int d_v)
    {
        invalidateSharedCaptureState();
        if (live_rows <= 0 || n_k_heads <= 0 || n_heads <= 0 || d_k <= 0 || d_v <= 0)
            return false;
        const int prepared_qk_heads = std::min(n_k_heads, n_heads);
        ensureScratch(live_rows, prepared_qk_heads, n_heads, d_k);
        if (shared_slots_ != nullptr)
        {
            if (!prepareShared(1, live_rows, n_heads, d_k, d_v))
                return false;
        }
        return true;
    }

    bool CPUGatedDeltaNet::executeMergedVerifierInTeam(
        const float *merged_qkv, int qkv_stride,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, float *state,
        int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
        int global_v_head_offset, bool use_qk_l2norm,
        float *state_snapshots, int snapshot_stride_floats,
        int max_snapshot_rows,
        void (*post_head_fn)(int head, void *user_ctx),
        void *post_head_ctx)
    {
        const int q_src_dim = n_k_heads * d_k;
        const int k_src_dim = n_k_heads * d_k;
        const int v_dim = n_heads * d_v;
        if (!merged_qkv || !alpha || !beta_raw || !A_log || !dt_bias || !output || !state ||
            !state_snapshots || seq_len <= 0 || n_k_heads <= 0 || n_heads <= 0 ||
            d_k <= 0 || d_v <= 0 || d_k > 512 || d_v > 512 ||
            qkv_stride < q_src_dim + k_src_dim + v_dim || max_snapshot_rows < seq_len)
        {
            return false;
        }
        const CPUGDNStateLayout layout(n_heads, d_k, d_v);
        if (!layout.valid(state))
            return false;
        const bool shared_capture = (state_snapshots == shared_slots_);
        const int prepared_qk_heads = std::min(n_k_heads, n_heads);
        const int qk_stride = prepared_qk_heads * d_k;
        const int v_stride = n_heads * d_v;
        const float scale_val = 1.0f / std::sqrt(static_cast<float>(d_k));
        constexpr float l2_eps = 1e-6f;
        const float *const q_base = merged_qkv;
        const float *const k_base = merged_qkv + q_src_dim;
        const float *const v_base = merged_qkv + q_src_dim + k_src_dim;

        // Phase 1: Parallel Q/K normalization + gate preprocessing across (row, head).
        const int qk_tasks = seq_len * prepared_qk_heads;
#pragma omp for schedule(static) nowait
        for (int task = 0; task < qk_tasks; ++task)
        {
            const int t = task / prepared_qk_heads;
            const int head = task % prepared_qk_heads;
            const size_t qk_off = static_cast<size_t>(t) * static_cast<size_t>(qk_stride) +
                                  static_cast<size_t>(head) * static_cast<size_t>(d_k);
            float *q_dst = q_scratch_.data() + qk_off;
            float *k_dst = k_scratch_.data() + qk_off;
            int source_head = static_cast<int>(
                (static_cast<int64_t>(head) + global_v_head_offset) % n_k_heads);
            if (source_head < 0)
                source_head += n_k_heads;
            const float *q_src = q_base + static_cast<size_t>(t) * static_cast<size_t>(qkv_stride) +
                                 static_cast<size_t>(source_head) * static_cast<size_t>(d_k);
            const float *k_src = k_base + static_cast<size_t>(t) * static_cast<size_t>(qkv_stride) +
                                 static_cast<size_t>(source_head) * static_cast<size_t>(d_k);
            if (use_qk_l2norm)
                gdn_preprocess_qk_l2norm(q_src, k_src, q_dst, k_dst, d_k, scale_val, l2_eps);
            else
                gdn_preprocess_qk_scale(q_src, k_src, q_dst, k_dst, d_k, scale_val);
        }
        const int gate_tasks = seq_len * n_heads;
#pragma omp for schedule(static) nowait
        for (int gi = 0; gi < gate_tasks; ++gi)
        {
            const int h = gi % n_heads;
            const float x = alpha[gi] + dt_bias[h];
            const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
            gate_scratch_[static_cast<size_t>(gi)] = std::exp(A_log[h] * sp);
            beta_sig_scratch_[static_cast<size_t>(gi)] = 1.0f / (1.0f + std::exp(-beta_raw[gi]));
        }
        cpu::retainedTeamBarrier();

        // Phase 2: Independent per-head shared-checkpoint recurrence + optional fused post_head_fn.
#pragma omp for schedule(static) nowait
        for (int head = 0; head < n_heads; ++head)
        {
            const size_t offset = static_cast<size_t>(head) * layout.headFloats();
            const int prepared_offset = (head % prepared_qk_heads) * d_k;
            const float *prepared_q = q_scratch_.data() + prepared_offset;
            const float *prepared_k = k_scratch_.data() + prepared_offset;
            float *initial = state + offset;
            if (shared_capture)
            {
                CPUSharedGDNSnapshots shared(
                    layout,
                    shared_slots_ + static_cast<size_t>(head) * CPUSharedGDNSnapshots::headFloats(layout, shared_width_),
                    shared_width_);
                (void)cpu_gdn_epoch::runShared(
                    layout, initial, prepared_q, prepared_k, v_base + static_cast<size_t>(head) * static_cast<size_t>(d_v),
                    gate_scratch_.data() + head, beta_sig_scratch_.data() + head,
                    seq_len, qk_stride, qkv_stride, n_heads,
                    output + static_cast<size_t>(head) * static_cast<size_t>(d_v), v_stride, shared);
            }
            else
            {
                float *snapshots = state_snapshots + offset;
                float *working = snapshots + static_cast<size_t>(seq_len - 1) * static_cast<size_t>(snapshot_stride_floats);
                (void)cpu_gdn_epoch::run(
                    layout, initial, working, prepared_q, prepared_k,
                    v_base + static_cast<size_t>(head) * static_cast<size_t>(d_v),
                    gate_scratch_.data() + head, beta_sig_scratch_.data() + head,
                    seq_len, qk_stride, qkv_stride, n_heads,
                    output + static_cast<size_t>(head) * static_cast<size_t>(d_v), v_stride,
                    snapshots, snapshot_stride_floats);
            }
            if (post_head_fn)
                post_head_fn(head, post_head_ctx);
        }
        if (shared_capture && omp_get_thread_num() == 0)
        {
            shared_valid_ = true;
            shared_preserved_initial_bank_ = state;
            shared_preserved_slots_ = shared_slots_;
        }
        cpu::retainedTeamBarrier();
        return true;
    }

} // namespace llaminar2
