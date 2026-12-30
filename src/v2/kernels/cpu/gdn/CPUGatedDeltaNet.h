/**
 * @file CPUGatedDeltaNet.h
 * @brief CPU implementation of ITensorGatedDeltaNet
 *
 * Fixed-epoch CPU recurrence with shared-prefix and backward-query readout.
 * Serial, grouped and request-batched CPU paths share the same FP32 definition;
 * retained prefix state is identified by its readout arithmetic generation.
 * OpenMP-parallelized across heads.
 *
 * The kernel owns ALL preprocessing:
 * - L2 normalization of Q and K (when use_qk_l2norm is true)
 * - Query scaling by 1/sqrt(d_k)
 * - Gate computation: g = -exp(A_log) * softplus(alpha + dt_bias)
 * - Beta sigmoid: beta_sig = sigmoid(beta_raw)
 *
 * CPU workers own all recurrence and preprocessing storage; no device shadow
 * or alternate readout is selected for grouped execution.
 * Completed per-head telemetry is reduced by this same CPU team; it is not
 * recurrence state, a lifecycle authority, or a second memory/accounting ledger.
 */

#pragma once

#include "kernels/common/HostRequestRows.h"
#include "../../../tensors/TensorKernels.h"
#include "kernels/CPUGDNStateLayout.h"

#include <vector>
#include <array>
#include <atomic>
#include "CPUFixedEpochObservations.h"
#include "utils/PerfStatsCollector.h"
#include "../../common/CPURequestStateBankView.h"

namespace llaminar2
{

    class CPUGatedDeltaNet : public ITensorGatedDeltaNet, public ICPURequestStateBankView
    {
    public:
        /** @brief Bind immutable telemetry identities before any CPU execution. */
        CPUGatedDeltaNet();

        /** @return CPU recurrence matrices always use key-major storage. */
        GDNRecurrenceStateLayout recurrenceStateLayout() const noexcept override
        {
            return GDNRecurrenceStateLayout::KeyMajorValueContiguous;
        }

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
        /** @copydoc ITensorGatedDeltaNet::restoreCPUSharedStateRows */
        bool restoreCPUSharedStateRows(const CPUSharedGDNTransaction &transaction,
            float *destination,const int *rows) override;
        /**
         * @brief Bind retained compact epoch storage without a mutable state clone.
         * @param slots Arena-owned immutable checkpoint/raw-log transaction payload.
         * @param slot_floats Admitted payload capacity in FP32-sized elements.
         * @param rows Flattened row capacity; per-request geometry is authenticated at execution.
         * @throws std::invalid_argument for partial bindings or unrepresentable capacities.
         * Rebinding or clearing retires local direct-publication eligibility;
         * independently owned stage transactions retain their own generation authority.
         */
        void bindCPUSharedStateCapture(float *slots,size_t slot_floats,int rows) override;
        /**
         * @brief Return the exact initial recurrence bank preserved untouched by
         *        the most recent shared verifier capture on @p slots, or nullptr
         *        if the initial bank was mutated (e.g., PublishTerminalState) or
         *        another capture/execution invalidated it.
         */
        const float *sharedPreservedInitialBank(const float *slots) const noexcept
        {
            return (shared_valid_ && slots && shared_preserved_slots_ == slots)
                       ? shared_preserved_initial_bank_
                       : nullptr;
        }

        bool restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream) override;

        /**
         * @brief Commit one captured GDN recurrence state per host request.
         *
         * The method validates all requested rows before changing live state.
         * Single-request grouped transactions publish directly into
         * @p dst_state without allocating a request bank.  Multi-request
         * transactions publish into the bank created by grouped request
         * execution and mirror request zero for the public state ABI.
         *
         * @param dst_state Public live recurrence state for request zero.
         * @param host_row_indices Flat capture row for each request; negative
         *        entries preserve the corresponding live request state.
         * @param request_count Number of request row selections.
         * @param stream Unused by the CPU implementation.
         * @return true when publication is valid and completes atomically.
         */
        bool restoreVerifierStateCaptureRows(
            float *dst_state,
            const int *host_row_indices,
            int request_count,
            void *stream) override;

        bool chunk_forward(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm) override;

        /**
         * @brief Advance CPU recurrence directly from merged QKV source rows.
         *
         * Q/K preprocessing reads the mapped source heads in place and writes
         * only the canonical normalized scratch required by recurrence. V is
         * consumed through its original merged-row stride, so no temporary Q,
         * K, or V matrix is allocated or materialized.
         */
        bool chunkForwardMergedQKV(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, int chunk_size,
            bool use_qk_l2norm) override;

        /**
         * @brief Advance separate Q/K/V rows and publish every post-row state.
         *
         * This explicit dense serialization boundary is a diagnostic oracle.
         * On successful return @p state advances to the final snapshot. Bound
         * production verifier calls instead require immutable shared checkpoints
         * and a shared raw log; they never select dense serialization.
         *
         * @return true when all rows are byte-equivalent to serial decode and
         *         the terminal state is published; false is a fatal bad contract.
         */
        bool chunkForwardWithStateSnapshots(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows) override;

        /**
         * @brief Run the production merged-QKV verifier without mutating live state.
         *
         * Explicit dense storage materializes every row for diagnostics. Bound
         * production storage builds immutable checkpoints and one shared raw log
         * directly, materializing only the accepted row without a working clone.
         * Readouts share checkpoint loads while fixed-position boundaries alone
         * advance the rounded matrix; no production M=1 row replay is used.
         * The input state therefore remains authoritative until the MTP
         * transaction explicitly publishes its accepted row.
         *
         * @return true after all output and snapshot rows are complete; false is
         *         a fatal layout, capacity, aliasing, or execution violation.
         */
        bool chunkForwardMergedQKVWithStateSnapshots(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, int chunk_size, bool use_qk_l2norm,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows) override;

        bool bindServingRowStates(const std::vector<float *> *states) override
        {
            serving_row_states_ = states;
            return true;
        }

        bool chunkForwardBatchedRequestsWithHostSeqLens(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm,
            const int *host_request_seq_lens) override;

        bool chunkForwardBatchedMergedQKVWithHostSeqLens(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, bool use_qk_l2norm,
            const int *host_request_seq_lens) override;

        bool restoreStateFromSnapshot(
            float *state, const float *state_snapshots,
            int snapshot_row, int snapshot_stride_floats,
            int state_floats, void *stream = nullptr) override;

        bool recurrent_step(
            const float *q, const float *k, const float *v,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int n_heads, int d_k, int d_v,
            bool use_qk_l2norm) override;

        /**
         * @brief Pre-size single-token decode scratch on the owner thread before entering an OpenMP team.
         * @param n_k_heads Key/query head count.
         * @param n_heads Local value head count.
         * @param d_k Key/query dimension per head.
         */
        void prepareMergedDecodeScratch(int n_k_heads, int n_heads, int d_k, const float *state = nullptr);

        /**
         * @brief Execute one-token merged-QKV GDN recurrence inside the caller's active OpenMP team.
         * @pre @ref prepareMergedDecodeScratch was called on the owner thread before the team started.
         * @details Preserves exact bitwise arithmetic of @ref chunkForwardMergedQKV for `seq_len=1`
         *          with zero extra OpenMP forks and zero per-call heap allocations.
         */
        bool executeMergedDecodeInTeam(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, bool use_qk_l2norm,
            void (*post_head_fn)(int head, void *user_ctx) = nullptr,
            void *post_head_ctx = nullptr);

        /**
         * @brief Pre-size multi-row grouped verifier scratch and shared-epoch metadata on thread 0.
         */
        bool prepareMergedVerifierScratch(int live_rows, int n_k_heads, int n_heads, int d_k, int d_v);

        /**
         * @brief Execute multi-row merged-QKV grouped verifier recurrence inside an active OpenMP team.
         * @pre @ref prepareMergedVerifierScratch succeeded on thread 0 before the team started.
         * @details Preserves exact bitwise arithmetic of @ref chunkForwardMergedQKVWithStateSnapshots
         *          with zero extra OpenMP forks and optional fused per-head post-processing.
         */
        bool executeMergedVerifierInTeam(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, bool use_qk_l2norm,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows,
            void (*post_head_fn)(int head, void *user_ctx) = nullptr,
            void *post_head_ctx = nullptr);

    private:
        /// Serving-row states bound for the next request-batched call (not owned).
        const std::vector<float *> *serving_row_states_ = nullptr;

        /** @brief Same-kernel per-call telemetry, reset/reduced/published by its existing team. */
        CPUFixedEpochObservations epoch_counter_observations_{};
        /** @brief One team-owner-sealed choice for this call, never model policy. */
        bool epoch_counter_collection_enabled_ = false;
        /**
         * @brief Seal one collection choice and initialize its transient total.
         * @return The same immutable local choice to every current team member.
         * All members enter the unconditional existing single-owner boundary;
         * its barrier publishes the flag before any conditional workshare.
         */
        bool beginEpochCounterObservations();
        /** @brief Narrow device-free peer authenticates only team-choice sealing. */
        friend class CPUGDNObservationTestPeer;
        /** @brief Cold metadata only; collector records/epochs remain collector-owned. */
        std::array<PerfStatsCollector::CounterIdentity, 15> epoch_counter_identities_;
        /**
         * @brief Publish reduced actual work once after the numeric workshare.
         * @param dk Key width of each observed head.
         * @param dv Value width of each observed head.
         * Zero completed heads create no records; no model/lifecycle value is read.
         */
        void publishEpochCounterObservations(int dk, int dv) const;

        /**
         * @brief Read-only source layout consumed by the shared prefill kernel.
         *
         * Q, K, and V bases may belong to separate compact matrices or to
         * subregions of one merged row. Row strides and modular Q/K head mapping
         * make that distinction explicit without branching in model-graph code.
         */
        struct ChunkInputView
        {
            const float *q = nullptr;
            const float *k = nullptr;
            const float *v = nullptr;
            int q_row_stride = 0;
            int k_row_stride = 0;
            int v_row_stride = 0;
            int n_k_heads = 0;
            int global_v_head_offset = 0;
            const char *layout_name = nullptr;
        };

        /**
         * @brief Define whether snapshot execution commits its terminal state.
         *
         * Grouped verifier execution must leave live decode state untouched until
         * the accepted row is selected, whereas the legacy explicit snapshot API
         * promises to advance its supplied state to the terminal row.  Keeping
         * that distinction typed prevents a caller from accidentally selecting
         * ownership semantics through pointer aliasing or an informal boolean.
         */
        enum class InputStateDisposition
        {
            PublishTerminalState,
            PreserveInitialState,
        };

        /// Compute gate values: g = A_log * softplus(alpha + dt_bias), beta_sig = sigmoid(beta_raw)
        static void computeGates(
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *g_out, float *beta_sig_out,
            int seq_len, int n_heads);

        /// L2 normalize vectors per head
        static void l2normalize(float *data, int seq_len, int n_heads, int head_dim);

        /**
         * @brief Admit persistent query/key and scalar-gate tables before execution.
         * @param seq_len Admitted row capacity for the upcoming grouped call.
         * @param qk_heads Number of independent prepared Q/K heads per token.
         * @param value_heads Local value-head count and scalar-gate stride.
         * @param d_k Key width of each normalized/adjusted query.
         * Existing capacities are reused; prepared queries, keys and gates share
         * token/head ownership and are published before epoch contraction.
         */
        void ensureScratch(int seq_len, int qk_heads, int value_heads, int d_k);

        /**
         * @brief Canonical CPU recurrence over an explicit Q/K/V source view.
         *
         * This is the sole single-request recurrence implementation for ordinary
         * M=1 decode, prefill, and grouped verifier rows.  Every head is owned by
         * one OpenMP work item and advances rows in ascending serial-decode order.
         * Supplying @p state_snapshots only publishes each post-row state; it
         * never selects alternate arithmetic.
         *
         * @param input Typed view of separate or merged Q/K/V source rows.
         * @param alpha Per-row time-step projections.
         * @param beta_raw Per-row unnormalized delta gates.
         * @param A_log Per-head recurrence decay coefficients.
         * @param dt_bias Per-head time-step biases.
         * @param output Destination rows in local-value-head order.
         * @param state Complete CPUGDNStateLayout bank. Bound verifier execution
         *        builds retained immutable checkpoints and preserves these initial bytes.
         * @param seq_len Number of rows to advance; every positive runtime M is
         *        accepted when the caller provides sufficient storage.
         * @param n_heads Number of local value heads.
         * @param d_k Key/query width and recurrence-state row count.
         * @param d_v Value width and recurrence-state column count.
         * @param chunk_size Retained chunk-policy input for the common interface.
         * @param use_qk_l2norm Whether to apply canonical per-head Q/K L2 norm.
         * @param state_snapshots Optional post-row state publication workspace.
         * @param snapshot_stride_floats Distance between snapshot row bases.
         * @param max_snapshot_rows Writable snapshot-row capacity; when snapshots
         *        are requested it must cover all @p seq_len rows.
         * @param input_state_disposition Whether snapshot execution publishes the
         *        terminal snapshot back to @p state or preserves its initial bytes.
         * @return true after all rows and requested snapshots are complete.
         */
        bool chunkForwardImpl(
            const ChunkInputView &input,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows,
            InputStateDisposition input_state_disposition);

        /**
         * @brief Shared grouped request recurrence over arbitrary row layouts.
         *
         * One OpenMP work item owns a `(request, head)` pair for every real
         * row.  That preserves the exact `recurrent_step()` arithmetic order
         * while exposing all independent request/head work to the CPU pool.
         */
        template <typename RowAccessor>
        bool chunkForwardBatchedDecodeEquivalentRows(
            RowAccessor &&row_accessor, int value_row_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_heads, int d_k, int d_v,
            bool use_qk_l2norm,
            const int *host_request_seq_lens);

        bool ensureRequestStateBank(
            int request_count,
            int state_floats,
            const float *request_zero_state);

        // Reusable scratch buffers (grow-only, never shrink during lifetime)
        std::vector<float> q_scratch_;        ///< Canonical normalized/scaled Q buffer
        std::vector<float> k_scratch_;        ///< Preprocessed K buffer
        std::vector<float> gate_scratch_;     ///< Gate values
        std::vector<float> beta_sig_scratch_; ///< Sigmoid of beta
        std::vector<float> prefill_x_scratch_;          ///< Precomputed contracted epoch queries [n_heads, seq_len, d_k]
        std::vector<float> prefill_coeff_scratch_;      ///< Precomputed epoch coefficients [n_heads, seq_len, 8]
        std::vector<uint8_t> prefill_subnormal_flags_;  ///< Per-(head, epoch) tiny-decay risk flags
        float *shared_slots_ = nullptr; ///< Arena-owned immutable transaction payload.
        size_t shared_slot_floats_ = 0; ///< Arena-admitted immutable checkpoint/log capacity.
        int shared_rows_ = 0, shared_heads_ = 0, shared_dk_ = 0, shared_dv_ = 0;
        int shared_width_ = 0, shared_requests_ = 0, shared_live_width_ = 0; ///< Published transaction identity.
        bool shared_rows_strided_ = true; ///< False if the rows of the last call followed each other without a stride.
        bool shared_valid_ = false;
        const float *shared_preserved_initial_bank_ = nullptr; ///< Immutable initial bank preserved by runShared().
        const float *shared_preserved_slots_ = nullptr; ///< Exact shared slot pointer matching shared_preserved_initial_bank_.
        void invalidateSharedCaptureState() noexcept
        {
            shared_valid_ = false;
            shared_preserved_initial_bank_ = nullptr;
            shared_preserved_slots_ = nullptr;
            merged_decode_stripe_exp_valid_ = false;
        }
        /**
         * @brief Authenticate a bound transaction before any recurrence output.
         * @param requests Fixed number of request partitions in this call.
         * @param width Live input-row width per request, bounded by admitted width.
         * @param heads Participant-local value-head count.
         * @param dk Key width of each complete canonical head.
         * @param dv Value width of each complete canonical head.
         * @return True for a complete arena binding and sufficient
         *         logical capacity; false retires local publication eligibility.
         * @throws std::invalid_argument for unsupported canonical state geometry.
         * @throws std::overflow_error if the canonical bank exceeds its INT ABI.
         * Physical spans retain admitted width while accepted row indices retain
         * live width. This method allocates nothing and changes no stage-owned
         * generation or metadata belonging to a different graph's transaction.
         */
        bool prepareShared(int requests, int width, int heads, int dk, int dv);
        /**
         * @brief Serialize one locally bound completed candidate to canonical bytes.
         * @param destination Writable complete state bank, disjoint from bound
         *        immutable checkpoint/raw-log slots.
         * @param row Flattened live row index identifying one request/candidate.
         * @return True after copying every head; false for stale lifecycle,
         *         invalid metadata/index, null destination, or arena overlap.
         * All heads are validated before publication; no arithmetic is replayed.
         */
        bool materializeShared(float *destination, int row);
        /**
         * @brief Validate every head of a locally bound retained candidate.
         * @param row Flattened index using the current live per-request row width.
         * @return True only when local publication is valid and every head marks
         *         that candidate complete; false leaves all state unchanged.
         * This local guard is separate from explicit stage-owned generations.
         */
        bool validSharedRow(int row) const;
        float *verifier_state_capture_ = nullptr;
        int verifier_state_capture_rows_ = 0;
        int verifier_state_capture_size_ = 0;
        std::vector<float> request_state_bank_;
        int request_state_size_ = 0;
        int request_state_capacity_ = 0;
        static constexpr int kMaxMergedDecodeAtomicHeads = 64;
        static constexpr int kMaxMergedDecodeStripesPerHead = 8;
        static constexpr int kMaxMergedDecodeStrip8PerHead = 16;
        struct alignas(64) AlignedHeadCounter
        {
            std::atomic<int> count{0};
        };
        std::array<AlignedHeadCounter, kMaxMergedDecodeAtomicHeads> merged_decode_head_done_{};
        alignas(64) std::atomic<int> merged_decode_flush_cursor_{0};
        alignas(64) std::int8_t merged_decode_strip8_min_exp_[kMaxMergedDecodeAtomicHeads][kMaxMergedDecodeStrip8PerHead]{};
        alignas(64) float merged_flush_local_k_[kMaxMergedDecodeAtomicHeads][128]{};
        alignas(64) float merged_flush_q_contracted_[kMaxMergedDecodeAtomicHeads][128]{};
        alignas(64) float merged_flush_coeffs_[kMaxMergedDecodeAtomicHeads][8]{};
        alignas(64) float merged_flush_g_[kMaxMergedDecodeAtomicHeads]{};
        alignas(64) float merged_flush_beta_[kMaxMergedDecodeAtomicHeads]{};
        alignas(64) std::uint8_t merged_flush_fp64_mask_[kMaxMergedDecodeAtomicHeads]{};
        alignas(64) std::uint8_t merged_flush_proj_fp64_mask_[kMaxMergedDecodeAtomicHeads]{};
        alignas(64) std::uint8_t merged_flush_ctail_fp64_[kMaxMergedDecodeAtomicHeads]{};
        bool merged_decode_stripe_exp_valid_ = false;
        const float *merged_decode_last_state_ = nullptr;
        int merged_decode_last_phase_ = -1;
        int merged_decode_entry_phase_ = -1;
        bool merged_decode_entry_exp_valid_ = false;
    };

} // namespace llaminar2
