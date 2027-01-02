/** @file LMHeadStage.h
 * @brief Language model head projection stage
 * Verifier scopes borrow device counts; adapters retain physical scratch and exact stream ordering.
 */

#pragma once

#include "kernels/common/DeviceRowRange.h"
#include "kernels/common/LMHeadShadowScreenContract.h"
#ifdef HAVE_ROCM
#include "collective/PeerPushReduction.h"
#endif
#include "tensors/TensorKernels.h"

#include "../IComputeStage.h"
#include "../IWorkspaceConsumerStage.h"
#include "../StageParamsBase.h"
#include "../../../memory/BufferId.h"
#include "../../../loaders/WeightPlan.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace llaminar2
{

    // Forward declarations
    class ITensorGemm;
    class ITPContext;
    class FP32Tensor;
    class PreparedWeightStore;
    class TensorBase;

    /**
     * @brief Language model head projection stage
     *
     * Projects hidden states to vocabulary logits for token prediction.
     * Typically the final stage in a forward pass before sampling.
     *
     * This stage wraps a GEMM operation but provides semantic clarity
     * in compute graphs and enables LM head-specific optimizations.
     *
     * **Workspace Management**:
     * Implements IWorkspaceConsumerStage to delegate workspace requirements to the
     * underlying GEMM kernel. This enables zero-allocation GPU execution by pre-binding
     * workspace buffers during graph setup.
     */
    class LMHeadStage : public IComputeStage, public IWorkspaceConsumerStage
    {
    public:
        /** @brief Track 70 Certified Q4_0_L2opt shadow screen execution phase for M=1 greedy shard argmax. */
        enum class ShadowScreenPhase : std::uint8_t
        {
            Disabled = 0,                    ///< Standard 1-pass fused/general shard-local argmax.
            SingleStageFull = 1,             ///< TP==1 single-stage: Phase A (Screen+Seed) immediately followed by Phase B (Compact+Refine).
            ScreenAndSeed = 2,               ///< TP>1 Phase A: Q4_0_L2opt Pass 1 ub + Seed1 exact pair -> pairs_output[0..1].
            CompactAndRefine = 3,            ///< TP>1 Phase B: Compact(ub >= max_r tau_r) + Row-Major Native Pass 2 (0-ULP) -> pairs_output[0..1].
            DraftScreenAndSeedUnrefined = 4, ///< Track 77 Lever A: unrefined Q4_0_L2opt draft screen + 1-row native Seed1 (skips Phase B & extra AllGather).
            DraftShortlistScreenAndSeed = 5, ///< Track 77 Lever B: 32K+special+prompt-active shortlisted Q4_0_L2opt draft screen + 1-row native Seed1.
        };

        /**
         * @brief Optional participant-local M=1 shard argmax fusion contract.
         *
         * When bound on a column-parallel GPU LM head (M=1), writes the winning
         * `(best_val, __int_as_float(vocab_offset + best_local_idx))` pair directly
         * into @p pairs_output. On eligible ROCm wide-N Q8_0 shards this executes
         * as a single fused slab kernel without materializing or rereading `[1, N]`
         * local logits; all other codebooks and shapes execute the exact general
         * two-stage GEMM + shard-local argmax sequence inside the same stage.
         */
        struct FusedShardLocalArgmax
        {
            ITensor *pairs_output = nullptr;                 ///< Admitted FP32 bank receiving `[1, 2]` `(val, global_id)` at offset 0.
            int vocab_offset = 0;                            ///< Participant's global vocabulary offset.
            float *argmax_partial_values_device = nullptr;   ///< Admitted device partial-value scratch.
            int32_t *argmax_partial_indices_device = nullptr;///< Admitted device partial-index scratch.
            int argmax_partial_capacity = 0;                 ///< Capacity in entries of the partial scratch arrays.
            BufferId pairs_output_buffer_id = BufferId::MTP_LOGITS_GATHERED;
            ShadowScreenPhase shadow_phase = ShadowScreenPhase::Disabled; ///< Track 70/77 shadow screen selector.
            int shadow_seed_participants = 1;                ///< TP participant count gathered before CompactAndRefine.
            int shadow_gather_offset_floats = 0;             ///< FP32 offset in pairs_output where gathered seed pairs start.
            int draft_shortlist_prefix_cols = 0;             ///< Track 77 Lever B contiguous [0, prefix_cols) local rows.
            int draft_shortlist_min_extra = 0;               ///< Track 77 Lever B guaranteed offline special rows >= prefix_cols.
#ifdef HAVE_ROCM
            bool rocm_fused_peer_push_allgather = false;     ///< Inline P==4 Wave1 PeerPush pair AllGather in retiring CTA wave 0.
            PeerPushBinding rocm_peer_push_binding{};        ///< Admitted immutable P==4 PeerPush binding for fused pair AllGather.
            int rocm_fused_allgather_offset_floats = 0;      ///< FP32 offset in pairs_output receiving the 4 gathered (val, id) pairs.
#endif
            /** Dynamic MTP 2.0: pack shard runner-up logit into pairs_output[2] (16-byte quad). */
            bool pack_shard_top2_confidence = false;
        };

        /** @brief Optional CPU M=1 Q4_0 shadow-screened + shortlisted LMHead contract (Track 70/77 CPU symmetry). */
        struct CPUShadowScreenConfig
        {
            std::uint8_t mode = 0; ///< Matches `cpu::lm_head_shadow::CPULMHeadShadowMode` (1=Shortlist, 2=Unrefined, 3=Exact, 4=NativeCompactArgmax).
            ITensor *gathered_logits = nullptr;      ///< Optional `[1, full_vocab]` gathered logits (`MTP_LOGITS_GATHERED`).
            BufferId gathered_logits_buffer_id = BufferId::MTP_LOGITS_GATHERED;
            int vocab_offset = 0;                    ///< Global vocabulary offset of this shard.
            int full_vocab = 0;                      ///< Full vocabulary size when `gathered_logits != nullptr`.
            int prefix_cols = 0;                     ///< Contiguous `[0, prefix_cols)` local cols for `ShortlistQ4Shadow`.
            int refine_top_k = 64;                   ///< Exact native refinement width (<= 64).
            ITPContext *tp_ctx = nullptr;            ///< Optional TP context for in-team compact gather.
            std::vector<std::int32_t> fallback_extra_cols; ///< Static offline special local cols when dynamic buf empty.
            bool skip_dense_logits_write = false;    ///< Skip dense `-inf` init/writes when sampling directly from compact_result.
            std::uint32_t compact_producer_tag = 2u; ///< Matches `CPULMHeadShadowCompactResult::kProducerMain` (1) / `kProducerMTP0` (2).
        };

        /** @brief Optional CPU multi-row greedy verifier compact shard-argmax contract (`M = 1..16`). */
        struct CPUCompactVerifierArgmaxConfig
        {
            ITensor *pairs_output = nullptr;         ///< `[M, 2]` FP32 pairs in `ALL_POSITION_LOGITS` (`(val, bit_cast<float>(gid))`).
            BufferId pairs_output_buffer_id = BufferId::ALL_POSITION_LOGITS;
            int vocab_offset = 0;                    ///< Global vocabulary offset of this shard.
            int full_vocab = 0;                      ///< Full vocabulary size (0 = `vocab_offset + vocab_size`).
            ITPContext *tp_ctx = nullptr;            ///< TP context for in-team `M * 8 B` `ShmemSpin` gather.
            bool use_exact_certified_shadow = false; ///< Track 70 multi-row ExactCertified Q4_0 shadow screen (0-ULP, zero dense logits write).
        };

        /**
         * @brief Query whether a prepared LM-head weight is eligible for Track 70 shadow screening.
         *
         * Single authority shared by graph builders and `getWorkspaceRequirements` so
         * `WorkspaceDeclaration` preflight and live graph capture always emit identical
         * `SerialGraphFamily` workspace schemas without fallbacks.
         */
        [[nodiscard]] static bool isPreparedWeightEligibleForShadowScreen(
            LMHeadShadowScreenPolicy policy,
            PreparedWeightStore *store,
            const std::optional<PreparedWeightRef> &ref,
            int serial_equivalent_partition_width,
            const TensorBase *bias_tensor);

        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            // Input/output tensors
            const ITensor *hidden_states = nullptr;
            const ITensor *lm_head_weight = nullptr;
            ITensor *logits = nullptr;

            // Dimensions
            int seq_len = 0;
            int d_model = 0;
            int vocab_size = 0;
            /**
             * @brief Serial column-shard width whose arithmetic must be reproduced.
             *
             * A mirrored LocalTP MTP head writes the full vocabulary on every
             * device, but its logits must remain byte-identical to the ordinary
             * serial graph that projects one vocabulary shard per participant.
             * Zero means that output ownership and serial arithmetic width are
             * identical. A positive value activates the backend's explicit
             * output-partition equivalence contract. The full vocabulary need
             * not divide by this width: the final typed shard may be shorter.
             */
            int serial_equivalent_partition_width = 0;
            int effective_last_row_idx = -1;           ///< Dynamic last real token row for padded prefill replay.
            bool use_prefill_replay_row_offset = true; ///< False when input is already a one-row scratch.
            bool compute_all_positions = false;        ///< Compute logits for every input row instead of only the selected row.
            /**
             * @brief Execute tiny all-position verifier rows through grouped LM-head GEMVs.
             *
             * Logit equivalence tests compare grouped verifier rows against
             * serial decode. When enabled, compact all-position rows are still
             * materialized in the same output tensor, but the backend must use a
             * graph-capturable grouped M=2..4 implementation with strict
             * distribution-level equivalence proof.
             */
            bool force_decode_equivalent_verifier_prefill = false;
            /// Immutable verifier geometry; its borrowed count is ordered by the graph producer.
            std::optional<DeviceRowRange> verifier_row_range;

            // Optional bias tensor [vocab_size] - passed to GEMM for fused addition
            const TensorBase *bias_tensor = nullptr;

            /// Optional single-row compact shard-local argmax fusion contract.
            std::optional<FusedShardLocalArgmax> fused_shard_local_argmax;

            /// Optional CPU M=1 shadow-screened + shortlisted LMHead contract (with fused compact gather).
            std::optional<CPUShadowScreenConfig> cpu_shadow_screen;

            /// Optional CPU multi-row greedy verifier compact shard-argmax contract (fuses lm_head_allgather).
            std::optional<CPUCompactVerifierArgmaxConfig> cpu_verifier_compact_argmax;

            /// PMA-sealed Track 70 shadow-screen admission policy (aligned across preflight & capture).
            LMHeadShadowScreenPolicy lm_head_shadow_screen_policy = LMHeadShadowScreenPolicy::Standard1Pass;

            // Optional BufferIds for contract-based coherence
            std::optional<BufferId> input_buffer_id;
            std::optional<BufferId> output_buffer_id;

            // =================================================================
            // Phase 7: PreparedWeightRef for direct kernel resolution
            // =================================================================
            std::optional<PreparedWeightRef> prepared_ref;
            PreparedWeightStore *prepared_store = nullptr;
        };

        explicit LMHeadStage(Params params);
        ~LMHeadStage() override;

        /**
         * @return Exact source/prepared owner and arithmetic declaration for terminal composition.
         * @note Setup callers compare immutable fields only; effective_last_row_idx is
         * execution metadata and is not evidence of replicated values or source ownership.
         */
        const Params &getParams() const noexcept { return params_; }


        bool execute(IDeviceContext *ctx) override;
        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override;
        void prepareForRetainedTeam(IDeviceContext *ctx) override;
        bool validatePreparedWeights(std::string *error) const override;
        ComputeStageType type() const override { return ComputeStageType::LM_HEAD; }
        bool isCollectiveStage() const override
        {
#ifdef HAVE_ROCM
            if (params_.fused_shard_local_argmax.has_value() &&
                params_.fused_shard_local_argmax->rocm_fused_peer_push_allgather)
                return true;
#endif
            if (!params_.device_id.is_gpu())
            {
                if (params_.cpu_shadow_screen.has_value() &&
                    params_.cpu_shadow_screen->mode != 0 &&
                    params_.cpu_shadow_screen->tp_ctx != nullptr &&
                    (params_.cpu_shadow_screen->gathered_logits != nullptr ||
                     params_.cpu_shadow_screen->skip_dense_logits_write))
                    return true;
                if (params_.cpu_verifier_compact_argmax.has_value() &&
                    params_.cpu_verifier_compact_argmax->tp_ctx != nullptr)
                    return true;
            }
            return false;
        }
        bool requiresAllreduce() const override { return isCollectiveStage(); }
        void resetSessionState() override;
        void resetSessionStatePreservingCapturedReplay() override;
        void resetSessionStatePreservingLazyInitialization() override;
        size_t estimatedFlops() const override;
        size_t estimatedMemoryBytes() const override;
        bool supportsBackend(ComputeBackendType backend) const override;
        StageDumpInfo buildDumpInfoImpl() const override;
        StageBufferRequirements getBufferRequirements() const override;
        StageBufferContract bufferContract() const override;
        WorkspaceRequirements getWorkspaceRequirements(int m, int n = 0, int k = 0) const override;
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override;
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        uint64_t graphCaptureVariantSignature() const override;
        void unbindWorkspace() override;

        bool hasPrefillReplayParams() const override { return params_.use_prefill_replay_row_offset; }
        void updatePrefillReplayParams(const PrefillReplayParams &replay) override
        {
            if (!params_.use_prefill_replay_row_offset)
                return;
            // Padded bucket replay executes a fixed bucket shape, but sampling
            // must read logits for the final real token, not the bucket tail.
            const bool padded = replay.real_seq_len > 0 &&
                                replay.bucket_seq_len > 0 &&
                                replay.real_seq_len < replay.bucket_seq_len;
            params_.effective_last_row_idx = padded ? replay.real_seq_len - 1 : -1;
        }

        /// @brief Returns the hidden-state row offset used for the one-row LM-head GEMM.
        int activationRowOffsetForLogits() const;

        /**
         * @brief Report whether this stage will use grouped decode-equivalent verifier rows.
         *
         * MTP graph-construction tests use this narrow accessor to prove that
         * compact all-position verifier logits are routed through the same
         * serial-row-equivalent small-M projection path that CUDA and ROCm
         * backend regressions validate.  Production execution still goes
         * through execute() and the immutable Params captured by the stage.
         */
        bool usesDecodeEquivalentVerifierPrefillForTesting() const
        {
            return params_.force_decode_equivalent_verifier_prefill;
        }

        int serialEquivalentPartitionWidthForTesting() const
        {
            return params_.serial_equivalent_partition_width;
        }

        /**
         * @brief Return FULL policy - cohere inputs AND allocate output GPU buffers
         *
         * Quantized GEMM kernels (ROCm/CUDA) pack and upload weights internally
         * to their own INT8 buffers via KernelFactory. The coherence system handles:
         * - Input tensors (hidden_states) → uploaded to GPU
         * - Output tensors (logits) → GPU buffers allocated for kernel to write
         *
         * Note: Weight tensors are managed by the kernel's internal INT8 packing,
         * but getDumpInfo() correctly classifies them as weights (not inputs).
         */
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::FULL; }

        // =================================================================
        // IWorkspaceConsumerStage Implementation
        // =================================================================

        /**
         * @brief Get the GEMM kernel as IWorkspaceConsumer for delegation
         *
         * Fetches the prepared kernel from PreparedWeightStore.
         * The same kernel is returned on every call for this stage.
         *
         * @return Kernel implementing IWorkspaceConsumer, or nullptr if not available
         */
        IWorkspaceConsumer *getKernelAsWorkspaceConsumer() override;

    private:
        Params params_;
        ITensorGemm *cached_gemm_ = nullptr;

        ITensorGemm *resolvePreparedKernel(const char *caller);
        /**
         * @brief Select the same serial TP tree for declaration and execution.
         * @param kernel Prepared terminal engine with the physical vocabulary width.
         * @return Scoped arithmetic geometry, or no scope for an ordinary head.
         * @throws std::logic_error for an absent engine or invalid mirrored width.
         */
        std::unique_ptr<ITensorGemm::OutputPartitionEquivalenceScope>
        beginOutputPartitionScope(ITensorGemm *kernel) const;
        bool executeDecodeEquivalentVerifierPrefill(
            const TensorBase *hidden_states,
            TensorBase *logits,
            ITensorGemm *lm_gemm,
            int lm_m);

        struct RetainedCPUSingleRowState;
        std::unique_ptr<RetainedCPUSingleRowState> retained_cpu_state_;
        struct FusedCompletionState;
        std::unique_ptr<FusedCompletionState> fused_completion_state_;
    };

} // namespace llaminar2
