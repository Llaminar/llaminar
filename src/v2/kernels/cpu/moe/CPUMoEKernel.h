/**
 * @file CPUMoEKernel.h
 * @brief CPU implementation of MoE kernel operations
 *
 * Implements IMoEKernel for CPU execution using ISA-dispatched vector
 * primitives (AVX2/AVX-512). This is the reference implementation;
 * GPU implementations (CUDA/ROCm) can override for device-native execution.
 * Typed FP16 gates consume half-rounded hidden operands; native BF16 gates
 * retain FP32 hidden operands and widen weights in registers. Both use fixed
 * FP32 accumulation and preserve original hidden/Q8 authority for the experts.
 * Serial workspace publication borrows no competing cache: setup moves its
 * declared physical backing into the kernel, which keeps that address across
 * partial and repeated publication until the final owner retires.
 */

#pragma once

#include <optional>
#include "../../IMoEKernel.h"
#include "../CPUKernelBase.h"
#include "../../../tensors/BlockStructures.h"
#include "../../../tensors/AlignedVector.h"

#include <span>
#include <vector>

namespace llaminar2
{

    /**
     * @brief CPU implementation of MoE kernel operations
     *
     * Uses ISA-dispatched vector primitives for:
     * - Router: socket-wide row/expert dot products, SIMD softmax, partial-sort top-k
     * - Gather: memcpy-based token collection
     * - Scatter: vec_axpy for weighted accumulation
     * - Shared expert gate: vec_dot + sigmoid + vec_scale
     * - SwiGLU: ISA-dispatched silu(gate) * up
     */
    class CPUMoEKernel : public IMoEKernel, public CPUKernelBase
    {
    public:
        CPUMoEKernel() = default;
        ~CPUMoEKernel() override = default;

        /** @copydoc IMoEKernel::setRouterScoringPolicy */
        void setRouterScoringPolicy(const MoERouterScoringPolicy &policy) override { router_scoring_ = policy; }
        /** @copydoc IMoEKernel::setExpertSwiGLUActivationPolicy */
        void setExpertSwiGLUActivationPolicy(ExpertSwiGLUActivationPolicy policy) override { swiglu_limit_ = policy.operandLimit(); }
        /** @copydoc IMoEKernel::clampSwiGLUOperands */
        bool clampSwiGLUOperands(ITensor *gate, ITensor *up, int count, float limit) override;

        // =================================================================
        // IMoEKernel interface
        // =================================================================

        /**
         * @brief Route one or more hidden rows with serial-decode arithmetic.
         *
         * Independent row/expert dot products occupy the complete OpenMP team.
         * Each row is then finalized by one worker using the same softmax,
         * top-k ordering, summation, and normalization as M=1 decode. The
         * method also publishes canonical Q8_1 hidden rows for the paired
         * NativeQuantised expert consumer.
         *
         * @param hidden Contiguous FP32 hidden rows `[seq_len, d_model]`.
         * @param gate_weights FP32 router matrix `[num_experts, d_model]`.
         * @param seq_len Positive runtime row count.
         * @param d_model Hidden width shared by inputs and gate rows.
         * @param num_experts Number of router output columns.
         * @param top_k Number of unique winning experts retained per row.
         * @param normalize_weights Whether selected probabilities sum to one.
         * @param result Persistent host-owned output storage.
         * @return True after every route and Q8 publication is complete.
         */
        bool route(
            const float *hidden,
            const float *gate_weights,
            int seq_len, int d_model,
            int num_experts, int top_k,
            bool normalize_weights,
            MoERoutingResult &result);

        /**
         * @brief Route CPU tensor rows and publish both tensor and host outputs.
         *
         * CPU expert dispatch is host-owned, so the CPU implementation is the
         * one backend where @p host_result is a production output rather than
         * an obsolete GPU mirror. A physical FP16 gate selects half-RNE hidden
         * and half weights with fixed FP32 accumulation. Expert Q8 publication
         * still consumes the original FP32 hidden. Native BF16 gates widen
         * original weight words in registers and retain FP32 hidden operands.
         * Neither 16-bit path creates an FP32 weight cache.
         * @param hidden Original FP32 hidden matrix with at least seq_len rows.
         * @param gate_weights Typed FP32, FP16 or BF16 matrix [num_experts,d_model].
         * @param seq_len Positive live row count, independent of retained capacity.
         * @param d_model Common hidden/weight row width.
         * @param num_experts Number of router output columns.
         * @param top_k Positive retained expert count no greater than num_experts.
         * @param normalize_weights Whether selected probabilities sum to one.
         * @param output_indices FP32 tensor receiving exactly seq_len*top_k IDs.
         * @param output_weights FP32 tensor receiving matching probabilities.
         * @param host_result Authoritative CPU route and original-hidden Q8 publication.
         * @return True after joined routing and publication; false for an invalid contract.
         */
        bool routeWithTensors(
            ITensor *hidden, ITensor *gate_weights,
            int seq_len, int d_model, int num_experts, int top_k,
            bool normalize_weights,
            ITensor *output_indices, ITensor *output_weights,
            MoERoutingResult &host_result) override;

        /** @brief Acquire the current CPU-owned ExpertOverlay placement epoch. */
        /** @brief Execute the original arena's captured finite parent Arm/Close action. */
        bool runMoEOverlayEpochParentAction(const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control, DeviceMoEOverlayEpochStatus *status,
            DeviceMoEOverlayEpochParentAction action) override;

        bool acquireMoEOverlayEpoch(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            DeviceMoEOverlayEpochTicket *ticket,
            DeviceMoEOverlayEpochStatus *status,
            const std::uint64_t *external_admission_epoch = nullptr,
            DeviceMoEOverlayEpochAdmissionBarrierBinding admission_barrier = {},
            MoEOverlayPeerPlacementEpochBinding peer_placement_epoch = {}) override;

        /** @brief Release and clear one CPU ExpertOverlay placement ticket. */
        bool releaseMoEOverlayEpoch(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            DeviceMoEOverlayEpochTicket *ticket,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @brief Reserve the CPU control block's reusable placement bank. */
        bool reserveMoEOverlayEpochCandidate(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @brief Mark a CPU placement candidate ready for publication. */
        bool markMoEOverlayEpochCandidateReady(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @brief Publish a ready CPU placement candidate without waiting on readers. */
        bool publishMoEOverlayEpochCandidate(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @brief Abort an unpublished CPU placement candidate. */
        bool abortMoEOverlayEpochCandidate(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @brief Reclaim a CPU placement bank after its complete grace period. */
        bool retireMoEOverlayEpoch(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *retiring_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        void gatherTokenBatch(
            const float *hidden,
            float *batch_buffer,
            const int *token_indices,
            int num_tokens, int d_model) override;

        void scatterAddWeighted(
            float *output,
            const float *expert_output,
            const int *token_indices,
            const float *weights,
            int num_tokens, int d_model) override;

        void sharedExpertGate(
            const float *input,
            const float *gate_inp,
            float *shared_output,
            int seq_len, int d_model) override;

        void sharedExpertGateAddFromTensors(
            ITensor *input, ITensor *gate_inp, ITensor *shared_output,
            ITensor *routed_residual, ITensor *combined_output,
            int seq_len, int d_model) override;

        void swiGLU(float *gate, const float *up, int count) override;

        /**
         * @brief Return the router-owned Q8_1 rows for the next grouped expert pass.
         *
         * CPU NativeQuantised expert projections consume Q8_1 activations.  Routing
         * and expert execution therefore share one canonical transform instead
         * of quantizing the same hidden row again for every routed expert.  A
         * publication is valid only for the exact FP32 source address, requested
         * row count, and model width that produced it.  Callers must treat a null
         * result as a broken production ordering contract; grouped CPU verifier
         * execution has no requantization fallback.
         *
         * @param source FP32 hidden-row base passed to route().
         * @param rows Number of contiguous verifier rows the consumer needs.
         * @param d_model Number of FP32 values in each row.
         * @return Contiguous `[rows, ceil(d_model / 32)]` Q8_1 blocks, or nullptr
         *         when no matching router publication exists.
         */
        const Q8_1Block *publishedRouterQ8Hidden(
            const float *source,
            int rows,
            int d_model) const noexcept;

        /**
         * @brief Publish canonical Q8_1 rows received across a host boundary.
         *
         * ExpertOverlay routing may execute on a GPU while a participant-local
         * NativeQuantised expert executes on CPU. The fixed-capacity ticket carries
         * the authoritative FP32 rows, so the CPU boundary must perform the
         * same one-time canonical transform normally owned by CPU route(). This
         * is an explicit transport adaptation, not a missing-publication
         * recovery path; callers select it through a typed stage policy.
         *
         * @param source Authoritative transported FP32 row base.
         * @param rows Number of contiguous transported rows.
         * @param d_model Logical values per row.
         * @return true after publishing byte-identical canonical Q8_1 blocks.
         */
        bool publishTransportedRouterQ8Hidden(
            const float *source,
            int rows,
            int d_model);

        /**
         * @brief Publish canonical Q8_1 rows unpacked from an ExactQ8 host-boundary wire row.
         *
         * Mirrors @ref publishTransportedRouterQ8Hidden for transported single-row packets
         * whose hidden payload was quantized on the GPU into ExactQ8 wire layout
         * (`[int8_t qs[d_model] | float scales[d_model/32]]`), ensuring single-row CPU
         * prefill/MTP packets unpack the ExactQ8 bytes instead of re-quantizing them as FP32.
         */
        bool publishTransportedExactQ8RouterHidden(
            const float *source,
            int rows,
            int d_model);

        /**
         * @brief Borrow the pre-bound canonical router Q8_1 destination for parallel in-team publication.
         * @return Destination span base if bound storage fits `(rows, d_model)`, else nullptr.
         */
        Q8_1Block *routerQ8HiddenDestination(int rows, int d_model) noexcept;

        /**
         * @brief Commit metadata after an in-team workshare finished writing @ref routerQ8HiddenDestination.
         */
        void markRouterQ8HiddenPublished(const float *source, int rows, int d_model) noexcept;

        /**
         * @brief Invocation borrow authenticated by original compact routing maps.
         *
         * Construction consumes the retired expert-to-local permutation as
         * scratch. The original route map and its inverse prove one destination
         * for each owned route. Distinct ordered compact source IDs then imply
         * one representative per source without quadratic duplicate searches.
         * Borrowed maps must remain immutable until synchronous publication
         * returns; the stage's serial invocation lease owns that lifetime.
         */
        class RouterQ8ExpertMajorSchedule
        {
        public:
            /**
             * @brief Derive unique representatives from the original route authority.
             * @param source_rows Authoritative source index for each live destination.
             * @param retired_expert_to_local Original permutation, overwritten by representatives;
             *        must not overlap any of the read-only metadata spans.
             * @param original_to_local Original compact row/top-k slot to local slot, or -1.
             * @param local_to_expert Inverse local-slot to expert-major destination map.
             * @param top_k Original positive route width.
             * @param compact_source_rows Ordered distinct source IDs, or nullopt for identity rows.
             * @param source_capacity Admitted source extent, never the quantization work count.
             * @return A validated invocation borrow, or nullopt before any payload write.
             * @details Work is linear in the live original slots and destinations.
             */
            static std::optional<RouterQ8ExpertMajorSchedule> fromOriginalRoutes(
                std::span<const int> source_rows,
                std::span<int> retired_expert_to_local,
                std::span<const int> original_to_local,
                std::span<const int> local_to_expert,
                int top_k,
                std::optional<std::span<const int>> compact_source_rows,
                int source_capacity);
        private:
            friend class CPUMoEKernel;
            /** @brief Retain only validated const invocation borrows. */
            RouterQ8ExpertMajorSchedule(std::span<const int> sources,
                                       std::span<const int> representatives)
                : source_rows_(sources), representatives_(representatives) {}
            std::span<const int> source_rows_;
            std::span<const int> representatives_;
        };

        /**
         * @brief Quantize each live source once into its final expert-major owner.
         *
         * Revokes ordinary row-major publication. The first workshare produces
         * representative rows; its barrier precedes disjoint duplicate copies.
         * No inactive source-capacity row or unused destination block is read
         * or written, and no temporary payload/allocation is needed. Inside
         * an active OpenMP team every member calls this boundary collectively;
         * tiny publications reuse that team rather than replaying serial stores.
         *
         * @param source Authoritative transported FP32 row base.
         * @param source_rows Admitted source-row capacity, used only for bounds.
         * @param d_model Logical values per source row.
         * @param schedule Exact live source and representative destination maps.
         * @param destination Caller-owned expert-major Q8 block storage.
         * @return True for a complete publication or empty live schedule; false
         *         for malformed input before any destination byte is written.
         */
        bool publishTransportedRouterQ8HiddenExpertMajor(
            const float *source,
            int source_rows,
            int d_model,
            RouterQ8ExpertMajorSchedule schedule,
            std::span<Q8_1Block> destination);

        /**
         * @brief Validate capacity of the setup-bound router publication root.
         *
         * Serial ExpertOverlay graph families know their maximum compact row
         * geometry during setup. Checking the frozen root prevents the first production
         * request from changing the CPU kernel's memory topology.
         *
         * @param rows Maximum positive compact row count.
         * @param d_model Positive hidden width.
         * @return True when the complete Q8_1 publication fits the reservation.
         */
        bool reserveRouterQ8HiddenCapacity(int rows, int d_model);

        /**
         * @brief Install the setup-declared final router publication backing.
         * @param storage Shared actual admitted backing; graph-local publication metadata stays here.
         * @note Rebinding the same owner preserves publication; changing owner invalidates it.
         * @throws std::invalid_argument If no publication capacity is supplied.
         */
        void bindRouterQ8HiddenStorage(std::shared_ptr<AlignedVector<Q8_1Block>> storage);

        /** @brief Adopt an already-admitted root without copying its payload. */
        void bindRouterQ8HiddenStorage(AlignedVector<Q8_1Block> storage)
        {
            bindRouterQ8HiddenStorage(
                std::make_shared<AlignedVector<Q8_1Block>>(std::move(storage)));
        }

        /**
         * @brief Quantize contiguous or indexed rows into an exact Q8_1 target.
         *
         * @param source Contiguous FP32 source-row base.
         * @param source_rows Number of addressable source rows.
         * @param d_model Logical values per source row.
         * @param source_row_indices Optional output-to-source row map; null is identity.
         * @param output_rows Number of Q8_1 rows to write.
         * @param destination Destination block base.
         * @param destination_blocks Available destination block count.
         * @return True when the complete validated publication was written.
         */
        bool quantizeRouterQ8Rows(
            const float *source,
            int source_rows,
            int d_model,
            const int *source_row_indices,
            int output_rows,
            Q8_1Block *destination,
            size_t destination_blocks);

        /**
         * @brief Unpack pre-quantized ExactQ8 wire rows (`[int8_t qs[d_model] | float scales[d_model/32]]`
         *        at row stride `d_model` floats) directly into exact `Q8_1Block` rows.
         *
         * Preserves 0-ULP placement invariance with GPU-quantized Q8_1 blocks while eliminating
         * host FP32 quantization and cutting GPU-to-CPU PCIe dispatch traffic by 3.56x.
         */
        bool unpackExactQ8WireToQ81Rows(
            const float *source,
            int source_rows,
            int d_model,
            const int *source_row_indices,
            int output_rows,
            Q8_1Block *destination,
            size_t destination_blocks);


        // =================================================================
        // ITensorKernel interface
        // =================================================================

        bool supports_device(int device_idx) const override
        {
            return device_idx < 0; // CPU only (device_idx == -1)
        }

        KernelSnapshotInfo getKernelSnapshotInfo() const override
        {
            return KernelSnapshotInfo::passthrough();
        }

    private:
        MoERouterScoringPolicy router_scoring_; ///< Installed router scoring (Softmax by default).
        float swiglu_limit_ = 0.0f; ///< SwiGLU clamp (0 = unclamped).
        /**
         * @brief Route prepared FP32, FP16 or BF16 gates without a weight cache.
         * @param hidden Original FP32 rows retained as the expert-Q8 publication source.
         * @param gate_weights Contiguous N-by-K bytes in exactly @p gate_type.
         * @param gate_type FP32 selects native dots; FP16 rounds A to half;
         *        BF16 widens B with unchanged FP32 A. Both 16-bit paths use a fixed tree.
         * @param seq_len Positive row count; @p d_model and @p num_experts are matrix K/N.
         * @param top_k Unique retained experts per row.
         * @param normalize_weights Normalize the selected original per-row probabilities.
         * @param result Persistent CPU-owned result storage.
         * @return True after joined logits, original softmax/top-k and Q8 publication.
         */
        bool routePrepared(const float *hidden, const void *gate_weights, TensorType gate_type,
            int seq_len, int d_model, int num_experts, int top_k, bool normalize_weights, MoERoutingResult &result);

        /** Revoke publication metadata before beginning a new routing call. */
        void invalidateRouterQ8HiddenPublication() noexcept;

        /**
         * @brief Quantize and publish runtime-M router inputs for NativeQuantised experts.
         *
         * The implementation deliberately uses the same Q8_1 block primitives
         * as serial NativeQuantised decode.  Keeping this transform in the router
         * makes grouped expert execution both economical and byte-equivalent.
         */
        bool publishRouterQ8Hidden(
            const float *source,
            int rows,
            int d_model);

        std::shared_ptr<AlignedVector<Q8_1Block>> router_q8_hidden_; ///< Actual declared backing; publication metadata remains graph-local.
        const float *router_q8_hidden_source_ = nullptr; ///< FP32 producer identity.
        int router_q8_hidden_rows_ = 0; ///< Number of published rows.
        int router_q8_hidden_d_model_ = 0; ///< Published row width.
        bool router_q8_hidden_valid_ = false; ///< Metadata and payload are current.
    };

} // namespace llaminar2
