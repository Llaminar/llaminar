/**
 * @file ComputeStageFactory.h
 * @brief Factory for creating compute stage instances
 */

#pragma once

#include "IComputeStage.h"

// Include all stage headers to expose Params structs
#include "stages/GEMMStage.h"
#include "stages/FusedQKVGEMMStage.h"
#include "stages/FusedGateUpGEMMStage.h"
#include "stages/RMSNormStage.h"
#include "stages/RoPEStage.h"
#include "stages/ResidualAddStage.h"
#include "stages/KVCacheAppendStage.h"
#include "stages/PooledKVAppendStage.h"
#include "stages/PagedBodyStages.h"
#include "stages/KVCacheGatherStage.h"
#include "stages/TPKVCacheStateAllGatherStage.h"
#include "stages/AttentionComputeStage.h"
#include "stages/EmbeddingStage.h"
#include "stages/HiddenStateRowSelectStage.h"
#include "stages/HiddenStateRowsSelectStage.h"
#include "stages/LMHeadStage.h"
#include "stages/AllreduceStage.h"
#include "stages/TPAllreduceStage.h"
#include "stages/AllGatherStage.h"
#include "stages/AllGatherVStage.h"
#include "stages/SendActivationsStage.h"
#include "stages/ReceiveActivationsStage.h"
#include "stages/MoEExpertComputeStage.h"
#include "stages/MoEOverlayTicketPublishStage.h"
#include "stages/MoEOverlayTicketConsumeStage.h"
#include "stages/MoEOverlayActivationPacketStages.h"
#include "stages/MoEOverlayDeviceControllerStage.h"
#include "stages/MoEExpertDispatchStage.h"
#include "stages/MoELocalExpertStage.h"
#include "stages/MoESparseDispatchStage.h"
#include "stages/MoESparseReturnReduceStage.h"
#include "stages/MoERankBatchSparseStages.h"
#include "stages/MoEDeviceRebalanceStage.h"
#include "stages/MoEGPUCurrentBatchLLEPStage.h"
#include "stages/MoEDeviceDecodeCommitBoundaryStage.h"
#include "stages/MoECPUCurrentBatchLLEPStage.h"
#include "stages/MoERoutingStage.h"
#include "stages/QKNormStage.h"
#include "stages/FusedResidualNormStage.h"
#include "stages/GDNProjectionStage.h"
#include "stages/ShortConv1dStage.h"
#include "stages/GDNRecurrenceStage.h"
#include "stages/GDNLiveStateAllGatherStage.h"
#include "stages/GatedRMSNormStage.h"
#include "stages/AttentionOutputGateStage.h"
#include "stages/QGateSplitStage.h"
#include "stages/FusedAddAllreduceStage.h"
#include "stages/MTPConcatStage.h"
#include "stages/MTPVerifierPreparationStage.h"
#include "stages/MTPVerifierOutcomeStage.h"
#include "stages/PrefillChunkMaterializationStage.h"

namespace llaminar2
{

    /**
     * @brief Factory for creating compute stage instances
     *
     * Provides a centralized interface for creating all compute stages.
     * The factory methods take typed Params structs for type safety.
     */
    class ComputeStageFactory
    {
    public:
        // =====================================================================
        // GEMM Stages
        // =====================================================================

        /**
         * @brief Create a GEMM stage
         *
         * The stage uses KernelFactory at execute-time to select the appropriate
         * kernel based on IDeviceContext::deviceType(). No backend selection needed
         * at construction time.
         */
        static std::unique_ptr<IComputeStage> createGEMM(
            const GEMMStage::Params &params);

        /**
         * @brief Create a fused QKV GEMM stage
         *
         * This stage quantizes input once and runs Q, K, V projections using a
         * shared Q8_1 buffer. More efficient than separate Quantize + 3x GEMM stages.
         */
        static std::unique_ptr<IComputeStage> createFusedQKVGEMM(
            const FusedQKVGEMMStage::Params &params);

        /**
         * @brief Create an explicit fused K/V-only projection stage.
         *
         * The factory owns the projection policy so graph builders cannot
         * accidentally retain query weights or outputs while claiming to build
         * a K/V cache-publication transaction.
         *
         * @param params K/V projection parameters with every Q field unset.
         * @return Stage that quantizes the shared activation once and projects K/V.
         * @throws std::invalid_argument when any query field is populated.
         */
        static std::unique_ptr<IComputeStage> createFusedKVGEMM(
            FusedQKVGEMMStage::Params params);

        /**
         * @brief Create a fused Gate/Up GEMM stage for FFN
         *
         * This stage quantizes input once and runs gate + up projections using a
         * shared Q8_1 buffer. More efficient than separate Quantize + 2x GEMM stages.
         */
        static std::unique_ptr<IComputeStage> createFusedGateUpGEMM(
            const FusedGateUpGEMMStage::Params &params);

        // =====================================================================
        // Normalization and Position Encoding
        // =====================================================================

        /**
         * @brief Create an RMSNorm stage
         */
        static std::unique_ptr<IComputeStage> createRMSNorm(
            const RMSNormStage::Params &params);

        /**
         * @brief Create a per-head QK RMSNorm stage (Qwen3)
         */
        static std::unique_ptr<IComputeStage> createQKNorm(
            const QKNormStage::Params &params);

        /**
         * @brief Create a RoPE stage
         */
        static std::unique_ptr<IComputeStage> createRoPE(
            const RoPEStage::Params &params);

        /**
         * @brief Create an in-place K-only RoPE cache-publication stage.
         *
         * This typed constructor rejects query and separate-output state. It is
         * used only when the graph stores post-RoPE K; RoPE-on-read graphs omit
         * the stage entirely.
         *
         * @param params K operand, positive KV-head count, geometry, positions,
         *               and K buffer ownership.
         * @return A stage whose sole tensor transaction is K in/out.
         * @throws std::invalid_argument if query, output, skip, or ambiguous
         *         head-count state is supplied.
         */
        static std::unique_ptr<IComputeStage> createKeyOnlyRoPE(
            RoPEStage::Params params);

        // =====================================================================
        // FFN and Residual
        // =====================================================================

        /**
         * @brief Create a residual add stage
         */
        static std::unique_ptr<IComputeStage> createResidualAdd(
            const ResidualAddStage::Params &params);

        /**
         * @brief Create a fused residual add + RMSNorm stage (GPU optimization)
         */
        static std::unique_ptr<IComputeStage> createFusedResidualNorm(
            const FusedResidualNormStage::Params &params);

        /**
         * @brief Create a fused residual-add + TP allreduce stage
         */
        static std::unique_ptr<IComputeStage> createFusedAddAllreduce(
            const FusedAddAllreduceStage::Params &params);

        // =====================================================================
        // Attention Stages
        // =====================================================================

        /**
         * @brief Create a KV cache append stage for explicit cache management
         *
         * For advanced use cases where cache operations need to be pipelined
         * separately from attention computation.
         */
        static std::unique_ptr<IComputeStage> createKVCacheAppend(
            const KVCacheAppendStage::Params &params);

        /** @brief P2 production caller: one pooled-page decode append (CPU single row). */
        static std::unique_ptr<IComputeStage> createPooledKVAppend(
            const PooledKVAppendStage::Params &params);

        /** @brief One GPU attention layer's append into the pages of a captured serving body. */
        static std::unique_ptr<IComputeStage> createPagedBodyAppend(const PagedBodyAppendStage::Params &params);
        /** @brief The attention that reads the layer back from those pages. */
        static std::unique_ptr<IComputeStage> createPagedBodyAttention(const PagedBodyAttentionStage::Params &params);

        /**
         * @brief Create a KV cache gather stage for batched decode
         *
         * Gathers K/V from multiple cache slots into batched output tensors.
         * Use after KVCacheAppendStage and before AttentionComputeStage for
         * batched decode with KV cache history.
         *
         * @param params Gather parameters (cache, batch_size, output tensors)
         * @return KVCacheGatherStage instance
         */
        static std::unique_ptr<IComputeStage> createKVCacheGather(
            const KVCacheGatherStage::Params &params);

        /**
         * @brief Create a LocalTP K/V state allgather handoff stage
         */
        static std::unique_ptr<IComputeStage> createTPKVCacheStateAllGather(
            const TPKVCacheStateAllGatherStage::Params &params);

        /**
         * @brief Create a pure attention compute stage using KernelFactory
         *
         * This is the new architecture for attention that:
         * - Uses TensorBase* for type-safe tensor handling
         * - Delegates to KernelFactory::createAttention() for kernel dispatch
         * - Supports CPU and GPU backends transparently
         *
         * Use this with KVCacheAppendStage for composable DAG execution.
         *
         * @param params Attention compute parameters (Q, K, V, output, dimensions)
         * @return AttentionComputeStage instance
         */
        static std::unique_ptr<IComputeStage> createAttentionCompute(
            const AttentionComputeStage::Params &params);

        // =====================================================================
        // MoE (Mixture of Experts) Stages
        // =====================================================================

        /**
         * @brief Create a unified MoE expert compute stage (expert SwiGLU + combine, routing done externally)
         */
        static std::unique_ptr<IComputeStage> createMoEExpertCompute(
            const MoEExpertComputeStage::Params &params);

        static std::unique_ptr<IComputeStage> createMoEFFN(
            const MoEExpertComputeStage::Params &params);

        /**
         * @brief Create a MoE routing stage (softmax top-k expert selection)
         *
         * Extracted from MoEExpertComputeStage. Outputs raw routing results (indices as float,
         * normalized weights) without expert-ID ownership masking.
         */
        static std::unique_ptr<IComputeStage> createMoERouting(
            const MoERoutingStage::Params &params);

        /** @brief Create a captured fixed-capacity heterogeneous MoE ticket publisher. */
        static std::unique_ptr<IComputeStage> createMoEOverlayTicketPublish(
            const MoEOverlayTicketPublishStage::Params &params);

        /** @brief Create a captured fixed-capacity heterogeneous MoE return ingress. */
        static std::unique_ptr<IComputeStage> createMoEOverlayTicketConsume(
            const MoEOverlayTicketConsumeStage::Params &params);

        /** @brief Create planner-bound continuation dispatch packet capture. */
        static std::unique_ptr<IComputeStage>
        createMoEOverlayActivationDispatchPack(
            const MoEOverlayActivationDispatchPackStage::Params &params);

        /** @brief Create topology-sized direct-mapped decode dispatch capture. */
        static std::unique_ptr<IComputeStage>
        createMoEOverlayActivationDispatchPackBatch(
            const MoEOverlayActivationDispatchPackBatchStage::Params &params);

        /** @brief Create planner-bound follower dispatch packet capture. */
        static std::unique_ptr<IComputeStage>
        createMoEOverlayActivationDispatchConsume(
            const MoEOverlayActivationDispatchConsumeStage::Params &params);

        /** @brief Create planner-bound follower return packet capture. */
        static std::unique_ptr<IComputeStage>
        createMoEOverlayActivationReturnPack(
            const MoEOverlayActivationReturnPackStage::Params &params);

        /** @brief Create planner-bound continuation return packet capture. */
        static std::unique_ptr<IComputeStage>
        createMoEOverlayActivationReturnConsume(
            const MoEOverlayActivationReturnConsumeStage::Params &params);

        /** @brief Create parallel decode return gather and canonical fold. */
        static std::unique_ptr<IComputeStage>
        createMoEOverlayActivationReturnConsumeBatch(
            const MoEOverlayActivationReturnConsumeBatchStage::Params &params);

        /** @brief Create one captured mapped-controller transition. */
        static std::unique_ptr<IComputeStage>
        createMoEOverlayDeviceController(
            const MoEOverlayDeviceControllerStage::Params &params);

        /**
         * @brief Create a host-side routed-row dispatch descriptor stage
         */
        static std::unique_ptr<IComputeStage> createMoEExpertDispatch(
            const MoEExpertDispatchStage::Params &params);

        static std::unique_ptr<IComputeStage> createMoESparseDispatch(
            const MoESparseDispatchStage::Params &params);

        /** @brief Create one direct rank-batched sparse dispatch boundary. */
        static std::unique_ptr<IComputeStage> createMoERankBatchDispatch(
            const MoERankBatchDispatchStage::Params &params);

        static std::unique_ptr<IComputeStage> createMoELocalExpert(
            const MoELocalExpertStage::Params &params);

        /** @brief Create the exact completion node paired with one deferred local expert stage. */
        static std::unique_ptr<IComputeStage> createMoELocalExpertCompletion(
            const MoELocalExpertCompletionStage::Params &params);

        static std::unique_ptr<IComputeStage> createMoESparseReturnReduce(
            const MoESparseReturnReduceStage::Params &params);

        /** @brief Create one direct rank-batched sparse return boundary. */
        static std::unique_ptr<IComputeStage> createMoERankBatchReturnReduce(
            const MoERankBatchReturnReduceStage::Params &params);

        static std::unique_ptr<IComputeStage> createMoEDeviceRebalance(
            const MoEDeviceRebalanceStage::Params &params);

        /**
         * @brief Create one local phase of a sidebanded GPU current-batch LLEP transaction.
         * @param params Exact runtime-table, payload-lane, and phase bindings.
         * @return Graph-capturable local stage; it never owns a collective.
         */
        static std::unique_ptr<IComputeStage> createMoEGPUCurrentBatchLLEP(
            const MoEGPUCurrentBatchLLEPStage::Params &params);

        /**
         * @brief Create the captured HIP serial-decode MoE cadence boundary.
         * @param params Exact ROCm backend and shared controller-workspace binding.
         * @return A graph-capturable publish/acknowledge stage.
         */
        static std::unique_ptr<IComputeStage>
        createMoEDeviceDecodeCommitBoundary(
            const MoEDeviceDecodeCommitBoundaryStage::Params &params);

        /** @brief Create an explicit CPU LLEP begin or restore transaction stage. */
        static std::unique_ptr<IComputeStage> createMoECPUCurrentBatchLLEP(
            const MoECPUCurrentBatchLLEPStage::Params &params);

        /**
         * @brief Create a shared expert FFN stage (always-active dense SwiGLU)
         */
        static std::unique_ptr<IComputeStage> createSharedExpertFFN(
            const SharedExpertFFNStage::Params &params);

        /**
         * @brief Create a shared expert sigmoid gate stage
         */
        static std::unique_ptr<IComputeStage> createSharedExpertGate(
            const SharedExpertGateStage::Params &params);

        /** @brief Create the device-only router-ordered LocalTP MoE reducer. */
        static std::unique_ptr<IComputeStage> createMoECanonicalRouteReduce(
            const MoECanonicalRouteReduceStage::Params &params);

        /** @brief Create the rooted packed CPU canonical-route gather. */
        static std::unique_ptr<IComputeStage> createMoECanonicalRouteGather(
            const MoECanonicalRouteGatherStage::Params &params);

        /** @brief Create the compact rooted CPU canonical-output broadcast. */
        static std::unique_ptr<IComputeStage>
        createMoECanonicalOutputBroadcast(
            const MoECanonicalOutputBroadcastStage::Params &params);

        /** @brief Create the canonical shared-partial rank-bank publisher. */
        static std::unique_ptr<IComputeStage>
        createMoESharedExpertRankBankPublish(
            const MoESharedExpertRankBankPublishStage::Params &params);

        /** @brief Create the root-only fixed-order MoE publication finalizer. */
        static std::unique_ptr<IComputeStage>
        createMoECanonicalPublicationFinalize(
            const MoECanonicalPublicationFinalizeStage::Params &params);

        // =====================================================================
        // GDN (Gated Delta Net) Stages
        // =====================================================================

        /**
         * @brief Create a GDN 4-way projection stage (QKV + Z + alpha + beta)
         */
        static std::unique_ptr<IComputeStage> createGDNProjection(
            const GDNProjectionStage::Params &params);

        /**
         * @brief Create a short 1D causal convolution stage for GDN
         */
        static std::unique_ptr<IComputeStage> createShortConv1d(
            const ShortConv1dStage::Params &params);

        /**
         * @brief Create a GDN delta-rule linear attention recurrence stage
         */
        static std::unique_ptr<IComputeStage> createGDNRecurrence(
            const GDNRecurrenceStage::Params &params);

        /**
         * @brief Create a LocalTP GDN live-state allgather handoff stage
         */
        static std::unique_ptr<IComputeStage> createGDNLiveStateAllGather(
            const GDNLiveStateAllGatherStage::Params &params);

        /**
         * @brief Create a gated RMSNorm stage: RMSNorm(x) * SiLU(gate)
         */
        static std::unique_ptr<IComputeStage> createGatedRMSNorm(
            const GatedRMSNormStage::Params &params);

        /**
         * @brief Create an attention output gate stage: sigmoid(gate) * input
         */
        static std::unique_ptr<IComputeStage> createAttentionOutputGate(
            const AttentionOutputGateStage::Params &params);

        /**
         * @brief Create a Q/gate split stage for FA layers with interleaved Q+gate projection
         */
        static std::unique_ptr<IComputeStage> createQGateSplit(
            const QGateSplitStage::Params &params);

        /**
         * @brief Create an MTP embedding/hidden concat stage
         */
        static std::unique_ptr<IComputeStage> createMTPConcat(
            const MTPConcatStage::Params &params);

        /**
         * @brief Create the graph-owned compact MTP verifier outcome stage.
         */
        static std::unique_ptr<IComputeStage> createMTPVerifierOutcome(
            const MTPVerifierOutcomeStage::Params &params);

        /**
         * @brief Create the captured device-owned MTP verifier prelude.
         */
        static std::unique_ptr<IComputeStage> createMTPVerifierPreparation(
            const MTPVerifierPreparationStage::Params &params);

        /** @brief Create the captured device-owned long-prefill chunk publisher. */
        static std::unique_ptr<IComputeStage> createPrefillChunkMaterialization(
            const PrefillChunkMaterializationStage::Params &params);

        // =====================================================================
        // MPI Communication Stages
        // =====================================================================

        /**
         * @brief Create one native graph-capturable LocalTP rooted collective.
         *
         * The resulting stage always uses the graph-selected explicit stream
         * and rejects transport emulation or host rendezvous.
         */
        static std::unique_ptr<IComputeStage> createTPLocalRootedCollective(
            const TPLocalRootedCollectiveStage::Params &params);

        /**
         * @brief Create an Allreduce stage for MPI collective sum
         *
         * Used after row-parallel GEMM to combine partial results across ranks.
         */
        static std::unique_ptr<IComputeStage> createAllreduce(
            const AllreduceStage::Params &params);

        /**
         * @brief Create an AllGather stage for MPI collective gather
         *
         * Used after column-parallel GEMM (e.g., LM head) to collect distributed
         * output slices into a full tensor on all ranks. Each rank contributes
         * its local slice, and all ranks receive the complete result.
         *
         * Input: local_input [seq_len, dim_local] - this rank's portion
         * Output: full_output [seq_len, dim_full] - complete tensor on ALL ranks
         */
        static std::unique_ptr<IComputeStage> createAllGather(
            const AllGatherStage::Params &params);

        /**
         * @brief Create a variable-sized AllGather stage for heterogeneous tensor parallelism
         *
         * Unlike regular AllGather which assumes equal send counts, AllGatherV supports
         * variable send counts per rank. This is needed when devices have different
         * head counts (e.g., 20 heads on NVIDIA vs 8 heads on AMD).
         *
         * Input: local_input [seq_len, local_dim] - this rank's data
         * Output: full_output [seq_len, sum(recv_counts)] - all gathered data
         *
         * @param params AllGatherV parameters including recv_counts and displacements per rank
         * @return AllGatherVStage instance
         */
        static std::unique_ptr<IComputeStage> createAllGatherV(
            const AllGatherVStage::Params &params);

        /**
         * @brief Create a SendActivations stage for pipeline parallelism
         *
         * Sends activations to the next pipeline stage (MPI rank).
         * Supports both synchronous and asynchronous modes.
         *
         * @param params Send parameters including buffer, destination rank, tag
         * @return SendActivationsStage instance
         */
        static std::unique_ptr<IComputeStage> createSendActivations(
            const SendActivationsStage::Params &params);

        /**
         * @brief Create a ReceiveActivations stage for pipeline parallelism
         *
         * Receives activations from the previous pipeline stage (MPI rank).
         * Supports both synchronous and asynchronous modes.
         *
         * @param params Receive parameters including buffer, source rank, tag
         * @return ReceiveActivationsStage instance
         */
        static std::unique_ptr<IComputeStage> createReceiveActivations(
            const ReceiveActivationsStage::Params &params);

        // =====================================================================
        // Model-Level Stage Factories (for ModelExecutor)
        // =====================================================================

        /**
         * @brief Create an embedding lookup stage
         *
         * Used at the start of forward pass to convert token IDs to embeddings.
         *
         * @param params Embedding parameters including token IDs and output tensor
         * @return EmbeddingStage instance
         */
        static std::unique_ptr<IComputeStage> createEmbedding(
            const EmbeddingStage::Params &params);

        /**
         * @brief Create a hidden-state row-select stage for bucketed prefill LM-head input.
         *
         * Copies one dynamic source row into a stable one-row scratch tensor so
         * captured LM-head GEMM can always use activation offset zero.
         *
         * @param params Row-select parameters including source, scratch, and dimensions.
         * @return HiddenStateRowSelectStage instance.
         */
        static std::unique_ptr<IComputeStage> createHiddenStateRowSelect(
            const HiddenStateRowSelectStage::Params &params);

        /**
         * @brief Create a compact hidden-state rows-select stage for verifier LM-head input.
         *
         * Packs a fixed small row set into [rows, d_model] scratch so the
         * verifier LM head can run one batched projection over selected rows.
         *
         * @param params Multi-row select parameters including source, scratch, and dimensions.
         * @return HiddenStateRowsSelectStage instance.
         */
        static std::unique_ptr<IComputeStage> createHiddenStateRowsSelect(
            const HiddenStateRowsSelectStage::Params &params);

        /**
         * @brief Create an LM head projection stage
         *
         * Used at the end of forward pass to project hidden states to logits.
         *
         * @param params LM head parameters including hidden states and output logits
         * @return LMHeadStage instance
         */
        static std::unique_ptr<IComputeStage> createLMHead(
            const LMHeadStage::Params &params);
    };

} // namespace llaminar2
