/**
 * @file RoPEStage.h
 * @brief Typed query/key rotary-position execution stage.
 *
 * Normal attention rotates Q and, unless RoPE-on-read is active, K. Shifted
 * MTP cache publication has no query at all and may need to rotate only K.
 * This interface represents those operands explicitly so graph builders never
 * manufacture a dummy query or mutate a K tensor through a query-shaped API.
 */

#pragma once

#include "../IComputeStage.h"
#include "../IWorkspaceConsumerStage.h"
#include "../StageParamsBase.h"
#include "../../../memory/BufferId.h"

#include <optional>
#include <vector>
#include <memory>

namespace llaminar2
{
    /**
     * @brief Semantic operand set consumed by one RoPE stage.
     */
    enum class RoPEOperandSet
    {
        QueryAndOptionalKey, ///< Q is required; K may be rotated alongside it.
        KeyOnly,             ///< K is the sole operand for cache publication.
    };

    // Forward declarations
    class ITensorRoPE;
    /**
     * @brief Rotary position encoding stage
     *
     * Type-safe implementation using TensorBase* instead of void*.
     * The tensor's native_type() determines precision dispatch.
     * Uses IActivationTensor::applyRoPE() for polymorphic device dispatch.
     */
    class RoPEStage : public IComputeStage, public IWorkspaceConsumerStage
    {
    public:
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            /** Exact semantic operands represented by this stage. */
            RoPEOperandSet operand_set = RoPEOperandSet::QueryAndOptionalKey;

            // Type-safe tensor pointers (required)
            ITensor *Q = nullptr; ///< Query tensor (IActivationTensor*, modified in-place)
            ITensor *K = nullptr; ///< Key tensor (IActivationTensor*, modified in-place, optional)

            // Hybrid mode output buffers (optional - when set, output goes here instead of in-place)
            ITensor *Q_out = nullptr; ///< FP32 output for Q after RoPE (Hybrid mode)
            ITensor *K_out = nullptr; ///< FP32 output for K after RoPE (Hybrid mode)

            // Configuration
            int n_heads = 0;             ///< Number of query heads
            int n_kv_heads = 0;          ///< Number of KV heads (for GQA)
            int head_dim = 0;            ///< Dimension per head
            int pos_offset = 0;          ///< Position offset (for KV cache) - DEPRECATED: use position_ids
            float theta_base = 10000.0f; ///< RoPE theta base
            int seq_len = 0;             ///< Explicit sequence length (for pre-allocated buffers)

            /// Partial rotary factor: fraction of head_dim that gets rotation.
            /// 1.0 = full RoPE (default), 0.5 = first half rotated, second half pass-through.
            /// Used by models like Qwen 3.5 GDN attention layers.
            float partial_rotary_factor = 1.0f;

            // Per-token position IDs for batched execution (optional, overrides pos_offset)
            // When set, this array should have seq_len elements (total_tokens for batched)
            // For batched mode with batch_size=2, seq_len=2: [pos0_t0, pos0_t1, pos1_t0, pos1_t1]
            const int *position_ids = nullptr; ///< Per-token position IDs array [seq_len]
            /**
             * @brief Device-resident INT32 position IDs for GPU graph replay.
             *
             * This is the resident counterpart to `position_ids`.  When it is
             * set on a GPU stage, the RoPE kernel must read positions from
             * this device buffer directly instead of uploading a host array.
             */
            const void *position_ids_device = nullptr;

            /**
             * @brief The stage also does what comes before the rotation: it splits queries and gates and normalizes the heads.
             *
             * Q and the gate are outputs then, and K is normalized in place. Only for FP32 on a GPU that has the kernel.
             */
            struct AttentionInput
            {
                const ITensor *merged = nullptr;
                ITensor *gate = nullptr;
                const ITensor *q_gamma = nullptr, *k_gamma = nullptr;
                float eps = 0.0f;
                std::optional<BufferId> merged_buffer_id, gate_buffer_id;
            };
            std::optional<AttentionInput> attention_input;

            // Fixed-scale quantization for HybridQ16 mode (used when Q_out is Q16_1)
            // RoPE only processes K projections, so this is the K scale.
            float kv_cache_scale_k = 256.0f; ///< Fixed scale for K Q16 output (d = scale / 32767)

            // Dynamic-scale K output (for HybridQ16 K precision fix)
            // When K is Q16_1 from GEMM, RoPE outputs per-head scales for attention
            float *K_head_scales = nullptr; ///< Output: per-head K scales [seq_len * n_kv_heads]

            // RoPE-on-read mode: skip applying RoPE to K in this stage.
            // When true, only Q gets RoPE applied. K will be stored pre-RoPE in the
            // KV cache and RoPE will be fused into the attention dequant path.
            bool skip_k = false;

            /**
             * @brief Force tiny verifier prefill through grouped decode-equivalent RoPE.
             *
             * MTP all-position verifier graphs use M=2..4 rows but must be
             * numerically equivalent to running M one-token decode steps.
             * Some kernels intentionally use different multi-row prefill math,
             * so verifier graphs request this mode and require the backend to
             * provide an explicit grouped decode-equivalent kernel contract.
             */
            bool force_decode_equivalent_verifier_prefill = false;

            // Optional BufferIds for contract-based coherence
            std::optional<BufferId> q_buffer_id;
            std::optional<BufferId> k_buffer_id;
            std::optional<BufferId> q_out_buffer_id;
            std::optional<BufferId> k_out_buffer_id;
        };

        explicit RoPEStage(Params params);

        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override { return ComputeStageType::ROPE; }
        size_t estimatedFlops() const override;
        size_t estimatedMemoryBytes() const override;
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override { return true; }
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            if (!params_.device_id.is_gpu())
                return GraphLaunchPreparationPolicy::None;
            return params_.position_ids_device
                       ? GraphLaunchPreparationPolicy::CaptureOnly
                       : GraphLaunchPreparationPolicy::CaptureAndReplay;
        }
        StageDumpInfo buildDumpInfoImpl() const override;
        StageBufferRequirements getBufferRequirements() const override;
        StageBufferContract bufferContract() const override;

        /// Record the position offset consumed by the next graph preparation.
        ///
        /// Device publication is deliberately centralized in
        /// prepareGraphLaunch(), where the executor supplies the exact stream
        /// that will launch or capture the graph.
        bool hasDynamicParams() const override { return true; }
        bool supportsDeviceResidentDynamicPositionReplay() const override
        {
            return true;
        }
        void updateDynamicParams(int pos_offset, int seq_len) override
        {
            params_.pos_offset = pos_offset;
            params_.seq_len = seq_len;
            params_.position_ids = nullptr;
            params_.position_ids_device = nullptr;
            position_ids_cache_.clear();
        }

        /**
         * @brief Update explicit per-row position IDs for cached graph reuse.
         *
         * Request-batched MTP sidecars flatten multiple logical requests into
         * one tiny graph.  Rows can therefore share the same absolute position
         * (for example `[595, 595]` for two requests), which is not equivalent
         * to the contiguous scalar range `[595, 596]`.  This method keeps the
         * stable host copy alive for CPU/eager execution. GPU publication, when
         * permitted by the caller's policy, occurs only in prepareGraphLaunch().
         */
        void updateDynamicPositionIds(const int *position_ids, int seq_len) override
        {
            params_.seq_len = seq_len;
            position_ids_cache_.clear();
            if (position_ids && seq_len > 0)
            {
                position_ids_cache_.assign(position_ids, position_ids + seq_len);
                params_.position_ids = position_ids_cache_.data();
                params_.position_ids_device = nullptr;
                params_.pos_offset = position_ids_cache_.front();
            }
            else
            {
                params_.position_ids = nullptr;
                params_.position_ids_device = nullptr;
                params_.pos_offset = 0;
            }
        }

        /**
         * @brief Update device-resident position IDs for cached graph reuse.
         *
         * The caller owns the device buffer lifetime and must publish it on a
         * stream that is visible to this stage's stream before capture/replay.
         * RoPEStage only records the pointer and forwards it to backend kernels;
         * it never copies the positions through host memory.
         */
        void updateDynamicDevicePositionIds(const void *position_ids_device, int seq_len) override
        {
            params_.seq_len = seq_len;
            params_.position_ids = nullptr;
            params_.position_ids_device = position_ids_device;
            position_ids_cache_.clear();
        }

        void resetSessionState() override
        {
            IComputeStage::resetSessionState();
            params_.pos_offset = 0;
            params_.seq_len = 0;
            params_.position_ids = nullptr;
            params_.position_ids_device = nullptr;
            position_ids_cache_.clear();
            retained_position_ids_ready_ = false;
            if (cached_kernel_)
            {
                cached_kernel_->resetDynamicState();
                cached_kernel_->clearGPUStreamBinding();
            }
        }

        /**
         * @brief Reset request-local RoPE params without invalidating device-param storage.
         *
         * CUDA/HIP graphs capture the RoPE dynamic parameter buffer by address.
         * Device-owned position rows and their extent remain part of the
         * preserved executable identity. Host-owned position values remain
         * request-local and are cleared. The next replay publishes new device
         * row contents through the existing ordered request lifecycle.
         */
        void resetSessionStatePreservingCapturedReplay() override
        {
            IComputeStage::resetSessionState();
            params_.pos_offset = 0;
            // Device row storage and its extent are captured topology, not
            // request data. The request publishes new rows into the same bank;
            // clearing this binding would falsely make a retained parent need
            // host preparation before replay. Hard reset still drops it.
            if (!params_.position_ids_device)
                params_.seq_len = 0;
            params_.position_ids = nullptr;
            position_ids_cache_.clear();
            retained_position_ids_ready_ = false;
            if (cached_kernel_)
                cached_kernel_->clearGPUStreamBinding();
        }

        /**
         * @brief Preserve warmed RoPE dynamic buffers for capture-from-Initialized.
         */
        void resetSessionStatePreservingLazyInitialization() override
        {
            resetSessionStatePreservingCapturedReplay();
        }

        const Params &getParams() const { return params_; }

        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            if (!params_.device_id.is_gpu() &&
                !params_.position_ids_device &&
                primaryOperand() != nullptr &&
                primaryOperand()->native_type() == TensorType::FP32 &&
                !params_.Q_out && !params_.K_out &&
                (!params_.K || params_.K->native_type() == TensorType::FP32))
                return CPURetainedTeamMode::CollectiveTeam;
            return CPURetainedTeamMode::None;
        }
        void prepareForRetainedTeam(IDeviceContext *ctx) override;

        // IWorkspaceConsumerStage implementation
        IWorkspaceConsumer *getKernelAsWorkspaceConsumer() override;

        /**
         * @brief Declare the kernel's workspace for this stage's graph rows.
         * @param m Maximum rows one invocation of this graph rotates.
         * @param n Ignored: RoPE consumers receive the effective rotated width instead.
         * @param k Forwarded unchanged.
         * @return The kernel's requirements; CPU angle planes depend on m and the rotated width.
         *
         * GPU RoPE kernels ignore n. CPU kernels size their angle planes from
         * the same effective width execute() rotates, so admission and runtime
         * use one extent.
         */
        WorkspaceRequirements getWorkspaceRequirements(int m, int n = 0, int k = 0) const override;

    private:
        bool isKeyOnly() const noexcept;
        ITensor *primaryOperand() const noexcept;
        int primaryHeadCount() const noexcept;
        ITensorRoPE *getOrCreateStageKernel(TensorBase *Q_base);

        Params params_;

        // Stage-owned RoPE kernel.  Graph-captured dynamic state such as the
        // active stream, workspace pointer, scalar pos_offset, and explicit
        // position-id upload validity is stage-local and must not be shared
        // with other RoPE stages on the same device.
        mutable std::unique_ptr<ITensorRoPE> owned_kernel_;
        mutable ITensorRoPE *cached_kernel_ = nullptr;
        mutable int cached_kernel_tensor_type_ = -1;

        // Mutable cache for getDumpInfo() to store transposed Q16 output
        // HybridQ16 RoPE outputs HEAD_MAJOR layout, but snapshot comparison expects SEQ_MAJOR
        mutable std::vector<float> q_transposed_cache_;
        mutable std::vector<float> k_transposed_cache_;

        // Stable host-side position_ids for graph capture (copied to device each step).
        mutable std::vector<int> position_ids_cache_;
        mutable bool retained_position_ids_ready_ = false;

    };

} // namespace llaminar2
