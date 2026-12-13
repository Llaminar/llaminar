/**
 * @file ROCmBackend.h
 * @brief ROCm/HIP backend public API (no HIP headers exposed)
 *
 * **Purpose**: Public interface for ROCm backend. Implementation lives in .cpp file
 * to avoid exposing hip_runtime.h to other compilation units.
 *
 * @author David Sanftenberg
 */

#pragma once
#include "execution/mtp/MTPShiftedCacheOrigin.h"

#include "../IBackend.h"
#include <memory>
#include <cstdint>
#include <mutex>
#include <vector>

namespace llaminar2
{

    struct ROCmPointerOwnerInfo
    {
        void *base_ptr = nullptr;
        size_t size_bytes = 0;
        int device_id = -1;
        uint64_t sequence = 0;
        uint64_t thread_hash = 0;
        bool active = false;
    };

    /**
     * @class ROCmBackend
     * @brief ROCm/HIP compute backend implementation
     *
     * **Implementation**: See ROCmBackend.cpp
     * **Requirements**: AMD GPU with ROCm 5.0+
     * **Compilation**: Requires hipcc compiler, -DHAVE_ROCM=ON
     */
    class ROCmBackend : public IBackend
    {
    public:
        /** @copydoc IBackend::validateNativeCountedAllGatherFrame */
        bool validateNativeCountedAllGatherFrame(void *memory, std::size_t degree,
            ncclLlaminarCompletionAuthority original, int device_id, void *stream) override;
        /** @copydoc IBackend::enqueueNativeCountedAllGatherFrame */
        bool enqueueNativeCountedAllGatherFrame(void *memory, std::size_t degree,
            std::uint64_t table, std::uint64_t admission, NativeCountedAllGatherPreparation preparation, int device_id, void *stream, unsigned long long *outgoing) override;
        ROCmBackend();
        ~ROCmBackend() override;

        // Memory transfer operations (see IBackend documentation)
        bool deviceToHost(void *dst, const void *src, size_t bytes, int device_id, void *stream) override;
        bool deviceToHostFast(void *dst, const void *src, size_t bytes, int device_id, void *stream) override;
        bool hostToDevice(void *dst, const void *src, size_t bytes, int device_id, void *stream) override;
        bool synchronize(int device_id) override;
        bool streamSynchronize(int device_id) override;
        bool setDevice(int device_id) override;

        // Host memory pinning for async DMA
        bool pinHostMemory(void *ptr, size_t bytes, int device_id) override;
        bool unpinHostMemory(void *ptr, int device_id) override;
        bool registerExternalMappedHostMemory(
            void *ptr,
            size_t bytes,
            int registration_device_id,
            MappedHostRegistrationScope scope) override;
        bool externalMappedHostDevicePointer(
            void *host_ptr,
            int device_id,
            void **device_ptr) override;
        bool unregisterExternalMappedHostMemory(
            void *ptr,
            int registration_device_id) override;

        // GPU-side argmax for greedy sampling
        bool argmaxF32(const void *data_device, int n, int device_id,
                       float *out_value, int *out_index, void *stream,
                       void *partial_vals = nullptr, void *partial_idxs = nullptr,
                       int partial_capacity = 0) override;
        bool argmaxF32BatchedRows(const void *data_device, int rows, int cols, int device_id,
                                  float *out_values, int *out_indices, void *stream,
                                  void *partial_vals = nullptr, void *partial_idxs = nullptr,
                                  int partial_capacity = 0) override;
        bool enqueueArgmaxF32BatchedRowsDevice(
            const void *data_device,
            int rows,
            int cols,
            int device_id,
            void *stream,
            void *out_values_device,
            void *out_indices_device,
            void *partial_vals = nullptr,
            void *partial_idxs = nullptr,
            int partial_capacity = 0,
            int output_stride = 1) override;
        bool enqueueArgmaxF32RowsShardLocalToPairsDevice(
            const void *local_logits_device,
            int rows,
            int local_cols,
            int vocab_offset,
            const void *verifier_input_tokens_device,
            const void *generated_token_counts_device,
            const void *penalty_policy_device,
            const void *active_rows_device,
            void *out_pairs_device,
            void *partial_vals,
            void *partial_idxs,
            int partial_capacity,
            int device_id,
            void *stream) override;
        bool enqueuePackShardTop2ConfidenceFromPartialsDevice(
            void *pairs_output_device,
            const void *partial_vals_device,
            const void *partial_idxs_device,
            int scan_count,
            int vocab_offset,
            bool indices_are_local,
            int device_id,
            void *stream) override;
        bool enqueueFinalizeShardArgmaxPublishMTPChainDevice(
            const void *gathered_pairs_device,
            int participants,
            void *out_value_device,
            void *out_index_device,
            void *chain_condition_token_device,
            void *chain_position_id_device,
            int chain_position_increment,
            int device_id,
            void *stream,
            void *generation_control_device = nullptr,
            int draft_slot = 0,
            int pair_stride = 2) override;
        bool enqueueFinalizeShardArgmaxRowsDevice(
            const void *gathered_pairs_device,
            int rows,
            int participants,
            const void *active_rows_device,
            void *out_values_device,
            void *out_indices_device,
            int device_id,
            void *stream,
            int output_stride = 1) override;
        bool enqueueArgmaxF32BatchedRowsAndPublishMTPChainDevice(
            const void *data_device,
            int rows,
            int cols,
            int device_id,
            void *stream,
            void *out_values_device,
            void *out_indices_device,
            void *chain_condition_tokens_device,
            void *chain_position_ids_device,
            int chain_position_increment,
            void *partial_vals,
            void *partial_idxs,
            int partial_capacity,
            int output_stride = 1,
            void *generation_control_device = nullptr,
            int draft_slot = 0) override;
        bool enqueueRetainMTPFirstTransactionDraftBoundaryDevice(
            const void *data_words_device,
            int word_count,
            int boundary,
            int draft_slot,
            const void *condition_token_device,
            const void *position_id_device,
            const void *generation_control_device,
            int generation_control_stride,
            void *diagnostic_record_device,
            int device_id,
            void *stream) override;
        bool enqueueConfigureMTPGreedyPenaltyPolicyDevice(
            void *controls_device,
            float presence_penalty,
            float frequency_penalty,
            bool first_token_already_in_history,
            int device_id,
            void *stream, float repetition_penalty = 1.0f) override;
        bool enqueueArgmaxF32RowsWithHistoryDevice(
            const void *data_device,
            int rows,
            int cols,
            const GenerationPenaltyHistory &history,
            int device_id,
            void *stream,
            void *out_values_device,
            void *out_indices_device,
            void *partial_vals,
            void *partial_idxs,
            int partial_capacity,
            int output_stride = 1) override;
        bool enqueueApplyMTPPenaltiesToF32RowsDevice(
            void *data_device,
            int rows,
            int cols,
            int row_stride,
            const void *verifier_input_tokens_device,
            const void *generated_token_counts_device,
            const void *penalty_policy_device,
            int device_id,
            void *stream,
            const void *active_rows_device = nullptr) override;
        bool enqueueApplyMTPBranchPenaltiesToF32RowDevice(
            void *data_device,
            int cols,
            const void *first_condition_token_device,
            const void *prior_draft_tokens_device,
            int prior_draft_count,
            const void *generated_token_counts_device,
            const void *penalty_policy_device,
            int device_id,
            void *stream) override;
        bool enqueueCommitMTPGreedyPenaltyHistoryDevice(
            const void *output_tokens_device,
            const void *output_meta_device,
            void *penalty_policy_device,
            const void *accepted_state_counts_device,
            const void *stopped_flags_device,
            int output_token_capacity,
            int vocab_size,
            void *generated_token_counts_device,
            int device_id,
            void *stream) override;
        bool enqueueCommitGenerationTokenHistoryDevice(
            const void *token_device,
            int vocab_size,
            void *generated_token_counts_device,
            int device_id,
            void *stream) override;
        /** @copydoc IBackend::enqueueNativePipelineByteFrame */
        bool enqueueNativePipelineByteFrame(const NativePipelineByteInvocation &invocation,
            NativePipelineByteOperation operation, int device_id, void *stream) override;
        /** @copydoc IBackend::enqueueCommitMTPDirectTokenHistoryDevice */
        bool enqueueCommitMTPDirectTokenHistoryDevice(
            const void *token_device,
            int vocab_size,
            void *generated_token_counts_device,
            void *penalty_policy_device,
            int device_id,
            void *stream) override;

        // GPU-side top-k selection for sampling
        bool topKF32(const void *data_device, int n, int k, int device_id,
                     float *out_values, int *out_indices, void *stream) override;
        bool sampleTopKTopPF32(const void *data_device, int n,
                               int top_k, float top_p, float temperature,
                               uint64_t rng_seed, uint64_t rng_offset,
                               int device_id, int *out_token,
                               void *stream) override;
        bool enqueueSampleTopKTopPF32Device(const void *data_device, int n,
                                            int top_k, float top_p, float temperature,
                                            uint64_t rng_seed, uint64_t rng_offset,
                                            int device_id, void *stream,
                                            void *out_token_device) override;
        bool enqueuePublishInt32ControlScalarDevice(
            int32_t value,
            void *out_value_device,
            int device_id,
            void *stream) override;
        bool enqueueBuildTopKTopPDistributionF32Device(const void *data_device, int n,
                                                       int top_k, float top_p, float temperature,
                                                       int device_id, void *stream,
                                                       void *out_token_ids_device,
                                                       void *out_probs_device,
                                                       void *scratch_values_device = nullptr,
                                                       void *scratch_indices_device = nullptr,
                                                       int scratch_capacity = 0) override;
        bool enqueueBuildTopKTopPDistributionsF32Device(
            const void *data_device,
            int row_count,
            int n,
            int row_stride,
            int top_k,
            float top_p,
            float temperature,
            int device_id,
            void *stream,
            void *out_token_ids_device,
            int out_stride,
            void *out_probs_device,
            void *scratch_values_device = nullptr,
            void *scratch_indices_device = nullptr,
            int scratch_capacity = 0,
            const void *active_rows_device = nullptr) override;
        /** @copydoc IBackend::enqueueBuildTopKTopPDistributionsF32WithHistoryDevice */
        bool enqueueBuildTopKTopPDistributionsF32WithHistoryDevice(
            const void *data_device,
            int row_count,
            int n,
            int row_stride,
            int top_k,
            float top_p,
            float temperature,
            int device_id,
            void *stream,
            void *out_token_ids_device,
            int out_stride,
            void *out_probs_device,
            void *scratch_values_device,
            void *scratch_indices_device,
            int scratch_capacity,
            const GenerationPenaltyHistory &history) override;
        bool enqueueBuildTopKTopPProcessedLogitsF32Device(
            const void *data_device,
            int row_count,
            int n,
            int row_stride,
            int top_k,
            float top_p,
            float temperature,
            int device_id,
            void *stream,
            void *out_logits_device,
            int out_row_stride,
            void *scratch_values_device = nullptr,
            void *scratch_indices_device = nullptr,
            int scratch_capacity = 0) override;
        bool enqueueSampleDistributionF32Device(
            const void *token_ids_device,
            const void *probs_device,
            int top_k,
            float threshold,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_probability_device = nullptr,
            uint64_t threshold_seed = 0,
            const void *threshold_position_device = nullptr,
            int threshold_position_offset = 0,
            const uint64_t *threshold_seed_device = nullptr) override;
        bool enqueueSampleProcessedLogitsF32Device(
            const void *logits_device,
            int vocab_size,
            int row_stride,
            float threshold,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_probability_device = nullptr) override;
        bool enqueueSampleProcessedLogitsF32DeviceIfSpeculativeBatchNeedsBonus(
            const void *logits_device,
            int vocab_size,
            int row_stride,
            float threshold,
            const void *verify_tokens_device,
            const void *verify_accepted_device,
            int row_count,
            int first_token,
            const void *first_token_device,
            const int *stop_tokens_host,
            int stop_token_count,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_probability_device = nullptr,
            uint64_t threshold_seed = 0,
            const void *threshold_position_device = nullptr,
            int threshold_position_offset = 0) override;
        bool enqueueSoftmaxAndSampleTemperatureLogitsF32Device(
            const void *logits_device,
            int vocab_size,
            int row_stride,
            float temperature,
            float threshold,
            int device_id,
            void *stream,
            void *out_probabilities_device,
            int out_row_stride,
            void *out_token_device,
            void *out_probability_device = nullptr) override;
        bool enqueueScaleAndSampleTemperatureLogitsF32Device(
            const void *logits_device,
            int vocab_size,
            int row_stride,
            float temperature,
            float threshold,
            int device_id,
            void *stream,
            void *out_logits_device,
            int out_row_stride,
            void *out_token_device,
            void *out_probability_device = nullptr) override;
        bool enqueueSoftmaxProcessedLogitsF32Device(
            const void *logits_device,
            int row_count,
            int vocab_size,
            int row_stride,
            int device_id,
            void *stream,
            void *out_probabilities_device,
            int out_row_stride) override;
        bool enqueueFillInverseExponentialSamplesF32Device(
            void *out_samples_device,
            int row_count,
            int vocab_size,
            int row_stride,
            uint64_t seed,
            int first_logical_position,
            int device_id,
            void *stream) override;
        bool enqueueSpeculativeVerifyDistributionsF32Device(
            const void *target_token_ids_device,
            const void *target_probs_device,
            const void *draft_token_ids_device,
            const void *draft_probs_device,
            int top_k,
            int draft_token,
            uint64_t accept_seed,
            uint64_t accept_offset,
            uint64_t residual_seed,
            uint64_t residual_offset,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_accepted_device,
            void *out_accept_probability_device = nullptr,
            void *out_accept_threshold_device = nullptr) override;
        bool enqueueSpeculativeVerifyDistributionsF32DeviceThresholds(
            const void *target_token_ids_device,
            const void *target_probs_device,
            const void *draft_token_ids_device,
            const void *draft_probs_device,
            int top_k,
            int draft_token,
            float accept_threshold,
            float residual_threshold,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_accepted_device,
            void *out_accept_probability_device = nullptr,
            void *out_accept_threshold_device = nullptr) override;
        bool enqueueSpeculativeVerifyDistributionsF32DeviceThresholdsBatch(
            const void *target_token_ids_device,
            const void *target_probs_device,
            const void *draft_token_ids_device,
            const void *draft_probs_device,
            int top_k,
            int distribution_stride,
            const int *draft_tokens_host,
            const float *accept_thresholds_host,
            const float *residual_thresholds_host,
            int row_count,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_accepted_device,
            void *out_accept_probability_device = nullptr,
            void *out_accept_threshold_device = nullptr) override;
        bool enqueueSpeculativeVerifyDistributionsF32DeviceThresholdsBatchDeviceTokens(
            const void *target_token_ids_device,
            const void *target_probs_device,
            const void *draft_token_ids_device,
            const void *draft_probs_device,
            int top_k,
            int distribution_stride,
            const void *draft_tokens_device,
            const float *accept_thresholds_host,
            const float *residual_thresholds_host,
            int row_count,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_accepted_device,
            void *out_accept_probability_device = nullptr,
            void *out_accept_threshold_device = nullptr,
            const void *draft_token_probabilities_device = nullptr,
            uint64_t inverse_sample_seed = 0,
            int inverse_sample_first_logical_position = 0,
            int inverse_sample_vocab_size = 0,
            const void *threshold_base_position_device = nullptr,
            int threshold_position_offset = 0,
            const int *generation_control_device = nullptr,
            const uint64_t *threshold_seed_device = nullptr) override;
        bool enqueueSpeculativeVerifyProcessedLogitsF32DeviceThresholdsBatchDeviceTokens(
            const void *target_logits_device,
            const void *draft_logits_device,
            int row_count,
            int vocab_size,
            int target_row_stride,
            int draft_row_stride,
            const void *draft_tokens_device,
            const float *accept_thresholds_host,
            const float *residual_thresholds_host,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_accepted_device,
            void *out_accept_probability_device = nullptr,
            void *out_accept_threshold_device = nullptr,
            const void *draft_token_probabilities_device = nullptr) override;
        bool enqueueSpeculativeVerifyProcessedTargetDraftProbabilitiesF32DeviceThresholdsBatchDeviceTokens(
            const void *target_logits_device,
            const void *draft_probabilities_device,
            int row_count,
            int vocab_size,
            int target_row_stride,
            int draft_row_stride,
            const void *draft_tokens_device,
            const float *accept_thresholds_host,
            uint64_t inverse_sample_seed,
            int inverse_sample_first_logical_position,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_accepted_device,
            void *out_accept_probability_device = nullptr,
            void *out_accept_threshold_device = nullptr,
            bool no_draft_probabilities = false,
            const void *threshold_base_position_device = nullptr,
            int threshold_position_offset = 0) override;
        bool enqueueSpeculativeVerifyProcessedTargetDraftLogitsF32DeviceThresholdsBatchDeviceTokens(
            const void *target_logits_device,
            const void *draft_logits_device,
            int row_count,
            int vocab_size,
            int target_row_stride,
            int draft_row_stride,
            const void *draft_tokens_device,
            const float *accept_thresholds_host,
            uint64_t inverse_sample_seed,
            int inverse_sample_first_logical_position,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_accepted_device,
            void *out_accept_probability_device = nullptr,
            void *out_accept_threshold_device = nullptr,
            const void *draft_token_probabilities_device = nullptr) override;
        bool enqueueSpeculativeVerifyProbabilitiesF32DeviceThresholdsBatchDeviceTokens(
            const void *target_probabilities_device,
            const void *draft_probabilities_device,
            const void *inverse_rejection_samples_device,
            int row_count,
            int vocab_size,
            int target_row_stride,
            int draft_row_stride,
            int inverse_sample_row_stride,
            const void *draft_tokens_device,
            const float *accept_thresholds_host,
            int device_id,
            void *stream,
            void *out_token_device,
            void *out_accepted_device,
            void *out_accept_probability_device = nullptr,
            void *out_accept_threshold_device = nullptr,
            bool no_draft_probabilities = false) override;
        bool enqueueSummarizeSpeculativeVerifyBatch(
            const void *verify_tokens_device,
            const void *verify_accepted_device,
            int row_count,
            int first_token,
            const int *stop_tokens_host,
            int stop_token_count,
            const void *bonus_token_device,
            bool has_bonus_token,
            int device_id,
            void *stream,
            int out_token_capacity,
            void *out_tokens_device,
            void *out_meta_device,
            const void *max_state_commit_rows_device = nullptr,
            int leading_committed_output_count = 0) override;
        bool enqueueSummarizeSpeculativeVerifyBatchDeviceFirstToken(
            const void *verify_tokens_device,
            const void *verify_accepted_device,
            int row_count,
            const void *first_token_device,
            const int *stop_tokens_host,
            int stop_token_count,
            const void *bonus_token_device,
            bool has_bonus_token,
            int device_id,
            void *stream,
            int out_token_capacity,
            void *out_tokens_device,
            void *out_meta_device,
            const void *max_state_commit_rows_device = nullptr,
            int leading_committed_output_count = 0) override;
        bool enqueueSummarizeSpeculativeVerifyBatchDeviceGenerationControls(
            const void *verify_tokens_device,
            const void *verify_accepted_device,
            const void *greedy_draft_tokens_device,
            int row_count,
            const void *first_token_device,
            const void *stop_tokens_device,
            const void *bonus_token_device,
            bool has_bonus_token,
            const void *generation_control_device,
            int device_id,
            void *stream,
            int out_token_capacity,
            void *out_tokens_device,
            void *out_meta_device) override;
        bool enqueueSampleAndSummarizeSerialEquivalentSpeculativeBatchDeviceGenerationControls(
            const void *target_token_ids_device,
            const void *target_probs_device,
            int target_row_stride,
            int top_k,
            int row_count,
            uint64_t threshold_seed,
            const void *threshold_position_device,
            int threshold_position_offset,
            const void *verifier_input_tokens_device,
            const void *stop_tokens_device,
            const void *generation_control_device,
            int device_id,
            void *stream,
            int out_token_capacity,
            void *sampled_target_tokens_device,
            void *out_tokens_device,
            void *out_meta_device,
            void *first_transaction_diagnostic_device = nullptr,
            const uint64_t *threshold_seed_device = nullptr) override;
        bool enqueueSummarizeGreedySpeculativeVerifyBatch(
            const void *verify_tokens_device,
            const void *draft_tokens_device,
            int compare_row_count,
            int first_token,
            const int *stop_tokens_host,
            int stop_token_count,
            int device_id,
            void *stream,
            int out_token_capacity,
            void *out_tokens_device,
            void *out_meta_device,
            const void *max_state_commit_rows_device = nullptr,
            int leading_committed_output_count = 0) override;
        bool enqueueSummarizeGreedySpeculativeVerifyBatchDeviceControls(
            const void *verify_tokens_device,
            const void *draft_tokens_device,
            int compare_row_count,
            const void *active_verifier_row_count_device,
            const void *stop_tokens_device,
            int device_id,
            void *stream,
            int out_token_capacity,
            void *out_tokens_device,
            void *out_meta_device,
            const void *max_state_commit_rows_device = nullptr,
            const void *next_leading_committed_output_count_device = nullptr) override;
        bool enqueueAdvanceSpeculativeCommitBoundary(
            void *meta_device,
            int request_count,
            int meta_stride,
            void *decode_rounds_committed_device,
            void *decode_rounds_until_maintenance_device,
            void *maintenance_due_device,
            void *decode_boundary_advanced_device,
            int device_id,
            void *stream) override;
        bool enqueuePublishSerialDecodeCommitBoundary(
            void *decode_rounds_committed_device,
            void *decode_rounds_until_maintenance_device,
            void *maintenance_due_device,
            void *decode_boundary_advanced_device,
            int device_id,
            void *stream) override;
        bool enqueueAcknowledgeDecodeCommitBoundary(
            void *decode_rounds_until_maintenance_device,
            void *maintenance_due_device,
            void *decode_boundary_advanced_device,
            int device_id,
            void *stream) override;
        bool enqueueInitializeDeviceMoERebalanceDispatchTicket(
            uint64_t session_epoch,
            uint64_t workspace_generation,
            uint32_t participant_id,
            uint32_t participant_count,
            void *ticket_device,
            int device_id,
            void *stream) override;
        bool enqueuePublishDeviceMoERebalanceDispatchTicket(
            const void *controller_magic_device,
            const void *controller_version_device,
            const void *controller_error_device,
            const void *decode_rounds_committed_device,
            const void *decode_rounds_until_maintenance_device,
            const void *maintenance_due_device,
            const void *decode_boundary_advanced_device,
            void *ticket_device,
            int device_id,
            void *stream) override;
        bool enqueueInitializeDeviceGeneration(
            int request_count,
            int max_new_tokens,
            const sampling_math::DeviceGenerationPolicy &depth_policy,
            sampling_math::DeviceGenerationLeadingRowDisposition
                initial_leading_row_disposition,
            int response_token_stride,
            void *response_tokens_device,
            int control_stride,
            void *control_device,
            int device_id,
            void *stream,
            const sampling_math::DeviceGenerationInitialization &initialization = {}) override;
        /** @copydoc IBackend::enqueuePublishOrdinaryGenerationSample */
        bool enqueuePublishOrdinaryGenerationSample(
            const sampling_math::OrdinaryGenerationPublication &publication,
            int device_id, void *stream) override;
        bool enqueueInitializeDeviceGenerationDispatchTicket(
            uint64_t session_epoch,
            uint64_t workspace_generation,
            void *control_device,
            int control_stride,
            int request_count,
            void *dispatch_tickets_device,
            int device_id,
            void *stream) override;
        bool enqueueInitializeDeviceGenerationDispatchTicketWithSuffix(
            uint64_t session_epoch,
            uint64_t workspace_generation,
            void *control_device,
            int control_stride,
            int request_count,
            const void *next_suffix_active_device,
            void *dispatch_tickets_device,
            int device_id,
            void *stream) override;
        [[nodiscard]] bool supportsMappedHostDispatchTicketPublication() const noexcept override
        {
            return true;
        }
        bool enqueuePublishDeviceGenerationDispatchTicketsToMappedHost(
            void *control_device,
            int control_stride,
            int request_count,
            const void *maintenance_due_device,
            void *dispatch_tickets_device,
            void *mapped_host_tickets_device,
            int device_id,
            void *stream) override;
        bool enqueuePublishDeviceGenerationDispatchTicketsWithSuffix(
            void *control_device,
            int control_stride,
            int request_count,
            const void *maintenance_due_device,
            const void *next_suffix_active_device,
            void *dispatch_tickets_device,
            void *mapped_host_tickets_device,
            int device_id,
            void *stream) override;
        bool enqueuePublishDeviceGenerationDispatchTickets(
            void *control_device,
            int control_stride,
            int request_count,
            const void *maintenance_due_device,
            void *dispatch_tickets_device,
            int device_id,
            void *stream) override;
        bool enqueueInitializePromptSuffixAfterAdmission(
            void *sam_base_device,
            const void *first_condition_token_device,
            const void *generation_control_device,
            void *draft_tokens_device,
            int draft_token_capacity,
            bool append_first_condition_token,
            bool is_continue_response,
            bool allow_initial_probe,
            int initial_draft_depth,
            int device_id,
            void *stream) override;
        bool enqueueCommitAndProbePromptSuffix(
            void *sam_base_device,
            const void *response_tokens_device,
            int response_token_capacity,
            const void *generation_control_device,
            const void *outcome_meta_device,
            void *draft_tokens_device,
            int draft_token_capacity,
            int device_id,
            void *stream) override;
        bool enqueuePublishMoECurrentBatchLLEPEvidenceToGenerationControl(
            const void *runtime_layers_device,
            int layer_count,
            void *generation_control_device,
            int generation_control_stride,
            int request_count,
            int device_id,
            void *stream) override;
        bool enqueuePrepareDeviceGenerationTransactionBudget(
            void *control_device,
            int control_stride,
            int request_count,
            int verifier_row_capacity,
            const void *maintenance_rows_remaining_device,
            const void *maintenance_due_device,
            void *decode_boundary_advanced_device,
            int device_id,
            void *stream) override;
        /** @copydoc IBackend::enqueueCommitDeviceGenerationAndDeriveSpeculativePublicationMetadata */
        bool enqueueCommitDeviceGenerationAndDeriveSpeculativePublicationMetadata(
            const void *output_tokens_device,
            int output_token_stride,
            void *meta_device,
            int meta_stride,
            const void *base_cached_tokens_device,
            int request_count,
            int padded_state_rows_per_request,
            void *response_tokens_device,
            int response_token_stride,
            void *control_device,
            int control_stride,
            int device_id,
            void *stream,
            void *out_restore_rows_device,
            void *out_target_cached_tokens_device,
            void *out_accepted_state_counts_device,
            void *out_ok_device,
            void *out_next_condition_tokens_device = nullptr,
            void *out_all_drafts_accepted_flags_device = nullptr,
            void *out_stopped_flags_device = nullptr,
            void *out_next_sidecar_condition_tokens_device = nullptr,
            void *out_next_sidecar_position_ids_device = nullptr,
            void *out_next_verifier_condition_tokens_device = nullptr,
            const void *verifier_input_tokens_device = nullptr,
            int verifier_input_token_stride = 0,
            void *out_committed_verifier_identity_device = nullptr,
            sampling_math::MTPDepthTransactionTrace *depth_transaction_trace_device = nullptr) override;
        bool enqueueDeriveSpeculativePublicationMetadata(
            const void *meta_device,
            int meta_stride,
            const void *base_cached_tokens_device,
            int request_count,
            int padded_state_rows_per_request,
            int max_state_commit_rows,
            int device_id,
            void *stream,
            void *out_restore_rows_device,
            void *out_target_cached_tokens_device,
            void *out_accepted_state_counts_device,
            void *out_ok_device,
            void *out_next_condition_tokens_device = nullptr,
            const void *output_tokens_device = nullptr,
            int output_token_stride = 0,
            void *out_all_drafts_accepted_flags_device = nullptr,
            void *out_stopped_flags_device = nullptr,
            void *out_next_verifier_condition_tokens_device = nullptr) override;
        bool enqueueDeriveShiftedSpeculativePublicationMetadataFromPrimary(
            const void *base_cached_tokens_device,
            const void *main_target_cached_tokens_device,
            const void *main_publication_ok_device,
            int request_count,
            int mtp_depth,
            int device_id,
            void *stream,
            void *out_target_cached_tokens_device,
            void *out_accepted_state_counts_device,
            void *out_ok_device,
            MTPShiftedCacheOrigin origin=MTPShiftedCacheOrigin::SuccessorPairsOnly) override;
        bool enqueuePrepareSpeculativeShiftedKVTokens(
            const void *meta_device,
            int meta_stride,
            const void *output_tokens_device,
            int output_token_stride,
            int request_index,
            int first_output_token_index,
            int row_count,
            int32_t filler_token,
            int device_id,
            void *stream,
            void *out_tokens_device,
            const void *base_positions_device,
            int position_offset,
            void *out_position_ids_device) override;
        bool enqueuePrepareMTPBatchedSidecarInputs(
            const void *condition_tokens_device,
            int condition_token_stride,
            const void *base_positions_device,
            int position_offset,
            int request_count,
            int device_id,
            void *stream,
            void *out_condition_tokens_device,
            void *out_position_ids_device) override;
        bool enqueuePrepareMTPVerifierPositionIds(
            const void *base_positions_device,
            int request_count,
            int padded_seq_len,
            int device_id,
            void *stream,
            void *out_position_ids_device) override;
        bool enqueuePrepareMTPVerifierGeometry(
            const void *base_positions_device,
            const void *valid_graph_rows_device,
            int valid_graph_row_count,
            void *generation_control_device,
            int generation_control_stride,
            int request_count,
            int padded_seq_len,
            int device_id,
            void *stream,
            void *out_position_ids_device,
            void *out_request_lengths_device) override;
        bool enqueuePrepareMTPVerifierControlledRow(
            const void *first_token_device,
            const void *draft_tokens_device,
            const void *base_position_device,
            void *generation_control_row_device,
            int generation_control_stride,
            int padded_seq_len,
            int device_id,
            void *stream,
            void *out_tokens_device,
            void *out_position_ids_device,
            void *out_request_length_device,
            void *out_base_position_snapshot_device) override;
        /** @brief Enqueue the shared typed logical-frontier initializer on its exact stream. */
        bool enqueueInitializeGenerationLogicalState(
            const GenerationLogicalStateInitialization &initialization,
            int device_id, void *stream) override;

        // GPU-side sparse logit penalty application
        bool prepareLogitPenaltyWorkspace(
            int vocab_size,
            int device_id) override;
        /**
         * @brief Admit immutable prompt membership into the device-owned token history.
         * @param counts_device Persistent packed history row, already reset on its producer.
         * @param unique_tokens Sorted unique host token IDs; only this live extent is transferred.
         * @param token_count Number of unique prompt tokens.
         * @param vocab_size Logical vocabulary size and preallocated sparse workspace bound.
         * @param device_id Owning GPU ordinal.
         * @param stream Exact non-null admission stream; no capture or synchronization.
         * @return Whether the complete copy, transform and reuse publication were enqueued.
         */
        bool initializePromptRepetitionHistory(
            void *counts_device, const int32_t *unique_tokens, int token_count,
            int vocab_size, int device_id, void *stream) override;

        bool applyLogitPenaltiesF32(void *logits_device,
                                    const int *token_ids_host,
                                    const float *penalties_host,
                                    int num_penalties, int vocab_size,
                                    int device_id, void *stream, float repetition_penalty = 1.0f) override;
        bool enqueueLogitPenaltiesF32Device(void *logits_device,
                                            const void *token_ids_device,
                                            const void *penalties_device,
                                            int num_penalties, int vocab_size,
                                            int device_id, void *stream, float repetition_penalty = 1.0f) override;

        // Event operations (fine-grained synchronization)
        void *createEvent(int device_id) override;
        void *createTimingEvent(int device_id) override;
        void destroyEvent(void *event, int device_id) override;
        bool recordEvent(void *event, int device_id, void *stream) override;
        bool waitForEvent(void *event, int device_id) override;
        /** @copydoc IBackend::queryEvent */
        bool queryEvent(void *event, int device_id, bool *ready) override;
        bool eventElapsedTimeMs(
            void *start_event,
            void *stop_event,
            int device_id,
            float *out_ms) override;

        // Memory allocation operations
        void *allocate(size_t bytes, int device_id) override;
        /** @copydoc IBackend::allocatePeerCoherent */
        void *allocatePeerCoherent(size_t bytes, int device_id) override;

        void free(void *ptr, int device_id) override;
    private:
        /** @brief Shared canonical allocation path supporting standard or uncached peer-coherent VRAM. */
        void *allocateWithCoherence(size_t bytes, int device_id, bool peer_coherent);
    public:

        /** @copydoc IBackend::retainNativeAllocation */
        NativeAllocationCaptureLease retainNativeAllocation(
            const void* pointer, size_t bytes, int device_id) override;
        bool memset(void *ptr, int value, size_t bytes, int device_id, void *stream) override;
        bool enqueuePreparePrefillChunkView(
            const void *request_token_ids_device,
            const void *request_position_ids_device,
            const void *request_total_rows_device,
            const void *cached_tokens_device,
            int request_row_capacity,
            int bucket_seq_len,
            int pad_token_id,
            bool require_exact_rows,
            int device_id,
            void *stream,
            void *out_token_ids_device,
            void *out_position_ids_device,
            void *out_real_rows_device,
            void *out_row_stride_device) override;
        /**
         * @brief Enqueue an in-device copy on an explicit ROCm stream.
         *
         * This is the non-synchronizing copy path used by graph-friendly hot
         * loops such as MTP sidecar token chaining. Callers must pass an
         * explicit stream; the implementation deliberately refuses HIP's null
         * stream.
         */
        bool deviceCopyAsync(void *dst, const void *src, size_t bytes,
                             int device_id, void *stream) override;
        bool vectorAddInplace(void *output, const void *input, size_t count,
                      int element_size, int device_id, void *stream) override;

        // Zero-copy mapped memory operations
        void *allocateMapped(size_t bytes, int device_id, void **device_ptr) override;
        void *allocatePortableMapped(size_t bytes, int device_id, void **device_ptr) override;
        [[nodiscard]] bool supportsPortableMappedAllocation() const noexcept override
        {
            return true;
        }
        void freeMapped(void *host_ptr, int device_id) override;

        // Device query operations
        int deviceCount() const override;
        std::string backendName() const override;
        std::string deviceName(int device_id) const override;
        size_t deviceMemoryTotal(int device_id) const override;
        size_t deviceMemoryFree(int device_id) const override;
        [[nodiscard]] DeviceAllocationAccounting
        deviceAllocationAccounting(int device_id) const override;

        /**
         * @brief Trim unused HIP graph/default-pool reservations without reset.
         * @param device_id HIP device ordinal whose retired caches are trimmed.
         * @return Driver and allocator accounting before and after the trim.
         */
        DeviceMemoryCacheReclamationResult
        trimUnusedDeviceMemoryCaches(int device_id) override;

        /** @copydoc IBackend::retireExclusiveDeviceRuntimeGeneration */
        DeviceRuntimeGenerationRetirementResult
        retireExclusiveDeviceRuntimeGeneration(
            const DeviceRuntimeGenerationRetirementRequest &request) override;

        /** @copydoc IBackend::deviceRuntimeGeneration */
        [[nodiscard]] std::uint64_t
        deviceRuntimeGeneration(int device_id) const override;

        // Capability queries
        bool supportsBF16(int device_id) const override;
        bool supportsFP16(int device_id) const override;
        bool supportsINT8(int device_id) const override;

        // Backend identity
        DeviceType backendDeviceType() const override { return DeviceType::ROCm; }

        // Compute operations
        bool gemmIQ4NL(
            const void *A_device,
            const void *B_device,
            void *C_device,
            int m,
            int n,
            int k,
            int device_id) override;

        // Stream management
        void *createStream(int device_id) override;
        void destroyStream(void *stream, int device_id) override;
        bool synchronizeStream(void *stream, int device_id) override;
        bool streamWaitEvent(void *stream, void *event, int device_id) override;

        /** @copydoc IBackend::supportsStreamTimelineSignal32 */
        bool supportsStreamTimelineSignal32(int device_id) const override;

        /** @copydoc IBackend::allocateStreamTimelineSignal32 */
        void *allocateStreamTimelineSignal32(int device_id) override;

        /** @copydoc IBackend::freeStreamTimelineSignal32 */
        void freeStreamTimelineSignal32(void *signal, int device_id) override;

        /** @copydoc IBackend::streamWaitTimelineSignal32 */
        bool streamWaitTimelineSignal32(
            void *stream,
            void *signal,
            uint32_t value,
            int device_id) override;

        /** @copydoc IBackend::streamPublishTimelineSignal32 */
        bool streamPublishTimelineSignal32(
            void *stream,
            void *signal,
            uint32_t value,
            int device_id) override;

        /** @copydoc IBackend::supportsStreamTimelineSignal64 */
        bool supportsStreamTimelineSignal64(int device_id) const override;
        /** @copydoc IBackend::allocateStreamTimelineSignal64 */
        void *allocateStreamTimelineSignal64(int device_id) override;
        /** @copydoc IBackend::freeStreamTimelineSignal64 */
        void freeStreamTimelineSignal64(void *signal, int device_id) override;
        /** @copydoc IBackend::streamWaitTimelineSignal64 */
        bool streamWaitTimelineSignal64(
            void *stream,
            void *signal,
            uint64_t value,
            int device_id) override;
        /** @copydoc IBackend::streamPublishTimelineSignal64 */
        bool streamPublishTimelineSignal64(
            void *stream,
            void *signal,
            uint64_t value,
            int device_id) override;

        // Async H2D without sync (for pipelined loading)
        bool hostToDeviceOnStream(void *dst, const void *src, size_t bytes,
                                  int device_id, void *stream) override;
        bool deviceToHostOnStream(void *dst, const void *src, size_t bytes,
                                  int device_id, void *stream) override;
        /** @copydoc IBackend::prepareMappedHostCopyKernels */
        bool prepareMappedHostCopyKernels(int device_id) override;
        /** @copydoc IBackend::prepareCapturedTransferChannelKernels */
        bool prepareCapturedTransferChannelKernels(int device_id, int timeout_ms, std::uint64_t *timeout_ticks) override;
        /** @copydoc IBackend::enqueueCapturedTransferChannelBatch */
        bool enqueueCapturedTransferChannelBatch(const CapturedTransferChannelBatch &batch,
            int device_id, void *stream) override;

        /** @copydoc IBackend::enqueueCapturedTransferChannelPacked */
        bool enqueueCapturedTransferChannelPacked(const CapturedTransferPackedMessage &packet,
            int device_id, void *stream) override;

        /** @copydoc IBackend::enqueuePipelineActivationFanoutValidation */
        bool enqueuePipelineActivationFanoutValidation(const PipelineActivationFanoutValidation &binding,
            int device_id, void *stream) override;

        /** @copydoc IBackend::enqueueCapturedTransferChannel */
        bool enqueueCapturedTransferChannel(const CapturedTransferChannelDeviceBinding &binding,
            void *destination, const void *source, int device_id, void *stream) override;

        /** @copydoc IBackend::enqueueBackgroundMappedCopyOnStream */
        bool enqueueBackgroundMappedCopyOnStream(
            void *device_region, void *mapped_host, void *mapped_alias,
            size_t bytes, MappedTransferDirection direction,
            int device_id, void *stream) override;

        /** @copydoc IBackend::copyDeviceVisibleRegionByKernelOnStream */
        bool copyDeviceVisibleRegionByKernelOnStream(
            void *dst,
            const void *src,
            size_t bytes,
            int device_id,
            void *stream) override;
        /** @copydoc IBackend::copyDeviceVisibleRegionsAndPublishByKernelOnStream */
        bool copyDeviceVisibleRegionsAndPublishByKernelOnStream(
            const MappedHostCopySegment *segments,
            size_t segment_count,
            uint64_t *publication_signal,
            uint64_t publication_value,
            int device_id,
            void *stream) override;
        /** @copydoc IBackend::enqueueMappedTransferProgressClaims */
        bool enqueueMappedTransferProgressClaims(
            const MappedTransferProgressCommand *commands,
            MappedTransferProgressClaim *claims,
            size_t slot_capacity,
            int device_id,
            void *stream) override;
        /** @copydoc IBackend::enqueueMappedTransferProgressCopies */
        bool enqueueMappedTransferProgressCopies(
            const MappedTransferProgressClaim *claims,
            MappedTransferProgressCompletion *completions,
            size_t slot_capacity,
            size_t maximum_bytes,
            int device_id,
            void *stream) override;

        // Pinned host memory
        void *allocatePinned(size_t bytes, int device_id) override;
        void freePinned(void *ptr, int device_id) override;

        // ==== Extended operations (not in IBackend) ====

        /**
         * @brief Query pointer attributes to understand address space
         * @param ptr Pointer to query
         * @param is_device_ptr Output: true if ptr is a device pointer
         * @param is_host_ptr Output: true if ptr is a host pointer
         * @param is_managed Output: true if ptr is managed memory
         * @param device_id Output: device ID if device pointer
         * @return true if query succeeded
         */
        bool queryPointerAttributes(const void *ptr, bool &is_device_ptr, bool &is_host_ptr,
                                    bool &is_managed, int &device_id) const;

        /**
         * @brief Copy device-to-device
         * @param dst Destination device pointer
         * @param src Source device pointer
         * @param bytes Number of bytes
         * @param device_id Device to use for the copy
         * @return true on success
         */
        bool deviceToDevice(void *dst, const void *src, size_t bytes, int device_id, void *stream) override;

        /**
         * @brief Register IO memory with HIP using hipHostRegisterIoMemory flag
         *
         * This attempts to register memory-mapped I/O regions
         * with HIP so that kernels can access them directly.
         *
         * @param ptr Host pointer to the IO memory
         * @param size Size of the region in bytes
         * @param device_ptr Output: Device pointer that kernels can use
         * @return true if registration succeeded, false otherwise
         */
        bool registerIoMemory(void *ptr, size_t size, void **device_ptr);

        /**
         * @brief Unregister previously registered IO memory
         * @param ptr The host pointer that was registered
         */
        void unregisterIoMemory(void *ptr);

        /**
         * @brief Get detailed pointer info including device pointer
         *
         * @param ptr Pointer to query
         * @param device_ptr Output: The device-accessible pointer (may be same or different)
         * @param host_ptr Output: The host-accessible pointer
         * @param mem_type Output: Memory type string for debugging
         * @return true if query succeeded
         */
        bool getPointerInfo(const void *ptr, void **device_ptr, void **host_ptr,
                            std::string &mem_type) const;

        /**
         * @brief Lock host memory with HSA API and get GPU-accessible pointer
         *
         * Uses hsa_amd_memory_lock() to pin host memory and get a pointer
         * that GPU agents can use. This is a lower-level API than hipHostRegister
         * and may work for memory regions that hipHostRegister rejects.
         *
         * @param host_ptr Host pointer to lock (can be mmap'd memory)
         * @param size Size of the region in bytes
         * @param agent_ptr Output: GPU-accessible pointer
         * @return true if lock succeeded, false otherwise
         */
        bool hsaMemoryLock(void *host_ptr, size_t size, void **agent_ptr);

        /**
         * @brief Unlock previously locked memory
         * @param host_ptr Host pointer that was locked
         */
        void hsaMemoryUnlock(void *host_ptr);

        /**
         * @brief Map a dmabuf/interop buffer using HSA interop API
         *
         * Uses hsa_amd_interop_map_buffer() to map a dmabuf file descriptor
         * into the GPU address space. This is the most direct path to get
         * kernel-accessible pointers for external memory.
         *
         * @param dmabuf_fd File descriptor of the dmabuf
         * @param size Output: Size of the mapped buffer (filled by API)
         * @param device_ptr Output: GPU-accessible pointer
         * @return true if mapping succeeded, false otherwise
         */
        bool hsaInteropMapBuffer(int dmabuf_fd, size_t *size, void **device_ptr);

        /**
         * @brief Unmap a previously mapped interop buffer
         * @param device_ptr The device pointer that was returned from hsaInteropMapBuffer
         */
        void hsaInteropUnmapBuffer(void *device_ptr);

        /**
         * @brief Import external memory via HIP external memory API
         *
         * Uses hipImportExternalMemory() to import memory from a file descriptor.
         * This is the HIP-level API for external memory interop.
         *
         * @param fd File descriptor of the external memory
         * @param size Size of the external memory region
         * @param device_ptr Output: Device-accessible pointer
         * @return true if import succeeded, false otherwise
         */
        bool importExternalMemory(int fd, size_t size, void **device_ptr);

        /**
         * @brief Get the HSA agent handle for a given device
         *
         * This is needed for low-level HSA operations.
         *
         * @param device_id Device index
         * @param agent Output: HSA agent handle (as uint64_t to avoid header deps)
         * @return true if query succeeded
         */
        bool getHsaAgent(int device_id, uint64_t *agent);

        /**
         * @brief Query recorded allocation ownership for a pointer address
         *
         * Checks whether @p ptr falls inside any active or recently-freed ROCm
         * allocation tracked by ROCmBackend::allocate()/free(). This is useful
         * for diagnosing cross-device pointer usage bugs.
         *
         * @param ptr Pointer address to inspect
         * @param info Output ownership metadata
         * @return true if matching allocation range was found
         */
        static bool queryPointerOwner(const void *ptr, ROCmPointerOwnerInfo &info);

        /**
         * @brief Dump recently tracked allocation events to logs
         * @param max_events Maximum recent events to print
         */
        static void dumpRecentPointerEvents(size_t max_events = 64);

    private:
        int device_count_;

        // Per-device argmax result buffers (lazily allocated)
        // Indices map to device_id. Stores device-side memory for kernel output.
        struct ArgmaxDeviceBuffers
        {
            void *value_ptr = nullptr; // Device pointer for 1 float
            void *index_ptr = nullptr; // Device pointer for 1 int
            int allocated_count = 0;
        };
        std::vector<ArgmaxDeviceBuffers> argmax_buffers_;

        // Per-device top-k result buffers (lazily allocated, resized to max k used)
        struct TopKDeviceBuffers
        {
            void *values_ptr = nullptr;  // Device pointer for k floats
            void *indices_ptr = nullptr; // Device pointer for k ints
            int allocated_k = 0;         // Current allocation size
        };
        std::vector<TopKDeviceBuffers> topk_buffers_;

        // Per-device sampled-token result buffers (lazily allocated)
        struct SampleTokenDeviceBuffers
        {
            void *token_ptr = nullptr; // int on device
        };
        std::vector<SampleTokenDeviceBuffers> sample_token_buffers_;

        /**
         * @brief Persistent per-device sparse-penalty publication storage.
         *
         * Capacity is fixed to the vocabulary on first use. An event orders
         * cross-stream reuse without a host or device synchronization.
         */
        struct PenaltyDeviceBuffers
        {
            void *token_ids_ptr = nullptr;  ///< int[allocated_count] on device.
            void *penalties_ptr = nullptr;  ///< float[allocated_count] on device.
            int allocated_count = 0;
            void *ready_event = nullptr;    ///< Event recorded after the penalty kernel.
            void *producer_stream = nullptr; ///< Stream owning the newest publication.
            bool publication_valid = false;
        };
        std::vector<PenaltyDeviceBuffers> penalty_buffers_;

        /** Serializes publication of HIP runtime-generation identities. */
        mutable std::mutex runtime_generation_mutex_;

        /**
         * Monotonic runtime generation per ROCm ordinal. Generation one is the
         * initial primary-context lifetime; a successful hipDeviceReset
         * publishes the next value.
         */
        std::vector<std::uint64_t> runtime_generations_;
    };

} // namespace llaminar2
