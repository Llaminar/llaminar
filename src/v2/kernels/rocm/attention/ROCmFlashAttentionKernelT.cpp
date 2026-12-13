/**
 * @file ROCmFlashAttentionKernelT.cpp
 * @brief C++ implementation of ROCm Flash Attention kernel methods
 *
 * Implements ITensorAttention interface by delegating to HIP kernels
 * defined in ROCmFlashAttentionKernels.hip. Decode owns one capacity-stable
 * parallel split envelope for ordinary and grouped rows. Deterministic mode
 * uses the same ordered reduction rather than serializing each KV traversal.
 * Native scalar decode retains the cache format even below a wavefront-wide
 * head, so grouped verification shares its query rounding and dot arithmetic.
 *
 * Native targets: gfx906 ordered decode and gfx1100 ordered/WMMA producers.
 * Grouped engine counters describe capture-time submissions, not device replay.
 *
 * @author David Sanftenberg
 * Device-specific launch plans bind immutable admitted CU/LDS limits before
 * capture; hardware identity never depends on a live runtime-generation cache.
 * Decode envelopes borrow that same inventory without a separate ordinal cache.
 */

#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/attention/AttentionHeadMapping.h"
#include "ROCmFlashAttentionKernelT.h"
#include "ROCmFlashAttentionQK.h"
#include "ROCmFlashAttentionLaunchPolicy.h"
#include "../../../backends/IWorkerGPUContext.h"
#include "../../../execution/local_execution/device/DeviceWorkspaceManager.h"
#include "../../../execution/local_execution/device/WorkspaceDescriptor.h"
#include "../../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../../transfer/TransferEngine.h"
#include "../ROCmKernelBase.h"
#include "../../../utils/Logger.h"
#include "../../../utils/ROCmKernelProfiler.h"
#include "../../../utils/DebugEnv.h"
#include "../../../utils/PerfStatsCollector.h"
#include "ROCmVerifierAttentionWmma.h"
#include "../../attention/AttentionDeviceParams.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

// Extern "C" declarations for HIP kernel wrappers
extern "C"
{
    // Flash Attention 2 prefill kernel for MI50
    int hipFlashAttn_prefill_fa2(
        const float *Q, const float *K, const float *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep);

    // Flash Attention 2 prefill with native FP16 KV cache (avoids FP32 conversion)
    int hipFlashAttn_prefill_fa2_fp16(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep);

    /** @brief Device-resident prefill with native BF16 K/V cache storage. */
    int hipFlashAttn_prefill_fa2_bf16(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep);

    // Flash Attention 2 prefill with native Q8_1 KV cache (inline dequant)
    int hipFlashAttn_prefill_fa2_q8_1_hadamard(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim);

    /** @brief Captured two-node context FA2 transaction over FP32 K/V. */
    int hipFlashAttn_prefill_fa2_context_parallel(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep);

    /** @brief Captured two-node context FA2 transaction over FP16 K/V. */
    int hipFlashAttn_prefill_fa2_fp16_context_parallel(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep);

    /** @brief Captured two-node context FA2 transaction over BF16 K/V. */
    int hipFlashAttn_prefill_fa2_bf16_context_parallel(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep);

    /** @brief Captured two-node context FA2 transaction over Q8_1 K/V. */
    int hipFlashAttn_prefill_fa2_q8_1_context_parallel_hadamard(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim);

    // Flash Decoding for single-token decode with split-K parallelism
    int hipFlashAttn_decode_fp32(
        const float *Q, const float *K_cache, const float *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    // Flash Decoding with native FP16 KV cache (avoids FP32 conversion)
    int hipFlashAttn_decode_fp16(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    /** @brief Split-K decode with native BF16 K/V cache storage. */
    int hipFlashAttn_decode_bf16(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    // Flash Decoding with native Q8_1 KV cache (inline dequant)
    int hipFlashAttn_decode_q8_1(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    int hipFlashAttn_decode_fp32_fused(
        const float *Q, const float *K_cache, const float *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep);

    int hipFlashAttn_decode_fp16_fused(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep);

    int hipFlashAttn_decode_bf16_fused(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep);

    int hipFlashAttn_decode_q8_1_fused_hadamard(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim);

    int hipFlashAttn_decode_fp32_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    int hipFlashAttn_decode_fp16_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    /** @brief Grouped shared-cache verifier decode over native BF16 K/V. */
    int hipFlashAttn_decode_bf16_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    int hipFlashAttn_decode_q8_1_grouped_verifier_rows_hadamard(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim);

    int hipFlashAttn_decode_fp32_grouped_request_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    int hipFlashAttn_decode_fp16_grouped_request_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    /** @brief Grouped independent-request decode over native BF16 K/V. */
    int hipFlashAttn_decode_bf16_grouped_request_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep);

    int hipFlashAttn_decode_q8_1_grouped_request_rows_hadamard(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim);

    int hipFlashAttn_prepare_device_params_from_count(
        void *device_params,
        const int *post_append_cached_tokens,
        int seq_len,
        int query_rows,
        int kv_stride,
        const int *active_query_rows_device,
        const int *ring_head_device,
        int ring_capacity,
        void *stream);

    int hipFlashAttn_prepare_device_params_from_geometry(
        void *device_params,
        int kv_len,
        int kv_stride,
        int position_offset,
        int query_rows,
        void *stream);

    int hipFlashAttn_prepare_device_params_from_request_counts(
        void *device_params,
        const int *post_append_cached_tokens,
        int request_count,
        int query_rows,
        int kv_stride,
        void *stream);

    int hipFlashAttn_setDevice(int device_idx);
    // hipFlashAttn_synchronize() removed - caller manages coherence via events

    // GPU-side tensor type conversion (avoids catastrophic CPU D2H → convert → H2D round-trip)
    bool hip_convert_tensor_to_fp32(
        const void *d_src,
        llaminar2::TensorType src_type,
        float *d_dst,
        int count,
        int rows,
        int cols,
        hipStream_t stream);
}

namespace llaminar2
{
    namespace rocm
    {
        /** @copydoc recordVerifierAttentionSubmission */
        void recordVerifierAttentionSubmission(VerifierAttentionEngine engine,
            const VerifierAttentionGeometry &geometry, std::string_view native_isa, int device)
        {
            if (!PerfStatsCollector::isRecordFamilyEnabled(
                    "gpu_graph_inventory", "rocm_verifier_attention_kernel_submissions")) return;
            PerfStatsCollector::addCounter("gpu_graph_inventory", "rocm_verifier_attention_kernel_submissions", 1.0,
                "kernel_submission", "rocm:" + std::to_string(device), {
                    {"engine",verifierAttentionEngineName(engine)}, {"native_isa",std::string(native_isa)},
                    {"query_rows",std::to_string(geometry.rows)}, {"kv_capacity",std::to_string(geometry.kv_capacity)},
                    {"query_heads",std::to_string(geometry.query_heads)}, {"kv_heads",std::to_string(geometry.kv_heads)},
                    {"head_dim",std::to_string(geometry.head_dim)}, {"split_capacity",std::to_string(geometry.split_capacity)},
                    {"head_start",std::to_string(geometry.head_start)}, {"replicated_gqa",std::to_string(geometry.replicated_gqa)},
                    {"kv_format","fp16"}, {"row_layout","shared_kv"}});
        }

        /** @copydoc recordFlashAttentionQKSubmission */
        void recordFlashAttentionQKSubmission(FlashAttentionQKEngine engine,
            const attention::AttentionPrefillCaptureGeometry &geometry,
            const fa2_policy::ROCmFA2TilePlan &tile, std::string_view native_isa, int device)
        {
            if (!PerfStatsCollector::isRecordFamilyEnabled(
                    "gpu_graph_inventory", "rocm_fa2_qk_kernel_submissions")) return;
            PerfStatsCollector::addCounter("gpu_graph_inventory", "rocm_fa2_qk_kernel_submissions", 1.0,
                "kernel_submission", "rocm:" + std::to_string(device), {
                    {"qk_engine",flashAttentionQKEngineName(engine)},
                    {"qk_branch_policy",engine == FlashAttentionQKEngine::ContextAdaptive ? "device_live_prefix" : "unconditional"},
                    {"native_isa",std::string(native_isa)},
                    {"batch_size",std::to_string(geometry.batch_size)},
                    {"query_rows",std::to_string(geometry.query_rows)},
                    {"local_query_heads",std::to_string(geometry.local_query_heads)},
                    {"visible_kv_heads",std::to_string(geometry.visible_kv_heads)},
                    {"head_start",std::to_string(geometry.head_start)},
                    {"replicated_gqa_n_rep",std::to_string(geometry.replicated_gqa_n_rep)},
                    {"head_dim",std::to_string(geometry.head_dim)},
                    {"kv_capacity",std::to_string(geometry.kv_capacity)},
                    {"kv_format",std::to_string(static_cast<int>(geometry.native_kv_format))},
                    {"selected_axis",fa2_policy::rocmFA2PrefillPhysicalModeName(tile.schedule)},
                    {"score_storage",fa2_policy::rocmFA2ScoreStorageName(tile.score_storage)}});
        }

        constexpr int MAX_FLASH_DECODE_SPLITS =
            fa2_policy::kMaximumROCmGQADecodeSplits;
        /*
         * MTP target verification runs `draft_count + 1` continuation rows.
         * Draft depths through fifteen therefore require M=2..16 to remain on
         * the continuation/decode path. Treating any of those rows as prefill
         * changes causal semantics and can make ROCm accept a token CUDA/CPU
         * reject.
         */
        constexpr int MAX_SMALL_DECODE_ROWS =
            attention::kMaxGroupedVerifierAttentionRows;

        fa2_policy::ROCmFA2PhysicalDeviceProperties
        queryROCmFlashAttentionDeviceProperties(int device_idx)
        {
            return fa2_policy::bindROCmFA2Hardware(
                rocmHardwareMetadata().at(device_idx));
        }

        /**
         * @brief Resolve a ROCm prefill graph from immutable capture geometry.
         *
         * Device properties are setup-time facts. Live K/V length is not read
         * here and remains exclusively in the device-owned parameter record
         * consumed by the captured guarded-direct, phase, and reducer kernels.
         * @param batch_size Captured request count.
         * @param query_rows Physical query bucket rows.
         * @param local_query_heads Participant-owned query heads.
         * @param head_dim Immutable head width.
         * @param kv_capacity Stable physical cache row capacity.
         * @param device_idx Exact HIP participant.
         * @param execution_policy Declared query/context ownership.
         * @param kv_format Actual native operands consumed by the kernel.
         * @param visibility Setup-owned masking/window facts.
         * @return The exact immutable tile, score ownership and workspace plan.
         */
        static fa2_policy::ROCmFA2PrefillParallelPlan
        resolvePrefillPlanForDevice(
            int batch_size,
            int query_rows,
            int local_query_heads,
            int head_dim,
            int kv_capacity,
            int device_idx,
            const attention::AttentionExecutionPolicy &execution_policy,
            TensorType kv_format = TensorType::FP32,
            fa2_policy::ROCmFA2VisibilityPolicy visibility =
                fa2_policy::ROCmFA2VisibilityPolicy::General)
        {
            const fa2_policy::ROCmFA2PhysicalDeviceProperties properties =
                queryROCmFlashAttentionDeviceProperties(device_idx);

            return fa2_policy::selectROCmFA2PrefillParallelPlan({
                .batch_size = batch_size,
                .query_rows = query_rows,
                .local_query_heads = local_query_heads,
                .head_dim = head_dim,
                .kv_capacity = kv_capacity,
                .compute_unit_count = properties.compute_unit_count,
                .lds_capacity_bytes = properties.lds_capacity_bytes,
                .requested_axis =
                    execution_policy.prefill_parallel_axis,
                .kv_format = kv_format,
                .visibility = visibility,
            });
        }

        /**
         * @brief Publish one successfully submitted ROCm FA2 capture plan.
         *
         * This inventory update runs only while a graph is constructed. Replay
         * never returns through this host method, so PerfStats introduces no
         * token-path synchronization or host-owned execution state.
         */
        static void recordFA2ParallelPlanSelection(
            const fa2_policy::ROCmFA2PrefillParallelPlan &plan,
            const attention::AttentionExecutionPolicy &execution_policy,
            int batch_size,
            int query_rows,
            int local_query_heads,
            int head_dim,
            int kv_capacity,
            int device_idx,
            const char *kv_storage)
        {
            if (!PerfStatsCollector::isDomainEnabled("gpu_graph_inventory"))
                return;

            PerfStatsCollector::addCounter(
                "gpu_graph_inventory",
                "rocm_fa2_parallel_plan_selections",
                1.0,
                "capture_setup",
                "rocm:" + std::to_string(device_idx),
                {
                    {"requested_axis",
                     attention::attentionPrefillParallelAxisName(
                         execution_policy.prefill_parallel_axis)},
                    {"selected_axis",
                     fa2_policy::rocmFA2PrefillPhysicalModeName(plan.mode)},
                    {"batch_size", std::to_string(batch_size)},
                    {"query_rows", std::to_string(query_rows)},
                    {"local_query_heads", std::to_string(local_query_heads)},
                    {"head_dim", std::to_string(head_dim)},
                    {"kv_capacity", std::to_string(kv_capacity)},
                    {"tile_q", std::to_string(plan.tile.query_rows)},
                    {"tile_kv", std::to_string(plan.tile.kv_rows)},
                    {"score_storage", fa2_policy::rocmFA2ScoreStorageName(plan.tile.score_storage)},
                    {"tile_lds_bytes", std::to_string(plan.tile.lds_bytes)},
                    {"query_grid_blocks",
                     std::to_string(plan.query_grid_blocks)},
                    {"context_partitions",
                     std::to_string(plan.max_context_partitions)},
                    {"context_partition_slots",
                     std::to_string(plan.context_partition_slots)},
                    {"context_phase_block_slots",
                     std::to_string(plan.context_phase_block_slots)},
                    {"device_direct_partition_limit",
                     std::to_string(plan.device_direct_partition_limit)},
                    {"reducer_dimension_wavefronts",
                     std::to_string(plan.reducer_dimension_wavefronts)},
                    {"reducer_block_slots",
                     std::to_string(plan.reducer_block_slots)},
                    {"kv_storage", kv_storage ? kv_storage : "unknown"},
                });
        }

        /**
         * @brief Select a graph-stable physical split envelope.
         *
         * Production callers pass the KV cache capacity, query-head count, and
         * device ordinal. The captured grid therefore remains invariant while
         * the HIP kernel activates the appropriate split and wavefront prefix
         * from device-resident sequence metadata.
         * Determinism does not alter this envelope: both row modes already
         * share a fixed split partition and an ascending-partition reducer.
         *
         * gfx906 can retain seven 36-VGPR wavefronts per SIMD for the native
         * FP16 decode kernel. One 256-thread workgroup contributes one
         * wavefront to each of the CU's four SIMDs, so seven resident
         * workgroups per CU are available before VGPR pressure becomes the
         * limiter. The physical envelope is rounded upward to a power of two
         * so the device policy can select 1/2/4/8/16/32 active split planes
         * without recapturing the graph.
         * @param kv_capacity Positive admitted physical KV row capacity.
         * @param n_heads Positive participant-local query-head count.
         * @param device_idx Exact ordinal in the immutable admitted inventory.
         * @return The unchanged power-of-two envelope for these CU/shape inputs.
         * @throws std::invalid_argument On invalid geometry or unsupported CTA limits.
         * @throws std::out_of_range If the ordinal is absent from the admitted inventory.
         * @throws std::logic_error If physical hardware has not been admitted.
         */
        static int selectFlashDecodeSplitEnvelope(
            int kv_capacity,
            int n_heads,
            int device_idx)
        {
            if (kv_capacity <= 0 || n_heads <= 0 || device_idx < 0)
            {
                throw std::invalid_argument(
                    "[ROCmFlashAttentionKernelT] Stable decode envelope "
                    "requires positive KV capacity/query-head count and an "
                    "explicit device ordinal");
            }

            // The same admitted binding serves prefill and decode. Authenticate
            // even a one-split request before any topology can be published;
            // physical CU facts never acquire a second cache or a driver query.
            const int num_cus =
                queryROCmFlashAttentionDeviceProperties(device_idx).compute_unit_count;
            return fa2_policy::selectROCmLegacyFlashDecodeSplitEnvelope(
                num_cus, kv_capacity, n_heads);
        }

        static int selectFlashDecodeSplitEnvelopeForGQA(
            int kv_capacity,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            int device_idx,
            int head_start = 0,
            int gqa_n_rep = 0)
        {
            if (kv_capacity <= 0 || n_heads <= 0 || n_kv_heads <= 0 || device_idx < 0)
            {
                throw std::invalid_argument(
                    "[ROCmFlashAttentionKernelT] Stable GQA decode envelope "
                    "requires positive KV capacity/head counts and an explicit device ordinal");
            }
            const int num_cus =
                queryROCmFlashAttentionDeviceProperties(device_idx).compute_unit_count;
            return fa2_policy::selectROCmFlashDecodeSplitEnvelopeForGQA(
                num_cus,
                kv_capacity,
                n_heads,
                n_kv_heads,
                head_dim,
                head_start,
                gqa_n_rep);
        }

        // =====================================================================
        // FP32 Specialization Implementation
        // =====================================================================

        ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::ROCmFlashAttentionKernelT(int device_idx)
            : device_idx_(device_idx), stream_(nullptr),
              partial_output_buf_(nullptr), partial_m_buf_(nullptr), partial_l_buf_(nullptr),
              workspace_size_(0), max_splits_(0), workspace_(nullptr), device_ctx_(nullptr),
              small_decode_rows_(0)
        {
            if (device_idx < 0)
            {
                throw std::runtime_error(
                    "[ROCmFlashAttentionKernelT<FP32>] Invalid device_idx=" + std::to_string(device_idx) +
                    " — caller must pass explicit device ordinal");
            }
            LOG_DEBUG("[ROCmFlashAttentionKernelT<FP32>] Created for device " << device_idx);
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::ROCmFlashAttentionKernelT(
            IWorkerGPUContext *ctx)
            : stream_(nullptr),
              partial_output_buf_(nullptr), partial_m_buf_(nullptr), partial_l_buf_(nullptr),
              workspace_size_(0), max_splits_(0), workspace_(nullptr), device_ctx_(nullptr),
              small_decode_rows_(0)
        {
            if (!ctx)
            {
                throw std::runtime_error(
                    "[ROCmFlashAttentionKernelT<FP32>] Device context is null");
            }

            if (!ctx->isInitialized())
            {
                throw std::runtime_error(
                    "[ROCmFlashAttentionKernelT<FP32>] Device context is not initialized");
            }

            setDeviceContext(ctx);
            device_idx_ = ctx->deviceOrdinal();

            LOG_DEBUG("[ROCmFlashAttentionKernelT<FP32>] Created for device " << device_idx_
                                                                              << "; awaiting explicit execution stream");
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::~ROCmFlashAttentionKernelT()
        {
            freeWorkspace();
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::ROCmFlashAttentionKernelT(
            ROCmFlashAttentionKernelT &&other) noexcept
            : device_idx_(other.device_idx_), stream_(other.stream_),
              partial_output_buf_(other.partial_output_buf_),
              partial_m_buf_(other.partial_m_buf_),
              partial_l_buf_(other.partial_l_buf_),
              workspace_size_(other.workspace_size_),
              max_splits_(other.max_splits_),
              workspace_(other.workspace_),
              device_ctx_(other.device_ctx_),
              small_decode_rows_(other.small_decode_rows_),
              dynamic_attn_kv_len_(other.dynamic_attn_kv_len_),
              dynamic_attn_kv_stride_(other.dynamic_attn_kv_stride_),
              dynamic_attn_position_offset_(other.dynamic_attn_position_offset_),
              dynamic_attn_query_rows_(other.dynamic_attn_query_rows_),
              dynamic_attn_param_rows_(other.dynamic_attn_param_rows_),
              dynamic_attn_device_valid_(other.dynamic_attn_device_valid_),
              dynamic_attn_device_derived_(other.dynamic_attn_device_derived_),
              deferred_direct_count_valid_(other.deferred_direct_count_valid_),
              deferred_post_append_cached_tokens_(other.deferred_post_append_cached_tokens_),
              deferred_ring_head_(other.deferred_ring_head_),
              deferred_ring_capacity_(other.deferred_ring_capacity_),
              deferred_kv_stride_(other.deferred_kv_stride_),
              split_done_counters_initialized_workspace_id_(other.split_done_counters_initialized_workspace_id_),
              split_done_counters_initialized_ptr_(other.split_done_counters_initialized_ptr_),
              split_done_counters_initialized_bytes_(other.split_done_counters_initialized_bytes_)
        {
            other.stream_ = nullptr;
            other.partial_output_buf_ = nullptr;
            other.partial_m_buf_ = nullptr;
            other.partial_l_buf_ = nullptr;
            other.workspace_size_ = 0;
            other.max_splits_ = 0;
            other.workspace_ = nullptr;
            other.device_ctx_ = nullptr;
            other.small_decode_rows_ = 0;
            other.dynamic_attn_device_valid_ = false;
            other.dynamic_attn_device_derived_ = false;
            other.clearDeferredDirectCount();
            other.split_done_counters_initialized_workspace_id_ = 0;
            other.split_done_counters_initialized_ptr_ = nullptr;
            other.split_done_counters_initialized_bytes_ = 0;
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::FP32> &
        ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::operator=(
            ROCmFlashAttentionKernelT &&other) noexcept
        {
            if (this != &other)
            {
                freeWorkspace();
                device_idx_ = other.device_idx_;
                stream_ = other.stream_;
                partial_output_buf_ = other.partial_output_buf_;
                partial_m_buf_ = other.partial_m_buf_;
                partial_l_buf_ = other.partial_l_buf_;
                workspace_size_ = other.workspace_size_;
                max_splits_ = other.max_splits_;
                workspace_ = other.workspace_;
                device_ctx_ = other.device_ctx_;
                small_decode_rows_ = other.small_decode_rows_;
                dynamic_attn_kv_len_ = other.dynamic_attn_kv_len_;
                dynamic_attn_kv_stride_ = other.dynamic_attn_kv_stride_;
                dynamic_attn_position_offset_ = other.dynamic_attn_position_offset_;
                dynamic_attn_query_rows_ = other.dynamic_attn_query_rows_;
                dynamic_attn_param_rows_ = other.dynamic_attn_param_rows_;
                dynamic_attn_device_valid_ = other.dynamic_attn_device_valid_;
                dynamic_attn_device_derived_ = other.dynamic_attn_device_derived_;
                deferred_direct_count_valid_ = other.deferred_direct_count_valid_;
                deferred_post_append_cached_tokens_ = other.deferred_post_append_cached_tokens_;
                deferred_ring_head_ = other.deferred_ring_head_;
                deferred_ring_capacity_ = other.deferred_ring_capacity_;
                deferred_kv_stride_ = other.deferred_kv_stride_;
                split_done_counters_initialized_workspace_id_ = other.split_done_counters_initialized_workspace_id_;
                split_done_counters_initialized_ptr_ = other.split_done_counters_initialized_ptr_;
                split_done_counters_initialized_bytes_ = other.split_done_counters_initialized_bytes_;

                other.stream_ = nullptr;
                other.partial_output_buf_ = nullptr;
                other.partial_m_buf_ = nullptr;
                other.partial_l_buf_ = nullptr;
                other.workspace_size_ = 0;
                other.max_splits_ = 0;
                other.workspace_ = nullptr;
                other.device_ctx_ = nullptr;
                other.small_decode_rows_ = 0;
                other.dynamic_attn_device_valid_ = false;
                other.dynamic_attn_device_derived_ = false;
                other.clearDeferredDirectCount();
                other.split_done_counters_initialized_workspace_id_ = 0;
                other.split_done_counters_initialized_ptr_ = nullptr;
                other.split_done_counters_initialized_bytes_ = 0;
            }
            return *this;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::bindGPUStream(
            ExplicitGPUStream stream)
        {
            if (stream_ != stream.get())
            {
                dynamic_attn_device_valid_ = false;
                clearDeferredDirectCount();
            }
            stream_ = stream.get();
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::prepareSplitDoneCounters(
            void *stream)
        {
            if (!stream || !workspace_)
                return true;
            void *buf = workspace_->getBuffer(AttentionWorkspaceBuffers::SPLIT_DONE_COUNTERS);
            const size_t bytes = workspace_->getBufferSize(AttentionWorkspaceBuffers::SPLIT_DONE_COUNTERS);
            if (!buf || bytes == 0)
                return true;
            const uint64_t workspace_id = workspace_->id();
            if (split_done_counters_initialized_workspace_id_ == workspace_id &&
                split_done_counters_initialized_ptr_ == buf &&
                split_done_counters_initialized_bytes_ >= bytes)
            {
                return true;
            }
            if (isGraphCaptureActive())
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Split-done counters must be zero-initialized before HIP graph capture");
                return false;
            }
            hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
            const hipError_t cap_err =
                hipStreamIsCapturing(static_cast<hipStream_t>(stream), &cap_status);
            if (cap_err != hipSuccess)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] hipStreamIsCapturing failed before split-done counter init: "
                          << hipGetErrorString(cap_err));
                return false;
            }
            if (cap_status != hipStreamCaptureStatusNone)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Split-done counters must be zero-initialized before HIP graph capture");
                return false;
            }
            auto lease = workspace_->retainBuffer(
                AttentionWorkspaceBuffers::SPLIT_DONE_COUNTERS, 0, bytes);
            if (!lease || !lease->data())
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Failed to retain split-done counter workspace buffer");
                return false;
            }
            TransferEngine::instance().initializeWorkspaceMetadata(
                *lease, std::vector<std::byte>(bytes, std::byte{0}), stream);
            split_done_counters_initialized_workspace_id_ = workspace_id;
            split_done_counters_initialized_ptr_ = buf;
            split_done_counters_initialized_bytes_ = bytes;
            return true;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::flushDeferredDirectCountParamsIfNeeded()
        {
            if (!deferred_direct_count_valid_)
                return true;
            if (!workspace_ || !stream_)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Cannot materialize deferred attention params without bound workspace and stream");
                return false;
            }
            void *d_buf = workspace_->getBuffer(AttentionWorkspaceBuffers::DEVICE_PARAMS);
            if (!d_buf)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Missing workspace buffer "
                          << AttentionWorkspaceBuffers::DEVICE_PARAMS);
                return false;
            }
            const int rc = hipFlashAttn_prepare_device_params_from_count(
                d_buf,
                deferred_post_append_cached_tokens_,
                /*seq_len=*/1,
                /*query_rows=*/1,
                deferred_kv_stride_,
                /*active_query_rows_device=*/nullptr,
                deferred_ring_head_,
                deferred_ring_capacity_,
                stream_);
            clearDeferredDirectCount();
            if (rc != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Failed to materialize deferred attention params");
                dynamic_attn_device_valid_ = false;
                dynamic_attn_device_derived_ = false;
                return false;
            }
            return true;
        }

        unsigned *ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::resolveFusedSplitDoneCounters(
            int batch_size, int n_heads, bool &fatal_error)
        {
            fatal_error = false;
            if (!workspace_ || !stream_ || batch_size <= 0 || n_heads <= 0)
                return nullptr;
            void *buf = workspace_->getBuffer(AttentionWorkspaceBuffers::SPLIT_DONE_COUNTERS);
            const size_t avail = workspace_->getBufferSize(AttentionWorkspaceBuffers::SPLIT_DONE_COUNTERS);
            const size_t need =
                static_cast<size_t>(batch_size) * static_cast<size_t>(n_heads) * sizeof(unsigned);
            if (!buf || avail < need)
                return nullptr;
            const uint64_t workspace_id = workspace_->id();
            if (split_done_counters_initialized_workspace_id_ != workspace_id ||
                split_done_counters_initialized_ptr_ != buf ||
                split_done_counters_initialized_bytes_ < need)
            {
                if (isGraphCaptureActive())
                {
                    return nullptr;
                }
                hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
                const hipError_t cap_err =
                    hipStreamIsCapturing(static_cast<hipStream_t>(stream_), &cap_status);
                if (cap_err != hipSuccess)
                {
                    fatal_error = true;
                    return nullptr;
                }
                if (cap_status != hipStreamCaptureStatusNone)
                {
                    // Legacy direct-capture tests that skip prepareGraphLaunch()
                    // use the 2-launch reduce rather than touching uninitialized memory.
                    return nullptr;
                }
                if (!prepareSplitDoneCounters(stream_))
                {
                    fatal_error = true;
                    return nullptr;
                }
            }
            return static_cast<unsigned *>(buf);
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::writeDynamicAttnParams(
            int kv_len,
            int kv_stride,
            int position_offset,
            int query_rows,
            void *stream)
        {
            if (!stream)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Cannot write attention params on a null/default HIP stream");
                dynamic_attn_device_valid_ = false;
                return false;
            }
            if (!workspace_)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Cannot write attention params without a bound workspace");
                dynamic_attn_device_valid_ = false;
                return false;
            }

            void *d_buf = workspace_->getBuffer(AttentionWorkspaceBuffers::DEVICE_PARAMS);
            const size_t required_bytes =
                sizeof(attention::AttentionDeviceParams) *
                static_cast<size_t>(query_rows);
            if (!d_buf ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::DEVICE_PARAMS) <
                    required_bytes)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Missing workspace buffer "
                          << AttentionWorkspaceBuffers::DEVICE_PARAMS
                          << " for " << query_rows << " attention param row(s)");
                dynamic_attn_device_valid_ = false;
                return false;
            }

            if (hipFlashAttn_prepare_device_params_from_geometry(
                    d_buf,
                    kv_len,
                    kv_stride,
                    position_offset,
                    query_rows,
                    stream) != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Device attention-param writer failed"
                          << " kv_len=" << kv_len
                          << " kv_stride=" << kv_stride
                          << " position_offset=" << position_offset
                          << " query_rows=" << query_rows);
                dynamic_attn_device_valid_ = false;
                return false;
            }

            dynamic_attn_device_valid_ = true;
            clearDeferredDirectCount();
            if (!isGraphCaptureActive())
            {
                hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
                if (hipStreamIsCapturing(static_cast<hipStream_t>(stream), &cap_status) == hipSuccess &&
                    cap_status == hipStreamCaptureStatusNone)
                {
                    (void)prepareSplitDoneCounters(stream);
                }
            }
            return true;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::dynamicAttnParamsReady(
            int kv_len, int position_offset, int query_rows) const
        {
            const int sanitized_query_rows =
                (query_rows > 1 && query_rows <= MAX_SMALL_DECODE_ROWS) ? query_rows : 1;
            const int param_rows = std::max(1, sanitized_query_rows);
            return dynamic_attn_device_valid_ &&
                   dynamic_attn_kv_len_ == kv_len &&
                   dynamic_attn_position_offset_ == position_offset &&
                   dynamic_attn_query_rows_ == sanitized_query_rows &&
                   dynamic_attn_param_rows_ == param_rows;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::allocateWorkspace(
            int n_heads, int head_dim, int num_splits)
        {
            // Workspace is now REQUIRED - no legacy allocation path
            if (!validateROCmWorkspaceBinding(workspace_, device_idx_, "ROCmFlashAttentionKernelT<FP32>"))
            {
                partial_output_buf_ = nullptr;
                partial_m_buf_ = nullptr;
                partial_l_buf_ = nullptr;
                return;
            }

            // Use pre-allocated buffers from workspace manager
            partial_output_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_OUTPUT);
            partial_m_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_M);
            partial_l_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_L);
            max_splits_ = num_splits;

            const size_t required_partial_output =
                static_cast<size_t>(std::max(1, n_heads)) *
                static_cast<size_t>(std::max(1, num_splits)) *
                static_cast<size_t>(std::max(1, head_dim)) * sizeof(float);
            const size_t required_partial_meta =
                static_cast<size_t>(std::max(1, n_heads)) *
                static_cast<size_t>(std::max(1, num_splits)) * sizeof(float);
            if (workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_OUTPUT) < required_partial_output ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_M) < required_partial_meta ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_L) < required_partial_meta)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Bound attention workspace is too small: "
                          << "required partial_output=" << required_partial_output
                          << " partial_m/l=" << required_partial_meta
                          << " bytes for n_heads=" << n_heads
                          << " head_dim=" << head_dim
                          << " num_splits=" << num_splits
                          << "; available partial_output="
                          << workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_OUTPUT)
                          << " partial_m="
                          << workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_M)
                          << " partial_l="
                          << workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_L));
                partial_output_buf_ = nullptr;
                partial_m_buf_ = nullptr;
                partial_l_buf_ = nullptr;
                return;
            }

            LOG_TRACE("[ROCmFlashAttentionKernelT<FP32>] Using managed workspace buffers");
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::freeWorkspace()
        {
            // Workspace buffers are managed externally, just clear pointers
            partial_output_buf_ = nullptr;
            partial_m_buf_ = nullptr;
            partial_l_buf_ = nullptr;
            workspace_size_ = 0;
            max_splits_ = 0;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::compute(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size,
            TensorBase *workspace_scores,
            TensorBase *workspace_buffer,
            TensorBase *workspace_context,
            TensorBase *workspace_mask,
            bool use_bf16,
            const IMPIContext *mpi_ctx,
            int device_idx)
        {
            (void)workspace_scores;
            (void)workspace_buffer;
            (void)workspace_context;
            (void)use_bf16;
            (void)mpi_ctx;

            int dev = (device_idx >= 0) ? device_idx : device_idx_;

            const float *mask_ptr = nullptr;
            if (workspace_mask)
            {
                mask_ptr = static_cast<const float *>(workspace_mask->gpu_data_ptr());
            }
            return apply_typed(Q, K, V, output,
                               1, seq_len, seq_len, // batch=1, kv_len=seq_len
                               n_heads, n_kv_heads, head_dim,
                               causal, window_size, 0, dev, nullptr, mask_ptr);
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::compute_batch(
            const float *Q, const float *K, const float *V, float *output,
            int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size,
            TensorBase *workspace_scores,
            TensorBase *workspace_buffer,
            TensorBase *workspace_context,
            TensorBase *workspace_mask,
            bool use_bf16,
            const IMPIContext *mpi_ctx,
            int device_idx)
        {
            (void)workspace_scores;
            (void)workspace_buffer;
            (void)workspace_context;
            (void)use_bf16;
            (void)mpi_ctx;

            int dev = (device_idx >= 0) ? device_idx : device_idx_;
            const float *mask_ptr = nullptr;
            if (workspace_mask)
            {
                mask_ptr = static_cast<const float *>(workspace_mask->gpu_data_ptr());
            }
            return apply_typed(Q, K, V, output,
                               batch_size, seq_len, seq_len,
                               n_heads, n_kv_heads, head_dim,
                               causal, window_size, 0, dev, nullptr, mask_ptr);
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::compute_decode(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int position_offset, int device_idx)
        {
            int dev = (device_idx >= 0) ? device_idx : device_idx_;
            return apply_typed(Q, K, V, output,
                               1, seq_len, kv_len,
                               n_heads, n_kv_heads, head_dim,
                               causal, -1, position_offset, dev, nullptr, nullptr);
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::apply_typed(
            const float *Q, const float *K, const float *V, float *output,
            int batch_size, int seq_len, int kv_len,
            int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset,
            int device_idx,
            const attention::AttentionDeviceParams *device_params,
            const float *mask,
            int head_start,
            int gqa_n_rep)
        {

            if (!Q || !K || !V || !output)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Null pointer input");
                return false;
            }

            if (seq_len <= 0 || kv_len <= 0 || n_heads <= 0 || head_dim <= 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Invalid dimensions: "
                          << "seq_len=" << seq_len << " kv_len=" << kv_len
                          << " n_heads=" << n_heads << " head_dim=" << head_dim);
                return false;
            }

            // Replicated KV uses the original global Q origin/ratio. Local
            // divisibility is required only for independently sharded KV.
            if (!attention::isValidHeadMapping({n_heads,n_kv_heads,head_start,gqa_n_rep}))
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] invalid local or replicated GQA head mapping");
                return false;
            }

            // Head dim validation for MI50
            if (head_dim > 256)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] head_dim=" << head_dim
                                                                        << " exceeds MI50 kernel limit (256)");
                return false;
            }

            // Set device (skip during stream capture — device was set before capture began)
            {
                hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
                if (stream_)
                    (void)hipStreamIsCapturing(static_cast<hipStream_t>(stream_), &cap_status);
                if (cap_status != hipStreamCaptureStatusActive)
                {
                    if (hipFlashAttn_setDevice(device_idx) != 0)
                    {
                        LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Failed to set device " << device_idx);
                        return false;
                    }
                }
            }

            int result;

            // Choose algorithm based on seq_len. Split-K flash decode remains
            // the default decode path; LLAMINAR_ROCM_FA_DECODE_VIA_PREFILL is
            // an explicit diagnostic/reference mode only.
            const bool decode_via_prefill = debugEnv().rocm.fa_decode_via_prefill;
            if (seq_len == 1 && !decode_via_prefill)
            {
                // Flash Decoding for single-token decode
                const int launch_kv_capacity =
                    dynamic_attn_kv_stride_ > 0 ? dynamic_attn_kv_stride_ : kv_len;
                const int num_splits =
                    selectFlashDecodeSplitEnvelopeForGQA(
                        launch_kv_capacity,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        device_idx,
                        head_start,
                        gqa_n_rep);

                allocateWorkspace(n_heads, head_dim, num_splits);

                if (!partial_output_buf_ || !partial_m_buf_ || !partial_l_buf_)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Workspace allocation failed");
                    return false;
                }

                LOG_DEBUG("[ROCmFlashAttentionKernelT<FP32>] Using Flash Decoding: kv_len=" << kv_len
                                                                                            << " num_splits=" << num_splits);

                {
                    ROCM_KERNEL_PROFILE_SCOPE_STREAM(ROCmKernelType::FLASH_ATTN_DECODE, static_cast<hipStream_t>(stream_));
                    bool counter_fatal = false;
                    unsigned *split_done_counters =
                        resolveFusedSplitDoneCounters(batch_size, n_heads, counter_fatal);
                    if (counter_fatal)
                        return false;
                    const bool use_direct = deferred_direct_count_valid_;
                    result = hipFlashAttn_decode_fp32_fused(
                        Q, K, V, output,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        batch_size, kv_len,
                        n_heads, n_kv_heads, head_dim,
                        num_splits,
                        use_direct ? nullptr : device_params,
                        use_direct ? deferred_post_append_cached_tokens_ : nullptr,
                        use_direct ? deferred_ring_head_ : nullptr,
                        use_direct ? deferred_ring_capacity_ : 0,
                        use_direct ? deferred_kv_stride_ : 0,
                        split_done_counters,
                        stream_,
                        head_start, gqa_n_rep);
                    if (use_direct)
                    {
                        clearDeferredDirectCount();
                        dynamic_attn_device_valid_ = false;
                        dynamic_attn_device_derived_ = false;
                    }
                }
            }
            else
            {
                if (!flushDeferredDirectCountParamsIfNeeded())
                    return false;
                // Flash Attention 2 for prefill. When explicitly requested via
                // LLAMINAR_ROCM_FA_DECODE_VIA_PREFILL=1, this branch is also a
                // diagnostic/reference path for single-token decode.
                LOG_DEBUG("[ROCmFlashAttentionKernelT<FP32>] Using Flash Attention 2 (MI50): "
                          << "batch=" << batch_size << " seq_len=" << seq_len << " kv_len=" << kv_len);

                {
                    ROCM_KERNEL_PROFILE_SCOPE_STREAM(ROCmKernelType::FLASH_ATTN_PREFILL, static_cast<hipStream_t>(stream_));
                    result = hipFlashAttn_prefill_fa2(
                        Q, K, V, output,
                        batch_size, seq_len, kv_len,
                        n_heads, n_kv_heads, head_dim,
                        causal, window_size, position_offset,
                        device_params, mask,
                        stream_,
                        head_start, gqa_n_rep);
                }
            }

            if (result != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Kernel execution failed with code " << result);
                return false;
            }

            // Removed hipFlashAttn_synchronize() - caller manages coherence via events
            return true;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::setDynamicAttnParams(
            int kv_len, int position_offset)
        {
            setDynamicAttnParams(kv_len, position_offset, 1);
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::setDynamicAttnParams(
            int kv_len, int position_offset, int query_rows)
        {
            const int sanitized_query_rows =
                (query_rows > 1 && query_rows <= MAX_SMALL_DECODE_ROWS) ? query_rows : 1;
            small_decode_rows_ = (sanitized_query_rows > 1) ? sanitized_query_rows : 0;
            const int param_rows = std::max(1, sanitized_query_rows);
            /*
             * Live sequence state may select a smaller active prefix, but it
             * must not shrink the cache-capacity envelope already bound to a
             * graph.  Only resetDynamicState() starts a new capacity lifetime.
             */
            const int resolved_kv_stride = std::max(
                kv_len,
                dynamic_attn_kv_stride_ > 0
                    ? dynamic_attn_kv_stride_
                    : kv_len);
            const bool same_params =
                !dynamic_attn_device_derived_ &&
                dynamic_attn_device_valid_ &&
                dynamic_attn_kv_len_ == kv_len &&
                dynamic_attn_kv_stride_ == resolved_kv_stride &&
                dynamic_attn_position_offset_ == position_offset &&
                dynamic_attn_query_rows_ == sanitized_query_rows &&
                dynamic_attn_param_rows_ == param_rows;

            if (same_params)
                return;

            dynamic_attn_kv_len_ = kv_len;
            dynamic_attn_kv_stride_ = resolved_kv_stride;
            dynamic_attn_position_offset_ = position_offset;
            dynamic_attn_query_rows_ = sanitized_query_rows;
            dynamic_attn_param_rows_ = param_rows;
            dynamic_attn_device_valid_ = false;
            dynamic_attn_device_derived_ = false;

            if (!stream_ || !workspace_)
                return;

            (void)writeDynamicAttnParams(
                kv_len,
                resolved_kv_stride,
                position_offset,
                sanitized_query_rows,
                stream_);
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::prepareDynamicAttnParams(
            int kv_len,
            int position_offset,
            int query_rows,
            void *stream,
            int kv_stride)
        {
            if (!stream)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] prepareDynamicAttnParams requires an explicit non-null HIP stream");
                dynamic_attn_device_valid_ = false;
                return false;
            }
            setGPUStream(stream);
            const int resolved_kv_stride =
                std::max(kv_len, kv_stride > 0 ? kv_stride : kv_len);
            const int sanitized_query_rows =
                (query_rows > 1 && query_rows <= MAX_SMALL_DECODE_ROWS)
                    ? query_rows
                    : 1;
            const int param_rows = std::max(1, sanitized_query_rows);
            const bool same_params =
                !dynamic_attn_device_derived_ &&
                dynamic_attn_device_valid_ &&
                dynamic_attn_kv_len_ == kv_len &&
                dynamic_attn_kv_stride_ == resolved_kv_stride &&
                dynamic_attn_position_offset_ == position_offset &&
                dynamic_attn_query_rows_ == sanitized_query_rows &&
                dynamic_attn_param_rows_ == param_rows;
            if (!same_params)
            {
                small_decode_rows_ =
                    sanitized_query_rows > 1 ? sanitized_query_rows : 0;
                dynamic_attn_kv_len_ = kv_len;
                dynamic_attn_kv_stride_ = resolved_kv_stride;
                dynamic_attn_position_offset_ = position_offset;
                dynamic_attn_query_rows_ = sanitized_query_rows;
                dynamic_attn_param_rows_ = param_rows;
                dynamic_attn_device_valid_ = false;
                dynamic_attn_device_derived_ = false;
                if (!writeDynamicAttnParams(
                        kv_len,
                        resolved_kv_stride,
                        position_offset,
                        sanitized_query_rows,
                        stream))
                {
                    return false;
                }
            }
            const bool ready =
                dynamicAttnParamsReady(kv_len, position_offset, query_rows) &&
                dynamic_attn_kv_stride_ == resolved_kv_stride;
            if (!ready)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Dynamic attention params not ready after prepare"
                          << " requested(kv_len=" << kv_len
                          << ", kv_stride=" << resolved_kv_stride
                          << ", pos=" << position_offset
                          << ", rows=" << sanitized_query_rows << ")"
                          << " actual(kv_len=" << dynamic_attn_kv_len_
                          << ", kv_stride=" << dynamic_attn_kv_stride_
                          << ", pos=" << dynamic_attn_position_offset_
                          << ", rows=" << dynamic_attn_query_rows_
                          << ", param_rows=" << dynamic_attn_param_rows_
                          << ") device_valid=" << dynamic_attn_device_valid_
                          << " workspace=" << (workspace_ != nullptr)
                          << " stream=" << stream_);
            }
            return ready;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::prepareDynamicAttnParamsFromDeviceSequenceState(
            const int *post_append_cached_tokens_device,
            int seq_len,
            int query_rows,
            void *stream,
            int kv_stride,
            const int *active_query_rows_device,
            const attention::AttentionPrefillCaptureGeometry &prefill_capture,
            const int *device_ring_head,
            int ring_capacity)
        {
            return prepareDynamicAttnParamsFromDeviceSequenceState(
                post_append_cached_tokens_device,
                seq_len,
                query_rows,
                stream,
                kv_stride,
                active_query_rows_device,
                prefill_capture,
                device_ring_head,
                ring_capacity,
                /*allow_deferred_direct_count=*/false);
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::prepareDynamicAttnParamsFromDeviceSequenceState(
            const int *post_append_cached_tokens_device,
            int seq_len,
            int query_rows,
            void *stream,
            int kv_stride,
            const int *active_query_rows_device,
            const attention::AttentionPrefillCaptureGeometry &prefill_capture,
            const int *device_ring_head,
            int ring_capacity,
            bool allow_deferred_direct_count)
        {
            clearDeferredDirectCount();
            const int sanitized_query_rows =
                (query_rows > 1 && query_rows <= MAX_SMALL_DECODE_ROWS) ? query_rows : 1;
            if (!post_append_cached_tokens_device || seq_len <= 0 ||
                kv_stride <= 0 || !stream ||
                ((device_ring_head == nullptr) != (ring_capacity == 0)) ||
                (ring_capacity > 0 && ring_capacity != kv_stride))
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Device-derived attention params require count pointer, coherent ring geometry, positive seq_len/cache capacity, and explicit stream");
                dynamic_attn_device_valid_ = false;
                dynamic_attn_device_derived_ = false;
                return false;
            }
            if (!workspace_)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Device-derived attention params require a bound workspace");
                dynamic_attn_device_valid_ = false;
                dynamic_attn_device_derived_ = false;
                return false;
            }
            if (!prefill_capture.empty() && !prefill_capture.valid())
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Partially specified prefill capture geometry cannot publish device attention params");
                dynamic_attn_device_valid_ = false;
                dynamic_attn_device_derived_ = false;
                return false;
            }
            if (prefill_capture.valid())
            {
                if (prefill_capture.kv_capacity != kv_stride)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Prefill capture capacity disagrees with attention-param stride"
                              << " capture_capacity="
                              << prefill_capture.kv_capacity
                              << " kv_stride=" << kv_stride);
                    dynamic_attn_device_valid_ = false;
                    dynamic_attn_device_derived_ = false;
                    return false;
                }

                const auto capture_plan = resolvePrefillPlanForDevice(
                    prefill_capture.batch_size,
                    prefill_capture.query_rows,
                    prefill_capture.local_query_heads,
                    prefill_capture.head_dim,
                    prefill_capture.kv_capacity,
                    device_idx_,
                    prefill_capture.execution_policy,
                    prefill_capture.native_kv_format,
                    prefill_capture.visibility);
                if (!capture_plan.valid)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Invalid ROCm FA2 prefill plan before device attention-param publication");
                    dynamic_attn_device_valid_ = false;
                    dynamic_attn_device_derived_ = false;
                    return false;
                }
            }

            void *d_buf = workspace_->getBuffer(AttentionWorkspaceBuffers::DEVICE_PARAMS);
            if (!d_buf)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Missing workspace buffer "
                          << AttentionWorkspaceBuffers::DEVICE_PARAMS
                          << " for device-derived attention params");
                dynamic_attn_device_valid_ = false;
                dynamic_attn_device_derived_ = false;
                return false;
            }

            setGPUStream(stream);
            // Fast single-token decode/draft path: defer `hip_derive_attention_params_from_cached_tokens_kernel`
            // so `flash_decoding_mi50_kernel` derives kv_len/ring_origin directly in registers (0 extra graph nodes!).
            // Note: when `sanitized_query_rows == 1 && seq_len == 1`, `active_query_rows_device` is mathematically
            // invariant (`logical_seq_len == 1` for every value), and `prefill_capture` validation has already
            // completed above; any non-FlashDecode consumer flushes `DEVICE_PARAMS` via
            // `flushDeferredDirectCountParamsIfNeeded()`.
            if (allow_deferred_direct_count && sanitized_query_rows == 1 && seq_len == 1)
            {
                deferred_direct_count_valid_ = true;
                deferred_post_append_cached_tokens_ = post_append_cached_tokens_device;
                deferred_ring_head_ = device_ring_head;
                deferred_ring_capacity_ = ring_capacity;
                deferred_kv_stride_ = kv_stride;
                small_decode_rows_ = 0;
                dynamic_attn_kv_len_ = 0;
                dynamic_attn_kv_stride_ = kv_stride;
                dynamic_attn_position_offset_ = 0;
                dynamic_attn_query_rows_ = 1;
                dynamic_attn_param_rows_ = 1;
                dynamic_attn_device_valid_ = true;
                dynamic_attn_device_derived_ = true;
                return true;
            }

            clearDeferredDirectCount();
            const int rc = hipFlashAttn_prepare_device_params_from_count(
                d_buf,
                post_append_cached_tokens_device,
                seq_len,
                sanitized_query_rows,
                kv_stride,
                active_query_rows_device,
                device_ring_head,
                ring_capacity,
                stream);
            if (rc != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>] Failed to derive attention params from device KV count");
                dynamic_attn_device_valid_ = false;
                dynamic_attn_device_derived_ = false;
                return false;
            }

            small_decode_rows_ = (sanitized_query_rows > 1) ? sanitized_query_rows : 0;
            dynamic_attn_kv_len_ = 0;
            dynamic_attn_kv_stride_ = kv_stride;
            dynamic_attn_position_offset_ = 0;
            dynamic_attn_query_rows_ = sanitized_query_rows;
            dynamic_attn_param_rows_ = sanitized_query_rows;
            dynamic_attn_device_valid_ = true;
            dynamic_attn_device_derived_ = true;
            return true;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::resetDynamicState()
        {
            small_decode_rows_ = 0;
            dynamic_attn_kv_len_ = 0;
            dynamic_attn_kv_stride_ = 0;
            dynamic_attn_position_offset_ = 0;
            dynamic_attn_query_rows_ = 1;
            dynamic_attn_param_rows_ = 1;
            dynamic_attn_device_valid_ = false;
            dynamic_attn_device_derived_ = false;
            clearDeferredDirectCount();
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::compute_tensor(
            const ITensor *Q,
            const ITensor *K,
            const ITensor *V,
            ITensor *output,
            int batch_size,
            int seq_len,
            int kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size,
            ITensor *workspace_scores,
            ITensor *workspace_mask,
            const IMPIContext *mpi_ctx,
            int device_idx,
            int head_start,
            int local_n_heads,
            int local_n_kv_heads,
            int gqa_n_rep,
            const attention::AttentionExecutionPolicy &execution_policy,
            const attention::AttentionKVLogicalView &kv_logical_view)
        {
            (void)workspace_scores;
            (void)mpi_ctx;
            (void)local_n_heads;
            (void)local_n_kv_heads;

            if (!Q || !K || !V || !output)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Null tensor");
                return false;
            }
            if (!kv_logical_view.isContiguous())
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] "
                          "circular CPU-style KV descriptors are invalid for gathered ROCm views");
                return false;
            }

            // Q and output must be FP32 for this specialization
            if (Q->native_type() != TensorType::FP32 || output->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Expected FP32 Q/output tensors, got Q="
                          << Q->dtype_name() << " K=" << K->dtype_name()
                          << " V=" << V->dtype_name() << " O=" << output->dtype_name());
                return false;
            }

            // Extract GPU pointers - tensors should already be coherent on device
            const float *Q_ptr = static_cast<const float *>(Q->gpu_data_ptr());
            const float *K_ptr = static_cast<const float *>(K->gpu_data_ptr());
            const float *V_ptr = static_cast<const float *>(V->gpu_data_ptr());
            float *O_ptr = static_cast<float *>(output->gpu_data_ptr());

            // Track whether native KV dispatch is possible (FP16/Q8_1 → no conversion).
            // LLAMINAR_ROCM_FA_DISABLE_NATIVE_KV is a diagnostic escape hatch for
            // long-context decode parity triage: it forces the existing FP32
            // conversion path so native FP16/Q8_1 flash decode can be isolated.
            bool use_native_kv = false;
            TensorType kv_native_type = TensorType::FP32;
            const auto &rocm_env = debugEnv().rocm;
            const bool disable_native_kv = rocm_env.fa_disable_native_kv;
            const bool decode_via_prefill = rocm_env.fa_decode_via_prefill;

            if (K->native_type() != TensorType::FP32 || V->native_type() != TensorType::FP32)
            {
                if (K->native_type() != V->native_type())
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Mixed K/V types not supported: K="
                              << K->dtype_name() << " V=" << V->dtype_name());
                    return false;
                }

                kv_native_type = K->native_type();

                // Decode admits sub-wavefront heads in the same native-format
                // body as grouped verification. Converting narrow FP16 caches
                // to FP32 here would change query rounding and dot arithmetic.
                if (!disable_native_kv &&
                    (seq_len == 1 || head_dim >= 64) &&
                    (kv_native_type == TensorType::FP16 ||
                     kv_native_type == TensorType::BF16 ||
                     (kv_native_type == TensorType::Q8_1 && head_dim % 32 == 0)))
                {
                    use_native_kv = true;
                    LOG_TRACE("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Native "
                              << K->dtype_name() << " KV path — skipping FP32 conversion");
                }
                else
                {
                    // Fallback: FP32 workspace conversion (decode path, or head_dim < 64)
                    if (!workspace_)
                    {
                        LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Mixed-precision KV requires workspace-bound conversion buffers");
                        return false;
                    }

                    const size_t rows = static_cast<size_t>(batch_size) * static_cast<size_t>(kv_len);
                    const size_t logical_cols = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
                    const size_t logical_elements = rows * logical_cols;

                    float *d_k_tmp = static_cast<float *>(workspace_->getBuffer(AttentionWorkspaceBuffers::K_TMP_FP32));
                    float *d_v_tmp = static_cast<float *>(workspace_->getBuffer(AttentionWorkspaceBuffers::V_TMP_FP32));
                    if (!d_k_tmp || !d_v_tmp)
                    {
                        LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Missing workspace conversion buffers: "
                                  << AttentionWorkspaceBuffers::K_TMP_FP32 << " / "
                                  << AttentionWorkspaceBuffers::V_TMP_FP32);
                        return false;
                    }

                    const auto hip_stream = static_cast<hipStream_t>(stream_);
                    const bool k_ok = hip_convert_tensor_to_fp32(
                        K->gpu_data_ptr(), K->native_type(), d_k_tmp,
                        static_cast<int>(logical_elements),
                        static_cast<int>(rows), static_cast<int>(logical_cols),
                        hip_stream);
                    const bool v_ok = hip_convert_tensor_to_fp32(
                        V->gpu_data_ptr(), V->native_type(), d_v_tmp,
                        static_cast<int>(logical_elements),
                        static_cast<int>(rows), static_cast<int>(logical_cols),
                        hip_stream);
                    if (!k_ok || !v_ok)
                    {
                        LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] GPU-side KV conversion failed for type "
                                  << K->dtype_name());
                        return false;
                    }

                    K_ptr = d_k_tmp;
                    V_ptr = d_v_tmp;
                }
            }

            if (!Q_ptr || !K_ptr || !V_ptr || !O_ptr)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] GPU data pointer is null. "
                          << "Ensure tensors are coherent on device (ensureOnDevice).");
                return false;
            }

            int dev = (device_idx >= 0) ? device_idx : device_idx_;
            const int launch_kv_capacity =
                dynamic_attn_kv_stride_ > 0
                    ? dynamic_attn_kv_stride_
                    : kv_len;
            // The plan and native launcher consume the same published mask
            // address. Neither derives score ownership from device-live rows.
            const float *mask_ptr = workspace_mask
                ? static_cast<const float *>(workspace_mask->gpu_data_ptr()) : nullptr;
            const fa2_policy::ROCmFA2PrefillParallelPlan prefill_plan =
                resolvePrefillPlanForDevice(
                    batch_size,
                    seq_len,
                    n_heads,
                    head_dim,
                    launch_kv_capacity,
                    dev,
                    execution_policy,
                    use_native_kv ? kv_native_type : TensorType::FP32,
                    causal && window_size <= 0 && !mask_ptr
                        ? fa2_policy::ROCmFA2VisibilityPolicy::CausalFullContext
                        : fa2_policy::ROCmFA2VisibilityPolicy::General);
            if (!prefill_plan.valid)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Invalid declared ROCm prefill capture plan"
                          << " requested="
                          << attention::attentionPrefillParallelAxisName(
                                 execution_policy.prefill_parallel_axis)
                          << " batch=" << batch_size
                          << " rows=" << seq_len
                          << " heads=" << n_heads
                          << " head_dim=" << head_dim
                          << " kv_capacity=" << launch_kv_capacity
                          << " device=" << dev);
                return false;
            }

            LOG_TRACE("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] batch=" << batch_size
                                                                                 << " seq_len=" << seq_len << " kv_len=" << kv_len
                                                                                 << " n_heads=" << n_heads << " n_kv_heads=" << n_kv_heads
                                                                                 << " head_dim=" << head_dim << " causal=" << causal
                                                                                 << " device_idx=" << dev);

            // Wire the device-owned parameter block for graph-capture replay.
            // Resident cache execution derives it from the live device count;
            // explicit-geometry callers populate the same block with a tiny
            // stream-ordered kernel. Neither path has a host parameter mirror.
            const attention::AttentionDeviceParams *d_attn_params = nullptr;
            if (stream_ && workspace_)
            {
                /*
                 * A short suffix is not necessarily an MTP verifier. Padded
                 * or explicitly bucketed prefill uses one shared parameter
                 * row and lets FA2 apply causal bounds per query. Enter the
                 * row-local decode contract only when its complete device
                 * parameter block was deliberately published. This mirrors
                 * CUDA and makes launch ownership explicit instead of
                 * inferring it from a coincidentally small row count.
                 */
                const bool row_local_decode_params_ready =
                    dynamic_attn_device_valid_ &&
                    dynamic_attn_query_rows_ == seq_len &&
                    dynamic_attn_param_rows_ >= seq_len;
                const bool small_native_decode =
                    use_native_kv &&
                    batch_size == 1 &&
                    causal &&
                    !decode_via_prefill &&
                    seq_len > 1 &&
                    seq_len <= MAX_SMALL_DECODE_ROWS &&
                    kv_len > seq_len &&
                    row_local_decode_params_ready;
                const int query_rows_for_params = small_native_decode ? seq_len : 1;
                const int dynamic_position_offset =
                    (causal && kv_len > seq_len) ? (kv_len - seq_len) : 0;

                hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
                const hipError_t cap_err =
                    hipStreamIsCapturing(static_cast<hipStream_t>(stream_), &cap_status);
                if (cap_err != hipSuccess)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] hipStreamIsCapturing failed before attention-param use: "
                              << hipGetErrorString(cap_err));
                    return false;
                }

                if (dynamic_attn_device_derived_)
                {
                    if (!dynamic_attn_device_valid_ ||
                        dynamic_attn_param_rows_ < query_rows_for_params ||
                        dynamic_attn_query_rows_ != query_rows_for_params)
                    {
                        LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] "
                                  "Device-derived attention params were not ready"
                                  << " rows=" << query_rows_for_params
                                  << " prepared_rows=" << dynamic_attn_query_rows_
                                  << " param_rows=" << dynamic_attn_param_rows_
                                  << " device_valid=" << dynamic_attn_device_valid_);
                        return false;
                    }
                }
                else if (cap_status == hipStreamCaptureStatusActive)
                {
                    if (!dynamic_attn_device_valid_ ||
                        dynamic_attn_param_rows_ < 1 ||
                        dynamic_attn_query_rows_ != query_rows_for_params)
                    {
                        LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] "
                                  "Attention device params were not ready before HIP graph capture"
                                  << " captured_body(kv_len=" << kv_len
                                  << ", pos=" << dynamic_position_offset
                                  << ", rows=" << query_rows_for_params << ")"
                                  << " prepared(kv_len=" << dynamic_attn_kv_len_
                                  << ", pos=" << dynamic_attn_position_offset_
                                  << ", rows=" << dynamic_attn_query_rows_
                                  << ", param_rows=" << dynamic_attn_param_rows_
                                  << ") device_valid=" << dynamic_attn_device_valid_
                                  << " workspace=" << (workspace_ != nullptr)
                                  << " stream=" << stream_);
                        return false;
                    }
                }
                else
                {
                    setDynamicAttnParams(kv_len, dynamic_position_offset, query_rows_for_params);
                    if (!dynamicAttnParamsReady(kv_len, dynamic_position_offset, query_rows_for_params))
                    {
                        LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Attention device params were not ready on the explicit stream");
                        return false;
                    }
                }

                if (!dynamic_attn_device_valid_)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Attention device params were not ready on the explicit stream");
                    return false;
                }

                void *d_buf = workspace_->getBuffer(AttentionWorkspaceBuffers::DEVICE_PARAMS);
                if (!d_buf)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Missing workspace buffer "
                              << AttentionWorkspaceBuffers::DEVICE_PARAMS);
                    return false;
                }
                d_attn_params = static_cast<const attention::AttentionDeviceParams *>(d_buf);
            }

            float *context_O_partial = nullptr;
            float *context_m_partial = nullptr;
            float *context_l_partial = nullptr;
            if (prefill_plan.usesContextParallelism())
            {
                if (!stream_ || !workspace_ || !d_attn_params)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Context-parallel prefill requires an exact HIP stream, bound arena, and device-owned attention params");
                    return false;
                }

                context_O_partial = static_cast<float *>(
                    workspace_->getBuffer(
                        AttentionWorkspaceBuffers::PARTIAL_OUTPUT));
                context_m_partial = static_cast<float *>(
                    workspace_->getBuffer(
                        AttentionWorkspaceBuffers::PARTIAL_M));
                context_l_partial = static_cast<float *>(
                    workspace_->getBuffer(
                        AttentionWorkspaceBuffers::PARTIAL_L));
                const bool capacity_valid =
                    context_O_partial && context_m_partial &&
                    context_l_partial &&
                    workspace_->getBufferSize(
                        AttentionWorkspaceBuffers::PARTIAL_OUTPUT) >=
                        prefill_plan.partial_output_bytes &&
                    workspace_->getBufferSize(
                        AttentionWorkspaceBuffers::PARTIAL_M) >=
                        prefill_plan.partial_m_bytes &&
                    workspace_->getBufferSize(
                        AttentionWorkspaceBuffers::PARTIAL_L) >=
                        prefill_plan.partial_l_bytes;
                if (!capacity_valid)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Context-parallel workspace does not match the captured plan"
                              << " required_output="
                              << prefill_plan.partial_output_bytes
                              << " required_scalar="
                              << prefill_plan.partial_m_bytes);
                    return false;
                }
            }

            // Materialize deferred M=1 device attention params if this invocation will
            // execute any path other than non-RoPE-on-read single-token FlashDecode.
            const bool use_rope_on_read = execution_policy.key_cache.transformsOnRead();
            const bool will_use_direct_flash_decode =
                (!use_rope_on_read &&
                 small_decode_rows_ <= 1 && seq_len == 1 && !decode_via_prefill &&
                 (use_native_kv || !prefill_plan.usesContextParallelism()));
            if (deferred_direct_count_valid_ && !will_use_direct_flash_decode)
            {
                if (!flushDeferredDirectCountParamsIfNeeded())
                    return false;
            }

            // Native KV dispatch: call typed kernel directly, skip FP32 conversion
            if (use_native_kv)
            {
                // Set the HIP device context before launching native cache
                // kernels in a multi-device TP worker.
                if (hipFlashAttn_setDevice(dev) != 0)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] "
                              "Failed to set device "
                              << dev << " for native KV dispatch");
                    return false;
                }

                int result;
                bool submitted_prefill = false;
                if (small_decode_rows_ > 1)
                {
                    /*
                     * Enter the named grouped contract instead of hiding a
                     * row-replay loop inside compute_tensor().  The method
                     * below consumes this already-prepared device parameter
                     * block and launches one phase grid plus one reduction.
                     */
                    return compute_verifier_rows_decode_equivalent(
                        Q,
                        K,
                        V,
                        output,
                        small_decode_rows_,
                        kv_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        causal,
                        window_size,
                        mpi_ctx,
                        dev,
                        head_start,
                        gqa_n_rep);
                }
                else if (seq_len == 1 && !decode_via_prefill)
                {
                    // Flash Decoding with native KV cache
                    const int launch_kv_capacity =
                        dynamic_attn_kv_stride_ > 0 ? dynamic_attn_kv_stride_ : kv_len;
                    const int num_splits =
                        selectFlashDecodeSplitEnvelopeForGQA(
                            launch_kv_capacity,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            dev,
                            head_start,
                            gqa_n_rep);

                    allocateWorkspace(n_heads, head_dim, num_splits);

                    if (!partial_output_buf_ || !partial_m_buf_ || !partial_l_buf_)
                    {
                        LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Workspace allocation failed for native decode");
                        return false;
                    }

                    {
                        ROCM_KERNEL_PROFILE_SCOPE_STREAM(ROCmKernelType::FLASH_ATTN_DECODE,
                                                         static_cast<hipStream_t>(stream_));
                        bool counter_fatal = false;
                        unsigned *split_done_counters =
                            resolveFusedSplitDoneCounters(batch_size, n_heads, counter_fatal);
                        if (counter_fatal)
                            return false;
                        const bool use_direct = deferred_direct_count_valid_;
                        const auto *launch_device_params = use_direct ? nullptr : d_attn_params;
                        const int *direct_count =
                            use_direct ? deferred_post_append_cached_tokens_ : nullptr;
                        const int *direct_head = use_direct ? deferred_ring_head_ : nullptr;
                        const int direct_cap = use_direct ? deferred_ring_capacity_ : 0;
                        const int direct_stride = use_direct ? deferred_kv_stride_ : 0;
                        if (kv_native_type == TensorType::FP16)
                        {
                            result = hipFlashAttn_decode_fp16_fused(
                                Q_ptr, K->gpu_data_ptr(), V->gpu_data_ptr(), O_ptr,
                                static_cast<float *>(partial_output_buf_),
                                static_cast<float *>(partial_m_buf_),
                                static_cast<float *>(partial_l_buf_),
                                batch_size, kv_len,
                                n_heads, n_kv_heads, head_dim,
                                num_splits, launch_device_params,
                                direct_count, direct_head, direct_cap, direct_stride,
                                split_done_counters,
                                stream_,
                                head_start, gqa_n_rep);
                        }
                        else if (kv_native_type == TensorType::BF16)
                        {
                            result = hipFlashAttn_decode_bf16_fused(
                                Q_ptr, K->gpu_data_ptr(), V->gpu_data_ptr(), O_ptr,
                                static_cast<float *>(partial_output_buf_),
                                static_cast<float *>(partial_m_buf_),
                                static_cast<float *>(partial_l_buf_),
                                batch_size, kv_len,
                                n_heads, n_kv_heads, head_dim,
                                num_splits, launch_device_params,
                                direct_count, direct_head, direct_cap, direct_stride,
                                split_done_counters,
                                stream_,
                                head_start, gqa_n_rep);
                        }
                        else
                        {
                            const auto &hpol = execution_policy.q81_hadamard;
                            result = hipFlashAttn_decode_q8_1_fused_hadamard(
                                Q_ptr, K->gpu_data_ptr(), V->gpu_data_ptr(), O_ptr,
                                static_cast<float *>(partial_output_buf_),
                                static_cast<float *>(partial_m_buf_),
                                static_cast<float *>(partial_l_buf_),
                                batch_size, kv_len,
                                n_heads, n_kv_heads, head_dim,
                                num_splits, launch_device_params,
                                direct_count, direct_head, direct_cap, direct_stride,
                                split_done_counters,
                                stream_,
                                head_start, gqa_n_rep,
                                static_cast<std::uint8_t>(hpol.k_basis),
                                static_cast<std::uint8_t>(hpol.v_basis),
                                hpol.rotary_dim);
                        }
                        if (use_direct)
                        {
                            clearDeferredDirectCount();
                            dynamic_attn_device_valid_ = false;
                            dynamic_attn_device_derived_ = false;
                        }
                    }
                }
                else
                {
                    submitted_prefill = true;
                    // Prefill with native K/V. Query and context transactions
                    // share the same format-specialized arithmetic kernel.
                    ROCM_KERNEL_PROFILE_SCOPE_STREAM(ROCmKernelType::FLASH_ATTN_PREFILL,
                                                     static_cast<hipStream_t>(stream_));
                    if (prefill_plan.usesContextParallelism())
                    {
                        if (kv_native_type == TensorType::FP16)
                        {
                            result =
                                hipFlashAttn_prefill_fa2_fp16_context_parallel(
                                    Q_ptr,
                                    K->gpu_data_ptr(),
                                    V->gpu_data_ptr(),
                                    O_ptr,
                                    context_O_partial,
                                    context_m_partial,
                                    context_l_partial,
                                    batch_size,
                                    seq_len,
                                    launch_kv_capacity,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    causal,
                                    window_size,
                                    /*position_offset=*/0,
                                    d_attn_params,
                                    mask_ptr,
                                    fa2_policy::
                                        kROCmFA2CanonicalContextPartitionKeys,
                                    prefill_plan.max_context_partitions,
                                    prefill_plan.context_partition_slots,
                                    prefill_plan.context_phase_block_slots,
                                    prefill_plan.device_direct_partition_limit,
                                    prefill_plan.reducer_dimension_wavefronts,
                                    prefill_plan.reducer_block_slots,
                                    stream_,
                                    head_start,
                                    gqa_n_rep);
                        }
                        else if (kv_native_type == TensorType::BF16)
                        {
                            result =
                                hipFlashAttn_prefill_fa2_bf16_context_parallel(
                                    Q_ptr,
                                    K->gpu_data_ptr(),
                                    V->gpu_data_ptr(),
                                    O_ptr,
                                    context_O_partial,
                                    context_m_partial,
                                    context_l_partial,
                                    batch_size,
                                    seq_len,
                                    launch_kv_capacity,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    causal,
                                    window_size,
                                    /*position_offset=*/0,
                                    d_attn_params,
                                    mask_ptr,
                                    fa2_policy::
                                        kROCmFA2CanonicalContextPartitionKeys,
                                    prefill_plan.max_context_partitions,
                                    prefill_plan.context_partition_slots,
                                    prefill_plan.context_phase_block_slots,
                                    prefill_plan.device_direct_partition_limit,
                                    prefill_plan.reducer_dimension_wavefronts,
                                    prefill_plan.reducer_block_slots,
                                    stream_,
                                    head_start,
                                    gqa_n_rep);
                        }
                        else
                        {
                            const auto &hpol = execution_policy.q81_hadamard;
                            result =
                                hipFlashAttn_prefill_fa2_q8_1_context_parallel_hadamard(
                                    Q_ptr,
                                    K->gpu_data_ptr(),
                                    V->gpu_data_ptr(),
                                    O_ptr,
                                    context_O_partial,
                                    context_m_partial,
                                    context_l_partial,
                                    batch_size,
                                    seq_len,
                                    launch_kv_capacity,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    causal,
                                    window_size,
                                    /*position_offset=*/0,
                                    d_attn_params,
                                    mask_ptr,
                                    fa2_policy::
                                        kROCmFA2CanonicalContextPartitionKeys,
                                    prefill_plan.max_context_partitions,
                                    prefill_plan.context_partition_slots,
                                    prefill_plan.context_phase_block_slots,
                                    prefill_plan.device_direct_partition_limit,
                                    prefill_plan.reducer_dimension_wavefronts,
                                    prefill_plan.reducer_block_slots,
                                    stream_,
                                    head_start,
                                    gqa_n_rep,
                                    static_cast<std::uint8_t>(hpol.k_basis),
                                    static_cast<std::uint8_t>(hpol.v_basis),
                                    hpol.rotary_dim);
                        }
                    }
                    else if (kv_native_type == TensorType::FP16)
                    {
                        result = hipFlashAttn_prefill_fa2_fp16(
                            Q_ptr, K->gpu_data_ptr(), V->gpu_data_ptr(), O_ptr,
                            batch_size, seq_len, kv_len,
                            n_heads, n_kv_heads, head_dim,
                            causal, window_size, 0,
                            d_attn_params, mask_ptr, stream_,
                            head_start, gqa_n_rep);
                    }
                    else if (kv_native_type == TensorType::BF16)
                    {
                        result = hipFlashAttn_prefill_fa2_bf16(
                            Q_ptr, K->gpu_data_ptr(), V->gpu_data_ptr(), O_ptr,
                            batch_size, seq_len, kv_len,
                            n_heads, n_kv_heads, head_dim,
                            causal, window_size, 0,
                            d_attn_params, mask_ptr, stream_,
                            head_start, gqa_n_rep);
                    }
                    else
                    {
                        const auto &hpol = execution_policy.q81_hadamard;
                        result = hipFlashAttn_prefill_fa2_q8_1_hadamard(
                            Q_ptr, K->gpu_data_ptr(), V->gpu_data_ptr(), O_ptr,
                            batch_size, seq_len, kv_len,
                            n_heads, n_kv_heads, head_dim,
                            causal, window_size, 0,
                            d_attn_params, mask_ptr, stream_,
                            head_start, gqa_n_rep,
                            static_cast<std::uint8_t>(hpol.k_basis),
                            static_cast<std::uint8_t>(hpol.v_basis),
                            hpol.rotary_dim);
                    }
                }
                if (result != 0)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] Native "
                              << K->dtype_name() << " KV kernel failed: " << result);
                    return false;
                }
                if (submitted_prefill)
                {
                    recordFA2ParallelPlanSelection(
                        prefill_plan,
                        execution_policy,
                        batch_size,
                        seq_len,
                        n_heads,
                        head_dim,
                        launch_kv_capacity,
                        dev,
                        K->dtype_name());
                }
                return true;
            }

            if (prefill_plan.usesContextParallelism())
            {
                int result = -1;
                {
                    ROCM_KERNEL_PROFILE_SCOPE_STREAM(
                        ROCmKernelType::FLASH_ATTN_PREFILL,
                        static_cast<hipStream_t>(stream_));
                    result = hipFlashAttn_prefill_fa2_context_parallel(
                        Q_ptr,
                        K_ptr,
                        V_ptr,
                        O_ptr,
                        context_O_partial,
                        context_m_partial,
                        context_l_partial,
                        batch_size,
                        seq_len,
                        launch_kv_capacity,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        causal,
                        window_size,
                        /*position_offset=*/0,
                        d_attn_params,
                        mask_ptr,
                        fa2_policy::
                            kROCmFA2CanonicalContextPartitionKeys,
                        prefill_plan.max_context_partitions,
                        prefill_plan.context_partition_slots,
                        prefill_plan.context_phase_block_slots,
                        prefill_plan.device_direct_partition_limit,
                        prefill_plan.reducer_dimension_wavefronts,
                        prefill_plan.reducer_block_slots,
                        stream_,
                        head_start,
                        gqa_n_rep);
                }
                if (result != 0)
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_tensor] FP32 context-parallel FA2 transaction failed: "
                              << result);
                    return false;
                }
                recordFA2ParallelPlanSelection(
                    prefill_plan,
                    execution_policy,
                    batch_size,
                    seq_len,
                    n_heads,
                    head_dim,
                    launch_kv_capacity,
                    dev,
                    "fp32");
                return true;
            }

            const bool direct_success = apply_typed(
                Q_ptr, K_ptr, V_ptr, O_ptr,
                batch_size, seq_len, kv_len,
                n_heads, n_kv_heads, head_dim,
                causal, window_size, 0, dev,
                d_attn_params, mask_ptr,
                head_start, gqa_n_rep);
            if (direct_success && seq_len > MAX_SMALL_DECODE_ROWS)
            {
                recordFA2ParallelPlanSelection(
                    prefill_plan,
                    execution_policy,
                    batch_size,
                    seq_len,
                    n_heads,
                    head_dim,
                    launch_kv_capacity,
                    dev,
                    "fp32");
            }
            return direct_success;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::compute_verifier_rows_decode_equivalent(
            const ITensor *Q,
            const ITensor *K,
            const ITensor *V,
            ITensor *output,
            int verifier_rows,
            int kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size,
            const IMPIContext *mpi_ctx,
            int device_idx,
            int head_start,
            int gqa_n_rep,
            const attention::AttentionKVLogicalView &kv_logical_view,
            const attention::AttentionExecutionPolicy &execution_policy)
        {
            (void)window_size;
            (void)mpi_ctx;
            if (!kv_logical_view.isContiguous())
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] "
                          "circular CPU-style KV descriptors are invalid for gathered ROCm views");
                return false;
            }
            if (!Q || !K || !V || !output)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] Null tensor");
                return false;
            }
            if (verifier_rows < 2 || verifier_rows > MAX_SMALL_DECODE_ROWS ||
                kv_len <= verifier_rows || !causal)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] Invalid verifier span"
                          << " rows=" << verifier_rows
                          << " kv_len=" << kv_len
                          << " causal=" << causal);
                return false;
            }
            if (!stream_ || !workspace_)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] "
                          "requires explicit HIP stream and bound workspace");
                return false;
            }
            if (!flushDeferredDirectCountParamsIfNeeded())
            {
                return false;
            }
            if (Q->native_type() != TensorType::FP32 ||
                output->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] "
                          "requires FP32 Q/output, got Q=" << Q->dtype_name()
                                                           << " O=" << output->dtype_name());
                return false;
            }
            if (K->native_type() != V->native_type())
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] "
                          "mixed K/V cache types are unsupported: K=" << K->dtype_name()
                                                                      << " V=" << V->dtype_name());
                return false;
            }
            if (K->native_type() != TensorType::FP32 &&
                K->native_type() != TensorType::BF16 &&
                K->native_type() != TensorType::FP16 &&
                K->native_type() != TensorType::Q8_1)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] "
                          "unsupported grouped K/V cache type " << K->dtype_name());
                return false;
            }
            if (Q->rows() < static_cast<size_t>(verifier_rows) ||
                output->rows() < static_cast<size_t>(verifier_rows) ||
                K->rows() < static_cast<size_t>(kv_len) ||
                V->rows() < static_cast<size_t>(kv_len))
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] "
                          "undersized grouped tensor geometry"
                          << " verifier_rows=" << verifier_rows
                          << " kv_len=" << kv_len
                          << " Q_rows=" << Q->rows()
                          << " K_rows=" << K->rows()
                          << " V_rows=" << V->rows()
                          << " O_rows=" << output->rows());
                return false;
            }

            /*
             * The small-M ROCm path keys off the prepared row-local attention
             * params.  Prepare them here so the graph stage has a single
             * explicit decode-equivalence contract to call.
             */
            const int position_offset = kv_len - verifier_rows;
            if (!dynamic_attn_device_derived_ &&
                !prepareDynamicAttnParams(kv_len, position_offset, verifier_rows, stream_))
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] "
                          "failed preparing dynamic params");
                return false;
            }

            const float *q_ptr = static_cast<const float *>(Q->gpu_data_ptr());
            const void *k_ptr = K->gpu_data_ptr();
            const void *v_ptr = V->gpu_data_ptr();
            float *output_ptr = static_cast<float *>(output->gpu_data_ptr());
            if (!q_ptr || !k_ptr || !v_ptr || !output_ptr)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] Missing GPU data pointer");
                return false;
            }

            const int dev = device_idx >= 0 ? device_idx : device_idx_;
            if (hipFlashAttn_setDevice(dev) != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] Failed to set ROCm device "
                          << dev);
                return false;
            }

            const int launch_kv_capacity =
                dynamic_attn_kv_stride_ > 0 ? dynamic_attn_kv_stride_ : kv_len;
            const int max_num_splits =
                selectFlashDecodeSplitEnvelopeForGQA(
                    launch_kv_capacity,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    dev,
                    head_start,
                    gqa_n_rep);
            allocateWorkspace(n_heads, head_dim, max_num_splits);
            if (!partial_output_buf_ || !partial_m_buf_ || !partial_l_buf_)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] Workspace binding failed");
                return false;
            }

            const size_t partial_rows =
                static_cast<size_t>(verifier_rows) *
                static_cast<size_t>(n_heads) *
                static_cast<size_t>(max_num_splits);
            const size_t required_partial_output =
                partial_rows * static_cast<size_t>(head_dim) * sizeof(float);
            const size_t required_partial_meta = partial_rows * sizeof(float);
            if (workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_OUTPUT) <
                    required_partial_output ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_M) <
                    required_partial_meta ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_L) <
                    required_partial_meta)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] "
                          "Grouped verifier workspace is too small"
                          << " required_output=" << required_partial_output
                          << " required_meta=" << required_partial_meta
                          << " rows=" << verifier_rows);
                return false;
            }

            void *device_params_buffer =
                workspace_->getBuffer(AttentionWorkspaceBuffers::DEVICE_PARAMS);
            if (!device_params_buffer ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::DEVICE_PARAMS) <
                    static_cast<size_t>(verifier_rows) *
                        sizeof(attention::AttentionDeviceParams))
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] Missing grouped device params workspace");
                return false;
            }
            const auto *device_params =
                static_cast<const attention::AttentionDeviceParams *>(
                    device_params_buffer);

            TensorType execution_kv_type = K->native_type();
            const bool convert_to_fp32 =
                debugEnv().rocm.fa_disable_native_kv &&
                execution_kv_type != TensorType::FP32;
            if (convert_to_fp32)
            {
                float *k_tmp = static_cast<float *>(
                    workspace_->getBuffer(AttentionWorkspaceBuffers::K_TMP_FP32));
                float *v_tmp = static_cast<float *>(
                    workspace_->getBuffer(AttentionWorkspaceBuffers::V_TMP_FP32));
                const size_t logical_elements =
                    static_cast<size_t>(kv_len) *
                    static_cast<size_t>(n_kv_heads) *
                    static_cast<size_t>(head_dim);
                const size_t required_bytes = logical_elements * sizeof(float);
                if (!k_tmp || !v_tmp ||
                    workspace_->getBufferSize(AttentionWorkspaceBuffers::K_TMP_FP32) <
                        required_bytes ||
                    workspace_->getBufferSize(AttentionWorkspaceBuffers::V_TMP_FP32) <
                        required_bytes ||
                    !hip_convert_tensor_to_fp32(
                        k_ptr,
                        execution_kv_type,
                        k_tmp,
                        static_cast<int>(logical_elements),
                        kv_len,
                        n_kv_heads * head_dim,
                        static_cast<hipStream_t>(stream_)) ||
                    !hip_convert_tensor_to_fp32(
                        v_ptr,
                        execution_kv_type,
                        v_tmp,
                        static_cast<int>(logical_elements),
                        kv_len,
                        n_kv_heads * head_dim,
                        static_cast<hipStream_t>(stream_)))
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] Grouped K/V conversion failed");
                    return false;
                }
                k_ptr = k_tmp;
                v_ptr = v_tmp;
                execution_kv_type = TensorType::FP32;
            }

            int result = -1;
            {
                ROCM_KERNEL_PROFILE_SCOPE_STREAM(
                    ROCmKernelType::FLASH_ATTN_DECODE,
                    static_cast<hipStream_t>(stream_));
                if (execution_kv_type == TensorType::FP16)
                {
                    result = hipFlashAttn_decode_fp16_grouped_verifier_rows(
                        q_ptr, k_ptr, v_ptr, output_ptr,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        verifier_rows, kv_len,
                        n_heads, n_kv_heads, head_dim,
                        max_num_splits, device_params, stream_,
                        head_start, gqa_n_rep);
                }
                else if (execution_kv_type == TensorType::BF16)
                {
                    result = hipFlashAttn_decode_bf16_grouped_verifier_rows(
                        q_ptr, k_ptr, v_ptr, output_ptr,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        verifier_rows, kv_len,
                        n_heads, n_kv_heads, head_dim,
                        max_num_splits, device_params, stream_,
                        head_start, gqa_n_rep);
                }
                else if (execution_kv_type == TensorType::Q8_1)
                {
                    const auto &hpol = execution_policy.q81_hadamard;
                    result = hipFlashAttn_decode_q8_1_grouped_verifier_rows_hadamard(
                        q_ptr, k_ptr, v_ptr, output_ptr,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        verifier_rows, kv_len,
                        n_heads, n_kv_heads, head_dim,
                        max_num_splits, device_params, stream_,
                        head_start, gqa_n_rep,
                        static_cast<std::uint8_t>(hpol.k_basis),
                        static_cast<std::uint8_t>(hpol.v_basis),
                        hpol.rotary_dim);
                }
                else
                {
                    result = hipFlashAttn_decode_fp32_grouped_verifier_rows(
                        q_ptr, k_ptr, v_ptr, output_ptr,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        verifier_rows, kv_len,
                        n_heads, n_kv_heads, head_dim,
                        max_num_splits, device_params, stream_,
                        head_start, gqa_n_rep);
                }
            }
            if (result != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_verifier_rows_decode_equivalent] Grouped verifier decode failed"
                          << " rows=" << verifier_rows
                          << " kv_len=" << kv_len
                          << " max_num_splits=" << max_num_splits
                          << " kv_type=" << K->dtype_name());
                return false;
            }
            return true;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::compute_device_request_batch_decode_equivalent(
            const ITensor *Q,
            const ITensor *K,
            const ITensor *V,
            const int *post_append_cached_tokens_device,
            ITensor *output,
            int request_count,
            int query_rows,
            int max_kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size,
            const IMPIContext *mpi_ctx,
            int device_idx,
            int head_start,
            int gqa_n_rep,
            const attention::AttentionExecutionPolicy &execution_policy)
        {
            (void)window_size;
            (void)mpi_ctx;
            const int total_rows = request_count * query_rows;
            if (!Q || !K || !V || !output ||
                !post_append_cached_tokens_device)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Null request-batch input");
                return false;
            }
            if (request_count < 2 || query_rows <= 0 ||
                total_rows > MAX_SMALL_DECODE_ROWS || max_kv_len <= 0 ||
                n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || !causal)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Invalid grouped request geometry"
                          << " requests=" << request_count
                          << " query_rows=" << query_rows
                          << " max_kv_len=" << max_kv_len
                          << " n_heads=" << n_heads
                          << " n_kv_heads=" << n_kv_heads
                          << " head_dim=" << head_dim
                          << " causal=" << causal);
                return false;
            }
            if (!stream_ || !workspace_)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] requires an explicit HIP stream and bound workspace");
                return false;
            }
            if (Q->native_type() != TensorType::FP32 ||
                output->native_type() != TensorType::FP32 ||
                K->native_type() != V->native_type())
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Invalid Q/output or asymmetric K/V types"
                          << " Q=" << Q->dtype_name()
                          << " K=" << K->dtype_name()
                          << " V=" << V->dtype_name()
                          << " O=" << output->dtype_name());
                return false;
            }
            if (K->native_type() != TensorType::FP32 &&
                K->native_type() != TensorType::BF16 &&
                K->native_type() != TensorType::FP16 &&
                K->native_type() != TensorType::Q8_1)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Unsupported fixed-stride K/V type "
                          << K->dtype_name());
                return false;
            }

            const size_t required_kv_rows =
                static_cast<size_t>(request_count) *
                static_cast<size_t>(max_kv_len);
            if (K->rows() < required_kv_rows || V->rows() < required_kv_rows ||
                Q->rows() < static_cast<size_t>(total_rows) ||
                output->rows() < static_cast<size_t>(total_rows))
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Fixed-stride tensor geometry is undersized"
                          << " required_kv_rows=" << required_kv_rows
                          << " K_rows=" << K->rows()
                          << " V_rows=" << V->rows()
                          << " total_rows=" << total_rows
                          << " Q_rows=" << Q->rows()
                          << " O_rows=" << output->rows());
                return false;
            }

            const float *q_ptr = static_cast<const float *>(Q->gpu_data_ptr());
            const void *k_ptr = K->gpu_data_ptr();
            const void *v_ptr = V->gpu_data_ptr();
            float *output_ptr = static_cast<float *>(output->gpu_data_ptr());
            if (!q_ptr || !k_ptr || !v_ptr || !output_ptr)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Missing GPU data pointer");
                return false;
            }

            const int dev = device_idx >= 0 ? device_idx : device_idx_;
            if (hipFlashAttn_setDevice(dev) != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Failed to set ROCm device "
                          << dev);
                return false;
            }

            const int max_num_splits =
                selectFlashDecodeSplitEnvelopeForGQA(
                    max_kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    dev,
                    head_start,
                    gqa_n_rep);
            allocateWorkspace(n_heads, head_dim, max_num_splits);
            if (!partial_output_buf_ || !partial_m_buf_ || !partial_l_buf_)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Workspace binding failed");
                return false;
            }

            const size_t partial_rows =
                static_cast<size_t>(total_rows) *
                static_cast<size_t>(n_heads) *
                static_cast<size_t>(max_num_splits);
            const size_t required_partial_output =
                partial_rows * static_cast<size_t>(head_dim) * sizeof(float);
            const size_t required_partial_meta = partial_rows * sizeof(float);
            if (workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_OUTPUT) <
                    required_partial_output ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_M) <
                    required_partial_meta ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::PARTIAL_L) <
                    required_partial_meta)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Grouped request workspace is too small"
                          << " required_output=" << required_partial_output
                          << " required_meta=" << required_partial_meta
                          << " rows=" << total_rows);
                return false;
            }

            void *device_params_buffer =
                workspace_->getBuffer(AttentionWorkspaceBuffers::DEVICE_PARAMS);
            if (!device_params_buffer ||
                workspace_->getBufferSize(AttentionWorkspaceBuffers::DEVICE_PARAMS) <
                    static_cast<size_t>(total_rows) *
                        sizeof(attention::AttentionDeviceParams))
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Missing grouped device params workspace");
                return false;
            }
            if (hipFlashAttn_prepare_device_params_from_request_counts(
                    device_params_buffer,
                    post_append_cached_tokens_device,
                    request_count,
                    query_rows,
                    max_kv_len,
                    stream_) != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Failed to derive request-row params");
                return false;
            }
            const auto *device_params =
                static_cast<const attention::AttentionDeviceParams *>(
                    device_params_buffer);

            dynamic_attn_kv_len_ = 0;
            dynamic_attn_kv_stride_ = max_kv_len;
            dynamic_attn_position_offset_ = 0;
            dynamic_attn_query_rows_ = total_rows;
            dynamic_attn_param_rows_ = total_rows;
            dynamic_attn_device_valid_ = true;
            dynamic_attn_device_derived_ = true;

            TensorType execution_kv_type = K->native_type();
            const bool convert_to_fp32 =
                debugEnv().rocm.fa_disable_native_kv &&
                execution_kv_type != TensorType::FP32;
            if (convert_to_fp32)
            {
                float *k_tmp = static_cast<float *>(
                    workspace_->getBuffer(AttentionWorkspaceBuffers::K_TMP_FP32));
                float *v_tmp = static_cast<float *>(
                    workspace_->getBuffer(AttentionWorkspaceBuffers::V_TMP_FP32));
                const size_t logical_elements =
                    required_kv_rows *
                    static_cast<size_t>(n_kv_heads) *
                    static_cast<size_t>(head_dim);
                const size_t required_bytes = logical_elements * sizeof(float);
                if (!k_tmp || !v_tmp ||
                    workspace_->getBufferSize(AttentionWorkspaceBuffers::K_TMP_FP32) <
                        required_bytes ||
                    workspace_->getBufferSize(AttentionWorkspaceBuffers::V_TMP_FP32) <
                        required_bytes ||
                    !hip_convert_tensor_to_fp32(
                        k_ptr,
                        execution_kv_type,
                        k_tmp,
                        static_cast<int>(logical_elements),
                        static_cast<int>(required_kv_rows),
                        n_kv_heads * head_dim,
                        static_cast<hipStream_t>(stream_)) ||
                    !hip_convert_tensor_to_fp32(
                        v_ptr,
                        execution_kv_type,
                        v_tmp,
                        static_cast<int>(logical_elements),
                        static_cast<int>(required_kv_rows),
                        n_kv_heads * head_dim,
                        static_cast<hipStream_t>(stream_)))
                {
                    LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Grouped K/V conversion failed");
                    return false;
                }
                k_ptr = k_tmp;
                v_ptr = v_tmp;
                execution_kv_type = TensorType::FP32;
            }

            int result = -1;
            {
                ROCM_KERNEL_PROFILE_SCOPE_STREAM(
                    ROCmKernelType::FLASH_ATTN_DECODE,
                    static_cast<hipStream_t>(stream_));
                if (execution_kv_type == TensorType::FP16)
                {
                    result = hipFlashAttn_decode_fp16_grouped_request_rows(
                        q_ptr, k_ptr, v_ptr, output_ptr,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        request_count, query_rows, max_kv_len,
                        n_heads, n_kv_heads, head_dim,
                        max_num_splits, device_params, stream_,
                        head_start, gqa_n_rep);
                }
                else if (execution_kv_type == TensorType::BF16)
                {
                    result = hipFlashAttn_decode_bf16_grouped_request_rows(
                        q_ptr, k_ptr, v_ptr, output_ptr,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        request_count, query_rows, max_kv_len,
                        n_heads, n_kv_heads, head_dim,
                        max_num_splits, device_params, stream_,
                        head_start, gqa_n_rep);
                }
                else if (execution_kv_type == TensorType::Q8_1)
                {
                    const auto &hpol = execution_policy.q81_hadamard;
                    result = hipFlashAttn_decode_q8_1_grouped_request_rows_hadamard(
                        q_ptr, k_ptr, v_ptr, output_ptr,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        request_count, query_rows, max_kv_len,
                        n_heads, n_kv_heads, head_dim,
                        max_num_splits, device_params, stream_,
                        head_start, gqa_n_rep,
                        static_cast<std::uint8_t>(hpol.k_basis),
                        static_cast<std::uint8_t>(hpol.v_basis),
                        hpol.rotary_dim);
                }
                else
                {
                    result = hipFlashAttn_decode_fp32_grouped_request_rows(
                        q_ptr, k_ptr, v_ptr, output_ptr,
                        static_cast<float *>(partial_output_buf_),
                        static_cast<float *>(partial_m_buf_),
                        static_cast<float *>(partial_l_buf_),
                        request_count, query_rows, max_kv_len,
                        n_heads, n_kv_heads, head_dim,
                        max_num_splits, device_params, stream_,
                        head_start, gqa_n_rep);
                }
            }
            if (result != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP32>::compute_device_request_batch_decode_equivalent] Grouped request decode failed"
                          << " requests=" << request_count
                          << " query_rows=" << query_rows
                          << " max_kv_len=" << max_kv_len
                          << " max_num_splits=" << max_num_splits
                          << " kv_type=" << K->dtype_name());
                return false;
            }
            return true;
        }

        WorkspaceRequirements ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::getWorkspaceRequirements(
            int m, int n, int k) const
        {
            const int batch_size = (m > 0) ? m : 1;
            const int n_heads = (n > 0) ? n : 128;     // Max expected heads
            const int head_dim = (k > 0) ? k : 128;    // Max expected head dim
            constexpr int max_kv_len = 4096;
            const attention_workspace::Geometry geometry{
                .compact_query_rows = batch_size,
                .request_count = batch_size,
                .local_query_heads = n_heads,
                // AttentionComputeStage supplies the exact GQA width before
                // publishing the serial-family arena.
                .local_kv_heads = n_heads,
                .head_dim = head_dim,
                .context_rows = max_kv_len,
                .decode_splits = fa2_policy::kMaximumROCmGQADecodeSplits,
                .include_device_params = true,
                .include_fp32_kv_conversion = true,
            };
            WorkspaceRequirements reqs =
                attention_workspace::requirements(geometry);
            const size_t split_done_counter_bytes =
                std::max<size_t>(1u, static_cast<size_t>(batch_size) * static_cast<size_t>(n_heads)) *
                sizeof(unsigned);
            reqs.buffers.emplace_back(
                AttentionWorkspaceBuffers::SPLIT_DONE_COUNTERS,
                split_done_counter_bytes,
                64u,
                /*required=*/true,
                WorkspaceExecutionRegime::Any,
                WorkspaceContentLifetime::SerialGraphFamily);
            const auto *partial_output =
                reqs.find(AttentionWorkspaceBuffers::PARTIAL_OUTPUT);
            const auto *partial_m =
                reqs.find(AttentionWorkspaceBuffers::PARTIAL_M);
            const auto *partial_l =
                reqs.find(AttentionWorkspaceBuffers::PARTIAL_L);
            const size_t kv_convert_bytes =
                attention_workspace::fp32KVConversionBufferBytes(geometry);

            LOG_TRACE("[ROCmFlashAttentionKernelT<FP32>::getWorkspaceRequirements] "
                      << "batch=" << batch_size << " n_heads=" << n_heads << " head_dim=" << head_dim
                      << " num_splits=" << fa2_policy::kMaximumROCmGQADecodeSplits
                      << " max_kv_len=" << max_kv_len
                      << " => partial_output=" << (partial_output->size_bytes / 1024) << "KB"
                      << ", partial_m=" << partial_m->size_bytes << "B"
                      << ", partial_l=" << partial_l->size_bytes << "B"
                      << ", kv_convert(each)=" << (kv_convert_bytes / (1024 * 1024)) << "MB");

            return reqs;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::bindWorkspace(
            DeviceWorkspaceManager *workspace)
        {
            workspace_ = workspace;
            dynamic_attn_device_valid_ = false;
            dynamic_attn_device_derived_ = false;
            clearDeferredDirectCount();
            // Do NOT touch stream_ here: KernelFactory may cache this kernel across
            // stage/test lifetimes where stream_ still holds an already-destroyed
            // hipStream_t until the next bindGPUStream()/prepareGraphLaunch() call.
            if (!workspace ||
                workspace->id() != split_done_counters_initialized_workspace_id_ ||
                workspace->getBuffer(AttentionWorkspaceBuffers::SPLIT_DONE_COUNTERS) !=
                    split_done_counters_initialized_ptr_)
            {
                split_done_counters_initialized_workspace_id_ = 0;
                split_done_counters_initialized_ptr_ = nullptr;
                split_done_counters_initialized_bytes_ = 0;
            }
            if (workspace)
            {
                LOG_TRACE("[ROCmFlashAttentionKernelT<FP32>] Bound workspace manager, entering managed mode");
            }
            else
            {
                LOG_DEBUG("[ROCmFlashAttentionKernelT<FP32>] Unbound workspace, returning to legacy mode");
            }
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::hasWorkspace() const
        {
            return workspace_ != nullptr;
        }

        DeviceWorkspaceManager *ROCmFlashAttentionKernelT<ActivationPrecision::FP32>::getWorkspace() const
        {
            return workspace_;
        }

        // =====================================================================
        // FP16 Specialization Implementation
        // =====================================================================

        ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::ROCmFlashAttentionKernelT(int device_idx)
            : device_idx_(device_idx), stream_(nullptr),
              partial_output_buf_(nullptr), partial_m_buf_(nullptr), partial_l_buf_(nullptr),
              workspace_size_(0), max_splits_(0), workspace_(nullptr), device_ctx_(nullptr)
        {
            if (device_idx < 0)
            {
                throw std::runtime_error(
                    "[ROCmFlashAttentionKernelT<FP16>] Invalid device_idx=" + std::to_string(device_idx) +
                    " — caller must pass explicit device ordinal");
            }
            LOG_DEBUG("[ROCmFlashAttentionKernelT<FP16>] Created for device " << device_idx);
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::ROCmFlashAttentionKernelT(
            IWorkerGPUContext *ctx)
            : stream_(nullptr),
              partial_output_buf_(nullptr), partial_m_buf_(nullptr), partial_l_buf_(nullptr),
              workspace_size_(0), max_splits_(0), workspace_(nullptr), device_ctx_(nullptr)
        {
            if (!ctx)
            {
                throw std::runtime_error(
                    "[ROCmFlashAttentionKernelT<FP16>] Device context is null");
            }

            if (!ctx->isInitialized())
            {
                throw std::runtime_error(
                    "[ROCmFlashAttentionKernelT<FP16>] Device context is not initialized");
            }

            setDeviceContext(ctx);
            device_idx_ = ctx->deviceOrdinal();

            LOG_DEBUG("[ROCmFlashAttentionKernelT<FP16>] Created for device " << device_idx_
                                                                              << "; awaiting explicit execution stream");
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::~ROCmFlashAttentionKernelT()
        {
            freeWorkspace();
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::ROCmFlashAttentionKernelT(
            ROCmFlashAttentionKernelT &&other) noexcept
            : device_idx_(other.device_idx_), stream_(other.stream_),
              partial_output_buf_(other.partial_output_buf_),
              partial_m_buf_(other.partial_m_buf_),
              partial_l_buf_(other.partial_l_buf_),
              workspace_size_(other.workspace_size_),
              max_splits_(other.max_splits_),
              workspace_(other.workspace_),
              device_ctx_(other.device_ctx_)
        {
            other.stream_ = nullptr;
            other.partial_output_buf_ = nullptr;
            other.partial_m_buf_ = nullptr;
            other.partial_l_buf_ = nullptr;
            other.workspace_size_ = 0;
            other.max_splits_ = 0;
            other.workspace_ = nullptr;
            other.device_ctx_ = nullptr;
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::FP16> &
        ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::operator=(
            ROCmFlashAttentionKernelT &&other) noexcept
        {
            if (this != &other)
            {
                freeWorkspace();
                device_idx_ = other.device_idx_;
                stream_ = other.stream_;
                partial_output_buf_ = other.partial_output_buf_;
                partial_m_buf_ = other.partial_m_buf_;
                partial_l_buf_ = other.partial_l_buf_;
                workspace_size_ = other.workspace_size_;
                max_splits_ = other.max_splits_;
                workspace_ = other.workspace_;
                device_ctx_ = other.device_ctx_;

                other.stream_ = nullptr;
                other.partial_output_buf_ = nullptr;
                other.partial_m_buf_ = nullptr;
                other.partial_l_buf_ = nullptr;
                other.workspace_size_ = 0;
                other.max_splits_ = 0;
                other.workspace_ = nullptr;
                other.device_ctx_ = nullptr;
            }
            return *this;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::allocateWorkspace(
            int n_heads, int head_dim, int num_splits)
        {
            // Workspace is now REQUIRED - no legacy allocation path
            if (!validateROCmWorkspaceBinding(workspace_, device_idx_, "ROCmFlashAttentionKernelT<FP16>"))
            {
                partial_output_buf_ = nullptr;
                partial_m_buf_ = nullptr;
                partial_l_buf_ = nullptr;
                return;
            }

            partial_output_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_OUTPUT);
            partial_m_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_M);
            partial_l_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_L);
            max_splits_ = num_splits;
            LOG_DEBUG("[ROCmFlashAttentionKernelT<FP16>] Using managed workspace buffers");
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::freeWorkspace()
        {
            // Workspace buffers are managed externally, just clear pointers
            partial_output_buf_ = nullptr;
            partial_m_buf_ = nullptr;
            partial_l_buf_ = nullptr;
            workspace_size_ = 0;
            max_splits_ = 0;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::compute(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size,
            TensorBase *workspace_scores,
            TensorBase *workspace_buffer,
            TensorBase *workspace_context,
            TensorBase *workspace_mask,
            bool use_bf16,
            const IMPIContext *mpi_ctx,
            int device_idx)
        {
            // FP16 kernel with FP32 interface - convert internally
            // For now, delegate to FP32 implementation
            // TODO: Implement native FP16 path with FP32->FP16 conversion kernels
            LOG_WARN("[ROCmFlashAttentionKernelT<FP16>] Using FP32 fallback - native FP16 not yet implemented");

            (void)workspace_scores;
            (void)workspace_buffer;
            (void)workspace_context;
            (void)use_bf16;
            (void)mpi_ctx;

            int dev = (device_idx >= 0) ? device_idx : device_idx_;

            const float *mask_ptr = nullptr;
            if (workspace_mask)
            {
                mask_ptr = static_cast<const float *>(workspace_mask->gpu_data_ptr());
            }

            // Fall back to FP32 kernel
            return hipFlashAttn_prefill_fa2(
                       Q, K, V, output,
                       1, seq_len, seq_len,
                       n_heads, n_kv_heads, head_dim,
                       causal, window_size, 0,
                       nullptr, mask_ptr,
                       stream_, 0, 0) == 0;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::compute_batch(
            const float *Q, const float *K, const float *V, float *output,
            int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size,
            TensorBase *workspace_scores,
            TensorBase *workspace_buffer,
            TensorBase *workspace_context,
            TensorBase *workspace_mask,
            bool use_bf16,
            const IMPIContext *mpi_ctx,
            int device_idx)
        {
            (void)workspace_scores;
            (void)workspace_buffer;
            (void)workspace_context;
            (void)use_bf16;
            (void)mpi_ctx;

            int dev = (device_idx >= 0) ? device_idx : device_idx_;
            const float *mask_ptr = nullptr;
            if (workspace_mask)
            {
                mask_ptr = static_cast<const float *>(workspace_mask->gpu_data_ptr());
            }

            return hipFlashAttn_prefill_fa2(
                       Q, K, V, output,
                       batch_size, seq_len, seq_len,
                       n_heads, n_kv_heads, head_dim,
                       causal, window_size, 0,
                       nullptr, mask_ptr,
                       stream_, 0, 0) == 0;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::compute_decode(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int position_offset, int device_idx)
        {
            (void)causal;
            (void)position_offset;

            int dev = (device_idx >= 0) ? device_idx : device_idx_;
            if (hipFlashAttn_setDevice(dev) != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<FP16>::compute_decode] Failed to set device " << dev);
                return false;
            }

            const int num_splits =
                selectFlashDecodeSplitEnvelope(kv_len, n_heads, dev);

            allocateWorkspace(n_heads, head_dim, num_splits);

            return hipFlashAttn_decode_fp32(
                       Q, K, V, output,
                       static_cast<float *>(partial_output_buf_),
                       static_cast<float *>(partial_m_buf_),
                       static_cast<float *>(partial_l_buf_),
                       1, kv_len,
                       n_heads, n_kv_heads, head_dim,
                       num_splits, nullptr, stream_, 0, 0) == 0;
        }
        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::apply_typed(
            const uint16_t *Q, const uint16_t *K, const uint16_t *V, uint16_t *output,
            int batch_size, int seq_len, int kv_len,
            int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset,
            int device_idx,
            const attention::AttentionDeviceParams *device_params,
            const float *mask)
        {
            (void)device_params;
            (void)mask;
            // TODO: Implement native FP16 kernel
            // For now, this would require conversion - not implemented
            LOG_ERROR("[ROCmFlashAttentionKernelT<FP16>::apply_typed] Native FP16 not implemented");
            (void)Q;
            (void)K;
            (void)V;
            (void)output;
            (void)batch_size;
            (void)seq_len;
            (void)kv_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)position_offset;
            (void)device_idx;
            return false;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::compute_tensor(
            const ITensor *Q,
            const ITensor *K,
            const ITensor *V,
            ITensor *output,
            int batch_size,
            int seq_len,
            int kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size,
            ITensor *workspace_scores,
            ITensor *workspace_mask,
            const IMPIContext *mpi_ctx,
            int device_idx,
            int head_start,
            int local_n_heads,
            int local_n_kv_heads,
            int gqa_n_rep,
            const attention::AttentionExecutionPolicy &execution_policy,
            const attention::AttentionKVLogicalView &kv_logical_view)
        {
            // TODO: Implement FP16 tensor path
            LOG_ERROR("[ROCmFlashAttentionKernelT<FP16>::compute_tensor] Not implemented");
            (void)Q;
            (void)K;
            (void)V;
            (void)output;
            (void)batch_size;
            (void)seq_len;
            (void)kv_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)workspace_scores;
            (void)workspace_mask;
            (void)mpi_ctx;
            (void)device_idx;
            (void)head_start;
            (void)local_n_heads;
            (void)local_n_kv_heads;
            (void)gqa_n_rep;
            (void)execution_policy;
            (void)kv_logical_view;
            return false;
        }

        // =====================================================================
        // FP16 IWorkspaceConsumer Interface Implementation
        // =====================================================================

        WorkspaceRequirements ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::getWorkspaceRequirements(
            int m, int n, int k) const
        {
            const int batch_size = (m > 0) ? m : 1;
            const int n_heads = (n > 0) ? n : 128;
            const int head_dim = (k > 0) ? k : 128;
            WorkspaceRequirements reqs = attention_workspace::requirements({
                .compact_query_rows = batch_size,
                .request_count = batch_size,
                .local_query_heads = n_heads,
                .local_kv_heads = n_heads,
                .head_dim = head_dim,
                .context_rows = 4096,
                .decode_splits = MAX_FLASH_DECODE_SPLITS,
                .include_device_params = false,
                .include_fp32_kv_conversion = false,
            });
            const auto *partial_output =
                reqs.find(AttentionWorkspaceBuffers::PARTIAL_OUTPUT);

            LOG_DEBUG("[ROCmFlashAttentionKernelT<FP16>::getWorkspaceRequirements] "
                      << "partial_output=" << (partial_output->size_bytes / 1024) << "KB");

            return reqs;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::bindWorkspace(
            DeviceWorkspaceManager *workspace)
        {
            workspace_ = workspace;
            if (workspace)
            {
                LOG_DEBUG("[ROCmFlashAttentionKernelT<FP16>] Bound workspace manager, entering managed mode");
            }
            else
            {
                LOG_DEBUG("[ROCmFlashAttentionKernelT<FP16>] Unbound workspace, returning to legacy mode");
            }
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::hasWorkspace() const
        {
            return workspace_ != nullptr;
        }

        DeviceWorkspaceManager *ROCmFlashAttentionKernelT<ActivationPrecision::FP16>::getWorkspace() const
        {
            return workspace_;
        }

        // =====================================================================
        // BF16 Specialization Implementation
        // =====================================================================

        ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::ROCmFlashAttentionKernelT(int device_idx)
            : device_idx_(device_idx), stream_(nullptr),
              partial_output_buf_(nullptr), partial_m_buf_(nullptr), partial_l_buf_(nullptr),
              workspace_size_(0), max_splits_(0), workspace_(nullptr), device_ctx_(nullptr)
        {
            if (device_idx < 0)
            {
                throw std::runtime_error(
                    "[ROCmFlashAttentionKernelT<BF16>] Invalid device_idx=" + std::to_string(device_idx) +
                    " — caller must pass explicit device ordinal");
            }
            // Note: MI50 has limited BF16 support - may fall back to FP32
            LOG_DEBUG("[ROCmFlashAttentionKernelT<BF16>] Created for device " << device_idx
                                                                              << " (Note: MI50 has limited BF16 support)");
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::ROCmFlashAttentionKernelT(IWorkerGPUContext *ctx)
            : stream_(nullptr),
              partial_output_buf_(nullptr), partial_m_buf_(nullptr), partial_l_buf_(nullptr),
              workspace_size_(0), max_splits_(0), workspace_(nullptr), device_ctx_(nullptr)
        {
            if (!ctx)
            {
                throw std::runtime_error("[ROCmFlashAttentionKernelT<BF16>] Device context is null");
            }
            if (!ctx->isInitialized())
            {
                throw std::runtime_error("[ROCmFlashAttentionKernelT<BF16>] Device context is not initialized");
            }
            setDeviceContext(ctx);
            device_idx_ = ctx->deviceOrdinal();
            // Note: MI50 has limited BF16 support - may fall back to FP32
            LOG_DEBUG("[ROCmFlashAttentionKernelT<BF16>] Created for device " << device_idx_
                                                                              << "; awaiting explicit execution stream"
                                                                              << " (Note: MI50 has limited BF16 support)");
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::~ROCmFlashAttentionKernelT()
        {
            freeWorkspace();
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::ROCmFlashAttentionKernelT(
            ROCmFlashAttentionKernelT &&other) noexcept
            : device_idx_(other.device_idx_), stream_(other.stream_),
              partial_output_buf_(other.partial_output_buf_),
              partial_m_buf_(other.partial_m_buf_),
              partial_l_buf_(other.partial_l_buf_),
              workspace_size_(other.workspace_size_),
              max_splits_(other.max_splits_),
              workspace_(other.workspace_),
              device_ctx_(other.device_ctx_)
        {
            other.stream_ = nullptr;
            other.partial_output_buf_ = nullptr;
            other.partial_m_buf_ = nullptr;
            other.partial_l_buf_ = nullptr;
            other.workspace_size_ = 0;
            other.max_splits_ = 0;
            other.workspace_ = nullptr;
            other.device_ctx_ = nullptr;
        }

        ROCmFlashAttentionKernelT<ActivationPrecision::BF16> &
        ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::operator=(
            ROCmFlashAttentionKernelT &&other) noexcept
        {
            if (this != &other)
            {
                freeWorkspace();
                device_idx_ = other.device_idx_;
                stream_ = other.stream_;
                partial_output_buf_ = other.partial_output_buf_;
                partial_m_buf_ = other.partial_m_buf_;
                partial_l_buf_ = other.partial_l_buf_;
                workspace_size_ = other.workspace_size_;
                max_splits_ = other.max_splits_;
                workspace_ = other.workspace_;
                device_ctx_ = other.device_ctx_;

                other.stream_ = nullptr;
                other.partial_output_buf_ = nullptr;
                other.partial_m_buf_ = nullptr;
                other.partial_l_buf_ = nullptr;
                other.workspace_size_ = 0;
                other.max_splits_ = 0;
                other.workspace_ = nullptr;
                other.device_ctx_ = nullptr;
            }
            return *this;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::allocateWorkspace(
            int n_heads, int head_dim, int num_splits)
        {
            // Workspace is now REQUIRED - no legacy allocation path
            if (!validateROCmWorkspaceBinding(workspace_, device_idx_, "ROCmFlashAttentionKernelT<BF16>"))
            {
                partial_output_buf_ = nullptr;
                partial_m_buf_ = nullptr;
                partial_l_buf_ = nullptr;
                return;
            }

            partial_output_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_OUTPUT);
            partial_m_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_M);
            partial_l_buf_ = workspace_->getBuffer(AttentionWorkspaceBuffers::PARTIAL_L);
            max_splits_ = num_splits;
            LOG_DEBUG("[ROCmFlashAttentionKernelT<BF16>] Using managed workspace buffers");
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::freeWorkspace()
        {
            // Workspace buffers are managed externally, just clear pointers
            partial_output_buf_ = nullptr;
            partial_m_buf_ = nullptr;
            partial_l_buf_ = nullptr;
            workspace_size_ = 0;
            max_splits_ = 0;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::compute(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size,
            TensorBase *workspace_scores,
            TensorBase *workspace_buffer,
            TensorBase *workspace_context,
            TensorBase *workspace_mask,
            bool use_bf16,
            const IMPIContext *mpi_ctx,
            int device_idx)
        {
            // MI50 doesn't have native BF16 support - fall back to FP32
            LOG_WARN("[ROCmFlashAttentionKernelT<BF16>] MI50 lacks BF16 support - using FP32 fallback");

            (void)workspace_scores;
            (void)workspace_buffer;
            (void)workspace_context;
            (void)use_bf16;
            (void)mpi_ctx;

            const float *mask_ptr = nullptr;
            if (workspace_mask)
            {
                mask_ptr = static_cast<const float *>(workspace_mask->gpu_data_ptr());
            }

            return hipFlashAttn_prefill_fa2(
                       Q, K, V, output,
                       1, seq_len, seq_len,
                       n_heads, n_kv_heads, head_dim,
                       causal, window_size, 0,
                       nullptr, mask_ptr,
                       stream_, 0, 0) == 0;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::compute_batch(
            const float *Q, const float *K, const float *V, float *output,
            int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size,
            TensorBase *workspace_scores,
            TensorBase *workspace_buffer,
            TensorBase *workspace_context,
            TensorBase *workspace_mask,
            bool use_bf16,
            const IMPIContext *mpi_ctx,
            int device_idx)
        {
            (void)workspace_scores;
            (void)workspace_buffer;
            (void)workspace_context;
            (void)use_bf16;
            (void)mpi_ctx;

            int dev = (device_idx >= 0) ? device_idx : device_idx_;
            const float *mask_ptr = nullptr;
            if (workspace_mask)
            {
                mask_ptr = static_cast<const float *>(workspace_mask->gpu_data_ptr());
            }

            return hipFlashAttn_prefill_fa2(
                       Q, K, V, output,
                       batch_size, seq_len, seq_len,
                       n_heads, n_kv_heads, head_dim,
                       causal, window_size, 0,
                       nullptr, mask_ptr,
                       stream_, 0, 0) == 0;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::compute_decode(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int position_offset, int device_idx)
        {
            (void)causal;
            (void)position_offset;

            int dev = (device_idx >= 0) ? device_idx : device_idx_;
            if (hipFlashAttn_setDevice(dev) != 0)
            {
                LOG_ERROR("[ROCmFlashAttentionKernelT<BF16>::compute_decode] Failed to set device " << dev);
                return false;
            }

            const int num_splits =
                selectFlashDecodeSplitEnvelope(kv_len, n_heads, dev);

            allocateWorkspace(n_heads, head_dim, num_splits);

            return hipFlashAttn_decode_fp32(
                       Q, K, V, output,
                       static_cast<float *>(partial_output_buf_),
                       static_cast<float *>(partial_m_buf_),
                       static_cast<float *>(partial_l_buf_),
                       1, kv_len,
                       n_heads, n_kv_heads, head_dim,
                       num_splits, nullptr, stream_, 0, 0) == 0;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::apply_typed(
            const uint16_t *Q, const uint16_t *K, const uint16_t *V, uint16_t *output,
            int batch_size, int seq_len, int kv_len,
            int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset,
            int device_idx,
            const attention::AttentionDeviceParams *device_params,
            const float *mask)
        {
            LOG_ERROR("[ROCmFlashAttentionKernelT<BF16>::apply_typed] Native BF16 not supported on MI50");
            (void)device_params;
            (void)mask;
            (void)Q;
            (void)K;
            (void)V;
            (void)output;
            (void)batch_size;
            (void)seq_len;
            (void)kv_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)position_offset;
            (void)device_idx;
            return false;
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::compute_tensor(
            const ITensor *Q,
            const ITensor *K,
            const ITensor *V,
            ITensor *output,
            int batch_size,
            int seq_len,
            int kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size,
            ITensor *workspace_scores,
            ITensor *workspace_mask,
            const IMPIContext *mpi_ctx,
            int device_idx,
            int head_start,
            int local_n_heads,
            int local_n_kv_heads,
            int gqa_n_rep,
            const attention::AttentionExecutionPolicy &execution_policy,
            const attention::AttentionKVLogicalView &kv_logical_view)
        {
            LOG_ERROR("[ROCmFlashAttentionKernelT<BF16>::compute_tensor] Not implemented for MI50");
            (void)Q;
            (void)K;
            (void)V;
            (void)output;
            (void)batch_size;
            (void)seq_len;
            (void)kv_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)workspace_scores;
            (void)workspace_mask;
            (void)mpi_ctx;
            (void)device_idx;
            (void)head_start;
            (void)local_n_heads;
            (void)local_n_kv_heads;
            (void)gqa_n_rep;
            (void)execution_policy;
            (void)kv_logical_view;
            return false;
        }

        // =====================================================================
        // BF16 IWorkspaceConsumer Interface Implementation
        // =====================================================================

        WorkspaceRequirements ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::getWorkspaceRequirements(
            int m, int n, int k) const
        {
            const int batch_size = (m > 0) ? m : 1;
            const int n_heads = (n > 0) ? n : 128;
            const int head_dim = (k > 0) ? k : 128;
            WorkspaceRequirements reqs = attention_workspace::requirements({
                .compact_query_rows = batch_size,
                .request_count = batch_size,
                .local_query_heads = n_heads,
                .local_kv_heads = n_heads,
                .head_dim = head_dim,
                .context_rows = 4096,
                .decode_splits = MAX_FLASH_DECODE_SPLITS,
                .include_device_params = false,
                .include_fp32_kv_conversion = false,
            });
            const auto *partial_output =
                reqs.find(AttentionWorkspaceBuffers::PARTIAL_OUTPUT);

            LOG_DEBUG("[ROCmFlashAttentionKernelT<BF16>::getWorkspaceRequirements] "
                      << "partial_output=" << (partial_output->size_bytes / 1024) << "KB");

            return reqs;
        }

        void ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::bindWorkspace(
            DeviceWorkspaceManager *workspace)
        {
            workspace_ = workspace;
            if (workspace)
            {
                LOG_DEBUG("[ROCmFlashAttentionKernelT<BF16>] Bound workspace manager, entering managed mode");
            }
            else
            {
                LOG_DEBUG("[ROCmFlashAttentionKernelT<BF16>] Unbound workspace, returning to legacy mode");
            }
        }

        bool ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::hasWorkspace() const
        {
            return workspace_ != nullptr;
        }

        DeviceWorkspaceManager *ROCmFlashAttentionKernelT<ActivationPrecision::BF16>::getWorkspace() const
        {
            return workspace_;
        }

    } // namespace rocm
} // namespace llaminar2
