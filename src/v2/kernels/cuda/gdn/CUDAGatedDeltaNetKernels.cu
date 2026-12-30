/**
 * @file CUDAGatedDeltaNetKernels.cu
 * @brief CUDA kernels for Gated Delta Net (GDN) recurrence and short convolution
 *
 * Implements the delta rule linear attention recurrence on GPU:
 *   S_t = exp(g_t) * S_{t-1}
 *   kv = S^T * k
 *   delta = (v - kv) * beta
 *   S += outer(k, delta)
 *   o = S^T * q
 *
 * Kernel owns ALL preprocessing (same as CPU):
 * - Q/K L2 normalization with epsilon added to squared norm
 * - Query scaling by 1/sqrt(d_k)
 * - Gate computation: g = A_log * softplus(alpha + dt_bias)
 * - Beta sigmoid: beta_sig = sigmoid(beta_raw)
 *
 * Each block owns independent columns of one request/head. Eight lanes retain
 * fixed key-row partitions in registers and combine them in serial-decode
 * order. Long prefill double-buffers bounded input tiles in shared memory;
 * prefetch changes memory scheduling, never the causal recurrence or its
 * arithmetic. Persistent state is loaded/committed once per captured launch.
 * The cache binding fixes KeyMajor or ValueMajor state for its entire lifetime;
 * state/snapshot endpoints implement that physical format without conversion.
 * An explicit compile-time compact sink retains actual dense corrections and
 * relative checkpoints; its disabled policy leaves legacy arithmetic unchanged.
 */

#include "kernels/common/ServingDraftTypes.h"
#include "../../common/GatedNormActivation.h"
#include "../ops/CUDAHelpers.cuh"
#include "../../../utils/DebugEnv.h"
#include "kernels/cuda/gemm/CUDADenseK32Activation.cuh"
#include "kernels/common/SeatStateScope.h"
#include "kernels/gdn/GDNDeinterleaveRows.h"
#include "kernels/gdn/GDNInPlaceShortConv.h"
#include "kernels/gdn/GDNMergedRecurrence.h"
#include "kernels/gdn/GDNDenseCompactSnapshots.h"
#include "kernels/gdn/GDNPlanarRecurrence.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace
{ // anonymous namespace to avoid symbol conflicts with ROCm kernels

    // =========================================================================
    // Decode Recurrence Kernel (seq_len=1, one block per head)
    // =========================================================================
    // Decode Recurrence Kernel (seq_len=1, multi-block per head)
    //
    // Optimizations vs V1:
    //   1. Fused decay into per-column loops — eliminates separate decay pass
    //      and one full traversal of the d_k×d_v state matrix
    //   2. Two-pass column processing: Pass 1 reads state (decay+kv), Pass 2
    //      reads+writes (decay+update+output). Saves 50% memory traffic.
    //   3. 2D grid: (n_heads, col_blocks) for better SM utilization
    //      (was 16 blocks / 108 SMs, now 32+ blocks)
    // =========================================================================

    constexpr int kGdnRecurrentThreads = 256;
    constexpr int kGdnRecurrentRowSplit = 8;
    constexpr int kGdnRecurrentColumnsPerBlock =
        kGdnRecurrentThreads / kGdnRecurrentRowSplit;
    constexpr int kGdnPrefillThreads = 128;
    constexpr int kGdnPrefillColumns =
        kGdnPrefillThreads / kGdnRecurrentRowSplit;
    constexpr int kGdnPrefillTileRows = 8;

    /**
     * @brief Return the byte-stable query scale shared by every CUDA GDN regime.
     *
     * CUDA emits different FP32 values for runtime `rsqrtf(128)` and the same
     * expression constant-folded in a `D_K=128` specialization. Query scaling
     * affects outputs without affecting recurrent state, which allowed long
     * prefill to differ from serial decode by several ULPs. Supported GDN key
     * widths therefore use explicit correctly rounded FP32 constants. The host
     * route rejects every other width before launch; the trap makes violating
     * that contract fatal even if a future caller bypasses host validation.
     *
     * @param d_k Runtime key width selected by model topology.
     * @return Exact FP32 value of `1 / sqrt(d_k)` for a supported width.
     */
    __device__ __forceinline__ float cuda_gdn_query_scale(int d_k)
    {
        if (d_k == 64)
            return 0x1p-3f;
        if (d_k == 128)
            return 0x1.6a09e6p-4f;
        asm volatile("trap;");
        return 0.0f;
    }

    /**
     * @brief Start a bounded tile of all next-row recurrence inputs.
     *
     * Vector copies stage complete Q/K rows; scalar copies stage the block's
     * value columns and both gates. Scalar copies deliberately require only
     * float alignment: odd value widths and arbitrary head counts are valid.
     * Issuing a tile ahead amortizes the asynchronous wait and CTA barrier
     * across several causal rows without changing their arithmetic order.
     *
     * The CUDA build requires an SM80-or-newer target, so this is the sole
     * production implementation rather than an architecture-dependent eager
     * alternative.
     *
     * @tparam D_K Compile-time Q/K row width, divisible by four floats.
     * @param stage Exclusive inactive shared tile: Q, K, V, decay, beta.
     * @param Q Preprocessed global query rows.
     * @param K Preprocessed global key rows.
     * @param V Global value rows.
     * @param decay Preprocessed decay gates.
     * @param beta Preprocessed update gates.
     * @param first_row First global row of this tile, including request offset.
     * @param live_rows Number of valid rows in this tile, at most TileRows.
     * @param head Head owned by this CTA.
     * @param n_heads Number of heads in the participant-local tensors.
     * @param d_v Value width; need not be a multiple of the CTA's columns.
     * @param first_column First value column owned by this CTA.
     */
    template <int D_K>
    __device__ __forceinline__ void cuda_gdn_stage_inputs_async(
        float *stage,
        const float *Q, const float *K, const float *V,
        const float *decay, const float *beta,
        int first_row, int live_rows, int head, int n_heads,
        int d_v, int first_column)
    {
        static_assert(D_K % 4 == 0);
        constexpr int tile_rows = kGdnPrefillTileRows;
        constexpr int tile_columns = kGdnPrefillColumns;
        const int tid = static_cast<int>(threadIdx.x);
        float *q_stage = stage;
        float *k_stage = q_stage + tile_rows * D_K;
        float *v_stage = k_stage + tile_rows * D_K;
        float *decay_stage = v_stage + tile_rows * tile_columns;
        float *beta_stage = decay_stage + tile_rows;

        // Keep address-generation temporaries bounded. Unrolling these copies
        // extends their live ranges across register-resident recurrence state
        // and crosses the register-allocation cliff on Ampere.
#pragma unroll 1
        for (int vector_index = tid; vector_index < tile_rows * D_K / 4;
             vector_index += kGdnPrefillThreads)
        {
            const int tile_row = vector_index / (D_K / 4);
            if (tile_row >= live_rows)
                continue;
            const int element = vector_index * 4;
            const int column = element % D_K;
            const int global_element =
                ((first_row + tile_row) * n_heads + head) * D_K + column;
            const uint32_t q_shared = static_cast<uint32_t>(
                __cvta_generic_to_shared(q_stage + element));
            const uint32_t k_shared = static_cast<uint32_t>(
                __cvta_generic_to_shared(k_stage + element));
            asm volatile(
                "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                :
                : "r"(q_shared), "l"(Q + global_element), "r"(16)
                : "memory");
            asm volatile(
                "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                :
                : "r"(k_shared), "l"(K + global_element), "r"(16)
                : "memory");
        }
        // Form global pointers only for live rows/columns. No out-of-bounds
        // address is submitted even for a partial tile or a padded column CTA.
        for (int value_index = tid; value_index < tile_rows * tile_columns;
             value_index += kGdnPrefillThreads)
        {
            const int tile_row = value_index / tile_columns;
            const int column = first_column + value_index % tile_columns;
            if (tile_row < live_rows && column < d_v)
            {
                const uint32_t shared = static_cast<uint32_t>(
                    __cvta_generic_to_shared(v_stage + value_index));
                const float *source = V +
                    ((first_row + tile_row) * n_heads + head) * d_v + column;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                             : : "r"(shared), "l"(source) : "memory");
            }
        }
        if (tid < tile_rows && tid < live_rows)
        {
            const int gate_index = (first_row + tid) * n_heads + head;
            const uint32_t decay_shared = static_cast<uint32_t>(
                __cvta_generic_to_shared(decay_stage + tid));
            const uint32_t beta_shared = static_cast<uint32_t>(
                __cvta_generic_to_shared(beta_stage + tid));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                         : : "r"(decay_shared), "l"(decay + gate_index) : "memory");
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                         : : "r"(beta_shared), "l"(beta + gate_index) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    /**
     * @brief Wait until every input transfer group issued by this lane is done.
     *
     * A following CTA barrier publishes the completed stage to all consumers.
     * Keeping the wait and barrier separate makes the producer/consumer edge
     * explicit and lets recurrence work overlap the in-flight next-tile group.
     */
    __device__ __forceinline__ void cuda_gdn_wait_inputs_async()
    {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }

    using llaminar2::GDNRecurrenceStateLayout;

    /**
     * @brief Address one logical state coordinate in its immutable physical format.
     * @tparam StateLayout Cache-owned matrix format; never inferred from shape.
     * @tparam D_K Exact native key width.
     * @param key Logical key row.
     * @param value Logical value column.
     * @param d_v Native value width, including odd tails.
     * @return Head-local FP32 element offset, with no conversion or mirror.
     */
    template <GDNRecurrenceStateLayout StateLayout, int D_K>
    __device__ __forceinline__ int cuda_gdn_state_offset(int key, int value, int d_v)
    {
        if constexpr (StateLayout == GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
            return value * D_K + key;
        else
            return key * d_v + value;
    }

    /**
     * @brief Load a complete register-owned partition from canonical state.
     * @tparam StateLayout Immutable matrix coordinate authority.
     * @tparam D_K Native key width.
     * @tparam Rows Compile-time partition length, eight or sixteen.
     * @param head Original request/head state base.
     * @param state Exclusive scalarized register partition.
     * @param first_key Original ascending key-partition origin.
     * @param value Valid value column owned by this lane.
     * @param d_v Original value width.
     * @details Value-major rows are contiguous per lane. Aligned production banks
     * use float4 endpoints; raw FP32-only pointers retain exact scalar endpoints.
     * The one base-alignment branch is outside every causal recurrence loop and
     * changes no partition, arithmetic, allocation or supported pointer contract.
     */
    template <GDNRecurrenceStateLayout StateLayout, int D_K, int Rows>
    __device__ __forceinline__ void cuda_gdn_load_state_partition(
        const float* head, float (&state)[Rows], int first_key, int value, int d_v)
    {
        if constexpr (StateLayout == GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
        {
            static_assert(Rows % 4 == 0);
            const float* source = head + value * D_K + first_key;
            if ((reinterpret_cast<std::uintptr_t>(source) & 15u) == 0)
            {
#pragma unroll
                for (int row = 0; row < Rows; row += 4)
                {
                    const float4 packed = *reinterpret_cast<const float4*>(source + row);
                    state[row] = packed.x; state[row + 1] = packed.y;
                    state[row + 2] = packed.z; state[row + 3] = packed.w;
                }
            }
            else
            {
#pragma unroll
                for (int row = 0; row < Rows; ++row) state[row] = source[row];
            }
        }
        else
        {
#pragma unroll
            for (int row = 0; row < Rows; ++row)
                state[row] = head[(first_key + row) * d_v + value];
        }
    }

    /**
     * @brief Commit one complete resident partition without changing arithmetic.
     * @tparam StateLayout Immutable matrix coordinate authority.
     * @tparam D_K Native key width.
     * @tparam Rows Exact compile-time register partition length.
     * @param head Original request/head terminal destination.
     * @param state Register-owned final FP32 values.
     * @param first_key Original ascending key-partition origin.
     * @param value Valid value column owned by this lane.
     * @param d_v Original value width.
     * @details Odd snapshot strides remain separate scalar coordinate stores.
     * This endpoint runs once per launch, including empty-live state preservation.
     */
    template <GDNRecurrenceStateLayout StateLayout, int D_K, int Rows>
    __device__ __forceinline__ void cuda_gdn_store_state_partition(
        float* head, const float (&state)[Rows], int first_key, int value, int d_v)
    {
        if constexpr (StateLayout == GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
        {
            static_assert(Rows % 4 == 0);
            float* destination = head + value * D_K + first_key;
            if ((reinterpret_cast<std::uintptr_t>(destination) & 15u) == 0)
            {
#pragma unroll
                for (int row = 0; row < Rows; row += 4)
                    *reinterpret_cast<float4*>(destination + row) =
                        float4{state[row], state[row + 1], state[row + 2], state[row + 3]};
            }
            else
            {
#pragma unroll
                for (int row = 0; row < Rows; ++row) destination[row] = state[row];
            }
        }
        else
        {
#pragma unroll
            for (int row = 0; row < Rows; ++row)
                head[(first_key + row) * d_v + value] = state[row];
        }
    }

    /** @brief Physical operand coordinates; CUDA arithmetic is layout-independent. */
    enum class CUDAGDNInputLayout { ExpandedPlanar, MergedPostConvolution };

    /** @brief Erased compile-time policy preserving every legacy dense specialization. */
    struct CUDAGDNNoCompactCapture final
    {
        static constexpr bool enabled = false; ///< Erases every compact branch for legacy kernels.
        static constexpr bool word_checkpoints = false; ///< Erased no-sink scheduling property.
        static constexpr bool materialize_terminal = true; ///< Legacy terminal/snapshot stores stay unchanged.
    };

    /** @brief Per-thread borrowed compact sink; no phase or execution-state authority.
     * @tparam MaterializeTerminal True for DenseDestination; false erases every terminal endpoint.
     * @tparam WordCheckpoints Closed compiled address schedule selected by the cold plan.
     * @details Disjoint column/key owners retain the exact values already computed
     * by the original body. Whole-kernel completion orders readers; the header is
     * never a cross-CTA semaphore. observed_rows follows only executed prefix rows.
     */
    template<bool MaterializeTerminal, bool WordCheckpoints>
    struct CUDAGDNDenseCompactCapture final
    {
        static constexpr bool enabled = true; ///< Explicit transaction-only compact capture.
        static constexpr bool word_checkpoints = WordCheckpoints; ///< Exact global function scheduling identity.
        static constexpr bool materialize_terminal = MaterializeTerminal; ///< Erases absent terminal addressing and stores.
        llaminar2::gdn::GDNDenseCompactTransaction transaction; ///< Borrowed immutable capture identity.
        unsigned observed_rows = 0; ///< Register-local count of rows this body actually executes.
        unsigned planned_rows = 0; ///< Device count captured before this request writes any state.
        llaminar2::gdn::GDNDenseRetentionMode retained_mode; ///< Once-selected request-local representation.

        /** @brief Validate and select this request's retention once before the numeric body's cp0 writes.
         * @param captured Immutable cold-admitted transaction and policy.
         * @param live Validated existing device request count; no host mirror or new metadata.
         * @details Wrapper first validates every request count and joins its CTA. The
         * original body visits only active rows, so hooks reuse this selected mode.
         */
        __device__ CUDAGDNDenseCompactCapture(llaminar2::gdn::GDNDenseCompactTransaction captured, int live)
            : transaction(captured), planned_rows(unsigned(live))
        {
            if (!transaction.geometry.retentionForLiveRows(live, retained_mode)) asm volatile("trap;");
        }

        /** @brief Retain only a valid completed row using the once-authenticated representation.
         * @param completed Original body's completed count1..planned_rows.
         * @param slot Reset on failure; immutable full image or relative eight-row checkpoint.
         * @return Whether this completed row owns a matrix image.
         */
        __device__ bool checkpointSlot(unsigned completed, std::size_t &slot) const
        {
            slot = 0;
            if (!completed || completed > planned_rows) return false;
            if (retained_mode == llaminar2::gdn::GDNDenseRetentionMode::FullSnapshots)
            {
                slot = completed;
                return true;
            }
            constexpr auto period = llaminar2::gdn::GDNDenseCompactGeometry::checkpoint_interval;
            if (completed % period) return false;
            slot = completed / period;
            return true;
        }


        /** @return This CTA's immutable transaction-relative head storage. */
        __device__ float *head() const
        {
            return transaction.storage + std::size_t(blockIdx.x) * transaction.geometry.headStrideFloats();
        }

        /** @brief Retain actual resident matrix words; each column/key partition is exclusive.
         * @param checkpoint Relative checkpoint index, including mandatory cp0.
         * @param state Actual resident words from the unchanged dense recurrence.
         * @param row_begin First key coordinate owned by this thread.
         * @param vi Value column, checked by the original body.
         * @param dv Exact value width.
         */
        template<int DK, GDNRecurrenceStateLayout Axes, int N>
        __device__ void checkpoint(unsigned checkpoint, const float (&state)[N], int row_begin, int vi, int dv) const
        {
            float *destination = head() + transaction.geometry.checkpointOffsetFloats() +
                std::size_t(checkpoint) * transaction.geometry.checkpointStrideFloats();
#pragma unroll
            for (int j = 0; j < N; ++j)
                destination[cuda_gdn_state_offset<Axes, DK>(row_begin + j, vi, dv)] = state[j];
        }

        /** @brief Store an already rounded row word beside its original update/readout.
         * @tparam DK Original key width.
         * @tparam Axes Captured matrix axes; neither arithmetic nor ownership changes.
         * @param checkpoint Immutable matrix slot selected before the update loop.
         * @param key Exclusive logical key coordinate owned by this thread.
         * @param vi Exclusive value coordinate guarded by the original body.
         * @param dv Exact value width including tails.
         * @param state Original s_new register word, not a recomputed update.
         * @details One word's address can retire before the next key update;
         * cp0 retains the existing complete-partition store before causal rows.
         */
        template<int DK, GDNRecurrenceStateLayout Axes>
        __device__ __forceinline__ void checkpointWord(unsigned checkpoint, int key, int vi, int dv, float state) const
        {
            float *destination = head() + transaction.geometry.checkpointOffsetFloats() +
                std::size_t(checkpoint) * transaction.geometry.checkpointStrideFloats();
            destination[cuda_gdn_state_offset<Axes, DK>(key, vi, dv)] = state;
        }

        /** @brief Retain normalized K and rounded decay once, without recomputation. */
        template<int DK>
        __device__ void record(unsigned row, const float *key, float decay)
        {
            observed_rows = row + 1;
            if (retained_mode != llaminar2::gdn::GDNDenseRetentionMode::ExactCorrections || blockIdx.y != 0) return;
            float *record = head() + transaction.geometry.recordsOffsetFloats() +
                std::size_t(row) * transaction.geometry.recordStrideFloats();
            for (int k = threadIdx.x; k < DK; k += blockDim.x) record[k] = key[k];
            if (threadIdx.x == 0) record[transaction.geometry.recordDecayOffsetFloats()] = decay;
        }

        /** @brief Store one actual delta per value column; split0 alone owns it. */
        __device__ void correction(unsigned row, int vi, float delta) const
        {
            if (retained_mode != llaminar2::gdn::GDNDenseRetentionMode::ExactCorrections) return;
            head()[transaction.geometry.recordsOffsetFloats() +
                std::size_t(row) * transaction.geometry.recordStrideFloats() +
                transaction.geometry.recordCorrectionOffsetFloats() + vi] = delta;
        }

        /** @brief Publish exact protocol after local work; consumer still requires kernel completion. */
        __device__ void finish() const
        {
            if (blockIdx.y != 0 || threadIdx.x != 0) return;
            float *words = head();
            using G = llaminar2::gdn::GDNDenseCompactGeometry;
            words[G::format_word] = __uint_as_float(std::uint32_t(transaction.encoding));
            words[G::published_rows_word] = __uint_as_float(observed_rows);
            words[G::planned_rows_word] = __uint_as_float(planned_rows);
            words[G::generation_low_word] = __uint_as_float(std::uint32_t(transaction.generation));
            words[G::generation_high_word] = __uint_as_float(std::uint32_t(transaction.generation >> 32));
            words[G::layout_word] = __uint_as_float(std::uint32_t(transaction.layout));
            words[G::arithmetic_word] = __uint_as_float(std::uint32_t(transaction.arithmetic));
            if (transaction.encoding == llaminar2::gdn::GDNDenseCompactEncoding::SplitRetentionV1)
            {
                const auto policy = transaction.geometry.retentionProgram();
                words[G::retention_mode_word] = __uint_as_float(std::uint32_t(retained_mode));
                words[G::retention_program_word] = __uint_as_float(std::uint32_t(policy.mode));
                words[G::compact_min_live_rows_word] = __uint_as_float(policy.compact_min_live_rows);
            }
        }
    };

    /** @brief Keeps what each row does to the state, for serving_drafts::TracedState. The state itself is not written. */
    template <int DK> struct CUDAGDNRowTrace final
    {
        static constexpr bool enabled = true, word_checkpoints = false, materialize_terminal = false;
        float *rows; ///< Of the request and head of this block; a row has all heads.
        int row_floats;

        template <int, GDNRecurrenceStateLayout, int N> __device__ void checkpoint(unsigned, const float (&)[N], int, int, int) const {}
        __device__ bool checkpointSlot(unsigned, std::size_t &) const { return false; }
        __device__ void finish() const {}
        template <int> __device__ void record(unsigned row, const float *key, float decay) const
        {
            if (blockIdx.y) return;
            float *to = rows + static_cast<std::size_t>(row) * row_floats;
            for (int k = threadIdx.x; k < DK; k += blockDim.x) to[k] = key[k];
            if (threadIdx.x == 0) to[DK] = decay;
        }
        __device__ void correction(unsigned row, int vi, float delta) const { rows[static_cast<std::size_t>(row) * row_floats + DK + 1 + vi] = delta; }
    };

    /**
     * @brief Single CUDA numeric body for planar and direct merged recurrence.
     * @tparam D_K Native64/128 key width.
     * @tparam OutOfPlaceState Preserve original live versus speculative state access.
     * @tparam Layout Explicit immutable physical input coordinates.
     * @tparam StateLayout Canonical immutable persistent/snapshot matrix format.
     * @tparam CompactCapture Erased legacy or explicit retained sink; terminal presence is compile-time.
     * @param q Planar Q or the original merged post-convolution row.
     * @param k Planar K; unused for merged coordinates.
     * @param v Planar V; unused for merged coordinates.
     * @param alpha Per-row/head projected alpha.
     * @param beta_raw Per-row/head original beta projection.
     * @param A_log Local-head learned gate scale.
     * @param dt_bias Local-head learned time-step bias.
     * @param output Exclusive original physical output plane.
     * @param initial_state Borrowed canonical live state.
     * @param updated_state Bound Dense destination; absent only for a terminal-false retained sink.
     * @param request_count Independent state-bank count.
     * @param request_seq_len Original physical rows per request.
     * @param n_heads Participant-local value-head count.
     * @param d_v Positive native value width, including partial32-column tiles.
     * @param use_qk_l2norm Original immutable normalization policy.
     * @param effective_seq_len_ptr Borrowed device lengths, or fully active.
     * @param effective_row_idx Existing serial-slice row coordinate.
     * @param state_snapshots Optional bound original post-row state matrix.
     * @param snapshot_stride_floats Original snapshot row stride.
     * @param max_snapshot_rows Original admitted snapshot row envelope.
     * @param merged_key_heads Merged source Q/K heads; unused for planar input.
     * @param global_value_offset Signed modular Q/K head coordinate.
     * @param compact_capture Explicit sink; erased for every legacy wrapper.
     * @details Only input address calculation changes with Layout. CUDA's
     * one-warp norm tree, eight-part ascending reductions, query-scale constants,
     * rounded state arithmetic and all publication barriers remain literal.
     */
    template <int D_K, bool OutOfPlaceState, CUDAGDNInputLayout Layout,
        GDNRecurrenceStateLayout StateLayout = GDNRecurrenceStateLayout::KeyMajorValueContiguous,
        class CompactCapture = CUDAGDNNoCompactCapture>
    __device__ __forceinline__
    void cuda_gdn_recurrent_step_body(
        const float *__restrict__ q,        // [n_heads * d_k]
        const float *__restrict__ k,        // [n_heads * d_k]
        const float *__restrict__ v,        // [n_heads * d_v]
        const float *__restrict__ alpha,    // [n_heads]
        const float *__restrict__ beta_raw, // [n_heads]
        const float *__restrict__ A_log,    // [n_heads]
        const float *__restrict__ dt_bias,  // [n_heads]
        float *__restrict__ output,         // [n_heads * d_v]
        const float *initial_state,
        float *updated_state,
        int request_count, int request_seq_len,
        int n_heads, int d_v,
        bool use_qk_l2norm,
        const int *__restrict__ effective_seq_len_ptr,
        int effective_row_idx,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int merged_key_heads = 0, int global_value_offset = 0,
        CompactCapture compact_capture = {},
        const std::uint32_t *__restrict__ seats = nullptr) // Of each request, or null: request i has state i.
    {
        static_assert(CompactCapture::materialize_terminal || OutOfPlaceState,
            "Retained-only CUDA capture must read its explicit independent initial state");
        const int request_head = blockIdx.x;
        const int request = request_head / n_heads;
        const int h = request_head - request * n_heads;
        if (request >= request_count || h >= n_heads)
            return;

        static_assert(D_K % kGdnRecurrentRowSplit == 0);
        constexpr int kRowsPerSplit = D_K / kGdnRecurrentRowSplit;

        const int tid = threadIdx.x;
        const int split_id = tid / kGdnRecurrentColumnsPerBlock;
        const int column_in_block = tid % kGdnRecurrentColumnsPerBlock;
        const int vi =
            blockIdx.y * kGdnRecurrentColumnsPerBlock + column_in_block;

        // Request-local state persists across every row processed by this block.
        const size_t request_qk_stride =
            static_cast<size_t>(n_heads) * static_cast<size_t>(D_K);
        const size_t request_v_stride =
            static_cast<size_t>(n_heads) * static_cast<size_t>(d_v);
        const size_t request_state_stride =
            static_cast<size_t>(n_heads) * static_cast<size_t>(D_K) *
            static_cast<size_t>(d_v);
        const float *state_source =
            OutOfPlaceState ? initial_state : updated_state;
        const size_t bank = seats ? seats[request] : static_cast<unsigned>(request);
        const float *S_initial =
            state_source + bank * request_state_stride +
            static_cast<size_t>(h) * D_K * d_v;
        float *S_updated = nullptr;
        if constexpr (CompactCapture::materialize_terminal)
        {
            S_updated = updated_state + bank * request_state_stride +
                static_cast<size_t>(h) * D_K * d_v;
        }

        // Shared memory for preprocessed Q and K
        extern __shared__ float smem[];
        float *q_local = smem;                       // [D_K]
        float *k_local = smem + D_K;                 // [D_K]
        float *reduce_kv = smem + 2 * D_K;           // [blockDim.x]
        float *reduce_out = reduce_kv + blockDim.x;  // [blockDim.x]

        const float scale = cuda_gdn_query_scale(D_K);
        __shared__ float warp_sums[1];
        __shared__ float decay_shared;
        __shared__ float beta_shared;
        const int lane_id = tid % 32;
        /*
         * Each lane owns one contiguous state partition. The compile-time
         * extent is essential: nvcc scalarizes this array into registers, so
         * grouped rows reuse live state without local-memory spills.
         */
        float state_rows[kRowsPerSplit];
        const int row_begin = split_id * kRowsPerSplit;
        if (vi < d_v)
        {
            cuda_gdn_load_state_partition<StateLayout, D_K>(
                S_initial, state_rows, row_begin, vi, d_v);
        }
        else
        {
#pragma unroll
            for (int local_row = 0; local_row < kRowsPerSplit; ++local_row)
                state_rows[local_row] = 0.0f;
        }

        if constexpr (CompactCapture::enabled)
        {
            if (vi < d_v)
                compact_capture.template checkpoint<D_K, StateLayout>(0, state_rows, row_begin, vi, d_v);
        }

        // Source ownership is invariant across causal rows. Preserve the full
        // signed addition before modulo, then correct a negative remainder.
        int merged_source_head = 0;
        size_t merged_key_span = 0, merged_row_stride = 0;
        if constexpr (Layout == CUDAGDNInputLayout::MergedPostConvolution)
        {
            merged_source_head = static_cast<int>(
                (std::int64_t{h} + global_value_offset) % merged_key_heads);
            if (merged_source_head < 0)
                merged_source_head += merged_key_heads;
            merged_key_span = static_cast<size_t>(merged_key_heads) * D_K;
            merged_row_stride = 2 * merged_key_span + request_v_stride;
        }

        for (int request_row = 0; request_row < request_seq_len; ++request_row)
        {
            const int flat_row = request * request_seq_len + request_row;
            const float *q_head, *k_head, *v_head;
            if constexpr (Layout == CUDAGDNInputLayout::MergedPostConvolution)
            {
                const float *source =
                    q + static_cast<size_t>(flat_row) * merged_row_stride;
                q_head = source + static_cast<size_t>(merged_source_head) * D_K;
                k_head = source + merged_key_span +
                    static_cast<size_t>(merged_source_head) * D_K;
                v_head = source + 2 * merged_key_span +
                    static_cast<size_t>(h) * d_v;
            }
            else
            {
            q_head =
                q + static_cast<size_t>(flat_row) * request_qk_stride +
                static_cast<size_t>(h) * D_K;
            k_head =
                k + static_cast<size_t>(flat_row) * request_qk_stride +
                static_cast<size_t>(h) * D_K;
            v_head =
                v + static_cast<size_t>(flat_row) * request_v_stride +
                static_cast<size_t>(h) * d_v;
            }
            float *o_head =
                output + static_cast<size_t>(flat_row) * request_v_stride +
                static_cast<size_t>(h) * d_v;

            const int logical_row = effective_row_idx + request_row;
            if (effective_seq_len_ptr &&
                logical_row >= effective_seq_len_ptr[request])
            {
                if (vi < d_v && split_id == 0)
                    o_head[vi] = 0.0f;
                __syncthreads();
                continue;
            }

            // Load and preprocess Q/K exactly as the M=1 scalar route does.
            for (int i = tid; i < D_K; i += blockDim.x)
            {
                q_local[i] = q_head[i];
                k_local[i] = k_head[i];
            }
            __syncthreads();

            if (use_qk_l2norm)
            {
                if (tid < 32)
                {
                    float q_sum = 0.0f;
                    for (int i = tid; i < D_K; i += 32)
                        q_sum += q_local[i] * q_local[i];
                    for (int offset = 16; offset > 0; offset >>= 1)
                    {
                        q_sum +=
                            __shfl_xor_sync(0xFFFFFFFF, q_sum, offset);
                    }
                    if (lane_id == 0)
                        warp_sums[0] = q_sum;
                }
                __syncthreads();
                const float q_inv =
                    scale / sqrtf(warp_sums[0] + 1e-6f);
                for (int i = tid; i < D_K; i += blockDim.x)
                    q_local[i] *= q_inv;
                __syncthreads();

                if (tid < 32)
                {
                    float k_sum = 0.0f;
                    for (int i = tid; i < D_K; i += 32)
                        k_sum += k_local[i] * k_local[i];
                    for (int offset = 16; offset > 0; offset >>= 1)
                    {
                        k_sum +=
                            __shfl_xor_sync(0xFFFFFFFF, k_sum, offset);
                    }
                    if (lane_id == 0)
                        warp_sums[0] = k_sum;
                }
                __syncthreads();
                const float k_inv =
                    1.0f / sqrtf(warp_sums[0] + 1e-6f);
                for (int i = tid; i < D_K; i += blockDim.x)
                    k_local[i] *= k_inv;
                __syncthreads();
            }
            else
            {
                for (int i = tid; i < D_K; i += blockDim.x)
                    q_local[i] *= scale;
                __syncthreads();
            }

            if (tid == 0)
            {
                const size_t gate_index =
                    static_cast<size_t>(flat_row) *
                        static_cast<size_t>(n_heads) +
                    h;
                const float x = alpha[gate_index] + dt_bias[h];
                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                decay_shared = expf(A_log[h] * sp);
                beta_shared =
                    1.0f / (1.0f + expf(-beta_raw[gate_index]));
            }
            __syncthreads();
            const float decay = decay_shared;
            const float beta_h = beta_shared;
            if constexpr (CompactCapture::enabled)
                compact_capture.template record<D_K>(request_row, k_local, decay);

            float partial_kv = 0.0f;
            if (vi < d_v)
            {
#pragma unroll
                for (int local_row = 0;
                     local_row < kRowsPerSplit;
                     ++local_row)
                {
                    const int state_row = row_begin + local_row;
                    state_rows[local_row] *= decay;
                    partial_kv += state_rows[local_row] * k_local[state_row];
                }
            }
            reduce_kv[tid] = partial_kv;
            __syncthreads();

            float delta = 0.0f;
            if (vi < d_v)
            {
                float kv = 0.0f;
#pragma unroll
                for (int split = 0;
                     split < kGdnRecurrentRowSplit;
                     ++split)
                {
                    kv += reduce_kv[
                        column_in_block +
                        split * kGdnRecurrentColumnsPerBlock];
                }
                delta = (v_head[vi] - kv) * beta_h;
            }

            if constexpr (CompactCapture::enabled)
            {
                if (vi < d_v && split_id == 0)
                    compact_capture.correction(request_row, vi, delta);
            }

            // DK128 KeyMajor's sixteen-word checkpoint otherwise extends its
            // store addresses across the numeric loop. Retire each address at
            // its actual s_new while keeping the original arithmetic literal.
            // Other geometries keep their measured lower-pressure partition
            // stores; this is only a compile-time memory scheduling choice.
            constexpr bool interleaved_retention = CompactCapture::enabled && CompactCapture::word_checkpoints;
            std::size_t retained_checkpoint = 0;
            bool retain_checkpoint = false;
            if constexpr (interleaved_retention)
                retain_checkpoint = vi < d_v && compact_capture.checkpointSlot(
                    request_row + 1, retained_checkpoint);

            float partial_out = 0.0f;
            float *snapshot =
                state_snapshots && flat_row < max_snapshot_rows
                    ? state_snapshots +
                          static_cast<size_t>(flat_row) *
                              static_cast<size_t>(snapshot_stride_floats) +
                          static_cast<size_t>(h) * D_K * d_v
                    : nullptr;
            if (vi < d_v)
            {
#pragma unroll
                for (int local_row = 0;
                     local_row < kRowsPerSplit;
                     ++local_row)
                {
                    const int state_row = row_begin + local_row;
                    const float s_new =
                        state_rows[local_row] +
                        k_local[state_row] * delta;
                    state_rows[local_row] = s_new;
                    if (snapshot)
                        snapshot[cuda_gdn_state_offset<StateLayout, D_K>(state_row, vi, d_v)] = s_new;
                    if constexpr (interleaved_retention)
                        if (retain_checkpoint)
                            compact_capture.template checkpointWord<D_K, StateLayout>(
                                retained_checkpoint, state_row, vi, d_v, s_new);
                    partial_out += s_new * q_local[state_row];
                }
            }
            if constexpr (CompactCapture::enabled && !interleaved_retention)
            {
                std::size_t checkpoint = 0;
                if (vi < d_v && compact_capture.checkpointSlot(
                        request_row + 1, checkpoint))
                    compact_capture.template checkpoint<D_K, StateLayout>(
                        checkpoint, state_rows, row_begin, vi, d_v);
            }
            reduce_out[tid] = partial_out;
            __syncthreads();

            if (vi < d_v && split_id == 0)
            {
                float out_vi = 0.0f;
#pragma unroll
                for (int split = 0;
                     split < kGdnRecurrentRowSplit;
                     ++split)
                {
                    out_vi += reduce_out[
                        column_in_block +
                        split * kGdnRecurrentColumnsPerBlock];
                }
                o_head[vi] = out_vi;
            }

            // Shared Q/K and reduction slots belong to exactly one causal row.
            __syncthreads();
        }

        if constexpr (CompactCapture::enabled)
            compact_capture.finish();

        if constexpr (CompactCapture::materialize_terminal)
        {
            const bool terminal_state_is_snapshotted =
                state_snapshots != nullptr &&
                max_snapshot_rows >= request_count * request_seq_len;
            if (vi < d_v && !terminal_state_is_snapshotted)
            {
                cuda_gdn_store_state_partition<StateLayout, D_K>(
                    S_updated, state_rows, row_begin, vi, d_v);
            }
        }
    }

    /**
     * @brief Retain the original planar kernel symbol and launch geometry.
     * @tparam D_K Native key width64/128.
     * @tparam OutOfPlaceState Original alias-sensitive live/speculative state mode.
     * @details Arguments retain the numeric body's documented geometry,
     * ownership and exact-stream lifetime. All original callers remain literal.
     */
    template <int D_K, bool OutOfPlaceState>
    __global__ __launch_bounds__(kGdnRecurrentThreads, 2)
    void cuda_gdn_recurrent_step_kernel(
        const float *__restrict__ q,        // [n_heads * d_k]
        const float *__restrict__ k,        // [n_heads * d_k]
        const float *__restrict__ v,        // [n_heads * d_v]
        const float *__restrict__ alpha,    // [n_heads]
        const float *__restrict__ beta_raw, // [n_heads]
        const float *__restrict__ A_log,    // [n_heads]
        const float *__restrict__ dt_bias,  // [n_heads]
        float *__restrict__ output,         // [n_heads * d_v]
        const float *initial_state,
        float *updated_state,
        int request_count, int request_seq_len,
        int n_heads, int d_v,
        bool use_qk_l2norm,
        const int *__restrict__ effective_seq_len_ptr,
        int effective_row_idx,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        const std::uint32_t *__restrict__ seats)
    {
        cuda_gdn_recurrent_step_body<
            D_K, OutOfPlaceState, CUDAGDNInputLayout::ExpandedPlanar>(
            q, k, v, alpha, beta_raw, A_log, dt_bias, output,
            initial_state, updated_state, request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm, effective_seq_len_ptr,
            effective_row_idx, state_snapshots, snapshot_stride_floats,
            max_snapshot_rows, 0, 0, {}, seats);
    }

    /**
     * @brief Bind the canonical ValueMajor state program to the original CUDA ABI.
     * @tparam D_K Supported key width64/128.
     * @tparam OutOfPlaceState Existing exact live/speculative state alias policy.
     * @details Only state endpoints differ; input coordinates, CUDA norm/order,
     * output ownership, snapshot guards and launch geometry remain unchanged.
     */
    template <int D_K, bool OutOfPlaceState>
    __global__ __launch_bounds__(kGdnRecurrentThreads, 2)
    void cuda_gdn_value_major_recurrent_step_kernel(
        const float *__restrict__ q,        // [n_heads * d_k]
        const float *__restrict__ k,        // [n_heads * d_k]
        const float *__restrict__ v,        // [n_heads * d_v]
        const float *__restrict__ alpha,    // [n_heads]
        const float *__restrict__ beta_raw, // [n_heads]
        const float *__restrict__ A_log,    // [n_heads]
        const float *__restrict__ dt_bias,  // [n_heads]
        float *__restrict__ output,         // [n_heads * d_v]
        const float *initial_state,
        float *updated_state,
        int request_count, int request_seq_len,
        int n_heads, int d_v,
        bool use_qk_l2norm,
        const int *__restrict__ effective_seq_len_ptr,
        int effective_row_idx,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        const std::uint32_t *__restrict__ seats)
    {
        cuda_gdn_recurrent_step_body<
            D_K, OutOfPlaceState, CUDAGDNInputLayout::ExpandedPlanar,
            GDNRecurrenceStateLayout::ValueMajorKeyContiguous>(
            q, k, v, alpha, beta_raw, A_log, dt_bias, output,
            initial_state, updated_state, request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm, effective_seq_len_ptr,
            effective_row_idx, state_snapshots, snapshot_stride_floats,
            max_snapshot_rows, 0, 0, {}, seats);
    }

    /**
     * @brief Capture one direct merged-input CUDA recurrence transaction.
     * @tparam D_K Native key width64/128.
     * @tparam OutOfPlaceState Original alias-sensitive live/speculative state mode.
     * @details Original numeric-body arguments retain their ownership and
     * publication semantics. Final scalars bind source Q/K heads and signed
     * modular offset; the first pointer names the original merged source.
     */
    template <int D_K, bool OutOfPlaceState>
    __global__ __launch_bounds__(kGdnRecurrentThreads, 2)
    void cuda_gdn_merged_recurrent_step_kernel(
        const float *__restrict__ q,        // [n_heads * d_k]
        const float *__restrict__ k,        // [n_heads * d_k]
        const float *__restrict__ v,        // [n_heads * d_v]
        const float *__restrict__ alpha,    // [n_heads]
        const float *__restrict__ beta_raw, // [n_heads]
        const float *__restrict__ A_log,    // [n_heads]
        const float *__restrict__ dt_bias,  // [n_heads]
        float *__restrict__ output,         // [n_heads * d_v]
        const float *initial_state,
        float *updated_state,
        int request_count, int request_seq_len,
        int n_heads, int d_v,
        bool use_qk_l2norm,
        const int *__restrict__ effective_seq_len_ptr,
        int effective_row_idx,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int merged_key_heads, int global_value_offset,
        const std::uint32_t *__restrict__ seats)
    {
        cuda_gdn_recurrent_step_body<
            D_K, OutOfPlaceState, CUDAGDNInputLayout::MergedPostConvolution>(
            q, k, v, alpha, beta_raw, A_log, dt_bias, output,
            initial_state, updated_state, request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm, effective_seq_len_ptr,
            effective_row_idx, state_snapshots, snapshot_stride_floats,
            max_snapshot_rows, merged_key_heads, global_value_offset, {}, seats);
    }

    /**
     * @brief Bind the canonical ValueMajor state program to the original CUDA ABI.
     * @tparam D_K Supported key width64/128.
     * @tparam OutOfPlaceState Existing exact live/speculative state alias policy.
     * @details Only state endpoints differ; input coordinates, CUDA norm/order,
     * output ownership, snapshot guards and launch geometry remain unchanged.
     */
    template <int D_K, bool OutOfPlaceState>
    __global__ __launch_bounds__(kGdnRecurrentThreads, 2)
    void cuda_gdn_value_major_merged_recurrent_step_kernel(
        const float *__restrict__ q,        // [n_heads * d_k]
        const float *__restrict__ k,        // [n_heads * d_k]
        const float *__restrict__ v,        // [n_heads * d_v]
        const float *__restrict__ alpha,    // [n_heads]
        const float *__restrict__ beta_raw, // [n_heads]
        const float *__restrict__ A_log,    // [n_heads]
        const float *__restrict__ dt_bias,  // [n_heads]
        float *__restrict__ output,         // [n_heads * d_v]
        const float *initial_state,
        float *updated_state,
        int request_count, int request_seq_len,
        int n_heads, int d_v,
        bool use_qk_l2norm,
        const int *__restrict__ effective_seq_len_ptr,
        int effective_row_idx,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int merged_key_heads, int global_value_offset,
        const std::uint32_t *__restrict__ seats)
    {
        cuda_gdn_recurrent_step_body<
            D_K, OutOfPlaceState, CUDAGDNInputLayout::MergedPostConvolution,
            GDNRecurrenceStateLayout::ValueMajorKeyContiguous>(
            q, k, v, alpha, beta_raw, A_log, dt_bias, output,
            initial_state, updated_state, request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm, effective_seq_len_ptr,
            effective_row_idx, state_snapshots, snapshot_stride_floats,
            max_snapshot_rows, merged_key_heads, global_value_offset, {}, seats);
    }

    /** @brief The rows of a serving body with drafts, computed like single tokens. The state stays; the trace has what each row does to it. */
    template <int D_K, GDNRecurrenceStateLayout Axes>
    __global__ __launch_bounds__(kGdnRecurrentThreads, 2)
    void cuda_gdn_traced_recurrent_step_kernel(
        const float *__restrict__ merged, const float *__restrict__ alpha, const float *__restrict__ beta_raw, const float *__restrict__ A_log,
        const float *__restrict__ dt_bias, float *__restrict__ output, const float *state, float *__restrict__ trace,
        int request_count, int request_seq_len, int n_heads, int d_v, bool use_qk_l2norm, int merged_key_heads, int global_value_offset,
        const std::uint32_t *__restrict__ seats)
    {
        const int request = blockIdx.x / n_heads, head = blockIdx.x % n_heads, floats = llaminar2::serving_drafts::recurrenceTraceFloats(D_K, d_v);
        const CUDAGDNRowTrace<D_K> rows{trace + (static_cast<std::size_t>(request) * request_seq_len * n_heads + head) * floats, n_heads * floats};
        cuda_gdn_recurrent_step_body<D_K, true, CUDAGDNInputLayout::MergedPostConvolution, Axes>(
            merged, nullptr, nullptr, alpha, beta_raw, A_log, dt_bias, output, state, nullptr, request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm, nullptr, 0, nullptr, 0, 0, merged_key_heads, global_value_offset, rows, seats);
    }

    /**
     * @brief Launch the fixed CUDA GDN recurrence specialization for a graph.
     *
     * GDN key width is model topology, not a hot-path tuning input. Selecting
     * the concrete specialization here makes register ownership and launch
     * geometry part of capture construction. Unknown widths fail immediately;
     * there is no scalar or eager alternate path.
     */
    bool launch_cuda_gdn_recurrent_step(
        const char *caller,
        const float *q,
        const float *k,
        const float *v,
        const float *alpha,
        const float *beta_raw,
        const float *A_log,
        const float *dt_bias,
        float *output,
        const float *initial_state,
        float *updated_state,
        int request_count,
        int request_seq_len,
        int n_heads,
        int d_k,
        int d_v,
        bool use_qk_l2norm,
        const int *effective_seq_len_ptr,
        int effective_row_idx,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        cudaStream_t stream,
        GDNRecurrenceStateLayout state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous)
    {
        if (!llaminar2::validGDNRecurrenceStateLayout(state_layout)) return false;
        const dim3 grid(
            request_count * n_heads,
            (d_v + kGdnRecurrentColumnsPerBlock - 1) /
                kGdnRecurrentColumnsPerBlock);
        const size_t shared_bytes =
            static_cast<size_t>(2 * d_k + 2 * kGdnRecurrentThreads) *
            sizeof(float);

#define LLAMINAR_LAUNCH_CUDA_GDN_RECURRENT(D_K, OUT_OF_PLACE)                  \
    cuda_gdn_recurrent_step_kernel<D_K, OUT_OF_PLACE>                          \
        <<<grid, kGdnRecurrentThreads, shared_bytes, stream>>>(                 \
            q, k, v, alpha, beta_raw, A_log, dt_bias, output,                  \
            initial_state, updated_state,                                      \
            request_count, request_seq_len, n_heads, d_v, use_qk_l2norm,       \
            effective_seq_len_ptr, effective_row_idx, state_snapshots,          \
            snapshot_stride_floats, max_snapshot_rows,                         \
            llaminar2::SeatStateScope::seats())
#define LLAMINAR_LAUNCH_CUDA_GDN_VALUE_RECURRENT(D_K, OUT_OF_PLACE)                  \
    cuda_gdn_value_major_recurrent_step_kernel<D_K, OUT_OF_PLACE>                          \
        <<<grid, kGdnRecurrentThreads, shared_bytes, stream>>>(                 \
            q, k, v, alpha, beta_raw, A_log, dt_bias, output,                  \
            initial_state, updated_state,                                      \
            request_count, request_seq_len, n_heads, d_v, use_qk_l2norm,       \
            effective_seq_len_ptr, effective_row_idx, state_snapshots,          \
            snapshot_stride_floats, max_snapshot_rows,                         \
            llaminar2::SeatStateScope::seats())

        if (state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
        {
        switch (d_k)
        {
        case 64:
            if (initial_state == updated_state)
                LLAMINAR_LAUNCH_CUDA_GDN_RECURRENT(64, false);
            else
                LLAMINAR_LAUNCH_CUDA_GDN_RECURRENT(64, true);
            break;
        case 128:
            if (initial_state == updated_state)
                LLAMINAR_LAUNCH_CUDA_GDN_RECURRENT(128, false);
            else
                LLAMINAR_LAUNCH_CUDA_GDN_RECURRENT(128, true);
            break;
        default:
            fprintf(
                stderr,
                "[%s] unsupported CUDA GDN d_k=%d; capture supports d_k in "
                "{64,128}\n",
                caller,
                d_k);
            return false;
        }

        }
        else
        {
        switch (d_k)
        {
        case 64:
            if (initial_state == updated_state)
                LLAMINAR_LAUNCH_CUDA_GDN_VALUE_RECURRENT(64, false);
            else
                LLAMINAR_LAUNCH_CUDA_GDN_VALUE_RECURRENT(64, true);
            break;
        case 128:
            if (initial_state == updated_state)
                LLAMINAR_LAUNCH_CUDA_GDN_VALUE_RECURRENT(128, false);
            else
                LLAMINAR_LAUNCH_CUDA_GDN_VALUE_RECURRENT(128, true);
            break;
        default:
            fprintf(
                stderr,
                "[%s] unsupported CUDA GDN d_k=%d; capture supports d_k in "
                "{64,128}\n",
                caller,
                d_k);
            return false;
        }

        }
#undef LLAMINAR_LAUNCH_CUDA_GDN_VALUE_RECURRENT
#undef LLAMINAR_LAUNCH_CUDA_GDN_RECURRENT

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[%s] %s\n", caller, cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    // =========================================================================
    // Prefill Recurrence Kernel (seq_len>1, multi-block per head)
    //
    // Optimizations vs V1:
    //   1. 2D grid: dim3(n_heads, col_blocks) — each column block processes
    //      a subset of the d_v columns. Columns are fully independent in the
    //      delta-rule recurrence, so no cross-block sync is needed.
    //   2. Fused recurrence: decay each resident state row exactly once while
    //      accumulating K*S, then update that same resident row and accumulate
    //      Q*S. This is the serial-decode arithmetic schedule.
    //   3. A fixed eight-lane reduction tree owns each output column. D_K is a
    //      template parameter so both supported widths have complete row
    //      coverage and no runtime-width indexing can silently truncate state.
    // =========================================================================

    /**
     * @brief Advance long prefill in exact serial-row order with tiled inputs.
     *
     * One CTA owns a request/head column interval. Its two shared tiles alternate
     * between immutable consumption and asynchronous production; only a tile
     * boundary waits, and that same barrier protects reuse of the former tile.
     * Every state update and eight-part reduction retains the decode schedule.
     * Padded rows publish zero without updating state or touching input memory.
     *
     * @tparam D_K Supported key width, 64 or 128.
     * @tparam StateLayout Canonical immutable persistent/snapshot matrix format.
     * @param Q Canonically preprocessed query rows.
     * @param K Canonically preprocessed key rows.
     * @param V Value rows.
     * @param decay Canonically preprocessed decay gates.
     * @param beta Canonically preprocessed update gates.
     * @param output Per-row value outputs.
     * @param initial_state Request/head initial states; may alias updated_state.
     * @param updated_state Terminal state destination.
     * @param effective_seq_len_ptr Optional device-owned live row counts.
     * @param state_snapshots Optional post-row state destinations.
     * @param snapshot_stride_floats Distance between snapshot rows.
     * @param max_snapshot_rows Snapshot capacity in global rows.
     * @param request_count Independent requests in this launch.
     * @param request_seq_len Physical row capacity per request.
     * @param n_heads Participant-local head count.
     * @param d_v Value columns per head.
     */
    template <int D_K, GDNRecurrenceStateLayout StateLayout>
    __device__ __forceinline__ void cuda_gdn_chunk_forward_body(
        const float *__restrict__ Q,        // [seq_len, n_heads * d_k]
        const float *__restrict__ K,        // [seq_len, n_heads * d_k]
        const float *__restrict__ V,        // [seq_len, n_heads * d_v]
        const float *__restrict__ decay,    // preprocessed [seq_len, n_heads]
        const float *__restrict__ beta,     // preprocessed [seq_len, n_heads]
        float *__restrict__ output,         // [seq_len, n_heads * d_v]
        const float *initial_state,
        float *updated_state,
        const int *__restrict__ effective_seq_len_ptr,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int request_count, int request_seq_len,
        int n_heads, int d_v,
        const std::uint32_t *__restrict__ seats)
    {
        static_assert(D_K % kGdnRecurrentRowSplit == 0);
        const int request = blockIdx.z;
        const int h = blockIdx.x;
        if (request >= request_count || h >= n_heads)
            return;

        const int tid = threadIdx.x;
        const int block_size = blockDim.x;

        // Row-split parallelism: eight lanes collaborate on each column and
        // own disjoint contiguous D_K/8 state rows.  Keep all eight lanes in
        // one warp so their partial sums can be exchanged without shared
        // reduction buffers or CTA-wide barriers. Four columns fit in each
        // warp; four warps own sixteen columns while asynchronous input tiles
        // hide the next rows' global-memory latency.
        constexpr int ROW_SPLIT = kGdnRecurrentRowSplit;
        constexpr int ROWS_PER_SPLIT = D_K / ROW_SPLIT;
        constexpr int COLUMNS_PER_WARP = 32 / ROW_SPLIT;
        const int cols_per_block = block_size / ROW_SPLIT;
        const int lane_id = tid & 31;
        const int warp_id = tid >> 5;
        const int split_id = lane_id / COLUMNS_PER_WARP;
        const int col_in_warp = lane_id % COLUMNS_PER_WARP;
        const int col_in_block =
            warp_id * COLUMNS_PER_WARP + col_in_warp;
        const int vi = blockIdx.y * cols_per_block + col_in_block;

        const int v_stride = n_heads * d_v;

        const int request_row_base = request * request_seq_len;
        const size_t request_state_stride =
            static_cast<size_t>(n_heads) * D_K * d_v;
        const size_t bank = seats ? seats[request] : static_cast<unsigned>(request);
        const float *S_initial = initial_state +
                                 bank * request_state_stride +
                                 static_cast<size_t>(h) * D_K * d_v;
        float *S_updated = updated_state +
                           bank * request_state_stride +
                           static_cast<size_t>(h) * D_K * d_v;

        extern __shared__ float smem[];
        constexpr int tile_rows = kGdnPrefillTileRows;
        constexpr int tile_floats =
            tile_rows * (2 * D_K + kGdnPrefillColumns + 2);
        static_assert(tile_floats % 4 == 0,
                      "Both asynchronous Q/K tiles need 16-byte alignment");

        int effective_seq_len = request_seq_len;
        if (effective_seq_len_ptr)
        {
            const int raw_effective = effective_seq_len_ptr[request];
            effective_seq_len = raw_effective < 0
                                    ? 0
                                    : (raw_effective > request_seq_len
                                           ? request_seq_len
                                           : raw_effective);
        }

        // Keep this thread's recurrence-state slice resident across the entire
        // prefill. The recurrence is sequential in time, but each (head, column,
        // row-split) lane owns the same D_K/8 state rows for every token; loading
        // them once removes hundreds of global-memory passes at bucket sizes.
        const int j_start = split_id * ROWS_PER_SPLIT;
        float sc[ROWS_PER_SPLIT];

        if (vi < d_v)
        {
            cuda_gdn_load_state_partition<StateLayout, D_K>(
                S_initial, sc, j_start, vi, d_v);
        }
        else
        {
#pragma unroll
            for (int j = 0; j < ROWS_PER_SPLIT; ++j)
                sc[j] = 0.0f;
        }

        // Seed once; the inactive tile is then filled while every causal row
        // of the current tile consumes only shared inputs and register state.
        int active_stage = 0;
        if (effective_seq_len > 0)
        {
            cuda_gdn_stage_inputs_async<D_K>(
                smem, Q, K, V, decay, beta, request_row_base,
                min(tile_rows, effective_seq_len), h, n_heads, d_v,
                blockIdx.y * cols_per_block);
            cuda_gdn_wait_inputs_async();
            __syncthreads();
        }

        // Process each timestep sequentially (inherent to recurrence).
        for (int t = 0; t < request_seq_len; t++)
        {
            const int row = request_row_base + t;
            float *o_dst = output + row * v_stride + h * d_v;

            if (t >= effective_seq_len)
            {
                if (vi < d_v && split_id == 0)
                    o_dst[vi] = 0.0f;
                continue;
            }

            const int tile_row = t % tile_rows;
            const int next_stage = active_stage ^ 1;
            const bool has_next_row = t + 1 < effective_seq_len;
            if (tile_row == 0 && t + tile_rows < effective_seq_len)
            {
                cuda_gdn_stage_inputs_async<D_K>(
                    smem + next_stage * tile_floats, Q, K, V, decay, beta,
                    row + tile_rows, min(tile_rows, effective_seq_len - t - tile_rows),
                    h, n_heads, d_v, blockIdx.y * cols_per_block);
            }

            const float *tile = smem + active_stage * tile_floats;
            const float *q_local = tile + tile_row * D_K;
            const float *k_local = tile + tile_rows * D_K + tile_row * D_K;
            const float *v_local = tile + 2 * tile_rows * D_K;
            const float *decay_local = v_local + tile_rows * kGdnPrefillColumns;
            const float *beta_local = decay_local + tile_rows;

            // The mandatory captured preprocessor publishes canonical Q/K and
            // gate values before this kernel. Long recurrence has no second
            // preprocessing regime or hidden scalar path.
            const float decay_h = decay_local[tile_row];
            const float beta_h = beta_local[tile_row];

            float partial_kv = 0.0f;
            if (vi < d_v)
            {
#pragma unroll
                for (int j = 0; j < ROWS_PER_SPLIT; ++j)
                {
                    sc[j] *= decay_h;
                    partial_kv += sc[j] * k_local[j_start + j];
                }
            }
            float kv = 0.0f;
            // Every lane named by the full-warp mask participates, including
            // lanes assigned to a padded tail column.  Their partial is zero,
            // which keeps the exchange valid without changing a real column.
#pragma unroll
            for (int s = 0; s < ROW_SPLIT; ++s)
            {
                // Preserve the historical arithmetic exactly: partition zero
                // is added first and partition seven last.  A tree reduction
                // would be faster-looking but would change rounding and break
                // serial-decode byte equivalence.
                const int source_lane =
                    s * COLUMNS_PER_WARP + col_in_warp;
                kv += __shfl_sync(
                    0xFFFFFFFF,
                    partial_kv,
                    source_lane);
            }

            float delta = 0.0f;
            if (vi < d_v)
            {
                delta = (v_local[tile_row * kGdnPrefillColumns + col_in_block] - kv) * beta_h;
            }

            float partial_out = 0.0f;
            if (vi < d_v)
            {
#pragma unroll
                for (int j = 0; j < ROWS_PER_SPLIT; ++j)
                {
                    sc[j] += k_local[j_start + j] * delta;
                    partial_out += sc[j] * q_local[j_start + j];
                }
            }
            float out_vi = 0.0f;
#pragma unroll
            for (int s = 0; s < ROW_SPLIT; ++s)
            {
                const int source_lane =
                    s * COLUMNS_PER_WARP + col_in_warp;
                out_vi += __shfl_sync(
                    0xFFFFFFFF,
                    partial_out,
                    source_lane);
            }
            if (vi < d_v && split_id == 0)
            {
                o_dst[vi] = out_vi;
            }

            if (state_snapshots &&
                t < effective_seq_len &&
                row < max_snapshot_rows &&
                vi < d_v)
            {
                float *snapshot =
                    state_snapshots +
                    static_cast<size_t>(row) * static_cast<size_t>(snapshot_stride_floats) +
                    static_cast<size_t>(h) * static_cast<size_t>(D_K) * static_cast<size_t>(d_v);
#pragma unroll
                for (int j = 0; j < ROWS_PER_SPLIT; ++j)
                    snapshot[cuda_gdn_state_offset<StateLayout, D_K>(j_start + j, vi, d_v)] = sc[j];
            }
            if (has_next_row && tile_row == tile_rows - 1)
            {
                // Join the next producer and finish all consumers before the
                // old tile can be recycled. No per-row global-memory wait.
                cuda_gdn_wait_inputs_async();
                __syncthreads();
                active_stage = next_stage;
            }
        }

        if (vi < d_v)
        {
            cuda_gdn_store_state_partition<StateLayout, D_K>(
                S_updated, sc, j_start, vi, d_v);
        }
    }

    /**
     * @brief Bind one immutable persistent-state format to tiled CUDA prefill.
     * @tparam D_K Supported key width64/128.
     * @details Retains the original argument ABI, tiled inputs, eight-part fold,
     * live-row guards and exact request/snapshot publication. No conversion.
     */
    template <int D_K>
    __global__ __launch_bounds__(kGdnPrefillThreads, 4) void cuda_gdn_chunk_forward_kernel(
        const float *__restrict__ Q,        // [seq_len, n_heads * d_k]
        const float *__restrict__ K,        // [seq_len, n_heads * d_k]
        const float *__restrict__ V,        // [seq_len, n_heads * d_v]
        const float *__restrict__ decay,    // preprocessed [seq_len, n_heads]
        const float *__restrict__ beta,     // preprocessed [seq_len, n_heads]
        float *__restrict__ output,         // [seq_len, n_heads * d_v]
        const float *initial_state,
        float *updated_state,
        const int *__restrict__ effective_seq_len_ptr,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int request_count, int request_seq_len,
        int n_heads, int d_v,
        const std::uint32_t *__restrict__ seats)
    {
        cuda_gdn_chunk_forward_body<D_K, GDNRecurrenceStateLayout::KeyMajorValueContiguous> (
            Q, K, V, decay, beta, output, initial_state, updated_state,
            effective_seq_len_ptr, state_snapshots, snapshot_stride_floats,
            max_snapshot_rows, request_count, request_seq_len, n_heads, d_v, seats);
    }

    /**
     * @brief Bind one immutable persistent-state format to tiled CUDA prefill.
     * @tparam D_K Supported key width64/128.
     * @details Retains the original argument ABI, tiled inputs, eight-part fold,
     * live-row guards and exact request/snapshot publication. No conversion.
     */
    template <int D_K>
    __global__ __launch_bounds__(kGdnPrefillThreads, 4) void cuda_gdn_value_major_chunk_forward_kernel(
        const float *__restrict__ Q,        // [seq_len, n_heads * d_k]
        const float *__restrict__ K,        // [seq_len, n_heads * d_k]
        const float *__restrict__ V,        // [seq_len, n_heads * d_v]
        const float *__restrict__ decay,    // preprocessed [seq_len, n_heads]
        const float *__restrict__ beta,     // preprocessed [seq_len, n_heads]
        float *__restrict__ output,         // [seq_len, n_heads * d_v]
        const float *initial_state,
        float *updated_state,
        const int *__restrict__ effective_seq_len_ptr,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int request_count, int request_seq_len,
        int n_heads, int d_v,
        const std::uint32_t *__restrict__ seats)
    {
        cuda_gdn_chunk_forward_body<D_K, GDNRecurrenceStateLayout::ValueMajorKeyContiguous> (
            Q, K, V, decay, beta, output, initial_state, updated_state,
            effective_seq_len_ptr, state_snapshots, snapshot_stride_floats,
            max_snapshot_rows, request_count, request_seq_len, n_heads, d_v, seats);
    }

    __global__ void cuda_gdn_prefill_preprocess_kernel(
        const llaminar2::gdn::MergedPrefillSource source,
        float *__restrict__ Q,
        float *__restrict__ K,
        float *__restrict__ alpha,
        float *__restrict__ beta_raw,
        const float *__restrict__ A_log,
        const float *__restrict__ dt_bias,
        const int *__restrict__ effective_seq_lens,
        int request_count, int request_seq_len,
        int n_heads, int d_k,
        bool use_qk_l2norm)
    {
        const int work = blockIdx.x;
        const int h = work % n_heads;
        const int row = work / n_heads;
        const int request = row / request_seq_len;
        const int request_row = row - request * request_seq_len;
        if (request >= request_count || h >= n_heads)
            return;
        if (effective_seq_lens)
        {
            const int raw_effective = effective_seq_lens[request];
            const int effective = raw_effective < 0
                                      ? 0
                                      : (raw_effective > request_seq_len
                                             ? request_seq_len
                                             : raw_effective);
            if (request_row >= effective)
                return;
        }

        if (row >= request_count * request_seq_len)
            return;

        const int tid = threadIdx.x;
        const int block_size = blockDim.x;
        const int qk_stride = n_heads * d_k;
        const float scale = cuda_gdn_query_scale(d_k);

        float *q_head = Q + row * qk_stride + h * d_k;
        float *k_head = K + row * qk_stride + h * d_k;
        const float *q_source = q_head, *k_source = k_head;
        if (source.merged)
        {
            const int key_width = source.key_heads * d_k;
            const float *merged = source.merged +
                static_cast<size_t>(row) * (2 * key_width + n_heads * source.value_width);
            int source_head = (h + source.value_offset) % source.key_heads;
            if (source_head < 0)
                source_head += source.key_heads;
            q_source = merged + source_head * d_k;
            k_source = q_source + key_width;
            const float *v_source = merged + 2 * key_width + h * source.value_width;
            float *v_head = source.value + (static_cast<size_t>(row) * n_heads + h) * source.value_width;
            for (int i = tid; i < source.value_width; i += block_size)
                v_head[i] = v_source[i];
        }

        // Decode uses one fixed warp to reduce D_K. Long prefill must use that
        // same tree so preprocessing does not introduce a batch-size-dependent
        // rounding regime before the recurrent kernel begins.
        __shared__ float norm_sum;
        const int lane_id = tid % 32;

        if (use_qk_l2norm)
        {
            if (tid < 32)
            {
                float q_sum = 0.0f;
                for (int i = lane_id; i < d_k; i += 32)
                {
                    const float qv = q_source[i];
                    q_sum += qv * qv;
                }
                for (int offset = 16; offset > 0; offset >>= 1)
                    q_sum +=
                        __shfl_xor_sync(0xFFFFFFFF, q_sum, offset);
                if (lane_id == 0)
                    norm_sum = q_sum;
            }
            __syncthreads();
            const float q_inv =
                scale / sqrtf(norm_sum + 1e-6f);
            for (int i = tid; i < d_k; i += block_size)
                q_head[i] = q_source[i] * q_inv;
            __syncthreads();

            if (tid < 32)
            {
                float k_sum = 0.0f;
                for (int i = lane_id; i < d_k; i += 32)
                {
                    const float kv = k_source[i];
                    k_sum += kv * kv;
                }
                for (int offset = 16; offset > 0; offset >>= 1)
                    k_sum +=
                        __shfl_xor_sync(0xFFFFFFFF, k_sum, offset);
                if (lane_id == 0)
                    norm_sum = k_sum;
            }
            __syncthreads();
            const float k_inv =
                1.0f / sqrtf(norm_sum + 1e-6f);
            for (int i = tid; i < d_k; i += block_size)
                k_head[i] = k_source[i] * k_inv;
        }
        else
        {
            for (int i = tid; i < d_k; i += block_size)
            {
                q_head[i] = q_source[i] * scale;
                if (source.merged)
                    k_head[i] = k_source[i];
            }
        }

        if (tid == 0)
        {
            const int gate_idx = row * n_heads + h;
            const float x = alpha[gate_idx] + dt_bias[h];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            alpha[gate_idx] = expf(A_log[h] * sp);
            beta_raw[gate_idx] = 1.0f / (1.0f + expf(-beta_raw[gate_idx]));
        }
    }

    // =========================================================================
    // Short Conv1d Kernel - Decode (seq_len=1)
    //
    // One thread per channel, depthwise 1d convolution with SiLU.
    // conv_state[ch, kernel_size-1] stores history for causal convolution.
    // =========================================================================

    __global__ void cuda_short_conv1d_decode_kernel(
        const float *input,  // [channels]
        const float *__restrict__ weight, // [channels, kernel_size]
        const float *__restrict__ bias,   // [channels] or nullptr
        float *output,       // [channels]
        const float *initial_conv_state,
        float *updated_conv_state,
        int channels, int kernel_size,
        bool apply_silu,
        const std::uint32_t *__restrict__ seats)
    {
        if (seats)
        {
            const size_t at = static_cast<size_t>(seats[0]) * channels * (kernel_size - 1);
            initial_conv_state += at;
            updated_conv_state += at;
        }
        int ch = blockIdx.x * blockDim.x + threadIdx.x;
        if (ch >= channels)
            return;

        const int ks_minus1 = kernel_size - 1;

        // Compute convolution FIRST using OLD state, then shift
        // (must compute before shift to avoid overwriting state values)
        float sum = 0.0f;
        for (int k = 0; k < ks_minus1; k++)
            sum += initial_conv_state[ch * ks_minus1 + k] * weight[ch * kernel_size + k];
        // Preserve the raw projection before publishing a possibly aliased output.
        const float raw_input = input[ch];
        sum += raw_input * weight[ch * kernel_size + ks_minus1];

        if (bias)
            sum += bias[ch];

        // Apply SiLU activation
        if (apply_silu)
            sum = sum / (1.0f + expf(-sum));

        output[ch] = sum;

        // Now shift conv_state left by 1, insert new input at the end
        for (int k = 0; k < ks_minus1 - 1; k++)
            updated_conv_state[ch * ks_minus1 + k] =
                initial_conv_state[ch * ks_minus1 + k + 1];
        updated_conv_state[ch * ks_minus1 + ks_minus1 - 1] = raw_input;
    }

    /** @brief Rows that one lane of the prefill convolution computes for its channel. */
    constexpr int kShortConvPrefillRows = 8;

    /**
     * @brief Causal depthwise convolution of a prefill chunk, and the state it leaves behind.
     *
     * A lane owns one channel and kShortConvPrefillRows consecutive rows. Only the
     * first rows of a chunk read the state from before it. The lanes that own them
     * also write the state after the chunk, once they have read the old one, so no
     * other lane can see it change. That needs no second kernel.
     *
     * @pre seq_len > kernel_size - 1, and the first block row holds all rows that
     *      read the old state: kernel_size - 1 <= kShortConvPrefillRows.
     */
    __global__ void cuda_short_conv1d_prefill_kernel(
        const float *__restrict__ input,  // [seq_len, channels]
        const float *__restrict__ weight, // [channels, kernel_size]
        const float *__restrict__ bias,   // [channels] or nullptr
        float *__restrict__ output,       // [seq_len, channels]
        const float *initial_conv_state,
        float *updated_conv_state,
        const int *__restrict__ effective_seq_len_ptr,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int seq_len, int channels, int kernel_size,
        bool apply_silu,
        const std::uint32_t *__restrict__ seats)
    {
        if (seats)
        {
            const size_t at = static_cast<size_t>(seats[0]) * channels * (kernel_size - 1);
            initial_conv_state += at;
            updated_conv_state += at;
        }
        const int ch = blockIdx.x * blockDim.x + threadIdx.x;
        const int ks_minus1 = kernel_size - 1;
        if (ch >= channels)
            return;

        int effective_seq_len = seq_len;
        if (effective_seq_len_ptr)
        {
            const int raw_effective = *effective_seq_len_ptr;
            effective_seq_len = raw_effective < 1 ? 1 : (raw_effective > seq_len ? seq_len : raw_effective);
        }
        const float *initial_state = initial_conv_state ? initial_conv_state + ch * ks_minus1 : nullptr;
        // Row src_t of the history: this chunk, or the state from before it.
        const auto history = [&](int src_t) {
            return src_t >= 0 ? input[src_t * channels + ch] : (initial_state ? initial_state[ks_minus1 + src_t] : 0.0f);
        };

        const int first_row = blockIdx.y * kShortConvPrefillRows;
        for (int t = first_row; t < first_row + kShortConvPrefillRows && t < seq_len; ++t)
        {
            float sum = 0.0f;
            if (t < effective_seq_len)
            {
                for (int k = 0; k < kernel_size; k++)
                    sum += history(t - ks_minus1 + k) * weight[ch * kernel_size + k];
                if (bias)
                    sum += bias[ch];
                if (apply_silu)
                    sum = sum / (1.0f + expf(-sum));
            }
            output[t * channels + ch] = sum;

            if (state_snapshots && t < effective_seq_len && t < max_snapshot_rows)
            {
                float *snapshot =
                    state_snapshots +
                    static_cast<size_t>(t) * static_cast<size_t>(snapshot_stride_floats) +
                    static_cast<size_t>(ch) * static_cast<size_t>(ks_minus1);
                for (int state_idx = 0; state_idx < ks_minus1; ++state_idx)
                    snapshot[state_idx] = history(t - ks_minus1 + 1 + state_idx);
            }
        }

        if (blockIdx.y == 0 && initial_state && updated_conv_state)
        {
            // Ascending order reads each old entry before it is overwritten.
            float *updated_state = updated_conv_state + ch * ks_minus1;
            for (int state_idx = 0; state_idx < ks_minus1; ++state_idx)
                updated_state[state_idx] = history(effective_seq_len - ks_minus1 + state_idx);
        }
    }

    /**
     * @brief Decode-equivalent grouped short-conv kernel for MTP verifier rows.
     *
     * The long-prefill kernel uses a second launch to update live state safely.
     * A verifier already needs every post-row snapshot, so this kernel keeps one
     * lane responsible for a channel, walks the runtime-sized row group in
     * causal order, writes every snapshot, and only then commits the channel's
     * final speculative state. There is one launch for the complete matrix and
     * no host or launch-level row replay.
     */
    template<bool AliasedSnapshot = false, bool AliasedK4 = false>
    __global__ void cuda_short_conv1d_small_m_kernel(
        const float *__restrict__ input,
        const float *__restrict__ weight,
        const float *__restrict__ bias,
        float *__restrict__ output,
        const float *initial_conv_state,
        float *updated_conv_state,
        const int *__restrict__ effective_seq_len_ptr,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int seq_len, int channels, int kernel_size,
        bool apply_silu,
        const std::uint32_t *__restrict__ seats)
    {
        if (seats)
        {
            const size_t at = static_cast<size_t>(seats[0]) * channels * (kernel_size - 1);
            initial_conv_state += at;
            updated_conv_state += at;
        }
        const int ch = blockIdx.x * blockDim.x + threadIdx.x;
        if (ch >= channels)
            return;

        const int ks_minus1 = kernel_size - 1;
        if (ks_minus1 <= 0)
            return;

        int effective_seq_len = seq_len;
        if (effective_seq_len_ptr)
        {
            const int raw_effective = *effective_seq_len_ptr;
            effective_seq_len =
                raw_effective < 1 ? 1 : (raw_effective > seq_len ? seq_len : raw_effective);
        }

        if constexpr (AliasedK4)
        {
            llaminar2::gdn::publishInPlaceShortConvChannel(output, weight, bias,
                initial_conv_state, updated_conv_state, state_snapshots,
                snapshot_stride_floats, max_snapshot_rows, seq_len, effective_seq_len,
                channels, ch, apply_silu);
            return;
        }

        const float *channel_weight =
            weight + static_cast<size_t>(ch) * static_cast<size_t>(kernel_size);
        const float *channel_initial_state =
            initial_conv_state
                ? initial_conv_state + static_cast<size_t>(ch) * static_cast<size_t>(ks_minus1)
                : nullptr;

        // With a complete snapshot matrix, each earlier raw row stays live
        // until its last consumer. Visit aliases back to front and author
        // the immutable raw snapshot before overwriting the current row.
        const float *const original = AliasedSnapshot ? output : input;
        for (int row = 0; row < seq_len; ++row)
        {
            const int t = AliasedSnapshot ? seq_len - 1 - row : row;
            float sum = 0.0f;
            if (t < effective_seq_len)
            {
                for (int k = 0; k < kernel_size; ++k)
                {
                    const int src_t = t - ks_minus1 + k;
                    const float val =
                        (src_t >= 0)
                            ? original[static_cast<size_t>(src_t) * channels + ch]
                            : (channel_initial_state
                                   ? channel_initial_state[ks_minus1 + src_t]
                                   : 0.0f);
                    sum += val * channel_weight[k];
                }

                if (bias)
                    sum += bias[ch];
                if (apply_silu)
                    sum = sum / (1.0f + expf(-sum));
            }

            if (state_snapshots && t < effective_seq_len && t < max_snapshot_rows)
            {
                float *snapshot =
                    state_snapshots +
                    static_cast<size_t>(t) * static_cast<size_t>(snapshot_stride_floats) +
                    static_cast<size_t>(ch) * static_cast<size_t>(ks_minus1);
                for (int state_idx = 0; state_idx < ks_minus1; ++state_idx)
                {
                    const int src_t = t - ks_minus1 + 1 + state_idx;
                    snapshot[state_idx] =
                        (src_t >= 0)
                            ? original[static_cast<size_t>(src_t) * channels + ch]
                            : (channel_initial_state
                                   ? channel_initial_state[ks_minus1 + src_t]
                                   : 0.0f);
                }
            }
            output[static_cast<size_t>(t) * channels + ch] = sum;
        }

        if constexpr (AliasedSnapshot)
            return; // The complete snapshot owns terminal state publication.

        const bool terminal_state_is_snapshotted =
            state_snapshots != nullptr && max_snapshot_rows >= seq_len;
        if (updated_conv_state && !terminal_state_is_snapshotted)
        {
            float *state =
                updated_conv_state + static_cast<size_t>(ch) * static_cast<size_t>(ks_minus1);
            for (int state_idx = 0; state_idx < ks_minus1; ++state_idx)
            {
                const int src_t = effective_seq_len - ks_minus1 + state_idx;
                state[state_idx] =
                    (src_t >= 0 && src_t < effective_seq_len)
                        ? original[static_cast<size_t>(src_t) * channels + ch]
                    : channel_initial_state[ks_minus1 + src_t];
            }
        }
    }

    /**
     * @brief Grouped short-conv for small request-local row groups.
     *
     * One lane owns one `(request, channel)` pair and advances that channel in
     * row order. This preserves the scalar decode accumulation order while a
     * single launch covers the entire request matrix. Padded rows are zeroed,
     * and each request commits state after its own device-resident real length.
     */
    __global__ void cuda_short_conv1d_batched_small_m_kernel(
        const float *__restrict__ input,
        const float *__restrict__ weight,
        const float *__restrict__ bias,
        float *__restrict__ output,
        const float *initial_request_states,
        float *updated_request_states,
        const int *__restrict__ request_seq_lens,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int request_count,
        int request_seq_len,
        int channels,
        int kernel_size,
        bool apply_silu,
        const std::uint32_t *__restrict__ seats,
        float *__restrict__ trace) // Rows that may not count: their input is kept, and the state stays.
    {
        const int ch = blockIdx.x * blockDim.x + threadIdx.x;
        const int request = blockIdx.y;
        if (ch >= channels || request >= request_count)
            return;

        const int ks_minus1 = kernel_size - 1;
        if (ks_minus1 <= 0)
            return;

        const int raw_real_len = request_seq_lens ? request_seq_lens[request] : request_seq_len;
        const int real_len =
            raw_real_len < 0 ? 0 :
            (raw_real_len > request_seq_len ? request_seq_len : raw_real_len);
        const size_t row_base =
            static_cast<size_t>(request) *
            static_cast<size_t>(request_seq_len);
        const size_t element_base = row_base * static_cast<size_t>(channels);
        const size_t state_base =
            static_cast<size_t>(seats ? seats[request] : static_cast<unsigned>(request)) *
            static_cast<size_t>(channels) *
            static_cast<size_t>(ks_minus1);
        const float *channel_initial_state =
            initial_request_states + state_base +
            static_cast<size_t>(ch) * static_cast<size_t>(ks_minus1);
        float *channel_updated_state =
            updated_request_states + state_base +
            static_cast<size_t>(ch) * static_cast<size_t>(ks_minus1);
        const float *channel_weight =
            weight + static_cast<size_t>(ch) * static_cast<size_t>(kernel_size);

        for (int t = 0; t < request_seq_len; ++t)
        {
            float sum = 0.0f;
            if (t < real_len)
            {
                for (int k = 0; k < kernel_size; ++k)
                {
                    const int src_t = t - ks_minus1 + k;
                    const float value =
                        src_t >= 0
                            ? input[element_base +
                                    static_cast<size_t>(src_t) * channels + ch]
                            : channel_initial_state[ks_minus1 + src_t];
                    sum += value * channel_weight[k];
                }
                if (bias)
                    sum += bias[ch];
                if (apply_silu)
                    sum = sum / (1.0f + expf(-sum));
            }
            if (trace) trace[element_base + static_cast<size_t>(t) * channels + ch] = input[element_base + static_cast<size_t>(t) * channels + ch];
            output[element_base + static_cast<size_t>(t) * channels + ch] = sum;

            const int snapshot_row =
                request * request_seq_len + t;
            if (state_snapshots &&
                t < real_len &&
                snapshot_row < max_snapshot_rows)
            {
                float *snapshot =
                    state_snapshots +
                    static_cast<size_t>(snapshot_row) *
                        static_cast<size_t>(snapshot_stride_floats) +
                    static_cast<size_t>(ch) * static_cast<size_t>(ks_minus1);
                for (int state_idx = 0; state_idx < ks_minus1; ++state_idx)
                {
                    const int src_t = t - ks_minus1 + 1 + state_idx;
                    snapshot[state_idx] =
                        src_t >= 0
                            ? input[element_base +
                                    static_cast<size_t>(src_t) * channels + ch]
                            : channel_initial_state[ks_minus1 + src_t];
                }
            }
        }

        const bool terminal_state_is_snapshotted =
            state_snapshots != nullptr &&
            max_snapshot_rows >= request_count * request_seq_len;
        if (!terminal_state_is_snapshotted && !trace)
        {
            for (int state_idx = 0; state_idx < ks_minus1; ++state_idx)
            {
                const int src_t = real_len - ks_minus1 + state_idx;
                channel_updated_state[state_idx] =
                    src_t >= 0 && src_t < real_len
                        ? input[element_base +
                                static_cast<size_t>(src_t) * channels + ch]
                        : channel_initial_state[ks_minus1 + src_t];
            }
        }
    }

    /**
     * @brief Grouped long-prefill convolution over flattened request rows.
     *
     * Every thread computes one `(request, row, channel)` output. Request-local
     * indexing prevents padding or a neighboring request from entering the
     * causal window. State publication is performed by the companion grouped
     * commit kernel after all outputs have stopped reading initial state.
     */
    __global__ void cuda_short_conv1d_batched_prefill_kernel(
        const float *__restrict__ input,
        const float *__restrict__ weight,
        const float *__restrict__ bias,
        float *__restrict__ output,
        const float *__restrict__ request_states,
        const int *__restrict__ request_seq_lens,
        float *__restrict__ state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int request_count,
        int request_seq_len,
        int channels,
        int kernel_size,
        bool apply_silu)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int request_elements = request_seq_len * channels;
        const int total = request_count * request_elements;
        if (idx >= total)
            return;

        const int request = idx / request_elements;
        const int request_element = idx - request * request_elements;
        const int t = request_element / channels;
        const int ch = request_element - t * channels;
        const int ks_minus1 = kernel_size - 1;
        const int raw_real_len = request_seq_lens[request];
        const int real_len =
            raw_real_len < 0 ? 0 :
            (raw_real_len > request_seq_len ? request_seq_len : raw_real_len);
        const size_t row_base =
            static_cast<size_t>(request) *
            static_cast<size_t>(request_seq_len);
        const size_t element_base = row_base * static_cast<size_t>(channels);
        const float *channel_state =
            request_states +
            static_cast<size_t>(request) * channels * ks_minus1 +
            static_cast<size_t>(ch) * ks_minus1;

        float sum = 0.0f;
        if (t < real_len)
        {
            for (int k = 0; k < kernel_size; ++k)
            {
                const int src_t = t - ks_minus1 + k;
                const float value =
                    src_t >= 0
                        ? input[element_base +
                                static_cast<size_t>(src_t) * channels + ch]
                        : channel_state[ks_minus1 + src_t];
                sum += value * weight[ch * kernel_size + k];
            }
            if (bias)
                sum += bias[ch];
            if (apply_silu)
                sum = sum / (1.0f + expf(-sum));
        }
        output[element_base + static_cast<size_t>(t) * channels + ch] = sum;

        const int snapshot_row = request * request_seq_len + t;
        if (state_snapshots &&
            t < real_len &&
            snapshot_row < max_snapshot_rows)
        {
            float *snapshot =
                state_snapshots +
                static_cast<size_t>(snapshot_row) *
                    static_cast<size_t>(snapshot_stride_floats) +
                static_cast<size_t>(ch) * static_cast<size_t>(ks_minus1);
            for (int state_idx = 0; state_idx < ks_minus1; ++state_idx)
            {
                const int src_t = t - ks_minus1 + 1 + state_idx;
                snapshot[state_idx] =
                    src_t >= 0
                        ? input[element_base +
                                static_cast<size_t>(src_t) * channels + ch]
                        : channel_state[ks_minus1 + src_t];
            }
        }
    }

    /** @brief Commit each request's terminal real-row convolution state. */
    __global__ void cuda_short_conv1d_batched_state_update_kernel(
        const float *__restrict__ input,
        const float *initial_request_states,
        float *updated_request_states,
        const int *__restrict__ request_seq_lens,
        int request_count,
        int request_seq_len,
        int channels,
        int kernel_size)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = request_count * channels;
        if (idx >= total)
            return;

        const int request = idx / channels;
        const int ch = idx - request * channels;
        const int ks_minus1 = kernel_size - 1;
        if (ks_minus1 <= 0)
            return;
        const int raw_real_len = request_seq_lens[request];
        const int real_len =
            raw_real_len < 0 ? 0 :
            (raw_real_len > request_seq_len ? request_seq_len : raw_real_len);
        const size_t element_base =
            static_cast<size_t>(request) *
            static_cast<size_t>(request_seq_len) *
            static_cast<size_t>(channels);
        const float *channel_initial_state =
            initial_request_states +
            static_cast<size_t>(request) * channels * ks_minus1 +
            static_cast<size_t>(ch) * ks_minus1;
        float *channel_updated_state =
            updated_request_states +
            static_cast<size_t>(request) * channels * ks_minus1 +
            static_cast<size_t>(ch) * ks_minus1;

        for (int state_idx = 0; state_idx < ks_minus1; ++state_idx)
        {
            const int src_t = real_len - ks_minus1 + state_idx;
            channel_updated_state[state_idx] =
                src_t >= 0 && src_t < real_len
                    ? input[element_base +
                            static_cast<size_t>(src_t) * channels + ch]
                    : channel_initial_state[ks_minus1 + src_t];
        }
    }

    // =========================================================================
    // GatedRMSNorm Kernel
    //
    // output[i] = RMSNorm(input, gamma)[i] * gate_act[i]
    // where the declared activation is Identity, SiLU or sigmoid, after normalization
    //
    // V2: Cooperative block design — one block per (seq, group) pair.
    // Threads within a block cooperate on the norm_dim reduction via warp shuffle.
    // Eliminates the V1 problem of 1 thread per (seq, group) which only used
    // 20 threads at decode time.
    // =========================================================================

    /** @brief Normalize one immutable group and apply its declared gate activation.
     * @details A single scalar retains each lane's first value, covering the
     * model's 128-wide groups without private arrays. Wider groups reread their
     * later coalesced elements after the fixed reduction; arithmetic is unchanged
     * and no runtime-indexed local array imposes a hidden maximum group width.
     */
    template <bool PublishQ8>
    __global__ void cuda_gated_rmsnorm_kernel(
        const float *__restrict__ input,
        const float *__restrict__ gate,
        const float *__restrict__ gamma,
        float *__restrict__ output,
        int total_work,   // seq_len * n_groups
        int n_groups,     // number of norm groups per row (d_model / norm_dim)
        int norm_dim,     // normalization dimension
        int d_model,      // full model dimension
        int gamma_period, // gamma cycling period
        float eps,
        bool subtract_one,
        llaminar2::GatedNormActivation gate_activation,
        llaminar2::ActivationQ8Target q8) // INT8 form of output for the next projection
    {
        int work_idx = blockIdx.x;
        if (work_idx >= total_work)
            return;

        const int tid = threadIdx.x;
        const int block_size = blockDim.x;

        int t = work_idx / n_groups;
        int g = work_idx % n_groups;
        int offset = t * d_model + g * norm_dim;

        // One actual scalar stays in registers; dynamic arrays can become
        // private-memory traffic even when the common group has one value/lane.
        float first_value = 0.0f;
        int elems_per_thread = (norm_dim + block_size - 1) / block_size;

        float sum_sq = 0.0f;
        for (int e = 0; e < elems_per_thread; e++)
        {
            int j = tid + e * block_size;
            float v = 0.0f;
            if (j < norm_dim)
            {
                v = input[offset + j];
                sum_sq += v * v;
            }
            if (e == 0)
                first_value = v;
        }

        // Warp-level reduction (32-wide warps)
        for (int off = 16; off > 0; off >>= 1)
            sum_sq += __shfl_xor_sync(0xFFFFFFFF, sum_sq, off);

        // Cross-warp reduction via shared memory
        __shared__ float warp_sums[32]; // max 1024 threads = 32 warps
        int warp_id = tid / 32;
        int lane_id = tid % 32;
        int num_warps = (block_size + 31) / 32;
        if (lane_id == 0)
            warp_sums[warp_id] = sum_sq;
        __syncthreads();
        if (tid == 0)
        {
            float total = 0.0f;
            for (int w = 0; w < num_warps; w++)
                total += warp_sums[w];
            warp_sums[0] = total;
        }
        __syncthreads();
        float inv_rms = rsqrtf(warp_sums[0] / (float)norm_dim + eps);

        // ── Pass 2: Normalize, apply gamma, multiply by gate (from registers) ──
        for (int e = 0; e < elems_per_thread; e++)
        {
            int j = tid + e * block_size;
            if (j < norm_dim)
            {
                float normalized = (e == 0 ? first_value : input[offset + j]) * inv_rms;
                int gamma_idx = j % gamma_period;
                float gamma_eff = subtract_one ? (1.0f + gamma[gamma_idx]) : gamma[gamma_idx];
                float gate_val = gate[offset + j];
                float gate_act;
                if (gate_activation == llaminar2::GatedNormActivation::SiLU)
                    gate_act = gate_val / (1.0f + expf(-gate_val));
                else if (gate_activation == llaminar2::GatedNormActivation::Sigmoid)
                    gate_act = 1.0f / (1.0f + expf(-gate_val));
                else
                    gate_act = gate_val;
                const float value = normalized * gamma_eff * gate_act;
                output[offset + j] = value;
                if constexpr (PublishQ8)
                    llaminar2::cuda::retained_projection::publishDenseK32Warp(
                        q8, value, t, g * norm_dim + j - lane_id, static_cast<unsigned>(lane_id));
            }
        }
    }

    // =========================================================================
    // AttentionOutputGate Kernel
    //
    // output[i] = sigmoid(gate[i]) * input[i]
    // =========================================================================

    template <bool PublishQ8>
    __global__ void cuda_attention_output_gate_kernel(
        const float *__restrict__ input,
        const float *__restrict__ gate,
        float *__restrict__ output,
        int size,
        llaminar2::ActivationQ8Target q8) // INT8 form of output for the next projection
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size)
        {
            float sig = 1.0f / (1.0f + expf(-gate[idx]));
            const float value = sig * input[idx];
            output[idx] = value;
            if constexpr (PublishQ8)
            {
                const int lane = threadIdx.x & 31, first = idx - lane;
                llaminar2::cuda::retained_projection::publishDenseK32Warp(
                    q8, value, first / q8.columns, first % q8.columns, static_cast<unsigned>(lane));
            }
        }
    }

} // anonymous namespace (kernel functions)

// =========================================================================
// QKV Deinterleave Kernel (for merged QKV buffer on device)
// =========================================================================

namespace
{

    /**
     * Deinterleave merged QKV buffer into separate contiguous Q, K, V arrays.
     *
     * Merged layout per row t: [Q0..Q_{q_src_dim-1} | K0..K_{k_src_dim-1} | V0..V_{v_dim-1}]
     * stride = q_src_dim + k_src_dim + v_dim
     *
     * Output Q/K: [seq_len, n_v_heads * d_k], V: [seq_len, n_v_heads * d_v]
     * Head mapping:
     *   k_head_for_v_head_j = (j + global_v_offset) % n_k_heads
     */
    __global__ void cuda_gdn_deinterleave_qkv_kernel(
        const float *__restrict__ merged,
        float *__restrict__ out_q,
        float *__restrict__ out_k,
        float *__restrict__ out_v,
        llaminar2::DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
        int d_k, int d_v, int global_v_offset)
    {
        llaminar2::gdnDeinterleaveLiveRows(merged, out_q, out_k, out_v,
            rows, n_k_heads, n_v_heads, d_k, d_v, global_v_offset);
    }

    /**
     * Copy one captured verifier state row selected by a device scalar.
     *
     * This is intentionally tiny and graph-capturable: the row selector is read
     * on the same stream as verifier outcome publication, so no D2H row-index
     * synchronization is needed before restoring GDN/short-conv live state.
     */
    __global__ void cuda_gdn_copy_capture_row_from_device_index_kernel(
        float *__restrict__ dst,
        const float *__restrict__ capture,
        const int *__restrict__ row_index,
        int rows,
        int state_size)
    {
        if (!dst || !capture || !row_index || rows <= 0 || state_size <= 0)
            return;
        const int row = *row_index;
        if (row < 0 || row >= rows)
            return;

        const float *src =
            capture + static_cast<size_t>(row) * static_cast<size_t>(state_size);
        const int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x;
             i < state_size;
             i += stride)
        {
            dst[i] = src[i];
        }
    }

    /**
     * @brief Copy one accepted verifier state row into each request live slot.
     *
     * Row indices are already device-resident speculative metadata. Negative
     * row indices mean "no accepted row for this request", so the live slot is
     * left untouched. The capture buffer uses the flat verifier-row namespace
     * shared by the transaction metadata.
     */
    __global__ void cuda_gdn_copy_capture_rows_from_device_indices_kernel(
        float *__restrict__ dst,
        const float *__restrict__ capture,
        const int *__restrict__ row_indices,
        int request_count,
        int row_index_stride,
        int request_row_width,
        int rows,
        int state_size)
    {
        if (!dst || !capture || !row_indices ||
            request_count <= 0 || row_index_stride <= 0 ||
            rows <= 0 || state_size <= 0)
        {
            return;
        }

        const int total = request_count * state_size;
        const int stride = blockDim.x * gridDim.x;
        for (int linear = blockIdx.x * blockDim.x + threadIdx.x;
             linear < total;
             linear += stride)
        {
            const int request = linear / state_size;
            const int state_offset = linear - request * state_size;
            const int metadata_value = row_indices[request * row_index_stride];
            // A terminal length is request-local. Flattening zero first would
            // select the preceding request's last snapshot for request > 0.
            // Leave empty requests untouched, as negative explicit indices do.
            if (request_row_width > 0 && metadata_value == 0)
                continue;
            const int row =
                request_row_width > 0
                    ? request * request_row_width + metadata_value - 1
                    : metadata_value;
            if (row < 0 || row >= rows)
                continue;
            dst[linear] =
                capture[static_cast<size_t>(row) * static_cast<size_t>(state_size) +
                        static_cast<size_t>(state_offset)];
        }
    }

    /**
     * @brief Convert rank-major allgather output to modulo-linked group order.
     *
     * Prefix groups describe Q and K when present. Value groups are one group
     * per modulo repeat. Every group is uniformly partitioned by key-head
     * ownership, so each output element resolves to exactly one participant
     * and one participant-local offset without a lookup table.
     */
    __global__ void cuda_gdn_reassemble_modulo_linked_state_kernel(
        const float *__restrict__ gathered,
        float *__restrict__ full,
        int degree,
        int global_key_heads,
        int repeat_factor,
        int key_elements_per_head,
        int value_elements_per_head,
        int prefix_group_count)
    {
        if (!gathered || !full ||
            degree <= 0 || global_key_heads <= 0 ||
            global_key_heads % degree != 0 || repeat_factor <= 0 ||
            key_elements_per_head < 0 || value_elements_per_head <= 0 ||
            prefix_group_count < 0)
        {
            return;
        }

        const int local_key_heads = global_key_heads / degree;
        const int local_key_group =
            local_key_heads * key_elements_per_head;
        const int full_key_group =
            global_key_heads * key_elements_per_head;
        const int local_value_group =
            local_key_heads * value_elements_per_head;
        const int full_value_group =
            global_key_heads * value_elements_per_head;
        const int local_prefix = prefix_group_count * local_key_group;
        const int full_prefix = prefix_group_count * full_key_group;
        const int local_state_size =
            local_prefix + repeat_factor * local_value_group;
        const int full_state_size =
            full_prefix + repeat_factor * full_value_group;
        const int stride = blockDim.x * gridDim.x;
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
             idx < full_state_size;
             idx += stride)
        {
            int participant = 0;
            int participant_offset = 0;
            if (idx < full_prefix)
            {
                const int group = idx / full_key_group;
                const int within_group = idx - group * full_key_group;
                participant = within_group / local_key_group;
                participant_offset =
                    group * local_key_group + within_group % local_key_group;
            }
            else
            {
                const int value_offset = idx - full_prefix;
                const int repeat = value_offset / full_value_group;
                const int within_group =
                    value_offset - repeat * full_value_group;
                participant = within_group / local_value_group;
                participant_offset =
                    local_prefix + repeat * local_value_group +
                    within_group % local_value_group;
            }
            full[idx] = gathered[
                static_cast<size_t>(participant) *
                    static_cast<size_t>(local_state_size) +
                static_cast<size_t>(participant_offset)];
        }
    }

} // anonymous namespace (deinterleave kernel)

// =========================================================================
// GPU transfer helpers (called from headers via extern "C")
// =========================================================================

extern "C"
{

    void cudaGDN_gpu_memset_zero(float *ptr, size_t count)
    {
        if (ptr && count > 0)
            cudaMemset(ptr, 0, count * sizeof(float));
    }

    void cudaGDN_gpu_memset_zero_async(float *ptr, size_t count, void *stream)
    {
        if (ptr && count > 0)
            cudaMemsetAsync(ptr, 0, count * sizeof(float), (cudaStream_t)stream);
    }

    void cudaGDN_gpu_set_device(int ordinal)
    {
        cudaSetDevice(ordinal);
    }

    void cudaGDN_gpu_memcpy(float *dst, const float *src, size_t count)
    {
        cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyDefault);
    }

    void cudaGDN_gpu_memcpy_async(float *dst, const float *src, size_t count, void *stream)
    {
        cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyDefault, (cudaStream_t)stream);
    }

    void cudaGDN_gpu_memcpy_d2h(float *host_dst, const float *device_src, size_t count)
    {
        cudaMemcpy(host_dst, device_src, count * sizeof(float), cudaMemcpyDeviceToHost);
    }

    void cudaGDN_gpu_memcpy_d2h_async(float *host_dst, const float *device_src, size_t count, void *stream)
    {
        cudaMemcpyAsync(host_dst, device_src, count * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t)stream);
    }

    void cudaGDN_stream_synchronize(void *stream)
    {
        cudaStreamSynchronize((cudaStream_t)stream);
    }

    bool cudaGDN_gpu_copy_capture_row_from_device_index(
        float *dst,
        const float *capture,
        const int *device_row_index,
        int rows,
        int state_size,
        int device_idx,
        void *stream)
    {
        if (!dst || !capture || !device_row_index ||
            rows <= 0 || state_size <= 0 || !stream)
        {
            return false;
        }

        cudaSetDevice(device_idx);
        constexpr int threads = 256;
        int blocks = (state_size + threads - 1) / threads;
        if (blocks < 1)
            blocks = 1;
        if (blocks > 1024)
            blocks = 1024;
        cuda_gdn_copy_capture_row_from_device_index_kernel<<<
            blocks,
            threads,
            0,
            (cudaStream_t)stream>>>(
            dst,
            capture,
            device_row_index,
            rows,
            state_size);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr,
                    "[cudaGDN_gpu_copy_capture_row_from_device_index] %s\n",
                    cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool cudaGDN_gpu_copy_capture_rows_from_device_indices(
        float *dst,
        const float *capture,
        const int *device_row_indices,
        int request_count,
        int row_index_stride,
        int rows,
        int state_size,
        int device_idx,
        void *stream)
    {
        if (!dst || !capture || !device_row_indices ||
            request_count <= 0 || row_index_stride <= 0 ||
            rows <= 0 || state_size <= 0 || !stream)
        {
            return false;
        }

        cudaSetDevice(device_idx);
        constexpr int threads = 256;
        int blocks = ((request_count * state_size) + threads - 1) / threads;
        if (blocks < 1)
            blocks = 1;
        if (blocks > 1024)
            blocks = 1024;
        cuda_gdn_copy_capture_rows_from_device_indices_kernel<<<
            blocks,
            threads,
            0,
            (cudaStream_t)stream>>>(
            dst,
            capture,
            device_row_indices,
            request_count,
            row_index_stride,
            /*request_row_width=*/0,
            rows,
            state_size);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr,
                    "[cudaGDN_gpu_copy_capture_rows_from_device_indices] %s\n",
                    cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool cudaGDN_gpu_copy_capture_terminal_rows_from_device_lengths(
        float *dst,
        const float *capture,
        const int *device_request_seq_lens,
        int request_count,
        int request_row_width,
        int rows,
        int state_size,
        int device_idx,
        void *stream)
    {
        if (!dst || !capture || !device_request_seq_lens ||
            request_count <= 0 || request_row_width <= 0 ||
            rows < request_count * request_row_width ||
            state_size <= 0 || !stream)
        {
            return false;
        }

        cudaSetDevice(device_idx);
        constexpr int threads = 256;
        int blocks = ((request_count * state_size) + threads - 1) / threads;
        blocks = std::max(1, std::min(blocks, 1024));
        cuda_gdn_copy_capture_rows_from_device_indices_kernel<<<
            blocks,
            threads,
            0,
            static_cast<cudaStream_t>(stream)>>>(
            dst,
            capture,
            device_request_seq_lens,
            request_count,
            /*row_index_stride=*/1,
            request_row_width,
            rows,
            state_size);
        const cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess)
        {
            fprintf(stderr,
                    "[cudaGDN_gpu_copy_capture_terminal_rows_from_device_lengths] %s\n",
                    cudaGetErrorString(error));
            return false;
        }
        return true;
    }

    bool cudaGDN_reassemble_modulo_linked_state(
        const float *gathered,
        float *full,
        int degree,
        int global_key_heads,
        int global_value_heads,
        int key_elements_per_head,
        int value_elements_per_head,
        int prefix_group_count,
        int device_idx,
        void *stream)
    {
        if (!gathered || !full || !stream ||
            degree <= 0 || global_key_heads <= 0 ||
            global_value_heads <= 0 ||
            global_key_heads % degree != 0 ||
            global_value_heads % global_key_heads != 0 ||
            (prefix_group_count != 0 && prefix_group_count != 2) ||
            (prefix_group_count > 0 && key_elements_per_head <= 0) ||
            value_elements_per_head <= 0)
        {
            return false;
        }

        const long long full_state_size_wide =
            static_cast<long long>(prefix_group_count) * global_key_heads *
                key_elements_per_head +
            static_cast<long long>(global_value_heads) *
                value_elements_per_head;
        if (full_state_size_wide <= 0 ||
            full_state_size_wide > std::numeric_limits<int>::max())
        {
            return false;
        }

        cudaError_t set_err = cudaSetDevice(device_idx);
        if (set_err != cudaSuccess)
        {
            fprintf(stderr,
                    "[cudaGDN_reassemble_modulo_linked_state] cudaSetDevice(%d) failed: %s\n",
                    device_idx,
                    cudaGetErrorString(set_err));
            return false;
        }
        (void)cudaGetLastError();
        const int full_state_size = static_cast<int>(full_state_size_wide);
        constexpr int threads = 256;
        int blocks = (full_state_size + threads - 1) / threads;
        if (blocks < 1)
            blocks = 1;
        if (blocks > 1024)
            blocks = 1024;
        cuda_gdn_reassemble_modulo_linked_state_kernel<<<
            blocks,
            threads,
            0,
            (cudaStream_t)stream>>>(
            gathered,
            full,
            degree,
            global_key_heads,
            global_value_heads / global_key_heads,
            key_elements_per_head,
            value_elements_per_head,
            prefix_group_count);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr,
                    "[cudaGDN_reassemble_modulo_linked_state] %s\n",
                    cudaGetErrorString(err));
            return false;
        }
        return true;
    }

} // extern "C" (memory helpers)

// =========================================================================
// QKV Deinterleave Wrapper
// =========================================================================

extern "C"
{

    /** @brief Enqueue a checked live-row transform on its exact non-null stream. */
    bool cudaGDN_deinterleave_qkv(
        const float *merged, float *out_q, float *out_k, float *out_v,
        llaminar2::DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
        int d_k, int d_v, int global_v_offset,
        int device_idx, void *stream)
    {
        cudaError_t set_device_err = cudaSetDevice(device_idx);
        if (set_device_err != cudaSuccess)
        {
            fprintf(stderr,
                    "[cudaGDN_deinterleave_qkv] cudaSetDevice(%d) failed: %s "
                    "merged=%p out_q=%p out_k=%p out_v=%p stream=%p\n",
                    device_idx, cudaGetErrorString(set_device_err),
                    (const void *)merged, (void *)out_q, (void *)out_k, (void *)out_v, stream);
            return false;
        }

        const int seq_len = rows.physicalRows();
        const int total = llaminar2::gdnDeinterleaveElementsPerRequest(
            rows, n_k_heads, n_v_heads, d_k, d_v);
        if (!stream || !merged || !out_q || !out_k || !out_v || total <= 0)
        {
            fprintf(stderr,
                    "[cudaGDN_deinterleave_qkv] invalid launch geometry: "
                    "seq_len=%d n_k_heads=%d n_v_heads=%d d_k=%d d_v=%d "
                    "global_v_offset=%d total=%d stream=%p\n",
                    seq_len, n_k_heads, n_v_heads, d_k, d_v,
                    global_v_offset, total, stream);
            return false;
        }

        int threads = 256;
        const int blocks = 1 + (total - 1) / threads;
        cudaError_t pre_launch_sticky = cudaPeekAtLastError();
        cudaStreamCaptureStatus pre_capture_status = cudaStreamCaptureStatusNone;
        cudaError_t pre_capture_query =
            stream ? cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &pre_capture_status) : cudaSuccess;
        cudaError_t pre_stream_query = cudaSuccess;
        if (stream &&
            pre_capture_query == cudaSuccess &&
            pre_capture_status == cudaStreamCaptureStatusNone)
        {
            pre_stream_query = cudaStreamQuery(static_cast<cudaStream_t>(stream));
        }

        cuda_gdn_deinterleave_qkv_kernel<<<dim3(blocks, rows.requests()), threads, 0, (cudaStream_t)stream>>>(
            merged, out_q, out_k, out_v,
            rows, n_k_heads, n_v_heads, d_k, d_v, global_v_offset);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            int current_device = -1;
            (void)cudaGetDevice(&current_device);
            cudaError_t post_stream_query = cudaSuccess;
            if (stream &&
                pre_capture_query == cudaSuccess &&
                pre_capture_status == cudaStreamCaptureStatusNone)
            {
                post_stream_query = cudaStreamQuery(static_cast<cudaStream_t>(stream));
            }
            fprintf(stderr,
                    "[cudaGDN_deinterleave_qkv] %s "
                    "(seq_len=%d n_k_heads=%d n_v_heads=%d d_k=%d d_v=%d "
                    "global_v_offset=%d total=%d blocks=%d requested_device=%d current_device=%d "
                    "merged=%p out_q=%p out_k=%p out_v=%p stream=%p "
                    "pre_sticky=%s pre_stream_query=%s post_stream_query=%s "
                    "capture_query=%s capture_status=%d)\n",
                    cudaGetErrorString(err), seq_len, n_k_heads, n_v_heads,
                    d_k, d_v, global_v_offset, total, blocks,
                    device_idx, current_device,
                    (const void *)merged, (void *)out_q, (void *)out_k, (void *)out_v, stream,
                    cudaGetErrorString(pre_launch_sticky),
                    cudaGetErrorString(pre_stream_query),
                    cudaGetErrorString(post_stream_query),
                    cudaGetErrorString(pre_capture_query),
                    static_cast<int>(pre_capture_status));
            return false;
        }
        return true;
    }

} // extern "C" (deinterleave)

// =========================================================================
// Extern "C" Wrapper Functions
// =========================================================================

extern "C"
{

    bool cudaGDN_recurrent_step(
        const float *q, const float *k, const float *v,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);

        return launch_cuda_gdn_recurrent_step(
            "cudaGDN_recurrent_step",
            q, k, v, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            /*request_count=*/1, /*request_seq_len=*/1,
            n_heads, d_k, d_v,
            use_qk_l2norm,
            nullptr,
            -1,
            /*state_snapshots=*/nullptr,
            /*snapshot_stride_floats=*/0,
            /*max_snapshot_rows=*/0,
            static_cast<cudaStream_t>(stream));
    }

    bool cudaGDN_recurrent_step_effective_row(
        const float *q, const float *k, const float *v,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        const int *device_effective_seq_len,
        int row_idx,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);

        return launch_cuda_gdn_recurrent_step(
            "cudaGDN_recurrent_step_effective_row",
            q, k, v, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            /*request_count=*/1, /*request_seq_len=*/1,
            n_heads, d_k, d_v,
            use_qk_l2norm,
            device_effective_seq_len,
            row_idx,
            /*state_snapshots=*/nullptr,
            /*snapshot_stride_floats=*/0,
            /*max_snapshot_rows=*/0,
            static_cast<cudaStream_t>(stream));
    }

    static bool cuda_gdn_chunk_forward_batched_route(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int seq_len, int request_count, int request_seq_len,
        int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        const int *device_effective_seq_len,
        void *stream,
        GDNRecurrenceStateLayout state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous,
        const llaminar2::gdn::MergedPrefillSource &source = {})
    {
        if (!llaminar2::validGDNRecurrenceStateLayout(state_layout)) return false;
        if (!Q || !K || !V || !alpha || !beta_raw || !A_log || !dt_bias ||
            !output || !initial_state || !updated_state || !stream ||
            seq_len <= 0 || request_count <= 0 || request_seq_len <= 0 ||
            seq_len != request_count * request_seq_len ||
            n_heads <= 0 || (d_k != 64 && d_k != 128) || d_v <= 0)
        {
            return false;
        }

        const int required_snapshot_stride = n_heads * d_k * d_v;
        const bool complete_verifier_capture =
            state_snapshots != nullptr &&
            snapshot_stride_floats >= required_snapshot_stride &&
            max_snapshot_rows >= seq_len;

        /*
         * Small request matrices use the exact scalar recurrence because launch
         * economy is better than the row-split prefill route. More importantly,
         * every verifier transaction that supplied a complete post-row state
         * matrix must use this path regardless of M: publication can select any
         * row, so each snapshot and output must have scalar decode's arithmetic
         * schedule. Ordinary long prefill has no complete capture matrix and
         * retains the throughput-oriented row-split implementation below.
         */
        const bool scalar_recurrence = request_seq_len <= 8 || complete_verifier_capture;
        if (source.merged && (scalar_recurrence || !source.value || source.key_heads <= 0 || source.value_width != d_v))
            return false; // The scalar recurrence reads split rows only.
        if (scalar_recurrence)
        {
            if (llaminar2::debugEnv().runtime_debug.cuda_gdn_pointer_trace)
            {
                fprintf(
                    stderr,
                    "[cudaGDN_recurrent_step_batched] requests=%d heads=%d d_k=%d d_v=%d state=%p output=%p lengths=%p\n",
                    request_count,
                    n_heads,
                    d_k,
                    d_v,
                    static_cast<const void *>(initial_state),
                    static_cast<void *>(output),
                    static_cast<const void *>(device_effective_seq_len));
            }
            return launch_cuda_gdn_recurrent_step(
                "cudaGDN_recurrent_step_batched",
                Q, K, V, alpha, beta_raw, A_log, dt_bias,
                output, initial_state, updated_state,
                request_count, request_seq_len,
                n_heads, d_k, d_v,
                use_qk_l2norm,
                device_effective_seq_len,
                /*effective_row_idx=*/0,
                state_snapshots,
                snapshot_stride_floats,
                max_snapshot_rows,
                static_cast<cudaStream_t>(stream), state_layout);
        }

        // Eight threads retain one deterministic key-row partition per output
        // column. Four warps own sixteen columns, giving 256 independent CTAs
        // for 32 heads of D_V=128. The input copy loop stays rolled so its
        // address arithmetic does not spill the persistent recurrence state.
        // The block geometry never changes the within-column reduction order.
        constexpr int col_threads = kGdnPrefillThreads;
        constexpr int cols_per_block =
            col_threads / kGdnRecurrentRowSplit;
        const int num_col_blocks =
            (d_v + cols_per_block - 1) / cols_per_block;
        // Two bounded input tiles hide global latency without another physical
        // allocation, graph binding, or change to the arithmetic schedule.
        const int smem_size = 2 * kGdnPrefillTileRows *
            (2 * d_k + kGdnPrefillColumns + 2) * sizeof(float);

        const int preprocess_blocks = seq_len * n_heads;
        cuda_gdn_prefill_preprocess_kernel<<<preprocess_blocks, 64, 0, (cudaStream_t)stream>>>(
            source, const_cast<float *>(Q), const_cast<float *>(K),
            const_cast<float *>(alpha), const_cast<float *>(beta_raw),
            A_log, dt_bias,
            device_effective_seq_len,
            request_count, request_seq_len,
            n_heads, d_k, use_qk_l2norm);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[cudaGDN_prefill_preprocess] %s\n", cudaGetErrorString(err));
            return false;
        }

        const dim3 grid(n_heads, num_col_blocks, request_count);
        if (state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
        {
        switch (d_k)
        {
        case 64:
            cuda_gdn_chunk_forward_kernel<64>
                <<<grid, col_threads, smem_size, static_cast<cudaStream_t>(stream)>>>(
                    Q, K, V, alpha, beta_raw,
                    output, initial_state, updated_state,
                    device_effective_seq_len,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    request_count, request_seq_len,
                    n_heads, d_v, llaminar2::SeatStateScope::seats());
            break;
        case 128:
            cuda_gdn_chunk_forward_kernel<128>
                <<<grid, col_threads, smem_size, static_cast<cudaStream_t>(stream)>>>(
                    Q, K, V, alpha, beta_raw,
                    output, initial_state, updated_state,
                    device_effective_seq_len,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    request_count, request_seq_len,
                    n_heads, d_v, llaminar2::SeatStateScope::seats());
            break;
        default:
            fprintf(
                stderr,
                "[cudaGDN_chunk_forward] unsupported d_k=%d; expected 64 or 128\n",
                d_k);
            return false;
        }
        }
        else
        {
        switch (d_k)
        {
        case 64:
            cuda_gdn_value_major_chunk_forward_kernel<64>
                <<<grid, col_threads, smem_size, static_cast<cudaStream_t>(stream)>>>(
                    Q, K, V, alpha, beta_raw,
                    output, initial_state, updated_state,
                    device_effective_seq_len,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    request_count, request_seq_len,
                    n_heads, d_v, llaminar2::SeatStateScope::seats());
            break;
        case 128:
            cuda_gdn_value_major_chunk_forward_kernel<128>
                <<<grid, col_threads, smem_size, static_cast<cudaStream_t>(stream)>>>(
                    Q, K, V, alpha, beta_raw,
                    output, initial_state, updated_state,
                    device_effective_seq_len,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    request_count, request_seq_len,
                    n_heads, d_v, llaminar2::SeatStateScope::seats());
            break;
        default:
            fprintf(
                stderr,
                "[cudaGDN_chunk_forward] unsupported d_k=%d; expected 64 or 128\n",
                d_k);
            return false;
        }
        }

        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[cudaGDN_chunk_forward] %s\n", cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool cudaGDN_chunk_forward_kernel_route(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int seq_len, int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        const int *device_effective_seq_len,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);
        return cuda_gdn_chunk_forward_batched_route(
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            seq_len, /*request_count=*/1, /*request_seq_len=*/seq_len,
            n_heads, d_k, d_v, use_qk_l2norm,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            device_effective_seq_len,
            stream);
    }

    bool cudaGDN_chunk_forward(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int seq_len, int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);

        /*
         * Small MTP verifier chunks must use the grouped recurrence kernel as
         * a first-class path.  It advances timesteps in the same mathematical
         * order as serial decode, but does so inside one graph-capturable
         * launch and publishes each post-row state snapshot directly.
         */
        return cudaGDN_chunk_forward_kernel_route(
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
        output, initial_state, updated_state,
            seq_len, n_heads, d_k, d_v, use_qk_l2norm,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            nullptr,
            device_idx, stream);
    }

    bool cudaGDN_chunk_forward_effective(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int seq_len, int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        const int *device_effective_seq_len,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);

        const bool ok = cudaGDN_chunk_forward_kernel_route(
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            seq_len, n_heads, d_k, d_v, use_qk_l2norm,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            device_effective_seq_len,
            device_idx, stream);
        return ok;
    }

    /**
     * @brief Launch one request-grouped recurrence over a padded row matrix.
     *
     * The grid's Z dimension owns requests while X/Y retain the production
     * head/column tiling. Each block reads its request's real length directly
     * from device memory, so no host loop or scalar replay sits between graph
     * capture and the recurrent state bank.
     */
    bool cudaGDN_chunk_forward_batched_effective(
        const float *Q, const float *K, const float *V,
        const float *alpha, const float *beta_raw,
        const float *A_log, const float *dt_bias,
        float *output, const float *initial_state, float *updated_state,
        int seq_len, int request_count, int request_seq_len,
        int n_heads, int d_k, int d_v,
        bool use_qk_l2norm,
        const int *device_effective_seq_lens,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);
        if (!device_effective_seq_lens)
            return false;
        return cuda_gdn_chunk_forward_batched_route(
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            seq_len, request_count, request_seq_len,
            n_heads, d_k, d_v, use_qk_l2norm,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            device_effective_seq_lens,
            stream);
    }

    bool cudaGDN_short_conv1d(
        const float *input, const float *weight, const float *bias,
        float *output,
        const float *initial_conv_state,
        float *updated_conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);

        const int required_snapshot_stride = channels * (kernel_size - 1);
        const bool complete_verifier_capture =
            state_snapshots != nullptr &&
            snapshot_stride_floats >= required_snapshot_stride &&
            max_snapshot_rows >= seq_len;

        /*
         * A complete capture matrix identifies verifier execution. Route it
         * through the one-channel-owner kernel even at M=1 so every post-row
         * state is materialized for device-side publication. Ordinary decode
         * and prefill retain their dedicated throughput paths.
         */
        if (complete_verifier_capture)
        {
            int threads = 256;
            int blocks = (channels + threads - 1) / threads;
            const auto submit = [&]<bool Aliased>() {
                cuda_short_conv1d_small_m_kernel<Aliased><<<blocks, threads, 0, (cudaStream_t)stream>>>(
                    input, weight, bias, output,
                    initial_conv_state, updated_conv_state,
                    nullptr,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    seq_len, channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats());
            };
            if (input == output)
                submit.template operator()<true>();
            else
                submit.template operator()<false>();
        }
        else if (seq_len == 1)
        {
            int threads = 256;
            int blocks = (channels + threads - 1) / threads;
            cuda_short_conv1d_decode_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
                input, weight, bias, output,
                initial_conv_state, updated_conv_state,
                channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats());
        }
        else if (seq_len <= 4)
        {
            int threads = 256;
            int blocks = (channels + threads - 1) / threads;
            const auto submit = [&]<bool Aliased>() {
                cuda_short_conv1d_small_m_kernel<false, Aliased><<<blocks, threads, 0, (cudaStream_t)stream>>>(
                    input, weight, bias, output,
                    initial_conv_state, updated_conv_state,
                    nullptr,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    seq_len, channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats());
            };
            if (input == output && llaminar2::gdn::usesInPlaceShortConvHistory(seq_len, kernel_size))
                submit.template operator()<true>();
            else
                submit.template operator()<false>();
        }
        else
        {
            if (kernel_size - 1 > kShortConvPrefillRows || seq_len < kernel_size)
            {
                fprintf(stderr, "[cudaGDN_short_conv1d] kernel size %d is not supported for %d rows\n", kernel_size, seq_len);
                return false;
            }
            const int threads = 256;
            const dim3 grid((channels + threads - 1) / threads,
                            (seq_len + kShortConvPrefillRows - 1) / kShortConvPrefillRows);
            cuda_short_conv1d_prefill_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(
                input, weight, bias, output, initial_conv_state, updated_conv_state,
                nullptr,
                state_snapshots,
                snapshot_stride_floats,
                max_snapshot_rows,
                seq_len, channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats());
        }

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[cudaGDN_short_conv1d] %s\n", cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool cudaGDN_short_conv1d_effective(
        const float *input, const float *weight, const float *bias,
        float *output,
        const float *initial_conv_state,
        float *updated_conv_state,
        int seq_len, int channels, int kernel_size,
        bool apply_silu,
        const int *device_effective_seq_len,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);

        const int required_snapshot_stride = channels * (kernel_size - 1);
        const bool complete_verifier_capture =
            state_snapshots != nullptr &&
            snapshot_stride_floats >= required_snapshot_stride &&
            max_snapshot_rows >= seq_len;

        if (complete_verifier_capture)
        {
            int threads = 256;
            int blocks = (channels + threads - 1) / threads;
            const auto submit = [&]<bool Aliased>() {
                cuda_short_conv1d_small_m_kernel<Aliased><<<blocks, threads, 0, (cudaStream_t)stream>>>(
                    input, weight, bias, output,
                    initial_conv_state, updated_conv_state,
                    device_effective_seq_len,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    seq_len, channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats());
            };
            if (input == output)
                submit.template operator()<true>();
            else
                submit.template operator()<false>();
        }
        else if (seq_len == 1)
        {
            int threads = 256;
            int blocks = (channels + threads - 1) / threads;
            cuda_short_conv1d_decode_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
                input, weight, bias, output,
                initial_conv_state, updated_conv_state,
                channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats());
        }
        else if (seq_len <= 4)
        {
            int threads = 256;
            int blocks = (channels + threads - 1) / threads;
            const auto submit = [&]<bool Aliased>() {
                cuda_short_conv1d_small_m_kernel<false, Aliased><<<blocks, threads, 0, (cudaStream_t)stream>>>(
                    input, weight, bias, output,
                    initial_conv_state, updated_conv_state,
                    device_effective_seq_len,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    seq_len, channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats());
            };
            if (input == output && llaminar2::gdn::usesInPlaceShortConvHistory(seq_len, kernel_size))
                submit.template operator()<true>();
            else
                submit.template operator()<false>();
        }
        else
        {
            if (kernel_size - 1 > kShortConvPrefillRows || seq_len < kernel_size)
            {
                fprintf(stderr, "[cudaGDN_short_conv1d] kernel size %d is not supported for %d rows\n", kernel_size, seq_len);
                return false;
            }
            const int threads = 256;
            const dim3 grid((channels + threads - 1) / threads,
                            (seq_len + kShortConvPrefillRows - 1) / kShortConvPrefillRows);
            cuda_short_conv1d_prefill_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(
                input, weight, bias, output, initial_conv_state, updated_conv_state,
                device_effective_seq_len,
                state_snapshots,
                snapshot_stride_floats,
                max_snapshot_rows,
                seq_len, channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats());
        }

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[cudaGDN_short_conv1d_effective] %s\n", cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    /**
     * @brief Launch native grouped request-batched short convolution.
     *
     * The request dimension is encoded in the launch geometry, so this wrapper
     * performs no host request loop. Small verifier/decode groups require one
     * launch; longer prefill uses one output launch plus one race-free grouped
     * state commit, matching the scalar long-prefill algorithm.
     */
    bool cudaGDN_short_conv1d_batched(
        const float *input, const float *weight, const float *bias,
        float *output,
        const float *initial_request_states,
        float *updated_request_states,
        int request_count, int request_seq_len,
        int channels, int kernel_size,
        bool apply_silu,
        const int *device_request_seq_lens,
        float *state_snapshots,
        int snapshot_stride_floats,
        int max_snapshot_rows,
        int device_idx, void *stream, float *trace)
    {
        cudaSetDevice(device_idx);
        if (!input || !weight || !output ||
            !initial_request_states || !updated_request_states ||
            (!device_request_seq_lens && !llaminar2::SeatStateScope::seats()) || !stream ||
            request_count <= 0 || request_seq_len <= 0 ||
            channels <= 0 || kernel_size <= 1)
        {
            return false;
        }

        constexpr int threads = 256;
        const int required_snapshot_stride = channels * (kernel_size - 1);
        const bool complete_verifier_capture =
            state_snapshots != nullptr &&
            snapshot_stride_floats >= required_snapshot_stride &&
            max_snapshot_rows >= request_count * request_seq_len;
        if (request_seq_len <= 4 || complete_verifier_capture)
        {
            const int channel_blocks = (channels + threads - 1) / threads;
            cuda_short_conv1d_batched_small_m_kernel<<<
                dim3(channel_blocks, request_count),
                threads,
                0,
                static_cast<cudaStream_t>(stream)>>>(
                input, weight, bias, output,
                initial_request_states, updated_request_states,
                device_request_seq_lens,
                state_snapshots, snapshot_stride_floats, max_snapshot_rows,
                request_count, request_seq_len,
                channels, kernel_size, apply_silu, llaminar2::SeatStateScope::seats(), trace);
        }
        else if (llaminar2::SeatStateScope::seats())
        {
            fprintf(stderr, "[cudaGDN_short_conv1d_batched] chunks of %d rows for %d requests have no form with state by seat\n",
                request_seq_len, request_count);
            return false;
        }
        else
        {
            const int output_elements =
                request_count * request_seq_len * channels;
            const int output_blocks =
                (output_elements + threads - 1) / threads;
            cuda_short_conv1d_batched_prefill_kernel<<<
                output_blocks,
                threads,
                0,
                static_cast<cudaStream_t>(stream)>>>(
                input, weight, bias, output, initial_request_states,
                device_request_seq_lens,
                state_snapshots, snapshot_stride_floats, max_snapshot_rows,
                request_count, request_seq_len,
                channels, kernel_size, apply_silu);

            const int state_elements = request_count * channels;
            const int state_blocks =
                (state_elements + threads - 1) / threads;
            cuda_short_conv1d_batched_state_update_kernel<<<
                state_blocks,
                threads,
                0,
                static_cast<cudaStream_t>(stream)>>>(
                input, initial_request_states, updated_request_states,
                device_request_seq_lens,
                request_count, request_seq_len, channels, kernel_size);
        }

        const cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess)
        {
            fprintf(stderr,
                    "[cudaGDN_short_conv1d_batched] %s\n",
                    cudaGetErrorString(error));
            return false;
        }
        return true;
    }

    bool cudaGDN_gated_rmsnorm(
        const float *input, const float *gate, const float *gamma,
        float *output,
        int seq_len, int d_model, int norm_dim, int gamma_period,
        float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation,
        int device_idx, void *stream, const llaminar2::ActivationQ8Target *q8)
    {
        if (!stream || !llaminar2::validGatedNormActivation(gate_activation))
            return false; // Exact-stream and immutable-policy contracts are mandatory.
        if (q8 && (q8->rows != seq_len || q8->columns != d_model || norm_dim % 32 || d_model % norm_dim))
            return false;

        cudaSetDevice(device_idx);

        int n_groups = d_model / norm_dim;
        int total_work = seq_len * n_groups;
        int threads = (norm_dim <= 128) ? 128 : 256;
        int blocks = total_work;

        if (q8)
            cuda_gated_rmsnorm_kernel<true><<<blocks, threads, 0, (cudaStream_t)stream>>>(
                input, gate, gamma, output,
                total_work, n_groups, norm_dim, d_model, gamma_period,
                eps, subtract_one, gate_activation, *q8);
        else
            cuda_gated_rmsnorm_kernel<false><<<blocks, threads, 0, (cudaStream_t)stream>>>(
                input, gate, gamma, output,
                total_work, n_groups, norm_dim, d_model, gamma_period,
                eps, subtract_one, gate_activation, {});

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[cudaGDN_gated_rmsnorm] %s\n", cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool cudaGDN_attention_output_gate(
        const float *input, const float *gate, float *output,
        int size,
        int device_idx, void *stream, const llaminar2::ActivationQ8Target *q8)
    {
        if (q8 && (q8->columns % 32 || q8->rows * q8->columns != size))
            return false;
        cudaSetDevice(device_idx);

        int threads = 256;
        int blocks = (size + threads - 1) / threads;

        if (q8)
            cuda_attention_output_gate_kernel<true><<<blocks, threads, 0, (cudaStream_t)stream>>>(
                input, gate, output, size, *q8);
        else
            cuda_attention_output_gate_kernel<false><<<blocks, threads, 0, (cudaStream_t)stream>>>(
                input, gate, output, size, {});

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[cudaGDN_attention_output_gate] %s\n", cudaGetErrorString(err));
            return false;
        }
        return true;
    }

} // extern "C" — end of first block (recurrence, chunk, rmsnorm, gate wrappers)

// =========================================================================
// Q+Gate Split kernel
// Deinterleaves per-head [Q, Gate] from FA Q projection output.
// Input layout: [seq_len, n_heads * head_dim * 2] with per-head
//   [q0_hd, g0_hd, q1_hd, g1_hd, ...]
// Output: separate Q[seq_len, n_heads*head_dim] and Gate[seq_len, n_heads*head_dim]
// =========================================================================
namespace
{
    __global__ void cuda_q_gate_split_kernel(
        const float *__restrict__ input,
        float *__restrict__ output_q,
        float *__restrict__ output_gate,
        int total_elements, int n_heads, int head_dim)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total_elements)
            return;

        int q_dim = n_heads * head_dim;
        int t = idx / q_dim;
        int offset = idx % q_dim;
        int h = offset / head_dim;
        int d = offset % head_dim;

        int input_dim = n_heads * head_dim * 2;
        int src_idx = t * input_dim + h * (head_dim * 2) + d;
        int gate_src_idx = t * input_dim + h * (head_dim * 2) + head_dim + d;

        output_q[idx] = input[src_idx];
        output_gate[idx] = input[gate_src_idx];
    }
} // anonymous namespace (cuda_q_gate_split_kernel)

extern "C"
{

    bool cudaGDN_q_gate_split(
        const float *input, float *output_q, float *output_gate,
        int seq_len, int n_heads, int head_dim,
        int device_idx, void *stream)
    {
        cudaSetDevice(device_idx);

        int total = seq_len * n_heads * head_dim;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;

        cuda_q_gate_split_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
            input, output_q, output_gate, total, n_heads, head_dim);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            fprintf(stderr, "[cudaGDN_q_gate_split] %s\n", cudaGetErrorString(err));
            return false;
        }
        return true;
    }

} // extern "C"

namespace llaminar2::gdn
{
    /**
     * @brief Enqueue the same few recurrence rows of each request directly over borrowed merged QKV.
     * @param p Bound physical input, live/speculative state and snapshot envelope.
     * @param stream Exact caller-owned non-default CUDA stream.
     * @return False on invalid immutable admission or native enqueue failure.
     * @details Caller has already selected the CUDA device and resolved native
     * state authority. The rows of a request run one after another in each block, so this is for a few of
     * them; longer chunks retain their existing implementations.
     * No allocation, transfer, synchronization or implicit alternate is used.
     */
    bool launchCUDAMergedRecurrence(const MergedRecurrenceInput& p, void* stream)
    {
        constexpr auto maximum = std::numeric_limits<int>::max();
        if (!validGDNRecurrenceStateLayout(p.recurrence_layout) ||
            reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !p.merged || !p.alpha || !p.beta_raw || !p.A_log || !p.dt_bias ||
            !p.output || !p.initial_state || !p.updated_state ||
            p.rows.requests() < 1 || p.rows.rowsPerRequest() < 1 ||
            (p.key_width != 64 && p.key_width != 128) ||
            !validMergedRecurrenceStorage(p))
            return false;
        const std::int64_t state_floats =
            std::int64_t{p.value_heads} * p.key_width * p.value_width;
        if (state_floats > maximum ||
            (p.snapshots && (p.snapshot_stride_floats < state_floats ||
                             p.max_snapshot_rows < 1)))
            return false;
        const dim3 grid(p.rows.requests() * p.value_heads,
            1 + (p.value_width - 1) / kGdnRecurrentColumnsPerBlock);
        const size_t shared_bytes =
            static_cast<size_t>(2 * p.key_width + 2 * kGdnRecurrentThreads) *
            sizeof(float);
        const auto native_stream = static_cast<cudaStream_t>(stream);
        if (p.trace)
        {
            if (!llaminar2::SeatStateScope::seats() || p.rows.lengthOwner() || p.snapshots) return false;
            const auto launch = [&]<int DK, GDNRecurrenceStateLayout Axes>() {
                cuda_gdn_traced_recurrent_step_kernel<DK, Axes><<<grid, kGdnRecurrentThreads, shared_bytes, native_stream>>>(
                    p.merged, p.alpha, p.beta_raw, p.A_log, p.dt_bias, p.output, p.initial_state, p.trace, p.rows.requests(), p.rows.rowsPerRequest(),
                    p.value_heads, p.value_width, p.use_qk_l2norm, p.key_heads, p.global_value_offset, llaminar2::SeatStateScope::seats());
            };
            constexpr auto keys = GDNRecurrenceStateLayout::KeyMajorValueContiguous, values = GDNRecurrenceStateLayout::ValueMajorKeyContiguous;
            const bool key_major = p.recurrence_layout == keys;
            if (p.key_width == 64) key_major ? launch.template operator()<64, keys>() : launch.template operator()<64, values>();
            else key_major ? launch.template operator()<128, keys>() : launch.template operator()<128, values>();
            return cudaGetLastError() == cudaSuccess;
        }
#define LLAMINAR_LAUNCH_CUDA_GDN_MERGED(DK, OUT_OF_PLACE)                    \
        cuda_gdn_merged_recurrent_step_kernel<DK, OUT_OF_PLACE>              \
            <<<grid, kGdnRecurrentThreads, shared_bytes, native_stream>>>(     \
                p.merged, nullptr, nullptr, p.alpha, p.beta_raw, p.A_log,      \
                p.dt_bias, p.output, p.initial_state, p.updated_state,         \
                p.rows.requests(), p.rows.rowsPerRequest(), p.value_heads, p.value_width, p.use_qk_l2norm, \
                p.rows.lengthOwner(), 0, p.snapshots,                        \
                p.snapshot_stride_floats, p.max_snapshot_rows,               \
                p.key_heads, p.global_value_offset, llaminar2::SeatStateScope::seats())
#define LLAMINAR_LAUNCH_CUDA_GDN_VALUE_MERGED(DK, OUT_OF_PLACE)                    \
        cuda_gdn_value_major_merged_recurrent_step_kernel<DK, OUT_OF_PLACE>              \
            <<<grid, kGdnRecurrentThreads, shared_bytes, native_stream>>>(     \
                p.merged, nullptr, nullptr, p.alpha, p.beta_raw, p.A_log,      \
                p.dt_bias, p.output, p.initial_state, p.updated_state,         \
                p.rows.requests(), p.rows.rowsPerRequest(), p.value_heads, p.value_width, p.use_qk_l2norm, \
                p.rows.lengthOwner(), 0, p.snapshots,                        \
                p.snapshot_stride_floats, p.max_snapshot_rows,               \
                p.key_heads, p.global_value_offset, llaminar2::SeatStateScope::seats())
        if (p.recurrence_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
        {

        if (p.key_width == 64)
        {
            if (p.initial_state == p.updated_state)
                LLAMINAR_LAUNCH_CUDA_GDN_MERGED(64, false);
            else
                LLAMINAR_LAUNCH_CUDA_GDN_MERGED(64, true);
        }
        else
        {
            if (p.initial_state == p.updated_state)
                LLAMINAR_LAUNCH_CUDA_GDN_MERGED(128, false);
            else
                LLAMINAR_LAUNCH_CUDA_GDN_MERGED(128, true);
        }
        }
        else
        {

        if (p.key_width == 64)
        {
            if (p.initial_state == p.updated_state)
                LLAMINAR_LAUNCH_CUDA_GDN_VALUE_MERGED(64, false);
            else
                LLAMINAR_LAUNCH_CUDA_GDN_VALUE_MERGED(64, true);
        }
        else
        {
            if (p.initial_state == p.updated_state)
                LLAMINAR_LAUNCH_CUDA_GDN_VALUE_MERGED(128, false);
            else
                LLAMINAR_LAUNCH_CUDA_GDN_VALUE_MERGED(128, true);
        }
        }
#undef LLAMINAR_LAUNCH_CUDA_GDN_VALUE_MERGED
#undef LLAMINAR_LAUNCH_CUDA_GDN_MERGED
        const auto error = cudaGetLastError();
        if (error != cudaSuccess)
        {
            fprintf(stderr, "[launchCUDAMergedRecurrence] %s\n",
                cudaGetErrorString(error));
            return false;
        }
        return true;
    }
    /**
     * @brief Protect CUDA long-prefill preprocessing writes before any enqueue.
     * @param p Tuple already admitted by validPlanarRecurrenceStorage.
     * @return Whether mutable Q/K/alpha/beta planes are pairwise disjoint and
     * disjoint from original values, learned gates, state and device counts.
     * @details Small and complete-snapshot programs read their source planes
     * without mutation and keep legitimate read/read aliases. This is immutable
     * byte-range admission, not a live-state mirror or allocation ledger.
     */
    static bool validCUDAPlanarPreprocessStorage(const PlanarRecurrenceInput& p)
    {
        const std::size_t state = std::size_t(p.heads) * p.key_width * p.value_width;
        const bool complete = p.snapshots && p.snapshot_stride_floats >= state &&
            p.max_snapshot_rows >= p.rows.physicalRows();
        if (p.rows.rowsPerRequest() <= 8 || complete) return true;
        using namespace planar_recurrence_detail;
        const std::size_t rows = p.rows.physicalRows(), heads = p.heads;
        Range writes[4]{}, reads[5]{};
        const void* scratch[]{p.query,p.key,p.alpha,p.beta_raw};
        const std::size_t qk = rows * heads * p.key_width * sizeof(float);
        const std::size_t gates = rows * heads * sizeof(float);
        const std::size_t sizes[]{qk,qk,gates,gates};
        for (int i=0;i<4;++i) if (!range(scratch[i],sizes[i],writes[i])) return false;
        const void* immutable[]{p.value,p.A_log,p.dt_bias,p.initial_state,p.rows.lengthOwner()};
        const std::size_t protected_sizes[]{rows*heads*p.value_width*sizeof(float),
            heads*sizeof(float),heads*sizeof(float),std::size_t(p.rows.requests())*state*sizeof(float),
            std::size_t(p.rows.requests())*sizeof(std::int32_t)};
        for (int i=0;i<5;++i)
            if (immutable[i] && !range(immutable[i],protected_sizes[i],reads[i])) return false;
        for (int i=0;i<4;++i)
        {
            for (int j=0;j<i;++j) if (overlaps(writes[i],writes[j])) return false;
            for (auto read:reads) if (overlaps(writes[i],read)) return false;
        }
        return true;
    }

    /**
     * @brief Enqueue native planar CUDA recurrence in its bound persistent format.
     * @param p Original borrowed operands, device live rows and state authority.
     * @param stream Exact non-default caller stream; caller selected its device.
     * @return False before enqueue for invalid geometry/alias/layout/stream.
     * @details Both layouts share the same preprocessor, scalar/grouped numeric
     * body and resident-state long-prefill loop. No tensor transpose, mirror,
     * allocation, transfer or graph node is introduced by state layout.
     */
    bool launchCUDAPlanarRecurrence(const PlanarRecurrenceInput& p, void* stream)
    {
        if (reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !validPlanarRecurrenceStorage(p) || !validCUDAPlanarPreprocessStorage(p)) return false;
        return cuda_gdn_chunk_forward_batched_route(
            p.query, p.key, p.value, p.alpha, p.beta_raw, p.A_log, p.dt_bias,
            p.output, p.initial_state, p.updated_state,
            p.rows.physicalRows(), p.rows.requests(), p.rows.rowsPerRequest(),
            p.heads, p.key_width, p.value_width, p.normalize_qk,
            p.snapshots, p.snapshot_stride_floats, p.max_snapshot_rows,
            p.rows.lengthOwner(), stream, p.recurrence_layout);
    }

    bool launchCUDAMergedPrefill(const PlanarRecurrenceInput &p, const MergedPrefillSource &source, void *stream)
    {
        if (reinterpret_cast<std::uintptr_t>(stream) <= 2 || !source.merged ||
            !validPlanarRecurrenceStorage(p) || !validCUDAPlanarPreprocessStorage(p)) return false;
        return cuda_gdn_chunk_forward_batched_route(
            p.query, p.key, p.value, p.alpha, p.beta_raw, p.A_log, p.dt_bias,
            p.output, p.initial_state, p.updated_state,
            p.rows.physicalRows(), p.rows.requests(), p.rows.rowsPerRequest(),
            p.heads, p.key_width, p.value_width, p.normalize_qk,
            p.snapshots, p.snapshot_stride_floats, p.max_snapshot_rows,
            p.rows.lengthOwner(), stream, p.recurrence_layout, source);
    }

}

#include "CUDADenseCompactSnapshots.cuh"
