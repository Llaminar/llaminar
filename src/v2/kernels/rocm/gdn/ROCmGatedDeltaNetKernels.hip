/**
 * @file ROCmGatedDeltaNetKernels.hip
 * @brief HIP kernels for Gated Delta Net (GDN) recurrence and short convolution
 *
 * ROCm/HIP port of the CUDA GDN kernels. Implements:
 * - Delta rule recurrence (decode + prefill), with Q/K epsilon inside squared norm
 * - Short causal conv1d + SiLU
 * Exact compact retention is an explicit sink over the same dense arithmetic;
 * its erased legacy policy preserves ordinary and prepared production paths.
 *
 * ValueMajor retained checkpoints reuse the original aligned float4 endpoint;
 * arithmetic and scalar KeyMajor/Dense input/terminal handling remain unchanged.
 *
 * - Gated RMSNorm
 * - Attention output gate (sigmoid)
 *
 * Long bounded prefill owns recurrent columns per wave and caches independent
 * inputs cooperatively. Every token still uses scalar decode's rounded state
 * updates and ordered four-part key reduction. No prefix-scan reassociation,
 * host replay, global scratch or dynamic allocation is required. Capture-time
 * snapshot policy separates terminal-only publication from bounded row output.
 *
 * The bounded recurrence uses128 threads and32 value columns per CTA while
 * retaining four K-row splits. Its two physical wave64 groups preserve the
 * historical four-wave normalization fold through explicit zero-only leaves.
 * This is native geometry only: global state/snapshot extents do not change.
 *
 * Key HIP differences from CUDA:
 * - 64-thread wavefronts (vs 32 warps), shuffle width adjusted
 * - hip_runtime.h / hip_fp16.h headers
 * - __expf → expf (HIP math)
 */

#include "../../common/GatedNormActivation.h"
#include "kernels/rocm/gdn/ROCmGatedNormSingleQ8.h"
#include "../ops/ROCmSwiGLUDecodeEquivalentMath.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include "../../../utils/DebugEnv.h"
#include "kernels/gdn/GDNDeinterleaveRows.h"
#include "kernels/gdn/GDNInPlaceShortConv.h"
#include "kernels/gdn/GDNMergedRecurrence.h"
#include "kernels/gdn/GDNDenseCompactSnapshots.h"
#include "kernels/gdn/GDNPreparedQK.h"
#include "kernels/gdn/GDNPlanarRecurrence.h"
#include "backends/rocm/ROCmHardwareMetadata.h"

namespace {



const char *memory_type_name(hipMemoryType type)
{
    switch (type)
    {
    case hipMemoryTypeHost: return "host";
    case hipMemoryTypeDevice: return "device";
    case hipMemoryTypeArray: return "array";
    case hipMemoryTypeUnified: return "unified";
    default: return "unknown";
    }
}

void print_pointer_attrs(const char *label, const void *ptr)
{
    hipPointerAttribute_t attrs{};
    hipError_t err = hipPointerGetAttributes(&attrs, ptr);
    if (err != hipSuccess)
    {
        fprintf(stderr, "[rocmGDN_ptr] %s=%p attrs=%s\n", label, ptr, hipGetErrorString(err));
        return;
    }
    fprintf(stderr, "[rocmGDN_ptr] %s=%p type=%s device=%d devicePointer=%p hostPointer=%p\n",
            label, ptr, memory_type_name(attrs.type), attrs.device,
            attrs.devicePointer, attrs.hostPointer);
}

} // anonymous namespace (diagnostics)

#include "../../../backends/rocm/HipDeviceGuard.h"

namespace { // anonymous namespace to avoid symbol conflicts with CUDA kernels

/**
 * @brief Dispatch the admitted value-major recurrence without converting state.
 * @param inputs Borrowed merged operands and immutable state-layout authority.
 * @param stream Exact non-default caller stream retained through graph retirement.
 * @return Whether validation and native submission succeed.
 */
bool enqueueGdnValueMajorMerged(
    const llaminar2::gdn::MergedRecurrenceInput& inputs, void* stream);

// Four K-row partitions each retain32 independent value columns. This doubles
// CTA coverage for small local head sets without repartitioning a column's K
// arithmetic or introducing cross-CTA reduction/state ownership.
constexpr int kGdnRecurrentThreads = 128;
constexpr int kGdnRecurrentRowSplit = 4;
constexpr int kGdnRecurrentColumnsPerBlock =
    kGdnRecurrentThreads / kGdnRecurrentRowSplit;

/// @brief Bounded independent-input tile for wave-owned recurrence columns.
constexpr int kGdnPrefillInputTileRows = 16;

/** @brief Capture-time state publication contract, independent of live row count. */
enum class GdnPrefillSnapshots
{
    TerminalOnly, ///< Publish only the final recurrent state, as ordinary prefill requires.
    BoundedRows,  ///< Also publish each live row admitted by the caller's snapshot bank.
};

/**
 * @brief Advance grouped recurrence rows while retaining state in VGPRs.
 *
 * Scalar decode and grouped MTP verification both enter this kernel. M=1 uses
 * one loop iteration; a runtime-sized verifier matrix keeps one block resident
 * and advances every row in causal order. Each lane owns one fixed partition
 * of a value column and loads that partition from global state exactly once.
 * The first twenty-two rows remain in VGPRs; any remaining rows occupy an explicit
 * coalesced LDS tile. This split prevents clang from silently spilling the
 * Qwen-width register array into private memory while preserving the same
 * ascending key-row arithmetic. Post-row snapshots remain complete, but the
 * speculative work bank is written only once after the final row rather than
 * being read twice and written once for every row.
 *
 * Q and K normalization share publication edges, while their independent
 * square/shuffle/four-wave-fold trees remain unchanged. K's four wave totals
 * borrow the first reduce_kv words before that array's recurrent phase; the
 * scale-publication barrier retires those reads. This removes three CTA waits
 * per live row without adding LDS, workspace, a launch, or cross-CTA ordering.
 *
 * The four-way key-row split, wave64 normalization reduction, gate expressions,
 * K-part reduction order, and state update expressions are deliberately the
 * same as scalar HIP decode. Register retention changes storage traffic, not
 * arithmetic order. The all-M captured publication sweep proves every grouped
 * output, selected snapshot, and continuation byte against serial M=1 decode.
 *
 * Grid X flattens request/head identity and grid Y owns independent32-column
 * tiles. Each physical wave holds two K splits; recurrence reductions still
 * read split0,1,2,3 from LDS in the original order. Q/K normalization retains
 * original lanes0..127 and their wave64 XOR trees. The two absent historical
 * waves contained only +0 leaves at the admitted DK64/128, so their exact +0
 * totals are explicitly stored before the existing publication barrier and
 * the ascending four-wave scalar fold remains intact. No wait is added.
 *
 * Snapshot rows use the flattened request-row namespace, so the launch
 * publishes every possible accepted state without host replay.
 *
 * @tparam D_K Compile-time key width. Supported graph geometries select a
 *             specialization before capture so register extent and occupancy
 *             are fixed properties of the captured launch.
 */
/** @brief Compile-time physical input coordinates; arithmetic policy is independent. */
enum class GDNRecurrentInputLayout { ExpandedPlanar, MergedPostConvolution, PreparedCompactQK };
/**
 * @brief Compile-time canonical physical address; no arithmetic/reduction policy.
 * @tparam Layout One immutable state-bank format.
 * @param key Original logical key coordinate.
 * @param value Original logical value coordinate.
 * @param dk Original key width.
 * @param dv Original value width.
 * @return Exact original INT32 bounded per-head coordinate in selected format.
 */
template<llaminar2::GDNRecurrenceStateLayout Layout>
__device__ __forceinline__ int gdnRecurrenceStateOffset(int key,int value,int dk,int dv)
{
    static_assert(llaminar2::validGDNRecurrenceStateLayout(Layout));
    if constexpr(Layout==llaminar2::GDNRecurrenceStateLayout::KeyMajorValueContiguous)return key*dv+value;
    else return value*dk+key;
}

/** @brief Compile-time erased sink for every unchanged production dense program. */
struct ROCmGDNNoCompactCapture final
{
    static constexpr bool enabled = false; ///< No retention code in legacy specializations.
    static constexpr bool materialize_terminal = true; ///< Legacy terminal/snapshot stores stay unchanged.
};

/** @brief Borrowed exact-correction sink, never a phase or allocation authority.
 * @tparam MaterializeTerminal True for DenseDestination; false erases every terminal endpoint.
 * @details Distinct columns/key partitions write exclusive matrix words. Header
 * publication is ordered by whole-kernel completion, never a grid semaphore.
 */
template<bool MaterializeTerminal>
struct ROCmGDNDenseCompactCapture final
{
    static constexpr bool enabled = true; ///< Explicit transaction retention only.
    static constexpr bool materialize_terminal = MaterializeTerminal; ///< Erases absent terminal addressing and stores.
    llaminar2::gdn::GDNDenseCompactTransaction transaction; ///< Immutable capture identity.
    unsigned observed_rows = 0; ///< Register-local observation of executed prefix rows.
    unsigned planned_rows = 0; ///< Device count captured before this request writes any state.

    /** @return Exact compact head owner for the current request/head CTA. */
    __device__ float *head() const
    {
        return transaction.storage + std::size_t(blockIdx.x) * transaction.geometry.headStrideFloats();
    }

    /** @brief Retain one actual resident matrix word, including explicit LDS tail.
     * @tparam DK Native key width64/128.
     * @tparam Axes Exact admitted matrix axes.
     * @param checkpoint Relative checkpoint index, including cp0.
     * @param key,value Logical key/value coordinate owned by this thread.
     * @param dv Admitted value width.
     * @param state Actual original resident state word, without new arithmetic. */
    template<int DK, llaminar2::GDNRecurrenceStateLayout Axes>
    __device__ void checkpoint(unsigned checkpoint, int key, int value, int dv, float state) const
    {
        head()[transaction.geometry.checkpointOffsetFloats() +
            std::size_t(checkpoint) * transaction.geometry.checkpointStrideFloats() +
            gdnRecurrenceStateOffset<Axes>(key, value, DK, dv)] = state;
    }

    /** @brief Store one ValueMajor quarter using the existing aligned float4 endpoint.
     * @tparam DK Native key width64/128.
     * @tparam RegisterRows Exact existing resident array extent16/22; never enlarged.
     * @param checkpoint Already selected immutable retained matrix slot.
     * @param state Existing post-update register words, borrowed without recomputation.
     * @param tail Existing lane-owned LDS tail; only DK128 reads its10 words.
     * @param first_key Original increasing-key quarter origin.
     * @param value Exclusive value column.
     * @param tid Original CTA lane owning each strided LDS tail word.
     * @details Compact storage, header and checkpoint/head strides are64B aligned.
     * DK64/128 and quarter offsets are multiples of4 floats, so this destination
     * is16B aligned even when the separate Dense input/terminal is only float aligned.
     * Definition follows the original vector/scalar endpoint helper; no duplicate primitive.
     */
    template<int DK, int RegisterRows>
    __device__ __forceinline__ void checkpointPartition(unsigned checkpoint,
        const float (&state)[RegisterRows], const float *tail, int first_key, int value, int tid) const;

    /** @brief Retain actual normalized K and rounded decay once per head/row.
     * @tparam DK Native64/128 key width.
     * @param row Executed request-local row, not a host-derived live count.
     * @param key Original normalized shared K plane.
     * @param decay Actual original FP32 gate value. */
    template<int DK>
    __device__ void record(unsigned row, const float *key, float decay)
    {
        observed_rows = row + 1;
        if (!transaction.geometry.retainRecordForRow(planned_rows, row) || blockIdx.y != 0) return;
        float *record = head() + transaction.geometry.recordsOffsetFloats() +
            std::size_t(row) * transaction.geometry.recordStrideFloats();
        for (int key_index = threadIdx.x; key_index < DK; key_index += blockDim.x)
            record[key_index] = key[key_index];
        if (threadIdx.x == 0) record[transaction.geometry.recordDecayOffsetFloats()] = decay;
    }

    /** @brief Retain the actual delta; split0 alone owns each value column.
     * @param row Executed request-local row.
     * @param value Exclusive value column.
     * @param delta Actual dense forward correction, never raw V/beta. */
    __device__ void correction(unsigned row, int value, float delta) const
    {
        if (!transaction.geometry.retainRecordForRow(planned_rows, row)) return;
        head()[transaction.geometry.recordsOffsetFloats() +
            std::size_t(row) * transaction.geometry.recordStrideFloats() +
            transaction.geometry.recordCorrectionOffsetFloats() + value] = delta;
    }

    /** @brief Publish full-width identity after local work; kernel completion orders all heads. */
    __device__ void finish() const
    {
        if (blockIdx.y != 0 || threadIdx.x != 0) return;
        using G = llaminar2::gdn::GDNDenseCompactGeometry;
        float *words = head();
        words[G::format_word] = __uint_as_float(std::uint32_t(transaction.encoding));
        words[G::published_rows_word] = __uint_as_float(observed_rows);
        words[G::planned_rows_word] = __uint_as_float(planned_rows);
        words[G::generation_low_word] = __uint_as_float(std::uint32_t(transaction.generation));
        words[G::generation_high_word] = __uint_as_float(std::uint32_t(transaction.generation >> 32));
        words[G::layout_word] = __uint_as_float(std::uint32_t(transaction.layout));
        words[G::arithmetic_word] = __uint_as_float(std::uint32_t(transaction.arithmetic));
        if (transaction.encoding == llaminar2::gdn::GDNDenseCompactEncoding::SplitRetentionV1)
        {
            llaminar2::gdn::GDNDenseRetentionMode mode{};
            if (!transaction.geometry.retentionForLiveRows(planned_rows, mode)) __builtin_trap();
            const auto policy = transaction.geometry.retentionProgram();
            words[G::retention_mode_word] = __uint_as_float(std::uint32_t(mode));
            words[G::retention_program_word] = __uint_as_float(std::uint32_t(policy.mode));
            words[G::compact_min_live_rows_word] = __uint_as_float(policy.compact_min_live_rows);
        }
    }
};

/**
 * @brief One original raw recurrence body over explicit planar or merged coordinates.
 * @tparam D_K Original64/128 key width.
 * @tparam Layout Explicit physical planar or merged input coordinates.
 * @tparam StateLayout Canonical immutable physical format; only addresses differ.
 * @tparam CompactCapture Erased legacy or explicit retained sink; terminal presence is compile-time.
 * @param q,k,v Original planar inputs, or merged QKV in q for explicit merged layout.
 * @param alpha,beta_raw Original projected gates without preparation or changed rounding.
 * @param A_log,dt_bias Original local-head gate parameters.
 * @param output Original physical row-major output plane.
 * @param initial_state,updated_state Borrowed initial and Dense terminal banks; updated is absent only in an explicit terminal-false sink.
 * @param request_count,request_seq_len Original request-major physical row geometry.
 * @param n_heads,d_v Original local head and value width dimensions.
 * @param use_qk_l2norm Original raw normalization policy.
 * @param effective_seq_len_ptr Borrowed per-request device live lengths, or fully active.
 * @param effective_row_idx Original row offset for a serial diagnostic slice.
 * @param state_snapshots Optional exclusive physical snapshot bank.
 * @param snapshot_stride_floats Original per-row snapshot stride.
 * @param max_snapshot_rows Admitted physical snapshot row capacity.
 * @param merged_key_heads Merged source head count; unused for planar layout.
 * @param global_value_offset Signed modular head coordinate; unused for planar layout.
 * @param compact_capture Explicit retention sink; erased for every legacy caller.
 * @details Both physical layouts retain literal original raw gate/normalization,
 * state arithmetic and snapshot/publication ordering.
 */
template <int D_K,
          GDNRecurrentInputLayout Layout = GDNRecurrentInputLayout::ExpandedPlanar,
          llaminar2::GDNRecurrenceStateLayout StateLayout = llaminar2::GDNRecurrenceStateLayout::KeyMajorValueContiguous,
          class CompactCapture = ROCmGDNNoCompactCapture>
__device__ __forceinline__
void rocm_gdn_recurrent_step_body(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ alpha,
    const float *__restrict__ beta_raw,
    const float *__restrict__ A_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ output,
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
    CompactCapture compact_capture = {})
{
    const int request_head = blockIdx.x;
    const int request = request_head / n_heads;
    const int h = request_head - request * n_heads;
    if (request >= request_count || h >= n_heads) return;

    // The missing historical norm waves are zero only for these closed widths.
    static_assert(D_K == 64 || D_K == 128);
    static_assert(D_K % kGdnRecurrentRowSplit == 0);
    constexpr int kRowsPerSplit = D_K / kGdnRecurrentRowSplit;
    constexpr int kRegisterRowsPerSplit =
        kRowsPerSplit < 22 ? kRowsPerSplit : 22;
    constexpr int kLdsRowsPerSplit =
        kRowsPerSplit - kRegisterRowsPerSplit;

    const int tid = threadIdx.x;
    // Original128-thread column/split mapping is identical for both layouts.
    static_assert(kGdnRecurrentRowSplit == 4);
    static_assert(64 % kGdnRecurrentRowSplit == 0);
    const int split_id = tid / kGdnRecurrentColumnsPerBlock;
    const int col_in_block = tid % kGdnRecurrentColumnsPerBlock;
    const int vi =
        blockIdx.y * kGdnRecurrentColumnsPerBlock + col_in_block;

    const size_t row_qk_stride =
        static_cast<size_t>(n_heads) * static_cast<size_t>(D_K);
    const size_t row_v_stride =
        static_cast<size_t>(n_heads) * static_cast<size_t>(d_v);
    const size_t request_state_stride =
        static_cast<size_t>(n_heads) * static_cast<size_t>(D_K) *
        static_cast<size_t>(d_v);
    const float *S_initial =
        initial_state + static_cast<size_t>(request) * request_state_stride +
        static_cast<size_t>(h) * D_K * d_v;
    float *S_updated = nullptr;
    if constexpr (CompactCapture::materialize_terminal)
    {
        S_updated = updated_state + static_cast<size_t>(request) * request_state_stride +
            static_cast<size_t>(h) * D_K * d_v;
    }

    extern __shared__ float smem[];
    float *q_local = smem;
    float *k_local = smem + D_K;
    float *wave_sums = smem + 2 * D_K;
    float *reduce_kv = wave_sums + 4;
    float *reduce_out = reduce_kv + kGdnRecurrentThreads;
    float *state_tail = reduce_out + kGdnRecurrentThreads;

    const float scale = rsqrtf(static_cast<float>(D_K));
    const int warp_id = tid / 64;
    const int lane_id = tid % 64;
    constexpr int kPhysicalWaveCount = kGdnRecurrentThreads / 64;
    static_assert(kPhysicalWaveCount == 2);
    constexpr int kWaveCount = 4; // Arithmetic leaves, including two explicit zero waves.

    /*
     * The bounded compile-time array is scalarized into VGPRs by clang. The
     * explicit LDS tail replaces what would otherwise become compiler-owned
     * private scratch at D_K=128. M=16 still performs one global state load and
     * one final global state store; LDS is reused wholly inside the launch.
     */
    float state_rows[kRegisterRowsPerSplit];
    const int row_begin = split_id * kRowsPerSplit;
    if (vi < d_v)
    {
#pragma unroll
        for (int local_row = 0;
             local_row < kRegisterRowsPerSplit;
             ++local_row)
        {
            const int state_row = row_begin + local_row;
            state_rows[local_row] = S_initial[gdnRecurrenceStateOffset<StateLayout>(state_row,vi,D_K,d_v)];
        }
#pragma clang loop unroll(disable)
        for (int tail_row = 0; tail_row < kLdsRowsPerSplit; ++tail_row)
        {
            const int state_row =
                row_begin + kRegisterRowsPerSplit + tail_row;
            state_tail[tail_row * kGdnRecurrentThreads + tid] =
                S_initial[gdnRecurrenceStateOffset<StateLayout>(state_row,vi,D_K,d_v)];
        }
    }
    else
    {
#pragma unroll
        for (int local_row = 0;
             local_row < kRegisterRowsPerSplit;
             ++local_row)
            state_rows[local_row] = 0.0f;
#pragma clang loop unroll(disable)
        for (int tail_row = 0; tail_row < kLdsRowsPerSplit; ++tail_row)
        {
            state_tail[tail_row * kGdnRecurrentThreads + tid] = 0.0f;
        }
    }
    __syncthreads();

    if constexpr (CompactCapture::enabled)
    {
        if (vi < d_v)
        {
            if constexpr (StateLayout == llaminar2::GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
                compact_capture.template checkpointPartition<D_K>(0, state_rows, state_tail, row_begin, vi, tid);
            else
            {
#pragma unroll
            for (int row = 0; row < kRegisterRowsPerSplit; ++row)
                compact_capture.template checkpoint<D_K, StateLayout>(0, row_begin + row, vi, d_v, state_rows[row]);
#pragma clang loop unroll(disable)
            for (int row = 0; row < kLdsRowsPerSplit; ++row)
                compact_capture.template checkpoint<D_K, StateLayout>(0,
                    row_begin + kRegisterRowsPerSplit + row, vi, d_v,
                    state_tail[row * kGdnRecurrentThreads + tid]);
            }
        }
    }

    // Merged coordinates are invariant across this request's live rows.
    int merged_source_head = 0;
    std::size_t merged_key_span = 0, merged_row_stride = 0;
    if constexpr (Layout == GDNRecurrentInputLayout::MergedPostConvolution)
    {
        merged_source_head = static_cast<int>((std::int64_t{h} + global_value_offset) % merged_key_heads);
        if (merged_source_head < 0) merged_source_head += merged_key_heads;
        merged_key_span = std::size_t(merged_key_heads) * D_K;
        merged_row_stride = 2 * merged_key_span + row_v_stride;
    }
    for (int request_row = 0; request_row < request_seq_len; ++request_row)
    {
        const int flat_row = request * request_seq_len + request_row;
        const float *q_head, *k_head, *v_head;
        if constexpr (Layout == GDNRecurrentInputLayout::MergedPostConvolution)
        {

            // Match gdnDeinterleaveLiveRows positive modulo using64-bit addition.
            // Admission reuses its exact INT32 physical extent proof. Values
            // retain original request/row/head coordinates, including holes.
            const auto source_head = merged_source_head;
            const auto key_span = merged_key_span;
            const auto merged_stride = merged_row_stride;
            const float *source = q + std::size_t(flat_row) * merged_stride;
            q_head = source + std::size_t(source_head) * D_K;
            k_head = source + key_span + std::size_t(source_head) * D_K;
            v_head = source + 2 * key_span + std::size_t(h) * d_v;
        }
        else
        {
        q_head =
            q + static_cast<size_t>(flat_row) * row_qk_stride +
            static_cast<size_t>(h) * D_K;
        k_head =
            k + static_cast<size_t>(flat_row) * row_qk_stride +
            static_cast<size_t>(h) * D_K;
        v_head =
            v + static_cast<size_t>(flat_row) * row_v_stride +
            static_cast<size_t>(h) * d_v;
        }
        float *o_head =
            output + static_cast<size_t>(flat_row) * row_v_stride +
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


        // Original norm lanes0..127 retain their input and physical wave64 rank.
        // The two absent historical waves are published as exact +0 below.
        for (int i = tid; i < D_K; i += kGdnRecurrentThreads)
        {
            q_local[i] = q_head[i];
            k_local[i] = k_head[i];
        }

        __syncthreads();


        if (use_qk_l2norm)
        {
            // Q/K are independent. Keep each original wave64 sum and ascending
            // four-wave fold, but publish them together. reduce_kv is idle until
            // the later decay/K^T S pass, so its first four words can own K sums.
            // The final scale-publication barrier retires every K-sum reader
            // before recurrence may overwrite that same storage.
            float *k_wave_sums = reduce_kv;
            float q_sum = 0.0f;
            float k_sum = 0.0f;
            for (int i = tid; i < D_K; i += kGdnRecurrentThreads)
            {
                q_sum += q_local[i] * q_local[i];
                k_sum += k_local[i] * k_local[i];
            }
            for (int offset = 32; offset > 0; offset >>= 1)
            {
                q_sum += __shfl_xor(q_sum, offset);
                k_sum += __shfl_xor(k_sum, offset);
            }
            if (lane_id == 0)
            {
                wave_sums[warp_id] = q_sum;
                k_wave_sums[warp_id] = k_sum;
                // Historical waves2/3 began at +0 and processed no DK64/128
                // elements. Every XOR add therefore returned +0. These words
                // must be refreshed for every live row before the four-leaf
                // fold; they may contain prior gate/reduction data on replay.
                wave_sums[warp_id + kPhysicalWaveCount] = 0.0f;
                k_wave_sums[warp_id + kPhysicalWaveCount] = 0.0f;
            }
            __syncthreads();
            if (tid == 0)
            {
                float q_total = 0.0f;
                float k_total = 0.0f;
                for (int wave = 0; wave < kWaveCount; ++wave)
                {
                    q_total += wave_sums[wave];
                    k_total += k_wave_sums[wave];
                }
                wave_sums[0] = q_total;
                k_wave_sums[0] = k_total;
            }
            __syncthreads();
            // Preserve the old quotient/sqrt expressions and each operand's
            // multiplication boundary. Do not combine scale with the square
            // root or replace either expression with reciprocal sqrt.
            const float q_inv = scale / sqrtf(wave_sums[0] + 1e-6f);
            const float k_inv = 1.0f / sqrtf(k_wave_sums[0] + 1e-6f);
            for (int i = tid; i < D_K; i += kGdnRecurrentThreads)
            {
                q_local[i] *= q_inv;
                k_local[i] *= k_inv;
            }
            __syncthreads();
        }
        else
        {
            for (int i = tid; i < D_K; i += kGdnRecurrentThreads)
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
            wave_sums[0] = expf(A_log[h] * sp);
            wave_sums[1] =
                1.0f / (1.0f + expf(-beta_raw[gate_index]));

        }
        __syncthreads();
        const float decay = wave_sums[0];
        const float beta_h = wave_sums[1];
        if constexpr (CompactCapture::enabled)
            compact_capture.template record<D_K>(request_row, k_local, decay);

        /*
         * Pass 1 installs the rounded decay into resident state and then uses
         * that exact value for K^T S. CPU recurrence and CUDA long prefill
         * already define this canonical five-step GDN arithmetic. Keeping the
         * rounded value avoids a second state*decay operation in pass two while
         * making M=1, grouped verification, and long prefill share one contract.
         */
        float partial_kv = 0.0f;
        if (vi < d_v)
        {
#pragma unroll
            for (int local_row = 0;
                 local_row < kRegisterRowsPerSplit;
                 ++local_row)
            {
                const int state_row = row_begin + local_row;
                const int qk_row = state_row;
                state_rows[local_row] *= decay;
                partial_kv += state_rows[local_row] * k_local[qk_row];
            }
#pragma clang loop unroll(disable)
            for (int tail_row = 0;
                 tail_row < kLdsRowsPerSplit;
                 ++tail_row)
            {
                const int state_row =
                    row_begin + kRegisterRowsPerSplit + tail_row;
                const int lds_index =
                    tail_row * kGdnRecurrentThreads + tid;
                const int qk_row = state_row;
                const float s_decayed = state_tail[lds_index] * decay;
                state_tail[lds_index] = s_decayed;
                partial_kv += s_decayed * k_local[qk_row];
            }
        }

        reduce_kv[tid] = partial_kv;
        __syncthreads();


        // The split reduction order is fixed and shared with M=1 decode.
        float delta = 0.0f;
        if (vi < d_v)
        {
            float kv = 0.0f;

            for (int split = 0; split < kGdnRecurrentRowSplit; ++split)
            {
                kv += reduce_kv[
                    col_in_block +
                    split * kGdnRecurrentColumnsPerBlock];
            }

            delta = (v_head[vi] - kv) * beta_h;
        }

        if constexpr (CompactCapture::enabled)
        {
            if (vi < d_v && split_id == 0)
                compact_capture.correction(request_row, vi, delta);
        }

        // Retention changes only stores of already rounded state. Resolve the
        // request's immutable checkpoint slot once, outside both state loops.
        std::size_t retained_checkpoint = 0;
        bool retain_checkpoint = false;
        if constexpr (CompactCapture::enabled)
            retain_checkpoint = compact_capture.transaction.geometry.checkpointForCompletedRow(
                compact_capture.planned_rows, request_row + 1, retained_checkpoint);

        // Pass 2 updates VGPR state and writes the optional accepted-row image.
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
                 local_row < kRegisterRowsPerSplit;
                 ++local_row)
            {
                const int state_row = row_begin + local_row;
                const int qk_row = state_row;
                const float s_new =
                    state_rows[local_row] +
                    k_local[qk_row] * delta;
                state_rows[local_row] = s_new;
                if constexpr (CompactCapture::enabled &&
                    StateLayout == llaminar2::GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                {
                    if (retain_checkpoint)
                        compact_capture.template checkpoint<D_K, StateLayout>(
                            retained_checkpoint, state_row, vi, d_v, s_new);
                }
                if (snapshot)
                    snapshot[gdnRecurrenceStateOffset<StateLayout>(state_row,vi,D_K,d_v)] = s_new;
                partial_out += s_new * q_local[qk_row];
            }
#pragma clang loop unroll(disable)
            for (int tail_row = 0;
                 tail_row < kLdsRowsPerSplit;
                 ++tail_row)
            {
                const int state_row =
                    row_begin + kRegisterRowsPerSplit + tail_row;
                const int lds_index =
                    tail_row * kGdnRecurrentThreads + tid;
                const int qk_row = state_row;
                const float s_new =
                    state_tail[lds_index] +
                    k_local[qk_row] * delta;
                state_tail[lds_index] = s_new;
                if constexpr (CompactCapture::enabled &&
                    StateLayout == llaminar2::GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                {
                    if (retain_checkpoint)
                        compact_capture.template checkpoint<D_K, StateLayout>(
                            retained_checkpoint, state_row, vi, d_v, s_new);
                }
                if (snapshot)
                    snapshot[gdnRecurrenceStateOffset<StateLayout>(state_row,vi,D_K,d_v)] = s_new;
                partial_out += s_new * q_local[qk_row];
            }
        }

        if constexpr (CompactCapture::enabled &&
            StateLayout == llaminar2::GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
        {
            if (vi < d_v && retain_checkpoint)
                compact_capture.template checkpointPartition<D_K>(
                    retained_checkpoint, state_rows, state_tail, row_begin, vi, tid);
        }

        reduce_out[tid] = partial_out;
        __syncthreads();

        if (vi < d_v && split_id == 0)
        {
            float out_vi = 0.0f;
            for (int split = 0; split < kGdnRecurrentRowSplit; ++split)
            {
                out_vi += reduce_out[
                    col_in_block +
                    split * kGdnRecurrentColumnsPerBlock];
            }
            o_head[vi] = out_vi;
        }


        // Shared rows and reduction slots belong to exactly one causal row.
        // Prepared waves may finish at different times: retain this CTA edge
        // before the next row overwrites Q/K and gate words still being read.
        // State-tail words remain exclusively lane-owned for the entire CTA.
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
    #pragma unroll
            for (int local_row = 0;
                 local_row < kRegisterRowsPerSplit;
                 ++local_row)
            {
                const int state_row = row_begin + local_row;
                S_updated[gdnRecurrenceStateOffset<StateLayout>(state_row,vi,D_K,d_v)] = state_rows[local_row];
            }
    #pragma clang loop unroll(disable)
            for (int tail_row = 0; tail_row < kLdsRowsPerSplit; ++tail_row)
            {
                const int state_row =
                    row_begin + kRegisterRowsPerSplit + tail_row;
                S_updated[gdnRecurrenceStateOffset<StateLayout>(state_row,vi,D_K,d_v)] =
                    state_tail[tail_row * kGdnRecurrentThreads + tid];
            }
        }
    }
}
/** @brief Enqueue-equivalent kernel boundary over the single literal recurrence body.
 * @tparam D_K Admitted64/128 key width. The original raw symbol remains unchanged.
 * @details All pointer/geometry arguments retain the body's documented lifetime;
 * merged entry changes only physical input addresses, never arithmetic.
 */
template <int D_K>
__global__ __launch_bounds__(kGdnRecurrentThreads, 2)
void rocm_gdn_recurrent_step_kernel(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ alpha,
    const float *__restrict__ beta_raw,
    const float *__restrict__ A_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ output,
    const float *initial_state,
    float *updated_state,
    int request_count, int request_seq_len,
    int n_heads, int d_v,
    bool use_qk_l2norm,
    const int *__restrict__ effective_seq_len_ptr,
    int effective_row_idx,
    float *__restrict__ state_snapshots,
    int snapshot_stride_floats,
    int max_snapshot_rows)
{
    rocm_gdn_recurrent_step_body<D_K>(q, k, v, alpha, beta_raw, A_log, dt_bias, output,
        initial_state, updated_state, request_count, request_seq_len,
        n_heads, d_v, use_qk_l2norm, effective_seq_len_ptr, effective_row_idx,
        state_snapshots, snapshot_stride_floats, max_snapshot_rows);
}

/**
 * @brief Explicit merged-post-convolution entry, with original raw arithmetic.
 * @tparam D_K Admitted key width64/128.
 * @details First pointer names merged rows; unused K/V slots are null. Remaining
 * original arguments retain raw recurrence order, lifetime and state semantics.
 * Final scalars name source key-head count and signed global modular offset.
 */
template <int D_K>
__global__ __launch_bounds__(kGdnRecurrentThreads, 2)
void rocm_gdn_merged_recurrent_step_kernel(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ alpha,
    const float *__restrict__ beta_raw,
    const float *__restrict__ A_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ output,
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
    int merged_key_heads, int global_value_offset)
{
    rocm_gdn_recurrent_step_body<D_K, GDNRecurrentInputLayout::MergedPostConvolution>(q, k, v, alpha, beta_raw, A_log, dt_bias, output,
        initial_state, updated_state, request_count, request_seq_len,
        n_heads, d_v, use_qk_l2norm, effective_seq_len_ptr, effective_row_idx,
        state_snapshots, snapshot_stride_floats, max_snapshot_rows, merged_key_heads, global_value_offset);
}

/**
 * @brief Launch one fixed HIP recurrence specialization for graph capture.
 *
 * GDN key width is immutable model topology. Dispatching here makes register
 * ownership, resource usage, and launch geometry part of graph construction.
 * Unknown widths fail immediately; there is no eager or global-state alternate
 * route hidden behind the optimized grouped implementation.
 */
bool launch_rocm_gdn_recurrent_step(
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
    hipStream_t stream)
{
    const dim3 grid(
        request_count * n_heads,
        (d_v + kGdnRecurrentColumnsPerBlock - 1) /
            kGdnRecurrentColumnsPerBlock);
    const int rows_per_split = d_k / kGdnRecurrentRowSplit;
    const int lds_rows_per_split = std::max(0, rows_per_split - 22);
    const size_t shared_bytes =
        static_cast<size_t>(
            2 * d_k + 4 + 2 * kGdnRecurrentThreads +
            lds_rows_per_split * kGdnRecurrentThreads) *
        sizeof(float);

#define LLAMINAR_LAUNCH_ROCM_GDN_RECURRENT(D_K)                               \
    hipLaunchKernelGGL(                                                       \
        HIP_KERNEL_NAME(rocm_gdn_recurrent_step_kernel<D_K>),                 \
        grid,                                                                 \
        dim3(kGdnRecurrentThreads),                                           \
        shared_bytes,                                                         \
        stream,                                                               \
        q, k, v, alpha, beta_raw, A_log, dt_bias, output,                    \
        initial_state, updated_state,                                        \
        request_count, request_seq_len, n_heads, d_v, use_qk_l2norm,          \
        effective_seq_len_ptr, effective_row_idx, state_snapshots,             \
        snapshot_stride_floats, max_snapshot_rows)

    switch (d_k)
    {
    case 64:
        LLAMINAR_LAUNCH_ROCM_GDN_RECURRENT(64);
        break;
    case 128:
        LLAMINAR_LAUNCH_ROCM_GDN_RECURRENT(128);
        break;
    default:
        fprintf(
            stderr,
            "[%s] unsupported ROCm GDN d_k=%d; capture supports d_k in "
            "{64,128}\n",
            caller,
            d_k);
        return false;
    }

#undef LLAMINAR_LAUNCH_ROCM_GDN_RECURRENT

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "[%s] %s\n", caller, hipGetErrorString(err));
        return false;
    }
    return true;
}



// =========================================================================
// Prefill Recurrence Kernel (seq_len>1, register-cached state)
//
// Long-prefill optimizations:
//   1. D_K is specialized before graph capture. Each thread retains exactly
//      D_K/4 state values across every timestep: 16 for D_K=64 and 32 for
//      D_K=128. State is loaded from global once and written back once.
//   2. Single-pass per timestep: kv dot product → delta → state update →
//      output accumulation in ONE loop over the 32 cached rows.
//   3. The four-way row split is identical to grouped/scalar decode.
//   4. The in-loop-normalization D_K=128 specialization places its final five
//      rows in explicit LDS, avoiding private scratch at the two-wave VGPR
//      limit. Precomputed normalization shortens live ranges enough to retain
//      all 32 state values in VGPRs without that LDS tail.
//   5. Bounded prompt buckets evaluate Q/K normalization cooperatively before
//      loading state. Recurrence retains the serial decode sum tree but no
//      longer waits on three extra normalization barriers for each token.
//
// Release ISA metadata is a gate: every specialization must report zero
// private segment and zero VGPR/SGPR spills before it may remain dispatchable.
// =========================================================================

/**
 * @brief Keep one head's fixed-order recurrence resident across a prompt chunk.
 *
 * Independent workgroups partition value columns without changing the four-way
 * key reduction used by decode. Width/block specialization removes dynamic
 * indexing; head count remains a runtime stride so TP shards share this route.
 * The optional normalization cache retains per-row scale factors in LDS; its
 * capture-time size limit keeps larger buckets within the same hardware limit.
 * With cached inputs, each wave owns all four key partitions of its independent
 * value columns. Those waves advance concurrently through the input tile, with
 * no per-token workgroup barrier. Lane exchange preserves the ordered four-part
 * sum; it does not compose or reassociate recurrent transitions across tokens.
 * Caller-owned state, output, snapshots and shared-memory capacity must remain
 * valid until the explicit launch stream completes.
 */
template <int STATIC_D_K,
          int STATIC_D_V = 0,
          int STATIC_BLOCK_SIZE = 0,
          bool CACHE_QK_NORMALIZATION = false,
          GdnPrefillSnapshots SNAPSHOTS = GdnPrefillSnapshots::BoundedRows>
__global__ __launch_bounds__(STATIC_BLOCK_SIZE > 0 ? STATIC_BLOCK_SIZE : 256, 2)
void rocm_gdn_chunk_forward_kernel(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ alpha,
    const float *__restrict__ beta_raw,
    const float *__restrict__ A_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ output,
    const float *initial_state,
    float *updated_state,
    const int *__restrict__ effective_seq_len_ptr,
    float *__restrict__ state_snapshots,
    int snapshot_stride_floats,
    int max_snapshot_rows,
    int request_count, int request_seq_len,
    int n_heads, int d_v,
    bool use_qk_l2norm)
{
    static_assert(
        STATIC_D_K == 64 || STATIC_D_K == 128,
        "ROCm long-prefill GDN requires a capture-time D_K specialization");
    static_assert(
        !CACHE_QK_NORMALIZATION ||
            (STATIC_D_K == 128 &&
             (STATIC_BLOCK_SIZE == 64 || STATIC_BLOCK_SIZE == 128 ||
              STATIC_BLOCK_SIZE == 256)),
        "Wave-owned prefill retains the 128-key, four-part serial decode tree");
    const int kernel_n_heads = n_heads;
    constexpr int kernel_d_k = STATIC_D_K;
    const int kernel_d_v = STATIC_D_V > 0 ? STATIC_D_V : d_v;
    const int kernel_block_size =
        STATIC_BLOCK_SIZE > 0 ? STATIC_BLOCK_SIZE : blockDim.x;

    const int request = blockIdx.z;
    const int h = blockIdx.x;
    if (request >= request_count || h >= kernel_n_heads) return;

    const int tid = threadIdx.x;

    constexpr int ROW_SPLIT = 4;
    constexpr int columns_per_wave = 64 / ROW_SPLIT;
    const int cols_per_block = kernel_block_size / ROW_SPLIT;
    const int column_in_block = CACHE_QK_NORMALIZATION
        ? (tid / 64) * columns_per_wave + tid % columns_per_wave
        : tid % cols_per_block;
    const int key_partition = CACHE_QK_NORMALIZATION
        ? (tid % 64) / columns_per_wave : tid / cols_per_block;
    const int vi =
        blockIdx.y * cols_per_block + column_in_block;

    const int qk_stride = kernel_n_heads * kernel_d_k;
    const int v_stride = kernel_n_heads * kernel_d_v;
    const float scale = rsqrtf(static_cast<float>(kernel_d_k));
    const int request_row_base = request * request_seq_len;
    const size_t request_state_stride =
        static_cast<size_t>(kernel_n_heads) * kernel_d_k * kernel_d_v;
    const float *S_initial =
        initial_state +
        static_cast<size_t>(request) * request_state_stride +
        static_cast<size_t>(h) * kernel_d_k * kernel_d_v;
    float *S_updated =
        updated_state +
        static_cast<size_t>(request) * request_state_stride +
        static_cast<size_t>(h) * kernel_d_k * kernel_d_v;

    extern __shared__ float smem[];
    constexpr int input_tile_rows =
        CACHE_QK_NORMALIZATION ? kGdnPrefillInputTileRows : 1;
    float *q_tile = smem;
    float *k_tile = q_tile + input_tile_rows * kernel_d_k;
    float *v_tile = k_tile + input_tile_rows * kernel_d_k;
    float *warp_sums = v_tile +
        (CACHE_QK_NORMALIZATION ? input_tile_rows * cols_per_block : 0);
    const int shared_reduction_size = CACHE_QK_NORMALIZATION ? 0 : kernel_block_size;
    float *reduce_kv = warp_sums + 16;
    float *reduce_out = reduce_kv + shared_reduction_size;
    constexpr int kExplicitLdsStateTailRows =
        STATIC_D_K == 128 && STATIC_BLOCK_SIZE == 256 &&
                !CACHE_QK_NORMALIZATION
            ? 5 : 0;
    constexpr bool kUsesExplicitLdsStateTail =
        kExplicitLdsStateTailRows > 0;
    float *state_tail = reduce_out + shared_reduction_size;
    float *gate_decay = state_tail +
        kExplicitLdsStateTailRows * kernel_block_size;
    float *gate_beta = gate_decay + request_seq_len;

    int num_warps = (kernel_block_size + 63) / 64;

    // Pre-load A_log and dt_bias (constant across timesteps)
    __shared__ float A_log_h;
    __shared__ float dt_bias_h;
    if (tid == 0)
    {
        A_log_h = A_log[h];
        dt_bias_h = dt_bias[h];
    }
    __syncthreads();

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

    /*
     * Gate evaluation has no recurrent dependency. The former implementation
     * evaluated softplus, decay, and sigmoid on lane zero inside every token
     * iteration, making 255 peers wait for one long transcendental chain. Each
     * workgroup now evaluates its complete token range cooperatively once and
     * retains the exact FP32 results in LDS. The recurrent loop below consumes
     * the same per-token values without changing state arithmetic or ordering.
     */
    for (int t = tid; t < effective_seq_len; t += kernel_block_size)
    {
        const int row = request_row_base + t;
        const float x =
            alpha[row * kernel_n_heads + h] + dt_bias_h;
        const float softplus =
            x > 20.0f ? x : log1pf(expf(x));
        gate_decay[t] = expf(A_log_h * softplus);
        gate_beta[t] =
            1.0f /
            (1.0f + expf(-beta_raw[row * kernel_n_heads + h]));
    }
    if constexpr (CACHE_QK_NORMALIZATION)
    {
        if (use_qk_l2norm)
        {
#pragma clang fp contract(off)
            /* Normalization has no dependency on recurrent state. One wave
             * prepares each row before that state occupies the register file.
             * Keep the two 64-key reductions separate: adding keys 0 and 64
             * in each lane first would change the serial-decode sum tree.
             * The final two zero waves are retained explicitly as well. */
            const int lane = tid % 64;
            const int wave = tid / 64;
            for (int t = wave; t < effective_seq_len; t += kernel_block_size / 64)
            {
                const int row = request_row_base + t;
                const int base = row * qk_stride + h * kernel_d_k;
                const float q0 = Q[base + lane];
                const float q1 = Q[base + lane + 64];
                const float k0 = K[base + lane];
                const float k1 = K[base + lane + 64];
                float q_sum0 = q0 * q0;
                float q_sum1 = q1 * q1;
                float k_sum0 = k0 * k0;
                float k_sum1 = k1 * k1;
                for (int offset = 32; offset > 0; offset >>= 1)
                {
                    // The square is rounded before the first shuffle add.
                    // HIP's round-to-nearest helpers alone do not prevent LLVM
                    // contracting that first add into an FMA: the exchanged
                    // lane is rounded but the local lane would not be. The
                    // lexical contract(off) applies to these direct expressions,
                    // not helper bodies compiled outside this scope. It keeps
                    // both boundaries without changing recurrence contraction.
                    q_sum0 += __shfl_xor(q_sum0, offset);
                    q_sum1 += __shfl_xor(q_sum1, offset);
                    k_sum0 += __shfl_xor(k_sum0, offset);
                    k_sum1 += __shfl_xor(k_sum1, offset);
                }
                if (lane == 0)
                {
                    float q_total = 0.0f;
                    float k_total = 0.0f;
                    q_total += q_sum0;
                    q_total += q_sum1;
                    q_total += 0.0f;
                    q_total += 0.0f;
                    k_total += k_sum0;
                    k_total += k_sum1;
                    k_total += 0.0f;
                    k_total += 0.0f;
                    gate_beta[request_seq_len + t] =
                        scale / sqrtf(q_total + 1e-6f);
                    gate_beta[2 * request_seq_len + t] =
                        1.0f / sqrtf(k_total + 1e-6f);
                }
            }
        }
    }
    __syncthreads();

    // =====================================================================
    // REGISTER-CACHED STATE: Load state into registers ONCE
    // Each thread owns rows_per_split (=d_k/ROW_SPLIT) state values for
    // its column vi. With d_k=128, ROW_SPLIT=4: 32 floats per thread.
    // =====================================================================
    constexpr int rows_per_split = kernel_d_k / ROW_SPLIT;
    // State addressing is an affine, nonnegative element offset, not signed
    // 32-bit arithmetic. In the signed form LLVM must preserve a separate
    // sign-extended offset for every snapshot row and keeps those 32 pointer
    // offsets live through the entire recurrence, even with no snapshots.
    // Widen the common base once so each row can use a constant displacement.
    // This changes address calculation only; the four key partitions and all
    // floating-point operations below retain their serial-decode order.
    const size_t j_start =
        static_cast<size_t>(key_partition) * rows_per_split;
    // Put each 32-key partition contiguously in LDS so cached Q/K reads issue
    // 8 vectorized ds_read_b128 (float4) loads instead of 32 scalar ds_read_b32
    // loads. Within a wave64, all 16 lanes in the same key_partition read the
    // identical float4 address (4-way broadcast, zero bank conflicts).
    constexpr int input_key_step = 1;
    const size_t input_key_begin = j_start;

    // Use individual variables in groups of 8 to help the compiler
    // keep them in VGPRs (AMD compiler more likely to register-allocate
    // fixed-size unrolled groups than a single large array).
    float sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7;
    float sc8, sc9, sc10, sc11, sc12, sc13, sc14, sc15;
    float sc16, sc17, sc18, sc19, sc20, sc21, sc22, sc23;
    float sc24, sc25, sc26, sc27, sc28, sc29, sc30, sc31;

    if (vi < kernel_d_v) {
        sc0  = S_initial[(j_start +  0) * kernel_d_v + vi];
        sc1  = S_initial[(j_start +  1) * kernel_d_v + vi];
        sc2  = S_initial[(j_start +  2) * kernel_d_v + vi];
        sc3  = S_initial[(j_start +  3) * kernel_d_v + vi];
        sc4  = S_initial[(j_start +  4) * kernel_d_v + vi];
        sc5  = S_initial[(j_start +  5) * kernel_d_v + vi];
        sc6  = S_initial[(j_start +  6) * kernel_d_v + vi];
        sc7  = S_initial[(j_start +  7) * kernel_d_v + vi];
        sc8  = S_initial[(j_start +  8) * kernel_d_v + vi];
        sc9  = S_initial[(j_start +  9) * kernel_d_v + vi];
        sc10 = S_initial[(j_start + 10) * kernel_d_v + vi];
        sc11 = S_initial[(j_start + 11) * kernel_d_v + vi];
        sc12 = S_initial[(j_start + 12) * kernel_d_v + vi];
        sc13 = S_initial[(j_start + 13) * kernel_d_v + vi];
        sc14 = S_initial[(j_start + 14) * kernel_d_v + vi];
        sc15 = S_initial[(j_start + 15) * kernel_d_v + vi];
        if constexpr (STATIC_D_K == 128)
        {
            sc16 = S_initial[(j_start + 16) * kernel_d_v + vi];
            sc17 = S_initial[(j_start + 17) * kernel_d_v + vi];
            sc18 = S_initial[(j_start + 18) * kernel_d_v + vi];
            sc19 = S_initial[(j_start + 19) * kernel_d_v + vi];
            sc20 = S_initial[(j_start + 20) * kernel_d_v + vi];
            sc21 = S_initial[(j_start + 21) * kernel_d_v + vi];
            sc22 = S_initial[(j_start + 22) * kernel_d_v + vi];
            sc23 = S_initial[(j_start + 23) * kernel_d_v + vi];
            sc24 = S_initial[(j_start + 24) * kernel_d_v + vi];
            sc25 = S_initial[(j_start + 25) * kernel_d_v + vi];
            sc26 = S_initial[(j_start + 26) * kernel_d_v + vi];
            if constexpr (kUsesExplicitLdsStateTail)
            {
                state_tail[0 * kernel_block_size + tid] =
                    S_initial[(j_start + 27) * kernel_d_v + vi];
                state_tail[1 * kernel_block_size + tid] =
                    S_initial[(j_start + 28) * kernel_d_v + vi];
                state_tail[2 * kernel_block_size + tid] =
                    S_initial[(j_start + 29) * kernel_d_v + vi];
                state_tail[3 * kernel_block_size + tid] =
                    S_initial[(j_start + 30) * kernel_d_v + vi];
                state_tail[4 * kernel_block_size + tid] =
                    S_initial[(j_start + 31) * kernel_d_v + vi];
            }
            else
            {
                sc27 = S_initial[(j_start + 27) * kernel_d_v + vi];
                sc28 = S_initial[(j_start + 28) * kernel_d_v + vi];
                sc29 = S_initial[(j_start + 29) * kernel_d_v + vi];
                sc30 = S_initial[(j_start + 30) * kernel_d_v + vi];
                sc31 = S_initial[(j_start + 31) * kernel_d_v + vi];
            }
        }
    } else {
        sc0=sc1=sc2=sc3=sc4=sc5=sc6=sc7=0.0f;
        sc8=sc9=sc10=sc11=sc12=sc13=sc14=sc15=0.0f;
        if constexpr (STATIC_D_K == 128)
        {
            sc16=sc17=sc18=sc19=sc20=sc21=sc22=sc23=0.0f;
            sc24=sc25=sc26=0.0f;
            if constexpr (kUsesExplicitLdsStateTail)
            {
                state_tail[0 * kernel_block_size + tid] = 0.0f;
                state_tail[1 * kernel_block_size + tid] = 0.0f;
                state_tail[2 * kernel_block_size + tid] = 0.0f;
                state_tail[3 * kernel_block_size + tid] = 0.0f;
                state_tail[4 * kernel_block_size + tid] = 0.0f;
            }
            else
            {
                sc27=sc28=sc29=sc30=sc31=0.0f;
            }
        }
    }

    for (int t = 0; t < request_seq_len; t++) {
        const int row = request_row_base + t;
        const float *q_src = Q + row * qk_stride + h * kernel_d_k;
        const float *k_src = K + row * qk_stride + h * kernel_d_k;
        const float *v_src = V + row * v_stride + h * kernel_d_v;
        float *o_dst = output + row * v_stride + h * kernel_d_v;

        if (t >= effective_seq_len) {
            if (vi < kernel_d_v && key_partition == 0)
                o_dst[vi] = 0.0f;
            continue;
        }

        float *q_local = q_tile + (t % input_tile_rows) * kernel_d_k;
        float *k_local = k_tile + (t % input_tile_rows) * kernel_d_k;
        if constexpr (CACHE_QK_NORMALIZATION)
        {
            // Q/K/V are independent input rows, unlike the recurrent state.
            // Prepare a bounded tile once so global input latency and its
            // publication barrier are paid once per tile, not once per row.
            // Waves advance independently inside the tile. Join before reuse
            // so no fast wave overwrites inputs still consumed by a slow wave.
            if (t % input_tile_rows == 0)
            {
                __syncthreads();
                const bool qk_aligned =
                    ((reinterpret_cast<uintptr_t>(Q) | reinterpret_cast<uintptr_t>(K)) & 15u) == 0u &&
                    ((qk_stride & 3) == 0) && ((kernel_d_k & 3) == 0);
                if (qk_aligned)
                {
                    constexpr int k_vecs = kernel_d_k / 4;
                    for (int cell = tid; cell < input_tile_rows * k_vecs;
                         cell += kernel_block_size)
                    {
                        const int tile_row = t + cell / k_vecs;
                        if (tile_row < effective_seq_len)
                        {
                            const int key4 = (cell % k_vecs) * 4;
                            const int base = (request_row_base + tile_row) * qk_stride +
                                h * kernel_d_k + key4;
                            const float q_s = use_qk_l2norm
                                ? gate_beta[request_seq_len + tile_row] : scale;
                            const float4 qv = *reinterpret_cast<const float4*>(Q + base);
                            const float4 kv = *reinterpret_cast<const float4*>(K + base);
                            *reinterpret_cast<float4*>(q_tile + cell * 4) =
                                make_float4(qv.x * q_s, qv.y * q_s, qv.z * q_s, qv.w * q_s);
                            if (use_qk_l2norm)
                            {
                                const float k_s = gate_beta[2 * request_seq_len + tile_row];
                                *reinterpret_cast<float4*>(k_tile + cell * 4) =
                                    make_float4(kv.x * k_s, kv.y * k_s, kv.z * k_s, kv.w * k_s);
                            }
                            else
                            {
                                *reinterpret_cast<float4*>(k_tile + cell * 4) = kv;
                            }
                        }
                    }
                }
                else
                {
                    for (int cell = tid; cell < input_tile_rows * kernel_d_k;
                         cell += kernel_block_size)
                    {
                        const int tile_row = t + cell / kernel_d_k;
                        if (tile_row < effective_seq_len)
                        {
                            const int key = cell % kernel_d_k;
                            const int base = (request_row_base + tile_row) * qk_stride +
                                h * kernel_d_k + key;
                            q_tile[cell] = Q[base] * (use_qk_l2norm
                                ? gate_beta[request_seq_len + tile_row] : scale);
                            k_tile[cell] = use_qk_l2norm
                                ? K[base] * gate_beta[2 * request_seq_len + tile_row]
                                : K[base];
                        }
                    }
                }
                const bool v_aligned =
                    (reinterpret_cast<uintptr_t>(V) & 15u) == 0u &&
                    ((v_stride & 3) == 0) && ((cols_per_block & 3) == 0) &&
                    ((kernel_d_v & 3) == 0);
                if (v_aligned)
                {
                    constexpr int v_vecs = cols_per_block / 4;
                    for (int cell = tid; cell < input_tile_rows * v_vecs;
                         cell += kernel_block_size)
                    {
                        const int tile_row = t + cell / v_vecs;
                        const int col = blockIdx.y * cols_per_block + (cell % v_vecs) * 4;
                        if (tile_row < effective_seq_len && col + 3 < kernel_d_v)
                            *reinterpret_cast<float4*>(v_tile + cell * 4) =
                                *reinterpret_cast<const float4*>(
                                    V + (request_row_base + tile_row) * v_stride +
                                    h * kernel_d_v + col);
                    }
                }
                else
                {
                    for (int cell = tid; cell < input_tile_rows * cols_per_block;
                         cell += kernel_block_size)
                    {
                        const int tile_row = t + cell / cols_per_block;
                        const int col = blockIdx.y * cols_per_block + cell % cols_per_block;
                        if (tile_row < effective_seq_len && col < kernel_d_v)
                            v_tile[cell] = V[(request_row_base + tile_row) * v_stride +
                                h * kernel_d_v + col];
                    }
                }
                __syncthreads();
            }
        }
        else
        {
            for (int i = tid; i < kernel_d_k; i += kernel_block_size)
            {
                q_local[i] = q_src[i];
                k_local[i] = k_src[i];
            }
            __syncthreads();
        }

        if constexpr (!CACHE_QK_NORMALIZATION)
        {
            if (use_qk_l2norm) {
                /*
                 * Q and K normalization are independent, but both reductions use
                 * the same fixed wavefront and warp ordering.  Keep separate
                 * accumulators and shared-memory lanes so each result remains
                 * byte-identical to the former serial Q-then-K implementation,
                 * while publishing both reductions through one barrier sequence.
                 */
                float q_sum = 0.0f;
                float k_sum = 0.0f;
                for (int i = tid; i < kernel_d_k; i += kernel_block_size)
                {
                    q_sum += q_local[i] * q_local[i];
                    k_sum += k_local[i] * k_local[i];
                }
                for (int offset = 32; offset > 0; offset >>= 1)
                {
                    q_sum += __shfl_xor(q_sum, offset);
                    k_sum += __shfl_xor(k_sum, offset);
                }
                if (tid % 64 == 0)
                {
                    warp_sums[tid / 64] = q_sum;
                    warp_sums[8 + tid / 64] = k_sum;
                }
                __syncthreads();
                if (tid == 0)
                {
                    float q_total = 0.0f;
                    float k_total = 0.0f;
                    for (int w = 0; w < num_warps; ++w)
                    {
                        q_total += warp_sums[w];
                        k_total += warp_sums[8 + w];
                    }
                    warp_sums[0] = q_total;
                    warp_sums[8] = k_total;
                }
                __syncthreads();

                const float q_inv =
                    scale / sqrtf(warp_sums[0] + 1e-6f);
                const float k_inv =
                    1.0f / sqrtf(warp_sums[8] + 1e-6f);
                for (int i = tid; i < kernel_d_k; i += kernel_block_size)
                {
                    q_local[i] *= q_inv;
                    k_local[i] *= k_inv;
                }
                __syncthreads();
            } else {
                for (int i = tid; i < kernel_d_k; i += kernel_block_size)
                    q_local[i] *= scale;
                __syncthreads();
            }
        }

        const float decay = gate_decay[t];
        const float beta_h = gate_beta[t];

        // K is immutable for both recurrence passes. Retain this lane's key
        // partition across the delta-publication barrier instead of issuing a
        // second LDS read for every state update. The affine state addresses
        // above leave room for these values without private-memory spills.
        float k_registers[rows_per_split];
        if constexpr ((rows_per_split & 3) == 0 && (kernel_d_k & 3) == 0)
        {
            const float4* k_local4 = reinterpret_cast<const float4*>(k_local + input_key_begin);
#pragma unroll
            for (int key4 = 0; key4 < rows_per_split / 4; ++key4)
            {
                const float4 kv4 = k_local4[key4];
                k_registers[key4 * 4 + 0] = kv4.x;
                k_registers[key4 * 4 + 1] = kv4.y;
                k_registers[key4 * 4 + 2] = kv4.z;
                k_registers[key4 * 4 + 3] = kv4.w;
            }
        }
        else
        {
#pragma unroll
            for (int key = 0; key < rows_per_split; ++key)
                k_registers[key] = k_local[input_key_begin + input_key_step * key];
        }

        // =================================================================
        // DECODE-EQUIVALENT register-cached state processing
        // Pass 1: round decay once into the resident state, then observe it.
        //
        // The canonical recurrence is `S = S * decay`, `kv = S^T k`, then
        // `S = S + k outer delta`. ROCm M=1/grouped decode, CUDA, and CPU use
        // this same rounded intermediate. Reusing it removes one dependency-
        // chained multiply per state cell without changing the GDN equation.
        // =================================================================
        float partial_kv = 0.0f;
        if (vi < kernel_d_v) {
#define LLAMINAR_ROCM_GDN_DECAY_OBSERVE(OFFSET, MEMBER)                       \
            MEMBER *= decay;                                                  \
            partial_kv += MEMBER * k_registers[OFFSET]
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(0, sc0);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(1, sc1);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(2, sc2);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(3, sc3);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(4, sc4);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(5, sc5);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(6, sc6);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(7, sc7);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(8, sc8);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(9, sc9);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(10, sc10);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(11, sc11);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(12, sc12);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(13, sc13);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(14, sc14);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(15, sc15);
            if constexpr (STATIC_D_K == 128)
            {
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(16, sc16);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(17, sc17);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(18, sc18);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(19, sc19);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(20, sc20);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(21, sc21);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(22, sc22);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(23, sc23);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(24, sc24);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(25, sc25);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(26, sc26);
                if constexpr (kUsesExplicitLdsStateTail)
                {
                    float tail_state =
                        state_tail[0 * kernel_block_size + tid] * decay;
                    state_tail[0 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[27];

                    tail_state =
                        state_tail[1 * kernel_block_size + tid] * decay;
                    state_tail[1 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[28];

                    tail_state =
                        state_tail[2 * kernel_block_size + tid] * decay;
                    state_tail[2 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[29];

                    tail_state =
                        state_tail[3 * kernel_block_size + tid] * decay;
                    state_tail[3 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[30];

                    tail_state =
                        state_tail[4 * kernel_block_size + tid] * decay;
                    state_tail[4 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[31];
                }
                else
                {
                    sc27 *= decay; partial_kv += sc27 * k_registers[27];
                    sc28 *= decay; partial_kv += sc28 * k_registers[28];
                    sc29 *= decay; partial_kv += sc29 * k_registers[29];
                    sc30 *= decay; partial_kv += sc30 * k_registers[30];
                    sc31 *= decay; partial_kv += sc31 * k_registers[31];
                }
            }
#undef LLAMINAR_ROCM_GDN_DECAY_OBSERVE
        }
        if constexpr (!CACHE_QK_NORMALIZATION)
        {
            reduce_kv[tid] = partial_kv;
            __syncthreads();
        }

        // Reduce kv across splits and compute delta
        float delta = 0.0f;
        if (vi < kernel_d_v) {
            int reduction_col = 0;
            if constexpr (CACHE_QK_NORMALIZATION)
            {
                reduction_col = column_in_block;
            }
            else if constexpr (STATIC_BLOCK_SIZE == 256)
            {
                /*
                 * Keep this invariant address out of the 425-row live range.
                 * Clang otherwise hoists `tid % 64` before the loop, exhausts
                 * the 128-VGPR two-wave budget, and spills the address through
                 * private memory. The volatile instruction creates the same
                 * integer column locally and lets it die after this reduction.
                 */
                asm volatile(
                    "v_and_b32_e32 %0, 63, %1"
                    : "=v"(reduction_col)
                    : "v"(tid));
            }
            else
            {
                reduction_col = tid % cols_per_block;
            }
            float kv = 0.0f;
            for (int s = 0; s < ROW_SPLIT; s++)
            {
                if constexpr (CACHE_QK_NORMALIZATION)
                    kv += __shfl(partial_kv,
                        tid % columns_per_wave + s * columns_per_wave, 64);
                else
                    kv += reduce_kv[reduction_col + s * cols_per_block];
            }
            const float value = CACHE_QK_NORMALIZATION
                ? v_tile[(t % input_tile_rows) * cols_per_block + reduction_col]
                : v_src[vi];
            delta = (value - kv) * beta_h;
        }

        // =================================================================
        // Pass 2: Update state + accumulate output (all in registers)
        // =================================================================
        // Stage Q independently of the dependent output FMA chain. K and Q
        // lifetimes overlap here deliberately; compiler spill certification
        // proves this remains a register-only operation for the selected ISA.
        float q_registers[rows_per_split];
        if constexpr (CACHE_QK_NORMALIZATION)
        {
            if constexpr ((rows_per_split & 3) == 0 && (kernel_d_k & 3) == 0)
            {
                const float4* q_local4 = reinterpret_cast<const float4*>(q_local + input_key_begin);
#pragma unroll
                for (int key4 = 0; key4 < rows_per_split / 4; ++key4)
                {
                    const float4 qv4 = q_local4[key4];
                    q_registers[key4 * 4 + 0] = qv4.x;
                    q_registers[key4 * 4 + 1] = qv4.y;
                    q_registers[key4 * 4 + 2] = qv4.z;
                    q_registers[key4 * 4 + 3] = qv4.w;
                }
            }
            else
            {
#pragma unroll
                for (int key = 0; key < rows_per_split; ++key)
                    q_registers[key] = q_local[input_key_begin + input_key_step * key];
            }
        }
        float partial_out = 0.0f;
        if (vi < kernel_d_v) {
#define LLAMINAR_ROCM_GDN_UPDATE_PROJECT(OFFSET, MEMBER)                      \
            MEMBER += k_registers[OFFSET] * delta;                            \
            partial_out += MEMBER * (CACHE_QK_NORMALIZATION ? q_registers[OFFSET] \
                : q_local[input_key_begin + input_key_step * OFFSET])
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(0, sc0);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(1, sc1);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(2, sc2);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(3, sc3);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(4, sc4);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(5, sc5);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(6, sc6);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(7, sc7);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(8, sc8);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(9, sc9);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(10, sc10);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(11, sc11);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(12, sc12);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(13, sc13);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(14, sc14);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(15, sc15);
            if constexpr (STATIC_D_K == 128)
            {
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(16, sc16);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(17, sc17);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(18, sc18);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(19, sc19);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(20, sc20);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(21, sc21);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(22, sc22);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(23, sc23);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(24, sc24);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(25, sc25);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(26, sc26);
                if constexpr (kUsesExplicitLdsStateTail)
                {
                    float tail_state =
                        state_tail[0 * kernel_block_size + tid] +
                        k_registers[27] * delta;
                    state_tail[0 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 27];

                    tail_state =
                        state_tail[1 * kernel_block_size + tid] +
                        k_registers[28] * delta;
                    state_tail[1 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 28];

                    tail_state =
                        state_tail[2 * kernel_block_size + tid] +
                        k_registers[29] * delta;
                    state_tail[2 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 29];

                    tail_state =
                        state_tail[3 * kernel_block_size + tid] +
                        k_registers[30] * delta;
                    state_tail[3 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 30];

                    tail_state =
                        state_tail[4 * kernel_block_size + tid] +
                        k_registers[31] * delta;
                    state_tail[4 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 31];
                }
                else
                {
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(27, sc27);
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(28, sc28);
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(29, sc29);
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(30, sc30);
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(31, sc31);
                }
            }
#undef LLAMINAR_ROCM_GDN_UPDATE_PROJECT
        }
        if (SNAPSHOTS == GdnPrefillSnapshots::BoundedRows &&
            state_snapshots && row < max_snapshot_rows && vi < kernel_d_v) {
            float *snapshot =
                state_snapshots +
                (size_t)row * snapshot_stride_floats +
                (size_t)h * kernel_d_k * kernel_d_v;
            snapshot[(j_start +  0) * kernel_d_v + vi] = sc0;
            snapshot[(j_start +  1) * kernel_d_v + vi] = sc1;
            snapshot[(j_start +  2) * kernel_d_v + vi] = sc2;
            snapshot[(j_start +  3) * kernel_d_v + vi] = sc3;
            snapshot[(j_start +  4) * kernel_d_v + vi] = sc4;
            snapshot[(j_start +  5) * kernel_d_v + vi] = sc5;
            snapshot[(j_start +  6) * kernel_d_v + vi] = sc6;
            snapshot[(j_start +  7) * kernel_d_v + vi] = sc7;
            snapshot[(j_start +  8) * kernel_d_v + vi] = sc8;
            snapshot[(j_start +  9) * kernel_d_v + vi] = sc9;
            snapshot[(j_start + 10) * kernel_d_v + vi] = sc10;
            snapshot[(j_start + 11) * kernel_d_v + vi] = sc11;
            snapshot[(j_start + 12) * kernel_d_v + vi] = sc12;
            snapshot[(j_start + 13) * kernel_d_v + vi] = sc13;
            snapshot[(j_start + 14) * kernel_d_v + vi] = sc14;
            snapshot[(j_start + 15) * kernel_d_v + vi] = sc15;
            if constexpr (STATIC_D_K == 128)
            {
                snapshot[(j_start + 16) * kernel_d_v + vi] = sc16;
                snapshot[(j_start + 17) * kernel_d_v + vi] = sc17;
                snapshot[(j_start + 18) * kernel_d_v + vi] = sc18;
                snapshot[(j_start + 19) * kernel_d_v + vi] = sc19;
                snapshot[(j_start + 20) * kernel_d_v + vi] = sc20;
                snapshot[(j_start + 21) * kernel_d_v + vi] = sc21;
                snapshot[(j_start + 22) * kernel_d_v + vi] = sc22;
                snapshot[(j_start + 23) * kernel_d_v + vi] = sc23;
                snapshot[(j_start + 24) * kernel_d_v + vi] = sc24;
                snapshot[(j_start + 25) * kernel_d_v + vi] = sc25;
                snapshot[(j_start + 26) * kernel_d_v + vi] = sc26;
                if constexpr (kUsesExplicitLdsStateTail)
                {
                    snapshot[(j_start + 27) * kernel_d_v + vi] =
                        state_tail[0 * kernel_block_size + tid];
                    snapshot[(j_start + 28) * kernel_d_v + vi] =
                        state_tail[1 * kernel_block_size + tid];
                    snapshot[(j_start + 29) * kernel_d_v + vi] =
                        state_tail[2 * kernel_block_size + tid];
                    snapshot[(j_start + 30) * kernel_d_v + vi] =
                        state_tail[3 * kernel_block_size + tid];
                    snapshot[(j_start + 31) * kernel_d_v + vi] =
                        state_tail[4 * kernel_block_size + tid];
                }
                else
                {
                    snapshot[(j_start + 27) * kernel_d_v + vi] = sc27;
                    snapshot[(j_start + 28) * kernel_d_v + vi] = sc28;
                    snapshot[(j_start + 29) * kernel_d_v + vi] = sc29;
                    snapshot[(j_start + 30) * kernel_d_v + vi] = sc30;
                    snapshot[(j_start + 31) * kernel_d_v + vi] = sc31;
                }
            }
        }
        if constexpr (!CACHE_QK_NORMALIZATION)
        {
            reduce_out[tid] = partial_out;
            __syncthreads();
        }

        // Every source lane must participate in a wave shuffle. Exchanging
        // values inside the writer-only branch would read inactive partitions.
        float wave_output = 0.0f;
        if constexpr (CACHE_QK_NORMALIZATION)
        {
            for (int s = 0; s < ROW_SPLIT; ++s)
                wave_output += __shfl(partial_out,
                    tid % columns_per_wave + s * columns_per_wave, 64);
        }
        // Reduce output and write (only split_id=0 writes).
        if (vi < kernel_d_v && key_partition == 0) {
            int reduction_col = 0;
            if constexpr (!CACHE_QK_NORMALIZATION && STATIC_BLOCK_SIZE == 256)
            {
                asm volatile(
                    "v_and_b32_e32 %0, 63, %1"
                    : "=v"(reduction_col)
                    : "v"(tid));
            }
            else
            {
                reduction_col = tid % cols_per_block;
            }
            float out_vi = wave_output;
            if constexpr (!CACHE_QK_NORMALIZATION)
            {
                for (int s = 0; s < ROW_SPLIT; s++)
                    out_vi += reduce_out[reduction_col + s * cols_per_block];
            }
            o_dst[vi] = out_vi;
        }
    }

    // =====================================================================
    // Write state back to global memory ONCE at the end
    // =====================================================================
    if (vi < kernel_d_v) {
        S_updated[(j_start +  0) * kernel_d_v + vi] = sc0;
        S_updated[(j_start +  1) * kernel_d_v + vi] = sc1;
        S_updated[(j_start +  2) * kernel_d_v + vi] = sc2;
        S_updated[(j_start +  3) * kernel_d_v + vi] = sc3;
        S_updated[(j_start +  4) * kernel_d_v + vi] = sc4;
        S_updated[(j_start +  5) * kernel_d_v + vi] = sc5;
        S_updated[(j_start +  6) * kernel_d_v + vi] = sc6;
        S_updated[(j_start +  7) * kernel_d_v + vi] = sc7;
        S_updated[(j_start +  8) * kernel_d_v + vi] = sc8;
        S_updated[(j_start +  9) * kernel_d_v + vi] = sc9;
        S_updated[(j_start + 10) * kernel_d_v + vi] = sc10;
        S_updated[(j_start + 11) * kernel_d_v + vi] = sc11;
        S_updated[(j_start + 12) * kernel_d_v + vi] = sc12;
        S_updated[(j_start + 13) * kernel_d_v + vi] = sc13;
        S_updated[(j_start + 14) * kernel_d_v + vi] = sc14;
        S_updated[(j_start + 15) * kernel_d_v + vi] = sc15;
        if constexpr (STATIC_D_K == 128)
        {
            S_updated[(j_start + 16) * kernel_d_v + vi] = sc16;
            S_updated[(j_start + 17) * kernel_d_v + vi] = sc17;
            S_updated[(j_start + 18) * kernel_d_v + vi] = sc18;
            S_updated[(j_start + 19) * kernel_d_v + vi] = sc19;
            S_updated[(j_start + 20) * kernel_d_v + vi] = sc20;
            S_updated[(j_start + 21) * kernel_d_v + vi] = sc21;
            S_updated[(j_start + 22) * kernel_d_v + vi] = sc22;
            S_updated[(j_start + 23) * kernel_d_v + vi] = sc23;
            S_updated[(j_start + 24) * kernel_d_v + vi] = sc24;
            S_updated[(j_start + 25) * kernel_d_v + vi] = sc25;
            S_updated[(j_start + 26) * kernel_d_v + vi] = sc26;
            if constexpr (kUsesExplicitLdsStateTail)
            {
                S_updated[(j_start + 27) * kernel_d_v + vi] =
                    state_tail[0 * kernel_block_size + tid];
                S_updated[(j_start + 28) * kernel_d_v + vi] =
                    state_tail[1 * kernel_block_size + tid];
                S_updated[(j_start + 29) * kernel_d_v + vi] =
                    state_tail[2 * kernel_block_size + tid];
                S_updated[(j_start + 30) * kernel_d_v + vi] =
                    state_tail[3 * kernel_block_size + tid];
                S_updated[(j_start + 31) * kernel_d_v + vi] =
                    state_tail[4 * kernel_block_size + tid];
            }
            else
            {
                S_updated[(j_start + 27) * kernel_d_v + vi] = sc27;
                S_updated[(j_start + 28) * kernel_d_v + vi] = sc28;
                S_updated[(j_start + 29) * kernel_d_v + vi] = sc29;
                S_updated[(j_start + 30) * kernel_d_v + vi] = sc30;
                S_updated[(j_start + 31) * kernel_d_v + vi] = sc31;
            }
        }
    }
}

// =========================================================================
// Short Conv1d Kernels
// =========================================================================

/**
 * @brief Publish original four-tap convolution and exact compact normalized Q/K.
 * @tparam D_K Original key width64/128; every block retains128 normalization lanes.
 * @details One channel tile owns its original state and raw output. Normalization
 * uses the old two wave64 trees and four ascending leaves, including explicit
 * zeros. The scalar production caller admits exactly one row; retaining the
 * historical terminal/snapshot stores preserves accepted state publication.
 * The compact arena root is disjoint from every original raw/state owner.
 */
template <int D_K>
__global__ __launch_bounds__(128, 2)
void rocm_gdn_scalar_prepared_qk_conv_kernel(
    const float* input, const float* weight, const float* bias,
    const float* initial_state, float* raw, float* updated_state,
    float* snapshots, float* prepared_q, float* prepared_k,
    int rows, int key_heads, int value_heads, int value_width,
    const int* live_rows, int snapshot_stride, int max_snapshot_rows,
    bool normalize_qk)
{
    const int tid = threadIdx.x;
    const int channel = blockIdx.x * D_K + tid;
    const int key_span = key_heads * D_K;
    const int channels = 2 * key_span + value_heads * value_width;
    const bool valid = tid < D_K && channel < channels;
    const bool is_q = blockIdx.x < key_heads;
    const bool is_k = blockIdx.x >= key_heads && blockIdx.x < 2 * key_heads;
    const bool normalized_tile = is_q || is_k;
    const int original_head = is_q ? blockIdx.x : blockIdx.x - key_heads;
    __shared__ float partial[4];
    int effective_rows = rows;
    if (live_rows)
    {
        const int count = *live_rows;
        // Match the original scalar/small-M convolution contract, including
        // its minimum-one row. Recurrence independently owns its true live count.
        effective_rows = count < 1 ? 1 : (count > rows ? rows : count);
    }
    const bool terminal_is_snapshot = snapshots && max_snapshot_rows >= rows;
    const float scale = rsqrtf(static_cast<float>(D_K));
    for (int row = 0; row < rows; ++row)
    {
        float sum = 0.0f;
        if (valid && row < effective_rows)
        {
            // Preserve the old ascending four products from positive zero;
            // neither a reassociated four-term expression nor a fused tree.
            for (int tap = 0; tap < 4; ++tap)
            {
                const int source_row = row - 3 + tap;
                const float value = source_row >= 0
                    ? input[std::size_t(source_row) * channels + channel]
                    : initial_state[std::size_t(channel) * 3 + 3 + source_row];
                sum += value * weight[std::size_t(channel) * 4 + tap];
            }
            if (bias) sum += bias[channel];
            sum = sum / (1.0f + expf(-sum));
        }
        if (valid)
        {
            raw[std::size_t(row) * channels + channel] = sum;
            if (snapshots && row < effective_rows && row < max_snapshot_rows)
            {
                for (int index = 0; index < 3; ++index)
                {
                    const int source_row = row - 2 + index;
                    snapshots[std::size_t(row) * snapshot_stride + std::size_t(channel) * 3 + index] =
                        source_row >= 0
                            ? input[std::size_t(source_row) * channels + channel]
                            : initial_state[std::size_t(channel) * 3 + 3 + source_row];
                }
            }
        }
        // The branch is block-uniform; inactive tail lanes contribute +0 to
        // the historical norm tree and participate in every required barrier.
        if (normalized_tile)
        {
            float prepared = sum;
            if (normalize_qk)
            {
#pragma clang fp contract(off)
                float squared_sum = 0.0f;
                if (tid < D_K) squared_sum += sum * sum;
                for (int offset = 32; offset > 0; offset >>= 1)
                    squared_sum += __shfl_xor(squared_sum, offset);
                if (tid % 64 == 0)
                {
                    partial[tid / 64] = squared_sum;
                    partial[tid / 64 + 2] = 0.0f;
                }
                __syncthreads();
                if (tid == 0)
                {
                    float total = 0.0f;
                    for (int leaf = 0; leaf < 4; ++leaf) total += partial[leaf];
                    partial[0] = total;
                }
                __syncthreads();
                const float inverse = is_q
                    ? scale / sqrtf(partial[0] + 1e-6f)
                    : 1.0f / sqrtf(partial[0] + 1e-6f);
                prepared *= inverse;
            }
            else if (is_q)
                prepared *= scale;
            if (tid < D_K)
            {
                float* destination = is_q ? prepared_q : prepared_k;
                destination[std::size_t(row) * key_span + original_head * D_K + tid] = prepared;
            }
            // Retire all readers before the next row reuses norm partials.
            __syncthreads();
        }
    }
    if (valid && !terminal_is_snapshot)
    {
        for (int index = 0; index < 3; ++index)
        {
            const int source_row = effective_rows - 3 + index;
            updated_state[std::size_t(channel) * 3 + index] = source_row >= 0
                ? input[std::size_t(source_row) * channels + channel]
                : initial_state[std::size_t(channel) * 3 + 3 + source_row];
        }
    }
}

__global__ void rocm_short_conv1d_decode_kernel(
    const float *input,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float *output,
    const float *initial_conv_state,
    float *updated_conv_state,
    int channels, int kernel_size,
    bool apply_silu)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;

    const int ks_minus1 = kernel_size - 1;

    // Compute convolution FIRST using OLD state, then shift
    // (must compute before shift to avoid overwriting state values)
    float sum = 0.0f;
    for (int k = 0; k < ks_minus1; k++)
        sum += initial_conv_state[ch * ks_minus1 + k] * weight[ch * kernel_size + k];
    // Preserve the raw projection before publishing a possibly aliased output.
    const float raw_input = input[ch];
    sum += raw_input * weight[ch * kernel_size + ks_minus1];

    if (bias) sum += bias[ch];
    if (apply_silu)
        sum = sum / (1.0f + expf(-sum));
    output[ch] = sum;

    // Now shift conv_state left by 1, insert new input at the end
    for (int k = 0; k < ks_minus1 - 1; k++)
        updated_conv_state[ch * ks_minus1 + k] =
            initial_conv_state[ch * ks_minus1 + k + 1];
    updated_conv_state[ch * ks_minus1 + ks_minus1 - 1] = raw_input;
}

/**
 * @brief Register-sliding 32-row causal short-conv1d prefill kernel for k=4.
 *
 * Each wave64 owns 64 contiguous channels across 32 consecutive sequence rows,
 * loading each channel's 4 weights once via float4 and sliding the 3-element
 * causal history in registers so every input element is read once instead of
 * four times. Preserves exact left-associative FP32 accumulation, clamping of
 * `effective_seq_len_ptr`, and zeroing of inactive trailing rows.
 */
__global__ __launch_bounds__(64, 4)
void rocm_short_conv1d_prefill_sliding_k4_kernel(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float *__restrict__ output,
    const float *__restrict__ initial_conv_state,
    const int *__restrict__ effective_seq_len_ptr,
    int seq_len, int channels, bool apply_silu)
{
    const int ch = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const int t0 = static_cast<int>(blockIdx.y) * 32;
    if (ch >= channels || t0 >= seq_len)
        return;

    int effective_seq_len = seq_len;
    if (effective_seq_len_ptr)
    {
        const int raw_effective = *effective_seq_len_ptr;
        effective_seq_len = raw_effective < 1 ? 1 : (raw_effective > seq_len ? seq_len : raw_effective);
    }

    const int t1 = min(t0 + 32, seq_len);
    const int live_end = min(t1, effective_seq_len);
    if (t0 < live_end)
    {
        const float4 w = *reinterpret_cast<const float4 *>(weight + static_cast<size_t>(ch) * 4u);
        const float b = bias ? bias[ch] : 0.0f;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        if (t0 >= 3)
        {
            h0 = input[static_cast<size_t>(t0 - 3) * channels + ch];
            h1 = input[static_cast<size_t>(t0 - 2) * channels + ch];
            h2 = input[static_cast<size_t>(t0 - 1) * channels + ch];
        }
        else if (initial_conv_state)
        {
            h0 = initial_conv_state[static_cast<size_t>(ch) * 3u + 0u];
            h1 = initial_conv_state[static_cast<size_t>(ch) * 3u + 1u];
            h2 = initial_conv_state[static_cast<size_t>(ch) * 3u + 2u];
        }
        for (int t = t0; t < live_end; ++t)
        {
            const float x = input[static_cast<size_t>(t) * channels + ch];
            float sum = 0.0f;
            sum += h0 * w.x;
            sum += h1 * w.y;
            sum += h2 * w.z;
            sum += x * w.w;
            if (bias)
                sum += b;
            if (apply_silu)
                sum = sum / (1.0f + expf(-sum));
            output[static_cast<size_t>(t) * channels + ch] = sum;
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
    }
    for (int t = max(t0, live_end); t < t1; ++t)
        output[static_cast<size_t>(t) * channels + ch] = 0.0f;
}

/**
 * @brief Single-launch in-place causal k=4 short convolution + final state update for prefill.
 *
 * Each lane owns one channel across `t = 0..seq_len-1`, sliding the 3-element causal history
 * in registers so `input == output` updates in-place with zero scratch buffer copy and zero
 * secondary state-update launch while preserving exact left-associative FP32 arithmetic.
 */
__global__ __launch_bounds__(64, 4)
void rocm_short_conv1d_prefill_inplace_k4_kernel(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float *__restrict__ output,
    const float *initial_conv_state,
    float *updated_conv_state,
    const int *__restrict__ effective_seq_len_ptr,
    int seq_len, int channels, bool apply_silu)
{
    const int ch = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (ch >= channels)
        return;

    int effective_seq_len = seq_len;
    if (effective_seq_len_ptr)
    {
        const int raw_effective = *effective_seq_len_ptr;
        effective_seq_len = raw_effective < 1 ? 1 : (raw_effective > seq_len ? seq_len : raw_effective);
    }

    const float4 w = *reinterpret_cast<const float4 *>(weight + static_cast<size_t>(ch) * 4u);
    const float b = bias ? bias[ch] : 0.0f;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    if (initial_conv_state)
    {
        const size_t sbase = static_cast<size_t>(ch) * 3u;
        h0 = initial_conv_state[sbase + 0u];
        h1 = initial_conv_state[sbase + 1u];
        h2 = initial_conv_state[sbase + 2u];
    }

    for (int t = 0; t < effective_seq_len; ++t)
    {
        const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(channels) + static_cast<size_t>(ch);
        const float x = input[idx];
        float sum = 0.0f;
        sum += h0 * w.x;
        sum += h1 * w.y;
        sum += h2 * w.z;
        sum += x * w.w;
        if (bias)
            sum += b;
        if (apply_silu)
            sum = sum / (1.0f + expf(-sum));
        output[idx] = sum;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    for (int t = effective_seq_len; t < seq_len; ++t)
        output[static_cast<size_t>(t) * static_cast<size_t>(channels) + static_cast<size_t>(ch)] = 0.0f;

    if (updated_conv_state)
    {
        const size_t sbase = static_cast<size_t>(ch) * 3u;
        updated_conv_state[sbase + 0u] = h0;
        updated_conv_state[sbase + 1u] = h1;
        updated_conv_state[sbase + 2u] = h2;
    }
}

__global__ void rocm_short_conv1d_prefill_kernel(
    const float *__restrict__ input,
    const float *__restrict__ weight,
    const float *__restrict__ bias,
    float *__restrict__ output,
    const float *__restrict__ initial_conv_state,
    const int *__restrict__ effective_seq_len_ptr,
    float *__restrict__ state_snapshots,
    int snapshot_stride_floats,
    int max_snapshot_rows,
    int seq_len, int channels, int kernel_size,
    bool apply_silu)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int ks_minus1 = kernel_size - 1;
    int total = seq_len * channels;
    if (idx >= total) return;

    int effective_seq_len = seq_len;
    if (effective_seq_len_ptr)
    {
        const int raw_effective = *effective_seq_len_ptr;
        effective_seq_len = raw_effective < 1 ? 1 : (raw_effective > seq_len ? seq_len : raw_effective);
    }

    int t = idx / channels;
    int ch = idx % channels;

    float sum = 0.0f;
    if (t < effective_seq_len) {
        for (int k = 0; k < kernel_size; k++) {
            int src_t = t - ks_minus1 + k;
            float val = 0.0f;
            if (src_t >= 0)
                val = input[src_t * channels + ch];
            else if (initial_conv_state)
                val = initial_conv_state[ch * ks_minus1 + ks_minus1 + src_t];
            sum += val * weight[ch * kernel_size + k];
        }

        if (bias) sum += bias[ch];
        if (apply_silu)
            sum = sum / (1.0f + expf(-sum));
    }
    output[t * channels + ch] = sum;

    if (state_snapshots && t < effective_seq_len && t < max_snapshot_rows) {
        float *snapshot =
            state_snapshots +
            (size_t)t * snapshot_stride_floats +
            (size_t)ch * ks_minus1;
        for (int state_idx = 0; state_idx < ks_minus1; ++state_idx) {
            int src_t = t - ks_minus1 + 1 + state_idx;
            snapshot[state_idx] =
                (src_t >= 0) ? input[src_t * channels + ch]
                             : (initial_conv_state ? initial_conv_state[ch * ks_minus1 + ks_minus1 + src_t] : 0.0f);
        }
    }
}

/**
 * @brief Decode-equivalent grouped short-conv kernel for MTP verifier rows.
 *
 * The ordinary prefill route needs two launches so the final live state cannot
 * race with threads that still read the old state. A verifier already needs
 * every post-row history, so this kernel assigns one lane to each channel,
 * walks the runtime-sized matrix in causal order, publishes each snapshot, and
 * commits speculative state once all reads from the old channel history finish.
 * There is one launch for the complete matrix and no row replay.
 */
template<bool AliasedSnapshot = false, bool AliasedK4 = false>
__global__ void rocm_short_conv1d_small_m_kernel(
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
    bool apply_silu)
{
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

    const float *channel_weight = weight + static_cast<size_t>(ch) * kernel_size;
    const float *channel_initial_state =
        initial_conv_state
            ? initial_conv_state + static_cast<size_t>(ch) * ks_minus1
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
                static_cast<size_t>(t) * snapshot_stride_floats +
                static_cast<size_t>(ch) * ks_minus1;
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
            updated_conv_state + static_cast<size_t>(ch) * ks_minus1;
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

/** @brief Exact QFN TP4 verifier convolution shape and borrowed producer/state owners. */
inline constexpr int convChannels = 2560;
inline constexpr int convTaps = 4;
inline constexpr int convHistory = convTaps - 1;

/** @brief Borrow complete existing GDN QKV, state, and output planes. */
struct ConvBindings
{
    const float* input;
    const float* weight;
    const float* initial;
    const int* liveRows;
    float* output;
    float* snapshots;
    int snapshotStride;
    int capacity;
};

/** @brief One wave64 CTA spans contiguous channels and reuses every tap across live rows. */
__global__ __launch_bounds__(64) void qfn_short_conv1d_k4_verifier(ConvBindings args)
{
    const int channel = int(blockIdx.x) * 64 + int(threadIdx.x);
    const int published = __builtin_amdgcn_readfirstlane(*args.liveRows);
    const int live = published < 1 ? 1 : (published > args.capacity ? args.capacity : published);
    const auto* weight = args.weight + channel * convTaps;
    const float w0 = weight[0], w1 = weight[1], w2 = weight[2], w3 = weight[3];
    const auto* initial = args.initial + channel * convHistory;
    float h0 = initial[0], h1 = initial[1], h2 = initial[2];

    // Each register is the exact original source for the corresponding tap.
    // Shift their ownership after the multiply chain and publish immutable
    // per-prefix history directly from those same values.
    for (int row = 0; row < live; ++row)
    {
        const float input = args.input[row * convChannels + channel];
        float sum = 0.0f;
        sum += h0 * w0;
        sum += h1 * w1;
        sum += h2 * w2;
        sum += input * w3;
        args.output[row * convChannels + channel] = sum / (1.0f + expf(-sum));

        auto* snapshot = args.snapshots + row * args.snapshotStride + channel * convHistory;
        snapshot[0] = h1;
        snapshot[1] = h2;
        snapshot[2] = input;
        h0 = h1;
        h1 = h2;
        h2 = input;
    }
    for (int row = live; row < args.capacity; ++row)
        args.output[row * convChannels + channel] = 0.0f;
}

__global__ void rocm_short_conv1d_state_update_kernel(
    const float *__restrict__ input,
    const float *initial_conv_state,
    float *updated_conv_state,
    const int *__restrict__ effective_seq_len_ptr,
    int seq_len, int channels, int kernel_size)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels || !initial_conv_state || !updated_conv_state) return;

    int ks_minus1 = kernel_size - 1;
    if (ks_minus1 <= 0) return;

    int effective_seq_len = seq_len;
    if (effective_seq_len_ptr)
    {
        const int raw_effective = *effective_seq_len_ptr;
        effective_seq_len = raw_effective < 1 ? 1 : (raw_effective > seq_len ? seq_len : raw_effective);
    }

    const float *initial_state = initial_conv_state + ch * ks_minus1;
    float *updated_state = updated_conv_state + ch * ks_minus1;
    for (int state_idx = 0; state_idx < ks_minus1; ++state_idx) {
        int src_t = effective_seq_len - ks_minus1 + state_idx;
        updated_state[state_idx] =
            (src_t >= 0 && src_t < effective_seq_len) ? input[src_t * channels + ch]
                                                       : initial_state[ks_minus1 + src_t];
    }
}

/**
 * @brief Grouped short-conv for tiny request-local row groups.
 *
 * A lane owns one `(request, channel)` pair for the complete row group. This
 * preserves serial decode's causal accumulation order, zeroes padding, writes
 * request-indexed snapshots, and commits one request-owned live state in a
 * single HIP launch.
 */
__global__ void rocm_short_conv1d_batched_small_m_kernel(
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
    bool apply_silu)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int request = blockIdx.y;
    if (ch >= channels || request >= request_count)
        return;

    const int ks_minus1 = kernel_size - 1;
    if (ks_minus1 <= 0)
        return;

    const int raw_real_len = request_seq_lens[request];
    const int real_len =
        raw_real_len < 0 ? 0 :
        (raw_real_len > request_seq_len ? request_seq_len : raw_real_len);
    const size_t row_base =
        static_cast<size_t>(request) *
        static_cast<size_t>(request_seq_len);
    const size_t element_base = row_base * static_cast<size_t>(channels);
    const size_t state_base =
        static_cast<size_t>(request) *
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
                        : channel_initial_state[ks_minus1 + src_t];
            }
        }
    }

    const bool terminal_state_is_snapshotted =
        state_snapshots != nullptr &&
        max_snapshot_rows >= request_count * request_seq_len;
    if (!terminal_state_is_snapshotted)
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
 * Threads cover `(request, row, channel)` directly. Causal indexing is always
 * request-relative, and the companion commit kernel publishes terminal state
 * only after every output thread has finished reading the initial state bank.
 */
__global__ void rocm_short_conv1d_batched_prefill_kernel(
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
__global__ void rocm_short_conv1d_batched_state_update_kernel(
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
// GatedRMSNorm Kernel — Cooperative (one block per normalization group)
//
// Old kernel: 1 thread per group → for decode (seq_len=1), only 20 threads
//   across the entire GPU. Each thread sequentially loops over norm_dim.
// New kernel: 1 block per group → all threads cooperate on the reduction.
//   With norm_dim=128 and 128 threads/block, each thread handles 1 element.
//   Uses warp shuffle reduction (no shared memory for the sum).
//   Register-caches input values to avoid re-reading from global memory.
// =========================================================================

/** @brief Normalize one immutable group without bounded private input arrays.
 * @details Cache the first value in a scalar register, covering native128-wide
 * heads completely. Larger groups reread later coalesced elements after the
 * identical reduction, retaining arithmetic while removing a hidden width cap.
 */
__global__ void rocm_gated_rmsnorm_kernel(
    const float *__restrict__ input,
    const float *__restrict__ gate,
    const float *__restrict__ gamma,
    float *__restrict__ output,
    int total_work,
    int n_groups,
    int norm_dim,
    int d_model,
    int gamma_period,
    float eps,
    bool subtract_one,
    llaminar2::GatedNormActivation gate_activation)
{
    // One block per (seq_position, group) pair
    const int work_idx = blockIdx.x;
    if (work_idx >= total_work) return;

    const int t = work_idx / n_groups;
    const int g = work_idx % n_groups;
    const int offset = t * d_model + g * norm_dim;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    // Pass 1: Each thread handles its slice of norm_dim, accumulate sum_sq
    float first_value = 0.0f;

    float sum_sq = 0.0f;
    for (int j = tid; j < norm_dim; j += block_size) {
        float v = input[offset + j];
        if(j==tid) first_value=v;
        sum_sq += v * v;
    }

    // Warp shuffle reduction (64-wide wavefronts on GCN/CDNA)
    for (int offset_s = 32; offset_s > 0; offset_s >>= 1)
        sum_sq += __shfl_xor(sum_sq, offset_s);

    // Cross-wavefront reduction via shared memory
    const int lane = tid & 63;
    const int warp_id = tid >> 6;
    const int num_warps = (block_size + 63) >> 6;

    __shared__ float warp_sums[4]; // max 256 threads = 4 wavefronts
    if (lane == 0) warp_sums[warp_id] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; w++) total += warp_sums[w];
        warp_sums[0] = total;
    }
    __syncthreads();

    float inv_rms = rsqrtf(warp_sums[0] / (float)norm_dim + eps);

    // Pass 2: Normalize with register-cached values
    for (int j = tid; j < norm_dim; j += block_size) {
        float normalized = (j==tid?first_value:input[offset+j]) * inv_rms;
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
        output[offset + j] = normalized * gamma_eff * gate_act;
    }
}

/** @brief Internal borrowed destination; the prepared invocation retains its owner. */
struct GatedNormSingleQ8Destination { std::int8_t* bytes;float* scales; };
/**
 * @brief Retain the green aligned128 norm/Q8 numeric program without reassociation.
 * @details The function body is the retained rows/sums prototype verbatim apart
 * from its private ABI names. Only<true,false,false> is instantiated here:
 * ordinaryM1 owns full FP32/Q8/scales; sums remain untouched as in the original
 * scalar quantizer/consumer. Other row programs keep their existing kernels.
 */
template <bool Fixed128, bool Masked, bool WithSums>
__device__ __forceinline__ void
rocm_gated_norm_single_q8_production_body(const float *input,
                               const float *__restrict__ gate,
                               const float *__restrict__ gamma,
                               float *output,
                               int total_work,
                               int n_groups,
                               int runtime_norm_dim,
                               int d_model,
                               int runtime_gamma_period,
                               float eps,
                               bool subtract_one,
                               llaminar2::GatedNormActivation gate_activation,
                               GatedNormSingleQ8Destination destination,
                               bool quantize_row,
                               std::int32_t *sums)
{
    // One block per (seq_position, group) pair
    const int work_idx = blockIdx.x;
    if (work_idx >= total_work)
        return;

    const int norm_dim = Fixed128 ? 128 : runtime_norm_dim;
    const int gamma_period = Fixed128 ? 128 : runtime_gamma_period;
    int offset;
    if constexpr (Fixed128)
    {
        // For divisible rows, flattened group ownership equals the original
        // row/group mapping at every M. No query/context threshold is involved.
        offset = work_idx * 128;
    }
    else
    {
        const int t = work_idx / n_groups;
        const int g = work_idx % n_groups;
        offset = t * d_model + g * norm_dim;
    }
    const int tid = threadIdx.x;
    const int block_size = Fixed128 ? 128 : blockDim.x;

    // Pass 1: Each thread handles its slice of norm_dim, accumulate sum_sq
    float first_value = 0.0f;

    float sum_sq = 0.0f;
    for (int j = tid; j < norm_dim; j += block_size)
    {
        float v = input[offset + j];
        if (j == tid)
            first_value = v;
        sum_sq += v * v;
    }

    // Warp shuffle reduction (64-wide wavefronts on GCN/CDNA)
    for (int offset_s = 32; offset_s > 0; offset_s >>= 1)
        sum_sq += __shfl_xor(sum_sq, offset_s);

    // Cross-wavefront reduction via shared memory
    const int lane = tid & 63;
    const int warp_id = tid >> 6;
    const int num_warps = (block_size + 63) >> 6;

    __shared__ float warp_sums[4]; // max 256 threads = 4 wavefronts
    if (lane == 0)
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

    float inv_rms = rsqrtf(warp_sums[0] / (float)runtime_norm_dim + eps);

    // Pass 2: Normalize with register-cached values
    for (int j = tid; j < norm_dim; j += block_size)
    {
        float normalized = (j == tid ? first_value : input[offset + j]) * inv_rms;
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
        // The original final FP32 value remains an observable full tensor store.
        // FP32 register arithmetic has the same final rounding point; byte gates
        // certify its use here rather than assuming expression reuse is proof.
        const float value = normalized * gamma_eff * gate_act;
        output[offset + j] = value;
        if constexpr (Masked)
        {
            // This predicate cannot skip physical normalization or its store.
            // Original request holes own only quantized publication extents.
            if (!quantize_row)
                continue;
        }
        float maximum = fabsf(value);
// Four independent32-value blocks per128-thread norm CTA. Width32
// prevents adjacent logical blocks sharing a physical wave64 maximum.
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1)
            maximum = fmaxf(maximum, __shfl_down(maximum, shift, 32));
        maximum = __shfl(maximum, 0, 32);
        const float scale = llaminar2::rocm::decode_equivalent::q8Scale(maximum);
        const float inverse = 1.0f / scale;
        const int element = offset + j;
        if ((tid & 31) == 0)
            destination.scales[element / 32] = scale;
        if constexpr (WithSums)
        {
            const int q = llaminar2::rocm::decode_equivalent::quantizeQ8(value, inverse);
            destination.bytes[element] = static_cast<int8_t>(q);
            int sum = q;
#pragma unroll
            for (int shift = 16; shift > 0; shift >>= 1)
                sum += __shfl_down(sum, shift, 32);
            if ((tid & 31) == 0)
                sums[element / 32] = sum;
        }
        else
        {
            destination.bytes[element] =
                static_cast<int8_t>(llaminar2::rocm::decode_equivalent::quantizeQ8(value, inverse));
        }
    }
}
/** @brief One original head per CTA (rows >= 1, live_rows-aware); persistent scratch belongs to caller. */
__global__ void rocm_gdn_gated_norm_single_q8_kernel(llaminar2::rocm::GatedNormSingleQ8Input input)
{
    const int heads_per_row = input.columns / 128;
    if (input.live_rows)
    {
        const int live = *input.live_rows;
        if (live < 0 || live > input.rows) __builtin_trap();
        if (static_cast<int>(blockIdx.x) / heads_per_row >= live) return;
    }
    const auto& p=input.parameters;
    rocm_gated_norm_single_q8_production_body<true,false,false>(input.input,input.gate,
        input.gamma,input.output,input.rows*heads_per_row,heads_per_row,p.norm_dim,
        input.columns,p.gamma_period,p.eps,p.subtract_one,p.activation,
        {input.quant,input.scales},true,nullptr);
}

/** @brief Wave64-per-head GatedRMSNorm + SingleQ8 (4 heads/CTA, 0 barriers, 128B coalesced Q8 store, 0-ULP bit-exact). */
__global__ __launch_bounds__(256, 4)
void rocm_gdn_gated_norm_single_q8_wave64_kernel(llaminar2::rocm::GatedNormSingleQ8Input input)
{
#if defined(__GFX9__)
    const int heads_per_row = input.columns / 128;
    const int total_heads = input.rows * heads_per_row;
    const int wave = static_cast<int>(threadIdx.x) >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int head = static_cast<int>(blockIdx.x) * 4 + wave;
    if (head >= total_heads) return;
    if (input.live_rows)
    {
        const int live = *input.live_rows;
        if (live < 0 || live > input.rows) __builtin_trap();
        if (head / heads_per_row >= live) return;
    }
    const auto& p = input.parameters;
    const size_t offset = static_cast<size_t>(head) * 128u;
    const float v0 = input.input[offset + lane];
    const float v1 = input.input[offset + lane + 64];
    float s0 = v0 * v0, s1 = v1 * v1;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) { s0 += __shfl_xor(s0, o, 64); s1 += __shfl_xor(s1, o, 64); }
    // Broadcast lane-0 wave sums so every lane reproduces the exact lane-0 addition tree (0-ULP identical).
    s0 = __shfl(s0, 0, 64);
    s1 = __shfl(s1, 0, 64);
    const float inv_rms = rsqrtf((s0 + s1) / static_cast<float>(p.norm_dim) + p.eps);
    const float gv0 = input.gate[offset + lane];
    const float gv1 = input.gate[offset + lane + 64];
    const float gm0 = input.gamma[lane % p.gamma_period];
    const float gm1 = input.gamma[(lane + 64) % p.gamma_period];
    const float ge0 = p.subtract_one ? (1.0f + gm0) : gm0;
    const float ge1 = p.subtract_one ? (1.0f + gm1) : gm1;
    auto act = [&](float g) __attribute__((always_inline)) -> float {
        if (p.activation == llaminar2::GatedNormActivation::SiLU) return g / (1.0f + expf(-g));
        if (p.activation == llaminar2::GatedNormActivation::Sigmoid) return 1.0f / (1.0f + expf(-g));
        return g;
    };
    const float val0 = (v0 * inv_rms) * ge0 * act(gv0);
    const float val1 = (v1 * inv_rms) * ge1 * act(gv1);
    input.output[offset + lane] = val0;
    input.output[offset + lane + 64] = val1;
    float m0 = fabsf(val0), m1 = fabsf(val1);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) { m0 = fmaxf(m0, __shfl_down(m0, s, 32)); m1 = fmaxf(m1, __shfl_down(m1, s, 32)); }
    m0 = __shfl(m0, 0, 32); m1 = __shfl(m1, 0, 32);
    const float sc0 = llaminar2::rocm::decode_equivalent::q8Scale(m0);
    const float sc1 = llaminar2::rocm::decode_equivalent::q8Scale(m1);
    if ((lane & 31) == 0) {
        const size_t sb = static_cast<size_t>(head) * 4u + static_cast<size_t>(lane >> 5);
        input.scales[sb] = sc0;
        input.scales[sb + 2u] = sc1;
    }
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        llaminar2::rocm::decode_equivalent::quantizeQ8(val0, 1.0f / sc0))));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        llaminar2::rocm::decode_equivalent::quantizeQ8(val1, 1.0f / sc1))));
    const uint32_t p0 = b0 | (__shfl_xor(b0, 1, 64) << 8) | (__shfl_xor(b0, 2, 64) << 16) | (__shfl_xor(b0, 3, 64) << 24);
    const uint32_t p1 = b1 | (__shfl_xor(b1, 1, 64) << 8) | (__shfl_xor(b1, 2, 64) << 16) | (__shfl_xor(b1, 3, 64) << 24);
    const int src_lane = (lane & 15) * 4;
    const uint32_t w0 = __shfl(p0, src_lane, 64);
    const uint32_t w1 = __shfl(p1, src_lane, 64);
    if (lane < 32)
        reinterpret_cast<uint32_t*>(input.quant + offset)[lane] = (lane < 16) ? w0 : w1;
#else
    (void)input;
#endif
}

// =========================================================================
// AttentionOutputGate Kernel
// =========================================================================

__global__ void rocm_attention_output_gate_kernel(
    const float *__restrict__ input,
    const float *__restrict__ gate,
    float *__restrict__ output,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float sig = 1.0f / (1.0f + expf(-gate[idx]));
        output[idx] = sig * input[idx];
    }
}

} // anonymous namespace (kernel functions)

// =========================================================================
// QKV Deinterleave Kernel (for merged QKV buffer on device)
// =========================================================================

namespace {

/** @brief Captured request-local copy; the shared mapping never touches padding. */
__global__ void rocm_gdn_deinterleave_qkv_kernel(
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
 * @brief Fused QKV deinterleave + exact 0-ULP Q/K L2-norm + rsqrt(128) Q scaling.
 *
 * One wave64 handles one (request, row, value_head) of width d_k=d_v=128 with zero
 * workgroup barriers and coalesced 64-lane transactions. Retains the exact two-half
 * wave64 shuffle reduction tree under `#pragma clang fp contract(off)` matching
 * `rocm_gdn_value_major_chunk_forward_kernel`, while eliminating the redundant 4x
 * Q/K pre-pass across value-column CTAs and shrinking recurrence LDS from 26.5 KB
 * to 18.5 KB without mutating read-only alpha/beta inputs.
 */
__global__ __launch_bounds__(64, 4)
void rocm_gdn_deinterleave_qkv_prenorm128_kernel(
    const float *__restrict__ merged,
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    llaminar2::DeviceRequestRowRanges rows,
    int n_k_heads,
    int n_v_heads,
    int global_v_offset)
{
    const int head = static_cast<int>(blockIdx.x);
    const int local_row = static_cast<int>(blockIdx.y);
    const int request = static_cast<int>(blockIdx.z);
    if (head >= n_v_heads || request >= rows.requests())
        return;
    const int live_rows = rows.activeRows(request);
    if (local_row >= live_rows)
        return;

    const int lane = static_cast<int>(threadIdx.x);
    const int row = request * rows.rowsPerRequest() + local_row;
    const int q_src_width = n_k_heads * 128;
    const int q_dst_width = n_v_heads * 128;
    const int source_width = 2 * q_src_width + q_dst_width;

    int src_head = static_cast<int>(
        (std::int64_t{head} + global_v_offset) % n_k_heads);
    if (src_head < 0)
        src_head += n_k_heads;

    const size_t src_row_base = static_cast<size_t>(row) * static_cast<size_t>(source_width);
    const size_t src_q_base = src_row_base + static_cast<size_t>(src_head) * 128u;
    const size_t src_k_base = src_row_base + static_cast<size_t>(q_src_width) + static_cast<size_t>(src_head) * 128u;
    const size_t src_v_base = src_row_base + static_cast<size_t>(2 * q_src_width) + static_cast<size_t>(head) * 128u;

    const float q0 = merged[src_q_base + lane];
    const float q1 = merged[src_q_base + lane + 64];
    const float k0 = merged[src_k_base + lane];
    const float k1 = merged[src_k_base + lane + 64];
    const float v0 = merged[src_v_base + lane];
    const float v1 = merged[src_v_base + lane + 64];

    float q_inv = 0.0f;
    float k_inv = 0.0f;
    {
#pragma clang fp contract(off)
        float q_sum0 = q0 * q0;
        float q_sum1 = q1 * q1;
        float k_sum0 = k0 * k0;
        float k_sum1 = k1 * k1;
        for (int offset = 32; offset > 0; offset >>= 1)
        {
            q_sum0 += __shfl_xor(q_sum0, offset);
            q_sum1 += __shfl_xor(q_sum1, offset);
            k_sum0 += __shfl_xor(k_sum0, offset);
            k_sum1 += __shfl_xor(k_sum1, offset);
        }
        q_sum0 = __shfl(q_sum0, 0, 64);
        q_sum1 = __shfl(q_sum1, 0, 64);
        k_sum0 = __shfl(k_sum0, 0, 64);
        k_sum1 = __shfl(k_sum1, 0, 64);
        float q_total = 0.0f;
        float k_total = 0.0f;
        q_total += q_sum0;
        q_total += q_sum1;
        q_total += 0.0f;
        q_total += 0.0f;
        k_total += k_sum0;
        k_total += k_sum1;
        k_total += 0.0f;
        k_total += 0.0f;
        const float scale = rsqrtf(128.0f);
        q_inv = scale / sqrtf(q_total + 1e-6f);
        k_inv = 1.0f / sqrtf(k_total + 1e-6f);
    }

    const size_t dst_base = static_cast<size_t>(row) * static_cast<size_t>(q_dst_width) +
                            static_cast<size_t>(head) * 128u;
    out_q[dst_base + lane] = q0 * q_inv;
    out_q[dst_base + lane + 64] = q1 * q_inv;
    out_k[dst_base + lane] = k0 * k_inv;
    out_k[dst_base + lane + 64] = k1 * k_inv;
    out_v[dst_base + lane] = v0;
    out_v[dst_base + lane + 64] = v1;
}

/**
 * @brief Publish one captured verifier-state row selected by a device scalar.
 *
 * The accepted-row selector is produced by GPU stochastic verifier metadata.
 * Reading it in this kernel keeps recurrent and short-convolution state
 * publication on the verifier stream and avoids a host synchronization merely
 * to discover the accepted row.  Arena-backed recurrent rows are 16-byte
 * aligned, so the common path moves four FP32 values per memory instruction.
 * A grid-stride loop keeps the launch at a bounded number of workgroups instead
 * of scheduling one thousand mostly single-iteration blocks for a 2 MiB state.
 *
 * The alignment predicate is workgroup-uniform.  Non-vector tails and unusual
 * externally supplied buffers retain exact scalar copy semantics, while every
 * production arena row takes the vectorized path.  No value is converted or
 * recomputed: publication remains byte-for-byte state selection.
 *
 * @param live_state Scalar live recurrent or short-convolution state.
 * @param request_zero_state Request-bank slot representing the same sequence.
 * @param capture Post-row verifier state matrix.
 * @param row_index Device-owned accepted-row selector.
 * @param rows Number of rows available in @p capture.
 * @param state_size Number of FP32 values in one state row.
 */
__global__ __launch_bounds__(256)
void rocm_gdn_publish_capture_row_from_device_index_kernel(
    float *live_state,
    float *request_zero_state,
    const float *__restrict__ capture,
    const int *__restrict__ row_index,
    int rows,
    int state_size)
{
    if (!live_state || !request_zero_state || !capture || !row_index ||
        rows <= 0 || state_size <= 0)
        return;
    const int row = *row_index;
    if (row < 0 || row >= rows)
        return;

    const float *src =
        capture + static_cast<size_t>(row) * static_cast<size_t>(state_size);
    const int thread =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
        static_cast<int>(threadIdx.x);
    const int stride =
        static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
    const bool vector_aligned =
        ((reinterpret_cast<uintptr_t>(live_state) |
          reinterpret_cast<uintptr_t>(request_zero_state) |
          reinterpret_cast<uintptr_t>(src)) & 0x0fu) == 0;
    const bool shared_request_zero_owner =
        live_state == request_zero_state;

    if (vector_aligned)
    {
        float4 *live4 = reinterpret_cast<float4 *>(live_state);
        float4 *request4 = reinterpret_cast<float4 *>(request_zero_state);
        const float4 *src4 = reinterpret_cast<const float4 *>(src);
        const int vector_count = state_size / 4;
        for (int vector_index = thread;
             vector_index < vector_count;
             vector_index += stride)
        {
            const float4 value = src4[vector_index];
            live4[vector_index] = value;
            if (!shared_request_zero_owner)
                request4[vector_index] = value;
        }

        const int tail_begin = vector_count * 4;
        for (int i = tail_begin + thread; i < state_size; i += stride)
        {
            const float value = src[i];
            live_state[i] = value;
            if (!shared_request_zero_owner)
                request_zero_state[i] = value;
        }
        return;
    }

    for (int i = thread; i < state_size; i += stride)
    {
        const float value = src[i];
        live_state[i] = value;
        if (!shared_request_zero_owner)
            request_zero_state[i] = value;
    }
}

struct ROCmBatchedShortConvRestoreEntryInternal
{
    float *live_state;
    float *request_zero_state;
    const float *capture;
};

struct ROCmBatchedShortConvRestorePacket
{
    int count;
    int rows;
    int state_size;
    const int *row_index;
    ROCmBatchedShortConvRestoreEntryInternal entries[36];
};

/** @brief Publish up to 36 same-geometry ShortConv1d capture rows in ONE kernel launch. */
__global__ __launch_bounds__(256)
void rocm_gdn_publish_capture_row_batched_kernel(ROCmBatchedShortConvRestorePacket pkt)
{
    const int layer = static_cast<int>(blockIdx.y);
    if (layer >= pkt.count || !pkt.row_index || pkt.rows <= 0 || pkt.state_size <= 0)
        return;
    const int row = *pkt.row_index;
    if (row < 0 || row >= pkt.rows)
        return;
    const auto &e = pkt.entries[layer];
    if (!e.live_state || !e.request_zero_state || !e.capture)
        return;
    const float *src = e.capture + static_cast<size_t>(row) * static_cast<size_t>(pkt.state_size);
    const int thread = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
    const bool shared_req0 = (e.live_state == e.request_zero_state);
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(e.live_state) |
          reinterpret_cast<uintptr_t>(e.request_zero_state) |
          reinterpret_cast<uintptr_t>(src)) & 0x0fu) == 0;
    if (vec_aligned)
    {
        float4 *live4 = reinterpret_cast<float4 *>(e.live_state);
        float4 *req4 = reinterpret_cast<float4 *>(e.request_zero_state);
        const float4 *src4 = reinterpret_cast<const float4 *>(src);
        const int vec_count = pkt.state_size / 4;
        for (int vi = thread; vi < vec_count; vi += stride)
        {
            const float4 v = src4[vi];
            live4[vi] = v;
            if (!shared_req0) req4[vi] = v;
        }
        for (int i = vec_count * 4 + thread; i < pkt.state_size; i += stride)
        {
            const float v = src[i];
            e.live_state[i] = v;
            if (!shared_req0) e.request_zero_state[i] = v;
        }
        return;
    }
    for (int i = thread; i < pkt.state_size; i += stride)
    {
        const float v = src[i];
        e.live_state[i] = v;
        if (!shared_req0) e.request_zero_state[i] = v;
    }
}

/**
 * @brief Publish selected rows into request state and its scalar request-zero owner.
 *
 * A negative row index leaves that request untouched. This lets the compact
 * device-side MTP metadata publish only accepted requests without a host sync.
 * Request zero is also written to the scalar live allocation by the same lane,
 * making coherence a property of this publication transaction rather than a
 * second memcpy that can be omitted, reordered, or captured independently.
 */
__global__ void rocm_gdn_publish_capture_rows_from_device_indices_kernel(
    float *request_states,
    float *request_zero_live_state,
    const float *__restrict__ capture,
    const int *__restrict__ row_indices,
    int request_count,
    int row_index_stride,
    int request_row_width,
    int rows,
    int state_size)
{
    if (!request_states || !request_zero_live_state || !capture || !row_indices ||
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
        const float value =
            capture[static_cast<size_t>(row) * static_cast<size_t>(state_size) +
                    static_cast<size_t>(state_offset)];
        request_states[linear] = value;
        if (request == 0 && request_zero_live_state != request_states)
            request_zero_live_state[state_offset] = value;
    }
}

/**
 * @brief Convert rank-major allgather output to modulo-linked group order.
 */
__global__ void rocm_gdn_reassemble_modulo_linked_state_kernel(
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
    const int local_key_group = local_key_heads * key_elements_per_head;
    const int full_key_group = global_key_heads * key_elements_per_head;
    const int local_value_group = local_key_heads * value_elements_per_head;
    const int full_value_group = global_key_heads * value_elements_per_head;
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
            const int within_group = value_offset - repeat * full_value_group;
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

extern "C" {

void rocmGDN_gpu_memset_zero(float *ptr, size_t count)
{
    if (ptr && count > 0) (void)hipMemset(ptr, 0, count * sizeof(float));
}

void rocmGDN_gpu_memset_zero_async(float *ptr, size_t count, void *stream)
{
    if (ptr && count > 0) (void)hipMemsetAsync(ptr, 0, count * sizeof(float), (hipStream_t)stream);
}

void rocmGDN_gpu_set_device(int ordinal)
{
    (void)hipSetDevice(ordinal);
}

void rocmGDN_gpu_memcpy(float *dst, const float *src, size_t count)
{
    (void)hipMemcpy(dst, src, count * sizeof(float), hipMemcpyDefault);
}

void rocmGDN_gpu_memcpy_async(float *dst, const float *src, size_t count, void *stream)
{
    (void)hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDefault, (hipStream_t)stream);
}

void rocmGDN_gpu_memcpy_d2h(float *host_dst, const float *device_src, size_t count)
{
    (void)hipMemcpy(host_dst, device_src, count * sizeof(float), hipMemcpyDeviceToHost);
}

void rocmGDN_gpu_memcpy_d2h_async(float *host_dst, const float *device_src, size_t count, void *stream)
{
    (void)hipMemcpyAsync(host_dst, device_src, count * sizeof(float), hipMemcpyDeviceToHost, (hipStream_t)stream);
}

void rocmGDN_stream_synchronize(void *stream)
{
    (void)hipStreamSynchronize((hipStream_t)stream);
}

struct ROCmBatchedShortConvRestoreEntry
{
    float *live_state;
    float *request_zero_state;
    const float *capture;
};

bool rocmGDN_gpu_publish_capture_row_batched(
    const ROCmBatchedShortConvRestoreEntry *entries,
    int count,
    const int *device_row_index,
    int rows,
    int state_size,
    int device_idx,
    void *stream)
{
    if ((count > 0 && !entries) || !device_row_index || rows <= 0 || state_size <= 0 || !stream)
        return false;
    if (count <= 0)
        return true;
    llaminar2::HipDeviceGuard::setDevice(device_idx);
    constexpr int threads = 256;
    const int vec_items = (state_size + 3) / 4;
    int blocks_x = (vec_items + threads - 1) / threads;
    if (blocks_x < 1) blocks_x = 1;
    if (blocks_x > 64) blocks_x = 64;
    for (int base = 0; base < count; base += 36)
    {
        const int n = std::min(count - base, 36);
        ROCmBatchedShortConvRestorePacket pkt{};
        pkt.count = n;
        pkt.rows = rows;
        pkt.state_size = state_size;
        pkt.row_index = device_row_index;
        for (int i = 0; i < n; ++i)
        {
            if (!entries[base + i].live_state || !entries[base + i].request_zero_state ||
                !entries[base + i].capture)
                return false;
            pkt.entries[i] = {entries[base + i].live_state,
                              entries[base + i].request_zero_state,
                              entries[base + i].capture};
        }
        hipLaunchKernelGGL(
            rocm_gdn_publish_capture_row_batched_kernel,
            dim3(blocks_x, n),
            dim3(threads),
            0,
            static_cast<hipStream_t>(stream),
            pkt);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmGDN_gpu_publish_capture_row_batched] %s\n", hipGetErrorString(err));
            return false;
        }
    }
    return true;
}

bool rocmGDN_gpu_publish_capture_row_from_device_index(
    float *live_state,
    float *request_zero_state,
    const float *capture,
    const int *device_row_index,
    int rows,
    int state_size,
    int device_idx,
    void *stream)
{
    if (!live_state || !request_zero_state || !capture || !device_row_index ||
        rows <= 0 || state_size <= 0 || !stream)
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    constexpr int threads = 256;
    constexpr int max_blocks = 256;
    const int vector_work_items = (state_size + 3) / 4;
    int blocks = (vector_work_items + threads - 1) / threads;
    if (blocks < 1)
        blocks = 1;
    if (blocks > max_blocks)
        blocks = max_blocks;
    hipLaunchKernelGGL(
        rocm_gdn_publish_capture_row_from_device_index_kernel,
        dim3(blocks),
        dim3(threads),
        0,
        (hipStream_t)stream,
        live_state,
        request_zero_state,
        capture,
        device_row_index,
        rows,
        state_size);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGDN_gpu_publish_capture_row_from_device_index] %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmGDN_gpu_publish_capture_rows_from_device_indices(
    float *request_states,
    float *request_zero_live_state,
    const float *capture,
    const int *device_row_indices,
    int request_count,
    int row_index_stride,
    int rows,
    int state_size,
    int device_idx,
    void *stream)
{
    if (!request_states || !request_zero_live_state || !capture || !device_row_indices ||
        request_count <= 0 || row_index_stride <= 0 ||
        rows <= 0 || state_size <= 0 || !stream)
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    constexpr int threads = 256;
    int blocks = ((request_count * state_size) + threads - 1) / threads;
    if (blocks < 1)
        blocks = 1;
    if (blocks > 1024)
        blocks = 1024;
    hipLaunchKernelGGL(
        rocm_gdn_publish_capture_rows_from_device_indices_kernel,
        dim3(blocks),
        dim3(threads),
        0,
        (hipStream_t)stream,
        request_states,
        request_zero_live_state,
        capture,
        device_row_indices,
        request_count,
        row_index_stride,
        /*request_row_width=*/0,
        rows,
        state_size);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGDN_gpu_publish_capture_rows_from_device_indices] %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmGDN_gpu_publish_capture_terminal_rows_from_device_lengths(
    float *request_states,
    float *request_zero_live_state,
    const float *capture,
    const int *device_request_seq_lens,
    int request_count,
    int request_row_width,
    int rows,
    int state_size,
    int device_idx,
    void *stream)
{
    if (!request_states || !request_zero_live_state || !capture || !device_request_seq_lens ||
        request_count <= 0 || request_row_width <= 0 ||
        rows < request_count * request_row_width ||
        state_size <= 0 || !stream)
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    constexpr int threads = 256;
    int blocks = ((request_count * state_size) + threads - 1) / threads;
    blocks = std::max(1, std::min(blocks, 1024));
    hipLaunchKernelGGL(
        rocm_gdn_publish_capture_rows_from_device_indices_kernel,
        dim3(blocks),
        dim3(threads),
        0,
        static_cast<hipStream_t>(stream),
        request_states,
        request_zero_live_state,
        capture,
        device_request_seq_lens,
        request_count,
        /*row_index_stride=*/1,
        request_row_width,
        rows,
        state_size);
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGDN_gpu_publish_capture_terminal_rows_from_device_lengths] %s\n",
                hipGetErrorString(error));
        return false;
    }
    return true;
}

bool rocmGDN_reassemble_modulo_linked_state(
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

    hipError_t set_err = static_cast<hipError_t>(llaminar2::HipDeviceGuard::setDevice(device_idx));
    if (set_err != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGDN_reassemble_modulo_linked_state] hipSetDevice(%d) failed: %s\n",
                device_idx,
                hipGetErrorString(set_err));
        return false;
    }
    (void)hipGetLastError();
    const int full_state_size = static_cast<int>(full_state_size_wide);
    constexpr int threads = 256;
    int blocks = (full_state_size + threads - 1) / threads;
    if (blocks < 1)
        blocks = 1;
    if (blocks > 1024)
        blocks = 1024;
    hipLaunchKernelGGL(
        rocm_gdn_reassemble_modulo_linked_state_kernel,
        dim3(blocks),
        dim3(threads),
        0,
        (hipStream_t)stream,
        gathered,
        full,
        degree,
        global_key_heads,
        global_value_heads / global_key_heads,
        key_elements_per_head,
        value_elements_per_head,
        prefix_group_count);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGDN_reassemble_modulo_linked_state] %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

} // extern "C" (memory helpers)

// =========================================================================
// QKV Deinterleave Wrapper
// =========================================================================

extern "C" {

/** @brief Validate immutable extent and enqueue live-row copying on a non-null stream. */
bool rocmGDN_deinterleave_qkv(
    const float *merged, float *out_q, float *out_k, float *out_v,
    llaminar2::DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
    int d_k, int d_v, int global_v_offset,
    int device_idx, void *stream)
{
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    if (llaminar2::debugEnv().rocm.gdn_ptr_trace)
    {
        print_pointer_attrs("merged", merged);
        print_pointer_attrs("out_q", out_q);
        print_pointer_attrs("out_k", out_k);
        print_pointer_attrs("out_v", out_v);
    }

    const int seq_len = rows.physicalRows();
    const int total = llaminar2::gdnDeinterleaveElementsPerRequest(
        rows, n_k_heads, n_v_heads, d_k, d_v);
    if (!stream || !merged || !out_q || !out_k || !out_v || total <= 0)
    {
        fprintf(stderr,
                "[rocmGDN_deinterleave_qkv] invalid launch geometry: "
                "seq_len=%d n_k_heads=%d n_v_heads=%d d_k=%d d_v=%d "
                "global_v_offset=%d total=%d stream=%p\n",
                seq_len, n_k_heads, n_v_heads, d_k, d_v,
                global_v_offset, total, stream);
        return false;
    }

    int threads = 256;
    const int blocks = 1 + (total - 1) / threads;

    hipLaunchKernelGGL(rocm_gdn_deinterleave_qkv_kernel,
        dim3(blocks, rows.requests()), dim3(threads), 0, (hipStream_t)stream,
        merged, out_q, out_k, out_v,
        rows, n_k_heads, n_v_heads, d_k, d_v, global_v_offset);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        int current_device = -1;
        (void)hipGetDevice(&current_device);
        fprintf(stderr,
                "[rocmGDN_deinterleave_qkv] %s "
                "(seq_len=%d n_k_heads=%d n_v_heads=%d d_k=%d d_v=%d "
                "global_v_offset=%d total=%d blocks=%d requested_device=%d current_device=%d "
                "merged=%p out_q=%p out_k=%p out_v=%p stream=%p)\n",
                hipGetErrorString(err), seq_len, n_k_heads, n_v_heads,
                d_k, d_v, global_v_offset, total, blocks,
                device_idx, current_device,
                (const void *)merged, (void *)out_q, (void *)out_k, (void *)out_v, stream);
        return false;
    }
    if (llaminar2::debugEnv().rocm.gdn_sync)
    {
        err = hipStreamSynchronize((hipStream_t)stream);
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmGDN_deinterleave_qkv_sync] %s\n", hipGetErrorString(err));
            return false;
        }
    }
    return true;
}

/** @brief Validate immutable extent and enqueue fused deinterleave + 0-ULP Q/K L2-norm for d_k=d_v=128. */
bool rocmGDN_deinterleave_qkv_prenorm128(
    const float *merged, float *out_q, float *out_k, float *out_v,
    llaminar2::DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
    int global_v_offset,
    int device_idx, void *stream)
{
    llaminar2::HipDeviceGuard::setDevice(device_idx);
    const int total = llaminar2::gdnDeinterleaveElementsPerRequest(
        rows, n_k_heads, n_v_heads, 128, 128);
    if (!stream || !merged || !out_q || !out_k || !out_v || total <= 0 ||
        rows.rowsPerRequest() <= 0 || rows.requests() <= 0)
    {
        return false;
    }
    hipLaunchKernelGGL(
        rocm_gdn_deinterleave_qkv_prenorm128_kernel,
        dim3(n_v_heads, rows.rowsPerRequest(), rows.requests()),
        dim3(64),
        0,
        static_cast<hipStream_t>(stream),
        merged, out_q, out_k, out_v,
        rows, n_k_heads, n_v_heads, global_v_offset);
    return hipGetLastError() == hipSuccess;
}

} // extern "C" (deinterleave)

// =========================================================================
// Extern "C" Wrapper Functions
// =========================================================================

extern "C" {

bool rocmGDN_recurrent_step(
    const float *q, const float *k, const float *v,
    const float *alpha, const float *beta_raw,
    const float *A_log, const float *dt_bias,
    float *output, const float *initial_state, float *updated_state,
    int n_heads, int d_k, int d_v,
    bool use_qk_l2norm,
    int device_idx, void *stream)
{
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    if (llaminar2::debugEnv().rocm.gdn_ptr_trace)
    {
        print_pointer_attrs("q", q);
        print_pointer_attrs("k", k);
        print_pointer_attrs("v", v);
        print_pointer_attrs("alpha", alpha);
        print_pointer_attrs("beta", beta_raw);
        print_pointer_attrs("A_log", A_log);
        print_pointer_attrs("dt_bias", dt_bias);
        print_pointer_attrs("output", output);
        print_pointer_attrs("initial_state", initial_state);
        print_pointer_attrs("updated_state", updated_state);
    }

    if (!launch_rocm_gdn_recurrent_step(
            "rocmGDN_recurrent_step",
            q, k, v, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            /*request_count=*/1,
            /*request_seq_len=*/1,
            n_heads, d_k, d_v, use_qk_l2norm,
            /*effective_seq_len_ptr=*/nullptr,
            /*effective_row_idx=*/-1,
            /*state_snapshots=*/nullptr,
            /*snapshot_stride_floats=*/0,
            /*max_snapshot_rows=*/0,
            static_cast<hipStream_t>(stream)))
    {
        return false;
    }
    if (llaminar2::debugEnv().rocm.gdn_sync)
    {
        const hipError_t err = hipStreamSynchronize((hipStream_t)stream);
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmGDN_recurrent_step_sync] %s\n", hipGetErrorString(err));
            return false;
        }
    }
    return true;
}

bool rocmGDN_recurrent_step_effective_row(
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
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    if (!launch_rocm_gdn_recurrent_step(
            "rocmGDN_recurrent_step_effective_row",
            q, k, v, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            /*request_count=*/1,
            /*request_seq_len=*/1,
            n_heads, d_k, d_v, use_qk_l2norm,
            device_effective_seq_len,
            row_idx,
            /*state_snapshots=*/nullptr,
            /*snapshot_stride_floats=*/0,
            /*max_snapshot_rows=*/0,
            static_cast<hipStream_t>(stream)))
    {
        return false;
    }
    if (llaminar2::debugEnv().rocm.gdn_sync)
    {
        const hipError_t err = hipStreamSynchronize((hipStream_t)stream);
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmGDN_recurrent_step_effective_row_sync] %s\n", hipGetErrorString(err));
            return false;
        }
    }
    return true;
}

/**
 * @brief Enqueue the shape-appropriate, serial-row-exact GDN recurrence.
 *
 * All pointers and the explicit stream remain caller-owned for the captured
 * graph lifetime. Complete speculative snapshots select the verifier route;
 * ordinary long prefill specializes key/value widths and block geometry,
 * independently of participant-local head count. TP sharding changes strides
 * and grid width, not the arithmetic or storage contract of each head.
 * @return False for invalid bindings/geometry or a failed HIP launch.
 */
bool rocmGDN_chunk_forward_batched_kernel_route(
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
    int device_idx, void *stream)
{
    llaminar2::HipDeviceGuard::setDevice(device_idx);
    if (!Q || !K || !V || !alpha || !beta_raw || !A_log || !dt_bias ||
        !output || !initial_state || !updated_state || !stream ||
        seq_len <= 0 || request_count <= 0 || request_seq_len <= 0 ||
        seq_len != request_count * request_seq_len ||
        n_heads <= 0 || (d_k != 64 && d_k != 128) || d_v <= 0)
    {
        return false;
    }

    if (llaminar2::debugEnv().rocm.gdn_ptr_trace)
    {
        print_pointer_attrs("Q", Q);
        print_pointer_attrs("K", K);
        print_pointer_attrs("V", V);
        print_pointer_attrs("alpha", alpha);
        print_pointer_attrs("beta", beta_raw);
        print_pointer_attrs("A_log", A_log);
        print_pointer_attrs("dt_bias", dt_bias);
        print_pointer_attrs("output", output);
        print_pointer_attrs("initial_state", initial_state);
        print_pointer_attrs("updated_state", updated_state);
    }

    const int required_snapshot_stride = n_heads * d_k * d_v;
    const bool complete_verifier_capture =
        state_snapshots != nullptr &&
        snapshot_stride_floats >= required_snapshot_stride &&
        max_snapshot_rows >= seq_len;

    /*
     * Widths through eight use the exact scalar recurrence for launch economy.
     * A complete verifier capture matrix selects it at every runtime M because
     * any post-row state may be published and must therefore preserve scalar
     * decode's wavefront reduction schedule. Long ordinary prefill supplies no
     * complete capture matrix and continues through the optimized path below.
     */
    if (request_seq_len <= 8 || complete_verifier_capture)
    {
        if (llaminar2::debugEnv().rocm.gdn_ptr_trace)
        {
            fprintf(
                stderr,
                "[rocmGDN_recurrent_step_batched] requests=%d heads=%d d_k=%d d_v=%d initial_state=%p updated_state=%p output=%p lengths=%p\n",
                request_count,
                n_heads,
                d_k,
                d_v,
                static_cast<const void *>(initial_state),
                static_cast<void *>(updated_state),
                static_cast<void *>(output),
                static_cast<const void *>(device_effective_seq_len));
        }
        if (!launch_rocm_gdn_recurrent_step(
                "rocmGDN_recurrent_step_batched",
                Q, K, V, alpha, beta_raw, A_log, dt_bias,
                output, initial_state, updated_state,
                request_count, request_seq_len,
                n_heads, d_k, d_v, use_qk_l2norm,
                device_effective_seq_len,
                /*effective_row_idx=*/0,
                state_snapshots,
                snapshot_stride_floats,
                max_snapshot_rows,
                static_cast<hipStream_t>(stream)))
        {
            return false;
        }
        if (llaminar2::debugEnv().rocm.gdn_sync)
        {
            const hipError_t err =
                hipStreamSynchronize(static_cast<hipStream_t>(stream));
            if (err != hipSuccess)
            {
                fprintf(stderr,
                        "[rocmGDN_recurrent_step_batched_sync] %s\n",
                        hipGetErrorString(err));
                return false;
            }
        }
        return true;
    }

    // Four threads per column retain scalar decode's four fixed key partitions.
    // Bounded prefill places those threads in the same wave; other geometries
    // exchange them through LDS. Neither changes the partition or sum order.
    int col_threads = 256;
    int cols_per_block = col_threads / 4; // 64 columns per block
    if (d_v <= 64)
    {
        col_threads = 128;
        cols_per_block = col_threads / 4; // 32 columns per block
    }
    int num_col_blocks = (d_v + cols_per_block - 1) / cols_per_block;
    // Specialize the recurrence geometry, not a model's unsharded head count.
    // The head count only controls independent workgroups and row strides;
    // restricting this route to 32 made TP shards use slower dynamic indexing.
    const bool uses_fixed_width_kernel =
        d_k == 128 && d_v == 128 && col_threads == 256;
    // Two additional per-row scales fit in LDS through the 2048-row bucket.
    // Larger buckets retain the same on-row normalization arithmetic without
    // exceeding gfx906's shared-memory limit. This is capture-time geometry,
    // not a runtime capability switch or a new physical allocation.
    const bool cache_qk_normalization =
        uses_fixed_width_kernel && request_seq_len <= 2048;
    const int lds_state_tail_rows =
        uses_fixed_width_kernel && !cache_qk_normalization ? 5 : 0;
    // Bounded Q/K/V input tile + warp sums[16] + reduction arrays + state tail
    // + per-row decay/beta and, when selected, the two normalization scales.
    const int input_tile_floats = cache_qk_normalization
        ? kGdnPrefillInputTileRows * (2 * d_k + cols_per_block)
        : 2 * d_k;
    int smem_size =
        (input_tile_floats + 16 +
         ((cache_qk_normalization ? 0 : 2) + lds_state_tail_rows) * col_threads +
         (cache_qk_normalization ? 4 : 2) * request_seq_len) * sizeof(float);

    if (cache_qk_normalization && !state_snapshots)
    {
        // Snapshot presence is frozen into this captured launch. Ordinary
        // prefill must not carry a never-taken intermediate-publication branch
        // around every token back edge. Both policies share exact arithmetic.
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rocm_gdn_chunk_forward_kernel<
                128, 128, 256, true, GdnPrefillSnapshots::TerminalOnly>),
            dim3(n_heads, num_col_blocks, request_count), dim3(col_threads),
            smem_size, static_cast<hipStream_t>(stream),
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state, device_effective_seq_len,
            state_snapshots, snapshot_stride_floats, max_snapshot_rows,
            request_count, request_seq_len, n_heads, d_v, use_qk_l2norm);
    }
    else if (cache_qk_normalization)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(
                rocm_gdn_chunk_forward_kernel<128, 128, 256, true>),
            dim3(n_heads, num_col_blocks, request_count),
            dim3(col_threads),
            smem_size,
            (hipStream_t)stream,
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            device_effective_seq_len,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm);
    }
    else if (uses_fixed_width_kernel)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(
                rocm_gdn_chunk_forward_kernel<128, 128, 256>),
            dim3(n_heads, num_col_blocks, request_count),
            dim3(col_threads),
            smem_size,
            (hipStream_t)stream,
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            device_effective_seq_len,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm);
    }
    else if (d_k == 64)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rocm_gdn_chunk_forward_kernel<64>),
            dim3(n_heads, num_col_blocks, request_count),
            dim3(col_threads),
            smem_size,
            (hipStream_t)stream,
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            device_effective_seq_len,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm);
    }
    else
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rocm_gdn_chunk_forward_kernel<128>),
            dim3(n_heads, num_col_blocks, request_count),
            dim3(col_threads),
            smem_size,
            (hipStream_t)stream,
            Q, K, V, alpha, beta_raw, A_log, dt_bias,
            output, initial_state, updated_state,
            device_effective_seq_len,
            state_snapshots,
            snapshot_stride_floats,
            max_snapshot_rows,
            request_count, request_seq_len,
            n_heads, d_v, use_qk_l2norm);
    }

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "[rocmGDN_chunk_forward] %s\n", hipGetErrorString(err));
        return false;
    }
    if (llaminar2::debugEnv().rocm.gdn_sync)
    {
        err = hipStreamSynchronize((hipStream_t)stream);
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmGDN_chunk_forward_sync] %s\n", hipGetErrorString(err));
            return false;
        }
    }
    return true;
}

bool rocmGDN_chunk_forward_kernel_route(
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
    return rocmGDN_chunk_forward_batched_kernel_route(
        Q, K, V, alpha, beta_raw, A_log, dt_bias,
        output, initial_state, updated_state,
        seq_len, /*request_count=*/1, /*request_seq_len=*/seq_len,
        n_heads, d_k, d_v, use_qk_l2norm,
        state_snapshots,
        snapshot_stride_floats,
        max_snapshot_rows,
        device_effective_seq_len,
        device_idx, stream);
}

bool rocmGDN_chunk_forward(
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
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    /*
     * MTP verifier chunks are tiny, but routing them through one kernel per row
     * loses the speedup we need.  The chunk kernel processes timesteps
     * sequentially inside one launch, keeps each thread's recurrence-state
     * slice resident in registers, and publishes the post-row state snapshots.
     * That is the desired grouped/concurrent contract: no hidden serial launch
     * loop, while preserving the same recurrence order as serial decode.
     */
    return rocmGDN_chunk_forward_kernel_route(
        Q, K, V, alpha, beta_raw, A_log, dt_bias,
        output, initial_state, updated_state,
        seq_len, n_heads, d_k, d_v, use_qk_l2norm,
        state_snapshots,
        snapshot_stride_floats,
        max_snapshot_rows,
        nullptr,
        device_idx, stream);
}

bool rocmGDN_chunk_forward_effective(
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
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    if (llaminar2::debugEnv().rocm.gdn_ptr_trace)
    {
        print_pointer_attrs("Q", Q);
        print_pointer_attrs("K", K);
        print_pointer_attrs("V", V);
        print_pointer_attrs("alpha", alpha);
        print_pointer_attrs("beta", beta_raw);
        print_pointer_attrs("A_log", A_log);
        print_pointer_attrs("dt_bias", dt_bias);
        print_pointer_attrs("output", output);
        print_pointer_attrs("initial_state", initial_state);
        print_pointer_attrs("updated_state", updated_state);
        print_pointer_attrs("effective_seq_len", device_effective_seq_len);
    }

    const bool ok = rocmGDN_chunk_forward_kernel_route(
        Q, K, V, alpha, beta_raw, A_log, dt_bias,
        output, initial_state, updated_state,
        seq_len, n_heads, d_k, d_v, use_qk_l2norm,
        state_snapshots,
        snapshot_stride_floats,
        max_snapshot_rows,
        device_effective_seq_len,
        device_idx, stream);
    if (!ok)
        return false;

    if (llaminar2::debugEnv().rocm.gdn_sync)
    {
        hipError_t err = hipStreamSynchronize((hipStream_t)stream);
        if (err != hipSuccess)
        {
            fprintf(stderr, "[rocmGDN_chunk_forward_effective_sync] %s\n", hipGetErrorString(err));
            return false;
        }
    }
    return true;
}

/**
 * @brief Launch one request-grouped HIP recurrence over padded rows.
 *
 * Request identity is encoded in grid Z. Every request therefore advances its
 * own state bank inside the same launch while reading its real row count from
 * device memory; no host request loop participates in graph replay.
 */
bool rocmGDN_chunk_forward_batched_effective(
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
    if (!device_effective_seq_lens)
        return false;
    return rocmGDN_chunk_forward_batched_kernel_route(
        Q, K, V, alpha, beta_raw, A_log, dt_bias,
        output, initial_state, updated_state,
        seq_len, request_count, request_seq_len,
        n_heads, d_k, d_v, use_qk_l2norm,
        state_snapshots,
        snapshot_stride_floats,
        max_snapshot_rows,
        device_effective_seq_lens,
        device_idx, stream);
}

bool rocmGDN_short_conv1d(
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
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    const int required_snapshot_stride = channels * (kernel_size - 1);
    const bool complete_verifier_capture =
        state_snapshots != nullptr &&
        snapshot_stride_floats >= required_snapshot_stride &&
        max_snapshot_rows >= seq_len;

    /*
     * Verifier execution supplies one complete post-row state matrix. Use the
     * one-channel-owner kernel at every runtime M, including M=1, so every row
     * can be selected by device-side publication without changing arithmetic.
     */
    if (complete_verifier_capture) {
        int threads = 256;
        int blocks = (channels + threads - 1) / threads;
        const auto submit = [&]<bool Aliased>() {
            hipLaunchKernelGGL((rocm_short_conv1d_small_m_kernel<Aliased>),
                dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                input, weight, bias, output,
                initial_conv_state, updated_conv_state,
                nullptr,
                state_snapshots,
                snapshot_stride_floats,
                max_snapshot_rows,
                seq_len, channels, kernel_size, apply_silu);
        };
        if (input == output)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    } else if (seq_len == 1) {
        int threads = 256;
        int blocks = (channels + threads - 1) / threads;
        hipLaunchKernelGGL(rocm_short_conv1d_decode_kernel,
            dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
            input, weight, bias, output,
            initial_conv_state, updated_conv_state,
            channels, kernel_size, apply_silu);
    } else if (seq_len <= 4) {
        int threads = 256;
        int blocks = (channels + threads - 1) / threads;
        const auto submit = [&]<bool Aliased>() {
            hipLaunchKernelGGL((rocm_short_conv1d_small_m_kernel<false, Aliased>),
                dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                input, weight, bias, output,
                initial_conv_state, updated_conv_state,
                nullptr,
                state_snapshots,
                snapshot_stride_floats,
                max_snapshot_rows,
                seq_len, channels, kernel_size, apply_silu);
        };
        if (input == output && llaminar2::gdn::usesInPlaceShortConvHistory(seq_len, kernel_size))
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    } else {
        int threads = 256;
        if (kernel_size == 4 && !state_snapshots && input == output &&
            (reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u)
        {
            hipLaunchKernelGGL(rocm_short_conv1d_prefill_inplace_k4_kernel,
                dim3((channels + 63) / 64), dim3(64), 0, (hipStream_t)stream,
                input, weight, bias, output, initial_conv_state, updated_conv_state,
                nullptr, seq_len, channels, apply_silu);
        }
        else
        {
            if (kernel_size == 4 && !state_snapshots && input != output &&
                (reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u)
            {
                hipLaunchKernelGGL(rocm_short_conv1d_prefill_sliding_k4_kernel,
                    dim3((channels + 63) / 64, (seq_len + 31) / 32), dim3(64), 0, (hipStream_t)stream,
                    input, weight, bias, output, initial_conv_state, nullptr,
                    seq_len, channels, apply_silu);
            }
            else
            {
                int total = seq_len * channels;
                int blocks = (total + threads - 1) / threads;
                hipLaunchKernelGGL(rocm_short_conv1d_prefill_kernel,
                    dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                    input, weight, bias, output, initial_conv_state,
                    nullptr,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    seq_len, channels, kernel_size, apply_silu);
            }
            int state_blocks = (channels + threads - 1) / threads;
            hipLaunchKernelGGL(rocm_short_conv1d_state_update_kernel,
                dim3(state_blocks), dim3(threads), 0, (hipStream_t)stream,
                input, initial_conv_state, updated_conv_state, nullptr,
                seq_len, channels, kernel_size);
        }
    }

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "[rocmGDN_short_conv1d] %s\n", hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmGDN_short_conv1d_effective_with_policy(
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
    int device_idx, void *stream, bool qualified_default)
{
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    const int required_snapshot_stride = channels * (kernel_size - 1);
    const bool complete_verifier_capture =
        state_snapshots != nullptr &&
        snapshot_stride_floats >= required_snapshot_stride &&
        max_snapshot_rows >= seq_len;

    // This leaf borrows an already initialized history and a published device count.
    // The original optional bindings have different source ownership and use the canonical entry.
    if (complete_verifier_capture && seq_len >= 2 && seq_len <= 8 &&
        channels == convChannels && kernel_size == convTaps &&
        !bias && apply_silu && initial_conv_state && device_effective_seq_len &&
        llaminar2::qfnGroupedGDNConvK4Experiment(qualified_default) &&
        [&] {
            const auto& hardware = llaminar2::rocmHardwareMetadata().at(device_idx);
            return hardware.native_wave_width == 64 && hardware.compute_units == 60 &&
                (hardware.isa_target == "gfx906" || hardware.isa_target.starts_with("gfx906:"));
        }())
    {
        if (reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            !input || !weight || !output)
            return false;
        constexpr int threads = 64;
        hipLaunchKernelGGL(qfn_short_conv1d_k4_verifier, dim3(convChannels / threads),
            dim3(threads), 0, static_cast<hipStream_t>(stream),
            (ConvBindings{input, weight, initial_conv_state, device_effective_seq_len,
                output, state_snapshots, snapshot_stride_floats, seq_len}));
        return hipGetLastError() == hipSuccess;
    }

    if (complete_verifier_capture) {
        int threads = 256;
        int blocks = (channels + threads - 1) / threads;
        const auto submit = [&]<bool Aliased>() {
            hipLaunchKernelGGL((rocm_short_conv1d_small_m_kernel<Aliased>),
                dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                input, weight, bias, output,
                initial_conv_state, updated_conv_state,
                device_effective_seq_len,
                state_snapshots,
                snapshot_stride_floats,
                max_snapshot_rows,
                seq_len, channels, kernel_size, apply_silu);
        };
        if (input == output)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    } else if (seq_len == 1) {
        int threads = 256;
        int blocks = (channels + threads - 1) / threads;
        hipLaunchKernelGGL(rocm_short_conv1d_decode_kernel,
            dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
            input, weight, bias, output,
            initial_conv_state, updated_conv_state,
            channels, kernel_size, apply_silu);
    } else if (seq_len <= 4) {
        int threads = 256;
        int blocks = (channels + threads - 1) / threads;
        const auto submit = [&]<bool Aliased>() {
            hipLaunchKernelGGL((rocm_short_conv1d_small_m_kernel<false, Aliased>),
                dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                input, weight, bias, output,
                initial_conv_state, updated_conv_state,
                device_effective_seq_len,
                state_snapshots,
                snapshot_stride_floats,
                max_snapshot_rows,
                seq_len, channels, kernel_size, apply_silu);
        };
        if (input == output && llaminar2::gdn::usesInPlaceShortConvHistory(seq_len, kernel_size))
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    } else {
        int threads = 256;
        if (kernel_size == 4 && !state_snapshots && input == output &&
            (reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u)
        {
            hipLaunchKernelGGL(rocm_short_conv1d_prefill_inplace_k4_kernel,
                dim3((channels + 63) / 64), dim3(64), 0, (hipStream_t)stream,
                input, weight, bias, output, initial_conv_state, updated_conv_state,
                device_effective_seq_len, seq_len, channels, apply_silu);
        }
        else
        {
            if (kernel_size == 4 && !state_snapshots && input != output &&
                (reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u)
            {
                hipLaunchKernelGGL(rocm_short_conv1d_prefill_sliding_k4_kernel,
                    dim3((channels + 63) / 64, (seq_len + 31) / 32), dim3(64), 0, (hipStream_t)stream,
                    input, weight, bias, output, initial_conv_state,
                    device_effective_seq_len, seq_len, channels, apply_silu);
            }
            else
            {
                int total = seq_len * channels;
                int blocks = (total + threads - 1) / threads;
                hipLaunchKernelGGL(rocm_short_conv1d_prefill_kernel,
                    dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
                    input, weight, bias, output, initial_conv_state,
                    device_effective_seq_len,
                    state_snapshots,
                    snapshot_stride_floats,
                    max_snapshot_rows,
                    seq_len, channels, kernel_size, apply_silu);
            }
            int state_blocks = (channels + threads - 1) / threads;
            hipLaunchKernelGGL(rocm_short_conv1d_state_update_kernel,
                dim3(state_blocks), dim3(threads), 0, (hipStream_t)stream,
                input, initial_conv_state, updated_conv_state,
                device_effective_seq_len,
                seq_len, channels, kernel_size);
        }
    }

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "[rocmGDN_short_conv1d_effective] %s\n", hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmGDN_short_conv1d_effective(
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
    return rocmGDN_short_conv1d_effective_with_policy(input,weight,bias,output,initial_conv_state,
        updated_conv_state,seq_len,channels,kernel_size,apply_silu,device_effective_seq_len,
        state_snapshots,snapshot_stride_floats,max_snapshot_rows,device_idx,stream,false);
}

/**
 * @brief Launch native grouped request-batched short convolution on HIP.
 *
 * Tiny groups use one request-by-channel launch. Longer prefill uses one
 * flattened output launch and one grouped terminal-state commit, preserving
 * the production scalar arithmetic while avoiding a host request loop.
 */
bool rocmGDN_short_conv1d_batched(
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
    int device_idx, void *stream)
{
    llaminar2::HipDeviceGuard::setDevice(device_idx);
    if (!input || !weight || !output ||
        !initial_request_states || !updated_request_states ||
        !device_request_seq_lens || !stream ||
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
        hipLaunchKernelGGL(
            rocm_short_conv1d_batched_small_m_kernel,
            dim3(channel_blocks, request_count),
            dim3(threads),
            0,
            static_cast<hipStream_t>(stream),
            input, weight, bias, output,
            initial_request_states, updated_request_states,
            device_request_seq_lens,
            state_snapshots, snapshot_stride_floats, max_snapshot_rows,
            request_count, request_seq_len,
            channels, kernel_size, apply_silu);
    }
    else
    {
        const int output_elements = request_count * request_seq_len * channels;
        const int output_blocks = (output_elements + threads - 1) / threads;
        hipLaunchKernelGGL(
            rocm_short_conv1d_batched_prefill_kernel,
            dim3(output_blocks),
            dim3(threads),
            0,
            static_cast<hipStream_t>(stream),
            input, weight, bias, output, initial_request_states,
            device_request_seq_lens,
            state_snapshots, snapshot_stride_floats, max_snapshot_rows,
            request_count, request_seq_len,
            channels, kernel_size, apply_silu);

        const int state_elements = request_count * channels;
        const int state_blocks = (state_elements + threads - 1) / threads;
        hipLaunchKernelGGL(
            rocm_short_conv1d_batched_state_update_kernel,
            dim3(state_blocks),
            dim3(threads),
            0,
            static_cast<hipStream_t>(stream),
            input, initial_request_states, updated_request_states,
            device_request_seq_lens,
            request_count, request_seq_len, channels, kernel_size);
    }

    const hipError_t error = hipGetLastError();
    if (error != hipSuccess)
    {
        fprintf(stderr,
                "[rocmGDN_short_conv1d_batched] %s\n",
                hipGetErrorString(error));
        return false;
    }
    return true;
}

bool rocmGDN_gated_rmsnorm(
    const float *input, const float *gate, const float *gamma,
    float *output,
    int seq_len, int d_model, int norm_dim, int gamma_period,
    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation,
    int device_idx, void *stream)
{
        if (!stream || !llaminar2::validGatedNormActivation(gate_activation))
            return false; // Exact-stream and immutable-policy contracts are mandatory.

    llaminar2::HipDeviceGuard::setDevice(device_idx);

    int n_groups = d_model / norm_dim;
    int total_work = seq_len * n_groups;

    // Cooperative launch: one block per (seq_pos, group) pair.
    // Threads within a block cooperate on the norm_dim reduction.
    // Use min(norm_dim, 256) threads — for norm_dim=128, use 128 threads.
    int threads = (norm_dim <= 64) ? 64 : ((norm_dim <= 128) ? 128 : 256);
    int blocks = total_work;

    hipLaunchKernelGGL(rocm_gated_rmsnorm_kernel,
        dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
        input, gate, gamma, output,
        total_work, n_groups, norm_dim, d_model, gamma_period,
        eps, subtract_one, gate_activation);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "[rocmGDN_gated_rmsnorm] %s\n", hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmGDN_attention_output_gate(
    const float *input, const float *gate, float *output,
    int size,
    int device_idx, void *stream)
{
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    hipLaunchKernelGGL(rocm_attention_output_gate_kernel,
        dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
        input, gate, output, size);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "[rocmGDN_attention_output_gate] %s\n", hipGetErrorString(err));
        return false;
    }
    return true;
}

} // extern "C" — end of first block

// =========================================================================
// Q+Gate Split kernel
// =========================================================================
namespace {
__global__ void rocm_q_gate_split_kernel(
    const float *__restrict__ input,
    float *__restrict__ output_q,
    float *__restrict__ output_gate,
    int total_elements, int n_heads, int head_dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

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
} // anonymous namespace (rocm_q_gate_split_kernel)

extern "C" {

bool rocmGDN_q_gate_split(
    const float *input, float *output_q, float *output_gate,
    int seq_len, int n_heads, int head_dim,
    int device_idx, void *stream)
{
    llaminar2::HipDeviceGuard::setDevice(device_idx);

    int total = seq_len * n_heads * head_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    hipLaunchKernelGGL(rocm_q_gate_split_kernel,
        dim3(blocks), dim3(threads), 0, (hipStream_t)stream,
        input, output_q, output_gate, total, n_heads, head_dim);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "[rocmGDN_q_gate_split] %s\n", hipGetErrorString(err));
        return false;
    }
    return true;
}

} // extern "C"




namespace llaminar2::gdn
{
/**
 * @brief Submit original raw recurrence directly over admitted merged QKV rows.
 * @param p Frozen original row/shape/offset and borrowed immutable native inputs.
 * @param stream Exact caller-owned stream retained through graph retirement.
 * @return False on invalid admission or failed native enqueue; no layout copy.
 * @details Existing deinterleave extent validation proves original physical
 * indexing. No plane, gate, workspace, transfer, or graph topology is allocated.
 */
bool launchROCmMergedRecurrence(const MergedRecurrenceInput& p, void* stream)
{
    if(!validMergedRecurrenceStorage(p))return false;
    if(!validGDNRecurrenceStateLayout(p.recurrence_layout))return false;
    if(p.recurrence_layout==GDNRecurrenceStateLayout::ValueMajorKeyContiguous)return enqueueGdnValueMajorMerged(p,stream);
    // Match the original raw route: storage may retain a larger verifier
    // envelope or padded snapshot stride than this M1 invocation consumes.
    // Physical rows select stores; admitted capacity is never the work extent.
    if (reinterpret_cast<std::uintptr_t>(stream) <= 2 || !p.sourceOutputDisjoint() || !p.merged || !p.alpha || !p.beta_raw ||
        !p.A_log || !p.dt_bias || !p.output || !p.initial_state || !p.updated_state ||
        (p.key_width != 64 && p.key_width != 128) ||
        p.value_width <= 0 || p.rows.rowsPerRequest() > 16 ||
        gdnDeinterleaveElementsPerRequest(p.rows,p.key_heads,p.value_heads,p.key_width,p.value_width) <= 0 ||
        (p.rows.rowsPerRequest() > 1 && !p.snapshots) ||
        (p.snapshots && (std::int64_t(p.snapshot_stride_floats) < std::int64_t(p.value_heads) * p.key_width * p.value_width ||
                        p.max_snapshot_rows < p.rows.physicalRows()))) return false;
    // The original recurrent grid multiplies request_count and local heads.
    // Guard its INT32 coordinate before forming either the grid or state stride.
    if (std::int64_t(p.rows.requests()) * p.value_heads > INT_MAX ||
        std::int64_t(p.value_heads) * p.key_width * p.value_width > INT_MAX) return false;
    const auto hs=static_cast<hipStream_t>(stream);
    const dim3 grid(p.rows.requests()*p.value_heads,
                    1+(p.value_width-1)/kGdnRecurrentColumnsPerBlock);
    const int tail=std::max(0,p.key_width/kGdnRecurrentRowSplit-22);
    const std::size_t shared=std::size_t(2*p.key_width+4+2*kGdnRecurrentThreads+tail*kGdnRecurrentThreads)*sizeof(float);
#define MERGED(DK) hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_merged_recurrent_step_kernel<DK>), \
    grid,dim3(kGdnRecurrentThreads),shared,hs,p.merged,nullptr,nullptr,p.alpha,p.beta_raw,p.A_log,p.dt_bias, \
    p.output,p.initial_state,p.updated_state,p.rows.requests(),p.rows.rowsPerRequest(),p.value_heads,p.value_width, \
    p.use_qk_l2norm,p.rows.lengthOwner(),0,p.snapshots,p.snapshot_stride_floats,p.max_snapshot_rows,p.key_heads,p.global_value_offset)
    if(p.key_width==64){MERGED(64);}else{MERGED(128);}
#undef MERGED
    return hipGetLastError()==hipSuccess;
}
}


namespace
{

/** @brief Immutable physical endpoint access, independent of recurrence math. */
enum class GdnRecurrenceEndpointAccess { VectorAligned, ScalarAligned };
/**
 * @brief Load four logical state/source words with their admitted alignment.
 * @tparam Access Immutable source/state physical alignment program.
 * @param p Borrowed address of four valid consecutive FP32 words.
 * @return Original bits, with no floating arithmetic or implicit conversion.
 */
template<GdnRecurrenceEndpointAccess Access>
__device__ __forceinline__ float4 gdnRecurrenceLoadFour(const float* p)
{
    if constexpr(Access==GdnRecurrenceEndpointAccess::VectorAligned)return *reinterpret_cast<const float4*>(p);
    else return make_float4(p[0],p[1],p[2],p[3]);
}
/**
 * @brief Publish four original state words using admitted destination alignment.
 * @tparam Access Immutable state endpoint access program.
 * @param p Exclusive address of four valid consecutive FP32 words.
 * @param bits Original rounded resident state values.
 */
template<GdnRecurrenceEndpointAccess Access>
__device__ __forceinline__ void gdnRecurrenceStoreFour(float* p,float4 bits)
{
    if constexpr(Access==GdnRecurrenceEndpointAccess::VectorAligned)*reinterpret_cast<float4*>(p)=bits;
    else {p[0]=bits.x;p[1]=bits.y;p[2]=bits.z;p[3]=bits.w;}
}
/** @brief Emit retained ValueMajor endpoint packs after unchanged state updates.
 * @tparam MaterializeTerminal Existing terminal contract; no addressing/store change here.
 * @tparam DK Original key width64/128.
 * @tparam RegisterRows Existing array length16/22; no persistent temporary array.
 * @param checkpoint Selected cp0 or completed-row checkpoint/image.
 * @param state Actual resident register state after the original numeric loops.
 * @param tail Actual lane-owned LDS words after the same original updates.
 * @param first_key This lane's disjoint original key quarter.
 * @param value Exclusive ValueMajor value column.
 * @param tid Original owner of every strided tail element.
 * @details DK128 packs20/21 with tail0/1, then tail2..5 and6..9. Extra tail
 * reads consume only this thread's just-written words; no additional CTA edge
 * is needed. KeyMajor retains its old scalar hooks. Initial Dense loads and
 * required terminal endpoints are untouched, including their float-only alignment.
 */
template<bool MaterializeTerminal>
template<int DK, int RegisterRows>
__device__ __forceinline__ void ROCmGDNDenseCompactCapture<MaterializeTerminal>::checkpointPartition(unsigned checkpoint,
    const float (&state)[RegisterRows], const float *tail, int first_key, int value, int tid) const
{
    static_assert(DK == 64 || DK == 128);
    static_assert(RegisterRows == (DK == 64 ? 16 : 22));
    float *destination = head() + transaction.geometry.checkpointOffsetFloats() +
        std::size_t(checkpoint) * transaction.geometry.checkpointStrideFloats() +
        std::size_t(value) * DK + first_key;
#pragma unroll
    for (int pack = 0; pack < RegisterRows / 4; ++pack)
        gdnRecurrenceStoreFour<GdnRecurrenceEndpointAccess::VectorAligned>(destination + pack * 4,
            make_float4(state[pack * 4], state[pack * 4 + 1], state[pack * 4 + 2], state[pack * 4 + 3]));
    if constexpr (DK == 128)
    {
        gdnRecurrenceStoreFour<GdnRecurrenceEndpointAccess::VectorAligned>(destination + 20,
            make_float4(state[20], state[21], tail[tid], tail[kGdnRecurrentThreads + tid]));
        gdnRecurrenceStoreFour<GdnRecurrenceEndpointAccess::VectorAligned>(destination + 24,
            make_float4(tail[2 * kGdnRecurrentThreads + tid], tail[3 * kGdnRecurrentThreads + tid],
                tail[4 * kGdnRecurrentThreads + tid], tail[5 * kGdnRecurrentThreads + tid]));
        gdnRecurrenceStoreFour<GdnRecurrenceEndpointAccess::VectorAligned>(destination + 28,
            make_float4(tail[6 * kGdnRecurrentThreads + tid], tail[7 * kGdnRecurrentThreads + tid],
                tail[8 * kGdnRecurrentThreads + tid], tail[9 * kGdnRecurrentThreads + tid]));
    }
}

/**
 * @brief Carry each original quarter's accumulator through consecutive key owners.
 * @tparam OwnedKeys Four/eight consecutive keys per lane at DK64/128.
 * @param state Original independently rounded resident state words.
 * @param operand Original normalized Q or K words for the same owned keys.
 * @param segment Lane's consecutive segment0..3 inside one original quarter.
 * @param quarter Original arithmetic quarter0..3 inside the16-lane column group.
 * @return Only segment3 carries the final original sequential quarter result.
 * @details Do not sum independently started eight-key partials. Each handoff
 * carries the previous exact accumulator before the next segment appends its
 * products, retaining original ascending key order and contraction expressions.
 */
template<int OwnedKeys>
__device__ __forceinline__ float gdnValueMajorOrderedQuarterDot(
    const float (&state)[OwnedKeys],const float (&operand)[OwnedKeys],int segment,int quarter)
{
    float accumulator=0.0f;
#pragma unroll
    for(int owner=0;owner<4;++owner)
    {
        if(segment==owner)
        {
#pragma unroll
            for(int i=0;i<OwnedKeys;++i)
                accumulator+=state[i]*operand[i];
        }
        if(owner<3)
            accumulator=__shfl(accumulator,quarter*4+owner,16);
    }
    return accumulator;
}
/** @brief Retain the original ascending0,1,2,3 quarter fold.
 * @param quarter_value Final accumulator in lane3 of each original quarter.
 * @return Exact fixed-order fold, replicated to every lane of one value column.
 */
__device__ __forceinline__ float gdnValueMajorOrderedQuarterFold(float quarter_value)
{
    float total=0.0f;
#pragma unroll
    for(int quarter=0;quarter<4;++quarter)
        total+=__shfl(quarter_value,quarter*4+3,16);
    return total;
}

/**
 * @brief Production value-major M1 recurrence with original fixed-order arithmetic.
 * @tparam D_K Original native key width64/128.
 * @tparam InputLayout Explicit expanded or merged original source coordinates.
 * @tparam Access Immutable vector/scalar endpoint alignment program.
 * @details Native22arg ABI matches merged recurrence. Initial, updated and
 * snapshots now have physical [request,head,value,key] state order. Sixteen
 * lanes own one column; each four-lane quartet is one original key quarter.
 * State, Q and K use contiguous float4 loads. The sequential handoff preserves
 * each original key dot instead of replacing it with a different shuffle tree.
 * Structural inspiration is Castagna-Veloce's value-major state and16-lane
 * column mapping (revision3483d462715d61f21ed5877836be35a724446359,
 * ggml/src/ggml-cuda/gated_delta_net.cu:410-563). Arithmetic here is independently
 * retained from Llaminar: its original four sequential key quarters and fixed
 * fold, not Castagna's accumulator/shuffle reduction or prepared-input policy.
 */
template<int D_K,GDNRecurrentInputLayout InputLayout,GdnRecurrenceEndpointAccess Access>
__global__ __launch_bounds__(512,2)
void rocm_gdn_value_major_scalar_kernel(
    const float *__restrict__ q,const float *__restrict__ k,const float *__restrict__ v,
    const float *__restrict__ alpha,const float *__restrict__ beta_raw,
    const float *__restrict__ A_log,const float *__restrict__ dt_bias,
    float *__restrict__ output,const float* initial_state,float* updated_state,
    int request_count,int request_seq_len,int n_heads,int d_v,bool use_qk_l2norm,
    const int *__restrict__ effective_seq_len_ptr,int effective_row_idx,
    float *__restrict__ state_snapshots,int snapshot_stride_floats,int max_snapshot_rows,
    int merged_key_heads,int global_value_offset)
{
    static_assert(D_K==64 || D_K==128);
    static_assert(InputLayout==GDNRecurrentInputLayout::ExpandedPlanar||
        InputLayout==GDNRecurrentInputLayout::MergedPostConvolution||InputLayout==GDNRecurrentInputLayout::PreparedCompactQK);
    constexpr int kOwnedKeys=D_K/16;
    const int tid=threadIdx.x,lane=tid%64,group_lane=tid%16;
    const int quarter=group_lane/4,segment=group_lane%4;
    const int request_head=blockIdx.x,request=request_head/n_heads;
    const int h=request_head-request*n_heads;
    if(request>=request_count || h>=n_heads)return;
    if(request_seq_len!=1){__builtin_trap();return;}
    const int vi=blockIdx.y*32+tid/16;
    // Only a complete physical wave may exit before the wave64 norm tree.
    // Later invalid16-lane column groups may exit after normalization converges.
    if(blockIdx.y*32+(tid/64)*4>=d_v)return;
    const auto values=std::size_t(n_heads)*d_v;
    const auto state_stride=values*D_K;
    const auto column_base=std::size_t(request)*state_stride+
        (std::size_t(h)*d_v+vi)*D_K;
    const int key_begin=group_lane*kOwnedKeys;
    const bool snapshotted=state_snapshots!=nullptr &&
        max_snapshot_rows>=request_count*request_seq_len;
    const bool live=!effective_seq_len_ptr ||
        effective_row_idx<effective_seq_len_ptr[request];
    if(!live)
    {
        if(vi<d_v)
        {
            if(group_lane==0)output[std::size_t(request)*values+std::size_t(h)*d_v+vi]=0.0f;
            if(!snapshotted)
            {
#pragma unroll
                for(int pack=0;pack<kOwnedKeys/4;++pack)
                {
                    const auto index=column_base+key_begin+pack*4;
                    const auto bits=gdnRecurrenceLoadFour<Access>(initial_state+index);
                    gdnRecurrenceStoreFour<Access>(updated_state+index,bits);
                }
            }
        }
        return;
    }
    int source_head=h;
    if constexpr(InputLayout==GDNRecurrentInputLayout::MergedPostConvolution||InputLayout==GDNRecurrentInputLayout::PreparedCompactQK)
    {
        source_head=static_cast<int>((std::int64_t{h}+global_value_offset)%merged_key_heads);
        if(source_head<0)source_head+=merged_key_heads;
    }
    const auto key_span=std::size_t(merged_key_heads)*D_K;
    const auto raw_stride=2*key_span+values;
    const float* raw=nullptr;
    if constexpr(InputLayout==GDNRecurrentInputLayout::MergedPostConvolution||InputLayout==GDNRecurrentInputLayout::PreparedCompactQK)raw=q+std::size_t(request)*raw_stride;
    const float* q_head=nullptr;const float* k_head=nullptr;
    if constexpr(InputLayout==GDNRecurrentInputLayout::PreparedCompactQK)
    {q_head=k+std::size_t(source_head)*D_K;k_head=v+std::size_t(source_head)*D_K;}
    else if constexpr(InputLayout==GDNRecurrentInputLayout::MergedPostConvolution)
    {q_head=raw+std::size_t(source_head)*D_K;k_head=raw+key_span+std::size_t(source_head)*D_K;}
    else
    {q_head=q+(std::size_t(request)*n_heads+h)*D_K;k_head=k+(std::size_t(request)*n_heads+h)*D_K;}
    float q_inv=1.0f,k_inv=1.0f;
    if constexpr(InputLayout!=GDNRecurrentInputLayout::PreparedCompactQK)
    {
    const float scale=rsqrtf(float(D_K));
    q_inv=scale;
    if(use_qk_l2norm)
    {
#pragma clang fp contract(off)
        // Existing CACHE_QK_NORMALIZATION arithmetic: distinct64-key trees,
        // rounded squares before XOR adds, then lane0's ascending four leaves.
        const float q0=q_head[lane],k0=k_head[lane];
        const float q1=D_K==128?q_head[lane+64]:0.0f;
        const float k1=D_K==128?k_head[lane+64]:0.0f;
        float q_sum0=q0*q0,q_sum1=q1*q1,k_sum0=k0*k0,k_sum1=k1*k1;
        for(int offset=32;offset>0;offset>>=1)
        {
            q_sum0+=__shfl_xor(q_sum0,offset);
            q_sum1+=__shfl_xor(q_sum1,offset);
            k_sum0+=__shfl_xor(k_sum0,offset);
            k_sum1+=__shfl_xor(k_sum1,offset);
        }
        if(lane==0)
        {
            float q_total=0.0f,k_total=0.0f;
            q_total+=q_sum0;q_total+=q_sum1;q_total+=0.0f;q_total+=0.0f;
            k_total+=k_sum0;k_total+=k_sum1;k_total+=0.0f;k_total+=0.0f;
            q_inv=scale/sqrtf(q_total+1e-6f);
            k_inv=1.0f/sqrtf(k_total+1e-6f);
        }
        q_inv=__shfl(q_inv,0,64);k_inv=__shfl(k_inv,0,64);
    }
    }
    float decay=0.0f,beta_h=0.0f;
    if(lane==0)
    {
        const auto gate_index=std::size_t(request)*n_heads+h;
        const float x=alpha[gate_index]+dt_bias[h];
        const float sp=x>20.0f?x:log1pf(expf(x));
        decay=expf(A_log[h]*sp);
        beta_h=1.0f/(1.0f+expf(-beta_raw[gate_index]));
    }
    decay=__shfl(decay,0,64);beta_h=__shfl(beta_h,0,64);
    if(vi>=d_v)return; // Complete16-lane group exits; its peers never shuffle across groups.
    float state[kOwnedKeys],query[kOwnedKeys],key[kOwnedKeys];
#pragma unroll
    for(int pack=0;pack<kOwnedKeys/4;++pack)
    {
        const auto offset=key_begin+pack*4;
        const auto sr=gdnRecurrenceLoadFour<Access>(initial_state+column_base+offset);
        const auto qr=gdnRecurrenceLoadFour<Access>(q_head+offset);
        const auto kr=gdnRecurrenceLoadFour<Access>(k_head+offset);
        state[pack*4+0]=sr.x;state[pack*4+1]=sr.y;
        state[pack*4+2]=sr.z;state[pack*4+3]=sr.w;
        if constexpr(InputLayout==GDNRecurrentInputLayout::PreparedCompactQK)
        {
            // These bits already include original normalization and query scale;
            // even a multiply by one would violate the explicit prepared contract.
            query[pack*4+0]=qr.x;query[pack*4+1]=qr.y;
            query[pack*4+2]=qr.z;query[pack*4+3]=qr.w;
            key[pack*4+0]=kr.x;key[pack*4+1]=kr.y;
            key[pack*4+2]=kr.z;key[pack*4+3]=kr.w;
        }
        else
        {
        query[pack*4+0]=qr.x*q_inv;query[pack*4+1]=qr.y*q_inv;
        query[pack*4+2]=qr.z*q_inv;query[pack*4+3]=qr.w*q_inv;
        key[pack*4+0]=use_qk_l2norm?kr.x*k_inv:kr.x;
        key[pack*4+1]=use_qk_l2norm?kr.y*k_inv:kr.y;
        key[pack*4+2]=use_qk_l2norm?kr.z*k_inv:kr.z;
        key[pack*4+3]=use_qk_l2norm?kr.w*k_inv:kr.w;
        }
    }
#pragma unroll
    for(int i=0;i<kOwnedKeys;++i)state[i]*=decay;
    const float part_kv=gdnValueMajorOrderedQuarterDot(state,key,segment,quarter);
    const float kv=gdnValueMajorOrderedQuarterFold(part_kv);
    float value=0.0f;
    if(group_lane==0)
    {
        if constexpr(InputLayout==GDNRecurrentInputLayout::MergedPostConvolution||InputLayout==GDNRecurrentInputLayout::PreparedCompactQK)value=raw[2*key_span+std::size_t(h)*d_v+vi];
        else value=v[std::size_t(request)*values+std::size_t(h)*d_v+vi];
    }
    value=__shfl(value,0,16);
    const float delta=(value-kv)*beta_h;
#pragma unroll
    for(int i=0;i<kOwnedKeys;++i)
    {
        state[i]=state[i]+key[i]*delta;
        if(state_snapshots && request<max_snapshot_rows)
            state_snapshots[std::size_t(request)*snapshot_stride_floats+
                (std::size_t(h)*d_v+vi)*D_K+key_begin+i]=state[i];
    }
    const float part_out=gdnValueMajorOrderedQuarterDot(state,query,segment,quarter);
    const float out=gdnValueMajorOrderedQuarterFold(part_out);
    if(group_lane==0)output[std::size_t(request)*values+std::size_t(h)*d_v+vi]=out;
    if(!snapshotted)
    {
#pragma unroll
        for(int pack=0;pack<kOwnedKeys/4;++pack)
        {
            const auto bits=make_float4(state[pack*4+0],state[pack*4+1],state[pack*4+2],state[pack*4+3]);
            gdnRecurrenceStoreFour<Access>(updated_state+column_base+key_begin+pack*4,bits);
        }
    }
}
/**
 * @brief Grouped value-major entry over the original fixed-order numeric body.
 * @tparam D_K Original64/128 key width.
 * @tparam InputLayout Expanded planar or compact merged raw coordinates.
 * @details Physical state addressing alone differs. Grouped rows never invoke
 * a scalar-row replay; one original request/head CTA advances the full prefix.
 */
template<int D_K,GDNRecurrentInputLayout InputLayout>
__global__ __launch_bounds__(kGdnRecurrentThreads,2)
void rocm_gdn_value_major_recurrent_step_kernel(
    const float* q,const float* k,const float* v,const float* alpha,const float* beta_raw,
    const float* A_log,const float* dt_bias,float* output,const float* initial_state,float* updated_state,
    int request_count,int request_seq_len,int n_heads,int d_v,bool use_qk_l2norm,
    const int* effective_seq_len_ptr,int effective_row_idx,float* state_snapshots,
    int snapshot_stride_floats,int max_snapshot_rows,int merged_key_heads,int global_value_offset)
{
    rocm_gdn_recurrent_step_body<D_K,InputLayout,
        llaminar2::GDNRecurrenceStateLayout::ValueMajorKeyContiguous>(
        q,k,v,alpha,beta_raw,A_log,dt_bias,output,initial_state,updated_state,
        request_count,request_seq_len,n_heads,d_v,use_qk_l2norm,effective_seq_len_ptr,effective_row_idx,
        state_snapshots,snapshot_stride_floats,max_snapshot_rows,merged_key_heads,global_value_offset);
}

/**
 * @brief Keep one head's fixed-order recurrence resident across a prompt chunk.
 *
 * Independent workgroups partition value columns without changing the four-way
 * key reduction used by decode. Width/block specialization removes dynamic
 * indexing; head count remains a runtime stride so TP shards share this route.
 * The optional normalization cache retains per-row scale factors in LDS; its
 * capture-time size limit keeps larger buckets within the same hardware limit.
 * With cached inputs, each wave owns all four key partitions of its independent
 * value columns. Those waves advance concurrently through the input tile, with
 * no per-token workgroup barrier. Lane exchange preserves the ordered four-part
 * sum; it does not compose or reassociate recurrent transitions across tokens.
 * Caller-owned state, output, snapshots and shared-memory capacity must remain
 * valid until the explicit launch stream completes.
 */
template <int STATIC_D_K,
          int STATIC_D_V = 0,
          int STATIC_BLOCK_SIZE = 0,
          bool CACHE_QK_NORMALIZATION = false,
          GdnPrefillSnapshots SNAPSHOTS = GdnPrefillSnapshots::BoundedRows,
          GdnRecurrenceEndpointAccess Access = GdnRecurrenceEndpointAccess::ScalarAligned>
__global__ __launch_bounds__(STATIC_BLOCK_SIZE > 0 ? STATIC_BLOCK_SIZE : 256, 2)
void rocm_gdn_value_major_chunk_forward_kernel(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ alpha,
    const float *__restrict__ beta_raw,
    const float *__restrict__ A_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ output,
    const float *initial_state,
    float *updated_state,
    const int *__restrict__ effective_seq_len_ptr,
    float *__restrict__ state_snapshots,
    int snapshot_stride_floats,
    int max_snapshot_rows,
    int request_count, int request_seq_len,
    int n_heads, int d_v,
    bool use_qk_l2norm)
{
    static_assert(
        STATIC_D_K == 64 || STATIC_D_K == 128,
        "ROCm long-prefill GDN requires a capture-time D_K specialization");
    static_assert(
        !CACHE_QK_NORMALIZATION ||
            (STATIC_D_K == 128 &&
             (STATIC_BLOCK_SIZE == 64 || STATIC_BLOCK_SIZE == 128 ||
              STATIC_BLOCK_SIZE == 256)),
        "Wave-owned prefill retains the 128-key, four-part serial decode tree");
    const int kernel_n_heads = n_heads;
    constexpr int kernel_d_k = STATIC_D_K;
    const int kernel_d_v = STATIC_D_V > 0 ? STATIC_D_V : d_v;
    const int kernel_block_size =
        STATIC_BLOCK_SIZE > 0 ? STATIC_BLOCK_SIZE : blockDim.x;

    const int request = blockIdx.z;
    const int h = blockIdx.x;
    if (request >= request_count || h >= kernel_n_heads) return;

    const int tid = threadIdx.x;

    constexpr int ROW_SPLIT = 4;
    constexpr int columns_per_wave = 64 / ROW_SPLIT;
    const int cols_per_block = kernel_block_size / ROW_SPLIT;
    const int column_in_block = CACHE_QK_NORMALIZATION
        ? (tid / 64) * columns_per_wave + tid % columns_per_wave
        : tid % cols_per_block;
    const int key_partition = CACHE_QK_NORMALIZATION
        ? (tid % 64) / columns_per_wave : tid / cols_per_block;
    const int vi =
        blockIdx.y * cols_per_block + column_in_block;

    const int qk_stride = kernel_n_heads * kernel_d_k;
    const int v_stride = kernel_n_heads * kernel_d_v;
    const float scale = rsqrtf(static_cast<float>(kernel_d_k));
    const int request_row_base = request * request_seq_len;
    const size_t request_state_stride =
        static_cast<size_t>(kernel_n_heads) * kernel_d_k * kernel_d_v;
    const float *S_initial =
        initial_state +
        static_cast<size_t>(request) * request_state_stride +
        static_cast<size_t>(h) * kernel_d_k * kernel_d_v;
    float *S_updated =
        updated_state +
        static_cast<size_t>(request) * request_state_stride +
        static_cast<size_t>(h) * kernel_d_k * kernel_d_v;

    extern __shared__ float smem[];
    constexpr int input_tile_rows =
        CACHE_QK_NORMALIZATION ? kGdnPrefillInputTileRows : 1;
    float *q_tile = smem;
    float *k_tile = q_tile + input_tile_rows * kernel_d_k;
    float *v_tile = k_tile + input_tile_rows * kernel_d_k;
    float *warp_sums = v_tile +
        (CACHE_QK_NORMALIZATION ? input_tile_rows * cols_per_block : 0);
    const int shared_reduction_size = CACHE_QK_NORMALIZATION ? 0 : kernel_block_size;
    float *reduce_kv = warp_sums + 16;
    float *reduce_out = reduce_kv + shared_reduction_size;
    constexpr int kExplicitLdsStateTailRows =
        STATIC_D_K == 128 && STATIC_BLOCK_SIZE == 256 &&
                !CACHE_QK_NORMALIZATION
            ? 5 : 0;
    constexpr bool kUsesExplicitLdsStateTail =
        kExplicitLdsStateTailRows > 0;
    float *state_tail = reduce_out + shared_reduction_size;
    float *gate_decay = state_tail +
        kExplicitLdsStateTailRows * kernel_block_size;
    float *gate_beta = gate_decay + request_seq_len;

    int num_warps = (kernel_block_size + 63) / 64;

    // Pre-load A_log and dt_bias (constant across timesteps)
    __shared__ float A_log_h;
    __shared__ float dt_bias_h;
    if (tid == 0)
    {
        A_log_h = A_log[h];
        dt_bias_h = dt_bias[h];
    }
    __syncthreads();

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

    /*
     * Gate evaluation has no recurrent dependency. The former implementation
     * evaluated softplus, decay, and sigmoid on lane zero inside every token
     * iteration, making 255 peers wait for one long transcendental chain. Each
     * workgroup now evaluates its complete token range cooperatively once and
     * retains the exact FP32 results in LDS. The recurrent loop below consumes
     * the same per-token values without changing state arithmetic or ordering.
     */
    for (int t = tid; t < effective_seq_len; t += kernel_block_size)
    {
        const int row = request_row_base + t;
        const float x =
            alpha[row * kernel_n_heads + h] + dt_bias_h;
        const float softplus =
            x > 20.0f ? x : log1pf(expf(x));
        gate_decay[t] = expf(A_log_h * softplus);
        gate_beta[t] =
            1.0f /
            (1.0f + expf(-beta_raw[row * kernel_n_heads + h]));
    }
    if constexpr (CACHE_QK_NORMALIZATION)
    {
        if (use_qk_l2norm)
        {
#pragma clang fp contract(off)
            /* Normalization has no dependency on recurrent state. One wave
             * prepares each row before that state occupies the register file.
             * Keep the two 64-key reductions separate: adding keys 0 and 64
             * in each lane first would change the serial-decode sum tree.
             * The final two zero waves are retained explicitly as well. */
            const int lane = tid % 64;
            const int wave = tid / 64;
            for (int t = wave; t < effective_seq_len; t += kernel_block_size / 64)
            {
                const int row = request_row_base + t;
                const int base = row * qk_stride + h * kernel_d_k;
                const float q0 = Q[base + lane];
                const float q1 = Q[base + lane + 64];
                const float k0 = K[base + lane];
                const float k1 = K[base + lane + 64];
                float q_sum0 = q0 * q0;
                float q_sum1 = q1 * q1;
                float k_sum0 = k0 * k0;
                float k_sum1 = k1 * k1;
                for (int offset = 32; offset > 0; offset >>= 1)
                {
                    // The square is rounded before the first shuffle add.
                    // HIP's round-to-nearest helpers alone do not prevent LLVM
                    // contracting that first add into an FMA: the exchanged
                    // lane is rounded but the local lane would not be. The
                    // lexical contract(off) applies to these direct expressions,
                    // not helper bodies compiled outside this scope. It keeps
                    // both boundaries without changing recurrence contraction.
                    q_sum0 += __shfl_xor(q_sum0, offset);
                    q_sum1 += __shfl_xor(q_sum1, offset);
                    k_sum0 += __shfl_xor(k_sum0, offset);
                    k_sum1 += __shfl_xor(k_sum1, offset);
                }
                if (lane == 0)
                {
                    float q_total = 0.0f;
                    float k_total = 0.0f;
                    q_total += q_sum0;
                    q_total += q_sum1;
                    q_total += 0.0f;
                    q_total += 0.0f;
                    k_total += k_sum0;
                    k_total += k_sum1;
                    k_total += 0.0f;
                    k_total += 0.0f;
                    gate_beta[request_seq_len + t] =
                        scale / sqrtf(q_total + 1e-6f);
                    gate_beta[2 * request_seq_len + t] =
                        1.0f / sqrtf(k_total + 1e-6f);
                }
            }
        }
    }
    __syncthreads();

    // =====================================================================
    // REGISTER-CACHED STATE: Load state into registers ONCE
    // Each thread owns rows_per_split (=d_k/ROW_SPLIT) state values for
    // its column vi. With d_k=128, ROW_SPLIT=4: 32 floats per thread.
    // =====================================================================
    constexpr int rows_per_split = kernel_d_k / ROW_SPLIT;
    // State addressing is an affine, nonnegative element offset, not signed
    // 32-bit arithmetic. In the signed form LLVM must preserve a separate
    // sign-extended offset for every snapshot row and keeps those 32 pointer
    // offsets live through the entire recurrence, even with no snapshots.
    // Widen the common base once so each row can use a constant displacement.
    // This changes address calculation only; the four key partitions and all
    // floating-point operations below retain their serial-decode order.
    const size_t j_start =
        static_cast<size_t>(key_partition) * rows_per_split;
    // Put each 32-key partition contiguously in LDS so cached Q/K reads issue
    // 8 vectorized ds_read_b128 (float4) loads instead of 32 scalar ds_read_b32
    // loads. Within a wave64, all 16 lanes in the same key_partition read the
    // identical float4 address (4-way broadcast, zero bank conflicts).
    constexpr int input_key_step = 1;
    const size_t input_key_begin = j_start;

    // Use individual variables in groups of 8 to help the compiler
    // keep them in VGPRs (AMD compiler more likely to register-allocate
    // fixed-size unrolled groups than a single large array).
    float sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7;
    float sc8, sc9, sc10, sc11, sc12, sc13, sc14, sc15;
    float sc16, sc17, sc18, sc19, sc20, sc21, sc22, sc23;
    float sc24, sc25, sc26, sc27, sc28, sc29, sc30, sc31;

    if (vi < kernel_d_v) {
        const auto state_pack0=gdnRecurrenceLoadFour<Access>(S_initial+std::size_t(vi)*kernel_d_k+j_start+0);
        sc0=state_pack0.x;
        sc1=state_pack0.y;
        sc2=state_pack0.z;
        sc3=state_pack0.w;
        const auto state_pack1=gdnRecurrenceLoadFour<Access>(S_initial+std::size_t(vi)*kernel_d_k+j_start+4);
        sc4=state_pack1.x;
        sc5=state_pack1.y;
        sc6=state_pack1.z;
        sc7=state_pack1.w;
        const auto state_pack2=gdnRecurrenceLoadFour<Access>(S_initial+std::size_t(vi)*kernel_d_k+j_start+8);
        sc8=state_pack2.x;
        sc9=state_pack2.y;
        sc10=state_pack2.z;
        sc11=state_pack2.w;
        const auto state_pack3=gdnRecurrenceLoadFour<Access>(S_initial+std::size_t(vi)*kernel_d_k+j_start+12);
        sc12=state_pack3.x;
        sc13=state_pack3.y;
        sc14=state_pack3.z;
        sc15=state_pack3.w;
        if constexpr(STATIC_D_K==128)
        {
        const auto state_pack4=gdnRecurrenceLoadFour<Access>(S_initial+std::size_t(vi)*kernel_d_k+j_start+16);
        sc16=state_pack4.x;
        sc17=state_pack4.y;
        sc18=state_pack4.z;
        sc19=state_pack4.w;
        const auto state_pack5=gdnRecurrenceLoadFour<Access>(S_initial+std::size_t(vi)*kernel_d_k+j_start+20);
        sc20=state_pack5.x;
        sc21=state_pack5.y;
        sc22=state_pack5.z;
        sc23=state_pack5.w;
        const auto state_pack6=gdnRecurrenceLoadFour<Access>(S_initial+std::size_t(vi)*kernel_d_k+j_start+24);
        sc24=state_pack6.x;sc25=state_pack6.y;sc26=state_pack6.z;
        if constexpr(kUsesExplicitLdsStateTail)state_tail[0*kernel_block_size+tid]=state_pack6.w;else sc27=state_pack6.w;
        const auto state_pack7=gdnRecurrenceLoadFour<Access>(S_initial+std::size_t(vi)*kernel_d_k+j_start+28);
        if constexpr(kUsesExplicitLdsStateTail)
        {
            state_tail[1*kernel_block_size+tid]=state_pack7.x;
            state_tail[2*kernel_block_size+tid]=state_pack7.y;
            state_tail[3*kernel_block_size+tid]=state_pack7.z;
            state_tail[4*kernel_block_size+tid]=state_pack7.w;
        }
        else {sc28=state_pack7.x;sc29=state_pack7.y;sc30=state_pack7.z;sc31=state_pack7.w;}
        }
    } else {
        sc0=sc1=sc2=sc3=sc4=sc5=sc6=sc7=0.0f;
        sc8=sc9=sc10=sc11=sc12=sc13=sc14=sc15=0.0f;
        if constexpr (STATIC_D_K == 128)
        {
            sc16=sc17=sc18=sc19=sc20=sc21=sc22=sc23=0.0f;
            sc24=sc25=sc26=0.0f;
            if constexpr (kUsesExplicitLdsStateTail)
            {
                state_tail[0 * kernel_block_size + tid] = 0.0f;
                state_tail[1 * kernel_block_size + tid] = 0.0f;
                state_tail[2 * kernel_block_size + tid] = 0.0f;
                state_tail[3 * kernel_block_size + tid] = 0.0f;
                state_tail[4 * kernel_block_size + tid] = 0.0f;
            }
            else
            {
                sc27=sc28=sc29=sc30=sc31=0.0f;
            }
        }
    }

    for (int t = 0; t < request_seq_len; t++) {
        const int row = request_row_base + t;
        const float *q_src = Q + row * qk_stride + h * kernel_d_k;
        const float *k_src = K + row * qk_stride + h * kernel_d_k;
        const float *v_src = V + row * v_stride + h * kernel_d_v;
        float *o_dst = output + row * v_stride + h * kernel_d_v;

        if (t >= effective_seq_len) {
            if (vi < kernel_d_v && key_partition == 0)
                o_dst[vi] = 0.0f;
            continue;
        }

        float *q_local = q_tile + (t % input_tile_rows) * kernel_d_k;
        float *k_local = k_tile + (t % input_tile_rows) * kernel_d_k;
        if constexpr (CACHE_QK_NORMALIZATION)
        {
            // Q/K/V are independent input rows, unlike the recurrent state.
            // Prepare a bounded tile once so global input latency and its
            // publication barrier are paid once per tile, not once per row.
            // Waves advance independently inside the tile. Join before reuse
            // so no fast wave overwrites inputs still consumed by a slow wave.
            if (t % input_tile_rows == 0)
            {
                __syncthreads();
                const bool qk_aligned =
                    ((reinterpret_cast<uintptr_t>(Q) | reinterpret_cast<uintptr_t>(K)) & 15u) == 0u &&
                    ((qk_stride & 3) == 0) && ((kernel_d_k & 3) == 0);
                if (qk_aligned)
                {
                    constexpr int k_vecs = kernel_d_k / 4;
                    for (int cell = tid; cell < input_tile_rows * k_vecs;
                         cell += kernel_block_size)
                    {
                        const int tile_row = t + cell / k_vecs;
                        if (tile_row < effective_seq_len)
                        {
                            const int key4 = (cell % k_vecs) * 4;
                            const int base = (request_row_base + tile_row) * qk_stride +
                                h * kernel_d_k + key4;
                            const float q_s = use_qk_l2norm
                                ? gate_beta[request_seq_len + tile_row] : scale;
                            const float4 qv = *reinterpret_cast<const float4*>(Q + base);
                            const float4 kv = *reinterpret_cast<const float4*>(K + base);
                            *reinterpret_cast<float4*>(q_tile + cell * 4) =
                                make_float4(qv.x * q_s, qv.y * q_s, qv.z * q_s, qv.w * q_s);
                            if (use_qk_l2norm)
                            {
                                const float k_s = gate_beta[2 * request_seq_len + tile_row];
                                *reinterpret_cast<float4*>(k_tile + cell * 4) =
                                    make_float4(kv.x * k_s, kv.y * k_s, kv.z * k_s, kv.w * k_s);
                            }
                            else
                            {
                                *reinterpret_cast<float4*>(k_tile + cell * 4) = kv;
                            }
                        }
                    }
                }
                else
                {
                    for (int cell = tid; cell < input_tile_rows * kernel_d_k;
                         cell += kernel_block_size)
                    {
                        const int tile_row = t + cell / kernel_d_k;
                        if (tile_row < effective_seq_len)
                        {
                            const int key = cell % kernel_d_k;
                            const int base = (request_row_base + tile_row) * qk_stride +
                                h * kernel_d_k + key;
                            q_tile[cell] = Q[base] * (use_qk_l2norm
                                ? gate_beta[request_seq_len + tile_row] : scale);
                            k_tile[cell] = use_qk_l2norm
                                ? K[base] * gate_beta[2 * request_seq_len + tile_row]
                                : K[base];
                        }
                    }
                }
                const bool v_aligned =
                    (reinterpret_cast<uintptr_t>(V) & 15u) == 0u &&
                    ((v_stride & 3) == 0) && ((cols_per_block & 3) == 0) &&
                    ((kernel_d_v & 3) == 0);
                if (v_aligned)
                {
                    constexpr int v_vecs = cols_per_block / 4;
                    for (int cell = tid; cell < input_tile_rows * v_vecs;
                         cell += kernel_block_size)
                    {
                        const int tile_row = t + cell / v_vecs;
                        const int col = blockIdx.y * cols_per_block + (cell % v_vecs) * 4;
                        if (tile_row < effective_seq_len && col + 3 < kernel_d_v)
                            *reinterpret_cast<float4*>(v_tile + cell * 4) =
                                *reinterpret_cast<const float4*>(
                                    V + (request_row_base + tile_row) * v_stride +
                                    h * kernel_d_v + col);
                    }
                }
                else
                {
                    for (int cell = tid; cell < input_tile_rows * cols_per_block;
                         cell += kernel_block_size)
                    {
                        const int tile_row = t + cell / cols_per_block;
                        const int col = blockIdx.y * cols_per_block + cell % cols_per_block;
                        if (tile_row < effective_seq_len && col < kernel_d_v)
                            v_tile[cell] = V[(request_row_base + tile_row) * v_stride +
                                h * kernel_d_v + col];
                    }
                }
                __syncthreads();
            }
        }
        else
        {
            for (int i = tid; i < kernel_d_k; i += kernel_block_size)
            {
                q_local[i] = q_src[i];
                k_local[i] = k_src[i];
            }
            __syncthreads();
        }

        if constexpr (!CACHE_QK_NORMALIZATION)
        {
            if (use_qk_l2norm) {
                /*
                 * Q and K normalization are independent, but both reductions use
                 * the same fixed wavefront and warp ordering.  Keep separate
                 * accumulators and shared-memory lanes so each result remains
                 * byte-identical to the former serial Q-then-K implementation,
                 * while publishing both reductions through one barrier sequence.
                 */
                float q_sum = 0.0f;
                float k_sum = 0.0f;
                for (int i = tid; i < kernel_d_k; i += kernel_block_size)
                {
                    q_sum += q_local[i] * q_local[i];
                    k_sum += k_local[i] * k_local[i];
                }
                for (int offset = 32; offset > 0; offset >>= 1)
                {
                    q_sum += __shfl_xor(q_sum, offset);
                    k_sum += __shfl_xor(k_sum, offset);
                }
                if (tid % 64 == 0)
                {
                    warp_sums[tid / 64] = q_sum;
                    warp_sums[8 + tid / 64] = k_sum;
                }
                __syncthreads();
                if (tid == 0)
                {
                    float q_total = 0.0f;
                    float k_total = 0.0f;
                    for (int w = 0; w < num_warps; ++w)
                    {
                        q_total += warp_sums[w];
                        k_total += warp_sums[8 + w];
                    }
                    warp_sums[0] = q_total;
                    warp_sums[8] = k_total;
                }
                __syncthreads();

                const float q_inv =
                    scale / sqrtf(warp_sums[0] + 1e-6f);
                const float k_inv =
                    1.0f / sqrtf(warp_sums[8] + 1e-6f);
                for (int i = tid; i < kernel_d_k; i += kernel_block_size)
                {
                    q_local[i] *= q_inv;
                    k_local[i] *= k_inv;
                }
                __syncthreads();
            } else {
                for (int i = tid; i < kernel_d_k; i += kernel_block_size)
                    q_local[i] *= scale;
                __syncthreads();
            }
        }

        const float decay = gate_decay[t];
        const float beta_h = gate_beta[t];

        // K is immutable for both recurrence passes. Retain this lane's key
        // partition across the delta-publication barrier instead of issuing a
        // second LDS read for every state update. The affine state addresses
        // above leave room for these values without private-memory spills.
        float k_registers[rows_per_split];
        if constexpr ((rows_per_split & 3) == 0 && (kernel_d_k & 3) == 0)
        {
            const float4* k_local4 = reinterpret_cast<const float4*>(k_local + input_key_begin);
#pragma unroll
            for (int key4 = 0; key4 < rows_per_split / 4; ++key4)
            {
                const float4 kv4 = k_local4[key4];
                k_registers[key4 * 4 + 0] = kv4.x;
                k_registers[key4 * 4 + 1] = kv4.y;
                k_registers[key4 * 4 + 2] = kv4.z;
                k_registers[key4 * 4 + 3] = kv4.w;
            }
        }
        else
        {
#pragma unroll
            for (int key = 0; key < rows_per_split; ++key)
                k_registers[key] = k_local[input_key_begin + input_key_step * key];
        }

        // =================================================================
        // DECODE-EQUIVALENT register-cached state processing
        // Pass 1: round decay once into the resident state, then observe it.
        //
        // The canonical recurrence is `S = S * decay`, `kv = S^T k`, then
        // `S = S + k outer delta`. ROCm M=1/grouped decode, CUDA, and CPU use
        // this same rounded intermediate. Reusing it removes one dependency-
        // chained multiply per state cell without changing the GDN equation.
        // =================================================================
        float partial_kv = 0.0f;
        if (vi < kernel_d_v) {
#define LLAMINAR_ROCM_GDN_DECAY_OBSERVE(OFFSET, MEMBER)                       \
            MEMBER *= decay;                                                  \
            partial_kv += MEMBER * k_registers[OFFSET]
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(0, sc0);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(1, sc1);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(2, sc2);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(3, sc3);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(4, sc4);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(5, sc5);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(6, sc6);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(7, sc7);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(8, sc8);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(9, sc9);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(10, sc10);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(11, sc11);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(12, sc12);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(13, sc13);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(14, sc14);
            LLAMINAR_ROCM_GDN_DECAY_OBSERVE(15, sc15);
            if constexpr (STATIC_D_K == 128)
            {
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(16, sc16);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(17, sc17);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(18, sc18);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(19, sc19);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(20, sc20);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(21, sc21);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(22, sc22);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(23, sc23);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(24, sc24);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(25, sc25);
                LLAMINAR_ROCM_GDN_DECAY_OBSERVE(26, sc26);
                if constexpr (kUsesExplicitLdsStateTail)
                {
                    float tail_state =
                        state_tail[0 * kernel_block_size + tid] * decay;
                    state_tail[0 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[27];

                    tail_state =
                        state_tail[1 * kernel_block_size + tid] * decay;
                    state_tail[1 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[28];

                    tail_state =
                        state_tail[2 * kernel_block_size + tid] * decay;
                    state_tail[2 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[29];

                    tail_state =
                        state_tail[3 * kernel_block_size + tid] * decay;
                    state_tail[3 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[30];

                    tail_state =
                        state_tail[4 * kernel_block_size + tid] * decay;
                    state_tail[4 * kernel_block_size + tid] = tail_state;
                    partial_kv += tail_state * k_registers[31];
                }
                else
                {
                    sc27 *= decay; partial_kv += sc27 * k_registers[27];
                    sc28 *= decay; partial_kv += sc28 * k_registers[28];
                    sc29 *= decay; partial_kv += sc29 * k_registers[29];
                    sc30 *= decay; partial_kv += sc30 * k_registers[30];
                    sc31 *= decay; partial_kv += sc31 * k_registers[31];
                }
            }
#undef LLAMINAR_ROCM_GDN_DECAY_OBSERVE
        }
        if constexpr (!CACHE_QK_NORMALIZATION)
        {
            reduce_kv[tid] = partial_kv;
            __syncthreads();
        }

        // Reduce kv across splits and compute delta
        float delta = 0.0f;
        if (vi < kernel_d_v) {
            int reduction_col = 0;
            if constexpr (CACHE_QK_NORMALIZATION)
            {
                reduction_col = column_in_block;
            }
            else if constexpr (STATIC_BLOCK_SIZE == 256)
            {
                /*
                 * Keep this invariant address out of the 425-row live range.
                 * Clang otherwise hoists `tid % 64` before the loop, exhausts
                 * the 128-VGPR two-wave budget, and spills the address through
                 * private memory. The volatile instruction creates the same
                 * integer column locally and lets it die after this reduction.
                 */
                asm volatile(
                    "v_and_b32_e32 %0, 63, %1"
                    : "=v"(reduction_col)
                    : "v"(tid));
            }
            else
            {
                reduction_col = tid % cols_per_block;
            }
            float kv = 0.0f;
            for (int s = 0; s < ROW_SPLIT; s++)
            {
                if constexpr (CACHE_QK_NORMALIZATION)
                    kv += __shfl(partial_kv,
                        tid % columns_per_wave + s * columns_per_wave, 64);
                else
                    kv += reduce_kv[reduction_col + s * cols_per_block];
            }
            const float value = CACHE_QK_NORMALIZATION
                ? v_tile[(t % input_tile_rows) * cols_per_block + reduction_col]
                : v_src[vi];
            delta = (value - kv) * beta_h;
        }

        // =================================================================
        // Pass 2: Update state + accumulate output (all in registers)
        // =================================================================
        // Stage Q independently of the dependent output FMA chain. K and Q
        // lifetimes overlap here deliberately; compiler spill certification
        // proves this remains a register-only operation for the selected ISA.
        float q_registers[rows_per_split];
        if constexpr (CACHE_QK_NORMALIZATION)
        {
            if constexpr ((rows_per_split & 3) == 0 && (kernel_d_k & 3) == 0)
            {
                const float4* q_local4 = reinterpret_cast<const float4*>(q_local + input_key_begin);
#pragma unroll
                for (int key4 = 0; key4 < rows_per_split / 4; ++key4)
                {
                    const float4 qv4 = q_local4[key4];
                    q_registers[key4 * 4 + 0] = qv4.x;
                    q_registers[key4 * 4 + 1] = qv4.y;
                    q_registers[key4 * 4 + 2] = qv4.z;
                    q_registers[key4 * 4 + 3] = qv4.w;
                }
            }
            else
            {
#pragma unroll
                for (int key = 0; key < rows_per_split; ++key)
                    q_registers[key] = q_local[input_key_begin + input_key_step * key];
            }
        }
        float partial_out = 0.0f;
        if (vi < kernel_d_v) {
#define LLAMINAR_ROCM_GDN_UPDATE_PROJECT(OFFSET, MEMBER)                      \
            MEMBER += k_registers[OFFSET] * delta;                            \
            partial_out += MEMBER * (CACHE_QK_NORMALIZATION ? q_registers[OFFSET] \
                : q_local[input_key_begin + input_key_step * OFFSET])
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(0, sc0);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(1, sc1);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(2, sc2);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(3, sc3);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(4, sc4);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(5, sc5);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(6, sc6);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(7, sc7);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(8, sc8);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(9, sc9);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(10, sc10);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(11, sc11);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(12, sc12);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(13, sc13);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(14, sc14);
            LLAMINAR_ROCM_GDN_UPDATE_PROJECT(15, sc15);
            if constexpr (STATIC_D_K == 128)
            {
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(16, sc16);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(17, sc17);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(18, sc18);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(19, sc19);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(20, sc20);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(21, sc21);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(22, sc22);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(23, sc23);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(24, sc24);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(25, sc25);
                LLAMINAR_ROCM_GDN_UPDATE_PROJECT(26, sc26);
                if constexpr (kUsesExplicitLdsStateTail)
                {
                    float tail_state =
                        state_tail[0 * kernel_block_size + tid] +
                        k_registers[27] * delta;
                    state_tail[0 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 27];

                    tail_state =
                        state_tail[1 * kernel_block_size + tid] +
                        k_registers[28] * delta;
                    state_tail[1 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 28];

                    tail_state =
                        state_tail[2 * kernel_block_size + tid] +
                        k_registers[29] * delta;
                    state_tail[2 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 29];

                    tail_state =
                        state_tail[3 * kernel_block_size + tid] +
                        k_registers[30] * delta;
                    state_tail[3 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 30];

                    tail_state =
                        state_tail[4 * kernel_block_size + tid] +
                        k_registers[31] * delta;
                    state_tail[4 * kernel_block_size + tid] = tail_state;
                    partial_out += tail_state * q_local[j_start + 31];
                }
                else
                {
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(27, sc27);
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(28, sc28);
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(29, sc29);
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(30, sc30);
                    LLAMINAR_ROCM_GDN_UPDATE_PROJECT(31, sc31);
                }
            }
#undef LLAMINAR_ROCM_GDN_UPDATE_PROJECT
        }
        if (SNAPSHOTS == GdnPrefillSnapshots::BoundedRows &&
            state_snapshots && row < max_snapshot_rows && vi < kernel_d_v) {
            float *snapshot =
                state_snapshots +
                (size_t)row * snapshot_stride_floats +
                (size_t)h * kernel_d_k * kernel_d_v;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+0] = sc0;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+1] = sc1;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+2] = sc2;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+3] = sc3;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+4] = sc4;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+5] = sc5;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+6] = sc6;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+7] = sc7;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+8] = sc8;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+9] = sc9;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+10] = sc10;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+11] = sc11;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+12] = sc12;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+13] = sc13;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+14] = sc14;
            snapshot[std::size_t(vi)*kernel_d_k+j_start+15] = sc15;
            if constexpr (STATIC_D_K == 128)
            {
                snapshot[std::size_t(vi)*kernel_d_k+j_start+16] = sc16;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+17] = sc17;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+18] = sc18;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+19] = sc19;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+20] = sc20;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+21] = sc21;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+22] = sc22;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+23] = sc23;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+24] = sc24;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+25] = sc25;
                snapshot[std::size_t(vi)*kernel_d_k+j_start+26] = sc26;
                if constexpr (kUsesExplicitLdsStateTail)
                {
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+27] =
                        state_tail[0 * kernel_block_size + tid];
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+28] =
                        state_tail[1 * kernel_block_size + tid];
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+29] =
                        state_tail[2 * kernel_block_size + tid];
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+30] =
                        state_tail[3 * kernel_block_size + tid];
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+31] =
                        state_tail[4 * kernel_block_size + tid];
                }
                else
                {
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+27] = sc27;
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+28] = sc28;
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+29] = sc29;
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+30] = sc30;
                    snapshot[std::size_t(vi)*kernel_d_k+j_start+31] = sc31;
                }
            }
        }
        if constexpr (!CACHE_QK_NORMALIZATION)
        {
            reduce_out[tid] = partial_out;
            __syncthreads();
        }

        // Every source lane must participate in a wave shuffle. Exchanging
        // values inside the writer-only branch would read inactive partitions.
        float wave_output = 0.0f;
        if constexpr (CACHE_QK_NORMALIZATION)
        {
            for (int s = 0; s < ROW_SPLIT; ++s)
                wave_output += __shfl(partial_out,
                    tid % columns_per_wave + s * columns_per_wave, 64);
        }
        // Reduce output and write (only split_id=0 writes).
        if (vi < kernel_d_v && key_partition == 0) {
            int reduction_col = 0;
            if constexpr (!CACHE_QK_NORMALIZATION && STATIC_BLOCK_SIZE == 256)
            {
                asm volatile(
                    "v_and_b32_e32 %0, 63, %1"
                    : "=v"(reduction_col)
                    : "v"(tid));
            }
            else
            {
                reduction_col = tid % cols_per_block;
            }
            float out_vi = wave_output;
            if constexpr (!CACHE_QK_NORMALIZATION)
            {
                for (int s = 0; s < ROW_SPLIT; s++)
                    out_vi += reduce_out[reduction_col + s * cols_per_block];
            }
            o_dst[vi] = out_vi;
        }
    }

    // =====================================================================
    // Write state back to global memory ONCE at the end
    // =====================================================================
    if (vi < kernel_d_v) {
        gdnRecurrenceStoreFour<Access>(S_updated+std::size_t(vi)*kernel_d_k+j_start+0,make_float4(sc0,sc1,sc2,sc3));
        gdnRecurrenceStoreFour<Access>(S_updated+std::size_t(vi)*kernel_d_k+j_start+4,make_float4(sc4,sc5,sc6,sc7));
        gdnRecurrenceStoreFour<Access>(S_updated+std::size_t(vi)*kernel_d_k+j_start+8,make_float4(sc8,sc9,sc10,sc11));
        gdnRecurrenceStoreFour<Access>(S_updated+std::size_t(vi)*kernel_d_k+j_start+12,make_float4(sc12,sc13,sc14,sc15));
        if constexpr(STATIC_D_K==128)
        {
        gdnRecurrenceStoreFour<Access>(S_updated+std::size_t(vi)*kernel_d_k+j_start+16,make_float4(sc16,sc17,sc18,sc19));
        gdnRecurrenceStoreFour<Access>(S_updated+std::size_t(vi)*kernel_d_k+j_start+20,make_float4(sc20,sc21,sc22,sc23));
        gdnRecurrenceStoreFour<Access>(S_updated+std::size_t(vi)*kernel_d_k+j_start+24,make_float4(sc24,sc25,sc26,(kUsesExplicitLdsStateTail?state_tail[0*kernel_block_size+tid]:sc27)));
        gdnRecurrenceStoreFour<Access>(S_updated+std::size_t(vi)*kernel_d_k+j_start+28,make_float4((kUsesExplicitLdsStateTail?state_tail[1*kernel_block_size+tid]:sc28),(kUsesExplicitLdsStateTail?state_tail[2*kernel_block_size+tid]:sc29),(kUsesExplicitLdsStateTail?state_tail[3*kernel_block_size+tid]:sc30),(kUsesExplicitLdsStateTail?state_tail[4*kernel_block_size+tid]:sc31)));
        }
    }

}

/**
 * @brief Value-major long-prefill recurrence consuming pre-normalized/pre-scaled Q and K.
 *
 * Eliminates the redundant 4x per-head Q/K L2-norm HBM pre-pass and collapses the
 * 8 KB per-sequence gate/scale LDS table into a 128-byte per-tile table (18.5 KB total
 * static LDS -> 3 WGs/CU on MI50, 0B spills). Computes decay and beta per tile directly
 * from read-only alpha/beta_raw inputs so read-only operands are never mutated.
 */
template <GdnRecurrenceEndpointAccess Access, int BS = 128>
__global__ __launch_bounds__(BS, BS == 64 ? 4 : 2)
void rocm_gdn_value_major_prenorm_chunk_kernel(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    const float *__restrict__ alpha,
    const float *__restrict__ beta_raw,
    const float *__restrict__ A_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ output,
    const float *initial_state,
    float *updated_state,
    const int *__restrict__ effective_seq_len_ptr,
    int request_count,
    int request_seq_len,
    int n_heads)
{
    constexpr int DK = 128;
    constexpr int DV = 128;
    constexpr int TILE_T = 16;
    constexpr int GATE_CHUNK = 512;
    constexpr int ROW_SPLIT = 4;
    constexpr int CPW = 64 / ROW_SPLIT; // 16
    constexpr int CPB = BS / ROW_SPLIT; // 32 (BS=128) or 16 (BS=64)

    const int request = static_cast<int>(blockIdx.z);
    const int h = static_cast<int>(blockIdx.x);
    if (request >= request_count || h >= n_heads)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const int col_in_blk = (tid / 64) * CPW + (tid % CPW);
    const int kp = (tid % 64) / CPW;
    const int vi = static_cast<int>(blockIdx.y) * CPB + col_in_blk;
    const int qk_stride = n_heads * DK;
    const int v_stride = n_heads * DV;
    const int request_row_base = request * request_seq_len;

    const size_t request_state_stride =
        static_cast<size_t>(n_heads) * static_cast<size_t>(DK) * static_cast<size_t>(DV);
    const float *S_in = initial_state +
        static_cast<size_t>(request) * request_state_stride +
        static_cast<size_t>(h) * static_cast<size_t>(DK) * static_cast<size_t>(DV);
    float *S_out = updated_state +
        static_cast<size_t>(request) * request_state_stride +
        static_cast<size_t>(h) * static_cast<size_t>(DK) * static_cast<size_t>(DV);

    __shared__ __align__(16) float q_tile[TILE_T * DK];
    __shared__ __align__(16) float k_tile[TILE_T * DK];
    __shared__ __align__(16) float v_tile[TILE_T * CPB];
    __shared__ float g_dec[GATE_CHUNK];
    __shared__ float g_bet[GATE_CHUNK];
    const float a_log_val = A_log[h];
    const float dt_bias_val = dt_bias[h];

    int effective_seq_len = request_seq_len;
    if (effective_seq_len_ptr)
    {
        const int raw = effective_seq_len_ptr[request];
        effective_seq_len = raw < 0 ? 0 : (raw > request_seq_len ? request_seq_len : raw);
    }

    const size_t j0 = static_cast<size_t>(kp) * 32u;
    float s0, s1, s2, s3, s4, s5, s6, s7;
    float s8, s9, s10, s11, s12, s13, s14, s15;
    float s16, s17, s18, s19, s20, s21, s22, s23;
    float s24, s25, s26, s27, s28, s29, s30, s31;
    {
        const float *s_row = S_in + static_cast<size_t>(vi) * DK + j0;
        { const auto p = gdnRecurrenceLoadFour<Access>(s_row + 0);  s0=p.x;  s1=p.y;  s2=p.z;  s3=p.w; }
        { const auto p = gdnRecurrenceLoadFour<Access>(s_row + 4);  s4=p.x;  s5=p.y;  s6=p.z;  s7=p.w; }
        { const auto p = gdnRecurrenceLoadFour<Access>(s_row + 8);  s8=p.x;  s9=p.y;  s10=p.z; s11=p.w; }
        { const auto p = gdnRecurrenceLoadFour<Access>(s_row + 12); s12=p.x; s13=p.y; s14=p.z; s15=p.w; }
        { const auto p = gdnRecurrenceLoadFour<Access>(s_row + 16); s16=p.x; s17=p.y; s18=p.z; s19=p.w; }
        { const auto p = gdnRecurrenceLoadFour<Access>(s_row + 20); s20=p.x; s21=p.y; s22=p.z; s23=p.w; }
        { const auto p = gdnRecurrenceLoadFour<Access>(s_row + 24); s24=p.x; s25=p.y; s26=p.z; s27=p.w; }
        { const auto p = gdnRecurrenceLoadFour<Access>(s_row + 28); s28=p.x; s29=p.y; s30=p.z; s31=p.w; }
    }

    const bool qk_aligned =
        ((reinterpret_cast<uintptr_t>(Q) | reinterpret_cast<uintptr_t>(K)) & 15u) == 0u;
    const bool v_aligned = (reinterpret_cast<uintptr_t>(V) & 15u) == 0u;
    auto block_sync = [&]() __attribute__((always_inline)) {
#if defined(__GFX9__)
        if constexpr (BS > 64) __syncthreads();
        else asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
        __syncthreads();
#endif
    };

    for (int t_chunk = 0; t_chunk < effective_seq_len; t_chunk += GATE_CHUNK)
    {
        const int chunk_end = min(effective_seq_len, t_chunk + GATE_CHUNK);
        const int chunk_len = chunk_end - t_chunk;
        // Precompute decay/beta cooperatively across all BS threads once per 512-token chunk
        // instead of stalling 112 threads behind a 16-lane transcendental chain every 16 tokens.
        for (int tg = tid; tg < chunk_len; tg += BS)
        {
            const int row = request_row_base + t_chunk + tg;
            const float x = alpha[static_cast<size_t>(row) * n_heads + h] + dt_bias_val;
            const float softplus = x > 20.0f ? x : log1pf(expf(x));
            g_dec[tg] = expf(a_log_val * softplus);
            g_bet[tg] = 1.0f / (1.0f + expf(-beta_raw[static_cast<size_t>(row) * n_heads + h]));
        }
        block_sync();

        for (int t0 = t_chunk; t0 < chunk_end; t0 += TILE_T)
        {
            if (t0 > t_chunk) block_sync();
            const int t_cnt = min(TILE_T, chunk_end - t0);
            if (qk_aligned)
            {
                constexpr int KV = DK / 4;
                for (int c = tid; c < t_cnt * KV; c += BS)
                {
                    const int tr = c / KV;
                    const int k4 = (c % KV) * 4;
                    const size_t base = static_cast<size_t>(request_row_base + t0 + tr) * qk_stride +
                                        static_cast<size_t>(h) * DK + k4;
                    *reinterpret_cast<float4 *>(q_tile + c * 4) = *reinterpret_cast<const float4 *>(Q + base);
                    *reinterpret_cast<float4 *>(k_tile + c * 4) = *reinterpret_cast<const float4 *>(K + base);
                }
            }
            else
            {
                for (int c = tid; c < t_cnt * DK; c += BS)
                {
                    const int tr = c / DK;
                    const int k = c % DK;
                    const size_t base = static_cast<size_t>(request_row_base + t0 + tr) * qk_stride +
                                        static_cast<size_t>(h) * DK + k;
                    q_tile[c] = Q[base];
                    k_tile[c] = K[base];
                }
            }
            if (v_aligned)
            {
                constexpr int VV = CPB / 4;
                for (int c = tid; c < t_cnt * VV; c += BS)
                {
                    const int tr = c / VV;
                    const int col = static_cast<int>(blockIdx.y) * CPB + (c % VV) * 4;
                    const size_t base = static_cast<size_t>(request_row_base + t0 + tr) * v_stride +
                                        static_cast<size_t>(h) * DV + col;
                    *reinterpret_cast<float4 *>(v_tile + c * 4) = *reinterpret_cast<const float4 *>(V + base);
                }
            }
            else
            {
                for (int c = tid; c < t_cnt * CPB; c += BS)
                {
                    const int tr = c / CPB;
                    const int col = static_cast<int>(blockIdx.y) * CPB + (c % CPB);
                    v_tile[c] = V[static_cast<size_t>(request_row_base + t0 + tr) * v_stride +
                                  static_cast<size_t>(h) * DV + col];
                }
            }
            block_sync();

            const bool out_aligned = (reinterpret_cast<uintptr_t>(output) & 15u) == 0u;
            const int base_lane = tid % CPW;
#if defined(__GFX9__)
            auto bperm_lane = [](float v, int lane_idx) __attribute__((always_inline)) {
                return __int_as_float(__builtin_amdgcn_ds_bpermute(lane_idx << 2, __float_as_int(v)));
            };
#endif
            for (int tr = 0; tr < t_cnt; ++tr)
            {
                const float decay = g_dec[(t0 - t_chunk) + tr];
                const float beta_h = g_bet[(t0 - t_chunk) + tr];
                const float4 *k4 = reinterpret_cast<const float4 *>(k_tile + tr * DK + j0);
                float kr[32];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const float4 v = k4[i];
                    kr[i * 4 + 0] = v.x;
                    kr[i * 4 + 1] = v.y;
                    kr[i * 4 + 2] = v.z;
                    kr[i * 4 + 3] = v.w;
                }
                // Interleave independent decay scaling (distance-2 ahead) inside the serial k-dot
                // FMA chain to hide 4-cycle VALU latency while preserving exact IEEE-754 order.
                float pkv = 0.0f;
                s0 *= decay; s1 *= decay;
#define LLAMINAR_GDN_PN_STEP1(I, MS, MN) MN *= decay; pkv += MS * kr[I]
                LLAMINAR_GDN_PN_STEP1(0, s0, s2);   LLAMINAR_GDN_PN_STEP1(1, s1, s3);
                LLAMINAR_GDN_PN_STEP1(2, s2, s4);   LLAMINAR_GDN_PN_STEP1(3, s3, s5);
                LLAMINAR_GDN_PN_STEP1(4, s4, s6);   LLAMINAR_GDN_PN_STEP1(5, s5, s7);
                LLAMINAR_GDN_PN_STEP1(6, s6, s8);   LLAMINAR_GDN_PN_STEP1(7, s7, s9);
                LLAMINAR_GDN_PN_STEP1(8, s8, s10);  LLAMINAR_GDN_PN_STEP1(9, s9, s11);
                LLAMINAR_GDN_PN_STEP1(10, s10, s12); LLAMINAR_GDN_PN_STEP1(11, s11, s13);
                LLAMINAR_GDN_PN_STEP1(12, s12, s14); LLAMINAR_GDN_PN_STEP1(13, s13, s15);
                LLAMINAR_GDN_PN_STEP1(14, s14, s16); LLAMINAR_GDN_PN_STEP1(15, s15, s17);
                LLAMINAR_GDN_PN_STEP1(16, s16, s18); LLAMINAR_GDN_PN_STEP1(17, s17, s19);
                LLAMINAR_GDN_PN_STEP1(18, s18, s20); LLAMINAR_GDN_PN_STEP1(19, s19, s21);
                LLAMINAR_GDN_PN_STEP1(20, s20, s22); LLAMINAR_GDN_PN_STEP1(21, s21, s23);
                LLAMINAR_GDN_PN_STEP1(22, s22, s24); LLAMINAR_GDN_PN_STEP1(23, s23, s25);
                LLAMINAR_GDN_PN_STEP1(24, s24, s26); LLAMINAR_GDN_PN_STEP1(25, s25, s27);
                LLAMINAR_GDN_PN_STEP1(26, s26, s28); LLAMINAR_GDN_PN_STEP1(27, s27, s29);
                LLAMINAR_GDN_PN_STEP1(28, s28, s30); LLAMINAR_GDN_PN_STEP1(29, s29, s31);
#undef LLAMINAR_GDN_PN_STEP1
                pkv += s30 * kr[30];
                pkv += s31 * kr[31];

                // Pipeline q4 LDS loads before ds_bpermute so LDS latency overlaps kv shuffle.
                const float4 *q4 = reinterpret_cast<const float4 *>(q_tile + tr * DK + j0);
                float qr[32];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const float4 v = q4[i];
                    qr[i * 4 + 0] = v.x;
                    qr[i * 4 + 1] = v.y;
                    qr[i * 4 + 2] = v.z;
                    qr[i * 4 + 3] = v.w;
                }

#if defined(__GFX9__)
                const float kv0 = bperm_lane(pkv, base_lane + 0 * CPW);
                const float kv1 = bperm_lane(pkv, base_lane + 1 * CPW);
                const float kv2 = bperm_lane(pkv, base_lane + 2 * CPW);
                const float kv3 = bperm_lane(pkv, base_lane + 3 * CPW);
#else
                const float kv0 = __shfl(pkv, base_lane + 0 * CPW, 64);
                const float kv1 = __shfl(pkv, base_lane + 1 * CPW, 64);
                const float kv2 = __shfl(pkv, base_lane + 2 * CPW, 64);
                const float kv3 = __shfl(pkv, base_lane + 3 * CPW, 64);
#endif
                const float kv = (((0.0f + kv0) + kv1) + kv2) + kv3;
                const float delta = (v_tile[tr * CPB + col_in_blk] - kv) * beta_h;

                float pout = 0.0f;
                s0 += kr[0] * delta; s1 += kr[1] * delta;
#define LLAMINAR_GDN_PN_STEP2(I, MS, MN) MN += kr[(I) + 2] * delta; pout += MS * qr[I]
                LLAMINAR_GDN_PN_STEP2(0, s0, s2);   LLAMINAR_GDN_PN_STEP2(1, s1, s3);
                LLAMINAR_GDN_PN_STEP2(2, s2, s4);   LLAMINAR_GDN_PN_STEP2(3, s3, s5);
                LLAMINAR_GDN_PN_STEP2(4, s4, s6);   LLAMINAR_GDN_PN_STEP2(5, s5, s7);
                LLAMINAR_GDN_PN_STEP2(6, s6, s8);   LLAMINAR_GDN_PN_STEP2(7, s7, s9);
                LLAMINAR_GDN_PN_STEP2(8, s8, s10);  LLAMINAR_GDN_PN_STEP2(9, s9, s11);
                LLAMINAR_GDN_PN_STEP2(10, s10, s12); LLAMINAR_GDN_PN_STEP2(11, s11, s13);
                LLAMINAR_GDN_PN_STEP2(12, s12, s14); LLAMINAR_GDN_PN_STEP2(13, s13, s15);
                LLAMINAR_GDN_PN_STEP2(14, s14, s16); LLAMINAR_GDN_PN_STEP2(15, s15, s17);
                LLAMINAR_GDN_PN_STEP2(16, s16, s18); LLAMINAR_GDN_PN_STEP2(17, s17, s19);
                LLAMINAR_GDN_PN_STEP2(18, s18, s20); LLAMINAR_GDN_PN_STEP2(19, s19, s21);
                LLAMINAR_GDN_PN_STEP2(20, s20, s22); LLAMINAR_GDN_PN_STEP2(21, s21, s23);
                LLAMINAR_GDN_PN_STEP2(22, s22, s24); LLAMINAR_GDN_PN_STEP2(23, s23, s25);
                LLAMINAR_GDN_PN_STEP2(24, s24, s26); LLAMINAR_GDN_PN_STEP2(25, s25, s27);
                LLAMINAR_GDN_PN_STEP2(26, s26, s28); LLAMINAR_GDN_PN_STEP2(27, s27, s29);
                LLAMINAR_GDN_PN_STEP2(28, s28, s30); LLAMINAR_GDN_PN_STEP2(29, s29, s31);
#undef LLAMINAR_GDN_PN_STEP2
                pout += s30 * qr[30];
                pout += s31 * qr[31];
#if defined(__GFX9__)
                const float po1 = bperm_lane(pout, base_lane + 1 * CPW);
                const float po2 = bperm_lane(pout, base_lane + 2 * CPW);
                const float po3 = bperm_lane(pout, base_lane + 3 * CPW);
                const float wout = (((0.0f + pout) + po1) + po2) + po3;
#else
                const float po0 = __shfl(pout, base_lane + 0 * CPW, 64);
                const float po1 = __shfl(pout, base_lane + 1 * CPW, 64);
                const float po2 = __shfl(pout, base_lane + 2 * CPW, 64);
                const float po3 = __shfl(pout, base_lane + 3 * CPW, 64);
                const float wout = (((0.0f + po0) + po1) + po2) + po3;
#endif
                if (kp == 0)
                {
                    if (out_aligned)
                        v_tile[tr * CPB + col_in_blk] = wout;
                    else
                        output[static_cast<size_t>(request_row_base + t0 + tr) * v_stride +
                               static_cast<size_t>(h) * DV + vi] = wout;
                }
            }
            if (out_aligned)
            {
                block_sync();
                constexpr int VV = CPB / 4;
                for (int c = tid; c < t_cnt * VV; c += BS)
                {
                    const int tr = c / VV;
                    const int col = static_cast<int>(blockIdx.y) * CPB + (c % VV) * 4;
                    const size_t base = static_cast<size_t>(request_row_base + t0 + tr) * v_stride +
                                        static_cast<size_t>(h) * DV + col;
                    *reinterpret_cast<float4 *>(output + base) = *reinterpret_cast<const float4 *>(v_tile + c * 4);
                }
            }
        }
        block_sync();
    }

    if (kp == 0)
    {
        for (int t = effective_seq_len; t < request_seq_len; ++t)
            output[static_cast<size_t>(request_row_base + t) * v_stride +
                   static_cast<size_t>(h) * DV + vi] = 0.0f;
    }

    {
        float *s_row = S_out + static_cast<size_t>(vi) * DK + j0;
        gdnRecurrenceStoreFour<Access>(s_row + 0,  make_float4(s0,  s1,  s2,  s3));
        gdnRecurrenceStoreFour<Access>(s_row + 4,  make_float4(s4,  s5,  s6,  s7));
        gdnRecurrenceStoreFour<Access>(s_row + 8,  make_float4(s8,  s9,  s10, s11));
        gdnRecurrenceStoreFour<Access>(s_row + 12, make_float4(s12, s13, s14, s15));
        gdnRecurrenceStoreFour<Access>(s_row + 16, make_float4(s16, s17, s18, s19));
        gdnRecurrenceStoreFour<Access>(s_row + 20, make_float4(s20, s21, s22, s23));
        gdnRecurrenceStoreFour<Access>(s_row + 24, make_float4(s24, s25, s26, s27));
        gdnRecurrenceStoreFour<Access>(s_row + 28, make_float4(s28, s29, s30, s31));
    }
}

}

namespace
{
/**
 * @brief Enqueue one explicit raw value-major row program over borrowed original coordinates.
 * @tparam D_K Original64/128 width.
 * @tparam InputLayout Immutable original planar/merged source interpretation.
 * @param p Validated physical row/state/gate tuple; merged q occupies query.
 * @param merged_heads Original compact heads, ignored for expanded planar.
 * @param offset Original modular merged-head offset, ignored for planar.
 * @param hs Exact caller-owned stream.
 * @return Native enqueue status; no replay, format conversion or alternate math.
 */
template<int D_K,GDNRecurrentInputLayout InputLayout>
bool enqueueGdnValueMajorRows(const llaminar2::gdn::PlanarRecurrenceInput& p,
    int merged_heads,int offset,hipStream_t hs)
{
    const dim3 grid(p.rows.requests()*p.heads,1+(p.value_width-1)/32);
#define VALUE_MAJOR_ARGS p.query,p.key,p.value,p.alpha,p.beta_raw,p.A_log,p.dt_bias,p.output,p.initial_state,p.updated_state, \
    p.rows.requests(),p.rows.rowsPerRequest(),p.heads,p.value_width,p.normalize_qk,p.rows.lengthOwner(),0, \
    p.snapshots,p.snapshot_stride_floats,p.max_snapshot_rows,merged_heads,offset
    if(p.rows.rowsPerRequest()==1)
    {
        std::uintptr_t alignment=reinterpret_cast<std::uintptr_t>(p.query)|
            reinterpret_cast<std::uintptr_t>(p.initial_state)|reinterpret_cast<std::uintptr_t>(p.updated_state);
        if constexpr(InputLayout==GDNRecurrentInputLayout::ExpandedPlanar)alignment|=reinterpret_cast<std::uintptr_t>(p.key);
        const auto raw_stride=2*std::size_t(merged_heads)*D_K+std::size_t(p.heads)*p.value_width;
        const bool vector_endpoints=(alignment%16==0)&&
            (InputLayout==GDNRecurrentInputLayout::ExpandedPlanar||p.rows.requests()==1||raw_stride%4==0);
        if(vector_endpoints)
            hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_value_major_scalar_kernel<D_K,InputLayout,
                GdnRecurrenceEndpointAccess::VectorAligned>),grid,dim3(512),0,hs,VALUE_MAJOR_ARGS);
        else
            hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_value_major_scalar_kernel<D_K,InputLayout,
                GdnRecurrenceEndpointAccess::ScalarAligned>),grid,dim3(512),0,hs,VALUE_MAJOR_ARGS);
    }
    else
    {
        constexpr int tail=D_K/4>22?D_K/4-22:0;
        constexpr std::size_t shared=(2*D_K+4+2*128+tail*128)*sizeof(float);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_value_major_recurrent_step_kernel<D_K,InputLayout>),
            grid,dim3(128),shared,hs,VALUE_MAJOR_ARGS);
    }
#undef VALUE_MAJOR_ARGS
    return hipGetLastError()==hipSuccess;
}

/**
 * @brief Enqueue every original optimized long-M geometry in one explicit physical layout.
 * @tparam Layout Canonical persistent state-bank format.
 * @tparam Access Immutable endpoint alignment program for value-major storage.
 * @param p Validated original planar operands and replay-owned counts.
 * @param hs Exact caller-owned stream.
 * @return Native enqueue status; shared limits retain native hard-error behavior.
 */
#include "ROCmGatedDeltaNetWYPrefill.hip.inc"

template<llaminar2::GDNRecurrenceStateLayout Layout,GdnRecurrenceEndpointAccess Access>
bool enqueueGdnPlanarLong(const llaminar2::gdn::PlanarRecurrenceInput& p,hipStream_t hs)
{
    if constexpr (Layout == llaminar2::GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
    {
        if (p.qk_prenormalized_scaled && !p.snapshots &&
            p.key_width == 128 && p.value_width == 128 &&
            p.rows.requests() * p.heads <= 24)
        {
            if (p.rows.requests() == 1 && p.wy_workspace != nullptr)
            {
                const std::size_t required_wy = llaminar2::gdn::gdnWYPrefillWorkspaceFloats(
                    p.rows.rowsPerRequest(), p.heads, 128, 128);
                if (required_wy > 0 && p.wy_workspace_floats >= required_wy)
                    return enqueueGdnWYPrefill128<Access>(p, hs);
            }
            const dim3 prenorm_grid(p.heads, 4, p.rows.requests());
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(rocm_gdn_value_major_prenorm_chunk_kernel<Access, 128>),
                prenorm_grid, dim3(128), 0, hs,
                p.query, p.key, p.value, p.alpha, p.beta_raw, p.A_log, p.dt_bias,
                p.output, p.initial_state, p.updated_state,
                p.rows.lengthOwner(), p.rows.requests(), p.rows.rowsPerRequest(), p.heads);
            return hipGetLastError() == hipSuccess;
        }
    }
    const bool small_head_bs128 =
        (p.key_width == 128 && p.value_width == 128 && !p.snapshots &&
         p.rows.rowsPerRequest() <= 2048 && p.rows.requests() * p.heads <= 24);
    const int threads = (p.value_width <= 64 || small_head_bs128) ? 128 : 256;
    const int columns = threads / 4;
    const bool fixed = p.key_width == 128 && p.value_width == 128 && (threads == 256 || small_head_bs128);
    const bool cached = fixed && p.rows.rowsPerRequest() <= 2048;
    const int tail = fixed && !cached ? 5 : 0;
    const int input = cached ? 16 * (2 * p.key_width + columns) : 2 * p.key_width;
    const std::size_t shared = (std::size_t(input) + 16 + ((cached ? 0 : 2) + tail) * threads +
        std::size_t(cached ? 4 : 2) * p.rows.rowsPerRequest()) * sizeof(float);
    const dim3 grid(p.heads, 1 + (p.value_width - 1) / columns, p.rows.requests());
#define PLANAR_LONG_ARGS p.query,p.key,p.value,p.alpha,p.beta_raw,p.A_log,p.dt_bias,p.output,p.initial_state,p.updated_state, \
    p.rows.lengthOwner(),p.snapshots,p.snapshot_stride_floats,p.max_snapshot_rows,p.rows.requests(),p.rows.rowsPerRequest(), \
    p.heads,p.value_width,p.normalize_qk
#define PLANAR_LONG(DK,DV,BLOCK,CACHE,SNAP) \
    if constexpr(Layout==llaminar2::GDNRecurrenceStateLayout::KeyMajorValueContiguous) \
    {hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_chunk_forward_kernel<DK,DV,BLOCK,CACHE,SNAP>), \
        grid,dim3(threads),shared,hs,PLANAR_LONG_ARGS);} \
    else \
    {hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_value_major_chunk_forward_kernel<DK,DV,BLOCK,CACHE,SNAP,Access>), \
        grid,dim3(threads),shared,hs,PLANAR_LONG_ARGS);}
    if(cached&&!p.snapshots){
        if(threads==64){PLANAR_LONG(128,128,64,true,GdnPrefillSnapshots::TerminalOnly);}
        else if(threads==128){PLANAR_LONG(128,128,128,true,GdnPrefillSnapshots::TerminalOnly);}
        else{PLANAR_LONG(128,128,256,true,GdnPrefillSnapshots::TerminalOnly);}
    }
    else if(cached){
        if(threads==64){PLANAR_LONG(128,128,64,true,GdnPrefillSnapshots::BoundedRows);}
        else if(threads==128){PLANAR_LONG(128,128,128,true,GdnPrefillSnapshots::BoundedRows);}
        else{PLANAR_LONG(128,128,256,true,GdnPrefillSnapshots::BoundedRows);}
    }
    else if(fixed){PLANAR_LONG(128,128,256,false,GdnPrefillSnapshots::BoundedRows);}
    else if(p.key_width==64){PLANAR_LONG(64,0,0,false,GdnPrefillSnapshots::BoundedRows);}
    else{PLANAR_LONG(128,0,0,false,GdnPrefillSnapshots::BoundedRows);}
#undef PLANAR_LONG
#undef PLANAR_LONG_ARGS
    return hipGetLastError()==hipSuccess;
}
} // anonymous namespace

namespace llaminar2::gdn
{
/**
 * @brief Submit one complete original planar recurrence in its admitted physical state format.
 * @param p Original planar sources, device prefix authority and immutable state layout.
 * @param stream Exact non-default caller-owned stream through captured retirement.
 * @return Whether cold admission and the selected native enqueue succeed.
 * @details State-format and alignment selection are immutable capture metadata.
 * No device payload is read by the host, and no format conversion is launched.
 */
bool launchROCmPlanarRecurrence(const PlanarRecurrenceInput& p,void* stream)
{
    if(reinterpret_cast<std::uintptr_t>(stream)<=2||!validPlanarRecurrenceStorage(p))return false;
    const auto hs=static_cast<hipStream_t>(stream);
    const auto major=GDNRecurrenceStateLayout::ValueMajorKeyContiguous;
    const bool complete=p.snapshots&&p.max_snapshot_rows>=p.rows.physicalRows();
    if(p.rows.rowsPerRequest()<=8||complete)
    {
        if(p.recurrence_layout==major)
        {
            if(p.key_width==64)return enqueueGdnValueMajorRows<64,GDNRecurrentInputLayout::ExpandedPlanar>(p,0,0,hs);
            return enqueueGdnValueMajorRows<128,GDNRecurrentInputLayout::ExpandedPlanar>(p,0,0,hs);
        }
        return launch_rocm_gdn_recurrent_step("typed-planar-key-major",p.query,p.key,p.value,p.alpha,p.beta_raw,p.A_log,p.dt_bias,
            p.output,p.initial_state,p.updated_state,p.rows.requests(),p.rows.rowsPerRequest(),p.heads,p.key_width,p.value_width,
            p.normalize_qk,p.rows.lengthOwner(),0,p.snapshots,p.snapshot_stride_floats,p.max_snapshot_rows,hs);
    }
    if(p.recurrence_layout==major)
    {
        const auto alignment=reinterpret_cast<std::uintptr_t>(p.initial_state)|reinterpret_cast<std::uintptr_t>(p.updated_state);
        if(alignment%16==0)return enqueueGdnPlanarLong<GDNRecurrenceStateLayout::ValueMajorKeyContiguous,GdnRecurrenceEndpointAccess::VectorAligned>(p,hs);
        return enqueueGdnPlanarLong<GDNRecurrenceStateLayout::ValueMajorKeyContiguous,GdnRecurrenceEndpointAccess::ScalarAligned>(p,hs);
    }
    return enqueueGdnPlanarLong<GDNRecurrenceStateLayout::KeyMajorValueContiguous,GdnRecurrenceEndpointAccess::ScalarAligned>(p,hs);
}
}

namespace
{
/**
 * @brief Enqueue the original compact merged topology over an admitted value-major bank.
 * @param p Original raw source/rows/gates and value-major state/publication authority.
 * @param stream Exact non-default native stream.
 * @return Cold admission/enqueue status, without conversion or scalar replay.
 */
bool enqueueGdnValueMajorMerged(const llaminar2::gdn::MergedRecurrenceInput& p,void* stream)
{
    if(reinterpret_cast<std::uintptr_t>(stream)<=2||!llaminar2::gdn::validMergedRecurrenceStorage(p)||
        p.rows.rowsPerRequest()>16||(p.rows.rowsPerRequest()>1&&!p.snapshots)||
        (p.snapshots&&p.max_snapshot_rows<p.rows.physicalRows()))return false;
    const auto hs=static_cast<hipStream_t>(stream);
    const dim3 grid(p.rows.requests()*p.value_heads,1+(p.value_width-1)/32);
#define MERGED_VALUE_ARGS p.merged,nullptr,nullptr,p.alpha,p.beta_raw,p.A_log,p.dt_bias,p.output,p.initial_state,p.updated_state, \
    p.rows.requests(),p.rows.rowsPerRequest(),p.value_heads,p.value_width,p.use_qk_l2norm,p.rows.lengthOwner(),0, \
    p.snapshots,p.snapshot_stride_floats,p.max_snapshot_rows,p.key_heads,p.global_value_offset
#define MERGED_VALUE_MAJOR(DK,ACCESS) hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_value_major_scalar_kernel<DK, \
    GDNRecurrentInputLayout::MergedPostConvolution,ACCESS>),grid,dim3(512),0,hs,MERGED_VALUE_ARGS)
    if(p.rows.rowsPerRequest()==1)
    {
        const auto alignment=reinterpret_cast<std::uintptr_t>(p.merged)|reinterpret_cast<std::uintptr_t>(p.initial_state)|
            reinterpret_cast<std::uintptr_t>(p.updated_state);
        const auto stride=2*std::size_t(p.key_heads)*p.key_width+std::size_t(p.value_heads)*p.value_width;
        const bool vector_endpoints=alignment%16==0&&(p.rows.requests()==1||stride%4==0);
        if(p.key_width==64)
        {
            if(vector_endpoints){MERGED_VALUE_MAJOR(64,GdnRecurrenceEndpointAccess::VectorAligned);}
            else{MERGED_VALUE_MAJOR(64,GdnRecurrenceEndpointAccess::ScalarAligned);}
        }
        else
        {
            if(vector_endpoints){MERGED_VALUE_MAJOR(128,GdnRecurrenceEndpointAccess::VectorAligned);}
            else{MERGED_VALUE_MAJOR(128,GdnRecurrenceEndpointAccess::ScalarAligned);}
        }
    }
    else
    {
        const int tail=std::max(0,p.key_width/4-22);
        const auto shared=std::size_t(2*p.key_width+4+2*128+tail*128)*sizeof(float);
        if(p.key_width==64)
            hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_value_major_recurrent_step_kernel<64,GDNRecurrentInputLayout::MergedPostConvolution>),grid,dim3(128),shared,hs,MERGED_VALUE_ARGS);
        else
            hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_value_major_recurrent_step_kernel<128,GDNRecurrentInputLayout::MergedPostConvolution>),grid,dim3(128),shared,hs,MERGED_VALUE_ARGS);
    }
#undef MERGED_VALUE_MAJOR
#undef MERGED_VALUE_ARGS
    return hipGetLastError()==hipSuccess;
}
} // anonymous namespace


namespace llaminar2::gdn
{
bool launchROCmScalarPreparedQKConvolution(const ScalarPreparedQKConvolutionInput& p,void* stream)
{
    if(reinterpret_cast<std::uintptr_t>(stream)<=2||!validScalarPreparedQKConvolutionStorage(p))return false;
    const auto& a=p.operands;
    const auto layout=ScalarPreparedQKLayout::fromHeads(a.key_heads,a.value_heads,a.key_width,a.value_width);
    const int channels=static_cast<int>(layout.elements+std::size_t(a.value_heads)*a.value_width);
    const dim3 grid((channels-1)/a.key_width+1);
    const auto hs=reinterpret_cast<hipStream_t>(stream);
#define SCALAR_PREPARED_CONV(DK) hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_scalar_prepared_qk_conv_kernel<DK>), \
    grid,dim3(128),0,hs,a.input,a.weight,a.bias,p.initial_state,a.raw_output,p.updated_state,p.snapshots, \
    a.prepared,a.prepared+layout.plane_elements,1,a.key_heads,a.value_heads,a.value_width,nullptr, \
    p.snapshot_stride_floats,p.max_snapshot_rows,a.normalize_qk)
    if(a.key_width==64){SCALAR_PREPARED_CONV(64);}
    else{SCALAR_PREPARED_CONV(128);}
#undef SCALAR_PREPARED_CONV
    return hipGetLastError()==hipSuccess;
}

bool launchROCmScalarPreparedQKRecurrence(const ScalarPreparedQKRecurrenceInput& inputs,void* stream)
{
    if(reinterpret_cast<std::uintptr_t>(stream)<=2||!validScalarPreparedQKRecurrenceStorage(inputs))return false;
    const auto& p=inputs.original;
    const auto layout=ScalarPreparedQKLayout::fromHeads(p.key_heads,p.value_heads,p.key_width,p.value_width);
    const auto hs=reinterpret_cast<hipStream_t>(stream);
    const dim3 grid(p.value_heads,(p.value_width-1)/32+1);
    // One immutable alignment specialization also accepts float-aligned native
    // test endpoints. Odd snapshot strides remain scalar stores in the kernel.
    const auto alignment=reinterpret_cast<std::uintptr_t>(p.initial_state)|
        reinterpret_cast<std::uintptr_t>(p.updated_state)|reinterpret_cast<std::uintptr_t>(inputs.prepared);
    const bool vector_endpoints=alignment%16==0;
#define SCALAR_PREPARED_REC(DK,ACCESS) hipLaunchKernelGGL(HIP_KERNEL_NAME(rocm_gdn_value_major_scalar_kernel<DK, \
    GDNRecurrentInputLayout::PreparedCompactQK,ACCESS>),grid,dim3(512),0,hs,p.merged,inputs.prepared, \
    inputs.prepared+layout.plane_elements,p.alpha,p.beta_raw,p.A_log,p.dt_bias,p.output,p.initial_state,p.updated_state, \
    1,1,p.value_heads,p.value_width,p.use_qk_l2norm,p.rows.lengthOwner(),0,p.snapshots, \
    p.snapshot_stride_floats,p.max_snapshot_rows,p.key_heads,p.global_value_offset)
    if(p.key_width==64)
    {
        if(vector_endpoints){SCALAR_PREPARED_REC(64,GdnRecurrenceEndpointAccess::VectorAligned);}
        else{SCALAR_PREPARED_REC(64,GdnRecurrenceEndpointAccess::ScalarAligned);}
    }
    else
    {
        if(vector_endpoints){SCALAR_PREPARED_REC(128,GdnRecurrenceEndpointAccess::VectorAligned);}
        else{SCALAR_PREPARED_REC(128,GdnRecurrenceEndpointAccess::ScalarAligned);}
    }
#undef SCALAR_PREPARED_REC
    return hipGetLastError()==hipSuccess;
}
} // namespace llaminar2::gdn

namespace llaminar2::rocm
{
/** @copydoc launchGatedNormSingleQ8 */
bool launchGatedNormSingleQ8(const GatedNormSingleQ8Input& input,int device,void* stream)
{
    if(device<0||reinterpret_cast<std::uintptr_t>(stream)<=2||!input.input||!input.gate||!input.gamma||
       !input.output||!input.quant||!input.scales||
       !gatedNormSingleQ8BatchedGeometry(input.rows,input.columns,input.parameters))
        throw std::invalid_argument("Gated-norm SingleQ8 requires exact stream, owned pointers and aligned128 geometry");
    if(HipDeviceGuard::setDevice(device)!=static_cast<int>(hipSuccess))return false;
    const unsigned total_heads = static_cast<unsigned>(input.rows) * static_cast<unsigned>(input.columns / 128);
    const bool wave64 = llaminar2::rocmHardwareMetadata().at(device).native_wave_width == 64;
    if (wave64 && input.rows >= 16 && input.parameters.norm_dim == 128 &&
        (reinterpret_cast<std::uintptr_t>(input.quant) & 3u) == 0u)
    {
        hipLaunchKernelGGL(rocm_gdn_gated_norm_single_q8_wave64_kernel,
            dim3((total_heads + 3u) / 4u), dim3(256), 0, static_cast<hipStream_t>(stream), input);
    }
    else
    {
        hipLaunchKernelGGL(rocm_gdn_gated_norm_single_q8_kernel,
            dim3(total_heads), dim3(128), 0, static_cast<hipStream_t>(stream), input);
    }
    return hipGetLastError()==hipSuccess;
}
} // namespace llaminar2::rocm

#include "ROCmDenseCompactSnapshots.hip.inc"
