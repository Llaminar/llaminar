/**
 * @file CPUFlashAttentionKernelT.h
 * @brief Flash Attention kernel for CPU, using tiled online softmax.
 *
 * ## What is Flash Attention?
 *
 * Standard attention computes `softmax(Q·K^T / √d) · V` by first materialising
 * the full `seq_len × kv_len` score matrix, running softmax over every row, and
 * then multiplying by V.  For long sequences this score matrix can be enormous
 * (e.g. 4096² × sizeof(float) ≈ 64 MB per head) and thrashes the CPU cache.
 *
 * Flash Attention avoids ever materialising the full score matrix.  Instead it
 * processes K/V in *tiles* of `kv_tile` positions at a time, computing a partial
 * softmax that is corrected "on the fly" as new tiles arrive.  This is called
 * **online softmax** (see Milakov & Gimelshein 2018).  Only a small tile of
 * scores lives in L1/L2 at a time, giving a dramatic cache-locality win.
 *
 * ## Template parameter
 *
 * The kernel is templated on the graph activation precision. The production
 * tensor API currently requires FP32 Q/output rows and consumes native FP32,
 * FP16, BF16, Q8_1, Q16_1, TQ4, and TQ8 KV storage directly. Each storage
 * format has a vectorized inner loop; none requires an FP32 cache shadow.
 *
 * ## How this file is organised
 *
 * 1. `cpu::fa2_policy::selectCPUFA2KVTile()` chooses the KV tile size from
 *    detected private-cache capacity and the exact K/V storage format.
 * 2. `detail::FlashAttentionPrecisionToTensor` – maps `ActivationPrecision`
 *    enum values to concrete tensor classes (FP32Tensor, BF16Tensor, …).
 * 3. `CPUFlashAttentionKernelT<Precision>` – the main kernel class.
 *    - Public API: `compute()`, `compute_batch()`, `compute_decode()`,
 *      `compute_tensor()` – front-end methods matching the `ITensorAttention`
 *      interface.
 *    - Private helpers: SIMD dot-products, quantisation routines, and the
 *      core `compute_flash_fp32()` tiled-softmax implementation.
 *
 * @see ITensorAttention     The polymorphic interface this class implements.
 * @see cpu::fa2_policy::CPUFA2KVTileGeometry Cache and storage launch model.
 */

#pragma once
#include "CPUFP32PagedKVView.h"
#include "CPUFP32PagedKVTable.h"

#include "../../../execution/local_execution/device/DeviceWorkspaceManager.h"
#include "../../../execution/config/RuntimeConfig.h"
#include "../../attention/AttentionWorkspaceContract.h"
#include "../../../tensors/FP16Utils.h"
#include "../../../tensors/SIMDHelpers.h"
#include "../../../tensors/TensorKernels.h"
#include "../../../tensors/Tensors.h"
#include "../../../tensors/TQ8Tensor.h"
#include "../../../tensors/TQ4Tensor.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../utils/Assertions.h"
#include "../../../utils/DebugEnv.h"
#include "../../../utils/KernelProfiler.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../utils/PerfStatsCollector.h"
#include "../primitives/ActivationTraits.h"
#include "../CPUKernelBase.h"
#include "../CPUWorkshareTiming.h"
#include "../turboquant/TurboQuantRotation.h"
#include "../turboquant/TurboQuantContext.h"
#include "CPUFlashAttentionLaunchPolicy.h"
#include "TQFusedAttentionPrimitives.h"
#include "CPUAttentionKeyQ8Dot.h"
#include "CPUQ8AttentionValue.h"
#include "CPUAttentionInvocationAdmission.h"
#include "CPUQ16AttentionMath.h"
#include "../primitives/VectorPrimitives.h"
#if LLAMINAR_COMPILED_WITH_NEON
#include "NEONAttentionMath.h"
#include "../primitives/NEONSoftmaxPrimitives.h"
#endif
#include "../../../tensors/AttentionKeyQ8Tensor.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__AVX2__)
#include "../simd/AVX2Helpers.h"
#endif

// Forward declarations for friend access from parity tests
class AVX2Q16DotParityTest;
class CPUNative16TileArithmeticTest;

namespace llaminar2
{
    namespace detail
    {
        /** @brief Hint a checked original attention row into the native L1 cache.
         * @param row Address inside the already admitted cache span.
         * @details This is only a locality hint: it transfers no ownership and
         * cannot replace cache publication or extend an original borrow's lease.
         */
        inline void prefetchCPUAttentionL1(const void *row) noexcept
        { __builtin_prefetch(row, 0, 3); }

        /**
         * @brief Select one authenticated K/V tile from exact storage geometry.
         *
         * The caller supplies original K/V storage widths. X86 consumes its
         * private-cache observations; the native ARM canonical-span policy
         * deliberately reads no x86 cache detector or guessed private capacity.
         * FP32, FP16, Q16, Q8 and TurboQuant therefore retain their exact storage
         * identities without changing arithmetic. Debug tournament controls are
         * exact: an uncompiled positive override is a fatal configuration error
         * rather than being rounded to a different experiment.
         *
         * @param storage_pair Exact native K/V codecs executed by this path.
         * @param head_dim Logical elements in one attention head.
         * @param kv_len Number of addressable K/V rows.
         * @param key_head_row_bytes Stored bytes read for one K head row.
         * @param value_head_row_bytes Stored bytes read for one V head row.
         * @param explicit_tile Stable per-kernel tournament override, or zero.
         * @return A compiled tile in `cpu::fa2_policy::kCompiledKVTiles`.
         */
        [[nodiscard]] inline int selectCPUFlashKVTile(
            cpu::fa2_policy::CPUFA2KVStoragePair storage_pair,
            int head_dim,
            int kv_len,
            std::size_t key_head_row_bytes,
            std::size_t value_head_row_bytes,
            int explicit_tile)
        {
            const auto codegen_isa = cpu::fa2_policy::compiledCPUFA2CodegenISA();
            const auto vector_isa = cpu::fa2_policy::cpuFA2VectorISAFor(activeISALevel());
            const auto observed_cache = cpu::fa2_policy::observedCPUFA2PolicyCache();
            const int tile = cpu::fa2_policy::selectCPUFA2KVTile(
                {
                    .storage_pair = storage_pair,
                    .vector_isa = vector_isa,
                    .codegen_isa = codegen_isa,
                    .head_dim = head_dim,
                    .kv_rows = kv_len,
                    .key_head_row_bytes = key_head_row_bytes,
                    .value_head_row_bytes = value_head_row_bytes,
                    .cache = observed_cache,
                },
                explicit_tile);
            if (tile == 0)
            {
                LLAMINAR_UNREACHABLE(
                    "invalid CPU FA2 K/V tile request: override="
                    << explicit_tile << " storage="
                    << cpu::fa2_policy::cpuFA2KVStoragePairName(storage_pair)
                    << " isa="
                    << cpu::fa2_policy::cpuFA2VectorISAName(vector_isa)
                    << " codegen="
                    << cpu::fa2_policy::cpuFA2CodegenISAName(
                           cpu::fa2_policy::compiledCPUFA2CodegenISA())
                    << " head_dim=" << head_dim
                    << " kv_len=" << kv_len << " K-row-bytes="
                    << key_head_row_bytes << " V-row-bytes="
                    << value_head_row_bytes);
            }
            return tile;
        }

        /// Maximum KV tile size across all flash attention policies.
        /// Used to size stack-allocated score buffers instead of heap vectors.
        static constexpr int kMaxKVTile = cpu::fa2_policy::kMaximumKVTile;

        /// Maximum I16 row stride for quantized Q buffers.
        /// Covers head_dim up to 256 with 32-element alignment: ((256+31)/32)*32 = 256.
        static constexpr int kMaxI16RowStride = Q16KVBlockLayout::kMaxAttentionHeadDimension;

        /**
         * @brief Authenticated logical-row addressing for one Q16 K/V tensor.
         *
         * Q16 cache tensors have two supported physical layouts. Position-major
         * tensors store every KV head in one physical row, while head-major
         * tensors store one `[head][physical-row]` pair per tensor row. The
         * attention arithmetic must always consume oldest-to-newest logical
         * rows, regardless of both that layout choice and the ring origin.
         *
         * Centralising the formula here is intentional: score, value, prefetch,
         * prefill, and decode loops must not reconstruct subtly different byte
         * offsets. Callers validate the instance once, then use `blockIndex()`
         * for every raw block access.
         */
        struct Q16KVLogicalLayout
        {
            std::size_t blocks_per_tensor_row = 0;
            std::size_t blocks_per_head = 0;
            std::size_t physical_rows_per_head = 0;
            int kv_heads = 0;
            bool head_major = false;
            attention::AttentionKVLogicalView logical_view{};

            /**
             * @brief Validate layout and ring geometry against a tensor pair.
             * @param tensor_rows Number of physical rows in either Q16 tensor.
             * @param logical_rows Number of oldest-to-newest rows to consume.
             * @return True only when every translated block lies in the tensor.
             * @details Covers blockIndex()'s whole envelope: a position-major
             * row holds every K/V head's blocks (kv_heads x blocks_per_head),
             * a head-major row is exactly one head's blocks, and the rows
             * reachable through the logical view exist.
             */
            [[nodiscard]] constexpr bool valid(
                std::size_t tensor_rows,
                int logical_rows) const noexcept
            {
                if (blocks_per_tensor_row == 0 || blocks_per_head == 0 ||
                    physical_rows_per_head == 0 || kv_heads <= 0 ||
                    !logical_view.validFor(logical_rows))
                {
                    return false;
                }
                const bool row_holds_heads = head_major
                    ? blocks_per_tensor_row == blocks_per_head
                    : blocks_per_head <= blocks_per_tensor_row / static_cast<std::size_t>(kv_heads);
                if (!row_holds_heads)
                    return false;

                const std::size_t expected_rows = head_major
                                                      ? physical_rows_per_head *
                                                            static_cast<std::size_t>(kv_heads)
                                                      : physical_rows_per_head;
                if (expected_rows != tensor_rows)
                    return false;

                if (logical_view.isContiguous())
                {
                    return static_cast<std::size_t>(logical_rows) <=
                           physical_rows_per_head;
                }
                return static_cast<std::size_t>(
                           logical_view.physical_row_capacity) <=
                       physical_rows_per_head;
            }

            /**
             * @brief Map one logical KV element block into the raw Q16 array.
             * @param logical_row Oldest-to-newest cache row.
             * @param kv_head KV head stored in that row.
             * @param head_block Block offset within the selected head.
             * @return Flat Q16 block index in the backing tensor.
             */
            [[nodiscard]] constexpr std::size_t blockIndex(
                int logical_row,
                int kv_head,
                std::size_t head_block) const noexcept
            {
                const std::size_t physical_row = static_cast<std::size_t>(
                    logical_view.physicalRow(logical_row));
                if (head_major)
                {
                    const std::size_t tensor_row =
                        static_cast<std::size_t>(kv_head) *
                            physical_rows_per_head +
                        physical_row;
                    return tensor_row * blocks_per_head + head_block;
                }
                return physical_row * blocks_per_tensor_row +
                       static_cast<std::size_t>(kv_head) * blocks_per_head +
                       head_block;
            }
        };

        /**
         * @brief Compile-time map from ActivationPrecision → concrete tensor type.
         *
         * The flash attention kernel needs to know which tensor class
         * corresponds to each precision enum value so it can declare typed
         * aliases.  Each specialisation below simply defines a `Type` member.
         *
         * Example:
         * @code
         * using TensorT = FlashAttentionPrecisionToTensor<ActivationPrecision::FP32>::Type;
         * // TensorT == FP32Tensor
         * @endcode
         */
        template <ActivationPrecision P>
        struct FlashAttentionPrecisionToTensor;

        template <>
        struct FlashAttentionPrecisionToTensor<ActivationPrecision::FP32>
        {
            using Type = FP32Tensor;
        };

        template <>
        struct FlashAttentionPrecisionToTensor<ActivationPrecision::BF16>
        {
            using Type = BF16Tensor;
        };

        template <>
        struct FlashAttentionPrecisionToTensor<ActivationPrecision::FP16>
        {
            using Type = FP16Tensor;
        };
    }

    /**
     * @brief CPU Flash Attention kernel with tiled online softmax.
     *
     * This class implements the `ITensorAttention` interface using an
     * *online-softmax flash-attention* algorithm on the CPU.  It is the
     * primary attention kernel used during CPU inference in Llaminar V2.
     *
     * ## How online softmax works (simplified)
     *
     * Traditional softmax requires two passes over the score vector:
     *   1. Find the maximum (for numerical stability).
     *   2. Compute `exp(s - max)` and sum, then normalise.
     *
     * Online softmax fuses both passes into a single streaming pass by
     * maintaining a *running maximum* (`running_m`) and a *running
     * denominator* (`running_l`).  When a new tile of KV positions arrives
     * with a new local maximum, the previously accumulated output and
     * denominator are *rescaled* by `exp(old_max − new_max)` before the new
     * tile's contributions are added.  At the end, the accumulated output is
     * divided by `running_l` to produce the final normalised result.
     *
     * ## Precision handling
     *
     * When `Precision == FP32`, all work is done directly in this kernel.
     * Non-FP32 precisions are not supported and will return false.
     * Precision dispatch is resolved entirely at compile time via `if constexpr`.
     *
     * ## Thread safety
     *
     * All parallel work is wrapped in `OMP_WORKSHARE_REGION()` so the kernel
     * can participate in an outer parallel region without redundant thread
     * fork/join overhead (see copilot-instructions.md § OpenMP).
     *
     * ## Numerical call shape
     *
     * The CPU kernel TUs use the compiler's default floating-point
     * contraction, so a scalar tail such as `w0*a + w1*b + ...` or
     * `sum += q*k` is fused according to the code around it after inlining.
     * Result bytes therefore depend on which helpers are separate
     * functions. Every helper marked `[[gnu::noinline]]` here (the native
     * 16-bit dispatchers, the FP16 scalar conversion and the FP32/Q16/VNNI
     * ISA leaves their dispatchers call) is a numerical authority that was
     * out of line at 781449d14. Keeping it out of line keeps one compiled
     * body for every caller and keeps result bytes independent of
     * unrelated inlining-budget changes. Do not remove these attributes;
     * the frozen-byte comparison and the tile/worker-invariance preflight
     * tests depend on them.
     *
     * @tparam Precision  The activation storage format.  Currently FP32 is
     *                    fully optimised; non-FP32 precisions are unsupported.
     *
     * @see cpu::fa2_policy::selectCPUFA2KVTile Tile-size selection logic.
     */
    template <ActivationPrecision Precision>
    class CPUFlashAttentionKernelT : public ITensorAttention,
                                     public CPUKernelBase
    {
    private:
        /**
         * @brief Physical query-row layout consumed by the direct Q16 kernel.
         *
         * Ordinary prefill stores Q as `[row][head][dim]`. Hybrid Q16 RoPE
         * deliberately leaves compact verifier queries as `[head][row][dim]`
         * so serial decode can consume one contiguous head. Teaching the
         * grouped kernel both layouts keeps that producer contract intact and
         * avoids a heap-backed transpose in the verifier hot path.
         */
        enum class Q16QueryLayout : std::uint8_t
        {
            RowMajor,
            HeadMajor,
        };

    public:
        /** @brief The concrete tensor class for this precision (e.g. FP32Tensor). */
        using TensorT = typename detail::FlashAttentionPrecisionToTensor<Precision>::Type;
        /** @brief The scalar element type for this precision (e.g. float). */
        using ElementType = typename primitives::ActivationTraits<TensorT>::ElementType;

        /**
         * @brief Construct a kernel with launch policy snapshotted from config.
         *
         * The debug override is read once here, never from a compute call. This
         * keeps launch behavior stable for the lifetime of a captured or
         * prepared kernel and prevents mutable process state from changing a
         * live request's cache-access pattern.
         */
        CPUFlashAttentionKernelT()
        {
            const int configured_tile = debugEnv().attention.flash_kv_tile;
            configureLaunchPolicy({
                .explicit_kv_tile = configured_tile > 0 ? configured_tile : 0,
            });
        }
        ~CPUFlashAttentionKernelT() override = default;

        /**
         * @brief Install an authenticated launch policy before execution.
         *
         * Performance tournaments use this typed setter between synchronous
         * CPU launches. Production graph/stage setup calls it, if needed,
         * before exposing the kernel to execution. Invalid candidates fail
         * immediately instead of being rounded or deferred to a hot call.
         *
         * @param policy Complete per-instance CPU FA2 launch policy.
         */
        void configureLaunchPolicy(
            const cpu::fa2_policy::CPUFA2KernelLaunchPolicy &policy)
        {
            if (!policy.valid())
            {
                LLAMINAR_UNREACHABLE(
                    "invalid CPU FA2 per-kernel K/V tile override: "
                    << policy.explicit_kv_tile);
            }
            launch_policy_ = policy;
        }

        /**
         * @brief Declare persistent summaries for the largest grouped CPU row set.
         *
         * `m` is the compact query-row envelope supplied by the attention
         * stage, `n` is local query heads, and `k` is head dimension. The split
         * count is deliberately derived from heads and physical workers rather
         * than M, matching the batch-invariant production launch policy.
         *
         * @param m Maximum compact query rows sharing this graph family.
         * @param n Maximum local query heads.
         * @param k Maximum head dimension.
         * @return Required named CPU workspace buffers.
         */
        WorkspaceRequirements getWorkspaceRequirements(
            int m,
            int n = 0,
            int k = 0) const override
        {
            return attention_workspace::cpuParallelRequirements({
                .compact_query_rows = std::max(1, m),
                .local_query_heads = std::max(1, n),
                .head_dim = std::max(1, k),
                .worker_count = std::max(1, omp_get_max_threads()),
            });
        }

        /**
         * @brief Bind setup-owned CPU attention summaries before execution.
         *
         * Binding caches both addresses and capacities. Hot attention calls do
         * not perform map lookups, allocation, growth, or ownership changes.
         * A context-parallel call with an absent or undersized binding fails
         * instead of entering an internal-allocation path.
         *
         * @param workspace Manager whose named buffers are already allocated.
         */
        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            CPUKernelBase::bindWorkspace(workspace);
            partial_output_ = workspace
                                  ? static_cast<float *>(workspace->getBuffer(
                                        attention_workspace::kPartialOutput))
                                  : nullptr;
            partial_m_ = workspace
                             ? static_cast<float *>(workspace->getBuffer(
                                   attention_workspace::kPartialM))
                             : nullptr;
            partial_l_ = workspace
                             ? static_cast<float *>(workspace->getBuffer(
                                   attention_workspace::kPartialL))
                             : nullptr;
            partial_output_capacity_ = workspace
                                           ? workspace->getBufferSize(
                                                 attention_workspace::kPartialOutput) /
                                                 sizeof(float)
                                           : 0;
            partial_m_capacity_ = workspace
                                      ? workspace->getBufferSize(
                                            attention_workspace::kPartialM) /
                                            sizeof(float)
                                      : 0;
            partial_l_capacity_ = workspace
                                      ? workspace->getBufferSize(
                                            attention_workspace::kPartialL) /
                                            sizeof(float)
                                      : 0;
            canonical_scores_ = workspace ? static_cast<float *>(workspace->getBuffer(
                attention_workspace::kCPUCanonicalScores)) : nullptr;
            canonical_score_capacity_ = canonical_scores_ ? workspace->getBufferSize(
                attention_workspace::kCPUCanonicalScores) / sizeof(float) : 0;
        }

        /**
         * @brief Reports whether this kernel can run on a given device.
         *
         * Flash attention is a CPU-only kernel, so it only supports device -1
         * (the host / CPU device sentinel).
         *
         * @param device_idx  Device index to check (-1 = CPU).
         * @return true if `device_idx == -1`, false otherwise.
         */
        bool supports_device(int device_idx) const override
        {
            return device_idx == -1;
        }

        /**
         * @brief Compute attention for a single-batch, equal-length Q/KV input.
         *
         * This is the simplest entry point: `seq_len == kv_len`, batch size 1.
         * Raw float pointers are expected in row-major layout:
         *   - Q, K, V: `[seq_len, n_heads/n_kv_heads * head_dim]`
         *   - output:   `[seq_len, n_heads * head_dim]`
         *
         * If the precision is not FP32, the call returns false.
         *
         * @param Q               Query matrix, shape [seq_len, n_heads * head_dim].
         * @param K               Key matrix,   shape [seq_len, n_kv_heads * head_dim].
         * @param V               Value matrix, shape [seq_len, n_kv_heads * head_dim].
         * @param output          Output buffer, same shape as Q.
         * @param seq_len         Number of query (and key/value) positions.
         * @param n_heads         Number of query attention heads.
         * @param n_kv_heads      Number of key/value heads (≤ n_heads; GQA when < n_heads).
         * @param head_dim        Dimension per head (e.g. 64 or 128).
         * @param causal          If true, positions can only attend to earlier positions.
         * @param window_size     Sliding-window size (-1 = unlimited).
         * @param workspace_scores  (unused) Pre-allocated score workspace.
         * @param workspace_buffer  (unused) Pre-allocated scratch buffer.
         * @param workspace_context (unused) Pre-allocated context buffer.
         * @param workspace_mask  Optional additive mask [seq_len, kv_len].
         * @param use_bf16        (unused) BF16 hint – precision is selected at compile time.
         * @param mpi_ctx         (unused) MPI context.
         * @param device_idx      (unused) Device index.
         * @return true on success, false on failure.
         */
        bool compute(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal = false,
            int window_size = -1,
            TensorBase *workspace_scores = nullptr,
            TensorBase *workspace_buffer = nullptr,
            TensorBase *workspace_context = nullptr,
            TensorBase *workspace_mask = nullptr,
            bool use_bf16 = false,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            (void)workspace_scores;
            (void)workspace_buffer;
            (void)workspace_context;
            (void)use_bf16;
            (void)mpi_ctx;
            (void)device_idx;

            if constexpr (!std::is_same_v<ElementType, float>)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] compute() not supported for non-FP32 precision");
                return false;
            }

            const float *mask = workspace_mask ? workspace_mask->data() : nullptr;
            return compute_flash_fp32(Q, K, V, output,
                                      seq_len, seq_len,
                                      n_heads, n_kv_heads, head_dim,
                                      causal, window_size, 0,
                                      mask);
        }

        /**
         * @brief Compute attention for multiple independent sequences (batch > 1).
         *
         * Each batch element is processed sequentially by calling
         * `compute_flash_fp32()` with the appropriate pointer offsets.
         * Parallelism happens *within* each batch element (over heads).
         *
         * @param Q           Query tensor, shape   [batch, seq_len, n_heads * head_dim].
         * @param K           Key tensor,   shape   [batch, seq_len, n_kv_heads * head_dim].
         * @param V           Value tensor, shape   [batch, seq_len, n_kv_heads * head_dim].
         * @param output      Output tensor, shape  [batch, seq_len, n_heads * head_dim].
         * @param batch_size  Number of independent sequences.
         * @param seq_len     Positions per sequence (same for Q and KV here).
         * @param n_heads     Number of query heads.
         * @param n_kv_heads  Number of key/value heads.
         * @param head_dim    Dimension per head.
         * @param causal      Apply causal masking.
         * @param window_size Sliding-window size (-1 = unlimited).
         * @return true on success, false if any batch element fails.
         */
        bool compute_batch(
            const float *Q, const float *K, const float *V, float *output,
            int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal = false,
            int window_size = -1,
            TensorBase *workspace_scores = nullptr,
            TensorBase *workspace_buffer = nullptr,
            TensorBase *workspace_context = nullptr,
            TensorBase *workspace_mask = nullptr,
            bool use_bf16 = false,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int head_start = 0,
            int gqa_n_rep = 0)
        {
            (void)workspace_buffer;
            (void)workspace_context;

            if constexpr (!std::is_same_v<ElementType, float>)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] compute_batch() not supported for non-FP32 precision");
                return false;
            }

            // Admit the complete batch banks before the first slice runs: every
            // slice inside its bank, and the whole output disjoint from all inputs.
            const std::int64_t batch_rows = std::int64_t(batch_size) * seq_len;
            if (batch_size <= 0 || batch_rows > std::numeric_limits<int>::max() ||
                !admitInvocation(declaredRequest(Q, K, V, output, int(batch_rows), int(batch_rows), n_heads,
                    n_kv_heads, head_dim, head_start, gqa_n_rep, sizeof(float))))
                return false;

            const size_t q_stride = static_cast<size_t>(seq_len) * static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
            const size_t kv_stride = static_cast<size_t>(seq_len) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
            const float *mask = workspace_mask ? workspace_mask->data() : nullptr;

            for (int b = 0; b < batch_size; ++b)
            {
                const float *Q_b = Q + static_cast<size_t>(b) * q_stride;
                const float *K_b = K + static_cast<size_t>(b) * kv_stride;
                const float *V_b = V + static_cast<size_t>(b) * kv_stride;
                float *O_b = output + static_cast<size_t>(b) * q_stride;
                if (!compute_flash_fp32(Q_b, K_b, V_b, O_b,
                                        seq_len, seq_len,
                                        n_heads, n_kv_heads, head_dim,
                                        causal, window_size, 0,
                                        mask,
                                        head_start, gqa_n_rep))
                {
                    return false;
                }
            }
            return true;
        }

        /**
         * @brief Compute attention for autoregressive decode (seq_len ≠ kv_len).
         *
         * During decode, typically `seq_len == 1` (the single new token) while
         * `kv_len` is the accumulated context length from the KV cache.  The
         * `position_offset` parameter tells the causal-mask logic what absolute
         * position the first query token sits at (so the mask is
         * `q_abs = position_offset + q_pos`).
         *
         * @param Q               Query, shape [seq_len, n_heads * head_dim].
         * @param K               Keys from KV cache, shape [kv_len, n_kv_heads * head_dim].
         * @param V               Values from KV cache, shape [kv_len, n_kv_heads * head_dim].
         * @param output          Output, shape [seq_len, n_heads * head_dim].
         * @param seq_len         Number of query positions (usually 1 in decode).
         * @param kv_len          Number of cached key/value positions.
         * @param n_heads         Number of query heads.
         * @param n_kv_heads      Number of KV heads.
         * @param head_dim        Dimension per head.
         * @param causal          Apply causal masking (default true for decode).
         * @param position_offset Absolute position of the first query token.
         * @return true on success.
         */
        bool compute_decode(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
            bool causal = true,
            int position_offset = 0)
        {
            if constexpr (!std::is_same_v<ElementType, float>)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] compute_decode() not supported for non-FP32 precision");
                return false;
            }

            return compute_flash_fp32(Q, K, V, output,
                                      seq_len, kv_len,
                                      n_heads, n_kv_heads, head_dim,
                                      causal, -1, position_offset,
                                      nullptr);
        }

        /**
         * @brief High-level tensor-based entry point used by compute stages.
         *
         * This method accepts polymorphic `ITensor` pointers (the common
         * interface used by `DeviceGraphExecutor` and the compute-stage
         * framework) and routes to the appropriate raw-pointer method.
         *
         * ### Native execution contract
         *
         * Q and output are FP32 activation rows. K/V may remain in any native
         * cache format implemented above; the dispatch enters that format's
         * direct SIMD implementation and returns false for an invalid pairing
         * rather than converting it behind the caller's back. Both declared
         * physical axes reduce the same fixed 256-row summaries in ascending
         * order, making physical scheduling byte-invariant.
         *
         * @param Q                 Query tensor.
         * @param K                 Key tensor.
         * @param V                 Value tensor.
         * @param output            Output tensor (written in-place).
         * @param batch_size        Batch dimension.
         * @param seq_len           Query sequence length.
         * @param kv_len            Key/Value sequence length.
         * @param n_heads           Total number of query heads.
         * @param n_kv_heads        Total number of KV heads.
         * @param head_dim          Dimension per head.
         * @param causal            Apply causal masking.
         * @param window_size       Sliding-window size (-1 = unlimited).
         * @param workspace_scores  Optional pre-allocated score workspace.
         * @param workspace_mask    Optional additive mask tensor.
         * @param mpi_ctx           MPI context (unused on this path).
         * @param device_idx        Device index (unused, CPU only).
         * @param head_start        First head index when sharded (0 = unsharded).
         * @param local_n_heads     Local query heads (-1 = all).
         * @param local_n_kv_heads  Local KV heads (-1 = all).
         * @param execution_policy  Typed physical scheduling policy. Query-row
         *        and K/V-context modes are both native implementations.
         * @return true on success.
         */
        bool compute_tensor(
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
            bool causal = false,
            int window_size = -1,
            ITensor *workspace_scores = nullptr,
            ITensor *workspace_mask = nullptr,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int head_start = 0,
            int local_n_heads = -1,
            int local_n_kv_heads = -1,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView &kv_logical_view = {}) override
        {
            if constexpr (!std::is_same_v<ElementType, float>)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] compute_tensor() not supported for non-FP32 precision");
                return false;
            }

            if (Q->native_type() != TensorType::FP32 ||
                output->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] compute_tensor() requires FP32 Q and output tensors");
                return false;
            }

            const cpu::fa2_policy::CPUFA2ParallelPlan invocation_plan =
                cpu::fa2_policy::selectCPUFA2ParallelPlan({
                    .batch_size = batch_size,
                    .query_rows = seq_len,
                    .local_query_heads = n_heads,
                    .kv_rows = kv_len,
                    .physical_workers = std::max(1, omp_get_max_threads()),
                    .requested_axis =
                        execution_policy.prefill_parallel_axis,
                });
            if (!invocation_plan.valid)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid declared CPU FA2 geometry");
                return false;
            }
            if (!kv_logical_view.validFor(kv_len))
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid logical KV view: origin="
                          << kv_logical_view.logical_row_origin
                          << " capacity="
                          << kv_logical_view.physical_row_capacity
                          << " logical_rows=" << kv_len);
                return false;
            }

            const auto *Q_base = dynamic_cast<const TensorBase *>(Q);
            const auto *K_base = dynamic_cast<const TensorBase *>(K);
            const auto *V_base = dynamic_cast<const TensorBase *>(V);
            auto *O_base = dynamic_cast<TensorBase *>(output);
            auto *scores_base = dynamic_cast<TensorBase *>(workspace_scores);
            auto *mask_base = dynamic_cast<TensorBase *>(workspace_mask);

            if (!Q_base || !K_base || !V_base || !O_base)
            {
                return false;
            }

            // ---------------------------------------------------------------
            // FP16/BF16 native K/V path: convert in-register for every query
            // count, without allocating or materializing an FP32 shadow cache.
            // ---------------------------------------------------------------
            if (batch_size == 1 &&
                K->native_type() == V->native_type() &&
                (K->native_type() == TensorType::FP16 ||
                 K->native_type() == TensorType::BF16))
            {
                const float *Q_ptr = Q_base->fp32_data();
                float *O_ptr = O_base->mutable_data();
                if (!Q_ptr || !O_ptr)
                    return false;

                const int base_position_offset = (kv_len > seq_len)
                                                     ? (kv_len - seq_len)
                                                     : 0;
                const auto launch = [&]<Native16BitKVFormat Format,
                                        typename Tensor>(
                                        const Tensor *key_tensor,
                                        const Tensor *value_tensor)
                {
                    if (!key_tensor || !value_tensor)
                        return false;
                    if (!admitTensorExtents(Q, K, V, output, Q_ptr, key_tensor->typed_data(),
                            value_tensor->typed_data(), O_ptr, seq_len,
                            physicalKVRows(kv_logical_view, kv_len), n_heads, n_kv_heads, head_dim,
                            head_start, gqa_n_rep, sizeof(std::uint16_t)))
                        return false;
                    return compute_native16kv<Format>(
                        Q_ptr,
                        key_tensor->typed_data(),
                        value_tensor->typed_data(),
                        O_ptr,
                        seq_len,
                        kv_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        causal,
                        window_size,
                        base_position_offset,
                        head_start,
                        gqa_n_rep,
                        execution_policy,
                        kv_logical_view);
                };

                if (K->native_type() == TensorType::FP16)
                {
                    return launch.template operator()<
                        Native16BitKVFormat::FP16>(
                        dynamic_cast<const FP16Tensor *>(K),
                        dynamic_cast<const FP16Tensor *>(V));
                }
                return launch.template operator()<
                    Native16BitKVFormat::BF16>(
                    dynamic_cast<const BF16Tensor *>(K),
                    dynamic_cast<const BF16Tensor *>(V));
            }

            // ---------------------------------------------------------------
            // Native Q16_1 VNNI attention for decode, grouped verification,
            // and prefill. One implementation owns every M so all regimes use
            // identical canonical summaries and bounded wave workspace.
            // ---------------------------------------------------------------
#if (defined(__AVX512F__) && defined(__AVX512VNNI__)) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
            if (K->native_type() == TensorType::Q16_1 &&
                V->native_type() == TensorType::Q16_1 &&
                batch_size == 1)
            {
                const auto *K_q16 = dynamic_cast<const Q16_1Tensor *>(K);
                const auto *V_q16 = dynamic_cast<const Q16_1Tensor *>(V);
                if (K_q16 && V_q16)
                {
                    const float *Q_ptr = Q_base->fp32_data();
                    float *O_ptr = O_base->mutable_data();
                    if (Q_ptr && O_ptr)
                    {
                        const int position_offset = (kv_len > seq_len)
                                                        ? (kv_len - seq_len)
                                                        : 0;
                        return compute_prefill_q16kv(
                            Q_ptr,
                            K_q16,
                            V_q16,
                            O_ptr,
                            seq_len,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            causal,
                            window_size,
                            position_offset,
                            head_start,
                            gqa_n_rep,
                            execution_policy,
                            kv_logical_view,
                            Q16QueryLayout::RowMajor,
                            ActualQueryBanks{fp32BankBytes(Q), output->size_bytes()});
                    }
                }
            }
#endif

            // ---------------------------------------------------------------
            // TurboQuant TQ4/TQ8 native paths: zero shadow buffers for decode,
            // grouped verification, and prefill. Q is rotated once per logical
            // output row, then each K/V row costs O(D). Both symmetric cache
            // modes and the production TQ8-K/TQ4-V asymmetric mode enter this
            // same scheduler and therefore share one arithmetic contract.
            // ---------------------------------------------------------------
#if defined(__AVX512F__) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
            if ((K->native_type() == TensorType::TQ4 ||
                 K->native_type() == TensorType::TQ8) &&
                (V->native_type() == TensorType::TQ4 ||
                 V->native_type() == TensorType::TQ8) &&
                batch_size == 1)
            {
                const float *Q_ptr = Q_base->fp32_data();
                float *O_ptr = O_base->mutable_data();
                if (!Q_ptr || !O_ptr)
                    return false;

                const int base_position_offset = (kv_len > seq_len)
                                                     ? (kv_len - seq_len)
                                                     : 0;
                const auto launch = [&]<typename KeyTensor,
                                        typename ValueTensor>(
                                        const KeyTensor *key_tensor,
                                        const ValueTensor *value_tensor)
                {
                    if (!key_tensor || !value_tensor ||
                        !key_tensor->turboquant_context() ||
                        !value_tensor->turboquant_context())
                        return false;
                    return compute_tqkv(
                        Q_ptr,
                        key_tensor,
                        value_tensor,
                        O_ptr,
                        seq_len,
                        kv_len,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        causal,
                        window_size,
                        base_position_offset,
                        head_start,
                        gqa_n_rep,
                        execution_policy,
                        kv_logical_view);
                };

                const auto launch_for_key = [&]<typename KeyTensor>(
                                                const KeyTensor *key_tensor)
                {
                    if (V->native_type() == TensorType::TQ4)
                    {
                        return launch(
                            key_tensor,
                            dynamic_cast<const TQ4Tensor *>(V));
                    }
                    return launch(
                        key_tensor,
                        dynamic_cast<const TQ8Tensor *>(V));
                };

                if (K->native_type() == TensorType::TQ4)
                {
                    return launch_for_key(
                        dynamic_cast<const TQ4Tensor *>(K));
                }
                return launch_for_key(
                    dynamic_cast<const TQ8Tensor *>(K));
            }
#endif

            // ---------------------------------------------------------------
            // AQ8 request-relative keys use the same fixed-order FA2 scheduler.
            // Q8_1 native K/V path: inline int8-to-float dequantization for
            // decode, grouped verification, and prefill. No FP32 shadow cache
            // is materialized for any query-row count.
            // ---------------------------------------------------------------
#if defined(__AVX512F__) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
            if (K->native_type() == TensorType::AQ8 && batch_size == 1)
                return compute_aq8kv(Q_base->fp32_data(), dynamic_cast<const AttentionKeyQ8Tensor *>(K),
                    V, O_base->mutable_data(), seq_len, kv_len, n_heads, n_kv_heads, head_dim,
                    causal, window_size, std::max(0, kv_len - seq_len), head_start, gqa_n_rep,
                    execution_policy, kv_logical_view);
#endif // AQ8 has a genuine native decoder/dot/value program on ARM and x86.
#if defined(__AVX512F__) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
            if (K->native_type() == TensorType::Q8_1 &&
                V->native_type() == TensorType::Q8_1 &&
                batch_size == 1)
            {
                const auto *K_q8 = dynamic_cast<const Q8_1Tensor *>(K);
                const auto *V_q8 = dynamic_cast<const Q8_1Tensor *>(V);
                if (K_q8 && V_q8)
                {
                    const float *Q_ptr = Q_base->fp32_data();
                    float *O_ptr = O_base->mutable_data();
                    if (Q_ptr && O_ptr)
                    {
                        const int position_offset = (kv_len > seq_len)
                                                        ? (kv_len - seq_len)
                                                        : 0;
                        return compute_q8kv(
                            Q_ptr,
                            K_q8,
                            V_q8,
                            O_ptr,
                            seq_len,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            causal,
                            window_size,
                            position_offset,
                            head_start,
                            gqa_n_rep,
                            execution_policy,
                            kv_logical_view);
                    }
                }
            }
#endif

            if (K->native_type() != TensorType::FP32 ||
                V->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] No direct CPU attention implementation for K="
                          << static_cast<int>(K->native_type())
                          << " V=" << static_cast<int>(V->native_type()));
                return false;
            }
            if (batch_size > 1 && !kv_logical_view.isContiguous())
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Request-batched ring views require per-request descriptors");
                return false;
            }

            const float *Q_ptr = Q_base->data();
            const float *K_ptr = K_base->data();
            const float *V_ptr = V_base->data();
            float *O_ptr = O_base->mutable_data();

            if (!Q_ptr || !K_ptr || !V_ptr || !O_ptr)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] compute_tensor() null data pointer");
                return false;
            }
            // Batched requests are stacked rows of the same geometry.
            const std::int64_t batch_rows = std::int64_t(batch_size) * seq_len;
            if (batch_size <= 0 || batch_rows > std::numeric_limits<int>::max())
                return false;
            if (!admitTensorExtents(Q, K, V, output, Q_ptr, K_ptr, V_ptr, O_ptr,
                    int(batch_rows),
                    batch_size > 1 ? int(batch_rows) : physicalKVRows(kv_logical_view, kv_len),
                    n_heads, n_kv_heads, head_dim, head_start, gqa_n_rep, sizeof(float)))
                return false;

            if (batch_size > 1)
            {
                return compute_batch(Q_ptr, K_ptr, V_ptr, O_ptr,
                                     batch_size, seq_len, n_heads, n_kv_heads, head_dim,
                                     causal, window_size,
                                     scores_base, nullptr, nullptr, mask_base,
                                     false, mpi_ctx, device_idx,
                                     head_start, gqa_n_rep);
            }

            if (kv_len != seq_len)
            {
                const int position_offset = (kv_len > seq_len) ? (kv_len - seq_len) : 0;
                const float *mask = mask_base ? mask_base->data() : nullptr;
                return compute_flash_fp32(Q_ptr, K_ptr, V_ptr, O_ptr,
                                          seq_len, kv_len, n_heads, n_kv_heads, head_dim,
                                          causal, window_size, position_offset, mask,
                                          head_start, gqa_n_rep,
                                          execution_policy,
                                          kv_logical_view);
            }

            {
                const float *mask = mask_base ? mask_base->data() : nullptr;
                return compute_flash_fp32(Q_ptr, K_ptr, V_ptr, O_ptr,
                                          seq_len, seq_len, n_heads, n_kv_heads, head_dim,
                                          causal, window_size, 0, mask,
                                          head_start, gqa_n_rep,
                                          execution_policy,
                                          kv_logical_view);
            }
        }

        /**
         * @brief Group independent CPU request histories without stage-level replay.
         *
         * Descriptor authentication and storage-format dispatch happen once for
         * the request group. Each independent history then enters the matching
         * native tiled primitive directly; the method never calls the public
         * polymorphic entry point per request and never asks a tensor to expose
         * an FP32 conversion shadow. Long histories retain full-team K/V-context
         * parallelism, so processing requests in stable admission order does not
         * strand cores merely to manufacture request-axis concurrency.
         */
        bool compute_request_batch_decode_equivalent(
            const ITensor *Q,
            const ITensor *const *K_by_request,
            const ITensor *const *V_by_request,
            const int *kv_lens,
            ITensor *output,
            int request_count,
            int query_rows,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size = -1,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView *kv_logical_views = nullptr,
            const int *query_rows_by_request = nullptr) override
        {
            (void)mpi_ctx;
            (void)device_idx;

            if constexpr (!std::is_same_v<ElementType, float>)
            {
                return false;
            }

            if (!Q || !K_by_request || !V_by_request || !kv_lens ||
                !kv_logical_views || !output ||
                request_count <= 1 || query_rows <= 0 ||
                n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0)
            {
                return false;
            }

            const auto *q_tensor = dynamic_cast<const TensorBase *>(Q);
            auto *output_tensor = dynamic_cast<TensorBase *>(output);
            const float *q = q_tensor ? q_tensor->data() : nullptr;
            float *out = output_tensor ? output_tensor->mutable_data() : nullptr;
            if (!q || !out || Q->native_type() != TensorType::FP32 ||
                output->native_type() != TensorType::FP32)
            {
                return false;
            }

            if (!K_by_request[0] || !V_by_request[0])
                return false;
            const TensorType key_type = K_by_request[0]->native_type();
            const TensorType value_type = V_by_request[0]->native_type();
            for (int request = 0; request < request_count; ++request)
            {
                if (!K_by_request[request] || !V_by_request[request] ||
                    K_by_request[request]->native_type() != key_type ||
                    V_by_request[request]->native_type() != value_type ||
                    (query_rows_by_request &&
                     (query_rows_by_request[request] <= 0 ||
                      query_rows_by_request[request] > query_rows)) ||
                    kv_lens[request] < (query_rows_by_request ? query_rows_by_request[request] : query_rows) ||
                    !kv_logical_views[request].validFor(kv_lens[request]))
                {
                    LOG_ERROR("[CPUFlashAttentionKernelT] Invalid or heterogeneous native request-batch descriptor"
                              << " request=" << request);
                    return false;
                }
            }

            const size_t query_stride =
                static_cast<size_t>(query_rows) *
                static_cast<size_t>(n_heads) *
                static_cast<size_t>(head_dim);
            // Dense caches: admit each request's actual tensor extents; the
            // implementations admit their declared geometry themselves.
            // Admit the whole batch before any request runs. Query/output cover
            // every request slice; the complete output is disjoint from the query
            // bank and from every request's K/V allocation; and each request whose
            // K/V rows feed the shared row programs (dense FP32/FP16/BF16, Q16) is
            // admitted in full. Q8_1, TQ and AQ8 requests keep their own K/V
            // validation inside their implementations.
            const std::size_t query_bank_bytes = fp32BankBytes(Q), output_bank_bytes = output->size_bytes();
            if (query_stride > std::numeric_limits<std::size_t>::max() / sizeof(float) / std::size_t(request_count))
                return false;
            const std::size_t batch_bytes = query_stride * sizeof(float) * std::size_t(request_count);
            const cpu::CPUAttentionBank written{out, batch_bytes};
            bool batch_admitted = query_bank_bytes >= batch_bytes && output_bank_bytes >= batch_bytes &&
                !cpu::CPUAttentionInvocationAdmission::overlaps(written, {q, batch_bytes});
            for (int request = 0; batch_admitted && request < request_count; ++request)
            {
                const ITensor *key = K_by_request[request], *value = V_by_request[request];
                if (cpu::CPUAttentionInvocationAdmission::overlaps(written, {key->raw_data(), key->size_bytes()}) ||
                    cpu::CPUAttentionInvocationAdmission::overlaps(written, {value->raw_data(), value->size_bytes()}))
                {
                    batch_admitted = false;
                    break;
                }
                const std::size_t offset = static_cast<std::size_t>(request) * query_stride * sizeof(float);
                const float *request_q = q + static_cast<std::size_t>(request) * query_stride;
                const float *request_output = out + static_cast<std::size_t>(request) * query_stride;
                const ActualQueryBanks slice{query_bank_bytes - offset, output_bank_bytes - offset};
                const auto dense = [&](std::size_t element_bytes) {
                    auto admission = declaredRequest(request_q, key->raw_data(), value->raw_data(), request_output,
                        query_rows, physicalKVRows(kv_logical_views[request], kv_lens[request]), n_heads, n_kv_heads,
                        head_dim, head_start, gqa_n_rep, element_bytes);
                    admission.query.bytes = slice.query_bytes;
                    admission.output.bytes = slice.output_bytes;
                    admission.key.bytes = key->size_bytes();
                    admission.value.bytes = value->size_bytes();
                    return admitInvocation(admission);
                };
                if (key_type == TensorType::FP32 && value_type == TensorType::FP32)
                    batch_admitted = dense(sizeof(float));
                else if ((key_type == TensorType::FP16 && value_type == TensorType::FP16) ||
                         (key_type == TensorType::BF16 && value_type == TensorType::BF16))
                    batch_admitted = dense(sizeof(std::uint16_t));
                else if (key_type == TensorType::Q16_1 && value_type == TensorType::Q16_1)
                {
                    const auto *key_q16 = dynamic_cast<const Q16_1Tensor *>(key);
                    const auto *value_q16 = dynamic_cast<const Q16_1Tensor *>(value);
                    const auto admission = key_q16 && value_q16 &&
                            q16KVLayout(key_q16, value_q16, n_kv_heads, head_dim, kv_lens[request],
                                kv_logical_views[request])
                        ? q16Request(request_q, key_q16, value_q16, request_output, query_rows, n_heads,
                              n_kv_heads, head_dim, head_start, gqa_n_rep, slice)
                        : std::nullopt;
                    batch_admitted = admission && admitInvocation(*admission);
                }
            }
            if (!batch_admitted)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Native request batch failed whole-batch admission");
                return false;
            }
            // Ragged host batches: request r owns only its first real query
            // rows; its padding rows are zeroed and never attend.
            int request_query_rows = query_rows;
            const auto run_requests = [&](auto &&launch_request)
            {
                for (int request = 0; request < request_count; ++request)
                {
                    request_query_rows = query_rows_by_request
                                             ? query_rows_by_request[request]
                                             : query_rows;
                    float *request_out = out + static_cast<size_t>(request) * query_stride;
                    if (!launch_request(
                            request,
                            q + static_cast<size_t>(request) * query_stride,
                            request_out,
                            kv_lens[request],
                            kv_logical_views[request]))
                    {
                        return false;
                    }
                    if (request_query_rows < query_rows)
                    {
                        const size_t row_elements =
                            static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
                        std::fill(request_out + static_cast<size_t>(request_query_rows) * row_elements,
                                  request_out + query_stride, 0.0f);
                    }
                }
                return true;
            };

            bool success = false;
            if (key_type == TensorType::FP32 &&
                value_type == TensorType::FP32)
            {
                success = run_requests(
                    [&](int request,
                        const float *request_q,
                        float *request_output,
                        int kv_len,
                        const attention::AttentionKVLogicalView &view)
                    {
                        const auto *key = dynamic_cast<const FP32Tensor *>(
                            K_by_request[request]);
                        const auto *value = dynamic_cast<const FP32Tensor *>(
                            V_by_request[request]);
                        return key && value &&
                            compute_flash_fp32(
                            request_q,
                            key->data(),
                            value->data(),
                            request_output,
                            request_query_rows,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            causal,
                            window_size,
                            std::max(0, kv_len - request_query_rows),
                            /*mask=*/nullptr,
                            head_start,
                            gqa_n_rep,
                            execution_policy,
                            view);
                    });
            }
            else if (key_type == TensorType::FP16 &&
                     value_type == TensorType::FP16)
            {
                success = run_requests(
                    [&](int request,
                        const float *request_q,
                        float *request_output,
                        int kv_len,
                        const attention::AttentionKVLogicalView &view)
                    {
                        const auto *key = dynamic_cast<const FP16Tensor *>(
                            K_by_request[request]);
                        const auto *value = dynamic_cast<const FP16Tensor *>(
                            V_by_request[request]);
                        return key && value &&
                            compute_native16kv<
                            Native16BitKVFormat::FP16>(
                            request_q,
                            key->typed_data(),
                            value->typed_data(),
                            request_output,
                            request_query_rows,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            causal,
                            window_size,
                            std::max(0, kv_len - request_query_rows),
                            head_start,
                            gqa_n_rep,
                            execution_policy,
                            view);
                    });
            }
            else if (key_type == TensorType::BF16 &&
                     value_type == TensorType::BF16)
            {
                success = run_requests(
                    [&](int request,
                        const float *request_q,
                        float *request_output,
                        int kv_len,
                        const attention::AttentionKVLogicalView &view)
                    {
                        const auto *key = dynamic_cast<const BF16Tensor *>(
                            K_by_request[request]);
                        const auto *value = dynamic_cast<const BF16Tensor *>(
                            V_by_request[request]);
                        return key && value &&
                            compute_native16kv<
                            Native16BitKVFormat::BF16>(
                            request_q,
                            key->typed_data(),
                            value->typed_data(),
                            request_output,
                            request_query_rows,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            causal,
                            window_size,
                            std::max(0, kv_len - request_query_rows),
                            head_start,
                            gqa_n_rep,
                            execution_policy,
                            view);
                    });
            }
#if defined(__AVX512F__) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
            else if (key_type == TensorType::AQ8)
            {
                success = run_requests([&](int request, const float *query, float *result,
                    int kv_len, const attention::AttentionKVLogicalView &view)
                {
                    return compute_aq8kv(query, dynamic_cast<const AttentionKeyQ8Tensor *>(K_by_request[request]),
                        V_by_request[request], result, request_query_rows, kv_len, n_heads, n_kv_heads, head_dim,
                        causal, window_size, std::max(0, kv_len - request_query_rows), head_start, gqa_n_rep,
                        execution_policy, view);
                });
            }
#endif // AQ8 request-sliced entry has the same native operand authority.
#if defined(__AVX512F__) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
            else if (key_type == TensorType::Q8_1 &&
                     value_type == TensorType::Q8_1)
            {
                success = run_requests(
                    [&](int request,
                        const float *request_q,
                        float *request_output,
                        int kv_len,
                        const attention::AttentionKVLogicalView &view)
                    {
                        const auto *key = dynamic_cast<const Q8_1Tensor *>(
                            K_by_request[request]);
                        const auto *value = dynamic_cast<const Q8_1Tensor *>(
                            V_by_request[request]);
                        return key && value && compute_q8kv(
                            request_q,
                            key,
                            value,
                            request_output,
                            request_query_rows,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            causal,
                            window_size,
                            std::max(0, kv_len - request_query_rows),
                            head_start,
                            gqa_n_rep,
                            execution_policy,
                            view);
                    });
            }
            else if ((key_type == TensorType::TQ4 ||
                      key_type == TensorType::TQ8) &&
                     (value_type == TensorType::TQ4 ||
                      value_type == TensorType::TQ8))
            {
                const auto run_tq_pair = [&]<typename KeyTensor,
                                              typename ValueTensor>()
                {
                    return run_requests(
                        [&](int request,
                            const float *request_q,
                            float *request_output,
                            int kv_len,
                            const attention::AttentionKVLogicalView &view)
                        {
                            const auto *key = dynamic_cast<const KeyTensor *>(
                                K_by_request[request]);
                            const auto *value = dynamic_cast<const ValueTensor *>(
                                V_by_request[request]);
                            return key && value &&
                                   key->turboquant_context() &&
                                   value->turboquant_context() ==
                                       key->turboquant_context() &&
                                   compute_tqkv(
                                       request_q,
                                       key,
                                       value,
                                       request_output,
                                       request_query_rows,
                                       kv_len,
                                       n_heads,
                                       n_kv_heads,
                                       head_dim,
                                       causal,
                                       window_size,
                                       std::max(0, kv_len - request_query_rows),
                                       head_start,
                                       gqa_n_rep,
                                       execution_policy,
                                       view);
                        });
                };

                if (key_type == TensorType::TQ4)
                {
                    success = value_type == TensorType::TQ4
                                  ? run_tq_pair.template operator()<
                                        TQ4Tensor, TQ4Tensor>()
                                  : run_tq_pair.template operator()<
                                        TQ4Tensor, TQ8Tensor>();
                }
                else
                {
                    success = value_type == TensorType::TQ4
                                  ? run_tq_pair.template operator()<
                                        TQ8Tensor, TQ4Tensor>()
                                  : run_tq_pair.template operator()<
                                        TQ8Tensor, TQ8Tensor>();
                }
            }
#endif
#if (defined(__AVX512F__) && defined(__AVX512VNNI__)) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
            else if (key_type == TensorType::Q16_1 &&
                     value_type == TensorType::Q16_1)
            {
                success = run_requests(
                    [&](int request,
                        const float *request_q,
                        float *request_output,
                        int kv_len,
                        const attention::AttentionKVLogicalView &view)
                    {
                        const auto *key = dynamic_cast<const Q16_1Tensor *>(
                            K_by_request[request]);
                        const auto *value = dynamic_cast<const Q16_1Tensor *>(
                            V_by_request[request]);
                        if (!key || !value)
                            return false;
                        const int position_offset =
                            std::max(0, kv_len - request_query_rows);
                        const std::size_t offset =
                            static_cast<std::size_t>(request) * query_stride * sizeof(float);
                        return compute_prefill_q16kv(
                            request_q,
                            key,
                            value,
                            request_output,
                            request_query_rows,
                            kv_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            causal,
                            window_size,
                            position_offset,
                            head_start,
                            gqa_n_rep,
                            execution_policy,
                            view,
                            Q16QueryLayout::RowMajor,
                            ActualQueryBanks{query_bank_bytes - offset, output_bank_bytes - offset});
                    });
            }
#endif

            if (!success)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] No direct native request-batch implementation for K="
                          << static_cast<int>(key_type)
                          << " V=" << static_cast<int>(value_type));
                return false;
            }

            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_attention_grouped_request_decode_calls",
                1.0,
                "decode",
                "cpu",
                {{"requests", std::to_string(request_count)},
                 {"request_query_rows", std::to_string(request_query_rows)},
                 {"cache_view", "per_request_native_ring"},
                 {"key_type", std::to_string(static_cast<int>(key_type))},
                 {"value_type", std::to_string(static_cast<int>(value_type))},
                 {"math", "serial_decode_equivalent"}});
            return true;
        }

        /**
         * @brief Grouped CPU verifier attention for compact MTP rows.
         *
         * This is the CPU implementation of the Phase 9.8 verifier contract:
         * compute all compact verifier rows in one grouped attention call while
         * preserving the causal visibility of serial one-token decode. Q16_1
         * retains its dedicated grouped VNNI implementation. Every other
         * native CPU cache format enters `compute_tensor()` once for the entire
         * verifier group, so reduced-precision storage cannot drift into an
         * FP32 shadow-materialization path. Unsupported combinations fail
         * closed instead of silently replaying serial rows.
         */
        bool compute_verifier_rows_decode_equivalent(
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
            int window_size = -1,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionKVLogicalView &kv_logical_view = {},
            const attention::AttentionExecutionPolicy &execution_policy = {}) override
        {
            (void)mpi_ctx;
            (void)device_idx;

            if constexpr (!std::is_same_v<ElementType, float>)
            {
                return false;
            }

            if (!Q || !K || !V || !output ||
                verifier_rows < 2 ||
                kv_len <= verifier_rows ||
                n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
                !causal || !kv_logical_view.validFor(kv_len))
            {
                return false;
            }

            const auto *Q_base = dynamic_cast<const TensorBase *>(Q);
            const auto *K_base = dynamic_cast<const TensorBase *>(K);
            const auto *V_base = dynamic_cast<const TensorBase *>(V);
            const auto *K_q16 = dynamic_cast<const Q16_1Tensor *>(K);
            const auto *V_q16 = dynamic_cast<const Q16_1Tensor *>(V);
            auto *O_base = dynamic_cast<TensorBase *>(output);
            if (!Q_base || !K_base || !V_base || !O_base ||
                output->native_type() != TensorType::FP32)
            {
                return false;
            }

            const float *q_src = Q_base->data();
            float *out = O_base->mutable_data();
            if (!q_src || !out)
            {
                return false;
            }

            /*
             * Hybrid Q16 CPU RoPE may leave Q in [head][row][dim] order so the
             * single-row integer attention kernel can consume one head block.
             * The grouped Q16 kernel accepts that physical layout directly;
             * transposing it here would allocate and copy in the verifier hot
             * path.
             */
            // The row programs form heads x rows in int: reject an unrepresentable
            // product before any expression below computes it.
            const std::int64_t verifier_head_rows = std::int64_t(n_heads) * verifier_rows;
            if (verifier_head_rows > std::numeric_limits<int>::max())
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Verifier heads x rows overflow the row programs' int indices");
                return false;
            }
            const auto &q_shape = Q_base->shape();
            const bool head_major_q =
                Q_base->native_type() == TensorType::Q16_1 &&
                q_shape.size() >= 2 &&
                q_shape[0] == static_cast<size_t>(verifier_head_rows) &&
                q_shape[1] == static_cast<size_t>(head_dim);

            const int base_position_offset = kv_len - verifier_rows;
            if (K_q16 && V_q16)
            {
                const bool success = compute_prefill_q16kv(
                    q_src,
                    K_q16,
                    V_q16,
                    out,
                    verifier_rows,
                    kv_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    causal,
                    window_size,
                    base_position_offset,
                    head_start,
                    gqa_n_rep,
                    execution_policy,
                    kv_logical_view,
                    head_major_q
                        ? Q16QueryLayout::HeadMajor
                        : Q16QueryLayout::RowMajor,
                    ActualQueryBanks{fp32BankBytes(Q), output->size_bytes()});
                if (success)
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cpu_attention_grouped_verifier_rows_calls",
                        1.0,
                        "verifier",
                        "cpu",
                        {{"cache_format", "q16_1"},
                         {"verifier_rows", std::to_string(verifier_rows)},
                         {"kv_len", std::to_string(kv_len)},
                         {"n_heads", std::to_string(n_heads)},
                         {"n_kv_heads", std::to_string(n_kv_heads)},
                         {"head_dim", std::to_string(head_dim)},
                         {"tile_policy", "serial_decode_equivalent"}});
                }
                return success;
            }

            if (Q->native_type() != TensorType::FP32)
                return false;

            const bool success = compute_tensor(
                Q,
                K,
                V,
                output,
                /*batch_size=*/1,
                verifier_rows,
                kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                causal,
                window_size,
                /*workspace_scores=*/nullptr,
                /*workspace_mask=*/nullptr,
                mpi_ctx,
                device_idx,
                head_start,
                /*local_n_heads=*/-1,
                /*local_n_kv_heads=*/-1,
                gqa_n_rep,
                execution_policy,
                kv_logical_view);
            if (success)
            {
                const auto cache_format = [&]() -> const char *
                {
                    if (K->native_type() == TensorType::FP32 &&
                        V->native_type() == TensorType::FP32)
                        return "fp32";
                    if (K->native_type() == TensorType::FP16 &&
                        V->native_type() == TensorType::FP16)
                        return "fp16";
                    if (K->native_type() == TensorType::BF16 &&
                        V->native_type() == TensorType::BF16)
                        return "bf16";
                    if (K->native_type() == TensorType::Q8_1 &&
                        V->native_type() == TensorType::Q8_1)
                        return "q8_1";
                    if (K->native_type() == TensorType::AQ8)
                    {
                        using Pair = cpu::fa2_policy::CPUFA2KVStoragePair;
                        switch (V->native_type())
                        {
                        case TensorType::Q8_1: return cpu::fa2_policy::cpuFA2KVStoragePairName(Pair::AQ8_Q8_1);
                        case TensorType::TQ4: return cpu::fa2_policy::cpuFA2KVStoragePairName(Pair::AQ8_TQ4);
                        case TensorType::TQ8: return cpu::fa2_policy::cpuFA2KVStoragePairName(Pair::AQ8_TQ8);
                        default: LLAMINAR_UNREACHABLE("Successful AQ8 verifier call has no admitted value format");
                        }
                    }
                    if (K->native_type() == TensorType::TQ4 &&
                        V->native_type() == TensorType::TQ4)
                        return "tq4_k_tq4_v";
                    if (K->native_type() == TensorType::TQ8 &&
                        V->native_type() == TensorType::TQ4)
                        return "tq8_k_tq4_v";
                    if (K->native_type() == TensorType::TQ8 &&
                        V->native_type() == TensorType::TQ8)
                        return "tq8_k_tq8_v";
                    return "invalid";
                }();
                PerfStatsCollector::addCounter(
                    "kernel",
                    "cpu_attention_grouped_verifier_rows_calls",
                    1.0,
                    "verifier",
                    "cpu",
                    {{"cache_format", cache_format},
                     {"verifier_rows", std::to_string(verifier_rows)},
                     {"kv_len", std::to_string(kv_len)},
                     {"n_heads", std::to_string(n_heads)},
                     {"n_kv_heads", std::to_string(n_kv_heads)},
                     {"head_dim", std::to_string(head_dim)},
                     {"tile_policy", "serial_decode_equivalent"}});
            }
            return success;
        }

        /**
         * @brief Return metadata describing this kernel's I/O for the snapshot framework.
         *
         * The snapshot/dump system uses this to know what tensors to capture
         * (Q, K, V, output) and what scalar parameters exist (seq_len, etc.)
         * when `LLAMINAR_STAGE_DUMP_ENABLED=1`.
         */
        KernelSnapshotInfo getKernelSnapshotInfo() const override
        {
            return KernelSnapshotInfo::attention()
                .withInput("Q", "query tensor [seq_len, n_heads * head_dim]", KernelBufferDtype::FP32)
                .withInput("K", "key tensor [kv_len, n_kv_heads * head_dim]", KernelBufferDtype::FP32)
                .withInput("V", "value tensor [kv_len, n_kv_heads * head_dim]", KernelBufferDtype::FP32)
                .withOutput("output", "attention output [seq_len, n_heads * head_dim]", KernelBufferDtype::FP32)
                .withScalar("seq_len", "query sequence length", KernelBufferDtype::INT32)
                .withScalar("kv_len", "key/value sequence length", KernelBufferDtype::INT32)
                .withScalar("n_heads", "number of query heads", KernelBufferDtype::INT32)
                .withScalar("n_kv_heads", "number of key/value heads", KernelBufferDtype::INT32)
                .withScalar("head_dim", "dimension per head", KernelBufferDtype::INT32)
                .withScalar("causal", "apply causal masking", KernelBufferDtype::INT32);
        }

        /**
         * @brief Execute optimized FP32 attention directly over retained native pages.
         * @param query Exact FP32 query bank, including its actual extent.
         * @param pages Immutable logical page order, retained through this synchronous CPU operation.
         * @param output Exact disjoint output bank.
         * @param query_rows Live query rows.
         * @param query_heads Local query heads.
         * @param causal Apply the existing causal arithmetic/mask policy.
         * @param window_size Existing sliding window, or zero.
         * @param position_offset Absolute first query position.
         * @param head_start Original TP global query-head offset.
         * @param gqa_n_rep Original global query/KV ratio, or zero to derive it.
         * @param policy Original arithmetic/parallel policy; paging changes only addresses.
         * @return False before any output write on malformed or overlapping banks.
         */
        bool compute_paged_fp32(std::span<const float> query, const CPUFP32PagedKVView &pages,
            std::span<float> output, int query_rows, int query_heads, bool causal,
            int window_size = 0, int position_offset = 0, int head_start = 0, int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &policy = {})
        {
            if constexpr (Precision != ActivationPrecision::FP32) return false;
            if (pages.format() != KVStorageFormat::FP32) return false;
            if (!admitPages(query, pages, output, query_rows, query_heads, head_start, gqa_n_rep)) return false;
            return compute_flash_fp32<true>(query.data(), nullptr, nullptr, output.data(), query_rows, pages.rows(),
                query_heads, pages.heads(), pages.dimension(), causal, window_size, position_offset,
                nullptr, head_start, gqa_n_rep, policy, {}, &pages);
        }

        /**
         * @brief Execute native paged attention while an immutable table-bank snapshot retains every referent.
         * @param query Exact original FP32 query bank.
         * @param snapshot Original version/borrower retaining stable table and page storage through this call.
         * @param output Exact disjoint output bank.
         * @param query_rows Live query positions.
         * @param query_heads Local query heads.
         * @param causal Preserve the original causal policy.
         * @param window_size Sliding window, or zero/unlimited.
         * @param position_offset Absolute first query position.
         * @param head_start Original TP query-head offset.
         * @param gqa_n_rep Original TP GQA ratio, or zero to derive it.
         * @param policy Original arithmetic/parallel policy, unchanged by table version.
         * @return Whether the exact admitted CPU operation completed.
         */
        bool compute_paged_snapshot_fp32(std::span<const float> query,
            const CPUFP32PagedKVTable::Snapshot &snapshot, std::span<float> output,
            int query_rows, int query_heads, bool causal, int window_size = 0,
            int position_offset = 0, int head_start = 0, int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &policy = {})
        {
            const auto view = snapshot.view();
            return compute_paged_fp32(query, view, output, query_rows, query_heads, causal,
                window_size, position_offset, head_start, gqa_n_rep, policy);
        }

        /**
         * @brief Execute the original Q16 program with page addresses instead of ring addresses.
         * @param query Exact FP32 query bank.
         * @param pages Original native snapshot, retained through the operation.
         * @param output Exact disjoint FP32 output bank.
         * @param query_rows Number of live queries.
         * @param query_heads Participant-local query heads.
         * @param causal Use the serial causal visibility policy.
         * @param window_size Sliding window, or zero/unlimited.
         * @param position_offset First absolute query position.
         * @param head_start Original global query head offset.
         * @param gqa_n_rep Explicit global grouping ratio, or zero when local geometry supplies it.
         * @param policy Original native CPU arithmetic partition policy.
         * @return True only after native execution finishes.
         */
        bool compute_paged_q16(std::span<const float> query, const CPUNativePagedKVView &pages,
            std::span<float> output, int query_rows, int query_heads, bool causal,
            int window_size, int position_offset, int head_start, int gqa_n_rep,
            const attention::AttentionExecutionPolicy &policy)
        {
#if (defined(__AVX512F__) && defined(__AVX512VNNI__)) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
            if constexpr (Precision != ActivationPrecision::FP32) return false;
            if (pages.format() != KVStorageFormat::Q16_1 || position_offset < 0 || query_rows <= 0 ||
                query_rows > pages.rows() - position_offset ||
                !admitPages(query, pages, output, query_rows, query_heads, head_start, gqa_n_rep,
                    detail::kMaxI16RowStride))
                return false;
            return compute_prefill_q16kv<true>(query.data(), nullptr, nullptr, output.data(), query_rows,
                pages.rows(), query_heads, pages.heads(), pages.dimension(), causal, window_size,
                position_offset, head_start, gqa_n_rep, policy, {}, Q16QueryLayout::RowMajor, std::nullopt, &pages);
#else
            return false;
#endif
        }

        bool compute_pooled_snapshot_decoder(
            const ITensor *Q, const PagedKVReadView &paged_view,
            ITensor *output, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset, int head_start,
            int gqa_n_rep, const attention::AttentionExecutionPolicy &policy) override
        {
            // Q and output remain FP32; the admitted snapshot chooses the
            // native K/V operand program without a ring or materialized shadow.
            const auto *q = dynamic_cast<const FP32Tensor *>(Q);
            auto *out = dynamic_cast<FP32Tensor *>(output);
            if (!q || !out || !n_heads || !n_kv_heads || !head_dim ||
                !paged_view.valid() || position_offset < 0 || paged_view.rows <= position_offset)
                return false;
            // Live query rows are the rows this request appended: the snapshot
            // ends at the last of them. The Q/output banks may be larger arena
            // tensors; their capacity is never the attention work extent.
            const std::size_t rows = static_cast<std::size_t>(paged_view.rows - position_offset);
            if (q->rows() < rows || out->rows() < rows)
                return false;
            std::span<const float> query(q->fp32_data(), rows * q->cols());
            std::span<float> result(out->mutable_data(), rows * out->cols());
            // The native handle is the CPU paged KV view the stage resolved by
            // borrowing the snapshot named by the ref (the stage retains the
            // Snapshot for the call, so the view's referents stay alive).
            const auto *native = static_cast<const CPUNativePagedKVView *>(paged_view.native_handle);
            if (native->rows() != paged_view.rows || native->heads() != paged_view.heads ||
                native->dimension() != paged_view.dimension || native->format() != paged_view.format ||
                native->heads() != n_kv_heads || native->dimension() != head_dim ||
                rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                return false;
            return compute_paged_native(query, *native, result,
                static_cast<int>(rows), n_heads, causal, window_size,
                position_offset, head_start, gqa_n_rep, policy);
        }

        bool compute_pooled_request_batch_decoder(
            const ITensor *Q, const PagedKVReadView *const *paged_views,
            const int *positions, ITensor *output, int request_count,
            int n_heads, int n_kv_heads, int head_dim, bool causal,
            int window_size, int head_start, int gqa_n_rep,
            const attention::AttentionExecutionPolicy &policy) override
        {
            const auto *q = dynamic_cast<const FP32Tensor *>(Q);
            auto *out = dynamic_cast<FP32Tensor *>(output);
            if (!q || !out || request_count <= 0 || !paged_views ||
                !positions || !n_heads || !n_kv_heads || !head_dim)
                return false;
            if (q->rows() < static_cast<std::size_t>(request_count) ||
                out->rows() < static_cast<std::size_t>(request_count))
                return false;
            const std::size_t cols = q->cols();
            std::span<const float> query(q->fp32_data(),
                static_cast<std::size_t>(request_count) * cols);
            std::span<float> result(out->mutable_data(),
                static_cast<std::size_t>(request_count) * out->cols());
            for (int request = 0; request < request_count; ++request)
            {
                const auto *borrow = paged_views[request];
                if (!borrow || !borrow->valid()) return false;
                const auto *view = static_cast<const CPUNativePagedKVView *>(borrow->native_handle);
                if (view->dimension() != borrow->dimension || view->heads() != borrow->heads ||
                    view->rows() != borrow->rows || view->format() != borrow->format ||
                    view->format() != paged_views[0]->format || view->dimension() != head_dim ||
                    view->heads() != n_kv_heads || positions[request] != view->rows() - 1)
                    return false;
            }
            const auto run = [&](int request, const attention::AttentionExecutionPolicy &schedule) {
                const auto &view = *static_cast<const CPUNativePagedKVView *>(paged_views[request]->native_handle);
                return compute_paged_native(query.subspan(static_cast<std::size_t>(request) * cols, cols), view,
                    result.subspan(static_cast<std::size_t>(request) * out->cols(), out->cols()), 1,
                    n_heads, causal, window_size, positions[request], head_start, gqa_n_rep, schedule);
            };
            if (!shareTeamAmongRequests(paged_views, request_count, n_heads))
            {
                for (int request = 0; request < request_count; ++request)
                    if (!run(request, policy)) return false;
                return true;
            }
            // Each thread computes whole requests. The bytes of a request do not depend on
            // the threads that compute it; the query axis needs no shared workspace.
            auto alone = policy;
            alone.prefill_parallel_axis = attention::AttentionPrefillParallelAxis::QuerySequence;
            std::atomic<bool> complete{true};
            ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(dynamic, 1)
            for (int request = 0; request < request_count; ++request)
            {
                // The workshares of a kernel bind to the innermost team, here one thread.
                ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel num_threads(1)
                {
                    if (!run(request, alone)) complete.store(false, std::memory_order_relaxed);
                }
            }
            return complete.load(std::memory_order_relaxed);
        }

        // Allow parity tests to call private static helpers directly
        friend class ::AVX2Q16DotParityTest;
        // Pins native-row versus pre-widened tile bytes per compiled ISA variant.
        friend class ::CPUNative16TileArithmeticTest;

    private:
        /**
         * @brief Whether one team finishes a group sooner with a request per thread than one request after the other.
         *
         * The unit of work is one query head over one canonical span. A request alone
         * keeps at most one thread per head busy, or all threads once its history is
         * long enough to be split by context.
         */
        static bool shareTeamAmongRequests(const PagedKVReadView *const *views, int requests, int heads)
        {
            const std::int64_t workers = std::max(1, omp_get_max_threads());
            if (requests < 2 || workers < 2 || ::llaminar::v2::inLexicalWorkshare()) return false;
            const auto rounds = [](std::int64_t work, std::int64_t threads) { return (work + threads - 1) / threads; };
            std::int64_t one_by_one = 0, total = 0, longest = 0;
            for (int request = 0; request < requests; ++request)
            {
                const std::int64_t spans = rounds(views[request]->rows, cpu::fa2_policy::kCanonicalContextPartitionRows);
                const auto work = spans * heads;
                one_by_one += views[request]->rows >= cpu::fa2_policy::kMinimumContextParallelKVRows && workers > heads
                    ? rounds(work, workers) : spans * rounds(heads, workers);
                total += work;
                longest = std::max(longest, work);
            }
            return std::max(longest, rounds(total, std::min<std::int64_t>(workers, requests))) <= one_by_one;
        }

        /** @brief Select the exact admitted page operand program; no format substitution. */
        bool compute_paged_native(std::span<const float> query, const CPUNativePagedKVView &view,
            std::span<float> output, int rows, int heads, bool causal, int window,
            int position, int head_start, int gqa, const attention::AttentionExecutionPolicy &policy)
        {
            switch (view.format())
            {
            case KVStorageFormat::FP32:
                return compute_paged_fp32(query, view, output, rows, heads, causal, window, position,
                    head_start, gqa, policy);
            case KVStorageFormat::Q16_1:
                return compute_paged_q16(query, view, output, rows, heads, causal, window, position,
                    head_start, gqa, policy);
            case KVStorageFormat::FP16:
                return admitPages(query, view, output, rows, heads, head_start, gqa) &&
                    compute_native16kv<Native16BitKVFormat::FP16, true>(query.data(), nullptr, nullptr, output.data(),
                        rows, view.rows(), heads, view.heads(), view.dimension(), causal, window, position,
                        head_start, gqa, policy, {}, &view);
            case KVStorageFormat::Q8_1:
            case KVStorageFormat::TQ4:
            case KVStorageFormat::TQ8:
                return admitPages(query, view, output, rows, heads, head_start, gqa) &&
                    compute_paged_aq8(query.data(), view, output.data(), rows, heads, causal, window, position,
                        head_start, gqa, policy);
            case KVStorageFormat::BF16:
                break;
            }
            return false;
        }

        /** @brief Admit the banks of every page before any worker team; the geometry is that of a contiguous cache. */
        static bool admitPages(std::span<const float> query, const CPUNativePagedKVView &pages,
            std::span<float> output, int query_rows, int query_heads, int head_start, int gqa_n_rep,
            std::size_t scratch_head_dim = 0)
        {
            for (std::size_t page = 0; page < pages.pageCount(); ++page)
            {
                const auto operand = pages.operandAt(page);
                // K and V share this exact interleaved native bank. Its row
                // stride includes both, so coverage/alias checks never invent
                // a full-history contiguous allocation or a padded value row.
                cpu::CPUAttentionInvocationRequest request;
                request.query = {query.data(), query.size_bytes()};
                request.output = {output.data(), output.size_bytes()};
                request.key = request.value = {operand.storage.data(), operand.storage.size()};
                request.query_rows = query_rows;
                request.kv_physical_rows = operand.rows;
                request.query_heads = query_heads;
                request.kv_heads = pages.heads();
                request.head_dim = pages.dimension();
                request.head_start = head_start;
                request.gqa_n_rep = gqa_n_rep;
                request.key_row_bytes = request.value_row_bytes = operand.token_stride_bytes;
                if (scratch_head_dim) request.scratch_head_dim = scratch_head_dim;
                if (!admitInvocation(request)) return false;
            }
            return true;
        }

        /**
         * @brief Admit one invocation's banks and geometry before any worker team.
         * @param request Declared banks and geometry (actual tensor extents where known).
         * @return Whether the row programs may address the banks without per-call checks.
         * @details Every ISA's row helpers rely on this proof; the NEON helpers
         * no longer re-validate each 1/2/4-row call (measured on M1 at 3/6/11%
         * of the dot and 5/10/20% of the update for head_dim 256/128/64).
         */
        static bool admitInvocation(const cpu::CPUAttentionInvocationRequest &request)
        {
            std::string error;
            if (cpu::CPUAttentionInvocationAdmission::admit(request, &error))
                return true;
            LOG_ERROR("[CPUFlashAttentionKernelT] " << error);
            return false;
        }

        /**
         * @brief Admit actual tensor allocation extents for a tensor entry point.
         * @param element_bytes Bytes of one K/V scalar of a dense native cache.
         * @details Raw-pointer implementations below admit their declared
         * geometry; this adds that the real allocations cover it.
         */
        static bool admitTensorExtents(const ITensor *Q, const ITensor *K, const ITensor *V, const ITensor *O,
            const void *q, const void *k, const void *v, const void *o, int query_rows, int kv_physical_rows,
            int n_heads, int n_kv_heads, int head_dim, int head_start, int gqa_n_rep, std::size_t element_bytes)
        {
            auto request = declaredRequest(q, k, v, o, query_rows, kv_physical_rows, n_heads, n_kv_heads,
                head_dim, head_start, gqa_n_rep, element_bytes);
            request.query.bytes = Q->size_bytes();
            request.output.bytes = O->size_bytes();
            request.key.bytes = K->size_bytes();
            request.value.bytes = V->size_bytes();
            return admitInvocation(request);
        }

        /** @brief Actual FP32 query/output allocation extents a tensor entry point owns. */
        struct ActualQueryBanks
        {
            std::size_t query_bytes = 0;  ///< Bytes behind the FP32 query view.
            std::size_t output_bytes = 0; ///< Bytes of the FP32 output allocation.
        };

        /** @return Bytes behind @p tensor's FP32 view: the allocation, or the dequantized view. */
        static std::size_t fp32BankBytes(const ITensor *tensor)
        {
            return tensor->native_type() == TensorType::FP32 ? tensor->size_bytes() : tensor->numel() * sizeof(float);
        }

        /**
         * @brief Admit a Q16 K/V pair's format and logical layout for one invocation.
         * @return The layout every block index of the invocation goes through, or
         * empty when the pair disagrees (block size, rows, row width), a row does
         * not hold the addressed head blocks, or the logical view needs rows the
         * tensors lack.
         * @details Head-major storage is [kv_head][row][head blocks]; position-major
         * is [row][kv_heads x head blocks]. The detection matches the kernels.
         */
        static std::optional<detail::Q16KVLogicalLayout> q16KVLayout(const Q16_1Tensor *K_q16,
            const Q16_1Tensor *V_q16, int n_kv_heads, int head_dim, int kv_len,
            const attention::AttentionKVLogicalView &view)
        {
            if (!K_q16 || !V_q16 || n_kv_heads <= 0 || head_dim <= 0 || kv_len <= 0 ||
                K_q16->q16_block_size() != V_q16->q16_block_size() || K_q16->rows() != V_q16->rows() ||
                K_q16->blocks_per_row() != V_q16->blocks_per_row())
                return std::nullopt;
            const std::size_t block_elems = q16_block_size_elements(K_q16->q16_block_size());
            const std::size_t blocks_per_row = K_q16->blocks_per_row();
            const std::size_t blocks_per_head = (static_cast<std::size_t>(head_dim) + block_elems - 1) / block_elems;
            const bool head_major = blocks_per_row == blocks_per_head && n_kv_heads > 1;
            const detail::Q16KVLogicalLayout layout{
                .blocks_per_tensor_row = blocks_per_row,
                .blocks_per_head = blocks_per_head,
                .physical_rows_per_head = head_major ? K_q16->rows() / static_cast<std::size_t>(n_kv_heads)
                                                     : K_q16->rows(),
                .kv_heads = n_kv_heads,
                .head_major = head_major,
                .logical_view = view,
            };
            if (!layout.valid(K_q16->rows(), kv_len))
                return std::nullopt;
            return layout;
        }

        /**
         * @brief Complete admission request of a Q16 K/V invocation.
         * @param actual Actual FP32 query/output extents; raw-pointer callers pass none
         * and admit their declared geometry.
         * @return The request (actual K/V allocations, Q16 row bytes, the Q16 query
         * scratch capacity), or empty for a K/V row count beyond int or a row
         * byte stride that is not representable.
         */
        static std::optional<cpu::CPUAttentionInvocationRequest> q16Request(const float *Q,
            const Q16_1Tensor *K_q16, const Q16_1Tensor *V_q16, const float *output, int seq_len, int n_heads,
            int n_kv_heads, int head_dim, int head_start, int gqa_n_rep, std::optional<ActualQueryBanks> actual)
        {
            if (K_q16->rows() > std::size_t(std::numeric_limits<int>::max()))
                return std::nullopt;
            const auto *k_raw = K_q16->raw_data(), *v_raw = V_q16->raw_data();
            auto request = declaredRequest(Q, k_raw, v_raw, output, seq_len, int(K_q16->rows()),
                n_heads, n_kv_heads, head_dim, head_start, gqa_n_rep, 1);
            if (actual)
            {
                request.query.bytes = actual->query_bytes;
                request.output.bytes = actual->output_bytes;
            }
            request.key = {k_raw, K_q16->size_bytes()};
            request.value = {v_raw, V_q16->size_bytes()};
            // The row stride must be the real one: a wrapped product would let a
            // small physical bank certify a much wider logical row. Admission then
            // proves rows x stride against the actual allocations.
            const std::size_t block_bytes = q16_block_size_bytes(K_q16->q16_block_size());
            if (block_bytes == 0 || K_q16->blocks_per_row() > std::numeric_limits<std::size_t>::max() / block_bytes)
                return std::nullopt;
            request.key_row_bytes = request.value_row_bytes = K_q16->blocks_per_row() * block_bytes;
            request.scratch_head_dim = detail::kMaxI16RowStride;
            return request;
        }

        /** @return Physical K/V rows a logical view can address for @p kv_len logical rows. */
        static int physicalKVRows(const attention::AttentionKVLogicalView &view, int kv_len) noexcept
        {
            return view.isContiguous() ? kv_len : view.physical_row_capacity;
        }

        /**
         * @brief Request whose extents are exactly what a raw-pointer geometry declares.
         * @param element_bytes Bytes of one K/V scalar.
         */
        static cpu::CPUAttentionInvocationRequest declaredRequest(const void *q, const void *k, const void *v,
            const void *o, int query_rows, int kv_physical_rows, int n_heads, int n_kv_heads, int head_dim,
            int head_start, int gqa_n_rep, std::size_t element_bytes) noexcept
        {
            const std::size_t query_bytes = std::size_t(std::max(query_rows, 0)) * std::size_t(std::max(n_heads, 0)) *
                std::size_t(std::max(head_dim, 0)) * sizeof(float);
            const std::size_t kv_row_bytes = std::size_t(std::max(n_kv_heads, 0)) * std::size_t(std::max(head_dim, 0)) * element_bytes;
            const std::size_t kv_bytes = kv_row_bytes * std::size_t(std::max(kv_physical_rows, 0));
            return {
                .query = {q, query_bytes}, .output = {o, query_bytes},
                .key = {k, kv_bytes}, .value = {v, kv_bytes},
                .query_rows = query_rows, .kv_physical_rows = kv_physical_rows,
                .query_heads = n_heads, .kv_heads = n_kv_heads, .head_dim = head_dim,
                .head_start = head_start, .gqa_n_rep = gqa_n_rep,
                .key_row_bytes = kv_row_bytes, .value_row_bytes = kv_row_bytes,
            };
        }

        // -----------------------------------------------------------------
        // Dot-product helpers
        // -----------------------------------------------------------------

#if LLAMINAR_COMPILED_WITH_NEON
        /** @brief Run one native shared-query register program over admitted cache rows.
         * @tparam Format Original physical cache encoding; @tparam Rows Native row count.
         * @param query Original FP32 query; @param keys Original cache row addresses.
         * @param count Admitted head width.
         * @return Native original-row dot results, with no repacked/decoded cache bank.
         * @pre The enclosing invocation passed CPUAttentionInvocationAdmission, which
         * proved every row and the width once; like the x86 helpers, this call
         * performs no per-row validation and cannot throw inside the team.
         */
        template<cpu::neon_attention::Storage Format,std::size_t Rows>
        static auto native_cache_dot(const float*query,
            const std::array<const cpu::neon_attention::Unit<Format>*,Rows>&keys,int count) noexcept
        {
            return cpu::neon_attention::AdmittedRows::dotRows<Format,Rows>(query,keys,count);
        }
        /** @brief Stream admitted value rows through the increasing-row native FMA program.
         * @tparam Format Original physical value encoding; @tparam Rows Original row count.
         * @param output Original FP32 numerator; @param values Original disjoint cache row addresses.
         * @param weights Finite weights, fatal otherwise; @param count Admitted head width.
         * @pre As native_cache_dot.
         */
        template<cpu::neon_attention::Storage Format,std::size_t Rows>
        static void native_cache_accumulate(float*output,
            const std::array<const cpu::neon_attention::Unit<Format>*,Rows>&values,
            const std::array<float,Rows>&weights,int count) noexcept
        {
            cpu::neon_attention::AdmittedRows::accumulateRows<Format,Rows>(output,values,weights,count);
        }
#endif
        /** @brief Retain the native pointwise exponential program in bounded tails and summary rescaling.
         * @param argument Nonpositive original score/maximum difference.
         * @return Native SIMD-program word, or the explicitly selected scalar diagnostic program.
         * @details x86 retains its existing scalar-tail program; no native tail silently selects libm.
         */
        static float attention_exp(float argument)
        {
#if LLAMINAR_COMPILED_WITH_NEON
            switch(activeISALevel())
            {
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
                return vgetq_lane_f32(primitives::neon_softmax::exponential(vdupq_n_f32(argument)),0);
            case ISALevel::Scalar:
                return std::exp(argument);
            default:
                LLAMINAR_UNREACHABLE("CPU native attention exponential received a foreign ISA");
            }
#else
            return std::exp(argument);
#endif
        }

        /**
         * @brief Scalar (no-SIMD) dot product of two FP32 vectors.
         *
         * Used as a fallback when AVX-512 is not available at compile time.
         *
         * @param a  First input vector.
         * @param b  Second input vector.
         * @param n  Number of elements.
         * @return   The dot product `Σ a[i]*b[i]`.
         */
        static float dot_fp32_scalar(const float *a, const float *b, int n)
        {
            float sum = 0.0f;
            for (int i = 0; i < n; ++i)
            {
                sum += a[i] * b[i];
            }
            return sum;
        }

        /**
         * @brief AVX-512 vectorised dot product of two FP32 vectors.
         *
         * Processes 16 floats per iteration using `_mm512_fmadd_ps`, with a
         * scalar tail loop for the remaining elements.  Falls back to the
         * scalar version if AVX-512 is not available at compile time.
         *
         * @param a  First input vector.
         * @param b  Second input vector.
         * @param n  Number of elements.
         * @return   The dot product `Σ a[i]*b[i]`.
         */
        static float dot_fp32_avx512(const float *a, const float *b, int n)
        {
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            int i = 0;
            for (; i + 15 < n; i += 16)
            {
                __m512 va = _mm512_loadu_ps(a + i);
                __m512 vb = _mm512_loadu_ps(b + i);
                acc = _mm512_fmadd_ps(va, vb, acc);
            }
            float sum = _mm512_reduce_add_ps(acc);
            for (; i < n; ++i)
            {
                sum += a[i] * b[i];
            }
            return sum;
#else
            return dot_fp32_scalar(a, b, n);
#endif
        }

        /** @brief Runtime dispatch: FP32 dot product. */
        static float dot_fp32(const float *a, const float *b, int n)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__)
            case ISALevel::AVX512:
                return dot_fp32_avx512(a, b, n);
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                return dot_fp32_avx2(a, b, n);
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                return native_cache_dot<cpu::neon_attention::Storage::FP32,1>(a,{b},n)[0];
            }
#endif
            case ISALevel::Scalar:
                return dot_fp32_scalar(a, b, n);
            default:
                LLAMINAR_UNREACHABLE("CPU attention dot_fp32 received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief AVX2 vectorised dot product of two FP32 vectors.
         *
         * Processes 8 floats per iteration using `_mm256_fmadd_ps`.
         */
        #if defined(__AVX2__)
        static float dot_fp32_avx2(const float *a, const float *b, int n)
        {
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 7 < n; i += 8)
            {
                __m256 va = _mm256_loadu_ps(a + i);
                __m256 vb = _mm256_loadu_ps(b + i);
                acc = _mm256_fmadd_ps(va, vb, acc);
            }
            // Horizontal sum: 8 → 4 → 2 → 1
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 sum4 = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(sum4);
            sum4 = _mm_add_ps(sum4, shuf);
            shuf = _mm_movehl_ps(shuf, sum4);
            sum4 = _mm_add_ss(sum4, shuf);
            float sum = _mm_cvtss_f32(sum4);
            for (; i < n; ++i)
                sum += a[i] * b[i];
            return sum;
        }
#endif

#if defined(__AVX512F__)
        /**
         * @brief Fast vectorised exp() for 16 FP32 values using AVX-512.
         *
         * Uses range reduction (x = n*ln2 + f) and a 5th-order polynomial
         * approximation of exp(f) on [-ln2/2, ln2/2].  Inputs below -88.7
         * are clamped to produce 0 (avoids NaN from -inf).
         * Accuracy: <1 ULP for |x| < 87.
         */
        static inline __m512 fast_exp_avx512(__m512 x)
        {
            // Clamp to avoid NaN from -inf inputs (exp(-88.7) ≈ 0)
            x = _mm512_max_ps(x, _mm512_set1_ps(-88.722839f));

            const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
            const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
            const __m512 ln2_lo = _mm512_set1_ps(1.42860682030941723212e-06f);

            // Range reduction: n = round(x / ln2), f = x - n*ln2
            __m512 t = _mm512_mul_ps(x, log2e);
            __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m512 f = _mm512_fnmadd_ps(n, ln2_hi, x);
            f = _mm512_fnmadd_ps(n, ln2_lo, f);

            // Horner evaluation of exp(f) ≈ 1 + f + f²/2 + f³/6 + f⁴/24 + f⁵/120
            __m512 p = _mm512_set1_ps(8.36564774e-03f);                 // ≈ 1/120
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(4.16689515e-02f)); // ≈ 1/24
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.66666716e-01f)); // ≈ 1/6
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(4.99999851e-01f)); // ≈ 1/2
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.00000000e+00f)); // 1
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.00000000e+00f)); // 1

            // Construct 2^n by setting the IEEE754 exponent field
            // Clamp ni >= 0 so that extreme negative inputs (masked -inf
            // positions clamped to -88.7) produce 0 rather than NaN.
            __m512i ni = _mm512_cvtps_epi32(n);
            ni = _mm512_add_epi32(ni, _mm512_set1_epi32(127));
            ni = _mm512_max_epi32(ni, _mm512_setzero_si512());
            ni = _mm512_slli_epi32(ni, 23);
            return _mm512_mul_ps(p, _mm512_castsi512_ps(ni));
        }
#endif

#if defined(__AVX2__)
        /**
         * @brief Fast vectorised exp() for 8 FP32 values using AVX2.
         *
         * Same polynomial and range reduction as fast_exp_avx512 but
         * processes 8 floats (YMM) instead of 16 (ZMM).
         */
        static inline __m256 fast_exp_avx2(__m256 x)
        {
            // Clamp to avoid NaN from -inf inputs
            x = _mm256_max_ps(x, _mm256_set1_ps(-88.722839f));

            const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
            const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
            const __m256 ln2_lo = _mm256_set1_ps(1.42860682030941723212e-06f);

            // Range reduction: n = round(x / ln2), f = x - n*ln2
            __m256 t = _mm256_mul_ps(x, log2e);
            __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256 f = _mm256_fnmadd_ps(n, ln2_hi, x);
            f = _mm256_fnmadd_ps(n, ln2_lo, f);

            // Horner polynomial for exp(f)
            __m256 p = _mm256_set1_ps(8.36564774e-03f);
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(4.16689515e-02f));
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.66666716e-01f));
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(4.99999851e-01f));
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.00000000e+00f));
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.00000000e+00f));

            // Construct 2^n via IEEE754 exponent field
            __m256i ni = _mm256_cvtps_epi32(n);
            ni = _mm256_add_epi32(ni, _mm256_set1_epi32(127));
            ni = _mm256_max_epi32(ni, _mm256_setzero_si256());
            ni = _mm256_slli_epi32(ni, 23);
            return _mm256_mul_ps(p, _mm256_castsi256_ps(ni));
        }
#endif

        /**
         * @brief Compute 4 dot products Q·K[0..3] simultaneously for ILP.
         *
         * By running 4 independent FMA accumulator chains, we keep both
         * FMA ports busy on Cascade Lake (2 FMA/cycle, 4-cycle latency).
         * Throughput: ~13 cycles per K-row vs ~32 for the single-accumulator
         * dot_fp32_avx512 path (limited by FMA latency).
         *
         * Tail-fold contract (frozen at 781449d14): after the complete
         * 16-coordinate vectors are reduced, every product of a complete
         * 8-coordinate tail is rounded explicitly and then added in ascending
         * lane order; any complete 4-coordinate tail follows the same rule;
         * only the final 0-3 coordinates use scalar `std::fma` into the running
         * sum. Compiler contraction is not an oracle: an algebraically equal
         * multiply-add can fuse a different subset of additions once an
         * address projection (for example a paged view) is inlined, moving a
         * rounding point without changing K/V bytes. Shared traversals must
         * therefore call this primitive rather than restate its reduction.
         * Widths 72, 68 and 67 in the FP32 shared-span regression cover the
         * 8-coordinate, 4-coordinate and scalar-residue folds.
         */
#if defined(__AVX512F__)
        [[gnu::noinline]] static void dot_fp32_avx512_4row(
            const float *q,
            const float *k0, const float *k1, const float *k2, const float *k3,
            int head_dim,
            float &s0, float &s1, float &s2, float &s3)
        {
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            int d = 0;
            for (; d + 15 < head_dim; d += 16)
            {
                __m512 vq = _mm512_loadu_ps(q + d);
                acc0 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k0 + d), acc0);
                acc1 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k1 + d), acc1);
                acc2 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k2 + d), acc2);
                acc3 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k3 + d), acc3);
            }

            s0 = _mm512_reduce_add_ps(acc0);
            s1 = _mm512_reduce_add_ps(acc1);
            s2 = _mm512_reduce_add_ps(acc2);
            s3 = _mm512_reduce_add_ps(acc3);

            // The serial AVX-512 contract rounds the products of complete
            // 8- and 4-coordinate tails before summing them in lane order.
            // Make those rounding points explicit: the compiler can otherwise
            // fuse a different subset of the four reductions after inlining
            // a paged address projection, despite identical K bytes.
            const auto fold8 = [](__m256 products, float sum) {
                alignas(32) float lanes[8];
                _mm256_store_ps(lanes, products);
                for (const float product : lanes) sum += product;
                return sum;
            };
            const auto fold4 = [](__m128 products, float sum) {
                alignas(16) float lanes[4];
                _mm_store_ps(lanes, products);
                for (const float product : lanes) sum += product;
                return sum;
            };
            // Out of line as at 781449d14 (see "Numerical call shape"); the
            // explicit rounding points above already fix its arithmetic.
            const auto tail = [&](const float *key, float sum) __attribute__((noinline)) {
                int next = d;
                if (head_dim - next >= 8)
                {
                    sum = fold8(_mm256_mul_ps(_mm256_loadu_ps(q + next), _mm256_loadu_ps(key + next)), sum);
                    next += 8;
                }
                if (head_dim - next >= 4)
                {
                    sum = fold4(_mm_mul_ps(_mm_loadu_ps(q + next), _mm_loadu_ps(key + next)), sum);
                    next += 4;
                }
                for (; next < head_dim; ++next)
                    sum = std::fma(q[next], key[next], sum);
                return sum;
            };
            s0 = tail(k0, s0);
            s1 = tail(k1, s1);
            s2 = tail(k2, s2);
            s3 = tail(k3, s3);
        }

#endif

        /**
         * @brief Native two-byte KV encodings consumed without an FP32 shadow.
         *
         * FP16 and BF16 have identical storage width but different bit layouts.
         * Carrying the distinction as a template argument lets one attention
         * scheduler share its arithmetic order while each ISA emits the
         * correct in-register conversion instruction sequence.
         */
        enum class Native16BitKVFormat : std::uint8_t
        {
            FP16,
            BF16,
        };

        /** @brief Decode one native 16-bit KV element for scalar execution. */
        template <Native16BitKVFormat Format>
        static float decode_native16_scalar(std::uint16_t value)
        {
            if constexpr (Format == Native16BitKVFormat::FP16)
                return fp16_to_fp32_out_of_line(value);
            return simd::bf16_to_fp32(value);
        }

        /**
         * @brief Exact FP16 conversion with a fixed out-of-line call shape.
         *
         * Scalar 16-bit tails such as `w0*a + w1*b + w2*c + w3*e` or
         * `sum += q*k` are contracted by the compiler, and the contraction
         * depends on whether each FP16 conversion is an opaque call or inlined
         * code. At 781449d14 every FP16 decode in this kernel was an
         * out-of-line call; later inlining-budget changes inlined some of them
         * and changed or dropped the fused multiply-adds (measured during
         * slice 3.1). Keeping the conversion out of line preserves the original
         * call shape whatever the rest of the translation unit does. BF16
         * decoding was inline at the pin and stays so. The conversion itself
         * is exact either way.
         */
        [[gnu::noinline]] static float fp16_to_fp32_out_of_line(std::uint16_t value)
        {
            return fp16_to_fp32(value);
        }

        /** @brief Scalar FP32-query dot product against one native 16-bit row. */
        template <Native16BitKVFormat Format>
        static float dot_native16_scalar(
            const float *query,
            const std::uint16_t *key,
            int head_dim)
        {
            float sum = 0.0f;
            for (int d = 0; d < head_dim; ++d)
                sum += query[d] * decode_native16_scalar<Format>(key[d]);
            return sum;
        }

        /** @brief Scalar four-row native 16-bit dot product with independent accumulators. */
        template <Native16BitKVFormat Format>
        static void dot_native16_4row_scalar(
            const float *query,
            const std::uint16_t *key0,
            const std::uint16_t *key1,
            const std::uint16_t *key2,
            const std::uint16_t *key3,
            int head_dim,
            float &score0,
            float &score1,
            float &score2,
            float &score3)
        {
            score0 = 0.0f;
            score1 = 0.0f;
            score2 = 0.0f;
            score3 = 0.0f;
            for (int d = 0; d < head_dim; ++d)
            {
                const float q = query[d];
                score0 += q * decode_native16_scalar<Format>(key0[d]);
                score1 += q * decode_native16_scalar<Format>(key1[d]);
                score2 += q * decode_native16_scalar<Format>(key2[d]);
                score3 += q * decode_native16_scalar<Format>(key3[d]);
            }
        }

        /** @brief Scalar weighted accumulation from one native 16-bit V row. */
        template <Native16BitKVFormat Format>
        static void accum_native16_scalar(
            float *output,
            const std::uint16_t *value,
            float weight,
            int head_dim)
        {
            for (int d = 0; d < head_dim; ++d)
            {
                output[d] +=
                    weight * decode_native16_scalar<Format>(value[d]);
            }
        }

        /** @brief Scalar weighted accumulation from four native 16-bit V rows. */
        template <Native16BitKVFormat Format>
        static void accum_native16_4row_scalar(
            float *output,
            const std::uint16_t *value0,
            float weight0,
            const std::uint16_t *value1,
            float weight1,
            const std::uint16_t *value2,
            float weight2,
            const std::uint16_t *value3,
            float weight3,
            int head_dim)
        {
            for (int d = 0; d < head_dim; ++d)
            {
                output[d] +=
                    weight0 * decode_native16_scalar<Format>(value0[d]) +
                    weight1 * decode_native16_scalar<Format>(value1[d]) +
                    weight2 * decode_native16_scalar<Format>(value2[d]) +
                    weight3 * decode_native16_scalar<Format>(value3[d]);
            }
        }

#if defined(__AVX2__) && defined(__F16C__)
        /** @brief Convert eight FP16 or BF16 elements to one AVX2 FP32 vector. */
        template <Native16BitKVFormat Format>
        static __m256 load_native16_avx2(const std::uint16_t *source)
        {
            const __m128i packed = _mm_loadu_si128(
                reinterpret_cast<const __m128i *>(source));
            if constexpr (Format == Native16BitKVFormat::FP16)
                return _mm256_cvtph_ps(packed);

            const __m256i expanded = _mm256_slli_epi32(
                _mm256_cvtepu16_epi32(packed),
                16);
            return _mm256_castsi256_ps(expanded);
        }

        /** @brief AVX2 FP32-query dot product against one native 16-bit row. */
        template <Native16BitKVFormat Format>
        static float dot_native16_avx2(
            const float *query,
            const std::uint16_t *key,
            int head_dim)
        {
            __m256 accumulator = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= head_dim; d += 8)
            {
                accumulator = _mm256_fmadd_ps(
                    _mm256_loadu_ps(query + d),
                    load_native16_avx2<Format>(key + d),
                    accumulator);
            }
            float sum = avx2::hsum_ps(accumulator);
            for (; d < head_dim; ++d)
                sum += query[d] * decode_native16_scalar<Format>(key[d]);
            return sum;
        }

        /** @brief AVX2 four-row dot product for native 16-bit K storage. */
        template <Native16BitKVFormat Format>
        static void dot_native16_4row_avx2(
            const float *query,
            const std::uint16_t *key0,
            const std::uint16_t *key1,
            const std::uint16_t *key2,
            const std::uint16_t *key3,
            int head_dim,
            float &score0,
            float &score1,
            float &score2,
            float &score3)
        {
            __m256 accumulator0 = _mm256_setzero_ps();
            __m256 accumulator1 = _mm256_setzero_ps();
            __m256 accumulator2 = _mm256_setzero_ps();
            __m256 accumulator3 = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= head_dim; d += 8)
            {
                const __m256 q = _mm256_loadu_ps(query + d);
                accumulator0 = _mm256_fmadd_ps(
                    q, load_native16_avx2<Format>(key0 + d), accumulator0);
                accumulator1 = _mm256_fmadd_ps(
                    q, load_native16_avx2<Format>(key1 + d), accumulator1);
                accumulator2 = _mm256_fmadd_ps(
                    q, load_native16_avx2<Format>(key2 + d), accumulator2);
                accumulator3 = _mm256_fmadd_ps(
                    q, load_native16_avx2<Format>(key3 + d), accumulator3);
            }
            score0 = avx2::hsum_ps(accumulator0);
            score1 = avx2::hsum_ps(accumulator1);
            score2 = avx2::hsum_ps(accumulator2);
            score3 = avx2::hsum_ps(accumulator3);
            for (; d < head_dim; ++d)
            {
                const float q = query[d];
                score0 += q * decode_native16_scalar<Format>(key0[d]);
                score1 += q * decode_native16_scalar<Format>(key1[d]);
                score2 += q * decode_native16_scalar<Format>(key2[d]);
                score3 += q * decode_native16_scalar<Format>(key3[d]);
            }
        }

        /** @brief AVX2 weighted accumulation from one native 16-bit V row. */
        template <Native16BitKVFormat Format>
        static void accum_native16_avx2(
            float *output,
            const std::uint16_t *value,
            float weight,
            int head_dim)
        {
            const __m256 vector_weight = _mm256_set1_ps(weight);
            int d = 0;
            for (; d + 8 <= head_dim; d += 8)
            {
                const __m256 previous = _mm256_loadu_ps(output + d);
                _mm256_storeu_ps(
                    output + d,
                    _mm256_fmadd_ps(
                        load_native16_avx2<Format>(value + d),
                        vector_weight,
                        previous));
            }
            for (; d < head_dim; ++d)
            {
                output[d] +=
                    weight * decode_native16_scalar<Format>(value[d]);
            }
        }

        /** @brief AVX2 weighted accumulation from four native 16-bit V rows. */
        template <Native16BitKVFormat Format>
        static void accum_native16_4row_avx2(
            float *output,
            const std::uint16_t *value0,
            float weight0,
            const std::uint16_t *value1,
            float weight1,
            const std::uint16_t *value2,
            float weight2,
            const std::uint16_t *value3,
            float weight3,
            int head_dim)
        {
            const __m256 vector_weight0 = _mm256_set1_ps(weight0);
            const __m256 vector_weight1 = _mm256_set1_ps(weight1);
            const __m256 vector_weight2 = _mm256_set1_ps(weight2);
            const __m256 vector_weight3 = _mm256_set1_ps(weight3);
            int d = 0;
            for (; d + 8 <= head_dim; d += 8)
            {
                __m256 accumulated = _mm256_loadu_ps(output + d);
                accumulated = _mm256_fmadd_ps(
                    load_native16_avx2<Format>(value0 + d),
                    vector_weight0,
                    accumulated);
                accumulated = _mm256_fmadd_ps(
                    load_native16_avx2<Format>(value1 + d),
                    vector_weight1,
                    accumulated);
                accumulated = _mm256_fmadd_ps(
                    load_native16_avx2<Format>(value2 + d),
                    vector_weight2,
                    accumulated);
                accumulated = _mm256_fmadd_ps(
                    load_native16_avx2<Format>(value3 + d),
                    vector_weight3,
                    accumulated);
                _mm256_storeu_ps(output + d, accumulated);
            }
            for (; d < head_dim; ++d)
            {
                output[d] +=
                    weight0 * decode_native16_scalar<Format>(value0[d]) +
                    weight1 * decode_native16_scalar<Format>(value1[d]) +
                    weight2 * decode_native16_scalar<Format>(value2[d]) +
                    weight3 * decode_native16_scalar<Format>(value3[d]);
            }
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
        /** @brief Convert sixteen FP16 or BF16 elements to one AVX-512 FP32 vector. */
        template <Native16BitKVFormat Format>
        static __m512 load_native16_avx512(const std::uint16_t *source)
        {
            const __m256i packed = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(source));
            if constexpr (Format == Native16BitKVFormat::FP16)
                return _mm512_cvtph_ps(packed);

            const __m512i expanded = _mm512_slli_epi32(
                _mm512_cvtepu16_epi32(packed),
                16);
            return _mm512_castsi512_ps(expanded);
        }

        /** @brief AVX-512 FP32-query dot product against one native 16-bit row. */
        template <Native16BitKVFormat Format>
        static float dot_native16_avx512(
            const float *query,
            const std::uint16_t *key,
            int head_dim)
        {
            __m512 accumulator = _mm512_setzero_ps();
            int d = 0;
            for (; d + 16 <= head_dim; d += 16)
            {
                accumulator = _mm512_fmadd_ps(
                    _mm512_loadu_ps(query + d),
                    load_native16_avx512<Format>(key + d),
                    accumulator);
            }
            float sum = _mm512_reduce_add_ps(accumulator);
            for (; d < head_dim; ++d)
                sum += query[d] * decode_native16_scalar<Format>(key[d]);
            return sum;
        }

        /** @brief AVX-512 four-row dot product for native 16-bit K storage. */
        template <Native16BitKVFormat Format>
        static void dot_native16_4row_avx512(
            const float *query,
            const std::uint16_t *key0,
            const std::uint16_t *key1,
            const std::uint16_t *key2,
            const std::uint16_t *key3,
            int head_dim,
            float &score0,
            float &score1,
            float &score2,
            float &score3)
        {
            __m512 accumulator0 = _mm512_setzero_ps();
            __m512 accumulator1 = _mm512_setzero_ps();
            __m512 accumulator2 = _mm512_setzero_ps();
            __m512 accumulator3 = _mm512_setzero_ps();
            int d = 0;
            for (; d + 16 <= head_dim; d += 16)
            {
                const __m512 q = _mm512_loadu_ps(query + d);
                accumulator0 = _mm512_fmadd_ps(
                    q, load_native16_avx512<Format>(key0 + d), accumulator0);
                accumulator1 = _mm512_fmadd_ps(
                    q, load_native16_avx512<Format>(key1 + d), accumulator1);
                accumulator2 = _mm512_fmadd_ps(
                    q, load_native16_avx512<Format>(key2 + d), accumulator2);
                accumulator3 = _mm512_fmadd_ps(
                    q, load_native16_avx512<Format>(key3 + d), accumulator3);
            }
            score0 = _mm512_reduce_add_ps(accumulator0);
            score1 = _mm512_reduce_add_ps(accumulator1);
            score2 = _mm512_reduce_add_ps(accumulator2);
            score3 = _mm512_reduce_add_ps(accumulator3);
            for (; d < head_dim; ++d)
            {
                const float q = query[d];
                score0 += q * decode_native16_scalar<Format>(key0[d]);
                score1 += q * decode_native16_scalar<Format>(key1[d]);
                score2 += q * decode_native16_scalar<Format>(key2[d]);
                score3 += q * decode_native16_scalar<Format>(key3[d]);
            }
        }

        /** @brief AVX-512 weighted accumulation from one native 16-bit V row. */
        template <Native16BitKVFormat Format>
        static void accum_native16_avx512(
            float *output,
            const std::uint16_t *value,
            float weight,
            int head_dim)
        {
            const __m512 vector_weight = _mm512_set1_ps(weight);
            int d = 0;
            for (; d + 16 <= head_dim; d += 16)
            {
                const __m512 previous = _mm512_loadu_ps(output + d);
                _mm512_storeu_ps(
                    output + d,
                    _mm512_fmadd_ps(
                        load_native16_avx512<Format>(value + d),
                        vector_weight,
                        previous));
            }
            for (; d < head_dim; ++d)
            {
                output[d] +=
                    weight * decode_native16_scalar<Format>(value[d]);
            }
        }

        /** @brief AVX-512 weighted accumulation from four native 16-bit V rows. */
        template <Native16BitKVFormat Format>
        static void accum_native16_4row_avx512(
            float *output,
            const std::uint16_t *value0,
            float weight0,
            const std::uint16_t *value1,
            float weight1,
            const std::uint16_t *value2,
            float weight2,
            const std::uint16_t *value3,
            float weight3,
            int head_dim)
        {
            const __m512 vector_weight0 = _mm512_set1_ps(weight0);
            const __m512 vector_weight1 = _mm512_set1_ps(weight1);
            const __m512 vector_weight2 = _mm512_set1_ps(weight2);
            const __m512 vector_weight3 = _mm512_set1_ps(weight3);
            int d = 0;
            for (; d + 16 <= head_dim; d += 16)
            {
                __m512 accumulated = _mm512_loadu_ps(output + d);
                accumulated = _mm512_fmadd_ps(
                    load_native16_avx512<Format>(value0 + d),
                    vector_weight0,
                    accumulated);
                accumulated = _mm512_fmadd_ps(
                    load_native16_avx512<Format>(value1 + d),
                    vector_weight1,
                    accumulated);
                accumulated = _mm512_fmadd_ps(
                    load_native16_avx512<Format>(value2 + d),
                    vector_weight2,
                    accumulated);
                accumulated = _mm512_fmadd_ps(
                    load_native16_avx512<Format>(value3 + d),
                    vector_weight3,
                    accumulated);
                _mm512_storeu_ps(output + d, accumulated);
            }
            for (; d < head_dim; ++d)
            {
                output[d] +=
                    weight0 * decode_native16_scalar<Format>(value0[d]) +
                    weight1 * decode_native16_scalar<Format>(value1[d]) +
                    weight2 * decode_native16_scalar<Format>(value2[d]) +
                    weight3 * decode_native16_scalar<Format>(value3[d]);
            }
        }
#endif

        /**
         * @brief Runtime-ISA dispatch for one native 16-bit K dot product.
         *
         * Out of line for the same reason as accum_native16_4row: this body
         * is the numerical authority for native 16-bit scalar tails, and an
         * inlined copy may contract differently (measured during slice 3.1).
         */
        template <Native16BitKVFormat Format>
        [[gnu::noinline]] static float dot_native16(
            const float *query,
            const std::uint16_t *key,
            int head_dim)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
            case ISALevel::AVX512:
                return dot_native16_avx512<Format>(query, key, head_dim);
#endif
#if defined(__AVX2__) && defined(__F16C__)
            case ISALevel::AVX2:
                return dot_native16_avx2<Format>(query, key, head_dim);
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                constexpr auto storage=Format==Native16BitKVFormat::FP16?cpu::neon_attention::Storage::FP16:cpu::neon_attention::Storage::BF16;
                return native_cache_dot<storage,1>(query,{key},head_dim)[0];
            }
#endif
            case ISALevel::Scalar:
                return dot_native16_scalar<Format>(query, key, head_dim);
            default:
                LLAMINAR_UNREACHABLE("CPU attention dot_native16 received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief Runtime-ISA dispatch for four native 16-bit K dot products.
         *
         * Out of line for the same reason as accum_native16_4row: shared and
         * per-row traversals must execute this one compiled body.
         */
        template <Native16BitKVFormat Format>
        [[gnu::noinline]] static void dot_native16_4row(
            const float *query,
            const std::uint16_t *key0,
            const std::uint16_t *key1,
            const std::uint16_t *key2,
            const std::uint16_t *key3,
            int head_dim,
            float &score0,
            float &score1,
            float &score2,
            float &score3)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
            case ISALevel::AVX512:
                dot_native16_4row_avx512<Format>(
                    query, key0, key1, key2, key3, head_dim,
                    score0, score1, score2, score3);
                return;
#endif
#if defined(__AVX2__) && defined(__F16C__)
            case ISALevel::AVX2:
                dot_native16_4row_avx2<Format>(
                    query, key0, key1, key2, key3, head_dim,
                    score0, score1, score2, score3);
                return;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                constexpr auto storage=Format==Native16BitKVFormat::FP16?cpu::neon_attention::Storage::FP16:cpu::neon_attention::Storage::BF16;
                const auto result=native_cache_dot<storage,4>(query,{key0,key1,key2,key3},head_dim);
                score0=result[0];score1=result[1];score2=result[2];score3=result[3];return;
            }
#endif
            case ISALevel::Scalar:
                dot_native16_4row_scalar<Format>(
                    query, key0, key1, key2, key3, head_dim,
                    score0, score1, score2, score3);
                return;
            default:
                LLAMINAR_UNREACHABLE("CPU attention dot_native16_4row received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief Runtime-ISA dispatch for one native 16-bit V accumulation.
         *
         * Out of line for the same reason as accum_native16_4row: every
         * scalar value-tail token executes this one compiled body.
         */
        template <Native16BitKVFormat Format>
        [[gnu::noinline]] static void accum_native16(
            float *output,
            const std::uint16_t *value,
            float weight,
            int head_dim)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
            case ISALevel::AVX512:
                accum_native16_avx512<Format>(
                    output, value, weight, head_dim);
                return;
#endif
#if defined(__AVX2__) && defined(__F16C__)
            case ISALevel::AVX2:
                accum_native16_avx2<Format>(
                    output, value, weight, head_dim);
                return;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                constexpr auto storage=Format==Native16BitKVFormat::FP16?cpu::neon_attention::Storage::FP16:cpu::neon_attention::Storage::BF16;
                native_cache_accumulate<storage,1>(output,{value},{weight},head_dim);return;
            }
#endif
            case ISALevel::Scalar:
                accum_native16_scalar<Format>(
                    output, value, weight, head_dim);
                return;
            default:
                LLAMINAR_UNREACHABLE("CPU attention accum_native16 received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief One four-token FP16 value group shared by every query row of a KV head.
         *
         * Only full vector lanes are widened: the explicit-intrinsic vector
         * FMA order is fixed by construction. Coordinates past the last full
         * vector stay on the original rows and go through the native
         * accumulator body, whose scalar tail order belongs to the compiler.
         */
        struct alignas(64) FP16ValueTile
        {
            float rows[4][Q16KVBlockLayout::kMaxAttentionHeadDimension];
            std::array<const std::uint16_t *, 4> source{}; ///< Original native rows of the group.
            int vector_coordinates = 0; ///< Widened leading coordinates (multiple of the ISA lane width).
        };

        /** @brief Widen the full vector lanes of four live FP16 rows into a caller-owned worker tile. */
        static void widenFP16ValueTile(const std::array<const std::uint16_t *, 4> &source, FP16ValueTile &tile,
            int head_dim)
        {
            tile.source = source;
            tile.vector_coordinates = 0;
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
            case ISALevel::AVX512:
                tile.vector_coordinates = head_dim & ~15;
                for (std::size_t row = 0; row < source.size(); ++row)
                    for (int d = 0; d < tile.vector_coordinates; d += 16)
                        _mm512_storeu_ps(tile.rows[row] + d,
                            load_native16_avx512<Native16BitKVFormat::FP16>(source[row] + d));
                break;
#endif
#if defined(__AVX2__) && defined(__F16C__)
            case ISALevel::AVX2:
                tile.vector_coordinates = head_dim & ~7;
                for (std::size_t row = 0; row < source.size(); ++row)
                    for (int d = 0; d < tile.vector_coordinates; d += 8)
                        _mm256_storeu_ps(tile.rows[row] + d,
                            load_native16_avx2<Native16BitKVFormat::FP16>(source[row] + d));
                break;
#endif
            default:
                // NEON and scalar keep the native accumulator for every coordinate.
                break;
            }
        }

        /**
         * @brief Accumulate one shared tile with the native vector order, then the native tail.
         * @param output Unnormalised numerator of one query row.
         * @param tile Widened group with its original rows.
         * @param weights Four probabilities in token order.
         * @param head_dim Live coordinates.
         *
         * Each full vector applies `acc = fma(v0, w0, out)`, then v1, v2 and v3
         * in token order, exactly as the native accumulator does after its
         * conversion. The remaining coordinates call that accumulator body on
         * the original rows, so every byte matches the native-row program.
         */
        static void accumulateFP16Tile4Row(float *output, const FP16ValueTile &tile, const float *weights,
            int head_dim)
        {
            int d = 0;
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
            case ISALevel::AVX512:
            {
                const __m512 w0 = _mm512_set1_ps(weights[0]), w1 = _mm512_set1_ps(weights[1]);
                const __m512 w2 = _mm512_set1_ps(weights[2]), w3 = _mm512_set1_ps(weights[3]);
                for (; d < tile.vector_coordinates; d += 16)
                {
                    __m512 accumulated = _mm512_loadu_ps(output + d);
                    accumulated = _mm512_fmadd_ps(_mm512_loadu_ps(tile.rows[0] + d), w0, accumulated);
                    accumulated = _mm512_fmadd_ps(_mm512_loadu_ps(tile.rows[1] + d), w1, accumulated);
                    accumulated = _mm512_fmadd_ps(_mm512_loadu_ps(tile.rows[2] + d), w2, accumulated);
                    accumulated = _mm512_fmadd_ps(_mm512_loadu_ps(tile.rows[3] + d), w3, accumulated);
                    _mm512_storeu_ps(output + d, accumulated);
                }
                break;
            }
#endif
#if defined(__AVX2__) && defined(__F16C__)
            case ISALevel::AVX2:
            {
                const __m256 w0 = _mm256_set1_ps(weights[0]), w1 = _mm256_set1_ps(weights[1]);
                const __m256 w2 = _mm256_set1_ps(weights[2]), w3 = _mm256_set1_ps(weights[3]);
                for (; d < tile.vector_coordinates; d += 8)
                {
                    __m256 accumulated = _mm256_loadu_ps(output + d);
                    accumulated = _mm256_fmadd_ps(_mm256_loadu_ps(tile.rows[0] + d), w0, accumulated);
                    accumulated = _mm256_fmadd_ps(_mm256_loadu_ps(tile.rows[1] + d), w1, accumulated);
                    accumulated = _mm256_fmadd_ps(_mm256_loadu_ps(tile.rows[2] + d), w2, accumulated);
                    accumulated = _mm256_fmadd_ps(_mm256_loadu_ps(tile.rows[3] + d), w3, accumulated);
                    _mm256_storeu_ps(output + d, accumulated);
                }
                break;
            }
#endif
            default:
                break;
            }
            // The tail is shorter than one vector, so the native body skips its
            // vector loop and runs its own scalar tail on these coordinates.
            if (d < head_dim)
                accum_native16_4row<Native16BitKVFormat::FP16>(output + d, tile.source[0] + d, weights[0],
                    tile.source[1] + d, weights[1], tile.source[2] + d, weights[2], tile.source[3] + d,
                    weights[3], head_dim - d);
        }

        /**
         * @brief Runtime-ISA dispatch for four native 16-bit V accumulations.
         *
         * This body is the single numerical authority for native 16-bit
         * value tails. `noinline` is a correctness requirement, not a tuning
         * hint: native rows and the coordinate tail of the shared FP16 value
         * tile must execute this one compiled body. Its scalar tail
         * expression is left to the compiler's contraction (781449d14
         * source), which depends on the surrounding code after inlining, so a
         * restated order or an inlined copy can change bytes (measured during
         * slice 3.1). Do not remove the attribute or restate the tail order;
         * V2_Integration_CPUNative16TileArithmeticContract_* pins tile/native
         * equality and the frozen Release comparison pins the bytes.
         */
        template <Native16BitKVFormat Format>
        [[gnu::noinline]] static void accum_native16_4row(
            float *output,
            const std::uint16_t *value0,
            float weight0,
            const std::uint16_t *value1,
            float weight1,
            const std::uint16_t *value2,
            float weight2,
            const std::uint16_t *value3,
            float weight3,
            int head_dim)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
            case ISALevel::AVX512:
                accum_native16_4row_avx512<Format>(
                    output,
                    value0, weight0,
                    value1, weight1,
                    value2, weight2,
                    value3, weight3,
                    head_dim);
                return;
#endif
#if defined(__AVX2__) && defined(__F16C__)
            case ISALevel::AVX2:
                accum_native16_4row_avx2<Format>(
                    output,
                    value0, weight0,
                    value1, weight1,
                    value2, weight2,
                    value3, weight3,
                    head_dim);
                return;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                constexpr auto storage=Format==Native16BitKVFormat::FP16?cpu::neon_attention::Storage::FP16:cpu::neon_attention::Storage::BF16;
                native_cache_accumulate<storage,4>(output,{value0,value1,value2,value3},{weight0,weight1,weight2,weight3},head_dim);return;
            }
#endif
            case ISALevel::Scalar:
                accum_native16_4row_scalar<Format>(
                    output,
                    value0, weight0,
                    value1, weight1,
                    value2, weight2,
                    value3, weight3,
                    head_dim);
                return;
            default:
                LLAMINAR_UNREACHABLE("CPU attention accum_native16_4row received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief Stream FP16 values for one KV head across its visible query rows.
         * @param first Inclusive logical token of this canonical span.
         * @param end Exclusive logical token of the span.
         * @param rows Number of query rows associated with this KV head.
         * @param head_dim Live coordinates in each FP16 value row.
         * @param visibility Original visible span of each query row.
         * @param valueRow Address projection into the native FP16 bank.
         * @param consume Update one query from a borrowed shared tile (`const FP16ValueTile *`).
         * @param tail Apply the original one-token value program to a row's scalar suffix.
         *
         * The visitor holds the tile handle by value, so it is a pointer to
         * this worker's single tile, never a copy of the widened rows.
         */
        template <class Visibility, class ValueRow, class Consume, class Tail>
        static void streamFP16ValueSpan(int first, int end, int rows, int head_dim,
            Visibility &&visibility, ValueRow &&valueRow, Consume &&consume, Tail &&tail)
        {
            FP16ValueTile scratch;
            cpu::fa2_policy::visitCPUFA2VisibleTokenGroups(first, end, rows, visibility,
                [&](int token) -> const FP16ValueTile * {
                    widenFP16ValueTile({valueRow(token), valueRow(token + 1), valueRow(token + 2),
                            valueRow(token + 3)}, scratch, head_dim);
                    return &scratch;
                }, consume, tail);
        }

        /**
         * @brief Apply one shared value tile to a query's original softmax group.
         * @param output Live unnormalised output numerator.
         * @param tile Borrowed exact FP16-to-FP32 expansion for these four tokens.
         * @param scores Four scores in original token order.
         * @param maximum Final maximum of this query's canonical span.
         * @param denominator Running denominator for this query's span.
         * @param head_dim Number of live coordinates in every tile row.
         */
        static void accumulateFP16ValueTile(float *output, const FP16ValueTile &tile,
            const float *scores, float maximum, float &denominator, int head_dim)
        {
            float weights[4];
            batch_exp_4(scores[0], scores[1], scores[2], scores[3], maximum,
                weights[0], weights[1], weights[2], weights[3]);
            denominator += weights[0] + weights[1] + weights[2] + weights[3];
            accumulateFP16Tile4Row(output, tile, weights, head_dim);
        }

#if defined(__AVX2__)
        /**
         * @brief AVX2 4-row dot product: Q·K[0..3] with 4 FMA accumulators.
         */
        [[gnu::noinline]] static void dot_fp32_avx2_4row(
            const float *q,
            const float *k0, const float *k1, const float *k2, const float *k3,
            int head_dim,
            float &s0, float &s1, float &s2, float &s3)
        {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            int d = 0;
            for (; d + 7 < head_dim; d += 8)
            {
                __m256 vq = _mm256_loadu_ps(q + d);
                acc0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k0 + d), acc0);
                acc1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k1 + d), acc1);
                acc2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k2 + d), acc2);
                acc3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k3 + d), acc3);
            }

            s0 = avx2::hsum_ps(acc0);
            s1 = avx2::hsum_ps(acc1);
            s2 = avx2::hsum_ps(acc2);
            s3 = avx2::hsum_ps(acc3);

            for (; d < head_dim; ++d)
            {
                float qd = q[d];
                s0 += qd * k0[d];
                s1 += qd * k1[d];
                s2 += qd * k2[d];
                s3 += qd * k3[d];
            }
        }
#endif

        static inline void dot_fp32_4row_scalar(
            const float *q,
            const float *k0, const float *k1, const float *k2, const float *k3,
            int head_dim,
            float &s0, float &s1, float &s2, float &s3)
        {
            s0 = 0.0f;
            s1 = 0.0f;
            s2 = 0.0f;
            s3 = 0.0f;
            for (int d = 0; d < head_dim; ++d)
            {
                float qd = q[d];
                s0 += qd * k0[d];
                s1 += qd * k1[d];
                s2 += qd * k2[d];
                s3 += qd * k3[d];
            }
        }

        /** @brief Dispatch: 4-row FP32 dot product. */
        static void dot_fp32_4row(
            const float *q,
            const float *k0, const float *k1, const float *k2, const float *k3,
            int head_dim,
            float &s0, float &s1, float &s2, float &s3)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__)
            case ISALevel::AVX512:
                dot_fp32_avx512_4row(q, k0, k1, k2, k3, head_dim, s0, s1, s2, s3);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                dot_fp32_avx2_4row(q, k0, k1, k2, k3, head_dim, s0, s1, s2, s3);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                const auto result=native_cache_dot<cpu::neon_attention::Storage::FP32,4>(q,{k0,k1,k2,k3},head_dim);
                s0=result[0];s1=result[1];s2=result[2];s3=result[3];return;
            }
#endif
            case ISALevel::Scalar:
                dot_fp32_4row_scalar(q, k0, k1, k2, k3, head_dim, s0, s1, s2, s3);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention dot_fp32_4row received an uncompiled or foreign ISA");
            }
        }

        // ---- Batched exp(score - max) for 4 values: named implementations ----

        static inline void batch_exp_4_scalar(
            float s0, float s1, float s2, float s3, float max_val,
            float &p0, float &p1, float &p2, float &p3)
        {
            p0 = std::exp(s0 - max_val);
            p1 = std::exp(s1 - max_val);
            p2 = std::exp(s2 - max_val);
            p3 = std::exp(s3 - max_val);
        }

#if defined(__AVX2__)
        static inline void batch_exp_4_avx2(
            float s0, float s1, float s2, float s3, float max_val,
            float &p0, float &p1, float &p2, float &p3)
        {
            alignas(32) float scores8[8] = {s0, s1, s2, s3, 0.0f, 0.0f, 0.0f, 0.0f};
            __m256 exp_in = _mm256_sub_ps(
                _mm256_load_ps(scores8), _mm256_set1_ps(max_val));
            __m256 exp_out = fast_exp_avx2(exp_in);
            alignas(32) float pp[8];
            _mm256_store_ps(pp, exp_out);
            p0 = pp[0];
            p1 = pp[1];
            p2 = pp[2];
            p3 = pp[3];
        }
#endif

#if defined(__AVX512F__)
        static inline void batch_exp_4_avx512(
            float s0, float s1, float s2, float s3, float max_val,
            float &p0, float &p1, float &p2, float &p3)
        {
            const __m128 scores4 = _mm_set_ps(s3, s2, s1, s0);
            const __m128 nm4 = _mm_set1_ps(max_val);
            const __m512 exp_in = _mm512_castps128_ps512(_mm_sub_ps(scores4, nm4));
            const __m512 exp_out = fast_exp_avx512(exp_in);
            const __m128 probs = _mm512_castps512_ps128(exp_out);
            alignas(16) float pp[4];
            _mm_store_ps(pp, probs);
            p0 = pp[0];
            p1 = pp[1];
            p2 = pp[2];
            p3 = pp[3];
        }
#endif

        /** @brief Dispatch: compute 4 × exp(score - max). */
        static void batch_exp_4(
            float s0, float s1, float s2, float s3, float max_val,
            float &p0, float &p1, float &p2, float &p3)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__)
            case ISALevel::AVX512:
                batch_exp_4_avx512(s0, s1, s2, s3, max_val, p0, p1, p2, p3);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                batch_exp_4_avx2(s0, s1, s2, s3, max_val, p0, p1, p2, p3);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                const float scores[4]{s0,s1,s2,s3};float probabilities[4];
                const auto shifted=vsubq_f32(vld1q_f32(scores),vdupq_n_f32(max_val));
                vst1q_f32(probabilities,primitives::neon_softmax::exponential(shifted));
                p0=probabilities[0];p1=probabilities[1];p2=probabilities[2];p3=probabilities[3];return;
            }
#endif
            case ISALevel::Scalar:
                batch_exp_4_scalar(s0, s1, s2, s3, max_val, p0, p1, p2, p3);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention batch_exp_4 received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief Compute optimal thread count for attention based on work size.
         *
         * Balances parallelism against OpenMP fork/join overhead (~30-50µs)
         * by estimating total FLOPs and ensuring each thread has enough work
         * to amortise the cost of entering a parallel region.
         *
         * At ~25 GFLOP/s effective FP32 throughput per core, 50µs = 1.25M FLOPs.
         * We use 2M as the threshold to ensure clear amortisation.
         */
        static int computeOptimalAttentionThreads(
            int n_heads, int seq_len, int kv_len, int head_dim, bool causal)
        {
            const int max_threads = omp_get_max_threads();

            // Work per head: QK dots + V accumulation + exp overhead
            // Causal masking halves the average KV positions per query.
            const int64_t avg_kv = causal ? (static_cast<int64_t>(kv_len) + 1) / 2
                                          : static_cast<int64_t>(kv_len);
            const int64_t flops_per_head =
                static_cast<int64_t>(seq_len) * avg_kv * static_cast<int64_t>(head_dim) * 4 + static_cast<int64_t>(seq_len) * avg_kv * 10; // exp + softmax overhead
            const int64_t total_flops = flops_per_head * n_heads;

            // Minimum FLOPs per thread to justify OMP overhead
            constexpr int64_t MIN_FLOPS_PER_THREAD = 2000000; // ~80µs at 25 GFLOP/s

            if (total_flops <= MIN_FLOPS_PER_THREAD)
            {
                return 1;
            }

            const int64_t independent_output_rows =
                static_cast<int64_t>(n_heads) *
                static_cast<int64_t>(std::max(1, seq_len));
            int desired = static_cast<int>(total_flops / MIN_FLOPS_PER_THREAD);
            return std::max(
                1,
                std::min(
                    {desired,
                     static_cast<int>(std::min<int64_t>(
                         independent_output_rows,
                         std::numeric_limits<int>::max())),
                     max_threads}));
        }

        // -----------------------------------------------------------------
        // Vector accumulation and scaling helpers
        // -----------------------------------------------------------------

        /**
         * @brief Accumulate `weight * v[d]` into `out[d]` for each dimension.
         *
         * This is the inner loop of the V accumulation step:
         * `out[d] += weight * V[k, d]` for one KV position k.
         *
         * Uses AVX-512 FMA when available (16 floats/cycle).
         *
         * @param out       Running output accumulator, length `head_dim`.
         * @param v         Value row for this KV position, length `head_dim`.
         * @param weight    Softmax probability for this KV position.
         * @param head_dim  Number of dimensions per head.
         * @param use_avx512 True if AVX-512 is available at runtime.
         */
        static void accum_weighted_v_scalar(float *out, const float *v, float weight, int head_dim)
        {
            for (int d = 0; d < head_dim; ++d)
            {
                out[d] += weight * v[d];
            }
        }

#if defined(__AVX2__)
        static void accum_weighted_v_avx2(float *out, const float *v, float weight, int head_dim)
        {
            __m256 w = _mm256_set1_ps(weight);
            int d = 0;
            for (; d + 7 < head_dim; d += 8)
            {
                __m256 o = _mm256_loadu_ps(out + d);
                __m256 vv = _mm256_loadu_ps(v + d);
                o = _mm256_fmadd_ps(vv, w, o);
                _mm256_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
                out[d] += weight * v[d];
        }
#endif

#if defined(__AVX512F__)
        static void accum_weighted_v_avx512(float *out, const float *v, float weight, int head_dim)
        {
            __m512 w = _mm512_set1_ps(weight);
            int d = 0;
            for (; d + 15 < head_dim; d += 16)
            {
                __m512 o = _mm512_loadu_ps(out + d);
                __m512 vv = _mm512_loadu_ps(v + d);
                o = _mm512_fmadd_ps(vv, w, o);
                _mm512_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
            {
                out[d] += weight * v[d];
            }
        }
#endif

        static void accum_weighted_v(float *out, const float *v, float weight, int head_dim, bool use_avx512)
        {
            (void)use_avx512;
            switch (activeISALevel())
            {
#if defined(__AVX512F__)
            case ISALevel::AVX512:
                accum_weighted_v_avx512(out, v, weight, head_dim);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                accum_weighted_v_avx2(out, v, weight, head_dim);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                native_cache_accumulate<cpu::neon_attention::Storage::FP32,1>(out,{v},{weight},head_dim);return;
            }
#endif
            case ISALevel::Scalar:
                accum_weighted_v_scalar(out, v, weight, head_dim);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention accum_weighted_v received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief Batched 4-row FP32 V accumulation with single output load/store.
         *
         * Accumulates 4 weighted V vectors into out in one pass, saving ~60%
         * of L1 traffic vs calling accum_weighted_v four times.
         */
        // ---- FP32 4-row V-accumulation: named implementations ----

        static inline void accum_weighted_v_4row_scalar(
            float *__restrict out,
            const float *v0, float w0,
            const float *v1, float w1,
            const float *v2, float w2,
            const float *v3, float w3,
            int head_dim)
        {
            for (int d = 0; d < head_dim; ++d)
            {
                out[d] += w0 * v0[d] + w1 * v1[d] + w2 * v2[d] + w3 * v3[d];
            }
        }

#if defined(__AVX2__)
        [[gnu::noinline]] static void accum_weighted_v_4row_avx2(
            float *__restrict out,
            const float *v0, float w0,
            const float *v1, float w1,
            const float *v2, float w2,
            const float *v3, float w3,
            int head_dim)
        {
            const __m256 vw0 = _mm256_set1_ps(w0);
            const __m256 vw1 = _mm256_set1_ps(w1);
            const __m256 vw2 = _mm256_set1_ps(w2);
            const __m256 vw3 = _mm256_set1_ps(w3);
            int d = 0;
            for (; d + 15 < head_dim; d += 16)
            {
                __m256 oA = _mm256_loadu_ps(out + d);
                __m256 oB = _mm256_loadu_ps(out + d + 8);
                oA = _mm256_fmadd_ps(_mm256_loadu_ps(v0 + d), vw0, oA);
                oB = _mm256_fmadd_ps(_mm256_loadu_ps(v0 + d + 8), vw0, oB);
                oA = _mm256_fmadd_ps(_mm256_loadu_ps(v1 + d), vw1, oA);
                oB = _mm256_fmadd_ps(_mm256_loadu_ps(v1 + d + 8), vw1, oB);
                oA = _mm256_fmadd_ps(_mm256_loadu_ps(v2 + d), vw2, oA);
                oB = _mm256_fmadd_ps(_mm256_loadu_ps(v2 + d + 8), vw2, oB);
                oA = _mm256_fmadd_ps(_mm256_loadu_ps(v3 + d), vw3, oA);
                oB = _mm256_fmadd_ps(_mm256_loadu_ps(v3 + d + 8), vw3, oB);
                _mm256_storeu_ps(out + d, oA);
                _mm256_storeu_ps(out + d + 8, oB);
            }
            for (; d + 7 < head_dim; d += 8)
            {
                __m256 o = _mm256_loadu_ps(out + d);
                o = _mm256_fmadd_ps(_mm256_loadu_ps(v0 + d), vw0, o);
                o = _mm256_fmadd_ps(_mm256_loadu_ps(v1 + d), vw1, o);
                o = _mm256_fmadd_ps(_mm256_loadu_ps(v2 + d), vw2, o);
                o = _mm256_fmadd_ps(_mm256_loadu_ps(v3 + d), vw3, o);
                _mm256_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
                out[d] += w0 * v0[d] + w1 * v1[d] + w2 * v2[d] + w3 * v3[d];
        }
#endif

#if defined(__AVX512F__)
        [[gnu::noinline]] static void accum_weighted_v_4row_avx512(
            float *__restrict out,
            const float *v0, float w0,
            const float *v1, float w1,
            const float *v2, float w2,
            const float *v3, float w3,
            int head_dim)
        {
            const __m512 vw0 = _mm512_set1_ps(w0);
            const __m512 vw1 = _mm512_set1_ps(w1);
            const __m512 vw2 = _mm512_set1_ps(w2);
            const __m512 vw3 = _mm512_set1_ps(w3);
            int d = 0;
            for (; d + 31 < head_dim; d += 32)
            {
                __m512 oA = _mm512_loadu_ps(out + d);
                __m512 oB = _mm512_loadu_ps(out + d + 16);
                oA = _mm512_fmadd_ps(_mm512_loadu_ps(v0 + d), vw0, oA);
                oB = _mm512_fmadd_ps(_mm512_loadu_ps(v0 + d + 16), vw0, oB);
                oA = _mm512_fmadd_ps(_mm512_loadu_ps(v1 + d), vw1, oA);
                oB = _mm512_fmadd_ps(_mm512_loadu_ps(v1 + d + 16), vw1, oB);
                oA = _mm512_fmadd_ps(_mm512_loadu_ps(v2 + d), vw2, oA);
                oB = _mm512_fmadd_ps(_mm512_loadu_ps(v2 + d + 16), vw2, oB);
                oA = _mm512_fmadd_ps(_mm512_loadu_ps(v3 + d), vw3, oA);
                oB = _mm512_fmadd_ps(_mm512_loadu_ps(v3 + d + 16), vw3, oB);
                _mm512_storeu_ps(out + d, oA);
                _mm512_storeu_ps(out + d + 16, oB);
            }
            for (; d + 15 < head_dim; d += 16)
            {
                __m512 o = _mm512_loadu_ps(out + d);
                o = _mm512_fmadd_ps(_mm512_loadu_ps(v0 + d), vw0, o);
                o = _mm512_fmadd_ps(_mm512_loadu_ps(v1 + d), vw1, o);
                o = _mm512_fmadd_ps(_mm512_loadu_ps(v2 + d), vw2, o);
                o = _mm512_fmadd_ps(_mm512_loadu_ps(v3 + d), vw3, o);
                _mm512_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
            {
                out[d] += w0 * v0[d] + w1 * v1[d] + w2 * v2[d] + w3 * v3[d];
            }
        }
#endif

        static void accum_weighted_v_4row(
            float *__restrict out,
            const float *v0, float w0,
            const float *v1, float w1,
            const float *v2, float w2,
            const float *v3, float w3,
            int head_dim)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__)
            case ISALevel::AVX512:
                accum_weighted_v_4row_avx512(out, v0, w0, v1, w1, v2, w2, v3, w3, head_dim);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                accum_weighted_v_4row_avx2(out, v0, w0, v1, w1, v2, w2, v3, w3, head_dim);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                native_cache_accumulate<cpu::neon_attention::Storage::FP32,4>(out,{v0,v1,v2,v3},{w0,w1,w2,w3},head_dim);return;
            }
#endif
            case ISALevel::Scalar:
                accum_weighted_v_4row_scalar(out, v0, w0, v1, w1, v2, w2, v3, w3, head_dim);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention accum_weighted_v_4row received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief Multiply every element of `out` by a scalar `alpha`.
         *
         * Used during online softmax to rescale the running accumulator when a
         * new tile's maximum exceeds the previous running maximum:
         *   `out[d] *= exp(old_max − new_max)`
         *
         * @param out        Vector to scale in-place, length `head_dim`.
         * @param alpha      Scalar multiplier.
         * @param head_dim   Vector length.
         * @param use_avx512 True if AVX-512 is available at runtime.
         */
        static void scale_vec_scalar(float *out, float alpha, int head_dim)
        {
            for (int d = 0; d < head_dim; ++d)
            {
                out[d] *= alpha;
            }
        }

#if defined(__AVX2__)
        static void scale_vec_avx2(float *out, float alpha, int head_dim)
        {
            __m256 a = _mm256_set1_ps(alpha);
            int d = 0;
            for (; d + 7 < head_dim; d += 8)
            {
                __m256 o = _mm256_loadu_ps(out + d);
                o = _mm256_mul_ps(o, a);
                _mm256_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
                out[d] *= alpha;
        }
#endif

#if defined(__AVX512F__)
        static void scale_vec_avx512(float *out, float alpha, int head_dim)
        {
            __m512 a = _mm512_set1_ps(alpha);
            int d = 0;
            for (; d + 15 < head_dim; d += 16)
            {
                __m512 o = _mm512_loadu_ps(out + d);
                o = _mm512_mul_ps(o, a);
                _mm512_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
            {
                out[d] *= alpha;
            }
        }
#endif

        static void scale_vec(float *out, float alpha, int head_dim, bool use_avx512)
        {
            (void)use_avx512;
            switch (activeISALevel())
            {
#if defined(__AVX512F__)
            case ISALevel::AVX512:
                scale_vec_avx512(out, alpha, head_dim);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                scale_vec_avx2(out, alpha, head_dim);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                primitives::vec_scale(out,alpha,head_dim);return;
            }
#endif
            case ISALevel::Scalar:
                scale_vec_scalar(out, alpha, head_dim);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention scale_vec received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief Divide every element of `out` by `denom`.  No-op if denom ≤ 0.
         *
         * Called once at the end of the online softmax for each (head, query)
         * pair to normalise the accumulated output by the softmax denominator.
         *
         * @param out        Vector to normalise in-place.
         * @param denom      Softmax denominator (sum of exp(scores − max)).
         * @param head_dim   Vector length.
         * @param use_avx512 True if AVX-512 is available at runtime.
         */
        static void div_vec(float *out, float denom, int head_dim, bool use_avx512)
        {
            // Guard against division by zero or negative denominators which
            // can occur when all scores were -infinity (completely masked).
            if (denom <= 0.0f)
            {
                return;
            }
            scale_vec(out, 1.0f / denom, head_dim, use_avx512);
        }

        // -----------------------------------------------------------------
        // I16/I12 query quantisation for native Q16 K/V attention
        // -----------------------------------------------------------------
        // These routines quantise FP32 rows into 16-bit integers using an
        // absmax scheme with a configurable `qmax` (typically 2047, giving
        // ~12 effective bits).  The resulting integers can be fed into the
        // native Q16 cache rows below for high-throughput QK scoring. K/V are
        // never repacked: decode, grouped verification, and prefill all read
        // the same cache bytes and use the same fixed arithmetic order.
        // -----------------------------------------------------------------

        /**
         * @brief Quantise a single FP32 row to int16 using absmax scaling.
         *
         * 1. Find the absolute maximum of the row.
         * 2. Compute `scale = max_abs / qmax`.
         * 3. Quantise each element: `dst[i] = round(src[i] / scale)`.
         *
         * @param src   Source FP32 vector, length `n`.
         * @param dst   Destination int16 vector, length `n`.
         * @param n     Number of elements.
         * @param qmax  Maximum quantised value (e.g. 2047 for "I12").
         * @return The absmax scale factor.  Multiply `(int_dot * scale_q * scale_k)`
         *         to recover the approximate FP32 dot product.
         */
        static float quantize_row_i16_i12_scalar(const float *src, int16_t *dst, int n, int qmax)
        {
            float max_abs = 0.0f;
            for (int i = 0; i < n; ++i)
                max_abs = std::max(max_abs, std::abs(src[i]));

            if (max_abs <= 1e-12f)
            {
                std::memset(dst, 0, static_cast<size_t>(n) * sizeof(int16_t));
                return 0.0f;
            }

            const float scale = max_abs / static_cast<float>(qmax);
            const float inv_scale = 1.0f / scale;
            for (int i = 0; i < n; ++i)
            {
                const int q = static_cast<int>(std::lrint(src[i] * inv_scale));
                dst[i] = static_cast<int16_t>(std::max(-qmax, std::min(q, qmax)));
            }
            return scale;
        }

#if defined(__AVX2__)
        static float quantize_row_i16_i12_avx2(const float *src, int16_t *dst, int n, int qmax)
        {
            // AVX2 Pass 1: absmax using 8-wide vectors
            const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
            __m256 vmax = _mm256_setzero_ps();
            int i = 0;
            for (; i + 7 < n; i += 8)
            {
                const __m256 v = _mm256_loadu_ps(src + i);
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, abs_mask));
            }
            // Horizontal max: 8 → 4 → 2 → 1
            __m128 hi4 = _mm256_extractf128_ps(vmax, 1);
            __m128 lo4 = _mm256_castps256_ps128(vmax);
            lo4 = _mm_max_ps(lo4, hi4);
            __m128 shuf = _mm_movehdup_ps(lo4);
            lo4 = _mm_max_ps(lo4, shuf);
            shuf = _mm_movehl_ps(shuf, lo4);
            lo4 = _mm_max_ss(lo4, shuf);
            float max_abs = _mm_cvtss_f32(lo4);
            for (; i < n; ++i)
                max_abs = std::max(max_abs, std::abs(src[i]));

            if (max_abs <= 1e-12f)
            {
                std::memset(dst, 0, static_cast<size_t>(n) * sizeof(int16_t));
                return 0.0f;
            }

            // AVX2 Pass 2: quantize 8 at a time, pack i32→i16
            const float scale = max_abs / static_cast<float>(qmax);
            const float inv_scale = 1.0f / scale;
            const __m256 v_inv = _mm256_set1_ps(inv_scale);
            const __m256i v_hi = _mm256_set1_epi32(qmax);
            const __m256i v_lo = _mm256_set1_epi32(-qmax);
            i = 0;
            for (; i + 7 < n; i += 8)
            {
                const __m256 v = _mm256_loadu_ps(src + i);
                __m256i i32 = _mm256_cvtps_epi32(_mm256_mul_ps(v, v_inv));
                i32 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, i32));
                const __m128i packed = _mm_packs_epi32(
                    _mm256_castsi256_si128(i32),
                    _mm256_extracti128_si256(i32, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                                 packed);
            }
            for (; i < n; ++i)
            {
                const int q = static_cast<int>(std::lrint(src[i] * inv_scale));
                dst[i] = static_cast<int16_t>(std::max(-qmax, std::min(q, qmax)));
            }
            return scale;
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
        static float quantize_row_i16_i12_avx512(const float *src, int16_t *dst, int n, int qmax)
        {
            // Pass 1: vectorized absmax
            const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
            __m512 vmax = _mm512_setzero_ps();
            int i = 0;
            for (; i + 15 < n; i += 16)
            {
                const __m512 v = _mm512_loadu_ps(src + i);
                const __m512 va = _mm512_castsi512_ps(
                    _mm512_and_epi32(_mm512_castps_si512(v), abs_mask));
                vmax = _mm512_max_ps(vmax, va);
            }
            float max_abs = _mm512_reduce_max_ps(vmax);
            for (; i < n; ++i)
                max_abs = std::max(max_abs, std::abs(src[i]));

            if (max_abs <= 1e-12f)
            {
                std::memset(dst, 0, static_cast<size_t>(n) * sizeof(int16_t));
                return 0.0f;
            }

            // Pass 2: vectorized quantize (cvtps_epi32 uses round-to-nearest-even)
            const float scale = max_abs / static_cast<float>(qmax);
            const float inv_scale = 1.0f / scale;
            const __m512 v_inv = _mm512_set1_ps(inv_scale);
            const __m512i v_hi = _mm512_set1_epi32(qmax);
            const __m512i v_lo = _mm512_set1_epi32(-qmax);
            i = 0;
            for (; i + 15 < n; i += 16)
            {
                const __m512 v = _mm512_loadu_ps(src + i);
                __m512i i32 = _mm512_cvtps_epi32(_mm512_mul_ps(v, v_inv));
                i32 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, i32));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i),
                                    _mm512_cvtsepi32_epi16(i32));
            }
            for (; i < n; ++i)
            {
                const int q = static_cast<int>(std::lrint(src[i] * inv_scale));
                dst[i] = static_cast<int16_t>(std::max(-qmax, std::min(q, qmax)));
            }
            return scale;
        }
#endif

        static float quantize_row_i16_i12(const float *src, int16_t *dst, int n, int qmax)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512BW__)
            case ISALevel::AVX512:
                return quantize_row_i16_i12_avx512(src, dst, n, qmax);
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                return quantize_row_i16_i12_avx2(src, dst, n, qmax);
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                if(n<0)throw std::invalid_argument("CPU native query width is negative");
                return cpu::neon_attention::quantizeQuery(cpu::neon_attention::originalRows<float,1>({src},n)[0],{dst,std::size_t(n)},qmax);
            }
#endif
            case ISALevel::Scalar:
                return quantize_row_i16_i12_scalar(src, dst, n, qmax);
            default:
                LLAMINAR_UNREACHABLE("CPU attention quantize_row_i16_i12 received an uncompiled or foreign ISA");
            }
        }

        // -----------------------------------------------------------------
        // Integer dot-product routines (I16 × I16 → I32)
        // -----------------------------------------------------------------
        // These compute `Σ a[i]*b[i]` entirely in integer arithmetic.
        // The VNNI variants use the AVX-512 VPDPWSSD instruction which
        // performs 32 × (int16 × int16) → int32 accumulate per cycle.
        // -----------------------------------------------------------------

        /**
         * @brief Scalar int16 dot product (fallback, no SIMD).
         */
        static int32_t dot_i16_i16_i32_scalar(const int16_t *a, const int16_t *b, int n)
        {
            int32_t sum = 0;
            for (int i = 0; i < n; ++i)
            {
                sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
            }
            return sum;
        }

        /**
         * @brief VNNI-accelerated int16 dot product.
         *
         * Uses `_mm512_dpwssd_epi32` which computes 32 int16 multiply-adds
         * per instruction.  Tail elements are handled by scalar code.
         */
        static int32_t dot_i16_i16_i32_vnni(const int16_t *a, const int16_t *b, int n)
        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
            __m512i acc = _mm512_setzero_si512();
            int i = 0;
            for (; i + 31 < n; i += 32)
            {
                const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void *>(a + i));
                const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void *>(b + i));
                acc = _mm512_dpwssd_epi32(acc, va, vb);
            }

            alignas(64) int32_t lanes[16];
            _mm512_store_si512(reinterpret_cast<void *>(lanes), acc);
            int32_t sum = 0;
            for (int lane = 0; lane < 16; ++lane)
            {
                sum += lanes[lane];
            }

            for (; i < n; ++i)
            {
                sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
            }
            return sum;
#else
            return dot_i16_i16_i32_scalar(a, b, n);
#endif
        }

        /** @brief Runtime dispatch: i16 dot product. */
        static int32_t dot_i16_i16_i32(const int16_t *a, const int16_t *b, int n,
            [[maybe_unused]] const cpu::Q16ReductionBound &bound)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
            case ISALevel::AVX512:
                return dot_i16_i16_i32_vnni(a, b, n);
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                return dot_i16_i16_i32_avx2(a, b, n);
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                return cpu::neon_attention::AdmittedRows::integerDotRows<1>(bound,a,{b},n)[0];
            }
#endif
            case ISALevel::Scalar:
                return dot_i16_i16_i32_scalar(a, b, n);
            default:
                LLAMINAR_UNREACHABLE("CPU attention dot_i16_i16_i32 received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief AVX2 int16 dot product using madd (i16×i16→i32 pairs).
         *
         * Uses `_mm256_madd_epi16` which computes adjacent pairs:
         * acc[k] += a[2k]*b[2k] + a[2k+1]*b[2k+1] for 8 output i32s.
         */
        #if defined(__AVX2__)
        static int32_t dot_i16_i16_i32_avx2(const int16_t *a, const int16_t *b, int n)
        {
            __m256i acc = _mm256_setzero_si256();
            int i = 0;
            for (; i + 15 < n; i += 16)
            {
                const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
                const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
            }
            // Horizontal sum
            __m128i lo = _mm256_castsi256_si128(acc);
            __m128i hi = _mm256_extracti128_si256(acc, 1);
            lo = _mm_add_epi32(lo, hi);
            lo = _mm_hadd_epi32(lo, lo);
            lo = _mm_hadd_epi32(lo, lo);
            int32_t sum = _mm_extract_epi32(lo, 0);
            for (; i < n; ++i)
                sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
            return sum;
        }
#endif

        /**
         * @brief Dual-row VNNI dot product:  `out0 = q·k0` and `out1 = q·k1`.
         *
         * Computes two dot-products against two separate K rows in a single
         * pass over the Q vector, exploiting instruction-level parallelism.
         * The inner loop is unrolled 2× (64 elements / iteration) for ILP.
         */
        static void dot_i16_i16_i32_vnni_2row_scalar(
            const int16_t *q,
            const int16_t *k0,
            const int16_t *k1,
            int n,
            int32_t &out0,
            int32_t &out1)
        {
            out0 = dot_i16_i16_i32_scalar(q, k0, n);
            out1 = dot_i16_i16_i32_scalar(q, k1, n);
        }

#if defined(__AVX2__)
        static void dot_i16_i16_i32_vnni_2row_avx2(
            const int16_t *q,
            const int16_t *k0,
            const int16_t *k1,
            int n,
            int32_t &out0,
            int32_t &out1)
        {
            __m256i a0 = _mm256_setzero_si256();
            __m256i a1 = _mm256_setzero_si256();
            int i = 0;
            for (; i + 15 < n; i += 16)
            {
                const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + i));
                const __m256i k0v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k0 + i));
                const __m256i k1v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k1 + i));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(qv, k0v));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(qv, k1v));
            }
            // Horizontal sums
            auto hsum = [](const __m256i &v) -> int32_t
            {
                __m128i lo = _mm256_castsi256_si128(v);
                __m128i hi = _mm256_extracti128_si256(v, 1);
                lo = _mm_add_epi32(lo, hi);
                lo = _mm_hadd_epi32(lo, lo);
                lo = _mm_hadd_epi32(lo, lo);
                return _mm_extract_epi32(lo, 0);
            };
            int32_t sum0 = hsum(a0);
            int32_t sum1 = hsum(a1);
            for (; i < n; ++i)
            {
                const int32_t qv = static_cast<int32_t>(q[i]);
                sum0 += qv * static_cast<int32_t>(k0[i]);
                sum1 += qv * static_cast<int32_t>(k1[i]);
            }
            out0 = sum0;
            out1 = sum1;
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__)
        [[gnu::noinline]] static void dot_i16_i16_i32_vnni_2row_avx512(
            const int16_t *q,
            const int16_t *k0,
            const int16_t *k1,
            int n,
            int32_t &out0,
            int32_t &out1)
        {
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();

            int i = 0;
            for (; i + 63 < n; i += 64)
            {
                const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void *>(q + i));
                const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void *>(q + i + 32));

                const __m512i k00 = _mm512_loadu_si512(reinterpret_cast<const void *>(k0 + i));
                const __m512i k01 = _mm512_loadu_si512(reinterpret_cast<const void *>(k0 + i + 32));
                const __m512i k10 = _mm512_loadu_si512(reinterpret_cast<const void *>(k1 + i));
                const __m512i k11 = _mm512_loadu_si512(reinterpret_cast<const void *>(k1 + i + 32));

                acc0 = _mm512_dpwssd_epi32(acc0, q0, k00);
                acc0 = _mm512_dpwssd_epi32(acc0, q1, k01);
                acc1 = _mm512_dpwssd_epi32(acc1, q0, k10);
                acc1 = _mm512_dpwssd_epi32(acc1, q1, k11);
            }

            for (; i + 31 < n; i += 32)
            {
                const __m512i qv = _mm512_loadu_si512(reinterpret_cast<const void *>(q + i));
                const __m512i k0v = _mm512_loadu_si512(reinterpret_cast<const void *>(k0 + i));
                const __m512i k1v = _mm512_loadu_si512(reinterpret_cast<const void *>(k1 + i));
                acc0 = _mm512_dpwssd_epi32(acc0, qv, k0v);
                acc1 = _mm512_dpwssd_epi32(acc1, qv, k1v);
            }

            alignas(64) int32_t lanes0[16];
            alignas(64) int32_t lanes1[16];
            _mm512_store_si512(reinterpret_cast<void *>(lanes0), acc0);
            _mm512_store_si512(reinterpret_cast<void *>(lanes1), acc1);

            int32_t sum0 = 0;
            int32_t sum1 = 0;
            for (int lane = 0; lane < 16; ++lane)
            {
                sum0 += lanes0[lane];
                sum1 += lanes1[lane];
            }

            for (; i < n; ++i)
            {
                const int32_t qv = static_cast<int32_t>(q[i]);
                sum0 += qv * static_cast<int32_t>(k0[i]);
                sum1 += qv * static_cast<int32_t>(k1[i]);
            }

            out0 = sum0;
            out1 = sum1;
        }
#endif

        static void dot_i16_i16_i32_vnni_2row(
            const int16_t *q,
            const int16_t *k0,
            const int16_t *k1,
            int n,
            int32_t &out0,
            int32_t &out1,
            [[maybe_unused]] const cpu::Q16ReductionBound &bound)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
            case ISALevel::AVX512:
                dot_i16_i16_i32_vnni_2row_avx512(q, k0, k1, n, out0, out1);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                dot_i16_i16_i32_vnni_2row_avx2(q, k0, k1, n, out0, out1);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                const auto result=cpu::neon_attention::AdmittedRows::integerDotRows<2>(bound,q,{k0,k1},n);
                out0=result[0];out1=result[1];return;
            }
#endif
            case ISALevel::Scalar:
                dot_i16_i16_i32_vnni_2row_scalar(q, k0, k1, n, out0, out1);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention dot_i16_i16_i32_vnni_2row received an uncompiled or foreign ISA");
            }
        }

    public:
        // Named implementations are public for direct parity testing.
        // Use the dispatch functions (dot_i16_i16_i32_vnni_*) for production code.

        /**
         * @brief 4-row VNNI dot product against separate (non-packed) K rows.
         *
         * Computes four independent int16 dot products in a single pass over
         * the Q vector, exploiting ILP across four accumulator chains.
         * Each K row remains at its native cache address. The Q16_1 decode and
         * grouped-verifier paths use this layout directly, avoiding a
         * transient repack while retaining four independent accumulators.
         *
         * @param q   Quantised query vector, length `n`.
         * @param k0  First K row (int16), length `n`.
         * @param k1  Second K row (int16), length `n`.
         * @param k2  Third K row (int16), length `n`.
         * @param k3  Fourth K row (int16), length `n`.
         * @param n   Number of elements.
         * @param out0-out3  (out) Int32 dot products.
         */
        // ---- 4-row separate: named implementations ----

        [[gnu::noinline]] static void dot_4row_separate_scalar(
            const int16_t *q, const int16_t *k0, const int16_t *k1,
            const int16_t *k2, const int16_t *k3, int n,
            int32_t &out0, int32_t &out1, int32_t &out2, int32_t &out3)
        {
            out0 = dot_i16_i16_i32_scalar(q, k0, n);
            out1 = dot_i16_i16_i32_scalar(q, k1, n);
            out2 = dot_i16_i16_i32_scalar(q, k2, n);
            out3 = dot_i16_i16_i32_scalar(q, k3, n);
        }

#if defined(__AVX2__)
        [[gnu::noinline]] static void dot_4row_separate_avx2(
            const int16_t *q, const int16_t *k0, const int16_t *k1,
            const int16_t *k2, const int16_t *k3, int n,
            int32_t &out0, int32_t &out1, int32_t &out2, int32_t &out3)
        {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            int i = 0;
            for (; i + 15 < n; i += 16)
            {
                const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + i));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(qv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k0 + i))));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(qv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k1 + i))));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(qv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k2 + i))));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(qv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(k3 + i))));
            }
            auto hsum = [](const __m256i &v) -> int32_t
            {
                __m128i lo = _mm256_castsi256_si128(v);
                __m128i hi = _mm256_extracti128_si256(v, 1);
                lo = _mm_add_epi32(lo, hi);
                lo = _mm_hadd_epi32(lo, lo);
                lo = _mm_hadd_epi32(lo, lo);
                return _mm_extract_epi32(lo, 0);
            };
            out0 = hsum(a0);
            out1 = hsum(a1);
            out2 = hsum(a2);
            out3 = hsum(a3);
            for (; i < n; ++i)
            {
                const int32_t qv = static_cast<int32_t>(q[i]);
                out0 += qv * static_cast<int32_t>(k0[i]);
                out1 += qv * static_cast<int32_t>(k1[i]);
                out2 += qv * static_cast<int32_t>(k2[i]);
                out3 += qv * static_cast<int32_t>(k3[i]);
            }
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__)
        [[gnu::noinline]] static void dot_4row_separate_avx512(
            const int16_t *q, const int16_t *k0, const int16_t *k1,
            const int16_t *k2, const int16_t *k3, int n,
            int32_t &out0, int32_t &out1, int32_t &out2, int32_t &out3)
        {
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512();
            __m512i acc3 = _mm512_setzero_si512();

            int i = 0;
            for (; i + 63 < n; i += 64)
            {
                const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void *>(q + i));
                const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void *>(q + i + 32));
                acc0 = _mm512_dpwssd_epi32(acc0, q0, _mm512_loadu_si512(reinterpret_cast<const void *>(k0 + i)));
                acc0 = _mm512_dpwssd_epi32(acc0, q1, _mm512_loadu_si512(reinterpret_cast<const void *>(k0 + i + 32)));
                acc1 = _mm512_dpwssd_epi32(acc1, q0, _mm512_loadu_si512(reinterpret_cast<const void *>(k1 + i)));
                acc1 = _mm512_dpwssd_epi32(acc1, q1, _mm512_loadu_si512(reinterpret_cast<const void *>(k1 + i + 32)));
                acc2 = _mm512_dpwssd_epi32(acc2, q0, _mm512_loadu_si512(reinterpret_cast<const void *>(k2 + i)));
                acc2 = _mm512_dpwssd_epi32(acc2, q1, _mm512_loadu_si512(reinterpret_cast<const void *>(k2 + i + 32)));
                acc3 = _mm512_dpwssd_epi32(acc3, q0, _mm512_loadu_si512(reinterpret_cast<const void *>(k3 + i)));
                acc3 = _mm512_dpwssd_epi32(acc3, q1, _mm512_loadu_si512(reinterpret_cast<const void *>(k3 + i + 32)));
            }

            for (; i + 31 < n; i += 32)
            {
                const __m512i qv = _mm512_loadu_si512(reinterpret_cast<const void *>(q + i));
                acc0 = _mm512_dpwssd_epi32(acc0, qv, _mm512_loadu_si512(reinterpret_cast<const void *>(k0 + i)));
                acc1 = _mm512_dpwssd_epi32(acc1, qv, _mm512_loadu_si512(reinterpret_cast<const void *>(k1 + i)));
                acc2 = _mm512_dpwssd_epi32(acc2, qv, _mm512_loadu_si512(reinterpret_cast<const void *>(k2 + i)));
                acc3 = _mm512_dpwssd_epi32(acc3, qv, _mm512_loadu_si512(reinterpret_cast<const void *>(k3 + i)));
            }

            out0 = _mm512_reduce_add_epi32(acc0);
            out1 = _mm512_reduce_add_epi32(acc1);
            out2 = _mm512_reduce_add_epi32(acc2);
            out3 = _mm512_reduce_add_epi32(acc3);

            for (; i < n; ++i)
            {
                const int32_t qv = static_cast<int32_t>(q[i]);
                out0 += qv * static_cast<int32_t>(k0[i]);
                out1 += qv * static_cast<int32_t>(k1[i]);
                out2 += qv * static_cast<int32_t>(k2[i]);
                out3 += qv * static_cast<int32_t>(k3[i]);
            }
        }
#endif

        /** @brief Dispatch: 4-row dot against separate K rows. */
        static void dot_i16_i16_i32_vnni_4row(
            const int16_t *q, const int16_t *k0, const int16_t *k1,
            const int16_t *k2, const int16_t *k3, int n,
            int32_t &out0, int32_t &out1, int32_t &out2, int32_t &out3,
            [[maybe_unused]] const cpu::Q16ReductionBound &bound)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
            case ISALevel::AVX512:
                dot_4row_separate_avx512(q, k0, k1, k2, k3, n, out0, out1, out2, out3);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                dot_4row_separate_avx2(q, k0, k1, k2, k3, n, out0, out1, out2, out3);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                const auto result=cpu::neon_attention::AdmittedRows::integerDotRows<4>(bound,q,{k0,k1,k2,k3},n);
                out0=result[0];out1=result[1];out2=result[2];out3=result[3];return;
            }
#endif
            case ISALevel::Scalar:
                dot_4row_separate_scalar(q, k0, k1, k2, k3, n, out0, out1, out2, out3);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention dot_i16_i16_i32_vnni_4row received an uncompiled or foreign ISA");
            }
        }

    private:
        /**
         * @brief Maximum head width accepted by the stack-resident CPU FA2 scheduler.
         *
         * Every currently supported Qwen attention geometry is at most 256
         * elements wide. Keeping the row summaries in worker-local aligned
         * storage avoids allocation and false sharing in both physical modes.
         * A wider model must extend this compile-time contract and its totality
         * tests deliberately rather than entering a hidden heap path.
         */
        static constexpr int kMaximumAttentionHeadDim = 256;

        /** Visible K/V interval for one query row inside one physical tile. */
        struct CPUFA2VisibleTile
        {
            int begin = 0; ///< First visible K/V row, inclusive.
            int end = 0;   ///< Last visible K/V row, exclusive.

            /** @return True when this tile contributes to the attention row. */
            [[nodiscard]] constexpr bool empty() const noexcept
            {
                return begin >= end;
            }
        };

        /**
         * @brief Merge one unnormalised online-softmax summary in fixed order.
         *
         * Query-sequence execution and K/V-context execution both call this
         * exact routine for the same canonical partitions in ascending K/V
         * order. Their only difference is which worker produces a partition.
         * Consequently thread scheduling cannot alter reduction order or the
         * resulting bytes.
         *
         * @param destination Accumulated FP32 numerator, initialized to zero.
         * @param merged_m Running maximum for all prior partitions.
         * @param merged_l Running denominator for all prior partitions.
         * @param partial Numerator produced by the next partition.
         * @param partial_m Maximum produced by the next partition.
         * @param partial_l Denominator produced by the next partition.
         * @param head_dim Number of valid FP32 elements in each numerator.
         */
        static void mergeAttentionSummary(
            float *destination,
            float &merged_m,
            float &merged_l,
            const float *partial,
            float partial_m,
            float partial_l,
            int head_dim)
        {
            if (partial_l == 0.0f)
                return;

            const float new_m = std::max(merged_m, partial_m);
            const float destination_scale = std::isfinite(merged_m)
                                                ? std::exp(merged_m - new_m)
                                                : 0.0f;
            const float partial_scale = std::exp(partial_m - new_m);
#if defined(__AVX512F__)
            const __m512 vd = _mm512_set1_ps(destination_scale);
            const __m512 vp = _mm512_set1_ps(partial_scale);
            int d = 0;
            for (; d + 15 < head_dim; d += 16)
            {
                _mm512_storeu_ps(
                    destination + d,
                    _mm512_fmadd_ps(
                        vp,
                        _mm512_loadu_ps(partial + d),
                        _mm512_mul_ps(
                            vd,
                            _mm512_loadu_ps(destination + d))));
            }
            for (; d < head_dim; ++d)
            {
                destination[d] = destination[d] * destination_scale +
                                 partial[d] * partial_scale;
            }
#elif defined(__AVX2__)
            const __m256 vd = _mm256_set1_ps(destination_scale);
            const __m256 vp = _mm256_set1_ps(partial_scale);
            int d = 0;
            for (; d + 7 < head_dim; d += 8)
            {
                _mm256_storeu_ps(
                    destination + d,
                    _mm256_fmadd_ps(
                        vp,
                        _mm256_loadu_ps(partial + d),
                        _mm256_mul_ps(
                            vd,
                            _mm256_loadu_ps(destination + d))));
            }
            for (; d < head_dim; ++d)
            {
                destination[d] = destination[d] * destination_scale +
                                 partial[d] * partial_scale;
            }
#else
            for (int d = 0; d < head_dim; ++d)
            {
                destination[d] = destination[d] * destination_scale +
                                 partial[d] * partial_scale;
            }
#endif
            merged_l = merged_l * destination_scale +
                       partial_l * partial_scale;
            merged_m = new_m;
        }

        /**
         * @brief Evaluate one canonical summary through cache-sized K/V chunks.
         *
         * Physical tiling and floating-point arithmetic are intentionally
         * separate concepts. `arithmetic_begin` identifies the immutable
         * canonical score-array origin. `visible` is resolved once for the whole
         * canonical summary, then both QK and P@V visit that interval in chunks
         * of `physical_kv_tile` rows. Every compiled tile is a multiple of four,
         * so the format callbacks retain the same four-row vector groups and the
         * same scalar tail for every physical tile choice.
         *
         * The maximum is reduced over the complete canonical score array before
         * the numerator is scaled, and `partial_m`/`partial_l` are published only
         * after the complete P@V phase. Thus changing cache geometry cannot alter
         * online-softmax boundaries, reduction order, or result bytes.
         *
         * @tparam Scratch Format-specific worker-local row state.
         * @tparam ScoreTile Callback that writes scores and extends `block_max`.
         * @tparam AccumulateTile Callback that consumes scores and accumulates V.
         * @param row Logical `(query, head)` output-row index.
         * @param scratch Prepared format-specific row state.
         * @param arithmetic_begin First row of the canonical score array.
         * @param visible Complete visible interval inside this canonical summary.
         * @param head_dim Number of elements in the output accumulator.
         * @param physical_kv_tile Rows streamed through cache per callback.
         * @param score_tile Format-specific QK callback.
         * @param accumulate_tile Format-specific P@V callback.
         * @param scores Canonical score array with capacity for 256 rows.
         * @param partial Unnormalised canonical output numerator.
         * @param partial_m Canonical maximum, initialized to negative infinity.
         * @param partial_l Canonical denominator, initialized to zero.
         * @param profiling_enabled Whether phase timing is active.
         * @param qk_duration_ns Thread-local QK profiler accumulator.
         * @param v_duration_ns Thread-local P@V profiler accumulator.
         */
        template <typename Scratch,
                  typename ScoreTile,
                  typename AccumulateTile>
        static void evaluateCanonicalAttentionSummary(
            int row,
            const Scratch &scratch,
            int arithmetic_begin,
            CPUFA2VisibleTile visible,
            int head_dim,
            int physical_kv_tile,
            ScoreTile &score_tile,
            AccumulateTile &accumulate_tile,
            float *scores,
            float *partial,
            float &partial_m,
            float &partial_l,
            bool profiling_enabled,
            std::uint64_t &qk_duration_ns,
            std::uint64_t &v_duration_ns)
        {
            if (visible.empty())
                return;

            float block_max = -std::numeric_limits<float>::infinity();
            const auto qk_start = profiling_enabled
                                      ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
            for (int physical_begin = visible.begin;
                 physical_begin < visible.end;
                 physical_begin += physical_kv_tile)
            {
                const CPUFA2VisibleTile physical_visible{
                    .begin = physical_begin,
                    .end = std::min(
                        physical_begin + physical_kv_tile,
                        visible.end),
                };
                score_tile(
                    row,
                    scratch,
                    arithmetic_begin,
                    physical_visible,
                    scores,
                    block_max);
            }
            if (profiling_enabled)
            {
                qk_duration_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - qk_start)
                        .count());
            }

            const float new_m = std::max(partial_m, block_max);
            const float alpha = std::isfinite(partial_m)
                                    ? std::exp(partial_m - new_m)
                                    : 0.0f;
            scale_vec(
                partial,
                alpha,
                head_dim,
                cpu_supports_avx512());
            float new_l = partial_l * alpha;

            const auto v_start = profiling_enabled
                                     ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
            for (int physical_begin = visible.begin;
                 physical_begin < visible.end;
                 physical_begin += physical_kv_tile)
            {
                const CPUFA2VisibleTile physical_visible{
                    .begin = physical_begin,
                    .end = std::min(
                        physical_begin + physical_kv_tile,
                        visible.end),
                };
                accumulate_tile(
                    row,
                    scratch,
                    arithmetic_begin,
                    physical_visible,
                    scores,
                    new_m,
                    partial,
                    new_l);
            }
            if (profiling_enabled)
            {
                v_duration_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - v_start)
                        .count());
            }

            partial_m = new_m;
            partial_l = new_l;
        }

        /**
         * @brief Address canonical summaries in workspace or in worker-local chunk storage.
         *
         * Slot zero of a row carries the merged result and slots `[1, slots]`
         * hold one wave of producer summaries. Scores belong only to producer
         * slots, because merging reads summaries and never revisits scores.
         *
         * Context waves bind the invocation workspace and address rows by
         * output row. A query-owned chunk binds a worker's stack storage for
         * a contiguous range of one KV head's local rows; producers address it
         * through the same output rows, and `storageRow` maps them back to the
         * chunk. All extents use the live dimensions of this invocation.
         */
        struct CPUCanonicalWaveStorage
        {
            float *numerators;
            float *maxima;
            float *denominators;
            float *scores;
            std::size_t slots;
            std::size_t pitch;
            int query_heads = 0;      ///< Nonzero selects chunk-local addressing.
            int first_query_head = 0; ///< First local query head of the chunk's KV head.
            int heads_per_row = 0;    ///< Query heads of that KV head per query position.
            int first_local_row = 0;  ///< First local row owned by the chunk.

            /** @return Storage row of an output row in this binding. */
            std::size_t storageRow(int row) const noexcept
            {
                if (query_heads == 0) return static_cast<std::size_t>(row);
                return static_cast<std::size_t>((row / query_heads) * heads_per_row +
                    row % query_heads - first_query_head - first_local_row);
            }
            /** @return Row-local slot in each numerator and normalizer bank. */
            std::size_t index(int row, int slot) const noexcept
            {
                return storageRow(row) * (slots + 1) + slot;
            }
            /** @return Producer-private numerator or the carried output. */
            float *numerator(int row, int slot) const noexcept
            {
                return numerators + index(row, slot) * pitch;
            }
            /** @return Producer-private score array; slot must name a live producer. */
            float *spanScores(int row, int slot) const noexcept
            {
                return scores + (storageRow(row) * slots + slot - 1) *
                    cpu::fa2_policy::kCanonicalContextPartitionRows;
            }
        };

        /**
         * @brief Reset and produce one item's summaries, one KV head at a time.
         * @param traversal The live query-to-KV head mapping.
         * @param item Producer's span, KV heads and local-row interval.
         * @param slot Producer slot in the current wave.
         * @param storage Bound score and summary arrays.
         * @param query_rows Number of query sequence rows in the invocation.
         * @param query_heads Local query head count including any clipped GQA groups.
         * @param head_dim Live numerator width.
         * @param produceHead Process one KV head's `live` rows; `outputRow` maps
         *        a dense item-local index to the output row.
         *
         * A KV head's local rows are ordered `query_position * group + head`, so
         * a contiguous chunk visits every GQA head of a position before the next.
         */
        template <class ProduceHead>
        static void produceCanonicalHeadSummaries(
            const cpu::fa2_policy::CPUFA2KVTraversalPlan &traversal,
            const cpu::fa2_policy::CPUFA2KVTraversalItem &item, int slot,
            const CPUCanonicalWaveStorage &storage, int query_rows, int query_heads,
            int head_dim, ProduceHead &&produceHead)
        {
            for (int kv_head = item.first_head; kv_head < item.end_head; ++kv_head)
            {
                const auto heads = traversal.queriesFor(kv_head);
                const int count = heads.end - heads.first;
                if (count == 0) continue;
                const int rows = query_rows * count;
                const int first = std::clamp(item.first_row, 0, rows);
                const int live = std::clamp(item.end_row, first, rows) - first;
                if (live == 0) continue;
                const auto outputRow = [&](int local) {
                    const int head_row = first + local;
                    return (head_row / count) * query_heads + heads.first + head_row % count;
                };
                for (int local = 0; local < live; ++local)
                {
                    const int row = outputRow(local);
                    const auto index = storage.index(row, slot);
                    storage.maxima[index] = -std::numeric_limits<float>::infinity();
                    storage.denominators[index] = 0.0f;
                    std::fill_n(storage.numerator(row, slot), head_dim, 0.0f);
                }
                produceHead(kv_head, live, outputRow);
            }
        }

        /// Rows of one KV head prepared together for a shared tile traversal.
        static constexpr int kSharedTileRowBatch = cpu::fa2_policy::kCPUFA2MaximumQueryRowChunk;

        /**
         * @brief Summary destinations of one prepared row in the current producer slot.
         *
         * Resolved once per row and span, so the per-token callbacks perform no
         * row-to-storage division or modulus.
         */
        struct CPUCanonicalRowTarget
        {
            float *scores = nullptr;      ///< Span-relative scores of this row.
            float *maximum = nullptr;     ///< Running span maximum.
            float *numerator = nullptr;   ///< Unnormalised span numerator.
            float *denominator = nullptr; ///< Span denominator.
        };

        /**
         * @brief Visit one KV head's rows in bounded batches that share each K/V tile.
         * @tparam Scratch Codec row state, default-constructible.
         * @param first_token Inclusive canonical span start.
         * @param end_token Exclusive live span end.
         * @param live Rows of this KV head owned by the item.
         * @param slot Producer slot in `storage`.
         * @param storage Bound summaries.
         * @param outputRow Dense item-local index to output row.
         * @param prepare Codec row preparation `(row, scratch)`.
         * @param visible Row visibility `(row, first, end)` returning a CPUFA2VisibleTile.
         * @param batch Callback `(count, scratch, target, groups)` traversing the span once.
         *
         * Each row is prepared and its storage resolved once per span, never per
         * token group. A batch of at most kSharedTileRowBatch rows then reuses
         * every K/V tile it reads; later batches of the same head re-read the
         * span from private cache. Each row's arithmetic is unchanged.
         */
        template <class Scratch, class OutputRow, class Prepare, class Visible, class Batch>
        static void visitSharedTileRowBatches(int first_token, int end_token, int live, int slot,
            const CPUCanonicalWaveStorage &storage, const OutputRow &outputRow, const Prepare &prepare,
            const Visible &visible, Batch &&batch)
        {
            Scratch scratch[kSharedTileRowBatch];
            CPUCanonicalRowTarget target[kSharedTileRowBatch];
            cpu::fa2_policy::CPUFA2VisibleTokenGroups groups[kSharedTileRowBatch];
            // Running maxima and denominators stay worker-local for the span
            // and are published once: neighbouring slots of a row belong to
            // other workers, so updating them in place per group would
            // false-share one cache line. Same float operations, same order.
            float maxima[kSharedTileRowBatch];
            float denominators[kSharedTileRowBatch];
            for (int first = 0; first < live; first += kSharedTileRowBatch)
            {
                const int count = std::min(kSharedTileRowBatch, live - first);
                for (int local = 0; local < count; ++local)
                {
                    const int row = outputRow(first + local);
                    scratch[local] = Scratch{};
                    prepare(row, scratch[local]);
                    const auto index = storage.index(row, slot);
                    maxima[local] = storage.maxima[index];
                    denominators[local] = storage.denominators[index];
                    target[local] = {storage.spanScores(row, slot), &maxima[local],
                        storage.numerator(row, slot), &denominators[local]};
                    const auto span = visible(row, first_token, end_token);
                    groups[local] = {span.begin, span.end};
                }
                batch(count, scratch, target, groups);
                for (int local = 0; local < count; ++local)
                {
                    const auto index = storage.index(outputRow(first + local), slot);
                    storage.maxima[index] = maxima[local];
                    storage.denominators[index] = denominators[local];
                }
            }
        }

        /**
         * @brief Build the summary producer for a codec without a shared K/V tile path.
         * @tparam Scratch Worker-local, default-constructible codec row state.
         * @param traversal Query-to-KV head mapping shared with the scheduler.
         * @param query_rows Live query positions.
         * @param query_heads Local query heads.
         * @param head_dim Live numerator width.
         * @param kv_tile Physical tile width used for cache streaming.
         * @param prepare_row Codec row preparation.
         * @param visible_tile Causal/window bounds of one row inside a span.
         * @param score_tile Codec QK callback.
         * @param accumulate_tile Codec P@V callback.
         * @return Producer `(item, slot, storage, sample)` for both physical modes.
         *
         * Rows of an item are evaluated consecutively over the same canonical
         * span, so sibling GQA rows reuse its K/V while it remains in private
         * cache. Each row executes the original canonical summary unchanged.
         */
        template <class Scratch, class PrepareRow, class VisibleTile, class ScoreTile, class AccumulateTile>
        static auto rowwiseCanonicalSummaryProducer(const cpu::fa2_policy::CPUFA2KVTraversalPlan &traversal,
            int query_rows, int query_heads, int head_dim, int kv_tile, PrepareRow &prepare_row,
            VisibleTile &visible_tile, ScoreTile &score_tile, AccumulateTile &accumulate_tile)
        {
            return [&traversal, &prepare_row, &visible_tile, &score_tile, &accumulate_tile, query_rows, query_heads,
                    head_dim, kv_tile, profiling = KernelProfiler::isEnabled()](
                       const cpu::fa2_policy::CPUFA2KVTraversalItem &item, int slot,
                       const CPUCanonicalWaveStorage &storage, cpu::CPUWorkshareTiming::Counters &sample) {
                produceCanonicalHeadSummaries(traversal, item, slot, storage, query_rows, query_heads, head_dim,
                    [&](int, int live, const auto &outputRow) {
                        Scratch scratch{};
                        for (int local = 0; local < live; ++local)
                        {
                            const int row = outputRow(local);
                            prepare_row(row, scratch);
                            const auto index = storage.index(row, slot);
                            float partial_m = storage.maxima[index];
                            float partial_l = storage.denominators[index];
                            evaluateCanonicalAttentionSummary(row, scratch, item.first_token,
                                visible_tile(row, item.first_token, item.end_token), head_dim, kv_tile,
                                score_tile, accumulate_tile, storage.spanScores(row, slot),
                                storage.numerator(row, slot), partial_m, partial_l, profiling,
                                sample.qk_ns, sample.value_ns);
                            storage.maxima[index] = partial_m;
                            storage.denominators[index] = partial_l;
                        }
                    });
            };
        }

        /**
         * @brief Select K/V traversal from the row mapping every codec uses.
         * @param n_heads Local query heads in this invocation.
         * @param n_kv_heads K/V heads addressable by this participant.
         * @param head_start Global first local query head (consulted only with a global ratio).
         * @param gqa_n_rep Global query/KV ratio, or zero for the local ratio.
         * @param kv_len Live K/V rows.
         * @param key_head_bytes Native bytes of one key head row.
         * @param value_head_bytes Native bytes of one value head row.
         * @return Traversal ownership; empty for an unrepresentable mapping.
         *
         * Row preparation maps query head h to KV head
         * `(head_start + h) / gqa_n_rep` with a global ratio and
         * `h / (n_heads / n_kv_heads)` otherwise. The traversal uses the same
         * mapping, so each producer owns exactly the rows that read its heads.
         */
        static cpu::fa2_policy::CPUFA2KVTraversalPlan planKVTraversal(int n_heads, int n_kv_heads,
            int head_start, int gqa_n_rep, int kv_len, std::size_t key_head_bytes, std::size_t value_head_bytes)
        {
            if (n_heads <= 0 || n_kv_heads <= 0) return {};
            return cpu::fa2_policy::selectCPUFA2KVTraversal({
                .query_heads = n_heads, .kv_heads = n_kv_heads,
                .head_start = gqa_n_rep > 0 ? head_start : 0,
                .query_heads_per_kv = gqa_n_rep > 0 ? gqa_n_rep : n_heads / n_kv_heads,
                .kv_rows = kv_len, .workers = std::max(1, omp_get_max_threads()),
                .native_key_head_bytes = key_head_bytes, .native_value_head_bytes = value_head_bytes,
                .private_l2_bytes = cpu::fa2_policy::observedCPUFA2PolicyCache().private_l2_bytes});
        }

        /** @brief Context wave shape: spans in flight and row chunks per KV head. */
        struct CPUContextWaveShape
        {
            int slots = 0;      ///< Producer span slots per wave.
            int row_chunks = 1; ///< Disjoint row chunks of each KV head per span.
            int chunk_rows = 0; ///< Rows of one KV head per chunk.
        };

        /**
         * @brief Size one summary wave by traversal items within the bound workspace.
         * @param traversal Selected producer ownership.
         * @param plan Canonical plan; its slot count is the admitted minimum.
         * @param head_dim Live numerator width (validated by the caller).
         * @return Producer slots (never fewer than the plan's admitted slots) and row chunks.
         *
         * A KV-head or whole-span item carries several query rows, so the
         * plan's per-row slot count would leave most workers idle. First split
         * each head's rows only if spans and head groups alone cannot give
         * every worker an item (selectCPUFA2ContextRowChunks). Then put enough
         * spans in flight for `workers` items, within the bound buffers; the
         * admitted fewer-than-workers context wave always covers that. The
         * merge still consumes spans in ascending order, so neither choice
         * changes arithmetic.
         */
        [[nodiscard]] CPUContextWaveShape contextWaveShape(const cpu::fa2_policy::CPUFA2KVTraversalPlan &traversal,
            const cpu::fa2_policy::CPUFA2ParallelPlan &plan, int head_dim) const noexcept
        {
            const int team = std::max(1, omp_get_max_threads());
            const int query_rows = plan.output_rows / std::max(1, traversal.local_query_heads);
            const int rows_per_head =
                query_rows * std::min(traversal.query_heads_per_kv, traversal.local_query_heads);
            CPUContextWaveShape shape;
            shape.row_chunks = std::max(1, cpu::fa2_policy::selectCPUFA2ContextRowChunks(
                traversal.span_count, traversal.head_group_count, std::max(1, rows_per_head), team));
            shape.chunk_rows = (std::max(1, rows_per_head) + shape.row_chunks - 1) / shape.row_chunks;
            shape.row_chunks = (std::max(1, rows_per_head) + shape.chunk_rows - 1) / shape.chunk_rows;
            const auto workers = static_cast<std::size_t>(team);
            const auto groups = static_cast<std::size_t>(std::max(1, traversal.head_group_count)) *
                static_cast<std::size_t>(shape.row_chunks);
            const auto rows = static_cast<std::size_t>(std::max(1, plan.output_rows));
            const auto pitch = (static_cast<std::size_t>(head_dim) + 15u) & ~15u;
            std::size_t slots = std::min<std::size_t>(
                static_cast<std::size_t>(std::max(0, traversal.span_count)), (workers + groups - 1u) / groups);
            const std::size_t summaries =
                std::min({partial_output_capacity_ / pitch, partial_m_capacity_, partial_l_capacity_}) / rows;
            slots = std::min(slots, summaries > 0 ? summaries - 1u : 0u);
            slots = std::min(slots,
                canonical_score_capacity_ / cpu::fa2_policy::kCanonicalContextPartitionRows / rows);
            // An undersized binding keeps the plan's own count, so the capacity
            // checks still fail with their complete diagnostic.
            shape.slots = std::max(plan.context_partitions, static_cast<int>(slots));
            return shape;
        }

        /**
         * @brief Produce span summaries in bounded parallel waves over prebound workspace.
         * @param traversal Exact live span and KV-head geometry.
         * @param plan Admitted context-parallel plan.
         * @param shape Wave shape from contextWaveShape().
         * @param head_dim Number of live numerator coordinates.
         * @param produce Evaluate each assigned item and publish its row summaries.
         * @param finalize Normalize and write a merged output row using codec arithmetic.
         * @return False before output mutation if the binding cannot cover this invocation.
         *
         * A long context can contain thousands of canonical 256-row summaries,
         * but only enough producer slots to occupy the team are useful at once.
         * Each item owns a span, a disjoint set of KV heads and one chunk of
         * their rows, so those rows consume the span while its K/V is
         * cache-resident.
         * The producer barrier publishes a wave; a row-parallel reducer then
         * merges its slots in ascending K/V order before the next wave reuses
         * them. Workspace is bounded by the admitted slots, nothing allocates,
         * and the result does not depend on OpenMP scheduling order.
         */
        template <class Produce, class Finalize>
        bool executeContextSummaryWaves(const cpu::fa2_policy::CPUFA2KVTraversalPlan &traversal,
            const cpu::fa2_policy::CPUFA2ParallelPlan &plan, const CPUContextWaveShape &shape, int head_dim,
            Produce &produce, Finalize &finalize)
        {
            const int rows = plan.output_rows;
            const int slots = shape.slots;
            constexpr auto span = cpu::fa2_policy::kCanonicalContextPartitionRows;
            if (slots < plan.context_partitions || slots > traversal.span_count || shape.row_chunks <= 0 ||
                shape.chunk_rows <= 0)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid context summary wave width " << slots);
                return false;
            }
            if (!canonical_scores_ || static_cast<std::size_t>(rows) > canonical_score_capacity_ / span / slots)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Shared span score workspace cannot cover "
                          << rows << " output rows x " << slots << " producer slots x " << span
                          << " scores (bound elements: " << canonical_score_capacity_ << ')');
                return false;
            }
            const auto pitch = (static_cast<std::size_t>(head_dim) + 15u) & ~15u;
            const auto slots_per_row = static_cast<std::size_t>(slots) + 1u;
            if (static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max() / slots_per_row)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Shared span summary slot extent overflows");
                return false;
            }
            if (!hasContextSummaryCapacity(static_cast<std::size_t>(rows) * slots_per_row, pitch)) return false;
            const CPUCanonicalWaveStorage storage{
                partial_output_, partial_m_, partial_l_, canonical_scores_, static_cast<std::size_t>(slots), pitch};
            const auto groups = static_cast<std::uint64_t>(traversal.head_group_count);
            const auto chunks = static_cast<std::uint64_t>(shape.row_chunks);

            cpu::CPUWorkshareTiming timing(KernelProfiler::isEnabled());
            auto work = timing.worker([&](cpu::CPUWorkshareTiming::Counters &sample) {
#pragma omp for schedule(static)
                for (int row = 0; row < rows; ++row)
                {
                    const auto merged = storage.index(row, 0);
                    std::fill_n(storage.numerator(row, 0), head_dim, 0.0f);
                    storage.maxima[merged] = -std::numeric_limits<float>::infinity();
                    storage.denominators[merged] = 0.0f;
                }
                for (int first = 0; first < traversal.span_count;)
                {
                    const int count = std::min(slots, traversal.span_count - first);
                    const std::uint64_t items = static_cast<std::uint64_t>(count) * groups * chunks;
#pragma omp for schedule(static)
                    for (std::uint64_t item = 0; item < items; ++item)
                    {
                        // Item order is span-major, then head group, then row
                        // chunk. Each (row, span) summary has exactly one owner.
                        const std::uint64_t owner = item / chunks;
                        auto owned = traversal.item(static_cast<std::uint64_t>(first) * groups + owner);
                        const int chunk = static_cast<int>(item % chunks);
                        owned.first_row = chunk * shape.chunk_rows;
                        owned.end_row = owned.first_row + shape.chunk_rows;
                        produce(owned, static_cast<int>(owner / groups) + 1, storage, sample);
                    }
                    /* Producer `omp for` completion is the wave publication. */
#pragma omp for schedule(static)
                    for (int row = 0; row < rows; ++row)
                    {
                        const auto merged = storage.index(row, 0);
                        for (int slot = 1; slot <= count; ++slot)
                        {
                            const auto live = storage.index(row, slot);
                            mergeAttentionSummary(storage.numerator(row, 0), storage.maxima[merged],
                                storage.denominators[merged], storage.numerator(row, slot), storage.maxima[live],
                                storage.denominators[live], head_dim);
                        }
                    }
                    first += count;
                }
#pragma omp for schedule(static)
                for (int row = 0; row < rows; ++row)
                    finalize(row, storage.numerator(row, 0), storage.denominators[storage.index(row, 0)]);
            });
            OMP_WORKSHARE_REGION(work);
            timing.publish([](std::uint64_t qk, std::uint64_t value, int workers) {
                KernelProfiler::recordParallel(KernelType::ATTENTION_QK, qk, workers);
                KernelProfiler::recordParallel(KernelType::ATTENTION_V, value, workers);
            });
            return true;
        }

        /**
         * @brief Execute query-owned attention with each item carrying rows of one KV head.
         * @param traversal Query-to-KV head mapping and canonical span count.
         * @param query_rows Live query positions.
         * @param n_heads Local query heads.
         * @param kv_len Live K/V rows.
         * @param head_dim Live numerator width.
         * @param chunk Local rows per item from selectCPUFA2QueryRowChunk().
         * @param requested_threads Team width for a small standalone invocation.
         * @param produce Summary producer shared with context execution.
         * @param finalize Normalize and write a merged output row using codec arithmetic.
         * @return True after every row is produced and finalized.
         *
         * Items are numbered chunk-major across KV heads and distributed
         * cyclically, which balances a fresh causal prefill's triangular row
         * cost. Each item walks the canonical spans in ascending order, produces
         * its rows' summaries into worker-local storage and merges them in the
         * same order as every other physical mode. No workspace is required.
         */
        template <class Produce, class Finalize>
        bool executeQueryRowChunks(const cpu::fa2_policy::CPUFA2KVTraversalPlan &traversal, int query_rows,
            int n_heads, int kv_len, int head_dim, int chunk, int requested_threads, Produce &produce,
            Finalize &finalize)
        {
            constexpr int kChunk = cpu::fa2_policy::kCPUFA2MaximumQueryRowChunk;
            constexpr int span = cpu::fa2_policy::kCanonicalContextPartitionRows;
            const int heads = traversal.kv_head_end - traversal.first_kv_head;
            const int group = std::min(traversal.query_heads_per_kv, n_heads);
            if (chunk <= 0 || chunk > kChunk || heads <= 0 || group <= 0 ||
                query_rows > std::numeric_limits<int>::max() / group)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid query-row chunk geometry");
                return false;
            }
            const int chunks_per_head = (query_rows * group + chunk - 1) / chunk;
            if (chunks_per_head > std::numeric_limits<int>::max() / heads)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Query-row chunk count overflows");
                return false;
            }
            const int items = chunks_per_head * heads;
            const auto pitch = (static_cast<std::size_t>(head_dim) + 15u) & ~15u;

            cpu::CPUWorkshareTiming timing(KernelProfiler::isEnabled());
            auto work = timing.worker([&](cpu::CPUWorkshareTiming::Counters &sample) {
                // Slot zero carries each row's merged result and slot one the
                // span being produced. Scores exist only for the producer slot.
                alignas(64) float numerators[2 * kChunk * kMaximumAttentionHeadDim];
                alignas(64) float maxima[2 * kChunk];
                alignas(64) float denominators[2 * kChunk];
                alignas(64) float scores[kChunk * span];
#pragma omp for schedule(static, 1)
                for (int index = 0; index < items; ++index)
                {
                    const int kv_head = traversal.first_kv_head + index % heads;
                    const auto query_heads = traversal.queriesFor(kv_head);
                    const int count = query_heads.end - query_heads.first;
                    const int first_row = (index / heads) * chunk;
                    if (count == 0 || first_row >= query_rows * count) continue;
                    const int end_row = std::min(first_row + chunk, query_rows * count);
                    const CPUCanonicalWaveStorage storage{numerators, maxima, denominators, scores, 1u, pitch,
                        n_heads, query_heads.first, count, first_row};
                    const auto outputRow = [&](int head_row) {
                        return (head_row / count) * n_heads + query_heads.first + head_row % count;
                    };
                    for (int head_row = first_row; head_row < end_row; ++head_row)
                    {
                        const int row = outputRow(head_row);
                        std::fill_n(storage.numerator(row, 0), head_dim, 0.0f);
                        storage.maxima[storage.index(row, 0)] = -std::numeric_limits<float>::infinity();
                        storage.denominators[storage.index(row, 0)] = 0.0f;
                    }
                    for (int span_index = 0; span_index < traversal.span_count; ++span_index)
                    {
                        const int first_token = span_index * span;
                        produce(cpu::fa2_policy::CPUFA2KVTraversalItem{kv_head, kv_head + 1, first_token,
                                    std::min(kv_len, first_token + span), first_row, end_row},
                            1, storage, sample);
                        for (int head_row = first_row; head_row < end_row; ++head_row)
                        {
                            const int row = outputRow(head_row);
                            const auto merged = storage.index(row, 0);
                            const auto live = storage.index(row, 1);
                            mergeAttentionSummary(storage.numerator(row, 0), storage.maxima[merged],
                                storage.denominators[merged], storage.numerator(row, 1), storage.maxima[live],
                                storage.denominators[live], head_dim);
                        }
                    }
                    for (int head_row = first_row; head_row < end_row; ++head_row)
                    {
                        const int row = outputRow(head_row);
                        finalize(row, storage.numerator(row, 0), storage.denominators[storage.index(row, 0)]);
                    }
                }
            });

            // A retained invocation already owns its team. A small standalone
            // hint must never split those members into nested teams.
            const int output_rows = query_rows * n_heads;
            if (omp_in_parallel() || kv_len > 100 || output_rows >= std::max(1, omp_get_max_threads()))
            {
                OMP_WORKSHARE_REGION(work);
            }
            else
            {
                ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel num_threads(requested_threads)
                {
                    work();
                }
            }
            timing.publish([](std::uint64_t qk, std::uint64_t value, int workers) {
                KernelProfiler::recordParallel(KernelType::ATTENTION_QK, qk, workers);
                KernelProfiler::recordParallel(KernelType::ATTENTION_V, value, workers);
            });
            return true;
        }

        /**
         * @brief Execute canonical K/V summaries under the geometry-selected physical schedule.
         *
         * Every CPU K/V representation enters here. The scheduler owns span
         * boundaries, KV traversal, OpenMP ownership, workspace, ordered
         * reduction, receipts and profiler accounting; `produce` contains
         * only codec decoding and vector math for one item. Context ownership
         * produces span waves over the admitted workspace. Query ownership
         * gives each worker item rows of one KV head and walks the spans
         * itself. Both evaluate each row's canonical summaries from the same
         * initial state and merge them in ascending K/V order, so the selected
         * schedule never changes result bytes.
         *
         * @param traversal Geometry-selected KV-head grouping or token-row span
         *        ownership; its head mapping must match the codec's `prepare_row`.
         * @param query_rows Number of logical query rows in this invocation.
         * @param n_heads Number of local query heads per query row.
         * @param kv_len Number of addressable K/V rows.
         * @param head_dim Elements in one attention head.
         * @param kv_tile Cache-derived physical K/V tile width.
         * @param causal Whether the invocation applies causal visibility.
         * @param execution_policy Declarative physical scheduling policy.
         * @param produce Producer `(item, slot, storage, sample)`.
         * @param finalize_row Codec final-output callback.
         * @return True after all rows are produced and finalized.
         */
        template <typename Produce, typename FinalizeRow>
        bool executeCanonicalAttention(const cpu::fa2_policy::CPUFA2KVTraversalPlan &traversal, int query_rows,
            int n_heads, int kv_len, int head_dim, int kv_tile, bool causal,
            const attention::AttentionExecutionPolicy &execution_policy, Produce &&produce,
            FinalizeRow &&finalize_row)
        {
            if (query_rows <= 0 || n_heads <= 0 || kv_len <= 0 ||
                head_dim <= 0 || head_dim > kMaximumAttentionHeadDim ||
                kv_tile <= 0 || kv_tile > detail::kMaxKVTile)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid partitioned attention geometry");
                return false;
            }

            const int physical_workers = std::max(1, omp_get_max_threads());
            const cpu::fa2_policy::CPUFA2ParallelPlan plan =
                cpu::fa2_policy::selectCPUFA2ParallelPlan({
                    .batch_size = 1,
                    .query_rows = query_rows,
                    .local_query_heads = n_heads,
                    .kv_rows = kv_len,
                    .physical_workers = physical_workers,
                    .requested_axis =
                        execution_policy.prefill_parallel_axis,
                });
            if (!plan.valid)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid partitioned attention plan");
                return false;
            }
            if (!traversal.valid() || traversal.head_group_count <= 0 || traversal.kv_rows != kv_len ||
                traversal.local_query_heads != n_heads || traversal.span_count != plan.arithmetic_partitions ||
                plan.context_partition_rows != cpu::fa2_policy::kCanonicalContextPartitionRows)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] KV traversal does not match the canonical summary plan");
                return false;
            }

            const bool context = plan.usesContextParallelism();
            const CPUContextWaveShape wave = context ? contextWaveShape(traversal, plan, head_dim)
                                                     : CPUContextWaveShape{.slots = 1};
            const int chunk = cpu::fa2_policy::selectCPUFA2QueryRowChunk(plan.output_rows, physical_workers);
            if (PerfStatsCollector::isDomainEnabled("kernel"))
            {
                /*
                 * Report the branch that will actually execute, rather than
                 * merely echoing the requested policy. In particular, an
                 * explicitly requested context plan with only one available
                 * partition enters query ownership. `context_partitions` is
                 * the executed wave width. `kv_len` is intentionally absent
                 * from the key so long decode runs aggregate boundedly.
                 */
                PerfStatsCollector::addCounter("kernel", "cpu_fa2_parallel_plan_executions", 1.0, "execute", "cpu", {
                    {"requested_axis",
                     attention::attentionPrefillParallelAxisName(execution_policy.prefill_parallel_axis)},
                    {"selected_mode", cpu::fa2_policy::cpuFA2PhysicalModeName(
                        context ? cpu::fa2_policy::CPUFA2PhysicalMode::KeyValueContext
                                : cpu::fa2_policy::CPUFA2PhysicalMode::QuerySequence)},
                    {"query_rows", std::to_string(query_rows)},
                    {"local_query_heads", std::to_string(n_heads)},
                    {"head_dim", std::to_string(head_dim)},
                    {"physical_workers", std::to_string(physical_workers)},
                    {"arithmetic_partitions", std::to_string(plan.arithmetic_partitions)},
                    {"context_partitions", std::to_string(wave.slots)},
                    {"context_partition_rows", std::to_string(plan.context_partition_rows)},
                    {"physical_kv_tile", std::to_string(kv_tile)},
                });
                if (context)
                    PerfStatsCollector::addCounter("kernel", "cpu_fa2_shared_span_producers",
                        static_cast<double>(traversal.itemCount() * static_cast<std::uint64_t>(wave.row_chunks)),
                        "execute", "cpu", {
                            {"traversal", traversal.mode == cpu::fa2_policy::CPUFA2KVTraversal::HeadGroup
                                ? "head_group" : "token_row_span"},
                            {"canonical_span_rows", std::to_string(plan.context_partition_rows)},
                            {"row_chunks", std::to_string(wave.row_chunks)},
                        });
                else
                    PerfStatsCollector::addCounter("kernel", "cpu_fa2_query_row_chunks", 1.0, "execute", "cpu", {
                        {"chunk_rows", std::to_string(chunk)},
                        {"canonical_span_rows", std::to_string(plan.context_partition_rows)},
                    });
            }
            if (context)
                return executeContextSummaryWaves(traversal, plan, wave, head_dim, produce, finalize_row);
            return executeQueryRowChunks(traversal, query_rows, n_heads, kv_len, head_dim, chunk,
                computeOptimalAttentionThreads(n_heads, query_rows, kv_len, head_dim, causal), produce,
                finalize_row);
        }

        /**
         * @brief Execute a codec's row callbacks through the canonical scheduler.
         * @tparam Scratch Worker-local, default-constructible codec scratch.
         * @param traversal Geometry-selected traversal for this invocation.
         * @param query_rows Number of logical query rows.
         * @param n_heads Number of local query heads per query row.
         * @param kv_len Number of addressable K/V rows.
         * @param head_dim Elements in one attention head.
         * @param kv_tile Cache-derived physical K/V tile width.
         * @param causal Whether the invocation applies causal visibility.
         * @param execution_policy Declarative physical scheduling policy.
         * @param prepare_row Codec row preparation.
         * @param visible_tile Query-specific K/V visibility.
         * @param score_tile Codec QK callback.
         * @param accumulate_tile Codec P@V callback.
         * @param finalize_row Codec final-output callback.
         * @return True after all rows are produced and finalized.
         */
        template <typename Scratch, typename PrepareRow, typename VisibleTile, typename ScoreTile,
                  typename AccumulateTile, typename FinalizeRow>
        bool executePartitionedAttention(const cpu::fa2_policy::CPUFA2KVTraversalPlan &traversal, int query_rows,
            int n_heads, int kv_len, int head_dim, int kv_tile, bool causal,
            const attention::AttentionExecutionPolicy &execution_policy, PrepareRow &&prepare_row,
            VisibleTile &&visible_tile, ScoreTile &&score_tile, AccumulateTile &&accumulate_tile,
            FinalizeRow &&finalize_row)
        {
            return executeCanonicalAttention(traversal, query_rows, n_heads, kv_len, head_dim, kv_tile, causal,
                execution_policy,
                rowwiseCanonicalSummaryProducer<Scratch>(traversal, query_rows, n_heads, head_dim, kv_tile,
                    prepare_row, visible_tile, score_tile, accumulate_tile),
                finalize_row);
        }

        /**
         * @brief Weighted V accumulation from Q16_1 block: out[d] += weight * (scale * qs[d]).
         *
         * Loads int16 values from a Q16_1 block's qs[] array, sign-extends to
         * int32 via _mm512_cvtepi16_epi32, converts to FP32, multiplies by the
         * combined weight (softmax_weight * block_scale), and FMA-accumulates
         * into the FP32 output vector.
         *
         * @param out       FP32 output vector (accumulated in-place).
         * @param v_qs      Pointer to int16_t qs[] data from Q16_1 block.
         * @param combined  Pre-computed (softmax_weight * v_block.d).
         * @param head_dim  Number of elements.
         */
        // ---- Q16 single-row V-accumulation: named implementations ----

        static inline void accum_weighted_v_q16_scalar(
            float *out, const int16_t *v_qs, float combined, int head_dim)
        {
            for (int d = 0; d < head_dim; ++d)
            {
                out[d] += combined * static_cast<float>(v_qs[d]);
            }
        }

#if defined(__AVX2__)
        static inline void accum_weighted_v_q16_avx2(
            float *out, const int16_t *v_qs, float combined, int head_dim)
        {
            const __m256 w = _mm256_set1_ps(combined);
            int d = 0;
            for (; d + 7 < head_dim; d += 8)
            {
                __m256 o = _mm256_loadu_ps(out + d);
                const __m128i vi16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(v_qs + d));
                const __m256i vi32 = _mm256_cvtepi16_epi32(vi16);
                const __m256 vf = _mm256_cvtepi32_ps(vi32);
                o = _mm256_fmadd_ps(vf, w, o);
                _mm256_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
                out[d] += combined * static_cast<float>(v_qs[d]);
        }
#endif

#if defined(__AVX512F__)
        [[gnu::noinline]] static void accum_weighted_v_q16_avx512(
            float *out, const int16_t *v_qs, float combined, int head_dim)
        {
            const __m512 w = _mm512_set1_ps(combined);
            int d = 0;
            for (; d + 31 < head_dim; d += 32)
            {
                __m512 o0 = _mm512_loadu_ps(out + d);
                __m512 o1 = _mm512_loadu_ps(out + d + 16);
                const __m512 vf0 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v_qs + d))));
                const __m512 vf1 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v_qs + d + 16))));
                o0 = _mm512_fmadd_ps(vf0, w, o0);
                o1 = _mm512_fmadd_ps(vf1, w, o1);
                _mm512_storeu_ps(out + d, o0);
                _mm512_storeu_ps(out + d + 16, o1);
            }
            for (; d + 15 < head_dim; d += 16)
            {
                __m512 o = _mm512_loadu_ps(out + d);
                const __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v_qs + d))));
                o = _mm512_fmadd_ps(vf, w, o);
                _mm512_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
            {
                out[d] += combined * static_cast<float>(v_qs[d]);
            }
        }
#endif

        static void accum_weighted_v_q16(
            float *out, const int16_t *v_qs, float combined, int head_dim)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__)
            case ISALevel::AVX512:
                accum_weighted_v_q16_avx512(out, v_qs, combined, head_dim);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                accum_weighted_v_q16_avx2(out, v_qs, combined, head_dim);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                native_cache_accumulate<cpu::neon_attention::Storage::I16,1>(out,{v_qs},{combined},head_dim);return;
            }
#endif
            case ISALevel::Scalar:
                accum_weighted_v_q16_scalar(out, v_qs, combined, head_dim);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention accum_weighted_v_q16 received an uncompiled or foreign ISA");
            }
        }

        /**
         * @brief Batched 4-row V accumulation: out[d] += Σ_i w_i * v_i_qs[d].
         *
         * Loads the output vector once, accumulates 4 dequantised V rows with
         * their softmax weights, then stores once.  Saves ~60% of L1 traffic
         * vs calling accum_weighted_v_q16 four separate times.
         */
        // ---- Q16 4-row V-accumulation: named implementations ----

        static inline void accum_weighted_v_q16_4row_scalar(
            float *__restrict out,
            const int16_t *v0, float w0,
            const int16_t *v1, float w1,
            const int16_t *v2, float w2,
            const int16_t *v3, float w3,
            int head_dim)
        {
            for (int d = 0; d < head_dim; ++d)
            {
                out[d] += w0 * static_cast<float>(v0[d]) + w1 * static_cast<float>(v1[d]) + w2 * static_cast<float>(v2[d]) + w3 * static_cast<float>(v3[d]);
            }
        }

#if defined(__AVX2__)
        [[gnu::noinline]] static void accum_weighted_v_q16_4row_avx2(
            float *__restrict out,
            const int16_t *v0, float w0,
            const int16_t *v1, float w1,
            const int16_t *v2, float w2,
            const int16_t *v3, float w3,
            int head_dim)
        {
            const __m256 vw0 = _mm256_set1_ps(w0);
            const __m256 vw1 = _mm256_set1_ps(w1);
            const __m256 vw2 = _mm256_set1_ps(w2);
            const __m256 vw3 = _mm256_set1_ps(w3);
            int d = 0;
            for (; d + 7 < head_dim; d += 8)
            {
                __m256 o = _mm256_loadu_ps(out + d);
                auto cvt8 = [](const int16_t *p) -> __m256
                {
                    return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p))));
                };
                o = _mm256_fmadd_ps(cvt8(v0 + d), vw0, o);
                o = _mm256_fmadd_ps(cvt8(v1 + d), vw1, o);
                o = _mm256_fmadd_ps(cvt8(v2 + d), vw2, o);
                o = _mm256_fmadd_ps(cvt8(v3 + d), vw3, o);
                _mm256_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
                out[d] += w0 * static_cast<float>(v0[d]) + w1 * static_cast<float>(v1[d]) + w2 * static_cast<float>(v2[d]) + w3 * static_cast<float>(v3[d]);
        }
#endif

#if defined(__AVX512F__)
        [[gnu::noinline]] static void accum_weighted_v_q16_4row_avx512(
            float *__restrict out,
            const int16_t *v0, float w0,
            const int16_t *v1, float w1,
            const int16_t *v2, float w2,
            const int16_t *v3, float w3,
            int head_dim)
        {
            const __m512 vw0 = _mm512_set1_ps(w0);
            const __m512 vw1 = _mm512_set1_ps(w1);
            const __m512 vw2 = _mm512_set1_ps(w2);
            const __m512 vw3 = _mm512_set1_ps(w3);
            int d = 0;
            for (; d + 31 < head_dim; d += 32)
            {
                __m512 oA = _mm512_loadu_ps(out + d);
                __m512 oB = _mm512_loadu_ps(out + d + 16);
                oA = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v0 + d)))),
                    vw0, oA);
                oB = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v0 + d + 16)))),
                    vw0, oB);
                oA = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v1 + d)))),
                    vw1, oA);
                oB = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v1 + d + 16)))),
                    vw1, oB);
                oA = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v2 + d)))),
                    vw2, oA);
                oB = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v2 + d + 16)))),
                    vw2, oB);
                oA = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v3 + d)))),
                    vw3, oA);
                oB = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v3 + d + 16)))),
                    vw3, oB);
                _mm512_storeu_ps(out + d, oA);
                _mm512_storeu_ps(out + d + 16, oB);
            }
            for (; d + 15 < head_dim; d += 16)
            {
                __m512 o = _mm512_loadu_ps(out + d);
                o = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v0 + d)))),
                    vw0, o);
                o = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v1 + d)))),
                    vw1, o);
                o = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v2 + d)))),
                    vw2, o);
                o = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v3 + d)))),
                    vw3, o);
                _mm512_storeu_ps(out + d, o);
            }
            for (; d < head_dim; ++d)
            {
                out[d] += w0 * static_cast<float>(v0[d]) + w1 * static_cast<float>(v1[d]) + w2 * static_cast<float>(v2[d]) + w3 * static_cast<float>(v3[d]);
            }
        }
#endif

        static void accum_weighted_v_q16_4row(
            float *__restrict out,
            const int16_t *v0, float w0,
            const int16_t *v1, float w1,
            const int16_t *v2, float w2,
            const int16_t *v3, float w3,
            int head_dim)
        {
            switch (activeISALevel())
            {
#if defined(__AVX512F__)
            case ISALevel::AVX512:
                accum_weighted_v_q16_4row_avx512(out, v0, w0, v1, w1, v2, w2, v3, w3, head_dim);
                break;
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                accum_weighted_v_q16_4row_avx2(out, v0, w0, v1, w1, v2, w2, v3, w3, head_dim);
                break;
#endif
#if LLAMINAR_COMPILED_WITH_NEON
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
            {
                native_cache_accumulate<cpu::neon_attention::Storage::I16,4>(out,{v0,v1,v2,v3},{w0,w1,w2,w3},head_dim);return;
            }
#endif
            case ISALevel::Scalar:
                accum_weighted_v_q16_4row_scalar(out, v0, w0, v1, w1, v2, w2, v3, w3, head_dim);
                break;
            default:
                LLAMINAR_UNREACHABLE("CPU attention accum_weighted_v_q16_4row received an uncompiled or foreign ISA");
            }
        }

        // =================================================================
        // Core flash-attention implementation
        // =================================================================

        /**
         * @brief Core tiled flash-attention with online softmax (FP32 path).
         *
         * This is the heart of the flash attention kernel.  It computes:
         *
         *     output[q][h] = softmax( Q[q,h] · K[:,kv_h]^T / √d ) · V[:,kv_h]
         *
         * …without ever materialising the full `[seq_len × kv_len]` score matrix.
         *
         * ### Algorithm outline
         *
         * For each query head `h` and query position `q`:
         *   1. Initialise `running_m = -∞` (running max) and `running_l = 0`
         *      (running softmax denominator).
         *   2. Iterate over KV-position tiles of size `kv_tile`.
         *      a. Compute `score[k] = Q[q,h] · K[k, kv_h] / √d` for each
         *         position k in the tile with the exact FP32 dot-product
         *         arithmetic used by serial decode.
         *      b. Find `block_max` = max score in this tile.
         *      c. Compute `new_m = max(running_m, block_max)`.
         *      d. **Rescale** the running output and denominator:
         *         `out *= exp(running_m − new_m)` and
         *         `running_l *= exp(running_m − new_m)`.
         *      e. For each k in tile: `p = exp(score[k] − new_m)`,
         *         `running_l += p`, `out += p * V[k, kv_h]`.
         *      f. Update `running_m = new_m`.
         *   3. Normalise: `out /= running_l`.
         *
         * ### Parallelism
         *
         * The outer loop over heads (`h`) is parallelised with OpenMP via
         * `OMP_WORKSHARE_REGION`.  Each head is fully independent, so this
         * achieves near-linear scaling across CPU cores.
         *
         * @tparam Paged Compile-time native row-address source; contiguous calls retain no runtime page-dispatch branch.
         * @param Q               Query data, row-major [seq_len, n_heads * head_dim].
         * @param K               Contiguous key rows; null only in the separately admitted paged specialization.
         * @param V               Contiguous value rows; null only in the separately admitted paged specialization.
         * @param output          Output buffer,       [seq_len, n_heads * head_dim].
         * @param seq_len         Number of query positions.
         * @param kv_len          Number of key/value positions.
         * @param n_heads         Total query heads.
         * @param n_kv_heads      Total KV heads (GQA: n_heads / n_kv_heads > 1).
         * @param head_dim        Elements per head.
         * @param causal          If true, position k is masked when k > q_abs.
         * @param window_size     Sliding-window limit (-1 = unlimited).
         * @param position_offset Absolute position of the first query token
         *                        (non-zero during decode where q_pos 0 is not
         *                        the beginning of the sequence).
         * @param mask            Optional additive mask [seq_len, kv_len] or nullptr.
         * @param head_start      Original TP global query-head origin.
         * @param gqa_n_rep       Original global query/KV ratio, or zero to derive it.
         * @param execution_policy Original arithmetic and parallel ownership policy.
         * @param kv_logical_view Original contiguous/ring address contract; absent for pages.
         * @param paged           Exact operation-retained native pages, admitted bank-by-bank by compute_paged_fp32.
         * @return true on success, false if pointers are null or dimensions invalid.
         */
        template <bool Paged = false>
        bool compute_flash_fp32(
            const float *Q, const float *K, const float *V, float *output,
            int seq_len, int kv_len,
            int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset,
            const float *mask,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView &kv_logical_view = {},
            const CPUFP32PagedKVView *paged = nullptr)
        {
            KERNEL_PROFILE_SCOPE(KernelType::ATTENTION);

            // --- Input validation ---
            if (!Q || (!Paged && (!K || !V)) || (Paged && !paged) || !output)
            {
                return false;
            }
            if (seq_len <= 0 || kv_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0)
            {
                return false;
            }
            // GQA requires n_heads to be a multiple of n_kv_heads (e.g. 32 Q heads / 8 KV heads = 4 Q heads per KV head).
            // In TP with replicated KV, gqa_n_rep carries the global ratio so
            // local n_heads need not divide n_kv_heads evenly (e.g. 7 / 2).
            if (gqa_n_rep <= 0 && n_heads % n_kv_heads != 0)
            {
                return false;
            }
            if (!kv_logical_view.validFor(kv_len))
                return false;
            if (!Paged && !admitInvocation(declaredRequest(Q, K, V, output, seq_len,
                    physicalKVRows(kv_logical_view, kv_len), n_heads, n_kv_heads, head_dim,
                    head_start, gqa_n_rep, sizeof(float))))
                return false;

            const auto physical_kv_row = [&](int logical_row) -> std::size_t
            {
                return static_cast<std::size_t>(
                    kv_logical_view.physicalRow(logical_row));
            };

            // --- Pre-compute constants ---
            const bool use_avx512 = cpu_supports_avx512();
            // Tile choice is invariant over positive K/V length. Grouped rows
            // can therefore use the same physical tile as their serial-decode
            // counterparts while causal bounds hide later speculative rows.
            const std::size_t fp32_head_row_bytes =
                static_cast<std::size_t>(head_dim) * sizeof(float);
            const int kv_tile = detail::selectCPUFlashKVTile(
                cpu::fa2_policy::CPUFA2KVStoragePair::FP32,
                head_dim,
                kv_len,
                fp32_head_row_bytes,
                fp32_head_row_bytes,
                launch_policy_.explicit_kv_tile);

            // For Grouped Query Attention: how many Q heads share one KV head.
            // TP-aware: use global GQA ratio when gqa_n_rep is provided.
            const int heads_per_kv = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);

            // Attention score scaling factor:  1/√d
            const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

            // Row strides in the flat [seq_len, heads*head_dim] layout.
            const int q_stride = n_heads * head_dim;     // Q row = all Q heads concatenated
            const int kv_stride = n_kv_heads * head_dim; // K/V row = all KV heads concatenated
            // The rows of one head by token. Every thread takes its own source: a
            // paged one remembers the page it is in.
            const auto rows_of = [&](const float *bank, int head, bool value) {
                if constexpr (Paged)
                    return [rows = paged->rowsOf(head, value)](int row) mutable {
                        return reinterpret_cast<const float *>(rows(row));
                    };
                else
                    return [first = bank + static_cast<size_t>(head) * head_dim, kv_stride, &physical_kv_row](int row) {
                        return first + physical_kv_row(row) * kv_stride;
                    };
            };
            const auto key_rows = [&](int head) { return rows_of(K, head, false); };
            const auto value_rows = [&](int head) { return rows_of(V, head, true); };

            // Profiling: track QK dot-product and V accumulation times separately.
            const bool profiling_enabled = KernelProfiler::isEnabled();
            const cpu::fa2_policy::CPUFA2ParallelPlan partition_plan =
                cpu::fa2_policy::selectCPUFA2ParallelPlan({
                    .batch_size = 1,
                    .query_rows = seq_len,
                    .local_query_heads = n_heads,
                    .kv_rows = kv_len,
                    .physical_workers = std::max(1, omp_get_max_threads()),
                    .requested_axis =
                        execution_policy.prefill_parallel_axis,
                });
            if (!partition_plan.valid)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid FP32 attention partition plan");
                return false;
            }

            /*
             * The one-summary case below remains the lowest-overhead physical
             * implementation. Once a local head shard requires more than one
             * canonical summary, both query ownership and context ownership
             * enter the common producer/reducer so their arithmetic bytes are
             * identical. Grouped verifier rows retain their row-local decode
             * tiles; that separately proven path compares against serial rows
             * with differing visible cache lengths.
             */
            if (partition_plan.arithmetic_partitions > 1)
            {
                /** Per-worker state for one FP32 output row. */
                struct FP32RowScratch
                {
                    const float *query = nullptr;
                    int kv_head = 0;
                    const float *mask = nullptr;
                    int query_position = 0;
                    int visible_kv_rows = 0;
                    /// Native K or V rows of the current shared group, borrowed in
                    /// place; FP32 needs no conversion, only consecutive reuse.
                    const float *const *shared_rows = nullptr;
                    int shared_token = 0;
                };

                const auto prepare_row = [&](int row,
                                             FP32RowScratch &scratch)
                {
                    const int query_position = row / n_heads;
                    const int head = row % n_heads;
                    const int kv_head = (gqa_n_rep > 0)
                                            ? (head_start + head) / heads_per_kv
                                            : head / heads_per_kv;
                    scratch.query =
                        Q + static_cast<std::size_t>(query_position) * q_stride +
                        static_cast<std::size_t>(head) * head_dim;
                    scratch.kv_head = kv_head;
                    scratch.mask = mask
                                       ? mask +
                                             static_cast<std::size_t>(query_position) *
                                                 kv_len
                                       : nullptr;
                    scratch.query_position = position_offset + query_position;
                    scratch.visible_kv_rows = kv_len;
                };

                const auto visible_tile = [&](int row,
                                              int tile_begin,
                                              int tile_end)
                {
                    const int query_position = row / n_heads;
                    const int absolute_position =
                        position_offset + query_position;
                    int visible_begin = tile_begin;
                    int visible_end = tile_end;
                    if (window_size > 0)
                    {
                        visible_begin = std::max(
                            visible_begin,
                            absolute_position - window_size + 1);
                    }
                    if (causal)
                        visible_end = std::min(visible_end, absolute_position + 1);
                    return CPUFA2VisibleTile{
                        .begin = std::max(
                            tile_begin,
                            std::min(visible_begin, tile_end)),
                        .end = std::max(
                            tile_begin,
                            std::min(visible_end, tile_end)),
                    };
                };

                const auto score_tile = [&](int,
                                            const FP32RowScratch &scratch,
                                            int tile_begin,
                                            CPUFA2VisibleTile visible,
                                            float *scores,
                                            float &block_max)
                {
                    const auto key = [&](int token) { return scratch.shared_rows[token - scratch.shared_token]; };
                    int kv_row = visible.begin;
                    while (kv_row < visible.end)
                    {
                        if (kv_row + 3 < visible.end)
                        {
                            float score0 = 0.0f;
                            float score1 = 0.0f;
                            float score2 = 0.0f;
                            float score3 = 0.0f;
                            dot_fp32_4row(
                                scratch.query,
                                key(kv_row + 0), key(kv_row + 1),
                                key(kv_row + 2), key(kv_row + 3),
                                head_dim,
                                score0,
                                score1,
                                score2,
                                score3);
                            float values[4]{
                                score0 * scale,
                                score1 * scale,
                                score2 * scale,
                                score3 * scale,
                            };
                            for (int lane = 0; lane < 4; ++lane)
                            {
                                if (scratch.mask)
                                    values[lane] += scratch.mask[kv_row + lane];
                                scores[static_cast<std::size_t>(
                                    kv_row + lane - tile_begin)] = values[lane];
                                block_max = std::max(block_max, values[lane]);
                            }
                            kv_row += 4;
                            continue;
                        }

                        float score = dot_fp32(
                                          scratch.query,
                                          key(kv_row),
                                          head_dim) *
                                      scale;
                        if (scratch.mask)
                            score += scratch.mask[kv_row];
                        scores[static_cast<std::size_t>(kv_row - tile_begin)] =
                            score;
                        block_max = std::max(block_max, score);
                        ++kv_row;
                    }
                };

                const auto accumulate_tile = [&](int,
                                                 const FP32RowScratch &scratch,
                                                 int tile_begin,
                                                 CPUFA2VisibleTile visible,
                                                 const float *scores,
                                                 float new_m,
                                                 float *partial,
                                                 float &new_l)
                {
                    const auto value = [&](int token) { return scratch.shared_rows[token - scratch.shared_token]; };
                    int kv_row = visible.begin;
                    for (; kv_row + 3 < visible.end; kv_row += 4)
                    {
                        float probabilities[4];
                        batch_exp_4(
                            scores[static_cast<std::size_t>(kv_row - tile_begin + 0)],
                            scores[static_cast<std::size_t>(kv_row - tile_begin + 1)],
                            scores[static_cast<std::size_t>(kv_row - tile_begin + 2)],
                            scores[static_cast<std::size_t>(kv_row - tile_begin + 3)],
                            new_m,
                            probabilities[0],
                            probabilities[1],
                            probabilities[2],
                            probabilities[3]);
                        new_l += probabilities[0] + probabilities[1] +
                                 probabilities[2] + probabilities[3];
                        accum_weighted_v_4row(
                            partial,
                            value(kv_row + 0), probabilities[0],
                            value(kv_row + 1), probabilities[1],
                            value(kv_row + 2), probabilities[2],
                            value(kv_row + 3),
                            probabilities[3],
                            head_dim);
                    }
                    for (; kv_row < visible.end; ++kv_row)
                    {
                        const float probability = std::exp(
                            scores[static_cast<std::size_t>(kv_row - tile_begin)] -
                            new_m);
                        new_l += probability;
                        accum_weighted_v(
                            partial,
                            value(kv_row),
                            probability,
                            head_dim,
                            use_avx512);
                    }
                };

                const auto finalize_row = [&](int row,
                                              float *merged,
                                              float merged_l)
                {
                    if (merged_l > 0.0f)
                        div_vec(merged, merged_l, head_dim, use_avx512);
                    std::memcpy(
                        output + static_cast<std::size_t>(row / n_heads) * q_stride +
                            static_cast<std::size_t>(row % n_heads) * head_dim,
                        merged,
                        static_cast<std::size_t>(head_dim) * sizeof(float));
                };

                {
                    // Both physical modes share K/V tiles: every row of an
                    // item consumes a four-token tile while it is in L1.
                    const auto traversal = planKVTraversal(n_heads, n_kv_heads, head_start, gqa_n_rep, kv_len,
                        fp32_head_row_bytes, fp32_head_row_bytes);
                    const auto produce = [&](const auto &item, int slot, const auto &storage,
                                             cpu::CPUWorkshareTiming::Counters &sample) {
                        // Diagnostic only: attribute each KV head's key and value passes.
                        const auto clock = [&] {
                            return profiling_enabled ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
                        };
                        const auto elapsed = [](auto begin, auto end) {
                            return static_cast<std::uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
                        };
                        produceCanonicalHeadSummaries(traversal, item, slot, storage, seq_len, n_heads, head_dim,
                            [&](int kv_head, int live, const auto &outputRow) {
                                visitSharedTileRowBatches<FP32RowScratch>(item.first_token, item.end_token, live,
                                    slot, storage, outputRow, prepare_row, visible_tile,
                                    [&](int count, FP32RowScratch *scratch, const CPUCanonicalRowTarget *target,
                                        const cpu::fa2_policy::CPUFA2VisibleTokenGroups *groups) {
                                    // Borrow the native rows of each group in place. A scalar
                                    // tail at a token owns a separate one-row array, so it can
                                    // never replace the four rows another query still reads.
                                    const auto visit = [&](auto source, const auto &consume) {
                                        const float *rows[4];
                                        const float *scalar[1];
                                        cpu::fa2_policy::visitCPUFA2VisibleTokenGroups(
                                            item.first_token, item.end_token, count,
                                            [&](int local) { return groups[local]; },
                                            [&](int token) {
                                                for (int lane = 0; lane < 4; ++lane)
                                                    rows[lane] = source(token + lane);
                                                return static_cast<const float *const *>(rows);
                                            },
                                            [&](int local, int token, const float *const *borrowed) {
                                                consume(local, token, 4, borrowed);
                                            },
                                            [&](int local, int token) {
                                                scalar[0] = source(token);
                                                consume(local, token, 1, static_cast<const float *const *>(scalar));
                                            });
                                    };
                                    const auto key_phase = clock();
                                    visit(key_rows(kv_head), [&](int local, int token, int width, const float *const *borrowed) {
                                        auto &row = scratch[local];
                                        row.shared_rows = borrowed;
                                        row.shared_token = token;
                                        score_tile(0, row, item.first_token, {token, token + width},
                                            target[local].scores, *target[local].maximum);
                                    });
                                    const auto value_phase = clock();
                                    sample.qk_ns += elapsed(key_phase, value_phase);
                                    visit(value_rows(kv_head), [&](int local, int token, int width, const float *const *borrowed) {
                                        auto &row = scratch[local];
                                        row.shared_rows = borrowed;
                                        row.shared_token = token;
                                        accumulate_tile(0, row, item.first_token, {token, token + width},
                                            target[local].scores, *target[local].maximum,
                                            target[local].numerator, *target[local].denominator);
                                    });
                                    sample.value_ns += elapsed(value_phase, clock());
                                });
                            });
                    };
                    return executeCanonicalAttention(traversal, seq_len, n_heads, kv_len, head_dim, kv_tile, causal,
                        execution_policy, produce, finalize_row);
                }
            }

            // ---------------------------------------------------------------
            // Phase 2: Main flash-attention loop.
            // ---------------------------------------------------------------
            // Compute optimal thread count.  For small problems (short
            // sequences, decode), the per-head work may be too small to
            // amortise OMP fork/join overhead (~30-50µs).  The heuristic
            // estimates total FLOPs and scales threads accordingly.
            const int attn_threads = computeOptimalAttentionThreads(
                n_heads, seq_len, kv_len, head_dim, causal);

            /*
             * This flag controls only OpenMP ownership. Physical K/V tiling is
             * resolved independently from detected private-cache geometry; the
             * canonical scheduler keeps arithmetic byte-invariant under either
             * ownership or tile choice.
             */
            const bool decode_schedule = kv_len != seq_len && kv_len >= 1;
            const bool partition_query_rows =
                !decode_schedule && seq_len > 1;
            const int attention_tasks =
                partition_query_rows ? n_heads * seq_len : n_heads;

            cpu::CPUWorkshareTiming timing(profiling_enabled);
            auto work = timing.worker([&](cpu::CPUWorkshareTiming::Counters &sample)
            {
                auto &qk_duration_ns = sample.qk_ns;
                auto &v_duration_ns = sample.value_ns;
#pragma omp for schedule(static)
                for (int task = 0; task < attention_tasks; ++task)
                {
                    /*
                     * Every prefill output row is independent once Q/K/V and
                     * its causal horizon are fixed.  Scheduling complete
                     * (head,row) tasks therefore exposes the query-sequence
                     * policy promised by the public interface while preserving
                     * the exact dot-product, tile, softmax, and V-accumulation
                     * order within each row.  Decode remains head-partitioned;
                     * grouped verifier rows use the same row decomposition so
                     * small-M work can occupy surplus cores without row replay.
                     */
                    const int h = partition_query_rows
                                      ? (task / seq_len)
                                      : task;
                    const int q_begin = partition_query_rows
                                            ? (task % seq_len)
                                            : 0;
                    const int q_end = partition_query_rows
                                          ? q_begin + 1
                                          : seq_len;

                    // GQA mapping: which KV head does this Q head read from?
                    // When gqa_n_rep > 0, KV heads are REPLICATED (each rank has all KV heads),
                    // so we need the global head position (head_start + h) to index into the
                    // full KV tensor. When gqa_n_rep == 0, KV heads are SHARDED (each rank
                    // has only local_n_kv_heads), so we use local indexing (h only).
                    const int kv_h = (gqa_n_rep > 0)
                                         ? (head_start + h) / heads_per_kv
                                         : h / heads_per_kv;

                    auto key_row = key_rows(kv_h);
                    auto value_row = value_rows(kv_h);

                    // --- Loop over query positions for this head ---
                    for (int q_pos = q_begin; q_pos < q_end; ++q_pos)
                    {
                        // Pointer to this (q_pos, head) slice of the output buffer.
                        float *out = output + static_cast<size_t>(q_pos) * q_stride + static_cast<size_t>(h) * head_dim;
                        std::fill(out, out + head_dim, 0.0f); // Zero-init the accumulator

                        // Online softmax running state:
                        //   running_m = max score seen so far (for numerical stability)
                        //   running_l = sum of exp(score - running_m) seen so far (denominator)
                        float running_m = -std::numeric_limits<float>::infinity();
                        float running_l = 0.0f;

                        // Raw Q pointer for this (q_pos, head) pair.
                        const float *q_ptr = Q + static_cast<size_t>(q_pos) * q_stride + static_cast<size_t>(h) * head_dim;

                        // Absolute position of this query token in the full sequence
                        // (needed for causal masking during decode).
                        const int q_abs = position_offset + q_pos;

                        // Optional additive mask row for this query position.
                        const float *mask_row = mask ? (mask + static_cast<size_t>(q_pos) * kv_len) : nullptr;

                        const int query_kv_len = kv_len;
                        const int query_kv_tile = kv_tile;

                        // ===================================================
                        // KV tile loop — the heart of flash attention
                        // ===================================================
                        // We iterate over KV positions in tiles of `kv_tile`.
                        // For each tile we:
                        //   (a) compute QK scores (the "QK phase")
                        //   (b) run the online softmax correction
                        //   (c) accumulate weighted V into the output (the "V phase")
                        for (int k0 = 0; k0 < query_kv_len; k0 += query_kv_tile)
                        {
                            const int k1 = std::min(k0 + query_kv_tile, query_kv_len); // End of this tile
                            float block_max = -std::numeric_limits<float>::infinity();

                            // Stack-allocated score buffer (max tile size bounded by policy).
                            float block_scores[detail::kMaxKVTile];
                            const int blk = k1 - k0; // Number of KV positions in this tile

                            const auto qk_start = profiling_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

                            // --- Compute the valid attention window within this tile ---
                            // Positions outside [valid_start, valid_end) are masked to -inf
                            // (they must not contribute to the softmax).
                            int valid_start = k0;
                            int valid_end = k1;
                            if (window_size > 0)
                            {
                                // Sliding window: only attend to the most recent `window_size` positions.
                                valid_start = std::max(valid_start, q_abs - window_size + 1);
                            }
                            if (causal)
                            {
                                // Causal mask: cannot attend to future positions.
                                valid_end = std::min(valid_end, q_abs + 1);
                            }
                            // Clamp to tile boundaries.
                            valid_start = std::max(k0, std::min(valid_start, k1));
                            valid_end = std::max(k0, std::min(valid_end, k1));

                            // Fill masked positions with -inf so exp(-inf) = 0.
                            for (int k = k0; k < valid_start; ++k)
                            {
                                block_scores[static_cast<size_t>(k - k0)] = -std::numeric_limits<float>::infinity();
                            }
                            for (int k = valid_end; k < k1; ++k)
                            {
                                block_scores[static_cast<size_t>(k - k0)] = -std::numeric_limits<float>::infinity();
                            }

                            // --- QK Phase: compute score[k] = Q · K[k] / √d ---
                            // Four-row FP32 dot products expose independent
                            // accumulators for instruction-level parallelism;
                            // the scalar loop handles only the final tail.
                            for (int k = valid_start; k < valid_end;)
                            {
                                // Batched 4-row dot products for ILP.
                                if (k + 3 < valid_end)
                                {
                                    float s0, s1, s2, s3;
                                    dot_fp32_4row(
                                        q_ptr,
                                        key_row(k + 0),
                                        key_row(k + 1),
                                        key_row(k + 2),
                                        key_row(k + 3),
                                        head_dim, s0, s1, s2, s3);
                                    s0 *= scale;
                                    s1 *= scale;
                                    s2 *= scale;
                                    s3 *= scale;
                                    if (mask_row)
                                    {
                                        s0 += mask_row[k + 0];
                                        s1 += mask_row[k + 1];
                                        s2 += mask_row[k + 2];
                                        s3 += mask_row[k + 3];
                                    }
                                    block_scores[static_cast<size_t>(k - k0 + 0)] = s0;
                                    block_scores[static_cast<size_t>(k - k0 + 1)] = s1;
                                    block_scores[static_cast<size_t>(k - k0 + 2)] = s2;
                                    block_scores[static_cast<size_t>(k - k0 + 3)] = s3;
                                    block_max = std::max(block_max, std::max(std::max(s0, s1), std::max(s2, s3)));
                                    k += 4;
                                    continue;
                                }
                                // Scalar / tail path
                                float s = dot_fp32(
                                    q_ptr,
                                    key_row(k),
                                    head_dim);
                                s *= scale;

                                if (mask_row)
                                {
                                    s += mask_row[k];
                                }

                                block_scores[static_cast<size_t>(k - k0)] = s;
                                block_max = std::max(block_max, s);
                                ++k;
                            }

                            if (profiling_enabled)
                            {
                                qk_duration_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - qk_start).count());
                            }

                            // --- Online softmax correction ---
                            // The key insight: if a new tile has a higher max than what
                            // we've seen, all previous contributions must be rescaled.
                            //
                            //   new_m = max(running_m, block_max)
                            //   alpha = exp(running_m - new_m)      ← correction factor
                            //   out   *= alpha                       ← rescale accumulated output
                            //   running_l *= alpha                   ← rescale denominator
                            //
                            // If running_m was -inf (first tile), alpha = 0, which correctly
                            // zeroes out any stale data in the accumulator.
                            const float new_m = std::max(running_m, block_max);
                            const float alpha = std::isfinite(running_m) ? std::exp(running_m - new_m) : 0.0f;
                            scale_vec(out, alpha, head_dim, use_avx512);
                            float new_l = running_l * alpha;

                            // --- V Phase: accumulate weighted values ---
                            // For each KV position in this tile, compute the unnormalised
                            // softmax probability p = exp(score - new_m) and add p*V to out.
                            // Positions in [valid_start, valid_end) are guaranteed finite.
                            // Positions outside that range are -inf (masked) — skip them.
                            const auto v_start = profiling_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

                            {
                                int k = valid_start;
                                // 4-wide batched: vectorized exp + batched V accumulation
                                for (; k + 3 < valid_end; k += 4)
                                {
                                    float pp[4];
                                    batch_exp_4(
                                        block_scores[static_cast<size_t>(k - k0 + 0)],
                                        block_scores[static_cast<size_t>(k - k0 + 1)],
                                        block_scores[static_cast<size_t>(k - k0 + 2)],
                                        block_scores[static_cast<size_t>(k - k0 + 3)],
                                        new_m, pp[0], pp[1], pp[2], pp[3]);
                                    new_l += pp[0] + pp[1] + pp[2] + pp[3];

                                    accum_weighted_v_4row(
                                        out,
                                        value_row(k + 0), pp[0],
                                        value_row(k + 1), pp[1],
                                        value_row(k + 2), pp[2],
                                        value_row(k + 3), pp[3],
                                        head_dim);
                                }
                                // Scalar tail: remaining valid positions
                                for (; k < valid_end; ++k)
                                {
                                    const float p = std::exp(block_scores[static_cast<size_t>(k - k0)] - new_m);
                                    new_l += p;
                                    accum_weighted_v(
                                        out,
                                        value_row(k),
                                        p,
                                        head_dim,
                                        use_avx512);
                                }
                            }

                            if (profiling_enabled)
                            {
                                v_duration_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - v_start).count());
                            }

                            // Advance running state for this query position.
                            running_m = new_m;
                            running_l = new_l;
                        } // end KV tile loop

                        // --- Final normalisation ---
                        // Divide the accumulated output by the softmax denominator
                        // to get the true weighted average:  out = out / Σ exp(s - m).
                        div_vec(out, running_l, head_dim, use_avx512);
                    } // end q_pos loop
                } // end head loop
            });

            // DECODE THREADING STRATEGY: prevent libgomp thread pool sleep.
            //
            // When kv_len is large enough that attention takes >~200μs
            // (roughly kv_len > 100 for this model), the idle gap between the
            // last OMP region (RoPE) and the next one (Wo GEMV) causes libgomp
            // to put worker threads to futex-sleep. Waking 27 threads costs
            // ~5ms via futex(FUTEX_WAKE), which was the root cause of decode
            // degradation from 10→4 tok/s at long context.
            //
            // Fix: for decode at kv_len > 100, use ALL threads in the
            // attention OMP region. This keeps the thread pool alive between
            // RoPE and Wo. Each thread handles ~1 head (28 heads / 28 threads).
            //
            // For short context (kv_len <= 100) or prefill, use the heuristic
            // thread count — threads stay within libgomp's spin window and
            // Wo GEMV fork is fast regardless.
            //
            // Note: OMP_WAIT_POLICY=active and GOMP_SPINCOUNT=infinite do NOT
            // prevent the inter-region sleep; libgomp's team-end idle path has
            // a fixed spin count independent of these settings.
            const bool is_decode_phase = (kv_len != seq_len);
            const bool force_full_pool = omp_in_parallel() || (is_decode_phase && kv_len > 100);

            // Use OMP_WORKSHARE_REGION for decode so the kernel is
            // compatible with a persistent outer parallel region (the
            // macro detects omp_in_parallel() and skips creating a new
            // team, eliminating ~16 µs fork/join overhead per call).
            if (force_full_pool)
            {
                OMP_WORKSHARE_REGION(work);
            }
            else
            {
                ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel num_threads(attn_threads)
                {
                    work();
                }
            }

            // Publish one complete thread-time sum using the team that actually
            // executed, before any elected retained-team stack storage retires.
            timing.publish([](std::uint64_t qk, std::uint64_t value, int workers)
            {
                KernelProfiler::recordParallel(KernelType::ATTENTION_QK, qk, workers);
                KernelProfiler::recordParallel(KernelType::ATTENTION_V, value, workers);
            });
            return true;
        }

#if (defined(__AVX512F__) && defined(__AVX512VNNI__)) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
        /**
         * @brief Native integer prefill/decode attention over original Q16 cache storage.
         *
         * Handles seq_len >= 1 (including prefill where seq_len == kv_len).
         * Uses the same VNNI QK dot products and Q16_1 V accumulation as
         * the decode path, but loops over multiple query positions.
         *
         * QK Phase: Q is quantized per-head to int16, then dotted against
         * K block qs[] data using VPDPWSSD. For single-block-per-head layouts
         * (block_size >= head_dim), a 4-row batched VNNI dot is used.
         *
         * V Phase: 4-wide vectorized exp via fast_exp_avx512 + batched
         * accum_weighted_v_q16_4row for maximum throughput.
         * @tparam Paged Select the address projection only; both histories
         * use the same integer dots, FP32 reductions and logical tiling.
         */
        template <bool Paged = false>
        bool compute_prefill_q16kv(
            const float *Q,
            const Q16_1Tensor *K_q16, const Q16_1Tensor *V_q16,
            float *output,
            int seq_len, int kv_len,
            int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView &kv_logical_view = {},
            Q16QueryLayout query_layout = Q16QueryLayout::RowMajor,
            std::optional<ActualQueryBanks> actual_query_banks = std::nullopt,
            const CPUNativePagedKVView *paged = nullptr)
        {
            KERNEL_PROFILE_SCOPE(KernelType::ATTENTION);

            if (!Q || !output)
                return false;
            if (seq_len <= 0 || kv_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0)
                return false;
            if (gqa_n_rep <= 0 && n_heads % n_kv_heads != 0)
                return false;
            if (!kv_logical_view.validFor(kv_len))
                return false;

            const int heads_per_kv = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
            const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

            detail::Q16KVLogicalLayout ring{};
            Q16BlockSize blk_size;
            std::size_t native_blocks_per_head = 0;
            const uint8_t *k_raw = nullptr, *v_raw = nullptr;
            if constexpr (Paged)
            {
                if (!paged) return false;
                const auto head = Q16KVBlockLayout::forHead(head_dim);
                blk_size = head.blockSize();
                native_blocks_per_head = head.blocksPerHead();
            }
            else
            {
                // The exact same admission used by the native ring batch preflight.
                const auto admitted = q16KVLayout(K_q16, V_q16, n_kv_heads, head_dim, kv_len, kv_logical_view);
                if (!admitted)
                {
                    LOG_ERROR("[CPUFlashAttentionKernelT] Invalid Q16 prefill K/V layout or logical ring view");
                    return false;
                }
                ring = *admitted;
                blk_size = K_q16->q16_block_size();
                native_blocks_per_head = ring.blocks_per_head;
                k_raw = static_cast<const uint8_t *>(K_q16->raw_data());
                v_raw = static_cast<const uint8_t *>(V_q16->raw_data());
                const auto request = q16Request(Q, K_q16, V_q16, output, seq_len, n_heads, n_kv_heads,
                    head_dim, head_start, gqa_n_rep, actual_query_banks);
                if (!request || !admitInvocation(*request)) return false;
            }
            const size_t block_bytes = q16_block_size_bytes(blk_size);
            const size_t block_elems = q16_block_size_elements(blk_size);
            constexpr size_t QS_OFFSET = sizeof(float) + sizeof(int32_t); // = 8 bytes
            // The blocks of one head by token and index. Every thread takes its own
            // source: a paged one remembers the page it is in.
            const auto blocks_of = [&](const uint8_t *bank, int head, bool value) {
                if constexpr (Paged)
                    return [rows = paged->rowsOf(head, value), block_bytes](int row, std::size_t index) mutable {
                        return reinterpret_cast<const uint8_t *>(rows(row)) + index * block_bytes;
                    };
                else
                    return [bank, head, block_bytes, &ring](int row, std::size_t index) {
                        return bank + ring.blockIndex(row, head, index) * block_bytes;
                    };
            };
            const auto key_blocks = [&](int head) { return blocks_of(k_raw, head, false); };
            const auto value_blocks = [&](int head) { return blocks_of(v_raw, head, true); };

            const int q_stride = n_heads * head_dim;
            const auto query_head = [&](int query_position,
                                        int head) -> const float *
            {
                if (query_layout == Q16QueryLayout::HeadMajor)
                {
                    return Q +
                           (static_cast<std::size_t>(head) * seq_len +
                            static_cast<std::size_t>(query_position)) *
                               head_dim;
                }
                return Q +
                       static_cast<std::size_t>(query_position) * q_stride +
                       static_cast<std::size_t>(head) * head_dim;
            };

            // Physical cache tiling is independent of canonical arithmetic.
            const std::size_t q16_head_row_bytes = native_blocks_per_head * block_bytes;
            const int kv_tile = detail::selectCPUFlashKVTile(
                cpu::fa2_policy::CPUFA2KVStoragePair::Q16_1,
                head_dim,
                kv_len,
                q16_head_row_bytes,
                q16_head_row_bytes,
                launch_policy_.explicit_kv_tile);

            const bool profiling_enabled = KernelProfiler::isEnabled();
            const int attn_threads = computeOptimalAttentionThreads(
                n_heads, seq_len, kv_len, head_dim, causal);

            // Native K uses the full int16 range. Bound the complete block dot
            // product, not merely a SIMD lane: horizontal sums must fit too.
            // The same bound feeds scalar, AVX2 and AVX512 grouped/serial paths.
            // One typed bound feeds the query clamp and every integer dot.
            const auto q16_bound = cpu::Q16ReductionBound::forTerms(
                std::min(head_dim, static_cast<int>(block_elems)));
            const int QMAX = q16_bound.queryLimit();

            const cpu::fa2_policy::CPUFA2ParallelPlan partition_plan =
                cpu::fa2_policy::selectCPUFA2ParallelPlan({
                    .batch_size = 1,
                    .query_rows = seq_len,
                    .local_query_heads = n_heads,
                    .kv_rows = kv_len,
                    .physical_workers = std::max(1, omp_get_max_threads()),
                    .requested_axis =
                        execution_policy.prefill_parallel_axis,
                });
            if (!partition_plan.valid)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid Q16 prefill partition plan");
                return false;
            }

            if (partition_plan.arithmetic_partitions > 1)
            {
                /** Per-worker state for one Q16 output row. */
                struct Q16RowScratch
                {
                    alignas(64) std::int16_t query[
                        detail::kMaxI16RowStride]{};
                    float combined_query_scale = 0.0f;
                    int kv_head = 0;
                    int absolute_position = 0;
                };

                const auto prepare_row = [&](int row,
                                             Q16RowScratch &scratch)
                {
                    const int query_position = row / n_heads;
                    const int head = row % n_heads;
                    const int kv_head = (gqa_n_rep > 0)
                                            ? (head_start + head) / heads_per_kv
                                            : head / heads_per_kv;
                    const float *query = query_head(query_position, head);
                    scratch.combined_query_scale = quantize_row_i16_i12(
                                                       query,
                                                       scratch.query,
                                                       head_dim,
                                                       QMAX) *
                                                   scale;
                    scratch.kv_head = kv_head;
                    scratch.absolute_position =
                        position_offset + query_position;
                };

                const auto visible_tile = [&](int row,
                                              int tile_begin,
                                              int tile_end)
                {
                    const int absolute_position =
                        position_offset + row / n_heads;
                    int visible_begin = tile_begin;
                    int visible_end = tile_end;
                    if (window_size > 0)
                    {
                        visible_begin = std::max(
                            visible_begin,
                            absolute_position - window_size + 1);
                    }
                    if (causal)
                        visible_end = std::min(visible_end, absolute_position + 1);
                    return CPUFA2VisibleTile{
                        .begin = std::max(
                            tile_begin,
                            std::min(visible_begin, tile_end)),
                        .end = std::max(
                            tile_begin,
                            std::min(visible_end, tile_end)),
                    };
                };

                const auto score_tile = [&](int,
                                            const Q16RowScratch &scratch,
                                            int tile_begin,
                                            CPUFA2VisibleTile visible,
                                            float *scores,
                                            float &block_max)
                {
                    auto key_block = key_blocks(scratch.kv_head);
                    int kv_row = visible.begin;
                    while (kv_row < visible.end)
                    {
                        if (native_blocks_per_head == 1 && kv_row + 3 < visible.end)
                        {
                            const auto *block0 = key_block(kv_row + 0, 0);
                            const auto *block1 = key_block(kv_row + 1, 0);
                            const auto *block2 = key_block(kv_row + 2, 0);
                            const auto *block3 = key_block(kv_row + 3, 0);
                            float scale0 = 0.0f;
                            float scale1 = 0.0f;
                            float scale2 = 0.0f;
                            float scale3 = 0.0f;
                            std::memcpy(&scale0, block0, sizeof(float));
                            std::memcpy(&scale1, block1, sizeof(float));
                            std::memcpy(&scale2, block2, sizeof(float));
                            std::memcpy(&scale3, block3, sizeof(float));
                            std::int32_t dot0 = 0;
                            std::int32_t dot1 = 0;
                            std::int32_t dot2 = 0;
                            std::int32_t dot3 = 0;
                            dot_i16_i16_i32_vnni_4row(
                                scratch.query,
                                reinterpret_cast<const std::int16_t *>(
                                    block0 + QS_OFFSET),
                                reinterpret_cast<const std::int16_t *>(
                                    block1 + QS_OFFSET),
                                reinterpret_cast<const std::int16_t *>(
                                    block2 + QS_OFFSET),
                                reinterpret_cast<const std::int16_t *>(
                                    block3 + QS_OFFSET),
                                head_dim,
                                dot0,
                                dot1,
                                dot2,
                                dot3,
                                q16_bound);
                            const float values[4]{
                                static_cast<float>(dot0) *
                                    scratch.combined_query_scale * scale0,
                                static_cast<float>(dot1) *
                                    scratch.combined_query_scale * scale1,
                                static_cast<float>(dot2) *
                                    scratch.combined_query_scale * scale2,
                                static_cast<float>(dot3) *
                                    scratch.combined_query_scale * scale3,
                            };
                            for (int lane = 0; lane < 4; ++lane)
                            {
                                scores[static_cast<std::size_t>(
                                    kv_row + lane - tile_begin)] = values[lane];
                                block_max = std::max(block_max, values[lane]);
                            }
                            kv_row += 4;
                            continue;
                        }

                        float score = 0.0f;
                        for (std::size_t block = 0;
                             block < native_blocks_per_head;
                             ++block)
                        {
                            const auto *stored = key_block(kv_row, block);
                            float stored_scale = 0.0f;
                            std::memcpy(
                                &stored_scale,
                                stored,
                                sizeof(float));
                            const int elements = static_cast<int>(std::min(
                                block_elems,
                                static_cast<std::size_t>(head_dim) -
                                    block * block_elems));
                            const std::int32_t dot = dot_i16_i16_i32(
                                scratch.query + block * block_elems,
                                reinterpret_cast<const std::int16_t *>(
                                    stored + QS_OFFSET),
                                elements, q16_bound);
                            score += static_cast<float>(dot) *
                                     scratch.combined_query_scale *
                                     stored_scale;
                        }
                        scores[static_cast<std::size_t>(kv_row - tile_begin)] =
                            score;
                        block_max = std::max(block_max, score);
                        ++kv_row;
                    }
                };

                const auto accumulate_tile = [&](int,
                                                 const Q16RowScratch &scratch,
                                                 int tile_begin,
                                                 CPUFA2VisibleTile visible,
                                                 const float *scores,
                                                 float new_m,
                                                 float *partial,
                                                 float &new_l)
                {
                    auto value_block = value_blocks(scratch.kv_head);
                    int kv_row = visible.begin;
                    if (native_blocks_per_head == 1)
                    {
                        for (; kv_row + 3 < visible.end; kv_row += 4)
                        {
                            float probabilities[4];
                            batch_exp_4(
                                scores[static_cast<std::size_t>(kv_row - tile_begin + 0)],
                                scores[static_cast<std::size_t>(kv_row - tile_begin + 1)],
                                scores[static_cast<std::size_t>(kv_row - tile_begin + 2)],
                                scores[static_cast<std::size_t>(kv_row - tile_begin + 3)],
                                new_m,
                                probabilities[0],
                                probabilities[1],
                                probabilities[2],
                                probabilities[3]);
                            new_l += probabilities[0] + probabilities[1] +
                                     probabilities[2] + probabilities[3];
                            const auto *block0 = value_block(kv_row + 0, 0);
                            const auto *block1 = value_block(kv_row + 1, 0);
                            const auto *block2 = value_block(kv_row + 2, 0);
                            const auto *block3 = value_block(kv_row + 3, 0);
                            float scale0 = 0.0f;
                            float scale1 = 0.0f;
                            float scale2 = 0.0f;
                            float scale3 = 0.0f;
                            std::memcpy(&scale0, block0, sizeof(float));
                            std::memcpy(&scale1, block1, sizeof(float));
                            std::memcpy(&scale2, block2, sizeof(float));
                            std::memcpy(&scale3, block3, sizeof(float));
                            accum_weighted_v_q16_4row(
                                partial,
                                reinterpret_cast<const std::int16_t *>(
                                    block0 + QS_OFFSET),
                                probabilities[0] * scale0,
                                reinterpret_cast<const std::int16_t *>(
                                    block1 + QS_OFFSET),
                                probabilities[1] * scale1,
                                reinterpret_cast<const std::int16_t *>(
                                    block2 + QS_OFFSET),
                                probabilities[2] * scale2,
                                reinterpret_cast<const std::int16_t *>(
                                    block3 + QS_OFFSET),
                                probabilities[3] * scale3,
                                head_dim);
                        }
                    }

                    for (; kv_row < visible.end; ++kv_row)
                    {
                        const float probability = std::exp(
                            scores[static_cast<std::size_t>(kv_row - tile_begin)] -
                            new_m);
                        new_l += probability;
                        for (std::size_t block = 0;
                             block < native_blocks_per_head;
                             ++block)
                        {
                            const auto *stored = value_block(kv_row, block);
                            float stored_scale = 0.0f;
                            std::memcpy(
                                &stored_scale,
                                stored,
                                sizeof(float));
                            const int elements = static_cast<int>(std::min(
                                block_elems,
                                static_cast<std::size_t>(head_dim) -
                                    block * block_elems));
                            accum_weighted_v_q16(
                                partial + block * block_elems,
                                reinterpret_cast<const std::int16_t *>(
                                    stored + QS_OFFSET),
                                probability * stored_scale,
                                elements);
                        }
                    }
                };

                const auto finalize_row = [&](int row,
                                              float *merged,
                                              float merged_l)
                {
                    if (merged_l > 0.0f)
                    {
                        scale_vec(
                            merged,
                            1.0f / merged_l,
                            head_dim,
                            cpu_supports_avx512());
                    }
                    std::memcpy(
                        output + static_cast<std::size_t>(row / n_heads) * q_stride +
                            static_cast<std::size_t>(row % n_heads) * head_dim,
                        merged,
                        static_cast<std::size_t>(head_dim) * sizeof(float));
                };

                return executePartitionedAttention<Q16RowScratch>(
                    planKVTraversal(n_heads, n_kv_heads, head_start, gqa_n_rep, kv_len,
                        q16_head_row_bytes, q16_head_row_bytes),
                    seq_len,
                    n_heads,
                    kv_len,
                    head_dim,
                    kv_tile,
                    causal,
                    execution_policy,
                    prepare_row,
                    visible_tile,
                    score_tile,
                    accumulate_tile,
                    finalize_row);
            }

            const bool partition_query_rows = seq_len > 1;
            const int attention_tasks =
                partition_query_rows ? n_heads * seq_len : n_heads;

            cpu::CPUWorkshareTiming timing(profiling_enabled);
            auto work = timing.worker([&](cpu::CPUWorkshareTiming::Counters &sample)
            {
                auto &qk_duration_ns = sample.qk_ns;
                auto &v_duration_ns = sample.value_ns;
                alignas(64) int16_t q_i16_buf[detail::kMaxI16RowStride];

#pragma omp for schedule(static)
                for (int task = 0; task < attention_tasks; ++task)
                {
                    /*
                     * Quantized prefill follows the same physical query policy
                     * as FP32: one task owns one complete output row.  Keeping
                     * the entire row inside a task preserves VNNI dot-product
                     * and online-softmax order while allowing TP shards with
                     * fewer heads than cores to use their full worker team.
                     */
                    const int h = partition_query_rows
                                      ? task / seq_len
                                      : task;
                    const int q_begin = partition_query_rows
                                            ? task % seq_len
                                            : 0;
                    const int q_end = partition_query_rows
                                          ? q_begin + 1
                                          : seq_len;

                    // GQA mapping: replicated KV uses global head position;
                    // sharded KV uses local indexing (see compute_flash_fp32 comment).
                    const int kv_h = (gqa_n_rep > 0)
                                         ? (head_start + h) / heads_per_kv
                                         : h / heads_per_kv;

                    // Hoist per-head block layout invariants. Q16_1 KV caches
                    // may be either [position][head][dim] or [head][position][dim].
                    // The grouped verifier must read the same logical cache
                    // rows as serial decode, so both layouts share the same
                    // address formula as every native Q16 attention regime.
                    const size_t blocks_per_head = native_blocks_per_head;

                    auto key_block = key_blocks(kv_h);
                    auto value_block = value_blocks(kv_h);

                    float block_scores[detail::kMaxKVTile];

                    for (int q_pos = q_begin; q_pos < q_end; ++q_pos)
                    {
                        float *out = output + static_cast<size_t>(q_pos) * q_stride + static_cast<size_t>(h) * head_dim;
                        std::fill(out, out + head_dim, 0.0f);

                        float running_m = -std::numeric_limits<float>::infinity();
                        float running_l = 0.0f;

                        const float *q_ptr = query_head(q_pos, h);
                        const int q_abs = position_offset + q_pos;

                        // Quantize Q to int16 once per (head, q_pos)
                        const float q_scale = quantize_row_i16_i12(
                            q_ptr, q_i16_buf, head_dim, QMAX);
                        const float qk_combined_scale = q_scale * scale;

                        // KV tile loop
                        for (int k0 = 0; k0 < kv_len; k0 += kv_tile)
                        {
                            const int k1 = std::min(k0 + kv_tile, kv_len);
                            float block_max = -std::numeric_limits<float>::infinity();

                            const int blk = k1 - k0;

                            // Valid window for causal/sliding-window masking
                            int valid_start = k0;
                            int valid_end = k1;
                            if (window_size > 0)
                                valid_start = std::max(valid_start, q_abs - window_size + 1);
                            if (causal)
                                valid_end = std::min(valid_end, q_abs + 1);
                            valid_start = std::max(k0, std::min(valid_start, k1));
                            valid_end = std::max(k0, std::min(valid_end, k1));

                            // Fill masked positions
                            for (int k = k0; k < valid_start; ++k)
                                block_scores[static_cast<size_t>(k - k0)] = -std::numeric_limits<float>::infinity();
                            for (int k = valid_end; k < k1; ++k)
                                block_scores[static_cast<size_t>(k - k0)] = -std::numeric_limits<float>::infinity();

                            const auto qk_start = profiling_enabled
                                                      ? std::chrono::steady_clock::now()
                                                      : std::chrono::steady_clock::time_point();

                            // --- QK Phase: VNNI int16 dot products ---
                            for (int k = valid_start; k < valid_end;)
                            {
                                if (blocks_per_head == 1)
                                {
                                    // Fast path: 1 block per head
                                    if (k + 3 < valid_end)
                                    {
                                        const auto *b0 = key_block(k + 0, 0);
                                        const auto *b1 = key_block(k + 1, 0);
                                        const auto *b2 = key_block(k + 2, 0);
                                        const auto *b3 = key_block(k + 3, 0);

                                        if (k + 7 < valid_end)
                                        {
                                            detail::prefetchCPUAttentionL1(key_block(k + 4, 0));
                                            detail::prefetchCPUAttentionL1(key_block(k + 5, 0));
                                            detail::prefetchCPUAttentionL1(key_block(k + 6, 0));
                                            detail::prefetchCPUAttentionL1(key_block(k + 7, 0));
                                        }

                                        float kd0, kd1, kd2, kd3;
                                        std::memcpy(&kd0, b0, sizeof(float));
                                        std::memcpy(&kd1, b1, sizeof(float));
                                        std::memcpy(&kd2, b2, sizeof(float));
                                        std::memcpy(&kd3, b3, sizeof(float));

                                        const int16_t *k_qs0 = reinterpret_cast<const int16_t *>(b0 + QS_OFFSET);
                                        const int16_t *k_qs1 = reinterpret_cast<const int16_t *>(b1 + QS_OFFSET);
                                        const int16_t *k_qs2 = reinterpret_cast<const int16_t *>(b2 + QS_OFFSET);
                                        const int16_t *k_qs3 = reinterpret_cast<const int16_t *>(b3 + QS_OFFSET);

                                        int32_t dot0, dot1, dot2, dot3;
                                        dot_i16_i16_i32_vnni_4row(
                                            q_i16_buf, k_qs0, k_qs1, k_qs2, k_qs3,
                                            head_dim, dot0, dot1, dot2, dot3, q16_bound);

                                        float s0 = static_cast<float>(dot0) * qk_combined_scale * kd0;
                                        float s1 = static_cast<float>(dot1) * qk_combined_scale * kd1;
                                        float s2 = static_cast<float>(dot2) * qk_combined_scale * kd2;
                                        float s3 = static_cast<float>(dot3) * qk_combined_scale * kd3;

                                        block_scores[static_cast<size_t>(k - k0 + 0)] = s0;
                                        block_scores[static_cast<size_t>(k - k0 + 1)] = s1;
                                        block_scores[static_cast<size_t>(k - k0 + 2)] = s2;
                                        block_scores[static_cast<size_t>(k - k0 + 3)] = s3;
                                        block_max = std::max(block_max, std::max(std::max(s0, s1), std::max(s2, s3)));
                                        k += 4;
                                        continue;
                                    }

                                    // Scalar tail
                                    const auto *blk_s = key_block(k, 0);
                                    float kd;
                                    std::memcpy(&kd, blk_s, sizeof(float));
                                    const int16_t *k_qs = reinterpret_cast<const int16_t *>(blk_s + QS_OFFSET);
                                    int32_t dot = dot_i16_i16_i32(q_i16_buf, k_qs, head_dim, q16_bound);
                                    float s = static_cast<float>(dot) * qk_combined_scale * kd;
                                    block_scores[static_cast<size_t>(k - k0)] = s;
                                    block_max = std::max(block_max, s);
                                    ++k;
                                }
                                else
                                {
                                    // Multi-block-per-head fallback
                                    float s = 0.0f;
                                    for (size_t bi = 0; bi < blocks_per_head; ++bi)
                                    {
                                        const auto *blk_ptr = key_block(k, bi);
                                        float kd;
                                        std::memcpy(&kd, blk_ptr, sizeof(float));
                                        const int16_t *k_qs = reinterpret_cast<const int16_t *>(blk_ptr + QS_OFFSET);
                                        const int elem_count = static_cast<int>(
                                            std::min(block_elems, static_cast<size_t>(head_dim) - bi * block_elems));
                                        int32_t dot = dot_i16_i16_i32(
                                            q_i16_buf + bi * block_elems, k_qs, elem_count, q16_bound);
                                        s += static_cast<float>(dot) * q_scale * kd;
                                    }
                                    s *= scale;
                                    block_scores[static_cast<size_t>(k - k0)] = s;
                                    block_max = std::max(block_max, s);
                                    ++k;
                                }
                            }

                            if (profiling_enabled)
                                qk_duration_ns += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - qk_start)
                                        .count());

                            // --- Online softmax correction ---
                            const float new_m = std::max(running_m, block_max);
                            const float alpha = std::isfinite(running_m)
                                                    ? std::exp(running_m - new_m)
                                                    : 0.0f;
                            scale_vec(out, alpha, head_dim, cpu_supports_avx512());
                            float new_l = running_l * alpha;

                            // --- V Phase: Q16_1 V weighted accumulation ---
                            const auto v_start = profiling_enabled
                                                     ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point();

                            if (blocks_per_head == 1)
                            {
                                int k = valid_start;
                                for (; k + 3 < valid_end; k += 4)
                                {
                                    if (k + 7 < valid_end)
                                    {
                                        detail::prefetchCPUAttentionL1(value_block(k + 4, 0));
                                        detail::prefetchCPUAttentionL1(value_block(k + 5, 0));
                                        detail::prefetchCPUAttentionL1(value_block(k + 6, 0));
                                        detail::prefetchCPUAttentionL1(value_block(k + 7, 0));
                                    }

                                    alignas(16) float pp[4];
                                    batch_exp_4(
                                        block_scores[static_cast<size_t>(k - k0 + 0)],
                                        block_scores[static_cast<size_t>(k - k0 + 1)],
                                        block_scores[static_cast<size_t>(k - k0 + 2)],
                                        block_scores[static_cast<size_t>(k - k0 + 3)],
                                        new_m,
                                        pp[0], pp[1], pp[2], pp[3]);
                                    new_l += pp[0] + pp[1] + pp[2] + pp[3];

                                    const auto *vb0 = value_block(k + 0, 0);
                                    const auto *vb1 = value_block(k + 1, 0);
                                    const auto *vb2 = value_block(k + 2, 0);
                                    const auto *vb3 = value_block(k + 3, 0);

                                    float vd0, vd1, vd2, vd3;
                                    std::memcpy(&vd0, vb0, sizeof(float));
                                    std::memcpy(&vd1, vb1, sizeof(float));
                                    std::memcpy(&vd2, vb2, sizeof(float));
                                    std::memcpy(&vd3, vb3, sizeof(float));

                                    accum_weighted_v_q16_4row(
                                        out,
                                        reinterpret_cast<const int16_t *>(vb0 + QS_OFFSET), pp[0] * vd0,
                                        reinterpret_cast<const int16_t *>(vb1 + QS_OFFSET), pp[1] * vd1,
                                        reinterpret_cast<const int16_t *>(vb2 + QS_OFFSET), pp[2] * vd2,
                                        reinterpret_cast<const int16_t *>(vb3 + QS_OFFSET), pp[3] * vd3,
                                        head_dim);
                                }

                                // Scalar tail
                                for (; k < valid_end; ++k)
                                {
                                    const float p = std::exp(block_scores[static_cast<size_t>(k - k0)] - new_m);
                                    new_l += p;
                                    const auto *blk_ptr = value_block(k, 0);
                                    float vd;
                                    std::memcpy(&vd, blk_ptr, sizeof(float));
                                    accum_weighted_v_q16(out,
                                                         reinterpret_cast<const int16_t *>(blk_ptr + QS_OFFSET),
                                                         p * vd, head_dim);
                                }
                            }
                            else
                            {
                                // Native multi-block implementation.
                                for (int k = valid_start; k < valid_end; ++k)
                                {
                                    const float p = std::exp(block_scores[static_cast<size_t>(k - k0)] - new_m);
                                    new_l += p;
                                    for (size_t bi = 0; bi < blocks_per_head; ++bi)
                                    {
                                        const auto *blk_ptr = value_block(k, bi);
                                        float vd;
                                        std::memcpy(&vd, blk_ptr, sizeof(float));
                                        const int16_t *v_qs = reinterpret_cast<const int16_t *>(blk_ptr + QS_OFFSET);
                                        const int elem_count = static_cast<int>(
                                            std::min(block_elems, static_cast<size_t>(head_dim) - bi * block_elems));
                                        accum_weighted_v_q16(
                                            out + bi * block_elems, v_qs, p * vd, elem_count);
                                    }
                                }
                            }

                            if (profiling_enabled)
                                v_duration_ns += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - v_start)
                                        .count());

                            running_m = new_m;
                            running_l = new_l;
                        } // end KV tile loop

                        // Final normalisation
                        if (running_l > 0.0f)
                        {
                            const float inv_l = 1.0f / running_l;
                            scale_vec(out, inv_l, head_dim, cpu_supports_avx512());
                        }
                    } // end q_pos loop
                } // end head loop
            });

            // Threading: prefill has enough work for all threads.
            OMP_WORKSHARE_REGION(work);
            timing.publish([](std::uint64_t qk, std::uint64_t value, int workers)
            {
                KernelProfiler::recordParallel(KernelType::ATTENTION_QK, qk, workers);
                KernelProfiler::recordParallel(KernelType::ATTENTION_V, value, workers);
            });
            return true;
        }
#endif // (__AVX512F__ && __AVX512VNNI__) || __AVX2__


        // =================================================================
        // Q8_1 inline-dequant helpers for fused attention
        // =================================================================

        /**
         * @brief Inline Q8_1 dot product: dot(Q_fp32, dequant(K_q8_1_block))
         *
         * For each of the 32 int8 values in K_block: float_k = qs[i] * scale
         * Then computes dot(Q_slice, float_k) using AVX-512.
         *
         * @param q_fp32  Pointer to 32 FP32 Q elements (aligned to current block offset)
         * @param k_block Pointer to Q8_1Block
         * @return FP32 partial dot product for this block
         */
        static inline float dot_q_fp32_k_q8_1_block(
            const float *q_fp32, const Q8_1Block *k_block)
        {
#if defined(__AVX512F__) && defined(__F16C__)
            // Scale: uint16_t d is FP16-encoded
            const float k_scale = _cvtsh_ss(k_block->d);
            const __m512 vscale = _mm512_set1_ps(k_scale);

            // Load 32 int8 → 2×16 int32 → 2×16 FP32
            const __m256i qs_raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(k_block->qs));
            // Lower 16 bytes → 16×int32
            const __m512i lo_i32 = _mm512_cvtepi8_epi32(_mm256_castsi256_si128(qs_raw));
            // Upper 16 bytes → 16×int32
            const __m512i hi_i32 = _mm512_cvtepi8_epi32(_mm256_extracti128_si256(qs_raw, 1));

            const __m512 lo_f = _mm512_mul_ps(_mm512_cvtepi32_ps(lo_i32), vscale);
            const __m512 hi_f = _mm512_mul_ps(_mm512_cvtepi32_ps(hi_i32), vscale);

            // Dot product with Q
            const __m512 q0 = _mm512_loadu_ps(q_fp32);
            const __m512 q1 = _mm512_loadu_ps(q_fp32 + 16);
            const __m512 prod0 = _mm512_mul_ps(q0, lo_f);
            const __m512 prod1 = _mm512_fmadd_ps(q1, hi_f, prod0);

            return _mm512_reduce_add_ps(prod1);
#else
            const float k_scale = fp16_to_fp32(k_block->d);
            float dot = 0.0f;
            for (int i = 0; i < 32; ++i)
                dot += q_fp32[i] * (static_cast<float>(k_block->qs[i]) * k_scale);
            return dot;
#endif
        }

        /**
         * @brief Accumulate weighted dequantized Q8_1 V block into output.
         *
         * Round combined=weight*scale, then intentionally FMA each original
         * signed code into the numerator. Native ISA leaves share one checked
         * original-block authority; no decoded value row or scalar replacement.
         *
         * @param out     Output accumulator (32 floats at current block offset)
         * @param v_block Pointer to Q8_1Block for V
         * @param weight  Softmax probability × block scale already combined? No — just prob
         */
        static inline void accum_weighted_v_q8_1_block(
            float *out, const Q8_1Block *v_block, float weight)
        {
            cpu::q8_attention::accumulateValueBlock({out,32},*v_block,weight);
        }

        /**
         * @brief Native Q8_1 flash attention for every positive query-row count.
         *
         * Reads K and V directly as Q8_1 blocks, performing inline int8→float
         * dequantization in the dot product and V accumulation inner loops.
         * Eliminates FP32 shadow buffers (~440 MB for 7B models with 8K context).
         *
         * Layout support: POSITION_MAJOR [pos][n_kv_heads * blocks_per_head]
         * and HEAD_MAJOR [head][pos][blocks_per_head].
         */
        bool compute_q8kv(
            const float *Q,
            const Q8_1Tensor *K_q8, const Q8_1Tensor *V_q8,
            float *output,
            int seq_len, int kv_len,
            int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView &kv_logical_view = {})
        {
            KERNEL_PROFILE_SCOPE(KernelType::ATTENTION);

            if (!Q || !K_q8 || !V_q8 || !output)
                return false;
            if (seq_len <= 0 || kv_len <= 0 || n_heads <= 0 ||
                n_kv_heads <= 0 || head_dim <= 0)
                return false;
            if (gqa_n_rep <= 0 && n_heads % n_kv_heads != 0)
                return false;
            if (!kv_logical_view.validFor(kv_len))
                return false;

            const auto physical_kv_row = [&](int logical_row) -> std::size_t
            {
                return static_cast<std::size_t>(
                    kv_logical_view.physicalRow(logical_row));
            };

            const int heads_per_kv = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
            const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

            constexpr size_t BLOCK_SIZE = Q8_1Block::BLOCK_SIZE; // 32
            const size_t blocks_per_head = (static_cast<size_t>(head_dim) + BLOCK_SIZE - 1) / BLOCK_SIZE;

            // Detect layout from K tensor shape
            const Q8_1Block *k_blocks = K_q8->typed_data();
            const Q8_1Block *v_blocks = V_q8->typed_data();
            if (!k_blocks || !v_blocks)
                return false;

            // blocks_per_row for the K tensor: cols / BLOCK_SIZE
            const size_t k_cols = K_q8->shape().size() > 1 ? K_q8->shape()[1] : K_q8->shape()[0];
            const size_t blocks_per_kv_row = (k_cols + BLOCK_SIZE - 1) / BLOCK_SIZE;

            // HEAD_MAJOR: blocks_per_row == blocks_per_head (one head per row)
            // POSITION_MAJOR: blocks_per_row == n_kv_heads * blocks_per_head
            const bool is_head_major = (blocks_per_kv_row == blocks_per_head && n_kv_heads > 1);
            const size_t rows_per_head = is_head_major
                                             ? (K_q8->shape()[0] / static_cast<size_t>(n_kv_heads))
                                             : 0;
            const std::size_t physical_rows = is_head_major
                                                  ? rows_per_head
                                                  : K_q8->shape()[0];
            if (!kv_logical_view.isContiguous() &&
                static_cast<std::size_t>(
                    kv_logical_view.physical_row_capacity) != physical_rows)
            {
                return false;
            }

            const std::size_t q8_head_row_bytes =
                blocks_per_head * sizeof(Q8_1Block);
            const int kv_tile = detail::selectCPUFlashKVTile(
                cpu::fa2_policy::CPUFA2KVStoragePair::Q8_1,
                head_dim,
                kv_len,
                q8_head_row_bytes,
                q8_head_row_bytes,
                launch_policy_.explicit_kv_tile);

            const auto &hpol = execution_policy.q81_hadamard;
            const bool rotate_q = (hpol.k_basis != kv_hadamard::KVHadamardBasis::None);
            const bool rotate_v = (hpol.v_basis != kv_hadamard::KVHadamardBasis::None);

            /** Per-worker immutable addresses for one Q8 attention row. */
            struct Q8RowScratch
            {
                const float *query = nullptr;
                std::size_t head_base = 0;
                alignas(64) float rotated_q[512]{};
                std::vector<float> rotated_q_heap;
            };

            const auto prepare_row = [&](int row, Q8RowScratch &scratch)
            {
                const int query_position = row / n_heads;
                const int h = row % n_heads;
                const int kv_h = (gqa_n_rep > 0)
                                     ? (head_start + h) / heads_per_kv
                                     : h / heads_per_kv;
                const float *raw_q =
                    Q + static_cast<std::size_t>(query_position) *
                            n_heads * head_dim +
                    static_cast<std::size_t>(h) * head_dim;
                if (rotate_q)
                {
                    float *dst_q = scratch.rotated_q;
                    if (head_dim > 512)
                    {
                        scratch.rotated_q_heap.resize(static_cast<std::size_t>(head_dim));
                        dst_q = scratch.rotated_q_heap.data();
                    }
                    kv_hadamard::applyForwardHadamardHost(raw_q, dst_q, head_dim, hpol.k_basis, hpol.rotary_dim);
                    scratch.query = dst_q;
                }
                else
                {
                    scratch.query = raw_q;
                }
                scratch.head_base = is_head_major
                                        ? static_cast<std::size_t>(kv_h) *
                                              rows_per_head * blocks_per_head
                                        : static_cast<std::size_t>(kv_h) *
                                              blocks_per_head;
            };

            const auto visible_tile = [&](int row,
                                          int tile_begin,
                                          int tile_end)
            {
                const int absolute_position =
                    position_offset + row / n_heads;
                int visible_begin = tile_begin;
                if (window_size > 0)
                {
                    visible_begin = std::max(
                        visible_begin,
                        absolute_position - window_size + 1);
                }
                const int visible_end = causal
                                            ? std::min(
                                                  tile_end,
                                                  absolute_position + 1)
                                            : tile_end;
                return CPUFA2VisibleTile{
                    .begin = std::max(
                        tile_begin,
                        std::min(visible_begin, tile_end)),
                    .end = std::max(
                        tile_begin,
                        std::min(visible_end, tile_end)),
                };
            };

            const auto score_tile = [&](int,
                                        const Q8RowScratch &scratch,
                                        int tile_begin,
                                        CPUFA2VisibleTile visible,
                                        float *scores,
                                        float &block_max)
            {
                for (int kv_row = visible.begin;
                     kv_row < visible.end;
                     ++kv_row)
                {
                    float dot = 0.0f;
                    for (std::size_t block = 0;
                         block < blocks_per_head;
                         ++block)
                    {
                        const std::size_t block_index = is_head_major
                                                            ? scratch.head_base +
                                                                  physical_kv_row(kv_row) *
                                                                      blocks_per_head +
                                                                  block
                                                            : physical_kv_row(kv_row) *
                                                                      blocks_per_kv_row +
                                                                  scratch.head_base +
                                                                  block;
                        dot += dot_q_fp32_k_q8_1_block(
                            scratch.query + block * BLOCK_SIZE,
                            &k_blocks[block_index]);
                    }
                    const float score = dot * scale;
                    scores[static_cast<std::size_t>(kv_row - tile_begin)] =
                        score;
                    block_max = std::max(block_max, score);

                    if (kv_row + 1 < visible.end)
                    {
                        const std::size_t next_index = is_head_major
                                                           ? scratch.head_base +
                                                                 physical_kv_row(kv_row + 1) *
                                                                     blocks_per_head
                                                           : physical_kv_row(kv_row + 1) *
                                                                     blocks_per_kv_row +
                                                                 scratch.head_base;
                        detail::prefetchCPUAttentionL1(&k_blocks[next_index]);
                    }
                }
            };

            const auto accumulate_tile = [&](int,
                                             const Q8RowScratch &scratch,
                                             int tile_begin,
                                             CPUFA2VisibleTile visible,
                                             const float *scores,
                                             float new_m,
                                             float *partial,
                                             float &new_l)
            {
                for (int kv_row = visible.begin;
                     kv_row < visible.end;
                     ++kv_row)
                {
                    const float probability = std::exp(
                        scores[static_cast<std::size_t>(kv_row - tile_begin)] -
                        new_m);
                    new_l += probability;
                    for (std::size_t block = 0;
                         block < blocks_per_head;
                         ++block)
                    {
                        const std::size_t block_index = is_head_major
                                                            ? scratch.head_base +
                                                                  physical_kv_row(kv_row) *
                                                                      blocks_per_head +
                                                                  block
                                                            : physical_kv_row(kv_row) *
                                                                      blocks_per_kv_row +
                                                                  scratch.head_base +
                                                                  block;
                        accum_weighted_v_q8_1_block(
                            partial + block * BLOCK_SIZE,
                            &v_blocks[block_index],
                            probability);
                    }

                    if (kv_row + 1 < visible.end)
                    {
                        const std::size_t next_index = is_head_major
                                                           ? scratch.head_base +
                                                                 physical_kv_row(kv_row + 1) *
                                                                     blocks_per_head
                                                           : physical_kv_row(kv_row + 1) *
                                                                     blocks_per_kv_row +
                                                                 scratch.head_base;
                        detail::prefetchCPUAttentionL1(&v_blocks[next_index]);
                    }
                }
            };

            const auto finalize_row = [&](int row,
                                          float *merged,
                                          float merged_l)
            {
                if (merged_l > 0.0f)
                {
                    scale_vec(
                        merged,
                        1.0f / merged_l,
                        head_dim,
                        activeISALevel() == ISALevel::AVX512);
                }
                float *dst_out =
                    output + static_cast<std::size_t>(row / n_heads) *
                                 n_heads * head_dim +
                    static_cast<std::size_t>(row % n_heads) * head_dim;
                if (rotate_v)
                {
                    kv_hadamard::applyInverseHadamardHost(merged, dst_out, head_dim, hpol.v_basis, 0);
                }
                else
                {
                    std::memcpy(
                        dst_out,
                        merged,
                        static_cast<std::size_t>(head_dim) * sizeof(float));
                }
            };

            return executePartitionedAttention<Q8RowScratch>(
                planKVTraversal(n_heads, n_kv_heads, head_start, gqa_n_rep, kv_len,
                    q8_head_row_bytes, q8_head_row_bytes),
                seq_len,
                n_heads,
                kv_len,
                head_dim,
                kv_tile,
                causal,
                execution_policy,
                prepare_row,
                visible_tile,
                score_tile,
                accumulate_tile,
                finalize_row);
        }

        /**
         * @brief Native FP16/BF16 attention for every positive query-row count.
         *
         * Reads K and V directly in their two-byte storage format and converts
         * each vector register in place. The direct path is available to AVX2,
         * AVX-512, and scalar builds; no ISA configuration is permitted to
         * materialize a persistent FP32 cache as an execution substitute.
         *
         * @tparam Format Native FP16 or BF16 bit interpretation.
         * @tparam Paged Read the rows from serving pages; the arithmetic is the same.
         */
        template <Native16BitKVFormat Format, bool Paged = false>
        bool compute_native16kv(
            const float *Q,
            const uint16_t *K_native, const uint16_t *V_native,
            float *output,
            int seq_len, int kv_len,
            int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView &kv_logical_view = {},
            const CPUNativePagedKVView *paged = nullptr)
        {
            KERNEL_PROFILE_SCOPE(KernelType::ATTENTION);
            static_assert(!Paged || Format == Native16BitKVFormat::FP16, "Serving pages have no bf16 codec");

            if (!Q || (Paged ? !paged : !K_native || !V_native) || !output)
                return false;
            if (seq_len <= 0 || kv_len <= 0 || n_heads <= 0 ||
                n_kv_heads <= 0 || head_dim <= 0)
                return false;
            if (gqa_n_rep <= 0 && n_heads % n_kv_heads != 0)
                return false;
            if (!kv_logical_view.validFor(kv_len))
                return false;
            if (!Paged && !admitInvocation(declaredRequest(Q, K_native, V_native, output, seq_len,
                    physicalKVRows(kv_logical_view, kv_len), n_heads, n_kv_heads, head_dim,
                    head_start, gqa_n_rep, sizeof(std::uint16_t))))
                return false;

            const auto physical_kv_row = [&](int logical_row) -> std::size_t
            {
                return static_cast<std::size_t>(
                    kv_logical_view.physicalRow(logical_row));
            };

            const int heads_per_kv = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
            const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            const int q_stride = n_heads * head_dim;
            const int kv_stride = n_kv_heads * head_dim;

            const std::size_t native_head_row_bytes =
                static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t);
            constexpr auto storage_pair =
                Format == Native16BitKVFormat::FP16
                    ? cpu::fa2_policy::CPUFA2KVStoragePair::FP16
                    : cpu::fa2_policy::CPUFA2KVStoragePair::BF16;
            const int kv_tile = detail::selectCPUFlashKVTile(
                storage_pair,
                head_dim,
                kv_len,
                native_head_row_bytes,
                native_head_row_bytes,
                launch_policy_.explicit_kv_tile);

            /** Per-worker immutable addresses for one native 16-bit row. */
            struct Native16BitRowScratch
            {
                const float *query = nullptr;
                const std::uint16_t *key = nullptr;
                const std::uint16_t *value = nullptr;
            };

            const auto prepare_row = [&](int row,
                                         Native16BitRowScratch &scratch)
            {
                const int query_position = row / n_heads;
                const int h = row % n_heads;
                const int kv_h = (gqa_n_rep > 0)
                                     ? (head_start + h) / heads_per_kv
                                     : h / heads_per_kv;
                scratch.query =
                    Q + static_cast<std::size_t>(query_position) * q_stride +
                    static_cast<std::size_t>(h) * head_dim;
                if constexpr (!Paged)
                {
                    scratch.key = K_native + static_cast<std::size_t>(kv_h) * head_dim;
                    scratch.value = V_native + static_cast<std::size_t>(kv_h) * head_dim;
                }
            };

            const auto visible_tile = [&](int row,
                                          int tile_begin,
                                          int tile_end)
            {
                const int absolute_position =
                    position_offset + row / n_heads;
                int visible_begin = tile_begin;
                if (window_size > 0)
                {
                    visible_begin = std::max(
                        visible_begin,
                        absolute_position - window_size + 1);
                }
                const int visible_end = causal
                                            ? std::min(
                                                  tile_end,
                                                  absolute_position + 1)
                                            : tile_end;
                return CPUFA2VisibleTile{
                    .begin = std::max(
                        tile_begin,
                        std::min(visible_begin, tile_end)),
                    .end = std::max(
                        tile_begin,
                        std::min(visible_end, tile_end)),
                };
            };

            const auto score_tile = [&](int,
                                        const Native16BitRowScratch &scratch,
                                        int tile_begin,
                                        CPUFA2VisibleTile visible,
                                        float *scores,
                                        float &block_max)
            {
                int kv_row = visible.begin;
                for (; kv_row + 3 < visible.end; kv_row += 4)
                {
                    float score0 = 0.0f;
                    float score1 = 0.0f;
                    float score2 = 0.0f;
                    float score3 = 0.0f;
                    dot_native16_4row<Format>(
                        scratch.query,
                        scratch.key + physical_kv_row(kv_row + 0) * kv_stride,
                        scratch.key + physical_kv_row(kv_row + 1) * kv_stride,
                        scratch.key + physical_kv_row(kv_row + 2) * kv_stride,
                        scratch.key + physical_kv_row(kv_row + 3) * kv_stride,
                        head_dim,
                        score0,
                        score1,
                        score2,
                        score3);
                    score0 *= scale;
                    score1 *= scale;
                    score2 *= scale;
                    score3 *= scale;
                    scores[static_cast<std::size_t>(kv_row - tile_begin + 0)] = score0;
                    scores[static_cast<std::size_t>(kv_row - tile_begin + 1)] = score1;
                    scores[static_cast<std::size_t>(kv_row - tile_begin + 2)] = score2;
                    scores[static_cast<std::size_t>(kv_row - tile_begin + 3)] = score3;
                    block_max = std::max(
                        block_max,
                        std::max(
                            std::max(score0, score1),
                            std::max(score2, score3)));
                }
                for (; kv_row < visible.end; ++kv_row)
                {
                    const float score = dot_native16<Format>(
                                            scratch.query,
                                            scratch.key +
                                                physical_kv_row(kv_row) * kv_stride,
                                            head_dim) *
                                        scale;
                    scores[static_cast<std::size_t>(kv_row - tile_begin)] = score;
                    block_max = std::max(block_max, score);
                }
            };

            const auto accumulate_tile = [&](int,
                                             const Native16BitRowScratch &scratch,
                                             int tile_begin,
                                             CPUFA2VisibleTile visible,
                                             const float *scores,
                                             float new_m,
                                             float *partial,
                                             float &new_l)
            {
                int kv_row = visible.begin;
                for (; kv_row + 3 < visible.end; kv_row += 4)
                {
                    float probability0 = 0.0f;
                    float probability1 = 0.0f;
                    float probability2 = 0.0f;
                    float probability3 = 0.0f;
                    batch_exp_4(
                        scores[static_cast<std::size_t>(kv_row - tile_begin + 0)],
                        scores[static_cast<std::size_t>(kv_row - tile_begin + 1)],
                        scores[static_cast<std::size_t>(kv_row - tile_begin + 2)],
                        scores[static_cast<std::size_t>(kv_row - tile_begin + 3)],
                        new_m,
                        probability0,
                        probability1,
                        probability2,
                        probability3);
                    new_l += probability0 + probability1 +
                             probability2 + probability3;
                    accum_native16_4row<Format>(
                        partial,
                        scratch.value + physical_kv_row(kv_row + 0) * kv_stride,
                        probability0,
                        scratch.value + physical_kv_row(kv_row + 1) * kv_stride,
                        probability1,
                        scratch.value + physical_kv_row(kv_row + 2) * kv_stride,
                        probability2,
                        scratch.value + physical_kv_row(kv_row + 3) * kv_stride,
                        probability3,
                        head_dim);
                }
                for (; kv_row < visible.end; ++kv_row)
                {
                    const float probability = std::exp(
                        scores[static_cast<std::size_t>(kv_row - tile_begin)] -
                        new_m);
                    new_l += probability;
                    accum_native16<Format>(
                        partial,
                        scratch.value +
                            physical_kv_row(kv_row) * kv_stride,
                        probability,
                        head_dim);
                }
            };

            const auto finalize_row = [&](int row,
                                          float *merged,
                                          float merged_l)
            {
                if (merged_l > 0.0f)
                {
                    scale_vec(
                        merged,
                        1.0f / merged_l,
                        head_dim,
                        activeISALevel() == ISALevel::AVX512);
                }
                std::memcpy(
                    output + static_cast<std::size_t>(row / n_heads) *
                                     q_stride +
                        static_cast<std::size_t>(row % n_heads) * head_dim,
                    merged,
                    static_cast<std::size_t>(head_dim) * sizeof(float));
            };

            if constexpr (Format == Native16BitKVFormat::FP16)
            {
                // Span-local logits and accumulators are private to the
                // owning work item. The value tile stays live only while all
                // queries consuming the same four-token group are updated.
                // Both physical modes use this producer.
                const bool profiling_enabled = KernelProfiler::isEnabled();
                const auto clock = [&] {
                    return profiling_enabled ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point{};
                };
                const auto elapsed = [](auto begin, auto end) {
                    return static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
                };
                const auto traversal = planKVTraversal(n_heads, n_kv_heads, head_start, gqa_n_rep, kv_len,
                    native_head_row_bytes, native_head_row_bytes);
                const auto produce = [&](const cpu::fa2_policy::CPUFA2KVTraversalItem &item, int slot,
                    const CPUCanonicalWaveStorage &storage, cpu::CPUWorkshareTiming::Counters &sample) {
                    produceCanonicalHeadSummaries(traversal, item, slot, storage, seq_len, n_heads, head_dim,
                        [&](int kv_head, int live, const auto &outputRow) {
                        const auto rows_of = [&](const std::uint16_t *bank, bool value) {
                            if constexpr (Paged)
                                return [rows = paged->rowsOf(kv_head, value)](int token) mutable {
                                    return reinterpret_cast<const std::uint16_t *>(rows(token));
                                };
                            else
                                return [&, bank](int token) {
                                    return bank + physical_kv_row(token) * kv_stride +
                                        static_cast<std::size_t>(kv_head) * head_dim;
                                };
                        };
                        auto value = rows_of(V_native, true);
                        auto key = rows_of(K_native, false);
                        visitSharedTileRowBatches<Native16BitRowScratch>(item.first_token, item.end_token, live,
                            slot, storage, outputRow, prepare_row, visible_tile,
                            [&](int count, const Native16BitRowScratch *scratch, const CPUCanonicalRowTarget *target,
                                const cpu::fa2_policy::CPUFA2VisibleTokenGroups *groups) {
                            const auto visibility = [&](int local) { return groups[local]; };
                            // Keys are read in place: the dot primitive widens and reduces
                            // each lane exactly as the serial program does, so sharing
                            // needs only consecutive reuse of the same rows.
                            const auto key_phase = clock();
                            cpu::fa2_policy::visitCPUFA2VisibleTokenGroups(
                                item.first_token, item.end_token, count, visibility,
                                [&](int token) {
                                    return std::array<const std::uint16_t *, 4>{
                                        key(token), key(token + 1), key(token + 2), key(token + 3)};
                                },
                                [&](int local, int token, const std::array<const std::uint16_t *, 4> &tile) {
                                    float score[4];
                                    dot_native16_4row<Format>(scratch[local].query, tile[0], tile[1], tile[2],
                                        tile[3], head_dim, score[0], score[1], score[2], score[3]);
                                    auto *scores = target[local].scores + (token - item.first_token);
                                    for (int lane = 0; lane < 4; ++lane) scores[lane] = score[lane] * scale;
                                    auto &maximum = *target[local].maximum;
                                    maximum = std::max(maximum, std::max(std::max(scores[0], scores[1]),
                                        std::max(scores[2], scores[3])));
                                },
                                [&](int local, int token) {
                                    const float score = dot_native16<Format>(scratch[local].query, key(token),
                                        head_dim) * scale;
                                    target[local].scores[token - item.first_token] = score;
                                    auto &maximum = *target[local].maximum;
                                    maximum = std::max(maximum, score);
                                });
                            const auto value_phase = clock();
                            sample.qk_ns += elapsed(key_phase, value_phase);
                            // Values are widened once per four-token group into an L1
                            // FP32 tile shared by every row of this batch.
                            streamFP16ValueSpan(item.first_token, item.end_token, count, head_dim,
                                visibility, value,
                                [&](int local, int token, const FP16ValueTile *tile) {
                                    accumulateFP16ValueTile(target[local].numerator, *tile,
                                        target[local].scores + (token - item.first_token),
                                        *target[local].maximum, *target[local].denominator, head_dim);
                                },
                                [&](int local, int token) {
                                    const float probability = std::exp(
                                        target[local].scores[token - item.first_token] - *target[local].maximum);
                                    *target[local].denominator += probability;
                                    accum_native16<Format>(target[local].numerator, value(token), probability,
                                        head_dim);
                                });
                            sample.value_ns += elapsed(value_phase, clock());
                        });
                        });
                };
                return executeCanonicalAttention(traversal, seq_len, n_heads, kv_len, head_dim, kv_tile, causal,
                    execution_policy, produce, finalize_row);
            }
            return executePartitionedAttention<Native16BitRowScratch>(
                planKVTraversal(n_heads, n_kv_heads, head_start, gqa_n_rep, kv_len,
                    native_head_row_bytes, native_head_row_bytes),
                seq_len,
                n_heads,
                kv_len,
                head_dim,
                kv_tile,
                causal,
                execution_policy,
                prepare_row,
                visible_tile,
                score_tile,
                accumulate_tile,
                finalize_row);
        }

        // =================================================================
        // TurboQuant fused native attention (zero shadow buffers)
        //
        // Exploits the orthogonality of the TQ rotation matrix:
        //   dot(Q, dequant(K)) = (reconstruction_norm/√D) ·
        //                           dot(Π·Q, centroids(K))
        // Pre-rotates Q once per head [O(D²)], then per KV position [O(D)].
        //
        // V accumulation in rotated centroid space, one final Πᵀ at end.
        // Total: O(D² + kv_len·D) instead of O(kv_len·D²).
        // =================================================================
#if defined(__AVX512F__) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
        /**
         * @brief Native TQ4/TQ8 attention for every supported K/V pairing.
         *
         * `KeyTensor` selects the direct key-score codec and `ValueTensor`
         * selects the direct value-accumulation codec. Online-softmax
         * partitioning and reduction are identical for every combination, so
         * adding a storage mode cannot change grouped verifier ordering.
         *
         * @param Q          Query tensor data [seq_len × n_heads × head_dim], FP32
         * @param K_tq       TQ4 or TQ8 K cache tensor (POSITION_MAJOR layout)
         * @param V_tq       TQ4 or TQ8 V cache tensor (POSITION_MAJOR layout)
         * @param output     Output tensor [seq_len × n_heads × head_dim], FP32
         * @param seq_len    Number of logical query rows
         * @param kv_len     Number of cached KV positions
         * @param n_heads    Number of query heads
         * @param n_kv_heads Number of KV heads (GQA: n_heads / n_kv_heads is group size)
         * @param head_dim   Head dimension (64 or 128)
         * @param causal     Whether to apply causal masking
         * @param position_offset Offset for causal masking (typically kv_len - 1 for decode)
         * @return true on success
         */
        template <typename KeyTensor, typename ValueTensor>
        bool compute_tqkv(
            const float *Q,
            const KeyTensor *K_tq,
            const ValueTensor *V_tq,
            float *output,
            int seq_len, int kv_len,
            int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView &kv_logical_view = {})
        {
            static_assert(
                std::is_same_v<KeyTensor, TQ4Tensor> ||
                    std::is_same_v<KeyTensor, TQ8Tensor>,
                "TurboQuant attention supports only native TQ4 or TQ8 K");
            static_assert(
                std::is_same_v<ValueTensor, TQ4Tensor> ||
                    std::is_same_v<ValueTensor, TQ8Tensor>,
                "TurboQuant attention supports only native TQ4 or TQ8 V");
            KERNEL_PROFILE_SCOPE(KernelType::ATTENTION);

            if (!Q || !K_tq || !V_tq || !output)
                return false;
            if (seq_len <= 0 || kv_len <= 0 || n_heads <= 0 ||
                n_kv_heads <= 0 || head_dim <= 0)
                return false;
            if (gqa_n_rep <= 0 && n_heads % n_kv_heads != 0)
                return false;
            if (!kv_logical_view.validFor(kv_len))
                return false;

            const auto physical_kv_row = [&](int logical_row) -> std::size_t
            {
                return static_cast<std::size_t>(
                    kv_logical_view.physicalRow(logical_row));
            };

            // Get TQ context (per-layer, set by the stage).
            // Each KV head uses a DIFFERENT derived rotation: ctx.for_layer(kv_h).
            const TurboQuantContext *tq_ctx = K_tq->turboquant_context();
            if (!tq_ctx || V_tq->turboquant_context() != tq_ctx)
                return false;
            if (K_tq->head_dim() != head_dim ||
                V_tq->head_dim() != head_dim ||
                K_tq->blocks_per_row() <
                    static_cast<std::size_t>(n_kv_heads) ||
                V_tq->blocks_per_row() <
                    static_cast<std::size_t>(n_kv_heads))
                return false;

            const int heads_per_kv = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
            // Combined scale: (1/√D) from TQ dequant descale × (1/√D) from attention = 1/D
            const float combined_scale = 1.0f / static_cast<float>(head_dim);

            // Raw byte access for position-major TQ layout
            const uint8_t *k_raw = K_tq->typed_data();
            const uint8_t *v_raw = V_tq->typed_data();
            if (!k_raw || !v_raw)
                return false;

            const size_t k_block_bytes = K_tq->block_bytes();
            const size_t v_block_bytes = V_tq->block_bytes();
            const size_t k_blocks_per_row = K_tq->blocks_per_row();
            const size_t v_blocks_per_row = V_tq->blocks_per_row();
            const size_t k_row_stride = k_blocks_per_row * k_block_bytes;
            const size_t v_row_stride = v_blocks_per_row * v_block_bytes;

            constexpr auto storage_pair =
                std::is_same_v<KeyTensor, TQ4Tensor>
                    ? (std::is_same_v<ValueTensor, TQ4Tensor>
                           ? cpu::fa2_policy::CPUFA2KVStoragePair::TQ4_TQ4
                           : cpu::fa2_policy::CPUFA2KVStoragePair::TQ4_TQ8)
                    : (std::is_same_v<ValueTensor, TQ4Tensor>
                           ? cpu::fa2_policy::CPUFA2KVStoragePair::TQ8_TQ4
                           : cpu::fa2_policy::CPUFA2KVStoragePair::TQ8_TQ8);
            const int kv_tile = detail::selectCPUFlashKVTile(
                storage_pair,
                head_dim,
                kv_len,
                k_block_bytes,
                v_block_bytes,
                launch_policy_.explicit_kv_tile);

            // V accumulation in rotated space uses 1/√D scaling:
            // rotated_accum accumulates weight × reconstruction_norm × centroids.
            // The 1/√D from TQ descale is deferred to the final inverse rotation step.
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

            /*
             * Rotation is O(D^2), so performing it independently in every
             * context partition would erase the parallel-attention benefit.
             * The caller-owned output row is not observable until completion;
             * use it as the invocation-persistent rotated-Q buffer. All
             * partition producers read it before the reducer overwrites it.
             */
            auto rotate_queries = [&]()
            {
#pragma omp for schedule(static)
                for (int row = 0; row < seq_len * n_heads; ++row)
                {
                    const int query_position = row / n_heads;
                    const int h = row % n_heads;
                    const int kv_h = (gqa_n_rep > 0)
                                         ? (head_start + h) / heads_per_kv
                                         : h / heads_per_kv;
                    const TurboQuantRotation &rotation =
                        tq_ctx->for_layer(kv_h).rotation();
                    apply_rotation(
                        rotation,
                        Q + static_cast<std::size_t>(query_position) *
                                n_heads * head_dim +
                            static_cast<std::size_t>(h) * head_dim,
                        output + static_cast<std::size_t>(query_position) *
                                     n_heads * head_dim +
                            static_cast<std::size_t>(h) * head_dim);
                }
            };
            OMP_WORKSHARE_REGION(rotate_queries);

            /** Per-worker immutable addresses for one TurboQuant row. */
            struct TurboQuantRowScratch
            {
                const float *rotated_query = nullptr;
                std::size_t key_head_offset = 0;
                std::size_t value_head_offset = 0;
            };

            const auto prepare_row = [&](int row,
                                         TurboQuantRowScratch &scratch)
            {
                const int query_position = row / n_heads;
                const int h = row % n_heads;
                const int kv_h = (gqa_n_rep > 0)
                                     ? (head_start + h) / heads_per_kv
                                     : h / heads_per_kv;
                scratch.rotated_query =
                    output + static_cast<std::size_t>(query_position) *
                                 n_heads * head_dim +
                    static_cast<std::size_t>(h) * head_dim;
                scratch.key_head_offset =
                    static_cast<std::size_t>(kv_h) * k_block_bytes;
                scratch.value_head_offset =
                    static_cast<std::size_t>(kv_h) * v_block_bytes;
            };

            const auto visible_tile = [&](int row,
                                          int tile_begin,
                                          int tile_end)
            {
                const int absolute_position =
                    position_offset + row / n_heads;
                int visible_begin = tile_begin;
                if (window_size > 0)
                {
                    visible_begin = std::max(
                        visible_begin,
                        absolute_position - window_size + 1);
                }
                const int visible_end = causal
                                            ? std::min(
                                                  tile_end,
                                                  absolute_position + 1)
                                            : tile_end;
                return CPUFA2VisibleTile{
                    .begin = std::max(
                        tile_begin,
                        std::min(visible_begin, tile_end)),
                    .end = std::max(
                        tile_begin,
                        std::min(visible_end, tile_end)),
                };
            };

            const auto score_tile = [&](int,
                                        const TurboQuantRowScratch &scratch,
                                        int tile_begin,
                                        CPUFA2VisibleTile visible,
                                        float *scores,
                                        float &block_max)
            {
                for (int kv_row = visible.begin;
                     kv_row < visible.end;
                     ++kv_row)
                {
                    if (kv_row + 4 < visible.end)
                    {
                        detail::prefetchCPUAttentionL1(
                            k_raw + physical_kv_row(kv_row + 4) * k_row_stride + scratch.key_head_offset);
                    }
                    const std::uint8_t *key_block =
                        k_raw + physical_kv_row(kv_row) * k_row_stride +
                        scratch.key_head_offset;
                    const float unscaled_score = [&]()
                    {
                        if constexpr (std::is_same_v<KeyTensor, TQ8Tensor>)
                        {
                            return tq8_dot_rotated_q(
                                scratch.rotated_query,
                                key_block,
                                head_dim);
                        }
                        else
                        {
                            return tq4_dot_rotated_q(
                                scratch.rotated_query,
                                key_block,
                                head_dim);
                        }
                    }();
                    const float score = unscaled_score * combined_scale;
                    scores[static_cast<std::size_t>(kv_row - tile_begin)] = score;
                    block_max = std::max(block_max, score);
                }
            };

            const auto accumulate_tile = [&](int,
                                             const TurboQuantRowScratch &scratch,
                                             int tile_begin,
                                             CPUFA2VisibleTile visible,
                                             const float *scores,
                                             float new_m,
                                             float *partial,
                                             float &new_l)
            {
                for (int kv_row = visible.begin;
                     kv_row < visible.end;
                     ++kv_row)
                {
                    if (kv_row + 4 < visible.end)
                    {
                        detail::prefetchCPUAttentionL1(
                            v_raw + physical_kv_row(kv_row + 4) * v_row_stride + scratch.value_head_offset);
                    }
                    const float probability = std::exp(
                        scores[static_cast<std::size_t>(kv_row - tile_begin)] -
                        new_m);
                    new_l += probability;
                    const std::uint8_t *value_block =
                        v_raw + physical_kv_row(kv_row) * v_row_stride +
                        scratch.value_head_offset;
                    if constexpr (std::is_same_v<ValueTensor, TQ8Tensor>)
                    {
                        tq8_accum_weighted(
                            partial,
                            value_block,
                            probability,
                            head_dim);
                    }
                    else
                    {
                        tq4_accum_weighted(
                            partial,
                            value_block,
                            probability,
                            head_dim);
                    }
                }
            };

            const auto finalize_row = [&](int row,
                                          float *merged,
                                          float merged_l)
            {
                if (merged_l > 0.0f)
                {
                    scale_vec(
                        merged,
                        inv_sqrt_d / merged_l,
                        head_dim,
                        false);
                }
                else
                {
                    std::fill(merged, merged + head_dim, 0.0f);
                }

                const int query_position = row / n_heads;
                const int h = row % n_heads;
                const int kv_h = (gqa_n_rep > 0)
                                     ? (head_start + h) / heads_per_kv
                                     : h / heads_per_kv;
                apply_rotation_transpose(
                    tq_ctx->for_layer(kv_h).rotation(),
                    merged,
                    output + static_cast<std::size_t>(query_position) *
                                 n_heads * head_dim +
                        static_cast<std::size_t>(h) * head_dim);
            };

            return executePartitionedAttention<TurboQuantRowScratch>(
                planKVTraversal(n_heads, n_kv_heads, head_start, gqa_n_rep, kv_len,
                    k_block_bytes, v_block_bytes),
                seq_len,
                n_heads,
                kv_len,
                head_dim,
                kv_tile,
                causal,
                execution_policy,
                prepare_row,
                visible_tile,
                score_tile,
                accumulate_tile,
                finalize_row);
        }
#endif // __AVX512F__ || __AVX2__ || NEON (TQ fused)

#if defined(__AVX512F__) || defined(__AVX2__) || LLAMINAR_COMPILED_WITH_NEON
        // AQ8 uses native shared codec/value authorities independently of the
        // separate TQ-key adapter above; do not hide it in an x86-only section.
#include "CPUFlashAttentionAQ8.inl"
#endif // Native AQ8 adapter; scalar production AQ8 is not advertised.

        /**
         * @brief Validate and expose prebound context-summary storage.
         *
         * This method performs arithmetic and pointer checks only. It never
         * allocates, grows, clears, or rebinds workspace. Callers initialize
         * every element they consume inside the producer OpenMP phase.
         *
         * @param partial_slots Number of `(row, head, partition)` summaries.
         * @param padded_head_dim FP32 stride reserved for each numerator.
         * @return True when all three named buffers cover the requested span.
         */
        [[nodiscard]] bool hasContextSummaryCapacity(
            std::size_t partial_slots,
            std::size_t padded_head_dim) const
        {
            if (partial_slots == 0 || padded_head_dim == 0 ||
                partial_slots >
                    std::numeric_limits<std::size_t>::max() /
                        padded_head_dim)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Invalid context-summary geometry: slots="
                          << partial_slots << " padded_head_dim="
                          << padded_head_dim);
                return false;
            }

            const std::size_t output_elements =
                partial_slots * padded_head_dim;
            if (!partial_output_ || !partial_m_ || !partial_l_ ||
                partial_output_capacity_ < output_elements ||
                partial_m_capacity_ < partial_slots ||
                partial_l_capacity_ < partial_slots)
            {
                LOG_ERROR("[CPUFlashAttentionKernelT] Context-parallel attention requires complete prebound workspace: "
                          << "required output/meta elements=" << output_elements
                          << "/" << partial_slots
                          << " available output/m/l="
                          << partial_output_capacity_ << "/"
                          << partial_m_capacity_ << "/"
                          << partial_l_capacity_);
                return false;
            }
            return true;
        }

        /** Immutable-by-execution launch controls resolved during setup. */
        cpu::fa2_policy::CPUFA2KernelLaunchPolicy launch_policy_{};
        float *partial_output_ = nullptr; ///< Prebound FP32 partial numerators.
        float *partial_m_ = nullptr;      ///< Prebound partial score maxima.
        float *partial_l_ = nullptr;      ///< Prebound partial softmax sums.
        std::size_t partial_output_capacity_ = 0; ///< Numerator FP32 elements.
        std::size_t partial_m_capacity_ = 0;      ///< Maximum-count elements.
        std::size_t partial_l_capacity_ = 0;      ///< Denominator elements.
        float *canonical_scores_ = nullptr;       ///< Producer-owned score arrays from setup.
        std::size_t canonical_score_capacity_ = 0; ///< Score elements in the original binding.
    };

    extern template class CPUFlashAttentionKernelT<ActivationPrecision::FP32>;
    extern template class CPUFlashAttentionKernelT<ActivationPrecision::BF16>;
    extern template class CPUFlashAttentionKernelT<ActivationPrecision::FP16>;

} // namespace llaminar2
