/**
 * @file CUDAGroupedVerifierGDN.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA M = 1..16 Grouped Verifier GDN.
 */
#pragma once

#include "kernels/common/GDNRecurrenceStateLayout.h"
#include "kernels/common/GatedNormActivation.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"
#include "backends/DeviceId.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_gdn
{
    using grouped_verifier::kMaxVerifierRows;
    using grouped_verifier::VerifierProjection;
    using retained_prefill::alignUp64;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::WeightEncoding;

    /** @brief Compile-time codebook specialization for M=1..16 Grouped Verifier GDN megakernels. */
    enum class VerifierGDNCodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6_Q8,
        Q5_Q8,
        Q6_Q6,
        Q5_Q5,
        Q5_Q6_Q8,
        Q5_Q6_Q5,
        Q5_Q6_Q6,
        Q8_Q6,
        Q8_Q6_Q8,
        Q5_Q5_HC6,
        FloatMixed,
        GeneralCompat,
    };

    /** @brief Classify (hc_down, hc_up, w_qkv, w_z, ssm_out) codebooks into a specialized or compat verifier GDN mode. */
    [[nodiscard]] constexpr VerifierGDNCodebookMode selectVerifierGDNCodebookMode(
        std::uint8_t hc_down_cb,
        std::uint8_t hc_up_cb,
        std::uint8_t qkv_cb,
        std::uint8_t z_cb,
        std::uint8_t ssm_out_cb,
        bool common_fast_ok = true) noexcept
    {
        if (!common_fast_ok || hc_down_cb != 19u)
            return VerifierGDNCodebookMode::GeneralCompat;
        if (hc_up_cb == 8u)
        {
            if (qkv_cb == 7u && z_cb == 7u && ssm_out_cb == 7u)
                return VerifierGDNCodebookMode::Q5_Q5_HC6;
            return VerifierGDNCodebookMode::GeneralCompat;
        }
        if (hc_up_cb != 19u)
            return VerifierGDNCodebookMode::GeneralCompat;
        if (qkv_cb == 7u && z_cb == 8u)
        {
            if (ssm_out_cb == 19u) return VerifierGDNCodebookMode::Q5_Q6_Q8;
            if (ssm_out_cb == 7u)  return VerifierGDNCodebookMode::Q5_Q6_Q5;
            if (ssm_out_cb == 8u)  return VerifierGDNCodebookMode::Q5_Q6_Q6;
            return VerifierGDNCodebookMode::GeneralCompat;
        }
        if (qkv_cb == 19u && z_cb == 8u && ssm_out_cb == 19u)
            return VerifierGDNCodebookMode::Q8_Q6_Q8;
        if (qkv_cb != z_cb)
            return VerifierGDNCodebookMode::GeneralCompat;
        if (qkv_cb == 19u && ssm_out_cb == 19u) return VerifierGDNCodebookMode::Q8Only;
        if (qkv_cb == 19u && ssm_out_cb == 8u)  return VerifierGDNCodebookMode::Q8_Q6;
        if (qkv_cb == 8u  && ssm_out_cb == 19u) return VerifierGDNCodebookMode::Q6_Q8;
        if (qkv_cb == 7u  && ssm_out_cb == 19u) return VerifierGDNCodebookMode::Q5_Q8;
        if (qkv_cb == 8u  && ssm_out_cb == 8u)  return VerifierGDNCodebookMode::Q6_Q6;
        if (qkv_cb == 7u  && ssm_out_cb == 7u)  return VerifierGDNCodebookMode::Q5_Q5;
        return VerifierGDNCodebookMode::GeneralCompat;
    }

    /** @brief Return whether @p mode uses the explicit guarded all-19 compatibility layer. */
    [[nodiscard]] constexpr bool isVerifierGDNCompatCodebookMode(VerifierGDNCodebookMode mode) noexcept
    {
        return mode == VerifierGDNCodebookMode::GeneralCompat;
    }

    /** @brief Complete immutable M = 1..16 GDN Grouped Verifier invocation sealed before graph capture. */
    struct GroupedVerifierGDNInvocation
    {
        int row_capacity = 16;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int low_rank = 320;
        float hc_eps = 1e-6f;

        bool has_previous_write = false;
        const float *prev_write_residual = nullptr;
        const float *prev_write_block = nullptr;
        const float *prev_write_gates = nullptr;
        float *trunk_out = nullptr;
        const float *norm_gain = nullptr;
        float *normalized_out = nullptr;
        PrefillMatrixOperand hc_injection{};
        VerifierProjection hc_injection_quant{};
        float *injection_out = nullptr;
        VerifierProjection hc_down{};
        float *activated_down_out = nullptr;
        DeviceNativeQuantisedMatrixDesc hc_up_weights{};
        PrefillMatrixOperand hc_up_float{}; ///< Non-Absent when hc_up is FP16/BF16/FP32.
        float *read_logits_out = nullptr;
        float *mixed_out = nullptr;

        VerifierProjection qkv{};
        VerifierProjection z{};
        const std::uint16_t *alpha_weights = nullptr;
        const std::uint16_t *beta_weights = nullptr;
        PrefillMatrixOperand alpha_alt{};
        PrefillMatrixOperand beta_alt{};
        VerifierProjection alpha_quant{}; ///< Used when alpha weight is NativeQuantised (e.g. UD-Q8_K_XL).
        VerifierProjection beta_quant{};  ///< Used when beta weight is NativeQuantised.
        float *alpha_output = nullptr;
        float *beta_output = nullptr;

        const float *conv_weight = nullptr;
        const float *conv_bias = nullptr;
        float *conv_state = nullptr;
        float *conv_state_snapshots = nullptr;
        float *gdn_recurrence_in = nullptr;
        const float *A_log = nullptr;
        const float *dt_bias = nullptr;
        float *recurrence_state = nullptr;
        const std::uint32_t *serving_seats = nullptr;
        std::size_t conv_seat_stride = 0;
        std::size_t rec_seat_stride = 0;
        int serving_request_count = 1; ///< Number of requests in a paged serving body (>= 1).
        int serving_width = 0;         ///< Rows per serving request (0 => single sequence of live_rows).
        float *serving_conv_trace = nullptr; ///< Non-null iff serving drafts: [row_capacity, n_qkv].
        float *serving_rec_trace = nullptr;  ///< Non-null iff serving drafts: [row_capacity, n_v_heads, 257].
        GDNRecurrenceStateLayout state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous;
#if defined(__CUDACC__)
        [[nodiscard]] __host__ __device__ __forceinline__ bool isMultiOrDraftServing() const noexcept
        {
            return serving_seats != nullptr &&
                   (serving_request_count > 1 || serving_conv_trace != nullptr || serving_rec_trace != nullptr);
        }
        __device__ __forceinline__ float *convStatePtr() const noexcept
        {
#if defined(__CUDA_ARCH__)
            const std::uint32_t *seats = serving_seats;
            float *base = conv_state;
            // Prevent LLVM LICM/GVN from hoisting or CSE-ing seat pointers across
            // register-tight IMMA K-loops (0B spills across all GDN verifier shards).
            asm volatile("" : "+l"(seats), "+l"(base));
            if (seats != nullptr)
            {
                std::size_t stride = conv_seat_stride;
                asm volatile("" : "+l"(stride));
                base += static_cast<std::size_t>(*seats) * stride;
            }
            return base;
#else
            return serving_seats ? conv_state + static_cast<std::size_t>(serving_seats[0]) * conv_seat_stride : conv_state;
#endif
        }
        __device__ __forceinline__ float *recurrenceStatePtr() const noexcept
        {
#if defined(__CUDA_ARCH__)
            const std::uint32_t *seats = serving_seats;
            float *base = recurrence_state;
            // Keep seat-offset address recomputation phase-local across 16-row recurrence loops.
            asm volatile("" : "+l"(seats), "+l"(base));
            if (seats != nullptr)
            {
                std::size_t stride = rec_seat_stride;
                asm volatile("" : "+l"(stride));
                base += static_cast<std::size_t>(*seats) * stride;
            }
            return base;
#else
            return serving_seats ? recurrence_state + static_cast<std::size_t>(serving_seats[0]) * rec_seat_stride : recurrence_state;
#endif
        }
#endif
        float *recurrence_state_snapshots = nullptr;
        /// Compact per-(row, head) exact recurrence deltas [row_capacity, n_v_heads, 260]:
        ///   [0..127] = normalized k_local, [128..255] = delta[0..127], [256] = decay.
        /// When non-null, recurrence_state is preserved at initial S_0 and restored bit-identically
        /// via launchCUDAGroupedVerifierGDNRestoreRecurrenceCompact().
        float *recurrence_compact_deltas = nullptr;
        float *attn_output = nullptr;
        const float *ssm_norm_gamma = nullptr;
        float ssm_norm_eps = 1e-6f;
        bool ssm_norm_subtract_one = false;
        GatedNormActivation ssm_norm_activation = GatedNormActivation::SiLU;
        int n_k_heads = 0;
        int n_v_heads = 0;
        int global_v_offset = 0;
        bool use_qk_l2norm = true;

        VerifierProjection ssm_out{};

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[10] = {};

        /// Optional device-resident prefix-tree metadata (nullptr = zero-overhead linear chain).
        const grouped_verifier::VerifierTreeMeta *tree_meta = nullptr;
    };

    /** @brief Compute exact 64B-aligned overlaid scratch offsets for M=1..16 GDN Grouped Verifier. */
    [[nodiscard]] inline std::size_t populateCUDAGroupedVerifierGDNScratchOffsets(
        int row_capacity, int hidden, int low_rank, int n_v_heads, std::size_t (&off)[10]) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        const std::size_t nz = static_cast<std::size_t>(n_v_heads) * 128u;
        const std::size_t max_q8 = (H > nz) ? H : nz;
        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) { off[idx] = cur; cur = alignUp64(cur + bytes); };
        alloc(0, M * (4u * H) * sizeof(std::int8_t));
        alloc(1, M * (4u * H / 32u) * sizeof(float));
        alloc(2, M * R * sizeof(std::int8_t));
        alloc(3, M * (R / 32u) * sizeof(float));
        alloc(4, M * R * sizeof(std::int8_t));
        alloc(5, M * (R / 32u) * sizeof(float));
        alloc(6, M * max_q8 * sizeof(std::int8_t));
        alloc(7, M * (max_q8 / 32u) * sizeof(float));
        alloc(8, M * H * sizeof(std::uint16_t));
        const std::size_t m1_flat_floats = (row_capacity == 1)
            ? std::max<std::size_t>(
                  std::max<std::size_t>(
                      (4u * H / 32u) * R,
                      std::max<std::size_t>((H / 32u) * (4u * nz), (nz / 32u) * H)),
                  static_cast<std::size_t>(n_v_heads))
            : static_cast<std::size_t>(M * static_cast<std::size_t>(n_v_heads));
        alloc(9, m1_flat_floats * sizeof(std::uint32_t));
        return cur;
    }

    [[nodiscard]] inline std::size_t groupedVerifierGDNScratchBytes(
        int row_capacity, int hidden, int low_rank, int n_v_heads) noexcept
    {
        std::size_t off[10]{};
        return populateCUDAGroupedVerifierGDNScratchOffsets(row_capacity, hidden, low_rank, n_v_heads, off);
    }

    static constexpr std::size_t kCompactRecurrenceDeltaFloatsPerHead = 260u;

    [[nodiscard]] inline std::size_t groupedVerifierGDNCompactRecurrenceBytes(
        int row_capacity, int n_v_heads) noexcept
    {
        return static_cast<std::size_t>(row_capacity) *
               static_cast<std::size_t>(n_v_heads) *
               kCompactRecurrenceDeltaFloatsPerHead * sizeof(float);
    }

    struct GroupedVerifierGDNAdmission
    {
        GroupedVerifierGDNInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        VerifierGDNCodebookMode mode = VerifierGDNCodebookMode::GeneralCompat;
    };

    [[nodiscard]] GroupedVerifierGDNAdmission prepareCUDAGroupedVerifierGDN(
        DeviceId device, GroupedVerifierGDNInvocation invocation, std::uint64_t workspace_generation);

    void launchCUDAGroupedVerifierGDN(
        const GroupedVerifierGDNAdmission &admission, void *stream, std::uint64_t workspace_generation);

    /** @brief Restore recurrence_state from initial S_0 to post-row `*device_row_index` (0-ULP bit-exact). */
    bool launchCUDAGroupedVerifierGDNRestoreRecurrenceCompact(
        float *recurrence_state,
        const float *compact_deltas,
        const int *device_row_index,
        int row_capacity,
        int n_v_heads,
        int device_ordinal,
        void *stream,
        GDNRecurrenceStateLayout state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous,
        const grouped_verifier::VerifierTreeMeta *tree_meta = nullptr);

    /** @brief Host-indexed variant for tests/non-device restore. */
    bool launchCUDAGroupedVerifierGDNRestoreRecurrenceCompactHostRow(
        float *recurrence_state,
        const float *compact_deltas,
        int host_row_index,
        int row_capacity,
        int n_v_heads,
        int device_ordinal,
        void *stream,
        GDNRecurrenceStateLayout state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous,
        const grouped_verifier::VerifierTreeMeta *tree_meta = nullptr);

    /** @brief Per-layer immutable buffer tuple for batched 1-launch CUDA GDN restore (conv + recurrence). */
    struct BatchedGDNRestoreLayerEntry
    {
        float *recurrence_state = nullptr;       ///< [n_v_heads, 128, 128] live recurrent state (in-place from S_0).
        const float *compact_deltas = nullptr;   ///< [row_capacity, n_v_heads, 260] compact exact deltas.
        float *conv_state = nullptr;             ///< [conv_state_size] live short-conv state (optional if conv_state_size == 0).
        const float *conv_snap = nullptr;        ///< [row_capacity, conv_state_size] captured short-conv snapshots.
    };

    /**
     * @brief Batched capture-safe CUDA restore fusing all layers' short-conv copy AND compact
     *        recurrence replay into ONE kernel launch per <= 64 layers (0-ULP bit-exact, zero alloc/H2D).
     */
    bool launchCUDAGroupedVerifierGDNRestoreBatched(
        const BatchedGDNRestoreLayerEntry *layers,
        std::size_t layer_count,
        const int *device_row_index,
        int row_capacity,
        int n_v_heads,
        int conv_state_size,
        int device_ordinal,
        void *stream,
        GDNRecurrenceStateLayout state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous,
        const grouped_verifier::VerifierTreeMeta *tree_meta = nullptr);
} // namespace llaminar2::cuda::grouped_verifier_gdn
