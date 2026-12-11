/**
 * @file LMHeadShadowScreenContract.h
 * @brief Shared backend-symmetric contract for Track 70 Certified Q4_0_L2opt M=1 LMHead Shadow Screening.
 *
 * Precomputes at startup (under PhysicalMemoryAuthority BOM admission) a single
 * 256-byte-aligned device slab per vocabulary shard containing:
 *   1. Coalesced block-major Q4_0_L2opt shadow weights (`[blocks_per_row, N, 16]` uint8
 *      packed nibbles + `[blocks_per_row, N]` FP16 scales) and exact outward-rounded FP16
 *      per-row Cauchy-Schwarz + IEEE-754 rounding radii (`[N]` uint16).
 *
 * Sparse Seed1 / Pass 2 refinement reads the few surviving rows directly from the
 * already-resident block-major native Q8_0 or Q6_K planes (`bm_native_*`), eliminating
 * the redundant row-major weight copy (`-65%` shadow VRAM: `493 -> 171 MiB/GPU` at TP=2).
 *
 * Execution invariant:
 *   - Strict 0-ULP (`memcmp == 0`) bit-identical winning `(logit, global_id)` against the
 *     backend's canonical 1-pass M=1 LMHead + shard-local argmax.
 *   - Scoped strictly to M=1 greedy / shard-local argmax (ordinary M=1 decode and sequential
 *     MTP draft calls). M >= 8 verifiers and full-vocabulary stochastic sampling keep native 1-pass.
 *   - Zero hidden collectives: for TP > 1, the graph inserts an explicit 8-byte
 *     `NativeVocabularyAllGatherStage(ShardArgmaxPairs)` between Screen+Seed1 and Compact+Refine.
 *   - Capture-safe: zero host readbacks, zero dynamic allocations, zero per-token syncs;
 *     device-owned retire counters self-reset on the last retiring CTA.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace llaminar2
{
    /** @brief Typed admission decision sealed at plan/PMA time (never a runtime fallback). */
    enum class LMHeadShadowScreenPolicy : std::uint8_t
    {
        Standard1Pass = 0,       ///< Native 1-pass LMHead (tight VRAM BOM or ineligible shape/codebook).
        CertifiedQ4_0L2Opt = 1,  ///< PMA-admitted Q4_0_L2opt shadow screen + row-major native Pass 2.
    };

    /** @brief Native codebook IDs eligible for Track 70 shadow screening (matches NativeQuantised IDs). */
    inline constexpr std::uint8_t kLMHeadShadowCodebookQ6_K = 8u;
    inline constexpr std::uint8_t kLMHeadShadowCodebookQ8_0 = 19u;

    /** @brief Minimum vocabulary shard width and hidden dimension eligible for shadow screening. */
    inline constexpr int kLMHeadShadowMinVocabShard = 16384;
    inline constexpr int kLMHeadShadowMinHiddenDim = 2048;

    /** @brief Safety headroom retained above shadow BOM before admitting CertifiedQ4_0L2Opt (64 MiB). */
    inline constexpr std::size_t kLMHeadShadowSafetyMarginBytes = 64ull * 1024ull * 1024ull;

    /** @brief Workspace buffer name and fixed capacity for Track 77 Lever B draft LMHead shortlist. */
    inline constexpr const char *kLMHeadDraftShortlistBufferName = "lm_head_draft_shortlist";
    inline constexpr int kLMHeadDraftShortlistMaxExtraCols = 4096;
    /** @brief Sentinel written into kLMHeadShadowCtrlSeedLocalIdx when a shortlisted shard has 0 live columns. */
    inline constexpr std::uint32_t kLMHeadShadowEmptyShardSentinel = 0xFFFFFFFFu;

    /** @brief Device-owned control block indices in `GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL` (`[16]` uint32). */
    enum LMHeadShadowControlSlot : int
    {
        kLMHeadShadowCtrlActNormBits = 0,     ///< Outward-rounded FP32 `||a||_2` bits of blk32-Q8 activation.
        kLMHeadShadowCtrlSeedLocalIdx = 1,    ///< Pass 1 winning local row index `i* in [0, N)`.
        kLMHeadShadowCtrlSurvivorCount = 2,   ///< Compacted survivor count `S in [0, N]`.
        kLMHeadShadowCtrlPass1RetireCtr = 3,  ///< Self-resetting last-CTA completion counter for Pass 1.
        kLMHeadShadowCtrlPass2RetireCtr = 4,  ///< Self-resetting last-CTA completion counter for Pass 2.
        kLMHeadShadowCtrlSeedTauBits = 5,     ///< Exact Seed1 FP32 logit bits for `seed_local_idx`.
        kLMHeadShadowCtrlSeedGlobalIdx = 6,   ///< Global vocabulary ID `vocab_offset + seed_local_idx`.
        kLMHeadShadowControlUint32Count = 16, ///< Fixed 64-byte control block size.
    };

    /** @brief Immutable source descriptor queried from a prepared ROCm or CUDA quantised LMHead kernel. */
    struct LMHeadShadowSourceDescriptor
    {
        int N = 0;
        int K = 0;
        std::uint8_t native_codebook_id = 0;            ///< 19 (Q8_0) or 8 (Q6_K).
        std::uint8_t arithmetic_policy_codebook_id = 0; ///< Canonical arithmetic policy codebook ID.
        std::uint8_t native_metadata_layout = 0;        ///< Packed representation + superblock phase + shift.
        bool native_meta_coded = false;                 ///< True for Q6_K superblock-coded metadata.
        std::uint32_t superblock_phase = 0;             ///< Q6_K superblock phase offset (0..7).
        std::uint32_t code_bit_shift = 0;               ///< Q6_K coded metadata bit shift.
        const std::uint8_t *bm_native_pay = nullptr;    ///< Borrowed immutable block-major native payload.
        const std::uint16_t *bm_native_pri = nullptr;   ///< Borrowed immutable block-major primary metadata.
        const std::uint16_t *bm_native_sec = nullptr;   ///< Borrowed immutable block-major secondary metadata (Q6_K).

        [[nodiscard]] constexpr bool eligible() const noexcept
        {
            return (native_codebook_id == kLMHeadShadowCodebookQ8_0 ||
                    native_codebook_id == kLMHeadShadowCodebookQ6_K) &&
                   N >= kLMHeadShadowMinVocabShard &&
                   K >= kLMHeadShadowMinHiddenDim &&
                   (K & 31) == 0;
        }
    };

    /** @brief Single-slab 256-byte-aligned device byte layout (sole source of truth for PMA BOM & binding). */
    struct LMHeadShadowMemoryGeometry
    {
        std::size_t shadow_q4_qs_bytes = 0;  ///< `[blocks_per_row, N, 16]` uint8 packed Q4_0 nibbles.
        std::size_t shadow_q4_ds_bytes = 0;  ///< `[blocks_per_row, N]` uint16 IEEE-754 FP16 scales.
        std::size_t shadow_radii_bytes = 0;  ///< `[N]` uint16 outward-rounded FP16 residual + rounding radii.
        std::size_t total_device_bytes = 0;  ///< Exact 256B-aligned PMA claim size.

        std::size_t off_shadow_qs = 0;
        std::size_t off_shadow_ds = 0;
        std::size_t off_shadow_radii = 0;

        int blocks_per_row = 0;
        int superblocks_per_row = 0;

        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return total_device_bytes > 0 && blocks_per_row > 0;
        }
    };

    [[nodiscard]] constexpr std::size_t alignUp256(std::size_t bytes) noexcept
    {
        return (bytes + 255u) & ~std::size_t(255u);
    }

    /**
     * @brief Compute exact single-slab Q4_0_L2opt shadow BOM geometry.
     *
     * Identical arithmetic for MemoryPlanner / PhysicalMemoryAuthority admission and
     * PreparedWeightStore materialization so claimed bytes equal allocated bytes identically.
     */
    [[nodiscard]] constexpr LMHeadShadowMemoryGeometry computeLMHeadShadowMemoryGeometry(
        int N,
        int K,
        std::uint8_t native_codebook_id,
        bool native_meta_coded,
        std::uint32_t superblock_phase = 0u) noexcept
    {
        LMHeadShadowMemoryGeometry g{};
        if (N <= 0 || K <= 0 || (K & 31) != 0)
            return g;
        if (native_codebook_id != kLMHeadShadowCodebookQ8_0 &&
            native_codebook_id != kLMHeadShadowCodebookQ6_K)
            return g;

        const std::size_t n_sz = static_cast<std::size_t>(N);
        const int blocks = K >> 5;
        const std::size_t b_sz = static_cast<std::size_t>(blocks);
        const int sb_per_row = (native_codebook_id == kLMHeadShadowCodebookQ6_K && native_meta_coded)
                                   ? static_cast<int>((static_cast<std::uint32_t>(blocks) + superblock_phase + 7u) >> 3)
                                   : 0;

        g.blocks_per_row = blocks;
        g.superblocks_per_row = sb_per_row;
        g.shadow_q4_qs_bytes = b_sz * n_sz * 16u;
        g.shadow_q4_ds_bytes = b_sz * n_sz * sizeof(std::uint16_t);
        g.shadow_radii_bytes = n_sz * sizeof(std::uint16_t);

        std::size_t off = 0u;
        g.off_shadow_qs = off;
        off += alignUp256(g.shadow_q4_qs_bytes);
        g.off_shadow_ds = off;
        off += alignUp256(g.shadow_q4_ds_bytes);
        g.off_shadow_radii = off;
        off += alignUp256(g.shadow_radii_bytes);
        g.total_device_bytes = off;
        return g;
    }

    /**
     * @brief Immutable POD device view of a materialized Track 70 LMHead shadow slab.
     *
     * Nibble layout in `shadow_q4_qs[b * N * 16 + col * 16 + j]` (`j in 0..15`):
     *   - low nibble  (`& 0xF`): element `j` (`0..15`), stored unsigned `u in [0..15]` representing `q = u - 8 in [-8..7]`.
     *   - high nibble (`>> 4`):  element `16 + j` (`16..31`), stored unsigned `u in [0..15]` representing `q = u - 8 in [-8..7]`.
     *
     * Radius invariant in `shadow_radii[col]` (IEEE-754 FP16):
     *   `r_col >= sqrt(sum_j (w_{col,j} - q_{col,j})^2) + (blocks_per_row + 4) * 1.2e-7 * (||w_col||_2 + ||q_col||_2)`
     *   computed in FP64 and rounded outward to FP16 so `z_hat + r * anorm >= exact_z` holds with 0 violations.
     *
     * `bm_native_*` borrow the already-resident block-major prepared weight planes owned by
     * the same PreparedWeightRef for sparse exact 0-ULP Seed1 / Pass 2 evaluation.
     */
    struct LMHeadShadowDeviceView
    {
        const std::uint8_t *shadow_q4_qs = nullptr;
        const std::uint16_t *shadow_q4_ds = nullptr;
        const std::uint16_t *shadow_radii = nullptr;

        const std::uint8_t *bm_native_pay = nullptr;
        const std::uint16_t *bm_native_pri = nullptr;
        const std::uint16_t *bm_native_sec = nullptr;

        int N = 0;
        int K = 0;
        int blocks_per_row = 0;
        int superblocks_per_row = 0;
        std::uint8_t native_codebook_id = 0;
        std::uint8_t arithmetic_policy_codebook_id = 0;
        std::uint8_t native_metadata_layout = 0;
        bool native_meta_coded = false;
        std::uint32_t superblock_phase = 0;
        std::uint32_t code_bit_shift = 0;

        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return shadow_q4_qs != nullptr &&
                   shadow_q4_ds != nullptr &&
                   shadow_radii != nullptr &&
                   bm_native_pay != nullptr &&
                   bm_native_pri != nullptr &&
                   (native_codebook_id == kLMHeadShadowCodebookQ8_0 ||
                    (native_codebook_id == kLMHeadShadowCodebookQ6_K && bm_native_sec != nullptr)) &&
                   N > 0 && K > 0 && blocks_per_row == (K >> 5);
        }
    };

    /** @brief Mutable startup-builder view pointing into the same single-slab PMA allocation. */
    struct LMHeadShadowMutableDeviceView
    {
        std::uint8_t *shadow_q4_qs = nullptr;
        std::uint16_t *shadow_q4_ds = nullptr;
        std::uint16_t *shadow_radii = nullptr;

        const std::uint8_t *bm_native_pay = nullptr;
        const std::uint16_t *bm_native_pri = nullptr;
        const std::uint16_t *bm_native_sec = nullptr;

        int N = 0;
        int K = 0;
        int blocks_per_row = 0;
        int superblocks_per_row = 0;
        std::uint8_t native_codebook_id = 0;
        std::uint8_t arithmetic_policy_codebook_id = 0;
        std::uint8_t native_metadata_layout = 0;
        bool native_meta_coded = false;
        std::uint32_t superblock_phase = 0;
        std::uint32_t code_bit_shift = 0;

        [[nodiscard]] LMHeadShadowDeviceView asConstView() const noexcept
        {
            return LMHeadShadowDeviceView{
                .shadow_q4_qs = shadow_q4_qs,
                .shadow_q4_ds = shadow_q4_ds,
                .shadow_radii = shadow_radii,
                .bm_native_pay = bm_native_pay,
                .bm_native_pri = bm_native_pri,
                .bm_native_sec = bm_native_sec,
                .N = N,
                .K = K,
                .blocks_per_row = blocks_per_row,
                .superblocks_per_row = superblocks_per_row,
                .native_codebook_id = native_codebook_id,
                .arithmetic_policy_codebook_id = arithmetic_policy_codebook_id,
                .native_metadata_layout = native_metadata_layout,
                .native_meta_coded = native_meta_coded,
                .superblock_phase = superblock_phase,
                .code_bit_shift = code_bit_shift,
            };
        }
    };

    /** @brief Construct mutable view over a 256B-aligned PMA-claimed device slab. */
    [[nodiscard]] inline LMHeadShadowMutableDeviceView makeLMHeadShadowMutableView(
        void *slab_base,
        const LMHeadShadowSourceDescriptor &src,
        const LMHeadShadowMemoryGeometry &geom) noexcept
    {
        LMHeadShadowMutableDeviceView v{};
        if (!slab_base || !geom.valid())
            return v;
        auto *base = static_cast<std::uint8_t *>(slab_base);
        v.shadow_q4_qs = base + geom.off_shadow_qs;
        v.shadow_q4_ds = reinterpret_cast<std::uint16_t *>(base + geom.off_shadow_ds);
        v.shadow_radii = reinterpret_cast<std::uint16_t *>(base + geom.off_shadow_radii);
        v.bm_native_pay = src.bm_native_pay;
        v.bm_native_pri = src.bm_native_pri;
        v.bm_native_sec = src.bm_native_sec;
        v.N = src.N;
        v.K = src.K;
        v.blocks_per_row = geom.blocks_per_row;
        v.superblocks_per_row = geom.superblocks_per_row;
        v.native_codebook_id = src.native_codebook_id;
        v.arithmetic_policy_codebook_id = src.arithmetic_policy_codebook_id;
        v.native_metadata_layout = src.native_metadata_layout;
        v.native_meta_coded = src.native_meta_coded;
        v.superblock_phase = src.superblock_phase;
        v.code_bit_shift = src.code_bit_shift;
        return v;
    }

    /** @brief Optional Track 77 Lever A / Lever B draft-only LMHead screening parameters. */
    struct LMHeadDraftShortlistView
    {
        bool enabled = false;                 ///< True for Lever B shortlisted draft screen.
        bool skip_upper_bound_write = false;  ///< True for Lever A/B unrefined draft-only screen (skips anorm/radii/d_ub).
        int prefix_cols = 0;                  ///< Contiguous [0, prefix_cols) local columns on this shard.
        int minimum_live_extra = 0;           ///< Guaranteed offline special-token local columns >= prefix_cols.
        int extra_capacity = 0;               ///< Max capacity of extra local columns in d_shortlist_buf[1..extra_capacity].
        const std::int32_t *d_shortlist_buf = nullptr; ///< Device [1 + extra_capacity]: [0]=live_count, [1..]=local_cols.

        [[nodiscard]] constexpr bool validForShortlist() const noexcept
        {
            return enabled && prefix_cols >= 0 && minimum_live_extra >= 0 &&
                   extra_capacity > 0 && d_shortlist_buf != nullptr;
        }
    };

    /** @brief Pre-bound workspace pointers passed to both ROCm and CUDA shadow screen launches. */
    struct LMHeadShadowLaunchWorkspace
    {
        std::int8_t *d_A_int8 = nullptr;          ///< `[K]` workspace QUANT_A (blk32-Q8 activation).
        float *d_scales_A_blockwise = nullptr;    ///< `[K/32]` workspace SCALES_A_BLOCKWISE.
        float *d_ub = nullptr;                    ///< `[N]` workspace LM_HEAD_SHADOW_UB.
        std::int32_t *d_survivor_ids = nullptr;   ///< `[N]` workspace LM_HEAD_SHADOW_SURVIVOR_IDS.
        std::uint32_t *d_control = nullptr;       ///< `[16]` workspace LM_HEAD_SHADOW_CONTROL.
        float *d_partial_vals = nullptr;          ///< `[partial_capacity]` admitted argmax partial vals.
        std::int32_t *d_partial_idxs = nullptr;   ///< `[partial_capacity]` admitted argmax partial idxs.
        int partial_capacity = 0;
        LMHeadDraftShortlistView draft_shortlist{}; ///< Optional Track 77 draft-only screening mode.

        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return d_A_int8 != nullptr &&
                   d_scales_A_blockwise != nullptr &&
                   d_ub != nullptr &&
                   d_survivor_ids != nullptr &&
                   d_control != nullptr &&
                   d_partial_vals != nullptr &&
                   d_partial_idxs != nullptr &&
                   partial_capacity >= 1;
        }
    };

    /** @brief Exact workspace byte sizing helper shared by LMHeadStage::getWorkspaceRequirements. */
    struct LMHeadShadowWorkspaceBytes
    {
        std::size_t ub_bytes = 0;
        std::size_t survivor_ids_bytes = 0;
        std::size_t control_bytes = 0;
        std::size_t draft_shortlist_bytes = 0;
    };

    [[nodiscard]] constexpr LMHeadShadowWorkspaceBytes computeLMHeadShadowWorkspaceBytes(int N) noexcept
    {
        const std::size_t n_sz = (N > 0) ? static_cast<std::size_t>(N) : 0u;
        return {
            .ub_bytes = n_sz * sizeof(float),
            .survivor_ids_bytes = n_sz * sizeof(std::int32_t),
            .control_bytes = static_cast<std::size_t>(kLMHeadShadowControlUint32Count) * sizeof(std::uint32_t),
            .draft_shortlist_bytes = alignUp256(
                static_cast<std::size_t>(kLMHeadDraftShortlistMaxExtraCols + 1) * sizeof(std::int32_t)),
        };
    }

    class TensorBase;
    class DeviceWorkspaceManager;

    /** @brief Backend launch status for Track 70 shadow screen phases. */
    enum class LMHeadShadowLaunchStatus : std::uint8_t
    {
        Launched = 0,
        Ineligible = 1,
        Error = 2,
    };

    /**
     * @brief Backend-symmetric interface implemented by ROCmQuantisedGemmKernel and CUDAQuantisedGemmKernel.
     *
     * Decouples PreparedWeightStore and LMHeadStage from backend-specific kernel headers so
     * CUDA and ROCm implementations evolve and compile with zero header coupling.
     */
    class ILMHeadShadowProvider
    {
    public:
        virtual ~ILMHeadShadowProvider() = default;

        /** @return Immutable prepared native weight descriptor if eligible (Q8_0/Q6_K, wide N), else nullopt. */
        [[nodiscard]] virtual std::optional<LMHeadShadowSourceDescriptor> queryLMHeadShadowSource() = 0;

        /** @brief Build Q4_0_L2opt shadow + outward FP16 radii + row-major native copy into PMA-owned slab. */
        virtual bool buildLMHeadShadowWeights(
            const LMHeadShadowMutableDeviceView &dst_view,
            void *stream) = 0;

        /** @brief Phase A: blk32-Q8 activation + Q4_0_L2opt Pass 1 ub + Seed1 exact pair -> seed_pair_out[0..1]. */
        virtual LMHeadShadowLaunchStatus launchLMHeadShadowScreenAndSeed(
            const TensorBase *hidden_states,
            TensorBase *seed_pair_out,
            int n,
            int k,
            int activation_row_offset,
            int vocab_offset,
            const TensorBase *bias,
            const LMHeadShadowDeviceView &shadow,
            const LMHeadShadowLaunchWorkspace &ws,
            DeviceWorkspaceManager *workspace) = 0;

        /** @brief Phase B: Compact(ub >= max_r tau_r) + Row-Major Native Pass 2 (0-ULP) -> final_pair_out[0..1]. */
        virtual LMHeadShadowLaunchStatus launchLMHeadShadowCompactAndRefine(
            const TensorBase *gathered_seed_pairs,
            TensorBase *final_pair_out,
            int n,
            int k,
            int seed_participants,
            int gather_offset_floats,
            int vocab_offset,
            const LMHeadShadowDeviceView &shadow,
            const LMHeadShadowLaunchWorkspace &ws,
            DeviceWorkspaceManager *workspace) = 0;
    };

} // namespace llaminar2
