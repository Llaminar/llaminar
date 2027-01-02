/**
 * @file CPULMHeadShadowScreen.h
 * @brief CPU AVX-512/AVX2/NEON/Scalar Q4_0 shadow-screened LMHead & compact verifier argmax.
 *
 * Implements Track 70 / Track 77 CPU symmetry inside an already-active OpenMP retained team
 * (zero hot-path allocations, zero extra OpenMP forks, complete 18-codebook NativeQuantised
 * coverage, and clean `#if defined(...)` ISA guards for AVX-512 VNNI, AVX2, ARM64 NEON,
 * and portable Scalar):
 *   1. `ShortlistQ4Shadow`: scans only `[0, prefix_cols)` + sorted `extra_local_cols`
 *      (specials + request prompt-active tokens) using a row-major 64B-aligned `Q4_0` slab,
 *      maintains per-thread Top-K candidates, refines Top-K in exact native arithmetic,
 *      and exchanges compact `K * 8 B` `(global_id, logit)` pairs via in-team `ShmemSpin`
 *      `allgatherFloats` (replacing full `496 KB` `mtp0_lm_head_allgather`).
 *   2. `UnrefinedQ4Shadow`: full-shard `Q4_0` scan + Top-K exact native refinement + compact gather.
 *   3. `ExactCertified`: exact 0-ULP Track 70 `ScreenAndSeed + CompactAndRefine` using outward-rounded
 *      FP16 Cauchy-Schwarz + IEEE-754 rounding radii (`ub = z_hat + r * ||a||_2 >= z_exact`),
 *      guaranteed 0-ULP bit-identical winning `(logit, global_id)` to full native LMHead.
 *   4. `executeVerifierCompactArgmaxInTeam`: eliminates multi-row main greedy verifier
 *      `lm_head_allgather` (`M * 496 KB -> M * 8 B`) with exact first-token-tie-preserving
 *      in-team SIMD shard-local argmax + in-team `ShmemSpin` gather.
 */

#pragma once

#include "collective/ITPContext.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedPackedWeights.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedTraits.h"
#include "tensors/AlignedVector.h"
#include "tensors/BlockStructures.h"
#include "utils/CPUFeatures.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace llaminar2::cpu::lm_head_shadow
{
    /** @brief Default CPU MTP0 frequent-token shortlist size (fits L3 cache on 2xCPU). */
    inline constexpr int kDefaultCPUMTPDraftShortlistSize = 24576;

    /** @brief Workspace buffer name carrying compact CPU shadow sparse-written token IDs. */
    inline constexpr const char *kLMHeadCPUShadowCompactResultBufferName =
        "cpu_lm_head_shadow_compact_result";

    /**
     * @brief Compact sparse-written ID list published by `CPULMHeadShadowEngine::executeInTeam()`.
     *
     * Because all unwritten vocabulary columns in `MTP_LOGITS_GATHERED` are `-inf`, greedy
     * sampling (`sampleGreedyFromMTPLogitsOnDevice`) only needs to inspect `mtp_logits[ids[0..count-1]]`
     * (~16 floats instead of 248,320 floats), preserving exact first-token tie-breaking, exact
     * top1/top2 confidence margin, AND full compatibility with in-place logit penalties!
     */
    struct CPULMHeadShadowCompactResult
    {
        static constexpr std::uint64_t kValidMagic = 0x53484457434D5034ULL;
        static constexpr std::uint32_t kProducerMain = 1u;
        static constexpr std::uint32_t kProducerMTP0 = 2u;
        static constexpr int kMaxEntries = 256;

        std::uint64_t magic = 0;
        std::uint32_t producer_tag = 0;
        std::int32_t local_count = 0;
        std::int32_t local_vocab_limit = 0;
        std::int32_t gathered_count = 0;
        std::int32_t gathered_vocab_limit = 0;
        std::int32_t global_top1_id = -1;
        float global_top1_val = -3.402823466e+38f;
        float global_top2_val = -3.402823466e+38f;
        std::array<std::int32_t, kMaxEntries> local_ids{};
        std::array<float, kMaxEntries> local_vals{};
        std::array<std::int32_t, kMaxEntries> gathered_ids{};
    };

    /** @brief Execution mode for CPU M=1 shadow-screened LM head. */
    enum class CPULMHeadShadowMode : std::uint8_t
    {
        Disabled = 0,
        ShortlistQ4Shadow = 1,   ///< Track 77 Lever B: prefix + special + prompt-active shortlist + Top-K native refine.
        UnrefinedQ4Shadow = 2,   ///< Track 77 Lever A: full-shard Q4_0 screen + Top-K native refine.
        ExactCertified = 3,      ///< Track 70 exact 0-ULP certified Q4_0 upper-bound screen + survivor native refine.
        NativeCompactArgmax = 4, ///< Native GEMV + in-team SIMD argmax + 8B TP allgather (no Q4_0 shadow slab).
    };

    /** @brief True iff `mode` scans a Q4_0 shadow slab rather than native weights directly. */
    [[nodiscard]] inline constexpr bool isShadowModeUsingQ4Slab(std::uint8_t mode) noexcept
    {
        return mode == static_cast<std::uint8_t>(CPULMHeadShadowMode::ShortlistQ4Shadow) ||
               mode == static_cast<std::uint8_t>(CPULMHeadShadowMode::UnrefinedQ4Shadow) ||
               mode == static_cast<std::uint8_t>(CPULMHeadShadowMode::ExactCertified);
    }

    /**
     * @brief True iff native quant payload width strictly exceeds the Q4_0 shadow slab
     *        (`18 B / 32 weights`, `payload_bytes == 16`).
     *
     * Screening a `Q4_K` (`payload_bytes == 16`) or narrower weight through a `Q4_0` shadow
     * slab reads `>= 100%` of native bytes before Pass-2 refinement, wastes ~298 MB RAM + L3
     * capacity, and slows decode; strictly wider formats (`Q5_*`, `Q6_K`, `Q8_0`) genuinely
     * reduce memory bandwidth.
     */
    [[nodiscard]] inline bool isNativeQuantWiderThanQ4Shadow(const char *quant_name) noexcept
    {
        const auto *fmt = quant_name ? native_quantised_formats::forQuantType(quant_name) : nullptr;
        return fmt != nullptr && fmt->payload_bytes > 16;
    }

    /**
     * @brief Workspace that the output stage of a CPU participant keeps between graphs.
     *
     * The stage declares it and the memory plan prices it by this one rule.
     * @param columns Vocabulary columns of the stage.
     * @param screened The stage has a shadow screen. Without one, a shard that could get one still declares the result, so that
     *        every graph of a family has the same schema.
     * @param shortlist The screen reads the columns that a prompt adds to a draft shortlist.
     */
    [[nodiscard]] WorkspaceRequirements terminalWorkspaceRequirements(int columns, bool screened, bool shortlist);

    /**
     * @brief Immutable 16-row transposed contiguous Q4_0 shadow slab + outward-rounded Track 70 radii.
     *
     * Built once per prepared `CPUNativeQuantisedPackedWeights` across all 18 NativeQuantised
     * codebooks and shared across graphs referencing the same prepared LM-head weight.
     *
     * Single-stream 64B-aligned paired-block tile layout (tile `t = col / 16`, lane `r = col % 16`):
     *   Consecutive block pairs `(kb_even = 2*kp, kb_odd = 2*kp + 1)` occupy
     *   `kTile16BlockPairBytes = 576` contiguous bytes (exactly 9 x 64B cache lines, zero split loads):
     *   - Bytes `[0..255]`:   `kb_even` nibbles (4 k-quads x 64B, 64B aligned)
     *   - Bytes `[256..511]`: `kb_odd` nibbles  (4 k-quads x 64B, 64B aligned)
     *   - Bytes `[512..543]`: `kb_even` 16 x IEEE-754 FP16 block scales (64B aligned)
     *   - Bytes `[544..575]`: `kb_odd`  16 x IEEE-754 FP16 block scales (same 64B cache line)
     *   If `blocks_per_row` is odd, a trailing `kTile16BlockBytes = 288`-byte block holds
     *   `[0..255]` nibbles and `[256..287]` FP16 scales.
     *   - `radii[col]`: outward-rounded IEEE-754 FP16 Cauchy-Schwarz + rounding error radius.
     */
    struct CPULMHeadShadowSlab
    {
        static constexpr std::size_t kTile16BlockBytes = 288u;     ///< 256B nibbles + 32B FP16 scales per (tile16, kb).
        static constexpr std::size_t kTile16BlockPairBytes = 576u; ///< 9 x 64B cache lines per (tile16, kb pair).

        int N = 0;
        int K = 0;
        int blocks_per_row = 0;
        int tiles16 = 0;                 ///< `(N + 15) / 16`.
        std::size_t tile_stride_bytes = 0; ///< `blocks_per_row * kTile16BlockBytes`.

        AlignedVector<std::uint8_t> q4_tiles;
        AlignedVector<std::uint16_t> radii;

        [[nodiscard]] bool valid() const noexcept
        {
            return N > 0 && K > 0 && blocks_per_row > 0 &&
                   tiles16 == (N + 15) / 16 &&
                   tile_stride_bytes == static_cast<std::size_t>(blocks_per_row) * kTile16BlockBytes &&
                   q4_tiles.size() >= static_cast<std::size_t>(tiles16) * tile_stride_bytes &&
                   radii.size() >= static_cast<std::size_t>(N);
        }
    };

    /** @brief Acquire or build (once cold, cached by prepared weight identity) the CPU Q4_0 shadow slab. */
    [[nodiscard]] std::shared_ptr<const CPULMHeadShadowSlab> getOrBuildCPULMHeadShadowSlab(
        const native_quantised::CPUNativeQuantisedPackedWeights &packed);

    /** @brief Per-invocation immutable inputs for `CPULMHeadShadowEngine::executeInTeam()`. */
    struct CPULMHeadShadowRequest
    {
        CPULMHeadShadowMode mode = CPULMHeadShadowMode::Disabled;
        const float *hidden = nullptr;            ///< `[K]` FP32 input hidden vector.
        float *local_logits = nullptr;            ///< `[N]` FP32 local shard logits (`MTP_LOGITS`).
        float *gathered_logits = nullptr;         ///< Optional `[full_vocab]` FP32 gathered logits (`MTP_LOGITS_GATHERED`).
        int vocab_offset = 0;                     ///< Global vocabulary offset of this shard.
        int full_vocab = 0;                       ///< Full vocabulary width when `gathered_logits != nullptr`.
        int prefix_cols = 0;                      ///< Contiguous `[0, prefix_cols)` local columns for `ShortlistQ4Shadow`.
        const std::int32_t *extra_shortlist_buf = nullptr; ///< Optional `[count, col_0, ...]` dynamic shortlist buffer.
        int extra_shortlist_max = 0;              ///< Maximum capacity of `extra_shortlist_buf` entries after count word.
        std::span<const std::int32_t> fallback_extra_cols; ///< Static offline special local cols when dynamic buf empty.
        ITPContext *tp_ctx = nullptr;             ///< Optional TP context for in-team `ShmemSpin` compact gather.
        int refine_top_k = 64;                    ///< Top-K candidates refined in exact native arithmetic (`<= 64`).
        int serial_partition_width = 0;           ///< Optional mirrored serial partition width (0 = shard width `N`).
        CPULMHeadShadowCompactResult *compact_result = nullptr; ///< Optional workspace compact ID list for O(K) greedy sampling.
        std::uint32_t compact_producer_tag = CPULMHeadShadowCompactResult::kProducerMTP0; ///< Producer identity tag for compact_result.
        bool skip_dense_logits_write = false;     ///< Skip `-inf` init and dense writes when consumer reads `compact_result` only.
        std::optional<ISALevel> isa_override = std::nullopt; ///< Optional ISA override for parity tests (`nullopt` = `activeISALevel()`).
    };

    /** @brief Per-invocation immutable inputs for `CPULMHeadShadowEngine::executeMultiRowExactInTeam()`. */
    struct CPULMHeadShadowMultiRowRequest
    {
        const float *hidden = nullptr;            ///< `[live_rows, K]` FP32 input hidden rows.
        int live_rows = 0;                        ///< Active verifier rows (`1 <= live_rows <= 16`).
        int vocab_offset = 0;                     ///< Global vocabulary offset of this shard.
        int full_vocab = 0;                       ///< Full vocabulary width (0 = `vocab_offset + N`).
        ITPContext *tp_ctx = nullptr;             ///< Optional TP context for batched `M * 8 B` `ShmemSpin` gather.
        float *pairs_output = nullptr;            ///< `[live_rows, 2]` FP32 `(best_val, bit_cast<float>(best_gid))`.
        std::optional<ISALevel> isa_override = std::nullopt; ///< Optional ISA override for parity tests.
    };

    /**
     * @brief Persistent per-stage CPU shadow-screen executor with zero hot-path allocations.
     *
     * Must be prepared on the master thread via `prepare()` before entering the retained OpenMP team.
     * `executeInTeam()` and `executeMultiRowExactInTeam()` must be called collectively by every
     * thread of an active OpenMP team (or on 1 thread outside a parallel region) and finish with
     * all outputs published across threads.
     */
    class CPULMHeadShadowEngine final
    {
    public:
        static constexpr int kMaxRefineTopK = 64;
        static constexpr int kMaxThreads = 256;
        static constexpr int kMaxTPDegree = 64;
        static constexpr int kMaxMultiRows = 16;
        static constexpr int kMaxMultiRowSeeds = 4;
        static constexpr int kMultiRowStripRows = 8;
        static constexpr int kMultiRowMaxStrips =
            (kMaxMultiRows + kMultiRowStripRows - 1) / kMultiRowStripRows;

        struct ScoredRow
        {
            float score = -3.402823466e+38f;
            std::int32_t col = -1;
        };

        /** @brief Cold prepare on master thread: builds/fetches slab and sizes persistent scratch. */
        bool prepare(const native_quantised::CPUNativeQuantisedPackedWeights &packed,
                     int max_threads,
                     bool allocate_ub_buffer,
                     int max_rows = 1);

        /** @brief Invalidate sparse `-inf` initialization markers (called on request session reset). */
        void resetSparseInitState() noexcept
        {
            inited_local_ptr_ = nullptr;
            inited_gathered_ptr_ = nullptr;
            prev_local_count_ = 0;
            prev_gathered_count_ = 0;
        }

        /** @brief Execute CPU shadow-screened M=1 LMHead inside the caller's active OpenMP team. */
        bool executeInTeam(const native_quantised::CPUNativeQuantisedPackedWeights &packed,
                           const CPULMHeadShadowRequest &req);

        /**
         * @brief Execute multi-row (`1 <= live_rows <= 16`) Track 70 `ExactCertified` Q4_0
         *        shadow-screened verifier LMHead inside the caller's active OpenMP team.
         *
         * Streams the cached Q4_0 shadow slab ONCE across all `live_rows`, writes zero dense
         * `[M, N]` logits, exchanges two batched `M * 8 B` `ShmemSpin` gathers across TP ranks,
         * and writes 0-ULP exact winning `(val, bit_cast<float>(gid))` pairs to `req.pairs_output`.
         */
        bool executeMultiRowExactInTeam(const native_quantised::CPUNativeQuantisedPackedWeights &packed,
                                        const CPULMHeadShadowMultiRowRequest &req);

        /** @brief Return prepared shadow slab (non-null after successful `prepare()`). */
        [[nodiscard]] const std::shared_ptr<const CPULMHeadShadowSlab> &slab() const noexcept
        {
            return slab_;
        }

        /** @brief Single-row Q4_0 shadow dot product (exposed for focused ISA parity unit tests). */
        [[nodiscard]] static float dotQ4ShadowRowForTesting(
            const CPULMHeadShadowSlab &slab,
            const Q8_1Block *a_q8,
            int row,
            ISALevel isa);

    private:
        struct PreparedAct
        {
            AlignedVector<Q8_1Block> q8;
            AlignedVector<std::int8_t> a_lo;       ///< `[bpr_pad4 * 16]` elements 0..15 per block.
            AlignedVector<std::int8_t> a_hi;       ///< `[bpr_pad4 * 16]` elements 16..31 per block.
            AlignedVector<float> da;               ///< `[bpr_pad4]` FP32 block scales.
            AlignedVector<float> neg8_da_sumqs;    ///< `[bpr_pad4]` `-8.0f * da * sum_qs`.
            int bpr = 0;
            int bpr_pad4 = 0;
            float anorm = 0.0f;
        };

        std::shared_ptr<const CPULMHeadShadowSlab> slab_;
        PreparedAct act_{};
        AlignedVector<float> ub_;
        std::vector<std::int32_t> survivors_;
        std::vector<int> survivor_unit_starts_;
        std::vector<float> refined_vals_;

        // Per-thread top-K and survivor buffers sized once at prepare().
        std::vector<ScoredRow> thread_topk_;
        std::vector<int> thread_topk_counts_;
        std::vector<std::vector<std::int32_t>> thread_survivors_;
        std::vector<int> thread_survivor_offsets_;

        // Merged candidate/seed/gather buffers (fixed-size, zero hot-path allocs).
        std::array<ScoredRow, kMaxRefineTopK> merged_topk_{};
        int merged_topk_count_ = 0;
        std::array<float, kMaxRefineTopK> merged_exact_vals_{};
        std::array<float, kMaxRefineTopK * 2> send_pairs_{};
        std::array<float, kMaxTPDegree * kMaxRefineTopK * 2> recv_pairs_{};
        std::array<float, 2> seed_send_{};
        std::array<float, kMaxTPDegree * 2> seed_recv_{};
        std::array<std::int32_t, 4> exact_seed_cols_{};
        std::array<float, 4> exact_seed_vals_{};
        int exact_seed_cnt_ = 0;
        float global_tau_ = -3.402823466e+38f;
        int total_survivors_ = 0;

        // Sparse `-inf` tracking for O(K) reset of `MTP_LOGITS` & `MTP_LOGITS_GATHERED`.
        float *inited_local_ptr_ = nullptr;
        float *inited_gathered_ptr_ = nullptr;
        std::array<std::int32_t, kMaxRefineTopK> prev_local_cols_{};
        int prev_local_count_ = 0;
        std::array<std::int32_t, kMaxTPDegree * kMaxRefineTopK> prev_gathered_cols_{};
        int prev_gathered_count_ = 0;

        struct MultiRowPreparedAct
        {
            AlignedVector<Q8_1Block> q8;           ///< `[max_rows * bpr]` exact native Q8_1 blocks.
            AlignedVector<std::int8_t> a_lo;       ///< `[max_rows * bpr_pad4 * 16]`.
            AlignedVector<std::int8_t> a_hi;       ///< `[max_rows * bpr_pad4 * 16]`.
            AlignedVector<float> da;               ///< `[max_rows * bpr_pad4]`.
            AlignedVector<float> neg8_da_sumqs;    ///< `[max_rows * bpr_pad4]`.
            // Block-major 8-row strip layout `[strip][kb][j4][8]` enabling zero-GPR-spill
            // EVEX `{1to16}` memory broadcasts in AVX-512 VNNI and spill-free AVX2 pairs.
            AlignedVector<std::int32_t> lo_pack;   ///< `[max_strips * bpr * 4 * 8]`.
            AlignedVector<std::int32_t> hi_pack;   ///< `[max_strips * bpr * 4 * 8]`.
            AlignedVector<float> da_pack;          ///< `[max_strips * bpr * 8]`.
            AlignedVector<float> neg8_pack;        ///< `[max_strips * bpr * 8]`.
            // 16-row AMX tile layout `[amx_strip][kb][16 * 32]` populated once in parallel in Phase 1.
            AlignedVector<std::int8_t> amx_a;      ///< `[max_amx_strips * bpr * 512]`.
            AlignedVector<float> amx_da;           ///< `[max_amx_strips * bpr * 16]`.
            AlignedVector<float> amx_neg8;         ///< `[max_amx_strips * bpr * 16]`.
            std::array<float, kMaxMultiRows> anorm{};
        };

        struct MultiRowRefineUnit
        {
            int chunk = 0;
            int sub_z = -1;
            int row = 0;
            int s_begin = 0;
            int s_end = 0;
        };

        struct MultiRowRefineBatch
        {
            static constexpr int kMaxBatchRows = 4;
            int chunk = 0;
            int sub_z = -1;
            int count = 0;
            std::array<int, kMaxBatchRows> rows{};
            std::array<int, kMaxBatchRows> s_begin{};
            std::array<int, kMaxBatchRows> s_end{};
        };

        MultiRowPreparedAct mr_act_{};
        AlignedVector<float> mr_ub_;
        std::vector<ScoredRow> mr_thread_topk_;
        std::vector<int> mr_thread_topk_counts_;
        std::array<std::int32_t, kMaxMultiRows * kMaxMultiRowSeeds> mr_seed_cols_{};
        std::array<float, kMaxMultiRows * kMaxMultiRowSeeds> mr_seed_vals_{};
        std::array<int, kMaxMultiRows> mr_seed_cnt_{};
        std::array<float, kMaxMultiRows * 2> mr_seed_send_{};
        std::array<float, kMaxTPDegree * kMaxMultiRows * 2> mr_seed_recv_{};
        std::array<float, kMaxMultiRows> mr_global_tau_{};
        std::vector<std::vector<std::int32_t>> mr_thread_survivors_;
        std::array<std::vector<std::int32_t>, kMaxMultiRows> mr_survivors_{};
        std::array<std::vector<float>, kMaxMultiRows> mr_refined_vals_{};
        std::vector<MultiRowRefineUnit> mr_refine_units_;
        std::vector<MultiRowRefineBatch> mr_refine_batches_;
        std::array<float, kMaxMultiRows * 2> mr_send_pairs_{};
        std::array<float, kMaxTPDegree * kMaxMultiRows * 2> mr_recv_pairs_{};

        // Scratch for exact chunk evaluation (k_tiles > 1 fallback in small synthetic shapes).
        std::vector<float> chunk_partials_;
        int prepared_max_threads_ = 0;
        int prepared_max_rows_ = 1;
        int prepared_k_tiles_ = 1;
        bool prepared_ = false;
        alignas(64) std::atomic<int> next_work_unit_{0};
        alignas(64) std::atomic<bool> team_ok_{true};
    };

    /** @brief Caller-owned persistent zero-allocation scratch for `executeCPUVerifierCompactArgmaxInTeam`. */
    struct CPUVerifierCompactArgmaxScratch
    {
        static constexpr int kMaxRows = 16;
        static constexpr int kMaxThreads = 256;
        static constexpr int kMaxTP = 64;

        std::array<float, kMaxThreads * kMaxRows> thread_vals{};
        std::array<int, kMaxThreads * kMaxRows> thread_idxs{};
        std::array<float, kMaxRows * 2> send_pairs{};
        std::array<float, kMaxTP * kMaxRows * 2> recv_pairs{};
        std::atomic<bool> team_ok{true};
    };

    /**
     * @brief Exact first-token-tie-preserving in-team shard-local argmax + compact gather
     *        for multi-row CPU greedy verifier (`M = 1..16`), eliminating `M * 496 KB` AllGather.
     *
     * Computes `(best_val, bit_cast<float>(vocab_offset + best_local_idx))` per row in parallel
     * across the active OpenMP team while `local_logits` is still warm in L2/L3, exchanges ONLY
     * `live_rows * 8 B` across ranks via `tp_ctx->allgatherFloats`, and writes the `live_rows`
     * global `(best_val, bit_cast<float>(best_global_token))` pairs into `pairs_output[0..2*M-1]`.
     */
    bool executeCPUVerifierCompactArgmaxInTeam(
        const float *local_logits,
        int live_rows,
        int vocab_local,
        int vocab_offset,
        ITPContext *tp_ctx,
        float *pairs_output,
        CPUVerifierCompactArgmaxScratch &scratch,
        std::optional<ISALevel> isa_override = std::nullopt);

} // namespace llaminar2::cpu::lm_head_shadow
