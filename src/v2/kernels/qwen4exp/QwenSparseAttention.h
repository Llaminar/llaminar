/**
 * @file QwenSparseAttention.h
 * @brief Caller-owned Qwen4Exp sparse-indexer and selected-KV execution contracts.
 *
 * The transaction base remains immutable until acceptance. Newly completed
 * pools may be written speculatively: a row can only address its own complete
 * prefix, and a later transaction overwrites any rejected pool before reuse.
 * Partial raw keys are committed separately using the accepted row count.
 * Storage, admission, streams, and publication events belong to the graph.
 */
#pragma once
#include "Qwen4ExpStateIO.h"
#include "QwenSparseAttentionArithmetic.h"
#include "QwenSparseTransactionPrior.h"
#include "../common/AcceptedRequestPrefixes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "kernels/attention/AttentionDeviceParams.h"
#include "kernels/attention/AttentionExecutionPolicy.h"

namespace llaminar2
{
class ActivationRotation;
}
namespace llaminar2::qwen4exp
{
inline constexpr int QwenSparseIndexHeads = 4; ///< Indexer query heads.
inline constexpr int QwenSparseIndexDim = 128; ///< Indexer coordinates per head.
inline constexpr int QwenSparsePool = 4; ///< Visible tokens per complete pool.
inline constexpr int QwenSparseBlocks = 512; ///< Maximum selected complete pools.
inline constexpr int kQwenSparsePhase2AMinBlockCapacity = 4097; ///< Minimum admitted pool capacity (>16K context) where Phase 2A int8x4 screening activates.

/** @brief Whether `backend` implements Phase 2A exact `int8x4` (`sdot4`/`__dp4a`/AMX/VNNI/AVX2) QSA indexer screening. */
constexpr bool supportsQwenSparseQ8Screening(DeviceType backend) noexcept
{
    return backend == DeviceType::ROCm || backend == DeviceType::CUDA || backend == DeviceType::CPU;
}

/** @brief Whether `backend` with admitted `block_capacity` pools enables the Phase 2A Q8 screening sidecar. */
constexpr bool usesQwenSparseQ8Screening(DeviceType backend, std::size_t block_capacity) noexcept
{
    return supportsQwenSparseQ8Screening(backend) &&
           block_capacity >= static_cast<std::size_t>(kQwenSparsePhase2AMinBlockCapacity);
}
inline constexpr int QwenSparseFirstRankingLogicalRow = QwenSparsePool*(QwenSparseBlocks+1)-1; ///< First zero-based row that needs pool ranking.
inline constexpr int QwenSparseSelected = 2051; ///< 2048 complete tokens plus tail.
inline constexpr int QwenSparseQueryHeads = 24; ///< Core attention query heads.
inline constexpr int QwenSparseKVHeads = 2; ///< Core attention key/value heads.
inline constexpr int QwenSparseHeadDim = 256; ///< Core attention coordinates.
inline constexpr int QwenSparsePartitions = 8; ///< Fixed selected-index arithmetic partitions.
inline constexpr int QwenSparsePartitionTokens = 257; ///< Covers 2051 indices in eight partitions.

/** @brief Explicit query authorship; keys and accepted history always remain live. */
enum class QwenSparseQueryDemand : std::uint8_t {
    AllLive,
    RankingOnly,
    ProvenNoRanking ///< Original Decode/Prefill admission proves every submitted row has visible tokens <=2051.
};
/**
 * @brief Reject unknown immutable query programs before staging or capture.
 * @param demand Closed admission-selected indexer query program.
 * @throws std::invalid_argument For an unknown enum representation.
 */
void validateQwenSparseQueryDemand(QwenSparseQueryDemand demand);

/** @brief Explicit representation; unsupported codecs cannot enter a native reader. */
enum class QwenSparseScalar : std::uint8_t { FP32, FP16, BF16 };

/** @brief Explicit rotary arithmetic authority; indexer and core phases have different invariant producers. */
enum class QwenSparseRotarySource : std::uint8_t { TablePlanes, AnalyticTheta, CanonicalEngineTheta };
/** @brief Setup-owned HF FP32 reciprocal-power frequencies for the exact 64-wide QFN rotary prefix. */
using QwenSparsePowerFrequencies=std::array<float,32>;
static_assert(sizeof(QwenSparsePowerFrequencies)==32*sizeof(float) && alignof(QwenSparsePowerFrequencies)==alignof(float));
/** @brief Construct immutable indexer frequency scalars once before capture, without allocation. */
QwenSparsePowerFrequencies makeQwenSparsePowerFrequencies(float theta,int rotaryDimension);

/**
 * @brief Immutable backend-neutral pool selection policy; Installed preserves current dispatch.
 * @details Every bounded geometry has an explicit native implementation. Declarative
 * graph callers must select it before construction; the default remains Installed.
 */
enum class QwenSparsePoolSelection : std::uint8_t
{
    Installed,
    Bounded256_512,
    Bounded512_512,
    Bounded1024_1024
};

/**
 * @brief Reject an unknown immutable selector policy before graph construction or enqueue.
 * @param policy Explicit backend-neutral selector implementation.
 * @throws std::invalid_argument If the value is outside the closed supported enum.
 * @details This check reads no execution-owned state and performs no device operation.
 */
void validateQwenSparsePoolSelection(QwenSparsePoolSelection policy);
/**
 * @brief Admit an explicit selector against immutable invocation row capacity.
 * @param policy Closed native selection policy, independent of live replay bytes.
 * @param rowCapacity Positive admitted rows, not the device-owned live count.
 * @throws std::invalid_argument For unknown policy or nonpositive admitted capacity.
 */
void validateQwenSparsePoolSelection(QwenSparsePoolSelection policy, int rowCapacity);

/**
 * @brief Optional row-local diagnostic work, published only after selection.
 * @details These are source-level element/pass counts, NOT physical HBM traffic.
 * Timing observations are collected separately outside canonical timed replay.
 */
struct QwenSparseSelectionObservation
{
    std::uint64_t score_elements; ///< Main scan scores; excludes CPU validation reads.
    std::uint64_t compactions; ///< Actual bounded-bank compaction calls.
    std::uint64_t compacted_keys; ///< Sum of each pre-compaction live bank size.
    std::uint64_t radix_passes; ///< Actual bounded histogram digits after common-prefix skips.
};
static_assert(sizeof(QwenSparseSelectionObservation) == 32);

/**
 * @brief Exact Track 50 aligned per-pool symmetric INT8 screening record (136 B).
 *
 * Emitted directly alongside FP32 `pooled_keys` during pool preparation. Both
 * norm bounds are outward-rounded nonnegative IEEE-754 binary16 encodings
 * (`0x7c00` +Inf on overflow or underflow-guard, forcing exact FP32 refinement).
 * Storing outward-rounded `||k_hat||_2` in the 2-byte alignment tail avoids
 * recomputing integer key norms during `sdot4` screening.
 */
struct alignas(8) QwenSparsePoolQ8Record
{
    std::int8_t codes[QwenSparseIndexDim]; ///< Symmetric nearest-even INT8 codes in [-127, 127].
    float scale;                           ///< FP32 scale `max_abs / 127.0f` (`0.0f` for all-zero pool).
    std::uint16_t residual_l2_hi;          ///< Outward-rounded FP16 upper bound on `||k - k_hat||_2`.
    std::uint16_t proxy_l2_hi;             ///< Outward-rounded FP16 upper bound on `||k_hat||_2`.
};
static_assert(sizeof(QwenSparsePoolQ8Record) == 136 && alignof(QwenSparsePoolQ8Record) == 8);

/** @brief Explicit decode screening query format for Track 76 zero-query-error indexing. */
enum class QwenSparseDecodeScreenMode : std::uint8_t
{
    Auto,     ///< Backend-tuned empirically optimal exact decode dispatch (production default).
    FP32,     ///< Exact FP32 Q x K8 (identically zero query quantization error + 16-subset Joint ReLU).
    TwoSlice, ///< 2-slice Q8 (q = s1*q1 + s2*q2 + e2, exact int32 dots + gamma_3 combine guard + 16-subset Joint ReLU).
    OneSlice  ///< 1-slice Q8 baseline (for matched A/B benchmarking and parity sweeps).
};

/**
 * @brief Reject an unknown decode screening query mode before capture or enqueue.
 * @param mode Closed Track 76 decode screening mode.
 * @throws std::invalid_argument For an unknown enum representation.
 */
void validateQwenSparseDecodeScreenMode(QwenSparseDecodeScreenMode mode);

/**
 * @brief Per-row quantized query and 16-subset Joint ReLU outward certificates (896 B).
 *
 * Precomputed once per live ranking row from `prepared_query[row, 0..3, 0..127]`.
 * Subset `mask in [0, 15]` sums head vectors `{h : (mask >> h) & 1}` so all 16
 * ReLU support masks can be enclosed simultaneously without dead-head erasure hazards.
 * Keeps `sizeof == 896` (exact 224 INT32 words) unchanged across 1-slice, FP32, and 2-slice modes.
 */
struct alignas(16) QwenSparseQueryQ8Meta
{
    std::int32_t q_packed[QwenSparseIndexHeads][QwenSparseIndexDim / 4]; ///< 4 heads x 32 packed int8x4 words (slice 1, 512 B).
    float q_scale[QwenSparseIndexHeads];    ///< Per-head slice-1 symmetric FP32 scale (16 B).
    float sub_q_l2[16];                     ///< Outward upper bound on `||q_S||_2` (64 B).
    float sub_q_l1[16];                     ///< Outward upper bound on `||q_S||_1` (64 B).
    float sub_u_l2[16];                     ///< Outward upper bound on `||u_S||_2` (reconstructed proxy norm, 64 B).
    float sub_u_l1[16];                     ///< Outward upper bound on `||u_S||_1` (64 B).
    float sub_eq_l2[16];                    ///< Outward upper bound on `||q_S - u_S||_2` (0 for FP32, e2 for 2-slice, e1 for 1-slice, 64 B).
    float sum_q_l2;                         ///< Outward upper bound on `sum_{h=0..3} ||q_h||_2` for `gamma_14 A` (4 B).
    std::uint32_t flags;                    ///< Bit 0: degenerate/nonfinite query scale (forces full FP32 refinement) (4 B).
    float q2_scale[QwenSparseIndexHeads];   ///< Per-head slice-2 symmetric FP32 scale `||e_1||_inf / 127` (0 if inactive) (16 B).
    std::uint32_t pad[6];                   ///< Pad to 896 B (16-byte aligned, exact 224 INT32 words) (24 B).
};
static_assert(sizeof(QwenSparseQueryQ8Meta) == 896 && alignof(QwenSparseQueryQ8Meta) == 16);

/**
 * @brief Persistent indexer state and exclusive transaction scratch.
 *
 * Indexer projections and stored pools are FP32 containers whose values are
 * rounded to representation at the reference boundaries. Norm weights already
 * include the zero-centered +1 conversion performed by the GGUF importer.
 * RoPE planes contain one cosine/sine per split-half pair (rotary_dim/2).
 */
struct QwenSparseIndexer
{
    const QwenSparseReplay *replay = nullptr; ///< Ordered immutable transaction base.
    const float *query = nullptr; ///< Raw indexer Q; unused/optional only under explicit ProvenNoRanking.
    const float *raw_keys = nullptr; ///< Raw K projection [row_capacity,128].
    const float *partial_keys = nullptr; ///< Prior raw tail [4,128], first prefix%4 rows live.
    float *pooled_keys = nullptr; ///< Persistent prepared complete pools [block_capacity,128].
    const float *query_norm = nullptr; ///< Converted query RMSNorm weights; unused under ProvenNoRanking.
    const float *key_norm = nullptr; ///< Converted RMSNorm weights [128].
    const float *cosine = nullptr; ///< Absolute-position plane [position_capacity,rotary_dim/2].
    const float *sine = nullptr; ///< Same shape as cosine.
    float *prepared_query = nullptr; ///< Exclusive prepared Q; never published by ProvenNoRanking.
    float *scores = nullptr; ///< Complete-pool scores; never consumed/published by ProvenNoRanking.
    std::int32_t *selected = nullptr; ///< Exclusive sorted logical indices [row_capacity,2051].
    std::int32_t *selected_count = nullptr; ///< Live count for every admitted row.
    int row_capacity = 0; ///< Capture geometry, independent of live_rows.
    int token_capacity = 0;
    QwenSparseWorkCounterRow work_counters; ///< Optional canonical terminal observations for actual accepted writes. ///< Admitted logical token capacity.
    int block_capacity = 0; ///< At least ceil(token_capacity/4).
    int position_capacity = 0; ///< Admitted absolute-position RoPE plane extent.
    int rotary_dim = 64; ///< Even partial split-half RoPE width, at most 128.
    float norm_epsilon = 1.0e-6f; ///< RMSNorm epsilon.
    QwenSparseScalar representation = QwenSparseScalar::FP32; ///< Indexer cast boundaries.
    QwenSparseRotarySource rotary_source = QwenSparseRotarySource::TablePlanes; ///< Explicit factor source.
    float rope_theta = 10000.0f; ///< Analytic base with exponent denominator rotary_dim.
    QwenSparsePowerFrequencies inverse_frequencies{}; ///< Setup-derived FP32 power invariants embedded by value in capture arguments.
    const QwenSparseTransactionPrior* transaction_prior=nullptr; ///< Optional typed immutable original replay/tail codec.
    QwenSparsePoolSelection pool_selection = QwenSparsePoolSelection::Installed; ///< Explicit selector candidate; scores/arithmetic are unchanged.
    QwenSparseSelectionObservation *selection_observations = nullptr; ///< Optional original [row_capacity] diagnostics; no host mirror.
    QwenSparseQueryDemand query_demand = QwenSparseQueryDemand::AllLive; ///< Explicit admitted query work; unproved prefill retains complete query authorship.
    /**
     * @brief Exact 4-token linear commutation contract for pre-pooled raw indexer keys.
     *
     * When true, `raw_keys` stores:
     *   - `[0 .. lead-1]` unpooled lead rows completing the prior partial block (`lead = min(live_rows, (4 - prefix%4) % 4)`),
     *   - `[lead .. lead + full_blocks - 1]` already 4-token averaged keys for complete blocks starting at `(prefix + lead) / 4`,
     *   - `[live_rows - tail .. live_rows - 1]` unpooled tail rows (`tail = (live_rows - lead) % 4`) for `CommitPartial`.
     */
    bool prepooled_raw_keys = false;
    /**
     * @brief Track 31B terminal-layer continuation lightcone (`594/595`).
     *
     * When true, `preparePools` still commits every complete 4-token pool across all
     * `live_rows`, while `prepareQueries`, `scorePools`, and `selectPools` execute
     * ONLY on `row = live_rows - 1` (0 differing bits on the terminal row).
     */
    bool terminal_row_only = false;
    /**
     * @brief Optional Track 50 per-pool 136 B symmetric INT8 screening sidecar `[block_capacity]`.
     *
     * When non-null, pool preparation emits exact 136 B records alongside FP32 `pooled_keys`.
     * When both `pooled_keys_q8` and `query_q8_meta` are bound on ROCm ranking invocations
     * (`block_capacity > 512`), the indexer executes exact `sdot4` interval screening and
     * refines only ambiguous pools in exact FP32 `4+5+4+1` arithmetic (`memcmp == 0`).
     */
    QwenSparsePoolQ8Record *pooled_keys_q8 = nullptr;
    /** @brief Optional per-row Q8 query and 16-subset Joint ReLU metadata scratch `[row_capacity]`. */
    QwenSparseQueryQ8Meta *query_q8_meta = nullptr;
    /** @brief Track 76 decode screening query format (`Auto` selects empirically optimal exact path). */
    QwenSparseDecodeScreenMode decode_screen_mode = QwenSparseDecodeScreenMode::Auto;
};

/**
 * @brief Acceptance-only publication of the incomplete raw indexer block.
 *
 * The original tail is read before any output write, allowing in-place commit.
 * No prefix count is mutated: the generation controller publishes its canonical
 * frontier after committing all recurrent/cache components on the same DAG.
 */
struct QwenSparsePartialCommit
{
    const QwenSparseReplay *replay = nullptr; ///< Original transaction base.
    const float *prior_partial = nullptr; ///< Original [4,128] raw tail.
    const float *raw_keys = nullptr; ///< Current raw projections [row_capacity,128].
    AcceptedRequestPrefixes acceptance; ///< One canonical request, with counts or flat accepted-row encoding.
    float *partial_keys = nullptr; ///< Persistent output [4,128].
    const QwenSparseTransactionPrior* transaction_prior=nullptr; ///< Typed immutable evidence for repeated verifier acceptance.
    int token_capacity=0; ///< Mandatory original cache geometry when transaction_prior is present.
    QwenSparseWorkCounterRow work_counters; ///< Optional original request terminal counters for actual accepted writes.

};

/** @brief Physical ordering of non-overlapping native token/head slices. */
enum class QwenSparseNativeLayout : std::uint8_t { TokenMajor, HeadMajor };

/** @brief Immutable native bank layout; all codec tables are setup-owned persistent values. */
struct QwenSparseNativeBank
{
    const void *data = nullptr; ///< Native [physical_token,kv_head,coordinate/block] bank.
    std::size_t token_stride_bytes = 0; ///< Native byte distance between token rows.
    std::size_t head_stride_bytes = 0; ///< Native byte distance between KV heads.
    TensorType codec = TensorType::FP32; ///< FP32/FP16/BF16/Q8_1/Q16_1/AQ8/TQ4/TQ8 only.
    int q16_block_size = 32; ///< Native Q16 block coordinates: 32, 64, or 128.
    const float *centroids = nullptr; ///< Canonical TQ4[16] or TQ8[256] codebook.
    const float *rotations[2]{}; ///< Canonical TQ encoding rotation [256,256] per local KV head, row-major.
    const float *anchor = nullptr; ///< Mandatory AQ8 request-local anchor [local_heads,256].
    QwenSparseNativeLayout layout = QwenSparseNativeLayout::TokenMajor; ///< Explicit native stride interpretation.
    kv_hadamard::KVHadamardBasis q81_hadamard_basis = kv_hadamard::KVHadamardBasis::None; ///< Typed Q8_1 Hadamard basis stamped by cache authority.
    int q81_hadamard_rotary_dim = 0; ///< SplitNoPE64 unrotated RoPE prefix width when q81_hadamard_basis == SplitNoPE64.
};

/** @brief Explicit canonical logical-row mapping source. */
enum class QwenSparseKVAddressing : std::uint8_t { Contiguous, FixedLogicalView, RowParameters };

/** @brief Separate native K/V codecs with canonical ring and key-transform policies. */
struct QwenSparseKV
{
    QwenSparseNativeBank keys; ///< Native key bank, consumed in its declared basis.
    QwenSparseNativeBank values; ///< Native value bank, independent of the key codec.
    QwenSparseKVAddressing addressing = QwenSparseKVAddressing::Contiguous; ///< Sole mapping selector.
    attention::AttentionKVLogicalView logical_view{}; ///< Fixed CPU/native mapping when explicitly selected.
    const attention::AttentionDeviceParams *row_parameters = nullptr; ///< Execution-owned per-row dynamic ring mapping.
    attention::AttentionKeyCachePolicy key_policy{}; ///< Explicit pre/post-RoPE cache contract.
    const float *key_cosine = nullptr; ///< Pre-RoPE unrotated keys: [absolute_position,rotary_dim/2].
    const float *key_sine = nullptr; ///< Same extent as key_cosine.
    int key_rotary_dim = 64; ///< Even pre-RoPE partial rotation width.
    int key_position_capacity = 0; ///< Absolute-position RoPE plane extent.
    QwenSparseRotarySource key_rotary_source = QwenSparseRotarySource::TablePlanes; ///< Explicit selected-key factor source.
    float key_negative_log_theta = 0.0f; ///< Setup-derived -std::log(theta), matching ordinary RoPE's native invariant producer.
};

/** @brief Per-row/head native reads published by the actual selected-index loops. */
struct QwenSparseAttentionObservation
{
    std::uint64_t key_elements = 0; ///< Native key coordinates actually decoded.
    std::uint64_t value_elements = 0; ///< Native value coordinates actually decoded.
    std::uint32_t selected_tokens = 0; ///< Live selected rows consumed by this head.
};

/** @brief Exclusive GPU partial for one fixed attention partition; reused across layers. */
struct QwenSparseAttentionPartial
{
    float maximum = 0.0f; ///< Partition logit maximum; negative infinity for an empty partition.
    float denominator = 0.0f; ///< Sum of exponentials relative to maximum.
    float weighted[QwenSparseHeadDim]; ///< Unnormalized weighted values in native attention basis.
    std::uint32_t key_elements = 0; ///< Actual key coordinate reads in this partition.
    std::uint32_t value_elements = 0; ///< Actual value coordinate reads in this partition.
};

/**
 * @brief True selected-index core attention; only selected native K/V rows are read.
 *
 * Q has already received the core Q norm and rotary transform. K has received
 * its own norm and rotary transform before cache publication. The optional
 * sigmoid gate is applied after attention, before the graph's output projection.
 */
struct QwenSparseAttention
{
    const QwenSparseReplay *replay = nullptr; ///< Current device/host row cardinality.
    const float *query = nullptr; ///< Prepared Q [row_capacity,24,256].
    QwenSparseKV kv; ///< Native cache; no full-bank conversion is permitted.
    const std::int32_t *selected = nullptr; ///< Sorted original token indices [row_capacity,2051].
    const std::int32_t *selected_count = nullptr; ///< Exact live attention extent per row.
    const float *gate = nullptr; ///< Optional raw sigmoid gate [row_capacity,24,256].
    float *output = nullptr; ///< Complete output [row_capacity,24,256].
    QwenSparseAttentionPartial *gpu_partials = nullptr; ///< Mandatory exclusive GPU scratch [row_capacity,24,8]; unused on CPU.
    QwenSparseAttentionObservation *observations = nullptr; ///< Optional execution-owned [row_capacity,24] traffic proof.
    int row_capacity = 0; ///< Admitted captured row geometry.
    int token_capacity = 0;
    QwenSparseWorkCounterRow work_counters; ///< Optional canonical terminal observations for actual accepted writes. ///< Admitted native cache token extent.
    int query_heads = 24; ///< Participant-local Q heads, retaining global GQA ownership.
    int kv_heads = 2; ///< Participant-local native KV heads.
    int query_head_start = 0; ///< First global Q head in this participant's contiguous shard.
    int kv_head_start = 0; ///< First global KV head stored in the native banks.
    int gqa_group_size = 12; ///< Global Q heads per KV head (12 for QFN 24Q/2KV, 8 for Qwen4-35B-A3B 16Q/2KV).
    QwenSparseAttentionArithmetic arithmetic = kDefaultQwenSparseAttentionArithmetic; ///< Sealed arithmetic, independent of row/context geometry.
    const ActivationRotation *kv_rotation = nullptr; ///< Optional CPU Q16_1 randomized Hadamard rotation matching KVCacheAppendStage.
    /**
     * @brief Track 31B terminal-layer continuation lightcone (`594/595`).
     *
     * When true, computes selected attention ONLY for `row = live_rows - 1` into
     * `output[last_r, :, :]` (0 differing FP32 bits on the terminal row).
     */
    bool terminal_row_only = false;
    /**
     * @brief Opt-in CPU serving prefill flag for cache-adaptive 3-ISA (AMX BF16 / AVX-512 / AVX2)
     *        stacked-row tiled core attention (default false preserves 0-ULP FixedFP32).
     */
    bool cpu_tiled_prefill = false;
};

/** @brief Number of fixed-size GroupHeads CTA slots needed per GQA KV group without straddling a KV boundary. */
inline constexpr int qsaKvSubgroupCount(int gqa_group_size, int group_heads) noexcept
{
    return (gqa_group_size + group_heads - 1) / group_heads;
}
/** @brief First CTA head-slot index for a participant starting at @p query_head_start. */
inline constexpr int qsaFirstHeadSlot(int query_head_start, int gqa_group_size, int group_heads) noexcept
{
    const int sub = qsaKvSubgroupCount(gqa_group_size, group_heads);
    return (query_head_start / gqa_group_size) * sub + (query_head_start % gqa_group_size) / group_heads;
}
/** @brief Exact CTA grid.y count for GroupHeads-tiled kernels across any GQA group size and TP shard. */
inline constexpr int qsaHeadSlotGridY(int query_head_start, int query_heads, int gqa_group_size, int group_heads) noexcept
{
    if (query_heads <= 0) return 0;
    const int sub = qsaKvSubgroupCount(gqa_group_size, group_heads);
    const int first = (query_head_start / gqa_group_size) * sub + (query_head_start % gqa_group_size) / group_heads;
    const int last_head = query_head_start + query_heads - 1;
    const int last = (last_head / gqa_group_size) * sub + (last_head % gqa_group_size) / group_heads;
    return last - first + 1;
}

/** @brief Immutable captured preparation programs, selected only by admitted row capacity. */
enum class QwenSparsePreparationProgram : std::uint8_t
{
    FusedGrouped,
    SeparatePrefill
};
/** @brief Checked original CTA counts and immutable launch program; no CTA is omitted. */
struct QwenSparsePreparationGrid
{
    int pool_blocks, query_blocks, total_blocks;
    QwenSparsePreparationProgram program;
};
/**
 * @brief Derive representable CTA extents and the retained row-regime program without live-state reads.
 * @param rows Immutable physical row capacity, independent of current live rows.
 * @return Original pool/query CTA counts, their exact sum, and the grouped/prefill launch program.
 * @throws std::invalid_argument For nonpositive rows or native signed-index overflow.
 */
[[nodiscard]] QwenSparsePreparationGrid qwenSparsePreparationGrid(int rows);

/** @brief Validate static pointer/geometry bindings without reading device state.
 * @param params Complete arena/cache indexer bindings.
 * @param paged_pools The pooled keys lie in serving pages; params names no bank for them.
 * @throws std::invalid_argument For an incomplete binding or unsupported immutable policy.
 */
void validateQwenSparseIndexer(const QwenSparseIndexer &params, bool paged_pools = false);
/** @brief Validate static native-cache/selected-index bindings.
 * @param params Native banks, sharding, mapping, and selected-output bindings.
 * @throws std::invalid_argument For incomplete codecs, ambiguous mapping, or invalid ownership.
 */
void validateQwenSparseAttention(const QwenSparseAttention &params);
/** @brief Validate static acceptance/partial-state bindings.
 * @param params Complete original-tail/candidate/acceptance bindings.
 * @throws std::invalid_argument For an incomplete binding or nonpositive row capacity.
 */
void validateQwenSparsePartialCommit(const QwenSparsePartialCommit &params);
/**
 * @brief Validate score-selection bindings without reading execution-owned state.
 * @param params Original replay/scores/selected/count geometry and explicit selector.
 * @throws std::invalid_argument For missing/overflowing/aliased or unsupported bindings.
 * @details Other indexer operands are unused; this is a score-only view of the
 * same typed contract, not an alternative score producer or request authority.
 */
void validateQwenSparseSelection(const QwenSparseIndexer &params);
/**
 * @brief Select from original finite nonnegative FP32 scores on CPU.
 * @param params Original replay and output bindings; inactive output suffix stays untouched.
 * @throws std::invalid_argument For malformed geometry/replay or consumed nonfinite scores.
 */
void cpuQwenSparseSelectPools(const QwenSparseIndexer &params);

/** @brief CPU indexer pooling, normalization, scoring, deterministic top-k, and expansion.
 * @param params Host-owned replay state and admitted persistent cache/scratch bindings.
 * @throws std::invalid_argument For invalid dynamic replay or unavailable native CPU ISA.
 */
void cpuQwenSparseIndexer(const QwenSparseIndexer &params);
/** @brief CPU native selected-index attention with fixed row-local arithmetic order.
 * @param params Host-owned selected indices, native post-RoPE banks, and output bindings.
 * @throws std::invalid_argument For invalid mapping, selected indices, codecs, or CPU ISA.
 */
void cpuQwenSparseAttention(const QwenSparseAttention &params);
/** @brief Commit the accepted incomplete block on CPU without changing its frontier.
 * @param params Original host replay, immutable candidates, and accepted-prefix decision.
 * @throws std::invalid_argument When acceptance exceeds the authenticated live extent.
 */
void cpuQwenSparseCommitPartial(const QwenSparsePartialCommit &params);

/** @brief Exact verifier raw-key retention; persistent pools/native KV are absent by construction. */
struct QwenSparseCandidateRetention
{
    const float *source;
    float *destination;
    const std::int32_t *liveRows;
    std::uint64_t *copiedBytes;
    int rowCapacity;
    QwenSparseWorkCounterRow work_counters; ///< Optional canonical terminal observations for live retained payload.
};
/** @brief Validate one intentional candidate transaction and expose its bounded native transfer. */
QwenStateTransfer qwenSparseCandidateTransfer(const QwenSparseCandidateRetention &params);

/** @brief Backend-independent sparse primitive authority used by compute stages. */
struct QwenSparsePrepareReplay;

class IQwenSparseAttentionKernels
{
public:
    /** @brief Retire a setup-owned backend bundle after its graphs are retired. */
    virtual ~IQwenSparseAttentionKernels() = default;
    /** @brief Publish exact pre-append replay and row parameters from execution-owned metadata.
     * @param params Canonical original cache cursor/count, live rows and absolute positions.
     * @param stream Exact non-default GPU stream; unused by CPU.
     */
    virtual void prepareReplay(const QwenSparsePrepareReplay &params,void *stream) const = 0;
    /** @brief Freeze exact original replay/tail evidence before native KV append. */
    virtual void snapshotPrior(const QwenSparsePriorSnapshot& params,void* stream) const = 0;
    /**
     * @brief Prepare causal indexer pools and publish sorted selected indices.
     * @param params Immutable bindings and execution-owned live state.
     * @param stream Exact non-default native GPU stream; unused by CPU.
     */
    virtual void indexer(const QwenSparseIndexer &params, void *stream) const = 0;
    /**
     * @brief Consume native selected K/V rows and publish the gated core result.
     * @param params Immutable native codecs, canonical mapping, and persistent scratch.
     * @param stream Exact non-default native GPU stream; unused by CPU.
     */
    virtual void attention(const QwenSparseAttention &params, void *stream) const = 0;
    /**
     * @brief Publish the accepted partial raw key block without changing its frontier.
     * @param params Execution-owned accepted-prefix decision and immutable candidate input.
     * @param stream Exact non-default native GPU stream; unused by CPU.
     */
    virtual void commitPartial(const QwenSparsePartialCommit &params, void *stream) const = 0;
    /** @brief Retain only live M-by128 raw indexer candidates on the exact execution stream.
     * @param params Shared raw projection, admitted transaction bank and execution-owned live count.
     * @param stream Exact non-default native GPU stream; unused by CPU.
     */
    virtual void retainCandidates(const QwenSparseCandidateRetention &params,void *stream) const = 0;
};
/** @brief Opaque-stream ROCm Phase 2A Q8 pool re-quantization entry for backend-neutral callers. */
void rocmQwenSparseQuantizePoolsRangeOnStream(
    const float *pooled_keys, QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block, int block_count, void *stream);
/** @brief Opaque-stream CUDA Phase 2A Q8 pool re-quantization entry for backend-neutral callers. */
void cudaQwenSparseQuantizePoolsRangeOnStream(
    const float *pooled_keys, QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block, int block_count, void *stream);
/** @brief CPU Phase 2A Q8 pool re-quantization entry for backend-neutral callers (archive import). */
void cpuQwenSparseQuantizePoolsRange(
    const float *pooled_keys, QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block, int block_count);
/** @brief Construct the allocation-free CPU sparse primitive bundle during setup. */
std::unique_ptr<IQwenSparseAttentionKernels> createCPUQwenSparseAttentionKernels();
/** @brief Construct the allocation-free CUDA sparse primitive bundle during setup. */
std::unique_ptr<IQwenSparseAttentionKernels> createCUDAQwenSparseAttentionKernels();
/** @brief Construct the allocation-free ROCm sparse primitive bundle during setup. */
std::unique_ptr<IQwenSparseAttentionKernels> createROCmQwenSparseAttentionKernels();
} // namespace llaminar2::qwen4exp
