/**
 * @file Perf__DSV4IndexerTopKByteExactCandidates.cpp
 * @brief D4 test-only benchmark: byte-exact faster forms of the CPU indexer top-k.
 *
 * Milestone D4 of ds-4 (see ~/ds-perf-findings/prefill-lane/ds-4/ROADMAP.md).
 * Everything in this file is a test-only benchmark. Nothing under src/ is
 * touched, nothing is selected in production, no dispatch or default changes;
 * this milestone makes no engine run.
 *
 * Production body: CPUDeepSeekV4Kernels::indexerTopK
 * (src/v2/kernels/cpu/deepseek4/CPUDeepSeekV4Kernels.cpp:534-585). Per row:
 *   visible = min((position+1)/ratio, poolRows)         (line ~560)
 *   for each visible pool block: decode the E2M1 nibbles + E8M0 scales, then
 *     score = sum over heads (ascending) of
 *       indexerAccumulate(score, dot_h, w_h, weightScale),
 *     where dot_h = sum over 32-element blocks (ascending) of
 *       fmaRn(partial, scale_j, dot),
 *     partial = sum over the 32 elements (ascending) of fmaRn(q, key, partial)
 *     -- exactly qat::indexerDot's operation sequence with the key decoded
 *     once per (row, block) and the scale folded in one FMA per block;
 *   then partial_sort (score desc, block asc) and republish ascending with
 *   -1 padding (keep = min(topK, visible)).
 * At decode rows = 1 and forTasks(rows, ...) (:545) creates ONE task, so the
 * whole stage runs on one thread while 31 wait. D1 measured this stage at
 * 3.35 ms/token at 882 tokens of context (3.7 %) and 20.80 ms/token at 6,467
 * (18.7 %), the only decode stage that grows with context.
 *
 * Real model format (test-model GGUF metadata + DeepSeekV4Config /
 * DeepSeekV4Graph; the test model is the first 6 real layers of the released
 * split GGUF, sliced by scripts/deepseek4/slice_gguf_layers.py; it is NOT the
 * released model):
 *   heads     = 64   -- "deepseek4.attention.indexer.head_count" (GGUF),
 *                       DeepSeekV4Config.cpp:125
 *   headDim   = 128  -- "deepseek4.attention.indexer.key_length",
 *                       DeepSeekV4Config.cpp:126
 *   topK      = 512  -- "deepseek4.attention.indexer.top_k",
 *                       DeepSeekV4Config.cpp:127
 *   ratio     = 4    -- DeepSeekV4Graph.cpp:953 (Stage::IndexerTopK{..., 4, ...})
 *   weightScale = 1/sqrt(headDim * heads) = 1/sqrt(128*64),
 *                       DeepSeekV4Graph.cpp:952
 *   key record = PackedIndexerKeyFormat{128}: 64 E2M1 nibble bytes + 4 E8M0
 *                       scale bytes, padded to 68 bytes (DeepSeekV4KVFormat.h:87-108)
 *   poolRows  = ceil(contextTokens / ratio)  (DeepSeekV4BufferLayout.cpp:166)
 * Queries and keys are QAT-rounded through the production helpers exactly as
 * the indexer path does: query through qat::apply(HadamardFP4) (the HeadNormRope
 * activation-quant post-operation wired at DeepSeekV4Graph.cpp:946), pool
 * entries through qat::hadamard + qat::packIndexerKey (compressorPool, Indexer
 * stream, CPUDeepSeekV4Kernels.cpp:466-468).
 *
 * Candidates (every output memcmp-compared against production -- per-block
 * scores AND selected ids -- plus guard words; all candidates call the
 * production qat helpers, never copies of them):
 *   T1  share the pool-block loop over the team when there are fewer rows
 *       than threads (block scores are independent; the per-row sort then
 *       sees the same vector). Production at decode runs one thread because
 *       forTasks(rows=1) yields one task. The rows<threads branch shares ONE
 *       per-row pair array (each block written by exactly one thread) and
 *       sorts inside an omp single; rows>=threads uses per-thread scratch.
 *   T2  decode each pool key once per call instead of once per row (pure
 *       hoist of the E2M1/scale decode, which production repeats per row).
 *   T3  16 heads per AVX-512 register; every lane keeps its own FMA order
 *       (partial per 32-element FP4 block, then fmaRn(partial, scale, dot)),
 *       and the accumulation over heads into score stays the ONE sequential
 *       chain it is (indexerAccumulate in ascending head order). The query of
 *       a row is transposed once per row (pure data movement, no arithmetic),
 *       into a per-thread scratch so lanes load contiguously.
 *
 * Production configuration: the CPU graph calls indexerTopK with scores ==
 * nullptr (DeepSeekV4Graph.cpp:951-952 binds the score buffer only for GPUs;
 * DeepSeekV4PrimitiveStage.cpp:407-409 forwards nullptr). The main equality
 * set publishes scores so per-block bytes can be compared (an optional CPU
 * diagnostic), a dedicated NullScoresEquality test and ALL timing cases run
 * the real configuration: selected ids + guards compared, and the score
 * buffer's interior asserted untouched by production and every candidate. The
 * equality data is FINITE by construction (the census fails the test unless
 * >= 99 % of the production score words are finite non-zero and not all
 * equal); inf/NaN inputs are not covered.
 *
 * Main equality data is FINITE by construction and certified by the test: the
 * production score output is censused and the test fails unless at least 99 %
 * of the words are finite and non-zero and (with >= 2 words) not all equal --
 * the M7 lesson: an output set that is all inf/NaN or all identical proves
 * nothing. A separate case uses deliberately equal scores (identical pool
 * blocks) to exercise the tie-break (score desc, block asc), ties across the
 * top-k boundary and visible < topK (the -1 padding).
 *
 * Shapes (real evidence): decode = 1 row at position 4*visible-1 (visible
 * blocks 221/1617/8192/32768/262144 = contexts of about 0.9k/6.5k/32k/131k/1M
 * tokens at ratio 4), prefill = 882/6467 contiguous rows from position 0.
 *
 * Timing rule (M7): every kernel is timed only after one untimed warm-up call
 * on the same buffers; best of 5 plus spread (max-min); each timing row prints
 * the REAL byte comparison of the timed kernel's output (scores + selected)
 * against production's. The default gtest run is the equality set plus the two
 * smallest decode timings; everything longer is DISABLED_ (repo convention).
 */

#include <gtest/gtest.h>
#include <omp.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "utils/OpenMPUtils.h"

using namespace llaminar2;

namespace
{
    // Real model geometry (see file header for citations).
    constexpr int kHeads = 64;          // deepseek4.attention.indexer.head_count
    constexpr int kHeadDim = 128;       // deepseek4.attention.indexer.key_length
    constexpr int kTopK = 512;          // deepseek4.attention.indexer.top_k
    constexpr int kRatio = 4;           // DeepSeekV4Graph.cpp:953
    constexpr float kWeightScale = 1.0f / std::sqrt(128.0f * 64.0f);   // DeepSeekV4Graph.cpp:952
    constexpr deepseek4::PackedIndexerKeyFormat kKeyFormat{kHeadDim};
    constexpr int kBlocks = kHeadDim / deepseek4::kFP4BlockSize;       // 128/32 = 4
    constexpr std::size_t kEntryBytes = kKeyFormat.entryBytes();       // 68
    constexpr int kGuardWords = 64;      // sentinel words around every output buffer
    constexpr float kGuardFloat = 9182.5f;
    constexpr std::int32_t kGuardInt = 9182;
    constexpr float kScoreFill = 1.2345f; // interior pre-fill of the score publication

    /** Restore the caller's OpenMP budget even after an assertion returns early. */
    class ThreadBudget final
    {
        int previous_;
    public:
        explicit ThreadBudget(int threads) : previous_(omp_get_max_threads())
        { omp_set_num_threads(threads); }
        ~ThreadBudget() { omp_set_num_threads(previous_); }
        ThreadBudget(const ThreadBudget &) = delete;
        ThreadBudget &operator=(const ThreadBudget &) = delete;
    };

    /** Deterministic xorshift64. */
    struct Xorshift
    {
        uint64_t state;
        explicit Xorshift(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
        uint64_t next()
        {
            uint64_t x = state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state = x;
            return x;
        }
        double uniform()
        {
            return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
        }
    };

    /**
     * One deterministic value pattern. hard=true injects signed zeros,
     * denormals and both largest magnitudes (like M7's finite set) so
     * rounding differences cannot hide; hard=false is "finite ordinary data,
     * no denormals" for timing.
     */
    void fillPattern(float *a, size_t count, uint64_t seed, float scale, bool hard)
    {
        Xorshift xs(seed);
        for (size_t i = 0; i < count; ++i)
        {
            const float order = static_cast<float>(
                std::pow(10.0, hard ? -3.0 * (xs.next() % 5u) : -1.0 * (xs.next() % 2u)));
            float v = scale * order * static_cast<float>(xs.uniform());
            if (hard)
            {
                if ((i % 97u) == 0u)
                    v = (i % 2u == 0u) ? -0.0f : 0.0f;
                if ((i % 113u) == 0u)
                    v = (i % 2u == 0u) ? std::numeric_limits<float>::denorm_min()
                                       : -std::numeric_limits<float>::denorm_min();
                if ((i % 131u) == 0u)
                    v = (i % 2u == 0u) ? scale : -scale;
            }
            a[i] = v;
        }
        // Exact cancellation pairs.
        for (size_t i = 0; i + 1 < count; ++i)
            if ((i % 8u) == 5u)
                a[i + 1] = -a[i];
    }

    /** One benchmark case: live rows, visible target, threads, position mode. */
    struct CaseSpec
    {
        const char *name;
        int rows;           // live rows
        int visibleTarget;  // visible pool blocks of the last row (decode) / capacity (prefill)
        int threads;
        bool fromZero;      // prefill: positions 0..rows-1
    };

    struct IndexerBuffers
    {
        std::vector<std::int32_t> positions;
        std::vector<float> query;        // [rows, heads, headDim] FP4-QAT-rounded
        std::vector<float> weights;      // [rows, heads]
        std::vector<std::uint8_t> pool;  // [poolRows, entryBytes]
        std::unique_ptr<float[]> scores;         // [rows, poolRows] + guards
        std::unique_ptr<std::int32_t[]> selected; // [rows, topK] + guards
        int poolRows = 0;
        int startPos = 0;
    };

    /** All path constants and output pointers one kernel invocation needs. */
    struct Ctx
    {
        int rows = 0;
        int poolRows = 0;
        int scoreRows = 0;
        const std::int32_t *positions = nullptr;
        const float *query = nullptr;
        const float *weights = nullptr;
        float weightScale = kWeightScale;
        const std::uint8_t *pool = nullptr;
        float *scores = nullptr;          // [scoreRows, poolRows] publication
        std::int32_t *selected = nullptr; // [rows, topK]
        /** Visible blocks of row r (positions are non-negative). */
        int visible(int r) const
        {
            const long long pos = static_cast<long long>(positions[r]);
            const long long v = (pos + 1) / kRatio;
            return static_cast<int>(v < poolRows ? v : poolRows);
        }
    };

    IndexerBuffers makeBuffers(const CaseSpec &spec, uint64_t seed, bool hard)
    {
        IndexerBuffers b;
        const int rows = spec.rows;
        if (spec.fromZero)
        {
            b.startPos = 0;
            b.poolRows = rows / kRatio + 1; // never caps visible
        }
        else
        {
            const long long last = static_cast<long long>(spec.visibleTarget) * kRatio - 1;
            b.startPos = static_cast<int>(std::max(0LL, last - (rows - 1)));
            b.poolRows = spec.visibleTarget; // the cap itself: last row visible == target
        }
        b.positions.resize(rows);
        for (int r = 0; r < rows; ++r) b.positions[r] = b.startPos + r;
        b.query.resize(static_cast<std::size_t>(rows) * kHeads * kHeadDim);
        b.weights.resize(static_cast<std::size_t>(rows) * kHeads);
        b.pool.resize(static_cast<std::size_t>(b.poolRows) * kEntryBytes);

        // Queries: the production indexer path QAT-rounds them (Hadamard + FP4).
        std::vector<float> tmp(static_cast<std::size_t>(rows) * kHeads * kHeadDim);
        fillPattern(tmp.data(), tmp.size(), seed, 1.0f, hard);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < kHeads; ++h)
            {
                float *q = b.query.data() + (static_cast<std::size_t>(r) * kHeads + h) * kHeadDim;
                std::memcpy(q, tmp.data() + (static_cast<std::size_t>(r) * kHeads + h) * kHeadDim,
                            kHeadDim * sizeof(float));
                deepseek4::qat::apply(deepseek4::ActivationQuant::HadamardFP4, q, kHeadDim, 0);
            }
        // Head weights: the head-weight projection output, signed finite values.
        fillPattern(b.weights.data(), b.weights.size(), seed + 0x12345ull, 0.5f, hard);

        // Pool entries: the production compressorPool indexer path =
        // hadamard (in place) + packIndexerKey.
        std::vector<float> key(kHeadDim);
        for (int blk = 0; blk < b.poolRows; ++blk)
        {
            fillPattern(key.data(), key.size(), seed + 0xabcdefull + 0x1000ull * blk, 1.0f, hard);
            deepseek4::qat::hadamard(key.data(), kHeadDim);
            deepseek4::qat::packIndexerKey(kKeyFormat, key.data(),
                                           b.pool.data() + static_cast<std::size_t>(blk) * kEntryBytes);
        }
        b.scores.reset(new float[static_cast<std::size_t>(rows) * b.poolRows + 2 * kGuardWords]);
        b.selected.reset(new std::int32_t[static_cast<std::size_t>(rows) * kTopK + 2 * kGuardWords]);
        return b;
    }

    /** Pre-fill every output buffer with a deterministic pattern. */
    void fillGuards(IndexerBuffers &b, int rows)
    {
        float *scores = b.scores.get();
        std::int32_t *selected = b.selected.get();
        for (int i = 0; i < kGuardWords; ++i)
        {
            scores[i] = kGuardFloat;
            selected[i] = kGuardInt;
        }
        const std::size_t scoreWords = static_cast<std::size_t>(rows) * b.poolRows;
        for (std::size_t i = 0; i < scoreWords; ++i) scores[kGuardWords + i] = kScoreFill;
        const std::size_t selWords = static_cast<std::size_t>(rows) * kTopK;
        for (std::size_t i = 0; i < selWords; ++i) selected[kGuardWords + i] = -12345;
        for (int i = 0; i < kGuardWords; ++i)
        {
            scores[kGuardWords + scoreWords + i] = kGuardFloat;
            selected[kGuardWords + selWords + i] = kGuardInt;
        }
    }

    /** Production, called exactly as the CPU graph calls it (stream ignored). */
    void productionIndexerTopK(const Ctx &c)
    {
        const auto kernels = deepseek4::createCPUDeepSeekV4Kernels();
        deepseek4::IndexerTopKArgs a{
            .extent = {.rows = c.rows, .liveRows = nullptr},
            .heads = kHeads,
            .format = kKeyFormat,
            .ratio = kRatio,
            .topK = kTopK,
            .poolRows = c.poolRows,
            .scoreRows = c.scoreRows,
            .positions = c.positions,
            .query = c.query,
            .weights = c.weights,
            .weightScale = c.weightScale,
            .pool = c.pool,
            .scores = c.scores,
            .selected = c.selected};
        kernels->indexerTopK(a, nullptr);
    }

    /**
     * One block's score, production's exact operation sequence, against a
     * decoded key. The qat helpers are production's (never re-implemented).
     */
    float scoreBlockDecoded(const float *query, const float *headWeights, float weightScale,
                            const float *key, const float *scale)
    {
        float score = 0.0f;
        for (int h = 0; h < kHeads; ++h)
        {
            const float *q = query + static_cast<std::size_t>(h) * kHeadDim;
            float dot = 0.0f;
            for (int j = 0; j < kBlocks; ++j)
            {
                float partial = 0.0f;
                for (int i = j * deepseek4::kFP4BlockSize; i < (j + 1) * deepseek4::kFP4BlockSize; ++i)
                    partial = deepseek4::qat::fmaRn(q[i], key[i], partial);
                dot = deepseek4::qat::fmaRn(partial, scale[j], dot);
            }
            score = deepseek4::qat::indexerAccumulate(score, dot, headWeights[h], weightScale);
        }
        return score;
    }

    /** Decode one pool record into key[headDim] and scale[blocks] (production order). */
    void decodeKey(const std::uint8_t *entry, float *key, float *scale)
    {
        for (int c = 0; c < kHeadDim; c += 2)
        {
            key[c] = deepseek4::qat::decodeE2M1(static_cast<std::uint8_t>(entry[c / 2] & 0xFu));
            key[c + 1] = deepseek4::qat::decodeE2M1(static_cast<std::uint8_t>(entry[c / 2] >> 4));
        }
        for (int j = 0; j < kBlocks; ++j)
            scale[j] = deepseek4::qat::exp2i(
                static_cast<int>(entry[kKeyFormat.scaleOffset() + j]) - 127);
    }

    /** Total order of the production top-k: score desc, block id asc (one implementation). */
    bool indexerTotalOrder(const std::pair<float, int> &x, const std::pair<float, int> &y)
    {
        return x.first > y.first || (x.first == y.first && x.second < y.second);
    }

    /** Sort + republish one row exactly as production does. */
    void sortPublishRow(const Ctx &c, int r, const std::pair<float, int> *scored)
    {
        const int visible = c.visible(r);
        const int keep = std::min(kTopK, visible);
        std::vector<std::pair<float, int>> sorted(scored, scored + visible);
        std::partial_sort(sorted.begin(), sorted.begin() + keep, sorted.end(), indexerTotalOrder);
        std::int32_t *out = c.selected + static_cast<std::size_t>(r) * kTopK;
        for (int i = 0; i < kTopK; ++i) out[i] = i < keep ? sorted[i].second : -1;
        std::sort(out, out + keep);
    }

    /** One (row, block) score with score publication, shared by the scalar paths. */
    float scoreAndPublishBlock(const Ctx &c, int r, int b, const float *key, const float *scale)
    {
        const float *q = c.query + static_cast<std::size_t>(r) * kHeads * kHeadDim;
        const float *w = c.weights + static_cast<std::size_t>(r) * kHeads;
        const float score = scoreBlockDecoded(q, w, c.weightScale, key, scale);
        if (c.scores) c.scores[static_cast<std::size_t>(r) * c.poolRows + b] = score;
        return score;
    }

    /**
     * The ONE T1 rows<threads body (D4d: no second scoring or sorting
     * implementation anywhere): distribute the visible pool blocks of each row
     * over the current OpenMP team with an omp for, then ONE thread sorts and
     * republishes the row inside an omp single. The pair buffer is
     * CALLER-OWNED -- one entry per pool block, shared by every team member --
     * and the per-thread key/scale scratch is caller-owned and tid-indexed
     * (each block b is written by exactly one thread of the omp for partition,
     * so there is no write/write race). Valid both inside an
     * OMP_WORKSHARE_REGION (standalone, one fork) and inside an already-live
     * team, where every team member must call it (or the entry wrapper).
     */
    void indexerT1BlockSharedBody(const Ctx &c, std::pair<float, int> *pairs, float *key, float *scale)
    {
        for (int r = 0; r < c.rows; ++r)
        {
            const int visible = c.visible(r);
#pragma omp for schedule(static)
            for (int b = 0; b < visible; ++b)
            {
                const int tid = omp_get_thread_num();
                float *k = key + static_cast<std::size_t>(tid) * kHeadDim;
                float *s = scale + static_cast<std::size_t>(tid) * kBlocks;
                decodeKey(c.pool + static_cast<std::size_t>(b) * kEntryBytes, k, s);
                const float score = scoreAndPublishBlock(c, r, b, k, s);
                pairs[static_cast<std::size_t>(b)] = {score, b};
            }
            // omp single: its own barrier ends only after the sort, so no
            // thread may start writing the NEXT row's pairs (same buffer)
            // while one thread still reads this row's pairs.
#pragma omp single
            {
                sortPublishRow(c, r, pairs);
            }
        }
    }

    /**
     * The T1 one-row ENTRY (D4d): runs @ref indexerT1BlockSharedBody through
     * OMP_WORKSHARE_REGION. Standalone this is exactly one fork
     * (noteOpenMPTeamFork + one omp parallel), candidateT1's behaviour today;
     * inside an already-live team every member calls it and the macro executes
     * the body directly on the enclosing team (inLexicalWorkshare() true, no
     * inner region, ZERO added forks). The caller owns pairs/key/scale -- never
     * per-thread copies: a private buffer would hold only the blocks of one
     * thread, and the single would sort an incomplete copy.
     */
    void indexerT1OneRowEntry(const Ctx &c, std::pair<float, int> *pairs, float *key, float *scale)
    {
        auto work = [&]() { indexerT1BlockSharedBody(c, pairs, key, scale); };
        OMP_WORKSHARE_REGION(work);
    }

    /**
     * T1: share the pool-block loop over the team when there are fewer rows
     * than threads (block scores are independent; the per-row sort then sees
     * the same vector). When rows >= threads, distribute rows instead like
     * production. The rows<threads branch calls the ONE factored body
     * (@ref indexerT1BlockSharedBody) through @ref indexerT1OneRowEntry:
     * shared caller-owned pair array, sort inside an omp single; the
     * rows>=threads branch uses per-thread key/scale/pair scratch.
     */
    void candidateT1(const Ctx &c)
    {
        const int maxThreads = omp_get_max_threads();
        if (c.rows < maxThreads)
        {
            std::vector<float> key(static_cast<std::size_t>(maxThreads) * kHeadDim);
            std::vector<float> scale(static_cast<std::size_t>(maxThreads) * kBlocks);
            // One shared pair array per row: every block b is written by exactly
            // one thread (the omp for partition), so there is no write/write race.
            std::vector<std::pair<float, int>> pairs(static_cast<std::size_t>(c.poolRows));
            indexerT1OneRowEntry(c, pairs.data(), key.data(), scale.data());
        }
        else
        {
            std::vector<float> key(static_cast<std::size_t>(maxThreads) * kHeadDim);
            std::vector<float> scale(static_cast<std::size_t>(maxThreads) * kBlocks);
            std::vector<std::pair<float, int>> pairs(
                static_cast<std::size_t>(maxThreads) * c.poolRows);
            auto work = [&]()
            {
#pragma omp for schedule(static)
                for (int r = 0; r < c.rows; ++r)
                {
                    const int tid = omp_get_thread_num();
                    float *k = key.data() + static_cast<std::size_t>(tid) * kHeadDim;
                    float *s = scale.data() + static_cast<std::size_t>(tid) * kBlocks;
                    auto *p = pairs.data() + static_cast<std::size_t>(tid) * c.poolRows;
                    const int visible = c.visible(r);
                    for (int b = 0; b < visible; ++b)
                    {
                        decodeKey(c.pool + static_cast<std::size_t>(b) * kEntryBytes, k, s);
                        const float score = scoreAndPublishBlock(c, r, b, k, s);
                        p[static_cast<std::size_t>(b)] = {score, b};
                    }
                    sortPublishRow(c, r, p);
                }
            };
            OMP_WORKSHARE_REGION(work);
        }
    }

    /**
     * T2: decode each pool key once per call instead of once per row (pure
     * hoist). For decode (1 row) this is structurally the same work as
     * production; for prefill rows it removes the per-row repeated decode.
     */
    void candidateT2(const Ctx &c)
    {
        int maxVisible = 1;
        for (int r = 0; r < c.rows; ++r) maxVisible = std::max(maxVisible, c.visible(r));
        std::vector<float> key(static_cast<std::size_t>(maxVisible) * kHeadDim);
        std::vector<float> scale(static_cast<std::size_t>(maxVisible) * kBlocks);
        for (int b = 0; b < maxVisible; ++b)
            decodeKey(c.pool + static_cast<std::size_t>(b) * kEntryBytes,
                      key.data() + static_cast<std::size_t>(b) * kHeadDim,
                      scale.data() + static_cast<std::size_t>(b) * kBlocks);
        auto work = [&]()
        {
#pragma omp for schedule(static)
            for (int r = 0; r < c.rows; ++r)
            {
                const int visible = c.visible(r);
                std::vector<std::pair<float, int>> scored(static_cast<std::size_t>(visible));
                for (int b = 0; b < visible; ++b)
                {
                    scored[static_cast<std::size_t>(b)] = {
                        scoreAndPublishBlock(c, r, b,
                            key.data() + static_cast<std::size_t>(b) * kHeadDim,
                            scale.data() + static_cast<std::size_t>(b) * kBlocks), b};
                }
                sortPublishRow(c, r, scored.data());
            }
        };
        OMP_WORKSHARE_REGION(work);
    }

    /**
     * T3: 16 heads per AVX-512 register; every lane keeps its own FMA order
     * (partial per 32-element FP4 block, then fmaRn(partial, scale, dot) in
     * ascending block order); the accumulation over heads into score is kept
     * as the ONE sequential chain it is (qat::indexerAccumulate, ascending
     * head order). The query of a row is transposed once per row (pure data
     * movement, no arithmetic) into a per-thread scratch, so the 16 lanes of
     * one head group load contiguously.
     */
    void candidateT3(const Ctx &c)
    {
#if defined(__AVX512F__)
        static_assert(kHeads % 16 == 0, "T3 requires a multiple of 16 heads");
        constexpr int kGroups = kHeads / 16;
        constexpr std::size_t kQTRowWords =
            static_cast<std::size_t>(kGroups) * kBlocks * deepseek4::kFP4BlockSize * 16; // 8192
        const int maxThreads = omp_get_max_threads();
        std::vector<float> key(static_cast<std::size_t>(maxThreads) * kHeadDim);
        std::vector<float> scale(static_cast<std::size_t>(maxThreads) * kBlocks);
        std::vector<float> qT(static_cast<std::size_t>(maxThreads) * kQTRowWords);
        std::vector<std::pair<float, int>> scored(
            static_cast<std::size_t>(maxThreads) * c.poolRows);
        auto work = [&]()
        {
#pragma omp for schedule(static)
            for (int r = 0; r < c.rows; ++r)
            {
                const int tid = omp_get_thread_num();
                float *kt = key.data() + static_cast<std::size_t>(tid) * kHeadDim;
                float *st = scale.data() + static_cast<std::size_t>(tid) * kBlocks;
                float *qt = qT.data() + static_cast<std::size_t>(tid) * kQTRowWords;
                auto *sc = scored.data() + static_cast<std::size_t>(tid) * c.poolRows;
                const float *q = c.query + static_cast<std::size_t>(r) * kHeads * kHeadDim;
                const float *w = c.weights + static_cast<std::size_t>(r) * kHeads;
                // Transpose the row's query (data movement only, no arithmetic):
                // qt[group][block][element][lane], 16 contiguous lanes per step.
                for (int g = 0; g < kGroups; ++g)
                    for (int lane = 0; lane < 16; ++lane)
                    {
                        const int h = g * 16 + lane;
                        for (int j = 0; j < kBlocks; ++j)
                            for (int i = 0; i < deepseek4::kFP4BlockSize; ++i)
                                qt[((static_cast<std::size_t>(g) * kBlocks + j) * deepseek4::kFP4BlockSize + i) * 16 + lane]
                                    = q[static_cast<std::size_t>(h) * kHeadDim + j * deepseek4::kFP4BlockSize + i];
                    }
                const int visible = c.visible(r);
                for (int b = 0; b < visible; ++b)
                {
                    decodeKey(c.pool + static_cast<std::size_t>(b) * kEntryBytes, kt, st);
                    float score = 0.0f;
                    for (int g = 0; g < kGroups; ++g)
                    {
                        __m512 dot = _mm512_setzero_ps();
                        for (int j = 0; j < kBlocks; ++j)
                        {
                            __m512 partial = _mm512_setzero_ps();
                            for (int i = 0; i < deepseek4::kFP4BlockSize; ++i)
                            {
                                const __m512 qi = _mm512_loadu_ps(qt +
                                    ((static_cast<std::size_t>(g) * kBlocks + j) * deepseek4::kFP4BlockSize + i) * 16);
                                const __m512 ki = _mm512_set1_ps(kt[j * deepseek4::kFP4BlockSize + i]);
                                partial = _mm512_fmadd_ps(qi, ki, partial);
                            }
                            dot = _mm512_fmadd_ps(partial, _mm512_set1_ps(st[j]), dot);
                        }
                        alignas(64) float dotv[16];
                        _mm512_store_ps(dotv, dot);
                        // ONE sequential chain, ascending head order.
                        for (int lane = 0; lane < 16; ++lane)
                            score = deepseek4::qat::indexerAccumulate(
                                score, dotv[lane], w[g * 16 + lane], c.weightScale);
                    }
                    sc[static_cast<std::size_t>(b)] = {score, b};
                    if (c.scores) c.scores[static_cast<std::size_t>(r) * c.poolRows + b] = score;
                }
                sortPublishRow(c, r, sc);
            }
        };
        OMP_WORKSHARE_REGION(work);
#else
        (void)c;
        throw std::runtime_error("T3 not built: __AVX512F__ is not defined");
#endif
    }

    /**
     * Census of the production score words (every published cell): finite
     * non-zero, zero (any sign), inf, NaN. The main test fails unless
     * >= 99 % are finite non-zero and (with >= 2 words) not all equal.
     */
    void censusProduction(const char *kernel_name, const CaseSpec &spec, const Ctx &c,
                          const float *scores)
    {
        std::size_t words = 0;
        std::size_t finite_nonzero = 0, zero = 0, inf = 0, nan = 0;
        float first = 0.0f;
        bool have_first = false, have_second = false;
        for (int r = 0; r < spec.rows; ++r)
        {
            const int visible = c.visible(r);
            for (int b = 0; b < visible; ++b)
            {
                const float v = scores[static_cast<std::size_t>(r) * c.poolRows + b];
                ++words;
                if (std::isnan(v)) ++nan;
                else if (std::isinf(v)) ++inf;
                else if (v == 0.0f) ++zero;
                else ++finite_nonzero;
                if (!have_first) { first = v; have_first = true; }
                else if (v != first) have_second = true;
            }
        }
        std::printf("CENSUS %s case=%s rows=%d visible=%d threads=%d words=%zu "
                    "finite_nonzero=%zu (%.2f %%) zero=%zu inf=%zu nan=%zu distinct>=2=%s\n",
                    kernel_name, spec.name, spec.rows, spec.visibleTarget, spec.threads, words,
                    finite_nonzero, 100.0 * static_cast<double>(finite_nonzero) / static_cast<double>(words),
                    zero, inf, nan, have_second ? "yes" : "no");
        EXPECT_GE(finite_nonzero * 100u, 99u * words)
            << "production score census for case " << spec.name << " rows=" << spec.rows
            << " visible=" << spec.visibleTarget << " threads=" << spec.threads
            << " is not >= 99 % finite non-zero (finite_nonzero=" << finite_nonzero
            << " zero=" << zero << " inf=" << inf << " nan=" << nan << ")";
        if (words >= 2)
            EXPECT_TRUE(have_second) << "production scores are all equal for case " << spec.name
                                     << " rows=" << spec.rows << " visible=" << spec.visibleTarget
                                     << " threads=" << spec.threads
                                     << " (the data cannot detect errors)";
    }

    /**
     * Full-buffer byte comparison: interiors (scores rows*poolRows, selected
     * rows*topK) memcmp against the reference, and both guard regions of the
     * candidate buffers must still hold the sentinel. With check_scores=false
     * the score buffer is compared against the ref only when refScores != null
     * (the null-scores equality compares selected+guards and checks the score
     * interior separately through scoresInteriorUntouched).
     */
    bool byteEqualFull(const char *kernel_name, const CaseSpec &spec, int rows, int poolRows,
                       const float *refScores, const std::int32_t *refSelected,
                       const IndexerBuffers &buf, bool check_scores = true)
    {
        const std::size_t words = static_cast<std::size_t>(rows) * poolRows;
        const std::size_t selWords = static_cast<std::size_t>(rows) * kTopK;
        const float *scores = buf.scores.get();
        const std::int32_t *selected = buf.selected.get();
        bool ok = true;
        for (int i = 0; i < kGuardWords; ++i)
            if (scores[i] != kGuardFloat || selected[i] != kGuardInt ||
                scores[kGuardWords + words + i] != kGuardFloat ||
                selected[kGuardWords + selWords + i] != kGuardInt)
            {
                std::printf("NOT_EQUAL %s case=%s guard word %d\n", kernel_name, spec.name, i);
                ok = false;
                break;
            }
        if (check_scores && refScores &&
            ok && std::memcmp(scores + kGuardWords, refScores, words * sizeof(float)) != 0)
        {
            std::printf("NOT_EQUAL %s case=%s scores rows=%d poolRows=%d\n",
                        kernel_name, spec.name, rows, poolRows);
            ok = false;
        }
        if (ok && std::memcmp(selected + kGuardWords, refSelected, selWords * sizeof(std::int32_t)) != 0)
        {
            std::printf("NOT_EQUAL %s case=%s selected rows=%d topK=%d\n",
                        kernel_name, spec.name, rows, kTopK);
            ok = false;
        }
        return ok;
    }

    /** Run production, then every candidate, comparing full outputs + guards. */
    void checkCase(const CaseSpec &spec, bool hard, bool census)
    {
        SCOPED_TRACE(::testing::Message{} << spec.name << " rows=" << spec.rows
                    << " visible=" << spec.visibleTarget << " threads=" << spec.threads);
        IndexerBuffers b = makeBuffers(spec, 0xd5e4b11ull + spec.rows * 131u +
            spec.visibleTarget * 7u + spec.threads, hard);
        ThreadBudget budget(spec.threads);
        Ctx c{.rows = spec.rows, .poolRows = b.poolRows, .scoreRows = spec.rows,
              .positions = b.positions.data(), .query = b.query.data(), .weights = b.weights.data(),
              .weightScale = kWeightScale, .pool = b.pool.data(),
              .scores = b.scores.get() + kGuardWords, .selected = b.selected.get() + kGuardWords};
        const std::size_t scoreWords = static_cast<std::size_t>(spec.rows) * b.poolRows;
        const std::size_t selWords = static_cast<std::size_t>(spec.rows) * kTopK;
        std::vector<float> refScores(scoreWords);
        std::vector<std::int32_t> refSelected(selWords);

        fillGuards(b, spec.rows);
        productionIndexerTopK(c);
        std::memcpy(refScores.data(), c.scores, scoreWords * sizeof(float));
        std::memcpy(refSelected.data(), c.selected, selWords * sizeof(std::int32_t));

        if (census)
            censusProduction("prod", spec, c, refScores.data());

        struct Cand { const char *name; void (*run)(const Ctx &); };
        const Cand candidates[] = {{"T1", &candidateT1}, {"T2", &candidateT2}, {"T3", &candidateT3}};
        for (const Cand &cand : candidates)
        {
            fillGuards(b, spec.rows);
            cand.run(c);
            const bool equal = byteEqualFull(cand.name, spec, spec.rows, b.poolRows,
                                             refScores.data(), refSelected.data(), b);
            EXPECT_TRUE(equal) << cand.name << " case=" << spec.name
                               << " rows=" << spec.rows << " visible=" << spec.visibleTarget
                               << " threads=" << spec.threads;
        }
    }

    /** @return True when the score publication interior still holds the fill value. */
    bool scoresInteriorUntouched(const IndexerBuffers &b, int rows)
    {
        const std::size_t words = static_cast<std::size_t>(rows) * b.poolRows;
        const float *scores = b.scores.get();
        bool ok = true;
        for (std::size_t i = 0; i < words; ++i)
            if (scores[kGuardWords + i] != kScoreFill) { ok = false; break; }
        return ok;
    }

    /**
     * Production-configuration equality: scores == nullptr (the CPU graph
     * passes no score binding; DeepSeekV4Graph.cpp:951-952 binds it only for
     * GPUs and DeepSeekV4PrimitiveStage.cpp:407-409 forwards nullptr). The
     * score publication is used only for the census; the real comparison is
     * selected ids + guards, plus the assertion that the score-buffer interior
     * is untouched by production and every candidate.
     */
    void checkCaseNullScores(const CaseSpec &spec, bool census)
    {
        SCOPED_TRACE(::testing::Message{} << spec.name << " rows=" << spec.rows
                    << " visible=" << spec.visibleTarget << " threads=" << spec.threads);
        IndexerBuffers b = makeBuffers(spec, 0x9a11c3ull + spec.rows * 41u +
            spec.visibleTarget * 13u + spec.threads, /*hard=*/true);
        ThreadBudget budget(spec.threads);
        const auto makeCtx = [&](float *scores, std::int32_t *sel)
        {
            return Ctx{.rows = spec.rows, .poolRows = b.poolRows, .scoreRows = spec.rows,
                .positions = b.positions.data(), .query = b.query.data(), .weights = b.weights.data(),
                .weightScale = kWeightScale, .pool = b.pool.data(),
                .scores = scores, .selected = sel};
        };

        // Census: one production run WITH score publication (diagnostic proof).
        if (census)
        {
            Ctx cw = makeCtx(b.scores.get() + kGuardWords, b.selected.get() + kGuardWords);
            fillGuards(b, spec.rows);
            productionIndexerTopK(cw);
            censusProduction("prod", spec, cw, cw.scores);
        }

        const std::size_t selWords = static_cast<std::size_t>(spec.rows) * kTopK;
        std::vector<std::int32_t> refSelected(selWords);

        // Production with the real CPU configuration (no scores).
        fillGuards(b, spec.rows);
        {
            Ctx cn = makeCtx(nullptr, b.selected.get() + kGuardWords);
            productionIndexerTopK(cn);
        }
        std::memcpy(refSelected.data(), b.selected.get() + kGuardWords, selWords * sizeof(std::int32_t));
        EXPECT_TRUE(scoresInteriorUntouched(b, spec.rows))
            << "production scores interior written with scores == nullptr: " << spec.name;

        struct Cand { const char *name; void (*run)(const Ctx &); };
        const Cand candidates[] = {{"T1", &candidateT1}, {"T2", &candidateT2}, {"T3", &candidateT3}};
        for (const Cand &cand : candidates)
        {
            fillGuards(b, spec.rows);
            Ctx cn = makeCtx(nullptr, b.selected.get() + kGuardWords);
            cand.run(cn);
            const bool equal = byteEqualFull(cand.name, spec, spec.rows, b.poolRows,
                                             nullptr, refSelected.data(), b, /*check_scores=*/false);
            EXPECT_TRUE(equal) << cand.name << " null-scores case=" << spec.name
                               << " rows=" << spec.rows << " visible=" << spec.visibleTarget
                               << " threads=" << spec.threads;
            EXPECT_TRUE(scoresInteriorUntouched(b, spec.rows))
                << cand.name << " scores interior written with scores == nullptr: " << spec.name;
        }
    }

    template <typename Fn>
    double timedCall(Fn &&fn)
    {
        const auto start = std::chrono::steady_clock::now();
        fn();
        const auto stop = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(stop - start).count();
    }

    struct TimingResult
    {
        double best_ms;
        double mean_ms;
        double max_ms;
        double spread_ms;
    };

    template <typename Fn>
    TimingResult bestOfFive(Fn &&kernel)
    {
        kernel(); // untimed warm-up on the same buffers
        double sum = 0.0;
        double lo = std::numeric_limits<double>::infinity();
        double hi = 0.0;
        for (int rep = 0; rep < 5; ++rep)
        {
            const double ms = timedCall(kernel);
            lo = std::min(lo, ms);
            hi = std::max(hi, ms);
            sum += ms;
        }
        return {lo, sum / 5.0, hi, hi - lo};
    }

    void printHeader()
    {
        std::printf("\n%-6s %-16s %-8s %6s %10s %10s %10s %10s  %s\n",
                    "kernel", "case", "threads", "rows", "best_ms", "mean_ms", "max_ms", "spread_ms", "bytes_equal");
    }

    void printRow(const char *kernel, const char *casing, int threads, int rows,
                  const TimingResult &r, const char *equal)
    {
        std::printf("%-6s %-16s %-8d %6d %10.3f %10.3f %10.3f %10.3f  %s\n",
                    kernel, casing, threads, rows, r.best_ms, r.mean_ms, r.max_ms, r.spread_ms, equal);
    }

    /**
     * One timing case in the PRODUCTION configuration (scores == nullptr, as
     * the CPU graph calls it): production then T1/T2/T3, each best-of-5 after
     * an untimed warm-up; every timed kernel's output is memcmp-checked
     * against production's (selected ids + guards) and the score-buffer
     * interior is asserted untouched, printed as a real yes/no.
     */
    void runTimingCase(const CaseSpec &spec, bool hard)
    {
        IndexerBuffers b = makeBuffers(spec, 0x5eed21ull + spec.rows * 17u +
            spec.visibleTarget * 3u + spec.threads, hard);
        ThreadBudget budget(spec.threads);
        const auto makeCtx = [&](float *scores, std::int32_t *sel)
        {
            return Ctx{.rows = spec.rows, .poolRows = b.poolRows, .scoreRows = spec.rows,
                .positions = b.positions.data(), .query = b.query.data(), .weights = b.weights.data(),
                .weightScale = kWeightScale, .pool = b.pool.data(),
                .scores = scores, .selected = sel};
        };
        // Production configuration: no score publication (DeepSeekV4Graph.cpp:951-952).
        Ctx c = makeCtx(nullptr, b.selected.get() + kGuardWords);
        const std::size_t selWords = static_cast<std::size_t>(spec.rows) * kTopK;
        std::vector<std::int32_t> refSelected(selWords);

        fillGuards(b, spec.rows);
        productionIndexerTopK(c);
        std::memcpy(refSelected.data(), c.selected, selWords * sizeof(std::int32_t));
        EXPECT_TRUE(scoresInteriorUntouched(b, spec.rows))
            << "prod scores interior written with scores == nullptr: " << spec.name;

        const TimingResult rp = bestOfFive([&]() { productionIndexerTopK(c); });
        printRow("prod", spec.name, spec.threads, spec.rows, rp, "ref");

        const auto compare = [&](const char *name, const TimingResult &r, auto &&run)
        {
            fillGuards(b, spec.rows);
            run();
            const bool eq = byteEqualFull(name, spec, spec.rows, b.poolRows,
                                          nullptr, refSelected.data(), b, /*check_scores=*/false);
            printRow(name, spec.name, spec.threads, spec.rows, r, eq ? "yes" : "no");
            EXPECT_TRUE(scoresInteriorUntouched(b, spec.rows))
                << name << " scores interior written with scores == nullptr: " << spec.name;
        };
        compare("T1", bestOfFive([&]() { candidateT1(c); }), [&]() { candidateT1(c); });
        compare("T2", bestOfFive([&]() { candidateT2(c); }), [&]() { candidateT2(c); });
        compare("T3", bestOfFive([&]() { candidateT3(c); }), [&]() { candidateT3(c); });
    }

    // -----------------------------------------------------------------------
    // D4d: in-team equality of the T1 one-row form. ONE caller-owned pair
    // buffer; every member of an already-live team calls the SAME entry
    // (indexerT1OneRowEntry -> indexerT1BlockSharedBody), no inner region.
    // -----------------------------------------------------------------------

    /** rows == 1 context for an output bundle (D4d one-row runner). */
    Ctx makeCtxOneRow(const IndexerBuffers &b, float *scores, std::int32_t *selected)
    {
        return Ctx{.rows = 1, .poolRows = b.poolRows, .scoreRows = 1,
                   .positions = b.positions.data(), .query = b.query.data(),
                   .weights = b.weights.data(), .weightScale = kWeightScale,
                   .pool = b.pool.data(), .scores = scores, .selected = selected};
    }

    /** One pool block's score on row 0 (production's exact operation sequence). */
    float scoreEntry(const Ctx &c, const std::uint8_t *entry)
    {
        float key[kHeadDim];
        float scale[kBlocks];
        decodeKey(entry, key, scale);
        return scoreBlockDecoded(c.query, c.weights, c.weightScale, key, scale);
    }

    /**
     * One D4d in-team width run: EVERY member of a num_threads(width) team
     * calls indexerT1OneRowEntry with ONE caller-owned pair buffer and
     * caller-owned tid-indexed key/scale scratch; scores == nullptr. Records
     * and prints the ACTUAL omp_get_num_threads() seen inside the region and
     * the distinct thread ids that entered, FAILING if the actual width
     * differs from width or if not every requested id entered. Asserts the
     * in-team call adds ZERO OpenMP team forks. The complete selected array
     * (topK int32 + guards) is memcmp-compared against the standalone
     * production reference and the score-buffer interior is asserted
     * untouched.
     */
    void runInTeamWidth(const char *caseName, const CaseSpec &spec, IndexerBuffers &b,
                        const std::vector<std::int32_t> &refSelected, int width)
    {
        SCOPED_TRACE(::testing::Message{} << caseName << " visible=" << spec.visibleTarget
                    << " W=" << width);
        std::vector<std::pair<float, int>> pairs(static_cast<std::size_t>(b.poolRows));
        std::vector<float> key(static_cast<std::size_t>(width) * kHeadDim);
        std::vector<float> scale(static_cast<std::size_t>(width) * kBlocks);
        std::vector<std::int32_t> widthsSeen(static_cast<std::size_t>(width), -1);
        bool tidsEntered[64] = {};
        fillGuards(b, 1);
        const std::uint64_t forksBefore = ::llaminar::v2::openMPTeamForkSnapshot();
#pragma omp parallel num_threads(width)
        {
            const int tid = omp_get_thread_num();
            tidsEntered[tid] = true;                 // one distinct slot per thread
            widthsSeen[tid] = omp_get_num_threads(); // actual width, recorded in-team
            Ctx cn = makeCtxOneRow(b, nullptr, b.selected.get() + kGuardWords);
            indexerT1OneRowEntry(cn, pairs.data(), key.data(), scale.data());
        }
        const std::uint64_t forksAfter = ::llaminar::v2::openMPTeamForkSnapshot();

        int actual = -1;
        int distinct = 0;
        char tidBuf[160];
        int tidPos = 0;
        for (int t = 0; t < width; ++t)
        {
            if (tidsEntered[t])
            {
                ++distinct;
                tidPos += std::snprintf(tidBuf + tidPos, sizeof(tidBuf) - static_cast<std::size_t>(tidPos),
                                        "%s%d", distinct == 1 ? "" : ",", t);
            }
            if (widthsSeen[t] >= 0)
                actual = widthsSeen[t];
        }
        EXPECT_EQ(actual, width)
            << caseName << ": actual team width " << actual << " != requested " << width;
        EXPECT_EQ(distinct, width)
            << caseName << ": distinct threads that entered " << distinct << " != " << width;
        const bool equal = byteEqualFull("T1-inteam", spec, 1, b.poolRows, nullptr,
                                         refSelected.data(), b, /*check_scores=*/false);
        EXPECT_TRUE(equal) << caseName << " visible=" << spec.visibleTarget << " W=" << width;
        EXPECT_TRUE(scoresInteriorUntouched(b, 1))
            << caseName << ": scores interior written with scores == nullptr (visible="
            << spec.visibleTarget << " W=" << width << ")";
        EXPECT_EQ(forksAfter - forksBefore, 0u)
            << caseName << ": the in-team call added " << (forksAfter - forksBefore)
            << " OpenMP team forks (visible=" << spec.visibleTarget << " W=" << width << ")";
        std::printf("INTEAM_ROW case=%s visible=%d W=%d actual=%d tids=%s forks_delta=%llu equal=%s\n",
                    caseName, spec.visibleTarget, width, actual, tidBuf,
                    static_cast<unsigned long long>(forksAfter - forksBefore), equal ? "yes" : "no");
    }

    /** D4d one-row in-team equality: finite data census, production reference, width run. */
    void runInTeamCase(const char *caseName, int visible, int width)
    {
        SCOPED_TRACE(::testing::Message{} << caseName << " visible=" << visible << " W=" << width);
        const CaseSpec spec{caseName, 1, visible, width, false};
        IndexerBuffers b = makeBuffers(spec, 0xd44d0100u + static_cast<std::uint32_t>(visible), true);
        ASSERT_EQ(b.poolRows, visible);
        // Census: one production run WITH score publication (diagnostic proof of finite data).
        {
            Ctx cw = makeCtxOneRow(b, b.scores.get() + kGuardWords, b.selected.get() + kGuardWords);
            fillGuards(b, 1);
            productionIndexerTopK(cw);
            ASSERT_EQ(cw.visible(0), visible);
            censusProduction("prod-inteam", spec, cw, cw.scores);
        }
        // Reference: production in the real CPU configuration (scores == nullptr).
        std::vector<std::int32_t> refSelected(static_cast<std::size_t>(kTopK));
        fillGuards(b, 1);
        {
            Ctx cn = makeCtxOneRow(b, nullptr, b.selected.get() + kGuardWords);
            productionIndexerTopK(cn);
        }
        std::memcpy(refSelected.data(), b.selected.get() + kGuardWords, kTopK * sizeof(std::int32_t));
        EXPECT_TRUE(scoresInteriorUntouched(b, 1));
        runInTeamWidth(caseName, spec, b, refSelected, width);
    }

    /**
     * D4d one-row in-team TIE sub-case at visible = 600. (a) allEqual: every
     * pool record is byte-identical, so every visible block has the SAME score
     * (tie-break score desc, block asc; blocks 0..511 kept, 512..599 dropped;
     * n_strictly_greater 0 < 512 < 600 = n_greater_or_equal). (b) mixed:
     * 400 natural records + 200 byte-copies of the record at descending rank
     * 350 (index 349 of the total-order sort), chosen without any search: the
     * tie run spans ranks [nsg, nsg + 200 + pre-existing ties], and since the
     * source has exactly-rank-strictly-greater <= 349 strictly-above entries
     * and >= 349 + 1 + 200 = 550 entries >= s, the cut at rank 512 always
     * falls inside the run (nsg < 512 < nge) for ANY finite data. Tie scores
     * are asserted finite and bitwise equal and the helper score is asserted
     * bitwise equal to production's published score for every block; the
     * independent expected selection (ids > s plus the lowest ids == s) is
     * memcmp-compared against the production reference; non-tie data passes
     * the existing finite non-zero census.
     */
    void runInTeamTieCase(const char *caseName, int width, bool allEqual)
    {
        const int visible = 600;
        SCOPED_TRACE(::testing::Message{} << caseName << " visible=" << visible << " W=" << width);
        const CaseSpec spec{caseName, 1, visible, width, false};
        IndexerBuffers b = makeBuffers(spec, 0xd44d0200u + static_cast<std::uint32_t>(visible), true);
        ASSERT_EQ(visible, 600); // position mask: the cut needs visible == poolRows == 600
        ASSERT_EQ(b.poolRows, visible);
        const int tieFirst = allEqual ? 0 : 400;
        int sourceBlk = -1;
        if (allEqual)
        {
            for (int p = 1; p < b.poolRows; ++p)
                std::memcpy(b.pool.data() + static_cast<std::size_t>(p) * kEntryBytes,
                            b.pool.data(), kEntryBytes);
        }
        else
        {
            // Score blocks 0..399 serially with production's exact sequence.
            // They are finite by construction: every operand is a QAT value
            // (|E2M1| <= 6, E8M0 exponents bounded by the fill-pattern amax,
            // |key| <= 6 * 2^3, |head weight| <= 0.5), so no partial, dot or
            // accumulated score can reach inf or NaN; assert all 400 anyway.
            Ctx c0 = makeCtxOneRow(b, nullptr, b.selected.get() + kGuardWords);
            std::vector<std::pair<float, int>> nat(static_cast<std::size_t>(400));
            for (int blk = 0; blk < 400; ++blk)
            {
                const float s = scoreEntry(c0, b.pool.data() + static_cast<std::size_t>(blk) * kEntryBytes);
                ASSERT_TRUE(std::isfinite(s))
                    << caseName << ": natural block " << blk << " score not finite";
                nat[static_cast<std::size_t>(blk)] = {s, blk};
            }
            std::sort(nat.begin(), nat.end(), indexerTotalOrder);
            sourceBlk = nat[349].second; // descending rank 350, no stepping
            // Duplicate ALL score inputs: the source record (nibbles AND the
            // four scale bytes) into blocks 400..599; identical inputs give
            // bitwise-identical scores.
            const std::uint8_t *src = b.pool.data() + static_cast<std::size_t>(sourceBlk) * kEntryBytes;
            for (int blk = 400; blk < visible; ++blk)
            {
                std::memcpy(b.pool.data() + static_cast<std::size_t>(blk) * kEntryBytes, src, kEntryBytes);
                ASSERT_EQ(std::memcmp(b.pool.data() + static_cast<std::size_t>(blk) * kEntryBytes,
                                      src, kEntryBytes), 0)
                    << caseName << ": tie record " << blk << " differs from the source record";
            }
        }
        // Census: production WITH score publication; the helper score is
        // asserted bitwise equal to the production-published score for every
        // block, and the tie scores are finite and bitwise equal (extended to
        // the source block in the mixed case).
        Ctx cw = makeCtxOneRow(b, b.scores.get() + kGuardWords, b.selected.get() + kGuardWords);
        fillGuards(b, 1);
        productionIndexerTopK(cw);
        ASSERT_EQ(cw.visible(0), visible);
        std::vector<float> blkScore(static_cast<std::size_t>(visible));
        float tieScore = 0.0f;
        int nsg = 0, nge = 0;
        {
            Ctx ch = makeCtxOneRow(b, nullptr, b.selected.get() + kGuardWords);
            for (int blk = 0; blk < visible; ++blk)
            {
                blkScore[static_cast<std::size_t>(blk)] =
                    scoreEntry(ch, b.pool.data() + static_cast<std::size_t>(blk) * kEntryBytes);
                ASSERT_EQ(blkScore[static_cast<std::size_t>(blk)],
                          cw.scores[static_cast<std::size_t>(blk)])
                    << caseName << ": helper score != production-published score at block " << blk;
            }
            tieScore = blkScore[static_cast<std::size_t>(tieFirst)];
            ASSERT_TRUE(std::isfinite(tieScore) && tieScore != 0.0f)
                << caseName << ": tie score not finite non-zero (" << tieScore << ")";
            for (int blk = tieFirst + 1; blk < visible; ++blk)
                ASSERT_EQ(blkScore[static_cast<std::size_t>(blk)], tieScore)
                    << caseName << ": tie scores not bitwise equal at block " << blk;
            if (!allEqual)
                ASSERT_EQ(blkScore[static_cast<std::size_t>(sourceBlk)], tieScore)
                    << caseName << ": source block score not equal to the tie score";
            if (allEqual)
            {
                // Deliberately all-equal: the census "not all equal" clause
                // cannot hold; verify finite non-zero for every word instead.
                for (int blk = 0; blk < visible; ++blk)
                    ASSERT_TRUE(std::isfinite(blkScore[static_cast<std::size_t>(blk)]) &&
                                blkScore[static_cast<std::size_t>(blk)] != 0.0f)
                        << caseName << ": uniform-tie score not finite non-zero at block " << blk;
            }
            else
            {
                censusProduction("prod-inteam-tie", spec, cw, cw.scores);
            }
            // Cut proof: the tie run spans [nsg, nsg + 200 + pre-existing
            // ties]; nsg <= 349 (the source sits at index 349 of the descending
            // order, so at most 349 scores are strictly above) and nge >= 550
            // (indices 0..349 plus the 200 copies), so the rank-512 cut always
            // falls inside the run: nsg < 512 < nge for any finite data.
            for (int blk = 0; blk < visible; ++blk)
            {
                if (blkScore[static_cast<std::size_t>(blk)] > tieScore) ++nsg;
                if (blkScore[static_cast<std::size_t>(blk)] >= tieScore) ++nge;
            }
            ASSERT_LT(nsg, kTopK)
                << caseName << ": cut not inside the tie run (nsg=" << nsg << ")";
            ASSERT_GT(nge, kTopK)
                << caseName << ": cut not inside the tie run (nge=" << nge << ")";
            std::printf("INTEAM_TIE case=%s W=%d tie=%d source=%d s=%g nsg=%d nge=%d\n",
                        caseName, width, tieFirst, sourceBlk, static_cast<double>(tieScore), nsg, nge);
        }
        // Reference: production, scores == nullptr.
        std::vector<std::int32_t> refSelected(static_cast<std::size_t>(kTopK));
        fillGuards(b, 1);
        {
            Ctx cn = makeCtxOneRow(b, nullptr, b.selected.get() + kGuardWords);
            productionIndexerTopK(cn);
        }
        std::memcpy(refSelected.data(), b.selected.get() + kGuardWords, kTopK * sizeof(std::int32_t));
        EXPECT_TRUE(scoresInteriorUntouched(b, 1));
        // Independent expected selection: every id with score > s, plus the
        // (kTopK - nsg) LOWEST block ids among score == s, published ascending;
        // memcmp against the production reference (0..511 in the all-equal
        // case, where nsg = 0 and nge = 600).
        {
            std::vector<std::int32_t> expected;
            expected.reserve(static_cast<std::size_t>(kTopK));
            std::vector<int> tied;
            for (int blk = 0; blk < visible; ++blk)
            {
                const float sc = blkScore[static_cast<std::size_t>(blk)];
                if (sc > tieScore)
                    expected.push_back(blk);
                else if (sc == tieScore)
                    tied.push_back(blk);
            }
            std::sort(tied.begin(), tied.end());
            const int take = kTopK - static_cast<int>(expected.size());
            ASSERT_GE(take, 0) << caseName << ": more than topK scores above the tie";
            ASSERT_LE(take, static_cast<int>(tied.size())) << caseName << ": too few tie ids";
            expected.insert(expected.end(), tied.begin(), tied.begin() + take);
            std::sort(expected.begin(), expected.end());
            ASSERT_EQ(expected.size(), static_cast<std::size_t>(kTopK));
            EXPECT_EQ(std::memcmp(expected.data(), refSelected.data(), kTopK * sizeof(std::int32_t)), 0)
                << caseName << ": production reference != independent expected selection";
        }
        // The equal-score run must straddle rank 512: some of its blocks in the
        // kept set, some outside (verified on the production reference).
        bool tieKept = false, tieDropped = false;
        for (int i = 0; i < kTopK; ++i)
            if (refSelected[static_cast<std::size_t>(i)] >= tieFirst)
                tieKept = true;
        for (int blk = tieFirst; blk < visible; ++blk)
        {
            bool inKeep = false;
            for (int i = 0; i < kTopK; ++i)
                if (refSelected[static_cast<std::size_t>(i)] == blk)
                {
                    inKeep = true;
                    break;
                }
            if (!inKeep)
            {
                tieDropped = true;
                break;
            }
        }
        EXPECT_TRUE(tieKept && tieDropped)
            << caseName << ": tie run does not straddle rank 512 (kept=" << tieKept
            << " dropped=" << tieDropped << ")";
        runInTeamWidth(caseName, spec, b, refSelected, width);
    }
} // namespace

/**
 * Byte-equality of every candidate against production for the full D4 equality
 * set with FINITE adversarial data (certified by the census): rows
 * {1,2,5,17,130} with contiguous positions, the last row at 1/3/221/1617/8192
 * visible blocks (position = 4*visible-1; larger row sets with a small target
 * start at position 0 and exercise the poolRows cap), threads {1,8,32}, all
 * candidates. Scores and selected ids are both compared, with guard words.
 * Prefill-shaped equality at 882 and 6467 rows from position 0 is included.
 */
TEST(DSV4IndexerTopK, ByteEqualityFullTestSet)
{
    const int rows_values[] = {1, 2, 5, 17, 130};
    const int visible_values[] = {1, 3, 221, 1617, 8192};
    const int threads_values[] = {1, 8, 32};
    for (int rows : rows_values)
        for (int visible : visible_values)
            for (int threads : threads_values)
            {
                char name[64];
                std::snprintf(name, sizeof(name), "r%d-v%d", rows, visible);
                const CaseSpec spec{name, rows, visible, threads, false};
                checkCase(spec, /*hard=*/true, /*census=*/true);
            }
    for (int rows : {882, 6467})
        for (int threads : threads_values)
        {
            char name[64];
            std::snprintf(name, sizeof(name), "prefill%d", rows);
            const CaseSpec spec{name, rows, rows / kRatio + 1, threads, true};
            checkCase(spec, /*hard=*/true, /*census=*/true);
        }
    // Top-k boundary: visible straddles topK both ways (511/512/513; ties by
    // score are already handled by the tie case; this set covers the keep =
    // min(topK, visible) republish boundary with distinct scores).
    for (int visible : {511, 512, 513})
        for (int rows : {1, 3})
            for (int threads : threads_values)
            {
                char name[64];
                std::snprintf(name, sizeof(name), "boundary-r%d-v%d", rows, visible);
                const CaseSpec spec{name, rows, visible, threads, false};
                checkCase(spec, /*hard=*/true, /*census=*/true);
            }
    // T1 branch boundary: rows {31,32,33} against 32 threads crosses the
    // rows < threads (block-shared) / rows >= threads (row-partitioned) split.
    for (int rows : {31, 32, 33})
        for (int visible : {3, 221, 1617})
        {
            char name[64];
            std::snprintf(name, sizeof(name), "branch-r%d-v%d", rows, visible);
            const CaseSpec spec{name, rows, visible, 32, false};
            checkCase(spec, /*hard=*/true, /*census=*/true);
        }
}

/**
 * Production configuration equality: the CPU graph calls indexerTopK without
 * any score publication (DeepSeekV4Graph.cpp:951-952 binds the score buffer
 * only for GPUs; DeepSeekV4PrimitiveStage.cpp:407-409 forwards nullptr), so
 * scores == nullptr is what production sees. Production is run once WITH
 * scores only for the census; the comparison is selected ids + guards and
 * the assertion that the score-buffer interior is untouched (still the fill
 * value) for production and every candidate.
 */
TEST(DSV4IndexerTopK, NullScoresEquality)
{
    const int rows_values[] = {1, 2, 17, 130};
    const int visible_values[] = {3, 221, 1617};
    const int threads_values[] = {1, 8, 32};
    for (int rows : rows_values)
        for (int visible : visible_values)
            for (int threads : threads_values)
            {
                char name[64];
                std::snprintf(name, sizeof(name), "ns-r%d-v%d", rows, visible);
                const CaseSpec spec{name, rows, visible, threads, false};
                checkCaseNullScores(spec, /*census=*/true);
            }
}

/**
 * Deliberately equal scores: every pool record is byte-identical, so every
 * visible block of a row has the same score. This exercises the tie-break
 * (score desc, block asc), ties across the top-k boundary (visible > topK)
 * and visible < topK (the -1 padding) over the full equality matrix.
 */
TEST(DSV4IndexerTopK, TieBreakEqualScores)
{
    const int rows_values[] = {1, 2, 5, 17, 130};
    const int visible_values[] = {1, 3, 221, 1617, 8192};
    const int threads_values[] = {1, 8, 32};
    for (int rows : rows_values)
        for (int visible : visible_values)
            for (int threads : threads_values)
            {
                char name[64];
                std::snprintf(name, sizeof(name), "tie-r%d-v%d", rows, visible);
                const CaseSpec spec{name, rows, visible, threads, false};
                IndexerBuffers b = makeBuffers(spec, 0xbee4ull + rows * 3u + visible, true);
                for (std::size_t p = 1; p < static_cast<std::size_t>(b.poolRows); ++p)
                    std::memcpy(b.pool.data() + p * kEntryBytes, b.pool.data(), kEntryBytes);
                ThreadBudget budget(threads);
                Ctx c{.rows = spec.rows, .poolRows = b.poolRows, .scoreRows = spec.rows,
                      .positions = b.positions.data(), .query = b.query.data(), .weights = b.weights.data(),
                      .weightScale = kWeightScale, .pool = b.pool.data(),
                      .scores = b.scores.get() + kGuardWords, .selected = b.selected.get() + kGuardWords};
                const std::size_t scoreWords = static_cast<std::size_t>(spec.rows) * b.poolRows;
                const std::size_t selWords = static_cast<std::size_t>(spec.rows) * kTopK;
                std::vector<float> refScores(scoreWords);
                std::vector<std::int32_t> refSelected(selWords);
                fillGuards(b, spec.rows);
                productionIndexerTopK(c);
                std::memcpy(refScores.data(), c.scores, scoreWords * sizeof(float));
                std::memcpy(refSelected.data(), c.selected, selWords * sizeof(std::int32_t));
                // The tie case must have all-equal scores per row (else it fails to exercise ties).
                for (int r = 0; r < c.rows; ++r)
                {
                    const int vis = c.visible(r);
                    for (int b2 = 1; b2 < vis; ++b2)
                        ASSERT_EQ(refScores[static_cast<std::size_t>(r) * b.poolRows + b2],
                                  refScores[static_cast<std::size_t>(r) * b.poolRows])
                            << "tie case rows=" << rows << " visible=" << visible << " r=" << r;
                }
                // The tied scores must be finite and non-zero (all-inf ties
                // would prove less about ordering than a real tie).
                bool tie_finite_nonzero = true;
                for (int r = 0; r < c.rows; ++r)
                {
                    const int vis = c.visible(r);
                    for (int b2 = 0; b2 < vis; ++b2)
                    {
                        const float v = refScores[static_cast<std::size_t>(r) * b.poolRows + b2];
                        if (!std::isfinite(v) || v == 0.0f) { tie_finite_nonzero = false; break; }
                    }
                    if (!tie_finite_nonzero) break;
                }
                ASSERT_TRUE(tie_finite_nonzero)
                    << "tied scores are not finite non-zero: rows=" << rows
                    << " visible=" << visible << " threads=" << threads;
                struct Cand { const char *name; void (*run)(const Ctx &); };
                const Cand candidates[] = {{"T1", &candidateT1}, {"T2", &candidateT2}, {"T3", &candidateT3}};
                for (const Cand &cand : candidates)
                {
                    fillGuards(b, spec.rows);
                    cand.run(c);
                    EXPECT_TRUE(byteEqualFull(cand.name, spec, spec.rows, b.poolRows,
                                              refScores.data(), refSelected.data(), b))
                        << cand.name << " tie rows=" << rows << " visible=" << visible
                        << " threads=" << threads;
                }
            }
}

/**
 * D4d: in-team equality of the T1 one-row form. Inside
 * `omp parallel num_threads(W)` EVERY member calls the SAME entry
 * (indexerT1OneRowEntry -> OMP_WORKSHARE_REGION -> the ONE factored body)
 * with ONE caller-owned pair buffer and scores == nullptr; the complete
 * selected array is memcmp-compared to the standalone production reference.
 * Cases: rows == 1 with visible 511, 512, 513, 600, 1617 at W = 1, 3, 7, 32;
 * the actual team width and the distinct thread ids that entered are printed
 * and asserted == W, and the in-team call must add ZERO OpenMP forks.
 */
TEST(DSV4IndexerTopK, InTeamEqualityOneRow)
{
    for (int visible : {511, 512, 513, 600, 1617})
        for (int width : {1, 3, 7, 32})
            runInTeamCase("onerow", visible, width);
}

/**
 * D4d: in-team tie case (a) -- every pool record byte-identical, so every
 * visible block has the SAME score at 600 visible blocks (the equal-score run
 * 0..599 straddles rank 512: 0..511 kept, 512..599 dropped). Tie scores are
 * asserted finite non-zero and bitwise equal; W = 1, 3, 7, 32.
 */
TEST(DSV4IndexerTopK, InTeamEqualityTieAllEqual)
{
    for (int width : {1, 3, 7, 32})
        runInTeamTieCase("tieallequal", width, /*allEqual=*/true);
}

/**
 * D4d: in-team tie case (b) -- 400 natural distinct records + 200 identical
 * records at 600 visible blocks, chosen so the equal-score run straddles rank
 * 512 (some inside, some outside the kept set), verified on the production
 * reference itself; non-tie data passes the finite non-zero census;
 * W = 1, 3, 7, 32.
 */
TEST(DSV4IndexerTopK, InTeamEqualityTieStraddle)
{
    for (int width : {1, 3, 7, 32})
        runInTeamTieCase("tiestraddle", width, /*allEqual=*/false);
}

/**
 * D4d DETERMINISTIC NEGATIVE CONTROL: a per-thread (private) pair buffer
 * would make the omp single sort ONE thread's incomplete copy, so a strictly
 * highest-scoring block owned (by the recorded static partition) by a thread
 * other than thread 0 would be lost. Owner is recorded in a real team; the
 * private view is built SERIALLY (sentinel lowest finite score with the true
 * block id; only thread 0's blocks real); the same sortPublishRow runs on it;
 * the result must NOT be memcmp-equal to production AND the winner's id must
 * be absent. Fails by construction: no race, no undefined behaviour, no crash.
 */
TEST(DSV4IndexerTopK, InTeamNegativePrivatePartitionMissesWinner)
{
    const int visible = 600;
    const int width = 32;
    const CaseSpec spec{"negctl", 1, visible, width, false};
    IndexerBuffers b = makeBuffers(spec, 0xd44d0300u + static_cast<std::uint32_t>(visible), true);
    ASSERT_EQ(b.poolRows, visible);

    // Accepted winning-block construction (orchestrator): (i) all 64 head
    // weights of row 0 are +0.5, so every block score is a sum of NON-NEGATIVE
    // terms (relu(dot) >= 0, weights > 0); (ii) head 0's query row is +1.0 in
    // all 128 elements; (iii) the winner record: every element +6 (E2M1 code
    // 7 in both nibbles), all four scale bytes 127 + e, so head 0's dot is
    // exactly 4 * 32 * (1 * 6) * 2^e = 768 * 2^e (every partial exact, the
    // fmaRn chain keeps the power-of-two factor) and the winner score is
    // >= fl(768 * 2^e * 0.5 * weightScale) > 0 because the other heads add
    // only non-negative terms and rounding is monotone; (iv) maxOther computed
    // serially over the other 599 blocks AFTER (i)+(ii), assert it finite, and
    // e = the SMALLEST integer in [0, 60] with winner score > maxOther -- the
    // doubling per step terminates by the bound in (iii); this is not a search
    // over candidates. Placed at block 599 (static-schedule owner recorded in
    // a real 32-thread team, asserted != 0 and width asserted == 32).
    std::fill(b.weights.begin(), b.weights.end(), 0.5f);
    std::fill(b.query.begin(), b.query.begin() + kHeadDim, 1.0f);
    Ctx c0 = makeCtxOneRow(b, nullptr, b.selected.get() + kGuardWords);
    const int winnerBlock = visible - 1;
    float maxOther = -std::numeric_limits<float>::infinity();
    for (int blk = 0; blk < visible; ++blk)
    {
        if (blk == winnerBlock)
            continue;
        maxOther = std::max(maxOther,
                            scoreEntry(c0, b.pool.data() + static_cast<std::size_t>(blk) * kEntryBytes));
    }
    ASSERT_TRUE(std::isfinite(maxOther))
        << "negative control: other-block scores are not finite (maxOther=" << maxOther << ")";
    std::uint8_t winnerEntry[kEntryBytes] = {};
    float winnerScore = 0.0f;
    int winnerExp = -1;
    for (int e = 0; e <= 60; ++e)
    {
        for (int i = 0; i < kHeadDim; i += 2)
            winnerEntry[i / 2] = static_cast<std::uint8_t>(0x77); // both nibbles 7 = 6.0
        for (int j = 0; j < kBlocks; ++j)
            winnerEntry[kKeyFormat.scaleOffset() + j] = static_cast<std::uint8_t>(127 + e);
        winnerScore = scoreEntry(c0, winnerEntry);
        if (std::isfinite(winnerScore) && winnerScore > maxOther)
        {
            winnerExp = e;
            break;
        }
    }
    ASSERT_GE(winnerExp, 0)
        << "negative control: no exponent in [0, 60] beats maxOther=" << maxOther;
    std::memcpy(b.pool.data() + static_cast<std::size_t>(winnerBlock) * kEntryBytes,
                winnerEntry, kEntryBytes);
    // Winner finite and strictly greater than every other block (checked
    // explicitly for all 599 others).
    ASSERT_TRUE(std::isfinite(winnerScore)) << "negative control: winner score not finite";
    float secondMax = -std::numeric_limits<float>::infinity();
    for (int blk = 0; blk < visible; ++blk)
    {
        const float s = scoreEntry(c0, b.pool.data() + static_cast<std::size_t>(blk) * kEntryBytes);
        ASSERT_TRUE(s < winnerScore || (blk == winnerBlock && s == winnerScore))
            << "negative control: block " << blk << " scores " << s
            << " >= winner score " << winnerScore;
        if (blk != winnerBlock)
            secondMax = std::max(secondMax, s);
    }

    // (i) Record the static-schedule owner (thread id per block) in a real team.
    std::vector<int> owner(static_cast<std::size_t>(visible));
    std::vector<std::int32_t> widthsSeen(static_cast<std::size_t>(width), -1);
#pragma omp parallel num_threads(width)
    {
        widthsSeen[omp_get_thread_num()] = omp_get_num_threads();
#pragma omp for schedule(static)
        for (int blk = 0; blk < visible; ++blk)
            owner[static_cast<std::size_t>(blk)] = omp_get_thread_num();
    }
    EXPECT_EQ(widthsSeen[0], width)
        << "negative control: actual team width " << widthsSeen[0] << " != " << width;
    ASSERT_NE(owner[static_cast<std::size_t>(winnerBlock)], 0)
        << "negative control: the static schedule must not give block " << winnerBlock
        << " to thread 0 (actual owner " << owner[static_cast<std::size_t>(winnerBlock)] << ")";

    // Production reference (real CPU configuration: no score publication).
    std::vector<std::int32_t> refSelected(static_cast<std::size_t>(kTopK));
    fillGuards(b, 1);
    {
        Ctx cn = makeCtxOneRow(b, nullptr, b.selected.get() + kGuardWords);
        productionIndexerTopK(cn);
    }
    std::memcpy(refSelected.data(), b.selected.get() + kGuardWords, kTopK * sizeof(std::int32_t));
    bool prodHasWinner = false;
    for (int i = 0; i < kTopK; ++i)
        if (refSelected[static_cast<std::size_t>(i)] == winnerBlock)
            prodHasWinner = true;
    EXPECT_TRUE(prodHasWinner)
        << "negative control: production does not select the planted winner";

    // (ii) SERIALLY build the buffer a private per-thread pair array would
    // hold: every entry a sentinel (lowest finite score, TRUE block id), then
    // only the blocks the static schedule gives to thread 0 with their real
    // scores. No concurrent write to a private buffer anywhere.
    const float sentinel = -std::numeric_limits<float>::max();
    std::vector<std::pair<float, int>> emu(static_cast<std::size_t>(visible));
    for (int blk = 0; blk < visible; ++blk)
        emu[static_cast<std::size_t>(blk)] = {sentinel, blk};
    for (int blk = 0; blk < visible; ++blk)
        if (owner[static_cast<std::size_t>(blk)] == 0)
            emu[static_cast<std::size_t>(blk)] = {
                scoreEntry(c0, b.pool.data() + static_cast<std::size_t>(blk) * kEntryBytes), blk};

    // (iii) run the same sortPublishRow on the private view (own buffer, guards).
    // The production reference bytes are already captured in refSelected, so
    // b.selected is free to reuse for the private view's published row.
    Ctx ce = makeCtxOneRow(b, nullptr, b.selected.get() + kGuardWords);
    fillGuards(b, 1);
    sortPublishRow(ce, 0, emu.data());

    // (iv) the private view must NOT equal production AND must lose the winner.
    // Guard words are checked FIRST so a "not equal" provably comes from the
    // selected ids; the memcmp result is printed.
    const std::size_t scoreWords = static_cast<std::size_t>(1) * b.poolRows;
    const std::size_t selWords = static_cast<std::size_t>(1) * kTopK;
    bool guardsIntact = true;
    for (int i = 0; i < kGuardWords; ++i)
        if (b.scores[i] != kGuardFloat || b.selected[i] != kGuardInt ||
            b.scores[kGuardWords + scoreWords + i] != kGuardFloat ||
            b.selected[kGuardWords + selWords + i] != kGuardInt)
        {
            guardsIntact = false;
            break;
        }
    EXPECT_TRUE(guardsIntact) << "negative control: guard words clobbered";
    const int selCmp = std::memcmp(refSelected.data(), ce.selected, kTopK * sizeof(std::int32_t));
    bool emuHasWinner = false;
    for (int i = 0; i < kTopK; ++i)
        if (ce.selected[i] == winnerBlock)
            emuHasWinner = true;
    EXPECT_FALSE(emuHasWinner)
        << "negative control: the private-buffer view kept the winner";
    EXPECT_NE(selCmp, 0)
        << "negative control: private-buffer view is memcmp-equal to production";
    std::printf("NEGCTL visible=%d W=%d actual=%d winner=%d owner=%d e=%d winner_score=%g "
                "second_max=%g max_other=%g guards=%s prod_has_winner=%s emu_has_winner=%s "
                "sel_memcmp=%d\n",
                visible, width, widthsSeen[0], winnerBlock, owner[static_cast<std::size_t>(winnerBlock)],
                winnerExp, static_cast<double>(winnerScore), static_cast<double>(secondMax),
                static_cast<double>(maxOther), guardsIntact ? "ok" : "CLOBBERED",
                prodHasWinner ? "yes" : "no", emuHasWinner ? "yes" : "no", selCmp);
}

/** Default-run decode timings (the two smallest, non-disabled). */
TEST(DSV4IndexerTopK, TimingDecode221_32Threads)
{
    printHeader();
    runTimingCase({"decode-v221", 1, 221, 32, false}, /*hard=*/false);
}

TEST(DSV4IndexerTopK, TimingDecode1617_32Threads)
{
    printHeader();
    runTimingCase({"decode-v1617", 1, 1617, 32, false}, /*hard=*/false);
}

/** Decode 8192 visible blocks at 32 threads (32k context). Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingDecode8192_32Threads)
{
    printHeader();
    runTimingCase({"decode-v8192", 1, 8192, 32, false}, /*hard=*/false);
}

/** Decode 32768 visible blocks at 32 threads (131k context). Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingDecode32768_32Threads)
{
    printHeader();
    runTimingCase({"decode-v32768", 1, 32768, 32, false}, /*hard=*/false);
}

/** Decode 262144 visible blocks at 32 threads (about 1M context). Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingDecode262144_32Threads)
{
    printHeader();
    runTimingCase({"decode-v262144", 1, 262144, 32, false}, /*hard=*/false);
}

/** Prefill 882 contiguous rows from position 0 at 32 threads. Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingPrefill882_32Threads)
{
    printHeader();
    runTimingCase({"prefill-882", 882, 221, 32, true}, /*hard=*/false);
}

/** Prefill 6467 contiguous rows from position 0 at 32 threads. Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingPrefill6467_32Threads)
{
    printHeader();
    runTimingCase({"prefill-6467", 6467, 1617, 32, true}, /*hard=*/false);
}

/** Decode 1617 visible blocks at 1 thread. Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingDecode1617_1Thread)
{
    printHeader();
    runTimingCase({"decode-v1617", 1, 1617, 1, false}, /*hard=*/false);
}

/** Decode 1617 visible blocks at 8 threads. Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingDecode1617_8Threads)
{
    printHeader();
    runTimingCase({"decode-v1617", 1, 1617, 8, false}, /*hard=*/false);
}

/** Decode 32768 visible blocks at 1 thread. Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingDecode32768_1Thread)
{
    printHeader();
    runTimingCase({"decode-v32768", 1, 32768, 1, false}, /*hard=*/false);
}

/** Decode 32768 visible blocks at 8 threads. Long; DISABLED by default. */
TEST(DSV4IndexerTopK, DISABLED_TimingDecode32768_8Threads)
{
    printHeader();
    runTimingCase({"decode-v32768", 1, 32768, 8, false}, /*hard=*/false);
}

/**
 * perf record -g attach target: production at decode with 32768 visible
 * blocks, looping until the deadline. NEVER timed (a profiled run is never a
 * timed run). Run the DISABLED test explicitly under the heavy lock and
 * attach:  perf record -g -p <pid> -o <receipt>/perf.data -- sleep 30
 */
TEST(DSV4IndexerTopK, DISABLED_PerfAttachProduction32768)
{
    IndexerBuffers b = makeBuffers({"perf-v32768", 1, 32768, 32, false}, 0x400f11ull, /*hard=*/false);
    ThreadBudget budget(32);
    Ctx c{.rows = 1, .poolRows = b.poolRows, .scoreRows = 1,
          .positions = b.positions.data(), .query = b.query.data(), .weights = b.weights.data(),
          .weightScale = kWeightScale, .pool = b.pool.data(),
          .scores = b.scores.get() + kGuardWords, .selected = b.selected.get() + kGuardWords};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    std::size_t calls = 0;
    while (std::chrono::steady_clock::now() < deadline)
    {
        productionIndexerTopK(c);
        ++calls;
    }
    std::printf("PERF_ATTACH_RAN calls=%zu (not timed)\n", calls);
}
