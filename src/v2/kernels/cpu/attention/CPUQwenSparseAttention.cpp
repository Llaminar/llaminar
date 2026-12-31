/**
 * @file CPUQwenSparseAttention.cpp
 * @brief Allocation-free CPU QSA with persistent causal pools and native sparse reads.
 *
 * Pool, query, score, and attention work is distributed over independent rows,
 * heads, or completed blocks. Each dot and each value accumulation keeps one
 * arithmetic order for every positive worker count and grouped query geometry.
 * The heap stores only 512 block indices; attention reads at most 2051 native
 * cache rows rather than scanning a dense bank and testing a sparse mask.
 * CPUQwenSparseExecution seals original bindings and executes native fragments;
 * no selected cache head or weighted-value row is decoded into a FP32 mirror.
 */
#include "CPUQwenSparsePages.h"
#include "kernels/qwen4exp/QwenSparseQueryRowWork.h"
#include "../../qwen4exp/QwenSparseReplay.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseMath.h"
#include "kernels/qwen4exp/QwenSparseBoundedSelection.h"
#include "utils/OpenMPUtils.h"
#include "../CPURetainedTeamBarrier.h"
#include "CPUQwenSparseExecution.h"
#include "CPUQwenSparseIndexerProgram.h"
#include "utils/CPUFeatures.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>

namespace llaminar2::qwen4exp
{
namespace
{
using cpu_sparse::validateReplay;
using cpu_sparse::validateReplayRoot;

/** @brief Fail canonical counter corruption without throwing through an OpenMP single/barrier.
 * @param stage Original publication whose checked terminal counter overflowed.
 */
[[noreturn]] void counterOverflow(const char*stage)noexcept
{
    std::fputs("ERROR: CPU QSA canonical counter overflow in ",stderr);std::fputs(stage,stderr);std::fputc('\n',stderr);std::abort();
}

/** @brief Reject consumed numeric corruption without masking it through ReLU/selection or a collective exception.
 * @param stage Original producer whose declared finite arithmetic domain failed.
 */
[[noreturn]] void invalidNumeric(const char*stage)noexcept
{
    std::fputs("ERROR: CPU QSA invalid consumed numeric data in ",stderr);std::fputs(stage,stderr);std::fputc('\n',stderr);std::abort();
}

/** @brief Resolve the production ISA once per entrypoint; scalar execution is not advertised.
 * @return Original available compiled/runtime native program.
 * @throws std::invalid_argument For Scalar, foreign or unavailable execution.
 */
ISALevel nativeISA()
{
    const auto isa = activeISALevel();
    ::llaminar2::cpu::qsa_native::requireNativeProgram(isa);
    return isa;
}

/** @brief Prepare one rounded indexer head with fixed-tree RMSNorm and split-half RoPE.
 * @param input Original128-coordinate projection or produced pool.
 * @param weight Original converted128-coordinate normalization weights.
 * @param position Original absolute RoPE position; @param p Admitted representation/factor policy.
 * @param output Exclusive prepared head; full same-head input reuse is permitted.
 * @details Cast boundaries and the128-element FP32 butterfly remain the declared
 * indexer program. Its produced representation stages are not decoded KV rows.
 */
void prepare(const float *input, const float *weight, int position,
             const QwenSparseIndexer &p, float *output)
{
    // The representation is dispatched once, never once per coordinate. Every
    // admitted mode owns the same original 128-square tree and cast boundaries.
    switch(p.representation)
    {
    case QwenSparseScalar::FP32:return ::llaminar2::cpu::qsa_native::indexer::prepare<QwenSparseScalar::FP32>(input,weight,position,p,output);
    case QwenSparseScalar::FP16:return ::llaminar2::cpu::qsa_native::indexer::prepare<QwenSparseScalar::FP16>(input,weight,position,p,output);
    case QwenSparseScalar::BF16:return ::llaminar2::cpu::qsa_native::indexer::prepare<QwenSparseScalar::BF16>(input,weight,position,p,output);
    }
    ::llaminar2::cpu::qsa_native::rejectProgram();
}

/** @brief Dispatch one original four-row pool to the exact native representation program.
 * @param raw Original raw128-coordinate roots; no projected operand is copied.
 * @param weight Original converted key normalization weights.
 * @param position Original block-start RoPE position; @param p Original admitted policy.
 * @param output Exclusive prepared128-coordinate pool.
 */
void preparePool(const std::array<const float*,4>&raw,const float*weight,int position,const QwenSparseIndexer&p,float*output)noexcept
{
    switch(p.representation)
    {
    case QwenSparseScalar::FP32:return ::llaminar2::cpu::qsa_native::indexer::preparePool<QwenSparseScalar::FP32>(raw,weight,position,p,output);
    case QwenSparseScalar::FP16:return ::llaminar2::cpu::qsa_native::indexer::preparePool<QwenSparseScalar::FP16>(raw,weight,position,p,output);
    case QwenSparseScalar::BF16:return ::llaminar2::cpu::qsa_native::indexer::preparePool<QwenSparseScalar::BF16>(raw,weight,position,p,output);
    }
    ::llaminar2::cpu::qsa_native::rejectProgram();
}
/** @brief Tie original pool loads to the completed preceding head without changing the root.
 * @param original Original admitted128-coordinate pool root.
 * @param completed Completed preceding head sum, or positive zero before head0.
 * @return The identical original pointer bits, with a compiler-only dependency.
 * @details Streaming each head's fragments bounds vector liveness instead of
 * retaining the entire pool across heads. This identity copies no operand and
 * establishes no allocation, lease, publication or runtime synchronization.
 */
[[gnu::always_inline]] inline const float* followScoreHead(const float*original,float completed)noexcept
{
#if defined(__aarch64__)
    asm volatile("" : "+r"(original) : "w"(completed));
#elif defined(__x86_64__)
    asm volatile("" : "+r"(original) : "x"(completed));
#else
#error "CPU QSA score-head ordering requires a native AArch64 or x86-64 GNU-compatible register ABI"
#endif
    return original;
}
/** @brief Score the complete original pool frontier for one already-admitted ranking row.
 * @param query Original produced four-head query row, exactly4*128 coordinates.
 * @param pools Original persistent128-coordinate pool rows; never a decoded mirror.
 * @param scores Exclusive original output row for the declared complete pools.
 * @param first First pool of the scored range.
 * @param blocks Original visible complete-pool count, strictly greater than512.
 * @param isa Original execution-admitted native arithmetic program.
 * @details One call covers every block/head in this score phase, not a complete
 * M1 indexer operation. Keeping its original roots/geometry in value arguments
 * bounds GPR liveness independently of the caller's selection heap and policy.
 * No per-dot call, operand copy, allocation or new collective edge is introduced.
 * Every head retains the declared ordered native FMA chains/fold, finite check,
 * ReLU, increasing-head addition and final separate FP32 scale.
 */
[[gnu::always_inline]] inline float scoreSinglePool(const float *query, const float *pool, ISALevel isa) noexcept
{
#if defined(__AVX512F__)
    if (isa == ISALevel::AVX512)
    {
        const float *q0 = query;
        const float *q1 = query + 128;
        const float *q2 = query + 256;
        const float *q3 = query + 384;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        for (std::size_t c = 0; c < 128; c += 16)
        {
            const __m512 pv = _mm512_loadu_ps(pool + c);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + c), pv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + c), pv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + c), pv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + c), pv, a3);
        }
        const float v0 = ::llaminar2::cpu::qsa_native::fold16(a0);
        const float v1 = ::llaminar2::cpu::qsa_native::fold16(a1);
        const float v2 = ::llaminar2::cpu::qsa_native::fold16(a2);
        const float v3 = ::llaminar2::cpu::qsa_native::fold16(a3);
        if (!std::isfinite(v0) || !std::isfinite(v1) || !std::isfinite(v2) || !std::isfinite(v3))
            invalidNumeric("indexer native score");
        float score = 0.0f;
        score += std::max(0.0f, v0);
        score += std::max(0.0f, v1);
        score += std::max(0.0f, v2);
        score += std::max(0.0f, v3);
        if (!std::isfinite(score)) invalidNumeric("indexer head-score sum");
        return score * 0.08838834764831844055f;
    }
#endif
#if defined(__AVX2__)
    if (isa == ISALevel::AVX2)
    {
        const float *q0 = query;
        const float *q1 = query + 128;
        const float *q2 = query + 256;
        const float *q3 = query + 384;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (std::size_t c = 0; c < 128; c += 8)
        {
            const __m256 pv = _mm256_loadu_ps(pool + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + c), pv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + c), pv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + c), pv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + c), pv, a3);
        }
        const float v0 = ::llaminar2::cpu::qsa_native::fold8(a0);
        const float v1 = ::llaminar2::cpu::qsa_native::fold8(a1);
        const float v2 = ::llaminar2::cpu::qsa_native::fold8(a2);
        const float v3 = ::llaminar2::cpu::qsa_native::fold8(a3);
        if (!std::isfinite(v0) || !std::isfinite(v1) || !std::isfinite(v2) || !std::isfinite(v3))
            invalidNumeric("indexer native score");
        float score = 0.0f;
        score += std::max(0.0f, v0);
        score += std::max(0.0f, v1);
        score += std::max(0.0f, v2);
        score += std::max(0.0f, v3);
        if (!std::isfinite(score)) invalidNumeric("indexer head-score sum");
        return score * 0.08838834764831844055f;
    }
#endif
    float score = 0.0f;
    const float *headPool = pool;
    for (int head = 0; head < 4; ++head)
    {
        headPool = followScoreHead(headPool, score);
        const auto value = ::llaminar2::cpu::qsa_native::dot<128>(query + std::size_t(head) * 128, headPool, isa);
        if (!std::isfinite(value)) invalidNumeric("indexer native score");
        score += std::max(0.0f, value);
    }
    if (!std::isfinite(score)) invalidNumeric("indexer head-score sum");
    return score * 0.08838834764831844055f;
}

/** @brief The prepared pools of a request, in its bank or in its serving pages. */
struct PreparedPools
{
    float *bank = nullptr;
    const CPUPagedRows *pages = nullptr;
    /** @return The 128 coordinates of a pool. */
    [[gnu::always_inline]] const float *operator()(int block) const noexcept
    {
        return pages ? reinterpret_cast<const float *>((*pages)(block)) : bank + std::size_t(block) * 128;
    }
    /** @return Memory of a pool that this step completes. */
    float *fresh(int block) const noexcept { return const_cast<float *>((*this)(block)); }
};

[[gnu::noinline]] void scorePools(const float*query,const PreparedPools&pools,float*scores,int first,int blocks,ISALevel isa)noexcept
{
    for(int block=0;block<blocks;++block)
        scores[block]=scoreSinglePool(query,pools(first+block),isa);
}

/**
 * @brief Score a cache-line-aligned pool slice `[b0, b1)` across up to 8 live ranking rows.
 * @details Loads each 512-byte prepared pool vector once into L1d and evaluates every visible
 * row's exact 4-head native dot/ReLU/sum/scale (`scoreSinglePool`), preserving 0-ULP bit
 * identity vs independent per-row `scorePools` while cutting pool bandwidth up to 8x and
 * exposing full multi-core parallelism for grouped MTP decode (`M = 2..16`) and prefill.
 */
[[gnu::noinline]] void scorePoolsMultiRowSlice(
    const QwenSparseIndexer &p, const PreparedPools &pools, int prefix_tokens,
    int r0, int r1, int b0, int b1, ISALevel isa) noexcept
{
    const std::size_t block_cap = static_cast<std::size_t>(p.block_capacity);
    const int n_rows = r1 - r0;
    const int n_blocks = b1 - b0;
    // Stage scores into an L1d-contiguous local tile (<= 2 KiB) to eliminate 64 KiB
    // set-associative / 4K-aliasing write conflicts when block_capacity is a power of two.
    alignas(64) float local_scores[8][64];
    const int min_row_blocks = (prefix_tokens + r0 + 1) / QwenSparsePool;
    if (b1 <= min_row_blocks && n_rows <= 8 && n_blocks <= 64)
    {
        for (int bi = 0; bi < n_blocks; ++bi)
        {
            const float *pool = pools(b0 + bi);
#if defined(__AVX512F__) || defined(__AVX2__)
            if (bi + 2 < n_blocks)
            {
                const char *pf = reinterpret_cast<const char *>(pools(b0 + bi + 2));
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 128, _MM_HINT_T0);
                _mm_prefetch(pf + 256, _MM_HINT_T0);
                _mm_prefetch(pf + 384, _MM_HINT_T0);
            }
#endif
            for (int ri = 0; ri < n_rows; ++ri)
            {
                const float *q = p.prepared_query + static_cast<std::size_t>(r0 + ri) * 4u * 128u;
                local_scores[ri][bi] = scoreSinglePool(q, pool, isa);
            }
        }
        for (int ri = 0; ri < n_rows; ++ri)
        {
            std::memcpy(
                p.scores + static_cast<std::size_t>(r0 + ri) * block_cap + static_cast<std::size_t>(b0),
                local_scores[ri],
                static_cast<std::size_t>(n_blocks) * sizeof(float));
        }
        return;
    }

    for (int block = b0; block < b1; ++block)
    {
        const float *pool = pools(block);
#if defined(__AVX512F__) || defined(__AVX2__)
        if (block + 2 < b1)
        {
            const char *pf = reinterpret_cast<const char *>(pools(block + 2));
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 384, _MM_HINT_T0);
        }
#endif
        for (int row = r0; row < r1; ++row)
        {
            const int row_blocks = (prefix_tokens + row + 1) / QwenSparsePool;
            if (block >= row_blocks)
                continue;
            const float *q = p.prepared_query + static_cast<std::size_t>(row) * 4u * 128u;
            p.scores[static_cast<std::size_t>(row) * block_cap + static_cast<std::size_t>(block)] =
                scoreSinglePool(q, pool, isa);
        }
    }
}

inline constexpr int kMaxPoolTopShards = 64;

/** @brief Cache-line-isolated per-worker top-512 packed (score, ~id) keys for M=1 OpenMP pool sharding.
 * @details Storing canonical 64-bit total-order keys (bounded_selection::key) eliminates every
 * indirect p.scores[] pointer chase during heap sifts and cross-core merge, keeping each shard
 * strictly 4 KiB L1d-resident with zero cross-core false sharing.
 */
struct alignas(64) PoolTopShard
{
    std::array<std::uint64_t, QwenSparseBlocks> keys{};
    int count = 0;
};

/** @brief Build a worker-local top-512 packed-key frontier over a disjoint [b0, b1) score slice.
 * @details Uses a 2048-entry L1d-resident buffer with threshold filtering and O(n) std::nth_element
 * compaction (CPU DeepSelect), avoiding O(n log 512) heap branch mispredictions.
 */
void selectPoolShard(const float *scores, int b0, int b1, PoolTopShard &shard) noexcept
{
    const int n = b1 - b0;
    if (n <= QwenSparseBlocks)
    {
        for (int i = 0; i < n; ++i)
        {
            const int block = b0 + i;
            shard.keys[static_cast<std::size_t>(i)] = bounded_selection::key(
                detail::floatBits(scores[block]), static_cast<std::uint32_t>(block));
        }
        shard.count = n;
        return;
    }
    constexpr int kBufCap = 4 * QwenSparseBlocks; // 2048 entries = 16 KiB L1d-resident
    std::uint64_t buf[kBufCap];
    int len = 0;
    std::uint64_t threshold = 0;
    for (int block = b0; block < b1; ++block)
    {
        const std::uint64_t k = bounded_selection::key(
            detail::floatBits(scores[block]), static_cast<std::uint32_t>(block));
        if (k > threshold)
        {
            buf[len++] = k;
            if (len == kBufCap)
            {
                std::nth_element(buf, buf + QwenSparseBlocks, buf + kBufCap, std::greater<std::uint64_t>{});
                threshold = *std::min_element(buf, buf + QwenSparseBlocks);
                len = QwenSparseBlocks;
            }
        }
    }
    if (len > QwenSparseBlocks)
    {
        std::nth_element(buf, buf + QwenSparseBlocks, buf + len, std::greater<std::uint64_t>{});
        len = QwenSparseBlocks;
    }
    std::copy_n(buf, len, shard.keys.begin());
    shard.count = len;
}

/** @brief Resolve a transaction-relative raw key without touching future rows.
 * @param p Original tail/current-projection roots and replay.
 * @param token Original logical token; @return Exact original raw128-coordinate row.
 */
const float *rawKey(const QwenSparseIndexer &p, int token)
{
    const int prefix = p.replay->prefix_tokens;
    return token < prefix
        ? p.partial_keys + std::size_t(token - (prefix / 4) * 4) * 128
        : p.raw_keys + std::size_t(token - prefix) * 128;
}

/**
 * @brief Select one actual row, preserving exact total-order selection and tail writes.
 * @param p Original persistent score/replay/output bindings.
 * @param row Original physical row, including inactive rows.
 * @return False only for a malformed explicit bounded-candidate score frontier.
 */
bool selectRow(const QwenSparseIndexer &p, int row)
{
    auto *observation = p.selection_observations ? p.selection_observations + row : nullptr;
    if (observation) *observation = {0, 0, 0, 0};
    if (row >= p.replay->live_rows) { p.selected_count[row] = 0; return true; }
    const int visible = p.replay->prefix_tokens + row + 1;
    const int blocks = visible / QwenSparsePool;
    const int keep = std::min(blocks, QwenSparseBlocks);
    auto *selected = p.selected + std::size_t(row) * QwenSparseSelected;
    // No-ranking replay intentionally owns no score bank. Even forming a
    // nonzero offset from its null root is UB, despite never reading a score.
    const auto *scores = blocks>QwenSparseBlocks ? p.scores+std::size_t(row)*p.block_capacity : nullptr;
    std::array<std::int32_t, QwenSparseBlocks> heap;
    if (blocks <= QwenSparseBlocks)
        for (int block = 0; block < blocks; ++block) heap[block] = block;
    else if (p.pool_selection == QwenSparsePoolSelection::Installed)
    {
        // O(blocks) L1d-resident DeepSelect using canonical 64-bit (score, ~id) keys:
        // provably 0-ULP bit-identical to the min-heap across all finite nonnegative scores.
        PoolTopShard shard{};
        selectPoolShard(scores, 0, blocks, shard);
        for (int i = 0; i < keep; ++i)
            heap[static_cast<std::size_t>(i)] =
                bounded_selection::originalId(shard.keys[static_cast<std::size_t>(i)]);
        std::sort(heap.begin(), heap.begin() + keep);
    }
    else
    {
        bool valid = false;
        switch (p.pool_selection)
        {
        case QwenSparsePoolSelection::Bounded256_512:
            valid = bounded_selection::selectScalar<256, 512>(scores, blocks, heap.data(), observation); break;
        case QwenSparsePoolSelection::Bounded512_512:
            valid = bounded_selection::selectScalar<512, 512>(scores, blocks, heap.data(), observation); break;
        case QwenSparsePoolSelection::Bounded1024_1024:
            valid = bounded_selection::selectScalar<1024, 1024>(scores, blocks, heap.data(), observation); break;
        default: return false;
        }
        if (!valid) return false;
    }
    for (int i = 0; i < keep; ++i)
        for (int member = 0; member < QwenSparsePool; ++member)
            selected[i * QwenSparsePool + member] = heap[i] * QwenSparsePool + member;
    for (int tail = 0; tail < visible % QwenSparsePool; ++tail)
        selected[keep * QwenSparsePool + tail] = blocks * QwenSparsePool + tail;
    p.selected_count[row] = keep * QwenSparsePool + visible % QwenSparsePool;
    return true;
}
/** @brief Fail a stale no-ranking program before any CPU-owned output publication.
 * @param p Original admitted query program and replay.
 * @throws std::invalid_argument If the original no-ranking horizon is exceeded.
 */
void validateQueryProgramReplay(const QwenSparseIndexer &p)
{
    if (p.query_demand == QwenSparseQueryDemand::ProvenNoRanking &&
        static_cast<std::int64_t>(p.replay->prefix_tokens) + p.replay->live_rows > QwenSparseFirstRankingLogicalRow)
        throw std::invalid_argument("QSA ProvenNoRanking replay exceeds admitted query omission boundary");
}

/** @brief Parallel O(log P) binary-tree merge of packed worker shards, then single-thread row-0 publish. */
void mergePoolShardsParallelInTeam(
    const QwenSparseIndexer &p, PoolTopShard *shards, int active_workers, int tid, int visible, int blocks) noexcept
{
    for (int stride = 1; stride < active_workers; stride *= 2)
    {
        if (tid < active_workers && (tid % (2 * stride)) == 0 && tid + stride < active_workers)
        {
            auto &dst = shards[tid];
            const auto &src = shards[tid + stride];
            if (src.count > 0)
            {
                std::uint64_t tmp[2 * QwenSparseBlocks];
                std::copy_n(dst.keys.begin(), dst.count, tmp);
                std::copy_n(src.keys.begin(), src.count, tmp + dst.count);
                int total = dst.count + src.count;
                if (total > QwenSparseBlocks)
                {
                    std::nth_element(tmp, tmp + QwenSparseBlocks, tmp + total, std::greater<std::uint64_t>{});
                    total = QwenSparseBlocks;
                }
                std::copy_n(tmp, total, dst.keys.begin());
                dst.count = total;
            }
        }
#pragma omp barrier
    }
#pragma omp single
    {
        std::array<std::int32_t, QwenSparseBlocks> winners{};
        for (int i = 0; i < QwenSparseBlocks; ++i)
            winners[static_cast<std::size_t>(i)] = bounded_selection::originalId(shards[0].keys[static_cast<std::size_t>(i)]);
        std::sort(winners.begin(), winners.end());
        auto *selected = p.selected;
        for (int i = 0; i < QwenSparseBlocks; ++i)
            for (int member = 0; member < QwenSparsePool; ++member)
                selected[i * QwenSparsePool + member] = winners[static_cast<std::size_t>(i)] * QwenSparsePool + member;
        for (int tail = 0; tail < visible % QwenSparsePool; ++tail)
            selected[QwenSparseBlocks * QwenSparsePool + tail] = blocks * QwenSparsePool + tail;
        p.selected_count[0] = QwenSparseBlocks * QwenSparsePool + visible % QwenSparsePool;
        for (int row = 1; row < p.row_capacity; ++row)
            p.selected_count[row] = 0;
    }
}

void cpuQwenSparseIndexerImpl(const QwenSparseIndexer &p, PoolTopShard *shards, int max_shards,
                              const CPUPagedRows *pages = nullptr)
{
    const PreparedPools pools{p.pooled_keys, pages};
    validateReplayRoot(p.replay);
    validateQwenSparseIndexer(p, pages != nullptr);
    const auto isa = nativeISA();
    validateReplay(*p.replay, p.row_capacity, p.token_capacity);
    validateQueryProgramReplay(p);
    if(p.transaction_prior && p.transaction_prior->row_capacity!=p.row_capacity)
        throw std::invalid_argument("QSA indexer transaction prior row geometry changed");
    const auto replay = *p.replay;
    if (pages && (pages->rowBytes() != 128 * sizeof(float) || pages->firstFresh() != replay.prefix_tokens / 4 ||
                  pages->rows() != (replay.prefix_tokens + replay.live_rows) / 4))
        throw std::invalid_argument("CPU Qwen sparse indexer: the pages do not hold the pools of this step");
    if (p.rotary_source==QwenSparseRotarySource::TablePlanes &&
        static_cast<std::int64_t>(replay.position_origin) + replay.prefix_tokens + replay.live_rows > p.position_capacity)
        throw std::invalid_argument("CPU Qwen sparse indexer: RoPE position capacity exceeded");
    // CPU owns these words. Resolve once before the OpenMP region; no query
    // operand outside this original row/head span is an authored value.
    const bool noRanking = p.query_demand == QwenSparseQueryDemand::ProvenNoRanking;
    const auto queryHeads = noRanking ? ProjectionRowSpan{0,0} :
        p.query_demand==QwenSparseQueryDemand::RankingOnly
            ? qwenSparseIndexerQueryWork(p).repeatEachRow(4).resolveHost()
            : ProjectionRowSpan{0,replay.live_rows*4};
    const int first_block = replay.prefix_tokens / 4;
    const int complete_blocks = (replay.prefix_tokens + replay.live_rows) / 4;
    // Fast single-owner decode path when at most one 4-token pool completes, no
    // ranking pass is required (<= 512 blocks), and row capacity is 1: collapses
    // 3 full team barriers into ONE OMP_SINGLE barrier with identical writes.
    const bool single_owner_fast =
        replay.live_rows <= 1 &&
        p.row_capacity <= 1 &&
        (complete_blocks - first_block) <= 1 &&
        (queryHeads.end - queryHeads.first) <= 4 &&
        (noRanking || complete_blocks <= QwenSparseBlocks);
    if (single_owner_fast)
    {
        auto fast_indexer = [&]()
        {
            for (int block = first_block; block < complete_blocks; ++block)
            {
                const std::array<const float *, 4> raw{
                    rawKey(p, block * 4), rawKey(p, block * 4 + 1),
                    rawKey(p, block * 4 + 2), rawKey(p, block * 4 + 3)};
                preparePool(raw, p.key_norm, replay.position_origin + block * 4, p,
                            pools.fresh(block));
            }
            for (int row_head = queryHeads.first; row_head < queryHeads.end; ++row_head)
            {
                prepare(p.query + std::size_t(row_head) * 128, p.query_norm,
                        replay.position_origin + replay.prefix_tokens + row_head / 4, p,
                        p.prepared_query + std::size_t(row_head) * 128);
            }
            for (int row = 0; row < p.row_capacity; ++row)
            {
                if (!selectRow(p, row))
                    invalidNumeric("indexer bounded selection");
            }
        };
        OMP_SINGLE(fast_indexer);
        return;
    }

    // M=1 long-context pool-sharded path: partitions complete_blocks (>512) across
    // OpenMP workers in 64B cache-line-aligned (16-float) contiguous disjoint ranges.
    // Every worker scores its exact slice with scorePools and builds an L1-hot local
    // top-512 min-heap, followed by deterministic ascending-worker merge (0/0 diff bits).
    if (replay.live_rows == 1 && !noRanking && complete_blocks > QwenSparseBlocks)
    {
        const int visible = replay.prefix_tokens + 1;
        const int blocks = complete_blocks;
        const int num_new_pools = complete_blocks - first_block;
        const int num_q_heads = queryHeads.end - queryHeads.first;
        const int prep_tasks = num_new_pools + num_q_heads;
        auto sharded_m1 = [&]()
        {
#pragma omp for schedule(static) nowait
            for (int task = 0; task < prep_tasks; ++task)
            {
                if (task < num_new_pools)
                {
                    const int block = first_block + task;
                    const std::array<const float *, 4> raw{
                        rawKey(p, block * 4), rawKey(p, block * 4 + 1),
                        rawKey(p, block * 4 + 2), rawKey(p, block * 4 + 3)};
                    preparePool(raw, p.key_norm, replay.position_origin + block * 4, p,
                                pools.fresh(block));
                }
                else
                {
                    const int row_head = queryHeads.first + (task - num_new_pools);
                    prepare(p.query + std::size_t(row_head) * 128, p.query_norm,
                            replay.position_origin + replay.prefix_tokens + row_head / 4, p,
                            p.prepared_query + std::size_t(row_head) * 128);
                }
            }
            ::llaminar2::cpu::retainedTeamBarrier();

            const int team_size = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            const bool use_parallel_heap = (shards != nullptr && p.selection_observations == nullptr);
            const int active_workers = use_parallel_heap ? std::min(team_size, max_shards) : team_size;
            const int lines = (blocks + 15) / 16;
            if (tid < active_workers)
            {
                const int b0 = std::min(blocks, ((tid * lines) / active_workers) * 16);
                const int b1 = std::min(blocks, (((tid + 1) * lines) / active_workers) * 16);
                if (b0 < b1)
                {
                    scorePools(p.prepared_query, pools, p.scores + b0, b0, b1 - b0, isa);
                    if (use_parallel_heap)
                        selectPoolShard(p.scores, b0, b1, shards[tid]);
                }
                else if (use_parallel_heap)
                {
                    shards[tid].count = 0;
                }
            }
            ::llaminar2::cpu::retainedTeamBarrier();
            if (use_parallel_heap)
            {
                mergePoolShardsParallelInTeam(p, shards, active_workers, tid, visible, blocks);
            }
            else
            {
#pragma omp single
                {
                    for (int row = 0; row < p.row_capacity; ++row)
                        if (!selectRow(p, row)) invalidNumeric("indexer bounded selection");
                }
            }
        };
        OMP_WORKSHARE_REGION(sharded_m1);
        return;
    }

    // Find the first live row requiring pool ranking (> 512 complete pools).
    int first_rank_row = replay.live_rows;
    if (!noRanking)
    {
        for (int row = 0; row < replay.live_rows; ++row)
        {
            if ((replay.prefix_tokens + row + 1) / QwenSparsePool > QwenSparseBlocks)
            {
                first_rank_row = row;
                break;
            }
        }
    }
    const int rank_rows = replay.live_rows - first_rank_row;
    const int max_rank_blocks = rank_rows > 0 ? (replay.prefix_tokens + replay.live_rows) / QwenSparsePool : 0;

    // Single OpenMP region covering pool/query prep, shared-pool multi-row scoring (Track K3:
    // loads each 512 B pool vector once across up to 8 live rows in 64B-aligned strips across
    // all workers with 0-ULP bit identity), and O(B) per-row selection.
    const int num_new_pools = std::max(0, complete_blocks - first_block);
    const int num_q_heads = std::max(0, queryHeads.end - queryHeads.first);
    const int prep_tasks = num_new_pools + num_q_heads;
    auto multi_row_indexer = [&]()
    {
#pragma omp for schedule(static) nowait
        for (int task = 0; task < prep_tasks; ++task)
        {
            if (task < num_new_pools)
            {
                const int block = first_block + task;
                const std::array<const float *, 4> raw{
                    rawKey(p, block * 4), rawKey(p, block * 4 + 1),
                    rawKey(p, block * 4 + 2), rawKey(p, block * 4 + 3)};
                preparePool(raw, p.key_norm, replay.position_origin + block * 4, p,
                            pools.fresh(block));
            }
            else
            {
                const int row_head = queryHeads.first + (task - num_new_pools);
                prepare(p.query + std::size_t(row_head) * 128, p.query_norm,
                        replay.position_origin + replay.prefix_tokens + row_head / 4, p,
                        p.prepared_query + std::size_t(row_head) * 128);
            }
        }
        ::llaminar2::cpu::retainedTeamBarrier();

        if (rank_rows > 0)
        {
            constexpr int kRowTile = 8; // 8 rows x 4 heads x 128 floats = 16 KiB L1d-hot query tile
            const int b_chunk = (max_rank_blocks >= 1024) ? 64 : 16; // 64B-aligned disjoint score writes
            const int num_row_tiles = (rank_rows + kRowTile - 1) / kRowTile;
            const int num_block_chunks = (max_rank_blocks + b_chunk - 1) / b_chunk;
            const int total_score_tasks = num_row_tiles * num_block_chunks;
#pragma omp for schedule(static) nowait
            for (int task = 0; task < total_score_tasks; ++task)
            {
                const int rt = task / num_block_chunks;
                const int bc = task % num_block_chunks;
                const int r0 = first_rank_row + rt * kRowTile;
                const int r1 = std::min(replay.live_rows, r0 + kRowTile);
                const int b0 = bc * b_chunk;
                const int b1 = std::min(max_rank_blocks, b0 + b_chunk);
                scorePoolsMultiRowSlice(p, pools, replay.prefix_tokens, r0, r1, b0, b1, isa);
            }
            ::llaminar2::cpu::retainedTeamBarrier();
        }

#pragma omp for schedule(static) nowait
        for (int row = 0; row < p.row_capacity; ++row)
        {
            if (!selectRow(p, row))
                invalidNumeric("indexer bounded selection");
        }
        ::llaminar2::cpu::retainedTeamBarrier();
    };
    OMP_WORKSHARE_REGION(multi_row_indexer);
}
} // namespace

/** @brief Prepare original causal pools/queries and select sorted native cache rows.
 * @param p Existing host-owned replay and admitted projection/pool/selection bindings.
 * @throws std::invalid_argument Before worksharing for unsupported static policy,
 * ISA, replay geometry or a stale no-ranking query program.
 * @details Consumed numeric corruption is fatal inside its owner; it cannot be
 * masked by ReLU or reported through a worker-local flag after release.
 */
void cpuQwenSparseIndexer(const QwenSparseIndexer &p)
{
    if (!::llaminar::v2::inLexicalWorkshare())
    {
        alignas(64) std::array<PoolTopShard, kMaxPoolTopShards> stack_shards{};
        cpuQwenSparseIndexerImpl(p, stack_shards.data(), kMaxPoolTopShards);
    }
    else
    {
        cpuQwenSparseIndexerImpl(p, nullptr, 0);
    }
}

void cpuQwenSparseIndexer(const QwenSparseIndexer &p, const CPUPagedRows &pools)
{
    alignas(64) std::array<PoolTopShard, kMaxPoolTopShards> stack_shards{};
    cpuQwenSparseIndexerImpl(p, stack_shards.data(), kMaxPoolTopShards, &pools);
}

/** @brief Select original CPU score frontiers without changing their arithmetic.
 * @param p Existing score/replay roots and exclusive selected/count/diagnostic outputs.
 * @throws std::invalid_argument Before stores for malformed geometry or consumed scores.
 * @details Only live ranking rows are inspected; inactive/nonranking score poison
 * is not an authored input and must not be scanned after collective completion.
 */
void cpuQwenSparseSelectPools(const QwenSparseIndexer &p)
{
    validateReplayRoot(p.replay);
    validateQwenSparseSelection(p);
    validateReplay(*p.replay, p.row_capacity, p.token_capacity);
    validateQueryProgramReplay(p);
    // No exception may escape OpenMP. Validate only scores actually consumed by
    // a long active row before changing ANY selection/count/diagnostic output.
    for (int row = 0; row < p.replay->live_rows; ++row)
    {
        const int blocks = (p.replay->prefix_tokens + row + 1) / QwenSparsePool;
        if (blocks <= QwenSparseBlocks) continue;
        for (int block = 0; block < blocks; ++block)
            if (!bounded_selection::validScoreBits(detail::floatBits(p.scores[std::size_t(row) * p.block_capacity + block])))
                throw std::invalid_argument("CPU QSA selection requires finite nonnegative live scores");
    }
    if (!::llaminar::v2::inLexicalWorkshare() &&
        p.replay->live_rows == 1 &&
        p.selection_observations == nullptr)
    {
        const int visible = p.replay->prefix_tokens + 1;
        const int blocks = visible / QwenSparsePool;
        if (blocks > QwenSparseBlocks)
        {
            alignas(64) std::array<PoolTopShard, kMaxPoolTopShards> stack_shards{};
            auto sharded_select = [&]()
            {
                const int team_size = omp_get_num_threads();
                const int tid = omp_get_thread_num();
                const int active_workers = std::min(team_size, kMaxPoolTopShards);
                if (active_workers == 1)
                {
                    if (tid == 0)
                        for (int row = 0; row < p.row_capacity; ++row)
                            if (!selectRow(p, row)) invalidNumeric("selected frontier changed after admission");
                    return;
                }
                const int lines = (blocks + 15) / 16;
                if (tid < active_workers)
                {
                    const int b0 = std::min(blocks, ((tid * lines) / active_workers) * 16);
                    const int b1 = std::min(blocks, (((tid + 1) * lines) / active_workers) * 16);
                    if (b0 < b1) selectPoolShard(p.scores, b0, b1, stack_shards[static_cast<std::size_t>(tid)]);
                    else stack_shards[static_cast<std::size_t>(tid)].count = 0;
                }
#pragma omp barrier
                mergePoolShardsParallelInTeam(p, stack_shards.data(), active_workers, tid, visible, blocks);
            };
            OMP_WORKSHARE_REGION(sharded_select);
            return;
        }
    }
    auto selection = [&]()
    {
#pragma omp for schedule(static)
        for(int row=0;row<p.row_capacity;++row)
            if(!selectRow(p,row))invalidNumeric("selected frontier changed after admission");
    };
    OMP_WORKSHARE_REGION(selection);
}

/** @brief Execute the admitted original-cache CPU QSA program with one owner per row/head.
 * @param p Existing arena/cache bindings and original host-owned replay.
 * @throws std::invalid_argument Before worksharing for invalid policy, ISA,
 * replay, selected mappings, byte geometry or publication exclusions.
 */
namespace
{
/** @brief Internal CPU QSA execution accepting an optional shared cooperative logits buffer. */
void cpuQwenSparseAttentionWithInvocation(const cpu_sparse::Invocation &invocation, float *cooperative_logits, int max_fused_groups)
{
    const int live_rows=invocation.liveRows();
    const int query_heads=invocation.queryHeads();
    const int head_start=invocation.queryHeadStart();
    const int gqa=invocation.gqaGroupSize();
    const int threads=std::max(1,omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());

    // Cooperative single-row decode path: decode each KV row ONCE across the entire KV-head group
    // (up to 12 query heads) while fusing up to max_fused_groups KV groups into ONE 3-barrier pass
    // (24/48 softmax tasks and 32/64 V-strip tasks so all cores stay busy in exact original order).
    if(cooperative_logits && live_rows==1 && query_heads>0 && threads>1 &&
       !invocation.isRotated() && invocation.selectedCount(0)>=32)
    {
        using GroupSpan = cpu_sparse::Invocation::CooperativeGroupSpan;
        std::array<GroupSpan,16> groups{};
        int group_count=0;
        for(int h=0;h<query_heads;)
        {
            const int kv_end=std::min(query_heads,(((head_start+h)/gqa)+1)*gqa-head_start);
            if(group_count<static_cast<int>(groups.size()))
                groups[static_cast<std::size_t>(group_count)]={h,kv_end-h};
            ++group_count;
            h=kv_end;
        }
        if(group_count<=static_cast<int>(groups.size()))
        {
            const int batch_cap = std::max(1, std::min(4, max_fused_groups));
            const auto coop_attention=[&]()
            {
                for(int g=0;g<group_count;g+=batch_cap)
                {
                    const int batch=std::min(batch_cap,group_count-g);
                    invocation.executeSingleRowGroupsCooperativeInTeam(0,groups.data()+g,batch,cooperative_logits);
                }
            };
            OMP_WORKSHARE_REGION(coop_attention);
            return;
        }
    }

    // Choose the largest same-KV-head GQA tile (<=12 on AVX-512, <=6 on AVX2/NEON)
    // that still exposes enough independent tasks to fill all OpenMP workers.
    const int max_register_group=(invocation.isa()==ISALevel::AVX512)?12:6;
    int max_group_heads=1;
    if(live_rows>0&&query_heads>1)
    {
        for(int candidate:{12,8,6,4,3,2})
        {
            if(candidate>max_register_group || candidate>gqa)continue;
            // Count groups per row respecting KV-head boundaries (12 Q heads per KV head).
            int groups_per_row=0;
            for(int h=0;h<query_heads;)
            {
                const int kv_end=std::min(query_heads,(((head_start+h)/gqa)+1)*gqa-head_start);
                const int span=kv_end-h;
                groups_per_row+=(span+candidate-1)/candidate;
                h=kv_end;
            }
            if(live_rows*groups_per_row>=threads)
            {
                max_group_heads=candidate;
                break;
            }
        }
    }
    // Build the bounded per-row GQA head spans once (O(query_heads), zero heap
    // allocation for typical <=32 groups, general fallback if >32 groups).
    struct HeadSpan { int begin; int count; };
    std::array<HeadSpan,32> fixed_spans{};
    int span_count=0;
    for(int h=0;h<query_heads;)
    {
        const int kv_end=std::min(query_heads,(((head_start+h)/gqa)+1)*gqa-head_start);
        for(int pos=h;pos<kv_end;pos+=max_group_heads)
        {
            if(span_count<static_cast<int>(fixed_spans.size()))
                fixed_spans[static_cast<size_t>(span_count)]={pos,std::min(max_group_heads,kv_end-pos)};
            ++span_count;
        }
        h=kv_end;
    }
    const bool use_grouped=(max_group_heads>1&&span_count<=static_cast<int>(fixed_spans.size()));
    int row_group_size=1;
#if defined(__AVX512F__) || defined(__AVX2__)
    if(use_grouped && (invocation.isa()==ISALevel::AVX512 || invocation.isa()==ISALevel::AVX2) &&
       !invocation.isRotated() && live_rows>=4)
    {
        // Group consecutive causal/prefill rows (4 for <=8 heads, 2 for 12 heads) to share
        // decoded K rows and T=16 L1d V-tiles across rows while keeping >=2 waves for balance.
        const int max_rgs=(max_group_heads<=8)?4:2;
        if(max_rgs==4 && ((live_rows+3)/4)*span_count>=2*threads)
            row_group_size=4;
        else if(((live_rows+1)/2)*span_count>=threads)
            row_group_size=2;
    }
#endif
    const int num_row_groups=(row_group_size>1)?((live_rows+row_group_size-1)/row_group_size):live_rows;
    const int total_tasks=use_grouped?(num_row_groups*span_count):invocation.rowHeads();
    const auto attention=[&]()
    {
        // Heaviest-first boustrophedon (snake) wave assignment across the active team:
        // pairs heavy tail causal rows with light prefix rows (<1% triangular load skew
        // vs cyclic static(1) tail imbalance) with zero dynamic scheduling atomics and
        // exact bijective ownership over [0, total_tasks).
        const int nt=std::max(1,omp_get_num_threads());
        const int tid=omp_get_thread_num();
        for(int wave=0;wave*nt<total_tasks;++wave)
        {
            const int rem=total_tasks-wave*nt;
            const int idx_in_wave=(wave&1)?(nt-1-tid):tid;
            if(idx_in_wave>=rem)continue;
            const int task=total_tasks-1-(wave*nt+idx_in_wave);
            if(use_grouped)
            {
                const int rg=task/span_count;
                const auto &span=fixed_spans[static_cast<size_t>(task%span_count)];
                if(row_group_size>1)
                {
                    const int r0=rg*row_group_size;
                    const int rcnt=std::min(row_group_size,live_rows-r0);
                    invocation.executeHeadGroupMultiRow(r0,rcnt,span.begin,span.count);
                }
                else
                {
                    invocation.executeHeadGroup(rg,span.begin,span.count);
                }
            }
            else
            {
                invocation.execute(task);
            }
        }
        // Complete the lexical workshare edge (even when total_tasks == 0).
        ::llaminar2::cpu::retainedTeamBarrier();
    };
    // The empty loop still participates in the retained team's completion edge.
    OMP_WORKSHARE_REGION(attention);
}
/** @brief Groups of query heads that one cooperative pass can fuse, and the floats it needs for their logits and weights. */
constexpr int kMaxFusedGroups = 4;
constexpr std::size_t kFusedGroupLogits = 2 * kMaxFusedGroups * 12 * ((static_cast<std::size_t>(QwenSparseSelected) + 15u) & ~std::size_t{15u});

void cpuQwenSparseAttentionImpl(const QwenSparseAttention &p, float *cooperative_logits, int max_fused_groups,
                                const CPUPagedRows *keys = nullptr, const CPUPagedRows *values = nullptr)
{
    const auto invocation = cpu_sparse::Invocation::bind(p, keys, values);
    cpuQwenSparseAttentionWithInvocation(invocation, cooperative_logits, max_fused_groups);
}
} // namespace

void cpuQwenSparseAttention(const QwenSparseAttention &p)
{
    if (!::llaminar::v2::inLexicalWorkshare())
    {
        constexpr std::size_t kPaddedSelected = (static_cast<std::size_t>(QwenSparseSelected) + 15u) & ~std::size_t{15u};
        alignas(64) std::array<float, 2 * 12 * kPaddedSelected> stack_logits;
        cpuQwenSparseAttentionImpl(p, stack_logits.data(), 1);
    }
    else
    {
        cpuQwenSparseAttentionImpl(p, nullptr, 1);
    }
}

void cpuQwenSparseAttention(const QwenSparseAttention &p, const CPUPagedRows &keys, const CPUPagedRows &values)
{
    alignas(64) std::array<float, kFusedGroupLogits> stack_logits;
    cpuQwenSparseAttentionImpl(p, stack_logits.data(), kMaxFusedGroups, &keys, &values);
}

/** @brief Publish the exact original replay/raw-tail snapshot under one retained-team owner.
 * @param p Original CPU replay/tail and distinct admitted snapshot/traffic/counter outputs.
 * @throws std::invalid_argument Before worksharing for invalid original bindings/replay.
 * @details Counter corruption is always fatal, never an exception through a collective.
 */
void cpuQwenSparseSnapshotPrior(const QwenSparsePriorSnapshot& p)
{
    validateReplayRoot(p.replay);
    validateQwenSparsePriorSnapshot(p);
    validateReplay(*p.replay,p.row_capacity,p.token_capacity);
    const int tail_rows=p.replay->live_rows ? p.replay->prefix_tokens%4 : 0;
    const auto snapshot=[&]() {
        p.output->replay=*p.replay;p.output->row_capacity=p.row_capacity;
        std::copy_n(p.accepted_partial,std::size_t(tail_rows)*128,p.output->partial);
        *p.traffic={16u,static_cast<std::uint32_t>(tail_rows*128*sizeof(float))};
        if(p.work_counters.bound() && !addQwenSparseHostCounters(p.work_counters.control,p.work_counters.words,
            {16u,std::uint64_t(tail_rows)*128*sizeof(float),0,0}))
            counterOverflow("original-tail snapshot");
    };
    OMP_SINGLE(snapshot);
}

/** @brief Commit the accepted original raw-tail suffix without changing its canonical frontier.
 * @param p Original replay/tail/candidates, canonical accepted-prefix authority and output.
 * @throws std::invalid_argument Before worksharing for invalid bindings or acceptance.
 * @details All potential overlapping raw sources are retained before the one
 * publication; no-write calls still complete the retained team's lexical edge.
 */
void cpuQwenSparseCommitPartial(const QwenSparsePartialCommit &p)
{
    validateReplayRoot(p.replay);
    validateQwenSparsePartialCommit(p);
    validateReplay(*p.replay,p.acceptance.candidates().rowsPerRequest(),p.transaction_prior ? p.token_capacity : std::numeric_limits<int>::max());
    if(p.transaction_prior && p.transaction_prior->row_capacity!=p.acceptance.candidates().rowsPerRequest())
        throw std::invalid_argument("QSA commit transaction prior row geometry changed");
    const int accepted=p.acceptance.resolveNative(0);
    if (accepted < 0 || accepted > p.replay->live_rows)
        throw std::invalid_argument("CPU Qwen sparse partial commit: acceptance exceeds live rows");
    const bool publish=p.replay->live_rows!=0 && (accepted!=0 || p.transaction_prior);
    auto commit = [&]()
    {
        // A no-write request still retires through the lexical single/barrier.
        if(!publish)return;
        const int total = p.replay->prefix_tokens + accepted;
        const int begin = (total / 4) * 4;
        float pending[4 * 128];
        for (int member = 0; member < total % 4; ++member)
        {
            const int token = begin + member;
            const float *source = token < p.replay->prefix_tokens
                ? p.prior_partial + std::size_t(token - (p.replay->prefix_tokens / 4) * 4) * 128
                : p.raw_keys + std::size_t(token - p.replay->prefix_tokens) * 128;
            std::copy_n(source, 128, pending + member * 128);
        }
        std::copy_n(pending, (total % 4) * 128, p.partial_keys);
        if(p.work_counters.bound() && !addQwenSparseHostCounters(p.work_counters.control,p.work_counters.words,
            {0,0,0,std::uint64_t(total%4)*128*sizeof(float)}))
            counterOverflow("accepted-tail commit");
    };
    OMP_SINGLE(commit);
}
namespace
{
/** @brief Typed CPU implementation of the compute-stage sparse primitive boundary. */
class CPUQwenSparseAttentionKernels final : public IQwenSparseAttentionKernels
{
public:
    /** @copydoc IQwenSparseAttentionKernels::indexer */
    void indexer(const QwenSparseIndexer &p, void *) const override
    {
        cpuQwenSparseIndexerImpl(p, pool_shards_.data(), kMaxPoolTopShards);
    }
    /** @copydoc IQwenSparseAttentionKernels::attention */
    void attention(const QwenSparseAttention &p, void *) const override
    {
        if (::llaminar::v2::inLexicalWorkshare())
        {
            // For M=1 decode (selected_count <= 2051 ints = <= 8 KiB read-only L2-hot),
            // thread-local Invocation::bind avoids a full 28-core OMP_SINGLE barrier (~3.5 us)
            // while executing identical read-only validation in ~0.3 us.
            if (p.replay && p.replay->live_rows == 1)
            {
                const auto invocation = cpu_sparse::Invocation::bind(p);
                cpuQwenSparseAttentionWithInvocation(invocation, cooperative_logits_.data(), 4);
                return;
            }
            // Multi-row prefill/MTP: validate & seal invocation ONCE on a single thread.
            OMP_SINGLE([&]() {
                team_invocation_.emplace(cpu_sparse::Invocation::bind(p));
            });
            cpuQwenSparseAttentionWithInvocation(*team_invocation_, cooperative_logits_.data(), kMaxFusedGroups);
            return;
        }
        cpuQwenSparseAttentionImpl(p, cooperative_logits_.data(), kMaxFusedGroups);
    }
    /** @copydoc IQwenSparseAttentionKernels::prepareReplay */
    void prepareReplay(const QwenSparsePrepareReplay &p,void *) const override { cpuQwenSparsePrepareReplay(p); }
    /** @copydoc IQwenSparseAttentionKernels::snapshotPrior */
    void snapshotPrior(const QwenSparsePriorSnapshot& p,void*) const override { cpuQwenSparseSnapshotPrior(p); }
    /** @copydoc IQwenSparseAttentionKernels::commitPartial */
    void commitPartial(const QwenSparsePartialCommit &p, void *) const override { cpuQwenSparseCommitPartial(p); }
    /** @copydoc IQwenSparseAttentionKernels::retainCandidates */
    void retainCandidates(const QwenSparseCandidateRetention &p,void *) const override
    {
        cpuQwenStateTransfer(qwenSparseCandidateTransfer(p));
    }
private:
    alignas(64) mutable std::array<float, kFusedGroupLogits> cooperative_logits_{};
    alignas(64) mutable std::array<PoolTopShard, kMaxPoolTopShards> pool_shards_{};
    mutable std::optional<cpu_sparse::Invocation> team_invocation_{};
};
}
/** @brief Construct the existing allocation-free-invocation CPU primitive bundle during setup.
 * @return One RAII-owned native bundle; no cache/workspace allocation occurs in its calls.
 */
std::unique_ptr<IQwenSparseAttentionKernels> createCPUQwenSparseAttentionKernels()
{
    return std::make_unique<CPUQwenSparseAttentionKernels>();
}
} // namespace llaminar2::qwen4exp
