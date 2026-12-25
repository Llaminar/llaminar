/**
 * @file ROCmDeepSeekV4NativeAttention.inc
 * @brief Shortlist, sparse attention and surviving raw-window writes of one layer (HIP).
 *
 * Both programs are resident teams, so their groups share whatever work the
 * device-owned live count and position need. Prefill and decode both refresh
 * the shortlist before attention reads it.
 *
 * Attention unpacks every needed key once into an FP32 bank. One wave then owns
 * all heads, one per lane, against 16 keys (scores) or 16 channels (output),
 * with the bank read through the scalar cache. Keys are taken in one fixed
 * order: raw positions, then compressed blocks, both ascending. The arithmetic
 * of a (row, head) depends only on its query and those keys, so a token gets
 * the same bits in decode and in any prefill chunk.
 */
#include "ROCmDeepSeekV4NativeAttention.h"
#include "ROCmDeepSeekV4ResidentTiles.cuh"

#include <algorithm>
#include <array>
#include <limits>

namespace llaminar2::deepseek4::rocm
{
namespace
{
    namespace backend = rocm_detail;
    using Native = ::llaminar2::rocm::ResidentTeamBoundary;

    /** @brief Operands of the attention program after the shortlist. */
    struct ResidentAttentionArgs
    {
        SparseAttentionArgs attention;
        RawStoreArgs raw;
        AttentionLayout layout;
        unsigned poolRows, groupHeads;
        float *bank, *scores, *folds;
        std::uint32_t *lists; ///< Bank row of every key, per token row.
    };

    /** @brief A bounded score window, including rows that need a shortlist but not scores. */
    struct CompetitiveShortlist
    {
        IndexerTopKArgs indexer;
        unsigned firstCompetitivePosition;
        std::int8_t *codes; ///< [rows, heads, headDim] queries as exact integers.
        std::int32_t *basis; ///< [rows, heads, blocks] their binary exponents.
    };

    /** @brief Reject foreign original position/count pairs before any unsigned prefix arithmetic. */
    __device__ __forceinline__ unsigned checkedStart(const std::int32_t *positions, unsigned rows)
    {
        const int start = positions[0];
        if (start < 0 || static_cast<unsigned>(start) > static_cast<unsigned>(INT_MAX) - rows)
            backend::invalidDeviceState();
        return static_cast<unsigned>(start);
    }

    constexpr unsigned kIndexDim = 128u, kIndexBlocks = kIndexDim / kFP4BlockSize; ///< Key shape of the resident score tile.

    /** @return Most groups any position of @p rows rows can use, bounded by residency. */
    unsigned shortlistGrid(const CompetitiveShortlist &s, unsigned rows, unsigned resident)
    {
        const auto pass = std::min(rows, static_cast<unsigned>(s.indexer.scoreRows));
        const auto tiles = s.indexer.poolRows > s.indexer.topK ? tiles::tileCount(static_cast<unsigned>(s.indexer.poolRows), tiles::kLanes) : 0u;
        return static_cast<unsigned>(std::min<std::uint64_t>(resident,
            std::max<std::uint64_t>(pass, (static_cast<std::uint64_t>(pass) * tiles + tiles::kWaves - 1u) / tiles::kWaves)));
    }

    /** @brief Write each FP4 query block as integers on one binary exponent (qat::indexerQueryInteger). */
    __device__ __forceinline__ void publishIndexQueries(const CompetitiveShortlist &s, unsigned rows, tiles::WaveWorker worker)
    {
        const auto heads = static_cast<unsigned>(s.indexer.heads);
        const unsigned lane = threadIdx.x % tiles::kLanes;
        worker.each(rows * heads, 0u, [&](unsigned task) {
            const auto first = static_cast<std::size_t>(task) * kIndexDim;
#pragma unroll
            for (unsigned channel = lane; channel < kIndexDim; channel += tiles::kLanes) // Two blocks per wave and step.
            {
                const float value = s.indexer.query[first + channel];
                int most = qat::indexerExponentClass(value);
#pragma unroll
                for (int stride = static_cast<int>(kFP4BlockSize) / 2; stride > 0; stride /= 2)
                    most = max(most, __shfl_xor_sync(~0ull, most, stride, tiles::kLanes));
                const int basis = qat::indexerQueryBasis(most);
                int integer = 0;
                if (!qat::indexerQueryInteger(value, basis, integer)) backend::invalidDeviceState();
                s.codes[first + channel] = static_cast<std::int8_t>(integer);
                if (channel % kFP4BlockSize == 0u)
                    s.basis[static_cast<std::size_t>(task) * kIndexBlocks + channel / kFP4BlockSize] = basis;
            }
        });
    }

    /**
     * @brief Scores of 64 keys, one per lane, for one token row.
     *
     * A lane holds its unpacked key in registers while all heads pass through
     * the scalar cache. Same operations as qat::indexerDot and
     * qat::indexerAccumulate: exact integer block sums, scaled and added in
     * ascending block order, then rectified heads in ascending order.
     */
    __device__ __forceinline__ void scoreIndexTile(const CompetitiveShortlist &s, unsigned row, unsigned passRow, unsigned firstKey, unsigned visible)
    {
        const auto &a = s.indexer;
        const unsigned key = firstKey + threadIdx.x % tiles::kLanes, held = min(key, visible - 1u);
        const auto *const entry = a.pool + static_cast<std::size_t>(held) * a.format.entryBytes();
        int terms[kIndexBlocks][8];
        float scale[kIndexBlocks];
#pragma unroll
        for (unsigned b = 0u; b < kIndexBlocks; ++b)
        {
            // Bytes hold two neighbouring channels, so one 32-bit word becomes two words of four channels.
            typedef unsigned Packed __attribute__((ext_vector_type(4), aligned(4))); // Records are only word aligned.
            const Packed packed = *reinterpret_cast<const Packed *>(entry + b * (kFP4BlockSize / 2u));
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i)
            {
                const unsigned word = i == 0u ? packed.x : i == 1u ? packed.y : i == 2u ? packed.z : packed.w;
                terms[b][2u * i] = static_cast<int>(backend::e2m1TwiceX4(static_cast<std::uint16_t>(word)));
                terms[b][2u * i + 1u] = static_cast<int>(backend::e2m1TwiceX4(static_cast<std::uint16_t>(word >> 16)));
            }
            scale[b] = qat::exp2i(static_cast<int>(entry[a.format.scaleOffset() + static_cast<int>(b)]) - 127);
        }
        const auto heads = static_cast<unsigned>(a.heads);
        const auto firstHead = static_cast<std::size_t>(row) * heads;
        const auto *const codes = reinterpret_cast<const int *>(tiles::uniform(static_cast<const std::int8_t *>(s.codes)) + firstHead * kIndexDim);
        const auto *const bases = tiles::uniform(static_cast<const std::int32_t *>(s.basis)) + firstHead * kIndexBlocks;
        const auto *const weights = tiles::uniform(a.weights) + firstHead;
        float score = 0.0f;
#pragma unroll 1
        for (unsigned h = 0u; h < heads; ++h)
        {
            const auto basis = tiles::scalarLoad<kIndexBlocks>(bases + h * kIndexBlocks);
            const float weight = tiles::scalarLoad<1u>(weights + h)[0];
            float dot = 0.0f;
#pragma unroll
            for (unsigned b = 0u; b < kIndexBlocks; ++b)
            {
                const auto query = tiles::scalarLoad<8u>(codes + (h * kIndexBlocks + b) * 8u);
                int sum = 0;
#pragma unroll
                for (unsigned i = 0u; i < 8u; ++i) sum = ::llaminar2::rocm_integer_contract::signedDot4(query[i], terms[b][i], sum);
                dot = qat::fmaRn(qat::indexerBlockValue(sum, basis[b]), scale[b], dot);
            }
            score = qat::indexerAccumulate(score, dot, weight, a.weightScale);
        }
        if (key < visible) a.scores[static_cast<std::size_t>(passRow) * a.poolRows + key] = score;
    }

    /** @brief Score tiles and ordered radix shortlists with one reused score window. */
    __global__ __launch_bounds__(backend::kThreads) void competitiveShortlistKernel(
        const CompetitiveShortlist s,
        ::llaminar2::rocm::ResidentTeamState *state)
    {
        const auto rows = static_cast<unsigned>(backend::liveRows(s.indexer.extent));
        if (!rows) backend::invalidDeviceState();
        const auto start = checkedStart(s.indexer.positions, rows);
        __shared__ unsigned roster[2];
        const auto team = ::llaminar2::rocm::ResidentTeam::join(state, roster);
        if (!team.size)
        {
            team.leave();
            return;
        }
        const tiles::WaveWorker worker(team);
        const auto visibleAt = [&](unsigned row) {
            return min((start + row + 1u) / static_cast<unsigned>(s.indexer.ratio), static_cast<unsigned>(s.indexer.poolRows));
        };
        const auto cap = static_cast<unsigned>(s.indexer.scoreRows);
        if (start + rows - 1u >= s.firstCompetitivePosition)
        {
            publishIndexQueries(s, rows, worker);
            team.sync();
        }
#pragma unroll 1
        for (unsigned base = 0u; base < rows;)
        {
            const auto count = min(cap, rows - base);
            const bool scored = start + base + count - 1u >= s.firstCompetitivePosition;
            if (scored)
            {
                // Neighbouring tasks share keys, so all rows meet a key tile while it is cached.
                const auto keyTiles = tiles::tileCount(visibleAt(base + count - 1u), tiles::kLanes);
                worker.each(keyTiles * count, 0u, [&](unsigned task) {
                    const unsigned row = task % count, firstKey = task / count * tiles::kLanes, visible = visibleAt(base + row);
                    if (start + base + row >= s.firstCompetitivePosition && firstKey < visible)
                        scoreIndexTile(s, base + row, row, firstKey, visible);
                });
                team.sync(); // No score has a reader before the whole pass is complete.
            }
            for (auto k = team.rank; k < count; k += team.size)
            {
                backend::publishIndexerShortlistRow(s.indexer, static_cast<int>(base + k), static_cast<int>(k),
                    static_cast<int>(visibleAt(base + k)), true);
                __syncthreads();
            }
            base += count;
            if (base < rows && scored) team.sync(); // Last readers release reusable score storage.
        }
        team.leave();
    }

    /** @brief Key counts of one token row; equal in all lanes. */
    struct RowKeys
    {
        unsigned position, rawFirst, raw, total;

        __device__ __forceinline__ RowKeys(const SparseAttentionArgs &a, unsigned poolRows, unsigned start, unsigned row)
            : position(start + row), rawFirst(position + 1u > static_cast<unsigned>(a.window) ? position + 1u - a.window : 0u),
              raw(position + 1u - rawFirst), total(raw)
        {
            if (a.access == CompressedAccess::None) return;
            const unsigned visible = min((position + 1u) / static_cast<unsigned>(a.ratio), poolRows);
            total += a.access == CompressedAccess::Selected ? min(static_cast<unsigned>(a.topK), visible) : visible;
        }
    };

    /** @brief Unpack the keys of this launch and list the bank rows of every token row. */
    template<bool SingleRow>
    __device__ __forceinline__ void publishKeyBank(const ResidentAttentionArgs &p, unsigned rows, unsigned start, tiles::WaveWorker worker)
    {
        const auto &a = p.attention;
        const auto dim = p.layout.dim, window = p.layout.window, chunk = window, pool = window + p.layout.rows;
        const unsigned lane = threadIdx.x % tiles::kLanes;
        const auto unpack = [&](const std::uint8_t *entry, unsigned row) {
#pragma unroll 1
            for (unsigned d = lane; d < dim; d += tiles::kLanes)
                p.bank[static_cast<std::size_t>(row) * dim + d] = qat::decodeKVChannel(a.format, entry, static_cast<int>(d));
        };
        const std::size_t bytes = a.format.entryBytes();
        const unsigned earlier = min(start, window - 1u);
        worker.each(earlier, 0u, [&](unsigned i) {
            const unsigned slot = (start - 1u - i) % window;
            unpack(a.rawRing + slot * bytes, slot);
        });
        unsigned before = earlier;
        worker.each(rows, before, [&](unsigned row) {
            const auto first = static_cast<std::size_t>(row) * dim;
#pragma unroll 1
            for (unsigned d = lane; d < dim; d += tiles::kLanes) p.bank[(chunk * std::size_t(dim)) + first + d] = a.chunkKV[first + d];
        });
        before += rows;
        const bool selects = a.access == CompressedAccess::Selected;
        if (a.access != CompressedAccess::None)
        {
            const RowKeys last(a, p.poolRows, start, rows - 1u);
            const unsigned visible = min((last.position + 1u) / static_cast<unsigned>(a.ratio), p.poolRows);
            const unsigned needed = SingleRow ? last.total - last.raw : visible;
            worker.each(needed, before, [&](unsigned i) {
                const auto block = SingleRow && selects ? static_cast<unsigned>(a.selected[i]) : i;
                if (block >= visible) backend::invalidDeviceState();
                unpack(a.pool + block * bytes, pool + i);
            });
            before += needed;
        }
        worker.each(rows, before, [&](unsigned row) {
            const RowKeys keys(a, p.poolRows, start, row);
            const auto image = imageSpanExtent(a.tokens, static_cast<int>(rows), static_cast<int>(row), a.imageIds);
            if (image.left || image.right || keys.total > p.layout.keys) backend::invalidDeviceState(); // Text rows only.
            auto *const list = p.lists + static_cast<std::size_t>(row) * p.layout.keys;
#pragma unroll 1
            for (unsigned k = lane; k < p.layout.keys; k += tiles::kLanes)
            {
                const unsigned key = min(k, keys.total - 1u); // The rest of the last tile repeats a real key.
                unsigned entry;
                if (key < keys.raw)
                {
                    const unsigned position = keys.rawFirst + key;
                    entry = position >= start ? chunk + position - start : position % window;
                }
                else
                {
                    const unsigned ordinal = key - keys.raw;
                    entry = pool + (SingleRow || !selects ? ordinal :
                        static_cast<unsigned>(a.selected[static_cast<std::size_t>(row) * a.topK + ordinal]));
                }
                list[k] = entry;
            }
        });
    }

    /** @brief Scores, softmax and output of one pass of token rows. */
    __device__ __forceinline__ void attendPass(const ResidentAttentionArgs &p, unsigned base, unsigned count, unsigned start,
        tiles::WaveWorker worker, ResidentTeam team)
    {
        constexpr unsigned kTile = AttentionLayout::kKeyTile;
        const auto &a = p.attention;
        const auto heads = p.layout.heads, dim = p.layout.dim, capacity = p.layout.keys, tileRows = p.layout.tiles();
        const unsigned headTiles = tiles::tileCount(heads, tiles::kLanes), lane = threadIdx.x % tiles::kLanes;
        const auto foldRows = 2u * tileRows + 1u;
        const auto scoreRow = [&](unsigned row) { return p.scores + static_cast<std::size_t>(row) * capacity * heads; };
        const auto foldRow = [&](unsigned row) { return p.folds + static_cast<std::size_t>(row) * foldRows * heads; };

        // Scores of 16 keys, and their maximum.
        worker.each(count * tileRows * headTiles, 0u, [&](unsigned task) {
            const unsigned row = task / (tileRows * headTiles), tile = task / headTiles % tileRows;
            const unsigned head = task % headTiles * tiles::kLanes + lane;
            const RowKeys keys(a, p.poolRows, start, base + row);
            if (tile * kTile >= keys.total) return;
            const auto listed = tiles::scalarLoad<kTile>(tiles::uniform(static_cast<const std::uint32_t *>(p.lists)) +
                static_cast<std::size_t>(base + row) * capacity + tile * kTile);
            unsigned entry[kTile];
#pragma unroll
            for (unsigned k = 0u; k < kTile; ++k) entry[k] = listed[k] * dim;
            const DenseMatrix query{a.query + static_cast<std::size_t>(base + row) * heads * dim, static_cast<int>(heads),
                static_cast<int>(dim), DenseEncoding::FP32};
            float score[kTile];
            tiles::denseTile<DenseEncoding::FP32, 2u>(query, min(head, heads - 1u), p.bank, entry, score);
            if (head >= heads) return;
            float most = -FLT_MAX;
            auto *const out = scoreRow(row) + (tile * kTile) * heads + head;
#pragma unroll
            for (unsigned k = 0u; k < kTile; ++k)
                if (tile * kTile + k < keys.total)
                {
                    const float logit = score[k] * a.scale;
                    most = fmaxf(most, logit);
                    out[k * heads] = logit;
                }
            foldRow(row)[tile * heads + head] = most;
        });
        team.sync();
        // Probabilities relative to the row maximum, which starts at the sink.
        worker.each(count * tileRows * headTiles, 0u, [&](unsigned task) {
            const unsigned row = task / (tileRows * headTiles), tile = task / headTiles % tileRows;
            const unsigned head = task % headTiles * tiles::kLanes + lane;
            const RowKeys keys(a, p.poolRows, start, base + row);
            if (tile * kTile >= keys.total || head >= heads) return;
            auto *const fold = foldRow(row);
            float most = a.sinks[head];
#pragma unroll 4
            for (unsigned t = 0u; t < tiles::tileCount(keys.total, kTile); ++t) most = fmaxf(most, fold[t * heads + head]);
            float sum = 0.0f;
            auto *const cell = scoreRow(row) + (tile * kTile) * heads + head;
#pragma unroll
            for (unsigned k = 0u; k < kTile; ++k)
                if (tile * kTile + k < keys.total)
                {
                    const float weight = expf(cell[k * heads] - most);
                    sum = __fadd_rn(sum, weight);
                    cell[k * heads] = weight;
                }
            fold[(tileRows + tile) * heads + head] = sum;
            if (!tile) fold[2u * tileRows * heads + head] = most;
        });
        team.sync();
        // Sixteen output channels over all keys, normalized and rotated back.
        const unsigned channelTiles = tiles::tileCount(dim, 16u), nope = dim - static_cast<unsigned>(a.rope.ropeDim);
        worker.each(count * channelTiles * headTiles, 0u, [&](unsigned task) {
            const unsigned row = task / (channelTiles * headTiles), channel = task / headTiles % channelTiles * 16u;
            const unsigned head = min(task % headTiles * tiles::kLanes + lane, heads - 1u);
            const RowKeys keys(a, p.poolRows, start, base + row);
            const auto *const list = tiles::uniform(static_cast<const std::uint32_t *>(p.lists)) + static_cast<std::size_t>(base + row) * capacity;
            const auto *const bank = tiles::uniform(static_cast<const float *>(p.bank)) + channel;
            const auto *const weight = scoreRow(row) + head;
            float out[16];
#pragma unroll
            for (unsigned i = 0u; i < 16u; ++i) out[i] = 0.0f;
            constexpr unsigned kStep = 4u;
            float now[kStep], next[kStep];
            const auto fetch = [&](float (&w)[kStep], unsigned first) {
#pragma unroll
                for (unsigned k = 0u; k < kStep; ++k) w[k] = weight[static_cast<std::size_t>(min(first + k, keys.total - 1u)) * heads];
            };
            fetch(now, 0u);
#pragma unroll 1
            for (unsigned first = 0u; first < keys.total; first += kStep)
            {
                fetch(next, first + kStep);
                const auto entry = tiles::scalarLoad<kStep>(list + first);
                typedef float Channels __attribute__((ext_vector_type(16), aligned(4)));
                Channels key[kStep];
#pragma unroll
                for (unsigned k = 0u; k < kStep; ++k) key[k] = tiles::scalarLoad<16u>(bank + static_cast<std::size_t>(entry[k]) * dim);
#pragma unroll
                for (unsigned k = 0u; k < kStep; ++k)
                {
                    if (first + k >= keys.total) break;
#pragma unroll
                    for (unsigned i = 0u; i < 16u; ++i) out[i] = fmaf(now[k], key[k][i], out[i]);
                }
#pragma unroll
                for (unsigned k = 0u; k < kStep; ++k) now[k] = next[k];
            }
            if (task % headTiles * tiles::kLanes + lane >= heads) return;
            const auto *const fold = foldRow(row) + head;
            float denominator = expf(a.sinks[head] - fold[2u * tileRows * heads]);
#pragma unroll 4
            for (unsigned t = 0u; t < tiles::tileCount(keys.total, kTile); ++t)
                denominator = __fadd_rn(denominator, fold[(tileRows + t) * heads]);
            auto *const published = a.output + ((static_cast<std::size_t>(head / p.groupHeads) * p.layout.rows + base + row) * p.groupHeads +
                head % p.groupHeads) * dim + channel;
#pragma unroll
            for (unsigned i = 0u; i < 16u; i += 2u)
            {
                if (channel + i >= dim) break;
                float x = out[i] / denominator, y = out[i + 1u] / denominator;
                if (channel + i >= nope)
                {
                    const float angle = static_cast<float>(keys.position) * math::ropeFrequency(a.rope, static_cast<int>(channel + i - nope) / 2);
                    const float c = cosf(angle), s = -sinf(angle), x0 = x;
                    x = x0 * c - y * s;
                    y = x0 * s + y * c;
                }
                published[i] = x;
                published[i + 1u] = y;
            }
        });
        team.sync();
    }

    /** @brief Attention of all live rows, then the raw rows that survive in the window. */
    template<bool SingleRow>
    __global__ __launch_bounds__(backend::kThreads) void residentAttentionKernel(ResidentAttentionArgs p, ResidentTeamState *state)
    {
        const int live = backend::liveRows(p.attention.extent);
        if (live <= 0 || (SingleRow && live != 1)) backend::invalidDeviceState();
        const auto rows = static_cast<unsigned>(live);
        __shared__ unsigned roster[2];
        const auto team = ResidentTeam::join(state, roster);
        if (!team.size)
        {
            team.leave();
            return;
        }
        const tiles::WaveWorker worker(team);
        const unsigned start = checkedStart(p.attention.positions, rows);
        publishKeyBank<SingleRow>(p, rows, start, worker);
        team.sync();
        // The bank holds every key now, so the ring may change while the rows are evaluated.
        const auto keep = min(rows, p.layout.window);
        __shared__ backend::RawRingPackScratch scratch;
        for (unsigned i = team.rank; i < keep; i += team.size)
        {
            const auto row = rows - keep + i;
            backend::packRawRingRow(p.raw, static_cast<int>(row), static_cast<int>(start + row), scratch);
            __syncthreads();
        }
#pragma unroll 1
        for (unsigned base = 0u; base < rows; base += AttentionLayout::kPassRows)
            attendPass(p, base, min(AttentionLayout::kPassRows, rows - base), start, worker, team);
        team.leave();
    }
}

/** @brief Cold-bound original operand image, including a real CSA function admission when present. */
struct NativeAttentionProgram::Impl
{
    ResidentAttentionArgs attention;
    NativeCooperativeKernelAdmission program;
    unsigned grid;
    std::optional<CompetitiveShortlist> indexed;
    std::optional<NativeCooperativeKernelAdmission> cooperative;
    std::uint64_t generation;
    ::llaminar2::rocm::ResidentTeamState *team;
};

NativeAttentionProgram NativeAttentionProgram::prepare(DeviceId device, const NativeAttentionBinding &b,
    std::uint64_t generation)
{
    const auto identity = b.rows.captureIdentity();
    const int m = b.rows.physicalRows();
    const auto same = [&](RowExtent e) { return e.rows == m && e.liveRows == identity.count; };
    const auto &a = b.attention;
    const auto &raw = b.raw;
    const bool prefill = b.phase == NativeAttentionPhase::CountedPrefill;
    if (!device.is_rocm() || !generation || identity.count_capacity != m ||
        a.keyChunks != 1 || a.partial || !b.team ||
        (prefill ? !identity.count : b.phase != NativeAttentionPhase::FixedDecodePosition || identity.count || m != 1) ||
        identity.first_physical_row != 0 || identity.repeats_per_row != 1 || !same(a.extent) || !same(raw.extent) ||
        !a.positions || raw.positions != a.positions || !a.query || !a.chunkKV || raw.kv != a.chunkKV || !a.rawRing ||
        raw.ring != a.rawRing || !a.output || !a.sinks || !a.format.valid() || a.format.headDim > kMaxHeadDim ||
        a.format.ropeDim != a.rope.ropeDim || raw.format.headDim != a.format.headDim || raw.format.ropeDim != a.format.ropeDim ||
        a.window <= 0 || raw.window != a.window || a.heads <= 0 ||
        a.format.headDim % 16 != 0 || b.outputGroupHeads <= 0 || a.heads % b.outputGroupHeads != 0 || (a.access != CompressedAccess::None && (!a.pool || a.ratio <= 0 || b.poolRows <= 0)) ||
        (a.access == CompressedAccess::Selected) != b.indexer.has_value())
        throw std::invalid_argument("DeepSeek-V4 native attention requires the original row, window and compact-state roles");
    const auto layout = AttentionLayout::of(!prefill, m, a.heads, a.format.headDim, a.window, a.access, b.poolRows, a.topK);
    if (!b.bank.data() || b.bank.size() < layout.bankCells() || !b.lists.data() || b.lists.size() < layout.listCells() ||
        !b.scores.data() || b.scores.size() < layout.scoreCells() || !b.folds.data() || b.folds.size() < layout.foldCells() ||
        layout.bankCells() > UINT_MAX || layout.scoreCells() / tiles::kLanes > INT_MAX)
        throw std::invalid_argument("DeepSeek-V4 native attention scratch is too small");
    const auto native = Native::prepare(device, prefill ? reinterpret_cast<const void *>(residentAttentionKernel<false>)
        : reinterpret_cast<const void *>(residentAttentionKernel<true>), backend::kThreads, generation);
    // Largest phase in waves: score tiles, output channels or unpacked keys.
    const auto headTiles = tiles::tileCount(layout.heads, tiles::kLanes);
    const auto waves = std::max({layout.pass() * std::max(layout.tiles(), layout.dim / 16u) * headTiles, layout.window + layout.compressed});
    Impl p{.attention = {a, raw, layout, static_cast<unsigned>(b.poolRows), static_cast<unsigned>(b.outputGroupHeads), b.bank.data(), b.scores.data(), b.folds.data(), b.lists.data()},
        .program = native, .grid = std::min(tiles::tileCount(waves, tiles::kWaves), native.maximumGrid()),
        .indexed = {}, .cooperative = {}, .generation = generation, .team = b.team};
    if (b.indexer)
    {
        const auto &i = *b.indexer;
        if (!same(i.extent) || i.positions != a.positions || !i.query || !i.weights || !i.pool || !i.scores ||
            !i.selected || i.selected != a.selected || i.topK <= 0 || i.topK != a.topK || i.ratio != 4 || i.ratio != a.ratio ||
            i.poolRows <= 0 || i.scoreRows <= 0 || !i.format.valid() || i.heads <= 0)
            throw std::invalid_argument("DeepSeek-V4 native CSA requires the original bounded score window and shortlist view");
        const auto cells = static_cast<std::size_t>(m) * i.heads * (kIndexDim + kIndexBlocks * sizeof(std::int32_t));
        if (i.format.headDim != static_cast<int>(kIndexDim) || i.format.fp8() || i.format.entryBytes() % 4 != 0 ||
            !b.indexQueries.data() || b.indexQueries.size() < cells || reinterpret_cast<std::uintptr_t>(b.indexQueries.data()) % 4u != 0u)
            throw std::invalid_argument("DeepSeek-V4 resident shortlist needs 128-channel FP4 keys and room for its integer queries");
        const auto first = (static_cast<std::uint64_t>(i.topK) + 1u) * i.ratio - 1u;
        const auto threshold = i.poolRows <= i.topK || first >= INT_MAX ? INT_MAX : static_cast<unsigned>(first);
        p.indexed = CompetitiveShortlist{i, threshold, b.indexQueries.data(),
            reinterpret_cast<std::int32_t *>(b.indexQueries.data() + static_cast<std::size_t>(m) * i.heads * kIndexDim)};
        p.cooperative.emplace(Native::prepare(device, reinterpret_cast<const void *>(competitiveShortlistKernel),
            backend::kThreads, generation));
    }
    return NativeAttentionProgram(std::make_shared<const Impl>(std::move(p)));
}

void NativeAttentionProgram::record(void *stream, std::uint64_t generation) const
{
    const auto native = static_cast<hipStream_t>(stream);
    if (!impl_ || generation != impl_->generation || !native || native == hipStreamLegacy || native == hipStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 native attention requires its original stream and storage generation");
    const auto &impl = *impl_;
    auto *team = impl.team;
    if (impl.indexed)
    {
        auto indexed = *impl.indexed;
        void *args[]{&indexed, &team};
        Native::launch(*impl.cooperative, args, shortlistGrid(indexed, impl.attention.layout.rows, impl.cooperative->maximumGrid()), native, generation);
    }
    auto attention = impl.attention;
    void *args[]{&attention, &team};
    Native::launch(impl.program, args, impl.grid, native, generation);
}
} // namespace llaminar2::deepseek4::rocm
