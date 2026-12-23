/**
 * @file ROCmDeepSeekV4NativeAttention.inc
 * @brief Shortlist, sparse attention and surviving raw-window writes of one layer (HIP).
 *
 * HIP graphs cannot resize a node at replay. Prefill grids therefore cover the
 * retained row bucket, and groups beyond the device-owned live count return at
 * once. The shortlist is a resident team, so its groups share whatever score
 * tiles the current position needs. Prefill and decode both refresh the
 * shortlist before attention reads it.
 */
#include "ROCmDeepSeekV4NativeAttention.h"
#include "kernels/rocm/ROCmResidentTeam.cuh"
#include "kernels/common/OrderedVisibleTileWork.h"

#include <algorithm>
#include <array>
#include <limits>

namespace llaminar2::deepseek4::rocm
{
namespace
{
    namespace backend = rocm_detail;
    using Native = ::llaminar2::rocm::ResidentTeamBoundary;

    /** @brief Exact original positive-count domain; positions are a chunk-owned contiguous publication. */
    struct AttentionRows
    {
        DeviceRowRange rows;
        const std::int32_t *positions;
        unsigned groups, window;
    };

    /** @brief A bounded score window, including rows that need a shortlist but not scores. */
    struct CompetitiveShortlist
    {
        IndexerTopKArgs indexer;
        OrderedVisibleTileWork work;
        unsigned firstCompetitivePosition;
    };

    /** @brief Reject foreign original position/count pairs before any unsigned prefix arithmetic. */
    __device__ __forceinline__ unsigned checkedStart(const std::int32_t *positions, unsigned rows)
    {
        const int start = positions[0];
        if (start < 0 || static_cast<unsigned>(start) > static_cast<unsigned>(INT_MAX) - rows)
            backend::invalidDeviceState();
        return static_cast<unsigned>(start);
    }

    /** @return Most groups any position of @p rows rows can use, bounded by residency. */
    unsigned shortlistGrid(const CompetitiveShortlist &s, unsigned rows, unsigned resident)
    {
        const auto pass = std::min(rows, static_cast<unsigned>(s.indexer.scoreRows));
        return static_cast<unsigned>(std::min<std::uint64_t>(resident,
            static_cast<std::uint64_t>(pass) * std::max(1u, s.work.cap)));
    }

    /** @brief Original IMMA score tiles and ordered radix shortlists with one reused score window. */
    __global__ __launch_bounds__(backend::kThreads) void competitiveShortlistKernel(
        const CompetitiveShortlist s,
        ::llaminar2::rocm::ResidentTeamState *state)
    {
        const auto rows = static_cast<unsigned>(backend::liveRows(s.indexer.extent));
        if (!rows) backend::invalidDeviceState();
        const auto start = checkedStart(s.indexer.positions, rows);
        __shared__ unsigned roster[2];
        const auto grid = ::llaminar2::rocm::ResidentTeam::join(state, roster);
        if (!grid.size)
        {
            grid.leave();
            return;
        }
        const auto cap = static_cast<unsigned>(s.indexer.scoreRows);
        for (unsigned base = 0u; base < rows;)
        {
            const auto count = min(cap, rows - base);
            const auto span = OrderedVisibleTileSpan::atOrAfter(start + base, count, s.firstCompetitivePosition);
            const auto tiles = s.work.count(span);
            // CTA ownership is uniform. Compute these small index proofs once
            // per CTA and retain the exact original score scratch row pitch.
            __shared__ unsigned row, keyTile;
            for (std::uint64_t task = grid.rank; task < tiles; task += grid.size)
            {
                if (threadIdx.x == 0u && !s.work.locate(span, task, row, keyTile)) backend::invalidDeviceState();
                __syncthreads();
                const auto visible = min((start + base + row + 1u) / s.work.interval,
                    static_cast<unsigned>(s.indexer.poolRows));
                const auto stride = deepSeekV4IndexerScoreGridX(static_cast<int>(visible)) * backend::kThreads;
                backend::scoreVisibleIndexerTile(s.indexer, static_cast<int>(base + row), static_cast<int>(row),
                    static_cast<int>(visible), static_cast<int>(keyTile * backend::kThreads), static_cast<int>(stride));
                __syncthreads();
            }
            // No score has a reader before the whole pass is complete. An
            // all-fit pass needs neither score writes nor this dependency.
            if (tiles) grid.sync();
            for (auto k = grid.rank; k < count; k += grid.size)
            {
                const auto visible = min((start + base + k + 1u) / s.work.interval,
                    static_cast<unsigned>(s.indexer.poolRows));
                backend::publishIndexerShortlistRow(s.indexer, static_cast<int>(base + k), static_cast<int>(k),
                    static_cast<int>(visible), true);
                __syncthreads();
            }
            base += count;
            if (base < rows && tiles) grid.sync(); // Last readers release reusable score storage.
        }
        grid.leave();
    }

    /** @brief Pack just the suffix that survives in the original raw window, after all readers. */
    __global__ __launch_bounds__(backend::kThreads) void prefillSurvivingRawRowsKernel(
        const RawStoreArgs a)
    {
        const auto rows = static_cast<unsigned>(backend::liveRows(a.extent));
        const auto keep = min(rows, static_cast<unsigned>(a.window));
        if (!rows) backend::invalidDeviceState();
        if (blockIdx.x >= keep) return; // The retained bucket is wider than this live chunk.
        const auto r = rows - keep + blockIdx.x;
        backend::packRawRingRow(a, static_cast<int>(r), static_cast<int>(checkedStart(a.positions, rows) + r));
    }
}

/** @brief Cold-bound original operand image, including a real CSA function admission when present. */
struct NativeAttentionProgram::Impl
{
    AttentionRows rows;
    SparseAttentionArgs attention;
    RawStoreArgs raw;
    std::optional<CompetitiveShortlist> indexed;
    std::optional<NativeCooperativeKernelAdmission> cooperative;
    std::uint64_t generation;
    NativeAttentionPhase phase;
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
        (prefill ? !identity.count || a.keyChunks != 1 || a.partial : b.phase != NativeAttentionPhase::FixedDecodePosition ||
            identity.count || m != 1 || (a.partial ? a.keyChunks != kDeepSeekV4SparseAttentionChunks : a.keyChunks != 1)) ||
        identity.first_physical_row != 0 || identity.repeats_per_row != 1 || !same(a.extent) || !same(raw.extent) ||
        !a.positions || raw.positions != a.positions || !a.query || !a.chunkKV || raw.kv != a.chunkKV || !a.rawRing ||
        raw.ring != a.rawRing || !a.output || !a.sinks || !a.format.valid() || a.format.headDim > kMaxHeadDim ||
        a.format.ropeDim != a.rope.ropeDim || raw.format.headDim != a.format.headDim || raw.format.ropeDim != a.format.ropeDim ||
        a.window <= 0 || raw.window != a.window || a.heads <= 0 ||
        (a.access != CompressedAccess::None && (!a.pool || a.ratio <= 0)) ||
        (a.access == CompressedAccess::Selected) != b.indexer.has_value())
        throw std::invalid_argument("DeepSeek-V4 native attention requires the original row, window and compact-state roles");
    // Both sparse epilogues store channel pairs directly into the original
    // output view. The shape keeps every head stride aligned; the base
    // address must carry the same float2 alignment even for a tensor view.
    if (reinterpret_cast<std::uintptr_t>(a.output) % alignof(float2) != 0u)
        throw std::invalid_argument("DeepSeek-V4 native attention output requires an aligned FP32 channel pair");
    const auto groups = 1u + static_cast<unsigned>(a.heads - 1) / backend::kAttentionHeadTile;
    if (static_cast<std::uint64_t>(m) * groups > INT_MAX)
        throw std::invalid_argument("DeepSeek-V4 prefill attention exceeds native CTA extent");
    Impl p{.rows = {b.rows, a.positions, groups, static_cast<unsigned>(a.window)}, .attention = a,
        .raw = raw, .generation = generation, .phase = b.phase,
        .team = b.team};
    if (b.indexer)
    {
        const auto &i = *b.indexer;
        if (!same(i.extent) || i.positions != a.positions || !i.query || !i.weights || !i.pool || !i.scores ||
            !i.selected || i.selected != a.selected || i.topK <= 0 || i.topK != a.topK || i.ratio != 4 || i.ratio != a.ratio ||
            i.poolRows <= 0 || i.scoreRows <= 0 || !i.format.valid() || i.heads <= 0)
            throw std::invalid_argument("DeepSeek-V4 native CSA requires the original bounded score window and shortlist view");
        const auto scratch = backend::indexerScoreSharedBytes(i.heads, i.format.headDim);
        if (scratch + sizeof(float) * backend::kIndexerHeadTile * backend::kIndexerDotStride > 48u * 1024u)
            throw std::invalid_argument("DeepSeek-V4 native CSA score scratch exceeds the admitted CTA layout");
        const auto first = (static_cast<std::uint64_t>(i.topK) + 1u) * i.ratio - 1u;
        const auto threshold = i.poolRows <= i.topK || first >= INT_MAX ? INT_MAX : static_cast<unsigned>(first);
        p.indexed = CompetitiveShortlist{i, {static_cast<unsigned>(i.ratio), backend::kThreads,
            static_cast<unsigned>(deepSeekV4IndexerScoreGridX(i.poolRows))}, threshold};
        if (!b.team) throw std::invalid_argument("DeepSeek-V4 native CSA has no team state");
        p.cooperative.emplace(Native::prepare(device, reinterpret_cast<const void *>(competitiveShortlistKernel),
            backend::kThreads, generation, NativeCoResidencyReservation::none(), scratch));
    }
    return NativeAttentionProgram(std::make_shared<const Impl>(std::move(p)));
}

void NativeAttentionProgram::record(void *stream, std::uint64_t generation) const
{
    const auto native = static_cast<hipStream_t>(stream);
    if (!impl_ || generation != impl_->generation || !native || native == hipStreamLegacy || native == hipStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 native attention requires its original stream and storage generation");
    const auto &impl = *impl_;
    const auto checked = [](const char *role) {
        if (const auto status = hipGetLastError(); status != hipSuccess)
            throw std::runtime_error(std::string("DeepSeek-V4 native attention ") + role + ": " + hipGetErrorString(status));
    };
    const auto rows = static_cast<unsigned>(impl.rows.rows.physicalRows());
    const auto rowGroups = rows * impl.rows.groups;
    if (impl.indexed)
    {
        auto indexed = *impl.indexed;
        auto *team = impl.team;
        void *args[]{&indexed, &team};
        Native::launch(*impl.cooperative, args, shortlistGrid(indexed, rows, impl.cooperative->maximumGrid()), native, generation);
    }
    if (impl.attention.partial)
    {
        backend::sparseAttentionChunkedKernel<false><<<rowGroups * kDeepSeekV4SparseAttentionChunks, backend::kThreads, 0u,
            native>>>(impl.attention);
        checked("split decode");
        backend::sparseAttentionCombineKernel<false><<<rowGroups, backend::kThreads, 0u, native>>>(impl.attention);
        checked("decode merge");
    }
    else
    {
        backend::sparseAttentionKernel<false><<<rowGroups, backend::kThreads, 0u, native>>>(impl.attention);
        checked("rows");
    }
    // The window is overwritten only after every reader of its previous rows.
    prefillSurvivingRawRowsKernel<<<std::min(rows, impl.rows.window), backend::kThreads, 0u, native>>>(impl.raw);
    checked("raw window");
}
} // namespace llaminar2::deepseek4::rocm
