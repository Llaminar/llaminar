/**
 * @file ROCmDeepSeekV4NativeAttention.inc
 * @brief Device-issued shortlist, sparse attention and surviving raw-window writes (HIP).
 *
 * The HIP program records its exact admitted class: counted prefill rows are
 * frozen at capture, and decode records the non-empty split prefix for its
 * position class. Kernels still read device-owned live counts and visible
 * prefixes (no host readback), and each captured grid covers exactly its
 * admitted class extent; the immutable scheduler ticket selects the retained
 * member at replay, since HIP graphs have no device-updated work nodes.
 */
#include "ROCmDeepSeekV4NativeAttention.h"
#if defined(DSV4_HIP)
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/OrderedVisibleTileWork.h"

#include <algorithm>
#include <array>
#include <limits>

namespace llaminar2::deepseek4::rocm
{
namespace
{
    namespace backend = rocm_detail;
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>;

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

    /** @brief Largest useful score/selection wave across full passes and the possibly shorter final pass. */
    __device__ __forceinline__ unsigned cooperativeShortlistBlocks(const CompetitiveShortlist &s,
        unsigned start, unsigned rows, unsigned resident)
    {
        if (!rows) return 0u;
        const auto cap = static_cast<unsigned>(s.indexer.scoreRows);
        const auto last = (rows - 1u) / cap * cap;
        auto peak = s.work.count(OrderedVisibleTileSpan::atOrAfter(start + last, rows - last,
            s.firstCompetitivePosition));
        if (last)
        {
            const auto prior = s.work.count(OrderedVisibleTileSpan::atOrAfter(start + last - cap, cap,
                s.firstCompetitivePosition));
            if (prior > peak) peak = prior;
        }
        const auto selection = rows < cap ? rows : cap;
        if (selection > peak) peak = selection;
        return peak < resident ? static_cast<unsigned>(peak) : resident;
    }

    /** @brief Original IMMA score tiles and ordered radix shortlists with one reused score window. */
    __global__ __launch_bounds__(backend::kThreads) void competitiveShortlistKernel(
#if defined(DSV4_HIP)
        const CompetitiveShortlist s,
#else
        const __grid_constant__ CompetitiveShortlist s,
#endif
        unsigned resident)
    {
        const auto rows = static_cast<unsigned>(backend::liveRows(s.indexer.extent));
        if (!rows) backend::invalidDeviceState();
        const auto start = checkedStart(s.indexer.positions, rows);
        // HIP retained family: the admitted bucket covers the exact needed class.
        if (!gridDim.x || cooperativeShortlistBlocks(s, start, rows, resident) > gridDim.x) backend::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        const auto cap = static_cast<unsigned>(s.indexer.scoreRows);
        for (unsigned base = 0u; base < rows;)
        {
            const auto count = min(cap, rows - base);
            const auto span = OrderedVisibleTileSpan::atOrAfter(start + base, count, s.firstCompetitivePosition);
            const auto tiles = s.work.count(span);
            // CTA ownership is uniform. Compute these small index proofs once
            // per CTA and retain the exact original score scratch row pitch.
            __shared__ unsigned row, keyTile;
            for (std::uint64_t task = blockIdx.x; task < tiles; task += gridDim.x)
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
            for (auto k = blockIdx.x; k < count; k += gridDim.x)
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
    }

    /** @brief Pack just the suffix that survives in the original raw window, after all readers. */
    __global__ __launch_bounds__(backend::kThreads) void prefillSurvivingRawRowsKernel(
#if defined(DSV4_HIP)
        const RawStoreArgs a
#else
        const __grid_constant__ RawStoreArgs a
#endif
        )
    {
        const auto rows = static_cast<unsigned>(backend::liveRows(a.extent));
        const auto keep = min(rows, static_cast<unsigned>(a.window));
        if (!rows || gridDim.x != keep) backend::invalidDeviceState();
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
    unsigned admittedRows = 0u; ///< Host-frozen count of the captured class (prefill counted rows, decode 1).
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
            identity.count || m != 1 || a.keyChunks != kDeepSeekV4SparseAttentionChunks || !a.partial) ||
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
        .admittedRows = 0u};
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
        p.cooperative.emplace(Native::prepare(device, reinterpret_cast<const void *>(competitiveShortlistKernel),
            backend::kThreads, scratch, generation));
    }
    return NativeAttentionProgram(std::make_shared<const Impl>(std::move(p)));
}

void NativeAttentionProgram::record(void *stream, std::uint64_t generation, const NativeAttentionClass &cls) const
{
    const auto native = static_cast<hipStream_t>(stream);
    if (!impl_ || generation != impl_->generation || !native || native == hipStreamLegacy || native == hipStreamPerThread ||
        !cls.chunks || cls.chunks > kDeepSeekV4SparseAttentionChunks ||
        (!impl_->indexed && cls.scoreBlocks) || (impl_->indexed && !cls.scoreBlocks) ||
        (impl_->phase != NativeAttentionPhase::FixedDecodePosition && !cls.rows))
        throw std::invalid_argument("DeepSeek-V4 prefill attention requires its original stream and storage generation");
    const auto &impl = *impl_;
    auto attention = impl.attention;
    auto raw = impl.raw;
    hipError_t ec = hipSuccess;
    if (impl.phase == NativeAttentionPhase::FixedDecodePosition)
    {
        // One decode row: the split prefix for the admitted chunk class and
        // the surviving raw row. The chunk class is part of the captured graph
        // identity (see the family admission in the stage); no node is edited.
        backend::sparseAttentionChunkedKernel<true><<<dim3(impl.rows.groups, cls.chunks, 1),
            dim3(backend::kThreads), 0u, native>>>(attention);
        ec = hipGetLastError();
        if (ec == hipSuccess)
        {
            backend::sparseAttentionCombineKernel<true><<<dim3(impl.rows.groups, 1, 1), dim3(backend::kThreads),
                0u, native>>>(attention);
            ec = hipGetLastError();
        }
        if (ec == hipSuccess)
        {
            prefillSurvivingRawRowsKernel<<<1u, backend::kThreads, 0u, native>>>(raw);
            ec = hipGetLastError();
        }
        if (ec != hipSuccess)
            throw std::runtime_error(std::string("DeepSeek-V4 decode attention recording: ") + hipGetErrorString(ec));
        return;
    }
    // Counted prefill: grids admit the counted class exactly; cooperative
    // membership is frozen at capture (HIP has no device-updated work nodes).
    const auto rows = impl.phase == NativeAttentionPhase::FixedDecodePosition ? 1u : cls.rows;
    if (!rows) throw std::invalid_argument("DeepSeek-V4 native attention class lacks its row bucket");
    const auto windowBlocks = std::min(rows, static_cast<unsigned>(impl.rows.window));
    if (impl.indexed)
    {
        auto indexed = *impl.indexed;
        auto resident = impl.cooperative->maximumGrid();
        void *args[]{&indexed, &resident};
        { Native::launch(*impl.cooperative, args, cls.scoreBlocks, native, generation); ec = hipSuccess; }
    }
    if (ec == hipSuccess)
    {
        backend::sparseAttentionKernel<true><<<dim3(rows * impl.rows.groups, 1, 1), dim3(backend::kThreads), 0u, native>>>(
            attention);
        ec = hipGetLastError();
    }
    if (ec == hipSuccess && windowBlocks)
    {
        prefillSurvivingRawRowsKernel<<<windowBlocks, backend::kThreads, 0u, native>>>(raw);
        ec = hipGetLastError();
    }
    if (ec != hipSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 prefill attention recording: ") + hipGetErrorString(ec));
}
} // namespace llaminar2::deepseek4::rocm
