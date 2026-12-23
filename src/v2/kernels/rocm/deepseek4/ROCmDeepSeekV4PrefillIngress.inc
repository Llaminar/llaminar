/**
 * @file ROCmDeepSeekV4PrefillIngress.inc
 * @brief Participant-local cooperative DeepSeek-V4 prefill ingress (HIP), with no child kernel submissions.
 *
 * HIP graphs cannot update work-node geometry at replay, so the live prefix
 * is captured as a bounded row-bucket family (see PrefillIngressClass); each
 * bucket grid covers exactly its admitted class extent and the kernels
 * guard the device-owned live prefix against the bucket.
 */
#include "ROCmDeepSeekV4PrefillIngress.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/rocm/gemm/ROCmResidentProjectionWave.cuh"

#include <hip/hip_cooperative_groups.h>
#include <limits>
#include <optional>

namespace llaminar2::deepseek4::rocm
{
namespace
{
    namespace wave = ::llaminar2::rocm::resident_projection;
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>;

    /** @brief Immutable per-launch native arguments; exactly the original operator roles. */
    struct PrefillIngressArgs
    {
        DeviceRowRange rows;
        wave::ResidentProjectionWave<1> mix;
        HCReadArgs read;
        wave::ResidentProjectionWave<7> normalized;
        HeadNormRopeArgs bottleneck;
        HeadNormRopeArgs rawFinish;
        wave::ResidentProjectionWave<2> query;
        HeadNormRopeArgs queryFinish;
        HeadNormRopeArgs indexFinish;
        wave::ResidentDenseK32Bank bank;
        /// A null pool is an absent role. A by-value optional would be copied into private
        /// memory by the kernel, and cooperative admission rejects private memory.
        PrefillCompactStateBinding compressedAttention;
        PrefillCompactStateBinding compressedIndexer;
        unsigned bucketRows = 0u; ///< Admitted class extent, never the live prefix.
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief Every CTA reuses its native scratch only after all previous byte readers have joined. */
    union PrefillIngressScratch
    {
        wave::ResidentProjectionScratch projection;
        rocm_detail::HCReadScratch hc;
        rocm_detail::HeadNormRopeTileScratch head;
    };

    /** @return Largest useful wave in the positive prefix, bounded by exact compiled residency. */
    __device__ __host__ __forceinline__ unsigned prefillIngressGrid(const PrefillIngressArgs &a, unsigned rows, unsigned resident)
    {
        const auto primaryHeads = static_cast<unsigned>(a.queryFinish.heads + a.indexFinish.heads) * rows;
        auto peak = primaryHeads > 2u * rows ? primaryHeads : 2u * rows;
        const auto mix = wave::residentProjectionWavePeak(a.mix, rows);
        const auto normalized = wave::residentProjectionWavePeak(a.normalized, rows);
        const auto query = wave::residentProjectionWavePeak(a.query, rows);
        if (mix > peak) peak = mix;
        if (normalized > peak) peak = normalized;
        if (query > peak) peak = query;
        return peak < resident ? peak : resident;
    }

    /** @brief Publish completed intervals from old carry before any CTA overwrites a surviving slot. */
    __device__ __forceinline__ void commitPrefillCompactState(const PrefillCompactStateBinding &state,
        unsigned rows, cooperative_groups::grid_group grid)
    {
        const auto &a = state.pool;
        if (!a.pool) return; // Static role absence, uniform across the entire grid.
        const auto &g = a.geometry;
        const int start = a.positions[0];
        if (start < 0 || static_cast<unsigned>(start) > 0x7fffffffu - rows)
            rocm_detail::invalidDeviceState();
        const int end = start + static_cast<int>(rows); // exclusive absolute position
        const int first = start / g.ratio, after = end / g.ratio;
        if (after > g.poolRows) rocm_detail::invalidDeviceState();
        for (auto block = first + static_cast<int>(blockIdx.x); block < after; block += static_cast<int>(gridDim.x))
        {
            rocm_detail::publishCompletedCompressorInterval(a, start, block);
            __syncthreads(); // All readers of this CTA's packed-entry scratch complete before it is reused.
        }
        // No carry slot is reused until every completed interval's final old-state read.
        if (after != first) grid.sync();
        const int keep = min(static_cast<int>(rows), g.stateRows());
        const auto width = static_cast<unsigned>(g.projectionWidth());
        for (auto cell = blockIdx.x * blockDim.x + threadIdx.x; cell < static_cast<unsigned>(keep) * width;
             cell += gridDim.x * blockDim.x)
        {
            const unsigned col = cell % width;
            const int pos = end - keep + static_cast<int>(cell / width);
            const auto from = static_cast<std::size_t>(pos - start) * width + col;
            const auto into = static_cast<std::size_t>(pos % g.stateRows()) * width + col;
            state.stateKV[into] = a.kv[from];
            state.stateScore[into] = a.score[from] + a.ape[static_cast<std::size_t>(pos % g.ratio) * width + col];
        }
    }

    /** @brief Original local attention ingress math and exact compact bank publication in one native program. */
    __global__ __launch_bounds__(rocm_detail::kThreads) void prefillAttentionIngressKernel(
        PrefillIngressArgs a, unsigned resident)
    {
        static_assert(wave::kResidentProjectionThreads == rocm_detail::kThreads);
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!rows || rows > a.bucketRows ||
            gridDim.x != prefillIngressGrid(a, a.bucketRows, resident)) rocm_detail::invalidDeviceState();
        __shared__ PrefillIngressScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder(a.tables);
        wave::publishResidentProjectionWave(a.mix, a.bank, rows, scratch.projection, grid, decoder);
        for (auto row = blockIdx.x; row < rows; row += gridDim.x)
        {
            rocm_detail::executeHCReadRow(a.read, static_cast<int>(row), scratch.hc);
            __syncthreads();
        }
        grid.sync();
        wave::publishResidentProjectionWave(a.normalized, a.bank, rows, scratch.projection, grid, decoder);
        for (auto task = blockIdx.x; task < 2u * rows; task += gridDim.x)
        {
            const bool raw = task >= rows;
            rocm_detail::executeHeadNormRopeTile(raw ? a.rawFinish : a.bottleneck,
                static_cast<int>(raw ? task - rows : task), scratch.head);
            __syncthreads();
        }
        grid.sync();
        wave::publishResidentProjectionWave(a.query, a.bank, rows, scratch.projection, grid, decoder);
        const auto primary = rows * static_cast<unsigned>(a.queryFinish.heads);
        for (auto task = blockIdx.x; task < primary + rows * static_cast<unsigned>(a.indexFinish.heads); task += gridDim.x)
        {
            const bool index = task >= primary;
            rocm_detail::executeHeadNormRopeTile(index ? a.indexFinish : a.queryFinish,
                static_cast<int>(index ? task - primary : task), scratch.head);
            __syncthreads();
        }
        // Compressor operands were published by earlier completed projection
        // waves. Head transforms and both compact streams are disjoint.
        commitPrefillCompactState(a.compressedAttention, rows, grid);
        commitPrefillCompactState(a.compressedIndexer, rows, grid);
    }
} // namespace (anonymous)

/** @brief Immutable program plus exact compiled register/residency admission. */
struct PrefillIngressProgram::Impl
{
    PrefillIngressArgs arguments;
    NativeCooperativeKernelAdmission native;
};

PrefillIngressProgram PrefillIngressProgram::prepare(DeviceId device, const PrefillIngressBinding &inv,
    std::uint64_t workspaceGeneration)
{
    const auto rows = static_cast<unsigned>(inv.rows.physicalRows());
    const auto &b = inv.operators;
    const auto extent = inv.rows.captureIdentity();
    const auto same = [&](RowExtent r) { return r.rows == static_cast<int>(rows) && r.liveRows == extent.count; };
    const auto head = [&](const HeadNormRopeArgs &a, const DecodeProjectionOutput &p) {
        return same(a.extent) && a.data == p.output && a.data && a.heads > 0 && a.headDim > 0 &&
            static_cast<std::int64_t>(a.heads) * a.headDim == p.columns && a.rope.ropeDim >= 0 &&
            a.rope.ropeDim <= a.headDim && a.rope.ropeDim % 2 == 0 && (!a.rope.ropeDim || a.positions) &&
            (a.headDim <= kMaxHeadDim || (!a.rope.ropeDim && a.quant == ActivationQuant::None));
    };
    if (!device.is_rocm() || !rows || !extent.count || extent.first_physical_row != 0 || extent.repeats_per_row != 1 ||
        extent.count_capacity != static_cast<int>(rows) || !same(b.read.extent) || b.read.head || !b.read.trunk ||
        !b.read.output || !b.read.post || !b.read.comb || !b.read.gain || !b.read.scale || !b.read.base ||
        b.read.hc <= 0 || b.read.hc > 4 || b.read.hidden <= 0 || b.read.mixes != b.mixes.output ||
        b.mixes.columns != (2 + b.read.hc) * b.read.hc || !head(b.queryBottleneck, b.queryA) ||
        !head(b.queryFinish, b.queryB) || !head(b.rawFinish, b.rawKV) ||
        b.queryBottleneck.heads != 1 || b.rawFinish.heads != 1 ||
        (b.indexer && (!b.compressor || !head(b.indexer->queryFinish, b.indexer->query))))
        throw std::invalid_argument("DeepSeek-V4 prefill ingress requires its original exact eligible prefix and operator roles");
    PrefillIngressArgs a{.rows = inv.rows,
        .mix = {.input = b.read.trunk, .reduction = static_cast<unsigned>(b.read.hc * b.read.hidden)}, .read = b.read,
        .normalized = {.input = b.read.output, .reduction = static_cast<unsigned>(b.read.hidden)},
        .bottleneck = b.queryBottleneck, .rawFinish = b.rawFinish,
        .query = {.input = b.queryA.output, .reduction = static_cast<unsigned>(b.queryA.columns)},
        .queryFinish = b.queryFinish,
        .indexFinish = {.heads = 0}};
    const auto bind = [&](auto &target, const DecodeProjectionOutput &p) {
        wave::bindResidentProjection(target, device, p.weights, p.output, p.columns, rows, b.tables);
    };
    bind(a.mix, b.mixes);
    bind(a.normalized, b.queryA);
    bind(a.normalized, b.rawKV);
    bind(a.query, b.queryB);
    if (b.compressor)
    {
        bind(a.normalized, b.compressor->kv);
        bind(a.normalized, b.compressor->score);
    }
    if (b.indexer)
    {
        bind(a.normalized, b.indexer->compressor.kv);
        bind(a.normalized, b.indexer->compressor.score);
        bind(a.normalized, b.indexer->weights);
        bind(a.query, b.indexer->query);
        a.indexFinish = b.indexer->queryFinish;
    }
    const auto bindState = [&](const std::optional<PrefillCompactStateBinding> &state,
        const DecodeCompressorInputs *original, CompressedStream kind)
    {
        if (!state) return PrefillCompactStateBinding{};
        const auto &p = state->pool;
        const auto &g = p.geometry;
        const bool format = kind == CompressedStream::Indexer
            ? g.ratio == 4 && PackedIndexerKeyFormat{g.headDim}.valid()
            : (g.ratio == 4 || g.ratio == 128) && g.ropeDim == p.rope.ropeDim &&
                PackedKVEntryFormat{g.headDim, g.ropeDim}.valid();
        if (!original || !same(p.extent) || !p.positions || p.positions != b.rawFinish.positions ||
            p.kv != original->kv.output || p.score != original->score.output || !p.ape || !p.gain || !p.pool ||
            !state->stateKV || !state->stateScore || state->stateKV == state->stateScore ||
            p.stateKV != state->stateKV || p.stateScore != state->stateScore || g.stream != kind ||
            g.headDim <= 0 || g.headDim > kMaxHeadDim || g.poolRows <= 0 || !format ||
            g.projectionWidth() != original->kv.columns || g.projectionWidth() != original->score.columns)
            throw std::invalid_argument("DeepSeek-V4 prefill ingress compact state has foreign original operands");
        return *state;
    };
    a.compressedAttention = bindState(inv.compressedAttention, b.compressor ? &*b.compressor : nullptr,
        CompressedStream::Attention);
    a.compressedIndexer = bindState(inv.compressedIndexer, b.indexer ? &b.indexer->compressor : nullptr,
        CompressedStream::Indexer);
    a.tables = b.tables;
    const auto packWidth = std::max({a.mix.packs ? a.mix.reduction : 0u,
        a.normalized.packs ? a.normalized.reduction : 0u, a.query.packs ? a.query.reduction : 0u});
    const auto packElements = static_cast<std::uint64_t>(rows) * packWidth;
    if (packElements > std::numeric_limits<int>::max() || (packElements && (!b.codes.data() || !b.scales.data() ||
        reinterpret_cast<std::uintptr_t>(b.codes.data()) % 16u || b.codes.size() < packElements ||
        b.scales.size() < packElements / 32u)))
        throw std::invalid_argument("DeepSeek-V4 prefill ingress has no admitted K32 arena bank for the active projection waves");
    a.bank = {b.codes.data(), b.scales.data()};
    return PrefillIngressProgram(std::make_shared<const Impl>(Impl{a, Native::prepare(device,
        reinterpret_cast<const void *>(prefillAttentionIngressKernel), rocm_detail::kThreads, 0u, workspaceGeneration)}));
}

void PrefillIngressProgram::record(void *stream, std::uint64_t workspaceGeneration, const PrefillIngressClass &cls) const
{
    const auto native = static_cast<hipStream_t>(stream);
    if (!native || native == hipStreamLegacy || native == hipStreamPerThread || !impl_ ||
        workspaceGeneration != impl_->native.generation() || !cls.rows)
        throw std::invalid_argument("DeepSeek-V4 prefill ingress requires its exact prepared stream, generation and row bucket");
    auto arguments = impl_->arguments;
    arguments.bucketRows = cls.rows;
    auto resident = impl_->native.maximumGrid();
    void *params[]{&arguments, &resident};
    Native::launch(impl_->native, params, prefillIngressGrid(arguments, cls.rows, resident), native, workspaceGeneration);
}
} // namespace llaminar2::deepseek4::rocm
