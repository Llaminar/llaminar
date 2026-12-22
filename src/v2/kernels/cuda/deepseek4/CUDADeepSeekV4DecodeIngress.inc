/**
 * @file CUDADeepSeekV4DecodeIngress.inc
 * @brief Exact participant-local cooperative DeepSeek-V4 fixed-row ingress.
 *
 * The phase order matches the original dependency graph: HC mixes precede
 * the original HC/RMS read, normalized rows feed the independent projections,
 * and only completed query bottleneck rows feed query B and CSA query. The
 * compact pools and carries are committed before query publication. Joined
 * TP then consumes those operands in the same grid; standalone ingress ends
 * at query publication.
 */
#include "CUDADeepSeekV4DecodeIngress.h"
#include "CUDADeepSeekV4IngressFFN.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "CUDADeepSeekV4BottleneckLookahead.cuh"
#include "CUDADeepSeekV4NormalizedWave.cuh"
#include "CUDADeepSeekV4DecodeSeam.cuh"
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.cuh"

#include <cooperative_groups.h>
#include <algorithm>
#include <limits>

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace ingress_projection = ::llaminar2::cuda::retained_projection;
    using IngressBoundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;

    /** @brief Disjoint output tiling of the projections sharing a single original activation row. */
    template<unsigned Capacity> struct IngressProjectionWave
    {
        ingress_projection::DecodeProjection projections[Capacity]{};
        const float *input = nullptr;
        unsigned count = 0;
        unsigned tiles = 0;
        unsigned packedBlocks = 0;
    };

    /** @brief Fixed architectural roles, not a limit on layer, expert or participant counts. */
    struct DecodeIngressArgs
    {
        IngressProjectionWave<1> mix;
        HCReadArgs read;
        IngressProjectionWave<7> normalized;
        HeadNormRopeArgs queryBottleneck;
        HeadNormRopeArgs rawFinish;
        IngressProjectionWave<2> bottleneck;
        HeadNormRopeArgs queryFinish;
        HeadNormRopeArgs indexFinish;
        std::int8_t *codes = nullptr;
        float *scales = nullptr;
        IngressFFN priorFFN;
        IngressCompactStateBinding compressedAttention, compressedIndexer;
        hca_seam::QueryBPrefixLoan hcaSeam;
    };

    /** @brief Same CTA tile region re-used only across exact completion edges. */
    union IngressScratch
    {
        ingress_projection::DecodeProjectionScratch projection;
        cuda_detail::HCReadScratch hc;
        cuda_detail::HeadNormRopeTileScratch head;
        cuda_detail::CompressorIntervalScratch compressor;
        float seamTile[hca_seam::kTileWords];
    };

    /**
     * @brief Execute precisely the native K32 and column work for one shared input row.
     * @param wave Complete original projections sharing the same exact input.
     * @param args Existing original K32 workspace addresses for this graph.
     * @param scratch CTA-local projection tile backing.
     * @param grid Resident CUDA grid that owns all tasks of this wave.
     */
    enum class IngressProjectionSchedule { Original, NormalizedDecode, TerminalPartial };

    template<bool GeneralNative, IngressProjectionSchedule Schedule = IngressProjectionSchedule::Original,
             unsigned Capacity>
    __device__ __forceinline__ void runIngressProjectionWave(const IngressProjectionWave<Capacity> &wave,
        const auto &args, ingress_projection::DecodeProjectionScratch &scratch,
        cooperative_groups::grid_group grid)
    {
        const unsigned lane = threadIdx.x & 31u;
        constexpr unsigned warps = cuda_detail::kThreads / 32u;
        if (wave.packedBlocks)
        {
            for (auto k = blockIdx.x * warps + (threadIdx.x >> 5); k < wave.packedBlocks; k += gridDim.x * warps)
                ingress_projection::quantizeDenseK32Warp(wave.input[k * 32u + lane],
                    args.codes + k * 32u, args.scales + k, lane);
            grid.sync();
        }
        for (auto tile = blockIdx.x; tile < wave.tiles; tile += gridDim.x)
        {
            unsigned remaining = tile, projection = 0;
            while (projection < wave.count && remaining >= wave.projections[projection].tiles)
                remaining -= wave.projections[projection++].tiles;
            if (projection >= wave.count) cuda_detail::invalidDeviceState();
            const auto &operand = wave.projections[projection];
            if constexpr (Schedule == IngressProjectionSchedule::NormalizedDecode)
            {
                if (operand.kind == ingress_projection::DecodeKind::BF16 && operand.reduction == 4096)
                {
                    normalized_wave::publishBF16K4096(operand, wave.input, remaining, scratch.floating);
                    continue;
                }
            }
            ingress_projection::publishDecodeTile<GeneralNative>(operand, wave.input,
                args.codes, args.scales, remaining, scratch);
        }
        // A terminal partial has no reader in this grid. The graph's original
        // collective edge is already ordered after completion of every CTA.
        if constexpr (Schedule != IngressProjectionSchedule::TerminalPartial) grid.sync();
    }

    /**
     * @brief Register-allocation target for the selected ingress specialization.
     * @tparam GeneralNative Whether preparation selected the mixed-format program.
     * @details Only SM80 spills with the inline route collective at the
     * three-CTA target. Keep the higher ordinary targets on SM86 and Ada+.
     * Loaded-function occupancy, not this compiler target, sizes the grid.
     */
    template<bool GeneralNative>
    inline constexpr int kIngressTargetCTAs = GeneralNative ? 2 :
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
        2;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ > 800 && __CUDA_ARCH__ < 890
        3;
#else
        4;
#endif

    /** @brief Publish the original fixed-row projections. A following in-grid
     * sparse reader must join the last head writes before borrowing scratch. */
    template<bool GeneralNative>
    __device__ __forceinline__ void executeDecodeIngress(const DecodeIngressArgs &args, IngressScratch &scratch,
        cooperative_groups::grid_group grid, bool lookahead)
    {
        if (args.priorFFN.write.output)
        {
            visitDecodeFFNColumns(args.priorFFN, args.priorFFN.write.hidden, [&](unsigned col, float value) {
                cuda_detail::publishHCColumn(args.priorFFN.write, 0u, static_cast<int>(col), value);
            });
            grid.sync();
            retireDecodeFFNSum(args.priorFFN, args.priorFFN.write.hidden);
        }
        runIngressProjectionWave<GeneralNative>(args.mix, args, scratch.projection, grid);
        if (blockIdx.x == 0u)
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(args.read, 0, scratch.hc);
        grid.sync();
        runIngressProjectionWave<GeneralNative, IngressProjectionSchedule::NormalizedDecode>(
            args.normalized, args, scratch.projection, grid);

        // Each compact bank owns one CTA reading the joined projection and its
        // own old carry. The head transforms use disjoint operands in the same
        // wave, so attention observes both commitments at the original exit.
        const auto &attention = args.compressedAttention;
        const int position = args.hcaSeam.bound() ? *attention.pool.positions : 0;
        if (args.hcaSeam.bound() && position >= 127 && (position & 127) == 127)
        {
            const int block = position / 128;
            if (block >= attention.pool.geometry.poolRows) cuda_detail::invalidDeviceState();
            for (auto job = blockIdx.x; job < 2u; job += gridDim.x)
            {
                cuda_detail::executeHeadNormRopeTile(job == 0u ? args.queryBottleneck : args.rawFinish,
                    0, scratch.head);
                __syncthreads();
            }
            // Rotate the seam tiles past the two norm owners so the normal
            // projection publication does not delay a fold when there is room.
            const unsigned offset = min(2u, gridDim.x);
            const unsigned first = (blockIdx.x + gridDim.x - offset) % gridDim.x;
            const auto tiles = (args.hcaSeam.channels() + hca_seam::kTileChannels - 1u) / hca_seam::kTileChannels;
            auto *const folded = args.hcaSeam.folded();
            for (auto tile = first; tile < tiles; tile += gridDim.x)
                hca_seam::foldTile(attention.pool, position, tile, scratch.seamTile, folded);
            grid.sync(); // the completion frontier; every old carry reader has retired
            if (blockIdx.x == 0u)
            {
                auto &bank = scratch.compressor;
                float sq = 0.0f;
                for (auto c = threadIdx.x; c < args.hcaSeam.channels(); c += blockDim.x)
                {
                    const float value = folded[c];
                    bank.vec[c] = value;
                    sq = fmaf(value, value, sq);
                }
                cuda_detail::finishCompletedCompressorInterval(attention.pool, block, sq, bank);
                __syncthreads();
                cuda_detail::writeCompressorCurrentCarry(attention.pool, attention.stateKV, attention.stateScore, position);
            }
        }
        else
        {
            const unsigned jobs = 2u + unsigned(args.compressedAttention.pool.pool != nullptr) +
                unsigned(args.compressedIndexer.pool.pool != nullptr);
            for (auto task = blockIdx.x; task < jobs; task += gridDim.x)
            {
                if (task < 2u)
                    cuda_detail::executeHeadNormRopeTile(task == 0u ? args.queryBottleneck : args.rawFinish, 0, scratch.head);
                else
                {
                    const auto &state = task == 2u ? args.compressedAttention : args.compressedIndexer;
                    cuda_detail::commitCompressorSingleRow(state.pool, state.stateKV, state.stateScore, scratch.compressor);
                }
                __syncthreads();
            }
        }
        grid.sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        if (lookahead)
            bottleneck_lookahead::runBottleneckLookahead(args.bottleneck, scratch.projection.floating, grid);
        else
#endif
            runIngressProjectionWave<GeneralNative>(args.bottleneck, args, scratch.projection, grid);

        const auto primaryHeads = static_cast<unsigned>(args.queryFinish.heads);
        const auto heads = primaryHeads + static_cast<unsigned>(args.indexFinish.heads);
        for (auto task = blockIdx.x; task < heads; task += gridDim.x)
        {
            const bool primary = task < primaryHeads;
            cuda_detail::executeHeadNormRopeTile(primary ? args.queryFinish : args.indexFinish,
                static_cast<int>(primary ? task : task - primaryHeads), scratch.head);
            __syncthreads();
        }
    }

    /** @brief Independent ingress for regions ending at the query publication. */
    template<bool GeneralNative, bool Lookahead = false>
    __global__ __launch_bounds__(cuda_detail::kThreads, kIngressTargetCTAs<GeneralNative>)
    void decodeAttentionIngressKernel(const __grid_constant__ DecodeIngressArgs args)
    {
        __shared__ IngressScratch scratch;
        executeDecodeIngress<GeneralNative>(args, scratch, cooperative_groups::this_grid(), Lookahead);
    }

    /** @brief Capture must name a live row, not a capacity-one mutable count. */
    bool fixedIngress(RowExtent rows) { return rows.rows == 1 && !rows.liveRows; }

    /** @brief Authenticate matching head transform and original FP32 destination. */
    bool admitsFinish(const HeadNormRopeArgs &a, const DecodeProjectionOutput &p)
    {
        return fixedIngress(a.extent) && a.data == p.output && a.data && a.heads > 0 && a.headDim > 0 &&
            static_cast<std::int64_t>(a.heads) * a.headDim == p.columns && a.rope.ropeDim >= 0 &&
            a.rope.ropeDim <= a.headDim && a.rope.ropeDim % 2 == 0 && (!a.rope.ropeDim || a.positions) &&
            ((a.headDim <= kMaxHeadDim) || (!a.rope.ropeDim && a.quant == ActivationQuant::None));
    }

    /** @brief Admit and append one original prepared operation to its finite same-row wave. */
    template<unsigned Capacity> void addIngressProjection(IngressProjectionWave<Capacity> &wave, DeviceId device,
        const DecodeProjectionOutput &p, int reduction, bool &general)
    {
        if (wave.count >= Capacity) throw std::invalid_argument("DeepSeek-V4 ingress exceeded its original projection roles");
        const auto d = ingress_projection::prepareDecodeProjection(device, p.weights, p.columns, reduction, p.output);
        if (d.tiles > std::numeric_limits<unsigned>::max() - wave.tiles)
            throw std::overflow_error("DeepSeek-V4 live ingress tile count overflows CUDA work indexing");
        for (unsigned i = 0; i < wave.count; ++i)
            if (d.output == wave.projections[i].output)
                throw std::invalid_argument("DeepSeek-V4 ingress projection outputs must be disjoint");
        wave.projections[wave.count++] = d;
        wave.tiles += d.tiles;
        if (d.packed()) wave.packedBlocks = static_cast<unsigned>(reduction / 32);
        general |= d.kind == ingress_projection::DecodeKind::Native;
    }
}

/** @brief Host-only sealed exact grid and immutable device argument image. */
struct DecodeIngressProgram::Impl
{
    DecodeIngressArgs args;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
};

namespace {
/** @brief Resolve fixed-row operands once. The caller admits only its own resident entry. */
struct IngressOperands { DecodeIngressArgs args; bool general, lookahead; unsigned packed; };
IngressOperands prepareIngressOperands(DeviceId device, const DecodeIngressBinding &inv)
{
    const auto &h = inv.read;
    if (!device.is_cuda() || !fixedIngress(h.extent) || h.head || h.hc <= 0 || h.hc > 4 || h.hidden <= 0 ||
        h.hidden > std::numeric_limits<int>::max() / h.hc || !h.trunk || h.mixes != inv.mixes.output ||
        inv.mixes.columns != (2 + h.hc) * h.hc || !h.mixes || !h.scale || !h.base || !h.gain ||
        !h.post || !h.comb || !h.output || h.sinkhornIters <= 0 ||
        !admitsFinish(inv.queryBottleneck, inv.queryA) || !admitsFinish(inv.queryFinish, inv.queryB) ||
        !admitsFinish(inv.rawFinish, inv.rawKV) || inv.queryBottleneck.heads != 1 || inv.rawFinish.heads != 1 ||
        (inv.indexer && (!inv.compressor || !admitsFinish(inv.indexer->queryFinish, inv.indexer->query))))
        throw std::invalid_argument("DeepSeek-V4 ingress requires its original exact CUDA projection and head bindings");
    DecodeIngressArgs args{};
    args.read = h;
    if (inv.priorFFN)
    {
        const auto &p = inv.priorFFN->write;
        if (!fixedIngress(p.extent) || p.hc != h.hc || p.hidden != h.hidden || !inv.priorFFN->validSources() || !p.post || !p.comb ||
            !p.trunk || p.output != p.trunk || p.output != h.trunk)
            throw std::invalid_argument("DeepSeek-V4 decode ingress cannot consume a foreign reduced FFN publication");
        args.priorFFN = *inv.priorFFN;
    }
    args.queryBottleneck = inv.queryBottleneck;
    args.rawFinish = inv.rawFinish;
    args.queryFinish = inv.queryFinish;
    args.indexFinish.heads = 0;
    args.mix.input = h.trunk;
    args.normalized.input = h.output;
    args.bottleneck.input = inv.queryA.output;
    bool general = false;
    addIngressProjection(args.mix, device, inv.mixes, h.hc * h.hidden, general);
    addIngressProjection(args.normalized, device, inv.queryA, h.hidden, general);
    addIngressProjection(args.normalized, device, inv.rawKV, h.hidden, general);
    addIngressProjection(args.bottleneck, device, inv.queryB, inv.queryA.columns, general);
    const auto compact = [&](const DecodeCompressorInputs &input, CompressedStream kind) {
        if (!input.state) return IngressCompactStateBinding{};
        const auto &s = *input.state;
        const auto &a = s.pool;
        const auto &g = a.geometry;
        if (!fixedIngress(a.extent) || !a.positions || a.positions != inv.queryFinish.positions ||
            a.kv != input.kv.output || a.score != input.score.output || !a.ape || !a.gain || !a.pool ||
            !s.stateKV || !s.stateScore || s.stateKV == s.stateScore || s.stateKV != a.stateKV || s.stateScore != a.stateScore ||
            g.stream != kind || (g.ratio != 4 && g.ratio != 128) || g.poolRows <= 0 ||
            g.headDim <= 0 || g.headDim > kMaxHeadDim || input.kv.columns != g.projectionWidth() ||
            input.score.columns != input.kv.columns ||
            (kind == CompressedStream::Indexer ? g.ratio != 4 || !PackedIndexerKeyFormat{g.headDim, g.indexerStorage}.valid()
             : !PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() || g.ropeDim != a.rope.ropeDim))
            throw std::invalid_argument("DeepSeek-V4 decode ingress requires original compact commit geometry and carry aliases");
        return s;
    };
    if (inv.compressor)
    {
        addIngressProjection(args.normalized, device, inv.compressor->kv, h.hidden, general);
        addIngressProjection(args.normalized, device, inv.compressor->score, h.hidden, general);
        args.compressedAttention = compact(*inv.compressor, CompressedStream::Attention);
        if (const auto &pool = args.compressedAttention.pool; pool.pool && pool.geometry.ratio == 128)
            args.hcaSeam = hca_seam::QueryBPrefixLoan::admit(inv.queryB, inv.queryFinish, pool.geometry);
    }
    if (inv.indexer)
    {
        const auto &i = *inv.indexer;
        args.indexFinish = i.queryFinish;
        addIngressProjection(args.normalized, device, i.weights, h.hidden, general);
        addIngressProjection(args.normalized, device, i.compressor.kv, h.hidden, general);
        addIngressProjection(args.normalized, device, i.compressor.score, h.hidden, general);
        addIngressProjection(args.bottleneck, device, i.query, inv.queryA.columns, general);
        args.compressedIndexer = compact(i.compressor, CompressedStream::Indexer);
        if (args.compressedIndexer.pool.pool && (!args.compressedAttention.pool.pool ||
            args.compressedAttention.pool.geometry.ratio != 4))
            throw std::invalid_argument("DeepSeek-V4 decode ingress shortlist carry requires its original CSA attention pair");
    }
    const auto packed = std::max({args.mix.packedBlocks, args.normalized.packedBlocks, args.bottleneck.packedBlocks});
    if (inv.codes.size() != static_cast<std::size_t>(packed) * 32u || inv.scales.size() != packed ||
        (packed && (!inv.codes.data() || !inv.scales.data() || (reinterpret_cast<std::uintptr_t>(inv.codes.data()) & 15u))))
        throw std::invalid_argument("DeepSeek-V4 ingress needs the original admitted dense K32 workspace");
    args.codes = inv.codes.data();
    args.scales = inv.scales.data();
    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const bool direct = args.indexFinish.quant == ActivationQuant::HadamardE4M3;
    if (direct != (args.compressedIndexer.pool.geometry.indexerStorage == IndexerStorage::HopperE4M3) ||
        (direct && (!args.compressedIndexer.pool.pool || args.indexFinish.heads != 64 ||
            args.indexFinish.headDim != 128 || hardware.sm_major != 9 || hardware.sm_minor != 0)))
        throw std::invalid_argument("DeepSeek-V4 E4M3 decode query requires its matching Hopper key owner");
    bool lookahead = hardware.sm_major == 9 && hardware.sm_minor == 0 && args.bottleneck.count != 0;
    for (unsigned i = 0; lookahead && i < args.bottleneck.count; ++i)
    {
        const auto &projection = args.bottleneck.projections[i];
        lookahead = projection.kind == ingress_projection::DecodeKind::BF16 && projection.reduction == 1024;
    }
    return {args, general, lookahead, packed};
}

/** @return Largest compulsory fixed-row wave, independent of the current sparse position. */
unsigned ingressLiveBlocks(const DecodeIngressArgs &args, unsigned packed)
{
    constexpr unsigned warps = cuda_detail::kThreads / 32u;
    const auto jobs = 2u + unsigned(args.compressedAttention.pool.pool != nullptr) +
        unsigned(args.compressedIndexer.pool.pool != nullptr);
    return std::max({args.mix.tiles, args.normalized.tiles, args.bottleneck.tiles,
        (packed + warps - 1u) / warps, jobs, static_cast<unsigned>(args.queryFinish.heads) + args.indexFinish.heads});
}
}

DecodeIngressProgram DecodeIngressProgram::prepare(DeviceId device, const DecodeIngressBinding &inv,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto [args, general, lookahead, packed] = prepareIngressOperands(device, inv);
    const auto fn = lookahead ? (general ? reinterpret_cast<const void *>(&decodeAttentionIngressKernel<true, true>)
                                         : reinterpret_cast<const void *>(&decodeAttentionIngressKernel<false, true>))
                            : general ? reinterpret_cast<const void *>(&decodeAttentionIngressKernel<true>)
                            : reinterpret_cast<const void *>(&decodeAttentionIngressKernel<false>);
    const auto native = IngressBoundary::prepare(device, fn, cuda_detail::kThreads, 0u, workspaceGeneration,
        NativeResidentLaunchPolicy::Cooperative, reserve);
    const auto work = ingressLiveBlocks(args, packed);
    return DecodeIngressProgram(std::make_shared<const Impl>(Impl{args, native, std::min(work, native.maximumGrid())}));
}

void DecodeIngressProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    // The CUDA launch API copies the selected parameter image into the node;
    // no mutable host replica of positions, projection or bank state exists.
    auto args = impl_->args;
    void *params[]{&args};
    IngressBoundary::launch(impl_->native, params, impl_->blocks, stream, workspaceGeneration);
}

unsigned DecodeIngressProgram::blocks() const noexcept { return impl_->blocks; }
} // namespace llaminar2::deepseek4::cuda
