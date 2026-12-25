/**
 * @file ROCmDeepSeekV4ResidentIngress.inc
 * @brief Resident pre-attention program (HIP). Included by the DeepSeek-V4 translation unit.
 */
#include "ROCmDeepSeekV4ResidentIngress.h"
#include "ROCmDeepSeekV4ResidentTiles.cuh"

#include <algorithm>
#include <stdexcept>

namespace llaminar2::deepseek4::rocm
{
namespace
{
    using ::llaminar2::rocm::ResidentTeam;
    using ::llaminar2::rocm::ResidentTeamBoundary;
    using ::llaminar2::rocm::ResidentTeamState;

    /** @brief Projections that read the same input in one phase. */
    template<unsigned Slots> struct DenseWave
    {
        IngressProjection work[Slots]{};
        unsigned count = 0u;
    };

    struct IngressCarry { CompressorPoolArgs pool; float *stateKV; float *stateScore; };

    struct ResidentIngressArgs
    {
        RowExtent rows;
        IngressProjection mixes;
        HCReadArgs read;
        DenseWave<7> normalized; ///< Consumers of the normalized row.
        HeadNormRopeArgs bottleneck, rawFinish;
        DenseWave<2> narrow;     ///< Consumers of the normalized query bottleneck.
        HeadNormRopeArgs queryFinish;
        HeadNormRopeArgs indexFinish{.heads = 0}; ///< No heads is an absent role; the type defaults to one.
        IngressCarry attention, indexer; ///< A null pool is an absent role.
    };

    union ResidentIngressScratch
    {
        rocm_detail::HCReadScratch hc;
        rocm_detail::HeadNormRopeTileScratch head;
        tiles::DenseRowScratch rows;
        tiles::MixScratch mixes;
    };

    /** @brief Evaluate all projections of one phase. */
    template<bool SingleRow, DenseEncoding Encoding, unsigned Slots>
    __device__ __forceinline__ void projectWave(const DenseWave<Slots> &wave, const float *input, unsigned rows,
        tiles::DenseRowScratch &scratch, ResidentTeam team)
    {
        const tiles::WaveWorker worker(team);
        unsigned before = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < wave.count; ++i)
        {
            const auto &p = wave.work[i];
            const auto columns = static_cast<std::size_t>(p.matrix.columns);
            before += tiles::projectDense<SingleRow, Encoding>(p.matrix, input, static_cast<unsigned>(p.matrix.reduction), rows, worker,
                before, scratch, [&](unsigned row, unsigned column, float value) { p.output[row * columns + column] = value; });
        }
        team.sync();
    }

    /** @return Whether one wave can transform a head with its channels spread over the lanes. */
    __device__ __host__ inline bool transformsByWave(const HeadNormRopeArgs &h)
    {
        const auto lanes = static_cast<int>(tiles::kLanes);
        if (h.headDim % lanes || h.rope.ropeDim % lanes) return false;
        return h.quant == ActivationQuant::None || (h.quant == ActivationQuant::HadamardFP4 && h.headDim == 2 * lanes && !h.normalize);
    }

    /** @brief Rotate the channel pair that two neighbouring lanes hold. */
    __device__ __forceinline__ float rotateChannel(const HeadNormRopeArgs &h, unsigned row, float x, unsigned tailChannel)
    {
        const float other = __shfl_xor_sync(~0ull, x, 1, tiles::kLanes);
        const float angle = static_cast<float>(h.positions[row]) * math::ropeFrequency(h.rope, static_cast<int>(tailChannel / 2u));
        const float c = cosf(angle), s = h.inverse ? -sinf(angle) : sinf(angle);
        return tailChannel % 2u ? other * s + x * c : x * c - other * s;
    }

    /** @brief RMS norm, gain and RoPE of one head. */
    __device__ __forceinline__ void transformHead(const HeadNormRopeArgs &h, unsigned row, unsigned head)
    {
        const auto dim = static_cast<unsigned>(h.headDim), plain = dim - static_cast<unsigned>(h.rope.ropeDim);
        const unsigned lane = threadIdx.x % tiles::kLanes;
        auto *const values = h.data + (static_cast<std::size_t>(row) * h.heads + head) * dim;
        float inverse = 1.0f;
        if (h.normalize)
        {
            float sum = 0.0f;
#pragma unroll 4
            for (unsigned d = lane; d < dim; d += tiles::kLanes) sum = fmaf(values[d], values[d], sum);
#pragma unroll
            for (int stride = static_cast<int>(tiles::kLanes) / 2; stride > 0; stride /= 2)
                sum = __fadd_rn(sum, __shfl_xor_sync(~0ull, sum, stride, tiles::kLanes));
            inverse = rocm_detail::originalRMSInverse(sum, h.headDim, h.eps);
        }
#pragma unroll 1
        for (unsigned d = lane; d < dim; d += tiles::kLanes)
        {
            float x = values[d];
            if (h.normalize) x = x * inverse * (h.gain ? h.gain[d] : 1.0f);
            if (d >= plain) x = rotateChannel(h, row, x, d - plain); // Whole waves: plain is a multiple of the lanes.
            values[d] = x;
        }
    }

    /** @brief RoPE, Hadamard and FP4 rounding of one index head; the butterflies stay inside the wave. */
    __device__ __forceinline__ void transformIndexHead(const HeadNormRopeArgs &h, unsigned row, unsigned head)
    {
        constexpr auto kWave = ~0ull;
        const unsigned lane = threadIdx.x % tiles::kLanes, plain = static_cast<unsigned>(h.headDim - h.rope.ropeDim);
        auto *const values = h.data + (static_cast<std::size_t>(row) * h.heads + head) * h.headDim;
        const auto turned = [&](unsigned channel) __attribute__((always_inline)) {
            const float x = values[channel];
            return channel < plain ? x : rotateChannel(h, row, x, channel - plain);
        };
        float low = turned(lane), high = turned(lane + tiles::kLanes);
#pragma unroll
        for (unsigned width = 1u; width < tiles::kLanes; width *= 2u)
        {
            const auto fly = [&](float x) __attribute__((always_inline)) {
                const float other = __shfl_xor_sync(kWave, x, width, tiles::kLanes);
                return lane & width ? qat::subRn(other, x) : qat::addRn(x, other);
            };
            low = fly(low);
            high = fly(high);
        }
        const float sum = qat::addRn(low, high), difference = qat::subRn(low, high), scale = qat::hadamardScale(h.headDim);
        const auto publish = [&](float x, unsigned channel) __attribute__((always_inline)) {
            x = qat::mulRn(x, scale);
            float most = fabsf(x);
#pragma unroll
            for (int stride = static_cast<int>(kFP4BlockSize) / 2; stride > 0; stride /= 2)
                most = fmaxf(most, __shfl_xor_sync(kWave, most, stride, tiles::kLanes));
            const int k = qat::fp4ScaleExponent(most);
            values[channel] = qat::mulRn(qat::decodeE2M1(qat::encodeE2M1(qat::mulRn(x, qat::exp2i(-k)))), qat::exp2i(k));
        };
        publish(sum, lane);
        publish(difference, lane + tiles::kLanes);
    }

    /** @brief Publish completed blocks from the old carry, then replace the surviving carry slots. */
    __device__ __forceinline__ void commitCompactState(const IngressCarry &state, unsigned rows, ResidentTeam team)
    {
        const auto &a = state.pool;
        if (!a.pool) return; // Uniform across the team.
        const auto &g = a.geometry;
        const int start = a.positions[0];
        if (start < 0 || static_cast<unsigned>(start) > 0x7fffffffu - rows) rocm_detail::invalidDeviceState();
        const int end = start + static_cast<int>(rows);
        const int first = start / g.ratio, after = end / g.ratio;
        if (after > g.poolRows) rocm_detail::invalidDeviceState();
        for (int block = first + static_cast<int>(team.rank); block < after; block += static_cast<int>(team.size))
        {
            rocm_detail::publishCompletedCompressorInterval(a, start, block);
            __syncthreads();
        }
        if (after != first) team.sync(); // Every reader of the old carry is done.
        const int keep = min(static_cast<int>(rows), g.stateRows());
        const auto width = static_cast<unsigned>(g.projectionWidth());
        for (unsigned cell = team.rank * blockDim.x + threadIdx.x; cell < static_cast<unsigned>(keep) * width;
             cell += team.size * blockDim.x)
        {
            const unsigned column = cell % width;
            const int position = end - keep + static_cast<int>(cell / width);
            const auto from = static_cast<std::size_t>(position - start) * width + column;
            const auto into = static_cast<std::size_t>(position % g.stateRows()) * width + column;
            state.stateKV[into] = a.kv[from];
            state.stateScore[into] = a.score[from] + a.ape[static_cast<std::size_t>(position % g.ratio) * width + column];
        }
    }

    /** @brief The whole pre-attention region of one layer. */
    template<bool SingleRow, DenseEncoding Encoding>
    __global__ __launch_bounds__(rocm_detail::kThreads) void residentIngressKernel(ResidentIngressArgs a, ResidentTeamState *state)
    {
        const int live = rocm_detail::liveRows(a.rows);
        if (live <= 0 || (SingleRow && live != 1)) rocm_detail::invalidDeviceState();
        const auto rows = static_cast<unsigned>(live);
        __shared__ ResidentIngressScratch scratch;
        __shared__ unsigned roster[2];
        // A few rows leave most lanes of a wave idle while every lane still streams its own weights.
        // Extra groups then only compete for memory, so the team follows the live row tiles.
        const auto team = ResidentTeam::join(state, roster, SingleRow ? ~0u :
            max(8u, min(4u * rows, 32u * tiles::tileCount(rows, tiles::kTileRows))));
        if (!team.size)
        {
            team.leave();
            return;
        }
        tiles::projectMixes<SingleRow>(a.mixes.matrix, a.read.trunk, rows, a.mixes.output, scratch.mixes, scratch.rows, team);
        team.sync();
        for (unsigned row = team.rank; row < rows; row += team.size)
        {
            rocm_detail::executeHCReadRow(a.read, static_cast<int>(row), scratch.hc);
            __syncthreads();
        }
        team.sync();
        projectWave<SingleRow, Encoding>(a.normalized, a.read.output, rows, scratch.rows, team);
        for (unsigned task = team.rank; task < 2u * rows; task += team.size)
        {
            const bool raw = task >= rows;
            rocm_detail::executeHeadNormRopeTile(raw ? a.rawFinish : a.bottleneck,
                static_cast<int>(raw ? task - rows : task), scratch.head);
            __syncthreads();
        }
        team.sync();
        projectWave<SingleRow, Encoding>(a.narrow, a.bottleneck.data, rows, scratch.rows, team);
        const bool byWave = transformsByWave(a.queryFinish), indexByWave = transformsByWave(a.indexFinish);
        const auto queryHeads = static_cast<unsigned>(a.queryFinish.heads), indexHeads = static_cast<unsigned>(a.indexFinish.heads);
        const tiles::WaveWorker worker(team);
        if (byWave)
            worker.each(rows * queryHeads, 0u, [&](unsigned task) __attribute__((always_inline))
                { transformHead(a.queryFinish, task / queryHeads, task % queryHeads); });
        if (indexByWave)
            worker.each(rows * indexHeads, byWave ? rows * queryHeads : 0u, [&](unsigned task) __attribute__((always_inline))
                { transformIndexHead(a.indexFinish, task / indexHeads, task % indexHeads); });
        __syncthreads();
        // Head shapes without a wave transform use one whole group per head.
        const unsigned primary = byWave ? 0u : rows * queryHeads;
        const unsigned heads = primary + (indexByWave ? 0u : rows * indexHeads);
        for (unsigned task = team.rank; task < heads; task += team.size)
        {
            const bool index = task >= primary;
            rocm_detail::executeHeadNormRopeTile(index ? a.indexFinish : a.queryFinish,
                static_cast<int>(index ? task - primary : task), scratch.head);
            __syncthreads();
        }
        commitCompactState(a.attention, rows, team);
        commitCompactState(a.indexer, rows, team);
        team.leave();
    }
} // namespace

struct ResidentIngressProgram::Impl
{
    ResidentIngressArgs args;
    NativeCooperativeKernelAdmission native;
    ResidentTeamState *team;
    unsigned grid;
};

ResidentIngressProgram ResidentIngressProgram::prepare(DeviceId device, const ResidentIngressBinding &b,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto fail = [](const char *reason) { throw std::invalid_argument(std::string("DeepSeek-V4 ROCm ingress: ") + reason); };
    const auto same = [&](RowExtent e) { return e.rows == b.rows.rows && e.liveRows == b.rows.liveRows; };
    const bool single = b.rows.rows == 1 && !b.rows.liveRows;
    if (!device.is_rocm() || !b.team || b.rows.rows <= 0 || (!single && !b.rows.liveRows)) fail("needs one exact row or a counted bucket");
    const auto encoding = b.queryA.matrix.encoding;
    const auto projection = [&](const IngressProjection &p, int reduction, bool dense) {
        if (!p.matrix.weights || !p.output || p.matrix.columns <= 0 || p.matrix.reduction != reduction)
            fail("projection has no weights, output or matching width");
        if (dense && (p.matrix.encoding != encoding || reduction % 8 || reinterpret_cast<std::uintptr_t>(p.matrix.weights) % 16u))
            fail("a layer's dense projections must share one FP32, FP16 or BF16 encoding");
        return p;
    };
    const auto finish = [&](const HeadNormRopeArgs &h, const IngressProjection &p) {
        if (!same(h.extent) || h.data != p.output || h.heads <= 0 || h.headDim <= 0 ||
            static_cast<std::int64_t>(h.heads) * h.headDim != p.matrix.columns || (h.rope.ropeDim && !h.positions) ||
            h.rope.ropeDim < 0 || h.rope.ropeDim > h.headDim || h.rope.ropeDim % 2 ||
            (h.headDim > kMaxHeadDim && (h.rope.ropeDim || h.quant != ActivationQuant::None)))
            fail("head transform does not match its projection");
        return h;
    };
    const auto &r = b.read;
    if (!same(r.extent) || r.head || r.hc <= 0 || r.hc > 4 || r.hidden <= 0 || !r.trunk || r.mixes != b.mixes.output ||
        !r.output || !r.post || !r.comb || !r.gain || !r.scale || !r.base || b.mixes.matrix.columns != (2 + r.hc) * r.hc ||
        b.mixes.matrix.encoding != DenseEncoding::FP32)
        fail("hyper-connection read is incomplete");
    ResidentIngressArgs a{.rows = b.rows, .mixes = projection(b.mixes, r.hc * r.hidden, false), .read = r};
    const auto add = [&](auto &wave, const IngressProjection &p, int reduction) { wave.work[wave.count++] = projection(p, reduction, true); };
    add(a.normalized, b.queryA, r.hidden);
    add(a.normalized, b.rawKV, r.hidden);
    a.bottleneck = finish(b.queryBottleneck, b.queryA);
    a.rawFinish = finish(b.rawFinish, b.rawKV);
    if (a.bottleneck.heads != 1 || a.rawFinish.heads != 1) fail("bottleneck and raw key/value are single heads");
    add(a.narrow, b.queryB, b.queryA.matrix.columns);
    a.queryFinish = finish(b.queryFinish, b.queryB);
    const auto carry = [&](const IngressCompressor &c, CompressedStream stream) {
        const auto &p = c.pool;
        const auto &g = p.geometry;
        add(a.normalized, c.kv, r.hidden);
        add(a.normalized, c.score, r.hidden);
        if (!same(p.extent) || !p.positions || p.positions != a.rawFinish.positions || p.kv != c.kv.output || p.score != c.score.output ||
            !p.ape || !p.gain || !p.pool || !c.stateKV || !c.stateScore || c.stateKV != p.stateKV || c.stateScore != p.stateScore ||
            g.stream != stream || g.poolRows <= 0 || g.headDim <= 0 || g.headDim > kMaxHeadDim ||
            g.projectionWidth() != c.kv.matrix.columns || g.projectionWidth() != c.score.matrix.columns)
            fail("compact state has foreign operands");
        if (stream == CompressedStream::Attention ? !PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() || g.ropeDim != p.rope.ropeDim
                                                  : !PackedIndexerKeyFormat{g.headDim, g.indexerStorage}.valid())
            fail("compact state has no packed record of this width");
        return IngressCarry{p, c.stateKV, c.stateScore};
    };
    if (b.compressor) a.attention = carry(*b.compressor, CompressedStream::Attention);
    if (b.indexer)
    {
        if (!b.compressor) fail("an indexer needs its attention compressor");
        a.indexer = carry(b.indexer->compressor, CompressedStream::Indexer);
        add(a.normalized, b.indexer->weights, r.hidden);
        add(a.narrow, b.indexer->query, b.queryA.matrix.columns);
        a.indexFinish = finish(b.indexer->queryFinish, b.indexer->query);
    }
    const void *fn = nullptr;
    const auto select = [&]<bool Single>() {
        switch (encoding)
        {
        case DenseEncoding::FP32: fn = reinterpret_cast<const void *>(residentIngressKernel<Single, DenseEncoding::FP32>); break;
        case DenseEncoding::FP16: fn = reinterpret_cast<const void *>(residentIngressKernel<Single, DenseEncoding::FP16>); break;
        case DenseEncoding::BF16: fn = reinterpret_cast<const void *>(residentIngressKernel<Single, DenseEncoding::BF16>); break;
        }
    };
    if (single) select.template operator()<true>();
    else select.template operator()<false>();
    const auto native = ResidentTeamBoundary::prepare(device, fn, rocm_detail::kThreads, workspaceGeneration, reserve);
    const auto rows = static_cast<unsigned>(b.rows.rows);
    unsigned work = 2u * rows;
    for (const auto *h : {&a.queryFinish, &a.indexFinish})
        work = std::max(work, rows * static_cast<unsigned>(h->heads) / (transformsByWave(*h) ? tiles::kWaves : 1u));
    const auto waves = [&](const auto &wave) {
        unsigned tasks = 0u;
        for (unsigned i = 0u; i < wave.count; ++i)
            tasks += single ? tiles::tileCount(wave.work[i].matrix.columns, 4u)
                            : tiles::tileCount(rows, tiles::kTileRows) * tiles::tileCount(wave.work[i].matrix.columns, tiles::kLanes);
        return tiles::tileCount(tasks, tiles::kWaves);
    };
    work = std::max({work, waves(a.normalized), waves(a.narrow)});
    return ResidentIngressProgram(std::make_shared<const Impl>(Impl{a, native, b.team, std::min({work, native.maximumGrid(),
        native.availableProcessors() * (single ? tiles::kDecodeGroupsPerProcessor : 4u)})}));
}

void ResidentIngressProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    auto args = impl_->args;
    auto *team = impl_->team;
    void *params[]{&args, &team};
    ResidentTeamBoundary::launch(impl_->native, params, impl_->grid, stream, workspaceGeneration);
}
} // namespace llaminar2::deepseek4::rocm
