/**
 * @file ROCmDeepSeekV4ResidentPost.inc
 * @brief Resident post-attention program (HIP). Included after the resident ingress program.
 */
#include "ROCmDeepSeekV4ResidentPost.h"
#include "ROCmDeepSeekV4PostAttentionRouting.cuh"
#include "ROCmDeepSeekV4ResidentTiles.cuh"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config_with_policy(
    std::uint8_t arithmetic_policy_codebook_id, int N, int K, int *kb, int *target_waves_per_cu);

namespace llaminar2::deepseek4::rocm
{
namespace
{
    using RuntimeView = ::llaminar2::rocm::native_runtime_abi::DeviceMoELayerRuntimeView;
    using ExpertView = ::llaminar2::rocm::native_runtime_abi::DeviceMoEExpertDescriptorView;
    constexpr unsigned kMaxPostExperts = 1024u, kMaxPostTopK = 16u;
    constexpr unsigned kDirectoryExpertBits = 10u;
    static_assert(kMaxPostExperts <= 1u << kDirectoryExpertBits);

    struct ResidentPostArgs
    {
        RowExtent rows;
        GroupedProjectionArgs lowRank;
        DenseEncoding lowRankEncoding;
        DenseMatrix output;
        float *projection;
        HCWriteArgs attentionWrite;
        DenseMatrix mix;
        HCReadArgs read;
        DenseMatrix gate;
        post_attention::ScoredPostAttentionRoutes routes;
        const RuntimeView *runtime;
        unsigned experts, topK, intermediate;
        unsigned gateUpPerPartition, downPerPartition;
        float expertLimit;
        std::int8_t *hiddenCodes, *activationCodes;
        float *hiddenScales, *activationScales, *down;
        std::uint32_t *routeLists;
        std::uint32_t *directory; ///< [0] tile count, [1, experts] route counts, then tiles.
        ::llaminar2::NativeEmbeddingIQTables tables;
        ResidentSharedExpert shared; ///< A null output is an absent role.
        float *routed, *combined;
        HCWriteArgs terminal;
    };

    union ResidentPostScratch
    {
        float tree[::llaminar2::rocm::floating_projection::kOriginalBlockThreads];
        rocm_detail::HCReadScratch hc;
        tiles::DenseRowScratch rows;
        post_attention::ScoredPostAttentionScratch<kMaxPostExperts, kMaxPostTopK, rocm_detail::kThreads> routing;
    };

    /** @brief One dense projection in either row mode; returns its task count. */
    template<bool SingleRow, DenseEncoding Encoding, class Publish>
    __device__ __forceinline__ unsigned projectDense(const DenseMatrix &matrix, const float *input, unsigned pitch,
        unsigned rows, tiles::WaveWorker worker, unsigned before, tiles::DenseRowScratch &scratch, Publish publish)
    {
        if constexpr (SingleRow)
            return tiles::denseRow<Encoding>(matrix, input, worker, before, scratch,
                [&](unsigned column, float value) { publish(0u, column, value); });
        else
        {
            const unsigned rowTiles = tiles::tileCount(rows, tiles::kTileRows);
            const unsigned tasks = rowTiles * tiles::tileCount(static_cast<unsigned>(matrix.columns), tiles::kLanes);
            worker.each(tasks, before, [&](unsigned task) {
                const unsigned first = task % rowTiles * tiles::kTileRows;
                tiles::denseTask<Encoding>(matrix, task / rowTiles * tiles::kLanes,
                    input + static_cast<std::size_t>(first) * pitch, pitch, min(rows - first, tiles::kTileRows),
                    [&](unsigned r, unsigned column, float value) { publish(first + r, column, value); });
            });
            return tasks;
        }
    }

    /** @brief Grouped low-rank and full output projection, with the hyper-connection write of each finished cell. */
    template<bool SingleRow, DenseEncoding Encoding>
    __device__ __forceinline__ void publishAttentionOutput(const ResidentPostArgs &a, unsigned rows,
        tiles::DenseRowScratch &scratch, ResidentTeam team)
    {
        const tiles::WaveWorker worker(team);
        const auto &low = a.lowRank;
        const auto groups = static_cast<unsigned>(low.groups), rank = static_cast<unsigned>(low.rank);
        const auto width = static_cast<unsigned>(low.groupWidth), reduced = groups * rank;
        const std::size_t weightBytes = static_cast<std::size_t>(rank) * width * (Encoding == DenseEncoding::FP32 ? 4u : 2u);
        unsigned before = 0u;
#pragma unroll 1
        for (unsigned g = 0u; g < groups; ++g)
            before += projectDense<SingleRow, Encoding>(
                {static_cast<const std::uint8_t *>(low.weight) + g * weightBytes, low.rank, low.groupWidth, Encoding},
                low.input + static_cast<std::size_t>(g) * width, groups * width, rows, worker, before, scratch,
                [&](unsigned row, unsigned column, float value) {
                    low.output[static_cast<std::size_t>(row) * reduced + g * rank + column] = value;
                });
        team.sync();
        const auto hidden = static_cast<unsigned>(a.output.columns);
        (void)projectDense<SingleRow, Encoding>(a.output, low.output, reduced, rows, worker, 0u, scratch,
            [&](unsigned row, unsigned column, float value) {
                a.projection[static_cast<std::size_t>(row) * hidden + column] = value;
                rocm_detail::publishHCColumn(a.attentionWrite, row, static_cast<int>(column), value);
            });
        team.sync();
    }

    /** @brief Feed-forward hyper-connection read; also quantises each normalized row for the experts. */
    __device__ __forceinline__ void publishFeedForwardRead(const ResidentPostArgs &a, unsigned rows,
        ResidentPostScratch &scratch, ResidentTeam team)
    {
        projectMixes({a.mix, const_cast<float *>(a.read.mixes)}, a.read.trunk, rows, scratch.tree, team);
        const auto hidden = static_cast<unsigned>(a.read.hidden);
        for (unsigned row = team.rank; row < rows; row += team.size)
        {
            rocm_detail::executeHCReadRow(a.read, static_cast<int>(row), scratch.hc);
            __syncthreads();
            const auto first = static_cast<std::size_t>(row) * hidden;
#pragma unroll 1
            for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x)
            {
                const auto packet = first + i / 32u * 32u;
                tiles::publishActivationPacket(a.read.output[first + i], a.hiddenCodes + packet, a.hiddenScales + packet / 32u);
            }
            __syncthreads();
        }
        team.sync();
    }

    /** @brief List each expert's routes in ascending slot order, then the live row tiles of all experts. */
    __device__ __forceinline__ void groupRoutes(const ResidentPostArgs &a, unsigned rows, ResidentTeam team)
    {
        const tiles::WaveWorker worker(team);
        const unsigned lane = threadIdx.x % tiles::kLanes, slots = rows * a.topK;
        const auto capacity = static_cast<unsigned>(a.rows.rows);
        auto *const counts = a.directory + 1u;
        worker.each(a.experts, 0u, [&](unsigned expert) {
            auto *const list = a.routeLists + static_cast<std::size_t>(expert) * capacity;
            unsigned found = 0u;
#pragma unroll 1
            for (unsigned base = 0u; base < slots; base += tiles::kLanes)
            {
                const unsigned slot = base + lane;
                const bool mine = slot < slots && a.routes.ids[slot] == static_cast<float>(expert);
                const auto members = static_cast<std::uint64_t>(__ballot_sync(~0ull, mine));
                const auto total = static_cast<unsigned>(__popcll(members));
                if (found + total > capacity) rocm_detail::invalidDeviceState(); // One row never routes twice to an expert.
                if (mine) list[found + static_cast<unsigned>(__popcll(members & ((1ull << lane) - 1ull)))] = slot;
                found += total;
            }
            if (!lane) counts[expert] = found;
        });
        team.sync();
        if (!worker.index)
        {
            auto *const entries = counts + a.experts;
            unsigned published = 0u;
#pragma unroll 1
            for (unsigned base = 0u; base < a.experts; base += tiles::kLanes)
            {
                const unsigned expert = base + lane;
                const unsigned mine = expert < a.experts ? tiles::tileCount(counts[expert], tiles::kTileRows) : 0u;
                unsigned through = mine; // Inclusive prefix over ascending experts.
#pragma unroll
                for (unsigned stride = 1u; stride < tiles::kLanes; stride <<= 1u)
                {
                    const unsigned below = __shfl_up_sync(~0ull, through, stride, tiles::kLanes);
                    if (lane >= stride) through += below;
                }
#pragma unroll 1
                for (unsigned tile = 0u; tile < mine; ++tile)
                    entries[published + through - mine + tile] = expert | tile << kDirectoryExpertBits;
                published += __shfl_sync(~0ull, through, tiles::kLanes - 1u, tiles::kLanes);
            }
            if (!lane) a.directory[0] = published;
        }
        team.sync();
    }

    /** @brief Routes of one expert tile, equal in all lanes. */
    struct RouteTile
    {
        const ExpertView *expert;
        const std::uint32_t *list; ///< Slots of this tile, or null when the slot is @ref first itself.
        unsigned first;
        unsigned live;

        /** @return Route slot of tile row @p r; missing rows repeat the last live one. */
        [[nodiscard]] __device__ __forceinline__ unsigned slot(unsigned r) const
        { return list ? tiles::scalarLoad<1u>(list + min(r, live - 1u))[0] : first; }
    };

    template<bool SingleRow>
    __device__ __forceinline__ RouteTile resolveRouteTile(const ResidentPostArgs &a, unsigned tile)
    {
        RouteTile out{};
        unsigned expert;
        if constexpr (SingleRow)
        {
            // A single row routes each expert once, so its slots are the tiles.
            expert = tiles::uniform(static_cast<unsigned>(tiles::scalarLoad<1u>(tiles::uniform(a.routes.ids + tile))[0]));
            out.list = nullptr;
            out.first = tile;
            out.live = 1u;
        }
        else
        {
            const auto *const counts = tiles::uniform(static_cast<const std::uint32_t *>(a.directory + 1u));
            const unsigned entry = tiles::scalarLoad<1u>(counts + a.experts + tile)[0];
            expert = entry & ((1u << kDirectoryExpertBits) - 1u);
            out.first = (entry >> kDirectoryExpertBits) * tiles::kTileRows;
            out.list = tiles::uniform(static_cast<const std::uint32_t *>(a.routeLists) +
                static_cast<std::size_t>(expert) * a.rows.rows + out.first);
            out.live = min(tiles::scalarLoad<1u>(counts + expert)[0] - out.first, tiles::kTileRows);
        }
        const auto bank = tiles::uniform(a.runtime->active_bank);
        if (expert >= a.experts || bank > 1u) rocm_detail::invalidDeviceState();
        out.expert = &a.runtime->banks[bank].experts[expert];
        return out;
    }

    __device__ __forceinline__ tiles::ExpertMatrix expertMatrix(const DeviceNativeQuantisedMatrixDesc &desc,
        unsigned columns, unsigned reduction, unsigned perPartition)
    {
        if (desc.n != static_cast<int>(columns) || desc.k != static_cast<int>(reduction)) rocm_detail::invalidDeviceState();
        return {&desc, reduction / 32u, perPartition};
    }

    /** @brief One lane's column of a four-bit projection for all rows of a tile. */
    template<bool SingleRow, unsigned Rows>
    __device__ __forceinline__ void projectFourBit(const tiles::ExpertMatrix &matrix, unsigned column, const std::int8_t *codes,
        const float *scales, const unsigned (&row)[Rows], unsigned live, float (&total)[Rows])
    {
        if constexpr (SingleRow) tiles::mxfp4Tile<1u, 1u>(matrix, column, codes, scales, row, total);
        else if (live > tiles::kHalfRows) tiles::mxfp4Tile<tiles::kHalfRows, 2u>(matrix, column, codes, scales, row, total);
        else
        {
            unsigned half[tiles::kHalfRows];
            float sum[tiles::kHalfRows];
#pragma unroll
            for (unsigned r = 0u; r < tiles::kHalfRows; ++r) half[r] = row[r];
            tiles::mxfp4Tile<tiles::kHalfRows, 1u>(matrix, column, codes, scales, half, sum);
#pragma unroll
            for (unsigned r = 0u; r < tiles::kHalfRows; ++r) total[r] = sum[r];
        }
    }

    /** @brief Routed gate and up projections with their clamped, quantised product. */
    template<bool SingleRow, bool FourBit>
    __device__ __forceinline__ void projectRoutedGateUp(const ResidentPostArgs &a, unsigned tileTotal,
        tiles::WaveWorker worker, unsigned before)
    {
        constexpr unsigned kRows = SingleRow ? 1u : tiles::kTileRows;
        const auto hidden = static_cast<unsigned>(a.read.hidden);
        const unsigned columnTiles = a.intermediate / tiles::kLanes, lane = threadIdx.x % tiles::kLanes;
        worker.each(tileTotal * columnTiles, before, [&](unsigned task) {
            const auto tile = resolveRouteTile<SingleRow>(a, task / columnTiles);
            const unsigned column = task % columnTiles * tiles::kLanes + lane;
            const auto gateMatrix = expertMatrix(tile.expert->gate, a.intermediate, hidden, a.gateUpPerPartition);
            const auto upMatrix = expertMatrix(tile.expert->up, a.intermediate, hidden, a.gateUpPerPartition);
            const auto publish = [&](unsigned slot, float gate, float up) {
                const auto packet = static_cast<std::size_t>(slot) * a.intermediate + column / 32u * 32u;
                tiles::publishActivationPacket(device_swiglu_contract::swigluValue(gate, up, a.expertLimit),
                    a.activationCodes + packet, a.activationScales + packet / 32u);
            };
            if constexpr (FourBit)
            {
                unsigned row[kRows];
#pragma unroll
                for (unsigned r = 0u; r < kRows; ++r) row[r] = tile.slot(r) / a.topK;
                float gate[kRows], up[kRows];
                projectFourBit<SingleRow>(gateMatrix, column, a.hiddenCodes, a.hiddenScales, row, tile.live, gate);
                projectFourBit<SingleRow>(upMatrix, column, a.hiddenCodes, a.hiddenScales, row, tile.live, up);
#pragma unroll
                for (unsigned r = 0u; r < kRows; ++r)
                    if (r < tile.live) publish(tile.slot(r), gate[r], up[r]);
            }
            else
            {
                ::llaminar2::rocm_q8_residual::NativeDecoder decoder(a.tables);
#pragma unroll 1
                for (unsigned r = 0u; r < tile.live; ++r)
                {
                    const unsigned slot = tile.slot(r);
                    const auto first = static_cast<std::size_t>(slot / a.topK) * hidden;
                    const float gate = tiles::codebookCell(gateMatrix, column, a.hiddenCodes + first, a.hiddenScales + first / 32u, decoder);
                    const float up = tiles::codebookCell(upMatrix, column, a.hiddenCodes + first, a.hiddenScales + first / 32u, decoder);
                    publish(slot, gate, up);
                }
            }
        });
    }

    /** @brief Routed down projections, each multiplied by its route weight. */
    template<bool SingleRow, bool FourBit>
    __device__ __forceinline__ void projectRoutedDown(const ResidentPostArgs &a, unsigned tileTotal, tiles::WaveWorker worker)
    {
        constexpr unsigned kRows = SingleRow ? 1u : tiles::kTileRows;
        const auto hidden = static_cast<unsigned>(a.read.hidden);
        const unsigned columnTiles = hidden / tiles::kLanes, lane = threadIdx.x % tiles::kLanes;
        worker.each(tileTotal * columnTiles, 0u, [&](unsigned task) {
            const auto tile = resolveRouteTile<SingleRow>(a, task / columnTiles);
            const unsigned column = task % columnTiles * tiles::kLanes + lane;
            const auto matrix = expertMatrix(tile.expert->down, hidden, a.intermediate, a.downPerPartition);
            const auto publish = [&](unsigned slot, float value) {
                a.down[static_cast<std::size_t>(slot) * hidden + column] = device_fp32_contract::multiply(a.routes.weights[slot], value);
            };
            if constexpr (FourBit)
            {
                unsigned slot[kRows];
                float value[kRows];
#pragma unroll
                for (unsigned r = 0u; r < kRows; ++r) slot[r] = tile.slot(r);
                projectFourBit<SingleRow>(matrix, column, a.activationCodes, a.activationScales, slot, tile.live, value);
#pragma unroll
                for (unsigned r = 0u; r < kRows; ++r)
                    if (r < tile.live) publish(slot[r], value[r]);
            }
            else
            {
                ::llaminar2::rocm_q8_residual::NativeDecoder decoder(a.tables);
#pragma unroll 1
                for (unsigned r = 0u; r < tile.live; ++r)
                {
                    const unsigned slot = tile.slot(r);
                    const auto first = static_cast<std::size_t>(slot) * a.intermediate;
                    publish(slot, tiles::codebookCell(matrix, column, a.activationCodes + first, a.activationScales + first / 32u, decoder));
                }
            }
        });
    }

    /** @brief The whole post-attention region of one layer. */
    template<bool SingleRow, DenseEncoding Encoding, bool FourBit>
    __global__ __launch_bounds__(rocm_detail::kThreads) void residentPostKernel(ResidentPostArgs a, ResidentTeamState *state)
    {
        const int liveRows = rocm_detail::liveRows(a.rows);
        if (liveRows <= 0 || (SingleRow && liveRows != 1)) rocm_detail::invalidDeviceState();
        const auto rows = static_cast<unsigned>(liveRows);
        __shared__ ResidentPostScratch scratch;
        __shared__ unsigned roster[2];
        const auto team = ResidentTeam::join(state, roster);
        if (!team.size)
        {
            team.leave();
            return;
        }
        const tiles::WaveWorker worker(team);
        const auto hidden = static_cast<unsigned>(a.read.hidden);
        const auto &s = a.shared;
        publishAttentionOutput<SingleRow, Encoding>(a, rows, scratch.rows, team);
        publishFeedForwardRead(a, rows, scratch, team);

        // Router scores and the shared expert's first half read the same normalized rows.
        unsigned before = projectDense<SingleRow, Encoding>(a.gate, a.read.output, hidden, rows, worker, 0u, scratch.rows,
            [&](unsigned row, unsigned expert, float value) { a.routes.logits[static_cast<std::size_t>(row) * a.experts + expert] = value; });
        const auto sharedWidth = static_cast<unsigned>(s.gate.columns);
        if (s.output)
        {
            before += projectDense<SingleRow, Encoding>(s.gate, a.read.output, hidden, rows, worker, before, scratch.rows,
                [&](unsigned row, unsigned column, float value) { s.gateRows[static_cast<std::size_t>(row) * sharedWidth + column] = value; });
            (void)projectDense<SingleRow, Encoding>(s.up, a.read.output, hidden, rows, worker, before, scratch.rows,
                [&](unsigned row, unsigned column, float value) { s.upRows[static_cast<std::size_t>(row) * sharedWidth + column] = value; });
        }
        team.sync();
        if (s.output)
            for (std::size_t i = static_cast<std::size_t>(team.rank) * blockDim.x + threadIdx.x;
                 i < static_cast<std::size_t>(rows) * sharedWidth; i += static_cast<std::size_t>(team.size) * blockDim.x)
                s.gateRows[i] = device_swiglu_contract::swigluValue(s.gateRows[i], s.upRows[i], s.operandLimit);
        post_attention::publishScoredPostAttentionRoutes(a.routes, rows, scratch.routing, team);
        if constexpr (!SingleRow) groupRoutes(a, rows, team);
        const unsigned tileTotal = SingleRow ? a.topK : tiles::uniform(a.directory[0]);

        // The shared expert's second half fills the phase of the routed first half.
        before = 0u;
        if (s.output)
            before = projectDense<SingleRow, Encoding>(s.down, s.gateRows, sharedWidth, rows, worker, 0u, scratch.rows,
                [&](unsigned row, unsigned column, float value) { s.output[static_cast<std::size_t>(row) * hidden + column] = value; });
        projectRoutedGateUp<SingleRow, FourBit>(a, tileTotal, worker, before);
        team.sync();
        projectRoutedDown<SingleRow, FourBit>(a, tileTotal, worker);
        team.sync();

        // Add the routes in router order, then the shared expert, then write the trunk.
        for (std::size_t i = static_cast<std::size_t>(team.rank) * blockDim.x + threadIdx.x;
             i < static_cast<std::size_t>(rows) * hidden; i += static_cast<std::size_t>(team.size) * blockDim.x)
        {
            const auto row = i / hidden, column = i % hidden;
            float routed = 0.0f;
#pragma unroll 1
            for (unsigned k = 0u; k < a.topK; ++k)
                routed = device_fp32_contract::add(routed, a.down[(row * a.topK + k) * hidden + column]);
            a.routed[i] = routed;
            const float combined = s.output ? __fadd_rn(s.output[i], routed) : routed;
            a.combined[i] = combined;
            rocm_detail::publishHCColumn(a.terminal, row, static_cast<int>(column), combined);
        }
        team.leave();
    }
} // namespace

struct ResidentPostProgram::Impl
{
    ResidentPostArgs args;
    NativeCooperativeKernelAdmission native;
    ResidentTeamState *team;
    unsigned grid;
};

ResidentPostProgram ResidentPostProgram::prepare(DeviceId device, const ResidentPostBinding &b,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto require = [](bool condition, const char *reason) {
        if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4 ROCm post-attention: ") + reason);
    };
    const auto same = [&](RowExtent e) { return e.rows == b.rows.rows && e.liveRows == b.rows.liveRows; };
    const bool single = b.rows.rows == 1 && !b.rows.liveRows;
    require(device.is_rocm() && b.team && b.rows.rows > 0 && (single || b.rows.liveRows), "needs one exact row or a counted bucket");
    const auto rows = static_cast<std::size_t>(b.rows.rows);
    const auto &low = b.lowRank;
    const auto &h = b.read;
    const auto &x = b.experts;
    const auto &q = b.router;
    const int width = h.hidden;
    const auto encoding = b.output.encoding;
    require(width > 0 && width % 64 == 0 && h.hc > 0 && h.hc <= 4 && !h.head && same(h.extent) && h.trunk && h.mixes && h.output &&
        h.post && h.comb && h.gain && h.scale && h.base, "feed-forward read is incomplete");
    const auto dense = [&](const DenseMatrix &m, int columns, int reduction, const char *role) {
        require(m.weights && m.columns == columns && m.reduction == reduction && columns > 0 && reduction > 0, role);
        require(m.encoding == encoding && reduction % 8 == 0 && reinterpret_cast<std::uintptr_t>(m.weights) % 16u == 0u,
            "a layer's dense projections must share one FP32, FP16 or BF16 encoding");
    };
    const auto write = [&](const HCWriteArgs &w, const float *block) {
        require(same(w.extent) && w.hc == h.hc && w.hidden == width && w.block == block && w.post && w.comb && w.trunk && w.output,
            "hyper-connection write does not follow its projection");
    };
    require(same(low.extent) && low.groups > 0 && low.rank > 0 && low.groupWidth > 0 && low.groupWidth % 8 == 0 && low.weight &&
        low.input && low.output && low.format == (encoding == DenseEncoding::FP32 ? WeightFormat::FP32 : WeightFormat::BF16) &&
        encoding != DenseEncoding::FP16 && reinterpret_cast<std::uintptr_t>(low.weight) % 16u == 0u,
        "grouped output projection must match the dense encoding");
    dense(b.output, width, low.groups * low.rank, "output projection has the wrong shape");
    write(b.attentionWrite, b.projection);
    write(b.terminal, b.combined);
    require(b.projection && h.trunk == b.attentionWrite.output && b.terminal.trunk == h.trunk && b.terminal.post == h.post &&
        b.terminal.comb == h.comb, "feed-forward branch must read the attention trunk");
    require(b.mix.weights && b.mix.encoding == DenseEncoding::FP32 && b.mix.columns == (2 + h.hc) * h.hc &&
        b.mix.reduction == h.hc * width, "feed-forward mixer has the wrong shape");
    dense(q.gate, x.count, width, "router gate has the wrong shape");
    require(x.count > 0 && x.count <= static_cast<int>(kMaxPostExperts) && q.topK > 0 && q.topK <= static_cast<int>(kMaxPostTopK) &&
        q.topK <= x.count && (q.selectionBias || q.hashTable) && (!q.hashTable || q.hashVocabulary > 0) &&
        (!(q.hashTable || q.imageBias) || q.tokenIDs) && std::isfinite(q.routeScale) && q.routeScale > 0.0f && q.ids && q.weights &&
        rows <= static_cast<std::size_t>(INT_MAX) / x.count, "router selection is incomplete");
    const auto routes = rows * q.topK, inner = static_cast<std::size_t>(x.intermediate), outer = static_cast<std::size_t>(width);
    const auto span = [&](const auto &view, std::size_t cells, const char *role) { require(view.data() && view.size() >= cells, role); };
    require(x.runtime && x.intermediate > 0 && x.intermediate % 64 == 0 && b.routed && b.combined, "experts need a runtime and whole columns");
    span(q.logits, rows * x.count, "router scratch is too small");
    span(x.hiddenCodes, rows * outer, "hidden scratch is too small");
    span(x.hiddenScales, rows * outer / 32u, "hidden scale scratch is too small");
    span(x.activationCodes, routes * inner, "activation scratch is too small");
    span(x.activationScales, routes * inner / 32u, "activation scale scratch is too small");
    span(x.down, routes * outer, "contribution scratch is too small");
    if (!single)
    {
        span(x.routes, rows * x.count, "route list scratch is too small");
        span(x.directory, 1u + x.count + routes, "route directory scratch is too small");
    }
    require(reinterpret_cast<std::uintptr_t>(x.hiddenCodes.data()) % 4u == 0u &&
        reinterpret_cast<std::uintptr_t>(x.activationCodes.data()) % 4u == 0u, "code scratch is not word aligned");
    // The serial schedule fixes how block sums are grouped; the ordinary path uses the same one.
    const auto perPartition = [&](int columns, int reduction) {
        int parts = 0;
        const int blocks = reduction / 32;
        // MXFP4 has no tuned record of its own; like the grouped prefill it follows IQ4_NL, its layout twin.
        const std::uint8_t policy = x.policyCodebook == kNativeQuantisedMXFP4Codebook ? std::uint8_t{4} : x.policyCodebook;
        require(rocmGemv_native_quantised_query_serial_m1_config_with_policy(policy, columns, reduction, &parts, nullptr) &&
            parts > 0, "expert shape has no serial schedule");
        return static_cast<unsigned>((blocks + parts - 1) / parts);
    };
    ResidentPostArgs a{.rows = b.rows, .lowRank = low, .lowRankEncoding = encoding, .output = b.output, .projection = b.projection,
        .attentionWrite = b.attentionWrite, .mix = b.mix, .read = h, .gate = q.gate,
        .routes = {{x.count, q.topK, q.selectionBias, q.hashTable, q.hashVocabulary, q.tokenIDs, q.imageBias, q.imageBase, q.imageCount},
            q.routeScale, q.logits.data(), q.ids, q.weights},
        .runtime = reinterpret_cast<const RuntimeView *>(x.runtime), .experts = static_cast<unsigned>(x.count),
        .topK = static_cast<unsigned>(q.topK), .intermediate = static_cast<unsigned>(x.intermediate),
        .gateUpPerPartition = perPartition(x.intermediate, width), .downPerPartition = perPartition(width, x.intermediate),
        .expertLimit = x.operandLimit, .hiddenCodes = x.hiddenCodes.data(), .activationCodes = x.activationCodes.data(),
        .hiddenScales = x.hiddenScales.data(), .activationScales = x.activationScales.data(), .down = x.down.data(),
        .routeLists = x.routes.data(), .directory = x.directory.data(), .tables = x.tables, .shared = {},
        .routed = b.routed, .combined = b.combined, .terminal = b.terminal};
    unsigned sharedColumns = 0u;
    if (b.shared)
    {
        const auto &s = *b.shared;
        dense(s.gate, s.gate.columns, width, "shared gate has the wrong shape");
        dense(s.up, s.gate.columns, width, "shared up has the wrong shape");
        dense(s.down, width, s.gate.columns, "shared down has the wrong shape");
        require(s.gateRows && s.upRows && s.gateRows != s.upRows && s.output && s.output != b.routed && s.output != b.combined,
            "shared expert needs its own rows");
        a.shared = s;
        sharedColumns = static_cast<unsigned>(s.gate.columns);
    }
    const bool fourBit = x.codebook == kNativeQuantisedMXFP4Codebook && width % 128 == 0 && x.intermediate % 128 == 0;
    const auto entry = [&]<bool Single, bool Four>() -> const void * {
        return encoding == DenseEncoding::FP32 ? reinterpret_cast<const void *>(residentPostKernel<Single, DenseEncoding::FP32, Four>)
                                               : reinterpret_cast<const void *>(residentPostKernel<Single, DenseEncoding::BF16, Four>);
    };
    const void *const fn = single ? (fourBit ? entry.template operator()<true, true>() : entry.template operator()<true, false>())
                                  : (fourBit ? entry.template operator()<false, true>() : entry.template operator()<false, false>());
    const auto native = ResidentTeamBoundary::prepare(device, fn, rocm_detail::kThreads, workspaceGeneration, reserve);
    // Largest phase, in groups. A single row spreads its dense columns over all lanes.
    const auto expertWaves = static_cast<std::size_t>(std::min<std::size_t>(routes, x.count + routes / tiles::kTileRows)) * outer / tiles::kLanes;
    const auto denseWaves = single ? outer / 2u
        : static_cast<std::size_t>(tiles::tileCount(static_cast<unsigned>(rows), tiles::kTileRows)) * (outer + 2u * sharedColumns) / tiles::kLanes;
    const auto work = std::max({expertWaves / tiles::kWaves, denseWaves / tiles::kWaves, rows * b.mix.columns, std::size_t{1}});
    return ResidentPostProgram(std::make_shared<const Impl>(Impl{a, native, b.team,
        static_cast<unsigned>(std::min<std::size_t>(work, native.maximumGrid()))}));
}

void ResidentPostProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    auto args = impl_->args;
    auto *team = impl_->team;
    void *params[]{&args, &team};
    ResidentTeamBoundary::launch(impl_->native, params, impl_->grid, stream, workspaceGeneration);
}
} // namespace llaminar2::deepseek4::rocm
