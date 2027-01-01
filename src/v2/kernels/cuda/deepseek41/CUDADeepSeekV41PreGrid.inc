/**
 * @file CUDADeepSeekV41PreGrid.inc
 * @brief Dense products of every wave, for one geometry. Each including translation unit compiles the grids of one geometry.
 */
#include "CUDADeepSeekV41GridProgram.cuh"
#include "CUDADeepSeekV41PreGrid.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
namespace
{
template <class G> PreGridImage preGridImage(const PreGridArguments &a)
{
    PreGridImage image{.a = a};
    const auto wave = [&](PreWave w) -> DenseTask(&)[kDensePerWave] { return image.dense[static_cast<int>(w)]; };
    if (a.kind == PreGridKind::Head) return image;
    const int low = a.outputGroups * G::outputRank, width = a.heads * G::headDim;
    wave(PreWave::EngramProject)[0] = denseTask(a.engram, a.engramRows, G::engramInputs, a.engramProjected, (kStreams + 1) * G::hidden, RowSet::Inputs);
    auto &read = wave(PreWave::ProjectRead);
    read[0] = denseTask(a.queryDown, a.normalized, G::hidden, a.queryLow, G::queryRank);
    read[1] = denseTask(a.windowKV, a.normalized, G::hidden, a.kv, G::headDim, RowSet::Inputs);
    read[2] = denseTask(a.compressorKV, a.normalized, G::hidden, a.compressorKVRow, G::headDim, RowSet::Inputs);
    read[3] = denseTask(a.compressorScore, a.normalized, G::hidden, a.compressorScoreRow, G::headDim, RowSet::Inputs);
    read[4] = denseTask(a.indexWeights, a.normalized, G::hidden, a.indexWeightRow, G::indexHeads);
    auto &query = wave(PreWave::ProjectQuery);
    query[0] = denseTask(a.queryUp, a.queryLow, G::queryRank, a.query, width);
    query[1] = denseTask(a.indexQuery, a.queryLow, G::queryRank, a.indexQueryRow, G::indexHeads * G::indexDim);
    // Behind the open group of a decode step the latent is stale; its key is computed but never stored.
    query[2] = denseTask(a.indexKey, a.latent, G::headDim, a.indexKeyRow, G::indexDim, RowSet::Groups);
    wave(PreWave::OutputDown)[0] = denseTask(a.outputDown, a.attended, width / a.outputGroups, a.outputLow, low, RowSet::Queries, G::outputRank);
    wave(PreWave::OutputUp)[0] = denseTask(a.outputUp, a.outputLow, low, a.output, G::hidden);
    return image;
}

template <class G> std::unique_ptr<const IGridProgram> preGridProgram(DeviceId device, const PreGridArguments &a)
{
    // A card computes whole output groups and the heads that they read.
    if (a.kind != PreGridKind::Head && (a.outputGroups <= 0 || a.outputGroups > G::outputGroups || a.heads * G::outputGroups != a.outputGroups * G::heads))
        throw std::invalid_argument("DeepSeek-V4.1 grid: " + std::to_string(a.heads) + " heads with " + std::to_string(a.outputGroups) + " output groups are no part of the model");
    const auto image = preGridImage<G>(a);
    const auto make = [&]<PreGridKind Kind, bool Engram>() -> std::unique_ptr<const IGridProgram> {
        const bool chunk = a.extents.chunk;
        return std::make_unique<const CooperativeGrid<PreGridImage>>(device,
                                                                     chunk     ? &deepSeekV41PreGrid<G, Kind, Engram, true, false>
                                                                     : a.times ? &deepSeekV41PreGrid<G, Kind, Engram, false, true>
                                                                               : &deepSeekV41PreGrid<G, Kind, Engram, false, false>,
                                                                     chunk ? sizeof(PreScratch<G, true>) : sizeof(PreScratch<G, false>), image,
                                                                     chunk ? denseWork<true>(image.dense, preRowTiles<G, Kind == PreGridKind::Head>(a)) : denseWork<false>(image.dense, preRowTiles<G, Kind == PreGridKind::Head>(a)));
    };
    switch (a.kind)
    {
    case PreGridKind::Window: return a.engram ? make.template operator()<PreGridKind::Window, true>() : make.template operator()<PreGridKind::Window, false>();
    case PreGridKind::Source: return a.engram ? make.template operator()<PreGridKind::Source, true>() : make.template operator()<PreGridKind::Source, false>();
    case PreGridKind::Select:
        if (!a.engram) return make.template operator()<PreGridKind::Select, false>();
        break;
    case PreGridKind::Reuse: return a.engram ? make.template operator()<PreGridKind::Reuse, true>() : make.template operator()<PreGridKind::Reuse, false>();
    case PreGridKind::Head: return make.template operator()<PreGridKind::Head, false>();
    }
    throw std::invalid_argument("DeepSeek-V4.1 grid: no selecting layer behind the last KV source reads the n-gram table");
}
} // namespace
} // namespace llaminar2::deepseek41::cuda_grid
