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
    constexpr int kLow = G::outputGroups * G::outputRank, kWidth = G::heads * G::headDim;
    wave(PreWave::EngramProject)[0] = denseTask(a.engram, a.engramRows, G::engramInputs, a.engramProjected, (kStreams + 1) * G::hidden, RowSet::Inputs);
    auto &read = wave(PreWave::ProjectRead);
    read[0] = denseTask(a.queryDown, a.normalized, G::hidden, a.queryLow, G::queryRank);
    read[1] = denseTask(a.windowKV, a.normalized, G::hidden, a.kv, G::headDim, RowSet::Inputs);
    read[2] = denseTask(a.compressorKV, a.normalized, G::hidden, a.compressorKVRow, G::headDim, RowSet::Inputs);
    read[3] = denseTask(a.compressorScore, a.normalized, G::hidden, a.compressorScoreRow, G::headDim, RowSet::Inputs);
    read[4] = denseTask(a.indexWeights, a.normalized, G::hidden, a.indexWeightRow, G::indexHeads);
    auto &query = wave(PreWave::ProjectQuery);
    query[0] = denseTask(a.queryUp, a.queryLow, G::queryRank, a.query, kWidth);
    query[1] = denseTask(a.indexQuery, a.queryLow, G::queryRank, a.indexQueryRow, G::indexHeads * G::indexDim);
    // Behind the open group of a decode step the latent is stale; its key is computed but never stored.
    query[2] = denseTask(a.indexKey, a.latent, G::headDim, a.indexKeyRow, G::indexDim, RowSet::Groups);
    wave(PreWave::OutputDown)[0] = denseTask(a.outputDown, a.attended, kWidth / G::outputGroups, a.outputLow, kLow, RowSet::Queries, G::outputRank);
    wave(PreWave::OutputUp)[0] = denseTask(a.outputUp, a.outputLow, kLow, a.output, G::hidden);
    return image;
}

template <class G> std::unique_ptr<const IGridProgram> preGridProgram(DeviceId device, const PreGridArguments &a)
{
    const auto image = preGridImage<G>(a);
    const auto make = [&]<PreGridKind Kind, bool Engram>() -> std::unique_ptr<const IGridProgram> {
        const bool chunk = a.extents.chunk;
        return std::make_unique<const CooperativeGrid<PreGridImage>>(device, chunk ? &deepSeekV41PreGrid<G, Kind, Engram, true> : &deepSeekV41PreGrid<G, Kind, Engram, false>,
                                                                     chunk ? sizeof(PreScratch<G, true>) : sizeof(PreScratch<G, false>), image,
                                                                     chunk ? denseWork<true>(image.dense, kPreRowTiles<G, Kind == PreGridKind::Head>) : denseWork<false>(image.dense, kPreRowTiles<G, Kind == PreGridKind::Head>));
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
