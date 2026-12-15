/**
 * @file Test__CUDAQwenSparseAttention.cpp
 * @brief CUDA retained-graph QSA correctness, sparse-read accounting, and profiling.
 *
 * The common conformance fixture exercises production launch entrypoints; the
 * explicit backend mappings preserve native stream and graph types.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/cuda/attention/CUDAQwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseBoundedSelection.h"
extern "C" bool cuda_convert_tensor_to_q8_1_hadamard(
    const void *, llaminar2::TensorType, llaminar2::Q8_1Block *, int, int, int, std::uint8_t, int, cudaStream_t);
extern "C" bool cudaOps_rope_populate_inv_freq(float *,int,float,int,cudaStream_t);
extern "C" bool cudaOps_rope_fp32_decode_v3(float *,float *,const float *,int,int,int,int,int,int,cudaStream_t);
#define QSA_APPLY_ROPE cudaOps_rope_fp32_decode_v3
#define QSA_POPULATE_ROPE cudaOps_rope_populate_inv_freq
#define QSA_CUDA_RUNTIME 1
#define QSA_RT(name) cuda##name
#define QSA_STREAM cudaStream_t
#define QSA_GRAPH cudaGraph_t
#define QSA_EXEC cudaGraphExec_t
#define QSA_EVENT cudaEvent_t
#define QSA_INDEXER llaminar2::qwen4exp::cudaQwenSparseIndexer
#define QSA_ATTENTION llaminar2::qwen4exp::cudaQwenSparseAttention
#define QSA_COMMIT llaminar2::qwen4exp::cudaQwenSparseCommitPartial
#define QSA_PREPARE llaminar2::qwen4exp::cudaQwenSparsePrepareReplay
#define QSA_TRANSFER llaminar2::qwen4exp::cudaQwenStateTransfer
#define QSA_SUITE CUDAQwenSparseAttention
#include "../qwen4exp/QwenSparseDeviceTest.h"

#include "../qwen4exp/QwenSparseObservationCUDAAdapter.h"
#include "../qwen4exp/QwenSparseObservationPerfTest.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace llaminar2::qwen4exp::CUDAQwenSparseAttention
{
namespace
{
struct LocalCudaCapGraph final
{
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    explicit LocalCudaCapGraph(cudaStream_t s) : stream(s) {}
    ~LocalCudaCapGraph()
    {
        if (stream) (void)cudaStreamSynchronize(stream);
        if (exec) (void)cudaGraphExecDestroy(exec);
        if (graph) (void)cudaGraphDestroy(graph);
    }
    void launch() const
    {
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
    }
};

void assertZeroLocalMemory(cudaGraph_t graph, const char *label, std::size_t allowPrepareStackBytes = 0u)
{
    std::size_t n = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n));
    ASSERT_GT(n, 0u) << label;
    std::vector<cudaGraphNode_t> nodes(n);
    check(cudaGraphGetNodes(graph, nodes.data(), &n));
    for (cudaGraphNode_t node : nodes)
    {
        cudaGraphNodeType type{};
        check(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel)
            continue;
        cudaKernelNodeParams kp{};
        check(cudaGraphKernelNodeGetParams(node, &kp));
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, kp.func));
        // Under -rdc=true, preparePools calls libdevice sincosf/powf (32B call stack, 0B register spills).
        // All scorer, selector, and attention kernels must have strictly 0B local/stack bytes.
        const char *fnName = nullptr;
        const bool isPrepare =
            (allowPrepareStackBytes > 0u) &&
            (cudaFuncGetName(&fnName, kp.func) == cudaSuccess) && fnName != nullptr &&
            (std::strstr(fnName, "preparePools") != nullptr ||
             std::strstr(fnName, "prepareQueries") != nullptr);
        ASSERT_LE(attr.localSizeBytes, isPrepare ? allowPrepareStackBytes : 0u)
            << label << " kernel " << (fnName ? fnName : "<unknown>") << " has local/private spills!";
    }
}

void hostRefFP16AttentionRow(
    const observation115::Inputs &in,
    const std::vector<float> &hostGate,
    const std::vector<std::int32_t> &sel,
    const std::vector<std::int32_t> &cnt,
    int row,
    int qStart,
    int qHeads,
    int kvStart,
    int kvHeads,
    int origin,
    int capacity,
    std::vector<float> &refOut)
{
    refOut.assign(std::size_t(qHeads) * 256u, 0.0f);
    const int total = cnt[row];
    const auto *indices = sel.data() + std::size_t(row) * QwenSparseSelected;
    for (int h = 0; h < qHeads; ++h)
    {
        const int kvHead = (qStart + h) / 12 - kvStart;
        const float *qPtr = in.host_query.data() + (std::size_t(row) * qHeads + h) * 256u;
        std::vector<double> scores(static_cast<std::size_t>(total), 0.0);
        double maxS = -1e300;
        for (int t = 0; t < total; ++t)
        {
            const int phys = (origin + indices[t]) % capacity;
            const std::uint16_t *kPtr = in.host_keys.data() + (std::size_t(phys) * kvHeads + kvHead) * 256u;
            double dot = 0.0;
            for (int d = 0; d < 256; ++d)
                dot += double(qPtr[d]) * 0.0625 * double(detail::decodeHalf(kPtr[d]));
            scores[t] = dot;
            if (dot > maxS) maxS = dot;
        }
        double denom = 0.0;
        std::vector<double> acc(256u, 0.0);
        for (int t = 0; t < total; ++t)
        {
            const double w = std::exp(scores[t] - maxS);
            denom += w;
            const int phys = (origin + indices[t]) % capacity;
            const std::uint16_t *vPtr = in.host_values.data() + (std::size_t(phys) * kvHeads + kvHead) * 256u;
            for (int d = 0; d < 256; ++d)
                acc[d] += w * double(detail::decodeHalf(vPtr[d]));
        }
        for (int d = 0; d < 256; ++d)
        {
            double val = acc[d] / denom;
            if (!hostGate.empty())
            {
                const double g = double(hostGate[(std::size_t(row) * qHeads + h) * 256u + d]);
                val *= 1.0 / (1.0 + std::exp(-g));
            }
            refOut[std::size_t(h) * 256u + d] = static_cast<float>(val);
        }
    }
}
} // namespace

/**
 * @test Bit-exact replay of CUDA multi-row tiled scorePools (Tiled32, Tiled16, SingleRow)
 *       across partial buckets, empty live=0, v=2051->2052 straddle, odd block_capacity,
 *       and the Layer-47 0x40e74af7 0.9043-ULP tie witness (0 differing bits).
 */
TEST(CUDAQwenSparseAttention, TiledScorePoolsAndBoundedSelectionBitExactReplay)
{
    auto exactCpuScore = [](const float *q4x128, const float *k128) -> float {
        float score = 0.0f;
        for (int head = 0; head < 4; ++head)
        {
            const float *qh = q4x128 + head * 128;
            float lane_val[32];
            for (int lane = 0; lane < 32; ++lane)
            {
                float v = 0.0f;
                for (int d = lane; d < 128; d += 32)
                    v = std::fmaf(qh[d], k128[d], v);
                lane_val[lane] = v;
            }
            for (int dist = 16; dist > 0; dist /= 2)
                for (int lane = 0; lane < dist; ++lane)
                    lane_val[lane] = lane_val[lane] + lane_val[lane + dist];
            score += std::fmaxf(0.0f, lane_val[0]);
        }
        return score * 0.08838834764831844055f;
    };

    const std::uint32_t poisonScoreBits = 0xa5a5a5a5u;
    float poisonScoreF = 0.0f;
    std::memcpy(&poisonScoreF, &poisonScoreBits, sizeof(float));

    struct CaseSpec
    {
        const char *name;
        int rowCap;
        int prefix;
        int cap;
        QwenSparsePoolSelection policy;
        QwenSparseQueryDemand demand;
        bool terminalOnly;
        std::vector<int> liveSequence;
    };
    const std::vector<CaseSpec> cases = {
        {"SingleRow_16K_OddCap", 1, 16387, 16388, QwenSparsePoolSelection::Bounded1024_1024, QwenSparseQueryDemand::AllLive, false, {1, 0, 1}},
        {"Tiled16_M8_16K",       8, 16376, 16384, QwenSparsePoolSelection::Bounded1024_1024, QwenSparseQueryDemand::AllLive, false, {8, 3, 0}},
        {"Tiled16_M16_Straddle",16,  2044, 16384, QwenSparsePoolSelection::Bounded1024_1024, QwenSparseQueryDemand::RankingOnly, false, {16, 5}},
        {"Tiled32_M64_Replay",  64,  4032,  4096, QwenSparsePoolSelection::Bounded512_512,   QwenSparseQueryDemand::AllLive, false, {64, 17, 0, 64}},
        {"Tiled32_M64_Straddle",64,  2020,  4096, QwenSparsePoolSelection::Bounded256_512,   QwenSparseQueryDemand::RankingOnly, false, {64, 33}},
        {"TermOnly_M64_16K",    64, 16320, 16384, QwenSparsePoolSelection::Bounded512_512,   QwenSparseQueryDemand::AllLive, true,  {64, 19}},
    };

    for (const auto &cs : cases)
    {
        Fixture f(cs.rowCap, cs.prefix, cs.cap, QwenSparseScalar::FP32);
        auto idx = f.indexer;
        idx.pool_selection = cs.policy;
        idx.query_demand = cs.demand;
        idx.terminal_row_only = cs.terminalOnly;
        const int blocks = idx.block_capacity;

        LocalCudaCapGraph capG(f.stream);
        check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseIndexer(idx, f.stream);
        check(cudaStreamEndCapture(f.stream, &capG.graph));
        assertZeroLocalMemory(capG.graph, cs.name, /*allowPrepareStackBytes=*/32u);
        check(cudaGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

        for (const int live : cs.liveSequence)
        {
            const std::vector<float> scorePoison(std::size_t(cs.rowCap) * blocks, poisonScoreF);
            const std::vector<std::int32_t> selPoison(std::size_t(cs.rowCap) * QwenSparseSelected, -77);
            f.scores.upload(scorePoison.data(), f.stream);
            f.selected.upload(selPoison.data(), f.stream);
            f.replay = {cs.prefix, live, 0};
            f.state.upload(&f.replay, f.stream);
            check(cudaStreamSynchronize(f.stream));

            capG.launch();
            const auto prepQ = f.prepared.download(f.stream);
            const auto pools = f.pools.download(f.stream);
            const auto scores = f.scores.download(f.stream);
            const auto sel = f.selected.download(f.stream);
            const auto cnt = f.count.download(f.stream);

            const int rowBegin = (cs.terminalOnly && live > 0) ? (live - 1) : 0;
            const int rowEnd = (cs.terminalOnly && live > 0) ? live : cs.rowCap;
            for (int row = rowBegin; row < rowEnd; ++row)
            {
                if (row >= live)
                {
                    if (!cs.terminalOnly) ASSERT_EQ(cnt[row], 0) << cs.name << " row=" << row;
                    for (int b = 0; b < blocks; ++b)
                        ASSERT_EQ(detail::floatBits(scores[std::size_t(row) * blocks + b]), poisonScoreBits)
                            << cs.name << " inactive row=" << row << " b=" << b;
                    continue;
                }
                const int visible = cs.prefix + row + 1;
                const int rowBlocks = visible / 4;
                if (rowBlocks <= QwenSparseBlocks)
                {
                    ASSERT_EQ(cnt[row], visible) << cs.name << " row=" << row;
                    for (int t = 0; t < visible; ++t)
                        ASSERT_EQ(sel[std::size_t(row) * QwenSparseSelected + t], t);
                    for (int b = 0; b < blocks; ++b)
                        ASSERT_EQ(detail::floatBits(scores[std::size_t(row) * blocks + b]), poisonScoreBits);
                    continue;
                }
                std::vector<float> cpuScores(rowBlocks);
                for (int b = 0; b < rowBlocks; ++b)
                {
                    cpuScores[b] = exactCpuScore(
                        prepQ.data() + std::size_t(row) * 512,
                        pools.data() + std::size_t(b) * 128);
                    ASSERT_EQ(detail::floatBits(scores[std::size_t(row) * blocks + b]), detail::floatBits(cpuScores[b]))
                        << cs.name << " live=" << live << " row=" << row << " b=" << b;
                }
                for (int b = rowBlocks; b < blocks; ++b)
                    ASSERT_EQ(detail::floatBits(scores[std::size_t(row) * blocks + b]), poisonScoreBits);

                std::vector<std::int32_t> expectedPools(QwenSparseBlocks);
                ASSERT_TRUE((bounded_selection::selectScalar<512, 512>(
                    cpuScores.data(), rowBlocks, expectedPools.data(), nullptr)));
                const int expCnt = 2048 + visible % 4;
                ASSERT_EQ(cnt[row], expCnt) << cs.name << " row=" << row;
                for (int i = 0; i < QwenSparseBlocks; ++i)
                    for (int m = 0; m < 4; ++m)
                        ASSERT_EQ(sel[std::size_t(row) * QwenSparseSelected + i * 4 + m], expectedPools[i] * 4 + m);
                for (int t = 0; t < visible % 4; ++t)
                    ASSERT_EQ(sel[std::size_t(row) * QwenSparseSelected + 2048 + t], rowBlocks * 4 + t);
                for (int t = expCnt; t < QwenSparseSelected; ++t)
                    ASSERT_EQ(sel[std::size_t(row) * QwenSparseSelected + t], -77);
            }
        }
    }

    // Layer-47 0x40e74af7 0.9043-ULP tie witness across SingleRow (M=1), Tiled16 (M=8), Tiled32 (M=64).
    for (const int rowCap : {1, 8, 64})
    {
        constexpr int cap = 16384;
        const int prefix = cap - rowCap;
        const int blocks = cap / 4;
        Fixture f(rowCap, prefix, cap, QwenSparseScalar::FP32);
        std::vector<float> hQ(std::size_t(rowCap) * 512, 0.0f);
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        const float x = 81.77436828613281f;
        const float d = static_cast<float>(4.3120617388e-7 / (2.0 * 0.08838834764831844055));
        for (int r = 0; r < rowCap; ++r)
        {
            hQ[std::size_t(r) * 512 + 0] = 1.0f;
            hQ[std::size_t(r) * 512 + 32] = 1.0f;
        }
        for (int b = 0; b < 511; ++b)
            hPools[std::size_t(b) * 128 + 0] = 200.0f;
        constexpr int lowId = 600, highId = 3500;
        hPools[std::size_t(lowId) * 128 + 0] = x;
        hPools[std::size_t(lowId) * 128 + 32] = -d;
        hPools[std::size_t(highId) * 128 + 0] = x;
        hPools[std::size_t(highId) * 128 + 32] = +d;

        std::vector<float> qNormExact(128, 0.125f);
        constexpr int posCap = cap + 64;
        std::vector<float> hCos(std::size_t(posCap) * 32, 1.0f);
        std::vector<float> hSin(std::size_t(posCap) * 32, 0.0f);
        Buffer<float> dCos(hCos.size()), dSin(hSin.size());
        dCos.upload(hCos.data(), f.stream);
        dSin.upload(hSin.data(), f.stream);
        f.query.upload(hQ.data(), f.stream);
        f.query_norm.upload(qNormExact.data(), f.stream);
        f.pools.upload(hPools.data(), f.stream);
        check(cudaStreamSynchronize(f.stream));

        auto idx = f.indexer;
        idx.norm_epsilon = 1e-30f;
        idx.rotary_source = QwenSparseRotarySource::TablePlanes;
        idx.cosine = dCos.data;
        idx.sine = dSin.data;
        idx.position_capacity = posCap;
        idx.pool_selection = rowCap <= 16 ? QwenSparsePoolSelection::Bounded1024_1024
                                          : QwenSparsePoolSelection::Bounded512_512;
        idx.query_demand = QwenSparseQueryDemand::AllLive;
        cudaQwenSparseIndexer(idx, f.stream);
        check(cudaStreamSynchronize(f.stream));

        const auto scores = f.scores.download(f.stream);
        const auto sel = f.selected.download(f.stream);
        for (int r = 0; r < rowCap; ++r)
        {
            ASSERT_EQ(detail::floatBits(scores[std::size_t(r) * blocks + lowId]), 0x40e74af7u) << "M=" << rowCap;
            ASSERT_EQ(detail::floatBits(scores[std::size_t(r) * blocks + highId]), 0x40e74af7u) << "M=" << rowCap;
            bool foundLow = false, foundHigh = false;
            for (int i = 0; i < QwenSparseBlocks; ++i)
            {
                const int pid = sel[std::size_t(r) * QwenSparseSelected + i * 4] / 4;
                if (pid == lowId) foundLow = true;
                if (pid == highId) foundHigh = true;
            }
            ASSERT_TRUE(foundLow) << "M=" << rowCap << " r=" << r;
            ASSERT_FALSE(foundHigh) << "M=" << rowCap << " r=" << r;
        }
    }
}

/**
 * @test Bit-exact replay of single-launch fused ProvenNoRanking (`cudaQwenSparseIndexerProvenNoRankingFused`).
 */
TEST(CUDAQwenSparseAttention, ProvenNoRankingFusedBitExactReplay)
{
    struct Spec
    {
        const char *name;
        int rowCap, prefix, cap;
        QwenSparseScalar repr;
        int rotaryDim;
        bool analytic, terminalOnly;
        std::vector<int> liveSeq;
    };
    const std::vector<Spec> specs = {
        {"M1_N595_FP32_R64",     1,  594, 2048, QwenSparseScalar::FP32,  64, true,  false, {1, 0, 1}},
        {"M8_N2048_FP32_R64",    8, 2040, 2048, QwenSparseScalar::FP32,  64, true,  false, {8, 3, 0, 8}},
        {"M8_N2051_FP16_R64",    8, 2043, 2051, QwenSparseScalar::FP16,  64, false, false, {8, 5, 0}},
        {"M16_N2048_BF16_R32",  16, 2032, 2048, QwenSparseScalar::BF16,  32, false, false, {16, 7}},
        {"M16_N2048_FP32_R128", 16, 2032, 2048, QwenSparseScalar::FP32, 128, false, false, {16, 4}},
        {"M64_N2048_TermOnly",  64, 1984, 2048, QwenSparseScalar::FP32,  64, true,  true,  {64, 17, 0, 64}},
    };

    for (const auto &sp : specs)
    {
        Fixture ref(sp.rowCap, sp.prefix, sp.cap, sp.repr);
        Fixture fus(sp.rowCap, sp.prefix, sp.cap, sp.repr);
        Buffer<QwenSparseSelectionObservation> refObs(sp.rowCap), fusObs(sp.rowCap);

        auto configure = [&](Fixture &fx, QwenSparseSelectionObservation *obsPtr) {
            auto idx = fx.indexer;
            idx.query = nullptr;
            idx.query_norm = nullptr;
            idx.prepared_query = nullptr;
            idx.scores = nullptr;
            idx.query_demand = QwenSparseQueryDemand::ProvenNoRanking;
            idx.pool_selection = sp.rowCap <= 16 ? QwenSparsePoolSelection::Bounded1024_1024
                                                 : QwenSparsePoolSelection::Bounded512_512;
            idx.rotary_dim = sp.rotaryDim;
            idx.terminal_row_only = sp.terminalOnly;
            idx.selection_observations = obsPtr;
            if (sp.analytic)
            {
                idx.rotary_source = QwenSparseRotarySource::AnalyticTheta;
                idx.rope_theta = 10000000.0f;
                idx.inverse_frequencies = makeQwenSparsePowerFrequencies(idx.rope_theta, sp.rotaryDim);
                idx.cosine = nullptr;
                idx.sine = nullptr;
            }
            return idx;
        };

        auto refIdx = configure(ref, refObs.data);
        auto fusIdx = configure(fus, fusObs.data);
        std::vector<float> hCos(std::size_t(refIdx.position_capacity) * (sp.rotaryDim / 2), 0.75f);
        std::vector<float> hSin(std::size_t(refIdx.position_capacity) * (sp.rotaryDim / 2), 0.25f);
        Buffer<float> dCosRef(hCos.size()), dSinRef(hSin.size()), dCosFus(hCos.size()), dSinFus(hSin.size());
        if (!sp.analytic && sp.rotaryDim != 64)
        {
            dCosRef.upload(hCos.data(), ref.stream);
            dSinRef.upload(hSin.data(), ref.stream);
            dCosFus.upload(hCos.data(), fus.stream);
            dSinFus.upload(hSin.data(), fus.stream);
            refIdx.cosine = dCosRef.data; refIdx.sine = dSinRef.data;
            fusIdx.cosine = dCosFus.data; fusIdx.sine = dSinFus.data;
        }

        LocalCudaCapGraph capFus(fus.stream);
        check(cudaStreamBeginCapture(fus.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseIndexerProvenNoRankingFused(fusIdx, fus.stream);
        check(cudaStreamEndCapture(fus.stream, &capFus.graph));
        std::size_t nodeCount = 0;
        check(cudaGraphGetNodes(capFus.graph, nullptr, &nodeCount));
        ASSERT_EQ(nodeCount, 1u) << sp.name;
        assertZeroLocalMemory(capFus.graph, sp.name, /*allowPrepareStackBytes=*/32u);
        check(cudaGraphInstantiate(&capFus.exec, capFus.graph, nullptr, nullptr, 0));

        const std::vector<float> poolPoison(ref.pools.size, -71.0f);
        const std::vector<std::int32_t> selPoison(ref.selected.size, -77);
        const std::vector<std::int32_t> cntPoison(ref.count.size, -99);
        for (const int live : sp.liveSeq)
        {
            ref.pools.upload(poolPoison.data(), ref.stream);
            ref.selected.upload(selPoison.data(), ref.stream);
            ref.count.upload(cntPoison.data(), ref.stream);
            fus.pools.upload(poolPoison.data(), fus.stream);
            fus.selected.upload(selPoison.data(), fus.stream);
            fus.count.upload(cntPoison.data(), fus.stream);
            ref.replay = {sp.prefix, live, 17};
            fus.replay = {sp.prefix, live, 17};
            ref.state.upload(&ref.replay, ref.stream);
            fus.state.upload(&fus.replay, fus.stream);
            check(cudaStreamSynchronize(ref.stream));
            check(cudaStreamSynchronize(fus.stream));

            cudaQwenSparseIndexer(refIdx, ref.stream);
            check(cudaStreamSynchronize(ref.stream));
            capFus.launch();

            const auto pRef = ref.pools.download(ref.stream), pFus = fus.pools.download(fus.stream);
            const auto sRef = ref.selected.download(ref.stream), sFus = fus.selected.download(fus.stream);
            const auto cRef = ref.count.download(ref.stream), cFus = fus.count.download(fus.stream);
            ASSERT_EQ(std::memcmp(pRef.data(), pFus.data(), pRef.size() * sizeof(float)), 0) << sp.name;
            ASSERT_EQ(std::memcmp(sRef.data(), sFus.data(), sRef.size() * sizeof(std::int32_t)), 0) << sp.name;
            ASSERT_EQ(std::memcmp(cRef.data(), cFus.data(), cRef.size() * sizeof(std::int32_t)), 0) << sp.name;
        }
    }
}

/**
 * @test Full 12-head shared-KV virtual-33 producer (`cudaQwenSparseFP16AttentionG12`) preserves
 *       0 differing bits on `gpu_partials`, `observations`, and `output` across TP1/TP2 and
 *       unaligned head slices, ring wrap, dirty poison, and dynamic shrinking/empty replays.
 */
TEST(CUDAQwenSparseAttention, FP16Virtual33G12BitExactReplay)
{
    using observation115::Inputs;
    struct SliceSpec { int first; int heads; int rows; int cap; };
    const SliceSpec specs[] = {
        {0, 24, 8, 4096},
        {0, 24, 16, 4096},
        {0, 12, 8, 4096},
        {5,  7, 4, 4096},
        {1, 15, 6, 4096},
        {11, 13, 5, 4096},
    };
    for (const auto &sp : specs)
    {
        SCOPED_TRACE(::testing::Message() << "first=" << sp.first << " heads=" << sp.heads << " rows=" << sp.rows);
        const int firstKV = sp.first / 12;
        const int kvCount = (sp.first + sp.heads - 1) / 12 - firstKV + 1;
        Fixture f(sp.rows, 2050, sp.cap, QwenSparseScalar::FP16);
        Inputs input(f, sp.first, sp.heads, firstKV, kvCount);
        auto base = input.base();
        base.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        base.kv.logical_view = {.logical_row_origin = 4095, .physical_row_capacity = f.capacity};
        base.kv.row_parameters = nullptr;
        base.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33;

        Buffer<QwenSparseAttentionPartial> refParts(std::size_t(sp.rows) * sp.heads * 33);
        Buffer<QwenSparseAttentionPartial> g12Parts(std::size_t(sp.rows) * sp.heads * 33);
        Buffer<QwenSparseAttentionObservation> refObs(std::size_t(sp.rows) * sp.heads);
        Buffer<QwenSparseAttentionObservation> g12Obs(std::size_t(sp.rows) * sp.heads);
        Buffer<float> refOut(std::size_t(sp.rows) * sp.heads * 256);
        Buffer<float> g12Out(std::size_t(sp.rows) * sp.heads * 256);

        auto refArgs = base;
        refArgs.gpu_partials = refParts.data;
        refArgs.observations = refObs.data;
        refArgs.output = refOut.data;
        auto g12Args = base;
        g12Args.gpu_partials = g12Parts.data;
        g12Args.observations = g12Obs.data;
        g12Args.output = g12Out.data;

        LocalCudaCapGraph capRef(f.stream), capG12(f.stream);
        check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseAttention(refArgs, f.stream);
        check(cudaStreamEndCapture(f.stream, &capRef.graph));
        assertZeroLocalMemory(capRef.graph, "Virtual33_Default");
        check(cudaGraphInstantiate(&capRef.exec, capRef.graph, nullptr, nullptr, 0));

        check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseFP16AttentionG12(g12Args, f.stream);
        check(cudaStreamEndCapture(f.stream, &capG12.graph));
        assertZeroLocalMemory(capG12.graph, "Virtual33_G12");
        check(cudaGraphInstantiate(&capG12.exec, capG12.graph, nullptr, nullptr, 0));

        std::vector<QwenSparseAttentionPartial> partPoison(refParts.size);
        std::memset(partPoison.data(), 0x5A, partPoison.size() * sizeof(QwenSparseAttentionPartial));
        std::vector<QwenSparseAttentionObservation> obsZero(refObs.size);
        std::memset(obsZero.data(), 0, obsZero.size() * sizeof(QwenSparseAttentionObservation));
        const std::vector<float> outPoison(refOut.size, -37.25f);
        for (const auto [prefix, live] : {
                 std::pair{2050, sp.rows}, std::pair{595, sp.rows}, std::pair{2048, sp.rows},
                 std::pair{3000, sp.rows}, std::pair{3000, std::min(sp.rows, 3)},
                 std::pair{0, 0}, std::pair{2051, sp.rows}})
        {
            SCOPED_TRACE(::testing::Message() << "prefix=" << prefix << " live=" << live);
            refParts.upload(partPoison.data(), f.stream);
            g12Parts.upload(partPoison.data(), f.stream);
            refObs.upload(obsZero.data(), f.stream);
            g12Obs.upload(obsZero.data(), f.stream);
            refOut.upload(outPoison.data(), f.stream);
            g12Out.upload(outPoison.data(), f.stream);
            const auto counts = observation115::publish(
                f, prefix, live, observation115::SelectedDistribution::CausalSpread512Groups);

            capRef.launch();
            capG12.launch();

            const auto hpRef = refParts.download(f.stream), hpG12 = g12Parts.download(f.stream);
            const auto hoRef = refObs.download(f.stream), hoG12 = g12Obs.download(f.stream);
            const auto hyRef = refOut.download(f.stream), hyG12 = g12Out.download(f.stream);
            ASSERT_EQ(std::memcmp(hpRef.data(), hpG12.data(), hpRef.size() * sizeof(QwenSparseAttentionPartial)), 0);
            for (std::size_t i = 0; i < hoRef.size(); ++i)
            {
                ASSERT_EQ(hoRef[i].key_elements, hoG12[i].key_elements) << "obs " << i;
                ASSERT_EQ(hoRef[i].value_elements, hoG12[i].value_elements) << "obs " << i;
                ASSERT_EQ(hoRef[i].selected_tokens, hoG12[i].selected_tokens) << "obs " << i;
            }
            ASSERT_EQ(std::memcmp(hyRef.data(), hyG12.data(), hyRef.size() * sizeof(float)), 0);

            if (live > 0)
            {
                // Spot-check row 0 against FP64 reference!
                std::vector<std::int32_t> hSel = f.selected.download(f.stream);
                std::vector<float> refRow;
                hostRefFP16AttentionRow(
                    input, {}, hSel, counts, 0, sp.first, sp.heads, firstKV, kvCount, 4095, f.capacity, refRow);
                for (std::size_t i = 0; i < refRow.size(); ++i)
                {
                    ASSERT_TRUE(std::isfinite(hyG12[i]));
                    ASSERT_NEAR(hyG12[i], refRow[i], 2e-3f) << "idx=" << i;
                }
            }
        }
    }
}

/**
 * @test SM80+ Tensor Core 1-row/CTA proven-sparse FA2 (`selectedAttentionFP16PrefillFA2Sparse1RowTC`):
 *       1) Proves NO unsound -40.0f cutoff (exact -41 witness `0x1ee6a405`, extreme `-1000` cold tile,
 *          and `tm == rowM` tie tile).
 *       2) Certifies all 6 GQA topologies, ring wrap, optional sigmoid gate, exact `firstConsumer`
 *          observations, large-to-small partial/empty replay (`160 -> 19 -> 0 -> 160`), and dynamic
 *          prefix transitions (`2500 -> 512 -> 2036 -> 2500`) inside ONE captured CUDA graph!
 */
TEST(CUDAQwenSparseAttention, FP16PrefillFA2Sparse1RowTCNoCutoffAndReplay)
{
    llaminar2::initializeCUDAHardwareMetadata();
    using observation115::Inputs;

    // 1) Exact -41 cold-tile witness (`0x1ee6a405`), extreme `-1000` cold tile, and exact tie tile.
    {
        const std::uint32_t expectedMinus41Bits = detail::floatBits(std::exp(-41.0f) / 64.0f);
        ASSERT_EQ(expectedMinus41Bits, 0x1ee6a405u);
        constexpr int rows = 32, prefix = 2052, cap = 2560, heads = 12;
        Fixture f(rows, prefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, 0, heads, 0, 1);
        std::fill(in.host_query.begin(), in.host_query.end(), 0.0f);
        std::fill(in.host_keys.begin(), in.host_keys.end(), detail::encodeHalf(0.0f));
        std::fill(in.host_values.begin(), in.host_values.end(), detail::encodeHalf(0.0f));
        for (int r = 0; r < 3; ++r)
            for (int h = 0; h < heads; ++h)
                in.host_query[(std::size_t(r) * heads + h) * 256 + 0] = 16.0f;
        in.host_keys[std::size_t(64) * 256 + 0] = detail::encodeHalf(-41.0f);
        in.host_keys[std::size_t(65) * 256 + 0] = detail::encodeHalf(-1000.0f);
        in.host_keys[std::size_t(66) * 256 + 0] = detail::encodeHalf(0.0f);
        for (int d = 0; d < 256; ++d)
        {
            in.host_values[std::size_t(64) * 256 + d] = detail::encodeHalf(1.0f);
            in.host_values[std::size_t(65) * 256 + d] = detail::encodeHalf(2.0f);
            in.host_values[std::size_t(66) * 256 + d] = detail::encodeHalf(4.0f);
        }
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        std::vector<std::int32_t> sel(std::size_t(rows) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rows, 0);
        for (int r = 0; r < 3; ++r)
        {
            cnt[r] = 65 + r;
            for (int t = 0; t < cnt[r]; ++t)
                sel[std::size_t(r) * QwenSparseSelected + t] = t;
        }
        f.selected.upload(sel.data(), f.stream);
        f.count.upload(cnt.data(), f.stream);
        f.replay = {prefix, 3, 0};
        f.state.upload(&f.replay, f.stream);
        check(cudaStreamSynchronize(f.stream));

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = 0, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        Buffer<float> dOut(std::size_t(rows) * heads * 256u);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rows) * heads * 8u);
        a.output = dOut.data;
        a.gpu_partials = dParts.data;
        a.observations = nullptr;

        LocalCudaCapGraph capG(f.stream);
        check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseAttention(a, f.stream);
        check(cudaStreamEndCapture(f.stream, &capG.graph));
        assertZeroLocalMemory(capG.graph, "Sparse1RowTC_Witness");
        check(cudaGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));
        capG.launch();

        const auto out = dOut.download(f.stream);
        const float expectedMinus41 = std::exp(-41.0f) / 64.0f;
        for (int h = 0; h < heads; ++h)
        {
            for (int d = 0; d < 256; ++d)
            {
                const float vMinus41 = out[(std::size_t(0) * heads + h) * 256u + d];
                const std::uint32_t gotBits = detail::floatBits(vMinus41);
                ASSERT_NE(gotBits, 0u) << "Unsound -40 cutoff detected! h=" << h << " d=" << d;
                const std::uint32_t ulpDiff =
                    (gotBits >= expectedMinus41Bits) ? (gotBits - expectedMinus41Bits) : (expectedMinus41Bits - gotBits);
                ASSERT_LE(ulpDiff, 16u) << "h=" << h << " d=" << d << " got=" << vMinus41 << " exp=" << expectedMinus41;
                const float vExtreme = out[(std::size_t(1) * heads + h) * 256u + d];
                ASSERT_TRUE(std::isfinite(vExtreme));
                ASSERT_EQ(detail::floatBits(vExtreme), gotBits) << "h=" << h << " d=" << d;
                const float vTie = out[(std::size_t(2) * heads + h) * 256u + d];
                ASSERT_TRUE(std::isfinite(vTie));
                ASSERT_NEAR(vTie, 4.0f / 65.0f, 1e-5f) << "h=" << h << " d=" << d;
            }
        }
    }

    // 2) Full 6-topology replay + ring wrap + gate + observations + dynamic prefix transitions!
    struct Topo
    {
        const char *name;
        int qStart, qHeads, kvStart, kvHeads;
        bool useGate;
        int ringOrigin;
    };
    const std::vector<Topo> topos = {
        {"TP1_24Q_2KV_Gate",     0, 24, 0, 2, true,  0},
        {"TP2_12Q_1KV_Ring",    12, 12, 1, 1, false, 777},
        {"TP4_6Q_1KV_GateRing",  6,  6, 0, 1, true,  1337},
        {"TP8_3Q_1KV",          18,  3, 1, 1, false, 0},
        {"Straddle_3Q_2KV",     10,  3, 0, 2, true,  513},
        {"Single_1Q_1KV",        5,  1, 0, 1, false, 0},
    };
    constexpr int rowCap = 160, cap = 4096, sparsePrefix = 2500;
    for (const auto &tp : topos)
    {
        SCOPED_TRACE(tp.name);
        Fixture f(rowCap, sparsePrefix, cap, QwenSparseScalar::FP16);
        Inputs in(f, tp.qStart, tp.qHeads, tp.kvStart, tp.kvHeads);

        std::uint32_t rng = 0x51a7b3c9u ^ static_cast<std::uint32_t>(tp.qStart * 17 + tp.qHeads * 31);
        auto nextF = [&]() -> float {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return float(int(rng & 511u) - 256) / 160.0f;
        };
        for (float &v : in.host_query) v = nextF();
        for (std::uint16_t &v : in.host_keys) v = detail::encodeHalf(nextF() * 0.6f);
        for (std::uint16_t &v : in.host_values) v = detail::encodeHalf(nextF() * 0.4f);
        in.query.upload(in.host_query.data(), f.stream);
        in.keys.upload(in.host_keys.data(), f.stream);
        in.values.upload(in.host_values.data(), f.stream);

        std::vector<float> hGate;
        Buffer<float> dGate(std::size_t(rowCap) * tp.qHeads * 256u);
        if (tp.useGate)
        {
            hGate.resize(std::size_t(rowCap) * tp.qHeads * 256u);
            for (float &g : hGate) g = nextF();
            dGate.upload(hGate.data(), f.stream);
        }

        auto a = in.base();
        a.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = tp.ringOrigin, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        a.gate = tp.useGate ? dGate.data : nullptr;
        Buffer<float> dOut(std::size_t(rowCap) * tp.qHeads * 256u);
        Buffer<QwenSparseAttentionObservation> dObs(std::size_t(rowCap) * tp.qHeads);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rowCap) * tp.qHeads * 8u);
        a.output = dOut.data;
        a.observations = dObs.data;
        a.gpu_partials = dParts.data;

        LocalCudaCapGraph capG(f.stream);
        check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseAttention(a, f.stream);
        check(cudaStreamEndCapture(f.stream, &capG.graph));
        assertZeroLocalMemory(capG.graph, tp.name);
        check(cudaGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

        std::vector<std::int32_t> sel(std::size_t(rowCap) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rowCap, 0);
        auto fillSelection = [&](int prefix, int live) {
            std::fill(cnt.begin(), cnt.end(), 0);
            for (int r = 0; r < live; ++r)
            {
                const int vis = prefix + r + 1;
                auto *dst = sel.data() + std::size_t(r) * QwenSparseSelected;
                if (vis <= QwenSparseSelected)
                {
                    cnt[r] = vis;
                    for (int t = 0; t < vis; ++t) dst[t] = t;
                }
                else
                {
                    const int tot = 2048 + (vis & 3);
                    cnt[r] = tot;
                    const int baseShift = (r * 7) % (vis - tot + 1);
                    for (int t = 0; t < tot; ++t) dst[t] = baseShift + t;
                }
            }
            f.selected.upload(sel.data(), f.stream);
            f.count.upload(cnt.data(), f.stream);
            f.replay = {prefix, live, 0};
            f.state.upload(&f.replay, f.stream);
            check(cudaStreamSynchronize(f.stream));
        };

        fillSelection(sparsePrefix, rowCap);
        capG.launch();
        const auto outFull = dOut.download(f.stream);
        const auto obsFull = dObs.download(f.stream);

        // Verify tight numerical parity vs FP64 host reference on sparse rows 0, 18, 159!
        std::vector<float> refRow;
        for (const int r : {0, 18, 159})
        {
            hostRefFP16AttentionRow(
                in, hGate, sel, cnt, r, tp.qStart, tp.qHeads, tp.kvStart, tp.kvHeads, tp.ringOrigin, cap, refRow);
            for (std::size_t i = 0; i < refRow.size(); ++i)
            {
                const float got = outFull[std::size_t(r) * tp.qHeads * 256u + i];
                ASSERT_TRUE(std::isfinite(got));
                ASSERT_NEAR(got, refRow[i], 2e-3f) << tp.name << " sparse r=" << r << " idx=" << i;
            }
            for (int h = 0; h < tp.qHeads; ++h)
            {
                const auto &o = obsFull[std::size_t(r) * tp.qHeads + h];
                const int globalH = tp.qStart + h;
                const int kvG = globalH / 12;
                const bool firstC = (globalH == std::max(kvG * 12, tp.qStart));
                ASSERT_EQ(o.selected_tokens, static_cast<std::uint32_t>(cnt[r])) << tp.name;
                ASSERT_EQ(o.key_elements, firstC ? static_cast<std::uint64_t>(cnt[r]) * 256u : 0u) << tp.name;
                ASSERT_EQ(o.value_elements, firstC ? static_cast<std::uint64_t>(cnt[r]) * 256u : 0u) << tp.name;
            }
        }

        // Large-to-small replay (160 -> 19 -> 0) on the SAME captured graph!
        fillSelection(sparsePrefix, 19);
        capG.launch();
        const auto out19 = dOut.download(f.stream);
        const auto obs19 = dObs.download(f.stream);
        ASSERT_EQ(std::memcmp(outFull.data(), out19.data(), std::size_t(19) * tp.qHeads * 256u * sizeof(float)), 0)
            << tp.name;
        for (int r = 19; r < rowCap; ++r)
            for (int h = 0; h < tp.qHeads; ++h)
                ASSERT_EQ(obs19[std::size_t(r) * tp.qHeads + h].selected_tokens, 0u) << tp.name;

        fillSelection(sparsePrefix, 0);
        capG.launch();
        const auto obs0 = dObs.download(f.stream);
        for (int r = 0; r < rowCap; ++r)
            for (int h = 0; h < tp.qHeads; ++h)
                ASSERT_EQ(obs0[std::size_t(r) * tp.qHeads + h].selected_tokens, 0u) << tp.name;

        // Dynamic prefix transitions on the SAME captured graph: sparse(2500) -> short(0,512) -> split-boundary(1024) -> straddle(2036) -> sparse(2500)!
        for (const int dynPrefix : {0, 512, 1024, 2036})
        {
            fillSelection(dynPrefix, 32);
            capG.launch();
            const auto outDyn = dOut.download(f.stream);
            for (const int r : {0, 15, 31})
            {
                hostRefFP16AttentionRow(
                    in, hGate, sel, cnt, r, tp.qStart, tp.qHeads, tp.kvStart, tp.kvHeads, tp.ringOrigin, cap, refRow);
                for (std::size_t i = 0; i < refRow.size(); ++i)
                {
                    const float got = outDyn[std::size_t(r) * tp.qHeads * 256u + i];
                    ASSERT_TRUE(std::isfinite(got));
                    ASSERT_NEAR(got, refRow[i], 2e-3f) << tp.name << " dynPrefix=" << dynPrefix << " r=" << r;
                }
            }
        }
        fillSelection(sparsePrefix, rowCap);
        capG.launch();
        const auto outAgain = dOut.download(f.stream);
        ASSERT_EQ(std::memcmp(outFull.data(), outAgain.data(), outFull.size() * sizeof(float)), 0) << tp.name;
    }
}

/**
 * @test Phase 2A per-pool symmetric INT8 (`__dp4a`) + Batch 18 Track 56 active-row sparse
 *       exact QSA indexer screening (`memcmp == 0`).
 * @details Certifies strict bit-identity of `selected` and `selected_count` against unscreened
 * FP32 `scorePools` + `selectPools` across:
 *   1) QFN-calibrated correlated keys (`lag-1 cos ~0.76`, norm ~11) at 16K & 64K across
 *      M = {1, 8, 16, 33, 64, 128} (exercising SingleRow, Multi-CTA, Track 56 active-row sparse
 *      prefill, and M=64 `terminal_row_only`), plus small-block `< 2048` fallback.
 *   2) Witness A: `0x40e74af7` sub-ULP / 1-ULP tie witness at rank 512/513.
 *   3) Witness B: 100% tied scores (`Ambig = 100%`) at blocks = 2048 & 4096 for BOTH Multi-CTA (M=4)
 *      AND Track 56 active-row sparse (M=40, full 0xffffffff mask stress!).
 *   4) Witness C: Track 50 dead-head counterexample.
 *   5) Witness D: FP16 overflow (> 65504), subnormals (1e-35), all-zero pools, and negative-dot ties.
 *   6) Witness E: Large-to-small dynamic replay inside ONE retained captured CUDA graph for BOTH
 *      Multi-CTA (`live = 16 -> 1 -> 4 -> 0 -> 8`) AND Track 56 (`live = 64 -> 17 -> 5 -> 0 -> 33`).
 *   7) Witness F: `cudaQwenSparseQuantizePoolsRange` bit-exactness vs inline `preparePools` emission.
 */
TEST(CUDAQwenSparseAttention, Phase2AInt8Dp4aExactScreeningBitExactAndAdversarial)
{
    auto makeQfnCorrelated = [](std::vector<float> &pools, std::vector<float> &queries,
                                int nPools, int nRows, std::uint32_t seed) {
        auto nextU = [&]() -> std::uint32_t {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return seed;
        };
        auto nextN = [&]() -> float {
            float s = 0.0f;
            for (int i = 0; i < 6; ++i)
                s += float(nextU() >> 8) * (1.0f / 8388608.0f) - 1.0f;
            return s * 0.70710678f;
        };
        std::vector<float> cur(128, 0.0f);
        for (int d = 0; d < 128; ++d) cur[d] = nextN();
        pools.resize(std::size_t(nPools) * 128);
        for (int b = 0; b < nPools; ++b)
        {
            float sum2 = 0.0f;
            for (int d = 0; d < 128; ++d)
            {
                cur[d] = 0.76f * cur[d] + 0.65f * nextN();
                sum2 += cur[d] * cur[d];
            }
            const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
            for (int d = 0; d < 128; ++d)
                pools[std::size_t(b) * 128 + d] = cur[d] * inv;
        }
        queries.resize(std::size_t(nRows) * 512);
        std::vector<float> qcur(512, 0.0f);
        for (int i = 0; i < 512; ++i) qcur[i] = nextN();
        for (int r = 0; r < nRows; ++r)
        {
            for (int h = 0; h < 4; ++h)
            {
                float sum2 = 0.0f;
                for (int d = 0; d < 128; ++d)
                {
                    const int idx = h * 128 + d;
                    qcur[idx] = 0.85f * qcur[idx] + 0.52f * nextN();
                    sum2 += qcur[idx] * qcur[idx];
                }
                const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
                for (int d = 0; d < 128; ++d)
                    queries[(std::size_t(r) * 4 + h) * 128 + d] = qcur[h * 128 + d] * inv;
            }
        }
    };

    // 1) Realistic QFN-calibrated 4K / 16K / 64K sweep across M = {1, 8, 16, 33, 64, 128} + terminal_row_only.
    struct Regime { const char *name; int rows; int prefix; int cap; bool terminalOnly; };
    const Regime regimes[] = {
        {"4K_M1_SingleFallback", 1,  4092,  4096, false},
        {"4K_M33_SingleFallback",33, 4060,  4096, false},
        {"16K_M1",               1, 16380, 16384, false},
        {"16K_M8",               8, 16372, 16384, false},
        {"16K_M16",             16, 16364, 16384, false},
        {"16K_M33_Track56",     33, 16348, 16384, false},
        {"16K_M64_Track56",     64, 16316, 16384, false},
        {"16K_M64_Term",        64, 16316, 16384, true},
        {"64K_M1",               1, 65532, 65536, false},
        {"64K_M16",             16, 65516, 65536, false},
        {"64K_M128_Track56",   128, 65400, 65536, false},
    };
    for (const auto &rg : regimes)
    {
        SCOPED_TRACE(rg.name);
        Fixture f(rg.rows, rg.prefix, rg.cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> hPools, hQueries;
        makeQfnCorrelated(hPools, hQueries, f.blocks, rg.rows, 0x9e3779b9u ^ std::uint32_t(rg.rows * 131 + rg.cap));
        f.pools.upload(hPools.data(), f.stream);
        f.query.upload(hQueries.data(), f.stream);
        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(f.blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rg.rows);
        Buffer<std::int32_t> dSelQ8(f.selected.size), dCntQ8(f.count.size);
        Buffer<float> dScoresQ8(f.scores.size);

        cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
        check(cudaStreamSynchronize(f.stream));

        auto refIdx = f.indexer;
        refIdx.pool_selection = rg.rows <= 16 ? QwenSparsePoolSelection::Bounded1024_1024
                                              : QwenSparsePoolSelection::Bounded512_512;
        refIdx.terminal_row_only = rg.terminalOnly;
        refIdx.pooled_keys_q8 = nullptr;
        refIdx.query_q8_meta = nullptr;

        auto q8Idx = refIdx;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;
        q8Idx.scores = dScoresQ8.data;
        q8Idx.selected = dSelQ8.data;
        q8Idx.selected_count = dCntQ8.data;

        LocalCudaCapGraph capQ8(f.stream);
        check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseIndexer(q8Idx, f.stream);
        check(cudaStreamEndCapture(f.stream, &capQ8.graph));
        assertZeroLocalMemory(capQ8.graph, rg.name, /*allowPrepareStackBytes=*/32u);
        check(cudaGraphInstantiate(&capQ8.exec, capQ8.graph, nullptr, nullptr, 0));

        const std::vector<std::int32_t> selPoison(f.selected.size, -77);
        const std::vector<std::int32_t> cntPoison(f.count.size, -99);
        f.pools.upload(hPools.data(), f.stream);
        f.selected.upload(selPoison.data(), f.stream);
        f.count.upload(cntPoison.data(), f.stream);
        cudaQwenSparseIndexer(refIdx, f.stream);
        check(cudaStreamSynchronize(f.stream));
        const auto sRef = f.selected.download(f.stream);
        const auto cRef = f.count.download(f.stream);

        f.pools.upload(hPools.data(), f.stream);
        cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
        dSelQ8.upload(selPoison.data(), f.stream);
        dCntQ8.upload(cntPoison.data(), f.stream);
        check(cudaStreamSynchronize(f.stream));
        capQ8.launch();
        const auto sQ8 = dSelQ8.download(f.stream);
        const auto cQ8 = dCntQ8.download(f.stream);

        ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0)
            << rg.name << " selected mismatch!";
        ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0)
            << rg.name << " selected_count mismatch!";
    }

    auto runAdversarial = [&](const char *label, int rows, int prefix, int cap,
                              const std::vector<float> &hPools, const std::vector<float> &hQuery,
                              bool identityCosSin) {
        SCOPED_TRACE(label);
        Fixture f(rows, prefix, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        if (identityCosSin)
        {
            std::vector<float> ones(f.cosine.size(), 1.0f), zeros(f.sine.size(), 0.0f);
            f.cos.upload(ones.data(), f.stream);
            f.sin.upload(zeros.data(), f.stream);
        }
        f.pools.upload(hPools.data(), f.stream);
        f.query.upload(hQuery.data(), f.stream);
        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(f.blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rows);
        Buffer<std::int32_t> dSelQ8(f.selected.size), dCntQ8(f.count.size);
        Buffer<float> dScoresQ8(f.scores.size);

        auto refIdx = f.indexer;
        refIdx.pool_selection = rows <= 16 ? QwenSparsePoolSelection::Bounded1024_1024
                                           : QwenSparsePoolSelection::Bounded512_512;
        refIdx.pooled_keys_q8 = nullptr;
        refIdx.query_q8_meta = nullptr;
        if (identityCosSin)
        {
            refIdx.rotary_dim = 64;
            refIdx.norm_epsilon = 1.0e-12f;
        }
        auto q8Idx = refIdx;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;
        q8Idx.scores = dScoresQ8.data;
        q8Idx.selected = dSelQ8.data;
        q8Idx.selected_count = dCntQ8.data;

        const std::vector<std::int32_t> selPoison(f.selected.size, -77);
        const std::vector<std::int32_t> cntPoison(f.count.size, -99);
        f.selected.upload(selPoison.data(), f.stream);
        f.count.upload(cntPoison.data(), f.stream);
        cudaQwenSparseIndexer(refIdx, f.stream);
        check(cudaStreamSynchronize(f.stream));
        const auto sRef = f.selected.download(f.stream);
        const auto cRef = f.count.download(f.stream);

        f.pools.upload(hPools.data(), f.stream);
        dSelQ8.upload(selPoison.data(), f.stream);
        dCntQ8.upload(cntPoison.data(), f.stream);
        cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
        cudaQwenSparseIndexer(q8Idx, f.stream);
        check(cudaStreamSynchronize(f.stream));
        const auto sQ8 = dSelQ8.download(f.stream);
        const auto cQ8 = dCntQ8.download(f.stream);

        ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0) << label;
        ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0) << label;
    };

    // 2) Witness A: 0x40e74af7 sub-ULP / 1-ULP boundary at rank 512/513.
    {
        constexpr int blocks = 2048, cap = blocks * 4, prefix = cap - 4;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(512, 0.0f);
        for (int h = 0; h < 4; ++h)
            for (int d = 0; d < 128; ++d)
                hQuery[h * 128 + d] = (d & 1) ? 1.0f : -1.0f;
        const float targetScore = detail::bitsFloat(0x40e74af7u);
        const float alpha = targetScore * std::sqrt(128.0f) / 512.0f;
        for (int b = 0; b < blocks; ++b)
        {
            const float scale = (b < 511) ? (alpha * 1.5f) : (b < 513 ? alpha : alpha * 0.5f);
            for (int d = 0; d < 128; ++d)
                hPools[std::size_t(b) * 128 + d] = ((d & 1) ? scale : -scale);
        }
        runAdversarial("WitnessA_0x40e74af7_ExactTie", 1, prefix, cap, hPools, hQuery, true);
        hPools[std::size_t(512) * 128 + 127] += 1.0e-5f;
        runAdversarial("WitnessA_0x40e74af7_1ULPFlip", 1, prefix, cap, hPools, hQuery, true);
    }

    // 3) Witness B: 100% tied scores (Ambig = 100%) across BOTH Multi-CTA (M=4) AND Track 56 (M=40)!
    for (const int blocks : {2048, 4096})
    {
        const int cap = blocks * 4;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.375f);
        std::vector<float> hQuery4(std::size_t(4) * 512, 1.0f);
        runAdversarial(blocks == 2048 ? "WitnessB_MultiCTA_100PctTies_2048" : "WitnessB_MultiCTA_100PctTies_4096",
                       4, cap - 8, cap, hPools, hQuery4, true);
        std::vector<float> hQuery40(std::size_t(40) * 512, 1.0f);
        runAdversarial(blocks == 2048 ? "WitnessB_Track56_100PctTies_2048" : "WitnessB_Track56_100PctTies_4096",
                       40, cap - 44, cap, hPools, hQuery40, true);
    }

    // 4) Witness C: Track 50 dead-head counterexample (both M=4 Multi-CTA and M=36 Track 56).
    for (const int rows : {4, 36})
    {
        constexpr int blocks = 2048, cap = blocks * 4;
        const int prefix = cap - rows - 4;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(std::size_t(rows) * 512, 0.0f);
        for (int r = 0; r < rows; ++r)
        {
            hQuery[(r * 4 + 0) * 128 + 0] = 10.0f;
            for (int d = 1; d < 128; ++d) hQuery[(r * 4 + 0) * 128 + d] = 1.0f;
            hQuery[(r * 4 + 1) * 128 + 0] = 1.0f;
            hQuery[(r * 4 + 2) * 128 + 1] = (r & 1) ? -0.5f : 0.5f;
            hQuery[(r * 4 + 3) * 128 + 2] = 0.25f;
        }
        for (int b = 0; b < blocks; ++b)
        {
            hPools[std::size_t(b) * 128 + 0] = -0.5f + 0.002f * float(b - 512);
            hPools[std::size_t(b) * 128 + 1] = 10.0f - 0.005f * float(b % 17);
            hPools[std::size_t(b) * 128 + 2] = (b & 1) ? 0.1f : -0.1f;
        }
        runAdversarial(rows == 4 ? "WitnessC_MultiCTA_DeadHead" : "WitnessC_Track56_DeadHead",
                       rows, prefix, cap, hPools, hQuery, true);
    }

    // 5) Witness D: FP16 overflow (>65504), subnormals (1e-35), all-zero, and negative-dot ties.
    for (const int rows : {4, 36})
    {
        constexpr int blocks = 2048, cap = blocks * 4;
        const int prefix = cap - rows - 4;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(std::size_t(rows) * 512, 0.0f);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < 4; ++h)
                for (int d = 0; d < 128; ++d)
                    hQuery[(r * 4 + h) * 128 + d] = (d == 0) ? 10.0f : 0.1f;
        for (int b = 0; b < blocks; ++b)
        {
            float *k = hPools.data() + std::size_t(b) * 128;
            if (b % 8 == 0) { k[0] = 90000.0f; k[1] = 12345.0f; }
            else if (b % 8 == 1) { k[0] = 1.0e-35f; }
            else if (b % 8 == 2) {}
            else if (b % 8 == 3) { k[0] = -5.0f; }
            else { k[0] = 0.01f * float(b); k[1] = -0.02f * float(b % 31); }
        }
        runAdversarial(rows == 4 ? "WitnessD_MultiCTA_Edge" : "WitnessD_Track56_Edge",
                       rows, prefix, cap, hPools, hQuery, true);
    }

    // 6) Witness E & F: Dynamic replay inside ONE captured CUDA graph (Multi-CTA M=16 AND Track 56 M=64)
    //    plus `cudaQwenSparseQuantizePoolsRange` bit-exactness vs inline `preparePools` emission.
    for (const int rowCap : {16, 64})
    {
        constexpr int cap = 8192, blocks = cap / 4;
        Fixture ref(rowCap, 8000, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        Fixture q8(rowCap, 8000, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> hPools, hQueries;
        makeQfnCorrelated(hPools, hQueries, blocks, rowCap, 0xabcdef01u ^ std::uint32_t(rowCap));

        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks), dPoolsQ8Range(blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rowCap);

        auto refIdx = ref.indexer;
        refIdx.pool_selection = rowCap <= 16 ? QwenSparsePoolSelection::Bounded1024_1024
                                             : QwenSparsePoolSelection::Bounded512_512;
        auto q8Idx = q8.indexer;
        q8Idx.pool_selection = refIdx.pool_selection;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;

        LocalCudaCapGraph capQ8(q8.stream);
        check(cudaStreamBeginCapture(q8.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseIndexer(q8Idx, q8.stream);
        check(cudaStreamEndCapture(q8.stream, &capQ8.graph));
        assertZeroLocalMemory(capQ8.graph, rowCap == 16 ? "WitnessE_MultiCTA" : "WitnessE_Track56", 32u);
        check(cudaGraphInstantiate(&capQ8.exec, capQ8.graph, nullptr, nullptr, 0));

        const std::vector<std::int32_t> selPoison(ref.selected.size, -55);
        const std::vector<std::int32_t> cntPoison(ref.count.size, -66);
        const std::vector<std::pair<int, int>> seq = (rowCap == 16)
            ? std::vector<std::pair<int, int>>{{8000, 16}, {100, 1}, {2048, 4}, {8000, 0}, {8000, 8}}
            : std::vector<std::pair<int, int>>{{8000, 64}, {100, 17}, {2032, 33}, {8000, 0}, {8000, 41}};
        for (const auto [prefix, live] : seq)
        {
            SCOPED_TRACE(::testing::Message() << "rowCap=" << rowCap << " prefix=" << prefix << " live=" << live);
            ref.pools.upload(hPools.data(), ref.stream);
            ref.query.upload(hQueries.data(), ref.stream);
            ref.selected.upload(selPoison.data(), ref.stream);
            ref.count.upload(cntPoison.data(), ref.stream);
            ref.replay = {prefix, live, 17};
            ref.state.upload(&ref.replay, ref.stream);

            q8.pools.upload(hPools.data(), q8.stream);
            q8.query.upload(hQueries.data(), q8.stream);
            q8.selected.upload(selPoison.data(), q8.stream);
            q8.count.upload(cntPoison.data(), q8.stream);
            q8.replay = {prefix, live, 17};
            q8.state.upload(&q8.replay, q8.stream);
            cudaQwenSparseQuantizePoolsRange(q8.pools.data, dPoolsQ8.data, 0, blocks, q8.stream);
            check(cudaStreamSynchronize(ref.stream));
            check(cudaStreamSynchronize(q8.stream));

            cudaQwenSparseIndexer(refIdx, ref.stream);
            check(cudaStreamSynchronize(ref.stream));
            capQ8.launch();

            const auto pRef = ref.pools.download(ref.stream), pQ8 = q8.pools.download(q8.stream);
            const auto sRef = ref.selected.download(ref.stream), sQ8 = q8.selected.download(q8.stream);
            const auto cRef = ref.count.download(ref.stream), cQ8 = q8.count.download(q8.stream);
            ASSERT_EQ(std::memcmp(pRef.data(), pQ8.data(), pRef.size() * sizeof(float)), 0);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);

            const int firstNew = prefix / 4;
            const int endNew = (prefix + live) / 4;
            if (endNew > firstNew)
            {
                cudaQwenSparseQuantizePoolsRange(q8.pools.data, dPoolsQ8Range.data, firstNew, endNew - firstNew, q8.stream);
                const auto inlineRecs = dPoolsQ8.download(q8.stream);
                const auto rangeRecs = dPoolsQ8Range.download(q8.stream);
                ASSERT_EQ(std::memcmp(inlineRecs.data() + firstNew, rangeRecs.data() + firstNew,
                                      std::size_t(endNew - firstNew) * sizeof(QwenSparsePoolQ8Record)),
                          0);
            }
        }
    }
}

/**
 * @test Captured-graph Release benchmark across 4K/16K/32K/64K x M={1,8,16,512} on TP2 (12Q/1KV),
 *       comparing FP32 Indexer vs Phase 2A Q8 (`__dp4a` + Track 56) + FP16 Attention (`G12`/`Sparse1RowTC`)
 *       with strict `memcmp == 0` verification and empirical Track 56 `(I, |U|, H, S_32)` telemetry.
 */
TEST(CUDAQwenSparseAttention, DISABLED_LongContext64KBench)
{
    using observation115::Inputs;
    constexpr int qHeads = 12, kvHeads = 1;
    auto makeQfnPoolsAndQ = [](std::vector<float> &pools, std::vector<float> &queries,
                               int nPools, int nRows, std::uint32_t seed) {
        auto nextU = [&]() -> std::uint32_t {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return seed;
        };
        auto nextN = [&]() -> float {
            float s = 0.0f;
            for (int i = 0; i < 6; ++i)
                s += float(nextU() >> 8) * (1.0f / 8388608.0f) - 1.0f;
            return s * 0.70710678f;
        };
        std::vector<float> cur(128, 0.0f);
        for (int d = 0; d < 128; ++d) cur[d] = nextN();
        pools.resize(std::size_t(nPools) * 128);
        for (int b = 0; b < nPools; ++b)
        {
            float sum2 = 0.0f;
            for (int d = 0; d < 128; ++d)
            {
                cur[d] = 0.76f * cur[d] + 0.65f * nextN();
                sum2 += cur[d] * cur[d];
            }
            const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
            for (int d = 0; d < 128; ++d)
                pools[std::size_t(b) * 128 + d] = cur[d] * inv;
        }
        queries.resize(std::size_t(nRows) * 512);
        std::vector<float> qcur(512, 0.0f);
        for (int i = 0; i < 512; ++i) qcur[i] = nextN();
        for (int r = 0; r < nRows; ++r)
            for (int h = 0; h < 4; ++h)
            {
                float sum2 = 0.0f;
                for (int d = 0; d < 128; ++d)
                {
                    const int idx = h * 128 + d;
                    qcur[idx] = 0.85f * qcur[idx] + 0.52f * nextN();
                    sum2 += qcur[idx] * qcur[idx];
                }
                const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
                for (int d = 0; d < 128; ++d)
                    queries[(std::size_t(r) * 4 + h) * 128 + d] = qcur[h * 128 + d] * inv;
            }
    };

    std::cout << "CUDA_QSA_BENCH,ctx,M,idx_fp32_us,idx_q8_us,idx_speedup,attn_fp16_us,tot_q8_us,track56_I,track56_U,track56_H,track56_S32\n";
    for (const int ctx : {4096, 16384, 32768, 65536})
    {
        for (const int m : {1, 8, 16, 512})
        {
            const int prefix = ctx - m;
            Fixture f(m, prefix, ctx, QwenSparseScalar::FP16);
            Inputs in(f, 0, qHeads, 0, kvHeads);

            std::vector<float> hPools, hQueries;
            makeQfnPoolsAndQ(hPools, hQueries, f.blocks, m, 0x13579bdfu ^ std::uint32_t(ctx + m * 17));
            f.pools.upload(hPools.data(), f.stream);
            f.query.upload(hQueries.data(), f.stream);

            Buffer<QwenSparsePoolQ8Record> dPoolsQ8(f.blocks);
            Buffer<QwenSparseQueryQ8Meta> dQueryMeta(m);
            Buffer<std::int32_t> dSelQ8(f.selected.size), dCntQ8(f.count.size);
            Buffer<float> dScoresQ8(f.scores.size);
            cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
            check(cudaStreamSynchronize(f.stream));

            auto idxFp32 = f.indexer;
            idxFp32.pool_selection = (m <= 16) ? QwenSparsePoolSelection::Bounded1024_1024
                                               : QwenSparsePoolSelection::Bounded512_512;
            idxFp32.pooled_keys_q8 = nullptr;
            idxFp32.query_q8_meta = nullptr;

            auto idxQ8 = idxFp32;
            idxQ8.pooled_keys_q8 = dPoolsQ8.data;
            idxQ8.query_q8_meta = dQueryMeta.data;
            idxQ8.scores = dScoresQ8.data;
            idxQ8.selected = dSelQ8.data;
            idxQ8.selected_count = dCntQ8.data;

            // Verify bit-identity (`memcmp == 0`) BEFORE timing!
            cudaQwenSparseIndexer(idxFp32, f.stream);
            check(cudaStreamSynchronize(f.stream));
            const auto sFp32 = f.selected.download(f.stream);
            const auto cFp32 = f.count.download(f.stream);
            f.pools.upload(hPools.data(), f.stream);
            cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
            cudaQwenSparseIndexer(idxQ8, f.stream);
            check(cudaStreamSynchronize(f.stream));
            const auto sQ8 = dSelQ8.download(f.stream);
            const auto cQ8 = dCntQ8.download(f.stream);
            ASSERT_EQ(std::memcmp(sFp32.data(), sQ8.data(), sFp32.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cFp32.data(), cQ8.data(), cFp32.size() * sizeof(std::int32_t)), 0);

            // Compute empirical Track 56 telemetry `(I, |U|, H, S_32)` directly from bit-31 refined score tags!
            std::uint64_t t56_I = 0, t56_U = 0, t56_H = 0;
            if (m == 512 && f.blocks >= 2048)
            {
                const auto hTagged = dScoresQ8.download(f.stream);
                const auto *tagged32 = reinterpret_cast<const std::uint32_t *>(hTagged.data());
                const int nTiles = m / 32;
                const int rowBlocks = (prefix + 1) / 4; // conservative common pool span
                t56_I = static_cast<std::uint64_t>(nTiles) * static_cast<std::uint64_t>(rowBlocks);
                for (int tg = 0; tg < nTiles; ++tg)
                {
                    for (int blk = 0; blk < rowBlocks; ++blk)
                    {
                        std::uint32_t mask = 0u;
                        for (int rl = 0; rl < 32; ++rl)
                        {
                            const std::uint32_t w = tagged32[std::size_t(tg * 32 + rl) * f.blocks + blk];
                            if ((w & 0x80000000u) != 0u)
                                mask |= (1u << rl);
                        }
                        if (mask != 0u)
                        {
                            ++t56_U;
                            t56_H += static_cast<std::uint64_t>(__builtin_popcount(mask));
                        }
                    }
                }
            }

            auto attn = in.base();
            attn.arithmetic = (m <= 16) ? QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33
                                        : QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
            attn.observations = nullptr;
            const int parts = (m <= 16) ? 33 : 8;
            Buffer<float> dOut(std::size_t(m) * qHeads * 256u);
            Buffer<QwenSparseAttentionPartial> dParts(std::size_t(m) * qHeads * parts);
            attn.output = dOut.data;
            attn.gpu_partials = dParts.data;

            const int repeats = (m == 512) ? 4 : 16;
            LocalCudaCapGraph capFp32(f.stream), capQ8(f.stream), capAttn(f.stream);
            check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < repeats; ++r)
                cudaQwenSparseIndexer(idxFp32, f.stream);
            check(cudaStreamEndCapture(f.stream, &capFp32.graph));
            check(cudaGraphInstantiate(&capFp32.exec, capFp32.graph, nullptr, nullptr, 0));

            check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < repeats; ++r)
                cudaQwenSparseIndexer(idxQ8, f.stream);
            check(cudaStreamEndCapture(f.stream, &capQ8.graph));
            check(cudaGraphInstantiate(&capQ8.exec, capQ8.graph, nullptr, nullptr, 0));

            check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < repeats; ++r)
                cudaQwenSparseAttention(attn, f.stream);
            check(cudaStreamEndCapture(f.stream, &capAttn.graph));
            check(cudaGraphInstantiate(&capAttn.exec, capAttn.graph, nullptr, nullptr, 0));

            auto timeGraphUs = [&](const LocalCudaCapGraph &g) -> float {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                check(cudaEventCreate(&ev0));
                check(cudaEventCreate(&ev1));
                for (int w = 0; w < 3; ++w)
                    check(cudaGraphLaunch(g.exec, f.stream));
                check(cudaStreamSynchronize(f.stream));
                std::vector<float> samples;
                for (int s = 0; s < 9; ++s)
                {
                    check(cudaEventRecord(ev0, f.stream));
                    check(cudaGraphLaunch(g.exec, f.stream));
                    check(cudaEventRecord(ev1, f.stream));
                    check(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, ev0, ev1));
                    samples.push_back(ms * 1000.0f / float(repeats));
                }
                check(cudaEventDestroy(ev0));
                check(cudaEventDestroy(ev1));
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };

            const float fp32Us = timeGraphUs(capFp32);
            const float q8Us = timeGraphUs(capQ8);
            const float attnUs = timeGraphUs(capAttn);
            const double s32 = (t56_U > 0u) ? (double(t56_H) / double(t56_U)) : 0.0;
            std::cout << "CUDA_QSA_BENCH," << ctx << ',' << m << ','
                      << std::fixed << std::setprecision(1) << fp32Us << ','
                      << q8Us << ',' << std::setprecision(2) << (fp32Us / std::max(q8Us, 0.1f)) << "x,"
                      << std::setprecision(1) << attnUs << ',' << (q8Us + attnUs) << ','
                      << t56_I << ',' << t56_U << ',' << t56_H << ',' << std::setprecision(2) << s32 << '\n';
        }
    }
}

/**
 * @test Track 76 zero-query-error decode screening (`FP32 Q x K8`, `2-Slice Q8`, `1-Slice Q8`, `Auto`):
 *       proves 0 enclosure violations on every pool, `memcmp == 0` on selected IDs and counts,
 *       `0B` local memory / register spills in captured graphs, Track 76 `0x3f800000` nearest-even
 *       combine-rounding witness + full-slice cancellation witness, heavy `DefIn` bypass + ties,
 *       extreme ranges, and dynamic large-to-small replay across `M = {1, 2, 4, 8, 16}` + `terminal_row_only`.
 */
TEST(CUDAQwenSparseAttention, Track76DecodeZeroQueryErrorParityAndWitnesses)
{
    auto bf16ToFloat = [](std::uint16_t bits) -> float {
        return detail::bitsFloat(static_cast<std::uint32_t>(bits) << 16);
    };
    auto modeName = [](QwenSparseDecodeScreenMode m) -> const char * {
        switch (m)
        {
        case QwenSparseDecodeScreenMode::Auto: return "Auto";
        case QwenSparseDecodeScreenMode::FP32: return "FP32";
        case QwenSparseDecodeScreenMode::TwoSlice: return "TwoSlice";
        case QwenSparseDecodeScreenMode::OneSlice: return "OneSlice";
        }
        return "Unknown";
    };
    struct IntervalStats { double ambigPct; double defInPct; double meanHw; int violations; };
    auto analyzeIntervals = [&](const std::vector<float> &packedScores,
                                const std::vector<float> &refScores,
                                int rows, int blockCap, int prefix, bool terminalOnly) -> IntervalStats {
        const auto *pk = reinterpret_cast<const std::uint32_t *>(packedScores.data());
        std::uint64_t totPools = 0, totAmbig = 0, totDefIn = 0;
        double hwSum = 0.0;
        int violations = 0;
        const int rBeg = terminalOnly ? (rows - 1) : 0;
        const int rEnd = rows;
        for (int r = rBeg; r < rEnd; ++r)
        {
            const int blocks = (prefix + r + 1) / 4;
            if (blocks <= QwenSparseBlocks)
                continue;
            std::vector<std::uint16_t> los(blocks), his(blocks);
            for (int b = 0; b < blocks; ++b)
            {
                const std::uint32_t w = pk[std::size_t(r) * blockCap + b];
                const auto lo16 = static_cast<std::uint16_t>(w & 0xffffu);
                const auto hi16 = static_cast<std::uint16_t>(w >> 16);
                los[b] = lo16;
                his[b] = hi16;
                const float loF = bf16ToFloat(lo16);
                const float hiF = bf16ToFloat(hi16);
                const float refS = refScores[std::size_t(r) * blockCap + b];
                if (!(loF <= refS && refS <= hiF))
                    ++violations;
                if (std::isfinite(hiF) && std::isfinite(loF))
                    hwSum += 0.5 * (double(hiF) - double(loF));
            }
            auto loSort = los;
            auto hiSort = his;
            std::nth_element(loSort.begin(), loSort.begin() + (blocks - QwenSparseBlocks), loSort.end());
            std::nth_element(hiSort.begin(), hiSort.begin() + (blocks - QwenSparseBlocks), hiSort.end());
            const std::uint16_t tL = loSort[blocks - QwenSparseBlocks];
            const std::uint16_t tH = hiSort[blocks - QwenSparseBlocks];
            for (int b = 0; b < blocks; ++b)
            {
                if (los[b] > tH) ++totDefIn;
                else if (his[b] >= tL) ++totAmbig;
            }
            totPools += static_cast<std::uint64_t>(blocks);
        }
        if (totPools == 0u)
            return {0.0, 0.0, 0.0, violations};
        return {100.0 * double(totAmbig) / double(totPools),
                100.0 * double(totDefIn) / double(totPools),
                hwSum / double(totPools),
                violations};
    };

    const QwenSparseDecodeScreenMode allModes[] = {
        QwenSparseDecodeScreenMode::Auto,
        QwenSparseDecodeScreenMode::FP32,
        QwenSparseDecodeScreenMode::TwoSlice,
        QwenSparseDecodeScreenMode::OneSlice,
    };

    // 1) Track 76 nearest-even combine-rounding witness (`0x3f800000`) + full-slice cancellation witness!
    //    q = [127, 1, -2^-25, 127*2^-25, 0, 127, 22, 5, 0...] has sum(q^2)/128 == 256.0f EXACT,
    //    so with query_norm == 16.0f and cos == 1, sin == 0, prepareQueries preserves EVERY coordinate
    //    bit-for-bit! k_witness = [0, 1, 1, 0, 127, 0...] gives d1 = +1, d2 = -1, s1 = 1, s2 = 2^-25,
    //    e2 == 0, e_k == 0, where RN-even rounds 1 - 2^-25 UP to 0x3f800000!
    for (const int blocks : {600, 2048})
    {
        const int cap = blocks * 4;
        const int prefix = cap - 4;
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(512, 0.0f);
        const float eps25 = std::ldexp(1.0f, -25);
        for (int h = 0; h < 4; ++h)
        {
            float *qh = hQuery.data() + h * 128;
            qh[0] = 127.0f;
            qh[1] = (h == 0) ? 1.0f : 0.0f;
            qh[2] = (h == 0) ? -eps25 : 0.0f;
            qh[3] = (h == 0) ? (127.0f * eps25) : 0.0f;
            qh[5] = 127.0f;
            qh[6] = (h == 0) ? 22.0f : 22.0f;
            qh[7] = (h == 0) ? 5.0f : 5.0f;
            if (h != 0) qh[8] = 1.0f; // keeps sum(q^2) == 32768.0f exact on all 4 heads
        }
        for (int b = 0; b < blocks; ++b)
        {
            float *kb = hPools.data() + std::size_t(b) * 128;
            if (b < 510)
            {
                kb[0] = 2.0f; kb[4] = 127.0f; // dominant DefIn pools
            }
            else if (b == 510 || b == 511 || b == 512)
            {
                // Exact Track 76 0x3f800000 witness right at ranks 511/512/513!
                kb[1] = 1.0f; kb[2] = 1.0f; kb[4] = 127.0f;
            }
            else if (b == 513)
            {
                // Exact 1.0f neighbor (beats 1 - 2^-25 by 2^-25!)
                kb[1] = 1.0f; kb[4] = 127.0f;
            }
            else if (b == 514)
            {
                // Full slice-1/slice-2 cancellation witness (d1 = +1, d2 = -127 with large scale contrast)
                kb[1] = 1.0f; kb[2] = 127.0f; kb[4] = 127.0f;
            }
            else
            {
                kb[1] = 0.25f; kb[4] = 127.0f;
            }
        }
        for (const auto mode : allModes)
        {
            SCOPED_TRACE(::testing::Message() << "Track76Witness blocks=" << blocks << " mode=" << modeName(mode));
            Fixture f(1, prefix, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
            std::vector<float> qNorm16(128, 16.0f), ones(f.cosine.size(), 1.0f), zeros(f.sine.size(), 0.0f);
            f.query_norm.upload(qNorm16.data(), f.stream);
            f.cos.upload(ones.data(), f.stream);
            f.sin.upload(zeros.data(), f.stream);
            f.pools.upload(hPools.data(), f.stream);
            f.query.upload(hQuery.data(), f.stream);

            const std::vector<std::int32_t> selPoison(f.selected.size, -77);
            const std::vector<std::int32_t> cntPoison(f.count.size, -99);
            f.selected.upload(selPoison.data(), f.stream);
            f.count.upload(cntPoison.data(), f.stream);

            auto refIdx = f.indexer;
            refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
            refIdx.norm_epsilon = 1.0e-20f;
            refIdx.pooled_keys_q8 = nullptr;
            refIdx.query_q8_meta = nullptr;
            cudaQwenSparseIndexer(refIdx, f.stream);
            check(cudaStreamSynchronize(f.stream));
            const auto sRef = f.selected.download(f.stream);
            const auto cRef = f.count.download(f.stream);
            const auto refScores = f.scores.download(f.stream);

            Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks);
            Buffer<QwenSparseQueryQ8Meta> dQueryMeta(1);
            Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
            Buffer<float> dScores(f.scores.size);

            // Quantize the exact prepared pools left in f.pools by refIdx so intervals match refScores 1:1.
            cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);

            auto q8Idx = refIdx;
            q8Idx.decode_screen_mode = mode;
            q8Idx.pooled_keys_q8 = dPoolsQ8.data;
            q8Idx.query_q8_meta = dQueryMeta.data;
            q8Idx.scores = dScores.data;
            q8Idx.selected = dSel.data;
            q8Idx.selected_count = dCnt.data;

            // Check strict interval enclosure on every pool (including 0x3f800000 witness at 510..512)!
            cudaQwenSparseScreenIntervalsOnly(q8Idx, f.stream);
            check(cudaStreamSynchronize(f.stream));
            const auto hPacked = dScores.download(f.stream);
            const auto stats = analyzeIntervals(hPacked, refScores, 1, blocks, prefix, false);
            ASSERT_EQ(stats.violations, 0) << "Enclosure violation on Track 76 0x3f800000 witness!";

            // Verify exact two-slice scale witness hit (s1 == 1.0f, s2 == 2^-25) in TwoSlice mode!
            if (mode == QwenSparseDecodeScreenMode::TwoSlice)
            {
                const auto hMeta = dQueryMeta.download(f.stream);
                EXPECT_EQ(hMeta[0].q_scale[0], 1.0f);
                EXPECT_EQ(hMeta[0].q2_scale[0], eps25);
                EXPECT_EQ(hMeta[0].flags, 0u);
            }

            // Capture and run full production indexer graph, proving 0B spills & memcmp == 0!
            LocalCudaCapGraph capG(f.stream);
            check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
            cudaQwenSparseIndexer(q8Idx, f.stream);
            check(cudaStreamEndCapture(f.stream, &capG.graph));
            assertZeroLocalMemory(capG.graph, modeName(mode), 32u);
            check(cudaGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

            f.pools.upload(hPools.data(), f.stream);
            cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);
            dSel.upload(selPoison.data(), f.stream);
            dCnt.upload(cntPoison.data(), f.stream);
            check(cudaStreamSynchronize(f.stream));
            capG.launch();

            const auto sQ8 = dSel.download(f.stream);
            const auto cQ8 = dCnt.download(f.stream);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);
        }
    }

    // 2) Calibrated 16K sweep across M = {1, 2, 4, 8, 16} + terminal_row_only x all 4 modes:
    //    verifies 0 enclosure violations, memcmp == 0, 0B spills, AND proves FP32/TwoSlice strictly
    //    reduce ambiguity vs OneSlice!
    auto makeQfnData = [](std::vector<float> &pools, std::vector<float> &queries,
                          int nPools, int nRows, std::uint32_t seed) {
        auto nextU = [&]() -> std::uint32_t {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return seed;
        };
        auto nextN = [&]() -> float {
            float s = 0.0f;
            for (int i = 0; i < 6; ++i) s += float(nextU() >> 8) * (1.0f / 8388608.0f) - 1.0f;
            return s * 0.70710678f;
        };
        std::vector<float> cur(128, 0.0f);
        for (int d = 0; d < 128; ++d) cur[d] = nextN();
        pools.resize(std::size_t(nPools) * 128);
        for (int b = 0; b < nPools; ++b)
        {
            float sum2 = 0.0f;
            for (int d = 0; d < 128; ++d) { cur[d] = 0.76f * cur[d] + 0.65f * nextN(); sum2 += cur[d] * cur[d]; }
            const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
            for (int d = 0; d < 128; ++d) pools[std::size_t(b) * 128 + d] = cur[d] * inv;
        }
        queries.resize(std::size_t(nRows) * 512);
        std::vector<float> qcur(512, 0.0f);
        for (int i = 0; i < 512; ++i) qcur[i] = nextN();
        for (int r = 0; r < nRows; ++r)
            for (int h = 0; h < 4; ++h)
            {
                float sum2 = 0.0f;
                for (int d = 0; d < 128; ++d)
                {
                    const int idx = h * 128 + d;
                    qcur[idx] = 0.85f * qcur[idx] + 0.52f * nextN();
                    sum2 += qcur[idx] * qcur[idx];
                }
                const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
                for (int d = 0; d < 128; ++d)
                    queries[(std::size_t(r) * 4 + h) * 128 + d] = qcur[h * 128 + d] * inv;
            }
    };

    struct Case { int rows; bool termOnly; };
    for (const auto cs : {Case{1, false}, Case{2, false}, Case{4, false}, Case{8, false}, Case{16, false}, Case{16, true}})
    {
        constexpr int cap = 16384, blocks = cap / 4;
        const int prefix = cap - cs.rows;
        Fixture f(cs.rows, prefix, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> hPools, hQueries;
        makeQfnData(hPools, hQueries, blocks, cs.rows, 0x76001234u ^ std::uint32_t(cs.rows * 97 + cs.termOnly));
        f.pools.upload(hPools.data(), f.stream);
        f.query.upload(hQueries.data(), f.stream);

        const std::vector<std::int32_t> selPoison(f.selected.size, -77);
        const std::vector<std::int32_t> cntPoison(f.count.size, -99);
        f.selected.upload(selPoison.data(), f.stream);
        f.count.upload(cntPoison.data(), f.stream);

        auto refIdx = f.indexer;
        refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
        refIdx.terminal_row_only = cs.termOnly;
        refIdx.pooled_keys_q8 = nullptr;
        refIdx.query_q8_meta = nullptr;
        cudaQwenSparseIndexer(refIdx, f.stream);
        check(cudaStreamSynchronize(f.stream));
        const auto sRef = f.selected.download(f.stream);
        const auto cRef = f.count.download(f.stream);
        const auto refScores = f.scores.download(f.stream);
        const auto hPreparedPools = f.pools.download(f.stream);

        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(cs.rows);
        Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
        Buffer<float> dScores(f.scores.size);

        double ambig1Q = 0.0, ambigFP32 = 0.0, ambig2Q = 0.0;
        for (const auto mode : allModes)
        {
            SCOPED_TRACE(::testing::Message() << "M=" << cs.rows << " term=" << cs.termOnly << " mode=" << modeName(mode));
            auto q8Idx = refIdx;
            q8Idx.decode_screen_mode = mode;
            q8Idx.pooled_keys_q8 = dPoolsQ8.data;
            q8Idx.query_q8_meta = dQueryMeta.data;
            q8Idx.scores = dScores.data;
            q8Idx.selected = dSel.data;
            q8Idx.selected_count = dCnt.data;

            f.pools.upload(hPreparedPools.data(), f.stream);
            cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);
            cudaQwenSparseScreenIntervalsOnly(q8Idx, f.stream);
            check(cudaStreamSynchronize(f.stream));
            const auto stats = analyzeIntervals(dScores.download(f.stream), refScores, cs.rows, blocks, prefix, cs.termOnly);
            ASSERT_EQ(stats.violations, 0);
            if (mode == QwenSparseDecodeScreenMode::OneSlice) ambig1Q = stats.ambigPct;
            if (mode == QwenSparseDecodeScreenMode::FP32) ambigFP32 = stats.ambigPct;
            if (mode == QwenSparseDecodeScreenMode::TwoSlice) ambig2Q = stats.ambigPct;

            LocalCudaCapGraph capG(f.stream);
            check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
            cudaQwenSparseIndexer(q8Idx, f.stream);
            check(cudaStreamEndCapture(f.stream, &capG.graph));
            assertZeroLocalMemory(capG.graph, modeName(mode), 32u);
            check(cudaGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

            f.pools.upload(hPools.data(), f.stream);
            cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);
            dSel.upload(selPoison.data(), f.stream);
            dCnt.upload(cntPoison.data(), f.stream);
            check(cudaStreamSynchronize(f.stream));
            capG.launch();

            const auto sQ8 = dSel.download(f.stream);
            const auto cQ8 = dCnt.download(f.stream);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);
        }
        EXPECT_LT(ambigFP32, ambig1Q) << "M=" << cs.rows << " FP32 must strictly beat 1Q ambiguity";
        EXPECT_LT(ambig2Q, ambig1Q) << "M=" << cs.rows << " TwoSlice must strictly beat 1Q ambiguity";
    }

    // 3) Adversarial heavy DefIn (480 dominant pools) + exact rank 511/512/513 ties + extreme range +
    //    dynamic large-to-small replay inside ONE captured graph for BOTH FP32 and TwoSlice!
    for (const auto mode : {QwenSparseDecodeScreenMode::FP32, QwenSparseDecodeScreenMode::TwoSlice, QwenSparseDecodeScreenMode::OneSlice})
    {
        SCOPED_TRACE(::testing::Message() << "AdversarialDefInAndReplay mode=" << modeName(mode));
        constexpr int rows = 8, blocks = 2048, cap = blocks * 4, prefix = cap - rows;
        Fixture f(rows, prefix, cap, QwenSparseScalar::FP32, /*core_heads=*/1);
        std::vector<float> ones(f.cosine.size(), 1.0f), zeros(f.sine.size(), 0.0f);
        f.cos.upload(ones.data(), f.stream);
        f.sin.upload(zeros.data(), f.stream);
        std::vector<float> hPools(std::size_t(blocks) * 128, 0.0f);
        std::vector<float> hQuery(std::size_t(rows) * 512, 0.0f);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < 4; ++h)
                for (int d = 0; d < 128; ++d)
                    hQuery[(r * 4 + h) * 128 + d] = (r == 7 && d == 0) ? 1.0e19f : ((d & 1) ? 1.0f : -1.0f);
        const float alpha = 0.05f;
        for (int b = 0; b < blocks; ++b)
        {
            const float sc = (b < 480) ? (alpha * 6.0f)
                           : (b < 511) ? (alpha * 1.4f)
                           : (b < 515) ? alpha
                           : (b == 520) ? 90000.0f
                           : (b == 521) ? 1.0e-35f
                           : (b == 522) ? 0.0f
                           : (b == 523) ? -0.0f
                                        : (alpha * 0.25f);
            for (int d = 0; d < 128; ++d)
                hPools[std::size_t(b) * 128 + d] = (d & 1) ? sc : -sc;
        }
        Buffer<QwenSparsePoolQ8Record> dPoolsQ8(blocks);
        Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rows);
        Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
        Buffer<float> dScores(f.scores.size);

        auto refIdx = f.indexer;
        refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
        refIdx.pooled_keys_q8 = nullptr;
        refIdx.query_q8_meta = nullptr;
        auto q8Idx = refIdx;
        q8Idx.decode_screen_mode = mode;
        q8Idx.pooled_keys_q8 = dPoolsQ8.data;
        q8Idx.query_q8_meta = dQueryMeta.data;
        q8Idx.scores = dScores.data;
        q8Idx.selected = dSel.data;
        q8Idx.selected_count = dCnt.data;

        LocalCudaCapGraph capG(f.stream);
        check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseIndexer(q8Idx, f.stream);
        check(cudaStreamEndCapture(f.stream, &capG.graph));
        assertZeroLocalMemory(capG.graph, modeName(mode), 32u);
        check(cudaGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

        const std::vector<std::int32_t> selPoison(f.selected.size, -55);
        const std::vector<std::int32_t> cntPoison(f.count.size, -66);
        for (const auto [pfx, live] : {std::pair{prefix, 8}, std::pair{2048, 1}, std::pair{100, 4}, std::pair{prefix, 0}, std::pair{prefix, 6}})
        {
            f.pools.upload(hPools.data(), f.stream);
            f.query.upload(hQuery.data(), f.stream);
            f.selected.upload(selPoison.data(), f.stream);
            f.count.upload(cntPoison.data(), f.stream);
            f.replay = {pfx, live, 17};
            f.state.upload(&f.replay, f.stream);
            cudaQwenSparseIndexer(refIdx, f.stream);
            check(cudaStreamSynchronize(f.stream));
            const auto sRef = f.selected.download(f.stream);
            const auto cRef = f.count.download(f.stream);

            f.pools.upload(hPools.data(), f.stream);
            cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, blocks, f.stream);
            dSel.upload(selPoison.data(), f.stream);
            dCnt.upload(cntPoison.data(), f.stream);
            check(cudaStreamSynchronize(f.stream));
            capG.launch();

            const auto sQ8 = dSel.download(f.stream);
            const auto cQ8 = dCnt.download(f.stream);
            ASSERT_EQ(std::memcmp(sRef.data(), sQ8.data(), sRef.size() * sizeof(std::int32_t)), 0);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), cRef.size() * sizeof(std::int32_t)), 0);
        }
    }
}

/**
 * @test Track 76 empirical dispatch benchmark across 16K/32K/64K x M={1,2,4,8,16} on RTX 3090 (sm_86),
 *       comparing FP32 Oracle vs OneSlice vs FP32 Q x K8 vs TwoSlice Q8 (IMMA) vs Auto with exact
 *       captured latency (`us`), ambiguity `%`, `DefIn %`, mean halfwidth, and `memcmp == 0`.
 */
TEST(CUDAQwenSparseAttention, DISABLED_Track76DecodeZeroQErrBench)
{
    auto bf16ToFloat = [](std::uint16_t bits) -> float {
        return detail::bitsFloat(static_cast<std::uint32_t>(bits) << 16);
    };
    auto makeQfnPoolsAndQ = [](std::vector<float> &pools, std::vector<float> &queries,
                               int nPools, int nRows, std::uint32_t seed) {
        auto nextU = [&]() -> std::uint32_t {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return seed;
        };
        auto nextN = [&]() -> float {
            float s = 0.0f;
            for (int i = 0; i < 6; ++i) s += float(nextU() >> 8) * (1.0f / 8388608.0f) - 1.0f;
            return s * 0.70710678f;
        };
        std::vector<float> cur(128, 0.0f);
        for (int d = 0; d < 128; ++d) cur[d] = nextN();
        pools.resize(std::size_t(nPools) * 128);
        for (int b = 0; b < nPools; ++b)
        {
            float sum2 = 0.0f;
            for (int d = 0; d < 128; ++d) { cur[d] = 0.76f * cur[d] + 0.65f * nextN(); sum2 += cur[d] * cur[d]; }
            const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
            for (int d = 0; d < 128; ++d) pools[std::size_t(b) * 128 + d] = cur[d] * inv;
        }
        queries.resize(std::size_t(nRows) * 512);
        std::vector<float> qcur(512, 0.0f);
        for (int i = 0; i < 512; ++i) qcur[i] = nextN();
        for (int r = 0; r < nRows; ++r)
            for (int h = 0; h < 4; ++h)
            {
                float sum2 = 0.0f;
                for (int d = 0; d < 128; ++d)
                {
                    const int idx = h * 128 + d;
                    qcur[idx] = 0.85f * qcur[idx] + 0.52f * nextN();
                    sum2 += qcur[idx] * qcur[idx];
                }
                const float inv = 11.0f / std::sqrt(sum2 + 1e-6f);
                for (int d = 0; d < 128; ++d)
                    queries[(std::size_t(r) * 4 + h) * 128 + d] = qcur[h * 128 + d] * inv;
            }
    };

    std::cout << "CUDA_T76_BENCH,ctx,M,oracle_us,1q_us,fp32_us,2q_us,auto_us,ambig_1q_pct,ambig_fp32_pct,ambig_2q_pct,defin_fp32_pct,hw_1q,hw_fp32,hw_2q\n";
    for (const int ctx : {16384, 32768, 65536})
    {
        for (const int m : {1, 2, 4, 8, 16})
        {
            const int prefix = ctx - m;
            Fixture f(m, prefix, ctx, QwenSparseScalar::FP16, /*core_heads=*/1);
            std::vector<float> hPools, hQueries;
            makeQfnPoolsAndQ(hPools, hQueries, f.blocks, m, 0x76c0da01u ^ std::uint32_t(ctx + m * 31));
            f.pools.upload(hPools.data(), f.stream);
            f.query.upload(hQueries.data(), f.stream);

            Buffer<QwenSparsePoolQ8Record> dPoolsQ8(f.blocks);
            Buffer<QwenSparseQueryQ8Meta> dQueryMeta(m);
            Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
            Buffer<float> dScores(f.scores.size);
            cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
            check(cudaStreamSynchronize(f.stream));

            auto idxOracle = f.indexer;
            idxOracle.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
            idxOracle.pooled_keys_q8 = nullptr;
            idxOracle.query_q8_meta = nullptr;

            const std::vector<std::int32_t> selPoison(f.selected.size, -77);
            const std::vector<std::int32_t> cntPoison(f.count.size, -99);
            f.selected.upload(selPoison.data(), f.stream);
            f.count.upload(cntPoison.data(), f.stream);
            cudaQwenSparseIndexer(idxOracle, f.stream);
            check(cudaStreamSynchronize(f.stream));
            const auto sOracle = f.selected.download(f.stream);
            const auto cOracle = f.count.download(f.stream);
            const auto refScores = f.scores.download(f.stream);
            const auto hPreparedPools = f.pools.download(f.stream);

            constexpr int repeats = 16;
            auto timeMode = [&](const QwenSparseIndexer &cfg) -> float {
                LocalCudaCapGraph capG(f.stream);
                check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
                for (int r = 0; r < repeats; ++r)
                    cudaQwenSparseIndexer(cfg, f.stream);
                check(cudaStreamEndCapture(f.stream, &capG.graph));
                check(cudaGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                check(cudaEventCreate(&ev0));
                check(cudaEventCreate(&ev1));
                for (int w = 0; w < 3; ++w)
                    check(cudaGraphLaunch(capG.exec, f.stream));
                check(cudaStreamSynchronize(f.stream));
                std::vector<float> samples;
                for (int s = 0; s < 11; ++s)
                {
                    check(cudaEventRecord(ev0, f.stream));
                    check(cudaGraphLaunch(capG.exec, f.stream));
                    check(cudaEventRecord(ev1, f.stream));
                    check(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, ev0, ev1));
                    samples.push_back(ms * 1000.0f / float(repeats));
                }
                check(cudaEventDestroy(ev0));
                check(cudaEventDestroy(ev1));
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };

            auto measureStats = [&](QwenSparseDecodeScreenMode mode, double &ambigPct, double &defInPct, double &meanHw) {
                auto cfg = idxOracle;
                cfg.decode_screen_mode = mode;
                cfg.pooled_keys_q8 = dPoolsQ8.data;
                cfg.query_q8_meta = dQueryMeta.data;
                cfg.scores = dScores.data;
                cfg.selected = dSel.data;
                cfg.selected_count = dCnt.data;
                f.pools.upload(hPreparedPools.data(), f.stream);
                cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
                cudaQwenSparseScreenIntervalsOnly(cfg, f.stream);
                check(cudaStreamSynchronize(f.stream));
                const auto hPk = dScores.download(f.stream);
                const auto *pk = reinterpret_cast<const std::uint32_t *>(hPk.data());
                std::uint64_t tot = 0, amb = 0, din = 0;
                double hw = 0.0;
                for (int r = 0; r < m; ++r)
                {
                    const int blks = (prefix + r + 1) / 4;
                    std::vector<std::uint16_t> los(blks), his(blks);
                    for (int b = 0; b < blks; ++b)
                    {
                        const std::uint32_t w = pk[std::size_t(r) * f.blocks + b];
                        los[b] = static_cast<std::uint16_t>(w & 0xffffu);
                        his[b] = static_cast<std::uint16_t>(w >> 16);
                        const float loF = bf16ToFloat(los[b]), hiF = bf16ToFloat(his[b]);
                        const float rs = refScores[std::size_t(r) * f.blocks + b];
                        ASSERT_LE(loF, rs);
                        ASSERT_GE(hiF, rs);
                        hw += 0.5 * (double(hiF) - double(loF));
                    }
                    auto ls = los, hs = his;
                    std::nth_element(ls.begin(), ls.begin() + (blks - QwenSparseBlocks), ls.end());
                    std::nth_element(hs.begin(), hs.begin() + (blks - QwenSparseBlocks), hs.end());
                    const auto tL = ls[blks - QwenSparseBlocks], tH = hs[blks - QwenSparseBlocks];
                    for (int b = 0; b < blks; ++b)
                    {
                        if (los[b] > tH) ++din;
                        else if (his[b] >= tL) ++amb;
                    }
                    tot += static_cast<std::uint64_t>(blks);
                }
                ambigPct = 100.0 * double(amb) / double(tot);
                defInPct = 100.0 * double(din) / double(tot);
                meanHw = hw / double(tot);
            };

            const float oracleUs = timeMode(idxOracle);
            float modeUs[4]{};
            double amb1 = 0, ambF = 0, amb2 = 0, dinF = 0, hw1 = 0, hwF = 0, hw2 = 0, tmp = 0;
            const QwenSparseDecodeScreenMode modes[4] = {
                QwenSparseDecodeScreenMode::OneSlice,
                QwenSparseDecodeScreenMode::FP32,
                QwenSparseDecodeScreenMode::TwoSlice,
                QwenSparseDecodeScreenMode::Auto,
            };
            for (int mi = 0; mi < 4; ++mi)
            {
                auto cfg = idxOracle;
                cfg.decode_screen_mode = modes[mi];
                cfg.pooled_keys_q8 = dPoolsQ8.data;
                cfg.query_q8_meta = dQueryMeta.data;
                cfg.scores = dScores.data;
                cfg.selected = dSel.data;
                cfg.selected_count = dCnt.data;
                f.pools.upload(hPools.data(), f.stream);
                cudaQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
                dSel.upload(selPoison.data(), f.stream);
                dCnt.upload(cntPoison.data(), f.stream);
                cudaQwenSparseIndexer(cfg, f.stream);
                check(cudaStreamSynchronize(f.stream));
                const auto sM = dSel.download(f.stream);
                const auto cM = dCnt.download(f.stream);
                ASSERT_EQ(std::memcmp(sOracle.data(), sM.data(), sOracle.size() * sizeof(std::int32_t)), 0);
                ASSERT_EQ(std::memcmp(cOracle.data(), cM.data(), cOracle.size() * sizeof(std::int32_t)), 0);
                if (mi == 0) measureStats(modes[mi], amb1, tmp, hw1);
                if (mi == 1) measureStats(modes[mi], ambF, dinF, hwF);
                if (mi == 2) measureStats(modes[mi], amb2, tmp, hw2);
                modeUs[mi] = timeMode(cfg);
            }
            std::cout << "CUDA_T76_BENCH," << ctx << ',' << m << ','
                      << std::fixed << std::setprecision(2)
                      << oracleUs << ',' << modeUs[0] << ',' << modeUs[1] << ',' << modeUs[2] << ',' << modeUs[3] << ','
                      << amb1 << ',' << ambF << ',' << amb2 << ',' << dinF << ','
                      << std::setprecision(4) << hw1 << ',' << hwF << ',' << hw2 << '\n';
        }
    }
}

TEST(CUDAQwenSparseAttention, HadamardQ81KVParityAndOutlierAccuracy)
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
        GTEST_SKIP() << "CUDA device unavailable";

    constexpr int n_q_heads = 24;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim = 256;
    constexpr int rotary_dim = 64;
    constexpr int seq_len = 64;
    constexpr int bph = head_dim / 32;
    constexpr int kv_dim = n_kv_heads * head_dim;

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Deterministic outlier-heavy K/V and Q inputs simulating real LLM channel outliers.
    std::vector<float> hQ(static_cast<std::size_t>(n_q_heads) * head_dim);
    std::vector<float> hK(static_cast<std::size_t>(seq_len) * kv_dim);
    std::vector<float> hV(static_cast<std::size_t>(seq_len) * kv_dim);
    std::uint64_t rng = 0x123456789abcdef1ull;
    auto nextFloat = [&]() -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const std::uint32_t u = static_cast<std::uint32_t>((rng * 0x2545f4914f6cdd1dull) >> 40);
        return (static_cast<float>(u) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * 0.35f;
    };
    for (float &x : hQ) x = nextFloat();
    for (int t = 0; t < seq_len; ++t)
    {
        for (int h = 0; h < n_kv_heads; ++h)
        {
            float *k_row = hK.data() + static_cast<std::size_t>(t) * kv_dim + h * head_dim;
            float *v_row = hV.data() + static_cast<std::size_t>(t) * kv_dim + h * head_dim;
            for (int d = 0; d < head_dim; ++d)
            {
                k_row[d] = nextFloat();
                v_row[d] = nextFloat();
            }
            // Inject LLM-style per-block channel outliers (one strong outlier in each 32-dim block
            // of the NoPE K tail and all V blocks, matching real Qwen/Llama attention outlier structure).
            for (int blk = 0; blk < 8; ++blk)
            {
                const float sign = ((t + blk + h) & 1) ? 1.0f : -1.0f;
                const float mag = 36.0f + 12.0f * std::sin(static_cast<float>(t * 3 + blk * 7 + h));
                if (blk >= 2) // NoPE tail [64..255]
                    k_row[blk * 32 + 5] = sign * mag;
                v_row[blk * 32 + 11] = -sign * mag;
            }
        }
    }

    // Exact FP64 spatial attention reference (PostRotary, all tokens selected).
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> refOut(static_cast<std::size_t>(n_q_heads) * head_dim, 0.0f);
    for (int qh = 0; qh < n_q_heads; ++qh)
    {
        const int kvh = qh / (n_q_heads / n_kv_heads);
        std::vector<double> scores(seq_len);
        double max_s = -1e300;
        for (int t = 0; t < seq_len; ++t)
        {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d)
                dot += static_cast<double>(hQ[qh * head_dim + d]) *
                       static_cast<double>(hK[static_cast<std::size_t>(t) * kv_dim + kvh * head_dim + d]);
            scores[t] = dot * static_cast<double>(scale);
            max_s = std::max(max_s, scores[t]);
        }
        double denom = 0.0;
        for (int t = 0; t < seq_len; ++t)
        {
            scores[t] = std::exp(scores[t] - max_s);
            denom += scores[t];
        }
        for (int d = 0; d < head_dim; ++d)
        {
            double acc = 0.0;
            for (int t = 0; t < seq_len; ++t)
                acc += scores[t] * static_cast<double>(hV[static_cast<std::size_t>(t) * kv_dim + kvh * head_dim + d]);
            refOut[qh * head_dim + d] = static_cast<float>(acc / denom);
        }
    }

    // 1. Prove GPU cuda_convert_tensor_to_q8_1_hadamard matches CPU quantizeHeadToQ81Host 0-ULP
    //    for both FullHead (PostRotary) and SplitNoPE64 (PreRotary).
    Buffer<float> dK_fp32(hK.size()), dV_fp32(hV.size()), dQ(hQ.size()), dOut(refOut.size());
    dK_fp32.upload(hK.data(), stream);
    dV_fp32.upload(hV.data(), stream);
    dQ.upload(hQ.data(), stream);

    const std::size_t total_blocks = static_cast<std::size_t>(seq_len) * n_kv_heads * bph;
    Buffer<Q8_1Block> dK_q8_raw(total_blocks), dV_q8_raw(total_blocks);
    Buffer<Q8_1Block> dK_q8_had(total_blocks), dV_q8_had(total_blocks);
    Buffer<Q8_1Block> dK_q8_split(total_blocks);

    ASSERT_TRUE(cuda_convert_tensor_to_q8_1_hadamard(
        dK_fp32.data, TensorType::FP32, dK_q8_raw.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::None), 0, stream));
    ASSERT_TRUE(cuda_convert_tensor_to_q8_1_hadamard(
        dV_fp32.data, TensorType::FP32, dV_q8_raw.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::None), 0, stream));
    ASSERT_TRUE(cuda_convert_tensor_to_q8_1_hadamard(
        dK_fp32.data, TensorType::FP32, dK_q8_had.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::FullHead), 0, stream));
    ASSERT_TRUE(cuda_convert_tensor_to_q8_1_hadamard(
        dV_fp32.data, TensorType::FP32, dV_q8_had.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::FullHead), 0, stream));
    ASSERT_TRUE(cuda_convert_tensor_to_q8_1_hadamard(
        dK_fp32.data, TensorType::FP32, dK_q8_split.data, seq_len, kv_dim, head_dim,
        static_cast<std::uint8_t>(kv_hadamard::KVHadamardBasis::SplitNoPE64), rotary_dim, stream));
    check(cudaStreamSynchronize(stream));

    const auto gpuK_had = dK_q8_had.download(stream);
    const auto gpuV_had = dV_q8_had.download(stream);
    const auto gpuK_split = dK_q8_split.download(stream);

    std::vector<float> scratch(head_dim);
    std::vector<Q8_1Block> cpuBlk(bph);
    for (int t = 0; t < seq_len; ++t)
    {
        for (int h = 0; h < n_kv_heads; ++h)
        {
            const std::size_t off = (static_cast<std::size_t>(t) * n_kv_heads + h) * bph;
            const float *k_src = hK.data() + static_cast<std::size_t>(t) * kv_dim + h * head_dim;
            const float *v_src = hV.data() + static_cast<std::size_t>(t) * kv_dim + h * head_dim;
            kv_hadamard::quantizeHeadToQ81Host(k_src, cpuBlk.data(), scratch.data(), head_dim, kv_hadamard::KVHadamardBasis::FullHead, 0);
            ASSERT_EQ(std::memcmp(gpuK_had.data() + off, cpuBlk.data(), bph * sizeof(Q8_1Block)), 0)
                << "FullHead K GPU vs CPU Q8_1Block bit mismatch at t=" << t << " h=" << h;
            kv_hadamard::quantizeHeadToQ81Host(v_src, cpuBlk.data(), scratch.data(), head_dim, kv_hadamard::KVHadamardBasis::FullHead, 0);
            ASSERT_EQ(std::memcmp(gpuV_had.data() + off, cpuBlk.data(), bph * sizeof(Q8_1Block)), 0)
                << "FullHead V GPU vs CPU Q8_1Block bit mismatch at t=" << t << " h=" << h;
            kv_hadamard::quantizeHeadToQ81Host(k_src, cpuBlk.data(), scratch.data(), head_dim, kv_hadamard::KVHadamardBasis::SplitNoPE64, rotary_dim);
            ASSERT_EQ(std::memcmp(gpuK_split.data() + off, cpuBlk.data(), bph * sizeof(Q8_1Block)), 0)
                << "SplitNoPE64 K GPU vs CPU Q8_1Block bit mismatch at t=" << t << " h=" << h;
        }
    }

    // 2. Run cudaQwenSparseAttention on raw Q8_1 vs Hadamard FullHead Q8_1 vs SplitNoPE64 Q8_1.
    //    Prove Hadamard Q8_1 achieves >= 3x lower output RMSE against FP64 spatial reference!
    std::vector<std::int32_t> hSel(QwenSparseSelected, 0);
    for (int t = 0; t < seq_len; ++t)
        hSel[static_cast<std::size_t>(t)] = t;
    std::vector<std::int32_t> hCnt(1, seq_len);
    const QwenSparseReplay hReplay{seq_len - 1, 1, 0};

    Buffer<std::int32_t> dSel(QwenSparseSelected), dCnt(1);
    Buffer<QwenSparseReplay> dReplay(1);
    Buffer<QwenSparseAttentionPartial> dPartials(static_cast<std::size_t>(n_q_heads) * 64);
    dSel.upload(hSel.data(), stream);
    dCnt.upload(hCnt.data(), stream);
    dReplay.upload(&hReplay, stream);

    auto runQsaQ81 = [&](const Q8_1Block *k_ptr, kv_hadamard::KVHadamardBasis k_basis,
                         const Q8_1Block *v_ptr, kv_hadamard::KVHadamardBasis v_basis,
                         int k_rotary_dim) -> double {
        QwenSparseAttention attn{};
        attn.query = dQ.data;
        attn.output = dOut.data;
        attn.gpu_partials = dPartials.data;
        attn.selected = dSel.data;
        attn.selected_count = dCnt.data;
        attn.replay = dReplay.data;
        attn.row_capacity = 1;
        attn.token_capacity = seq_len;
        attn.query_heads = n_q_heads;
        attn.kv_heads = n_kv_heads;
        attn.arithmetic = QwenSparseAttentionArithmetic::FixedFP32;
        attn.kv.keys.codec = TensorType::Q8_1;
        attn.kv.keys.layout = QwenSparseNativeLayout::TokenMajor;
        attn.kv.keys.data = k_ptr;
        attn.kv.keys.head_stride_bytes = static_cast<std::size_t>(bph) * sizeof(Q8_1Block);
        attn.kv.keys.token_stride_bytes = static_cast<std::size_t>(n_kv_heads) * bph * sizeof(Q8_1Block);
        attn.kv.keys.q81_hadamard_basis = k_basis;
        attn.kv.keys.q81_hadamard_rotary_dim = k_rotary_dim;
        attn.kv.values = attn.kv.keys;
        attn.kv.values.data = v_ptr;
        attn.kv.values.q81_hadamard_basis = v_basis;
        attn.kv.values.q81_hadamard_rotary_dim = 0;
        cudaQwenSparseAttention(attn, stream);
        check(cudaStreamSynchronize(stream));
        const auto got = dOut.download(stream);
        double sse = 0.0;
        for (std::size_t i = 0; i < refOut.size(); ++i)
        {
            const double diff = static_cast<double>(got[i]) - static_cast<double>(refOut[i]);
            sse += diff * diff;
        }
        return std::sqrt(sse / static_cast<double>(refOut.size()));
    };

    const double rmse_raw = runQsaQ81(
        dK_q8_raw.data, kv_hadamard::KVHadamardBasis::None,
        dV_q8_raw.data, kv_hadamard::KVHadamardBasis::None, 0);
    const double rmse_full = runQsaQ81(
        dK_q8_had.data, kv_hadamard::KVHadamardBasis::FullHead,
        dV_q8_had.data, kv_hadamard::KVHadamardBasis::FullHead, 0);
    const double rmse_split = runQsaQ81(
        dK_q8_split.data, kv_hadamard::KVHadamardBasis::SplitNoPE64,
        dV_q8_had.data, kv_hadamard::KVHadamardBasis::FullHead, rotary_dim);

    EXPECT_LT(rmse_full * 3.0, rmse_raw)
        << "Expected >=3x QSA Q8_1 RMSE reduction with FullHead Hadamard: raw="
        << rmse_raw << " full=" << rmse_full;
    EXPECT_LT(rmse_split * 3.0, rmse_raw)
        << "Expected >=3x QSA Q8_1 RMSE reduction with SplitNoPE64 Hadamard: raw="
        << rmse_raw << " split=" << rmse_split;

    check(cudaStreamDestroy(stream));
}

/**
 * @test SM80+ Tensor Core 1-row/CTA all-prefix `Q8_1` FA2 (`selectedAttentionQ81PrefillFA2Sparse1RowTC`):
 *       Certifies all 6 GQA topologies, `None` / `FullHead` / `SplitNoPE64` Hadamard K/V bases, ring wrap,
 *       optional sigmoid gate, exact all-head `FixedFP32` observations, `0B` local/stack spills, split-tail
 *       reduction (`row = 159`), large-to-small partial/empty replay (`160 -> 19 -> 0 -> 160`), and dynamic
 *       prefix transitions (`2500 -> 0 -> 512 -> 1024 -> 2036 -> 2500`) inside ONE captured CUDA graph!
 */
TEST(CUDAQwenSparseAttention, Q81PrefillFA2Sparse1RowTCNoCutoffAndReplay)
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
        GTEST_SKIP() << "CUDA device unavailable";

    struct Topo
    {
        const char *name;
        int qStart, qHeads, kvStart, kvHeads;
        bool useGate;
        int ringOrigin;
        kv_hadamard::KVHadamardBasis kBasis;
        kv_hadamard::KVHadamardBasis vBasis;
        int kRotaryDim;
    };
    const std::vector<Topo> topos = {
        {"TP1_24Q_2KV_None_Gate",       0, 24, 0, 2, true,  0,    kv_hadamard::KVHadamardBasis::None,        kv_hadamard::KVHadamardBasis::None,     0},
        {"TP2_12Q_1KV_FullHad_Ring",   12, 12, 1, 1, false, 777,  kv_hadamard::KVHadamardBasis::FullHead,    kv_hadamard::KVHadamardBasis::FullHead, 0},
        {"TP4_6Q_1KV_SplitNoPE_Gate",   6,  6, 0, 1, true,  1337, kv_hadamard::KVHadamardBasis::SplitNoPE64, kv_hadamard::KVHadamardBasis::FullHead, 64},
        {"TP8_3Q_1KV_None",            18,  3, 1, 1, false, 0,    kv_hadamard::KVHadamardBasis::None,        kv_hadamard::KVHadamardBasis::None,     0},
        {"Straddle_3Q_2KV_FullHad",    10,  3, 0, 2, true,  513,  kv_hadamard::KVHadamardBasis::FullHead,    kv_hadamard::KVHadamardBasis::FullHead, 0},
        {"Single_1Q_1KV_SplitNoPE",     5,  1, 0, 1, false, 0,    kv_hadamard::KVHadamardBasis::SplitNoPE64, kv_hadamard::KVHadamardBasis::FullHead, 64},
    };

    constexpr int rowCap = 160, cap = 4096, sparsePrefix = 2500, bph = 8;
    for (const auto &tp : topos)
    {
        SCOPED_TRACE(tp.name);
        Fixture f(rowCap, sparsePrefix, cap, QwenSparseScalar::FP16);

        std::uint32_t rng = 0x81c0de19u ^ static_cast<std::uint32_t>(tp.qStart * 23 + tp.qHeads * 41 + int(tp.kBasis) * 97);
        auto nextF = [&]() -> float {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            return float(int(rng & 511u) - 256) / 180.0f;
        };

        std::vector<float> hQ(std::size_t(rowCap) * tp.qHeads * 256u);
        std::vector<float> hK_fp32(std::size_t(cap) * tp.kvHeads * 256u);
        std::vector<float> hV_fp32(std::size_t(cap) * tp.kvHeads * 256u);
        for (float &v : hQ) v = nextF();
        for (float &v : hK_fp32) v = nextF() * 0.6f;
        for (float &v : hV_fp32) v = nextF() * 0.4f;

        Buffer<float> dQ(hQ.size()), dK_fp32(hK_fp32.size()), dV_fp32(hV_fp32.size());
        dQ.upload(hQ.data(), f.stream);
        dK_fp32.upload(hK_fp32.data(), f.stream);
        dV_fp32.upload(hV_fp32.data(), f.stream);

        const std::size_t totalBlocks = std::size_t(cap) * tp.kvHeads * bph;
        Buffer<Q8_1Block> dK_q8(totalBlocks), dV_q8(totalBlocks);
        ASSERT_TRUE(cuda_convert_tensor_to_q8_1_hadamard(
            dK_fp32.data, TensorType::FP32, dK_q8.data, cap, tp.kvHeads * 256, 256,
            static_cast<std::uint8_t>(tp.kBasis), tp.kRotaryDim, f.stream));
        ASSERT_TRUE(cuda_convert_tensor_to_q8_1_hadamard(
            dV_fp32.data, TensorType::FP32, dV_q8.data, cap, tp.kvHeads * 256, 256,
            static_cast<std::uint8_t>(tp.vBasis), 0, f.stream));

        std::vector<float> hGate;
        Buffer<float> dGate(std::size_t(rowCap) * tp.qHeads * 256u);
        if (tp.useGate)
        {
            hGate.resize(std::size_t(rowCap) * tp.qHeads * 256u);
            for (float &g : hGate) g = nextF();
            dGate.upload(hGate.data(), f.stream);
        }

        QwenSparseAttention a = f.attention;
        a.arithmetic = QwenSparseAttentionArithmetic::FixedFP32;
        a.query = dQ.data;
        a.gate = tp.useGate ? dGate.data : nullptr;
        a.query_heads = tp.qHeads;
        a.query_head_start = tp.qStart;
        a.kv_heads = tp.kvHeads;
        a.kv_head_start = tp.kvStart;
        a.kv.addressing = QwenSparseKVAddressing::FixedLogicalView;
        a.kv.logical_view = {.logical_row_origin = tp.ringOrigin, .physical_row_capacity = cap};
        a.kv.row_parameters = nullptr;
        a.kv.keys.codec = TensorType::Q8_1;
        a.kv.keys.layout = QwenSparseNativeLayout::TokenMajor;
        a.kv.keys.data = dK_q8.data;
        a.kv.keys.head_stride_bytes = std::size_t(bph) * sizeof(Q8_1Block);
        a.kv.keys.token_stride_bytes = std::size_t(tp.kvHeads) * bph * sizeof(Q8_1Block);
        a.kv.keys.q81_hadamard_basis = tp.kBasis;
        a.kv.keys.q81_hadamard_rotary_dim = tp.kRotaryDim;
        a.kv.values = a.kv.keys;
        a.kv.values.data = dV_q8.data;
        a.kv.values.q81_hadamard_basis = tp.vBasis;
        a.kv.values.q81_hadamard_rotary_dim = 0;

        Buffer<float> dOut(std::size_t(rowCap) * tp.qHeads * 256u);
        Buffer<QwenSparseAttentionObservation> dObs(std::size_t(rowCap) * tp.qHeads);
        Buffer<QwenSparseAttentionPartial> dParts(std::size_t(rowCap) * tp.qHeads * 8u);
        a.output = dOut.data;
        a.observations = dObs.data;
        a.gpu_partials = dParts.data;

        LocalCudaCapGraph capG(f.stream);
        check(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        cudaQwenSparseAttention(a, f.stream);
        check(cudaStreamEndCapture(f.stream, &capG.graph));
        assertZeroLocalMemory(capG.graph, tp.name);
        check(cudaGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

        // Build scalar 1-row oracle (exercises selectedAttentionQ81RegQ1 + reduceAttentionPartitions<Q8_1>).
        Buffer<float> dRefOut(std::size_t(tp.qHeads) * 256u);
        Buffer<QwenSparseAttentionPartial> dRefParts(std::size_t(tp.qHeads) * 8u);
        Buffer<QwenSparseReplay> dRefReplay(1);
        auto runScalarOracleRow = [&](int prefix, int row) -> std::vector<float> {
            const QwenSparseReplay r1{prefix + row, 1, 0};
            dRefReplay.upload(&r1, f.stream);
            auto refA = a;
            refA.row_capacity = 1;
            refA.replay = dRefReplay.data;
            refA.query = dQ.data + std::size_t(row) * tp.qHeads * 256u;
            refA.gate = tp.useGate ? (dGate.data + std::size_t(row) * tp.qHeads * 256u) : nullptr;
            refA.selected = f.selected.data + std::size_t(row) * QwenSparseSelected;
            refA.selected_count = f.count.data + row;
            refA.output = dRefOut.data;
            refA.gpu_partials = dRefParts.data;
            refA.observations = nullptr;
            cudaQwenSparseAttention(refA, f.stream);
            check(cudaStreamSynchronize(f.stream));
            return dRefOut.download(f.stream);
        };

        std::vector<std::int32_t> sel(std::size_t(rowCap) * QwenSparseSelected, 0);
        std::vector<std::int32_t> cnt(rowCap, 0);
        auto fillSelection = [&](int prefix, int live) {
            std::fill(cnt.begin(), cnt.end(), 0);
            for (int r = 0; r < live; ++r)
            {
                const int vis = prefix + r + 1;
                auto *dst = sel.data() + std::size_t(r) * QwenSparseSelected;
                if (vis <= QwenSparseSelected)
                {
                    cnt[r] = vis;
                    for (int t = 0; t < vis; ++t) dst[t] = t;
                }
                else
                {
                    const int tot = 2048 + (vis & 3);
                    cnt[r] = tot;
                    const int baseShift = (r * 7) % (vis - tot + 1);
                    for (int t = 0; t < tot; ++t) dst[t] = baseShift + t;
                }
            }
            f.selected.upload(sel.data(), f.stream);
            f.count.upload(cnt.data(), f.stream);
            f.replay = {prefix, live, 0};
            f.state.upload(&f.replay, f.stream);
            check(cudaStreamSynchronize(f.stream));
        };

        fillSelection(sparsePrefix, rowCap);
        capG.launch();
        const auto outFull = dOut.download(f.stream);
        const auto obsFull = dObs.download(f.stream);

        for (const int r : {0, 18, 159})
        {
            const auto refRow = runScalarOracleRow(sparsePrefix, r);
            for (std::size_t i = 0; i < refRow.size(); ++i)
            {
                const float got = outFull[std::size_t(r) * tp.qHeads * 256u + i];
                ASSERT_TRUE(std::isfinite(got));
                ASSERT_NEAR(got, refRow[i], 1.5e-3f) << tp.name << " sparse r=" << r << " idx=" << i;
            }
            for (int h = 0; h < tp.qHeads; ++h)
            {
                const auto &o = obsFull[std::size_t(r) * tp.qHeads + h];
                ASSERT_EQ(o.selected_tokens, static_cast<std::uint32_t>(cnt[r])) << tp.name;
                ASSERT_EQ(o.key_elements, static_cast<std::uint64_t>(cnt[r]) * 256u) << tp.name;
                ASSERT_EQ(o.value_elements, static_cast<std::uint64_t>(cnt[r]) * 256u) << tp.name;
            }
        }

        // Large-to-small replay (160 -> 19 -> 0) on the SAME captured graph!
        fillSelection(sparsePrefix, 19);
        capG.launch();
        const auto out19 = dOut.download(f.stream);
        const auto obs19 = dObs.download(f.stream);
        ASSERT_EQ(std::memcmp(outFull.data(), out19.data(), std::size_t(19) * tp.qHeads * 256u * sizeof(float)), 0)
            << tp.name;
        for (int r = 19; r < rowCap; ++r)
            for (int h = 0; h < tp.qHeads; ++h)
                ASSERT_EQ(obs19[std::size_t(r) * tp.qHeads + h].selected_tokens, 0u) << tp.name;

        fillSelection(sparsePrefix, 0);
        capG.launch();
        const auto obs0 = dObs.download(f.stream);
        for (int r = 0; r < rowCap; ++r)
            for (int h = 0; h < tp.qHeads; ++h)
                ASSERT_EQ(obs0[std::size_t(r) * tp.qHeads + h].selected_tokens, 0u) << tp.name;

        // Dynamic prefix transitions on the SAME captured graph: sparse(2500) -> short(0,512) -> split(1024) -> straddle(2036) -> sparse(2500)!
        for (const int dynPrefix : {0, 512, 1024, 2036})
        {
            fillSelection(dynPrefix, 32);
            capG.launch();
            const auto outDyn = dOut.download(f.stream);
            for (const int r : {0, 15, 31})
            {
                const auto refRow = runScalarOracleRow(dynPrefix, r);
                for (std::size_t i = 0; i < refRow.size(); ++i)
                {
                    const float got = outDyn[std::size_t(r) * tp.qHeads * 256u + i];
                    ASSERT_TRUE(std::isfinite(got));
                    ASSERT_NEAR(got, refRow[i], 1.5e-3f) << tp.name << " dynPrefix=" << dynPrefix << " r=" << r;
                }
            }
        }

        fillSelection(sparsePrefix, rowCap);
        capG.launch();
        const auto outAgain = dOut.download(f.stream);
        ASSERT_EQ(std::memcmp(outFull.data(), outAgain.data(), outFull.size() * sizeof(float)), 0) << tp.name;
    }
}
} // namespace llaminar2::qwen4exp::CUDAQwenSparseAttention
