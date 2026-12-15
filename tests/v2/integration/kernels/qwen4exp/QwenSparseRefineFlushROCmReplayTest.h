/**
 * @file QwenSparseRefineFlushROCmReplayTest.h
 * @brief Focused captured-graph replay regression for multi-wave `refineAndSelectSingleCTAKernel`
 *        `n_buf > 0` flush synchronization and downstream `Sparse1Row` prefill attention.
 *
 * Reproduces the cross-wave LDS race where:
 *   1. `if (tid == 0) s.wave_cnt[0] = na;` raced with Waves 1..3 reading `s.wave_cnt[0..3]`,
 *      causing `ab >= 256` out-of-bounds writes past `s.hist[255]` and corrupting `p.selected`;
 *   2. Missing `__syncthreads()` at `if (n_buf > 0)` entry raced with fast 1024-pool
 *      `s.ambig_blk[pos++]` writes and `s.wave_cnt` reads before flush.
 *
 * Exercises `M = 64 > 16` (routing directly through `screenPoolsQ8Tiled16x64BF16<256>` ->
 * `refineAndSelectSingleCTAKernel` -> `selectedAttentionFP16PrefillFA2Sparse1Row<false, true>`)
 * over `4,096` pools (`16,384` tokens, 4 x 1,024-pool chunks) with mixed `DefIn`/`Ambiguous`
 * waves across 16 captured replays and partial-row resets, proving strict `0-ULP` (`memcmp == 0`)
 * parity against the exact FP32 oracle and zero `Sparse1Row` index-validation traps.
 */
#pragma once

namespace llaminar2::qwen4exp::ROCmQwenSparseAttention
{

TEST(QSA_SUITE, RefineSingleCTAMultiWaveFlushAndSparse1RowReplay)
{
    struct LocalCapGraph final
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        explicit LocalCapGraph(hipStream_t s) : stream(s) {}
        ~LocalCapGraph()
        {
            if (stream) (void)hipStreamSynchronize(stream);
            if (exec) (void)hipGraphExecDestroy(exec);
            if (graph) (void)hipGraphDestroy(graph);
        }
        void launch()
        {
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
        }
    };

    constexpr int rows = 64;
    constexpr int ctx = 16384;
    constexpr int prefix = ctx - rows;
    constexpr int heads = 6;
    Fixture f(rows, prefix, ctx, QwenSparseScalar::FP16, heads);

    // Construct correlated multi-chunk pools mixing high-score DefIn clusters and dense
    // ambiguous bands across all 4 waves so every 1024-pool chunk exercises n_buf > 0 flushes.
    std::vector<float> hPools(std::size_t(f.blocks) * 128);
    std::vector<float> hQuery(std::size_t(rows) * 512);
    auto nextU = [seed = 0x51a7c0deu]() mutable -> std::uint32_t {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto nextUnit = [&]() -> float {
        return static_cast<float>(nextU() & 0xffffu) * (2.0f / 65535.0f) - 1.0f;
    };
    for (int b = 0; b < f.blocks; ++b)
    {
        // Periodic hot/ambiguous/cold bands across all 4 waves of each 1024-pool chunk.
        const int waveSlot = (b & 1023) >> 8;
        const float amp = ((b % 17) == 0) ? 2.6f : ((waveSlot == 0 || waveSlot == 2) ? 1.15f : 1.05f);
        for (int d = 0; d < 128; ++d)
            hPools[std::size_t(b) * 128 + d] = amp * (0.4f + 0.6f * nextUnit());
    }
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < 512; ++i)
            hQuery[std::size_t(r) * 512 + i] = 0.35f + 0.65f * nextUnit();

    Buffer<QwenSparsePoolQ8Record> dPoolsQ8(f.blocks);
    Buffer<QwenSparseQueryQ8Meta> dQueryMeta(rows);
    Buffer<std::int32_t> dSel(f.selected.size), dCnt(f.count.size);
    Buffer<float> dScores(f.scores.size);
    Buffer<float> dOutQ8(f.output.size);

    auto refIdx = f.indexer;
    refIdx.pool_selection = QwenSparsePoolSelection::Bounded1024_1024;
    refIdx.pooled_keys_q8 = nullptr;
    refIdx.query_q8_meta = nullptr;

    auto q8Idx = refIdx;
    q8Idx.pooled_keys_q8 = dPoolsQ8.data;
    q8Idx.query_q8_meta = dQueryMeta.data;
    q8Idx.scores = dScores.data;
    q8Idx.selected = dSel.data;
    q8Idx.selected_count = dCnt.data;

    auto refAtt = f.attention;
    refAtt.arithmetic = QwenSparseAttentionArithmetic::TileFP16WithFP32Totals;
    auto q8Att = refAtt;
    q8Att.selected = dSel.data;
    q8Att.selected_count = dCnt.data;
    q8Att.output = dOutQ8.data;

    LocalCapGraph capG(f.stream);
    check(hipStreamBeginCapture(f.stream, hipStreamCaptureModeThreadLocal));
    rocmQwenSparseIndexer(q8Idx, f.stream);
    rocmQwenSparseAttention(q8Att, f.stream);
    check(hipStreamEndCapture(f.stream, &capG.graph));
    check(hipGraphInstantiate(&capG.exec, capG.graph, nullptr, nullptr, 0));

    const std::vector<std::int32_t> selPoison(f.selected.size, -91);
    const std::vector<std::int32_t> cntPoison(f.count.size, -92);
    const std::vector<float> outPoison(f.output.size, -123.5f);

    for (const int liveRows : {rows, 33, rows})
    {
        f.pools.upload(hPools.data(), f.stream);
        f.query.upload(hQuery.data(), f.stream);
        f.selected.upload(selPoison.data(), f.stream);
        f.count.upload(cntPoison.data(), f.stream);
        f.output.upload(outPoison.data(), f.stream);
        f.replay = {prefix, liveRows, 0};
        f.state.upload(&f.replay, f.stream);
        rocmQwenSparseIndexer(refIdx, f.stream);
        rocmQwenSparseAttention(refAtt, f.stream);
        check(hipStreamSynchronize(f.stream));
        const auto sRef = f.selected.download(f.stream);
        const auto cRef = f.count.download(f.stream);
        const auto oRef = f.output.download(f.stream);

        // Replay 16 times per geometry to expose any cross-wave LDS race deterministically.
        const int repeats = (liveRows == rows) ? 16 : 4;
        for (int rep = 0; rep < repeats; ++rep)
        {
            f.pools.upload(hPools.data(), f.stream);
            rocmQwenSparseQuantizePoolsRange(f.pools.data, dPoolsQ8.data, 0, f.blocks, f.stream);
            dSel.upload(selPoison.data(), f.stream);
            dCnt.upload(cntPoison.data(), f.stream);
            dOutQ8.upload(outPoison.data(), f.stream);
            check(hipStreamSynchronize(f.stream));
            capG.launch();

            const auto sQ8 = dSel.download(f.stream);
            const auto cQ8 = dCnt.download(f.stream);
            const auto oQ8 = dOutQ8.download(f.stream);
            ASSERT_EQ(std::memcmp(cRef.data(), cQ8.data(), std::size_t(rows) * sizeof(std::int32_t)), 0)
                << "selected_count mismatch at liveRows=" << liveRows << " rep=" << rep;
            for (int r = 0; r < liveRows; ++r)
            {
                const int cnt = cRef[r];
                ASSERT_GT(cnt, 0);
                ASSERT_LE(cnt, QwenSparseSelected);
                const auto *refRow = sRef.data() + std::size_t(r) * QwenSparseSelected;
                const auto *q8Row = sQ8.data() + std::size_t(r) * QwenSparseSelected;
                ASSERT_EQ(std::memcmp(refRow, q8Row, std::size_t(cnt) * sizeof(std::int32_t)), 0)
                    << "selected indices mismatch at liveRows=" << liveRows << " rep=" << rep << " row=" << r;
            }
            const std::size_t liveOutElems = std::size_t(liveRows) * heads * 256u;
            ASSERT_EQ(std::memcmp(oRef.data(), oQ8.data(), liveOutElems * sizeof(float)), 0)
                << "Sparse1Row output mismatch at liveRows=" << liveRows << " rep=" << rep;
        }
    }
}

} // namespace llaminar2::qwen4exp::ROCmQwenSparseAttention
