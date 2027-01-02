/**
 * @file DeepSeekV4HopperPreSumReplay.inc
 * @brief Compare complete fixed-row cooperative capture against independently
 * captured ingress, attention and projection on the same recorded inputs.
 *
 * Continue across compact carry boundaries and reset without recapture. Compare
 * every public word, including issued split partitions, but not scratch in the
 * unused suffix of a score row, channel payloads for absent head lanes, or
 * a partition that was never published. Check every issued split header,
 * including the zero-logit identities for a final eight-head half-tile.
 */
#if CUDART_VERSION >= 13000
#include <chrono>
#include <cstdio>
#include "backends/BackendManager.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4VerifierUndo.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeIngress.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeOutput.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DraftHead.h"
#include "kernels/common/FloatingPointVerifierLaunch.h"

TEST_F(DeepSeekV4CUDAKernels, HopperPreSumReplay)
{
    replayFixedPreSum(DecodeAttentionLayout::HopperPreSum);
}

TEST_F(DeepSeekV4CUDAKernels, GeneralCompressedPreSumReplay)
{
    replayFixedPreSum(DecodeAttentionLayout::GeneralPreSum);
}

/** @test The dataflow equals the same independent reference, reuses its bank from launch to launch and survives the wrap of the launch number. */
TEST_F(DeepSeekV4CUDAKernels, PreAttentionFlowReplay)
{
    replayFixedPreSum(DecodeAttentionLayout::HopperFlow);
}

/**
 * @test The pre-attention grids of several rows against serial decode: one recorded forward for rows at consecutive positions must leave every
 *       result of every row and the whole committed state exactly as the one-row dataflow leaves them when it is launched once per row, and
 *       after the restore of rejected rows the committed state must be the one that serial decode of the kept rows leaves.
 *
 * The rows share the weights, the raw ring and the compressor state of one layer, and each has its own activations, position and bank. The
 * start positions make the rows cross the ends of 4-row and 128-row intervals, the wrap of the raw ring and the end of the context. All three
 * kinds of layers are covered. The test ends with the mean time of a launch; that number is a diagnostic of this build, not a Release timing.
 */
TEST_F(DeepSeekV4CUDAKernels, PreAttentionRowsFlowEqualsSerialRows)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace projection = llaminar2::cuda;
    using Bank = decode_flow::PreAttentionBank;
    using Half = projection::FloatingDecodeProjection;
    constexpr unsigned most = decode_flow::PreAttentionRowsSchedule::kMaxRows;
    constexpr int groups = int(decode_flow::PreAttentionSchedule::kGroups), rank = 1024, hidden = 4096, hc = 4, mixWidth = (2 + hc) * hc, dim = 512,
        heads = groups * 8, reduction = groups * rank, idxHeads = 64, idxDim = 128, wide = 2 * dim, window = 128, topK = 512, context = 1048576;
    constexpr std::uint64_t generation = 14;
    constexpr float poison = -797.f;
    constexpr float unwritten = -911.125f; ///< In the projections before a launch.
    static constexpr RowExtent one{1, nullptr};
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Requires the Hopper pre-sum";
    if (!decode_flow::PreAttentionSchedule::of(decode_flow::kResidents * unsigned(hardware.multiProcessorCount), 64u).admits(32u))
        GTEST_SKIP() << "The dataflow needs more SMs than this device has";
    llaminar2::initializeCUDAHardwareMetadata();
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));

    /** Random E4M3 codes with different factors in neighbouring blocks: the BF16 matrix that the binding names and its planes from the production packer. */
    struct Exact
    {
        DeviceBuffer<std::uint16_t> wide;
        DeviceBuffer<std::uint8_t> plane;
        std::size_t cells;
        Exact(unsigned rows, unsigned width, unsigned seed) : wide(std::size_t(rows) * width), plane(SharedFP8Geometry::weightPlane(rows, width).bytes()), cells(wide.count)
        {
            using Encoding = SharedFP8WeightEncoding;
            std::mt19937 random(seed);
            std::vector<std::uint8_t> exponents(plane.count - cells), packed(plane.count);
            for (auto &e : exponents) e = static_cast<std::uint8_t>(113u + random() % 5u);
            std::vector<std::uint16_t> values(cells);
            for (std::size_t i = 0; i < cells; ++i)
            {
                auto code = static_cast<std::uint8_t>(random());
                if ((code & 127u) == 127u) --code;
                values[i] = static_cast<std::uint16_t>(qat::bitsOf(Encoding::decode(code, exponents[i / width / 128u * (width / 128u) + i % width / 128u])) >> 16);
            }
            Encoding::packLosslessly(values, rows, width, std::span(packed).first(cells), std::span(packed).subspan(cells));
            if (cudaMemcpy(wide.data, values.data(), cells * sizeof(std::uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(plane.data, packed.data(), packed.size(), cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("exact FP8 fixture upload failed");
        }
        decode_flow::ExactMatrix operand() const { return {plane.data, plane.data + cells}; }
    };
    Exact queryA{1024u, 4096u, 3101u}, rawKV{512u, 4096u, 3102u}, queryB{16384u, 1024u, 3103u}, indexQuery{8192u, 1024u, 3104u}, outputA{4096u, 4096u, 3105u},
        outputB{4096u, 4096u, 3106u};
    // Weights and constants of the layer.
    DeviceBuffer<float> matrix(mixWidth * hc * hidden), scale(3), base(mixWidth), gain(hidden), queryGain(rank), rawGain(dim), sinks(heads);
    DeviceBuffer<std::uint16_t> halfMatrix(std::size_t(wide) * hidden);
    upload(matrix, randomVector(matrix.count, 3942, 0.02f));
    {
        std::vector<std::uint16_t> half(halfMatrix.count);
        const auto reference = randomVector(half.size(), 3921, 0.03f);
        for (std::size_t word = 0; word < half.size(); ++word) half[word] = static_cast<std::uint16_t>(qat::bitsOf(reference[word]) >> 16);
        upload(halfMatrix, half);
    }
    upload(scale, std::vector<float>{0.25f, 0.50f, 0.375f});
    upload(base, randomVector(base.count, 3934, 0.05f));
    {
        std::vector<float> columnGain(gain.count);
        for (std::size_t c = 0; c < columnGain.size(); ++c) columnGain[c] = 0.875f + float(c % 127u) / 2048.f;
        upload(gain, columnGain);
    }
    upload(queryGain, std::vector<float>(queryGain.count, 1.125f));
    upload(rawGain, std::vector<float>(rawGain.count, 0.93125f));
    upload(sinks, randomVector(heads, 3907, 0.1f));
    const auto positiveRope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const RopePolicy bottleneckRope{.ropeDim = 0};
    const PackedKVEntryFormat fmt{dim, 64};
    const PackedIndexerKeyFormat keyFmt{idxDim, IndexerStorage::HopperE4M3};

    enum Region { Mixes, Normalized, Post, Comb, QueryA, QueryB, RawKV, CompKV, CompScore, IndexKV, IndexScore, IndexWeights, IndexQuery, RegionCount };
    const std::array<int, RegionCount> widths{mixWidth, hidden, hc, hc * hc, rank, heads * dim, dim, wide, wide, 2 * idxDim, 2 * idxDim, idxHeads, idxHeads * idxDim};
    /** Activations and results of one row. */
    struct RowBuffers
    {
        std::array<std::unique_ptr<DeviceBuffer<float>>, RegionCount> regions;
        DeviceBuffer<float> trunk, prior, attention, partial, low, sum, scores;
        DeviceBuffer<std::int32_t> ids;
        RowBuffers(const std::array<int, RegionCount> &widths, int pitch)
            : trunk(hc * hidden), prior(hidden), attention(heads * dim), partial(deepSeekV4SparseAttentionPartialElements(heads, dim)), low(reduction), sum(hidden),
              scores(pitch), ids(topK)
        {
            for (unsigned i = 0; i < RegionCount; ++i) regions[i] = std::make_unique<DeviceBuffer<float>>(widths[i]);
        }
    };
    DeviceBuffer<std::int32_t> positions(most);
    // Banks, arrivals and scratch of all rows as in the verifier workspace, and behind them bytes that no launch may touch.
    constexpr std::size_t rowBytes = most * decode_flow::kPreRowBytes, guardBytes = sizeof(decode_flow::PreAttentionRowScratch);
    constexpr std::uint8_t dirty = 0xa5u;
    DeviceBuffer<std::uint8_t> storage(rowBytes + guardBytes);
    const auto rowStorage = decode_flow::PreAttentionRowStorage::at(storage.data, most);
    const auto rowMemory = rowStorage.rows;
    DeviceBuffer<std::uint8_t> ring(window * fmt.entryBytes());

    for (const int ratio : {0, 128, 4})
    {
        SCOPED_TRACE(ratio);
        const int pitch = ratio ? context / ratio : 1;
        std::vector<std::unique_ptr<RowBuffers>> rows;
        for (unsigned r = 0; r < most; ++r) rows.push_back(std::make_unique<RowBuffers>(widths, pitch));
        /** Committed state of one compressor, for all rows. */
        struct Carry
        {
            CompressorGeometry geometry;
            DeviceBuffer<float> kv, score, bias;
            DeviceBuffer<std::uint8_t> pool;
            explicit Carry(CompressorGeometry g) : geometry(g), kv(g.stateRows() * g.projectionWidth()), score(kv.count), bias(g.ratio * g.projectionWidth()), pool(g.poolRows * g.entryBytes()) {}
            backend::IngressCompactStateBinding bind(const std::int32_t *position, const backend::DecodeCompressorInputs &input, const float *gain, RopePolicy rope) const
            {
                return {{one, geometry, position, input.kv.output, input.score.output, bias.data, kv.data, score.data, gain, 1e-6f, rope, pool.data}, kv.data, score.data};
            }
        };
        std::optional<Carry> attentionCarry, indexerCarry;
        if (ratio) attentionCarry.emplace(CompressorGeometry{ratio, dim, context / ratio, CompressedStream::Attention, 64});
        if (ratio == 4) indexerCarry.emplace(CompressorGeometry{4, idxDim, context / ratio, CompressedStream::Indexer, 0, IndexerStorage::HopperE4M3});
        const std::array carries{attentionCarry ? &*attentionCarry : nullptr, indexerCarry ? &*indexerCarry : nullptr};
        for (auto *carry : carries)
            if (carry) upload(carry->bias, randomVector(carry->bias.count, 4115, 0.125f));
        const auto makePool = [&](int size, bool idx) {
            const int stride = idx ? keyFmt.entryBytes() : fmt.entryBytes();
            std::vector<std::uint8_t> pool(std::size_t(size) * stride);
            const auto seed = randomVector(1024 * dim, idx ? 4943 : 4967, 0.25f);
            for (int i = 0; i < size; ++i)
            {
                auto *dst = pool.data() + std::size_t(i) * stride;
                if (i >= 1024) std::memcpy(dst, dst - 1024 * stride, stride);
                else if (idx) qat::packIndexerKey(keyFmt, seed.data() + i * dim, dst);
                else qat::packKVEntry(fmt, seed.data() + i * dim, dst);
            }
            return pool;
        };
        const auto ringSeed = makePool(window, false);
        std::array<std::vector<std::uint8_t>, 2> poolSeeds;
        for (int i = 0; i < 2; ++i)
            if (carries[i]) poolSeeds[i] = makePool(pitch, i == 1);

        std::vector<backend::NativeAttentionProgram> programs;
        for (unsigned r = 0; r < most; ++r)
        {
            auto &row = *rows[r];
            const std::int32_t *const position = positions.data + r;
            const auto ptr = [&](Region region) { return row.regions[region]->data; };
            const auto bf16 = [&](Region region, const std::uint16_t *weights, int width) {
                return backend::DecodeProjectionOutput{Half{Half::Encoding::BF16, weights, widths[region], width}, ptr(region), widths[region]};
            };
            backend::DecodeIngressBinding inv{
                .mixes = {Half{Half::Encoding::FP32, matrix.data, mixWidth, hc * hidden}, ptr(Mixes), mixWidth},
                .read = {.extent = one, .hc = hc, .hidden = hidden, .trunk = row.trunk.data, .mixes = ptr(Mixes), .scale = scale.data, .base = base.data,
                         .gain = gain.data, .output = ptr(Normalized), .post = ptr(Post), .comb = ptr(Comb)},
                .queryA = bf16(QueryA, queryA.wide.data, hidden),
                .queryBottleneck = {one, 1, rank, true, 1e-6f, queryGain.data, bottleneckRope, false, ActivationQuant::None, position, ptr(QueryA)},
                .queryB = bf16(QueryB, queryB.wide.data, rank),
                .queryFinish = {one, heads, dim, true, 1e-6f, nullptr, positiveRope, false, ActivationQuant::None, position, ptr(QueryB)},
                .rawKV = bf16(RawKV, rawKV.wide.data, hidden),
                .rawFinish = {one, 1, dim, true, 1e-6f, rawGain.data, positiveRope, false, ActivationQuant::FP8NopeBF16Rope, position, ptr(RawKV)},
                .codes = {},
                .scales = {}};
            if (ratio)
            {
                auto a = bf16(CompKV, halfMatrix.data, hidden), b = bf16(CompScore, halfMatrix.data, hidden);
                if (ratio == 128)
                {
                    a.columns = b.columns = dim;
                    std::get<Half>(a.weights).columns = dim;
                    std::get<Half>(b.weights).columns = dim;
                }
                inv.compressor = backend::DecodeCompressorInputs{a, b};
                inv.compressor->state = attentionCarry->bind(position, *inv.compressor, rawGain.data, positiveRope);
                inv.priorFFN = backend::IngressFFN{{one, hc, hidden, row.prior.data, ptr(Post), ptr(Comb), row.trunk.data, row.trunk.data}, nullptr};
            }
            if (ratio == 4)
            {
                inv.indexer = backend::DecodeIndexerInputs{{bf16(IndexKV, halfMatrix.data, hidden), bf16(IndexScore, halfMatrix.data, hidden)},
                    bf16(IndexWeights, halfMatrix.data, hidden), bf16(IndexQuery, indexQuery.wide.data, rank),
                    {one, idxHeads, idxDim, false, 1e-6f, nullptr, positiveRope, false, ActivationQuant::HadamardE4M3, position, ptr(IndexQuery)}};
                inv.indexer->compressor.state = indexerCarry->bind(position, inv.indexer->compressor, rawGain.data, positiveRope);
            }
            const auto access = ratio == 4 ? CompressedAccess::Selected : ratio ? CompressedAccess::All : CompressedAccess::None;
            backend::NativeAttentionBinding sparse{llaminar2::DeviceRowRange::fullyActive(1),
                {one, heads, fmt, window, ratio, topK, access, 1.f / std::sqrt(float(dim)), positiveRope, position, ptr(QueryB), ptr(RawKV), ring.data,
                 ratio ? attentionCarry->pool.data : nullptr, ratio == 4 ? row.ids.data : nullptr, sinks.data, row.attention.data, row.partial.data,
                 kDeepSeekV4SparseAttentionChunks},
                {one, fmt, window, position, ptr(RawKV), ring.data},
                std::nullopt,
                backend::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw};
            if (ratio == 4)
            {
                sparse.indexer = IndexerTopKArgs{one, idxHeads, keyFmt, ratio, topK, pitch, 1, position, ptr(IndexQuery), ptr(IndexWeights), 1.f / 64.f,
                                                 indexerCarry->pool.data, row.scores.data, row.ids.data};
                sparse.admittedContext = context;
            }
            sparse.flow = rowStorage.banks + r;
            sparse.exact = {queryA.operand(), rawKV.operand(), queryB.operand(), indexQuery.operand(), outputA.operand(), outputB.operand()};
            const backend::AttentionOutputPartialBinding output{
                {one, groups, rank, hidden, WeightFormat::BF16, outputA.wide.data, row.attention.data, row.low.data},
                Half{Half::Encoding::BF16, outputB.wide.data, hidden, reduction}, {row.sum.data, hidden}, hidden, {}, {}, sparse.raw};
            programs.push_back(backend::NativeAttentionProgram::preparePreSum(device, inv, sparse, output, generation,
                llaminar2::NativeCoResidencyReservation::none(), DecodeAttentionLayout::HopperFlow));
        }
        {
            // Only the banks and the arrivals are cleared, as in production.
            std::vector<std::uint8_t> image(storage.count, dirty);
            std::fill_n(image.begin(), reinterpret_cast<std::uint8_t *>(rowMemory.scratch) - storage.data, std::uint8_t{0});
            upload(storage, image);
        }
        std::vector<std::unique_ptr<llaminar2::CUDAGraphCapture>> serial;
        for (unsigned r = 0; r < most; ++r)
        {
            serial.push_back(std::make_unique<llaminar2::CUDAGraphCapture>(stream_, ordinal));
            ASSERT_TRUE(serial.back()->beginCapture());
            programs[r].record(stream_, generation);
            ASSERT_TRUE(serial.back()->endCapture());
            ASSERT_TRUE(serial.back()->instantiate());
        }
        // The committed state of the layer and the inputs of all rows, as they are before a forward at `start`.
        const auto seed = [&](int start) {
            upload(ring, ringSeed);
            for (int i = 0; i < 2; ++i)
                if (auto *carry = carries[i])
                {
                    upload(carry->kv, randomVector(carry->kv.count, 4116, 0.125f));
                    upload(carry->score, randomVector(carry->score.count, 4117, 0.125f));
                    upload(carry->pool, poolSeeds[i]);
                }
            std::vector<std::int32_t> at(most);
            for (unsigned r = 0; r < most; ++r) at[r] = start + int(r);
            upload(positions, at);
            for (unsigned r = 0; r < most; ++r)
            {
                auto &row = *rows[r];
                for (int j = 0; j < RegionCount; ++j)
                    upload(*row.regions[j], std::vector<float>(row.regions[j]->count, ratio && (j == Post || j == Comb) ? 0.25f : unwritten));
                for (auto *b : {&row.attention, &row.partial, &row.low, &row.sum, &row.scores}) upload(*b, std::vector<float>(b->count, poison));
                upload(row.ids, std::vector<std::int32_t>(row.ids.count, 117527));
                upload(row.trunk, randomVector(row.trunk.count, 4349 + start + 7 * r, 0.23f));
                upload(row.prior, randomVector(row.prior.count, 4449 + start + 7 * r, 0.125f));
            }
            CUDA_OK(cudaStreamSynchronize(stream_));
        };
        /** @return Ring, carries and the pool entries that a position below `end` can read. Later entries are not state yet. */
        const auto committed = [&](int end) {
            std::vector<std::uint8_t> image = download(ring);
            for (int i = 0; i < 2; ++i)
                if (auto *carry = carries[i])
                {
                    for (auto *b : {&carry->kv, &carry->score})
                    {
                        const auto values = download(*b);
                        const auto *const bytes = reinterpret_cast<const std::uint8_t *>(values.data());
                        image.insert(image.end(), bytes, bytes + values.size() * sizeof(float));
                    }
                    const auto pool = download(carry->pool);
                    image.insert(image.end(), pool.begin(), pool.begin() + std::size_t(end / ratio) * (i ? keyFmt.entryBytes() : fmt.entryBytes()));
                }
            return image;
        };
        // Rows of a draft block: the same projections, but every row sees the committed window and the whole block, and nothing is committed.
        for (const unsigned count : {1u, 2u, 5u, most})
        {
            if (ratio) break; // A draft layer has a raw window only.
            SCOPED_TRACE(count);
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto draft = backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(count), rowMemory, generation,
                llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::DraftBlock);
            llaminar2::CUDAGraphCapture block(stream_, ordinal);
            ASSERT_TRUE(block.beginCapture());
            draft.record(stream_, generation);
            ASSERT_TRUE(block.endCapture());
            ASSERT_EQ(block.computeNodeCount(), 1u);
            ASSERT_TRUE(block.instantiate());
            const auto wideA = download(outputA.wide), wideB = download(outputB.wide);
            const auto weight = [](std::uint16_t half) { return double(std::bit_cast<float>(std::uint32_t(half) << 16)); };
            // The kernel rounds the input of a product to two E4M3 values. On random operands of this shape that moves a result by 5e-4 to 8e-4 of the largest one;
            // the limit is the one of replayFixedPreSum() for a single product. So each product is compared for the input that it really had.
            constexpr double productLimit = 0.002;
            double worstAttention = 0., worstLow = 0., worstSum = 0., worstBetween = 0.;
            // The attention kernel of the drafter that computes whole layers follows the same rule, on the same inputs.
            DeviceBuffer<float> blockQuery(std::size_t(count) * heads * dim), blockKeys(std::size_t(count) * dim), blockOutput(blockQuery.count);
            for (const int start : {0, 2, 123, 128, 2045, 2})
            {
                SCOPED_TRACE(start);
                const auto projections = [&] {
                    std::vector<std::vector<float>> all;
                    for (unsigned r = 0; r < count; ++r)
                    {
                        all.push_back(download(rows[r]->trunk));
                        for (int j = 0; j < RegionCount; ++j) all.push_back(download(*rows[r]->regions[j]));
                    }
                    return all;
                };
                const auto results = [&](unsigned r) { return std::array{download(rows[r]->attention), download(rows[r]->low), download(rows[r]->sum)}; };
                const auto same = [](const std::vector<float> &x, const std::vector<float> &y) {
                    return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
                };
                seed(start);
                for (unsigned r = 0; r < count; ++r) ASSERT_TRUE(serial[r]->launch());
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto expected = projections();
                const auto alone = results(0);
                seed(start);
                ASSERT_TRUE(block.launch());
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto actual = projections();
                for (std::size_t i = 0; i < expected.size(); ++i)
                    ASSERT_TRUE(same(actual[i], expected[i])) << "row " << i / (RegionCount + 1) << " differs from serial decode in region " << int(i % (RegionCount + 1)) - 1;
                ASSERT_EQ(download(ring), ringSeed) << "a draft must not commit its rows";
                // One row in a window that is not full sees what a decode row sees, in the same order.
                if (count == 1u && start < window)
                {
                    const auto own = results(0);
                    for (std::size_t i = 0; i < own.size(); ++i) ASSERT_TRUE(same(own[i], alone[i])) << "result " << i << " of a single draft row differs from decode";
                }
                std::vector<float> query, keys, reference(std::size_t(count) * heads * dim), context(std::size_t(window) * dim);
                std::vector<std::int32_t> at;
                for (unsigned r = 0; r < count; ++r)
                {
                    const auto q = download(*rows[r]->regions[QueryB]), k = download(*rows[r]->regions[RawKV]);
                    query.insert(query.end(), q.begin(), q.end());
                    keys.insert(keys.end(), k.begin(), k.end());
                    at.push_back(start + int(r));
                }
                const auto sink = download(sinks);
                runCPUDeepSeekV4DSparkBlockAttention({.blockRows = int(count), .heads = heads, .format = fmt, .window = window, .scale = 1.f / std::sqrt(float(dim)),
                    .rope = positiveRope, .positions = at.data(), .query = query.data(), .blockKV = keys.data(), .ring = ringSeed.data(), .sinks = sink.data(),
                    .output = reference.data()}, context);
                upload(blockQuery, query);
                upload(blockKeys, keys);
                runCUDADeepSeekV4DSparkBlockAttention({.blockRows = int(count), .heads = heads, .format = fmt, .window = window, .scale = 1.f / std::sqrt(float(dim)),
                    .rope = positiveRope, .positions = positions.data, .query = blockQuery.data, .blockKV = blockKeys.data, .ring = ring.data, .sinks = sinks.data,
                    .output = blockOutput.data}, stream_);
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto standalone = download(blockOutput);
                /** @return Largest error in units of the largest reference value. */
                const auto distance = [](std::span<const float> values, const auto &wanted) {
                    double error = 0., largest = 0.;
                    for (std::size_t i = 0; i < values.size(); ++i)
                    {
                        if (!std::isfinite(values[i])) return std::numeric_limits<double>::infinity();
                        error = std::max(error, std::fabs(double(values[i]) - double(wanted[i])));
                        largest = std::max(largest, std::fabs(double(wanted[i])));
                    }
                    return largest > 0. ? error / largest : std::numeric_limits<double>::infinity();
                };
                for (unsigned r = 0; r < count; ++r)
                {
                    const auto [attention, low, sum] = results(r);
                    worstAttention = std::max(worstAttention, distance(attention, std::span(reference).subspan(std::size_t(r) * heads * dim, std::size_t(heads) * dim)));
                    const auto rule = std::span(reference).subspan(std::size_t(r) * heads * dim, std::size_t(heads) * dim);
                    const auto other = std::span(standalone).subspan(std::size_t(r) * heads * dim, std::size_t(heads) * dim);
                    worstBetween = std::max(worstBetween, distance(attention, other));
                    // The CPU rotates by other FP32 angles. The angle of a pair is a multiple of the position, and so is its rounding error.
                    EXPECT_LT(distance(attention, rule), 2e-6 + std::ldexp(double(at[r]), -22)) << "row " << r;
                    if (r + 1u != count) continue; // The double products of one row take long enough.
                    std::vector<double> rankRow(reduction), full(hidden);
                    for (int n = 0; n < reduction; ++n)
                        for (int k = 0; k < hidden; ++k) rankRow[n] += weight(wideA[std::size_t(n) * hidden + k]) * attention[std::size_t(n / rank) * hidden + k];
                    for (int n = 0; n < hidden; ++n)
                        for (int k = 0; k < reduction; ++k) full[n] += weight(wideB[std::size_t(n) * reduction + k]) * low[k];
                    worstLow = std::max(worstLow, distance(low, rankRow));
                    worstSum = std::max(worstSum, distance(sum, full));
                }
            }
            EXPECT_LT(worstBetween, 2e-6) << "both kernels on the card have the same rule and the same angles";
            EXPECT_LT(worstLow, productLimit);
            EXPECT_LT(worstSum, productLimit);
            std::printf("PRE_ROWS_FLOW draft rows=%u attention_error=%.2e low_rank_error=%.2e sum_error=%.2e other_kernel=%.2e\n", count, worstAttention, worstLow, worstSum, worstBetween);
            if (count == most)
            {
                constexpr unsigned draftSeats = 6u;
                DeviceBuffer<std::uint8_t> draftSeatRings(draftSeats * ring.count);
                DeviceBuffer<std::uint32_t> draftSeatWord(1);
                const backend::PreAttentionSeats draftSeatsArg{.seat = draftSeatWord.data, .ring = draftSeatRings.data};
                backend::PreAttentionSeats badRing = draftSeatsArg;
                badRing.ring = nullptr;
                EXPECT_THROW((void)backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(count), rowMemory, generation,
                    llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::DraftBlock, &badRing), std::invalid_argument);
                EXPECT_THROW((void)backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(count), rowMemory, generation,
                    llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::DraftBlock, &draftSeatsArg, 2u), std::invalid_argument);
                const auto seatedDraft = backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(count), rowMemory, generation,
                    llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::DraftBlock, &draftSeatsArg);
                llaminar2::CUDAGraphCapture seatedBlock(stream_, ordinal);
                ASSERT_TRUE(seatedBlock.beginCapture());
                seatedDraft.record(stream_, generation);
                ASSERT_TRUE(seatedBlock.endCapture());
                ASSERT_EQ(seatedBlock.computeNodeCount(), 1u);
                ASSERT_TRUE(seatedBlock.instantiate());
                for (const unsigned s : {0u, 3u, 5u})
                    for (const int start : {0, 123, 2045})
                    {
                        SCOPED_TRACE(::testing::Message() << "draftSeat=" << s << " start=" << start);
                        std::vector<std::uint8_t> bank(draftSeats * ring.count, 0x5bu);
                        std::copy(ringSeed.begin(), ringSeed.end(), bank.begin() + std::ptrdiff_t(s) * std::ptrdiff_t(ring.count));
                        upload(draftSeatRings, bank);
                        upload(draftSeatWord, std::vector<std::uint32_t>{s});
                        seed(start);
                        ASSERT_TRUE(block.launch());
                        CUDA_OK(cudaStreamSynchronize(stream_));
                        std::vector<std::array<std::vector<float>, 3>> wanted;
                        for (unsigned r = 0; r < count; ++r) wanted.push_back({download(rows[r]->attention), download(rows[r]->low), download(rows[r]->sum)});
                        seed(start);
                        ASSERT_TRUE(seatedBlock.launch());
                        CUDA_OK(cudaStreamSynchronize(stream_));
                        for (unsigned r = 0; r < count; ++r)
                        {
                            const std::array<std::vector<float>, 3> got{download(rows[r]->attention), download(rows[r]->low), download(rows[r]->sum)};
                            for (std::size_t k = 0; k < 3; ++k)
                                ASSERT_EQ(std::memcmp(got[k].data(), wanted[r][k].data(), got[k].size() * sizeof(float)), 0)
                                    << "row " << r << " result " << k << " differed from single-ring DraftBlock";
                        }
                        ASSERT_EQ(download(draftSeatRings), bank) << "seated DraftBlock must not write any seat ring";
                    }
            }
        }
        // Rows of a serving body: each belongs to another request, with its own position, raw window, carry and pages.
        {
            constexpr unsigned seats = 8, pageTokens = 256, pagesPerRequest = 264;
            const std::array<std::size_t, 2> entryBytes{std::size_t(fmt.entryBytes()), std::size_t(keyFmt.entryBytes())};
            const unsigned perPage = ratio ? pageTokens / unsigned(ratio) : 0u;
            const std::array<std::size_t, 2> sectionAt{0u, (perPage * entryBytes[0] + 255u) / 256u * 256u};
            const std::size_t frameBytes = sectionAt[1] + (ratio == 4 ? (perPage * entryBytes[1] + 255u) / 256u * 256u : 0u) + 256u;
            using llaminar2::serving_pages::PageEntry;
            using llaminar2::serving_pages::PagePlace;
            const std::size_t frameCount = std::size_t(seats) * pagesPerRequest;
            DeviceBuffer<std::uint8_t> seatRings(seats * ring.count), frames(frameCount * frameBytes);
            DeviceBuffer<PageEntry> pageTable(frameCount);
            DeviceBuffer<std::uint32_t> seatOfRow(most);
            std::array<std::unique_ptr<DeviceBuffer<float>>, 2> seatKV, seatScore;
            std::vector<PageEntry> tableImage(frameCount);
            for (std::size_t i = 0; i < frameCount; ++i) tableImage[i] = PageEntry::make(PagePlace::Resident, static_cast<std::uint32_t>((i * 1009u + 17u) % frameCount)); // 1009 divides no frame count here.
            upload(pageTable, tableImage);
            backend::PreAttentionSeats state{.seat = seatOfRow.data, .ring = seatRings.data};
            for (int i = 0; i < 2; ++i)
                if (carries[i])
                {
                    seatKV[i] = std::make_unique<DeviceBuffer<float>>(seats * carries[i]->kv.count);
                    seatScore[i] = std::make_unique<DeviceBuffer<float>>(seats * carries[i]->kv.count);
                    (i ? state.indexer : state.attention) = backend::PreAttentionSeats::Compressor{seatKV[i]->data, seatScore[i]->data,
                        PagedEntries::of(frames.data, sectionAt[i], frameBytes, pageTable.data, pagesPerRequest, std::uint32_t(entryBytes[i]), pageTokens, unsigned(ratio))};
                }
            const auto placeOf = [&](int i, unsigned seat, unsigned entry) {
                return std::size_t(tableImage[seat * pagesPerRequest + entry / perPage].index()) * frameBytes + sectionAt[i] + entry % perPage * entryBytes[i];
            };
            /** The state of one request before the body. Every seat has other rows. */
            struct Request { std::vector<std::uint8_t> ring; std::array<std::vector<float>, 2> kv, score; std::array<std::vector<std::uint8_t>, 2> pool; };
            std::vector<Request> before(seats);
            for (unsigned seat = 0; seat < seats; ++seat)
            {
                auto &q = before[seat];
                q.ring = ringSeed;
                std::rotate(q.ring.begin(), q.ring.begin() + std::ptrdiff_t(seat * 17u * entryBytes[0]), q.ring.end());
                for (int i = 0; i < 2; ++i)
                    if (carries[i])
                    {
                        q.kv[i] = randomVector(carries[i]->kv.count, 5116 + int(seat), 0.125f);
                        q.score[i] = randomVector(carries[i]->score.count, 5217 + int(seat), 0.125f);
                        const std::size_t entries = std::size_t(pagesPerRequest) * perPage;
                        q.pool[i].resize(entries * entryBytes[i]);
                        for (std::size_t e = 0; e < entries; ++e)
                            std::memcpy(q.pool[i].data() + e * entryBytes[i], poolSeeds[i].data() + (e + seat * 131u) % 1024u % std::size_t(pitch) * entryBytes[i], entryBytes[i]);
                    }
            }
            const auto rowMemoryAt = [&](unsigned r, int position) {
                auto &row = *rows[r];
                for (int j = 0; j < RegionCount; ++j)
                    upload(*row.regions[j], std::vector<float>(row.regions[j]->count, ratio && (j == Post || j == Comb) ? 0.25f : unwritten));
                for (auto *b : {&row.attention, &row.partial, &row.low, &row.sum, &row.scores}) upload(*b, std::vector<float>(b->count, poison));
                upload(row.ids, std::vector<std::int32_t>(row.ids.count, 117527));
                upload(row.trunk, randomVector(row.trunk.count, 6349 + position + 7 * int(r), 0.23f));
                upload(row.prior, randomVector(row.prior.count, 6449 + position + 7 * int(r), 0.125f));
            };
            const auto resultsOf = [&](unsigned r, bool ranked) {
                auto &row = *rows[r];
                std::vector<std::pair<const char *, std::vector<float>>> all;
                all.emplace_back("streams", download(row.trunk));
                for (int j = 0; j < RegionCount; ++j)
                    if ((j != IndexQuery && j != IndexWeights) || ratio != 4 || ranked) all.emplace_back("projection", download(*row.regions[j]));
                all.emplace_back("attention", download(row.attention));
                all.emplace_back("low-rank row", download(row.low));
                all.emplace_back("output", download(row.sum));
                if (ratio == 4)
                {
                    const auto ids = download(row.ids);
                    all.emplace_back("shortlist", std::vector<float>(ids.begin(), ids.end()));
                }
                return all;
            };
            const auto sameFloats = [](const std::vector<float> &x, const std::vector<float> &y) { return x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size() * sizeof(float)); };
            const auto patch = [](auto &image, std::size_t offset, const auto *from, std::size_t count) { std::copy_n(from, count, image.begin() + std::ptrdiff_t(offset)); };
            EXPECT_THROW((void)backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(4), rowMemory, generation,
                llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::Seats, &state, 0u), std::invalid_argument);
            EXPECT_THROW((void)backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(4), rowMemory, generation,
                llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::Seats, &state, 3u), std::invalid_argument);
            EXPECT_THROW((void)backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(4), rowMemory, generation,
                llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::Verifier, nullptr, 2u), std::invalid_argument);
            struct Shape { unsigned count, width; };
            for (const auto [count, width] : std::array<Shape, 9>{{{1u, 1u}, {3u, 1u}, {4u, 1u}, {most, 1u}, {2u, 2u}, {4u, 2u}, {most, 2u}, {6u, 3u}, {most, most}}})
            {
                SCOPED_TRACE("count=" + std::to_string(count) + " width=" + std::to_string(width));
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto body = backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(count), rowMemory, generation,
                    llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::Seats, &state, width);
                llaminar2::CUDAGraphCapture served(stream_, ordinal);
                ASSERT_TRUE(served.beginCapture());
                body.record(stream_, generation);
                ASSERT_TRUE(served.endCapture());
                ASSERT_EQ(served.computeNodeCount(), 1u);
                ASSERT_TRUE(served.instantiate());
                struct Case { std::array<int, most> position; std::array<std::uint32_t, most> seat; };
                const auto runsOf = [&](const std::vector<int> &starts, const std::vector<std::uint32_t> &chosenSeats) {
                    Case c{};
                    for (unsigned r = 0; r < most; ++r)
                    {
                        const unsigned g = r / width, k = r % width;
                        c.position[r] = starts.at(g) + int(k);
                        c.seat[r] = chosenSeats.at(g);
                    }
                    return c;
                };
                std::vector<Case> cases;
                if (width == 1u)
                {
                    cases = {
                        {{0, 2047, 5, 32767, 2048, 127, 255, 65663}, {3, 0, 7, 1, 6, 2, 5, 4}},
                        {{3, 3, 3, 3, 3, 3, 3, 3}, {5, 4, 3, 2, 1, 0, 7, 6}}, // Every row completes an entry.
                        {{65663, 700, 65535, 127, 2051, 65662, 65791, 2047}, {0, 1, 2, 3, 4, 5, 6, 7}}, // Rows with one and with two waves of keys, the longer one first.
                        {{127, 65663, 255, 65791, 1, 66000, 2046, 32764}, {7, 6, 5, 4, 3, 2, 1, 0}},
                        {{2050, 40003, 10000, 0, 32765, 126, 3, 65535}, {2, 7, 1, 4, 0, 6, 3, 5}},
                    };
                }
                else
                {
                    // Multi-row requests: unranked (no scoring, late index commit) and ranked, crossing mod-4, mod-128 and multi-wave boundaries.
                    cases = {
                        runsOf({2, 126, 254, 700}, {5, 2, 7, 0}),
                        runsOf({0, 3, 127, 2}, {1, 4, 0, 6}),
                        runsOf({2047, 32766, 65662, 125}, {3, 0, 6, 5}),
                        runsOf({65662, 2, 2046, 32765}, {7, 1, 4, 2}),
                    };
                }
                for (const auto &c : cases)
                {
                    SCOPED_TRACE(c.position[0]);
                    // Two requests never share a seat. A list that is shorter than the rows of the schedule would repeat seat zero.
                    std::vector<unsigned> requestsOf(seats);
                    for (unsigned r = 0; r < count; r += width) ++requestsOf.at(c.seat[r]);
                    ASSERT_TRUE(std::all_of(requestsOf.begin(), requestsOf.end(), [](unsigned n) { return n <= 1u; })) << "this case gives one seat to two requests";
                    bool ranked = false;
                    for (unsigned r = 0; r < count; ++r) ranked |= (c.position[r] + 1) / 4 > topK;
                    const std::vector<std::int32_t> at(c.position.begin(), c.position.end());
                    // Each request alone, on state that lies in one piece.
                    std::vector<decltype(resultsOf(0u, true))> expected;
                    std::vector<Request> after = before;
                    for (unsigned r = 0; r < count; ++r)
                    {
                        auto &q = after[c.seat[r]];
                        upload(ring, q.ring);
                        for (int i = 0; i < 2; ++i)
                            if (auto *carry = carries[i])
                            {
                                upload(carry->kv, q.kv[i]);
                                upload(carry->score, q.score[i]);
                                CUDA_OK(cudaMemcpy(carry->pool.data, q.pool[i].data(), std::min(q.pool[i].size(), carry->pool.count), cudaMemcpyHostToDevice));
                            }
                        upload(positions, at);
                        rowMemoryAt(r, at[r]);
                        CUDA_OK(cudaStreamSynchronize(stream_));
                        ASSERT_TRUE(serial[r]->launch());
                        CUDA_OK(cudaStreamSynchronize(stream_));
                        expected.push_back(resultsOf(r, ranked));
                        q.ring = download(ring);
                        for (int i = 0; i < 2; ++i)
                            if (auto *carry = carries[i])
                            {
                                q.kv[i] = download(carry->kv);
                                q.score[i] = download(carry->score);
                                CUDA_OK(cudaMemcpy(q.pool[i].data(), carry->pool.data, std::min(q.pool[i].size(), carry->pool.count), cudaMemcpyDeviceToHost));
                            }
                    }
                    /** @return The memory of the session with these requests: rings, carries, frames. */
                    const auto sessionOf = [&](const std::vector<Request> &all) {
                        std::tuple<std::vector<std::uint8_t>, std::array<std::vector<float>, 4>, std::vector<std::uint8_t>> m;
                        std::get<0>(m).resize(seatRings.count);
                        std::get<2>(m).assign(frames.count, 0xa5u); // Padding.
                        for (unsigned seat = 0; seat < seats; ++seat)
                        {
                            patch(std::get<0>(m), seat * ring.count, all[seat].ring.data(), ring.count);
                            for (int i = 0; i < 2; ++i)
                                if (carries[i])
                                {
                                    const std::size_t cells = carries[i]->kv.count;
                                    for (auto *v : {&std::get<1>(m)[2 * i], &std::get<1>(m)[2 * i + 1]}) v->resize(seats * cells);
                                    patch(std::get<1>(m)[2 * i], seat * cells, all[seat].kv[i].data(), cells);
                                    patch(std::get<1>(m)[2 * i + 1], seat * cells, all[seat].score[i].data(), cells);
                                    for (unsigned e = 0; e < pagesPerRequest * perPage; ++e)
                                        patch(std::get<2>(m), placeOf(i, seat, e), all[seat].pool[i].data() + e * entryBytes[i], entryBytes[i]);
                                }
                        }
                        return m;
                    };
                    const auto [rings0, carries0, frames0] = sessionOf(before);
                    upload(seatRings, rings0);
                    upload(frames, frames0);
                    for (int i = 0; i < 2; ++i)
                        if (carries[i]) { upload(*seatKV[i], carries0[2 * i]); upload(*seatScore[i], carries0[2 * i + 1]); }
                    // PreAttentionSeats::seat has one seat per request (indexed by row / width); poison the tail to prove rows never read past requests.
                    std::vector<std::uint32_t> requestSeats(most, 99u);
                    for (unsigned g = 0; g < count / width; ++g) requestSeats[g] = c.seat[g * width];
                    upload(seatOfRow, requestSeats);
                    upload(positions, at);
                    for (unsigned r = 0; r < count; ++r) rowMemoryAt(r, at[r]);
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    ASSERT_TRUE(served.launch());
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    for (unsigned r = 0; r < count; ++r)
                    {
                        const auto actual = resultsOf(r, ranked);
                        ASSERT_EQ(actual.size(), expected[r].size());
                        for (std::size_t k = 0; k < actual.size(); ++k)
                            EXPECT_TRUE(sameFloats(actual[k].second, expected[r][k].second)) << "row " << r << " at " << at[r] << ": " << actual[k].first << " " << k << " differs from the request alone";
                    }
                    // The state of the requests has changed as it does alone, and nothing else has.
                    const auto [rings1, carries1, frames1] = sessionOf(after);
                    EXPECT_TRUE(download(seatRings) == rings1) << "raw windows";
                    EXPECT_TRUE(download(frames) == frames1) << "pages";
                    for (int i = 0; i < 2; ++i)
                        if (carries[i])
                        {
                            EXPECT_TRUE(sameFloats(download(*seatKV[i]), carries1[2 * i])) << "carried values of compressor " << i;
                            EXPECT_TRUE(sameFloats(download(*seatScore[i]), carries1[2 * i + 1])) << "carried scores of compressor " << i;
                        }
                    if (HasFailure()) break; // One case is enough; the sections behind this one still run.
                }
                if (width == 1u)
                for (const int start : {700, 32764})
                {
                    upload(positions, std::vector<std::int32_t>(most, start));
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return served.launch(); });
                    std::printf("PRE_ROWS_FLOW ratio=%d start=%d rows=%u seats mean_us_per_launch=%.1f cold=%.1f\n", ratio, start, count, warm, cold);
                }
                else
                {
                    const auto timingCase = runsOf({32764, 700, 2048, 127}, {0, 1, 2, 3});
                    upload(seatOfRow, std::vector<std::uint32_t>(timingCase.seat.begin(), timingCase.seat.end()));
                    upload(positions, std::vector<std::int32_t>(timingCase.position.begin(), timingCase.position.end()));
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return served.launch(); });
                    std::printf("PRE_ROWS_FLOW ratio=%d rows=%u width=%u seats mean_us_per_launch=%.1f cold=%.1f\n", ratio, count, width, warm, cold);
                }
            }
        }
        const auto undoBytes = programs[0].committedAttentionState().bytes(most);
        DeviceBuffer<std::uint8_t> saved(undoBytes), savedTwin(undoBytes), undoTable(backend::VerifierUndoProgram::tableBytes(2));
        for (auto *bank : {&saved, &savedTwin}) upload(*bank, std::vector<std::uint8_t>(bank->count)); // Their padding is never written.
        DeviceBuffer<std::int32_t> counts(2); // Rows of the forward, rows that stay.
        for (const unsigned count : {1u, 3u, 4u, most}) // From four rows on, other blocks commit the state of the index.
        {
            SCOPED_TRACE(count);
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto program = backend::NativeAttentionRowsProgram::prepare(device, std::span(programs).first(count), rowMemory,
                std::span<std::byte>{reinterpret_cast<std::byte *>(saved.data), saved.count}, generation);
            ASSERT_EQ(program.rows(), count);
            // The first layer of a forward saves for all layers. Here there is one, and a second descriptor of the same layer with its own bank.
            auto *const table = reinterpret_cast<VerifierUndoLayer *>(undoTable.data);
            auto twin = program.undo();
            twin.saved = savedTwin.data;
            backend::storeVerifierUndoLayer(program.undo(), table, stream_);
            backend::storeVerifierUndoLayer(twin, table + 1, stream_);
            const auto save = backend::VerifierSaveProgram::prepare(device, table, 2, positions.data, count);
            llaminar2::CUDAGraphCapture grouped(stream_, ordinal), alone(stream_, ordinal);
            ASSERT_TRUE(alone.beginCapture());
            program.record(stream_, generation);
            ASSERT_TRUE(alone.endCapture());
            ASSERT_TRUE(alone.instantiate());
            ASSERT_TRUE(grouped.beginCapture());
            save.record(stream_);
            program.record(stream_, generation);
            ASSERT_TRUE(grouped.endCapture());
            ASSERT_TRUE(grouped.instantiate());
            for (const int start : {0, 2, 123, 2045, 2048, 32764, 65660, context - int(most)}) // From 2048 on, only the last rows of six score their pool. At 65663 a layer with ratio 128 begins to need a second wave of keys.
            {
                SCOPED_TRACE(start);
                // A forward that ranks no pool computes neither the index query nor the weights of its heads, which serial decode still leaves behind.
                const bool ranked = (start + int(count)) / 4 > topK;
                std::vector<std::uint8_t> expected;
                for (const bool together : {false, true})
                {
                    seed(start);
                    if (together) ASSERT_TRUE(grouped.launch());
                    else
                        for (unsigned r = 0; r < count; ++r) ASSERT_TRUE(serial[r]->launch());
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    std::vector<std::uint8_t> image;
                    const auto keep = [&](const auto &buffer) {
                        const auto values = download(buffer);
                        const auto *const bytes = reinterpret_cast<const std::uint8_t *>(values.data());
                        image.insert(image.end(), bytes, bytes + values.size() * sizeof(values.front()));
                    };
                    for (unsigned r = 0; r < count; ++r)
                    {
                        auto &row = *rows[r];
                        keep(row.trunk);
                        for (int j = 0; j < RegionCount; ++j)
                        {
                            if ((j != IndexQuery && j != IndexWeights) || ratio != 4 || ranked) keep(*row.regions[j]);
                            else if (together)
                            {
                                const auto idle = download(*row.regions[j]);
                                ASSERT_TRUE(std::all_of(idle.begin(), idle.end(), [&](float v) { return v == unwritten; })) << "a projection of the index that nobody reads";
                            }
                        }
                        keep(row.attention);
                        keep(row.low);
                        keep(row.sum);
                        if (ratio == 4) keep(row.ids);
                        const auto block = download(row.sum);
                        ASSERT_TRUE(std::all_of(block.begin(), block.end(), [&](float v) { return std::isfinite(v) && v != poison; }));
                    }
                    keep(ring);
                    for (auto *carry : carries)
                        if (carry)
                        {
                            keep(carry->kv);
                            keep(carry->score);
                            keep(carry->pool);
                        }
                    if (!together)
                    {
                        expected = std::move(image);
                        continue;
                    }
                    ASSERT_EQ(image.size(), expected.size());
                    const auto [x, y] = std::mismatch(image.begin(), image.end(), expected.begin());
                    ASSERT_TRUE(x == image.end()) << "the rows differ from serial decode first in byte " << (x - image.begin()) << " of " << image.size();
                }
            }
            {
                // Rejected rows: after the restore the committed state is the one that serial decode of the kept rows leaves.
                const auto restore = backend::VerifierUndoProgram::prepare(device, std::span(&program.undo(), 1), most, counts.data, counts.data + 1,
                    std::span<const std::byte>{reinterpret_cast<const std::byte *>(undoTable.data), undoTable.count});
                for (const int start : {2, 123, 2045, 32764})
                    for (unsigned keep = 0; keep <= count; ++keep)
                    {
                        SCOPED_TRACE(start);
                        SCOPED_TRACE(keep);
                        seed(start);
                        for (unsigned r = 0; r < keep; ++r) ASSERT_TRUE(serial[r]->launch());
                        CUDA_OK(cudaStreamSynchronize(stream_));
                        const auto expected = committed(start + int(keep));
                        seed(start);
                        upload(counts, std::vector<std::int32_t>{std::int32_t(count), std::int32_t(keep)});
                        ASSERT_TRUE(grouped.launch());
                        restore.record(stream_);
                        CUDA_OK(cudaStreamSynchronize(stream_));
                        const auto actual = committed(start + int(keep));
                        ASSERT_EQ(actual.size(), expected.size());
                        const auto [x, y] = std::mismatch(actual.begin(), actual.end(), expected.begin());
                        ASSERT_TRUE(x == actual.end()) << "the restored state differs from serial decode of the kept rows first in byte " << (x - actual.begin());
                        const auto first = download(saved), second = download(savedTwin);
                        const auto used = program.undo().bytes(count);
                        ASSERT_TRUE(std::equal(first.begin(), first.begin() + std::ptrdiff_t(used), second.begin())) << "the save treats two layers differently";
                    }
            }
            // Mean time of a launch with the operands of the last replay. Every launch repeats the same work on the state that it left. The first positions are those
            // of short prompts, where no row scores its pool; the grid orders its work differently there.
            for (const std::int32_t from : {700, 32764})
            {
                std::vector<std::int32_t> at(most);
                std::iota(at.begin(), at.end(), from);
                upload(positions, at);
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto time = [&](auto &graph) {
                    const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return graph.launch(); });
                    std::printf("PRE_ROWS_FLOW ratio=%d start=%d rows=%u %s mean_us_per_launch=%.1f cold=%.1f\n", ratio, at.front(), &graph == &alone ? count : 1u,
                                &graph == &alone ? "grouped" : "one-row", warm, cold);
                };
                ASSERT_NO_FATAL_FAILURE(time(alone));
                if (count == 1u) ASSERT_NO_FATAL_FAILURE(time(*serial[0]));
            }
        }
        const auto image = download(storage);
        ASSERT_TRUE(std::all_of(image.begin() + std::ptrdiff_t(rowBytes), image.end(), [](std::uint8_t v) { return v == dirty; })) << "a launch wrote behind the memory of its rows";
    }
}

void DeepSeekV4CUDAKernels::replayFixedPreSum(DecodeAttentionLayout layout)
{
    const bool general = layout == DecodeAttentionLayout::GeneralPreSum, flow = layout == DecodeAttentionLayout::HopperFlow;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    const bool hopper = hardware.major == 9 && hardware.minor == 0;
    if (!general && !hopper) GTEST_SKIP() << "Requires the Hopper pre-sum";
    if (flow && !decode_flow::PreAttentionSchedule::of(decode_flow::kResidents * unsigned(hardware.multiProcessorCount - 1), 64u).admits(32u))
        GTEST_SKIP() << "The dataflow needs more SMs than this device has";
    llaminar2::initializeCUDAHardwareMetadata();
    /** Random E4M3 codes with a different factor in neighbouring blocks: a BF16 matrix for the reference and its planes from the production packer. */
    struct ExactFixture
    {
        DeviceBuffer<std::uint16_t> wide;
        DeviceBuffer<std::uint8_t> plane;
        std::size_t cells;
        ExactFixture(unsigned rows, unsigned width, unsigned seed)
            : wide(std::size_t(rows) * width), plane(SharedFP8Geometry::weightPlane(rows, width).bytes()), cells(wide.count)
        {
            using Encoding = SharedFP8WeightEncoding;
            std::mt19937 random(seed);
            std::vector<std::uint8_t> exponents(plane.count - cells), packed(plane.count);
            for (auto &e : exponents) e = static_cast<std::uint8_t>(113u + random() % 5u);
            std::vector<std::uint16_t> values(cells);
            for (std::size_t i = 0; i < cells; ++i)
            {
                auto code = static_cast<std::uint8_t>(random());
                if ((code & 127u) == 127u) --code; // no NaN
                values[i] = static_cast<std::uint16_t>(qat::bitsOf(Encoding::decode(code, exponents[i / width / 128u * (width / 128u) + i % width / 128u])) >> 16);
            }
            Encoding::packLosslessly(values, rows, width, std::span(packed).first(cells), std::span(packed).subspan(cells));
            if (cudaMemcpy(wide.data, values.data(), cells * sizeof(std::uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(plane.data, packed.data(), packed.size(), cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("exact FP8 fixture upload failed");
        }
        decode_flow::ExactMatrix operand() const { return {plane.data, plane.data + cells}; }
    };
    struct ExactWeights
    {
        ExactFixture queryA{1024u, 4096u, 2101u}, rawKV{512u, 4096u, 2102u}, queryB{16384u, 1024u, 2103u}, indexQuery{8192u, 1024u, 2104u},
            outputA{4096u, 4096u, 2105u}, outputB{4096u, 4096u, 2106u};
    };
    /**
     * The dataflow multiplies the exact FP8 projections on tensor cores, the program with phases in FP32 chains. Their results differ in the last bits of the
     * input row. A replay names these results; everything else has to be equal, and later replays of the dataflow have to repeat the first one bit for bit.
     */
    struct Rounded
    {
        /// Relative L2 distance of FP32 values, the same for results of the attention, share of different bytes, share of entries selected by one program only.
        enum class Kind { Values, Attention, Bytes, Entries };
        const char *name;
        std::size_t begin, end;
        double limit;
        Kind kind = Kind::Values;
    };
    std::map<std::string, double> distances;
    const auto compareRounded = [&](const std::vector<std::uint8_t> &expected, const std::vector<std::uint8_t> &observed, const std::vector<Rounded> &rounded) {
        std::size_t at = 0;
        bool exchanged = false;
        for (const auto &r : rounded)
        {
            ASSERT_LE(at, r.begin);
            ASSERT_EQ(std::memcmp(expected.data() + at, observed.data() + at, r.begin - at), 0) << "a result in front of " << r.name << " has the same arithmetic in both programs";
            at = r.end;
            double distance = 0, norm = 0;
            const auto words = [&](const std::vector<std::uint8_t> &image, auto type) {
                std::vector<decltype(type)> v((r.end - r.begin) / sizeof(type));
                std::memcpy(v.data(), image.data() + r.begin, r.end - r.begin);
                return v;
            };
            const bool values = r.kind == Rounded::Kind::Values || r.kind == Rounded::Kind::Attention;
            if (values)
            {
                const auto x = words(expected, float{}), y = words(observed, float{});
                for (std::size_t i = 0; i < x.size(); ++i)
                {
                    distance += (double(x[i]) - y[i]) * (double(x[i]) - y[i]);
                    norm += double(x[i]) * x[i];
                }
            }
            else if (r.kind == Rounded::Kind::Bytes)
                for (std::size_t i = r.begin; i < r.end; ++i, ++norm) distance += expected[i] != observed[i];
            else
            {
                // Entries at the cutoff have almost equal scores, so rounding may exchange a few of them.
                auto x = words(expected, std::int32_t{}), y = words(observed, std::int32_t{});
                std::ranges::sort(x);
                std::ranges::sort(y);
                std::vector<std::int32_t> common;
                std::ranges::set_intersection(x, y, std::back_inserter(common));
                norm = double(x.size());
                distance = norm - double(common.size());
                exchanged = distance != 0.;
            }
            const double relative = values ? std::sqrt(distance / norm) : distance / norm;
            distances[r.name] = std::max(distances[r.name], relative);
            // The pool repeats every key, so one key that crosses the cutoff exchanges several entries, and the attention moves with them.
            const double limit = exchanged && r.kind == Rounded::Kind::Attention ? 0.3 : r.limit;
            EXPECT_LE(relative, limit) << r.name;
        }
        ASSERT_EQ(std::memcmp(expected.data() + at, observed.data() + at, expected.size() - at), 0) << "behind the last rounded result";
    };
    std::optional<ExactWeights> exact;
    if (flow) ASSERT_NO_FATAL_FAILURE(exact.emplace());
    const auto replay = [&](int groups, int guard, IndexerStorage storage) {
        constexpr int rank = 1024;
        SCOPED_TRACE(groups);
        SCOPED_TRACE(guard);
        SCOPED_TRACE(static_cast<int>(storage));
        namespace backend = llaminar2::deepseek4::cuda;
        namespace projection = llaminar2::cuda;
        const auto device = llaminar2::DeviceId::cuda(ordinal);
        ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
        ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
        constexpr int hidden = 4096, hc = 4, mixWidth = (2 + hc) * hc, dim = 512;
        const int heads = groups * 8, reduction = groups * rank;
        constexpr int idxHeads = 64, idxDim = 128, wide = 2 * dim;
        SCOPED_TRACE(rank);
        constexpr RowExtent row{1, nullptr};
        enum Region
        {
            Mixes,
            Normalized,
            Post,
            Comb,
            QueryA,
            QueryB,
            RawKV,
            CompKV,
            CompScore,
            IndexKV,
            IndexScore,
            IndexWeights,
            IndexQuery,
            RegionCount
        };
        const std::array<int, RegionCount> widths{
            mixWidth, hidden, hc,         hc * hc,    rank,     heads * dim,      dim,
            wide,     wide,   2 * idxDim, 2 * idxDim, idxHeads, idxHeads * idxDim};
        std::array<std::unique_ptr<DeviceBuffer<float>>, RegionCount> banks;
        for (unsigned i = 0u; i < RegionCount; ++i)
            banks[i] = std::make_unique<DeviceBuffer<float>>(widths[i] + 2u * guard);
        const auto ptr = [&](Region region) { return banks[region]->data + guard; };
        DeviceBuffer<float> trunk(hc * hidden), scale(3), base(mixWidth), gain(hidden), queryGain(rank), rawGain(dim);
        DeviceBuffer<std::int32_t> positions(1);
        DeviceBuffer<float> matrix(mixWidth * hc * hidden);
        DeviceBuffer<std::uint16_t> halfMatrix(std::max(heads * dim, idxHeads * idxDim) * rank);
        upload(matrix, randomVector(matrix.count, 942, 0.02f));
        std::vector<std::uint16_t> half(halfMatrix.count);
        const auto halfReference = randomVector(half.size(), 921, 0.03f);
        for (std::size_t word = 0; word < half.size(); ++word)
            half[word] = static_cast<std::uint16_t>(qat::bitsOf(halfReference[word]) >> 16);
        upload(halfMatrix, half);
        upload(scale, std::vector<float>{0.25f, 0.50f, 0.375f});
        upload(base, randomVector(base.count, 934, 0.05f));
        // Distinct gains across every lane's 256-column stride expose a gain applied to the wrong column.
        std::vector<float> columnGain(gain.count);
        for (std::size_t c = 0; c < columnGain.size(); ++c) columnGain[c] = 0.875f + float(c % 127u) / 2048.f;
        upload(gain, columnGain);
        const std::vector<float> ordinaryGain(queryGain.count, 1.125f), zeroGain(queryGain.count, 0.f);
        upload(queryGain, ordinaryGain);
        upload(rawGain, std::vector<float>(rawGain.count, 0.93125f));
        const auto positiveRope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
        const RopePolicy bottleneckRope{.ropeDim = 0};
        const auto projected = [&](Region r, int width) {
            if (r != Mixes)
            {
                if (static_cast<std::size_t>(widths[r]) * width > halfMatrix.count)
                    throw std::logic_error("short BF16 matrix");
                return backend::DecodeProjectionOutput{
                    projection::FloatingDecodeProjection{projection::FloatingDecodeProjection::Encoding::BF16,
                                                         halfMatrix.data, widths[r], width},
                    ptr(r), widths[r]};
            }
            if (static_cast<std::size_t>(widths[r]) * width != matrix.count) throw std::logic_error("wrong mixer");
            return backend::DecodeProjectionOutput{
                projection::FloatingDecodeProjection{projection::FloatingDecodeProjection::Encoding::FP32, matrix.data,
                                                     widths[r], width},
                ptr(r), widths[r]};
        };
        for (const int ratio : {0, 128, 4})
        {
            if (general)
            {
                // The separate all-codebook replay covers W. Exercise both
                // CSA score pitches and one exhaustive compact seam here.
                if (!ratio || (ratio == 128 && (guard != 1 || storage != IndexerStorage::MXFP4))) continue;
            }
            else if (storage == IndexerStorage::MXFP4 && ratio != 4) continue;
            SCOPED_TRACE(ratio);
            backend::DecodeIngressBinding inv{
                .mixes = projected(Mixes, hc * hidden),
                .read = {.extent = row,
                         .hc = hc,
                         .hidden = hidden,
                         .trunk = trunk.data,
                         .mixes = ptr(Mixes),
                         .scale = scale.data,
                         .base = base.data,
                         .gain = gain.data,
                         .output = ptr(Normalized),
                         .post = ptr(Post),
                         .comb = ptr(Comb)},
                .queryA = projected(QueryA, hidden),
                .queryBottleneck = {row, 1, rank, true, 1e-6f, queryGain.data, bottleneckRope, false,
                                    ActivationQuant::None, positions.data, ptr(QueryA)},
                .queryB = {projection::FloatingDecodeProjection{projection::FloatingDecodeProjection::Encoding::BF16,
                                                                halfMatrix.data, heads * dim, rank},
                           ptr(QueryB), heads * dim},
                .queryFinish = {row, heads, dim, true, 1e-6f, nullptr, positiveRope, false, ActivationQuant::None,
                                positions.data, ptr(QueryB)},
                .rawKV = projected(RawKV, hidden),
                .rawFinish = {row, 1, dim, true, 1e-6f, rawGain.data, positiveRope, false,
                              ActivationQuant::FP8NopeBF16Rope, positions.data, ptr(RawKV)},
                .codes = {},
                .scales = {}};
            if (ratio != 0)
            {
                auto a = projected(CompKV, hidden);
                auto b = projected(CompScore, hidden);
                if (ratio == 128)
                {
                    a.columns = b.columns = dim;
                    std::get<projection::FloatingDecodeProjection>(a.weights).columns = dim;
                    std::get<projection::FloatingDecodeProjection>(b.weights).columns = dim;
                }
                inv.compressor = backend::DecodeCompressorInputs{a, b};
            }
            if (ratio == 4)
                inv.indexer = backend::DecodeIndexerInputs{
                    {projected(IndexKV, hidden), projected(IndexScore, hidden)},
                    projected(IndexWeights, hidden),
                    projected(IndexQuery, rank),
                    {row, idxHeads, idxDim, false, 1e-6f, nullptr, positiveRope, false,
                     storage == IndexerStorage::MXFP4 ? ActivationQuant::HadamardFP4 : ActivationQuant::HadamardE4M3,
                     positions.data, ptr(IndexQuery)}};
            struct CarryFixture
            {
                DeviceBuffer<float> kv, score, bias;
                DeviceBuffer<std::uint8_t> pool;
                backend::IngressCompactStateBinding binding;
                CarryFixture(CompressorGeometry g, RowExtent extent, const std::int32_t *position,
                             const backend::DecodeCompressorInputs &input, const float *gain, RopePolicy rope)
                    : kv(g.stateRows() * g.projectionWidth() + 2), score(kv.count), bias(g.ratio * g.projectionWidth()),
                      pool(g.poolRows * g.entryBytes() + 32),
                      binding{{extent, g, position, input.kv.output, input.score.output, bias.data, kv.data + 1,
                               score.data + 1, gain, 1e-6f, rope, pool.data + 16},
                              kv.data + 1,
                              score.data + 1}
                {
                }
            };
            std::optional<CarryFixture> attentionCarry, indexerCarry;
            if (inv.compressor)
            {
                attentionCarry.emplace(CompressorGeometry{ratio, dim, 1048576 / ratio, CompressedStream::Attention, 64},
                                       row, positions.data, *inv.compressor, rawGain.data, positiveRope);
                inv.compressor->state = attentionCarry->binding;
            }
            if (inv.indexer)
            {
                indexerCarry.emplace(
                    CompressorGeometry{4, idxDim, 1048576 / ratio, CompressedStream::Indexer, 0, storage}, row,
                    positions.data, inv.indexer->compressor, rawGain.data, positiveRope);
                inv.indexer->compressor.state = indexerCarry->binding;
            }
            if (exact)
            {
                const auto use = [](backend::DecodeProjectionOutput &p, const ExactFixture &w) { std::get<projection::FloatingDecodeProjection>(p.weights).weights = w.wide.data; };
                use(inv.queryA, exact->queryA);
                use(inv.rawKV, exact->rawKV);
                use(inv.queryB, exact->queryB);
                if (inv.indexer) use(inv.indexer->query, exact->indexQuery);
            }
            const std::array carries{attentionCarry ? &*attentionCarry : nullptr,
                                     indexerCarry ? &*indexerCarry : nullptr};
            for (auto *carry : carries)
                if (carry) upload(carry->bias, randomVector(carry->bias.count, 1115, 0.125f));
            DeviceBuffer<float> reducedFFN(hidden), routedFFN(hidden), combinedFFN(hidden);
            if (ratio != 0)
            {
                auto shared = randomVector(hidden, 1114, 0.125f);
                upload(reducedFFN, shared);
                const bool mapped = flow ? guard == 1 : storage == IndexerStorage::MXFP4;
                if (mapped)
                {
                    const auto routes = randomVector(hidden, 1115, 0.0625f);
                    upload(routedFFN, routes);
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    for (int i = 0; i < hidden; ++i) shared[i] += routes[i];
                    upload(combinedFFN, shared);
                }
                CUDA_OK(cudaStreamSynchronize(stream_));
                inv.priorFFN = backend::IngressFFN{
                    {row, hc, hidden, reducedFFN.data, ptr(Post), ptr(Comb), trunk.data, trunk.data},
                    mapped ? routedFFN.data : nullptr};
            }
            // With the whole grid every program also exchanges both of its rows with another card. The reference reads and writes complete rows.
            // A program that ignores a declared sum leaves the other card waiting for ever, so no layout is exempt.
            std::optional<ScriptedPeer> peer;
            const auto peerPartial = randomVector(hidden, 1116, 0.0625f);
            const bool receives = guard == 4 && inv.priorFFN && !inv.priorFFN->routed;
            if (guard == 4) peer.emplace(ratio == 4 ? 0 : 1, stream_);
            if (receives)
            {
                auto complete = download(reducedFFN);
                for (int i = 0; i < hidden; ++i) complete[i] += peerPartial[i];
                upload(combinedFFN, complete);
                inv.priorFFN->sum = peer->binding();
            }
            constexpr int window = 128, topK = 512, context = 1048576;
            const int scoreRows = guard == 1 ? 1 : 2;
            constexpr float poison = -797.f;
            constexpr int marker = 117527;
            const PackedKVEntryFormat fmt{dim, 64};
            const PackedIndexerKeyFormat keyFmt{idxDim, storage};
            const int pitch = ratio ? context / ratio : 1;
            DeviceBuffer<float> sinks(heads), attention(heads * dim + 4), scores(scoreRows * pitch + 2),
                partial(deepSeekV4SparseAttentionPartialElements(heads, dim) + 2), low(reduction + 2 * (flow ? 2 : 1)), sum(hidden + 2);
            const int lowBorder = flow ? 2 : 1; // The dataflow reads the low-rank row in pairs.
            // In a server, the arena gives the output partial the row of the preceding FFN. The dataflow has no barrier between that read and that
            // write, so replay it with one buffer for both.
            std::vector<float> sharedRow;
            if (flow && inv.priorFFN)
            {
                sharedRow = download(reducedFFN);
                inv.priorFFN->write.block = sum.data + 1;
            }
            DeviceBuffer<std::uint8_t> bank(flow ? sizeof(decode_flow::PreAttentionBank) : 1u);
            upload(bank, std::vector<std::uint8_t>(bank.count, 0u));
            DeviceBuffer<std::uint8_t> ring(window * fmt.entryBytes() + 32);
            DeviceBuffer<std::int32_t> ids(topK + 2);
            const auto ordinarySinks = randomVector(heads, 907, 0.1f);
            std::vector<float> zeroSinks(heads);
            for (int h = 0; h < heads; ++h)
                zeroSinks[h] = std::bit_cast<float>((h & 1) ? 0x80000000u : 0u);
            upload(sinks, ordinarySinks);
            const auto access = ratio == 4 ? CompressedAccess::Selected
                                : ratio    ? CompressedAccess::All
                                           : CompressedAccess::None;
            backend::NativeAttentionBinding sparse{
                llaminar2::DeviceRowRange::fullyActive(1),
                {row, heads, fmt, window, ratio, topK, access, 1.f / std::sqrt(float(dim)), positiveRope,
                 positions.data, ptr(QueryB), ptr(RawKV), ring.data + 16,
                 ratio ? attentionCarry->pool.data + 16 : nullptr, ratio == 4 ? ids.data + 1 : nullptr, sinks.data,
                 attention.data + 2, partial.data + 1, kDeepSeekV4SparseAttentionChunks},
                {row, fmt, window, positions.data, ptr(RawKV), ring.data + 16},
                std::nullopt,
                backend::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw};
            if (ratio == 4)
            {
                sparse.indexer = IndexerTopKArgs{row,
                                                 idxHeads,
                                                 keyFmt,
                                                 ratio,
                                                 topK,
                                                 pitch,
                                                 scoreRows,
                                                 positions.data,
                                                 ptr(IndexQuery),
                                                 ptr(IndexWeights),
                                                 1.f / 64.f,
                                                 indexerCarry->pool.data + 16,
                                                 scores.data + 1,
                                                 ids.data + 1};
                sparse.admittedContext = context;
            }
            backend::AttentionOutputPartialBinding output{
                {row, groups, rank, hidden, WeightFormat::BF16, halfMatrix.data, attention.data + 2, low.data + lowBorder},
                backend::FloatingDecodeProjection{backend::FloatingDecodeProjection::Encoding::BF16, halfMatrix.data,
                                                  hidden, reduction},
                {sum.data + 1, hidden},
                hidden,
                {},
                {},
                sparse.raw};
            if (flow)
            {
                sparse.flow = reinterpret_cast<decode_flow::PreAttentionBank *>(bank.data);
                sparse.exact = {exact->queryA.operand(), exact->rawKV.operand(), exact->queryB.operand(), exact->indexQuery.operand(),
                                exact->outputA.operand(), exact->outputB.operand()};
                output.lowRank.weight = exact->outputA.wide.data;
                std::get<backend::FloatingDecodeProjection>(output.outputWeights).weights = exact->outputB.wide.data;
            }
            const auto complete = output;
            if (peer) output.sum = peer->binding();
            const unsigned reserved = guard == 1 ? 1u : 0u;
            auto reserve = reserved ? llaminar2::NativeCoResidencyReservation::reserveProcessors(reserved)
                                    : llaminar2::NativeCoResidencyReservation::none();
            llaminar2::CUDAGraphCapture graph(stream_, ordinal);
            const auto prepare = [&](const auto &in, const auto &middle, const auto &out) {
                return backend::NativeAttentionProgram::preparePreSum(device, in, middle, out, 9u, reserve, layout);
            };
            if (flow && !keyFmt.fp8())
            {
                // A complete and valid binding of the other key format. Its layers belong to the program with phases.
                if (ratio == 4) ASSERT_THROW((void)prepare(inv, sparse, output), std::invalid_argument);
                continue;
            }
            auto bad = sparse;
            bad.phase = backend::NativeAttentionPhase::FixedDecodePosition;
            ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
            bad = sparse;
            ++bad.attention.output;
            ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
            bad = sparse;
            bad.attention.partial = ptr(QueryB) + 1;
            ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
            bad = sparse;
            ++bad.attention.query;
            ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
            if (ratio == 4)
            {
                auto foreign = inv;
                foreign.indexer->queryFinish.quant =
                    storage == IndexerStorage::MXFP4 ? ActivationQuant::HadamardE4M3 : ActivationQuant::HadamardFP4;
                ASSERT_THROW((void)prepare(foreign, sparse, output), std::invalid_argument);
                bad = sparse;
                bad.indexer->scoreRows = 0;
                ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
                bad = sparse;
                bad.attention.partial = scores.data + pitch - 1;
                ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
                bad = sparse;
                bad.indexer->pool += 4;
                ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
            }
            if (flow)
            {
                bad = sparse;
                bad.flow = nullptr;
                ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
                bad = sparse;
                bad.exact.outputA = {};
                ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
                bad = sparse;
                ++bad.exact.queryB.codes;
                ASSERT_THROW((void)prepare(inv, bad, output), std::invalid_argument);
                auto odd = output;
                ++odd.lowRank.output;
                ASSERT_THROW((void)prepare(inv, sparse, odd), std::invalid_argument);
                if (inv.priorFFN)
                {
                    auto shifted = inv; // Only the same row may be shared, column by column.
                    ++shifted.priorFFN->write.block;
                    ASSERT_THROW((void)prepare(shifted, sparse, output), std::invalid_argument);
                }
                auto oddGain = inv; // The kernel reads the norm weights in pairs: a GPU traps on an odd address, a CPU does not.
                ++oddGain.read.gain;
                ASSERT_THROW((void)prepare(oddGain, sparse, output), std::invalid_argument);
            }
            auto shortOut = output;
            shortOut.partial = output.partial.first(hidden - 1);
            ASSERT_THROW((void)prepare(inv, sparse, shortOut), std::invalid_argument);
            auto noRaw = output;
            noRaw.raw.reset();
            ASSERT_THROW((void)prepare(inv, sparse, noRaw), std::invalid_argument);
            auto unpaired = output;
            unpaired.lowRank.groups = 2;
            unpaired.lowRank.rank = 2048;
            unpaired.lowRank.groupWidth = 8192;
            ASSERT_THROW((void)prepare(inv, sparse, unpaired), std::invalid_argument);
            // Hopper's final eight key tiles reuse the original Wo-A output. Reject
            // even shifted, partial overlaps before admitting a graph node.
            for (float *alias : {partial.data + 2, attention.data + 3, reinterpret_cast<float *>(ring.data + 20), ptr(QueryB) + 1,
                                 sum.data + 2, ptr(RawKV) + 1})
            {
                auto overlap = output;
                overlap.lowRank.output = alias;
                ASSERT_THROW((void)prepare(inv, sparse, overlap), std::invalid_argument);
            }
            DeviceBuffer<int> visits(llaminar2::sampling_math::kDeviceGenerationControlCount);
            auto measured = sparse;
            measured.visit = {visits.data + GridVisit::offset(GridPhase::Decode), 0, 1};
            auto fused = prepare(inv, measured, output);
            using Mode = backend::NativeAttentionDecodeMode;
            const bool spread = hopper && ratio == 4 && scoreRows == 2;
            ASSERT_EQ(fused.decodeMode(), flow ? Mode::Flow : !general ? Mode::PreSum : spread ? Mode::GeneralSpread : Mode::GeneralDirect);
            ASSERT_THROW(fused.record(stream_, 8u), std::invalid_argument);
            ASSERT_THROW(fused.record(nullptr, 9u), std::invalid_argument);
            ASSERT_TRUE(graph.beginCapture());
            fused.record(stream_, 9u);
            ASSERT_TRUE(graph.endCapture());
            ASSERT_TRUE(graph.instantiate());
            ASSERT_EQ(graph.computeNodeCount(), 1u);
            ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 0u);
            std::size_t count = 0;
            CUDA_OK(cudaGraphGetNodes(graph.graph(), nullptr, &count));
            ASSERT_EQ(count, 1u);
            cudaGraphNode_t node{};
            CUDA_OK(cudaGraphGetNodes(graph.graph(), &node, &count));
            cudaKernelNodeParams params{};
            CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
            cudaKernelNodeAttrValue cooperative{};
            CUDA_OK(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeCooperative, &cooperative));
            ASSERT_EQ(cooperative.cooperative, 1);
            ASSERT_EQ(params.blockDim.x, 256u);
            ASSERT_EQ(params.blockDim.y * params.blockDim.z, 1u);
            ASSERT_EQ(params.gridDim.y * params.gridDim.z, 1u);
            if (!general) ASSERT_EQ(params.sharedMemBytes, flow ? decode_flow::kSharedBytes : 46720u);
            const char *entry = nullptr;
            CUDA_OK(cudaFuncGetName(&entry, params.func));
            if (flow) ASSERT_STREQ(entry, ratio != 4 ? "deepSeekV4PreAttentionFlowWindowOrHCA" : "deepSeekV4PreAttentionFlowCSA");
            else ASSERT_STREQ(entry, general   ? "deepSeekV4GeneralPreSumQ8"
                                : ratio != 4     ? "deepSeekV4PreSumWindowOrHCA"
                                : keyFmt.fp8() ? "deepSeekV4PreSumCSA"
                                               : "deepSeekV4PreSumCSAMXFP4");
            cudaFuncAttributes attr{};
            CUDA_OK(cudaFuncGetAttributes(&attr, params.func));
            if (!general) ASSERT_LE(attr.numRegs, 80);
            ASSERT_EQ(attr.localSizeBytes, 0u);
            ASSERT_EQ(attr.sharedSizeBytes, 0u);
            int sms = 0, blocks = 0;
            CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ordinal));
            CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, params.func, 256, params.sharedMemBytes));
            ASSERT_GE(blocks, general ? 1 : 3);
            const unsigned compulsory = general ? unsigned(heads * dim + (ratio == 4 ? idxHeads * idxDim : 0)) : 512u;
            ASSERT_EQ(params.gridDim.x, std::min(compulsory, (sms - reserved) * blocks));
            // The independent graph consumes the original pre-added FP32 block.
            auto referenceIngress = inv;
            if (referenceIngress.priorFFN && (referenceIngress.priorFFN->routed || receives))
            {
                referenceIngress.priorFFN->sum = {};
                referenceIngress.priorFFN->write.block = combinedFFN.data;
                referenceIngress.priorFFN->routed = nullptr;
            }
            auto start = backend::DecodeIngressProgram::prepare(device, referenceIngress, 9u, reserve);
            auto middle = backend::NativeAttentionProgram::prepare(device, sparse, 9u, reserve);
            const SeparateDecodeOutput finish(device, complete, 9u, reserve);
            llaminar2::CUDAGraphCapture independent(stream_, ordinal);
            ASSERT_TRUE(independent.beginCapture());
            start.record(stream_, 9u);
            middle.record(stream_, 9u);
            finish.record(*gpu_, stream_, 9u);
            ASSERT_TRUE(independent.endCapture());
            ASSERT_TRUE(independent.instantiate());
            ASSERT_EQ(independent.computeNodeCount(), 5u);
            ASSERT_EQ(independent.loweredLiveLaunchSiteCount(), 1u);
            const auto makePool = [&](int size, bool idx) {
                const int stride = idx ? keyFmt.entryBytes() : fmt.entryBytes();
                std::vector<std::uint8_t> pool(std::size_t(size) * stride + 32, 0xd5);
                auto seed = randomVector(1024 * dim, idx ? 943 : 967, 0.25f);
                for (int i = 0; i < size; ++i)
                {
                    auto *dst = pool.data() + 16 + i * stride;
                    if (i >= 1024)
                        std::memcpy(dst, dst - 1024 * stride, stride);
                    else if (idx)
                        qat::packIndexerKey(keyFmt, seed.data() + i * dim, dst);
                    else
                        qat::packKVEntry(fmt, seed.data() + i * dim, dst);
                }
                return pool;
            };
            auto ringSeed = makePool(window, false);
            std::array<std::vector<std::uint8_t>, 2> poolSeeds;
            // A pool of the full context has 150 MB, and every step restores it and compares all of it. The original stays on the card and the
            // bytes come back into one pinned buffer. Through fresh host memory these copies take most of the test and exceed its time limit
            // on a busy host.
            std::array<std::unique_ptr<DeviceBuffer<std::uint8_t>>, 2> poolOriginals;
            std::size_t largestPool = 0;
            for (int i = 0; i < 2; ++i)
                if (carries[i])
                {
                    poolSeeds[i] = makePool(pitch, i == 1);
                    ASSERT_EQ(poolSeeds[i].size(), carries[i]->pool.count);
                    poolOriginals[i] = std::make_unique<DeviceBuffer<std::uint8_t>>(poolSeeds[i].size());
                    upload(*poolOriginals[i], poolSeeds[i]);
                    largestPool = std::max(largestPool, poolSeeds[i].size());
                }
            void *pinned = nullptr;
            if (largestPool) CUDA_OK(cudaMallocHost(&pinned, largestPool));
            const std::unique_ptr<void, cudaError_t (*)(void *)> pinnedOwner(pinned, cudaFreeHost);
            const auto downloadPool = [&](const DeviceBuffer<std::uint8_t> &pool) {
                const auto status = cudaMemcpyAsync(pinned, pool.data, pool.count, cudaMemcpyDeviceToHost, stream_);
                if (status != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess) throw std::runtime_error("pool download failed");
                return std::span<const std::uint8_t>(static_cast<const std::uint8_t *>(pinned), pool.count);
            };
            // Cross the XOR-8 softmax boundary with the current key in
            // either half of a partial tile. Exercise selected tails too,
            // without reloading the full 1M pool for unrelated geometries.
            std::vector<int> frames{0, 1, 3, 6, 7, 8, 126, 127, 128};
            if (ratio == 4) frames.insert(frames.end(), {155, 159, 163});
            frames.insert(frames.end(), {2047, 2050, 2051, 2052, 32767, 32771, 36863, 36867});
            if (ratio == 128)
            {
                // 640 -> 641 keys changes from one to two waves. Partition
                // three must publish its previous accumulators despite an
                // empty second wave, then accept one key there at 689 live.
                frames.insert(frames.end(), {65662, 65663, 71806, 71807});
            }
            frames.insert(frames.end(), {1048574, 1048575});
            // Revisit a dirty window, selected tail and multi-wave HCA with a
            // zero query and alternating signed-zero sinks. Keep every random
            // frame, including the final reset, and reuse both captured graphs.
            const bool checkTies = !general && groups == 3 && guard == 4;
            const auto tieFrame = frames.size();
            if (checkTies) frames.push_back(ratio == 128 ? 71807 : 155);
            frames.insert(frames.end(), {3, 0});
            std::vector<std::vector<std::uint8_t>> reference(frames.size());
            // Both tapes start from the same raw ring and compact history.
            // The second fused replay dirties every reserved view again.
            for (int pass = 0; pass < 3; ++pass)
            {
                SCOPED_TRACE(pass);
                if (flow && pass == 2)
                {
                    // Continue shortly before the launch number wraps, with the same parity: the wrap then happens in the middle of the tape.
                    const std::uint32_t late = 0xfffffff8u + (frames.size() & 1u);
                    CUDA_OK(cudaMemcpyAsync(bank.data + offsetof(decode_flow::PreAttentionBank, signals) + offsetof(decode_flow::Signals, launches),
                                            &late, sizeof(late), cudaMemcpyHostToDevice, stream_));
                    CUDA_OK(cudaStreamSynchronize(stream_));
                }
                auto &capture = pass ? graph : independent;
                for (std::size_t frame = 0; frame < frames.size(); ++frame)
                {
                    int pos = frames[frame];
                    SCOPED_TRACE(pos);
                    const bool tie = checkTies && frame == tieFrame;
                    if (tie || (checkTies && frame == tieFrame + 1))
                    {
                        upload(queryGain, tie ? zeroGain : ordinaryGain);
                        upload(sinks, tie ? zeroSinks : ordinarySinks);
                    }
                    std::vector<std::uint8_t> image;
                    const auto save = [&](const auto *p, std::size_t n) {
                        const auto *bytes = reinterpret_cast<const std::uint8_t *>(p);
                        image.insert(image.end(), bytes, bytes + n * sizeof(*p));
                    };
                    const auto vector = [&](const auto &v) { save(v.data(), v.size()); };
                    std::vector<Rounded> rounded;
                    // Mark all but @p front and @p back bytes of what has been saved since @p begin.
                    const auto roundedSince = [&](const char *name, std::size_t begin, std::size_t front, std::size_t back, double limit,
                                                  Rounded::Kind kind = Rounded::Kind::Values) {
                        rounded.push_back({name, begin + front, image.size() - back, limit, kind});
                    };
                    const bool chain = frame && frames[frame - 1] + 1 == pos;
                    if (!chain)
                    {
                        upload(ring, ringSeed);
                        for (int i = 0; i < 2; ++i)
                            if (auto *carry = carries[i])
                            {
                                upload(carry->kv, randomVector(carry->kv.count, 1116, 0.125f));
                                upload(carry->score, randomVector(carry->score.count, 1117, 0.125f));
                                CUDA_OK(cudaMemcpyAsync(carry->pool.data, poolOriginals[i]->data, carry->pool.count, cudaMemcpyDeviceToDevice, stream_));
                            }
                        upload(scores, std::vector<float>(scores.count, poison));
                        upload(ids, std::vector<int>(ids.count, marker));
                        upload(partial, std::vector<float>(partial.count, poison));
                    }
                    for (int j = 0; j < RegionCount; ++j)
                    {
                        std::vector<float> data(banks[j]->count, -911.125f);
                        if (inv.priorFFN && (j == Post || j == Comb))
                            std::fill(data.begin() + guard, data.end() - guard, 0.25f);
                        upload(*banks[j], data);
                    }
                    upload(attention, std::vector<float>(attention.count, poison));
                    upload(low, std::vector<float>(low.count, poison));
                    std::vector<float> sumBefore(sum.count, poison);
                    if (pass) std::copy(sharedRow.begin(), sharedRow.end(), sumBefore.begin() + 1);
                    upload(sum, sumBefore);
                    upload(trunk, randomVector(trunk.count, 349 + pos, 0.23f));
                    upload(positions, std::vector<int>{pos});
                    upload(visits, std::vector<int>(visits.count));
                    if (pass && receives) peer->deliver(peerPartial);
                    ASSERT_TRUE(capture.launch());
                    if (pass && receives) ASSERT_TRUE(peer->retired());
                    if (pass && peer) ASSERT_TRUE(peer->sent(download(sum).data() + 1));
                    checkDecodePreSum(visits, pass != 0);
                    save(&pos, 1);
                    vector(download(trunk));
                    for (int j = 0; j < RegionCount; ++j)
                    {
                        auto v = download(*banks[j]);
                        const int live = j <= RawKV       ? widths[j]
                                         : j <= CompScore ? (ratio == 128 ? dim
                                                             : ratio      ? wide
                                                                          : 0)
                                         : ratio == 4     ? widths[j]
                                                          : 0;
                        for (int z = 0; z < int(v.size()); ++z)
                        {
                            if (z < guard || z >= guard + live)
                            {
                                ASSERT_EQ(v[z], -911.125f);
                            }
                            else
                            {
                                ASSERT_TRUE(std::isfinite(v[z]));
                                ASSERT_NE(v[z], -911.125f);
                                if (tie && j == QueryB) ASSERT_EQ(v[z], 0.f);
                            }
                        }
                        vector(v);
                        if (const char *name = j == QueryA ? "query A" : j == QueryB ? "query B" : j == RawKV ? "raw row" : j == IndexQuery && live ? "index query"
                                             : (j == CompKV || j == CompScore || j == IndexWeights || j == IndexKV || j == IndexScore) && live ? "state projection" : nullptr)
                            roundedSince(name, image.size() - v.size() * sizeof(float), guard * sizeof(float), guard * sizeof(float),
                                         j == RawKV ? 0.03 : (j >= CompKV && j <= IndexScore) ? 5e-4 : 0.002);
                    }
                    const int visible = ratio ? (pos + 1) / ratio : 0;
                    for (int i = 0; i < 2; ++i)
                        if (auto *carry = carries[i])
                        {
                            const auto ckv = download(carry->kv);
                            vector(ckv);
                            roundedSince(i ? "index carry kv" : "comp carry kv", image.size() - ckv.size() * sizeof(float), 0, 0, 5e-4);
                            const auto csc = download(carry->score);
                            vector(csc);
                            roundedSince(i ? "index carry score" : "comp carry score", image.size() - csc.size() * sizeof(float), 0, 0, 5e-4);
                            const auto data = downloadPool(carry->pool);
                            const int stride = i ? keyFmt.entryBytes() : fmt.entryBytes();
                            int completed = (pos + 1) % ratio == 0;
                            int k = 16 + (visible - completed) * stride;
                            if (!chain)
                            {
                                ASSERT_EQ(std::memcmp(data.data(), poolSeeds[i].data(), k), 0);
                                ASSERT_EQ(std::memcmp(data.data() + k + completed * stride,
                                                      poolSeeds[i].data() + k + completed * stride,
                                                      data.size() - k - completed * stride),
                                          0);
                            }
                            if (visible)
                            {
                                save(data.data() + 16 + (visible - 1) * stride, stride);
                                roundedSince(i ? "index pool" : "comp pool", image.size() - std::size_t(stride), 0, 0, 0.005, Rounded::Kind::Bytes);
                            }
                            ASSERT_EQ(data.front(), 0xd5);
                            ASSERT_EQ(data.back(), 0xd5);
                        }
                    auto raw = download(ring);
                    ASSERT_EQ(raw.front(), 0xd5);
                    ASSERT_EQ(raw.back(), 0xd5);
                    vector(raw);
                    roundedSince("raw ring", image.size() - raw.size(), 0, 0, 0.005, Rounded::Kind::Bytes);
                    if (ratio == 4)
                    {
                        auto sc = download(scores);
                        auto sel = download(ids);
                        ASSERT_EQ(sc.front(), poison);
                        ASSERT_EQ(sc.back(), poison);
                        ASSERT_EQ(sel.front(), marker);
                        ASSERT_EQ(sel.back(), marker);
                        vector(sel);
                        roundedSince("shortlist", image.size() - sel.size() * sizeof(int), sizeof(int), sizeof(int), 0.02, Rounded::Kind::Entries);
                        save(sc.data() + 1, pitch);
                        if (visible > topK) roundedSince("scores", image.size() - pitch * sizeof(float), 0, (pitch - visible) * sizeof(float), 0.02);
                        if (visible > topK)
                        {
                            ASSERT_TRUE(std::all_of(sc.begin() + 1, sc.begin() + 1 + visible,
                                                    [](float x) { return std::isfinite(x) && x != poison; }));
                        }
                        else
                        {
                            ASSERT_TRUE(std::all_of(sc.begin() + 1, sc.begin() + 1 + pitch,
                                                    [](float x) { return x == poison; }));
                        }
                    }
                    const int rawKeys = std::min(pos + 1, window), nominal = rawKeys + (ratio == 4 ? topK : visible);
                    const int live = rawKeys + (ratio == 4 ? std::min(topK, visible) : visible),
                              issued = 1 + (live - 1) / 16 / ((nominal + 63) / 64);
                    auto words = download(partial);
                    ASSERT_EQ(words.front(), poison);
                    ASSERT_EQ(words.back(), poison);
                    for (int g = 0; g < (heads + 15) / 16; ++g)
                        for (int split = 0; split < issued; ++split)
                        {
                            const auto payload = std::min(16, heads - 16 * g) * dim;
                            const float *header = words.data() + 1 + (g * 4 + split) * 8224;
                            if (tie)
                            {
                                // The ordered FP32 dot starts at +0. CUDA max(-0,+0)
                                // is +0. Every live exponent is one, with a single
                                // sink in split zero, including padded head lanes.
                                const int span = 16 * ((nominal + 63) / 64);
                                const int mass = std::min(span, live - split * span) + (split == 0);
                                SCOPED_TRACE(g);
                                SCOPED_TRACE(split);
                                for (int h = 0; h < 16; ++h)
                                {
                                    SCOPED_TRACE(h);
                                    ASSERT_EQ(qat::bitsOf(header[h]), 0u);
                                    ASSERT_EQ(header[16 + h], static_cast<float>(mass));
                                }
                            }
                            save(header, 32 + payload);
                            roundedSince("partial", image.size() - (32 + payload) * sizeof(float), 0, 0, 0.1, Rounded::Kind::Attention);
                        }
                    for (auto *buf : {&attention, &low, &sum})
                    {
                        auto v = download(*buf);
                        int border = buf == &attention ? 2 : buf == &low ? lowBorder : 1;
                        for (int j = 0; j < border; ++j)
                        {
                            ASSERT_EQ(v[j], poison);
                            ASSERT_EQ(v[v.size() - 1 - j], poison);
                        }
                        ASSERT_TRUE(std::all_of(v.begin() + border, v.end() - border,
                                                [](float x) { return x != poison && std::isfinite(x); }));
                        ASSERT_TRUE(
                            std::any_of(v.begin() + border, v.end() - border, [](float x) { return x != 0.f; }));
                        vector(v);
                        roundedSince(buf == &attention ? "attention" : buf == &low ? "low rank" : "sum", image.size() - v.size() * sizeof(float),
                                     border * sizeof(float), border * sizeof(float), 0.05, Rounded::Kind::Attention);
                    }
                    if (pass)
                    {
                        ASSERT_EQ(reference[frame].size(), image.size());
                        if (flow && pass == 1)
                        {
                            ASSERT_NO_FATAL_FAILURE(compareRounded(reference[frame], image, rounded));
                            reference[frame] = image;
                        }
                        ASSERT_EQ(std::memcmp(reference[frame].data(), image.data(), image.size()), 0);
                    }
                    else
                        reference[frame] = std::move(image);
                }
                if (flow && pass)
                {
                    std::uint32_t launches = 0;
                    std::memcpy(&launches, download(bank).data() + offsetof(decode_flow::PreAttentionBank, signals) + offsetof(decode_flow::Signals, launches), 4u);
                    std::uint32_t expected = pass == 1 ? 0u : 0xfffffff8u + (frames.size() & 1u);
                    for (std::size_t n = 0; n < frames.size(); ++n) expected = decode_flow::finishedAfter(decode_flow::tagOf(expected));
                    ASSERT_EQ(launches, expected);
                }
            }
        }
    };
    if (general)
    {
        // Two odd widths: a final half-tile with and without preceding full tiles.
        for (int guard : {1, 4})
        {
            ASSERT_NO_FATAL_FAILURE(replay(guard == 1 ? 1 : 3, guard, IndexerStorage::MXFP4));
            if (hopper) ASSERT_NO_FATAL_FAILURE(replay(guard == 1 ? 3 : 1, guard, IndexerStorage::HopperE4M3));
        }
        return;
    }
    if (flow)
    {
        for (int guard : {4, 1})
            for (const auto storage : {IndexerStorage::HopperE4M3, IndexerStorage::MXFP4})
                ASSERT_NO_FATAL_FAILURE(replay(int(decode_flow::PreAttentionSchedule::kGroups), guard, storage));
        for (const auto &[name, distance] : distances) std::cout << "largest distance of " << name << ": " << distance << '\n';
        return;
    }
    // Every local width produced by splitting eight groups across two
    // or more TP owners, including both odd widths and both alignments.
    for (int groups : {1, 2, 3, 4})
    for (int guard : {4, 1})
    {
        ASSERT_NO_FATAL_FAILURE(replay(groups, guard, IndexerStorage::HopperE4M3));
        ASSERT_NO_FATAL_FAILURE(replay(groups, guard, IndexerStorage::MXFP4));
    }
}

/** @test Wide (rows > 8) Seats pre-attention megakernel equals serial 1-row PreAttentionFlow at 0-ULP across Win/HCA/CSA and all seat-sharing boundaries. */
TEST_F(DeepSeekV4CUDAKernels, WideSeatsPreAttentionEqualsSerialRows)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace projection = llaminar2::cuda;
    using Bank = decode_flow::PreAttentionBank;
    using Half = projection::FloatingDecodeProjection;
    constexpr unsigned kCap = decode_flow::kMaxWideBodyRows;
    constexpr int groups = int(decode_flow::PreAttentionSchedule::kGroups), rank = 1024, hidden = 4096, hc = 4, mixWidth = (2 + hc) * hc, dim = 512,
        heads = groups * 8, reduction = groups * rank, idxHeads = 64, idxDim = 128, wide = 2 * dim, window = 128, topK = 512, context = 32768;
    constexpr std::uint64_t generation = 77;
    constexpr float poison = -797.f, unwritten = -911.125f;
    static constexpr RowExtent one{1, nullptr};
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Requires Hopper";
    if (!decode_flow::PreAttentionSchedule::of(decode_flow::kResidents * unsigned(hardware.multiProcessorCount), 64u).admits(32u))
        GTEST_SKIP() << "The dataflow needs more SMs than this device has";
    llaminar2::initializeCUDAHardwareMetadata();
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));

    struct Exact
    {
        DeviceBuffer<std::uint16_t> wide;
        DeviceBuffer<std::uint8_t> plane;
        std::size_t cells;
        Exact(unsigned rows, unsigned width, unsigned seed) : wide(std::size_t(rows) * width), plane(SharedFP8Geometry::weightPlane(rows, width).bytes()), cells(wide.count)
        {
            using Encoding = SharedFP8WeightEncoding;
            std::mt19937 random(seed);
            std::vector<std::uint8_t> exponents(plane.count - cells), packed(plane.count);
            for (auto &e : exponents) e = static_cast<std::uint8_t>(113u + random() % 5u);
            std::vector<std::uint16_t> values(cells);
            for (std::size_t i = 0; i < cells; ++i)
            {
                auto code = static_cast<std::uint8_t>(random());
                if ((code & 127u) == 127u) --code;
                values[i] = static_cast<std::uint16_t>(qat::bitsOf(Encoding::decode(code, exponents[i / width / 128u * (width / 128u) + i % width / 128u])) >> 16);
            }
            Encoding::packLosslessly(values, rows, width, std::span(packed).first(cells), std::span(packed).subspan(cells));
            if (cudaMemcpy(wide.data, values.data(), cells * sizeof(std::uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(plane.data, packed.data(), packed.size(), cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("exact FP8 fixture upload failed");
        }
        decode_flow::ExactMatrix operand() const { return {plane.data, plane.data + cells}; }
    };
    Exact queryA{1024u, 4096u, 4101u}, rawKV{512u, 4096u, 4102u}, queryB{16384u, 1024u, 4103u}, indexQuery{8192u, 1024u, 4104u}, outputA{4096u, 4096u, 4105u}, outputB{4096u, 4096u, 4106u};
    DeviceBuffer<float> matrix(mixWidth * hc * hidden), scale(3), base(mixWidth), gain(hidden), queryGain(rank), rawGain(dim), sinks(heads);
    DeviceBuffer<std::uint16_t> halfMatrix(std::size_t(wide) * hidden);
    upload(matrix, randomVector(matrix.count, 4942, 0.02f));
    {
        std::vector<std::uint16_t> half(halfMatrix.count);
        const auto reference = randomVector(half.size(), 4921, 0.03f);
        for (std::size_t word = 0; word < half.size(); ++word) half[word] = static_cast<std::uint16_t>(qat::bitsOf(reference[word]) >> 16);
        upload(halfMatrix, half);
    }
    upload(scale, std::vector<float>{0.25f, 0.50f, 0.375f});
    upload(base, randomVector(base.count, 4934, 0.05f));
    {
        std::vector<float> columnGain(gain.count);
        for (std::size_t c = 0; c < columnGain.size(); ++c) columnGain[c] = 0.875f + float(c % 127u) / 2048.f;
        upload(gain, columnGain);
    }
    upload(queryGain, std::vector<float>(queryGain.count, 1.125f));
    upload(rawGain, std::vector<float>(rawGain.count, 0.93125f));
    upload(sinks, randomVector(heads, 4907, 0.1f));
    const auto positiveRope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const RopePolicy bottleneckRope{.ropeDim = 0};
    const PackedKVEntryFormat fmt{dim, 64};
    const PackedIndexerKeyFormat keyFmt{idxDim, IndexerStorage::HopperE4M3};

    enum Region { Mixes, Normalized, Post, Comb, QueryA, QueryB, RawKV, CompKV, CompScore, IndexKV, IndexScore, IndexWeights, IndexQuery, RegionCount };
    const std::array<int, RegionCount> widths{mixWidth, hidden, hc, hc * hc, rank, heads * dim, dim, wide, wide, 2 * idxDim, 2 * idxDim, idxHeads, idxHeads * idxDim};
    struct RowBuffers
    {
        std::array<std::unique_ptr<DeviceBuffer<float>>, RegionCount> regions;
        DeviceBuffer<float> trunk, prior, attention, partial, low, sum, scores;
        DeviceBuffer<std::int32_t> ids;
        RowBuffers(const std::array<int, RegionCount> &w, int pitch)
            : trunk(hc * hidden), prior(hidden), attention(heads * dim), partial(deepSeekV4SparseAttentionPartialElements(heads, dim)), low(reduction), sum(hidden), scores(pitch), ids(topK)
        {
            for (unsigned i = 0; i < RegionCount; ++i) regions[i] = std::make_unique<DeviceBuffer<float>>(w[i]);
        }
    };
    DeviceBuffer<std::int32_t> positions(kCap);
    DeviceBuffer<std::uint8_t> banksBuf(kCap * sizeof(Bank));
    DeviceBuffer<std::uint8_t> arrivalsBuf(kCap * sizeof(decode_flow::PreAttentionRowArrivals));
    DeviceBuffer<std::uint8_t> scratchBuf(kCap * sizeof(decode_flow::PreAttentionRowScratch));
    DeviceBuffer<std::uint8_t> wideTableBuf(kCap * backend::NativeAttentionRowsGrid::kWideTableRowBytes);
    const decode_flow::PreAttentionRowMemory rowMem{
        reinterpret_cast<decode_flow::PreAttentionRowArrivals *>(arrivalsBuf.data),
        reinterpret_cast<decode_flow::PreAttentionRowScratch *>(scratchBuf.data)};
    DeviceBuffer<std::uint8_t> ring(window * fmt.entryBytes());

    for (const int ratio : {0, 128, 4})
    {
        SCOPED_TRACE(::testing::Message() << "ratio=" << ratio);
        const int pitch = ratio ? context / ratio : 1;
        std::vector<std::unique_ptr<RowBuffers>> rows;
        for (unsigned r = 0; r < kCap; ++r) rows.push_back(std::make_unique<RowBuffers>(widths, pitch));
        struct Carry
        {
            CompressorGeometry geometry;
            DeviceBuffer<float> kv, score, bias;
            DeviceBuffer<std::uint8_t> pool;
            explicit Carry(CompressorGeometry g) : geometry(g), kv(g.stateRows() * g.projectionWidth()), score(kv.count), bias(g.ratio * g.projectionWidth()), pool(g.poolRows * g.entryBytes()) {}
            backend::IngressCompactStateBinding bind(const std::int32_t *position, const backend::DecodeCompressorInputs &input, const float *g, RopePolicy rope) const
            {
                return {{one, geometry, position, input.kv.output, input.score.output, bias.data, kv.data, score.data, g, 1e-6f, rope, pool.data}, kv.data, score.data};
            }
        };
        std::optional<Carry> attentionCarry, indexerCarry;
        if (ratio) attentionCarry.emplace(CompressorGeometry{ratio, dim, context / ratio, CompressedStream::Attention, 64});
        if (ratio == 4) indexerCarry.emplace(CompressorGeometry{4, idxDim, context / ratio, CompressedStream::Indexer, 0, IndexerStorage::HopperE4M3});
        const std::array carries{attentionCarry ? &*attentionCarry : nullptr, indexerCarry ? &*indexerCarry : nullptr};
        for (auto *carry : carries)
            if (carry) upload(carry->bias, randomVector(carry->bias.count, 5115, 0.125f));
        const auto makePool = [&](int size, bool idx) {
            const int stride = idx ? keyFmt.entryBytes() : fmt.entryBytes();
            std::vector<std::uint8_t> pool(std::size_t(size) * stride);
            const auto seed = randomVector(1024 * dim, idx ? 5943 : 5967, 0.25f);
            for (int i = 0; i < size; ++i)
            {
                auto *dst = pool.data() + std::size_t(i) * stride;
                if (i >= 1024) std::memcpy(dst, dst - 1024 * stride, stride);
                else if (idx) qat::packIndexerKey(keyFmt, seed.data() + i * dim, dst);
                else qat::packKVEntry(fmt, seed.data() + i * dim, dst);
            }
            return pool;
        };
        const auto ringSeed = makePool(window, false);
        std::array<std::vector<std::uint8_t>, 2> poolSeeds;
        for (int i = 0; i < 2; ++i)
            if (carries[i]) poolSeeds[i] = makePool(pitch, i == 1);

        std::vector<backend::NativeAttentionProgram> programs;
        std::vector<std::unique_ptr<llaminar2::CUDAGraphCapture>> serial;
        for (unsigned r = 0; r < kCap; ++r)
        {
            auto &row = *rows[r];
            const std::int32_t *const position = positions.data + r;
            const auto ptr = [&](Region region) { return row.regions[region]->data; };
            const auto bf16 = [&](Region region, const std::uint16_t *w, int width) {
                return backend::DecodeProjectionOutput{Half{Half::Encoding::BF16, w, widths[region], width}, ptr(region), widths[region]};
            };
            backend::DecodeIngressBinding inv{
                .mixes = {Half{Half::Encoding::FP32, matrix.data, mixWidth, hc * hidden}, ptr(Mixes), mixWidth},
                .read = {.extent = one, .hc = hc, .hidden = hidden, .trunk = row.trunk.data, .mixes = ptr(Mixes), .scale = scale.data, .base = base.data,
                         .gain = gain.data, .output = ptr(Normalized), .post = ptr(Post), .comb = ptr(Comb)},
                .queryA = bf16(QueryA, queryA.wide.data, hidden),
                .queryBottleneck = {one, 1, rank, true, 1e-6f, queryGain.data, bottleneckRope, false, ActivationQuant::None, position, ptr(QueryA)},
                .queryB = bf16(QueryB, queryB.wide.data, rank),
                .queryFinish = {one, heads, dim, true, 1e-6f, nullptr, positiveRope, false, ActivationQuant::None, position, ptr(QueryB)},
                .rawKV = bf16(RawKV, rawKV.wide.data, hidden),
                .rawFinish = {one, 1, dim, true, 1e-6f, rawGain.data, positiveRope, false, ActivationQuant::FP8NopeBF16Rope, position, ptr(RawKV)},
                .codes = {}, .scales = {}};
            if (ratio)
            {
                auto a = bf16(CompKV, halfMatrix.data, hidden), b = bf16(CompScore, halfMatrix.data, hidden);
                if (ratio == 128) { a.columns = b.columns = dim; std::get<Half>(a.weights).columns = dim; std::get<Half>(b.weights).columns = dim; }
                inv.compressor = backend::DecodeCompressorInputs{a, b};
                inv.compressor->state = attentionCarry->bind(position, *inv.compressor, rawGain.data, positiveRope);
                inv.priorFFN = backend::IngressFFN{{one, hc, hidden, row.prior.data, ptr(Post), ptr(Comb), row.trunk.data, row.trunk.data}, nullptr};
            }
            if (ratio == 4)
            {
                inv.indexer = backend::DecodeIndexerInputs{{bf16(IndexKV, halfMatrix.data, hidden), bf16(IndexScore, halfMatrix.data, hidden)},
                    bf16(IndexWeights, halfMatrix.data, hidden), bf16(IndexQuery, indexQuery.wide.data, rank),
                    {one, idxHeads, idxDim, false, 1e-6f, nullptr, positiveRope, false, ActivationQuant::HadamardE4M3, position, ptr(IndexQuery)}};
                inv.indexer->compressor.state = indexerCarry->bind(position, inv.indexer->compressor, rawGain.data, positiveRope);
            }
            const auto access = ratio == 4 ? CompressedAccess::Selected : ratio ? CompressedAccess::All : CompressedAccess::None;
            backend::NativeAttentionBinding sparse{llaminar2::DeviceRowRange::fullyActive(1),
                {one, heads, fmt, window, ratio, topK, access, 1.f / std::sqrt(float(dim)), positiveRope, position, ptr(QueryB), ptr(RawKV), ring.data,
                 ratio ? attentionCarry->pool.data : nullptr, ratio == 4 ? row.ids.data : nullptr, sinks.data, row.attention.data, row.partial.data,
                 kDeepSeekV4SparseAttentionChunks},
                {one, fmt, window, position, ptr(RawKV), ring.data},
                std::nullopt, backend::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw};
            if (ratio == 4)
            {
                sparse.indexer = IndexerTopKArgs{one, idxHeads, keyFmt, ratio, topK, pitch, 1, position, ptr(IndexQuery), ptr(IndexWeights), 1.f / 64.f,
                                                 indexerCarry->pool.data, row.scores.data, row.ids.data};
                sparse.admittedContext = context;
            }
            sparse.flow = reinterpret_cast<Bank *>(banksBuf.data) + r;
            sparse.exact = {queryA.operand(), rawKV.operand(), queryB.operand(), indexQuery.operand(), outputA.operand(), outputB.operand()};
            const backend::AttentionOutputPartialBinding output{
                {one, groups, rank, hidden, WeightFormat::BF16, outputA.wide.data, row.attention.data, row.low.data},
                Half{Half::Encoding::BF16, outputB.wide.data, hidden, reduction}, {row.sum.data, hidden}, hidden, {}, {}, sparse.raw};
            programs.push_back(backend::NativeAttentionProgram::preparePreSum(device, inv, sparse, output, generation,
                llaminar2::NativeCoResidencyReservation::none(), DecodeAttentionLayout::HopperFlow));
            auto cap = std::make_unique<llaminar2::CUDAGraphCapture>(stream_, ordinal);
            ASSERT_TRUE(cap->beginCapture());
            programs.back().record(stream_, generation);
            ASSERT_TRUE(cap->endCapture());
            ASSERT_TRUE(cap->instantiate());
            serial.push_back(std::move(cap));
        }

        constexpr unsigned seats = 8, pageTokens = 256, pagesPerRequest = 32; // 8192 tokens
        const std::array<std::size_t, 2> entryBytes{std::size_t(fmt.entryBytes()), std::size_t(keyFmt.entryBytes())};
        const unsigned perPage = ratio ? pageTokens / unsigned(ratio) : 0u;
        const std::array<std::size_t, 2> sectionAt{0u, (perPage * entryBytes[0] + 255u) / 256u * 256u};
        const std::size_t frameBytes = sectionAt[1] + (ratio == 4 ? (perPage * entryBytes[1] + 255u) / 256u * 256u : 0u) + 256u;
        using llaminar2::serving_pages::PageEntry;
        using llaminar2::serving_pages::PagePlace;
        const std::size_t frameCount = std::size_t(seats) * pagesPerRequest;
        DeviceBuffer<std::uint8_t> seatRings(seats * ring.count), frames(frameCount * frameBytes);
        DeviceBuffer<PageEntry> pageTable(frameCount);
        DeviceBuffer<std::uint32_t> seatOfRow(seats);
        std::vector<PageEntry> tableImage(frameCount);
        for (std::size_t i = 0; i < frameCount; ++i) tableImage[i] = PageEntry::make(PagePlace::Resident, static_cast<std::uint32_t>((i * 1009u + 17u) % frameCount));
        upload(pageTable, tableImage);
        backend::PreAttentionSeats state{.seat = seatOfRow.data, .ring = seatRings.data};
        std::array<std::unique_ptr<DeviceBuffer<float>>, 2> seatKV, seatScore;
        for (int i = 0; i < 2; ++i)
            if (carries[i])
            {
                seatKV[i] = std::make_unique<DeviceBuffer<float>>(seats * carries[i]->kv.count);
                seatScore[i] = std::make_unique<DeviceBuffer<float>>(seats * carries[i]->kv.count);
                (i ? state.indexer : state.attention) = backend::PreAttentionSeats::Compressor{seatKV[i]->data, seatScore[i]->data,
                    PagedEntries::of(frames.data, sectionAt[i], frameBytes, pageTable.data, pagesPerRequest, std::uint32_t(entryBytes[i]), pageTokens, unsigned(ratio))};
            }
        const auto placeOf = [&](int i, unsigned seat, unsigned entry) {
            return std::size_t(tableImage[seat * pagesPerRequest + entry / perPage].index()) * frameBytes + sectionAt[i] + entry % perPage * entryBytes[i];
        };
        struct Request { std::vector<std::uint8_t> ring; std::array<std::vector<float>, 2> kv, score; std::array<std::vector<std::uint8_t>, 2> pool; };
        std::vector<Request> before(seats);
        for (unsigned seat = 0; seat < seats; ++seat)
        {
            auto &q = before[seat];
            q.ring = ringSeed;
            std::rotate(q.ring.begin(), q.ring.begin() + std::ptrdiff_t(seat * 17u * entryBytes[0]), q.ring.end());
            for (int i = 0; i < 2; ++i)
                if (carries[i])
                {
                    q.kv[i] = randomVector(carries[i]->kv.count, 6116 + int(seat), 0.125f);
                    q.score[i] = randomVector(carries[i]->score.count, 6217 + int(seat), 0.125f);
                    const std::size_t entries = std::size_t(pagesPerRequest) * perPage;
                    q.pool[i].resize(entries * entryBytes[i]);
                    for (std::size_t e = 0; e < entries; ++e)
                        std::memcpy(q.pool[i].data() + e * entryBytes[i], poolSeeds[i].data() + (e + seat * 131u) % 1024u % std::size_t(pitch) * entryBytes[i], entryBytes[i]);
                }
        }
        const auto rowMemoryAt = [&](unsigned r, int position) {
            auto &row = *rows[r];
            for (int j = 0; j < RegionCount; ++j)
                upload(*row.regions[j], std::vector<float>(row.regions[j]->count, ratio && (j == Post || j == Comb) ? 0.25f : unwritten));
            for (auto *b : {&row.attention, &row.partial, &row.low, &row.sum, &row.scores}) upload(*b, std::vector<float>(b->count, poison));
            upload(row.ids, std::vector<std::int32_t>(row.ids.count, 117527));
            upload(row.trunk, randomVector(row.trunk.count, 7349 + position + 7 * int(r), 0.23f));
            upload(row.prior, randomVector(row.prior.count, 7449 + position + 7 * int(r), 0.125f));
        };
        const auto resultsOf = [&](unsigned r, bool ranked) {
            auto &row = *rows[r];
            std::vector<std::pair<const char *, std::vector<float>>> all;
            all.emplace_back("streams", download(row.trunk));
            for (int j = 0; j < RegionCount; ++j)
                if ((j != IndexQuery && j != IndexWeights) || ratio != 4 || ranked) all.emplace_back("projection", download(*row.regions[j]));
            all.emplace_back("attention", download(row.attention));
            all.emplace_back("low-rank row", download(row.low));
            all.emplace_back("output", download(row.sum));
            if (ratio == 4)
            {
                const auto ids = download(row.ids);
                all.emplace_back("shortlist", std::vector<float>(ids.begin(), ids.end()));
            }
            return all;
        };
        const auto sameFloats = [](const std::vector<float> &x, const std::vector<float> &y) {
            return x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size() * sizeof(float));
        };
        const auto patch = [](auto &image, std::size_t offset, const auto *from, std::size_t count) {
            std::copy_n(from, count, image.begin() + std::ptrdiff_t(offset));
        };

        struct Shape { unsigned count, width; };
        for (const auto [count, width] : std::array<Shape, 7>{{{12u, 3u}, {16u, 2u}, {18u, 3u}, {24u, 3u}, {32u, 4u}, {48u, 6u}, {64u, 8u}}})
        {
            SCOPED_TRACE(::testing::Message() << "count=" << count << " width=" << width);
            CUDA_OK(cudaMemset(banksBuf.data, 0, banksBuf.count));
            CUDA_OK(cudaMemset(arrivalsBuf.data, 0, arrivalsBuf.count));
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto body = backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(count), rowMem, generation,
                llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::Seats, &state, width,
                wideTableBuf.data, wideTableBuf.count, stream_);
            llaminar2::CUDAGraphCapture served(stream_, ordinal);
            ASSERT_TRUE(served.beginCapture());
            body.record(stream_, generation);
            ASSERT_TRUE(served.endCapture());
            ASSERT_EQ(served.computeNodeCount(), 1u);
            ASSERT_TRUE(served.instantiate());

            const std::vector<std::array<int, seats>> seatStartCases = {
                {0, 1, 2, 3, 4, 5, 6, 7},                          // Short context: stresses OutputB vs pre-split state & partial-tile OutputB
                {100, 100, 100, 100, 100, 100, 100, 100},          // Non-sliding raw + CSA !scoring prefix reuse
                {140, 140, 140, 140, 140, 140, 140, 140},          // Sliding raw shift + aligned compressed
                {3, 100, 124, 126, 127, 134, 254, 700},            // Mixed non-scoring boundaries (127/128 straddle, mod-4, mod-128!)
                {100, 126, 127, 134, 254, 2046, 2500, 5500},       // Mixed scoring boundaries + seatMode scoreWide
            };
            const std::array<std::uint32_t, seats> chosenSeats{3, 0, 7, 1, 6, 2, 5, 4};
            for (const auto &starts : seatStartCases)
            {
                SCOPED_TRACE(::testing::Message() << "starts[0]=" << starts[0] << " starts[7]=" << starts[7]);
                std::vector<std::int32_t> at(kCap, 0);
                for (unsigned r = 0; r < count; ++r) at[r] = starts[r / width] + int(r % width);
                bool ranked = false;
                for (unsigned r = 0; r < count; ++r) ranked |= (at[r] + 1) / 4 > topK;

                std::vector<decltype(resultsOf(0u, true))> expected;
                std::vector<Request> after = before;
                for (unsigned r = 0; r < count; ++r)
                {
                    auto &q = after[chosenSeats[r / width]];
                    upload(ring, q.ring);
                    for (int i = 0; i < 2; ++i)
                        if (auto *carry = carries[i])
                        {
                            upload(carry->kv, q.kv[i]);
                            upload(carry->score, q.score[i]);
                            CUDA_OK(cudaMemcpy(carry->pool.data, q.pool[i].data(), std::min(q.pool[i].size(), carry->pool.count), cudaMemcpyHostToDevice));
                        }
                    upload(positions, at);
                    rowMemoryAt(r, at[r]);
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    ASSERT_TRUE(serial[r]->launch());
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    expected.push_back(resultsOf(r, ranked));
                    q.ring = download(ring);
                    for (int i = 0; i < 2; ++i)
                        if (auto *carry = carries[i])
                        {
                            q.kv[i] = download(carry->kv);
                            q.score[i] = download(carry->score);
                            CUDA_OK(cudaMemcpy(q.pool[i].data(), carry->pool.data, std::min(q.pool[i].size(), carry->pool.count), cudaMemcpyDeviceToHost));
                        }
                }
                const auto sessionOf = [&](const std::vector<Request> &all) {
                    std::tuple<std::vector<std::uint8_t>, std::array<std::vector<float>, 4>, std::vector<std::uint8_t>> m;
                    std::get<0>(m).resize(seatRings.count);
                    std::get<2>(m).assign(frames.count, 0xa5u);
                    for (unsigned seat = 0; seat < seats; ++seat)
                    {
                        patch(std::get<0>(m), seat * ring.count, all[seat].ring.data(), ring.count);
                        for (int i = 0; i < 2; ++i)
                            if (carries[i])
                            {
                                const std::size_t cells = carries[i]->kv.count;
                                for (auto *v : {&std::get<1>(m)[2 * i], &std::get<1>(m)[2 * i + 1]}) v->resize(seats * cells);
                                patch(std::get<1>(m)[2 * i], seat * cells, all[seat].kv[i].data(), cells);
                                patch(std::get<1>(m)[2 * i + 1], seat * cells, all[seat].score[i].data(), cells);
                                for (unsigned e = 0; e < pagesPerRequest * perPage; ++e)
                                    patch(std::get<2>(m), placeOf(i, seat, e), all[seat].pool[i].data() + e * entryBytes[i], entryBytes[i]);
                            }
                    }
                    return m;
                };
                const auto [rings0, carries0, frames0] = sessionOf(before);
                upload(seatRings, rings0);
                upload(frames, frames0);
                for (int i = 0; i < 2; ++i)
                    if (carries[i]) { upload(*seatKV[i], carries0[2 * i]); upload(*seatScore[i], carries0[2 * i + 1]); }
                upload(seatOfRow, std::vector<std::uint32_t>(chosenSeats.begin(), chosenSeats.end()));
                upload(positions, at);
                for (unsigned r = 0; r < count; ++r) rowMemoryAt(r, at[r]);
                CUDA_OK(cudaStreamSynchronize(stream_));
                ASSERT_TRUE(served.launch());
                CUDA_OK(cudaStreamSynchronize(stream_));
                for (unsigned r = 0; r < count; ++r)
                {
                    const auto actual = resultsOf(r, ranked);
                    ASSERT_EQ(actual.size(), expected[r].size());
                    for (std::size_t k = 0; k < actual.size(); ++k)
                        ASSERT_TRUE(sameFloats(actual[k].second, expected[r][k].second))
                            << "Wide Seats ratio=" << ratio << " count=" << count << " width=" << width
                            << " row=" << r << " at=" << at[r] << ": " << actual[k].first << " " << k << " differs from serial";
                }
                const auto [rings1, carries1, frames1] = sessionOf(after);
                ASSERT_TRUE(download(seatRings) == rings1) << "raw windows";
                ASSERT_TRUE(download(frames) == frames1) << "pages";
                for (int i = 0; i < 2; ++i)
                    if (carries[i])
                    {
                        ASSERT_TRUE(sameFloats(download(*seatKV[i]), carries1[2 * i])) << "carried values of compressor " << i;
                        ASSERT_TRUE(sameFloats(download(*seatScore[i]), carries1[2 * i + 1])) << "carried scores of compressor " << i;
                    }
            }
        }

        // Device-counted liveRows replay (Issue #163 Stage 2): one captured capacity=32 graph replayed
        // across varying live row counts (24 -> 9 -> 32 -> 12) must match serial 1-row PreAttentionFlow at 0-ULP.
        {
            constexpr unsigned kCountedCap = 32u;
            DeviceBuffer<std::uint32_t> dLiveRows(1u), countedRowSeats(kCountedCap);
            DeviceBuffer<std::uint8_t> dReqFirst(kCountedCap), dReqWidth(kCountedCap);
            auto countedState = state;
            countedState.seat = countedRowSeats.data;
            CUDA_OK(cudaMemset(banksBuf.data, 0, banksBuf.count));
            CUDA_OK(cudaMemset(arrivalsBuf.data, 0, arrivalsBuf.count));
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto countedBody = backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(kCountedCap), rowMem, generation,
                llaminar2::NativeCoResidencyReservation::none(), backend::PreAttentionRowsKind::Seats, &countedState, 1u,
                wideTableBuf.data, wideTableBuf.count, stream_, dReqFirst.data, dReqWidth.data, dLiveRows.data);
            llaminar2::CUDAGraphCapture countedGraph(stream_, ordinal);
            ASSERT_TRUE(countedGraph.beginCapture());
            countedBody.record(stream_, generation);
            ASSERT_TRUE(countedGraph.endCapture());
            ASSERT_EQ(countedGraph.computeNodeCount(), 1u);
            ASSERT_TRUE(countedGraph.instantiate());

            struct LiveWave { std::vector<unsigned> widths; };
            const std::array<LiveWave, 4> waves{{
                {{3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u}}, // 24 live rows
                {{1u, 2u, 1u, 1u, 2u, 1u, 1u}},     //  9 live rows (large-to-small)
                {{4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u}}, // 32 live rows (full capacity)
                {{5u, 1u, 3u, 2u, 1u}},             // 12 live rows (heterogeneous ragged)
            }};
            const std::array<int, seats> baseStarts{100, 126, 127, 134, 254, 2046, 2500, 5500};
            const std::array<std::uint32_t, seats> chosenSeats{3, 0, 7, 1, 6, 2, 5, 4};
            for (const auto &wave : waves)
            {
                unsigned live = 0u;
                std::vector<std::uint8_t> hFirst(kCountedCap, 0u), hWidth(kCountedCap, 1u);
                std::vector<std::uint32_t> hRowSeats(kCountedCap, 0u);
                std::vector<std::int32_t> at(kCap, 0);
                for (std::size_t qIdx = 0; qIdx < wave.widths.size(); ++qIdx)
                {
                    const unsigned w = wave.widths[qIdx];
                    const std::uint32_t seat = chosenSeats[qIdx];
                    for (unsigned off = 0u; off < w; ++off)
                    {
                        hFirst[live + off] = static_cast<std::uint8_t>(live);
                        hWidth[live + off] = static_cast<std::uint8_t>(w);
                        hRowSeats[live + off] = seat;
                        at[live + off] = baseStarts[qIdx] + static_cast<int>(off);
                    }
                    live += w;
                }
                SCOPED_TRACE(::testing::Message() << "counted ratio=" << ratio << " live=" << live);
                bool ranked = false;
                for (unsigned r = 0; r < live; ++r) ranked |= (at[r] + 1) / 4 > topK;

                std::vector<decltype(resultsOf(0u, true))> expected;
                std::vector<Request> after = before;
                for (unsigned r = 0; r < live; ++r)
                {
                    auto &q = after[hRowSeats[r]];
                    upload(ring, q.ring);
                    for (int i = 0; i < 2; ++i)
                        if (auto *carry = carries[i])
                        {
                            upload(carry->kv, q.kv[i]);
                            upload(carry->score, q.score[i]);
                            CUDA_OK(cudaMemcpy(carry->pool.data, q.pool[i].data(), std::min(q.pool[i].size(), carry->pool.count), cudaMemcpyHostToDevice));
                        }
                    upload(positions, at);
                    rowMemoryAt(r, at[r]);
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    ASSERT_TRUE(serial[r]->launch());
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    expected.push_back(resultsOf(r, ranked));
                    q.ring = download(ring);
                    for (int i = 0; i < 2; ++i)
                        if (auto *carry = carries[i])
                        {
                            q.kv[i] = download(carry->kv);
                            q.score[i] = download(carry->score);
                            CUDA_OK(cudaMemcpy(q.pool[i].data(), carry->pool.data, std::min(q.pool[i].size(), carry->pool.count), cudaMemcpyDeviceToHost));
                        }
                }
                const auto sessionOf = [&](const std::vector<Request> &all) {
                    std::tuple<std::vector<std::uint8_t>, std::array<std::vector<float>, 4>, std::vector<std::uint8_t>> m;
                    std::get<0>(m).resize(seatRings.count);
                    std::get<2>(m).assign(frames.count, 0xa5u);
                    for (unsigned seat = 0; seat < seats; ++seat)
                    {
                        patch(std::get<0>(m), seat * ring.count, all[seat].ring.data(), ring.count);
                        for (int i = 0; i < 2; ++i)
                            if (carries[i])
                            {
                                const std::size_t cells = carries[i]->kv.count;
                                for (auto *v : {&std::get<1>(m)[2 * i], &std::get<1>(m)[2 * i + 1]}) v->resize(seats * cells);
                                patch(std::get<1>(m)[2 * i], seat * cells, all[seat].kv[i].data(), cells);
                                patch(std::get<1>(m)[2 * i + 1], seat * cells, all[seat].score[i].data(), cells);
                                for (unsigned e = 0; e < pagesPerRequest * perPage; ++e)
                                    patch(std::get<2>(m), placeOf(i, seat, e), all[seat].pool[i].data() + e * entryBytes[i], entryBytes[i]);
                            }
                    }
                    return m;
                };
                const auto [rings0, carries0, frames0] = sessionOf(before);
                upload(seatRings, rings0);
                upload(frames, frames0);
                for (int i = 0; i < 2; ++i)
                    if (carries[i]) { upload(*seatKV[i], carries0[2 * i]); upload(*seatScore[i], carries0[2 * i + 1]); }
                upload(countedRowSeats, hRowSeats);
                upload(dReqFirst, hFirst);
                upload(dReqWidth, hWidth);
                upload(dLiveRows, std::vector<std::uint32_t>{live});
                upload(positions, at);
                for (unsigned r = 0; r < live; ++r) rowMemoryAt(r, at[r]);
                CUDA_OK(cudaStreamSynchronize(stream_));
                ASSERT_TRUE(countedGraph.launch());
                CUDA_OK(cudaStreamSynchronize(stream_));
                for (unsigned r = 0; r < live; ++r)
                {
                    const auto actual = resultsOf(r, ranked);
                    ASSERT_EQ(actual.size(), expected[r].size());
                    for (std::size_t k = 0; k < actual.size(); ++k)
                        ASSERT_TRUE(sameFloats(actual[k].second, expected[r][k].second))
                            << "Counted Wide Seats ratio=" << ratio << " live=" << live
                            << " row=" << r << " at=" << at[r] << ": " << actual[k].first << " " << k << " differs from serial";
                }
                const auto [rings1, carries1, frames1] = sessionOf(after);
                ASSERT_TRUE(download(seatRings) == rings1) << "counted raw windows";
                ASSERT_TRUE(download(frames) == frames1) << "counted pages";
                for (int i = 0; i < 2; ++i)
                    if (carries[i])
                    {
                        ASSERT_TRUE(sameFloats(download(*seatKV[i]), carries1[2 * i])) << "counted carried values of compressor " << i;
                        ASSERT_TRUE(sameFloats(download(*seatScore[i]), carries1[2 * i + 1])) << "counted carried scores of compressor " << i;
                    }
            }
        }
    }
    std::printf("WIDE_SEATS_PRE_ATTENTION 0-ULP PASS (ratio=0,128,4; rows=16,24,32,48,64; counted 24->9->32->12; all boundary regimes)\n");
}

TEST_F(DeepSeekV4CUDAKernels, DecodeStepComponentBreakdown)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace projection = llaminar2::cuda;
    using Bank = decode_flow::PreAttentionBank;
    using Half = projection::FloatingDecodeProjection;
    constexpr unsigned kCap = decode_flow::kMaxWideBodyRows; // 64
    constexpr int groups = int(decode_flow::PreAttentionSchedule::kGroups), rank = 1024, hidden = 4096, hc = 4, mixWidth = (2 + hc) * hc, dim = 512,
        heads = groups * 8, reduction = groups * rank, idxHeads = 64, idxDim = 128, wide = 2 * dim, window = 128, topK = 512, context = 65536;
    constexpr std::uint64_t generation = 99;
    static constexpr RowExtent one{1, nullptr};
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Requires Hopper";
    llaminar2::initializeCUDAHardwareMetadata();
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));

    // 1. BF16 LMHead (N=64640, K=4096, TP2 shard) & DSpark DraftHead
    {
        constexpr int N = 64640, K = 4096;
        DeviceBuffer<std::uint16_t> W(std::size_t(N) * K);
        DeviceBuffer<float> A(std::size_t(kCap) * K), C(std::size_t(kCap) * N), Cref(std::size_t(kCap) * N);
        {
            std::vector<std::uint16_t> hW(W.count);
            for (std::size_t i = 0; i < hW.size(); ++i) hW[i] = static_cast<std::uint16_t>(0x3b80u + (((i * 2654435761u) >> 24) & 0xffu));
            upload(W, hW);
            upload(A, randomVector(A.count, 7711, 0.25f));
        }
        const float *hA[1] = {A.data};
        const float *hB[1] = {reinterpret_cast<const float *>(W.data)};
        float *hC[1] = {C.data};
        // 0-ULP parity check vs M=1 serial for M=8, 12, 16, 24, 32
        for (int r = 0; r < 32; ++r)
        {
            const float *hA1[1] = {A.data + std::size_t(r) * K};
            float *hC1[1] = {Cref.data + std::size_t(r) * N};
            ASSERT_TRUE(cudaFp32x16_tiny_batched_projection(hA1, hB, hC1, 1, N, K, 1, 1, ordinal, stream_));
        }
        CUDA_OK(cudaStreamSynchronize(stream_));
        const auto refAll = download(Cref);
        for (int M : {1, 4, 8, 12, 16, 24, 32})
        {
            CUDA_OK(cudaMemsetAsync(C.data, 0, std::size_t(M) * N * sizeof(float), stream_));
            llaminar2::CUDAGraphCapture cap(stream_, ordinal);
            ASSERT_TRUE(cap.beginCapture());
            ASSERT_TRUE(cudaFp32x16_tiny_batched_projection(hA, hB, hC, M, N, K, 1, 1, ordinal, stream_));
            ASSERT_TRUE(cap.endCapture());
            ASSERT_TRUE(cap.instantiate());
            ASSERT_TRUE(cap.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto got = download(C);
            ASSERT_EQ(std::memcmp(got.data(), refAll.data(), std::size_t(M) * N * sizeof(float)), 0) << "LMHead_BF16 0-ULP mismatch at M=" << M;
            const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return cap.launch(); });
            std::printf("BREAKDOWN LMHead_BF16 M=%2d N=%d K=%d warm=%.1f us cold=%.1f us (0-ULP PASS)\n", M, N, K, warm, cold);
        }
        // 1b. Batch-invariant 3-limb exact BF16 Tensor-Core LMHead: 0-ULP M=1 == M=4..32 + max err vs FP32
        {
            DeviceBuffer<float> CtcRef(std::size_t(kCap) * N);
            for (int r = 0; r < 32; ++r)
                ASSERT_TRUE(cudaFp32xBf16_exact_3limb_tc_lmhead(
                    A.data + std::size_t(r) * K, W.data, CtcRef.data + std::size_t(r) * N, 1, N, K, ordinal, stream_));
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto tcRefAll = download(CtcRef);
            float maxAbsErr = 0.f, maxRef = 0.f;
            for (std::size_t i = 0; i < std::size_t(24) * N; ++i)
            {
                maxAbsErr = std::max(maxAbsErr, std::fabs(tcRefAll[i] - refAll[i]));
                maxRef = std::max(maxRef, std::fabs(refAll[i]));
            }
            for (int M : {1, 4, 8, 12, 16, 24, 32})
            {
                CUDA_OK(cudaMemsetAsync(C.data, 0, std::size_t(M) * N * sizeof(float), stream_));
                llaminar2::CUDAGraphCapture cap(stream_, ordinal);
                ASSERT_TRUE(cap.beginCapture());
                ASSERT_TRUE(cudaFp32xBf16_exact_3limb_tc_lmhead(A.data, W.data, C.data, M, N, K, ordinal, stream_));
                ASSERT_TRUE(cap.endCapture());
                ASSERT_TRUE(cap.instantiate());
                ASSERT_TRUE(cap.launch());
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto got = download(C);
                ASSERT_EQ(std::memcmp(got.data(), tcRefAll.data(), std::size_t(M) * N * sizeof(float)), 0)
                    << "LMHead_BF16_3LimbTC 0-ULP mismatch vs M=1 at M=" << M;
                const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return cap.launch(); });
                std::printf("BREAKDOWN LMHead_3LimbTC M=%2d N=%d K=%d warm=%.1f us cold=%.1f us (0-ULP M=1 PASS, maxAbs=%.2e maxRef=%.3f ref0=%.5f tc0=%.5f)\n",
                            M, N, K, warm, cold, maxAbsErr, maxRef, refAll[0], tcRefAll[0]);
            }
        }
        DeviceBuffer<std::byte> planeBuf(llaminar2::deepseek4::CUDADraftHeadPlane::bytes(N, K));
        const auto plane = llaminar2::deepseek4::CUDADraftHeadPlane::encode(
            W.data, 0, N, K, std::span<std::byte>(planeBuf.data, planeBuf.count), stream_);
        CUDA_OK(cudaStreamSynchronize(stream_));
        for (auto [reqs, props] : std::array<std::pair<int, int>, 6>{{{1, 5}, {4, 5}, {6, 5}, {8, 2}, {8, 3}, {8, 5}}})
        {
            llaminar2::CUDAGraphCapture cap(stream_, ordinal);
            ASSERT_TRUE(cap.beginCapture());
            plane.recordBatch(A.data, reqs, props, props, C.data, hardware.multiProcessorCount, stream_);
            ASSERT_TRUE(cap.endCapture());
            ASSERT_TRUE(cap.instantiate());
            const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return cap.launch(); });
            std::printf("BREAKDOWN DraftHead_INT8 reqs=%d props=%d rows=%2d warm=%.1f us cold=%.1f us\n", reqs, props, reqs * props, warm, cold);
        }
        // 1c. PredictorKV CommittedBF16: fc (4096x12288) + 3x kv (512x4096) at rows=16, 20, 24
        {
            constexpr int kFcN = 4096, kFcK = 12288, kKvN = 512, kKvK = 4096, kPitch = 24;
            DeviceBuffer<std::uint16_t> fcW(std::size_t(kFcN) * kFcK), kvW(std::size_t(3) * kKvN * kKvK);
            DeviceBuffer<float> fcIn(std::size_t(kPitch) * kFcK), fcOut(std::size_t(kPitch) * kFcN), kvOut(std::size_t(3) * kPitch * kKvN);
            DeviceBuffer<std::int32_t> liveBuf(1);
            CUDA_OK(cudaMemsetAsync(fcW.data, 0x3c, fcW.count * sizeof(std::uint16_t), stream_));
            CUDA_OK(cudaMemsetAsync(kvW.data, 0x3c, kvW.count * sizeof(std::uint16_t), stream_));
            CUDA_OK(cudaMemsetAsync(fcIn.data, 0, fcIn.count * sizeof(float), stream_));
            for (int r : {12, 16, 20, 24})
            {
                upload(liveBuf, std::vector<std::int32_t>{r});
                llaminar2::CUDAGraphCapture capFc(stream_, ordinal);
                ASSERT_TRUE(capFc.beginCapture());
                llaminar2::deepseek4::recordCUDADeepSeekV4DSparkCommittedBF16(
                    {liveBuf.data, kPitch, kPitch},
                    {{fcW.data, fcW.count}, {fcIn.data, fcIn.count}, {fcOut.data, fcOut.count}, kFcN, kFcK, 0}, stream_);
                ASSERT_TRUE(capFc.endCapture());
                ASSERT_TRUE(capFc.instantiate());
                const auto [wFc, cFc] = warmAndColdMicroseconds(stream_, [&] { return capFc.launch(); });

                std::array<llaminar2::deepseek4::DSparkCommittedBF16Projection, 3> kvProjs{};
                for (int l = 0; l < 3; ++l)
                    kvProjs[l] = {{kvW.data + std::size_t(l) * kKvN * kKvK, std::size_t(kKvN) * kKvK},
                                  {fcOut.data, std::size_t(kPitch) * kKvK},
                                  {kvOut.data + std::size_t(l) * kPitch * kKvN, std::size_t(kPitch) * kKvN},
                                  kKvN, kKvK, 0};
                llaminar2::CUDAGraphCapture capKv(stream_, ordinal);
                ASSERT_TRUE(capKv.beginCapture());
                llaminar2::deepseek4::recordCUDADeepSeekV4DSparkCommittedBF16({liveBuf.data, kPitch, kPitch}, kvProjs, stream_);
                ASSERT_TRUE(capKv.endCapture());
                ASSERT_TRUE(capKv.instantiate());
                const auto [wKv, cKv] = warmAndColdMicroseconds(stream_, [&] { return capKv.launch(); });
                std::printf("BREAKDOWN PredictorKV rows=%2d fc=%.1f us (cold %.1f) 3xkv=%.1f us (cold %.1f) total=%.1f us\n",
                            r, wFc, cFc, wKv, cKv, wFc + wKv);
            }
        }
    }

    // 2. Pre-Attention Seats & DraftSeats across ratio = 0, 128, 4 and rows = 1, 8, 16, 24, 32, 40
    struct Exact
    {
        DeviceBuffer<std::uint16_t> wide;
        DeviceBuffer<std::uint8_t> plane;
        std::size_t cells;
        Exact(unsigned rows, unsigned width, unsigned seed) : wide(std::size_t(rows) * width), plane(SharedFP8Geometry::weightPlane(rows, width).bytes()), cells(wide.count)
        {
            (void)seed;
            std::vector<std::uint8_t> packed(plane.count, 120u);
            if (cudaMemcpy(plane.data, packed.data(), packed.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemset(wide.data, 0x3c, wide.count * sizeof(std::uint16_t)) != cudaSuccess)
                throw std::runtime_error("Exact init failed");
        }
        decode_flow::ExactMatrix operand() const { return {plane.data, plane.data + cells}; }
    };
    Exact queryA{1024u, 4096u, 1}, rawKV{512u, 4096u, 2}, queryB{16384u, 1024u, 3}, indexQuery{8192u, 1024u, 4}, outputA{4096u, 4096u, 5}, outputB{4096u, 4096u, 6};
    DeviceBuffer<float> matrix(mixWidth * hc * hidden), scale(3), base(mixWidth), gain(hidden), queryGain(rank), rawGain(dim), sinks(heads);
    DeviceBuffer<std::uint16_t> halfMatrix(std::size_t(wide) * hidden);
    CUDA_OK(cudaMemset(matrix.data, 0, matrix.count * sizeof(float)));
    CUDA_OK(cudaMemset(halfMatrix.data, 0x3c, halfMatrix.count * sizeof(std::uint16_t)));
    upload(scale, std::vector<float>{0.25f, 0.50f, 0.375f});
    upload(base, std::vector<float>(mixWidth, 0.05f));
    upload(gain, std::vector<float>(hidden, 1.0f));
    upload(queryGain, std::vector<float>(rank, 1.0f));
    upload(rawGain, std::vector<float>(dim, 1.0f));
    upload(sinks, std::vector<float>(heads, 0.1f));
    const auto positiveRope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const RopePolicy bottleneckRope{.ropeDim = 0};
    const PackedKVEntryFormat fmt{dim, 64};
    const PackedIndexerKeyFormat keyFmt{idxDim, IndexerStorage::HopperE4M3};

    enum Region { Mixes, Normalized, Post, Comb, QueryA, QueryB, RawKV, CompKV, CompScore, IndexKV, IndexScore, IndexWeights, IndexQuery, RegionCount };
    const std::array<int, RegionCount> widths{mixWidth, hidden, hc, hc * hc, rank, heads * dim, dim, wide, wide, 2 * idxDim, 2 * idxDim, idxHeads, idxHeads * idxDim};
    struct RowBuffers
    {
        std::array<std::unique_ptr<DeviceBuffer<float>>, RegionCount> regions;
        DeviceBuffer<float> trunk, prior, attention, partial, low, sum, scores;
        DeviceBuffer<std::int32_t> ids;
        RowBuffers(const std::array<int, RegionCount> &w, int pitch)
            : trunk(hc * hidden), prior(hidden), attention(heads * dim), partial(deepSeekV4SparseAttentionPartialElements(heads, dim)), low(reduction), sum(hidden), scores(pitch), ids(topK)
        {
            for (unsigned i = 0; i < RegionCount; ++i)
            {
                regions[i] = std::make_unique<DeviceBuffer<float>>(w[i]);
                if (cudaMemset(regions[i]->data, 0, regions[i]->count * sizeof(float)) != cudaSuccess)
                    throw std::runtime_error("RowBuffers init failed");
            }
            if (cudaMemset(trunk.data, 0, trunk.count * sizeof(float)) != cudaSuccess ||
                cudaMemset(prior.data, 0, prior.count * sizeof(float)) != cudaSuccess)
                throw std::runtime_error("RowBuffers init failed");
        }
    };
    DeviceBuffer<std::int32_t> positions(kCap);
    DeviceBuffer<std::uint8_t> banks(kCap * sizeof(Bank));
    DeviceBuffer<std::uint8_t> arrivalsBuf(kCap * sizeof(decode_flow::PreAttentionRowArrivals));
    DeviceBuffer<std::uint8_t> scratchBuf(kCap * sizeof(decode_flow::PreAttentionRowScratch));
    DeviceBuffer<std::uint8_t> wideTableBuf(kCap * backend::NativeAttentionRowsGrid::kWideTableRowBytes);
    auto *const rowScratch = reinterpret_cast<decode_flow::PreAttentionRowScratch *>(scratchBuf.data);
    DeviceBuffer<std::uint8_t> ring(window * fmt.entryBytes());
    CUDA_OK(cudaMemset(ring.data, 0, ring.count));

    double layerUs[3][6][2] = {}; // [ratioIdx][cfgIdx][posIdx]
    const std::array<std::pair<unsigned, unsigned>, 6> cfgs{{{1, 1}, {8, 1}, {16, 2}, {24, 3}, {32, 4}, {40, 5}}};

    for (int ri = 0; ri < 3; ++ri)
    {
        const int ratio = ri == 0 ? 0 : (ri == 1 ? 128 : 4);
        const int pitch = ratio ? context / ratio : 1;
        std::vector<std::unique_ptr<RowBuffers>> rows;
        for (unsigned r = 0; r < kCap; ++r) rows.push_back(std::make_unique<RowBuffers>(widths, pitch));
        struct Carry
        {
            CompressorGeometry geometry;
            DeviceBuffer<float> kv, score, bias;
            DeviceBuffer<std::uint8_t> pool;
            explicit Carry(CompressorGeometry g) : geometry(g), kv(g.stateRows() * g.projectionWidth()), score(kv.count), bias(g.ratio * g.projectionWidth()), pool(g.poolRows * g.entryBytes())
            {
                if (cudaMemset(kv.data, 0, kv.count * sizeof(float)) != cudaSuccess ||
                    cudaMemset(score.data, 0, score.count * sizeof(float)) != cudaSuccess ||
                    cudaMemset(bias.data, 0, bias.count * sizeof(float)) != cudaSuccess ||
                    cudaMemset(pool.data, 0, pool.count) != cudaSuccess)
                    throw std::runtime_error("Carry init failed");
            }
            backend::IngressCompactStateBinding bind(const std::int32_t *position, const backend::DecodeCompressorInputs &input, const float *g, RopePolicy rope) const
            {
                return {{one, geometry, position, input.kv.output, input.score.output, bias.data, kv.data, score.data, g, 1e-6f, rope, pool.data}, kv.data, score.data};
            }
        };
        std::optional<Carry> attentionCarry, indexerCarry;
        if (ratio) attentionCarry.emplace(CompressorGeometry{ratio, dim, context / ratio, CompressedStream::Attention, 64});
        if (ratio == 4) indexerCarry.emplace(CompressorGeometry{4, idxDim, context / ratio, CompressedStream::Indexer, 0, IndexerStorage::HopperE4M3});

        std::vector<backend::NativeAttentionProgram> programs;
        for (unsigned r = 0; r < kCap; ++r)
        {
            auto &row = *rows[r];
            const std::int32_t *const position = positions.data + r;
            const auto ptr = [&](Region region) { return row.regions[region]->data; };
            const auto bf16 = [&](Region region, const std::uint16_t *w, int width) {
                return backend::DecodeProjectionOutput{Half{Half::Encoding::BF16, w, widths[region], width}, ptr(region), widths[region]};
            };
            backend::DecodeIngressBinding inv{
                .mixes = {Half{Half::Encoding::FP32, matrix.data, mixWidth, hc * hidden}, ptr(Mixes), mixWidth},
                .read = {.extent = one, .hc = hc, .hidden = hidden, .trunk = row.trunk.data, .mixes = ptr(Mixes), .scale = scale.data, .base = base.data,
                         .gain = gain.data, .output = ptr(Normalized), .post = ptr(Post), .comb = ptr(Comb)},
                .queryA = bf16(QueryA, queryA.wide.data, hidden),
                .queryBottleneck = {one, 1, rank, true, 1e-6f, queryGain.data, bottleneckRope, false, ActivationQuant::None, position, ptr(QueryA)},
                .queryB = bf16(QueryB, queryB.wide.data, rank),
                .queryFinish = {one, heads, dim, true, 1e-6f, nullptr, positiveRope, false, ActivationQuant::None, position, ptr(QueryB)},
                .rawKV = bf16(RawKV, rawKV.wide.data, hidden),
                .rawFinish = {one, 1, dim, true, 1e-6f, rawGain.data, positiveRope, false, ActivationQuant::FP8NopeBF16Rope, position, ptr(RawKV)},
                .codes = {}, .scales = {}};
            if (ratio)
            {
                auto a = bf16(CompKV, halfMatrix.data, hidden), b = bf16(CompScore, halfMatrix.data, hidden);
                if (ratio == 128) { a.columns = b.columns = dim; std::get<Half>(a.weights).columns = dim; std::get<Half>(b.weights).columns = dim; }
                inv.compressor = backend::DecodeCompressorInputs{a, b};
                inv.compressor->state = attentionCarry->bind(position, *inv.compressor, rawGain.data, positiveRope);
                inv.priorFFN = backend::IngressFFN{{one, hc, hidden, row.prior.data, ptr(Post), ptr(Comb), row.trunk.data, row.trunk.data}, nullptr};
            }
            if (ratio == 4)
            {
                inv.indexer = backend::DecodeIndexerInputs{{bf16(IndexKV, halfMatrix.data, hidden), bf16(IndexScore, halfMatrix.data, hidden)},
                    bf16(IndexWeights, halfMatrix.data, hidden), bf16(IndexQuery, indexQuery.wide.data, rank),
                    {one, idxHeads, idxDim, false, 1e-6f, nullptr, positiveRope, false, ActivationQuant::HadamardE4M3, position, ptr(IndexQuery)}};
                inv.indexer->compressor.state = indexerCarry->bind(position, inv.indexer->compressor, rawGain.data, positiveRope);
            }
            const auto access = ratio == 4 ? CompressedAccess::Selected : ratio ? CompressedAccess::All : CompressedAccess::None;
            backend::NativeAttentionBinding sparse{llaminar2::DeviceRowRange::fullyActive(1),
                {one, heads, fmt, window, ratio, topK, access, 1.f / std::sqrt(float(dim)), positiveRope, position, ptr(QueryB), ptr(RawKV), ring.data,
                 ratio ? attentionCarry->pool.data : nullptr, ratio == 4 ? row.ids.data : nullptr, sinks.data, row.attention.data, row.partial.data,
                 kDeepSeekV4SparseAttentionChunks},
                {one, fmt, window, position, ptr(RawKV), ring.data},
                std::nullopt, backend::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw};
            if (ratio == 4)
            {
                sparse.indexer = IndexerTopKArgs{one, idxHeads, keyFmt, ratio, topK, pitch, 1, position, ptr(IndexQuery), ptr(IndexWeights), 1.f / 64.f,
                                                 indexerCarry->pool.data, row.scores.data, row.ids.data};
                sparse.admittedContext = context;
            }
            sparse.flow = reinterpret_cast<Bank *>(banks.data) + r;
            sparse.exact = {queryA.operand(), rawKV.operand(), queryB.operand(), indexQuery.operand(), outputA.operand(), outputB.operand()};
            const backend::AttentionOutputPartialBinding output{
                {one, groups, rank, hidden, WeightFormat::BF16, outputA.wide.data, row.attention.data, row.low.data},
                Half{Half::Encoding::BF16, outputB.wide.data, hidden, reduction}, {row.sum.data, hidden}, hidden, {}, {}, sparse.raw};
            programs.push_back(backend::NativeAttentionProgram::preparePreSum(device, inv, sparse, output, generation,
                llaminar2::NativeCoResidencyReservation::none(), DecodeAttentionLayout::HopperFlow));
        }

        constexpr unsigned seats = 8, pageTokens = 256, pagesPerRequest = 24; // 6144 tokens
        const std::array<std::size_t, 2> entryBytes{std::size_t(fmt.entryBytes()), std::size_t(keyFmt.entryBytes())};
        const unsigned perPage = ratio ? pageTokens / unsigned(ratio) : 0u;
        const std::array<std::size_t, 2> sectionAt{0u, (perPage * entryBytes[0] + 255u) / 256u * 256u};
        const std::size_t frameBytes = sectionAt[1] + (ratio == 4 ? (perPage * entryBytes[1] + 255u) / 256u * 256u : 0u) + 256u;
        using llaminar2::serving_pages::PageEntry;
        using llaminar2::serving_pages::PagePlace;
        const std::size_t frameCount = std::size_t(seats) * pagesPerRequest;
        DeviceBuffer<std::uint8_t> seatRings(seats * ring.count), frames(frameCount * frameBytes);
        DeviceBuffer<PageEntry> pageTable(frameCount);
        DeviceBuffer<std::uint32_t> seatOfRow(seats);
        CUDA_OK(cudaMemset(seatRings.data, 0, seatRings.count));
        CUDA_OK(cudaMemset(frames.data, 0, frames.count));
        std::vector<PageEntry> tableImage(frameCount);
        for (std::size_t i = 0; i < frameCount; ++i) tableImage[i] = PageEntry::make(PagePlace::Resident, static_cast<std::uint32_t>(i));
        upload(pageTable, tableImage);
        upload(seatOfRow, std::vector<std::uint32_t>{0, 1, 2, 3, 4, 5, 6, 7});
        backend::PreAttentionSeats state{.seat = seatOfRow.data, .ring = seatRings.data};
        std::array<std::unique_ptr<DeviceBuffer<float>>, 2> seatKV, seatScore;
        if (attentionCarry)
        {
            seatKV[0] = std::make_unique<DeviceBuffer<float>>(seats * attentionCarry->kv.count);
            seatScore[0] = std::make_unique<DeviceBuffer<float>>(seats * attentionCarry->kv.count);
            CUDA_OK(cudaMemset(seatKV[0]->data, 0, seatKV[0]->count * sizeof(float)));
            CUDA_OK(cudaMemset(seatScore[0]->data, 0, seatScore[0]->count * sizeof(float)));
            state.attention = backend::PreAttentionSeats::Compressor{seatKV[0]->data, seatScore[0]->data,
                PagedEntries::of(frames.data, sectionAt[0], frameBytes, pageTable.data, pagesPerRequest, std::uint32_t(entryBytes[0]), pageTokens, unsigned(ratio))};
        }
        if (indexerCarry)
        {
            seatKV[1] = std::make_unique<DeviceBuffer<float>>(seats * indexerCarry->kv.count);
            seatScore[1] = std::make_unique<DeviceBuffer<float>>(seats * indexerCarry->kv.count);
            CUDA_OK(cudaMemset(seatKV[1]->data, 0, seatKV[1]->count * sizeof(float)));
            CUDA_OK(cudaMemset(seatScore[1]->data, 0, seatScore[1]->count * sizeof(float)));
            state.indexer = backend::PreAttentionSeats::Compressor{seatKV[1]->data, seatScore[1]->data,
                PagedEntries::of(frames.data, sectionAt[1], frameBytes, pageTable.data, pagesPerRequest, std::uint32_t(entryBytes[1]), pageTokens, unsigned(ratio))};
        }

        for (int ci = 0; ci < int(cfgs.size()); ++ci)
        {
            const auto [count, width] = cfgs[ci];
            if (ratio != 0 && count > 32) continue;
            CUDA_OK(cudaMemset(banks.data, 0, banks.count));
            CUDA_OK(cudaMemset(arrivalsBuf.data, 0, arrivalsBuf.count));
            CUDA_OK(cudaStreamSynchronize(stream_));
            const bool isDraft = (ratio == 0 && count == 40);
            const auto kind = isDraft ? backend::PreAttentionRowsKind::DraftSeats : backend::PreAttentionRowsKind::Seats;
            const backend::PreAttentionSeats draftState{.seat = seatOfRow.data, .ring = seatRings.data};
            const llaminar2::deepseek4::decode_flow::PreAttentionRowMemory rowMem{
                reinterpret_cast<llaminar2::deepseek4::decode_flow::PreAttentionRowArrivals *>(arrivalsBuf.data), rowScratch};
            const auto body = backend::NativeAttentionRowsGrid::prepare(device, std::span(programs).first(count), rowMem, generation,
                llaminar2::NativeCoResidencyReservation::none(), kind, isDraft ? &draftState : &state, width,
                count > 8 || isDraft ? wideTableBuf.data : nullptr,
                count > 8 || isDraft ? wideTableBuf.count : 0u, stream_);
            llaminar2::CUDAGraphCapture cap(stream_, ordinal);
            ASSERT_TRUE(cap.beginCapture());
            body.record(stream_, generation);
            ASSERT_TRUE(cap.endCapture());
            ASSERT_TRUE(cap.instantiate());

            for (int pi = 0; pi < 2; ++pi)
            {
                const int basePos = pi == 0 ? 100 : 2500;
                std::vector<std::int32_t> pos(kCap, basePos);
                for (unsigned r = 0; r < count; ++r) pos[r] = basePos + int(r % width);
                upload(positions, pos);
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return cap.launch(); });
                layerUs[ri][ci][pi] = warm;
                std::printf("BREAKDOWN PreAttn ratio=%3d kind=%s rows=%2u width=%u pos=%4d warm=%.1f us cold=%.1f us\n",
                            ratio, isDraft ? "Draft" : "Seats", count, width, basePos, warm, cold);
            }
        }
    }
    for (int pi = 0; pi < 2; ++pi)
    {
        const int basePos = pi == 0 ? 100 : 2500;
        for (int ci = 0; ci < 5; ++ci)
        {
            const auto [count, width] = cfgs[ci];
            const double totalMs = (2.0 * layerUs[0][ci][pi] + 20.0 * layerUs[1][ci][pi] + 21.0 * layerUs[2][ci][pi]) / 1000.0;
            std::printf("BREAKDOWN PreAttn_43L pos=%4d rows=%2u width=%u total=%.2f ms (Win=%.1f HCA=%.1f CSA=%.1f us)\n",
                        basePos, count, width, totalMs, layerUs[0][ci][pi], layerUs[1][ci][pi], layerUs[2][ci][pi]);
        }
    }
}
#endif
