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
#include "backends/BackendManager.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeIngress.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeOutput.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.h"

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

void DeepSeekV4CUDAKernels::replayFixedPreSum(DecodeAttentionLayout layout)
{
    const bool general = layout == DecodeAttentionLayout::GeneralPreSum, flow = layout == DecodeAttentionLayout::HopperFlow;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    const bool hopper = hardware.major == 9 && hardware.minor == 0;
    if (!general && !hopper) GTEST_SKIP() << "Requires the Hopper pre-sum";
    if (flow && !decode_flow::PreAttentionSchedule::of(decode_flow::kResidents * unsigned(hardware.multiProcessorCount - 1), 64u, 1024u).admits(32u))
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
        upload(queryGain, std::vector<float>(queryGain.count, 1.125f));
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
            // With the whole grid the dataflow also exchanges both of its rows with another card. The reference reads and writes complete rows.
            std::optional<ScriptedPeer> peer;
            const auto peerPartial = randomVector(hidden, 1116, 0.0625f);
            const bool receives = flow && guard == 4 && inv.priorFFN;
            if (flow && guard == 4) peer.emplace(ratio == 4 ? 0 : 1, stream_);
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
            upload(sinks, randomVector(heads, 907, 0.1f));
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
            else ASSERT_STREQ(entry, general   ? "deepSeekV4GeneralPreSum"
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
            auto finish = backend::DecodeOutputProgram::preparePartial(device, complete, 9u, reserve);
            llaminar2::CUDAGraphCapture independent(stream_, ordinal);
            ASSERT_TRUE(independent.beginCapture());
            start.record(stream_, 9u);
            middle.record(stream_, 9u);
            finish.record(stream_, 9u);
            ASSERT_TRUE(independent.endCapture());
            ASSERT_TRUE(independent.instantiate());
            ASSERT_EQ(independent.computeNodeCount(), 4u);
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
            for (int i = 0; i < 2; ++i)
                if (carries[i]) poolSeeds[i] = makePool(pitch, i == 1);
            constexpr std::array frames{0,    1,     3,     126,   127,   128,     2047,    2050, 2051,
                                        2052, 32767, 32771, 36863, 36867, 1048574, 1048575, 3,    0};
            std::vector<std::vector<std::uint8_t>> reference(frames.size());
            // Both tapes start from the same raw ring and compact history.
            // The second fused replay dirties every reserved view again.
            for (int pass = 0; pass < 3; ++pass)
            {
                SCOPED_TRACE(pass);
                if (flow && pass == 2)
                {
                    // Continue shortly before the launch number wraps, with the same parity: the wrap then happens in the middle of the tape.
                    static_assert(frames.size() == 18u);
                    const std::uint32_t late = 0xfffffff8u;
                    CUDA_OK(cudaMemcpyAsync(bank.data + offsetof(decode_flow::PreAttentionBank, signals) + offsetof(decode_flow::Signals, launches),
                                            &late, sizeof(late), cudaMemcpyHostToDevice, stream_));
                    CUDA_OK(cudaStreamSynchronize(stream_));
                }
                auto &capture = pass ? graph : independent;
                for (std::size_t frame = 0; frame < frames.size(); ++frame)
                {
                    int pos = frames[frame];
                    SCOPED_TRACE(pos);
                    std::vector<std::uint8_t> image;
                    const auto save = [&](const auto *p, std::size_t n) {
                        const auto *bytes = reinterpret_cast<const std::uint8_t *>(p);
                        image.insert(image.end(), bytes, bytes + n * sizeof(*p));
                    };
                    const auto vector = [&](const auto &v) { save(v.data(), v.size()); };
                    const bool chain = frame && frames[frame - 1] + 1 == pos;
                    if (!chain)
                    {
                        upload(ring, ringSeed);
                        for (int i = 0; i < 2; ++i)
                            if (auto *carry = carries[i])
                            {
                                upload(carry->kv, randomVector(carry->kv.count, 1116, 0.125f));
                                upload(carry->score, randomVector(carry->score.count, 1117, 0.125f));
                                ASSERT_EQ(poolSeeds[i].size(), carry->pool.count);
                                upload(carry->pool, poolSeeds[i]);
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
                            }
                        }
                        vector(v);
                    }
                    const int visible = ratio ? (pos + 1) / ratio : 0;
                    for (int i = 0; i < 2; ++i)
                        if (auto *carry = carries[i])
                        {
                            vector(download(carry->kv));
                            vector(download(carry->score));
                            auto data = download(carry->pool);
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
                            if (visible) save(data.data() + 16 + (visible - 1) * stride, stride);
                            ASSERT_EQ(data.front(), 0xd5);
                            ASSERT_EQ(data.back(), 0xd5);
                        }
                    auto raw = download(ring);
                    ASSERT_EQ(raw.front(), 0xd5);
                    ASSERT_EQ(raw.back(), 0xd5);
                    vector(raw);
                    if (ratio == 4)
                    {
                        auto sc = download(scores);
                        auto sel = download(ids);
                        ASSERT_EQ(sc.front(), poison);
                        ASSERT_EQ(sc.back(), poison);
                        ASSERT_EQ(sel.front(), marker);
                        ASSERT_EQ(sel.back(), marker);
                        vector(sel);
                        save(sc.data() + 1, pitch);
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
                            save(words.data() + 1 + (g * 4 + split) * 8224, 32 + payload);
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
                    }
                    if (pass)
                    {
                        ASSERT_EQ(reference[frame].size(), image.size());
                        ASSERT_EQ(std::memcmp(reference[frame].data(), image.data(), image.size()), 0);
                    }
                    else
                        reference[frame] = std::move(image);
                }
                if (flow && pass)
                {
                    std::uint32_t launches = 0;
                    std::memcpy(&launches, download(bank).data() + offsetof(decode_flow::PreAttentionBank, signals) + offsetof(decode_flow::Signals, launches), 4u);
                    ASSERT_EQ(launches, pass == 1 ? 18u : 12u) << "seven launches up to the wrap, zero skipped, eleven behind it";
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
#endif
