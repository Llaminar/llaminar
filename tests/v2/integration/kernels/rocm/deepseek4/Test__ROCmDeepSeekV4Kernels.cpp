/**
 * @file Test__ROCmDeepSeekV4Kernels.cpp
 * @brief Native ROCm DeepSeek-V4 corpus oracle suite (CPU bundle reference).
 *
 * Mirrors the CUDA oracle suite for the operations the HIP corpus implements:
 *  - HC read/write CPU parity plus byte-exact native replay and expansion,
 *  - rawStore byte-exact packing with the last-window overwrite rule,
 *  - compressorPool chunking invariance (ratio 4 and 128, both streams),
 *  - indexerTopK bit-identical scores, tie-to-lowest-id selection and
 *    bounded-pass equivalence (scoreRows 1/3/16/rows), including the captured
 *    grid being independent of pool capacity,
 *  - groupedProjection byte-exact single-row arithmetic for FP32/BF16/Q8_0 with
 *    a device-owned live count (rows beyond live stay byte-untouched),
 *  - sparseAttention monolithic, selected/all compressed access and split
 *    decode vs the CPU bundle within the documented tolerance,
 *  - captured cooperative decode output with byte-exact guarded HC publication,
 *  - image-bank expansion and zeroBank,
 *  - scored and hash routing through the shared softmax/top-k publisher,
 *  - QAT subnormals survive FTZ.
 * All GPU work runs on the caller's exact non-default HIP stream; the suite
 * executes on gfx906 hardware (wave64) while the same binary is compiled for
 * gfx1100 (wave32) — the wave-width handling is part of what is exercised.
 */
#include "backends/BackendManager.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/KernelFactory.h"
#include "kernels/rocm/deepseek4/ROCmDeepSeekV4DecodeOutput.h"
#include "kernels/rocm/moe/ROCmMoEKernelInternal.h"
#include "kernels/rocm/moe/ROCmMoEScoredRouter.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

namespace
{
using namespace llaminar2::deepseek4;

std::vector<float> randomVector(std::size_t n, std::uint32_t seed, float scale = 1.0f)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto &x : v) x = dist(rng);
    return v;
}

#define HIP_OK(expr)                                                                     \
    do                                                                                   \
    {                                                                                    \
        requireHip((expr), #expr);                                                       \
    } while (0)

/** @brief Fatal (throw) hip error check usable in value-returning helpers. */
static void requireHip(hipError_t ec, const char *what)
{
    if (ec != hipSuccess)
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(ec));
}

template <typename T> struct DeviceBuffer
{
    T *data = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(std::size_t n) : count(n)
    {
        if (hipMalloc(reinterpret_cast<void **>(&data), std::max<std::size_t>(1, n) * sizeof(T)) != hipSuccess)
            data = nullptr;
    }
    ~DeviceBuffer() { if (data) hipFree(data); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

/** @brief Own a retained HIP test graph and retire its executable before construction storage. */
struct CapturedGraph
{
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    ~CapturedGraph()
    {
        if (exec) static_cast<void>(hipGraphExecDestroy(exec));
        if (graph) static_cast<void>(hipGraphDestroy(graph));
    }
};

class ROCmDeepSeekV4Kernels : public ::testing::Test
{
protected:
    void SetUp() override
    {
        int devices = 0;
        HIP_OK(hipGetDeviceCount(&devices));
        if (devices <= 0) GTEST_SKIP() << "ROCm integration suite requires a ROCm device";
        HIP_OK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
        cpu_ = createCPUDeepSeekV4Kernels();
        gpu_ = llaminar::v2::kernels::KernelFactory::createDeepSeekV4(llaminar2::DeviceId::rocm(0));
    }
    void TearDown() override { if (stream_) hipStreamDestroy(stream_); }

    template <typename T> T *upload(DeviceBuffer<T> &buffer, const std::vector<T> &host)
    {
        HIP_OK(hipMemcpyAsync(buffer.data, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice, stream_));
        return buffer.data;
    }
    template <typename T> std::vector<T> download(const DeviceBuffer<T> &buffer)
    {
        std::vector<T> host(buffer.count);
        HIP_OK(hipMemcpyAsync(host.data(), buffer.data, host.size() * sizeof(T), hipMemcpyDeviceToHost, stream_));
        HIP_OK(hipStreamSynchronize(stream_));
        return host;
    }

    hipStream_t stream_ = nullptr;
    std::unique_ptr<IDeepSeekV4Kernels> cpu_, gpu_;
};

/** @test Replay the spill-repaired floating decode output with the exact original in-place HC boundary. */
TEST_F(ROCmDeepSeekV4Kernels, FloatingDecodeOutputAndHCReplay)
{
    namespace backend = llaminar2::deepseek4::rocm;
    using Encoding = backend::FloatingDecodeProjection::Encoding;
    int ordinal = -1;
    HIP_OK(hipGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::rocm(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);

    constexpr int groups = 3, rank = 17, width = 65, k = groups * rank, n = 47, hc = 4;
    constexpr std::uint64_t generation = 7;
    constexpr float guard = -913.125f;
    const RowExtent row{1, nullptr};
    DeviceBuffer<float> input(groups * width), low(k + 2), projection(n + 2), trunk(hc * n + 2),
        post(hc), comb(hc * hc), weightA(k * width), weightF32(n * k);
    DeviceBuffer<std::uint16_t> weight16(n * k);

    // Retain each input and initial state across the three exact encodings.
    // The bounded dyadic operands also make every partial and the scalar CPU
    // sum exactly representable regardless of the backend's reduction order.
    std::vector<float> a(weightA.count), b(weightF32.count), gains{0.25f, 0.5f, 0.125f, 0.75f};
    std::vector<float> coefficients(comb.count);
    std::vector<std::uint16_t> bFP16(b.size()), bBF16(b.size());
    constexpr std::array<std::uint16_t, 4> positiveHalfBits{0x3400u, 0x3800u, 0x3a00u, 0x3c00u};
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] = static_cast<float>(static_cast<int>((i * 11u + i / width) % 9u) - 4) / 16.0f;
    for (std::size_t i = 0; i < b.size(); ++i)
    {
        const auto magnitude = (i * 7u + i / k) % positiveHalfBits.size();
        const bool negative = (i + i / k) % 3u == 0;
        b[i] = static_cast<float>(magnitude + 1u) * (negative ? -0.25f : 0.25f);
        bFP16[i] = positiveHalfBits[magnitude] | (negative ? 0x8000u : 0u);
        bBF16[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(b[i]) >> 16u);
    }
    for (std::size_t i = 0; i < coefficients.size(); ++i)
        coefficients[i] = static_cast<float>(i + 1u) / 64.0f;
    upload(weightA, a);
    upload(weightF32, b);
    upload(post, gains);
    upload(comb, coefficients);

    for (const auto encoding : {Encoding::FP32, Encoding::FP16, Encoding::BF16})
    {
        SCOPED_TRACE(static_cast<int>(encoding));
        const void *weights = weightF32.data;
        if (encoding != Encoding::FP32)
            weights = upload(weight16, encoding == Encoding::FP16 ? bFP16 : bBF16);
        HIP_OK(hipStreamSynchronize(stream_));
        const backend::DecodeOutputBinding binding{
            .lowRank = {row, groups, rank, width, WeightFormat::FP32, weightA.data, input.data, low.data + 1},
            .outputWeights = backend::FloatingDecodeProjection{encoding, weights, n, k},
            .projection = projection.data + 1,
            .trunk = {row, hc, n, projection.data + 1, post.data, comb.data, trunk.data + 1, trunk.data + 1},
            .codes = {}, .scales = {}, .tables = {}};
        const auto program = backend::DecodeOutputProgram::prepare(device, binding, generation,
            llaminar2::NativeCoResidencyReservation::none());
        EXPECT_THROW(program.record(stream_, generation + 1), std::logic_error);
        CapturedGraph captured;
        HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
        program.record(stream_, generation);
        HIP_OK(hipStreamEndCapture(stream_, &captured.graph));
        std::size_t nodeCount = 0;
        HIP_OK(hipGraphGetNodes(captured.graph, nullptr, &nodeCount));
        ASSERT_EQ(nodeCount, 1u);
        hipGraphNode_t node{};
        HIP_OK(hipGraphGetNodes(captured.graph, &node, &nodeCount));
        hipKernelNodeParams params{};
        HIP_OK(hipGraphKernelNodeGetParams(node, &params));
        EXPECT_EQ(params.gridDim.x, program.blocks());
        // The fixture needs cross-CTA synchronization, not a trivial one-CTA join.
        EXPECT_GT(params.gridDim.x, 1u);
        EXPECT_LE(params.gridDim.x, static_cast<unsigned>(n));
        EXPECT_EQ(params.gridDim.y, 1u);
        EXPECT_EQ(params.gridDim.z, 1u);
        // HIP records cooperative submission in the native launch flags, not
        // in the separately mutable graph-node attribute. The production
        // entry checks grid.is_valid() on device before publishing any output;
        // completing this multi-CTA replay is the cooperative-mode evidence.
        HIP_OK(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0));

        // Replay a fixed trace, including an all-zero activation and a return
        // to the first input, on one graph without a recapture or buffer rebind.
        for (const unsigned snapshot : {1u, 0u, 3u, 1u})
        {
            SCOPED_TRACE(snapshot);
            std::vector<float> activation(input.count), initial(trunk.count, guard);
            for (std::size_t i = 0; i < activation.size(); ++i)
                activation[i] = snapshot ? static_cast<float>((i * 7u + i / width + snapshot) % 11u) / 16.0f : 0.0f;
            for (std::size_t i = 1; i + 1 < initial.size(); ++i)
                initial[i] = static_cast<float>(1u + (i * 19u + snapshot) % 29u) / 32.0f;
            std::vector<float> expectedLow(low.count, guard), expectedProjection(projection.count, guard);
            auto expectedTrunk = initial;
            cpu_->groupedProjection({row, groups, rank, width, WeightFormat::FP32, a.data(),
                activation.data(), expectedLow.data() + 1}, nullptr);
            for (int col = 0; col < n; ++col)
            {
                float sum = 0.0f;
                for (int j = 0; j < k; ++j)
                    sum = std::fma(expectedLow[j + 1], b[col * k + j], sum);
                expectedProjection[col + 1] = sum;
            }
            cpu_->hcWrite({row, hc, n, expectedProjection.data() + 1, gains.data(), coefficients.data(),
                initial.data() + 1, expectedTrunk.data() + 1}, nullptr);
            const std::vector<float> dirtyLow(low.count, guard), dirtyProjection(projection.count, guard);
            upload(input, activation);
            upload(trunk, initial);
            upload(low, dirtyLow);
            upload(projection, dirtyProjection);
            HIP_OK(hipGraphLaunch(captured.exec, stream_));
            const auto checkBytes = [](const auto &result, const auto &expected) {
                ASSERT_EQ(result.size(), expected.size());
                EXPECT_EQ(std::memcmp(result.data(), expected.data(), result.size() * sizeof(float)), 0);
            };
            checkBytes(download(low), expectedLow);
            checkBytes(download(projection), expectedProjection);
            checkBytes(download(trunk), expectedTrunk);
        }
    }
}

/** @test Match the CPU HC formula and reproduce the same native reductions byte-for-byte after capture. */
TEST_F(ROCmDeepSeekV4Kernels, HyperConnectionArithmeticReplay)
{
    const int rows = 4, hc = 3, hidden = 64;
    auto trunk = randomVector(static_cast<std::size_t>(rows) * hc * hidden, 41, 1.0f);
    auto mixes = randomVector(static_cast<std::size_t>(rows) * (2 + hc) * hc, 42, 1.0f);
    auto scale = randomVector(3, 43, 1.0f);
    auto base = randomVector(static_cast<std::size_t>(2 + hc) * hc, 44, 1.0f);
    auto gain = randomVector(hidden, 45, 1.0f);
    for (auto &x : gain) x += 1.0f;
    std::vector<float> cpuMixed(static_cast<std::size_t>(rows) * hidden);
    std::vector<float> cpuOut(rows * hidden), cpuPost(rows * hc), cpuComb(rows * hc * hc);
    {
        HCReadArgs a{{rows, nullptr}, hc, hidden, false, 1e-6f, 1e-6f, 12, trunk.data(), mixes.data(), scale.data(),
                     base.data(), gain.data(), 1e-6f, cpuMixed.data(), cpuOut.data(), cpuPost.data(), cpuComb.data()};
        cpu_->hcRead(a, nullptr);
    }
    DeviceBuffer<float> dTrunk(trunk.size()), dMixes(mixes.size()), dScale(scale.size()), dBase(base.size());
    DeviceBuffer<float> dGain(gain.size()), dMixed(cpuMixed.size()), dOut(cpuOut.size()), dPost(cpuPost.size());
    DeviceBuffer<float> dComb(cpuComb.size());
    const HCReadArgs read{{rows, nullptr}, hc, hidden, false, 1e-6f, 1e-6f, 12, upload(dTrunk, trunk),
        upload(dMixes, mixes), upload(dScale, scale), upload(dBase, base), upload(dGain, gain), 1e-6f,
        dMixed.data, dOut.data, dPost.data, dComb.data};

    auto block = randomVector(rows * hidden, 46, 1.0f);
    std::vector<float> cpuWrite(rows * hc * hidden);
    cpu_->hcWrite({{rows, nullptr}, hc, hidden, block.data(), cpuPost.data(), cpuComb.data(), trunk.data(),
                   cpuWrite.data()}, nullptr);
    DeviceBuffer<float> dBlock(block.size()), dWrite(cpuWrite.size());
    const HCWriteArgs write{{rows, nullptr}, hc, hidden, upload(dBlock, block), dPost.data, dComb.data,
        dTrunk.data, dWrite.data};

    auto input = randomVector(rows * hidden, 47, 1.0f);
    std::vector<float> cpuExpand(rows * hc * hidden);
    cpu_->hcExpand({{rows, nullptr}, hc, hidden, input.data(), cpuExpand.data()}, nullptr);
    DeviceBuffer<float> dInput(input.size()), dExpand(cpuExpand.size());
    const HCExpandArgs expand{{rows, nullptr}, hc, hidden, upload(dInput, input), dExpand.data};
    const auto publish = [&] {
        gpu_->hcRead(read, stream_);
        gpu_->hcWrite(write, stream_);
        gpu_->hcExpand(expand, stream_);
    };
    publish();
    // CPU RMS accumulates in binary64 with sqrt/divide; HIP uses a fixed
    // binary32 CTA tree and v_rsq_f32. Those different contracts do not have
    // identical rounding. Keep the existing cross-backend RMS error scale;
    // byte identity is required for the same native arithmetic below.
    const auto cpuParity = [](const auto &got, const auto &ref) {
        ASSERT_EQ(got.size(), ref.size());
        for (std::size_t i = 0; i < got.size(); ++i)
            EXPECT_NEAR(got[i], ref[i], 2e-5f * std::max(1.0f, std::fabs(ref[i]))) << "element " << i;
    };
    const auto fixedMixed = download(dMixed), fixedOut = download(dOut), fixedPost = download(dPost);
    const auto fixedComb = download(dComb), fixedWrite = download(dWrite), fixedExpand = download(dExpand);
    cpuParity(fixedMixed, cpuMixed);
    cpuParity(fixedOut, cpuOut);
    cpuParity(fixedPost, cpuPost);
    cpuParity(fixedComb, cpuComb);
    cpuParity(fixedWrite, cpuWrite);
    EXPECT_EQ(std::memcmp(fixedExpand.data(), cpuExpand.data(), cpuExpand.size() * sizeof(float)), 0);

    CapturedGraph captured;
    HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
    publish();
    HIP_OK(hipStreamEndCapture(stream_, &captured.graph));
    HIP_OK(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0));
    for (const float poison : {-7.0f, -11.0f})
    {
        const std::vector<float> hiddenInit(dOut.count, poison), postInit(dPost.count, poison);
        const std::vector<float> combInit(dComb.count, poison), trunkInit(dWrite.count, poison);
        upload(dMixed, hiddenInit);
        upload(dOut, hiddenInit);
        upload(dPost, postInit);
        upload(dComb, combInit);
        upload(dWrite, trunkInit);
        upload(dExpand, trunkInit);
        HIP_OK(hipGraphLaunch(captured.exec, stream_));
        const auto checkBytes = [&](const auto &buffer, const auto &ref) {
            const auto got = download(buffer);
            ASSERT_EQ(got.size(), ref.size());
            EXPECT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)), 0);
        };
        checkBytes(dMixed, fixedMixed);
        checkBytes(dOut, fixedOut);
        checkBytes(dPost, fixedPost);
        checkBytes(dComb, fixedComb);
        checkBytes(dWrite, fixedWrite);
        checkBytes(dExpand, fixedExpand);
    }
}

TEST_F(ROCmDeepSeekV4Kernels, RawStorePacksByteExactAndKeepsTheLastWindow)
{
    const int rows = 9, window = 4;
    const PackedKVEntryFormat format{512, 64};
    auto kv = randomVector(static_cast<std::size_t>(rows) * 512, 11, 3.0f);
    std::vector<std::int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = 17 + r;
    std::vector<std::uint8_t> cpuRing(static_cast<std::size_t>(window) * format.entryBytes(), 0xEE);
    RawStoreArgs a{{rows, nullptr}, format, window, pos.data(), kv.data(), cpuRing.data()};
    cpu_->rawStore(a, nullptr);
    DeviceBuffer<std::int32_t> dPos(rows);
    DeviceBuffer<float> dKV(kv.size());
    DeviceBuffer<std::uint8_t> dRing(cpuRing.size());
    upload(dRing, std::vector<std::uint8_t>(cpuRing.size(), 0xEE));
    a.positions = upload(dPos, pos);
    a.kv = upload(dKV, kv);
    a.ring = dRing.data;
    for (int replay = 0; replay < 2; ++replay) gpu_->rawStore(a, stream_);
    EXPECT_EQ(download(dRing), cpuRing);
}

TEST_F(ROCmDeepSeekV4Kernels, CompressorPoolIsChunkingInvariantOnDevice)
{
    const int d = 512, seq = 300;
    const RopePolicy rope = RopePolicy::make(64, 160000.0f, 65536, 16.0f, 32.0f, 1.0f);
    for (int ratio : {4, 128})
        for (auto stream : {CompressedStream::Attention, CompressedStream::Indexer})
        {
            if (ratio == 128 && stream == CompressedStream::Indexer) continue;
            const int dim = stream == CompressedStream::Indexer ? 128 : d;
            const CompressorGeometry g{ratio, dim, seq / ratio + 1, stream,
                                       stream == CompressedStream::Attention ? 64 : 0};
            const int width = g.projectionWidth();
            auto kv = randomVector(static_cast<std::size_t>(seq) * width, 21 + ratio);
            auto score = randomVector(kv.size(), 22 + ratio);
            auto ape = randomVector(static_cast<std::size_t>(ratio) * width, 23 + ratio, 0.5f);
            auto gain = randomVector(dim, 24 + ratio, 0.1f);
            for (auto &x : gain) x += 1.0f;
            DeviceBuffer<float> dKV(kv.size()), dScore(kv.size()), dApe(ape.size()), dGain(gain.size());
            DeviceBuffer<float> dStateKV(static_cast<std::size_t>(g.stateRows()) * width);
            DeviceBuffer<float> dStateScore(dStateKV.count);
            DeviceBuffer<std::uint8_t> dPool(static_cast<std::size_t>(g.poolRows) * g.entryBytes());
            DeviceBuffer<std::int32_t> dPos(seq);
            upload(dKV, kv);
            upload(dScore, score);
            upload(dApe, ape);
            upload(dGain, gain);
            const auto run = [&](int chunk, bool commit = false) {
                upload(dPool, std::vector<std::uint8_t>(dPool.count, 0));
                // The committed carry is compared below; never inherit it from an earlier run.
                upload(dStateKV, std::vector<float>(dStateKV.count, 0.0f));
                upload(dStateScore, std::vector<float>(dStateScore.count, 0.0f));
                for (int start = 0; start < seq; start += chunk)
                {
                    const int rows = std::min(chunk, seq - start);
                    std::vector<std::int32_t> pos(rows);
                    for (int r = 0; r < rows; ++r) pos[r] = start + r;
                    upload(dPos, pos);
                    const std::size_t at = static_cast<std::size_t>(start) * width;
                    const CompressorPoolArgs pool{{rows, nullptr}, g, dPos.data, dKV.data + at, dScore.data + at,
                        dApe.data, dStateKV.data, dStateScore.data, dGain.data, 1e-6f, rope, dPool.data};
                    if (commit)
                    {
                        gpu_->compressorCommitSingleRow(pool, dStateKV.data, dStateScore.data, stream_);
                        continue;
                    }
                    gpu_->compressorPool(pool, stream_);
                    gpu_->compressorStore({{rows, nullptr}, g, dPos.data, dKV.data + at, dScore.data + at, dApe.data,
                                           dStateKV.data, dStateScore.data}, stream_);
                }
                return download(dPool);
            };
            const auto whole = run(seq);
            for (int chunk : {1, 5, 7, 129}) EXPECT_EQ(run(chunk), whole) << "ratio " << ratio << " chunk " << chunk;
            // Decode commits pool and carry in one launch; both must equal the separate prefill writers.
            (void)run(1);
            const auto carryKV = download(dStateKV), carryScore = download(dStateScore);
            EXPECT_EQ(run(1, true), whole) << "ratio " << ratio << " single-row commit";
            EXPECT_EQ(download(dStateKV), carryKV) << "ratio " << ratio;
            EXPECT_EQ(download(dStateScore), carryScore) << "ratio " << ratio;
        }
}

/** @test Replay recorded CPU scores and stable shortlist through the native packed integer tile. */
TEST_F(ROCmDeepSeekV4Kernels, IndexerScoresAndStableShortlistReplay)
{
    const int heads = 64, dim = 128, topK = 16, rows = 37, poolRows = 300;
    const PackedIndexerKeyFormat format{dim};
    auto query = randomVector(static_cast<std::size_t>(rows) * heads * dim, 31);
    for (int t = 0; t < rows * heads; ++t) qat::apply(ActivationQuant::HadamardFP4, &query[t * dim], dim, 0);
    auto weights = randomVector(static_cast<std::size_t>(rows) * heads, 32);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
    for (int b = 0; b < poolRows; ++b)
    {
        auto key = randomVector(dim, 1000 + (b % 5 == 4 ? b - 1 : b));
        qat::hadamard(key.data(), dim);
        qat::packIndexerKey(format, key.data(), &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    }
    std::vector<std::int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = 1100 + r;
    const float weightScale = 1.0f / std::sqrt(static_cast<float>(dim * heads));
    std::vector<std::int32_t> cpuSelected(static_cast<std::size_t>(rows) * topK);
    std::vector<float> cpuScores(static_cast<std::size_t>(rows) * poolRows, NAN);
    IndexerTopKArgs a{{rows, nullptr}, heads, format, 4, topK, poolRows, rows, pos.data(), query.data(),
                      weights.data(), weightScale, pool.data(), cpuScores.data(), cpuSelected.data()};
    cpu_->indexerTopK(a, nullptr);

    DeviceBuffer<std::int32_t> dPos(rows), dSelected(cpuSelected.size());
    DeviceBuffer<float> dQuery(query.size()), dWeights(weights.size());
    DeviceBuffer<std::uint8_t> dPool(pool.size());
    a.positions = upload(dPos, pos);
    a.query = upload(dQuery, query);
    a.weights = upload(dWeights, weights);
    a.pool = upload(dPool, pool);
    a.selected = dSelected.data;
    for (int scoreRows : {rows, 1, 3, 16})
    {
        DeviceBuffer<float> dScores(static_cast<std::size_t>(scoreRows) * poolRows);
        a.scoreRows = scoreRows;
        a.scores = dScores.data;
        HIP_OK(hipStreamSynchronize(stream_));
        CapturedGraph captured;
        HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
        gpu_->indexerTopK(a, stream_);
        HIP_OK(hipStreamEndCapture(stream_, &captured.graph));
        HIP_OK(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0));
        for (const std::int32_t poison : {-7, -9})
        {
            const std::vector<std::int32_t> initial(cpuSelected.size(), poison);
            upload(dSelected, initial);
            HIP_OK(hipGraphLaunch(captured.exec, stream_));
            EXPECT_EQ(download(dSelected), cpuSelected) << "scoreRows " << scoreRows;
        }
        if (scoreRows == rows)
        {
            const auto gpuScores = download(dScores);
            for (int r = 0; r < rows; ++r)
                for (int b = 0; b < (pos[r] + 1) / 4; ++b)
                {
                    const std::size_t at = static_cast<std::size_t>(r) * poolRows + b;
                    ASSERT_EQ(qat::bitsOf(gpuScores[at]), qat::bitsOf(cpuScores[at])) << "row " << r << " block " << b;
                }
        }
    }
}

TEST_F(ROCmDeepSeekV4Kernels, GroupedProjectionTilesKeepSingleRowArithmetic)
{
    const int groups = 3, rank = 8, rows = 5;
    DeviceBuffer<std::int32_t> dLive(1);
    for (const auto format : {WeightFormat::Q8_0, WeightFormat::BF16, WeightFormat::FP32})
    {
        const int width = format == WeightFormat::Q8_0 ? 544 : 300;
        const int outputs = groups * rank;
        // Each row owns an independent activation stripe for every group.
        std::vector<float> x(static_cast<std::size_t>(rows) * groups * width);
        std::mt19937 rng(static_cast<unsigned>(outputs + width));
        // Small dyadic values keep CPU and per-lane GPU partials exactly
        // representable so both reduction orders have the same byte oracle.
        for (auto &v : x) v = static_cast<float>(static_cast<int>(rng() % 31u) - 15) / 16.0f;
        if (format == WeightFormat::Q8_0)
        {
            // Block bytes: fp16 scale d + 32 int8 quantized values, 34 per block.
            std::vector<std::uint8_t> raw(static_cast<std::size_t>(outputs) * (width / 32) * math::kQ8BlockBytes);
            std::size_t at = 0;
            for (int o = 0; o < outputs; ++o)
                for (int b = 0; b < width / 32; ++b)
                {
                    const std::uint16_t d = 0x3C00u; // d = 1.0
                    std::memcpy(&raw[at], &d, 2);
                    at += 2;
                    for (int i = 0; i < 32; ++i) raw[at++] = static_cast<std::uint8_t>((o * 31 + b * 3 + i) & 0xFF);
                }
            std::vector<float> cpuOut(rows * outputs);
            cpu_->groupedProjection({{rows, nullptr}, groups, rank, width, format,
                                     reinterpret_cast<const float *>(raw.data()), x.data(), cpuOut.data()}, nullptr);
            DeviceBuffer<std::uint8_t> dW(raw.size());
            DeviceBuffer<float> dX(x.size()), dOut(rows * outputs);
            upload(dW, raw);
            const std::int32_t live = 3;
            const std::vector<std::int32_t> liveTrace{live};
            const std::vector<float> poison(rows * outputs, -3.0f);
            upload(dLive, liveTrace);
            upload(dOut, poison);
            gpu_->groupedProjection({{rows, dLive.data}, groups, rank, width, format, dW.data, upload(dX, x),
                                     dOut.data}, stream_);
            HIP_OK(hipStreamSynchronize(stream_));
            const auto got = download(dOut);
            for (int r = 0; r < rows; ++r)
                for (int o = 0; o < outputs; ++o)
                {
                    const float gotv = got[static_cast<std::size_t>(r) * outputs + o];
                    if (r >= live)
                        ASSERT_EQ(qat::bitsOf(gotv), qat::bitsOf(-3.0f)) << "row " << r << " beyond live written";
                    else
                        ASSERT_EQ(qat::bitsOf(gotv), qat::bitsOf(cpuOut[static_cast<std::size_t>(r) * outputs + o]))
                            << "q8 row " << r << " output " << o;
                }
            continue;
        }
        if (format == WeightFormat::BF16)
        {
            std::vector<std::uint16_t> raw(outputs * width);
            for (std::size_t i = 0; i < raw.size(); ++i)
                raw[i] = static_cast<std::uint16_t>((i % 3 == 0) ? 0x3C00 : (0x3C01 + (i % 5)));
            std::vector<float> cpuOut(rows * outputs);
            cpu_->groupedProjection({{rows, nullptr}, groups, rank, width, format,
                                     reinterpret_cast<const float *>(raw.data()), x.data(), cpuOut.data()}, nullptr);
            DeviceBuffer<std::uint16_t> dW(raw.size());
            DeviceBuffer<float> dX(x.size()), dOut(rows * outputs);
            upload(dW, raw);
            gpu_->groupedProjection({{rows, nullptr}, groups, rank, width, format, dW.data, upload(dX, x), dOut.data},
                                    stream_);
            HIP_OK(hipStreamSynchronize(stream_));
            const auto got = download(dOut);
            for (std::size_t i = 0; i < got.size(); ++i)
                ASSERT_EQ(qat::bitsOf(got[i]), qat::bitsOf(cpuOut[i])) << "bf16 at " << i;
            continue;
        }
        std::vector<float> raw(outputs * width);
        for (auto &v : raw) v = static_cast<float>(static_cast<int>(rng() % 63u) - 31) / 16.0f;
        std::vector<float> cpuOut(rows * outputs);
        cpu_->groupedProjection({{rows, nullptr}, groups, rank, width, format, raw.data(), x.data(), cpuOut.data()},
                                nullptr);
        DeviceBuffer<float> dW(raw.size());
        DeviceBuffer<float> dX(x.size()), dOut(rows * outputs);
        upload(dW, raw);
        gpu_->groupedProjection({{rows, nullptr}, groups, rank, width, format, dW.data, upload(dX, x), dOut.data},
                                stream_);
        HIP_OK(hipStreamSynchronize(stream_));
        const auto got = download(dOut);
        for (std::size_t i = 0; i < got.size(); ++i)
            ASSERT_EQ(qat::bitsOf(got[i]), qat::bitsOf(cpuOut[i])) << "fp32 at " << i;
    }
}

/** @test Replay valid packed KV and shortlist inputs through both native sparse attention command sequences. */
TEST_F(ROCmDeepSeekV4Kernels, SparseAttentionMonolithicAndChunkedReplay)
{
    constexpr int heads = 17, hd = 128, rows = 2, window = 64, ratio = 4, topK = 8;
    constexpr PackedKVEntryFormat format{hd, 64};
    static_assert(format.valid());
    const auto rope = RopePolicy::make(format.ropeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const auto query = randomVector(rows * heads * hd, 61, 1.0f);
    auto chunkKV = randomVector(rows * hd, 62, 1.0f);
    // New keys arrive from the same producer QAT as in the graph. The
    // attention launch deliberately traps arbitrary non-BF16-exact FP32 keys.
    for (int r = 0; r < rows; ++r)
        qat::apply(ActivationQuant::FP8NopeBF16Rope, chunkKV.data() + r * hd, hd, format.ropeDim);
    const std::vector<std::int32_t> pos{159, 160};
    const std::vector<std::int32_t> selected{0, 3, 7, 13, 19, 29, 39, -1, 2, 4, 9, 16, 20, 31, 38, -1};
    const std::vector<float> sinks(heads, -2.0f);
    constexpr auto entryBytes = static_cast<std::size_t>(format.entryBytes());
    constexpr int poolRows = 40;
    std::vector<std::uint8_t> ring(window * entryBytes), pool(poolRows * entryBytes);
    for (int b = 0; b < window; ++b)
    {
        auto kv = randomVector(hd, 1000 + b);
        qat::packKVEntry(format, kv.data(), &ring[b * entryBytes]);
    }
    for (int b = 0; b < poolRows; ++b)
    {
        auto kv = randomVector(hd, 2000 + b);
        qat::packKVEntry(format, kv.data(), &pool[b * entryBytes]);
    }

    constexpr int headTile = kDeepSeekV4SparseAttentionHeadTile;
    constexpr int groups = (heads + headTile - 1) / headTile;
    constexpr int chunks = kDeepSeekV4SparseAttentionChunks;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> ref(query.size());
    DeviceBuffer<float> dQ(query.size()), dKV(chunkKV.size()), dS(sinks.size()), dOut(query.size());
    DeviceBuffer<std::uint8_t> dR(ring.size()), dP(pool.size());
    DeviceBuffer<std::int32_t> dPos(pos.size()), dSel(selected.size());
    DeviceBuffer<float> dPartial(static_cast<std::size_t>(rows) * groups * chunks * headTile * (2 + hd));
    const SparseAttentionArgs baseline{{rows, nullptr}, heads, format, window, ratio, topK,
        CompressedAccess::Selected, scale, rope, upload(dPos, pos), upload(dQ, query), upload(dKV, chunkKV),
        upload(dR, ring), upload(dP, pool), upload(dSel, selected), upload(dS, sinks), dOut.data, nullptr, 1};
    HIP_OK(hipStreamSynchronize(stream_));
    for (const auto access : {CompressedAccess::Selected, CompressedAccess::All})
    {
        cpu_->sparseAttention({{rows, nullptr}, heads, format, window, ratio, topK, access, scale, rope,
            pos.data(), query.data(), chunkKV.data(), ring.data(), pool.data(), selected.data(), sinks.data(),
            ref.data(), nullptr, 1}, nullptr);
        for (const int split : {1, chunks})
        {
            auto args = baseline;
            args.access = access;
            args.keyChunks = split;
            args.partial = split == 1 ? nullptr : dPartial.data;
            CapturedGraph captured;
            HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
            gpu_->sparseAttention(args, stream_);
            HIP_OK(hipStreamEndCapture(stream_, &captured.graph));
            HIP_OK(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0));
            for (const float initial : {-7.0f, -11.0f})
            {
                const std::vector<float> embeddings(query.size(), initial);
                upload(dOut, embeddings);
                HIP_OK(hipGraphLaunch(captured.exec, stream_));
                const auto got = download(dOut);
                for (std::size_t i = 0; i < got.size(); ++i)
                    ASSERT_NEAR(got[i], ref[i], 5e-3f * std::max(1.0f, std::fabs(ref[i])))
                        << "access " << static_cast<int>(access) << " splits " << split << " element " << i;
            }
        }
    }
}

/** @test Replay expansion from the image bank; text and unmapped sentinel rows keep the vocabulary embedding. */
TEST_F(ROCmDeepSeekV4Kernels, HCExpandReadsMappedImageRowsReplay)
{
    constexpr int rows = 5, hc = 4, width = 32, bankRows = 3, mapRows = 8;
    constexpr ImageSentinelIds ids{100, 5};
    const std::vector<std::int32_t> tokens{100, 101, 102, 104, 105};
    const std::vector<std::int32_t> pos{2, 3, 4, 5, 6};
    const std::vector<std::int32_t> map{0, 0, 0, 1, 3, 2, 1, 0};
    std::vector<float> bank(bankRows * width);
    for (std::size_t i = 0; i < bank.size(); ++i) bank[i] = static_cast<float>(i + 1) / 16.0f;

    DeviceBuffer<std::int32_t> dTokens(rows), dPos(rows), dMap(mapRows);
    DeviceBuffer<float> dBank(bank.size()), dIn(rows * width), dOut(rows * hc * width);
    const HCExpandArgs gpuArgs{{rows, nullptr}, hc, width, dIn.data, dOut.data,
        {bankRows, mapRows, ids, upload(dTokens, tokens), upload(dPos, pos), upload(dBank, bank), upload(dMap, map)}};
    HIP_OK(hipStreamSynchronize(stream_));
    CapturedGraph captured;
    HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
    gpu_->hcExpand(gpuArgs, stream_);
    HIP_OK(hipStreamEndCapture(stream_, &captured.graph));
    HIP_OK(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0));

    // Bank row + 1 per token row; 0 keeps the vocabulary embedding. Row 0 has
    // no mapping and row 4 is text even though its position has a mapping.
    constexpr int mapped[rows]{0, 1, 3, 2, 0};
    for (const float initial : {-7.0f, -11.0f})
    {
        std::vector<float> embeddings(rows * width);
        for (std::size_t i = 0; i < embeddings.size(); ++i) embeddings[i] = initial - static_cast<float>(i);
        std::vector<float> expected(rows * hc * width);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < hc; ++j)
                std::copy_n(mapped[r] ? &bank[(mapped[r] - 1) * width] : &embeddings[r * width], width,
                            &expected[(r * hc + j) * width]);
        std::vector<float> cpuOut(expected.size());
        cpu_->hcExpand({{rows, nullptr}, hc, width, embeddings.data(), cpuOut.data(),
                        {bankRows, mapRows, ids, tokens.data(), pos.data(), bank.data(), map.data()}}, nullptr);
        ASSERT_EQ(cpuOut, expected);
        upload(dIn, embeddings);
        HIP_OK(hipGraphLaunch(captured.exec, stream_));
        EXPECT_EQ(download(dOut), expected);
        EXPECT_EQ(download(dIn), embeddings) << "expansion must not rewrite the vocabulary embedding";
    }
}

/** @test Replay scored and hash routing through the shared softmax/top-k publisher against the CPU route oracle. */
TEST_F(ROCmDeepSeekV4Kernels, ScoredRouterMatchesCPUSelectionReplay)
{
    constexpr int rows = 9, live = 7, experts = 256, topK = 6, vocab = 11;
    constexpr float scale = 1.5f;
    auto logits = randomVector(static_cast<std::size_t>(rows) * experts, 71, 4.0f);
    // Exact ties select the lower expert ID; large logits take the linear softplus branch.
    logits[3] = logits[200] = 30.0f;
    auto bias = randomVector(experts, 72, 0.05f);
    bias[3] = bias[200] = 0.0f;
    std::vector<std::int32_t> table(vocab * topK), tokens(rows);
    for (int v = 0; v < vocab; ++v)
        for (int k = 0; k < topK; ++k) table[v * topK + k] = (37 * v + 41 * k + 5) % experts;
    for (int r = 0; r < rows; ++r) tokens[r] = (3 * r + 2) % vocab;

    DeviceBuffer<float> dLogits(logits.size()), dBias(experts), dIds(rows * topK), dWeights(rows * topK);
    DeviceBuffer<std::int32_t> dTable(table.size()), dTokens(rows), dLive(1);
    upload(dBias, bias); upload(dTable, table); upload(dTokens, tokens); upload(dLive, {live});
    for (const bool hashed : {false, true})
    {
        std::vector<std::int32_t> ids(rows * topK);
        std::vector<float> weights(ids.size());
        cpu_->route({{rows, nullptr}, experts, topK, scale, logits.data(), hashed ? nullptr : bias.data(),
            hashed ? table.data() : nullptr, hashed ? vocab : 0, hashed ? tokens.data() : nullptr,
            ids.data(), weights.data()}, nullptr);
        const llaminar2::MoERouterScoredRouting scored{.enabled = true, .bias = hashed ? nullptr : dBias.data,
            .hash_table = hashed ? dTable.data : nullptr, .hash_vocab = hashed ? vocab : 0,
            .token_ids = hashed ? dTokens.data : nullptr, .route_scale = scale};
        HIP_OK(hipStreamSynchronize(stream_));
        CapturedGraph captured;
        HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
        ASSERT_TRUE(llaminar2::rocm::transformScoredRouterLogits(dLogits.data, rows, experts, topK, scored,
            dLive.data, nullptr, stream_));
        ASSERT_TRUE(hipMoE_softmax_topk_decode_equivalent_rows(dLogits.data, dIds.data, dWeights.data, rows, experts,
            topK, true, 0, stream_, dLive.data));
        ASSERT_TRUE(llaminar2::rocm::scaleScoredRouteWeights(dWeights.data, rows, topK, scale, dLive.data, stream_));
        HIP_OK(hipStreamEndCapture(stream_, &captured.graph));
        HIP_OK(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0));
        // The transform alone rewrites live rows only.
        upload(dLogits, logits);
        ASSERT_TRUE(llaminar2::rocm::transformScoredRouterLogits(dLogits.data, rows, experts, topK, scored,
            dLive.data, nullptr, stream_));
        const auto transformed = download(dLogits);
        EXPECT_TRUE(std::equal(logits.begin() + live * experts, logits.end(), transformed.begin() + live * experts));
        for (int r = 0; r < live; ++r)
            EXPECT_EQ(topK, std::count_if(&transformed[r * experts], &transformed[r * experts] + experts,
                                          [](float x) { return x > -1.0e29f; }));
        std::vector<float> first;
        for (int replay = 0; replay < 2; ++replay)
        {
            upload(dLogits, logits);
            HIP_OK(hipGraphLaunch(captured.exec, stream_));
            const auto gotIds = download(dIds), gotWeights = download(dWeights);
            for (int r = 0; r < live; ++r)
            {
                // The publisher orders by weight, the hash oracle by table slot: compare the routed set.
                std::vector<std::pair<int, float>> want, got;
                float sum = 0.0f;
                for (int k = 0; k < topK; ++k)
                {
                    want.emplace_back(ids[r * topK + k], weights[r * topK + k]);
                    got.emplace_back(static_cast<int>(gotIds[r * topK + k]), gotWeights[r * topK + k]);
                    sum += gotWeights[r * topK + k];
                }
                std::ranges::sort(want); std::ranges::sort(got);
                for (int k = 0; k < topK; ++k)
                {
                    ASSERT_EQ(got[k].first, want[k].first) << "hashed " << hashed << " row " << r;
                    EXPECT_NEAR(got[k].second, want[k].second, 2e-6f) << "hashed " << hashed << " row " << r;
                }
                EXPECT_NEAR(sum, scale, 1e-5f);
            }
            // The shared publisher clears rows beyond the device live count.
            const auto after = download(dLogits);
            EXPECT_TRUE(std::all_of(after.begin() + live * experts, after.end(), [](float x) { return x == 0.0f; }));
            if (replay == 0) first = gotWeights;
            else
                EXPECT_EQ(0, std::memcmp(first.data(), gotWeights.data(), live * topK * sizeof(float)));
        }
    }
}

TEST_F(ROCmDeepSeekV4Kernels, ZeroBankClearsWords)
{
    const std::vector<std::int32_t> words(256, 0x7F7F7F7F);
    DeviceBuffer<std::int32_t> dWords(words.size());
    gpu_->zeroBank(upload(dWords, words), words.size() * sizeof(std::int32_t), stream_);
    EXPECT_EQ(download(dWords), std::vector<std::int32_t>(words.size(), 0));
}

/** @test Replay exact minimum-scale E2M1 results across the FP32 normal/subnormal boundary. */
TEST_F(ROCmDeepSeekV4Kernels, QATPreservesSubnormalFP4Replay)
{
    constexpr int rows = 1, heads = 1, dim = 64;
    const auto rope = RopePolicy::make(dim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const std::vector<std::int32_t> pos{0};
    DeviceBuffer<float> dData(dim);
    DeviceBuffer<std::int32_t> dPos(pos.size());
    const HeadNormRopeArgs args{{rows, nullptr}, heads, dim, false, 1e-6f, nullptr, rope, false,
        ActivationQuant::HadamardFP4, upload(dPos, pos), dData.data};
    HIP_OK(hipStreamSynchronize(stream_));
    CapturedGraph captured;
    HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
    gpu_->headNormRope(args, stream_);
    HIP_OK(hipStreamEndCapture(stream_, &captured.graph));
    HIP_OK(hipGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0));
    for (const float sign : {1.0f, -1.0f})
    {
        std::vector<float> data(dim, 0.0f);
        // The impulse produces 64 equal values after a normalized Hadamard.
        // E2M1 0.5 at the minimum scale 2^-126 is the FP32 subnormal 2^-127.
        data[0] = sign * 0x1p-124f;
        const std::uint32_t expected = sign > 0 ? 0x00400000u : 0x80400000u;
        auto cpu = data;
        auto cpuArgs = args;
        cpuArgs.positions = pos.data();
        cpuArgs.data = cpu.data();
        cpu_->headNormRope(cpuArgs, nullptr);
        upload(dData, data);
        HIP_OK(hipGraphLaunch(captured.exec, stream_));
        const auto got = download(dData);
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            ASSERT_EQ(qat::bitsOf(cpu[i]), expected) << "CPU trace at " << i;
            ASSERT_EQ(qat::bitsOf(got[i]), expected) << "HIP replay at " << i;
        }
    }
}
} // namespace
