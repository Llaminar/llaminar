/**
 * @file Test__ROCmDeepSeekV4ResidentLayer.cpp
 * @brief Replay tests of the resident ROCm layer programs.
 *
 * Every program is checked twice on the same recorded inputs:
 *  - a counted bucket with fewer live rows than capacity must publish exactly
 *    the bytes of the same rows run one at a time, including carried state;
 *  - the published values must agree with an independent scalar host model.
 * Launches are captured once and replayed, as in production.
 */
#include "backends/BackendManager.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4ROCmLowering.h"
#include "execution/local_execution/graph/IGraphBuilder.h"
#include "kernels/KernelFactory.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/rocm/deepseek4/ROCmDeepSeekV4NativeAttention.h"
#include "kernels/rocm/deepseek4/ROCmDeepSeekV4ResidentIngress.h"
#include "kernels/rocm/deepseek4/ROCmDeepSeekV4ResidentPost.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"
#include "tensors/MXFP4Format.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace
{
using namespace llaminar2::deepseek4;
using namespace llaminar2;
namespace native = llaminar2::deepseek4::rocm;
using native::DenseEncoding;
using native::DenseMatrix;
using Runtime = llaminar2::rocm::native_runtime_abi::DeviceMoELayerRuntimeView;
using Team = llaminar2::rocm::ResidentTeamState;

void hipOk(hipError_t status)
{
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

/** @brief Device storage with host transfers on the test's exact stream. */
template<class T> class Device
{
public:
    Device(std::size_t count, hipStream_t stream) : count_(count), stream_(stream)
    {
        hipOk(hipMalloc(reinterpret_cast<void **>(&data_), count * sizeof(T)));
        hipOk(hipMemsetAsync(data_, 0, count * sizeof(T), stream));
    }
    Device(const std::vector<T> &host, hipStream_t stream) : Device(host.size(), stream) { set(host); }
    ~Device() { static_cast<void>(hipFree(data_)); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    void set(const std::vector<T> &host)
    {
        hipOk(hipMemcpyAsync(data_, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice, stream_));
        hipOk(hipStreamSynchronize(stream_));
    }
    [[nodiscard]] std::vector<T> get(std::size_t count = 0) const
    {
        std::vector<T> host(count ? count : count_);
        hipOk(hipMemcpyAsync(host.data(), data_, host.size() * sizeof(T), hipMemcpyDeviceToHost, stream_));
        hipOk(hipStreamSynchronize(stream_));
        return host;
    }
    operator T *() const { return data_; }
    T *data() const { return data_; }
    std::size_t size() const { return count_; }
private:
    T *data_ = nullptr;
    std::size_t count_;
    hipStream_t stream_;
};

/** @brief One captured launch sequence. */
class Captured
{
public:
    Captured(hipStream_t stream, const std::function<void()> &record) : stream_(stream)
    {
        hipOk(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        record();
        hipOk(hipStreamEndCapture(stream, &graph_));
        hipOk(hipGraphGetNodes(graph_, nullptr, &nodes_));
        hipOk(hipGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0));
    }
    ~Captured()
    {
        static_cast<void>(hipGraphExecDestroy(exec_));
        static_cast<void>(hipGraphDestroy(graph_));
    }
    void replay() const
    {
        hipOk(hipGraphLaunch(exec_, stream_));
        hipOk(hipStreamSynchronize(stream_));
    }
    [[nodiscard]] std::size_t nodes() const { return nodes_; }
private:
    hipStream_t stream_;
    hipGraph_t graph_{};
    hipGraphExec_t exec_{};
    std::size_t nodes_ = 0;
};

class ROCmDeepSeekV4ResidentFixture : public ::testing::Test
{
protected:
    static constexpr int kCapacity = 40, kLive = 23, kHC = 4, kHidden = 256;
    static constexpr std::uint64_t kGeneration = 11;

    void SetUp() override
    {
        int devices = 0;
        hipOk(hipGetDeviceCount(&devices));
        if (devices <= 0) GTEST_SKIP() << "needs a ROCm device";
        device_ = DeviceId::rocm(0);
        ASSERT_NE(getBackendFor(device_), nullptr);
        hipOk(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
        cpu_ = createCPUDeepSeekV4Kernels();
        team_ = std::make_unique<Device<Team>>(1, stream_);
        live_ = std::make_unique<Device<std::int32_t>>(std::vector<std::int32_t>{kLive}, stream_);
        llaminar2::rocm::resetResidentTeam(*team_, stream_);
    }
    void TearDown() override
    {
        owned_.clear();
        team_.reset();
        live_.reset();
        if (stream_) static_cast<void>(hipStreamDestroy(stream_));
    }

    std::vector<float> noise(std::size_t n, float scale)
    {
        std::normal_distribution<float> d(0.0f, scale);
        std::vector<float> v(n);
        for (auto &x : v) x = d(rng_);
        return v;
    }
    /** @brief Host FP32 weights already rounded to @p e, uploaded in that encoding. */
    DenseMatrix matrix(std::vector<float> &host, int columns, int reduction, DenseEncoding e)
    {
        host = noise(std::size_t(columns) * reduction, 1.0f / std::sqrt(float(reduction)));
        if (e == DenseEncoding::FP32)
        {
            auto d = std::make_shared<Device<float>>(host, stream_);
            owned_.push_back(d);
            return {d->data(), columns, reduction, e};
        }
        std::vector<std::uint16_t> packed(host.size());
        for (std::size_t i = 0; i < host.size(); ++i)
        {
            packed[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(host[i]) >> 16);
            host[i] = std::bit_cast<float>(std::uint32_t(packed[i]) << 16);
        }
        auto d = std::make_shared<Device<std::uint16_t>>(packed, stream_);
        owned_.push_back(d);
        return {d->data(), columns, reduction, e};
    }
    static std::vector<float> multiply(const std::vector<float> &w, const std::vector<float> &x, int rows, int columns, int reduction,
        std::size_t offset = 0, std::size_t pitch = 0)
    {
        std::vector<float> y(std::size_t(rows) * columns);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < columns; ++c)
            {
                double s = 0;
                for (int k = 0; k < reduction; ++k)
                    s += double(w[std::size_t(c) * reduction + k]) * x[offset + r * (pitch ? pitch : reduction) + k];
                y[std::size_t(r) * columns + c] = float(s);
            }
        return y;
    }
    static void expectNear(const std::vector<float> &got, const std::vector<float> &want, float tolerance, const char *what)
    {
        ASSERT_GE(got.size(), want.size()) << what;
        double worst = 0;
        std::size_t at = 0;
        for (std::size_t i = 0; i < want.size(); ++i)
            if (const double e = std::fabs(double(got[i]) - want[i]); !(e <= worst)) worst = e, at = i;
        EXPECT_LE(worst, tolerance) << what << " differs most at " << at << ": " << got[at] << " vs " << want[at];
    }
    template<class T> static void expectBytes(const std::vector<T> &a, const std::vector<T> &b, const char *what)
    {
        ASSERT_EQ(a.size(), b.size()) << what;
        EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(T)), 0) << what;
    }

    DeviceId device_ = DeviceId::cpu();
    hipStream_t stream_ = nullptr;
    std::unique_ptr<IDeepSeekV4Kernels> cpu_;
    std::unique_ptr<Device<Team>> team_;
    std::unique_ptr<Device<std::int32_t>> live_;
    std::vector<std::shared_ptr<void>> owned_;
    std::mt19937 rng_{20261223u};
};

class ROCmDeepSeekV4ResidentLayer : public ROCmDeepSeekV4ResidentFixture, public ::testing::WithParamInterface<DenseEncoding> {};
class ROCmDeepSeekV4ResidentAttention : public ROCmDeepSeekV4ResidentFixture
{
protected:
    template<int Start, int PoolRows, int IndexHeads> void check();
};

/** @test Layer start with both compact streams: a counted chunk equals its rows decoded one by one. */
TEST_P(ROCmDeepSeekV4ResidentLayer, IngressChunkEqualsSingleRowsAndHostModel)
{
    constexpr int heads = 3, headDim = 128, rank = 128, ropeDim = 64, idxHeads = 2, idxDim = 64, poolRows = 64, first = 6;
    constexpr int mixWidth = (2 + kHC) * kHC, flat = kHC * kHidden;
    const auto e = GetParam();
    const RopePolicy rope{.ropeDim = ropeDim};
    const CompressorGeometry attention{4, headDim, poolRows, CompressedStream::Attention, ropeDim};
    const CompressorGeometry index{4, idxDim, poolRows, CompressedStream::Indexer, 0};
    std::vector<float> wMix, wQA, wQB, wKV, wCK, wCS, wIK, wIS, wIW, wIQ;
    const auto mMix = matrix(wMix, mixWidth, flat, DenseEncoding::FP32);
    const auto mQA = matrix(wQA, rank, kHidden, e), mQB = matrix(wQB, heads * headDim, rank, e), mKV = matrix(wKV, headDim, kHidden, e);
    const auto mCK = matrix(wCK, 2 * headDim, kHidden, e), mCS = matrix(wCS, 2 * headDim, kHidden, e);
    const auto mIK = matrix(wIK, 2 * idxDim, kHidden, e), mIS = matrix(wIS, 2 * idxDim, kHidden, e);
    const auto mIW = matrix(wIW, idxHeads, kHidden, e), mIQ = matrix(wIQ, idxHeads * idxDim, rank, e);
    const auto hTrunk = noise(std::size_t(kCapacity) * flat, 1.0f);
    const std::vector<float> hScale{0.7f, 0.4f, 0.9f}, hBase = noise(mixWidth, 0.5f), hGain(kHidden, 1.25f), hRankGain(rank, 0.75f), hHeadGain(headDim, 1.5f);
    const auto hApe = noise(4 * 2 * headDim, 0.1f), hIdxApe = noise(4 * 2 * idxDim, 0.1f);
    const auto hCarry = noise(std::size_t(attention.stateRows()) * attention.projectionWidth(), 1.0f);
    const auto hIdxCarry = noise(std::size_t(index.stateRows()) * index.projectionWidth(), 1.0f);
    std::vector<std::int32_t> hPositions(kCapacity);
    std::iota(hPositions.begin(), hPositions.end(), first);
    Device<float> scale(hScale, stream_), base(hBase, stream_), gain(hGain, stream_), rankGain(hRankGain, stream_), headGain(hHeadGain, stream_), indexGain(std::vector<float>(idxDim, 0.5f), stream_),
        ape(hApe, stream_), idxApe(hIdxApe, stream_);

    /** One complete set of mutable operands for a given row capacity. */
    struct Bank
    {
        Device<float> trunk, mixes, normalized, post, comb, qa, q, kv, ck, cs, ik, is, iw, iq, carryKV, carryScore, idxKV, idxScore;
        Device<std::uint8_t> pool, idxPool;
        Device<std::int32_t> positions;
        Bank(int rows, hipStream_t s, const CompressorGeometry &a, const CompressorGeometry &i, const std::vector<float> &carry, const std::vector<float> &idxCarry)
            : trunk(std::size_t(rows) * flat, s), mixes(rows * mixWidth, s), normalized(rows * kHidden, s), post(rows * kHC, s), comb(rows * kHC * kHC, s),
              qa(rows * rank, s), q(rows * heads * headDim, s), kv(rows * headDim, s), ck(rows * 2 * headDim, s), cs(rows * 2 * headDim, s),
              ik(rows * 2 * idxDim, s), is(rows * 2 * idxDim, s), iw(rows * idxHeads, s), iq(rows * idxHeads * idxDim, s),
              carryKV(carry, s), carryScore(carry, s), idxKV(idxCarry, s), idxScore(idxCarry, s),
              pool(std::size_t(poolRows) * a.entryBytes(), s), idxPool(std::size_t(poolRows) * i.entryBytes(), s), positions(rows, s) {}
    };
    enum Roles { Window, Compressed, Indexed };
    const auto bind = [&](Bank &b, RowExtent rows, Roles roles = Indexed) {
        const auto finish = [&](Device<float> &data, int h, int d, bool norm, const float *g, RopePolicy r, ActivationQuant quant) {
            return HeadNormRopeArgs{rows, h, d, norm, 1e-6f, g, r, false, quant, b.positions, data};
        };
        const auto compressor = [&](const DenseMatrix &kv, const DenseMatrix &score, Device<float> &kvOut, Device<float> &scoreOut,
                                    const CompressorGeometry &g, const float *bias, Device<float> &stateKV, Device<float> &stateScore, Device<std::uint8_t> &pool) {
            return native::IngressCompressor{{kv, kvOut}, {score, scoreOut}, {rows, g, b.positions, kvOut, scoreOut, bias, stateKV, stateScore, g.stream == CompressedStream::Attention ? headGain : indexGain, 1e-6f, rope, pool},
                stateKV, stateScore};
        };
        native::ResidentIngressBinding out{.rows = rows, .mixes = {mMix, b.mixes},
            .read = {.extent = rows, .hc = kHC, .hidden = kHidden, .trunk = b.trunk, .mixes = b.mixes, .scale = scale, .base = base, .gain = gain,
                .output = b.normalized, .post = b.post, .comb = b.comb},
            .queryA = {mQA, b.qa}, .queryB = {mQB, b.q}, .rawKV = {mKV, b.kv},
            .queryBottleneck = finish(b.qa, 1, rank, true, rankGain, {.ropeDim = 0}, ActivationQuant::None),
            .queryFinish = finish(b.q, heads, headDim, true, nullptr, rope, ActivationQuant::None),
            .rawFinish = finish(b.kv, 1, headDim, true, headGain, rope, ActivationQuant::None),
            .compressor = compressor(mCK, mCS, b.ck, b.cs, attention, ape, b.carryKV, b.carryScore, b.pool),
            .indexer = native::IngressIndexer{compressor(mIK, mIS, b.ik, b.is, index, idxApe, b.idxKV, b.idxScore, b.idxPool), {mIW, b.iw}, {mIQ, b.iq},
                finish(b.iq, idxHeads, idxDim, false, nullptr, rope, ActivationQuant::HadamardFP4)},
            .team = *team_};
        if (roles != Indexed) out.indexer.reset();
        if (roles == Window) out.compressor.reset();
        return out;
    };
    Bank chunk(kCapacity, stream_, attention, index, hCarry, hIdxCarry), row(1, stream_, attention, index, hCarry, hIdxCarry);
    chunk.trunk.set(hTrunk);
    chunk.positions.set(hPositions);
    const auto prefill = native::ResidentIngressProgram::prepare(device_, bind(chunk, {kCapacity, *live_}), kGeneration);
    const auto decode = native::ResidentIngressProgram::prepare(device_, bind(row, {1, nullptr}), kGeneration);
    const Captured prefillGraph(stream_, [&] { prefill.record(stream_, kGeneration); }), decodeGraph(stream_, [&] { decode.record(stream_, kGeneration); });
    EXPECT_EQ(prefillGraph.nodes(), 1u);
    EXPECT_THROW(prefill.record(stream_, kGeneration + 1), std::logic_error);
    prefillGraph.replay();

    std::vector<float> mixes, normalized, post, comb, qa, q, kv, iw, iq;
    const auto append = [](std::vector<float> &all, const Device<float> &d) { const auto v = d.get(); all.insert(all.end(), v.begin(), v.end()); };
    for (int r = 0; r < kLive; ++r)
    {
        row.trunk.set({hTrunk.begin() + std::ptrdiff_t(r) * flat, hTrunk.begin() + std::ptrdiff_t(r + 1) * flat});
        row.positions.set({first + r});
        decodeGraph.replay();
        append(mixes, row.mixes); append(normalized, row.normalized); append(post, row.post); append(comb, row.comb); append(qa, row.qa);
        append(q, row.q); append(kv, row.kv); append(iw, row.iw); append(iq, row.iq);
    }
    expectBytes(chunk.mixes.get(mixes.size()), mixes, "mixes");
    expectBytes(chunk.normalized.get(normalized.size()), normalized, "normalized");
    expectBytes(chunk.post.get(post.size()), post, "post");
    expectBytes(chunk.comb.get(comb.size()), comb, "comb");
    expectBytes(chunk.qa.get(qa.size()), qa, "query bottleneck");
    expectBytes(chunk.q.get(q.size()), q, "query");
    expectBytes(chunk.kv.get(kv.size()), kv, "raw kv");
    expectBytes(chunk.iw.get(iw.size()), iw, "indexer weights");
    expectBytes(chunk.iq.get(iq.size()), iq, "indexer query");
    expectBytes(chunk.pool.get(), row.pool.get(), "attention pool");
    expectBytes(chunk.idxPool.get(), row.idxPool.get(), "indexer pool");
    expectBytes(chunk.carryKV.get(), row.carryKV.get(), "attention carry");
    expectBytes(chunk.carryScore.get(), row.carryScore.get(), "attention carry score");
    expectBytes(chunk.idxKV.get(), row.idxKV.get(), "indexer carry");
    expectBytes(chunk.idxScore.get(), row.idxScore.get(), "indexer carry score");
    const auto pool = chunk.pool.get();
    EXPECT_TRUE(std::any_of(pool.begin(), pool.end(), [](auto x) { return x != 0; })) << "no block completed";

    // Layers without an indexer or without any compressed state omit those roles.
    for (const auto roles : {Compressed, Window})
    {
        SCOPED_TRACE(roles == Window ? "window layer" : "compressed layer");
        Bank bare(kCapacity, stream_, attention, index, hCarry, hIdxCarry);
        bare.trunk.set(hTrunk);
        bare.positions.set(hPositions);
        const auto program = native::ResidentIngressProgram::prepare(device_, bind(bare, {kCapacity, *live_}, roles), kGeneration);
        Captured(stream_, [&] { program.record(stream_, kGeneration); }).replay();
        expectBytes(bare.q.get(q.size()), q, "query");
        expectBytes(bare.kv.get(kv.size()), kv, "raw kv");
        expectBytes(bare.idxPool.get(), std::vector<std::uint8_t>(bare.idxPool.size()), "untouched indexer pool");
        if (roles == Compressed) expectBytes(bare.pool.get(), row.pool.get(), "attention pool");
        else expectBytes(bare.pool.get(), std::vector<std::uint8_t>(bare.pool.size()), "untouched attention pool");
    }

    // Independent host model of the dense path.
    const auto hMix = multiply(wMix, hTrunk, kLive, mixWidth, flat);
    std::vector<float> hNorm(std::size_t(kLive) * kHidden), hPost(kLive * kHC), hComb(kLive * kHC * kHC);
    cpu_->hcRead({.extent = {kLive, nullptr}, .hc = kHC, .hidden = kHidden, .trunk = hTrunk.data(), .mixes = hMix.data(), .scale = hScale.data(),
        .base = hBase.data(), .gain = hGain.data(), .output = hNorm.data(), .post = hPost.data(), .comb = hComb.data()}, nullptr);
    auto hQA = multiply(wQA, hNorm, kLive, rank, kHidden);
    cpu_->headNormRope({{kLive, nullptr}, 1, rank, true, 1e-6f, hRankGain.data(), {.ropeDim = 0}, false, ActivationQuant::None, nullptr, hQA.data()}, nullptr);
    auto hQ = multiply(wQB, hQA, kLive, heads * headDim, rank);
    cpu_->headNormRope({{kLive, nullptr}, heads, headDim, true, 1e-6f, nullptr, rope, false, ActivationQuant::None, hPositions.data(), hQ.data()}, nullptr);
    expectNear(normalized, hNorm, 2e-4f, "normalized");
    expectNear(post, hPost, 1e-4f, "post");
    expectNear(qa, hQA, 5e-4f, "query bottleneck");
    expectNear(q, hQ, 2e-3f, "query");
    expectNear(iw, multiply(wIW, hNorm, kLive, idxHeads, kHidden), 5e-4f, "indexer weights");
}

/** @test Everything after attention: a counted chunk equals its rows decoded one by one, and the host model. */
TEST_P(ROCmDeepSeekV4ResidentLayer, PostChunkEqualsSingleRowsAndHostModel)
{
    constexpr int groups = 2, rank = 64, groupWidth = 192, experts = 12, topK = 3, inner = 128, sharedInner = 192;
    constexpr int mixWidth = (2 + kHC) * kHC, flat = kHC * kHidden, blocksIn = kHidden / 32, blocksOut = inner / 32;
    constexpr float limit = 10.0f, routeScale = 1.5f;
    const auto e = GetParam();
    std::vector<float> wLow, wOut, wMix, wGate, wSG, wSU, wSD;
    const auto mLow = matrix(wLow, groups * rank, groupWidth, e), mOut = matrix(wOut, kHidden, groups * rank, e);
    const auto mMix = matrix(wMix, mixWidth, flat, DenseEncoding::FP32), mGate = matrix(wGate, experts, kHidden, e);
    const auto mSG = matrix(wSG, sharedInner, kHidden, e), mSU = matrix(wSU, sharedInner, kHidden, e), mSD = matrix(wSD, kHidden, sharedInner, e);
    const auto hAttention = noise(std::size_t(kCapacity) * groups * groupWidth, 1.0f), hTrunk = noise(std::size_t(kCapacity) * flat, 1.0f);
    const auto hPostIn = noise(kCapacity * kHC, 0.5f), hCombIn = noise(kCapacity * kHC * kHC, 0.3f), hBase = noise(mixWidth, 0.5f), hBias = noise(experts, 0.05f);
    const std::vector<float> hScale{0.7f, 0.4f, 0.9f}, hGain(kHidden, 1.25f);

    // Block-major MXFP4 experts: 32 codes per (block, column) and one E8M0 exponent.
    struct Expert { std::vector<std::uint8_t> payload, exponent; int columns, blocks; };
    const auto makeExpert = [&](int columns, int blocks) {
        Expert x{std::vector<std::uint8_t>(std::size_t(columns) * blocks * 16), std::vector<std::uint8_t>(std::size_t(columns) * blocks), columns, blocks};
        for (auto &v : x.payload) v = std::uint8_t(rng_());
        for (auto &v : x.exponent) v = std::uint8_t(120 + rng_() % 4);
        return x;
    };
    auto hostRuntime = std::make_unique<Runtime>();
    std::memset(static_cast<void *>(hostRuntime.get()), 0, sizeof(Runtime));
    std::vector<Expert> triplets;
    for (int x = 0; x < experts; ++x)
        for (int p = 0; p < 3; ++p)
        {
            triplets.push_back(p < 2 ? makeExpert(inner, blocksIn) : makeExpert(kHidden, blocksOut));
            const auto &t = triplets.back();
            auto payload = std::make_shared<Device<std::uint8_t>>(t.payload, stream_);
            auto exponent = std::make_shared<Device<std::uint8_t>>(t.exponent, stream_);
            owned_.push_back(payload);
            owned_.push_back(exponent);
            auto &view = hostRuntime->banks[1].experts[x];
            auto &d = p == 0 ? view.gate : p == 1 ? view.up : view.down;
            d = {};
            d.payload = payload->data();
            d.scales = exponent->data();
            d.n = t.columns;
            d.k = t.blocks * 32;
            d.blocks_per_row = t.blocks;
            d.codebook_id = d.source_codebook_id = kNativeQuantisedMXFP4Codebook;
            d.source_identity_present = 1;
        }
    hostRuntime->active_bank = 1;
    hostRuntime->expert_count = experts;
    hostRuntime->top_k = topK;
    Device<std::uint8_t> runtime(sizeof(Runtime), stream_);
    hipOk(hipMemcpyAsync(runtime.data(), hostRuntime.get(), sizeof(Runtime), hipMemcpyHostToDevice, stream_));
    hipOk(hipStreamSynchronize(stream_));
    Device<float> scale(hScale, stream_), base(hBase, stream_), gain(hGain, stream_), bias(hBias, stream_);

    struct Bank
    {
        Device<float> attention, low, projection, post, comb, trunk, mixes, normalized, logits, ids, weights, hiddenScales, scales, down, sharedGate, sharedUp, shared, routed, combined;
        Device<std::int8_t> hiddenCodes, codes;
        Device<std::uint32_t> lists, directory;
        Bank(int rows, hipStream_t s)
            : attention(std::size_t(rows) * groups * groupWidth, s), low(rows * groups * rank, s), projection(rows * kHidden, s), post(rows * kHC, s), comb(rows * kHC * kHC, s),
              trunk(std::size_t(rows) * flat, s), mixes(rows * mixWidth, s), normalized(rows * kHidden, s), logits(rows * experts, s), ids(rows * topK, s), weights(rows * topK, s),
              hiddenScales(rows * blocksIn, s), scales(rows * topK * blocksOut, s), down(std::size_t(rows) * topK * kHidden, s), sharedGate(rows * sharedInner, s), sharedUp(rows * sharedInner, s),
              shared(rows * kHidden, s), routed(rows * kHidden, s), combined(rows * kHidden, s), hiddenCodes(rows * kHidden, s), codes(rows * topK * inner, s),
              lists(rows * experts, s), directory(1 + experts + rows * topK, s) {}
    };
    const auto bind = [&](Bank &b, RowExtent rows, bool withShared = true) {
        const auto span = [](auto &d) { return std::span{d.data(), d.size()}; };
        native::ResidentPostBinding out{.rows = rows,
            .lowRank = {rows, groups, rank, groupWidth, e == DenseEncoding::FP32 ? WeightFormat::FP32 : WeightFormat::BF16, mLow.weights, b.attention, b.low},
            .output = mOut, .projection = b.projection, .attentionWrite = {rows, kHC, kHidden, b.projection, b.post, b.comb, b.trunk, b.trunk}, .mix = mMix,
            .read = {.extent = rows, .hc = kHC, .hidden = kHidden, .trunk = b.trunk, .mixes = b.mixes, .scale = scale, .base = base, .gain = gain,
                .output = b.normalized, .post = b.post, .comb = b.comb},
            .router = {.gate = mGate, .topK = topK, .selectionBias = bias, .routeScale = routeScale, .logits = span(b.logits), .ids = b.ids, .weights = b.weights},
            .experts = {.runtime = reinterpret_cast<const DeviceMoELayerRuntime *>(runtime.data()), .count = experts, .intermediate = inner,
                .codebook = kNativeQuantisedMXFP4Codebook, .policyCodebook = kNativeQuantisedMXFP4Codebook, .operandLimit = limit,
                .hiddenCodes = span(b.hiddenCodes), .activationCodes = span(b.codes), .hiddenScales = span(b.hiddenScales), .activationScales = span(b.scales),
                .down = span(b.down), .routes = span(b.lists), .directory = span(b.directory)},
            .shared = native::ResidentSharedExpert{mSG, mSU, mSD, limit, b.sharedGate, b.sharedUp, b.shared},
            .routed = b.routed, .combined = b.combined, .terminal = {rows, kHC, kHidden, b.combined, b.post, b.comb, b.trunk, b.trunk}, .team = *team_};
        if (!withShared) out.shared.reset();
        return out;
    };
    const auto load = [&](Bank &b, int from, int rows) {
        const auto part = [&](const std::vector<float> &all, std::size_t width) {
            return std::vector<float>(all.begin() + std::ptrdiff_t(from * width), all.begin() + std::ptrdiff_t((from + rows) * width));
        };
        // The attention program stores its output group by group.
        std::vector<float> grouped(std::size_t(rows) * groups * groupWidth);
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < groups; ++g)
                std::copy_n(hAttention.begin() + (std::ptrdiff_t(from + r) * groups + g) * groupWidth, groupWidth,
                    grouped.begin() + (std::ptrdiff_t(g) * rows + r) * groupWidth);
        b.attention.set(grouped);
        b.trunk.set(part(hTrunk, flat));
        b.post.set(part(hPostIn, kHC));
        b.comb.set(part(hCombIn, kHC * kHC));
    };
    Bank chunk(kCapacity, stream_), row(1, stream_);
    const auto prefill = native::ResidentPostProgram::prepare(device_, bind(chunk, {kCapacity, *live_}), kGeneration);
    const auto decode = native::ResidentPostProgram::prepare(device_, bind(row, {1, nullptr}), kGeneration);
    const Captured prefillGraph(stream_, [&] { prefill.record(stream_, kGeneration); }), decodeGraph(stream_, [&] { decode.record(stream_, kGeneration); });
    EXPECT_EQ(prefillGraph.nodes(), 1u);
    std::vector<float> trunk, first;
    for (int pass = 0; pass < 2; ++pass) // The same captured graph must repeat its bytes.
    {
        load(chunk, 0, kCapacity);
        prefillGraph.replay();
        const auto now = chunk.trunk.get(std::size_t(kLive) * flat);
        if (pass) expectBytes(now, first, "repeated replay");
        else first = now;
    }
    std::vector<float> projection, normalized, ids, weights, shared, routed;
    const auto append = [](std::vector<float> &all, const Device<float> &d) { const auto v = d.get(); all.insert(all.end(), v.begin(), v.end()); };
    for (int r = 0; r < kLive; ++r)
    {
        load(row, r, 1);
        decodeGraph.replay();
        append(projection, row.projection); append(normalized, row.normalized); append(ids, row.ids); append(weights, row.weights);
        append(shared, row.shared); append(routed, row.routed); append(trunk, row.trunk);
    }
    expectBytes(chunk.projection.get(projection.size()), projection, "attention projection");
    expectBytes(chunk.normalized.get(normalized.size()), normalized, "normalized");
    expectBytes(chunk.ids.get(ids.size()), ids, "route ids");
    expectBytes(chunk.weights.get(weights.size()), weights, "route weights");
    expectBytes(chunk.shared.get(shared.size()), shared, "shared expert");
    expectBytes(chunk.routed.get(routed.size()), routed, "routed experts");
    expectBytes(first, trunk, "trunk");

    {
        SCOPED_TRACE("layer without a shared expert");
        Bank bare(kCapacity, stream_);
        load(bare, 0, kCapacity);
        const auto program = native::ResidentPostProgram::prepare(device_, bind(bare, {kCapacity, *live_}, false), kGeneration);
        Captured(stream_, [&] { program.record(stream_, kGeneration); }).replay();
        expectBytes(bare.routed.get(routed.size()), routed, "routed experts");
        expectBytes(bare.combined.get(routed.size()), routed, "combined");
    }

    // Independent host model of the whole region.
    std::vector<float> hLow(std::size_t(kLive) * groups * rank);
    for (int g = 0; g < groups; ++g)
    {
        const std::vector<float> w(wLow.begin() + std::ptrdiff_t(g) * rank * groupWidth, wLow.begin() + std::ptrdiff_t(g + 1) * rank * groupWidth);
        const auto y = multiply(w, hAttention, kLive, rank, groupWidth, std::size_t(g) * groupWidth, groups * groupWidth);
        for (int r = 0; r < kLive; ++r) std::copy_n(y.begin() + r * rank, rank, hLow.begin() + (r * groups + g) * rank);
    }
    const auto hOut = multiply(wOut, hLow, kLive, kHidden, groups * rank);
    auto hT = std::vector<float>(hTrunk.begin(), hTrunk.begin() + std::ptrdiff_t(kLive) * flat);
    std::vector<float> hT2(hT.size()), hNorm(std::size_t(kLive) * kHidden), hPost(kLive * kHC), hComb(kLive * kHC * kHC);
    const RowExtent all{kLive, nullptr};
    cpu_->hcWrite({all, kHC, kHidden, hOut.data(), hPostIn.data(), hCombIn.data(), hT.data(), hT2.data()}, nullptr);
    const auto hMix = multiply(wMix, hT2, kLive, mixWidth, flat);
    cpu_->hcRead({.extent = all, .hc = kHC, .hidden = kHidden, .trunk = hT2.data(), .mixes = hMix.data(), .scale = hScale.data(), .base = hBase.data(),
        .gain = hGain.data(), .output = hNorm.data(), .post = hPost.data(), .comb = hComb.data()}, nullptr);
    expectNear(projection, hOut, 5e-4f, "attention projection");
    expectNear(normalized, hNorm, 5e-4f, "normalized");
    const auto hLogits = multiply(wGate, hNorm, kLive, experts, kHidden);
    const auto hG = multiply(wSG, hNorm, kLive, sharedInner, kHidden), hU = multiply(wSU, hNorm, kLive, sharedInner, kHidden);
    std::vector<float> hS(hG.size()), hRouted(std::size_t(kLive) * kHidden);
    const auto swiglu = [&](float g, float u) { g = std::min(g, limit); u = std::clamp(u, -limit, limit); return float(double(g) / (1.0 + std::exp(-double(g))) * u); };
    for (std::size_t i = 0; i < hS.size(); ++i) hS[i] = swiglu(hG[i], hU[i]);
    const auto hShared = multiply(wSD, hS, kLive, kHidden, sharedInner);
    const auto quantise = [](const std::vector<float> &v, std::vector<int> &codes, std::vector<float> &scales) {
        codes.resize(v.size());
        scales.resize(v.size() / 32);
        for (std::size_t b = 0; b < scales.size(); ++b)
        {
            float m = 0;
            for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(v[b * 32 + i]));
            scales[b] = device_q8_activation_contract::scale(m);
            for (int i = 0; i < 32; ++i) codes[b * 32 + i] = device_q8_activation_contract::quantize(v[b * 32 + i], scales[b]);
        }
    };
    const auto apply = [](const Expert &x, const std::vector<int> &codes, const std::vector<float> &scales) {
        static constexpr int kValue[8]{0, 1, 2, 3, 4, 6, 8, 12};
        std::vector<float> y(x.columns);
        for (int c = 0; c < x.columns; ++c)
        {
            double s = 0;
            for (int b = 0; b < x.blocks; ++b)
            {
                const auto at = std::size_t(b) * x.columns + c;
                int dot = 0;
                for (int i = 0; i < 32; ++i)
                {
                    const int code = i < 16 ? x.payload[at * 16 + i] & 15 : x.payload[at * 16 + i - 16] >> 4;
                    dot += codes[b * 32 + i] * (code & 8 ? -kValue[code & 7] : kValue[code & 7]);
                }
                s += double(dot) * std::ldexp(1.0, x.exponent[at] - 128) * scales[b];
            }
            y[c] = float(s);
        }
        return y;
    };
    for (int r = 0; r < kLive; ++r)
    {
        std::vector<std::pair<float, int>> order(experts);
        std::vector<float> score(experts);
        for (int x = 0; x < experts; ++x)
        {
            score[x] = float(std::sqrt(std::log1p(std::exp(double(hLogits[r * experts + x])))));
            order[x] = {-(score[x] + hBias[x]), x};
        }
        std::sort(order.begin(), order.end());
        double sum = 0;
        for (int k = 0; k < topK; ++k) sum += score[order[k].second];
        std::vector<int> hidden, activation;
        std::vector<float> hiddenScale, activationScale;
        quantise({hNorm.begin() + std::ptrdiff_t(r) * kHidden, hNorm.begin() + std::ptrdiff_t(r + 1) * kHidden}, hidden, hiddenScale);
        std::vector<int> wantIds, gotIds;
        for (int k = 0; k < topK; ++k)
        {
            const int x = order[k].second;
            wantIds.push_back(x);
            gotIds.push_back(int(ids[r * topK + k]));
            const auto g = apply(triplets[x * 3], hidden, hiddenScale), u = apply(triplets[x * 3 + 1], hidden, hiddenScale);
            std::vector<float> s(inner);
            for (int i = 0; i < inner; ++i) s[i] = swiglu(g[i], u[i]);
            quantise(s, activation, activationScale);
            const auto y = apply(triplets[x * 3 + 2], activation, activationScale);
            for (int c = 0; c < kHidden; ++c) hRouted[std::size_t(r) * kHidden + c] += float(score[x] / sum * routeScale) * y[c];
        }
        std::sort(wantIds.begin(), wantIds.end());
        std::sort(gotIds.begin(), gotIds.end());
        EXPECT_EQ(gotIds, wantIds) << "row " << r;
    }
    const float routedSize = *std::max_element(hRouted.begin(), hRouted.end());
    expectNear(shared, hShared, 1e-3f, "shared expert");
    // Activation codes are discrete, so a rounding difference can move one code by one step.
    expectNear(routed, hRouted, 0.02f * routedSize, "routed experts");
}

template<int Start, int PoolRows, int IndexHeads> void ROCmDeepSeekV4ResidentAttention::check()
{
    // Two head tiles with the second one partly empty, a window that wraps inside the chunk, and more blocks than the shortlist keeps.
    constexpr int heads = 96, dim = 128, ropeDim = 64, window = 16, ratio = 4, groupHeads = 12;
    constexpr int start = Start, poolRows = PoolRows, indexHeads = IndexHeads;
    const PackedKVEntryFormat format{dim, ropeDim};
    const PackedIndexerKeyFormat keyFormat{128};
    const RopePolicy rope{.ropeDim = ropeDim};
    std::vector<std::int32_t> hPositions(kCapacity);
    std::iota(hPositions.begin(), hPositions.end(), start);
    const std::vector<std::int32_t> still(std::size_t(start) + kCapacity, 0);
    /** Values that survive packing exactly. */
    const auto stored = [&](int rows, int width, int tail, ActivationQuant quant) {
        auto v = noise(std::size_t(rows) * width, 1.0f);
        cpu_->headNormRope({{rows, nullptr}, 1, width, false, 1e-6f, nullptr, {.ropeDim = tail}, false, quant, still.data(), v.data()}, nullptr);
        return v;
    };
    const auto history = stored(start, dim, ropeDim, ActivationQuant::FP8NopeBF16Rope), chunkKV = stored(kCapacity, dim, ropeDim, ActivationQuant::FP8NopeBF16Rope);
    const auto blocks = stored(poolRows, dim, ropeDim, ActivationQuant::FP8NopeBF16Rope), keys = stored(poolRows, 128, 0, ActivationQuant::HadamardFP4);
    const auto indexQuery = stored(kCapacity * indexHeads, 128, 0, ActivationQuant::HadamardFP4);
    const auto query = noise(std::size_t(kCapacity) * heads * dim, 0.5f), sinks = noise(heads, 1.0f), indexWeights = noise(kCapacity * indexHeads, 1.0f);
    std::vector<std::uint8_t> ring0(std::size_t(window) * format.entryBytes()), pool(std::size_t(poolRows) * format.entryBytes()), keyPool(std::size_t(poolRows) * keyFormat.entryBytes());
    for (int p = start - window; p < start; ++p) qat::packKVEntry(format, history.data() + std::size_t(p) * dim, ring0.data() + std::size_t(p % window) * format.entryBytes());
    for (int b = 0; b < poolRows; ++b)
    {
        qat::packKVEntry(format, blocks.data() + std::size_t(b) * dim, pool.data() + std::size_t(b) * format.entryBytes());
        qat::packIndexerKey(keyFormat, keys.data() + std::size_t(b) * 128, keyPool.data() + std::size_t(b) * keyFormat.entryBytes());
    }
    Device<float> dSinks(sinks, stream_);
    Device<std::uint8_t> dPool(pool, stream_), dKeyPool(keyPool, stream_);

    for (const auto access : {CompressedAccess::None, CompressedAccess::All, CompressedAccess::Selected})
    {
        SCOPED_TRACE("access " + std::to_string(static_cast<int>(access)));
        const int topK = access == CompressedAccess::Selected ? 6 : 0;
        struct Bank
        {
            native::AttentionLayout layout;
            Device<float> query, kv, output, indexQuery, indexWeights, indexScores, bank, scores, folds;
            Device<std::uint8_t> ring;
            Device<std::int8_t> indexQueries;
            Device<std::int32_t> positions, selected;
            Device<std::uint32_t> lists;
            Bank(int rows, const native::AttentionLayout &l, const std::vector<std::uint8_t> &ring0, hipStream_t s)
                : layout(l), query(std::size_t(rows) * heads * dim, s), kv(rows * dim, s), output(std::size_t(rows) * heads * dim, s),
                  indexQuery(rows * indexHeads * 128, s), indexWeights(rows * indexHeads, s), indexScores(8 * poolRows, s), bank(l.bankCells(), s),
                  scores(l.scoreCells(), s), folds(l.foldCells(), s), ring(ring0, s), indexQueries(native::indexQueryBytes(rows, indexHeads, 128), s), positions(rows, s), selected(rows * 6, s), lists(l.listCells(), s) {}
        };
        const auto args = [&](RowExtent rows, auto *positions, auto *q, auto *kv, auto *ring, auto *poolRecords, auto *selected, auto *sink, auto *out) {
            return SparseAttentionArgs{.extent = rows, .heads = heads, .format = format, .window = window, .ratio = access == CompressedAccess::None ? 0 : ratio,
                .topK = topK, .access = access, .scale = 0.1f, .rope = rope, .positions = positions, .query = q, .chunkKV = kv, .rawRing = ring,
                .pool = access == CompressedAccess::None ? nullptr : poolRecords, .selected = topK ? selected : nullptr, .sinks = sink, .output = out};
        };
        const auto shortlist = [&](RowExtent rows, auto *positions, auto *q, auto *w, auto *records, auto *scores, auto *selected, int scoreRows) {
            return IndexerTopKArgs{.extent = rows, .heads = indexHeads, .format = keyFormat, .ratio = ratio, .topK = topK, .poolRows = poolRows, .scoreRows = scoreRows,
                .positions = positions, .query = q, .weights = w, .weightScale = 0.1f, .pool = records, .scores = scores, .selected = selected};
        };
        const auto bind = [&](Bank &b, int rows, bool counted) {
            const RowExtent extent{rows, counted ? live_->data() : nullptr};
            const auto span = [](auto &d) { return std::span{d.data(), d.size()}; };
            native::NativeAttentionBinding out{.rows = counted ? DeviceRowRange::deviceCounted(rows, *live_) : DeviceRowRange::fullyActive(1),
                .attention = args(extent, b.positions.data(), b.query.data(), b.kv.data(), b.ring.data(), dPool.data(), b.selected.data(), dSinks.data(), b.output.data()),
                .raw = {extent, format, window, b.positions, b.kv, b.ring}, .indexer = {},
                .phase = counted ? native::NativeAttentionPhase::CountedPrefill : native::NativeAttentionPhase::FixedDecodePosition, .team = *team_,
                .poolRows = access == CompressedAccess::None ? 0 : poolRows, .outputGroupHeads = groupHeads, .bank = span(b.bank), .lists = span(b.lists),
                .scores = span(b.scores), .folds = span(b.folds), .indexQueries = span(b.indexQueries)};
            if (topK) out.indexer = shortlist(extent, b.positions.data(), b.indexQuery.data(), b.indexWeights.data(), dKeyPool.data(), b.indexScores.data(), b.selected.data(), counted ? 8 : 1);
            return out;
        };
        const auto load = [&](Bank &b, int from, int rows) {
            const auto part = [&](const auto &all, std::size_t width) {
                return std::remove_cvref_t<decltype(all)>(all.begin() + std::ptrdiff_t(from * width), all.begin() + std::ptrdiff_t((from + rows) * width));
            };
            b.query.set(part(query, heads * dim)); b.kv.set(part(chunkKV, dim)); b.positions.set(part(hPositions, 1));
            b.indexQuery.set(part(indexQuery, indexHeads * 128)); b.indexWeights.set(part(indexWeights, indexHeads));
        };
        const auto layout = [&](bool single, int rows) { return native::AttentionLayout::of(single, rows, heads, dim, window, access, poolRows, topK); };
        Bank chunk(kCapacity, layout(false, kCapacity), ring0, stream_), row(1, layout(true, 1), ring0, stream_);
        const auto prefill = native::NativeAttentionProgram::prepare(device_, bind(chunk, kCapacity, true), kGeneration);
        const auto decode = native::NativeAttentionProgram::prepare(device_, bind(row, 1, false), kGeneration);
        const Captured prefillGraph(stream_, [&] { prefill.record(stream_, kGeneration); }), decodeGraph(stream_, [&] { decode.record(stream_, kGeneration); });
        load(chunk, 0, kCapacity);
        prefillGraph.replay();
        const auto stored_ = chunk.output.get();
        std::vector<float> output(std::size_t(kLive) * heads * dim), single;
        for (int r = 0; r < kLive; ++r)
            for (int h = 0; h < heads; ++h)
                std::copy_n(stored_.begin() + ((std::ptrdiff_t(h / groupHeads) * kCapacity + r) * groupHeads + h % groupHeads) * dim, dim,
                    output.begin() + (std::ptrdiff_t(r) * heads + h) * dim);
        for (int r = 0; r < kLive; ++r)
        {
            load(row, r, 1);
            decodeGraph.replay();
            const auto v = row.output.get();
            single.insert(single.end(), v.begin(), v.end());
        }
        expectBytes(output, single, "attention output");
        expectBytes(chunk.ring.get(), row.ring.get(), "raw window");

        std::vector<std::int32_t> hSelected(std::size_t(kLive) * std::max(topK, 1), -1);
        const RowExtent all{kLive, nullptr};
        if (topK)
        {
            std::vector<float> hScores(std::size_t(kLive) * poolRows);
            cpu_->indexerTopK(shortlist(all, hPositions.data(), indexQuery.data(), indexWeights.data(), keyPool.data(), hScores.data(), hSelected.data(), kLive), nullptr);
            expectBytes(chunk.selected.get(hSelected.size()), hSelected, "shortlist");
        }
        std::vector<float> expected(output.size());
        cpu_->sparseAttention(args(all, hPositions.data(), query.data(), chunkKV.data(), ring0.data(), pool.data(), hSelected.data(), sinks.data(), expected.data()), nullptr);
        expectNear(output, expected, 2e-5f, "attention output against the CPU");
        auto ring = ring0;
        cpu_->rawStore({all, format, window, hPositions.data(), chunkKV.data(), ring.data()}, nullptr);
        expectBytes(chunk.ring.get(), ring, "raw window against the CPU");
    }
}

/** @test Shortlist, attention and window writes: a counted chunk equals its rows decoded one by one, and the CPU kernels. */
TEST_F(ROCmDeepSeekV4ResidentAttention, ChunkEqualsSingleRowsAndCPU) { check<37, 32, 4>(); }

/** @test The same with release head counts and keys that span several score tiles, the last one partly visible. */
TEST_F(ROCmDeepSeekV4ResidentAttention, ManyKeyTilesEqualSingleRowsAndCPU) { check<1131, 320, 64>(); }

/** @test An executable ROCm forward without its row owner fails; only declarations may keep the original stages. */
TEST(ROCmDeepSeekV4ResidentRows, ExecutableForwardWithoutOwnerIsAnError)
{
    const auto device = DeviceId::rocm(0);
    const std::int32_t position = 0;
    EXPECT_FALSE(requireROCmResidentRows(nullptr, device, {1, std::nullopt}, &position));
    for (const auto phase : {ForwardExecutionPhase::Prefill, ForwardExecutionPhase::Decode})
        for (const auto role : {ForwardExecutionRole::MainInference, ForwardExecutionRole::GroupedMTPVerifier, ForwardExecutionRole::MTPCondition})
        {
            ForwardInput forward;
            forward.device = device;
            forward.batch_size = forward.seq_len = 1;
            forward.execution_phase = phase;
            forward.execution_role = role;
            for (const auto intent : {ForwardGraphSubmissionIntent::Execute, ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch})
            {
                forward.graph_submission_intent = intent;
                EXPECT_THROW((void)requireROCmResidentRows(&forward, device, {1, std::nullopt}, &position), std::invalid_argument);
            }
            forward.graph_submission_intent = ForwardGraphSubmissionIntent::WorkspaceDeclaration;
            EXPECT_FALSE(requireROCmResidentRows(&forward, device, {1, std::nullopt}, &position));
        }
}

INSTANTIATE_TEST_SUITE_P(Encodings, ROCmDeepSeekV4ResidentLayer, ::testing::Values(DenseEncoding::FP32, DenseEncoding::BF16),
    [](const auto &info) { return info.param == DenseEncoding::FP32 ? "FP32" : "BF16"; });
} // namespace
