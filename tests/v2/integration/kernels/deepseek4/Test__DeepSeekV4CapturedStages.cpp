/**
 * @file Test__DeepSeekV4CapturedStages.cpp
 * @brief Captured replay of the production DeepSeek-V4 bank stages and frontier publication.
 *
 * One layer's CompressorPool -> CompressorStore -> SparseAttention -> RawStore
 * -> AdvanceSequenceFrontier is recorded once through DeepSeekV4PrimitiveStage
 * (arena-style tensors, a device live-row count and device positions) and
 * replayed over a padded chunk schedule with full, partial and zero live rows.
 * Each replay must:
 *  - leave rows beyond the live count untouched and a zero-live replay a no-op
 *    for every bank, output and the cache frontier;
 *  - advance the frontier-only cache by exactly the live rows;
 *  - publish packed pools, window ring and attention outputs identical to one
 *    eager whole-prompt execution (chunk invariance through the carried state);
 *  - reproduce the same bytes after a request reset (data reset, same topology).
 * A separate image-span case compares equal chunk schedules with and without
 * device archive import, then checks the unbroken prompt as a third control.
 * Cold attention capture also proves allocation from the stage's arena
 * contract, independently of any scratch another graph happened to prepare.
 */
#include "backends/BackendManager.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeIngressLowering.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/HybridKVCacheConfig.h"
#include "kernels/IKVCache.h"
#include "kernels/KernelFactory.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"
#include "loaders/PreparedWeightStore.h"
#include "models/deepseek4/DeepSeekV4AuxiliaryState.h"
#include "memory/BufferArena.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>
#include "models/deepseek4/DeepSeekV4BufferId.h"

using namespace llaminar2;
using namespace llaminar2::deepseek4;

namespace
{
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

std::vector<float> randomVector(std::size_t n, unsigned seed, float scale = 1.0f)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto &x : v) x = dist(rng);
    return v;
}

constexpr int kCapacity = 6, kSeq = 13, kHeads = 2, kDim = 128, kRope = 64, kWindow = 4, kRatio = 4;
constexpr int kWidth = 2 * kDim, kStates = 2 * kRatio, kPoolRows = 8;
constexpr int kContext = kRatio * kPoolRows, kPrefix = 6, kIndexerDim = 128;
enum class PromptKind { Text, ImageSpan };

/** @brief Exercise a retained bank-stage graph; restore at an image prompt's partial compressor block. */
void verifyCapturedBankStages(PromptKind promptKind)
{
    const bool usesImageSpan = promptKind == PromptKind::ImageSpan;
    const ImageSentinelIds imageIds = usesImageSpan ? ImageSentinelIds{100, 5} : ImageSentinelIds{};
    // The span is longer than the raw window and ends before the archive cut.
    std::vector<std::int32_t> allTokens(kSeq, 1);
    if (usesImageSpan)
    {
        allTokens[1] = imageIds.base;
        allTokens[2] = allTokens[3] = allTokens[4] = imageIds.base + 2;
        allTokens[5] = imageIds.base + 4;
    }
    const DeviceId device = DeviceId::cuda(0);
    auto *backend = getBackendFor(device);
    if (!backend || backend->deviceCount() <= device.ordinal) GTEST_FAIL() << "CUDA suite requires a CUDA device";
    auto context = IDeviceContext::create(device, 1);
    require(bool(context), "device context creation failed");
    auto &worker = GPUDeviceContextPool::instance().getContext(device);
    worker.submitAsync([&] {
        void *stream = ExplicitGPUStream(worker.defaultStream()).get();
        const auto upload = [&](void *dst, const void *src, std::size_t bytes) {
            require(backend->hostToDeviceOnStream(dst, src, bytes, device.ordinal, stream), "upload failed");
            require(backend->synchronizeStream(stream, device.ordinal), "upload join failed");
        };
        const auto download = [&](void *dst, const void *src, std::size_t bytes) {
            require(backend->deviceToHostOnStream(dst, src, bytes, device.ordinal, stream), "download failed");
            require(backend->synchronizeStream(stream, device.ordinal), "download join failed");
        };
        const PackedKVEntryFormat format{kDim, kRope};
        const std::size_t words = static_cast<std::size_t>(format.entryWords());
        const RopePolicy rope = RopePolicy::make(kRope, 160000.0f, 65536, 16.0f, 32.0f, 1.0f);
        const CompressorGeometry geometry{kRatio, kDim, kPoolRows, CompressedStream::Attention, kRope};

        // Per-position inputs: QAT kv, compressor projections and queries.
        auto kvAll = randomVector(static_cast<std::size_t>(kSeq) * kDim, 1);
        for (int p = 0; p < kSeq; ++p) qat::apply(ActivationQuant::FP8NopeBF16Rope, &kvAll[p * kDim], kDim, kRope);
        const auto compKVAll = randomVector(static_cast<std::size_t>(kSeq) * kWidth, 2);
        const auto compScoreAll = randomVector(static_cast<std::size_t>(kSeq) * kWidth, 3);
        const auto qAll = randomVector(static_cast<std::size_t>(kSeq) * kHeads * kDim, 4);

        FP32Tensor kv({kCapacity, kDim}, DeviceId::cpu()), compKV({kCapacity, kWidth}, DeviceId::cpu()),
            compScore({kCapacity, kWidth}, DeviceId::cpu()), q({kCapacity, kHeads * kDim}, DeviceId::cpu()),
            out({kCapacity, kHeads * kDim}, DeviceId::cpu()), stateKV({kStates, kWidth}, DeviceId::cpu()),
            stateScore({kStates, kWidth}, DeviceId::cpu()), ape({kRatio, kWidth}, DeviceId::cpu()),
            gain({kDim}, DeviceId::cpu()), sinks({kHeads}, DeviceId::cpu());
        const PackedIndexerKeyFormat indexerFormat{kIndexerDim};
        FP32Tensor indexerKV({kStates, 2 * kIndexerDim}, DeviceId::cpu()),
            indexerScore({kStates, 2 * kIndexerDim}, DeviceId::cpu());
        INT32Tensor pool({kPoolRows * words}), ring({kWindow * words}), positions({kCapacity}), live({1}),
            tokens({kCapacity}), indexerPool({kPoolRows * static_cast<std::size_t>(indexerFormat.entryWords())});
        const std::vector<TensorBase *> tensors{&kv, &compKV, &compScore, &q, &out, &stateKV, &stateScore,
            &ape, &gain, &sinks, &pool, &ring, &positions, &live, &tokens, &indexerKV, &indexerScore, &indexerPool};
        for (auto *t : tensors) std::memset(t->raw_mutable_data(), 0, t->size_bytes());
        const auto apeValues = randomVector(static_cast<std::size_t>(kRatio) * kWidth, 5, 0.5f);
        std::memcpy(ape.mutable_data(), apeValues.data(), apeValues.size() * sizeof(float));
        for (int c = 0; c < kDim; ++c) gain.mutable_data()[c] = 1.0f + 0.01f * c;
        sinks.mutable_data()[0] = 0.3f;
        sinks.mutable_data()[1] = -0.4f;
        for (auto *t : tensors)
        {
            TransferEngine::prepareDeviceInput(t, device, stream);
            TransferEngine::requireDeviceInput(t, device, stream);
        }

        HybridKVCacheConfig hybrid;
        hybrid.layer_types = {kHybridModelStateLayerType};
        hybrid.n_heads = kHeads;
        llaminar::v2::kernels::KVCacheConfig cacheConfig;
        cacheConfig.precision = ActivationPrecision::FP16;
        cacheConfig.device = device;
        cacheConfig.num_layers = 1;
        cacheConfig.batch_size = 1;
        cacheConfig.max_seq_len = kContext;
        cacheConfig.n_kv_heads = 1;
        cacheConfig.head_dim = kDim;
        cacheConfig.hybrid_config = &hybrid;
        auto cache = llaminar::v2::kernels::KernelFactory::createKVCache(cacheConfig);
        require(bool(cache), "frontier-only cache creation failed");
        IKVCache::StateResetContext reset;
        reset.execution_stream = stream;
        reset.reason = "deepseek4_captured_stage_replay";
        require(cache->resetRequestState(reset), "cache reset failed");
        const auto devAlloc = [&](std::size_t bytes) {
            auto owner = TransferEngine::instance().allocateDeviceTransferBuffer(bytes, device);
            require(owner && owner->isBound(), "fixture allocation failed");
            return owner;
        };
        std::unique_ptr<DeepSeekV4AuxiliaryState> archive;
        if (usesImageSpan)
        {
            // CSA owns indexer storage even when the attention-only fixture uses All.
            using Owner = DeepSeekV4AuxiliaryState;
            archive = std::make_unique<Owner>(Owner::Params{
                .cache = *cache,
                .device = device,
                .geometry = {.window = kWindow, .contextTokens = kContext,
                    .kvEntryBytes = static_cast<std::size_t>(format.entryBytes()),
                    .indexerEntryBytes = static_cast<std::size_t>(indexerFormat.entryBytes()),
                    .layers = {{kRatio, kWidth, 2 * kIndexerDim}}},
                .layers = {{.layer = 0, .ring = {&ring, deepseek4::DSV4_RAW_RING},
                    .compKV = {&stateKV, deepseek4::DSV4_COMP_RING_KV},
                    .compScore = {&stateScore, deepseek4::DSV4_COMP_RING_SCORE},
                    .compPool = {&pool, deepseek4::DSV4_COMP_POOL},
                    .idxKV = {&indexerKV, deepseek4::DSV4_IDX_RING_KV},
                    .idxScore = {&indexerScore, deepseek4::DSV4_IDX_RING_SCORE},
                    .idxPool = {&indexerPool, deepseek4::DSV4_IDX_POOL}}}});
            archive->initialize(stream);
            archive->requireReady(stream);
        }

        using Stage = DeepSeekV4PrimitiveStage;
        using Float = FloatBinding;
        using Int = IntBinding;
        using Weight = ImmutableWeightBinding;
        const StageRows rows{kCapacity, Int(live, BufferId::PREFILL_CHUNK_GEOMETRY)};
        const IntInput pos{Int(positions, BufferId::REQUEST_TOKEN_IDS)};
        const auto make = [&](Stage::Operation operation) {
            auto stage = std::make_unique<Stage>(Stage::Params{.device_id = device, .rows = rows,
                                                               .operation = std::move(operation)});
            stage->setGPUStream(stream);
            return stage;
        };
        std::vector<std::unique_ptr<Stage>> stages;
        stages.push_back(make(Stage::CompressorPool{geometry, pos, Float(compKV, deepseek4::DSV4_COMP_KV),
            Float(compScore, deepseek4::DSV4_COMP_SCORE), Weight(ape), Float(stateKV, deepseek4::DSV4_COMP_RING_KV),
            Float(stateScore, deepseek4::DSV4_COMP_RING_SCORE), Weight(gain), 1e-6f, rope,
            Int(pool, deepseek4::DSV4_COMP_POOL)}));
        stages.push_back(make(Stage::CompressorStore{geometry, pos, Float(compKV, deepseek4::DSV4_COMP_KV),
            Float(compScore, deepseek4::DSV4_COMP_SCORE), Weight(ape), Float(stateKV, deepseek4::DSV4_COMP_RING_KV),
            Float(stateScore, deepseek4::DSV4_COMP_RING_SCORE)}));
        stages.push_back(make(Stage::SparseAttention{kHeads, format, kWindow, kRatio, 0, kPoolRows,
            CompressedAccess::All, 1.0f / 16.0f, rope, pos, Float(q, deepseek4::DSV4_Q), Float(kv, BufferId::K_PROJ),
            Int(ring, deepseek4::DSV4_RAW_RING), Int(pool, deepseek4::DSV4_COMP_POOL), std::nullopt, Weight(sinks),
            Float(out, deepseek4::DSV4_ATTN), std::nullopt,
            usesImageSpan ? std::optional{IntInput{Int(tokens, BufferId::REQUEST_TOKEN_IDS)}} : std::nullopt,
            imageIds}));
        stages.push_back(make(Stage::RawStore{format, kWindow, pos, Float(kv, BufferId::K_PROJ),
            Int(ring, deepseek4::DSV4_RAW_RING)}));
        stages.push_back(make(Stage::AdvanceSequenceFrontier{cache.get(), 0, pos}));

        auto graph = worker.createGraphCapture(stream);
        require(bool(graph), "graph owner missing");
        {
            ScopedBackendGraphCapture capture(worker, *graph, "DeepSeek-V4 bank stages");
            require(capture.begin(), "capture begin failed");
            for (auto &stage : stages) require(stage->execute(context.get()), "stage recording failed");
            capture.finish();
        }
        require(graph->instantiate(), "graph instantiation failed");

        const auto frontier = [&] {
            int value = -1;
            download(&value, cache->deviceSequenceCachedTokenCountPtr(0), sizeof(int));
            return value;
        };
        const float sentinel = -12345.0f;
        struct Result { std::vector<std::int32_t> pool, ring; std::vector<float> out; };
        // Schedule (start, live): full, partial (block straddles), zero, singles.
        const std::vector<std::pair<int, int>> schedule{{0, kPrefix}, {kPrefix, 5}, {11, 0}, {11, 1}, {12, 1}};
        const auto runSchedule = [&](std::span<const std::pair<int, int>> chunks) -> Result {
            Result result{std::vector<std::int32_t>(pool.numel()), std::vector<std::int32_t>(ring.numel()),
                          std::vector<float>(static_cast<std::size_t>(kSeq) * kHeads * kDim, sentinel)};
            int advanced = chunks.front().first;
            for (const auto &[start, count] : chunks)
            {
                std::vector<std::int32_t> hostPos(kCapacity), hostTokens(kCapacity, 1);
                for (int r = 0; r < kCapacity; ++r) hostPos[r] = start + r;
                for (int r = 0; r < count; ++r) hostTokens[r] = allTokens[start + r];
                std::vector<float> hostKV(kCapacity * kDim, 0.0f), hostCKV(kCapacity * kWidth, 0.0f),
                    hostCS(kCapacity * kWidth, 0.0f), hostQ(kCapacity * kHeads * kDim, 0.0f),
                    hostOut(kCapacity * kHeads * kDim, sentinel);
                for (int r = 0; r < kCapacity && start + r < kSeq; ++r)
                {
                    std::memcpy(&hostKV[r * kDim], &kvAll[(start + r) * kDim], kDim * sizeof(float));
                    std::memcpy(&hostCKV[r * kWidth], &compKVAll[(start + r) * kWidth], kWidth * sizeof(float));
                    std::memcpy(&hostCS[r * kWidth], &compScoreAll[(start + r) * kWidth], kWidth * sizeof(float));
                    std::memcpy(&hostQ[r * kHeads * kDim], &qAll[(start + r) * kHeads * kDim],
                                kHeads * kDim * sizeof(float));
                }
                upload(positions.gpu_data_ptr(), hostPos.data(), hostPos.size() * 4);
                if (usesImageSpan) upload(tokens.gpu_data_ptr(), hostTokens.data(), hostTokens.size() * 4);
                upload(live.gpu_data_ptr(), &count, 4);
                upload(kv.gpu_data_ptr(), hostKV.data(), hostKV.size() * 4);
                upload(compKV.gpu_data_ptr(), hostCKV.data(), hostCKV.size() * 4);
                upload(compScore.gpu_data_ptr(), hostCS.data(), hostCS.size() * 4);
                upload(q.gpu_data_ptr(), hostQ.data(), hostQ.size() * 4);
                upload(out.gpu_data_ptr(), hostOut.data(), hostOut.size() * 4);
                std::vector<std::int32_t> poolBefore(pool.numel()), ringBefore(ring.numel());
                download(poolBefore.data(), pool.gpu_data_ptr(), pool.size_bytes());
                download(ringBefore.data(), ring.gpu_data_ptr(), ring.size_bytes());
                require(graph->launch(), "replay failed");
                advanced += count;
                EXPECT_EQ(frontier(), advanced) << "start " << start << " live " << count;
                download(hostOut.data(), out.gpu_data_ptr(), hostOut.size() * 4);
                bool untouched = true;
                for (std::size_t i = static_cast<std::size_t>(count) * kHeads * kDim; i < hostOut.size(); ++i)
                    untouched &= hostOut[i] == sentinel;
                EXPECT_TRUE(untouched) << "row beyond live count written, start " << start;
                for (int r = 0; r < count; ++r)
                    std::memcpy(&result.out[(start + r) * kHeads * kDim], &hostOut[r * kHeads * kDim],
                                kHeads * kDim * sizeof(float));
                download(result.pool.data(), pool.gpu_data_ptr(), pool.size_bytes());
                download(result.ring.data(), ring.gpu_data_ptr(), ring.size_bytes());
                if (count == 0)
                {
                    EXPECT_EQ(result.pool, poolBefore) << "zero-live replay mutated the pool";
                    EXPECT_EQ(result.ring, ringBefore) << "zero-live replay mutated the ring";
                }
            }
            return result;
        };

        const auto first = runSchedule(schedule);
        require(cache->resetRequestState(reset), "request reset failed");
        EXPECT_EQ(frontier(), 0);
        const auto second = runSchedule(schedule);
        EXPECT_EQ(second.pool, first.pool) << "request reset must reproduce the same bytes";
        EXPECT_EQ(second.ring, first.ring);
        EXPECT_EQ(std::memcmp(second.out.data(), first.out.data(), first.out.size() * 4), 0);

        if (archive)
        {
            require(cache->resetRequestState(reset), "prefix reset failed");
            const std::span<const std::pair<int, int>> chunks{schedule};
            (void)runSchedule(chunks.first(1));
            const CacheAuxiliaryBlockRange range{0, 0, 0, kPrefix};
            auto block = devAlloc(archive->blockArchiveBytes(range));
            auto endpoint = devAlloc(archive->endpointArchiveBytes(0, kPrefix));
            const CacheAuxiliaryMemory blockPayload{block->mutableDeviceData(), archive->blockArchiveBytes(range),
                                                     CacheAuxiliaryMemoryDomain::Device};
            const CacheAuxiliaryMemory endpointPayload{endpoint->mutableDeviceData(),
                archive->endpointArchiveBytes(0, kPrefix), CacheAuxiliaryMemoryDomain::Device};
            archive->exportBlock(range, blockPayload, stream);
            archive->exportEndpoint(0, kPrefix, endpointPayload, stream);
            require(cache->resetRequestState(reset), "restore reset failed");
            // Destroy the still-live bank bytes so a no-op restore cannot pass.
            for (auto *bank : std::vector<TensorBase *>{&ring, &stateKV, &stateScore, &pool})
            {
                const std::vector<std::byte> poison(bank->size_bytes(), std::byte{0xa5});
                upload(bank->gpu_data_ptr(), poison.data(), poison.size());
            }
            archive->importBlock(range, blockPayload, stream);
            archive->importEndpoint(0, kPrefix, endpointPayload, stream);
            require(cache->importModelStateFrontier(0, kPrefix, stream), "prefix frontier import failed");
            archive->requireReady(stream);
            EXPECT_EQ(frontier(), kPrefix);
            const auto restored = runSchedule(chunks.subspan(1));
            constexpr std::size_t suffix = kPrefix * kHeads * kDim;
            EXPECT_EQ(std::memcmp(first.out.data() + suffix, restored.out.data() + suffix,
                                  (first.out.size() - suffix) * sizeof(float)), 0)
                << "device archive restore changed the same captured suffix schedule";
            EXPECT_EQ(restored.ring, first.ring);
            EXPECT_EQ(std::memcmp(restored.pool.data(), first.pool.data(), (kSeq / kRatio) * format.entryBytes()), 0)
                << "archive continuation changed the completed pool rows";
        }

        // Oracle: one eager whole-prompt execution of the same kernels.
        auto kernels = llaminar::v2::kernels::KernelFactory::createDeepSeekV4(device);
        const auto oTokens = usesImageSpan ? devAlloc(kSeq * sizeof(std::int32_t)) : nullptr;
        if (oTokens) upload(oTokens->mutableDeviceData(), allTokens.data(), kSeq * sizeof(std::int32_t));
        auto oPos = devAlloc(kSeq * 4), oKV = devAlloc(kvAll.size() * 4), oCKV = devAlloc(compKVAll.size() * 4),
             oCS = devAlloc(compScoreAll.size() * 4), oQ = devAlloc(qAll.size() * 4), oOut = devAlloc(qAll.size() * 4),
             oSK = devAlloc(stateKV.size_bytes()), oSS = devAlloc(stateScore.size_bytes()),
             oPool = devAlloc(pool.size_bytes()), oRing = devAlloc(ring.size_bytes());
        std::vector<std::int32_t> wholePos(kSeq);
        for (int p = 0; p < kSeq; ++p) wholePos[p] = p;
        upload(oPos->mutableDeviceData(), wholePos.data(), kSeq * 4);
        upload(oKV->mutableDeviceData(), kvAll.data(), kvAll.size() * 4);
        upload(oCKV->mutableDeviceData(), compKVAll.data(), compKVAll.size() * 4);
        upload(oCS->mutableDeviceData(), compScoreAll.data(), compScoreAll.size() * 4);
        upload(oQ->mutableDeviceData(), qAll.data(), qAll.size() * 4);
        const std::vector<std::int32_t> zeroPool(pool.numel(), 0), zeroRing(ring.numel(), 0);
        upload(oPool->mutableDeviceData(), zeroPool.data(), pool.size_bytes());
        upload(oRing->mutableDeviceData(), zeroRing.data(), ring.size_bytes());
        const auto *p32 = static_cast<const std::int32_t *>(oPos->mutableDeviceData());
        const auto f = [](const std::shared_ptr<DeviceTransferBuffer> &b) { return static_cast<float *>(b->mutableDeviceData()); };
        const auto u8 = [](const std::shared_ptr<DeviceTransferBuffer> &b) { return static_cast<std::uint8_t *>(b->mutableDeviceData()); };
        const auto *apeDev = static_cast<const float *>(ape.gpu_data_ptr());
        kernels->compressorPool({{kSeq, nullptr}, geometry, p32, f(oCKV), f(oCS), apeDev, f(oSK), f(oSS),
                                 static_cast<const float *>(gain.gpu_data_ptr()), 1e-6f, rope, u8(oPool)}, stream);
        kernels->compressorStore({{kSeq, nullptr}, geometry, p32, f(oCKV), f(oCS), apeDev, f(oSK), f(oSS)}, stream);
        kernels->sparseAttention({{kSeq, nullptr}, kHeads, format, kWindow, kRatio, 0, CompressedAccess::All,
                                  1.0f / 16.0f, rope, p32, f(oQ), f(oKV), u8(oRing), u8(oPool), nullptr,
                                  static_cast<const float *>(sinks.gpu_data_ptr()), f(oOut), nullptr, 1,
                                  oTokens ? static_cast<const std::int32_t *>(oTokens->mutableDeviceData()) : nullptr,
                                  imageIds}, stream);
        kernels->rawStore({{kSeq, nullptr}, format, kWindow, p32, f(oKV), u8(oRing)}, stream);
        std::vector<std::int32_t> wholePool(pool.numel()), wholeRing(ring.numel());
        std::vector<float> wholeOut(qAll.size());
        download(wholePool.data(), oPool->mutableDeviceData(), pool.size_bytes());
        download(wholeRing.data(), oRing->mutableDeviceData(), ring.size_bytes());
        download(wholeOut.data(), oOut->mutableDeviceData(), wholeOut.size() * 4);
        EXPECT_EQ(first.pool, wholePool) << "chunked captured pool differs from the whole prompt";
        EXPECT_EQ(first.ring, wholeRing) << "window ring differs from the whole prompt";
        EXPECT_EQ(std::memcmp(first.out.data(), wholeOut.data(), wholeOut.size() * 4), 0)
            << "chunked captured attention differs from the whole prompt";
        graph.reset(); // Retire captured pointers before their tensors.
    }).get();
}
} // namespace

TEST(DeepSeekV4CapturedStages, PaddedChunkReplayMatchesWholePromptAndAdvancesFrontierOnce)
{
    verifyCapturedBankStages(PromptKind::Text);
}

TEST(DeepSeekV4CapturedStages, ImageSpanArchiveRestoreMatchesSameChunkContinuation)
{
    verifyCapturedBankStages(PromptKind::ImageSpan);
}

/** @test Cold arena preparation follows the selected attention program, not row capacity alone. */
TEST(DeepSeekV4CapturedStages, ColdAttentionCaptureBindsOnlySplitDecodeScratch)
{
    const auto device = DeviceId::cuda(0);
    auto *backend = getBackendFor(device);
    ASSERT_TRUE(backend && backend->deviceCount() > device.ordinal);
    auto context = IDeviceContext::create(device, 1);
    require(bool(context), "device context creation failed");
    auto &worker = GPUDeviceContextPool::instance().getContext(device);
    worker.submitAsync([&] {
        constexpr int heads = 20; // A partial head tile must still have full scratch stride.
        constexpr int groups = 2;
        constexpr auto scratchWords = deepSeekV4SparseAttentionPartialElements(heads, kDim);
        const PackedKVEntryFormat format{kDim, kRope};
        const auto rope = RopePolicy::make(kRope, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
        void *stream = ExplicitGPUStream(worker.defaultStream()).get();
        FP32Tensor query({kCapacity, heads * kDim}), kv({kCapacity, kDim}), sinks({heads}),
            output({kCapacity, heads * kDim}), partial({scratchWords});
        INT32Tensor positions({kCapacity}), live({1}), ring({kWindow * static_cast<std::size_t>(format.entryWords())});
        using Stage = DeepSeekV4PrimitiveStage;
        using Float = FloatBinding;
        using Int = IntBinding;
        using Weight = ImmutableWeightBinding;
        BufferArena arena;
        const std::pair<BufferId, TensorBase *> roles[]{
            {deepseek4::DSV4_Q, &query}, {BufferId::K_PROJ, &kv},
            {BufferId::REQUEST_TOKEN_IDS, &positions}, {BufferId::PREFILL_CHUNK_GEOMETRY, &live},
            {deepseek4::DSV4_RAW_RING, &ring}, {deepseek4::DSV4_ATTN, &output},
            {deepseek4::DSV4_ATTN_PARTIAL, &partial}};
        for (const auto &[id, tensor] : roles)
            require(arena.registerExternalBuffer(id, tensor), "fixture arena registration failed");
        for (auto *input : std::array<TensorBase *, 6>{&query, &kv, &sinks, &positions, &live, &ring})
            std::memset(input->raw_mutable_data(), 0, input->size_bytes());
        live.mutable_typed_data()[0] = 1;
        auto key = randomVector(kDim, 70);
        qat::apply(ActivationQuant::FP8NopeBF16Rope, key.data(), kDim, kRope);
        std::memcpy(kv.mutable_data(), key.data(), kDim * sizeof(float));
        for (auto *input : std::array<TensorBase *, 6>{&query, &kv, &sinks, &positions, &live, &ring})
            TransferEngine::prepareDeviceInput(input, device, stream);

        DeviceGraphExecutor executor;
        executor.setArena(&arena);
        const auto make = [&](int capacity, bool split) {
            return Stage::Params{.device_id = device,
                .rows = {capacity, split ? std::nullopt :
                    std::optional{IntInput{Int(live, BufferId::PREFILL_CHUNK_GEOMETRY)}}},
                .operation = Stage::SparseAttention{heads, format, kWindow, 0, 0, 1,
                    CompressedAccess::None, 1.0f / std::sqrt(static_cast<float>(kDim)), rope,
                    IntInput{Int(positions, BufferId::REQUEST_TOKEN_IDS)}, Float(query, deepseek4::DSV4_Q),
                    Float(kv, BufferId::K_PROJ), Int(ring, deepseek4::DSV4_RAW_RING), std::nullopt, std::nullopt,
                    Weight(sinks), Float(output, deepseek4::DSV4_ATTN),
                    split ? std::optional{Float(partial, deepseek4::DSV4_ATTN_PARTIAL)} : std::nullopt}};
        };
        EXPECT_THROW((void)Stage(make(kCapacity, true)), std::invalid_argument);
        const auto run = [&](int capacity, bool split) {
            ComputeGraph graph;
            graph.addNode("layer0_attention", std::make_unique<Stage>(make(capacity, split)), device);
            auto &stage = *graph.getNode("layer0_attention")->stage;
            EXPECT_EQ(partial.gpu_data_ptr(), nullptr);
            require(executor.prepareGraphStorageForCapture(graph, context.get(), stream, "DeepSeek-V4 cold attention"),
                    "cold graph storage preparation failed");
            EXPECT_EQ(partial.gpu_data_ptr() != nullptr, split);
            stage.setGPUStream(stream);
            auto captured = worker.createGraphCapture(stream);
            require(bool(captured), "graph owner missing");
            {
                ScopedBackendGraphCapture scope(worker, *captured, "DeepSeek-V4 cold attention");
                require(scope.begin(), "attention capture begin failed");
                require(stage.execute(context.get()), "attention capture failed");
                scope.finish();
            }
            std::vector<GPUGraphKernelNodeInfo> nodes;
            require(captured->inspectKernelNodes(nodes), "attention kernel inventory failed");
            std::vector<unsigned> grids;
            for (const auto &node : nodes)
            {
                EXPECT_EQ(node.grid_y, 1u);
                EXPECT_EQ(node.grid_z, 1u);
                grids.push_back(node.grid_x);
            }
            std::sort(grids.begin(), grids.end());
            if (split) EXPECT_EQ(grids, (std::vector<unsigned>{groups, groups * kDeepSeekV4SparseAttentionChunks}));
            else if (capacity == 1) EXPECT_EQ(grids, (std::vector<unsigned>{groups}));
            else EXPECT_EQ(grids.size(), 1u);
            require(captured->instantiate(), "attention instantiation failed");
            std::vector<float> result(heads * kDim);
            const auto replay = [&] {
                require(captured->launch(), "attention replay failed");
                require(backend->deviceToHostOnStream(result.data(), output.gpu_data_ptr(),
                    result.size() * sizeof(float), device.ordinal, stream), "attention download failed");
                require(backend->synchronizeStream(stream, device.ordinal), "attention replay join failed");
            };
            replay();
            const auto first = result;
            replay();
            EXPECT_EQ(std::memcmp(first.data(), result.data(), result.size() * sizeof(float)), 0);
            return result;
        };
        const auto paddedPrefill = run(kCapacity, false);
        const auto scalarPrefill = run(1, false);
        EXPECT_EQ(std::memcmp(paddedPrefill.data(), scalarPrefill.data(), scalarPrefill.size() * sizeof(float)), 0);
        const auto decode = run(1, true);
        for (std::size_t i = 0; i < decode.size(); ++i)
            EXPECT_NEAR(decode[i], scalarPrefill[i], 2e-5f * (1.0f + std::abs(scalarPrefill[i])));
    }).get();
}

/** @test The production maximum prefill declaration already has its permanent
 * request-length owner, but not a live chunk or an executable ingress. */
TEST(DeepSeekV4CapturedStages, HopperIngressQuotesOriginalPrefillDeclaration)
{
    const auto device = DeviceId::cuda(0);
    auto *backend = getBackendFor(device);
    ASSERT_TRUE(backend && backend->deviceCount() > device.ordinal);
    const auto &h = cudaHardwareMetadata().at(device.ordinal);
    if (!deepSeekV4SplitIngressSelected(PrefillQueryArithmetic::CountedDenseTensorParallel, h.sm_major, h.sm_minor))
        GTEST_SKIP() << "Hopper ingress member";
    auto context = IDeviceContext::create(device, 1);
    ASSERT_TRUE(context);
    auto &worker = GPUDeviceContextPool::instance().getContext(device);
    for (const bool packed : {false, true}) worker.submitAsync([&, packed] {
        SCOPED_TRACE(packed ? "packed Q-A/Q-B" : "BF16 Q-A/Q-B");
        constexpr int rows = 67, hc = 4, hidden = 64, rank = 32, qWidth = 128, mixWidth = hc * (2 + hc);
        FP32Tensor trunk({rows, hc * hidden}), mixes({rows, mixWidth}), normalized({rows, hidden}),
            post({rows, hc}), comb({rows, hc * hc}), qA({rows, rank}), qB({rows, qWidth}),
            mixW({mixWidth, hc * hidden}), scale({3}), base({mixWidth}), gain({hidden});
        BF16Tensor aW({rank, hidden}), bW({qWidth, rank});
        Q8_0Tensor packedA({rank, hidden}, std::vector<std::uint8_t>(rank * hidden / 32u * sizeof(Q8_0Block)));
        Q8_0Tensor packedB({qWidth, rank}, std::vector<std::uint8_t>(qWidth * rank / 32u * sizeof(Q8_0Block)));
        INT32Tensor lengths({2});
        lengths.mutable_typed_data()[0] = -19;
        lengths.mutable_typed_data()[1] = -31; // No published/live count can be read by the declaration.
        void *stream = ExplicitGPUStream(worker.defaultStream()).get();
        TransferEngine::prepareDeviceInput(&lengths, device, stream);
        const auto *count = static_cast<const std::int32_t *>(lengths.gpu_data_ptr());
        ASSERT_NE(count, nullptr);
        PreparedWeightStore store;
        ComputeGraph graph;
        graph.markWorkspaceDeclaration();
        const auto gemm = [&](const char *name, TensorBase &a, BufferId input, TensorBase &w, TensorBase &out,
            BufferId output, int n, int k, std::uint64_t id) {
            graph.addNode(name, std::make_unique<GEMMStage>(GEMMStage::Params{
                .device_id = device, .A = &a, .B = &w, .C = &out, .m = rows, .n = n, .k = k,
                .a_buffer_id = input, .c_buffer_id = output,
                .prepared_ref = PreparedWeightRef{.binding_id = id, .kind = PreparedWeightKind::CudaInt8PackedGemm,
                    .device = device}, .prepared_store = &store}), device);
        };
        using Stage = DeepSeekV4PrimitiveStage;
        using B = BufferId;
        const StageRows declaredRows{rows, NativeIntInput{device, count, 1}};
        gemm("mixes", trunk, B::HIDDEN_STATE, mixW, mixes, deepseek4::DSV4_HC_MIXES, mixWidth, hc * hidden, 1);
        graph.addNode("normalized", std::make_unique<Stage>(Stage::Params{
            .device_id = device, .rows = declaredRows, .operation = Stage::HCRead{
                .hc = hc, .hidden = hidden, .head = false, .normEps = 1.e-6f, .hcEps = 1.e-6f, .outputEps = 1.e-6f,
                .sinkhornIters = 20, .trunk = {trunk, B::HIDDEN_STATE}, .mixes = {mixes, deepseek4::DSV4_HC_MIXES},
                .scale = ImmutableWeightBinding(scale), .base = ImmutableWeightBinding(base),
                .gain = ImmutableWeightBinding(gain), .output = {normalized, B::NORMALIZED},
                .post = FloatBinding(post, deepseek4::DSV4_HC_POST), .comb = FloatBinding(comb, deepseek4::DSV4_HC_COMB)}}), device);
        gemm("qa", normalized, B::NORMALIZED, packed ? static_cast<TensorBase &>(packedA) : aW,
            qA, deepseek4::DSV4_QR, rank, hidden, 2);
        graph.addNode("qa_norm", std::make_unique<Stage>(Stage::Params{
            .device_id = device, .rows = declaredRows, .operation = Stage::HeadNormRope{
                .heads = 1, .headDim = rank, .normalize = true, .eps = 1.e-6f,
                .rope = {.ropeDim = 0}, .inverse = false, .quant = ActivationQuant::None,
                .data = {qA, deepseek4::DSV4_QR}}}), device);
        gemm("qb", qA, deepseek4::DSV4_QR, packed ? static_cast<TensorBase &>(packedB) : bW,
            qB, deepseek4::DSV4_Q, qWidth, rank, 3);
        graph.addDependency("normalized", "mixes");
        graph.addDependency("qa", "normalized");
        graph.addDependency("qa_norm", "qa");
        graph.addDependency("qb", "qa_norm");
        ForwardInput inv;
        inv.graph_submission_intent = ForwardGraphSubmissionIntent::WorkspaceDeclaration;
        inv.execution_phase = ForwardExecutionPhase::Prefill;
        inv.execution_role = ForwardExecutionRole::MainInference;
        inv.seq_len = rows;
        inv.batch_size = 1;
        inv.device = device;
        inv.sequence_lengths_device = count;
        EXPECT_FALSE(ExactPrefillIngressRows::from(&inv, device, declaredRows, nullptr));
        const GraphComposer composer(graph);
        const auto quote = [&](const ForwardInput &forward) {
            HopperIngressPlan::Formats formats{};
            const auto qp = packed ? HopperIngressWeight::Packed : HopperIngressWeight::BF16;
            const auto add = [&](HopperIngressRole role,HopperIngressWeight w) { formats[static_cast<std::size_t>(role)] = w; };
            add(HopperIngressRole::HCMixer,HopperIngressWeight::FP32);
            add(HopperIngressRole::RawKV,HopperIngressWeight::BF16);
            add(HopperIngressRole::MainQueryA,qp);
            add(HopperIngressRole::MainQueryB,qp);
            declareCountedAttentionIngressWorkspace(graph, forward, composer.ref("normalized"),
                composer.ref("qa"), composer.ref("qa_norm"), composer.ref("qb"), formats, 0);
        };
        auto foreign = inv;
        foreign.sequence_lengths_device = count + 1;
        EXPECT_THROW(quote(foreign), std::invalid_argument);
        foreign = inv;
        foreign.execution_phase = ForwardExecutionPhase::Decode;
        EXPECT_THROW(quote(foreign), std::invalid_argument);
        ASSERT_NO_THROW(quote(inv));
        const auto name = "qb_ingress_split_workspace";
        const auto *n = graph.getNode(name);
        ASSERT_TRUE(n);
        EXPECT_TRUE(graph.isWorkspaceDeclaration());
        EXPECT_TRUE(graph.hasDependency("qb", name));
        const auto *consumer = dynamic_cast<const IWorkspaceConsumer *>(n->stage.get());
        ASSERT_TRUE(consumer);
        const auto workspace = consumer->getWorkspaceRequirements(1, 1, 1);
        ASSERT_EQ(workspace.buffers.size(), 1u);
        const auto &bank = workspace.buffers.front();
        EXPECT_EQ(bank.name, kPrefillIngressSplitBank);
        EXPECT_EQ(bank.size_bytes, prefillIngressSplitLayout(rows, hc * hidden, hidden, rank, mixWidth).bytes());
        EXPECT_EQ(bank.alignment, kIngressSplitAlignment);
        EXPECT_EQ(bank.regime, WorkspaceExecutionRegime::PrefillOnly);
        EXPECT_THROW(n->stage->execute(context.get()), std::logic_error);
    }).get();
}
