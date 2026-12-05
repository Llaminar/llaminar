/**
 * @file Test__DeepSeekV4DeviceVisionTower.cpp
 * @brief CUDA DeepSeek-V4 vision tower versus the host tower and the PyTorch reference.
 *
 * The device tower (BF16 weights and GEMM inputs, FP32 accumulation, residual
 * and norms) is compared layer by layer with the host FP32 tower holding the
 * same BF16-exact weights, and its final rows with the golden rows of
 * python/reference/deepseek4_vision.py:
 *  - GoldenTowerLayersMatchHostAndReference: the golden synthetic tower
 *    (ViT 16 x 2 heads, 2 blocks) on its four golden grids;
 *  - WideTowerAcrossAttentionTilesMatchesHost: ViT 64 x 4 heads on a 24 x 25
 *    grid (600 patches, two 512-row attention tiles) and a 1 x 1 image;
 *  - RootedPeerAdmissionPublishesOnlyLiveRowsToEveryMember: dense TP rooted
 *    publication (one tower on cuda:0, one NCCL broadcast of the live rows).
 *  - AdmissionWritesTheBankOnTheAdmissionStream: the production request-
 *    admission body (admitPromptEmbeddingBankOnStream) encodes two images
 *    into a real device bank, then a text request clears the map and a third
 *    image request replaces the rows; the bank equals the host-tower bank.
 * Tolerances are relative RMS errors (sqrt(sum (a-b)^2 / sum b^2)) measured on
 * GB10; see the constants below.
 */
#include "backends/BackendManager.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/GlobalDeviceAddress.h"
#include "collective/ILocalTPContext.h"
#include "execution/PromptEmbeddingAdmission.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "models/deepseek4/DeepSeekV4DeviceVisionTower.h"
#include "models/deepseek4/DeepSeekV4PromptImages.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "unit/models/deepseek4/DeepSeekV4VisionTestTower.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::deepseek4;
using namespace llaminar2::test::dsv4;

namespace
{
/*
 * Tolerances (relative RMS), set from GB10 measurements on this suite:
 *  - FP32 residual after each block: measured <= 2.7e-4. BF16 rounding of
 *    each GEMM input (unit roundoff 2^-9 = 1.95e-3) is damped by the residual
 *    stream; 1e-3 keeps ~4x margin.
 *  - BF16 final-norm output and aligner rows: measured <= 2.25e-3, i.e. about
 *    one BF16 half-ulp, as expected for values rounded to BF16 once; 5e-3.
 *  - Rows vs the PyTorch FP32 reference (unrounded weights, so BF16 weight
 *    rounding adds): measured <= 4.9e-3; 1e-2.
 * Real-model depth (32 blocks, width 1024) is not covered by these fixtures;
 * see the lane report for the real-mmproj experiment.
 */
constexpr double kResidualTolerance = 1e-3;
constexpr double kLayerTolerance = 5e-3;
constexpr double kReferenceTolerance = 1e-2;

/** @return max |a - b| / max |b| (normalized worst element). */
double normalizedMaxAbs(const std::vector<float> &a, const std::vector<float> &b)
{
    double err = 0.0, ref = 0.0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
    {
        err = std::max(err, std::abs(static_cast<double>(a[i]) - b[i]));
        ref = std::max(ref, std::abs(static_cast<double>(b[i])));
    }
    return ref > 0 ? err / ref : err;
}

double relativeRms(const std::vector<float> &a, const std::vector<float> &b)
{
    EXPECT_EQ(a.size(), b.size());
    double err = 0.0, ref = 0.0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
    {
        const double d = static_cast<double>(a[i]) - b[i];
        err += d * d;
        ref += static_cast<double>(b[i]) * b[i];
    }
    return ref > 0 ? std::sqrt(err / ref) : std::sqrt(err);
}

/** @brief Round every matrix to BF16 so host and device hold identical weights. */
std::map<std::string, VisionHostTensor> bf16Matrices(std::map<std::string, VisionHostTensor> t)
{
    for (auto &[name, tensor] : t)
        if (tensor.shape.size() >= 2)
            for (auto &v : tensor.data) v = bf16(v);
    return t;
}

/** @brief A synthetic tower of any width with the generator's tensor names and scales. */
std::map<std::string, VisionHostTensor> syntheticTower(std::size_t D, std::size_t I, std::size_t T, int layers)
{
    constexpr std::size_t P = 14, R = 3;
    std::map<std::string, std::pair<std::vector<std::size_t>, float>> specs{
        {"v.patch_embd.weight", {{P, P, 3, D}, 0.04f}}, {"v.patch_embd.bias", {{D}, 0.1f}},
        {"v.post_ln.weight", {{D}, 0.5f}}, {"mm.1.weight", {{D * R * R, T}, 0.03f}}, {"mm.1.bias", {{T}, 0.1f}},
        {"mm.2.weight", {{T, T}, 0.1f}}, {"mm.2.bias", {{T}, 0.1f}}, {"v.token_embd.img_start", {{T}, 1.0f}},
        {"v.token_embd.img_pad", {{T}, 1.0f}}, {"v.image_newline", {{T}, 1.0f}}, {"v.token_embd.img_end", {{T}, 1.0f}}};
    for (int l = 0; l < layers; ++l)
    {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        specs[p + "ln1.weight"] = {{D}, 0.5f};
        specs[p + "attn_qkv.weight"] = {{D, 3 * D}, 0.12f};
        specs[p + "attn_qkv.bias"] = {{3 * D}, 0.1f};
        specs[p + "attn_out.weight"] = {{D, D}, 0.12f};
        specs[p + "attn_out.bias"] = {{D}, 0.1f};
        specs[p + "ln2.weight"] = {{D}, 0.5f};
        specs[p + "ffn_gate.weight"] = {{D, I}, 0.12f};
        specs[p + "ffn_up.weight"] = {{D, I}, 0.12f};
        specs[p + "ffn_down.weight"] = {{I, D}, 0.1f};
    }
    std::map<std::string, VisionHostTensor> out;
    std::int64_t seed = 300;
    for (const auto &[name, spec] : specs)
    {
        VisionHostTensor t;
        t.shape = spec.first;
        std::size_t n = 1;
        for (const auto d : t.shape) n *= d;
        t.data = synth(seed++, n, spec.second);
        if (name.ends_with("ln1.weight") || name.ends_with("ln2.weight") || name == "v.post_ln.weight")
            for (auto &v : t.data) v += 1.0f;
        out.emplace(name, std::move(t));
    }
    return out;
}

PreparedImage preparedImage(int vit_h, int vit_w, std::int64_t seed)
{
    PreparedImage img;
    img.vit_h = vit_h;
    img.vit_w = vit_w;
    img.llm_h = (vit_h + 2) / 3;
    img.llm_w = (vit_w + 2) / 3;
    img.patches = syntheticPatches(vit_h, vit_w, seed);
    buildImageBlock(img.llm_h, img.llm_w, img.block, img.perm);
    return img;
}

PromptImagePatches devicePatches(const PreparedImage &img)
{
    PromptImagePatches p;
    p.vit_h = img.vit_h;
    p.vit_w = img.vit_w;
    p.llm_h = img.llm_h;
    p.llm_w = img.llm_w;
    p.patches = img.patches;
    p.perm = img.perm;
    return p;
}

/** @brief One CUDA device, its rank authority admitting exactly the tower, and a test stream. */
class DeepSeekV4DeviceVisionTowerCUDA : public ::testing::Test
{
protected:
    void SetUp() override
    {
        backend_ = getBackendFor(device_);
        if (!backend_ || backend_->deviceCount() <= device_.ordinal) GTEST_FAIL() << "CUDA suite requires a CUDA device";
        context_ = IDeviceContext::create(device_, 1);
        ASSERT_TRUE(context_);
        ASSERT_EQ(cudaSetDevice(device_.ordinal), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), cudaSuccess);
    }
    void TearDown() override
    {
        if (stream_)
        {
            EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            cudaStreamDestroy(stream_);
        }
    }

    /** @brief Admit and create the device tower for a host tower's geometry. */
    std::shared_ptr<const DeepSeekV4DeviceVisionTower> towerFor(const DeepSeekV4VisionEncoder &host)
    {
        const auto bytes = VisionDeviceTowerLayout::plan(host.geometry()).totalBytes();
        PhysicalMemoryPlanBuilder plan;
        plan.add(PhysicalMemoryResource{.world_rank = 0, .device = device_, .total_bytes = bytes,
                                        .admission_available_bytes = bytes},
                 PhysicalMemoryOwner::VisionDeviceTower, bytes);
        memory_ = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        auto tower = DeepSeekV4DeviceVisionTower::create(host, device_, *memory_);
        EXPECT_EQ(tower->claimedBytes(), bytes);
        EXPECT_EQ(memory_->claimedBytes(device_, PhysicalMemoryOwner::VisionDeviceTower,
                                        PhysicalMemoryMaterializationKind::NewAllocation),
                  bytes);
        return tower;
    }

    /** @brief Device layer trace in host-trace order (blocks, final norm, rows). */
    std::vector<std::vector<float>> trace(const DeepSeekV4DeviceVisionTower &tower, const PreparedImage &img)
    {
        std::vector<std::vector<float>> layers;
        tower.encodeImageWithObserver(devicePatches(img), stream_, [&](const void *src, std::size_t count, bool is_bf16) {
            std::vector<float> host(count);
            if (is_bf16)
            {
                std::vector<std::uint16_t> bits(count);
                ASSERT_EQ(cudaMemcpyAsync(bits.data(), src, count * 2, cudaMemcpyDeviceToHost, stream_), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
                for (std::size_t i = 0; i < count; ++i)
                {
                    const std::uint32_t u = static_cast<std::uint32_t>(bits[i]) << 16;
                    std::memcpy(&host[i], &u, sizeof(float));
                }
            }
            else
            {
                ASSERT_EQ(cudaMemcpyAsync(host.data(), src, count * 4, cudaMemcpyDeviceToHost, stream_), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
            }
            layers.push_back(std::move(host));
        });
        EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        return layers;
    }

    /** @brief Compare every layer; returns the final rows' error. */
    double compareLayers(const DeepSeekV4DeviceVisionTower &tower, const DeepSeekV4VisionEncoder &host,
                         const PreparedImage &img)
    {
        std::vector<std::vector<float>> expected;
        (void)host.encode(img, &expected);
        const auto actual = trace(tower, img);
        EXPECT_EQ(actual.size(), expected.size());
        double last = 0.0;
        for (std::size_t i = 0; i < std::min(actual.size(), expected.size()); ++i)
        {
            last = relativeRms(actual[i], expected[i]);
            std::cout << "[DeviceVisionTower] " << img.vit_h << "x" << img.vit_w << " layer " << i
                      << " relative RMS " << last << " normalized max abs "
                      << normalizedMaxAbs(actual[i], expected[i]) << std::endl;
            // The trace holds the residual after each block, then the BF16
            // final norm and the aligner rows.
            const bool residual = i + 2 < expected.size();
            EXPECT_LT(last, residual ? kResidualTolerance : kLayerTolerance) << "layer " << i << " of "
                                                                             << expected.size();
        }
        return last;
    }

    DeviceId device_ = DeviceId::cuda(0);
    IBackend *backend_ = nullptr;
    std::unique_ptr<IDeviceContext> context_;
    std::shared_ptr<PhysicalMemoryAuthority> memory_;
    cudaStream_t stream_ = nullptr;
};
} // namespace

/** @test Golden tower: every layer within tolerance of the host tower; rows within tolerance of PyTorch. */
TEST_F(DeepSeekV4DeviceVisionTowerCUDA, GoldenTowerLayersMatchHostAndReference)
{
    const auto golden = nlohmann::json::parse(kVisionEncoderGolden);
    DeepSeekV4VisionEncoder host(bf16Matrices(tensors(golden)), VisionPreprocessConfig{}, golden["layers"],
                                 golden["heads"]);
    const auto tower = towerFor(host);
    for (const auto &c : golden["cases"])
    {
        const auto img = preparedImage(c["vit_h"], c["vit_w"], 1000 + c["vit_h"].get<int>() * 10 + c["vit_w"].get<int>());
        SCOPED_TRACE(std::to_string(img.vit_h) + "x" + std::to_string(img.vit_w));
        compareLayers(*tower, host, img);
        const auto rows = trace(*tower, img).back();
        const double reference = relativeRms(rows, c["rows"].get<std::vector<float>>());
        std::cout << "[DeviceVisionTower] " << img.vit_h << "x" << img.vit_w << " vs PyTorch reference relative RMS "
                  << reference << " normalized max abs "
                  << normalizedMaxAbs(rows, c["rows"].get<std::vector<float>>()) << std::endl;
        EXPECT_LT(reference, kReferenceTolerance);
    }
}

/** @test A wider tower across two attention tiles and the 1x1 image stays within the layer tolerance. */
TEST_F(DeepSeekV4DeviceVisionTowerCUDA, WideTowerAcrossAttentionTilesMatchesHost)
{
    DeepSeekV4VisionEncoder host(bf16Matrices(syntheticTower(64, 96, 48, 2)), VisionPreprocessConfig{}, 2, 4);
    const auto tower = towerFor(host);
    ASSERT_LT(tower->layout().attention_rows, 24 * 25);
    for (const auto &[h, w] : std::vector<std::pair<int, int>>{{24, 25}, {1, 1}, {4, 11}})
    {
        SCOPED_TRACE(std::to_string(h) + "x" + std::to_string(w));
        compareLayers(*tower, host, preparedImage(h, w, 7 * h + w));
    }
}

/**
 * @test The production admission body encodes device rows into a real bank on
 * the admission stream: image -> text -> image, every bank equal to the host bank.
 */
TEST_F(DeepSeekV4DeviceVisionTowerCUDA, AdmissionWritesTheBankOnTheAdmissionStream)
{
    const auto golden = nlohmann::json::parse(kVisionEncoderGolden);
    DeepSeekV4VisionEncoder host(bf16Matrices(tensors(golden)), VisionPreprocessConfig{}, golden["layers"],
                                 golden["heads"]);
    const auto tower = towerFor(host);
    const int T = host.textDim();
    const std::size_t bank_rows = 64, map_rows = 256;
    auto rows_root = std::make_unique<FP32Tensor>(std::vector<std::size_t>{bank_rows, std::size_t(T)});
    auto map_root = std::make_unique<INT32Tensor>(std::vector<std::size_t>{map_rows});
    TransferEngine::allocateDeviceStorage(rows_root.get(), device_);
    TransferEngine::allocateDeviceStorage(map_root.get(), device_);
    ASSERT_EQ(cudaMemsetAsync(map_root->gpu_data_ptr(), 0, map_rows * sizeof(std::int32_t), stream_), cudaSuccess);
    const PromptEmbeddingDeviceBank bank{.rows = rows_root.get(), .map = map_root.get(), .width = T};
    const PromptEmbeddingBankGeometry geometry{.width = T, .row_capacity = bank_rows, .map_capacity = map_rows};
    std::array<const std::vector<float> *, kImageSentinelCount> sentinels{};
    for (int s = 0; s < kImageSentinelCount; ++s)
        sentinels[s] = &host.sentinel(static_cast<ImageSentinel>(s) == ImageSentinel::Image ? ImageSentinel::Pad
                                                                                             : static_cast<ImageSentinel>(s));
    PromptEmbeddingStaging staging;
    const auto download = [&](std::vector<float> &rows, std::vector<std::int32_t> &map) {
        rows.resize(bank_rows * T);
        map.resize(map_rows);
        ASSERT_EQ(cudaMemcpyAsync(rows.data(), rows_root->gpu_data_ptr(), rows.size() * 4, cudaMemcpyDeviceToHost,
                                  stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(map.data(), map_root->gpu_data_ptr(), map.size() * 4, cudaMemcpyDeviceToHost, stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
    };
    const auto imageRequest = [&](std::vector<std::pair<int, int>> grids, std::int64_t seed) {
        std::vector<std::int32_t> tokens{7};
        std::vector<PreparedImage> images;
        std::vector<std::vector<float>> encoded;
        for (const auto &[h, w] : grids)
        {
            tokens.insert(tokens.end(), {kImagePlaceholderToken, 9});
            images.push_back(preparedImage(h, w, seed++));
            encoded.push_back(host.encode(images.back()));
        }
        auto expected = DeepSeekV4PromptImageEncoder::expandPrepared(tokens, images, encoded, sentinels, T);
        auto device = DeepSeekV4PromptImageEncoder::expandForDevice(tokens, std::move(images), tower);
        EXPECT_EQ(device.tokens, expected.tokens);
        ASSERT_TRUE(staging.stage(device.rows, geometry));
        ASSERT_TRUE(admitPromptEmbeddingBankOnStream(staging, bank, *backend_, device_, stream_));
        EXPECT_FALSE(staging.pending());
        std::vector<float> rows;
        std::vector<std::int32_t> map;
        download(rows, map);
        const auto &want = expected.rows->position_rows;
        EXPECT_EQ(std::vector<std::int32_t>(map.begin(), map.begin() + want.size()), want);
        EXPECT_TRUE(std::all_of(map.begin() + want.size(), map.end(), [](auto v) { return v == 0; }));
        // Learned rows are copied exactly; image rows are within the layer tolerance.
        const std::size_t learned = kImageSentinelCount * T;
        EXPECT_EQ(std::vector<float>(rows.begin(), rows.begin() + learned),
                  std::vector<float>(expected.rows->rows.begin(), expected.rows->rows.begin() + learned));
        const std::vector<float> image_rows(rows.begin() + learned, rows.begin() + expected.rows->rows.size());
        const std::vector<float> host_rows(expected.rows->rows.begin() + learned, expected.rows->rows.end());
        EXPECT_LT(relativeRms(image_rows, host_rows), kLayerTolerance);
    };
    imageRequest({{5, 4}, {7, 2}}, 41);
    // Text request: clears every named position, writes no rows.
    ASSERT_TRUE(staging.stage(nullptr, geometry));
    ASSERT_TRUE(admitPromptEmbeddingBankOnStream(staging, bank, *backend_, device_, stream_));
    std::vector<float> rows;
    std::vector<std::int32_t> map;
    download(rows, map);
    EXPECT_TRUE(std::all_of(map.begin(), map.end(), [](auto v) { return v == 0; }));
    imageRequest({{3, 3}}, 77);
}

/**
 * @test Dense TP rooted publication through the production admission body.
 *
 * The original continuation member (cuda:0) owns the only tower. Both members
 * run admitPromptEmbeddingBankOnStream concurrently on their own exact
 * streams over one native NCCL communicator: the root encodes once, then one
 * rooted broadcast carries exactly rowCount * width FP32 values. Consumer
 * bytes beyond the live rows keep a poison pattern (no capacity transfer);
 * a following text request (also a full warm restore) only clears each map
 * and enters no collective; a smaller image after a larger one republishes
 * only its own rows; repeated replay stays byte-identical to the root bank.
 */
TEST_F(DeepSeekV4DeviceVisionTowerCUDA, RootedPeerAdmissionPublishesOnlyLiveRowsToEveryMember)
{
    int devices = 0;
    ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
    // CTest admits this case only on hosts declaring two physical CUDA cards.
    ASSERT_GE(devices, 2) << "Rooted TP publication requires two physical CUDA members";
    const auto golden = nlohmann::json::parse(kVisionEncoderGolden);
    DeepSeekV4VisionEncoder host(bf16Matrices(tensors(golden)), VisionPreprocessConfig{}, golden["layers"],
                                 golden["heads"]);
    const auto tower = towerFor(host);
    ASSERT_EQ(tower->device(), DeviceId::cuda(0));
    auto context = createLocalTPContext({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)}, {},
                                        CollectiveBackendType::NCCL);
    ASSERT_NE(context, nullptr);
    const int T = host.textDim();
    constexpr std::size_t bank_rows = 64, map_rows = 256;
    constexpr int members = 2;
    struct Member
    {
        DeviceId device;
        cudaStream_t stream = nullptr;
        std::unique_ptr<FP32Tensor> rows;
        std::unique_ptr<INT32Tensor> map;
        PromptEmbeddingStaging staging;
    };
    std::array<Member, members> member;
    for (int m = 0; m < members; ++m)
    {
        auto &x = member[static_cast<std::size_t>(m)];
        x.device = DeviceId::cuda(m);
        ASSERT_EQ(cudaSetDevice(m), cudaSuccess);
        if (m == 0) x.stream = stream_;
        else ASSERT_EQ(cudaStreamCreateWithFlags(&x.stream, cudaStreamNonBlocking), cudaSuccess);
        x.rows = std::make_unique<FP32Tensor>(std::vector<std::size_t>{bank_rows, std::size_t(T)});
        x.map = std::make_unique<INT32Tensor>(std::vector<std::size_t>{map_rows});
        TransferEngine::allocateDeviceStorage(x.rows.get(), x.device);
        TransferEngine::allocateDeviceStorage(x.map.get(), x.device);
        ASSERT_EQ(cudaMemsetAsync(x.rows->gpu_data_ptr(), 0x7f, bank_rows * T * sizeof(float), x.stream), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(x.map->gpu_data_ptr(), 0, map_rows * sizeof(std::int32_t), x.stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(x.stream), cudaSuccess);
    }
    const PromptEmbeddingBankGeometry geometry{.width = T, .row_capacity = bank_rows, .map_capacity = map_rows};
    const auto bankOf = [&](int m) {
        auto &x = member[static_cast<std::size_t>(m)];
        return PromptEmbeddingDeviceBank{.rows = x.rows.get(), .map = x.map.get(), .width = T,
            .peer = PromptEmbeddingPeerRoute{.context = context.get(), .participant = m, .participants = members,
                .root = 0, .root_device = DeviceId::cuda(0), .device = x.device}};
    };
    const auto download = [&](int m, std::vector<float> &rows, std::vector<std::int32_t> &map) {
        auto &x = member[static_cast<std::size_t>(m)];
        ASSERT_EQ(cudaSetDevice(m), cudaSuccess);
        rows.resize(bank_rows * T);
        map.resize(map_rows);
        ASSERT_EQ(cudaMemcpyAsync(rows.data(), x.rows->gpu_data_ptr(), rows.size() * 4, cudaMemcpyDeviceToHost,
                                  x.stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(map.data(), x.map->gpu_data_ptr(), map.size() * 4, cudaMemcpyDeviceToHost, x.stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(x.stream), cudaSuccess);
    };
    // Every member admits concurrently on its own worker, as TP participants do.
    const auto admitAll = [&](std::shared_ptr<const PromptEmbeddingRows> rows) {
        std::array<bool, members> ok{};
        for (auto &x : member) ASSERT_TRUE(x.staging.stage(rows, geometry));
        std::vector<std::thread> workers;
        for (int m = 0; m < members; ++m)
            workers.emplace_back([&, m] {
                auto &x = member[static_cast<std::size_t>(m)];
                if (cudaSetDevice(m) != cudaSuccess) return;
                ok[static_cast<std::size_t>(m)] =
                    admitPromptEmbeddingBankOnStream(x.staging, bankOf(m), *backend_, x.device, x.stream);
            });
        for (auto &worker : workers) worker.join();
        for (int m = 0; m < members; ++m) EXPECT_TRUE(ok[static_cast<std::size_t>(m)]) << m;
        for (int m = 0; m < members; ++m)
        {
            ASSERT_EQ(cudaSetDevice(m), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(member[static_cast<std::size_t>(m)].stream), cudaSuccess);
        }
    };
    const auto imageRows = [&](std::vector<std::pair<int, int>> grids, std::int64_t seed) {
        std::vector<std::int32_t> tokens{7};
        std::vector<PreparedImage> images;
        for (const auto &[h, w] : grids)
        {
            tokens.insert(tokens.end(), {kImagePlaceholderToken, 9});
            images.push_back(preparedImage(h, w, seed++));
        }
        return DeepSeekV4PromptImageEncoder::expandForDevice(tokens, std::move(images), tower).rows;
    };
    const auto requireMembersEqualRoot = [&](const PromptEmbeddingRows &request, std::size_t poisonedFrom) {
        std::vector<float> rootRows, rows;
        std::vector<std::int32_t> rootMap, map;
        download(0, rootRows, rootMap);
        const std::size_t live = request.rowCount() * static_cast<std::size_t>(T);
        for (int m = 1; m < members; ++m)
        {
            download(m, rows, map);
            EXPECT_EQ(0, std::memcmp(rows.data(), rootRows.data(), live * sizeof(float))) << "member " << m;
            EXPECT_EQ(map, rootMap) << "member " << m;
            // No byte past the live extent was ever sent to this member.
            for (std::size_t i = std::max(live, poisonedFrom); i < rows.size(); ++i)
            {
                std::uint32_t bits;
                std::memcpy(&bits, &rows[i], sizeof(bits));
                ASSERT_EQ(bits, 0x7f7f7f7fu) << "member " << m << " element " << i;
            }
        }
        EXPECT_EQ(std::vector<std::int32_t>(rootMap.begin(), rootMap.begin() + request.position_rows.size()),
                  request.position_rows);
    };

    const auto large = imageRows({{5, 4}, {7, 2}}, 41);
    admitAll(large);
    requireMembersEqualRoot(*large, 0);
    const std::size_t largeLive = large->rowCount() * static_cast<std::size_t>(T);

    // Text (and full warm restore): map cleared everywhere, rows untouched, no collective.
    std::vector<float> before;
    std::vector<std::int32_t> map;
    download(1, before, map);
    admitAll(nullptr);
    for (int m = 0; m < members; ++m)
    {
        std::vector<float> rows;
        download(m, rows, map);
        EXPECT_TRUE(std::all_of(map.begin(), map.end(), [](auto v) { return v == 0; })) << m;
        if (m == 1) EXPECT_EQ(0, std::memcmp(rows.data(), before.data(), rows.size() * sizeof(float)));
    }

    // A smaller image republishes only its own live rows; replay is stable.
    const auto small = imageRows({{3, 3}}, 77);
    ASSERT_LT(small->rowCount(), large->rowCount());
    for (int replay = 0; replay < 3; ++replay)
    {
        admitAll(small);
        requireMembersEqualRoot(*small, largeLive);
        std::vector<float> rows;
        download(1, rows, map);
        EXPECT_EQ(0, std::memcmp(rows.data() + small->rowCount() * T, before.data() + small->rowCount() * T,
                                 (largeLive - small->rowCount() * T) * sizeof(float)))
            << "rows between the small and the large extent are not retransmitted";
    }
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(member[1].stream), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
}
