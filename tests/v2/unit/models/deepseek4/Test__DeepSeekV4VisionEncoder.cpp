/**
 * @file Test__DeepSeekV4VisionEncoder.cpp
 * @brief Host vision tower equals the reference (official vision.py math) on synthetic weights.
 *
 * scripts/deepseek4/make_vision_encoder_golden.py builds a small tower
 * (ViT width 16, 2 heads, 2 blocks, text width 32) from the integer hash
 * below and records python/reference/deepseek4_vision.py outputs; this test
 * builds identical tensors and compares the block-ordered rows. Grids cover
 * aligner padding in both directions and the 1x1 image.
 *
 * The DeviceVisionTower* tests cover the device-free half of the CUDA tower:
 * placement policy, the admitted byte layout, the metadata demand applied to
 * PhysicalMemoryAuthority, and the device-produced prompt payload (bank layout
 * identical to the host rows, content-bound prefix keys).
 */
#include "execution/runner/OrchestrationRunner.h"
#include "models/deepseek4/DeepSeekV4DeviceVisionTower.h"
#include "models/deepseek4/DeepSeekV4PromptImages.h"
#include "models/deepseek4/DeepSeekV4VisionEncoder.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "mocks/MockMPIContext.h"
#include "unit/models/deepseek4/DeepSeekV4VisionTestTower.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

using namespace llaminar2;
using namespace llaminar2::deepseek4;
using namespace llaminar2::test::dsv4;


/** @test Rows and sentinel vectors match the reference within FP32 BLAS reassociation. */
TEST(DeepSeekV4VisionEncoder, MatchesReferenceOnSyntheticTower)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    DeepSeekV4VisionEncoder encoder(tensors(golden), VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    ASSERT_EQ(encoder.textDim(), golden["text_dim"].get<int>());
    for (const auto &c : golden["cases"])
    {
        PreparedImage img;
        img.vit_h = c["vit_h"];
        img.vit_w = c["vit_w"];
        img.llm_h = (img.vit_h + 2) / 3;
        img.llm_w = (img.vit_w + 2) / 3;
        SCOPED_TRACE(std::to_string(img.vit_h) + "x" + std::to_string(img.vit_w));
        img.patches = synth(1000 + img.vit_h * 10 + img.vit_w, static_cast<std::size_t>(img.vit_h) * img.vit_w * 588, 1.0f);
        for (auto &v : img.patches) v = bf16(v);
        buildImageBlock(img.llm_h, img.llm_w, img.block, img.perm);
        const auto rows = encoder.encode(img);
        const auto expected = c["rows"].get<std::vector<float>>();
        ASSERT_EQ(rows.size(), expected.size());
        double err = 0.0, ref = 0.0;
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            err += (rows[i] - expected[i]) * static_cast<double>(rows[i] - expected[i]);
            ref += expected[i] * static_cast<double>(expected[i]);
        }
        EXPECT_LT(std::sqrt(err / ref), 1e-5);
    }
    const auto sentinels = golden["sentinels"];
    for (const auto role : {ImageSentinel::Start, ImageSentinel::Pad, ImageSentinel::NewLine, ImageSentinel::End})
        EXPECT_EQ(encoder.sentinel(role), sentinels[static_cast<int>(role)].get<std::vector<float>>());
    EXPECT_THROW(encoder.sentinel(ImageSentinel::Image), std::invalid_argument);
}

/**
 * @test Unsloth's published mmproj stores separate attn_q/attn_k/attn_v; the
 * real file failed to load because only the fused attn_qkv was accepted. A
 * split tower must encode bit-identically to the fused one.
 */
TEST(DeepSeekV4VisionEncoder, SplitQKVProjectorEncodesIdenticallyToFused)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    const std::size_t D = golden["dim"].get<std::size_t>();
    auto split = tensors(golden);
    for (int layer = 0; layer < golden["layers"].get<int>(); ++layer)
    {
        const std::string pre = "v.blk." + std::to_string(layer) + ".";
        const auto w = split.at(pre + "attn_qkv.weight");
        const auto b = split.at(pre + "attn_qkv.bias");
        split.erase(pre + "attn_qkv.weight");
        split.erase(pre + "attn_qkv.bias");
        const char *parts[] = {"attn_q", "attn_k", "attn_v"};
        for (std::size_t part = 0; part < 3; ++part)
        {
            VisionHostTensor pw, pb;
            pw.shape = {D, D};
            pw.data.assign(w.data.begin() + part * D * D, w.data.begin() + (part + 1) * D * D);
            pb.shape = {D};
            pb.data.assign(b.data.begin() + part * D, b.data.begin() + (part + 1) * D);
            split.emplace(pre + parts[part] + ".weight", std::move(pw));
            split.emplace(pre + parts[part] + ".bias", std::move(pb));
        }
    }
    DeepSeekV4VisionEncoder fused(tensors(golden), VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    DeepSeekV4VisionEncoder separate(std::move(split), VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    EXPECT_EQ(separate.weightBytes(), fused.weightBytes());
    // Admission prices sizes; the split assembly must not leave growth slack.
    EXPECT_EQ(separate.physicalWeightBytes(), separate.weightBytes());
    EXPECT_EQ(fused.physicalWeightBytes(), fused.weightBytes());
    const auto &c = golden["cases"][0];
    PreparedImage img;
    img.vit_h = c["vit_h"];
    img.vit_w = c["vit_w"];
    img.llm_h = (img.vit_h + 2) / 3;
    img.llm_w = (img.vit_w + 2) / 3;
    img.patches = synth(1000 + img.vit_h * 10 + img.vit_w, static_cast<std::size_t>(img.vit_h) * img.vit_w * 588, 1.0f);
    for (auto &v : img.patches) v = bf16(v);
    buildImageBlock(img.llm_h, img.llm_w, img.block, img.perm);
    EXPECT_EQ(separate.encode(img), fused.encode(img));

    // A missing split part is still rejected.
    auto missing = tensors(golden);
    missing.erase("v.blk.0.attn_qkv.weight");
    EXPECT_THROW(DeepSeekV4VisionEncoder(missing, VisionPreprocessConfig{}, golden["layers"], golden["heads"]),
                 std::invalid_argument);
}

/** @test Missing or mis-shaped tensors are rejected at construction. */
TEST(DeepSeekV4VisionEncoder, RejectsInconsistentProjector)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    auto t = tensors(golden);
    t.erase("v.blk.1.attn_out.bias");
    EXPECT_THROW(DeepSeekV4VisionEncoder(t, VisionPreprocessConfig{}, 2, 2), std::invalid_argument);
    t = tensors(golden);
    t["mm.2.bias"].shape = {31};
    EXPECT_THROW(DeepSeekV4VisionEncoder(t, VisionPreprocessConfig{}, 2, 2), std::invalid_argument);
}


/**
 * @test A projector file loads to the same tower as the in-memory tensors.
 * @details Regression: the GGUF loader swaps only 2D dimensions, so the 4D
 * patch embedding must keep its ggml order (a full reversal broke --mmproj).
 */
TEST(DeepSeekV4VisionEncoder, MmprojFileLoadsTheSameTower)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    const auto t = tensors(golden);
    char pattern[] = "/tmp/dsv4-mmproj-XXXXXX";
    const int fd = ::mkstemp(pattern);
    ASSERT_GE(fd, 0);
    ::close(fd);
    const std::string path = pattern;
    writeMmproj(path, t, golden["layers"], golden["heads"]);
    test::MockMPIContext mpi;
    std::unique_ptr<DeepSeekV4VisionEncoder> loaded;
    EXPECT_NO_THROW(loaded = DeepSeekV4VisionEncoder::load(path, mpi, golden["text_dim"].get<int>()));
    EXPECT_THROW(DeepSeekV4VisionEncoder::load(path, mpi, golden["text_dim"].get<int>() + 1), std::invalid_argument);
    ::unlink(path.c_str());
    ASSERT_TRUE(loaded);
    DeepSeekV4VisionEncoder direct(t, VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    PreparedImage img;
    img.vit_h = 4;
    img.vit_w = 5;
    img.llm_h = 2;
    img.llm_w = 2;
    img.patches = synth(77, static_cast<std::size_t>(img.vit_h) * img.vit_w * 588, 1.0f);
    buildImageBlock(img.llm_h, img.llm_w, img.block, img.perm);
    EXPECT_EQ(loaded->encode(img), direct.encode(img));
    EXPECT_EQ(loaded->sentinel(ImageSentinel::End), direct.sentinel(ImageSentinel::End));
}

/** @test The metadata-only admission counters equal the loaded tower exactly.
 * Regression: the host vision tower was loaded after runner admission with
 * only a log line; its FP32 weights and per-request workspace are now priced
 * by the same header-only counters the physical-memory envelope admits. */
TEST(DeepSeekV4VisionEncoder, MmprojAdmissionBytesMatchLoadedTower)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    const auto t = tensors(golden);
    char pattern[] = "/tmp/dsv4-mmproj-XXXXXX";
    const int fd = ::mkstemp(pattern);
    ASSERT_GE(fd, 0);
    ::close(fd);
    const std::string path = pattern;
    writeMmproj(path, t, golden["layers"], golden["heads"]);
    test::MockMPIContext mpi;
    const std::size_t weights =
        DeepSeekV4VisionEncoder::mmprojHostWeightBytes(path, mpi);
    const std::size_t workspace =
        visionTowerWorkspaceBytes(path, mpi, golden["text_dim"].get<int>());
    std::unique_ptr<DeepSeekV4VisionEncoder> loaded;
    ASSERT_NO_THROW(loaded = DeepSeekV4VisionEncoder::load(path, mpi, golden["text_dim"].get<int>()));
    ::unlink(path.c_str());
    ASSERT_TRUE(loaded);
    EXPECT_EQ(weights, loaded->weightBytes());
    EXPECT_EQ(workspace, loaded->encodeWorkspaceBytes());
    EXPECT_GT(weights, 0u);
    EXPECT_GT(workspace, 0u);
}

/**
 * @test A BF16 mmproj keeps its matrices 16-bit, prices them exactly, and
 * encodes identically to the FP32 tower holding the same (BF16-exact) values.
 * Regression: the tower widened every matrix to FP32 (2x the file) while
 * admission priced the BF16 file bytes, under-admitting ~0.93 GB on the real
 * projector; the workspace formula also counted floats as bytes.
 */
TEST(DeepSeekV4VisionEncoder, BF16MmprojStaysHalfPrecisionAndEncodesExactly)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    auto t = tensors(golden);
    for (auto &[name, tensor] : t)
        if (tensor.shape.size() >= 2)
            for (auto &v : tensor.data) v = bf16(v);
    char pattern[] = "/tmp/dsv4-mmproj-bf16-XXXXXX";
    const int fd = ::mkstemp(pattern);
    ASSERT_GE(fd, 0);
    ::close(fd);
    const std::string path = pattern;
    writeMmproj(path, t, golden["layers"], golden["heads"], /*bf16_matrices=*/true);
    test::MockMPIContext mpi;
    const std::size_t weights = DeepSeekV4VisionEncoder::mmprojHostWeightBytes(path, mpi);
    const std::size_t workspace = visionTowerWorkspaceBytes(path, mpi, golden["text_dim"].get<int>());
    std::unique_ptr<DeepSeekV4VisionEncoder> loaded;
    ASSERT_NO_THROW(loaded = DeepSeekV4VisionEncoder::load(path, mpi, golden["text_dim"].get<int>()));
    ::unlink(path.c_str());
    ASSERT_TRUE(loaded);
    EXPECT_EQ(weights, loaded->weightBytes());
    EXPECT_EQ(workspace, loaded->encodeWorkspaceBytes());

    // Exactly 2 bytes per matrix value and 4 per vector value (+ IMAGE row).
    std::size_t matrix = 0, vector = 0;
    for (const auto &[name, tensor] : t)
        (tensor.shape.size() >= 2 ? matrix : vector) += tensor.data.size();
    EXPECT_EQ(weights, 2u * matrix + 4u * vector + 4u * golden["text_dim"].get<std::size_t>());

    DeepSeekV4VisionEncoder direct(t, VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    EXPECT_LT(loaded->weightBytes(), direct.weightBytes());
    PreparedImage img;
    img.vit_h = 7;
    img.vit_w = 5;
    img.llm_h = 3;
    img.llm_w = 2;
    img.patches = synth(91, static_cast<std::size_t>(img.vit_h) * img.vit_w * 588, 1.0f);
    buildImageBlock(img.llm_h, img.llm_w, img.block, img.perm);
    const auto a = loaded->encode(img), b = direct.encode(img);
    ASSERT_EQ(a.size(), b.size());
    double err = 0.0, ref = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        err += (a[i] - b[i]) * static_cast<double>(a[i] - b[i]);
        ref += b[i] * static_cast<double>(b[i]);
    }
    // Same widened values; only the BLAS chunk blocking may reassociate.
    EXPECT_LT(std::sqrt(err / ref), 1e-6);
}

/**
 * @test A BF16 projector with separate attn_q/attn_k/attn_v (the published
 * layout) holds exactly the admitted bytes: assembling the fused matrix must
 * reserve its final extent instead of leaving geometric-growth slack that
 * admission (priced by size from the file directory) never sees.
 */
TEST(DeepSeekV4VisionEncoder, BF16SplitQKVProjectorHoldsExactlyTheAdmittedBytes)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    const std::size_t D = golden["dim"].get<std::size_t>();
    auto t = tensors(golden);
    for (auto &[name, tensor] : t)
        if (tensor.shape.size() >= 2)
            for (auto &v : tensor.data) v = bf16(v);
    for (int layer = 0; layer < golden["layers"].get<int>(); ++layer)
    {
        const std::string pre = "v.blk." + std::to_string(layer) + ".";
        const auto w = t.at(pre + "attn_qkv.weight");
        const auto b = t.at(pre + "attn_qkv.bias");
        t.erase(pre + "attn_qkv.weight");
        t.erase(pre + "attn_qkv.bias");
        const char *parts[] = {"attn_q", "attn_k", "attn_v"};
        for (std::size_t part = 0; part < 3; ++part)
        {
            VisionHostTensor pw, pb;
            pw.shape = {D, D};
            pw.data.assign(w.data.begin() + part * D * D, w.data.begin() + (part + 1) * D * D);
            pb.shape = {D};
            pb.data.assign(b.data.begin() + part * D, b.data.begin() + (part + 1) * D);
            t.emplace(pre + parts[part] + ".weight", std::move(pw));
            t.emplace(pre + parts[part] + ".bias", std::move(pb));
        }
    }
    char pattern[] = "/tmp/dsv4-mmproj-split-XXXXXX";
    const int fd = ::mkstemp(pattern);
    ASSERT_GE(fd, 0);
    ::close(fd);
    const std::string path = pattern;
    writeMmproj(path, t, golden["layers"], golden["heads"], /*bf16_matrices=*/true);
    test::MockMPIContext mpi;
    const std::size_t admitted = DeepSeekV4VisionEncoder::mmprojHostWeightBytes(path, mpi);
    std::unique_ptr<DeepSeekV4VisionEncoder> loaded;
    ASSERT_NO_THROW(loaded = DeepSeekV4VisionEncoder::load(path, mpi, golden["text_dim"].get<int>()));
    ::unlink(path.c_str());
    ASSERT_TRUE(loaded);
    EXPECT_EQ(loaded->weightBytes(), admitted);
    EXPECT_EQ(loaded->physicalWeightBytes(), admitted) << "fused QKV assembly left vector capacity slack";
}

// ============================================================ device tower (device-free)
namespace
{
/** @brief Producer stand-in: the golden tower's geometry, no device work. */
class GeometryOnlyProducer final : public IPromptEmbeddingDeviceEncoder
{
public:
    explicit GeometryOnlyProducer(int width, std::uint64_t identity = 0x5eedu) : width_(width), identity_(identity) {}
    DeviceId device() const noexcept override { return DeviceId::cuda(0); }
    int width() const noexcept override { return width_; }
    std::size_t learnedRowCount() const noexcept override { return kImageSentinelCount; }
    std::uint64_t producerIdentity() const noexcept override { return identity_; }
    void validate(std::span<const PromptImagePatches>) const override {}
    void encodeIntoBank(std::span<const PromptImagePatches>, float *, std::size_t, void *) const override
    {
        throw std::logic_error("device-free test never encodes");
    }

private:
    int width_;
    std::uint64_t identity_;
};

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

/** @brief Write the golden tower as a BF16 mmproj; returns its path (caller unlinks). */
std::string writeGoldenMmproj(const nlohmann::json &golden)
{
    auto t = tensors(golden);
    for (auto &[name, tensor] : t)
        if (tensor.shape.size() >= 2)
            for (auto &v : tensor.data) v = bf16(v);
    char pattern[] = "/tmp/dsv4-mmproj-device-XXXXXX";
    const int fd = ::mkstemp(pattern);
    if (fd < 0) throw std::runtime_error("mkstemp failed");
    ::close(fd);
    writeMmproj(pattern, t, golden["layers"], golden["heads"], /*bf16_matrices=*/true);
    return pattern;
}
} // namespace

/** @test The tower follows the continuation: CUDA => device tower, CPU => host, ROCm rejected. */
TEST(DeepSeekV4DeviceVisionTower, PlacementFollowsTheContinuationDevice)
{
    EXPECT_EQ(selectVisionTowerPlacement(DeviceId::cpu()), VisionTowerPlacement::Host);
    EXPECT_EQ(selectVisionTowerPlacement(DeviceId::cuda(0)), VisionTowerPlacement::CUDADevice);
    EXPECT_EQ(selectVisionTowerPlacement(DeviceId::cuda(3)), VisionTowerPlacement::CUDADevice);
    EXPECT_THROW(selectVisionTowerPlacement(DeviceId::rocm(0)), std::invalid_argument);
    EXPECT_THROW(selectVisionTowerPlacement(DeviceId::invalid()), std::invalid_argument);
    EXPECT_STREQ(visionTowerPlacementName(VisionTowerPlacement::CUDADevice), "cuda_device");
}

/** @test The device layout is aligned, disjoint, holds every BF16 weight and sizes the maximum image. */
TEST(DeepSeekV4DeviceVisionTower, LayoutIsAlignedDisjointAndSizedForTheMaximumImage)
{
    // The golden tower and the published projector geometry (ViT 1024 x 16 heads).
    for (const VisionTowerGeometry g :
         {VisionTowerGeometry{.dim = 16, .heads = 2, .inter = 24, .text_dim = 32, .layers = 2},
          VisionTowerGeometry{.dim = 1024, .heads = 16, .inter = 4096, .text_dim = 4096, .layers = 32}})
    {
        SCOPED_TRACE(g.dim);
        const auto l = VisionDeviceTowerLayout::plan(g);
        EXPECT_EQ(l.patch_k_padded % 8, 0);
        EXPECT_GE(l.patch_k_padded, g.patchWidth());
        EXPECT_EQ(l.max_patches, maxPatchesPerImage(g.preprocess));
        EXPECT_EQ(l.max_slots, maxImageSlotsPerImage(g.preprocess.max_tokens));
        std::vector<VisionDeviceRegion> regions{l.patch_w, l.patch_b, l.post_ln, l.mm1_w, l.mm1_b, l.mm2_w, l.mm2_b,
                                                l.sentinels, l.inv_freq};
        for (const auto &b : l.blocks)
            regions.insert(regions.end(), {b.ln1, b.qkv_w, b.qkv_b, b.out_w, b.out_b, b.ln2, b.gate_up_w, b.down_w});
        // Exact weight bytes: BF16 matrices (padded patch K), FP32 vectors.
        const std::size_t D = g.dim, I = g.inter, T = g.text_dim, U = g.unfoldWidth();
        std::size_t exact = 2 * (D * l.patch_k_padded + T * U + T * T) + 4 * (D + D + T + T + 5 * T + g.headDim() / 4);
        exact += g.layers * (2 * (3 * D * D + D * D + 2 * I * D + D * I) + 4 * (D + 3 * D + D + D));
        std::size_t sum = 0;
        for (const auto &r : regions) sum += r.bytes;
        EXPECT_EQ(sum, exact);
        EXPECT_GE(l.weight_bytes, exact);
        const std::size_t N = l.max_patches;
        regions.insert(regions.end(), {l.patches_f32, l.patches_bf16, l.residual, l.gemm_out, l.normed, l.qkv,
                                       l.attention, l.hidden, l.scores, l.probs, l.rope_cos, l.rope_sin, l.perm,
                                       l.blas_workspace});
        std::sort(regions.begin(), regions.end(), [](auto a, auto b) { return a.offset < b.offset; });
        for (std::size_t i = 0; i < regions.size(); ++i)
        {
            EXPECT_EQ(regions[i].offset % VisionDeviceTowerLayout::kAlignment, 0u);
            if (i) EXPECT_GE(regions[i].offset, regions[i - 1].offset + regions[i - 1].bytes) << "regions overlap";
        }
        EXPECT_LE(regions.back().offset + regions.back().bytes, l.totalBytes());
        EXPECT_EQ(l.totalBytes(), l.weight_bytes + l.workspace_bytes);
        EXPECT_GE(l.residual.bytes, 4 * N * D);
        EXPECT_GE(l.qkv.bytes, 2 * N * 3 * D);
        EXPECT_GE(l.gemm_out.bytes, 4 * N * std::max(3 * D, 2 * I));
        EXPECT_GE(l.hidden.bytes, 2 * std::max(N * I, std::size_t(l.max_slots) * U));
        EXPECT_GE(l.scores.bytes, 4 * std::size_t(g.heads) * l.attention_rows * N);
    }
    EXPECT_THROW(VisionDeviceTowerLayout::plan(VisionTowerGeometry{.dim = 18, .heads = 3, .inter = 8, .text_dim = 8,
                                                                   .layers = 1}),
                 std::invalid_argument); // head width 6 is not divisible by 4
}

/** @test Metadata demand: host placement = weights + workspace; CUDA placement = the device layout. */
TEST(DeepSeekV4DeviceVisionTower, MmprojDemandMatchesTheSelectedTower)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    const int T = golden["text_dim"].get<int>();
    const auto path = writeGoldenMmproj(golden);
    test::MockMPIContext mpi;
    const auto weights = DeepSeekV4VisionEncoder::mmprojHostWeightBytes(path, mpi);
    const auto geometry = VisionTowerGeometry::fromMmproj(path, mpi, T);
    const auto loaded = DeepSeekV4VisionEncoder::load(path, mpi, T);
    const auto host = visionTowerMemoryDemand(path, mpi, T, DeviceId::cpu());
    const auto device = visionTowerMemoryDemand(path, mpi, T, DeviceId::cuda(0));
    EXPECT_THROW(visionTowerMemoryDemand(path, mpi, T, DeviceId::rocm(0)), std::invalid_argument);
    EXPECT_THROW(VisionTowerGeometry::fromMmproj(path, mpi, T + 1), std::invalid_argument);
    ::unlink(path.c_str());

    const auto g = loaded->geometry();
    EXPECT_EQ(geometry.dim, g.dim);
    EXPECT_EQ(geometry.heads, g.heads);
    EXPECT_EQ(geometry.inter, g.inter);
    EXPECT_EQ(geometry.text_dim, g.text_dim);
    EXPECT_EQ(geometry.layers, g.layers);
    EXPECT_EQ(geometry.preprocess.patch, g.preprocess.patch);
    EXPECT_EQ(geometry.preprocess.merge, g.preprocess.merge);

    EXPECT_FALSE(host.device_tower.is_valid());
    EXPECT_EQ(host.device_bytes, 0u);
    EXPECT_EQ(host.host_bytes, loaded->weightBytes() + loaded->encodeWorkspaceBytes());
    EXPECT_EQ(device.device_tower, DeviceId::cuda(0));
    EXPECT_EQ(device.device_bytes, VisionDeviceTowerLayout::plan(g).totalBytes());
    EXPECT_EQ(device.host_bytes, weights + visionPreparedRequestHostBytes(g));
    EXPECT_GT(visionPreparedRequestHostBytes(g), 0u);
    EXPECT_EQ(device.bytesFor(DeviceId::cuda(0), PhysicalMemoryOwner::VisionDeviceTower), device.device_bytes);
    EXPECT_EQ(device.bytesFor(DeviceId::cuda(1), PhysicalMemoryOwner::VisionDeviceTower), 0u);
    EXPECT_EQ(device.bytesFor(DeviceId::cpu(), PhysicalMemoryOwner::VisionHostTower), device.host_bytes);
    EXPECT_EQ(device.bytesFor(DeviceId::cuda(0), PhysicalMemoryOwner::VisionHostTower), 0u);
    EXPECT_EQ(host.bytesFor(DeviceId::cuda(0), PhysicalMemoryOwner::VisionDeviceTower), 0u);
}

/**
 * @test The demand becomes PhysicalMemoryAuthority owner lines; the tower's
 * claim fits its own line exactly and nothing beyond it (no second ledger).
 */
TEST(DeepSeekV4DeviceVisionTower, AdmissionPlansAndClaimsExactlyTheVisionDeviceTowerLine)
{
    const VisionTowerGeometry g{.dim = 16, .heads = 2, .inter = 24, .text_dim = 32, .layers = 2};
    const VisionTowerMemoryDemand demand{.device_tower = DeviceId::cuda(0),
                                         .device_bytes = VisionDeviceTowerLayout::plan(g).totalBytes(),
                                         .host_bytes = 1u << 20};
    PhysicalMemoryPlanBuilder builder;
    for (const DeviceId device : {DeviceId::cpu(), DeviceId::cuda(0)})
    {
        const PhysicalMemoryResource resource{.world_rank = 0, .device = device, .total_bytes = 1ull << 32,
                                              .admission_available_bytes = 1ull << 32};
        for (const auto owner : {PhysicalMemoryOwner::VisionHostTower, PhysicalMemoryOwner::VisionDeviceTower})
            if (const auto bytes = demand.bytesFor(device, owner)) builder.add(resource, owner, bytes);
    }
    const auto plan = builder.build();
    ASSERT_TRUE(plan.fits());
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(plan), 0);
    EXPECT_EQ(authority->plannedBytes(DeviceId::cuda(0), PhysicalMemoryOwner::VisionDeviceTower), demand.device_bytes);
    EXPECT_EQ(authority->plannedBytes(DeviceId::cpu(), PhysicalMemoryOwner::VisionHostTower), demand.host_bytes);
    EXPECT_EQ(authority->plannedBytes(DeviceId::cpu(), PhysicalMemoryOwner::VisionDeviceTower), 0u);
    auto lease = authority->claimNewAllocation(DeviceId::cuda(0), PhysicalMemoryOwner::VisionDeviceTower,
                                               demand.device_bytes);
    EXPECT_TRUE(lease.valid());
    EXPECT_ANY_THROW((void)authority->claimNewAllocation(DeviceId::cuda(0), PhysicalMemoryOwner::VisionDeviceTower, 1));
    // An unplanned device has no line: a tower selected there fails loudly.
    EXPECT_ANY_THROW((void)authority->claimNewAllocation(DeviceId::cuda(1), PhysicalMemoryOwner::VisionDeviceTower,
                                                         demand.device_bytes));
}

/**
 * @test Device expansion keeps the host bank layout (same tokens, map and
 * spans) and binds prefix keys to image content: equal images key equally,
 * a changed image never collides.
 */
TEST(DeepSeekV4DeviceVisionTower, DeviceExpansionMatchesHostLayoutAndBindsPrefixKeysToContent)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    DeepSeekV4VisionEncoder encoder(tensors(golden), VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    const int T = encoder.textDim();
    const std::vector<std::int32_t> tokens{1, kImagePlaceholderToken, 2, kImagePlaceholderToken, 3};
    const auto expandDevice = [&](std::int64_t second_seed) {
        std::vector<PreparedImage> images{preparedImage(5, 4, 11), preparedImage(7, 8, second_seed)};
        return DeepSeekV4PromptImageEncoder::expandForDevice(tokens, std::move(images),
                                                             std::make_shared<GeometryOnlyProducer>(T));
    };
    const auto device = expandDevice(11);
    const auto changed = expandDevice(12);
    std::vector<PreparedImage> images{preparedImage(5, 4, 11), preparedImage(7, 8, 11)};
    std::vector<std::vector<float>> encoded;
    for (const auto &img : images) encoded.push_back(encoder.encode(img));
    std::array<const std::vector<float> *, kImageSentinelCount> sentinels{};
    for (int s = 0; s < kImageSentinelCount; ++s)
        sentinels[s] = &encoder.sentinel(static_cast<ImageSentinel>(s) == ImageSentinel::Image ? ImageSentinel::Pad
                                                                                                : static_cast<ImageSentinel>(s));
    const auto host = DeepSeekV4PromptImageEncoder::expandPrepared(tokens, images, encoded, sentinels, T);

    ASSERT_TRUE(device.rows && host.rows);
    EXPECT_EQ(device.tokens, host.tokens);
    EXPECT_EQ(device.rows->position_rows, host.rows->position_rows);
    EXPECT_EQ(device.rows->atomic_spans, host.rows->atomic_spans);
    EXPECT_EQ(device.rows->rowCount(), host.rows->rowCount());
    EXPECT_EQ(device.rows->source(), PromptEmbeddingRowSource::Device);
    EXPECT_TRUE(device.rows->rows.empty()) << "no host image rows exist for a device tower";
    const auto &payload = *device.rows->device_rows;
    ASSERT_EQ(payload.images.size(), 2u);
    EXPECT_EQ(payload.images[0].bank_row, std::size_t(kImageSentinelCount));
    EXPECT_EQ(payload.images[1].bank_row, kImageSentinelCount + images[0].perm.size());
    EXPECT_EQ(payload.images[1].perm, images[1].perm);
    EXPECT_EQ(payload.images[1].patches, images[1].patches);
    EXPECT_EQ(payload.images[0].content_hash, changed.rows->device_rows->images[0].content_hash);
    EXPECT_NE(payload.images[1].content_hash, changed.rows->device_rows->images[1].content_hash);

    // Prefix keys: identical prompts key identically; only the changed image's
    // positions differ; text positions keep their ids.
    const auto keys = promptEmbeddingPrefixKeyTokens(device.tokens, *device.rows);
    const auto again = promptEmbeddingPrefixKeyTokens(device.tokens, *expandDevice(11).rows);
    const auto other = promptEmbeddingPrefixKeyTokens(changed.tokens, *changed.rows);
    EXPECT_EQ(keys, again);
    const auto second_image_row = static_cast<std::int32_t>(payload.images[1].bank_row);
    for (std::size_t p = 0; p < keys.size(); ++p)
    {
        const auto row = device.rows->position_rows[p];
        if (row == 0) EXPECT_EQ(keys[p], device.tokens[p]);
        else if (row > second_image_row) EXPECT_NE(keys[p], other[p]) << "changed image position " << p;
        else EXPECT_EQ(keys[p], other[p]) << "unchanged position " << p;
    }
}

/**
 * @test Persisted prefix provenance of the projector. The parsed projector's
 * content identity is deterministic for identical weights and changes with
 * any weight byte; device rows mix it into every row hash, so identical image
 * bytes under another validated projector never match an archived image span,
 * while text positions (and therefore text-only archives) are unaffected.
 */
TEST(DeepSeekV4DeviceVisionTower, ProjectorIdentityIsPrefixProvenanceOfEveryImageRow)
{
    const auto golden = nlohmann::json::parse(test::dsv4::kVisionEncoderGolden);
    const DeepSeekV4VisionEncoder a(tensors(golden), VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    const DeepSeekV4VisionEncoder same(tensors(golden), VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    auto perturbed = tensors(golden);
    ASSERT_FALSE(perturbed.at("mm.2.bias").data.empty());
    perturbed.at("mm.2.bias").data.back() += 1.0f;
    const DeepSeekV4VisionEncoder b(std::move(perturbed), VisionPreprocessConfig{}, golden["layers"], golden["heads"]);
    EXPECT_NE(a.projectorIdentity(), 0u);
    EXPECT_EQ(a.projectorIdentity(), same.projectorIdentity());
    EXPECT_NE(a.projectorIdentity(), b.projectorIdentity());

    const int T = a.textDim();
    const std::vector<std::int32_t> tokens{1, kImagePlaceholderToken, 2};
    const auto expand = [&](std::uint64_t projector) {
        return DeepSeekV4PromptImageEncoder::expandForDevice(tokens, {preparedImage(5, 4, 11)},
            std::make_shared<GeometryOnlyProducer>(T, projector));
    };
    const auto first = expand(a.projectorIdentity());
    const auto again = expand(same.projectorIdentity());
    const auto other = expand(b.projectorIdentity());
    ASSERT_EQ(first.tokens, other.tokens);
    const auto &rows = *first.rows->device_rows;
    ASSERT_EQ(rows.row_hashes.size(), other.rows->device_rows->row_hashes.size());
    EXPECT_EQ(rows.row_hashes, again.rows->device_rows->row_hashes);
    for (std::size_t r = 0; r < rows.row_hashes.size(); ++r)
        EXPECT_NE(rows.row_hashes[r], other.rows->device_rows->row_hashes[r]) << "row " << r;
    // Image content identity itself is projector-independent; provenance is
    // carried by the row hash, not by the image hash.
    EXPECT_EQ(rows.images[0].content_hash, other.rows->device_rows->images[0].content_hash);

    const auto keys = promptEmbeddingPrefixKeyTokens(first.tokens, *first.rows);
    const auto otherKeys = promptEmbeddingPrefixKeyTokens(other.tokens, *other.rows);
    for (std::size_t p = 0; p < keys.size(); ++p)
    {
        if (first.rows->position_rows[p] == 0) EXPECT_EQ(keys[p], otherKeys[p]) << "text position " << p;
        else EXPECT_NE(keys[p], otherKeys[p]) << "image position " << p;
    }
}
