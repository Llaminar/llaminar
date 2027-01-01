/**
 * @file Test__CUDADeepSeekV4DSparkMegakernelReplay.cpp
 * @brief Verify the single-launch cooperative CUDA DSpark megakernel on retained graphs.
 *
 * Tests both head specializations without requiring model files on disk:
 *  1. Q6_K LM head (`draftDSparkMegakernel<true>`): asserts a single CUDA graph kernel node,
 *     verifies non-trivial finite proposals/confidence across distinct per-seat KV rings, and
 *     proves 0-ULP bitwise batch invariance (`P=1` solo vs `P=8` batched across `M=8`, `M=16`,
 *     and ragged dynamic-depth `M=23` via `serving_step::Window`).
 *  2. Cold INT8 head plane (`draftDSparkMegakernel<false>`): asserts a single CUDA graph kernel
 *     node, proves 0-ULP bitwise equality across clean and `0xA5`/`0x5A`-poisoned scratch replays
 *     on the exact same captured graph, and verifies solo-vs-batched bitwise equivalence.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/ServingStepRules.h"
#include "kernels/cuda/deepseek4/CUDADSparkGreedyMarkov.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DSparkMegakernel.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DraftHead.h"
#include "tensors/MXFP4Format.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/NativeQuantisedScalePlane.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::test
{
namespace
{
void check(cudaError_t result)
{
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <class T>
class DeviceArray
{
public:
    explicit DeviceArray(std::size_t count = 0u) : count_(count), bytes_(count * sizeof(T))
    {
        if (bytes_ > 0u) check(cudaMalloc(reinterpret_cast<void **>(&data_), bytes_));
    }
    ~DeviceArray()
    {
        if (data_) (void)cudaFree(data_);
    }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
    DeviceArray(DeviceArray &&other) noexcept : count_(other.count_), bytes_(other.bytes_), data_(other.data_)
    {
        other.count_ = 0u;
        other.bytes_ = 0u;
        other.data_ = nullptr;
    }
    DeviceArray &operator=(DeviceArray &&other) noexcept
    {
        if (this != &other)
        {
            if (data_) (void)cudaFree(data_);
            count_ = other.count_;
            bytes_ = other.bytes_;
            data_ = other.data_;
            other.count_ = 0u;
            other.bytes_ = 0u;
            other.data_ = nullptr;
        }
        return *this;
    }

    T *data() const noexcept { return data_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t sizeBytes() const noexcept { return bytes_; }
    std::span<T> span() const noexcept { return {data_, count_}; }

    void upload(std::span<const T> src, cudaStream_t stream) const
    {
        if (src.size_bytes() != bytes_) throw std::invalid_argument("DeviceArray upload extent mismatch");
        if (bytes_ > 0u) check(cudaMemcpyAsync(data_, src.data(), bytes_, cudaMemcpyHostToDevice, stream));
    }
    void download(std::span<T> dst, cudaStream_t stream) const
    {
        if (dst.size_bytes() != bytes_) throw std::invalid_argument("DeviceArray download extent mismatch");
        if (bytes_ > 0u) check(cudaMemcpyAsync(dst.data(), data_, bytes_, cudaMemcpyDeviceToHost, stream));
    }
    void memsetAsync(int byteVal, cudaStream_t stream) const
    {
        if (bytes_ > 0u) check(cudaMemsetAsync(data_, byteVal, bytes_, stream));
    }

private:
    std::size_t count_ = 0u;
    std::size_t bytes_ = 0u;
    T *data_ = nullptr;
};

struct CapturedGraph
{
    CapturedGraph() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~CapturedGraph()
    {
        if (exec) (void)cudaGraphExecDestroy(exec);
        if (graph) (void)cudaGraphDestroy(graph);
        if (stream) (void)cudaStreamDestroy(stream);
    }
    CapturedGraph(const CapturedGraph &) = delete;
    CapturedGraph &operator=(const CapturedGraph &) = delete;

    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

std::uint16_t floatToBF16(float value) noexcept
{
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return static_cast<std::uint16_t>((bits + rounding) >> 16u);
}

struct Q8MatrixBuf
{
    DeviceArray<std::uint8_t> payload;
    DeviceArray<std::uint16_t> scales;
    DeviceNativeQuantisedMatrixDesc desc{};
};

Q8MatrixBuf makeQ8Matrix(int n, int k, std::uint32_t seed, cudaStream_t stream)
{
    const std::size_t blocks = static_cast<std::size_t>(k / 32);
    const std::size_t totalBlocks = blocks * static_cast<std::size_t>(n);
    std::vector<std::uint8_t> hPay(totalBlocks * 32u);
    std::vector<std::uint16_t> hSc(totalBlocks);
    for (std::size_t i = 0u; i < hPay.size(); ++i)
    {
        const int v = static_cast<int>((i * 17u + seed * 31u + (i >> 5u) * 7u) % 97u) - 48;
        hPay[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
    }
    for (std::size_t i = 0u; i < hSc.size(); ++i)
        hSc[i] = static_cast<std::uint16_t>(0x2400u + ((i * 13u + seed * 5u) % 0x0600u));
    Q8MatrixBuf out{DeviceArray<std::uint8_t>(hPay.size()), DeviceArray<std::uint16_t>(hSc.size()), {}};
    out.payload.upload(hPay, stream);
    out.scales.upload(hSc, stream);
    out.desc = DeviceNativeQuantisedMatrixDesc{
        .payload = out.payload.data(),
        .scales = out.scales.data(),
        .n = n,
        .k = k,
        .blocks_per_row = static_cast<std::uint32_t>(blocks),
        .codebook_id = 19u,
        .source_codebook_id = 19u,
        .source_identity_present = 1u};
    return out;
}

struct MXFP4MatrixBuf
{
    DeviceArray<std::uint8_t> payload;
    DeviceArray<std::uint8_t> scales;
    DeviceNativeQuantisedMatrixDesc desc{};
};

MXFP4MatrixBuf makeMXFP4Matrix(int n, int k, std::uint32_t seed, cudaStream_t stream)
{
    constexpr std::uint8_t kMX = native_quantised_formats::MXFP4.codebook_id;
    const std::size_t blocks = static_cast<std::size_t>(k / 32);
    const std::size_t totalBlocks = blocks * static_cast<std::size_t>(n);
    std::vector<std::uint8_t> hPay(totalBlocks * 16u);
    std::vector<std::uint8_t> hSc(totalBlocks);
    for (std::size_t i = 0u; i < hPay.size(); ++i)
    {
        const std::uint8_t lo = static_cast<std::uint8_t>((i * 7u + seed * 11u) & 0x0Fu);
        const std::uint8_t hi = static_cast<std::uint8_t>((i * 13u + seed * 3u + 5u) & 0x0Fu);
        hPay[i] = static_cast<std::uint8_t>(lo | (hi << 4u));
    }
    for (std::size_t i = 0u; i < hSc.size(); ++i)
        hSc[i] = static_cast<std::uint8_t>(120u + ((i * 5u + seed * 3u) % 6u));
    MXFP4MatrixBuf out{DeviceArray<std::uint8_t>(hPay.size()), DeviceArray<std::uint8_t>(hSc.size()), {}};
    out.payload.upload(hPay, stream);
    out.scales.upload(hSc, stream);
    out.desc = DeviceNativeQuantisedMatrixDesc{
        .payload = out.payload.data(),
        .scales = out.scales.data(),
        .n = n,
        .k = k,
        .blocks_per_row = static_cast<std::uint32_t>(blocks),
        .codebook_id = kMX,
        .source_codebook_id = kMX,
        .source_identity_present = 1u};
    return out;
}

/** @brief Complete synthetic single-stage DSpark weights shared across solo & batched replays. */
struct SyntheticDSparkFixture
{
    static constexpr int kStages = 1;
    static constexpr int kBlockRows = 5;
    static constexpr int kHidden = 4096;
    static constexpr int kHc = 4;
    static constexpr int kHcMix = 24;
    static constexpr int kQueryRank = 1024;
    static constexpr int kHeads = 64;
    static constexpr int kHeadDim = 512;
    static constexpr int kRopeDim = 64;
    static constexpr int kOutGroups = 8;
    static constexpr int kOutRank = 1024;
    static constexpr int kOutWidth = 8192;
    static constexpr int kSharedWidth = 2048;
    static constexpr int kExpertWidth = 2048;
    static constexpr int kExperts = 256;
    static constexpr int kTopK = 6;
    static constexpr int kMarkovRank = 256;
    static constexpr int kWindow = 128;
    static constexpr int kVocab = 32768;
    static constexpr int kNoiseToken = 7;
    static constexpr int kContextLimit = 512;
    static constexpr int kSeats = 8;
    static constexpr int kExpertPool = 8;

    bool headIsQ6K = true;
    deepseek4::PackedKVEntryFormat kvFormat{kHeadDim, kRopeDim};

    // Embeddings & exit/Markov/confidence weights.
    DeviceArray<float> embedding;
    DeviceArray<float> hcHeadFn, hcHeadScale, hcHeadBase, outputNorm;
    DeviceArray<std::uint16_t> markovW1, markovW2Bf16, confidenceBf16;
    DeviceArray<std::byte> markovW2PlaneBuf;
    deepseek4::CUDADraftHeadPlane markovW2Plane{};

    // Target LM head: either Q6_K or cold INT8 plane.
    DeviceArray<std::uint8_t> headQ6Pay;
    DeviceArray<std::uint16_t> headQ6Codes, headQ6Superblocks;
    DeviceNativeQuantisedMatrixDesc headQ6Desc{};
    DeviceArray<std::uint16_t> headBf16;
    DeviceArray<std::byte> headInt8PlaneBuf;
    deepseek4::CUDADraftHeadPlane headInt8Plane{};

    // Stage 0 weights.
    DeviceArray<float> hcAttnFn, hcAttnScale, hcAttnBase, attnNorm, queryANorm, kvNorm, attnSinks;
    Q8MatrixBuf queryA, kv, queryB, outB, sharedGate, sharedUp, sharedDown;
    DeviceArray<std::uint8_t> outA;
    DeviceArray<float> hcFfnFn, hcFfnScale, hcFfnBase, ffnNorm, routerBias;
    DeviceArray<std::uint16_t> routerBf16;
    std::vector<MXFP4MatrixBuf> poolGate, poolUp, poolDown;
    DeviceArray<DeviceNativeQuantisedMatrixDesc> expertTriplets;
    DeviceArray<std::uint8_t> rings;

    SyntheticDSparkFixture(bool useQ6KHead, cudaStream_t stream)
        : headIsQ6K(useQ6KHead),
          embedding(static_cast<std::size_t>(kVocab) * kHidden),
          hcHeadFn(static_cast<std::size_t>(kHc) * kHc * kHidden),
          hcHeadScale(kHc),
          hcHeadBase(kHc),
          outputNorm(kHidden),
          markovW1(static_cast<std::size_t>(kVocab) * kMarkovRank),
          markovW2Bf16(static_cast<std::size_t>(kVocab) * kMarkovRank),
          confidenceBf16(kHidden + kMarkovRank),
          markovW2PlaneBuf(deepseek4::CUDADraftHeadPlane::bytes(kVocab, kMarkovRank)),
          headQ6Pay(useQ6KHead ? static_cast<std::size_t>(kHidden / 32) * kVocab * 24u : 0u),
          headQ6Codes(useQ6KHead ? static_cast<std::size_t>(kHidden / 32) * kVocab : 0u),
          headQ6Superblocks(useQ6KHead ? static_cast<std::size_t>(kHidden / 256) * kVocab : 0u),
          headBf16(useQ6KHead ? 0u : static_cast<std::size_t>(kVocab) * kHidden),
          headInt8PlaneBuf(useQ6KHead ? 0u : deepseek4::CUDADraftHeadPlane::bytes(kVocab, kHidden)),
          hcAttnFn(static_cast<std::size_t>(kHcMix) * kHc * kHidden),
          hcAttnScale(kHcMix),
          hcAttnBase(kHcMix),
          attnNorm(kHidden),
          queryANorm(kQueryRank),
          kvNorm(kHeadDim),
          attnSinks(kHeads),
          queryA(makeQ8Matrix(kQueryRank, kHidden, 11u, stream)),
          kv(makeQ8Matrix(kHeadDim, kHidden, 17u, stream)),
          queryB(makeQ8Matrix(kHeads * kHeadDim, kQueryRank, 23u, stream)),
          outB(makeQ8Matrix(kHidden, kOutWidth, 29u, stream)),
          sharedGate(makeQ8Matrix(kSharedWidth, kHidden, 31u, stream)),
          sharedUp(makeQ8Matrix(kSharedWidth, kHidden, 37u, stream)),
          sharedDown(makeQ8Matrix(kHidden, kSharedWidth, 41u, stream)),
          outA(static_cast<std::size_t>(kOutWidth) * 128u * 34u),
          hcFfnFn(static_cast<std::size_t>(kHcMix) * kHc * kHidden),
          hcFfnScale(kHcMix),
          hcFfnBase(kHcMix),
          ffnNorm(kHidden),
          routerBias(kExperts),
          routerBf16(static_cast<std::size_t>(kExperts) * kHidden),
          expertTriplets(3u * kExperts),
          rings(static_cast<std::size_t>(kSeats) * kWindow * static_cast<std::size_t>(kvFormat.entryBytes()))
    {
        auto fillF = [&](const DeviceArray<float> &dst, float base, float amp, std::uint32_t seed) {
            std::vector<float> h(dst.size());
            for (std::size_t i = 0u; i < h.size(); ++i)
            {
                const int q = static_cast<int>((i * 29u + seed * 17u + (i >> 6u) * 13u) % 101u) - 50;
                h[i] = base + amp * (static_cast<float>(q) / 50.0f);
            }
            dst.upload(h, stream);
        };
        auto fillBF16 = [&](const DeviceArray<std::uint16_t> &dst, float amp, std::uint32_t seed) {
            std::vector<std::uint16_t> h(dst.size());
            for (std::size_t i = 0u; i < h.size(); ++i)
            {
                const int q = static_cast<int>((i * 37u + seed * 19u + (i >> 7u) * 11u) % 127u) - 63;
                h[i] = floatToBF16(amp * (static_cast<float>(q) / 63.0f));
            }
            dst.upload(h, stream);
        };

        fillF(embedding, 0.02f, 0.25f, 3u);
        fillF(hcHeadFn, 0.0f, 0.05f, 5u);
        fillF(hcHeadScale, 0.15f, 0.05f, 7u);
        fillF(hcHeadBase, 0.05f, 0.10f, 9u);
        fillF(outputNorm, 1.0f, 0.15f, 13u);
        fillF(hcAttnFn, 0.0f, 0.05f, 19u);
        fillF(hcAttnScale, 0.15f, 0.05f, 21u);
        fillF(hcAttnBase, 0.05f, 0.10f, 25u);
        fillF(attnNorm, 1.0f, 0.15f, 27u);
        fillF(queryANorm, 1.0f, 0.15f, 33u);
        fillF(kvNorm, 1.0f, 0.15f, 35u);
        fillF(attnSinks, 0.1f, 0.4f, 39u);
        fillF(hcFfnFn, 0.0f, 0.05f, 43u);
        fillF(hcFfnScale, 0.15f, 0.05f, 45u);
        fillF(hcFfnBase, 0.05f, 0.10f, 47u);
        fillF(ffnNorm, 1.0f, 0.15f, 49u);
        fillF(routerBias, 0.0f, 0.35f, 51u);
        fillBF16(routerBf16, 0.12f, 53u);
        fillBF16(markovW1, 0.18f, 57u);
        fillBF16(markovW2Bf16, 0.15f, 59u);
        fillBF16(confidenceBf16, 0.08f, 61u);

        markovW2Plane = deepseek4::CUDADraftHeadPlane::encode(
            markovW2Bf16.data(), 0, kVocab, kMarkovRank, markovW2PlaneBuf.span(), stream);

        // Raw GGUF Q8_0 outA ([8192, 128 blocks x 34 B]).
        {
            std::vector<std::uint8_t> hOutA(outA.size());
            constexpr std::size_t kBlocks = static_cast<std::size_t>(kOutWidth) * 128u;
            for (std::size_t blk = 0u; blk < kBlocks; ++blk)
            {
                std::uint8_t *p = hOutA.data() + blk * 34u;
                const std::uint16_t d = static_cast<std::uint16_t>(0x2400u + (blk * 11u) % 0x0500u);
                std::memcpy(p, &d, sizeof(d));
                for (int j = 0; j < 32; ++j)
                {
                    const int v = static_cast<int>((blk * 7u + static_cast<std::size_t>(j) * 13u) % 81u) - 40;
                    p[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
                }
            }
            outA.upload(hOutA, stream);
        }

        // Routed MXFP4 expert pool (8 distinct experts mapped across 256 slots).
        poolGate.reserve(kExpertPool);
        poolUp.reserve(kExpertPool);
        poolDown.reserve(kExpertPool);
        for (int e = 0; e < kExpertPool; ++e)
        {
            poolGate.push_back(makeMXFP4Matrix(kExpertWidth, kHidden, 100u + static_cast<std::uint32_t>(e) * 3u, stream));
            poolUp.push_back(makeMXFP4Matrix(kExpertWidth, kHidden, 101u + static_cast<std::uint32_t>(e) * 3u, stream));
            poolDown.push_back(makeMXFP4Matrix(kHidden, kExpertWidth, 102u + static_cast<std::uint32_t>(e) * 3u, stream));
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> hTriplets(3u * kExperts);
        for (int e = 0; e < kExperts; ++e)
        {
            const std::size_t idx = static_cast<std::size_t>(e % kExpertPool);
            hTriplets[static_cast<std::size_t>(e)] = poolGate[idx].desc;
            hTriplets[static_cast<std::size_t>(kExperts + e)] = poolUp[idx].desc;
            hTriplets[static_cast<std::size_t>(2 * kExperts + e)] = poolDown[idx].desc;
        }
        expertTriplets.upload(hTriplets, stream);

        // Target LM head: Q6_K superblock-coded or cold INT8 plane.
        if (headIsQ6K)
        {
            std::vector<std::uint8_t> hPay(headQ6Pay.size());
            std::vector<std::uint16_t> hCodes(headQ6Codes.size());
            std::vector<std::uint16_t> hSb(headQ6Superblocks.size());
            for (std::size_t i = 0u; i < hPay.size(); ++i)
                hPay[i] = static_cast<std::uint8_t>((i * 23u + (i >> 5u) * 19u + 7u) & 0xFFu);
            for (std::size_t i = 0u; i < hCodes.size(); ++i)
            {
                const auto lo = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>((i * 11u) % 25u) - 12));
                const auto hi = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>((i * 17u + 5u) % 25u) - 12));
                hCodes[i] = static_cast<std::uint16_t>(lo) | (static_cast<std::uint16_t>(hi) << 8u);
            }
            for (std::size_t i = 0u; i < hSb.size(); ++i)
                hSb[i] = static_cast<std::uint16_t>(0x2400u + ((i * 13u) % 0x0500u));
            headQ6Pay.upload(hPay, stream);
            headQ6Codes.upload(hCodes, stream);
            headQ6Superblocks.upload(hSb, stream);
            headQ6Desc = DeviceNativeQuantisedMatrixDesc{
                .payload = headQ6Pay.data(),
                .scales = headQ6Codes.data(),
                .mins = headQ6Superblocks.data(),
                .n = kVocab,
                .k = kHidden,
                .blocks_per_row = static_cast<std::uint32_t>(kHidden / 32),
                .codebook_id = 8u,
                .source_codebook_id = 8u,
                .source_is_superblock = 1u,
                .source_identity_present = 1u,
                .metadata_layout = nativeQuantisedMetadataLayout(
                    NativeQuantisedMetadataRepresentation::SuperblockCoded, 0u, 0u)};
        }
        else
        {
            fillBF16(headBf16, 0.14f, 73u);
            headInt8Plane = deepseek4::CUDADraftHeadPlane::encode(
                headBf16.data(), 0, kVocab, kHidden, headInt8PlaneBuf.span(), stream);
        }

        // Distinct valid QAT-packed KV rings per seat (finite E4M3 nope, BF16 rope, UE8M0 scales).
        {
            const std::size_t entryB = static_cast<std::size_t>(kvFormat.entryBytes());
            std::vector<std::uint8_t> hRings(rings.size(), 0u);
            for (int s = 0; s < kSeats; ++s)
            {
                for (int slot = 0; slot < kWindow; ++slot)
                {
                    std::uint8_t *e = hRings.data() + (static_cast<std::size_t>(s) * kWindow + static_cast<std::size_t>(slot)) * entryB;
                    for (int d = 0; d < kvFormat.nopeDim(); ++d)
                    {
                        const std::uint8_t mag = static_cast<std::uint8_t>(0x24u + ((s * 13 + slot * 7 + d * 5) % 24));
                        const std::uint8_t sign = static_cast<std::uint8_t>(((s + slot + d) & 1) << 7);
                        e[d] = static_cast<std::uint8_t>(sign | mag);
                    }
                    for (int d = 0; d < kRopeDim; ++d)
                    {
                        const float v = 0.25f * (static_cast<float>(((s * 19 + slot * 11 + d * 3) % 41) - 20) / 20.0f);
                        const std::uint16_t bf = floatToBF16(v);
                        std::memcpy(e + kvFormat.ropeOffset() + d * 2, &bf, sizeof(bf));
                    }
                    for (int b = 0; b < kvFormat.scaleCount(); ++b)
                        e[kvFormat.scaleOffset() + b] = static_cast<std::uint8_t>(122u + ((s + slot + b) % 4));
                }
            }
            rings.upload(hRings, stream);
        }
        check(cudaStreamSynchronize(stream));
    }
};

/** @brief Per-binding activation + serial scratch buffers & captured 1-node graph. */
struct MegaHarness
{
    int requests = 1;
    int proposals = SyntheticDSparkFixture::kBlockRows;
    bool headIsQ6K = true;
    std::uint64_t generation = 1u;

    CapturedGraph cap;
    DeviceArray<std::int32_t> committedFrontier, anchor;
    DeviceArray<std::uint32_t> seat;
    DeviceArray<serving_step::Window> servingWindow;

    // Activations.
    DeviceArray<std::int32_t> positions, tokens, support, proposal;
    DeviceArray<float> embedding, trunk, hcMixOut, hcPost, hcComb, normalized, queryRankOut, query, kv, attn;
    DeviceArray<float> outRank, out, routeIds, routeWeights, routed, shared, combined, sharedGateOut, sharedUpOut;
    DeviceArray<float> headMixOut, headRaw, logits, markovW1Out, markovBiasOut, confInput, confidence, probability;

    // Serial workspace scratch.
    DeviceArray<std::int8_t> denseCodes, hiddenCodes, swigluCodes;
    DeviceArray<float> denseScales, hiddenScales, routerLogits, groupedWeights, swigluScales, downOut, partialValues;
    DeviceArray<int> expertCounts, expertOffsets, origToGrouped, groupedSlots;
    DeviceArray<std::uint32_t> liveTileIds, liveTileExtent;
    DeviceArray<std::int32_t> partialIds;
    DeviceArray<std::byte> headActStorage, deviceLayerBank;

    std::size_t capturedNodes = 0u;
    cudaGraphNodeType capturedNodeType = cudaGraphNodeTypeEmpty;

    MegaHarness(const SyntheticDSparkFixture &fx, int numRequests, std::uint64_t gen, bool bindWindow)
        : requests(numRequests),
          proposals(SyntheticDSparkFixture::kBlockRows),
          headIsQ6K(fx.headIsQ6K),
          generation(gen),
          committedFrontier(static_cast<std::size_t>(numRequests)),
          anchor(static_cast<std::size_t>(numRequests)),
          seat(static_cast<std::size_t>(numRequests)),
          servingWindow(bindWindow ? 1u : 0u),
          positions(static_cast<std::size_t>(numRequests) * proposals),
          tokens(static_cast<std::size_t>(numRequests) * proposals),
          support(static_cast<std::size_t>(numRequests) * proposals),
          proposal(static_cast<std::size_t>(numRequests) * proposals),
          embedding(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHidden),
          trunk(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHc * SyntheticDSparkFixture::kHidden),
          hcMixOut(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHcMix),
          hcPost(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHc),
          hcComb(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHc * SyntheticDSparkFixture::kHc),
          normalized(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHidden),
          queryRankOut(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kQueryRank),
          query(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHeads * SyntheticDSparkFixture::kHeadDim),
          kv(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHeadDim),
          attn(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHeads * SyntheticDSparkFixture::kHeadDim),
          outRank(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kOutWidth),
          out(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHidden),
          routeIds(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kTopK),
          routeWeights(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kTopK),
          routed(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHidden),
          shared(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHidden),
          combined(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHidden),
          sharedGateOut(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kSharedWidth),
          sharedUpOut(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kSharedWidth),
          headMixOut(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHc),
          headRaw(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHidden),
          logits(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kVocab),
          markovW1Out(SyntheticDSparkFixture::kMarkovRank),
          markovBiasOut(SyntheticDSparkFixture::kVocab),
          confInput(SyntheticDSparkFixture::kHidden + SyntheticDSparkFixture::kMarkovRank),
          confidence(static_cast<std::size_t>(numRequests) * proposals),
          probability(static_cast<std::size_t>(numRequests) * proposals),
          denseCodes(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kOutWidth),
          hiddenCodes(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kHidden),
          swigluCodes(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kTopK * SyntheticDSparkFixture::kExpertWidth),
          denseScales(static_cast<std::size_t>(numRequests) * proposals * (SyntheticDSparkFixture::kOutWidth / 32u)),
          hiddenScales(static_cast<std::size_t>(numRequests) * proposals * (SyntheticDSparkFixture::kHidden / 32u)),
          routerLogits(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kExperts),
          groupedWeights(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kTopK),
          swigluScales(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kTopK * (SyntheticDSparkFixture::kExpertWidth / 32u)),
          downOut(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kTopK * SyntheticDSparkFixture::kHidden),
          partialValues(deepseek4::dsparkMarkovPartials(SyntheticDSparkFixture::kVocab) * static_cast<std::size_t>(numRequests)),
          expertCounts(SyntheticDSparkFixture::kExperts),
          expertOffsets(SyntheticDSparkFixture::kExperts),
          origToGrouped(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kTopK),
          groupedSlots(static_cast<std::size_t>(numRequests) * proposals * SyntheticDSparkFixture::kTopK),
          liveTileIds(deepseek4::cuda::CUDADSparkMegakernelProgram::liveTileCapacity(
              numRequests * proposals * SyntheticDSparkFixture::kTopK, SyntheticDSparkFixture::kExperts)),
          liveTileExtent(1u),
          partialIds(deepseek4::dsparkMarkovPartials(SyntheticDSparkFixture::kVocab) * static_cast<std::size_t>(numRequests)),
          headActStorage(fx.headIsQ6K ? 0u : deepseek4::cuda::CUDADSparkMegakernelProgram::headActStorageBytes(numRequests * proposals)),
          deviceLayerBank(deepseek4::cuda::CUDADSparkMegakernelProgram::deviceLayerBankBytes(SyntheticDSparkFixture::kStages))
    {
        deepseek4::cuda::CUDADSparkMegaBinding b{};
        b.stages = SyntheticDSparkFixture::kStages;
        b.blockRows = SyntheticDSparkFixture::kBlockRows;
        b.requests = numRequests;
        b.proposals = proposals;
        b.contextLimit = SyntheticDSparkFixture::kContextLimit;
        b.vocab = SyntheticDSparkFixture::kVocab;
        b.noiseToken = SyntheticDSparkFixture::kNoiseToken;
        b.hidden = SyntheticDSparkFixture::kHidden;
        b.hc = SyntheticDSparkFixture::kHc;
        b.hcMix = SyntheticDSparkFixture::kHcMix;
        b.queryRank = SyntheticDSparkFixture::kQueryRank;
        b.heads = SyntheticDSparkFixture::kHeads;
        b.outputGroups = SyntheticDSparkFixture::kOutGroups;
        b.outputRank = SyntheticDSparkFixture::kOutRank;
        b.sharedWidth = SyntheticDSparkFixture::kSharedWidth;
        b.expertWidth = SyntheticDSparkFixture::kExpertWidth;
        b.experts = SyntheticDSparkFixture::kExperts;
        b.topK = SyntheticDSparkFixture::kTopK;
        b.markovRank = SyntheticDSparkFixture::kMarkovRank;
        b.window = SyntheticDSparkFixture::kWindow;
        b.supportStride = 1;
        b.sinkhornIters = 20;
        b.normEps = 1e-6f;
        b.hcEps = 1e-6f;
        b.routeScale = 1.25f;
        b.kvFormat = fx.kvFormat;
        b.rope = deepseek4::RopePolicy::make(SyntheticDSparkFixture::kRopeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);

        b.committedFrontier = committedFrontier.data();
        b.anchor = anchor.data();
        b.seat = seat.data();
        b.servingWindow = bindWindow ? servingWindow.data() : nullptr;

        b.embeddingSource = fx.embedding.data();
        b.embeddingType = TensorType::FP32;

        b.layers[0] = deepseek4::cuda::CUDADSparkMegaLayerBinding{
            .hcAttnFn = fx.hcAttnFn.data(),
            .hcAttnScale = fx.hcAttnScale.data(),
            .hcAttnBase = fx.hcAttnBase.data(),
            .attnNorm = fx.attnNorm.data(),
            .queryANorm = fx.queryANorm.data(),
            .kvNorm = fx.kvNorm.data(),
            .attnSinks = fx.attnSinks.data(),
            .queryA = fx.queryA.desc,
            .kv = fx.kv.desc,
            .queryB = fx.queryB.desc,
            .outA = fx.outA.data(),
            .outB = fx.outB.desc,
            .hcFfnFn = fx.hcFfnFn.data(),
            .hcFfnScale = fx.hcFfnScale.data(),
            .hcFfnBase = fx.hcFfnBase.data(),
            .ffnNorm = fx.ffnNorm.data(),
            .routerBf16 = fx.routerBf16.data(),
            .routerBias = fx.routerBias.data(),
            .sharedGate = fx.sharedGate.desc,
            .sharedUp = fx.sharedUp.desc,
            .sharedDown = fx.sharedDown.desc,
            .sharedOperandLimit = 7.0f,
            .expertGate = fx.expertTriplets.data(),
            .expertUp = fx.expertTriplets.data() + SyntheticDSparkFixture::kExperts,
            .expertDown = fx.expertTriplets.data() + 2 * SyntheticDSparkFixture::kExperts,
            .routedOperandLimit = 7.0f,
            .ring = fx.rings.data()};

        b.hcHeadFn = fx.hcHeadFn.data();
        b.hcHeadScale = fx.hcHeadScale.data();
        b.hcHeadBase = fx.hcHeadBase.data();
        b.outputNorm = fx.outputNorm.data();
        b.headIsQ6K = fx.headIsQ6K;
        b.headQ6 = fx.headQ6Desc;
        b.headPlane = fx.headInt8Plane;
        b.markovW1 = fx.markovW1.data();
        b.markovW1Type = TensorType::BF16;
        b.markovW2Plane = fx.markovW2Plane;
        b.confidenceWeight = fx.confidenceBf16.data();
        b.confidenceFormat = deepseek4::WeightFormat::BF16;

        b.positions = positions.data();
        b.tokens = tokens.data();
        b.embedding = embedding.data();
        b.trunk = trunk.data();
        b.hcMixOut = hcMixOut.data();
        b.hcPost = hcPost.data();
        b.hcComb = hcComb.data();
        b.normalized = normalized.data();
        b.queryRankOut = queryRankOut.data();
        b.query = query.data();
        b.kv = kv.data();
        b.attn = attn.data();
        b.outRank = outRank.data();
        b.out = out.data();
        b.routeIds = routeIds.data();
        b.routeWeights = routeWeights.data();
        b.routed = routed.data();
        b.shared = shared.data();
        b.combined = combined.data();
        b.sharedGateOut = sharedGateOut.data();
        b.sharedUpOut = sharedUpOut.data();
        b.headMixOut = headMixOut.data();
        b.headRaw = headRaw.data();
        b.logits = logits.data();
        b.markovW1Out = markovW1Out.data();
        b.markovBiasOut = markovBiasOut.data();
        b.confInput = confInput.data();
        b.confidence = confidence.data();
        b.support = support.data();
        b.proposal = proposal.data();
        b.probability = probability.data();

        b.denseCodes = denseCodes.span();
        b.denseScales = denseScales.span();
        b.hiddenCodes = hiddenCodes.span();
        b.hiddenScales = hiddenScales.span();
        b.routerLogits = routerLogits.span();
        b.expertCounts = expertCounts.span();
        b.expertOffsets = expertOffsets.span();
        b.origToGrouped = origToGrouped.span();
        b.groupedSlots = groupedSlots.span();
        b.groupedWeights = groupedWeights.span();
        b.swigluCodes = swigluCodes.span();
        b.swigluScales = swigluScales.span();
        b.downOut = downOut.span();
        b.liveTileIds = liveTileIds.span();
        b.liveTileExtent = liveTileExtent.span();
        b.partialIds = partialIds.span();
        b.partialValues = partialValues.span();
        b.headActStorage = headActStorage.span();
        b.deviceLayerBank = deviceLayerBank.span();

        // Cold validation checks: null stream rejected before preparation.
        EXPECT_THROW(
            (void)deepseek4::cuda::CUDADSparkMegakernelProgram::prepare(DeviceId::cuda(0), b, generation, nullptr),
            std::invalid_argument);

        auto program = deepseek4::cuda::CUDADSparkMegakernelProgram::prepare(
            DeviceId::cuda(0), b, generation, cap.stream);
        check(cudaStreamSynchronize(cap.stream));

        check(cudaStreamBeginCapture(cap.stream, cudaStreamCaptureModeThreadLocal));
        program.record(cap.stream, generation);
        check(cudaStreamEndCapture(cap.stream, &cap.graph));
        check(cudaGraphGetNodes(cap.graph, nullptr, &capturedNodes));
        if (capturedNodes == 1u)
        {
            cudaGraphNode_t node = nullptr;
            std::size_t one = 1u;
            check(cudaGraphGetNodes(cap.graph, &node, &one));
            check(cudaGraphNodeGetType(node, &capturedNodeType));
        }
        check(cudaGraphInstantiate(&cap.exec, cap.graph, 0));
    }

    void poisonAllScratch(int byteVal)
    {
        positions.memsetAsync(byteVal, cap.stream);
        tokens.memsetAsync(byteVal, cap.stream);
        embedding.memsetAsync(byteVal, cap.stream);
        trunk.memsetAsync(byteVal, cap.stream);
        hcMixOut.memsetAsync(byteVal, cap.stream);
        hcPost.memsetAsync(byteVal, cap.stream);
        hcComb.memsetAsync(byteVal, cap.stream);
        normalized.memsetAsync(byteVal, cap.stream);
        queryRankOut.memsetAsync(byteVal, cap.stream);
        query.memsetAsync(byteVal, cap.stream);
        kv.memsetAsync(byteVal, cap.stream);
        attn.memsetAsync(byteVal, cap.stream);
        outRank.memsetAsync(byteVal, cap.stream);
        out.memsetAsync(byteVal, cap.stream);
        routeIds.memsetAsync(byteVal, cap.stream);
        routeWeights.memsetAsync(byteVal, cap.stream);
        routed.memsetAsync(byteVal, cap.stream);
        shared.memsetAsync(byteVal, cap.stream);
        combined.memsetAsync(byteVal, cap.stream);
        sharedGateOut.memsetAsync(byteVal, cap.stream);
        sharedUpOut.memsetAsync(byteVal, cap.stream);
        headMixOut.memsetAsync(byteVal, cap.stream);
        headRaw.memsetAsync(byteVal, cap.stream);
        logits.memsetAsync(byteVal, cap.stream);
        markovW1Out.memsetAsync(byteVal, cap.stream);
        markovBiasOut.memsetAsync(byteVal, cap.stream);
        confInput.memsetAsync(byteVal, cap.stream);
        confidence.memsetAsync(byteVal, cap.stream);
        support.memsetAsync(byteVal, cap.stream);
        proposal.memsetAsync(byteVal, cap.stream);
        probability.memsetAsync(byteVal, cap.stream);
        denseCodes.memsetAsync(byteVal, cap.stream);
        denseScales.memsetAsync(byteVal, cap.stream);
        hiddenCodes.memsetAsync(byteVal, cap.stream);
        hiddenScales.memsetAsync(byteVal, cap.stream);
        routerLogits.memsetAsync(byteVal, cap.stream);
        expertCounts.memsetAsync(byteVal, cap.stream);
        expertOffsets.memsetAsync(byteVal, cap.stream);
        origToGrouped.memsetAsync(byteVal, cap.stream);
        groupedSlots.memsetAsync(byteVal, cap.stream);
        groupedWeights.memsetAsync(byteVal, cap.stream);
        swigluCodes.memsetAsync(byteVal, cap.stream);
        swigluScales.memsetAsync(byteVal, cap.stream);
        downOut.memsetAsync(byteVal, cap.stream);
        liveTileIds.memsetAsync(byteVal, cap.stream);
        liveTileExtent.memsetAsync(byteVal, cap.stream);
        partialIds.memsetAsync(byteVal, cap.stream);
        partialValues.memsetAsync(byteVal, cap.stream);
        headActStorage.memsetAsync(byteVal, cap.stream);
    }

    struct Outputs
    {
        std::vector<std::int32_t> proposal;
        std::vector<std::int32_t> support;
        std::vector<float> probability;
        std::vector<float> confidence;
    };

    Outputs run(std::span<const std::int32_t> frontiers, std::span<const std::int32_t> anchors,
        std::span<const std::uint32_t> seats, std::span<const std::uint32_t> depths, int poisonByte)
    {
        poisonAllScratch(poisonByte);
        committedFrontier.upload(frontiers, cap.stream);
        anchor.upload(anchors, cap.stream);
        seat.upload(seats, cap.stream);
        if (servingWindow.size() == 1u)
        {
            serving_step::Window win{};
            for (int r = 0; r < requests; ++r)
            {
                const std::uint32_t m = static_cast<std::uint32_t>((r * 3 + 1) % serving_step::kMaxSeats);
                win.member[r] = m;
                win.step.drafts[m] = depths[static_cast<std::size_t>(r)];
            }
            servingWindow.upload(std::span<const serving_step::Window>(&win, 1u), cap.stream);
        }
        check(cudaGraphLaunch(cap.exec, cap.stream));
        Outputs out{
            std::vector<std::int32_t>(proposal.size()),
            std::vector<std::int32_t>(support.size()),
            std::vector<float>(probability.size()),
            std::vector<float>(confidence.size())};
        proposal.download(out.proposal, cap.stream);
        support.download(out.support, cap.stream);
        probability.download(out.probability, cap.stream);
        confidence.download(out.confidence, cap.stream);
        check(cudaStreamSynchronize(cap.stream));
        return out;
    }
};

void expectBitwiseSeatMatch(const MegaHarness::Outputs &solo, const MegaHarness::Outputs &batched,
    int reqIdx, int proposals, std::uint32_t depth, const char *label)
{
    SCOPED_TRACE(::testing::Message() << label << " req=" << reqIdx << " depth=" << depth);
    for (std::uint32_t k = 0u; k < depth; ++k)
    {
        const std::size_t bi = static_cast<std::size_t>(reqIdx * proposals) + k;
        EXPECT_EQ(batched.proposal[bi], solo.proposal[k]) << "k=" << k;
        EXPECT_EQ(batched.support[bi], solo.support[k]) << "k=" << k;
        EXPECT_EQ(std::memcmp(&batched.probability[bi], &solo.probability[k], sizeof(float)), 0) << "k=" << k;
        EXPECT_EQ(std::memcmp(&batched.confidence[bi], &solo.confidence[k], sizeof(float)), 0) << "k=" << k;
        EXPECT_TRUE(std::isfinite(batched.confidence[bi])) << "k=" << k;
        EXPECT_GE(batched.proposal[bi], 0) << "k=" << k;
        EXPECT_LT(batched.proposal[bi], SyntheticDSparkFixture::kVocab) << "k=" << k;
        EXPECT_FLOAT_EQ(batched.probability[bi], 1.0f) << "k=" << k;
    }
}
} // namespace

/**
 * @test Single-launch Q6_K megakernel graph has 1 node and matches solo P=1 bitwise (0 ULP)
 *       across P=8 uniform M=8, M=16, and ragged dynamic-depth M=23 (all 3 IMMA row passes).
 */
TEST(CUDADeepSeekV4DSparkMegakernelReplay, SingleLaunchGraphAndBatchInvarianceQ6K)
{
    int count = 0;
    check(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0) << "native CUDA integration requires an actual device";
    check(cudaSetDevice(0));
    initializeCUDAHardwareMetadata();

    CapturedGraph initCap;
    SyntheticDSparkFixture fx(true, initCap.stream);

    MegaHarness solo(fx, 1, 101u, true);
    MegaHarness batch8(fx, 8, 102u, true);
    ASSERT_EQ(solo.capturedNodes, 1u);
    ASSERT_EQ(solo.capturedNodeType, cudaGraphNodeTypeKernel);
    ASSERT_EQ(batch8.capturedNodes, 1u);
    ASSERT_EQ(batch8.capturedNodeType, cudaGraphNodeTypeKernel);

    // Distinct frontiers (crossing partial + wrapped 128-key window), anchors, and physical seats.
    const std::array<std::int32_t, 8> frontiers{17, 145, 63, 211, 5, 128, 309, 94};
    const std::array<std::int32_t, 8> anchors{101, 4099, 12345, 29001, 777, 16384, 24577, 32000};
    const std::array<std::uint32_t, 8> seats{7u, 2u, 5u, 0u, 6u, 1u, 4u, 3u};

    struct Case { const char *name; std::array<std::uint32_t, 8> depths; };
    const std::array<Case, 3> cases{{
        {"uniform_M8",  {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u}},
        {"uniform_M16", {2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u}},
        {"ragged_M23",  {1u, 5u, 2u, 4u, 3u, 1u, 2u, 5u}},
    }};

    for (const auto &tc : cases)
    {
        const auto batchedOut = batch8.run(frontiers, anchors, seats, tc.depths, 0xA5);
        int distinctFirstTokens = 0;
        for (int r = 0; r < 8; ++r)
        {
            const std::array<std::int32_t, 1> f1{frontiers[static_cast<std::size_t>(r)]};
            const std::array<std::int32_t, 1> a1{anchors[static_cast<std::size_t>(r)]};
            const std::array<std::uint32_t, 1> s1{seats[static_cast<std::size_t>(r)]};
            const std::array<std::uint32_t, 1> d1{tc.depths[static_cast<std::size_t>(r)]};
            const auto soloOut = solo.run(f1, a1, s1, d1, 0x5A);
            expectBitwiseSeatMatch(soloOut, batchedOut, r, batch8.proposals, tc.depths[static_cast<std::size_t>(r)], tc.name);
            if (r > 0 && batchedOut.proposal[static_cast<std::size_t>(r * batch8.proposals)] != batchedOut.proposal[0])
                ++distinctFirstTokens;
        }
        EXPECT_GT(distinctFirstTokens, 0) << tc.name << " produced degenerate identical tokens across seats";
    }
}

/**
 * @test Single-launch INT8-head megakernel (`headIsQ6K = false`) has 1 graph node, survives
 *       0xA5 / 0x5A scratch poisoning on the exact same captured graph with 0-ULP invariance,
 *       and matches solo P=1 bitwise across ragged dynamic depths.
 */
TEST(CUDADeepSeekV4DSparkMegakernelReplay, DirtyScratchPoisoningAndInt8HeadPlane)
{
    int count = 0;
    check(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0) << "native CUDA integration requires an actual device";
    check(cudaSetDevice(0));
    initializeCUDAHardwareMetadata();

    CapturedGraph initCap;
    SyntheticDSparkFixture fx(false, initCap.stream);

    MegaHarness solo(fx, 1, 201u, true);
    MegaHarness batch4(fx, 4, 202u, true);
    ASSERT_EQ(solo.capturedNodes, 1u);
    ASSERT_EQ(solo.capturedNodeType, cudaGraphNodeTypeKernel);
    ASSERT_EQ(batch4.capturedNodes, 1u);
    ASSERT_EQ(batch4.capturedNodeType, cudaGraphNodeTypeKernel);

    const std::array<std::int32_t, 4> frontiers{23, 189, 127, 71};
    const std::array<std::int32_t, 4> anchors{512, 9999, 18123, 31007};
    const std::array<std::uint32_t, 4> seats{3u, 6u, 1u, 4u};
    const std::array<std::uint32_t, 4> ragged{1u, 3u, 2u, 5u}; // M = 11 (2 head banks)
    const std::array<std::uint32_t, 4> full{5u, 5u, 5u, 5u};   // M = 20 (3 head banks)

    // Replay the exact same retained graph across clean -> 0xA5 -> 0x5A full -> 0xA5 ragged.
    const auto cleanRagged = batch4.run(frontiers, anchors, seats, ragged, 0x00);
    const auto poisonA5Ragged = batch4.run(frontiers, anchors, seats, ragged, 0xA5);
    const auto poison5AFull = batch4.run(frontiers, anchors, seats, full, 0x5A);
    const auto poisonA5AfterFull = batch4.run(frontiers, anchors, seats, ragged, 0xA5);

    for (int r = 0; r < 4; ++r)
    {
        const std::uint32_t d = ragged[static_cast<std::size_t>(r)];
        for (std::uint32_t k = 0u; k < d; ++k)
        {
            const std::size_t bi = static_cast<std::size_t>(r * batch4.proposals) + k;
            EXPECT_EQ(poisonA5Ragged.proposal[bi], cleanRagged.proposal[bi]);
            EXPECT_EQ(poisonA5Ragged.support[bi], cleanRagged.support[bi]);
            EXPECT_EQ(std::memcmp(&poisonA5Ragged.confidence[bi], &cleanRagged.confidence[bi], sizeof(float)), 0);
            EXPECT_EQ(poisonA5AfterFull.proposal[bi], cleanRagged.proposal[bi]);
            EXPECT_EQ(poisonA5AfterFull.support[bi], cleanRagged.support[bi]);
            EXPECT_EQ(std::memcmp(&poisonA5AfterFull.confidence[bi], &cleanRagged.confidence[bi], sizeof(float)), 0);
        }
        // Full replay must also match solo P=1 at depth=5 (and ragged replay matches solo at depth=d).
        const std::array<std::int32_t, 1> f1{frontiers[static_cast<std::size_t>(r)]};
        const std::array<std::int32_t, 1> a1{anchors[static_cast<std::size_t>(r)]};
        const std::array<std::uint32_t, 1> s1{seats[static_cast<std::size_t>(r)]};
        const std::array<std::uint32_t, 1> dR{d};
        const std::array<std::uint32_t, 1> d5{5u};
        const auto soloRagged = solo.run(f1, a1, s1, dR, 0x5A);
        const auto soloFull = solo.run(f1, a1, s1, d5, 0xA5);
        expectBitwiseSeatMatch(soloRagged, cleanRagged, r, batch4.proposals, d, "int8_ragged_M11");
        expectBitwiseSeatMatch(soloFull, poison5AFull, r, batch4.proposals, 5u, "int8_full_M20");
    }
}
} // namespace llaminar2::test
