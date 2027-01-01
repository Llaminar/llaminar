/**
 * @file Test__DeepSeekV4CUDAKernels.cpp
 * @brief CUDA replay of the DeepSeek-V4 compact-KV kernels against the CPU bundle.
 *
 * Recorded inputs are replayed through the production CUDA kernels on an
 * explicit non-default stream and compared with the CPU implementation:
 *  - QAT post-operations (FP8 nope + BF16 rope, Hadamard + FP4) and the raw
 *    window packer are byte-exact across backends;
 *  - the compressor's packed pool is identical for every prefill chunking
 *    (blocks straddling chunks read the carried 2*ratio state);
 *  - indexer scores are bit-identical to the CPU bundle (exact FP4 block dots,
 *    fused head accumulation), so selections match exactly, and the bounded
 *    score scratch (passes of scoreRows rows) selects exactly what one
 *    unbounded pass selects;
 *  - integer (IMMA) indexer scores stay bit-identical for partial head tiles,
 *    wide keys and extreme query magnitudes;
 *  - tensor-core sparse attention over chunk kv + packed ring/pool matches the
 *    CPU result, is chunking-invariant and launches one CTA per (row, 16-head
 *    group);
 *  - the frontier-only (model_state) CUDA cache publishes no K/V conversion
 *    scratch and advances its device frontier exactly once per forward, at
 *    the terminal layer, with device-owned real row counts.
 * Reset and repeated replay are covered by rerunning the same buffers.
 */
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DSparkCommittedSuffix.h"
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.h"
#include "kernels/HybridKVCacheConfig.h"
#include "kernels/IKVCache.h"
#include "kernels/IHybridKVCache.h"
#include "kernels/KernelFactory.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "config/DeepSeekV4RoutedPrefillArithmetic.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4DecodeLayout.h"
#include "kernels/deepseek4/DeepSeekV4GridVisits.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8WeightEncoding.h"

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttention.h"
#include "DeepSeekV4StandaloneIngressReplay.h"
#include "DeepSeekV4StandaloneFusedWoReplay.h"
#include "backends/BackendManager.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4CountedPreAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4FusedWo.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "kernels/cuda/moe/CUDAPrefillCpuHandover.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DraftExit.h"
#include "kernels/cuda/deepseek4/CUDANextNSplitProposal.h"
#include "kernels/cuda/deepseek4/CUDANextNStepEntry.h"
#include "loaders/DeepSeekV4ProjectionFP8Source.h"
#include "collective/LocalTPContext.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "app/MPIProcessSession.h"
#include "utils/MPIContext.h"
#include <barrier>
#include <thread>
#endif

using namespace llaminar2::deepseek4;

namespace llaminar2::test
{
    struct QuantizedVerifierFormatCase;
    cudaError_t recordDeepSeekV4VariableIndexQueryCut(const deepseek4::HeadNormRopeArgs &, cudaStream_t);
    cudaError_t recordDeepSeekV4IndexKeyCut(const float *, unsigned, std::uint8_t *, cudaStream_t);
    cudaError_t recordDeepSeekV4IndexQueryProjectionCut(const deepseek4::HeadNormRopeArgs &a, cudaStream_t stream,
        deepseek4::IndexerArithmetic mode = deepseek4::IndexerArithmetic::Exact);
}

// Named, not anonymous: the included replays define classes with members of these types.
namespace deepseek4_kernels_test
{
#define CUDA_OK(expr) ASSERT_EQ((expr), cudaSuccess) << #expr

std::vector<float> randomVector(std::size_t n, unsigned seed, float scale = 1.0f)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto &x : v) x = dist(rng);
    return v;
}

/** @brief RAII device buffer. */
template <typename T> struct DeviceBuffer
{
    T *data = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(std::size_t n) : count(n)
    {
        if (cudaMalloc(reinterpret_cast<void **>(&data), std::max<std::size_t>(1, n) * sizeof(T)) != cudaSuccess)
            data = nullptr;
    }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

/**
 * @brief Mean time of a launch in microseconds, with a warm and with a cold L2.
 *
 * Repeating one launch keeps the weights in the L2 that all rows share. In a model, the other layers have replaced them. For the cold time, a fill that is larger
 * than the L2 goes before every launch, and the time of the fills alone is subtracted.
 */
template <class Launch>
std::array<double, 2> warmAndColdMicroseconds(cudaStream_t stream, const Launch &launch)
{
    constexpr int repeats = 200;
    DeviceBuffer<std::uint8_t> flush(std::size_t{128} << 20);
    const auto mean = [&](bool fill, bool run) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("the stream failed before the timing");
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
        {
            if (fill && cudaMemsetAsync(flush.data, i & 255, flush.count, stream) != cudaSuccess) throw std::runtime_error("the L2 flush failed");
            if (run && !launch()) throw std::runtime_error("a timed launch failed");
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("a timed launch failed on the device");
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / repeats;
    };
    const double warm = mean(false, true), both = mean(true, true), fills = mean(true, false);
    return {warm, both - fills};
}
} // namespace deepseek4_kernels_test
using namespace deepseek4_kernels_test;

class DeepSeekV4CUDAKernels : public ::testing::Test
{
protected:
    /** @brief Replay the retained production post against original standalone operators.
     * @param packedFormat Original deterministic packed fixture format name.
     * @param intermediate Actual expert width, selecting the original narrow or split-K Down equation.
     * @param allFloatingRoles Also exercise all original packed/floating shared and routed combinations.
     * @param topK Original router slots per row; the roster always holds one more expert.
     */
    void replayPackedDecodePost(const char *packedFormat, int intermediate, bool allFloatingRoles, int topK = 2);

    /** @brief Prepared MXFP4 routed shape, including adjacent generic geometries. */
    /** @brief Routed MXFP4 replay shape; edgeExponents forces E8M0 bytes outside the exact power-of-two fold domain. */
    struct RoutedMXFP4Shape { int hidden, intermediate; bool edgeExponents = false; };


    enum class IndexerReplayGeometry { DeepGrid, Shape };
    void replayPartitionedIndexer(int context, int capacity, int deepRows, int idxWidth, int idxHeads,
        IndexerReplayGeometry geometry);

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
    /** @brief Fixture-only participants borrow the communicator for the entire capture/replay lifetime. */
    struct PeerReplay
    {
        llaminar2::ILocalTPContext &tp;
        int participant;
        std::barrier<> &ready;
    };
    const PeerReplay *peer_ = nullptr;
    enum class GroupedReplay { Mixer, JoinedHCA, JoinedWindow, TransposedWindow, JoinedCSA, JoinedDecoded, TerminalWindow, TerminalHCA,
        InteriorHCA, InteriorCSA, ExactWindow, ExactHCA, ExactCSA, GeneralWindow, GeneralHCA, GeneralCSA,
        VariableWindow, VariableHCA, VariableCSA, MappedVerifier };
    static constexpr bool usesVariableHeads(GroupedReplay scenario) noexcept
    {
        return scenario == GroupedReplay::VariableWindow || scenario == GroupedReplay::VariableHCA ||
            scenario == GroupedReplay::VariableCSA;
    }
    static constexpr bool usesGeneralIngress(GroupedReplay scenario) noexcept
    {
        return scenario == GroupedReplay::GeneralWindow || scenario == GroupedReplay::GeneralHCA ||
            scenario == GroupedReplay::GeneralCSA;
    }
    static constexpr bool groupedTerminal(GroupedReplay scenario) noexcept
    {
        return scenario == GroupedReplay::JoinedDecoded || scenario == GroupedReplay::TerminalWindow ||
            scenario == GroupedReplay::TerminalHCA;
    }
    static constexpr bool usesExactTrunk(GroupedReplay scenario) noexcept
    {
        return usesGeneralIngress(scenario) || usesVariableHeads(scenario) || scenario == GroupedReplay::ExactWindow ||
            scenario == GroupedReplay::ExactHCA || scenario == GroupedReplay::ExactCSA || scenario == GroupedReplay::MappedVerifier;
    }
    enum class WoReplay { Split, NativeDirect, NativeQ8 };
    void replayGroupedPost(GroupedReplay scenario, int capacity = 256, WoReplay woMode = WoReplay::Split, bool priorTape = false);
    void replayCountedPreSum(GroupedReplay scenario, WoReplay woMode, DeviceBuffer<float> &postTrunk,
        const llaminar2::deepseek4::cuda::PackedPrefillPostAttentionProgram &post,
        const llaminar2::deepseek4::cuda::PackedPrefillPostAttentionProgram &oraclePost, DeviceBuffer<int> &visits,
        llaminar2::DeviceRowRange rows, DeviceBuffer<int> &live, int ordinal, std::uint64_t generation, bool priorTape = false,
        const llaminar2::deepseek4::cuda::PackedPrefillPostAttentionProgram *keptPost = nullptr, DeviceBuffer<int> *keptRow = nullptr);
#endif
#if CUDART_VERSION >= 13000
    /** @brief Same 1M history, compact carries and reference graphs for both fixed-row grids. */
    void replayFixedPreSum(DecodeAttentionLayout layout);
    void replayHopperPost(bool flow);
#endif
    enum class HeadReplay { Original, MappedRoot, MappedReceiver, Direct, InlineSum };
    void replayHeadIngress(HeadReplay transport, int width = 256);
    enum class PackedPostReplay { Arithmetic, PortablePreSum, PublishedVerifier };

    /** @brief Replay arithmetic or observe the joined native graph's submitted work. */
    void replayPackedPrefillPost(int capacity, bool replayChunkExtents, int routerExperts = 0,
        std::optional<RoutedMXFP4Shape> mxShape = std::nullopt,
        PackedPostReplay mode = PackedPostReplay::Arithmetic);

    /** @brief Compare fixed-format ingress replays, optionally with the BF16 q_a seam/reset matrix. */
    template<bool ExactQueryA> void replayResidentPrefillIngress();
    template<bool Packed = false, bool PairedQuery = false>
    void replayHopperPrefillIngress(llaminar2::cuda::FloatingDecodeProjection::Encoding qa,
        llaminar2::cuda::FloatingDecodeProjection::Encoding qb,
        const llaminar2::test::QuantizedVerifierFormatCase *packedQA = nullptr,
        const llaminar2::test::QuantizedVerifierFormatCase *packedQB = nullptr, bool smoke = false,
        const llaminar2::test::QuantizedVerifierFormatCase *packedHC = nullptr,
        const llaminar2::test::QuantizedVerifierFormatCase *packedKV = nullptr,
        llaminar2::cuda::FloatingDecodeProjection::Encoding kvEncoding =
            llaminar2::cuda::FloatingDecodeProjection::Encoding::BF16);

    void SetUp() override
    {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_FAIL() << "CUDA integration suite requires a CUDA device";
        llaminar2::initializeCUDAHardwareMetadata(); // Done by the backend in the product. Projections choose their grid from it.
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), cudaSuccess);
        cpu_ = createCPUDeepSeekV4Kernels();
        gpu_ = createCUDADeepSeekV4Kernels();
    }
    void TearDown() override
    {
        if (stream_) cudaStreamDestroy(stream_);
    }

    template <typename T> T *upload(DeviceBuffer<T> &buffer, const std::vector<T> &host)
    {
        EXPECT_EQ(cudaMemcpyAsync(buffer.data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream_),
                  cudaSuccess);
        return buffer.data;
    }
    template <typename T> std::vector<T> download(const DeviceBuffer<T> &buffer)
    {
        std::vector<T> host(buffer.count);
        EXPECT_EQ(cudaMemcpyAsync(host.data(), buffer.data, host.size() * sizeof(T), cudaMemcpyDeviceToHost, stream_),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        return host;
    }

    /** @brief Decode component fixtures stop before the collective. Check the unfinished pre-sum directly. */
    void checkDecodePreSum(const DeviceBuffer<int> &visits, bool executed)
    {
        const auto control = download(visits);
        const auto *words = control.data() + GridVisit::offset(GridPhase::Decode);
        EXPECT_EQ(words[GridVisit::Fault], 0);
        EXPECT_EQ(words[GridVisit::ExpectPost], int(executed));
        EXPECT_EQ(words[GridVisit::Pre], int(executed));
        EXPECT_EQ(words[GridVisit::ActiveRows], int(executed));
        EXPECT_EQ(words[GridVisit::PreBlocks] > 0, executed);
        EXPECT_EQ(words[GridVisit::Post], 0);
    }

    /** @brief Initialize the post-only fixture to a known pre-sum observation at its sum boundary. */
    void seedDecodePost(DeviceBuffer<int> &visits)
    {
        std::vector<int> row(visits.count);
        GridVisit{row.data() + GridVisit::offset(GridPhase::Decode), 0, 1}.observe<GridRegion::PreSum>(1, 17);
        upload(visits, row);
    }

    /** @brief Read the real grid cursor after a complete one-layer test replay, including disabled nodes. */
    GridTotals observedGrids(const DeviceBuffer<int> &visits, GridPhase phase, int rows)
    {
        const auto control = download(visits);
        GridTotals totals{};
        EXPECT_TRUE(GridVisit::read(control.data(), phase, 1, totals));
        EXPECT_EQ(totals.rows, rows);
        EXPECT_EQ(totals.pre, unsigned(rows > 0));
        EXPECT_EQ(totals.post, unsigned(rows > 0));
        return totals;
    }

    cudaStream_t stream_ = nullptr;
    std::unique_ptr<IDeepSeekV4Kernels> cpu_, gpu_;
};

TEST_F(DeepSeekV4CUDAKernels, QATPostOperationsAreByteExact)
{
    // Positions 0 make the rotation the identity on both backends, isolating QAT.
    const int rows = 5;
    const RopePolicy rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    std::vector<std::int32_t> pos(rows, 0);
    DeviceBuffer<std::int32_t> dPos(rows);
    upload(dPos, pos);
    for (auto quant : {ActivationQuant::FP8NopeBF16Rope, ActivationQuant::HadamardFP4})
    {
        const int heads = quant == ActivationQuant::HadamardFP4 ? 64 : 1;
        const int dim = quant == ActivationQuant::HadamardFP4 ? 128 : 512;
        auto data = randomVector(static_cast<std::size_t>(rows) * heads * dim, 7, 2.0f);
        data[3] = 1e-30f;
        auto cpu = data;
        HeadNormRopeArgs a{{rows, nullptr}, heads, dim, false, 1e-6f, nullptr, rope, false, quant, pos.data(), cpu.data()};
        cpu_->headNormRope(a, nullptr);
        DeviceBuffer<float> dData(data.size());
        a.positions = dPos.data;
        a.data = upload(dData, data);
        gpu_->headNormRope(a, stream_);
        const auto gpu = download(dData);
        for (std::size_t i = 0; i < gpu.size(); ++i) ASSERT_EQ(gpu[i], cpu[i]) << static_cast<int>(quant) << " at " << i;
    }
}

/** @brief Replay adversarial projection words against the unchanged CTA CUDA implementation. */
TEST_F(DeepSeekV4CUDAKernels, CountedIndexQueryProjectionCutReplay)
{
    constexpr int rows = 5, heads = 11; // 55 heads: a non-power-of-two and a partial final CTA.
    const std::vector<std::int32_t> pos{0, 3, 4095, 8193, 32767};
    DeviceBuffer<std::int32_t> positions(rows);
    upload(positions, pos);
    for (const int width : {32, 64, 128, 256, 512})
    {
        const auto cells = static_cast<std::size_t>(rows) * heads * width;
        auto input = randomVector(cells + 2, 7103 + width, 0.125f);
        auto *const values = input.data() + 1;
        std::fill_n(values, width, +0.0f);
        std::fill_n(values + width, width, -0.0f);
        for (int c = 0; c < width; ++c)
        {
            values[2 * width + c] = (c & 1) ? -0.125f : +0.125f;
            values[3 * width + c] = qat::floatOf((c & 1 ? 0x80000000u : 0u) | (1u + 123457u * (c % 32)));
        }
        // Largest finite impulse does not overflow a butterfly. The original
        // CTA applies its ordinary arithmetic to non-finite projections too;
        // it does not trap on a NaN/Inf input word. Match its raw publication.
        for (int h = 4; h <= 8; ++h) std::fill_n(values + h * width, width, 0.0f);
        values[4 * width] = std::numeric_limits<float>::max();
        values[5 * width] = -std::numeric_limits<float>::max();
        values[6 * width] = qat::floatOf(0x7f800000u);
        values[7 * width] = qat::floatOf(0xff800000u);
        values[8 * width] = qat::floatOf(0x7fc00100u);
        DeviceBuffer<float> ref(input.size()), candidate(input.size()), variable(input.size());
        for (const auto mode : {IndexerArithmetic::Exact, IndexerArithmetic::HopperDirectQuery})
        for (const int rotary : {0, 2, width / 2 + 2, width})
        {
            const bool direct = mode == IndexerArithmetic::HopperDirectQuery;
            if (direct && width != 128) continue;
            SCOPED_TRACE(::testing::Message() << "width=" << width << " rope=" << rotary << " direct=" << direct);
            const auto rope = rotary ? RopePolicy::make(rotary, 10000.0f, 4096, 8.0f, 32.0f, 1.0f) :
                RopePolicy{.ropeDim = 0};
            HeadNormRopeArgs a{{rows, nullptr}, heads, width, false, 1.e-6f, nullptr, rope, rotary == width,
                              direct ? ActivationQuant::HadamardE4M3 : ActivationQuant::HadamardFP4,
                              positions.data, candidate.data + 1};
            DeviceBuffer<std::uint8_t> keys(8 + rows * heads * kHopperIndexerFormat.entryBytes());
            int device = -1;
            CUDA_OK(cudaGetDevice(&device));
            llaminar2::CUDAGraphCapture graph(stream_, device);
            ASSERT_TRUE(graph.beginCapture());
            CUDA_OK(llaminar2::test::recordDeepSeekV4IndexQueryProjectionCut(a, stream_, mode));
            if (!direct)
            {
                auto rolled = a;
                rolled.data = variable.data + 1;
                if (!rotary) rolled.positions = nullptr;
                CUDA_OK(llaminar2::test::recordDeepSeekV4VariableIndexQueryCut(rolled, stream_));
            }
            if (direct) CUDA_OK(llaminar2::test::recordDeepSeekV4IndexKeyCut(a.data, rows * heads, keys.data + 4, stream_));
            ASSERT_TRUE(graph.endCapture());
            ASSERT_TRUE(graph.instantiate());
            auto original = a;
            original.data = ref.data + 1;
            if (direct)
            {
                // Independent direct-query reference: original CTA RoPE, then
                // host Sylvester butterflies, without the FP4 projection cut.
                original.quant = ActivationQuant::None;
                std::fill_n(values + 3 * width, 6 * width, 0.125f); // finite head contract
            }
            for (float guard : {-913.125f, 2039.5f})
            {
                input.front() = input.back() = guard;
                upload(ref, input);
                upload(candidate, input);
                if (!direct) upload(variable, input);
                std::vector<std::uint8_t> packed(keys.count, guard < 0.f ? 0x59 : 0xba);
                if (direct) upload(keys, packed);
                gpu_->headNormRope(original, stream_);
                ASSERT_TRUE(graph.launch());
                auto expected = download(ref);
                if (direct)
                {
                    for (int h = 0; h < rows * heads; ++h)
                    {
                        auto *head = expected.data() + 1 + h * width;
                        qat::hadamard(head, width);
                        qat::packIndexerKey(kHopperIndexerFormat, head, packed.data() + 4 + h * 132);
                    }
                    ASSERT_EQ(download(keys), packed);
                }
                if (!direct)
                {
                    const auto rolled = download(variable);
                    ASSERT_EQ(std::memcmp(expected.data(), rolled.data(), expected.size() * sizeof(float)), 0);
                }
                const auto actual = download(candidate);
                ASSERT_EQ(qat::bitsOf(actual.front()), qat::bitsOf(guard));
                ASSERT_EQ(qat::bitsOf(actual.back()), qat::bitsOf(guard));
                ASSERT_TRUE(std::any_of(expected.begin() + 1 + 11 * width, expected.end() - 1,
                    [](float x) { return std::isfinite(x) && x != 0.0f; }));
                for (std::size_t i = 0; i < actual.size(); ++i)
                    ASSERT_EQ(qat::bitsOf(actual[i]), qat::bitsOf(expected[i])) << "word=" << i;
            }
        }
        const HeadNormRopeArgs bad{{rows, nullptr}, heads, 96, false, 1.e-6f, nullptr, {}, false,
                                  ActivationQuant::HadamardFP4, positions.data, candidate.data + 1};
        EXPECT_THROW(gpu_->headNormRope(bad, stream_), std::invalid_argument);
        EXPECT_THROW(llaminar2::test::recordDeepSeekV4IndexQueryProjectionCut(bad, stream_), std::invalid_argument);
    }

    // Replay the real P6 arithmetic frontier that the nominal random vectors
    // missed: switching the odd rotary FMA moves an E2M1 rounding decision.
    constexpr std::array<std::uint32_t, 128> tieWords{
#include "data/DeepSeekV4IndexQueryRopeTie.inc"
    };
    std::vector<float> tie(tieWords.size());
    std::transform(tieWords.begin(), tieWords.end(), tie.begin(), qat::floatOf);
    DeviceBuffer<float> tieReference(tie.size()), tieCandidate(tie.size());
    const auto rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    upload(positions, std::vector<std::int32_t>{3248});
    HeadNormRopeArgs a{{1, nullptr}, 1, 128, false, 1.e-6f, nullptr, rope, false, ActivationQuant::HadamardFP4,
                      positions.data, upload(tieReference, tie)};
    gpu_->headNormRope(a, stream_);
    DeviceBuffer<float> tieVariable(tie.size());
    auto rolled = a;
    rolled.data = upload(tieVariable, tie);
    a.data = upload(tieCandidate, tie);
    int device = -1;
    CUDA_OK(cudaGetDevice(&device));
    llaminar2::CUDAGraphCapture graph(stream_, device);
    ASSERT_TRUE(graph.beginCapture());
    CUDA_OK(llaminar2::test::recordDeepSeekV4IndexQueryProjectionCut(a, stream_));
    CUDA_OK(llaminar2::test::recordDeepSeekV4VariableIndexQueryCut(rolled, stream_));
    ASSERT_TRUE(graph.endCapture());
    ASSERT_TRUE(graph.instantiate());
    ASSERT_TRUE(graph.launch());
    const auto expected = download(tieReference), actual = download(tieCandidate);
    ASSERT_EQ(qat::bitsOf(expected[112]), qat::bitsOf(0.25f));
    const auto variable = download(tieVariable);
    ASSERT_EQ(std::memcmp(expected.data(), variable.data(), expected.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)), 0);
}

/**
 * @test q_a_norm normalizes q_lora_rank (1024 in DeepSeek-V4-Flash) channels,
 * wider than the RoPE/QAT staging buffer; the real checkpoint failed graph
 * materialization because the GPU rejected it. A plain norm runs in place.
 */
TEST_F(DeepSeekV4CUDAKernels, PlainNormWiderThanTheStagingBufferMatchesCPU)
{
    const int rows = 7;
    RopePolicy no_rope;
    no_rope.ropeDim = 0;
    for (const int dim : {kMaxHeadDim + 32, 1024, 1536})
    {
        auto data = randomVector(static_cast<std::size_t>(rows) * dim, 23, 3.0f);
        auto gain = randomVector(static_cast<std::size_t>(dim), 29, 1.0f);
        auto cpu = data;
        HeadNormRopeArgs a{{rows, nullptr}, 1, dim, true, 1e-6f, gain.data(), no_rope, false, ActivationQuant::None,
                           nullptr, cpu.data()};
        cpu_->headNormRope(a, nullptr);
        DeviceBuffer<float> dData(data.size()), dGain(gain.size());
        a.gain = upload(dGain, gain);
        a.data = upload(dData, data);
        gpu_->headNormRope(a, stream_);
        const auto gpu = download(dData);
        for (std::size_t i = 0; i < gpu.size(); ++i)
            ASSERT_NEAR(gpu[i], cpu[i], 2e-5f * std::max(1.0f, std::fabs(cpu[i]))) << dim << " at " << i;
    }
    // RoPE or QAT on a head wider than the staging buffer stays rejected.
    std::vector<float> wide(1024, 1.0f);
    DeviceBuffer<float> dWide(wide.size());
    HeadNormRopeArgs rejected{{1, nullptr}, 1, 1024, true, 1e-6f, nullptr, no_rope, false,
                              ActivationQuant::HadamardFP4, nullptr, upload(dWide, wide)};
    EXPECT_THROW(gpu_->headNormRope(rejected, stream_), std::invalid_argument);
}

TEST_F(DeepSeekV4CUDAKernels, RawStorePacksByteExactAndKeepsTheLastWindow)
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

TEST_F(DeepSeekV4CUDAKernels, CompressorPoolIsChunkingInvariantOnDevice)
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
            const auto run = [&](int chunk) {
                upload(dPool, std::vector<std::uint8_t>(dPool.count, 0));
                for (int start = 0; start < seq; start += chunk)
                {
                    const int rows = std::min(chunk, seq - start);
                    std::vector<std::int32_t> pos(rows);
                    for (int r = 0; r < rows; ++r) pos[r] = start + r;
                    upload(dPos, pos);
                    const std::size_t at = static_cast<std::size_t>(start) * width;
                    gpu_->compressorPool({{rows, nullptr}, g, dPos.data, dKV.data + at, dScore.data + at, dApe.data,
                                          dStateKV.data, dStateScore.data, dGain.data, 1e-6f, rope, dPool.data},
                                         stream_);
                    gpu_->compressorStore({{rows, nullptr}, g, dPos.data, dKV.data + at, dScore.data + at, dApe.data,
                                           dStateKV.data, dStateScore.data}, stream_);
                }
                return download(dPool);
            };
            const auto whole = run(seq);
            for (int chunk : {1, 5, 7, 129}) EXPECT_EQ(run(chunk), whole) << "ratio " << ratio << " chunk " << chunk;
        }
}

TEST_F(DeepSeekV4CUDAKernels, IndexerScoresAreBitIdenticalAndBoundedPassesSelectExactly)
{
    const int heads = 64, dim = 128, topK = 16, rows = 37, poolRows = 300;
    const PackedIndexerKeyFormat format{dim};
    auto query = randomVector(static_cast<std::size_t>(rows) * heads * dim, 31);
    for (int t = 0; t < rows * heads; ++t) qat::apply(ActivationQuant::HadamardFP4, &query[t * dim], dim, 0);
    auto weights = randomVector(static_cast<std::size_t>(rows) * heads, 32);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
    for (int b = 0; b < poolRows; ++b)
    {
        // Every fifth key duplicates its predecessor: exact score ties must
        // resolve to the lower block id on both backends.
        auto key = randomVector(dim, 1000 + (b % 5 == 4 ? b - 1 : b));
        qat::hadamard(key.data(), dim);
        qat::packIndexerKey(format, key.data(), &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    }
    std::vector<std::int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = 1100 + r; // up to 284 visible blocks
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
        upload(dSelected, std::vector<std::int32_t>(cpuSelected.size(), -7));
        gpu_->indexerTopK(a, stream_);
        EXPECT_EQ(download(dSelected), cpuSelected) << "scoreRows " << scoreRows;
        if (scoreRows == rows)
        {
            // Every visible score (cancelling signed dots, unequal block scales)
            // is the same binary32 word on both backends.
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

/**
 * @test The captured indexer-score grid is bounded independently of the pool
 * capacity, and its grid-stride sweep scores bit-identically.
 *
 * Regression: the score kernel launched one CTA per 256 pool blocks of the
 * context capacity (1,024 per row at 1M), and each CTA staged the 32 KiB
 * query before testing visibility. The pool here needs 300 CTAs per row; the
 * captured kernel node must submit kDeepSeekV4IndexerScoreMaxBlocksPerRow,
 * and rows whose visible extent exceeds one sweep, one CTA, or nothing at all
 * must reproduce the CPU scores and selections exactly.
 */
TEST_F(DeepSeekV4CUDAKernels, IndexerScoreGridIsBoundedAndSweepsVisibleBlocksExactly)
{
    const int heads = 64, dim = 128, topK = 16, ratio = 4;
    const int poolRows = 300 * kDeepSeekV4IndexerScoreThreads;
    ASSERT_EQ(deepSeekV4IndexerScoreGridX(poolRows), kDeepSeekV4IndexerScoreMaxBlocksPerRow);
    // Visible blocks per row: none, one, one CTA plus one, more than one
    // sweep, and the complete pool.
    const std::vector<int> visible{0, 1, kDeepSeekV4IndexerScoreThreads + 1,
                                   kDeepSeekV4IndexerScoreMaxBlocksPerRow * kDeepSeekV4IndexerScoreThreads + 77,
                                   poolRows};
    const int rows = static_cast<int>(visible.size());
    const PackedIndexerKeyFormat format{dim};
    auto query = randomVector(static_cast<std::size_t>(rows) * heads * dim, 41);
    for (int t = 0; t < rows * heads; ++t) qat::apply(ActivationQuant::HadamardFP4, &query[t * dim], dim, 0);
    const auto weights = randomVector(static_cast<std::size_t>(rows) * heads, 42);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
    for (int b = 0; b < poolRows; ++b)
    {
        auto key = randomVector(dim, 5000 + b % 4099);
        qat::hadamard(key.data(), dim);
        qat::packIndexerKey(format, key.data(), &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    }
    // Decode-shaped rows at independent positions (no contiguous chunk).
    std::vector<std::int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = visible[r] * ratio; // (pos + 1) / ratio == visible
    const float weightScale = 1.0f / std::sqrt(static_cast<float>(dim * heads));
    std::vector<std::int32_t> cpuSelected(static_cast<std::size_t>(rows) * topK);
    std::vector<float> cpuScores(static_cast<std::size_t>(rows) * poolRows, NAN);
    IndexerTopKArgs a{{rows, nullptr}, heads, format, ratio, topK, poolRows, rows, pos.data(), query.data(),
                      weights.data(), weightScale, pool.data(), cpuScores.data(), cpuSelected.data()};
    cpu_->indexerTopK(a, nullptr);

    DeviceBuffer<std::int32_t> dPos(rows), dSelected(cpuSelected.size());
    DeviceBuffer<float> dQuery(query.size()), dWeights(weights.size()), dScores(cpuScores.size());
    DeviceBuffer<std::uint8_t> dPool(pool.size());
    a.positions = upload(dPos, pos);
    a.query = upload(dQuery, query);
    a.weights = upload(dWeights, weights);
    a.pool = upload(dPool, pool);
    a.scores = dScores.data;
    a.selected = dSelected.data;
    upload(dSelected, std::vector<std::int32_t>(cpuSelected.size(), -7));
    CUDA_OK(cudaStreamSynchronize(stream_));

    cudaGraph_t graph = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    gpu_->indexerTopK(a, stream_);
    CUDA_OK(cudaStreamEndCapture(stream_, &graph));
    std::size_t count = 0;
    CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &count));
    std::vector<dim3> grids;
    for (auto node : nodes)
    {
        cudaGraphNodeType type{};
        CUDA_OK(cudaGraphNodeGetType(node, &type));
        ASSERT_EQ(type, cudaGraphNodeTypeKernel);
        cudaKernelNodeParams params{};
        CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
        grids.push_back(params.gridDim);
    }
    // One pass: one score node and one select node.
    ASSERT_EQ(grids.size(), 2u);
    const auto score = std::find_if(grids.begin(), grids.end(), [](const dim3 &g) { return g.y > 1; });
    ASSERT_NE(score, grids.end());
    EXPECT_EQ(score->x, static_cast<unsigned>(kDeepSeekV4IndexerScoreMaxBlocksPerRow));
    EXPECT_EQ(score->y, static_cast<unsigned>(rows));
    EXPECT_EQ(score->z, 1u);

    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_OK(cudaGraphLaunch(exec, stream_));
    EXPECT_EQ(download(dSelected), cpuSelected);
    const auto gpuScores = download(dScores);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < visible[r]; ++b)
        {
            const std::size_t at = static_cast<std::size_t>(r) * poolRows + b;
            ASSERT_EQ(qat::bitsOf(gpuScores[at]), qat::bitsOf(cpuScores[at])) << "row " << r << " block " << b;
        }
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
}

/**
 * @test Ordered top-k emission is exact when threshold ties span every thread range.
 *
 * Every pool key is identical, so every visible score ties at the threshold.
 * The parallel emission must still return the lowest block ids in ascending
 * order, exactly as the CPU and the former single-thread scan do. Visible
 * extents cover fewer blocks than threads, one per thread, and uneven ranges.
 */
TEST_F(DeepSeekV4CUDAKernels, IndexerSelectionOfUniformScoresTakesLowestIds)
{
    const int heads = 4, dim = 128, topK = 37, ratio = 4, poolRows = 5000;
    const std::vector<int> visible{1, 36, 37, 255, 256, 1000, 4999, 5000};
    const int rows = static_cast<int>(visible.size());
    const PackedIndexerKeyFormat format{dim};
    auto query = randomVector(static_cast<std::size_t>(rows) * heads * dim, 61);
    for (int t = 0; t < rows * heads; ++t) qat::apply(ActivationQuant::HadamardFP4, &query[t * dim], dim, 0);
    std::vector<float> weights(static_cast<std::size_t>(rows) * heads, 1.0f);
    auto key = randomVector(dim, 62);
    qat::hadamard(key.data(), dim);
    std::vector<std::uint8_t> one(format.entryBytes());
    qat::packIndexerKey(format, key.data(), one.data());
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
    for (std::size_t i = 0; i < pool.size(); ++i) pool[i] = one[i % one.size()];
    std::vector<std::int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = visible[r] * ratio;
    std::vector<std::int32_t> cpuSelected(static_cast<std::size_t>(rows) * topK);
    std::vector<float> cpuScores(static_cast<std::size_t>(rows) * poolRows, NAN);
    IndexerTopKArgs a{{rows, nullptr}, heads, format, ratio, topK, poolRows, rows, pos.data(), query.data(),
                      weights.data(), 0.125f, pool.data(), cpuScores.data(), cpuSelected.data()};
    cpu_->indexerTopK(a, nullptr);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < topK; ++i)
            ASSERT_EQ(cpuSelected[static_cast<std::size_t>(r) * topK + i], i < visible[r] ? i : -1);

    DeviceBuffer<std::int32_t> dPos(rows), dSelected(cpuSelected.size());
    DeviceBuffer<float> dQuery(query.size()), dWeights(weights.size()), dScores(cpuScores.size());
    DeviceBuffer<std::uint8_t> dPool(pool.size());
    a.positions = upload(dPos, pos);
    a.query = upload(dQuery, query);
    a.weights = upload(dWeights, weights);
    a.pool = upload(dPool, pool);
    a.scores = dScores.data;
    a.selected = dSelected.data;
    upload(dSelected, std::vector<std::int32_t>(cpuSelected.size(), -7));
    gpu_->indexerTopK(a, stream_);
    EXPECT_EQ(download(dSelected), cpuSelected);
}

namespace
{
/**
 * @brief Host emulation of one warp's single-row grouped-projection arithmetic.
 * @details Lane l accumulates columns l, l + 32, ... with the kernel's
 * per-element operations, then the XOR tree v[l] += v[l ^ s] for
 * s = 16 .. 1 folds the lanes; lane 0 holds the result.
 */
float warpProjection(WeightFormat format, const void *weight, int output, int width, const float *x)
{
    float lanes[32];
    for (int lane = 0; lane < 32; ++lane)
    {
        float acc = 0.0f;
        for (int c = lane; c < width; c += 32)
        {
            if (format == WeightFormat::Q8_0)
            {
                const auto *b = static_cast<const std::uint8_t *>(weight) +
                                (static_cast<std::size_t>(output) * (width / 32) + c / 32) * math::kQ8BlockBytes;
                const float d = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                const float q = static_cast<float>(static_cast<std::int8_t>(b[2 + c % 32]));
                acc = std::fma(d, q * x[c], acc);
            }
            else
            {
                const std::size_t at = static_cast<std::size_t>(output) * width + c;
                const float w = format == WeightFormat::BF16
                    ? math::bf16ToFloat(static_cast<const std::uint16_t *>(weight)[at])
                    : static_cast<const float *>(weight)[at];
                acc = std::fma(w, x[c], acc);
            }
        }
        lanes[lane] = acc;
    }
    for (int stride = 16; stride > 0; stride /= 2)
    {
        float next[32];
        for (int lane = 0; lane < 32; ++lane) next[lane] = lanes[lane] + lanes[lane ^ stride];
        std::copy(next, next + 32, lanes);
    }
    return lanes[0];
}
} // namespace

/**
 * @test Retained row-tiled grouped projection replays the original lane order bit for bit.
 *
 * Regression: one warp per (row, output) re-read every weight row for every
 * prefill token; on the release model it took about 82% of prefill GPU time.
 * The tiled kernel reads each weight once per 16 rows. Rows, outputs and
 * columns exercise partial row tiles, a partial output tile, live rows below
 * the admitted extent and (BF16/FP32) a width that is not a multiple of 32.
 */
TEST_F(DeepSeekV4CUDAKernels, GroupedProjectionTileArithmeticReplay)
{
    const int groups = 3, rank = 45, capacity = 40;
    int device = -1;
    CUDA_OK(cudaGetDevice(&device));
    for (const auto format : {WeightFormat::Q8_0, WeightFormat::BF16, WeightFormat::FP32})
    {
        const int width = format == WeightFormat::Q8_0 ? 544 : 300;
        SCOPED_TRACE(static_cast<int>(format));
        const auto x = randomVector(static_cast<std::size_t>(capacity) * groups * width, 71);
        const std::size_t outputs = static_cast<std::size_t>(groups) * rank;
        std::mt19937 rng(72);
        std::vector<std::uint8_t> weight;
        if (format == WeightFormat::Q8_0)
        {
            weight.resize(outputs * (width / 32) * math::kQ8BlockBytes);
            for (std::size_t b = 0; b < weight.size() / math::kQ8BlockBytes; ++b)
            {
                const std::uint16_t d = static_cast<std::uint16_t>(0x2000 + rng() % 0x1000); // ~2^-7 .. 2^-6
                weight[b * math::kQ8BlockBytes] = static_cast<std::uint8_t>(d & 0xff);
                weight[b * math::kQ8BlockBytes + 1] = static_cast<std::uint8_t>(d >> 8);
                for (int i = 2; i < math::kQ8BlockBytes; ++i)
                    weight[b * math::kQ8BlockBytes + i] = static_cast<std::uint8_t>(rng());
            }
        }
        else if (format == WeightFormat::BF16)
        {
            weight.resize(outputs * width * sizeof(std::uint16_t));
            auto *w = reinterpret_cast<std::uint16_t *>(weight.data());
            for (std::size_t i = 0; i < outputs * width; ++i) w[i] = static_cast<std::uint16_t>(0x3c00 + rng() % 0x200 - 0x100) | ((rng() & 1) << 15);
        }
        else
        {
            const auto w = randomVector(outputs * width, 73, 0.05f);
            weight.resize(w.size() * sizeof(float));
            std::memcpy(weight.data(), w.data(), weight.size());
        }
        DeviceBuffer<float> dX(x.size()), dOut(static_cast<std::size_t>(capacity) * outputs);
        DeviceBuffer<std::uint8_t> dW(weight.size());
        DeviceBuffer<std::int32_t> dLive(1);
        upload(dX, x);
        upload(dW, weight);
        llaminar2::CUDAGraphCapture capture(stream_, device);
        ASSERT_TRUE(capture.beginCapture());
        gpu_->groupedProjection({{capacity, dLive.data}, groups, rank, width, format, dW.data, dX.data, dOut.data},
                                stream_);
        ASSERT_TRUE(capture.endCapture());
        ASSERT_TRUE(capture.instantiate());
        std::vector<float> oracle(dOut.count);
        for (int row = 0; row < capacity; ++row)
            for (std::size_t o = 0; o < outputs; ++o)
            {
                const int g = static_cast<int>(o) / rank;
                oracle[static_cast<std::size_t>(row) * outputs + o] =
                    warpProjection(format, weight.data(), static_cast<int>(o), width,
                        x.data() + (static_cast<std::size_t>(row) * groups + g) * width);
            }
        const std::vector<float> guard(dOut.count, -3.0f);
        for (int live : {37, 1, 0, 40, 17, 1})
        {
            SCOPED_TRACE(live);
            upload(dLive, std::vector<std::int32_t>{live});
            upload(dOut, guard);
            ASSERT_TRUE(capture.launch());
            const auto out = download(dOut);
            for (int row = 0; row < capacity; ++row)
                for (std::size_t o = 0; o < outputs; ++o)
                {
                    const auto index = static_cast<std::size_t>(row) * outputs + o;
                    ASSERT_EQ(qat::bitsOf(out[index]), qat::bitsOf(row < live ? oracle[index] : guard[index]))
                        << "row " << row << " output " << o;
                }
        }
    }
}

/**
 * @test Replay the exact original ring and pool at completion, noncompletion and reuse.
 * The split CUDA chain records the expected bytes; the fused CTA must leave
 * unrelated slots and both physical guards untouched, without a deferred site.
 */
TEST_F(DeepSeekV4CUDAKernels, DecodeCompressorCommitReplay)
{
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    DeviceBuffer<std::int32_t> pos(1);
    for (const auto g : {CompressorGeometry{4, 512, 16, CompressedStream::Attention, 64},
                         CompressorGeometry{128, 512, 16, CompressedStream::Attention, 64},
                         CompressorGeometry{4, 128, 16, CompressedStream::Indexer, 0},
                         CompressorGeometry{4, 128, 16, CompressedStream::Indexer, 0, IndexerStorage::HopperE4M3}})
    {
        SCOPED_TRACE(g.ratio);
        SCOPED_TRACE(static_cast<int>(g.stream));
        const int width = g.projectionWidth();
        const std::size_t stateWords = static_cast<std::size_t>(g.stateRows()) * width;
        DeviceBuffer<float> kv(width), score(width), ape(g.ratio * width), gain(g.headDim),
            stateKV(stateWords + 2), stateScore(stateWords + 2);
        DeviceBuffer<std::uint8_t> pool(static_cast<std::size_t>(g.poolRows) * g.entryBytes() + 8);
        upload(ape, randomVector(ape.count, 173));
        upload(gain, randomVector(gain.count, 151));
        const auto initialKV = randomVector(stateKV.count, 213), initialScore = randomVector(stateScore.count, 137);
        const std::vector<std::uint8_t> initialPool(pool.count, 0xfau);
        const RowExtent row{1, nullptr};
        const auto rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
        const CompressorPoolArgs pooling{row, g, pos.data, kv.data, score.data, ape.data, stateKV.data + 1,
            stateScore.data + 1, gain.data, 1e-6f, rope, pool.data + 4};
        llaminar2::CUDAGraphCapture control(stream_, ordinal), candidate(stream_, ordinal);
        ASSERT_TRUE(control.beginCapture());
        gpu_->compressorPool(pooling, stream_);
        gpu_->compressorStore({row, g, pos.data, kv.data, score.data, ape.data, stateKV.data + 1,
            stateScore.data + 1}, stream_);
        ASSERT_TRUE(control.endCapture());
        ASSERT_TRUE(control.instantiate());
        ASSERT_TRUE(candidate.beginCapture());
        gpu_->compressorCommitSingleRow(pooling, stateKV.data + 1, stateScore.data + 1, stream_);
        ASSERT_TRUE(candidate.endCapture());
        std::size_t count = 0u;
        CUDA_OK(cudaGraphGetNodes(candidate.graph(), nullptr, &count));
        ASSERT_EQ(count, 1u);
        cudaGraphNode_t node{};
        CUDA_OK(cudaGraphGetNodes(candidate.graph(), &node, &count));
        cudaKernelNodeParams params{};
        CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
        EXPECT_EQ(params.gridDim.x, 1u);
        EXPECT_EQ(params.gridDim.y, 1u);
        EXPECT_EQ(params.gridDim.z, 1u);
        ASSERT_TRUE(candidate.instantiate());
        EXPECT_EQ(candidate.loweredLiveLaunchSiteCount(), 0u);
        using State = std::tuple<std::vector<float>, std::vector<float>, std::vector<std::uint8_t>>;
        const State frozen{initialKV, initialScore, initialPool};
        const auto run = [&](auto &graph, const State &in) -> State {
            upload(stateKV, std::get<0>(in));
            upload(stateScore, std::get<1>(in));
            upload(pool, std::get<2>(in));
            EXPECT_TRUE(graph.launch());
            return {download(stateKV), download(stateScore), download(pool)};
        };
        const auto byteEqual = [](const auto &a, const auto &b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a.front())) == 0;
        };
        for (const auto start : {0, g.ratio - 2, 2 * g.ratio - 2, g.ratio - 1})
        {
            State initial = frozen;
            for (int p = start; p < start + 5; ++p)
            {
                SCOPED_TRACE(p);
                upload(pos, std::vector<std::int32_t>{p});
                upload(kv, randomVector(kv.count, 237 + p));
                upload(score, randomVector(score.count, 167 + p));
                const auto expected = run(control, initial);
                const auto actual = run(candidate, initial);
                EXPECT_TRUE(byteEqual(std::get<0>(expected), std::get<0>(actual)));
                EXPECT_TRUE(byteEqual(std::get<1>(expected), std::get<1>(actual)));
                EXPECT_EQ(std::get<2>(expected), std::get<2>(actual));
                const auto carryBegin = 1u + static_cast<std::size_t>(p % g.stateRows()) * width;
                const auto unchanged = [&](const auto &output, const auto &prior) {
                    const auto end = carryBegin + width;
                    EXPECT_EQ(std::memcmp(output.data(), prior.data(), carryBegin * sizeof(float)), 0);
                    EXPECT_EQ(std::memcmp(output.data() + end, prior.data() + end,
                        (output.size() - end) * sizeof(float)), 0);
                };
                unchanged(std::get<0>(actual), std::get<0>(initial));
                unchanged(std::get<1>(actual), std::get<1>(initial));
                const auto &after = std::get<2>(actual);
                const auto &before = std::get<2>(initial);
                const auto entry = 4u + static_cast<std::size_t>(p / g.ratio) * g.entryBytes();
                if (p % g.ratio == g.ratio - 1)
                {
                    EXPECT_TRUE(std::equal(after.begin(), after.begin() + entry, before.begin()));
                    const auto end = entry + g.entryBytes();
                    EXPECT_TRUE(std::equal(after.begin() + end, after.end(), before.begin() + end));
                }
                else
                    EXPECT_EQ(before, after);
                initial = actual;
            }
        }
        if (g.indexerStorage == IndexerStorage::HopperE4M3)
        {
            auto foreign = pooling;
            foreign.geometry.headDim = 64;
            EXPECT_THROW(gpu_->compressorPool(foreign, stream_), std::invalid_argument);
            EXPECT_THROW(gpu_->compressorCommitSingleRow(foreign, stateKV.data + 1, stateScore.data + 1, stream_),
                std::invalid_argument);
        }
        EXPECT_THROW(gpu_->compressorCommitSingleRow(pooling, stateScore.data + 1, stateKV.data + 1, stream_),
            std::invalid_argument);
    }
}

#include "DeepSeekV4SeparateDecodeOutput.inc"
#include "DeepSeekV4DecodeOutputReplay.inc"
#include "DeepSeekV4DecodeIngressReplay.inc"
#include "DeepSeekV4ScriptedPeer.inc"
#include "DeepSeekV4HopperPreSumReplay.inc"
#include "DeepSeekV4GeneralPreSumReplay.inc"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4VerifierPreSum.h"
#include "kernels/deepseek4/DeepSeekV4VerifierScratchGeometry.h"
#include "kernels/deepseek4/DeepSeekV4VerifierSparseSplits.h"
#include "DeepSeekV4VerifierPreSumReplay.inc"
#include "DeepSeekV4PrefillTileReplay.inc"
#include "DeepSeekV4PrefillFloatingTileReplay.inc"
#include "kernels/deepseek4/DeepSeekV4PrefillPostWorkspace.h"
#include "DeepSeekV4PrefillInlinePostReplay.h"
#include "DeepSeekV4PrefillInlinePostReplay.inc"
#include "DeepSeekV4PrefillProjectionWaveReplay.inc"
#include "DeepSeekV4PrefillIngressReplay.inc"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4SpreadGeometry.h"
#include "DeepSeekV4NativeAttentionReplay.inc"
#include "DeepSeekV4PreSumGridWitness.h"
#include "DeepSeekV4HeadIngressReplay.inc"
#include "DeepSeekV4PartitionedIndexerReplay.inc"
#include "DeepSeekV4CountedSparseTileReplay.inc"
#include "DeepSeekV4PrefillDecodedKVReplay.inc"
#include "DeepSeekV4CountedImageAttentionReplay.inc"
#include "DeepSeekV4PrefillOutputSplitReplay.inc"
#include "DeepSeekV4PrefillIngressSplitReplay.inc"
#include "DeepSeekV4PrefillPostAttentionReplay.inc"
#include "DeepSeekV4GroupedRoutedSmallShapeReplay.inc"
#include "DeepSeekV4PrefillRouteFoldReplay.inc"
#include "DeepSeekV4HeadMixMInvariantReplay.inc"
#include "DeepSeekV4CountedHCReplay.inc"
#include "DeepSeekV4DSparkHCTapeReplay.inc"
#include "DeepSeekV4DSparkGreedyMarkovReplay.inc"
#include "DeepSeekV4DraftLatencyReplay.inc"
#include "DeepSeekV4HCWriteMixReplay.inc"
#include "DeepSeekV4HashRouterReplay.inc"
#include "DeepSeekV4PreHCWriteMixReplay.inc"
#include "DeepSeekV4PrefillRowFinishReplay.inc"
#include "DeepSeekV4SelectorKeyImageReplay.inc"
#include "DeepSeekV4PackedDecodePostAttentionReplay.inc"
#include "DeepSeekV4HopperPostReplay.inc"

TEST_F(DeepSeekV4CUDAKernels, SparseAttentionMatchesCPUAndChunking)
{
    const int heads = 4, window = 8, seq = 40, ratio = 4, topK = 4;
    const PackedKVEntryFormat format{512, 64};
    const RopePolicy rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    auto q = randomVector(static_cast<std::size_t>(seq) * heads * 512, 41);
    auto kv = randomVector(static_cast<std::size_t>(seq) * 512, 42);
    for (int p = 0; p < seq; ++p) qat::apply(ActivationQuant::FP8NopeBF16Rope, &kv[p * 512], 512, 64);
    const int blocks = seq / ratio;
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(blocks) * format.entryBytes());
    auto poolValues = randomVector(static_cast<std::size_t>(blocks) * 512, 43);
    for (int b = 0; b < blocks; ++b)
        qat::packKVEntry(format, &poolValues[b * 512], &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    std::vector<std::int32_t> selected(static_cast<std::size_t>(seq) * topK);
    for (int p = 0; p < seq; ++p)
        for (int i = 0; i < topK; ++i) selected[p * topK + i] = i < (p + 1) / ratio ? ((p + 1) / ratio - 1 - i) : -1;
    std::vector<float> sinks{0.3f, -0.4f, 0.0f, 1.0f};

    const auto runCPU = [&](int chunk) {
        std::vector<std::uint8_t> ring(static_cast<std::size_t>(window) * format.entryBytes(), 0xEE);
        std::vector<float> out(q.size());
        for (int start = 0; start < seq; start += chunk)
        {
            const int rows = std::min(chunk, seq - start);
            std::vector<std::int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = start + r;
            cpu_->sparseAttention({{rows, nullptr}, heads, format, window, ratio, topK, CompressedAccess::Selected,
                                   1.0f / std::sqrt(512.0f), rope, pos.data(), &q[start * heads * 512], &kv[start * 512],
                                   ring.data(), pool.data(), &selected[start * topK], sinks.data(),
                                   &out[start * heads * 512]}, nullptr);
            cpu_->rawStore({{rows, nullptr}, format, window, pos.data(), &kv[start * 512], ring.data()}, nullptr);
        }
        return out;
    };
    DeviceBuffer<float> dQ(q.size()), dKV(kv.size()), dSinks(sinks.size()), dOut(q.size());
    DeviceBuffer<std::uint8_t> dPool(pool.size()), dRing(static_cast<std::size_t>(window) * format.entryBytes());
    DeviceBuffer<std::int32_t> dSelected(selected.size()), dPos(seq);
    upload(dQ, q);
    upload(dKV, kv);
    upload(dSinks, sinks);
    upload(dPool, pool);
    upload(dSelected, selected);
    const auto runGPU = [&](int chunk) {
        for (int start = 0; start < seq; start += chunk)
        {
            const int rows = std::min(chunk, seq - start);
            std::vector<std::int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = start + r;
            upload(dPos, pos);
            gpu_->sparseAttention({{rows, nullptr}, heads, format, window, ratio, topK, CompressedAccess::Selected,
                                   1.0f / std::sqrt(512.0f), rope, dPos.data, dQ.data + start * heads * 512,
                                   dKV.data + start * 512, dRing.data, dPool.data, dSelected.data + start * topK,
                                   dSinks.data, dOut.data + start * heads * 512}, stream_);
            gpu_->rawStore({{rows, nullptr}, format, window, dPos.data, dKV.data + start * 512, dRing.data}, stream_);
        }
        return download(dOut);
    };
    const auto cpu = runCPU(seq);
    const auto gpuWhole = runGPU(seq);
    for (std::size_t i = 0; i < cpu.size(); ++i) ASSERT_NEAR(gpuWhole[i], cpu[i], 2e-5f * (1.0f + std::fabs(cpu[i])));
    for (int chunk : {1, 3, 9})
    {
        const auto gpu = runGPU(chunk);
        for (std::size_t i = 0; i < cpu.size(); ++i) ASSERT_EQ(gpu[i], gpuWhole[i]) << "chunk " << chunk;
    }
}

/**
 * @test Tensor-core sparse attention over 16-head tiles matches the CPU at the release head width.
 *
 * The kernel decodes each key once per (row, 16-head group) CTA and runs the
 * scores and P V as BF16 MMAs with exact three-term splits. 20 heads give one
 * full and one partial head tile; head width 512 (rope 64) is the release
 * record. Selected ids include -1 holes, unsorted ids and partial 16-key tiles;
 * window 8 makes early rows read the packed ring. The captured launch must
 * submit capacity x ceil(heads / 16) CTAs (no per-head CTAs), rows beyond the
 * device-owned live count stay untouched, and chunked execution is
 * bit-identical to the whole prompt.
 */
TEST_F(DeepSeekV4CUDAKernels, SparseAttentionHeadTilesMatchCPUAtReleaseWidth)
{
    const int heads = 20, window = 8, seq = 45, capacity = 48, ratio = 4, topK = 7, dim = 512;
    const PackedKVEntryFormat format{dim, 64};
    const RopePolicy rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    auto q = randomVector(static_cast<std::size_t>(capacity) * heads * dim, 81);
    auto kv = randomVector(static_cast<std::size_t>(capacity) * dim, 82, 2.0f);
    for (int p = 0; p < capacity; ++p) qat::apply(ActivationQuant::FP8NopeBF16Rope, &kv[p * dim], dim, 64);
    const int blocks = seq / ratio;
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(blocks) * format.entryBytes());
    auto poolValues = randomVector(static_cast<std::size_t>(blocks) * dim, 83, 0.5f);
    for (int b = 0; b < blocks; ++b)
        qat::packKVEntry(format, &poolValues[b * dim], &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    std::vector<std::int32_t> selected(static_cast<std::size_t>(capacity) * topK, -1);
    for (int p = 0; p < seq; ++p)
    {
        const int visible = (p + 1) / ratio;
        for (int i = 0; i < topK; ++i)
            if (i < visible && i != 2) selected[p * topK + i] = (visible - 1 - i * 3 % visible + visible) % visible;
    }
    std::vector<float> sinks(heads);
    for (int h = 0; h < heads; ++h) sinks[h] = 0.1f * static_cast<float>(h % 7) - 0.3f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));

    std::vector<float> cpu(static_cast<std::size_t>(seq) * heads * dim);
    {
        std::vector<std::uint8_t> ring(static_cast<std::size_t>(window) * format.entryBytes(), 0xEE);
        std::vector<std::int32_t> pos(seq);
        for (int r = 0; r < seq; ++r) pos[r] = r;
        cpu_->sparseAttention({{seq, nullptr}, heads, format, window, ratio, topK, CompressedAccess::Selected, scale,
                               rope, pos.data(), q.data(), kv.data(), ring.data(), pool.data(), selected.data(),
                               sinks.data(), cpu.data()}, nullptr);
    }
    DeviceBuffer<float> dQ(q.size()), dKV(kv.size()), dSinks(sinks.size()), dOut(q.size());
    DeviceBuffer<std::uint8_t> dPool(pool.size()), dRing(static_cast<std::size_t>(window) * format.entryBytes());
    DeviceBuffer<std::int32_t> dSelected(selected.size()), dPos(capacity), dLive(1);
    upload(dQ, q);
    upload(dKV, kv);
    upload(dSinks, sinks);
    upload(dPool, pool);
    upload(dSelected, selected);
    const float sentinel = -777.0f;
    const auto args = [&](int start) {
        return SparseAttentionArgs{{capacity, dLive.data}, heads, format, window, ratio, topK,
                                   CompressedAccess::Selected, scale, rope, dPos.data,
                                   dQ.data + static_cast<std::size_t>(start) * heads * dim,
                                   dKV.data + static_cast<std::size_t>(start) * dim, dRing.data, dPool.data,
                                   dSelected.data + static_cast<std::size_t>(start) * topK, dSinks.data,
                                   dOut.data + static_cast<std::size_t>(start) * heads * dim};
    };
    // Whole prompt through a captured graph: live 45 of 48 admitted rows.
    std::vector<std::int32_t> pos(capacity);
    for (int r = 0; r < capacity; ++r) pos[r] = r;
    upload(dPos, pos);
    upload(dLive, std::vector<std::int32_t>{seq});
    upload(dOut, std::vector<float>(q.size(), sentinel));
    CUDA_OK(cudaStreamSynchronize(stream_));
    cudaGraph_t graph = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    gpu_->sparseAttention(args(0), stream_);
    CUDA_OK(cudaStreamEndCapture(stream_, &graph));
    std::size_t count = 0;
    CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
    ASSERT_EQ(count, 1u);
    cudaGraphNode_t node{};
    CUDA_OK(cudaGraphGetNodes(graph, &node, &count));
    cudaKernelNodeParams params{};
    CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
    EXPECT_EQ(params.gridDim.x, static_cast<unsigned>(capacity * ((heads + 15) / 16)));
    EXPECT_EQ(params.gridDim.y, 1u);
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_OK(cudaGraphLaunch(exec, stream_));
    const auto whole = download(dOut);
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
    for (std::size_t i = 0; i < cpu.size(); ++i)
        ASSERT_NEAR(whole[i], cpu[i], 2e-5f * (1.0f + std::fabs(cpu[i]))) << "element " << i;
    for (std::size_t i = cpu.size(); i < whole.size(); ++i)
        ASSERT_EQ(qat::bitsOf(whole[i]), qat::bitsOf(sentinel)) << "row beyond the live count was written";

    // Chunked: earlier chunks publish the ring; outputs are bit-identical.
    for (int chunk : {1, 5, 16})
    {
        upload(dRing, std::vector<std::uint8_t>(static_cast<std::size_t>(window) * format.entryBytes(), 0xEE));
        upload(dOut, std::vector<float>(q.size(), sentinel));
        for (int start = 0; start < seq; start += chunk)
        {
            const int rows = std::min(chunk, seq - start);
            for (int r = 0; r < capacity; ++r) pos[r] = start + r;
            upload(dPos, pos);
            upload(dLive, std::vector<std::int32_t>{rows});
            gpu_->sparseAttention(args(start), stream_);
            gpu_->rawStore({{capacity, dLive.data}, format, window, dPos.data,
                            dKV.data + static_cast<std::size_t>(start) * dim, dRing.data}, stream_);
        }
        const auto chunked = download(dOut);
        for (std::size_t i = 0; i < cpu.size(); ++i)
            ASSERT_EQ(qat::bitsOf(chunked[i]), qat::bitsOf(whole[i])) << "chunk " << chunk << " element " << i;
    }
}

/**
 * @test Split decode: one live row launches headGroups x kSparseAttentionChunks
 * sparse-attention CTAs plus one combine CTA per group, and the merged output
 * matches the CPU (and the monolithic kernel) within the contract tolerance.
 *
 * A decode row at position 64 with window 64 and ratio 4 sees 8 raw + about
 * 50 compressed keys: 4 whole tiles over 4 chunks, two 16-head groups. The
 * graph capture must contain exactly two kernel nodes with grids 1*2*chunks
 * and 1*2, and the partial buffer must be bound and reused (no per-call
 * allocation).
 */
TEST_F(DeepSeekV4CUDAKernels, SparseAttentionSplitDecodeMatchesCPU)
{
    const int heads = 20, window = 64, dim = 512, ratio = 4, topK = 7, pos = 64;
    const PackedKVEntryFormat format{dim, 64};
    const RopePolicy rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const int blocks = (pos + 1) / ratio;
    // Row pos only: query, current-token QAT kv, selected ids and sinks.
    std::vector<float> q(static_cast<std::size_t>(heads) * dim), qRow(dim);
    auto qValues = randomVector(q.size(), 61);
    q = qValues;
    qRow = randomVector(dim, 62);
    qat::apply(ActivationQuant::FP8NopeBF16Rope, qRow.data(), dim, 64);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(blocks) * format.entryBytes());
    auto poolValues = randomVector(static_cast<std::size_t>(blocks) * dim, 63, 0.5f);
    for (int b = 0; b < blocks; ++b)
        qat::packKVEntry(format, &poolValues[b * dim], &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    std::vector<std::int32_t> selected(topK);
    for (int i = 0; i < topK; ++i) selected[i] = blocks - 1 - i * 3 % blocks;
    std::vector<float> sinks(heads);
    for (int h = 0; h < heads; ++h) sinks[h] = 0.1f * static_cast<float>(h % 7) - 0.3f;
    // Ring: packed records for the previous window positions pos-window..pos-1.
    std::vector<std::uint8_t> ring(static_cast<std::size_t>(window) * format.entryBytes(), 0xEE);
    for (int p = pos - window; p < pos; ++p)
    {
        std::vector<float> v(dim);
        for (int d = 0; d < dim; ++d) v[d] = 0.01f * static_cast<float>((p * 37 + d) % 511) - 2.5f;
        qat::packKVEntry(format, v.data(), &ring[static_cast<std::size_t>(p % window) * format.entryBytes()]);
    }

    const auto args = [&](const RowExtent &extent, float *partial, int chunks) {
        return SparseAttentionArgs{extent, heads, format, window, ratio, topK, CompressedAccess::Selected,
                                   scale, rope, nullptr, q.data(), qRow.data(), ring.data(), pool.data(), selected.data(),
                                   sinks.data(), nullptr, partial, chunks, nullptr, ImageSentinelIds{}};
    };
    // CPU reference at position pos (monolithic, extents with one live row).
    std::vector<std::int32_t> posVal{pos};
    std::vector<float> cpu(q.size());
    {
        SparseAttentionArgs a = args(RowExtent{1, nullptr}, nullptr, 1);
        a.positions = posVal.data();
        a.output = cpu.data();
        cpu_->sparseAttention(a, nullptr);
    }
    // GPU monolithic (2-row capacity so the dispatcher keeps chunk count 1)
    // and split-decode (1-row capacity splits) on the exact stream.
    DeviceBuffer<float> dQ(q.size()), dKV(dim), dSinks(sinks.size()), dOut(q.size());
    DeviceBuffer<std::uint8_t> dPool(pool.size()), dRing(ring.size());
    DeviceBuffer<std::int32_t> dSelected(selected.size()), dPos(1), dLive(1);
    upload(dQ, q);
    upload(dKV, qRow);
    upload(dSinks, sinks);
    upload(dPool, pool);
    upload(dRing, ring);
    upload(dSelected, selected);
    upload(dPos, posVal);
    upload(dLive, std::vector<std::int32_t>{1});
    const int groups = (heads + 15) / 16;
    DeviceBuffer<float> dPartial(static_cast<std::size_t>(groups) * kDeepSeekV4SparseAttentionChunks *
                                     16 * (2 + dim));
    // Host-pointer arguments above are CPU-only. Every CUDA operand must
    // refer to the device fixture, including the otherwise immutable sinks.
    const auto deviceArgs = [&](RowExtent extent, float *partial, int chunks) {
        return SparseAttentionArgs{extent, heads, format, window, ratio, topK, CompressedAccess::Selected,
                                   scale, rope, dPos.data, dQ.data, dKV.data, dRing.data, dPool.data, dSelected.data,
                                   dSinks.data, dOut.data, partial, chunks, nullptr, ImageSentinelIds{}};
    };
    const auto gpuOne = [&]() {
        gpu_->sparseAttention(deviceArgs(RowExtent{2, dLive.data}, nullptr, 1), stream_);
        return download(dOut);
    };
    const auto s = [&]() {
        return deviceArgs(RowExtent{1, nullptr}, dPartial.data, kDeepSeekV4SparseAttentionChunks);
    };
    const auto gpuSplit = [&]() {
        gpu_->sparseAttention(s(), stream_);
        return download(dOut);
    };
    const auto gpuOneVals = gpuOne();
    const auto gpuFourVals = gpuSplit();
    // First-mismatch diagnostics before the strict loop.
    for (int pass = 0; pass < 2; ++pass)
    {
        const auto &vals = pass == 0 ? gpuOneVals : gpuFourVals;
        float worst = 0.0f;
        std::size_t worstI = 0;
        for (std::size_t i = 0; i < cpu.size(); ++i)
        {
            const float err = std::fabs(vals[i] - cpu[i]) / (1.0f + std::fabs(cpu[i]));
            if (err > worst) { worst = err; worstI = i; }
        }
        std::cerr << (pass == 0 ? "monolith" : "split") << ": rel_err " << worst
                  << " cpu[" << worstI << "]=" << cpu[worstI] << " gpu=" << vals[worstI] << "\n";
    }
    for (std::size_t i = 0; i < cpu.size(); ++i)
    {
        ASSERT_NEAR(gpuOneVals[i], cpu[i], 2e-5f * (1.0f + std::fabs(cpu[i]))) << "monolith element " << i;
        ASSERT_NEAR(gpuFourVals[i], cpu[i], 2e-5f * (1.0f + std::fabs(cpu[i]))) << "split element " << i;
    }
    // Capture the split-family launch: two kernel nodes, chunked then combine.
    CUDA_OK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    gpu_->sparseAttention(s(), stream_);
    cudaGraph_t graph = nullptr;
    CUDA_OK(cudaStreamEndCapture(stream_, &graph));
    std::size_t count = 0;
    CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
    ASSERT_EQ(count, 2u);
    std::array<unsigned, 2> grids{};
    cudaGraphNode_t nodes[2]{};
    CUDA_OK(cudaGraphGetNodes(graph, nodes, &count));
    for (std::size_t i = 0; i < 2; ++i)
    {
        cudaKernelNodeParams params{};
        CUDA_OK(cudaGraphKernelNodeGetParams(nodes[i], &params));
        grids[static_cast<std::size_t>(i)] = params.gridDim.x;
    }
    std::sort(grids.begin(), grids.end());
    EXPECT_EQ(grids[0], static_cast<unsigned>(groups));
    EXPECT_EQ(grids[1], static_cast<unsigned>(groups * kDeepSeekV4SparseAttentionChunks));
    CUDA_OK(cudaGraphDestroy(graph));
}

/**
 * @test The integer (IMMA) indexer scores are bit-identical for partial head tiles and wide keys.
 *
 * 20 heads leave a partial 16-head tile; head width 256 has eight FP4 blocks.
 * Each row's query uses a different magnitude (2^-120 .. 2^100 before QAT), so
 * the per-(head, block) integer bases cover subnormal block values and large
 * exponents. Every visible score must be the CPU's binary32 word.
 */
TEST_F(DeepSeekV4CUDAKernels, IndexerIntegerTilesAreBitIdenticalForPartialHeadTiles)
{
    const int heads = 20, dim = 256, topK = 9, ratio = 4, poolRows = 700;
    const std::vector<float> magnitudes{0x1p-120f, 0x1p-60f, 1.0f, 0x1p+40f, 0x1p+100f};
    const int rows = static_cast<int>(magnitudes.size());
    const PackedIndexerKeyFormat format{dim};
    auto query = randomVector(static_cast<std::size_t>(rows) * heads * dim, 91);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
        {
            float *v = &query[(static_cast<std::size_t>(r) * heads + h) * dim];
            for (int c = 0; c < dim; ++c) v[c] *= magnitudes[r];
            qat::apply(ActivationQuant::HadamardFP4, v, dim, 0);
        }
    const auto weights = randomVector(static_cast<std::size_t>(rows) * heads, 92);
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
    for (int b = 0; b < poolRows; ++b)
    {
        auto key = randomVector(dim, 9000 + b, b % 3 == 0 ? 1e-30f : 3.0f);
        qat::hadamard(key.data(), dim);
        qat::packIndexerKey(format, key.data(), &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    }
    std::vector<std::int32_t> pos{3, 130, 1001, 2111, 2799}; // 0 .. 699 visible blocks
    const float weightScale = 1.0f / std::sqrt(static_cast<float>(dim * heads));
    std::vector<std::int32_t> cpuSelected(static_cast<std::size_t>(rows) * topK);
    std::vector<float> cpuScores(static_cast<std::size_t>(rows) * poolRows, NAN);
    IndexerTopKArgs a{{rows, nullptr}, heads, format, ratio, topK, poolRows, rows, pos.data(), query.data(),
                      weights.data(), weightScale, pool.data(), cpuScores.data(), cpuSelected.data()};
    cpu_->indexerTopK(a, nullptr);
    DeviceBuffer<std::int32_t> dPos(rows), dSelected(cpuSelected.size());
    DeviceBuffer<float> dQuery(query.size()), dWeights(weights.size()), dScores(cpuScores.size());
    DeviceBuffer<std::uint8_t> dPool(pool.size());
    a.positions = upload(dPos, pos);
    a.query = upload(dQuery, query);
    a.weights = upload(dWeights, weights);
    a.pool = upload(dPool, pool);
    a.scores = dScores.data;
    a.selected = dSelected.data;
    gpu_->indexerTopK(a, stream_);
    EXPECT_EQ(download(dSelected), cpuSelected);
    const auto gpuScores = download(dScores);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < (pos[r] + 1) / ratio; ++b)
        {
            const std::size_t at = static_cast<std::size_t>(r) * poolRows + b;
            ASSERT_EQ(qat::bitsOf(gpuScores[at]), qat::bitsOf(cpuScores[at])) << "row " << r << " block " << b;
        }
}

TEST_F(DeepSeekV4CUDAKernels, ImageSpanAttentionMatchesCPU)
{
    // Vision: an image block wider than the window attends bidirectionally on
    // device exactly as on CPU; span-preserving chunkings are bit-identical and
    // the sentinel merge is a byte copy.
    const int heads = 4, window = 8, seq = 48, ratio = 4;
    const PackedKVEntryFormat format{512, 64};
    const RopePolicy rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const ImageSentinelIds ids{1000, 5};
    std::vector<std::int32_t> tokens(seq, 7);
    tokens[10] = 1001; // compressor-alignment pad: outside the span
    tokens[11] = 1000;
    for (int p = 12; p < 34; ++p) tokens[p] = (p % 7 == 0) ? 1003 : 1002;
    tokens[34] = 1004;
    auto q = randomVector(static_cast<std::size_t>(seq) * heads * 512, 71);
    auto kv = randomVector(static_cast<std::size_t>(seq) * 512, 72);
    for (int p = 0; p < seq; ++p) qat::apply(ActivationQuant::FP8NopeBF16Rope, &kv[p * 512], 512, 64);
    const int blocks = seq / ratio;
    std::vector<std::uint8_t> pool(static_cast<std::size_t>(blocks) * format.entryBytes());
    auto poolValues = randomVector(static_cast<std::size_t>(blocks) * 512, 73);
    for (int b = 0; b < blocks; ++b)
        qat::packKVEntry(format, &poolValues[b * 512], &pool[static_cast<std::size_t>(b) * format.entryBytes()]);
    std::vector<float> sinks{0.3f, -0.4f, 0.0f, 1.0f};
    const std::vector<std::vector<int>> cuts{{0, seq}, {0, 11, 35, seq}, {0, 5, 11, 35, 40, seq}};

    const auto runCPU = [&](const std::vector<int> &cut) {
        std::vector<std::uint8_t> ring(static_cast<std::size_t>(window) * format.entryBytes(), 0xEE);
        std::vector<float> out(q.size());
        for (std::size_t c = 0; c + 1 < cut.size(); ++c)
        {
            const int start = cut[c], rows = cut[c + 1] - cut[c];
            std::vector<std::int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = start + r;
            cpu_->sparseAttention({{rows, nullptr}, heads, format, window, ratio, 0, CompressedAccess::All,
                                   1.0f / std::sqrt(512.0f), rope, pos.data(), &q[start * heads * 512], &kv[start * 512],
                                   ring.data(), pool.data(), nullptr, sinks.data(), &out[start * heads * 512],
                                   nullptr, 1, &tokens[start], ids}, nullptr);
            cpu_->rawStore({{rows, nullptr}, format, window, pos.data(), &kv[start * 512], ring.data()}, nullptr);
        }
        return out;
    };
    DeviceBuffer<float> dQ(q.size()), dKV(kv.size()), dSinks(sinks.size()), dOut(q.size());
    DeviceBuffer<std::uint8_t> dPool(pool.size()), dRing(static_cast<std::size_t>(window) * format.entryBytes());
    DeviceBuffer<std::int32_t> dPos(seq), dTokens(seq);
    upload(dQ, q);
    upload(dKV, kv);
    upload(dSinks, sinks);
    upload(dPool, pool);
    upload(dTokens, tokens);
    const auto runGPU = [&](const std::vector<int> &cut) {
        for (std::size_t c = 0; c + 1 < cut.size(); ++c)
        {
            const int start = cut[c], rows = cut[c + 1] - cut[c];
            std::vector<std::int32_t> pos(rows);
            for (int r = 0; r < rows; ++r) pos[r] = start + r;
            upload(dPos, pos);
            gpu_->sparseAttention({{rows, nullptr}, heads, format, window, ratio, 0, CompressedAccess::All,
                                   1.0f / std::sqrt(512.0f), rope, dPos.data, dQ.data + start * heads * 512,
                                   dKV.data + start * 512, dRing.data, dPool.data, nullptr, dSinks.data,
                                   dOut.data + start * heads * 512, nullptr, 1, dTokens.data + start, ids}, stream_);
            gpu_->rawStore({{rows, nullptr}, format, window, dPos.data, dKV.data + start * 512, dRing.data}, stream_);
        }
        return download(dOut);
    };
    const auto cpu = runCPU(cuts[0]);
    const auto gpuWhole = runGPU(cuts[0]);
    for (std::size_t i = 0; i < cpu.size(); ++i) ASSERT_NEAR(gpuWhole[i], cpu[i], 2e-5f * (1.0f + std::fabs(cpu[i])));
    for (const auto &cut : cuts)
    {
        const auto gpu = runGPU(cut);
        for (std::size_t i = 0; i < cpu.size(); ++i) ASSERT_EQ(gpu[i], gpuWhole[i]);
        const auto chunkedCPU = runCPU(cut);
        for (std::size_t i = 0; i < cpu.size(); ++i) ASSERT_EQ(chunkedCPU[i], cpu[i]);
    }

}

TEST_F(DeepSeekV4CUDAKernels, FrontierOnlyCacheOwnsNoConversionScratchAndAdvancesOnce)
{
    using namespace llaminar2;
    HybridKVCacheConfig hybrid;
    hybrid.layer_types.assign(43, kHybridModelStateLayerType);
    hybrid.n_heads = 64;
    llaminar::v2::kernels::KVCacheConfig config;
    config.precision = ActivationPrecision::FP16;
    config.device = DeviceId::cuda(0);
    config.num_layers = 43;
    config.batch_size = 1;
    config.max_seq_len = 1 << 20;
    config.n_kv_heads = 1;
    config.head_dim = 512;
    config.hybrid_config = &hybrid;
    auto cache = llaminar::v2::kernels::KernelFactory::createKVCache(config);
    ASSERT_NE(cache, nullptr);
    auto *hybridView = dynamic_cast<IHybridKVCache *>(cache.get());
    ASSERT_NE(hybridView, nullptr);
    EXPECT_EQ(hybridView->kvLayerCount(), 0);
    EXPECT_EQ(hybridView->gdnLayerCount(), 0);
    // No attention layer: no full-context FP32 K/V conversion scratch (~4 GiB at 1M).
    auto *consumer = dynamic_cast<IWorkspaceConsumer *>(cache.get());
    ASSERT_NE(consumer, nullptr);
    EXPECT_TRUE(consumer->getWorkspaceRequirements(1 << 20, 1, 0).empty());

    IKVCache::StateResetContext reset;
    reset.execution_stream = stream_;
    reset.reason = "deepseek4_frontier_replay";
    ASSERT_TRUE(cache->resetRequestState(reset));
    const int *count = cache->deviceSequenceCachedTokenCountPtr(0);
    ASSERT_NE(count, nullptr);
    DeviceBuffer<std::int32_t> realRows(1);
    upload(realRows, std::vector<std::int32_t>{5});
    const auto frontier = [&] {
        int host = -1;
        EXPECT_EQ(cudaMemcpyAsync(&host, count, sizeof(int), cudaMemcpyDeviceToHost, stream_), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
        return host;
    };
    EXPECT_EQ(frontier(), 0);
    for (int replay = 0; replay < 2; ++replay)
    {
        // Prefill of 8 captured rows with 5 real rows, then two decode steps.
        for (int layer = 0; layer < 43; ++layer)
            ASSERT_TRUE(cache->advanceRecurrentSequenceState(layer, 1, realRows.data, 8, stream_));
        EXPECT_EQ(frontier(), 5);
        for (int step = 0; step < 2; ++step)
            ASSERT_TRUE(cache->advanceRecurrentSequenceState(42, 1, nullptr, 1, stream_));
        EXPECT_EQ(frontier(), 7);
        ASSERT_TRUE(cache->resetRequestState(reset));
        EXPECT_EQ(frontier(), 0) << "request reset resets data, not topology";
    }
}

TEST_F(DeepSeekV4CUDAKernels, QATKeepsSubnormalsDespiteFastMathFTZ)
{
    // Production CUDA is compiled with --use_fast_math --ftz=true. A normal
    // input whose Hadamard + FP4 QAT result is subnormal must survive on the
    // device exactly as on the CPU: [2^-124, 0, ...] (64 wide) rotates to 64
    // copies of 2^-127 = E2M1 0.5 at the E8M0 floor scale 2^-126.
    RopePolicy noRope;
    noRope.ropeDim = 0;
    std::vector<float> data(64, 0.0f);
    data[0] = 0x1p-124f;
    auto cpu = data;
    HeadNormRopeArgs a{{1, nullptr}, 1, 64, false, 1e-6f, nullptr, noRope, false, ActivationQuant::HadamardFP4,
                       nullptr, cpu.data()};
    cpu_->headNormRope(a, nullptr);
    for (const float v : cpu) ASSERT_EQ(v, 0x1p-127f);
    DeviceBuffer<float> dData(data.size());
    a.data = upload(dData, data);
    gpu_->headNormRope(a, stream_);
    const auto gpu = download(dData);
    for (std::size_t i = 0; i < gpu.size(); ++i) ASSERT_EQ(qat::bitsOf(gpu[i]), qat::bitsOf(cpu[i])) << i;

    // The packed minimum-scale record (scale byte 1, code 0.5) decodes and
    // scores to subnormals on the device: query 2^-7 per channel gives block
    // sums 2^-3 and a score of 2 * 2^-3 * 2^-126 = 2^-128. A flushing device
    // would tie it with the zero key at block 0 and select the lower id.
    const PackedIndexerKeyFormat format{64};
    std::vector<std::uint8_t> pool(2 * static_cast<std::size_t>(format.entryBytes()));
    const std::vector<float> zeros(64, 0.0f);
    qat::packIndexerKey(format, zeros.data(), pool.data());
    qat::packIndexerKey(format, cpu.data(), pool.data() + format.entryBytes());
    ASSERT_EQ(pool[format.entryBytes() + format.scaleOffset()], 1);
    ASSERT_EQ(qat::decodeIndexerChannel(format, pool.data() + format.entryBytes(), 5), 0x1p-127f);
    std::vector<float> query(64, 0x1p-7f), weights{1.0f};
    std::vector<std::int32_t> pos{7}, cpuSelected(1), gpuSelected;
    std::vector<float> cpuScores(2, NAN);
    IndexerTopKArgs k{{1, nullptr}, 1, format, 4, 1, 2, 1, pos.data(), query.data(), weights.data(), 1.0f,
                      pool.data(), cpuScores.data(), cpuSelected.data()};
    cpu_->indexerTopK(k, nullptr);
    EXPECT_EQ(cpuScores[1], 0x1p-128f);
    EXPECT_EQ(cpuSelected[0], 1);
    DeviceBuffer<std::int32_t> dPos(1), dSelected(1);
    DeviceBuffer<float> dQuery(64), dWeights(1), dScores(2);
    DeviceBuffer<std::uint8_t> dPool(pool.size());
    k.positions = upload(dPos, pos);
    k.query = upload(dQuery, query);
    k.weights = upload(dWeights, weights);
    k.pool = upload(dPool, pool);
    k.scores = dScores.data;
    k.selected = dSelected.data;
    gpu_->indexerTopK(k, stream_);
    const auto gpuScores = download(dScores);
    EXPECT_EQ(qat::bitsOf(gpuScores[1]), qat::bitsOf(cpuScores[1]));
    EXPECT_EQ(download(dSelected)[0], 1);
}
