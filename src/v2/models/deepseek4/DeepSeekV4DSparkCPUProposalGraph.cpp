/**
 * @file DeepSeekV4DSparkCPUProposalGraph.cpp
 * @brief Compose CPU draft ingress and ordered Markov publication over the original native graph.
 *
 * Each row's actual sampled token is the next W1 predecessor. Shared Markov
 * and support scratch retire before that lookup can start.
 */
#include "DeepSeekV4DSparkCPUProposalGraph.h"
#include "DeepSeekV4BufferId.h"

#include "DeepSeekV4DSparkCPUExactProjectionStage.h"
#include "execution/compute_stages/stages/EmbeddingStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/common/SamplingMath.h"
#include "kernels/cpu/CPURetainedTeamBarrier.h"
#include "kernels/cpu/sampling/CPUSamplerPrimitives.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerification.h"
#include "memory/BufferArena.h"
#include "tensors/Tensors.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using G = DrafterGlobalWeight;
using Ops = DeepSeekV4PrimitiveStage;
using Sidecar = DeepSeekV4PreparedDrafter;

/** @brief Report a broken proposal contract without selecting another execution law. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 DSpark CPU proposal: ") + why);
}

/** @brief Authenticate the same immutable law for cold workspace and graph lowering. */
void checkPolicy(const DeepSeekV4DrafterManifest &m, DSparkDraftHeadPolicy p)
{
    require(p.topK > 0 && p.topK <= m.block().vocab && p.topK <= sampling_math::kMaxTopK &&
        (p.selection == DSparkDraftSelection::Greedy ? p.topK == 1 && p.topP == 1.f && p.temperature == 0.f :
            p.selection == DSparkDraftSelection::Stochastic && std::isfinite(p.temperature) && p.temperature > 0.f &&
            p.topP > 0.f && p.topP <= 1.f), "invalid fixed sampling policy");
}

/** @brief Bind only original admitted arena roots on this CPU. */
TensorBase &root(const BufferArena &arena, BufferId id, DeviceId device)
{
    auto *t = dynamic_cast<TensorBase *>(arena.getTensor(id));
    require(t && t->home_device() == device && t->raw_data() && !t->is_view() && t->transferStorageOwner() == t,
        "missing original CPU arena root");
    return *t;
}

/** @brief Publish the fixed block of one sampled anchor followed by noise, not padding. */
class DraftIngress final : public IComputeStage
{
public:
    /** @brief Pin the target vocabulary roots and read frontier/anchor only at execution. */
    DraftIngress(std::shared_ptr<const Sidecar> owner, DSparkCPUProposalControl control, const BufferArena &arena,
        std::shared_ptr<TensorBase> embedding, std::shared_ptr<TensorBase> head)
        : IComputeStage(owner->device()), owner_(std::move(owner)), control_(control),
          ids_(root(arena, deepseek4::DSPARK_BLOCK_IDS, device())), positions_(root(arena, deepseek4::DSPARK_POSITIONS, device())),
          vocabulary_{std::move(embedding), std::move(head)} {}

    /** @brief Materialize only the exact live draft rows on the original CPU participant. */
    bool execute(IDeviceContext *ctx) override
    {
        if (!ensureContext(ctx, "DSpark draft ingress")) return false;
        const auto &m = owner_->manifest();
        const int frontier = *control_.position, anchor = *control_.anchor, rows = m.blockSize();
        require(frontier > 0 && frontier <= m.contextLimit() - rows && anchor >= 0 && anchor < m.block().vocab,
            "invalid original anchor or committed position");
        auto *ids = static_cast<std::int32_t *>(ids_.raw_mutable_data());
        auto *positions = static_cast<std::int32_t *>(positions_.raw_mutable_data());
        for (int r = 0; r < rows; ++r)
        {
            ids[r] = r ? m.noiseToken() : anchor;
            positions[r] = frontier + r;
        }
        return true;
    }
    /** @return Single-threaded ingress stays inside the retained OpenMP team. */
    CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
    { return device().is_cpu() ? CPURetainedTeamMode::MasterSingle : CPURetainedTeamMode::None; }
    /** @return Native draft preparation stage category. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Named ingress edge into the original embedding stage. */
    std::string name() const override { return "dspark_block_inputs"; }
    /** @return Only the owner CPU can consume these host controls. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::CPU; }
    /** @return Arena roots changed by this ingress. */
    StageBufferContract bufferContract() const override
    { return StageBufferContract::build().addOutput(deepseek4::DSPARK_BLOCK_IDS, "INT32").addOutput(deepseek4::DSPARK_POSITIONS, "INT32"); }
protected:
    /** @return No observations of live host control cells. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
private:
    std::shared_ptr<const Sidecar> owner_;
    DSparkCPUProposalControl control_;
    TensorBase &ids_, &positions_;
    std::array<std::shared_ptr<TensorBase>, 2> vocabulary_; ///< Original target leases, not new tensor payloads.
};

/**
 * @brief Decode anchor + one shared noise row, then replicate the noise row to rows 2..blockSize-1.
 * @details Track 113 shared noise-row reuse: rows 1..blockSize-1 all reference noiseToken, so decoding
 *          only 2 rows and copying row 1 into rows 2..blockSize-1 is 0-ULP bit-identical.
 */
class DraftBlockEmbeddingStage final : public EmbeddingStage
{
public:
    DraftBlockEmbeddingStage(Params p, std::optional<BufferId> tokenRoot, int totalRows, int hidden, TensorBase &outTensor)
        : EmbeddingStage(std::move(p)), tokenRoot_(tokenRoot), totalRows_(totalRows), hidden_(hidden), outputTensor_(outTensor) {}

    bool execute(IDeviceContext *ctx) override
    {
        if (!EmbeddingStage::execute(ctx)) return false;
        if (totalRows_ > 2)
        {
            const bool in_team = ::llaminar::v2::inLexicalWorkshare();
            if (in_team) cpu::retainedTeamBarrier();
            auto *const out = static_cast<float *>(outputTensor_.raw_mutable_data());
            const float *const noiseRow = out + static_cast<std::size_t>(hidden_);
            const int tid = in_team ? omp_get_thread_num() : 0;
            const int nt = in_team ? std::max(1, omp_get_num_threads()) : 1;
            for (int r = 2 + tid; r < totalRows_; r += nt)
                std::copy_n(noiseRow, hidden_, out + static_cast<std::size_t>(r) * hidden_);
            if (in_team) cpu::retainedTeamBarrier();
        }
        return true;
    }

    StageBufferContract bufferContract() const override
    {
        auto c = EmbeddingStage::bufferContract();
        if (tokenRoot_) c.addInput(*tokenRoot_, "INT32");
        return c;
    }
private:
    std::optional<BufferId> tokenRoot_;
    int totalRows_;
    int hidden_;
    TensorBase &outputTensor_;
};

/** @return One of the manifest-supported native confidence matrix formats. */
WeightFormat confidenceFormat(TensorType type)
{
    switch (type)
    {
    case TensorType::FP32: return WeightFormat::FP32;
    case TensorType::BF16: return WeightFormat::BF16;
    case TensorType::Q8_0: return WeightFormat::Q8_0;
    default: throw std::invalid_argument("DeepSeek-V4 DSpark confidence has unsupported source format");
    }
}

/** @brief Exact BF16 -> FP32 bit conversion (zero rounding loss). */
inline float bf16BitsToFloat(std::uint16_t bits) noexcept
{
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

/**
 * @brief Exact 0-ULP fused BF16 markov_w2 (K=256) + logits[row][c] += bias + greedy lower-ID argmax.
 * @details Preserves the exact 256-lane binary reduction tree (+128 -> +64 -> +32 -> +16 -> +8 -> +4 -> +2 -> +1)
 *          matching FloatingPointGemmKernel's k==256 BF16 GEMV across AVX-512, AVX2, and Scalar while eliminating
 *          the separate 517 KB markov_bias write/read and the second 517 KB logits pass.
 */
void fusedMarkovBF16Rank256GreedySlice(
    const std::uint16_t *__restrict w2,
    const float *__restrict w1,
    float *__restrict logits,
    int vocab,
    int tid,
    int nt,
    float &best_v,
    int &best_id) noexcept
{
    const int chunk = (vocab + nt - 1) / nt;
    const int c0 = std::min(vocab, tid * chunk);
    const int c1 = std::min(vocab, c0 + chunk);
    best_v = -std::numeric_limits<float>::infinity();
    best_id = -1;
    if (c0 >= c1) return;

#if defined(__AVX512F__)
    __m512 a_cache[16];
    for (int g = 0; g < 16; ++g)
        a_cache[g] = _mm512_loadu_ps(w1 + g * 16);

    auto load_w16 = [](const std::uint16_t *p) __attribute__((always_inline)) -> __m512 {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
    };
    auto dot256 = [&](const std::uint16_t *row) __attribute__((always_inline)) -> float {
        auto p64 = [&](int g) __attribute__((always_inline)) -> __m512 {
            const __m512 p0 = _mm512_mul_ps(a_cache[g],      load_w16(row + g * 16));
            const __m512 p1 = _mm512_mul_ps(a_cache[g + 8],  load_w16(row + (g + 8) * 16));
            const __m512 p2 = _mm512_mul_ps(a_cache[g + 4],  load_w16(row + (g + 4) * 16));
            const __m512 p3 = _mm512_mul_ps(a_cache[g + 12], load_w16(row + (g + 12) * 16));
            return _mm512_add_ps(_mm512_add_ps(p0, p1), _mm512_add_ps(p2, p3));
        };
        const __m512 q0 = _mm512_add_ps(p64(0), p64(2));
        const __m512 q1 = _mm512_add_ps(p64(1), p64(3));
        const __m512 t16 = _mm512_add_ps(q0, q1);
        const __m256 t8 = _mm256_add_ps(_mm512_castps512_ps256(t16), _mm512_extractf32x8_ps(t16, 1));
        const __m128 t4 = _mm_add_ps(_mm256_castps256_ps128(t8), _mm256_extractf128_ps(t8, 1));
        const __m128 t2 = _mm_add_ps(t4, _mm_movehl_ps(t4, t4));
        const __m128 t1 = _mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1));
        return _mm_cvtss_f32(t1);
    };

    int c = c0;
    for (; c + 4 <= c1; c += 4)
    {
        if (c + 8 <= c1)
        {
            const char *pf = reinterpret_cast<const char *>(w2 + static_cast<std::size_t>(c + 4) * 256u);
            _mm_prefetch(pf + 0, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0);
            _mm_prefetch(pf + 1024, _MM_HINT_T0);
            _mm_prefetch(pf + 1536, _MM_HINT_T0);
        }
        const float b0 = dot256(w2 + static_cast<std::size_t>(c + 0) * 256u);
        const float b1 = dot256(w2 + static_cast<std::size_t>(c + 1) * 256u);
        const float b2 = dot256(w2 + static_cast<std::size_t>(c + 2) * 256u);
        const float b3 = dot256(w2 + static_cast<std::size_t>(c + 3) * 256u);
        const float v0 = logits[c + 0] + b0; logits[c + 0] = v0;
        const float v1 = logits[c + 1] + b1; logits[c + 1] = v1;
        const float v2 = logits[c + 2] + b2; logits[c + 2] = v2;
        const float v3 = logits[c + 3] + b3; logits[c + 3] = v3;
        if (!std::isnan(v0) && (best_id < 0 || v0 > best_v)) { best_v = v0; best_id = c + 0; }
        if (!std::isnan(v1) && (best_id < 0 || v1 > best_v)) { best_v = v1; best_id = c + 1; }
        if (!std::isnan(v2) && (best_id < 0 || v2 > best_v)) { best_v = v2; best_id = c + 2; }
        if (!std::isnan(v3) && (best_id < 0 || v3 > best_v)) { best_v = v3; best_id = c + 3; }
    }
    for (; c < c1; ++c)
    {
        const float v = logits[c] + dot256(w2 + static_cast<std::size_t>(c) * 256u);
        logits[c] = v;
        if (!std::isnan(v) && (best_id < 0 || v > best_v)) { best_v = v; best_id = c; }
    }
#elif defined(__AVX2__)
    auto load_w8 = [](const std::uint16_t *p) __attribute__((always_inline)) -> __m256 {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
    };
    auto reduce8 = [](__m256 v) __attribute__((always_inline)) -> float {
        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        return _mm_cvtss_f32(s1);
    };
    auto dot256 = [&](const std::uint16_t *row) __attribute__((always_inline)) -> float {
        auto p64 = [&](int g) __attribute__((always_inline)) -> __m256 {
            const __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(w1 + g * 8),        load_w8(row + g * 8));
            const __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(w1 + (g + 16) * 8), load_w8(row + (g + 16) * 8));
            const __m256 p2 = _mm256_mul_ps(_mm256_loadu_ps(w1 + (g + 8) * 8),  load_w8(row + (g + 8) * 8));
            const __m256 p3 = _mm256_mul_ps(_mm256_loadu_ps(w1 + (g + 24) * 8), load_w8(row + (g + 24) * 8));
            return _mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3));
        };
        const __m256 q0 = _mm256_add_ps(p64(0), p64(4));
        const __m256 q2 = _mm256_add_ps(p64(2), p64(6));
        const __m256 u0 = _mm256_add_ps(q0, q2);
        const __m256 q1 = _mm256_add_ps(p64(1), p64(5));
        const __m256 q3 = _mm256_add_ps(p64(3), p64(7));
        const __m256 u1 = _mm256_add_ps(q1, q3);
        return reduce8(_mm256_add_ps(u0, u1));
    };

    int c = c0;
    for (; c + 4 <= c1; c += 4)
    {
        if (c + 8 <= c1)
        {
            const char *pf = reinterpret_cast<const char *>(w2 + static_cast<std::size_t>(c + 4) * 256u);
            _mm_prefetch(pf + 0, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0);
            _mm_prefetch(pf + 1024, _MM_HINT_T0);
            _mm_prefetch(pf + 1536, _MM_HINT_T0);
        }
        const float b0 = dot256(w2 + static_cast<std::size_t>(c + 0) * 256u);
        const float b1 = dot256(w2 + static_cast<std::size_t>(c + 1) * 256u);
        const float b2 = dot256(w2 + static_cast<std::size_t>(c + 2) * 256u);
        const float b3 = dot256(w2 + static_cast<std::size_t>(c + 3) * 256u);
        const float v0 = logits[c + 0] + b0; logits[c + 0] = v0;
        const float v1 = logits[c + 1] + b1; logits[c + 1] = v1;
        const float v2 = logits[c + 2] + b2; logits[c + 2] = v2;
        const float v3 = logits[c + 3] + b3; logits[c + 3] = v3;
        if (!std::isnan(v0) && (best_id < 0 || v0 > best_v)) { best_v = v0; best_id = c + 0; }
        if (!std::isnan(v1) && (best_id < 0 || v1 > best_v)) { best_v = v1; best_id = c + 1; }
        if (!std::isnan(v2) && (best_id < 0 || v2 > best_v)) { best_v = v2; best_id = c + 2; }
        if (!std::isnan(v3) && (best_id < 0 || v3 > best_v)) { best_v = v3; best_id = c + 3; }
    }
    for (; c < c1; ++c)
    {
        const float v = logits[c] + dot256(w2 + static_cast<std::size_t>(c) * 256u);
        logits[c] = v;
        if (!std::isnan(v) && (best_id < 0 || v > best_v)) { best_v = v; best_id = c; }
    }
#else
    float p[256];
    for (int c = c0; c < c1; ++c)
    {
        const std::uint16_t *row = w2 + static_cast<std::size_t>(c) * 256u;
        for (int i = 0; i < 256; ++i)
            p[i] = w1[i] * bf16BitsToFloat(row[i]);
        for (int stride = 128; stride >= 1; stride >>= 1)
            for (int i = 0; i < stride; ++i)
                p[i] = p[i] + p[i + stride];
        const float v = logits[c] + p[0];
        logits[c] = v;
        if (!std::isnan(v) && (best_id < 0 || v > best_v)) { best_v = v; best_id = c; }
    }
#endif
}

/**
 * @brief Fused single-team target LM head + sequential Markov W1/W2 + confidence + exact causal early stopping.
 * @details Combines dspark.head.target_lm and all active Markov publication hops into ONE retained-team stage:
 *   1. Before touching target output.weight (298 MB+), evaluates confidence[0] when ConfidenceCost causal early-stop
 *      is active and aborts immediately with depth=0 if hop 0 fails (0-ULP exact to chooseDSparkVerificationDepth).
 *   2. Executes target_lm once across the activeRows_ live rows inside the retained OpenMP team.
 *   3. For each hop row=0..activeRows_-1: evaluates confidence[row] BEFORE markov_w2, stopping immediately on
 *      causal ConfidenceCost rejection, and runs fused 3-ISA 0-ULP BF16 markov_w2 + logits += bias + greedy argmax.
 */
class DSparkCPUFusedHeadMarkovStage final : public IComputeStage, public IWorkspaceConsumer
{
public:
    DSparkCPUFusedHeadMarkovStage(
        std::shared_ptr<const Sidecar> owner,
        const BufferArena &arena,
        DSparkCPUProposalControl control,
        DSparkDraftHeadPolicy policy,
        int activeRows,
        int supportStride,
        const WeightBinding &headWeight,
        PreparedWeightStore &targetStore,
        const WeightBinding &w1Weight,
        const WeightBinding &w2Weight,
        PreparedWeightStore &draftStore)
        : IComputeStage(owner->device()),
          owner_(std::move(owner)),
          control_(control),
          policy_(policy),
          activeRows_(activeRows),
          supportStride_(supportStride),
          preNorm_(f(arena, deepseek4::DSPARK_HEAD_RAW)),
          logits_(f(arena, deepseek4::DSPARK_LOGITS)),
          embedding_(f(arena, deepseek4::DSPARK_MARKOV_W1)),
          bias_(f(arena, deepseek4::DSPARK_MARKOV_BIAS)),
          confidenceInput_(f(arena, deepseek4::DSPARK_CONF_INPUT)),
          confidence_(f(arena, deepseek4::DSPARK_CONFIDENCE)),
          values_(f(arena, deepseek4::DSPARK_TOPK_VALS)),
          probs_(f(arena, deepseek4::DSPARK_PROBABILITY)),
          topIds_(i(arena, deepseek4::DSPARK_TOPK_IDS)),
          support_(i(arena, deepseek4::DSPARK_SUPPORT)),
          proposals_(i(arena, deepseek4::DSPARK_PROPOSALS)),
          headTensor_(*headWeight.tensor),
          w1Tensor_(*w1Weight.tensor),
          w2Tensor_(*w2Weight.tensor),
          targetStore_(targetStore),
          draftStore_(draftStore),
          headRef_(headWeight.prepared.value_or(PreparedWeightRef{})),
          w2Ref_(w2Weight.prepared.value_or(PreparedWeightRef{})),
          confidenceWeight_(*owner_->global(G::Confidence).tensor),
          confidenceType_(confidenceFormat(confidenceWeight_.native_type())),
          projection_(createCPUDeepSeekV4Kernels()),
          headStage_(GEMMStage::Params{
              .device_id = owner_->device(),
              .A = &root(arena, deepseek4::DSPARK_NORMALIZED, owner_->device()),
              .B = headWeight.tensor,
              .C = &root(arena, deepseek4::DSPARK_LOGITS, owner_->device()),
              .m = activeRows_,
              .n = owner_->manifest().block().vocab,
              .k = owner_->manifest().hidden(),
              .a_buffer_id = deepseek4::DSPARK_NORMALIZED,
              .c_buffer_id = deepseek4::DSPARK_LOGITS,
              .prepared_ref = headWeight.prepared,
              .prepared_store = &targetStore}, owner_),
          w2Stage_(GEMMStage::Params{
              .device_id = owner_->device(),
              .A = &root(arena, deepseek4::DSPARK_MARKOV_W1, owner_->device()),
              .B = w2Weight.tensor,
              .C = &root(arena, deepseek4::DSPARK_MARKOV_BIAS, owner_->device()),
              .m = 1,
              .n = owner_->manifest().block().vocab,
              .k = owner_->manifest().markovRank(),
              .a_buffer_id = deepseek4::DSPARK_MARKOV_W1,
              .c_buffer_id = deepseek4::DSPARK_MARKOV_BIAS,
              .prepared_ref = w2Weight.prepared,
              .prepared_store = &draftStore}, owner_),
          w1FallbackStage_(EmbeddingStage::Params{
              .device_id = owner_->device(),
              .embed_table = w1Weight.tensor,
              .token_ids = &w1LookupToken_,
              .output = &root(arena, deepseek4::DSPARK_MARKOV_W1, owner_->device()),
              .num_tokens = 1,
              .d_model = owner_->manifest().markovRank(),
              .vocab_size = owner_->manifest().block().vocab,
              .local_vocab_size = owner_->manifest().block().vocab,
              .output_buffer_id = deepseek4::DSPARK_MARKOV_W1})
    {
        require(confidenceWeight_.raw_data() && w1Tensor_.raw_data(),
            "missing CPU Markov W1 or confidence matrix");
        const int vocab = owner_->manifest().block().vocab;
        const int rank = owner_->manifest().markovRank();
        w1FastBF16_ = (w1Tensor_.native_type() == TensorType::BF16 &&
                       w1Tensor_.shape() == std::vector<std::size_t>{static_cast<std::size_t>(vocab), static_cast<std::size_t>(rank)});
        w1FastFP32_ = (w1Tensor_.native_type() == TensorType::FP32 &&
                       w1Tensor_.shape() == std::vector<std::size_t>{static_cast<std::size_t>(vocab), static_cast<std::size_t>(rank)});
        ITensorGemm *const w2Gemm = w2Weight.prepared ? draftStore.gemmKernel(*w2Weight.prepared) : nullptr;
        ContiguousFloatingPointWeightDescriptor w2Desc{};
        if (policy_.selection == DSparkDraftSelection::Greedy &&
            rank == 256 && w2Gemm &&
            w2Gemm->exportContiguousFloatingPointWeights(w2Desc) &&
            w2Desc.type == TensorType::BF16 &&
            w2Desc.n == vocab && w2Desc.k == 256 &&
            w2Desc.data != nullptr)
        {
            w2FastBF16Data_ = static_cast<const std::uint16_t *>(w2Desc.data);
            w2FastBF16Rank256_ = true;
        }
    }

    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        const auto &m = owner_->manifest();
        auto req = headStage_.getWorkspaceRequirements(activeRows_, m.block().vocab, m.hidden());
        req.merge(w2Stage_.getWorkspaceRequirements(1, m.block().vocab, m.markovRank()));
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        workspace_ = workspace;
        headStage_.bindWorkspace(workspace);
        w2Stage_.bindWorkspace(workspace);
    }
    void unbindWorkspace() override
    {
        workspace_ = nullptr;
        headStage_.unbindWorkspace();
        w2Stage_.unbindWorkspace();
    }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
    {
        if (!device().is_cpu()) return CPURetainedTeamMode::None;
        if (headStage_.cpuRetainedTeamMode() != CPURetainedTeamMode::CollectiveTeam)
            return CPURetainedTeamMode::None;
        if (!w2FastBF16Rank256_ && w2Stage_.cpuRetainedTeamMode() != CPURetainedTeamMode::CollectiveTeam)
            return CPURetainedTeamMode::None;
        if (!w1FastBF16_ && !w1FastFP32_ && w1FallbackStage_.cpuRetainedTeamMode() == CPURetainedTeamMode::None)
            return CPURetainedTeamMode::None;
        return CPURetainedTeamMode::CollectiveTeam;
    }

    void prepareForRetainedTeam(IDeviceContext *ctx) override
    {
        headStage_.prepareForRetainedTeam(ctx);
        if (!w2FastBF16Rank256_)
            w2Stage_.prepareForRetainedTeam(ctx);
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ensureContext(ctx, "DSpark fused head & Markov")) return false;
        const bool in_team = ::llaminar::v2::inLexicalWorkshare();
        const int tid = in_team ? omp_get_thread_num() : 0;
        const auto sync = [&]() {
            if (in_team) cpu::retainedTeamBarrier();
        };

        const auto &m = owner_->manifest();
        const int hidden = m.hidden(), rank = m.markovRank(), vocab = m.block().vocab, k = policy_.topK;
        const bool greedy = (policy_.selection == DSparkDraftSelection::Greedy);
        auto *const stopping = control_.stopping;
        const bool useEarlyStop = (stopping != nullptr && stopping->enabled);

        auto loadW1AndPrepConfidence = [&](int row, int pred) {
            if (tid == 0)
            {
                require(pred >= 0 && pred < vocab, "Markov predecessor token is out of vocabulary");
                if (w1FastBF16_)
                {
                    const auto *src = static_cast<const std::uint16_t *>(w1Tensor_.raw_data()) +
                                      static_cast<std::size_t>(pred) * rank;
                    for (int idx = 0; idx < rank; ++idx)
                        embedding_[idx] = bf16BitsToFloat(src[idx]);
                }
                else if (w1FastFP32_)
                {
                    const auto *src = static_cast<const float *>(w1Tensor_.raw_data()) +
                                      static_cast<std::size_t>(pred) * rank;
                    std::copy_n(src, rank, embedding_);
                }
                else
                {
                    w1LookupToken_ = pred;
                    require(w1FallbackStage_.execute(ctx), "Markov W1 fallback embedding failed");
                }
                std::copy_n(preNorm_ + static_cast<std::size_t>(row) * hidden, hidden, confidenceInput_);
                std::copy_n(embedding_, rank, confidenceInput_ + hidden);
            }
            sync();
            projection_->groupedProjection({.extent = {.rows = 1}, .groups = 1, .rank = 1, .groupWidth = hidden + rank,
                .format = confidenceType_, .weight = confidenceWeight_.raw_data(),
                .input = confidenceInput_, .output = confidence_ + row}, nullptr);
            sync();
        };

        if (tid == 0)
        {
            early_stop_ = false;
            best_depth_ = 0;
            best_progress_ = 1.0;
            best_cost_ = 0.0;
            survival_ = 1.0;
            progress_ = 1.0;
            if (stopping) stopping->chosenDepth = -1;
        }
        sync();

        // Phase 0: Exact causal ConfidenceCost check for j=0 BEFORE streaming output.weight (298 MB+) or markov_w2!
        bool precomputedConf0 = false;
        if (useEarlyStop)
        {
            loadW1AndPrepConfidence(0, *control_.anchor);
            precomputedConf0 = true;
            if (tid == 0)
            {
                const int cap = std::min(stopping->liveCapacity, activeRows_);
                if (!stopping->price.transactionNanoseconds || stopping->price.entries <= cap || cap <= 0)
                {
                    stopping->chosenDepth = cap == 0 ? 0 : -2;
                    early_stop_ = true;
                }
                else
                {
                    const double cost0 = static_cast<double>(stopping->price.transactionNanoseconds[0]);
                    const double cost1 = static_cast<double>(stopping->price.transactionNanoseconds[1]);
                    const double c0 = confidence_[0];
                    if (cost0 == 0.0 || cost1 == 0.0 || !(c0 >= -FLT_MAX && c0 <= FLT_MAX))
                    {
                        stopping->chosenDepth = -2;
                        early_stop_ = true;
                    }
                    else
                    {
                        best_cost_ = cost0;
                        const double e = std::exp(-std::fabs(c0));
                        survival_ *= (c0 < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e));
                        progress_ += survival_;
                        if (!(progress_ / cost1 > best_progress_ / best_cost_))
                        {
                            stopping->chosenDepth = 0;
                            early_stop_ = true;
                        }
                        else
                        {
                            best_cost_ = cost1;
                            best_progress_ = progress_;
                            best_depth_ = 1;
                        }
                    }
                }
            }
            sync();
            if (early_stop_) return true;
        }

        // Phase 1: Single-pass target LM head over activeRows_ inside the retained OpenMP team.
        if (!headStage_.execute(ctx)) return false;
        sync();

        // Phase 2: Sequential Markov hops with causal early stopping and fused 3-ISA W2 + logits + argmax.
        for (int row = 0; row < activeRows_; ++row)
        {
            if (row > 0 || !precomputedConf0)
            {
                if (useEarlyStop && row > 0)
                {
                    if (tid == 0 && row >= stopping->liveCapacity)
                    {
                        stopping->chosenDepth = best_depth_;
                        early_stop_ = true;
                    }
                    sync();
                    if (early_stop_) break;
                }
                const int pred = row ? proposals_[row - 1] : *control_.anchor;
                loadW1AndPrepConfidence(row, pred);
                if (useEarlyStop && row > 0)
                {
                    if (tid == 0)
                    {
                        const double cost = static_cast<double>(stopping->price.transactionNanoseconds[row + 1]);
                        const double c = confidence_[row];
                        if (cost == 0.0 || !(c >= -FLT_MAX && c <= FLT_MAX))
                        {
                            stopping->chosenDepth = -2;
                            early_stop_ = true;
                        }
                        else
                        {
                            const double e = std::exp(-std::fabs(c));
                            survival_ *= (c < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e));
                            progress_ += survival_;
                            if (!(progress_ / cost > best_progress_ / best_cost_))
                            {
                                stopping->chosenDepth = best_depth_;
                                early_stop_ = true;
                            }
                            else
                            {
                                best_cost_ = cost;
                                best_progress_ = progress_;
                                best_depth_ = row + 1;
                            }
                        }
                    }
                    sync();
                    if (early_stop_) break;
                }
            }

            auto *const logits = logits_ + static_cast<std::size_t>(row) * vocab;
            if (w2FastBF16Rank256_)
            {
                const auto *const w2bf16 = w2FastBF16Data_;
                auto run_fused_markov = [&]() {
                    const int my_tid = omp_get_thread_num();
                    const int my_nt = std::max(1, omp_get_num_threads());
                    if (my_tid == 0)
                        argmax_slots_ = (my_nt <= kMaxArgmaxSlots) ? my_nt : 0;
                    float bv = -std::numeric_limits<float>::infinity();
                    int bid = -1;
                    fusedMarkovBF16Rank256GreedySlice(w2bf16, embedding_, logits, vocab, my_tid, my_nt, bv, bid);
                    if (my_nt <= kMaxArgmaxSlots)
                    {
                        partial_best_val_[my_tid] = bv;
                        partial_best_id_[my_tid] = bid;
                    }
                };
                OMP_WORKSHARE_REGION(run_fused_markov);
                sync();
            }
            else
            {
                if (!w2Stage_.execute(ctx)) return false;
                sync();
                auto add_and_reduce = [&]() {
                    const int my_tid = omp_get_thread_num();
                    const int my_nt = std::max(1, omp_get_num_threads());
                    const bool fused_greedy = greedy && (my_nt <= kMaxArgmaxSlots);
                    if (my_tid == 0)
                        argmax_slots_ = fused_greedy ? my_nt : 0;
                    if (fused_greedy)
                    {
                        const int chunk = (vocab + my_nt - 1) / my_nt;
                        const int t0 = std::min(vocab, my_tid * chunk);
                        const int t1 = std::min(vocab, t0 + chunk);
                        float best_v = -std::numeric_limits<float>::infinity();
                        int best_id = -1;
                        int t = t0;
#if defined(__AVX512F__)
                        if (t1 - t >= 16)
                        {
                            __m512 vbest = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
                            __m512i ibest = _mm512_set1_epi32(-1);
                            const __m512i vzero = _mm512_setzero_si512();
                            const __m512i vstep = _mm512_set1_epi32(16);
                            __m512i vidx = _mm512_add_epi32(
                                _mm512_set1_epi32(t),
                                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
                            for (; t + 16 <= t1; t += 16)
                            {
                                const __m512 v = _mm512_add_ps(_mm512_loadu_ps(logits + t), _mm512_loadu_ps(bias_ + t));
                                _mm512_storeu_ps(logits + t, v);
                                const __mmask16 gt = _mm512_cmp_ps_mask(v, vbest, _CMP_GT_OQ);
                                const __mmask16 init = static_cast<__mmask16>(
                                    _mm512_cmp_epi32_mask(ibest, vzero, _MM_CMPINT_LT) & _mm512_cmp_ps_mask(v, v, _CMP_ORD_Q));
                                const __mmask16 upd = static_cast<__mmask16>(gt | init);
                                vbest = _mm512_mask_mov_ps(vbest, upd, v);
                                ibest = _mm512_mask_mov_epi32(ibest, upd, vidx);
                                vidx = _mm512_add_epi32(vidx, vstep);
                            }
                            alignas(64) float lv[16];
                            alignas(64) int li[16];
                            _mm512_store_ps(lv, vbest);
                            _mm512_store_si512(li, ibest);
                            for (int lane = 0; lane < 16; ++lane)
                            {
                                const int id = li[lane];
                                const float v = lv[lane];
                                if (id >= 0 && (best_id < 0 || v > best_v || (v == best_v && id < best_id)))
                                {
                                    best_v = v;
                                    best_id = id;
                                }
                            }
                        }
#elif defined(__AVX2__)
                        if (t1 - t >= 8)
                        {
                            __m256 vbest = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
                            __m256i ibest = _mm256_set1_epi32(-1);
                            const __m256i vzero = _mm256_setzero_si256();
                            const __m256i vstep = _mm256_set1_epi32(8);
                            __m256i vidx = _mm256_add_epi32(
                                _mm256_set1_epi32(t), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                            for (; t + 8 <= t1; t += 8)
                            {
                                const __m256 v = _mm256_add_ps(_mm256_loadu_ps(logits + t), _mm256_loadu_ps(bias_ + t));
                                _mm256_storeu_ps(logits + t, v);
                                const __m256 gt = _mm256_cmp_ps(v, vbest, _CMP_GT_OQ);
                                const __m256 ord = _mm256_cmp_ps(v, v, _CMP_ORD_Q);
                                const __m256 unset = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vzero, ibest));
                                const __m256 upd = _mm256_or_ps(gt, _mm256_and_ps(unset, ord));
                                vbest = _mm256_blendv_ps(vbest, v, upd);
                                ibest = _mm256_castps_si256(
                                    _mm256_blendv_ps(_mm256_castsi256_ps(ibest), _mm256_castsi256_ps(vidx), upd));
                                vidx = _mm256_add_epi32(vidx, vstep);
                            }
                            alignas(32) float lv[8];
                            alignas(32) int li[8];
                            _mm256_store_ps(lv, vbest);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(li), ibest);
                            for (int lane = 0; lane < 8; ++lane)
                            {
                                const int id = li[lane];
                                const float v = lv[lane];
                                if (id >= 0 && (best_id < 0 || v > best_v || (v == best_v && id < best_id)))
                                {
                                    best_v = v;
                                    best_id = id;
                                }
                            }
                        }
#endif
                        for (; t < t1; ++t)
                        {
                            const float v = logits[t] + bias_[t];
                            logits[t] = v;
                            if (!std::isnan(v) && (best_id < 0 || v > best_v))
                            {
                                best_v = v;
                                best_id = t;
                            }
                        }
                        partial_best_val_[my_tid] = best_v;
                        partial_best_id_[my_tid] = best_id;
                    }
                    else
                    {
#pragma omp for schedule(static)
                        for (int t = 0; t < vocab; ++t)
                            logits[t] += bias_[t];
                    }
                };
                OMP_WORKSHARE_REGION(add_and_reduce);
                sync();
            }

            if (tid == 0)
            {
                auto *ids = support_ + static_cast<std::size_t>(row) * supportStride_;
                auto *probs = probs_ + static_cast<std::size_t>(row) * supportStride_;
                if (greedy && argmax_slots_ > 0)
                {
                    float best_v = -std::numeric_limits<float>::infinity();
                    int best_id = -1;
                    for (int s = 0; s < argmax_slots_; ++s)
                    {
                        const int id = partial_best_id_[s];
                        const float v = partial_best_val_[s];
                        if (id >= 0 && (best_id < 0 || v > best_v || (v == best_v && id < best_id)))
                        {
                            best_v = v;
                            best_id = id;
                        }
                    }
                    require(best_id >= 0 && std::isfinite(best_v), "proposal produced no finite support");
                    values_[0] = best_v;
                    topIds_[0] = best_id;
                    *ids = best_id;
                    *probs = 1.f;
                    proposals_[row] = best_id;
                }
                else
                {
                    const int count = cpu_sampling::select_topk(logits, vocab, k, values_, topIds_);
                    require(count > 0 && std::isfinite(values_[0]), "proposal produced no finite support");
                    if (greedy)
                    {
                        *ids = topIds_[0]; *probs = 1.f; proposals_[row] = topIds_[0];
                    }
                    else
                    {
                        std::fill_n(ids, k, -1);
                        std::fill_n(probs, k, 0.f);
                        require(sampling_math::build_topk_topp_distribution_from_sorted(values_, topIds_, count,
                            policy_.topP, policy_.temperature, ids, probs, values_ + k) > 0, "proposal distribution is empty");
                        const auto draw = sampling_math::mtp_spec_threshold_from_seed(*control_.seed ^ kDSparkMarkovRNGDomain,
                            *control_.position + row, 0);
                        const auto token = sampleDSparkProbabilityRow(DSparkProbabilityRow::compact(ids, probs, k, vocab), draw);
                        require(token >= 0, "proposal published an invalid predecessor");
                        proposals_[row] = token;
                    }
                }
            }
            sync();
        }

        if (useEarlyStop && tid == 0 && stopping->chosenDepth == -1)
            stopping->chosenDepth = best_depth_;
        sync();
        return true;
    }

    ComputeStageType type() const override { return ComputeStageType::MTP_DRAFT_TOKEN_PUBLICATION; }
    std::string name() const override { return "dspark_fused_head_markov_publish"; }
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::CPU; }

    StageBufferContract bufferContract() const override
    {
        auto c = StageBufferContract::build()
            .addInput(deepseek4::DSPARK_HEAD_RAW, "FP32")
            .addInput(deepseek4::DSPARK_NORMALIZED, "FP32")
            .addOutput(deepseek4::DSPARK_LOGITS, "FP32")
            .addOutput(deepseek4::DSPARK_MARKOV_W1, "FP32")
            .addOutput(deepseek4::DSPARK_MARKOV_BIAS, "FP32")
            .addOutput(deepseek4::DSPARK_CONF_INPUT, "FP32")
            .addOutput(deepseek4::DSPARK_CONFIDENCE, "FP32")
            .addOutput(deepseek4::DSPARK_TOPK_VALS, "FP32")
            .addOutput(deepseek4::DSPARK_TOPK_IDS, "INT32")
            .addOutput(deepseek4::DSPARK_SUPPORT, "INT32")
            .addOutput(deepseek4::DSPARK_PROBABILITY, "FP32")
            .addOutput(deepseek4::DSPARK_PROPOSALS, "INT32");
        c.addPreparedWeight(&headTensor_, &targetStore_, headRef_);
        c.addWeight(&w1Tensor_);
        c.addPreparedWeight(&w2Tensor_, &draftStore_, w2Ref_);
        c.addWeight(&confidenceWeight_);
        return c;
    }

protected:
    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo result;
        result.addScalarInt("active_rows", activeRows_);
        result.addScalarInt("support_slots", policy_.topK);
        return result;
    }

private:
    static constexpr int kMaxArgmaxSlots = 128;
    float *f(const BufferArena &arena, B id) const { return static_cast<float *>(root(arena, id, device()).raw_mutable_data()); }
    std::int32_t *i(const BufferArena &arena, B id) const
    { return static_cast<std::int32_t *>(root(arena, id, device()).raw_mutable_data()); }

    std::shared_ptr<const Sidecar> owner_;
    DSparkCPUProposalControl control_;
    DSparkDraftHeadPolicy policy_;
    int activeRows_, supportStride_;
    float *preNorm_, *logits_, *embedding_, *bias_, *confidenceInput_, *confidence_, *values_, *probs_;
    std::int32_t *topIds_, *support_, *proposals_;
    TensorBase &headTensor_, &w1Tensor_, &w2Tensor_;
    PreparedWeightStore &targetStore_, &draftStore_;
    PreparedWeightRef headRef_, w2Ref_;
    TensorBase &confidenceWeight_;
    WeightFormat confidenceType_;
    std::unique_ptr<IDeepSeekV4Kernels> projection_;
    DSparkCPUExactProjectionStage headStage_;
    DSparkCPUExactProjectionStage w2Stage_;
    std::int32_t w1LookupToken_ = 0;
    EmbeddingStage w1FallbackStage_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    bool w1FastBF16_ = false;
    bool w1FastFP32_ = false;
    bool w2FastBF16Rank256_ = false;
    const std::uint16_t *w2FastBF16Data_ = nullptr;
    bool early_stop_ = false;
    int best_depth_ = 0;
    double best_progress_ = 1.0;
    double best_cost_ = 0.0;
    double survival_ = 1.0;
    double progress_ = 1.0;
    int argmax_slots_ = 0;
    std::array<float, kMaxArgmaxSlots> partial_best_val_{};
    std::array<int, kMaxArgmaxSlots> partial_best_id_{};
};
} // namespace

std::array<GraphArenaStorageEntry, 13> makeDSparkCPUProposalWorkspace(
    const DeepSeekV4DrafterManifest &m, DeviceId device, int supportCapacity)
{
    require(device.is_cpu() && device.is_valid(), "workspace requires its original CPU participant");
    require(supportCapacity > 0 && supportCapacity <= m.block().vocab && supportCapacity <= sampling_math::kMaxTopK,
        "workspace compact support is outside its admitted vocabulary");
    const auto make = [&](B id, int rows, int width, BufferTensorType type, BufferRole role) -> GraphArenaStorageEntry {
        return {id, {.name = deepseek4::bufferIdName(id), .role = role, .shape = {static_cast<std::size_t>(rows), static_cast<std::size_t>(width)},
            .tensor_type = type, .device = device}};
    };
    const int rows = m.blockSize(), hidden = m.hidden(), vocab = m.block().vocab, rank = m.markovRank(), k = supportCapacity;
    using T = BufferTensorType;
    using R = BufferRole;
    return {make(deepseek4::DSPARK_BLOCK_IDS, rows, 1, T::INT32, R::SCRATCH), make(deepseek4::DSPARK_EMBEDDING, rows, hidden, T::FP32, R::SCRATCH),
        make(deepseek4::DSPARK_HEAD_RAW, rows, hidden, T::FP32, R::SCRATCH), make(deepseek4::DSPARK_LOGITS, rows, vocab, T::FP32, R::SCRATCH),
        make(deepseek4::DSPARK_MARKOV_W1, 1, rank, T::FP32, R::SCRATCH), make(deepseek4::DSPARK_MARKOV_BIAS, 1, vocab, T::FP32, R::SCRATCH),
        make(deepseek4::DSPARK_CONF_INPUT, 1, hidden + rank, T::FP32, R::SCRATCH), make(deepseek4::DSPARK_TOPK_VALS, 1, 2 * k, T::FP32, R::SCRATCH),
        make(deepseek4::DSPARK_TOPK_IDS, 1, k, T::INT32, R::SCRATCH), make(deepseek4::DSPARK_CONFIDENCE, rows, 1, T::FP32, R::OUTPUT),
        make(deepseek4::DSPARK_SUPPORT, rows, k, T::INT32, R::OUTPUT), make(deepseek4::DSPARK_PROPOSALS, rows, 1, T::INT32, R::OUTPUT),
        make(deepseek4::DSPARK_PROBABILITY, rows, k, T::FP32, R::OUTPUT)};
}

ComputeGraph DSparkCPUProposalGraph::build(std::shared_ptr<const Sidecar> owner, const FrozenModelWeightSet &target,
    DSparkCPUProposalControl control, DSparkDraftHeadPolicy policy, const BufferArena &arena, int activeProposals)
{
    require(owner && control.position && control.anchor && (policy.selection == DSparkDraftSelection::Greedy || control.seed) &&
        arena.isAllocated(), "missing original owner, host controller or materialized arena");
    const auto device = owner->device();
    const auto &m = owner->manifest();
    const auto &g = m.block();
    auto &targetStore = *owner->target_store_;
    auto &draftStore = *owner->manager_->preparedWeightStore();
    checkPolicy(m, policy);
    target.validateForGraph();
    require(target.physicalMemoryOwner() == PhysicalMemoryOwner::PrimaryModelWeights &&
        target.strategy().model_id == targetStore.modelId() && targetStore.modelId() != draftStore.modelId(),
        "target vocabulary must belong to this pair's original prepared store");
    const auto original = [&](G role, WeightRole purpose) -> const WeightBinding & {
        const auto &source = m.global(role).tensor;
        const auto *binding = target.optionalLayerForDevice(-1, source.name, device);
        require(binding && binding->tensor && binding->tensor_owner && binding->tensor == binding->tensor_owner.get() &&
            binding->immutable && binding->identity.model_id == targetStore.modelId() && binding->identity.role == purpose &&
            binding->tensor->shape() == source.dimensions && binding->tensor->native_type() == ggufToTensorType(source.type),
            "unprepared or mismatched original target vocabulary tensor");
        return *binding;
    };
    const auto &embedding = original(G::TargetEmbedding, WeightRole::Embedding);
    const auto &head = original(G::TargetOutput, WeightRole::LMHead);
    const auto &w1 = owner->global(G::MarkovInput), &w2 = owner->global(G::MarkovOutput);
    require(embedding.tensor->raw_data() && w1.tensor->raw_data(), "native CPU lookup roots must be resident");
    require(head.prepared && head.prepared->binding_id == head.binding_id && head.prepared->device == device &&
        targetStore.gemmKernel(*head.prepared), "native LM head projection requires its original prepared handle");
    require(w2.prepared && w2.prepared->binding_id == w2.binding_id && w2.prepared->device == device &&
        draftStore.gemmKernel(*w2.prepared), "native Markov output projection requires its original prepared handle");
    const auto supportStride = arena.getCols(deepseek4::DSPARK_SUPPORT);
    require(supportStride > 0 && supportStride <= static_cast<std::size_t>(sampling_math::kMaxTopK) &&
        (policy.selection == DSparkDraftSelection::Greedy || supportStride == static_cast<std::size_t>(policy.topK)),
        "authored stochastic q must own the complete admitted compact row stride");
    for (const auto &[id, spec] : makeDSparkCPUProposalWorkspace(m, device, static_cast<int>(supportStride)))
    {
        const auto &t = root(arena, id, device);
        const auto type = spec.tensor_type == BufferTensorType::FP32 ? TensorType::FP32 : TensorType::INT32;
        require(t.shape() == spec.shape && t.native_type() == type && t.size_bytes() == spec.sizeBytes(),
            "original CPU proposal workspace extent changed after admission");
    }
    const auto f = [&](B id) { return FloatBinding(root(arena, id, device), id); };
    const auto ids = [&](B id) { return static_cast<const std::int32_t *>(root(arena, id, device).raw_data()); };
    const auto embed = f(deepseek4::DSPARK_EMBEDDING), trunk = f(deepseek4::DSPARK_TRUNK);
    const auto mixes = f(deepseek4::DSPARK_HC_MIX), mixed = f(deepseek4::DSPARK_HEAD_RAW), norm = f(deepseek4::DSPARK_NORMALIZED);
    const int rows = m.blockSize(), hidden = m.hidden();
    const int liveRows = activeProposals > 0 ? activeProposals : rows;
    require(liveRows > 0 && liveRows <= rows, "DSpark active proposal count is outside [1, blockSize]");
    ComputeGraph graph;
    const auto add = [&](std::string name, std::unique_ptr<IComputeStage> stage, const std::string &predecessor = {}) {
        graph.addNode(name, std::move(stage), device);
        if (!predecessor.empty()) graph.addDependency(name, predecessor);
        return name;
    };
    const auto prim = [&](const char *name, int count, Ops::Operation op, const std::string &predecessor) {
        return add(name, std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {count, std::nullopt}, .operation = std::move(op)}), predecessor);
    };
    const auto bootstrap = add("dspark.bootstrap", std::make_unique<DraftIngress>(owner, control, arena, embedding.tensor_owner, head.tensor_owner));
    const auto embedded = add("dspark.embedding", std::make_unique<DraftBlockEmbeddingStage>(EmbeddingStage::Params{
        .device_id = device, .embed_table = embedding.tensor, .token_ids = ids(deepseek4::DSPARK_BLOCK_IDS), .output = embed.tensor,
        .num_tokens = std::min(rows, 2), .d_model = hidden, .vocab_size = g.vocab, .local_vocab_size = g.vocab,
        .output_buffer_id = embed.buffer}, deepseek4::DSPARK_BLOCK_IDS, rows, hidden, *embed.tensor), bootstrap);
    const auto expanded = prim("dspark.expand", rows, Ops::HCExpand{g.hc, hidden, embed, trunk}, embedded);
    const auto last = DSparkCPUDraftFFNGraph::appendBlocks(graph, expanded, owner, arena, nullptr, liveRows);
    const auto gain = [&](G role) { return ImmutableWeightBinding(*owner->global(role).tensor); };
    const auto mix = prim("dspark.head.mix", liveRows, Ops::GroupedProjection{1, g.hc, g.hcWidth,
        DeepSeekV4NativeWeightBinding(*owner->global(G::HCHeadFn).tensor), trunk, mixes}, last);
    const auto normalized = prim("dspark.head.norm", liveRows, Ops::HCRead{.hc = g.hc, .hidden = hidden, .head = true,
        .normEps = m.normEps(), .hcEps = g.hcEps, .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations,
        .trunk = trunk, .mixes = mixes, .scale = gain(G::HCHeadScale), .base = gain(G::HCHeadBase), .gain = gain(G::OutputNorm),
        .mixed = mixed, .output = norm, .post = std::nullopt, .comb = std::nullopt}, mix);
    const auto terminalName = "dspark.head.row" + std::to_string(liveRows - 1) + ".publish";
    const auto edge = add(terminalName, std::make_unique<DSparkCPUFusedHeadMarkovStage>(
        owner, arena, control, policy, liveRows, static_cast<int>(supportStride),
        head, targetStore, w1, w2, draftStore), normalized);
    graph.setTerminalNode(edge);
    return graph;
}
} // namespace llaminar2::deepseek4
