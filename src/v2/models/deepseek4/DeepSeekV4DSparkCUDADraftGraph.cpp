/**
 * @file DeepSeekV4DSparkCUDADraftGraph.cpp
 * @brief Compose exact ingress, per-layer waves and the original vocabulary head,
 *        or the Track 113 single-launch persistent cooperative DSpark megakernel.
 *
 * Dependency edges serialize reuse of the attention and FFN roots. No stage
 * advances the committed frontier or observes the draft proposal on the host.
 */
#include "DeepSeekV4DSparkCUDADraftGraph.h"
#include "DeepSeekV4BufferId.h"
#include "DeepSeekV4DSparkCUDABlockAttention.h"
#include "DeepSeekV4DSparkCUDADraftIngress.h"
#include "DeepSeekV4DSparkCUDADraftLayer.h"
#include "DeepSeekV4DSparkCUDADraftPost.h"
#include "DeepSeekV4DSparkCUDAMarkovStage.h"
#include "DeepSeekV4DSparkCUDAQKVWave.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "backends/NativeContextPreparation.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/common/ServingStepRules.h"
#include "memory/BufferArena.h"
#include "transfer/TransferEngine.h"
#ifdef HAVE_CUDA
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceBufferLease.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include "kernels/common/PreparedEmbeddingWeights.h"
#include "kernels/cuda/deepseek4/CUDADSparkGreedyMarkov.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DSparkMegakernel.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DraftHead.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedResidentBK64.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/TensorKernels.h"
#endif
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using G = DrafterGlobalWeight;
using S = DrafterStageWeight;
using Ops = DeepSeekV4PrimitiveStage;

/** @brief Reject foreign operands before creating any retained stage. */
void verify(bool ok, const char *why)
{
    if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA draft graph: ") + why);
}

/** @brief Retain the exact fixed native vocabulary GEMM and its original packed handle. */
class DraftVocabularyStage final : public GEMMStage
{
public:
    /** @brief Pin the prepared sidecar and the target tensor owning the bound vocabulary reference. */
    DraftVocabularyStage(Params p, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        std::shared_ptr<TensorBase> originalHead)
        : GEMMStage(std::move(p)), owner_(std::move(owner)), head_(std::move(originalHead)) {}
    /** @return Scratch for the exact physical draft bound, regardless of parent phase hints. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        const auto &p = getParams();
        return GEMMStage::getWorkspaceRequirements(p.m, p.n, p.k);
    }
private:
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const std::shared_ptr<TensorBase> head_;
};

#ifdef HAVE_CUDA
constexpr std::array kMegaBuffers{
    deepseek4::DSPARK_POSITIONS, deepseek4::DSPARK_BLOCK_IDS, deepseek4::DSPARK_EMBEDDING, deepseek4::DSPARK_TRUNK,
    deepseek4::DSPARK_HC_MIX, deepseek4::DSPARK_HC_POST, deepseek4::DSPARK_HC_COMB, deepseek4::DSPARK_NORMALIZED,
    deepseek4::DSPARK_QUERY_RANK, deepseek4::DSPARK_QUERY, deepseek4::DSPARK_KV, deepseek4::DSPARK_ATTN,
    deepseek4::DSPARK_OUT_RANK, deepseek4::DSPARK_OUT, deepseek4::DSPARK_ROUTE_IDS, deepseek4::DSPARK_ROUTE_WEIGHTS,
    deepseek4::DSPARK_ROUTED, deepseek4::DSPARK_SHARED, deepseek4::DSPARK_COMBINED, deepseek4::DSPARK_SHARED_GATE,
    deepseek4::DSPARK_SHARED_UP, deepseek4::DSPARK_HEAD_MIX, deepseek4::DSPARK_HEAD_RAW, deepseek4::DSPARK_LOGITS,
    deepseek4::DSPARK_MARKOV_W1, deepseek4::DSPARK_MARKOV_BIAS, deepseek4::DSPARK_CONF_INPUT, deepseek4::DSPARK_CONFIDENCE,
    deepseek4::DSPARK_SUPPORT, deepseek4::DSPARK_PROPOSALS, deepseek4::DSPARK_PROBABILITY};

enum MegaBufIdx : std::size_t
{
    M_Positions, M_Tokens, M_Embedding, M_Trunk,
    M_HcMix, M_HcPost, M_HcComb, M_Normalized,
    M_QueryRank, M_Query, M_KV, M_Attn,
    M_OutRank, M_Out, M_RouteIds, M_RouteWeights,
    M_Routed, M_Shared, M_Combined, M_SharedGate,
    M_SharedUp, M_HeadMix, M_HeadRaw, M_Logits,
    M_MarkovW1, M_MarkovBias, M_ConfInput, M_Confidence,
    M_Support, M_Proposals, M_Probability
};

constexpr char kMegaLayersBuf[] = "dspark_mega_layers";
constexpr char kMegaLiveTilesBuf[] = "dspark_mega_live_tiles";
constexpr char kMegaHeadPlaneBuf[] = "dspark_mega_head_plane";
constexpr char kMegaHeadActBuf[] = "dspark_mega_head_act";
constexpr char kMegaBiasPlaneBuf[] = "dspark_shared_bias_eight_bit_columns";

/** @brief Whether this manifest and single-GPU weight set satisfy the Track 113 single-launch megakernel contract. */
bool canAdmitSingleKernelManifest(const DeepSeekV4DrafterManifest &m)
{
    const auto &g = m.block();
    if (m.method() == DrafterMethod::LearnedNextN ||
        m.stages() == 0u || m.stages() > cuda::kDSparkMegaMaxStages ||
        m.blockSize() <= 0 || m.blockSize() > cuda::kDSparkMegaMaxBlockRows ||
        m.hidden() != 4096 || g.hc != 4 || g.hcMix != 24 || g.queryRank != 1024 || g.heads != 64 ||
        m.kvFormat().headDim != 512 || m.kvFormat().ropeDim != 64 || m.rope().ropeDim != 64 || !m.kvFormat().valid() ||
        g.outputGroups != 8 || g.outputRank != 1024 || g.sharedWidth != 2048 || g.expertWidth != 2048 ||
        g.experts != 256 || g.selectedExperts != 6 || m.markovRank() != 256 || m.window() != 128 ||
        g.vocab < 32768 || (g.vocab % 64) != 0)
        return false;
    const auto embType = ggufToTensorType(m.global(G::TargetEmbedding).tensor.type);
    const auto headType = ggufToTensorType(m.global(G::TargetOutput).tensor.type);
    const auto headFnType = ggufToTensorType(m.global(G::HCHeadFn).tensor.type);
    const auto w1Type = ggufToTensorType(m.global(G::MarkovInput).tensor.type);
    const auto w2Type = ggufToTensorType(m.global(G::MarkovOutput).tensor.type);
    const auto confType = ggufToTensorType(m.global(G::Confidence).tensor.type);
    if (!cuda::CUDADSparkMegakernelProgram::supportsEmbeddingFormat(embType) ||
        (headType != TensorType::Q6_K && headType != TensorType::BF16) ||
        headFnType != TensorType::FP32 ||
        (w1Type != TensorType::BF16 && w1Type != TensorType::FP32) ||
        w2Type != TensorType::BF16 ||
        (confType != TensorType::BF16 && confType != TensorType::FP32))
        return false;
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
    {
        const auto t = [&](S role) { return ggufToTensorType(m.stage(layer, role).tensor.type); };
        if (t(S::HCAttnFn) != TensorType::FP32 || t(S::HCFFNFn) != TensorType::FP32 ||
            t(S::AttentionOutputA) != TensorType::Q8_0 || t(S::Router) != TensorType::BF16 ||
            t(S::QueryA) != TensorType::Q8_0 || t(S::KV) != TensorType::Q8_0 || t(S::QueryB) != TensorType::Q8_0 ||
            t(S::AttentionOutputB) != TensorType::Q8_0 || t(S::SharedGate) != TensorType::Q8_0 ||
            t(S::SharedUp) != TensorType::Q8_0 || t(S::SharedDown) != TensorType::Q8_0)
            return false;
    }
    return true;
}

/** @brief Target embedding ownership passed from DSparkCUDADraftGraph into DSparkMegaStage. */
struct MegaTargetEmbedding
{
    std::shared_ptr<TensorBase> tensor;
    std::shared_ptr<PreparedWeightStore> store;
    std::optional<PreparedWeightRef> ref;
};

/** @brief Target LM head ownership passed from DSparkCUDADraftGraph into DSparkMegaStage. */
struct MegaTargetHead
{
    std::shared_ptr<TensorBase> tensor;
    std::shared_ptr<PreparedWeightStore> store;
    PreparedWeightRef ref;
};

/** @brief Single-launch persistent cooperative CUDA stage for the entire DSpark drafter (Track 113). */
class DSparkMegaStage final : public IComputeStage, public IWorkspaceConsumer
{
public:
    DSparkMegaStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        MegaTargetEmbedding embedding, MegaTargetHead head,
        std::array<std::shared_ptr<TensorBase>, kMegaBuffers.size()> roots,
        int proposals, int supportStride, DSparkCUDADraftGraph::ServingDraftBinding serving)
        : IComputeStage(owner->device()), owner_(std::move(owner)), embedding_(std::move(embedding)),
          head_(std::move(head)), roots_(std::move(roots)), proposals_(proposals),
          supportStride_(supportStride), serving_(std::move(serving)),
          storage_(device(), sealedRoots()) {}

    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        return DSparkCUDADraftGraph::quoteMegaWorkspace(owner_->manifest(), serving_.requests);
    }
    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        verify(!program_ || workspace == workspace_, "cannot replace sealed mega workspace");
        verify(!workspace || workspace->device() == device(), "foreign mega workspace device");
        workspace_ = workspace;
    }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool isGraphCapturable() const override { return program_.has_value(); }
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    std::string name() const override { return "dspark_cuda_draft_megakernel"; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        verify(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u &&
            !isGraphCaptureActive() && (!stream_ || stream_ == stream), "mega capture lost its CUDA lane");
        if (program_) { validate(stream); return true; }
        verify(workspace_ && workspace_->isAllocated() && workspace_->id(), "missing serial mega workspace");
        storage_.seal();
        const auto &m = owner_->manifest();
        const auto &g = m.block();
        const std::size_t maxRows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(serving_.requests);
        const std::size_t maxSlots = maxRows * static_cast<std::size_t>(g.selectedExperts);
        const auto ptr = [&](MegaBufIdx i) { return roots_[i]->gpu_data_ptr(); };
        const auto fp = [&](MegaBufIdx i) { return static_cast<float *>(ptr(i)); };
        const auto ip = [&](MegaBufIdx i) { return static_cast<std::int32_t *>(ptr(i)); };

        cuda::CUDADSparkMegaBinding b{};
        b.stages = static_cast<int>(m.stages());
        b.blockRows = m.blockSize();
        b.requests = serving_.requests;
        b.proposals = proposals_;
        b.contextLimit = m.contextLimit();
        b.vocab = g.vocab;
        b.noiseToken = m.noiseToken();
        b.hidden = m.hidden();
        b.hc = g.hc;
        b.hcMix = g.hcMix;
        b.queryRank = g.queryRank;
        b.heads = g.heads;
        b.outputGroups = g.outputGroups;
        b.outputRank = g.outputRank;
        b.sharedWidth = g.sharedWidth;
        b.expertWidth = g.expertWidth;
        b.experts = g.experts;
        b.topK = g.selectedExperts;
        b.markovRank = m.markovRank();
        b.window = m.window();
        b.supportStride = supportStride_;
        b.sinkhornIters = g.sinkhornIterations;
        b.normEps = m.normEps();
        b.hcEps = g.hcEps;
        b.routeScale = g.routeScale;
        b.kvFormat = m.kvFormat();
        b.rope = m.rope();
        b.committedFrontier = serving_.frontier;
        b.anchor = serving_.anchor;
        b.seat = serving_.seat;
        b.servingWindow = serving_.window;

        // Target embedding (ownership + geometry validated identically to DSparkCUDADraftIngress).
        b.embeddingType = embedding_.tensor->native_type();
        if (embedding_.ref)
        {
            const auto *h = embedding_.store->embeddingHandle(*embedding_.ref);
            verify(h && h->tensor == embedding_.tensor.get() && h->device_id == device() && h->weights,
                "mega lost prepared target embedding handle");
            const auto &w = *h->weights;
            const auto vocab = static_cast<std::size_t>(g.vocab);
            verify(w.device_id == device() && w.device_data && w.vocab_offset == 0 && w.vocab_size == vocab &&
                w.total_vocab == vocab && w.d_model == m.hidden() &&
                w.layout == NativeEmbeddingLayout::forSource(b.embeddingType, vocab, m.hidden()),
                "mega target embedding handle does not match whole original vocabulary");
            b.embeddingSource = w.device_data;
            b.embeddingLayout = w.layout;
        }
        else
        {
            verify(embedding_.tensor->current_device() == device() && embedding_.tensor->gpu_data_ptr(),
                "mega floating target embedding is not resident on the CUDA participant");
            b.embeddingSource = embedding_.tensor->gpu_data_ptr();
        }

        // Per-layer weights, expert directories, and rings
        const auto inspectQ8 = [&](std::size_t layer, S role, int n, int k) -> DeviceNativeQuantisedMatrixDesc {
            DeviceNativeQuantisedMatrixDesc d{};
            verify(owner_->stageGemm(layer, role).inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid() &&
                d.n == n && d.k == k && d.codebook_id == 19u && d.arithmeticPolicyCodebookId() == 19u,
                "mega lost original Q8_0 stage matrix");
            return d;
        };
        for (std::size_t layer = 0; layer < m.stages(); ++layer)
        {
            const auto &policy = m.stagePolicy(layer);
            const auto rf = [&](S role) { return static_cast<const float *>(owner_->stage(layer, role).tensor->gpu_data_ptr()); };
            const std::string metaName = "dspark_post_expert_triplets_" + std::to_string(layer);
            const auto descSpan = bank<DeviceNativeQuantisedMatrixDesc>(metaName, 3u * static_cast<std::size_t>(g.experts));
            const auto descLease = leases_.back();
            const PersistentWorkspacePublicationKey key{
                .word0 = workspace_->id(), .word1 = reinterpret_cast<std::uintptr_t>(owner_.get()),
                .word2 = layer, .word3 = static_cast<std::uint64_t>(g.experts)};
            const auto pub = workspace_->getOrCreatePersistentPublication(metaName, key, 1, [&](std::size_t slot) -> std::shared_ptr<void> {
                verify(slot == 0u, "mega expert directory slot changed");
                const auto tables = owner_->inspectCUDAExpertDirectory(layer);
                std::vector<DeviceNativeQuantisedMatrixDesc> entries;
                entries.reserve(descSpan.size());
                for (const auto &tbl : tables) entries.insert(entries.end(), tbl.begin(), tbl.end());
                constexpr auto kMXFP4 = ::llaminar2::native_quantised_formats::MXFP4.codebook_id;
                bool allMX = !entries.empty();
                for (const auto &e : entries)
                    if (!e.valid() || e.codebook_id != kMXFP4 || e.arithmeticPolicyCodebookId() != kMXFP4) { allMX = false; break; }
                verify(allMX, "mega requires uniform MXFP4 routed experts");
                TransferEngine::instance().initializeWorkspaceMetadata(*descLease, std::as_bytes(std::span{entries}), stream);
                return std::make_shared<PublishedDSparkExpertDirectory>(PublishedDSparkExpertDirectory{descSpan.data(), allMX});
            });
            const auto dir = pub ? std::static_pointer_cast<const PublishedDSparkExpertDirectory>(pub.publication) : nullptr;
            verify(dir && dir->ptr == descSpan.data() && dir->uniformMXFP4, "mega foreign expert directory");

            b.layers[layer] = cuda::CUDADSparkMegaLayerBinding{
                .hcAttnFn = rf(S::HCAttnFn), .hcAttnScale = rf(S::HCAttnScale), .hcAttnBase = rf(S::HCAttnBase),
                .attnNorm = rf(S::AttentionNorm), .queryANorm = rf(S::QueryANorm), .kvNorm = rf(S::KVNorm),
                .attnSinks = rf(S::AttentionSinks),
                .queryA = inspectQ8(layer, S::QueryA, g.queryRank, m.hidden()),
                .kv = inspectQ8(layer, S::KV, m.kvFormat().headDim, m.hidden()),
                .queryB = inspectQ8(layer, S::QueryB, g.queryWidth, g.queryRank),
                .outA = owner_->stage(layer, S::AttentionOutputA).tensor->gpu_data_ptr(),
                .outB = inspectQ8(layer, S::AttentionOutputB, m.hidden(), g.outputWidth),
                .hcFfnFn = rf(S::HCFFNFn), .hcFfnScale = rf(S::HCFFNScale), .hcFfnBase = rf(S::HCFFNBase),
                .ffnNorm = rf(S::FFNNorm),
                .routerBf16 = owner_->stage(layer, S::Router).tensor->gpu_data_ptr(),
                .routerBias = rf(S::RouterBias),
                .sharedGate = inspectQ8(layer, S::SharedGate, g.sharedWidth, m.hidden()),
                .sharedUp = inspectQ8(layer, S::SharedUp, g.sharedWidth, m.hidden()),
                .sharedDown = inspectQ8(layer, S::SharedDown, m.hidden(), g.sharedWidth),
                .sharedOperandLimit = policy.shared.operandLimit(),
                .expertGate = descSpan.data(),
                .expertUp = descSpan.data() + g.experts,
                .expertDown = descSpan.data() + 2 * g.experts,
                .routedOperandLimit = policy.routed.operandLimit(),
                .ring = serving_.rings[layer]};
        }

        // Exit, Head, Markov, Confidence
        const auto gf = [&](G role) { return static_cast<const float *>(owner_->global(role).tensor->gpu_data_ptr()); };
        b.hcHeadFn = gf(G::HCHeadFn);
        b.hcHeadScale = gf(G::HCHeadScale);
        b.hcHeadBase = gf(G::HCHeadBase);
        b.outputNorm = gf(G::OutputNorm);
        auto *headGemm = head_.store->gemmKernel(head_.ref);
        verify(headGemm != nullptr, "mega lost prepared target LM head kernel");
        if (head_.tensor->native_type() == TensorType::Q6_K)
        {
            b.headIsQ6K = true;
            verify(headGemm->inspectPreparedNativeQuantisedMatrixDesc(b.headQ6) && b.headQ6.valid() &&
                b.headQ6.codebook_id == 8u && b.headQ6.n == g.vocab && b.headQ6.k == m.hidden(),
                "mega lost Q6_K target LM head descriptor");
        }
        else
        {
            b.headIsQ6K = false;
            ContiguousFloatingPointWeightDescriptor hd{};
            verify(headGemm->exportContiguousFloatingPointWeights(hd) && hd.valid() && hd.type == TensorType::BF16 &&
                hd.n == g.vocab && hd.k == m.hidden(), "mega lost BF16 target LM head");
            const auto headBytes = CUDADraftHeadPlane::bytes(g.vocab, m.hidden());
            const auto headSpan = bank<std::byte>(kMegaHeadPlaneBuf, headBytes);
            const PersistentWorkspacePublicationKey hKey{
                .word0 = workspace_->id(), .word1 = reinterpret_cast<std::uintptr_t>(hd.data),
                .word2 = static_cast<std::uint64_t>(g.vocab), .word3 = static_cast<std::uint64_t>(m.hidden())};
            const auto hPub = workspace_->getOrCreatePersistentPublication(kMegaHeadPlaneBuf, hKey, 1, [&](std::size_t slot) -> std::shared_ptr<void> {
                verify(slot == 0u, "mega head plane slot changed");
                const auto plane = CUDADraftHeadPlane::encode(static_cast<const std::uint16_t *>(hd.data), 0, g.vocab, m.hidden(), headSpan, stream);
                return std::make_shared<CUDADraftHeadPlane>(plane);
            });
            const auto plane = hPub ? std::static_pointer_cast<const CUDADraftHeadPlane>(hPub.publication) : nullptr;
            verify(plane && plane->codes == reinterpret_cast<const std::int8_t *>(headSpan.data()), "mega foreign head plane");
            b.headPlane = *plane;
            b.headActStorage = bank<std::byte>(kMegaHeadActBuf, cuda::CUDADSparkMegakernelProgram::headActStorageBytes(static_cast<int>(maxRows)));
        }

        const auto &w1 = *owner_->global(G::MarkovInput).tensor;
        const auto &conf = *owner_->global(G::Confidence).tensor;
        b.markovW1 = w1.gpu_data_ptr();
        b.markovW1Type = w1.native_type();
        b.confidenceWeight = conf.gpu_data_ptr();
        b.confidenceFormat = conf.native_type() == TensorType::BF16 ? WeightFormat::BF16 : WeightFormat::FP32;
        {
            ContiguousFloatingPointWeightDescriptor w2d{};
            verify(owner_->globalGemm(G::MarkovOutput).exportContiguousFloatingPointWeights(w2d) && w2d.valid() &&
                w2d.type == TensorType::BF16 && w2d.n == g.vocab && w2d.k == m.markovRank(), "mega lost BF16 W2");
            const auto w2Span = bank<std::byte>(kMegaBiasPlaneBuf, CUDADraftHeadPlane::bytes(g.vocab, m.markovRank()));
            const PersistentWorkspacePublicationKey w2Key{
                .word0 = workspace_->id(), .word1 = reinterpret_cast<std::uintptr_t>(w2d.data),
                .word2 = static_cast<std::uint64_t>(g.vocab), .word3 = static_cast<std::uint64_t>(m.markovRank())};
            const auto w2Pub = workspace_->getOrCreatePersistentPublication(kMegaBiasPlaneBuf, w2Key, 1, [&](std::size_t slot) -> std::shared_ptr<void> {
                verify(slot == 0u, "mega W2 plane slot changed");
                const auto plane = CUDADraftHeadPlane::encode(static_cast<const std::uint16_t *>(w2d.data), 0, g.vocab, m.markovRank(), w2Span, stream);
                return std::make_shared<CUDADraftHeadPlane>(plane);
            });
            const auto plane = w2Pub ? std::static_pointer_cast<const CUDADraftHeadPlane>(w2Pub.publication) : nullptr;
            verify(plane && plane->codes == reinterpret_cast<const std::int8_t *>(w2Span.data()), "mega foreign W2 plane");
            b.markovW2Plane = *plane;
        }

        // Activations
        b.positions = ip(M_Positions);
        b.tokens = ip(M_Tokens);
        b.embedding = fp(M_Embedding);
        b.trunk = fp(M_Trunk);
        b.hcMixOut = fp(M_HcMix);
        b.hcPost = fp(M_HcPost);
        b.hcComb = fp(M_HcComb);
        b.normalized = fp(M_Normalized);
        b.queryRankOut = fp(M_QueryRank);
        b.query = fp(M_Query);
        b.kv = fp(M_KV);
        b.attn = fp(M_Attn);
        b.outRank = fp(M_OutRank);
        b.out = fp(M_Out);
        b.routeIds = fp(M_RouteIds);
        b.routeWeights = fp(M_RouteWeights);
        b.routed = fp(M_Routed);
        b.shared = fp(M_Shared);
        b.combined = fp(M_Combined);
        b.sharedGateOut = fp(M_SharedGate);
        b.sharedUpOut = fp(M_SharedUp);
        b.headMixOut = fp(M_HeadMix);
        b.headRaw = fp(M_HeadRaw);
        b.logits = fp(M_Logits);
        b.markovW1Out = fp(M_MarkovW1);
        b.markovBiasOut = fp(M_MarkovBias);
        b.confInput = fp(M_ConfInput);
        b.confidence = fp(M_Confidence);
        b.support = ip(M_Support);
        b.proposal = serving_.proposals;
        b.probability = fp(M_Probability);

        // Serial workspace scratch
        const std::size_t denseCells = maxRows * static_cast<std::size_t>(g.outputWidth);
        const std::size_t hiddenCells = maxRows * static_cast<std::size_t>(m.hidden());
        const auto ints = bank<int>("dspark_post_expert_ints", 2u * static_cast<std::size_t>(g.experts) + 2u * maxSlots);
        const std::size_t liveCap = cuda::CUDADSparkMegakernelProgram::liveTileCapacity(static_cast<int>(maxSlots), g.experts);
        const auto liveTiles = bank<std::uint32_t>(kMegaLiveTilesBuf, liveCap + 1u);
        const std::size_t partials = dsparkMarkovPartials(g.vocab) * static_cast<std::size_t>(serving_.requests);
        b.denseCodes = bank<std::int8_t>(GemmWorkspaceBuffers::QUANT_A, denseCells);
        b.denseScales = bank<float>(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, denseCells / 32u);
        b.hiddenCodes = bank<std::int8_t>("dspark_post_hidden_codes", hiddenCells);
        b.hiddenScales = bank<float>("dspark_post_hidden_scales", hiddenCells / 32u);
        b.routerLogits = bank<float>("dspark_post_logits", maxRows * static_cast<std::size_t>(g.experts));
        b.expertCounts = ints.first(static_cast<std::size_t>(g.experts));
        b.expertOffsets = ints.subspan(static_cast<std::size_t>(g.experts), static_cast<std::size_t>(g.experts));
        b.origToGrouped = ints.subspan(2u * static_cast<std::size_t>(g.experts), maxSlots);
        b.groupedSlots = ints.last(maxSlots);
        b.groupedWeights = bank<float>("dspark_post_grouped_weights", maxSlots);
        b.swigluCodes = bank<std::int8_t>("dspark_post_swiglu_codes", maxSlots * static_cast<std::size_t>(g.expertWidth));
        b.swigluScales = bank<float>("dspark_post_swiglu_scales", maxSlots * static_cast<std::size_t>(g.expertWidth) / 32u);
        b.downOut = bank<float>("dspark_post_down", maxSlots * static_cast<std::size_t>(m.hidden()));
        b.liveTileIds = liveTiles.first(liveCap);
        b.liveTileExtent = liveTiles.last(1u);
        b.partialIds = bank<std::int32_t>("dspark_markov_partial_ids", partials);
        b.partialValues = bank<float>("dspark_markov_partial_values", partials);
        const std::string layerBankName = std::string(kMegaLayersBuf) + "_" + std::to_string(serving_.requests);
        b.deviceLayerBank = bank<std::byte>(layerBankName,
            cuda::CUDADSparkMegakernelProgram::deviceLayerBankBytes(m.stages()));

        // Guard dspark_mega_layers_<req> against silent MegaArgs overwrite across distinct retained graphs.
        std::uint64_t sigLo = 1469598103934665603ULL;
        std::uint64_t sigHi = 0x9e3779b97f4a7c15ULL;
        const auto mixKey = [&](std::uint64_t v) {
            sigLo = (sigLo ^ v) * 1099511628211ULL;
            sigHi ^= v + 0x9e3779b97f4a7c15ULL + (sigHi << 6u) + (sigHi >> 2u);
        };
        const auto mixPtr = [&](const void *p) { mixKey(reinterpret_cast<std::uintptr_t>(p)); };
        mixKey(static_cast<std::uint64_t>(serving_.requests));
        mixKey(static_cast<std::uint64_t>(proposals_));
        mixKey(static_cast<std::uint64_t>(supportStride_));
        mixKey(static_cast<std::uint64_t>(b.headIsQ6K ? 1u : 0u));
        mixPtr(serving_.frontier);
        mixPtr(serving_.anchor);
        mixPtr(serving_.seat);
        mixPtr(serving_.proposals);
        mixPtr(serving_.window);
        for (const auto *ring : serving_.rings) mixPtr(ring);
        for (const auto &r : roots_) mixPtr(r->gpu_data_ptr());
        mixPtr(b.embeddingSource);
        if (b.headIsQ6K) { mixPtr(b.headQ6.payload); mixPtr(b.headQ6.scales); mixPtr(b.headQ6.mins); }
        else { mixPtr(b.headPlane.codes); mixPtr(b.headPlane.scales); mixPtr(b.headActStorage.data()); }
        mixPtr(b.markovW1);
        mixPtr(b.markovW2Plane.codes);
        mixPtr(b.markovW2Plane.scales);
        mixPtr(b.confidenceWeight);
        for (const auto &l : leases_) mixPtr(l->data());

        generation_ = workspace_->id();
        struct PublishedMegaProgram
        {
            const void *bankPtr;
            std::uint64_t sigLo;
            std::uint64_t sigHi;
            cuda::CUDADSparkMegakernelProgram program;
        };
        const PersistentWorkspacePublicationKey progKey{
            .word0 = generation_,
            .word1 = reinterpret_cast<std::uintptr_t>(owner_.get()),
            .word2 = sigLo,
            .word3 = sigHi};
        const auto progPub = workspace_->getOrCreatePersistentPublication(layerBankName, progKey, 1,
            [&](std::size_t slot) -> std::shared_ptr<void> {
                verify(slot == 0u, "mega deviceLayerBank slot changed");
                auto prepared = cuda::CUDADSparkMegakernelProgram::prepare(device(), b, generation_, stream);
                return std::make_shared<PublishedMegaProgram>(
                    PublishedMegaProgram{b.deviceLayerBank.data(), sigLo, sigHi, std::move(prepared)});
            });
        const auto pubProg = progPub ? std::static_pointer_cast<const PublishedMegaProgram>(progPub.publication) : nullptr;
        verify(pubProg && pubProg->bankPtr == b.deviceLayerBank.data() &&
            pubProg->sigLo == sigLo && pubProg->sigHi == sigHi,
            "workspace already publishes a distinct retained DSpark megakernel binding for this request count");
        program_.emplace(pubProg->program);
        stream_ = stream;
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        verify(ctx && ctx->deviceId() == device() && program_ && isGraphCaptureActive(), "mega requires retained CUDA recording");
        const auto exec = gpuExecution();
        validate(exec.nativeStream());
        if (!embedding_.ref) exec.requirePreparedInput(embedding_.tensor.get());
        for (const auto role : {G::HCHeadFn, G::HCHeadScale, G::HCHeadBase, G::OutputNorm, G::MarkovInput, G::Confidence})
            exec.requirePreparedInput(owner_->global(role).tensor);
        for (std::size_t layer = 0; layer < owner_->manifest().stages(); ++layer)
            for (const auto role : {S::HCAttnFn, S::HCAttnScale, S::HCAttnBase, S::AttentionNorm, S::QueryANorm, S::KVNorm,
                     S::AttentionSinks, S::AttentionOutputA, S::HCFFNFn, S::HCFFNScale, S::HCFFNBase, S::FFNNorm, S::Router, S::RouterBias})
                exec.requirePreparedInput(owner_->stage(layer, role).tensor);
        for (const auto &r : roots_) exec.requirePreparedOutput(r.get());
        program_->record(stream_, generation_);
        for (const auto &r : roots_) exec.publish(r.get());
        return true;
    }

    StageBufferContract bufferContract() const override
    {
        auto out = StageBufferContract::build();
        for (std::size_t i = 0; i < kMegaBuffers.size(); ++i)
        {
            const bool isInt = (i == M_Positions || i == M_Tokens || i == M_Support || i == M_Proposals);
            out.addOutput(kMegaBuffers[i], isInt ? "INT32" : "FP32");
        }
        if (embedding_.ref) out.addPreparedWeight(embedding_.tensor.get(), embedding_.store.get(), *embedding_.ref);
        else out.addWeight(embedding_.tensor.get());
        out.addPreparedWeight(head_.tensor.get(), head_.store.get(), head_.ref);
        for (const auto role : {G::HCHeadFn, G::HCHeadScale, G::HCHeadBase, G::OutputNorm, G::MarkovInput, G::Confidence})
            out.addWeight(owner_->global(role).tensor);
        for (std::size_t layer = 0; layer < owner_->manifest().stages(); ++layer)
            for (const auto role : {S::HCAttnFn, S::HCAttnScale, S::HCAttnBase, S::AttentionNorm, S::QueryANorm, S::KVNorm,
                     S::AttentionSinks, S::AttentionOutputA, S::HCFFNFn, S::HCFFNScale, S::HCFFNBase, S::FFNNorm, S::Router, S::RouterBias})
                out.addWeight(owner_->stage(layer, role).tensor);
        return out;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        if (program_) validate(stream_);
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        mix(reinterpret_cast<std::uintptr_t>(owner_.get()));
        mix(static_cast<std::uint64_t>(serving_.requests));
        mix(static_cast<std::uint64_t>(proposals_));
        mix(static_cast<std::uint64_t>(supportStride_));
        mix(generation_);
        mix(reinterpret_cast<std::uintptr_t>(serving_.frontier));
        mix(reinterpret_cast<std::uintptr_t>(serving_.anchor));
        mix(reinterpret_cast<std::uintptr_t>(serving_.seat));
        mix(reinterpret_cast<std::uintptr_t>(serving_.proposals));
        mix(reinterpret_cast<std::uintptr_t>(serving_.window));
        for (const auto *ring : serving_.rings) mix(reinterpret_cast<std::uintptr_t>(ring));
        for (const auto *t : sealedRoots()) { mix(reinterpret_cast<std::uintptr_t>(t)); mix(reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr())); }
        for (const auto &l : leases_) mix(reinterpret_cast<std::uintptr_t>(l->data()));
        if (program_) mix(program_->captureIdentity());
        return h ? h : 1;
    }

protected:
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }

private:
    std::vector<TensorBase *> sealedRoots() const
    {
        std::vector<TensorBase *> out;
        out.reserve(roots_.size() + 64u);
        for (const auto &r : roots_) out.push_back(r.get());
        if (!embedding_.ref) out.push_back(embedding_.tensor.get());
        for (const auto role : {G::HCHeadFn, G::HCHeadScale, G::HCHeadBase, G::OutputNorm, G::MarkovInput, G::Confidence})
            out.push_back(owner_->global(role).tensor);
        for (std::size_t layer = 0; layer < owner_->manifest().stages(); ++layer)
            for (const auto role : {S::HCAttnFn, S::HCAttnScale, S::HCAttnBase, S::AttentionNorm, S::QueryANorm, S::KVNorm,
                     S::AttentionSinks, S::AttentionOutputA, S::HCFFNFn, S::HCFFNScale, S::HCFFNBase, S::FFNNorm, S::Router, S::RouterBias})
                out.push_back(owner_->stage(layer, role).tensor);
        return out;
    }
    void validate(void *stream) const
    {
        storage_.validate();
        verify(stream_ && stream == stream_ && workspace_ && workspace_->id() == generation_, "mega lost sealed stream or workspace");
    }
    template <class T> std::span<T> bank(const std::string &name, std::size_t count)
    {
        auto lease = workspace_->retainBuffer(name, 0, count * sizeof(T));
        auto *p = static_cast<T *>(lease->data());
        leases_.push_back(std::move(lease));
        return {p, count};
    }

    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const MegaTargetEmbedding embedding_;
    const MegaTargetHead head_;
    const std::array<std::shared_ptr<TensorBase>, kMegaBuffers.size()> roots_;
    const int proposals_;
    const int supportStride_;
    const DSparkCUDADraftGraph::ServingDraftBinding serving_;
    PreparedStorage storage_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::vector<std::shared_ptr<const WorkspaceBufferLease>> leases_;
    std::optional<cuda::CUDADSparkMegakernelProgram> program_;
    void *stream_ = nullptr;
    std::uint64_t generation_ = 0;
};
#endif
} // namespace

WorkspaceRequirements DSparkCUDADraftGraph::quoteMegaWorkspace(const DeepSeekV4DrafterManifest &m, int maxRequests)
{
#ifdef HAVE_CUDA
    WorkspaceRequirements out;
    if (!canAdmitSingleKernelManifest(m) || maxRequests <= 0) return out;
    const int megaMaxReq = std::min(maxRequests, cuda::kDSparkMegaMaxRequests);
    const auto &g = m.block();
    const std::size_t maxRows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(megaMaxReq);
    const std::size_t maxSlots = maxRows * static_cast<std::size_t>(g.selectedExperts);
    const std::size_t denseCells = maxRows * static_cast<std::size_t>(g.outputWidth);
    const std::size_t hiddenCells = maxRows * static_cast<std::size_t>(m.hidden());
    const std::size_t liveCap = cuda::CUDADSparkMegakernelProgram::liveTileCapacity(static_cast<int>(maxSlots), g.experts);
    const std::size_t partials = dsparkMarkovPartials(g.vocab) * static_cast<std::size_t>(megaMaxReq);
    auto &b = out.buffers;
    b.emplace_back(GemmWorkspaceBuffers::QUANT_A, denseCells);
    b.emplace_back(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, denseCells / 32u * sizeof(float));
    b.emplace_back("dspark_post_hidden_codes", hiddenCells);
    b.emplace_back("dspark_post_hidden_scales", hiddenCells / 32u * sizeof(float));
    b.emplace_back("dspark_post_logits", maxRows * static_cast<std::size_t>(g.experts) * sizeof(float));
    b.emplace_back("dspark_post_expert_ints", (2u * static_cast<std::size_t>(g.experts) + 2u * maxSlots) * sizeof(int));
    b.emplace_back("dspark_post_grouped_weights", maxSlots * sizeof(float));
    b.emplace_back("dspark_post_swiglu_codes", maxSlots * static_cast<std::size_t>(g.expertWidth));
    b.emplace_back("dspark_post_swiglu_scales", maxSlots * static_cast<std::size_t>(g.expertWidth) / 32u * sizeof(float));
    b.emplace_back("dspark_post_down", maxSlots * static_cast<std::size_t>(m.hidden()) * sizeof(float));
    b.emplace_back(kMegaLiveTilesBuf, (liveCap + 1u) * sizeof(std::uint32_t));
    b.emplace_back("dspark_markov_partial_values", partials * sizeof(float));
    b.emplace_back("dspark_markov_partial_ids", partials * sizeof(std::int32_t));
    const auto keep = [&](const std::string &name, std::size_t bytes) {
        b.emplace_back(name, bytes, 256u, true, WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
    };
    for (int req = 1; req <= megaMaxReq; ++req)
        keep(std::string(kMegaLayersBuf) + "_" + std::to_string(req),
            cuda::CUDADSparkMegakernelProgram::deviceLayerBankBytes(m.stages()));
    keep(kMegaBiasPlaneBuf, CUDADraftHeadPlane::bytes(g.vocab, m.markovRank()));
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
        keep("dspark_post_expert_triplets_" + std::to_string(layer),
            3u * static_cast<std::size_t>(g.experts) * sizeof(DeviceNativeQuantisedMatrixDesc));
    if (ggufToTensorType(m.global(G::TargetOutput).tensor.type) == TensorType::BF16)
    {
        keep(kMegaHeadPlaneBuf, CUDADraftHeadPlane::bytes(g.vocab, m.hidden()));
        b.emplace_back(kMegaHeadActBuf, cuda::CUDADSparkMegakernelProgram::headActStorageBytes(static_cast<int>(maxRows)));
    }
    return out;
#else
    (void)m; (void)maxRequests;
    return {};
#endif
}

std::vector<GraphArenaStorageEntry> DSparkCUDADraftGraph::declareActivations(
    const DeepSeekV4DrafterManifest &m, DeviceId device, int supportStride, int maxRequests, int vocabParticipants, int maxProposals)
{
    verify(device.is_valid() && device.is_cuda() && maxRequests > 0, "requires an admitted CUDA participant");
    std::vector<GraphArenaStorageEntry> entries;
    const auto include = [&](const auto &part) { entries.insert(entries.end(), part.begin(), part.end()); };
    include(DSparkCUDADraftIngress::declareOutputs(m, device, maxRequests));
    include(DSparkCUDAQKVWave::declareActivations(m, device, maxRequests));
    include(DSparkCUDABlockAttention::declareActivations(m, device, maxRequests, vocabParticipants));
    include(DSparkCUDADraftPost::declareActivations(m, device, maxRequests, vocabParticipants));
    include(DSparkCUDAMarkovStage::declareActivations(m, device, supportStride, maxRequests, vocabParticipants, maxProposals));
    return entries;
}

ComputeGraph DSparkCUDADraftGraph::buildGreedyGraph(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache *cache, const int proposals, DraftTensorParallel split,
    const DSparkCUDADraftGraph::ServingDraftBinding *serving)
{
    verify(owner && owner->device().is_cuda() && arena.isAllocated(), "missing materialized original CUDA pair");
    verify((cache != nullptr) != (serving != nullptr), "draft graph requires either IKVCache or ServingDraftBinding");
    const auto device = owner->device();
    const auto native = owner->target_->nativeContextPreparation();
    verify(native && arena.usesPhysicalMemoryAuthority(*native->memory()), "foreign PMA");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    if (serving)
        verify(serving->frontier && serving->anchor && serving->seat && serving->proposals && serving->rings.size() == m.stages(),
            "serving draft binding requires frontier, anchor, seat, proposals and one ring per stage");
    const int requests = serving ? serving->requests : 1;
    verify(requests > 0 && requests <= std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(m.blockSize()))),
        "invalid draft request count");
    const bool halves = owner->halves() && owner->halves()->hasDensePlanes();
    const bool splitExperts = owner->halves() && !owner->halves()->hasDensePlanes();
    const auto stride = arena.getCols(deepseek4::DSPARK_SUPPORT);
    verify(stride > 0 && stride <= static_cast<std::size_t>(g.vocab), "invalid support stride");
    const int vocabParticipants = (serving && halves) ? 2 : 1;
    for (const auto &[id, desc] : DSparkCUDADraftGraph::declareActivations(m, device, static_cast<int>(stride), requests, vocabParticipants, serving ? proposals : 0))
    {
        const auto t = arena.getSharedTensor(id);
        const bool shapeOk = serving
            ? (t && t->shape().size() == desc.shape.size() && t->shape()[0] >= desc.shape[0] && t->shape()[1] == desc.shape[1] && t->size_bytes() >= desc.sizeBytes())
            : (t && t->shape() == desc.shape && t->size_bytes() == desc.sizeBytes());
        verify(shapeOk &&
            t->native_type() == (desc.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32),
            "graph activation does not match the admitted declaration");
        TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), device);
    }
    auto &store = *owner->target_store_;
    target.validateForGraph();
    const auto &source = m.global(G::TargetOutput).tensor;
    const auto *head = target.optionalLayerForDevice(-1, source.name, device);
    // A tensor-parallel member lends its additional whole copy; the shape check below refuses a shard.
    verify((target.physicalMemoryOwner() == PhysicalMemoryOwner::PrimaryModelWeights ||
            target.physicalMemoryOwner() == PhysicalMemoryOwner::AdditionalModelWeights) &&
        target.strategy().model_id == store.modelId() && head && head->tensor && head->tensor_owner &&
        head->tensor == head->tensor_owner.get() && head->immutable && head->identity.model_id == store.modelId() &&
        head->identity.role == WeightRole::LMHead && head->tensor->shape() == source.dimensions &&
        head->tensor->native_type() == ggufToTensorType(source.type) && head->prepared &&
        head->prepared->binding_id == head->binding_id && head->prepared->device == device && store.gemmKernel(*head->prepared),
        "missing original prepared target vocabulary projection");

#ifdef HAVE_CUDA
    // Track 113: Single-launch persistent cooperative DSpark drafter for admitted single-GPU serving graphs.
    if (serving && !halves && !splitExperts && requests <= cuda::kDSparkMegaMaxRequests && canAdmitSingleKernelManifest(m))
    {
        const auto isAligned16 = [](const void *p) noexcept -> bool {
            return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
        };
        const auto &hwMap = ::llaminar2::cudaHardwareMetadata();
        bool megaAdmitted = device.ordinal >= 0 &&
            static_cast<std::size_t>(device.ordinal) < hwMap.size() &&
            hwMap.at(device.ordinal).sm_major >= 8 &&
            isAligned16(owner->global(G::HCHeadFn).tensor->gpu_data_ptr());

        const auto &embSource = m.global(G::TargetEmbedding).tensor;
        const auto *embBinding = target.optionalLayerForDevice(-1, embSource.name, device);
        megaAdmitted = megaAdmitted && embBinding && embBinding->tensor && embBinding->tensor_owner &&
            embBinding->tensor_owner.get() == embBinding->tensor && embBinding->immutable &&
            embBinding->identity.model_id == store.modelId() &&
            embBinding->identity.role == WeightRole::Embedding &&
            embBinding->tensor->shape() == embSource.dimensions &&
            embBinding->tensor->native_type() == ggufToTensorType(embSource.type);
        std::optional<PreparedWeightRef> embRef;
        if (megaAdmitted && embSource.isQuantized())
        {
            embRef = store.preparedRefForBinding(embBinding->binding_id, device, PreparedWeightKind::PreparedEmbedding);
            const auto *h = embRef ? store.embeddingHandle(*embRef) : nullptr;
            const auto vocab = static_cast<std::size_t>(g.vocab);
            megaAdmitted = h && h->tensor == embBinding->tensor && h->device_id == device && h->weights &&
                h->weights->device_id == device && h->weights->device_data &&
                h->weights->vocab_offset == 0u && h->weights->vocab_size == vocab &&
                h->weights->total_vocab == vocab && h->weights->d_model == m.hidden() &&
                h->weights->layout == NativeEmbeddingLayout::forSource(embBinding->tensor->native_type(), vocab, m.hidden());
        }
        else if (megaAdmitted)
        {
            megaAdmitted = embBinding->tensor->current_device() == device && embBinding->tensor->gpu_data_ptr() != nullptr;
        }
        if (megaAdmitted)
        {
            auto *k = store.gemmKernel(*head->prepared);
            if (head->tensor->native_type() == TensorType::Q6_K)
            {
                DeviceNativeQuantisedMatrixDesc hd{};
                megaAdmitted = k && k->inspectPreparedNativeQuantisedMatrixDesc(hd) && hd.valid() &&
                    hd.codebook_id == 8u && hd.n == g.vocab && hd.k == m.hidden() &&
                    (g.vocab % 256) == 0 && isAligned16(hd.payload);
                if (megaAdmitted)
                {
                    const auto d_meta = ::llaminar2::native_quantised_scale::metadataPlanes(hd);
                    megaAdmitted = d_meta.coded() && d_meta.secondary && d_meta.code_bit_shift == 0u &&
                        d_meta.superblock_phase == 0u && isAligned16(d_meta.primary) && isAligned16(d_meta.secondary);
                }
                if (megaAdmitted)
                {
                    try
                    {
                        const auto proj = ::llaminar2::cuda::prefill::prepareResidentBK64Projection(
                            device, hd, static_cast<float *>(arena.getTensor(deepseek4::DSPARK_LOGITS)->gpu_data_ptr()));
                        megaAdmitted = proj.orderedReducer != 0 && proj.serial.count > 0;
                    }
                    catch (...)
                    {
                        megaAdmitted = false;
                    }
                }
            }
            else
            {
                ContiguousFloatingPointWeightDescriptor hd{};
                megaAdmitted = k && k->exportContiguousFloatingPointWeights(hd) && hd.valid() &&
                    hd.type == TensorType::BF16 && hd.n == g.vocab && hd.k == m.hidden();
            }
        }
        if (megaAdmitted)
        {
            ContiguousFloatingPointWeightDescriptor w2d{};
            megaAdmitted = owner->globalGemm(G::MarkovOutput).exportContiguousFloatingPointWeights(w2d) &&
                w2d.valid() && w2d.type == TensorType::BF16 && w2d.n == g.vocab && w2d.k == m.markovRank();
        }
        if (megaAdmitted)
        {
            constexpr auto kMXFP4 = ::llaminar2::native_quantised_formats::MXFP4.codebook_id;
            const auto admitQ8 = [&](std::size_t layer, S role, float *dst, int n, int k) -> bool {
                DeviceNativeQuantisedMatrixDesc d{};
                if (!(owner->stageGemm(layer, role).inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid() &&
                    d.codebook_id == 19u && d.arithmeticPolicyCodebookId() == 19u &&
                    d.n == n && d.k == k && (n % 64) == 0 && d.scales != nullptr &&
                    isAligned16(d.payload) && isAligned16(d.scales)))
                    return false;
                try
                {
                    (void)::llaminar2::cuda::prefill::prepareResidentBK64Projection(device, d, dst);
                    return true;
                }
                catch (...)
                {
                    return false;
                }
            };
            auto *const qaDst = static_cast<float *>(arena.getTensor(deepseek4::DSPARK_QUERY_RANK)->gpu_data_ptr());
            auto *const kvDst = static_cast<float *>(arena.getTensor(deepseek4::DSPARK_KV)->gpu_data_ptr());
            auto *const qbDst = static_cast<float *>(arena.getTensor(deepseek4::DSPARK_QUERY)->gpu_data_ptr());
            auto *const obDst = static_cast<float *>(arena.getTensor(deepseek4::DSPARK_OUT)->gpu_data_ptr());
            auto *const sgDst = static_cast<float *>(arena.getTensor(deepseek4::DSPARK_SHARED_GATE)->gpu_data_ptr());
            auto *const suDst = static_cast<float *>(arena.getTensor(deepseek4::DSPARK_SHARED_UP)->gpu_data_ptr());
            auto *const sdDst = static_cast<float *>(arena.getTensor(deepseek4::DSPARK_SHARED)->gpu_data_ptr());
            for (std::size_t layer = 0; layer < m.stages() && megaAdmitted; ++layer)
            {
                megaAdmitted = isAligned16(owner->stage(layer, S::AttentionOutputA).tensor->gpu_data_ptr()) &&
                    isAligned16(owner->stage(layer, S::HCAttnFn).tensor->gpu_data_ptr()) &&
                    isAligned16(owner->stage(layer, S::HCFFNFn).tensor->gpu_data_ptr()) &&
                    isAligned16(owner->stage(layer, S::QueryANorm).tensor->gpu_data_ptr()) &&
                    isAligned16(owner->stage(layer, S::KVNorm).tensor->gpu_data_ptr()) &&
                    admitQ8(layer, S::QueryA, qaDst, g.queryRank, m.hidden()) &&
                    admitQ8(layer, S::KV, kvDst, m.kvFormat().headDim, m.hidden()) &&
                    admitQ8(layer, S::QueryB, qbDst, g.queryWidth, g.queryRank) &&
                    admitQ8(layer, S::AttentionOutputB, obDst, m.hidden(), g.outputWidth) &&
                    admitQ8(layer, S::SharedGate, sgDst, g.sharedWidth, m.hidden()) &&
                    admitQ8(layer, S::SharedUp, suDst, g.sharedWidth, m.hidden()) &&
                    admitQ8(layer, S::SharedDown, sdDst, m.hidden(), g.sharedWidth);
                if (!megaAdmitted) break;
                const auto tables = owner->inspectCUDAExpertDirectory(layer);
                for (const auto &tbl : tables)
                    for (const auto &e : tbl)
                        if (!e.valid() || e.codebook_id != kMXFP4 || e.arithmeticPolicyCodebookId() != kMXFP4)
                        { megaAdmitted = false; break; }
            }
        }
        if (megaAdmitted)
        {
            std::array<std::shared_ptr<TensorBase>, kMegaBuffers.size()> roots;
            for (std::size_t i = 0; i < kMegaBuffers.size(); ++i)
            {
                roots[i] = arena.getSharedTensor(kMegaBuffers[i]);
                verify(roots[i] && !roots[i]->is_view() && roots[i]->gpu_data_ptr(), "mega missing activation root");
            }
            if (!isAligned16(roots[M_Trunk]->gpu_data_ptr()) || !isAligned16(roots[M_Query]->gpu_data_ptr()) ||
                !isAligned16(roots[M_KV]->gpu_data_ptr()) || !isAligned16(roots[M_Attn]->gpu_data_ptr()))
                megaAdmitted = false;
            if (megaAdmitted)
            {
                ComputeGraph graph;
                graph.addNode("dspark.draft.mega",
                    std::make_unique<DSparkMegaStage>(owner,
                        MegaTargetEmbedding{embBinding->tensor_owner, owner->target_store_, embRef},
                        MegaTargetHead{head->tensor_owner, owner->target_store_, *head->prepared},
                        std::move(roots), proposals, static_cast<int>(stride), *serving),
                    device);
                graph.setTerminalNode("dspark.draft.mega");
                return graph;
            }
        }
    }
#endif

    ComputeGraph graph;
    std::string previous;
    const auto append = [&](const std::string &name, std::unique_ptr<IComputeStage> stage) {
        graph.addNode(name, std::move(stage), device);
        if (!previous.empty()) graph.addDependency(name, previous);
        previous = name;
    };
    if (serving)
        append("dspark.draft.ingress", DSparkCUDADraftIngress::makeServingStage(owner, target, arena, {serving->frontier, serving->anchor, requests}));
    else
        append("dspark.draft.ingress", DSparkCUDADraftIngress::makeStage(owner, target, arena, *cache));
    verify(!(halves || splitExperts) || split.communicator, "a split drafter needs the communicator of its participants");
    verify(requests == 1 || halves || !splitExperts, "batched serving drafting requires split FP8 halves or single-device drafter");
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
    {
        const auto prefix = "dspark.draft." + std::to_string(layer);
        std::optional<PreAttentionSeats> seats;
        if (serving) seats.emplace(PreAttentionSeats{.seat = serving->seat, .ring = serving->rings[layer]});
        if (halves)
        {
            if (requests > 1)
            {
                for (auto &[name, stage] : DSparkCUDADraftLayer::makeBatchedStages(owner, arena, layer, split, *seats, requests, prefix))
                    append(name, std::move(stage));
            }
            else
                append(prefix, DSparkCUDADraftLayer::makeStage(owner, arena, layer, InlineSum::between(*split.communicator, split.participant), seats));
            continue;
        }
        append(prefix + ".qkv", DSparkCUDAQKVWave::makeStage(owner, arena, layer, requests));
        append(prefix + ".attention", DSparkCUDABlockAttention::makeStage(owner, arena, layer, seats ? &*seats : nullptr, requests));
        append(prefix + ".post", DSparkCUDADraftPost::makeStage(owner, arena, layer,
            splitExperts ? std::optional<InlineSum>{InlineSum::between(*split.communicator, split.participant)} : std::nullopt, requests));
    }
    const auto f = [&](B id) { return FloatBinding(*arena.getSharedTensor(id), id); };
    const auto w = [&](G role) -> TensorBase & { return *owner->global(role).tensor; };
    const auto gain = [&](G role) { return ImmutableWeightBinding(w(role)); };
    const int rows = m.blockSize() * requests, hidden = m.hidden();
    const auto trunk = f(deepseek4::DSPARK_TRUNK);
    if (halves)
        for (auto &[name, stage] : DSparkCUDADraftLayer::makeCompletion(owner, arena, split, "dspark.draft", requests)) append(name, std::move(stage));
    const auto norm = f(deepseek4::DSPARK_NORMALIZED);
    if (!halves) // makeCompletion() has the head read of a split drafter.
    {
        // The head uses only HC logits. Give it the exact whole-width view of the
        // first M*HC cells, separate from the per-layer, wider mixer publication.
        const auto mixes = f(deepseek4::DSPARK_HEAD_MIX);
        append("dspark.head.mix", std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {rows, std::nullopt},
            .operation = Ops::GroupedProjection{1, g.hc, g.hcWidth, DeepSeekV4NativeWeightBinding(w(G::HCHeadFn)), trunk, mixes}}));
        append("dspark.head.norm", std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {rows, std::nullopt},
            .operation = Ops::HCRead{.hc = g.hc, .hidden = hidden, .head = true, .normEps = m.normEps(), .hcEps = g.hcEps,
                .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations, .trunk = trunk, .mixes = mixes,
                .scale = gain(G::HCHeadScale), .base = gain(G::HCHeadBase), .gain = gain(G::OutputNorm),
                .mixed = f(deepseek4::DSPARK_HEAD_RAW), .output = norm, .post = std::nullopt, .comb = std::nullopt}}));
    }
    std::optional<DSparkCUDAMarkovStage::ServingEndpoints> endpoints;
    if (serving) endpoints.emplace(DSparkCUDAMarkovStage::ServingEndpoints{serving->anchor, serving->proposals, requests});
    if (auto *const matrix = store.gemmKernel(*head->prepared); halves && DSparkCUDAMarkovStage::sharesVocabulary(*owner, *matrix))
    {
        append("dspark.head.markov", DSparkCUDAMarkovStage::makeSharedGreedy(owner, arena, proposals, *matrix, InlineSum::between(*split.communicator, split.participant), endpoints));
        graph.setTerminalNode(previous);
        return graph;
    }
    append("dspark.head.target_lm", std::make_unique<DraftVocabularyStage>(GEMMStage::Params{
        .device_id = device, .A = norm.tensor, .B = head->tensor, .C = f(deepseek4::DSPARK_LOGITS).tensor,
        .m = requests > 1 ? rows : proposals, .n = g.vocab, .k = hidden, .a_buffer_id = deepseek4::DSPARK_NORMALIZED, .c_buffer_id = deepseek4::DSPARK_LOGITS,
        .prefill_projection_arithmetic = PrefillProjectionArithmetic::MInvariantDecodeOperands,
        .prepared_ref = head->prepared, .prepared_store = &store}, owner, head->tensor_owner));
    append("dspark.head.markov", DSparkCUDAMarkovStage::makeGreedy(owner, arena, proposals, endpoints));
    graph.setTerminalNode(previous);
    return graph;
}

ComputeGraph DSparkCUDADraftGraph::buildGreedy(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache &cache, const int proposals, DraftTensorParallel split)
{
    return buildGreedyGraph(std::move(owner), target, arena, &cache, proposals, split, nullptr);
}

ComputeGraph DSparkCUDADraftGraph::buildServingGreedy(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const int proposals, DraftTensorParallel split, const ServingDraftBinding &serving)
{
    return buildGreedyGraph(std::move(owner), target, arena, nullptr, proposals, split, &serving);
}
} // namespace llaminar2::deepseek4
