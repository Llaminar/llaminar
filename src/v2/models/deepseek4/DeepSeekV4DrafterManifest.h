/**
 * @file DeepSeekV4DrafterManifest.h
 * @brief Checked roles, geometry and policy of one DeepSeek-V4 drafter directory.
 *
 * Two distinct methods exist. A DSpark directory (llama.cpp `dflash` layout)
 * holds a block drafter with a Markov head. A NextN directory (llama.cpp's
 * `deepseek4` MTP-only layout) holds one recurrent learned layer. Their layer
 * roles coincide because both use an uncompressed V4 block; their inputs, heads
 * and proposal rules do not, and neither is accepted in place of the other.
 *
 * The target owns the embedding and output projection of both. Equal names in
 * the two directories are not aliases: each role retains its own source.
 */
#pragma once

#include "DeepSeekV4DrafterContextLayout.h"
#include "kernels/common/ExpertSwiGLUActivationPolicy.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "loaders/ModelLoader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief Role ownership for payload reads from the explicit, separate sources. */
enum class DrafterFile : std::uint8_t { Absent, Target, Draft };

/** @brief Global draft projections and the two tied target tables; a method binds only its own roles. */
enum class DrafterGlobalWeight : std::size_t
{
    MainProjection, MainNorm,                           ///< DSpark: tapped target features to the draft width.
    JointProjection, EmbeddingNorm, HiddenNorm,         ///< NextN: [token embedding, target residual] to the draft residual.
    OutputNorm, HCHeadFn, HCHeadBase, HCHeadScale,      ///< Both: the drafter's own residual head.
    MarkovInput, MarkovOutput, Confidence,              ///< DSpark only.
    TargetEmbedding, TargetOutput, Count
};

/** @brief Source roles of one full, uncompressed V4 draft block. */
enum class DrafterStageWeight : std::size_t
{
    AttentionNorm, FFNNorm, HCAttnFn, HCAttnBase, HCAttnScale, HCFFNFn, HCFFNBase, HCFFNScale,
    AttentionSinks, QueryA, QueryANorm, QueryB, KV, KVNorm, AttentionOutputA, AttentionOutputB,
    Router, RouterBias, ExpertGate, ExpertDown, ExpertUp, SharedGate, SharedDown, SharedUp, Count
};

/** @brief Original tensor descriptor and the file whose directory established it. */
struct DrafterWeightSource
{
    DrafterFile file = DrafterFile::Absent;
    GGUFTensorInfo tensor;
};

/** @brief Validated draft geometry/policy shared by every stage and backend. */
struct DrafterBlockGeometry
{
    int vocab;
    int hc;
    int hcWidth;
    int hcMix;
    int sinkhornIterations;
    int heads;
    int queryWidth;
    int queryRank;
    int outputGroups;
    int outputRank;
    int outputWidth;
    int experts;
    int selectedExperts;
    int expertWidth;
    int sharedWidth;
    float hcEps;
    float routeScale;
};

/** @brief Operand clamps are independently authored for routed and shared experts. */
struct DrafterStagePolicy
{
    ExpertSwiGLUActivationPolicy routed;
    ExpertSwiGLUActivationPolicy shared;
};

/** @brief Largest number of recurrent NextN steps one transaction may propose. */
inline constexpr int kMaxNextNProposals = 15;

/** @brief Exact V4 drafter source contract; it does not select or advertise a serving mode. */
class DeepSeekV4DrafterManifest
{
public:
    /**
     * @brief Authenticate target compatibility and bind every draft tensor in native GGUF order.
     * @param target Explicit target GGUF directory; provides tied vocabulary tables.
     * @param draft Distinct drafter directory: `dflash` (DSpark) or MTP-only `deepseek4` (NextN).
     * @throws std::invalid_argument on unsupported policy, shape, codebook or artifact mismatch.
     */
    DeepSeekV4DrafterManifest(const GGUFModel &target, const GGUFModel &draft);

    /** @return The one proposal method this directory implements. */
    DrafterMethod method() const noexcept { return method_; }
    /** @return Whether this method binds a global role. */
    bool has(DrafterGlobalWeight role) const { return globals_.at(static_cast<std::size_t>(role)).file != DrafterFile::Absent; }
    /** @return One global binding, never resolved by searching the other file. @throws std::invalid_argument for a foreign role. */
    const DrafterWeightSource &global(DrafterGlobalWeight role) const;
    /** @return One stage binding; @throws std::out_of_range for an invalid stage or role. */
    const DrafterWeightSource &stage(std::size_t layer, DrafterStageWeight role) const;
    /** @return Number of draft stages in the authenticated file. */
    std::size_t stages() const noexcept { return stages_.size(); }
    /** @return Source block number of a stage: 0-based for DSpark, after the target layers for NextN. */
    int sourceLayer(std::size_t stage) const { return stages_.size() > stage ? first_block_ + static_cast<int>(stage)
        : throw std::out_of_range("DeepSeek-V4 drafter stage"); }
    /** @return Exact number of tensors the drafter owns and materializes. */
    std::size_t ownedTensors() const noexcept { return owned_tensors_; }
    /** @return Rows of one draft forward: the anchor/noise block of DSpark, one recurrent row of NextN. */
    int blockSize() const noexcept { return block_size_; }
    /** @return Largest number of proposals one transaction can obtain from this drafter. */
    int proposalLimit() const noexcept { return method_ == DrafterMethod::DSparkBlock ? block_size_ : kMaxNextNProposals; }
    /** @return Ordered zero-based target layer outputs supplying the captured features. */
    std::span<const int> targetLayers() const noexcept { return target_layers_; }
    /** @return DSpark input noise token, using the target tokenizer's token IDs; -1 for NextN. */
    int noiseToken() const noexcept { return noise_token_; }
    /** @return Rank derived from the exact Markov input/output shape; 0 for NextN. */
    int markovRank() const noexcept { return markov_rank_; }
    /** @return Width of one target HC mean and one main projection output. */
    int hidden() const noexcept { return hidden_; }
    /** @return Captured features per target row: concatenated HC means (DSpark) or the whole residual (NextN). */
    int captureWidth() const noexcept { return capture_width_; }
    /** @return Largest committed target extent supported by both files. */
    int contextLimit() const noexcept { return context_limit_; }
    /** @return Target rows whose captured features prefill must retain: the window, plus NextN's unpaired row. */
    int captureRows() const noexcept { return window_ + (method_ == DrafterMethod::LearnedNextN ? 1 : 0); }
    /** @return Number of past target positions retained per draft stage. */
    int window() const noexcept { return window_; }
    /** @return Shared key/value latent width and packed rotary layout. */
    PackedKVEntryFormat kvFormat() const noexcept { return kv_format_; }
    /** @return The same committed packed ring geometry for execution, archive capacity and restore. */
    [[nodiscard]] DeepSeekV4DrafterContextLayout contextLayout() const
    {
        // The NextN row of position p joins the residual at p with the token at
        // p + 1. At frontier n its ring therefore ends at n - 2, and the residual
        // of n - 1 waits beside the ring for the next token.
        const bool nextn = method_ == DrafterMethod::LearnedNextN;
        return {contextLimit(), window(), stages(), static_cast<std::size_t>(kvFormat().entryBytes()),
            nextn ? 1 : 0, nextn ? static_cast<std::size_t>(block_.hcWidth) * sizeof(float) : 0};
    }
    /** @return Absolute-position, uncompressed draft RoPE; no target-layer YaRN. */
    RopePolicy rope() const noexcept { return rope_; }
    /** @return Draft RMS normalization epsilon. */
    float normEps() const noexcept { return norm_eps_; }
    /** @return Sealed block shape and arithmetic policy, independent of the target geometry. */
    const DrafterBlockGeometry &block() const noexcept { return block_; }
    /** @return Validated routed/shared expert policy for one stage. */
    const DrafterStagePolicy &stagePolicy(std::size_t layer) const { return policies_.at(layer); }

private:
    using Stage = std::array<DrafterWeightSource, static_cast<std::size_t>(DrafterStageWeight::Count)>;
    /** @brief Bind the roles and proposal geometry only a DSpark block has. */
    void bindDSpark(const GGUFModel &target, const GGUFModel &draft, int targetLayers);
    /** @brief Bind the roles and input geometry only a learned NextN layer has. */
    void bindNextN(const GGUFModel &draft, int targetLayers);
    /** @brief Bind one draft-owned global role in its original file order. */
    void bindGlobal(const GGUFModel &draft, DrafterGlobalWeight role, const std::string &name,
        std::initializer_list<std::uint64_t> shape, std::initializer_list<GGUFTensorType> types);

    DrafterMethod method_;
    int first_block_ = 0;
    std::size_t owned_tensors_ = 0;
    std::array<DrafterWeightSource, static_cast<std::size_t>(DrafterGlobalWeight::Count)> globals_{};
    std::vector<Stage> stages_;
    std::vector<int> target_layers_;
    int block_size_ = 0, noise_token_ = -1, markov_rank_ = 0;
    int hidden_ = 0, capture_width_ = 0, context_limit_ = 0, window_ = 0;
    PackedKVEntryFormat kv_format_;
    RopePolicy rope_;
    float norm_eps_ = 0;
    DrafterBlockGeometry block_{};
    std::vector<DrafterStagePolicy> policies_;
};
} // namespace llaminar2::deepseek4
