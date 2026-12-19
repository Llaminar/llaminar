/**
 * @file DeepSeekV4DSparkManifest.h
 * @brief Admission and source ownership for a separate Vision-Exp DFLASH draft GGUF.
 *
 * The target owns tied embeddings and logits. Equal names in the two files
 * are not aliases: each draft block and DSpark head role retains its own source.
 */
#pragma once

#include "DeepSeekV4DSparkContextLayout.h"
#include "kernels/common/ExpertSwiGLUActivationPolicy.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "loaders/ModelLoader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief Role ownership for payload reads from the explicit, separate sources. */
enum class DSparkFile : std::uint8_t { Target, Draft };

/** @brief Global draft projections and the two tied target tables. */
enum class DSparkGlobalWeight : std::size_t
{
    MainProjection, MainNorm, OutputNorm, HCHeadFn, HCHeadBase, HCHeadScale,
    MarkovInput, MarkovOutput, Confidence, TargetEmbedding, TargetOutput, Count
};

/** @brief Source roles of one full, uncompressed V4 draft block. */
enum class DSparkStageWeight : std::size_t
{
    AttentionNorm, FFNNorm, HCAttnFn, HCAttnBase, HCAttnScale, HCFFNFn, HCFFNBase, HCFFNScale,
    AttentionSinks, QueryA, QueryANorm, QueryB, KV, KVNorm, AttentionOutputA, AttentionOutputB,
    Router, RouterBias, ExpertGate, ExpertDown, ExpertUp, SharedGate, SharedDown, SharedUp, Count
};

/** @brief Original tensor descriptor and the file whose directory established it. */
struct DSparkWeightSource
{
    DSparkFile file;
    GGUFTensorInfo tensor;
};

/** @brief Validated draft geometry/policy shared by every stage and backend. */
struct DSparkBlockGeometry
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
struct DSparkStagePolicy
{
    ExpertSwiGLUActivationPolicy routed;
    ExpertSwiGLUActivationPolicy shared;
};

/** @brief Exact V4 DSpark source contract; it does not select or advertise a serving mode. */
class DeepSeekV4DSparkManifest
{
public:
    /**
     * @brief Authenticate target compatibility and bind every draft tensor in native GGUF order.
     * @param target Explicit target GGUF directory; provides tied vocabulary tables.
     * @param draft Distinct DeepSeek-V4 DFLASH GGUF directory.
     * @throws std::invalid_argument on unsupported policy, shape, codebook or artifact mismatch.
     */
    DeepSeekV4DSparkManifest(const GGUFModel &target, const GGUFModel &draft);

    /** @return One global binding, never resolved by searching the other file. */
    const DSparkWeightSource &global(DSparkGlobalWeight role) const;
    /** @return One stage binding; @throws std::out_of_range for an invalid stage or role. */
    const DSparkWeightSource &stage(std::size_t layer, DSparkStageWeight role) const;
    /** @return Number of draft stages in the authenticated file. */
    std::size_t stages() const noexcept { return stages_.size(); }
    /** @return Width of the anchor/noise block, not its verified prefix. */
    int blockSize() const noexcept { return block_size_; }
    /** @return Ordered zero-based target layer outputs supplying HC means. */
    std::span<const int> targetLayers() const noexcept { return target_layers_; }
    /** @return Draft input noise token, using the target tokenizer's token IDs. */
    int noiseToken() const noexcept { return noise_token_; }
    /** @return Rank derived from the exact Markov input/output shape. */
    int markovRank() const noexcept { return markov_rank_; }
    /** @return Width of one target HC mean and one main projection output. */
    int hidden() const noexcept { return hidden_; }
    /** @return Concatenated width of all captured target HC means. */
    int captureWidth() const noexcept { return capture_width_; }
    /** @return Largest committed target extent supported by both files. */
    int contextLimit() const noexcept { return context_limit_; }
    /** @return Number of past target positions retained per draft stage. */
    int window() const noexcept { return window_; }
    /** @return Shared key/value latent width and packed rotary layout. */
    PackedKVEntryFormat kvFormat() const noexcept { return kv_format_; }
    /** @return The same committed packed ring geometry for execution, archive capacity and restore. */
    [[nodiscard]] DeepSeekV4DSparkContextLayout contextLayout() const
    { return {contextLimit(), window(), stages(), static_cast<std::size_t>(kvFormat().entryBytes())}; }
    /** @return Absolute-position, uncompressed draft RoPE; no target-layer YaRN. */
    RopePolicy rope() const noexcept { return rope_; }
    /** @return Draft RMS normalization epsilon. */
    float normEps() const noexcept { return norm_eps_; }
    /** @return Sealed block shape and arithmetic policy, independent of the target geometry. */
    const DSparkBlockGeometry &block() const noexcept { return block_; }
    /** @return Validated routed/shared expert policy for one stage. */
    const DSparkStagePolicy &stagePolicy(std::size_t layer) const { return policies_.at(layer); }

private:
    using Stage = std::array<DSparkWeightSource, static_cast<std::size_t>(DSparkStageWeight::Count)>;
    std::array<DSparkWeightSource, static_cast<std::size_t>(DSparkGlobalWeight::Count)> globals_{};
    std::vector<Stage> stages_;
    std::vector<int> target_layers_;
    int block_size_ = 0, noise_token_ = 0, markov_rank_ = 0;
    int hidden_ = 0, capture_width_ = 0, context_limit_ = 0, window_ = 0;
    PackedKVEntryFormat kv_format_;
    RopePolicy rope_;
    float norm_eps_ = 0;
    DSparkBlockGeometry block_{};
    std::vector<DSparkStagePolicy> policies_;
};
} // namespace llaminar2::deepseek4
