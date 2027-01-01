/**
 * @file CUDADeepSeekV4DSparkMegakernel.h
 * @brief Host-facing ABI for the single-launch persistent cooperative CUDA DSpark drafter (Track 113).
 *
 * Fuses the entire single-GPU DSpark block draft pipeline — embedding ingress, all L=3 transformer
 * layers (Pre-HC, Q8_0 Q/KV, Block Attention, Q8_0 Out-A/B, Post-HC, BF16 Router, 8-row grouped
 * IMMA MXFP4 MoE, Q8_0 Shared FFN), terminal-layer exact dead-row trimming (M = sum depth[s]),
 * Exit HC/Norm, single-pass DraftHead (Q6_K or cold INT8 plane), and L2-resident INT8 Greedy
 * Markov + Confidence — into ONE single cooperative kernel launch with zero host synchronization,
 * zero hot-path allocations, 0-ULP M=1 == M=P batch invariance, and <= 48 KiB static SMEM.
 */
#pragma once

#include "CUDADeepSeekV4DraftHead.h"
#include "backends/DeviceId.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/common/NativeEmbeddingLayout.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "tensors/TensorType.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace llaminar2::serving_step { struct Window; }

namespace llaminar2::deepseek4::cuda
{
/** @brief Maximum transformer stages supported by the single-launch DSpark drafter. */
inline constexpr std::size_t kDSparkMegaMaxStages = 8u;
/** @brief Maximum concurrent serving requests drafted together by one launch. */
inline constexpr int kDSparkMegaMaxRequests = 8;
/** @brief Maximum block size (anchor + noise tokens per seat). */
inline constexpr int kDSparkMegaMaxBlockRows = 5;
/** @brief Maximum total physical rows per launch (8 seats x 5 block rows). */
inline constexpr int kDSparkMegaMaxTotalRows = kDSparkMegaMaxRequests * kDSparkMegaMaxBlockRows;

/** @brief Immutable per-layer device weight and ring descriptors bound at cold graph preparation. */
struct CUDADSparkMegaLayerBinding
{
    const float *hcAttnFn = nullptr;
    const float *hcAttnScale = nullptr;
    const float *hcAttnBase = nullptr;
    const float *attnNorm = nullptr;
    const float *queryANorm = nullptr;
    const float *kvNorm = nullptr;
    const float *attnSinks = nullptr;
    DeviceNativeQuantisedMatrixDesc queryA{};
    DeviceNativeQuantisedMatrixDesc kv{};
    DeviceNativeQuantisedMatrixDesc queryB{};
    const void *outA = nullptr; ///< Raw Q8_0 [outputGroups * outputRank, groupWidth] weight.
    DeviceNativeQuantisedMatrixDesc outB{};
    const float *hcFfnFn = nullptr;
    const float *hcFfnScale = nullptr;
    const float *hcFfnBase = nullptr;
    const float *ffnNorm = nullptr;
    const void *routerBf16 = nullptr; ///< BF16 [experts, hidden].
    const float *routerBias = nullptr;
    DeviceNativeQuantisedMatrixDesc sharedGate{};
    DeviceNativeQuantisedMatrixDesc sharedUp{};
    DeviceNativeQuantisedMatrixDesc sharedDown{};
    float sharedOperandLimit = 0.0f;
    const DeviceNativeQuantisedMatrixDesc *expertGate = nullptr; ///< Device array [experts].
    const DeviceNativeQuantisedMatrixDesc *expertUp = nullptr;   ///< Device array [experts].
    const DeviceNativeQuantisedMatrixDesc *expertDown = nullptr; ///< Device array [experts].
    float routedOperandLimit = 0.0f;
    const std::uint8_t *ring = nullptr; ///< Committed KV ring base for this layer.
};

/** @brief Complete cold-validated operands for one single-launch DSpark draft program. */
struct CUDADSparkMegaBinding
{
    // Fixed model/block geometry.
    int stages = 0;
    int blockRows = 0;
    int requests = 1;
    int proposals = 0; ///< Physical output stride per request (<= blockRows); serving dynamic depth <= proposals.
    int contextLimit = 0;
    int vocab = 0;
    int noiseToken = 0;
    int hidden = 0;
    int hc = 0;
    int hcMix = 0;
    int queryRank = 0;
    int heads = 0;
    int outputGroups = 0;
    int outputRank = 0;
    int sharedWidth = 0;
    int expertWidth = 0;
    int experts = 0;
    int topK = 0;
    int markovRank = 0;
    int window = 0;
    int supportStride = 0;
    int sinkhornIters = 20;
    float normEps = 0.0f;
    float hcEps = 0.0f;
    float routeScale = 1.0f;
    PackedKVEntryFormat kvFormat{};
    RopePolicy rope{};

    // Device-resident per-step serving/cache controls.
    const std::int32_t *committedFrontier = nullptr; ///< [requests] committed token counts.
    const std::int32_t *anchor = nullptr;            ///< [requests] anchor token IDs.
    const std::uint32_t *seat = nullptr;             ///< [requests] physical seat indices, or null for single-request cache.
    const serving_step::Window *servingWindow = nullptr; ///< Optional live serving window supplying per-seat dynamic depth.

    // Target embedding source (Q6_K, Q8_0, BF16, FP16, or FP32).
    const void *embeddingSource = nullptr;
    TensorType embeddingType = TensorType::FP32;
    NativeEmbeddingLayout embeddingLayout{};
    NativeEmbeddingIQTables embeddingTables{};

    // Per-layer descriptors (entries [0 .. stages-1] valid).
    CUDADSparkMegaLayerBinding layers[kDSparkMegaMaxStages]{};

    // Global exit, target vocabulary head, Markov, and confidence weights.
    const float *hcHeadFn = nullptr;
    const float *hcHeadScale = nullptr;
    const float *hcHeadBase = nullptr;
    const float *outputNorm = nullptr;
    bool headIsQ6K = false;
    DeviceNativeQuantisedMatrixDesc headQ6{}; ///< Valid when headIsQ6K == true (codebook 8).
    CUDADraftHeadPlane headPlane{};           ///< Valid when headIsQ6K == false (cold INT8 plane from BF16 head).
    const void *markovW1 = nullptr;
    TensorType markovW1Type = TensorType::BF16;
    CUDADraftHeadPlane markovW2Plane{};       ///< Cold L2-resident INT8 W2 plane (35.16 MB < 50 MB H100 L2).
    const void *confidenceWeight = nullptr;
    WeightFormat confidenceFormat = WeightFormat::BF16;

    // Persistent PMA arena activation roots.
    std::int32_t *positions = nullptr;
    std::int32_t *tokens = nullptr;
    float *embedding = nullptr;
    float *trunk = nullptr;
    float *hcMixOut = nullptr;
    float *hcPost = nullptr;
    float *hcComb = nullptr;
    float *normalized = nullptr;
    float *queryRankOut = nullptr;
    float *query = nullptr;
    float *kv = nullptr;
    float *attn = nullptr;
    float *outRank = nullptr;
    float *out = nullptr;
    float *routeIds = nullptr;
    float *routeWeights = nullptr;
    float *routed = nullptr;
    float *shared = nullptr;
    float *combined = nullptr;
    float *sharedGateOut = nullptr;
    float *sharedUpOut = nullptr;
    float *headMixOut = nullptr;
    float *headRaw = nullptr;
    float *logits = nullptr;
    float *markovW1Out = nullptr;
    float *markovBiasOut = nullptr;
    float *confInput = nullptr;
    float *confidence = nullptr;
    std::int32_t *support = nullptr;
    std::int32_t *proposal = nullptr;
    float *probability = nullptr;

    // Persistent serial DeviceWorkspaceManager scratch.
    std::span<std::int8_t> denseCodes;
    std::span<float> denseScales;
    std::span<std::int8_t> hiddenCodes;
    std::span<float> hiddenScales;
    std::span<float> routerLogits;
    std::span<int> expertCounts;
    std::span<int> expertOffsets;
    std::span<int> origToGrouped;
    std::span<int> groupedSlots;
    std::span<float> groupedWeights;
    std::span<std::int8_t> swigluCodes;
    std::span<float> swigluScales;
    std::span<float> downOut;
    std::span<std::uint32_t> liveTileIds;
    std::span<std::uint32_t> liveTileExtent;
    std::span<std::int32_t> partialIds;
    std::span<float> partialValues;
    std::span<std::byte> headActStorage;  ///< Only required when !headIsQ6K (ceil(maxRows/8) * 36864 B).
    std::span<std::byte> deviceLayerBank; ///< SerialGraphFamily device array holding prepared layer descriptors.
};

/** @brief Immutable single-launch cooperative CUDA DSpark draft program. */
class CUDADSparkMegakernelProgram final
{
public:
    /** @brief Required byte size for @ref CUDADSparkMegaBinding::deviceLayerBank for @p stages layers + device args. */
    [[nodiscard]] static std::size_t deviceLayerBankBytes(std::size_t stages) noexcept;

    /** @brief Required byte size for @ref CUDADSparkMegaBinding::headActStorage (when using INT8 head plane). */
    [[nodiscard]] static std::size_t headActStorageBytes(int maxRows) noexcept;

    /** @brief Required uint32 count for @ref CUDADSparkMegaBinding::liveTileIds (8-row LPT chunk plan). */
    [[nodiscard]] static std::size_t liveTileCapacity(int maxSlots, int experts) noexcept;

    /** @brief Whether this embedding source format is compiled into the zero-IQ single-launch megakernel. */
    [[nodiscard]] static bool supportsEmbeddingFormat(TensorType type) noexcept;

    /**
     * @brief Validate all formats/addresses, upload immutable device layer table on @p stream, and seal launch admission.
     * @details Cold preparation only — never called during graph capture or replay.
     */
    [[nodiscard]] static CUDADSparkMegakernelProgram prepare(DeviceId device, const CUDADSparkMegaBinding &binding,
        std::uint64_t workspaceGeneration, void *stream);

    /** @brief Record ONE single cooperative CUDA kernel launch on @p stream inside the retained graph. */
    void record(void *stream, std::uint64_t workspaceGeneration) const;

    /** @brief Stable identity of the prepared entry, grid, threads and workspace generation. */
    [[nodiscard]] std::uint64_t captureIdentity() const noexcept;

private:
    struct Impl;
    explicit CUDADSparkMegakernelProgram(std::shared_ptr<const Impl> impl);
    std::shared_ptr<const Impl> impl_;
};
} // namespace llaminar2::deepseek4::cuda
