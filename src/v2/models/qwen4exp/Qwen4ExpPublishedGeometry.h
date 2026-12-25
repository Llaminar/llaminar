/**
 * @file Qwen4ExpPublishedGeometry.h
 * @brief Published checkpoint dimensions authenticated by source and wire parsers.
 *
 * These constants validate explicitly present metadata; they never synthesize
 * absent fields. Keeping them together prevents transport from admitting a
 * coherent foreign geometry that the exact GGUF parser would reject.
 */
#pragma once
#include <array>
#include <cstdint>

namespace llaminar2::qwen4exp::published
{
inline constexpr std::uint32_t ComputeWidth = 2560, MainLayers = 48, AttentionInterval = 4;
inline constexpr std::uint32_t Branches = 4, GateRank = 320;
inline constexpr std::uint32_t QueryHeads = 24, KVHeads = 2, HeadDimension = 256;
inline constexpr std::uint32_t IndexerQueryHeads = 4, IndexerKeyHeads = 1, IndexerDimension = 128;
inline constexpr std::uint32_t CompressionRatio = 4, SelectedTokenBudget = 2048;
inline constexpr std::uint32_t PLELayer = 1, NgramOrder = 3, HeadsPerOrder = 8, RowElements = 160;
inline constexpr std::uint32_t PLEKernel = 4;

/** @brief Complete authenticated geometry for one published qwen4exp checkpoint family member. */
struct PublishedModelGeometry
{
    std::uint32_t compute_width;
    std::uint32_t main_layers;
    std::uint32_t attention_interval;
    std::uint32_t branches;
    std::uint32_t gate_rank;
    std::uint32_t context_length;
    std::uint32_t ssm_key_heads;
    std::uint32_t ssm_value_heads;
    std::uint32_t ssm_head_dim;
    std::uint32_t ssm_value_width;
    std::uint32_t ssm_conv_kernel;
    std::uint32_t query_heads;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
    std::uint32_t rotary_dim;
    std::uint32_t indexer_query_heads;
    std::uint32_t indexer_key_heads;
    std::uint32_t indexer_dim;
    std::uint32_t compression_ratio;
    std::uint32_t selected_token_budget;
    std::uint32_t expert_count;
    std::uint32_t expert_used_count;
    std::uint32_t expert_intermediate;
    std::uint32_t expert_shared_intermediate;
    std::uint32_t ple_layer;
    std::uint32_t ngram_order;
    std::uint32_t heads_per_order;
    std::uint32_t ple_row_elements;
    std::uint32_t ple_kernel;
    std::uint32_t vocab_size;
};

/** @brief Published Qwen3.8-Flash-Next checkpoint geometry (H=2560, 48+1, 512x640, PLE=160). */
inline constexpr PublishedModelGeometry kFlashNext{
    .compute_width = 2560, .main_layers = 48, .attention_interval = 4,
    .branches = 4, .gate_rank = 320, .context_length = 262144,
    .ssm_key_heads = 16, .ssm_value_heads = 48, .ssm_head_dim = 128,
    .ssm_value_width = 6144, .ssm_conv_kernel = 4,
    .query_heads = 24, .kv_heads = 2, .head_dim = 256, .rotary_dim = 64,
    .indexer_query_heads = 4, .indexer_key_heads = 1, .indexer_dim = 128,
    .compression_ratio = 4, .selected_token_budget = 2048,
    .expert_count = 512, .expert_used_count = 10,
    .expert_intermediate = 640, .expert_shared_intermediate = 640,
    .ple_layer = 1, .ngram_order = 3, .heads_per_order = 8,
    .ple_row_elements = 160, .ple_kernel = 4, .vocab_size = 248320};

/** @brief Published Qwen4-35B-A3B checkpoint geometry (H=2048, 40+1, 256x512, PLE=128). */
inline constexpr PublishedModelGeometry kQwen4_35B_A3B{
    .compute_width = 2048, .main_layers = 40, .attention_interval = 4,
    .branches = 4, .gate_rank = 256, .context_length = 1048576,
    .ssm_key_heads = 16, .ssm_value_heads = 32, .ssm_head_dim = 128,
    .ssm_value_width = 4096, .ssm_conv_kernel = 4,
    .query_heads = 16, .kv_heads = 2, .head_dim = 256, .rotary_dim = 64,
    .indexer_query_heads = 4, .indexer_key_heads = 1, .indexer_dim = 128,
    .compression_ratio = 4, .selected_token_budget = 2048,
    .expert_count = 256, .expert_used_count = 8,
    .expert_intermediate = 512, .expert_shared_intermediate = 512,
    .ple_layer = 1, .ngram_order = 3, .heads_per_order = 8,
    .ple_row_elements = 128, .ple_kernel = 4, .vocab_size = 248320};

inline constexpr std::array<PublishedModelGeometry, 2> kPublishedProfiles{
    kFlashNext, kQwen4_35B_A3B};

/** @brief Resolve the exact published qwen4exp profile by compute width, or nullptr if foreign. */
[[nodiscard]] inline constexpr const PublishedModelGeometry *findByComputeWidth(std::uint32_t compute_width) noexcept
{
    for (const auto &profile : kPublishedProfiles)
        if (profile.compute_width == compute_width)
            return &profile;
    return nullptr;
}
} // namespace llaminar2::qwen4exp::published
