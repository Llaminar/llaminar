/**
 * @file GPUServingPages.cpp
 * @brief Sections and kernel geometry of a page.
 */
#include "execution/serving/GPUServingPages.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace llaminar2
{
namespace
{
using paged_attention::Codec;
constexpr std::uint64_t kSectionAlignment = 256;

constexpr bool validGPUPageTokens(int page_tokens) noexcept
{
    return page_tokens >= 16 && (page_tokens & (page_tokens - 1)) == 0;
}

Codec codecOf(const KVNativeStorageLayout &layout)
{
    const bool anchored = layout.basis_scope == KVKeyBasisScope::RequestFirstSerialKey;
    switch (layout.format)
    {
    case KVStorageFormat::FP32: return Codec::FP32;
    case KVStorageFormat::FP16: return Codec::FP16;
    case KVStorageFormat::BF16: return Codec::BF16;
    case KVStorageFormat::Q8_1: return anchored ? Codec::AnchoredQ8_1 : Codec::Q8_1;
    case KVStorageFormat::TQ4: return Codec::AnchoredTQ4;
    case KVStorageFormat::TQ8: return Codec::AnchoredTQ8;
    case KVStorageFormat::Q16_1: break;
    }
    throw std::invalid_argument(std::string("pages on a GPU have no ") + KVStorageFormatName(layout.format) + " codec");
}
} // namespace

GPUServingPages GPUServingPages::of(const GPUServingAttention &a, int page_tokens, DeviceId device)
{
    if (!device.is_gpu()) throw std::invalid_argument("these pages belong to a GPU");
    if (a.layers <= 0 || a.predictor_layers < 0 || a.predictor_layers >= a.layers || a.kv_heads <= 0 || a.head_dim <= 0 || a.query_heads <= 0 || a.query_heads % a.kv_heads)
        throw std::invalid_argument("pages need attention layers whose KV heads each serve the same number of query heads");
    if (!validGPUPageTokens(page_tokens))
        throw std::invalid_argument("the page size on a GPU must be a power of two and at least 16 tokens, it is " + std::to_string(page_tokens));
    if (a.sparse_index)
    {
        const auto &idx = *a.sparse_index;
        if (!idx.row_bytes || idx.row_tokens <= 0 || idx.lead_bytes != 0 || page_tokens % idx.row_tokens)
            throw std::invalid_argument("sparse index section does not align cleanly with GPU page_tokens=" + std::to_string(page_tokens));
    }
    const auto storage = KVNativeStorageLayout::resolve(a.family, a.kv_heads, a.head_dim, a.format, device);
    const auto page = storage.page();
    const Codec codec = codecOf(storage);
    // Blocks of a linear q8_1 row run over all heads, so a head must end with a block to be found alone.
    if (page.key_bytes % a.kv_heads || page.value_bytes % a.kv_heads || (codec == Codec::Q8_1 && a.head_dim % 32))
        throw std::invalid_argument("a KV head of " + std::to_string(a.head_dim) + " values does not end with a block of this codec");

    const int main_layers = a.layers - a.predictor_layers;
    GPUServingPages result;
    for (int i = 0; i < a.layers; ++i)
    {
        const std::uint64_t offset = result.frame_bytes;
        result.sections.push_back({offset, static_cast<std::uint32_t>(page.basis_bytes), static_cast<std::uint32_t>(page.rowBytes()), 1u});
        paged_attention::Layer layer{};
        layer.codec = codec;
        layer.section.rows_offset = offset + page.basis_bytes;
        layer.section.basis_bytes = static_cast<std::uint32_t>(page.basis_bytes);
        layer.section.row_bytes = static_cast<std::uint32_t>(page.rowBytes());
        layer.section.value_offset = static_cast<std::uint32_t>(page.key_bytes);
        layer.section.key_head_bytes = static_cast<std::uint32_t>(page.key_bytes / a.kv_heads);
        layer.section.value_head_bytes = static_cast<std::uint32_t>(page.value_bytes / a.kv_heads);
        layer.section.page_rows = static_cast<std::uint32_t>(page_tokens);
        layer.heads = {a.query_heads, a.kv_heads, a.head_dim, a.query_heads / a.kv_heads};
        layer.scale = 1.0f / std::sqrt(static_cast<float>(a.head_dim));
        const std::uint64_t bytes = page.section().bytes(page_tokens);
        result.frame_bytes += (bytes + kSectionAlignment - 1) / kSectionAlignment * kSectionAlignment;
        if (a.sparse_index && i < main_layers)
        {
            const auto &idx = *a.sparse_index;
            const std::uint64_t idx_offset = result.frame_bytes;
            result.sections.push_back({idx_offset, static_cast<std::uint32_t>(idx.lead_bytes), static_cast<std::uint32_t>(idx.row_bytes), static_cast<std::uint32_t>(idx.row_tokens)});
            layer.section.index_offset = idx_offset;
            layer.section.index_row_bytes = static_cast<std::uint32_t>(idx.row_bytes);
            layer.section.index_row_tokens = static_cast<std::uint32_t>(idx.row_tokens);
            const std::uint64_t idx_bytes = idx.bytes(page_tokens);
            result.frame_bytes += (idx_bytes + kSectionAlignment - 1) / kSectionAlignment * kSectionAlignment;
        }
        result.layers.push_back(layer);
    }
    return result;
}

GPUServingPages GPUServingPages::of(const ModelServingState &state, int page_tokens, DeviceId device)
{
    if (!device.is_gpu()) throw std::invalid_argument("these pages belong to a GPU");
    if (state.sections.empty()) throw std::invalid_argument("the model declares no rows for pages");
    if (!validGPUPageTokens(page_tokens))
        throw std::invalid_argument("the page size on a GPU must be a power of two and at least 16 tokens, it is " + std::to_string(page_tokens));
    GPUServingPages result;
    const auto add = [&](const KVPageSection &section) {
        if (!section.row_bytes || section.row_tokens <= 0 || page_tokens % section.row_tokens)
            throw std::invalid_argument("a page of " + std::to_string(page_tokens) + " tokens cuts a row that stands for " + std::to_string(section.row_tokens));
        result.sections.push_back({result.frame_bytes, static_cast<std::uint32_t>(section.lead_bytes), static_cast<std::uint32_t>(section.row_bytes), static_cast<std::uint32_t>(section.row_tokens)});
        result.frame_bytes += (section.bytes(page_tokens) + kSectionAlignment - 1) / kSectionAlignment * kSectionAlignment;
    };
    for (const auto &section : state.sections) add(section);
    for (const auto &section : state.predictor) add(section);
    return result;
}
} // namespace llaminar2
