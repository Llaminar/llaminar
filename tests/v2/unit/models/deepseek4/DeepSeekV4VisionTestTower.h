/**
 * @file DeepSeekV4VisionTestTower.h
 * @brief Shared synthetic DeepSeek-V4 vision tower fixture (unit and CUDA tests).
 *
 * scripts/deepseek4/make_vision_encoder_golden.py builds the same small tower
 * (ViT width 16, 2 heads, 2 blocks, text width 32) from the integer hash below
 * and records python/reference/deepseek4_vision.py outputs; the tests build
 * identical tensors from the embedded golden JSON. writeMmproj() serializes a
 * tower as a minimal llama.cpp deepseek4v GGUF.
 */
#pragma once

#include "models/deepseek4/DeepSeekV4VisionEncoder.h"

#include "DeepSeekV4VisionEncoderGolden.generated.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace llaminar2::test::dsv4
{
using deepseek4::VisionHostTensor;

/** @brief Deterministic hash values in [-scale, scale] (shared with the golden generator). */
inline std::vector<float> synth(std::int64_t seed, std::size_t n, float scale)
{
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::int64_t v = (static_cast<std::int64_t>(i) * 2654435761LL + seed * 97 + 12345) % 2001;
        float x = static_cast<float>(v - 1000);
        x = x / 1000.0f;
        out[i] = x * scale;
    }
    return out;
}

/** @brief Round to the nearest BF16 value (ties to even). */
inline float bf16(float v)
{
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&v, &b, 4);
    return v;
}

/** @brief Golden tower tensors (seeds are the sorted-name ordinals). */
inline std::map<std::string, VisionHostTensor> tensors(const nlohmann::json &golden)
{
    // Same scales as the generator; seeds are the sorted-name ordinals.
    std::map<std::string, float> scales;
    for (const auto &[name, _] : golden["tensors"].items())
    {
        float s = 0.2f;
        if (name == "v.patch_embd.weight") s = 0.05f;
        else if (name.ends_with(".bias")) s = 0.1f;
        else if (name.ends_with("ln1.weight") || name.ends_with("ln2.weight") || name == "v.post_ln.weight") s = 0.5f;
        else if (name == "mm.1.weight") s = 0.08f;
        else if (name == "mm.2.weight") s = 0.15f;
        else if (name.starts_with("v.token_embd") || name == "v.image_newline") s = 1.0f;
        scales[name] = s;
    }
    std::map<std::string, VisionHostTensor> out;
    std::int64_t seed = 0;
    for (const auto &[name, scale] : scales) // std::map: sorted like Python's sorted()
    {
        VisionHostTensor t;
        t.shape = golden["tensors"][name].get<std::vector<std::size_t>>();
        std::size_t n = 1;
        for (auto d : t.shape) n *= d;
        t.data = synth(seed++, n, scale);
        if (name.ends_with("ln1.weight") || name.ends_with("ln2.weight") || name == "v.post_ln.weight")
            for (auto &v : t.data) v = v + 1.0f;
        out.emplace(name, std::move(t));
    }
    return out;
}

/** @brief Minimal GGUF v3 writer: string/u32 metadata and F32 tensors with ggml (ne0-first) dims. */
inline void writeMmproj(const std::string &path, const std::map<std::string, VisionHostTensor> &tensors, int layers, int heads,
                 bool bf16_matrices = false)
{
    // BF16 storage for rank >= 2 tensors: the production mmproj layout.
    const auto asBF16 = [&](const VisionHostTensor &t) { return bf16_matrices && t.shape.size() >= 2; };
    std::ofstream out(path, std::ios::binary);
    const auto u32 = [&](std::uint32_t v) { out.write(reinterpret_cast<const char *>(&v), 4); };
    const auto u64 = [&](std::uint64_t v) { out.write(reinterpret_cast<const char *>(&v), 8); };
    const auto str = [&](const std::string &v) { u64(v.size()); out.write(v.data(), static_cast<std::streamsize>(v.size())); };
    const std::vector<std::pair<std::string, std::string>> strings{
        {"general.architecture", "clip"}, {"clip.projector_type", "deepseek4v"}};
    const std::vector<std::pair<std::string, std::uint32_t>> ints{
        {"clip.vision.patch_size", 14}, {"clip.vision.projector.scale_factor", 3},
        {"clip.vision.image_min_pixels", 147456}, {"clip.vision.block_count", std::uint32_t(layers)},
        {"clip.vision.attention.head_count", std::uint32_t(heads)}};
    out.write("GGUF", 4);
    u32(3);
    u64(tensors.size());
    u64(strings.size() + ints.size());
    for (const auto &[k, v] : strings) { str(k); u32(8); str(v); }  // GGUF_TYPE_STRING
    for (const auto &[k, v] : ints) { str(k); u32(4); u32(v); }     // GGUF_TYPE_UINT32
    std::uint64_t offset = 0;
    const auto aligned = [](std::uint64_t v) { return (v + 31) / 32 * 32; };
    for (const auto &[name, t] : tensors)
    {
        str(name);
        u32(static_cast<std::uint32_t>(t.shape.size()));
        for (const auto d : t.shape) u64(d);
        u32(asBF16(t) ? 30u : 0u); // GGML_TYPE_BF16 / F32
        u64(offset);
        offset = aligned(offset + t.data.size() * (asBF16(t) ? 2u : 4u));
    }
    out.seekp(static_cast<std::streamoff>(aligned(static_cast<std::uint64_t>(out.tellp()))));
    const auto base = static_cast<std::uint64_t>(out.tellp());
    for (const auto &[name, t] : tensors)
    {
        if (asBF16(t))
            for (const float v : t.data)
            {
                std::uint32_t b;
                std::memcpy(&b, &v, 4);
                const std::uint16_t h = static_cast<std::uint16_t>(b >> 16); // values are BF16-exact
                out.write(reinterpret_cast<const char *>(&h), 2);
            }
        else
            out.write(reinterpret_cast<const char *>(t.data.data()), static_cast<std::streamsize>(t.data.size() * 4));
        const auto end = static_cast<std::uint64_t>(out.tellp()) - base;
        const std::vector<char> pad(aligned(end) - end, 0);
        out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }
}

/** @brief Patch pixels of one synthetic image (BF16-exact, as preprocessing produces). */
inline std::vector<float> syntheticPatches(int vit_h, int vit_w, std::int64_t seed)
{
    auto patches = synth(seed, static_cast<std::size_t>(vit_h) * vit_w * 588, 1.0f);
    for (auto &v : patches) v = bf16(v);
    return patches;
}
} // namespace llaminar2::test::dsv4
