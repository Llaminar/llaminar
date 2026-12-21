/**
 * @file DeepSeekV4TensorParallelFixture.h
 * @brief Reproducible DSV4 native source fixture for the shard loader and CUDA replay.
 *
 * The directory is a valid DeepSeek-V4 three-layer original. Only explicitly
 * selected operands contain payload; the file's other ranges are sparse and
 * are never loaded. Neither the fixture nor the replay requires a checkpoint.
 */
#pragma once

#include "unit/models/deepseek4/DeepSeekV4MetadataFixture.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <span>
#include <unistd.h>

namespace llaminar2::test
{
inline constexpr std::string_view kDSV4Query = "blk.1.attn_q_b.weight";
inline constexpr std::string_view kDSV4Sinks = "blk.1.attn_sinks.weight";
inline constexpr std::string_view kDSV4Grouped = "blk.1.attn_output_a.weight";
inline constexpr std::string_view kDSV4Output = "blk.1.attn_output_b.weight";
inline constexpr std::string_view kDSV4Indexer = "blk.1.indexer.attn_q_b.weight";
inline constexpr std::string_view kDSV4Latent = "blk.1.attn_kv.weight";
inline constexpr std::string_view kDSV4Compressor = "blk.1.attn_compressor_kv.weight";
inline constexpr DeepSeekV4FixtureAttentionWidths kDSV4FlashWidths{4096, 64, 512, 1024, 8, 1024, 64, 128};

/** @brief Authored source type; the encoded values and activation formulas below are replay format v1. */
struct DeepSeekV4FixtureOperand
{
    std::string_view name;
    GGUFTensorType type;
};

class DeepSeekV4TensorParallelFile final
{
public:
    /**
     * @brief Write one original source directory and populate the declared replay ranges.
     * @param widths Original attention widths from the test cell.
     * @param operands Exact source roles to actually populate in the sparse file.
     */
    DeepSeekV4TensorParallelFile(DeepSeekV4FixtureAttentionWidths widths,
                               std::span<const DeepSeekV4FixtureOperand> operands)
        : model_(deepSeekV4MetadataFixture(512, widths))
    {
        std::string path = (std::filesystem::temp_directory_path() / "dsv4-tp-XXXXXX").string();
        const int fd = mkstemp(path.data());
        if (fd < 0) throw std::runtime_error("Cannot create DeepSeek-V4 TP fixture");
        close(fd);
        path_ = std::move(path);
        try { write(operands); }
        catch (...) { std::filesystem::remove(path_); throw; }
    }
    ~DeepSeekV4TensorParallelFile() { std::error_code error; std::filesystem::remove(path_, error); }
    DeepSeekV4TensorParallelFile(const DeepSeekV4TensorParallelFile &) = delete;
    DeepSeekV4TensorParallelFile &operator=(const DeepSeekV4TensorParallelFile &) = delete;

    /** @return File consumed by the ordinary ModelLoader, not a mock. */
    const std::string &path() const noexcept { return path_; }
    /** @return Original row/column and source-type declaration (normalized N/K). */
    const GGUFTensorInfo &source(std::string_view name) const { return *model_.findTensor(std::string(name)); }

    /**
     * @brief Original native block bytes, indexed only by immutable source coordinates.
     * @param type Declared original GGUF encoding.
     * @param n Original output row (zero for vectors).
     * @param block Original encoded input block.
     * @param dst One native group; never a participant-relative index.
     */
    static void blockBytes(GGUFTensorType type, size_t n, size_t block, std::span<uint8_t> dst)
    {
        if (type == GGUFTensorType::Q8_0)
        {
            // Exact dyadic scales, different on successive source blocks. Q8
            // products and their sums are exactly representable at replay widths.
            const uint16_t scale = ((n + block) & 1) ? 0x2400 : 0x2000;
            std::memcpy(dst.data(), &scale, sizeof(scale));
            for (size_t i = 0; i < 32; ++i)
                dst[i + 2] = static_cast<uint8_t>(q8Code(n, block * 32 + i));
        }
        else if (type == GGUFTensorType::F32)
        {
            const float scalar = static_cast<float>(int((15 * n + 7 * block) % 29) - 14) / 128.f;
            std::memcpy(dst.data(), &scalar, sizeof(scalar));
        }
        else
        {
            // Byte-only loader sweep, never decoded. Every codebook and its
            // source scale/minimum plane remain distinct from the test index.
            for (size_t i = 0; i < dst.size(); ++i)
                dst[i] = static_cast<uint8_t>((17 * n + 31 * block + 11 * i + (n >> 5) + (block >> 3)) & 255);
        }
    }

    /** @return The signed, low-dynamic-range Q8 weight code at the original coordinate. */
    static int q8Code(size_t n, size_t k) noexcept
    { return int((11 * n + 7 * k + (n >> 4) + (k >> 5)) % 19) - 9; }

    /** @return Independently decoded original Q8 value (dyadic, exact). */
    static float q8Value(size_t n, size_t k) noexcept
    { return static_cast<float>(q8Code(n, k)) / (((n + k / 32) & 1) ? 64.f : 128.f); }

private:
    /** @brief Write a GGUF scalar on the native little-endian test host. */
    template<class T> static void scalar(std::ostream &out, T value)
    { out.write(reinterpret_cast<const char *>(&value), sizeof(T)); }
    /** @brief Write one GGUF length-prefixed byte string. */
    static void string(std::ostream &out, std::string_view value)
    { scalar(out, uint64_t(value.size())); out.write(value.data(), value.size()); }
    /** @brief Serialize metadata in its exact subtype; no lossy conversions. */
    static void value(std::ostream &out, const GGUFValue &entry)
    {
        scalar(out, uint32_t(entry.type));
        if (entry.type == GGUFValueType::STRING) string(out, entry.asString());
        else if (entry.type == GGUFValueType::ARRAY)
        {
            scalar(out, uint32_t(entry.array_element_type.value()));
            scalar(out, entry.array_length);
            if (entry.array_element_type == GGUFValueType::STRING)
                for (const auto &token : entry.string_array_value) string(out, token);
            else out.write(reinterpret_cast<const char *>(entry.data.data()), entry.data.size());
        }
        else out.write(reinterpret_cast<const char *>(entry.data.data()), entry.data.size());
    }

    /** @brief Write original tensor offsets and complete selected native payloads. */
    void write(std::span<const DeepSeekV4FixtureOperand> operands)
    {
        auto arch = dsv4Scalar(GGUFValueType::STRING, uint64_t{9});
        arch.data.insert(arch.data.end(), {'d', 'e', 'e', 'p', 's', 'e', 'e', 'k', '4'});
        model_.metadata["general.architecture"] = std::move(arch);
        GGUFValue tokens{.type = GGUFValueType::ARRAY, .array_length = model_.vocab_size,
                         .array_element_type = GGUFValueType::STRING};
        for (size_t i = 0; i < model_.vocab_size; ++i) tokens.string_array_value.push_back(std::to_string(i));
        model_.metadata["tokenizer.ggml.tokens"] = std::move(tokens);
        // PMA prices the original hash table, even when the sparse file only
        // materializes attention operands. Its entries are expert IDs, not floats.
        model_.findTensor("blk.0.ffn_gate_tid2eid.weight")->type = GGUFTensorType::I32;
        for (const auto &operand : operands) model_.findTensor(std::string(operand.name))->type = operand.type;
        size_t extent = 0;
        for (auto &tensor : model_.tensors)
        {
            size_t elements = 1;
            for (auto width : tensor.dimensions) elements *= width;
            const auto group = std::max(size_t(1), tensor.getBlockSize());
            tensor.offset = (extent + 31) / 32 * 32;
            tensor.size_bytes = elements / group * tensor.getTypeSize();
            extent = tensor.offset + tensor.size_bytes;
        }
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write("GGUF", 4);
        scalar(out, uint32_t{3}); scalar(out, uint64_t(model_.tensors.size())); scalar(out, uint64_t(model_.metadata.size()));
        for (const auto &[key, entry] : model_.metadata) { string(out, key); value(out, entry); }
        for (const auto &tensor : model_.tensors)
        {
            string(out, tensor.name); scalar(out, uint32_t(tensor.dimensions.size()));
            auto shape = tensor.dimensions;
            if (shape.size() == 2) std::swap(shape[0], shape[1]);
            for (auto width : shape) scalar(out, width);
            scalar(out, uint32_t(tensor.type)); scalar(out, tensor.offset);
        }
        const auto start = (size_t(out.tellp()) + 31) / 32 * 32;
        out.seekp(start + extent - 1); out.put(0);
        for (const auto &operand : operands)
        {
            const auto &tensor = source(operand.name);
            const bool vector = tensor.dimensions.size() == 1;
            const auto n = vector ? 1 : tensor.dimensions[0];
            const auto k = vector ? tensor.dimensions[0] : tensor.dimensions[1];
            const auto blocks = k / std::max(size_t(1), tensor.getBlockSize());
            const auto bytes = tensor.getTypeSize();
            std::vector<uint8_t> row(blocks * bytes);
            out.seekp(start + tensor.offset);
            for (size_t r = 0; r < n; ++r)
            {
                for (size_t b = 0; b < blocks; ++b)
                    blockBytes(tensor.type, r, b, std::span(row).subspan(b * bytes, bytes));
                out.write(reinterpret_cast<const char *>(row.data()), row.size());
            }
        }
    }
    GGUFModel model_;
    std::string path_;
};
} // namespace llaminar2::test
