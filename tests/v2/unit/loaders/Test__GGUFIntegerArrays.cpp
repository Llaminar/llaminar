/**
 * @file Test__GGUFIntegerArrays.cpp
 * @brief Exact metadata-array regressions including production GGUF parser subtype retention.
 *
 * Tiny generated files contain metadata only. These tests prevent 45-bit PLE
 * multipliers from passing through float or a guessed 32-bit array element type.
 */
#include "../models/qwen4exp/Qwen4ExpMetadataFixture.h"
#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unistd.h>

namespace llaminar2::test
{
    namespace
    {
        /** @brief Own a unique metadata-only temporary GGUF and remove it on every test exit. */
        class IntegerMetadataFile final
        {
        public:
            /** @brief Reserve a unique path without relying on a process-global fixture name. */
            IntegerMetadataFile()
            {
                std::string pattern = (std::filesystem::temp_directory_path() / "llaminar-integer-metadata-XXXXXX").string();
                const int descriptor = mkstemp(pattern.data());
                if (descriptor < 0)
                    throw std::runtime_error("cannot create GGUF metadata fixture");
                close(descriptor);
                path = pattern;
            }
            /** @brief Retire only the file owned by this fixture. */
            ~IntegerMetadataFile() { std::error_code error; std::filesystem::remove(path, error); }
            std::filesystem::path path;
        };

        /** @brief Serialize a fixed-width GGUF field using the loader's native file representation. */
        template <typename T>
        void field(std::ofstream &stream, T value)
        {
            stream.write(reinterpret_cast<const char *>(&value), sizeof(value));
        }

        /** @brief Serialize one length-prefixed GGUF string. */
        void stringField(std::ofstream &stream, const std::string &value)
        {
            field(stream, uint64_t{value.size()});
            stream.write(value.data(), value.size());
        }
    }

    TEST(GGUFIntegerArrays, PreservesEveryIntegerSubtypeThroughProductionParser)
    {
        const std::vector<std::pair<std::string, GGUFValue>> arrays{
            {"uint8", qwen4Array<uint8_t>(GGUFValueType::UINT8, {0, 255})},
            {"int8", qwen4Array<int8_t>(GGUFValueType::INT8, {-128, 127})},
            {"uint16", qwen4Array<uint16_t>(GGUFValueType::UINT16, {0, 65535})},
            {"int16", qwen4Array<int16_t>(GGUFValueType::INT16, {-32768, 32767})},
            {"uint32", qwen4Array<uint32_t>(GGUFValueType::UINT32, {0, UINT32_MAX})},
            {"int32", qwen4Array<int32_t>(GGUFValueType::INT32, {INT32_MIN, INT32_MAX})},
            {"uint64", qwen4Array<uint64_t>(GGUFValueType::UINT64, {(uint64_t{1} << 45) + 7, UINT64_MAX})},
            {"int64", qwen4Array<int64_t>(GGUFValueType::INT64, {INT64_MIN, INT64_MAX})}};
        IntegerMetadataFile fixture;
        {
            std::ofstream stream(fixture.path, std::ios::binary);
            field(stream, uint32_t{0x46554747});
            field(stream, uint32_t{3});
            field(stream, uint64_t{0});
            field(stream, uint64_t{arrays.size() + 1});
            stringField(stream, "general.architecture");
            field(stream, static_cast<uint32_t>(GGUFValueType::STRING));
            stringField(stream, "metadata-test");
            for (const auto &[name, value] : arrays)
            {
                stringField(stream, name);
                field(stream, static_cast<uint32_t>(GGUFValueType::ARRAY));
                field(stream, static_cast<uint32_t>(*value.array_element_type));
                field(stream, value.array_length);
                stream.write(reinterpret_cast<const char *>(value.data.data()), value.data.size());
            }
        }
        ModelLoader loader;
        loader.setUseMmap(false);
        ASSERT_TRUE(loader.loadModel(fixture.path.string()));
        for (const auto &[name, expected] : arrays)
        {
            SCOPED_TRACE(name);
            const auto &actual = loader.getModel().metadata.at(name);
            EXPECT_EQ(actual.array_element_type, expected.array_element_type);
            EXPECT_EQ(actual.array_length, expected.array_length);
            EXPECT_EQ(actual.data, expected.data);
        }
        EXPECT_EQ(loader.getModel().metadata.at("uint64").asUInt64Array(),
                  (std::vector<uint64_t>{(uint64_t{1} << 45) + 7, UINT64_MAX}));
        EXPECT_EQ(loader.getModel().metadata.at("int64").asInt64Array(),
                  (std::vector<int64_t>{INT64_MIN, INT64_MAX}));
    }

    TEST(GGUFIntegerArrays, ChecksSignedUnsignedConversionWithoutRounding)
    {
        EXPECT_EQ(qwen4Array<int32_t>(GGUFValueType::INT32, {0, INT32_MAX}).asUInt64Array(),
                  (std::vector<uint64_t>{0, INT32_MAX}));
        EXPECT_EQ(qwen4Array<uint32_t>(GGUFValueType::UINT32, {UINT32_MAX}).asInt64Array(),
                  (std::vector<int64_t>{UINT32_MAX}));
        EXPECT_THROW(qwen4Array<int64_t>(GGUFValueType::INT64, {-1}).asUInt64Array(), std::invalid_argument);
        EXPECT_THROW(qwen4Array<uint64_t>(GGUFValueType::UINT64, {uint64_t{1} << 63}).asInt64Array(), std::invalid_argument);
        EXPECT_EQ(qwen4Scalar(GGUFValueType::UINT64, UINT64_MAX).asUInt64Checked(), UINT64_MAX);
        EXPECT_THROW(qwen4Scalar(GGUFValueType::INT64, int64_t{-1}).asUInt64Checked(), std::invalid_argument);
    }

    TEST(GGUFIntegerArrays, RejectsMissingSubtypeWrongKindsAndMalformedLengths)
    {
        auto value = qwen4Array<uint64_t>(GGUFValueType::UINT64, {1, 2});
        value.array_element_type.reset();
        EXPECT_THROW(value.asUInt64Array(), std::invalid_argument);
        value = qwen4Array<uint64_t>(GGUFValueType::UINT64, {1, 2});
        value.data.pop_back();
        EXPECT_THROW(value.asUInt64Array(), std::invalid_argument);
        value = qwen4Array<uint64_t>(GGUFValueType::UINT64, {1});
        value.array_length = UINT64_MAX;
        EXPECT_THROW(value.asUInt64Array(), std::invalid_argument);
        for (auto type : {GGUFValueType::FLOAT32, GGUFValueType::FLOAT64,
                          GGUFValueType::BOOL, GGUFValueType::STRING, GGUFValueType::ARRAY})
        {
            value = qwen4Array<uint32_t>(type, {1});
            EXPECT_THROW(value.asUInt64Array(), std::invalid_argument);
        }
        value = qwen4Scalar(GGUFValueType::UINT64, uint64_t{1});
        EXPECT_THROW(value.asInt64Array(), std::invalid_argument);
        EXPECT_TRUE(qwen4Array<uint64_t>(GGUFValueType::UINT64, {}).asUInt64Array().empty());
    }

    TEST(GGUFIntegerArrays, Qwen4ExpPreservesBF16HyperconnectionUpAndCanonicalizes2DSharedGateInp)
    {
        auto writeTwoTensorGGUF = [](const std::filesystem::path &path, const std::string &arch) {
            std::ofstream stream(path, std::ios::binary);
            field(stream, uint32_t{0x46554747}); // GGUF magic
            field(stream, uint32_t{3});          // version 3
            field(stream, uint64_t{2});          // 2 tensors
            const bool is_nemo = (arch == "nemochonk");
            field(stream, uint64_t{is_nemo ? 4u : 1u}); // metadata KVs

            stringField(stream, "general.architecture");
            field(stream, static_cast<uint32_t>(GGUFValueType::STRING));
            stringField(stream, arch);
            if (is_nemo)
            {
                for (const char *k : {"nemochonk.ssm.group_count", "nemochonk.ssm.state_size", "nemochonk.ssm.inner_size"})
                {
                    stringField(stream, k);
                    field(stream, static_cast<uint32_t>(GGUFValueType::UINT32));
                    field(stream, uint32_t{4});
                }
            }

            // Tensor 0: blk.0.hc_attn_up.weight BF16 [8, 4] (GGUF dims: ne0=8, ne1=4 -> 32 BF16 = 64 bytes)
            stringField(stream, "blk.0.hc_attn_up.weight");
            field(stream, uint32_t{2});
            field(stream, uint64_t{8});
            field(stream, uint64_t{4});
            field(stream, uint32_t{30}); // GGML_TYPE_BF16
            field(stream, uint64_t{0});  // offset 0

            // Tensor 1: blk.40.ffn_gate_inp_shexp.weight F32 [64, 1] (GGUF dims: ne0=64, ne1=1 -> 2D [1, 64] -> 256 bytes)
            stringField(stream, "blk.40.ffn_gate_inp_shexp.weight");
            field(stream, uint32_t{2});
            field(stream, uint64_t{64});
            field(stream, uint64_t{1});
            field(stream, uint32_t{0});  // GGML_TYPE_F32
            field(stream, uint64_t{64}); // offset 64 (32B aligned)

            // Pad header to 32-byte alignment
            const auto pos = static_cast<std::size_t>(stream.tellp());
            const std::size_t pad = (32u - (pos % 32u)) % 32u;
            for (std::size_t i = 0; i < pad; ++i)
                stream.put('\0');

            // Payload: 64 bytes BF16 (1.0f = 0x3F80) + 256 bytes F32 (0.5f)
            const std::vector<uint16_t> bf16_data(32u, uint16_t{0x3F80});
            stream.write(reinterpret_cast<const char *>(bf16_data.data()), bf16_data.size() * sizeof(uint16_t));
            const std::vector<float> f32_data(64u, 0.5f);
            stream.write(reinterpret_cast<const char *>(f32_data.data()), f32_data.size() * sizeof(float));
        };

        // 1. qwen4exp preserves BF16 hc_attn_up (no NemoChonk FP32 upcast) and canonicalizes 2D [1, 64] ffn_gate_inp_shexp -> 1D [64].
        {
            IntegerMetadataFile fixture;
            writeTwoTensorGGUF(fixture.path, "qwen4exp");
            ModelLoader loader;
            loader.setUseMmap(false);
            ASSERT_TRUE(loader.loadModel(fixture.path.string()));
            const auto hc_up = loader.loadTensor("blk.0.hc_attn_up.weight");
            ASSERT_NE(hc_up, nullptr);
            EXPECT_EQ(hc_up->native_type(), TensorType::BF16);
            EXPECT_EQ(hc_up->size_bytes(), 64u);

            const auto sh_gate = loader.loadTensor("blk.40.ffn_gate_inp_shexp.weight");
            ASSERT_NE(sh_gate, nullptr);
            EXPECT_EQ(sh_gate->native_type(), TensorType::FP32);
            EXPECT_EQ(sh_gate->shape(), (std::vector<std::size_t>{64u}));
        }

        // 2. nemochonk retains FP32 control-tensor upcasting for BF16 hc_attn_up.
        {
            IntegerMetadataFile fixture;
            writeTwoTensorGGUF(fixture.path, "nemochonk");
            ModelLoader loader;
            loader.setUseMmap(false);
            ASSERT_TRUE(loader.loadModel(fixture.path.string()));
            const auto hc_up = loader.loadTensor("blk.0.hc_attn_up.weight");
            ASSERT_NE(hc_up, nullptr);
            EXPECT_EQ(hc_up->native_type(), TensorType::FP32);
            EXPECT_EQ(hc_up->size_bytes(), 128u);
        }
    }
}
