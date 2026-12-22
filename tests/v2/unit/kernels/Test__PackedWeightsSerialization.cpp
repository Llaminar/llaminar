/**
 * @file Test__PackedWeightsSerialization.cpp
 * @brief Unit tests for packed weights serialization/deserialization.
 *
 * Tests round-trip integrity for CPUPackedWeights and CPUPackedWeightsWithNativeBlocks,
 * plus validation of error paths (bad magic, truncated buffers, etc.).
 * IQ2_S source-factor archives preserve raw words and reject derived-half V4.
 * Real CPU preparation and legacy archive publication obey the canonical
 * physical-byte BOM while scalar/SIMD replay consumes identical native bytes.
 */

#include "tensors/NativeQuantisedIQ2SScale.h"
#include "tensors/NativeQuantisedIQ4XSScale.h"
#include "loaders/gpu_pipeline/GpuPackedWeightsFormat.h"
#include <gtest/gtest.h>
#include "tensors/MXFP4Format.h"

#include "kernels/PackedWeightsSerialization.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedWeightPacker.h"
#include "kernels/cpu/gemm/CPUPackedWeights.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/KernelFactory.h"
#include "execution/moe/ExpertPreparedMemoryGeometry.h"
#include "../../utils/CPUProjectionTestWorkspace.h"
#include "../../utils/QuantizedVerifierFormats.h"
#include "../../utils/TestTensorFactory.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <limits>
#include <string_view>

using namespace llaminar2;
using namespace llaminar2::cpu::native_quantised;
using namespace llaminar2::packed_weights_serialization;

namespace {

/// Fill a buffer with a deterministic pattern.
void fillPattern(uint8_t* data, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        data[i] = static_cast<uint8_t>((i * 7 + 13) & 0xFF);
}

void fillPatternSigned(int8_t* data, size_t size)
{
    for (size_t i = 0; i < size; ++i)
        data[i] = static_cast<int8_t>(((i * 7 + 13) & 0xFF) - 128);
}

/// Build a CPUNativeQuantisedPackedWeights with given metadata and deterministic data.
CPUNativeQuantisedPackedWeights buildTestPacked(
    int N, int K, uint8_t codebook_id, int blocks_per_row,
    int payload_bytes_val, bool is_nibble_lut, bool is_asymmetric,
    bool is_superblock, int data_stride, int interleaved_block_stride,
    size_t interleaved_sz, size_t payload_sz, size_t int8_flat_sz)
{
    CPUNativeQuantisedPackedWeights packed;
    packed.N                        = N;
    packed.K                        = K;
    packed.N_padded                 = ((N + 63) / 64) * 64;
    packed.blocks_per_row           = blocks_per_row;
    packed.codebook_id              = codebook_id;
    packed.payload_bytes            = payload_bytes_val;
    packed.encoding = is_nibble_lut
                          ? CPUNativeQuantisedEncoding::NibbleLUT
                          : CPUNativeQuantisedEncoding::SignedInt8SingleScale;
    packed.is_asymmetric            = is_asymmetric;
    packed.is_superblock            = is_superblock;
    packed.data_stride              = data_stride;
    packed.interleaved_block_stride = interleaved_block_stride;

    if (interleaved_sz > 0)
    {
        packed.native_interleaved.resize_uninitialized(interleaved_sz);
        fillPattern(packed.native_interleaved.beginRewrite().data(), interleaved_sz);
    }
    if (payload_sz > 0)
    {
        packed.payload.resize(payload_sz);
        fillPattern(packed.payload.data(), payload_sz);
    }
    if (int8_flat_sz > 0)
    {
        packed.int8_flat.resize(int8_flat_sz);
        fillPatternSigned(packed.int8_flat.data(), int8_flat_sz);
    }

    return packed;
}

} // anonymous namespace

// ─── Round-trip tests ──────────────────────────────────────────────

TEST(Test__PackedWeightsSerialization, SerializeDeserialize_BasicQ4_0)
{
    auto packed = buildTestPacked(
        /*N=*/128, /*K=*/256, /*codebook_id=*/0, /*blocks_per_row=*/8,
        /*payload_bytes=*/16, /*is_nibble_lut=*/true, /*is_asymmetric=*/false,
        /*is_superblock=*/false, /*data_stride=*/1024, /*interleaved_block_stride=*/1280,
        /*interleaved_sz=*/2 * 8 * 1280, /*payload_sz=*/2 * 8 * 64 * 16, /*int8_flat_sz=*/0);

    CPUPackedWeights weights(std::move(packed));

    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    auto result = deserialize(blob.data(), blob.size());
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(result->format(), PackedWeightsFormat::CPU_NATIVE_QUANTISED);

    const auto* cpu_result = dynamic_cast<const CPUPackedWeights*>(result.get());
    ASSERT_NE(cpu_result, nullptr);

    const auto& p = cpu_result->packed();
    EXPECT_EQ(p.N, 128);
    EXPECT_EQ(p.K, 256);
    EXPECT_EQ(p.N_padded, 128);
    EXPECT_EQ(p.blocks_per_row, 8);
    EXPECT_EQ(p.codebook_id, 0);
    EXPECT_EQ(p.payload_bytes, 16);
    EXPECT_TRUE(p.usesNibbleLUT());
    EXPECT_FALSE(p.is_asymmetric);
    EXPECT_FALSE(p.is_superblock);
    EXPECT_EQ(p.data_stride, 1024);
    EXPECT_EQ(p.interleaved_block_stride, 1280);
    EXPECT_EQ(p.workspace_data_, nullptr);

    // Verify data is bit-identical.
    ASSERT_EQ(p.native_interleaved.size(), weights.packed().native_interleaved.size());
    EXPECT_EQ(std::memcmp(p.native_interleaved.data(),
                          weights.packed().native_interleaved.data(),
                          p.native_interleaved.size()), 0);

    // weights was moved-from, so check the original payload via the round-tripped copy
    ASSERT_EQ(p.payload.size(), 2u * 8 * 64 * 16);
    // Verify payload pattern
    for (size_t i = 0; i < p.payload.size(); ++i)
        EXPECT_EQ(p.payload[i], static_cast<uint8_t>((i * 7 + 13) & 0xFF)) << "payload mismatch at " << i;

    EXPECT_TRUE(p.int8_flat.empty());

    // Should NOT be a CPUPackedWeightsWithNativeBlocks
    EXPECT_EQ(dynamic_cast<const CPUPackedWeightsWithNativeBlocks*>(result.get()), nullptr);
}

TEST(Test__PackedWeightsSerialization, CompactMultiScalePreservesEveryNativeMetadataBit)
{
    for (const auto &entry : native_quantised_formats::kAllSourceFormats)
    {
        const auto &format = *entry.metadata;
        if (preparedEncodingForSource(format) != CPUNativeQuantisedEncoding::CompactMultiScale)
            continue;
        SCOPED_TRACE(std::string(entry.quant_type));
        constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
        const auto geometry = preparedBlockGeometry(encoding, format.is_asymmetric, format.codebook_id, 17);
        auto packed = buildTestPacked(
            67, 544, format.codebook_id, 17, format.payload_bytes, false, format.is_asymmetric, true,
            preparedDataStride(encoding, format.codebook_id), geometry.block_stride, geometry.matrixBytes(2), 0, 0);
        packed.encoding = encoding;
        CPUPackedWeights owner(std::move(packed));
        const auto blob = serialize(owner);
        ASSERT_FALSE(blob.empty());
        auto result = deserialize(blob.data(), blob.size());
        ASSERT_NE(result, nullptr);
        const auto *native = dynamic_cast<const CPUPackedWeights *>(result.get());
        ASSERT_NE(native, nullptr);
        const auto &received = native->packed();
        ASSERT_TRUE(received.usesCompactMultiScale());
        EXPECT_EQ(received.payload_bytes, format.payload_bytes);
        ASSERT_EQ(received.native_interleaved.size(), owner.packed().native_interleaved.size());
        EXPECT_EQ(std::memcmp(received.native_interleaved.data(),
                              owner.packed().native_interleaved.data(),
                              received.native_interleaved.size()), 0);
        EXPECT_TRUE(received.int8_flat.empty());

        PackedWeightsTransferDescriptor direct{};
        PackedWeightsConstSectionViews views{};
        ASSERT_TRUE(describeTransfer(owner, direct, views));
        EXPECT_EQ(views.sizes[0], geometry.matrixBytes(2));
        auto receive = allocateTransferTarget(direct);
        ASSERT_EQ(receive.sizes[0], views.sizes[0]);
        std::memcpy(receive.data[0], views.data[0], receive.sizes[0]);
        const auto *adopted = dynamic_cast<const CPUPackedWeights *>(receive.weights.get());
        ASSERT_NE(adopted, nullptr);
        EXPECT_EQ(std::memcmp(adopted->packed().native_interleaved.data(), views.data[0], receive.sizes[0]), 0);
        auto short_section = direct;
        --short_section.sections.interleaved_size;
        EXPECT_THROW((void)allocateTransferTarget(short_section), std::invalid_argument);
        auto bad_blob = blob;
        std::memcpy(bad_blob.data() + sizeof(PackedWeightsHeader), &short_section.sections, sizeof(short_section.sections));
        EXPECT_EQ(deserialize(bad_blob.data(), bad_blob.size()), nullptr);
        bad_blob = blob;
        constexpr uint32_t uncoded_version = 8;
        std::memcpy(bad_blob.data() + offsetof(PackedWeightsHeader, version), &uncoded_version, sizeof(uncoded_version));
        EXPECT_EQ(deserialize(bad_blob.data(), bad_blob.size()), nullptr);

        // Older producers encoded these same source identities using a lossy
        // single-scale representation. The archive version is an arithmetic
        // contract too, not merely a check that the struct fields fit.
        auto legacy_blob = blob;
        const uint32_t legacy_version = 2;
        std::memcpy(legacy_blob.data() + offsetof(PackedWeightsHeader, version),
                    &legacy_version, sizeof(legacy_version));
        EXPECT_EQ(deserialize(legacy_blob.data(), legacy_blob.size()), nullptr);
    }
}

TEST(Test__PackedWeightsSerialization, SerializeDeserialize_AsymmetricQ4_1)
{
    auto packed = buildTestPacked(
        /*N=*/64, /*K=*/128, /*codebook_id=*/5, /*blocks_per_row=*/4,
        /*payload_bytes=*/20, /*is_nibble_lut=*/true, /*is_asymmetric=*/true,
        /*is_superblock=*/false, /*data_stride=*/1024, /*interleaved_block_stride=*/1408,
        /*interleaved_sz=*/1 * 4 * 1408, /*payload_sz=*/1 * 4 * 64 * 20, /*int8_flat_sz=*/0);

    CPUPackedWeights weights(std::move(packed));

    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    auto result = deserialize(blob.data(), blob.size());
    ASSERT_NE(result, nullptr);

    const auto* cpu_result = dynamic_cast<const CPUPackedWeights*>(result.get());
    ASSERT_NE(cpu_result, nullptr);

    const auto& p = cpu_result->packed();
    EXPECT_EQ(p.N, 64);
    EXPECT_EQ(p.K, 128);
    EXPECT_EQ(p.codebook_id, 5);
    EXPECT_EQ(p.payload_bytes, 20);
    EXPECT_TRUE(p.is_asymmetric);
    EXPECT_TRUE(p.usesNibbleLUT());
    EXPECT_FALSE(p.is_superblock);
    EXPECT_EQ(p.interleaved_block_stride, 1408);
}

TEST(Test__PackedWeightsSerialization, SerializeDeserialize_WithNativeBlocks)
{
    auto packed = buildTestPacked(
        /*N=*/128, /*K=*/256, /*codebook_id=*/0, /*blocks_per_row=*/8,
        /*payload_bytes=*/16, /*is_nibble_lut=*/true, /*is_asymmetric=*/false,
        /*is_superblock=*/false, /*data_stride=*/1024, /*interleaved_block_stride=*/1280,
        /*interleaved_sz=*/2 * 8 * 1280, /*payload_sz=*/2 * 8 * 64 * 16, /*int8_flat_sz=*/0);

    // Create native blocks data.
    const size_t nb_size = 128 * 8 * 18; // N * blocks_per_row * block_bytes(Q4_0)
    std::vector<uint8_t> native_blocks(nb_size);
    fillPattern(native_blocks.data(), nb_size);

    CPUPackedWeightsWithNativeBlocks weights(
        std::move(packed), std::move(native_blocks), /*native_block_size=*/18);

    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    auto result = deserialize(blob.data(), blob.size());
    ASSERT_NE(result, nullptr);

    // Must be the WithNativeBlocks subclass.
    const auto* with_nb = dynamic_cast<const CPUPackedWeightsWithNativeBlocks*>(result.get());
    ASSERT_NE(with_nb, nullptr);

    EXPECT_EQ(with_nb->nativeBlockSize(), 18u);
    ASSERT_EQ(with_nb->nativeBlocks().size(), nb_size);

    // Verify native blocks are bit-identical.
    for (size_t i = 0; i < nb_size; ++i)
        EXPECT_EQ(with_nb->nativeBlocks()[i],
                  static_cast<uint8_t>((i * 7 + 13) & 0xFF)) << "native_blocks mismatch at " << i;

    // Verify packed metadata survived.
    const auto& p = with_nb->packed();
    EXPECT_EQ(p.N, 128);
    EXPECT_EQ(p.K, 256);
}

TEST(Test__PackedWeightsSerialization, SerializeDeserialize_EmptySections)
{
    // Common case: payload and int8_flat released after packing.
    auto packed = buildTestPacked(
        /*N=*/64, /*K=*/64, /*codebook_id=*/0, /*blocks_per_row=*/2,
        /*payload_bytes=*/16, /*is_nibble_lut=*/true, /*is_asymmetric=*/false,
        /*is_superblock=*/false, /*data_stride=*/1024, /*interleaved_block_stride=*/1280,
        /*interleaved_sz=*/1 * 2 * 1280, /*payload_sz=*/0, /*int8_flat_sz=*/0);

    CPUPackedWeights weights(std::move(packed));

    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    auto result = deserialize(blob.data(), blob.size());
    ASSERT_NE(result, nullptr);

    const auto* cpu_result = dynamic_cast<const CPUPackedWeights*>(result.get());
    ASSERT_NE(cpu_result, nullptr);

    const auto& p = cpu_result->packed();
    EXPECT_TRUE(p.payload.empty());
    EXPECT_TRUE(p.int8_flat.empty());
    EXPECT_EQ(p.native_interleaved.size(), static_cast<size_t>(1 * 2 * 1280));
}

// ─── Error path tests ──────────────────────────────────────────────

TEST(Test__PackedWeightsSerialization, Deserialize_InvalidMagic)
{
    // Build a valid blob then corrupt the magic.
    auto packed = buildTestPacked(
        32, 64, 0, 2, 16, true, false, false, 1024, 1280,
        1 * 2 * 1280, 0, 0);
    CPUPackedWeights weights(std::move(packed));
    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    // Corrupt magic bytes.
    blob[0] = 0xFF;
    blob[1] = 0xFF;

    auto result = deserialize(blob.data(), blob.size());
    EXPECT_EQ(result, nullptr);
}

TEST(Test__PackedWeightsSerialization, Deserialize_InvalidVersion)
{
    auto packed = buildTestPacked(
        32, 64, 0, 2, 16, true, false, false, 1024, 1280,
        1 * 2 * 1280, 0, 0);
    CPUPackedWeights weights(std::move(packed));
    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    // Set version to 99.
    uint32_t bad_version = 99;
    std::memcpy(blob.data() + 4, &bad_version, sizeof(bad_version));

    auto result = deserialize(blob.data(), blob.size());
    EXPECT_EQ(result, nullptr);
}

TEST(Test__PackedWeightsSerialization, Deserialize_TruncatedBuffer)
{
    auto packed = buildTestPacked(
        128, 256, 0, 8, 16, true, false, false, 1024, 1280,
        2 * 8 * 1280, 2 * 8 * 64 * 16, 0);
    CPUPackedWeights weights(std::move(packed));
    auto blob = serialize(weights);
    ASSERT_GT(blob.size(), 96u + 100u);

    // Truncate to just past the section table — missing data sections.
    auto result = deserialize(blob.data(), 97);
    EXPECT_EQ(result, nullptr);
}

TEST(Test__PackedWeightsSerialization, Deserialize_ZeroSize)
{
    auto result = deserialize(nullptr, 0);
    EXPECT_EQ(result, nullptr);

    uint8_t dummy = 0;
    result = deserialize(&dummy, 0);
    EXPECT_EQ(result, nullptr);
}

TEST(Test__PackedWeightsSerialization, SerializeDeserialize_LargeWeights)
{
    // Realistic MoE expert dimensions.
    const int N = 4096;
    const int K = 2048;
    const int bpr = (K + 31) / 32; // 64
    const int N_chunks = (N + 63) / 64; // 64

    auto packed = buildTestPacked(
        N, K, /*codebook_id=*/4, bpr,
        /*payload_bytes=*/16, /*is_nibble_lut=*/true, /*is_asymmetric=*/false,
        /*is_superblock=*/false, /*data_stride=*/1024, /*interleaved_block_stride=*/1280,
        /*interleaved_sz=*/static_cast<size_t>(N_chunks) * bpr * 1280,
        /*payload_sz=*/static_cast<size_t>(N_chunks) * bpr * 64 * 16,
        /*int8_flat_sz=*/0);

    CPUPackedWeights weights(std::move(packed));

    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    auto result = deserialize(blob.data(), blob.size());
    ASSERT_NE(result, nullptr);

    const auto* cpu_result = dynamic_cast<const CPUPackedWeights*>(result.get());
    ASSERT_NE(cpu_result, nullptr);

    const auto& p = cpu_result->packed();
    EXPECT_EQ(p.N, N);
    EXPECT_EQ(p.K, K);
    EXPECT_EQ(p.codebook_id, 4);

    // Verify interleaved data integrity.
    const size_t expected_il_size = static_cast<size_t>(N_chunks) * bpr * 1280;
    ASSERT_EQ(p.native_interleaved.size(), expected_il_size);
    for (size_t i = 0; i < expected_il_size; ++i)
        EXPECT_EQ(p.native_interleaved[i],
                  static_cast<uint8_t>((i * 7 + 13) & 0xFF)) << "interleaved mismatch at " << i;
}

TEST(Test__PackedWeightsSerialization, SerializeSize_MatchesExpected)
{
    const size_t il_size = 5120;
    const size_t pay_size = 16384;
    const size_t i8_size = 0;

    auto packed = buildTestPacked(
        128, 256, 0, 8, 16, true, false, false, 1024, 1280,
        il_size, pay_size, i8_size);
    CPUPackedWeights weights(std::move(packed));

    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    const size_t expected = sizeof(PackedWeightsHeader) + sizeof(PackedWeightsSectionTable)
                          + il_size + pay_size + i8_size;
    EXPECT_EQ(blob.size(), expected);
}

// ─── IPackedWeights::serialize() default returns empty ─────────────

TEST(Test__PackedWeightsSerialization, IPackedWeights_DefaultSerializeReturnsEmpty)
{
    // Verify that the default virtual serialize() returns empty.
    // We can test this by calling it on a CPUPackedWeights (which doesn't override).
    auto packed = buildTestPacked(
        32, 64, 0, 2, 16, true, false, false, 1024, 1280,
        2560, 0, 0);
    CPUPackedWeights weights(std::move(packed));

    // Call the virtual method (default impl returns empty).
    auto default_result = weights.serialize();
    EXPECT_TRUE(default_result.empty());
}

// ─── Additional edge cases ─────────────────────────────────────────

TEST(Test__PackedWeightsSerialization, SerializeDeserialize_WithInt8Flat)
{
    // Exercise all three data sections without claiming a retired CPU encoding.
    auto packed = buildTestPacked(
        64, 128, /*codebook_id=*/0, /*blocks_per_row=*/4,
        /*payload_bytes=*/16, /*is_nibble_lut=*/true, /*is_asymmetric=*/false,
        /*is_superblock=*/false, /*data_stride=*/1024, /*interleaved_block_stride=*/1152,
        /*interleaved_sz=*/4 * 1152, /*payload_sz=*/4 * 64 * 16,
        /*int8_flat_sz=*/4 * 64 * 32);

    CPUPackedWeights weights(std::move(packed));

    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    auto result = deserialize(blob.data(), blob.size());
    ASSERT_NE(result, nullptr);

    const auto* cpu_result = dynamic_cast<const CPUPackedWeights*>(result.get());
    ASSERT_NE(cpu_result, nullptr);

    const auto& p = cpu_result->packed();
    EXPECT_EQ(p.codebook_id, 0);
    EXPECT_EQ(p.data_stride, 1024);
    EXPECT_EQ(p.interleaved_block_stride, 1152);
    EXPECT_TRUE(p.usesNibbleLUT());

    ASSERT_EQ(p.int8_flat.size(), static_cast<size_t>(1 * 4 * 64 * 32));
    for (size_t i = 0; i < p.int8_flat.size(); ++i)
        EXPECT_EQ(p.int8_flat[i],
                  static_cast<int8_t>(((i * 7 + 13) & 0xFF) - 128)) << "int8_flat mismatch at " << i;
}

TEST(Test__PackedWeightsSerialization, SerializeDeserialize_SuperblockFormat)
{
    const auto source = llaminar2::test::TestTensorFactory::createQ6_KRandom({256, 512}, 2458);
    CPUNativeQuantisedPackedWeights packed;
    ASSERT_TRUE(packWeightsCPUNativeQuantised(source.get(), packed));

    CPUPackedWeights weights(std::move(packed));

    auto blob = serialize(weights);
    ASSERT_FALSE(blob.empty());

    auto result = deserialize(blob.data(), blob.size());
    ASSERT_NE(result, nullptr);

    const auto* cpu_result = dynamic_cast<const CPUPackedWeights*>(result.get());
    ASSERT_NE(cpu_result, nullptr);

    const auto& p = cpu_result->packed();
    EXPECT_EQ(p.codebook_id, native_quantised_formats::Q6_K.codebook_id);
    EXPECT_TRUE(p.usesQ6KNativeDualScale());
    EXPECT_TRUE(p.is_superblock);
    EXPECT_EQ(p.N, 256);
    EXPECT_EQ(p.K, 512);
}

/** @brief Same-sized old Q6 metadata must not be adopted as source coefficients. */
TEST(Test__PackedWeightsSerialization, Q6SourceFactorsRoundTripAndRejectVersion3)
{
    constexpr auto encoding = CPUNativeQuantisedEncoding::Q6KNativeDualScale;
    constexpr auto geometry = preparedBlockGeometry(encoding, true, 8, 9);
    auto packed = buildTestPacked(67, 288, 8, 9, 24, false, true, true,
        preparedDataStride(encoding, 8), geometry.block_stride, geometry.matrixBytes(2), 0, 0);
    packed.encoding = encoding;
    CPUPackedWeights owner(std::move(packed));
    auto blob = serialize(owner);
    auto restored = deserialize(blob.data(), blob.size());
    ASSERT_NE(restored, nullptr);
    const auto *native = dynamic_cast<const CPUPackedWeights *>(restored.get());
    ASSERT_NE(native, nullptr);
    ASSERT_TRUE(native->packed().usesQ6KNativeDualScale());
    ASSERT_EQ(native->packed().native_interleaved.size(), owner.packed().native_interleaved.size());
    EXPECT_EQ(std::memcmp(native->packed().native_interleaved.data(),
        owner.packed().native_interleaved.data(), owner.packed().native_interleaved.size()), 0);
    const uint32_t legacy_version = 3;
    std::memcpy(blob.data() + offsetof(PackedWeightsHeader, version), &legacy_version, sizeof(legacy_version));
    EXPECT_EQ(deserialize(blob.data(), blob.size()), nullptr);
}

/** @brief The canonical IQ2_S raw secondary word preserves all256 source bytes. */
TEST(Test__PackedWeightsSerialization, IQ2SRawCoefficientWordsPreserveAllBytes)
{
    for(unsigned value=0;value<256;++value)
    {
        const auto word=llaminar2::native_quantised_iq2s_scale::pack(static_cast<uint8_t>(value));
        EXPECT_EQ(word,value);
        EXPECT_TRUE(llaminar2::native_quantised_iq2s_scale::valid(word));
        EXPECT_EQ(llaminar2::native_quantised_iq2s_scale::low(word),int(value&15u));
        EXPECT_EQ(llaminar2::native_quantised_iq2s_scale::high(word),int(value>>4));
        EXPECT_FALSE(llaminar2::native_quantised_iq2s_scale::valid(word|0x0100u));
    }
}

/** @brief Source-word archives roundtrip exactly and reject derived-half V4 first. */
TEST(Test__PackedWeightsSerialization, IQ2SSourceFactorsRoundTripAndRejectVersion4)
{
    constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
    const auto &format = native_quantised_formats::IQ2_S;
    const auto geometry = preparedBlockGeometry(encoding, format.is_asymmetric, format.codebook_id, 9);
    auto packed = buildTestPacked(67, 288, format.codebook_id, 9, format.payload_bytes, false,
        format.is_asymmetric, true, preparedDataStride(encoding, format.codebook_id),
        geometry.block_stride, geometry.matrixBytes(2), 0, 0);
    packed.encoding = encoding;
    auto bytes = packed.native_interleaved.beginRewrite();
    for (int c = 0; c < 2; ++c)
        for (int kb = 0; kb < 9; ++kb)
            for (int n = 0; n < 64; ++n)
            {
                const auto ordinal = unsigned((c * 9 + kb) * 64 + n);
                coded_metadata::storeCode(bytes.data() + geometry.blockOffset(c, kb) + packed.data_stride,
                    format.codebook_id, n, ordinal);
                if (kb % 8 == 0)
                    coded_metadata::storeSuperblockWord(bytes.data() + geometry.headerOffset(c, kb),
                        format.codebook_id, n, (ordinal & 1u) ? 0x8001u : 0x3c01u);
            }
    CPUPackedWeights owner(std::move(packed));
    auto blob=serialize(owner);
    ASSERT_FALSE(blob.empty());
    auto restored=deserialize(blob.data(),blob.size());
    ASSERT_NE(restored,nullptr);
    const auto *native=dynamic_cast<const CPUPackedWeights*>(restored.get());
    ASSERT_NE(native,nullptr);
    ASSERT_TRUE(native->packed().usesCompactMultiScale());
    ASSERT_EQ(native->packed().native_interleaved.size(),owner.packed().native_interleaved.size());
    EXPECT_EQ(std::memcmp(native->packed().native_interleaved.data(),
        owner.packed().native_interleaved.data(),owner.packed().native_interleaved.size()),0);
    const uint32_t legacy_version=4;
    std::memcpy(blob.data()+offsetof(PackedWeightsHeader,version),&legacy_version,sizeof(legacy_version));
    EXPECT_EQ(deserialize(blob.data(),blob.size()),nullptr);
}

/** @brief GPU wire records preserve source words and reject derived-half V1. */
TEST(Test__PackedWeightsSerialization, IQ2SGpuWireSourceFactorsRoundTripAndRejectVersion1)
{
    using namespace llaminar2;
    const auto header=buildGpuPackedHeader(RepackFormat::IQ2_S,13,9,true,true,false,67,288);
    std::vector<uint8_t> blob(gpuPackedTotalSize(header),0u);
    std::memcpy(blob.data(),&header,sizeof(header));
    const size_t words=static_cast<size_t>(header.N)*header.blocks_per_row;
    const size_t primary=sizeof(header)+header.payload_size;
    const size_t secondary=primary+header.scales_size;
    for(size_t index=0;index<words;++index)
    {
        const uint16_t d=(index&1u)?0x8001u:0x3c01u;
        const uint16_t coefficient=static_cast<uint8_t>(index);
        std::memcpy(blob.data()+primary+index*sizeof(uint16_t),&d,sizeof(d));
        std::memcpy(blob.data()+secondary+index*sizeof(uint16_t),&coefficient,sizeof(coefficient));
    }
    GpuPackedWeightsView view{};
    const auto status = parseGpuPackedBuffer(blob.data(),blob.size(), view);
    ASSERT_EQ(status, GpuPackedParseStatus::Success) << gpuPackedParseDiagnostic(status, view.header);
    ASSERT_NE(view.scales,nullptr); ASSERT_NE(view.mins,nullptr);
    for(size_t index=0;index<words;++index)
    {
        // The compact wire layout has no alignment padding for an odd N.
        // Inspect its raw words with memcpy rather than an unaligned host load.
        uint16_t d=0,coefficient=0;
        std::memcpy(&d,reinterpret_cast<const uint8_t*>(view.scales)+index*sizeof(uint16_t),sizeof(d));
        std::memcpy(&coefficient,reinterpret_cast<const uint8_t*>(view.mins)+index*sizeof(uint16_t),sizeof(coefficient));
        EXPECT_EQ(d,(index&1u)?0x8001u:0x3c01u);
        EXPECT_EQ(coefficient,static_cast<uint8_t>(index));
    }
    const uint32_t old_version=1;
    std::memcpy(blob.data()+offsetof(GpuPackedWeightsHeader,version),&old_version,sizeof(old_version));
    GpuPackedWeightsView rejected{};
    EXPECT_EQ(parseGpuPackedBuffer(blob.data(), blob.size(), rejected), GpuPackedParseStatus::UnsupportedVersion);
    EXPECT_EQ(rejected.payload,nullptr);
    EXPECT_EQ(rejected.scales,nullptr);
    EXPECT_EQ(rejected.mins,nullptr);
}

/** @brief Raw IQ4_XS tuples survive CPU serialization and reject derived-half V5. */
TEST(Test__PackedWeightsSerialization, IQ4XSSourceTupleRoundTripsAndRejectsVersion5)
{
    constexpr auto encoding = CPUNativeQuantisedEncoding::NibbleLUTSourceScale;
    constexpr auto geometry = preparedBlockGeometry(encoding, false, 4, 9);
    auto packed = buildTestPacked(67, 288, 4, 9, 16, false, false, true,
        preparedDataStride(encoding, 4), geometry.block_stride, geometry.matrixBytes(2), 0, 0);
    packed.encoding = encoding;
    CPUPackedWeights owner(std::move(packed));
    auto blob = serialize(owner);
    auto restored = deserialize(blob.data(), blob.size());
    ASSERT_NE(restored, nullptr);
    const auto *native = dynamic_cast<const CPUPackedWeights *>(restored.get());
    ASSERT_NE(native, nullptr); ASSERT_TRUE(native->packed().usesNibbleLUTSourceScale());
    ASSERT_EQ(native->packed().native_interleaved.size(), owner.packed().native_interleaved.size());
    EXPECT_EQ(std::memcmp(native->packed().native_interleaved.data(),
        owner.packed().native_interleaved.data(), owner.packed().native_interleaved.size()), 0);
    const uint32_t old_version = 5;
    std::memcpy(blob.data() + offsetof(PackedWeightsHeader, version), &old_version, sizeof(old_version));
    EXPECT_EQ(deserialize(blob.data(), blob.size()), nullptr);
    PackedWeightsTransferDescriptor descriptor{};
    std::memcpy(&descriptor.header, blob.data(), sizeof(descriptor.header));
    std::memcpy(&descriptor.sections, blob.data() + sizeof(descriptor.header), sizeof(descriptor.sections));
    EXPECT_THROW((void)allocateTransferTarget(descriptor), std::invalid_argument);
}

/**
 * @brief Native MXFP4 CPU units (E8M0 scale bytes) round-trip and
 * reject version-7 archives, whose identical codebook/encoding carried FP16 words.
 */
TEST(Test__PackedWeightsSerialization, MXFP4NativeUnitE8M0BytesRoundTripAndRejectVersion7)
{
    auto packed = buildTestPacked(
        /*N=*/64, /*K=*/64, /*codebook_id=*/kNativeQuantisedMXFP4Codebook, /*blocks_per_row=*/2,
        /*payload_bytes=*/16, /*is_nibble_lut=*/true, /*is_asymmetric=*/false,
        /*is_superblock=*/false, /*data_stride=*/1024, /*interleaved_block_stride=*/1088,
        /*interleaved_sz=*/2 * 1088, /*payload_sz=*/0, /*int8_flat_sz=*/0);
    ASSERT_EQ(packed.scaleEncoding(), CPUNativeQuantisedScaleEncoding::E8M0);
    for (int kb = 0; kb < 2; ++kb)
        for (int n = 0; n < 64; ++n)
            packed.native_interleaved.beginRewrite()[packed.blockOffset(0, kb) + packed.data_stride + n] =
                static_cast<uint8_t>(n % 7 == 3 ? 0 : 2 + (kb * 64 + n) % 251);
    CPUPackedWeights owner(std::move(packed));
    auto blob = serialize(owner);
    auto restored = deserialize(blob.data(), blob.size());
    ASSERT_NE(restored, nullptr);
    const auto *native = dynamic_cast<const CPUPackedWeights *>(restored.get());
    ASSERT_NE(native, nullptr);
    EXPECT_EQ(native->packed().scaleEncoding(), CPUNativeQuantisedScaleEncoding::E8M0);
    EXPECT_EQ(std::memcmp(native->packed().native_interleaved.data(),
        owner.packed().native_interleaved.data(), owner.packed().native_interleaved.size()), 0);
    for (int n = 0; n < 64; ++n)
        EXPECT_EQ(native->packed().blockScale(0, 1, n), owner.packed().blockScale(0, 1, n)) << n;
    // Fresh direct receive: describe, allocate, receive sections, adopt.
    {
        PackedWeightsTransferDescriptor direct{};
        PackedWeightsConstSectionViews views{};
        ASSERT_TRUE(describeTransfer(owner, direct, views));
        EXPECT_EQ(direct.header.version, PACKED_WEIGHTS_VERSION);
        auto target = allocateTransferTarget(direct);
        ASSERT_NE(target.weights, nullptr);
        for (size_t section = 0; section < PACKED_WEIGHT_SECTION_COUNT; ++section)
        {
            ASSERT_EQ(target.sizes[section], views.sizes[section]);
            if (views.sizes[section] != 0)
                std::memcpy(target.data[section], views.data[section], views.sizes[section]);
        }
        const auto *received = dynamic_cast<const CPUPackedWeights *>(target.weights.get());
        ASSERT_NE(received, nullptr);
        EXPECT_EQ(received->packed().scaleEncoding(), CPUNativeQuantisedScaleEncoding::E8M0);
        EXPECT_EQ(std::memcmp(received->packed().native_interleaved.data(),
            owner.packed().native_interleaved.data(), owner.packed().native_interleaved.size()), 0);
        for (int kb = 0; kb < 2; ++kb)
            for (int n = 0; n < 64; ++n)
                EXPECT_EQ(received->packed().blockScale(0, kb, n), owner.packed().blockScale(0, kb, n)) << kb << ',' << n;
    }
    // A version-7 archive with these exact fields carried FP16 scale words.
    const uint32_t old_version = 7;
    std::memcpy(blob.data() + offsetof(PackedWeightsHeader, version), &old_version, sizeof(old_version));
    EXPECT_EQ(deserialize(blob.data(), blob.size()), nullptr);
    PackedWeightsTransferDescriptor descriptor{};
    std::memcpy(&descriptor.header, blob.data(), sizeof(descriptor.header));
    std::memcpy(&descriptor.sections, blob.data() + sizeof(descriptor.header), sizeof(descriptor.sections));
    EXPECT_THROW((void)allocateTransferTarget(descriptor), std::invalid_argument);
}

/** @brief Exact Q8 archives round-trip and reject the old per-block weight-sum plane, even with a current header version. */
TEST(Test__PackedWeightsSerialization, SignedInt8SingleScaleRejectsLegacyCompensationPlane)
{
    using llaminar2::test::TestTensorFactory;
    for (bool superblock : {false, true})
    {
        SCOPED_TRACE(superblock);
        std::unique_ptr<TensorBase> source;
        if (superblock)
            source = TestTensorFactory::createQ8_KRandom({67, 256});
        else
            source = TestTensorFactory::createQ8_1Random({67, 256});
        CPUNativeQuantisedPackedWeights packed;
        ASSERT_TRUE(packWeightsCPUNativeQuantised(source.get(), packed));
        CPUPackedWeights owner(std::move(packed));
        auto blob = serialize(owner);
        auto restored = deserialize(blob.data(), blob.size());
        const auto *native = dynamic_cast<const CPUPackedWeights *>(restored.get());
        ASSERT_NE(native, nullptr);
        const auto &bytes = native->packed().native_interleaved;
        ASSERT_EQ(bytes.size(), 128u * 8u * 34u);
        EXPECT_EQ(std::memcmp(bytes.data(), owner.packed().native_interleaved.data(), bytes.size()), 0);

        PackedWeightsTransferDescriptor direct{};
        PackedWeightsConstSectionViews views{};
        ASSERT_TRUE(describeTransfer(owner, direct, views));
        EXPECT_NO_THROW((void)allocateTransferTarget(direct));
        direct.header.interleaved_block_stride += 128;
        direct.sections.interleaved_size += 2u * 8u * 128u;
        EXPECT_THROW((void)allocateTransferTarget(direct), std::invalid_argument);
        blob.resize(sizeof(PackedWeightsHeader) + sizeof(PackedWeightsSectionTable) + direct.sections.interleaved_size);
        std::memcpy(blob.data(), &direct.header, sizeof(direct.header));
        std::memcpy(blob.data() + sizeof(direct.header), &direct.sections, sizeof(direct.sections));
        EXPECT_EQ(deserialize(blob.data(), blob.size()), nullptr);
    }
}

/** @test The v9 receive path can publish byte-identical weights for every canonical source. */
TEST(Test__PackedWeightsSerialization, V9PublishesAllCanonicalCPUSources)
{
    using KernelFactory = llaminar::v2::kernels::KernelFactory;
    const auto &catalog = native_quantised_formats::kAllSourceFormats;
    const auto &fixtures = llaminar2::test::quantizedVerifierFormats();
    ASSERT_EQ(catalog.size(), 23u);
    for (const auto &[name, format] : catalog)
    {
        SCOPED_TRACE(std::string(name));
        const auto fixture = std::find_if(fixtures.begin(), fixtures.end(), [&](const auto &candidate) {
            return candidate.source_codebook_id == format->codebook_id &&
                candidate.source_is_superblock == format->is_superblock;
        });
        ASSERT_NE(fixture, fixtures.end());
        const auto source = fixture->create({65, 256}, 314159);
        ASSERT_TRUE(source);
        CPUNativeQuantisedPackedWeights packed;
        ASSERT_TRUE(packWeightsCPUNativeQuantised(source.get(), packed));
        CPUPackedWeights owner(std::move(packed));
        const auto blob = serialize(owner);
        ASSERT_FALSE(blob.empty());
        auto restored = deserialize(blob.data(), blob.size());
        ASSERT_TRUE(restored);
        const auto engine = KernelFactory::createExpertGemmFromPackedWeights(std::move(restored));
        ASSERT_TRUE(engine);
        const auto *received = engine->exportCPUNativeQuantisedPackedWeights();
        ASSERT_NE(received, nullptr);
        ASSERT_TRUE(received->publicationSealed());
        const auto view = received->readView();
        EXPECT_EQ(view.codebook_id, format->codebook_id);
        EXPECT_EQ(view.is_superblock, format->is_superblock);
        EXPECT_EQ(view.encoding, preparedEncodingForSource(*format));
        EXPECT_NE(static_cast<uint8_t>(view.encoding), 5u);
        if (view.usesSignedInt8SingleScale())
            EXPECT_EQ(view.interleaved_block_stride, 64 * (32 + 2));
        const auto &original = owner.packed().native_interleaved;
        ASSERT_EQ(received->native_interleaved.size(), original.size());
        EXPECT_EQ(std::memcmp(received->native_interleaved.data(), original.data(), original.size()), 0);
    }
}

/** @test Legacy units fail v9 blob/direct receive and CPU publication with specific diagnostics. */
TEST(Test__PackedWeightsSerialization, V9RejectsRetiredCPUPreparedLayoutsBeforePublication)
{
    using Encoding = CPUNativeQuantisedEncoding;
    struct LegacyLayout
    {
        const NativeQuantisedFormatInfo &source;
        Encoding encoding;
        int declared_stride;
        int actual_stride;
        std::string_view diagnostic;
    };
    const std::array cases{
        LegacyLayout{native_quantised_formats::IQ3_S, static_cast<Encoding>(5), 2432, 2432, "encoding 5 (IQ3SExpandedSourceScale) is retired"},
        LegacyLayout{native_quantised_formats::Q4_0, Encoding::SignedInt8SingleScale, 2304, 2304, "requires a Q8_0, Q8_1, or Q8_K source; received codebook 0"},
        LegacyLayout{native_quantised_formats::Q8_0, Encoding::SignedInt8SingleScale, 2304, 2304, "does not admit a Q8 inline weight-sum compensation plane"},
        LegacyLayout{native_quantised_formats::Q8_0, Encoding::SignedInt8SingleScale, 2176, 2304, "does not admit a Q8 inline weight-sum compensation plane"},
    };
    for (const auto &[source, encoding, declared_stride, actual_stride, diagnostic] : cases)
    {
        SCOPED_TRACE(::testing::Message() << diagnostic << " stride=" << declared_stride);
        // Build a complete current-version record independently of the serializer.
        constexpr int n = 65, k = 64, units = 4;
        const PackedWeightsTransferDescriptor direct{
            .header = {.magic = PACKED_WEIGHTS_MAGIC, .version = PACKED_WEIGHTS_VERSION,
                .format = static_cast<uint32_t>(PackedWeightsFormat::CPU_NATIVE_QUANTISED),
                .N = n, .K = k, .N_padded = 128, .blocks_per_row = 2,
                .codebook_id = source.codebook_id, .payload_bytes = uint8_t(source.payload_bytes),
                .prepared_encoding = static_cast<uint8_t>(encoding), .is_superblock = uint8_t(source.is_superblock),
                .data_stride = 2048, .interleaved_block_stride = declared_stride},
            .sections = {.interleaved_size = uint64_t(units * actual_stride)},
        };
        alignas(64) const std::array<uint8_t, units * 2432> resident{};
        const auto bytes = std::span(resident).first(direct.sections.interleaved_size);
        std::vector<uint8_t> blob(sizeof(direct.header) + sizeof(direct.sections) + bytes.size());
        std::memcpy(blob.data(), &direct.header, sizeof(direct.header));
        std::memcpy(blob.data() + sizeof(direct.header), &direct.sections, sizeof(direct.sections));
        std::memcpy(blob.data() + sizeof(direct.header) + sizeof(direct.sections), bytes.data(), bytes.size());
        EXPECT_EQ(deserialize(blob.data(), blob.size()), nullptr);
        const auto expectDiagnostic = [diagnostic](auto reject) {
            try { reject(); }
            catch (const std::invalid_argument &error)
            {
                EXPECT_NE(std::string_view(error.what()).find(diagnostic), std::string_view::npos) << error.what();
                return;
            }
            ADD_FAILURE() << "Expected std::invalid_argument: " << diagnostic;
        };
        expectDiagnostic([&] { (void)allocateTransferTarget(direct); });
        const CPUNativeQuantisedWeightDescriptor publication{
            .columns = n, .reduction_width = k,
            .source = {source.codebook_id, source.is_superblock, true}, .encoding = encoding,
        };
        expectDiagnostic([&] { (void)CPUNativeQuantisedMetadataSeal::validate(publication, bytes); });
    }
}

/** @test GPWT rejects old versions before decoder checks and never publishes rejected sections. */
TEST(Test__PackedWeightsSerialization, GpuWireRejectsRetiredPhysicalDecoder)
{
    using namespace llaminar2;
    const auto current = buildGpuPackedHeader(RepackFormat::Q4_1, 5, 16, true, false, false, 17, 96);
    const auto retired = buildGpuPackedHeader(RepackFormat::Q4_1, 23, 32, true, false, false, 17, 96);
    auto old = retired;
    old.version = 4;
    const auto archive = [](const GpuPackedWeightsHeader &header) {
        std::vector<uint8_t> blob(gpuPackedTotalSize(header), 0);
        std::memcpy(blob.data(), &header, sizeof(header));
        return blob;
    };

    const auto valid = archive(current);
    GpuPackedWeightsView view{};
    const auto status = parseGpuPackedBuffer(valid.data(), valid.size(), view);
    ASSERT_EQ(status, GpuPackedParseStatus::Success) << gpuPackedParseDiagnostic(status, view.header);
    EXPECT_EQ(view.header.version, 5u);
    ASSERT_EQ(view.payload, valid.data() + sizeof(current));
    ASSERT_NE(view.scales, nullptr);
    ASSERT_NE(view.mins, nullptr);

    const auto expectRejected = [&](const auto &blob, GpuPackedParseStatus expected, const char *diagnostic) {
        const auto result = parseGpuPackedBuffer(blob.data(), blob.size(), view);
        EXPECT_EQ(result, expected);
        EXPECT_EQ(gpuPackedParseDiagnostic(result, view.header), diagnostic);
        EXPECT_EQ(view.payload, nullptr);
        EXPECT_EQ(view.scales, nullptr);
        EXPECT_EQ(view.mins, nullptr);
        EXPECT_EQ(view.emins, nullptr);
    };
    expectRejected(archive(old), GpuPackedParseStatus::UnsupportedVersion,
        "Unsupported GPWT version 4 (expected 5)");
    expectRejected(archive(retired), GpuPackedParseStatus::UnsupportedPhysicalDecoder,
        "Unsupported GPWT physical decoder 23");
    auto truncated = valid;
    truncated.pop_back();
    expectRejected(truncated, GpuPackedParseStatus::MalformedInput, "Malformed GPWT input");

    // A wrapped total must not permit an out-of-buffer section pointer.
    auto oversized = current;
    oversized.payload_size = std::numeric_limits<uint64_t>::max();
    auto bad_extent = valid;
    std::memcpy(bad_extent.data(), &oversized, sizeof(oversized));
    expectRejected(bad_extent, GpuPackedParseStatus::MalformedInput, "Malformed GPWT input");
}

/** @brief GPU tuple wire has20 bytes/block, authentic source4 and a distinct physical ID. */
TEST(Test__PackedWeightsSerialization, IQ4XSGpuWireTupleRejectsVersion2AndSourceSubstitution)
{
    using namespace llaminar2;
    const auto header = buildGpuPackedHeader(RepackFormat::IQ4_XS, 24, 16, true, true, false, 17, 288);
    EXPECT_EQ(header.payload_size + header.scales_size + header.mins_size, 17u * 9u * 20u);
    std::vector<uint8_t> blob(gpuPackedTotalSize(header), 0);
    std::memcpy(blob.data(), &header, sizeof(header));
    GpuPackedWeightsView view{};
    const auto status = parseGpuPackedBuffer(blob.data(), blob.size(), view);
    ASSERT_EQ(status, GpuPackedParseStatus::Success) << gpuPackedParseDiagnostic(status, view.header);
    ASSERT_NE(view.mins, nullptr);
    auto wrong = header; wrong.version = 2;
    EXPECT_EQ(validateGpuPackedHeader(wrong, blob.size()), GpuPackedParseStatus::UnsupportedVersion);
    wrong = header; wrong.codebook_id = 4;
    EXPECT_EQ(validateGpuPackedHeader(wrong, blob.size()), GpuPackedParseStatus::MalformedInput);
    wrong = header; wrong.format = static_cast<uint8_t>(RepackFormat::IQ4_NL);
    EXPECT_EQ(validateGpuPackedHeader(wrong, blob.size()), GpuPackedParseStatus::MalformedInput);
    wrong = header; wrong.is_asymmetric = 0;
    EXPECT_EQ(validateGpuPackedHeader(wrong, blob.size()), GpuPackedParseStatus::MalformedInput);
    wrong = header; wrong.mins_size = 0;
    EXPECT_EQ(validateGpuPackedHeader(wrong, blob.size()), GpuPackedParseStatus::MalformedInput);
    const auto nl = buildGpuPackedHeader(RepackFormat::IQ4_NL, 4, 16, false, false, false, 17, 288);
    EXPECT_EQ(validateGpuPackedHeader(nl, gpuPackedTotalSize(nl)), GpuPackedParseStatus::Success);
}

namespace
{
    /** @return Every retained physical execution allocation, including hidden capacity. */
    size_t retainedCPUProjectionBytes(const CPUNativeQuantisedPackedWeights &packed)
    {
        return packed.native_interleaved.allocationBytes() +
            packed.payload.allocationBytes() + packed.int8_flat.allocationBytes();
    }

    /**
     * @brief Check actual prepared allocation against the shared admission geometry.
     * @param engine Production prepared execution owner.
     * @param format Original GGUF format and superblock identity.
     */
    void expectCanonicalCPUProjectionAllocation(const ITensorGemm &engine,
        const NativeQuantisedFormatInfo &format)
    {
        const auto *packed = engine.exportCPUNativeQuantisedPackedWeights();
        ASSERT_NE(packed, nullptr);
        const auto geometry = resolveExpertPreparedProjectionMemoryGeometry(
            engine.get_n(), engine.get_k(), ExpertWeightFormat::nativeQuantised(
                {format.codebook_id, format.is_superblock, true}));
        EXPECT_EQ(packed->payload.allocationBytes(), 0u);
        EXPECT_EQ(packed->int8_flat.allocationBytes(), 0u);
        EXPECT_LE(retainedCPUProjectionBytes(*packed), geometry.cpu_bytes);
    }
}

/** @brief The observed QFN Q4_K geometry and its minimal reproduction fit admitted bytes. */
TEST(Test__PackedWeightsSerialization, Q4KPreparedAllocationMatchesCanonicalPhysicalBOM)
{
    for (const auto [n, k] : {std::pair{64, 256}, std::pair{640, 2560}})
    {
        SCOPED_TRACE(::testing::Message() << "N=" << n << " K=" << k);
        std::shared_ptr<const TensorBase> source =
            llaminar2::test::TestTensorFactory::createQ4_KRandom(
                {static_cast<size_t>(n), static_cast<size_t>(k)}, 8923);
        auto engine = llaminar::v2::kernels::KernelFactory::prepareExpertGemmLocal(source, DeviceId::cpu());
        ASSERT_TRUE(engine);
        expectCanonicalCPUProjectionAllocation(*engine, native_quantised_formats::Q4_K);
    }
}

/**
 * @brief All nibble families and other CPU encodings share one final execution bank.
 *
 * Actual production engines replay M1/M2 after canonical and legacy archive
 * publication. Independent source packing authenticates every nibble byte and
 * a bounded scalar oracle, so deleting the source-order shadow cannot hide a
 * scalar-only or source-factor regression.
 */
TEST(Test__PackedWeightsSerialization, CPUPreparedBankAllocationAndArchiveReplay)
{
    using Factory = llaminar2::test::TestTensorFactory;
    using KernelFactory = llaminar::v2::kernels::KernelFactory;
    using Maker = std::function<std::unique_ptr<TensorBase>()>;
    const std::array<std::pair<const NativeQuantisedFormatInfo *, Maker>, 10> cases{{
        {&native_quantised_formats::Q4_0, [] { return Factory::createQ4_0Random({64, 256}, 91); }},
        {&native_quantised_formats::Q4_1, [] { return Factory::createQ4_1Random({64, 256}, 92); }},
        {&native_quantised_formats::IQ4_NL, [] { return Factory::createIQ4_NLRandom({64, 256}, 93); }},
        {&native_quantised_formats::IQ4_XS, [] { return Factory::createIQ4_XSRandom({64, 256}, 94); }},
        {&native_quantised_formats::Q4_K, [] { return Factory::createQ4_KRandom({64, 256}, 95); }},
        {&native_quantised_formats::Q5_1, [] { return Factory::createQ5_1Random({64, 256}, 96); }},
        {&native_quantised_formats::Q5_K, [] { return Factory::createQ5_KRandom({64, 256}, 97); }},
        {&native_quantised_formats::Q2_K, [] { return Factory::createQ2_KRandom({64, 256}, 98); }},
        {&native_quantised_formats::Q6_K, [] { return Factory::createQ6_KRandom({64, 256}, 99); }},
        {&native_quantised_formats::IQ3_S, [] { return Factory::createIQ3_SRandom({64, 256}, 100); }},
    }};
    for (const auto &[format, make_source] : cases)
    {
        SCOPED_TRACE(::testing::Message() << "codebook=" << int(format->codebook_id)
            << " superblock=" << format->is_superblock);
        std::shared_ptr<const TensorBase> source = make_source();
        auto engine = KernelFactory::prepareExpertGemmLocal(source, DeviceId::cpu());
        ASSERT_TRUE(engine);
        expectCanonicalCPUProjectionAllocation(*engine, *format);
        const auto *packed = engine->exportCPUNativeQuantisedPackedWeights();
        ASSERT_NE(packed, nullptr);
        auto transferable = engine->cloneWeights();
        ASSERT_TRUE(transferable);
        const auto canonical_blob = serialize(*transferable);
        auto imported = KernelFactory::createExpertGemmFromTransferBlob(
            canonical_blob.data(), canonical_blob.size());
        ASSERT_TRUE(imported);
        expectCanonicalCPUProjectionAllocation(*imported, *format);

        std::shared_ptr<ITensorGemm> legacy_imported;
        if (packed->usesNibbleLUT() && format->payload_bytes == 16)
        {
            // The source's native packer is independent of CPU interleaving.
            constexpr int n = 64, k_blocks = 8, bytes = 16;
            std::vector<uint8_t> source_payload(n * k_blocks * bytes);
            std::vector<uint16_t> scales(n * k_blocks), mins(n * k_blocks);
            VnniPackContext context{};
            context.N = n;
            context.K = 256;
            context.blocks_per_row = k_blocks;
            context.payload_bytes = bytes;
            context.payload_array = source_payload.data();
            context.scales_array = scales.data();
            context.mins_array = mins.data();
            const auto *unpackable = dynamic_cast<const IINT8Unpackable *>(source.get());
            ASSERT_NE(unpackable, nullptr);
            for (int column = 0; column < n; ++column)
            for (int block = 0; block < k_blocks; ++block)
                unpackable->packVnniBlock(context, column, column, block);
            auto legacy = *packed;
            legacy.payload.resize(n * k_blocks * bytes);
            std::array<Q8_1Block, k_blocks> activation{};
            for (auto &block : activation)
            {
                block.d = 0x3c00u;
                for (int i = 0; i < 32; ++i)
                {
                    block.qs[i] = static_cast<int8_t>(i % 11 - 5);
                    block.sum_qs += block.qs[i];
                }
            }
            std::array<float, n> reference{}, scalar{};
            for (int column = 0; column < n; ++column)
            for (int block = 0; block < k_blocks; ++block)
            {
                const auto *original = source_payload.data() + (block * n + column) * bytes;
                std::memcpy(legacy.payload.data() + (block * n + column) * bytes, original, bytes);
                for (int group = 0; group < 4; ++group)
                    EXPECT_EQ(std::memcmp(original + group * 4,
                        packed->interleavedB(0, block, group, column / 16) + (column % 16) * 4, 4), 0);
                int8_t decoded[32];
                decode_native_block(packed->codebook_id, original, decoded);
                int dot = 0;
                for (int i = 0; i < 32; ++i)
                    dot += int(activation[block].qs[i]) * int(decoded[i]);
                reference[column] += static_cast<float>(dot) * 1.0f * packed->blockScale(0, block, column);
                const float minimum = packed->blockMin(0, block, column);
                if (packed->is_asymmetric && minimum != 0.0f)
                    reference[column] += static_cast<float>(activation[block].sum_qs) * 1.0f * minimum;
            }
            gemv_native_quantised_scalar(*packed, activation.data(), scalar.data(), n, k_blocks);
            EXPECT_EQ(std::memcmp(reference.data(), scalar.data(), sizeof(reference)), 0);
            CPUPackedWeights legacy_owner(std::move(legacy));
            const auto legacy_blob = serialize(legacy_owner);
            if (preparedSuperblockCoded(packed->encoding))
            {
                EXPECT_TRUE(legacy_blob.empty()) << "Coded archive must reject a redundant source shadow";
            }
            else
            {
                ASSERT_GT(legacy_blob.size(), canonical_blob.size());
                EXPECT_EQ(KernelFactory::createExpertGemmFromTransferBlob(
                    legacy_blob.data(), legacy_blob.size() - 1), nullptr);
                legacy_imported = KernelFactory::createExpertGemmFromTransferBlob(
                    legacy_blob.data(), legacy_blob.size());
                ASSERT_TRUE(legacy_imported);
                expectCanonicalCPUProjectionAllocation(*legacy_imported, *format);
                // Attachment is a distinct publication boundary from construction.
                ASSERT_TRUE(imported->attachWeights(deserialize(legacy_blob.data(), legacy_blob.size())));
                expectCanonicalCPUProjectionAllocation(*imported, *format);
            }
        }
        for (auto replay : {imported, legacy_imported})
        {
            if (!replay)
                continue;
            const auto *replayed = replay->exportCPUNativeQuantisedPackedWeights();
            ASSERT_EQ(replayed->native_interleaved.size(), packed->native_interleaved.size());
            EXPECT_EQ(std::memcmp(replayed->native_interleaved.data(), packed->native_interleaved.data(),
                packed->native_interleaved.size()), 0);
            for (int rows : {1, 2})
            {
                FP32Tensor input({static_cast<size_t>(rows), 256});
                FP32Tensor expected({static_cast<size_t>(rows), 64});
                FP32Tensor actual({static_cast<size_t>(rows), 64});
                for (int i = 0; i < rows * 256; ++i)
                    input.mutable_data()[i] = static_cast<float>(i % 23 - 11) * 0.125f;
                llaminar2::test::CPUProjectionTestWorkspace workspace(rows, 256,
                    llaminar2::test::cpuProjectionTestRequirements(rows, {engine.get(), replay.get()}));
                ASSERT_TRUE(engine->multiply_tensor(&input, &expected, rows, 64, 256,
                    true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get()));
                for (int reset = 0; reset < 2; ++reset)
                {
                    std::fill_n(actual.mutable_data(), rows * 64, std::numeric_limits<float>::quiet_NaN());
                    ASSERT_TRUE(replay->multiply_tensor(&input, &actual, rows, 64, 256,
                        true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get()));
                    EXPECT_EQ(std::memcmp(expected.data(), actual.data(), rows * 64 * sizeof(float)), 0);
                }
            }
        }
    }
}
