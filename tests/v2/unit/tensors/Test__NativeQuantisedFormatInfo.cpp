/**
 * @file Test__NativeQuantisedFormatInfo.cpp
 * @brief Device-free totality tests for NativeQuantised source, execution, migration,
 *        and capture-envelope metadata.
 *
 * The catalog is the accounting authority shared by model loading, expert-slot
 * allocation, cross-tier repacking, and grouped-kernel graph capture. These
 * tests deliberately iterate the entire catalog so a newly supported source
 * format cannot omit one phase of that lifecycle.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "tensors/Tensors.h"
#include "tensors/NativeQuantisedIQ4XSScale.h"
#include "kernels/common/NativeQuantisedDescriptorValidation.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedWeightPacker.h"
#include "../../utils/TestTensorFactory.h"

using namespace llaminar2;
using namespace llaminar2::test;

TEST(Test__NativeQuantisedFormatInfo, DestinationWindowRejectsOutOfRangeCoordinates)
{
    VnniPackContext context{};
    context.N = 3;
    context.blocks_per_row = 16;
    context.destination_block_origin = 8;
    context.destination_block_count = 2;
    EXPECT_EQ(vnniLinearIdx(context, 2, 8), 2u);
    EXPECT_EQ(vnniLinearIdx(context, 2, 9), 5u);
    EXPECT_THROW(vnniLinearIdx(context, 0, 7), std::out_of_range);
    EXPECT_THROW(vnniLinearIdx(context, 0, 10), std::out_of_range);
    EXPECT_THROW(vnniLinearIdx(context, 3, 8), std::out_of_range);
    EXPECT_THROW(vnniLinearIdx(context, -1, 8), std::out_of_range);
}

namespace
{
    struct FormatExpectation
    {
        std::string name;
        uint8_t codebook_id = 0;
        int payload_bytes = 0;
        bool is_asymmetric = false;
        bool is_superblock = false;
        bool has_emins = false;
        std::function<std::unique_ptr<TensorBase>()> create;
    };

    const std::vector<FormatExpectation> kExpectations = {
        {"Q4_0", 0, 16, false, false, false,
         [] { return TestTensorFactory::createQ4_0Random({2, 256}); }},
        {"IQ4_NL", 4, 16, false, false, false,
         [] { return TestTensorFactory::createIQ4_NLRandom({2, 256}); }},
        {"IQ4_XS", 4, 16, false, true, false,
         [] { return TestTensorFactory::createIQ4_XSRandom({2, 256}); }},
        {"Q4_1", 5, 16, true, false, false,
         [] { return TestTensorFactory::createQ4_1Random({2, 256}); }},
        {"Q4_K", 5, 16, true, true, false,
         [] { return TestTensorFactory::createQ4_KRandom({2, 256}); }},
        {"Q5_0", 6, 20, false, false, false,
         [] { return TestTensorFactory::createQ5_0Random({2, 256}); }},
        {"Q5_1", 7, 20, true, false, false,
         [] { return TestTensorFactory::createQ5_1Random({2, 256}); }},
        {"Q5_K", 7, 20, true, true, false,
         [] { return TestTensorFactory::createQ5_KRandom({2, 256}); }},
        {"Q6_K", 8, 24, true, true, false,
         [] { return TestTensorFactory::createQ6_KRandom({2, 256}); }},
        {"Q3_K", 9, 12, true, true, false,
         [] { return TestTensorFactory::createQ3_KRandom({2, 256}); }},
        {"Q2_K", 10, 8, true, true, true,
         [] { return TestTensorFactory::createQ2_KRandom({2, 256}); }},
        {"IQ3_S", 11, 13, false, true, false,
         [] { return TestTensorFactory::createIQ3_SRandom({2, 256}); }},
        {"IQ3_XXS", 12, 12, false, true, false,
         [] { return TestTensorFactory::createIQ3_XXSRandom({2, 256}); }},
        {"IQ2_S", 13, 9, true, true, false,
         [] { return TestTensorFactory::createIQ2_SRandom({2, 256}); }},
        {"IQ2_XS", 14, 9, true, true, false,
         [] { return TestTensorFactory::createIQ2_XSRandom({2, 256}); }},
        {"IQ2_XXS", 15, 8, false, true, false,
         [] { return TestTensorFactory::createIQ2_XXSRandom({2, 256}); }},
        {"IQ1_S", 16, 6, true, true, false,
         [] { return TestTensorFactory::createIQ1_SRandom({2, 256}); }},
        {"IQ1_M", 17, 6, true, true, false,
         [] { return TestTensorFactory::createIQ1_MRandom({2, 256}); }},
        {"Q8_0", 19, 32, false, false, false,
         [] { return TestTensorFactory::createQ8_0Random({2, 256}); }},
        {"Q8_1", 20, 32, false, false, false,
         [] { return TestTensorFactory::createQ8_1Random({2, 256}); }},
        {"Q8_K", 21, 32, false, true, false,
         [] { return TestTensorFactory::createQ8_KRandom({2, 256}); }},
        {"MXFP4", kNativeQuantisedMXFP4Codebook, 16, false, false, false,
         [] { return TestTensorFactory::createMXFP4Random({2, 256}); }},
        {"Q2_0", kNativeQuantisedQ2_0Codebook, 8, false, false, false,
         [] { return TestTensorFactory::createQ2_0Random({2, 256}); }},
    };
}

TEST(Test__NativeQuantisedFormatInfo, AllFormatsWindowedPreparationMatchesWholeSource)
{
    for (const auto &format : kExpectations)
    {
        SCOPED_TRACE(format.name);
        auto tensor = format.create();
        const auto *source = dynamic_cast<const IINT8Unpackable *>(tensor.get());
        ASSERT_NE(source, nullptr);
        // Source row one and nonzero K origin catch either coordinate being
        // accidentally reset while filling bounded streaming scratch.
        std::array<uint8_t, 8 * 32> full_payload{};
        std::array<uint16_t, 8> full_scale{}, full_min{};
        std::array<uint32_t, 8> full_emin{};
        VnniPackContext full{
            .raw_bytes = nullptr, .N = 1, .K = 256,
            .blocks_per_row = 8, .payload_bytes = format.payload_bytes,
            .payload_array = full_payload.data(),
            .scales_array = full_scale.data(), .mins_array = full_min.data(),
            .emins_array = full_emin.data(),
        };
        for (int block = 0; block < 8; ++block)
            source->packVnniBlock(full, 1, 0, block);
        for (int first : {0, 3, 6})
        {
            std::array<uint8_t, 2 * 32> payload{};
            std::array<uint16_t, 2> scale{}, minimum{};
            std::array<uint32_t, 2> emin{};
            auto window = full;
            window.payload_array = payload.data();
            window.scales_array = scale.data();
            window.mins_array = minimum.data();
            window.emins_array = emin.data();
            window.destination_block_origin = first;
            window.destination_block_count = 2;
            for (int offset = 0; offset < 2; ++offset)
                source->packVnniBlock(window, 1, 0, first + offset);
            EXPECT_EQ(std::memcmp(payload.data(),
                full_payload.data() + first * format.payload_bytes,
                2 * format.payload_bytes), 0);
            for (int offset = 0; offset < 2; ++offset)
            {
                EXPECT_EQ(scale[offset], full_scale[first + offset]);
                EXPECT_EQ(minimum[offset], full_min[first + offset]);
                EXPECT_EQ(emin[offset], full_emin[first + offset]);
            }
        }
    }
}

TEST(Test__NativeQuantisedFormatInfo, ExpandedSingleScaleGridsRetainNativeScaleAndIntegers)
{
    using namespace cpu::native_quantised;
    for (const auto &format : kExpectations)
    {
        const auto *identity = native_quantised_formats::forSourceIdentity(format.codebook_id, format.is_superblock);
        ASSERT_NE(identity, nullptr);
        if (!is_payload_decodable(format.codebook_id) ||
            preparedEncodingForSource(*identity) != CPUNativeQuantisedEncoding::SignedInt8SingleScale)
            continue;
        SCOPED_TRACE(format.name);
        auto tensor = format.create();
        const auto *source = dynamic_cast<const IINT8Unpackable *>(tensor.get());
        CPUNativeQuantisedPackedWeights cpu;
        ASSERT_TRUE(packWeightsCPUNativeQuantised(tensor.get(), cpu));
        for (int row = 0; row < 2; ++row)
        {
            for (int block = 0; block < 8; ++block)
            {
                std::array<uint8_t, 32> payload{};
                uint16_t scale = 0, minimum = 0;
                VnniPackContext native{
                    .raw_bytes = nullptr, .N = 1, .K = 256,
                    .blocks_per_row = 8, .payload_bytes = format.payload_bytes,
                    .payload_array = payload.data(), .scales_array = &scale,
                    .mins_array = &minimum, .emins_array = nullptr,
                    .destination_block_origin = block,
                    .destination_block_count = 1,
                };
                source->packVnniBlock(native, row, 0, block);
                std::array<int8_t, 32> values{};
                decode_native_block(format.codebook_id, payload.data(), values.data());
                EXPECT_EQ(cpu.chunkScales(0, block)[row], scale);
                if (format.is_asymmetric || format.codebook_id == 11)
                    EXPECT_EQ(cpu.chunkMins(0, block)[row], minimum);
                const auto *unit = cpu.interleavedBase() +
                    block * cpu.interleaved_block_stride;
                for (int value = 0; value < 32; ++value)
                    EXPECT_EQ(static_cast<int8_t>(unit[(value / 4) * 256 + row * 4 + value % 4]),
                              values[value]);
            }
        }
    }
}

TEST(Test__NativeQuantisedFormatInfo, CompactMultiScaleRetainsNativePayloadAndEveryMetadataBit)
{
    using namespace cpu::native_quantised;
    namespace sb = ::llaminar2::native_quantised_superblock;
    const auto canonicalZero = [](std::uint16_t word) { return word == 0x8000u ? std::uint16_t{0} : word; };
    size_t covered = 0;
    for (const auto &format : kExpectations)
    {
        if (!hasCompactMultiScaleVnniPayload(format.codebook_id))
            continue;
        ++covered;
        SCOPED_TRACE(format.name);
        auto tensor = format.create();
        const auto *source = dynamic_cast<const IINT8Unpackable *>(tensor.get());
        ASSERT_NE(source, nullptr);
        CPUNativeQuantisedPackedWeights packed;
        // Source row one makes the destination row origin observably different.
        ASSERT_TRUE(packWeightsCPUNativeQuantised(tensor.get(), packed, 1, 2));
        ASSERT_TRUE(packed.usesCompactMultiScale());
        // Coded compact units carry the source payload at its exact width, the
        // exact-width code planes, and one d/dmin word per (column, source
        // superblock) behind each eight-block unit (CPUNativeQuantisedBlockGeometry).
        const auto geometry = packed.geometry();
        EXPECT_EQ(packed.data_stride, format.payload_bytes * 64);
        EXPECT_EQ(packed.N_padded, 64);
        EXPECT_EQ(geometry.matrixBytes(1), geometry.rowBytes());
        EXPECT_EQ(packed.native_interleaved.size(), geometry.rowBytes());
        EXPECT_EQ(packed.preparedBytes(), packed.native_interleaved.size());
        // The block stride is the exact payload plus the exact-width code plane;
        // the superblock bytes follow each eight-block unit, never per block.
        EXPECT_EQ(geometry.block_stride,
                  packed.data_stride +
                      8u * sb::superblockCodePlaneBits(static_cast<std::uint8_t>(format.codebook_id)));
        EXPECT_EQ(geometry.header_bytes,
                  64u * sb::superblockFieldBytes(static_cast<std::uint8_t>(format.codebook_id)));
        EXPECT_EQ(packed.preparedFootprint().weight_bytes_per_n_chunk_k_block,
                  geometry.block_stride + geometry.header_bytes / 8u);
        EXPECT_TRUE(packed.int8_flat.empty());
        std::array<uint8_t, 8 * 16> payload{};
        std::array<uint16_t, 8> scales{}, secondary{};
        std::array<uint32_t, 8> emins{};
        const VnniPackContext native{
            .raw_bytes = nullptr, .N = 1, .K = 256, .blocks_per_row = 8,
            .payload_bytes = format.payload_bytes, .payload_array = payload.data(),
            .scales_array = scales.data(), .mins_array = secondary.data(),
            .emins_array = emins.data(),
        };
        for (int block = 0; block < 8; ++block)
            source->packVnniBlock(native, 1, 0, block);
        for (int block = 0; block < 8; ++block)
        {
            // Live column zero holds the exact source payload at its exact width.
            std::array<std::uint8_t, 16> coded_payload{};
            compactColumnPayload(packed.blockUnit(0, block), packed.codebook_id, 0, coded_payload.data());
            sb::restoreCodedPayload(packed.codebook_id, coded_payload.data());
            for (int byte = 0; byte < format.payload_bytes; ++byte)
                EXPECT_EQ(coded_payload[byte], payload[block * format.payload_bytes + byte]);
            // The codec reconstructs the exact legacy per-block staged words.
            const auto meta = packed.codedBlockMetadata(0, block, 0);
            EXPECT_EQ(canonicalZero(meta.primary), canonicalZero(scales[block]));
            EXPECT_EQ(canonicalZero(meta.secondary), canonicalZero(secondary[block]));
            if (format.codebook_id == 10)
            {
                const std::uint32_t expect_emin =
                    static_cast<std::uint32_t>(canonicalZero(static_cast<std::uint16_t>(emins[block]))) |
                    (static_cast<std::uint32_t>(canonicalZero(static_cast<std::uint16_t>(emins[block] >> 16))) << 16);
                EXPECT_EQ(meta.emin, expect_emin);
            }
            else
                EXPECT_EQ(meta.emin, 0u);
            // Padded columns (single live column) are benign zero words.
            for (int column = 1; column < 64; ++column)
            {
                std::array<std::uint8_t, 16> padded_payload{};
                compactColumnPayload(packed.blockUnit(0, block), packed.codebook_id, column, padded_payload.data());
                EXPECT_EQ(padded_payload, (std::array<std::uint8_t, 16>{}));
                const auto pad = packed.codedBlockMetadata(0, block, column);
                EXPECT_EQ(pad.primary, 0u);
                EXPECT_EQ(pad.secondary, 0u);
                EXPECT_EQ(pad.emin, 0u);
            }
        }
    }
    EXPECT_EQ(covered, 8u); // Q3_K, Q2_K, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M
}

TEST(Test__NativeQuantisedFormatInfo, SourceIdentitiesAreExhaustiveUniqueAndCanonical)
{
    ASSERT_EQ(native_quantised_formats::kAllSourceFormats.size(), 23u);
    ASSERT_EQ(native_quantised_formats::kAllSourceFormats.size(), kExpectations.size());

    for (size_t i = 0; i < native_quantised_formats::kAllSourceFormats.size(); ++i)
    {
        const NativeQuantisedSourceFormat &entry =
            native_quantised_formats::kAllSourceFormats[i];
        ASSERT_NE(entry.metadata, nullptr) << entry.quant_type;
        EXPECT_EQ(
            native_quantised_formats::forQuantType(entry.quant_type),
            entry.metadata)
            << entry.quant_type;
        EXPECT_EQ(
            native_quantised_formats::forSourceIdentity(
                entry.metadata->codebook_id,
                entry.metadata->is_superblock),
            entry.metadata)
            << entry.quant_type;

        // Q8_1/Q8_K share the Q8_0 arithmetic policy; MXFP4 shares IQ4_NL's.
        const uint8_t expected_device_codebook =
            entry.metadata->codebook_id == 20 ||
                    entry.metadata->codebook_id == 21
                ? static_cast<uint8_t>(19)
            : entry.metadata->codebook_id == kNativeQuantisedMXFP4Codebook
                ? static_cast<uint8_t>(4)
                : entry.metadata->codebook_id;
        EXPECT_EQ(
            canonicalDeviceVnniCodebookId(entry.metadata->codebook_id),
            expected_device_codebook)
            << entry.quant_type;

        for (size_t j = i + 1;
             j < native_quantised_formats::kAllSourceFormats.size();
             ++j)
        {
            const NativeQuantisedSourceFormat &other =
                native_quantised_formats::kAllSourceFormats[j];
            ASSERT_NE(other.metadata, nullptr) << other.quant_type;
            EXPECT_FALSE(
                entry.metadata->codebook_id == other.metadata->codebook_id &&
                entry.metadata->is_superblock == other.metadata->is_superblock)
                << entry.quant_type << " and " << other.quant_type
                << " have an ambiguous migration identity";
        }
    }
}

TEST(Test__NativeQuantisedFormatInfo, TensorMetadataMatchesPerfSweepCodebookIds)
{
    for (const auto &expected : kExpectations)
    {
        auto tensor = expected.create();
        ASSERT_NE(tensor, nullptr) << expected.name;

        const auto *unpackable = dynamic_cast<const IINT8Unpackable *>(tensor.get());
        ASSERT_NE(unpackable, nullptr) << expected.name << " must expose IINT8Unpackable";

        const NativeQuantisedFormatInfo *info = unpackable->vnniFormatInfo();
        ASSERT_NE(info, nullptr) << expected.name << " must expose NativeQuantisedFormatInfo";

        EXPECT_EQ(info->codebook_id, expected.codebook_id) << expected.name;
        EXPECT_EQ(info->payload_bytes, expected.payload_bytes) << expected.name;
        EXPECT_EQ(info->is_asymmetric, expected.is_asymmetric) << expected.name;
        EXPECT_EQ(info->is_superblock, expected.is_superblock) << expected.name;
        EXPECT_EQ(info->has_emins, expected.has_emins) << expected.name;
        EXPECT_EQ(
            info,
            native_quantised_formats::forQuantType(expected.name))
            << expected.name
            << " tensor metadata and planner catalog must be one object";
    }
}

TEST(Test__NativeQuantisedFormatInfo, PackedRegionSizingMatchesCanonicalMetadata)
{
    constexpr size_t rows = 17;
    constexpr size_t columns = 256;

    for (const auto &expected : kExpectations)
    {
        SCOPED_TRACE(expected.name);
        const NativeQuantisedFormatInfo *format =
            native_quantised_formats::forQuantType(expected.name);
        ASSERT_NE(format, nullptr);

        const NativeQuantisedPackedRegionSizes regions =
            nativeQuantisedPackedRegionSizes(rows, columns, *format);
        const size_t blocks = rows * columns / 32;
        EXPECT_EQ(
            regions.payload_bytes,
            blocks * static_cast<size_t>(expected.payload_bytes));
        // Primary plane width follows the physical codebook (1 B for native MXFP4).
        EXPECT_EQ(regions.scales_bytes,
                  blocks * nativeQuantisedScalePlaneBytes(canonicalDeviceVnniCodebookId(*format)));
        EXPECT_EQ(
            regions.mins_bytes,
            (expected.is_asymmetric || expected.name == "IQ4_XS" || expected.name == "IQ3_S")
                ? blocks * sizeof(uint16_t)
                : 0);
        EXPECT_EQ(
            regions.emins_bytes,
            expected.has_emins
                ? blocks * sizeof(uint32_t)
                : 0);
    }
}

TEST(Test__NativeQuantisedFormatInfo, ReusableAllocationMatchesCanonicalFormatForEverySource)
{
    for (const auto &expected : kExpectations)
    {
        SCOPED_TRACE(expected.name);
        const NativeQuantisedFormatInfo *source =
            native_quantised_formats::forQuantType(expected.name);
        ASSERT_NE(source, nullptr);

        const auto allocation = reusableDeviceVnniAllocationFormat(*source);
        EXPECT_EQ(allocation.payload_bytes_per_block, expected.payload_bytes);
        EXPECT_EQ(allocation.has_mins, source->is_asymmetric || expected.name == "IQ4_XS" || expected.name == "IQ3_S");
        EXPECT_EQ(allocation.has_emins, source->has_emins);
        EXPECT_FALSE(deviceVnniExecutionCompatibleWithSource(*source, 23));
    }
}

/**
 * @test Every physical decoder a source format can reach is publishable.
 *
 * The descriptor validator keeps its own numeric inventory for device code.
 * Each canonical and migration-stable physical codebook must be supported and
 * must agree with the canonical secondary-plane presence; otherwise MoE
 * publication silently rejects an otherwise implemented format.
 */
TEST(Test__NativeQuantisedFormatInfo, DescriptorValidationCoversEveryReachablePhysicalDecoder)
{
    for (const NativeQuantisedSourceFormat &entry : native_quantised_formats::kAllSourceFormats)
    {
        SCOPED_TRACE(entry.quant_type);
        const auto canonical = canonicalDeviceVnniFormat(*entry.metadata);
        EXPECT_TRUE(NativeQuantisedDescriptorValidation::supported(canonical.codebook_id));
        EXPECT_EQ(NativeQuantisedDescriptorValidation::secondary(canonical.codebook_id), canonical.is_asymmetric);
    }
}

/**
 * @test Shared publication validation authenticates the metadata layout byte.
 *
 * A descriptor claiming superblock-coded metadata is publishable only for a
 * codable physical codebook and a layout byte with no reserved bits; a
 * per-block descriptor must carry no phase or code bit shift. Coded matrices
 * need their superblock plane and never an emins plane.
 */
TEST(Test__NativeQuantisedFormatInfo, DescriptorValidationAuthenticatesMetadataLayout)
{
    static std::uint8_t payload[4], scales[4], mins[4], emins[4];
    const auto descriptor = [&](std::uint8_t codebook, std::uint8_t layout, bool with_mins, bool with_emins) {
        DeviceNativeQuantisedMatrixDesc d{};
        d.payload = payload;
        d.scales = scales;
        d.mins = with_mins ? mins : nullptr;
        d.emins = with_emins ? emins : nullptr;
        d.n = 64;
        d.k = 256;
        d.blocks_per_row = 8;
        d.codebook_id = codebook;
        d.metadata_layout = layout;
        return d;
    };
    const auto coded = nativeQuantisedMetadataLayout(NativeQuantisedMetadataRepresentation::SuperblockCoded, 3, 5);
    // Codable formats: coded with a superblock plane and no emins.
    for (const std::uint8_t cb : {5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24})
    {
        SCOPED_TRACE(int(cb));
        EXPECT_TRUE(NativeQuantisedDescriptorValidation::publishable(descriptor(cb, coded, true, false)));
        EXPECT_FALSE(NativeQuantisedDescriptorValidation::publishable(descriptor(cb, coded, false, false)));
        EXPECT_FALSE(NativeQuantisedDescriptorValidation::publishable(descriptor(cb, coded, true, true)));
        // Reserved bit 6 is never valid.
        EXPECT_FALSE(NativeQuantisedDescriptorValidation::publishable(
            descriptor(cb, static_cast<std::uint8_t>(coded | 0x40u), true, false)));
    }
    // Non-codable physical codebooks reject a coded layout even with complete planes.
    for (const std::uint8_t cb : {0, 4, 6, 19, 23, 25, 26})
    {
        SCOPED_TRACE(int(cb));
        EXPECT_FALSE(NativeQuantisedDescriptorValidation::publishable(descriptor(cb, 0x80u, true, false)));
        EXPECT_FALSE(NativeQuantisedDescriptorValidation::publishable(descriptor(cb, coded, true, true)));
    }
    // A per-block descriptor must not carry a phase or bit shift.
    EXPECT_TRUE(NativeQuantisedDescriptorValidation::publishable(descriptor(10, 0u, true, true)));
    EXPECT_FALSE(NativeQuantisedDescriptorValidation::publishable(descriptor(10, 0x03u, true, true)));
    EXPECT_FALSE(NativeQuantisedDescriptorValidation::publishable(descriptor(10, 0x08u, true, true)));
}

TEST(Test__NativeQuantisedFormatInfo, RuntimeCaptureEnvelopeCoversEveryTierRepresentation)
{
    for (const NativeQuantisedSourceFormat &entry :
         native_quantised_formats::kAllSourceFormats)
    {
        SCOPED_TRACE(entry.quant_type);
        ASSERT_NE(entry.metadata, nullptr);

        const NativeQuantisedFormatInfo &source = *entry.metadata;
        const uint8_t canonical_codebook =
            canonicalDeviceVnniCodebookId(source);
        const NativeQuantisedSourceIdentity source_identity{
            .codebook_id = source.codebook_id,
            .is_superblock = source.is_superblock,
            .present = true,
        };
        const uint32_t expected_policy_mask =
            nativeQuantisedCodebookMaskBit(canonicalDeviceVnniCodebookId(source.codebook_id));
        const uint32_t expected_runtime_mask =
            nativeQuantisedCodebookMaskBit(canonical_codebook);

        NativeQuantisedExecutionFormatEnvelope immutable_envelope;
        ASSERT_TRUE(addNativeQuantisedExecutionFormat(
            immutable_envelope,
            canonical_codebook,
            source_identity,
            false));
        EXPECT_EQ(
            immutable_envelope.execution_codebook_mask,
            nativeQuantisedCodebookMaskBit(canonical_codebook));
        EXPECT_EQ(
            immutable_envelope.policy_codebook_mask,
            expected_policy_mask);

        NativeQuantisedExecutionFormatEnvelope compact_runtime_envelope;
        ASSERT_TRUE(addNativeQuantisedExecutionFormat(
            compact_runtime_envelope,
            canonical_codebook,
            source_identity,
            true));
        EXPECT_EQ(
            compact_runtime_envelope.execution_codebook_mask,
            expected_runtime_mask);
        EXPECT_EQ(
            compact_runtime_envelope.policy_codebook_mask,
            expected_policy_mask);

        NativeQuantisedExecutionFormatEnvelope retired_decoder;
        EXPECT_FALSE(addNativeQuantisedExecutionFormat(retired_decoder, 23, source_identity, true));
    }
}

TEST(Test__NativeQuantisedFormatInfo, MutableEnvelopeRequiresAuthenticatedSourceIdentity)
{
    NativeQuantisedExecutionFormatEnvelope envelope;
    EXPECT_FALSE(addNativeQuantisedExecutionFormat(
        envelope,
        native_quantised_formats::Q5_K.codebook_id,
        NativeQuantisedSourceIdentity{},
        true));
    EXPECT_FALSE(envelope.valid());

    EXPECT_TRUE(addNativeQuantisedExecutionFormat(
        envelope,
        native_quantised_formats::Q5_K.codebook_id,
        NativeQuantisedSourceIdentity{},
        false));
    EXPECT_TRUE(envelope.valid());
}

/** @brief Tuple source, physical decoder and arithmetic policy are three explicit identities. */
TEST(Test__NativeQuantisedFormatInfo, IQ4XSSourceTupleMappingAndCapacityAreExact)
{
    using namespace cpu::native_quantised;
    using namespace native_quantised_iq4xs_scale;
    const auto &xs = native_quantised_formats::IQ4_XS;
    const auto &nl = native_quantised_formats::IQ4_NL;
    EXPECT_EQ(xs.codebook_id, 4); EXPECT_FALSE(xs.is_asymmetric);
    EXPECT_EQ(canonicalDeviceVnniCodebookId(xs), 24);
    EXPECT_EQ(canonicalDeviceVnniCodebookId(nl), 4);
    EXPECT_EQ(canonicalDeviceVnniCodebookId(xs.codebook_id), 4);
    EXPECT_TRUE(canonicalDeviceVnniFormat(xs).is_asymmetric);
    EXPECT_FALSE(canonicalDeviceVnniFormat(nl).is_asymmetric);
    EXPECT_FALSE(deviceVnniExecutionCompatibleWithSource(xs, 4));
    EXPECT_TRUE(deviceVnniExecutionCompatibleWithSource(xs, 19)); // Explicit normalized metadata, not native preparation.
    EXPECT_FALSE(deviceVnniExecutionCompatibleWithSource(nl, 24));
    EXPECT_TRUE(deviceVnniExecutionCompatibleWithSource(xs, 24));
    EXPECT_TRUE(areNativeQuantisedGateUpCodebooksCompatible(4, 24));
    EXPECT_TRUE(areNativeQuantisedGateUpCodebooksCompatible(24, 4));
    EXPECT_FALSE(areNativeQuantisedGateUpCodebooksCompatible(24, 5));
    EXPECT_TRUE(areNativeQuantisedGateUpCodebooksCompatible(13, 15));  // IQ2_S / IQ2_XXS (e.g. UD-IQ1_S layer 18)
    EXPECT_TRUE(areNativeQuantisedGateUpCodebooksCompatible(15, 13));
    EXPECT_FALSE(areNativeQuantisedGateUpCodebooksCompatible(13, 14));
    EXPECT_FALSE(areNativeQuantisedGateUpCodebooksCompatible(15, 14));
    EXPECT_FALSE(areNativeQuantisedGateUpCodebooksCompatible(13, 5));
    EXPECT_FALSE(areNativeQuantisedGateUpCodebooksCompatible(15, 19));
    EXPECT_EQ(preparedEncodingForSource(xs), CPUNativeQuantisedEncoding::NibbleLUTSourceScale);
    EXPECT_EQ(preparedEncodingForSource(nl), CPUNativeQuantisedEncoding::NibbleLUT);
    const auto xs_geometry = preparedBlockGeometry(preparedEncodingForSource(xs), xs.is_asymmetric, xs.codebook_id, 8);
    EXPECT_EQ(xs_geometry.block_stride, 64 * 16 + 48); // Nibble payload and six-bit codes.
    EXPECT_EQ(xs_geometry.header_bytes, 64 * 2);
    EXPECT_EQ(preparedFootprintForFormat(xs).weight_bytes_per_n_chunk_k_block, xs_geometry.rowBytes() / 8);
    EXPECT_EQ(preparedFootprintForFormat(nl).weight_bytes_per_n_chunk_k_block, 1152);
    EXPECT_EQ(nativeQuantisedPackedRegionSizes(17, 288, xs).logicalBytes(), 17u * 9u * 20u);
    EXPECT_EQ(nativeQuantisedPackedRegionSizes(17, 288, nl).logicalBytes(), 17u * 9u * 18u);
    for (unsigned value = 0; value < 64; ++value)
    {
        const auto raw = encodeSourceCoefficient(static_cast<uint8_t>(value));
        EXPECT_EQ(raw, value); EXPECT_TRUE(valid(raw));
        EXPECT_EQ(coefficient(raw), static_cast<int>(value) - 32);
        EXPECT_FALSE(valid(raw | 0x40u)); EXPECT_FALSE(valid(raw | 0x8000u));
    }
    NativeQuantisedExecutionFormatEnvelope envelope;
    EXPECT_FALSE(addNativeQuantisedExecutionFormat(envelope, 24, {}, false));
    EXPECT_FALSE(addNativeQuantisedExecutionFormat(envelope, 4, {4, true, true}, true));
    ASSERT_TRUE(addNativeQuantisedExecutionFormat(envelope, 24, {4, true, true}, true));
    EXPECT_EQ(envelope.execution_codebook_mask, uint32_t{1} << 24);
    EXPECT_EQ(envelope.policy_codebook_mask, uint32_t{1} << 4);
}

/** @brief Verify Q2_0 (GGML type 42, codebook 26) exact block layout, dequantization, and VNNI packing. */
TEST(Test__NativeQuantisedFormatInfo, Q2_0ExactDequantAndVnniPackMatchesReference)
{
    static_assert(sizeof(Q2_0Block) == 18u);
    static_assert(Q2_0Block::BLOCK_SIZE == 64u);
    const auto &info = native_quantised_formats::Q2_0;
    EXPECT_EQ(info.codebook_id, kNativeQuantisedQ2_0Codebook);
    EXPECT_EQ(info.payload_bytes, 8);
    EXPECT_FALSE(info.is_asymmetric);
    EXPECT_FALSE(info.is_superblock);
    EXPECT_EQ(nativeQuantisedSourceBlockElements(info), 64u);
    EXPECT_EQ(nativeQuantisedPreparedCutElements(info), 32u);
    for (const auto &entry : native_quantised_formats::kAllSourceFormats)
    {
        if (entry.metadata->codebook_id == kNativeQuantisedQ2_0Codebook)
            EXPECT_EQ(nativeQuantisedPreparedCutElements(*entry.metadata), 32u);
        else
            EXPECT_EQ(nativeQuantisedPreparedCutElements(*entry.metadata),
                      nativeQuantisedSourceBlockElements(*entry.metadata));
    }

    // Exhaustively check all 256 byte values (all 4^4 2-bit tuples) across both halves of a 64-element block.
    std::vector<uint8_t> raw(4u * sizeof(Q2_0Block));
    auto *blocks = reinterpret_cast<Q2_0Block *>(raw.data());
    for (int b = 0; b < 4; ++b)
    {
        blocks[b].d = fp32_to_fp16(0.25f * static_cast<float>(b + 1));
        for (int j = 0; j < 16; ++j)
            blocks[b].qs[j] = static_cast<uint8_t>((b * 64 + j * 4 + (j & 3)) & 0xFF);
    }

    auto tensor = std::make_unique<Q2_0Tensor>(std::vector<size_t>{1, 256}, raw);
    std::vector<float> fp32(256, 0.0f);
    tensor->to_fp32(fp32.data());

    for (int b = 0; b < 4; ++b)
    {
        const float d = fp16_to_fp32(blocks[b].d);
        for (int j = 0; j < 64; ++j)
        {
            const uint8_t q = (blocks[b].qs[j / 4] >> ((j % 4) * 2)) & 0x03u;
            const float expected = static_cast<float>(static_cast<int>(q) - 1) * d;
            EXPECT_FLOAT_EQ(fp32[b * 64 + j], expected) << "block=" << b << " j=" << j;
        }
    }

    std::array<uint8_t, 8 * 8> payload{};
    std::array<uint16_t, 8> scales{};
    VnniPackContext ctx{
        .raw_bytes = nullptr, .N = 1, .K = 256,
        .blocks_per_row = 8, .payload_bytes = 8,
        .payload_array = payload.data(), .scales_array = scales.data(),
        .mins_array = nullptr, .emins_array = nullptr,
    };
    for (int blk = 0; blk < 8; ++blk)
        tensor->packVnniBlock(ctx, 0, 0, blk);

    for (int blk = 0; blk < 8; ++blk)
    {
        const int src_blk = blk / 2;
        const int half = blk & 1;
        EXPECT_EQ(scales[blk], blocks[src_blk].d);
        EXPECT_EQ(std::memcmp(payload.data() + blk * 8, blocks[src_blk].qs + half * 8, 8), 0);
        std::array<int8_t, 32> decoded{};
        cpu::native_quantised::decode_native_block(
            kNativeQuantisedQ2_0Codebook, payload.data() + blk * 8, decoded.data());
        for (int i = 0; i < 32; ++i)
        {
            const int j = half * 32 + i;
            const int expected_q = static_cast<int>((blocks[src_blk].qs[j / 4] >> ((j % 4) * 2)) & 0x03u) - 1;
            EXPECT_EQ(decoded[i], expected_q) << "blk=" << blk << " i=" << i;
        }
    }
}
