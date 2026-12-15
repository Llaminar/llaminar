/**
 * @file Test__TensorByteSize.cpp
 * @brief Unit tests verifying size_bytes() implementation for all tensor types
 * @author David Sanftenberg
 * @date 2026-01-20
 *
 * This test file verifies that each tensor type in the Llaminar V2 codebase properly
 * implements the byte_size() method via the public size_bytes() interface.
 * This is critical because the base class TensorBase::byte_size() throws an
 * exception if not overridden, which causes GPU transfer failures.
 *
 * Tests cover:
 * - Every native source format and nested borrowed views in TensorClasses.h
 * - Independent row-block strides for ragged K without decoding or GPU storage
 * - Verification that size_bytes() doesn't throw
 * - Verification that size_bytes() matches expected calculations
 * - For block-quantized tensors: size_bytes matches num_blocks * sizeof(BlockType)
 */

#include <gtest/gtest.h>
#include <memory>
#include <vector>

#include "tensors/TensorClasses.h"
#include "tensors/TensorFactory.h"
#include "../../utils/QuantizedVerifierFormats.h"
#include <array>
#include <type_traits>
#include <cstring>

using namespace llaminar2;

TEST(NativeTensorExtent, AllExpertFormatsRetainExactNestedViewExtents)
{
    auto formats = test::quantizedVerifierFormats();
    formats.push_back({"FP32", TensorType::FP32, 0, false, 0,
        [](const auto &shape, uint32_t seed) { return test::TestTensorFactory::createFP32Random(shape, seed); }});
    formats.push_back({"FP16", TensorType::FP16, 0, false, 0,
        [](const auto &shape, uint32_t seed) { return test::TestTensorFactory::createFP16Random(shape, seed); }});
    formats.push_back({"BF16", TensorType::BF16, 0, false, 0,
        [](const auto &shape, uint32_t seed) { return test::TestTensorFactory::createBF16Random(shape, seed); }});
    for (const auto &format : formats)
        for (size_t width : {256u, 512u})
        {
            SCOPED_TRACE(format.label);
            std::shared_ptr<TensorBase> parent = format.create({12, width}, 971);
            const size_t row_bytes = parent->size_bytes() / 12;
            const auto *data = static_cast<const uint8_t *>(parent->raw_data());
            const std::vector<uint8_t> expected(data + 3 * row_bytes, data + 5 * row_bytes);
            auto view = parent->create_view({6, width}, 2 * width);
            auto nested = view->create_view({2, width}, width);
            EXPECT_EQ(view->size_bytes(), 6 * row_bytes);
            EXPECT_EQ(nested->size_bytes(), 2 * row_bytes);
            EXPECT_EQ(nested->native_type(), format.tensor_type);
            // The logical extent and its address must remain valid after both
            // caller-held ancestors retire; a view allocates no source bytes.
            parent.reset();
            view.reset();
            EXPECT_EQ(nested->size_bytes(), expected.size());
            EXPECT_EQ(std::memcmp(nested->raw_data(), expected.data(), expected.size()), 0);
        }
}

TEST(NativeTensorExtent, CheckedGeometryRejectsOverflowWithoutAllocation)
{
    const std::array shape{size_t{256}, size_t{512}, size_t{8}};
    EXPECT_EQ(nativeTensorExtent<Q4_0Block>(shape), 256u * 512u * 8u / 32u * sizeof(Q4_0Block));
    const std::array too_many_elements{std::numeric_limits<size_t>::max(), size_t{2}};
    EXPECT_THROW(nativeTensorExtent<Q8_0Block>(too_many_elements), std::overflow_error);
    const std::array too_many_bytes{std::numeric_limits<size_t>::max()};
    EXPECT_THROW(nativeTensorExtent(too_many_bytes, 1, 2), std::overflow_error);
    EXPECT_THROW(nativeTensorExtent(shape, 0, 1), std::invalid_argument);
}

namespace
{
/**
 * @brief Prove raw source row strides without consulting the extent implementation.
 * @tparam Tensor Original block-quantized tensor class.
 * @tparam Block Original source ABI whose tail belongs to each row independently.
 * @param label Stable source-format name used in failure diagnostics.
 */
template<class Tensor, class Block>
void proveNativeRowViewExtent(const char *label)
{
    constexpr size_t rows = 12;
    for (const size_t columns : {1u, 31u, 32u, 33u, 255u, 256u, 257u, 288u})
    {
        SCOPED_TRACE(::testing::Message() << label << " K=" << columns);
        const auto prove_case = [&]()
        {
            // Independent small source-ABI arithmetic, never parent->size_bytes()
            // or the new production helper. Every row owns its own final block.
            const size_t blocks_per_row = columns / Block::BLOCK_SIZE +
                (columns % Block::BLOCK_SIZE != 0);
            const size_t row_bytes = blocks_per_row * sizeof(Block);
            std::vector<uint8_t> raw(rows * row_bytes);
            for (size_t i = 0; i < raw.size(); ++i)
                raw[i] = static_cast<uint8_t>((i * 37u + i / row_bytes * 11u) & 255u);
            std::shared_ptr<std::vector<uint8_t>> mapped_bytes;
            std::shared_ptr<Tensor> parent;
            if constexpr (std::is_same_v<Tensor, Q5_0Tensor> ||
                          std::is_same_v<Tensor, Q5_1Tensor>)
            {
                // These two owning constructors require exactly a flattened block
                // count. Their existing explicit mapped-source API admits complete
                // row-padded storage. Keep its owner visibly alive through every
                // descendant read: current mapped-root views do not retain it.
                mapped_bytes = std::make_shared<std::vector<uint8_t>>(raw);
                parent = std::make_shared<Tensor>(std::vector<size_t>{rows, columns},
                    mapped_bytes->data(), mapped_bytes->size(), mapped_bytes);
            }
            else
            {
                // All other source constructors admit these independent row bytes;
                // IQ4_NL and Q8_1 explicitly require the per-row padded count.
                parent = std::make_shared<Tensor>(
                    std::vector<size_t>{rows, columns}, raw);
            }
            const auto *root = static_cast<const uint8_t *>(parent->raw_data());
            ASSERT_NE(root, nullptr);
            auto view = parent->create_view({8, columns}, 2 * columns);
            auto nested = view->create_view({5, columns}, columns);
            EXPECT_EQ(view->size_bytes(), 8 * row_bytes);
            EXPECT_EQ(nested->size_bytes(), 5 * row_bytes);
            EXPECT_EQ(static_cast<const uint8_t *>(view->raw_data()), root + 2 * row_bytes);
            EXPECT_EQ(static_cast<const uint8_t *>(nested->raw_data()), root + 3 * row_bytes);
            const std::vector<uint8_t> expected(raw.begin() + 3 * row_bytes,
                                                raw.begin() + 8 * row_bytes);
            if constexpr (std::is_same_v<Tensor, Q3_KTensor>)
            {
                // Q3_K's declared view API requires positive N. Preserve that
                // rejection instead of broadening production merely for this test.
                EXPECT_THROW(parent->create_view({0, columns}, rows * columns),
                             std::invalid_argument);
            }
            else
            {
                auto empty = parent->create_view({0, columns}, rows * columns);
                EXPECT_EQ(empty->size_bytes(), 0u);
            }
            parent.reset();
            view.reset();
            EXPECT_EQ(nested->size_bytes(), expected.size());
            EXPECT_EQ(std::memcmp(nested->raw_data(), expected.data(), expected.size()), 0);
        };
        // A format-specific rejection must not hide the rest of this sweep.
        EXPECT_NO_THROW(prove_case());
    }
}
} // namespace

/** @test Every source format retains each row's padded block through nested views. */
TEST(NativeTensorExtent, RowPaddedAllFormatsNestedViewsKeepIndependentSourceStrides)
{
    ASSERT_EQ(native_quantised_formats::kAllSourceFormats.size(), 23u);
    proveNativeRowViewExtent<Q4_0Tensor, Q4_0Block>("Q4_0");
    proveNativeRowViewExtent<IQ4_NLTensor, IQ4_NLBlock>("IQ4_NL");
    proveNativeRowViewExtent<IQ4_XSTensor, IQ4_XSBlock>("IQ4_XS");
    proveNativeRowViewExtent<Q4_1Tensor, Q4_1Block>("Q4_1");
    proveNativeRowViewExtent<Q4_KTensor, Q4_KBlock>("Q4_K");
    proveNativeRowViewExtent<Q5_0Tensor, Q5_0Block>("Q5_0");
    proveNativeRowViewExtent<Q5_1Tensor, Q5_1Block>("Q5_1");
    proveNativeRowViewExtent<Q5_KTensor, Q5_KBlock>("Q5_K");
    proveNativeRowViewExtent<Q6_KTensor, Q6_KBlock>("Q6_K");
    proveNativeRowViewExtent<Q3_KTensor, Q3_KBlock>("Q3_K");
    proveNativeRowViewExtent<Q2_KTensor, Q2_KBlock>("Q2_K");
    proveNativeRowViewExtent<IQ3_STensor, IQ3_SBlock>("IQ3_S");
    proveNativeRowViewExtent<IQ3_XXSTensor, IQ3_XXSBlock>("IQ3_XXS");
    proveNativeRowViewExtent<IQ2_STensor, IQ2_SBlock>("IQ2_S");
    proveNativeRowViewExtent<IQ2_XSTensor, IQ2_XSBlock>("IQ2_XS");
    proveNativeRowViewExtent<IQ2_XXSTensor, IQ2_XXSBlock>("IQ2_XXS");
    proveNativeRowViewExtent<IQ1_STensor, IQ1_SBlock>("IQ1_S");
    proveNativeRowViewExtent<IQ1_MTensor, IQ1_MBlock>("IQ1_M");
    proveNativeRowViewExtent<Q8_0Tensor, Q8_0Block>("Q8_0");
    proveNativeRowViewExtent<Q8_1Tensor, Q8_1Block>("Q8_1");
    proveNativeRowViewExtent<Q8_KTensor, Q8_KBlock>("Q8_K");
    proveNativeRowViewExtent<MXFP4Tensor, MXFP4Block>("MXFP4");
    proveNativeRowViewExtent<Q2_0Tensor, Q2_0Block>("Q2_0");
}

/** @test Q4_0 reports authoritative owned/mmap bytes and complete borrowed rows. */
TEST(NativeTensorExtent, Q4OwnedAndMappedRowStorageRetainsAuthoritativeBytes)
{
    constexpr size_t rows = 4, columns = 33;
    const size_t expected_bytes = rows * 2 * sizeof(Q4_0Block);
    std::vector<uint8_t> raw(expected_bytes, 0);
    auto owner = std::make_shared<Q4_0Tensor>(std::vector<size_t>{rows, columns}, raw);
    EXPECT_EQ(owner->size_bytes(), expected_bytes);
    auto view = owner->create_view({2, columns}, columns);
    EXPECT_EQ(view->size_bytes(), 2 * 2 * sizeof(Q4_0Block));
    // The public zero-copy constructor's explicit source extent is its
    // authority, independent of an empty owning vector. No actual mapping or
    // GPU allocation is needed to test that tensor storage interface.
    auto storage = std::make_shared<std::vector<uint8_t>>(raw);
    Q4_0Tensor mapped(std::vector<size_t>{rows, columns}, storage->data(),
                     storage->size(), storage);
    EXPECT_EQ(mapped.size_bytes(), expected_bytes);
    EXPECT_EQ(std::memcmp(mapped.raw_data(), raw.data(), expected_bytes), 0);
}


/** @test Explicit row geometry rejects overflow and leaves non-matrix rules alone. */
TEST(NativeTensorExtent, ExplicitMatrixExtentIsCheckedAndDoesNotInferOtherAxes)
{
    const size_t maximum = std::numeric_limits<size_t>::max();
    EXPECT_EQ(nativeMatrixExtent<IQ2_SBlock>(2561, 288), 420004u);
    EXPECT_EQ(nativeMatrixExtent<Q4_0Block>(4, 33), 8u * sizeof(Q4_0Block));
    EXPECT_EQ(nativeMatrixExtent<IQ2_SBlock>(0, maximum), 0u);
    EXPECT_EQ(nativeMatrixExtent<IQ2_SBlock>(maximum, 0), 0u);
    EXPECT_EQ(nativeMatrixExtent(1, maximum, maximum, 1), 1u);
    EXPECT_EQ(nativeMatrixExtent(maximum, 1, 1, 1), maximum);
    EXPECT_THROW(nativeMatrixExtent(0, 0, 0, 1), std::invalid_argument);
    EXPECT_THROW(nativeMatrixExtent(0, 0, 1, 0), std::invalid_argument);
    EXPECT_THROW(nativeMatrixExtent(maximum, 2, maximum, 1), std::overflow_error);
    EXPECT_THROW(nativeMatrixExtent(1, maximum, 1, 2), std::overflow_error);
    EXPECT_THROW(nativeMatrixExtent(maximum / 2 + 1, 1, 32, 2), std::overflow_error);
    const std::array expert_shape{size_t{288}, size_t{5}, size_t{3}};
    // No axis inference is added to the existing flattened helper or its
    // callers for 1-D/3-D storage. Explicit matrix rows are a separate API.
    const size_t flat_blocks = (288u * 5u * 3u + 255u) / 256u;
    EXPECT_EQ(nativeTensorExtent<IQ2_SBlock>(expert_shape), flat_blocks * sizeof(IQ2_SBlock));
    const std::span<const size_t> empty_shape;
    EXPECT_EQ(nativeTensorExtent<IQ2_SBlock>(empty_shape), 0u);
}

// ============================================================================
// Test Fixture
// ============================================================================

class Test__TensorByteSize : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Clean state for each test
    }

    void TearDown() override
    {
        // Cleanup if needed
    }
};

// ============================================================================
// Simple Format Tensors (element-based byte_size)
// ============================================================================

/**
 * @brief FP32Tensor: 4 bytes per element
 * byte_size() returns element_count() * sizeof(float)
 */
TEST_F(Test__TensorByteSize, FP32Tensor_HasCorrectByteSize)
{
    // Create tensor with known dimensions: 32 rows x 64 cols = 2048 elements
    FP32Tensor tensor({32, 64});

    // Verify size_bytes() is implemented (doesn't throw)
    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // Verify byte_size is accurate: 2048 * 4 = 8192 bytes
    const size_t expected = 32 * 64 * sizeof(float);
    EXPECT_EQ(byte_size, expected);
    EXPECT_EQ(byte_size, 8192);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief FP16Tensor: 2 bytes per element
 * byte_size() returns element_count() * sizeof(uint16_t)
 */
TEST_F(Test__TensorByteSize, FP16Tensor_HasCorrectByteSize)
{
    // 4x4 matrix = 16 elements
    std::vector<uint16_t> data(16, 0x3C00); // FP16 for 1.0
    FP16Tensor tensor({4, 4}, data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 16 * 2 = 32 bytes
    const size_t expected = 16 * sizeof(uint16_t);
    EXPECT_EQ(byte_size, expected);
    EXPECT_EQ(byte_size, 32);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief BF16Tensor: 2 bytes per element
 * byte_size() returns element_count() * sizeof(uint16_t)
 */
TEST_F(Test__TensorByteSize, BF16Tensor_HasCorrectByteSize)
{
    // 8x8 matrix = 64 elements
    std::vector<uint16_t> data(64, 0x3F80); // BF16 for 1.0
    BF16Tensor tensor({8, 8}, data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 64 * 2 = 128 bytes
    const size_t expected = 64 * sizeof(uint16_t);
    EXPECT_EQ(byte_size, expected);
    EXPECT_EQ(byte_size, 128);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief INT8Tensor: 1 byte per element
 * byte_size() returns element_count() * sizeof(int8_t)
 */
TEST_F(Test__TensorByteSize, INT8Tensor_HasCorrectByteSize)
{
    // 16x32 matrix = 512 elements
    INT8Tensor tensor({16, 32});

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 512 * 1 = 512 bytes
    const size_t expected = 512 * sizeof(int8_t);
    EXPECT_EQ(byte_size, expected);
    EXPECT_EQ(byte_size, 512);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief INT32Tensor: 4 bytes per element
 * byte_size() returns element_count() * sizeof(int32_t)
 */
TEST_F(Test__TensorByteSize, INT32Tensor_HasCorrectByteSize)
{
    // 8x16 matrix = 128 elements
    INT32Tensor tensor({8, 16});

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 128 * 4 = 512 bytes
    const size_t expected = 128 * sizeof(int32_t);
    EXPECT_EQ(byte_size, expected);
    EXPECT_EQ(byte_size, 512);
    EXPECT_GT(byte_size, 0);
}

// ============================================================================
// Simple Block-Quantized Tensors (32 elements per block)
// ============================================================================

/**
 * @brief IQ4_NLTensor: 32 elements per block, 18 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ4_NLTensor_HasCorrectByteSize)
{
    // 4 rows x 64 cols = 256 elements = 8 blocks (64 cols / 32 elements per block = 2 blocks per row)
    const size_t rows = 4;
    const size_t cols = 64; // Must be multiple of 32
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ4_NLBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ4_NLBlock);

    // Create raw data buffer
    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ4_NLTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 8 blocks * 18 bytes = 144 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8 * 18);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q8_0Tensor: 32 elements per block, 34 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q8_0Tensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 64; // 2 blocks per row
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q8_0Block::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q8_0Block);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q8_0Tensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 8 blocks * 34 bytes = 272 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8 * 34);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q8_1Tensor: 32 elements per block, 36 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q8_1Tensor_HasCorrectByteSize)
{
    // For Q8_1Tensor, we use the shape-based constructor
    const size_t rows = 4;
    const size_t cols = 64; // 2 blocks per row
    Q8_1Tensor tensor({rows, cols});

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 8 blocks * 36 bytes = 288 bytes
    const size_t num_blocks = (rows * cols) / Q8_1Block::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q8_1Block);
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8 * 36);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q16_1Tensor: Variable block size (32, 64, or 128), default is 64
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q16_1Tensor_HasCorrectByteSize_Block64)
{
    // Use block size 64 (default): 4 rows x 64 cols = 256 elements = 4 blocks
    const size_t rows = 4;
    const size_t cols = 64; // 1 block per row with BLOCK_64
    Q16_1Tensor tensor({rows, cols}, Q16BlockSize::BLOCK_64);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 136 bytes (Q16_1Block_64) = 544 bytes
    const size_t num_blocks = (rows * cols) / static_cast<size_t>(Q16BlockSize::BLOCK_64);
    const size_t expected_bytes = num_blocks * sizeof(Q16_1Block_64);
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 136);
    EXPECT_GT(byte_size, 0);
}

TEST_F(Test__TensorByteSize, Q16_1Tensor_HasCorrectByteSize_Block32)
{
    // Use block size 32: 4 rows x 64 cols = 256 elements = 8 blocks
    const size_t rows = 4;
    const size_t cols = 64; // 2 blocks per row with BLOCK_32
    Q16_1Tensor tensor({rows, cols}, Q16BlockSize::BLOCK_32);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 8 blocks * 72 bytes (Q16_1Block) = 576 bytes
    const size_t num_blocks = (rows * cols) / static_cast<size_t>(Q16BlockSize::BLOCK_32);
    const size_t expected_bytes = num_blocks * sizeof(Q16_1Block);
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8 * 72);
    EXPECT_GT(byte_size, 0);
}

TEST_F(Test__TensorByteSize, Q16_1Tensor_HasCorrectByteSize_Block128)
{
    // Use block size 128: 4 rows x 128 cols = 512 elements = 4 blocks
    const size_t rows = 4;
    const size_t cols = 128; // 1 block per row with BLOCK_128
    Q16_1Tensor tensor({rows, cols}, Q16BlockSize::BLOCK_128);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 264 bytes (Q16_1Block_128) = 1056 bytes
    const size_t num_blocks = (rows * cols) / static_cast<size_t>(Q16BlockSize::BLOCK_128);
    const size_t expected_bytes = num_blocks * sizeof(Q16_1Block_128);
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 264);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q4_0Tensor: 32 elements per block, 18 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q4_0Tensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 64; // 2 blocks per row
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q4_0Block::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q4_0Block);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q4_0Tensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 8 blocks * 18 bytes = 144 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8 * 18);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q4_1Tensor: 32 elements per block, 20 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q4_1Tensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 64;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q4_1Block::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q4_1Block);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q4_1Tensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 8 blocks * 20 bytes = 160 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8 * 20);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q5_0Tensor: 32 elements per block, 22 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q5_0Tensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 64;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q5_0Block::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q5_0Block);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q5_0Tensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 8 blocks * 22 bytes = 176 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8 * 22);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q5_1Tensor: 32 elements per block, 24 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q5_1Tensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 64;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q5_1Block::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q5_1Block);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q5_1Tensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 8 blocks * 24 bytes = 192 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8 * 24);
    EXPECT_GT(byte_size, 0);
}

// ============================================================================
// K-Quant Formats (256 elements per super-block)
// ============================================================================

/**
 * @brief Q6_KTensor: 256 elements per super-block, 210 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q6_KTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256; // 1 super-block per row
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q6_KBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q6_KBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q6_KTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 210 bytes = 840 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 210);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q2_KTensor: 256 elements per super-block, 84 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q2_KTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q2_KBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q2_KBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q2_KTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 84 bytes = 336 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 84);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q5_KTensor: 256 elements per super-block, 176 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q5_KTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q5_KBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q5_KBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q5_KTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 176 bytes = 704 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 176);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q3_KTensor: 256 elements per super-block, 110 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q3_KTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q3_KBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q3_KBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q3_KTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 110 bytes = 440 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 110);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q4_KTensor: 256 elements per super-block, 144 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q4_KTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q4_KBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q4_KBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q4_KTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 144 bytes = 576 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 144);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief Q8_KTensor: 256 elements per super-block, 292 bytes per source block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, Q8_KTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / Q8_KBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(Q8_KBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    Q8_KTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 292 bytes = 1168 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 292);
    EXPECT_GT(byte_size, 0);
}

// ============================================================================
// IQ Formats (Importance Quantization, 256 elements per super-block)
// ============================================================================

/**
 * @brief IQ4_XSTensor: 256 elements per block, 136 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ4_XSTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ4_XSBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ4_XSBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ4_XSTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 136 bytes = 544 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 136);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief IQ2_XXSTensor: 256 elements per block, 66 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ2_XXSTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ2_XXSBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ2_XXSBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ2_XXSTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 66 bytes = 264 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 66);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief IQ2_XSTensor: 256 elements per block, 74 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ2_XSTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ2_XSBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ2_XSBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ2_XSTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 74 bytes = 296 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 74);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief IQ3_XXSTensor: 256 elements per block, 98 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ3_XXSTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ3_XXSBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ3_XXSBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ3_XXSTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 98 bytes = 392 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 98);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief IQ2_STensor: 256 elements per block, 82 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ2_STensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ2_SBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ2_SBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ2_STensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 82 bytes = 328 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 82);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief IQ3_STensor: 256 elements per block, 110 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ3_STensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ3_SBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ3_SBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ3_STensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 110 bytes = 440 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 110);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief IQ1_STensor: 256 elements per block, 50 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ1_STensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ1_SBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ1_SBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ1_STensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 50 bytes = 200 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 50);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief IQ1_MTensor: 256 elements per block, 56 bytes per block
 * byte_size() returns raw_data_.size()
 */
TEST_F(Test__TensorByteSize, IQ1_MTensor_HasCorrectByteSize)
{
    const size_t rows = 4;
    const size_t cols = 256;
    const size_t elements = rows * cols;
    const size_t num_blocks = elements / IQ1_MBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ1_MBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    IQ1_MTensor tensor({rows, cols}, raw_data);

    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = tensor.size_bytes());

    // 4 blocks * 56 bytes = 224 bytes
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 4 * 56);
    EXPECT_GT(byte_size, 0);
}

// ============================================================================
// Edge Cases and Consistency Tests
// ============================================================================

/**
 * @brief Verify size_bytes() returns non-zero for all tensor types
 *
 * This is a sanity check that size_bytes() never returns zero for valid tensors.
 */
TEST_F(Test__TensorByteSize, AllTensorsHaveNonZeroByteSize)
{
    // Simple tensors
    EXPECT_GT(FP32Tensor({4, 4}).size_bytes(), 0);

    std::vector<uint16_t> fp16_data(16, 0);
    EXPECT_GT(FP16Tensor({4, 4}, fp16_data).size_bytes(), 0);

    std::vector<uint16_t> bf16_data(16, 0);
    EXPECT_GT(BF16Tensor({4, 4}, bf16_data).size_bytes(), 0);

    EXPECT_GT(INT8Tensor({4, 4}).size_bytes(), 0);

    EXPECT_GT(INT32Tensor({4, 4}).size_bytes(), 0);

    // Block-quantized tensors (32 elements per block)
    std::vector<uint8_t> iq4_nl_data(2 * sizeof(IQ4_NLBlock), 0);
    EXPECT_GT(IQ4_NLTensor({1, 64}, iq4_nl_data).size_bytes(), 0);

    std::vector<uint8_t> q8_0_data(2 * sizeof(Q8_0Block), 0);
    EXPECT_GT(Q8_0Tensor({1, 64}, q8_0_data).size_bytes(), 0);

    EXPECT_GT(Q8_1Tensor({1, 64}).size_bytes(), 0);
    EXPECT_GT(Q16_1Tensor({1, 64}).size_bytes(), 0);

    std::vector<uint8_t> q4_0_data(2 * sizeof(Q4_0Block), 0);
    EXPECT_GT(Q4_0Tensor({1, 64}, q4_0_data).size_bytes(), 0);

    std::vector<uint8_t> q4_1_data(2 * sizeof(Q4_1Block), 0);
    EXPECT_GT(Q4_1Tensor({1, 64}, q4_1_data).size_bytes(), 0);

    std::vector<uint8_t> q5_0_data(2 * sizeof(Q5_0Block), 0);
    EXPECT_GT(Q5_0Tensor({1, 64}, q5_0_data).size_bytes(), 0);

    std::vector<uint8_t> q5_1_data(2 * sizeof(Q5_1Block), 0);
    EXPECT_GT(Q5_1Tensor({1, 64}, q5_1_data).size_bytes(), 0);

    // K-quant tensors (256 elements per super-block)
    std::vector<uint8_t> q6_k_data(sizeof(Q6_KBlock), 0);
    EXPECT_GT(Q6_KTensor({1, 256}, q6_k_data).size_bytes(), 0);

    std::vector<uint8_t> q2_k_data(sizeof(Q2_KBlock), 0);
    EXPECT_GT(Q2_KTensor({1, 256}, q2_k_data).size_bytes(), 0);

    std::vector<uint8_t> q3_k_data(sizeof(Q3_KBlock), 0);
    EXPECT_GT(Q3_KTensor({1, 256}, q3_k_data).size_bytes(), 0);

    std::vector<uint8_t> q4_k_data(sizeof(Q4_KBlock), 0);
    EXPECT_GT(Q4_KTensor({1, 256}, q4_k_data).size_bytes(), 0);

    std::vector<uint8_t> q5_k_data(sizeof(Q5_KBlock), 0);
    EXPECT_GT(Q5_KTensor({1, 256}, q5_k_data).size_bytes(), 0);

    std::vector<uint8_t> q8_k_data(sizeof(Q8_KBlock), 0);
    EXPECT_GT(Q8_KTensor({1, 256}, q8_k_data).size_bytes(), 0);

    // IQ tensors (256 elements per super-block)
    std::vector<uint8_t> iq4_xs_data(sizeof(IQ4_XSBlock), 0);
    EXPECT_GT(IQ4_XSTensor({1, 256}, iq4_xs_data).size_bytes(), 0);

    std::vector<uint8_t> iq2_xxs_data(sizeof(IQ2_XXSBlock), 0);
    EXPECT_GT(IQ2_XXSTensor({1, 256}, iq2_xxs_data).size_bytes(), 0);

    std::vector<uint8_t> iq2_xs_data(sizeof(IQ2_XSBlock), 0);
    EXPECT_GT(IQ2_XSTensor({1, 256}, iq2_xs_data).size_bytes(), 0);

    std::vector<uint8_t> iq3_xxs_data(sizeof(IQ3_XXSBlock), 0);
    EXPECT_GT(IQ3_XXSTensor({1, 256}, iq3_xxs_data).size_bytes(), 0);

    std::vector<uint8_t> iq2_s_data(sizeof(IQ2_SBlock), 0);
    EXPECT_GT(IQ2_STensor({1, 256}, iq2_s_data).size_bytes(), 0);

    std::vector<uint8_t> iq3_s_data(sizeof(IQ3_SBlock), 0);
    EXPECT_GT(IQ3_STensor({1, 256}, iq3_s_data).size_bytes(), 0);

    std::vector<uint8_t> iq1_s_data(sizeof(IQ1_SBlock), 0);
    EXPECT_GT(IQ1_STensor({1, 256}, iq1_s_data).size_bytes(), 0);

    std::vector<uint8_t> iq1_m_data(sizeof(IQ1_MBlock), 0);
    EXPECT_GT(IQ1_MTensor({1, 256}, iq1_m_data).size_bytes(), 0);
}

/**
 * @brief Verify block size static assertions match expected values
 *
 * This test verifies that the block size constants in BlockStructures.h
 * match the expected values used in the byte_size calculations.
 */
TEST_F(Test__TensorByteSize, BlockSizeStaticAssertions)
{
    // Simple block formats (32 elements per block)
    EXPECT_EQ(IQ4_NLBlock::BLOCK_SIZE, 32);
    EXPECT_EQ(Q8_0Block::BLOCK_SIZE, 32);
    EXPECT_EQ(Q8_1Block::BLOCK_SIZE, 32);
    EXPECT_EQ(Q16_1Block::BLOCK_SIZE, 32);
    EXPECT_EQ(Q4_0Block::BLOCK_SIZE, 32);
    EXPECT_EQ(Q4_1Block::BLOCK_SIZE, 32);
    EXPECT_EQ(Q5_0Block::BLOCK_SIZE, 32);
    EXPECT_EQ(Q5_1Block::BLOCK_SIZE, 32);

    // K-quant formats (256 elements per super-block)
    EXPECT_EQ(Q6_KBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(Q2_KBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(Q3_KBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(Q4_KBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(Q5_KBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(Q8_KBlock::BLOCK_SIZE, 256);

    // IQ formats (256 elements per super-block)
    EXPECT_EQ(IQ4_XSBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(IQ2_XXSBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(IQ2_XSBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(IQ3_XXSBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(IQ2_SBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(IQ3_SBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(IQ1_SBlock::BLOCK_SIZE, 256);
    EXPECT_EQ(IQ1_MBlock::BLOCK_SIZE, 256);

    // Q16_1 variable block sizes
    EXPECT_EQ(Q16_1Block_64::BLOCK_SIZE, 64);
    EXPECT_EQ(Q16_1Block_128::BLOCK_SIZE, 128);
}

/**
 * @brief Verify sizeof() for all block types matches expected values
 *
 * This ensures the packed structs have correct sizes for byte_size calculations.
 */
TEST_F(Test__TensorByteSize, BlockSizeofAssertions)
{
    // Simple block formats
    EXPECT_EQ(sizeof(IQ4_NLBlock), 18);
    EXPECT_EQ(sizeof(Q8_0Block), 34);
    EXPECT_EQ(sizeof(Q8_1Block), 36);
    EXPECT_EQ(sizeof(Q16_1Block), 72);
    EXPECT_EQ(sizeof(Q4_0Block), 18);
    EXPECT_EQ(sizeof(Q4_1Block), 20);
    EXPECT_EQ(sizeof(Q5_0Block), 22);
    EXPECT_EQ(sizeof(Q5_1Block), 24);

    // K-quant formats
    EXPECT_EQ(sizeof(Q6_KBlock), 210);
    EXPECT_EQ(sizeof(Q2_KBlock), 84);
    EXPECT_EQ(sizeof(Q3_KBlock), 110);
    EXPECT_EQ(sizeof(Q4_KBlock), 144);
    EXPECT_EQ(sizeof(Q5_KBlock), 176);
    EXPECT_EQ(sizeof(Q8_KBlock), 292);

    // IQ formats
    EXPECT_EQ(sizeof(IQ4_XSBlock), 136);
    EXPECT_EQ(sizeof(IQ2_XXSBlock), 66);
    EXPECT_EQ(sizeof(IQ2_XSBlock), 74);
    EXPECT_EQ(sizeof(IQ3_XXSBlock), 98);
    EXPECT_EQ(sizeof(IQ2_SBlock), 82);
    EXPECT_EQ(sizeof(IQ3_SBlock), 110);
    EXPECT_EQ(sizeof(IQ1_SBlock), 50);
    EXPECT_EQ(sizeof(IQ1_MBlock), 56);

    // Q16_1 variable block sizes
    EXPECT_EQ(sizeof(Q16_1Block_64), 136);
    EXPECT_EQ(sizeof(Q16_1Block_128), 264);
}
// ============================================================================
// TensorSlice (wrapper type) - delegates to inner tensor
// ============================================================================

#include "tensors/TensorSlice.h"

/**
 * @brief TensorSlice: delegates byte_size() to inner tensor
 * This test verifies TensorSlice correctly forwards size queries to the wrapped tensor.
 * Critical for GPU transfer of sharded weights.
 */
TEST_F(Test__TensorByteSize, TensorSlice_DelegatesToInner)
{
    // Create an inner FP32 tensor: 32x64 = 2048 elements = 8192 bytes
    auto inner = std::make_shared<FP32Tensor>(std::vector<size_t>{32, 64});
    const size_t expected_bytes = 32 * 64 * sizeof(float);

    // Create slice metadata (full tensor - no actual slicing for this test)
    SliceMetadata meta;
    meta.mode = SliceMode::FULL;
    meta.original_rows = 32;
    meta.original_cols = 64;

    // Create TensorSlice wrapper
    TensorSlice slice(inner, meta);

    // Verify size_bytes() works (public interface)
    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = slice.size_bytes());
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 8192);
    EXPECT_GT(byte_size, 0);
}

/**
 * @brief TensorSlice with row-parallel sharding - verifies inner delegation
 */
TEST_F(Test__TensorByteSize, TensorSlice_RowParallel_DelegatesToInner)
{
    // Create inner IQ4_NL tensor: 4x64 = 256 elements = 8 blocks * 18 bytes = 144 bytes
    const size_t rows = 4;
    const size_t cols = 64;
    const size_t num_blocks = (rows * cols) / IQ4_NLBlock::BLOCK_SIZE;
    const size_t expected_bytes = num_blocks * sizeof(IQ4_NLBlock);

    std::vector<uint8_t> raw_data(expected_bytes, 0);
    auto inner = std::make_shared<IQ4_NLTensor>(std::vector<size_t>{rows, cols}, raw_data);

    // Create row-parallel slice metadata
    SliceMetadata meta = SliceMetadata::forRowParallel(rows, cols, 0, 2, true);

    // Create TensorSlice wrapper
    TensorSlice slice(inner, meta);

    // Verify size_bytes() correctly delegates to inner
    size_t byte_size = 0;
    ASSERT_NO_THROW(byte_size = slice.size_bytes());
    EXPECT_EQ(byte_size, expected_bytes);
    EXPECT_EQ(byte_size, 144);
    EXPECT_GT(byte_size, 0);
}
