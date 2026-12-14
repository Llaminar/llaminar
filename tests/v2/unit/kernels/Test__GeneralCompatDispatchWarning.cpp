/**
 * @file Test__GeneralCompatDispatchWarning.cpp
 * @brief Device-free host unit tests for `GeneralCompatDispatchWarning.h`.
 *
 * Verifies:
 *  - Unmistakable `[PERFORMANCE WARNING][GeneralCompat][<family>]` `LOG_WARN` emission.
 *  - Exact 4-tuple deduplication `(kernel_family, device, codebook_signature, reason)`.
 *  - Distinct devices, codebook signatures, reasons, and kernel families all emit.
 *  - Thread-safe concurrent deduplication across parallel setup threads.
 */

#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"

#include <gtest/gtest.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using llaminar2::LogLevel;
    using llaminar2::Logger;
    using llaminar2::kernels::formatCompatDeviceLabel;
    using llaminar2::kernels::formatCompatHexMask;
    using llaminar2::kernels::generalCompatDispatchWarningCountForTest;
    using llaminar2::kernels::resetGeneralCompatDispatchWarningsForTest;
    using llaminar2::kernels::warnGeneralCompatDispatch;

    class GeneralCompatDispatchWarningTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            prev_level_ = Logger::getInstance().getLogLevel();
            Logger::getInstance().setLogLevel(LogLevel::WARN);
            resetGeneralCompatDispatchWarningsForTest();
        }

        void TearDown() override
        {
            resetGeneralCompatDispatchWarningsForTest();
            Logger::getInstance().setLogLevel(prev_level_);
        }

        LogLevel prev_level_ = LogLevel::INFO;
    };

    TEST_F(GeneralCompatDispatchWarningTest, EmitsLoudWarningAndDeduplicatesExactFourTuple)
    {
        const auto before_lines = Logger::getInstance().recent_lines().size();

        const bool first = warnGeneralCompatDispatch(
            "ROCmGroupedVerifierGDN",
            "ROCm:0",
            "hc=(19,19) qkv=4 z=4 ssm_out=4",
            "codebook_or_shape",
            "extra_diag=1");
        EXPECT_TRUE(first);
        EXPECT_EQ(generalCompatDispatchWarningCountForTest(), 1u);

        const auto after_first = Logger::getInstance().recent_lines();
        ASSERT_GT(after_first.size(), before_lines);
        const std::string &line = after_first.back();
        EXPECT_NE(line.find("[WARN ]"), std::string::npos);
        EXPECT_NE(line.find("[PERFORMANCE WARNING][GeneralCompat][ROCmGroupedVerifierGDN]"), std::string::npos);
        EXPECT_NE(line.find("ROCm:0"), std::string::npos);
        EXPECT_NE(line.find("reason=codebook_or_shape"), std::string::npos);
        EXPECT_NE(line.find("codebooks=hc=(19,19) qkv=4 z=4 ssm_out=4"), std::string::npos);
        EXPECT_NE(line.find("extra_diag=1"), std::string::npos);

        // Identical 4-tuple (even with different details) must be deduplicated.
        const bool duplicate = warnGeneralCompatDispatch(
            "ROCmGroupedVerifierGDN",
            "ROCm:0",
            "hc=(19,19) qkv=4 z=4 ssm_out=4",
            "codebook_or_shape",
            "different_details=2");
        EXPECT_FALSE(duplicate);
        EXPECT_EQ(generalCompatDispatchWarningCountForTest(), 1u);
        EXPECT_EQ(Logger::getInstance().recent_lines().size(), after_first.size());
    }

    TEST_F(GeneralCompatDispatchWarningTest, EmitsSeparatelyPerDeviceCodebookReasonAndFamily)
    {
        EXPECT_TRUE(warnGeneralCompatDispatch(
            "CUDAMappedGroupedVerifierHCFFN", "CUDA:0", "gu=0x10 dn=0x10", "codebook_or_shape"));
        // Different device must NOT be hidden by CUDA:0 warning.
        EXPECT_TRUE(warnGeneralCompatDispatch(
            "CUDAMappedGroupedVerifierHCFFN", "CUDA:1", "gu=0x10 dn=0x10", "codebook_or_shape"));
        // Different codebook signature on same device must emit.
        EXPECT_TRUE(warnGeneralCompatDispatch(
            "CUDAMappedGroupedVerifierHCFFN", "CUDA:0", "gu=0x20 dn=0x10", "codebook_or_shape"));
        // Different reason on same device & codebook must emit.
        EXPECT_TRUE(warnGeneralCompatDispatch(
            "CUDAMappedGroupedVerifierHCFFN", "CUDA:0", "gu=0x10 dn=0x10", "low_occupancy_demotion"));
        // Different kernel family with identical device/codebook/reason must emit.
        EXPECT_TRUE(warnGeneralCompatDispatch(
            "CUDAGroupedVerifierHCFFN", "CUDA:0", "gu=0x10 dn=0x10", "codebook_or_shape"));

        EXPECT_EQ(generalCompatDispatchWarningCountForTest(), 5u);

        // Replaying any of the 5 tuples deduplicates cleanly.
        EXPECT_FALSE(warnGeneralCompatDispatch(
            "CUDAMappedGroupedVerifierHCFFN", "CUDA:1", "gu=0x10 dn=0x10", "codebook_or_shape"));
        EXPECT_FALSE(warnGeneralCompatDispatch(
            "CUDAMappedGroupedVerifierHCFFN", "CUDA:0", "gu=0x10 dn=0x10", "low_occupancy_demotion"));
        EXPECT_EQ(generalCompatDispatchWarningCountForTest(), 5u);
    }

    TEST_F(GeneralCompatDispatchWarningTest, ThreadSafeMultiDeviceAndSameKeyDeduplication)
    {
        constexpr int kThreads = 8;
        std::atomic<int> same_key_emits{0};
        std::atomic<int> multi_dev_emits{0};
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t)
        {
            workers.emplace_back([&, t]() {
                if (warnGeneralCompatDispatch("ROCmRetainedPrefillSPHC", "ROCm:0", "hc_down=6", "codebook_or_shape"))
                    same_key_emits.fetch_add(1, std::memory_order_relaxed);
                if (warnGeneralCompatDispatch(
                        "ROCmRetainedPrefillGDN",
                        formatCompatDeviceLabel("ROCm", t),
                        "qkv=6",
                        "codebook_or_shape"))
                {
                    multi_dev_emits.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto &w : workers)
            w.join();

        EXPECT_EQ(same_key_emits.load(), 1);
        EXPECT_EQ(multi_dev_emits.load(), kThreads);
        EXPECT_EQ(generalCompatDispatchWarningCountForTest(), static_cast<std::size_t>(1 + kThreads));
    }

    TEST_F(GeneralCompatDispatchWarningTest, FormatsDeviceLabelsAndHexMasks)
    {
        EXPECT_EQ(formatCompatDeviceLabel("ROCm", 0), "ROCm:0");
        EXPECT_EQ(formatCompatDeviceLabel("CUDA", 3), "CUDA:3");
        EXPECT_EQ(formatCompatHexMask(0u), "0x0");
        EXPECT_EQ(formatCompatHexMask(0x80010ull), "0x80010");
    }
} // namespace
