/**
 * @file Test__ImagePrefixLogitsRecorder.cpp
 * @brief Device-free coverage for the opt-in per-step main-logits recorder.
 *
 * The recorder reads the exact logits row consumed by the device sampling
 * frontier through the runner's authenticated host join, and authenticates
 * it with an argmax negative control: an unmodified greedy selection must
 * be the argmax of the recorded row. These tests pin the position/history
 * arithmetic, the per-request directory isolation, the inactive-by-default
 * contract, and the stale-receipt rejection without any GPU or model.
 */
#include <gtest/gtest.h>

#include "app/modes/ImagePrefixLogitsRecorder.h"

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace
{
    using ImagePrefixLogitsRecorder =
        llaminar2::detail::ImagePrefixLogitsRecorderT<
            std::function<const float *()>,
            std::function<int()>>;

    /** Deterministic full-vocabulary row with a unique argmax. */
    std::vector<float> makeRow(int vocab, int argmax)
    {
        std::vector<float> row(static_cast<std::size_t>(vocab), -1.0f);
        row[static_cast<std::size_t>(argmax)] = 4.0f;
        return row;
    }

    struct EnvGuard
    {
        std::string dir_value;
        bool dir_set = false;
        std::string steps_value;
        bool steps_set = false;
        EnvGuard()
        {
            if (const char *v = std::getenv("LLAMINAR_IMAGE_PREFIX_LOGITS_DIR"))
            {
                dir_value = v;
                dir_set = true;
            }
            if (const char *v = std::getenv("LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS"))
            {
                steps_value = v;
                steps_set = true;
            }
        }
        ~EnvGuard()
        {
            if (dir_set)
                setenv("LLAMINAR_IMAGE_PREFIX_LOGITS_DIR", dir_value.c_str(), 1);
            else
                unsetenv("LLAMINAR_IMAGE_PREFIX_LOGITS_DIR");
            if (steps_set)
                setenv("LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS", steps_value.c_str(), 1);
            else
                unsetenv("LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS");
        }
    };

    TEST(ImagePrefixLogitsRecorder, InactiveWithoutEnvironment)
    {
        EnvGuard guard;
        unsetenv("LLAMINAR_IMAGE_PREFIX_LOGITS_DIR");
        unsetenv("LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS");
        const auto row = makeRow(129280, 23086);
        ImagePrefixLogitsRecorder recorder(
            [&row]() { return row.data(); },
            []() { return 129280; });
        EXPECT_FALSE(recorder.active());
        const auto verdict = recorder.record(9, 318, 23086);
        EXPECT_FALSE(verdict.recorded);
    }

    TEST(ImagePrefixLogitsRecorder, RecordsRequestedPositionsWithExactHistory)
    {
        EnvGuard guard;
        const auto root =
            std::filesystem::temp_directory_path() /
            std::filesystem::path("llaminar-image-prefix-logits-test-" +
                                  std::to_string(::getpid()));
        std::filesystem::remove_all(root);
        setenv("LLAMINAR_IMAGE_PREFIX_LOGITS_DIR", root.c_str(), 1);
        setenv("LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS", "9,10,11", 1);
        std::vector<float> row = makeRow(129280, 23086);
        ImagePrefixLogitsRecorder recorder(
            [&row]() { return row.data(); },
            []() { return 129280; });
        EXPECT_TRUE(recorder.active());

        // Cold request: 318 prompt rows. Position 9 => history 326 (318+8).
        const auto v9 = recorder.record(9, 318, 23086);
        EXPECT_TRUE(v9.recorded);
        EXPECT_TRUE(v9.argmax_equals_selected);
        EXPECT_TRUE(v9.valid);
        EXPECT_EQ(v9.argmax, 23086);
        EXPECT_EQ(v9.words, 129280u);
        EXPECT_FALSE(v9.identical_to_previous);

        // Different rows (new argmax) at 10/11; no stale repetition.
        row[23086] = -1.0f;
        row[55057] = 4.0f;
        const auto v10 = recorder.record(10, 318, 55057);
        EXPECT_TRUE(v10.valid);
        EXPECT_EQ(v10.argmax, 55057);
        row[55057] = -1.0f;
        row[17531] = 4.0f;
        const auto v11 = recorder.record(11, 318, 17531);
        EXPECT_TRUE(v11.valid);
        EXPECT_EQ(v11.argmax, 17531);

        // A second recorder = second request gets its own directory.
        ImagePrefixLogitsRecorder second(
            [&row]() { return row.data(); },
            []() { return 129280; });
        EXPECT_TRUE(second.active());
        const auto v9b = second.record(9, 318, 17531);
        EXPECT_TRUE(v9b.valid);

        std::string manifest;
        {
            std::ifstream input(root / "request_1" / "manifest.tsv");
            ASSERT_TRUE(input);
            manifest.assign(std::istreambuf_iterator<char>(input), {});
        }
        EXPECT_EQ(manifest,
                  "9\t326\t23086\t23086\t4\t129280\trow\tnew\tok\n"
                  "10\t327\t55057\t55057\t4\t129280\trow\tnew\tok\n"
                  "11\t328\t17531\t17531\t4\t129280\trow\tnew\tok\n");
        EXPECT_TRUE(std::filesystem::exists(root / "request_2" / "token_9.fp32"));
        EXPECT_EQ(std::filesystem::file_size(root / "request_1" / "token_9.fp32"),
                  129280u * sizeof(float));
        std::filesystem::remove_all(root);
    }

    TEST(ImagePrefixLogitsRecorder, RejectsStaleReceiptEvenWhenRowsMatch)
    {
        EnvGuard guard;
        const auto root =
            std::filesystem::temp_directory_path() /
            std::filesystem::path("llaminar-image-prefix-logits-stale-" +
                                  std::to_string(::getpid()));
        std::filesystem::remove_all(root);
        setenv("LLAMINAR_IMAGE_PREFIX_LOGITS_DIR", root.c_str(), 1);
        setenv("LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS", "9,10,11", 1);
        // The stale-failure mode from the invalid observer: one fixed row
        // (argmax = first token 671) repeated at every recorded position,
        // while the two requests both write the same bytes.
        std::vector<float> row = makeRow(129280, 671);
        ImagePrefixLogitsRecorder cold(
            [&row]() { return row.data(); },
            []() { return 129280; });
        ImagePrefixLogitsRecorder warm(
            [&row]() { return row.data(); },
            []() { return 129280; });
        EXPECT_TRUE(cold.active());
        EXPECT_TRUE(warm.active());
        const auto c9 = cold.record(9, 318, 23086);
        const auto c10 = cold.record(10, 318, 55057);
        const auto w9 = warm.record(9, 318, 23086);
        EXPECT_TRUE(c9.recorded && w9.recorded);
        // The negative control rejects the stale receipt: recorded argmax 671
        // does not equal the selected IDs, and the rows repeat.
        EXPECT_FALSE(c9.argmax_equals_selected);
        EXPECT_FALSE(c9.valid);
        EXPECT_TRUE(c10.identical_to_previous);
        EXPECT_TRUE(cold.anyInvalid());
        EXPECT_FALSE(c9.argmax_equals_selected && w9.valid);
        std::filesystem::remove_all(root);
    }

    TEST(ImagePrefixLogitsRecorder, IgnoresPositionsOutsideTheRequestedSet)
    {
        EnvGuard guard;
        const auto root =
            std::filesystem::temp_directory_path() /
            std::filesystem::path("llaminar-image-prefix-logits-test-" +
                                  std::to_string(::getpid()) + "-b");
        std::filesystem::remove_all(root);
        setenv("LLAMINAR_IMAGE_PREFIX_LOGITS_DIR", root.c_str(), 1);
        setenv("LLAMINAR_IMAGE_PREFIX_LOGITS_STEPS", "9,10,11", 1);
        const auto row = makeRow(129280, 1);
        ImagePrefixLogitsRecorder recorder(
            [&row]() { return row.data(); },
            []() { return 129280; });
        const auto v8 = recorder.record(8, 318, 1);
        const auto v12 = recorder.record(12, 318, 1);
        EXPECT_FALSE(v8.recorded);
        EXPECT_FALSE(v12.recorded);
        EXPECT_FALSE(std::filesystem::exists(root / "request_1" / "token_8.fp32"));
        EXPECT_FALSE(std::filesystem::exists(root / "request_1" / "token_12.fp32"));
        std::filesystem::remove_all(root);
    }
} // namespace
