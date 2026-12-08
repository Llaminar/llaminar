/**
 * @file Test__ImagePrefixLogitsRecorder.cpp
 * @brief Device-free coverage for the opt-in image-prefix LM_HEAD logits recorder.
 *
 * The recorder is an env-gated observer: it reuses the runner's graph-stable
 * LM_HEAD snapshot, writes the raw FP32 words with the exact input history
 * length at selection time (prompt rows + position - 1), and is completely
 * inert without LLAMINAR_IMAGE_PREFIX_LOGITS_DIR. These tests pin the
 * position/history arithmetic, the per-request directory isolation, and the
 * inactive-by-default contract without any GPU or model.
 */
#include <gtest/gtest.h>

#include "app/modes/ImagePrefixLogitsRecorder.h"
#include "snapshots/SnapshotInfo.h"

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace
{
    using SnapshotInfo = llaminar2::SnapshotInfo;
    using ImagePrefixLogitsRecorder =
        llaminar2::detail::ImagePrefixLogitsRecorderT<
            SnapshotInfo,
            std::function<SnapshotInfo(const std::string &)>>;

    /** Return one deterministic fake full-vocabulary snapshot on demand. */
    SnapshotInfo fakeSnapshot(const std::vector<float> &words)
    {
        return SnapshotInfo{.data = words.data(),
                            .size = words.size(),
                            .rows = 1,
                            .cols = words.size()};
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
        std::vector<float> words(129280, 0.0f);
        ImagePrefixLogitsRecorder recorder(
            [&words](const std::string &) { return fakeSnapshot(words); });
        EXPECT_FALSE(recorder.active());
        EXPECT_EQ(recorder.record(9, 318, 23086), 0u);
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
        std::vector<float> words(129280, 0.0f);
        ImagePrefixLogitsRecorder recorder(
            [&words](const std::string &) { return fakeSnapshot(words); });
        EXPECT_TRUE(recorder.active());

        // Cold request: 318 prompt rows. Position 9 => history 326 (318+8).
        EXPECT_EQ(recorder.record(9, 318, 23086), 129280u);
        EXPECT_EQ(recorder.record(10, 318, 55057), 129280u);
        EXPECT_EQ(recorder.record(11, 318, 17531), 129280u);
        // A second recorder = second request gets its own directory.
        ImagePrefixLogitsRecorder second(
            [&words](const std::string &) { return fakeSnapshot(words); });
        EXPECT_TRUE(second.active());
        EXPECT_EQ(second.record(9, 318, 23086), 129280u);

        const auto requests_root = root / "request_1";
        std::string manifest;
        {
            std::ifstream input(requests_root / "manifest.tsv");
            ASSERT_TRUE(input);
            manifest.assign(std::istreambuf_iterator<char>(input), {});
        }
        EXPECT_EQ(manifest, "9\t326\t23086\t1\t129280\t129280\n"
                            "10\t327\t55057\t1\t129280\t129280\n"
                            "11\t328\t17531\t1\t129280\t129280\n");
        EXPECT_TRUE(std::filesystem::exists(root / "request_2" / "token_9.fp32"));
        // Bytes are the fake's full vocabulary, exactly 517120 bytes.
        EXPECT_EQ(std::filesystem::file_size(requests_root / "token_9.fp32"),
                  129280u * sizeof(float));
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
        std::vector<float> words(129280, 0.0f);
        ImagePrefixLogitsRecorder recorder(
            [&words](const std::string &) { return fakeSnapshot(words); });
        EXPECT_EQ(recorder.record(8, 318, 1), 0u);
        EXPECT_EQ(recorder.record(12, 318, 1), 0u);
        EXPECT_FALSE(std::filesystem::exists(root / "request_1" / "token_8.fp32"));
        EXPECT_FALSE(std::filesystem::exists(root / "request_1" / "token_12.fp32"));
        std::filesystem::remove_all(root);
    }
} // namespace
