/**
 * @file Test__PublishedActivationQ8Contract.cpp
 * @brief Published INT8 rows are read once, by exactly the projection that they were written for.
 */
#include "kernels/common/PublishedActivationQ8.h"

#include <gtest/gtest.h>

namespace
{
using namespace llaminar2;

class Test__PublishedActivationQ8Contract : public testing::Test
{
protected:
    float source[64]{}, other[64]{}, scales[2]{};
    std::int8_t codes[64]{};
    std::int32_t sums[2]{};
    int stream_storage[2]{};
    void *stream = &stream_storage[0], *another_stream = &stream_storage[1];
    ActivationQ8Target target{codes, scales, sums, 2, 32};
    void TearDown() override { PublishedActivationQ8::discard(); }
    bool take(const float *from, int rows, int columns, void *on, const std::int32_t *with_sums = nullptr)
    {
        return PublishedActivationQ8::take(from, codes, scales, with_sums, rows, columns, on);
    }
};

TEST_F(Test__PublishedActivationQ8Contract, OneProjectionTakesTheRowsOnce)
{
    EXPECT_FALSE(take(source, 2, 32, stream)) << "nothing is published yet";
    PublishedActivationQ8::publish(source, target, stream);
    EXPECT_TRUE(PublishedActivationQ8::pending());
    EXPECT_TRUE(take(source, 2, 32, stream, sums));
    EXPECT_FALSE(take(source, 2, 32, stream)) << "the next projection quantizes for itself";
}
TEST_F(Test__PublishedActivationQ8Contract, AnyOtherProjectionIsAnError)
{
    const auto refused = [&](auto &&attempt) {
        PublishedActivationQ8::publish(source, target, stream);
        EXPECT_THROW(attempt(), std::logic_error);
        EXPECT_FALSE(PublishedActivationQ8::pending()) << "one fault must not spread to the next recording";
    };
    refused([&] { take(other, 2, 32, stream); });
    refused([&] { take(source, 1, 32, stream); });
    refused([&] { take(source, 2, 64, stream); });
    refused([&] { take(source, 2, 32, another_stream); });
    refused([&] { take(source, 2, 32, stream, sums + 1); });
    refused([&] { PublishedActivationQ8::take(source, codes + 32, scales, nullptr, 2, 32, stream); });
    refused([&] { PublishedActivationQ8::take(source, codes, scales, nullptr, 2, 32, stream, ActivationQ8Format::Expert); });
    refused([&] { PublishedActivationQ8::requireNoneUnread(); });
    refused([&] { PublishedActivationQ8::publish(source, target, stream); });
}
TEST_F(Test__PublishedActivationQ8Contract, IncompleteRowsAreRefused)
{
    for (const ActivationQ8Target bad : {ActivationQ8Target{nullptr, scales, sums, 2, 32}, ActivationQ8Target{codes, nullptr, sums, 2, 32},
             ActivationQ8Target{codes, scales, sums, 0, 32}, ActivationQ8Target{codes, scales, sums, 2, 48}})
        EXPECT_THROW(PublishedActivationQ8::publish(source, bad, stream), std::invalid_argument);
    EXPECT_THROW(PublishedActivationQ8::publish(source, target, nullptr), std::invalid_argument);
    EXPECT_NO_THROW(PublishedActivationQ8::requireNoneUnread());
}
} // namespace
