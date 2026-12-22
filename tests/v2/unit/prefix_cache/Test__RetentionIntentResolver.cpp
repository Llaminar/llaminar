/**
 * @file Test__RetentionIntentResolver.cpp
 * @brief §8.4 standard-field intent resolution contracts (P0 baseline §1/§4).
 */
#include "execution/prefix_cache/RetentionIntentResolver.h"

#include <gtest/gtest.h>
#include <utility>

namespace llaminar2
{
/** @test Each supported value resolves to its exact typed intent; an absent
 * value selects the code-owned default. */
TEST(RetentionIntentResolver, StandardFieldsResolvePrecisely)
{
    RetentionIntentResolver resolver;
    for (const auto &[value, expected] : {std::pair{"in_memory", RetentionClass::InMemory},
             std::pair{"24h", RetentionClass::TieredDay}, std::pair{"", RetentionClass::Default}})
    {
        const auto resolved = resolver.resolve(value);
        ASSERT_TRUE(resolved.ok()) << resolved.refusal;
        EXPECT_EQ(resolved.intent->cls, expected) << value;
    }
}

/** @test A recognized field with an unsupported value refuses precisely —
 * never silently mapped (P0 §1: invalid_request_error semantics). */
TEST(RetentionIntentResolver, UnsupportedValueRefuses)
{
    RetentionIntentResolver resolver;
    auto r = resolver.resolve("48h");
    EXPECT_FALSE(r.ok());
    EXPECT_FALSE(r.refusal.empty());
    EXPECT_NE(r.refusal.find("accepted values"), std::string::npos);
    EXPECT_FALSE(resolver.resolve("forever").ok());
}

/** @test The server does not cap the retention a client may ask for: every
 * supported value resolves. */
TEST(RetentionIntentResolver, EverySupportedValueResolvesWithoutServerCap)
{
    RetentionIntentResolver resolver;
    EXPECT_TRUE(resolver.resolve("24h").ok());
    EXPECT_TRUE(resolver.resolve("in_memory").ok());
    EXPECT_TRUE(resolver.resolve("").ok());
}
} // namespace llaminar2
