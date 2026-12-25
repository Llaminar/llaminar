/**
 * @file Test__DeepSeekV4CompactRoute.cpp
 * @brief The verifier's route rule: CPU experts are ordinary only where the placement admits them, corrupt state never is.
 */
#include "kernels/deepseek4/DeepSeekV4CompactRoute.h"
#include <gtest/gtest.h>
#include <vector>

namespace
{
using llaminar2::deepseek4::classifyCompactRoute;
using Owner = llaminar2::deepseek4::CompactRouteOwner;

/** @test Group six rows of six routes as the kernel does and classify each slot for every split between GPU and CPU. */
TEST(DeepSeekV4CompactRoute, GroupingWithCpuExpertsHasOneOwnerPerSlot)
{
    constexpr int experts = 7;
    for (const int rows : {1, 2, 4, 6})
        for (unsigned cpu = 0; cpu < (1u << experts); ++cpu)
        {
            const unsigned live = rows * 6u;
            std::vector<int> expertOf(live), slots(live, -9), group(live, -1);
            int next = 0;
            for (unsigned slot = 0; slot < live; ++slot) expertOf[slot] = static_cast<int>((slot * 5 + slot / 6) % experts);
            for (int e = 0; e < experts; ++e)
                for (unsigned slot = 0; slot < live; ++slot)
                    if (expertOf[slot] == e && !(cpu >> e & 1u))
                    {
                        slots[next] = static_cast<int>(slot);
                        group[slot] = next++;
                    }
            for (unsigned slot = 0; slot < live; ++slot)
            {
                const bool outside = cpu >> expertOf[slot] & 1u;
                ASSERT_EQ(classifyCompactRoute(slots.data(), group[slot], slot, live, expertOf[slot], experts, true),
                    outside ? Owner::External : Owner::Local);
                // Without CPU experts a slot without a group is an error, never a silent gap in the sum.
                ASSERT_EQ(classifyCompactRoute(slots.data(), group[slot], slot, live, expertOf[slot], experts, false),
                    outside ? Owner::Invalid : Owner::Local);
            }
        }
}

/** @test A broken grouping or a foreign expert is refused, also where CPU experts are admitted. */
TEST(DeepSeekV4CompactRoute, CorruptStateIsNeverExternal)
{
    const std::vector<int> slots{2, 0, 1};
    for (const bool external : {false, true})
    {
        EXPECT_EQ(classifyCompactRoute(slots.data(), 0, 2, 3, 4, 5, external), Owner::Local);
        EXPECT_EQ(classifyCompactRoute(slots.data(), 0, 1, 3, 4, 5, external), Owner::Invalid);  // Points back to another slot.
        EXPECT_EQ(classifyCompactRoute(slots.data(), 3, 2, 3, 4, 5, external), Owner::Invalid);  // Behind the live rows.
        EXPECT_EQ(classifyCompactRoute(slots.data(), -2, 2, 3, 4, 5, external), Owner::Invalid);
        EXPECT_EQ(classifyCompactRoute(slots.data(), 0, 2, 3, 5, 5, external), Owner::Invalid);
        EXPECT_EQ(classifyCompactRoute(slots.data(), -1, 2, 3, -1, 5, external), Owner::Invalid);
        EXPECT_EQ(classifyCompactRoute(slots.data(), -1, 2, 3, 5, 5, external), Owner::Invalid);
    }
}
} // namespace
