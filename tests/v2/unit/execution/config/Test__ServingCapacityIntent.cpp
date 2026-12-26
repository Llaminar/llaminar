/**
 * @file Test__ServingCapacityIntent.cpp
 * @brief Knob disambiguation: generation/benchmark knobs are NOT serving capacity.
 *
 * Only --parallel expresses serving capacity. Runner seats, generation
 * length, RNG seed and MTP depth are generation knobs and must never be read
 * as capacity, so no future policy can overload them. Device-free.
 */

#include <gtest/gtest.h>

#include "config/OrchestrationConfig.h"
#include "execution/config/ServingCapacity.h"

namespace llaminar2::test
{
    TEST(ServingCapacityIntent, GenerationKnobsAreNotServingCapacity)
    {
        OrchestrationConfig config;
        config.batch_size = 8;   // seats of the runner
        config.n_predict = 256;  // generation length
        config.seed = 42;        // RNG
        EXPECT_EQ(config.servingCapacityRequest(), ServingCapacityRequest::forParallel(1));
    }

    TEST(ServingCapacityIntent, ParallelIsTheOnlyServingCapacity)
    {
        OrchestrationConfig config;
        config.parallel = 3;
        EXPECT_EQ(config.servingCapacityRequest(), ServingCapacityRequest::forParallel(3));
    }
} // namespace llaminar2::test
