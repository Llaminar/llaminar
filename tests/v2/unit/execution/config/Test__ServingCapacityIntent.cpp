/**
 * @file Test__ServingCapacityIntent.cpp
 * @brief Knob disambiguation: generation/benchmark knobs are NOT serving capacity.
 *
 * Only --parallel expresses serving capacity. Decode batch size, generation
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
        config.batch_size = 8;   // decode batch
        config.n_predict = 256;  // generation length
        config.seed = 42;        // RNG
        EXPECT_EQ(config.servingCapacityRequest(), ServingCapacityRequest::forParallel(1));
    }

    TEST(ServingCapacityIntent, ParallelIsTheOnlyServingCapacity)
    {
        OrchestrationConfig config;
        config.parallel = 3;
        EXPECT_EQ(config.servingCapacityRequest(), ServingCapacityRequest::forParallel(3));
        // Serve binds the running requests to the runner's request batch.
        config.bindServingCapacityToRunnerSlots(/*serving_consumer=*/true);
        EXPECT_EQ(config.batch_size, 3);
        // A different --batch-size conflicts; --parallel outside serve has no consumer.
        OrchestrationConfig conflicting;
        conflicting.parallel = 3;
        conflicting.batch_size = 2;
        EXPECT_THROW(conflicting.bindServingCapacityToRunnerSlots(true), std::invalid_argument);
        OrchestrationConfig oneshot;
        oneshot.parallel = 2;
        EXPECT_THROW(oneshot.bindServingCapacityToRunnerSlots(false), std::invalid_argument);
    }
} // namespace llaminar2::test
