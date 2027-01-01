/**
 * @file Test__Qwen4ExpReleaseGates.cpp
 * @brief Device-free canonical QFN release coverage and export regressions.
 *
 * The three source-owned Qwen4Exp configurations must export native placement and
 * production-default benchmark intent. OpenCode consumes that same serving
 * manifest; diagnostic siblings cannot add a release claim. No model, accelerator or numerical certificate is
 * manufactured by these inventory checks.
 */
#include "integration/parity/qwen4exp/Qwen4ExpReleaseCases.h"
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>

namespace llaminar2::test::parity
{
/** @test The sole blessed Qwen4Exp release inventory contains three exact hardware shapes. */
TEST(Qwen4ExpReleaseGates, ExactlyThreeQFNCellsCarryTheReleaseContract)
{
    auto cells=qwen4exp::qwen4ExpReleaseCases();
    ASSERT_EQ(cells.size(),3u);
    std::map<std::string,std::set<std::map<std::string,int>>> shapes;
    for(const auto &cell:cells)
    {
        SCOPED_TRACE(cell.testName());
        ASSERT_TRUE(cell.e2e_certification);
        EXPECT_EQ(cell.inventory_role,ModelParityInventoryRole::Canonical);
        shapes[cell.model.model_path].insert(modelParityAutomaticDeviceCounts(cell));
        std::ostringstream output;PrintTo(cell,&output);
        const auto record=nlohmann::json::parse(output.str());
        EXPECT_EQ(record.at("benchmark").at("policy"),"production_defaults");
        EXPECT_FALSE(record.at("benchmark").at("args").empty());
        if(cell.topology.kind==ModelParityTopologyKind::RankLocalPipelineParallel)
        {
            const auto runtime=cell.makeOrchestrationConfig(cell.model.model_path,0);
            ASSERT_EQ(runtime.domain_definitions.size(),3u);
            EXPECT_EQ(runtime.domain_definitions[0].devices.size(),2u);
            EXPECT_EQ(runtime.domain_definitions[1].devices.size(),4u);
            EXPECT_EQ(runtime.domain_definitions[2].devices.size(),1u);
            // A single CPU participant has no TP collective to select.
            EXPECT_EQ(runtime.domain_definitions[2].backend,CollectiveBackendType::AUTO);
        }
        EXPECT_EQ(cell.model.model_path,qwen4exp::kMainModelPath);
        EXPECT_EQ(cell.mtp,ModelParityMTP::Off);
        ASSERT_TRUE(cell.ngram_table_policy);
        EXPECT_EQ(cell.ngram_table_policy->storage,ImmutableRowStoragePreference::RAM);
    }
    const std::set<std::map<std::string,int>> expected={{{"rocm",4}},{{"cuda",2}},{{"cuda",2},{"rocm",4},{"cpu",1}}};
    ASSERT_EQ(shapes.size(),1u);
    for(const auto &[model,observed]:shapes)EXPECT_EQ(observed,expected)<<model;
}

/** @test Broader QFN storage diagnostic matrices retain math without a release claim. */
TEST(Qwen4ExpReleaseGates, DiagnosticMatricesCannotExpandTheBlessedScope)
{
    for(const auto *cells:{&qwen4exp::qwen4ExpProductionCases(),&qwen4exp::qwen4ExpHostAdaptiveProductionCases()})
        for(const auto &cell:*cells)EXPECT_FALSE(cell.e2e_certification);
}
} // namespace llaminar2::test::parity
