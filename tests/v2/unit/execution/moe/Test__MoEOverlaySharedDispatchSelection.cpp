/**
 * @file Test__MoEOverlaySharedDispatchSelection.cpp
 * @brief Replay production row selection/copy without GPU or CPU-serving readiness.
 *
 * Fixed original target geometry and actual live bank/router prefixes drive the
 * same stateless production helpers used by the captured mapped-row writer.
 * Native metadata validation/event/capture tests remain a separate obligation.
 */
#include "execution/moe/MoEOverlayHostedDispatchRows.h"
#include "execution/moe/MoEOverlaySharedDispatchSelection.h"
#include <gtest/gtest.h>
#include <array>
#include <vector>
#include <limits>
#include <algorithm>
using namespace llaminar2;
namespace {
/** @brief Original cold operands, with no allocation/native-ready authority. */
struct SharedRows {
 static constexpr int capacity=65,width=7;
 std::array<float,capacity*width> input{},output{};
 std::array<float,capacity*2> ids{},weights{};
 std::array<std::int32_t, 4> routes{99, MoEOverlayRouteTarget::cohort(4).word(), 31,
                                    MoEOverlayRouteTarget::cohort(4).word()};
 std::vector<MoEOverlaySharedDispatchTarget> targets;
 std::vector<MoEOverlayActivationEpochControl> controls;
 int active=capacity;
 MoEOverlayActivationDispatchPackLaunch launch{};
 /** @brief Build source-cohort2..8 plus ordinary consumer31, independent of dense IDs. */
 explicit SharedRows(int degree) {
  const std::array<std::int32_t,2> experts{1,3};
  for(int i=0;i<degree;++i){const int id=7+13*i;
      targets.push_back({id, MoEOverlayJointRouteTarget::fromOriginalCohort(4, id, 9, 4)});
  }
  targets.push_back({31,{}});
  for(int row=0;row<capacity;++row){ids[2*row]=row%4;ids[2*row+1]=row%4;weights[2*row]=0.75f;weights[2*row+1]=0.25f;}
  for(int i=0;i<capacity*width;++i)input[i]=static_cast<float>(i+1);
  launch.hidden_rows_fp32=input.data();launch.route_expert_ids_fp32=ids.data();launch.route_weights=weights.data();
  launch.placement.expert_count=4;launch.packet.hidden_rows_fp32=output.data();launch.packet.d_model=width;
  launch.packet.top_k=2;launch.active_row_count_device=&active;launch.physical_rows=capacity;launch.model_layer_index=9;
  bind();
 }
 /** @brief Bind immutable recorded original target control rows, without readiness. */
 void bind()
 {
     controls.resize(targets.size());
     for (std::size_t i = 0; i < targets.size(); ++i)
     {
         auto &channel = controls[i].channel;
         channel.target_participant_id = targets[i].participant;
         channel.cohort_target = targets[i].membership.cohortTarget();
         channel.return_role = static_cast<std::uint32_t>(
             targets[i].membership.enabled() ? MoEOverlayActivationReturnRole::JointContributor
                                             : MoEOverlayActivationReturnRole::Ordinary);
     }
     launch.shared_row_controls = controls.data();
     launch.shared_row_target_count = controls.size();
 }
 /** @brief Replay exact production row decision and useful element writer. */
 std::uint64_t replay() {
  std::uint64_t bytes=0;
  for(int row=0;row<capacity;++row){
   if(selectMoEOverlaySharedRow(launch,routes.data(),41,row)!=MoEOverlaySharedRowDecision::Needed)continue;
   for(int column=0;column<width;++column)copyMoEOverlaySharedRowElement(launch,row,column);
   bytes+=width*sizeof(float);
  }
  return bytes;
 }
};
}
/** @test Each useful physical row is written once across overlapping/noncontiguous targets. */
TEST(MoEOverlaySharedDispatchSelection, UnionPreservesUntouchedRowsAndExactLiveBytesAcrossReplay) {
 for(int degree:{2,4,8}){
  SharedRows f(degree);
  for(int reverse:{0,1}){
   if(reverse){std::reverse(f.targets.begin(),f.targets.end());f.bind();}
  for(int live:{65,1,0,17,65}){
   f.active=live;f.output.fill(-137.0f);
   std::uint64_t expected=0;
   for(int row=0;row<live;++row)if(row%4!=0)expected+=SharedRows::width*sizeof(float);
   EXPECT_EQ(f.replay(),expected);
   for(int row=0;row<SharedRows::capacity;++row)for(int col=0;col<SharedRows::width;++col)
    EXPECT_EQ(f.output[row*SharedRows::width+col],row<live && row%4!=0?f.input[row*SharedRows::width+col]:-137.0f);
  }
  }
 }
}
/** @test Empty outsider, singleton, stale epoch and conflicting whole ownership remain explicit. */
TEST(MoEOverlaySharedDispatchSelection, SingletonOutsiderAndMalformedMetadataNeverAuthorizeExtraRows) {
 SharedRows f(2);f.targets={{999,{}}};f.bind();
 f.output.fill(-137.0f);EXPECT_EQ(f.replay(),0u);
 f.launch.shared_row_controls=nullptr;f.launch.shared_row_target_count=0;f.launch.target_participant_id=31;
 EXPECT_EQ(selectMoEOverlaySharedRow(f.launch,f.routes.data(),41,2),MoEOverlaySharedRowDecision::Needed);
 EXPECT_EQ(selectMoEOverlaySharedRow(f.launch,f.routes.data(),41,1),MoEOverlaySharedRowDecision::Unneeded);
 EXPECT_EQ(f.replay(),16u*SharedRows::width*sizeof(float));
 f.targets = {{7, MoEOverlayJointRouteTarget::fromOriginalCohort(4, 7, 9, 4)}};
 f.bind();
 f.controls[0].channel.cohort_target = -1;
 EXPECT_EQ(selectMoEOverlaySharedRow(f.launch,f.routes.data(),41,1),MoEOverlaySharedRowDecision::Invalid);
 f.bind();
 f.controls[0].channel.return_role = 3u;
 EXPECT_EQ(selectMoEOverlaySharedRow(f.launch, f.routes.data(), 41, 1),
           MoEOverlaySharedRowDecision::Invalid);
 f.bind();
 f.ids[2] = std::numeric_limits<float>::quiet_NaN();
 EXPECT_EQ(selectMoEOverlaySharedRow(f.launch,f.routes.data(),41,1),MoEOverlaySharedRowDecision::Invalid);
 f.active=66;EXPECT_EQ(selectMoEOverlaySharedRow(f.launch,f.routes.data(),41,0),MoEOverlaySharedRowDecision::Invalid);
}
/** @test Changing live membership and zero-weight holes preserve useful unique bytes. */
TEST(MoEOverlaySharedDispatchSelection, LiveTargetAndZeroWeightReplayNeverCopiesUnusedRows)
{
    SharedRows f(2);
    for (int epoch : {41, 42, 43})
    {
        f.routes = {99, 0, 31, 0};
        f.routes[epoch == 42 ? 0 : 1] = MoEOverlayRouteTarget::cohort(4).word();
        f.ids.fill(1.f);
        f.weights.fill(0.f);
        f.active = 9;
        f.output.fill(-137.f);
        EXPECT_EQ(f.replay(), 0u);
        f.weights[3] = 1.f; // one original slot after a zero route
        const auto expected = epoch == 42 ? 0u : SharedRows::width * sizeof(float);
        EXPECT_EQ(f.replay(), expected);
        for (int row = 0; row < SharedRows::capacity; ++row)
            for (int col = 0; col < SharedRows::width; ++col)
                EXPECT_EQ(f.output[row * SharedRows::width + col],
                          expected && row == 1 ? f.input[row * SharedRows::width + col] : -137.f);
    }
}

/** @test Original-group validation survives retirement of the frozen expert union. */
TEST(MoEOverlaySharedDispatchSelection, OriginalGroupRejectsDuplicatesAndForeignGeometry)
{
    SharedRows source(2);
    EXPECT_TRUE(validateMoEOverlaySharedDispatchGroup(4, 9, source.targets));
    auto duplicate = source.targets;
    duplicate.push_back(duplicate.front());
    EXPECT_FALSE(validateMoEOverlaySharedDispatchGroup(4, 9, duplicate));
    auto foreign = source.targets;
    foreign[0].membership =
        MoEOverlayJointRouteTarget::fromOriginalCohort(4, foreign[0].participant, 10, 4);
    EXPECT_FALSE(validateMoEOverlaySharedDispatchGroup(4, 9, foreign));
    foreign = source.targets;
    foreign[0].membership = MoEOverlayJointRouteTarget::fromOriginalCohort(4, 999, 9, 4);
    EXPECT_FALSE(validateMoEOverlaySharedDispatchGroup(4, 9, foreign));
    EXPECT_FALSE(validateMoEOverlaySharedDispatchGroup(4, 9, {}));
}

/** @test Hosted consumer union shares original row validation and never requests inactive payload. */
TEST(MoEOverlaySharedDispatchSelection, HostedDemandDeduplicatesCohortsAndRejectsRetiredRows)
{
    for (int degree : {1, 3, 13})
    {
        SharedRows f(degree);
        const MoEOverlayOriginalDispatchRouteRows rows{f.ids.data(), f.weights.data(), &f.active,
            SharedRows::capacity, 2, 4, 9};
        ASSERT_TRUE(validateMoEOverlaySharedDispatchGroup(4, 9, f.targets));
        const auto demand = [&](int row) {
            return selectMoEOverlayHostedDispatchRow(rows, f.routes.data(), 41, row,
                f.targets.data(), static_cast<std::uint32_t>(f.targets.size()));
        };
        for (int live : {65, 17, 0, 1, 65, 3})
        {
            f.active = live;
            int expected = 0, actual = 0;
            for (int row = 0; row < SharedRows::capacity; ++row)
            {
                const bool needs = row < live && row % 4 != 0;
                expected += needs;
                const auto decision = demand(row);
                EXPECT_EQ(decision, needs ? MoEOverlaySharedRowDecision::Needed : MoEOverlaySharedRowDecision::Unneeded);
                EXPECT_EQ(decision, selectMoEOverlaySharedRow(f.launch, f.routes.data(), 41, row));
                actual += decision == MoEOverlaySharedRowDecision::Needed;
            }
            EXPECT_EQ(actual, expected);
        }
        f.ids[4] = std::numeric_limits<float>::quiet_NaN();
        f.active = 2;
        EXPECT_EQ(demand(2), MoEOverlaySharedRowDecision::Unneeded); // Retired garbage is not data.
        f.active = 3;
        EXPECT_EQ(demand(2), MoEOverlaySharedRowDecision::Invalid);
        f.weights[2] = -0.f;
        f.weights[3] = 0.f;
        EXPECT_EQ(demand(1), MoEOverlaySharedRowDecision::Unneeded);
        f.weights[3] = std::bit_cast<float>(std::uint32_t{1});
        EXPECT_EQ(demand(1), MoEOverlaySharedRowDecision::Needed);
        f.targets.front().membership = MoEOverlayJointRouteTarget::fromOriginalCohort(4,
            f.targets.front().participant, 10, 4);
        EXPECT_EQ(demand(1), MoEOverlaySharedRowDecision::Invalid);
    }
}

/** @test Payload addresses follow exact admitted CTA ordinals, not allocation capacity. */
TEST(MoEOverlaySharedDispatchSelection, HostedExactGridNeverWritesUnusedMappedRows)
{
    SharedRows f(3);
    f.input[2 * SharedRows::width + 1] = -0.f;
    f.input[2 * SharedRows::width + 2] = std::bit_cast<float>(std::uint32_t{0x7FC000A5u});
    std::array<std::int32_t, SharedRows::capacity + 2> directory;
    directory.fill(-96);
    const MoEOverlayHostedDispatchRows copy{f.input.data(), f.output.data(), directory.data(),
        SharedRows::capacity, SharedRows::width};
    ASSERT_TRUE(copy.valid());
    ASSERT_EQ(copy.directoryBytes(), (1 + SharedRows::capacity) * sizeof(std::int32_t));
    const MoEOverlayOriginalDispatchRouteRows routes{f.ids.data(), f.weights.data(), &f.active,
        SharedRows::capacity, 2, 4, 9};
    for (int live : {65, 17, 0, 3, 1, 65})
    {
        f.active = live;
        f.output.fill(-137.f);
        int selected = 0;
        for (int row = 0; row < live; ++row)
        {
            const auto need = selectMoEOverlayHostedDispatchRow(routes, f.routes.data(), 41, row,
                f.targets.data(), static_cast<std::uint32_t>(f.targets.size()));
            ASSERT_NE(need, MoEOverlaySharedRowDecision::Invalid);
            if (need == MoEOverlaySharedRowDecision::Needed)
                directory[++selected] = row;
        }
        directory[0] = selected; // Job publication, after all live entries are defined.
        for (std::uint32_t cta = 0; cta < static_cast<std::uint32_t>(selected); ++cta)
        {
            const auto row = copy.rowForCTA(cta, selected);
            ASSERT_GE(row, 0);
            for (int col = 0; col < SharedRows::width; ++col) copy.copyWord(row, col);
        }
        EXPECT_EQ(copy.rowForCTA(0, SharedRows::capacity), -1);
        EXPECT_EQ(copy.rowForCTA(selected, selected), -1);
        EXPECT_EQ(directory.back(), -96);
        for (int row = 0; row < SharedRows::capacity; ++row)
            for (int col = 0; col < SharedRows::width; ++col)
            {
                const auto offset = row * SharedRows::width + col;
                const float expected = row < live && row % 4 ? f.input[offset] : -137.f;
                EXPECT_EQ(std::bit_cast<std::uint32_t>(f.output[offset]), std::bit_cast<std::uint32_t>(expected));
            }
    }
}

/** @test Exact signed zero filtering never drops nonzero subnormal coefficients under FTZ. */
TEST(MoEOverlaySharedDispatchSelection, SignedZerosAndSubnormalWeightsHaveExactLiveSemantics)
{
    EXPECT_TRUE(moeOverlayJointRouteWeightIsZero(0.f));
    EXPECT_TRUE(moeOverlayJointRouteWeightIsZero(-0.f));
    EXPECT_FALSE(moeOverlayJointRouteWeightIsZero(std::bit_cast<float>(std::uint32_t{1})));
    EXPECT_FALSE(
        moeOverlayJointRouteWeightIsZero(std::bit_cast<float>(std::uint32_t{0x80000001u})));
    SharedRows source(2);
    source.active = 1;
    source.ids[0] = source.ids[1] = 1.f;
    source.weights[0] = -0.f;
    source.weights[1] = 0.f;
    EXPECT_EQ(source.replay(), 0u);
    source.weights[1] = std::bit_cast<float>(std::uint32_t{1});
    EXPECT_EQ(source.replay(), SharedRows::width * sizeof(float));
}

/** @test Pre-cached member descriptor fast path matches uncached selection bit-for-bit. */
TEST(MoEOverlaySharedDispatchSelection, CachedMembersExactEquivalence)
{
    auto checkAllRows = [](const SharedRows &f, std::uint64_t epoch)
    {
        std::vector<MoEOverlayCachedSharedMember> cached(f.controls.size());
        for (std::size_t i = 0; i < f.controls.size(); ++i)
        {
            const auto &ch = f.controls[i].channel;
            cached[i].target_participant_id = ch.target_participant_id;
            cached[i].cohort_target = ch.cohort_target;
            cached[i].is_joint =
                (ch.return_role !=
                 static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary))
                    ? 1u
                    : 0u;
        }
        for (int row = 0; row < SharedRows::capacity; ++row)
        {
            const auto ref = selectMoEOverlaySharedRow(f.launch, f.routes.data(), epoch, row);
            const auto fast = selectMoEOverlaySharedRowWithCachedMembers(
                f.launch, f.routes.data(), epoch, row,
                cached.data(), static_cast<std::uint32_t>(cached.size()));
            EXPECT_EQ(fast, ref) << "row=" << row << " count=" << cached.size();
        }
    };

    for (int degree : {1, 2, 4, 8})
    {
        SharedRows f(degree);
        for (int reverse : {0, 1})
        {
            if (reverse)
            {
                std::reverse(f.targets.begin(), f.targets.end());
                f.bind();
            }
            for (int live : {0, 1, 17, 65})
            {
                f.active = live;
                checkAllRows(f, 41);
            }
        }
        // Negative-zero and subnormal weight edge cases
        f.active = 4;
        f.weights.fill(-0.0f);
        checkAllRows(f, 41);
        f.weights[3] = std::bit_cast<float>(std::uint32_t{0x80000001u});
        checkAllRows(f, 41);
        // NaN expert id and out-of-bounds active_row_count rejection must match exactly
        f.ids[2] = std::numeric_limits<float>::quiet_NaN();
        checkAllRows(f, 41);
        f.ids[2] = 1.0f;
        f.active = SharedRows::capacity + 1;
        checkAllRows(f, 41);
    }
    // Null/empty cached members must reject cleanly as Invalid
    SharedRows empty_case(2);
    EXPECT_EQ(
        selectMoEOverlaySharedRowWithCachedMembers(
            empty_case.launch, empty_case.routes.data(), 41, 0, nullptr, 0u),
        MoEOverlaySharedRowDecision::Invalid);
}
