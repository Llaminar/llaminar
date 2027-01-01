/**
 * @file Test__PeerPushReduction.cpp
 * @brief Device-free storage and progress partition contracts for small peer reductions.
 *
 * These checks protect arbitrary communicator sizes, exact admission geometry,
 * and disjoint block ownership while native replay proves the compiled device
 * protocol. They do not infer a numerical or performance pass without devices.
 */
#include "collective/CUDAPeerPushQuote.h"
#include "collective/PeerPushReduction.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include "../../utils/PeerPushReplayValues.h"
#include <gtest/gtest.h>
#include <array>
#include <cstdlib>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using llaminar2::PeerPushLayout;

/** @test Membership changes storage linearly without a fixed hardware-count ceiling. */
TEST(PeerPushReduction, StorageCoversEveryOriginalMember)
{
    for (const int ranks : {2,3,4,8,9,32,65,257})
    {
        const auto layout = PeerPushLayout::create(2561,ranks,64);
        EXPECT_EQ(layout.blocks,3u);
        EXPECT_EQ(layout.bank_elements,3072u);
        EXPECT_EQ(layout.inboxBytes(),2u*ranks*3072u*sizeof(float));
        EXPECT_EQ(layout.flagBytes(),std::size_t(ranks)*3*64);
        EXPECT_EQ(layout.endpointBytes(),std::size_t(ranks)*sizeof(llaminar2::PeerPushEndpoint));
    }
}

/** @test Rows of an inline sum use the packets and the lanes that their columns have in a flat bank, and never those of another row. */
TEST(PeerPushReduction, InlineChannelsAreDisjointSlicesOfOneBank)
{
    using llaminar2::PeerPushEndpoint;
    EXPECT_EQ(PeerPushLayout::create(1024,2,60).inlineChannels(),1u);
    const auto layout = PeerPushLayout::create(48u*1024u,3,48);
    ASSERT_EQ(layout.inlineChannels(),6u);
    EXPECT_EQ(layout.channelTableBytes(),6u*layout.endpointBytes());
    constexpr std::size_t columns = PeerPushLayout::inline_channel_columns, perLane = 2u*PeerPushLayout::threads;
    // One lane block per source rank and one slot per source rank and epoch parity: the last row must stay inside both.
    EXPECT_LE(layout.inlineChannels()*columns,layout.bank_elements/2u);
    EXPECT_LE(layout.inlineChannels()*columns/perLane,layout.blocks);
    std::vector<float> inbox(layout.inboxBytes()/sizeof(float));
    std::vector<std::uint64_t> flags(layout.flagBytes()/sizeof(std::uint64_t));
    const PeerPushEndpoint original{inbox.data(),flags.data()};
    for (std::size_t row = 0; row < layout.inlineChannels(); ++row)
        for (const std::size_t column : {std::size_t{0},perLane-1u,perLane,columns-1u})
        {
            const auto at = llaminar2::inlineChannelEndpoint(original,row);
            const auto flat = row*columns+column;
            EXPECT_EQ(reinterpret_cast<std::uint64_t*>(at.inbox)+column,reinterpret_cast<std::uint64_t*>(original.inbox)+flat);
            EXPECT_EQ(at.flags+column/perLane*PeerPushLayout::flag_stride,original.flags+flat/perLane*PeerPushLayout::flag_stride);
        }
    std::vector<PeerPushEndpoint> tables(3u*layout.inlineChannels());
    const llaminar2::PeerPushBinding binding{tables.data(),layout,nullptr,1,static_cast<int>(layout.inlineChannels())};
    EXPECT_EQ(binding.channel(0).endpoints,tables.data());
    EXPECT_EQ(binding.channel(layout.inlineChannels()-1u).endpoints,tables.data()+3u*(layout.inlineChannels()-1u));
    EXPECT_THROW((void)binding.channel(layout.inlineChannels()),std::out_of_range);
    EXPECT_THROW((void)binding.channel(2).channel(1),std::out_of_range);
}

/** @test Empty/invalid geometry and grids that could deadlock scheduling reject before allocation. */
TEST(PeerPushReduction, InvalidStorageAndUnresidentGridsReject)
{
    EXPECT_THROW(PeerPushLayout::create(0,4,60),std::invalid_argument);
    EXPECT_THROW(PeerPushLayout::create(1,1,60),std::invalid_argument);
    EXPECT_THROW(PeerPushLayout::create(1,4,0),std::invalid_argument);
    EXPECT_THROW(PeerPushLayout::create(1025,4,1),std::invalid_argument);
    EXPECT_THROW(PeerPushLayout::create(SIZE_MAX,4,SIZE_MAX),std::overflow_error);
    EXPECT_NO_THROW(PeerPushLayout::create(1024,4,1));
}

/** @test Changes in live row geometry never assign a byte to another progress lane. */
TEST(PeerPushReduction, ChangingGridsPreserveByteOwnership)
{
    const auto layout=PeerPushLayout::create(65536,8,64);
    for (const std::size_t elements : {1u,33u,1023u,1024u,1025u,2560u,7680u,65536u,33u})
    {
        const auto blocks=PeerPushLayout::blocksFor(elements);
        EXPECT_LE(blocks,layout.blocks);
        EXPECT_EQ(blocks,(elements+1023)/1024);
        for (std::size_t i=0;i<elements;++i)
        {
            const auto owner=i/PeerPushLayout::elements_per_block;
            EXPECT_LT(owner,blocks);
            EXPECT_GE(i,owner*PeerPushLayout::elements_per_block);
            EXPECT_LT(i,(owner+1)*PeerPushLayout::elements_per_block);
        }
    }
    EXPECT_EQ(PeerPushLayout::blocksFor(0),0u);
}

/** @test A stale contribution from any rank changes the replay oracle, including TP2. */
TEST(PeerPushReduction, DirtyReplayRejectsEachStaleParticipant)
{
    for (const int ranks : {2,3,4,8})
        for (int repeat=1;repeat<20;++repeat)
            for (int stale=0;stale<ranks;++stale)
            {
                float expected=0, corrupted=0;
                for (int rank=0;rank<ranks;++rank)
                {
                    expected+=llaminar2::test::peerPushReplayValue(rank,0,1,repeat);
                    corrupted+=llaminar2::test::peerPushReplayValue(rank,0,1,rank==stale?repeat-1:repeat);
                }
                ASSERT_NE(expected,corrupted) << "ranks=" << ranks << " stale=" << stale << " repeat=" << repeat;
            }
}

/** @test Capture and quotation retain one process-lifetime selection. */
TEST(PeerPushReduction, TransportPolicyStaysFrozenAfterEnvironmentChange)
{
    constexpr const char *name = "LLAMINAR_RCCL_RANK_ORDERED_PUSH";
    const char *original = std::getenv(name);
    const auto saved = original ? std::optional{std::string(original)} : std::nullopt;
    const auto selected = llaminar2::rankOrderedPeerPushRequest(llaminar2::RankOrderedQuotePolicy::MeasuredDomain);
    const int update = setenv(name, selected == llaminar2::RankOrderedPeerPushRequest::Required ? "0" : "1", 1);
    const auto recorded = llaminar2::rankOrderedPeerPushRequest(llaminar2::RankOrderedQuotePolicy::MeasuredDomain);
    const int restore = saved ? setenv(name, saved->c_str(), 1) : unsetenv(name);
    EXPECT_EQ(update, 0);
    EXPECT_EQ(restore, 0);
    EXPECT_EQ(recorded, selected);
    using Request = llaminar2::RankOrderedPeerPushRequest;
    EXPECT_EQ(llaminar2::rankOrderedPeerPushRequest(llaminar2::RankOrderedQuotePolicy::ExplicitOnly),
              selected == Request::Automatic ? Request::Disabled : selected);
}

/** @test Direct-peer opt-in never infers visibility from partial or unqualified inventory. */
TEST(PeerPushReduction, OriginalCliqueAndQualifiedNativeISARequired)
{
    using llaminar2::PeerAccessCoverage;
    using llaminar2::requireRankOrderedPeerPushClique;
    using llaminar2::rankOrderedPeerPushQualifiedISA;

    EXPECT_NO_THROW(requireRankOrderedPeerPushClique(PeerAccessCoverage::Complete));
    EXPECT_THROW(requireRankOrderedPeerPushClique(PeerAccessCoverage::Partial), std::invalid_argument);
    EXPECT_THROW(requireRankOrderedPeerPushClique(PeerAccessCoverage::None), std::invalid_argument);
    EXPECT_THROW(requireRankOrderedPeerPushClique(std::nullopt), std::invalid_argument);
    EXPECT_TRUE(rankOrderedPeerPushQualifiedISA("gfx906"));
    EXPECT_TRUE(rankOrderedPeerPushQualifiedISA("gfx906:sramecc+:xnack-"));
    EXPECT_FALSE(rankOrderedPeerPushQualifiedISA("gfx9060"));
    EXPECT_FALSE(rankOrderedPeerPushQualifiedISA("gfx1100"));
    EXPECT_FALSE(rankOrderedPeerPushQualifiedISA(""));
}

/** @test Automatic transport is communicator-local and explicit requests retain their strict admission. */
TEST(PeerPushReduction, AutomaticPushRequiresTheMeasuredCommunicatorAndEveryDirectedEdge)
{
    using namespace llaminar2;
    using Request = RankOrderedPeerPushRequest;
    const auto complete = PeerAccessCoverage::Complete;
    for (const bool qualified : {false, true})
        for (const bool measured : {false, true}) {
            EXPECT_EQ(selectRankOrderedPeerPush(Request::Automatic, complete, qualified, measured),
                      qualified && measured);
            EXPECT_FALSE(selectRankOrderedPeerPush(Request::Disabled, complete, qualified, measured));
            for (const auto coverage : {std::optional{PeerAccessCoverage::Partial},
                    std::optional{PeerAccessCoverage::None}, std::optional<PeerAccessCoverage>{}}) {
                EXPECT_FALSE(selectRankOrderedPeerPush(Request::Automatic, coverage, qualified, measured));
                EXPECT_THROW(selectRankOrderedPeerPush(Request::Required, coverage, qualified, measured),
                             std::invalid_argument);
            }
        }
    EXPECT_TRUE(selectRankOrderedPeerPush(Request::Required, complete, true, false));
    EXPECT_THROW(selectRankOrderedPeerPush(Request::Required, complete, false, true), std::invalid_argument);
}

/** @test Packed broadcast packet fits inside one LL64/Mode-1 block and covers all PP metadata schemas. */
TEST(PeerPushReduction, PackedBroadcastPacketBoundsAndTrivialCopy)
{
    using llaminar2::PeerPushPackedBroadcastField;
    using llaminar2::PeerPushPackedBroadcastPacket;
    static_assert(std::is_trivially_copyable_v<PeerPushPackedBroadcastField>);
    static_assert(std::is_trivially_copyable_v<PeerPushPackedBroadcastPacket>);
    static_assert(PeerPushPackedBroadcastPacket::kMaxFields >= 7u);
    static_assert(PeerPushPackedBroadcastPacket::kMaxTotalWords <= 512u);
    static_assert(sizeof(PeerPushPackedBroadcastPacket) <= 512u);

    PeerPushPackedBroadcastPacket packet{};
    std::uint32_t offset = 0u;
    const std::array<std::uint32_t, 7> moe_fields{1u, 1u, 1u, 1u, 1u, 1u, 1u};
    for (std::size_t i = 0; i < moe_fields.size(); ++i)
    {
        packet.fields[i] = {nullptr, nullptr, offset, moe_fields[i]};
        offset += moe_fields[i];
    }
    packet.field_count = static_cast<std::uint32_t>(moe_fields.size());
    packet.total_words = offset;
    EXPECT_EQ(packet.field_count, 7u);
    EXPECT_EQ(packet.total_words, 7u);
}

/** @test CUDA PeerPush residency tiers (32 / 40 / 64 inline channels) match live layout.inlineChannels(). */
TEST(PeerPushReduction, CUDAPeerPushInlineChannelsMatchResidencyTiers)
{
    struct Tier { std::size_t residency, expected_channels; };
    for (const auto [residency, expected] : std::array<Tier, 4>{{{256u, 32u}, {319u, 32u}, {320u, 40u}, {512u, 64u}}})
    {
        const std::size_t bank = llaminar2::cudaPeerPushBankElements(residency);
        EXPECT_EQ(PeerPushLayout::inlineChannelsFor(bank), expected) << "residency=" << residency;
        const auto layout = PeerPushLayout::create(bank, 2, residency);
        EXPECT_EQ(layout.inlineChannels(), expected) << "residency=" << residency;
    }
}
