/** @file Test__DeepSeekV4PrefillIngressPlan.cpp
 *  @brief Device-free source roster and complete counted Hopper member selection. */
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"
#include "models/deepseek4/DeepSeekV4HeadMixArithmetic.h"
#include "models/deepseek4/DeepSeekV4IngressIdentity.h"
#include "models/deepseek4/DeepSeekV4OutputSplitPlan.h"
#include <set>
#include <gtest/gtest.h>
#include <array>

namespace llaminar2::deepseek4
{
namespace
{
using Role = HopperIngressRole;
using Leaf = HopperIngressLeaf;
using Weight = HopperIngressWeight;
constexpr auto count = static_cast<std::size_t>(Role::Count);
constexpr auto index(Role role) { return static_cast<std::size_t>(role); }

HopperIngressPlan::Formats hotRoster()
{
    HopperIngressPlan::Formats formats;
    formats.fill(Weight::BF16);
    formats[index(Role::HCMixer)] = Weight::FP32;
    return formats;
}
}

TEST(DeepSeekV4PrefillIngressPlan, SplitOutputQuoteMatchesDeclaredBankForEverySourcePairAndMember)
{
    using Member = DeepSeekV4PrefillMember;
    constexpr std::array members{Member::OriginalFP32, Member::CountedHopperFixedKDouble,
        Member::CountedHopperSplitOutput, Member::PreparedGeneralChain, Member::ExactVerifierTriplet,
        Member::CountedHopperSplitIngress};
    // TensorType is contiguous through Q2_0. Include non-weight encodings as negative controls.
    constexpr int types = static_cast<int>(TensorType::Q2_0) + 1;
    constexpr auto bf16 = TensorType::BF16;
    static_assert(usesOutputSplitBank(bf16, bf16, Member::CountedHopperSplitOutput));
    for (const auto member : members)
        for (int i = 0; i < types; ++i)
            for (int j = 0; j < types; ++j)
            {
                const auto a = static_cast<TensorType>(i);
                const auto b = static_cast<TensorType>(j);
                const auto quote = usesOutputSplitBank(a, b, member)
                    ? prefillOutputSplitBytes(4096, 4, 4096, 4096) : 0u;
                // Independent TP2 declaration oracle: four 4096-wide stripes overlay Wo-b.
                const auto declared = a == bf16 && b == bf16 && member == Member::CountedHopperSplitOutput
                    ? 4096u * 4u * 4096u * sizeof(std::uint16_t) : 0u;
                EXPECT_EQ(quote, declared) << i << '/' << j << " member=" << static_cast<int>(member);
            }
}

TEST(DeepSeekV4PrefillIngressPlan, EverySupportedOriginalEncodingResolvesAtEveryProjectionRole)
{
    constexpr std::array formats{
        TensorType::Q4_0, TensorType::Q4_1, TensorType::Q4_K, TensorType::Q5_0, TensorType::Q5_1,
        TensorType::Q5_K, TensorType::Q6_K, TensorType::Q3_K, TensorType::Q2_K, TensorType::Q2_0,
        TensorType::IQ4_NL, TensorType::IQ4_XS, TensorType::IQ3_S, TensorType::IQ3_XXS, TensorType::IQ2_S,
        TensorType::IQ2_XS, TensorType::IQ2_XXS, TensorType::IQ1_S, TensorType::IQ1_M, TensorType::Q8_0,
        TensorType::Q8_1, TensorType::Q8_K, TensorType::MXFP4, TensorType::FP32, TensorType::FP16, TensorType::BF16};
    const auto hot = hotRoster();
    for (const auto source : formats)
    {
        SCOPED_TRACE(static_cast<int>(source));
        const auto family=headMixSourceArithmetic(source);
        const auto expected=source==TensorType::FP32 ? PrefillProjectionArithmetic::MInvariantFixedOrder
            : PrefillProjectionArithmetic::MInvariantDecodeOperands;
        EXPECT_EQ(family,expected);
        EXPECT_EQ(headMixStageArithmetic(family,4096,DeviceId::cuda(0)),expected);
        EXPECT_EQ(headMixStageArithmetic(family,1,DeviceId::cuda(0)),PrefillProjectionArithmetic::Ordinary);
    }
    for (std::size_t i=0; i<count; ++i)
    {
        const auto role = static_cast<Role>(i);
        for (auto type : formats)
        {
            SCOPED_TRACE(i);
            SCOPED_TRACE(static_cast<int>(type));
            auto roster = hot;
            roster[i] = hopperIngressSourceEncoding(type);
            auto expected = Leaf::OriginalPackedK32;
            if (type == TensorType::FP32) expected = role == Role::HCMixer ? Leaf::RoundedFP32HCMixer : Leaf::OriginalFP32;
            if (type == TensorType::FP16) expected = Leaf::OriginalFP16;
            if (type == TensorType::BF16) expected = Leaf::BF16Tma;
            ASSERT_NO_THROW({
                const auto plan = HopperIngressPlan::resolve(roster);
                EXPECT_EQ(plan.leaf(role), expected);
                EXPECT_EQ(plan.kernel(), roster == hot ? HopperIngressKernel::HotBF16 : HopperIngressKernel::General);
            });
        }
    }
}

/** @test Hold geometry and seed constant. Dropping original format, role, layer or the
 * durable field must break the corresponding comparison, even within the packed leaf. */
TEST(DeepSeekV4PrefillIngressPlan, ConcreteSourcesSeparateCaptureAndDurablePrefix)
{
    const auto roster = [](std::size_t changed, TensorType type) {
        IngressSources sources;
        for (std::size_t i = 0; i < count; ++i)
            sources.bind(static_cast<Role>(i), i == changed ? type :
                (i == index(Role::HCMixer) ? TensorType::FP32 : TensorType::BF16));
        return sources;
    };
    const auto hot = roster(count, TensorType::BF16);
    const auto prefix = [&](const IngressSources &sources, int layer) {
        PrefixFingerprintMaterial material;
        IngressSources::appendPrefix(material.runtime, 2, [&](int i) { return i == layer ? sources : hot; });
        return combinePrefixFingerprintParts(buildPrefixFingerprintParts(material));
    };
    const auto absent = combinePrefixFingerprintParts(buildPrefixFingerprintParts({}));
    EXPECT_EQ(prefix(hot, 0), absent);
    constexpr std::uint64_t seed = 1469598103934665603ull, bytes = 135266304;
    std::set<std::uint64_t> captures{hot.captureSignature(seed, bytes)}, prefixes{absent};
    for (std::size_t role = 0; role < count; ++role)
        for (const auto type : {TensorType::Q4_K, TensorType::Q8_0, TensorType::FP16})
        {
            SCOPED_TRACE(role);
            SCOPED_TRACE(tensorTypeName(type));
            const auto original = roster(role, type);
            const auto signature = original.captureSignature(seed, bytes);
            const auto key = prefix(original, 1);
            EXPECT_TRUE(captures.insert(signature).second);
            EXPECT_TRUE(prefixes.insert(key).second);
            EXPECT_NE(key, prefix(original, 0));
            EXPECT_NE(signature, original.captureSignature(seed, bytes + 256));
            EXPECT_EQ(signature, roster(role, type).captureSignature(seed, bytes));
            EXPECT_EQ(key, prefix(roster(role, type), 1));
        }
}

TEST(DeepSeekV4PrefillIngressPlan, RequiresOriginalCompletePairsAndDistinguishesPublicRosters)
{
    auto roster = hotRoster();
    EXPECT_EQ(HopperIngressPlan::resolve(roster).kernel(), HopperIngressKernel::HotBF16);
    roster.fill(Weight::Packed); // Canonical ggml-org public source roles, before physical preparation.
    EXPECT_EQ(HopperIngressPlan::resolve(roster).kernel(), HopperIngressKernel::General);
    roster = hotRoster();
    for (auto role : {Role::MainQueryA,Role::MainQueryB,Role::IndexerQueryB}) roster[index(role)] = Weight::Packed;
    const auto plan = HopperIngressPlan::resolve(roster); // Bahamut mixed source ingress roster.
    EXPECT_EQ(plan.kernel(), HopperIngressKernel::General);
    EXPECT_EQ(plan.leaf(Role::IndexerKV), Leaf::BF16Tma);
    EXPECT_EQ(plan.leaf(Role::IndexerQueryB), Leaf::OriginalPackedK32);
    roster[index(Role::IndexerGate)].reset();
    EXPECT_THROW((void)HopperIngressPlan::resolve(roster), std::invalid_argument);
    roster = hotRoster();
    roster[index(Role::MainQueryA)] = Weight::Unsupported;
    EXPECT_THROW((void)HopperIngressPlan::resolve(roster), std::invalid_argument);
}

TEST(DeepSeekV4PrefillIngressPlan, PackedTrunkAndRetiredTrunkSuffixDoNotGrowSplitBank)
{
    constexpr unsigned trunk=16384, normalized=4096, bottleneck=1024, mix=24;
    for (auto rows : {1u, 32u, 67u, 512u, 4096u})
    {
        const auto bank = prefillIngressSplitLayout(rows,trunk,normalized,bottleneck,mix);
        auto allPacked=hotRoster();
        allPacked.fill(Weight::Packed);
        const auto plan=HopperIngressPlan::resolve(allPacked).workspace(rows,trunk,normalized,bottleneck,mix,4096);
        ASSERT_TRUE(plan.hcK32 && plan.laterK32);
        EXPECT_EQ(plan.split.bytes(),bank.bytes());
        const auto hc=*plan.hcK32, later=*plan.laterK32;
        EXPECT_EQ(hc.codesOffset,0u);
        // One FP32 scale per 32 codes; the later waves pack at most the normalized width.
        const auto scaleBytes=[&](unsigned width) { return std::size_t(rows)*width/8u; };
        EXPECT_EQ(hc.scaleOffset%kIngressSplitAlignment,0u);
        EXPECT_LE(hc.scaleOffset+scaleBytes(trunk),bank.activationWords*2u);
        EXPECT_GE(later.codesOffset,std::size_t(ingressPad(rows,kIngressTileRows))*normalized*2u);
        EXPECT_LE(later.scaleOffset+scaleBytes(normalized),bank.bytes());
    }
    const auto bank = prefillIngressSplitLayout(4096,normalized,normalized,bottleneck,mix);
    EXPECT_THROW((void)prefillIngressHCK32Overlay(bank,4096,trunk),std::invalid_argument);
}

/** @test The scorer stages every index key of the admitted context in the retired ingress bank: 132 bytes per key in whole 64-key tiles. */
TEST(DeepSeekV4PrefillIngressPlan, SelectorKeysRuleTheBankOnlyForShortChunksOfLongContexts)
{
    constexpr unsigned trunk=16384, normalized=4096, bottleneck=1024, mix=24;
    constexpr int million=262144;
    const auto plan=HopperIngressPlan::resolve(hotRoster());
    EXPECT_EQ(selectorKeyImageBytes(million),std::size_t(million)*132u);
    EXPECT_EQ(selectorKeyImageBytes(65),std::size_t(128)*132u);
    for (auto rows : {64u, 512u, 4096u, 16384u})
    {
        const auto split=prefillIngressSplitLayout(rows,trunk,normalized,bottleneck,mix).bytes();
        const auto admitted=plan.workspace(rows,trunk,normalized,bottleneck,mix,million).bytes();
        EXPECT_EQ(admitted,std::max(split,selectorKeyImageBytes(million)));
        EXPECT_EQ(admitted==split,rows>=4096u);
    }
    EXPECT_EQ(plan.workspace(64,trunk,normalized,bottleneck,mix,0).selectorKeys,0u); // Pool state owned outside the ingress.
    EXPECT_THROW((void)plan.workspace(64,trunk,normalized,bottleneck,mix,-1),std::invalid_argument);
    auto unindexed=hotRoster();
    for (auto role : {Role::IndexerQueryB,Role::IndexerKV,Role::IndexerGate,Role::IndexerWeight}) unindexed[index(role)].reset();
    const auto window=HopperIngressPlan::resolve(unindexed);
    EXPECT_EQ(window.workspace(64,trunk,normalized,bottleneck,mix,0).bytes(),prefillIngressSplitLayout(64,trunk,normalized,bottleneck,mix).bytes());
    EXPECT_THROW((void)window.workspace(64,trunk,normalized,bottleneck,mix,million),std::invalid_argument);
}
}
