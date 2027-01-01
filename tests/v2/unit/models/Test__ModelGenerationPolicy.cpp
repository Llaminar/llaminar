/**
 * @file Test__ModelGenerationPolicy.cpp
 * @brief Device-free regressions for revision-owned Qwen generation defaults.
 *
 * These independent numeric expectations are transcribed from the pinned model
 * cards below (Qwen2.5 publishes its values in generation_config.json). General
 * text defaults take precedence over task-specific examples and stale generation
 * configs. Test every audited size, both reasoning modes, default mode, exact
 * metadata identity and neutral penalties without loading weights or networking.
 * The pinned official Qwen3.8 template proves default reasoning and historical
 * thinking retention survive startup even though its graph architecture is qwen35.
 */
#include "models/ModelCapabilities.h"
#include "models/ModelGenerationPolicy.h"
#include "../../mocks/MockModelLoader.h"
#include "../../mocks/MockTokenizer.h"
#include "app/ChatTemplateResolver.h"
#include "Qwen38ChatTemplate.generated.h"
#include <gtest/gtest.h>
#include <array>
#include <string_view>

using namespace llaminar2;

namespace
{
    /** @brief Independently specified temperature, nucleus and presence law. */
    struct ModeExpectation { float temperature, top_p, presence; };
    /** @brief One pinned official card and its general-text recommendations. */
    struct CardExpectation
    {
        const char *name;
        const char *architecture;
        bool thinking_by_default;
        ModeExpectation thinking, direct;
        float repetition;
        const char *source;
    };
    constexpr auto cards = std::to_array<CardExpectation>({
        {"Qwen3.8-Flash-Next", "qwen4exp", true, {1.0f, 0.95f, 0.0f}, {0.7f, 0.8f, 1.5f}, 1.0f,
         "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/README.md"},
        {"Qwen4-35B-A3B", "qwen4exp", true, {1.0f, 0.95f, 0.0f}, {0.7f, 0.8f, 1.5f}, 1.0f,
         "https://huggingface.co/Qwen/Qwen4-35B-A3B"},
    });

    /**
     * @brief Assert the complete law, including parameters the cards leave neutral.
     * @param actual Resolved engine recommendation.
     * @param expected Independently transcribed mode-specific card values.
     * @param repetition Published multiplicative factor.
     */
    void expectLaw(const SamplingParams &actual, const ModeExpectation &expected, float repetition)
    {
        EXPECT_FLOAT_EQ(actual.temperature, expected.temperature);
        EXPECT_FLOAT_EQ(actual.top_p, expected.top_p);
        EXPECT_EQ(actual.top_k, 20);
        EXPECT_FLOAT_EQ(actual.presence_penalty, expected.presence);
        EXPECT_FLOAT_EQ(actual.frequency_penalty, 0.0f);
        EXPECT_FLOAT_EQ(actual.repetition_penalty, repetition);
        EXPECT_FLOAT_EQ(actual.dry_multiplier, 0.0f);
        EXPECT_EQ(actual.seed, 0u);
    }
}

/** @test Every active megakernel card selects both modes and its documented default from GGUF metadata. */
TEST(Test__ModelGenerationPolicy, OfficialCardsCoverAllSizesModesAndMetadataForms)
{
    ASSERT_EQ(cards.size(), 2u);
    for (const auto &card : cards)
    {
        SCOPED_TRACE(card.source);
        for (int form = 0; form < 8; ++form)
        {
            SCOPED_TRACE(form);
            test::MockModelLoader loader;
            loader.setArchitecture(card.architecture);
            const std::string name = card.name;
            switch (form)
            {
            case 0: loader.setStringParam("general.name", name); break;
            case 1: loader.setStringParam("general.basename", name); break;
            case 2: loader.setStringParam("general.base_model.0.name", name); break;
            case 3: loader.setStringParam("general.base_model.0.repo_url", "https://huggingface.co/Qwen/" + name); break;
            case 4: loader.setStringParam("general.repo_url", "https://huggingface.co/Qwen/" + name + "/"); break;
            case 5:
            {
                std::string display = "  " + name + "  ";
                for (auto &c : display) if (c == '-') c = ' ';
                loader.setStringParam("general.name", display);
                break;
            }
            case 6:
            case 7:
            {
                const auto dash = name.find('-');
                std::string size = name.substr(dash + 1);
                loader.setStringParam("general.basename", name.substr(0, dash) + (form == 7 ? "-" + size : ""));
                if (form == 6) loader.setStringParam("general.size_label", size);
                break;
            }
            }
            const auto policy = ModelGenerationPolicy::fromMetadata(loader);
            ::testing::StrictMock<test::MockTokenizer> tokenizer;
            EXPECT_CALL(tokenizer, setChatTemplate).Times(0);
            policy.applyChatTemplate(tokenizer);
            expectLaw(policy.forMode(ThinkingMode::Enabled), card.thinking, card.repetition);
            expectLaw(policy.forMode(ThinkingMode::Disabled), card.direct, card.repetition);
            const auto mode = card.thinking_by_default ? ThinkingMode::Enabled : ThinkingMode::Disabled;
            EXPECT_EQ(policy.defaultThinkingMode(), mode);
            expectLaw(policy.forMode(ThinkingMode::ModelDefault),
                card.thinking_by_default ? card.thinking : card.direct, card.repetition);
        }
    }
}

/** @test Current model revision owns policy even when it cites an older base model. */
TEST(Test__ModelGenerationPolicy, CurrentIdentityPrecedesBaseProvenance)
{
    for (const char *key : {"general.name", "general.basename"})
    {
        test::MockModelLoader loader;
        loader.setArchitecture("qwen4exp");
        loader.setStringParam(key, "Qwen3.8-Flash-Next");
        loader.setStringParam("general.base_model.0.name", "Qwen3.5-27B");
        const auto policy = ModelGenerationPolicy::fromMetadata(loader);
        expectLaw(policy.forMode(ThinkingMode::Enabled), {1.0f, 0.95f, 0.0f}, 1.0f);
    }
}

/** @test Retired architectures, similar names, and unrelated URLs keep explicit generic defaults. */
TEST(Test__ModelGenerationPolicy, UnmatchedIdentityKeepsExplicitGenericDefaults)
{
    for (const auto &[architecture, name] : std::to_array<std::pair<const char *, const char *>>({
        {"qwen2", "Qwen2.5-7B-Instruct"}, {"qwen3", "Qwen3-8B"},
        {"qwen35", "Qwen3.5-27B"}, {"qwen35", "Qwen3.8-27B"},
        {"qwen35moe", "Qwen3.5-35B-A3B"}, {"qwen35moe", "Qwen3.6-35B-A3B"},
        {"qwen4exp", "Qwen3.80-Flash-Next"}, {"qwen4exp", "/models/Qwen3.8-Flash-Next.gguf"},
        {"llama", "Qwen3.8-Flash-Next"}, {"qwen4exp", ""}}))
    {
        SCOPED_TRACE(std::string(architecture) + "/" + name);
        test::MockModelLoader loader;
        loader.setArchitecture(architecture);
        loader.setStringParam("general.name", name);
        loader.setStringParam("general.repo_url", "https://huggingface.co/Someone/Qwen3.8-Flash-Next");
        const auto policy = ModelGenerationPolicy::fromMetadata(loader);
        for (auto mode : {ThinkingMode::Enabled, ThinkingMode::Disabled, ThinkingMode::ModelDefault})
        {
            const auto &actual = policy.forMode(mode);
            EXPECT_FLOAT_EQ(actual.temperature, 1.0f);
            EXPECT_FLOAT_EQ(actual.top_p, 1.0f);
            EXPECT_EQ(actual.top_k, 0);
            EXPECT_FLOAT_EQ(actual.presence_penalty, 0.0f);
            EXPECT_FLOAT_EQ(actual.frequency_penalty, 0.0f);
            EXPECT_FLOAT_EQ(actual.repetition_penalty, 1.0f);
            EXPECT_FLOAT_EQ(actual.dry_multiplier, 0.0f);
        }
    }
}

/** @test Qwen3.8 Flash Next preserves the model-declared xhigh and full reasoning history. */
TEST(Test__ModelGenerationPolicy, Qwen38RetainsOfficialReasoningAndHistoricalThinking)
{
    test::MockModelLoader loader;
    loader.setArchitecture("qwen4exp");
    loader.setStringParam("general.name", "Qwen3.8-Flash-Next");
    auto tokenizer = std::make_shared<::testing::NiceMock<test::MockTokenizer>>();
    auto active = ChatTemplate::create(std::string(test::qwen38::kOfficialChatTemplate));
    ON_CALL(*tokenizer, setChatTemplate).WillByDefault(
        [&](std::unique_ptr<ChatTemplate> replacement) { active = std::move(replacement); });
    ModelGenerationPolicy::fromMetadata(loader).applyChatTemplate(*tokenizer);
    ChatTemplateResolver::resolve("", tokenizer, 0);
    ASSERT_TRUE(active->hasJinjaSupport());
    EXPECT_EQ(active->rawTemplate(), test::qwen38::kOfficialChatTemplate);
    ChatMessage prior{"assistant", "First answer 🙂"};
    prior.reasoning_content = "Retained earlier reasoning 👩🏽‍💻";
    const std::vector<ChatMessage> messages{
        {"system", "Build the Python application."}, {"user", "First task"}, prior,
        {"user", "Continue with the next task 🚀"}};
    for (const bool thinking : {true, false})
    {
        const auto rendered = active->apply(messages, true, thinking);
        EXPECT_NE(rendered.find(*prior.reasoning_content), std::string::npos);
        EXPECT_NE(rendered.find("First answer 🙂"), std::string::npos);
        EXPECT_NE(rendered.find("Continue with the next task 🚀"), std::string::npos);
        if (thinking)
        {
            EXPECT_NE(rendered.find("Reasoning effort is set to xhigh."), std::string::npos);
            EXPECT_TRUE(rendered.ends_with("<|im_start|>assistant\n<think>\n"));
        }
        else
            EXPECT_TRUE(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }
}

/** @test Revision defaults never override a model's embedded template or a user's choice. */
TEST(Test__ModelGenerationPolicy, TemplateSelectionIsRevisionOwnedAndExplicitOverridesWin)
{
    for (const auto &card : cards)
    {
        SCOPED_TRACE(card.name);
        test::MockModelLoader loader;
        loader.setArchitecture(card.architecture);
        loader.setStringParam("general.name", card.name);
        auto tokenizer = std::make_shared<::testing::NiceMock<test::MockTokenizer>>();
        auto active = ChatTemplate::create(std::string(test::qwen38::kOfficialChatTemplate));
        ON_CALL(*tokenizer, setChatTemplate).WillByDefault(
            [&](std::unique_ptr<ChatTemplate> replacement) { active = std::move(replacement); });
        ModelGenerationPolicy::fromMetadata(loader).applyChatTemplate(*tokenizer);
        EXPECT_EQ(active->rawTemplate(), test::qwen38::kOfficialChatTemplate);
        ChatTemplateResolver::resolve("llama3", tokenizer, 0);
        EXPECT_EQ(active->type(), ChatTemplateType::LLAMA3);
    }
}

/** @test Megakernel model capabilities declare exact serving contracts and retire non-megakernel families. */
TEST(Test__ModelGenerationPolicy, NemoChonkCapabilitiesDeclarePPGuardAndNativeContract)
{
    constexpr auto caps = modelCapabilitiesOf(kNemoChonkArchitecture);
    static_assert(caps.compute.cpu && caps.compute.cuda && caps.compute.rocm);
    static_assert(caps.chat_template == ModelChatTemplateSource::MistralV15Native);
    static_assert(caps.nongated_routed_experts);
    static_assert(!caps.pipeline_parallel);
    EXPECT_FALSE(caps.pipeline_parallel_message.empty());
    EXPECT_NE(caps.pipeline_parallel_message.find("NemoChonk"), std::string_view::npos);
    EXPECT_NE(caps.pipeline_parallel_message.find("pipeline parallelism"), std::string_view::npos);

    constexpr auto qwen4exp = modelCapabilitiesOf("qwen4exp");
    static_assert(qwen4exp.pipeline_parallel);
    static_assert(qwen4exp.paged_gpu_kv);
    static_assert(qwen4exp.packed_cpu_kv);
    static_assert(!qwen4exp.nongated_routed_experts);

    constexpr auto retired = modelCapabilitiesOf("qwen35moe");
    static_assert(!retired.paged_gpu_kv);
    static_assert(!retired.packed_cpu_kv);
}
