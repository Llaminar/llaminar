/**
 * @file Test__ChatTemplate.cpp
 * @brief Unit tests for ChatTemplate class
 * @author David Sanftenberg
 * @date 2025
 *
 * Exercise the actual embedded templates without models or devices. Prefix
 * tests distinguish an in-progress assistant continuation from older history:
 * rendering the former must retain its generation header byte-for-byte so a
 * previously captured recurrent-state checkpoint remains reusable.
 */

#include <gtest/gtest.h>
#include "DeepSeekV41ChatTemplate.generated.h"
#include "qwen/qwen35/Qwen35ChatTemplate.generated.h"
#include "utils/ChatTemplate.h"
#include "utils/Sampler.h"

using namespace llaminar2;

// ============================================================================
// Template Detection Tests
// ============================================================================

TEST(Test__ChatTemplate, DetectsChatML)
{
    // Qwen-style ChatML template
    std::string template_str = R"(
        {% for message in messages %}
        <|im_start|>{{ message['role'] }}
        {{ message['content'] }}<|im_end|>
        {% endfor %}
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::CHATML);
}

TEST(Test__ChatTemplate, DetectsLlama3)
{
    std::string template_str = R"(
        {% for message in messages %}
        <|start_header_id|>{{ message['role'] }}<|end_header_id|>
        {{ message['content'] }}<|eot_id|>
        {% endfor %}
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::LLAMA3);
}

TEST(Test__ChatTemplate, DetectsLlama2)
{
    std::string template_str = R"(
        [INST] <<SYS>>
        {{ system }}
        <</SYS>>
        {{ user }} [/INST] {{ assistant }}
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::LLAMA2);
}

TEST(Test__ChatTemplate, DetectsMistralV1)
{
    std::string template_str = R"(
        {{ bos_token }} [INST] {{ system }} {{ user }} [/INST]
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::MISTRAL_V1);
}

TEST(Test__ChatTemplate, DetectsMistralV7)
{
    std::string template_str = R"(
        [SYSTEM_PROMPT] {{ system }} [/SYSTEM_PROMPT]
        [INST] {{ user }} [/INST]
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::MISTRAL_V7);
}

TEST(Test__ChatTemplate, DetectsPhi3)
{
    std::string template_str = R"(
        <|system|>
        {{ system }}<|end|>
        <|user|>
        {{ user }}<|end|>
        <|assistant|>
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::PHI3);
}

TEST(Test__ChatTemplate, DetectsPhi4)
{
    std::string template_str = R"(
        <|im_start|>system<|im_sep|>{{ system }}<|im_end|>
        <|im_start|>user<|im_sep|>{{ user }}<|im_end|>
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::PHI4);
}

TEST(Test__ChatTemplate, DetectsGemma)
{
    std::string template_str = R"(
        <start_of_turn>user
        {{ user }}<end_of_turn>
        <start_of_turn>model
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::GEMMA);
}

TEST(Test__ChatTemplate, DetectsZephyr)
{
    std::string template_str = R"(
        <|system|>
        {{ system }}<|endoftext|>
        <|user|>
        {{ user }}<|endoftext|>
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::ZEPHYR);
}

TEST(Test__ChatTemplate, DetectsVicuna)
{
    std::string template_str = R"(
        {{ system }}
        USER: {{ user }}
        ASSISTANT: {{ assistant }}
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::VICUNA);
}

TEST(Test__ChatTemplate, DetectsDeepSeek)
{
    std::string template_str = R"(
        {{ system }}
        ### Instruction:
        {{ user }}
        ### Response:
        {{ assistant }}<|EOT|>
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::DEEPSEEK);
}

TEST(Test__ChatTemplate, DetectsCommandR)
{
    std::string template_str = R"(
        <|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{{ system }}<|END_OF_TURN_TOKEN|>
        <|START_OF_TURN_TOKEN|><|USER_TOKEN|>{{ user }}<|END_OF_TURN_TOKEN|>
    )";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::COMMAND_R);
}

TEST(Test__ChatTemplate, FallsBackToUnknown)
{
    std::string template_str = "Some random template without known markers";

    auto tmpl = ChatTemplate::create(template_str);
    EXPECT_EQ(tmpl->type(), ChatTemplateType::UNKNOWN);
    EXPECT_TRUE(tmpl->isUnknown());
}

// ============================================================================
// Template Application Tests
// ============================================================================

TEST(Test__ChatTemplate, ApplyChatMLBasic)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {
        {"user", "Hello!"}};

    std::string result = tmpl->apply(messages, true);

    EXPECT_NE(result.find("<|im_start|>user"), std::string::npos);
    EXPECT_NE(result.find("Hello!"), std::string::npos);
    EXPECT_NE(result.find("<|im_end|>"), std::string::npos);
    EXPECT_NE(result.find("<|im_start|>assistant"), std::string::npos);
}

TEST(Test__ChatTemplate, ApplyChatMLWithSystem)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {
        {"system", "You are a helpful assistant."},
        {"user", "What is 2+2?"}};

    std::string result = tmpl->apply(messages, true);

    // Verify order: system before user
    size_t sys_pos = result.find("<|im_start|>system");
    size_t user_pos = result.find("<|im_start|>user");
    size_t ass_pos = result.find("<|im_start|>assistant");

    EXPECT_NE(sys_pos, std::string::npos);
    EXPECT_NE(user_pos, std::string::npos);
    EXPECT_NE(ass_pos, std::string::npos);
    EXPECT_LT(sys_pos, user_pos);
    EXPECT_LT(user_pos, ass_pos);
}

TEST(Test__ChatTemplate, ApplyChatMLMultiTurn)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {
        {"user", "Hello!"},
        {"assistant", "Hi there!"},
        {"user", "How are you?"}};

    std::string result = tmpl->apply(messages, true);

    // Count occurrences of im_start
    size_t count = 0;
    size_t pos = 0;
    while ((pos = result.find("<|im_start|>", pos)) != std::string::npos)
    {
        count++;
        pos++;
    }

    // 3 messages + 1 generation prompt = 4
    EXPECT_EQ(count, 4);
}

TEST(Test__ChatTemplate, ApplyChatMLNoGenerationPrompt)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {
        {"user", "Hello!"}};

    std::string result = tmpl->apply(messages, false);

    // Should NOT have assistant prompt at end
    size_t last_im_start = result.rfind("<|im_start|>");
    EXPECT_NE(last_im_start, std::string::npos);

    std::string after_last = result.substr(last_im_start);
    EXPECT_EQ(after_last.find("assistant"), std::string::npos);
}

TEST(Test__ChatTemplate, ApplyLlama3Basic)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::LLAMA3);

    std::vector<ChatMessage> messages = {
        {"user", "Hello!"}};

    std::string result = tmpl->apply(messages, true);

    EXPECT_NE(result.find("<|start_header_id|>user<|end_header_id|>"), std::string::npos);
    EXPECT_NE(result.find("Hello!"), std::string::npos);
    EXPECT_NE(result.find("<|eot_id|>"), std::string::npos);
    EXPECT_NE(result.find("<|start_header_id|>assistant<|end_header_id|>"), std::string::npos);
}

TEST(Test__ChatTemplate, ApplyGemmaConvertsAssistantToModel)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::GEMMA);

    std::vector<ChatMessage> messages = {
        {"user", "Hello!"},
        {"assistant", "Hi!"}};

    std::string result = tmpl->apply(messages, true);

    // Gemma uses "model" instead of "assistant"
    EXPECT_NE(result.find("<start_of_turn>model"), std::string::npos);
    EXPECT_EQ(result.find("<start_of_turn>assistant"), std::string::npos);
}

TEST(Test__ChatTemplate, ApplyGemmaMergesSystemWithUser)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::GEMMA);

    std::vector<ChatMessage> messages = {
        {"system", "Be helpful."},
        {"user", "Hello!"}};

    std::string result = tmpl->apply(messages, true);

    // System should be merged with user message
    size_t user_start = result.find("<start_of_turn>user");
    EXPECT_NE(user_start, std::string::npos);

    // Both system content and user content should appear after user tag
    std::string after_user = result.substr(user_start);
    EXPECT_NE(after_user.find("Be helpful"), std::string::npos);
    EXPECT_NE(after_user.find("Hello!"), std::string::npos);
}

TEST(Test__ChatTemplate, ApplyUnknownFallback)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::UNKNOWN);

    std::vector<ChatMessage> messages = {
        {"system", "Be helpful."},
        {"user", "Hello!"}};

    std::string result = tmpl->apply(messages, true);

    // Fallback should use simple prefixes
    EXPECT_NE(result.find("System: Be helpful"), std::string::npos);
    EXPECT_NE(result.find("User: Hello"), std::string::npos);
    EXPECT_NE(result.find("Assistant:"), std::string::npos);
}

// ============================================================================
// Edge Cases
// ============================================================================

TEST(Test__ChatTemplate, HandlesEmptyMessages)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages;
    std::string result = tmpl->apply(messages, true);

    // Should still add generation prompt
    EXPECT_NE(result.find("<|im_start|>assistant"), std::string::npos);
}

TEST(Test__ChatTemplate, HandlesEmptyContent)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {
        {"user", ""}};

    std::string result = tmpl->apply(messages, true);

    // Should still format correctly with empty content
    EXPECT_NE(result.find("<|im_start|>user"), std::string::npos);
    EXPECT_NE(result.find("<|im_end|>"), std::string::npos);
}

TEST(Test__ChatTemplate, HandlesSpecialCharacters)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {
        {"user", "Hello <world> & \"friends\"!"}};

    std::string result = tmpl->apply(messages, true);

    // Special characters should be preserved as-is
    EXPECT_NE(result.find("<world>"), std::string::npos);
    EXPECT_NE(result.find("& \"friends\""), std::string::npos);
}

TEST(Test__ChatTemplate, HandlesUnicode)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {
        {"user", "こんにちは! 🎉 مرحبا"}};

    std::string result = tmpl->apply(messages, true);

    // Unicode should be preserved
    EXPECT_NE(result.find("こんにちは"), std::string::npos);
    EXPECT_NE(result.find("🎉"), std::string::npos);
    EXPECT_NE(result.find("مرحبا"), std::string::npos);
}

TEST(Test__ChatTemplate, HandlesNewlines)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {
        {"user", "Line 1\nLine 2\nLine 3"}};

    std::string result = tmpl->apply(messages, true);

    // Newlines should be preserved
    EXPECT_NE(result.find("Line 1\nLine 2\nLine 3"), std::string::npos);
}

// ============================================================================
// Type Name Tests
// ============================================================================

TEST(Test__ChatTemplate, TypeNameReturnsCorrectStrings)
{
    EXPECT_STREQ(chatTemplateTypeName(ChatTemplateType::CHATML), "ChatML");
    EXPECT_STREQ(chatTemplateTypeName(ChatTemplateType::LLAMA3), "LLaMA 3");
    EXPECT_STREQ(chatTemplateTypeName(ChatTemplateType::LLAMA2), "LLaMA 2");
    EXPECT_STREQ(chatTemplateTypeName(ChatTemplateType::MISTRAL_V1), "Mistral v1");
    EXPECT_STREQ(chatTemplateTypeName(ChatTemplateType::GEMMA), "Gemma");
    EXPECT_STREQ(chatTemplateTypeName(ChatTemplateType::UNKNOWN), "Unknown");
}

// ============================================================================
// Factory Method Tests
// ============================================================================

TEST(Test__ChatTemplate, CreateFromTypeWorks)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::LLAMA3);

    EXPECT_EQ(tmpl->type(), ChatTemplateType::LLAMA3);
    EXPECT_TRUE(tmpl->rawTemplate().empty());
}

TEST(Test__ChatTemplate, CreateFromStringPreservesRawTemplate)
{
    std::string template_str = "<|im_start|>test<|im_end|>";
    auto tmpl = ChatTemplate::create(template_str);

    EXPECT_EQ(tmpl->rawTemplate(), template_str);
}

// ============================================================================
// Jinja2 Engine Tests
// ============================================================================

TEST(Test__ChatTemplate, JinjaRendersChatMLTemplate)
{
    // A real ChatML Jinja2 template (simplified from Qwen2.5)
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "<|endoftext|>", "<|im_end|>");
    ASSERT_TRUE(tmpl->hasJinjaSupport()) << "Jinja compilation should succeed for ChatML template";

    std::vector<ChatMessage> messages = {
        {"system", "You are a helpful assistant."},
        {"user", "Hello!"}};

    std::string result = tmpl->apply(messages, true);

    EXPECT_NE(result.find("<|im_start|>system"), std::string::npos)
        << "Result: " << result;
    EXPECT_NE(result.find("You are a helpful assistant."), std::string::npos)
        << "Result: " << result;
    EXPECT_NE(result.find("<|im_start|>user"), std::string::npos)
        << "Result: " << result;
    EXPECT_NE(result.find("Hello!"), std::string::npos)
        << "Result: " << result;
    EXPECT_NE(result.find("<|im_start|>assistant"), std::string::npos)
        << "Result: " << result;
}

TEST(Test__ChatTemplate, JinjaRendersLlama3Template)
{
    // Simplified LLaMA 3 Jinja template
    std::string jinja_template = R"(
{%- for message in messages %}
<|start_header_id|>{{ message['role'] }}<|end_header_id|>

{{ message['content'] }}<|eot_id|>
{%- endfor %}
{%- if add_generation_prompt %}
<|start_header_id|>assistant<|end_header_id|>

{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "<|begin_of_text|>", "<|eot_id|>");
    ASSERT_TRUE(tmpl->hasJinjaSupport());

    std::vector<ChatMessage> messages = {
        {"user", "What is the capital of France?"}};

    std::string result = tmpl->apply(messages, true);

    EXPECT_NE(result.find("<|start_header_id|>user<|end_header_id|>"), std::string::npos)
        << "Result: " << result;
    EXPECT_NE(result.find("capital of France"), std::string::npos)
        << "Result: " << result;
    EXPECT_NE(result.find("<|start_header_id|>assistant<|end_header_id|>"), std::string::npos)
        << "Result: " << result;
}

TEST(Test__ChatTemplate, JinjaFallsBackToHardcodedOnBadTemplate)
{
    // Intentionally broken Jinja template (unclosed block)
    std::string bad_template = "<|im_start|>{% for message in messages %}broken";

    auto tmpl = ChatTemplate::create(bad_template);
    // Should still work via fallback (detected as ChatML from <|im_start|>)
    EXPECT_EQ(tmpl->type(), ChatTemplateType::CHATML);

    std::vector<ChatMessage> messages = {{"user", "Hello"}};
    std::string result = tmpl->apply(messages, true);

    // Should get the hardcoded ChatML output
    EXPECT_NE(result.find("<|im_start|>user"), std::string::npos)
        << "Fallback should produce ChatML output. Got: " << result;
}

TEST(Test__ChatTemplate, JinjaHandlesMultiTurnConversation)
{
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "", "");

    std::vector<ChatMessage> messages = {
        {"system", "Be concise."},
        {"user", "Hi"},
        {"assistant", "Hello!"},
        {"user", "How are you?"}};

    std::string result = tmpl->apply(messages, true);

    // Verify all 4 messages + generation prompt
    size_t count = 0;
    size_t pos = 0;
    while ((pos = result.find("<|im_start|>", pos)) != std::string::npos)
    {
        count++;
        pos++;
    }
    EXPECT_EQ(count, 5) << "4 messages + 1 generation prompt = 5. Result: " << result;
}

/**
 * A compiled Jinja program is immutable model-lifetime state. Filter blocks
 * previously moved their filter node out of the AST while executing, which
 * made reuse exception-sensitive and led the HTTP path to parse the complete
 * model template for every request. Exercise the destructive node directly
 * and alternate inputs to prove that no request state survives execution.
 */
TEST(Test__ChatTemplate, CompiledJinjaProgramIsReusableAcrossRequests)
{
    const std::string jinja_template = R"(
<|im_start|>{% filter upper %}{{ messages[0]['content'] }}{% endfilter %}<|im_end|>
{%- if add_generation_prompt %}<|im_start|>assistant{% endif %})";
    auto tmpl = ChatTemplate::create(jinja_template, "", "");
    ASSERT_TRUE(tmpl->hasJinjaSupport());

    const std::vector<ChatMessage> alpha = {{"user", "alpha"}};
    const std::vector<ChatMessage> beta = {{"user", "beta"}};
    const std::string expected_alpha = tmpl->apply(alpha, true);
    const std::string expected_beta = tmpl->apply(beta, true);
    ASSERT_NE(expected_alpha.find("ALPHA"), std::string::npos);
    ASSERT_NE(expected_beta.find("BETA"), std::string::npos);

    for (int request = 0; request < 256; ++request)
    {
        const bool use_alpha = (request % 2) == 0;
        EXPECT_EQ(
            tmpl->apply(use_alpha ? alpha : beta, true),
            use_alpha ? expected_alpha : expected_beta)
            << "compiled template retained request state at iteration " << request;
    }
}

/** @brief dict() copies a mapping or pairs, adds keyword arguments, and leaves its argument unchanged. */
TEST(Test__ChatTemplate, JinjaDictBuildsANewMapping)
{
    const auto render = [](const std::string &expression) {
        return ChatTemplate::create("{%- set a = {'x': 1, 'y': 2} -%}{%- set b = " + expression + " -%}{{ b | tojson }} {{ a | tojson }}", "", "")
            ->apply({{"user", "unused"}}, false, false);
    };
    const std::string unchanged = R"( {"x": 1, "y": 2})";
    EXPECT_EQ(render("dict(a, y=3, z='q')"), R"({"x": 1, "y": 3, "z": "q"})" + unchanged);
    EXPECT_EQ(render("dict(a)"), R"({"x": 1, "y": 2})" + unchanged);
    EXPECT_EQ(render("dict([['k', 5]], x=0)"), R"({"k": 5, "x": 0})" + unchanged);
    EXPECT_EQ(render("dict()"), "{}" + unchanged);
}

/**
 * @brief The Jinja engine runs the template inside the published DeepSeek-V4.1 GGUF, which uses more of the language than any other here.
 * @details Expected texts: encode_messages() of the model repository's encoding.py for the same messages. The server does not use this
 * template, because it differs from that encoder in other conversations (DeepSeekV41ChatEncoding.h).
 */
TEST(Test__ChatTemplate, DeepSeekV41TemplateMatchesTheOfficialEncoder)
{
    const auto tmpl = ChatTemplate::create(std::string(test::deepseek41::kGGUFChatTemplate), "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>");
    ASSERT_TRUE(tmpl->hasJinjaSupport());
    EXPECT_TRUE(tmpl->isThinkingModel());
    EXPECT_EQ(tmpl->thinkingStartTag(), "<think>");
    EXPECT_EQ(tmpl->thinkingEndTag(), "</think>");
    const std::string begin = "<｜begin▁of▁sentence｜>", effort =
        "<｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

    const std::vector<ChatMessage> one{{"user", "Name a river."}};
    EXPECT_EQ(tmpl->apply(one, true, true), begin + effort + "<｜User｜>Name a river.<｜Assistant｜><think>");
    EXPECT_EQ(tmpl->apply(one, true, false), begin + "<｜User｜>Name a river.<｜Assistant｜></think>");

    ChatMessage answer{"assistant", "Elbe"};
    answer.reasoning_content = "The Elbe is a river.";
    const std::vector<ChatMessage> two{{"system", "Answer in one word."}, {"user", "Name a river."}, answer, {"user", "Und eine Stadt? 日本"}};
    const std::string turns = "Answer in one word.<｜User｜>Name a river.<｜Assistant｜></think>Elbe<｜end▁of▁sentence｜><｜User｜>Und eine Stadt? 日本<｜Assistant｜>";
    EXPECT_EQ(tmpl->apply(two, true, true), begin + effort + turns + "<think>");
    EXPECT_EQ(tmpl->apply(two, true, false), begin + "<｜System｜>" + turns + "</think>");

    ChatMessage call{"assistant", ""};
    call.reasoning_content = "Ask the tool.";
    call.tool_calls.push_back(R"({"id":"a","type":"function","function":{"name":"weather","arguments":"{\"city\": \"Köln\", \"days\": 2}"}})");
    ChatMessage result{"tool", "rain"};
    result.tool_call_id = "a";
    const std::string tools = R"([{"type":"function","function":{"name":"weather","description":"Weather of a \"city\"","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}])";
    const std::string schema = R"(### Available Tool Schemas

{"name": "weather", "description": "Weather of a \"city\"", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>Weather in Köln?<｜Assistant｜>)";
    const std::string invocation = R"(</think>

<｜DSML｜ calls>
<｜DSML｜ invoke name="weather">
<｜DSML｜ parameter name="city" string="true">Köln</｜DSML｜ parameter>
<｜DSML｜ parameter name="days" string="false">2</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>rain</tool_result><｜Assistant｜>)";
    const std::vector<ChatMessage> withTool{{"user", "Weather in Köln?"}, call, result};
    const auto thinking = tmpl->apply(withTool, true, true, tools), direct = tmpl->apply(withTool, true, false, tools);
    EXPECT_TRUE(thinking.starts_with(begin + effort + "\n\n## Tools\n\n")) << thinking;
    EXPECT_TRUE(thinking.ends_with(schema + "<think>Ask the tool." + invocation + "<think>")) << thinking;
    EXPECT_TRUE(direct.starts_with(begin + "<｜System｜>\n\n## Tools\n\n")) << direct;
    EXPECT_TRUE(direct.ends_with(schema + invocation + "</think>")) << direct;
}

TEST(Test__ChatTemplate, JinjaExposesBoSEoSTokens)
{
    // Template that uses bos_token and eos_token
    std::string jinja_template = R"({{ bos_token }}
{%- for message in messages %}
{{ message['role'] }}: {{ message['content'] }}{{ eos_token }}
{%- endfor %})";

    auto tmpl = ChatTemplate::create(jinja_template, "<BOS>", "<EOS>");
    ASSERT_TRUE(tmpl->hasJinjaSupport());

    std::vector<ChatMessage> messages = {{"user", "Hello"}};
    std::string result = tmpl->apply(messages, false);

    EXPECT_NE(result.find("<BOS>"), std::string::npos) << "Result: " << result;
    EXPECT_NE(result.find("<EOS>"), std::string::npos) << "Result: " << result;
}

// ============================================================================
// Thinking Model Detection Tests (Jinja Differential)
// ============================================================================

TEST(Test__ChatTemplate, DetectsThinkingModelFromJinja)
{
    // Simplified thinking model template (like Qwen3.5)
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- if enable_thinking is defined and enable_thinking is true %}
<think>
{%- else %}
<think>

</think>

{%- endif %}
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "", "<|im_end|>");
    ASSERT_TRUE(tmpl->hasJinjaSupport());
    EXPECT_TRUE(tmpl->isThinkingModel())
        << "Should detect as thinking model via Jinja differential rendering";

    // Check detected tags
    EXPECT_FALSE(tmpl->thinkingStartTag().empty())
        << "Should have a thinking start tag";
    EXPECT_FALSE(tmpl->thinkingEndTag().empty())
        << "Should have a thinking end tag";
    EXPECT_NE(tmpl->thinkingEndTag().find("</think>"), std::string::npos)
        << "End tag should contain </think>, got: " << tmpl->thinkingEndTag();
}

TEST(Test__ChatTemplate, NonThinkingModelNotDetectedAsThinking)
{
    // Standard ChatML template (no enable_thinking support)
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "", "");
    ASSERT_TRUE(tmpl->hasJinjaSupport());
    EXPECT_FALSE(tmpl->isThinkingModel())
        << "Standard template should NOT be detected as thinking model";
    EXPECT_TRUE(tmpl->thinkingStartTag().empty());
    EXPECT_TRUE(tmpl->thinkingEndTag().empty());
}

TEST(Test__ChatTemplate, ThinkingModeAppendsStartTag)
{
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- if enable_thinking is defined and enable_thinking is true %}
<think>
{%- else %}
<think>

</think>

{%- endif %}
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "", "");

    std::vector<ChatMessage> messages = {{"user", "Hello"}};

    // With thinking enabled (default)
    std::string with_think = tmpl->apply(messages, true, true);
    EXPECT_NE(with_think.find("<think>"), std::string::npos)
        << "Thinking mode should include <think> tag. Result: " << with_think;

    // With thinking disabled
    std::string without_think = tmpl->apply(messages, true, false);
    // Non-thinking mode may also have tags (model-dependent) but outputs differently
    EXPECT_NE(with_think, without_think)
        << "Thinking enabled vs disabled should produce different output";
}

TEST(Test__ChatTemplate, Qwen35CommunityTemplateHonorsNonThinkingControls)
{
    auto tmpl = ChatTemplate::create(std::string(qwen35::kCommunityChatTemplate), "", "");
    ASSERT_TRUE(tmpl->hasJinjaSupport());
    ASSERT_TRUE(tmpl->isThinkingModel());

    std::vector<ChatMessage> messages = {
        {"system", "<|think_off|>\nYou are a strict JSON renderer."},
        {"user", "Return {\"answer\":\"ok\"} and no prose."},
    };

    std::string rendered = tmpl->apply(messages, true, false);
    EXPECT_EQ(rendered.find("<|think_off|>"), std::string::npos)
        << "Template control marker must not reach model input: " << rendered;
    EXPECT_NE(rendered.find("<think>\n\n</think>\n\n"), std::string::npos)
        << "Non-thinking Qwen prompts must close the thinking block before generation: "
        << rendered;

    std::string marker_overrides_true = tmpl->apply(messages, true, true);
    EXPECT_NE(marker_overrides_true.find("<think>\n\n</think>\n\n"), std::string::npos)
        << "<|think_off|> should override API thinking=true for deterministic E2E prompts: "
        << marker_overrides_true;
}

/** Preserve the complete non-thinking seed when extending the active assistant. */
TEST(Test__ChatTemplate, Qwen35AssistantContinuationPreservesNonThinkingPrefix)
{
    auto tmpl = ChatTemplate::create(std::string(qwen35::kCommunityChatTemplate), "", "");
    ASSERT_TRUE(tmpl->hasJinjaSupport());
    std::vector<ChatMessage> messages = {{"system", "Continue the story."}, {"user", "A map was found."}};
    const auto seed = tmpl->apply(messages, true, false);
    ASSERT_TRUE(seed.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    messages.push_back({"assistant", "The keeper unfolded the map."});
    const auto continuation = tmpl->apply(messages, true, false);
    EXPECT_TRUE(continuation.starts_with(seed + "The keeper unfolded the map."))
        << "An empty reasoning block is still part of the encoded prompt: " << continuation;

    // A later user query deliberately ends that active turn. Its historical
    // reasoning stripping policy remains unchanged; this is a distinct prompt.
    messages.push_back({"user", "Where did the map lead?"});
    const auto later_query = tmpl->apply(messages, true, false);
    EXPECT_NE(later_query.find("<|im_start|>assistant\nThe keeper unfolded the map.<|im_end|>"), std::string::npos);
}

/** Preserve actual reasoning for an active assistant, never invent reasoning text. */
TEST(Test__ChatTemplate, Qwen35AssistantContinuationKeepsExistingReasoning)
{
    auto tmpl = ChatTemplate::create(std::string(qwen35::kCommunityChatTemplate), "", "");
    std::vector<ChatMessage> messages = {{"user", "A map was found."}};
    const auto seed = tmpl->apply(messages, true, true);
    messages.push_back({"assistant", "<think>\nCheck the compass.\n</think>\n\nThe keeper turned north."});
    EXPECT_TRUE(tmpl->apply(messages, true, true).starts_with(
        seed + "Check the compass.\n</think>\n\nThe keeper turned north."));
}

/** @test Native templates, rather than HTTP parsing, own historical reasoning retention. */
TEST(Test__ChatTemplate, SeparateReasoningChannelRespectsNativeHistoryPolicy)
{
    auto tmpl = ChatTemplate::create(std::string(qwen35::kCommunityChatTemplate), "", "");
    ASSERT_TRUE(tmpl->hasJinjaSupport());
    ChatMessage older{"assistant", "First answer."};
    older.reasoning_content = "Older reasoning should be stripped by this Qwen3.5 template.";
    ChatMessage active{"assistant", ""};
    active.reasoning_content = "Preserve literal \\n and emoji 🧪 for the next tool turn.";
    active.tool_calls.push_back(R"({"id":"call_1","type":"function","function":{"name":"write","arguments":"{\"content\":\"123\"}"}})");
    ChatMessage tool{"tool", "Written"};
    tool.tool_call_id = "call_1";
    const std::vector<ChatMessage> messages = {
        {"user", "First task"}, older, {"user", "Second task"}, active, tool};
    for (bool thinking : {false, true})
    {
        const auto rendered = tmpl->apply(messages, true, thinking);
        EXPECT_EQ(rendered.find(*older.reasoning_content), std::string::npos);
        EXPECT_NE(rendered.find("<think>\n" + *active.reasoning_content + "\n</think>"), std::string::npos);
        EXPECT_NE(rendered.find("<function=write>\n<parameter=content>\n123\n</parameter>"), std::string::npos);
    }
}

/**
 * OpenAI carries arguments as a JSON string; the Qwen template requires a
 * structured map so it can recreate the native parameter blocks on the next
 * agent turn.
 */
TEST(Test__ChatTemplate, Qwen35ToolResultContinuationUsesNativeParameterBlocks)
{
    auto tmpl = ChatTemplate::create(std::string(qwen35::kCommunityChatTemplate), "", "");
    ASSERT_TRUE(tmpl->hasJinjaSupport());

    ChatMessage assistant{"assistant", ""};
    assistant.tool_calls.push_back(
        R"({"id":"call_weather_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}})");
    ChatMessage tool_result{"tool", R"({"temperature_c":18,"condition":"sunny"})"};
    tool_result.tool_call_id = "call_weather_1";
    tool_result.name = "get_weather";

    const std::vector<ChatMessage> messages = {
        {"user", "What is the weather in Paris?"},
        assistant,
        tool_result,
    };
    const std::string tools =
        R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])";
    const auto rendered = tmpl->apply(messages, true, false, tools);

    EXPECT_NE(rendered.find("<function=get_weather>\n<parameter=city>\nParis\n</parameter>"),
              std::string::npos)
        << rendered;
    EXPECT_NE(rendered.find("<tool_response>\n{\"temperature_c\":18,\"condition\":\"sunny\"}\n</tool_response>"),
              std::string::npos)
        << rendered;
    EXPECT_EQ(rendered.find("<function=get_weather>\n{\"city\":\"Paris\"}"),
              std::string::npos)
        << "Opaque OpenAI argument JSON must not leak into the native Qwen grammar";
}

// ============================================================================
// ChatParser Tests
// ============================================================================

TEST(Test__ChatParser, ParsesThinkingContent)
{
    // Create a thinking model template
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- if enable_thinking is defined and enable_thinking is true %}
<think>
{%- else %}
<think>

</think>

{%- endif %}
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "", "");
    ASSERT_TRUE(tmpl->isThinkingModel());

    ChatParser parser(*tmpl);
    EXPECT_TRUE(parser.expectsThinking());

    // Simulate model output: thinking + content
    auto result = parser.parse("I need to figure this out...\nLet me think.\n</think>\n\nThe answer is 42.");
    EXPECT_TRUE(result.has_reasoning);
    EXPECT_EQ(result.reasoning_content, "I need to figure this out...\nLet me think.\n");
    EXPECT_EQ(result.content, "The answer is 42.");
}

TEST(Test__ChatParser, ParsesOutputWithNoThinking)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);
    // Non-thinking model
    ChatParser parser(*tmpl);
    EXPECT_FALSE(parser.expectsThinking());

    auto result = parser.parse("Hello, I'm an assistant!");
    EXPECT_FALSE(result.has_reasoning);
    EXPECT_EQ(result.content, "Hello, I'm an assistant!");
    EXPECT_TRUE(result.reasoning_content.empty());
}

TEST(Test__ChatParser, ParsesOutputWithOnlyThinking)
{
    // Create thinking template
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- if enable_thinking is defined and enable_thinking is true %}
<think>
{%- endif %}
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "", "");
    // May or may not be detected as thinking depending on the diff
    // If start tag is detected but no end tag, use heuristic
    ChatParser parser(*tmpl);

    // If the thinking end tag was derived from start tag:
    if (parser.expectsThinking())
    {
        // Model is still thinking (no end tag in output) — everything is reasoning
        auto result = parser.parse("I'm still thinking about this...");
        // Without end tag in output, everything goes to reasoning_content
        EXPECT_TRUE(result.has_reasoning);
        EXPECT_EQ(result.reasoning_content, "I'm still thinking about this...");
        EXPECT_TRUE(result.content.empty());
    }
}

TEST(Test__ChatParser, ParsesEmptyContent)
{
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- if enable_thinking is defined and enable_thinking is true %}
<think>
{%- else %}
<think>

</think>

{%- endif %}
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "", "");
    ChatParser parser(*tmpl);

    if (parser.expectsThinking())
    {
        // Thinking content followed by end tag and nothing else
        auto result = parser.parse("Just thinking\n</think>");
        EXPECT_TRUE(result.has_reasoning);
        EXPECT_EQ(result.reasoning_content, "Just thinking\n");
        EXPECT_TRUE(result.content.empty());
    }
}

TEST(Test__ChatParser, ParsesEmptyInput)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::CHATML);
    ChatParser parser(*tmpl);

    auto result = parser.parse("");
    EXPECT_FALSE(result.has_reasoning);
    EXPECT_TRUE(result.content.empty());
}

TEST(Test__ChatParser, TrimsWhitespaceAfterEndTag)
{
    std::string jinja_template = R"(
{%- for message in messages %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
{%- if enable_thinking is defined and enable_thinking is true %}
<think>
{%- else %}
<think>

</think>

{%- endif %}
{%- endif %})";

    auto tmpl = ChatTemplate::create(jinja_template, "", "");
    ChatParser parser(*tmpl);

    if (parser.expectsThinking())
    {
        // Lots of whitespace between end tag and content
        auto result = parser.parse("thinking\n</think>\n\n\n   Answer here");
        EXPECT_TRUE(result.has_reasoning);
        EXPECT_EQ(result.content, "Answer here");
    }
}

// ============================================================================
// Sampling Defaults Tests
// ============================================================================

TEST(Test__ChatTemplate, SamplingParamsHasPenaltyFields)
{
    SamplingParams params;
    EXPECT_FLOAT_EQ(params.presence_penalty, 0.0f);
    EXPECT_FLOAT_EQ(params.frequency_penalty, 0.0f);
    EXPECT_FALSE(params.has_penalties());

    params.presence_penalty = 1.5f;
    EXPECT_TRUE(params.has_penalties());
}

TEST(Test__ChatTemplate, SamplingParamsFrequencyPenaltyTriggers)
{
    SamplingParams params;
    params.frequency_penalty = 0.5f;
    EXPECT_TRUE(params.has_penalties());
}

TEST(Test__ChatTemplate, MistralV15NativeMultiTurnToolsAndPrefixStability)
{
    auto tmpl = ChatTemplate::create(ChatTemplateType::MISTRAL_V15);
    ASSERT_EQ(tmpl->type(), ChatTemplateType::MISTRAL_V15);
    EXPECT_TRUE(tmpl->isThinkingModel());
    EXPECT_EQ(tmpl->thinkingStartTag(), "[THINK]");
    EXPECT_EQ(tmpl->thinkingEndTag(), "[/THINK]");

    const std::string tools =
        R"([{"type":"function","function":{"name":"read","strict":true,"parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])";

    ChatMessage sys("system", "You are a coding agent.");
    ChatMessage u1("user", "Read foo.txt");
    ChatMessage a1("assistant", "");
    a1.reasoning_content = "Check foo.txt.";
    a1.tool_calls.push_back(
        R"({"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"foo.txt\"}"}})");
    ChatMessage t1("tool", "hello world");
    t1.tool_call_id = "call_1";
    ChatMessage a2("assistant", "The file says hello world.");
    ChatMessage u2("user", "Thanks!");

    ChatEncodingOptions opts;
    opts.add_generation_prompt = true;
    opts.enable_thinking = true;
    opts.tools_json = tools;

    const std::string turn1 = tmpl->apply({sys, u1}, opts);
    const std::string turn2 = tmpl->apply({sys, u1, a1, t1}, opts);
    const std::string turn3 = tmpl->apply({sys, u1, a1, t1, a2, u2}, opts);

    // Prefix stability: every later turn MUST start with the exact byte sequence of turn1!
    EXPECT_EQ(turn2.compare(0, turn1.size(), turn1), 0) << "turn1:\n" << turn1 << "\nturn2:\n" << turn2;
    EXPECT_EQ(turn3.compare(0, turn2.size(), turn2), 0) << "turn2:\n" << turn2 << "\nturn3:\n" << turn3;

    // Exact Mistral V15 wire markers and sanitized tools ("strict" stripped, key order kept).
    EXPECT_EQ(turn1.find("<s>[SYSTEM_PROMPT]You are a coding agent.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"), 0u);
    EXPECT_EQ(turn1.find("\"strict\""), std::string::npos);
    EXPECT_NE(turn1.find("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Read foo.txt[/INST]"),
              std::string::npos);
    EXPECT_NE(turn2.find("[THINK]Check foo.txt.[/THINK][TOOL_CALLS]read[ARGS]{\"path\":\"foo.txt\"}</s>[TOOL_RESULTS]hello world[/TOOL_RESULTS]"),
              std::string::npos);
    EXPECT_NE(turn3.find("The file says hello world.</s>[INST]Thanks![/INST]"), std::string::npos);

    // Reasoning effort overrides ("high", "max", and enable_thinking=false -> "none").
    opts.reasoning_effort = "high";
    EXPECT_NE(tmpl->apply({u1}, opts).find("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"),
              std::string::npos);
    opts.enable_thinking = false;
    EXPECT_NE(tmpl->apply({u1}, opts).find("[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS]"),
              std::string::npos);
}
