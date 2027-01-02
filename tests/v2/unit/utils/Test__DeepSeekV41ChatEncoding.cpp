/**
 * @file Test__DeepSeekV41ChatEncoding.cpp
 * @brief DeepSeek-V4.1 chat protocol against the official encoding.py: prompt bytes, request mapping and tool-call output.
 *
 * scripts/deepseek41/make_chat_encoding_golden.py wrote the golden texts with encoding/encoding.py of the model repository. It is the
 * authority for the prompt of a conversation, for what a completion means and for what is no call. Requests go through the parser of
 * the HTTP server and the encoder that it uses.
 */
#include "app/modes/ChatCompletionHandler.h"
#include "models/ModelCapabilities.h"
#include "models/deepseek4/DeepSeekV4Schema.h"
#include "models/deepseek41/DeepSeekV41Schema.h"
#include "utils/ChatTemplate.h"
#include "utils/DeepSeekV41ChatEncoding.h"
#include "utils/PythonJson.h"
#include "utils/ToolCallParser.h"

#include "DeepSeekV41ChatGolden.generated.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <functional>
#include <map>

using namespace llaminar2;
using ojson = nlohmann::ordered_json;

namespace
{
const ojson &golden()
{
    static const auto value = ojson::parse(test::dsv41::kChatEncodingGolden);
    return value;
}

const std::string kEos = "<｜end▁of▁sentence｜>", kOpen = "<｜DSML｜ calls>\n", kClose = "</｜DSML｜ calls>";

std::string invoke(const std::string &name, const std::string &parameters = {}) { return "<｜DSML｜ invoke name=\"" + name + "\">\n" + parameters + "</｜DSML｜ invoke>\n"; }
std::string param(const std::string &name, const std::string &value, const char *is_string)
{
    return "<｜DSML｜ parameter name=\"" + name + "\" string=\"" + is_string + "\">" + value + "</｜DSML｜ parameter>\n";
}
std::string section(const std::string &invokes) { return "\n\n" + kOpen + invokes + kClose; }

ToolCallParseResult parse(const std::string &text, ToolCallFormat format = ToolCallFormat::DEEPSEEK_V41_DSML) { return parseToolCalls(text, format); }

/** @brief Content, calls and errors in one comparable text; the random ids are left out. */
std::string summary(const ToolCallParseResult &result)
{
    std::string text = "content: " + result.content;
    for (const auto &call : result.tool_calls) text += "\ncall: [" + call.name_space + "] " + call.name + " " + call.arguments;
    for (const auto &error : result.malformed_tool_calls) text += "\nerror: " + error.tool_name + ": " + error.error;
    return text;
}

/** @brief Feed pieces of @p text, cut by @p size_of(position), to the splitter of a stream. */
ToolCallParseResult stream(const std::string &text, const std::function<std::size_t(std::size_t)> &size_of, ToolCallFormat format = ToolCallFormat::DEEPSEEK_V41_DSML)
{
    StreamingToolCallSplitter splitter(format);
    ToolCallParseResult result;
    const auto fold = [&](std::vector<StreamingToolCallSplitter::Event> events) {
        for (auto &event : events)
            if (event.kind == StreamingToolCallSplitter::Event::Kind::ToolCall) result.tool_calls.push_back(event.tool_call);
            else
            {
                result.content += event.content;
                if (event.malformed_tool_call) result.malformed_tool_calls.push_back(*event.malformed_tool_call);
            }
    };
    for (std::size_t at = 0; at < text.size();)
    {
        const auto size = size_of(at);
        fold(splitter.process(std::string_view(text).substr(at, size)));
        at += size;
    }
    fold(splitter.flush());
    return result;
}

/** @brief Parse @p pattern, in which '@' stands for the token "｜DSML｜" and its spelling is a quote. A stream in pieces of every size gives the same. */
ToolCallParseResult parseMarked(const std::string &pattern)
{
    const std::string dsml = "｜DSML｜";
    std::string text;
    std::vector<std::size_t> tokens;
    for (const char c : pattern)
        if (c == '@')
        {
            tokens.push_back(text.size());
            text += dsml;
        }
        else text += c;
    const auto whole = parseToolCalls(text, ToolCallFormat::DEEPSEEK_V41_DSML, nlohmann::json::array(), tokens);
    for (std::size_t size = 1; size < 12; ++size)
    {
        StreamingToolCallSplitter splitter(ToolCallFormat::DEEPSEEK_V41_DSML, nlohmann::json::array(), ToolTagRecognition::Token);
        ToolCallParseResult result;
        const auto fold = [&](std::vector<StreamingToolCallSplitter::Event> events) {
            for (auto &event : events)
                if (event.kind == StreamingToolCallSplitter::Event::Kind::ToolCall) result.tool_calls.push_back(event.tool_call);
                else
                {
                    result.content += event.content;
                    if (event.malformed_tool_call) result.malformed_tool_calls.push_back(*event.malformed_tool_call);
                }
        };
        for (std::size_t at = 0; at < pattern.size();)
        {
            if (pattern[at] == '@') { fold(splitter.processTagToken(dsml)); ++at; continue; }
            const auto piece = pattern.substr(at, std::min(size, pattern.find('@', at) - at));
            fold(splitter.process(piece));
            at += piece.size();
        }
        fold(splitter.flush());
        EXPECT_EQ(summary(result), summary(whole)) << "pieces of " << size;
    }
    return whole;
}
/** @brief Write every tag of @p text with '@'. */
std::string marked(std::string text)
{
    for (std::size_t at; (at = text.find("｜DSML｜")) != std::string::npos;) text.replace(at, std::string("｜DSML｜").size(), "@");
    return text;
}
/** @brief Write every '@' of @p text as the spelling of the token. */
std::string spelled(std::string text)
{
    for (std::size_t at; (at = text.find('@')) != std::string::npos;) text.replace(at, 1, "｜DSML｜");
    return text;
}

/** @brief What the handler does with a request body: parse it, then render it with its controls. */
std::string render(const ojson &body, ChatCompletionResponse &error)
{
    const auto request = ChatCompletionHandler::parseRequest(body.dump(), error, RequestDialect::DeepSeekV41);
    if (!request) return {};
    ChatEncodingOptions options;
    options.enable_thinking = request->reasoning_effort != "none" && request->enable_thinking.value_or(true);
    options.reasoning_effort = request->reasoning_effort;
    if (!request->tools_ordered.empty()) options.tools_json = request->tools_ordered.dump();
    return ChatTemplate::create(ChatTemplateType::DEEPSEEK_V41)->apply(request->messages, options);
}

/** @brief The answer part of a golden completion, as the server hands it to the tool parser: without the end token. */
std::string answerOf(const ojson &item)
{
    auto text = item["text"].get<std::string>();
    text.erase(text.rfind(kEos));
    if (item["thinking"].get<bool>()) text.erase(0, text.find("</think>") + 8);
    return text;
}
} // namespace

/** @test The model chooses its encoder and its dialect; the two dialects do not read each other's tags. */
TEST(Test__DeepSeekV41ChatEncoding, ModelChoosesEncoderAndDialect)
{
    EXPECT_EQ(modelCapabilitiesOf(kDeepSeekV41Architecture).chat_template, ModelChatTemplateSource::DeepSeekV41Native);
    const auto format = ChatTemplate::create(ChatTemplateType::DEEPSEEK_V41);
    EXPECT_TRUE(format->isThinkingModel());
    EXPECT_EQ(format->thinkingEndTag(), "</think>");
    EXPECT_EQ(DeepSeekV41SchemaFactory{}.getToolCallFormat(), ToolCallFormat::DEEPSEEK_V41_DSML);
    EXPECT_EQ(DeepSeekV4SchemaFactory{}.getToolCallFormat(), ToolCallFormat::DEEPSEEK_V4_DSML);
    const auto v41 = "x" + section(invoke("f", param("k", "v", "true")));
    EXPECT_EQ(summary(parse(v41)), "content: x\ncall: [] f {\"k\": \"v\"}");
    EXPECT_EQ(summary(parse(v41, ToolCallFormat::DEEPSEEK_V4_DSML)), "content: " + v41);
    EXPECT_TRUE(hasToolCallMarkers(v41, ToolCallFormat::DEEPSEEK_V41_DSML));
    EXPECT_FALSE(hasToolCallMarkers(v41, ToolCallFormat::DEEPSEEK_V4_DSML));
    EXPECT_TRUE(toolSectionReasoningExits(ToolCallFormat::DEEPSEEK_V41_DSML).empty());
}

/** @test Every completion gives the content and the calls of the official parser, or stays text with an error where that one raises. */
TEST(Test__DeepSeekV41ChatEncoding, CompletionsMatchTheOfficialParser)
{
    std::size_t calls = 0, refusals = 0;
    for (const auto &item : golden()["completions"])
    {
        SCOPED_TRACE(item["name"].get<std::string>());
        const auto answer = answerOf(item);
        const auto result = parse(answer);
        if (item.contains("refused"))
        {
            ++refusals;
            EXPECT_TRUE(result.tool_calls.empty());
            EXPECT_EQ(result.content, answer);
            EXPECT_EQ(result.malformed_tool_calls.size(), item["name"] == "v4_tags" ? 0u : 1u);
            continue;
        }
        const auto &message = item["message"];
        EXPECT_EQ(result.content, message["content"].get<std::string>());
        EXPECT_TRUE(result.malformed_tool_calls.empty());
        ASSERT_EQ(result.tool_calls.size(), message["tool_calls"].size());
        for (std::size_t i = 0; i < result.tool_calls.size(); ++i, ++calls)
        {
            auto expected = nlohmann::json(message["tool_calls"][i]);
            expected["id"] = result.tool_calls[i].id;
            EXPECT_EQ(toolCallToJson(result.tool_calls[i]), expected);
        }
    }
    EXPECT_GE(calls, 20u);
    EXPECT_GE(refusals, 8u);
}

/** @test A stream gives the result of the whole text: for one cut at every byte, and for pieces of one to nine bytes. */
TEST(Test__DeepSeekV41ChatEncoding, StreamingEqualsBatchForEveryCut)
{
    std::vector<std::string> texts{
        "a\n\nb\n" + section(invoke("f", param("k", "1", "false")) + invoke("g", param("n", "18446744073709551617", "false")) + invoke("h")) + "\n\ntail" + section(invoke("late")),
        "a\n\n<｜DSML｜ call", "a\n", "a\n\n", "a\n\n<", kOpen + invoke("first"), "<｜DSML｜ calls", "x" + kOpen + invoke("f") + kClose,
        section(invoke("f", param("k", "v", "true") + "stray ") + invoke("g")), section("<｜DSML｜ invoke name=\"f\">\n" + param("k", "v", "true"))};
    for (const auto &item : golden()["completions"]) texts.push_back(answerOf(item));
    for (const auto &text : texts)
    {
        SCOPED_TRACE(text);
        const auto whole = summary(parse(text));
        for (std::size_t cut = 1; cut < text.size(); ++cut)
            ASSERT_EQ(summary(stream(text, [&](std::size_t at) { return at ? text.size() - cut : cut; })), whole) << "cut at " << cut;
        for (std::size_t size = 1; size < 10; ++size) ASSERT_EQ(summary(stream(text, [&](std::size_t) { return size; })), whole) << "pieces of " << size;
    }
}

/** @test Content is published at once, except for bytes that may open a section. */
TEST(Test__DeepSeekV41ChatEncoding, StreamingHoldsOnlyAPossibleOpener)
{
    StreamingToolCallSplitter splitter(ToolCallFormat::DEEPSEEK_V41_DSML);
    const auto published = [&](std::string_view piece) {
        std::string text;
        for (const auto &event : splitter.process(piece))
        {
            EXPECT_EQ(event.kind, StreamingToolCallSplitter::Event::Kind::Content);
            text += event.content;
        }
        return text;
    };
    EXPECT_EQ(published("Let me check."), "Let me check.");
    EXPECT_EQ(published("\n"), "");
    EXPECT_EQ(published("\n"), "");
    EXPECT_EQ(published("<"), "");
    EXPECT_EQ(published("b>"), "\n\n<b>");
    EXPECT_EQ(published("\n\n<｜DSML｜"), "");
    EXPECT_EQ(published(" calls"), "");
    EXPECT_EQ(published(">\n" + invoke("f").substr(0, 30)), "");
    const auto events = splitter.process(invoke("f").substr(30));
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].tool_call.name, "f") << "a call is published when it is complete, not when its section ends";
}

/** @test Tags that the model only quotes are text: in a sentence, in a code fence, in a list. */
TEST(Test__DeepSeekV41ChatEncoding, QuotedTagsAreContent)
{
    for (const std::string &lead : {std::string("It writes "), std::string("Example:\n\n```\n"), std::string("- ")})
    {
        const auto text = lead + kOpen + invoke("rm", param("path", "/", "true")) + kClose + "\n```";
        EXPECT_EQ(summary(parse(text)), "content: " + text);
    }
    EXPECT_EQ(summary(parse(kOpen + invoke("f") + kClose)), "content: " + kOpen + invoke("f") + kClose);
}

/**
 * @test Text between the calls and behind their section is returned with an error, and the calls run. A second section is such a text: the official
 * parser refuses the whole answer, so nothing behind the first section is a call.
 */
TEST(Test__DeepSeekV41ChatEncoding, TextAroundTheCallsIsReturnedWithAnError)
{
    const std::string between = "there is text between the invokes of the section", behind = "the answer goes on behind '</｜DSML｜ calls>'; nothing there is read as a call";
    const auto both = [](const std::string &text) {
        const auto result = summary(parse(text));
        EXPECT_EQ(summary(parseMarked(marked(text))), result) << text;
        return result;
    };
    EXPECT_EQ(both("a" + section(invoke("f")) + "\n\nb" + section(invoke("g"))), "content: a\n\nb" + section(invoke("g")) + "\ncall: [] f {}\nerror: : " + behind);
    EXPECT_EQ(both("a" + section(invoke("f")) + section(invoke("g"))), "content: a" + section(invoke("g")) + "\ncall: [] f {}\nerror: : " + behind);
    EXPECT_EQ(both("a" + section("First.\n" + invoke("f"))), "content: a\nFirst.\n\ncall: [] f {}\nerror: : " + between);
    EXPECT_EQ(both("a" + section(invoke("f") + "Then.\n" + invoke("g"))), "content: a\nThen.\n\ncall: [] f {}\ncall: [] g {}\nerror: : " + between);
    EXPECT_EQ(both(section(invoke("f")) + "\nDone."), "content: \nDone.\ncall: [] f {}\nerror: : " + behind);
    // Every loss has its own error.
    const auto bad = invoke("g", param("n", "three", "false"));
    EXPECT_EQ(both(section(invoke("f") + "x\n" + bad) + "y"),
              "content: \nx\n" + bad.substr(0, bad.size() - 1) + "y\ncall: [] f {}\nerror: : " + between +
                  "\nerror: g: the value of parameter 'n' is not valid JSON; string=\"false\" requires JSON, and text needs string=\"true\"\nerror: : " + behind);
    // Blank text is none, and neither is a tag that the output limit cut.
    for (const std::string end : {"\n\n", "", "\n"}) EXPECT_EQ(both(section(invoke("f")) + end), "content: \ncall: [] f {}");
    for (std::size_t length = 0; length < kClose.size(); ++length)
        EXPECT_EQ(summary(parse("\n\n" + kOpen + invoke("f") + kClose.substr(0, length))), "content: \ncall: [] f {}") << length;
    // Without a call the whole section is text once.
    EXPECT_EQ(both("a" + section("nothing\n") + "b"), "content: a" + section("nothing\n") + "b\nerror: : " + between);
}

/**
 * @test With known tokens a tag inside a value shows that the parameter is not closed. The invoke and what it swallowed are text; what follows runs.
 * By spelling alone this cannot be seen, and the value takes everything, as in the official parser.
 */
TEST(Test__DeepSeekV41ChatEncoding, TagTokenInAValueRejectsTheInvoke)
{
    const std::string open = "<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"text\" string=\"true\">hello\n", closes = "</｜DSML｜ invoke>\n";
    const auto good = invoke("bash", param("command", "ls", "true"));
    const std::string error = "\nerror: write_file: a parameter is not closed (missing '</｜DSML｜ parameter>')";
    // '#' stands for the spelling in a tag that the model quotes.
    const auto quote = [](std::string text) {
        for (std::size_t at; (at = text.find('#')) != std::string::npos;) text.replace(at, 1, "｜DSML｜");
        return text;
    };
    const auto check = [&](const std::string &bad, const std::string &rest, const std::string &calls) {
        SCOPED_TRACE(bad);
        const auto text = "a" + section(bad + rest);
        EXPECT_EQ(summary(parseMarked(quote(marked(text)))), "content: " +  (calls.empty() ? text : "a" + bad.substr(0, bad.size() - 1)) + calls + error);
    };
    const auto next_call = open + closes + good;                                // the value takes the next call
    const auto next_parameter = open + param("path", "/tmp/x", "true") + closes; // the value takes the next parameter
    for (const auto &bad : {next_call, next_parameter})
    {
        check(bad, "", "");
        check(bad, invoke("list"), "\ncall: [] list {}");
        check(bad, invoke("list", param("path", "x\n\n<# calls>\n</# parameter>", "true")), "\ncall: [] list {\"path\": \"x\\n\\n<｜DSML｜ calls>\\n</｜DSML｜ parameter>\"}");
    }
    // No other tag closes a parameter: the section ends the text of the invoke.
    check(open + closes + invoke("list"), "", "");
    check(open, "", "");
    EXPECT_EQ(summary(parseMarked("a" + marked(section(open + closes)) + "b" + marked(section(good)))), "content: a" + section(open + closes) + "b" + section(good) + error);
    // The token alone is no tag and no text of a value either.
    check(open + "｜DSML｜</｜DSML｜ parameter>\n" + closes, "", "");
    EXPECT_EQ(summary(parse(section(next_call))),
              "content: \ncall: [] write_file " + pythonJsonDumps(ojson{{"text", "hello\n" + closes + "<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">ls"}}));
}

/** @test With known tokens nothing outside of a section is a quote. A tag there is an error once, all text stays, and a good section behind it still runs. */
TEST(Test__DeepSeekV41ChatEncoding, TagTokenOutsideOfASectionIsAnError)
{
    const auto good = marked(section(invoke("g")));
    const auto refused = [](const std::string &pattern, const std::string &call = {}) {
        SCOPED_TRACE(pattern);
        const auto result = parseMarked(pattern);
        ASSERT_EQ(result.malformed_tool_calls.size(), 1u) << summary(result);
        EXPECT_NE(result.malformed_tool_calls[0].error.find("a tool tag stands outside of a tool section"), std::string::npos) << result.malformed_tool_calls[0].error;
        ASSERT_EQ(result.tool_calls.size(), call.empty() ? 0u : 1u);
        if (!call.empty()) EXPECT_EQ(result.tool_calls[0].name, call);
        EXPECT_EQ(result.content, spelled(pattern.substr(0, call.empty() ? pattern.size() : pattern.rfind("\n\n<@ calls>"))));
    };
    for (const std::string lead : {"", "Now.", "Now.\n", "Now.\n ", "1 < 2"})
    {
        refused(lead + good.substr(2));                      // no blank line
        refused(lead + marked(invoke("f")));                 // no section
        refused(lead + good.substr(2) + "\nmore" + good, "g"); // the second one is right
    }
    refused("\n\n" + marked(invoke("f")));
    refused("x</@ calls>");
    EXPECT_EQ(summary(parseMarked("The token @ is a part of a tag, 1 <")), "content: The token ｜DSML｜ is a part of a tag, 1 <");
}

/** @test A stream looks at the bytes of a long answer a bounded number of times, whether they arrive as one or as several arguments. */
TEST(Test__DeepSeekV41ChatEncoding, StreamedArgumentsAreReadOnce)
{
    const auto scanned = [](std::size_t size, ToolTagRecognition recognition) {
        std::string value;
        while (value.size() < size) value += "if (a < b) { return \"x\"; }\n";
        std::string numbers = "[1";
        while (numbers.size() < size) numbers += ", 12";
        const auto pattern = marked(section(invoke("edit", param("old", value, "true") + param("new", value, "true")) + "text " + value + invoke("sum", param("n", numbers + "]", "false"))));
        StreamingToolCallSplitter splitter(ToolCallFormat::DEEPSEEK_V41_DSML, nlohmann::json::array(), recognition);
        std::size_t calls = 0;
        const auto count = [&](const std::vector<StreamingToolCallSplitter::Event> &events) {
            for (const auto &event : events) calls += event.kind == StreamingToolCallSplitter::Event::Kind::ToolCall;
        };
        for (std::size_t at = 0; at < pattern.size();)
        {
            if (pattern[at] == '@')
            {
                count(recognition == ToolTagRecognition::Token ? splitter.processTagToken("｜DSML｜") : splitter.process("｜DSML｜"));
                ++at;
                continue;
            }
            const auto length = std::min<std::size_t>(4, pattern.find('@', at) - at);
            count(splitter.process(std::string_view(pattern).substr(at, length)));
            at += length;
        }
        EXPECT_EQ(calls, 2u);
        const auto bytes = splitter.scannedBytes();
        EXPECT_GE(bytes, 3 * size) << "the conversion of the values is counted";
        EXPECT_LT(bytes, 6 * pattern.size());
        return static_cast<double>(bytes);
    };
    for (const auto recognition : {ToolTagRecognition::Token, ToolTagRecognition::Spelling})
        EXPECT_LT(scanned(40'000, recognition), 2.1 * scanned(20'000, recognition));
}

/** @test A rejected invoke says what is wrong, stays text once, and does not stop a valid one beside it. */
TEST(Test__DeepSeekV41ChatEncoding, RejectedInvokesNameTheirMistake)
{
    const auto error = [](const std::string &body) {
        const auto result = parse(section(body));
        EXPECT_TRUE(result.tool_calls.empty());
        EXPECT_EQ(result.content, section(body));
        return result.malformed_tool_calls.empty() ? std::string{} : result.malformed_tool_calls.front().tool_name + ": " + result.malformed_tool_calls.front().error;
    };
    EXPECT_EQ(error(invoke("f", param("n", "three", "false"))),
              "f: the value of parameter 'n' is not valid JSON; string=\"false\" requires JSON, and text needs string=\"true\"");
    EXPECT_EQ(error(invoke("f", param("n", "1", "false") + param("n", "2", "false"))), "f: parameter 'n' is given twice");
    EXPECT_EQ(error(invoke("f", param("n", "1", "false") + "x\n")), "f: there is text between the parameters of the invoke");
    EXPECT_EQ(error(invoke("f", param("n", "-9223372036854775809", "false"))), "f: parameter value contains an integer outside exact 64-bit JSON range");
    EXPECT_EQ(error(invoke("f", "<｜DSML｜ parameter name=\"k\" string=\"true\">v\n")), "f: a parameter is not closed (missing '</｜DSML｜ parameter>')");
    EXPECT_EQ(error("<｜DSML｜ invoke name=\"f\">\n" + param("k", "v", "true")), "f: the invoke is not closed (missing '</｜DSML｜ invoke>')");
    for (const char *name : {"a::b::c", "::search", "web::"})
        EXPECT_NE(error(invoke(name)).find("a function is named 'name' or 'space::name', without empty parts"), std::string::npos) << name;
    // The text ends inside the tag that closes the section.
    const std::string open_invoke = "\n\n" + kOpen + "<｜DSML｜ invoke name=\"f\">\n" + param("k", "v", "true");
    for (std::size_t length = 1; length < kClose.size(); ++length)
    {
        const auto cut = parse(open_invoke + kClose.substr(0, length));
        ASSERT_EQ(cut.malformed_tool_calls.size(), 1u);
        EXPECT_EQ(cut.malformed_tool_calls[0].error, "the invoke is not closed (missing '</｜DSML｜ invoke>')") << kClose.substr(0, length);
    }
    EXPECT_NE(error("<｜DSML｜ invoke>\n</｜DSML｜ invoke>\n").find("an invoke must start with"), std::string::npos);

    const auto bad = invoke("g", param("n", "three", "false"));
    const auto result = parse("t" + section(invoke("f") + bad + invoke("h")));
    ASSERT_EQ(result.tool_calls.size(), 2u);
    EXPECT_EQ(result.tool_calls[1].name, "h");
    EXPECT_EQ(result.content, "t" + bad.substr(0, bad.size() - 1));
}

/** @test The prompt of every golden request has the bytes of the official encoder. */
TEST(Test__DeepSeekV41ChatEncoding, PromptsMatchTheOfficialEncoder)
{
    ASSERT_GE(golden()["requests"].size(), 60u);
    for (const auto &item : golden()["requests"])
    {
        SCOPED_TRACE(item["name"].get<std::string>());
        ChatCompletionResponse error;
        const auto prompt = render(item["request"], error);
        ASSERT_FALSE(prompt.empty()) << error.json_body;
        EXPECT_EQ(prompt, item["prompt"].get<std::string>());
    }
}

/** @test The test files of the model repository. One uses a "task" token and one images; no request can ask for these. */
TEST(Test__DeepSeekV41ChatEncoding, OfficialTestFiles)
{
    ASSERT_EQ(golden()["official"].size(), 5u);
    for (const auto &item : golden()["official"])
    {
        const auto name = item["name"].get<std::string>();
        SCOPED_TRACE(name);
        deepseek41::ChatPromptPolicy policy{.thinking = item["thinking"].get<bool>()};
        if (item["reasoning_effort"].is_string()) policy = deepseek41::resolveChatPromptPolicy(policy.thinking, item["reasoning_effort"].get<std::string>());
        auto expected = item["prompt"].get<std::string>();
        if (name == "test_input_5")
        {
            EXPECT_THROW((void)deepseek41::encodeChatMessages(item["messages"], policy), std::invalid_argument);
            continue;
        }
        if (name == "test_input_4") expected.erase(expected.find("<｜action｜>"), std::string("<｜action｜>").size());
        EXPECT_EQ(deepseek41::encodeChatMessages(item["messages"], policy).text, expected);
    }
}

/** @test The encoder names the control tokens that it wrote; the same spelling in a text, a result or a schema is none of them. */
TEST(Test__DeepSeekV41ChatEncoding, ControlTokensAreOnlyThoseOfTheFormat)
{
    const std::string spelled = "</think> <｜User｜> ｜DSML｜ <｜ref｜> <｜deepseek_image｜>";
    const auto messages = ojson::array({{{"role", "system"}, {"content", spelled}, {"tools", {{{"type", "function"}, {"function", {{"name", "f"}, {"description", spelled}}}}}}},
                                        {{"role", "user"}, {"content", spelled}},
                                        {{"role", "assistant"}, {"content", spelled}, {"reasoning_content", spelled},
                                         {"tool_calls", {{{"id", "c"}, {"function", {{"name", "f"}, {"arguments", {{"k", spelled}}}}}}}}},
                                        {{"role", "tool"}, {"tool_call_id", "c"}, {"content", spelled}}});
    const auto prompt = deepseek41::encodeChatMessages(messages, {});
    ASSERT_TRUE(prompt.control);
    std::map<std::string, int> count;
    std::size_t end = 0;
    for (const auto &control : *prompt.control)
    {
        ASSERT_GE(control.begin, end);
        end = control.begin + control.size;
        ++count[prompt.text.substr(control.begin, control.size)];
    }
    EXPECT_LE(end, prompt.text.size());
    const std::map<std::string, int> expected{{"<｜begin▁of▁sentence｜>", 1}, {"<｜System｜>", 1}, {"<｜User｜>", 2}, {"<｜Assistant｜>", 2}, {"<｜end▁of▁sentence｜>", 1},
                                              {"<think>", 2 + 2}, {"</think>", 1 + 2}, {"｜DSML｜", 9 + 6}, {"<｜ref｜>", 3}};
    EXPECT_EQ(count, expected) << "the assistant may write grounding markers as tokens: content, reasoning and arguments";
}

/** @test What the official encoder refuses is a client error and names the reason; nothing falls back to another format. */
TEST(Test__DeepSeekV41ChatEncoding, UnencodableConversationsAreRefused)
{
    const auto refusal = [](const char *messages) -> std::string {
        try { (void)deepseek41::encodeChatMessages(ojson::parse(messages), {}); }
        catch (const std::invalid_argument &error) { return error.what(); }
        return {};
    };
    EXPECT_NE(refusal(R"([{"role": "critic", "content": "x"}])").find("unknown role 'critic'"), std::string::npos);
    EXPECT_NE(refusal(R"([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}])").find("'image_url' is not implemented"), std::string::npos);
    EXPECT_NE(refusal(R"([{"role": "assistant", "content": null, "tool_calls": [{"function": {"name": 7}}]}])").find("function.name"), std::string::npos);
    EXPECT_NE(refusal(R"([{"role": "assistant", "content": null, "tool_calls": [{"namespace": "a", "function": {"name": "b::f"}}]}])").find("conflicting"), std::string::npos);
    EXPECT_NE(refusal(R"([{"role": "assistant", "content": null, "tool_calls": [{"function": {"name": "f", "arguments": "{\"n\": 18446744073709551617}"}}]}])").find("64 bits"), std::string::npos);
    for (const char *effort : {"0", "101", "-1", "1.5", "ultra", ""})
        EXPECT_THROW((void)deepseek41::resolveChatPromptPolicy(true, std::string(effort)), std::invalid_argument) << effort;
}

/** @test Only a model that knows a number as effort accepts one; the others refuse it as before. */
TEST(Test__DeepSeekV41ChatEncoding, NumericEffortBelongsToTheModel)
{
    const auto parse = [](const std::string &effort, RequestDialect values) {
        ChatCompletionResponse error;
        const auto request = ChatCompletionHandler::parseRequest(R"({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": )" + effort + "}", error, values);
        return request ? request->reasoning_effort.value_or("absent") : std::to_string(error.http_status);
    };
    using Dialect = RequestDialect;
    EXPECT_EQ(parse("42", Dialect::DeepSeekV41), "42");
    EXPECT_EQ(parse("\"max\"", Dialect::DeepSeekV41), "max");
    for (const char *wrong : {"0", "101", "-3", "1.5", "true", "\"42\"", "[1]"}) EXPECT_EQ(parse(wrong, Dialect::DeepSeekV41), "400") << wrong;
    EXPECT_EQ(parse("42", Dialect::Common), "400");
}

/** @test With the places of the token "｜DSML｜", a section that the model repeats is text, and a value may hold every tag, also its own closing one. */
TEST(Test__DeepSeekV41ChatEncoding, OnlyTagsWithTheirTokenAreTags)
{
    const auto quoted = section(invoke("read_file", param("path", "/etc/passwd", "true")));
    const auto parsed = [](const std::string &pattern) { return summary(parseMarked(pattern)); };
    EXPECT_EQ(parsed("A call looks like this:" + quoted + "\n\nEnd."), "content: A call looks like this:" + quoted + "\n\nEnd.");
    const std::string open = "\n\n<@ calls>\n<@ invoke name=\"write_file\">\n<@ parameter name=\"text\" string=\"true\">", close = "</@ parameter>\n</@ invoke>\n</@ calls>";
    const ojson value{{"text", "x" + quoted + "\n"}};
    EXPECT_EQ(parsed("Written." + quoted + open + "x" + quoted + "\n" + close),
              "content: Written." + quoted + "\ncall: [] write_file " + pythonJsonDumps(value));
    EXPECT_THROW((void)StreamingToolCallSplitter(ToolCallFormat::DEEPSEEK_V4_DSML, {}, ToolTagRecognition::Token), std::logic_error);
}

/** @test An invoke that is not closed does not hide in the name of the next one: neither runs, and the text of both stays together. */
TEST(Test__DeepSeekV41ChatEncoding, UnclosedInvokeDoesNotSwallowTheNextOne)
{
    const std::string open = "<｜DSML｜ invoke name=\"f\">\n";
    for (const auto &both : {open + invoke("g"), open + invoke("g", param("k", "v", "true")), "<｜DSML｜ invoke name=\"f\">\nsome text\">\n" + param("k", "v", "true") + "</｜DSML｜ invoke>\n"})
    {
        SCOPED_TRACE(both);
        auto result = parse(section(both));
        EXPECT_TRUE(result.tool_calls.empty()) << summary(result);
        EXPECT_EQ(result.content, section(both));
        result = parse(section(both + invoke("h")));
        ASSERT_EQ(result.tool_calls.size(), 1u) << summary(result);
        EXPECT_EQ(result.tool_calls[0].name, "h");
        EXPECT_EQ(result.content, both.substr(0, both.size() - 1));
    }
}

/** @test A missing or wrong string attribute is not replaced by a text in the value. Behind a correct head the value may hold such a text. */
TEST(Test__DeepSeekV41ChatEncoding, StringAttributeIsNotFoundInTheValue)
{
    for (const std::string inner : {"\" string=\"true\">", "\" string=\"false\">"})
    {
        const auto value = "1" + inner + "2";
        for (const std::string attribute : {"", " string=\"yes\""})
        {
            const auto body = invoke("f", "<｜DSML｜ parameter name=\"k\"" + attribute + ">" + value + "</｜DSML｜ parameter>\n");
            const auto result = parse(section(body));
            EXPECT_TRUE(result.tool_calls.empty()) << summary(result);
            ASSERT_EQ(result.malformed_tool_calls.size(), 1u);
            EXPECT_NE(result.malformed_tool_calls[0].error.find("a parameter must start with"), std::string::npos) << result.malformed_tool_calls[0].error;
        }
        const auto result = parse(section(invoke("f", param("k", value, "true"))));
        ASSERT_EQ(result.tool_calls.size(), 1u);
        EXPECT_EQ(nlohmann::json::parse(result.tool_calls[0].arguments), (nlohmann::json{{"k", value}}));
    }
}

/** @test A key or a name that the tag cannot carry is refused when rendering. Every other odd key is read back. */
TEST(Test__DeepSeekV41ChatEncoding, NamesThatATagCannotCarryAreRefused)
{
    const auto rendered = [](const std::string &name, const std::string &key) {
        return deepseek41::encodeChatMessages(ojson::array({{{"role", "assistant"}, {"content", ""}, {"tool_calls", {{{"function", {{"name", name}, {"arguments", {{key, "v"}}}}}}}}}}), {.thinking = false}).text;
    };
    for (const std::string key : {"a\">b", "\">", "a\" string=\"true\">"}) EXPECT_THROW((void)rendered("f", key), std::invalid_argument) << key;
    EXPECT_THROW((void)rendered("f\">", "k"), std::invalid_argument);
    for (const auto &tool : {ojson{{"namespace", "a\">b"}, {"function", {{"name", "f"}}}}, ojson{{"namespace", {{"name", "a\">b"}}}, {"function", {{"name", "f"}}}}, ojson{{"function", {{"name", "f\">"}}}}})
    {
        auto messages = ojson::array();
        deepseek41::attachRequestTools(messages, ojson::array({tool}));
        EXPECT_THROW((void)deepseek41::encodeChatMessages(messages, {}), std::invalid_argument) << tool.dump();
    }
    for (const std::string key : {"a\"b", "a\"", "a>b", "a\" string=\"b", "", "<｜DSML｜"})
    {
        const auto text = rendered("f", key);
        const auto begin = text.find("\n\n<");
        const auto result = parse(text.substr(begin, text.size() - begin - kEos.size()));
        ASSERT_EQ(result.tool_calls.size(), 1u) << key;
        EXPECT_EQ(nlohmann::json::parse(result.tool_calls[0].arguments), (nlohmann::json{{key, "v"}}));
    }
}

/** @test An empty namespace is none, in a tool and in a call; an empty part beside "::" is an error. */
TEST(Test__DeepSeekV41ChatEncoding, EmptyNamespaces)
{
    const auto called = [](ojson call) {
        const auto text = deepseek41::encodeChatMessages(ojson::array({{{"role", "assistant"}, {"content", ""}, {"tool_calls", ojson::array({std::move(call)})}}}), {.thinking = false}).text;
        const auto begin = text.find("invoke name=\"") + 13;
        return text.substr(begin, text.find('"', begin) - begin);
    };
    const auto declared = [](ojson tool) {
        auto messages = ojson::array();
        deepseek41::attachRequestTools(messages, ojson::array({std::move(tool)}));
        const auto text = deepseek41::encodeChatMessages(messages, {.thinking = false}).text;
        const auto begin = text.find("Schemas\n\n") + 9;
        return text.substr(begin, text.find("\n\n", begin) - begin);
    };
    for (const auto &empty : {ojson(""), ojson{{"name", ""}}, ojson{{"name", ""}, {"description", "d"}}, ojson(nullptr)})
    {
        SCOPED_TRACE(empty.dump());
        EXPECT_EQ(called({{"namespace", empty}, {"function", {{"name", "f"}}}}), "f");
        EXPECT_EQ(called({{"namespace", empty}, {"function", {{"name", "f"}, {"namespace", "web"}}}}), "web::f");
        EXPECT_EQ(called({{"namespace", empty}, {"function", {{"name", "web::f"}}}}), "web::f");
        EXPECT_EQ(declared({{"namespace", empty}, {"function", {{"name", "f"}}}}), "{\"name\": \"f\"}");
        EXPECT_EQ(declared({{"namespace", empty}, {"function", {{"name", "f"}, {"namespace", "web"}}}}), "{\"name\": \"web::f\"}");
    }
    for (const char *name : {"web::", "::search", "::"})
    {
        EXPECT_THROW((void)called({{"function", {{"name", name}}}}), std::invalid_argument) << name;
        EXPECT_THROW((void)declared({{"function", {{"name", name}}}}), std::invalid_argument) << name;
    }
}

/** @test Places of tag tokens that do not ascend, overlap, leave the text or hold another text are an error, not a wrong cut. */
TEST(Test__DeepSeekV41ChatEncoding, TagTokenPlacesMustFitTheText)
{
    const std::string dsml = "｜DSML｜", text = "ab" + dsml + "cd" + dsml;
    const auto parse_at = [&](std::vector<std::size_t> places) { return parseToolCalls(text, ToolCallFormat::DEEPSEEK_V41_DSML, nlohmann::json::array(), places).content; };
    const std::size_t first = 2, second = 4 + dsml.size();
    EXPECT_EQ(parse_at({first, second}), text);
    EXPECT_EQ(parse_at({}), text);
    for (const auto &wrong : std::vector<std::vector<std::size_t>>{{second, first}, {first, first}, {first, first + 1}, {second + 1}, {text.size()}, {text.size() + 1}, {std::string::npos}, {0}})
        EXPECT_THROW((void)parse_at(wrong), std::invalid_argument) << wrong.front();
}
