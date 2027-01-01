/**
 * @file Test__DeepSeekV41ChatEncoding.cpp
 * @brief DeepSeek-V4.1 chat protocol against the official encoding.py: tool-call output.
 *
 * scripts/deepseek41/make_chat_encoding_golden.py wrote the golden texts with encoding/encoding.py of the model repository. It is the
 * authority for what a completion means and for what is no call.
 */
#include "models/deepseek4/DeepSeekV4Schema.h"
#include "models/deepseek41/DeepSeekV41Schema.h"
#include "utils/ToolCallParser.h"

#include "DeepSeekV41ChatGolden.generated.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <functional>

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

/** @brief The answer part of a golden completion, as the server hands it to the tool parser: without the end token. */
std::string answerOf(const ojson &item)
{
    auto text = item["text"].get<std::string>();
    text.erase(text.rfind(kEos));
    if (item["thinking"].get<bool>()) text.erase(0, text.find("</think>") + 8);
    return text;
}
} // namespace

/** @test The schema of a model chooses its dialect; the two dialects do not read each other's tags. */
TEST(Test__DeepSeekV41ChatEncoding, SchemaChoosesTheDialect)
{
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
    // Without a preceding byte the reasoning splitter may have removed the blank line.
    EXPECT_EQ(summary(parse(kOpen + invoke("f") + kClose)), "content: \ncall: [] f {}");
}

/** @test The section ends the turn: what follows is neither content nor a call. */
TEST(Test__DeepSeekV41ChatEncoding, NothingBehindTheSectionIsACall)
{
    EXPECT_EQ(summary(parse("a" + section(invoke("f")) + "\n\nb" + section(invoke("g")))), "content: a\ncall: [] f {}");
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
    EXPECT_EQ(error(invoke("a::b::c")), "b::c: a function name holds at most one namespace, as in 'space::name'");
    EXPECT_NE(error("<｜DSML｜ invoke>\n</｜DSML｜ invoke>\n").find("an invoke must start with"), std::string::npos);

    const auto bad = invoke("g", param("n", "three", "false"));
    const auto result = parse("t" + section(invoke("f") + bad + invoke("h")));
    ASSERT_EQ(result.tool_calls.size(), 2u);
    EXPECT_EQ(result.tool_calls[1].name, "h");
    EXPECT_EQ(result.content, "t" + bad.substr(0, bad.size() - 1));
}
