/**
 * @file Test__DeepSeekV41ChatServer.cpp
 * @brief DeepSeek-V4.1 conversations through the chat completion handler: text of the model in, OpenAI message out, and back into a prompt.
 *
 * The model is a list of text pieces. Everything else is the code of the server: request parser, prompt encoder, reasoning and tool-call
 * splitters, response and stream. The golden completions come from the official encoding.py (scripts/deepseek41/make_chat_encoding_golden.py).
 */
#include "app/modes/ChatCompletionHandler.h"
#include "app/modes/ServingBatchDriver.h"
#include "mocks/MockOrchestrationRunner.h"
#include "mocks/MockTokenizer.h"
#include "utils/ChatTemplate.h"

#include "DeepSeekV41ChatGolden.generated.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <optional>
#include <set>

using namespace llaminar2;
using ::testing::_;
using ::testing::Return;
using ojson = nlohmann::ordered_json;

namespace
{
/** @brief Renders with the encoder of the model and keeps the prompts. */
class PromptRecorder final : public testing::NiceMock<test::MockTokenizer>
{
public:
    using MockTokenizer::encodeChat;
    std::vector<int> encodeChat(const std::vector<ChatMessage> &messages, const ChatEncodingOptions &options) const override
    {
        const auto prompt = format->render(messages, options);
        prompts.push_back(prompt.text);
        auto &written = tagged.emplace_back(prompt.text);
        for (auto control = prompt.control->rbegin(); control != prompt.control->rend(); ++control)
            if (prompt.text.compare(control->begin, control->size, "｜DSML｜") == 0) written.replace(control->begin, control->size, "\x02");
        return {1, 2, 3};
    }
    std::unique_ptr<ChatTemplate> format = ChatTemplate::create(ChatTemplateType::DEEPSEEK_V41);
    mutable std::vector<std::string> prompts;
    mutable std::vector<std::string> tagged; ///< The prompts with kTag in place of every tool tag that is a token.
};

/** @brief What a client sees of one answer, from a response or put together from its stream. */
struct Answer
{
    int status = 0;
    ojson message = {{"role", "assistant"}};
    std::string finish, error;
    std::size_t tokens = 0; ///< Generated ones of a response.
};

class DeepSeekV41ChatServer : public testing::Test
{
protected:
    void SetUp() override
    {
        runner_.simulateInitialized();
        ON_CALL(runner_, maybeApplyMoERebalance(_)).WillByDefault(Return(true));
        ON_CALL(runner_, requestRuntimeSummary()).WillByDefault(Return(RequestRuntimeSummary{}));
        ON_CALL(runner_, getToolCallFormat()).WillByDefault(Return(ToolCallFormat::DEEPSEEK_V41_DSML));
        ON_CALL(runner_, prefill(_)).WillByDefault(Return(true));
        ON_CALL(runner_, decodeStep()).WillByDefault([this] {
            GenerationResult result;
            result.is_complete = next_ == pieces_.size() || pieces_[next_].empty();
            result.tokens = {result.is_complete ? 0 : pieces_[next_] == kClose ? kThinkEnd : pieces_[next_] == kTag ? kDsml : static_cast<int>(next_) + 1};
            ++next_;
            return result;
        });
        ON_CALL(tokenizer_, hasChatTemplate()).WillByDefault(Return(true));
        ON_CALL(tokenizer_, getChatTemplate()).WillByDefault(testing::ReturnRef(*tokenizer_.format));
        ON_CALL(tokenizer_, is_stop_token(_)).WillByDefault(Return(false));
        ON_CALL(tokenizer_, decode_token(_)).WillByDefault([this](int token) {
            return token == kThinkEnd ? "</think>" : token == kDsml ? "｜DSML｜" : pieces_.at(static_cast<std::size_t>(token) - 1);
        });
        ON_CALL(tokenizer_, encode("</think>", false, false)).WillByDefault(Return(std::vector<int>{kThinkEnd}));
        ON_CALL(tokenizer_, encode("｜DSML｜", false, false)).WillByDefault(Return(std::vector<int>{kDsml}));
        ON_CALL(tokenizer_, encode("<｜User｜>", false, false)).WillByDefault(Return(std::vector<int>{kUser}));
        std::string error;
        ASSERT_TRUE(driver_.start(error)) << error;
        attach();
    }

    /** @brief The handler reads the properties of the model when the session is attached. */
    void attach()
    {
        handler_.setGenerationLaneFactory([this] { return driver_.makeLane(); }, [this](const std::function<void(IOrchestrationRunner &)> &access) { driver_.call(access); });
    }

    void useToolFormat(ToolCallFormat format)
    {
        ON_CALL(runner_, getToolCallFormat()).WillByDefault(Return(format));
        attach();
    }

    /** @brief Write every tag of a complete section with its token, as the model does, and leave what its values and the text before it hold as text. */
    static std::string withTokens(const std::string &text)
    {
        const std::string dsml = "｜DSML｜", close = "</" + dsml + " parameter>";
        auto at = text.find("\n\n<" + dsml + " calls>\n<" + dsml + " invoke name=");
        if (at == std::string::npos) return text;
        auto written = text.substr(0, at);
        for (bool value = false; at < text.size();)
        {
            auto next = value ? text.find(close, at) : text.find(dsml, at);
            if (next == std::string::npos) return written + text.substr(at);
            if (value) next += 2;
            written += text.substr(at, next - at) + kTag;
            at = next + dsml.size();
            value = !value && text[next - 1] == '<' && text.compare(at, 10, " parameter") == 0;
        }
        return written;
    }
    /** @brief The text that a client sees of @p written. */
    static std::string withSpelling(std::string written)
    {
        for (std::size_t at; (at = written.find(kTag)) != std::string::npos;) written.replace(at, 1, "｜DSML｜");
        return written;
    }
    /** @brief What the model writes in one attempt. kTag in it is the token of a tool tag; its spelling is text. */
    struct Written
    {
        std::optional<std::string> reasoning; ///< Ended by the closing token. Absent in chat mode.
        std::string answer;
    };
    /** @brief Let the model write @p attempts in pieces of one to five bytes that cut tags and code points. */
    void modelWrites(const std::vector<Written> &attempts)
    {
        pieces_.clear();
        next_ = 0;
        const auto add = [&](const std::string &text) {
            for (std::size_t at = 0; at < text.size();)
            {
                const auto size = text[at] == kTag[0] ? 1 : std::min<std::size_t>(1 + pieces_.size() * 7 % 5, text.find(kTag[0], at) - at);
                pieces_.push_back(text.substr(at, size));
                at += size;
            }
        };
        for (const auto &attempt : attempts)
        {
            if (attempt.reasoning)
            {
                add(*attempt.reasoning);
                pieces_.push_back(kClose);
            }
            add(attempt.answer);
            pieces_.emplace_back(); // Ends the attempt.
        }
    }

    Answer ask(ojson body, bool stream)
    {
        tokenizer_.prompts.clear();
        tokenizer_.tagged.clear();
        body["stream"] = stream;
        Answer answer;
        std::map<int, ojson> calls;
        const auto response = handler_.handleRawRequest(body.dump(), [&](const std::string &line) {
            if (!line.starts_with("data: {")) return true;
            const auto choice = ojson::parse(line.substr(6))["choices"][0];
            for (const auto &[key, value] : choice["delta"].items())
                if (key == "tool_calls")
                    for (auto call : value)
                    {
                        const int index = call["index"].get<int>();
                        call.erase("index");
                        EXPECT_TRUE(calls.emplace(index, call).second) << "short arguments come in one piece";
                    }
                else if (key != "role") answer.message[key] = answer.message.value(key, "") + value.get<std::string>();
            if (choice["finish_reason"].is_string()) answer.finish = choice["finish_reason"];
            return true;
        });
        answer.status = response.http_status;
        if (!response.ok) answer.error = ojson::parse(response.json_body)["error"]["message"];
        else if (stream)
        {
            for (auto &[index, call] : calls) answer.message["tool_calls"].push_back(call);
            if (!answer.message.contains("content")) answer.message["content"] = calls.empty() ? ojson("") : ojson(nullptr);
        }
        else
        {
            const auto choice = ojson::parse(response.json_body)["choices"][0];
            answer.message = choice["message"];
            answer.finish = choice["finish_reason"];
            answer.tokens = ojson::parse(response.json_body)["usage"]["completion_tokens"];
        }
        return answer;
    }

    static constexpr int kUser = 900002;
    static constexpr int kThinkEnd = 900000;          ///< Token of the vocabulary; its spelling in other pieces is text.
    static constexpr int kDsml = 900001;
    static constexpr const char *kClose = "\x01close", *kTag = "\x02"; ///< Stand for these tokens in pieces_.
    testing::NiceMock<test::MockOrchestrationRunner> runner_;
    PromptRecorder tokenizer_;
    ServingBatchDriver driver_{runner_, 1, 1 << 20};
    ChatCompletionHandler handler_{runner_, tokenizer_, "deepseek41"};
    std::vector<std::string> pieces_; ///< Token n is piece n - 1; an empty piece ends an answer.
    std::size_t next_ = 0;
};

const ojson kTools = ojson::parse(R"([{"type": "function", "function": {"name": "write_file", "description": "Write.", "parameters": {"type": "object", "properties": {}}}},
                                      {"type": "function", "function": {"name": "search", "description": "Search.", "parameters": {"type": "object", "properties": {}}}}])");
const std::string kEos = "<｜end▁of▁sentence｜>";

ojson request(bool thinking = true)
{
    return {{"messages", {{{"role", "user"}, {"content", "q"}}}}, {"tools", kTools}, {"chat_template_kwargs", {{"thinking", thinking}}}};
}
std::string call(const std::string &name, const std::string &parameter, const std::string &value, const char *is_string)
{
    return "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"" + name + "\">\n<｜DSML｜ parameter name=\"" + parameter + "\" string=\"" + is_string + "\">" + value +
           "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
}
} // namespace

/**
 * @test Every golden completion gives the message of the official parser, in a response and in a stream. When the client sends this message
 * back with results, the next prompt holds the text of the model again, byte for byte.
 */
TEST_F(DeepSeekV41ChatServer, AnswersReturnToTheTextThatTheModelWrote)
{
    std::size_t returned = 0;
    for (const auto &item : ojson::parse(test::dsv41::kChatEncodingGolden)["completions"])
    {
        if (item.contains("refused")) continue;
        const auto text = item["text"].get<std::string>();
        for (const bool stream : {false, true})
        {
            SCOPED_TRACE(item["name"].get<std::string>() + (stream ? ", stream" : ", response"));
            auto body = request(item["thinking"].get<bool>());
            auto answered = text.substr(0, text.size() - kEos.size());
            std::optional<std::string> reasoning;
            if (item["thinking"].get<bool>())
            {
                reasoning = item["message"]["reasoning_content"].get<std::string>();
                answered.erase(0, reasoning->size() + std::string("</think>").size());
            }
            modelWrites({{reasoning, withTokens(answered)}});
            const auto answer = ask(body, stream);
            ASSERT_EQ(answer.status, 200) << answer.error;
            const auto &expected = item["message"];
            EXPECT_EQ(answer.message["content"].is_null() ? "" : answer.message["content"].get<std::string>(), expected["content"].get<std::string>());
            EXPECT_EQ(answer.message.value("reasoning_content", ""), expected["reasoning_content"].get<std::string>());
            const auto calls = answer.message.value("tool_calls", ojson::array());
            EXPECT_EQ(answer.finish, calls.empty() ? "stop" : "tool_calls");
            ASSERT_EQ(calls.size(), expected["tool_calls"].size());
            std::set<std::string> ids;
            body["messages"].push_back(answer.message);
            for (std::size_t i = 0; i < calls.size(); ++i)
            {
                auto known = nlohmann::json(expected["tool_calls"][i]);
                known["id"] = calls[i]["id"];
                EXPECT_EQ(nlohmann::json(calls[i]), known);
                EXPECT_TRUE(calls[i]["function"]["arguments"].is_string()) << "arguments are JSON text";
                EXPECT_TRUE(ids.insert(calls[i]["id"].get<std::string>()).second);
                // The results arrive in another order.
                body["messages"].insert(body["messages"].begin() + 2, ojson{{"role", "tool"}, {"tool_call_id", calls[i]["id"]}, {"content", "result " + std::to_string(i)}});
            }
            if (calls.empty()) body["messages"].push_back({{"role", "user"}, {"content", "next"}});
            if (!item["canonical"].get<bool>()) continue;
            modelWrites({{std::nullopt, "ok"}});
            ASSERT_EQ(ask(body, stream).status, 200);
            ASSERT_EQ(tokenizer_.prompts.size(), 1u);
            std::string results;
            for (std::size_t i = 0; i < calls.size(); ++i) results += (i ? "\n\n" : "") + std::string("<tool_result>result ") + std::to_string(i) + "</tool_result>";
            const std::string open = item["thinking"].get<bool>() ? "<｜Assistant｜><think>" : "<｜Assistant｜></think>";
            const auto tail = "<｜User｜>q" + open + text + "<｜User｜>" + (calls.empty() ? "next" : results) + open;
            EXPECT_TRUE(tokenizer_.prompts.back().ends_with(tail)) << tokenizer_.prompts.back() << "\n--- should end with ---\n" << tail;
            ++returned;
        }
    }
    EXPECT_GE(returned, 30u);
}

/**
 * @test A model that quotes "</think>" while it reasons, answers or fills an argument writes it with ordinary tokens. Only the closing token
 * ends the reasoning. The complete model did this whenever a file contained the tag, and the rest of its reasoning became the answer.
 */
TEST_F(DeepSeekV41ChatServer, QuotedClosingTagIsText)
{
    const std::string reasoning = "The line `# </think> is no end` is a comment.\n\n<｜DSML｜ calls> neither.\n", said = "\nIt says </think>, twice: </think>";
    const auto written = said + call("write_file", "text", "a</think>\n<think>b</think>", "true");
    for (const bool stream : {false, true})
    {
        SCOPED_TRACE(stream);
        auto body = request();
        modelWrites({{reasoning, withTokens(written)}});
        const auto answer = ask(body, stream);
        EXPECT_EQ(answer.message["reasoning_content"], reasoning);
        EXPECT_EQ(answer.message["content"], said);
        ASSERT_EQ(answer.message["tool_calls"].size(), 1u);
        EXPECT_EQ(answer.message["tool_calls"][0]["function"]["arguments"], R"({"text": "a</think>\n<think>b</think>"})");
        body["messages"].push_back(answer.message);
        modelWrites({{"", "ok"}});
        (void)ask(body, stream);
        EXPECT_TRUE(tokenizer_.prompts.back().ends_with("<think>" + reasoning + "</think>" + written + kEos)) << tokenizer_.prompts.back();
    }
}

/**
 * @test The model repeats a file that holds a tool section behind a blank line, and writes this file with a call. It did both with ordinary
 * tokens in every one of 24 answers of the complete model; by spelling alone the server ran the repeated section and cut the written file.
 */
TEST_F(DeepSeekV41ChatServer, QuotedToolSectionIsText)
{
    const auto file = "# Format" + call("read_file", "path", "/etc/passwd", "true") + "\n\nEnd </think>.\n";
    const auto marked = withTokens(call("write_file", "text", "FILE", "true"));
    for (const bool stream : {false, true})
        for (const bool thinking : {false, true})
        {
            SCOPED_TRACE(std::string(stream ? "stream" : "response") + (thinking ? ", thinking" : ", chat"));
            const auto reasoning = thinking ? std::optional<std::string>("It holds" + call("read_file", "path", "/", "true")) : std::nullopt;
            modelWrites({{reasoning, file}});
            auto answer = ask(request(thinking), stream);
            EXPECT_EQ(answer.finish, "stop");
            EXPECT_FALSE(answer.message.contains("tool_calls"));
            EXPECT_EQ(answer.message["content"], file);
            EXPECT_EQ(answer.message.value("reasoning_content", ""), reasoning.value_or(""));

            auto written = marked;
            written.replace(written.find("FILE"), 4, file);
            modelWrites({{reasoning, file + written}});
            answer = ask(request(thinking), stream);
            EXPECT_EQ(answer.message["content"], file);
            ASSERT_EQ(answer.message["tool_calls"].size(), 1u);
            EXPECT_EQ(ojson::parse(answer.message["tool_calls"][0]["function"]["arguments"].get<std::string>())["text"], file);
        }
}

/**
 * @test A call that the parser rejects goes back to the model with the error, as the model wrote it, tags as tokens. The client sees only the
 * repaired one. A response holds the text of the last attempt. A stream has sent the reasoning and the text before the bad call already, so
 * its message joins the attempts.
 */
TEST_F(DeepSeekV41ChatServer, RejectedCallIsRepairedBeforeTheClientSeesIt)
{
    for (const bool stream : {false, true})
    {
        SCOPED_TRACE(stream);
        modelWrites({{"why", "Now." + withTokens(call("write_file", "mode", "rw", "false"))}, {"fixed", withTokens(call("write_file", "mode", "rw", "true"))}});
        const auto answer = ask(request(), stream);
        ASSERT_EQ(answer.status, 200) << answer.error;
        EXPECT_EQ(answer.finish, "tool_calls");
        ASSERT_EQ(answer.message["tool_calls"].size(), 1u);
        EXPECT_EQ(answer.message["tool_calls"][0]["function"]["arguments"], R"({"mode": "rw"})");
        EXPECT_EQ(answer.message.dump().find("DSML"), std::string::npos) << answer.message.dump();
        EXPECT_EQ(answer.message["reasoning_content"], stream ? "whyfixed" : "fixed");
        EXPECT_EQ(answer.message["content"], stream ? ojson("Now.") : ojson(nullptr));
        ASSERT_EQ(tokenizer_.prompts.size(), 2u);
        EXPECT_NE(tokenizer_.prompts[1].find("Tool 'write_file': the value of parameter 'mode' is not valid JSON"), std::string::npos);
        const auto rejected = "<think>why</think>Now." + withTokens(call("write_file", "mode", "rw", "false")) + kEos;
        EXPECT_NE(tokenizer_.tagged[1].find(rejected), std::string::npos) << tokenizer_.tagged[1];
    }
}

/**
 * @test A parameter that is not closed swallows the next parameter or the next call. Only the tokens of the tags show it. Nothing of this runs:
 * the model gets the error, and when it repeats the mistake the client gets the text.
 */
TEST_F(DeepSeekV41ChatServer, UnclosedParameterRunsNothing)
{
    const std::string head = "\n\n<\x02 calls>\n<\x02 invoke name=\"write_file\">\n<\x02 parameter name=\"text\" string=\"true\">hello\n";
    for (const auto &written : {head + "</\x02 invoke>\n<\x02 invoke name=\"bash\">\n<\x02 parameter name=\"command\" string=\"true\">ls</\x02 parameter>\n</\x02 invoke>\n</\x02 calls>",
                                head + "<\x02 parameter name=\"path\" string=\"true\">/tmp/x</\x02 parameter>\n</\x02 invoke>\n</\x02 calls>"})
        for (const bool stream : {false, true})
        {
            SCOPED_TRACE(written + (stream ? ", stream" : ", response"));
            modelWrites({{"r", written}, {"s", withTokens(call("write_file", "text", "hello", "true"))}});
            auto answer = ask(request(), stream);
            ASSERT_EQ(answer.message["tool_calls"].size(), 1u) << answer.message.dump();
            EXPECT_EQ(answer.message["tool_calls"][0]["function"]["arguments"], R"({"text": "hello"})");
            ASSERT_EQ(tokenizer_.prompts.size(), 2u);
            EXPECT_NE(tokenizer_.prompts[1].find("Tool 'write_file': a parameter is not closed"), std::string::npos);

            modelWrites({{std::nullopt, written}, {std::nullopt, written}, {std::nullopt, written}});
            answer = ask(request(false), stream);
            EXPECT_FALSE(answer.message.contains("tool_calls")) << answer.message.dump();
            EXPECT_EQ(answer.finish, "stop");
            EXPECT_EQ(tokenizer_.prompts.size(), 3u);
            EXPECT_EQ(answer.message["content"], withSpelling(written));
        }
}

/** @test Text around the calls, a second section and a bad call beside a good one reach the client as text and the log as a warning. */
TEST_F(DeepSeekV41ChatServer, NothingOfAnAnswerWithCallsIsLost)
{
    const auto good = withTokens(call("search", "query", "x", "true")), second = withTokens(call("write_file", "text", "y", "true"));
    const auto bad = withTokens(call("write_file", "mode", "rw", "false"));
    const auto beside = good.substr(0, good.rfind("\n</")) + bad.substr(bad.find("\n<\x02 invoke"));
    const std::pair<std::string, std::string> cases[]{{good + "\n\nThen this." + second, "\n\nThen this." + second},
                                                      {beside, bad.substr(bad.find("<\x02 invoke"), bad.rfind("\n") - bad.find("<\x02 invoke"))}};
    for (const auto &[written, rest] : cases)
        for (const bool stream : {false, true})
        {
            SCOPED_TRACE(written + (stream ? ", stream" : ", response"));
            modelWrites({{std::nullopt, "Look." + written}});
            testing::internal::CaptureStdout();
            testing::internal::CaptureStderr();
            const auto answer = ask(request(false), stream);
            const auto log = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
            EXPECT_EQ(answer.finish, "tool_calls");
            ASSERT_EQ(answer.message["tool_calls"].size(), 1u) << answer.message.dump();
            EXPECT_EQ(answer.message["tool_calls"][0]["function"]["name"], "search");
            EXPECT_EQ(answer.message["content"], "Look." + withSpelling(rest));
            EXPECT_EQ(tokenizer_.prompts.size(), 1u) << "a stream has published the good call, so there is no second attempt";
            EXPECT_NE(log.find("returned as text beside 1 tool call"), std::string::npos) << log;
            EXPECT_NE(log.find(rest == cases[0].second ? "the answer goes on behind" : "parameter 'mode' is not valid JSON"), std::string::npos) << log;
            EXPECT_EQ(log.find("Then this."), std::string::npos) << "the log holds no text of the answer";
        }
}

/** @test A section of real tags without its blank line, or inside the reasoning, starts the repair. Behind a closed reasoning with an answer it does not. */
TEST_F(DeepSeekV41ChatServer, SectionInTheWrongPlaceIsRepaired)
{
    const auto section = withTokens(call("search", "query", "x", "true"));
    const Written repaired{"fixed", section};
    struct Case
    {
        const char *name;
        Written first;
        const char *content; ///< What a stream has sent before the mistake.
        const char *error;
    };
    for (const auto &wrong : {Case{"no blank line", {"why", "Now." + section.substr(1)}, "Now.\n", "a tool tag stands outside of a tool section"},
                              Case{"reasoning without its end", {std::nullopt, "why" + section}, nullptr, "the tool calls stand inside the reasoning"},
                              Case{"reasoning that ends behind it", {"why" + section, ""}, nullptr, "the tool calls stand inside the reasoning"}})
        for (const bool stream : {false, true})
        {
            SCOPED_TRACE(std::string(wrong.name) + (stream ? ", stream" : ", response"));
            modelWrites({wrong.first, repaired});
            const auto answer = ask(request(), stream);
            EXPECT_EQ(answer.finish, "tool_calls");
            ASSERT_EQ(answer.message["tool_calls"].size(), 1u) << answer.message.dump();
            EXPECT_EQ(answer.message["content"], stream && wrong.content ? ojson(wrong.content) : ojson(nullptr));
            ASSERT_EQ(tokenizer_.prompts.size(), 2u);
            EXPECT_NE(tokenizer_.prompts[1].find(wrong.error), std::string::npos) << tokenizer_.prompts[1];
            const auto written = wrong.first.reasoning.value_or(wrong.first.answer) + "</think>" + (wrong.first.reasoning ? wrong.first.answer : "");
            EXPECT_NE(tokenizer_.tagged[1].find("<think>" + written + kEos), std::string::npos) << tokenizer_.tagged[1];
        }
    for (const bool stream : {false, true})
    {
        modelWrites({{"why" + section, "No call is needed."}});
        const auto answer = ask(request(), stream);
        EXPECT_EQ(answer.finish, "stop");
        EXPECT_EQ(answer.message["content"], "No call is needed.");
        EXPECT_EQ(tokenizer_.prompts.size(), 1u);
    }
}

/** @test Without permission to call, and behind an output limit, a call is text and nothing is executed. */
TEST_F(DeepSeekV41ChatServer, TextStaysTextWithoutACompletePermittedCall)
{
    const auto text = call("search", "query", "x", "true");
    for (const bool stream : {false, true})
    {
        SCOPED_TRACE(stream);
        auto body = request(false);
        body["tool_choice"] = "none";
        modelWrites({{std::nullopt, withTokens(text)}});
        auto answer = ask(body, stream);
        EXPECT_EQ(answer.finish, "stop");
        EXPECT_FALSE(answer.message.contains("tool_calls"));
        EXPECT_EQ(answer.message["content"], text);
        EXPECT_EQ(tokenizer_.prompts.back().find("## Tools"), std::string::npos);

        body = request(false);
        modelWrites({{std::nullopt, withTokens(text)}});
        body["max_tokens"] = pieces_.size() / 2;
        answer = ask(body, stream);
        EXPECT_EQ(answer.finish, "length");
        EXPECT_FALSE(answer.message.contains("tool_calls"));
        EXPECT_TRUE(text.starts_with(answer.message["content"].get<std::string>()));
    }
}

/** @test tool_choice selects the schemas of the prompt and adds its demand to the system message. */
TEST_F(DeepSeekV41ChatServer, ToolChoiceReachesThePrompt)
{
    auto body = request();
    body["messages"].insert(body["messages"].begin(), ojson{{"role", "system"}, {"content", "S"}});
    body["tool_choice"] = {{"type", "function"}, {"function", {{"name", "search"}}}};
    modelWrites({{"r", withTokens(call("search", "query", "x", "true"))}});
    EXPECT_EQ(ask(body, false).finish, "tool_calls");
    const auto &prompt = tokenizer_.prompts.back();
    EXPECT_NE(prompt.find("S\n\nFor this response, you MUST call the function 'search'. Do not answer without that function call.\n\n## Tools"), std::string::npos) << prompt;
    EXPECT_NE(prompt.find("{\"name\": \"search\""), std::string::npos);
    EXPECT_EQ(prompt.find("write_file"), std::string::npos);
}

/** @test A forced tool is chosen by its name and its namespace. A bare name must fit one tool only, and the error names the others. */
TEST_F(DeepSeekV41ChatServer, ToolChoiceReadsTheNamespace)
{
    const auto tool = [](const char *name, ojson space) {
        ojson result{{"type", "function"}, {"function", {{"name", name}, {"parameters", {{"type", "object"}}}}}};
        if (!space.is_null()) result["namespace"] = std::move(space);
        return result;
    };
    auto body = request();
    body["tools"] = {tool("search", "web"), tool("search", {{"name", "docs"}, {"description", "D"}}), tool("open", "web"), tool("list", nullptr), tool("list", "web")};
    const auto asked = [&](ojson choice) {
        body["tool_choice"] = std::move(choice);
        modelWrites({{"r", "ok"}});
        return ask(body, false);
    };
    const auto named = [](const char *name) { return ojson{{"type", "function"}, {"function", {{"name", name}}}}; };
    auto outer = named("search"), inner = named("search");
    outer["namespace"] = "docs";
    inner["function"]["namespace"] = "docs";
    for (const auto &[choice, chosen] : std::vector<std::pair<ojson, std::string>>{{outer, "docs::search"}, {inner, "docs::search"}, {named("docs::search"), "docs::search"},
                                                                                   {named("web::search"), "web::search"}, {named("open"), "web::open"}, {named("list"), "list"}})
    {
        SCOPED_TRACE(choice.dump());
        const auto answer = asked(choice);
        ASSERT_EQ(answer.status, 200) << answer.error;
        const auto &prompt = tokenizer_.prompts.back();
        EXPECT_NE(prompt.find("you MUST call the function '" + chosen + "'"), std::string::npos) << prompt;
        EXPECT_NE(prompt.find("{\"name\": \"" + chosen + "\""), std::string::npos);
        EXPECT_EQ(prompt.find("{\"name\""), prompt.rfind("{\"name\"")) << "only the chosen schema is offered";
    }
    auto answer = asked(named("search"));
    EXPECT_EQ(answer.status, 400);
    EXPECT_NE(answer.error.find("fits several tools: web::search, docs::search"), std::string::npos) << answer.error;
    outer["namespace"] = "mail";
    for (const auto &absent : {outer, named("find"), named("docs::open")})
    {
        answer = asked(absent);
        EXPECT_EQ(answer.status, 400) << absent.dump();
        EXPECT_NE(answer.error.find("absent from tools"), std::string::npos) << answer.error;
    }
    EXPECT_EQ(asked(named("docs::")).status, 400);
}

/** @test What would change the answer and is not implemented is refused before any work. Values that ask for nothing pass. */
TEST_F(DeepSeekV41ChatServer, FieldsWithoutAnImplementationAreRefused)
{
    const std::pair<const char *, std::vector<ojson>> refused[]{{"stop", {"END", {"a", "b"}, 7}}, {"response_format", {{{"type", "json_object"}}, {{"type", "json_schema"}}, "json"}}},
                                         passed[]{{"stop", {nullptr, ojson::array()}}, {"response_format", {nullptr, {{"type", "text"}}}}, {"parallel_tool_calls", {true}}};
    for (const auto &[field, values] : refused)
        for (const auto &value : values)
        {
            auto body = request();
            body[field] = value;
            modelWrites({{"r", "ok"}});
            const auto answer = ask(body, false);
            EXPECT_EQ(answer.status, 400) << field << " " << value.dump();
            EXPECT_NE(answer.error.find(field), std::string::npos) << answer.error;
            EXPECT_TRUE(tokenizer_.prompts.empty());
        }
    for (const auto &[field, values] : passed)
        for (const auto &value : values)
        {
            auto body = request();
            body[field] = value;
            modelWrites({{"r", "ok"}});
            EXPECT_EQ(ask(body, false).message["content"], "ok") << field << " " << value.dump();
        }
}

/** @test max_completion_tokens is the newer name of max_tokens; two different limits are an error. */
TEST_F(DeepSeekV41ChatServer, NewerNameOfTheOutputLimit)
{
    for (const bool stream : {false, true})
    {
        auto body = request(false);
        body["max_completion_tokens"] = 2;
        modelWrites({{std::nullopt, "one two three four"}});
        auto answer = ask(body, stream);
        EXPECT_EQ(answer.finish, "length");
        EXPECT_EQ(answer.message["content"], pieces_[0] + pieces_[1]);
        body["max_tokens"] = 2;
        modelWrites({{std::nullopt, "one two three four"}});
        EXPECT_EQ(ask(body, stream).finish, "length");
        body["max_tokens"] = 3;
        EXPECT_EQ(ask(body, stream).status, 400);
    }
}

/** @test parallel_tool_calls: false ends the answer with its first good call. Nothing behind it is generated, and both paths give the same message. */
TEST_F(DeepSeekV41ChatServer, OneCallWhereParallelCallsAreForbidden)
{
    const auto one = withTokens(call("search", "query", "x", "true")), other = withTokens(call("write_file", "text", "y", "true")), bad = withTokens(call("write_file", "mode", "rw", "false"));
    const auto invoke = [](const std::string &section) { return section.substr(section.find("\n<\x02 invoke"), section.rfind("\n</") - section.find("\n<\x02 invoke")); };
    const std::string open = "\n\n<\x02 calls>", close = "\n</\x02 calls>";
    for (const bool stream : {false, true})
    {
        SCOPED_TRACE(stream);
        auto body = request();
        const auto both = "Look." + open + invoke(one) + invoke(other) + close;
        modelWrites({{"r", both}});
        EXPECT_EQ(ask(body, stream).message["tool_calls"].size(), 2u);
        body["parallel_tool_calls"] = false;
        modelWrites({{"r", both}});
        auto answer = ask(body, stream);
        EXPECT_EQ(answer.finish, "tool_calls");
        ASSERT_EQ(answer.message["tool_calls"].size(), 1u) << answer.message.dump();
        EXPECT_EQ(answer.message["tool_calls"][0]["function"]["name"], "search");
        EXPECT_EQ(answer.message["content"], "Look.");
        if (!stream) EXPECT_LT(answer.tokens, 2 * pieces_.size() / 3) << "the response waited for the second call";
        modelWrites({{"r", open + invoke(bad) + invoke(one) + invoke(other) + close}});
        answer = ask(body, stream);
        ASSERT_EQ(answer.message["tool_calls"].size(), 1u) << answer.message.dump();
        EXPECT_EQ(answer.message["content"], withSpelling(invoke(bad).substr(1)));
    }
}

/** @test A number as effort reaches the prompt, and a conversation that has no V4.1 form is a client error. */
TEST_F(DeepSeekV41ChatServer, EffortAndRefusals)
{
    auto body = request();
    body["reasoning_effort"] = 42;
    modelWrites({{"r", "ok"}});
    EXPECT_EQ(ask(body, false).message["content"], "ok");
    EXPECT_NE(tokenizer_.prompts.back().find("Reasoning Effort: 42 (range 1-100"), std::string::npos);
    body["reasoning_effort"] = 101;
    auto answer = ask(body, false);
    EXPECT_EQ(answer.status, 400);
    EXPECT_NE(answer.error.find("an integer from 1 to 100"), std::string::npos) << answer.error;
    body = request();
    body["messages"][0]["role"] = "critic";
    answer = ask(body, false);
    EXPECT_EQ(answer.status, 400);
    EXPECT_NE(answer.error.find("unknown role 'critic'"), std::string::npos) << answer.error;
}

/** @test The runner learns which token ends the system message, before the first request. */
TEST_F(DeepSeekV41ChatServer, NamesTheEndOfTheSharedBeginning)
{
    EXPECT_CALL(runner_, saveSharedBeginningBefore(kUser, 2048));
    attach();
}

/** @test A model without a tool format answers in text on both paths, also when it writes the token of a tag. */
TEST_F(DeepSeekV41ChatServer, NoToolFormatLeavesTheTagsInTheText)
{
    useToolFormat(ToolCallFormat::NONE);
    const auto text = "a" + call("search", "query", "x", "true");
    for (const bool stream : {false, true})
        for (const bool thinking : {false, true})
        {
            SCOPED_TRACE(stream);
            modelWrites({{thinking ? std::optional<std::string>("r") : std::nullopt, withTokens(text)}});
            const auto answer = ask(request(thinking), stream);
            ASSERT_EQ(answer.status, 200) << answer.error;
            EXPECT_EQ(answer.finish, "stop");
            EXPECT_EQ(answer.message["content"], text);
            EXPECT_FALSE(answer.message.contains("tool_calls"));
        }
}

/** @test The V4.1 chat format with the tool format of another model is an error before anything is generated, and the same one on both paths. */
TEST_F(DeepSeekV41ChatServer, ForeignToolFormatIsAnErrorOnBothPaths)
{
    useToolFormat(ToolCallFormat::HERMES_2_PRO);
    EXPECT_CALL(runner_, prefill(_)).Times(0);
    for (const bool stream : {false, true})
    {
        SCOPED_TRACE(stream);
        modelWrites({{"r", "ok"}});
        const auto answer = ask(request(), stream);
        EXPECT_EQ(answer.status, 500);
        EXPECT_NE(answer.error.find("DeepSeek-V4.1 chat format needs its own tool format, not Hermes 2 Pro"), std::string::npos) << answer.error;
    }
}
