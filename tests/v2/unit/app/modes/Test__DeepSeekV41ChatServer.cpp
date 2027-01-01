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
        prompts.push_back(format->apply(messages, options));
        return {1, 2, 3};
    }
    std::unique_ptr<ChatTemplate> format = ChatTemplate::create(ChatTemplateType::DEEPSEEK_V41);
    mutable std::vector<std::string> prompts;
};

/** @brief What a client sees of one answer, from a response or put together from its stream. */
struct Answer
{
    int status = 0;
    ojson message = {{"role", "assistant"}};
    std::string finish, error;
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
            result.tokens = {result.is_complete ? 0 : pieces_[next_] == kClose ? kThinkEnd : static_cast<int>(next_) + 1};
            ++next_;
            return result;
        });
        ON_CALL(tokenizer_, hasChatTemplate()).WillByDefault(Return(true));
        ON_CALL(tokenizer_, getChatTemplate()).WillByDefault(testing::ReturnRef(*tokenizer_.format));
        ON_CALL(tokenizer_, is_stop_token(_)).WillByDefault(Return(false));
        ON_CALL(tokenizer_, decode_token(_)).WillByDefault([this](int token) { return token == kThinkEnd ? "</think>" : pieces_.at(static_cast<std::size_t>(token) - 1); });
        ON_CALL(tokenizer_, encode("</think>", false, false)).WillByDefault(Return(std::vector<int>{kThinkEnd}));
        std::string error;
        ASSERT_TRUE(driver_.start(error)) << error;
        handler_.setGenerationLaneFactory([this] { return driver_.makeLane(); }, [this](const std::function<void(IOrchestrationRunner &)> &access) { driver_.call(access); });
    }

    /** @brief What the model writes in one attempt. */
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
            for (std::size_t at = 0, size; at < text.size(); at += size) pieces_.push_back(text.substr(at, size = 1 + pieces_.size() * 7 % 5));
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
        }
        return answer;
    }

    static constexpr int kThinkEnd = 900000;          ///< Token of the vocabulary; its spelling in other pieces is text.
    static constexpr const char *kClose = "\x01close"; ///< Stands for this token in pieces_.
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
            modelWrites({{reasoning, answered}});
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
        modelWrites({{reasoning, written}});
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

/** @test A call that the parser rejects goes back to the model with the error; the client sees only the repaired one. */
TEST_F(DeepSeekV41ChatServer, RejectedCallIsRepairedBeforeTheClientSeesIt)
{
    for (const bool stream : {false, true})
    {
        SCOPED_TRACE(stream);
        modelWrites({{"why", "Now." + call("write_file", "mode", "rw", "false")}, {"fixed", call("write_file", "mode", "rw", "true")}});
        const auto answer = ask(request(), stream);
        ASSERT_EQ(answer.status, 200) << answer.error;
        EXPECT_EQ(answer.finish, "tool_calls");
        ASSERT_EQ(answer.message["tool_calls"].size(), 1u);
        EXPECT_EQ(answer.message["tool_calls"][0]["function"]["arguments"], R"({"mode": "rw"})");
        EXPECT_EQ(answer.message.dump().find("DSML"), std::string::npos) << answer.message.dump();
        ASSERT_EQ(tokenizer_.prompts.size(), 2u);
        EXPECT_NE(tokenizer_.prompts[1].find("Tool 'write_file': the value of parameter 'mode' is not valid JSON"), std::string::npos);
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
        modelWrites({{std::nullopt, text}});
        auto answer = ask(body, stream);
        EXPECT_EQ(answer.finish, "stop");
        EXPECT_FALSE(answer.message.contains("tool_calls"));
        EXPECT_EQ(answer.message["content"], text);
        EXPECT_EQ(tokenizer_.prompts.back().find("## Tools"), std::string::npos);

        body = request(false);
        modelWrites({{std::nullopt, text}});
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
    modelWrites({{"r", call("search", "query", "x", "true")}});
    EXPECT_EQ(ask(body, false).finish, "tool_calls");
    const auto &prompt = tokenizer_.prompts.back();
    EXPECT_NE(prompt.find("S\n\nFor this response, you MUST call the function 'search'. Do not answer without that function call.\n\n## Tools"), std::string::npos) << prompt;
    EXPECT_NE(prompt.find("{\"name\": \"search\""), std::string::npos);
    EXPECT_EQ(prompt.find("write_file"), std::string::npos);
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
