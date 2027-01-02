/**
 * @file DeepSeekV41ChatEncoding.h
 * @brief Native DeepSeek-V4.1 prompt encoder, a port of encoding/encoding.py of the model repository.
 *
 * The GGUF carries a Jinja port of this format. It is not used, because its text differs from the official encoder where
 * the model can see it: whole floating numbers lose their fraction (100 instead of 100.0), text parts are joined by one
 * line break instead of a blank line, and tool arguments that are no JSON object make it fail. It also cannot tell the
 * tokenizer which control tokens the template wrote and which a user or a tool result only spells.
 *
 * Differences from V4 (DeepSeekV4ChatEncoding.h):
 *  - "<｜System｜>" starts the conversation if it has a system message or an effort, and every later system message. A
 *    later one opens a turn like a user message;
 *  - the effort is a number from 1 to 100, in thinking mode only;
 *  - DSML tag names begin with a space;
 *  - a message that holds only tool results opens no turn, so the reasoning of the running turn survives without tools too;
 *  - consecutive assistant messages stay separate, and a final assistant message gets no generation prompt;
 *  - tools may have a namespace.
 *
 * Not part of the request surface: images, "task" tokens, response formats and continuation of a message. The reference refuses a
 * text that spells its image token. Here it is text like every other spelling, because a coding agent reads files that contain it.
 * Golden prompts: scripts/deepseek41/make_chat_encoding_golden.py.
 */
#pragma once

#include "RenderedPrompt.h"

#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace llaminar2::deepseek41
{
    /** @brief Resolved prompt policy of one request. */
    struct ChatPromptPolicy
    {
        bool thinking = true; ///< "<think>" opens the answer; otherwise "</think>" does.
        int effort = 75;      ///< 1 to 100, written in thinking mode only.
        friend bool operator==(const ChatPromptPolicy &, const ChatPromptPolicy &) = default;
    };

    /**
     * @brief Map the OpenAI controls as the chat template of the model repository does.
     * @param thinking_enabled Thinking switch of the request after the model default.
     * @param reasoning_effort "minimal" and "low" give 50, "medium", "high" and "xhigh" 75, "max" 100, "none" chat mode, and a
     *        decimal number from 1 to 100 itself. Absent: 75.
     * @throws std::invalid_argument For any other value.
     */
    ChatPromptPolicy resolveChatPromptPolicy(bool thinking_enabled, const std::optional<std::string> &reasoning_effort);

    /** @brief Give the request tools to a leading system message, or to a new empty one. */
    void attachRequestTools(nlohmann::ordered_json &messages, const nlohmann::ordered_json &tools);

    /**
     * @brief The name of a tool in the prompt: "name", or "space::name" when the tool has a namespace.
     * @param tool A tool definition, or a tool_choice that names one; both hold "function", and "namespace" beside or inside it.
     * @throws std::invalid_argument For a name or a namespace that the prompt cannot carry.
     */
    std::string qualifiedToolName(const nlohmann::ordered_json &tool);

    /// Keys of an assistant message that name the places of tool tags in its content and its reasoning which the model wrote as tokens. Only the
    /// server sets them, when it shows the model a rejected answer. A client message never carries them, because its members are copied by name.
    inline constexpr const char *kContentToolTags = "content_tool_tags", *kReasoningToolTags = "reasoning_tool_tags";

    /**
     * @brief Encode an OpenAI conversation.
     * @param messages Array of messages with "role" (system, its newer name developer, user, assistant, tool, latest_reminder),
     *        "content" (text, null or text parts), "reasoning_content", "tool_calls", "tool_call_id" and, for a system
     *        message, "tools"; also kContentToolTags and kReasoningToolTags.
     * @param policy Resolved mode and effort.
     * @param add_generation_prompt Open the answer behind a final user or later system message.
     * @throws std::invalid_argument For input that the official encoder rejects, for integers beyond 64 bits, and for a function name, a namespace or
     *         an argument key that contains "\">", because no parser can read it back.
     */
    RenderedPrompt encodeChatMessages(const nlohmann::ordered_json &messages, ChatPromptPolicy policy, bool add_generation_prompt = true);

    /// Opens the first message of a user. What stands before it, the system message with its tools, is often the same in many conversations.
    inline constexpr const char *kUserToken = "<｜User｜>";
    inline constexpr const char *kThinkStart = "<think>";
    inline constexpr const char *kThinkEnd = "</think>";
    inline constexpr const char *kDsmlToken = "｜DSML｜";
} // namespace llaminar2::deepseek41
