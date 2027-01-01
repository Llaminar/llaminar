/**
 * @file DeepSeekV41ChatEncoding.cpp
 * @brief Port of encode_messages and its helpers from encoding/encoding.py.
 *
 * Steps of the reference: merge_tool_messages, sort_tool_results_by_call_order, then render_message for every message. Dropping
 * old reasoning needs no step of its own here, because render_message leaves it out by the same rule.
 */
#include "DeepSeekV41ChatEncoding.h"
#include "PythonJson.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <map>
#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek41
{
    namespace
    {
        using ojson = nlohmann::ordered_json;

        constexpr const char *kBos = "<｜begin▁of▁sentence｜>", *kEos = "<｜end▁of▁sentence｜>", *kSystem = "<｜System｜>", *kUser = "<｜User｜>",
                             *kAssistant = "<｜Assistant｜>", *kLatestReminder = "<｜latest_reminder｜>", *kDsml = kDsmlToken;

        [[noreturn]] void reject(const std::string &why) { throw std::invalid_argument("DeepSeek-V4.1 encoder: " + why); }

        /** @brief Append template text in which "{D}", "{T}" and "{E}" stand for the DSML, think and end-of-think tokens. */
        void appendTemplate(RenderedPrompt &out, std::string_view text)
        {
            for (std::size_t open; (open = text.find('{')) != std::string_view::npos;)
            {
                const auto name = text.substr(open, 3);
                const char *token = name == "{D}" ? kDsml : name == "{T}" ? kThinkStart : name == "{E}" ? kThinkEnd : nullptr;
                out.append(text.substr(0, token ? open : open + 1));
                if (token) out.appendControl(token);
                text.remove_prefix(token ? open + 3 : open + 1);
            }
            out.append(text);
        }

        /** @brief Append text of the assistant, which may contain the eight grounding markers as tokens (_assistant_content). */
        void appendAssistant(RenderedPrompt &out, std::string_view text)
        {
            constexpr std::array<std::string_view, 8> markers{"<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>", "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>"};
            std::size_t plain = 0;
            for (std::size_t at = text.find("<｜"); at != std::string_view::npos; at = text.find("<｜", at))
            {
                const auto marker = std::ranges::find_if(markers, [&](std::string_view m) { return text.substr(at).starts_with(m); });
                if (marker == markers.end()) { ++at; continue; }
                out.append(text.substr(plain, at - plain));
                out.appendControl(*marker);
                plain = at += marker->size();
            }
            out.append(text.substr(plain));
        }

        /** @brief Append an answer of the model in which the tool tags at @p places are tokens, as they were when it wrote them. */
        void appendWritten(RenderedPrompt &out, std::string_view text, const ojson *places)
        {
            const std::string_view tag(kDsml);
            std::size_t from = 0;
            if (places)
                for (const auto &place : *places)
                {
                    const auto at = place.get<std::size_t>();
                    if (at < from || at > text.size() || !text.substr(at).starts_with(tag)) reject("the places of the tool tags do not fit the text");
                    appendAssistant(out, text.substr(from, at - from));
                    out.appendControl(tag);
                    from = at + tag.size();
                }
            appendAssistant(out, text.substr(from));
        }

        /** @return Text parts of a content value: one for a string, none for null. */
        std::vector<std::string> textParts(const ojson &message)
        {
            const auto content = message.find("content");
            if (content == message.end() || content->is_null()) return {};
            if (content->is_string()) return {content->get<std::string>()};
            if (!content->is_array()) reject("content must be a string, null or an array of text parts");
            std::vector<std::string> parts;
            for (const auto &part : *content)
            {
                const auto type = part.is_object() ? part.value("type", "") : "";
                if (type != "text") reject("content part of type '" + type + "' is not implemented");
                parts.push_back(part.value("text", ""));
            }
            return parts;
        }

        std::string joined(const std::vector<std::string> &parts)
        {
            std::string text;
            for (std::size_t i = 0; i < parts.size(); ++i) text += (i ? "\n\n" : "") + parts[i];
            return text;
        }

        /** @return A non-empty array member, or null. */
        const ojson *arrayOf(const ojson &message, const char *key)
        {
            const auto member = message.find(key);
            return member != message.end() && member->is_array() && !member->empty() ? &*member : nullptr;
        }

        std::string textOf(const ojson &object, const char *key)
        {
            const auto member = object.find(key);
            return member != object.end() && member->is_string() ? member->get<std::string>() : std::string{};
        }

        /** @return The namespace member of a tool, a call or their function, or null when it is absent or has an empty name. */
        const ojson *namespaceOf(const ojson &object)
        {
            const auto member = object.find("namespace");
            if (member == object.end() || member->is_null()) return nullptr;
            return (member->is_object() ? member->at("name") : *member).get<std::string>().empty() ? nullptr : &*member;
        }

        /** @brief Refuse a name that the head of a tag cannot carry, because it holds the end of one. The parser does not read it back. */
        const std::string &tagName(const std::string &name)
        {
            if (name.find("\">") != std::string::npos) reject("the name '" + name + "' of a function or an argument contains '\">', which ends a tag");
            return name;
        }

        /** @brief _tool_name_for_encoding: "space::name" from a name that may be qualified and a separate namespace. */
        std::string qualifiedName(const std::string &name, const ojson *name_space)
        {
            std::optional<std::string> space;
            if (name_space) space = (name_space->is_object() ? name_space->at("name") : *name_space).get<std::string>();
            std::string bare = name;
            if (const auto separator = name.find("::"); separator != std::string::npos)
            {
                const auto prefix = name.substr(0, separator);
                if (space && *space != prefix) reject("conflicting tool namespaces '" + *space + "' and '" + prefix + "'");
                space = prefix;
                bare = name.substr(separator + 2);
            }
            if (bare.empty() || (space && space->empty())) reject("tool name '" + name + "' has an empty part; use 'name' or 'space::name'");
            if (bare.find("::") != std::string::npos || (space && space->find("::") != std::string::npos)) reject("tool name '" + name + "' has more than one namespace");
            return space ? *space + "::" + bare : bare;
        }

        /** @return The namespace of a tool, which stands beside its function or inside it, or null. */
        const ojson *namespaceOfTool(const ojson &tool)
        {
            if (!tool.is_object() || !tool.contains("function") || !tool["function"].is_object()) reject("tools must have the OpenAI form {\"function\": ...}");
            const auto *const outer = namespaceOf(tool);
            return outer ? outer : namespaceOf(tool["function"]);
        }

        /** @brief tools_from_openai_format for one tool. Keys keep their order; a replaced value keeps its place. */
        ojson toolSchema(const ojson &tool)
        {
            const auto *const space = namespaceOfTool(tool);
            auto function = tool["function"];
            function["name"] = qualifiedToolName(tool);
            function.erase("namespace");
            if (space && space->is_object())
                if (const auto description = textOf(*space, "description"); !description.empty())
                    function["description"] = description + "\n" + textOf(function, "description");
            return function;
        }

        void appendTools(RenderedPrompt &out, const ojson &tools)
        {
            appendTemplate(out,
                           "\n\n## Tools\n\n"
                           "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{D} calls>\" block like the following:\n\n"
                           "<{D} calls>\n"
                           "<{D} invoke name=\"$TOOL_NAME\">\n"
                           "<{D} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{D} parameter>\n"
                           "...\n"
                           "</{D} invoke>\n"
                           "<{D} invoke name=\"$TOOL_NAME2\">\n"
                           "...\n"
                           "</{D} invoke>\n"
                           "</{D} calls>\n\n"
                           "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
                           "If thinking_mode is enabled (triggered by {T}), you MUST output your complete reasoning inside {T}...{E} BEFORE any tool calls or final response.\n\n"
                           "Otherwise, output directly after {E} with tool calls or final response.\n\n"
                           "### Available Tool Schemas\n\n");
            for (std::size_t i = 0; i < tools.size(); ++i) out.append((i ? "\n" : "") + pythonJsonDumps(toolSchema(tools[i])));
            out.append("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
        }

        /** @brief Arguments of a call as an object. What is none becomes the text of one parameter "arguments" (encode_arguments_to_dsml). */
        ojson argumentsOf(const ojson &function)
        {
            const auto given = function.find("arguments");
            if (given == function.end()) return ojson::object();
            auto value = *given;
            // The reference accepts JSON text that was encoded twice.
            for (int round = 0; round < 2 && value.is_string(); ++round)
            {
                const auto text = value.get<std::string>();
                if (hasOutOfRangeInteger(text)) reject("tool-call arguments contain an integer beyond 64 bits");
                auto parsed = ojson::parse(text, nullptr, false);
                if (parsed.is_discarded()) break;
                value = std::move(parsed);
            }
            return value.is_object() ? value : ojson{{"arguments", *given}};
        }

        void appendCalls(RenderedPrompt &out, const ojson &calls)
        {
            appendTemplate(out, "\n\n<{D} calls>");
            for (const auto &call : calls)
            {
                if (!call.is_object() || !call.contains("function") || !call["function"].is_object() || textOf(call["function"], "name").empty())
                    reject("assistant tool_calls need function.name");
                const auto &function = call["function"];
                const auto *const outer = namespaceOf(call);
                appendTemplate(out, "\n<{D} invoke name=\"");
                out.append(tagName(qualifiedName(textOf(function, "name"), outer ? outer : namespaceOf(function))) + "\">\n");
                bool first = true;
                const auto arguments = argumentsOf(function);
                for (const auto &[key, value] : arguments.items())
                {
                    appendTemplate(out, first ? "<{D} parameter name=\"" : "\n<{D} parameter name=\"");
                    first = false;
                    appendAssistant(out, tagName(key));
                    out.append(value.is_string() ? "\" string=\"true\">" : "\" string=\"false\">");
                    appendAssistant(out, value.is_string() ? value.get<std::string>() : pythonJsonDumps(value));
                    appendTemplate(out, "</{D} parameter>");
                }
                appendTemplate(out, "\n</{D} invoke>");
            }
            appendTemplate(out, "\n</{D} calls>");
        }

        enum class Role
        {
            System,
            User, ///< Also tool results.
            Assistant,
            LatestReminder
        };

        Role roleOf(const std::string &name)
        {
            if (name == "user" || name == "tool") return Role::User;
            if (name == "system" || name == "developer") return Role::System;
            if (name == "assistant") return Role::Assistant;
            if (name == "latest_reminder") return Role::LatestReminder;
            reject("unknown role '" + name + "'");
        }

        /** @brief Text or tool result inside a user turn. */
        struct Block
        {
            std::string text;
            std::optional<std::string> call; ///< Call that it answers; absent for text.
        };

        struct Turn
        {
            Role role = Role::User;
            std::string content;
            std::vector<Block> blocks; ///< User turns only.
            const ojson *source = nullptr;

            /** @brief Whether reasoning before it is old (find_last_user_index). A turn of tool results continues the running one. */
            bool opens(std::size_t index) const
            {
                return (role == Role::System && index > 0) ||
                       (role == Role::User && (blocks.empty() || std::ranges::any_of(blocks, [](const Block &b) { return !b.call; })));
            }
        };

        /** @brief merge_tool_messages. */
        std::vector<Turn> turnsOf(const ojson &messages)
        {
            std::vector<Turn> turns;
            for (const auto &message : messages)
            {
                const auto name = message.is_object() ? textOf(message, "role") : std::string{};
                auto parts = textParts(message);
                if (name == "user" || name == "tool")
                {
                    if (turns.empty() || turns.back().role != Role::User) turns.push_back({.role = Role::User, .content = {}, .blocks = {}, .source = &message});
                    auto &blocks = turns.back().blocks;
                    if (name == "tool") blocks.push_back({joined(parts), textOf(message, "tool_call_id")});
                    else if (parts.empty()) blocks.push_back({});
                    for (auto &part : parts)
                        if (name == "user") blocks.push_back({std::move(part), std::nullopt});
                    continue;
                }
                turns.push_back({.role = roleOf(name), .content = joined(parts), .blocks = {}, .source = &message});
            }
            return turns;
        }

        /** @brief sort_tool_results_by_call_order: results take the order of the calls before them, unknown ones count as the first. */
        void sortResults(std::vector<Turn> &turns)
        {
            std::map<std::string, std::size_t> order;
            for (auto &turn : turns)
            {
                if (const auto *const calls = turn.role == Role::Assistant ? arrayOf(*turn.source, "tool_calls") : nullptr)
                {
                    order.clear();
                    for (std::size_t i = 0; i < calls->size(); ++i)
                    {
                        const auto &call = (*calls)[i];
                        if (!call.is_object()) reject("assistant tool_calls must be objects");
                        auto id = textOf(call, "id");
                        if (id.empty() && call.contains("function") && call["function"].is_object()) id = textOf(call["function"], "id");
                        if (!id.empty()) order[id] = i;
                    }
                }
                if (turn.role != Role::User || order.empty()) continue;
                std::vector<Block> results;
                for (const auto &block : turn.blocks)
                    if (block.call) results.push_back(block);
                const auto rank = [&](const Block &block) {
                    const auto found = order.find(*block.call);
                    return found == order.end() ? std::size_t{0} : found->second;
                };
                std::ranges::stable_sort(results, {}, rank);
                auto next = results.begin();
                for (auto &block : turn.blocks)
                    if (block.call) block = *next++;
            }
        }
    } // namespace

    ChatPromptPolicy resolveChatPromptPolicy(bool thinking_enabled, const std::optional<std::string> &reasoning_effort)
    {
        ChatPromptPolicy policy{.thinking = thinking_enabled};
        if (!reasoning_effort) return policy;
        const auto &effort = *reasoning_effort;
        if (effort == "none") policy.thinking = false;
        else if (effort == "minimal" || effort == "low") policy.effort = 50;
        else if (effort == "max") policy.effort = 100;
        else if (effort != "medium" && effort != "high" && effort != "xhigh")
        {
            const auto [end, error] = std::from_chars(effort.data(), effort.data() + effort.size(), policy.effort);
            if (error != std::errc{} || end != effort.data() + effort.size() || policy.effort < 1 || policy.effort > 100)
                reject("reasoning effort '" + effort + "' is neither a known name nor a number from 1 to 100");
        }
        return policy;
    }

    std::string qualifiedToolName(const nlohmann::ordered_json &tool)
    try
    {
        const auto *const space = namespaceOfTool(tool);
        return tagName(qualifiedName(tool["function"].at("name").get<std::string>(), space));
    }
    catch (const nlohmann::json::exception &error)
    {
        reject(std::string("malformed tool name or namespace: ") + error.what());
    }

    void attachRequestTools(nlohmann::ordered_json &messages, const nlohmann::ordered_json &tools)
    {
        if (!tools.is_array() || tools.empty()) return;
        const auto leading = messages.empty() ? std::string{} : textOf(messages.front(), "role");
        if (leading != "system" && leading != "developer") messages.insert(messages.begin(), ojson{{"role", "system"}, {"content", ""}});
        messages.front()["tools"] = tools;
    }

    RenderedPrompt encodeChatMessages(const nlohmann::ordered_json &messages, ChatPromptPolicy policy, bool add_generation_prompt)
    try
    {
        if (!messages.is_array()) reject("messages must be an array");
        auto turns = turnsOf(messages);
        sortResults(turns);
        // Tools anywhere keep all reasoning; otherwise only the running turn keeps its own.
        const bool keep_reasoning = std::ranges::any_of(turns, [](const Turn &turn) { return arrayOf(*turn.source, "tools") != nullptr; });
        std::ptrdiff_t last_opening = -1;
        for (std::size_t i = 0; i < turns.size(); ++i)
            if (turns[i].opens(i)) last_opening = static_cast<std::ptrdiff_t>(i);

        RenderedPrompt out;
        out.appendControl(kBos);
        for (std::size_t i = 0; i < turns.size(); ++i)
        {
            const auto &turn = turns[i];
            const auto place = static_cast<std::ptrdiff_t>(i);
            if (turn.role == Role::System || (i == 0 && policy.thinking)) out.appendControl(kSystem);
            if (i == 0 && policy.thinking)
                out.append("Reasoning Effort: " + std::to_string(policy.effort) + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
            switch (turn.role)
            {
            case Role::System:
                out.append(turn.content);
                if (const auto *const tools = arrayOf(*turn.source, "tools")) appendTools(out, *tools);
                break;
            case Role::User:
                out.appendControl(kUser);
                for (std::size_t b = 0; b < turn.blocks.size(); ++b)
                {
                    const auto &block = turn.blocks[b];
                    if (b) out.append("\n\n");
                    out.append(block.call ? "<tool_result>" + block.text + "</tool_result>" : block.text);
                }
                break;
            case Role::LatestReminder:
                out.appendControl(kLatestReminder);
                out.append(turn.content);
                break;
            case Role::Assistant:
                if (policy.thinking && (keep_reasoning || place > last_opening))
                {
                    appendWritten(out, textOf(*turn.source, "reasoning_content"), arrayOf(*turn.source, kReasoningToolTags));
                    out.appendControl(kThinkEnd);
                }
                appendWritten(out, turn.content, arrayOf(*turn.source, kContentToolTags));
                if (const auto *const calls = arrayOf(*turn.source, "tool_calls")) appendCalls(out, *calls);
                out.appendControl(kEos);
                break;
            }
            // An answer follows, or is asked for.
            const bool last = i + 1 == turns.size();
            if (last ? !add_generation_prompt : turns[i + 1].role != Role::Assistant && turns[i + 1].role != Role::LatestReminder) continue;
            if (turn.role == Role::User || (turn.role == Role::System && i > 0))
            {
                out.appendControl(kAssistant);
                out.appendControl(policy.thinking && (keep_reasoning || place >= last_opening) ? kThinkStart : kThinkEnd);
            }
        }
        return out;
    }
    catch (const nlohmann::json::exception &error)
    {
        // A wrongly typed field is malformed input, not a server fault.
        throw std::invalid_argument(std::string("DeepSeek-V4.1 encoder: malformed message field: ") + error.what());
    }
} // namespace llaminar2::deepseek41
