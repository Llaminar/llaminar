/**
 * @file ToolCallParser.cpp
 * @brief Architecture-selected tool-call protocol parsers
 *
 * The parser is the boundary between model-native text and the OpenAI HTTP
 * contract.  Each implementation accepts one exact grammar and preserves a
 * malformed block as ordinary content.  It must not probe several parsers in
 * sequence: doing so could turn arbitrary generated text into an executable
 * tool invocation. Native Qwen argument boundaries use the admitted schema
 * and the parameter's newline framing so literal file bytes remain data.
 */

#include "ToolCallParser.h"
#include "Logger.h"
#include "PythonJson.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cctype>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>

using json = nlohmann::json;

namespace llaminar2
{

    /** @brief Length of the suffix which could grow into @p marker. */
    static size_t partialMarkerSuffixLength(
        std::string_view text,
        std::string_view marker)
    {
        const size_t maximum = std::min(text.size(), marker.size());
        for (size_t length = maximum; length > 0; --length)
        {
            if (text.substr(text.size() - length) == marker.substr(0, length))
                return length;
        }
        return 0;
    }

    /** @brief Return a copy without surrounding ASCII whitespace. */
    static std::string trimAsciiWhitespace(std::string_view value)
    {
        size_t first = 0;
        while (first < value.size() &&
               std::isspace(static_cast<unsigned char>(value[first])))
        {
            ++first;
        }

        size_t last = value.size();
        while (last > first &&
               std::isspace(static_cast<unsigned char>(value[last - 1])))
        {
            --last;
        }
        return std::string(value.substr(first, last - first));
    }

    /** @brief Trim accumulated human-readable content after protocol removal. */
    static void trimParsedContent(ToolCallParseResult &result)
    {
        result.content = trimAsciiWhitespace(result.content);
    }

    // =========================================================================
    // Hermes 2 Pro format parser
    // =========================================================================
    //
    // Hermes 2 Pro format (used by Qwen 2.5, Qwen 3, Hermes 2/3):
    //   <tool_call>
    //   {"name": "get_weather", "arguments": {"location": "Paris"}}
    //   </tool_call>
    //
    // Multiple tool calls can appear sequentially. Any text outside
    // <tool_call>...</tool_call> blocks is treated as regular content.

    static ToolCallParseResult parseHermes2Pro(const std::string &text)
    {
        ToolCallParseResult result;

        const std::string open_tag = "<tool_call>";
        const std::string close_tag = "</tool_call>";

        size_t pos = 0;
        std::string content_parts;

        while (pos < text.size())
        {
            // Find next <tool_call> tag
            size_t tag_start = text.find(open_tag, pos);

            if (tag_start == std::string::npos)
            {
                // No more tool calls — rest is content
                content_parts += text.substr(pos);
                break;
            }

            // Text before the tag is content
            if (tag_start > pos)
            {
                content_parts += text.substr(pos, tag_start - pos);
            }

            // Find closing tag
            size_t json_start = tag_start + open_tag.size();
            size_t tag_end = text.find(close_tag, json_start);

            if (tag_end == std::string::npos)
            {
                // Unclosed tag — treat rest as content
                LOG_WARN("[ToolCallParser] Unclosed <tool_call> tag at position " << tag_start);
                const std::string raw_block = text.substr(tag_start);
                result.malformed_tool_calls.push_back(MalformedToolCallDiagnostic{
                    raw_block, "", "unclosed <tool_call> block (missing '</tool_call>')"});
                content_parts += raw_block;
                break;
            }

            const std::string raw_block =
                text.substr(tag_start, tag_end + close_tag.size() - tag_start);

            // Extract JSON between tags
            std::string json_str = text.substr(json_start, tag_end - json_start);

            // Trim whitespace
            size_t first = json_str.find_first_not_of(" \t\n\r");
            size_t last = json_str.find_last_not_of(" \t\n\r");
            if (first != std::string::npos)
                json_str = json_str.substr(first, last - first + 1);

            // Parse JSON
            try
            {
                // Lossless parse; an inexact number makes the block literal content.
                json tc_json = parseJsonExact<json>(json_str);
                if (tc_json.is_discarded())
                    throw std::invalid_argument("not valid or exactly representable JSON");
                if (!tc_json.is_object())
                    throw std::invalid_argument("tool call payload must be a JSON object");

                ToolCall tc;
                tc.id = generateToolCallId();

                if (tc_json.contains("name"))
                {
                    if (!tc_json["name"].is_string())
                        throw std::invalid_argument("tool call 'name' field must be a string");
                    tc.name = tc_json["name"].get<std::string>();
                }

                // Arguments can be a string or object
                if (tc_json.contains("arguments"))
                {
                    if (tc_json["arguments"].is_string())
                        tc.arguments = tc_json["arguments"].get<std::string>();
                    else
                        tc.arguments = tc_json["arguments"].dump();
                }

                if (!tc.name.empty())
                {
                    result.tool_calls.push_back(std::move(tc));
                }
                else
                {
                    LOG_WARN("[ToolCallParser] Tool call JSON missing 'name' field");
                    result.malformed_tool_calls.push_back(MalformedToolCallDiagnostic{
                        raw_block, "", "tool call JSON is missing required non-empty 'name' field"});
                    content_parts += raw_block;
                }
            }
            catch (const std::exception &e)
            {
                LOG_WARN("[ToolCallParser] Failed to parse tool call JSON: " << e.what());
                result.malformed_tool_calls.push_back(MalformedToolCallDiagnostic{
                    raw_block, "", std::string("invalid JSON in <tool_call> block: ") + e.what()});
                // Treat the whole block as content
                content_parts += raw_block;
            }

            pos = tag_end + close_tag.size();
        }

        result.content = std::move(content_parts);
        trimParsedContent(result);

        return result;
    }

    // =========================================================================
    // Qwen 3 native XML-like format parser
    // =========================================================================
    //
    // The Qwen 3.5/3.8 template emits this deliberately small grammar:
    //   <tool_call>
    //   <function=get_weather>
    //   <parameter=city>
    //   Paris
    //   </parameter>
    //   </function>
    //   </tool_call>
    //
    // This is not Hermes JSON despite sharing the outer <tool_call> tag.  The
    // implementation below parses only the installed grammar and rejects a
    // partial function or parameter as a whole so clients never execute a call
    // assembled from incomplete model output.

    /** @brief Whether a Qwen function or parameter name is unambiguous. */
    static bool isQwenToolName(const std::string &name)
    {
        if (name.empty())
            return false;
        for (const unsigned char ch : name)
        {
            if (!(std::isalnum(ch) || ch == '_' || ch == '-' || ch == '.'))
                return false;
        }
        return true;
    }

    /** @brief Whether a JSON Schema node explicitly admits @p type_name. */
    static bool schemaAdmitsType(const json &schema, std::string_view type_name)
    {
        if (!schema.is_object())
            return false;
        if (const auto it = schema.find("type"); it != schema.end())
        {
            if (it->is_string())
                return it->get_ref<const std::string &>() == type_name;
            if (it->is_array())
            {
                for (const auto &entry : *it)
                    if (entry.is_string() && entry.get_ref<const std::string &>() == type_name)
                        return true;
            }
        }
        for (const char *combinator : {"anyOf", "oneOf"})
        {
            if (const auto it = schema.find(combinator); it != schema.end() && it->is_array())
            {
                for (const auto &branch : *it)
                    if (schemaAdmitsType(branch, type_name))
                        return true;
            }
        }
        return false;
    }

    /** @brief Whether a JSON Schema node declares any explicit type constraint. */
    static bool schemaHasExplicitType(const json &schema)
    {
        if (!schema.is_object())
            return false;
        if (schema.contains("type"))
            return true;
        for (const char *combinator : {"anyOf", "oneOf"})
        {
            if (const auto it = schema.find(combinator); it != schema.end() && it->is_array())
            {
                for (const auto &branch : *it)
                    if (schemaHasExplicitType(branch))
                        return true;
            }
        }
        return false;
    }

    /** @brief Human-readable type summary for parser diagnostics. */
    static std::string describeSchemaType(const json &schema)
    {
        std::vector<std::string> types;
        auto append_unique = [&](const std::string &t) {
            if (std::find(types.begin(), types.end(), t) == types.end())
                types.push_back(t);
        };
        for (const char *candidate : {"boolean", "integer", "number", "string", "object", "array", "null"})
        {
            if (schemaAdmitsType(schema, candidate))
                append_unique(candidate);
        }
        if (types.empty())
            return "JSON value";
        std::string joined;
        for (size_t i = 0; i < types.size(); ++i)
        {
            if (i > 0)
                joined += " | ";
            joined += types[i];
        }
        return joined;
    }

    /** @brief Check whether a parsed JSON value satisfies an explicit JSON Schema type. */
    static bool jsonMatchesSchemaType(const json &value, const json &schema)
    {
        if (!schemaHasExplicitType(schema))
            return true;
        if (value.is_boolean())
            return schemaAdmitsType(schema, "boolean");
        if (value.is_null())
            return schemaAdmitsType(schema, "null");
        if (value.is_number_integer() || value.is_number_unsigned())
            return schemaAdmitsType(schema, "integer") || schemaAdmitsType(schema, "number");
        if (value.is_number_float())
            return schemaAdmitsType(schema, "number");
        if (value.is_object())
            return schemaAdmitsType(schema, "object");
        if (value.is_array())
            return schemaAdmitsType(schema, "array");
        if (value.is_string())
            return schemaAdmitsType(schema, "string");
        return false;
    }

    /** @brief Decode unambiguous Python/YAML scalar spellings for strictly typed non-string schemas. */
    static std::optional<json> coerceScalarBySchema(std::string_view trimmed,
                                                    const json &schema)
    {
        if (schemaAdmitsType(schema, "string"))
            return std::nullopt;
        if (schemaAdmitsType(schema, "boolean"))
        {
            if (trimmed == "true" || trimmed == "True" || trimmed == "TRUE")
                return json(true);
            if (trimmed == "false" || trimmed == "False" || trimmed == "FALSE")
                return json(false);
        }
        if (schemaAdmitsType(schema, "null"))
        {
            if (trimmed == "null" || trimmed == "None" || trimmed == "NONE")
                return json(nullptr);
        }
        if (schemaAdmitsType(schema, "integer") || schemaAdmitsType(schema, "number"))
        {
            json reparsed = parseJsonExact<json>(trimmed);
            if (!reparsed.is_discarded())
            {
                if (schemaAdmitsType(schema, "integer") &&
                    (reparsed.is_number_integer() || reparsed.is_number_unsigned()))
                    return reparsed;
                if (schemaAdmitsType(schema, "number") && reparsed.is_number())
                    return reparsed;
            }
        }
        return std::nullopt;
    }

    /**
     * @brief Decode a native parameter body into one JSON argument value.
     *
     * The template puts one framing newline before and after each value. Only
     * those two bytes are syntax; indentation and additional newlines belong
     * to file contents and edit search strings. JSON-looking string values
     * must stay strings, including quotes, numbers, booleans and JSON documents.
     * Non-string parameters are JSON values according to their declared schema;
     * unambiguous scalar spellings (such as Python True/False/None or quoted
     * numeric/boolean literals when string is not admitted) are normalized
     * strictly under the schema, while malformed payloads fail closed with an
     * actionable diagnostic.
     * @param body Raw parameter bytes between the native delimiters.
     * @param schema Declared property schema from the admitted function.
     * @param error_out Populated with a human-readable diagnostic on failure.
     * @return Decoded value, or no value when a typed JSON body is malformed.
     */
    static std::optional<json> decodeQwenParameterValue(std::string_view body,
                                                        const json &schema,
                                                        std::string &error_out)
    {
        if (body.starts_with("\r\n"))
            body.remove_prefix(2);
        else if (body.starts_with('\n'))
            body.remove_prefix(1);
        if (body.ends_with("\r\n"))
            body.remove_suffix(2);
        else if (body.ends_with('\n'))
            body.remove_suffix(1);

        if (schema.value("type", json{}) == "string")
            return std::string(body);

        json parsed = parseJsonExact<json>(body);
        if (!parsed.is_discarded())
        {
            if (jsonMatchesSchemaType(parsed, schema))
                return parsed;
            if (parsed.is_string())
            {
                const std::string inner = trimAsciiWhitespace(parsed.get_ref<const std::string &>());
                if (auto coerced = coerceScalarBySchema(inner, schema))
                    return coerced;
            }
            error_out = "value does not match declared schema type '" +
                        describeSchemaType(schema) + "'";
            return std::nullopt;
        }

        const std::string trimmed = trimAsciiWhitespace(body);
        if (auto coerced = coerceScalarBySchema(trimmed, schema))
            return coerced;

        error_out = "expected valid JSON " + describeSchemaType(schema) +
                    " (use lowercase true/false/null and double-quoted strings)";
        return std::nullopt;
    }

    /** @brief Format up to @p limit names from a JSON tools/properties list for diagnostics. */
    static std::string summarizeToolNames(const json &tools, size_t limit = 12)
    {
        if (!tools.is_array())
            return {};
        std::string out;
        size_t count = 0;
        for (const auto &tool : tools)
        {
            if (!tool.is_object() || !tool.contains("function") || !tool["function"].is_object())
                continue;
            const auto name_it = tool["function"].find("name");
            if (name_it == tool["function"].end() || !name_it->is_string())
                continue;
            if (count == limit)
            {
                out += ", ...";
                break;
            }
            if (count > 0)
                out += ", ";
            out += name_it->get_ref<const std::string &>();
            ++count;
        }
        return out;
    }

    /** @brief Format declared property names for diagnostics. */
    static std::string summarizePropertyNames(const json &properties, size_t limit = 16)
    {
        if (!properties.is_object())
            return {};
        std::string out;
        size_t count = 0;
        for (const auto &[key, _] : properties.items())
        {
            if (count == limit)
            {
                out += ", ...";
                break;
            }
            if (count > 0)
                out += ", ";
            out += key;
            ++count;
        }
        return out;
    }

    /** @return An admitted function's parameter schema, without guessing unknown tools. */
    static const json *qwenFunctionParameters(const json &tools, const std::string &name)
    {
        if (!tools.is_array())
            return nullptr;
        for (const auto &tool : tools)
        {
            if (!tool.is_object() || !tool.contains("function"))
                continue;
            const auto &function = tool["function"];
            if (function.is_object() && function.value("name", json{}) == name &&
                function.contains("parameters") && function["parameters"].is_object())
                return &function["parameters"];
        }
        return nullptr;
    }

    /**
     * @brief Find the outer Qwen terminator after the function's closing frontier.
     * @param text Complete or growing native generation bytes.
     * @param begin First payload byte after the outer opening tag.
     * @return Closing-tag position, or npos until its structural predecessor exists.
     *
     * File contents routinely contain literal protocol tags. A tool terminator
     * inside a parameter is data unless it follows the function terminator;
     * streaming and complete-response parsing must use the same boundary rule.
     */
    static size_t qwenToolBlockEnd(std::string_view text, size_t begin)
    {
        constexpr std::string_view function_close = "</function>";
        constexpr std::string_view tool_close = "</tool_call>";
        for (size_t close = text.find(tool_close, begin); close != std::string_view::npos;
             close = text.find(tool_close, close + tool_close.size()))
        {
            size_t predecessor = close;
            while (predecessor > begin && std::isspace(static_cast<unsigned char>(text[predecessor - 1])))
                --predecessor;
            if (predecessor >= begin + function_close.size() &&
                text.substr(predecessor - function_close.size(), function_close.size()) == function_close)
                return close;
        }
        return std::string_view::npos;
    }

    /**
     * @brief Find a framed parameter terminator followed by an admitted element.
     * @param body Native function bytes.
     * @param begin First value byte after the parameter opening tag.
     * @param function_end Authenticated closing position of the containing function.
     * @param properties Object containing the admitted function's argument schemas.
     * @return Structural closing position, or npos for an incomplete parameter.
     *
     * A newline-framed value has a line boundary on either side of its closing
     * tag. Native generations can omit the newline before that tag, especially
     * when asked to write a string without a trailing newline. Entirely inline
     * tag pairs remain file content, even if their names match real arguments.
     * An unknown parameter name cannot establish a grammar boundary inside a
     * value. Compact native parameters retain their unframed delimiters.
     */
    static size_t qwenParameterEnd(std::string_view body, size_t begin,
                                   size_t function_end, const json &properties)
    {
        constexpr std::string_view close_tag = "</parameter>";
        constexpr std::string_view open_tag = "<parameter=";
        const bool newline_framed = body.substr(begin).starts_with('\n') ||
                                    body.substr(begin).starts_with("\r\n");
        for (size_t close = body.find(close_tag, begin); close < function_end;
             close = body.find(close_tag, close + close_tag.size()))
        {
            size_t next = close + close_tag.size();
            bool closes_line = close > begin && body[close - 1] == '\n';
            while (next < function_end && std::isspace(static_cast<unsigned char>(body[next])))
            {
                closes_line |= body[next] == '\n';
                ++next;
            }
            if (newline_framed && !closes_line)
                continue;
            if (next == function_end)
                return close;
            if (!body.substr(next).starts_with(open_tag))
                continue;
            const size_t name_begin = next + open_tag.size();
            const size_t name_end = body.find('>', name_begin);
            if (name_end >= function_end)
                continue;
            const std::string name = trimAsciiWhitespace(body.substr(name_begin, name_end - name_begin));
            if (isQwenToolName(name) && properties.contains(name) && properties[name].is_object())
                return close;
        }
        return std::string_view::npos;
    }

    /**
     * @brief Parse the payload of one complete Qwen @c <tool_call> block.
     * @param payload Bytes between @c <tool_call> and @c </tool_call>.
     * @param tools Admitted OpenAI function definitions.
     * @param tool_name_out Best-effort function name when known (for diagnostics).
     * @param error_out Actionable diagnostic when parsing fails.
     * @return A call only when every delimiter, identifier, type, and required key is valid.
     */
    static std::optional<ToolCall> parseQwen3XmlPayload(std::string_view payload,
                                                        const json &tools,
                                                        std::string &tool_name_out,
                                                        std::string &error_out)
    {
        static constexpr std::string_view function_open = "<function=";
        static constexpr std::string_view function_close = "</function>";
        static constexpr std::string_view parameter_open = "<parameter=";
        static constexpr std::string_view parameter_close = "</parameter>";

        tool_name_out.clear();
        error_out.clear();

        const std::string body = trimAsciiWhitespace(payload);
        if (body.compare(0, function_open.size(), function_open) != 0)
        {
            error_out = "expected '<function=name>' inside <tool_call>";
            return std::nullopt;
        }

        const size_t function_name_end = body.find('>', function_open.size());
        if (function_name_end == std::string::npos)
        {
            error_out = "missing '>' after '<function='";
            return std::nullopt;
        }
        const std::string function_name = trimAsciiWhitespace(
            std::string_view(body).substr(
                function_open.size(),
                function_name_end - function_open.size()));
        if (!isQwenToolName(function_name))
        {
            error_out = "invalid function name '" + function_name + "'";
            return std::nullopt;
        }
        tool_name_out = function_name;

        const json *parameters = qwenFunctionParameters(tools, function_name);
        if (!parameters)
        {
            const std::string allowed = summarizeToolNames(tools);
            error_out = "unknown tool '" + function_name + "'" +
                        (allowed.empty() ? " (not in the declared tools list)"
                                         : " (allowed tools: " + allowed + ")");
            return std::nullopt;
        }

        const size_t function_close_pos = body.rfind(function_close);
        if (function_close_pos == std::string::npos ||
            function_close_pos < function_name_end + 1 ||
            !trimAsciiWhitespace(std::string_view(body).substr(
                                     function_close_pos + function_close.size()))
                 .empty())
        {
            error_out = "missing or misplaced '</function>' closing tag";
            return std::nullopt;
        }

        json arguments = json::object();
        size_t cursor = function_name_end + 1;
        while (cursor < function_close_pos)
        {
            while (cursor < function_close_pos &&
                   std::isspace(static_cast<unsigned char>(body[cursor])))
            {
                ++cursor;
            }
            if (cursor == function_close_pos)
                break;
            if (body.compare(cursor, parameter_open.size(), parameter_open) != 0)
            {
                error_out = "expected '<parameter=name>' inside <function=" + function_name + ">";
                return std::nullopt;
            }

            const size_t parameter_name_begin = cursor + parameter_open.size();
            const size_t parameter_name_end = body.find('>', parameter_name_begin);
            if (parameter_name_end == std::string::npos ||
                parameter_name_end >= function_close_pos)
            {
                error_out = "missing '>' after '<parameter='";
                return std::nullopt;
            }
            const std::string parameter_name = trimAsciiWhitespace(
                std::string_view(body).substr(
                    parameter_name_begin,
                    parameter_name_end - parameter_name_begin));
            if (!isQwenToolName(parameter_name))
            {
                error_out = "invalid parameter name '" + parameter_name + "'";
                return std::nullopt;
            }
            if (arguments.contains(parameter_name))
            {
                error_out = "duplicate parameter '" + parameter_name + "' for tool '" + function_name + "'";
                return std::nullopt;
            }

            const auto properties = parameters->find("properties");
            if (properties == parameters->end() || !properties->is_object() ||
                !properties->contains(parameter_name) || !(*properties)[parameter_name].is_object())
            {
                const std::string allowed =
                    (properties != parameters->end() && properties->is_object())
                        ? summarizePropertyNames(*properties)
                        : std::string{};
                error_out = "unknown parameter '" + parameter_name + "' for tool '" + function_name + "'" +
                            (allowed.empty() ? "" : " (allowed parameters: " + allowed + ")");
                return std::nullopt;
            }
            const size_t value_begin = parameter_name_end + 1;
            const size_t parameter_close_pos = qwenParameterEnd(
                body, value_begin, function_close_pos, *properties);
            if (parameter_close_pos == std::string::npos ||
                parameter_close_pos > function_close_pos)
            {
                error_out = "missing closing '</parameter>' tag for parameter '" + parameter_name + "'";
                return std::nullopt;
            }
            std::string decode_error;
            auto value = decodeQwenParameterValue(
                std::string_view(body).substr(
                    value_begin,
                    parameter_close_pos - value_begin),
                (*properties)[parameter_name],
                decode_error);
            if (!value)
            {
                error_out = "invalid value for parameter '" + parameter_name + "' of tool '" +
                            function_name + "': " + decode_error;
                return std::nullopt;
            }
            arguments[parameter_name] = std::move(*value);
            cursor = parameter_close_pos + parameter_close.size();
        }

        // A complete outer delimiter does not prove a complete invocation.
        // Keep incomplete model output inert instead of asking the client to
        // execute an argument object that violates its required-key contract.
        if (const auto required = parameters->find("required"); required != parameters->end())
        {
            if (!required->is_array())
            {
                error_out = "tool '" + function_name + "' schema has invalid 'required' field";
                return std::nullopt;
            }
            std::string missing;
            for (const auto &name : *required)
            {
                if (!name.is_string())
                {
                    error_out = "tool '" + function_name + "' schema has non-string required key";
                    return std::nullopt;
                }
                const auto &key = name.get_ref<const std::string &>();
                if (!arguments.contains(key))
                {
                    if (!missing.empty())
                        missing += ", ";
                    missing += key;
                }
            }
            if (!missing.empty())
            {
                error_out = "missing required parameter(s) for tool '" + function_name + "': " + missing;
                return std::nullopt;
            }
        }

        ToolCall call;
        call.id = generateToolCallId();
        call.name = function_name;
        call.arguments = arguments.dump();
        return call;
    }

    /** @brief Extract every complete Qwen tool-call block in generation order. */
    static ToolCallParseResult parseQwen3Xml(const std::string &text, const json &tools)
    {
        static const std::string open_tag = "<tool_call>";
        static const std::string close_tag = "</tool_call>";

        ToolCallParseResult result;
        size_t cursor = 0;
        while (cursor < text.size())
        {
            const size_t block_begin = text.find(open_tag, cursor);
            if (block_begin == std::string::npos)
            {
                result.content += text.substr(cursor);
                break;
            }
            result.content += text.substr(cursor, block_begin - cursor);

            const size_t payload_begin = block_begin + open_tag.size();
            const size_t block_end = qwenToolBlockEnd(text, payload_begin);
            if (block_end == std::string::npos)
            {
                LOG_WARN("[ToolCallParser] Unclosed Qwen <tool_call> tag at position "
                         << block_begin);
                const std::string raw_block = text.substr(block_begin);
                result.malformed_tool_calls.push_back(MalformedToolCallDiagnostic{
                    raw_block, "", "unclosed <tool_call> block (missing '</function></tool_call>')"});
                result.content += raw_block;
                break;
            }

            std::string tool_name;
            std::string parse_error;
            auto call = parseQwen3XmlPayload(
                std::string_view(text).substr(payload_begin, block_end - payload_begin),
                tools, tool_name, parse_error);
            if (call)
            {
                result.tool_calls.push_back(std::move(*call));
            }
            else
            {
                LOG_WARN("[ToolCallParser] Malformed Qwen native tool-call block at position "
                         << block_begin << ": " << parse_error);
                const std::string raw_block = text.substr(
                    block_begin,
                    block_end + close_tag.size() - block_begin);
                result.malformed_tool_calls.push_back(MalformedToolCallDiagnostic{
                    raw_block, std::move(tool_name), std::move(parse_error)});
                result.content += raw_block;
            }
            cursor = block_end + close_tag.size();
        }

        trimParsedContent(result);
        return result;
    }

    // =========================================================================
    // DeepSeek DSML parser
    // =========================================================================
    //
    // V4 and V4.1 share one state machine; a DsmlDialect holds the spelling of the tags and how strictly an
    // invoke is read. The model schema selects the dialect, never the text.
    //
    // V4 grammar (vLLM vllm/parser/deepseek_v4.py, the production comparison
    // target; reasoning is split before this parser):
    //
    //   [content]\n\n<｜DSML｜tool_calls>
    //   <｜DSML｜invoke name="f">
    //   <｜DSML｜parameter name="k" string="true|false">v</｜DSML｜parameter>
    //   </｜DSML｜invoke>
    //   </｜DSML｜tool_calls>
    //
    // - The section opens at <｜DSML｜tool_calls>, the observed misspellings
    //   <｜DSML｜toolcalls>/<｜DSML｜tool>, or a bare invoke. The official
    //   encoder writes "\n\n" before the section and the official parser
    //   (encoding_dsv4.py parse_message_from_completion_text, stop token
    //   "\n\n<｜DSML｜tool_calls") removes it from the content. Deliberate
    //   difference from vLLM, which keeps it (strip_content_whitespace_with_tools
    //   = False): replaying vLLM's content re-renders "\n\n\n\n" before the
    //   section, while this keeps a replayed tool turn byte-identical to the
    //   trained format.
    // - An invoke ends at </｜DSML｜invoke> or </｜DSML｜tool_calls>.
    // - Parameters: string="true" keeps the raw text; otherwise (or with the
    //   attribute missing) JSON, falling back to the raw text. A parameter ends
    //   at its close tag or at the next parameter head. Arguments are emitted
    //   with Python json.dumps spelling.
    // - A tool call ends the turn: text between/after invokes is dropped.
    // - Fail closed: a section without one complete invoke stays content, and
    //   an incomplete trailing invoke becomes content after the complete calls.
    //
    // V4.1 grammar (encoding/encoding.py of the model repository, parse_tool_calls): a space precedes every
    // tag name, "<｜DSML｜ calls>", "<｜DSML｜ invoke name=..>", "<｜DSML｜ parameter name=.. string=..>".
    //
    // - The model writes "｜DSML｜" in a tag with one token, and with ordinary tokens when it quotes a tag, for
    //   example while it repeats or writes a file. The server passes the places of the token, and the reader then
    //   takes every other spelling as text. Otherwise a repeated section would run as a call.
    // - The section opens at "\n\n<｜DSML｜ calls>". Without the blank line, for example in a code fence, the tags are
    //   text that the model quotes.
    // - Parameters are read one after the other, so a value may contain every tag but the one that closes it.
    // - A missing string attribute, a repeated name, text between parameters, a value that is not JSON where
    //   string="false" says so, and a missing close tag reject the invoke, as the official parser does.
    // - Stricter than the official parser: a function name or a key that holds "\">" rejects the invoke. Its patterns
    //   take the shortest name that fits, so an invoke that is not closed would lend its name to the next one, and a
    //   head without its attribute would find one in the value: another function or a cut value would then run.
    // - Arguments keep the spelling of the model's JSON values. Blank text between tags is free.
    // - The section ends at "</｜DSML｜ calls>"; nothing behind it is a call.
    // - "space::name" calls the function of a tool that was declared with a namespace.

    namespace
    {
        const std::string kDsml = "｜DSML｜";

        /** @brief How an invoke is read. */
        enum class DsmlGrammar
        {
            Tolerant, ///< V4: the variants that vLLM accepts from production output.
            Official  ///< V4.1: what the official parser accepts.
        };

        /** @brief Immutable spelling of the DSML tags of one model family. */
        struct DsmlDialect
        {
            DsmlGrammar grammar;
            std::string invoke_start;  ///< Up to the tag name.
            std::string invoke_prefix; ///< Up to the function name.
            std::string invoke_end, section_end, param_start, param_close;
            std::vector<std::string> openers;         ///< Section openers; those with the separator start earlier and so win ties.
            std::vector<std::string> reasoning_exits; ///< Openers that end an unclosed reasoning.
        };

        DsmlDialect dsmlDialect(DsmlGrammar grammar, const std::string &section, const std::string &invoke, const std::string &parameter)
        {
            return {.grammar = grammar,
                    .invoke_start = "<" + kDsml + invoke,
                    .invoke_prefix = "<" + kDsml + invoke + " name=\"",
                    .invoke_end = "</" + kDsml + invoke + ">",
                    .section_end = "</" + kDsml + section + ">",
                    .param_start = "<" + kDsml + parameter,
                    .param_close = "</" + kDsml + parameter + ">",
                    .openers = {}, .reasoning_exits = {}};
        }

        const DsmlDialect kDsmlV4 = [] {
            auto d = dsmlDialect(DsmlGrammar::Tolerant, "tool_calls", "invoke", "parameter");
            // vLLM's TOOL_START terminals: the canonical opener and the two misspellings observed in production.
            // A bare invoke is not a reasoning exit there (it is only accepted from CONTENT).
            d.reasoning_exits = {"<" + kDsml + "tool_calls>", "<" + kDsml + "toolcalls>", "<" + kDsml + "tool>"};
            auto plain = d.reasoning_exits;
            plain.push_back(d.invoke_prefix);
            for (const auto &opener : plain) d.openers.push_back("\n\n" + opener);
            d.openers.insert(d.openers.end(), plain.begin(), plain.end());
            return d;
        }();

        const DsmlDialect kDsmlV41 = [] {
            auto d = dsmlDialect(DsmlGrammar::Official, " calls", " invoke", " parameter");
            d.openers = {"\n\n<" + kDsml + " calls>"};
            return d;
        }();

        /** @return The dialect of a DSML format, or null for every other format. */
        const DsmlDialect *dsmlDialectOf(ToolCallFormat format)
        {
            return format == ToolCallFormat::DEEPSEEK_V4_DSML    ? &kDsmlV4
                   : format == ToolCallFormat::DEEPSEEK_V41_DSML ? &kDsmlV41
                                                                 : nullptr;
        }

        /** @brief Text whose tags are known by their spelling, or also by the places of their tokens. */
        struct DsmlText
        {
            const std::string &text;
            const std::vector<size_t> *tokens = nullptr; ///< Ascending; null when every spelling counts.

            bool holds(const std::string &tag, size_t at) const
            {
                return text.compare(at, tag.size(), tag) == 0 &&
                       (!tokens || std::binary_search(tokens->begin(), tokens->end(), at + tag.find(kDsml)));
            }
            size_t find(const std::string &tag, size_t from = 0) const
            {
                size_t at = text.find(tag, from);
                while (at != std::string::npos && !holds(tag, at)) at = text.find(tag, at + 1);
                return at;
            }
        };

        size_t findDsmlSection(const DsmlDialect &dialect, const DsmlText &text)
        {
            size_t best = std::string::npos;
            for (const auto &opener : dialect.openers)
                best = std::min(best, text.find(opener));
            return best;
        }

        size_t dsmlPartialOpenerLength(const DsmlDialect &dialect, const std::string &text)
        {
            size_t held = 0;
            for (const auto &opener : dialect.openers)
                held = std::max(held, partialMarkerSuffixLength(text, opener));
            return held;
        }

        /** @brief One invoke at the front of a section. */
        struct DsmlInvoke
        {
            enum class State
            {
                Incomplete, ///< More text may still complete it.
                Complete,
                Rejected ///< Its text is complete and no call.
            };
            State state = State::Incomplete;
            size_t end = 0; ///< First byte behind it, unless incomplete.
            std::string name, name_space;
            std::string arguments; ///< JSON object text of a complete one.
            std::string error;     ///< Why it is rejected, or what an incomplete one lacks when the grammar knows.
        };

        bool isRegexSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

        /**
         * @brief Match `\s+name="([^"]+)"(?:\s+string="([^"]*)")?\s*>` at @p i.
         * @return Position after '>' or npos.
         */
        size_t matchDsmlParamHead(const std::string &raw, size_t i, std::string &name,
                                  std::optional<std::string> &is_string)
        {
            const size_t ws = i;
            while (i < raw.size() && isRegexSpace(raw[i])) ++i;
            if (i == ws || raw.compare(i, 6, "name=\"") != 0) return std::string::npos;
            i += 6;
            const size_t name_end = raw.find('"', i);
            if (name_end == std::string::npos || name_end == i) return std::string::npos;
            name = raw.substr(i, name_end - i);
            i = name_end + 1;
            // Optional string attribute (regex backtracks to "absent" when it does not match).
            size_t j = i;
            while (j < raw.size() && isRegexSpace(raw[j])) ++j;
            is_string.reset();
            if (j > i && raw.compare(j, 8, "string=\"") == 0)
            {
                const size_t value_end = raw.find('"', j + 8);
                if (value_end != std::string::npos)
                {
                    is_string = raw.substr(j + 8, value_end - j - 8);
                    i = value_end + 1;
                }
            }
            while (i < raw.size() && isRegexSpace(raw[i])) ++i;
            return i < raw.size() && raw[i] == '>' ? i + 1 : std::string::npos;
        }

        /** @brief Position of the next `<｜DSML｜parameter\s+name=` at or after @p from. */
        size_t findDsmlNextParamHead(const std::string &raw, size_t from)
        {
            for (size_t p = raw.find(kDsmlV4.param_start, from); p != std::string::npos;
                 p = raw.find(kDsmlV4.param_start, p + 1))
            {
                size_t i = p + kDsmlV4.param_start.size();
                const size_t ws = i;
                while (i < raw.size() && isRegexSpace(raw[i])) ++i;
                if (i > ws && raw.compare(i, 5, "name=") == 0) return p;
            }
            return std::string::npos;
        }

        /**
         * @brief _dsml_arg_converter (complete parameters only).
         * @return Arguments, or nullopt when a typed value is not exactly representable
         *         (the invoke then stays literal content rather than an altered call).
         */
        std::optional<nlohmann::ordered_json> convertDsmlArguments(const std::string &raw)
        {
            nlohmann::ordered_json params = nlohmann::ordered_json::object();
            size_t pos = 0;
            for (size_t p = raw.find(kDsmlV4.param_start, pos); p != std::string::npos; p = raw.find(kDsmlV4.param_start, pos))
            {
                std::string name;
                std::optional<std::string> is_string;
                const size_t value_start = matchDsmlParamHead(raw, p + kDsmlV4.param_start.size(), name, is_string);
                if (value_start == std::string::npos) { pos = p + 1; continue; }
                const size_t close = raw.find(kDsmlV4.param_close, value_start);
                const size_t next = findDsmlNextParamHead(raw, value_start);
                const size_t end = std::min(close, next);
                if (end == std::string::npos) { pos = p + 1; continue; }
                const std::string value = raw.substr(value_start, end - value_start);
                if (is_string && *is_string == "true")
                    params[name] = value;
                else
                {
                    // vLLM keeps non-JSON text as a string; JSON whose numbers
                    // cannot be represented exactly is not executable at all.
                    if (hasOutOfRangeInteger(value)) return std::nullopt;
                    auto parsed = nlohmann::ordered_json::parse(value, nullptr, false);
                    params[name] = parsed.is_discarded() ? nlohmann::ordered_json(value) : std::move(parsed);
                }
                pos = end == close ? close + kDsmlV4.param_close.size() : next;
            }
            return params;
        }

        /** @brief _unwrap_wrapper_args: remove a spurious {"arguments"|"input": {...}} wrapper. */
        std::string unwrapDsmlWrapperArguments(const nlohmann::ordered_json &args, const json &tools,
                                               const std::string &function_name)
        {
            const std::string original = pythonJsonDumps(args);
            if (!tools.is_array() || tools.empty() || function_name.empty() || !args.is_object()) return original;
            const json *properties = nullptr;
            for (const auto &tool : tools)
                if (tool.contains("function") && tool["function"].value("name", "") == function_name &&
                    tool["function"].contains("parameters") && tool["function"]["parameters"].contains("properties") &&
                    tool["function"]["parameters"]["properties"].is_object())
                {
                    properties = &tool["function"]["parameters"]["properties"];
                    break;
                }
            if (!properties || properties->empty()) return original;
            for (const char *wrapper : {"arguments", "input"})
            {
                if (args.size() != 1 || !args.contains(wrapper) || properties->contains(wrapper)) continue;
                nlohmann::ordered_json inner = args[wrapper];
                if (inner.is_string())
                {
                    inner = parseJsonExact<nlohmann::ordered_json>(inner.get<std::string>());
                    if (inner.is_discarded()) return original;
                }
                if (!inner.is_object()) continue;
                const bool subset = std::all_of(inner.items().begin(), inner.items().end(),
                                                [&](const auto &item) { return properties->contains(item.key()); });
                if (subset) return pythonJsonDumps(inner);
            }
            return original;
        }

        constexpr const char *kInexactInteger = "parameter value contains an integer outside exact 64-bit JSON range";

        /** @brief Read the V4 invoke at @p start, which begins with its prefix. */
        DsmlInvoke readTolerantInvoke(const std::string &text, size_t start, const json &tools)
        {
            const auto &d = kDsmlV4;
            DsmlInvoke invoke;
            const size_t name_start = start + d.invoke_prefix.size(), name_end = text.find("\">", name_start);
            if (name_end == std::string::npos) return invoke;
            const size_t a = text.find(d.invoke_end, name_end + 2), b = text.find(d.section_end, name_end + 2), args_end = std::min(a, b);
            if (args_end == std::string::npos) return invoke;
            invoke.end = args_end + (args_end == a ? d.invoke_end.size() : d.section_end.size());
            invoke.name = text.substr(name_start, name_end - name_start);
            if (const auto arguments = convertDsmlArguments(text.substr(name_end + 2, args_end - name_end - 2)))
            {
                invoke.state = DsmlInvoke::State::Complete;
                invoke.arguments = unwrapDsmlWrapperArguments(*arguments, tools, invoke.name);
                return invoke;
            }
            // Fail closed: an invoke whose typed value cannot be kept exactly is never executed.
            invoke.state = DsmlInvoke::State::Rejected;
            invoke.error = kInexactInteger;
            return invoke;
        }

        /** @brief Read the V4.1 invoke at @p start, as parse_tool_calls of the official encoding does. */
        DsmlInvoke readOfficialInvoke(const DsmlText &tags, size_t start)
        {
            constexpr std::string_view kNameHead = " name=\"", kHeadEnd = "\">", kStringHead = "\" string=\"";
            const auto &d = kDsmlV41;
            const std::string &text = tags.text;
            const std::string_view all(text);
            DsmlInvoke invoke;
            const auto lacks = [&](std::string what) {
                invoke.error = std::move(what);
                return invoke;
            };
            // The text of a rejected invoke ends at the next tag that can end it, so this one waits for that tag.
            const auto reject = [&](size_t from, std::string why) {
                invoke.error = std::move(why);
                const size_t own = tags.find(d.invoke_end, from), section = tags.find(d.section_end, from);
                if (std::min(own, section) == std::string::npos) return invoke;
                invoke.end = own < section ? own + d.invoke_end.size() : section;
                invoke.state = DsmlInvoke::State::Rejected;
                return invoke;
            };

            size_t at = std::min(tags.find(d.param_start, start), tags.find(d.invoke_end, start));
            if (at == std::string::npos) return lacks("the invoke is not closed (missing '" + d.invoke_end + "')");
            auto head = all.substr(start + d.invoke_start.size(), at - start - d.invoke_start.size());
            while (!head.empty() && isRegexSpace(head.back())) head.remove_suffix(1);
            if (!head.starts_with(kNameHead) || head.size() <= kNameHead.size() + kHeadEnd.size() || !head.ends_with(kHeadEnd))
                return reject(at, "an invoke must start with '" + d.invoke_prefix + "function\">'");
            invoke.name = head.substr(kNameHead.size(), head.size() - kNameHead.size() - kHeadEnd.size());
            if (const size_t swallowed = invoke.name.find(kHeadEnd); swallowed != std::string::npos)
            {
                invoke.name.erase(swallowed);
                return reject(at, "text or another invoke follows the head of the invoke, which is not closed (missing '" + d.invoke_end + "')");
            }
            if (const size_t separator = invoke.name.find("::"); separator != std::string::npos)
            {
                invoke.name_space = invoke.name.substr(0, separator);
                invoke.name.erase(0, separator + 2);
                if (invoke.name_space.empty() || invoke.name.empty() || invoke.name.find("::") != std::string::npos)
                    return reject(at, "a function is named 'name' or 'space::name', without empty parts");
            }

            std::string arguments = "{";
            std::vector<std::string> names;
            while (tags.holds(d.param_start, at))
            {
                const size_t close = tags.find(d.param_close, at);
                if (close == std::string::npos) return lacks("a parameter is not closed (missing '" + d.param_close + "')");
                const auto body = all.substr(at + d.param_start.size(), close - at - d.param_start.size());
                at = close + d.param_close.size();
                size_t name_end = body.starts_with(kNameHead) ? body.find(kStringHead, kNameHead.size()) : std::string_view::npos, value = 0;
                bool is_string = false;
                for (; name_end != std::string_view::npos; name_end = body.find(kStringHead, name_end + 1))
                {
                    const auto flag = body.substr(name_end + kStringHead.size());
                    is_string = flag.starts_with("true\">");
                    if (!is_string && !flag.starts_with("false\">")) continue;
                    value = name_end + kStringHead.size() + (is_string ? 6 : 7);
                    break;
                }
                if (body.substr(0, name_end).find(kHeadEnd) != std::string_view::npos) name_end = std::string_view::npos;
                if (name_end == std::string_view::npos)
                    return reject(at, "a parameter must start with '" + d.param_start + " name=\"key\" string=\"true\">' or string=\"false\"");
                std::string name(body.substr(kNameHead.size(), name_end - kNameHead.size())), content(body.substr(value));
                if (std::find(names.begin(), names.end(), name) != names.end()) return reject(at, "parameter '" + name + "' is given twice");
                if (!is_string)
                {
                    if (hasOutOfRangeInteger(content)) return reject(at, kInexactInteger);
                    if (!json::accept(content))
                        return reject(at, "the value of parameter '" + name + "' is not valid JSON; string=\"false\" requires JSON, and text needs string=\"true\"");
                }
                arguments += (names.empty() ? "" : ", ") + pythonJsonDumps(name) + ": " + (is_string ? pythonJsonDumps(content) : content);
                names.push_back(std::move(name));
                while (at < text.size() && isRegexSpace(text[at])) ++at;
                const auto rest = all.substr(at);
                if (tags.holds(d.param_start, at) || tags.holds(d.invoke_end, at)) continue;
                const std::string not_closed = "the invoke is not closed (missing '" + d.invoke_end + "')";
                if (std::string_view(d.param_start).starts_with(rest) || std::string_view(d.invoke_end).starts_with(rest) || std::string_view(d.section_end).starts_with(rest))
                    return lacks(not_closed);
                return reject(at, tags.holds(d.section_end, at) ? not_closed : "there is text between the parameters of the invoke");
            }
            invoke.state = DsmlInvoke::State::Complete;
            invoke.end = at + d.invoke_end.size();
            invoke.arguments = arguments + "}";
            return invoke;
        }
    } // namespace

    std::vector<StreamingToolCallSplitter::Event>
    StreamingToolCallSplitter::drainDsml(bool terminal)
    {
        const DsmlDialect &dialect = *dsmlDialectOf(format_);
        const bool official = dialect.grammar == DsmlGrammar::Official;
        const DsmlText text{buffer_, dsml_tokens_ ? &*dsml_tokens_ : nullptr};
        const auto drop = [&](size_t bytes) {
            buffer_.erase(0, bytes);
            if (!dsml_tokens_) return;
            std::erase_if(*dsml_tokens_, [&](size_t at) { return at < bytes; });
            for (auto &at : *dsml_tokens_) at -= bytes;
        };
        std::vector<Event> events;
        if (phase_ == Phase::Content)
        {
            const size_t section = findDsmlSection(dialect, text);
            if (section == std::string::npos)
            {
                const size_t held = terminal ? 0u : dsmlPartialOpenerLength(dialect, buffer_);
                if (buffer_.size() > held)
                {
                    events.push_back(Event::contentEvent(buffer_.substr(0, buffer_.size() - held)));
                    drop(buffer_.size() - held);
                }
                return events;
            }
            if (section > 0) events.push_back(Event::contentEvent(buffer_.substr(0, section)));
            drop(section);
            phase_ = Phase::ToolBlock;
            dsml_scan_ = 0;
            dsml_emitted_ = false;
            dsml_rejected_.clear();
            dsml_rejected_diags_.clear();
        }

        // Tool section: buffer_ retains the whole section so a call-less section
        // can still be returned verbatim. Emit each invoke once it closes.
        while (true)
        {
            size_t start = text.find(official ? dialect.invoke_start : dialect.invoke_prefix, dsml_scan_);
            if (official && text.find(dialect.section_end, dsml_scan_) < start) start = std::string::npos;
            const DsmlInvoke invoke = start == std::string::npos ? DsmlInvoke{}
                                      : official                 ? readOfficialInvoke(text, start)
                                                                 : readTolerantInvoke(buffer_, start, tools_);
            if (invoke.state == DsmlInvoke::State::Incomplete)
            {
                if (terminal)
                {
                    // Without an executed call the whole section is literal
                    // content exactly once (rejected invokes included);
                    // otherwise only rejected invokes and an incomplete tail.
                    std::string literal = !dsml_emitted_ ? buffer_
                        : dsml_rejected_ + (start != std::string::npos ? buffer_.substr(start) : std::string{});
                    if (!literal.empty())
                    {
                        MalformedToolCallDiagnostic diag;
                        diag.raw_block = literal;
                        if (!dsml_rejected_diags_.empty())
                        {
                            diag.tool_name = dsml_rejected_diags_.front().tool_name;
                            diag.error = dsml_rejected_diags_.front().error;
                        }
                        else
                        {
                            diag.tool_name = invoke.name;
                            diag.error = invoke.error.empty() ? "incomplete or malformed DSML tool-call section" : invoke.error;
                        }
                        events.push_back(Event::malformedToolCallEvent(
                            std::move(literal), std::move(diag)));
                    }
                    drop(buffer_.size());
                    dsml_rejected_.clear();
                    dsml_rejected_diags_.clear();
                    phase_ = Phase::Content;
                }
                return events;
            }
            dsml_scan_ = invoke.end;
            if (invoke.state == DsmlInvoke::State::Rejected)
            {
                // Its literal text is published once, when the section outcome is known (flush above).
                const std::string raw_invoke = buffer_.substr(start, invoke.end - start);
                dsml_rejected_ += raw_invoke;
                dsml_rejected_diags_.push_back(MalformedToolCallDiagnostic{raw_invoke, invoke.name, invoke.error});
                continue;
            }
            ToolCall call;
            call.id = generateToolCallId();
            call.name = invoke.name;
            call.name_space = invoke.name_space;
            call.arguments = invoke.arguments;
            events.push_back(Event::toolCallEvent(std::move(call)));
            dsml_emitted_ = true;
        }
    }

    /** @brief Batch DSML parse through the exact streaming state machine. */
    static ToolCallParseResult parseDsml(const std::string &text, ToolCallFormat format, const json &tools,
                                         const std::optional<std::vector<size_t>> &tag_tokens)
    {
        StreamingToolCallSplitter splitter(format, tools, tag_tokens ? ToolTagRecognition::Token : ToolTagRecognition::Spelling);
        ToolCallParseResult result;
        auto fold = [&](std::vector<StreamingToolCallSplitter::Event> events) {
            for (auto &event : events)
                if (event.kind == StreamingToolCallSplitter::Event::Kind::ToolCall)
                    result.tool_calls.push_back(std::move(event.tool_call));
                else
                {
                    if (event.malformed_tool_call)
                        result.malformed_tool_calls.push_back(std::move(*event.malformed_tool_call));
                    result.content += event.content;
                }
        };
        size_t at = 0;
        if (tag_tokens)
            for (const size_t token : *tag_tokens)
            {
                if (token < at || token > text.size() || text.compare(token, kDsml.size(), kDsml) != 0)
                    throw std::invalid_argument("The places of the tag tokens must ascend without overlap and name a tag token in the text");
                fold(splitter.process(std::string_view(text).substr(at, token - at)));
                at = token + kDsml.size();
                fold(splitter.processTagToken(std::string_view(text).substr(token, kDsml.size())));
            }
        fold(splitter.process(std::string_view(text).substr(at)));
        fold(splitter.flush());
        return result;
    }

    // =========================================================================
    // Mistral V15 format parser ([TOOL_CALLS]<name>(?:[CALL_ID]<id>)?[ARGS]<json_obj>)
    // =========================================================================

    std::vector<StreamingToolCallSplitter::Event>
    StreamingToolCallSplitter::drainMistralV15(bool terminal)
    {
        static constexpr std::string_view kOpenMarker = "[TOOL_CALLS]";
        static constexpr std::string_view kArgsMarker = "[ARGS]";
        static constexpr std::string_view kCallIdMarker = "[CALL_ID]";

        auto trimWs = [](std::string_view sv) -> std::string
        {
            const size_t first = sv.find_first_not_of(" \t\r\n");
            if (first == std::string_view::npos)
                return {};
            const size_t last = sv.find_last_not_of(" \t\r\n");
            return std::string(sv.substr(first, last - first + 1));
        };

        std::vector<Event> events;
        while (!buffer_.empty())
        {
            if (phase_ == Phase::Content)
            {
                const size_t marker = buffer_.find(kOpenMarker);
                if (marker == std::string::npos)
                {
                    const size_t held = terminal ? 0u : partialMarkerSuffixLength(buffer_, std::string(kOpenMarker));
                    const size_t safe = buffer_.size() - held;
                    if (safe > 0)
                    {
                        events.push_back(Event::contentEvent(buffer_.substr(0, safe)));
                        buffer_.erase(0, safe);
                    }
                    break;
                }
                if (marker > 0)
                {
                    events.push_back(Event::contentEvent(buffer_.substr(0, marker)));
                    buffer_.erase(0, marker);
                }
                phase_ = Phase::ToolBlock;
                continue;
            }

            // Phase::ToolBlock — buffer_ starts with "[TOOL_CALLS]".
            const size_t header_start = kOpenMarker.size();
            const size_t args_pos = buffer_.find(kArgsMarker, header_start);
            const size_t next_open = buffer_.find(kOpenMarker, header_start);
            if (next_open != std::string::npos && (args_pos == std::string::npos || next_open < args_pos))
            {
                // Malformed block without [ARGS] before a subsequent [TOOL_CALLS]; fail closed.
                std::string raw = buffer_.substr(0, next_open);
                events.push_back(Event::malformedToolCallEvent(
                    raw, MalformedToolCallDiagnostic{raw, "", "missing '[ARGS]' marker in [TOOL_CALLS] block"}));
                buffer_.erase(0, next_open);
                continue;
            }
            if (args_pos == std::string::npos)
            {
                if (terminal)
                {
                    std::string raw = std::move(buffer_);
                    buffer_.clear();
                    events.push_back(Event::malformedToolCallEvent(
                        raw, MalformedToolCallDiagnostic{raw, "", "incomplete [TOOL_CALLS] block (missing '[ARGS]')"}));
                    phase_ = Phase::Content;
                }
                break;
            }

            const size_t after_args = args_pos + kArgsMarker.size();
            const size_t json_start = buffer_.find_first_not_of(" \t\r\n", after_args);
            if (json_start == std::string::npos)
            {
                if (terminal)
                {
                    std::string raw = std::move(buffer_);
                    buffer_.clear();
                    events.push_back(Event::malformedToolCallEvent(
                        raw, MalformedToolCallDiagnostic{raw, "", "incomplete [TOOL_CALLS] block (missing JSON object after '[ARGS]')"}));
                    phase_ = Phase::Content;
                }
                break;
            }
            if (buffer_[json_start] != '{')
            {
                // Malformed non-object arguments; emit literal up to next opener (or all if terminal).
                const size_t cut = (next_open != std::string::npos) ? next_open : (terminal ? buffer_.size() : std::string::npos);
                if (cut == std::string::npos)
                    break;
                std::string raw = buffer_.substr(0, cut);
                events.push_back(Event::malformedToolCallEvent(
                    raw, MalformedToolCallDiagnostic{raw, "", "arguments after '[ARGS]' must be a JSON object starting with '{'"}));
                buffer_.erase(0, cut);
                phase_ = Phase::Content;
                continue;
            }

            // Scan for the balanced JSON object end respecting strings and backslash escapes.
            int depth = 0;
            bool in_string = false;
            bool escape = false;
            size_t json_end = std::string::npos;
            for (size_t i = json_start; i < buffer_.size(); ++i)
            {
                const char ch = buffer_[i];
                if (in_string)
                {
                    if (escape)
                        escape = false;
                    else if (ch == '\\')
                        escape = true;
                    else if (ch == '"')
                        in_string = false;
                }
                else
                {
                    if (ch == '"')
                        in_string = true;
                    else if (ch == '{')
                        ++depth;
                    else if (ch == '}')
                    {
                        --depth;
                        if (depth == 0)
                        {
                            json_end = i;
                            break;
                        }
                    }
                }
            }

            if (json_end == std::string::npos)
            {
                if (terminal)
                {
                    // Truncated JSON arguments: fail closed as literal content.
                    std::string raw = std::move(buffer_);
                    buffer_.clear();
                    events.push_back(Event::malformedToolCallEvent(
                        raw, MalformedToolCallDiagnostic{raw, "", "unterminated JSON arguments object in [TOOL_CALLS] block"}));
                    phase_ = Phase::Content;
                }
                break;
            }

            const std::string_view header(buffer_.data() + header_start, args_pos - header_start);
            std::string name;
            std::string call_id;
            const size_t cid_pos = header.find(kCallIdMarker);
            if (cid_pos != std::string_view::npos)
            {
                name = trimWs(header.substr(0, cid_pos));
                call_id = trimWs(header.substr(cid_pos + kCallIdMarker.size()));
            }
            else
            {
                name = trimWs(header);
            }

            const std::string raw_json = buffer_.substr(json_start, json_end - json_start + 1);
            const auto parsed = parseJsonExact<nlohmann::ordered_json>(raw_json);
            if (!name.empty() && !parsed.is_discarded() && parsed.is_object())
            {
                ToolCall call;
                call.id_from_model = !call_id.empty();
                call.id = call_id.empty() ? generateToolCallId() : call_id;
                call.name = std::move(name);
                call.arguments = parsed.dump();
                events.push_back(Event::toolCallEvent(std::move(call)));
            }
            else
            {
                // Fail closed: invalid JSON or empty name stays literal content.
                std::string raw = buffer_.substr(0, json_end + 1);
                std::string reason = name.empty()
                    ? "missing function name in [TOOL_CALLS] block"
                    : "invalid JSON arguments object after '[ARGS]' (use lowercase true/false/null and double-quoted strings)";
                events.push_back(Event::malformedToolCallEvent(
                    raw, MalformedToolCallDiagnostic{raw, std::move(name), std::move(reason)}));
            }
            buffer_.erase(0, json_end + 1);
            phase_ = Phase::Content;
        }
        return events;
    }

    /** @brief Batch Mistral V15 parse through the exact streaming state machine. */
    static ToolCallParseResult parseMistralV15(const std::string &text, const json &tools)
    {
        StreamingToolCallSplitter splitter(ToolCallFormat::MISTRAL_V15, tools);
        ToolCallParseResult result;
        auto fold = [&](std::vector<StreamingToolCallSplitter::Event> events) {
            for (auto &event : events)
                if (event.kind == StreamingToolCallSplitter::Event::Kind::ToolCall)
                    result.tool_calls.push_back(std::move(event.tool_call));
                else
                {
                    if (event.malformed_tool_call)
                        result.malformed_tool_calls.push_back(std::move(*event.malformed_tool_call));
                    result.content += event.content;
                }
        };
        fold(splitter.process(text));
        fold(splitter.flush());
        return result;
    }

    // =========================================================================
    // Generic format parser (fallback)
    // =========================================================================
    //
    // Looks for JSON objects that have "name" and "arguments" fields anywhere
    // in the text. This is a best-effort parser for models without a known
    // format. It tries to find JSON objects in code blocks first, then
    // bare JSON objects.

    static ToolCallParseResult parseGeneric(const std::string &text)
    {
        ToolCallParseResult result;

        // Try to find JSON objects with "name" and "arguments" keys
        // Look for ```json ... ``` code blocks first
        const std::string code_start = "```json";
        const std::string code_end = "```";

        size_t pos = text.find(code_start);
        if (pos != std::string::npos)
        {
            size_t json_begin = pos + code_start.size();
            size_t json_end = text.find(code_end, json_begin);
            if (json_end != std::string::npos)
            {
                std::string json_str = text.substr(json_begin, json_end - json_begin);

                // Trim
                size_t first = json_str.find_first_not_of(" \t\n\r");
                size_t last = json_str.find_last_not_of(" \t\n\r");
                if (first != std::string::npos)
                    json_str = json_str.substr(first, last - first + 1);

                try
                {
                    json parsed = parseJsonExact<json>(json_str);
                    if (parsed.is_discarded())
                        throw std::invalid_argument("not exactly representable JSON");

                    // Could be a single object or array of objects
                    auto extract_tc = [&](const json &obj)
                    {
                        if (obj.contains("name"))
                        {
                            ToolCall tc;
                            tc.id = generateToolCallId();
                            tc.name = obj["name"].get<std::string>();
                            if (obj.contains("arguments"))
                            {
                                if (obj["arguments"].is_string())
                                    tc.arguments = obj["arguments"].get<std::string>();
                                else
                                    tc.arguments = obj["arguments"].dump();
                            }
                            result.tool_calls.push_back(std::move(tc));
                        }
                    };

                    if (parsed.is_array())
                    {
                        for (const auto &item : parsed)
                            extract_tc(item);
                    }
                    else if (parsed.is_object())
                    {
                        extract_tc(parsed);
                    }

                    // Content is text before the code block
                    if (pos > 0)
                    {
                        std::string before = text.substr(0, pos);
                        size_t bf = before.find_first_not_of(" \t\n\r");
                        size_t bl = before.find_last_not_of(" \t\n\r");
                        if (bf != std::string::npos)
                            result.content = before.substr(bf, bl - bf + 1);
                    }

                    return result;
                }
                catch (const std::exception &)
                {
                    // Fall through to return as plain content
                }
            }
        }

        // No tool calls found — return as plain content
        result.content = text;
        return result;
    }

    // =========================================================================
    // Public API
    // =========================================================================

    ToolCallParseResult parseToolCalls(const std::string &text, ToolCallFormat format,
                                     const json &tools, const std::optional<std::vector<size_t>> &tag_tokens)
    {
        switch (format)
        {
        case ToolCallFormat::HERMES_2_PRO:
            return parseHermes2Pro(text);

        case ToolCallFormat::QWEN_3_XML:
            return parseQwen3Xml(text, tools);

        case ToolCallFormat::DEEPSEEK_V4_DSML:
        case ToolCallFormat::DEEPSEEK_V41_DSML:
            return parseDsml(text, format, tools, tag_tokens);

        case ToolCallFormat::MISTRAL_V15:
            return parseMistralV15(text, tools);

        case ToolCallFormat::GENERIC:
            return parseGeneric(text);

        case ToolCallFormat::NONE:
        default:
        {
            // No parsing — return everything as content
            ToolCallParseResult result;
            result.content = text;
            return result;
        }
        }
    }

    bool hasToolCallMarkers(const std::string &text, ToolCallFormat format)
    {
        switch (format)
        {
        case ToolCallFormat::HERMES_2_PRO:
        case ToolCallFormat::QWEN_3_XML:
            return text.find("<tool_call>") != std::string::npos &&
                   text.find("</tool_call>") != std::string::npos;

        case ToolCallFormat::GENERIC:
            return text.find("```json") != std::string::npos &&
                   text.find("\"name\"") != std::string::npos;

        case ToolCallFormat::LLAMA_3X:
            return text.find("<|python_tag|>") != std::string::npos;

        case ToolCallFormat::DEEPSEEK_V4_DSML:
        case ToolCallFormat::DEEPSEEK_V41_DSML:
            return text.find(dsmlDialectOf(format)->invoke_prefix) != std::string::npos;

        case ToolCallFormat::MISTRAL_NEMO:
        case ToolCallFormat::MISTRAL_V15:
            return text.find("[TOOL_CALLS]") != std::string::npos;

        default:
            return false;
        }
    }

    StreamingToolCallSplitter::Event
    StreamingToolCallSplitter::Event::contentEvent(std::string text)
    {
        Event event;
        event.kind = Kind::Content;
        event.content = std::move(text);
        return event;
    }

    StreamingToolCallSplitter::Event
    StreamingToolCallSplitter::Event::toolCallEvent(ToolCall call)
    {
        Event event;
        event.kind = Kind::ToolCall;
        event.tool_call = std::move(call);
        return event;
    }

    StreamingToolCallSplitter::Event
    StreamingToolCallSplitter::Event::malformedToolCallEvent(
        std::string raw_block,
        MalformedToolCallDiagnostic diagnostic)
    {
        Event event;
        event.kind = Kind::Content;
        event.content = std::move(raw_block);
        event.malformed_tool_call = std::move(diagnostic);
        return event;
    }

    StreamingToolCallSplitter::StreamingToolCallSplitter(ToolCallFormat format, json tools, ToolTagRecognition recognition)
        : format_(format), tools_(std::move(tools))
    {
        if (recognition == ToolTagRecognition::Token)
        {
            if (format_ != ToolCallFormat::DEEPSEEK_V41_DSML)
                throw std::logic_error("Only the tool tags of DeepSeek-V4.1 are known by their token");
            dsml_tokens_.emplace();
        }
        switch (format_)
        {
        case ToolCallFormat::HERMES_2_PRO:
        case ToolCallFormat::QWEN_3_XML:
            open_marker_ = "<tool_call>";
            close_marker_ = "</tool_call>";
            break;
        case ToolCallFormat::GENERIC:
            open_marker_ = "```json";
            close_marker_ = "```";
            break;
        default:
            // Formats without an installed parser are transparent. The model
            // schema remains the authority; this class never probes another
            // grammar based on generated bytes.
            break;
        }
    }

    std::vector<StreamingToolCallSplitter::Event>
    StreamingToolCallSplitter::process(std::string_view text)
    {
        if (!text.empty())
            buffer_.append(text.data(), text.size());
        return drain(/*terminal=*/false);
    }

    std::vector<StreamingToolCallSplitter::Event>
    StreamingToolCallSplitter::processTagToken(std::string_view text)
    {
        if (!dsml_tokens_ || text != kDsml)
            throw std::logic_error("The tag token '" + std::string(text) + "' needs a splitter that recognizes it");
        dsml_tokens_->push_back(buffer_.size());
        return process(text);
    }

    std::vector<StreamingToolCallSplitter::Event>
    StreamingToolCallSplitter::flush()
    {
        return drain(/*terminal=*/true);
    }

    std::vector<StreamingToolCallSplitter::Event>
    StreamingToolCallSplitter::drain(bool terminal)
    {
        if (dsmlDialectOf(format_))
            return drainDsml(terminal);
        if (format_ == ToolCallFormat::MISTRAL_V15)
            return drainMistralV15(terminal);
        std::vector<Event> events;
        if (open_marker_.empty() || close_marker_.empty())
        {
            if (!buffer_.empty())
            {
                events.push_back(Event::contentEvent(std::move(buffer_)));
                buffer_.clear();
            }
            return events;
        }

        while (!buffer_.empty())
        {
            if (phase_ == Phase::Content)
            {
                const size_t marker = buffer_.find(open_marker_);
                if (marker != std::string::npos)
                {
                    if (marker > 0)
                    {
                        events.push_back(Event::contentEvent(
                            buffer_.substr(0, marker)));
                        buffer_.erase(0, marker);
                    }
                    phase_ = Phase::ToolBlock;
                    continue;
                }

                // Keep only a suffix which could become an opening delimiter
                // after the next tokenizer piece. Every earlier byte is known
                // ordinary content and can reach the client immediately.
                const size_t held = terminal
                    ? 0u
                    : partialMarkerSuffixLength(buffer_, open_marker_);
                const size_t safe = buffer_.size() - held;
                if (safe > 0)
                {
                    events.push_back(Event::contentEvent(
                        buffer_.substr(0, safe)));
                    buffer_.erase(0, safe);
                }
                break;
            }

            const size_t close = format_ == ToolCallFormat::QWEN_3_XML
                ? qwenToolBlockEnd(buffer_, open_marker_.size())
                : buffer_.find(close_marker_, open_marker_.size());
            if (close == std::string::npos)
            {
                if (terminal)
                {
                    // An incomplete block is literal model output. Executing
                    // a prefix would manufacture arguments the model never
                    // completed.
                    std::string raw = std::move(buffer_);
                    buffer_.clear();
                    events.push_back(Event::malformedToolCallEvent(
                        raw,
                        MalformedToolCallDiagnostic{
                            raw, "",
                            "unclosed tool-call block (missing '" + close_marker_ + "')"}));
                    phase_ = Phase::Content;
                }
                break;
            }

            const size_t block_size = close + close_marker_.size();
            const std::string block = buffer_.substr(0, block_size);
            ToolCallParseResult parsed = parseToolCalls(block, format_, tools_);
            if (parsed.hasToolCalls() && parsed.content.empty())
            {
                for (auto &call : parsed.tool_calls)
                    events.push_back(Event::toolCallEvent(std::move(call)));
            }
            else
            {
                // Preserve malformed syntax byte-for-byte. The strict parser
                // may trim human-facing content, but a failed protocol block
                // must remain an exact inert response.
                MalformedToolCallDiagnostic diag;
                if (parsed.hasMalformedToolCalls())
                {
                    diag = std::move(parsed.malformed_tool_calls.front());
                    diag.raw_block = block;
                }
                else
                {
                    diag.raw_block = block;
                    diag.error = "malformed tool-call block";
                }
                events.push_back(Event::malformedToolCallEvent(block, std::move(diag)));
            }
            buffer_.erase(0, block_size);
            phase_ = Phase::Content;
        }
        return events;
    }

    std::vector<std::string> toolSectionReasoningExits(ToolCallFormat format)
    {
        if (format == ToolCallFormat::MISTRAL_V15)
            return {"[TOOL_CALLS]"};
        const auto *dialect = dsmlDialectOf(format);
        return dialect ? dialect->reasoning_exits : std::vector<std::string>{};
    }

    std::string generateToolCallId()
    {
        static thread_local std::mt19937 gen{std::random_device{}()};
        std::uniform_int_distribution<uint64_t> dist;
        uint64_t val = dist(gen);

        std::ostringstream ss;
        ss << "call_" << std::hex << std::setfill('0') << std::setw(12) << val;
        return ss.str();
    }

    std::string generateToolCallStepMarker()
    {
        static thread_local std::mt19937_64 gen{std::random_device{}()};
        std::uniform_int_distribution<uint64_t> dist;
        const uint64_t val = dist(gen);

        std::ostringstream ss;
        ss << std::hex << std::setfill('0') << std::setw(16) << val;
        return ss.str();
    }

    std::string makeStepScopedToolCallId(std::string_view step_marker, size_t ordinal)
    {
        std::string out;
        out.reserve(5 + step_marker.size() + 1 + 20);
        out.append("call_");
        out.append(step_marker);
        out.push_back('_');
        out.append(std::to_string(ordinal));
        return out;
    }

    std::optional<std::string_view> extractToolCallStepMarker(std::string_view call_id)
    {
        // Expected grammar: "call_" + 16 lowercase hex digits + "_" + 1+ ASCII digits.
        if (call_id.size() < 23 || call_id.substr(0, 5) != "call_" || call_id[21] != '_')
            return std::nullopt;
        const std::string_view marker = call_id.substr(5, 16);
        for (char c : marker)
        {
            const bool is_lower_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            if (!is_lower_hex)
                return std::nullopt;
        }
        const std::string_view suffix = call_id.substr(22);
        if (suffix.empty())
            return std::nullopt;
        for (char c : suffix)
        {
            if (c < '0' || c > '9')
                return std::nullopt;
        }
        return marker;
    }

    nlohmann::json toolCallToJson(const ToolCall &tc)
    {
        nlohmann::json call = {
            {"id", tc.id},
            {"type", "function"},
            {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}};
        if (!tc.name_space.empty()) call["namespace"] = tc.name_space;
        return call;
    }

} // namespace llaminar2
