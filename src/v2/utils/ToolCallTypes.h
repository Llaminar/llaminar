/**
 * @file ToolCallTypes.h
 * @brief Types for OpenAI-compatible tool/function calling support
 *
 * Defines data structures for tool definitions, tool calls in messages,
 * and tool-call protocol selection per model family.  The protocol enum is
 * deliberately architecture-owned: the HTTP layer must never guess a parser
 * from whatever delimiters happened to appear in one generated response.
 */

#pragma once

#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{

    /**
     * @brief Tool call format used by a model for emitting tool invocations
     *
     * Different model families emit tool calls in different text formats.
     * The format determines how we parse raw model output into structured
     * tool_calls objects in the OpenAI response.
     *
     * Each model's schema factory specifies the grammar emitted by its chat
     * template.  Similar outer delimiters do not imply compatible payloads:
     * Hermes carries JSON while current Qwen hybrid models carry nested
     * function/parameter tags.
     */
    enum class ToolCallFormat
    {
        NONE,          ///< Model does not support tool calling
        HERMES_2_PRO,  ///< <tool_call>\n{"name":"...","arguments":{...}}\n</tool_call>
        QWEN_3_XML,    ///< <tool_call><function=name><parameter=key>value...</parameter></function></tool_call>
        LLAMA_3X,      ///< <|python_tag|>{"name":"...","parameters":{...}}
        FUNCTIONARY,   ///< Functionary v3.x format
        MISTRAL_NEMO,  ///< [TOOL_CALLS] format
        MISTRAL_V15,   ///< Mistral V15: [TOOL_CALLS]<name>[ARGS]<json_obj> (NemoChonk)
        DEEPSEEK_R1,   ///< DeepSeek R1 format (with reasoning extraction)
        DEEPSEEK_V4_DSML, ///< DeepSeek-V4: \n\n<｜DSML｜tool_calls><｜DSML｜invoke name="f"><｜DSML｜parameter name="k" string="true|false">v</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>
        DEEPSEEK_V41_DSML, ///< DeepSeek-V4.1: \n\n<｜DSML｜ calls><｜DSML｜ invoke name="f"><｜DSML｜ parameter name="k" string="true|false">v</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>
        GENERIC,       ///< Generic fallback (wraps tool calls in JSON code blocks)
    };

    /**
     * @brief Convert ToolCallFormat to human-readable string
     */
    inline const char *toolCallFormatName(ToolCallFormat fmt)
    {
        switch (fmt)
        {
        case ToolCallFormat::NONE:
            return "None";
        case ToolCallFormat::HERMES_2_PRO:
            return "Hermes 2 Pro";
        case ToolCallFormat::QWEN_3_XML:
            return "Qwen 3 XML";
        case ToolCallFormat::LLAMA_3X:
            return "Llama 3.x";
        case ToolCallFormat::FUNCTIONARY:
            return "Functionary";
        case ToolCallFormat::MISTRAL_NEMO:
            return "Mistral Nemo";
        case ToolCallFormat::MISTRAL_V15:
            return "Mistral V15";
        case ToolCallFormat::DEEPSEEK_R1:
            return "DeepSeek R1";
        case ToolCallFormat::DEEPSEEK_V4_DSML:
            return "DeepSeek V4 DSML";
        case ToolCallFormat::DEEPSEEK_V41_DSML:
            return "DeepSeek V4.1 DSML";
        case ToolCallFormat::GENERIC:
            return "Generic";
        default:
            return "Unknown";
        }
    }

    // =========================================================================
    // Tool definitions (request-side: what tools are available)
    // =========================================================================

    /**
     * @brief A single tool call emitted by the model
     *
     * Corresponds to OpenAI's tool_calls[].function object.
     */
    struct ToolCall
    {
        std::string id;                   ///< Unique tool call ID (e.g., "call_abc123")
        std::string name;                 ///< Function name
        std::string name_space;           ///< Tool namespace (DeepSeek-V4.1 only), empty without one
        std::string arguments = "{}";     ///< JSON string of function arguments
        bool id_from_model = false;       ///< True when the model itself emitted the call ID (e.g., Mistral V15 [CALL_ID]).
    };

    /**
     * @brief Structured diagnostic for one rejected/malformed model-native tool-call block.
     *
     * Produced when the model opened a recognized tool-call block for the
     * architecture's format, but syntax or schema validation prevented turning
     * it into an executable ToolCall. Carried alongside the fail-closed literal
     * content so the HTTP handler can feed an exact error message back to the
     * model for bounded self-repair without guessing or fabricating arguments.
     */
    struct MalformedToolCallDiagnostic
    {
        std::string raw_block; ///< Exact rejected tool-call text preserved verbatim
        std::string tool_name; ///< Parsed tool/function name if known, else empty
        std::string error;     ///< Actionable parser/schema error description
    };

    /** @brief One ordered piece of the model's public response stream. */
    struct ToolCallStreamEvent
    {
        enum class Kind
        {
            Content, ///< Safe ordinary assistant text.
            ToolCall ///< One complete, validated invocation.
        };

        Kind kind{Kind::Content};
        std::string content;
        ToolCall tool_call;
        /// Populated when a Content event carries a rejected tool-call block
        /// verbatim (fail-closed literal text + exact parser/schema error).
        std::optional<MalformedToolCallDiagnostic> malformed_tool_call;

        /** @brief Construct an ordinary-content event. */
        static ToolCallStreamEvent contentEvent(std::string text);

        /** @brief Construct a validated tool-call event. */
        static ToolCallStreamEvent toolCallEvent(ToolCall call);

        /** @brief Construct a fail-closed literal event with a structured error. */
        static ToolCallStreamEvent malformedToolCallEvent(std::string raw_block,
                                                          MalformedToolCallDiagnostic diagnostic);
    };

    /**
     * @brief Result of parsing model output for tool calls
     */
    struct ToolCallParseResult
    {
        std::string content;              ///< Non-tool-call text content (may be empty)
        std::vector<ToolCall> tool_calls; ///< Extracted tool calls (may be empty)
        std::vector<MalformedToolCallDiagnostic> malformed_tool_calls;
                                          ///< Structured diagnostics for rejected tool blocks

        /// Whether any tool calls were found
        bool hasToolCalls() const { return !tool_calls.empty(); }

        /// Whether any recognized tool-call block failed validation
        bool hasMalformedToolCalls() const { return !malformed_tool_calls.empty(); }
    };

} // namespace llaminar2
