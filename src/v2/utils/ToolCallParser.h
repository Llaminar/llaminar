/**
 * @file ToolCallParser.h
 * @brief Parses tool calls from raw model output text
 *
 * Implements strict, format-specific parsers for extracting structured tool
 * calls from model-generated text. The format is selected by the immutable
 * model schema and is never inferred from response text. Malformed blocks are
 * preserved as ordinary content so the server does not manufacture a call the
 * model did not encode completely.
 *
 * Currently supported:
 *   - HERMES_2_PRO: <tool_call>\n{"name":"...","arguments":{...}}\n</tool_call>
 *     (Hermes 2/3 and compatible community models)
 *   - QWEN_3_XML: <tool_call><function=name><parameter=key>value</parameter>
 *     </function></tool_call> (Qwen 3.5/3.8 hybrid families)
 *   - DEEPSEEK_V4_DSML: <｜DSML｜tool_calls><｜DSML｜invoke name="f"><｜DSML｜parameter
 *     name="k" string="true|false">v</｜DSML｜parameter>... (DeepSeek-V4)
 *   - DEEPSEEK_V41_DSML: the same with a space before every tag name and "<｜DSML｜ calls>"
 *     around the section, read as strictly as the official parser does (DeepSeek-V4.1)
 *   - GENERIC: Fallback that looks for JSON objects with "name" and "arguments"
 */

#pragma once

#include "ToolCallTypes.h"
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <random>
#include <nlohmann/json.hpp>

namespace llaminar2
{

    /**
     * @brief Parse tool calls from model output based on the specified format
     *
     * Scans raw model output text for tool call patterns matching the given
     * format. Returns any non-tool-call text as content and extracts tool calls
     * into structured ToolCall objects.
     *
     * @param text Raw model output text
     * @param format The tool call format to parse for
     * @param tools Admitted OpenAI function definitions. Native Qwen parameters
     *        derive their types from this schema, never their generated spelling.
     * @param tag_tokens For DeepSeek-V4.1, the ascending offsets in @p text where the model wrote the token "｜DSML｜".
     *        Every other spelling of it is then text. Without them every spelling is a tag.
     * @return ToolCallParseResult with content and extracted tool_calls
     * @throws std::invalid_argument When @p tag_tokens do not ascend, overlap or name another text.
     */
    ToolCallParseResult parseToolCalls(const std::string &text, ToolCallFormat format,
                                     const nlohmann::json &tools = nlohmann::json::array(),
                                     const std::optional<std::vector<size_t>> &tag_tokens = std::nullopt);

    /** @brief How StreamingToolCallSplitter tells a tag from text that only looks like one. */
    enum class ToolTagRecognition
    {
        Spelling, ///< Every spelling is a tag.
        Token     ///< A DeepSeek-V4.1 tag holds the token "｜DSML｜", given to processTagToken(). The model quotes tags with ordinary tokens.
    };

    /**
     * @brief Check if text contains potential tool call markers for the given format
     *
     * Lightweight check (no JSON parsing) to quickly determine if tool call
     * parsing is needed. Useful for streaming to know when to start buffering.
     *
     * @param text Text to check
     * @param format The tool call format to check for
     * @return true if the text contains markers suggesting tool calls
     */
    bool hasToolCallMarkers(const std::string &text, ToolCallFormat format);

    /**
     * @brief Incrementally separates ordinary assistant text from tool calls.
     *
     * A complete tool-call delimiter can straddle arbitrary tokenizer pieces.
     * This state machine therefore retains only a possible opening-marker
     * suffix or one active tool block. Ordinary content is released as soon as
     * it cannot become protocol syntax; complete calls are parsed by the same
     * architecture-selected grammar as non-streaming responses.
     *
     * Reasoning text must be split before entering this class. This keeps the
     * OpenAI @c reasoning_content channel independent from callable output and
     * prevents a tool-enabled request from buffering the whole response.
     */
    class StreamingToolCallSplitter
    {
    public:
        /** @brief One ordered piece of the model's public response stream. */
        struct Event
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
            static Event contentEvent(std::string text);

            /** @brief Construct a validated tool-call event. */
            static Event toolCallEvent(ToolCall call);

            /** @brief Construct a fail-closed literal event with a structured error. */
            static Event malformedToolCallEvent(std::string raw_block,
                                                MalformedToolCallDiagnostic diagnostic);
        };

        /**
         * @brief Bind the immutable model-native grammar for this stream.
         * @param format Format selected by the admitted model schema.
         * @param tools Immutable admitted function definitions for this request.
         * @param recognition ToolTagRecognition::Token for DeepSeek-V4.1 only.
         */
        explicit StreamingToolCallSplitter(ToolCallFormat format,
                                           nlohmann::json tools = nlohmann::json::array(),
                                           ToolTagRecognition recognition = ToolTagRecognition::Spelling);

        /**
         * @brief Consume one answer-text fragment.
         * @return Ordered content/call events safe to publish immediately.
         */
        std::vector<Event> process(std::string_view text);

        /** @brief Consume the token "｜DSML｜" with its spelling @p text; only for ToolTagRecognition::Token. */
        std::vector<Event> processTagToken(std::string_view text);

        /**
         * @brief End the stream and expose any incomplete marker as content.
         * @return Final ordered events; an incomplete call is never executable.
         */
        std::vector<Event> flush();

    private:
        enum class Phase
        {
            Content,
            ToolBlock
        };

        /** @brief Drain all currently decidable bytes from @ref buffer_. */
        std::vector<Event> drain(bool terminal);

        /** @brief DSML state machine of DeepSeek-V4 and V4.1 (multiple openers, per-invoke emission). */
        std::vector<Event> drainDsml(bool terminal);

        /** @brief Mistral V15 state machine ([TOOL_CALLS]<name>(?:[CALL_ID]<id>)?[ARGS]<json_obj>). */
        std::vector<Event> drainMistralV15(bool terminal);

        ToolCallFormat format_{ToolCallFormat::NONE};
        nlohmann::json tools_; ///< Request-owned schemas outlive every buffered parameter.
        std::string open_marker_;
        std::string close_marker_;
        Phase phase_{Phase::Content};
        std::string buffer_;
        std::optional<std::vector<size_t>> dsml_tokens_; ///< DSML: places of the tag tokens in @ref buffer_, when tags are known by token.
        size_t dsml_scan_ = 0;      ///< DSML: first unscanned byte of the buffered tool section.
        bool dsml_emitted_ = false; ///< DSML: whether this section already produced a call.
        std::string dsml_rejected_; ///< DSML: literal text of non-executable invokes, published at flush.
        std::vector<MalformedToolCallDiagnostic> dsml_rejected_diags_;
                                    ///< DSML: structured errors for rejected invokes in current section.
    };

    /**
     * @brief Markers that open a tool section even while the model is still reasoning.
     *
     * DeepSeek-V4 may begin a DSML tool section before closing "</think>";
     * vLLM's parser ends reasoning there (REASONING + TOOL_START). Formats
     * whose calls only follow the reasoning close return an empty list, among
     * them DeepSeek-V4.1, whose official parser requires the close.
     *
     * @param format Format selected by the admitted model schema.
     * @return Exact opener spellings, empty when reasoning never yields to tools.
     */
    std::vector<std::string> toolSectionReasoningExits(ToolCallFormat format);

    /**
     * @brief Generate a unique tool call ID (e.g., "call_abc123def456")
     */
    std::string generateToolCallId();

    /**
     * @brief Generate a 16-hex-digit per-response step marker for step-scoped tool-call IDs.
     *
     * Every server-synthesized tool call emitted in one assistant response shares
     * this marker (`call_<16-hex>_<ordinal>`), allowing request normalization to
     * faithfully restore multi-step `(assistant, tool...)` order when a client
     * merges all tool calls of a user turn into one assistant message.
     */
    std::string generateToolCallStepMarker();

    /**
     * @brief Format one step-scoped server-synthesized tool-call ID (`call_<step>_<ordinal>`).
     */
    std::string makeStepScopedToolCallId(std::string_view step_marker, size_t ordinal);

    /**
     * @brief Extract the 16-hex step marker from a step-scoped tool-call ID, if valid.
     * @return 16-character lowercase hex step marker, or std::nullopt for foreign/other IDs.
     */
    std::optional<std::string_view> extractToolCallStepMarker(std::string_view call_id);

    /**
     * @brief Serialize a ToolCall to OpenAI-format JSON
     */
    nlohmann::json toolCallToJson(const ToolCall &tc);

} // namespace llaminar2
