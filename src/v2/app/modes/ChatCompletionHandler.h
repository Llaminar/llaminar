/**
 * @file ChatCompletionHandler.h
 * @brief Testable request handler for /v1/chat/completions
 *
 * Encapsulates: JSON parsing → sampling params → prefill → decode → response.
 * All dependencies are injected via interfaces (IOrchestrationRunner, ITokenizer).
 *
 * Supports both non-streaming and SSE streaming responses with
 * reasoning_content extraction for thinking models.
 * Non-streaming callers may request exact prompt/completion token IDs. These
 * are observations of ordinary committed runner output, not model snapshots
 * or a separate inference path, and remain independent of text framing.
 * The lightweight stats view accumulates immutable terminal observations and
 * never asks the runner to probe live GPU/cache state.
 * Optional runtime JSON also projects the placement owner's completed,
 * model-lifetime movement ledger without polling or joining maintenance.
 */

#pragma once

#include "app/modes/RequestGenerationLane.h"
#include "multimodal/PromptImageEncoder.h"
#include "app/modes/HttpRuntimeStats.h"
#include "execution/prefix_cache/RetentionOwner.h"
#include "utils/Sampler.h"
#include "utils/ChatTemplate.h"
#include "utils/ToolCallTypes.h"
#include <string>
#include <vector>
#include <optional>
#include <functional>
#include <nlohmann/json.hpp>

namespace llaminar2
{

    class IOrchestrationRunner;
    class ITokenizer;

    /**
     * @brief Parsed and validated chat completion request
     *
     * Extracted from the JSON body before any inference begins.
     * Separating parsing from execution enables independent testing.
     */
    /// Per-field overrides: true if the client explicitly specified this field in the request body.
    /// Used to merge with model-recommended defaults (only unspecified fields get the model defaults).
    struct SamplingOverrides
    {
        bool temperature{false};
        bool top_p{false};
        bool top_k{false};
        bool presence_penalty{false};
        bool frequency_penalty{false};
        bool repetition_penalty{false};
        bool seed{false};
        bool dry_multiplier{false};
        bool dry_base{false};
        bool dry_allowed_length{false};
        bool dry_penalty_last_n{false};
        bool dry_sequence_breakers{false};
    };

    /** @brief Optional response representation; never changes sampling or execution. */
    enum class CompletionTokenOutput
    {
        TextOnly,       ///< Standard HTTP response with no token-vector storage.
        TextAndIds,     ///< Non-streaming terminal response includes exact token IDs.
    };

    /** @brief How the fields of a request are read; the chat format of the served model decides. */
    enum class RequestDialect
    {
        Common,      ///< The fields that every model knows. Others are ignored, and a tool is chosen by its name alone.
        DeepSeekV41, ///< Also numbers as effort, namespaces in tool_choice, max_completion_tokens and parallel_tool_calls. Fields that would
                     ///< change the answer and are not implemented (stop, response_format) are refused.
    };

    /** @brief Optional completed-request observations; never a live-state probe. */
    enum class CompletionRuntimeOutput
    {
        Omit,    ///< Standard response; no runtime-summary JSON.
        Include, ///< Non-streaming response includes terminal summary and passive lifetime movement evidence.
    };

    /** @brief Terminal SSE token-accounting policy, independent of inference. */
    enum class StreamingUsageOutput
    {
        Omit,    ///< Standard SSE chunks with no usage observation.
        Include, ///< Null usage on deltas, then one usage-only chunk before DONE.
    };

    /** @brief Validated OpenAI tool-selection policy for one request. */
    enum class ToolChoiceMode
    {
        Auto,             ///< Model may answer or call any admitted tool.
        None,             ///< Tools are not exposed and generated markers remain text.
        Required,         ///< Model must call at least one admitted tool.
        SpecificFunction, ///< Model must call the named admitted function.
    };

    /**
     * @brief Typed tool-selection policy; invalid JSON never reaches inference.
     *
     * Keeping this typed avoids reinterpreting a raw JSON union independently
     * during prompt construction, streaming, and terminal response parsing.
     */
    struct ToolChoicePolicy
    {
        ToolChoiceMode mode{ToolChoiceMode::Auto};
        std::string function_name; ///< Populated only for SpecificFunction; "space::name" for a tool with a namespace.
        std::optional<std::size_t> tool; ///< Place of the chosen tool in the request. Absent: the first one with this name.

        /** @brief Whether generated tool calls are admitted for this request. */
        bool permitsCalls() const { return mode != ToolChoiceMode::None; }

        /** @brief Whether the prompt must require a tool invocation. */
        bool requiresCall() const
        {
            return mode == ToolChoiceMode::Required ||
                   mode == ToolChoiceMode::SpecificFunction;
        }
    };

    /** @brief Validated immutable request policy consumed by the serving handler. */
    struct ChatCompletionRequest
    {
        std::vector<ChatMessage> messages;
        /// -1 means "unspecified": the handler will use (context_window - prompt_tokens)
        /// so the model can generate up to the remaining context.
        int max_tokens{-1};
        SamplingParams sampling;
        SamplingOverrides sampling_set;  ///< Per-field "user specified" flags
        bool stream{false};         ///< If true, use SSE streaming response
        StreamingUsageOutput streaming_usage{StreamingUsageOutput::Omit};
                                   ///< Exact terminal counts requested by streaming clients.
        CompletionTokenOutput token_output{CompletionTokenOutput::TextOnly};
                                   ///< Requested terminal representation, independent of model state.
        CompletionRuntimeOutput runtime_output{CompletionRuntimeOutput::Omit};
                                   ///< Optional immutable outcome, independent of logging/PerfStats.
        std::optional<bool> enable_thinking; ///< Omission selects the loaded model's reasoning default.
        /// Validated OpenAI reasoning_effort ("none", "minimal", "low", "medium",
        /// "high", "xhigh", "max"); "none" disables thinking. Absent: model default.
        /// RequestDialect::DeepSeekV41 also gives "1" to "100".
        std::optional<std::string> reasoning_effort;
        std::string model;          ///< Model identifier from request (optional)

        /// Standard retention field (empty = absent). RetentionClassMap decides
        /// which values exist; any other is an invalid_request_error.
        std::string prompt_cache_retention;
        std::string prompt_cache_key;

        /// Thinking budget: maximum tokens to spend in thinking mode.
        /// -1 = no budget (unlimited thinking), 0 = disable thinking.
        /// When exhausted, a stop-thinking sequence is injected into the stream.
        int thinking_budget_tokens{-1};

        // =================================================================
        // Tool Calling Fields (OpenAI-compatible)
        // =================================================================

        /// Tool definitions available for the model to call.
        /// JSON array of {type: "function", function: {name, description, parameters}}.
        nlohmann::json tools;

        /// The same tools array with the client's key order, for prompt
        /// rendering: templates serialize schemas, and key order is visible text.
        nlohmann::ordered_json tools_ordered;

        /// Validated tool choice control; raw request JSON is not retained.
        ToolChoicePolicy tool_choice;

        /// Allow model to call multiple tools in a single response. Only DeepSeek-V4.1 obeys false: its answer ends with the first call.
        bool parallel_tool_calls{true};

        /// One image_url content part: its message/part slot and data: URL.
        struct ImagePart
        {
            std::size_t message = 0; ///< Index into @c messages.
            std::size_t part = 0;    ///< Index into that message's content_parts.
            std::string url;         ///< data: URL (validated scheme).
        };
        /// Image parts in prompt order; their content_parts slots are empty until setup.
        std::vector<ImagePart> image_parts;
    };

    /**
     * @brief Result of a chat completion request
     */
    struct ChatCompletionResponse
    {
        bool ok{false};
        int http_status{500};
        std::string json_body;
    };

    /// Callback for emitting SSE chunks. Returns false to abort streaming.
    using StreamChunkCallback = std::function<bool(const std::string &sse_line)>;

    /**
     * @brief Tracks thinking state during streaming to split reasoning_content from content
     *
     * During streaming, tokens are emitted one at a time. This class tracks whether
     * we're inside a <think> block and buffers partial end-tag matches to avoid
     * splitting tags across chunks. This is a field-framing authority only:
     * reasoning delimiters never terminate generation, including when the model
     * emits a natural close after a budget-injected close.
     */
    class StreamingThinkSplitter
    {
    public:
        /**
         * @brief Start the reasoning phase with the model's exact closing marker.
         * @param end_tag Closing marker; empty disables reasoning framing.
         * @param reasoning_exits Model-native markers that also end reasoning and
         *        begin answer text verbatim (DeepSeek-V4 may open a DSML tool
         *        section before "</think>"). The marker is not consumed: it is
         *        the first byte of content so the tool parser sees it.
         * @param start_tag Optional opening marker emitted by the model itself
         *        (e.g. Mistral V15 "[THINK]"). When non-empty, reasoning starts
         *        only if the response begins with @p start_tag; otherwise output
         *        goes directly to content without buffering into reasoning.
         */
        explicit StreamingThinkSplitter(const std::string &end_tag,
                                        std::vector<std::string> reasoning_exits = {},
                                        std::string start_tag = {});

        /// Construct a no-op splitter (no thinking support)
        StreamingThinkSplitter();

        /**
         * @brief Start the reasoning phase of a model whose closing marker is known by its token.
         * @details Such a model writes the same spelling as ordinary text when it quotes it, for example from a file. Only
         * closeReasoning() ends the reasoning, and no byte of either field is removed.
         * @param end_tag Spelling of the closing token.
         */
        static StreamingThinkSplitter closedByToken(const std::string &end_tag);

        /// Process a token's text. Returns the field name ("reasoning_content" or "content")
        /// and the text to emit. May return empty text if buffering a partial tag match.
        struct SplitResult
        {
            std::string field; ///< "reasoning_content" or "content"
            std::string text;  ///< Text to emit (may be empty if buffering)
        };
        /** @brief Consume one tokenizer piece, retaining a possible partial marker. */
        SplitResult process(const std::string &token_text);

        /** @brief End the reasoning at the closing token, whose spelling is then no output. Only for closedByToken() while inThinking(). */
        void closeReasoning();

        /// Flush any buffered partial tag match (call at end of generation)
        SplitResult flush();

        /// Whether we're currently in the thinking phase
        bool inThinking() const { return phase_ == Phase::Reasoning; }


    private:
        /** @brief The same reasoning/answer lifecycle governs HTTP and SSE output. */
        enum class Phase
        {
            PreThink,       ///< Waiting to see whether output opens with start_tag_.
            Reasoning,      ///< Before the first complete close marker.
            AwaitingAnswer, ///< Closed reasoning, but no visible answer yet.
            Content,        ///< Answer text has begun (or reasoning is disabled).
        };

        /**
         * @brief Drain answer text without exposing structural closing markers.
         * @param terminal True only when flushing the final buffered fragment.
         * @return Content with complete structural markers removed, never a stop decision.
         */
        SplitResult drainContent(bool terminal);

        std::string start_tag_;
        std::string end_tag_;
        std::vector<std::string> reasoning_exits_; ///< Content-opening markers accepted while reasoning.
        bool closed_by_token_ = false; ///< The spelling of end_tag_ has no meaning.
        Phase phase_{Phase::Reasoning}; ///< Single authority for output transitions.
        std::string buffer_;     ///< Buffer for partial end-tag matches
    };

    /**
     * @brief Testable handler for /v1/chat/completions
     *
     * Depends only on IOrchestrationRunner and ITokenizer interfaces,
     * enabling full mock-based unit testing.
     */
    /** @brief Creates one request's generation lane. */
    using GenerationLaneFactory = std::function<std::unique_ptr<IRequestGenerationLane>()>;

    /**
     * @brief Runs a live-state runner read on the thread that owns the runner.
     *
     * Under continuous batching the driver thread exclusively owns the runner,
     * so diagnostic reads of mutable state (MoE optimization) are serialized
     * through it instead of racing a shared step.
     */
    using RunnerReadSerializer = std::function<void(const std::function<void(IOrchestrationRunner &)> &)>;

    /** @brief Immutable request metadata, snapshotted before concurrent serving. */
    struct ChatRunnerMetadata
    {
        ThinkingMode default_thinking = ThinkingMode::Enabled;
        SamplingParams recommended_thinking;
        SamplingParams recommended_plain;
        std::string stop_thinking_prompt;
        ToolCallFormat tool_call_format = ToolCallFormat::HERMES_2_PRO;
        DeviceId device = DeviceId::cpu();
        MTPRuntimeConfig mtp;
        bool serves_batch = false; ///< Requests run in a serving session on the paged pool.

        static ChatRunnerMetadata snapshot(const IOrchestrationRunner &runner)
        {
            ChatRunnerMetadata metadata;
            metadata.default_thinking = runner.getDefaultThinkingMode();
            metadata.recommended_thinking = runner.getRecommendedSamplingParams(ThinkingMode::Enabled);
            metadata.recommended_plain = runner.getRecommendedSamplingParams(ThinkingMode::Disabled);
            metadata.stop_thinking_prompt = runner.getStopThinkingPrompt();
            metadata.tool_call_format = runner.getToolCallFormat();
            metadata.device = runner.primaryDeviceId();
            metadata.mtp = runner.executionPlan().runtime.mtp;
            metadata.serves_batch = runner.servingBatchUnsupportedReason().empty();
            return metadata;
        }
    };

    class ChatCompletionHandler
    {
    public:
        /**
         * @brief Maximum committed tokens between streaming publications.
         *
         * This spans the widest supported MTP transaction (depth 15 plus its
         * target row), so streaming never clips useful speculative work. Each
         * window executes the same complete retained production graph and
         * preserves its device-owned continuation for the following window.
         */
        static constexpr int kStreamingPublicationWindowTokens = 16;

        /**
         * @brief Maximum bounded server-side self-repair retries when a model
         *        emits a malformed tool-call block that fails parser/schema validation.
         *
         * On each retry, the server feeds the exact parser diagnostic back to the
         * model as a corrective turn (hitting the prefix cache) instead of leaking
         * broken protocol markup to the client. Exhausting retries fails closed
         * and returns the raw assistant content verbatim.
         */
        static constexpr int kMaxMalformedToolCallRetries = 2;

        ChatCompletionHandler(IOrchestrationRunner &runner, ITokenizer &tokenizer,
                              const std::string &model_name = "",
                              std::shared_ptr<const multimodal::IPromptImageEncoder> image_encoder = nullptr);

        /**
         * @brief Read completed lifetime counters without touching inference state.
         * @return A bounded, coherent host snapshot safe during active generation.
         */
        [[nodiscard]] nlohmann::json runtimeStats() const { return runtime_stats_.snapshot(); }

        /** @brief Reset passive counters without visiting the runner or changing an active request. */
        uint64_t resetRuntimeStats() { return runtime_stats_.reset(); }

        /** @brief Observe an actual completed HTTP response independently of inference state. */
        void recordHttpResponse(int status) { runtime_stats_.recordHttpResponse(status); }

        /**
         * @brief Render every image part of @p request as @p placeholder text.
         * @return A copy whose image content parts hold the placeholder.
         */
        static ChatCompletionRequest withImagePlaceholders(const ChatCompletionRequest &request,
                                                           const std::string &placeholder);

        /// Parse a JSON string into a validated ChatCompletionRequest.
        /// On failure, returns an error ChatCompletionResponse.
        /// @param dialect How the served model reads the request, see requestDialect().
        static std::optional<ChatCompletionRequest> parseRequest(
            const std::string &json_body,
            ChatCompletionResponse &error_out,
            RequestDialect dialect = RequestDialect::Common);

        /** @return How the chat format of the loaded model reads a request. */
        RequestDialect requestDialect() const;

        /// Execute inference for a validated request (non-streaming).
        ChatCompletionResponse handleRequest(const ChatCompletionRequest &request,
                                             HttpRequestArrival arrival = {});

        /// Execute inference with SSE streaming. Calls chunk_cb for each SSE line.
        /// Returns a ChatCompletionResponse with ok=true on success (json_body is empty
        /// since data was streamed). On pre-inference errors, returns error response.
        ChatCompletionResponse handleStreamingRequest(
            const ChatCompletionRequest &request,
            const StreamChunkCallback &chunk_cb,
            HttpRequestArrival arrival = {});

        /**
         * @brief Publish one complete HTTP SSE response, including early errors.
         * @param request Admitted chat request.
         * @param chunk_cb Transport writer; false retires a disconnected client.
         * @return Handler outcome, with exactly one terminal sentinel published
         *         while the client remains connected.
         *
         * Tracks publication across handler failures so a transport cannot
         * append another error after the handler has already closed its stream.
         */
        ChatCompletionResponse publishStreamingRequest(
            const ChatCompletionRequest &request,
            const StreamChunkCallback &chunk_cb,
            HttpRequestArrival arrival = {});

        /// Convenience: parse + execute in one call (routes to streaming if stream=true).
        ChatCompletionResponse handleRawRequest(const std::string &json_body,
                                                const StreamChunkCallback &stream_cb = nullptr);

        /**
         * @brief Connect the handler to the serving session, before the first request.
         * @param factory Makes the lane of one request into the session.
         * @param serializer Runs a function on the thread that owns the runner: reads of live runner
         *        state, and image encoding, which computes with the same worker team.
         */
        void setGenerationLaneFactory(GenerationLaneFactory factory, RunnerReadSerializer serializer)
        {
            // Snapshot before any concurrent request runs: handler threads then
            // never read the runner while the serving thread mutates it.
            metadata_ = ChatRunnerMetadata::snapshot(runner_);
            lane_factory_ = std::move(factory);
            runner_reads_ = std::move(serializer);
        }

        /// Generate a unique chat completion ID (e.g., "chatcmpl-a1b2c3d4e5f6")
        static std::string generateRequestId();

    private:
        HttpRuntimeStats runtime_stats_; ///< Passive terminal observations; never a GPU state mirror.
        /**
         * @brief Resolve one request's reasoning mode from its override and model default.
         * @param request Parsed immutable request, before inference state changes.
         * @return The same reasoning choice used for sampling, rendering and output splitting.
         */
        bool thinkingEnabled(const ChatCompletionRequest &request) const;

        /// Common setup: clear cache, merge sampling params, encode, prefill.
        /// @param observation Optional HTTP stats observer; non-null on initial
        ///        attempt and null on bounded self-repair retries so prefill
        ///        timing is recorded exactly once per request.
        /// Returns prompt_tokens on success, or sets error response and returns -1.
        int setupInference(IRequestGenerationLane &lane,
                           const ChatCompletionRequest &request,
                           ChatCompletionResponse &error_out,
                           std::vector<int32_t> &input_ids,
                           HttpRuntimeStats::Request *observation);

        ChatCompletionResponse handleUnhandledRequestException(
            const char *phase,
            const std::string &detail);

        IOrchestrationRunner &runner_;
        ITokenizer &tokenizer_;
        std::string model_name_;
        GenerationLaneFactory lane_factory_;
        RunnerReadSerializer runner_reads_;
        ChatRunnerMetadata metadata_;

        /// Request image pipeline (--mmproj); null rejects image parts with 400.
        std::shared_ptr<const multimodal::IPromptImageEncoder> image_encoder_;
    };

} // namespace llaminar2
