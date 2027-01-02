/**
 * @file ChatCompletionHandler.cpp
 * @brief Production HTTP/SSE inference and shared incremental output parsing.
 *
 * Both response modes consume the same typed reasoning/answer lifecycle.
 * Budget-injected and model-generated close markers have identical framing
 * semantics. Field framing never owns generation termination: only runner/EOS,
 * request token limits, cancellation, and failure can end a response.
 * Parsing retains only a possible marker suffix, avoiding repeated scans of
 * the complete generated transcript during long requests.
 * Opt-in terminal token IDs retain already published runner output, including
 * stop tokens and forced thinking continuations. They never probe live state,
 * re-tokenize generated text, change decode batching, or enable snapshots.
 * Live token traces include terminal IDs and distinguish tokenizer stop tokens
 * from runner completion before those tokens are removed from client text.
 * Opt-in runtime summaries project the runner's already completed outcome;
 * JSON, logs and lifetime counters share one snapshot, without querying GPUs
 * or optional PerfStats. Early failure retires a host observation scope without
 * inventing a terminal summary or invoking diagnostic cache probes.
 * Only opt-in JSON also exports one passive model-lifetime movement ledger;
 * ordinary logs do not copy the growing journal or advance maintenance.
 * Requested SSE usage publishes exact prompt and committed-token counts once,
 * after the terminal choice and before DONE, so clients can budget/compact their
 * next request without re-tokenizing content or probing mutable execution state.
 */

#include "multimodal/ImageIO.h"
#include "app/modes/ChatCompletionHandler.h"
#include "app/modes/StreamingDeltaFragments.h"
#include "app/modes/MoEMovementLedgerJson.h"
#include "app/modes/PrefixMovementJson.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "execution/mtp/MTPRequestSamplingPolicy.h"
#include "utils/Tokenizer.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/PythonJson.h"
#include "utils/ToolCallParser.h"
#include "utils/DeepSeekV41ChatEncoding.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <iomanip>
#include <string_view>

using json = nlohmann::json;

namespace llaminar2
{
    namespace
    {
        /** @brief Admission and both transport loops must agree on the last
         * output token. Terminal prompt logits can yield one token even
         * when no more context remains for feeding a generated token. */
        int outputBudget(int requested, int context, int prompt)
        {
            const int remaining = context > 0 ? std::max(1, context - prompt) : 0;
            if (requested <= 0) return std::max(1, remaining);
            return remaining > 0 ? std::min(requested, remaining) : requested;
        }

        /**
         * @brief Retain only an incomplete UTF-8 suffix between tokenizer pieces.
         *
         * Byte-level BPE may divide a single emoji between several tokens. JSON
         * replacement applies only to genuinely malformed terminal text; a
         * valid incomplete code point must first join its following bytes.
         */
        class StreamingUtf8Text
        {
        public:
            /**
             * @brief Append decoded bytes and return their complete-code-point prefix.
             * @param bytes Next tokenizer piece, which may end inside a code point.
             * @return Publishable bytes; at most three valid suffix bytes remain.
             */
            std::string process(std::string_view bytes)
            {
                pending_.append(bytes);
                size_t offset = 0;
                while (offset < pending_.size())
                {
                    const auto lead = static_cast<unsigned char>(pending_[offset]);
                    const size_t width = lead < 0x80 ? 1
                        : lead >= 0xC2 && lead <= 0xDF ? 2
                        : lead >= 0xE0 && lead <= 0xEF ? 3
                        : lead >= 0xF0 && lead <= 0xF4 ? 4 : 0;
                    if (width <= 1)
                    {
                        ++offset;
                        continue;
                    }
                    const size_t available = std::min(width, pending_.size() - offset);
                    bool valid_prefix = true;
                    for (size_t byte = 1; byte < available; ++byte)
                    {
                        const auto value = static_cast<unsigned char>(pending_[offset + byte]);
                        valid_prefix = valid_prefix && (value & 0xC0) == 0x80;
                        if (byte == 1)
                            valid_prefix = valid_prefix &&
                                !(lead == 0xE0 && value < 0xA0) &&
                                !(lead == 0xED && value > 0x9F) &&
                                !(lead == 0xF0 && value < 0x90) &&
                                !(lead == 0xF4 && value > 0x8F);
                    }
                    if (!valid_prefix)
                    {
                        ++offset;
                        continue;
                    }
                    if (available < width)
                        break;
                    offset += width;
                }
                std::string ready = pending_.substr(0, offset);
                pending_.erase(0, offset);
                return ready;
            }

            /** @return Terminal incomplete bytes, serialized with the HTTP replacement policy. */
            std::string finish()
            {
                std::string remaining;
                remaining.swap(pending_);
                return remaining;
            }

        private:
            std::string pending_; ///< Sole owner of not-yet-publishable text bytes.
        };

        std::string dumpJsonForHttp(const json &value)
        {
            // Model/tokenizer output can occasionally contain arbitrary byte
            // fragments (for example an isolated byte-level BPE continuation
            // byte). nlohmann::json's default dump() mode is strict UTF-8 and
            // throws in that case, turning an otherwise successful generation
            // into a 500. HTTP JSON responses must be valid UTF-8, so replace
            // malformed byte sequences with U+FFFD at the serialization
            // boundary instead of rejecting the whole response.
            return value.dump(/*indent=*/-1, /*indent_char=*/' ', /*ensure_ascii=*/false,
                              json::error_handler_t::replace);
        }

        const char *boolString(bool value)
        {
            return value ? "true" : "false";
        }

        bool traceGeneratedTokensEnabled()
        {
            return debugEnv().runtime_debug.trace_generated_tokens;
        }

        /**
         * @brief Return the longest suffix of @p text that could be the prefix
         *        of @p marker.
         */
        size_t partialMarkerSuffixLength(
            const std::string &text,
            const std::string &marker)
        {
            size_t match_len = 0;
            for (size_t len = 1; len < marker.size() && len <= text.size(); ++len)
            {
                if (text.substr(text.size() - len) == marker.substr(0, len))
                    match_len = len;
            }
            return match_len;
        }

        std::string previewTokenText(std::string text)
        {
            for (char &ch : text)
            {
                if (ch == '\n')
                    ch = ' ';
                else if (ch == '\r' || ch == '\t')
                    ch = ' ';
            }
            constexpr size_t kMaxPreviewChars = 96;
            if (text.size() > kMaxPreviewChars)
                text = text.substr(0, kMaxPreviewChars - 3) + "...";
            return text;
        }

        /** @brief Why an already published output token is consumed or withheld. */
        enum class GeneratedTokenDisposition
        {
            Text,
            StopToken,
            RunnerComplete
        };

        /**
         * @brief Trace an already surfaced token without observing device state.
         * @param path Streaming or complete-response observation boundary.
         * @param completion_index Zero-based committed output position, including EOS.
         * @param token Authoritative generated or forced token ID.
         * @param text CPU tokenizer preview; never re-tokenized for identity.
         * @param forced Whether request policy forced this committed token.
         * @param disposition Text publication or the authority terminating generation.
         */
        void traceGeneratedToken(const char *path,
                                 int completion_index,
                                 int32_t token,
                                 const std::string &text,
                                 bool forced,
                                 GeneratedTokenDisposition disposition)
        {
            if (!traceGeneratedTokensEnabled())
                return;
            const char *disposition_name = disposition == GeneratedTokenDisposition::Text
                ? "text" : disposition == GeneratedTokenDisposition::StopToken
                    ? "stop_token" : "runner_complete";
            LOG_INFO("[ChatCompletion/token] path="
                     << path
                     << " index=" << completion_index
                     << " token=" << token
                     << " forced=" << boolString(forced)
                     << " disposition=" << disposition_name
                     << " text=\"" << previewTokenText(text) << "\"");
        }

        using SteadyClock = std::chrono::steady_clock;

        double elapsedMs(SteadyClock::time_point start)
        {
            return std::chrono::duration<double, std::milli>(
                       SteadyClock::now() - start)
                .count();
        }

        std::string tokenIdPreview(const std::vector<int32_t> &tokens)
        {
            std::ostringstream oss;
            const size_t preview_count = std::min<size_t>(tokens.size(), 48);
            for (size_t i = 0; i < preview_count; ++i)
            {
                if (i)
                    oss << ',';
                oss << tokens[i];
            }
            if (tokens.size() > preview_count)
                oss << ",...";
            return oss.str();
        }

        /**
         * @brief Log completed observations without reading live inference state.
         * @param summary Request authority's validated terminal observations.
         * @param mode HTTP response mode used only as a diagnostic label.
         *
         * The deep prefix probe may synchronize whole devices. It must never
         * be used for routine logging, even at INFO; filtering after probing
         * still performs that work when the message itself is suppressed.
         */
        void logRuntimeStateSummary(const RequestRuntimeSummary &summary, const char *mode)
        {
            if (!Logger::getInstance().shouldLog(LogLevel::INFO))
                return;
            const auto &prefix = summary.prefix_request;
            if (prefix.enabled || prefix.bypassed)
            {
                LOG_INFO("[ChatCompletion] Prefix cache summary (" << mode << "): "
                         << "enabled=" << boolString(prefix.enabled)
                         << " hit=" << boolString(prefix.hit)
                         << " partial_hit=" << boolString(prefix.partial_hit)
                         << " requested_tokens=" << prefix.requested_tokens
                         << " matched_tokens=" << prefix.matched_tokens
                         << " matched_blocks=" << prefix.matched_blocks
                         << " tier=" << prefix.storage_tier
                         << " bypassed=" << boolString(prefix.bypassed)
                         << " bypass_reason=" << prefix.bypass_reason);
            }
            const auto &mtp = summary.mtp_request;
            if (mtp.enabled || mtp.bypassed || mtp.draft_steps != 0u)
            {
                LOG_INFO("[ChatCompletion] MTP summary (" << mode << "): "
                         << "enabled=" << boolString(mtp.enabled)
                         << " draft_steps=" << mtp.draft_steps
                         << " accepted_tokens=" << mtp.accepted_tokens
                         << " rejected_tokens=" << mtp.rejected_tokens
                         << " rollbacks=" << mtp.rollbacks
                         << " acceptance=" << std::fixed << std::setprecision(2)
                         << (mtp.acceptance_rate * 100.0) << "%"
                         << " verifier_runs=" << summary.mtp_verifier_runs
                         << " verifier_tokens=" << summary.mtp_verifier_token_count
                         << " verify_mode=" << mtp.verify_mode
                         << " depth_policy=" << mtp.depth_policy_mode
                         << " depth=" << mtp.current_depth
                         << " [" << mtp.min_depth << "," << mtp.max_depth << "]"
                         << " depth_updates=" << mtp.depth_policy_updates
                         << " last_depth_reason=" << mtp.last_depth_policy_reason
                         << " stochastic_accept_tests=" << mtp.stochastic_accept_tests
                         << " stochastic_acceptance=" << (mtp.stochastic_acceptance_rate * 100.0) << "%"
                         << " stochastic_residual_samples=" << mtp.stochastic_residual_samples
                         << " stochastic_terminal_samples=" << mtp.stochastic_terminal_samples
                         << " bypassed=" << boolString(mtp.bypassed)
                         << " bypass_reason=" << mtp.bypass_reason);
            }
        }

        /**
         * @brief Serialize one immutable terminal observation without recomputing facts.
         * @param summary Runner-owned outcome sampled after the request completed.
         * @return Versioned, optional HTTP extension; no cache contents or live state.
         *
         * Prefix admission epochs explain legitimate movement invalidation. They
         * come from the prefix authority, not inferred from profiling counters.
         */
        json runtimeSummaryJson(const RequestRuntimeSummary &summary)
        {
            const auto &prefix = summary.prefix_request;
            const auto &mtp = summary.mtp_request;
            json result = {{"schema", 1}, {"prefix_cache", {
                {"enabled", prefix.enabled}, {"bypassed", prefix.bypassed},
                {"bypass_reason", prefix.bypass_reason}, {"hit", prefix.hit},
                {"partial_hit", prefix.partial_hit}, {"requested_tokens", prefix.requested_tokens},
                {"matched_tokens", prefix.matched_tokens}, {"matched_blocks", prefix.matched_blocks},
                {"terminal_logits_restored", prefix.terminal_logits_restored},
                {"terminal_hidden_restored", prefix.terminal_hidden_restored},
                {"mtp_state_restored", prefix.mtp_state_restored},
                {"hybrid_state_restored", prefix.hybrid_state_restored},
                {"storage_tier", prefix.storage_tier},
                {"admission_epoch_earliest", prefix.admission_placement_epochs.earliest()},
                {"admission_epoch_latest", prefix.admission_placement_epochs.latest()},
                {"completion_movement_epoch", prefix.completion_movement_epoch}}},
                {"mtp", {{"enabled", mtp.enabled}, {"bypassed", mtp.bypassed},
                {"bypass_reason", mtp.bypass_reason}, {"verify_mode", mtp.verify_mode},
                {"stochastic_verify", mtp.stochastic_verify},
                {"adaptive_depth_enabled", mtp.adaptive_depth_enabled},
                {"method", mtp.method}, {"source", mtp.source},
                {"depth_policy_mode", mtp.depth_policy_mode}, {"current_depth", mtp.current_depth},
                {"min_depth", mtp.min_depth}, {"max_depth", mtp.max_depth},
                {"depth_policy_updates", mtp.depth_policy_updates},
                {"last_depth_policy_reason", mtp.last_depth_policy_reason},
                {"draft_steps", mtp.draft_steps}, {"accepted_tokens", mtp.accepted_tokens},
                {"rejected_tokens", mtp.rejected_tokens}, {"rollbacks", mtp.rollbacks},
                {"acceptance_rate", mtp.acceptance_rate},
                {"verifier_runs", summary.mtp_verifier_runs},
                {"verifier_token_count", summary.mtp_verifier_token_count},
                {"stochastic_accept_tests", mtp.stochastic_accept_tests},
                {"stochastic_accepts", mtp.stochastic_accepts},
                {"stochastic_residual_samples", mtp.stochastic_residual_samples},
                {"stochastic_terminal_samples", mtp.stochastic_terminal_samples},
                {"stochastic_acceptance_rate", mtp.stochastic_acceptance_rate}}}};
            if (!prefix.movement_stages.empty())
            {
                result["schema"] = 2;
                auto &cache = result["prefix_cache"];
                cache["admission_epoch_earliest"] = nullptr;
                cache["admission_epoch_latest"] = nullptr;
                cache["completion_movement_epoch"] = nullptr;
                cache["movement_epochs"] = prefixMovementStagesJson(prefix.movement_stages);
            }
            return result;
        }

        /** @brief Validate the OpenAI function-name grammar before prompt insertion. */
        bool isValidToolFunctionName(const std::string &name)
        {
            if (name.empty() || name.size() > 64)
                return false;
            return std::all_of(
                name.begin(), name.end(),
                [](const unsigned char ch)
                {
                    return std::isalnum(ch) || ch == '_' || ch == '-';
                });
        }

        /** @brief Return the tool definitions admitted by the typed choice policy. */
        json admittedToolDefinitions(const ChatCompletionRequest &request)
        {
            if (!request.tool_choice.permitsCalls() ||
                !request.tools.is_array())
            {
                return json::array();
            }
            if (request.tool_choice.mode != ToolChoiceMode::SpecificFunction)
                return request.tools;

            json selected = json::array();
            if (request.tool_choice.tool)
            {
                selected.push_back(request.tools.at(*request.tool_choice.tool));
                return selected;
            }
            for (const auto &tool : request.tools)
            {
                if (tool["function"]["name"].get<std::string>() ==
                    request.tool_choice.function_name)
                {
                    selected.push_back(tool);
                    break;
                }
            }
            return selected;
        }

        /**
         * @brief The admitted tools as order-preserving JSON text for prompt rendering.
         * @return Empty when no tool may be called; otherwise the client-ordered array
         *         (or the single named function for a specific tool_choice).
         */
        std::string admittedToolDefinitionsOrdered(const ChatCompletionRequest &request)
        {
            if (!request.tool_choice.permitsCalls() || !request.tools.is_array() || request.tools.empty())
                return {};
            // Requests built without the HTTP parser carry only the unordered
            // view; that view is then the only available order.
            const nlohmann::ordered_json tools =
                request.tools_ordered.is_array() && request.tools_ordered.size() == request.tools.size()
                    ? request.tools_ordered : nlohmann::ordered_json::parse(request.tools.dump());
            if (request.tool_choice.mode != ToolChoiceMode::SpecificFunction)
                return tools.dump();
            if (request.tool_choice.tool)
                return nlohmann::ordered_json::array({tools.at(*request.tool_choice.tool)}).dump();
            for (const auto &tool : tools)
                if (tool["function"]["name"].get<std::string>() == request.tool_choice.function_name)
                    return nlohmann::ordered_json::array({tool}).dump();
            return {};
        }

        /**
         * @brief Materialize the model-visible tool requirement once.
         *
         * The OpenAI policy is request state, not a sampling hint.  Templates
         * already incorporate the available tool schema; this explicit system
         * clause supplies the required/specific choice semantics without
         * teaching the HTTP loop about any model-native output grammar.
         */
        /** @return The URL of an OpenAI image_url part (object or bare-string form). */
        template <class Json>
        std::optional<std::string> imagePartUrl(const Json &part)
        {
            if (!part.contains("image_url")) return std::nullopt;
            const auto &value = part["image_url"];
            if (value.is_string()) return value.template get<std::string>();
            if (value.is_object() && value.contains("url") && value["url"].is_string())
                return value["url"].template get<std::string>();
            return std::nullopt;
        }

        std::vector<ChatMessage> toolPolicyMessages(
            const ChatCompletionRequest &request)
        {
            std::vector<ChatMessage> messages = request.messages;
            if (!request.tool_choice.requiresCall())
                return messages;

            std::string directive;
            if (request.tool_choice.mode == ToolChoiceMode::SpecificFunction)
            {
                directive = "For this response, you MUST call the function '" +
                            request.tool_choice.function_name +
                            "'. Do not answer without that function call.";
            }
            else
            {
                directive = "For this response, you MUST call one of the available "
                            "functions. Do not answer without a function call.";
            }

            if (!messages.empty() &&
                (messages.front().role == "system" ||
                 messages.front().role == "developer"))
            {
                messages.front().content += "\n\n" + directive;
                // Part-list content renders from its parts; the directive is a
                // trailing paragraph either way.
                if (!messages.front().content_parts.empty())
                    messages.front().content_parts.push_back(directive);
            }
            else
            {
                messages.insert(messages.begin(), ChatMessage{"system", directive});
            }
            return messages;
        }

        /**
         * @brief Prompt tokens served from the prefix cache (OpenAI usage.prompt_tokens_details.cached_tokens).
         * @param summary Terminal request counters published after the result.
         * @return Matched prefix tokens, zero when the cache is disabled or bypassed.
         */
        std::uint64_t cachedPromptTokens(const RequestRuntimeSummary &summary)
        {
            const auto &prefix = summary.prefix_request;
            return prefix.enabled && !prefix.bypassed ? prefix.matched_tokens : 0;
        }

        /** @return The one token of a marker of the DeepSeek-V4.1 chat format. @throws std::runtime_error when the vocabulary spells it with several. */
        int32_t deepSeekV41Token(const ITokenizer &tokenizer, const char *spelling)
        {
            const auto tokens = tokenizer.encode(spelling, /*add_bos=*/false, /*add_eos=*/false);
            if (tokens.size() != 1)
                throw std::runtime_error(std::string("The vocabulary has no token ") + spelling + ", which structures the chat format of this model");
            return tokens.front();
        }

        bool usesDeepSeekV41Format(const ITokenizer &tokenizer)
        {
            return tokenizer.hasChatTemplate() && tokenizer.getChatTemplate().type() == ChatTemplateType::DEEPSEEK_V41;
        }

        /**
         * @brief Tokens that structure an answer, for a model that quotes their spelling with ordinary tokens.
         *
         * Empty for every model whose markers are recognized in the text.
         */
        struct AnswerTokens
        {
            std::optional<int32_t> reasoning_close; ///< "</think>"
            std::optional<int32_t> tool_tag;        ///< "｜DSML｜", a part of every tool tag. Empty when no call may be read.

            /**
             * @param tool_format Grammar of this request, NONE when it may not call.
             * @throws std::runtime_error When the vocabulary spells one of them with several tokens, or when @p tool_format belongs to
             *         another model. Reading the tags by their spelling instead would run a section that the model only quotes.
             */
            static AnswerTokens of(const ITokenizer &tokenizer, ToolCallFormat tool_format)
            {
                if (!usesDeepSeekV41Format(tokenizer)) return {};
                const bool tools = tool_format != ToolCallFormat::NONE;
                if (tools && tool_format != ToolCallFormat::DEEPSEEK_V41_DSML)
                    throw std::runtime_error(std::string("The DeepSeek-V4.1 chat format needs its own tool format, not ") + toolCallFormatName(tool_format));
                return {.reasoning_close = deepSeekV41Token(tokenizer, deepseek41::kThinkEnd),
                        .tool_tag = tools ? std::optional(deepSeekV41Token(tokenizer, deepseek41::kDsmlToken)) : std::nullopt};
            }
        };

        /** @brief What the model wrote in one attempt, and where it wrote the token of a tool tag. */
        struct WrittenAnswer
        {
            std::string reasoning, content;
            std::vector<std::size_t> reasoning_tags, content_tags; ///< Empty for a model without AnswerTokens::tool_tag.

            /** @brief Name the end of a text as the place of a tag token, which comes next. */
            void markToolTag(bool in_reasoning)
            {
                if (in_reasoning) reasoning_tags.push_back(reasoning.size());
                else content_tags.push_back(content.size());
            }
            /** @return The message that shows the model its own answer, token for token. */
            ChatMessage message() const
            {
                ChatMessage message{"assistant", content};
                message.reasoning_content = reasoning;
                message.content_tool_tags = content_tags;
                message.reasoning_tool_tags = reasoning_tags;
                return message;
            }
            /** @return The mistake of an answer that is over after its reasoning and has tool tags in it. Nothing in the reasoning is a call. */
            std::optional<MalformedToolCallDiagnostic> callInReasoning() const
            {
                if (content.find_first_not_of(" \t\r\n") != std::string::npos) return std::nullopt;
                for (const auto tag : reasoning_tags)
                {
                    const auto before = std::string_view(reasoning).substr(0, tag);
                    if (before.ends_with("<") || before.ends_with("</"))
                        return MalformedToolCallDiagnostic{reasoning.substr(tag), {}, "the tool calls stand inside the reasoning, where nothing runs. Write '" +
                            std::string(deepseek41::kThinkEnd) + "' first, then a blank line and the calls"};
                }
                return std::nullopt;
            }
        };

        /** @brief Log what is returned as text although the model meant a call, or wrote it around its calls. The text itself is not logged. */
        void logRejectedToolCalls(const char *path, const std::vector<MalformedToolCallDiagnostic> &rejected, std::size_t calls)
        {
            for (const auto &part : rejected)
                LOG_WARN("[" << path << "] " << part.raw_block.size() << " bytes of the answer"
                         << (part.tool_name.empty() ? std::string{} : ", a call of '" + part.tool_name + "',")
                         << " returned as text beside " << calls << " tool call(s): " << part.error);
        }

        /** @brief Whether this request may turn native markers into executable calls. */
        bool toolCallParsingEnabled(const ChatCompletionRequest &request)
        {
            return request.tool_choice.permitsCalls() &&
                   request.tools.is_array() &&
                   !request.tools.empty();
        }

        /**
         * @brief Format exact parser/schema rejections as a corrective user turn.
         *
         * Appended alongside the rejected assistant output during bounded
         * server-side self-repair so the model knows precisely what failed
         * validation without the server fabricating or guessing arguments.
         */
        std::string buildToolCallRepairUserMessage(
            const std::vector<MalformedToolCallDiagnostic> &diagnostics)
        {
            std::ostringstream oss;
            oss << "Your previous tool call was rejected by the tool-call parser "
                   "and was NOT executed due to the following error(s):\n";
            for (const auto &diag : diagnostics)
            {
                oss << "- ";
                if (!diag.tool_name.empty())
                    oss << "Tool '" << diag.tool_name << "': ";
                oss << diag.error << "\n";
            }
            oss << "\nPlease fix the tool call syntax/arguments to match the declared "
                   "tool schema (use valid JSON values such as lowercase true/false/null "
                   "for non-string parameters and include all required parameters) and "
                   "emit the corrected tool call(s) now.";
            return oss.str();
        }
    }

    // =========================================================================
    // StreamingThinkSplitter
    // =========================================================================

    StreamingThinkSplitter::StreamingThinkSplitter(const std::string &end_tag,
                                                   std::vector<std::string> reasoning_exits,
                                                   std::string start_tag)
        : start_tag_(std::move(start_tag)),
          end_tag_(end_tag),
          reasoning_exits_(std::move(reasoning_exits)),
          phase_(end_tag.empty() ? Phase::Content : (start_tag_.empty() ? Phase::Reasoning : Phase::PreThink))
    {
    }

    StreamingThinkSplitter::StreamingThinkSplitter()
        : end_tag_(), phase_(Phase::Content)
    {
    }

    StreamingThinkSplitter StreamingThinkSplitter::closedByToken(const std::string &end_tag)
    {
        StreamingThinkSplitter splitter(end_tag);
        splitter.closed_by_token_ = true;
        return splitter;
    }

    void StreamingThinkSplitter::closeReasoning()
    {
        if (!closed_by_token_ || phase_ != Phase::Reasoning)
            throw std::logic_error("The closing token ends nothing outside of the reasoning");
        phase_ = Phase::Content;
    }

    StreamingThinkSplitter::SplitResult StreamingThinkSplitter::process(const std::string &token_text)
    {
        if (end_tag_.empty())
            return {"content", token_text};
        if (closed_by_token_)
            return {inThinking() ? "reasoning_content" : "content", token_text};
        buffer_ += token_text;
        if (phase_ == Phase::PreThink)
        {
            if (buffer_.size() < start_tag_.size())
            {
                if (start_tag_.compare(0, buffer_.size(), buffer_) == 0)
                    return {"content", ""};
                phase_ = Phase::Content;
                return drainContent(/*terminal=*/false);
            }
            if (buffer_.compare(0, start_tag_.size(), start_tag_) == 0)
            {
                buffer_.erase(0, start_tag_.size());
                phase_ = Phase::Reasoning;
            }
            else
            {
                phase_ = Phase::Content;
                return drainContent(/*terminal=*/false);
            }
        }
        if (phase_ != Phase::Reasoning)
            return drainContent(/*terminal=*/false);

        // A model-native content opener (a tool section) ends reasoning
        // without a close marker when it precedes any close; the opener stays
        // in the buffer as the first answer byte for the tool parser.
        size_t exit_pos = std::string::npos;
        for (const auto &marker : reasoning_exits_)
            exit_pos = std::min(exit_pos, buffer_.find(marker));
        const auto close_pos = buffer_.find(end_tag_);
        if (exit_pos != std::string::npos && (close_pos == std::string::npos || exit_pos < close_pos))
        {
            std::string reasoning_part = buffer_.substr(0, exit_pos);
            buffer_.erase(0, exit_pos);
            phase_ = Phase::Content;
            if (!reasoning_part.empty())
                return {"reasoning_content", reasoning_part};
            return drainContent(/*terminal=*/false);
        }

        const auto pos = close_pos;
        if (pos != std::string::npos)
        {
            // A single result cannot emit both fields. Retain the answer tail
            // for the next piece/flush, which uses the same marker validation.
            std::string reasoning_part = buffer_.substr(0, pos);
            buffer_.erase(0, pos + end_tag_.size());
            phase_ = Phase::AwaitingAnswer;
            if (!reasoning_part.empty())
                return {"reasoning_content", reasoning_part};
            return drainContent(/*terminal=*/false);
        }

        size_t held = partialMarkerSuffixLength(buffer_, end_tag_);
        for (const auto &marker : reasoning_exits_)
            held = std::max(held, partialMarkerSuffixLength(buffer_, marker));
        std::string safe = buffer_.substr(0, buffer_.size() - held);
        buffer_.erase(0, buffer_.size() - held);
        return {"reasoning_content", safe};
    }

    StreamingThinkSplitter::SplitResult StreamingThinkSplitter::drainContent(bool terminal)
    {
        // A model can continue reasoning after the forced budget close before
        // emitting its natural close and final answer. Neither close is EOS.
        // Scan forward once, suppressing delimiters while preserving every
        // ordinary byte; erasing only the consumed prefix also bounds copying.
        std::string content;
        size_t cursor = 0;
        while (cursor < buffer_.size())
        {
            if (phase_ == Phase::AwaitingAnswer)
            {
                const size_t first = buffer_.find_first_not_of(" \t\n\r", cursor);
                cursor = first == std::string::npos ? buffer_.size() : first;
            }
            const size_t marker = buffer_.find(end_tag_, cursor);
            if (marker != std::string::npos)
            {
                if (marker > cursor)
                {
                    content.append(buffer_, cursor, marker - cursor);
                    phase_ = Phase::Content;
                }
                cursor = marker + end_tag_.size();
                continue;
            }

            // Retain only a possible delimiter prefix across tokenizer pieces.
            // End-of-input flush preserves an incomplete literal fragment.
            const size_t held = terminal ? 0u : std::min(
                buffer_.size() - cursor, partialMarkerSuffixLength(buffer_, end_tag_));
            const size_t end = buffer_.size() - held;
            if (end > cursor)
            {
                content.append(buffer_, cursor, end - cursor);
                phase_ = Phase::Content;
            }
            cursor = end;
            break;
        }
        buffer_.erase(0, cursor);
        return {"content", content};
    }

    StreamingThinkSplitter::SplitResult StreamingThinkSplitter::flush()
    {
        if (phase_ == Phase::PreThink)
        {
            phase_ = Phase::Content;
            return drainContent(/*terminal=*/true);
        }
        if (phase_ != Phase::Reasoning && !end_tag_.empty())
            return drainContent(/*terminal=*/true);
        std::string result = std::move(buffer_);
        buffer_.clear();
        return {inThinking() ? "reasoning_content" : "content", result};
    }

    // =========================================================================
    // ChatCompletionHandler
    // =========================================================================

    ChatCompletionHandler::ChatCompletionHandler(
        IOrchestrationRunner &runner, ITokenizer &tokenizer,
        const std::string &model_name,
        std::shared_ptr<const multimodal::IPromptImageEncoder> image_encoder)
        : runtime_stats_(runner.prefixCacheTelemetrySources()),
          runner_(runner), tokenizer_(tokenizer), model_name_(model_name),
          image_encoder_(std::move(image_encoder))
    {
    }

    ChatCompletionRequest ChatCompletionHandler::withImagePlaceholders(const ChatCompletionRequest &request,
                                                                       const std::string &placeholder)
    {
        ChatCompletionRequest rendered = request;
        for (const auto &part : request.image_parts)
        {
            auto &message = rendered.messages.at(part.message);
            message.content_parts.at(part.part) = placeholder;
            // Templates read the "\n"-joined string; native encoders the parts.
            message.content.clear();
            for (std::size_t p = 0; p < message.content_parts.size(); ++p)
                message.content += (p ? "\n" : "") + message.content_parts[p];
        }
        return rendered;
    }

    ChatCompletionResponse ChatCompletionHandler::handleUnhandledRequestException(
        const char *phase,
        const std::string &detail)
    {
        LOG_ERROR("[ChatCompletion] " << phase << " failed with unhandled exception: " << detail);

        ChatCompletionResponse response;
        response.ok = false;
        response.http_status = 500;
        json err = {{"error", {{"message", std::string("Request failed: ") + detail}, {"type", "server_error"}}}};
        response.json_body = dumpJsonForHttp(err);
        return response;
    }

    void ChatCompletionHandler::setGenerationLaneFactory(GenerationLaneFactory factory, RunnerReadSerializer serializer)
    {
        // Snapshot before any concurrent request runs: handler threads then
        // never read the runner while the serving thread mutates it.
        metadata_ = ChatRunnerMetadata::snapshot(runner_);
        if (usesDeepSeekV41Format(tokenizer_)) runner_.saveSharedBeginningBefore(deepSeekV41Token(tokenizer_, deepseek41::kUserToken));
        lane_factory_ = std::move(factory);
        runner_reads_ = std::move(serializer);
    }

    std::string ChatCompletionHandler::generateRequestId()
    {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<uint64_t> dist;
        uint64_t val = dist(gen);

        std::ostringstream ss;
        ss << "chatcmpl-" << std::hex << std::setfill('0') << std::setw(12) << val;
        return ss.str();
    }

    // =========================================================================
    // Request parsing (static — no instance state needed)
    // =========================================================================

    RequestDialect ChatCompletionHandler::requestDialect() const
    {
        return tokenizer_.hasChatTemplate() && tokenizer_.getChatTemplate().type() == ChatTemplateType::DEEPSEEK_V41
            ? RequestDialect::DeepSeekV41 : RequestDialect::Common;
    }

    std::optional<ChatCompletionRequest> ChatCompletionHandler::parseRequest(
        const std::string &json_body,
        ChatCompletionResponse &error_out,
        RequestDialect dialect)
    {
        const bool v41 = dialect == RequestDialect::DeepSeekV41;
        const auto refuse = [&](const std::string &message, const char *parameter) {
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {{"message", message}, {"type", "invalid_request_error"}, {"param", parameter}}}});
            return std::nullopt;
        };
        json body;
        // Key order is visible prompt text (tool schemas, tool-call
        // arguments); keep an order-preserving view for everything rendered.
        nlohmann::ordered_json ordered_body;
        try
        {
            body = json::parse(json_body);
            ordered_body = nlohmann::ordered_json::parse(json_body);
        }
        catch (const json::parse_error &e)
        {
            error_out.ok = false;
            error_out.http_status = 400;
            json err = {{"error", {{"message", std::string("Invalid JSON: ") + e.what()}, {"type", "invalid_request_error"}}}};
            error_out.json_body = dumpJsonForHttp(err);
            return std::nullopt;
        }
        // Integers beyond 64 bits would be rendered as rounded floats in
        // prompts and tool arguments; Python (the reference encoder) keeps
        // them exact. Reject instead of silently changing the request.
        if (hasOutOfRangeInteger(json_body))
        {
            error_out.ok = false;
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {
                {"message", "integer values outside the 64-bit range are not supported"},
                {"type", "invalid_request_error"}}}});
            return std::nullopt;
        }

        // Validate required fields
        if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty())
        {
            error_out.ok = false;
            error_out.http_status = 400;
            json err = {{"error", {{"message", "\"messages\" field is required and must be a non-empty array"}, {"type", "invalid_request_error"}}}};
            error_out.json_body = dumpJsonForHttp(err);
            return std::nullopt;
        }

        // Validate each message — tool-related messages have relaxed requirements
        for (const auto &msg : body["messages"])
        {
            if (!msg.contains("role"))
            {
                error_out.ok = false;
                error_out.http_status = 400;
                json err = {{"error", {{"message", "Each message must have a \"role\" field"}, {"type", "invalid_request_error"}}}};
                error_out.json_body = dumpJsonForHttp(err);
                return std::nullopt;
            }

            std::string role = msg["role"].get<std::string>();

            for (const char *field : {"reasoning_content", "reasoning"})
                if (msg.contains(field) && !msg[field].is_null() && !msg[field].is_string())
                {
                    error_out.http_status = 400;
                    error_out.json_body = dumpJsonForHttp({{"error", {
                        {"message", std::string("message ") + field + " must be a string or null"},
                        {"type", "invalid_request_error"}}}});
                    return std::nullopt;
                }
            // Content is a string, null, or an array of OpenAI text parts and
            // (user messages only) image_url parts carrying a data: URL. Whether
            // the served model accepts images is decided at setup; nothing is
            // silently dropped from the prompt.
            if (msg.contains("content") && !msg["content"].is_null() && !msg["content"].is_string())
            {
                bool valid = msg["content"].is_array();
                std::string problem = "message content must be a string, null or an array of text parts";
                if (valid)
                    for (const auto &part : msg["content"])
                    {
                        const std::string type = part.is_object() && part.contains("type") &&
                                part["type"].is_string() ? part["type"].get<std::string>() : "";
                        if (type == "image_url")
                        {
                            const auto url = imagePartUrl(part);
                            if (role != "user")
                                problem = "image content parts are only supported in user messages";
                            else if (!url)
                                problem = "image_url parts need an image_url.url string";
                            else if (url->rfind("data:", 0) != 0)
                                problem = "only data: image URLs are supported (remote URLs are not fetched)";
                            else
                                continue;
                            valid = false;
                            break;
                        }
                        if (type == "image" || type == "input_image")
                        {
                            valid = false;
                            problem = "image parts must use the OpenAI image_url form";
                            break;
                        }
                        if (type != "text" || !part.contains("text") || !part["text"].is_string())
                        {
                            valid = false;
                            break;
                        }
                    }
                if (!valid)
                {
                    error_out.http_status = 400;
                    error_out.json_body = dumpJsonForHttp({{"error", {
                        {"message", problem}, {"type", "invalid_request_error"}, {"param", "messages"}}}});
                    return std::nullopt;
                }
            }

            // Assistant messages with tool_calls may have null/missing content
            if (role == "assistant" && msg.contains("tool_calls"))
                continue;

            // Tool result messages need tool_call_id but content is required
            if (role == "tool")
            {
                if (!msg.contains("tool_call_id"))
                {
                    error_out.ok = false;
                    error_out.http_status = 400;
                    json err = {{"error", {{"message", "Tool messages must have a \"tool_call_id\" field"}, {"type", "invalid_request_error"}}}};
                    error_out.json_body = dumpJsonForHttp(err);
                    return std::nullopt;
                }
                continue;
            }

            // Standard messages require content
            if (!msg.contains("content"))
            {
                error_out.ok = false;
                error_out.http_status = 400;
                json err = {{"error", {{"message", "Each message must have \"role\" and \"content\" fields"}, {"type", "invalid_request_error"}}}};
                error_out.json_body = dumpJsonForHttp(err);
                return std::nullopt;
            }
        }

        ChatCompletionRequest request;

        // Extract parameters. If the client does not specify max_tokens, leave it at -1
        // (sentinel) so handleRequest/handleStreamRequest can default it to the remaining
        // context window (max_seq_len - prompt_tokens) after prefill sizing is known.
        if (body.contains("max_tokens"))
            request.max_tokens = body["max_tokens"].get<int>();
        if (v41)
        {
            if (const auto limit = body.find("max_completion_tokens"); limit != body.end() && !limit->is_null())
            {
                if (!limit->is_number_integer() || (body.contains("max_tokens") && *limit != body["max_tokens"]))
                    return refuse("max_completion_tokens must be an integer and agree with max_tokens, its older name", "max_completion_tokens");
                request.max_tokens = limit->get<int>();
            }
            // Without these the client would get another answer than it asked for, and would not know.
            if (const auto stop = body.find("stop"); stop != body.end() && !stop->is_null() && !(stop->is_array() && stop->empty()))
                return refuse("stop sequences are not implemented for this model", "stop");
            if (const auto format = body.find("response_format");
                format != body.end() && !format->is_null() && !(format->is_object() && format->contains("type") && (*format)["type"] == "text"))
                return refuse("response_format is not implemented for this model; only {\"type\": \"text\"} is accepted", "response_format");
        }

        // Streaming and thinking control
        if (body.contains("stream"))
            request.stream = body["stream"].get<bool>();
        if (body.contains("stream_options") && !body["stream_options"].is_null())
        {
            const auto &options = body["stream_options"];
            if (!options.is_object() ||
                (options.contains("include_usage") && !options["include_usage"].is_boolean()))
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "stream_options must be an object with a boolean include_usage"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
            if (options.value("include_usage", false))
                request.streaming_usage = StreamingUsageOutput::Include;
        }
        if (!request.stream && request.streaming_usage == StreamingUsageOutput::Include)
        {
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {
                {"message", "stream_options.include_usage requires stream=true"},
                {"type", "invalid_request_error"}}}});
            return std::nullopt;
        }
        // Official Qwen examples place this option inside chat_template_kwargs.
        // Both accepted spellings feed one request mode, so sampling, rendering
        // and reasoning extraction cannot disagree about the selected policy.
        // DeepSeek-V4 clients spell the same switch chat_template_kwargs.thinking.
        const json *nested_thinking = nullptr;
        const json *nested_alias = nullptr;
        const json *nested_effort = nullptr;
        if (body.contains("chat_template_kwargs"))
        {
            const auto &kwargs = body["chat_template_kwargs"];
            if (!kwargs.is_object())
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "chat_template_kwargs must be an object"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
            if (kwargs.contains("enable_thinking")) nested_thinking = &kwargs["enable_thinking"];
            if (kwargs.contains("thinking")) nested_alias = &kwargs["thinking"];
            if (kwargs.contains("reasoning_effort")) nested_effort = &kwargs["reasoning_effort"];
        }
        const json *top_thinking = body.contains("enable_thinking") ? &body["enable_thinking"] : nullptr;
        std::optional<bool> thinking_choice;
        for (const json *choice : {top_thinking, nested_thinking, nested_alias})
        {
            if (!choice) continue;
            if (!choice->is_boolean() || (thinking_choice && *thinking_choice != choice->get<bool>()))
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "enable_thinking, chat_template_kwargs.enable_thinking and "
                                "chat_template_kwargs.thinking must be boolean and agree"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
            thinking_choice = choice->get<bool>();
        }
        request.enable_thinking = thinking_choice;

        const json *top_effort = body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()
                                     ? &body["reasoning_effort"] : nullptr;
        if (nested_effort && nested_effort->is_null()) nested_effort = nullptr;
        for (const json *effort : {top_effort, nested_effort})
        {
            if (!effort) continue;
            static const std::array<const char *, 7> kEfforts = {"none", "minimal", "low", "medium", "high",
                                                                  "xhigh", "max"};
            const bool number = v41 && effort->is_number_integer() && *effort >= 1 && *effort <= 100;
            const std::string chosen = number ? effort->dump() : effort->is_string() ? effort->get<std::string>() : std::string{};
            const bool known = number ||
                std::any_of(kEfforts.begin(), kEfforts.end(),
                            [&](const char *value) { return chosen == value; });
            if (!known || (request.reasoning_effort && *request.reasoning_effort != chosen))
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", std::string("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max ") +
                                (v41 ? "or an integer from 1 to 100 " : "") +
                                "and agree with chat_template_kwargs.reasoning_effort"},
                    {"type", "invalid_request_error"}, {"param", "reasoning_effort"}}}});
                return std::nullopt;
            }
            request.reasoning_effort = chosen;
        }

        if (body.contains("return_token_ids"))
        {
            if (!body["return_token_ids"].is_boolean())
            {
                error_out.ok = false;
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "return_token_ids must be a boolean"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
            request.token_output = body["return_token_ids"].get<bool>()
                ? CompletionTokenOutput::TextAndIds : CompletionTokenOutput::TextOnly;
        }
        if (request.stream && request.token_output == CompletionTokenOutput::TextAndIds)
        {
            error_out.ok = false;
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {
                {"message", "return_token_ids is implemented for non-streaming responses only"},
                {"type", "invalid_request_error"}}}});
            return std::nullopt;
        }

        if (body.contains("return_runtime_summary"))
        {
            if (!body["return_runtime_summary"].is_boolean())
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "return_runtime_summary must be a boolean"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
            request.runtime_output = body["return_runtime_summary"].get<bool>()
                ? CompletionRuntimeOutput::Include : CompletionRuntimeOutput::Omit;
        }
        if (request.stream && request.runtime_output == CompletionRuntimeOutput::Include)
        {
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {
                {"message", "return_runtime_summary is implemented for non-streaming responses only"},
                {"type", "invalid_request_error"}}}});
            return std::nullopt;
        }

        // Model identifier (optional, echoed back in response)
        if (body.contains("model"))
            request.model = body["model"].get<std::string>();

        // §8.4 standard retention fields: exact typed parse with precise
        // invalid_request_error for a mistyped or unsupported value (never a
        // silent remap; absent value -> code-owned default class).
        for (const auto *field : {"prompt_cache_retention", "prompt_cache_key"})
        {
            if (!body.contains(field)) continue;
            if (!body[field].is_string())
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", std::string(field) + " must be a string"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
        }
        if (body.contains("prompt_cache_retention"))
            request.prompt_cache_retention =
                body["prompt_cache_retention"].get<std::string>();
        if (body.contains("prompt_cache_key"))
            request.prompt_cache_key = body["prompt_cache_key"].get<std::string>();
        // Validate the two wire fields independently before combining them.
        // An invalid shorter value must not disappear behind a valid 24h.
        const auto invalid_cache_field = [&](const char *message) {
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {
                {"message", message}, {"type", "invalid_request_error"}}}});
            return std::nullopt;
        };
        if (body.contains("prompt_cache_retention") &&
            request.prompt_cache_retention != "in_memory" && request.prompt_cache_retention != "24h")
            return invalid_cache_field("prompt_cache_retention must be in_memory or 24h");
        if (body.contains("prompt_cache_options"))
        {
            const auto &options = body["prompt_cache_options"];
            if (!options.is_object())
                return invalid_cache_field("prompt_cache_options must be an object");
            if (options.contains("ttl"))
            {
                const auto &ttl = options["ttl"];
                if (ttl != "30m" && ttl != "12h")
                    return invalid_cache_field("prompt_cache_options.ttl must be 30m or 12h");
                if (request.prompt_cache_retention != "24h")
                    request.prompt_cache_retention = ttl.get<std::string>();
            }
        }

        // Sampling parameters — track which fields the client explicitly specified.
        // Fields not set by the client will be filled in from model-recommended defaults
        // during setupInference(), per-field (not all-or-nothing).
        if (body.contains("temperature"))
        {
            request.sampling.temperature = body["temperature"].get<float>();
            request.sampling_set.temperature = true;
        }
        if (body.contains("top_p"))
        {
            request.sampling.top_p = body["top_p"].get<float>();
            request.sampling_set.top_p = true;
        }
        if (body.contains("top_k"))
        {
            request.sampling.top_k = body["top_k"].get<int>();
            request.sampling_set.top_k = true;
        }
        if (body.contains("seed"))
        {
            request.sampling.seed = body["seed"].get<unsigned int>();
            request.sampling_set.seed = true;
        }
        if (body.contains("presence_penalty"))
        {
            request.sampling.presence_penalty = body["presence_penalty"].get<float>();
            request.sampling_set.presence_penalty = true;
        }
        if (body.contains("frequency_penalty"))
        {
            request.sampling.frequency_penalty = body["frequency_penalty"].get<float>();
            request.sampling_set.frequency_penalty = true;
        }
        if (body.contains("repetition_penalty"))
        {
            const auto &value = body["repetition_penalty"];
            if (!value.is_number() || !std::isfinite(value.get<float>()) || value.get<float>() <= 0.0f)
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "repetition_penalty must be a positive finite number"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
            request.sampling.repetition_penalty = value.get<float>();
            request.sampling_set.repetition_penalty = true;
        }

        // DRY penalty parameters
        if (body.contains("dry_multiplier"))
        {
            request.sampling.dry_multiplier = body["dry_multiplier"].get<float>();
            request.sampling_set.dry_multiplier = true;
        }
        if (body.contains("dry_base"))
        {
            request.sampling.dry_base = body["dry_base"].get<float>();
            request.sampling_set.dry_base = true;
        }
        if (body.contains("dry_allowed_length"))
        {
            request.sampling.dry_allowed_length = body["dry_allowed_length"].get<int>();
            request.sampling_set.dry_allowed_length = true;
        }
        if (body.contains("dry_penalty_last_n"))
        {
            request.sampling.dry_penalty_last_n = body["dry_penalty_last_n"].get<int>();
            request.sampling_set.dry_penalty_last_n = true;
        }
        if (body.contains("dry_sequence_breakers"))
        {
            request.sampling.dry_sequence_breakers.clear();
            for (const auto &b : body["dry_sequence_breakers"])
                request.sampling.dry_sequence_breakers.push_back(b.get<std::string>());
            request.sampling_set.dry_sequence_breakers = true;
        }

        // Thinking budget
        if (body.contains("thinking_budget_tokens"))
            request.thinking_budget_tokens = body["thinking_budget_tokens"].get<int>();

        // Tool calling parameters. Validate the JSON union once and publish a
        // typed policy consumed identically by prompt construction and output
        // parsing; silently ignoring an invalid choice would execute a
        // different agent policy than the client requested.
        if (body.contains("tools"))
        {
            if (!body["tools"].is_array())
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "tools must be an array"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
            request.tools = body["tools"];
            request.tools_ordered = ordered_body["tools"];
            for (const auto &tool : request.tools)
            {
                if (!tool.is_object() || tool.value("type", "") != "function" ||
                    !tool.contains("function") || !tool["function"].is_object() ||
                    !tool["function"].contains("name") ||
                    !tool["function"]["name"].is_string() ||
                    !isValidToolFunctionName(
                        tool["function"]["name"].get<std::string>()))
                {
                    error_out.http_status = 400;
                    error_out.json_body = dumpJsonForHttp({{"error", {
                        {"message", "each tool must be a named function definition"},
                        {"type", "invalid_request_error"}}}});
                    return std::nullopt;
                }
            }
        }
        if (body.contains("tool_choice"))
        {
            const auto &choice = body["tool_choice"];
            if (choice.is_string())
            {
                const std::string value = choice.get<std::string>();
                if (value == "auto")
                    request.tool_choice.mode = ToolChoiceMode::Auto;
                else if (value == "none")
                    request.tool_choice.mode = ToolChoiceMode::None;
                else if (value == "required")
                    request.tool_choice.mode = ToolChoiceMode::Required;
                else
                {
                    error_out.http_status = 400;
                    error_out.json_body = dumpJsonForHttp({{"error", {
                        {"message", "tool_choice must be auto, none, required, or a named function"},
                        {"type", "invalid_request_error"}}}});
                    return std::nullopt;
                }
            }
            else if (choice.is_object() &&
                     choice.value("type", "") == "function" &&
                     choice.contains("function") &&
                     choice["function"].is_object() &&
                     choice["function"].contains("name") &&
                     choice["function"]["name"].is_string())
            {
                request.tool_choice.mode = ToolChoiceMode::SpecificFunction;
                request.tool_choice.function_name =
                    choice["function"]["name"].get<std::string>();
            }
            else
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "tool_choice must be auto, none, required, or a named function"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
        }
        if (body.contains("parallel_tool_calls"))
        {
            if (!body["parallel_tool_calls"].is_boolean())
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "parallel_tool_calls must be a boolean"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
            request.parallel_tool_calls = body["parallel_tool_calls"].get<bool>();
        }

        if (request.tool_choice.requiresCall() &&
            (!request.tools.is_array() || request.tools.empty()))
        {
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {
                {"message", "tool_choice requires at least one tool definition"},
                {"type", "invalid_request_error"}}}});
            return std::nullopt;
        }
        if (request.tool_choice.mode == ToolChoiceMode::SpecificFunction && v41)
        {
            std::string wanted;
            std::vector<std::string> names;
            try
            {
                wanted = deepseek41::qualifiedToolName(ordered_body["tool_choice"]);
                for (const auto &tool : request.tools_ordered) names.push_back(deepseek41::qualifiedToolName(tool));
            }
            catch (const std::invalid_argument &error) { return refuse(error.what(), "tool_choice"); }
            const auto fitting = [&](const auto &fits) {
                std::vector<std::size_t> places;
                for (std::size_t i = 0; i < names.size(); ++i)
                    if (fits(names[i])) places.push_back(i);
                return places;
            };
            // A tool without a namespace is named exactly by its bare name, also beside others with that name.
            auto places = fitting([&](const std::string &name) { return name == wanted; });
            if (places.empty()) places = fitting([&](const std::string &name) { return name.ends_with("::" + wanted); });
            if (places.empty()) return refuse("tool_choice names '" + wanted + "', a function absent from tools", "tool_choice");
            if (places.size() > 1)
            {
                std::string all;
                for (const auto place : places) all += (all.empty() ? "" : ", ") + names[place];
                return refuse("tool_choice '" + wanted + "' fits several tools: " + all + ". Name one with its namespace", "tool_choice");
            }
            request.tool_choice.tool = places.front();
            request.tool_choice.function_name = names[places.front()];
        }
        else if (request.tool_choice.mode == ToolChoiceMode::SpecificFunction)
        {
            const bool found = std::any_of(
                request.tools.begin(), request.tools.end(),
                [&](const json &tool)
                {
                    return tool["function"]["name"].get<std::string>() ==
                           request.tool_choice.function_name;
                });
            if (!found)
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", "tool_choice names a function absent from tools"},
                    {"type", "invalid_request_error"}}}});
                return std::nullopt;
            }
        }

        /**
         * @brief Restore original multi-step `(assistant, tool...)` boundaries when a client
         *        merges all tool calls of a user turn into one assistant message.
         *
         * Some agentic OpenAI clients keep a single assistant message per user turn and append
         * every tool call of the turn into its `tool_calls` array, followed by all `tool`
         * results. Because each new tool call is inserted ahead of earlier tool results, the
         * rendered prompt diverges right after the user message on every step and invalidates
         * the KV prefix cache.
         *
         * Server-synthesized IDs carry a per-response step marker (`call_<16-hex>_<n>`). When
         * an assistant message spans >= 2 distinct contiguous step markers, every call ID is
         * unique, and every following contiguous `tool` message cleanly references one of
         * those IDs, this pass reconstructs the original interleaved sequence. Any foreign,
         * interleaved, or unexpected shape is preserved verbatim.
         */
        const auto splitMergedToolCallSteps = [](const nlohmann::ordered_json &raw_messages) -> nlohmann::ordered_json
        {
            nlohmann::ordered_json out = nlohmann::ordered_json::array();
            const size_t total = raw_messages.size();
            size_t i = 0;
            while (i < total)
            {
                const auto &msg = raw_messages[i];
                ++i;

                const bool is_assistant_with_calls =
                    msg.is_object() &&
                    msg.contains("role") && msg["role"].is_string() &&
                    msg["role"].get_ref<const std::string &>() == "assistant" &&
                    msg.contains("tool_calls") && msg["tool_calls"].is_array() &&
                    msg["tool_calls"].size() >= 2;
                if (!is_assistant_with_calls)
                {
                    out.push_back(msg);
                    continue;
                }

                const auto &calls = msg["tool_calls"];
                struct StepGroup
                {
                    std::string marker;
                    nlohmann::ordered_json calls = nlohmann::ordered_json::array();
                };
                std::vector<StepGroup> steps;
                std::unordered_set<std::string> seen_markers;
                std::unordered_map<std::string, size_t> owner_step;
                bool valid_split = true;

                for (const auto &call : calls)
                {
                    if (!call.is_object() || !call.contains("id") || !call["id"].is_string())
                    {
                        valid_split = false;
                        break;
                    }
                    const auto &id = call["id"].get_ref<const std::string &>();
                    const auto marker = extractToolCallStepMarker(id);
                    if (!marker)
                    {
                        valid_split = false;
                        break;
                    }
                    std::string marker_str(*marker);
                    if (steps.empty() || steps.back().marker != marker_str)
                    {
                        if (!seen_markers.insert(marker_str).second)
                        {
                            // Same step marker reappeared non-contiguously: leave untouched.
                            valid_split = false;
                            break;
                        }
                        steps.push_back(StepGroup{std::move(marker_str), nlohmann::ordered_json::array()});
                    }
                    if (!owner_step.emplace(id, steps.size() - 1).second)
                    {
                        // Duplicate call ID: leave untouched.
                        valid_split = false;
                        break;
                    }
                    steps.back().calls.push_back(call);
                }

                size_t j = i;
                while (j < total &&
                       raw_messages[j].is_object() &&
                       raw_messages[j].contains("role") &&
                       raw_messages[j]["role"].is_string() &&
                       raw_messages[j]["role"].get_ref<const std::string &>() == "tool")
                {
                    ++j;
                }

                if (!valid_split || steps.size() < 2 || j == i)
                {
                    out.push_back(msg);
                    continue;
                }

                std::vector<bool> step_has_tool_result(steps.size(), false);
                for (size_t k = i; k < j; ++k)
                {
                    const auto &tool_msg = raw_messages[k];
                    if (!tool_msg.contains("tool_call_id") ||
                        !tool_msg["tool_call_id"].is_string())
                    {
                        valid_split = false;
                        break;
                    }
                    const auto owner_it =
                        owner_step.find(tool_msg["tool_call_id"].get_ref<const std::string &>());
                    if (owner_it == owner_step.end())
                    {
                        valid_split = false;
                        break;
                    }
                    step_has_tool_result[owner_it->second] = true;
                }
                for (size_t step_idx = 0; valid_split && step_idx + 1 < steps.size(); ++step_idx)
                {
                    if (!step_has_tool_result[step_idx])
                        valid_split = false;
                }

                if (!valid_split)
                {
                    out.push_back(msg);
                    continue;
                }

                const bool went_on = (j < total);
                const bool has_nonempty_content =
                    msg.contains("content") &&
                    ((msg["content"].is_string() && !msg["content"].get_ref<const std::string &>().empty()) ||
                     (msg["content"].is_array() && !msg["content"].empty()));

                for (size_t step_idx = 0; step_idx < steps.size(); ++step_idx)
                {
                    nlohmann::ordered_json step_msg = nlohmann::ordered_json::object();
                    step_msg["role"] = "assistant";
                    if (step_idx == 0 && !went_on && msg.contains("content"))
                        step_msg["content"] = msg["content"];
                    else
                        step_msg["content"] = nullptr;
                    step_msg["tool_calls"] = std::move(steps[step_idx].calls);
                    if (step_idx + 1 == steps.size())
                    {
                        if (msg.contains("reasoning") && msg["reasoning"].is_string() &&
                            !msg["reasoning"].get_ref<const std::string &>().empty())
                            step_msg["reasoning"] = msg["reasoning"];
                        else if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string() &&
                                 !msg["reasoning_content"].get_ref<const std::string &>().empty())
                            step_msg["reasoning_content"] = msg["reasoning_content"];
                    }
                    out.push_back(std::move(step_msg));

                    for (size_t k = i; k < j; ++k)
                    {
                        const auto &tool_id = raw_messages[k]["tool_call_id"].get_ref<const std::string &>();
                        if (owner_step[tool_id] == step_idx)
                            out.push_back(raw_messages[k]);
                    }
                }

                if (went_on && has_nonempty_content)
                {
                    nlohmann::ordered_json closing = nlohmann::ordered_json::object();
                    closing["role"] = "assistant";
                    closing["content"] = msg["content"];
                    out.push_back(std::move(closing));
                }

                i = j;
            }
            return out;
        };

        // Build conversation with full tool-calling support
        const auto normalized_messages = splitMergedToolCallSteps(ordered_body["messages"]);
        for (const auto &msg : normalized_messages)
        {
            ChatMessage cm;
            cm.role = msg["role"].get<std::string>();

            // Content may be null or missing for assistant messages with tool_calls.
            // Text-part arrays keep their parts for native encoders; templates see
            // them joined by "\n" (vLLM's string content format).
            if (msg.contains("content") && msg["content"].is_string())
                cm.content = msg["content"].get<std::string>();
            else if (msg.contains("content") && msg["content"].is_array())
            {
                for (const auto &part : msg["content"])
                {
                    if (part["type"].get<std::string>() == "image_url")
                    {
                        // Rendered as the model's placeholder at setup.
                        request.image_parts.push_back({request.messages.size(), cm.content_parts.size(),
                                                       *imagePartUrl(part)});
                        cm.content_parts.emplace_back();
                        continue;
                    }
                    cm.content_parts.push_back(part["text"].get<std::string>());
                }
                for (std::size_t i = 0; i < cm.content_parts.size(); ++i)
                    cm.content += (i ? "\n" : "") + cm.content_parts[i];
            }

            // Coding clients send the separate reasoning channel back with
            // assistant/tool-call history. Preserve it for the model template;
            // merging it into content would change role and tool boundaries.
            // "reasoning" is the current OpenAI spelling; it wins over the
            // deprecated "reasoning_content" exactly as in vLLM's normalization.
            if (msg.contains("reasoning") && msg["reasoning"].is_string())
                cm.reasoning_content = msg["reasoning"].get<std::string>();
            else if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string())
                cm.reasoning_content = msg["reasoning_content"].get<std::string>();

            // Parse tool_calls from assistant messages (store as serialized JSON
            // strings, preserving the client's member order).
            if (msg.contains("tool_calls") && msg["tool_calls"].is_array())
            {
                for (const auto &tc : msg["tool_calls"])
                    cm.tool_calls.push_back(tc.dump());
            }

            // Parse tool_call_id from tool result messages
            if (msg.contains("tool_call_id"))
                cm.tool_call_id = msg["tool_call_id"].get<std::string>();

            // Parse name from tool result messages
            if (msg.contains("name"))
                cm.name = msg["name"].get<std::string>();

            request.messages.push_back(std::move(cm));
        }

        return request;
    }

    // =========================================================================
    // Common inference setup (shared between streaming and non-streaming)
    // =========================================================================

    bool ChatCompletionHandler::thinkingEnabled(const ChatCompletionRequest &request) const
    {
        // reasoning_effort "none" is the OpenAI spelling of "no thinking"; it
        // governs sampling defaults and output framing as well as the prompt.
        if (request.reasoning_effort && *request.reasoning_effort == "none")
            return false;
        return request.enable_thinking.value_or(
            metadata_.default_thinking == ThinkingMode::Enabled);
    }

    int ChatCompletionHandler::setupInference(
        IRequestGenerationLane &lane,
        const ChatCompletionRequest &request,
        ChatCompletionResponse &error_out,
        std::vector<int32_t> &input_ids,
        HttpRuntimeStats::Request *observation)
    {
        // Fresh generation state for this request
        lane.beginRequest(request.prompt_cache_retention, request.prompt_cache_key);

        // Per-field merge of model-recommended defaults: the model defaults apply to
        // any field the client did NOT explicitly set. Use the loaded revision
        // and the same reasoning mode as the template: architecture-only defaults
        // incorrectly penalize Qwen3.8's thinking continuations.
        SamplingParams effective = request.sampling;
        const SamplingParams &model_defaults =
            thinkingEnabled(request) ? metadata_.recommended_thinking : metadata_.recommended_plain;
        const auto &set_ = request.sampling_set;

        if (!set_.temperature)
            effective.temperature = model_defaults.temperature;
        if (!set_.top_p)
            effective.top_p = model_defaults.top_p;
        if (!set_.top_k)
            effective.top_k = model_defaults.top_k;
        if (!set_.presence_penalty)
            effective.presence_penalty = model_defaults.presence_penalty;
        if (!set_.frequency_penalty)
            effective.frequency_penalty = model_defaults.frequency_penalty;
        if (!set_.repetition_penalty)
            effective.repetition_penalty = model_defaults.repetition_penalty;
        if (!set_.seed)
            effective.seed = model_defaults.seed;
        if (!set_.dry_multiplier)
            effective.dry_multiplier = model_defaults.dry_multiplier;
        if (!set_.dry_base)
            effective.dry_base = model_defaults.dry_base;
        if (!set_.dry_allowed_length)
            effective.dry_allowed_length = model_defaults.dry_allowed_length;
        if (!set_.dry_penalty_last_n)
            effective.dry_penalty_last_n = model_defaults.dry_penalty_last_n;
        if (!set_.dry_sequence_breakers)
            effective.dry_sequence_breakers = model_defaults.dry_sequence_breakers;
        effective.dry_breaker_tokens.clear();
        if (effective.dry_multiplier != 0.0f)
            for (const auto &breaker : effective.dry_sequence_breakers)
                effective.dry_breaker_tokens.push_back(tokenizer_.encode(breaker, /*add_bos=*/false, /*add_eos=*/false));

        LOG_DEBUG("[ChatCompletion] Sampling params (user-set fields marked *): "
                  << "temp=" << effective.temperature << (set_.temperature ? "* " : " ")
                  << "top_p=" << effective.top_p << (set_.top_p ? "* " : " ")
                  << "top_k=" << effective.top_k << (set_.top_k ? "* " : " ")
                  << "presence_penalty=" << effective.presence_penalty << (set_.presence_penalty ? "* " : " ")
                  << "frequency_penalty=" << effective.frequency_penalty << (set_.frequency_penalty ? "* " : " ")
                  << "repetition_penalty=" << effective.repetition_penalty << (set_.repetition_penalty ? "*" : ""));

        try
        {
            // A session on the pool has DRY on the device, and a request with DRY drafts nothing there.
            if (!metadata_.serves_batch) requireSupportedMTPSamplingRequest(metadata_.device, metadata_.mtp, effective);
        }
        catch (const UnsupportedMTPSamplingRequest &error)
        {
            // Request admission precedes tokenization, prefill and the first SSE
            // publication. Catch only this typed limitation, never backend faults.
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {
                {"message", error.what()}, {"type", "invalid_request_error"},
                {"code", UnsupportedMTPSamplingRequest::code},
                {"param", UnsupportedMTPSamplingRequest::parameter}}}});
            return -1;
        }
        lane.setSamplingParams(effective);
        /*
         * Stop policy is part of request admission, just like sampling policy.
         * In particular, a captured MTP verifier must see ChatML terminators on
         * device before prefill publishes the first decode boundary.  The HTTP
         * response loop may still recognize the terminal token after the final
         * result is materialized, but it is not allowed to become an alternate
         * authority that clips a transaction after later verifier rows have
         * already mutated KV or recurrent state.
         */
        {
            const auto stop_tokens = tokenizer_.stop_tokens();
            lane.setStopTokens(std::vector<int32_t>(stop_tokens.begin(), stop_tokens.end()));
        }

        // Images: render each as the model's placeholder part, decode its
        // data: URL, and expand the placeholder tokens after encoding.
        std::vector<std::vector<std::uint8_t>> images;
        std::optional<ChatCompletionRequest> rendered_request;
        if (!request.image_parts.empty())
        {
            const auto reject = [&](const std::string &message) {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", message}, {"type", "invalid_request_error"}, {"param", "messages"}}}});
                return -1;
            };
            if (!image_encoder_)
                return reject("this server has no vision projector; start it with --mmproj to accept images");
            if (static_cast<int>(request.image_parts.size()) > image_encoder_->maxImagesPerRequest())
                return reject("a request may carry at most " +
                              std::to_string(image_encoder_->maxImagesPerRequest()) + " images");
            for (std::size_t i = 0; i < request.image_parts.size(); ++i)
            {
                try
                {
                    images.push_back(multimodal::decodeDataUrl(request.image_parts[i].url));
                }
                catch (const std::exception &error)
                {
                    return reject("image " + std::to_string(i) + ": " + error.what());
                }
            }
            rendered_request = withImagePlaceholders(request, image_encoder_->placeholderText());
        }

        // Encode with chat template (pass tools for tool-aware templates)
        const auto prompt_messages = toolPolicyMessages(rendered_request ? *rendered_request : request);
        ChatEncodingOptions encoding;
        encoding.add_generation_prompt = true;
        encoding.enable_thinking = thinkingEnabled(request);
        encoding.reasoning_effort = request.reasoning_effort;
        encoding.tools_json = admittedToolDefinitionsOrdered(request);
        std::vector<int> token_ids;
        try
        {
            token_ids = tokenizer_.encodeChat(prompt_messages, encoding);
        }
        catch (const std::exception &error)
        {
            if (!dynamic_cast<const std::invalid_argument *>(&error) &&
                !dynamic_cast<const nlohmann::json::exception *>(&error))
                throw;
            // The native encoder rejects inputs its reference rejects
            // (malformed tool-call arguments, an empty developer message, ...).
            error_out.http_status = 400;
            error_out.json_body = dumpJsonForHttp({{"error", {
                {"message", std::string("Cannot render conversation: ") + error.what()},
                {"type", "invalid_request_error"}, {"param", "messages"}}}});
            return -1;
        }

        if (token_ids.empty())
        {
            error_out.http_status = 500;
            json err = {{"error", {{"message", "Failed to encode conversation with chat template"}, {"type", "server_error"}}}};
            error_out.json_body = dumpJsonForHttp(err);
            return -1;
        }

        if (!images.empty())
        {
            multimodal::ExpandedPrompt expanded;
            try
            {
                runner_reads_([&](IOrchestrationRunner &) {
                    expanded = image_encoder_->expand(
                        std::vector<std::int32_t>(token_ids.begin(), token_ids.end()), images);
                });
            }
            catch (const std::invalid_argument &error)
            {
                error_out.http_status = 400;
                error_out.json_body = dumpJsonForHttp({{"error", {
                    {"message", std::string("Cannot admit images: ") + error.what()},
                    {"type", "invalid_request_error"}, {"param", "messages"}}}});
                return -1;
            }
            token_ids.assign(expanded.tokens.begin(), expanded.tokens.end());
            // Image blocks grow the prompt, so the context check must run on the
            // expanded length before any rows are staged: a rejected request
            // must never leave prompt-embedding rows behind for the next one.
            const int expanded_tokens = static_cast<int>(token_ids.size());
            if (expanded_tokens > runner_.config().max_seq_len)
            {
                error_out.http_status = 400;
                json err = {{"error", {{"message", "Prompt (" + std::to_string(expanded_tokens) + " tokens) exceeds context window (" +
                                                    std::to_string(runner_.config().max_seq_len) + " tokens). "
                                                    "Use -c <size> to increase context length."},
                                       {"type", "invalid_request_error"},
                                       {"param", "messages"}}}};
                error_out.json_body = dumpJsonForHttp(err);
                return -1;
            }
            lane.setPromptRows(std::move(expanded.rows));
        }

        int prompt_tokens = static_cast<int>(token_ids.size());
        int max_context = runner_.config().max_seq_len;

        if (prompt_tokens > max_context)
        {
            error_out.http_status = 400;
            json err = {{"error", {{"message", "Prompt (" + std::to_string(prompt_tokens) + " tokens) exceeds context window (" + std::to_string(max_context) + " tokens). "
                                                                                                                                                                "Use -c <size> to increase context length."},
                                   {"type", "invalid_request_error"},
                                   {"param", "messages"}}}};
            error_out.json_body = dumpJsonForHttp(err);
            return -1;
        }

        input_ids.assign(token_ids.begin(), token_ids.end());

        if (traceGeneratedTokensEnabled())
        {
            const auto [min_it, max_it] =
                std::minmax_element(input_ids.begin(), input_ids.end());
            LOG_INFO("[ChatCompletion/trace] setup prompt_tokens="
                     << input_ids.size()
                     << " enable_thinking=" << boolString(thinkingEnabled(request))
                     << " thinking_budget_tokens=" << request.thinking_budget_tokens
                     << " token_min=" << (min_it != input_ids.end() ? *min_it : -1)
                     << " token_max=" << (max_it != input_ids.end() ? *max_it : -1)
                     << " token_ids=[" << tokenIdPreview(input_ids) << "]");
        }

        const auto prefill_start = SteadyClock::now();
        lane.setOutputBudget(outputBudget(request.max_tokens, max_context, prompt_tokens));
        if (!lane.prefill(input_ids, {.started = [&](SteadyClock::time_point at) { if (observation) observation->prefillStarted(at); },
                .ready = [&](SteadyClock::time_point at) { if (observation) observation->prefillFinished(at); }}))
        {
            error_out.http_status = 500;
            json err = {{"error", {{"message", std::string("Prefill failed: ") + lane.lastError()}, {"type", "server_error"}}}};
            error_out.json_body = dumpJsonForHttp(err);
            return -1;
        }
        if (traceGeneratedTokensEnabled())
        {
            LOG_INFO("[ChatCompletion/trace] prefill_ms="
                     << std::fixed << std::setprecision(3)
                     << elapsedMs(prefill_start));
        }

        return prompt_tokens;
    }

    // =========================================================================
    // Non-streaming inference
    // =========================================================================

    ChatCompletionResponse ChatCompletionHandler::handleRequest(
        const ChatCompletionRequest &request, HttpRequestArrival arrival)
    try
    {
        auto observation = runtime_stats_.beginRequest(arrival);
        ChatCompletionResponse response;
        if (request.streaming_usage == StreamingUsageOutput::Include)
        {
            response.http_status = 400;
            response.json_body = dumpJsonForHttp({{"error", {
                {"message", "stream_options.include_usage requires a streaming response"},
                {"type", "invalid_request_error"}}}});
            observation.fail(response.http_status);
            return response;
        }
        // Before any work: a model whose formats do not fit together is refused the same way on both paths.
        const auto answer_tokens = AnswerTokens::of(tokenizer_, toolCallParsingEnabled(request) ? metadata_.tool_call_format : ToolCallFormat::NONE);
        // A lane owns the generation state of one attempt and retires it.
        auto lane = lane_factory_();
        ChatCompletionRequest active_request = request;
        std::vector<int32_t> input_ids;

        int prompt_tokens = setupInference(*lane, active_request, response, input_ids, &observation);
        if (prompt_tokens < 0)
        {
            observation.fail(response.http_status);
            return response;
        }

        const int max_context = runner_.config().max_seq_len;
        const bool tools_enabled = toolCallParsingEnabled(request);
        const ToolCallFormat tool_format =
            tools_enabled ? metadata_.tool_call_format : ToolCallFormat::NONE;
        const json admitted_tools =
            tools_enabled ? admittedToolDefinitions(request) : json::array();
        const bool repair_eligible =
            tools_enabled &&
            tool_format != ToolCallFormat::NONE &&
            request.token_output != CompletionTokenOutput::TextAndIds;

        std::string thinking_start_tag;
        std::string thinking_end_tag;
        if (thinkingEnabled(request) && tokenizer_.hasChatTemplate())
        {
            const auto &chat_template = tokenizer_.getChatTemplate();
            if (chat_template.isThinkingModel())
            {
                thinking_end_tag = chat_template.thinkingEndTag();
                if (chat_template.type() == ChatTemplateType::MISTRAL_V15)
                    thinking_start_tag = chat_template.thinkingStartTag();
            }
        }

        // Pre-tokenize stop-thinking prompt once if thinking budget is active
        const bool thinking_budget_requested =
            (request.thinking_budget_tokens >= 0 && thinkingEnabled(request));
        std::vector<int32_t> stop_thinking_tokens;
        if (thinking_budget_requested)
        {
            std::string stop_prompt = metadata_.stop_thinking_prompt;
            if (!stop_prompt.empty())
            {
                /*
                 * The stop-thinking text is injected into an already-active
                 * assistant generation.  It must be encoded as continuation
                 * text, not as a new sequence, or we would force BOS/EOS
                 * instead of the model-author-recommended phrase.
                 */
                auto encoded = tokenizer_.encode(
                    stop_prompt,
                    /*add_bos=*/false,
                    /*add_eos=*/false);
                stop_thinking_tokens.assign(encoded.begin(), encoded.end());
            }
            if (traceGeneratedTokensEnabled())
            {
                LOG_INFO("[ChatCompletion/trace] stop_thinking_prompt_tokens="
                         << stop_thinking_tokens.size()
                         << " token_ids=[" << tokenIdPreview(stop_thinking_tokens)
                         << "]");
            }
        }

        WrittenAnswer written;
        std::string &content = written.content, &reasoning_content = written.reasoning;
        const bool one_call = answer_tokens.tool_tag && !request.parallel_tool_calls;
        // Allocate only for an explicitly requested terminal observation. The
        // runner already publishes these IDs for ordinary text output; keeping
        // them requires no extra device transfer or speculative-state access.
        std::vector<int32_t> completion_token_ids;
        // Grow with actual output, not an untrusted max_tokens reservation:
        // requests can ask for more tokens than are available before EOS.
        int total_completion_tokens = 0;
        int attempt_completion_tokens = 0;
        // Native publication commits the complete returned batch even when
        // the HTTP consumer disconnects partway through its text deltas.
        int total_committed_tokens = 0;
        std::string finish_reason = "length";
        ToolCallParseResult tool_result;
        bool has_tool_calls = false;
        std::optional<RequestRuntimeSummary> cached_runtime_summary;

        for (int repair_attempt = 0;; ++repair_attempt)
        {
            const int effective_max_tokens = outputBudget(request.max_tokens, max_context, prompt_tokens);

            written = {};
            attempt_completion_tokens = 0;
            finish_reason = "length";

            auto splitter = answer_tokens.reasoning_close ? StreamingThinkSplitter::closedByToken(thinking_end_tag) : StreamingThinkSplitter(
                thinking_end_tag,
                tools_enabled ? toolSectionReasoningExits(tool_format) : std::vector<std::string>{},
                thinking_start_tag);
            // Without parallel calls the answer ends with its first call, as in a stream.
            std::optional<StreamingToolCallSplitter> first_call;
            if (one_call) first_call.emplace(tool_format, admitted_tools, ToolTagRecognition::Token);
            const auto append_output = [&](const StreamingThinkSplitter::SplitResult &part)
            {
                (part.field == "reasoning_content" ? reasoning_content : content) += part.text;
            };

            // Per-attempt thinking budget state
            int thinking_tokens = 0;
            bool in_thinking = true;
            bool thinking_budget_active = thinking_budget_requested;
            int stop_thinking_idx = 0;
            bool injecting_stop_thinking =
                thinking_budget_active &&
                request.thinking_budget_tokens == 0 &&
                !stop_thinking_tokens.empty();
            if (injecting_stop_thinking)
                in_thinking = false;

            bool stop_generation = false;
            while (attempt_completion_tokens < effective_max_tokens && !stop_generation)
            {
                std::vector<int32_t> step_tokens;
                bool step_complete = false;
                bool step_context_limit = false;
                bool step_forced = false;

                // Check if we're injecting stop-thinking tokens.
                if (injecting_stop_thinking &&
                    stop_thinking_idx < static_cast<int>(stop_thinking_tokens.size()))
                {
                    step_forced = true;
                    const int32_t forced_token = stop_thinking_tokens[stop_thinking_idx++];
                    const auto forced_start = SteadyClock::now();
                    GenerationResult result = lane->forceDecodeToken(forced_token);
                    if (traceGeneratedTokensEnabled())
                    {
                        LOG_INFO("[ChatCompletion/trace] forceDecodeToken token="
                                 << forced_token
                                 << " ms=" << std::fixed << std::setprecision(3)
                                 << elapsedMs(forced_start)
                                 << " success=" << boolString(result.success()));
                    }
                    if (!result.success())
                    {
                        response.http_status = 500;
                        json err = {{"error", {{"message", std::string("Forced decode failed: ") + result.error}, {"type", "server_error"}}}};
                        response.json_body = dumpJsonForHttp(err);
                        observation.fail(response.http_status);
                        return response;
                    }
                    step_tokens = result.tokens;
                    step_complete = result.is_complete;
                    if (stop_thinking_idx >= static_cast<int>(stop_thinking_tokens.size()))
                        injecting_stop_thinking = false;
                }
                else
                {
                    const int remaining = effective_max_tokens - attempt_completion_tokens;
                    const int step_budget = thinking_budget_active ? 1 : remaining;
                    const auto decode_start = SteadyClock::now();
                    GenerationResult result = lane->decodeStep(step_budget);
                    if (traceGeneratedTokensEnabled())
                    {
                        LOG_INFO("[ChatCompletion/trace] decodeStep budget="
                                 << step_budget
                                 << " ms=" << std::fixed << std::setprecision(3)
                                 << elapsedMs(decode_start)
                                 << " tokens=" << result.tokens.size()
                                 << " success=" << boolString(result.success()));
                    }

                    if (!result.success())
                    {
                        response.http_status = 500;
                        json err = {{"error", {{"message", std::string("Decode failed: ") + result.error}, {"type", "server_error"}}}};
                        response.json_body = dumpJsonForHttp(err);
                        observation.fail(response.http_status);
                        return response;
                    }

                    if (result.tokens.empty())
                    {
                        finish_reason = "stop";
                        break;
                    }

                    step_tokens = result.tokens;
                    step_complete = result.is_complete;
                    step_context_limit = result.reached_context_limit;
                }

                total_committed_tokens += static_cast<int>(step_tokens.size());
                for (size_t token_idx = 0;
                     token_idx < step_tokens.size() && attempt_completion_tokens < effective_max_tokens;
                     ++token_idx)
                {
                    int32_t next_token = step_tokens[token_idx];
                    if (request.token_output == CompletionTokenOutput::TextAndIds)
                        completion_token_ids.push_back(next_token);
                    const bool is_final_returned_token = token_idx + 1 == step_tokens.size();
                    const bool tokenizer_stop = tokenizer_.is_stop_token(next_token);
                    const bool terminal = tokenizer_stop || (step_complete && is_final_returned_token);
                    if (!terminal && !step_forced)
                        observation.modelTokenObserved();
                    // The terminal ID is necessary to distinguish an actual model
                    // EOS from a runner boundary. It is observed before filtering,
                    // but decoded only when its opt-in trace consumes the preview.
                    std::string token_text = !terminal || traceGeneratedTokensEnabled()
                        ? tokenizer_.decode_token(next_token) : std::string{};
                    traceGeneratedToken("nonstream", total_completion_tokens, next_token,
                                        token_text, step_forced,
                                        tokenizer_stop ? GeneratedTokenDisposition::StopToken
                                            : terminal ? GeneratedTokenDisposition::RunnerComplete
                                                       : GeneratedTokenDisposition::Text);
                    if (terminal)
                    {
                        attempt_completion_tokens++;
                        total_completion_tokens++;
                        finish_reason = "stop";
                        stop_generation = true;
                        break;
                    }

                    // Check thinking budget
                    if (thinking_budget_active && in_thinking)
                    {
                        if (token_text.find("</think>") != std::string::npos)
                        {
                            in_thinking = false;
                        }
                        else
                        {
                            thinking_tokens++;
                            if (thinking_tokens >= request.thinking_budget_tokens &&
                                !stop_thinking_tokens.empty())
                            {
                                // Budget exhausted. Keep the token we just sampled
                                // because decodeStep() has already made it the
                                // authoritative last token. The stop prompt begins
                                // at the next decode position through
                                // forceDecodeToken(), which preserves KV/GDN state.
                                LOG_DEBUG("[ChatCompletion] Thinking budget exhausted ("
                                          << thinking_tokens << " tokens), injecting stop-thinking prompt");
                                injecting_stop_thinking = true;
                                stop_thinking_idx = 0;
                                in_thinking = false;
                            }
                        }
                    }

                    attempt_completion_tokens++;
                    total_completion_tokens++;
                    // Such a model gets every byte of its text at once, so the token begins where the text ends now.
                    const bool tool_tag = next_token == answer_tokens.tool_tag;
                    if (tool_tag)
                        written.markToolTag(splitter.inThinking());
                    if (next_token == answer_tokens.reasoning_close && splitter.inThinking())
                        splitter.closeReasoning();
                    else
                    {
                        const auto part = splitter.process(token_text);
                        append_output(part);
                        if (first_call && part.field == "content" &&
                            std::ranges::any_of(tool_tag ? first_call->processTagToken(part.text) : first_call->process(part.text),
                                [](const auto &event) { return event.kind == ToolCallStreamEvent::Kind::ToolCall; }))
                        {
                            finish_reason = "stop";
                            stop_generation = true;
                            break;
                        }
                    }
                    if (thinking_budget_active && !thinking_end_tag.empty() &&
                        !splitter.inThinking())
                    {
                        // The reasoning budget owns only the reasoning phase.
                        // Once a model-declared close marker is complete, restore
                        // the normal captured answer window instead of leaving the
                        // whole response on one-token device transactions. A
                        // template-free caller has no delimiter evidence, so its
                        // explicit budget must remain authoritative until the
                        // forced stop sequence has been committed.
                        thinking_budget_active = false;
                    }
                }

                if (step_context_limit && !stop_generation)
                {
                    finish_reason = "length";
                    stop_generation = true;
                }
            }

            // HTTP and SSE share marker decisions, including token-split closes;
            // non-streaming only accumulates the same safe fields into one response.
            append_output(splitter.flush());

            // Parse tool calls from model output (if tools were requested)
            tool_result = ToolCallParseResult{};
            has_tool_calls = false;
            if (tools_enabled)
            {
                tool_result = parseToolCalls(content, tool_format, admitted_tools,
                    answer_tokens.tool_tag ? std::optional(written.content_tags) : std::nullopt);
                has_tool_calls = tool_result.hasToolCalls();
                if (auto mistake = has_tool_calls ? std::nullopt : written.callInReasoning())
                    tool_result.malformed_tool_calls.push_back(std::move(*mistake));
                if (has_tool_calls)
                {
                    content = tool_result.content;
                    finish_reason = "tool_calls";
                }
            }

            if (repair_eligible && !has_tool_calls &&
                tool_result.hasMalformedToolCalls() &&
                finish_reason == "stop" &&
                repair_attempt < kMaxMalformedToolCallRetries)
            {
                LOG_WARN("[ChatCompletion] Malformed tool call detected (attempt "
                         << (repair_attempt + 1) << "/" << (kMaxMalformedToolCallRetries + 1)
                         << ", error: " << tool_result.malformed_tool_calls.front().error
                         << "); feeding error back to model for self-repair");
                const auto prior_summary = lane->requestRuntimeSummary();
                active_request.messages.push_back(
                    answer_tokens.tool_tag ? written.message() : ChatMessage{"assistant", content});
                active_request.messages.push_back(ChatMessage{
                    "user", buildToolCallRepairUserMessage(tool_result.malformed_tool_calls)});
                ChatCompletionResponse retry_error;
                std::vector<int32_t> retry_input_ids;
                auto retry_lane = lane_factory_();
                const int retry_prompt_tokens =
                    setupInference(*retry_lane, active_request, retry_error, retry_input_ids, nullptr);
                if (retry_prompt_tokens >= 0)
                {
                    lane = std::move(retry_lane);
                    prompt_tokens = retry_prompt_tokens;
                    input_ids = std::move(retry_input_ids);
                    continue;
                }
                LOG_WARN("[ChatCompletion] Tool-call self-repair setup failed (HTTP "
                         << retry_error.http_status
                         << "); returning rejected model output verbatim");
                cached_runtime_summary = prior_summary;
            }
            break;
        }
        logRejectedToolCalls("ChatCompletion", tool_result.malformed_tool_calls, tool_result.tool_calls.size());

        observation.decodeFinished();
        lane->flushStageTimeline();
        // Read once after the terminal result, before RAII request cleanup.
        // Logging and the opt-in response see the same immutable outcome.
        const auto runtime_summary =
            cached_runtime_summary ? *cached_runtime_summary : lane->requestRuntimeSummary();
        logRuntimeStateSummary(runtime_summary, "non-streaming");

        // Build response metadata
        std::string request_id = generateRequestId();
        std::string model = request.model.empty() ? model_name_ : request.model;
        int64_t created = static_cast<int64_t>(std::time(nullptr));

        json message = {{"role", "assistant"}};
        if (has_tool_calls)
        {
            // Stamp all server-synthesized tool calls from this response with one
            // shared step marker so merged multi-step client histories can be split
            // back to preserve prefix-cache continuity.
            const std::string step_marker = generateToolCallStepMarker();
            size_t step_ordinal = 0;
            // Tool call response: content may be null, tool_calls array present
            message["content"] = content.empty() ? json(nullptr) : json(content);
            json tc_array = json::array();
            for (const auto &tc : tool_result.tool_calls)
            {
                if (!tc.id_from_model)
                {
                    ToolCall stamped = tc;
                    stamped.id = makeStepScopedToolCallId(step_marker, ++step_ordinal);
                    tc_array.push_back(toolCallToJson(stamped));
                }
                else
                {
                    tc_array.push_back(toolCallToJson(tc));
                }
            }
            message["tool_calls"] = tc_array;
        }
        else
        {
            message["content"] = content;
        }

        if (!reasoning_content.empty())
        {
            message["reasoning_content"] = reasoning_content;
        }

        json json_response = {
            {"id", request_id},
            {"object", "chat.completion"},
            {"created", created},
            {"model", model},
            {"system_fingerprint", "llaminar-v2"},
            {"choices", json::array({json{{"index", 0},
                                          {"message", message},
                                          {"finish_reason", finish_reason}}})},
            {"usage", {{"prompt_tokens", prompt_tokens}, {"completion_tokens", total_completion_tokens}, {"total_tokens", prompt_tokens + total_completion_tokens}, {"context_window", max_context}, {"context_used", prompt_tokens + attempt_completion_tokens},
                       {"prompt_tokens_details", {{"cached_tokens", cachedPromptTokens(runtime_summary)}}}}}};

        if (request.token_output == CompletionTokenOutput::TextAndIds)
        {
            // Preserve the tokenizer's actual prompt and the runner's ordered
            // completion, including EOS. Text framing may hide either, so
            // re-encoding the displayed answer would not be equivalent.
            json_response["token_ids"] = {
                {"prompt", input_ids}, {"completion", completion_token_ids}};
        }

        if (request.runtime_output == CompletionRuntimeOutput::Include)
        {
            json_response["runtime_summary"] = runtimeSummaryJson(runtime_summary);
            // Mutable runner state is read on the runner's owning thread.
            // This is an immutable, already-published ledger, not a request
            // reset or maintenance join. Keep it out of routine INFO logging:
            // only an explicit terminal representation pays the copy cost.
            runner_reads_([&](IOrchestrationRunner &runner) {
                json_response["runtime_summary"]["expert_optimization"] =
                    moeOptimizationStatusJson(runner.moeOptimizationStatus());
                json_response["runtime_summary"]["expert_movement"] =
                    moeMovementLedgerJson(runner.moeOptimizationMovementLedger());
                json_response["runtime_summary"]["expert_movement_topology"] =
                    moeMovementTopologyJson(runner.moeOptimizationMovementTopology());
            });
        }

        response.ok = true;
        response.http_status = 200;
        response.json_body = dumpJsonForHttp(json_response);
        observation.complete(prompt_tokens, total_committed_tokens, runtime_summary,
                             HttpRuntimeStats::Delivery::Completed);
        return response;
    }
    catch (const std::exception &e)
    {
        return handleUnhandledRequestException("non-streaming request", e.what());
    }
    catch (...)
    {
        return handleUnhandledRequestException("non-streaming request", "unknown exception");
    }

    // =========================================================================
    // Streaming inference (SSE)
    // =========================================================================

    ChatCompletionResponse ChatCompletionHandler::handleStreamingRequest(
        const ChatCompletionRequest &request,
        const StreamChunkCallback &chunk_cb, HttpRequestArrival arrival)
    try
    {
        auto observation = runtime_stats_.beginRequest(arrival);
        ChatCompletionResponse response;
        if (request.runtime_output == CompletionRuntimeOutput::Include)
        {
            // Typed callers share JSON admission; reject before touching state.
            response.http_status = 400;
            response.json_body = dumpJsonForHttp({{"error", {
                {"message", "return_runtime_summary is implemented for non-streaming responses only"},
                {"type", "invalid_request_error"}}}});
            observation.fail(response.http_status);
            return response;
        }
        if (request.token_output == CompletionTokenOutput::TextAndIds)
        {
            // Direct typed callers must obey the same admission contract as
            // JSON callers, before any request reset or GPU work is submitted.
            response.http_status = 400;
            response.json_body = dumpJsonForHttp({{"error", {
                {"message", "return_token_ids is implemented for non-streaming responses only"},
                {"type", "invalid_request_error"}}}});
            observation.fail(response.http_status);
            return response;
        }
        // Before any work: a model whose formats do not fit together is refused the same way on both paths.
        const auto answer_tokens = AnswerTokens::of(tokenizer_, toolCallParsingEnabled(request) ? metadata_.tool_call_format : ToolCallFormat::NONE);
        // A lane owns the generation state of one attempt and retires it.
        auto lane = lane_factory_();
        ChatCompletionRequest active_request = request;
        std::vector<int32_t> input_ids;

        int prompt_tokens = setupInference(*lane, active_request, response, input_ids, &observation);
        if (prompt_tokens < 0)
        {
            observation.fail(response.http_status);
            return response;
        }

        const int max_context = runner_.config().max_seq_len;

        // Generate consistent metadata for all chunks
        std::string request_id = generateRequestId();
        std::string model = request.model.empty() ? model_name_ : request.model;
        int64_t created = static_cast<int64_t>(std::time(nullptr));

        // Every chunk shares one immutable request identity. Usage is a terminal
        // observation of counts already owned by response publication; it never
        // reads live device state or changes the captured generation policy.
        auto emit_payload = [&](const json &choices, const json &usage) -> bool
        {
            json chunk = {
                {"id", request_id},
                {"object", "chat.completion.chunk"},
                {"created", created},
                {"model", model},
                {"system_fingerprint", "llaminar-v2"},
                {"choices", choices}};
            if (request.streaming_usage == StreamingUsageOutput::Include)
                chunk["usage"] = usage;

            std::string sse_line = "data: " + dumpJsonForHttp(chunk) + "\n\n";
            return chunk_cb(sse_line);
        };
        auto emit_one_chunk = [&](const json &delta, const char *finish_reason) -> bool
        {
            json choice = {{"index", 0}, {"delta", delta},
                           {"finish_reason", finish_reason ? json(finish_reason) : json(nullptr)}};
            return emit_payload(json::array({choice}), nullptr);
        };
        auto emit_chunk = [&](const json &delta, const char *finish_reason) -> bool
        {
            const bool delivered = streaming_detail::publishDeltaFragments(delta, finish_reason, emit_one_chunk);
            if (delivered && (delta.contains("content") || delta.contains("reasoning_content") ||
                              delta.contains("tool_calls")))
                observation.outputPublished();
            return delivered;
        };

        // First chunk: role announcement
        if (!emit_chunk({{"role", "assistant"}}, nullptr))
        {
            observation.fail(200, HttpRuntimeStats::Delivery::Disconnected);
            response.ok = true;
            response.http_status = 200;
            return response;
        }

        // Resolve thinking framing & stop-thinking tokens once for the request
        bool use_think_split = thinkingEnabled(request) && tokenizer_.hasChatTemplate();
        std::string thinking_start_tag;
        std::string thinking_end_tag;
        if (use_think_split)
        {
            const auto &chat_template = tokenizer_.getChatTemplate();
            if (chat_template.isThinkingModel())
            {
                thinking_end_tag = chat_template.thinkingEndTag();
                if (chat_template.type() == ChatTemplateType::MISTRAL_V15)
                    thinking_start_tag = chat_template.thinkingStartTag();
            }
            else
            {
                use_think_split = false;
            }
        }

        const bool thinking_budget_requested =
            (request.thinking_budget_tokens >= 0 && thinkingEnabled(request));
        std::vector<int32_t> stop_thinking_tokens;
        if (thinking_budget_requested)
        {
            std::string stop_prompt = metadata_.stop_thinking_prompt;
            if (!stop_prompt.empty())
            {
                /*
                 * The stop-thinking text is injected into an already-active
                 * assistant generation.  Encode it as continuation text so the
                 * whole author-recommended phrase, and only that phrase, is
                 * forced into the live decode state.
                 */
                auto encoded = tokenizer_.encode(
                    stop_prompt,
                    /*add_bos=*/false,
                    /*add_eos=*/false);
                stop_thinking_tokens.assign(encoded.begin(), encoded.end());
            }
            if (traceGeneratedTokensEnabled())
            {
                LOG_INFO("[ChatCompletion/trace] stream stop_thinking_prompt_tokens="
                         << stop_thinking_tokens.size()
                         << " token_ids=[" << tokenIdPreview(stop_thinking_tokens)
                         << "]");
            }
        }

        // Tool-call framing is incremental. Reasoning bypasses this splitter;
        // only answer content can become an executable model-native call.
        const bool has_tools = toolCallParsingEnabled(request);
        const ToolCallFormat tool_format =
            has_tools ? metadata_.tool_call_format : ToolCallFormat::NONE;
        const json admitted_tools =
            has_tools ? admittedToolDefinitions(request) : json::array();
        const bool repair_eligible =
            has_tools && tool_format != ToolCallFormat::NONE;

        int total_completion_tokens = 0;
        // Native publication commits the complete returned batch even when
        // the HTTP consumer disconnects partway through its text deltas.
        int total_committed_tokens = 0;
        std::string finish_reason = "length";
        size_t streamed_tool_call_index = 0;
        const std::string streamed_tool_step_marker = generateToolCallStepMarker();
        size_t streamed_tool_step_ordinal = 0;
        bool emitted_tool_call = false;
        const bool one_call = answer_tokens.tool_tag && !request.parallel_tool_calls;
        bool client_connected = true;
        std::optional<RequestRuntimeSummary> cached_runtime_summary;

        for (int repair_attempt = 0;; ++repair_attempt)
        {
            const int effective_max_tokens = outputBudget(request.max_tokens, max_context, prompt_tokens);

            StreamingThinkSplitter splitter;
            if (use_think_split)
            {
                splitter = answer_tokens.reasoning_close ? StreamingThinkSplitter::closedByToken(thinking_end_tag) : StreamingThinkSplitter(
                    thinking_end_tag,
                    has_tools ? toolSectionReasoningExits(tool_format) : std::vector<std::string>{},
                    thinking_start_tag);
            }
            StreamingToolCallSplitter tool_splitter(tool_format, admitted_tools,
                answer_tokens.tool_tag ? ToolTagRecognition::Token : ToolTagRecognition::Spelling);
            StreamingUtf8Text utf8_text;

            int attempt_completion_tokens = 0;
            finish_reason = "length";
            std::string attempt_streamed_content;
            WrittenAnswer written; ///< Kept only for a model whose rejected answer is shown with its tokens.
            std::string held_malformed_content;
            std::vector<MalformedToolCallDiagnostic> malformed_diagnostics;
            const bool can_hold_malformed =
                repair_eligible &&
                !emitted_tool_call &&
                repair_attempt < kMaxMalformedToolCallRetries;

            const auto flush_held_malformed = [&]() -> bool
            {
                if (held_malformed_content.empty())
                    return true;
                std::string pending = std::move(held_malformed_content);
                held_malformed_content.clear();
                if (!emit_chunk({{"content", std::move(pending)}}, nullptr))
                {
                    client_connected = false;
                    return false;
                }
                return true;
            };

            const auto emit_tool_events = [&](
                std::vector<StreamingToolCallSplitter::Event> events) -> bool
            {
                for (auto &event : events)
                {
                    if (event.kind ==
                        StreamingToolCallSplitter::Event::Kind::Content)
                    {
                        if (event.content.empty())
                            continue;
                        if (event.malformed_tool_call)
                        {
                            malformed_diagnostics.push_back(
                                std::move(*event.malformed_tool_call));
                        }
                        if (can_hold_malformed && !emitted_tool_call &&
                            !malformed_diagnostics.empty())
                        {
                            held_malformed_content += event.content;
                            continue;
                        }
                        attempt_streamed_content += event.content;
                        if (!emit_chunk({{"content", std::move(event.content)}}, nullptr))
                        {
                            client_connected = false;
                            return false;
                        }
                    }
                    else
                    {
                        if (!flush_held_malformed())
                            return false;
                        auto &call = event.tool_call;
                        if (!call.id_from_model)
                            call.id = makeStepScopedToolCallId(streamed_tool_step_marker, ++streamed_tool_step_ordinal);
                        json call_delta = toolCallToJson(call);
                        call_delta["index"] = static_cast<int>(streamed_tool_call_index++);
                        emitted_tool_call = true;
                        if (!emit_chunk({{"tool_calls", json::array({std::move(call_delta)})}}, nullptr))
                        {
                            client_connected = false;
                            return false;
                        }
                    }
                }
                return true;
            };

            const auto emit_split_output = [&](
                StreamingThinkSplitter::SplitResult part, bool tool_tag = false) -> bool
            {
                if (part.text.empty())
                    return true;
                if (answer_tokens.tool_tag)
                {
                    const bool in_reasoning = part.field == "reasoning_content";
                    if (tool_tag) written.markToolTag(in_reasoning);
                    (in_reasoning ? written.reasoning : written.content) += part.text;
                }
                if (part.field == "reasoning_content")
                {
                    if (!emit_chunk({{"reasoning_content", std::move(part.text)}}, nullptr))
                    {
                        client_connected = false;
                        return false;
                    }
                    return true;
                }
                if (!has_tools)
                {
                    if (!emit_chunk({{"content", std::move(part.text)}}, nullptr))
                    {
                        client_connected = false;
                        return false;
                    }
                    return true;
                }
                return emit_tool_events(tool_tag ? tool_splitter.processTagToken(part.text) : tool_splitter.process(part.text));
            };

            // Per-attempt thinking budget state
            int thinking_tokens = 0;
            bool thinking_budget_active = thinking_budget_requested;
            int stop_thinking_idx = 0;
            bool injecting_stop_thinking =
                thinking_budget_active &&
                request.thinking_budget_tokens == 0 &&
                !stop_thinking_tokens.empty();

            bool stop_generation = false;
            while (attempt_completion_tokens < effective_max_tokens && !stop_generation)
            {
                std::vector<int32_t> step_tokens;
                bool step_complete = false;
                bool step_context_limit = false;
                bool step_forced = false;

                // Check if we're injecting stop-thinking tokens.
                if (injecting_stop_thinking &&
                    stop_thinking_idx < static_cast<int>(stop_thinking_tokens.size()))
                {
                    step_forced = true;
                    const int32_t forced_token = stop_thinking_tokens[stop_thinking_idx++];
                    const auto forced_start = SteadyClock::now();
                    GenerationResult result = lane->forceDecodeToken(forced_token);
                    if (traceGeneratedTokensEnabled())
                    {
                        LOG_INFO("[ChatCompletion/trace] stream forceDecodeToken token="
                                 << forced_token
                                 << " ms=" << std::fixed << std::setprecision(3)
                                 << elapsedMs(forced_start)
                                 << " success=" << boolString(result.success()));
                    }
                    if (!result.success())
                    {
                        json error_data = {{"error", result.error}};
                        emit_chunk(error_data, "stop");
                        chunk_cb("data: [DONE]\n\n");
                        response.ok = false;
                        response.http_status = 500;
                        json err = {{"error", {{"message", std::string("Decode failed: ") + result.error}, {"type", "server_error"}}}};
                        response.json_body = dumpJsonForHttp(err);
                        observation.fail(response.http_status);
                        return response;
                    }
                    step_tokens = result.tokens;
                    step_complete = result.is_complete;
                    if (stop_thinking_idx >= static_cast<int>(stop_thinking_tokens.size()))
                        injecting_stop_thinking = false;
                }
                else
                {
                    const int remaining = effective_max_tokens - attempt_completion_tokens;
                    // Bound time-to-publication without falling back to eager or
                    // serial-row execution. The device controller remains the
                    // inference/state authority for each complete retained-graph
                    // window, and its resident continuation joins adjacent windows.
                    // The prompt has the first token ready; where a window may be that short, the client gets it at once.
                    const bool first_alone = total_completion_tokens == 0 && lane->servesFirstTokenAlone();
                    const int step_budget = thinking_budget_active || first_alone
                        ? 1
                        : std::min(
                              remaining,
                              ChatCompletionHandler::
                                  kStreamingPublicationWindowTokens);
                    const auto decode_start = SteadyClock::now();
                    GenerationResult result = lane->decodeStep(step_budget);
                    if (traceGeneratedTokensEnabled())
                    {
                        LOG_INFO("[ChatCompletion/trace] stream decodeStep budget="
                                 << step_budget
                                 << " ms=" << std::fixed << std::setprecision(3)
                                 << elapsedMs(decode_start)
                                 << " tokens=" << result.tokens.size()
                                 << " success=" << boolString(result.success()));
                    }

                    if (!result.success())
                    {
                        json error_data = {{"error", result.error}};
                        emit_chunk(error_data, "stop");
                        chunk_cb("data: [DONE]\n\n");
                        response.ok = false;
                        response.http_status = 500;
                        json err = {{"error", {{"message", std::string("Decode failed: ") + result.error}, {"type", "server_error"}}}};
                        response.json_body = dumpJsonForHttp(err);
                        observation.fail(response.http_status);
                        return response;
                    }

                    if (result.tokens.empty())
                    {
                        finish_reason = "stop";
                        break;
                    }

                    step_tokens = result.tokens;
                    step_complete = result.is_complete;
                    step_context_limit = result.reached_context_limit;
                }

                total_committed_tokens += static_cast<int>(step_tokens.size());
                for (size_t token_idx = 0;
                     token_idx < step_tokens.size() && attempt_completion_tokens < effective_max_tokens;
                     ++token_idx)
                {
                    int32_t next_token = step_tokens[token_idx];
                    const bool is_final_returned_token = token_idx + 1 == step_tokens.size();

                    attempt_completion_tokens++;
                    total_completion_tokens++;

                    const bool tokenizer_stop = tokenizer_.is_stop_token(next_token);
                    const bool terminal = tokenizer_stop || (step_complete && is_final_returned_token);
                    if (!terminal && !step_forced)
                        observation.modelTokenObserved();
                    // Trace the same complete committed token sequence as the
                    // nonstreaming endpoint, including the withheld terminal ID.
                    std::string token_text = !terminal || traceGeneratedTokensEnabled()
                        ? tokenizer_.decode_token(next_token) : std::string{};
                    traceGeneratedToken("stream", total_completion_tokens - 1, next_token,
                                        token_text, step_forced,
                                        tokenizer_stop ? GeneratedTokenDisposition::StopToken
                                            : terminal ? GeneratedTokenDisposition::RunnerComplete
                                                       : GeneratedTokenDisposition::Text);
                    if (terminal)
                    {
                        finish_reason = "stop";
                        stop_generation = true;
                        break;
                    }

                    // Join byte-level tokenizer fragments before either reasoning
                    // or tool framing can publish a JSON string containing them.
                    // Broken bytes before a structural token stay before it.
                    const bool closes = next_token == answer_tokens.reasoning_close && splitter.inThinking();
                    const bool tool_tag = next_token == answer_tokens.tool_tag;
                    if (!closes && !tool_tag)
                        token_text = utf8_text.process(token_text);
                    else if (!emit_split_output(splitter.process(utf8_text.finish())))
                    {
                        stop_generation = true;
                        break;
                    }

                    if (use_think_split)
                    {
                        if (closes)
                        {
                            splitter.closeReasoning();
                            token_text.clear();
                        }
                        auto split = splitter.process(token_text);
                        // Interpret closure before counting budget work. Forced
                        // control tokens are not sampled reasoning, including the
                        // last injected piece that has already ended injection.
                        if (thinking_budget_active && !step_forced && splitter.inThinking())
                        {
                            ++thinking_tokens;
                            if (thinking_tokens >= request.thinking_budget_tokens &&
                                !stop_thinking_tokens.empty())
                            {
                                LOG_DEBUG("[ChatCompletion/stream] Thinking budget exhausted ("
                                          << thinking_tokens << " tokens), injecting stop-thinking prompt");
                                injecting_stop_thinking = true;
                                stop_thinking_idx = 0;
                            }
                        }
                        if (thinking_budget_active && !splitter.inThinking())
                        {
                            // The explicit budget governs only the reasoning
                            // phase. Once the closing marker is complete, restore
                            // the normal captured publication window for answer
                            // content instead of imposing one-token transactions
                            // for the remainder of the response.
                            thinking_budget_active = false;
                        }
                        if (!split.text.empty())
                        {
                            if (!emit_split_output(std::move(split), tool_tag))
                            {
                                stop_generation = true;
                                break;
                            }
                        }

                        // Drain a buffered answer tail without declaring end-of-input.
                        // A terminal flush here would expose a split closing marker
                        // before its next tokenizer piece can complete the match.
                        if (!splitter.inThinking())
                        {
                            auto flushed = splitter.process("");
                            if (!flushed.text.empty())
                            {
                                if (!emit_split_output(std::move(flushed)))
                                {
                                    stop_generation = true;
                                    break;
                                }
                            }
                        }
                    }
                    else
                    {
                        if (!emit_split_output(
                                {"content", std::move(token_text)}, tool_tag))
                        {
                            stop_generation = true;
                            break;
                        }
                    }
                    if (one_call && emitted_tool_call)
                    {
                        stop_generation = true;
                        break;
                    }
                }
                if (step_context_limit && !stop_generation)
                {
                    finish_reason = "length";
                    stop_generation = true;
                }
            }

            if (const std::string terminal_bytes = utf8_text.finish();
                !terminal_bytes.empty() && client_connected)
            {
                emit_split_output(use_think_split
                    ? splitter.process(terminal_bytes)
                    : StreamingThinkSplitter::SplitResult{"content", terminal_bytes});
            }

            // Flush any remaining buffered thinking content
            if (use_think_split)
            {
                auto flushed = splitter.flush();
                if (!flushed.text.empty() && client_connected)
                    emit_split_output(std::move(flushed));
            }

            if (has_tools && client_connected)
                emit_tool_events(tool_splitter.flush());
            if (auto mistake = emitted_tool_call ? std::nullopt : written.callInReasoning())
                malformed_diagnostics.push_back(std::move(*mistake));

            if (can_hold_malformed && client_connected && !emitted_tool_call &&
                !malformed_diagnostics.empty() && finish_reason == "stop")
            {
                LOG_WARN("[ChatCompletion/stream] Malformed tool call detected (attempt "
                         << (repair_attempt + 1) << "/" << (kMaxMalformedToolCallRetries + 1)
                         << ", error: " << malformed_diagnostics.front().error
                         << "); feeding error back to model for self-repair");
                const auto prior_summary = lane->requestRuntimeSummary();
                const std::string failed_assistant_output =
                    attempt_streamed_content + held_malformed_content;
                active_request.messages.push_back(
                    answer_tokens.tool_tag ? written.message() : ChatMessage{"assistant", failed_assistant_output});
                active_request.messages.push_back(ChatMessage{
                    "user", buildToolCallRepairUserMessage(malformed_diagnostics)});
                ChatCompletionResponse retry_error;
                std::vector<int32_t> retry_input_ids;
                auto retry_lane = lane_factory_();
                const int retry_prompt_tokens =
                    setupInference(*retry_lane, active_request, retry_error, retry_input_ids, nullptr);
                if (retry_prompt_tokens >= 0)
                {
                    lane = std::move(retry_lane);
                    prompt_tokens = retry_prompt_tokens;
                    input_ids = std::move(retry_input_ids);
                    continue;
                }
                LOG_WARN("[ChatCompletion/stream] Tool-call self-repair setup failed (HTTP "
                         << retry_error.http_status
                         << "); flushing rejected model output verbatim");
                cached_runtime_summary = prior_summary;
            }

            if (client_connected)
                flush_held_malformed();
            logRejectedToolCalls("ChatCompletion/stream", malformed_diagnostics, streamed_tool_call_index);
            break;
        }

        observation.decodeFinished();
        lane->flushStageTimeline();
        const auto runtime_summary =
            cached_runtime_summary ? *cached_runtime_summary : lane->requestRuntimeSummary();
        logRuntimeStateSummary(runtime_summary, "streaming");

        if (!client_connected)
        {
            observation.complete(prompt_tokens, total_committed_tokens, runtime_summary,
                                 HttpRuntimeStats::Delivery::Disconnected);
            response.ok = true;
            response.http_status = 200;
            return response;
        }
        if (emitted_tool_call)
            finish_reason = "tool_calls";

        // A successful stream closes its choice, optionally publishes exact
        // terminal usage, then emits DONE once. A disconnected consumer owns no
        // further output, including when it rejects the finish or usage chunk.
        if (emit_chunk(json::object(), finish_reason.c_str()) &&
            (request.streaming_usage == StreamingUsageOutput::Omit ||
             emit_payload(json::array(), {{"prompt_tokens", prompt_tokens},
                 {"completion_tokens", total_completion_tokens},
                 {"total_tokens", prompt_tokens + total_completion_tokens},
                 {"prompt_tokens_details", {{"cached_tokens", cachedPromptTokens(runtime_summary)}}}})))
            client_connected = chunk_cb("data: [DONE]\n\n");

        observation.complete(prompt_tokens, total_committed_tokens, runtime_summary,
                             client_connected ? HttpRuntimeStats::Delivery::Completed
                                              : HttpRuntimeStats::Delivery::Disconnected);
        response.ok = true;
        response.http_status = 200;
        return response;
    }
    catch (const std::exception &e)
    {
        return handleUnhandledRequestException("streaming request", e.what());
    }
    catch (...)
    {
        return handleUnhandledRequestException("streaming request", "unknown exception");
    }

    // =========================================================================
    // Convenience: parse + execute (routes to streaming if stream=true)
    // =========================================================================

    ChatCompletionResponse ChatCompletionHandler::publishStreamingRequest(
        const ChatCompletionRequest &request,
        const StreamChunkCallback &chunk_cb, HttpRequestArrival arrival)
    {
        enum class Publication { Awaiting, Open, Closed, Disconnected };
        Publication publication = Publication::Awaiting;
        const auto publish = [&](const std::string &payload)
        {
            if (publication == Publication::Closed || publication == Publication::Disconnected)
                return false;
            if (!chunk_cb(payload))
            {
                publication = Publication::Disconnected;
                return false;
            }
            publication = payload == "data: [DONE]\n\n"
                ? Publication::Closed : Publication::Open;
            return true;
        };
        auto response = handleStreamingRequest(request, publish, arrival);
        if (!response.ok && !response.json_body.empty() &&
            publication != Publication::Closed && publication != Publication::Disconnected)
        {
            // Covers admission errors and exceptions after the role chunk.
            // Already-terminated decode failures own their original framing.
            if (publish("data: " + response.json_body + "\n\n"))
                publish("data: [DONE]\n\n");
        }
        return response;
    }

    ChatCompletionResponse ChatCompletionHandler::handleRawRequest(
        const std::string &json_body,
        const StreamChunkCallback &stream_cb)
    try
    {
        ChatCompletionResponse error;
        auto request = parseRequest(json_body, error, requestDialect());
        if (!request)
            return error;

        if (request->stream && stream_cb)
            return handleStreamingRequest(*request, stream_cb);

        return handleRequest(*request);
    }
    catch (const std::exception &e)
    {
        return handleUnhandledRequestException("raw request", e.what());
    }
    catch (...)
    {
        return handleUnhandledRequestException("raw request", "unknown exception");
    }

} // namespace llaminar2
