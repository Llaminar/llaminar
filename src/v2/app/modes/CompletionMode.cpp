/**
 * @file CompletionMode.cpp
 * @brief Standard one-shot completion mode (default, -p "...")
 *
 * Request termination belongs to this mode; process finalization belongs to
 * the caller's MPIProcessSession. Returning first retires mode-local adapters
 * and handlers before the runner, contexts and outer session are destroyed.
 */

#include "app/modes/CompletionMode.h"
#include "app/AppContext.h"
#include "app/modes/ConsoleOutput.h"
#include "utils/Logger.h"
#include "utils/Sampler.h"
#include <iostream>
#include <climits>
#include <sstream>
#include <string>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Terminate the request channel while retaining outer MPI ownership.
         * @param ctx Active caller-owned application resources.
         * @param mode_name Diagnostic name of this request frontend.
         * @param detail Failure shared with followers before runner retirement.
         * @return Nonzero command exit; the caller's scope finalizes MPI later.
         */
        int shutdownAfterUnhandledException(AppContext &ctx, const char *mode_name, const std::string &detail)
        {
            const bool has_mpi = ctx.mpi_ctx != nullptr;
            const bool is_authority =
                ctx.runner &&
                ctx.coordinatedRequestRole() ==
                    CoordinatedRequestRole::Authority;
            const bool notify_workers =
                has_mpi && ctx.mpi_ctx->world_size() > 1 && is_authority;

            if (is_authority)
                LOG_ERROR(mode_name << " failed with unhandled exception: " << detail);

            if (ctx.runner)
            {
                if (notify_workers)
                    ctx.runner->abortMPIWorkers(detail);
                ctx.shutdownInference();
            }
            return 1;
        }
    } // namespace

    bool CompletionMode::matches(const OrchestrationConfig & /*config*/) const
    {
        // Default fallback mode — always matches
        return true;
    }

    int CompletionMode::execute(AppContext &ctx)
    try
    {
        auto &config = ctx.config;
        auto &mpi_ctx = ctx.mpi_ctx;
        auto &runner = ctx.runner;
        auto &tokenizer = ctx.tokenizer;

        const bool mpi_coordinated = mpi_ctx->world_size() > 1;
        const bool is_authority =
            ctx.coordinatedRequestRole() ==
            CoordinatedRequestRole::Authority;
        if (mpi_coordinated && !is_authority)
        {
            LOG_DEBUG("Rank " << mpi_ctx->rank()
                             << " entering MPI worker loop for completion inference");
            runner->setMPICoordinatedMode(true);
            runner->runMPIWorkerLoop();
            ctx.shutdownInference();
            return 0;
        }

        if (mpi_coordinated)
        {
            runner->setMPICoordinatedMode(true);
        }

        auto shutdownAndReturn = [&](int exit_code) -> int
        {
            if (mpi_coordinated)
            {
                runner->shutdownMPIWorkers();
            }
            ctx.shutdownInference();
            return exit_code;
        };

        // Tokenize prompt
        std::vector<int32_t> tokens;
        try
        {
            auto encoded = tokenizer->encode(config.prompt, /*add_bos=*/false, /*add_eos=*/false);
            tokens.assign(encoded.begin(), encoded.end());

            if (tokens.empty())
            {
                LOG_ERROR("Tokenization resulted in empty token sequence");
                return shutdownAndReturn(1);
            }

            LOG_DEBUG("Tokenized prompt: " << tokens.size() << " tokens");
            std::ostringstream token_ids_str;
            token_ids_str << "Token IDs: [";
            for (size_t i = 0; i < tokens.size(); ++i)
            {
                token_ids_str << tokens[i];
                if (i < tokens.size() - 1)
                    token_ids_str << ", ";
            }
            token_ids_str << "]";
            LOG_DEBUG(token_ids_str.str());
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("Error tokenizing prompt: " << e.what());
            return shutdownAndReturn(1);
        }

        // Set up sampling parameters
        SamplingParams sampling_params;
        sampling_params.temperature = config.temperature;
        sampling_params.top_k = config.top_k;
        sampling_params.top_p = config.top_p;
        sampling_params.seed = config.seed;

        LOG_DEBUG("Sampling parameters:");
        LOG_DEBUG("  temperature: " << sampling_params.temperature);
        LOG_DEBUG("  top_k: " << sampling_params.top_k);
        LOG_DEBUG("  top_p: " << sampling_params.top_p);
        LOG_DEBUG("  seed: " << sampling_params.seed);

        /*
         * Prefill seals immutable request policy into the resident GPU request
         * state.  Install sampling and tokenizer stop policy before that
         * boundary so grouped generation cannot observe stale defaults or rely
         * on the host output loop to discover an EOS after speculative state was
         * already committed.
         */
        runner->setSamplingParams(sampling_params);
        runner->setStopTokens(tokenizer->stop_tokens());

        // Run prefill
        LOG_INFO("Running prefill (" << tokens.size() << " tokens)...");

        if (!runner->prefill(tokens))
        {
            LOG_ERROR("Error: Prefill forward pass failed: " << runner->lastError());
            return shutdownAndReturn(1);
        }

        if (config.n_predict == -1)
        {
            LOG_DEBUG("Prefill complete. Generating tokens until EOS...\n");
        }
        else
        {
            LOG_DEBUG("Prefill complete. Generating " << config.n_predict << " tokens...\n");
        }

        console_output::printPromptAndResponseHeader(config.prompt);

        // Generate tokens autoregressively bounded by remaining context capacity.
        // decodeStep() may return more than one token when MTP accepts a draft,
        // so count output tokens rather than decode calls.
        const int prompt_tokens = static_cast<int>(tokens.size());
        const int remaining_context =
            config.max_seq_len > 0 ? std::max(0, config.max_seq_len - prompt_tokens) : INT_MAX;
        int max_tokens = (config.n_predict == -1)
                             ? remaining_context
                             : std::min(config.n_predict, remaining_context);
        int generated_tokens = 0;
        bool stop_generation = false;
        while (generated_tokens < max_tokens && !stop_generation)
        {
            LOG_DEBUG("[Rank " << mpi_ctx->rank() << "] Starting decode iteration " << generated_tokens);

            const int remaining_budget =
                (max_tokens == INT_MAX) ? 0 : (max_tokens - generated_tokens);
            if (remaining_budget > 0) runner->setDecodeStepBudget(DecodeStepBudget::hardLimit(remaining_budget));
            else runner->setDecodeStepTokenBudget(0);
            GenerationResult result = runner->decodeStep();
            runner->setDecodeStepTokenBudget(0);

            if (!result.success())
            {
                LOG_ERROR("\nError: Decode step failed at token "
                          << (generated_tokens + 1) << ": " << result.error);
                return shutdownAndReturn(1);
            }

            if (result.tokens.empty())
            {
                LOG_DEBUG("[Rank " << mpi_ctx->rank()
                                   << "] No token generated at iteration " << generated_tokens);
                break;
            }

            for (size_t token_idx = 0; token_idx < result.tokens.size() && generated_tokens < max_tokens; ++token_idx)
            {
                const int32_t next_token = result.tokens[token_idx];
                const bool is_final_returned_token = token_idx + 1 == result.tokens.size();
                const bool is_stop = tokenizer->is_stop_token(next_token) ||
                                     (result.is_complete && is_final_returned_token);

                LOG_DEBUG("[Rank " << mpi_ctx->rank() << "] Generated token: " << next_token);

                ++generated_tokens;

                if (!is_stop)
                {
                    std::string token_text = tokenizer->decode_token(next_token);
                    std::cout << token_text << std::flush;
                }

                if (is_stop)
                {
                    if (config.verbose_level > 0)
                    {
                        LOG_DEBUG("\nGeneration stopped: stop token " << next_token << " encountered");
                    }
                    stop_generation = true;
                    break;
                }
            }
            if (result.reached_context_limit)
            {
                stop_generation = true;
            }
        }

        std::cout << "\n"
                  << std::flush;

        // Flush accumulated GPU stage timeline for decode phase
        runner->flushStageTimeline();

        std::cout << std::endl;
        LOG_DEBUG("Generation complete.");

        return shutdownAndReturn(0);
    }
    catch (const std::exception &e)
    {
        return shutdownAfterUnhandledException(ctx, "Completion mode", e.what());
    }
    catch (...)
    {
        return shutdownAfterUnhandledException(ctx, "Completion mode", "unknown non-std exception");
    }

} // namespace llaminar2
