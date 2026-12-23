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
#include "app/modes/LocalRequests.h"
#include "utils/Logger.h"
#include "utils/Sampler.h"
#include <sstream>
#include <stdexcept>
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

        ServingBatchRequest request;
        request.prompt.assign(tokens.begin(), tokens.end());
        request.max_new_tokens = localOutputTokens(config.n_predict, static_cast<int>(tokens.size()), config.max_seq_len);
        request.sampling = sampling_params;
        const auto stops = tokenizer->stop_tokens();
        request.stop_tokens.assign(stops.begin(), stops.end());

        LOG_INFO("Running prefill (" << tokens.size() << " tokens)...");
        console_output::printPromptAndResponseHeader(config.prompt);
        if (const auto error = printLocalResponse(*runner, *tokenizer, std::move(request)); !error.empty())
            throw std::runtime_error(error); // Followers can be inside a command. They are not asked to leave in order.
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
