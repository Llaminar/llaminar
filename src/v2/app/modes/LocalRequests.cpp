/**
 * @file LocalRequests.cpp
 * @brief Requests of a front end that has one user and one request at a time.
 */
#include "app/modes/LocalRequests.h"

#include "utils/Tokenizer.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    LocalRequests::LocalRequests(IOrchestrationRunner &runner) : runner_(runner)
    {
        if (!runner_.beginServingBatch(1))
            throw std::runtime_error("The runner cannot serve a request: " + runner_.lastError());
    }

    LocalRequests::~LocalRequests() { runner_.endServingBatch(); }

    ServingBatchEvent LocalRequests::run(ServingBatchRequest request, const Output &output)
    {
        const auto id = request.id = ++last_id_;
        ServingBatchEvent last;
        last.id = id;
        if (!runner_.submitServingRequest(std::move(request)))
        {
            last.finish = ServingFinishReason::Error;
            last.error = runner_.lastError();
            return last;
        }
        bool wanted = true;
        while (!last.finished())
            for (auto &event : runner_.stepServingBatch())
            {
                if (event.id != id) continue;
                std::span<const std::int32_t> tokens(event.tokens);
                if (event.finish == ServingFinishReason::Stop && !tokens.empty()) tokens = tokens.first(tokens.size() - 1);
                if (wanted && !tokens.empty() && !output(tokens))
                {
                    wanted = false;
                    runner_.cancelServingRequest(id);
                }
                last = std::move(event);
            }
        return last;
    }

    int localOutputTokens(int requested, int prompt, int context) noexcept
    {
        const int room = context > 0 ? std::max(0, context - prompt) : std::numeric_limits<int>::max();
        return requested < 0 ? room : std::min(requested, room);
    }

    std::string printLocalResponse(IOrchestrationRunner &runner, const ITokenizer &tokenizer, ServingBatchRequest request)
    {
        std::string error;
        if (request.max_new_tokens > 0)
        {
            LocalRequests requests(runner);
            const auto end = requests.run(std::move(request), [&](std::span<const std::int32_t> tokens) {
                for (const auto token : tokens) std::cout << tokenizer.decode_token(token);
                std::cout << std::flush;
                return true;
            });
            error = end.error;
            runner.flushStageTimeline();
        }
        std::cout << "\n" << std::endl;
        return error;
    }
} // namespace llaminar2
