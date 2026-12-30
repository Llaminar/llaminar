/**
 * @file ServerMode.h
 * @brief HTTP serving, connection ownership, and OpenAI-compatible discovery.
 *
 * The thread of one ServingBatchDriver owns the loaded model. It runs as many
 * requests together as the runner has seats, or one after the other.
 * Bounded generation admission leaves independent HTTP capacity for passive
 * stats and discovery during long requests. Connections retire after a complete
 * response so idle clients do not retain HTTP workers.
 */

#pragma once

#include "app/modes/IExecutionMode.h"

#include <string>
#include <functional>
#include "app/modes/ServingResponseLeasePool.h"
#include <memory>
#include <nlohmann/json.hpp>

namespace httplib
{
    class Server;
    struct Request;
    struct Response;
}

namespace llaminar2
{
    class HttpProcessStats;
    class ChatCompletionHandler;
    class ServingBatchDriver;
    struct RankExecutionPlan;
    class PhysicalMemoryPlan;
    struct OrchestrationConfig;

    /** @brief Optional access-log observer; the stats owner always counts responses first. */
    using HttpResponseObserver = std::function<void(const httplib::Request &, const httplib::Response &)>;
    /** @brief Optional full-response trace attachment, only enabled by explicit trace logging. */
    using HttpStreamObserver = std::function<void(const httplib::Request &, std::shared_ptr<std::string>)>;

    /**
     * @brief Freeze admitted topology and serving policy once, before binding HTTP.
     * @param plan Runner-owned resolved rank execution plan.
     * @param config Runner-owned resolved orchestration configuration.
     * @param world_size Exact execution communicator size.
     * @param memory Admitted PMA plan, if available to the runner.
     * @return Immutable topology, installed geometry and physical-memory bill.
     */
    nlohmann::json serverRuntimeDescription(const RankExecutionPlan &plan,
                                            const OrchestrationConfig &config, int world_size,
                                            const PhysicalMemoryPlan *memory = nullptr);

    /** @brief The chat route. Every request holds one lease of @p responses until its transport
     *         retires, including on disconnect. A failed session rejects new requests with 503. */
    void registerChatCompletionEndpoint(httplib::Server &server, ChatCompletionHandler &handler,
                                        ServingResponseLeasePool &responses, HttpStreamObserver stream_observer = {},
                                        std::function<std::string()> serving_failure = {});

    /**
     * @brief Serialize the loaded model as an OpenAI-compatible model-list response.
     *
     * The server owns exactly one loaded model instance, so discovery is a
     * stable control-plane description and never consults the inference
     * runner.  Keeping this formatter separately testable prevents clients
     * such as OpenWebUI from needing a special health-only integration.
     *
     * @param model_name Stable identifier advertised by the loaded server.
     * @param aliases Optional explicit model-id aliases advertised instead of @p model_name.
     * @return JSON body for `GET /v1/models`.
     */
    std::string openAIModelListResponse(const std::string &model_name,
                                        const std::vector<std::string> &aliases = {});

    /**
     * @brief Register immutable OpenAI-compatible model discovery on a server.
     *
     * The supplied model name is copied into the route closure, so the route
     * remains valid for the complete HTTP server lifetime without consulting
     * the live inference runner.
     *
     * @param server HTTP server that owns the route.
     * @param model_name Stable identifier for the already-admitted model.
     * @param aliases Optional explicit model-id aliases advertised on `GET /v1/models`.
     */
    void registerOpenAIModelDiscoveryEndpoint(httplib::Server &server,
                                              std::string model_name,
                                              std::vector<std::string> aliases = {});

    /**
     * @brief Enforce optional Bearer token authentication on `/v1/*` routes.
     *
     * Leaves `/health`, `/stats`, and `OPTIONS` CORS preflight open. Uses a
     * constant-time byte comparison when @p api_key is non-empty and writes an
     * OpenAI-compatible 401 JSON body on mismatch.
     *
     * @return true if the request is authorized, false if a 401 response was written.
     */
    bool authorizeOpenAIBearerRequest(const std::string &api_key,
                                      const httplib::Request &req,
                                      httplib::Response &res);

    /** @brief Produces the "inference_queue" section of /stats without visiting the runner. */
    using InferenceQueueStatsSource = std::function<nlohmann::json()>;

    /**
     * @brief The queue section of a server.
     * @param responses,driver Must outlive the returned source.
     * @param mode "continuous_batching", or "one_at_a_time" for a runner without seats.
     */
    InferenceQueueStatsSource servingQueueStats(const ServingResponseLeasePool &responses,
                                                const ServingBatchDriver &driver, std::string mode);

    /**
     * @brief Register passive server-lifetime statistics on the serving endpoint.
     * @param server HTTP owner of GET /stats.
     * @param handler Handler owning immutable completed request observations.
     * @param queue_stats Queue section; called for every GET.
     * @param model_name Immutable identity of the admitted model.
     * @param description Frozen result of serverRuntimeDescription(), copied into the route.
     * @param response_observer Optional access logger sharing the completed-response callback.
     * @param process_stats Shared periodic OS sampler; omitted selects one default sampler.
     */
    void registerRuntimeStatsEndpoint(httplib::Server &server,
                                      ChatCompletionHandler &handler,
                                      InferenceQueueStatsSource queue_stats,
                                      std::string model_name,
                                      nlohmann::json description,
                                      HttpResponseObserver response_observer = {},
                                      std::shared_ptr<HttpProcessStats> process_stats = {});

    /**
     * @brief Size the HTTP pool for the admitted responses and two control requests.
     *
     * Queued generations therefore cannot occupy every stats/discovery worker.
     * Connections end only after their complete response.
     * @param server Server configured before listening.
     * @param workers servingHttpWorkerCount() of the admitted capacity.
     * @param body_limit Largest request body in bytes. A longer one gets 413 before it is parsed.
     */
    void configureInferenceHttpServer(httplib::Server &server, std::size_t workers,
                                      std::size_t body_limit = std::size_t{16} << 20);

    /**
     * @brief Largest chat request that a server reads.
     *
     * A request may carry much more text than its prompt, such as tool schemas and old
     * reasoning that the template drops, so the limit is far above what the context holds.
     */
    std::size_t chatRequestBodyLimit(int context_tokens, bool images);

    /**
     * @brief Run the bound listener and HTTP pool within the rank's admitted CPU partition.
     * @param server Server with an already-bound listening socket and registered routes.
     * @return The native listener's result after all HTTP workers have retired.
     *
     * The inference thread keeps its compute placement. On return or
     * exception the calling thread regains its exact pre-listen affinity.
     */
    bool listenInferenceHttpServer(httplib::Server &server);

    /** @brief Own the public HTTP lifetime of one admitted inference runner. */
    class ServerMode : public IExecutionMode
    {
    public:
        /** @brief Return the stable execution-mode name. @return "server". */
        const char *name() const override { return "server"; }
        /**
         * @brief Report whether the admitted configuration selects serving.
         * @param config Validated orchestration intent.
         * @return Whether the server execution mode was requested.
         */
        bool matches(const OrchestrationConfig &config) const override;
        /**
         * @brief Serve requests until shutdown, retiring the runner before MPI.
         * @param ctx Caller-owned application and admitted runner resources.
         * @return Zero for clean shutdown or nonzero for fatal serving failure.
         */
        int execute(AppContext &ctx) override;
    };

} // namespace llaminar2
