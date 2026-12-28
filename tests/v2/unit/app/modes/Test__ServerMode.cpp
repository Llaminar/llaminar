/**
 * @file Test__ServerMode.cpp
 * @brief Model-free proofs of HTTP discovery and serialized connection ownership.
 *
 * Real loopback clients exercise the production server configuration without
 * loading a model. An idle keep-alive client must not capture the sole worker,
 * and SSE must retain its connection only until the complete stream is sent.
 * Model work retains one dedicated thread while control requests remain independent.
 * Retirement must destroy a request-side image owner before the runner resets
 * the device, including a rejected attempt with a live HTTP handler lease.
 */
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "app/AppContext.h"
#include "app/modes/ChatCompletionHandler.h"
#include "app/modes/ServerMode.h"
#include "mocks/MockOrchestrationRunner.h"
#include "mocks/MockTokenizer.h"
#include "httplib.h"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

using namespace llaminar2;

namespace
{
    /** @brief Model-free stand-in for an encoder that owns PMA-tracked device resources. */
    class RetirementImageEncoder final : public multimodal::IPromptImageEncoder
    {
        const std::string placeholder_{"<image>"};
    public:
        /** @return Unused model placeholder for the constructed HTTP handler. */
        const std::string &placeholderText() const noexcept override { return placeholder_; }
        /** @return Unused model token for the constructed HTTP handler. */
        std::int32_t placeholderToken() const noexcept override { return 314; }
        /** @return One request image admission. */
        int maxImagesPerRequest() const noexcept override { return 1; }
        /** @brief This construction/retirement proof never expands an image. */
        multimodal::ExpandedPrompt expand(const std::vector<std::int32_t> &,
            const std::vector<std::vector<std::uint8_t>> &) const override
        {
            throw std::logic_error("Vision retirement fixture does not admit image work");
        }
    };

    /** @brief Stop and join a pre-bound HTTP listener on every test exit. */
    class ScopedHttpListener
    {
    public:
        /** @brief Start listening on the server's already-bound loopback socket. */
        explicit ScopedHttpListener(httplib::Server &server)
            : server_(server), thread_([&server] { listenInferenceHttpServer(server); }) {}

        /** @brief Stop accepting work and join before route captures are destroyed. */
        ~ScopedHttpListener()
        {
            server_.stop();
            thread_.join();
        }

    private:
        httplib::Server &server_;
        std::thread thread_;
    };

    /**
     * @brief Prove a completed response releases the only worker to another client.
     * @param streaming Exercise a chunked SSE response instead of a fixed body.
     *
     * The first client deliberately requests keep-alive and remains alive while
     * a second client calls the server. The read bound is a deadlock detector,
     * not an inference performance threshold: neither route performs model work.
     */
    void expectCompletedConnectionReleasesWorker(bool streaming)
    {
        httplib::Server server;
        configureInferenceHttpServer(server, 1);
        server.Get("/response", [streaming](const httplib::Request &, httplib::Response &response) {
            if (streaming)
            {
                response.set_chunked_content_provider(
                    "text/event-stream", [](size_t, httplib::DataSink &sink) {
                        const std::string body = "data: ready\n\ndata: [DONE]\n\n";
                        if (!sink.write(body.data(), body.size()))
                            return false;
                        sink.done();
                        return true;
                    });
            }
            else
                response.set_content("ready", "text/plain");
        });
        server.Get("/probe", [](const httplib::Request &, httplib::Response &response) {
            response.set_content("available", "text/plain");
        });
        const int port = server.bind_to_any_port("127.0.0.1");
        ASSERT_GT(port, 0);
        ScopedHttpListener listener(server);

        httplib::Client idle_client("127.0.0.1", port);
        idle_client.set_keep_alive(true);
        idle_client.set_read_timeout(std::chrono::seconds(1));
        const auto first = idle_client.Get("/response");
        ASSERT_TRUE(first);
        EXPECT_EQ(first->status, 200);
        EXPECT_EQ(first->get_header_value("Connection"), "close");
        EXPECT_EQ(first->body, streaming ? "data: ready\n\ndata: [DONE]\n\n" : "ready");

        httplib::Client next_client("127.0.0.1", port);
        next_client.set_read_timeout(std::chrono::seconds(1));
        const auto second = next_client.Get("/probe");
        // Release the intentionally idle connection even on the red path, so
        // listener teardown never waits for the library's five-second timeout.
        idle_client.stop();
        ASSERT_TRUE(second) << "A completed connection retained the sole HTTP worker";
        EXPECT_EQ(second->status, 200);
        EXPECT_EQ(second->body, "available");
    }
}

/** @test Retire the exact production handler lease before requesting model-device reset. */
TEST(Test__ServerMode, ImageEncoderRetiresBeforeExclusiveRunnerShutdown)
{
    auto runner = std::make_unique<testing::StrictMock<llaminar2::test::MockOrchestrationRunner>>();
    auto tokenizer = std::make_shared<testing::NiceMock<llaminar2::test::MockTokenizer>>();
    AppContext ctx{.runner = std::move(runner), .tokenizer = std::move(tokenizer),
                   .image_encoder = std::make_shared<RetirementImageEncoder>()};
    const std::weak_ptr<const multimodal::IPromptImageEncoder> tracked = ctx.image_encoder;
    auto &mock = static_cast<llaminar2::test::MockOrchestrationRunner &>(*ctx.runner);
    {
        ChatCompletionHandler handler(*ctx.runner, *ctx.tokenizer, "vision-fixture", ctx.image_encoder);
        EXPECT_THROW(ctx.shutdownInference(), std::logic_error);
        EXPECT_FALSE(tracked.expired());
    }
    EXPECT_CALL(mock, shutdown()).WillOnce([&] { EXPECT_TRUE(tracked.expired()); });
    ctx.shutdownInference();
    EXPECT_FALSE(ctx.image_encoder);
    EXPECT_TRUE(ctx.runner); // terminal metrics still have a live object
}

/**
 * @test Small SSE writes must not wait for an ACK of the previous chunk.
 *
 * Inspect the accepted endpoint, not the client or a flag in the HTTP library.
 * Use the bound production listener before starting any worker so the test is
 * the only acceptor. A latency threshold would depend on the peer's ACK policy.
 */
TEST(Test__ServerMode, StreamingConnectionDisablesNagle)
{
    httplib::Server server;
    configureInferenceHttpServer(server, 1);
    socket_t listener = INVALID_SOCKET;
    server.set_socket_options([&](socket_t socket) {
        httplib::default_socket_options(socket);
        listener = socket;
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    const httplib::detail::scope_exit close_listener([&] { httplib::detail::close_socket(listener); });
    const socket_t client = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    ASSERT_NE(client, INVALID_SOCKET);
    const httplib::detail::scope_exit close_client([&] { httplib::detail::close_socket(client); });
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::connect(client, reinterpret_cast<const sockaddr *>(&address), sizeof(address)), 0);
    const socket_t accepted = ::accept(listener, nullptr, nullptr);
    ASSERT_NE(accepted, INVALID_SOCKET);
    const httplib::detail::scope_exit close_accepted([&] { httplib::detail::close_socket(accepted); });
    int enabled = 0;
    socklen_t size = sizeof(enabled);
    ASSERT_EQ(::getsockopt(accepted, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<char *>(&enabled), &size), 0);
    EXPECT_EQ(enabled, 1);
}

/** @brief An idle non-streaming client cannot retain the only worker. */
TEST(Test__ServerMode, HTTPConnection_ReleasesWorkerAfterOrdinaryResponse)
{
    expectCompletedConnectionReleasesWorker(false);
}

/** @brief Complete SSE data is sent before releasing the worker and connection. */
TEST(Test__ServerMode, HTTPConnection_ReleasesWorkerAfterStreamingResponse)
{
    expectCompletedConnectionReleasesWorker(true);
}

/**
 * @brief Model discovery advertises the one admitted model using the OpenAI schema.
 *
 * OpenWebUI calls this endpoint before presenting a selectable connection.
 * The payload must therefore use the standard list/model shape without
 * reaching into a live runner or allocating model state.
 */
TEST(Test__ServerMode, OpenAIModelListResponse_AdvertisesLoadedModel)
{
    EXPECT_EQ(
        openAIModelListResponse("Qwen3.5-122B-A10B-UD-Q8_K_XL"),
        R"({"data":[{"created":0,"id":"Qwen3.5-122B-A10B-UD-Q8_K_XL","object":"model","owned_by":"llaminar"}],"object":"list"})");
    EXPECT_EQ(
        openAIModelListResponse("DeepSeek-V4-00001", {"DeepSeek-V4-Flash", "DeepSeek-V4-Flash-Vision-Exp"}),
        R"({"data":[{"created":0,"id":"DeepSeek-V4-Flash","object":"model","owned_by":"llaminar"},{"created":0,"id":"DeepSeek-V4-Flash-Vision-Exp","object":"model","owned_by":"llaminar"}],"object":"list"})");
}

/**
 * @brief Registered model discovery returns the OpenAI payload over HTTP.
 *
 * This guards the actual route registration that OpenWebUI exercises.  A
 * formatter-only test would not catch the regression where the server omitted
 * the GET handler and responded with 404.
 */
TEST(Test__ServerMode, OpenAIModelDiscoveryRoute_ReturnsLoadedModel)
{
    httplib::Server server;
    registerOpenAIModelDiscoveryEndpoint(server, "Qwen3.5-122B-A10B-UD-Q8_K_XL");

    const int port = server.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread serving_thread([&server] { server.listen_after_bind(); });

    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(std::chrono::seconds(2));
    const auto response = client.Get("/v1/models");

    server.stop();
    serving_thread.join();

    ASSERT_TRUE(response);
    EXPECT_EQ(response->status, 200);
    EXPECT_EQ(response->get_header_value("Content-Type"), "application/json");
    EXPECT_EQ(
        response->body,
        R"({"data":[{"created":0,"id":"Qwen3.5-122B-A10B-UD-Q8_K_XL","object":"model","owned_by":"llaminar"}],"object":"list"})");
}

TEST(Test__ServerMode, OpenAIBearerAuth_EnforcesOnlyOnV1NonOptions)
{
    httplib::Server server;
    server.set_pre_routing_handler([](const httplib::Request &req, httplib::Response &res) {
        return authorizeOpenAIBearerRequest("s3cr3t", req, res)
                   ? httplib::Server::HandlerResponse::Unhandled
                   : httplib::Server::HandlerResponse::Handled;
    });
    server.Get("/health", [](const httplib::Request &, httplib::Response &res) { res.set_content("ok", "text/plain"); });
    server.Options("/v1/models", [](const httplib::Request &, httplib::Response &res) { res.status = 204; });
    registerOpenAIModelDiscoveryEndpoint(server, "loaded", {"DeepSeek-V4-Flash"});

    const int port = server.bind_to_any_port("127.0.0.1");
    ASSERT_GT(port, 0);
    std::thread serving_thread([&server] { server.listen_after_bind(); });

    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(std::chrono::seconds(2));

    const auto health = client.Get("/health");
    const auto preflight = client.Options("/v1/models");
    const auto missing = client.Get("/v1/models");
    const auto wrong = client.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer nope"}});
    const auto valid = client.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer s3cr3t"}});

    server.stop();
    serving_thread.join();

    ASSERT_TRUE(health && preflight && missing && wrong && valid);
    EXPECT_EQ(health->status, 200);
    EXPECT_EQ(preflight->status, 204);
    EXPECT_EQ(missing->status, 401);
    EXPECT_EQ(wrong->status, 401);
    EXPECT_EQ(valid->status, 200);
    EXPECT_EQ(
        valid->body,
        R"({"data":[{"created":0,"id":"DeepSeek-V4-Flash","object":"model","owned_by":"llaminar"}],"object":"list"})");
}

