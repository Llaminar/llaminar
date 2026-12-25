/**
 * @file Test__CUDAServingWindowDevice.cpp
 * @brief A complete serving session on the GPU: requests, seats, pages, attention, sampling and reports.
 *
 * The model is a toy, everything around it is the production code. Each request must give the tokens that it
 * gives alone, whatever else runs, whatever seat and pages it gets and however long the windows are.
 */
#include "CUDAServingToyModel.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "execution/serving/CUDAServingWindowDevice.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"
#include "kernels/common/ServingPenaltyRules.h"
#include "kernels/cpu/turboquant/TurboQuantContext.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>

namespace
{
using namespace llaminar2;
using namespace serving_toy_model;
constexpr int kLayers = 2, kVocabulary = 300;

GPUServingGeometry geometryOf(std::uint32_t seats, std::uint32_t frames, KVStorageFormat format = KVStorageFormat::FP16)
{
    GPUServingGeometry g;
    g.seats = seats; g.context = 250; g.page_rows = 16; g.frames = frames;
    g.most_chunk_rows = 32; g.most_steps = 32; g.vocabulary = kVocabulary; g.reuses_prefixes = true;
    g.pages = GPUServingPages::of({.format = format, .layers = kLayers, .query_heads = kQueries, .kv_heads = kKeys, .head_dim = kWidth},
        16, DeviceId::cuda(0));
    return g;
}
/** @brief Recurrent layers for the toy model; only their states are used. */
HybridKVCacheConfig hybrid()
{
    HybridKVCacheConfig config;
    config.layer_types = {"gdn", "full_attention", "gdn", "full_attention"};
    config.gdn_conv_kernel_size = 4;
    config.gdn_state_size = 16;
    config.gdn_inner_size = 64;
    config.gdn_group_count = 2;
    config.gdn_time_step_rank = 4;
    config.n_heads = config.local_n_heads = 4;
    return config;
}
std::shared_ptr<PhysicalMemoryAuthority> admit(std::size_t pages, std::size_t control, std::size_t states = 0, std::size_t images = 0)
{
    PhysicalMemoryBOMBuilder gpu({.world_rank = 0, .device = DeviceId::cuda(0), .total_bytes = pages + control + states + images, .admission_available_bytes = pages + control + states + images});
    gpu.add(PhysicalMemoryOwner::KVCache, pages);
    gpu.add(PhysicalMemoryOwner::SequenceMetadata, control);
    if (states) gpu.add(PhysicalMemoryOwner::RecurrentLiveState, states);
    if (images) gpu.add(PhysicalMemoryOwner::RecurrentCheckpointState, images);
    PhysicalMemoryPlanBuilder builder;
    auto plan = builder.add(gpu.build()).build();
    return std::make_shared<PhysicalMemoryAuthority>(std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(std::move(plan)), 0);
}

GPUServingCodecParameters codecs()
{
    static const TurboQuantContext rotations(kWidth);
    return {.rope_theta = 10000.0f, .rotary_width = kWidth, .turboquant = &rotations};
}

class ToyModel final : public IServingBodySource
{
public:
    explicit ToyModel(IWorkerGPUContext &context) : context_(context)
    {
        const auto size = [](int width) { return std::size_t(64) * width * kWidth * sizeof(float); };
        for (auto [to, bytes] : {std::pair{&Q_, size(kQueries)}, {&K_, size(kKeys)}, {&V_, size(kKeys)}, {&out_, size(kQueries)}, {&logits_, std::size_t(64) * kVocabulary * sizeof(float)}})
            if (cudaMalloc(to, bytes) != cudaSuccess) throw std::runtime_error("no memory for the toy model");
    }
    ~ToyModel() override { captures_.clear(); for (float *p : {Q_, K_, V_, out_, logits_}) cudaFree(p); }
    std::optional<ServingBody> captureServingBody(const ServingBodyRequest &r, std::string &error) override
    {
        ++bodies;
        auto &capture = captures_.emplace_back(context_.createGraphCapture(r.stream));
        const auto stream = static_cast<cudaStream_t>(r.stream);
        if (!capture->beginCapture()) { error = "no capture"; return std::nullopt; }
        cudaError_t status = cudaSuccess;
        for (int layer = 0; layer < kLayers && status == cudaSuccess && error.empty(); ++layer)
        {
            status = recordProjection(layer, r.tokens, r.positions, layer ? out_ : nullptr, Q_, K_, V_, r.rows, stream);
            if (status == cudaSuccess) error = r.pages->append(layer, K_, V_, stream);
            if (error.empty() && !(skip_attention && layer == kLayers - 1)) error = r.pages->attend(layer, Q_, out_, stream);
            if (status == cudaSuccess && bank && layer == 0)
                for (const auto &span : bank->spans())
                    if (status == cudaSuccess)
                        status = recordRecurrence(span.bank, static_cast<int>(span.bytes / sizeof(float)), r.pages->binding().seats, r.tokens, out_, r.rows, r.piece, stream);
        }
        if (status == cudaSuccess) status = recordLogits(out_, r.piece ? r.rows - 1 : 0, r.piece ? 1 : r.rows, logitsOf(r), kVocabulary, stream);
        const bool ended = capture->endCapture();
        if (status != cudaSuccess) error = cudaGetErrorString(status);
        if (!ended || !error.empty()) return std::nullopt;
        return ServingBody{capture.get(), logitsOf(r)};
    }
    int bodies = 0;
    bool skip_attention = false;
    const GPUServingRecurrentStateBank *bank = nullptr; ///< With it the model has recurrent state.

private:
    IWorkerGPUContext &context_;
    float *Q_ = nullptr, *K_ = nullptr, *V_ = nullptr, *out_ = nullptr, *logits_ = nullptr;
    /** One output has another place than several, as in a real model. */
    float *logitsOf(const ServingBodyRequest &r) const { return r.piece || r.rows == 1 ? logits_ : logits_ + kVocabulary; }
    std::vector<std::unique_ptr<IGPUGraphCapture>> captures_;
};

struct Heard { std::vector<std::int32_t> tokens; ServingFinishReason finish = ServingFinishReason::None; };
/** @brief A session with a toy model. With @p checkpoints the model has recurrent state, and that many can be saved. */
struct Server
{
    ToyModel model;
    GPUServingGeometry geometry;
    std::unique_ptr<GPUServingRecurrentStateBank> bank; ///< Before the authority: prepare() fills it.
    std::shared_ptr<PhysicalMemoryAuthority> memory;
    CUDAServingWindowDevice device;
    GPUServingSession session;
    std::map<std::uint64_t, Heard> heard;
    static GPUServingGeometry recording(GPUServingGeometry g, bool logits) { g.records_logits = logits; return g; }
    std::map<std::uint64_t, std::vector<float>> logits;
    long cached = 0; ///< Prompt tokens that came from the index.
    Server(IWorkerGPUContext &context, std::uint32_t seats, std::uint32_t frames, std::uint32_t steps, KVStorageFormat format = KVStorageFormat::FP16,
           std::optional<std::uint32_t> checkpoints = {}, bool logits = false)
        : model(context), geometry(recording(geometryOf(seats, frames, format), logits)), memory(prepare(context, checkpoints)),
          device(geometry, context, memory, codecs(), model, bank.get()), session(device, 100, steps)
    {
    }
    std::shared_ptr<PhysicalMemoryAuthority> prepare(IWorkerGPUContext &context, std::optional<std::uint32_t> checkpoints)
    {
        if (!checkpoints) return admit(geometry.frameBytes(), geometry.controlBytes());
        const auto config = hybrid();
        const auto states = GPUServingRecurrentStateBank::physicalBytes(config, static_cast<int>(geometry.seats));
        geometry.state_bytes = 2 * sizeof(float) * (4 * 16 * 16 + 3 * (2 * 2 * 16 + 64));
        geometry.state_spans = static_cast<std::uint32_t>(GPUServingRecurrentStateBank::spanCount(config));
        geometry.checkpoints = *checkpoints;
        auto authority = admit(geometry.frameBytes(), geometry.controlBytes(), states, (geometry.checkpointBytes() + 255) / 256 * 256);
        bank = std::make_unique<GPUServingRecurrentStateBank>(config, static_cast<int>(geometry.seats), DeviceId::cuda(0), context.defaultStream(), authority);
        model.bank = bank.get();
        return authority;
    }
    void step()
    {
        for (auto &e : session.step())
        {
            auto &h = heard[e.id];
            h.tokens.insert(h.tokens.end(), e.tokens.begin(), e.tokens.end());
            h.finish = e.finish;
            logits[e.id].insert(logits[e.id].end(), e.logits.begin(), e.logits.end());
            if (e.finished()) cached += e.cached_prompt_tokens;
            if (e.finish == ServingFinishReason::Error) ADD_FAILURE() << e.error;
        }
    }
    void finish() { while (session.hasRunnableWork()) step(); }
};

class Test__CUDAServingWindowDevice : public testing::Test
{
protected:
    void SetUp() override { ensureNvidiaFactoryRegistered(); }
    static void onDevice(const std::function<void(IWorkerGPUContext &)> &test)
    {
        auto &context = GPUDeviceContextPool::instance().getNvidiaContext(0);
        context.submitAndWait([&] { test(context); });
    }
    static ServingBatchRequest randomRequest(std::uint64_t id, std::mt19937 &random)
    {
        ServingBatchRequest r;
        r.id = id;
        r.prompt.resize(1 + random() % 120);
        for (auto &t : r.prompt) t = random() % kVocabulary;
        r.max_new_tokens = 1 + random() % 90;
        for (int n = random() % 3; n; --n) r.stop_tokens.push_back(random() % kVocabulary);
        auto &p = r.sampling;
        p.seed = 1 + random() % 1000;
        p.temperature = random() % 3 ? 0.9f : 0.0f;
        p.top_k = std::vector<int>{0, 1, 20, 280}[random() % 4];
        p.top_p = random() % 2 ? 1.0f : 0.9f;
        if (random() % 3 == 0) { p.repetition_penalty = 1.2f; p.presence_penalty = 0.4f; p.frequency_penalty = 0.2f; }
        if (random() % 3 == 0)
        {
            p.dry_multiplier = 0.8f; p.dry_allowed_length = 1;
            p.dry_breaker_tokens = {{static_cast<int>(random() % kVocabulary)}, {static_cast<int>(random() % kVocabulary), static_cast<int>(random() % kVocabulary)}};
        }
        return r;
    }
};

TEST_F(Test__CUDAServingWindowDevice, EveryRequestGivesTheTokensItGivesAlone)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(7);
        std::vector<ServingBatchRequest> requests;
        for (std::uint64_t id = 1; id <= 60; ++id) requests.push_back(randomRequest(id, random));
        std::string error;
        std::map<std::uint64_t, Heard> alone;
        {
            Server one(context, 1, 16, 1);
            for (const auto &r : requests) { ASSERT_NE(one.session.submit(r, error), ServingSubmissionOutcome::Refused) << error; one.finish(); }
            alone = one.heard;
        }
        std::size_t distinct = 0;
        for (const auto &[id, h] : alone) { std::set<std::int32_t> seen(h.tokens.begin(), h.tokens.end()); distinct += seen.size() > 5; }
        EXPECT_GT(distinct, 20u) << "the toy model repeats itself, so it proves nothing";
        for (const auto &[seats, frames, steps] : {std::tuple{4u, 64u, 8u}, {8u, 40u, 32u}, {3u, 20u, 1u}})
        {
            Server server(context, seats, frames, steps);
            for (const auto &r : requests)
            {
                ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                if (random() % 3 == 0) server.step();
            }
            server.finish();
            for (const auto &r : requests)
            {
                EXPECT_EQ(server.heard[r.id].tokens, alone[r.id].tokens) << "request " << r.id << " with " << seats << " seats and " << frames << " pages";
                EXPECT_EQ(server.heard[r.id].finish, alone[r.id].finish);
            }
            server.session.end();
            EXPECT_EQ(server.device.freeFrames(), frames) << "pages stayed behind";
        }
    });
}

TEST_F(Test__CUDAServingWindowDevice, EveryCodecServesRequestsTogether)
{
    onDevice([](IWorkerGPUContext &context) {
        std::map<std::vector<std::int32_t>, int> texts;
        for (const auto format : {KVStorageFormat::FP32, KVStorageFormat::BF16, KVStorageFormat::Q8_1, KVStorageFormat::TQ4, KVStorageFormat::TQ8})
        {
            std::mt19937 random(23);
            std::vector<ServingBatchRequest> requests;
            for (std::uint64_t id = 1; id <= 12; ++id) requests.push_back(randomRequest(id, random));
            std::string error;
            Server one(context, 1, 16, 32, format), many(context, 5, 60, 8, format);
            for (const auto &r : requests)
            {
                ASSERT_NE(one.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                ASSERT_NE(many.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            }
            one.finish();
            many.finish();
            std::vector<std::int32_t> all;
            for (const auto &r : requests)
            {
                EXPECT_EQ(many.heard[r.id].tokens, one.heard[r.id].tokens) << KVStorageFormatName(format) << ", request " << r.id;
                all.insert(all.end(), one.heard[r.id].tokens.begin(), one.heard[r.id].tokens.end());
            }
            ++texts[all];
        }
        EXPECT_GT(texts.size(), 2u) << "the codecs seem not to be used";
    });
}

TEST_F(Test__CUDAServingWindowDevice, APromptThatStartsWithPagesOfAnotherOneGivesItsOwnTokens)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(41);
        std::vector<std::vector<int>> common(4);
        for (auto &c : common) { c.resize(110); for (auto &t : c) t = random() % kVocabulary; }
        std::vector<ServingBatchRequest> requests;
        std::size_t prompts = 0;
        for (std::uint64_t id = 1; id <= 60; ++id)
        {
            auto r = randomRequest(id, random);
            const auto &c = common[random() % common.size()];
            r.prompt.resize(1 + random() % 20);
            r.prompt.insert(r.prompt.begin(), c.begin(), c.begin() + (id % 2 ? 20 + random() % 90 : 96));
            prompts += r.prompt.size();
            requests.push_back(r);
        }
        std::string error;
        for (const auto &checkpoints : {std::optional<std::uint32_t>{}, {8u}, {1u}, {0u}})
        {
        std::map<std::uint64_t, Heard> cold;
        for (const auto &r : requests)
        {
            if (r.id % 4) continue; // Every fourth one on a new server, which cannot know its prompt.
            Server one(context, 1, 16, 32, KVStorageFormat::FP16, checkpoints);
            ASSERT_NE(one.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            one.finish();
            EXPECT_EQ(one.cached, 0);
            cold[r.id] = one.heard[r.id];
        }
        ASSERT_EQ(cold.size(), 15u);
        for (const auto &[seats, frames] : {std::pair{4u, 64u}, {6u, 34u}, {1u, 17u}})
        {
            Server server(context, seats, frames, 8, KVStorageFormat::FP16, checkpoints);
            for (const auto &r : requests)
            {
                ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                if (random() % 2) server.step();
            }
            server.finish();
            for (const auto &[id, want] : cold) EXPECT_EQ(server.heard[id].tokens, want.tokens) << "request " << id << ", " << frames << " pages";
            std::printf("%u seats, %u pages, %s: %ld of %zu prompt tokens from the index\n", seats, frames,
                checkpoints ? ("recurrent with " + std::to_string(*checkpoints) + " checkpoints").c_str() : "attention only", server.cached, prompts);
            if (!checkpoints || *checkpoints > 1) { EXPECT_GT(server.cached, 0); }
            if (checkpoints && !*checkpoints) { EXPECT_EQ(server.cached, 0) << "without a saved state nothing can be reused"; }
            server.session.end();
            EXPECT_EQ(server.device.freeFrames(), frames);
        }
        }
    });
}

TEST_F(Test__CUDAServingWindowDevice, PacedForcedAndCancelledRequestsDoNotDisturbOthers)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(9);
        std::string error;
        auto quiet = randomRequest(1, random);
        quiet.max_new_tokens = 80;
        quiet.stop_tokens.clear();
        Server alone(context, 1, 16, 32);
        ASSERT_NE(alone.session.submit(quiet, error), ServingSubmissionOutcome::Refused);
        alone.finish();
        Server server(context, 3, 48, 4);
        ASSERT_NE(server.session.submit(quiet, error), ServingSubmissionOutcome::Refused);
        auto paced = randomRequest(2, random), gone = randomRequest(3, random);
        paced.paced = true; paced.max_new_tokens = 50; paced.stop_tokens.clear(); gone.max_new_tokens = 100; gone.stop_tokens.clear();
        ASSERT_NE(server.session.submit(paced, error), ServingSubmissionOutcome::Refused);
        ASSERT_NE(server.session.submit(gone, error), ServingSubmissionOutcome::Refused);
        for (int i = 0; i < 4; ++i) server.step();
        server.session.cancel(3);
        server.session.force(2, 111);
        server.session.force(2, 112);
        server.session.grant(2, 3);
        server.finish();
        EXPECT_EQ(server.heard[1].tokens, alone.heard[1].tokens);
        EXPECT_EQ(server.heard[3].finish, ServingFinishReason::Cancelled);
        ASSERT_EQ(server.heard[2].tokens.size(), 5u);
        EXPECT_EQ(server.heard[2].tokens[0], 111);
        EXPECT_EQ(server.heard[2].tokens[1], 112);
    });
}

TEST_F(Test__CUDAServingWindowDevice, RecordedLogitsAreThoseBehindEachOutput)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(5);
        std::vector<ServingBatchRequest> requests;
        for (std::uint64_t id = 1; id <= 6; ++id)
        {
            requests.push_back(randomRequest(id, random));
            auto &r = requests.back();
            r.sampling = {};
            r.sampling.temperature = 0.0f;
            r.stop_tokens.clear();
            r.record_logits = r.record_logit_digests = true;
        }
        std::map<std::uint64_t, Heard> alone, together;
        std::map<std::uint64_t, std::vector<float>> want, got;
        const auto run = [&](const std::vector<ServingBatchRequest> &some, std::map<std::uint64_t, Heard> &heard, std::map<std::uint64_t, std::vector<float>> &logits) {
            Server server(context, 4, 4 * 16, 8, KVStorageFormat::FP16, {}, true);
            std::string error;
            for (const auto &r : some) ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            server.finish();
            heard.merge(server.heard);
            logits.merge(server.logits);
        };
        for (const auto &r : requests) run({r}, alone, want);
        run(requests, together, got);
        for (const auto &r : requests)
        {
            SCOPED_TRACE("request " + std::to_string(r.id));
            const auto &tokens = alone.at(r.id).tokens;
            ASSERT_EQ(want.at(r.id).size(), tokens.size() * kVocabulary);
            for (std::size_t i = 0; i < tokens.size(); ++i)
            {
                const auto *row = &want.at(r.id)[i * kVocabulary];
                ASSERT_EQ(std::max_element(row, row + kVocabulary) - row, tokens[i]) << "output " << i;
            }
            EXPECT_EQ(together.at(r.id).tokens, tokens);
            ASSERT_EQ(got.at(r.id).size(), want.at(r.id).size());
            EXPECT_EQ(std::memcmp(got.at(r.id).data(), want.at(r.id).data(), want.at(r.id).size() * sizeof(float)), 0);
        }
    });
}

TEST_F(Test__CUDAServingWindowDevice, AWindowIsOneGraphWithinTheLimit)
{
    onDevice([](IWorkerGPUContext &context) {
        Server small(context, 1, 16, 8), large(context, 8, 64, 8);
        EXPECT_EQ(small.model.bodies, 6) << "one request, and pieces of 2 to 32 rows";
        EXPECT_EQ(large.model.bodies, 13);
        // The bodies are alternatives: more seats add bodies, but no kernels to a step.
        EXPECT_EQ(small.device.kernels(), large.device.kernels());
        std::printf("kernels of a window around a body of %d: %zu\n", kLayers * 4 + 2, large.device.kernels());
    });
}

TEST_F(Test__CUDAServingWindowDevice, WhatCannotWorkIsRefusedWithItsReason)
{
    onDevice([](IWorkerGPUContext &context) {
        ToyModel model(context);
        const auto refused = [&](auto change, const std::string &why) {
            auto g = geometryOf(2, 32);
            change(g);
            try
            {
                CUDAServingWindowDevice device(g, context, admit(g.frameBytes() + 256, g.controlBytes()), codecs(), model, nullptr);
                ADD_FAILURE() << why;
            }
            catch (const std::exception &e) { EXPECT_NE(std::string(e.what()).find(why), std::string::npos) << e.what(); }
        };
        refused([](auto &g) { g.page_rows = 24; }, "multiple of 16");
        refused([](auto &g) { g.frames = 15; }, "one full request needs 16");
        refused([](auto &g) { g.most_chunk_rows = 48; }, "power of two");
        refused([](auto &g) { g.seats = 65; }, "1 to 64");
        refused([&](auto &) { model.skip_attention = true; }, "attention of a layer");
        Server server(context, 1, 16, 4);
        std::string error;
        ServingBatchRequest r;
        r.id = 1; r.prompt = {kVocabulary}; r.max_new_tokens = 1;
        EXPECT_EQ(server.session.submit(r, error), ServingSubmissionOutcome::Refused);
        EXPECT_NE(error.find("vocabulary"), std::string::npos) << error;
        r.prompt = {1};
        r.record_logit_digests = true;
        EXPECT_EQ(server.session.submit(r, error), ServingSubmissionOutcome::Refused);
        EXPECT_NE(error.find("does not record logits"), std::string::npos) << error;
        r.record_logit_digests = false;
        r.sampling.dry_multiplier = 1.0f;
        r.sampling.dry_breaker_tokens.assign(serving_penalty::kMaxBreakers + 1, {5});
        EXPECT_EQ(server.session.submit(r, error), ServingSubmissionOutcome::Refused);
        EXPECT_NE(error.find("breakers"), std::string::npos) << error;
    });
}
} // namespace
