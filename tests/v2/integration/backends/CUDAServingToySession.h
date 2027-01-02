/**
 * @file CUDAServingToySession.h
 * @brief What the tests of serving windows on CUDA share: a small model, requests and a lower tier in memory.
 */
#pragma once

#include "CUDAServingToyModel.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "collective/PeerPushReduction.h"
#include "execution/serving/GPUServingCodecTables.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"
#include "execution/serving/GPUServingSession.h"
#include "execution/serving/ServingBodySource.h"
#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/cpu/turboquant/TurboQuantContext.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace serving_toy_model
{
using namespace llaminar2;
inline constexpr int kLayers = 2, kVocabulary = 300;

/** @param drafts With any, the model has a predictor with a page section of its own. */
inline GPUServingGeometry geometryOf(std::uint32_t seats, std::uint32_t frames, KVStorageFormat format = KVStorageFormat::FP16, std::uint32_t drafts = 0, int layers = kLayers)
{
    GPUServingGeometry g;
    g.seats = seats; g.context = 250; g.page_rows = 16; g.frames = frames;
    g.most_chunk_rows = 32; g.most_steps = 32; g.vocabulary = kVocabulary; g.reuses_prefixes = true;
    g.pages = GPUServingPages::of({.format = format, .layers = layers, .query_heads = kQueries, .kv_heads = kKeys, .head_dim = kWidth},
        16, DeviceId::cuda(0));
    g.most_drafts = drafts;
    g.hidden_width = drafts ? kHidden : 0;
    return g;
}
/** @brief Recurrent layers for the toy model; only their states are used. */
inline HybridKVCacheConfig hybrid()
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
inline GPUServingCodecParameters codecs()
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
        for (auto [to, bytes] : {std::pair{&Q_, size(kQueries)}, {&K_, size(kKeys)}, {&V_, size(kKeys)}, {&out_, size(kQueries)}, {&logits_, std::size_t(65) * kVocabulary * sizeof(float)},
                 {&pairs_, std::size_t(64) * kHidden * sizeof(float)}, {&hidden_, std::size_t(64) * kHidden * sizeof(float)}, {&predicted_, std::size_t(64) * kHidden * sizeof(float)},
                 {&predictor_logits_, std::size_t(64) * kVocabulary * sizeof(float)}})
            if (cudaMalloc(to, bytes) != cudaSuccess) throw std::runtime_error("no memory for the toy model");
        if (cudaMalloc(&seen_, sizeof(Seen)) != cudaSuccess || cudaMemset(seen_, 0, sizeof(Seen)) != cudaSuccess) throw std::runtime_error("no memory for the toy model");
    }
    ~ToyModel() override { captures_.clear(); for (float *p : {Q_, K_, V_, out_, logits_, pairs_, hidden_, predicted_, predictor_logits_}) cudaFree(p); cudaFree(seen_); }
    float *pairRows(int rows) override { return rows <= 64 ? pairs_ : nullptr; }
    /**
     * @brief The predictor has the attention of the first layer. If that is the only one of the model, and the model has no
     * recurrent part, both draw the same token, so a draft is wrong only if a KV row of the predictor is.
     */
    std::optional<ServingBody> capturePredictor(const ServingBodyRequest &r, IGPUGraphCapture &capture, std::string &error)
    {
        const auto stream = static_cast<cudaStream_t>(r.stream);
        const bool drafts = r.kind == ServingBodyRequest::Kind::Predictor;
        cudaError_t status = recordPairCheck(seen_, pairs_, r.tokens, r.positions, r.rows, r.width, stream);
        if (status == cudaSuccess) status = recordProjection(0, r.tokens, r.positions, nullptr, Q_, K_, V_, r.rows, stream);
        if (status == cudaSuccess) error = r.pages->append(0, K_, V_, stream);
        if (error.empty() && drafts) error = r.pages->attend(0, Q_, out_, stream);
        if (status == cudaSuccess && drafts) status = recordLogits(out_, 0, r.rows, predictor_logits_, kVocabulary, stream);
        if (status == cudaSuccess && drafts) status = recordHidden(r.tokens, r.positions, predicted_, r.rows, stream);
        const bool ended = capture.endCapture();
        if (status != cudaSuccess) error = cudaGetErrorString(status);
        if (!ended || !error.empty()) return std::nullopt;
        return ServingBody{&capture, drafts ? predictor_logits_ : nullptr, drafts ? predicted_ : nullptr};
    }
    Seen seen(cudaStream_t stream) const
    {
        Seen s{};
        EXPECT_EQ(cudaMemcpyAsync(&s, seen_, sizeof(s), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return s;
    }
    std::optional<ServingBody> captureServingBody(const ServingBodyRequest &r, std::string &error) override
    {
        ++bodies;
        auto &capture = captures_.emplace_back(context_.createGraphCapture(r.stream));
        const auto stream = static_cast<cudaStream_t>(r.stream);
        if (!capture->beginCapture()) { error = "no capture"; return std::nullopt; }
        if (r.kind != ServingBodyRequest::Kind::Model) return capturePredictor(r, *capture, error);
        const int layers = static_cast<int>(r.pages->binding().layers.size());
        cudaError_t status = cudaSuccess;
        for (int layer = 0; layer < layers && status == cudaSuccess && error.empty(); ++layer)
        {
            status = recordProjection(layer, r.tokens, r.positions, layer ? out_ : nullptr, Q_, K_, V_, r.rows, stream);
            if (status == cudaSuccess) error = r.pages->append(layer, K_, V_, stream);
            if (error.empty() && !(skip_attention && layer == layers - 1)) error = r.pages->attend(layer, Q_, out_, stream);
            if (status == cudaSuccess && bank && uses_states && layer == 0)
                for (std::size_t i = 0; i < 4 && status == cudaSuccess; ++i)
                    status = recordRecurrence(stateOf(i), r.pages->binding().seats, r.tokens, out_, r.rows, r.width, !r.piece && r.width > 1, stream);
            if (status == cudaSuccess && error.empty() && cards.endpoints && !launchCUDAPeerPushFP32(cards, out_, out_, nullptr, r.rows, kQueries * kWidth, nullptr, nullptr, stream))
                error = "the sum over the cards was refused";
        }
        if (status == cudaSuccess) status = recordLogits(out_, r.piece ? r.rows - 1 : 0, r.piece ? 1 : r.rows, logitsOf(r), kVocabulary, stream);
        if (status == cudaSuccess && trouble) status = recordTrouble(trouble, cards.abort, logitsOf(r), stream);
        if (status == cudaSuccess) status = recordHidden(r.tokens, r.positions, hidden_, r.rows, stream);
        if (status == cudaSuccess && !r.piece) status = recordDecoded(seen_, r.rows, stream);
        const bool ended = capture->endCapture();
        if (status != cudaSuccess) error = cudaGetErrorString(status);
        if (!ended || !error.empty()) return std::nullopt;
        if (!hosted) return ServingBody{capture.get(), logitsOf(r), hidden_};
        if (!capture->instantiate()) { error = "no graph"; return std::nullopt; }
        return ServingBody{nullptr, logitsOf(r), hidden_, false, nullptr, static_cast<std::uint32_t>(captures_.size()) - 1u, capture->computeNodeCount()};
    }
    bool launchHostedBody(const HostedServingLaunch &launch, std::string &error) override
    {
        ++launches;
        if (launches == fails_at) { error = "the toy model was told to fail"; return false; }
        if (!captures_.at(launch.body)->launch() || !launch.behind()) { error = "no launch"; return false; }
        // As the service of CPU tickets: it returns only when the GPU has reached them, or after its deadline.
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (waits_for_gpu && !abandoned && cudaStreamQuery(static_cast<cudaStream_t>(launch.stream)) == cudaErrorNotReady)
            if (std::chrono::steady_clock::now() > until) { error = "the GPU did not reach its tickets"; return false; }
        return true;
    }
    bool hosted = false;     ///< Its bodies need the host, as those of a model with experts on CPUs.
    int launches = 0;
    int fails_at = 0;        ///< This launch does not happen; zero for none.
    bool waits_for_gpu = false; ///< A launch waits for its GPU, as with CPU tickets.
    std::atomic<bool> abandoned = false;
    void abandonHostedBodies() noexcept override { abandoned = true; }
    bool uses_states = true; ///< Whether the recurrent state changes the outputs.
    int bodies = 0;
    bool skip_attention = false;
    PeerPushBinding cards{};                ///< In a group: every layer ends with a sum over its cards.
    const std::uint32_t *trouble = nullptr; ///< A device word of the test, see recordTrouble().
    const GPUServingRecurrentStateBank *bank = nullptr; ///< With it the model has recurrent state.

private:
    /** @return State @p i of the bank: a recurrence and a convolution for each of its two layers. */
    serving_drafts::TracedState stateOf(std::size_t i) const
    {
        if (!bank->traced().empty()) return bank->traced().at(i);
        const auto &span = bank->spans().at(i);
        const bool key_major = bank->layoutIdentity().front() == static_cast<std::uint64_t>(GDNRecurrenceStateLayout::KeyMajorValueContiguous);
        return i % 2 ? serving_drafts::TracedState{span.bank, nullptr, span.bytes / sizeof(float), 0, 0, 0, 0, static_cast<int>(span.bytes / sizeof(float) / 3), 3, 0}
                     : serving_drafts::TracedState{span.bank, nullptr, span.bytes / sizeof(float), 0, 4, 16, 16, 0, 0, key_major};
    }
    IWorkerGPUContext &context_;
    float *pairs_ = nullptr, *hidden_ = nullptr, *predicted_ = nullptr, *predictor_logits_ = nullptr;
    Seen *seen_ = nullptr;
    float *Q_ = nullptr, *K_ = nullptr, *V_ = nullptr, *out_ = nullptr, *logits_ = nullptr;
    /** One output has another place than several, as in a real model. */
    float *logitsOf(const ServingBodyRequest &r) const { return r.piece || r.rows == 1 ? logits_ : logits_ + kVocabulary; }
    std::vector<std::unique_ptr<IGPUGraphCapture>> captures_;
};

struct Heard { std::vector<std::int32_t> tokens; ServingFinishReason finish = ServingFinishReason::None; };
/** @brief A lower tier in ordinary memory: complete prompts, and what the slots hold. */
class MemoryTier final : public IServingLowerTier
{
public:
    MemoryTier(std::uint32_t page, bool recurrent) : recurrent(recurrent), page_(page) {}
    struct Rows
    {
        std::vector<std::int32_t> tokens;
        std::uint32_t rows = 0;
        std::vector<std::vector<std::uint8_t>> pages;
        std::map<std::uint32_t, std::vector<std::uint8_t>> states; ///< By the rows they stand behind.
        std::vector<float> logits;
    };
    std::vector<Rows> prompts;
    const bool recurrent;
    int delays = 0;             ///< Every other opening waits.
    std::uint32_t whole = 0, parts = 0, written = 0, readings = 0;

    Opening open(int seat, const ServingBatchRequest &r, Found &found, std::string &error) override
    {
        slots_[seat] = {.tokens = r.prompt, .rows = 0, .pages = {}, .states = {}, .logits = {}};
        return ++delays % 2 ? Opening::Waiting : resume(seat, found, error);
    }
    Opening resume(int seat, Found &found, std::string &) override
    {
        Rows &slot = slots_.at(seat);
        const Rows *best = nullptr;
        found = {};
        for (const auto &p : prompts)
        {
            const auto common = static_cast<std::uint32_t>(std::ranges::mismatch(p.tokens, slot.tokens).in1 - p.tokens.begin());
            const bool all = common == slot.tokens.size() && p.tokens.size() == common && p.rows == common && !p.logits.empty();
            std::uint32_t rows = all ? common : std::min({common, p.rows, static_cast<std::uint32_t>(slot.tokens.size()) - 1u}) / page_ * page_;
            if (recurrent && !all)
            {
                const auto after = p.states.upper_bound(std::min({common, p.rows, static_cast<std::uint32_t>(slot.tokens.size()) - 1u}));
                rows = after == p.states.begin() ? 0u : std::prev(after)->first;
            }
            if (rows <= found.rows) continue;
            found = {rows, all, "ram"};
            best = &p;
        }
        if (!best) return Opening::Ready;
        ++(found.whole ? whole : parts);
        slot.rows = found.rows;
        slot.pages.assign(best->pages.begin(), best->pages.begin() + (found.rows + page_ - 1) / page_);
        if (recurrent) slot.states[found.rows] = best->states.at(found.rows);
        if (found.whole) slot.logits = best->logits;
        return Opening::Ready;
    }
    std::uint32_t rows(int seat) const override { return slots_.at(seat).rows; }
    bool read(int seat, std::uint32_t first, std::uint32_t rows, ServingPageBuffer &to, bool image, bool logits, std::string &) override
    {
        const Rows &slot = slots_.at(seat);
        ++readings;
        EXPECT_LE(first + rows, slot.rows);
        std::ranges::fill(to.pages, std::uint8_t{0xa5}); // Nothing may depend on what was there before.
        for (std::uint32_t i = 0; i * page_ < rows; ++i) std::ranges::copy(slot.pages.at(first / page_ + i), to.page(i).begin());
        if (image) std::ranges::copy(slot.states.at(slot.rows), to.image.begin());
        if (logits) std::ranges::copy(slot.logits, to.logits.begin());
        return true;
    }
    bool write(int seat, std::uint32_t first, std::uint32_t rows, const ServingPageBuffer &from, std::string &) override
    {
        Rows &slot = slots_.at(seat);
        EXPECT_EQ(first % page_, 0u);
        EXPECT_LE(first, slot.rows);
        slot.pages.resize(first / page_);
        for (std::uint32_t i = 0; i * page_ < rows; ++i) slot.pages.emplace_back(from.page(i).begin(), from.page(i).end());
        slot.rows = first + rows;
        written += rows;
        return true;
    }
    void writeState(int seat, std::span<const std::uint8_t> image) override { slots_.at(seat).states[slots_.at(seat).rows].assign(image.begin(), image.end()); }
    void writeLogits(int seat, std::span<const float> logits) override { slots_.at(seat).logits.assign(logits.begin(), logits.end()); }
    void publish(int seat) override { if (slots_.at(seat).rows) prompts.push_back(slots_.at(seat)); }
    void close(int seat) override { slots_.erase(seat); }
    void poll() override {}
    void wait() override {}

private:
    const std::uint32_t page_;
    std::map<int, Rows> slots_;
};

/** @brief A request with random length, limits, sampling and penalties. */
inline ServingBatchRequest randomRequest(std::uint64_t id, std::mt19937 &random)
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
} // namespace serving_toy_model
