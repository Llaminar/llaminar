/**
 * @file Test__CUDAServingSampler.cpp
 * @brief The serving sampler follows the law of the host sampler, for each row by its own settings.
 *
 * One captured graph per number of rows serves every combination of settings. With top-k from 1 to 256 the
 * token must be the one of the host. Without that limit the host sorts equal logits in no particular order and adds
 * up to a quarter of a million rounded weights one after another, so it is no reference. There the token must be
 * the one that arithmetic in FP64 gives, with equal logits in the order of their index.
 */
#include "kernels/common/SamplingMath.h"
#include "kernels/cuda/serving/CUDAServingSampler.h"
#include "utils/Sampler.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{
using namespace llaminar2;
using namespace llaminar2::cuda::serving;
namespace law = llaminar2::sampling_math;

void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
template <class T> struct Array
{
    std::vector<T> host;
    T *device = nullptr;
    explicit Array(std::size_t n) : host(n) { check(cudaMalloc(&device, n * sizeof(T))); }
    ~Array() { cudaFree(device); }
    Array(const Array &) = delete;
    Array &operator=(const Array &) = delete;
    void up() { check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    const std::vector<T> &down() { check(cudaMemcpy(host.data(), device, host.size() * sizeof(T), cudaMemcpyDeviceToHost)); return host; }
};

/** @brief A sampler for up to kRows rows over one vocabulary. */
class Rig
{
public:
    static constexpr int kSeats = 6, kRows = 4;
    int vocabulary;
    Array<float> logits;
    Array<SeatSampling> settings{kSeats};
    Array<std::int32_t> history;
    Array<std::uint32_t> repeats;
    Array<std::uint32_t> seat{kRows}, fed{kRows};
    Array<std::int32_t> sampled{kRows};

    explicit Rig(int vocab) : vocabulary(vocab), logits(std::size_t(kRows) * vocab), history(std::size_t(kSeats) * vocab), repeats(history.host.size()),
        values_(std::size_t(kRows) * sampledShards(vocab) * kSampledCandidates), tokens_(values_.host.size()), mass_(std::size_t(kRows) * sampledShards(vocab))
    {
        check(cudaStreamCreate(&stream_));
        for (int rows = 1; rows <= kRows; ++rows)
        {
            check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            const auto status = recordSampler({logits.device, vocab, settings.device, history.device, repeats.device, seat.device, fed.device, nullptr,
                {values_.device, tokens_.device, mass_.device}, sampled.device}, rows, stream_);
            cudaGraph_t graph{};
            check(cudaStreamEndCapture(stream_, &graph));
            check(status);
            check(cudaGraphInstantiate(&graphs_[rows], graph, nullptr, nullptr, 0));
            check(cudaGraphDestroy(graph));
        }
        // What an earlier step left behind must not matter.
        check(cudaMemset(values_.device, 0x7f, values_.host.size() * sizeof(float)));
    }
    ~Rig() { for (auto &[rows, graph] : graphs_) cudaGraphExecDestroy(graph); cudaStreamDestroy(stream_); }
    std::vector<std::int32_t> draw(int rows)
    {
        seat.up(); fed.up();
        check(cudaGraphLaunch(graphs_.at(rows), stream_));
        check(cudaStreamSynchronize(stream_));
        auto all = sampled.down();
        all.resize(rows);
        return all;
    }
    double milliseconds(int rows)
    {
        seat.up(); fed.up();
        cudaEvent_t a, b;
        check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
        double best = 1e9;
        for (int i = 0; i < 20; ++i)
        {
            check(cudaEventRecord(a, stream_));
            check(cudaGraphLaunch(graphs_.at(rows), stream_));
            check(cudaEventRecord(b, stream_));
            check(cudaEventSynchronize(b));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, a, b));
            best = std::min<double>(best, ms);
        }
        cudaEventDestroy(a); cudaEventDestroy(b);
        return best;
    }

private:
    Array<float> values_;
    Array<int> tokens_;
    Array<float> mass_;
    cudaStream_t stream_{};
    std::map<int, cudaGraphExec_t> graphs_;
};

SeatSampling settingsOf(const SamplingParams &p)
{
    return {p.seed, p.temperature, p.top_p, static_cast<std::uint32_t>(p.top_k), p.repetition_penalty, p.presence_penalty, p.frequency_penalty,
        p.has_penalties() ? 1u : 0u, p.dry_multiplier != 0.0f ? 1u : 0u};
}
/** @brief Prompt and outputs of a request, as the device history and as the host sampler keep them. */
struct Spoken { std::vector<int> prompt, output; std::map<int, float> repeats; };

std::vector<float> penalizedOnHost(const float *logits, int vocabulary, const SamplingParams &p, const Spoken &spoken)
{
    std::vector<float> v(logits, logits + vocabulary);
    std::map<int, int> counts;
    for (const int t : spoken.output) ++counts[t];
    for (const int t : spoken.prompt) counts.try_emplace(t, 0);
    if (p.has_penalties())
        for (const auto &[token, count] : counts)
            if (count || p.repetition_penalty != 1.0f)
                v[token] = law::penalizedLogit(v[token], p.repetition_penalty, (count ? p.presence_penalty : 0.0f) + p.frequency_penalty * count +
                    (p.dry_multiplier != 0.0f && spoken.repeats.contains(token) ? spoken.repeats.at(token) : 0.0f));
    return v;
}
/** @return How far the draw is from the interval of @p token, relative to the whole mass; zero inside. */
double distanceFrom(int token, const std::vector<float> &logits, const SamplingParams &p, double threshold)
{
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](int a, int b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });
    if (p.top_k > 0 && p.top_k < static_cast<int>(order.size())) order.resize(p.top_k);
    std::vector<double> w;
    for (const int t : order) w.push_back(std::exp((double(logits[t]) - logits[order[0]]) / p.temperature));
    const double all = std::accumulate(w.begin(), w.end(), 0.0);
    double kept = 0;
    std::size_t end = order.size();
    if (p.top_p > 0 && p.top_p < 1)
        for (std::size_t i = 0; i < order.size(); ++i) if ((kept += w[i]) >= p.top_p * all) { end = i + 1; break; }
    if (end == order.size()) kept = all;
    double before = 0;
    for (std::size_t i = 0; i < order.size(); before += w[i++])
        if (order[i] == token)
        {
            const double draw = threshold * kept;
            return (i > end ? 1.0 : draw < before ? before - draw : draw > before + w[i] ? draw - before - w[i] : 0.0) / all;
        }
    return 1.0;
}

struct Traffic
{
    Rig &rig;
    std::mt19937 random;
    std::vector<SamplingParams> params = std::vector<SamplingParams>(Rig::kSeats);
    std::vector<Spoken> spoken = std::vector<Spoken>(Rig::kSeats);

    void fill(double sharpness, bool ties)
    {
        std::normal_distribution<float> normal(0.0f, static_cast<float>(sharpness));
        for (auto &x : rig.logits.host) x = ties ? std::round(normal(random) * 2) / 2 : normal(random);
        rig.logits.up();
        std::ranges::fill(rig.history.host, 0);
        std::ranges::fill(rig.repeats.host, 0u);
        for (int seat = 0; seat < Rig::kSeats; ++seat)
        {
            spoken[seat] = {};
            for (int i = 0; i < 200; ++i)
            {
                const int token = random() % rig.vocabulary;
                auto &word = rig.history.host[std::size_t(seat) * rig.vocabulary + token];
                if (i % 3) { spoken[seat].prompt.push_back(token); word = law::TokenPenaltyHistory::withPrompt(word); }
                else
                {
                    spoken[seat].output.push_back(token);
                    ++word;
                    if (i % 2) continue;
                    const float penalty = 0.1f * (1 + random() % 40);
                    spoken[seat].repeats[token] = penalty;
                    rig.repeats.host[std::size_t(seat) * rig.vocabulary + token] = std::bit_cast<std::uint32_t>(penalty);
                }
            }
        }
        rig.history.up();
        rig.repeats.up();
    }
    void set(int seat, const SamplingParams &p) { params[seat] = p; rig.settings.host[seat] = settingsOf(p); }
};

SamplingParams make(float temperature, int top_k, float top_p, unsigned seed, float repetition = 1, float presence = 0, float frequency = 0, float dry = 0)
{
    SamplingParams p;
    p.temperature = temperature; p.top_k = top_k; p.top_p = top_p; p.seed = seed;
    p.repetition_penalty = repetition; p.presence_penalty = presence; p.frequency_penalty = frequency; p.dry_multiplier = dry;
    return p;
}
const std::vector<SamplingParams> &laws()
{
    static const std::vector<SamplingParams> all{
        make(0, 0, 1, 1), make(1, 1, 1, 2), make(0, 0, 1, 3, 1.3f, 0.5f, 0.2f), make(0.7f, 40, 0.95f, 4), make(1, 256, 1, 5), make(1, 5, 0.5f, 6, 1.1f),
        make(1, 0, 1, 7), make(0.8f, 0, 0.95f, 8), make(1.5f, 0, 0.99f, 9), make(1, 0, 0.1f, 10, 1, 0.7f, 0.1f), make(1, 300, 1, 11), make(2, 5000, 0.9f, 12),
        make(3, 0, 1, 13), make(0, 0, 1, 14, 1, 0, 0, 0.8f), make(0.8f, 40, 0.95f, 15, 1.1f, 0.3f, 0.1f, 0.8f)};
    return all;
}

class Test__CUDAServingSampler : public testing::TestWithParam<int> {};

TEST_P(Test__CUDAServingSampler, DrawsTheTokenOfTheHostSampler)
{
    Rig rig(GetParam());
    Traffic traffic{rig, std::mt19937(5)};
    int draws = 0, as_host = 0, on_border = 0, deep = 0;
    for (const auto &[sharpness, ties] : {std::pair{1.0, false}, {4.0, false}, {2.0, true}})
    {
        traffic.fill(sharpness, ties);
        for (std::size_t first = 0; first < laws().size(); ++first)
            for (int repeat = 0; repeat < 3; ++repeat)
            {
                for (int s = 0; s < Rig::kSeats; ++s) traffic.set(s, laws()[(first + s) % laws().size()]);
                rig.settings.up();
                for (int row = 0; row < Rig::kRows; ++row)
                {
                    rig.seat.host[row] = (row * 5 + repeat) % Rig::kSeats;
                    rig.fed.host[row] = 100 + 37 * repeat + row;
                }
                const auto got = rig.draw(Rig::kRows);
                for (int row = 0; row < Rig::kRows; ++row, ++draws)
                {
                    const auto &p = traffic.params[rig.seat.host[row]];
                    const auto logits = penalizedOnHost(&rig.logits.host[std::size_t(row) * rig.vocabulary], rig.vocabulary, p, traffic.spoken[rig.seat.host[row]]);
                    if (p.is_greedy())
                    {
                        ASSERT_EQ(got[row], static_cast<int>(std::ranges::max_element(logits) - logits.begin()));
                        continue;
                    }
                    auto plain = p;
                    plain.repetition_penalty = 1; plain.presence_penalty = plain.frequency_penalty = plain.dry_multiplier = 0;
                    Sampler sampler;
                    const auto distribution = sampler.compute_distribution(logits.data(), logits.size(), plain);
                    std::vector<int> ids;
                    std::vector<float> mass;
                    for (const auto &e : distribution) { ids.push_back(e.token_id); mass.push_back(e.probability); }
                    const float threshold = law::clamp_unit_threshold(law::mtp_spec_threshold_from_seed(p.seed, rig.fed.host[row], 0));
                    const int want = law::sample_distribution_with_threshold(ids.data(), mass.data(), static_cast<int>(ids.size()), threshold);
                    deep += std::ranges::find(ids, got[row]) - ids.begin() >= kSampledCandidates;
                    if (p.top_k > 0 && p.top_k <= kSampledCandidates)
                    {
                        ASSERT_EQ(got[row], want) << "top_k " << p.top_k << " top_p " << p.top_p;
                        ++as_host;
                        continue;
                    }
                    const double distance = distanceFrom(got[row], logits, p, threshold);
                    on_border += distance > 0;
                    // A lane adds about 500 weights in FP32, each rounded to 6e-8.
                    ASSERT_LT(distance, 500 * 6e-8) << "temperature " << p.temperature << " top_k " << p.top_k << " top_p " << p.top_p << ", token " << got[row];
                }
            }
    }
    EXPECT_GT(as_host, 100);
    EXPECT_LE(on_border * 50, draws) << "rounding decides too often";
    if (rig.vocabulary > 10000) { EXPECT_GT(deep, 10) << "the search behind the best 256 tokens was not used"; }
    std::printf("vocabulary %d: %d draws, %d equal to the host, %d behind the best 256, %d decided by rounding\n", rig.vocabulary, draws, as_host, deep, on_border);
}

TEST_P(Test__CUDAServingSampler, CompanyAndRowDoNotChangeADraw)
{
    Rig rig(GetParam());
    Traffic traffic{rig, std::mt19937(9)};
    traffic.fill(1.5, false);
    for (std::size_t first = 0; first < laws().size(); ++first)
    {
        for (int s = 0; s < Rig::kSeats; ++s) traffic.set(s, laws()[(first + s) % laws().size()]);
        rig.settings.up();
        const auto original = rig.logits.host;
        for (int row = 0; row < Rig::kRows; ++row) { rig.seat.host[row] = 5 - row; rig.fed.host[row] = 900 + row; }
        const auto together = rig.draw(Rig::kRows);
        for (int row = 0; row < Rig::kRows; ++row)
        {
            std::copy_n(original.begin() + std::size_t(row) * rig.vocabulary, rig.vocabulary, rig.logits.host.begin());
            rig.logits.up();
            rig.seat.host[0] = 5 - row; rig.fed.host[0] = 900 + row;
            EXPECT_EQ(rig.draw(1)[0], together[row]) << "row " << row;
        }
        rig.logits.host = original;
        rig.logits.up();
    }
}

TEST(Test__CUDAServingSamplerCost, OfTheLargestVocabulary)
{
    Rig rig(248320);
    Traffic traffic{rig, std::mt19937(3)};
    traffic.fill(3.0, false);
    for (const auto &[name, p] : {std::pair{"greedy", make(0, 0, 1, 1)}, {"top_k 20, top_p 0.95", make(0.7f, 20, 0.95f, 2)}, {"top_k 256", make(1, 256, 1, 2)},
             {"top_p 0.95", make(0.6f, 0, 0.95f, 3)}, {"whole vocabulary", make(3, 0, 1, 13)}})
    {
        for (int s = 0; s < Rig::kSeats; ++s) traffic.set(s, p);
        rig.settings.up();
        for (int row = 0; row < Rig::kRows; ++row) { rig.seat.host[row] = row; rig.fed.host[row] = 50 + row; }
        std::printf("%-22s 1 row %.3f ms, 4 rows %.3f ms\n", name, rig.milliseconds(1), rig.milliseconds(4));
    }
}
INSTANTIATE_TEST_SUITE_P(Vocabularies, Test__CUDAServingSampler, testing::Values(300, 4096, 32001, 248320));
} // namespace
