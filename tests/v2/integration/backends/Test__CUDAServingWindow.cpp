/**
 * @file Test__CUDAServingWindow.cpp
 * @brief The serving rules in a captured loop on the device give the bytes of the same rules on the host.
 *
 * One graph is captured before the first request and serves all of them. After every window the complete
 * state is compared: seats, tokens, page tables, frame records, free list, the last step and all frames.
 */
#include "kernels/common/SamplingMath.h"
#include "utils/Sampler.h"
#include "CUDAServingWindowProof.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/cuda/CUDAGraphCapture.h"

#include <bit>
#include <span>
#include <gtest/gtest.h>

#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace llaminar2;
using namespace llaminar2::serving_pages;
using namespace llaminar2::cuda::serving;
using namespace serving_window_proof;

void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }

/** @brief The same array on both sides. */
template <class T> struct Pair
{
    std::vector<T> host;
    T *device = nullptr;
    explicit Pair(std::size_t n) : host(n)
    {
        std::memset(static_cast<void *>(host.data()), 0, n * sizeof(T));
        check(cudaMalloc(&device, n * sizeof(T)));
    }
    ~Pair() { cudaFree(device); }
    Pair(const Pair &) = delete;
    Pair &operator=(const Pair &) = delete;
    void upload(cudaStream_t s, std::size_t first = 0, std::size_t count = ~std::size_t{0})
    {
        count = std::min(count, host.size() - first);
        check(cudaMemcpyAsync(device + first, host.data() + first, count * sizeof(T), cudaMemcpyHostToDevice, s));
        check(cudaStreamSynchronize(s));
    }
    std::vector<T> read(cudaStream_t s) const
    {
        std::vector<T> v(host.size());
        check(cudaMemcpyAsync(v.data(), device, v.size() * sizeof(T), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        return v;
    }
    bool equal(cudaStream_t s) const { return std::memcmp(read(s).data(), host.data(), host.size() * sizeof(T)) == 0; }
};

constexpr int kVocabulary = 97;
struct Request
{
    std::vector<std::int32_t> prompt;
    std::uint32_t max_output;
    std::vector<std::int32_t> stop;
    bool counts = false;
    serving_penalty::DrySettings dry{};
};
/** @return The DRY penalties that the host sampler gives after @p outputs, as the device table keeps them. */
std::vector<std::uint32_t> repeatsOnHost(const serving_penalty::DrySettings &d, std::span<const std::int32_t> outputs)
{
    SamplingParams p;
    p.dry_multiplier = d.multiplier; p.dry_base = d.base; p.dry_allowed_length = d.allowed; p.dry_penalty_last_n = d.last_n;
    Sampler sampler(1);
    std::vector<std::string> names;
    for (std::uint32_t b = 0; b < d.breakers; ++b) names.push_back(std::to_string(b));
    sampler.initDryBreakers(names, [&](const std::string &name) {
        const int b = std::stoi(name);
        return std::vector<int>(d.token + (b ? d.end[b - 1] : 0), d.token + d.end[b]);
    });
    for (const auto token : outputs) sampler.record_token(token);
    std::vector<std::uint32_t> table(kVocabulary, 0u);
    for (const auto &entry : sampler.compute_penalty_map(p, kVocabulary)) table[entry.token_id] = std::bit_cast<std::uint32_t>(entry.penalty);
    return table;
}

/** @brief A session on the device and its replay on the host. */
class Session
{
public:
    explicit Session(IWorkerGPUContext &context) : context_(context), stream_(static_cast<cudaStream_t>(context.defaultStream()))
    {
        std::iota(free_.host.begin(), free_.host.end(), 0u);
        std::shuffle(free_.host.begin(), free_.host.end(), std::mt19937(5));
        const auto stateOf = [&](auto side) {
            return State{side(seats), side(tokens), {side(records_), side(free_), side(table_), side(rows_), kFrames, kSeats,
                kContext / kPageRows, kPageRows, kFrames, 0, 0}, kSeats, kContext, kMostRows, kMaxBodyRows, side(history_), kVocabulary};
        };
        state = stateOf([](auto &p) { return p.host.data(); });
        state_.host[0] = stateOf([](auto &p) { return p.device; });
        for (std::uint32_t i = 0; i < kSectionCount; ++i) sections_.host[i] = sectionAt(i);
        for (auto upload : std::vector<std::function<void()>>{[&] { seats.upload(stream_); }, [&] { tokens.upload(stream_); },
                 [&] { records_.upload(stream_); }, [&] { free_.upload(stream_); }, [&] { table_.upload(stream_); }, [&] { rows_.upload(stream_); },
                 [&] { state_.upload(stream_); }, [&] { frames_.upload(stream_); }, [&] { window_.upload(stream_); }, [&] { faults_.upload(stream_); },
                 [&] { sections_.upload(stream_); }, [&] { sampled_.upload(stream_); }, [&] { history_.upload(stream_); },
                 [&] { penalties_.upload(stream_); }}) upload();
        capture();
    }
    Pair<Seat> seats{kSeats};
    Pair<std::int32_t> tokens{kSeats * tokenStride(kContext)};
    State state{};
    std::vector<Command> commands;

    void admit(std::uint32_t seat, std::uint64_t id, const Request &r, std::uint32_t permitted)
    {
        std::copy(r.prompt.begin(), r.prompt.end(), tokens.host.begin() + seat * tokenStride(kContext));
        tokens.upload(stream_, seat * tokenStride(kContext), r.prompt.size());
        Command c{};
        c.kind = Command::Kind::Admit;
        c.seat = seat;
        c.id = c.request.id = id;
        c.request.order = ++order_;
        c.request.prompt_tokens = r.prompt.size();
        c.request.max_output = r.max_output;
        c.request.permitted = permitted;
        c.request.stop_count = r.stop.size();
        std::copy(r.stop.begin(), r.stop.end(), c.request.stop);
        c.request.finds_repeats = r.dry.enabled();
        c.request.counts_outputs = r.counts || r.dry.enabled();
        commands.push_back(c);
        dry_.host[seat] = r.dry;
        dry_.upload(stream_);
        check(resetSeatPenalties(binding_, history_.device, tokens.device + seat * tokenStride(kContext), kVocabulary, static_cast<int>(seat),
            static_cast<int>(r.prompt.size()), static_cast<int>(r.prompt.size()), stream_));
        const auto counts = history_.host.begin() + seat * kVocabulary;
        std::fill_n(counts, kVocabulary, 0);
        for (const auto token : r.prompt) counts[token] = sampling_math::TokenPenaltyHistory::withPrompt(counts[token]);
        std::fill_n(penalties_.host.begin() + seat * kVocabulary, kVocabulary, 0u);
    }
    void command(Command::Kind kind, std::uint32_t seat, std::uint64_t id, std::uint32_t outputs = 0)
    {
        Command c{};
        c.kind = kind; c.seat = seat; c.id = id; c.outputs = outputs;
        commands.push_back(c);
    }
    /** @brief Write the next outputs of a request on both sides, as a client that chooses them itself. */
    void force(std::uint32_t seat, std::uint64_t id, std::uint32_t count, std::mt19937 &random)
    {
        const std::uint32_t first = state.seats[seat].tokens, end = std::min(first + count, tokenStride(kContext));
        for (std::uint32_t at = first; at < end; ++at) tokens.host[seat * tokenStride(kContext) + at] = random() % 97;
        if (end > first) tokens.upload(stream_, seat * tokenStride(kContext) + first, end - first);
        forced += end > first;
        command(Command::Kind::Force, seat, id, end);
    }
    /** @brief One launch, and the same on the host. @return Commands that came too late. */
    std::uint32_t window(std::uint32_t steps)
    {
        std::copy(commands.begin(), commands.end(), commands_.host.begin());
        commands_.upload(stream_);
        order.host[0] = {steps, static_cast<std::uint32_t>(commands.size()), 0, 0, commands_.device};
        order.upload(stream_);
        if (!graph_->launch()) throw std::runtime_error("the window did not launch");

        std::uint32_t late = 0;
        for (const auto &c : commands) late += !apply(state, c);
        commands.clear();
        order.host[0].late = late;
        Window &w = window_.host[0];
        openWindow(w, steps);
        const Toy toy{&state, &w, frames_.host.data(), sampled_.host.data(), nullptr, {}};
        while (w.healthy && !w.complete)
        {
            const bool opens = !w.in_step;
            next(state, w);
            if (w.rows)
            {
                decoded_together += w.decoding && w.rows > 1;
                ++bodies[w.body];
                if (w.decoding) for (std::uint32_t i = 0; i < w.rows; ++i) sampled_.host[i] = feed(toy, w.seat[i], w.position[i], 1);
                else sampled_.host[0] = feed(toy, w.seat[0], w.position[0], w.rows);
            }
            held += opens ? w.step.held : 0;
            after(state, w, sampled_.host.data());
            for (std::uint32_t i = 0; i < w.repeats; ++i)
            {
                const std::uint32_t seat = w.repeat_seat[i];
                const auto table = repeatsOnHost(dry_.host[seat], {&tokenAt(state, seat, state.seats[seat].prompt_tokens), state.seats[seat].outputs()});
                std::copy(table.begin(), table.end(), penalties_.host.begin() + seat * kVocabulary);
                repetitions += std::ranges::count_if(table, [](std::uint32_t bits) { return bits != 0u; });
            }
        }
        return late;
    }
    void expectEqual() const
    {
        ASSERT_EQ(faults_.read(stream_)[0], 0u) << "a body ran with a shape it was not captured for, or with wrong input";
        ASSERT_TRUE(window_.equal(stream_)) << "window and last step";
        ASSERT_TRUE(order.equal(stream_)) << "late commands";
        ASSERT_TRUE(seats.equal(stream_)) << "seats";
        ASSERT_TRUE(tokens.equal(stream_)) << "tokens";
        ASSERT_TRUE(table_.equal(stream_)) << "page tables";
        ASSERT_TRUE(rows_.equal(stream_)) << "visible rows";
        ASSERT_TRUE(records_.equal(stream_)) << "frame records";
        ASSERT_TRUE(free_.equal(stream_)) << "free list";
        ASSERT_TRUE(frames_.equal(stream_)) << "bytes of the pages";
        ASSERT_TRUE(history_.equal(stream_)) << "token counts";
        ASSERT_TRUE(penalties_.equal(stream_)) << "DRY penalties";
        const State device = state_.read(stream_)[0];
        ASSERT_EQ(device.pages.free_count, state.pages.free_count);
        ASSERT_EQ(device.pages.refused, state.pages.refused);
    }
    Pair<WindowOrder> order{1};
    std::map<std::uint32_t, long> bodies;
    long decoded_together = 0, held = 0, repetitions = 0, forced = 0;
    std::size_t kernels = 0;

    /** @brief Count one more holder of the last page of a seat, on both sides, as wrong bookkeeping would. */
    void shareLastPage(std::uint32_t seat)
    {
        ++records_.host[entryOf(state.pages, seat, pagesFor(state.pages, rows_.host[seat]) - 1u).index()].holders;
        records_.upload(stream_);
    }
    std::int32_t healthy() const { return window_.read(stream_)[0].healthy; }

private:
    const IGPUGraphCapture *record(const std::function<cudaError_t()> &work)
    {
        captures_.push_back(context_.createGraphCapture(stream_));
        if (!captures_.back()->beginCapture()) throw std::runtime_error("capture did not begin");
        check(work());
        if (!captures_.back()->endCapture()) throw std::runtime_error("capture did not end");
        return captures_.back().get();
    }
    void capture()
    {
        const WindowBinding &b = binding_;
        const Toy toy{state_.device, window_.device, frames_.device, sampled_.device, faults_.device,
            {body_tokens_.device, positions_.device, fed_.device, nullptr, decode_.device, piece_.device}};
        const std::vector<DeviceControlledLoopEntryFragment> entry{{.name = "open window", .capture = record([&] { return recordOpenWindow(b, stream_); })}};
        std::vector<DeviceControlledLoopFragment> loop{{.name = "next body", .capture = record([&] { return recordNextBody(b, stream_); })}};
        const std::uint32_t count = bodyCount({kSeats, kMaxBodyRows, kMostRows}, 0u);
        names_.reserve(count);
        for (std::uint32_t body = 0; body < count; ++body)
        {
            const bool piece = body >= kSeats;
            const std::uint32_t rows = piece ? 2u << (body - kSeats) : body + 1;
            names_.push_back((piece ? "piece of " : "requests: ") + std::to_string(rows));
            // The input and the body are captures of their own, as they are for a model.
            for (const auto &part : {record([&] { return recordBodyInput(b, toy.input, static_cast<int>(rows), piece, nullptr, stream_); }),
                                     record([&] { return recordToyBody(toy, rows, piece, stream_); })})
                loop.push_back({.name = names_.back().c_str(), .capture = part,
                    .execution = DeviceControlledLoopFragmentExecution::CaseOfDeviceWord, .condition_word_device = &window_.device->body,
                    .case_index = static_cast<int>(body)});
        }
        loop.push_back({.name = "after body", .capture = record([&] { return recordAfterBody(b, stream_); })});
        graph_ = context_.createGraphCapture(stream_);
        if (!graph_->buildDeviceControlledWhileLoop({.entry = entry, .iteration = loop},
                {.control_rows_device = &window_.device->healthy, .control_stride = 2, .request_count = 1, .healthy_index = 0, .complete_index = 1}) ||
            !graph_->instantiate()) throw std::runtime_error("the window could not be built");
        kernels = graph_->computeNodeCount();
    }
    IWorkerGPUContext &context_;
    cudaStream_t stream_;
    Pair<FrameRecord> records_{kFrames};
    Pair<std::uint32_t> free_{kFrames}, rows_{kSeats}, faults_{1};
    Pair<PageEntry> table_{kSeats * kContext / kPageRows};
    Pair<State> state_{1};
    Pair<Window> window_{1};
    Pair<std::uint8_t> frames_{kFrames * kFrameBytes};
    Pair<CopiedSection> sections_{kSectionCount};
    Pair<std::int32_t> sampled_{kMaxSeats};
    Pair<Command> commands_{4 * kSeats};
    Pair<std::int32_t> history_{kSeats * kVocabulary};
    Pair<std::uint32_t> penalties_{kSeats * kVocabulary}, matches_{kSeats * 2 * kContext};
    Pair<serving_penalty::DrySettings> dry_{kSeats};
    const WindowBinding binding_{state_.device, window_.device, order.device, sampled_.device, frames_.device, kFrameBytes, sections_.device,
        kSectionCount, {dry_.device, matches_.device, penalties_.device}};
    Pair<std::int32_t> body_tokens_{kMostRows}, positions_{kMostRows};
    Pair<std::uint32_t> fed_{kSeats};
    Pair<paged_attention::DecodeWork> decode_{1};
    Pair<paged_attention::PrefillWork> piece_{1};
    std::vector<std::unique_ptr<IGPUGraphCapture>> captures_;
    std::vector<std::string> names_;
    std::unique_ptr<IGPUGraphCapture> graph_;
    std::uint32_t order_ = 0;
};

class Test__CUDAServingWindow : public testing::Test
{
protected:
    void SetUp() override { ensureNvidiaFactoryRegistered(); }
    static void onDevice(const std::function<void(Session &)> &test)
    {
        auto &context = GPUDeviceContextPool::instance().getNvidiaContext(0);
        context.submitAndWait([&] { Session session(context); test(session); });
    }
    static Request randomRequest(std::mt19937 &random)
    {
        Request r;
        for (std::uint32_t n = 1 + random() % 150; n; --n) r.prompt.push_back(random() % 97);
        r.max_output = 1 + random() % 60;
        for (std::uint32_t n = random() % 3; n; --n) r.stop.push_back(random() % 97);
        r.counts = random() % 2;
        if (random() % 2)
        {
            r.dry = {random() % 8 ? 0.8f : -0.5f, 1.0f + 0.25f * (random() % 4), static_cast<std::int32_t>(random() % 3), random() % 2 ? -1 : 1 + static_cast<std::int32_t>(random() % 40), 0u, {}, {}};
            for (std::uint32_t n = random() % 4; n; --n)
            {
                const std::int32_t breaker[]{static_cast<std::int32_t>(random() % 97), static_cast<std::int32_t>(random() % 97)};
                EXPECT_TRUE(serving_penalty::addBreaker(r.dry, breaker, 1 + random() % 2));
            }
        }
        return r;
    }
};

TEST_F(Test__CUDAServingWindow, RandomTrafficEqualsTheHostReplay)
{
    onDevice([](Session &s) {
        std::mt19937 random(21);
        std::map<std::uint32_t, std::uint64_t> running;
        std::uint64_t id = 0;
        long finished = 0, late = 0;
        for (int window = 0; window < 700; ++window)
        {
            for (auto it = running.begin(); it != running.end();)
            {
                const auto [seat, request] = *it;
                if (s.state.seats[seat].phase == Phase::Finished)
                {
                    s.command(Command::Kind::Release, seat, request);
                    it = running.erase(it);
                    ++finished;
                    continue;
                }
                if (random() % 12 == 0) s.force(seat, request, 1 + random() % 5, random);
                else if (random() % 2) s.command(Command::Kind::Permit, seat, request, random() % 20);
                if (random() % 40 == 0) s.command(Command::Kind::Cancel, seat, request);
                if (random() % 30 == 0) s.command(Command::Kind::Cancel, seat, request + 1000); // Another request.
                ++it;
            }
            for (std::uint32_t seat = 0; seat < kSeats; ++seat)
                if (s.state.seats[seat].phase == Phase::Empty && !running.contains(seat) && random() % 2)
                {
                    running[seat] = ++id;
                    s.admit(seat, id, randomRequest(random), random() % 9);
                }
            late += s.window(random() % 10);
            ASSERT_NO_FATAL_FAILURE(s.expectEqual()) << "window " << window;
        }
        EXPECT_GT(finished, 100);
        EXPECT_GT(late, 0);
        EXPECT_GT(s.forced, 50);
        EXPECT_GT(s.held, 0) << "no request had to wait for pages";
        EXPECT_GT(s.decoded_together, 100);
        EXPECT_GT(s.repetitions, 1000) << "no output repeated others";
        EXPECT_EQ(s.bodies.size(), bodyCount({kSeats, kMaxBodyRows, kMostRows}, 0u)) << "a captured body never ran";
    });
}

/** @test The rules never let two requests hold a page that one of them still writes to. If it happens, the window ends as failed and writes nothing. */
TEST_F(Test__CUDAServingWindow, AnAppendToASharedPageEndsTheWindow)
{
    onDevice([](Session &s) {
        s.admit(0, 1, {std::vector<std::int32_t>(40, 11), 30, {}}, 1);
        s.window(3);
        ASSERT_NO_FATAL_FAILURE(s.expectEqual());
        EXPECT_EQ(s.healthy(), 1);
        s.shareLastPage(0);
        s.command(Command::Kind::Permit, 0, 1, 100);
        s.window(1);
        ASSERT_NO_FATAL_FAILURE(s.expectEqual()) << "the device wrote something";
        EXPECT_EQ(s.healthy(), 0);
        EXPECT_EQ(s.state.pages.refused, 1u);
    });
}

/** @test A body that counts its rows gets those of the piece, not its own size, and nothing is written behind them. */
TEST_F(Test__CUDAServingWindow, APieceThatIsSmallerThanItsBodyNamesItsOwnRows)
{
    auto &context = GPUDeviceContextPool::instance().getNvidiaContext(0);
    context.submitAndWait([&] {
        const auto stream = static_cast<cudaStream_t>(context.defaultStream());
        constexpr std::uint32_t kSeat = 1, kFirst = 7;
        constexpr int kBody = 300; // More than one block.
        Pair<std::int32_t> known{2 * tokenStride(400)}, tokens{kBody}, positions{kBody};
        Pair<std::uint32_t> fed{1};
        Pair<paged_attention::PrefillWork> work{1};
        Pair<State> state{1};
        Pair<Window> window{1};
        std::iota(known.host.begin(), known.host.end(), 1000);
        state.host[0].tokens = known.device;
        state.host[0].seat_count = 2;
        state.host[0].context = 400;
        known.upload(stream);
        state.upload(stream);
        WindowBinding b{};
        b.state = state.device;
        b.window = window.device;
        BodyInput in{};
        in.tokens = tokens.device; in.positions = positions.device; in.fed = fed.device; in.piece = work.device;
        for (const int rows : {1, 5, 256, 299, kBody})
        {
            SCOPED_TRACE(rows);
            window.host[0].seat[0] = kSeat;
            window.host[0].position[0] = kFirst;
            window.host[0].rows = static_cast<std::uint32_t>(rows);
            window.upload(stream);
            std::ranges::fill(tokens.host, -1);
            std::ranges::fill(positions.host, -1);
            tokens.upload(stream);
            positions.upload(stream);
            for (int i = 0; i < rows; ++i)
            {
                tokens.host[i] = known.host[kSeat * tokenStride(400) + kFirst + i];
                positions.host[i] = static_cast<int>(kFirst) + i;
            }
            check(recordBodyInput(b, in, kBody, true, nullptr, stream));
            EXPECT_TRUE(tokens.equal(stream));
            EXPECT_TRUE(positions.equal(stream));
            EXPECT_EQ(fed.read(stream)[0], kFirst + rows);
            const auto piece = work.read(stream)[0];
            EXPECT_EQ(piece.rows, rows);
            EXPECT_EQ(piece.first.request, kSeat);
            EXPECT_EQ(piece.first.position, kFirst);
        }
    });
}

TEST_F(Test__CUDAServingWindow, AnIdleWindowEndsAtOnce)
{
    onDevice([](Session &s) {
        for (const std::uint32_t steps : {0u, 1u, 1000u})
        {
            s.window(steps);
            ASSERT_NO_FATAL_FAILURE(s.expectEqual());
        }
        EXPECT_LE(s.kernels, 12u) << "the control of a window must leave the limit to its bodies";
    });
}
} // namespace
