/**
 * @file CUDAServingWindowGroup.cpp
 * @brief Drive the windows of several cards and compare what they report.
 */
#include "execution/serving/CUDAServingWindowGroup.h"

#include "backends/IWorkerGPUContext.h"
#include "execution/serving/ServingWindowCalibrator.h"
#include "utils/Logger.h"

#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <future>
#include <stdexcept>
#include <thread>
#include <utility>

namespace llaminar2
{
using serving_group::Failure;
using serving_group::Stop;
namespace
{
/** @brief The staging memory of all cards side by side, as a lower tier sees it. */
struct JoinedPages
{
    std::vector<std::uint8_t> bytes, image;
    std::vector<float> logits;
    ServingPageBuffer buffer;
    void allocate(const GPUServingGeometry &g)
    {
        const std::size_t page = g.cards * g.pages.frame_bytes;
        bytes.resize(g.staging_pages * page);
        image.resize(g.cards * g.state_bytes);
        logits.resize(g.staging_pages ? g.vocabulary : 0u);
        buffer = {bytes, page, image, logits, 0u};
    }
};
std::string describe(const ServingGroupReport &r)
{
    std::string text = r.stop == Stop::Different ? "found a difference" : r.stop == Stop::Failed ? "stopped with the others" : r.stop == Stop::Aborted ? "was stopped" : "ended";
    if (r.failed & Failure::kLaunchSize) text += ", could not size a launch";
    if (r.failed & Failure::kBookkeeping) text += ", its page bookkeeping is wrong";
    return text;
}
} // namespace

struct CUDAServingWindowGroup::Impl
{
    std::vector<Card> cards;
    Limits limits;
    std::vector<std::unique_ptr<CUDAServingWindowDevice>> windows;
    JoinedPages upward, downward;
    std::string sealed;       ///< Why no window may start any more.
    std::atomic<bool> aborted = false; ///< A card can end the exchange from its worker.
    bool stuck = false;       ///< A card did not end after the abort.

    /** @brief Do the same on the worker of every card, at the same time. @return Whether all succeeded; @p error is that of the first which did not. */
    template <class Work> bool onAll(std::string &error, const Work &work)
    {
        std::vector<std::string> errors(cards.size());
        std::vector<char> good(cards.size(), 0);
        std::vector<std::future<void>> pending;
        for (std::size_t i = 0; i < cards.size(); ++i)
            pending.push_back(cards[i].context->submitAsync([&, i] { good[i] = work(i, errors[i]); }));
        std::exception_ptr thrown;
        for (auto &p : pending) try { p.get(); } catch (...) { if (!thrown) thrown = std::current_exception(); }
        if (thrown) std::rethrow_exception(thrown);
        const auto bad = std::ranges::find(good, 0);
        if (bad == good.end()) return true;
        error = "card " + std::to_string(bad - good.begin()) + ": " + errors[bad - good.begin()];
        return false;
    }
    bool seal(std::string &error, std::string why)
    {
        sealed = error = std::move(why);
        return false;
    }
    void abort()
    {
        if (aborted.exchange(true)) return;
        if (!limits.abort || !limits.abort()) LOG_ERROR("[Serving] The exchange between the cards could not be ended");
    }
    /** @brief Poll the first @p count cards round-robin until all have ended. @return False if @p most expires. */
    bool wait(std::size_t count, std::chrono::milliseconds most)
    {
        const auto until = std::chrono::steady_clock::now() + most;
        std::vector<char> done(count, 0);
        std::size_t remaining = count;
        while (remaining > 0)
        {
            // Poll each card non-blockingly so no worker thread is held for the whole window.
            for (std::size_t i = 0; i < count; ++i)
            {
                if (done[i]) continue;
                bool finished = false;
                cards[i].context->submitAndWait([&] { finished = windows[i]->ended(); });
                if (finished)
                {
                    done[i] = 1;
                    --remaining;
                }
            }
            if (remaining == 0) return true;
            if (std::chrono::steady_clock::now() >= until) return false;
            std::this_thread::yield();
        }
        return true;
    }
    /** @brief End the exchange and wait for the first @p count cards. */
    void stop(std::size_t count)
    {
        abort();
        stuck = !wait(count, limits.after_abort);
        if (stuck) LOG_ERROR("[Serving] A card did not end its window after the exchange was ended; the process has to end");
    }
    /** @brief Read the reports of all cards. Their windows have ended. @return False, and the group is sealed, unless all are equal and good. */
    bool finishAll(ServingWindowResult &result, std::string &error);
    /** @brief Run a window whose bodies need the host: read what the cards plan, and launch each body on all of them. */
    bool runHosted(ServingWindowResult &result, std::string &error);
    IServingHostSteps *host = nullptr; ///< Borrowed from the session's owner.
    bool after_idle = true;            ///< For the next window that has a body.
};

CUDAServingWindowGroup::CUDAServingWindowGroup(const GPUServingGeometry &geometry, std::vector<Card> cards, const GPUServingCodecParameters &codec, Limits limits)
    : impl_(std::make_unique<Impl>())
{
    auto &d = *impl_;
    if (cards.size() < 2 || geometry.cards != cards.size()) throw std::invalid_argument("a group of serving windows needs two cards or more, and their number in its geometry");
    for (std::size_t i = 0; i < cards.size(); ++i)
        if (!cards[i].context || !cards[i].source || cards[i].exchange.rank != static_cast<int>(i)) throw std::invalid_argument("a card of the group is incomplete or in the wrong place");
    d.cards = std::move(cards);
    d.limits = std::move(limits);
    d.windows.resize(d.cards.size());
    std::string error;
    const bool built = d.onAll(error, [&](std::size_t i, std::string &why) {
        auto &c = d.cards[i];
        try
        {
            d.windows[i] = std::make_unique<CUDAServingWindowDevice>(geometry, *c.context, c.authority, codec, *c.source, c.recurrent, c.exchange);
            return true;
        }
        catch (const std::exception &e)
        {
            why = e.what();
            return false;
        }
    });
    if (built)
        for (const auto &window : d.windows)
            if (window->arithmeticIdentity() != d.windows.front()->arithmeticIdentity()) error = "the cards have different architectures, so their results could differ";
    if (!error.empty())
    {
        std::string ignored;
        d.onAll(ignored, [&](std::size_t i, std::string &) { d.windows[i].reset(); return true; });
        throw std::runtime_error(error);
    }
    d.upward.allocate(geometry);
    d.downward.allocate(geometry);
}
CUDAServingWindowGroup::~CUDAServingWindowGroup()
{
    if (impl_->stuck)
    {
        // A kernel still uses the memory, so nothing can be freed in order.
        LOG_ERROR("[Serving] The process ends because a GPU does not finish its work");
        std::_Exit(EXIT_FAILURE);
    }
    std::string ignored;
    impl_->onAll(ignored, [&](std::size_t i, std::string &) { impl_->windows[i].reset(); return true; });
}

CUDAServingWindowDevice &CUDAServingWindowGroup::card(std::size_t i) const { return *impl_->windows.at(i); }
int CUDAServingWindowGroup::seats() const { return card(0).seats(); }
int CUDAServingWindowGroup::context() const { return card(0).context(); }
std::uint64_t CUDAServingWindowGroup::arithmeticIdentity() const
{
    const std::int32_t cards = static_cast<std::int32_t>(impl_->cards.size());
    return serving_pages::pageKey(card(0).arithmeticIdentity(), &cards, 1u);
}
bool CUDAServingWindowGroup::reusesPrefixes() const { return card(0).reusesPrefixes(); }
int CUDAServingWindowGroup::pageTokens() const { return card(0).pageTokens(); }
int CUDAServingWindowGroup::mostDrafts() const { return card(0).mostDrafts(); }
bool CUDAServingWindowGroup::usesPromptRows(const ServingBatchRequest &request) const { return impl_->windows.front()->usesPromptRows(request); }
std::string CUDAServingWindowGroup::refuses(const ServingBatchRequest &request) const { return card(0).refuses(request); }
bool CUDAServingWindowGroup::prepareSeat(int seat, const ServingBatchRequest &request, std::span<const std::int32_t> depth, std::string &error)
{
    return impl_->onAll(error, [&](std::size_t i, std::string &why) { return impl_->windows[i]->prepareSeat(seat, request, depth, why); });
}
bool CUDAServingWindowGroup::writeTokens(int seat, std::uint32_t first, std::span<const std::int32_t> tokens, std::string &error)
{
    return impl_->onAll(error, [&](std::size_t i, std::string &why) { return impl_->windows[i]->writeTokens(seat, first, tokens, why); });
}
ServingPageBuffer &CUDAServingWindowGroup::staging() { return impl_->upward.buffer; }
bool CUDAServingWindowGroup::stage(std::uint32_t rows, bool image, bool logits, std::string &error)
{
    const auto &from = impl_->upward.buffer;
    const std::size_t pages = (rows + pageTokens() - 1u) / pageTokens();
    if (!rows || pages > from.capacity() || (image && from.image.empty())) { error = "more rows than the staging memory of the GPUs holds"; return false; }
    return impl_->onAll(error, [&](std::size_t i, std::string &why) {
        auto &to = impl_->windows[i]->staging();
        for (std::size_t page = 0; page < pages; ++page) std::memcpy(to.page(page).data(), from.page(page).data() + i * to.page_bytes, to.page_bytes);
        if (image) std::memcpy(to.image.data(), from.image.data() + i * to.image.size(), to.image.size());
        if (logits) std::ranges::copy(from.logits, to.logits.begin());
        return impl_->windows[i]->stage(rows, image, logits, why);
    });
}
const ServingPageBuffer *CUDAServingWindowGroup::collect(int seat, std::uint32_t first_page, std::uint32_t rows, ServingStateSource state, bool logits, std::string &error)
{
    auto &to = impl_->downward.buffer;
    const std::size_t pages = (rows + pageTokens() - 1u) / pageTokens();
    if (pages > to.capacity() || (state != ServingStateSource::None && to.image.empty())) { error = "rows of a request cannot be collected at once"; return nullptr; }
    std::vector<const ServingPageBuffer *> parts(impl_->cards.size());
    if (!impl_->onAll(error, [&](std::size_t i, std::string &why) {
            const auto *from = parts[i] = impl_->windows[i]->collect(seat, first_page, rows, state, logits, why);
            if (!from) return false;
            for (std::size_t page = 0; page < pages; ++page) std::memcpy(to.page(page).data() + i * from->page_bytes, from->page(page).data(), from->page_bytes);
            if (state != ServingStateSource::None) std::memcpy(to.image.data() + i * from->image.size(), from->image.data(), from->image.size());
            return true;
        })) return nullptr;
    const auto &first = *parts.front();
    for (const auto *part : parts)
        if (part->image_tokens != first.image_tokens || (logits && std::memcmp(part->logits.data(), first.logits.data(), first.logits.size_bytes())))
        {
            impl_->seal(error, "the cards collected different rows of a request");
            return nullptr;
        }
    if (logits) std::ranges::copy(first.logits, to.logits.begin());
    to.image_tokens = first.image_tokens;
    return &to;
}
bool CUDAServingWindowGroup::run(std::span<const serving_step::Command> commands, std::uint32_t steps, ServingWindowResult &result, std::string &error)
{
    auto &d = *impl_;
    if (!d.sealed.empty()) { error = d.sealed; return false; }
    if (!d.onAll(error, [&](std::size_t i, std::string &why) { return d.windows[i]->begin(commands, steps, why); })) return d.seal(error, error);
    if (!d.onAll(error, [&](std::size_t i, std::string &why) { return d.windows[i]->launch(why); }))
    {
        // Cards that run wait for one that does not.
        const std::string why = error;
        d.stop(d.cards.size());
        return d.seal(error, "a serving window did not start on every card: " + why);
    }
    if (d.windows.front()->geometry().cpu_experts) return d.runHosted(result, error);
    if (!d.wait(d.cards.size(), d.limits.window))
    {
        d.stop(d.cards.size());
        return d.seal(error, "a serving window took longer than " + std::to_string(d.limits.window.count()) + " ms");
    }
    return d.finishAll(result, error);
}
bool CUDAServingWindowGroup::bindHostSteps(IServingHostSteps *steps)
{
    if (!card(0).geometry().cpu_experts) return false;
    impl_->host = steps;
    return true;
}
void CUDAServingWindowGroup::resumeAfterIdle() { impl_->after_idle = true; }
bool CUDAServingWindowGroup::Impl::runHosted(ServingWindowResult &result, std::string &error)
{
    auto &d = *this;
    bool opened = false;
    const auto fail = [&](const std::string &why) {
        // First the other ranks, because a card can wait for their experts; then the cards, which can wait for each other.
        if (opened) d.host->abort();
        d.stop(d.cards.size());
        return d.seal(error, "a serving window with CPU experts failed: " + why);
    };
    std::string why;
    for (;;)
    {
        if (!d.wait(d.cards.size(), d.limits.window)) return fail("a turn took longer than " + std::to_string(d.limits.window.count()) + " ms");
        const ServingTurn turn = d.windows.front()->planned();
        if (std::ranges::any_of(d.windows, [&](const auto &window) { return window->planned() != turn; })) return fail("the cards plan different turns");
        if (!turn.runs()) break;
        const bool needs = d.windows.front()->needsHost(turn);
        if (needs)
        {
            if (!d.host) return fail("nobody serves its CPU experts");
            // open() can fail after the other ranks have heard of the window, so a failure here ends it there as well.
            if (!std::exchange(opened, true) && !d.host->open(std::exchange(d.after_idle, false), why)) return fail(why);
            if (!d.host->begin(why)) return fail(why);
        }
        try
        {
            // A card that launched waits here for the tickets of its GPU, and that GPU for the sums of a card that did not launch.
            // So a failing card releases the others at once. Behind onAll() each of them would have waited for its ticket deadline.
            if (!d.onAll(why, [&](std::size_t i, std::string &reason) {
                    const bool ran = d.windows[i]->runTurn(turn, reason);
                    if (!ran)
                    {
                        d.abort();
                        for (const auto &card : d.cards) card.source->abandonHostedBodies();
                    }
                    return ran;
                })) return fail(why);
        }
        catch (const std::exception &e)
        {
            return fail(e.what());
        }
        if (needs && !d.host->end(d.windows.front()->decodeRows(turn), why)) return fail(why);
    }
    if (!d.onAll(why, [&](std::size_t i, std::string &reason) { return d.windows[i]->close(reason); })) return fail(why);
    if (!d.wait(d.cards.size(), d.limits.window)) return fail("its report took longer than " + std::to_string(d.limits.window.count()) + " ms");
    const bool good = d.finishAll(result, error);
    if (!opened) return good;
    if (!good)
    {
        d.host->abort();
        return false;
    }
    if (d.host->close(why)) return true;
    d.host->abort();
    return d.seal(error, "a serving window with CPU experts could not end on all ranks: " + why);
}
bool CUDAServingWindowGroup::Impl::finishAll(ServingWindowResult &result, std::string &error)
{
    auto &d = *this;
    std::vector<ServingWindowResult> results(d.cards.size());
    std::vector<ServingGroupReport> reports(d.cards.size());
    if (!d.onAll(error, [&](std::size_t i, std::string &why) { return d.windows[i]->finish(results[i], why, &reports[i]); }))
    {
        std::string cards;
        for (std::size_t i = 0; i < reports.size(); ++i) cards += (i ? ", card " : "card ") + std::to_string(i) + " " + describe(reports[i]);
        return d.seal(error, "a serving window failed: " + cards + " (" + error + ")");
    }
    for (std::size_t i = 0; i < results.size(); ++i)
    {
        const auto &a = results.front(), &b = results[i];
        if (reports[i].failed || reports[i].stop != Stop::None) return d.seal(error, "a serving window failed: card " + std::to_string(i) + " " + describe(reports[i]));
        if (reports[i].fingerprint != reports.front().fingerprint || a.late != b.late || a.outputs != b.outputs || a.seats.size() != b.seats.size() ||
            std::memcmp(a.seats.data(), b.seats.data(), a.seats.size() * sizeof(serving_step::Seat)))
            return d.seal(error, "card " + std::to_string(i) + " ended a serving window in another state than card 0");
        for (std::size_t seat = 0; seat < a.logits.size(); ++seat)
            if (a.logits[seat].size() != b.logits[seat].size() || std::memcmp(a.logits[seat].data(), b.logits[seat].data(), a.logits[seat].size() * sizeof(float)))
                return d.seal(error, "card " + std::to_string(i) + " has other logits than card 0");
    }
    result = std::move(results.front());
    return true;
}

bool CUDAServingWindowGroup::runCalibrationWindow(std::span<const serving_step::Command> commands, std::uint32_t steps, double &elapsed_us, std::string &error)
{
    auto &d = *impl_;
    if (!d.sealed.empty()) { error = d.sealed; return false; }
    if (!d.onAll(error, [&](std::size_t i, std::string &why) { return d.windows[i]->begin(commands, steps, why); })) return d.seal(error, error);
    if (!d.onAll(error, [&](std::size_t i, std::string &why) { return d.windows[i]->launchCalibration(why); }))
    {
        const std::string why = error;
        d.stop(d.cards.size());
        return d.seal(error, "a calibration serving window did not start on every card: " + why);
    }
    if (!d.wait(d.cards.size(), d.limits.window))
    {
        d.stop(d.cards.size());
        return d.seal(error, "a calibration serving window took longer than " + std::to_string(d.limits.window.count()) + " ms");
    }
    std::vector<double> card_us(d.cards.size(), 0.0);
    std::vector<ServingGroupReport> reports(d.cards.size());
    if (!d.onAll(error, [&](std::size_t i, std::string &why) { return d.windows[i]->finishCalibration(card_us[i], why, &reports[i]); }))
    {
        std::string cards;
        for (std::size_t i = 0; i < reports.size(); ++i) cards += (i ? ", card " : "card ") + std::to_string(i) + " " + describe(reports[i]);
        return d.seal(error, "a calibration serving window failed: " + cards + " (" + error + ")");
    }
    for (std::size_t i = 0; i < reports.size(); ++i)
    {
        if (reports[i].failed || reports[i].stop != Stop::None)
            return d.seal(error, "a calibration serving window failed: card " + std::to_string(i) + " " + describe(reports[i]));
        if (reports[i].fingerprint != reports.front().fingerprint)
            return d.seal(error, "card " + std::to_string(i) + " ended a calibration serving window in another state than card 0");
    }
    elapsed_us = *std::max_element(card_us.begin(), card_us.end());
    return true;
}

void CUDAServingWindowGroup::setStepCostLedger(const serving_cost::StepCostLedger &ledger)
{
    std::string error;
    if (!impl_->onAll(error, [&](std::size_t i, std::string &why) {
            try { impl_->windows[i]->setStepCostLedger(ledger); return true; }
            catch (const std::exception &e) { why = e.what(); return false; }
        }))
        throw std::runtime_error("failed to install calibrated step cost ledger across serving group: " + error);
}

void CUDAServingWindowGroup::resetAfterCalibration()
{
    std::string error;
    if (!impl_->onAll(error, [&](std::size_t i, std::string &why) {
            try { impl_->windows[i]->resetAfterCalibration(); return true; }
            catch (const std::exception &e) { why = e.what(); return false; }
        }))
        throw std::runtime_error("failed to reset serving group after calibration: " + error);
}

serving_cost::StepCostLedger CUDAServingWindowGroup::calibrateStepCostLedger()
{
    return serving_cost::calibrateServingWindow(*this, card(0).geometry());
}
} // namespace llaminar2
