/**
 * @file ServingRanks.cpp
 * @brief Operations of a session, sent to all ranks and compared.
 */
#include "execution/serving/ServingRanks.h"

#include <algorithm>
#include <array>
#include <bit>
#include <exception>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
enum Kind : std::int32_t { Verdict = 1, Open, Resume, Plan, Terminal, Retire, Forward, Reset, Poll, Persist, Propose, Verify, Settle };

constexpr const char *name(std::int32_t kind)
{
    constexpr const char *names[]{"?", "admission", "open", "resume", "plan", "terminal", "retire", "forward", "reset", "poll", "persist",
        "drafts", "verifier", "settlement"};
    return kind >= Verdict && kind <= Settle ? names[kind] : names[0];
}

/** @brief FNV-1a over 64-bit words. */
class Digest
{
public:
    template <class... Words> explicit Digest(Words... words) { (add(static_cast<std::uint64_t>(words)), ...); }
    void add(std::uint64_t word) { value_ = (value_ ^ word) * 1099511628211u; }
    std::uint64_t value() const { return value_; }
private:
    std::uint64_t value_ = 14695981039346656037u;
};

void put(std::vector<std::int32_t> &out, std::uint64_t value)
{
    out.push_back(std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(value)));
    out.push_back(std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(value >> 32)));
}

/** @brief Reads the arguments of an operation in their order. */
class Reader
{
public:
    explicit Reader(std::span<const std::int32_t> words) : words_(words) {}
    std::int32_t next() { return take(1).front(); }
    std::uint64_t wide()
    {
        const auto part = take(2);
        return std::bit_cast<std::uint32_t>(part[0]) | static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(part[1])) << 32;
    }
    /** @brief A count followed by so many words. */
    std::span<const std::int32_t> list() { return take(next()); }
    void end() const { if (!words_.empty()) throw std::runtime_error("a serving operation has words left over"); }
private:
    std::span<const std::int32_t> take(std::int32_t count)
    {
        if (count < 0 || static_cast<std::size_t>(count) > words_.size())
            throw std::runtime_error("a serving operation ends early");
        const auto part = words_.first(static_cast<std::size_t>(count));
        words_ = words_.subspan(static_cast<std::size_t>(count));
        return part;
    }
    std::span<const std::int32_t> words_;
};

std::vector<std::vector<int>> readRows(Reader &in, std::size_t count)
{
    std::vector<std::vector<int>> rows;
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto row = in.list();
        rows.emplace_back(row.begin(), row.end());
    }
    return rows;
}

std::uint64_t digest(PooledSeatState state, const PooledServingObservation &seen)
{
    return Digest(state, seen.lookup_enabled, seen.hit, seen.restored_rows, seen.matched_blocks, seen.recurrent_restored,
        seen.terminal_logits.size(), seen.source_tier == "disk").value();
}

std::uint64_t digest(const std::vector<std::size_t> &rows)
{
    Digest all(rows.size());
    for (const auto row : rows) all.add(row);
    return all.value();
}

/** @brief A decision and what the ranks compare of it. */
template <class T> struct Decided { T value{}; std::uint64_t digest = 0; };
template <class T> Decided(T, std::uint64_t) -> Decided<T>;

/**
 * @brief Decide on this rank, then compare what every rank decided and the pool it has afterwards.
 *
 * A rank whose decision throws still takes part, so the others do not wait for it.
 */
template <class Decide>
auto together(const ServingRankState &own, IServingRankLink &link, std::int32_t kind, Decide decide)
{
    decltype(decide()) result;
    try
    {
        result = decide();
    }
    catch (...)
    {
        (void)link.agree(Digest(kind, ~0ull).value());
        throw;
    }
    if (!link.agree(Digest(kind, result.digest, own.pool->fingerprint()).value()))
        throw std::runtime_error(std::string("the ranks of this serving session differ after ") + name(kind));
    return std::move(result.value);
}


// ----- What the session's rank and all others do alike -----

PooledAdmission admission(const ServingRankState &own, IServingRankLink &link, int prompt_rows, int peak_rows, std::string &reason)
{
    return together(own, link, Verdict, [&] {
        const auto verdict = own.seats->admissionVerdict(prompt_rows, peak_rows, reason);
        return Decided{verdict, static_cast<std::uint64_t>(verdict)};
    });
}

PooledSeatState opened(const ServingRankState &own, IServingRankLink &link, const PooledSeatRequest &request,
    PooledServingObservation &seen, std::string &error)
{
    return together(own, link, Open, [&] {
        const auto state = own.seats->open(request, seen, error);
        return Decided{state, digest(state, seen)};
    });
}

PooledSeatState resumed(const ServingRankState &own, IServingRankLink &link, int slot, PooledServingObservation &seen, std::string &error)
{
    return together(own, link, Resume, [&] {
        const auto state = own.seats->resume(slot, seen, error);
        return Decided{state, digest(state, seen)};
    });
}

std::vector<std::size_t> planned(const ServingRankState &own, IServingRankLink &link, const std::vector<int> &slots,
    const std::vector<std::vector<int>> &rows)
{
    return together(own, link, Plan, [&] {
        auto run = own.seats->planStep(slots, rows);
        const auto compared = digest(run);
        return Decided{std::move(run), compared};
    });
}

bool retired(const ServingRankState &own, IServingRankLink &link, int slot, std::string &error)
{
    return together(own, link, Retire, [&] {
        const bool done = own.seats->retire(slot, error);
        return Decided{done, static_cast<std::uint64_t>(done)};
    });
}

bool reset(const ServingRankState &own, IServingRankLink &link, int slot)
{
    return together(own, link, Reset, [&] {
        const bool done = own.rows->resetServingRow(slot);
        return Decided{done, static_cast<std::uint64_t>(done)};
    });
}

void polled(const ServingRankState &own, IServingRankLink &link, const std::vector<std::uint64_t> &transfers)
{
    (void)together(own, link, Poll, [&] { return Decided{own.pool->cache().poll(transfers), 0}; });
}

void persisted(const ServingRankState &own, IServingRankLink &link)
{
    (void)together(own, link, Persist, [&] {
        own.pool->cache().persist();
        return Decided{true, 0};
    });
}

/** @return False when nothing was submitted, on no rank. @throws When the forward failed after that. */
bool forwarded(const ServingRankState &own, const std::vector<int> &slots, const std::vector<std::vector<int>> &rows)
{
    if (own.rows->forwardServingRows(slots, rows)) return true;
    if (!own.rows->servingStepRefusedBeforeSubmission())
        throw std::runtime_error("the forward failed on this rank: " + own.rows->servingRowError());
    return false;
}

/** @throws When the drafts could not be computed: their seats are then unusable. */
void proposed(const ServingRankState &own, IServingRankLink &link, IServingMTPExecutor &rounds,
    std::span<const ServingDraftRequest> requests)
{
    (void)together(own, link, Propose, [&] {
        if (!rounds.proposeServingDrafts(requests))
            throw std::runtime_error("the MTP predictor failed on this rank: " + own.rows->servingRowError());
        Digest drafts;
        for (const auto &request : requests)
            for (const auto token : *request.drafts) drafts.add(static_cast<std::uint32_t>(token));
        return Decided{true, drafts.value()};
    });
}

/** @return False when nothing was submitted, on no rank. @throws When the forward failed after that. */
bool verified(const ServingRankState &own, IServingMTPExecutor &rounds, std::span<const ServingVerifierRequest> requests)
{
    if (rounds.forwardServingVerifier(requests)) return true;
    if (!rounds.servingVerifierRefusedBeforeSubmission())
        throw std::runtime_error("the MTP verifier failed on this rank: " + own.rows->servingRowError());
    return false;
}

bool settled(const ServingRankState &own, IServingRankLink &link, IServingMTPExecutor &rounds, std::span<const int> accepted_rows)
{
    return together(own, link, Settle, [&] {
        const bool done = rounds.settleServingVerifier(accepted_rows);
        return Decided{done, static_cast<std::uint64_t>(done)};
    });
}

void check(const ServingRankState &own)
{
    if (!own.rows || !own.seats || !own.pool || !own.seconds || own.vocab <= 0)
        throw std::invalid_argument("A serving rank needs its rows, seats, pool, clock and vocabulary");
}
} // namespace

ServingRankLeader::ServingRankLeader(ServingRankState own, IServingRankLink &link, std::function<std::uint64_t()> clock)
    : own_(std::move(own)), link_(link), clock_(std::move(clock))
{
    check(own_);
    if (!clock_) throw std::invalid_argument("The leading serving rank needs a clock");
    if (const auto *binding = own_.rows->servingMTP())
    {
        rounds_.emplace(*this, *binding->executor);
        mtp_binding_ = *binding;
        mtp_binding_->executor = &*rounds_;
    }
}

template <class Operation>
auto ServingRankLeader::everywhere(std::int32_t kind, std::vector<std::int32_t> arguments, Operation operation)
{
    const auto seconds = clock_();
    std::vector<std::int32_t> words{kind};
    put(words, seconds);
    words.insert(words.end(), arguments.begin(), arguments.end());
    link_.publish(words);
    *own_.seconds = seconds;
    try
    {
        return operation();
    }
    catch (const std::exception &error)
    {
        link_.abandon(std::string(name(kind)) + ": " + error.what());
        std::terminate(); // GCC does not see [[noreturn]] through the virtual call.
    }
}

bool ServingRankLeader::Rounds::proposeServingDrafts(std::span<const ServingDraftRequest> requests)
{
    std::vector<std::int32_t> words{static_cast<std::int32_t>(requests.size())};
    std::vector<ServingDraftRequest> own(requests.begin(), requests.end());
    for (auto &request : own)
    {
        words.insert(words.end(), {request.slot, request.fed_token, request.depth});
        request.select = [this, select = std::move(request.select)](int index, std::span<const float> logits) {
            const auto draft = select(index, logits);
            std::array<std::int32_t, 2> chosen{draft.token, draft.more};
            ranks_.link_.share(chosen);
            return draft;
        };
    }
    ranks_.everywhere(Propose, std::move(words), [&] { proposed(ranks_.own_, ranks_.link_, own_, own); });
    return true;
}

bool ServingRankLeader::Rounds::forwardServingVerifier(std::span<const ServingVerifierRequest> requests)
{
    std::vector<std::int32_t> words{static_cast<std::int32_t>(requests.size())};
    for (const auto &request : requests)
    {
        words.insert(words.end(), {request.slot, static_cast<std::int32_t>(request.rows.size())});
        words.insert(words.end(), request.rows.begin(), request.rows.end());
    }
    return ranks_.everywhere(Verify, std::move(words), [&] { return verified(ranks_.own_, own_, requests); });
}

bool ServingRankLeader::Rounds::settleServingVerifier(std::span<const int> accepted_rows)
{
    std::vector<std::int32_t> words{static_cast<std::int32_t>(accepted_rows.size())};
    words.insert(words.end(), accepted_rows.begin(), accepted_rows.end());
    return ranks_.everywhere(Settle, std::move(words), [&] { return settled(ranks_.own_, ranks_.link_, own_, accepted_rows); });
}

PooledAdmission ServingRankLeader::admissionVerdict(int prompt_rows, int peak_rows, std::string &reason)
{
    return everywhere(Verdict, {prompt_rows, peak_rows},
        [&] { return admission(own_, link_, prompt_rows, peak_rows, reason); });
}

PooledSeatState ServingRankLeader::open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &error)
{
    std::vector<std::int32_t> words{request.slot, request.peak_rows};
    put(words, request.request_id);
    words.push_back(static_cast<std::int32_t>(request.retention.size()));
    for (const char c : request.retention) words.push_back(static_cast<unsigned char>(c));
    words.push_back(static_cast<std::int32_t>(2 * request.whole.size()));
    for (const auto &[first, last] : request.whole) { words.push_back(first); words.push_back(last); }
    words.push_back(static_cast<std::int32_t>(request.prompt.size()));
    words.insert(words.end(), request.prompt.begin(), request.prompt.end());
    return everywhere(Open, std::move(words), [&] { return opened(own_, link_, request, seen, error); });
}

PooledSeatState ServingRankLeader::resume(int slot, PooledServingObservation &seen, std::string &error)
{
    return everywhere(Resume, {slot}, [&] { return resumed(own_, link_, slot, seen, error); });
}

std::vector<std::size_t> ServingRankLeader::planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows)
{
    if (slots.size() != rows.size()) throw std::invalid_argument("A step plans one row per slot");
    std::vector<std::int32_t> words{static_cast<std::int32_t>(slots.size())};
    for (std::size_t i = 0; i < slots.size(); ++i)
    {
        words.push_back(slots[i]);
        words.push_back(static_cast<std::int32_t>(rows[i].size())); // A plan needs no tokens.
    }
    return everywhere(Plan, std::move(words), [&] { return planned(own_, link_, slots, rows); });
}

bool ServingRankLeader::forwardServingRows(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows)
{
    if (slots.size() != rows.size()) throw std::invalid_argument("A forward has one row per slot");
    std::vector<std::int32_t> words{static_cast<std::int32_t>(slots.size())};
    words.insert(words.end(), slots.begin(), slots.end());
    for (const auto &row : rows)
    {
        words.push_back(static_cast<std::int32_t>(row.size()));
        words.insert(words.end(), row.begin(), row.end());
    }
    // The ranks agreed on the pool when this step was planned, so all of them submit it or none.
    return everywhere(Forward, std::move(words), [&] { return forwarded(own_, slots, rows); });
}

void ServingRankLeader::publishTerminal(int slot, std::span<const float> logits)
{
    everywhere(Terminal, {slot}, [&] { own_.seats->publishTerminal(slot, logits); });
}

bool ServingRankLeader::retire(int slot, std::string &error)
{
    return everywhere(Retire, {slot}, [&] { return retired(own_, link_, slot, error); });
}

bool ServingRankLeader::resetServingRow(int slot)
{
    return everywhere(Reset, {slot}, [&] { return reset(own_, link_, slot); });
}

void ServingRankLeader::poll()
{
    const auto transfers = own_.pool->cache().finished();
    if (transfers.empty()) return;
    std::vector<std::int32_t> words{static_cast<std::int32_t>(transfers.size())};
    for (const auto transfer : transfers) put(words, transfer);
    everywhere(Poll, std::move(words), [&] { polled(own_, link_, transfers); });
}

void ServingRankLeader::persist()
{
    everywhere(Persist, {}, [&] { persisted(own_, link_); });
}

ServingRankFollower::ServingRankFollower(ServingRankState own, IServingRankLink &link)
    : own_(std::move(own)), link_(link)
{
    check(own_);
    no_logits_.assign(static_cast<std::size_t>(own_.vocab), 0.0f);
}

IServingMTPExecutor &ServingRankFollower::rounds() const
{
    const auto *binding = own_.rows->servingMTP();
    if (!binding) throw std::runtime_error("this rank serves without MTP");
    return *binding->executor;
}

void ServingRankFollower::run(std::span<const std::int32_t> operation)
{
    Reader in(operation);
    const auto kind = in.next();
    *own_.seconds = in.wide();
    std::string error;
    switch (kind)
    {
    case Verdict:
    {
        const int prompt_rows = in.next(), peak_rows = in.next();
        in.end();
        (void)admission(own_, link_, prompt_rows, peak_rows, error);
        return;
    }
    case Open:
    {
        PooledSeatRequest request{.slot = in.next()};
        request.peak_rows = in.next();
        request.request_id = in.wide();
        std::string retention;
        for (const auto c : in.list()) retention.push_back(static_cast<char>(c));
        request.retention = retention;
        std::vector<std::pair<int, int>> whole;
        const auto ends = in.list();
        for (std::size_t i = 0; i + 1 < ends.size(); i += 2) whole.emplace_back(ends[i], ends[i + 1]);
        request.whole = whole;
        request.prompt = in.list();
        in.end();
        PooledServingObservation seen;
        (void)opened(own_, link_, request, seen, error);
        return;
    }
    case Resume:
    {
        const int slot = in.next();
        in.end();
        PooledServingObservation seen;
        (void)resumed(own_, link_, slot, seen, error);
        return;
    }
    case Plan:
    {
        std::vector<int> slots(static_cast<std::size_t>(std::max(0, in.next())));
        std::vector<std::vector<int>> rows;
        for (auto &slot : slots)
        {
            slot = in.next();
            rows.emplace_back(static_cast<std::size_t>(std::max(0, in.next())));
        }
        in.end();
        (void)planned(own_, link_, slots, rows);
        return;
    }
    case Terminal:
    {
        const int slot = in.next();
        in.end();
        return own_.seats->publishTerminal(slot, no_logits_);
    }
    case Retire:
    {
        const int slot = in.next();
        in.end();
        (void)retired(own_, link_, slot, error);
        return;
    }
    case Forward:
    {
        const auto named = in.list();
        const std::vector<int> slots(named.begin(), named.end());
        const auto rows = readRows(in, slots.size());
        in.end();
        (void)forwarded(own_, slots, rows);
        return;
    }
    case Reset:
    {
        const int slot = in.next();
        in.end();
        (void)reset(own_, link_, slot);
        return;
    }
    case Poll:
    {
        std::vector<std::uint64_t> transfers;
        for (auto count = in.next(); count > 0; --count) transfers.push_back(in.wide());
        in.end();
        return polled(own_, link_, transfers);
    }
    case Persist:
        in.end();
        return persisted(own_, link_);
    case Propose:
    {
        std::vector<ServingDraftRequest> requests;
        for (auto count = in.next(); count > 0; --count)
        {
            ServingDraftRequest request{.slot = in.next()};
            request.fed_token = in.next();
            request.depth = in.next();
            request.select = [this](int, std::span<const float>) {
                std::array<std::int32_t, 2> chosen{};
                link_.share(chosen);
                return ServingDraft{chosen[0], chosen[1] != 0};
            };
            requests.push_back(std::move(request));
        }
        in.end();
        std::vector<std::vector<std::int32_t>> drafts(requests.size());
        for (std::size_t i = 0; i < requests.size(); ++i) requests[i].drafts = &drafts[i];
        return proposed(own_, link_, rounds(), requests);
    }
    case Verify:
    {
        std::vector<ServingVerifierRequest> requests;
        for (auto count = in.next(); count > 0; --count)
        {
            const int slot = in.next();
            requests.push_back({.slot = slot, .rows = in.list()});
        }
        in.end();
        (void)verified(own_, rounds(), requests);
        return;
    }
    case Settle:
    {
        const auto accepted = in.list();
        in.end();
        (void)settled(own_, link_, rounds(), std::vector<int>(accepted.begin(), accepted.end()));
        return;
    }
    default: throw std::runtime_error("unknown serving operation " + std::to_string(kind));
    }
}
} // namespace llaminar2
