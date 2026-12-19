/**
 * @file DeepSeekV4DSparkVerification.h
 * @brief Numerical contract for DSpark probability-ratio acceptance and residual recovery.
 *
 * The target row belongs to the exact proposed history and the draft row to
 * the realized Markov predecessor. They need not use the same truncation or
 * even the same probability layout. The controller consumes the row result;
 * neither row sampling routine has authority to publish model state.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_DSPARK_HD __host__ __device__ inline
#else
#define LLAMINAR_DSPARK_HD inline
#endif

namespace llaminar2::deepseek4
{
/** @brief Separate the actual draft proposals from target sample/acceptance/residual purposes. */
inline constexpr std::uint64_t kDSparkMarkovRNGDomain = 0xD1B54A32D192ED03ull;

/** @brief One authenticated target/draft support, dense in token order or compact in sampler order. */
class DSparkProbabilityRow
{
public:
    /** @return Dense support; row offsets are token IDs. All live probabilities fit `vocab`. */
    [[nodiscard]] static LLAMINAR_DSPARK_HD DSparkProbabilityRow dense(const float *mass, int vocab)
    {
        return DSparkProbabilityRow(nullptr, mass, vocab, vocab, Layout::Dense);
    }

    /** @return Compact support with unique in-range IDs; -1 denotes a zero-mass inactive slot. */
    [[nodiscard]] static LLAMINAR_DSPARK_HD DSparkProbabilityRow compact(
        const std::int32_t *ids, const float *mass, int slots, int vocab)
    {
        return DSparkProbabilityRow(ids, mass, slots, vocab, Layout::Compact);
    }

    /** @return Whether the producer has bound all arrays of this representation. */
    [[nodiscard]] LLAMINAR_DSPARK_HD bool valid() const
    {
        return mass_ && size_ > 0 && size_ <= vocab_ && (layout_ == Layout::Dense || ids_);
    }
    /** @return Storage extent of this support, not another row's top-k policy. */
    [[nodiscard]] LLAMINAR_DSPARK_HD int size() const { return size_; }
    /** @return Number of tokens in the shared vocabulary. */
    [[nodiscard]] LLAMINAR_DSPARK_HD int vocab() const { return vocab_; }
    /** @return Token ID at a caller-checked slot. */
    [[nodiscard]] LLAMINAR_DSPARK_HD int id(int slot) const { return layout_ == Layout::Dense ? slot : ids_[slot]; }
    /** @return Immutable mass for the given support slot. */
    [[nodiscard]] LLAMINAR_DSPARK_HD float mass(int slot) const { return mass_[slot]; }
    /** @return The nonnegative mass for this token (zero if outside support). */
    [[nodiscard]] LLAMINAR_DSPARK_HD float at(int token) const
    {
        if (token < 0 || token >= vocab_) return 0.0f;
        if (layout_ == Layout::Dense) return mass_[token];
        for (int i = 0; i < size_; ++i)
            if (ids_[i] == token) return mass_[i];
        return 0.0f;
    }

private:
    enum class Layout : std::uint8_t { Dense, Compact };
    /** @brief Bind one representation; only typed factories may construct it. */
    LLAMINAR_DSPARK_HD DSparkProbabilityRow(const std::int32_t *ids, const float *mass, int size, int vocab, Layout layout)
        : ids_(ids), mass_(mass), size_(size), vocab_(vocab), layout_(layout) {}
    const std::int32_t *ids_;
    const float *mass_;
    int size_, vocab_;
    Layout layout_;
};

/** @brief Raw independent draws from the request's accept and residual purposes, each in [0,1). */
struct DSparkVerificationDraws { float accept, residual; };

/** @brief Typed verification outcome; invalid numerical input cannot become an accepted token. */
enum class DSparkVerificationDecision : std::uint8_t { Invalid, Accepted, Corrected };

/** @brief One accepted proposal or freshly drawn correction, with detached diagnostic probability. */
struct DSparkVerificationRow
{
    DSparkVerificationDecision decision = DSparkVerificationDecision::Invalid;
    int token = -1;
    double acceptProbability = 0.0;
};

/**
 * @brief Compute the exact row mass in published support order.
 * @return Positive mass, or zero for malformed/non-normalizable operands.
 * @details Use double sum for FP32 probabilities, including slightly
 * unnormalized compact tables: the verifier must evaluate the distribution
 * the sampler actually used, not assume a stored sum of exactly 1.
 */
[[nodiscard]] LLAMINAR_DSPARK_HD double dsparkProbabilityMass(const DSparkProbabilityRow &row)
{
    if (!row.valid()) return 0.0;
    double total = 0.0;
    for (int i = 0; i < row.size(); ++i)
    {
        const float mass = row.mass(i);
        const int id = row.id(i);
        if (!(mass >= 0.0f && mass <= 1.0f) || id < -1 || id >= row.vocab() || (id < 0 && mass != 0.0f))
            return 0.0;
        total += mass;
    }
    return total;
}

/**
 * @brief Sample the exact stored probability law, ignoring inactive and zero slots.
 * @return Token ID, or -1 on invalid input. Normalization uses the same mass rule as verification.
 */
[[nodiscard]] LLAMINAR_DSPARK_HD int sampleDSparkProbabilityRow(const DSparkProbabilityRow &row, float draw)
{
    const double total = dsparkProbabilityMass(row);
    if (!(total > 0.0 && draw >= 0.0f && draw < 1.0f)) return -1;
    const double threshold = draw * total;
    double prefix = 0.0;
    for (int i = 0; i < row.size(); ++i)
    {
        if (!(row.mass(i) > 0.0f)) continue;
        prefix += row.mass(i);
        if (threshold < prefix) return row.id(i);
    }
    return -1;
}

/** @return Positive residual mass for this target support slot; zero may never win a draw. */
[[nodiscard]] LLAMINAR_DSPARK_HD double dsparkResidualMass(
    const DSparkProbabilityRow &target, double pMass, const DSparkProbabilityRow &draft, double qMass, int slot)
{
    const int token = target.id(slot);
    if (token < 0) return 0.0;
    const double residual = target.mass(slot) / pMass - draft.at(token) / qMass;
    return residual > 0.0 ? residual : 0.0;
}

/** @brief Normalized comparison and support totals; zero mass means invalid source data. */
struct DSparkProbabilityComparison
{
    double pMass = 0.0, qMass = 0.0;
    double accept = 0.0;

    /** @return True when both exact supports were validated and the proposal has positive q. */
    [[nodiscard]] LLAMINAR_DSPARK_HD bool valid() const { return pMass > 0.0 && qMass > 0.0; }
};

/**
 * @brief Normalize the actual sampler rows and compute min(1,p(x)/q(x)).
 * @details Shared by the ordered scalar oracle and the CUDA parallel compact residual path.
 */
[[nodiscard]] LLAMINAR_DSPARK_HD DSparkProbabilityComparison compareDSparkProbabilityRows(
    const DSparkProbabilityRow &target, const DSparkProbabilityRow &draft, int proposal, DSparkVerificationDraws draws)
{
    if (target.vocab() != draft.vocab() || proposal < 0 || proposal >= draft.vocab() ||
        !(draws.accept >= 0.0f && draws.accept < 1.0f && draws.residual >= 0.0f && draws.residual < 1.0f))
        return {};
    const double pMass = dsparkProbabilityMass(target), qMass = dsparkProbabilityMass(draft);
    const double q = qMass > 0.0 ? draft.at(proposal) / qMass : 0.0;
    if (!(pMass > 0.0 && q > 0.0)) return {};
    const double ratio = (target.at(proposal) / pMass) / q;
    return {pMass, qMass, ratio < 1.0 ? ratio : 1.0};
}

/**
 * @brief Reference-order CPU/device row decision for compact or dense support.
 * @details On rejection, sample the genuine (p-q)+ law. In particular a
 * zero threshold does not admit a zero-probability token and impossible
 * residual mass returns invalid rather than sampling a substitute law.
 */
[[nodiscard]] LLAMINAR_DSPARK_HD DSparkVerificationRow verifyDSparkProbabilityRow(
    const DSparkProbabilityRow &target, const DSparkProbabilityRow &draft, int proposal, DSparkVerificationDraws draws)
{
    const auto comparison = compareDSparkProbabilityRows(target, draft, proposal, draws);
    if (!comparison.valid()) return {};
    const auto [pMass, qMass, accept] = comparison;
    if (draws.accept < accept) return {DSparkVerificationDecision::Accepted, proposal, accept};

    double total = 0.0;
    for (int i = 0; i < target.size(); ++i) total += dsparkResidualMass(target, pMass, draft, qMass, i);
    if (!(total > 0.0)) return {};
    const double threshold = draws.residual * total;
    double prefix = 0.0;
    for (int i = 0; i < target.size(); ++i)
    {
        const double mass = dsparkResidualMass(target, pMass, draft, qMass, i);
        if (!(mass > 0.0)) continue;
        prefix += mass;
        if (threshold < prefix) return {DSparkVerificationDecision::Corrected, target.id(i), accept};
    }
    return {};
}

/**
 * @brief Verify a proposal against the ordinary serial-equivalent target argmax.
 * @param targetArgmax Deterministically tie-broken target token from this exact history.
 * @param proposal Draft token whose matching forward row may become durable.
 * @param vocab Authenticated shared vocabulary extent.
 * @return The same tentative outcome consumed by stochastic publication, without any draw.
 */
[[nodiscard]] LLAMINAR_DSPARK_HD DSparkVerificationRow verifyDSparkGreedyRow(int targetArgmax, int proposal, int vocab)
{
    if (targetArgmax < 0 || targetArgmax >= vocab || proposal < 0 || proposal >= vocab) return {};
    if (targetArgmax == proposal) return {DSparkVerificationDecision::Accepted, proposal, 1.0};
    return {DSparkVerificationDecision::Corrected, targetArgmax, 0.0};
}

/** @brief A correction can be emitted before its target row is consumed; a bonus cannot. */
enum class DSparkAnchorVisibility : std::uint8_t { PendingOutput, AlreadyEmitted };

/** @brief An admitted budget either ends the request or limits one publication window. */
enum class DSparkBudgetBoundary : std::uint8_t { Terminal, PublicationWindow };

/** @brief No rejected verifier row is admitted to the durable target or draft context. */
enum class DSparkPublicationEnd : std::uint8_t
{
    Invalid, Terminal, CorrectionPending, BonusRequired, PauseWithCorrection, PauseWithBonus
};

/** @brief Only the original controller can supply the logical transaction bounds. */
struct DSparkPublicationBounds
{
    int anchor;
    DSparkAnchorVisibility anchorVisibility;
    int remainingOutputs;                  ///< Excludes an already-emitted anchor.
    int remainingContext;                  ///< Includes the anchor's uncommitted target row.
    int vocab;                             ///< Exact shared vocabulary, for consumed result validation.
    int proposals;
    const std::int32_t *stopTokens;
    int stopCount;
    DSparkBudgetBoundary budgetBoundary = DSparkBudgetBoundary::Terminal;
};

/** @brief Pure plan; output publication, bank writes and frontier advancement happen on the owning timeline. */
struct DSparkPublicationPlan
{
    DSparkPublicationEnd end = DSparkPublicationEnd::Invalid;
    int emitted = 0;
    int accepted = 0;
    int targetRowsToCommit = 0;
    int consumedDecisions = 0;
    int correction = -1; ///< Already-emitted token that still needs a target row, unless terminal.
};

/** @brief Read the genuine stochastic results, stopping at the first uncommitted proposal. */
struct DSparkStochasticPublicationRows
{
    const DSparkVerificationRow *decisions;
    /** @return Whether all live results have a producer address before publication. */
    [[nodiscard]] LLAMINAR_DSPARK_HD bool bound() const { return decisions != nullptr; }
    /** @return The tentative comparison produced for this row. */
    [[nodiscard]] LLAMINAR_DSPARK_HD DSparkVerificationRow read(int i, int) const { return decisions[i]; }
};

/** @brief Compare raw ordinary target argmax IDs without allocating a row decision buffer. */
struct DSparkGreedyPublicationRows
{
    const std::int32_t *targetArgmax;
    const std::int32_t *proposals;
    /** @return Whether both producers supplied this exact history's token IDs. */
    [[nodiscard]] LLAMINAR_DSPARK_HD bool bound() const { return targetArgmax && proposals; }
    /** @return The target argmax under the original proposal history, without any draw. */
    [[nodiscard]] LLAMINAR_DSPARK_HD DSparkVerificationRow read(int i, int vocab) const
    { return verifyDSparkGreedyRow(targetArgmax[i], proposals[i], vocab); }
};

/** @return True only for a token in the request's explicit stop-ID set. */
[[nodiscard]] LLAMINAR_DSPARK_HD bool dsparkIsStop(const DSparkPublicationBounds &in, int token)
{
    for (int i = 0; i < in.stopCount; ++i)
        if (in.stopTokens[i] == token) return true;
    return false;
}

/**
 * @brief Derive the only valid target/draft publication prefix without sampling unneeded terminal work.
 * @details Input rows are `[anchor, proposed...]`. An accepted token owns
 * its corresponding target row; a correction has only an output receipt
 * until the next exact target transaction. A bonus is required only if this
 * prefix consumed all comparisons and a further output is still possible,
 * either now or after an explicitly admitted publication pause. EOS and
 * context exhaustion are terminal even when they coincide with a window edge.
 */
template <class Rows>
[[nodiscard]] LLAMINAR_DSPARK_HD DSparkPublicationPlan planDSparkPublication(const DSparkPublicationBounds &in, Rows rows)
{
    if (in.anchor < 0 || in.anchor >= in.vocab || in.remainingOutputs <= 0 || in.remainingContext <= 0 ||
        in.proposals < 0 || in.proposals >= in.remainingContext || (in.proposals > 0 && !rows.bound()) ||
        in.stopCount < 0 || (in.stopCount > 0 && !in.stopTokens) ||
        (in.budgetBoundary != DSparkBudgetBoundary::Terminal && in.budgetBoundary != DSparkBudgetBoundary::PublicationWindow) ||
        (in.anchorVisibility != DSparkAnchorVisibility::PendingOutput &&
         in.anchorVisibility != DSparkAnchorVisibility::AlreadyEmitted))
        return {};
    DSparkPublicationPlan out;
    out.emitted = in.anchorVisibility == DSparkAnchorVisibility::PendingOutput ? 1 : 0;
    out.targetRowsToCommit = 1;
    const auto boundary = [&](int token) {
        if (dsparkIsStop(in, token) || out.targetRowsToCommit == in.remainingContext)
            return DSparkPublicationEnd::Terminal;
        if (out.emitted != in.remainingOutputs)
            return DSparkPublicationEnd::Invalid; // Keep selecting this transaction's consumed rows.
        if (in.budgetBoundary == DSparkBudgetBoundary::Terminal)
            return DSparkPublicationEnd::Terminal;
        return out.correction >= 0 ? DSparkPublicationEnd::PauseWithCorrection : DSparkPublicationEnd::PauseWithBonus;
    };
    if (const auto end = boundary(in.anchor); end != DSparkPublicationEnd::Invalid)
    {
        out.end = end;
        return out;
    }
    for (int i = 0; i < in.proposals; ++i)
    {
        const auto row = rows.read(i, in.vocab);
        if (row.token < 0 || row.token >= in.vocab || row.decision == DSparkVerificationDecision::Invalid) return {};
        ++out.consumedDecisions;
        ++out.emitted;
        if (row.decision == DSparkVerificationDecision::Accepted)
        {
            ++out.accepted;
            ++out.targetRowsToCommit;
        }
        else if (row.decision == DSparkVerificationDecision::Corrected)
            out.correction = row.token;
        else return {};
        if (const auto end = boundary(row.token); end != DSparkPublicationEnd::Invalid)
        {
            out.end = end;
            return out;
        }
        if (out.correction >= 0)
        {
            out.end = DSparkPublicationEnd::CorrectionPending;
            return out;
        }
    }
    out.end = DSparkPublicationEnd::BonusRequired;
    return out;
}

/** @brief Stable device views for resolving the tentative prefix of one exact executed target leaf. */
struct DSparkCUDAPublicationArgs
{
    int contextLimit;                         ///< Admitted context bound of the original request.
    int vocab;                                ///< Authenticated shared vocabulary.
    int verifierRows;                         ///< Exact executed target rows including the anchor.
    const std::int32_t *targetInputRows;      ///< Original depth selector result; checked against this leaf.
    const std::int32_t *frontier;             ///< Canonical pre-transaction target frontier; never written here.
    const std::int32_t *remainingOutputs;
    const std::int32_t *anchor;
    const std::int32_t *leadingOutputAlreadyEmitted;
    const std::int32_t *stopIds;
    int stopCount;
    DSparkPublicationPlan *tentative;         ///< Sole tentative prefix; not response/target state publication.
};

/**
 * @brief Derive the tentative accepted prefix and next device branch after verification.
 * @param args Exact executed leaf and immutable device control operands.
 * @param rows The exact produced greedy or stochastic rows; a zero-width comparison may omit storage.
 * @param exactStream Original non-default native stream ordered after decisions.
 * @details This edge samples no bonus and does not advance canonical state.
 * `BonusRequired` routes to an exact later leaf, never to a host decision.
 */
void runCUDADeepSeekV4DSparkPlanPublication(const DSparkCUDAPublicationArgs &args,
    DSparkStochasticPublicationRows rows, void *exactStream);

/** @copydoc runCUDADeepSeekV4DSparkPlanPublication(const DSparkCUDAPublicationArgs &,DSparkStochasticPublicationRows,void *) */
void runCUDADeepSeekV4DSparkPlanPublication(const DSparkCUDAPublicationArgs &args,
    DSparkGreedyPublicationRows rows, void *exactStream);
} // namespace llaminar2::deepseek4

#undef LLAMINAR_DSPARK_HD
