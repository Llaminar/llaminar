/**
 * @file ServingRanks.h
 * @brief One serving session over the page pools of several ranks.
 *
 * With tensor parallelism every rank holds its own shard of the KV: its own
 * pool, page tables and prefix cache, for the same tokens. One rank runs the
 * session. Each operation of the session on seats or model goes to all ranks
 * before any of them carries it out, with the time it happens at. The pools
 * have equal numbers of frames, and an operation decides by nothing but the pool
 * and its arguments. So every rank reaches the same decision by itself, and no
 * page number ever crosses between ranks.
 *
 * Nothing trusts that. After an operation that decides something, all ranks
 * compare what they decided and what their pools look like. They do so before
 * the next forward, so a rank that differs cannot leave the others alone in a
 * collective. A difference ends the session: nobody can tell which rank is right.
 *
 * With a disk tier every rank has a file for its shard. Transfers end at
 * different times on different ranks, so the session's rank says which ones to
 * install next, and the others wait for theirs (PooledPrefixStore).
 */
#pragma once

#include "execution/prefix_cache/IPrefixRanks.h"
#include "execution/serving/ServingSession.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
/** @brief How the ranks of a session reach each other. */
class IServingRankLink : public IPrefixRanks
{
public:
    /** @brief Session rank: send one operation to all other ranks, in order. */
    virtual void publish(std::span<const std::int32_t> operation) = 0;
    /** @brief Replace @p words on every rank by those of the session's rank. All ranks call this together. */
    virtual void share(std::span<std::int32_t> words) = 0;
    /**
     * @brief Session rank: end all ranks, because one of them may already wait for this one.
     * Throws if it cannot.
     */
    [[noreturn]] virtual void abandon(const std::string &reason) = 0;
};

/** @brief What one rank of a session works on. All of it belongs to the rank. */
struct ServingRankState
{
    IServingRowExecutor *rows = nullptr;       ///< Forwards of this rank's shard.
    IPooledServingSeats *seats = nullptr;      ///< The seats of its pool.
    PooledServingSlotOwner *pool = nullptr;    ///< The pool itself.
    std::uint64_t *seconds = nullptr;          ///< The clock of the pool.
    int vocab = 0;
};

/**
 * @brief The session's view of all ranks: does everything on this rank and has the others do the same.
 *
 * It is executor and seats at once, so that no operation can miss the others.
 */
class ServingRankLeader final : public IServingRowExecutor, public IPooledServingSeats
{
public:
    /** @param clock Wall seconds; read once per operation. */
    ServingRankLeader(ServingRankState own, IServingRankLink &link, std::function<std::uint64_t()> clock);

    bool forwardServingRows(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override;
    /** Images are not split over ranks. */
    bool stagePromptRows(std::shared_ptr<const PromptEmbeddingRows> rows) override { return !rows; }
    const float *servingRowLogits(int row) const override { return own_.rows->servingRowLogits(row); }
    const ServingMTPBinding *servingMTP() const override { return mtp_binding_ ? &*mtp_binding_ : nullptr; }
    bool resetServingRow(int slot) override;
    IPooledServingSeats &seats() const override { return const_cast<ServingRankLeader &>(*this); }
    bool servingStepRefusedBeforeSubmission() const override { return own_.rows->servingStepRefusedBeforeSubmission(); }
    std::string servingRowError() const override { return own_.rows->servingRowError(); }

    PooledAdmission admissionVerdict(int prompt_rows, int peak_rows, std::string &reason) override;
    PooledSeatState open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &error) override;
    PooledSeatState resume(int slot, PooledServingObservation &seen, std::string &error) override;
    std::vector<std::size_t> planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override;
    std::size_t prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const override
    {
        return own_.seats->prefillChunk(slot, consumed, chunk);
    }
    void publishTerminal(int slot, std::span<const float> logits) override;
    bool retire(int slot, std::string &error) override;
    std::string failure(int slot) const override { return own_.seats->failure(slot); }
    PooledSuspensions suspensions() const override { return own_.seats->suspensions(); }
    void poll() override;
    bool ready() const override { return own_.seats->ready(); }
    bool busy() const override { return own_.seats->busy(); }
    void wait() const override { own_.seats->wait(); }

    /** @brief Write the prompts that are only in RAM, on every rank, because the server ends normally. */
    void persist();

private:
    /** @brief The MTP rounds of all ranks. The drafts are chosen here, one by one, and go to the others. */
    class Rounds final : public IServingMTPExecutor
    {
    public:
        Rounds(ServingRankLeader &ranks, IServingMTPExecutor &own) : ranks_(ranks), own_(own) {}
        bool bindServingMTP(PooledServingSlotOwner *, CPUServingMTPState *) override { return false; } // Every rank has bound its own.
        int maxServingDraftDepth() const override { return own_.maxServingDraftDepth(); }
        bool proposeServingDrafts(std::span<const ServingDraftRequest> requests) override;
        bool sharesVerifierAcrossDraftCounts() const override { return own_.sharesVerifierAcrossDraftCounts(); }
        bool forwardServingVerifier(std::span<const ServingVerifierRequest> requests) override;
        const float *servingVerifierLogits(int request, int row) const override { return own_.servingVerifierLogits(request, row); }
        bool settleServingVerifier(std::span<const int> accepted_rows) override;
        bool servingVerifierRefusedBeforeSubmission() const override { return own_.servingVerifierRefusedBeforeSubmission(); }
    private:
        ServingRankLeader &ranks_;
        IServingMTPExecutor &own_;
    };
    /**
     * @brief Send an operation, then carry it out here at the time that was sent.
     *
     * Once it is sent the other ranks count on this one, so an exception ends all of them.
     */
    template <class Operation>
    auto everywhere(std::int32_t kind, std::vector<std::int32_t> arguments, Operation operation);
    ServingRankState own_;
    IServingRankLink &link_;
    std::function<std::uint64_t()> clock_;
    std::optional<Rounds> rounds_;
    std::optional<ServingMTPBinding> mtp_binding_;
};

/** @brief Every other rank: carries out what the leader sends. */
class ServingRankFollower final
{
public:
    ServingRankFollower(ServingRankState own, IServingRankLink &link);
    /**
     * @brief Carry out one published operation.
     * @throws std::runtime_error When it is malformed, when a forward fails, or when the ranks differ.
     */
    void run(std::span<const std::int32_t> operation);

private:
    IServingMTPExecutor &rounds() const;
    ServingRankState own_;
    IServingRankLink &link_;
    std::vector<float> no_logits_; ///< Only the leader reads kept logits; the others keep the place.
};
} // namespace llaminar2
