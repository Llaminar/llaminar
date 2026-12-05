/**
 * @file DeepSeekV4VerifierBankPublicationStage.h
 * @brief An accepted-prefix publication edge from pending records to the original target cache.
 *
 * This stage binds only original cache regions and the admitted pending roots.
 * The CPU literal-run publisher allocates nothing during the transaction,
 * which retains sole ownership of receipt and frontier words.
 */
#pragma once

#include "DeepSeekV4AuxiliaryState.h"
#include "DeepSeekV4SpeculativeBankPublicationCPU.h"
#include "DeepSeekV4VerifierWorkspace.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/qwen4exp/Qwen4ExpPreparedStorage.h"

#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace llaminar2
{
class BufferArena;
class ComputeGraph;
}

namespace llaminar2::deepseek4
{
/** @brief Read-only control words borrowed from one ordered original transaction. */
struct DeepSeekV4VerifierBankReceipt
{
    DeviceId owner;
    const std::int32_t *originalFrontier;  ///< Pre-transaction canonical target frontier.
    const std::int32_t *executedRows;      ///< Actual selected verifier width, including its initial input.
    const std::int32_t *acceptedRows;      ///< Target input rows committed, not emitted response tokens.
};

/** @brief Publish the accepted target prefix, but never advance the target/cache/response frontier. */
class DeepSeekV4VerifierBankPublicationStage final : public IComputeStage
{
public:
    /**
     * @brief Bind accepted writes to the original cache that owns the committed target banks.
     * @param arena Exact participant arena retaining those original roots and the pending workspace.
     * @param workspace Same sealed pending geometry used by every verifier child.
     * @param cache Original cache, with its initialized DeepSeek-V4 auxiliary owner attached.
     * @param receipt Ordered device/CPU controller fields; no writable cache pointers are returned.
     * @return Cold stage owning only the accepted-bank publication edge; frontier remains with the parent.
     */
    [[nodiscard]] static std::unique_ptr<DeepSeekV4VerifierBankPublicationStage> fromOriginalCache(
        BufferArena &arena, const DeepSeekV4VerifierWorkspace &workspace,
        const IKVCache &cache, DeepSeekV4VerifierBankReceipt receipt);

    /**
     * @brief Seal original/draft-disjoint arena declarations before workspace admission.
     * @details The literal bank-layout fixture has no cache payload and uses this lower-level
     * boundary. Real target graphs must bind through fromOriginalCache().
     * @param arena Participant arena owning the committed and pending roots.
     * @param workspace Same bank geometry used by every exact-width verifier child.
     * @param original Borrowed committed regions as declared by the original target cache, in layer order.
     * @param receipt Exact ordered original transaction control words on the participant.
     */
    DeepSeekV4VerifierBankPublicationStage(BufferArena &arena, const DeepSeekV4VerifierWorkspace &workspace,
        std::span<const DeepSeekV4AuxiliaryState::Layer> original, DeepSeekV4VerifierBankReceipt receipt);

    /** @brief Publish the accepted original input prefix on the actual owner. */
    bool execute(IDeviceContext *context) override;
    /** @return Existing typed speculative state-publication lane. */
    ComputeStageType type() const override { return ComputeStageType::MTP_SPEC_STATE_PUBLICATION; }
    /** @return Distinct profiler name for the target bank edge. */
    std::string name() const override { return "deepseek4_verifier_accepted_banks"; }
    /** @return True only for the selected participant's native backend. */
    bool supportsBackend(ComputeBackendType backend) const override;
    /** @return Immutable original root IDs with inputs on pending and writes on committed backing. */
    StageBufferContract bufferContract() const override { return contract_; }
    /** @return Complete declaration identity; physical binds are validated without reading live state. */
    std::uint64_t graphCaptureVariantSignature() const override;
    /** @return An empty accepted prefix is a valid no-compute transaction edge. */
    bool allowsZeroOutput() const override { return true; }

protected:
    /** @return Only stable receipt geometry, never execution values or bank snapshots. */
    StageDumpInfo buildDumpInfoImpl() const override;

private:
    /** @brief One active pending/committed pair; adjacencies preserve original arena byte geometry. */
    struct Bank
    {
        std::size_t layer;
        DeepSeekV4PendingBank kind;
        DeepSeekV4PendingBankView pending;
        std::shared_ptr<TensorBase> original;
        std::size_t originalOffset;
    };
    /** @brief Bind CPU's original native spans once; subsequent publishes allocate nothing. */
    void prepareCPU();
    /** @brief Check control receipt pointers do not alias any bank allocation. */
    void requireSeparateReceipt() const;
    static constexpr auto kBankCount = DeepSeekV4SpeculativeBankPublicationCPU::kBankCount;
    const DeepSeekV4SpeculativeBankLayout layout_;
    const DeepSeekV4VerifierBankReceipt receipt_;
    std::array<std::shared_ptr<TensorBase>, kBankCount> pendingRoots_;
    std::vector<Bank> banks_;
    StageBufferContract contract_;
    std::optional<Qwen4ExpPreparedStorage> storage_;
    std::optional<DeepSeekV4SpeculativeBankPublicationCPU> cpu_;
};

/**
 * @brief Append the accepted-bank stage after all tentative producers and the decision reducer.
 * @param graph Existing participant-local transaction graph.
 * @param stage Cold publisher bound to the same original arena owner.
 * @param tentativeEnds Terminal producer edges that make every required bank byte ready.
 * @param decision Selected-width reducer edge owning the accepted-prefix receipt.
 * @return Explicit bank-ready edge to join with committed draft context before frontier publication.
 */
[[nodiscard]] std::string appendDeepSeekV4VerifierBankPublication(ComputeGraph &graph,
    std::unique_ptr<DeepSeekV4VerifierBankPublicationStage> stage,
    std::span<const std::string> tentativeEnds, const std::string &decision);
} // namespace llaminar2::deepseek4
