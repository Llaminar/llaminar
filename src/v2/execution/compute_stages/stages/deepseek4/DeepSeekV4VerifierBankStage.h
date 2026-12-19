/**
 * @file DeepSeekV4VerifierBankStage.h
 * @brief Typed participant-local target verification over committed reads and disjoint tentative outputs.
 *
 * The exact-width retained leaf borrows one original frontier. It may
 * write tentative state but can never publish accepted rows or advance it.
 */
#pragma once

#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/qwen4exp/Qwen4ExpPreparedStorage.h"
#include "kernels/deepseek4/DeepSeekV4VerifierCompressor.h"
#include "kernels/deepseek4/DeepSeekV4VerifierIndexer.h"
#include "kernels/deepseek4/DeepSeekV4VerifierSparseAttention.h"

namespace llaminar2 { class BufferArena; }

namespace llaminar2::deepseek4
{
/** @brief Keep exact grouped bank operands distinct from the ordinary cache mutator. */
class DeepSeekV4VerifierBankStage final : public IComputeStage
{
public:
    /** @brief Fixed physical leaf shape and original read-only controller word. */
    struct Frame
    {
        int rows;           ///< Exact leaf width including the anchor.
        int contextLimit;   ///< Admitted request context, not backing capacity.
        int window;         ///< Original attention ring capacity.
        Qwen4ExpNativeIntInput originalFrontier; ///< Read-only until accepted-prefix publication.
    };
    /** @brief Preserve the current QAT key separately from its packed pending record. */
    struct PackRaw
    {
        PackedKVEntryFormat format;
        Qwen4ExpFloatBinding current;
        Qwen4ExpIntBinding pending;
    };
    /** @brief Write only original compressor geometry's tentative carry and completed records. */
    struct Compress
    {
        CompressorGeometry geometry;
        RopePolicy rope;
        float epsilon;
        Qwen4ExpFloatBinding pendingKV, pendingGate;
        Qwen4ExpImmutableWeightBinding ape, gain;
        Qwen4ExpFloatBinding committedKV, committedScore;
        std::optional<Qwen4ExpIntBinding> pendingPool; ///< Absent when the context cannot complete a block.
    };
    /** @brief Two physically disjoint roots from one original compressed stream. */
    struct PackedPool
    {
        Qwen4ExpIntBinding committed, pending;
    };
    /** @brief Select stable causal CSA top-k over committed and tentative packed records. */
    struct Select
    {
        int heads, topK;
        PackedIndexerKeyFormat format;
        float weightScale;
        Qwen4ExpFloatBinding query, weights;
        std::optional<PackedPool> pool;
        Qwen4ExpIntBinding selected;
        Qwen4ExpFloatBinding scores; ///< CPU heap or original CUDA score plane.
        std::optional<Qwen4ExpIntBinding> offsets; ///< CUDA live score prefix.
    };
    /** @brief Compute original-order sparse attention over the read-only causal view. */
    struct Attend
    {
        int heads, ratio, topK;
        PackedKVEntryFormat format;
        float scale;
        RopePolicy rope;
        Qwen4ExpFloatBinding query, currentKeys;
        Qwen4ExpImmutableWeightBinding sinks;
        Qwen4ExpIntBinding committedRaw;
        std::optional<Qwen4ExpIntBinding> pendingRaw; ///< Absent for the exact singleton reader.
        std::optional<PackedPool> pool;
        std::optional<Qwen4ExpIntBinding> selected; ///< CSA only.
        Qwen4ExpFloatBinding output;
        std::optional<Qwen4ExpFloatBinding> partial; ///< CUDA original serial split layout.
        std::optional<Qwen4ExpIntBinding> offsets; ///< CUDA live split prefix.
    };
    using Operation = std::variant<PackRaw, Compress, Select, Attend>;

    /**
     * @brief Authenticate all cold views and seal original addresses before executing a leaf.
     * @param participant Original local CPU or CUDA participant.
     * @param arena Exact admitted coherence authority for every activation or bank view.
     * @param frame Exact child geometry and borrowed original frontier.
     * @param operation One verifier operation with preallocated, typed operands.
     */
    DeepSeekV4VerifierBankStage(DeviceId participant, const BufferArena &arena, Frame frame, Operation operation);

    /** @brief Evaluate exactly the selected grouped operation without changing committed state. */
    bool execute(IDeviceContext *context) override;
    /** @brief Seal physical storage on the exact native recording stream. */
    bool prepareGraphLaunch(IDeviceContext *context, void *stream) override;
    /** @return CUDA views are bound only during cold recording preparation. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override;
    /** @return A cold seal allows capture on this participant. */
    bool supportsGraphCaptureAfterLaunchPreparation() const override;
    /** @return Whether this CUDA stage has its exact recording owner. */
    bool isGraphCapturable() const override;
    /** @return Operation-specific profiler classification. */
    ComputeStageType type() const override;
    /** @return Stable verifier-only operation name. */
    std::string name() const override;
    /** @return True only for the owning participant backend. */
    bool supportsBackend(ComputeBackendType backend) const override;
    /** @return Original root dependencies; section offsets are part of the immutable identity. */
    StageBufferContract bufferContract() const override;
    /** @return Immutable geometry, storage addresses and frontier cell identity, excluding contents. */
    std::uint64_t graphCaptureVariantSignature() const override;
    /** @return Zero results are legitimate for input data or inactive compressed boundaries. */
    bool allowsZeroOutput() const override { return true; }

protected:
    /** @return Static metadata only; never inspect a tentative bank for diagnostics. */
    StageDumpInfo buildDumpInfoImpl() const override;

private:
    enum class Access { Read, Write, InOut };
    /** @brief One native subview with checked extent and a single canonical buffer authority. */
    struct Port
    {
        TensorBase *root;
        BufferId id;
        std::size_t offset, bytes;
        Access access;
    };
    /** @brief Check a nonempty interval, rejecting ambiguous identities and writable aliases. */
    template<TensorType Type> void add(const BufferArena &, Qwen4ExpArenaBinding<Type>, std::size_t bytes, Access);
    /** @brief Check immutable FP32 extent and record the original weight as an explicit input. */
    void add(Qwen4ExpImmutableWeightBinding, std::size_t elements);
    /** @brief Declare raw pack ports and original record format. */
    void declare(const BufferArena &, const PackRaw &);
    /** @brief Declare exact carry ports and maximum pending completion slots. */
    void declare(const BufferArena &, const Compress &);
    /** @brief Declare original and tentative pool roots without treating capacity as live work. */
    void declarePool(const BufferArena &, const std::optional<PackedPool> &, CompressedStream, int ratio, int entryBytes);
    /** @brief Declare the shortlist and bounded CPU selection heap. */
    void declare(const BufferArena &, const Select &);
    /** @brief Declare source-owned sparse operands and a disjoint output. */
    void declare(const BufferArena &, const Attend &);
    /** @return Exact native address of an already authenticated interval. */
    template<class T, TensorType Type> T *address(Qwen4ExpArenaBinding<Type>) const;
    /** @return Native FP32 address of the original immutable operand. */
    const float *address(Qwen4ExpImmutableWeightBinding) const;
    /** @return Family frame derived from the exact live original CPU frontier. */
    DeepSeekV4VerifierFrame cpuFrame() const;
    /** @return Exact visible committed and pending prefixes for the given packed record format. */
    DeepSeekV4VerifierPackedKeys cpuPool(const std::optional<PackedPool> &, DeepSeekV4VerifierRange, int entryBytes) const;
    /** @brief Execute the exact-width raw pack into the disjoint pending interval. */
    void run(const PackRaw &) const;
    /** @brief Execute original carry/APE arithmetic and only live pool completions. */
    void run(const Compress &) const;
    /** @brief Execute original score/select arithmetic only on visible keys. */
    void run(const Select &) const;
    /** @brief Execute exact causal sparse work in the original serial arithmetic order. */
    void run(const Attend &) const;

#ifdef HAVE_CUDA
    /** @brief Record only the selected typed operation, never publish the frontier. */
    void recordCUDA(const PackRaw &, void *) const;
    void recordCUDA(const Compress &, void *) const;
    void recordCUDA(const Select &, void *) const;
    void recordCUDA(const Attend &, void *) const;
#endif
    /** @brief Authenticate materialized bank addresses and exclude frontier aliasing before recording. */
    void sealStorage();
    void *recordingStream_ = nullptr;
    const Frame frame_;
    const Operation operation_;
    std::vector<Port> ports_; ///< Declared only at cold graph construction.
    std::vector<const TensorBase *> weights_; ///< Borrowed immutable operands from the target graph.
    std::optional<Qwen4ExpPreparedStorage> storage_; ///< Validated physical CPU root identities.
};
} // namespace llaminar2::deepseek4
