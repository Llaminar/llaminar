/**
 * @file DeepSeekV4VerifierBankStage.h
 * @brief Typed participant-local target verification over committed reads and disjoint tentative outputs.
 *
 * The exact-width retained leaf borrows one original frontier. It may
 * write tentative state but can never publish accepted rows or advance it.
 */
#pragma once

#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/StageValueBindings.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "kernels/deepseek4/DeepSeekV4VerifierCompressor.h"
#include "kernels/deepseek4/DeepSeekV4VerifierDecodeRows.h"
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
        NativeIntInput originalFrontier; ///< Read-only until accepted-prefix publication.
    };
    /** @brief Preserve the current QAT key separately from its packed pending record. */
    struct PackRaw
    {
        PackedKVEntryFormat format;
        FloatBinding current;
        IntBinding pending;
    };
    /** @brief Write only original compressor geometry's tentative carry and completed records. */
    struct Compress
    {
        CompressorGeometry geometry;
        RopePolicy rope;
        float epsilon;
        FloatBinding pendingKV, pendingGate;
        ImmutableWeightBinding ape, gain;
        FloatBinding committedKV, committedScore;
        std::optional<IntBinding> pendingPool; ///< Absent when the context cannot complete a block.
    };
    /** @brief Two physically disjoint roots from one original compressed stream. */
    struct PackedPool
    {
        IntBinding committed, pending;
    };
    /** @brief Select stable causal CSA top-k over committed and tentative packed records. */
    struct Select
    {
        int heads, topK;
        PackedIndexerKeyFormat format;
        float weightScale;
        FloatBinding query, weights;
        std::optional<PackedPool> pool;
        IntBinding selected;
        FloatBinding scores; ///< CPU heap or original CUDA score plane.
    };
    /** @brief Compute original-order sparse attention over the read-only causal view. */
    struct Attend
    {
        int heads, ratio, topK;
        PackedKVEntryFormat format;
        float scale;
        RopePolicy rope;
        FloatBinding query, currentKeys;
        ImmutableWeightBinding sinks;
        IntBinding committedRaw;
        std::optional<IntBinding> pendingRaw; ///< Absent for the exact singleton reader.
        std::optional<PackedPool> pool;
        std::optional<IntBinding> selected; ///< CSA only.
        FloatBinding output;
        std::optional<FloatBinding> partial; ///< CUDA original serial split layout.
    };
    /**
     * @brief All attention state of a layer whose rows run as ordinary decode rows (DeepSeekV4VerifierDecodeRows.h). CUDA only.
     *
     * The committed ring, pools and carries are written by the rows themselves. No tentative record exists.
     */
    struct DecodeRows
    {
        struct Carry
        {
            CompressorGeometry geometry;
            RopePolicy rope;
            float epsilon;
            FloatBinding projectedKV, projectedScore;
            ImmutableWeightBinding ape, gain;
            std::optional<FloatBinding> committedKV, committedScore; ///< Absent like DecodeRows::ring.
            std::optional<IntBinding> committedPool;
        };
        struct Index
        {
            int heads, topK;
            PackedIndexerKeyFormat format;
            float weightScale;
            FloatBinding query, weights, scores;
            IntBinding selected;
        };
        int heads, ratio;
        PackedKVEntryFormat format;
        float scale;
        RopePolicy rope;
        FloatBinding query, currentKeys;
        ImmutableWeightBinding sinks;
        std::optional<IntBinding> ring; ///< Absent for rows of different requests: their state is that of their seats (PreAttentionSeats), not of the arena.
        std::optional<Carry> attention, indexer;
        std::optional<Index> index;
        FloatBinding output, partial;
    };
    using Operation = std::variant<PackRaw, Compress, Select, Attend, DecodeRows>;

    /**
     * @brief Authenticate all cold views and seal original addresses before executing a leaf.
     * @param participant Original local CPU or CUDA participant.
     * @param arena Exact admitted coherence authority for every activation or bank view.
     * @param frame Exact child geometry and borrowed original frontier.
     * @param operation One verifier operation with preallocated, typed operands.
     */
    DeepSeekV4VerifierBankStage(DeviceId participant, const BufferArena &arena, Frame frame, Operation operation);

#ifdef HAVE_CUDA
    /** @brief Operands of one CUDA verifier kernel. */
    using NativeOperation = std::variant<DeepSeekV4CUDAVerifierPackRaw, DeepSeekV4CUDAVerifierCompressor,
        DeepSeekV4CUDAVerifierIndexer, DeepSeekV4CUDAVerifierSparseAttention, DeepSeekV4CUDAVerifierDecodeRows>;
    /** @return A new cold owner of the same declaration, for the grid that absorbs this stage. */
    [[nodiscard]] std::unique_ptr<DeepSeekV4VerifierBankStage> forPreSum() const;
    /** @return Sealed native operands. Valid after prepareGraphLaunch. */
    [[nodiscard]] NativeOperation nativeOperation() const;
    /** @brief Check every root that @p region reads from outside or writes through this member. */
    void requireOperands(const StageGPUExecution &execution, const StageBufferContract &region) const;
    /** @brief Publish the tentative roots that this member wrote. */
    void publishOutputs(const StageGPUExecution &execution) const;
    /** @brief Fail if a sealed address changed. */
    void validateStorage() const { storage_->validate(); }
#endif
    /** @return Whether this stage has the operation @p Role. */
    template <class Role> [[nodiscard]] bool holds() const noexcept { return std::holds_alternative<Role>(operation_); }
    /** @return Exact rows of this leaf. */
    [[nodiscard]] int rows() const noexcept { return frame_.rows; }

    /** @brief Evaluate the grouped operation on the CPU without changing committed state. On CUDA the layer's joined grid does it. */
    bool execute(IDeviceContext *context) override;
    /** @return CPU verifier bank ops use OMP_WORKSHARE_REGION and run inside the retained OpenMP team. */
    CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
    { return device().is_cpu() ? CPURetainedTeamMode::CollectiveTeam : CPURetainedTeamMode::None; }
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
    /** @return Specific DeepSeek-V4 verifier bank operation label. */
    const char *stageTypeName() const override;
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
    template<TensorType Type> void add(const BufferArena &, ArenaBinding<Type>, std::size_t bytes, Access);
    /** @brief Check immutable FP32 extent and record the original weight as an explicit input. */
    void add(ImmutableWeightBinding, std::size_t elements);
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
    /** @brief Declare the committed state of the layer as written by its rows, and their activations. */
    void declare(const BufferArena &, const DecodeRows &);
    /** @return Exact native address of an already authenticated interval. */
    template<class T, TensorType Type> T *address(ArenaBinding<Type>) const;
    /** @return Native FP32 address of the original immutable operand. */
    const float *address(ImmutableWeightBinding) const;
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
    /** @brief Never on the CPU: its verifier keeps tentative banks. */
    void run(const DecodeRows &) const;

#ifdef HAVE_CUDA
    struct ColdCopy {};
    DeepSeekV4VerifierBankStage(const DeepSeekV4VerifierBankStage &cold, ColdCopy)
        : IComputeStage(cold.device()), frame_(cold.frame_), operation_(cold.operation_), ports_(cold.ports_),
          weights_(cold.weights_), storage_(cold.storage_) {}
    /** @brief Bind the typed operation to its sealed addresses. */
    NativeOperation native(const PackRaw &) const;
    NativeOperation native(const Compress &) const;
    NativeOperation native(const Select &) const;
    NativeOperation native(const Attend &) const;
    NativeOperation native(const DecodeRows &) const;
#endif
    /** @brief Authenticate materialized bank addresses and exclude frontier aliasing before recording. */
    void sealStorage();
    void *recordingStream_ = nullptr;
    const Frame frame_;
    const Operation operation_;
    std::vector<Port> ports_; ///< Declared only at cold graph construction.
    std::vector<const TensorBase *> weights_; ///< Borrowed immutable operands from the target graph.
    std::optional<PreparedStorage> storage_; ///< Validated physical CPU root identities.
};
} // namespace llaminar2::deepseek4
