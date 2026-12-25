/**
 * @file DeepSeekV4VerifierUndoStage.cpp
 * @brief Cold owner of the restore launch for verifier rows on the committed attention state.
 */
#include "DeepSeekV4VerifierUndoStage.h"

#ifdef HAVE_CUDA
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4VerifierUndo.h"
#include "memory/BufferArena.h"

#include <optional>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
    class VerifierUndoStage final : public IComputeStage
    {
    public:
        VerifierUndoStage(TensorBase &root, std::vector<std::pair<BufferId, TensorBase *>> committed, DeepSeekV4ReplacedStateView table,
            unsigned maximumRows, std::shared_ptr<const VerifierUndoRegistry> registry, DeepSeekV4VerifierBankReceipt receipt)
            : IComputeStage(receipt.owner), root_(root), committed_(std::move(committed)), table_(table), maximumRows_(maximumRows),
              registry_(std::move(registry)), receipt_(receipt)
        {
            if (!receipt.owner.is_cuda() || !registry_ || !receipt.executedRows || !receipt.acceptedRows || !maximumRows ||
                root.home_device() != receipt.owner || table.byteOffset + table.bytes > root.size_bytes() || committed_.empty())
                throw std::invalid_argument("DeepSeek-V4 verifier undo requires its CUDA owner, the count words and the admitted state root");
            // It reads what the rows saved and writes the committed ring and carries of every layer.
            contract_.addPreallocatedInOut(table.root, "INT32");
            for (const auto &[id, tensor] : committed_) contract_.addPreallocatedInOut(id, tensorTypeName(tensor->native_type()));
        }
        ComputeStageType type() const override { return ComputeStageType::MTP_SPEC_STATE_PUBLICATION; }
        std::string name() const override { return "deepseek4_verifier_undo"; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
        bool allowsZeroOutput() const override { return true; }
        bool isGraphCapturable() const override { return program_.has_value(); }
        /** @return The cold preparation on the capture stream seals the program, so capture may be planned before it. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        StageBufferContract bufferContract() const override { return contract_; }

        bool prepareGraphLaunch(IDeviceContext *context, void *stream) override
        {
            if (!context || context->deviceId() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2u || isGraphCaptureActive())
                throw std::invalid_argument("DeepSeek-V4 verifier undo is prepared on the cold CUDA worker and its stream");
            if (program_)
            {
                if (stream != stream_ || root_.gpu_data_ptr() != base_) throw std::runtime_error("DeepSeek-V4 verifier undo: the capture identity changed");
                return true;
            }
            base_ = root_.gpu_data_ptr();
            if (!base_) throw std::runtime_error("DeepSeek-V4 verifier undo lost its device root");
            const auto &layers = registry_->complete();
            program_.emplace(cuda::VerifierUndoProgram::prepare(device(), layers, maximumRows_, receipt_.executedRows, receipt_.acceptedRows,
                std::span<std::byte>{static_cast<std::byte *>(base_) + table_.byteOffset, table_.bytes}, stream));
            stream_ = stream;
            return true;
        }
        bool execute(IDeviceContext *context) override
        {
            if (!context || context->deviceId() != device() || !isGraphCaptureActive() || !program_)
                throw std::logic_error("DeepSeek-V4 verifier undo exists only inside its captured graph");
            const auto execution = gpuExecution();
            if (execution.nativeStream() != stream_) throw std::runtime_error("DeepSeek-V4 verifier undo was recorded on another stream");
            execution.requirePreparedOutput(&root_);
            for (const auto &[id, tensor] : committed_) execution.requirePreparedOutput(tensor);
            program_->record(execution.nativeStream());
            execution.publish(&root_);
            for (const auto &[id, tensor] : committed_) execution.publish(tensor);
            return true;
        }
        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 14695981039346656037ull;
            for (const auto v : {reinterpret_cast<std::uintptr_t>(base_), reinterpret_cast<std::uintptr_t>(receipt_.executedRows),
                                 reinterpret_cast<std::uintptr_t>(receipt_.acceptedRows), std::uintptr_t(maximumRows_), std::uintptr_t(table_.byteOffset)})
                h = (h ^ v) * 1099511628211ull;
            return h ? h : 1ull;
        }
        void invalidateKernelDynamicState() override
        {
            program_.reset();
            stream_ = nullptr;
            base_ = nullptr;
        }

    protected:
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

    private:
        TensorBase &root_;
        const std::vector<std::pair<BufferId, TensorBase *>> committed_; ///< Roots of the committed ring and compressor carries.
        StageBufferContract contract_;
        const DeepSeekV4ReplacedStateView table_;
        const unsigned maximumRows_;
        const std::shared_ptr<const VerifierUndoRegistry> registry_;
        const DeepSeekV4VerifierBankReceipt receipt_;
        std::optional<cuda::VerifierUndoProgram> program_;
        void *stream_ = nullptr;
        void *base_ = nullptr;
    };
}

std::unique_ptr<IComputeStage> makeDeepSeekV4VerifierUndoStage(BufferArena &arena, const DeepSeekV4VerifierWorkspace &workspace,
    std::shared_ptr<const VerifierUndoRegistry> registry, DeepSeekV4VerifierBankReceipt receipt)
{
    const auto table = workspace.replacedStateTable();
    auto *const root = dynamic_cast<TensorBase *>(arena.getTensor(table.root));
    if (!root) throw std::invalid_argument("DeepSeek-V4 verifier undo: the arena has no root for replaced state");
    std::vector<std::pair<BufferId, TensorBase *>> committed;
    for (const auto id : {BufferId::DSV4_RAW_RING, BufferId::DSV4_COMP_RING_KV, BufferId::DSV4_COMP_RING_SCORE, BufferId::DSV4_IDX_RING_KV,
             BufferId::DSV4_IDX_RING_SCORE})
        if (auto *const tensor = dynamic_cast<TensorBase *>(arena.getTensor(id))) committed.emplace_back(id, tensor);
    return std::make_unique<VerifierUndoStage>(*root, std::move(committed), table, static_cast<unsigned>(workspace.geometry().maxRows), std::move(registry), receipt);
}
} // namespace llaminar2::deepseek4
#else
namespace llaminar2::deepseek4
{
std::unique_ptr<IComputeStage> makeDeepSeekV4VerifierUndoStage(BufferArena &, const DeepSeekV4VerifierWorkspace &,
    std::shared_ptr<const VerifierUndoRegistry>, DeepSeekV4VerifierBankReceipt)
{
    throw std::logic_error("DeepSeek-V4 verifier undo is not compiled");
}
} // namespace llaminar2::deepseek4
#endif
