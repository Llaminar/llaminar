/**
 * @file DeepSeekV4VerifierPreSumLowering.cpp
 * @brief Retained owner of the verifier's first-half grid.
 *
 * The members keep their declarations: the ingress and output owners bind projections, workspace and leases, and each
 * bank stage seals its own intervals. This stage only orders them, admits the joined program and records it.
 */
#include "DeepSeekV4VerifierPreSumLowering.h"

#ifdef HAVE_CUDA
#include "DeepSeekV4PostAttentionLowering.h"
#include "DeepSeekV4PreSumIngress.h"
#include "DeepSeekV4ResidentPostBufferContract.h"
#include "DeepSeekV4VerifierBankStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4VerifierPreSum.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
    void requireRegion(bool ok, const char *why)
    {
        if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 verifier pre-sum: ") + why);
    }

    class RetainedVerifierPreSum final : public IComputeStage, public IWorkspaceConsumer, public ICapturedCoResidentStage
    {
    public:
        using Bank = DeepSeekV4VerifierBankStage;
        RetainedVerifierPreSum(DeviceId device, std::unique_ptr<PreSumIngressOwner> ingress,
            std::vector<std::unique_ptr<Bank>> banks, std::unique_ptr<FusedWoProjectionOwner> output)
            : IComputeStage(device), ingress_(std::move(ingress)), banks_(std::move(banks)), output_(std::move(output)),
              contract_(ingress_->bufferContract())
        {
            // Reads of values that an earlier member writes are internal to the grid.
            GraphArenaDependencyTracker external;
            (void)external.observeStage(contract_);
            for (const auto &bank : banks_) appendResidentAttentionStage(contract_, external, bank->bufferContract());
            appendResidentAttentionStage(contract_, external, output_->bufferContract());
        }

        ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V4_SPARSE_ATTENTION; }
        std::string name() const override { return "deepseek4_verifier_pre_sum"; }
        /** @return With CPU experts the absorbed ingress also publishes the routed return of the previous layer to its sibling. */
        bool isCollectiveStage() const override { return ingress_->isCollectiveStage(); }
        bool requiresAllreduce() const override { return ingress_->requiresAllreduce(); }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        { return ingress_->collectiveGraphCaptureAuthority(); }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        std::size_t estimatedFlops() const override { return ingress_->estimatedFlops() + output_->estimatedFlops(); }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        bool isGraphCapturable() const override { return program_.has_value(); }
        /** @return Before the first complete interval, compressor outputs are legitimately absent. */
        bool allowsZeroOutput() const override { return true; }
        StageBufferContract bufferContract() const override { return contract_; }
        StageDumpInfo buildDumpInfoImpl() const override { return output_->getDumpInfoSnapshot(); }
        bool validatePreparedWeights(std::string *error) const override
        { return ingress_->validatePreparedWeights(error) && output_->validatePreparedWeights(error); }

        /** @return The packed activations of both projection owners. They share the named planes, sized for the larger one. */
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            auto out = ingress_->getWorkspaceRequirements(1, 1, 1);
            out.merge(output_->getWorkspaceRequirements(1, 1, 1));
            return out;
        }
        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            requireRegion(!program_ || workspace == workspace_, "a recorded program cannot change its workspace");
            ingress_->bindWorkspace(workspace);
            output_->bindWorkspace(workspace);
            workspace_ = workspace;
        }
        void unbindWorkspace() override { bindWorkspace(nullptr); }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *context, void *stream) override
        {
            requireRegion(context && context->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive(), "preparation needs the cold CUDA worker and its stream");
            if (program_) { verify(stream); return true; }
            const auto reserve = sealCoResidentProcessors();
            ingress_->bindCoResidentProcessors(reserve);
            requireRegion(ingress_->prepareGraphLaunch(context, stream) && output_->prepareGraphLaunch(context, stream), "a projection owner is not ready");
            cuda::VerifierBankBinding binding{};
            for (const auto &bank : banks_)
            {
                requireRegion(bank->prepareGraphLaunch(context, stream), "a pending bank is not ready");
                std::visit([&](const auto &operation) { assign(binding, operation); }, bank->nativeOperation());
            }
            generation_ = workspace_->id();
            program_.emplace(cuda::VerifierPreSumProgram::prepare(device(), ingress_->operands(stream), ingress_->priorTape(stream),
                binding, output_->preSumCut(stream), generation_, reserve));
            stream_ = stream;
            return true;
        }

        bool execute(IDeviceContext *context) override
        {
            requireRegion(context && context->deviceId() == device() && isGraphCaptureActive(), "the grid exists only inside its captured graph");
            const auto execution = gpuExecution();
            verify(execution.nativeStream());
            ingress_->requireInputs(execution);
            for (const auto &bank : banks_) bank->requireOperands(execution, contract_);
            for (auto *root : output_->fusedOutputRoots()) if (root) execution.requirePreparedOutput(root);
            program_->record(execution.nativeStream(), generation_);
            ingress_->publishOutputs(execution);
            for (const auto &bank : banks_) bank->publishOutputs(execution);
            for (auto *root : output_->fusedOutputRoots()) if (root) execution.publish(root);
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            if (program_) verify(stream_);
            std::uint64_t h = 14695981039346656037ull;
            const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
            mix(ingress_->graphCaptureVariantSignature());
            for (const auto &bank : banks_) mix(bank->graphCaptureVariantSignature());
            mix(output_->graphCaptureVariantSignature());
            return h ? h : 1ull;
        }
        void invalidateKernelDynamicState() override
        {
            program_.reset();
            ingress_->invalidateKernelDynamicState();
            output_->invalidateKernelDynamicState();
            stream_ = nullptr;
            generation_ = 0u;
        }
        void resetSessionStatePreservingCapturedReplay() override {}
        void resetSessionStatePreservingLazyInitialization() override {}

    private:
        static void assign(cuda::VerifierBankBinding &b, const DeepSeekV4CUDAVerifierPackRaw &op) { b.raw = op; }
        static void assign(cuda::VerifierBankBinding &b, const DeepSeekV4CUDAVerifierCompressor &op)
        { (op.geometry.stream == CompressedStream::Indexer ? b.indexer : b.attention) = op; }
        static void assign(cuda::VerifierBankBinding &b, const DeepSeekV4CUDAVerifierIndexer &op) { b.select = op; }
        static void assign(cuda::VerifierBankBinding &b, const DeepSeekV4CUDAVerifierSparseAttention &op) { b.sparse = op; }

        /** @brief Fail on another stream, workspace or address than the recorded ones. */
        void verify(void *stream) const
        {
            requireRegion(program_ && stream && stream == stream_ && workspace_ && workspace_->id() == generation_, "the capture identity changed");
            (void)ingress_->operands(stream);
            (void)output_->preSumCut(stream);
            for (const auto &bank : banks_) bank->validateStorage();
        }

        std::unique_ptr<PreSumIngressOwner> ingress_;
        std::vector<std::unique_ptr<Bank>> banks_; ///< In execution order.
        std::unique_ptr<FusedWoProjectionOwner> output_;
        StageBufferContract contract_;
        std::optional<cuda::VerifierPreSumProgram> program_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        void *stream_ = nullptr;
        std::uint64_t generation_ = 0u;
    };
}

void lowerVerifierPreSum(ComputeGraph &graph, DeviceId device, int width, const VerifierPreSumRegion &region)
{
    using Bank = DeepSeekV4VerifierBankStage;
    const GraphComposer composer(graph);
    std::vector<GraphNodeRef> members{region.ingress};
    std::vector<std::unique_ptr<Bank>> banks;
    const auto absorb = [&]<class Role>(const GraphNodeRef &ref) {
        composer.requireMember(ref, "verifier pending bank");
        const auto *node = graph.getNode(ref.name());
        const auto *stage = dynamic_cast<const Bank *>(node->stage.get());
        requireRegion(stage && node->device == device && stage->holds<Role>() && stage->rows() == width, "a pending bank has another role or width");
        banks.push_back(stage->forPreSum());
        members.push_back(ref);
    };
    absorb.template operator()<Bank::PackRaw>(region.raw);
    if (region.attentionCompressor) absorb.template operator()<Bank::Compress>(*region.attentionCompressor);
    if (region.indexerCompressor) absorb.template operator()<Bank::Compress>(*region.indexerCompressor);
    if (region.selection) absorb.template operator()<Bank::Select>(*region.selection);
    absorb.template operator()<Bank::Attend>(region.attention);
    requireRegion(graph.hasDependency(region.attention.name(), region.raw.name()) &&
        graph.hasDependency(region.lowRank.name(), region.attention.name()) && graph.hasDependency(region.output.name(), region.lowRank.name()),
        "the layer lost its order of banks, attention and output projection");
    auto ingress = makePreSumIngress(graph, device, width, region.ingress);
    auto output = makePreSumProjection(graph, device, width, region.lowRank, region.output);
    members.insert(members.end(), {region.lowRank, region.output});
    (void)lowerLocalMegakernelRegion(graph, {.members = std::move(members), .terminal = region.output,
        .replacement = std::make_unique<RetainedVerifierPreSum>(device, std::move(ingress), std::move(banks), std::move(output))});
}
} // namespace llaminar2::deepseek4
#endif
