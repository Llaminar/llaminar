/**
 * @file DeepSeekV4NativeAttentionLowering.cpp
 * @brief Seal original retained CUDA attention and raw-ring storage as one declarative region.
 *
 * The phase preserves the exact original prefill count or fixed decode position, state
 * banks and explicit readers. Internal score/shortlist and raw-ring ordering
 * is recorded in the native graph; the host never reads the live dimensions.
 */
#include "DeepSeekV4NativeAttentionLowering.h"
#include "DeepSeekV4PostAttentionLowering.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "execution/local_execution/graph/ICapturedCoResidentStage.h"
#include "models/deepseek4/DeepSeekV4CUDAArrivalWork.h"
#ifdef HAVE_CUDA
#include "DeepSeekV4PrimitiveStage.h"
#include "DeepSeekV4PreSumIngress.h"
#include "../NativeAllGatherStage.h"
#include "collective/ILocalTPContext.h"
#include "DeepSeekV4PrefillDecodedKVWorkspace.h"
#include "DeepSeekV4ResidentPostBufferContract.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4SpreadGeometry.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
    using Primitive = DeepSeekV4PrimitiveStage;

    /** @brief Reject foreign original graph storage or scheduling without another execution mode. */
    void checkAttention(bool ok, const char *why)
    {
        if (!ok) throw std::invalid_argument(why);
    }

    /** @brief Convert the typed authority to the corresponding immutable native program geometry. */
    struct AttentionAuthority
    {
        DeviceId device;
        DeviceRowRange rows;
        const std::int32_t *positions;
        cuda::NativeAttentionPhase phase;
        std::shared_ptr<cuda::DenseTPPrefillGridControl> denseGrid;
        std::optional<NativeAttentionRegion::Stripe> stripe = {};
        std::optional<NativeAttentionRegion::PeerStripe> peer = {};
        std::optional<DecodeAttentionLayout> decodeLayout = {};

        /** @return Fixed decode only when the original position publication admits an exact row. */
        static AttentionAuthority from(const AttentionIngressRows &original)
        {
            if (const auto *prefill = std::get_if<ExactPrefillIngressRows>(&original))
                return {prefill->device, prefill->rows, prefill->positions, cuda::NativeAttentionPhase::CountedPrefill,
                    prefill->denseGrid};
            const auto &decode = std::get<ExactDecodeRow>(original);
            return {decode.device(), DeviceRowRange::fullyActive(1), decode.snapshot().position,
                cuda::NativeAttentionPhase::FixedDecodePosition, {}};
        }

        /** @return True only for authenticated prefill, including a retained capacity-one chunk. */
        bool counted() const noexcept { return phase == cuda::NativeAttentionPhase::CountedPrefill ||
            phase == cuda::NativeAttentionPhase::CountedPrefillProjectionOwnsRaw ||
            phase == cuda::NativeAttentionPhase::CountedTensorParallelPrefill; }
        bool publishesRaw() const noexcept { return phase == cuda::NativeAttentionPhase::CountedPrefill ||
            phase == cuda::NativeAttentionPhase::FixedDecodePosition; }
    };

    std::optional<PrefillDecodedKVLayout> declaredDecodedKV(DeviceId device, cuda::NativeAttentionPhase phase,
        const Primitive::SparseAttention &sparse, int capacity)
    {
        if (!cuda::prefillDecodedKVSelected(device, phase, sparse.ratio)) return {};
        return PrefillDecodedKVLayout(sparse.format.headDim, sparse.poolRows, sparse.window, capacity);
    }

    /** @brief Geometry-only reservation before a retained row/position publication exists. */
    class DecodedKVWorkspaceDeclaration final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        DecodedKVWorkspaceDeclaration(DeviceId device, PrefillDecodedKVLayout layout)
            : IComputeStage(device), layout_(layout) {}
        ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V4_SPARSE_ATTENTION; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements out;
            out.buffers.push_back(prefillDecodedKVDescriptor(layout_));
            return out;
        }
        void bindWorkspace(DeviceWorkspaceManager *workspace) override { workspace_ = workspace; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
        bool execute(IDeviceContext *) override
        {
            throw std::logic_error("DeepSeek-V4 decoded KV workspace declaration is not executable");
        }
    private:
        const PrefillDecodedKVLayout layout_;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

    /** @brief The original arena allocation retained by this exact capture. */
    struct OperandLease
    {
        const TensorBase *source;
        std::shared_ptr<const CapturedDeviceStorageLease> lease;
    };

    /** Rank-local score node: the grid roster is jointly sealed with the sparse reader before capture.
     * The same sizing node that enables this kernel writes the wire count (including an empty prefix).
     * The count has its own arena role, retired before the MoE owner uses its route slots. */
    class LocalStripeScore final : public IComputeStage, public ICUDANativeArrivalCaptureStage {
    public:
        LocalStripeScore(AttentionAuthority rows, const Primitive &indexer)
            : IComputeStage(rows.device), rows_(rows), i_(std::get<Primitive::IndexerTopK>(indexer.getParams().operation)),
              contract_(indexer.bufferContract()) {
            contract_.addOutput(rows_.stripe->count.buffer,"INT32");
        }
        ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V4_INDEXER_TOPK; }
        bool supportsBackend(ComputeBackendType b) const override { return b==ComputeBackendType::GPU_CUDA; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        bool isGraphCapturable() const override { return true; }
        bool allowsZeroOutput() const override { return true; }
        StageBufferContract bufferContract() const override { return contract_; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
        std::size_t cudaLiveArrivalSites() const noexcept override { return 1; }
        std::uint64_t graphCaptureVariantSignature() const override {
            auto h=rows_.denseGrid->captureSignature(cuda::DenseTPPrefillGridControl::Role::Attention);
            auto mix=[&](std::uint64_t v){ h=(h^v)*1099511628211ull; };
            mix(rows_.stripe->participant);mix(rows_.stripe->tp->degree());
            mix(reinterpret_cast<std::uintptr_t>(rows_.stripe->tp));
            for(const auto *t:{i_.query.tensor,i_.weights.tensor,i_.pool.tensor,i_.scores->tensor,i_.selected.tensor,rows_.stripe->count.tensor})
                mix(reinterpret_cast<std::uintptr_t>(t));
            return h;
        }
        bool execute(IDeviceContext *ctx) override {
            checkAttention(ctx && ctx->deviceId()==device() && isGraphCaptureActive(),"Striped indexer outside exact CUDA graph");
            const auto exec=gpuExecution();
            for(auto *t:{i_.query.tensor,i_.weights.tensor,i_.pool.tensor}) exec.requirePreparedInput(t);
            for(auto *t:{i_.scores->tensor,i_.selected.tensor,rows_.stripe->count.tensor}) exec.requirePreparedOutput(t);
            rows_.denseGrid->recordStripe(exec.nativeStream());
            for(auto *t:{i_.scores->tensor,i_.selected.tensor,rows_.stripe->count.tensor}) exec.publish(t);
            return true;
        }
    private:
        AttentionAuthority rows_;
        Primitive::IndexerTopK i_;
        StageBufferContract contract_;
    };

    /** @brief Participant-local attention and state publication, including any contracted projection roles. */
    class RetainedNativeAttention final : public IComputeStage, public IWorkspaceConsumer, public ICUDANativeArrivalCaptureStage, public ICapturedCoResidentStage
    {
    public:
        /** @brief Copy original operation declarations and preserve their external arena read/write semantics. */
        RetainedNativeAttention(AttentionAuthority rows, const Primitive &attention, const Primitive &raw,
            const Primitive *indexer, std::unique_ptr<FusedWoProjectionOwner> fused = {},
            std::unique_ptr<PreSumIngressOwner> ingress = {})
            : IComputeStage(rows.device), rows_(rows), attention_(std::get<Primitive::SparseAttention>(attention.getParams().operation)),
              raw_(std::get<Primitive::RawStore>(raw.getParams().operation)),
              indexer_(indexer ? std::optional{std::get<Primitive::IndexerTopK>(indexer->getParams().operation)} : std::nullopt),
              decoded_(declaredDecodedKV(rows.device, rows.phase, attention_, rows.rows.physicalRows())), fused_(std::move(fused)), ingress_(std::move(ingress))
        {
            checkAttention(attention_.splitDecodePartial.has_value() == !rows.counted() &&
                (attention_.access == CompressedAccess::Selected) == indexer_.has_value() &&
                coordinate(attention_.positions) == rows.positions && coordinate(raw_.positions) == rows.positions &&
                (!indexer_ || (coordinate(indexer_->positions) == rows.positions && indexer_->scores && attention_.selected &&
                    sameView(*attention_.selected, indexer_->selected) && indexer_->poolRows == attention_.poolRows)) &&
                sameView(raw_.kv, attention_.chunkKV) && sameView(raw_.ring, attention_.rawRing) &&
                raw_.window == attention_.window && (attention_.access == CompressedAccess::None || attention_.pool),
                "DeepSeek-V4 native prefill attention lost an original state, shortlist or position role");
            // Only tokens/positions/count come from native publisher storage.
            // Tensor operands and their original coherence contracts stay in the arena.
            GraphArenaDependencyTracker external;
            if (ingress_)
            {
                const bool counted = rows_.counted() && rows_.denseGrid && rows_.denseGrid->joinsIngress() &&
                    ((decoded_ && attention_.access == CompressedAccess::Selected && indexer_) ||
                     (decoded_ && attention_.access == CompressedAccess::All && !indexer_) ||
                     (!decoded_ && attention_.ratio == 0 && attention_.access == CompressedAccess::None && !indexer_));
                checkAttention(fused_ && !rows_.stripe && !rows_.publishesRaw() && (counted || (!rows_.counted() && !decoded_)),
                    "DeepSeek-V4 pre-sum requires a local attention cut and projection-owned raw retirement");
                contract_ = ingress_->bufferContract();
                (void)external.observeStage(contract_);
                flops_ += ingress_->estimatedFlops();
            }
            if (rows_.peer)
            {
                checkAttention(ingress_ && indexer_ && rows_.peer->tp && !indexer_->query.byteOffset &&
                    !indexer_->selected.byteOffset, "Joined CSA needs original arena roots for both ID banks");
                members_ = rows_.peer->tp->devices();
                requirePeerMembership();
            }
            if (rows_.stripe) contract_.addInput(indexer_->query.buffer);
            for (const auto *stage : {rows_.stripe ? nullptr : indexer, &attention, rows_.publishesRaw() ? &raw : nullptr})
            {
                if (!stage) continue;
                const auto source = stage->bufferContract();
                for (const auto &read : external.observeStage(source)) contract_.inputs.push_back(read);
                appendResidentPostWrites(contract_, source);
                contract_.weight_tensors.insert(contract_.weight_tensors.end(), source.weight_tensors.begin(), source.weight_tensors.end());
                flops_ += stage->estimatedFlops();
            }
            if (fused_)
            {
                const bool window = !decoded_ && attention_.ratio == 0 && attention_.access == CompressedAccess::None;
                const bool compressed = decoded_ &&
                    ((attention_.ratio == 4 && attention_.access == CompressedAccess::Selected) ||
                     (attention_.ratio == 128 && attention_.access == CompressedAccess::All));
                checkAttention(ingress_ || ((window || compressed) && rows_.denseGrid && !rows_.publishesRaw()),
                    "DeepSeek-V4 fused Wo requires counted window or decoded compressed attention and exclusive raw retirement");
                const auto source = fused_->bufferContract();
                for (const auto &read : external.observeStage(source)) contract_.inputs.push_back(read);
                appendResidentPostWrites(contract_, source);
                contract_.weight_tensors.insert(contract_.weight_tensors.end(), source.weight_tensors.begin(), source.weight_tensors.end());
                contract_.prepared_weights.insert(contract_.prepared_weights.end(), source.prepared_weights.begin(), source.prepared_weights.end());
                flops_ += fused_->estimatedFlops();
                // The original arena allocation survives, but its internal BF16
                // stripe is not an FP32 result and has no external consumer.
                if (!ingress_ || rows_.counted()) std::erase_if(contract_.outputs, [&](const auto &b) { return b.id == attention_.output.buffer; });
            }
        }

        /** @return This graph region records genuine attention and its original raw state writer. */
        ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V4_SPARSE_ATTENTION; }
        /** @brief Peer-striped attention is an explicit collective in the capture
         * wave. Its original endpoint issues device transfers, not NCCL launches. */
        bool isCollectiveStage() const override
        { return rows_.peer.has_value() || (ingress_ && ingress_->isCollectiveStage()); }
        bool requiresAllreduce() const override { return isCollectiveStage(); }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return isCollectiveStage() ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                                       : CollectiveGraphCaptureAuthority::RuntimeBackend;
        }
        /** @return The same cold arithmetic quote, not submitted work. */
        std::size_t estimatedFlops() const override { return flops_; }
        /** @return The native library that owns this implementation. */
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        /** @return Only the cold graph boundary may prepare native resources. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
        /** @return This node needs the original storage addresses before recording. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        /** @return An instantiated operand image has passed cold resource checks. */
        bool isGraphCapturable() const override { return program_.has_value(); }
        /** @return All native roles are device-sized from the original admitted count. */
        bool supportsPaddedPrefillRealLengthContract() const override { return rows_.counted(); }
        /** @return Addresses can be sealed without computing a dry-run row prefix. */
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        /** @return Native handles (not selectors) for the original sparse/raw and optional CSA work. */
        std::size_t cudaLiveArrivalSites() const noexcept override
        {
            // The pre-sum has a fully live fixed row. Its one cooperative
            // node has no device-mutable launch handle or selector.
            if (ingress_) return rows_.counted() ? 1u : 0u;
            const auto phase = rows_.counted() ? CUDAArrivalPhase::CountedPrefill : CUDAArrivalPhase::FixedDecodePosition;
            const auto attention = indexer_ ? CUDAArrivalAttention::Selected : CUDAArrivalAttention::WindowOrExhaustive;
            return nativeAttentionCUDAArrivalSites(phase, attention) - (rows_.stripe ? 1u : 0u) - (rows_.counted() && !rows_.publishesRaw() ? 1u : 0u);
        }
        /** @return Compact state, empty rows and all-fit score skips may lawfully preserve zero scratch. */
        bool allowsZeroOutput() const override { return true; }
        /** @return Original arena and named raw weight access requirements. */
        StageBufferContract bufferContract() const override { return contract_; }
        bool validatePreparedWeights(std::string *error) const override
        { return (!ingress_ || ingress_->validatePreparedWeights(error)) && (!fused_ || fused_->validatePreparedWeights(error)); }
        /** @return Only this participant's named shared operand image; CSA still uses its original score tensor. */
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements out;
            if (ingress_) out = ingress_->getWorkspaceRequirements(1,1,1);
            if (decoded_) out.buffers.push_back(prefillDecodedKVDescriptor(*decoded_));
            if (fused_)
            {
                // The Wo-B pack follows the last Q/KV reader. Both phases
                // retain the same named K32 planes, sized to the larger wave.
                out.merge(fused_->getWorkspaceRequirements(1,1,1));
            }
            return out;
        }
        /** @return Original participant workspace generation, also used by adjacent compute. */
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        /** @return Whether the graph still retains its original workspace owner. */
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        /** @brief Retain the graph's workspace identity without allocating a private score window. */
        void bindWorkspace(DeviceWorkspaceManager *w) override
        {
            checkAttention(!program_ || w == workspace_, "DeepSeek-V4 attention recording cannot change the workspace owner");
            if (ingress_) ingress_->bindWorkspace(w);
            if (fused_) fused_->bindWorkspace(w);
            workspace_ = w;
        }
        /** @brief Unbind only after native program retirement. */
        void unbindWorkspace() override { bindWorkspace(nullptr); }
        /** @return Original principal attention output; no score dump is promised by a production shortlist. */
        StageDumpInfo buildDumpInfoImpl() const override
        {
            if (fused_) return fused_->getDumpInfoSnapshot(); // Attention backing holds BF16, not an observable FP32 view.
            const auto view = attention_.output;
            const auto *const base = static_cast<const std::byte *>(view.tensor->raw_data());
            StageDumpInfo dump;
            dump.outputs.push_back({.name = "attention", .data = base ? base + view.byteOffset : nullptr,
                .rows = static_cast<std::size_t>(rows_.rows.physicalRows()),
                .cols = static_cast<std::size_t>(attention_.heads) * attention_.format.headDim,
                .dtype = "FP32", .element_size = sizeof(float), .tensor = view.tensor, .tensor_byte_offset = view.byteOffset});
            return dump;
        }

        /** @brief Borrow physical storage and admit exact native residency once, before recording. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            checkAttention(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive(),
                "DeepSeek-V4 native prefill attention requires the original cold CUDA worker and stream");
            if (program_) { verify(stream); return true; }
            const RowExtent e{rows_.rows.physicalRows(), rows_.rows.countOwner()};
            const auto &a = attention_;
            cuda::NativeAttentionBinding binding{rows_.rows,
                {e, a.heads, a.format, a.window, a.ratio, a.topK, a.access, a.scale, a.rope, rows_.positions,
                    view<float>(a.query), view<float>(a.chunkKV), view<std::uint8_t>(a.rawRing),
                    a.pool ? view<std::uint8_t>(*a.pool) : nullptr,
                    a.selected ? view<std::int32_t>(*a.selected) : nullptr,
                    reinterpret_cast<const float *>(storage(a.sinks.tensor)), view<float>(a.output),
                    a.splitDecodePartial ? view<float>(*a.splitDecodePartial) : nullptr,
                    a.splitDecodePartial ? kDeepSeekV4SparseAttentionChunks : 1,
                    a.tokens ? coordinate(*a.tokens) : nullptr, a.imageIds},
                {e, raw_.format, raw_.window, rows_.positions, view<float>(raw_.kv), view<std::uint8_t>(raw_.ring)},
                std::nullopt, rows_.phase};
            if (const auto &i = indexer_)
            {
                binding.admittedContext = i->admittedContext;
                binding.indexer = IndexerTopKArgs{e, i->heads, i->format, i->ratio, i->topK, i->poolRows, i->scoreRows,
                    rows_.positions, view<float>(i->query), view<float>(i->weights), i->weightScale, view<std::uint8_t>(i->pool),
                    view<float>(*i->scores), view<std::int32_t>(i->selected)};
                if(const auto &s=rows_.stripe) {
                    auto &idx=*binding.indexer;
                    idx.stripeDegree=static_cast<unsigned>(s->tp->degree());
                    idx.stripeRank=static_cast<unsigned>(s->participant);
                    idx.wireRows=view<std::int32_t>(s->count);
                    binding.attention.stripeDegree=idx.stripeDegree;
                    binding.attention.rankMajor=view<std::int32_t>(i->query);
                }
                if (rows_.peer)
                {
                    const auto peer = peerBinding();
                    auto &idx = *binding.indexer;
                    idx.stripeDegree = static_cast<unsigned>(peer.layout.participants);
                    idx.stripeRank = static_cast<unsigned>(peer.rank);
                    binding.attention.stripeDegree = idx.stripeDegree;
                    // The retired query root becomes the receive bank only after
                    // the terminal score reader has joined. No new arena slot.
                    auto *receive = view<std::int32_t>(i->query);
                    binding.attention.rankMajor = receive;
                    binding.exchange = PeerPushPrefixBinding{peer, receive};
                    boundPeer_ = peer;
                }
            }
            generation_ = workspace_->id();
            if (decoded_)
            {
                auto *base = static_cast<std::uint16_t *>(workspace_->getBuffer(kPrefillDecodedKVBank));
                checkAttention(base && workspace_->getBufferSize(kPrefillDecodedKVBank) >= decoded_->bytes(),
                    "DeepSeek-V4 sparse prefill did not materialize its admitted arena operand image");
                binding.decoded = cuda::NativeDecodedKVBinding{base, *decoded_};
                decodedBase_ = base;
            }
            // The absorbed ingress still prepares its own operand maps. Its cold
            // admission must see the same auxiliary processor budget as the body.
            const auto reserve = sealCoResidentProcessors();
            if (ingress_) ingress_->bindCoResidentProcessors(reserve);
            if (fused_)
            {
                checkAttention(fused_->prepareGraphLaunch(ctx,stream), "DeepSeek-V4 fused Wo cold preparation failed");
                if (ingress_) checkAttention(ingress_->prepareGraphLaunch(ctx,stream), "DeepSeek-V4 pre-sum ingress binding failed");
                if (!ingress_ || rows_.counted()) binding.fusedWo = fused_->fusedCut(stream);
            }
            if (rows_.denseGrid)
            {
                binding.indexerArithmetic = rows_.denseGrid->indexerArithmetic();
                binding.queryImage = rows_.denseGrid->queryImage();
                binding.sparseImage = rows_.denseGrid->sparseImage();
                binding.joinedIngress = rows_.denseGrid->joinedIngress();
                checkAttention(binding.joinedIngress.has_value() == static_cast<bool>(ingress_),
                    "DeepSeek-V4 native attention and its dense grid disagree on ingress ownership");
            }
            // Fixed decode identity must survive the transition from declaration to
            // prepared executable; matching a retained plan happens before prepare.
            const auto fixedIdentity = rows_.counted() ? std::nullopt
                : std::optional{graphCaptureVariantSignature()};
            if (ingress_ && !rows_.counted())
                program_.emplace(cuda::NativeAttentionProgram::preparePreSum(device(), ingress_->operands(stream),
                    binding, fused_->preSumCut(stream), generation_, reserve, rows_.decodeLayout.value()));
            else program_.emplace(cuda::NativeAttentionProgram::prepare(device(), binding, generation_, reserve));
            checkAttention(program_->decodeMode() == admittedDecodeMode(),
                "DeepSeek-V4 native attention launch form disagrees with capture identity");
            if (rows_.denseGrid) rows_.denseGrid->bind(*program_, stream, generation_);
            stream_ = stream;
            verify(stream);
            checkAttention(!fixedIdentity || *fixedIdentity == graphCaptureVariantSignature(),
                "DeepSeek-V4 fixed attention capture identity changed during launch preparation");
            return true;
        }

        /** @brief Record only the typed native chain; the event frontier is the original raw-ring publication. */
        bool execute(IDeviceContext *ctx) override
        {
            checkAttention(ctx && ctx->deviceId() == device() && isGraphCaptureActive(),
                "DeepSeek-V4 native prefill attention is graph-only");
            const auto exec = gpuExecution();
            verify(exec.nativeStream());
            exec.requirePreparedInput(attention_.rawRing.tensor);
            if (ingress_) ingress_->requireInputs(exec);
            else
            {
                exec.requirePreparedInput(attention_.query.tensor);
                exec.requirePreparedInput(attention_.chunkKV.tensor);
                if (attention_.pool) exec.requirePreparedInput(attention_.pool->tensor);
            }
            exec.requirePreparedInput(const_cast<TensorBase *>(attention_.sinks.tensor));
            if (rows_.stripe) {
                exec.requirePreparedInput(indexer_->query.tensor);
                exec.requirePreparedInput(indexer_->selected.tensor);
            } else if (indexer_)
            {
                if (!ingress_)
                {
                    exec.requirePreparedInput(indexer_->query.tensor);
                    exec.requirePreparedInput(indexer_->weights.tensor);
                    exec.requirePreparedInput(indexer_->pool.tensor);
                }
                exec.requirePreparedOutput(indexer_->scores->tensor);
                exec.requirePreparedOutput(indexer_->selected.tensor);
            }
            if (!fused_ || (ingress_ && !rows_.counted())) exec.requirePreparedOutput(attention_.output.tensor);
            if (attention_.splitDecodePartial) exec.requirePreparedOutput(attention_.splitDecodePartial->tensor);
            if (rows_.publishesRaw()) exec.requirePreparedOutput(raw_.ring.tensor);
            if (fused_) for (auto *root : fused_->fusedOutputRoots()) exec.requirePreparedOutput(root);
            if (rows_.denseGrid) rows_.denseGrid->record(cuda::DenseTPPrefillGridControl::Role::Attention, exec.nativeStream(), generation_);
            else program_->record(exec.nativeStream(), generation_);
            if (ingress_) ingress_->publishOutputs(exec);
            if (indexer_ && !rows_.stripe)
            {
                exec.publish(indexer_->scores->tensor);
                exec.publish(indexer_->selected.tensor);
            }
            if (!fused_ || (ingress_ && !rows_.counted())) exec.publish(attention_.output.tensor);
            if (attention_.splitDecodePartial) exec.publish(attention_.splitDecodePartial->tensor);
            if (rows_.publishesRaw()) exec.publish(raw_.ring.tensor);
            if (fused_) for (auto *root : fused_->fusedOutputRoots()) exec.publish(root);
            return true;
        }

        /** @brief Identity of all original physical views and immutable arithmetic policy. */
        std::uint64_t graphCaptureVariantSignature() const override
        {
            if (program_) verify(stream_);
            std::uint64_t h = 14695981039346656037ull;
            const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
            const auto pointer = [&](const void *p) { mix(reinterpret_cast<std::uintptr_t>(p)); };
            const auto operand = [&](auto b) { pointer(b.tensor); mix(b.byteOffset); };
            const auto fp = [&](float f) { mix(std::bit_cast<std::uint32_t>(f)); };
            const auto &a = attention_;
            pointer(rows_.positions); pointer(rows_.rows.countOwner()); mix(rows_.rows.physicalRows()); mix(static_cast<unsigned>(rows_.phase));
            // Retained-plan matching reads this before launch preparation and after
            // dynamic-state retirement. Never hash program_ or its presence here.
            if (!rows_.counted())
                h = admittedSpreadGeometry().captureIdentity(h, static_cast<unsigned>(admittedDecodeMode()));
            if (rows_.decodeLayout == DecodeAttentionLayout::GeneralPreSum && workspace_)
            {
                // The two pack leases can have different lengths and share
                // their bases. Use the bound layout, not preparation state.
                mix(workspace_->id());
                pointer(workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
                pointer(workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            }
            if (rows_.denseGrid) mix(rows_.denseGrid->captureSignature(cuda::DenseTPPrefillGridControl::Role::Attention));
            if (decoded_)
            {
                mix(decoded_->bytes()); mix(decoded_->rowWords()); mix(decoded_->poolRows());
                mix(static_cast<unsigned>(cuda::prefillDecodedKVArithmetic()));
                if (workspace_)
                {
                    pointer(workspace_->getBuffer(kPrefillDecodedKVBank)); mix(workspace_->id());
                }
            }
            if (ingress_)
            {
                mix(rows_.counted() ? 0x4843415052450002ull : 0x50524553554d0003ull);
                mix(ingress_->graphCaptureVariantSignature());
            }
            if (fused_) mix(fused_->graphCaptureVariantSignature());
            mix(a.heads); mix(a.format.headDim); mix(a.format.ropeDim); mix(a.window); mix(a.ratio); mix(a.topK); mix(a.poolRows);
            mix(static_cast<unsigned>(a.access)); fp(a.scale); mix(a.rope.ropeDim); mix(a.rope.yarn);
            for (const auto v : {a.rope.base, a.rope.factor, a.rope.rampLow, a.rope.rampHigh}) fp(v);
            mix(a.imageIds.base); mix(a.imageIds.count); pointer(a.tokens ? coordinate(*a.tokens) : nullptr);
            operand(a.query); operand(a.chunkKV); operand(a.rawRing); operand(a.output); pointer(a.sinks.tensor);
            if (a.pool) operand(*a.pool);
            if (a.splitDecodePartial) operand(*a.splitDecodePartial);
            if (const auto &i = indexer_)
            {
                if (ingress_) mix(static_cast<unsigned>(i->format.storage));
                else if (i->format.fp8()) mix(i->format.entryBytes());
                if(const auto &s=rows_.stripe) { pointer(s->tp);mix(s->tp->degree());mix(s->participant);operand(s->count); }
                if (rows_.peer)
                {
                    const auto peer = peerBinding();
                    pointer(rows_.peer->tp); pointer(peer.endpoints); mix(reinterpret_cast<std::uintptr_t>(peer.abort));
                    mix(peer.layout.participants); mix(peer.layout.blocks); mix(peer.layout.bank_elements); mix(peer.rank);
                    pointer(i->query.tensor->gpu_data_ptr()); pointer(i->selected.tensor->gpu_data_ptr());
                }
                mix(i->heads); mix(i->format.headDim); mix(i->ratio); mix(i->topK); mix(i->poolRows); mix(i->scoreRows); mix(i->admittedContext); fp(i->weightScale);
                operand(i->query); operand(i->weights); operand(i->pool); operand(*i->scores); operand(i->selected);
            }
            if (rows_.publishesRaw())
            {
                mix(raw_.format.headDim); mix(raw_.format.ropeDim); mix(raw_.window);
                operand(raw_.kv); operand(raw_.ring);
            }
            return h ? h : 1ull;
        }
        /** @brief Drop captured physical leases only after the native owner retires. */
        void invalidateKernelDynamicState() override
        {
            if (rows_.denseGrid) rows_.denseGrid->retire(cuda::DenseTPPrefillGridControl::Role::Attention);
            program_.reset();
            if (ingress_) ingress_->invalidateKernelDynamicState();
            if (fused_) fused_->invalidateKernelDynamicState();
            boundPeer_.reset();
            leases_.clear(); stream_ = nullptr; generation_ = 0u; decodedBase_ = nullptr;
        }
        /** @brief Replay sees data reset through the original publishers, not a new program. */
        void resetSessionStatePreservingCapturedReplay() override {}
        /** @brief No request-mutable host members. */
        void resetSessionStatePreservingLazyInitialization() override {}

    private:
        /** @brief Assess exact original alias identity, not merely matching physical size. */
        template<class Binding> static bool sameView(Binding x, Binding y)
        { return x.tensor == y.tensor && x.buffer == y.buffer && x.byteOffset == y.byteOffset; }
        /** @return Original typed device coordinate for the entire exact prefix. */
        const std::int32_t *coordinate(const IntInput &value) const
        {
            const auto *const v = std::get_if<NativeIntInput>(&value.value);
            checkAttention(v && v->owner == device() && v->data && v->capacity == static_cast<std::size_t>(rows_.rows.physicalRows()),
                "DeepSeek-V4 prefill attention requires original CUDA position/token storage");
            return v->data;
        }
        /** @return Original GPU allocation, never a new workspace allocation. */
        std::byte *storage(const TensorBase *t)
        {
            checkAttention(t && t->gpu_data_ptr(), "DeepSeek-V4 prefill attention operand storage was not materialized");
            if (std::none_of(leases_.begin(), leases_.end(), [&](const auto &v) { return v.source == t; }))
                leases_.push_back({t, TransferEngine::instance().retainCapturedDeviceStorage(*t, device(), t->size_bytes())});
            return static_cast<std::byte *>(const_cast<void *>(t->gpu_data_ptr()));
        }
        /** @return Retained original arena subview, validated by the original primitive declaration. */
        template<class T, class Binding> T *view(Binding b)
        { return reinterpret_cast<T *>(storage(b.tensor) + b.byteOffset); }
        /** @brief Check the original participant order, including ranks with no wire work. */
        void requirePeerMembership() const
        {
            const auto &s = *rows_.peer;
            checkAttention(s.tp->backend() == CollectiveBackendType::NCCL && s.tp->hasRankOrderedPeerPush() &&
                s.tp->devices() == members_ && members_.size() >= 2 && s.tp->degree() == static_cast<int>(members_.size()) &&
                s.participant >= 0 && s.participant < s.tp->degree() && members_[s.participant].toLocalDeviceId() == device(),
                "Joined CSA lost its original CUDA peer membership");
        }

        /** @brief Never reuse a graph after the communicator has replaced its endpoint table. */
        PeerPushBinding peerBinding() const
        {
            requirePeerMembership();
            PeerPushBinding peer;
            const auto &s = *rows_.peer;
            checkAttention(s.tp->exportPeerPushBinding(s.participant, peer) && peer.rank == s.participant &&
                peer.layout.participants == s.tp->degree() && peer.abort && peer.endpoints,
                "Joined CSA requires a prepared peer endpoint on the original TP communicator");
            if (boundPeer_)
                checkAttention(boundPeer_->endpoints == peer.endpoints && boundPeer_->abort == peer.abort &&
                    boundPeer_->layout.blocks == peer.layout.blocks && boundPeer_->layout.bank_elements == peer.layout.bank_elements &&
                    boundPeer_->layout.participants == peer.layout.participants && boundPeer_->rank == peer.rank,
                    "Joined CSA peer endpoint changed during a captured lifetime");
            return peer;
        }

        /** @brief Reject stale storage and endpoint identities without querying device state. */
        void verify(void *stream) const
        {
            if (rows_.peer) (void)peerBinding();
            checkAttention(program_ && stream && stream == stream_ && workspace_ && workspace_->id() == generation_,
                "DeepSeek-V4 native prefill attention capture identity changed");
            if (decoded_)
                checkAttention(workspace_->getBuffer(kPrefillDecodedKVBank) == decodedBase_,
                    "DeepSeek-V4 decoded KV workspace address changed after native admission");
            if (ingress_ && !rows_.counted())
            {
                (void)ingress_->operands(stream);
                (void)fused_->preSumCut(stream);
            }
            else if (fused_) (void)fused_->fusedCut(stream);
            for (const auto &v : leases_)
                TransferEngine::instance().requireCapturedDeviceStorage(*v.lease, *v.source, device(), v.source->size_bytes());
        }

        const AttentionAuthority rows_;
        std::vector<GlobalDeviceAddress> members_;
        std::optional<PeerPushBinding> boundPeer_;
        const Primitive::SparseAttention attention_;
        const Primitive::RawStore raw_;
        [[nodiscard]] cuda::SparseSpreadGeometry admittedSpreadGeometry() const noexcept
        {
            const auto &a = attention_;
            const auto &i = indexer_;
            return {i ? i->admittedContext : 0, a.window, a.ratio, a.topK, a.format.headDim,
                i ? i->scoreRows : 0, i ? i->poolRows : 0};
        }

        [[nodiscard]] cuda::NativeAttentionDecodeMode admittedDecodeMode() const
        {
            const auto sparse = cuda::nativeAttentionDecodeMode(device(), rows_.phase, admittedSpreadGeometry());
            return rows_.decodeLayout ? cuda::joinedDecodeMode(*rows_.decodeLayout, sparse) : sparse;
        }

        const std::optional<Primitive::IndexerTopK> indexer_;
        const std::optional<PrefillDecodedKVLayout> decoded_;
        std::unique_ptr<FusedWoProjectionOwner> fused_;
        std::unique_ptr<PreSumIngressOwner> ingress_;
        StageBufferContract contract_;
        std::vector<OperandLease> leases_;
        std::optional<cuda::NativeAttentionProgram> program_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        void *stream_ = nullptr;
        const void *decodedBase_ = nullptr;
        std::uint64_t generation_ = 0u;
        std::size_t flops_ = 0u;
    };
}

void declareCountedDecodedKVWorkspace(ComputeGraph &graph, DeviceId device, GraphNodeRef sparse)
{
    GraphComposer composer(graph);
    composer.requireMember(sparse, "DeepSeek-V4 counted TP decoded sparse workspace");
    const auto *const node = graph.getNode(sparse.name());
    const auto *const primitive = dynamic_cast<const Primitive *>(node->stage.get());
    checkAttention(graph.isWorkspaceDeclaration() && node->device == device && primitive,
        "DeepSeek-V4 decoded KV scratch declaration requires its original non-executable sparse operation");
    const auto &p = primitive->getParams();
    const auto &a = std::get<Primitive::SparseAttention>(p.operation);
    if (const auto layout = declaredDecodedKV(device, cuda::NativeAttentionPhase::CountedTensorParallelPrefill, a, p.rows.capacity))
    {
        const auto quote = composer.add({.name = sparse.name() + "_decoded_kv_workspace",
            .stage = std::make_unique<DecodedKVWorkspaceDeclaration>(device, *layout), .device = device});
        graph.addDependency(sparse.name(), quote.name());
    }
}

/** @copydoc llaminar2::deepseek4::lowerNativeAttention */
GraphNodeRef lowerNativeAttention(ComputeGraph &graph, const AttentionIngressRows &original, const NativeAttentionRegion &region,
    const AttentionProjectionFrontier *fusedWo, GraphNodeRef ingress)
{
    auto rows = AttentionAuthority::from(original);
    rows.stripe=region.stripe;
    rows.peer = region.peer;
    rows.decodeLayout = region.decodeLayout;
    checkAttention(rows.decodeLayout.has_value() == (!rows.counted() && ingress),
        "DeepSeek-V4 fixed TP ingress requires its declared pre-sum layout");
    checkAttention(rows.peer.has_value() == (rows.denseGrid && rows.denseGrid->exchangesShortlist()) &&
        (!rows.peer || (ingress && region.indexer && !rows.stripe && rows.peer->tp)),
        "DeepSeek-V4 CSA requires one declared shortlist transport");
    if (rows.denseGrid)
    {
        checkAttention(rows.counted() && region.rawPublication == NativeAttentionRegion::RawPublication::WithinOutputProjection,
            "DeepSeek-V4 dense TP sparse prefill must retain its projection-owned raw writer");
        rows.phase = cuda::NativeAttentionPhase::CountedTensorParallelPrefill;
    }
    else if (region.rawPublication == NativeAttentionRegion::RawPublication::WithinOutputProjection)
        rows.phase = rows.counted() ? cuda::NativeAttentionPhase::CountedPrefillProjectionOwnsRaw
                                    : cuda::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw;
    const GraphComposer composer(graph);
    const auto primitive = [&]<class T>(const GraphNodeRef &role) -> const Primitive & {
        composer.requireMember(role, "DeepSeek-V4 retained prefill attention");
        const auto *const node = graph.getNode(role.name());
        const auto *const p = dynamic_cast<const Primitive *>(node->stage.get());
        checkAttention(p && node->device == rows.device && p->device() == rows.device &&
            std::holds_alternative<T>(p->getParams().operation) && p->getParams().rows.capacity == rows.rows.physicalRows(),
            "DeepSeek-V4 prefill attention received a foreign graph role");
        const auto &count = p->getParams().rows.liveRows;
        const auto *const owner = count ? std::get_if<NativeIntInput>(&count->value) : nullptr;
        checkAttention(rows.counted()
                ? owner && owner->owner == rows.device && owner->data == rows.rows.countOwner() && owner->capacity == 1
                : !count,
            "DeepSeek-V4 prefill attention received a foreign row count");
        return *p;
    };
    const auto &sparse = primitive.template operator()<Primitive::SparseAttention>(region.sparse);
    const auto &raw = primitive.template operator()<Primitive::RawStore>(region.raw);
    const auto *const indexer = region.indexer ? &primitive.template operator()<Primitive::IndexerTopK>(*region.indexer) : nullptr;
    checkAttention(graph.hasDependency(region.raw.name(), region.sparse.name()) &&
        (!region.indexer || graph.hasDependency(region.sparse.name(), region.indexer->name())),
        "DeepSeek-V4 prefill attention must preserve shortlist, attention, then raw-ring ordering");
    std::vector<GraphNodeRef> members;
    if (region.indexer && !rows.stripe) members.push_back(*region.indexer);
    members.push_back(region.sparse);
    if (rows.publishesRaw()) members.push_back(region.raw);
    std::unique_ptr<FusedWoProjectionOwner> fused;
    std::unique_ptr<PreSumIngressOwner> first;
    if (ingress && !rows.counted())
    {
        const auto *row = std::get_if<ExactDecodeRow>(&original);
        checkAttention(row && fusedWo && !rows.stripe && !rows.publishesRaw() &&
            fusedWo->raw.name() == region.raw.name() && graph.hasDependency(region.sparse.name(), ingress.name()) &&
            graph.hasDependency(fusedWo->grouped.name(), region.sparse.name()),
            "DeepSeek-V4 pre-sum requires fixed ingress, sparse, raw and projection edges");
        composer.requireMember(ingress, "DeepSeek-V4 pre-sum ingress");
        const auto &grouped = primitive.template operator()<Primitive::GroupedProjection>(fusedWo->grouped);
        const auto &input = std::get<Primitive::GroupedProjection>(grouped.getParams().operation).input;
        const auto &output = std::get<Primitive::SparseAttention>(sparse.getParams().operation).output;
        checkAttention(input.tensor == output.tensor && input.buffer == output.buffer && input.byteOffset == output.byteOffset &&
            (!region.indexer || graph.hasDependency(region.indexer->name(), ingress.name())),
            "DeepSeek-V4 pre-sum requires the original shortlist producer and sparse output view");
        first = makePreSumIngress(graph, *row, ingress);
        fused = makePreSumProjection(graph, *row, *fusedWo);
        members.insert(members.begin(), ingress);
        members.insert(members.end(), {region.raw, fusedWo->grouped, fusedWo->projection});
    }
    else if (fusedWo)
    {
        const auto *counted = std::get_if<ExactPrefillIngressRows>(&original);
        const auto consumers = graph.directConsumersOf(region.sparse.name());
        checkAttention(counted && rows.denseGrid && fusedWo->raw.name() == region.raw.name() &&
            consumers.size() == 2 && std::find(consumers.begin(), consumers.end(), fusedWo->grouped.name()) != consumers.end(),
            "DeepSeek-V4 fused Wo requires exact original counted sparse and projection roles");
        const auto &grouped = primitive.template operator()<Primitive::GroupedProjection>(fusedWo->grouped);
        const auto &input = std::get<Primitive::GroupedProjection>(grouped.getParams().operation).input;
        const auto &output = std::get<Primitive::SparseAttention>(sparse.getParams().operation).output;
        checkAttention(input.tensor == output.tensor && input.buffer == output.buffer && input.byteOffset == output.byteOffset &&
            !output.byteOffset,
            "DeepSeek-V4 fused Wo must overlay the sole original sparse activation view");
        checkAttention(static_cast<bool>(ingress) == rows.denseGrid->joinsIngress(),
            "DeepSeek-V4 counted attention lost its declared ingress boundary");
        if (ingress)
        {
            checkAttention(!rows.stripe && graph.hasDependency(region.sparse.name(), ingress.name()) &&
                (!region.indexer || graph.hasDependency(region.indexer->name(), ingress.name())),
                "DeepSeek-V4 joined attention requires its original main and index query producers");
            first = makePreSumIngress(graph, *counted, ingress);
            members.insert(members.begin(), ingress);
        }
        fused = makeFusedWoProjectionOwner(graph, *counted, *fusedWo);
        members.insert(members.end(), {region.raw, fusedWo->grouped, fusedWo->projection});
    }
    auto replacement = std::make_unique<RetainedNativeAttention>(rows, sparse, raw, indexer, std::move(fused), std::move(first));
    if(rows.stripe) {
        checkAttention(indexer && fusedWo && rows.denseGrid && rows.stripe->tp,"Striped CSA missing graph role");
        const auto &s=*rows.stripe;
        const auto &i=std::get<Primitive::IndexerTopK>(indexer->getParams().operation);
        const int degree=s.tp->degree(), capacity=rows.rows.physicalRows();
        checkAttention(degree>=2 && s.participant>=0 && s.participant<degree && capacity>=8*degree &&
            !i.query.byteOffset && !i.selected.byteOffset && !s.count.byteOffset && i.format.fp8() &&
            i.topK==512 && i.ratio==4 && i.scoreRows>=8 && i.poolRows>512,
            "Striped CSA requires complete Hopper score tiles and rank banks");
        const auto name=region.indexer->name()+"_live_ids";
        const std::size_t width=sizeof(std::int32_t)*i.topK;
        // Scores have consumed the index operand image. Its dead arena bytes hold receive
        // banks until the fused sparse reader retires; the next layer rewrites the image.
        NativeAllGatherStage::Params a{};
        a.device_id=rows.device; a.tp_ctx=s.tp; a.participant=s.participant; a.stage_name=name;
        a.local_input=i.selected.tensor; a.input_buffer_id=i.selected.buffer;
        a.rank_major_output=i.query.tensor; a.output_buffer_id=i.query.buffer;
        a.bytes_per_participant=std::size_t(capacity/degree)*width;
        a.arena_rows=NativeAllGatherStage::ArenaRows{s.count.tensor,s.count.buffer,0,capacity/degree,width};
        auto gather=std::make_unique<NativeAllGatherStage>(std::move(a));
        auto local=std::make_unique<LocalStripeScore>(rows,*indexer);
        graph.replaceColdLocalStage(region.indexer->name(),std::move(local));
        graph.addNode(name,std::move(gather),rows.device);
        graph.addDependency(name,region.indexer->name());
        graph.addDependency(region.sparse.name(),name);
    }
    if (members.size() == 1u)
    {
        graph.replaceColdLocalStage(region.sparse.name(), std::move(replacement));
        return region.sparse;
    }
    return contractNativeAttention(graph, {.members = std::move(members),
        .terminal = fusedWo ? fusedWo->projection : rows.publishesRaw() ? region.raw : region.sparse,
        .replacement = std::move(replacement)});
}
}
#endif
