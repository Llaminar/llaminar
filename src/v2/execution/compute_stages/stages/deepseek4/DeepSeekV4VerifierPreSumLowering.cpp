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
#include "DeepSeekV4DecodeFlowWorkspace.h"
#include "DeepSeekV4VerifierBankStage.h"
#include "DeepSeekV4VerifierRowSlices.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/common/ServingStepRules.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4VerifierPreSum.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4VerifierUndo.h"
#include "tensors/Tensors.h"

#include <algorithm>
#include <array>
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
        RetainedVerifierPreSum(DeviceId device, int width, std::unique_ptr<PreSumIngressOwner> ingress,
            std::vector<std::unique_ptr<Bank>> banks, std::unique_ptr<FusedWoProjectionOwner> output, std::optional<VerifierDecodeRows> decodeRows)
            : IComputeStage(device), width_(width), ingress_(std::move(ingress)), banks_(std::move(banks)), output_(std::move(output)),
              contract_(ingress_->bufferContract()), decodeRows_(std::move(decodeRows))
        {
            requireRegion(!decodeRows_ || (decodeRows_->replaced &&
                (decodeRows_->registry != nullptr) == (!decodeRows_->seats || decodeRows_->seatWidth > 1u || decodeRows_->reqFirst != nullptr) &&
                (!decodeRows_->seats || (decodeRows_->seatWidth >= 1u && (!decodeRows_->registry || decodeRows_->seatCount >= 1u))) &&
                decodeRows_->byteOffset + decodeRows_->bytes <= decodeRows_->replaced->size_bytes() &&
                (decodeRows_->exactPreSum || (decodeRows_->bankOffset + decodeRows_->bankBytes <= decodeRows_->replaced->size_bytes() &&
                decodeRows_->bankBytes >= decode_flow::kPreRowBytes + 256u))), "decode rows need their admitted memory for replaced state and the dataflow bank");
            // Reads of values that an earlier member writes are internal to the grid.
            GraphArenaDependencyTracker external;
            (void)external.observeStage(contract_);
            for (const auto &bank : banks_) appendResidentAttentionStage(contract_, external, bank->bufferContract());
            appendResidentAttentionStage(contract_, external, output_->bufferContract());
            // Replaced state and the dataflow bank of decode rows live in the verifier's own root.
            if (decodeRows_)
            {
                requireRegion(decodeRows_->savedRoots.empty() == (decodeRows_->seats || decodeRows_->layer != 0u) && decodeRows_->tableOffset + decodeRows_->tableBytes <= decodeRows_->replaced->size_bytes() &&
                    (decodeRows_->layer + 1u) * sizeof(VerifierUndoLayer) <= decodeRows_->tableBytes, "the first layer saves the replaced state of all layers");
                contract_.addPreallocatedInOut(BufferId::DSPARK_VERIFY_DECODE_ROWS, "INT32");
                // The save reads the committed state of every layer. The grid of this layer names its own part already.
                for (const auto &[id, tensor] : decodeRows_->savedRoots)
                    if (std::ranges::none_of(contract_.inouts, [&](const auto &known) { return known.id == id; }))
                        contract_.addPreallocatedInOut(id, tensorTypeName(tensor->native_type()));
            }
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
        bool isGraphCapturable() const override { return program_.has_value() || rows_.has_value() || !seatRows_.empty(); }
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
            if (decodeRows_ && !decodeRows_->exactPreSum && decodeRows_->seats &&
                (width_ > static_cast<int>(decode_flow::PreAttentionRowsSchedule::kMaxRows) || decodeRows_->reqFirst != nullptr || decodeRows_->liveRows != nullptr))
            {
                out.buffers.push_back({wideTableName(),
                    static_cast<std::size_t>(width_) * cuda::NativeAttentionRowsGrid::kWideTableRowBytes, 256u, true,
                    WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily});
            }
            return out;
        }
        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            requireRegion((!program_ && !rows_ && seatRows_.empty()) || workspace == workspace_, "a recorded program cannot change its workspace");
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
            if (program_ || rows_ || !seatRows_.empty()) { verify(stream); return true; }
            const auto reserve = sealCoResidentProcessors();
            ingress_->bindCoResidentProcessors(reserve);
            requireRegion(ingress_->prepareGraphLaunch(context, stream) && output_->prepareGraphLaunch(context, stream), "a projection owner is not ready");
            cuda::VerifierBankBinding binding{};
            std::optional<DeepSeekV4CUDAVerifierDecodeRows> state;
            for (const auto &bank : banks_)
            {
                requireRegion(bank->prepareGraphLaunch(context, stream), "a bank of the layer is not ready");
                auto operation = bank->nativeOperation();
                if (auto *rows = std::get_if<DeepSeekV4CUDAVerifierDecodeRows>(&operation)) state = *rows;
                else std::visit([&](const auto &pending) { assign(binding, pending); }, operation);
            }
            requireRegion(state.has_value() == decodeRows_.has_value(), "the layer state and the row mode of the grid disagree");
            generation_ = workspace_->id();
            if (decodeRows_ && decodeRows_->exactPreSum) prepareExactServingPreSum(*state, reserve, stream);
            else if (decodeRows_) prepareDecodeRows(*state, reserve, stream);
            else program_.emplace(cuda::VerifierPreSumProgram::prepare(device(), ingress_->operands(stream), ingress_->priorTape(stream),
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
            if (decodeRows_)
            {
                execution.requirePreparedOutput(decodeRows_->replaced);
                for (const auto &[id, tensor] : decodeRows_->savedRoots) execution.requirePreparedOutput(tensor);
                if (save_) save_->record(execution.nativeStream());
                if (decodeRows_->exactPreSum)
                    program_->record(execution.nativeStream(), generation_);
                else if (!seatRows_.empty())
                    for (const auto &wave : seatRows_) wave.record(execution.nativeStream(), generation_);
                else rows_->record(execution.nativeStream(), generation_);
                // The first grid of a row has completed the streams of the previous layer. DSpark observes them here.
                if (tape_) cuda::recordVerifierRowsTape(tapeStreams_, tape_->retainedRows, tapeHC_, tapeHidden_, tape_->bank, tape_->layers,
                    tape_->ordinal, execution.nativeStream(), decodeRows_ ? decodeRows_->liveRows : nullptr);
            }
            else program_->record(execution.nativeStream(), generation_);
            ingress_->publishOutputs(execution);
            for (const auto &bank : banks_) bank->publishOutputs(execution);
            for (auto *root : output_->fusedOutputRoots()) if (root) execution.publish(root);
            if (decodeRows_)
            {
                execution.publish(decodeRows_->replaced);
                for (const auto &[id, tensor] : decodeRows_->savedRoots) execution.publish(tensor);
            }
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            if (program_ || rows_ || !seatRows_.empty()) verify(stream_);
            std::uint64_t h = 14695981039346656037ull;
            const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
            mix(decodeRows_ ? 0x726f7773ull + decodeRows_->byteOffset : 0ull);
            if (decodeRows_ && decodeRows_->seats)
            {
                decodeRows_->seats->identify(mix);
                mix(decodeRows_->seatWidth);
                mix(decodeRows_->seatCount);
                mix(decodeRows_->exactPreSum ? 2ull : 0ull);
                mix(reinterpret_cast<std::uintptr_t>(decodeRows_->reqFirst));
                mix(reinterpret_cast<std::uintptr_t>(decodeRows_->reqWidth));
                mix(reinterpret_cast<std::uintptr_t>(decodeRows_->liveRows));
                mix(decodeRows_->registry != nullptr ? 1ull : 0ull);
            }
            mix(reinterpret_cast<std::uintptr_t>(attentionSum_.endpoints));
            mix(ingress_->graphCaptureVariantSignature());
            for (const auto &bank : banks_) mix(bank->graphCaptureVariantSignature());
            mix(output_->graphCaptureVariantSignature());
            return h ? h : 1ull;
        }
        void invalidateKernelDynamicState() override
        {
            program_.reset();
            rows_.reset();
            seatRows_.clear();
            save_.reset();
            tape_.reset();
            planes_ = {};
            attentionSum_ = {};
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
        static void assign(cuda::VerifierBankBinding &, const DeepSeekV4CUDAVerifierDecodeRows &) {}

        /** @brief Fail on another stream, workspace or address than the recorded ones. */
        void verify(void *stream) const
        {
            requireRegion((program_ || rows_ || !seatRows_.empty()) && stream && stream == stream_ && workspace_ && workspace_->id() == generation_, "the capture identity changed");
            requireRegion(!decodeRows_ || decodeRows_->replaced->gpu_data_ptr() == replacedBase_, "the bank for replaced state moved");
            if (decodeRows_ && decodeRows_->attentionSum) decodeRows_->attentionSum->verify(device(), attentionSum_);
            (void)ingress_->operands(stream);
            (void)output_->preSumCut(stream);
            for (const auto &bank : banks_) bank->validateStorage();
        }

        /** @brief Seal single-device exact VerifierPreSumProgram over per-seat paged serving banks + undo state. */
        void prepareExactServingPreSum(const DeepSeekV4CUDAVerifierDecodeRows &s, NativeCoResidencyReservation reserve, void *stream)
        {
            requireRegion(decodeRows_->seats.has_value() && s.ring == nullptr, "exact serving pre-sum requires per-seat banks");
            requireRegion(!decodeRows_->liveRows, "exact serving pre-sum does not support device-counted live rows");
            const auto &seats = *decodeRows_->seats;
            const auto &all = ingress_->operands(stream);
            replacedBase_ = decodeRows_->replaced->gpu_data_ptr();
            requireRegion(replacedBase_ != nullptr, "exact serving pre-sum lost its replaced-state root");
            const auto rawNeed = static_cast<std::size_t>(s.rows) * static_cast<std::size_t>(s.format.entryBytes());
            requireRegion(decodeRows_->bankBytes >= rawNeed && decodeRows_->bankOffset + rawNeed <= decodeRows_->replaced->size_bytes(),
                "exact serving pre-sum lost its staged raw-record scratch");
            auto *const pendingRaw = static_cast<std::uint8_t *>(replacedBase_) + decodeRows_->bankOffset;
            program_.emplace(cuda::VerifierPreSumProgram::prepareServing(device(), all, ingress_->priorTape(stream),
                {s, seats, decodeRows_->seatWidth, decodeRows_->reqFirst, decodeRows_->reqWidth, pendingRaw},
                output_->preSumCut(stream), generation_, reserve));
            if (decodeRows_->registry)
            {
                VerifierUndoLayer undo{};
                undo.ring = seats.ring;
                undo.entryBytes = static_cast<std::uint32_t>(s.format.entryBytes());
                undo.window = static_cast<std::uint32_t>(s.window);
                if (s.attentionCarry)
                {
                    undo.attentionKV = seats.attention.kv;
                    undo.attentionScore = seats.attention.score;
                    undo.attentionRows = static_cast<std::uint32_t>(s.attention.geometry.stateRows());
                    undo.attentionWidth = static_cast<std::uint32_t>(s.attention.geometry.projectionWidth());
                }
                if (s.indexerCarry)
                {
                    undo.indexerKV = seats.indexer.kv;
                    undo.indexerScore = seats.indexer.score;
                    undo.indexerRows = static_cast<std::uint32_t>(s.indexer.geometry.stateRows());
                    undo.indexerWidth = static_cast<std::uint32_t>(s.indexer.geometry.projectionWidth());
                }
                auto *const saved = static_cast<std::uint8_t *>(replacedBase_) + decodeRows_->byteOffset;
                const unsigned maxUndoWidth = decodeRows_->reqFirst ? serving_step::kMaxDrafts + 1u : decodeRows_->seatWidth;
                requireRegion(undo.valid(maxUndoWidth) && decodeRows_->bytes >= undo.bytes(static_cast<std::uint32_t>(s.rows)) &&
                    reinterpret_cast<std::uintptr_t>(saved) % 16u == 0u,
                    "exact serving pre-sum needs a valid per-seat undo state and replaced-state bank");
                undo.saved = saved;
                decodeRows_->registry->report(decodeRows_->layer, undo);
                auto *const table = reinterpret_cast<VerifierUndoLayer *>(static_cast<std::byte *>(replacedBase_) + decodeRows_->tableOffset);
                cuda::storeVerifierUndoLayer(undo, table + decodeRows_->layer, stream);
                if (decodeRows_->layer == 0u)
                    save_.emplace(cuda::VerifierSaveProgram::prepare(device(), table, decodeRows_->tableBytes / sizeof(VerifierUndoLayer),
                        all.queryFinish.positions, static_cast<unsigned>(s.rows), seats.seat, decodeRows_->seatCount,
                        decodeRows_->reqFirst ? 1u : decodeRows_->seatWidth, decodeRows_->reqFirst));
            }
        }

        /**
         * @brief Seal every row as the one-row dataflow of ordinary decode, on the committed state of the layer.
         *
         * The verifier binds [rows, width] banks and the committed banks as read-only views beside pending ones. A row here takes its slice of
         * the activations, the position word of its row and the committed ring, pools and carries themselves, which it writes like a decode step.
         */
        void prepareDecodeRows(DeepSeekV4CUDAVerifierDecodeRows s, NativeCoResidencyReservation reserve, void *stream)
        {
            using namespace verifier_rows;
            requireRegion((s.ring == nullptr) == decodeRows_->seats.has_value(), "rows have either the committed state of the arena or that of their seats");
            if (decodeRows_->seats)
            {
                // Each row is sealed on the bank of seat zero and the section of frame zero. The launch replaces both by those of its request.
                const auto &seats = *decodeRows_->seats;
                s.ring = seats.ring;
                const auto bind = [](DeepSeekV4CUDADecodeRowsCarry &c, const PreAttentionSeats::Compressor &from) {
                    c.stateKV = from.kv;
                    c.stateScore = from.score;
                    c.pool = from.entries.section;
                };
                if (s.attentionCarry) bind(s.attention, seats.attention);
                if (s.indexerCarry) bind(s.indexer, seats.indexer);
            }
            const auto &all = ingress_->operands(stream);
            auto cut = output_->preSumCut(stream);
            if (decodeRows_->attentionSum) cut.sum = attentionSum_ = decodeRows_->attentionSum->bind(device());
            const auto in = ingress_->exactPlanes();
            const auto out = output_->exactPlanes();
            planes_ = {in[0], in[1], in[2], in[3], out[0], out[1]};
            requireRegion(planes_[0] && planes_[1] && planes_[2] && planes_[4] && planes_[5] && (!s.index || planes_[3]),
                "decode rows need the FP8 planes of every attention projection");
            requireRegion(s.rows > 0 && s.partial && all.read.extent.rows == s.rows &&
                all.read.extent.liveRows == reinterpret_cast<const std::int32_t *>(decodeRows_->liveRows) &&
                all.queryFinish.positions &&
                all.compressor.has_value() == s.attentionCarry && all.indexer.has_value() == s.index && s.indexerCarry == s.index,
                "decode rows need exact rows, their position words and the projections of the layer kind");
            const auto of = [](const auto &plane) { return plane ? plane->matrix() : decode_flow::ExactMatrix{}; };
            const decode_flow::PreAttentionWeights weights{of(planes_[0]), of(planes_[1]), of(planes_[2]), of(planes_[3]), of(planes_[4]), of(planes_[5])};
            // One bank per row, because all rows of a single-wave launch run at the same time. The layers share them: their launches follow each other on
            // this stream. Cleared whole, like armDecodeFlowBank().
            const auto bankRows = static_cast<std::size_t>(s.rows);
            const auto bankBytesOfRows = bankRows * sizeof(decode_flow::PreAttentionBank);
            // The inputs begin behind the banks of the widest launch, because launches of different width share the banks.
            const auto capacity = (decodeRows_->bankBytes - 256u) / decode_flow::kPreRowBytes;
            requireRegion(capacity >= bankRows, "decode rows need one dataflow bank per row");
            replacedBase_ = decodeRows_->replaced->gpu_data_ptr();
            requireRegion(replacedBase_ != nullptr, "the memory of decode rows is not on the device");
            auto *const bankBytes = static_cast<std::byte *>(replacedBase_) + decodeRows_->bankOffset;
            const auto storage = decode_flow::PreAttentionRowStorage::at(bankBytes + (256u - reinterpret_cast<std::uintptr_t>(bankBytes) % 256u) % 256u, capacity);
            auto *const flow = storage.banks;
            auto *const backend = getBackendFor(device());
            requireRegion(backend && backend->memset(flow, 0, bankBytesOfRows, device().ordinal, stream) &&
                backend->memset(storage.rows.arrivals, 0, bankRows * sizeof(*storage.rows.arrivals), device().ordinal, stream), "decode rows could not clear their dataflow banks");
            const auto heads = static_cast<std::size_t>(s.heads), dim = static_cast<std::size_t>(s.format.headDim);
            const auto access = s.ratio == 4 ? CompressedAccess::Selected : s.ratio ? CompressedAccess::All : CompressedAccess::None;
            std::vector<cuda::NativeAttentionProgram> rows;
            rows.reserve(static_cast<std::size_t>(s.rows));
            for (std::size_t r = 0; r < static_cast<std::size_t>(s.rows); ++r)
            {
                auto first = slice(all, r);
                const auto *const position = first.queryFinish.positions;
                const auto committed = [&](const DeepSeekV4CUDADecodeRowsCarry &c, const cuda::DecodeCompressorInputs &projected) {
                    // The projections of a row are the ones that its ingress writes: the stage and the ingress name the same bank.
                    requireRegion(projected.kv.output == at(c.projectedKV, r, static_cast<std::size_t>(c.geometry.projectionWidth())) &&
                        projected.score.output == at(c.projectedScore, r, static_cast<std::size_t>(c.geometry.projectionWidth())),
                        "decode rows and their ingress disagree on the projections of a compressor");
                    return cuda::IngressCompactStateBinding{CompressorPoolArgs{kOneRow, c.geometry, position, projected.kv.output, projected.score.output,
                        c.ape, c.stateKV, c.stateScore, c.gain, c.epsilon, c.rope, c.pool}, c.stateKV, c.stateScore};
                };
                if (s.attentionCarry) first.compressor->state = committed(s.attention, *first.compressor);
                if (s.indexerCarry) first.indexer->compressor.state = committed(s.indexer, first.indexer->compressor);
                const auto *const key = at(s.currentKeys, r, dim);
                cuda::NativeAttentionBinding native{DeviceRowRange::fullyActive(1),
                    SparseAttentionArgs{.extent = kOneRow, .heads = s.heads, .format = s.format, .window = s.window, .ratio = s.ratio,
                        .topK = s.index ? s.shortlist.topK : 0, .access = access, .scale = s.scale, .rope = s.rope, .positions = position,
                        .query = at(s.query, r, heads * dim), .chunkKV = key, .rawRing = s.ring, .pool = s.attentionCarry ? s.attention.pool : nullptr,
                        .selected = s.index ? at(s.shortlist.selected, r, static_cast<std::size_t>(s.shortlist.topK)) : nullptr, .sinks = s.sinks,
                        .output = at(s.output, r, heads * dim), .partial = at(s.partial, r, deepSeekV4SparseAttentionPartialElements(heads, dim)),
                        .keyChunks = kDeepSeekV4SparseAttentionChunks},
                    RawStoreArgs{kOneRow, s.format, s.window, position, key, s.ring},
                    std::nullopt, cuda::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw};
                if (s.index)
                {
                    const auto &i = s.shortlist;
                    const auto slots = static_cast<std::size_t>(i.contextLimit / 4);
                    native.indexer = IndexerTopKArgs{kOneRow, i.heads, i.format, 4, i.topK, static_cast<int>(slots), 1, position,
                        at(i.query, r, static_cast<std::size_t>(i.heads) * i.format.headDim), at(i.weights, r, static_cast<std::size_t>(i.heads)),
                        i.weightScale, s.indexer.pool, at(i.scores, r, slots), at(i.selected, r, static_cast<std::size_t>(i.topK))};
                    native.admittedContext = i.contextLimit;
                }
                native.flow = flow + r;
                native.exact = weights;
                native.paged = decodeRows_->seats.has_value();
                auto last = slice(cut, r);
                last.raw = native.raw;
                rows.push_back(cuda::NativeAttentionProgram::preparePreSum(device(), first, native, last, generation_, reserve, DecodeAttentionLayout::HopperFlow));
            }
            if (decodeRows_->seats)
            {
                void *wideTable = nullptr;
                std::size_t wideTableBytes = 0u;
                if (static_cast<std::size_t>(s.rows) > decode_flow::PreAttentionRowsSchedule::kMaxRows || decodeRows_->reqFirst != nullptr || decodeRows_->liveRows != nullptr)
                {
                    wideTable = workspace_->getBuffer(wideTableName());
                    wideTableBytes = static_cast<std::size_t>(s.rows) * cuda::NativeAttentionRowsGrid::kWideTableRowBytes;
                }
                seatRows_.push_back(cuda::NativeAttentionRowsGrid::prepare(device(),
                    rows, storage.rows, generation_, reserve,
                    cuda::PreAttentionRowsKind::Seats, &*decodeRows_->seats, decodeRows_->seatWidth,
                    wideTable, wideTableBytes, stream, decodeRows_->reqFirst, decodeRows_->reqWidth, decodeRows_->liveRows));
                if (decodeRows_->registry)
                {
                    auto undo = rows[0].committedAttentionState();
                    // Serving bodies read and write the per-seat banks in the serving pool, not the single-seat arena roots.
                    undo.ring = decodeRows_->seats->ring;
                    if (undo.attentionKV)
                    {
                        undo.attentionKV = decodeRows_->seats->attention.kv;
                        undo.attentionScore = decodeRows_->seats->attention.score;
                    }
                    if (undo.indexerKV)
                    {
                        undo.indexerKV = decodeRows_->seats->indexer.kv;
                        undo.indexerScore = decodeRows_->seats->indexer.score;
                    }
                    auto *const saved = static_cast<std::uint8_t *>(replacedBase_) + decodeRows_->byteOffset;
                    const unsigned maxUndoWidth = decodeRows_->reqFirst ? serving_step::kMaxDrafts + 1u : decodeRows_->seatWidth;
                    requireRegion(undo.valid(maxUndoWidth) && decodeRows_->bytes >= undo.bytes(static_cast<std::uint32_t>(s.rows)) &&
                        reinterpret_cast<std::uintptr_t>(saved) % 16u == 0u,
                        "serving decode rows need a valid per-seat undo state and replaced-state bank");
                    undo.saved = saved;
                    decodeRows_->registry->report(decodeRows_->layer, undo);
                    auto *const table = reinterpret_cast<VerifierUndoLayer *>(static_cast<std::byte *>(replacedBase_) + decodeRows_->tableOffset);
                    cuda::storeVerifierUndoLayer(undo, table + decodeRows_->layer, stream);
                    if (decodeRows_->layer == 0u)
                        save_.emplace(cuda::VerifierSaveProgram::prepare(device(), table, decodeRows_->tableBytes / sizeof(VerifierUndoLayer), all.queryFinish.positions,
                            static_cast<unsigned>(s.rows), decodeRows_->seats->seat, decodeRows_->seatCount,
                            decodeRows_->reqFirst ? 1u : decodeRows_->seatWidth, decodeRows_->reqFirst, decodeRows_->liveRows));
                }
            }
            else
            {
                rows_.emplace(cuda::NativeAttentionRowsProgram::prepare(device(), rows, storage.rows,
                    std::span<std::byte>{static_cast<std::byte *>(replacedBase_) + decodeRows_->byteOffset, decodeRows_->bytes}, generation_, reserve));
                decodeRows_->registry->report(decodeRows_->layer, rows_->undo());
                auto *const table = reinterpret_cast<VerifierUndoLayer *>(static_cast<std::byte *>(replacedBase_) + decodeRows_->tableOffset);
                cuda::storeVerifierUndoLayer(rows_->undo(), table + decodeRows_->layer, stream);
                if (!decodeRows_->savedRoots.empty())
                    save_.emplace(cuda::VerifierSaveProgram::prepare(device(), table, decodeRows_->tableBytes / sizeof(VerifierUndoLayer), all.queryFinish.positions,
                        static_cast<unsigned>(s.rows)));
            }
            if (auto tape = ingress_->priorTape(stream))
            {
                requireRegion(all.priorFFN && all.priorFFN->write.output && tape->retainedRows == s.rows, "decode rows observe the completed streams of every row");
                tapeStreams_ = all.priorFFN->write.output;
                tapeHC_ = all.priorFFN->write.hc;
                tapeHidden_ = all.priorFFN->write.hidden;
                tape_ = std::move(tape);
            }
        }

        std::string wideTableName() const
        {
            return "dsv4_pre_wide_table_" + std::to_string(width_) + "x" + std::to_string(decodeRows_->seatWidth) +
                "_" + std::to_string(decodeRows_->layer);
        }

        const int width_;
        std::unique_ptr<PreSumIngressOwner> ingress_;
        std::vector<std::unique_ptr<Bank>> banks_; ///< In execution order.
        std::unique_ptr<FusedWoProjectionOwner> output_;
        StageBufferContract contract_;
        std::optional<cuda::VerifierPreSumProgram> program_;
        const std::optional<VerifierDecodeRows> decodeRows_;
        std::optional<cuda::NativeAttentionRowsProgram> rows_;
        std::vector<cuda::NativeAttentionRowsGrid> seatRows_; ///< Instead of rows_ for rows of different requests, split into waves of <= 8 rows.
        std::optional<cuda::VerifierSaveProgram> save_; ///< First layer only.
        std::array<std::shared_ptr<const ProjectionFP8PreparedOwner>, 6> planes_{}; ///< Kept while a capture embeds their addresses.
        std::optional<cuda::DSparkHCTape> tape_;
        const float *tapeStreams_ = nullptr;
        int tapeHC_ = 0, tapeHidden_ = 0;
        void *replacedBase_ = nullptr;
        PeerPushBinding attentionSum_{}; ///< Original endpoint; a row uses its channel.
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
    if (region.decodeRows)
    {
        // One member names the whole committed state of the layer. No tentative bank exists.
        requireRegion(!region.raw && !region.attentionCompressor && !region.indexerCompressor && !region.selection, "decode rows keep no pending bank stages");
        absorb.template operator()<Bank::DecodeRows>(region.attention);
    }
    else
    {
        requireRegion(region.raw.has_value(), "the layer lost its pending raw records");
        absorb.template operator()<Bank::PackRaw>(*region.raw);
        if (region.attentionCompressor) absorb.template operator()<Bank::Compress>(*region.attentionCompressor);
        if (region.indexerCompressor) absorb.template operator()<Bank::Compress>(*region.indexerCompressor);
        if (region.selection) absorb.template operator()<Bank::Select>(*region.selection);
        absorb.template operator()<Bank::Attend>(region.attention);
        requireRegion(graph.hasDependency(region.attention.name(), region.raw->name()), "the layer lost its order of banks and attention");
    }
    requireRegion(graph.hasDependency(region.lowRank.name(), region.attention.name()) && graph.hasDependency(region.output.name(), region.lowRank.name()),
        "the layer lost its order of attention and output projection");
    auto ingress = makePreSumIngress(graph, device, width, region.ingress);
    auto output = makePreSumProjection(graph, device, width, region.lowRank, region.output);
    members.insert(members.end(), {region.lowRank, region.output});
    (void)lowerLocalMegakernelRegion(graph, {.members = std::move(members), .terminal = region.output,
        .replacement = std::make_unique<RetainedVerifierPreSum>(device, width, std::move(ingress), std::move(banks), std::move(output), region.decodeRows)});
}
} // namespace llaminar2::deepseek4
#endif
