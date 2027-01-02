/**
 * @file CUDADeepSeekV4PrefillGridControl.inc
 * @brief Bind all dense TP prefill geometry at the initial, immutable chunk frontier.
 *
 * Work operands stay in the original programs. This bounded sizing node
 * only reads the chunk publication and cold geometry; it must not read any
 * intermediate written by a later layer phase or advance hosted tickets.
 */
#include "CUDADeepSeekV4PrefillGridControl.h"
#include "kernels/cuda/moe/CUDAPrefillCpuHandover.h"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace post = post_attention;
    using namespace ingress;
    /** @brief Exact original sizing arguments, passed by value in CUDA's graph node parameter image. */
    struct DensePrefillGridImage
    {
        PrefillIngressArgs ingress;
        AttentionRows attention;
        CompetitiveShortlist shortlist;
        post::NativePrefillProjectionArguments projection;
        post::NativePrefillPostArguments postArgs;
        unsigned ingressResident, postResident;
    };
    static_assert(sizeof(DensePrefillGridImage) + 4u * sizeof(cudaGraphDeviceNode_t) <= 32764u);

#if CUDART_VERSION >= 13000
    /** @brief The third handle of every selector, and the grid cap behind it. Without a declared
     * hand-over the handle stays zero and is an ordinary argument, not a role of the group. */
    struct CpuHandoverSize
    {
        cudaGraphDeviceNode_t node;
        unsigned resident;
    };

    /** @brief Size the hand-over to the CPU experts from the same live count. It never becomes empty. */
    __device__ __forceinline__ void setCpuHandoverWork(CpuHandoverSize size, unsigned rows)
    {
        if (size.node) setAttentionWork(size.node, ::llaminar2::cuda_moe_packet::prefillCpuHandoverBlocks(rows, size.resident));
    }

    /** @brief The original counted pre-sum and post each use their own live peak
     * and loaded occupancy. Both reads precede any writes to the shared banks. */
    __global__ void selectPortablePrefillLayer(cudaGraphDeviceNode_t pre, cudaGraphDeviceNode_t postNode,
        cudaGraphDeviceNode_t handover, unsigned handoverResident, const __grid_constant__ DensePrefillGridImage a)
    {
        const unsigned rows = a.attention.rows.activeRows();
        setCpuHandoverWork({handover, handoverResident}, rows);
        setAttentionWork(pre, portablePreSumBlocks(a.ingress, a.attention, a.shortlist,
            a.projection.projection, a.ingressResident));
        setAttentionWork(postNode, rows ? post::countedPostBlocks(a.postArgs, rows, a.postResident) : 0u);
    }

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    /** @brief One immutable live publication sizes both sides of the original TP sum.
     * Even a single live row requires the FP32 mixer weight plane; cold admission caps the
     * grid at that plane's unpadded float4 work. Empty chunks submit neither compute node.
     */
    __global__ void selectJoinedPrefillLayer(cudaGraphDeviceNode_t pre, cudaGraphDeviceNode_t postNode,
        cudaGraphDeviceNode_t handover, unsigned handoverResident,
        DeviceRowRange extent, const std::int32_t *positions, unsigned preResident, unsigned postResident,
        DenseTPPrefillGridControl::TerminalRow terminal)
    {
        const unsigned rows = extent.activeRows();
        setCpuHandoverWork({handover, handoverResident}, rows);
        if (rows) (void)checkedStart(positions, rows);
        setAttentionWork(pre, rows ? preResident : 0u);
        unsigned behind = rows;
        if (terminal.state)
        {
            behind = rows ? 1u : 0u;
            terminal.state[0] = static_cast<std::int32_t>(behind);
            terminal.state[1] = rows ? terminal.tokens[rows - 1u] : 0;
        }
        setAttentionWork(postNode, groupedPostLiveBlocks(behind, postResident));
    }

    /** @brief FP32-trunk shards retain the exact 256-lane post work function.
     * In particular, mapped route scatter owns topK slots per live row. The
     * controller borrows the same immutable post geometry, not a grouped cap.
     */
    __global__ void selectJoinedExactPrefillLayer(cudaGraphDeviceNode_t pre, cudaGraphDeviceNode_t postNode,
        cudaGraphDeviceNode_t handover, unsigned handoverResident,
        const __grid_constant__ post::NativePrefillPostArguments args, const std::int32_t *positions,
        unsigned preResident, unsigned postResident)
    {
        const unsigned rows = args.rows.activeRows();
        setCpuHandoverWork({handover, handoverResident}, rows);
        if (rows) (void)checkedStart(positions, rows);
        setAttentionWork(pre, rows ? preResident : 0u);
        setAttentionWork(postNode, rows ? post::countedPostBlocks(args, rows, postResident) : 0u);
    }

    /** @brief A native HC weight can bypass the FP32 mixer plane. Bound
     * the resident grid by the largest real projection or sparse wave,
     * counting the mixer conversion only when the producer emits it. */
    __global__ void selectJoinedGeneralPrefillLayer(cudaGraphDeviceNode_t pre, cudaGraphDeviceNode_t postNode,
        cudaGraphDeviceNode_t handover, unsigned handoverResident,
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ AttentionRows sparse,
        const __grid_constant__ post::NativePrefillPostArguments args, unsigned resident, unsigned postResident,
        const __grid_constant__ post_attention::PrefillProjectionTiles wo)
    {
        const unsigned rows = sparse.rows.activeRows();
        setCpuHandoverWork({handover, handoverResident}, rows);
        unsigned blocks = 0;
        if (rows)
        {
            const auto first = checkedStart(sparse.positions, rows);
            blocks = max(prefillIngressGrid(a, rows, resident), sparsePrefillBlocks(sparse, first, rows));
            // No original tiles exist for a split BF16 pair. For native Wo,
            // even one row may expose more output tiles than ingress work.
            if (wo.output.count) blocks = max(blocks, min(resident, post_attention::prefillProjectionWork(wo, rows)));
            if (a.mix.projections[0].kind == wave::ResidentProjectionEncoding::F32)
            {
                const auto work = std::uint64_t(a.mix.projections[0].columns) * a.mix.reduction / (4u * backend::kThreads);
                blocks = max(blocks, work >= resident ? resident : unsigned(work));
            }
        }
        setAttentionWork(pre, blocks);
        // Native Wo never implies an exact post: the residual policy owns
        // grouped occupancy independently of the FP32 partial's precision.
        const auto postBlocks = a.bf16Trunk ? groupedPostLiveBlocks(rows, postResident) :
            (rows ? post::countedPostBlocks(args, rows, postResident) : 0u);
        setAttentionWork(postNode, postBlocks);
    }

#endif

    /** @brief Expose the prepared cooperative body without replacing its compiled entry or workspace. */
    CUDACapturedKernelWork denseCooperativeWork(const NativeCooperativeKernelAdmission &a, void **arguments)
    {
        return {{.func = const_cast<void *>(a.function()), .gridDim = dim3(1), .blockDim = dim3(a.threads()),
            .sharedMemBytes = static_cast<unsigned>(a.dynamicSharedBytes()), .kernelParams = arguments},
            CUDACapturedKernelGrid::Cooperative};
    }
#endif
}

struct DenseTPPrefillGridControl::Impl
{
    DeviceId device;
    DeviceRowRange::CaptureIdentity rows;
    const std::int32_t *positions;
    TerminalRow terminal{};
    bool selected;
    WoCut wo;
    std::shared_ptr<const CUDASharedDeferredKernelGroup> group;
    std::shared_ptr<const PrefillIngressProgram::Impl> ingress;
    std::shared_ptr<const NativeAttentionProgram::Impl> attention;
    std::shared_ptr<const PackedPrefillPostAttentionProgram::Impl> post;
    void *stream = nullptr;
    std::uint64_t generation = 0;
    CountedRoutedArithmetic family;
    IndexQueryImage image;
    bool handsOver = false; ///< Whether the group has the third role.
    std::optional<::llaminar2::cuda_moe_packet::PrefillCpuHandoverProgram> handover;
    void *handoverStream = nullptr;

    static constexpr bool joinedWindow(WoCut cut) noexcept
    { return cut == WoCut::JoinedWindow || cut == WoCut::JoinedTerminalWindow || cut == WoCut::JoinedExactWindow ||
        cut == WoCut::JoinedTransposedWindow; }

    /** @brief The two retained programs must meet at one physical query slot. */
    void checkQueryEdge() const
    {
        if (!ingress || !attention || !ingress->arguments.queryFinish.data ||
            ingress->arguments.queryFinish.data != attention->attention.query)
            throw std::invalid_argument("DeepSeek-V4 sparse attention lost its original query producer");
        if (selected && (!attention->indexed || !ingress->arguments.indexFinish.data ||
            ingress->arguments.indexFinish.data != attention->indexed->indexer.query))
            throw std::invalid_argument("DeepSeek-V4 CSA score does not consume its ingress query image");
    }

    template<class P>
    void attach(std::shared_ptr<const P> &slot, const std::shared_ptr<const P> &bound,
        DeviceRowRange range, void *owner, std::uint64_t epoch)
    {
        if (slot || !owner || reinterpret_cast<std::uintptr_t>(owner) <= 2u || range.captureIdentity() != rows ||
            (stream && (stream != owner || generation != epoch)))
            throw std::invalid_argument("DeepSeek-V4 dense prefill grid roster has a duplicate, foreign extent, stream or workspace");
        slot = bound;
        stream = owner;
        generation = epoch;
    }
};

DenseTPPrefillGridControl::DenseTPPrefillGridControl(DeviceId device, DeviceRowRange rows,
    const std::int32_t *positions, bool selected, WoCut wo, CountedRoutedArithmetic family, IndexQueryImage image, TerminalRow terminal)
    : impl_(std::make_unique<Impl>(Impl{.device = device, .rows = rows.captureIdentity(), .positions = positions,
          .selected = selected, .wo = wo, .group = std::make_shared<const CUDASharedDeferredKernelGroup>(
              CUDASharedDeferredKernelGroup{kWorkNodes})}))
{
    if (!device.is_cuda() || !rows.countOwner() || !positions)
        throw std::invalid_argument("DeepSeek-V4 dense prefill grid roster requires its original CUDA chunk publication");
    impl_->family = family;
    impl_->terminal = terminal;
    if (terminal && (!terminal.tokens || (wo != WoCut::JoinedDecoded && wo != WoCut::JoinedTerminalWindow)))
        throw std::invalid_argument("DeepSeek-V4 terminal row requires the last layer's FP32 partial and the chunk tokens");
    const bool exact = wo == WoCut::JoinedExactWindow || wo == WoCut::JoinedExactDecoded ||
        wo == WoCut::JoinedOriginal || wo == WoCut::JoinedHopperGeneral || wo == WoCut::JoinedHopperVariable ||
        wo == WoCut::JoinedNativeHot || wo == WoCut::JoinedNativeGeneral;
    if (((Impl::joinedWindow(wo) || wo == WoCut::JoinedTransposed) && selected) ||
        ((wo == WoCut::JoinedIndexed || wo == WoCut::JoinedStriped) && !selected) ||
        (selected && !exact && image != IndexQueryImage::SwizzledE4M3) ||
        family != (exact ? CountedRoutedArithmetic::ExactQ8 : CountedRoutedArithmetic::GroupedBF16))
        throw std::invalid_argument("DeepSeek-V4 sparse reader requires its original trunk, query and shortlist policy");
    validateIndexQueryImage(image, indexerArithmetic() == IndexerArithmetic::HopperDirectQuery);
    impl_->image = image;
}

pre_attention::Ingress DenseTPPrefillGridControl::joinedIngress() const noexcept
{
    using Contract = pre_attention::Ingress;
    if (impl_->wo == WoCut::JoinedOriginal) return Contract::Original;
    if (impl_->wo == WoCut::JoinedHopperGeneral) return Contract::HopperGeneral;
    if (impl_->wo == WoCut::JoinedHopperVariable) return Contract::HopperVariable;
    if (impl_->wo == WoCut::JoinedNativeHot) return Contract::HopperNativeHot;
    if (impl_->wo == WoCut::JoinedNativeGeneral) return Contract::HopperNativeGeneral;
    if (impl_->wo == WoCut::JoinedNativeGrouped) return Contract::HopperNativeGrouped;
    if (impl_->family == CountedRoutedArithmetic::ExactQ8) return Contract::Exact;
    return impl_->wo == WoCut::JoinedDecoded || impl_->wo == WoCut::JoinedTerminalWindow
        ? Contract::GroupedTerminal : Contract::GroupedInterior;
}

bool DenseTPPrefillGridControl::exchangesShortlist() const noexcept
{ return impl_->wo == WoCut::JoinedStriped; }

bool DenseTPPrefillGridControl::keepsTerminalRow() const noexcept { return static_cast<bool>(impl_->terminal); }

DeviceRowRange DenseTPPrefillGridControl::rowsBehindAttention() const
{ return DeviceRowRange::deviceCounted(impl_->rows.physical_rows, impl_->terminal ? impl_->terminal.state : impl_->rows.count); }

SparseQueryImage DenseTPPrefillGridControl::sparseImage() const noexcept
{
    return impl_->wo == WoCut::JoinedTransposed || impl_->wo == WoCut::JoinedIndexed || impl_->wo == WoCut::JoinedStriped ||
            impl_->wo == WoCut::JoinedTransposedWindow
        ? SparseQueryImage::TransposedBF16 : SparseQueryImage::FloatHeads;
}

IndexQueryImage DenseTPPrefillGridControl::queryImage() const noexcept { return impl_->image; }

IndexerArithmetic DenseTPPrefillGridControl::indexerArithmetic() const noexcept
{
    return impl_->selected ? prefillIndexerArithmetic(impl_->family) : IndexerArithmetic::Exact;
}
DenseTPPrefillGridControl::~DenseTPPrefillGridControl() = default;

void DenseTPPrefillGridControl::bind(const PrefillIngressProgram &p, void *stream, std::uint64_t generation)
{
    if (!p.impl_ || p.impl_->device != impl_->device || p.impl_->generation != generation ||
        (impl_->wo == WoCut::JoinedHopperGeneral || impl_->wo == WoCut::JoinedNativeGeneral) !=
            (p.impl_->arguments.member == ingress::IngressMember::HopperGeneral) ||
        (impl_->wo == WoCut::JoinedOriginal && (p.impl_->arguments.member != ingress::IngressMember::Original ||
            p.impl_->arguments.query.fixedKDouble || p.impl_->arguments.mix.fixedKDouble || p.impl_->arguments.normalized.fixedKDouble)) ||
        p.impl_->arguments.queryFinish.positions != impl_->positions ||
        p.impl_->arguments.indexerArithmetic != indexerArithmetic() ||
        p.impl_->arguments.fusedSparseQuery != (sparseImage() == SparseQueryImage::TransposedBF16) ||
        p.impl_->arguments.bf16Trunk != (impl_->family == CountedRoutedArithmetic::GroupedBF16) ||
        indexQueryImage(indexerArithmetic() == IndexerArithmetic::HopperDirectQuery,
            p.impl_->arguments.member == ingress::IngressMember::HopperBF16) != queryImage())
        throw std::invalid_argument("DeepSeek-V4 grid roster lost its original prefill ingress");
    impl_->attach(impl_->ingress, p.impl_, p.impl_->arguments.rows, stream, generation);
}

void DenseTPPrefillGridControl::bind(const NativeAttentionProgram &p, void *stream, std::uint64_t generation)
{
    if (!p.impl_ || p.impl_->phase != NativeAttentionPhase::CountedTensorParallelPrefill ||
        p.impl_->rows.positions != impl_->positions || p.impl_->generation != generation ||
        p.impl_->queryImage != queryImage() || p.impl_->sparseImage != sparseImage() ||
        !p.impl_->countedSparse || p.impl_->countedSparse->device() != impl_->device ||
        p.impl_->joined != joinedIngress() ||
        p.impl_->originalWo.has_value() != usesOriginalWo() ||
        p.impl_->fusedWo.has_value() == usesOriginalWo() ||
        p.impl_->indexed.has_value() != impl_->selected || p.impl_->exchange.has_value() != exchangesShortlist() ||
        p.impl_->cooperative.has_value() ||
        (impl_->selected && p.impl_->indexed->arithmetic != indexerArithmetic()))
        throw std::invalid_argument("DeepSeek-V4 grid roster lost its original sparse/shortlist program");
    impl_->attach(impl_->attention, p.impl_, p.impl_->rows.rows, stream, generation);
}

void DenseTPPrefillGridControl::bind(const PackedPrefillPostAttentionProgram &p, void *stream, std::uint64_t generation)
{
    if (!p.impl_ || p.impl_->program.admission.device() != impl_->device ||
        p.impl_->program.admission.generation() != generation || p.impl_->program.selectorThreads != 1u ||
        hasGroupedRoutedPost(p.impl_->program.routedPost) != requiresGroupedRoutedPrefillWorkspace(impl_->family) ||
        p.impl_->program.args.compute.prefix.producer != post::AttentionHCProducer::Reduced ||
        !::llaminar2::cuda::moe::residentShard(p.impl_->program.args.compute.ownership.ownership))
        throw std::invalid_argument("DeepSeek-V4 grid roster requires a CUDA F-shard post following the original sum");
    // The local program publishes either a folded FFN bank or raw cohort
    // slots. A mapped CPU return is a separate graph edge, not a local fold.
    const auto &a = p.impl_->program.args.compute;
    if (a.prefix.attentionBlock16 != (joinedIngress() == pre_attention::Ingress::GroupedInterior) ||
        (a.prefix.hcTrunk == post::PrefillHCTrunk::FP32) != (impl_->family == CountedRoutedArithmetic::ExactQ8))
        throw std::invalid_argument("DeepSeek-V4 joined post requires matching residual and attention sum formats");
    const bool mapped = a.ownership.ownership == ::llaminar2::cuda::moe::ResidentWholeExpertOwnership::MappedIntermediateShard;
    if (mapped != (a.scatter.canonical != nullptr) || (mapped && (a.commit.combined || a.commit.routed)))
        throw std::invalid_argument("DeepSeek-V4 grid roster has a conflicting mapped route-slot publisher");
    if (impl_->terminal)
    {
        // The post grid has its own count, but the same capacity as the chunk.
        const auto behind = p.impl_->program.args.rows;
        if (behind.countOwner() != impl_->terminal.state || behind.captureIdentity() != rowsBehindAttention().captureIdentity())
            throw std::invalid_argument("DeepSeek-V4 terminal post grid lost its row count");
        impl_->attach(impl_->post, p.impl_, DeviceRowRange::deviceCounted(impl_->rows.physical_rows, impl_->rows.count), stream, generation);
        return;
    }
    impl_->attach(impl_->post, p.impl_, p.impl_->program.args.rows, stream, generation);
}

void DenseTPPrefillGridControl::declareCpuHandover()
{
    auto &p = *impl_;
    if (p.handsOver || p.ingress || p.attention || p.post || p.terminal)
        throw std::logic_error("DeepSeek-V4 CPU hand-over must join the layer's grid control before any program, and once");
    p.handsOver = true;
    p.group = std::make_shared<const CUDASharedDeferredKernelGroup>(CUDASharedDeferredKernelGroup{kWorkNodes + 1u});
}

void DenseTPPrefillGridControl::bind(const ::llaminar2::cuda_moe_packet::PrefillCpuHandoverProgram &program, void *stream)
{
    auto &p = *impl_;
    const auto &a = program.arguments;
    if (!p.handsOver || p.handover || reinterpret_cast<std::uintptr_t>(stream) <= 2u || !program.function || !a.resident ||
        a.liveRows != p.rows.count || a.capacity != p.rows.physical_rows)
        throw std::invalid_argument("DeepSeek-V4 grid roster received a duplicate or foreign CPU hand-over");
    p.handover = program;
    p.handoverStream = stream;
}

void DenseTPPrefillGridControl::retire(Role role) noexcept
{
    auto &p = *impl_;
    switch (role)
    {
    case Role::Ingress: p.ingress.reset(); break;
    case Role::Attention: p.attention.reset(); break;
    case Role::Post: p.post.reset(); break;
    case Role::CpuHandover: p.handover.reset(); p.handoverStream = nullptr; break;
    }
    if (!p.ingress && !p.attention && !p.post)
    {
        p.stream = nullptr;
        p.generation = 0;
    }
}

std::uint64_t DenseTPPrefillGridControl::captureSignature(Role role) const noexcept
{
    // Distinguish shared, window/selected and ordered role. The stage also
    // fingerprints its own immutable operand values and verifies its leases.
    // Post must also identify which controller it shares, even without Q reads.
    // Bits [0,3) identify the role, [3,8) the projection cut and [8,11) the handle count.
    static_assert(static_cast<unsigned>(Role::CpuHandover) < 8u && kWorkNodes + 1u < 8u);
    static_assert(static_cast<unsigned>(WoCut::JoinedHopperVariable) < 32u);
    const auto signature = 0x4453503454500000ull | (static_cast<unsigned>(keepsTerminalRow()) << 12u) | (static_cast<unsigned>(impl_->selected) << 11u) |
        ((kWorkNodes + (impl_->handsOver ? 1u : 0u)) << 8u) |
        (static_cast<unsigned>(impl_->wo) << 3u) | static_cast<unsigned>(role);
    // Direct Q changes both ends of this graph edge.
    return (role == Role::Attention || role == Role::Ingress) && impl_->selected
        ? mixIndexQueryImage(mixIndexerCaptureArithmetic(signature, indexerArithmetic()), queryImage()) : signature;
}

void DenseTPPrefillGridControl::recordCpuHandover(void *stream) const
{
#if CUDART_VERSION >= 13000
    const auto &p = *impl_;
    if (!p.handover || stream != p.handoverStream || stream != p.stream)
        throw std::invalid_argument("DeepSeek-V4 CPU hand-over was not sealed with its layer's grid roster");
    auto arguments = p.handover->arguments;
    void *workArguments[]{&arguments};
    const CUDACapturedKernelWork work{{.func = const_cast<void *>(p.handover->function), .gridDim = dim3(1),
        .blockDim = dim3(p.handover->threads), .kernelParams = workArguments}, CUDACapturedKernelGrid::Cooperative};
    const auto status = appendCUDASharedDeferredKernelChain(static_cast<cudaStream_t>(stream), p.group, kWorkNodes,
        nullptr, 0, {&work, 1});
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 CPU hand-over recording: ") + cudaGetErrorString(status));
#else
    (void)stream;
    throw std::runtime_error("DeepSeek-V4 CPU hand-over requires CUDA 13 device-updated work nodes");
#endif
}

void DenseTPPrefillGridControl::record(Role role, void *stream, std::uint64_t generation) const
{
#if CUDART_VERSION >= 13000
    const auto &p = *impl_;
    if (role == Role::Ingress)
        throw std::logic_error("DeepSeek-V4 prefill ingress is recorded with the attention of its layer");
    if (role == Role::CpuHandover)
        throw std::logic_error("DeepSeek-V4 CPU hand-over has its own recording entry");
    if (!p.ingress || !p.attention || !p.post || stream != p.stream || generation != p.generation ||
        (p.handsOver && (!p.handover || p.handoverStream != stream)))
        throw std::invalid_argument("DeepSeek-V4 dense prefill grid roster was not completely sealed before recording");
    p.checkQueryEdge();
    const auto native = static_cast<cudaStream_t>(stream);
    // Zero in every slot: the first group->roles of them become handles when the graph is lowered.
    cudaGraphDeviceNode_t handles[kWorkNodes + 1u]{};
    auto handoverResident = p.handover ? p.handover->arguments.resident : 0u;
    cudaError_t status = cudaErrorInvalidValue;
    if (p.wo == WoCut::JoinedOriginal && role != Role::Post)
    {
        const auto &a = p.ingress->arguments;
        const auto &s = p.attention->attention;
        const auto &admission = *p.attention->countedSparse;
        const auto *index = p.selected ? &p.attention->indexed->indexer : nullptr;
        constexpr auto weights = static_cast<unsigned>(ingress::NormalizedRole::IndexWeight);
        if (a.bf16Trunk || a.fusedSparseQuery || s.paged.seat || a.compressedAttention.pool.paged.seat || // Its raw store and readers know one block of state only.
            a.queryOwner != ingress::QueryFinishOwner::CountedWarp || a.rawFinish.data != s.chunkKV ||
            a.rawFinish.positions != s.positions || a.queryFinish.heads != s.heads || a.queryFinish.headDim != s.format.headDim ||
            a.query.count != (index ? 2u : 1u) || a.compressedAttention.pool.pool != s.pool ||
            (s.pool && a.compressedAttention.pool.geometry.ratio != s.ratio) ||
            (index ? a.compressedIndexer.pool.pool != index->pool || a.normalized.count <= weights ||
                a.normalized.projections[weights].output != index->weights || a.indexFinish.positions != index->positions ||
                a.indexFinish.heads != index->heads || a.indexFinish.headDim != index->format.headDim :
                a.compressedIndexer.pool.pool != nullptr))
            throw std::invalid_argument("DeepSeek-V4 portable pre-sum requires the original projection and compact state publishers");
        DensePrefillGridImage image{a, p.attention->rows, p.attention->indexed.value_or(CompetitiveShortlist{}),
            {a.rows, *p.attention->originalWo, p.attention->raw}, p.post->program.args,
            admission.maximumGrid(), p.post->program.admission.maximumGrid()};
        void *selectArgs[]{&handles[0], &handles[1], &handles[2], &handoverResident, &image};
        const cudaKernelNodeParams control{.func = reinterpret_cast<void *>(selectPortablePrefillLayer),
            .gridDim = dim3(1), .blockDim = dim3(1), .kernelParams = selectArgs};
        auto sparse = s;
        image.ingress.visit = p.attention->visit;
        void *args[]{&image.ingress, &sparse, &image.shortlist, &image.projection.raw, &image.projection.projection};
        const auto work = denseCooperativeWork(admission, args);
        status = appendCUDASharedDeferredKernelChain(native, p.group, 0, &control, std::size(selectArgs), {&work, 1});
    }
    else
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
    if (role != Role::Post)
    {
        const auto &a = p.ingress->arguments;
        const auto &s = p.attention->attention;
        const auto &admission = *p.attention->countedSparse;
        const bool nativeWo = usesOriginalWo();
        // Both compressed readers use a decoded pool. The original terminal
        // K16 reader and window retain FP32 query heads, not transposed BF16.
        const bool exact = p.family == CountedRoutedArithmetic::ExactQ8;
        const bool general = p.wo == WoCut::JoinedHopperGeneral || p.wo == WoCut::JoinedNativeGeneral;
        const bool linked = general || nativeWo || p.wo == WoCut::JoinedHopperVariable;
        const bool variable = exact && linked;
        const bool window = linked ? s.ratio == 0 : Impl::joinedWindow(p.wo);
        const bool sameSeat = (!s.pool || a.compressedAttention.pool.paged.seat == s.paged.seat) &&
            (!p.selected || a.compressedIndexer.pool.paged.seat == s.paged.seat);
        const bool compact = window ? !s.pool && !a.compressedAttention.pool.pool && !s.ratio &&
            s.access == CompressedAccess::None : s.pool && a.compressedAttention.pool.pool == s.pool &&
            a.compressedAttention.pool.geometry.ratio == s.ratio &&
            s.access == (p.selected ? CompressedAccess::Selected : CompressedAccess::All);
        const auto *index = p.selected ? &p.attention->indexed->indexer : nullptr;
        constexpr auto weights = static_cast<unsigned>(ingress::NormalizedRole::IndexWeight);
        const bool sameIndexer = index ? a.compressedIndexer.pool.pool == index->pool &&
            a.compressedIndexer.pool.geometry.ratio == index->ratio && a.normalized.count > weights &&
            a.normalized.projections[weights].output == index->weights && a.indexFinish.positions == index->positions &&
            index->stripeDegree == s.stripeDegree : !a.compressedIndexer.pool.pool && !s.stripeDegree;
        const auto &operands = p.ingress->splitOperands;
        const bool sameMember = general ? a.member == ingress::IngressMember::HopperGeneral &&
            std::holds_alternative<ingress::HopperGeneralIngressOperands>(operands) :
            a.member == ingress::IngressMember::HopperBF16 && std::holds_alternative<ingress::HopperIngressMaps>(operands);
        if (a.bf16Trunk == exact || !sameMember ||
            a.queryOwner != ingress::QueryFinishOwner::CountedWarp || a.queryFinish.headDim != s.format.headDim ||
            a.queryFinish.rope.ropeDim != s.format.ropeDim || a.queryFinish.heads != s.heads ||
            (!variable && (a.queryFinish.headDim != 512 || a.queryFinish.rope.ropeDim != 64 || a.read.hidden != 4096)) ||
            a.read.hc != 4 || a.read.head || !a.read.gain || a.read.hidden <= 0 || a.read.sinkhornIters < 1 ||
            a.normalized.input != a.read.output || a.normalized.reduction != static_cast<unsigned>(a.read.hidden) ||
            (index && (a.indexFinish.heads != index->heads || a.indexFinish.headDim != index->format.headDim)) ||
            a.fusedSparseQuery != (sparseImage() == SparseQueryImage::TransposedBF16) ||
            (p.attention->fusedWo && p.attention->fusedWo->arguments.output.bf16Sum) !=
                p.post->program.args.compute.prefix.attentionBlock16 ||
            // Producer and consumer of an inline sum name the same receive bank and endpoint; otherwise both leave it to the collective.
            (p.attention->fusedWo ? p.attention->fusedWo->arguments.output.sum.receive : nullptr) != p.post->program.grouped.attentionSum.receive ||
            (p.attention->fusedWo && p.attention->fusedWo->arguments.output.sum.peer.endpoints != p.post->program.grouped.attentionSum.peer.endpoints) ||
            a.query.count != (index ? 2u : 1u) || a.stripeDegree || a.stripeRank || a.rawFinish.data != s.chunkKV ||
            !compact || !sameSeat || !sameIndexer || (p.attention->fusedWo && p.attention->fusedWo->arguments.resident != admission.maximumGrid()) ||
            (!linked && admission.maximumGrid() > std::uint64_t(a.mix.projections[0].columns) * a.mix.reduction / (4u * admission.threads())) ||
            hasGroupedRoutedPost(p.post->program.routedPost) == exact)
            throw std::invalid_argument("DeepSeek-V4 joined attention lost its original live operands");
        auto preBlocks = admission.maximumGrid(), postBlocks = p.post->program.admission.maximumGrid();
        auto postArgs = p.post->program.args;
        auto args = a;
        args.visit = p.attention->visit;
        auto score = index ? *index : IndexerTopKArgs{};
        if (linked)
        {
            auto rows = p.attention->rows;
            const auto &indexed = p.attention->indexed;
            counted_indexer::JoinedScoreWork workScore{score, indexed ? indexed->tile : counted_indexer::TileLayout{},
                indexed ? indexed->firstCompetitivePosition : 0u};
            auto maps = operands;
            void *image = general ? static_cast<void *>(&std::get<ingress::HopperGeneralIngressOperands>(maps)) :
                static_cast<void *>(&std::get<ingress::HopperIngressMaps>(maps));
            auto wo = p.attention->originalWo.value_or(post_attention::PrefillProjectionTiles{});
            void *selectArgs[]{&handles[0], &handles[1], &handles[2], &handoverResident,
                &args, &rows, &postArgs, &preBlocks, &postBlocks, &wo};
            const cudaKernelNodeParams control{.func = reinterpret_cast<void *>(selectJoinedGeneralPrefillLayer),
                .gridDim = dim3(1), .blockDim = dim3(1), .kernelParams = selectArgs};
            if (nativeWo)
            {
                using Scratch = split_output::FusedWoArguments::SparseScratch;
                const auto &decoded = p.attention->predecoded;
                auto scratch = decoded ? Scratch{.decoded = {decoded->decoded, decoded->layout}} : Scratch{.window = {}};
                auto sparse = s;
                auto raw = p.attention->raw;
                auto iq = p.attention->woIQ;
                void *workArgs[]{&args, image, &sparse, &scratch, &raw, &wo, &workScore, &iq};
                const auto work = denseCooperativeWork(admission, workArgs);
                status = appendCUDASharedDeferredKernelChain(native, p.group, 0, &control, std::size(selectArgs), {&work, 1});
            }
            else
            {
                auto output = *p.attention->fusedWo;
                void *workArgs[]{&args, image, &output.arguments, &output.maps, &workScore};
                const auto work = denseCooperativeWork(admission, workArgs);
                status = appendCUDASharedDeferredKernelChain(native, p.group, 0, &control, std::size(selectArgs), {&work, 1});
            }
        }
        else
        {
            auto extent = a.rows;
            auto positions = p.positions;
            auto terminal = p.terminal;
            void *selectArgs[]{&handles[0], &handles[1], &handles[2], &handoverResident,
                exact ? static_cast<void *>(&postArgs) : static_cast<void *>(&extent), &positions, &preBlocks, &postBlocks, &terminal};
            const auto selector = exact ? reinterpret_cast<void *>(selectJoinedExactPrefillLayer)
                                        : reinterpret_cast<void *>(selectJoinedPrefillLayer);
            const cudaKernelNodeParams control{.func = selector,
                .gridDim = dim3(1), .blockDim = dim3(1), .kernelParams = selectArgs};
            auto output = *p.attention->fusedWo;
            auto maps = std::get<ingress::HopperIngressMaps>(operands);
            // The score and sparse phases see the same participant geometry. Never
            // overwrite the cold ingress image or record a separate score leaf.
            args.stripeDegree = score.stripeDegree;
            args.stripeRank = score.stripeRank;
            args.tailTile = score.tailTile = output.arguments.sparse.tailTile = terminal ? TerminalRow::kTile : 0u;
            auto exchange = p.attention->exchange.value_or(PeerPushPrefixBinding{});
            void *plain[]{&args, &maps, &output.arguments, &output.maps};
            void *indexed[]{&args, &maps, &output.arguments, &output.maps, &score, &exchange};
            const auto work = denseCooperativeWork(admission, index ? indexed : plain);
            status = appendCUDASharedDeferredKernelChain(native, p.group, 0, &control, std::size(selectArgs), {&work, 1});
        }
    }
    else
#endif
    if (role == Role::Post)
        status = p.post->program.withWorkArguments([&](void **arguments) {
            const auto work = denseCooperativeWork(p.post->program.admission, arguments);
            return appendCUDASharedDeferredKernelChain(native, p.group, kWorkNodes - 1u, nullptr, 0, {&work, 1});
        });
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 dense prefill grid roster recording: ") + cudaGetErrorString(status));
#else
    (void)role; (void)stream; (void)generation;
    throw std::runtime_error("DeepSeek-V4 dense prefill grid roster requires CUDA 13 device-updated work nodes");
#endif
}
}
