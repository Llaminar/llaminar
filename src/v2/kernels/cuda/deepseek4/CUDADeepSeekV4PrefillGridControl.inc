/**
 * @file CUDADeepSeekV4PrefillGridControl.inc
 * @brief Bind all dense TP prefill geometry at the initial, immutable chunk frontier.
 *
 * Work operands stay in the four original programs. This bounded sizing node
 * only reads the chunk publication and cold geometry; it must not read any
 * intermediate written by a later layer phase or advance hosted tickets.
 */
#include "CUDADeepSeekV4PrefillGridControl.h"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    /** @brief Exact original sizing arguments, passed by value in CUDA's graph node parameter image. */
    struct DensePrefillGridImage
    {
        PrefillIngressArgs ingress;
        AttentionRows attention;
        CompetitiveShortlist shortlist;
        post::NativePrefillProjectionArguments projection;
        post::NativePrefillPostArguments postArgs;
        unsigned ingressResident, shortlistResident, projectionResident, postResident;
    };
    static_assert(sizeof(DensePrefillGridImage) + 5u * sizeof(cudaGraphDeviceNode_t) <= 32764u);

#if CUDART_VERSION >= 13000
    template<bool Selected,bool FusedWo=false>
    __device__ void sizeDensePrefillLayer(const DensePrefillGridImage &a, cudaGraphDeviceNode_t ingress,
        cudaGraphDeviceNode_t shortlist, cudaGraphDeviceNode_t sparse, cudaGraphDeviceNode_t projection,
        cudaGraphDeviceNode_t postNode)
    {
        const auto rows = static_cast<unsigned>(a.attention.rows.activeRows());
        const auto first = rows ? checkedStart(a.attention.positions, rows) : 0u;
        setAttentionWork(ingress, prefillIngressGrid(a.ingress, rows, a.ingressResident));
        if constexpr (Selected)
        {
            const auto pass = countedScorePass(a.shortlist, first, rows);
            setAttentionWork(shortlist, countedScoreBlocks(a.shortlist, first, rows, pass, a.shortlistResident));
        }
        setAttentionWork(sparse, sparsePrefillBlocks(a.attention, first, rows));
        if constexpr (!FusedWo)
            setAttentionWork(projection, post::nativePrefillProjectionBlocks(a.projection, a.projectionResident));
        setAttentionWork(postNode, post::countedPostBlocks(a.postArgs, rows, a.postResident));
    }

    /** @brief The original counted pre-sum and post each use their own live peak
     * and loaded occupancy. Both reads precede any writes to the shared banks. */
    __global__ void selectPortablePrefillLayer(cudaGraphDeviceNode_t pre, cudaGraphDeviceNode_t postNode,
        const __grid_constant__ DensePrefillGridImage a)
    {
        const unsigned rows = a.attention.rows.activeRows();
        setAttentionWork(pre, portablePreSumBlocks(a.ingress, a.attention, a.shortlist,
            a.projection.projection, a.ingressResident));
        setAttentionWork(postNode, rows ? post::countedPostBlocks(a.postArgs, rows, a.postResident) : 0u);
    }

    __global__ void selectDensePrefillWindowLayer(cudaGraphDeviceNode_t ingress, cudaGraphDeviceNode_t sparse,
        cudaGraphDeviceNode_t projection, cudaGraphDeviceNode_t post, const __grid_constant__ DensePrefillGridImage a)
    {
        sizeDensePrefillLayer<false>(a, ingress, {}, sparse, projection, post);
    }

    __global__ void selectDensePrefillCSALayer(cudaGraphDeviceNode_t ingress, cudaGraphDeviceNode_t shortlist,
        cudaGraphDeviceNode_t sparse, cudaGraphDeviceNode_t projection, cudaGraphDeviceNode_t post,
        const __grid_constant__ DensePrefillGridImage a)
    {
        sizeDensePrefillLayer<true>(a, ingress, shortlist, sparse, projection, post);
    }

    __global__ void selectDensePrefillFusedWoHCA(cudaGraphDeviceNode_t ingress, cudaGraphDeviceNode_t sparse,
        cudaGraphDeviceNode_t post, const __grid_constant__ DensePrefillGridImage a)
    {
        sizeDensePrefillLayer<false,true>(a, ingress, {}, sparse, {}, post);
    }

    __global__ void selectDensePrefillFusedWoCSA(cudaGraphDeviceNode_t ingress, cudaGraphDeviceNode_t shortlist,
        cudaGraphDeviceNode_t sparse, cudaGraphDeviceNode_t post, const __grid_constant__ DensePrefillGridImage a)
    {
        sizeDensePrefillLayer<true,true>(a, ingress, shortlist, sparse, {}, post);
    }

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    /** @brief One immutable live publication sizes both sides of the original TP sum.
     * Even a single live row requires the FP32 mixer weight plane; cold admission caps the
     * grid at that plane's unpadded float4 work. Empty chunks submit neither compute node.
     */
    __global__ void selectJoinedPrefillLayer(cudaGraphDeviceNode_t pre, cudaGraphDeviceNode_t postNode,
        DeviceRowRange extent, const std::int32_t *positions, unsigned preResident, unsigned postResident,
        DenseTPPrefillGridControl::TerminalRow terminal)
    {
        const unsigned rows = extent.activeRows();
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
        const __grid_constant__ post::NativePrefillPostArguments args, const std::int32_t *positions,
        unsigned preResident, unsigned postResident)
    {
        const unsigned rows = args.rows.activeRows();
        if (rows) (void)checkedStart(positions, rows);
        setAttentionWork(pre, rows ? preResident : 0u);
        setAttentionWork(postNode, rows ? post::countedPostBlocks(args, rows, postResident) : 0u);
    }

    /** @brief A native HC weight can bypass the FP32 mixer plane. Bound
     * the resident grid by the largest real projection or sparse wave,
     * counting the mixer conversion only when the producer emits it. */
    __global__ void selectJoinedGeneralPrefillLayer(cudaGraphDeviceNode_t pre, cudaGraphDeviceNode_t postNode,
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ AttentionRows sparse,
        const __grid_constant__ post::NativePrefillPostArguments args, unsigned resident, unsigned postResident,
        const __grid_constant__ post_attention::PrefillProjectionTiles wo)
    {
        const unsigned rows = sparse.rows.activeRows();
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

    /** @brief One replacement sizing node for the grouped member, not an added graph edge.
     * Keep the original selectors above source-identical. Their legacy post
     * work grid is 256 wide; only this member sizes the 384-lane body.
     */
    template<bool Selected, bool FusedWo=false>
    __device__ void sizeDenseGroupedPrefillLayer(const DensePrefillGridImage &a, cudaGraphDeviceNode_t ingress,
        cudaGraphDeviceNode_t shortlist, cudaGraphDeviceNode_t sparse, cudaGraphDeviceNode_t projection,
        cudaGraphDeviceNode_t postNode)
    {
        const auto rows = static_cast<unsigned>(a.attention.rows.activeRows());
        const auto first = rows ? checkedStart(a.attention.positions, rows) : 0u;
        setAttentionWork(ingress, prefillIngressGrid(a.ingress, rows, a.ingressResident));
        if constexpr (Selected)
        {
            const auto pass = countedScorePass(a.shortlist, first, rows);
            setAttentionWork(shortlist, countedScoreBlocks(a.shortlist, first, rows, pass, a.shortlistResident));
        }
        setAttentionWork(sparse, sparsePrefillBlocks(a.attention, first, rows));
        if constexpr (!FusedWo)
            setAttentionWork(projection, post::nativePrefillProjectionBlocks(a.projection, a.projectionResident));
        setAttentionWork(postNode, groupedPostLiveBlocks(rows, a.postResident));
    }

    __global__ void selectDenseGroupedPrefillWindowLayer(cudaGraphDeviceNode_t ingress, cudaGraphDeviceNode_t sparse,
        cudaGraphDeviceNode_t projection, cudaGraphDeviceNode_t post, const __grid_constant__ DensePrefillGridImage a)
    {
        sizeDenseGroupedPrefillLayer<false>(a, ingress, {}, sparse, projection, post);
    }

    __global__ void selectDenseGroupedPrefillCSALayer(cudaGraphDeviceNode_t ingress, cudaGraphDeviceNode_t shortlist,
        cudaGraphDeviceNode_t sparse, cudaGraphDeviceNode_t projection, cudaGraphDeviceNode_t post,
        const __grid_constant__ DensePrefillGridImage a)
    {
        sizeDenseGroupedPrefillLayer<true>(a, ingress, shortlist, sparse, projection, post);
    }
    __global__ void selectDenseGroupedPrefillFusedWoHCA(cudaGraphDeviceNode_t ingress, cudaGraphDeviceNode_t sparse,
        cudaGraphDeviceNode_t post, const __grid_constant__ DensePrefillGridImage a)
    {
        sizeDenseGroupedPrefillLayer<false, true>(a, ingress, {}, sparse, {}, post);
    }

    __global__ void selectDenseGroupedPrefillFusedWoCSA(cudaGraphDeviceNode_t ingress, cudaGraphDeviceNode_t shortlist,
        cudaGraphDeviceNode_t sparse, cudaGraphDeviceNode_t post, const __grid_constant__ DensePrefillGridImage a)
    {
        sizeDenseGroupedPrefillLayer<true, true>(a, ingress, shortlist, sparse, {}, post);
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
    std::shared_ptr<const PrefillAttentionPartialProgram::Impl> projection;
    std::shared_ptr<const PackedPrefillPostAttentionProgram::Impl> post;
    void *stream = nullptr;
    std::uint64_t generation = 0;
    CountedRoutedArithmetic family;
    IndexQueryImage image;

    static constexpr bool joinedWindow(WoCut cut) noexcept
    { return cut == WoCut::JoinedWindow || cut == WoCut::JoinedTerminalWindow || cut == WoCut::JoinedExactWindow ||
        cut == WoCut::JoinedTransposedWindow; }

    /** @return Whether a single cooperative body owns ingress through Wo. */
    static constexpr bool joined(WoCut cut, bool indexed) noexcept
    {
        return joinedWindow(cut) || cut == WoCut::JoinedOriginal || cut == WoCut::JoinedHopperGeneral ||
            cut == WoCut::JoinedHopperVariable ||
            cut == WoCut::JoinedNativeHot || cut == WoCut::JoinedNativeGeneral || cut == WoCut::JoinedNativeGrouped ||
            cut == WoCut::JoinedExactDecoded || cut == WoCut::JoinedDecoded ||
            cut == WoCut::JoinedInteriorDecoded || cut == WoCut::JoinedIndexed || cut == WoCut::JoinedStriped ||
            (!indexed && cut == WoCut::FusedTransposed);
    }

    /** @brief The two retained programs must meet at one physical query slot. */
    void checkQueryEdge() const
    {
        if ((wo == WoCut::FusedTransposed || joined(wo, selected)) &&
            (!ingress || !attention || !ingress->arguments.queryFinish.data ||
            ingress->arguments.queryFinish.data != attention->attention.query))
            throw std::invalid_argument("DeepSeek-V4 sparse attention lost its original query producer");
        if (selected && (!ingress || !attention || !attention->indexed || !ingress->arguments.indexFinish.data ||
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
              CUDASharedDeferredKernelGroup{Impl::joined(wo, selected) ? 2u : 3u + static_cast<unsigned>(selected) + static_cast<unsigned>(wo == WoCut::ProjectionNode)})}))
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
    if ((Impl::joinedWindow(wo) && selected) ||
        ((wo == WoCut::JoinedIndexed || wo == WoCut::JoinedStriped) && !selected) ||
        (joinsIngress() && selected && !exact && image != IndexQueryImage::SwizzledE4M3) ||
        ((wo == WoCut::FusedTransposed || joinsIngress()) &&
            family != (exact ? CountedRoutedArithmetic::ExactQ8 : CountedRoutedArithmetic::GroupedBF16)))
        throw std::invalid_argument("DeepSeek-V4 sparse reader requires its original trunk, query and shortlist policy");
    validateIndexQueryImage(image, indexerArithmetic() == IndexerArithmetic::HopperDirectQuery);
    impl_->image = image;
}

bool DenseTPPrefillGridControl::joinsIngress() const noexcept
{ return Impl::joined(impl_->wo, impl_->selected); }

std::optional<pre_attention::Ingress> DenseTPPrefillGridControl::joinedIngress() const noexcept
{
    using Contract = pre_attention::Ingress;
    if (!joinsIngress()) return std::nullopt;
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

bool DenseTPPrefillGridControl::fusesProjection() const noexcept
{ return impl_->wo != WoCut::ProjectionNode; }

bool DenseTPPrefillGridControl::exchangesShortlist() const noexcept
{ return impl_->wo == WoCut::JoinedStriped; }

bool DenseTPPrefillGridControl::keepsTerminalRow() const noexcept { return static_cast<bool>(impl_->terminal); }

DeviceRowRange DenseTPPrefillGridControl::rowsBehindAttention() const
{ return DeviceRowRange::deviceCounted(impl_->rows.physical_rows, impl_->terminal ? impl_->terminal.state : impl_->rows.count); }

SparseQueryImage DenseTPPrefillGridControl::sparseImage() const noexcept
{
    return impl_->wo == WoCut::FusedTransposed || impl_->wo == WoCut::JoinedIndexed || impl_->wo == WoCut::JoinedStriped ||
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
    if (!p.impl_ || p.impl_->native.device() != impl_->device || p.impl_->native.generation() != generation ||
        (joinsIngress() && (impl_->wo == WoCut::JoinedHopperGeneral || impl_->wo == WoCut::JoinedNativeGeneral) !=
            (p.impl_->arguments.member == ingress::IngressMember::HopperGeneral)) ||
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
        p.impl_->fusedWo.has_value() != (fusesProjection() && !usesOriginalWo()) ||
        p.impl_->indexed.has_value() != impl_->selected || p.impl_->exchange.has_value() != exchangesShortlist() ||
        p.impl_->cooperative.has_value() != (impl_->selected && !joinsIngress()) ||
        (p.impl_->cooperative && p.impl_->cooperative->device() != impl_->device) ||
        (impl_->selected && p.impl_->indexed->arithmetic != indexerArithmetic()))
        throw std::invalid_argument("DeepSeek-V4 grid roster lost its original sparse/shortlist program");
    impl_->attach(impl_->attention, p.impl_, p.impl_->rows.rows, stream, generation);
}

void DenseTPPrefillGridControl::bind(const PrefillAttentionPartialProgram &p, void *stream, std::uint64_t generation)
{
    if (impl_->wo != WoCut::ProjectionNode || !p.impl_ || p.impl_->admission.device() != impl_->device ||
        p.impl_->admission.generation() != generation || p.impl_->args.raw.positions != impl_->positions)
        throw std::invalid_argument("DeepSeek-V4 grid roster lost its original raw publisher/projection");
    impl_->attach(impl_->projection, p.impl_, p.impl_->args.rows, stream, generation);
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
    if (const auto joined = joinedIngress())
    {
        using Contract = pre_attention::Ingress;
        if (a.prefix.attentionBlock16 != (*joined == Contract::GroupedInterior) ||
            (a.prefix.hcTrunk == post::PrefillHCTrunk::FP32) != (impl_->family == CountedRoutedArithmetic::ExactQ8))
            throw std::invalid_argument("DeepSeek-V4 joined post requires matching residual and attention sum formats");
    }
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

void DenseTPPrefillGridControl::retire(Role role) noexcept
{
    auto &p = *impl_;
    switch (role)
    {
    case Role::Ingress: p.ingress.reset(); break;
    case Role::Attention: p.attention.reset(); break;
    case Role::Projection: p.projection.reset(); break;
    case Role::Post: p.post.reset(); break;
    }
    if (!p.ingress && !p.attention && !p.projection && !p.post)
    {
        p.stream = nullptr;
        p.generation = 0;
    }
}

std::uint64_t DenseTPPrefillGridControl::captureSignature(Role role) const noexcept
{
    // Distinguish shared, window/selected and ordered role. The stage also
    // fingerprints its own immutable operand values and verifies its leases.
    // A selected and an exhaustive exact K16 region both have two handles.
    // Post must also identify which controller it shares, even without Q reads.
    // Bits [0,3) identify the role, [3,8) the projection cut and [8,11) the handle count.
    static_assert(static_cast<unsigned>(Role::Post) < 8u);
    static_assert(static_cast<unsigned>(WoCut::JoinedHopperVariable) < 32u);
    const auto signature = 0x4453503454500000ull | (static_cast<unsigned>(keepsTerminalRow()) << 12u) | (static_cast<unsigned>(impl_->selected) << 11u) |
        (impl_->group->roles << 8u) |
        (static_cast<unsigned>(impl_->wo) << 3u) | static_cast<unsigned>(role);
    // Direct Q changes both ends of this graph edge.
    return (role == Role::Attention || role == Role::Ingress) && impl_->selected
        ? mixIndexQueryImage(mixIndexerCaptureArithmetic(signature, indexerArithmetic()), queryImage()) : signature;
}

void DenseTPPrefillGridControl::record(Role role, void *stream, std::uint64_t generation) const
{
#if CUDART_VERSION >= 13000
    const auto &p = *impl_;
    const bool fused = fusesProjection();
    if (!p.ingress || !p.attention || (!fused && !p.projection) || !p.post || stream != p.stream || generation != p.generation)
        throw std::invalid_argument("DeepSeek-V4 dense prefill grid roster was not completely sealed before recording");
    p.checkQueryEdge();
    const auto native = static_cast<cudaStream_t>(stream);
    const auto roles = p.group->roles;
    cudaError_t status = cudaErrorInvalidValue;
    if (p.wo == WoCut::JoinedOriginal && role != Role::Post)
    {
        const auto &a = p.ingress->arguments;
        const auto &s = p.attention->attention;
        const auto &admission = *p.attention->countedSparse;
        const auto *index = p.selected ? &p.attention->indexed->indexer : nullptr;
        constexpr auto weights = static_cast<unsigned>(ingress::NormalizedRole::IndexWeight);
        if (role != Role::Attention || roles != 2u || a.bf16Trunk || a.fusedSparseQuery ||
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
            admission.maximumGrid(), 0u, 0u, p.post->program.admission.maximumGrid()};
        cudaGraphDeviceNode_t handles[2]{};
        void *selectArgs[]{&handles[0], &handles[1], &image};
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
    if (joinsIngress() && role != Role::Post)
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
        if (role != Role::Attention || roles != 2u || a.bf16Trunk == exact || !sameMember ||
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
            !compact || !sameIndexer || (p.attention->fusedWo && p.attention->fusedWo->arguments.resident != admission.maximumGrid()) ||
            (!linked && admission.maximumGrid() > std::uint64_t(a.mix.projections[0].columns) * a.mix.reduction / (4u * admission.threads())) ||
            hasGroupedRoutedPost(p.post->program.routedPost) == exact)
            throw std::invalid_argument("DeepSeek-V4 joined attention lost its original live operands");
        cudaGraphDeviceNode_t handles[2]{};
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
            void *selectArgs[]{&handles[0], &handles[1], &args, &rows, &postArgs, &preBlocks, &postBlocks, &wo};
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
            void *selectArgs[]{&handles[0], &handles[1], exact ? static_cast<void *>(&postArgs) : static_cast<void *>(&extent),
                &positions, &preBlocks, &postBlocks, &terminal};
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
    if (role == Role::Ingress)
    {
        auto args = p.ingress->arguments;
        unsigned resident = p.ingress->residentGrid();
        DensePrefillGridImage image{args, p.attention->rows, p.attention->indexed.value_or(CompetitiveShortlist{}),
            fused ? post::NativePrefillProjectionArguments{.rows=p.attention->rows.rows} : p.projection->args,
            p.post->program.args, resident, p.selected ? p.attention->cooperative->availableProcessors() : 0u,
            fused ? 0u : p.projection->residentGrid(), p.post->program.admission.maximumGrid()};
        cudaGraphDeviceNode_t handles[5]{};
        void *controlArgs[]{&handles[0], &handles[1], &handles[2], &handles[3], &handles[4], &image};
        controlArgs[roles] = &image;
        auto *selector = fused
            ? (p.selected ? reinterpret_cast<void *>(selectDensePrefillFusedWoCSA) : reinterpret_cast<void *>(selectDensePrefillFusedWoHCA))
            : (p.selected ? reinterpret_cast<void *>(selectDensePrefillCSALayer) : reinterpret_cast<void *>(selectDensePrefillWindowLayer));
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
        if (p.post->program.routedPost == CountedRoutedPost::HopperGroupedBF16)
            selector = fused
                ? (p.selected ? reinterpret_cast<void *>(selectDenseGroupedPrefillFusedWoCSA) : reinterpret_cast<void *>(selectDenseGroupedPrefillFusedWoHCA))
                : (p.selected ? reinterpret_cast<void *>(selectDenseGroupedPrefillCSALayer) : reinterpret_cast<void *>(selectDenseGroupedPrefillWindowLayer));
#endif
        const cudaKernelNodeParams control{.func = selector,
            .gridDim = dim3(1), .blockDim = dim3(1), .kernelParams = controlArgs};
        status = p.ingress->withWork([&](const CUDACapturedKernelWork &work) {
            return appendCUDASharedDeferredKernelChain(native, p.group, 0, &control, roles + 1, {&work, 1});
        });
    }
    else if (role == Role::Attention)
    {
        auto args = p.attention->attention;
        auto decoded = p.attention->predecoded;
        auto fusedOperands = p.attention->fusedWo;
        void *workArgs[]{fusedOperands ? static_cast<void *>(&fusedOperands->arguments) :
            decoded ? static_cast<void *>(&*decoded) : static_cast<void *>(&args),
            fusedOperands ? static_cast<void *>(&fusedOperands->maps) : nullptr};
        const auto &sparseAdmission = *p.attention->countedSparse;
        const CUDACapturedKernelWork sparse{{.func = const_cast<void *>(sparseAdmission.function()),
            .gridDim = dim3(1), .blockDim = dim3(sparseAdmission.threads()),
            .sharedMemBytes = static_cast<unsigned>(sparseAdmission.dynamicSharedBytes()), .kernelParams = workArgs},
            (fusedOperands || decoded) ? CUDACapturedKernelGrid::Cooperative : CUDACapturedKernelGrid::Ordinary};
        if (p.selected)
        {
            auto shortlist = *p.attention->indexed;
            unsigned resident = p.attention->cooperative->availableProcessors();
            void *arguments[]{&shortlist, &resident};
            if (shortlist.arithmetic != IndexerArithmetic::Exact) arguments[0] = &shortlist.indexer;
            const std::array chain{denseCooperativeWork(*p.attention->cooperative, arguments), sparse};
            status = appendCUDASharedDeferredKernelChain(native, p.group, 1, nullptr, 0, chain);
        }
        else status = appendCUDASharedDeferredKernelChain(native, p.group, 1, nullptr, 0, {&sparse, 1});
    }
    else
    {
        if (role == Role::Projection && !fused)
            status = p.projection->withWork([&](const CUDACapturedKernelWork &work) {
                return appendCUDASharedDeferredKernelChain(native, p.group, roles - 2, nullptr, 0, {&work, 1});
            });
        else if (role == Role::Post)
            status = p.post->program.withWorkArguments([&](void **arguments) {
                const auto work = denseCooperativeWork(p.post->program.admission, arguments);
                return appendCUDASharedDeferredKernelChain(native, p.group, roles - 1, nullptr, 0, {&work, 1});
            });
    }
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 dense prefill grid roster recording: ") + cudaGetErrorString(status));
#else
    (void)role; (void)stream; (void)generation;
    throw std::runtime_error("DeepSeek-V4 dense prefill grid roster requires CUDA 13 device-updated work nodes");
#endif
}
}
