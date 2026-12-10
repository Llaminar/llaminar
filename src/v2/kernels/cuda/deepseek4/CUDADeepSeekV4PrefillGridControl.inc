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
    template<bool Selected>
    __device__ void sizeDensePrefillLayer(const DensePrefillGridImage &a, cudaGraphDeviceNode_t ingress,
        cudaGraphDeviceNode_t shortlist, cudaGraphDeviceNode_t sparse, cudaGraphDeviceNode_t projection,
        cudaGraphDeviceNode_t postNode)
    {
        const auto rows = static_cast<unsigned>(a.attention.rows.activeRows());
        const auto first = rows ? checkedStart(a.attention.positions, rows) : 0u;
        setAttentionWork(ingress, prefillIngressGrid(a.ingress, rows, a.ingressResident));
        if constexpr (Selected)
            setAttentionWork(shortlist, countedShortlistBlocks(a.shortlist, rows, a.shortlistResident));
        setAttentionWork(sparse, sparsePrefillBlocks(a.attention, first, rows));
        setAttentionWork(projection, post::nativePrefillProjectionBlocks(a.projection, a.projectionResident));
        setAttentionWork(postNode, post::nativePrefillPostBlocks(a.postArgs, rows, a.postResident));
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
    bool selected;
    std::shared_ptr<const CUDASharedDeferredKernelGroup> group;
    std::shared_ptr<const PrefillIngressProgram::Impl> ingress;
    std::shared_ptr<const NativeAttentionProgram::Impl> attention;
    std::shared_ptr<const PrefillAttentionPartialProgram::Impl> projection;
    std::shared_ptr<const PackedPrefillPostAttentionProgram::Impl> post;
    void *stream = nullptr;
    std::uint64_t generation = 0;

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
    const std::int32_t *positions, bool selected)
    : impl_(std::make_unique<Impl>(Impl{.device = device, .rows = rows.captureIdentity(), .positions = positions,
          .selected = selected, .group = std::make_shared<const CUDASharedDeferredKernelGroup>(
              CUDASharedDeferredKernelGroup{4u + static_cast<unsigned>(selected)})}))
{
    if (!device.is_cuda() || !rows.countOwner() || !positions)
        throw std::invalid_argument("DeepSeek-V4 dense prefill grid roster requires its original CUDA chunk publication");
}
DenseTPPrefillGridControl::~DenseTPPrefillGridControl() = default;

void DenseTPPrefillGridControl::bind(const PrefillIngressProgram &p, void *stream, std::uint64_t generation)
{
    if (!p.impl_ || p.impl_->native.device() != impl_->device || p.impl_->native.generation() != generation ||
        p.impl_->arguments.queryFinish.positions != impl_->positions)
        throw std::invalid_argument("DeepSeek-V4 grid roster lost its original prefill ingress");
    impl_->attach(impl_->ingress, p.impl_, p.impl_->arguments.rows, stream, generation);
}

void DenseTPPrefillGridControl::bind(const NativeAttentionProgram &p, void *stream, std::uint64_t generation)
{
    if (!p.impl_ || p.impl_->phase != NativeAttentionPhase::CountedTensorParallelPrefill ||
        p.impl_->rows.positions != impl_->positions || p.impl_->generation != generation ||
        !p.impl_->countedSparse || p.impl_->countedSparse->device() != impl_->device ||
        p.impl_->indexed.has_value() != impl_->selected || p.impl_->cooperative.has_value() != impl_->selected ||
        (impl_->selected && p.impl_->cooperative->device() != impl_->device))
        throw std::invalid_argument("DeepSeek-V4 grid roster lost its original sparse/shortlist program");
    impl_->attach(impl_->attention, p.impl_, p.impl_->rows.rows, stream, generation);
}

void DenseTPPrefillGridControl::bind(const PrefillAttentionPartialProgram &p, void *stream, std::uint64_t generation)
{
    if (!p.impl_ || p.impl_->admission.device() != impl_->device || p.impl_->admission.generation() != generation ||
        p.impl_->args.raw.positions != impl_->positions)
        throw std::invalid_argument("DeepSeek-V4 grid roster lost its original raw publisher/projection");
    impl_->attach(impl_->projection, p.impl_, p.impl_->args.rows, stream, generation);
}

void DenseTPPrefillGridControl::bind(const PackedPrefillPostAttentionProgram &p, void *stream, std::uint64_t generation)
{
    if (!p.impl_ || p.impl_->program.admission.device() != impl_->device ||
        p.impl_->program.admission.generation() != generation || p.impl_->program.selectorThreads != 1u ||
        p.impl_->program.args.compute.prefix.producer != post::AttentionHCProducer::Reduced ||
        p.impl_->program.args.compute.ownership.ownership != ::llaminar2::cuda::moe::ResidentWholeExpertOwnership::LocalIntermediateShard)
        throw std::invalid_argument("DeepSeek-V4 grid roster requires device-only post-attention following the original sum");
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
    return 0x4453503454500000ull | (impl_->group->roles << 8u) | static_cast<unsigned>(role);
}

void DenseTPPrefillGridControl::record(Role role, void *stream, std::uint64_t generation) const
{
#if CUDART_VERSION >= 13000
    const auto &p = *impl_;
    if (!p.ingress || !p.attention || !p.projection || !p.post || stream != p.stream || generation != p.generation)
        throw std::invalid_argument("DeepSeek-V4 dense prefill grid roster was not completely sealed before recording");
    const auto native = static_cast<cudaStream_t>(stream);
    const auto roles = p.group->roles;
    cudaError_t status = cudaErrorInvalidValue;
    if (role == Role::Ingress)
    {
        auto args = p.ingress->arguments;
        unsigned resident = p.ingress->residentGrid();
        DensePrefillGridImage image{args, p.attention->rows, p.attention->indexed.value_or(CompetitiveShortlist{}),
            p.projection->args, p.post->program.args, resident,
            p.selected ? p.attention->cooperative->availableProcessors() : 0u,
            p.projection->residentGrid(), p.post->program.admission.maximumGrid()};
        cudaGraphDeviceNode_t handles[5]{};
        void *controlArgs[]{&handles[0], &handles[1], &handles[2], &handles[3], &handles[4], &image};
        controlArgs[roles] = &image;
        const cudaKernelNodeParams control{.func = p.selected ? reinterpret_cast<void *>(selectDensePrefillCSALayer)
                                                             : reinterpret_cast<void *>(selectDensePrefillWindowLayer),
            .gridDim = dim3(1), .blockDim = dim3(1), .kernelParams = controlArgs};
        status = p.ingress->withWork([&](const CUDACapturedKernelWork &work) {
            return appendCUDASharedDeferredKernelChain(native, p.group, 0, &control, roles + 1, {&work, 1});
        });
    }
    else if (role == Role::Attention)
    {
        auto args = p.attention->attention;
        auto decoded = p.attention->predecoded;
        void *workArgs[]{decoded ? static_cast<void *>(&*decoded) : static_cast<void *>(&args)};
        const auto &sparseAdmission = *p.attention->countedSparse;
        const CUDACapturedKernelWork sparse{{.func = const_cast<void *>(sparseAdmission.function()),
            .gridDim = dim3(1), .blockDim = dim3(sparseAdmission.threads()),
            .sharedMemBytes = static_cast<unsigned>(sparseAdmission.dynamicSharedBytes()), .kernelParams = workArgs},
            decoded ? CUDACapturedKernelGrid::Cooperative : CUDACapturedKernelGrid::Ordinary};
        if (p.selected)
        {
            auto shortlist = *p.attention->indexed;
            unsigned resident = p.attention->cooperative->availableProcessors();
            void *arguments[]{&shortlist, &resident};
            const std::array chain{denseCooperativeWork(*p.attention->cooperative, arguments), sparse};
            status = appendCUDASharedDeferredKernelChain(native, p.group, 1, nullptr, 0, chain);
        }
        else status = appendCUDASharedDeferredKernelChain(native, p.group, 1, nullptr, 0, {&sparse, 1});
    }
    else
    {
        const auto record = [&](const auto &program, std::size_t index) {
            auto args = program.args;
            unsigned resident = program.admission.maximumGrid();
            void *arguments[]{&args, &resident};
            const auto work = denseCooperativeWork(program.admission, arguments);
            return appendCUDASharedDeferredKernelChain(native, p.group, index, nullptr, 0, {&work, 1});
        };
        if (role == Role::Projection)
            status = p.projection->withWork([&](const CUDACapturedKernelWork &work) {
                return appendCUDASharedDeferredKernelChain(native, p.group, roles - 2, nullptr, 0, {&work, 1});
            });
        else if (role == Role::Post) status = record(p.post->program, roles - 1);
    }
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 dense prefill grid roster recording: ") + cudaGetErrorString(status));
#else
    (void)role; (void)stream; (void)generation;
    throw std::runtime_error("DeepSeek-V4 dense prefill grid roster requires CUDA 13 device-updated work nodes");
#endif
}
}
