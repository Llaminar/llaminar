/**
 * @file CUDADeepSeekV4PrefillPostAttentionProgram.inc
 * @brief Device resource admission and capture recording for a resident packed post-attention phase.
 *
 * Included by the native DeepSeek-V4 compilation unit. This backend boundary
 * authenticates physical views; it cannot grant an independent CPU service
 * edge. The whole-layer graph planner must prove that separately before it
 * may select the colocated launch role.
 */
#include "CUDADeepSeekV4PrefillPostAttentionProgram.cuh"
#include "CUDADeepSeekV4PrefillPostAttention.h"
#include "CUDADeepSeekV4PrefillOutputSplit.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/moe/DeviceMoERuntimeABI.h"
#include <cmath>
#include <limits>

namespace llaminar2::deepseek4::cuda::post_attention
{
    SealedNativePrefillPost sealNativePrefillPost(DeviceId device, NativePrefillPostArguments args,
        NativePrefillPostRole role, std::uint64_t generation, NativeCoResidencyReservation reserve,
        bool exact, std::span<std::uint16_t> rounded, const std::optional<GroupedBF16PostBinding> &grouped,
        CountedRoutedArithmetic arithmetic, std::optional<shared_fp8::Wave> fp8)
    {
#if CUDART_VERSION >= 13000
        if (role != NativePrefillPostRole::DeviceOnly && role != NativePrefillPostRole::ColocatedCPU)
            throw std::invalid_argument("DeepSeek-V4 prefill post-attention has an unknown service role");
        const bool hosted = role == NativePrefillPostRole::ColocatedCPU;
        const auto capacity = args.rows.physicalRows();
        const auto owner = args.rows.captureIdentity();
        const auto &a = args.compute;
        const auto &prefix = a.prefix;
        const auto &routes = prefix.routes;
        const auto width = prefix.ffnRead.hidden;
        const bool sharded = expert::residentShard(a.ownership.ownership);
        const bool mapped = a.ownership.ownership == expert::ResidentWholeExpertOwnership::MappedIntermediateShard;
        const auto matchesExtent = [&](const RowExtent &e) { return e.rows == capacity && e.liveRows == owner.count; };
        if (!device.is_cuda() || capacity <= 0 || (exact ? owner.count != nullptr : owner.count == nullptr) || owner.first_physical_row != 0 ||
            owner.repeats_per_row != 1 || owner.count_capacity != capacity || !matchesExtent(prefix.attention.trunk.extent) ||
            !matchesExtent(prefix.ffnRead.extent) || prefix.ffnRead.trunk != prefix.attention.trunk.output ||
            prefix.ffnRead.trunk != prefix.ffnMix.input || prefix.ffnMix.count != 1u ||
            prefix.ffnMix.projections[0].output != prefix.ffnRead.mixes ||
            !prefix.ffnRead.output || !prefix.ffnRead.post || !prefix.ffnRead.comb ||
            !prefix.routerGate || !routes.logits || !routes.ids || !routes.weights ||
            (!routes.selection.hashTable && !routes.selection.bias) ||
            ((routes.selection.hashTable || routes.selection.imageBias) && !routes.selection.tokens) ||
            routes.selection.experts <= 0 || routes.selection.experts > 1024 ||
            routes.selection.topK <= 0 || routes.selection.topK > 16 || routes.selection.topK > routes.selection.experts ||
            capacity > std::numeric_limits<int>::max() / routes.selection.experts || width <= 0 || width % 32 ||
            a.ownership.ids != routes.ids || a.ownership.weights != routes.weights || a.ownership.experts != routes.selection.experts ||
            a.ownership.topK != routes.selection.topK || a.scatter.topK != routes.selection.topK ||
            (a.ownership.demand != MoEGroupedPlanDemand::None && a.ownership.demand != MoEGroupedPlanDemand::OrdinaryPrefill) ||
            a.commit.topK != a.scatter.topK || a.commit.trunk.hidden != width || a.scatter.width != width ||
            a.scatter.originalToGrouped != a.ownership.originalToGrouped ||
            !a.scatter.compactOutput || a.scatter.canonical != a.commit.canonicalRoutes ||
            ((hosted || mapped) != (a.scatter.canonical != nullptr)) ||
            (mapped ? (a.commit.routed || a.commit.combined || requiresGroupedRoutedPrefillWorkspace(arithmetic))
                    : (!a.commit.routed || !a.commit.combined)) ||
            (sharded ? (hosted || !a.commit.shared || a.commit.trunk.output || a.commit.trunk.block ||
                            a.commit.trunk.trunk || a.commit.trunk.post || a.commit.trunk.comb ||
                            a.ownership.demand != MoEGroupedPlanDemand::None)
                     : (!matchesExtent(a.commit.trunk.extent) || a.commit.trunk.trunk != prefix.attention.trunk.output ||
                            a.commit.combined != a.commit.trunk.block || a.commit.trunk.post != prefix.ffnRead.post ||
                            a.commit.trunk.comb != prefix.ffnRead.comb || !a.commit.trunk.output)))
            throw std::invalid_argument("DeepSeek-V4 prefill post-attention operands do not preserve the original layer cut");
        const auto checkExpert = [&](const NativeGroupedPostExperts &e, int slots, int experts) {
            return e.groups.counts && e.groups.offsets && e.groups.directory == e.live.tiles && e.live.tiles && e.live.extent &&
                e.live.capacity && e.groups.experts == experts && e.groups.slots == slots &&
                e.gateUp.hiddenCodes == a.hiddenCodes && e.gateUp.hiddenScales == a.hiddenScales &&
                e.gateUp.sourceRows.capacity() == capacity && e.gateUp.gate && e.gateUp.up && e.down.down && e.down.output &&
                e.gateUp.swigluCodes && e.gateUp.swigluScales && e.down.swigluCodes == e.gateUp.swigluCodes &&
                e.down.swigluScales == e.gateUp.swigluScales && e.gateUp.reduction == width && e.down.columns == width &&
                e.gateUp.columns > 0 && e.gateUp.columns % 32 == 0 && e.down.reduction == e.gateUp.columns &&
                e.gateUp.parts > 0 && e.down.parts > 0;
        };
        const auto slots = capacity * routes.selection.topK;
        const bool floating = deviceMoEWeightFormatIsFloating(a.ownership.format);
        if (floating)
        {
            const auto &f = a.routed.floating;
            if (f.format != a.ownership.format || f.experts != a.ownership.experts || f.topK != a.ownership.topK ||
                f.width != width || f.intermediate <= 0 || !f.swiglu || f.swiglu == f.output ||
                f.output != a.scatter.compactOutput || f.hidden != prefix.ffnRead.output ||
                f.counts != a.ownership.counts || f.offsets != a.ownership.offsets || f.slots != a.ownership.slots ||
                f.ids != a.ownership.ids || f.weights != (mapped ? nullptr : a.ownership.groupedWeights) ||
                !f.gate || !f.up || !f.down || f.gate != a.ownership.gate || f.up != a.ownership.up || f.down != a.ownership.down)
                throw std::invalid_argument("DeepSeek-V4 prefill lost the original floating expert and slot geometry");
        }
        else
        {
            const auto &g = a.routed.packed;
            if (a.ownership.format != DeviceMoEWeightFormat::NativeQuantised || !a.hiddenCodes || !a.hiddenScales ||
                !checkExpert(g, slots, routes.selection.experts) || g.down.weights != (mapped ? nullptr : a.ownership.groupedWeights) ||
                g.down.output != a.scatter.compactOutput || g.gateUp.gate != a.ownership.gate ||
                g.gateUp.up != a.ownership.up || g.down.down != a.ownership.down)
                throw std::invalid_argument("DeepSeek-V4 prefill lost the original packed expert and slot geometry");
        }
        if (a.commit.shared && !exact && !fp8 && (a.shared.gateUp.count != 2u || a.shared.down.count != 1u ||
            a.shared.gateUp.input != prefix.ffnRead.output || a.commit.shared != a.shared.down.projections[0].output))
            throw std::invalid_argument("DeepSeek-V4 prefill lost the original dense shared expert");
        const auto &out = args.ticket.outbound;
        const auto &in = args.ticket.inbound;
        if (hosted ? (!out.valid() || !in.valid() || out.routes.live_rows != owner.count ||
                out.routes.capacity != capacity || out.routes.top_k != a.scatter.topK || out.hidden.width != width ||
                out.hidden.source != prefix.ffnRead.output || out.routes.experts != routes.ids || out.routes.weights != routes.weights ||
                in.route_capacity != static_cast<std::size_t>(slots) || in.d_model != width || in.output_fixed_point_int32_bits ||
                (!in.metadataOnly() && in.canonical_route_contributions_fp32 != a.scatter.canonical) ||
                a.ownership.ownership != expert::ResidentWholeExpertOwnership::AcquiredRuntimeOwnerWithHostedMembers)
                   : (out.publication.valid() || in.control))
            throw std::invalid_argument("DeepSeek-V4 prefill post-attention cannot borrow a foreign hosted ticket");
        // Only a sealed complete original dense domain may bind the narrow
        // physical image. Routed expert codebooks still use their original tables.
        using Domain = tiles::ResidentBK64TileDomain;
        const bool reduced = prefix.producer == AttentionHCProducer::Reduced;
        if ((sharded && !reduced) || (reduced && (hosted || (!sharded &&
                a.ownership.ownership != expert::ResidentWholeExpertOwnership::FullyReplicated))))
            throw std::invalid_argument("DeepSeek-V4 reduced prefill HC requires its original replica or local F cut without hosted tickets");
        const auto onlyQ8 = (reduced || wave::waveUsesOnlyQ8PackedTiles(prefix.attention.projection.output)) &&
            wave::waveUsesOnlyQ8PackedTiles(prefix.ffnMix) &&
            (!a.commit.shared || (wave::waveUsesOnlyQ8PackedTiles(a.shared.gateUp) &&
                                  wave::waveUsesOnlyQ8PackedTiles(a.shared.down)));
        const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
        const DeepSeekV4PrefillFacts facts{.cuda = true,
            .sm_major = hardware.sm_major, .sm_minor = hardware.sm_minor,
            .boundary = sharded ? PostAttentionBoundary::LocalIntermediateShard
                : hosted ? PostAttentionBoundary::ColocatedCPU : PostAttentionBoundary::DeviceOnly,
            .row_authority = exact || a.dsparkTape.bank ? DeepSeekV4PrefillRowAuthority::ExactVerifier
                : DeepSeekV4PrefillRowAuthority::CountedMainPrefill,
            .routed_arithmetic = arithmetic};
        args.compute.prefix.arithmetic = deepSeekV4CountedPostArithmetic(facts);
        const auto routedPost = deepSeekV4CountedRoutedPost(facts);
        const bool a16 = routedPost == CountedRoutedPost::HopperGroupedBF16;
        if (hasGroupedRoutedPost(routedPost))
        {
            if (!grouped || floating || !reduced || hosted || !onlyQ8 || width != 4096 ||
                a.ownership.experts != 256 || a.ownership.topK != 6 || a.routed.packed.gateUp.columns != 1024 ||
                grouped->activation.size_bytes() != countedPrefillRoutedBytes(capacity, 6, 4096) ||
                grouped->middle.size_bytes() != countedPrefillRoutedBytes(capacity, 6, 1024) ||
                !grouped->activation.data() || !grouped->middle.data() ||
                grouped->activation.data() == grouped->middle.data() ||
                reinterpret_cast<std::uintptr_t>(grouped->activation.data()) % kPrefillPostRoundedAlignment ||
                reinterpret_cast<std::uintptr_t>(grouped->middle.data()) % kPrefillPostRoundedAlignment ||
                !a.commit.shared || !fp8 ||
                a.prefix.ffnMix.count != 1 || a.prefix.ffnMix.projections[0].kind != wave::ResidentProjectionEncoding::F32)
                throw std::invalid_argument("DeepSeek-V4 Hopper grouped BF16 post requires the admitted H4096/F1024/top6 packed TP shard and exact workspace");
        }
        else if (grouped || fp8 || requiresGroupedRoutedPrefillWorkspace(arithmetic))
            throw std::invalid_argument("DeepSeek-V4 grouped BF16 and shared FP8 require one admitted Hopper TP post");
        if (prefix.arithmetic == kCountedPostInlineArithmetic)
        {
            const auto need = countedPrefillPostRoundedBytes(capacity, width);
            if (!rounded.data() || rounded.size_bytes() != need ||
                reinterpret_cast<std::uintptr_t>(rounded.data()) % kPrefillPostRoundedAlignment)
                throw std::invalid_argument("DeepSeek-V4 counted Hopper TP post requires its exact rounded BF16 plane");
        }
        else if (rounded.data() || !rounded.empty())
            throw std::invalid_argument("DeepSeek-V4 original post cannot borrow a rounded BF16 plane");
        const auto entry = [&]<bool FloatingRoutes>() -> const void * {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
            if (a16) return groupedBF16SharedFP8PostEntry(prefix.hcTrunk);
#endif
            if constexpr (kDeepSeekV4HopperSplitCompiled)
                if (prefix.arithmetic == kCountedPostInlineArithmetic)
                {
                    if constexpr (!FloatingRoutes)
                        if (resolveSharedPostEntry(a.shared, a.commit.shared != nullptr, hardware.sm_major, hardware.sm_minor) == SharedPostEntry::Paired)
                            return onlyQ8 ? reinterpret_cast<const void *>(nativePrefillPairedSharedPostAttentionKernel<Domain::Q8Only>)
                                          : reinterpret_cast<const void *>(nativePrefillPairedSharedPostAttentionKernel<Domain::AllCodebooks>);
                    return onlyQ8 ? reinterpret_cast<const void *>(nativePrefillInlinePostAttentionKernel<Domain::Q8Only, FloatingRoutes>)
                                  : reinterpret_cast<const void *>(nativePrefillInlinePostAttentionKernel<Domain::AllCodebooks, FloatingRoutes>);
                }
            if (a.dsparkTape.bank)
                return onlyQ8 ? reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::Q8Only,
                                         FloatingRoutes, AttentionHCProducer::LocalProjection, true>)
                              : reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::AllCodebooks,
                                         FloatingRoutes, AttentionHCProducer::LocalProjection, true>);
            if (reduced)
                return onlyQ8 ? reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::Q8Only,
                                         FloatingRoutes, AttentionHCProducer::Reduced>)
                              : reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::AllCodebooks,
                                         FloatingRoutes, AttentionHCProducer::Reduced>);
            return onlyQ8
                ? (hosted ? reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<true, Domain::Q8Only, FloatingRoutes>)
                          : reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::Q8Only, FloatingRoutes>))
                : (hosted ? reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<true, Domain::AllCodebooks, FloatingRoutes>)
                          : reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::AllCodebooks, FloatingRoutes>));
        };
        // One exact entry serves both owners: without a trunk output its commit
        // publishes only the local partial, which the enclosing graph sums.
        if (exact && (hosted || floating || (sharded && (!reduced || a.dsparkTape.bank)) ||
            (!sharded && a.ownership.ownership != expert::ResidentWholeExpertOwnership::FullyReplicated) ||
            a.ownership.demand != MoEGroupedPlanDemand::None || a.commit.shared != a.verifierShared.output))
            throw std::invalid_argument("DeepSeek-V4 exact post requires its complete local native expert owner");
        const auto *kernel = exact && a.dsparkTape.bank ? (reduced
            ? reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::AllCodebooks, false, AttentionHCProducer::Reduced, true, true>)
            : reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::AllCodebooks, false, AttentionHCProducer::LocalProjection, true, true>))
            : exact ? (reduced
            ? reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::AllCodebooks, false, AttentionHCProducer::Reduced, false, true>)
            : reinterpret_cast<const void *>(nativePrefillPostAttentionKernel<false, Domain::AllCodebooks, false, AttentionHCProducer::LocalProjection, false, true>))
            : floating ? entry.template operator()<true>() : entry.template operator()<false>();
        if (fp8)
        {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
            if (exact || hosted || floating || a.dsparkTape.bank || !a.commit.shared || fp8->output != a.commit.shared || fp8->input != prefix.ffnRead.output ||
                hardware.sm_major != 9 || hardware.sm_minor != 0 || !rounded.data() || fp8->capacity != capacity)
                throw std::invalid_argument("DeepSeek-V4 shared FP8 requires counted local Hopper prefill");
#else
            throw std::invalid_argument("DeepSeek-V4 shared FP8 Hopper entry was not built");
#endif
        }
        const auto *selector = hosted ? reinterpret_cast<const void *>(selectNativePrefillPostAttention<true>)
                                      : reinterpret_cast<const void *>(selectNativePrefillPostAttention<false>);
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
        if (a16) selector = groupedBF16PostSelectorEntry();
#endif
        const bool packedPrefill=!floating&&!exact;
        unsigned dynamicShared=0u;
        if (a16)
            dynamicShared = kGroupedBF16PostDynamicBytes;
        else if(packedPrefill)
        {
            using Geometry=expert::ResidentRoutedImmaGeometry;
            const auto &native=::llaminar2::cudaHardwareMetadata().at(device.ordinal);
            cudaFuncAttributes loaded{};
            const auto status=cudaFuncGetAttributes(&loaded,kernel);
            if(status!=cudaSuccess)
                throw std::runtime_error(std::string("DeepSeek-V4 routed entry attributes: ")+cudaGetErrorString(status));
            // A JIT image can have a different compute target than the actual
            // SM. Directory interpretation and per-team offsets must agree
            // with the exact loaded entry before capture seals its resources.
            const auto geometry=Geometry::forSm(native.sm_major,native.sm_minor);
            if(geometry!=Geometry::forSm(loaded.ptxVersion/10,loaded.ptxVersion%10))
                throw std::invalid_argument("DeepSeek-V4 routed entry was compiled for incompatible team geometry");
            dynamicShared=geometry.sharedBytes();
        }
        return {NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(device, kernel,
            a16 ? kGroupedBF16PostThreads : cuda_detail::kThreads, dynamicShared, generation, NativeResidentLaunchPolicy::Cooperative, reserve,
            packedPrefill?NativeCooperativeOccupancy::OneBlockPerProcessor:NativeCooperativeOccupancy::AnyResident),
            args, exact ? nullptr : selector, hosted ? 32u : 1u, routedPost, rounded.data(),
            grouped ? [&] {
                // carve the FP8 planes out of the admitted routed banks and bind their TMA descriptors.
                GroupedBF16PostViews v{grouped->activation.data(), grouped->middle.data()};
                v.attentionSum = grouped->attentionSum;
                v.ffnSum = grouped->ffnSum;
                if (v.ffnSum.active() && prefix.hcTrunk != PrefillHCTrunk::BF16)
                    throw std::invalid_argument("DeepSeek-V4 inline FFN sum requires the packed interior result");
                const std::size_t slots = grouped->activation.size() / 4096u;
                if (!slots || grouped->activation.size() % 4096u || grouped->middle.size() != slots * 1024u ||
                    reinterpret_cast<std::uintptr_t>(v.activation) % 16u || reinterpret_cast<std::uintptr_t>(v.middle) % 16u)
                    throw std::invalid_argument("DeepSeek-V4 grouped E4M3 routed bank geometry");
                v.grouped8 = reinterpret_cast<std::uint8_t *>(v.activation) + slots * 4096u;
                v.scaleUp = reinterpret_cast<float *>(v.grouped8) - slots;
                void *entry = nullptr; cudaDriverEntryPointQueryResult found{};
                if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found) != cudaSuccess ||
                    !entry || found != cudaDriverEntryPointSuccess)
                    throw std::runtime_error("DeepSeek-V4 grouped E4M3 routed requires the TMA encoder");
                const auto encode = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(entry);
                const auto bind = [&](CUtensorMap &target, const void *base, cuuint64_t k, cuuint64_t stride) {
                    const cuuint64_t dims[]{k, slots}, strides[]{stride};
                    const cuuint32_t box[]{128, 64}, elements[]{1, 1}; // K128 stages
                    if (encode(&target, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void *>(base), dims, strides, box, elements,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
                        throw std::invalid_argument("DeepSeek-V4 grouped E4M3 routed TMA descriptor rejected");
                };
                bind(v.mapUp, v.grouped8, 4096u, 4096u);
                bind(v.mapDown, v.middle, 1024u, 2048u);
                return v;
            }() : GroupedBF16PostViews{}, std::move(fp8)};
#else
        (void)device; (void)args; (void)role; (void)generation; (void)reserve; (void)exact; (void)rounded; (void)grouped; (void)arithmetic; (void)fp8;
        throw std::runtime_error("DeepSeek-V4 counted prefill post-attention requires CUDA 13 graph work nodes");
#endif
    }

    /** @brief Import a counted control/work pair using immutable admission and the exact capture stream. */
    void recordCountedPrefill(const SealedNativePrefillPost &program, void *stream, std::uint64_t generation)
    {
#if CUDART_VERSION >= 13000
        const auto native = static_cast<cudaStream_t>(stream);
        if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread || generation != program.admission.generation())
            throw std::invalid_argument("DeepSeek-V4 native prefill post-attention requires its exact stream and generation");
        auto args = program.args;
        auto resident = program.admission.maximumGrid();
        cudaGraphDeviceNode_t handle{};
        void *selectorArgs[]{&handle, &args, &resident};
        cudaKernelNodeParams control{}, work{};
        control.func = const_cast<void *>(program.selector);
        control.gridDim = dim3(1u);
        control.blockDim = dim3(program.selectorThreads);
        control.kernelParams = selectorArgs;
        work.func = const_cast<void *>(program.admission.function());
        work.gridDim = dim3(1u);
        work.blockDim = dim3(program.admission.threads());
        work.sharedMemBytes = static_cast<unsigned>(program.admission.dynamicSharedBytes());
        const auto status = program.withWorkArguments([&](void **arguments) {
            work.kernelParams = arguments;
            return appendCUDADeferredKernelLaunch(native, control, 3u, work, CUDACapturedKernelGrid::Cooperative);
        });
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("DeepSeek-V4 native prefill post-attention recording: ") + cudaGetErrorString(status));
#else
        (void)program; (void)stream; (void)generation;
        throw std::runtime_error("DeepSeek-V4 counted prefill post-attention requires CUDA 13 graph work nodes");
#endif
    }

    void recordNativePrefillPost(const SealedNativePrefillPost &program, void *stream, std::uint64_t generation)
    {
        if (program.selector) return recordCountedPrefill(program, stream, generation);
        if (program.fp8) throw std::logic_error("DeepSeek-V4 shared FP8 requires counted graph work");
        auto args = program.args;
        auto resident = program.admission.maximumGrid();
        void *parameters[]{&args, &resident};
        // Only a verifier binds a floating shared triplet, so its case is inert for every other direct launch.
        NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(program.admission, parameters,
            nativePrefillPostBlocks<false, true>(args, args.rows.physicalRows(), resident), stream, generation);
    }

    /** @brief This work definition borrows only the row owner, local projections and scratch. */
    struct NativePrefillProjectionArguments
    {
        DeviceRowRange rows;
        PrefillProjectionTiles projection;
        RawStoreArgs raw;
    };

    /** @return Resident work from the live rows, with zero compute CTAs for an empty publication. */
    __device__ inline unsigned nativePrefillProjectionBlocks(const NativePrefillProjectionArguments &a, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        const auto raw = a.raw.ring ? min(rows, static_cast<unsigned>(a.raw.window)) : 0u;
        const auto useful = max(raw, prefillProjectionWork(a.projection, rows));
        return useful < resident ? useful : resident;
    }

#if CUDART_VERSION >= 13000
    /** @brief Control work updates the resident grid only; it has no data to communicate when empty. */
    static __global__ void selectNativePrefillProjection(cudaGraphDeviceNode_t handle,
        const __grid_constant__ NativePrefillProjectionArguments a, unsigned resident)
    {
        const auto blocks = nativePrefillProjectionBlocks(a, resident);
        if (blocks && cudaGraphKernelNodeSetGridDim(handle, dim3(blocks)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, blocks != 0u) != cudaSuccess) __trap();
    }

    /** @brief Run the same projection arithmetic as local prefill and retire it at the explicit collective edge. */
    template<tiles::ResidentBK64TileDomain Domain>
    static __global__ __launch_bounds__(cuda_detail::kThreads) void nativePrefillProjectionKernel(
        const __grid_constant__ NativePrefillProjectionArguments a, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!rows || gridDim.x != nativePrefillProjectionBlocks(a, resident)) __trap();
        union Scratch { PrefillOutputScratch projection; cuda_detail::RawRingPackScratch raw; };
        __shared__ Scratch scratch;
        const auto grid = cooperative_groups::this_grid();
        if (a.raw.ring)
        {
            // Attention has finished reading the ring. At most one CTA
            // writes each surviving slot, and only the active suffix issues.
            const auto first = rows - min(rows, static_cast<unsigned>(a.raw.window));
            for (auto r = first + blockIdx.x; r < rows; r += gridDim.x)
            {
                const auto p = cuda_detail::contiguousStart(a.raw.positions, static_cast<int>(r));
                cuda_detail::packRawRingRow<true>(a.raw, static_cast<int>(r), p + static_cast<int>(r), scratch.raw);
                __syncthreads();
            }
        }
        publishPrefillAttentionProjection<Domain>(a.projection, rows, scratch.projection, grid);
    }
#endif
} // namespace llaminar2::deepseek4::cuda::post_attention
namespace llaminar2::deepseek4::cuda
{
    namespace post = post_attention;
    namespace moe = ::llaminar2::cuda::moe;

    namespace
    {
        /** @brief Require a complete reserved span without reading any device values. */
        template<class T>
        void requirePostSpan(std::span<T> view, std::size_t needed, const char *role)
        {
            if (!view.data() || view.size() < needed)
                throw std::invalid_argument(std::string("DeepSeek-V4 post-attention missing admitted ") + role);
        }

        /**
         * @brief Seal an exact local grouped expert work view.
         * @param b Prepared projection geometry and original graph arena banks.
         * @param counts, offsets Original expert-indexed data, with exactly `experts` descriptors addressable.
         * @param source Original token view (routed slots or shared token coordinates).
         * @param gate, up, down Original participant-local expert descriptor tables.
         * @param weights Existing original compact route weights, null for unweighted shared or a mapped raw F partial.
         * @param hiddenCodes, hiddenScales Admitted original per-token activation bank.
         * @param slots, experts, hidden Exact immutable slot/descriptor axes and original hidden width.
         */
        post::NativeGroupedPostExperts bindPackedExperts(const PackedExpertPrefillBinding &b,
            const int *counts, const int *offsets, MoEGroupedSourceRows source,
            const DeviceNativeQuantisedMatrixDesc *gate, const DeviceNativeQuantisedMatrixDesc *up,
            const DeviceNativeQuantisedMatrixDesc *down, const float *weights, const std::int8_t *hiddenCodes,
            const float *hiddenScales, int slots, int experts, int hidden)
        {
            if (slots <= 0 || experts <= 0 || hidden <= 0 || b.intermediate <= 0 || b.intermediate % 32 ||
                !counts || !offsets || !gate || !up || !down || b.gateUpParts <= 0 || b.downParts <= 0)
                throw std::invalid_argument("DeepSeek-V4 post-attention has invalid original packed expert geometry");
            const auto directoryLayout = moe::GroupedImmaDirectoryStorage::forGeometry(slots, experts);
            const auto swiglu = static_cast<std::size_t>(slots) * b.intermediate;
            requirePostSpan(b.directory, directoryLayout.words(), "live expert directory");
            auto *const tiles = b.directory.data() + moe::GroupedImmaDirectoryStorage::kTileOffset;
            requirePostSpan(b.swigluCodes, swiglu, "SwiGLU codes");
            requirePostSpan(b.swigluScales, swiglu / 32u, "SwiGLU scales");
            requirePostSpan(b.output, static_cast<std::size_t>(slots) * hidden, "compact expert Down output");
            if (reinterpret_cast<std::uintptr_t>(b.swigluCodes.data()) % 16u)
                throw std::invalid_argument("DeepSeek-V4 resident expert SwiGLU codes require native 16-byte alignment");
            return {
                .groups = {counts, offsets, tiles, experts, slots},
                .live = {tiles, b.directory.data(), static_cast<unsigned>(directoryLayout.tileCapacity)},
                .gateUp = {hiddenCodes, hiddenScales, source, gate, up, b.swigluCodes.data(), b.swigluScales.data(),
                    b.intermediate, hidden, b.gateUpParts, b.activation.operandLimit()},
                .down = {b.swigluCodes.data(), b.swigluScales.data(), down, weights, b.output.data(),
                    hidden, b.intermediate, b.downParts},
            };
        }
        /**
         * @brief Authenticate the original shared FFN's native descriptors and serial K32 bank.
         * @param device Participant owning the projections and bound workspace.
         * @param s Original Gate/Up/Down sources, clamp and output banks.
         * @param rows,width Exact admitted row and model width geometry.
         * @param input Original normalized hidden bank.
         * @param combined,routed Separate result banks that must not alias shared Down.
         * @param fixedKDouble Counted device-only prefill on sm_90 selects the certified FP64
         *        fixed-K shared Gate/Up/Down policy; every other owner (colocated-CPU hosted
         *        prefill, the fixed draft) keeps the original FP32 chain.
         * @return Immutable shared projection operands for either local graph owner.
         */
        post::NativeDenseSharedPrefill bindDenseSharedPrefill(DeviceId device, const DenseSharedPrefillBinding &s,
            int rows, int width, const float *input, const float *combined, const float *routed, bool fixedKDouble)
        {
            post::NativeDenseSharedPrefill shared{};
            if (s.gate.columns <= 0 || s.gate.columns != s.up.columns || s.down.columns != width ||
                s.gate.output == s.up.output || s.down.output == s.gate.output || s.down.output == s.up.output ||
                s.down.output == combined || s.down.output == routed)
                throw std::invalid_argument("DeepSeek-V4 prefill lost its distinct original dense shared operands");
            shared.gateUp.input = input;
            shared.gateUp.reduction = static_cast<unsigned>(width);
            post::wave::bindResidentProjection(shared.gateUp, device, s.gate.weights, s.gate.output, s.gate.columns, rows);
            post::wave::bindResidentProjection(shared.gateUp, device, s.up.weights, s.up.output, s.up.columns, rows);
            shared.down.input = s.gate.output; // The Down leaf consumes both clamped operands via its own expression.
            shared.down.reduction = static_cast<unsigned>(s.gate.columns);
            post::wave::bindResidentProjection(shared.down, device, s.down.weights, s.down.output, width, rows);
            shared.operandLimit = s.activation.operandLimit();
            if (fixedKDouble)
            {
                // Dense shared exists only under the counted row authority
                // (the exact verifier binds its native triplet instead).
                // Certified by the real KLD panel on device-only topologies only:
                // the colocated-CPU hosted lane failed the unchanged hosted gates.
                const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
                shared.gateUp.fixedKDouble =
                    deepseek4::deepSeekV4SharedFixedKSelected(fixedKDouble,
                        hardware.sm_major, hardware.sm_minor) && !shared.gateUp.packs;
                shared.down.fixedKDouble =
                    deepseek4::deepSeekV4SharedFixedKSelected(fixedKDouble,
                        hardware.sm_major, hardware.sm_minor) && !shared.down.packs;
            }
            if (shared.gateUp.packs || shared.down.packs)
            {
                const auto stride = std::max(shared.gateUp.packs ? width : 0, shared.down.packs ? s.gate.columns : 0);
                if (stride % 32 || reinterpret_cast<std::uintptr_t>(s.codes.data()) % 16u)
                    throw std::invalid_argument("DeepSeek-V4 dense shared prefill requires aligned original K32 scratch");
                const auto elements = static_cast<std::size_t>(rows) * stride;
                requirePostSpan(s.codes, elements, "dense shared K32 codes");
                requirePostSpan(s.scales, elements / 32u, "dense shared K32 scales");
                shared.bank = {s.codes.data(), s.scales.data()};
            }
            return shared;
        }

    }

    /** @brief The counted projection's immutable argument image, smaller than the complete FFN image. */
    struct PrefillAttentionPartialProgram::Impl
    {
        NativeCooperativeKernelAdmission admission;
        post::NativePrefillProjectionArguments args;
        const void *selector;
        unsigned selectorThreads;
        struct SplitBinding { split_output::Arguments args; split_output::Descriptors maps; };
        std::optional<SplitBinding> split;

        /** @brief Use the same admitted cap for the shared selector and the cooperative work node. */
        unsigned residentGrid() const noexcept
        {
            return admission.maximumGrid();
        }

        /** @brief Publish the selected work ABI to the ordinary or shared TP capture owner. */
        template<class Consumer> auto withWork(Consumer &&consume) const
        {
            auto resident = residentGrid();
            cudaKernelNodeParams params{.func = const_cast<void *>(admission.function()), .gridDim = dim3(1u),
                .blockDim = dim3(admission.threads()),
                .sharedMemBytes = static_cast<unsigned>(admission.dynamicSharedBytes())};
            if (split)
            {
                auto packed = split->args;
                auto maps = split->maps;
                void *arguments[]{&packed, &resident, &maps};
                params.kernelParams = arguments;
                return consume(CUDACapturedKernelWork{params, CUDACapturedKernelGrid::Cooperative});
            }
            auto ordinary = args;
            void *arguments[]{&ordinary, &resident};
            params.kernelParams = arguments;
            return consume(CUDACapturedKernelWork{params, CUDACapturedKernelGrid::Cooperative});
        }
    };

    PrefillAttentionPartialProgram PrefillAttentionPartialProgram::prepare(DeviceId device, DeviceRowRange rows,
        const AttentionOutputPartialBinding &binding, PrefillWoPlacement placement, std::uint64_t workspaceGeneration,
        NativeCoResidencyReservation reserve)
    {
#if CUDART_VERSION >= 13000
        if (!rows.countOwner())
            throw std::invalid_argument("DeepSeek-V4 counted partial projection requires its original device count");
        auto projection = post::preparePrefillProjectionTiles(device, rows, binding);
        const auto &raw = binding.raw;
        if (raw && (raw->extent.rows != rows.physicalRows() || raw->extent.liveRows != rows.countOwner() ||
            !raw->positions || !raw->kv || !raw->ring || raw->window <= 0 || !raw->format.valid() ||
            raw->format.headDim > kMaxHeadDim))
            throw std::invalid_argument("DeepSeek-V4 output projection requires the original counted compact raw publisher");
        const auto &hw = cudaHardwareMetadata().at(device.ordinal);
        constexpr auto splitMember = DeepSeekV4PrefillMember::CountedHopperSplitOutput;
        // Both affinities and encodings are cold, original prepared-weight facts.
        // Untouched original FP32/packed/mixed-format programs have their own
        // typed physical layout and do not enter this BF16-pair program.
        if (deepSeekV4OutputArithmetic(true, placement, hw.sm_major, hw.sm_minor) == splitMember &&
            projection.lowRank.format == WeightFormat::BF16 &&
            projection.output.projections[0].kind == post::wave::ResidentProjectionEncoding::BF16)
        {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
            const auto &g = projection.lowRank;
            const auto &b = projection.output.projections[0];
            const auto needed = prefillOutputSplitBytes(rows.physicalRows(), g.groups, g.groupWidth, projection.output.reduction);
            if (!binding.splitPlanes.data() || binding.splitPlanes.size_bytes() < needed ||
                reinterpret_cast<std::uintptr_t>(binding.splitPlanes.data()) % kSplitOutputAlignment != 0u)
                throw std::invalid_argument("DeepSeek-V4 split output lacks its exact aligned PMA-owned activation bank");
            using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
            const auto admitted = Native::prepare(device, split_output::prepareEntry(), cuda_detail::kThreads,
                split_output::kCountedWoDynamicShared, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve);
            // Two CTAs share no writable state: each owns a private TMA ring and
            // whole output tiles. Seal the loaded residency, not a nominal SM count.
            if (admitted.resources().blocks_per_processor != 2u)
                throw std::invalid_argument("DeepSeek-V4 Hopper split output requires two resident cooperative CTAs per SM");
            projection.splitHopper = true;
            split_output::Arguments a{rows, raw.value_or(RawStoreArgs{}),
                {g.input, static_cast<const std::uint16_t *>(g.weight), g.output, static_cast<unsigned>(g.groups),
                 static_cast<unsigned>(g.rank), static_cast<unsigned>(g.groupWidth)},
                {projection.output.input, static_cast<const std::uint16_t *>(b.floating), b.output,
                 1u, b.columns, projection.output.reduction}, binding.splitPlanes.data()};
            auto maps = split_output::bindDescriptors(a);
            return PrefillAttentionPartialProgram(std::make_shared<const Impl>(Impl{admitted,
                {rows, projection, a.raw}, reinterpret_cast<const void *>(post::selectNativePrefillProjection),
                1u, Impl::SplitBinding{a, maps}}));
#else
            static_assert(!kDeepSeekV4HopperSplitCompiled);
            LLAMINAR_UNREACHABLE("Uncompiled Hopper split output was selected");
#endif
        }
        if (!binding.splitPlanes.empty())
            throw std::invalid_argument("DeepSeek-V4 original output cannot borrow a foreign split activation bank");
        using Domain = post::tiles::ResidentBK64TileDomain;
        const auto *const entry = post::wave::waveUsesOnlyQ8PackedTiles(projection.output)
            ? reinterpret_cast<const void *>(post::nativePrefillProjectionKernel<Domain::Q8Only>)
            : reinterpret_cast<const void *>(post::nativePrefillProjectionKernel<Domain::AllCodebooks>);
        return PrefillAttentionPartialProgram(std::make_shared<const Impl>(Impl{
            NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(device, entry,
                cuda_detail::kThreads, 0u, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve),
            {rows, projection, raw.value_or(RawStoreArgs{})}, reinterpret_cast<const void *>(post::selectNativePrefillProjection), 1u}));
#else
        (void)device; (void)rows; (void)binding; (void)placement; (void)workspaceGeneration; (void)reserve;
        throw std::runtime_error("DeepSeek-V4 counted prefill projection requires CUDA 13 graph work nodes");
#endif
    }

    PrefillAttentionPartialProgram PrefillAttentionPartialProgram::prepareExact(DeviceId device, int liveRows,
        const AttentionOutputPartialBinding &binding, std::uint64_t workspaceGeneration)
    {
#if CUDART_VERSION >= 13000
        if (liveRows <= 0 || binding.raw)
            throw std::invalid_argument("DeepSeek-V4 verifier output requires fixed rows without committed ring publication");
        const auto rows = DeviceRowRange::fullyActive(liveRows);
        const auto projection = post::preparePrefillProjectionTiles(device, rows, binding);
        using Domain = post::tiles::ResidentBK64TileDomain;
        using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
        const auto *const entry = post::wave::waveUsesOnlyQ8PackedTiles(projection.output)
            ? reinterpret_cast<const void *>(post::nativePrefillProjectionKernel<Domain::Q8Only>)
            : reinterpret_cast<const void *>(post::nativePrefillProjectionKernel<Domain::AllCodebooks>);
        return PrefillAttentionPartialProgram(std::make_shared<const Impl>(Impl{
            Native::prepare(device, entry, cuda_detail::kThreads, 0u, workspaceGeneration),
            {rows, projection, {}}, nullptr, 0u}));
#else
        (void)device; (void)liveRows; (void)binding; (void)workspaceGeneration;
        throw std::runtime_error("DeepSeek-V4 exact verifier output requires CUDA 13");
#endif
    }

    void PrefillAttentionPartialProgram::record(void *stream, std::uint64_t workspaceGeneration) const
    {
        if (impl_->selector)
        {
#if CUDART_VERSION >= 13000
            const auto native = static_cast<cudaStream_t>(stream);
            const auto &p = *impl_;
            if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
                workspaceGeneration != p.admission.generation())
                throw std::invalid_argument("DeepSeek-V4 counted output requires its exact stream and generation");
            auto args = p.args;
            auto resident = p.residentGrid();
            cudaGraphDeviceNode_t handle{};
            void *controlArgs[]{&handle, &args, &resident};
            const cudaKernelNodeParams control{.func = const_cast<void *>(p.selector),
                .gridDim = dim3(1u), .blockDim = dim3(p.selectorThreads), .kernelParams = controlArgs};
            const auto status = p.withWork([&](const CUDACapturedKernelWork &work) {
                return appendCUDADeferredKernelChain(native, control, std::size(controlArgs), {&work, 1u});
            });
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("DeepSeek-V4 counted output recording: ") + cudaGetErrorString(status));
            return;
#else
            throw std::runtime_error("DeepSeek-V4 counted output requires CUDA 13 graph work nodes");
#endif
        }
        // The enclosing verifier switch owns the fixed live width. Use the same
        // useful-work bound as the counted selector without adding a control node.
        auto args = impl_->args;
        auto resident = impl_->admission.maximumGrid();
        const auto live = static_cast<unsigned>(args.rows.physicalRows());
        const auto grid = std::min(resident, post::prefillProjectionWork(args.projection, live));
        void *parameters[]{&args, &resident};
        NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
            impl_->admission, parameters, grid, stream, workspaceGeneration);
    }

    /** @brief Only the cold prepared program keeps a complete native argument image. */
    struct PackedPrefillPostAttentionProgram::Impl
    {
        post::SealedNativePrefillPost program;
        std::shared_ptr<const ::llaminar2::deepseek4::SharedFP8PreparedOwner> fp8Owner;
    };

    PackedPrefillPostAttentionProgram PackedPrefillPostAttentionProgram::prepare(DeviceId device,
        const PackedPrefillPostAttentionBinding &b, std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
    {
        return seal(device, b, workspaceGeneration, reserve, RowAuthority::Counted, {});
    }

    PackedPrefillPostAttentionProgram PackedPrefillPostAttentionProgram::prepareWithRoundedInput(DeviceId device,
        const PackedPrefillPostAttentionBinding &b, std::span<std::uint16_t> rounded,
        std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
    {
        return seal(device, b, workspaceGeneration, reserve, RowAuthority::Counted, rounded);
    }

    PackedPrefillPostAttentionProgram PackedPrefillPostAttentionProgram::prepareExactVerifier(DeviceId device,
        const PackedPrefillPostAttentionBinding &b, std::uint64_t generation)
    {
        return seal(device, b, generation, NativeCoResidencyReservation::none(), RowAuthority::ExactVerifier, {});
    }

    PackedPrefillPostAttentionProgram PackedPrefillPostAttentionProgram::seal(DeviceId device,
        const PackedPrefillPostAttentionBinding &b, std::uint64_t workspaceGeneration,
        NativeCoResidencyReservation reserve, RowAuthority authority, std::span<std::uint16_t> rounded)
    {
        const bool exact = authority == RowAuthority::ExactVerifier;
        if (exact ? b.shared.has_value() : b.verifierShared.has_value())
            throw std::invalid_argument("DeepSeek-V4 shared expert arithmetic does not match the row authority");
        const int rows = b.rows.physicalRows(), width = b.ffnRead.hidden;
        const int experts = b.router.experts, topK = b.router.topK;
        if (rows <= 0 || width <= 0 || width % 32 || b.ffnRead.hc <= 0 || b.ffnRead.hc > 4 ||
            width > std::numeric_limits<int>::max() / b.ffnRead.hc || experts <= 0 ||
            experts > static_cast<int>(moe_runtime_abi::kMaxExperts) || topK <= 0 || topK > experts || topK > 16 ||
            rows > std::numeric_limits<int>::max() / experts ||
            rows > static_cast<int>(moe_grouped_directory::kMaximumRows) / topK || !b.routed.runtime ||
            !std::isfinite(b.router.routeScale) || b.router.routeScale <= 0.f ||
            (b.router.hashTable && b.router.hashVocabulary <= 0) ||
            (b.router.imageBias && (b.router.imageBase < 0 || b.router.imageCount <= 0 ||
                b.router.imageBase > std::numeric_limits<int>::max() - b.router.imageCount)))
            throw std::invalid_argument("DeepSeek-V4 packed prefill post-attention has invalid original geometry");
        const auto slots = rows * topK;
        const auto hiddenElements = static_cast<std::size_t>(rows) * width;
        const auto routeElements = static_cast<std::size_t>(slots) * width;
        requirePostSpan(b.router.gate, static_cast<std::size_t>(width) * experts, "prepared BF16 router gate");
        requirePostSpan(b.router.logits, static_cast<std::size_t>(rows) * experts, "FP32 router logits");
        requirePostSpan(b.router.ids, slots, "original expert IDs");
        requirePostSpan(b.router.weights, slots, "original route weights");
        requirePostSpan(b.routed.expertCounts, experts, "runtime expert counts");
        requirePostSpan(b.routed.expertOffsets, experts, "runtime expert offsets");
        requirePostSpan(b.routed.groupedSlots, slots, "runtime grouped slots");
        requirePostSpan(b.routed.originalToGrouped, slots, "inverse grouped slots");
        requirePostSpan(b.routed.groupedWeights, slots, "runtime grouped weights");
        const auto &projection = b.routed.projection;
        const auto extent = routeElements;
        const auto compact = std::visit([&](const auto &p) {
            requirePostSpan(p.gate, experts, "resident gate descriptors");
            requirePostSpan(p.up, experts, "resident up descriptors");
            requirePostSpan(p.down, experts, "resident down descriptors");
            requirePostSpan(p.output, extent, "resident compact Down rows");
            return p.output.data();
        }, projection);
        const auto *local = std::get_if<DeviceOnlyPostAttention>(&b.boundary);
        const bool mapped = local && local->ownership == NativePrefillLocalOwnership::MappedIntermediateShard;
        if (mapped || std::holds_alternative<ColocatedCPUPostAttention>(b.boundary))
            requirePostSpan(b.routed.canonical, routeElements, "original canonical route bank");
        else if (b.routed.canonical.data() || !b.routed.canonical.empty())
            throw std::invalid_argument("DeepSeek-V4 local prefill folds the original compact Down rows without a canonical mirror");
        if (!mapped)
        {
            requirePostSpan(b.routed.routed, hiddenElements, "ordered routed result");
            requirePostSpan(b.combined, hiddenElements, "shared-combined FFN result");
        }
        // Router factors remain in the runtime table. Only the canonical
        // reducer may weight a sum of completed F fragments.
        const auto *weights = mapped ? nullptr : b.routed.groupedWeights.data();
        if (b.ffnMix.columns != (2 + b.ffnRead.hc) * b.ffnRead.hc || b.routed.canonical.data() == compact)
            throw std::invalid_argument("DeepSeek-V4 prefill post-attention requires distinct canonical/compact banks and exact HC lanes");

        const auto *const reduced = std::get_if<ReducedAttentionHCBinding>(&b.attention);
        const auto producer = reduced ? post::AttentionHCProducer::Reduced : post::AttentionHCProducer::LocalProjection;
        const auto bindAttention = [&] {
            if (!reduced)
                return post::preparePrefillOutputTiles(device, b.rows, std::get<DecodeOutputBinding>(b.attention));
            post::requirePrefillAttentionHC(b.rows, reduced->trunk);
            return post::PrefillOutputTiles{.projection = {}, .trunk = reduced->trunk};
        };
        const auto codes = std::visit([](const auto &source) { return source.codes; }, b.attention);
        const auto scales = std::visit([](const auto &source) { return source.scales; }, b.attention);
        post::PrefillBF16PostAttentionPrefix prefix{
            .attention = bindAttention(),
            .producer = producer,
            .hcTrunk = !b.bf16Trunk ? post::PrefillHCTrunk::FP32
                : b.terminalTrunk ? post::PrefillHCTrunk::BF16ToFP32 : post::PrefillHCTrunk::BF16,
            .attentionBlock16 = b.bf16AttentionBlock,
            .mixBank = {codes.data(), scales.data()},
            .ffnMix = {.input = b.ffnRead.trunk, .reduction = static_cast<unsigned>(b.ffnRead.hc * width)},
            .ffnRead = b.ffnRead,
            .routerGate = reinterpret_cast<const __nv_bfloat16 *>(b.router.gate.data()),
            .routes = {
                {experts, topK, b.router.selectionBias, b.router.hashTable, b.router.hashVocabulary, b.router.tokenIDs,
                    b.router.imageBias, b.router.imageBase, b.router.imageCount},
                b.router.routeScale, b.router.logits.data(), b.router.ids.data(), b.router.weights.data()},
        };
        post::wave::bindResidentProjection(prefix.ffnMix, device, b.ffnMix.weights, b.ffnMix.output, b.ffnMix.columns, rows);
        if (prefix.ffnMix.packs)
        {
            const auto elements = hiddenElements * b.ffnRead.hc;
            requirePostSpan(codes, elements, "reused dense FFN mix codes");
            requirePostSpan(scales, elements / 32u, "reused dense FFN mix scales");
            if (reinterpret_cast<std::uintptr_t>(codes.data()) % 16u)
                throw std::invalid_argument("DeepSeek-V4 resident FFN mix requires aligned original dense codes");
        }
        post::NativeRoutedPrefillExperts routed{.floating = {}};
        std::int8_t *hiddenCodes = nullptr;
        float *hiddenScales = nullptr;
        auto format = DeviceMoEWeightFormat::NativeQuantised;
        if (const auto *p = std::get_if<PackedExpertPrefillBinding>(&projection))
        {
            requirePostSpan(p->hiddenCodes, hiddenElements, "expert hidden codes");
            requirePostSpan(p->hiddenScales, hiddenElements / 32u, "expert hidden scales");
            if (reinterpret_cast<std::uintptr_t>(p->hiddenCodes.data()) % 16u)
                throw std::invalid_argument("DeepSeek-V4 packed prefill requires aligned hidden K32 scratch");
            hiddenCodes = p->hiddenCodes.data();
            hiddenScales = p->hiddenScales.data();
            routed = {.packed = bindPackedExperts(*p, b.routed.expertCounts.data(),
                b.routed.expertOffsets.data(), MoEGroupedSourceRows::routeIndices(b.routed.groupedSlots.data(), rows, topK),
                p->gate.data(), p->up.data(), p->down.data(), weights,
                hiddenCodes, hiddenScales, slots, experts, width)};
        }
        else
        {
            const auto &fp = std::get<FloatingExpertPrefillBinding>(projection);
            if (!deviceMoEWeightFormatIsFloating(fp.format) || fp.intermediate <= 0 || fp.swiglu.data() == compact)
                throw std::invalid_argument("DeepSeek-V4 floating prefill requires separate original SwiGLU and Down storage");
            requirePostSpan(fp.swiglu, static_cast<std::size_t>(slots) * fp.intermediate, "floating grouped SwiGLU");
            format = fp.format;
            routed = {.floating = {b.routed.expertCounts.data(), b.routed.expertOffsets.data(), b.routed.groupedSlots.data(),
                b.router.ids.data(), weights, b.ffnRead.output,
                fp.gate.data(), fp.up.data(), fp.down.data(), fp.swiglu.data(), compact,
                format, experts, topK, width, fp.intermediate, fp.activation.operandLimit()}};
        }

        post::NativeDenseSharedPrefill shared{};
        if (b.shared && !b.shared->preparedFP8)
            shared = bindDenseSharedPrefill(device, *b.shared, rows, width, b.ffnRead.output,
                b.combined.data(), b.routed.routed.data(),
                !std::holds_alternative<ColocatedCPUPostAttention>(b.boundary));
        post::NativeSharedVerifier verifierShared{};
        if (const auto *f = b.verifierShared ? std::get_if<FloatingVerifierSharedBinding>(&*b.verifierShared) : nullptr)
        {
            const int intermediate = f->up.n;
            const auto matches = [](const DeviceMoEFloatingMatrixDesc &w, int n, int k) { return w.valid() && w.n == n && w.k == k; };
            if (intermediate <= 0 || !matches(f->gate, intermediate, width) || !matches(f->up, intermediate, width) ||
                !matches(f->down, width, intermediate) || deviceMoEFloatingElementBytes(f->format) == 0u ||
                f->output.data() == b.combined.data() || f->output.data() == b.routed.routed.data() || f->output.data() == f->middle.data())
                throw std::invalid_argument("DeepSeek-V4 verifier shared requires its original disjoint floating triplet");
            requirePostSpan(f->middle, static_cast<std::size_t>(rows) * intermediate, "verifier shared FP32 SwiGLU");
            requirePostSpan(f->output, hiddenElements, "verifier shared FP32 output");
            verifierShared.operandLimit = f->activation.operandLimit();
            verifierShared.output = f->output.data();
            verifierShared.floatingGate = f->gate;
            verifierShared.floatingUp = f->up;
            verifierShared.floatingDown = f->down;
            verifierShared.format = f->format;
            verifierShared.middle = f->middle.data();
        }
        else if (b.verifierShared)
        {
            const auto &v = std::get<GroupedVerifierSharedBinding>(*b.verifierShared);
            const int intermediate = v.gate.n;
            if (!v.gate.valid() || !v.up.valid() || !v.down.valid() || intermediate <= 0 || intermediate % 32 ||
                v.up.n != intermediate || v.gate.k != width || v.up.k != width || v.down.k != intermediate ||
                v.down.n != width || v.gateUpParts <= 0 || v.downParts <= 0 ||
                v.output.data() == b.combined.data() || v.output.data() == b.routed.routed.data())
                throw std::invalid_argument("DeepSeek-V4 verifier shared requires its original disjoint native triplet");
            const auto cells = static_cast<std::size_t>(rows) * intermediate;
            requirePostSpan(v.swigluCodes, cells, "verifier shared K32 codes");
            requirePostSpan(v.swigluScales, cells / 32u, "verifier shared K32 scales");
            requirePostSpan(v.output, hiddenElements, "verifier shared FP32 output");
            verifierShared = {v.gate, v.up, v.down, v.gateUpParts, v.downParts, v.activation.operandLimit(),
                DeviceMoEWeightFormat::NativeQuantised, v.swigluCodes.data(), v.swigluScales.data(), v.output.data(), MoEGroupedSourceRows::contiguous(rows)};
        }
        post::HostedTicketEndpoints ticket{};
        auto role = post::NativePrefillPostRole::DeviceOnly;
        moe::ResidentWholeExpertOwnership ownership;
        if (const auto *host = std::get_if<ColocatedCPUPostAttention>(&b.boundary))
        {
            role = post::NativePrefillPostRole::ColocatedCPU;
            ownership = moe::ResidentWholeExpertOwnership::AcquiredRuntimeOwnerWithHostedMembers;
            ticket = {host->outbound, host->inbound};
        }
        else
        {
            switch (std::get<DeviceOnlyPostAttention>(b.boundary).ownership)
            {
            case NativePrefillLocalOwnership::CompleteReplica:
                ownership = moe::ResidentWholeExpertOwnership::FullyReplicated;
                break;
            case NativePrefillLocalOwnership::AcquiredRuntimeOwner:
                ownership = moe::ResidentWholeExpertOwnership::AcquiredRuntimeOwner;
                break;
            case NativePrefillLocalOwnership::MappedIntermediateShard:
                ownership = moe::ResidentWholeExpertOwnership::MappedIntermediateShard;
                break;
            case NativePrefillLocalOwnership::LocalIntermediateShard:
                ownership = moe::ResidentWholeExpertOwnership::LocalIntermediateShard;
                break;
            default:
                throw std::invalid_argument("DeepSeek-V4 post-attention has unknown original expert ownership");
            }
        }
        DSparkHCTapeView dsparkTape{};
        if (b.dsparkTape)
        {
            if ((reduced && !exact) || role != post::NativePrefillPostRole::DeviceOnly ||
                ownership != moe::ResidentWholeExpertOwnership::FullyReplicated || b.terminal.hidden != width ||
                b.terminal.hc != b.ffnRead.hc)
                throw std::invalid_argument("DeepSeek-V4 DSpark tape requires its original complete local FFN writer");
            dsparkTape = sealDSparkHCTape(b.terminal, *b.dsparkTape);
            const auto bank = hcInterval(b.dsparkTape->bank.data(), b.dsparkTape->bank.size(), sizeof(float));
            const auto rejectOverlap = [&](const float *operand, std::size_t extent) {
                if (!disjointHCIntervals(bank, hcInterval(operand, extent, sizeof(float))))
                    throw std::invalid_argument("DeepSeek-V4 DSpark tape overlaps an original FFN publication bank");
            };
            rejectOverlap(b.routed.routed.data(), hiddenElements);
            rejectOverlap(compact, routeElements);
            if (b.shared) rejectOverlap(b.shared->down.output, hiddenElements);
        }
        // Only the typed cold projection binding can erase descriptor addresses
        // for the original format-dispatched publication primitive.
        const auto tables = std::visit([](const auto &p) {
            return std::array<void *, 3>{p.gate.data(), p.up.data(), p.down.data()};
        }, projection);
        std::optional<shared_fp8::Wave> fp8;
        if (b.shared && b.shared->preparedFP8)
        {
            using Geometry = ::llaminar2::deepseek4::SharedFP8Geometry;
            const auto *packed = std::get_if<PackedExpertPrefillBinding>(&b.routed.projection);
            if (!packed || !Geometry::supports(width, b.shared->gate.columns))
                throw std::invalid_argument("DeepSeek-V4 shared FP8 requires compatible packed routed backing");
            const auto &p = b.shared->preparedFP8->planes;
            // The grouped post reuses the activation banks after shared publication;
            // the terminal commit still reads compact routes and the original FP32 banks.
            const auto codesRange = hcInterval(hiddenCodes, Geometry::activationCodes(rows), 1u);
            const auto scalesRange = hcInterval(hiddenScales, Geometry::activationScaleWords(rows), sizeof(float));
            const auto checkAlias = [&](const void *ptr, std::size_t count, std::size_t size) {
                const auto range = hcInterval(ptr, count, size);
                if (!disjointHCIntervals(codesRange, range) || !disjointHCIntervals(scalesRange, range))
                    throw std::invalid_argument("DeepSeek-V4 shared FP8 activation bank overlaps a live post operand");
            };
            checkAlias(b.ffnRead.output, hiddenElements, sizeof(float));
            const auto localElements = std::size_t(rows) * Geometry::intermediate;
            checkAlias(b.shared->gate.output, localElements, sizeof(float));
            checkAlias(b.shared->up.output, localElements, sizeof(float));
            checkAlias(b.shared->down.output, hiddenElements, sizeof(float));
            checkAlias(compact, routeElements, sizeof(float));
            checkAlias(b.routed.originalToGrouped.data(), b.routed.originalToGrouped.size(), sizeof(int));
            checkAlias(b.combined.data(), b.combined.size(), sizeof(float));
            checkAlias(b.routed.routed.data(), hiddenElements, sizeof(float));
            checkAlias(rounded.data(), rounded.size(), sizeof(std::uint16_t));
            for (const auto plane : {p.gateUpCodes, p.gateUpScales, p.downCodes, p.downScales})
                checkAlias(plane.data(), plane.size(), 1u);
            fp8 = shared_fp8::bindWave({p.gateUpCodes, p.gateUpScales}, {p.downCodes, p.downScales},
                {{reinterpret_cast<unsigned char *>(hiddenCodes), packed->hiddenCodes.size()}, packed->hiddenScales},
                rows, b.ffnRead.output, b.shared->gate.output, b.shared->up.output, b.shared->down.output,
                b.shared->activation.operandLimit());
        }
        if (!exact && requiresGroupedRoutedPrefillWorkspace(b.routedArithmetic))
        {
            const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
            const auto &mix = prefix.ffnMix;
            const bool aligned = rounded.data() && !(reinterpret_cast<std::uintptr_t>(rounded.data()) & 31u) &&
                rounded.size_bytes() >= std::size_t(rows) * 24u * 8u * sizeof(float);
            if (!admitsPrefillHCMixer(bool(fp8) && reduced && b.groupedBF16.has_value(), hardware.sm_major, hardware.sm_minor,
                    mix.reduction, mix.projections[0].columns,
                    mix.count == 1 && !mix.packs && mix.projections[0].kind == post::wave::ResidentProjectionEncoding::F32,
                    aligned))
                throw std::invalid_argument("DeepSeek-V4 compensated HC requires grouped BF16, shared FP8 and its rounded bank");
            if ((reinterpret_cast<std::uintptr_t>(mix.input) |
                 reinterpret_cast<std::uintptr_t>(mix.projections[0].floating)) & (alignof(float2) - 1u))
                throw std::invalid_argument("DeepSeek-V4 compensated HC mixer requires float2-aligned FP32 operands");
        }
        auto program = post::sealNativePrefillPost(device, {b.rows, {
            .prefix = prefix,
            .ownership = {b.routed.runtime, b.router.ids.data(), b.router.weights.data(), b.routed.originalToGrouped.data(),
                b.routed.expertCounts.data(), b.routed.expertOffsets.data(), b.routed.groupedSlots.data(),
                b.routed.groupedWeights.data(), tables[0], tables[1], tables[2], format, experts, topK, ownership, b.routed.demand},
            .routed = routed, .shared = shared,
            .hiddenCodes = hiddenCodes, .hiddenScales = hiddenScales,
            .scatter = {b.routed.originalToGrouped.data(), compact, b.routed.canonical.data(), topK, width},
            .commit = {b.routed.canonical.data(), topK, b.routed.routed.data(),
                exact ? verifierShared.output : (b.shared ? b.shared->down.output : nullptr), b.combined.data(), b.terminal},
            .verifierShared = verifierShared, .dsparkTape = dsparkTape,
        }, ticket, b.visit}, role, workspaceGeneration, reserve, exact, rounded, b.groupedBF16, b.routedArithmetic, std::move(fp8));
        return PackedPrefillPostAttentionProgram(std::make_shared<const Impl>(Impl{std::move(program), b.shared ? b.shared->preparedFP8 : nullptr}));
    }

    void PackedPrefillPostAttentionProgram::record(void *stream, std::uint64_t workspaceGeneration) const
    {
        if (!impl_) throw std::logic_error("DeepSeek-V4 post-attention record lacks cold native admission");
        post::recordNativePrefillPost(impl_->program, stream, workspaceGeneration);
    }
} // namespace llaminar2::deepseek4::cuda
