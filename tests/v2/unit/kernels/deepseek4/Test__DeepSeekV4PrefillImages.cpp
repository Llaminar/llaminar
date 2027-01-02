/** @file Test__DeepSeekV4PrefillImages.cpp
 * @brief Device-free payload, capture and rank-strided ownership checks for counted prefill.
 * These tests exercise the production encoders and geometry, never a CUDA runtime.
 */
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PriorFFN.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4NativeAttentionLowering.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4ResidentPostBufferContract.h"
#include "tensors/Tensors.h"
#include "kernels/deepseek4/DeepSeekV4IndexQueryImage.h"
#include "kernels/deepseek4/DeepSeekV4FusedWoAOperandLayout.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"
#include "kernels/deepseek4/DeepSeekV4StripedPass.h"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/common/DeviceCohortRouteFold.h"
#include "collective/CohortRouteBroadcast.h"
#include "collective/PeerPushPrefix.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "kernels/cuda/moe/CUDAPrefillCpuHandover.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeIngressLowering.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/HiddenStateRowSelectStage.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "loaders/PreparedWeightStore.h"
#endif
#include "loaders/DeepSeekV4ProjectionFP8Source.h"
#include "tensors/MXFP4E4M3Operand.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <vector>

namespace llaminar2::deepseek4
{
/** @test The first 16K bucket has no prior attention allocation to borrow.
 * The private BF16 stripe must be prepared once, never joined as an FP32 input. */
TEST(DeepSeekV4PrefillImages, ColdFusedWoRetainsSparseWrite)
{
    using B = BufferId;
    auto region = StageBufferContract::build().addOutput(B::DSV4_Q).addOutput(B::K_PROJ);
    GraphArenaDependencyTracker external;
    (void)external.observeStage(region);
    appendResidentAttentionStage(region, external, StageBufferContract::build()
        .addInput(B::DSV4_Q).addInput(B::K_PROJ).addInput(B::DSV4_RAW_RING)
        .addOutput(B::DSV4_ATTN, "FP32"));
    appendResidentAttentionStage(region, external, StageBufferContract::build()
        .addInput(B::DSV4_ATTN).addInput(B::K_PROJ).addPreallocatedOutput(B::DSV4_RAW_RING)
        .addOutput(B::DSV4_OA).addOutput(B::ATTN_PROJ));
    const auto reads = region.allArenaReads();
    ASSERT_EQ(reads.size(), 1u);
    EXPECT_EQ(reads.front().id, B::DSV4_RAW_RING);
    const auto writes = region.writesRequiringPrepare();
    ASSERT_EQ(writes.size(), 5u);
    EXPECT_EQ(std::count_if(writes.begin(), writes.end(), [](const auto &w) { return w.id == B::DSV4_ATTN; }), 1);
    EXPECT_EQ(writes[2].id, B::DSV4_ATTN);
    EXPECT_EQ(writes[2].access, BufferAccess::WRITE);
    EXPECT_STREQ(writes[2].dtype, "FP32"); // Storage type, not the internal tile encoding.
}

/** @test Bound every group to its own physical row interval, not the next
 * M64 multiple. Include one-row, odd and multi-tile captures and tight K tails. */
TEST(DeepSeekV4PrefillImages, CompactWoGroupBounds)
{
    constexpr unsigned dim = 128, headsPerGroup = 3, reduction = headsPerGroup * dim;
    for (unsigned groups : {1u, 3u, 4u, 7u})
    for (unsigned cap : {1u, 2u, 4u, 7u, 8u, 16u, 31u, 32u, 63u, 64u, 65u, 127u, 128u, 129u})
    {
        const auto heads = groups * headsPerGroup;
        const std::size_t words = std::size_t(cap) * heads * dim;
        const auto bind = [&](std::size_t bytes) {
            return FusedWoAOperandLayout::bind(cap, heads, dim, groups, reduction, bytes);
        };
        const auto layout = bind(words * sizeof(std::uint16_t));
        EXPECT_EQ(layout.rowsPerGroup(), cap);
        EXPECT_EQ(layout.bytes(), words * sizeof(std::uint16_t));
        EXPECT_THROW((void)bind(layout.bytes() - 1), std::invalid_argument);
        std::size_t next = 0;
        for (unsigned group = 0; group < groups; ++group)
        for (unsigned row = 0; row < cap; ++row)
        for (unsigned head = 0; head < headsPerGroup; ++head)
        {
            const auto h = group * headsPerGroup + head;
            ASSERT_EQ(layout.operandWord(row, h, 0), next);
            next += dim;
            ASSERT_EQ(layout.operandWord(row, h, dim - 2), next - 2);
        }
        EXPECT_EQ(next, words);
        // Both roles round K independently, never M. They share the larger plane.
        EXPECT_EQ(prefillOutputSplitBytes(cap, groups, reduction - 1, 129), layout.bytes());
        EXPECT_EQ(prefillOutputSplitBytes(cap, groups, reduction, groups * reduction + 1),
            (words + cap * 64u) * sizeof(std::uint16_t));
    }
}

/** @test A peer cannot lease root-only factors, and a partial declaration
 * must not masquerade as an ordinary activation. These are cold addresses. */
TEST(DeepSeekV4PrefillImages, CohortPublicationEndpoints)
{
    CohortRouteBroadcast b;
    EXPECT_FALSE(b.present());
    b.topK = 3;
    EXPECT_TRUE(b.present());
    EXPECT_FALSE(b.valid(2, 32));
    std::uint32_t abort = 0;
    std::int32_t owners[6]{};
    float slots[192]{}, factors[6]{};
    PeerPushEndpoint peers[3]{};
    b.root = 2;
    b.direct = {peers, PeerPushLayout::create(4096, 3, 4), &abort, 1};
    EXPECT_TRUE(b.valid(2, 32));
    b.weights = factors;
    EXPECT_FALSE(b.valid(2, 32));
    b.direct.rank = 2;
    b.slots = slots;
    b.owners = {owners, 5};
    EXPECT_FALSE(b.valid(2, 32));
    b.owners.capacity = 6;
    EXPECT_TRUE(b.valid(2, 32));
    EXPECT_FALSE(b.valid(std::numeric_limits<int>::max(), 32));
    MoENodeLocalDensePublicationControl control;
    MoENodeLocalDensePublicationPeer endpoints[2]{};
    float bank[64]{};
    b.mapped = {.control = &control, .peers = endpoints, .payload = bank, .participant_id = 2,
        .root_participant = 2, .peer_count = 2, .element_capacity = 64,
        .role = MoENodeLocalDensePublicationRole::RootProducer};
    EXPECT_FALSE(b.valid(2, 32)); // Two conflicting authorities.
    b.direct = {};
    EXPECT_TRUE(b.valid(2, 32));
    b.mapped.element_capacity = 63;
    EXPECT_FALSE(b.valid(2, 32));
}

/** @test Reproduce cold topology discovery before the root storage exists.
 * Once prepared, changing the slot allocation or the communicator changes
 * identity, but changing a route value does not. No GPU addresses are read. */
TEST(DeepSeekV4PrefillImages, ColdCohortSignaturePrecedesSlotLease)
{
    using B = BufferId;
    FP32Tensor block({1, 32}), post({1, 4}), comb({1, 16}), trunk({1, 128}), slots({3, 32});
    float bank[2][96]{}, weights[3]{};
    std::int32_t owners[3]{};
    const PriorFFN prior{
        {4, 32, {block, B::ATTN_PROJ}, {post, B::DSV4_HC_POST}, {comb, B::DSV4_HC_COMB},
            {trunk, B::HIDDEN_STATE}, {trunk, B::HIDDEN_STATE}}, std::nullopt,
        CohortRouteSource{.tp = nullptr, .participant = 0, .root = 0, .channel = CohortRouteChannel::PeerPush,
            .exchange = {}, .rows = 1, .width = 32, .topK = 3, .slots = &slots,
            .slotBuffer = B::MOE_CANONICAL_ROUTE_CONTRIBUTIONS, .owners = {owners, 3},
            .weights = {weights, 3, MoERuntimeRouteWeightProjection::DecodeTopK}}};
    const auto signature = [&](const CohortRouteBroadcast &endpoint) {
        std::uint64_t hash = 14695981039346656037ull;
        prior.signature([&](std::uint64_t word) { hash = (hash ^ word) * 1099511628211ull; }, endpoint);
        return hash;
    };
    const auto cold = signature({});
    EXPECT_THROW((void)prior.cohort->bind(DeviceId::cuda(0)), std::invalid_argument);
    std::uint32_t abort = 0;
    PeerPushEndpoint peers[2][2]{};
    CohortRouteBroadcast bound{.slots = bank[0], .weights = weights, .owners = {owners, 3}, .topK = 3,
        .root = 0, .direct = {peers[0], PeerPushLayout::create(1024, 2, 1), &abort, 0}};
    ASSERT_TRUE(bound.valid(1, 32));
    const auto prepared = signature(bound);
    EXPECT_NE(prepared, cold);
    owners[0] = -1;
    EXPECT_EQ(signature(bound), prepared);
    bound.slots = bank[1];
    EXPECT_NE(signature(bound), prepared);
    bound.slots = bank[0];
    bound.direct.endpoints = peers[1];
    EXPECT_NE(signature(bound), prepared);
    EXPECT_EQ(signature({}), cold);
}

/** @test Non-associative slot and participant sums expose order changes. The
 * original CPU return is already weighted; multiplying it again reads poison. */
TEST(DeepSeekV4PrefillImages, CohortSlotOwnership)
{
    namespace cohort = device_cohort_route_fold;
    struct Peer { int producer_participant; float value; };
    const auto bits = [](float x) { return std::bit_cast<std::uint32_t>(x); };
    constexpr float large = 0x1p25f;
    constexpr float poison = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 5> operands{large, 1.0f, -large, 2.0f, 0.25f};
    for (int count = 1; count <= static_cast<int>(operands.size()); ++count)
    for (int root = 0; root < count; ++root)
    {
        std::vector<Peer> peers;
        volatile float expected = operands[0];
        for (int p = 0; p < count; ++p)
        {
            if (p != root) peers.push_back({p, operands[p]});
            if (p) expected = expected + operands[p];
        }
        const auto reduce = [&](float local) {
            return cohort::reduceSlot(local, root, peers.data(), static_cast<unsigned>(peers.size()),
                [](const Peer &peer) { return peer.value; });
        };
        EXPECT_EQ(bits(reduce(operands[root])), bits(expected));
        for (auto &peer : peers) peer.value = -0.0f;
        EXPECT_EQ(bits(reduce(-0.0f)), bits(-0.0f));
    }

    // Nonzero row offset. (1+2^-23)(1-2^-23) rounds to 1 before
    // addition to -1. A contracted multiply-add would leave -2^-46.
    std::int32_t owners[]{0, 0, 0, -1, 1, -1, 0, 1, -1};
    float weights[]{poison, poison, poison, poison, 1.0f - 0x1p-23f, poison, 0.5f, 2.0f, poison};
    float slots[]{poison, poison, poison, -1.0f, 1.0f + 0x1p-23f, large, 2.0f, -large / 2, 0.25f};
    const auto fold = [&](unsigned routes) {
        return cohort::fold(3, routes, owners, weights, [&](unsigned slot, bool local) {
            EXPECT_EQ(local, owners[slot] >= 0);
            return slots[slot];
        });
    };
    EXPECT_EQ(bits(fold(2)), bits(0.0f));
    EXPECT_EQ(bits(fold(6)), bits(0.25f));
    // Reuse the same addresses with a different placement and a dirty factor.
    owners[4] = -1;
    weights[4] = poison;
    EXPECT_EQ(bits(fold(2)), bits(0x1p-23f));
}

/** @test The shared sum and the ordered routed broadcast remain distinct until
 * the first HC write. A detached or multiply-consumed add cannot be erased. */
TEST(DeepSeekV4PrefillImages, MappedPriorFFN)
{
    using Stage = DeepSeekV4PrimitiveStage;
    using B = BufferId;
    const auto device = DeviceId::cpu();
    for (const int rows : {1, 7})
    {
        constexpr int width = 32, copies = 4;
        const auto capacity = static_cast<std::size_t>(rows);
        FP32Tensor shared({capacity, width}), routes({capacity, width}), sum({capacity, width}), trunk({capacity, copies * width});
        FP32Tensor post({capacity, copies}), comb({capacity, copies * copies});
        int counts[2] = {-1, -1}; // Address identity only; no host access to live state.
        StageRows owner{rows, std::nullopt};
        if (rows > 1) owner.liveRows = NativeIntInput{device, counts, 1};
        const RowExtent expected{rows, rows > 1 ? counts : nullptr};
        Stage::HCWrite write{copies, width, {sum, B::ATTN_PROJ}, {post, B::DSV4_HC_POST},
            {comb, B::DSV4_HC_COMB}, {trunk, B::HIDDEN_STATE}, {trunk, B::HIDDEN_STATE}};
        const auto hc = [&] {
            return std::make_unique<Stage>(Stage::Params{.device_id = device, .rows = owner, .operation = write});
        };
        ResidualAddStage::Params add;
        add.device_id = device;
        add.input = &shared;
        add.residual = &routes;
        add.output = &sum;
        add.num_elements = rows * width;
        add.input_buffer_id = B::MOE_SHARED_EXPERT_OUTPUT;
        add.residual_buffer_id = B::MOE_COMBINED_OUTPUT;
        add.output_buffer_id = B::ATTN_PROJ;
        ComputeGraph graph;
        GraphComposer composer(graph);
        const auto first = composer.add({"shared", hc(), device});
        const auto second = composer.add({"routed", hc(), device});
        const auto combine = composer.add({"combine", std::make_unique<ResidualAddStage>(add), device, {first, second}});
        const auto prior = composer.add({"prior", hc(), device, {combine}});
        const auto publication = PriorFFN::bind(graph, device, expected, prior, combine);
        EXPECT_EQ(publication.write.block.tensor, &shared);
        EXPECT_EQ(publication.write.block.buffer, B::MOE_SHARED_EXPERT_OUTPUT);
        ASSERT_TRUE(publication.routed);
        EXPECT_EQ(publication.routed->tensor, &routes);
        EXPECT_EQ(publication.routed->buffer, B::MOE_COMBINED_OUTPUT);
        EXPECT_EQ(publication.write.output.tensor, &trunk);
        EXPECT_THROW((void)PriorFFN::bind(graph, device, {rows, counts + 1}, prior, combine), std::invalid_argument);
        EXPECT_THROW((void)PriorFFN::bind(graph, device, expected, prior, {}), std::invalid_argument);
        EXPECT_THROW((void)PriorFFN::bind(graph, device, expected, prior, second), std::invalid_argument);
        (void)composer.add({"other", hc(), device, {combine}});
        EXPECT_THROW((void)PriorFFN::bind(graph, device, expected, prior, combine), std::invalid_argument);
    }
}

#ifdef HAVE_CUDA
/** @test Cold contraction must retain both collective predecessors, the final
 * normalized consumer and exactly one mutable site even for a counted M1 tail.
 * Nothing in this graph construction resolves device addresses or starts CUDA. */
TEST(DeepSeekV4PrefillImages, TerminalHeadRegion)
{
    using Stage = DeepSeekV4PrimitiveStage;
    using B = BufferId;
    const auto device = DeviceId::cuda(0);
    constexpr int width = 32, copies = 4, stride = copies * width;
    PreparedWeightStore store(ModelContextId{97});
    enum class Mixer { Original, MissingCount, ForeignArithmetic };
    enum class Publication { Materialized, Root, Receiver, SharedConsumer };
    for (auto role : {Publication::Materialized, Publication::Root, Publication::Receiver, Publication::SharedConsumer})
    for (const int rows : {1, 7})
    for (const bool counted : {false, true})
    for (const bool compact : {false, true})
    for (const auto mixer : {Mixer::Original, Mixer::MissingCount, Mixer::ForeignArithmetic})
    {
        // Fixed rows are one decode row or one speculative target width; only counted prefill selects a compact row.
        if (compact && (rows == 1 || !counted)) continue;
        if (mixer != Mixer::Original && (compact || rows == 1)) continue;
        if (mixer == Mixer::MissingCount && !counted) continue;
        SCOPED_TRACE(static_cast<int>(mixer));
        SCOPED_TRACE(rows);
        SCOPED_TRACE(counted);
        SCOPED_TRACE(compact);
        const auto capacity = static_cast<std::size_t>(rows);
        FP32Tensor shared({capacity, width}), routes({capacity, width}), sum({capacity, width}), trunk({capacity, stride});
        FP32Tensor post({capacity, copies}), comb({capacity, copies * copies}), selected({1, stride});
        FP32Tensor scale({1, 1}), base({1, copies}), gain({1, width}), fn({copies, stride});
        FP32Tensor mixes({capacity, copies}), output({capacity, width});
        int count = -1;
        const auto range = counted ? DeviceRowRange::deviceCounted(rows, &count) : DeviceRowRange::fullyActive(rows);
        StageRows owner{rows, std::nullopt};
        if (counted) owner.liveRows = NativeIntInput{device, &count, 1};
        const auto write = [&] {
            return std::make_unique<Stage>(Stage::Params{.device_id = device, .rows = owner,
                .operation = Stage::HCWrite{copies, width, {sum, B::ATTN_PROJ}, {post, B::DSV4_HC_POST},
                    {comb, B::DSV4_HC_COMB}, {trunk, B::HIDDEN_STATE}, {trunk, B::HIDDEN_STATE}}});
        };
        ComputeGraph graph;
        GraphComposer composer(graph);
        const bool inlineRoute = role != Publication::Materialized;
        const bool root = role != Publication::Receiver;
        SCOPED_TRACE(static_cast<int>(role));
        FP32Tensor slots({capacity * 3, width});
        if (inlineRoute) graph.setNativeCaptureEnvelope(root ? GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction
            : GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction);
        const auto left = composer.add({"shared", write(), device});
        const auto right = composer.add({"routed", write(), device});
        auto routed = right;
        if (inlineRoute)
        {
            // No communicator preparation or GPU work during topology lowering.
            CohortRouteSource declaration{.tp = nullptr, .participant = root ? 1 : 0, .root = 1,
                .channel = CohortRouteChannel::PeerPush, .exchange = {}, .rows = rows, .width = width,
                .topK = 3, .slots = root ? &slots : nullptr,
                .slotBuffer = B::MOE_CANONICAL_ROUTE_CONTRIBUTIONS, .owners = {}, .weights = {}};
            routed = composer.add({"broadcast", std::make_unique<CohortRoutePublication>(device, declaration,
                &routes, B::MOE_COMBINED_OUTPUT), device, {right}});
            if (role == Publication::SharedConsumer) (void)composer.add({"second_read", write(), device, {routed}});
        }
        ResidualAddStage::Params add;
        add.device_id = device; add.input = &shared; add.residual = &routes; add.output = &sum;
        add.input_buffer_id = B::MOE_SHARED_EXPERT_OUTPUT; add.residual_buffer_id = B::MOE_COMBINED_OUTPUT;
        add.output_buffer_id = B::ATTN_PROJ; add.num_elements = rows * width;
        const auto combine = composer.add({"combine", std::make_unique<ResidualAddStage>(add), device, {left, routed}});
        const auto prior = composer.add({"prior", write(), device, {combine}});
        auto source = prior;
        if (compact)
        {
            HiddenStateRowSelectStage::Params p;
            p.input = &trunk; p.output = &selected; p.seq_len = rows; p.d_model = stride;
            p.device_id = device; p.request_sequence_length_device = &count;
            p.selection_policy = HiddenStateRowSelectStage::SelectionPolicy::DeviceResidentRequestLength;
            p.input_buffer_id = B::HIDDEN_STATE; p.output_buffer_id = B::DSV4_Q;
            p.output_layout = HiddenStateRowSelectStage::Params::OutputLayout::BorrowedWordPrefix;
            source = composer.add({"select", std::make_unique<HiddenStateRowSelectStage>(p), device, {prior}});
        }
        auto &input = compact ? selected : trunk;
        const auto id = compact ? B::DSV4_Q : B::HIDDEN_STATE;
        GEMMStage::Params p;
        p.device_id = device; p.A = &input; p.B = &fn; p.C = &mixes;
        p.m = compact ? 1 : rows; p.n = copies; p.k = stride;
        p.a_buffer_id = id; p.c_buffer_id = B::DSV4_HC_MIXES;
        p.prepared_ref = PreparedWeightRef{{97}, 1, PreparedWeightKind::CudaInt8PackedGemm, device};
        p.prepared_store = &store;
        if (counted && !compact && mixer != Mixer::MissingCount) p.prefill_live_rows = range;
        if (p.m > 1 && mixer != Mixer::ForeignArithmetic)
            p.prefill_projection_arithmetic = PrefillProjectionArithmetic::MInvariantFixedOrder;
        const auto mix = composer.add({"mix", std::make_unique<GEMMStage>(p), device, {source}});
        Stage::HCRead read{copies, width, true, 1e-6f, 1e-6f, 1e-6f, 20, {input, id}, {mixes, B::DSV4_HC_MIXES},
            ImmutableWeightBinding(scale), ImmutableWeightBinding(base), ImmutableWeightBinding(gain), std::nullopt,
            {output, compact ? B::LM_HEAD_INPUT_ROW : B::NORMALIZED}, std::nullopt, std::nullopt};
        const auto head = composer.add({"head", std::make_unique<Stage>(Stage::Params{.device_id = device,
            .rows = compact ? StageRows{1, std::nullopt} : owner, .operation = read}), device, {mix}});
        const auto consumer = composer.add({"consumer", write(), device, {head}});
        if (mixer != Mixer::Original || role == Publication::SharedConsumer)
        {
            EXPECT_THROW(lowerTerminalHeadIngress(graph, device, range, prior, combine, head), std::invalid_argument);
            EXPECT_TRUE(graph.hasDependency(head.name(), mix.name()));
            EXPECT_TRUE(graph.hasDependency(prior.name(), combine.name()));
            continue;
        }
        lowerTerminalHeadIngress(graph, device, range, prior, combine, head);
        EXPECT_TRUE(graph.hasDependency(head.name(), left.name()));
        EXPECT_TRUE(graph.hasDependency(head.name(), right.name()));
        EXPECT_TRUE(graph.hasDependency(consumer.name(), head.name()));
        for (auto name : {"mix", "select", "prior", "combine", "broadcast"}) EXPECT_EQ(graph.getNode(name), nullptr);
        const auto &ownerStage = *graph.getNode(head.name())->stage;
        EXPECT_EQ(ownerStage.isParticipantLocalCapturedTransfer(), inlineRoute);
        // Graph discovery requests a variant before the arena prepares route
        // storage. Neither root nor receiver may resolve the communicator yet.
        const auto cold = ownerStage.graphCaptureVariantSignature();
        EXPECT_NE(cold, 0u);
        EXPECT_EQ(ownerStage.graphCaptureVariantSignature(), cold);
        const auto contract = ownerStage.bufferContract();
        const auto reads = [&](B id) { return std::ranges::any_of(contract.inputs, [=](auto b) { return b.id == id; }); };
        EXPECT_EQ(reads(B::MOE_CANONICAL_ROUTE_CONTRIBUTIONS), inlineRoute && root);
        EXPECT_EQ(reads(B::MOE_COMBINED_OUTPUT), !inlineRoute);
        const auto *sites = dynamic_cast<const ICUDANativeArrivalCaptureStage *>(graph.getNode(head.name())->stage.get());
        ASSERT_NE(sites, nullptr);
        EXPECT_EQ(sites->cudaLiveArrivalSites(), counted ? 1u : 0u);
    }
}
#endif

/** @test The terminal head borrows Q only after the actual sparse reader
 * retires. Wo fusion removes both names the head previously searched for. */
TEST(DeepSeekV4PrefillImages, TerminalQueryRetirement)
{
    struct Stage final : IComputeStage
    {
        Stage() : IComputeStage(DeviceId::cuda(0)) {}
        bool execute(IDeviceContext *) override { throw std::logic_error("cold graph only"); }
        ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V4_SPARSE_ATTENTION; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
    };
    const auto device = DeviceId::cuda(0);
    ComputeGraph graph;
    GraphComposer composer(graph);
    const auto sparse = composer.add({"sparse", std::make_unique<Stage>(), device});
    const auto raw = composer.add({"raw", std::make_unique<Stage>(), device, {sparse}});
    const auto wo = composer.add({"wo", std::make_unique<Stage>(), device, {sparse, raw}});
    const auto sum = composer.add({"sum", std::make_unique<Stage>(), device, {wo}});
    const auto trunk = composer.add({"trunk", std::make_unique<Stage>(), device, {sum}});
    const auto unrelated = composer.add({"unrelated", std::make_unique<Stage>(), device});
    const auto retired = contractNativeAttention(graph, {{sparse, raw, wo}, wo, std::make_unique<Stage>()});
    EXPECT_EQ(retired, wo);
    EXPECT_FALSE(graph.hasPath(sparse.name(), trunk.name()));
    EXPECT_FALSE(graph.hasPath(raw.name(), trunk.name()));
    EXPECT_TRUE(graph.hasPath(retired.name(), trunk.name()));
    EXPECT_FALSE(graph.hasPath(retired.name(), unrelated.name()));
}

/** @test A single-tier F-shard starts ordinary. Only the peer cut requires a
 * timeline; existing ticket roles and the original projection sum survive. */
TEST(DeepSeekV4PrefillImages, PeerStripeCaptureEnvelope)
{
    using Envelope = GraphNativeCaptureEnvelope;
    enum class Role { Local, Exchange, Sum };
    struct Stage final : IComputeStage
    {
        explicit Stage(Role role) : IComputeStage(DeviceId::cuda(0)), role(role) {}
        bool execute(IDeviceContext *) override { throw std::logic_error("cold graph only"); }
        ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V4_SPARSE_ATTENTION; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        bool isCollectiveStage() const override { return role != Role::Local; }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return role == Role::Exchange ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                                          : CollectiveGraphCaptureAuthority::RuntimeBackend;
        }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
        Role role;
    };
    const auto device = DeviceId::cuda(0);
    for (auto initial : {Envelope::Ordinary, Envelope::DeviceOwnedTimelineTransaction,
                         Envelope::HeterogeneousTicketAuthorityTransaction, Envelope::HeterogeneousTicketFollowerTransaction})
    for (auto role : {Role::Local, Role::Exchange})
    {
        ComputeGraph graph;
        graph.setNativeCaptureEnvelope(initial);
        GraphComposer composer(graph);
        const auto ingress = composer.add({"ingress", std::make_unique<Stage>(Role::Local), device});
        const auto wo = composer.add({"wo", std::make_unique<Stage>(Role::Local), device, {ingress}});
        const auto sum = composer.add({"sum", std::make_unique<Stage>(Role::Sum), device, {wo}});
        auto cut = [&](Role r) { return LocalMegakernelRegionSpec{{ingress, wo}, wo, std::make_unique<Stage>(r)}; };
        if (initial == Envelope::Ordinary)
            EXPECT_THROW(lowerLocalMegakernelRegion(graph, cut(Role::Exchange)), std::invalid_argument);
        EXPECT_THROW(contractNativeAttention(graph, cut(Role::Sum)), std::invalid_argument);
        ASSERT_NO_THROW(contractNativeAttention(graph, cut(role)));
        const bool exchange = role == Role::Exchange;
        EXPECT_EQ(graph.nativeCaptureEnvelope(), exchange && initial == Envelope::Ordinary
            ? Envelope::DeviceOwnedTimelineTransaction : initial);
        EXPECT_FALSE(graph.getNode(ingress.name()));
        ASSERT_TRUE(graph.hasDependency(sum.name(), wo.name()));
        EXPECT_EQ(graph.getNode(wo.name())->stage->isParticipantLocalCapturedTransfer(), exchange);
        EXPECT_TRUE(graph.getNode(sum.name())->stage->requiresCollectiveRuntimeCapture());
    }
}

#ifdef HAVE_CUDA
/** @test The terminal K16 reader preserves the original two query ABIs and
 * cannot collide with either transposed pre-sum. */
TEST(DeepSeekV4PrefillImages, DecodedCSAFrontier)
{
    using Grid = cuda::DenseTPPrefillGridControl;
    using Cut = Grid::WoCut;
    const auto device = DeviceId::cuda(0);
    int count = 0;
    std::array<int, 64> positions{};
    const auto rows = DeviceRowRange::deviceCounted(64, &count);
    constexpr auto family = CountedRoutedArithmetic::GroupedBF16;
    constexpr auto image = IndexQueryImage::SwizzledE4M3;
    const Grid terminal(device, rows, positions.data(), true, Cut::JoinedDecoded, family, image);
    EXPECT_EQ(terminal.joinedIngress(), cuda::pre_attention::Ingress::GroupedTerminal);
    EXPECT_FALSE(terminal.exchangesShortlist());
    EXPECT_EQ(terminal.sparseImage(), SparseQueryImage::FloatHeads);
    EXPECT_EQ(terminal.queryImage(), image);
    for (auto cut : {Cut::JoinedIndexed, Cut::JoinedStriped})
    {
        const Grid other(device, rows, positions.data(), true, cut, family, image);
        EXPECT_EQ(other.exchangesShortlist(), cut == Cut::JoinedStriped);
        EXPECT_EQ(other.sparseImage(), SparseQueryImage::TransposedBF16);
        for (auto role : {Grid::Role::Ingress, Grid::Role::Attention, Grid::Role::Post})
            EXPECT_NE(terminal.captureSignature(role), other.captureSignature(role));
    }
    EXPECT_THROW(Grid(device, rows, positions.data(), false, Cut::JoinedDecoded, family, image), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), true, Cut::JoinedDecoded, family), std::invalid_argument);
}

/** @test FP32 query images can feed either sum. Never infer the reduction
 * precision from the sparse reader, or stripe just one rank of a ragged TP. */
TEST(DeepSeekV4PrefillImages, GroupedSumFrontiers)
{
    using Grid = cuda::DenseTPPrefillGridControl;
    using Cut = Grid::WoCut;
    using Contract = cuda::pre_attention::Ingress;
    const auto device = DeviceId::cuda(0);
    int count = 0;
    std::array<int, 64> positions{};
    const auto rows = DeviceRowRange::deviceCounted(64, &count);
    constexpr auto grouped = CountedRoutedArithmetic::GroupedBF16;
    for (int ratio : {0, 4, 128})
    {
        const auto image = ratio == 4 ? IndexQueryImage::SwizzledE4M3 : IndexQueryImage::FloatHeads;
        const Grid end(device, rows, positions.data(), ratio == 4,
            ratio ? Cut::JoinedDecoded : Cut::JoinedTerminalWindow, grouped, image);
        const Grid middle(device, rows, positions.data(), ratio == 4,
            ratio ? Cut::JoinedInteriorDecoded : Cut::JoinedWindow, grouped, image);
        EXPECT_EQ(end.joinedIngress(), Contract::GroupedTerminal);
        EXPECT_EQ(middle.joinedIngress(), Contract::GroupedInterior);
        for (const auto *grid : {&end, &middle})
        {
            EXPECT_FALSE(grid->exchangesShortlist());
            EXPECT_EQ(grid->sparseImage(), SparseQueryImage::FloatHeads);
            EXPECT_EQ(grid->queryImage(), image);
        }
        for (auto role : {Grid::Role::Ingress, Grid::Role::Attention, Grid::Role::Post})
            EXPECT_NE(end.captureSignature(role), middle.captureSignature(role));
    }
    const Grid window(device, rows, positions.data(), false, Cut::JoinedWindow, grouped), transposed(device, rows, positions.data(), false,
        Cut::JoinedTransposedWindow, grouped);
    EXPECT_EQ(transposed.joinedIngress(), Contract::GroupedInterior);
    EXPECT_EQ(transposed.sparseImage(), SparseQueryImage::TransposedBF16);
    for (auto role : {Grid::Role::Ingress, Grid::Role::Attention, Grid::Role::Post})
        EXPECT_NE(window.captureSignature(role), transposed.captureSignature(role));
    for (auto cut : {Cut::JoinedTransposedWindow, Cut::JoinedTransposed}) // Readers without a shortlist.
        EXPECT_THROW(Grid(device, rows, positions.data(), true, cut, grouped, IndexQueryImage::SwizzledE4M3), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), false, Cut::JoinedTransposedWindow, CountedRoutedArithmetic::ExactQ8),
        std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), true, Cut::JoinedTerminalWindow, grouped,
        IndexQueryImage::SwizzledE4M3), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), true, Cut::JoinedInteriorDecoded, grouped), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), false, Cut::JoinedInteriorDecoded,
        CountedRoutedArithmetic::ExactQ8), std::invalid_argument);
    EXPECT_TRUE(Grid::allReadStripedIDs(64, 8, 2));
    EXPECT_FALSE(Grid::allReadStripedIDs(80, 10, 3)); // 32, 24, 24
    EXPECT_FALSE(Grid::allReadStripedIDs(64, 8, 3));  // 24, 24, 16
    EXPECT_FALSE(Grid::allReadStripedIDs(64, 8, 0));
}

/** @test A CPU hand-over joins the cold roster once, changes every role's capture identity and keeps foreign
 * programs out. Without it the two-role signatures stay as they were. */
TEST(DeepSeekV4PrefillImages, CpuHandoverJoinsColdGridRosterOnce)
{
    using Grid = cuda::DenseTPPrefillGridControl;
    using Cut = Grid::WoCut;
    using Role = Grid::Role;
    const auto device = DeviceId::cuda(0);
    int count = 0, other = 0;
    std::array<int, 64> positions{};
    std::array<int, 2> kept{};
    const auto rows = DeviceRowRange::deviceCounted(64, &count);
    constexpr auto grouped = CountedRoutedArithmetic::GroupedBF16;
    const Grid plain(device, rows, positions.data(), false, Cut::JoinedWindow, grouped);
    Grid handing(device, rows, positions.data(), false, Cut::JoinedWindow, grouped);
    EXPECT_EQ(plain.captureSignature(Role::Attention), handing.captureSignature(Role::Attention));
    int function = 0, stream = 0;
    llaminar2::cuda_moe_packet::PrefillCpuHandoverProgram program{};
    program.arguments.liveRows = &count;
    program.arguments.capacity = 64;
    program.arguments.resident = 8;
    program.function = &function;
    program.threads = 256;
    EXPECT_THROW(handing.bind(program, &stream), std::invalid_argument); // Nobody declared the role.
    handing.declareCpuHandover();
    EXPECT_THROW(handing.declareCpuHandover(), std::logic_error);
    for (auto role : {Role::Ingress, Role::Attention, Role::Post, Role::CpuHandover})
        EXPECT_NE(plain.captureSignature(role), handing.captureSignature(role));
    EXPECT_THROW(handing.recordCpuHandover(&stream), std::exception);
    EXPECT_THROW(handing.record(Role::CpuHandover, &stream, 1), std::exception);
    auto foreign = program;
    foreign.arguments.liveRows = &other;
    EXPECT_THROW(handing.bind(foreign, &stream), std::invalid_argument);
    foreign = program;
    foreign.arguments.capacity = 32;
    EXPECT_THROW(handing.bind(foreign, &stream), std::invalid_argument);
    EXPECT_THROW(handing.bind(program, nullptr), std::invalid_argument);
    handing.bind(program, &stream);
    EXPECT_THROW(handing.bind(program, &stream), std::invalid_argument);
    handing.retire(Role::CpuHandover);
    EXPECT_NO_THROW(handing.bind(program, &stream));
    // A one-row bucket hands over like every other one.
    Grid single(device, DeviceRowRange::deviceCounted(1, &count), positions.data(), false, Cut::JoinedWindow, grouped);
    single.declareCpuHandover();
    program.arguments.capacity = 1;
    EXPECT_NO_THROW(single.bind(program, &stream));
    // The layer that keeps one terminal row never serves CPU experts.
    Grid terminal(device, rows, positions.data(), false, Cut::JoinedTerminalWindow, grouped, IndexQueryImage::FloatHeads,
        {kept.data(), positions.data()});
    EXPECT_THROW(terminal.declareCpuHandover(), std::logic_error);
    // Live rows up to the resident grid, and one block for the releases of an empty chunk.
    using llaminar2::cuda_moe_packet::prefillCpuHandoverBlocks;
    static_assert(prefillCpuHandoverBlocks(0, 8) == 1 && prefillCpuHandoverBlocks(1, 8) == 1);
    static_assert(prefillCpuHandoverBlocks(7, 8) == 7 && prefillCpuHandoverBlocks(4096, 8) == 8);
}

/** @test Channel availability changes ownership, never the number of compute grids.
 * Include unequal groups, exact M64 boundaries, all-fit pools and short score slabs. */
TEST(DeepSeekV4PrefillImages, JoinedIndexedCohortContract)
{
    using Grid = cuda::DenseTPPrefillGridControl;
    using Cut = Grid::WoCut;
    int count = 0;
    std::array<int, 512> positions{};
    for (int degree : {2, 3, 5, 7})
    for (int capacity : {1, 8 * degree, 64 * degree - 1, 64 * degree, 512})
    for (int pool : {512, 513})
    for (int slab : {7, 8})
    for (bool peer : {false, true})
    for (int extra : {0, 1})
    {
        const int groups = 4 * degree + extra;
        const Grid::IndexedCohort cohort{8 * groups, groups, degree, capacity, pool, slab, peer};
        const bool exchange = peer && !extra && capacity >= 64 * degree && pool > 512 && slab >= 8;
        ASSERT_EQ(cohort.cut(), exchange ? Cut::JoinedStriped : Cut::JoinedIndexed);
        Grid grid(DeviceId::cuda(0), DeviceRowRange::deviceCounted(capacity, &count), positions.data(), true,
            cohort.cut(), CountedRoutedArithmetic::GroupedBF16, IndexQueryImage::SwizzledE4M3);
        EXPECT_EQ(grid.joinedIngress(), cuda::pre_attention::Ingress::GroupedInterior);
        EXPECT_EQ(grid.exchangesShortlist(), exchange);
    }
}

/** @test The exact FP32-trunk roster must never accept a grouped head, stripe or controller. */
TEST(DeepSeekV4PrefillImages, ExactPreSumRoster)
{
    using Grid = cuda::DenseTPPrefillGridControl;
    using Cut = Grid::WoCut;
    const auto device = DeviceId::cuda(0);
    int count = 0;
    std::array<int, 64> positions{};
    const auto rows = DeviceRowRange::deviceCounted(64, &count);
    constexpr auto exact = CountedRoutedArithmetic::ExactQ8;
    constexpr auto grouped = CountedRoutedArithmetic::GroupedBF16;
    const Grid window(device, rows, positions.data(), false, Cut::JoinedExactWindow, exact);
    const Grid hca(device, rows, positions.data(), false, Cut::JoinedExactDecoded, exact);
    const Grid csa(device, rows, positions.data(), true, Cut::JoinedExactDecoded, exact);
    const Grid portable(device, rows, positions.data(), false, Cut::JoinedOriginal, exact);
    const Grid portableCSA(device, rows, positions.data(), true, Cut::JoinedOriginal, exact);
    const Grid general(device, rows, positions.data(), false, Cut::JoinedHopperGeneral, exact);
    const Grid generalCSA(device, rows, positions.data(), true, Cut::JoinedHopperGeneral, exact);
    using Ingress = cuda::pre_attention::Ingress;
    for (bool selected : {false, true})
    {
        const Grid variable(device, rows, positions.data(), selected, Cut::JoinedHopperVariable, exact);
        EXPECT_EQ(variable.joinedIngress(), Ingress::HopperVariable);
        EXPECT_FALSE(variable.usesOriginalWo());
        EXPECT_FALSE(variable.exchangesShortlist());
        EXPECT_EQ(variable.sparseImage(), SparseQueryImage::FloatHeads);
        EXPECT_EQ(variable.indexerArithmetic(), IndexerArithmetic::Exact);
        const Grid hot(device, rows, positions.data(), selected, Cut::JoinedNativeHot, exact);
        const Grid mixed(device, rows, positions.data(), selected, Cut::JoinedNativeGeneral, exact);
        EXPECT_EQ(hot.joinedIngress(), Ingress::HopperNativeHot);
        EXPECT_EQ(mixed.joinedIngress(), Ingress::HopperNativeGeneral);
        for (const auto *grid : {&hot, &mixed})
        {
            EXPECT_TRUE(grid->usesOriginalWo());
            EXPECT_FALSE(grid->exchangesShortlist());
            EXPECT_EQ(grid->queryImage(), IndexQueryImage::FloatHeads);
            EXPECT_EQ(grid->sparseImage(), SparseQueryImage::FloatHeads);
            EXPECT_EQ(grid->indexerArithmetic(), IndexerArithmetic::Exact);
        }
        for (auto role : {Grid::Role::Ingress, Grid::Role::Attention, Grid::Role::Post})
        {
            EXPECT_NE(hot.captureSignature(role), mixed.captureSignature(role));
            EXPECT_NE(variable.captureSignature(role), hot.captureSignature(role));
            EXPECT_NE(variable.captureSignature(role), mixed.captureSignature(role));
            for (const auto *grid : {&portable, &portableCSA, &window, &hca, &csa, &general, &generalCSA})
            {
                EXPECT_NE(variable.captureSignature(role), grid->captureSignature(role));
                EXPECT_NE(hot.captureSignature(role), grid->captureSignature(role));
                EXPECT_NE(mixed.captureSignature(role), grid->captureSignature(role));
            }
        }
        // Grouped native Wo keeps the attention and sum FP32, not the
        // residual. Only its selected variant uses the local FP8 scorer.
        const auto image = selected ? IndexQueryImage::SwizzledE4M3 : IndexQueryImage::FloatHeads;
        const Grid native(device, rows, positions.data(), selected, Cut::JoinedNativeGrouped, grouped, image);
        EXPECT_EQ(native.joinedIngress(), Ingress::HopperNativeGrouped);
        EXPECT_TRUE(native.usesOriginalWo());
        EXPECT_FALSE(native.exchangesShortlist());
        EXPECT_EQ(native.queryImage(), image);
        EXPECT_EQ(native.sparseImage(), SparseQueryImage::FloatHeads);
        EXPECT_EQ(native.indexerArithmetic(), selected ? IndexerArithmetic::HopperDirectQuery : IndexerArithmetic::Exact);
        const Grid split(device, rows, positions.data(), selected, Cut::JoinedDecoded, grouped, image);
        for (auto role : {Grid::Role::Ingress, Grid::Role::Attention, Grid::Role::Post})
            for (const auto *other : {&split, &hot, &mixed})
                EXPECT_NE(native.captureSignature(role), other->captureSignature(role));
        EXPECT_THROW(Grid(device, rows, positions.data(), selected, Cut::JoinedNativeGrouped, exact), std::invalid_argument);
        EXPECT_THROW(Grid(device, rows, positions.data(), selected, Cut::JoinedNativeGrouped, grouped,
            selected ? IndexQueryImage::FloatHeads : IndexQueryImage::SwizzledE4M3), std::invalid_argument);
        for (auto cut : {Cut::JoinedNativeHot, Cut::JoinedNativeGeneral, Cut::JoinedHopperVariable})
        {
            EXPECT_THROW(Grid(device, rows, positions.data(), selected, cut, grouped), std::invalid_argument);
            EXPECT_THROW(Grid(device, rows, positions.data(), selected, cut, exact,
                IndexQueryImage::SwizzledE4M3), std::invalid_argument);
        }
    }
    for (const auto *grid : {&general, &generalCSA})
    {
        EXPECT_EQ(grid->joinedIngress(), cuda::pre_attention::Ingress::HopperGeneral);
        EXPECT_FALSE(grid->usesOriginalWo());
        EXPECT_FALSE(grid->exchangesShortlist());
        EXPECT_EQ(grid->queryImage(), IndexQueryImage::FloatHeads);
        EXPECT_EQ(grid->sparseImage(), SparseQueryImage::FloatHeads);
        EXPECT_EQ(grid->indexerArithmetic(), IndexerArithmetic::Exact);
    }
    EXPECT_THROW(Grid(device, rows, positions.data(), false, Cut::JoinedHopperGeneral, grouped), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), true, Cut::JoinedHopperGeneral, exact,
        IndexQueryImage::SwizzledE4M3), std::invalid_argument);
    for (const auto *grid : {&portable, &portableCSA})
    {
        EXPECT_EQ(grid->joinedIngress(), cuda::pre_attention::Ingress::Original);
        EXPECT_TRUE(grid->usesOriginalWo());
        EXPECT_FALSE(grid->exchangesShortlist());
        EXPECT_EQ(grid->queryImage(), IndexQueryImage::FloatHeads);
        EXPECT_EQ(grid->sparseImage(), SparseQueryImage::FloatHeads);
        EXPECT_EQ(grid->indexerArithmetic(), IndexerArithmetic::Exact);
    }
    EXPECT_THROW(Grid(device, rows, positions.data(), false, Cut::JoinedOriginal, grouped), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), true, Cut::JoinedOriginal, exact,
        IndexQueryImage::SwizzledE4M3), std::invalid_argument);
    for (const auto *grid : {&window, &hca, &csa})
    {
        EXPECT_EQ(grid->joinedIngress(), cuda::pre_attention::Ingress::Exact);
        EXPECT_FALSE(grid->exchangesShortlist());
        EXPECT_EQ(grid->sparseImage(), SparseQueryImage::FloatHeads);
        EXPECT_EQ(grid->queryImage(), IndexQueryImage::FloatHeads);
        EXPECT_EQ(grid->indexerArithmetic(), IndexerArithmetic::Exact);
    }
    for (auto role : {Grid::Role::Ingress, Grid::Role::Attention, Grid::Role::Post})
    {
        EXPECT_NE(window.captureSignature(role), hca.captureSignature(role));
        EXPECT_NE(hca.captureSignature(role), csa.captureSignature(role));
        EXPECT_NE(portable.captureSignature(role), portableCSA.captureSignature(role));
        EXPECT_NE(portable.captureSignature(role), window.captureSignature(role));
        EXPECT_NE(portableCSA.captureSignature(role), csa.captureSignature(role));
        EXPECT_NE(general.captureSignature(role), generalCSA.captureSignature(role));
        EXPECT_NE(general.captureSignature(role), window.captureSignature(role));
        EXPECT_NE(general.captureSignature(role), hca.captureSignature(role));
        EXPECT_NE(generalCSA.captureSignature(role), csa.captureSignature(role));
        EXPECT_NE(generalCSA.captureSignature(role), portableCSA.captureSignature(role));
    }
    EXPECT_THROW(Grid(device, rows, positions.data(), true, Cut::JoinedExactWindow, exact), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), false, Cut::JoinedExactDecoded, grouped), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), true, Cut::JoinedExactDecoded, exact,
        IndexQueryImage::SwizzledE4M3), std::invalid_argument);
    EXPECT_THROW(Grid(device, rows, positions.data(), true, Cut::JoinedStriped, exact,
        IndexQueryImage::SwizzledE4M3), std::invalid_argument);
}
#endif

/** @test The carry tensors stay FP32 for both key encodings. Their extents alone cannot identify the pool ABI. */
TEST(DeepSeekV4PrefillImages, CompressorCaptureIdentifiesIndexerStorage)
{
    constexpr int width = 128;
    INT32Tensor positions({1});
    FP32Tensor kv({1, 2 * width}), score({1, 2 * width}), ape({4, 2 * width});
    FP32Tensor ringKV({8, 2 * width}), ringScore({8, 2 * width});
    const auto signature = [&](IndexerStorage storage) {
        using Stage = DeepSeekV4PrimitiveStage;
        Stage stage(Stage::Params{
            .device_id = DeviceId::cpu(), .rows = StageRows{1, std::nullopt},
            .operation = Stage::CompressorStore{
                CompressorGeometry{4, width, 16, CompressedStream::Indexer, 0, storage},
                IntInput{IntBinding{positions, BufferId::REQUEST_POSITION_IDS}},
                FloatBinding{kv, BufferId::DSV4_IDX_KV}, FloatBinding{score, BufferId::DSV4_IDX_SCORE},
                ImmutableWeightBinding{ape}, FloatBinding{ringKV, BufferId::DSV4_IDX_RING_KV},
                FloatBinding{ringScore, BufferId::DSV4_IDX_RING_SCORE}}});
        return stage.graphCaptureVariantSignature();
    };
    const auto original = signature(IndexerStorage::MXFP4);
    EXPECT_NE(original, signature(IndexerStorage::HopperE4M3));
    EXPECT_EQ(original, signature(IndexerStorage::MXFP4));
}

/** @test Change one producer role at a time. Never interpret stale bytes as a type marker. */
TEST(DeepSeekV4PrefillImages, QueryProducerAndConsumerContract)
{
    using Image = IndexQueryImage;
    using Weight = HopperIngressWeight;
    HopperIngressPlan::Formats formats{};
    formats.fill(Weight::BF16);
    formats[static_cast<unsigned>(HopperIngressRole::HCMixer)] = Weight::FP32;
    for (auto family : {CountedRoutedArithmetic::GroupedBF16, CountedRoutedArithmetic::ExactQ8})
    {
        const bool direct = prefillIndexerArithmetic(family) == IndexerArithmetic::HopperDirectQuery;
        for (auto key : {0x100ull, 0x200ull})
        {
            EXPECT_NE(mixIndexQueryImage(key, Image::FloatHeads), mixIndexQueryImage(key, Image::SwizzledE4M3));
            EXPECT_EQ(key, mixIndexQueryImage(key, Image::FloatHeads));
        }
        EXPECT_NO_THROW(validateIndexQueryImage(Image::FloatHeads, direct));
        if (direct) { EXPECT_NO_THROW(validateIndexQueryImage(Image::SwizzledE4M3, direct)); }
        else { EXPECT_THROW(validateIndexQueryImage(Image::SwizzledE4M3, direct), std::invalid_argument); }
        EXPECT_THROW(validateIndexQueryImage(static_cast<Image>(255), direct), std::invalid_argument);
        for (unsigned i = 0; i < formats.size(); ++i)
            for (auto w : {Weight::BF16, Weight::FP32, Weight::FP16, Weight::Packed})
            {
                auto f = formats;
                f[i] = w;
                const auto plan = HopperIngressPlan::resolve(f);
                const auto image = indexQueryImage(direct, plan.kernel() == HopperIngressKernel::HotBF16);
                EXPECT_EQ(image, direct && w == *formats[i] ? Image::SwizzledE4M3 : Image::FloatHeads);
            }
        for (bool compressed : {false, true})
            for (int heads : {1, 8, 16, 24, 32, 64})
                for (int width : {128, 512})
                    for (int rope : {32, 64})
                        EXPECT_EQ(sparseQueryImage(direct, compressed, heads, width, rope) == SparseQueryImage::TransposedBF16,
                            direct && compressed && heads == 32 && width == 512 && rope == 64);
    }
}

/** @test Every E8M0 byte in both the eight-block reader and its tail.
 * Sign-only codes cannot turn a zero block into a rejected weight. */
TEST(DeepSeekV4PrefillImages, ExactRoutedExponentAndChunkPolicy)
{
    constexpr std::size_t stride = mxfp4::kSourceBlockBytes;
    std::array<std::uint8_t, 19 * stride> source{};
    source.fill(0x88);
    for (unsigned e = 0; e < 256; ++e)
        for (std::size_t at = 0; at < source.size(); at += stride)
        {
            source[at] = static_cast<std::uint8_t>(e);
            EXPECT_EQ(mxfp4::E4M3Operand::firstRejected(source.data(), source.size()), source.size());
            source[at + stride - 1] = 0x18;
            EXPECT_EQ(mxfp4::E4M3Operand::firstRejected(source.data(), source.size()),
                      e >= 117 && e <= 128 ? source.size() : at);
            source[at + stride - 1] = 0x88;
        }
    WeightJob a{.name = "first", .host_raw_data = source.data(), .raw_bytes = stride,
                .format = RepackFormat::MXFP4, .N = 1, .K = 32};
    auto b = a;
    b.name = "second";
    b.host_raw_data = source.data() + stride;
    b.mxfp4_operand = MXFP4Operand::ExactE4M3;
    const std::vector<const void *> owners{source.data(), source.data()};
    EXPECT_EQ(coalesceContiguousWeightJobs({a, b}, owners).size(), 2u);
    a.mxfp4_operand = b.mxfp4_operand;
    const auto runs = coalesceContiguousWeightJobs({a, b}, owners);
    ASSERT_EQ(runs.size(), 1u);
    EXPECT_EQ(runs.front().job.mxfp4_operand, MXFP4Operand::ExactE4M3);
    a.format = RepackFormat::RAW_FP;
    EXPECT_THROW(a.validateSource(), std::invalid_argument);
}

/** @test Every code is visited exactly once and the per-head scales occupy only the next 256 bytes. */
TEST(DeepSeekV4PrefillImages, SwizzleBijectionAndScaleExtent)
{
    using Slot = IndexQuerySlot;
    std::array<unsigned char, Slot::strideBytes> row{};
    for (unsigned head = 0; head < Slot::heads; ++head)
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned plane = 0; plane < 4; ++plane)
                ++row.at(head * Slot::width + ((lane + 32 * plane) ^ ((head & 7u) << 4)));
    for (unsigned i = 0; i < Slot::codeBytes; ++i) ASSERT_EQ(row[i], 1);
    for (unsigned i = Slot::scaleOffset; i < Slot::payloadBytes; ++i) ASSERT_EQ(row[i], 0);
    EXPECT_EQ(Slot::payloadBytes, 8448u);
    EXPECT_EQ(Slot::strideBytes, 32768u);
}

/** @test Check a 4096-row transfer boundary, both signs including negative zero, dirty replay and strict rejection. */
TEST(DeepSeekV4PrefillImages, BoundedLosslessProjectionWeightReplay)
{
    using Layout = ProjectionFP8Layout;
    for (const auto &[n, width] : {std::pair{256u, 1024u}, {4352u, 1024u}, {512u, 4096u}, {1152u, 4096u}})
    {
        const Layout layout(n, width);
        const auto plane = layout.plane();
        ASSERT_EQ(std::size_t(layout.records()) * layout.recordBytes, plane.bytes());
        std::vector<std::uint16_t> input(plane.codes), scratch(std::size_t(std::min(n, layout.packRows())) * width);
        std::vector<std::uint8_t> expected(plane.bytes()), output(plane.bytes());
        for (unsigned r = 0; r < n; ++r)
            for (unsigned k = 0; k < width; ++k)
            {
                const auto idx = std::size_t(r) * width + k;
                const auto scale = std::size_t(r / 128) * (width / 128) + k / 128;
                const auto exponent = static_cast<std::uint8_t>(111 + scale % 32);
                const auto code = static_cast<std::uint8_t>(((k % 128) % 127) | ((r & 1u) << 7));
                const float value = SharedFP8WeightEncoding::decode(code, exponent);
                input[idx] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
                expected[idx] = code;
                expected[plane.codes + scale] = exponent;
            }
        std::size_t consumed = 0;
        auto read = [&](size_t offset, std::span<std::byte> bytes) {
            ASSERT_EQ(offset, consumed);
            ASSERT_LE(offset + bytes.size(), input.size() * 2);
            ASSERT_LE(bytes.size(), scratch.size() * 2);
            ASSERT_EQ(bytes.size() % (128 * width * 2), 0u);
            std::memcpy(bytes.data(), reinterpret_cast<const std::byte *>(input.data()) + offset, bytes.size());
            consumed += bytes.size();
        };
        for (auto poison : {0x39, 0xc0})
        {
            consumed = 0;
            std::fill(output.begin(), output.end(), poison);
            std::fill(scratch.begin(), scratch.end(), 0x7fff);
            packProjectionFP8(layout, scratch, output, read);
            ASSERT_EQ(consumed, input.size() * 2);
            ASSERT_EQ(output, expected);
        }
        EXPECT_THROW(packProjectionFP8(layout, std::span(scratch).subspan(1), output, read), std::invalid_argument);
        EXPECT_THROW(packProjectionFP8(layout, scratch, std::span(output).subspan(1), read), std::invalid_argument);
        for (auto invalid : {0x3f81u, 0x7fc0u, 0xff80u})
        {
            consumed = 0;
            input.back() = invalid;
            EXPECT_THROW(packProjectionFP8(layout, scratch, output, read), std::invalid_argument);
        }
    }
}

/** @test Charge exactly one plane per original shard, not per alias or decode binding. */
TEST(DeepSeekV4PrefillImages, ProjectionPlaneIdentityAndGeometry)
{
    using I = ProjectionFP8Identity;
    using Q = ProjectionFP8Layout;
    EXPECT_EQ(I::parse("blk.42.attn_q_b.weight"), (I{42, ProjectionFP8Role::QueryB}));
    EXPECT_EQ(I::parse("blk.0.indexer.attn_q_b.weight"), (I{0, ProjectionFP8Role::IndexQueryB}));
    EXPECT_EQ(I::parse("blk.7.attn_q_a.weight"), (I{7, ProjectionFP8Role::QueryA}));
    EXPECT_EQ(I::parse("blk.7.attn_kv.weight"), (I{7, ProjectionFP8Role::RawKV}));
    EXPECT_EQ(I::parse("blk.7.attn_output_a.weight"), (I{7, ProjectionFP8Role::OutputA}));
    EXPECT_EQ(I::parse("blk.7.attn_output_b.weight"), (I{7, ProjectionFP8Role::OutputB}));
    // These are BF16 in the checkpoint: their mantissas use all seven bits.
    for (auto name : {"blk.7.attn_compressor_kv.weight", "blk.7.attn_compressor_gate.weight", "blk.7.indexer_compressor_kv.weight",
                      "blk.7.indexer.proj.weight", "blk.7.ffn_gate_inp.weight", "output.weight"})
        EXPECT_FALSE(I::parse(name)) << name;
    for (auto name : {"attn_q_b.weight", "blk.09.attn_q_b.weight", "blk.-1.attn_q_b.weight", "blk..attn_q_b.weight",
                      "blk.-0.attn_q_b.weight", "blk.-00.indexer.attn_q_b.weight", "blk.2147483648.attn_q_b.weight",
                      "blk.1.nextn.attn_q_b.weight", "blk.42.attn_q_a.bias", "blk.42.attn_q_b.weight.2", "blk.1.indexer_q_b.weight"})
        EXPECT_FALSE(I::parse(name));
    for (auto n : {0u, 128u, 257u, 0xffffff00u}) EXPECT_THROW((void)Q(n, 1024), std::invalid_argument);
    for (auto width : {0u, 64u, 1000u, 3072u, 65536u}) EXPECT_THROW((void)Q(16384, width), std::invalid_argument) << width;
    EXPECT_EQ(43 * Q(16384, 1024).plane().bytes() + 21 * Q(8192, 1024).plane().bytes(), 897635840u);
    // One card of two: query A, raw row, both output projections. Prefill keeps its BF16 operands of these four.
    EXPECT_EQ(43 * (Q(1024, 4096).plane().bytes() + Q(512, 4096).plane().bytes() + 2 * Q(4096, 4096).plane().bytes()), 1713373184u + 43u * 2432u);
    EXPECT_TRUE(Q(16384, 1024).queryPanels());
    EXPECT_FALSE(Q(4096, 4096).queryPanels()) << "the counted query wave reads tiles of 256 x 1024";
}

/** @test Bound every submitted block by a real live HC vector or shared Down tile.
 * Replay the same resident cap at large, partial, one and zero rows. The last
 * warp of a terminal fold has 32 four-column lanes, just like the HC writer.
 */
TEST(DeepSeekV4PrefillImages, LiveGroupedPostGrid)
{
    for (unsigned resident : {1u, 13u, 16u, 17u, 80u, 132u, 171u, 192u})
        for (unsigned rows : {16384u, 193u, 192u, 65u, 64u, 50u, 49u, 8u, 7u, 6u, 1u, 0u, 12288u})
        {
            const auto blocks = groupedPostLiveBlocks(rows, resident);
            const auto vectorTasks = rows * 1024u;
            const auto sharedTiles = (rows + 191u) / 192u * 16u;
            const auto vectorBlocks = (vectorTasks + 383u) / 384u;
            ASSERT_EQ(blocks, std::min(resident, std::max(vectorBlocks, sharedTiles)));
            for (unsigned b = 0; b < blocks; ++b)
                ASSERT_TRUE(b * 384u < vectorTasks || b < sharedTiles);
        }
}

/** @test Local M64 index projections cover only competitive rows, including a one-row tail. */
TEST(DeepSeekV4PrefillImages, LocalIndexProjectionTiles)
{
    for (unsigned start : {0u, 1539u, 1986u, 2047u, 2050u, 2051u, 1048064u})
    for (unsigned live = 0; live <= 512; ++live)
    {
        const auto local = ShortlistStripe::localQueries(start, live);
        ASSERT_EQ(local.sent, 0u);
        unsigned row = 0;
        while (row < live && (start + row + 1) / 4 <= 512) ++row;
        ASSERT_EQ(local.skipped, row);
        for (unsigned tile = 0; tile < local.local; tile += 64)
        {
            ASSERT_EQ(local.query(tile), row);
            row += std::min(64u, live - row);
        }
        ASSERT_EQ(row, live);
        ASSERT_EQ(local.local, live - local.skipped);
    }
}

/** @test A late partial pass must not round to zero. The four-query joined
 * subtiles and the original eight-query tiles must cover the same score rows. */
TEST(DeepSeekV4PrefillImages, StripedShortlistPartialPass)
{
    constexpr unsigned pool = 262144, capacity = 16384, start = 1048576 - capacity;
    for (unsigned live : {capacity, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 0u, 127u, 128u, 129u, 513u})
        for (unsigned slab : {8u, 15u, 64u})
        {
            const auto pass = CountedIndexerPass::forChunk(start, live, 4, 512, pool, slab);
            for (unsigned rank = 0; rank < 3; ++rank)
            {
                const auto stripe = ShortlistStripe::make(3, rank, capacity, start, live);
                const auto batch = stripedBatch(stripe, pass.rows);
                ASSERT_EQ(batch != 0, live != 0);
                ASSERT_LE(batch, pass.rows);
                if (live <= 8) ASSERT_EQ(batch, live);
                for (unsigned base = 0; base < stripe.local; base += batch)
                {
                    const unsigned count = std::min(batch, stripe.local - base);
                    ASSERT_LE(std::size_t(count) * pass.pitch, std::size_t(slab) * pool);
                    for (unsigned i = 0; i < count; ++i)
                        for (unsigned tile : {4u, 8u})
                            ASSERT_EQ(stripe.query(base + i), stripe.query(base + i - i % tile) + i % tile);
                }
            }
        }
}

/** @test Independent resident widths must use identical progress lanes and
 * fill only complete rank-major packet prefixes, even after a larger replay. */
TEST(DeepSeekV4PrefillImages, PeerPrefixPacketOwnership)
{
    constexpr unsigned capacity = 4097, lanes = 17;
    for (unsigned degree : {2u, 3u, 7u})
    {
        const auto layout = PeerPushLayout::create(lanes * 1024, degree, lanes);
        for (unsigned live : {capacity, 0u, 1u, 64u * degree - 1, 64u * degree, 64u * degree + 1})
        {
            const auto s = ShortlistStripe::make(degree, 0, capacity, 2051, live);
            const PeerPushPrefix work{s.sent / 2u, s.stride, lanes};
            ASSERT_EQ(work.payload(degree), std::size_t(s.sent) * 512 * sizeof(int) * (degree - 1));
            ASSERT_EQ(work.metadata(degree), std::size_t(s.sent / 2) * 8 * (degree - 1));
            for (unsigned rank = 0; rank < degree; ++rank)
            {
                const unsigned grid = rank ? 11 : 32;
                std::vector<unsigned> writes(work.chunks);
                for (unsigned block = 0; block < grid; ++block)
                    for (unsigned lane = block; lane < work.usedLanes(); lane += grid)
                    {
                        ASSERT_EQ(work.flag(rank, lane) * 8, (rank * lanes + lane) * 64);
                        for (unsigned k = lane; k < work.chunks; k += lanes)
                        {
                            ++writes[k];
                            ASSERT_EQ(work.destination(rank, k, 0), (rank * s.stride + 2 * k) * 128u);
                            ASSERT_EQ(work.destination(rank, k, 255), work.destination(rank, k, 0) + 255);
                            for (unsigned slot : {0u, 1u})
                            {
                                const auto offset = work.packet(slot, degree, rank, lane, 255);
                                ASSERT_EQ(offset, ((slot * degree + rank) * lanes + lane) * 256u + 255);
                                ASSERT_LT(offset * 16, layout.inboxBytes());
                            }
                        }
                    }
                ASSERT_EQ(std::count(writes.begin(), writes.end(), 1u), work.chunks);
            }
        }
    }
}

/** @test Cross the first competitive row, full wire stripes and the replicated suffix on dirty large-to-small replay. */
TEST(DeepSeekV4PrefillImages, RankStridedShortlistOwnership)
{
    using Stripe = ShortlistStripe;
    constexpr unsigned capacity = 4097, top = 512;
    std::vector<int> send(capacity * top, -1), receive(capacity * top, -1);
    int epoch = 0;
    for (unsigned degree : {2, 3, 4, 5, 7, 8, 17, 32})
        for (unsigned start : {0, 2049, 2051, 50000})
            for (unsigned live : {capacity, 1u, 0u, 2051u, 2052u, degree * 64 - 1, degree * 64, degree * 64 + 1, 257u})
            {
                ++epoch;
                const unsigned skip = std::min(live, start >= 2051 ? 0u : 2051 - start);
                const unsigned sharedRows = (live - skip) / (degree * 64) * degree * 64;
                std::vector<unsigned> seen(live);
                for (unsigned rank = 0; rank < degree; ++rank)
                {
                    const auto stripe = Stripe::make(degree, rank, capacity, start, live);
                    ASSERT_EQ(stripe.skipped, skip);
                    ASSERT_EQ(stripe.sent * degree, sharedRows);
                    ASSERT_LE(stripe.sent, stripe.stride);
                    ASSERT_LE(stripe.local, capacity);
                    for (unsigned i = 0; i < stripe.local; ++i)
                    {
                        const unsigned row = stripe.query(i);
                        ASSERT_LT(row, live);
                        ASSERT_GT((start + row + 1) / 4, top);
                        ASSERT_EQ(row, stripe.query(i - i % 64) + i % 64);
                        ++seen[row];
                        send[i * top] = static_cast<int>(epoch * capacity + row);
                        if (i < stripe.sent)
                        {
                            ASSERT_EQ(rank * stripe.stride + i, stripe.gathered(row));
                            receive[(rank * stripe.stride + i) * top] = send[i * top];
                        }
                    }
                }
                const auto stripe = Stripe::make(degree, 0, capacity, start, live);
                std::fill_n(send.begin(), stripe.sent * top, -1);
                for (unsigned row = 0; row < live; ++row)
                {
                    const auto *ids = stripe.ids(row, send.data(), receive.data());
                    if (row < skip)
                    {
                        ASSERT_EQ(ids, nullptr);
                        ASSERT_EQ(seen[row], 0u);
                    }
                    else
                    {
                        ASSERT_NE(ids, nullptr);
                        ASSERT_EQ(*ids, static_cast<int>(epoch * capacity + row));
                        ASSERT_EQ(seen[row], row - skip < sharedRows ? 1u : degree);
                    }
                }
            }
}
}
