/** @file DeepSeekV4HeadIngressReplay.inc
 * @brief Compare a single captured terminal grid to the original separate FFN,
 * FP32 head mixer and final normalization. Poison inactive rows on every pass.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4HeadIngress.h"
#include "backends/cuda/CUDAHardwareMetadata.h"

namespace
{
TEST_F(DeepSeekV4CUDAKernels, HeadIngressReplay)
{
    for (auto role : {HeadReplay::Original, HeadReplay::MappedRoot, HeadReplay::MappedReceiver})
        replayHeadIngress(role);
    // The width of the model: a fixed decode row and the fixed rows of a grouped forward take the form for 32 workers per row.
    replayHeadIngress(HeadReplay::Original, 4096);
    // The other half of the FFN arrives as packets, in the form for 32 workers and in the general program.
    replayHeadIngress(HeadReplay::InlineSum, 4096);
}

/** @brief Compare both publication roles to the separate, already-summed
 * reference. Single-device tests seed the other endpoint's epoch explicitly;
 * the peer suite exchanges actual FP32 values over the admitted communicator. */
void DeepSeekV4CUDAKernels::replayHeadIngress(HeadReplay transport, int width)
{
    namespace ll = llaminar2;
    namespace backend = llaminar2::deepseek4::cuda;
    using Projection = llaminar2::cuda::FloatingDecodeProjection;
    llaminar2::initializeCUDAHardwareMetadata();
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    constexpr int copies = 4, capacity = 7;
    const int stride = copies * width;
    constexpr float poison = -423.125f;
    DeviceBuffer<int> live(1), length(1);
    DeviceBuffer<float> trunk(capacity * stride), shared(capacity * width), routes(shared.count), combined(shared.count),
        post(capacity * copies), comb(capacity * copies * copies), mixes(post.count), output(shared.count),
        scale(1), base(copies), gain(width), matrix(stride * copies);
    DeviceBuffer<const float *> aRefs(1), bRefs(1);
    DeviceBuffer<float *> cRefs(1);
    const auto stage = [&]<class T>(DeviceBuffer<T> &buffer, const std::vector<T> &v) {
        ASSERT_EQ(buffer.count, v.size());
        upload(buffer, v);
        CUDA_OK(cudaStreamSynchronize(stream_));
    };
    const auto seed = randomVector(trunk.count, 920, 0.125f);
    auto sums = randomVector(shared.count, 921, 0.25f);
    const auto contributions = randomVector(routes.count, 922, 0.125f);
    stage(shared, sums);
    stage(routes, contributions);
    for (std::size_t i = 0; i < sums.size(); ++i) sums[i] += contributions[i];
    stage(combined, sums);
    stage(matrix, randomVector(matrix.count, 923, 0.125f));
    stage(post, randomVector(post.count, 924, 0.5f));
    stage(comb, randomVector(comb.count, 925, 0.25f));
    stage(base, randomVector(base.count, 926, 0.1f));
    stage(scale, std::vector<float>{0.25f});
    stage(gain, std::vector<float>(width, 1.125f));
    const auto reset = [&] {
        stage(trunk, seed);
        stage(mixes, std::vector<float>(mixes.count, poison));
        stage(output, std::vector<float>(output.count, poison));
    };
    const auto snapshot = [&] {
        std::vector<float> bytes = download(trunk);
        for (auto *b : {&mixes, &output})
        {
            const auto v = download(*b);
            bytes.insert(bytes.end(), v.begin(), v.end());
        }
        return bytes;
    };
    const bool direct = transport == HeadReplay::Direct, inlineRoute = transport != HeadReplay::Original && transport != HeadReplay::InlineSum;
    const bool packets = transport == HeadReplay::InlineSum;
    SCOPED_TRACE(static_cast<int>(transport));
    DeviceBuffer<float> slots(2 * routes.count), weights(2 * capacity), wire(routes.count);
    DeviceBuffer<int> owners(weights.count);
    DeviceBuffer<unsigned long long> traffic(2);
    DeviceBuffer<ll::MoENodeLocalDensePublicationControl> control(1);
    DeviceBuffer<ll::MoENodeLocalDensePublicationPeer> peer(1);
    enum class Mode { Decode, Rows, Tail, Compact, All };
    for (const auto mode : {Mode::Decode, Mode::Rows, Mode::Tail, Mode::Compact, Mode::All})
    for (bool mapped : {false, true})
    {
        if (inlineRoute && !mapped) continue;
        if (packets && mode != Mode::Decode) continue;
        // With packets the second pass moves the mixer off its 16-byte boundary, which only the general program accepts.
        const bool shifted = packets && mapped;
        DeviceBuffer<float> moved(matrix.count + 1);
        std::optional<ScriptedPeer> other;
        if (packets)
        {
            std::vector<float> weightsBehind{poison};
            const auto original = download(matrix);
            weightsBehind.insert(weightsBehind.end(), original.begin(), original.end());
            stage(moved, weightsBehind);
            other.emplace(mapped ? 1 : 0, stream_);
        }
        SCOPED_TRACE(static_cast<int>(mode));
        SCOPED_TRACE(mapped);
        const bool grouped = mode == Mode::Rows, fixed = mode == Mode::Decode || grouped, compact = mode == Mode::Compact;
        const int cap = grouped ? 6 : fixed || mode == Mode::Tail ? 1 : capacity;
        const bool taped = grouped && mapped; // The capture for DSpark, in the second of two layers.
        DeviceBuffer<float> tape(std::size_t(cap) * 2u * width);
        const RowExtent extent{cap, fixed ? nullptr : live.data};
        backend::HeadIngressBinding binding{
            .rows = fixed ? llaminar2::DeviceRowRange::fullyActive(cap) : llaminar2::DeviceRowRange::deviceCounted(cap, live.data),
            .prior = {{extent, copies, width, mapped ? shared.data : combined.data, post.data, comb.data, trunk.data,
                trunk.data}, mapped ? routes.data : nullptr},
            .mixer = {Projection{Projection::Encoding::FP32, shifted ? moved.data + 1 : matrix.data, copies, stride}, mixes.data, copies},
            .read = {.extent = compact ? RowExtent{1, nullptr} : extent, .hc = copies, .hidden = width, .head = true,
                .trunk = trunk.data, .mixes = mixes.data, .scale = scale.data, .base = base.data, .gain = gain.data,
                .output = output.data}, .selectedLength = compact ? length.data : nullptr};
        if (taped) binding.tape = backend::DSparkHCTape{.bank = {tape.data, tape.count}, .retainedRows = cap, .layers = 2, .ordinal = 1};
        if (packets)
        {
            binding.prior.write.block = shared.data;
            binding.prior.routed = nullptr;
            binding.prior.sum = other->binding();
        }
        const int root = fixed ? 0 : 1;
        const bool producer = direct ? ordinal == root : transport == HeadReplay::MappedRoot;
        if (inlineRoute)
        {
            binding.prior.routed = nullptr;
            auto &b = binding.prior.cohort;
            b.root = root;
            b.topK = 2;
            b.traffic = traffic.data;
            if (producer)
            {
                b.slots = slots.data;
                b.owners = {owners.data, 2u * capacity};
                b.weights = weights.data;
            }
            if (direct)
            {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
                ASSERT_TRUE(peer_ && peer_->tp.exportPeerPushBinding(peer_->participant, b.direct));
                ASSERT_EQ(b.direct.rank, ordinal);
#else
                FAIL() << "Direct replay requires the peer fixture";
#endif
            }
            else
            {
                using Role = ll::MoENodeLocalDensePublicationRole;
                b.mapped = {.control = control.data, .peers = peer.data, .local_peer = producer ? nullptr : peer.data,
                    .payload = wire.data, .participant_id = producer ? root : 1 - root, .root_participant = root,
                    .peer_count = 1, .element_capacity = wire.count,
                    .role = producer ? Role::RootProducer : Role::PeerConsumer};
            }
        }
        const auto prepare = [&](const auto &b) { return backend::HeadIngressProgram::prepare(device, b, 7,
            llaminar2::NativeCoResidencyReservation::none()); };
        auto bad = binding;
        bad.prior.write.extent.liveRows = length.data;
        EXPECT_THROW((void)prepare(bad), std::invalid_argument);
        bad = binding;
        bad.prior.routed = trunk.data;
        EXPECT_THROW((void)prepare(bad), std::invalid_argument);
        if (!fixed)
        {
            bad = binding;
            bad.rows = llaminar2::DeviceRowRange::deviceCounted(cap + 1, live.data).slice(1, cap);
            EXPECT_THROW((void)prepare(bad), std::invalid_argument);
        }
        auto program = prepare(binding);
        EXPECT_EQ(program.spreadsOneRow(), fixed && width == 4096 && !shifted);
        EXPECT_THROW(program.record(nullptr, 7), std::invalid_argument);
        EXPECT_THROW(program.record(stream_, 8), std::invalid_argument);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        program.record(stream_, 7);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), fixed ? 0u : 1u);
        ASSERT_EQ(graph.computeNodeCount(), fixed ? 1u : 2u);
        std::uint64_t epoch = 0;
        for (int rows : grouped ? std::vector<int>{cap, cap} : std::vector<int>{cap, 1, fixed ? 1 : 0, std::min(cap, 3), cap})
        {
            SCOPED_TRACE(rows);
            stage(live, std::vector<int>{rows});
            // Do not let an erroneous live-1 selector agree with the oracle on every pass.
            const int selected = compact && rows == 3 ? 2 : rows;
            stage(length, std::vector<int>{selected});
            reset();
            if (rows)
            {
                auto write = binding.prior.write;
                write.block = combined.data;
                write.extent = {rows, nullptr};
                gpu_->hcWrite(write, stream_);
                auto read = binding.read;
                read.extent = {compact ? 1 : rows, nullptr};
                if (compact) read.trunk += (selected - 1) * stride;
                const float *a[]{read.trunk}, *b[]{matrix.data};
                float *c[]{mixes.data};
                ASSERT_TRUE(cudaFp32_stage_batched_projection_pointers(aRefs.data, bRefs.data, cRefs.data,
                    a, b, c, 1, ordinal, stream_));
                ASSERT_TRUE(cudaFp32_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
                    read.extent.rows, copies, stride, 1, ordinal, stream_));
                gpu_->hcRead(read, stream_);
                CUDA_OK(cudaStreamSynchronize(stream_));
            }
            const auto expected = snapshot();
            reset();
            if (inlineRoute)
            {
                // Swap GPU/CPU ownership on every replay. The GPU slot is
                // unweighted, the CPU slot is preweighted with a poison factor.
                std::vector<float> raw(slots.count, poison), factors(weights.count, poison);
                std::vector<int> assignment(owners.count, -1);
                for (int r = 0; r < rows; ++r)
                {
                    const unsigned gpu = 2 * r + ((epoch + r) & 1u);
                    assignment[gpu] = root;
                    factors[gpu] = 0.5f;
                    for (int c = 0; c < width; ++c)
                    {
                        const float value = contributions[r * width + c];
                        raw[gpu * width + c] = value;
                        raw[(gpu ^ 1u) * width + c] = 0.5f * value;
                    }
                }
                stage(slots, raw); stage(weights, factors); stage(owners, assignment);
                stage(traffic, std::vector<unsigned long long>(2));
                if (!direct)
                {
                    ll::MoENodeLocalDensePublicationControl c{};
                    c.d_model = width; c.element_capacity = wire.count; c.peer_count = 1;
                    c.produced_epoch = epoch + (!producer && rows != 0);
                    ll::MoENodeLocalDensePublicationPeer p{};
                    p.participant_id = 1 - root; p.consumed_epoch = epoch;
                    stage(control, std::vector{c}); stage(peer, std::vector{p});
                    stage(wire, producer ? std::vector<float>(wire.count, poison) : contributions);
                }
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
                else
                {
                    peer_->ready.arrive_and_wait();
                    ASSERT_FALSE(peer_->tp.isAbortRequested());
                }
#endif
                epoch += rows != 0;
            }
            if (taped) stage(tape, std::vector<float>(tape.count, poison));
            if (packets) other->deliver({contributions.begin(), contributions.begin() + width});
            ASSERT_TRUE(graph.launch());
            if (packets) ASSERT_TRUE(other->retired());
            const auto actual = snapshot();
            if (taped)
            {
                std::vector<float> means(tape.count, poison);
                for (int r = 0; r < cap; ++r)
                    for (int c = 0; c < width; ++c)
                    {
                        const float *const y = expected.data() + std::size_t(r) * stride + c;
                        means[(std::size_t(r) * 2u + 1u) * width + c] = (((y[0] + y[width]) + y[2 * width]) + y[3 * width]) / 4.f;
                    }
                const auto kept = download(tape);
                ASSERT_EQ(std::memcmp(kept.data(), means.data(), means.size() * sizeof(float)), 0);
            }
            if (inlineRoute)
            {
                std::vector<unsigned long long> expectedBytes(2);
                expectedBytes[!producer] = std::size_t(rows) * width * sizeof(float);
                EXPECT_EQ(download(traffic), expectedBytes);
            }
            if (inlineRoute && !direct)
            {
                EXPECT_EQ(download(control).front().produced_epoch, epoch);
                EXPECT_EQ(download(peer).front().consumed_epoch, epoch - (producer && rows != 0));
                auto payload = contributions;
                if (producer) std::fill(payload.begin() + rows * width, payload.end(), poison);
                EXPECT_EQ(download(wire), payload);
            }
            ASSERT_EQ(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)), 0);
        }
#if CUDART_VERSION >= 13000
        if (fixed || inlineRoute) continue;
        // Observe actual grid submissions in a second graph. Only replace the work
        // leaf, keeping the production selector, cooperative attribute and edges.
        llaminar2::CUDAGraphCapture witness(stream_, ordinal);
        ASSERT_TRUE(witness.beginCapture());
        program.record(stream_, 7);
        ASSERT_TRUE(witness.endCapture());
        cudaGraphNode_t anchor{}, selector{}, leaf{};
        cudaGraph_t chain{};
        std::size_t n = 1;
        CUDA_OK(cudaGraphGetRootNodes(witness.graph(), &anchor, &n));
        ASSERT_EQ(n, 1u);
        CUDA_OK(cudaGraphChildGraphNodeGetGraph(anchor, &chain));
        CUDA_OK(cudaGraphGetRootNodes(chain, &selector, &n));
        ASSERT_EQ(n, 1u);
        CUDA_OK(cudaGraphNodeGetDependentNodes(selector, &leaf, nullptr, &n));
        ASSERT_EQ(n, 1u);
        cudaKernelNodeParams work{};
        CUDA_OK(cudaGraphKernelNodeGetParams(leaf, &work));
        ASSERT_EQ(work.blockDim.x, 256u);
        int occupancy = 0;
        CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, work.func, 256, work.sharedMemBytes));
        ASSERT_GT(occupancy, 0);
        const int resident = occupancy * llaminar2::cudaHardwareMetadata().at(ordinal).sm_count;
        ASSERT_GT(resident, 0);
        DeviceBuffer<unsigned> submitted(6);
        void *arguments[]{&submitted.data};
        work.func = backend::test_detail::submittedGridProbeEntry();
        work.sharedMemBytes = 0;
        work.kernelParams = arguments;
        CUDA_OK(cudaGraphKernelNodeSetParams(leaf, &work));
        cudaKernelNodeAttrValue cooperative{};
        CUDA_OK(cudaGraphKernelNodeGetAttribute(leaf, cudaKernelNodeAttributeCooperative, &cooperative));
        ASSERT_EQ(cooperative.cooperative, 1);
        ASSERT_TRUE(witness.instantiate());
        for (int rows : {cap, 1, 0, std::min(cap, 3), cap})
        {
            stage(live, std::vector<int>{rows});
            stage(submitted, std::vector<unsigned>(6, 0u));
            ASSERT_TRUE(witness.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
            // One CTA per 256 columns of every live trunk row, even for a compact head.
            // The four-column projection fits one tile for this whole fixture.
            const auto blocks = static_cast<unsigned>(std::min(resident, rows * (width / 256)));
            const std::vector<unsigned> shape{blocks, 1, 1, 256, 1, 1};
            EXPECT_EQ(download(submitted), rows ? shape : std::vector<unsigned>(6, 0u));
        }
#endif
    }
}
} // namespace
