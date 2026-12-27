/** @file DeepSeekV4CountedPeerReplay.inc
 * @brief Replays on two real Hopper participants: striped CSA and the inline bank sum.
 */
#include "DeepSeekV4InlineBankSumReplay.h"

/** @brief Two local Hopper GPUs behind one prepared communicator with direct peer push. @param authority Must outlive @p tp. */
static void preparePeerPair(std::unique_ptr<llaminar2::ILocalTPContext> &tp, std::shared_ptr<llaminar2::PhysicalMemoryAuthority> &authority)
{
    using namespace llaminar2;
    int devices = 0;
    CUDA_OK(cudaGetDeviceCount(&devices));
    constexpr int degree = 2;
    ASSERT_GE(devices, degree);
    std::vector<GlobalDeviceAddress> members;
    for (int p = 0; p < degree; ++p)
    {
        cudaDeviceProp hardware{};
        CUDA_OK(cudaGetDeviceProperties(&hardware, p));
        ASSERT_TRUE(hardware.major == 9 && hardware.minor == 0 && hardware.multiProcessorCount > 16);
        members.emplace_back(GlobalDeviceAddress::cuda(p));
    }
    constexpr auto backend = CollectiveBackendType::NCCL;
    tp = createLocalTPContext(std::move(members), {}, backend, RankOrderedQuotePolicy::MeasuredDomain);
    ASSERT_TRUE(tp);
    const auto bom = CollectiveMemoryEstimator::localTP(1, 262144u, backend);
    const auto quote = tp->rankOrderedResources();
    PhysicalMemoryPlanBuilder plan;
    std::size_t host = 0;
    for (int p = 0; p < degree; ++p)
    {
        const auto device = DeviceId::cuda(p);
        auto bytes = bom.perDeviceBytes() + CollectiveMemoryEstimator::nativePipelineBoundaryBytes(backend);
        for (const auto &item : quote)
            if (item.device == device) { bytes += item.device_bytes; host += item.hostBytes(); }
        plan.add({0, device, bytes, bytes}, PhysicalMemoryOwner::LocalCollective, bytes);
    }
    if (host) plan.add({0, DeviceId::cpu(), host, host}, PhysicalMemoryOwner::LocalCollective, host);
    authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    ASSERT_TRUE(tp->reserveCollectiveResources(bom.backend_payload_capacity_bytes, bom.fp16_scratch_elements, authority));
    ASSERT_TRUE(tp->supportsPeerPushRowShardedOnStream());
}

/**
 * @brief Two real Hopper participants replay striped CSA against independent full shortlists.
 *
 * Use the original local TP resource quote and PMA attachment. Keep the communicator
 * alive until both workers have destroyed their captures. The rendezvous is a test
 * submission guard, not a production synchronization or a substitute transport.
 */
TEST_F(DeepSeekV4CUDAKernels, CountedPeerCSAReplay)
{
    using namespace llaminar2;
    // This standalone preflight owns a single rank with two local GPUs.
    // The test launcher owns the process tree, not MPI_Init. Retain the
    // original WORLD inventory through worker and communicator retirement.
    int argc = 0;
    char **argv = nullptr;
    auto session = MPIProcessSession::initialize(argc, argv);
    const auto mpi = MPIContextFactory::global();
    ASSERT_EQ(mpi->world_size(), 1);
    (void)mpi->clusterInventory();
    initializeCUDAHardwareMetadata();
    constexpr int degree = 2;
    // Keep the allocation ledger alive through the communicator's final release,
    // including an early return from a failed setup assertion.
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::unique_ptr<ILocalTPContext> tp;
    ASSERT_NO_FATAL_FAILURE(preparePeerPair(tp, authority));

    // Each worker owns a separate fixture stream, graph roster and all device
    // storage. Never share the parent fixture's stream on the second CUDA device.
    struct Member final : DeepSeekV4CUDAKernels
    {
        void TestBody() override
        {
            // Exercise the same physical two-bank communicator before it is
            // reused by striped CSA, LL64 and the bulk projection sums.
            gpu_ = createCUDADeepSeekV4Kernels();
            replayHeadIngress(HeadReplay::Direct);
            if (!HasFailure()) replayGroupedPost(GroupedReplay::JoinedCSA);
        }
        void run(const PeerReplay &member)
        {
            peer_ = &member;
            CUDA_OK(cudaSetDevice(member.participant));
            CUDA_OK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
            TestBody();
        }
        ~Member() override { if (stream_) cudaStreamDestroy(stream_); }
    };
    std::barrier ready(degree);
    std::vector<std::jthread> workers;
    workers.reserve(degree);
    const auto run = [&](int p) {
        SCOPED_TRACE(::testing::Message() << "participant=" << p);
        const PeerReplay member{*tp, p, ready};
        try { Member{}.run(member); }
        catch (const std::exception &error) { ADD_FAILURE() << error.what(); }
        catch (...) { ADD_FAILURE() << "Unknown peer replay failure"; }
        if (HasFailure()) tp->requestAbort();
        ready.arrive_and_drop();
    };
    try
    {
        for (int p = 0; p < degree; ++p) workers.emplace_back(run, p);
    }
    catch (...)
    {
        // Missing workers cannot arrive. Release any waiting submitter before
        // jthread destruction attempts to join it.
        tp->requestAbort();
        for (auto p = workers.size(); p < degree; ++p) ready.arrive_and_drop();
        throw;
    }
    workers.clear();
    CUDA_OK(cudaSetDevice(0));
    ASSERT_FALSE(tp->isAbortRequested());
}

/**
 * @test A packed sum that travels while its producer still calculates, against the host sum of both separate partial results.
 *
 * One captured graph per card serves every row count. The receive bank moves once without a new capture. In turn one card starts late, so the
 * other one has to wait in the consumer. Rows beyond the live prefix stay untouched on both sides of the link.
 *
 * Every graph holds two different sums that share the bank, as the attention and FFN sums of a layer do. One card reads its first bank 20 ms
 * late: without the retirement check of the producer the peer's second partial would replace the first one unread.
 *
 * Before every launch each card broadcasts once, as the owner of a request's image rows does. The acknowledgement of a broadcast shares the
 * progress line with the published bank address. The address is read back before a kernel stores through it.
 */
TEST_F(DeepSeekV4CUDAKernels, InlineBankSumReplay)
{
    using namespace llaminar2;
    namespace split = deepseek4::cuda::split_output;
    int argc = 0;
    char **argv = nullptr;
    auto session = MPIProcessSession::initialize(argc, argv);
    const auto mpi = MPIContextFactory::global();
    ASSERT_EQ(mpi->world_size(), 1);
    (void)mpi->clusterInventory();
    initializeCUDAHardwareMetadata();
    constexpr int degree = 2;
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::unique_ptr<ILocalTPContext> tp;
    ASSERT_NO_FATAL_FAILURE(preparePeerPair(tp, authority));
    constexpr int cap = 512, columns = 512, reduction = 320;
    constexpr std::size_t cells = std::size_t(cap) * columns;
    std::array<std::array<std::vector<std::vector<std::uint16_t>>, 2>, degree> partial; // [card][sum][row count]
    std::array<std::uintptr_t, degree> published{}; // Receive bank of each card, and whether its peer still reads that address.
    std::array<int, degree> intact{};
    std::barrier ready(degree);
    const auto worker = [&](int p) {
        CUDA_OK(cudaSetDevice(p));
        cudaStream_t stream = nullptr;
        CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        {
            const auto device = DeviceId::cuda(p);
            std::mt19937 rng(900 + p);
            const auto values = [&](std::size_t n) {
                std::vector<std::uint16_t> v(n);
                for (auto &x : v) x = static_cast<std::uint16_t>((rng() & 0x8000u) | ((124u + rng() % 4u) << 7u) | (rng() & 0x7fu));
                return v;
            };
            constexpr std::uint16_t untouched = 0x4a5b;
            const auto widen16 = [](std::uint16_t w) { return std::bit_cast<float>(std::uint32_t(w) << 16); };
            const auto put = [&](auto &buffer, const auto &v) {
                CUDA_OK(cudaMemcpyAsync(buffer.data, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
            };
            const auto get = [&](const std::uint16_t *from) {
                std::vector<std::uint16_t> v(cells);
                if (cudaMemcpyAsync(v.data(), from, cells * sizeof(v[0]), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess)
                    throw std::runtime_error("bank readback failed");
                return v;
            };
            DeviceBuffer<std::uint16_t> planes(std::size_t(cap) * reduction), nextPlanes(planes.count), weights(std::size_t(columns) * reduction),
                alternate(cells), first(cells);
            DeviceBuffer<float> bank(cells); // FP32 capacity: the packed sum fills the leading half.
            DeviceBuffer<int> live(1);
            // Several blocks and passes of the streaming broadcast; the short form is a single packet block.
            DeviceBuffer<float> rows(119u * 4096u);
            put(planes, values(planes.count));
            put(nextPlanes, values(planes.count));
            put(weights, values(weights.count));
            auto *const own = reinterpret_cast<std::uint16_t *>(bank.data);
            const split::Matrix matrix{bank.data, weights.data, bank.data, 1u, unsigned(columns), unsigned(reduction)};
            split::Arguments local{.rows = DeviceRowRange::deviceCounted(cap, live.data), .raw = {}, .stripe = matrix, .full = matrix,
                .planes = planes.data, .bf16Sum = true};
            // The descriptors read the plane that the arguments name.
            auto nextLocal = local;
            nextLocal.planes = nextPlanes.data;
            const std::array maps{split::bindFusedDescriptors(local, planes.data, nullptr, 0u),
                split::bindFusedDescriptors(nextLocal, nextPlanes.data, nullptr, 0u)};
            auto joined = local;
            ASSERT_TRUE(tp->exportPeerPushBinding(p, joined.sum.peer));
            const std::array<std::uint16_t *, 2> receive{own + cells, alternate.data};
            EXPECT_FALSE(tp->announcePeerBank(degree, receive[0]));
            EXPECT_FALSE(tp->announcePeerBank(p, nullptr));
            const std::array<int, 7> counts{cap, 1, 129, 64, 256, 127, cap};
            for (int sum = 0; sum < 2; ++sum)
                for (const int count : counts)
                {
                    put(bank, std::vector<std::uint16_t>(2 * cells, untouched));
                    put(live, std::vector<int>{count});
                    CUDA_OK(test::runInlineBankProducer(local, maps[sum], live.data, stream));
                    partial[p][sum].push_back(get(own));
                }
            ready.arrive_and_wait();
            for (int home = 0; home < 2; ++home)
            {
                joined.sum.receive = receive[home];
                CUDAGraphCapture graph(stream, p);
                ASSERT_TRUE(graph.beginCapture());
                CUDA_OK(test::runInlineBankProducer(joined, maps[0], live.data, stream));
                if (home == p) CUDA_OK(test::runInlineBankDelay(20000u, stream));
                CUDA_OK(test::runInlineBankConsumer(own, joined.sum, columns, live.data, stream));
                CUDA_OK(cudaMemcpyAsync(first.data, own, cells * sizeof(std::uint16_t), cudaMemcpyDeviceToDevice, stream));
                CUDA_OK(test::runInlineBankProducer(joined, maps[1], live.data, stream));
                CUDA_OK(test::runInlineBankConsumer(own, joined.sum, columns, live.data, stream));
                ASSERT_TRUE(graph.endCapture());
                ASSERT_TRUE(graph.instantiate());
                ASSERT_TRUE(tp->announcePeerBank(p, receive[home]));
                ready.arrive_and_wait(); // The addresses of both cards are published before either graph starts.
                for (std::size_t i = 0; i < counts.size(); ++i)
                {
                    SCOPED_TRACE(::testing::Message() << "card=" << p << " home=" << home << " rows=" << counts[i]);
                    put(bank, std::vector<std::uint16_t>(2 * cells, untouched));
                    put(alternate, std::vector<std::uint16_t>(cells, untouched));
                    put(live, std::vector<int>{counts[i]});
                    ready.arrive_and_wait();
                    for (int root = 0; root < degree; ++root)
                    {
                        const std::size_t count = i % 2 ? 7u : rows.count;
                        std::vector<float> sent(rows.count, float(p + 1));
                        put(rows, sent);
                        ASSERT_TRUE(tp->broadcastRawOnStream(rows.data, rows.data, count, CollectiveDataType::FLOAT32, root, p, stream, "image_rows"));
                        CUDA_OK(cudaMemcpyAsync(sent.data(), rows.data, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaStreamSynchronize(stream));
                        EXPECT_TRUE(std::all_of(sent.begin(), sent.begin() + std::ptrdiff_t(count), [&](float x) { return x == float(root + 1); }));
                    }
                    ready.arrive_and_wait(); // Both acknowledgements have arrived.
                    {
                        PeerPushEndpoint endpoint{};
                        std::uint64_t address = 0;
                        CUDA_OK(cudaMemcpyAsync(&endpoint, joined.sum.peer.endpoints + p, sizeof(endpoint), cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaStreamSynchronize(stream));
                        CUDA_OK(cudaMemcpyAsync(&address, endpoint.flags + PeerPushBank::line(joined.sum.peer.layout, 1 - p) + PeerPushBank::address_word,
                            sizeof(address), cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaStreamSynchronize(stream));
                        published[p] = reinterpret_cast<std::uintptr_t>(receive[home]);
                        ready.arrive_and_wait();
                        const bool kept = address == published[1 - p];
                        intact[p] = kept;
                        ready.arrive_and_wait();
                        ASSERT_TRUE(kept) << "a broadcast replaced the bank address of the peer by " << address;
                        ASSERT_TRUE(intact[1 - p]) << "the peer lost the bank address of this card";
                    }
                    if (int(i % 2) == p) std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    ASSERT_TRUE(graph.launch());
                    CUDA_OK(cudaStreamSynchronize(stream));
                    const auto received = get(receive[home]), idle = get(receive[1 - home]);
                    const std::array sums{get(first.data), get(own)};
                    const std::size_t end = std::size_t(counts[i]) * columns;
                    std::size_t wrong = 0, sent = 0, beyond = 0;
                    for (std::size_t c = 0; c < cells; ++c)
                    {
                        for (int k = 0; k < 2; ++k)
                        {
                            const auto bits = std::bit_cast<std::uint32_t>(widen16(partial[p][k][i][c]) + widen16(partial[1 - p][k][i][c]));
                            const auto expected = static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                            if (c < end) wrong += sums[k][c] != expected;
                            else beyond += sums[k][c] != untouched;
                        }
                        if (c < end) sent += received[c] != partial[1 - p][1][i][c]; // The second sum came last.
                        else beyond += received[c] != untouched;
                        beyond += idle[c] != untouched;
                    }
                    EXPECT_EQ(wrong, 0u);
                    EXPECT_EQ(sent, 0u);
                    EXPECT_EQ(beyond, 0u);
                    ready.arrive_and_wait(); // The host resets the banks for the next row count.
                }
            }
        }
        cudaStreamDestroy(stream);
    };
    const auto run = [&](int p) {
        try { worker(p); }
        catch (const std::exception &error) { ADD_FAILURE() << error.what(); }
        if (HasFailure()) tp->requestAbort();
        ready.arrive_and_drop();
    };
    {
        std::vector<std::jthread> workers;
        for (int p = 0; p < degree; ++p) workers.emplace_back(run, p);
    }
    CUDA_OK(cudaSetDevice(0));
    ASSERT_FALSE(tp->isAbortRequested());
}
