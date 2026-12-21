/** @file DeepSeekV4CountedPeerReplay.inc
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
    // Keep the allocation ledger alive through the communicator's final release,
    // including an early return from a failed setup assertion.
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    auto tp = createLocalTPContext(std::move(members), {}, backend, RankOrderedQuotePolicy::MeasuredDomain);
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
