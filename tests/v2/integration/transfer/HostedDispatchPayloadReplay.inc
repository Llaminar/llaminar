/**
 * @file HostedDispatchPayloadReplay.inc
 * @brief Restore recorded CUDA route/placement frames through the original hosted ticket publication.
 *
 * Runs on the original MPI/NUMA owner and stream. Layout checks distinguish
 * exact live payload, guarded stale holes, mutable native definitions and
 * actual retirement. This fixture is not a real-model timing receipt.
 */

namespace
{
    /**
     * @brief Restore the admitted placement for the recorded CUDA producer and CPU consumer.
     * @param device CUDA continuation device observed on the original MPI rank.
     * @param observed Original rank inventory, including host and local NUMA ownership.
     * @return Placement sealed by the same authority classifier as production rank admission.
     */
    MoERoutedExpertPlacementPlan originalHostedDispatchPlan(DeviceId device, const RankInventory &observed)
    {
        const auto rank = observed.rank;
        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.continuation_domain = "accelerator";
        plan.shared_expert_domain = "accelerator";
        plan.residency_policy = RoutedExpertResidencyPolicy::StaticById;
        plan.domains = {
            {.name="accelerator", .participants={GlobalDeviceAddress::cuda(device.ordinal, observed.cpu.numa_node,
                observed.hostname)}, .owner_rank=rank},
            {.name="capacity", .participants={GlobalDeviceAddress::cpu(observed.cpu.numa_node,
                observed.hostname)}, .owner_rank=rank}};
        plan.routed_tiers = {
            {.name="accelerator", .domain="accelerator", .priority=0},
            {.name="capacity", .domain="capacity", .priority=10, .fallback=true}};
        plan.placements = {{.layer=0, .routed_expert_tier={0,1,0,1}}};
        // Replay starts after placement admission, before the retained producer
        // binds its ticket arena. Physical proximity alone cannot authorize it.
        plan.authority_execution = resolveMoEOverlayAuthorityExecutionKind(plan);
        return plan;
    }

    /**
     * @brief Restore different original device epoch/route operands into the same retained dispatch graph.
     * @param original Native source holding exact physical admission and worker lifetime.
     * @param device Exact CUDA publisher selected by the original inventory.
     * @param program Recorded geometry covering aligned M1, uneven rows, and multiple scan tiles.
     */
    void runHostedDispatchPayloadProof(OriginalMappedComponentSource &original, DeviceId device,
        const OriginalMappedComponentProgram &program)
    {
        const auto capacity = static_cast<int>(program.rows), width = static_cast<int>(program.width);
        constexpr int k = HostedDispatchRecordedInputs::top_k;
        const auto route_elems = program.rows * k;
        const auto hidden_elems = program.rows * program.width;
        const auto route_bytes = route_elems * sizeof(float), hidden_bytes = hidden_elems * sizeof(float);
        const auto rank = original.memory()->worldRank();
        const auto &observed = original.inventory()->ranks.at(rank);
        const auto plan = originalHostedDispatchPlan(device, observed);
        ASSERT_EQ(plan.authority_execution, MoEOverlayAuthorityExecutionKind::HostResident);
        const auto topology = MoEOverlayHostedDispatchTopology::forRank(plan, rank);
        ASSERT_TRUE(topology);
        ASSERT_EQ(topology->cpu_members.size(), 1u);
        const auto owners = MoEExpertOwnerMap::build(plan);
        const auto cpu = topology->cpu_members.front();
        const auto accelerator = std::max(0, plan.continuation_domain_spec.logical_root_participant);
        MoEOverlayHostedDispatchArena arena(*topology, {0, 1, capacity, 1}, owners,
            HostedDispatchRecordedInputs::experts, original.memory());
        SparseRouteExchangeResources resources(original, program, device, device);
        auto *const controls = static_cast<HostedDispatchRecordedInputs *>(resources.allocate(
            resources.root_backend, device, sizeof(HostedDispatchRecordedInputs)));
        auto *const routes = static_cast<float *>(resources.allocate(resources.root_backend, device, 2u * route_bytes));
        auto *const hidden = static_cast<float *>(resources.allocate(resources.root_backend, device, hidden_bytes));
        ASSERT_NE(controls, nullptr);
        ASSERT_NE(routes, nullptr);
        ASSERT_NE(hidden, nullptr);
        const std::array endpoints{device};
        auto mapped = resources.arena(endpoints, std::array{
            MappedHostTransferArena::AllocationRequest{MoEOverlayDispatchTicketStorage::mappedPayloadBytes(capacity,k,width),64},
            MappedHostTransferArena::AllocationRequest{sizeof(std::uint64_t),64}});
        MoEOverlayDispatchTicketStorage storage;
        storage.bindFixedCapacity(0, capacity, k, width, device, 19u, mapped, &controls->ticket);
        mapped->requireDeclarationConsumed();
        resources.requireDeclarationConsumed();
        const MoEOverlayRoutePlacementDeviceBinding placement{
            .banks={{controls->owners[0].data(), &controls->epochs[0]},
                    {controls->owners[1].data(), &controls->epochs[1]}},
            .ticket = &controls->ticket, .status = &controls->status,
            .expert_count = HostedDispatchRecordedInputs::experts};
        const auto binding = storage.bindCapturedHostedDispatch({
            .logical_row_count=&controls->live_rows, .routing_indices=routes, .routing_weights=routes+route_elems,
            .route_bytes=route_bytes, .hidden_rows=hidden, .hidden_bytes=hidden_bytes}, placement, arena);
        auto kernel = kernelFor(device);
        ASSERT_NE(kernel, nullptr);
        auto &worker = GPUDeviceContextPool::instance().getContext(device);
        auto owner = resources.graph(device,resources.root_stream);
        auto &capture = RetainedParticipantGraphExecutableFixtureAccess::capture(owner);
        worker.submitAndWait([&] {
            ScopedBackendGraphCapture record(worker,capture,"original hosted ticket publisher");
            ASSERT_TRUE(record.begin());
            ASSERT_TRUE(kernel->packMoEOverlayHostedDispatchTicket({.stream=resources.root_stream}, binding));
            if (capacity > 1) ASSERT_TRUE(storage.enqueueCapturedPublication(resources.root_stream));
            record.finish();
            ASSERT_EQ(RetainedParticipantGraphExecutableFixtureAccess::recordedComputeNodeCount(owner),
                capacity > 1 ? 3u : 1u);
            ASSERT_TRUE(capture.prepareRuntimeContextStorage(original.memory()));
            ASSERT_TRUE(capture.instantiate());
            ASSERT_EQ(RetainedParticipantGraphExecutableFixtureAccess::loweredLiveLaunchSiteCount<CUDAGraphCapture>(owner),
                capacity > 1 ? 1u : 0u);
        });
        ASSERT_TRUE(capture.hasExecutable());
        std::vector<float> route_input(2u*route_elems), hidden_input(hidden_elems);
        auto &ticket = storage.ticket();
        constexpr float guard = -1739.25f;
        bool submitted = false;
        const auto drain = [&](void *) {
            if (submitted && !resources.root_backend->synchronizeStream(resources.root_stream,device.ordinal))
                std::terminate();
        };
        std::unique_ptr<void, decltype(drain)> retirement(&storage, drain);
        for (std::size_t frame=0; frame<program.epochs; ++frame)
        {
            SCOPED_TRACE("extent=" + std::to_string(capacity) + ":" + std::to_string(width) + " frame=" + std::to_string(frame));
            const bool invalid = frame + 1u == program.epochs;
            const auto bank = static_cast<unsigned>(frame & 1u);
            const auto epoch = static_cast<std::uint32_t>(101u + frame);
            HostedDispatchRecordedInputs initial;
            initial.ticket = {.epoch=epoch, .selector=deviceMoEOverlayEpochSelector(frame+1u,bank)};
            initial.epochs = {epoch+7u,epoch+7u};
            initial.epochs[bank] = invalid ? epoch+1u : epoch;
            const std::array extents{capacity, std::max(1,capacity/3), 0, 1, capacity};
            initial.live_rows = extents[frame%extents.size()];
            initial.owners[1u-bank].fill(cpu); // Active-bank confusion would authorize stale payload.
            initial.owners[bank].fill(frame%4u == 0 ? cpu : accelerator);
            if (frame%4u == 1) initial.owners[bank][2] = cpu; // Skewed demand, including original row holes.
            for (std::size_t i=0;i<route_elems;++i)
            {
                route_input[i] = i/k >= static_cast<std::size_t>(initial.live_rows) ? -17.f
                    : static_cast<float>((i/k+i%k) % HostedDispatchRecordedInputs::experts);
                route_input[route_elems+i] = std::bit_cast<float>(static_cast<std::uint32_t>(0x3e000000u+frame*11u+i));
            }
            for (std::size_t i=0;i<hidden_elems;++i)
                hidden_input[i] = std::bit_cast<float>(static_cast<std::uint32_t>(0x38550000u+frame*41u+i));
            hidden_input[0] = std::bit_cast<float>(std::uint32_t{0x80000000u}); // Negative zero is a payload bit.
            if (hidden_elems > 1) hidden_input[1] = std::bit_cast<float>(std::uint32_t{1u});
            // Live bytes and retirement guards are intentionally not cleared on the device.
            std::fill_n(ticket.routing_indices_fp32,route_elems,guard);
            std::fill_n(ticket.routing_weights_fp32,route_elems,guard);
            std::fill_n(ticket.hidden_rows_fp32,hidden_elems,guard);
            std::fill_n(ticket.return_rows_fp32,hidden_elems,guard);
            ASSERT_TRUE(storage.armCapturedPublication());
            ASSERT_TRUE(resources.root_backend->hostToDevice(controls,&initial,sizeof(initial),device.ordinal,resources.root_stream));
            ASSERT_TRUE(resources.root_backend->hostToDevice(routes,route_input.data(),2u*route_bytes,device.ordinal,resources.root_stream));
            ASSERT_TRUE(resources.root_backend->hostToDevice(hidden,hidden_input.data(),hidden_bytes,device.ordinal,resources.root_stream));
            ASSERT_TRUE(resources.submit(owner));
            submitted = true;
            ASSERT_TRUE(storage.awaitCapturedPublication());
            ASSERT_TRUE(resources.root_backend->recordEvent(resources.root_terminal,device.ordinal,resources.root_stream));
            ASSERT_TRUE(awaitEvent(resources.root_backend,resources.root_terminal,std::chrono::seconds(5),device.ordinal));
            ASSERT_TRUE(RetainedParticipantGraphExecutableFixtureAccess::observeTerminal(owner));
            submitted = false;
            EXPECT_EQ(ticket.header->residency_epoch, invalid ? 0u : epoch);
            EXPECT_EQ(ticket.header->logical_row_count, invalid ? -1 : initial.live_rows);
            EXPECT_EQ(storage.hasValidBoundIdentity(), !invalid);
            // Published empty work still has a placement identity. The
            // untouched zero return counter cannot impersonate completion.
            if (!initial.live_rows) EXPECT_FALSE(ticket.returnPayloadReady());
            for (int row=0;row<capacity;++row)
            {
                const bool live = !invalid && row < initial.live_rows;
                bool needs = false;
                for (int slot=0;slot<k;++slot)
                {
                    const auto i = static_cast<std::size_t>(row)*k+slot;
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(ticket.routing_indices_fp32[i]),
                        std::bit_cast<std::uint32_t>(live ? route_input[i] : guard));
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(ticket.routing_weights_fp32[i]),
                        std::bit_cast<std::uint32_t>(live ? route_input[route_elems+i] : guard));
                    if (live) needs |= initial.owners[bank][static_cast<int>(route_input[i])] == cpu;
                }
                const auto first = static_cast<std::size_t>(row)*width;
                if (needs)
                    EXPECT_EQ(std::memcmp(ticket.hidden_rows_fp32+first, hidden_input.data()+first,width*sizeof(float)),0);
                else
                    EXPECT_TRUE(std::all_of(ticket.hidden_rows_fp32+first,ticket.hidden_rows_fp32+first+width,
                        [&](float actual){return actual==guard;}));
            }
            EXPECT_TRUE(std::all_of(ticket.return_rows_fp32,ticket.return_rows_fp32+hidden_elems,
                [&](float actual){return actual==guard;}));
        }
    }
}

/** @test The hosted publisher replays exact live metadata and only demanded guard-protected FP32 rows. */
TEST(Test__MappedActivationPacketCUDAAndROCm, CUDARetainedHostedDispatchPublishesOnlyDemandedRows)
{
    originalRankLocalReplay(DeviceType::CUDA, 1, [&](const auto &devices) {
        std::vector<OriginalMappedComponentProgram> programs;
        for (const auto [rows, width] : std::array<std::pair<std::size_t,std::size_t>,3>{{{1,4096},{37,257},{513,513}}})
            programs.push_back({OriginalMappedComponentProgram::Kind::HostedDispatch,rows,width,11u,true});
        OriginalMappedComponentSource original(devices,programs);
        for (const auto &program : programs) runHostedDispatchPayloadProof(original,devices.front(),program);
    });
}
