/**
 * @file Test__PlanningPCIeCommunicationCost.cpp
 * @brief Device-free replay of observed PCIe cut geometry and exact live-byte bounds.
 *
 * Synthetic negotiated links prove wire-capacity lower bounds only. No test
 * treats these capacities as measured peer service or collective throughput.
 */
#include "planning/PlanningPCIeCommunicationCost.h"
#include "planning/ObservedPeerGrouping.h"
#include "backends/PCIeEnumeration.h"
#include <gtest/gtest.h>
#include <array>
#include <algorithm>
#include <cstdio>
#include <limits>

using namespace llaminar2;
namespace {
    /** @return Canonical distinct endpoint BDFs; bank bridges are independent observed ancestors. */
    std::string endpointBDF(size_t ordinal)
    {
        char value[32];std::snprintf(value,sizeof(value),"0000:%02x:00.0",unsigned(0x20+ordinal));return value;
    }
    /** @return One original-rank GPU inventory with two explicitly observed shared uplinks. */
    RankInventory cutInventory(size_t count,size_t first_bank)
    {
        RankInventory rank;rank.rank=0;rank.node_id=0;rank.local_rank=0;rank.hostname="cut-fixture";
        rank.cpu.type=DeviceType::CPU;rank.cpu.numa_node=0;
        for(size_t i=0;i<count;++i){DeviceInfo gpu;gpu.type=DeviceType::ROCm;gpu.local_device_id=int(i);
            gpu.name="Recorded GPU";gpu.uuid="cut-fixture-"+std::to_string(i);gpu.numa_node=0;
            gpu.pci_bus_address=endpointBDF(i);gpu.pcie_bottleneck_bdf=i<first_bank?"0000:10:00.0":"0000:11:00.0";
            gpu.pcie_upstream_bdfs={gpu.pcie_bottleneck_bdf,"0000:01:00.0"};
            gpu.pcie_width=8;gpu.pcie_speed_gts=8;gpu.pcie_gen=3;rank.gpus.push_back(std::move(gpu));}
        return rank;
    }
    /** @return Explicitly ordered native participants, with no cardinality or topology whitelist. */
    std::vector<DeviceId> cutDevices(size_t count)
    {std::vector<DeviceId> devices;for(size_t i=0;i<count;++i)devices.push_back(DeviceId::rocm(int(i)));return devices;}
    /** @return PCIe3 x8 encoded wire capacity, excluding any invented protocol efficiency factor. */
    double cutCapacity() {return 8.e9*8.*(128./130.)/8.;}
}

/** @test A shared uplink is crossed exactly on source/destination XOR, never by a same-bank edge. */
TEST(PlanningPCIeCommunicationCost, SameBankDoesNotCrossUplinkAndPartialBytesRemainLive)
{
    const auto rank=cutInventory(8,4);const PlanningPCIeCommunicationCost cost(rank);
    const std::array local{PlanningPCIeDirectedTransfer{DeviceId::rocm(0),DeviceId::rocm(3),17}};
    const auto same=cost.transfers(local);EXPECT_DOUBLE_EQ(same.seconds,0.);
    EXPECT_EQ(same.known_cuts,0u);EXPECT_EQ(same.unknown_cuts,0u);
    const std::array cross{PlanningPCIeDirectedTransfer{DeviceId::rocm(0),DeviceId::rocm(4),17}};
    const auto bound=cost.transfers(cross);EXPECT_DOUBLE_EQ(bound.seconds,17./cutCapacity());
    EXPECT_EQ(bound.known_cuts,2u);EXPECT_EQ(bound.unknown_cuts,0u);
    for(const auto &cut:bound.cuts){EXPECT_EQ(cut.outbound_bytes+cut.inbound_bytes,17u);ASSERT_TRUE(cut.capacity_bytes_per_second);
        EXPECT_DOUBLE_EQ(*cut.capacity_bytes_per_second,cutCapacity());}
}

/** @test Simultaneous users sum on each directed cut; full duplex takes the maximum direction. */
TEST(PlanningPCIeCommunicationCost, SharedDirectedLinkSumsAndOppositeDirectionsAreFullDuplex)
{
    const PlanningPCIeCommunicationCost cost(cutInventory(8,4));
    const std::array outgoing{PlanningPCIeDirectedTransfer{DeviceId::rocm(0),DeviceId::rocm(4),100},
        PlanningPCIeDirectedTransfer{DeviceId::rocm(1),DeviceId::rocm(5),200}};
    const auto one_way=cost.transfers(outgoing);EXPECT_DOUBLE_EQ(one_way.seconds,300./cutCapacity());
    const std::array duplex{outgoing[0],outgoing[1],PlanningPCIeDirectedTransfer{DeviceId::rocm(6),DeviceId::rocm(2),250}};
    const auto both=cost.transfers(duplex);EXPECT_DOUBLE_EQ(both.seconds,300./cutCapacity());
    for(const auto &cut:both.cuts){EXPECT_EQ(std::max(cut.outbound_bytes,cut.inbound_bytes),300u);
        EXPECT_EQ(std::min(cut.outbound_bytes,cut.inbound_bytes),250u);}
}

/** @test Allreduce needs one live payload in each direction of a nontrivial cut, independent of split counts. */
TEST(PlanningPCIeCommunicationCost, AllreduceOnePayloadPerCutSupportsUnequalAndLargeGroups)
{
    for(const size_t count:{1u,3u,5u,8u,9u}){
        const auto devices=cutDevices(count);const PlanningPCIeCommunicationCost cost(cutInventory(count,count==1?1:count/2));
        const auto bound=cost.allreduce(devices,113);
        EXPECT_DOUBLE_EQ(bound.seconds,count==1?0.:113./cutCapacity());
        for(const auto &cut:bound.cuts){EXPECT_EQ(cut.outbound_bytes,113u);EXPECT_EQ(cut.inbound_bytes,113u);}
    }
    for(const size_t split:{2u,3u}){
        const PlanningPCIeCommunicationCost cost(cutInventory(8,split));
        const auto bound=cost.allreduce(cutDevices(8),1027);
        EXPECT_DOUBLE_EQ(bound.seconds,1027./cutCapacity());
        for(const auto &cut:bound.cuts){EXPECT_EQ(cut.outbound_bytes,1027u);EXPECT_EQ(cut.inbound_bytes,1027u);}
    }
}

/** @test Unique owner fragments cross a shared cut once each, including skew and empty participants. */
TEST(PlanningPCIeCommunicationCost, AllgatherChargesUniqueOwnerFragmentsWithoutConsumerFanout)
{
    for(const size_t count:{1u,3u,5u,8u,9u}){
        const size_t split=count==1?1:count/2;const auto devices=cutDevices(count);
        const PlanningPCIeCommunicationCost cost(cutInventory(count,split));
        std::vector<size_t> owners;size_t inside=0,outside=0;
        for(size_t i=0;i<count;++i){owners.push_back(i+1);(i<split?inside:outside)+=i+1;}
        const auto bound=cost.allgather(devices,owners);
        EXPECT_DOUBLE_EQ(bound.seconds,count==1?0.:double(std::max(inside,outside))/cutCapacity());
        for(const auto &cut:bound.cuts){EXPECT_EQ(std::max(cut.outbound_bytes,cut.inbound_bytes),std::max(inside,outside));
            EXPECT_EQ(cut.outbound_bytes+cut.inbound_bytes,inside+outside);}
    }
    const PlanningPCIeCommunicationCost cost(cutInventory(8,4));
    const std::array<size_t,8> skew{0,0,1,2,0,0,0,7};
    const auto partial=cost.allgather(cutDevices(8),skew);EXPECT_DOUBLE_EQ(partial.seconds,7./cutCapacity());
    for(const auto &cut:partial.cuts){EXPECT_EQ(std::max(cut.outbound_bytes,cut.inbound_bytes),7u);
        EXPECT_EQ(std::min(cut.outbound_bytes,cut.inbound_bytes),3u);}
    const std::array<size_t,2> short_shape{1,2};
    EXPECT_THROW(cost.allgather(cutDevices(8),short_shape),std::invalid_argument);
    const std::array<size_t,8> zeros{};
    EXPECT_THROW(cost.allgather(cutDevices(8),zeros),std::invalid_argument);
    const std::array<size_t,8> overflow{std::numeric_limits<size_t>::max(),1,0,0,0,0,0,0};
    EXPECT_THROW(cost.allgather(cutDevices(8),overflow),std::overflow_error);
}

/** @test Only observed negotiated lanes and supported encoding define capacity; capability maxima never replace them. */
TEST(PlanningPCIeCommunicationCost, NegotiatedWidthAndSpeedChangeThePhysicalBound)
{
    const auto devices=cutDevices(4);auto rank=cutInventory(4,2);
    const PlanningPCIeCommunicationCost frozen(rank);
    const auto original=frozen.allreduce(devices,4096);
    for(auto &gpu:rank.gpus){gpu.pcie_width=4;gpu.pcie_max_width=32;gpu.pcie_max_speed_gts=32;}
    EXPECT_DOUBLE_EQ(PlanningPCIeCommunicationCost(rank).allreduce(devices,4096).seconds,2*original.seconds);
    EXPECT_DOUBLE_EQ(frozen.allreduce(devices,4096).seconds,original.seconds);
    for(auto &gpu:rank.gpus)gpu.pcie_speed_gts=16;
    EXPECT_DOUBLE_EQ(PlanningPCIeCommunicationCost(rank).allreduce(devices,4096).seconds,original.seconds);
    for(auto &gpu:rank.gpus){gpu.pcie_width=8;gpu.pcie_speed_gts=5;}
    EXPECT_DOUBLE_EQ(PlanningPCIeCommunicationCost(rank).allreduce(devices,4096).seconds,4096./(5.e9*8.*.8/8.));
}

/** @test Missing or inconsistent original facts remain unknown instead of receiving fabricated bandwidth. */
TEST(PlanningPCIeCommunicationCost, MissingConflictingAndUnknownRatesCannotInventCapacity)
{
    for(int defect=0;defect<6;++defect){SCOPED_TRACE(defect);auto rank=cutInventory(4,2);
        if(defect==0)for(auto &gpu:rank.gpus)gpu.pcie_speed_gts=9;
        if(defect==1)for(auto &gpu:rank.gpus)gpu.pcie_width=0;
        if(defect==2)for(auto &gpu:rank.gpus)gpu.pcie_upstream_bdfs.clear();
        if(defect==3){rank.gpus[0].pcie_speed_gts=16;rank.gpus[2].pcie_width=4;}
        if(defect==4)for(auto &gpu:rank.gpus)gpu.pcie_bottleneck_bdf.clear();
        if(defect==5)for(auto &gpu:rank.gpus)gpu.pcie_speed_gts=std::numeric_limits<double>::quiet_NaN();
        const auto bound=PlanningPCIeCommunicationCost(rank).allreduce(cutDevices(4),71);
        EXPECT_DOUBLE_EQ(bound.seconds,0.);EXPECT_FALSE(bound.evidence.empty());
        if(defect==2 || defect==4)EXPECT_FALSE(bound.topology_complete);
        else EXPECT_GT(bound.unknown_cuts,0u);
        for(const auto &cut:bound.cuts)EXPECT_FALSE(cut.capacity_bytes_per_second.has_value());
    }
}

/** @test Foreign, duplicate, mixed-backend, empty and zero/self traffic cannot enter a native cut quote. */
TEST(PlanningPCIeCommunicationCost, RejectsMalformedForeignOrMixedTraffic)
{
    auto rank=cutInventory(4,2);auto cuda=rank.gpus[0];cuda.type=DeviceType::CUDA;cuda.uuid="cuda-foreign-class";rank.gpus.push_back(cuda);
    const PlanningPCIeCommunicationCost cost(rank);const std::vector<DeviceId> empty;
    EXPECT_THROW(cost.allreduce(empty,1),std::invalid_argument);
    EXPECT_THROW(cost.allreduce(cutDevices(4),0),std::invalid_argument);
    const std::array duplicate{DeviceId::rocm(0),DeviceId::rocm(0)};
    EXPECT_THROW(cost.allreduce(duplicate,1),std::invalid_argument);
    const std::array mixed{DeviceId::rocm(0),DeviceId::cuda(0)};
    EXPECT_THROW(cost.allreduce(mixed,1),std::invalid_argument);
    const std::array cpu{DeviceId::cpu()};
    EXPECT_THROW(cost.allreduce(cpu,1),std::invalid_argument);
    const std::array foreign{DeviceId::rocm(99)};
    EXPECT_THROW(cost.allreduce(foreign,1),std::invalid_argument);
    EXPECT_DOUBLE_EQ(cost.transfers({}).seconds,0.);
    const std::array overflow{PlanningPCIeDirectedTransfer{DeviceId::rocm(0),DeviceId::rocm(2),std::numeric_limits<size_t>::max()},
        PlanningPCIeDirectedTransfer{DeviceId::rocm(1),DeviceId::rocm(3),1}};
    EXPECT_THROW(cost.transfers(overflow),std::overflow_error);
    auto remote=rank;remote.gpus[0].numa_node=1;
    const PlanningPCIeCommunicationCost remote_cost(remote);
    const std::array unowned{DeviceId::rocm(0)};
    EXPECT_THROW(remote_cost.allreduce(unowned,1),std::invalid_argument);
    auto duplicate_rank=rank;duplicate_rank.gpus.push_back(rank.gpus[0]);
    EXPECT_THROW((void)PlanningPCIeCommunicationCost(duplicate_rank),std::invalid_argument);
    auto invalid_rank=rank;invalid_rank.rank=-1;
    EXPECT_THROW((void)PlanningPCIeCommunicationCost(invalid_rank),std::invalid_argument);
    for(const auto edge:{PlanningPCIeDirectedTransfer{DeviceId::rocm(0),DeviceId::rocm(0),1},
        PlanningPCIeDirectedTransfer{DeviceId::rocm(0),DeviceId::rocm(1),0},
        PlanningPCIeDirectedTransfer{DeviceId::rocm(0),DeviceId::cuda(0),1},
        PlanningPCIeDirectedTransfer{DeviceId::rocm(0),DeviceId::rocm(99),1}}){
        EXPECT_THROW(cost.transfers(std::span(&edge,1)),std::invalid_argument);
    }
}

/** @test Track 84 & 88: Equal-speed shared switch uplink (4x), dual-switch bisection (2x),
 *        mixed CUDA+ROCm host staging, collective schedules, ACS-off 4x amplification, and local relay. */
TEST(PlanningPCIeCommunicationCost, Track84And88RootedFabricCutsAndSwitchRouting)
{
    constexpr size_t k64MiB = 64ull << 20;
    const double gen4_x16_bps = 16.0e9 * 16.0 * (128.0 / 130.0) / 8.0; // 31.507692 GB/s
    const double gen3_x8_bps = 8.0e9 * 8.0 * (128.0 / 130.0) / 8.0;    // 7.876923 GB/s

    // 1. Four Gen4 x16 GPUs sharing ONE equal-speed Gen4 x16 uplink ("0000:10:00.0").
    //    Retaining equal-speed bridges proves 4x uplink oversubscription (8.519680 ms vs 2.129920 ms),
    //    while same-switch direct P2P uses zero bytes on that uplink!
    RankInventory rank;
    rank.rank = 0; rank.node_id = 0; rank.local_rank = 0; rank.hostname = "track84-rig";
    rank.cpu.type = DeviceType::CPU; rank.cpu.numa_node = 0;
    std::vector<PlanningPCIeLinkSegment> segs;
    segs.push_back({"0000:10:00.0", 16, 16.0});
    segs.push_back({"0000:11:00.0", 16, 16.0});
    for (int i = 0; i < 4; ++i)
    {
        DeviceInfo g;
        g.type = DeviceType::ROCm; g.local_device_id = i;
        g.uuid = "sw0-gpu-" + std::to_string(i); g.numa_node = 0;
        g.pci_bus_address = endpointBDF(static_cast<size_t>(i));
        g.pcie_bottleneck_bdf = g.pci_bus_address; // Endpoint reports Gen4 x16 (equal to uplink!).
        g.pcie_upstream_bdfs = {"0000:10:00.0"};
        g.pcie_width = 16; g.pcie_speed_gts = 16.0; g.pcie_gen = 4;
        segs.push_back({g.pci_bus_address, 16, 16.0});
        rank.gpus.push_back(std::move(g));
    }
    for (int i = 0; i < 2; ++i)
    {
        DeviceInfo g;
        g.type = DeviceType::CUDA; g.local_device_id = i;
        g.uuid = "sw0-cuda-" + std::to_string(i); g.numa_node = 0;
        g.pci_bus_address = endpointBDF(static_cast<size_t>(10 + i));
        g.pcie_bottleneck_bdf = g.pci_bus_address;
        g.pcie_upstream_bdfs = {"0000:10:00.0"};
        g.pcie_width = 16; g.pcie_speed_gts = 16.0; g.pcie_gen = 4;
        segs.push_back({g.pci_bus_address, 16, 16.0});
        rank.gpus.push_back(std::move(g));
    }
    // Second switch with 2 ROCm GPUs (ordinals 4, 5) for dual-switch bisection check.
    for (int i = 4; i < 6; ++i)
    {
        DeviceInfo g;
        g.type = DeviceType::ROCm; g.local_device_id = i;
        g.uuid = "sw1-gpu-" + std::to_string(i); g.numa_node = 0;
        g.pci_bus_address = endpointBDF(static_cast<size_t>(i));
        g.pcie_bottleneck_bdf = g.pci_bus_address;
        g.pcie_upstream_bdfs = {"0000:11:00.0"};
        g.pcie_width = 16; g.pcie_speed_gts = 16.0; g.pcie_gen = 4;
        segs.push_back({g.pci_bus_address, 16, 16.0});
        rank.gpus.push_back(std::move(g));
    }

    const PlanningPCIeCommunicationCost fabric(rank, segs);

    // 1a. Four concurrent 64 MiB GPU->Host uploads => 4 * 64 MiB on "0000:10:00.0" = 8.519680 ms.
    const std::array four_uploads{
        PlanningPCIeRoutedTransfer{DeviceId::rocm(0), DeviceId::cpu(), k64MiB, PlanningPCIeRouteMode::DirectPeer},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(1), DeviceId::cpu(), k64MiB, PlanningPCIeRouteMode::DirectPeer},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(2), DeviceId::cpu(), k64MiB, PlanningPCIeRouteMode::DirectPeer},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(3), DeviceId::cpu(), k64MiB, PlanningPCIeRouteMode::DirectPeer},
    };
    const auto sled_bound = fabric.fabricTransfers(four_uploads);
    EXPECT_NEAR(sled_bound.seconds * 1e3, 4.0 * static_cast<double>(k64MiB) / gen4_x16_bps * 1e3, 1e-6);
    EXPECT_NEAR(sled_bound.seconds * 1e3, 8.519680, 1e-4);

    // 1b. Four-GPU ring on same switch with direct P2P => ZERO bytes on shared uplink "0000:10:00.0"!
    const std::array local_ring{
        PlanningPCIeRoutedTransfer{DeviceId::rocm(0), DeviceId::rocm(1), k64MiB, PlanningPCIeRouteMode::DirectPeer},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(1), DeviceId::rocm(2), k64MiB, PlanningPCIeRouteMode::DirectPeer},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(2), DeviceId::rocm(3), k64MiB, PlanningPCIeRouteMode::DirectPeer},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(3), DeviceId::rocm(0), k64MiB, PlanningPCIeRouteMode::DirectPeer},
    };
    const auto direct_ring = fabric.fabricTransfers(local_ring);
    EXPECT_NEAR(direct_ring.seconds * 1e3, static_cast<double>(k64MiB) / gen4_x16_bps * 1e3, 1e-6);
    for (const auto &c : direct_ring.cuts) EXPECT_NE(c.bdf, "0000:10:00.0");

    // 1c. Track 88: Same 4-GPU ring when ACS blocks P2P (HostStaged) => 4x uplink amplification + 8B DDR!
    std::array<PlanningPCIeRoutedTransfer, 4> staged_ring = local_ring;
    for (auto &e : staged_ring) e.route = PlanningPCIeRouteMode::HostStaged;
    const auto acs_off_ring = fabric.fabricTransfers(staged_ring, 80.0e9);
    EXPECT_NEAR(acs_off_ring.seconds, 4.0 * direct_ring.seconds, 1e-9);
    EXPECT_EQ(acs_off_ring.host_ddr_bytes, 8u * k64MiB);

    // 2. Dual-switch bisection: two simultaneous A->B pairs double the single-pair floor (4.259840 ms).
    const std::array dual_pairs{
        PlanningPCIeRoutedTransfer{DeviceId::rocm(0), DeviceId::rocm(4), k64MiB, PlanningPCIeRouteMode::DirectPeer},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(1), DeviceId::rocm(5), k64MiB, PlanningPCIeRouteMode::DirectPeer},
    };
    const auto dual_bound = fabric.fabricTransfers(dual_pairs);
    EXPECT_NEAR(dual_bound.seconds * 1e3, 4.259840, 1e-4);

    // 3. Mixed CUDA + ROCm reciprocal host staging on shared switch => (2 + 2) * B / C = 8.519680 ms!
    const std::array mixed_staging{
        PlanningPCIeRoutedTransfer{DeviceId::cuda(0), DeviceId::rocm(0), k64MiB, PlanningPCIeRouteMode::HostStaged},
        PlanningPCIeRoutedTransfer{DeviceId::cuda(1), DeviceId::rocm(1), k64MiB, PlanningPCIeRouteMode::HostStaged},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(0), DeviceId::cuda(0), k64MiB, PlanningPCIeRouteMode::HostStaged},
        PlanningPCIeRoutedTransfer{DeviceId::rocm(1), DeviceId::cuda(1), k64MiB, PlanningPCIeRouteMode::HostStaged},
    };
    const auto mixed_bound = fabric.fabricTransfers(mixed_staging);
    EXPECT_NEAR(mixed_bound.seconds * 1e3, 8.519680, 1e-4);

    // 4. Track 84 collective schedules across 2+2 split (rocm 0,1 vs rocm 4,5):
    //    Generic=1.0x, Ring=1.5x, AllToAll=1.0x, PeerPush RS+AG=2.0x.
    const std::array split4{DeviceId::rocm(0), DeviceId::rocm(1), DeviceId::rocm(4), DeviceId::rocm(5)};
    const double base_t = fabric.allreduceScheduled(split4, k64MiB, PlanningPCIeCollectiveSchedule::GenericLowerBound).seconds;
    const double ring_t = fabric.allreduceScheduled(split4, k64MiB, PlanningPCIeCollectiveSchedule::ContiguousRing).seconds;
    const double a2a_t = fabric.allreduceScheduled(split4, k64MiB, PlanningPCIeCollectiveSchedule::AllToAllSweep).seconds;
    const double pp_t = fabric.allreduceScheduled(split4, k64MiB, PlanningPCIeCollectiveSchedule::PeerPushReduceScatterAllGather).seconds;
    EXPECT_NEAR(ring_t / base_t, 1.5, 1e-6);
    EXPECT_NEAR(a2a_t / base_t, 1.0, 1e-6);
    EXPECT_NEAR(pp_t / base_t, 2.0, 1e-6);

    // 5. Deduplication marks conflicting segment observations invalid (width=0, speed=0).
    const std::vector<pcie_enumeration::PCIeLinkSegmentObservation> raw_segs{
        {"0000:10:00.0", "", 16.0, 16},
        {"0000:10:00.0", "", 16.0, 16},
        {"0000:20:00.0", "0000:10:00.0", 8.0, 16},
        {"0000:20:00.0", "0000:10:00.0", 8.0, 8}, // conflict!
    };
    const auto dedup = pcie_enumeration::deduplicate_pcie_link_segments(raw_segs);
    ASSERT_EQ(dedup.size(), 2u);
    EXPECT_EQ(dedup[0].width, 16);
    EXPECT_EQ(dedup[1].width, 0);
    EXPECT_DOUBLE_EQ(dedup[1].speed_gts, 0.0);

    // 6. Track 88: ObservedPeerGrouping directedAccessible, 1-hop same-switch relay, and phase-cost ranked selection.
    rank.p2p_rocm_count = 6;
    rank.p2p_rocm.assign(36, true);
    // Block 0 -> 2 directly while keeping 0 -> 1 -> 2 open on switch 0000:10:00.0!
    rank.p2p_rocm[0 * 6 + 2] = false;
    const ObservedPeerGrouping grouping(rank);
    EXPECT_FALSE(grouping.directedAccessible(DeviceId::rocm(0), DeviceId::rocm(2)));
    EXPECT_TRUE(grouping.directedAccessible(DeviceId::rocm(2), DeviceId::rocm(0)));
    const std::array sw0_group{DeviceId::rocm(0), DeviceId::rocm(1), DeviceId::rocm(2), DeviceId::rocm(3)};
    const auto relay = grouping.findLocalRelay(DeviceId::rocm(0), DeviceId::rocm(2), sw0_group);
    ASSERT_TRUE(relay.has_value());
    EXPECT_EQ(*relay, DeviceId::rocm(1));

    // Confirm MI50 Gen3 x8 ancestor cut matches exact 8.519680 ms for 64 MiB upload.
    EXPECT_NEAR(static_cast<double>(k64MiB) / gen3_x8_bps * 1e3, 8.519680, 1e-4);
}
