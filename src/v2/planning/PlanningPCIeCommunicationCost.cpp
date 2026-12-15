/**
 * @file PlanningPCIeCommunicationCost.cpp
 * @brief Exact cut membership and observed PCIe line-rate lower bounds without a transport guess.
 *
 * Only endpoints naming the same exact bottleneck BDF can attest its effective
 * negotiated rate. Missing/conflicting observations are unknown. A transfer
 * between two descendants never consumes their shared upstream link. Opposite
 * directions are full duplex; taking a maximum avoids inventing serialization.
 */
#include "PlanningPCIeCommunicationCost.h"
#include "RankHardwareOwnership.h"
#include "backends/PCIeEnumeration.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace llaminar2 {
namespace {
/** @brief Add live bytes without saturating or silently discarding traffic. */
size_t add(size_t a,size_t b) {
    if(b>std::numeric_limits<size_t>::max()-a)throw std::overflow_error("PCIe cut live byte sum overflow");
    return a+b;
}
/** @return Known protocol encoding efficiency for the observed negotiated GT/s, or unknown. */
std::optional<double> encoding(double speed) {
    if(speed==2.5 || speed==5)return .8;
    if(speed==8 || speed==16 || speed==32)return 128.0/130.0;
    return {};
}
}
/** @brief Immutable original endpoint and cut observations used by every demand. */
struct PlanningPCIeCommunicationCost::Impl {
    RankInventory inventory;
    struct Rate {int lanes=0;double speed=0;bool initialized=false,consistent=true;};
    std::map<std::string,Rate> rates;
    bool has_explicit_segments = false;

    void registerSegmentRate(const std::string &bdf, int lanes, double speed_gts, bool valid_membership) {
        if (bdf.empty()) return;
        auto &rate = rates[bdf];
        if (rate.initialized && (rate.lanes != lanes || rate.speed != speed_gts))
            rate.consistent = false;
        rate.initialized = true;
        rate.lanes = lanes;
        rate.speed = speed_gts;
        if (lanes <= 0 || !std::isfinite(speed_gts) || !encoding(speed_gts) || !valid_membership)
            rate.consistent = false;
    }

    Impl(const RankInventory &original, std::span<const PlanningPCIeLinkSegment> segments)
        : inventory(original), has_explicit_segments(!segments.empty()) {
        if(inventory.rank<0)throw std::invalid_argument("PCIe cut observer has invalid discovery rank");
        std::set<std::pair<DeviceType,int>> endpoints;
        for(const auto &gpu:inventory.gpus) {
            if(!endpoints.emplace(gpu.type,gpu.local_device_id).second)
                throw std::invalid_argument("PCIe cut observer has ambiguous original GPU ordinal");
            if(!rankOwnsGPUDevice(inventory,gpu)) continue;
            if(!gpu.pcie_bottleneck_bdf.empty()) {
                const bool member = (gpu.pci_bus_address == gpu.pcie_bottleneck_bdf) ||
                    std::find(gpu.pcie_upstream_bdfs.begin(), gpu.pcie_upstream_bdfs.end(),
                              gpu.pcie_bottleneck_bdf) != gpu.pcie_upstream_bdfs.end();
                registerSegmentRate(gpu.pcie_bottleneck_bdf, gpu.pcie_width, gpu.pcie_speed_gts, member);
            }
        }
        // Register every explicit segment observation (retaining equal-speed & faster ancestor links).
        for (const auto &seg : segments) {
            registerSegmentRate(seg.bdf, seg.lanes, seg.speed_gts, true);
        }
    }
    /** @return Exact original NUMA-owned GPU; discovery visibility never grants execution. */
    const DeviceInfo &gpu(DeviceId id) const {
        if(!id.is_gpu())throw std::invalid_argument("PCIe cut demands require GPU endpoints");
        const auto found=std::find_if(inventory.gpus.begin(),inventory.gpus.end(),[&](const auto &g){return g.type==id.type && g.local_device_id==id.ordinal;});
        if(found==inventory.gpus.end())throw std::invalid_argument("PCIe cut demand has foreign GPU ordinal");
        requireRankLocalGPUOwnership(inventory,*found,"PCIe cut demand");return *found;
    }
    /** @return Root-first PCIe link path `[root_port, ..., nearest_bridge, endpoint_bdf]`, or empty for CPU/host RAM. */
    std::vector<std::string> rootFirstPath(DeviceId id, bool &endpoint_complete) const {
        if (id.is_cpu()) {
            return {};
        }
        const auto &g = gpu(id);
        if (!complete(g)) endpoint_complete = false;
        std::vector<std::string> path;
        path.reserve(g.pcie_upstream_bdfs.size() + 1u);
        for (auto it = g.pcie_upstream_bdfs.rbegin(); it != g.pcie_upstream_bdfs.rend(); ++it) {
            if (!it->empty() && (path.empty() || path.back() != *it))
                path.push_back(*it);
        }
        if (!g.pci_bus_address.empty() && (path.empty() || path.back() != g.pci_bus_address))
            path.push_back(g.pci_bus_address);
        return path;
    }
    /** @return Original path completeness needed to qualify descendant absence. */
    bool complete(const DeviceInfo &g) const {
        return !g.pci_bus_address.empty() && !g.pcie_bottleneck_bdf.empty() &&
            (!g.pcie_upstream_bdfs.empty() || g.pcie_bottleneck_bdf==g.pci_bus_address);
    }
    /** @return Exact known descendant membership, including an endpoint's own link cut. */
    bool inside(const DeviceInfo &g,const std::string &bdf) const {
        return g.pci_bus_address==bdf || std::find(g.pcie_upstream_bdfs.begin(),g.pcie_upstream_bdfs.end(),bdf)!=g.pcie_upstream_bdfs.end();
    }
    /** @brief Validate arbitrary participant counts without guessing hardware topology. */
    std::vector<const DeviceInfo*> validate(std::span<const DeviceId> devices) const {
        std::vector<const DeviceInfo*> endpoints;std::set<std::pair<DeviceType,int>> seen;
        for(const auto id:devices) {
            if(!devices.empty() && id.type!=devices.front().type)throw std::invalid_argument("PCIe cut demand mixes GPU backends");
            if(!seen.emplace(id.type,id.ordinal).second)throw std::invalid_argument("PCIe cut demand repeats a GPU endpoint");
            endpoints.push_back(&gpu(id));
        }
        return endpoints;
    }
    /** @brief Evaluate only live crossing candidate cuts; unresolved observations remain explicit. */
    template<class Demand> PlanningPCIeCutBound evaluate(const std::vector<const DeviceInfo*> &devices,Demand demand) const {
        PlanningPCIeCutBound result;
        for(const auto *g:devices)if(!complete(*g))result.topology_complete=false;
        for(const auto &[bdf,rate]:rates) {
            const auto [outbound,inbound]=demand(bdf);
            if(!outbound && !inbound)continue;
            PlanningPCIeCutObservation cut{bdf,outbound,inbound,{ },0,{}};
            if(result.topology_complete && rate.consistent && rate.initialized) {
                const auto factor=encoding(rate.speed);
                const double capacity=rate.speed*1e9*rate.lanes*factor.value_or(0)/8;
                if(std::isfinite(capacity) && capacity>0)cut.capacity_bytes_per_second=capacity;
            }
            if(cut.capacity_bytes_per_second) {
                cut.seconds=static_cast<double>(std::max(outbound,inbound))/ *cut.capacity_bytes_per_second;
                cut.qualification="observed negotiated PCIe encoding wire-capacity floor; not measured payload bandwidth or collective latency";
                ++result.known_cuts;result.seconds=std::max(result.seconds,cut.seconds);
            } else {++result.unknown_cuts;cut.qualification="unqualified PCIe cut: missing/conflicting path, width, speed or supported encoding";}
            result.evidence.push_back(bdf+": "+cut.qualification);result.cuts.push_back(std::move(cut));
        }
        if(!result.topology_complete)result.evidence.push_back("incomplete original endpoint ancestry/bottleneck identity; no complete cut-coverage claim");
        return result;
    }
};
PlanningPCIeCommunicationCost::PlanningPCIeCommunicationCost(const RankInventory &inventory)
    : impl_(std::make_shared<const Impl>(inventory, std::span<const PlanningPCIeLinkSegment>{})) {}
PlanningPCIeCommunicationCost::PlanningPCIeCommunicationCost(
    const RankInventory &inventory, std::span<const PlanningPCIeLinkSegment> segments)
    : impl_(std::make_shared<const Impl>(inventory, segments)) {}
PlanningPCIeCommunicationCost PlanningPCIeCommunicationCost::fromObservedInventory(const RankInventory &inventory) {
    std::vector<pcie_enumeration::PCIeLinkSegmentObservation> raw;
    for (const auto &gpu : inventory.gpus) {
        if (!rankOwnsGPUDevice(inventory, gpu) || gpu.pci_bus_address.empty()) continue;
        auto segs = pcie_enumeration::read_pcie_link_segments_for_bdf(gpu.pci_bus_address);
        raw.insert(raw.end(), std::make_move_iterator(segs.begin()), std::make_move_iterator(segs.end()));
    }
    const auto dedup = pcie_enumeration::deduplicate_pcie_link_segments(raw);
    std::vector<PlanningPCIeLinkSegment> converted;
    converted.reserve(dedup.size());
    for (const auto &s : dedup) {
        converted.push_back({s.bdf, s.width, s.speed_gts});
    }
    return PlanningPCIeCommunicationCost(inventory, converted);
}
PlanningPCIeCutBound PlanningPCIeCommunicationCost::allreduce(std::span<const DeviceId> devices,size_t bytes) const {
    return allreduceScheduled(devices, bytes, PlanningPCIeCollectiveSchedule::GenericLowerBound);
}
PlanningPCIeCutBound PlanningPCIeCommunicationCost::allreduceScheduled(
    std::span<const DeviceId> devices, size_t bytes, PlanningPCIeCollectiveSchedule schedule) const {
    if(devices.empty() || !bytes)throw std::invalid_argument("PCIe allreduce requires participants and positive live payload");
    const auto endpoints=impl_->validate(devices);
    if(devices.size()==1)return {};
    const size_t P = endpoints.size();
    return impl_->evaluate(endpoints,[&](const std::string &bdf) {
        const size_t k = static_cast<size_t>(std::count_if(endpoints.begin(),endpoints.end(),
            [&](const auto *g){return impl_->inside(*g,bdf);}));
        if (k == 0 || k == P) return std::pair<size_t,size_t>{0u, 0u};
        size_t directional_bytes = bytes;
        switch (schedule) {
            case PlanningPCIeCollectiveSchedule::GenericLowerBound:
                directional_bytes = bytes;
                break;
            case PlanningPCIeCollectiveSchedule::ContiguousRing: {
                // Exact Lean theorem `ring_crossing`: 2 * (P - 1) * B / P each way (rounded up for integer bytes).
                const long double num = 2.0L * static_cast<long double>(P - 1u) * static_cast<long double>(bytes);
                directional_bytes = static_cast<size_t>(std::ceil(num / static_cast<long double>(P)));
                break;
            }
            case PlanningPCIeCollectiveSchedule::AllToAllSweep: {
                // Exact Lean theorem `allToAll_crossing`: k * (P - k) * B / P each way.
                const long double num = static_cast<long double>(k) * static_cast<long double>(P - k) * static_cast<long double>(bytes);
                directional_bytes = static_cast<size_t>(std::ceil(num / static_cast<long double>(P)));
                break;
            }
            case PlanningPCIeCollectiveSchedule::PeerPushReduceScatterAllGather: {
                // Exact Lean theorem `peerPush_crossing`: 2 * k * (P - k) * B / P each way.
                const long double num = 2.0L * static_cast<long double>(k) * static_cast<long double>(P - k) * static_cast<long double>(bytes);
                directional_bytes = static_cast<size_t>(std::ceil(num / static_cast<long double>(P)));
                break;
            }
        }
        return std::pair{directional_bytes, directional_bytes};
    });
}
PlanningPCIeCutBound PlanningPCIeCommunicationCost::allgather(std::span<const DeviceId> devices,
    std::span<const size_t> owner_bytes) const {
    if(devices.empty() || owner_bytes.size()!=devices.size())
        throw std::invalid_argument("PCIe allgather requires one live fragment per original owner");
    const auto endpoints=impl_->validate(devices);
    size_t total=0;for(const auto bytes:owner_bytes)total=add(total,bytes);
    if(!total)throw std::invalid_argument("PCIe allgather requires a positive total live payload");
    if(devices.size()==1)return {};
    return impl_->evaluate(endpoints,[&](const std::string &bdf) {
        size_t inside_count=0,outbound=0,inbound=0;
        for(size_t index=0;index<endpoints.size();++index) {
            if(impl_->inside(*endpoints[index],bdf)) {++inside_count;outbound=add(outbound,owner_bytes[index]);}
            else inbound=add(inbound,owner_bytes[index]);
        }
        if(!inside_count || inside_count==endpoints.size())return std::pair<size_t,size_t>{0,0};
        return std::pair{outbound,inbound};
    });
}
PlanningPCIeCutBound PlanningPCIeCommunicationCost::transfers(std::span<const PlanningPCIeDirectedTransfer> edges) const {
    std::vector<DeviceId> ids;
    for(const auto &edge:edges) {
        if(!edge.live_bytes || edge.source==edge.destination)throw std::invalid_argument("PCIe transfer requires distinct endpoints and positive live bytes");
        for(const auto id:{edge.source,edge.destination})if(std::find(ids.begin(),ids.end(),id)==ids.end())ids.push_back(id);
    }
    const auto endpoints=impl_->validate(ids);
    return impl_->evaluate(endpoints,[&](const std::string &bdf) {
        size_t outbound=0,inbound=0;
        for(const auto &edge:edges) {
            const bool source=impl_->inside(impl_->gpu(edge.source),bdf),destination=impl_->inside(impl_->gpu(edge.destination),bdf);
            if(source==destination)continue;
            if(source)outbound=add(outbound,edge.live_bytes);else inbound=add(inbound,edge.live_bytes);
        }
        return std::pair{outbound,inbound};
    });
}
PlanningPCIeCutBound PlanningPCIeCommunicationCost::fabricTransfers(
    std::span<const PlanningPCIeRoutedTransfer> edges,
    std::optional<double> host_ddr_bytes_per_second) const {
    PlanningPCIeCutBound result;
    if (edges.empty()) return result;
    if (host_ddr_bytes_per_second && (!std::isfinite(*host_ddr_bytes_per_second) || *host_ddr_bytes_per_second <= 0.0))
        throw std::invalid_argument("PCIe fabric transfer host DDR bandwidth must be finite and positive");

    std::map<DeviceId, std::vector<std::string>> paths;
    for (const auto &edge : edges) {
        if (!edge.live_bytes || edge.source == edge.destination)
            throw std::invalid_argument("PCIe fabric transfer requires distinct endpoints and positive live bytes");
        for (const auto id : {edge.source, edge.destination}) {
            if (!id.is_gpu() && !id.is_cpu())
                throw std::invalid_argument("PCIe fabric transfer supports only GPU or CPU/host endpoints");
            if (paths.find(id) == paths.end())
                paths.emplace(id, impl_->rootFirstPath(id, result.topology_complete));
        }
    }

    std::map<std::string, size_t> outbound_map;
    std::map<std::string, size_t> inbound_map;
    std::set<std::string> active_bdfs;

    for (const auto &edge : edges) {
        const auto &src = paths.at(edge.source);
        const auto &dst = paths.at(edge.destination);
        const bool involves_cpu = edge.source.is_cpu() || edge.destination.is_cpu();
        if (edge.route == PlanningPCIeRouteMode::HostStaged && !involves_cpu) {
            // Host-staged GPU->host->GPU crosses every source ancestor outbound (D2H)
            // and every destination ancestor inbound (H2D), even across a shared switch,
            // plus one host DDR write and one host DDR read (Track 84 & Track 88).
            for (const auto &bdf : src) {
                outbound_map[bdf] = add(outbound_map[bdf], edge.live_bytes);
                active_bdfs.insert(bdf);
            }
            for (const auto &bdf : dst) {
                inbound_map[bdf] = add(inbound_map[bdf], edge.live_bytes);
                active_bdfs.insert(bdf);
            }
            result.host_ddr_bytes = add(result.host_ddr_bytes, edge.live_bytes);
            result.host_ddr_bytes = add(result.host_ddr_bytes, edge.live_bytes);
        } else {
            // Root-first prefix-mismatch attribution (Track 84 Lean theorem `treeTime_le_iff`).
            auto [u, v] = std::mismatch(src.begin(), src.end(), dst.begin(), dst.end());
            for (; u != src.end(); ++u) {
                outbound_map[*u] = add(outbound_map[*u], edge.live_bytes);
                active_bdfs.insert(*u);
            }
            for (; v != dst.end(); ++v) {
                inbound_map[*v] = add(inbound_map[*v], edge.live_bytes);
                active_bdfs.insert(*v);
            }
            if (involves_cpu)
                result.host_ddr_bytes = add(result.host_ddr_bytes, edge.live_bytes);
        }
    }

    for (const auto &bdf : active_bdfs) {
        const size_t out_b = outbound_map[bdf];
        const size_t in_b = inbound_map[bdf];
        PlanningPCIeCutObservation cut{bdf, out_b, in_b, {}, 0.0, {}};
        const auto rate_it = impl_->rates.find(bdf);
        if (result.topology_complete && rate_it != impl_->rates.end() &&
            rate_it->second.consistent && rate_it->second.initialized) {
            const auto factor = encoding(rate_it->second.speed);
            const double capacity = rate_it->second.speed * 1e9 * rate_it->second.lanes * factor.value_or(0.0) / 8.0;
            if (std::isfinite(capacity) && capacity > 0.0)
                cut.capacity_bytes_per_second = capacity;
        }
        if (cut.capacity_bytes_per_second) {
            cut.seconds = static_cast<double>(std::max(out_b, in_b)) / *cut.capacity_bytes_per_second;
            cut.qualification = "observed negotiated PCIe fabric cut wire-capacity floor; full-duplex directional max";
            ++result.known_cuts;
            result.seconds = std::max(result.seconds, cut.seconds);
        } else {
            ++result.unknown_cuts;
            cut.qualification = "unqualified PCIe fabric cut: missing/conflicting segment rate or path";
        }
        result.evidence.push_back(bdf + ": " + cut.qualification);
        result.cuts.push_back(std::move(cut));
    }

    if (result.host_ddr_bytes > 0 && host_ddr_bytes_per_second) {
        result.host_ddr_seconds = static_cast<double>(result.host_ddr_bytes) / *host_ddr_bytes_per_second;
        result.seconds = std::max(result.seconds, result.host_ddr_seconds);
        result.evidence.push_back("host_ddr: observed socket DDR bandwidth floor for staged/host legs");
    }
    if (!result.topology_complete)
        result.evidence.push_back("incomplete original endpoint ancestry/bottleneck identity; no complete cut-coverage claim");
    return result;
}
}
