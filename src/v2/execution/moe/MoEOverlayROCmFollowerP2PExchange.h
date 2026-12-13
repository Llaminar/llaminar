/**
 * @file MoEOverlayROCmFollowerP2PExchange.h
 * @brief Cold setup of topology-flexible mutual-P2P ROCm follower cliques and persistent uncached slabs.
 *
 * Partitions rank-local ROCm followers sharing an activation channel into maximal mutually-P2P-connected
 * cliques (`2 <= K <= kMaxMappedFollowerP2PPeers`) via `DeviceManager::peerAccessAvailable` and
 * `GPUExpertTransfer::prepareDirectPeerAccess`. For each GPU in a clique of size >= 2, allocates one
 * persistent `peer_coherent = true` (`hipDeviceMallocUncached`) exchange slab via `TransferEngine`
 * and zero-initializes its control block on the participant's exact worker stream.
 *
 * Singleton GPUs or GPUs without bidirectional direct P2P cleanly receive `peer_count = 0` (direct
 * host-mapped path) with zero extra allocations and zero count whitelists.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace llaminar2::moe_overlay_p2p
{
    /**
     * @brief Analytical switch-local vs cross-switch merged P2P clique test (Track 99).
     *
     * For two PCIe switches A and B where switch B hosts `k_b = secondary_switch_peers`
     * followers, merging B into A's leader star sends `k_b` peer streams across A/B's
     * root uplink (`T_merged = B * max(k_b / U, 1 / D)`), while two switch-local stars
     * pay 2x host DDR reads (`T_local = B * max(1 / U, 2 / D)`).
     *
     * Two switch-local cliques strictly beat one merged cross-switch clique iff:
     *   `secondary_switch_peers > 1 && 2 * uplink_bw < secondary_switch_peers * ddr_bw`.
     *
     * @param secondary_switch_peers Number of followers `k_b` behind the secondary switch.
     * @param uplink_bw_mbps Negotiated common full-duplex uplink rate `U` (MB/s or any common unit).
     * @param ddr_bw_mbps Combined host DDR rate `D` (same unit as @p uplink_bw_mbps).
     * @return `true` when switch-local cliques strictly beat cross-switch merging.
     */
    [[nodiscard]] inline bool shouldPreferSwitchLocalCliques(
        std::uint32_t secondary_switch_peers,
        std::uint64_t uplink_bw_mbps,
        std::uint64_t ddr_bw_mbps) noexcept
    {
        if (secondary_switch_peers <= 1u || uplink_bw_mbps == 0u || ddr_bw_mbps == 0u)
            return false;
        const unsigned __int128 lhs = static_cast<unsigned __int128>(2u) * uplink_bw_mbps;
        const unsigned __int128 rhs =
            static_cast<unsigned __int128>(secondary_switch_peers) * ddr_bw_mbps;
        return lhs < rhs;
    }

    /**
     * @brief Minimum grouped row count `M` where in-switch P2P strictly beats direct host-mapped access.
     *
     * Solves `M * b * ((K - 1) / R_h - 1 / R_s) > H` in exact rational integer arithmetic
     * (`M* = floor(H / Delta) + 1`), returning `0` when P2P never wins (`Delta <= 0` or `K < 2`).
     *
     * @param clique_size Active P2P peer count `K >= 2`.
     * @param row_bytes_total Combined inbound + outbound row bytes `b` (`B_in + B_out` per row).
     * @param host_bw_bytes_per_us Effective host/uplink bandwidth `R_h` (bytes/us).
     * @param switch_bw_bytes_per_us Effective in-switch peer bandwidth `R_s` (bytes/us).
     * @param barrier_and_skew_overhead_us Fixed P2P barrier + skew overhead `H` (us).
     * @return First integer row count `M >= 1` where P2P strictly beats direct, or `0` if none.
     */
    [[nodiscard]] inline std::uint32_t computeP2PCrossoverMinRows(
        std::uint32_t clique_size,
        std::uint64_t row_bytes_total,
        std::uint64_t host_bw_bytes_per_us,
        std::uint64_t switch_bw_bytes_per_us,
        std::uint64_t barrier_and_skew_overhead_us) noexcept
    {
        if (clique_size < 2u || row_bytes_total == 0u ||
            host_bw_bytes_per_us == 0u || switch_bw_bytes_per_us == 0u)
            return 0u;
        // Delta = b * ((K - 1) * R_s - R_h) / (R_h * R_s)
        const unsigned __int128 term_pos =
            static_cast<unsigned __int128>(clique_size - 1u) * switch_bw_bytes_per_us;
        const unsigned __int128 term_neg = static_cast<unsigned __int128>(host_bw_bytes_per_us);
        if (term_pos <= term_neg)
            return 0u;
        const unsigned __int128 delta_num =
            static_cast<unsigned __int128>(row_bytes_total) * (term_pos - term_neg);
        const unsigned __int128 delta_den =
            static_cast<unsigned __int128>(host_bw_bytes_per_us) * switch_bw_bytes_per_us;
        // Strict win: M * delta_num > H * delta_den  <=>  M >= floor(H * delta_den / delta_num) + 1
        const unsigned __int128 m_star =
            (static_cast<unsigned __int128>(barrier_and_skew_overhead_us) * delta_den) / delta_num + 1u;
        return m_star > 0xFFFFFFFFULL ? 0xFFFFFFFFu : static_cast<std::uint32_t>(m_star);
    }

    /**
     * @brief Partition P2P-capable followers into cliques respecting switch-locality when
     *        cross-switch merging would saturate shared uplinks (`2U < k_b * D`).
     *
     * When all followers share one switch domain (or @p switch_domains is empty / single-domain),
     * produces the identical maximal mutual-P2P cliques up to @p max_peers. When followers span
     * multiple switches and `shouldPreferSwitchLocalCliques` holds for a secondary switch,
     * forms disjoint switch-local cliques instead of merging across the root uplink.
     *
     * @param mutual Symmetric `N x N` bidirectional P2P connectivity matrix.
     * @param switch_domains Optional per-follower PCIe switch/upstream-bridge ID (`size == 0` or `N`).
     * @param uplink_bw_mbps Common per-switch uplink bandwidth `U` (0 disables split heuristic).
     * @param ddr_bw_mbps Combined host DDR bandwidth `D` (0 disables split heuristic).
     * @param max_peers Maximum clique width (`kMaxMappedFollowerP2PPeers`).
     * @return Partition of follower indices into cliques of size `>= 2`.
     */
    [[nodiscard]] inline std::vector<std::vector<std::size_t>> partitionSwitchAwareP2PCliques(
        const std::vector<std::vector<bool>> &mutual,
        const std::vector<std::uint64_t> &switch_domains,
        std::uint64_t uplink_bw_mbps,
        std::uint64_t ddr_bw_mbps,
        std::size_t max_peers)
    {
        const std::size_t n = mutual.size();
        if (n < 2u || max_peers < 2u)
            return {};

        const bool have_domains = (switch_domains.size() == n);
        bool prefer_local_switches = false;
        if (have_domains && uplink_bw_mbps > 0u && ddr_bw_mbps > 0u)
        {
            // Count distinct domains and check if any secondary switch has k_b > 1 with 2U < k_b*D.
            std::vector<std::pair<std::uint64_t, std::uint32_t>> domain_counts;
            for (const std::uint64_t d : switch_domains)
            {
                auto it = std::find_if(domain_counts.begin(), domain_counts.end(),
                    [d](const auto &kv) { return kv.first == d; });
                if (it == domain_counts.end())
                    domain_counts.push_back({d, 1u});
                else
                    ++it->second;
            }
            if (domain_counts.size() >= 2u)
            {
                std::sort(domain_counts.begin(), domain_counts.end(),
                    [](const auto &a, const auto &b) { return a.second > b.second; });
                for (std::size_t di = 1u; di < domain_counts.size(); ++di)
                {
                    if (shouldPreferSwitchLocalCliques(domain_counts[di].second, uplink_bw_mbps, ddr_bw_mbps))
                    {
                        prefer_local_switches = true;
                        break;
                    }
                }
            }
        }

        std::vector<std::vector<std::size_t>> result;
        std::vector<bool> assigned(n, false);
        for (std::size_t i = 0u; i < n; ++i)
        {
            if (assigned[i])
                continue;
            std::vector<std::size_t> members{i};
            assigned[i] = true;
            for (std::size_t j = i + 1u; j < n && members.size() < max_peers; ++j)
            {
                if (assigned[j])
                    continue;
                if (prefer_local_switches && switch_domains[j] != switch_domains[i])
                    continue;
                bool fits = true;
                for (const std::size_t m : members)
                {
                    if (!mutual[m][j])
                    {
                        fits = false;
                        break;
                    }
                }
                if (fits)
                {
                    members.push_back(j);
                    assigned[j] = true;
                }
            }
            if (members.size() >= 2u)
                result.push_back(std::move(members));
        }
        return result;
    }
} // namespace llaminar2::moe_overlay_p2p

#ifdef HAVE_ROCM

#include "backends/BackendManager.h"
#include "backends/ComputeBackend.h"
#include "backends/DeviceId.h"
#include "backends/GPUDeviceContextPool.h"
#include "execution/moe/GPUExpertTransfer.h"
#include "kernels/rocm/moe/ROCmMappedFollowerMoEGrouped.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llaminar2
{
    /** @brief Persistent runner-owned uncached P2P slabs and clique topology for local ROCm followers. */
    struct MoEOverlayROCmFollowerP2PExchangeState
    {
        struct Clique
        {
            std::vector<int> participant_ids; ///< Ordered clique members (index == permanent `clique_id`).
            std::vector<DeviceId> devices;
        };

        struct ParticipantSlab
        {
            DeviceId device = DeviceId::invalid();
            std::shared_ptr<DeviceTransferBuffer> buffer;
            std::size_t clique_index = 0u;
            std::uint32_t clique_id = 0u;
            std::uint32_t clique_size = 0u;
            std::uint32_t max_rows = 0u;
            int d_model = 0;
        };

        bool initialized = false;
        std::vector<Clique> cliques;
        std::unordered_map<int, ParticipantSlab> slabs;

        /**
         * @brief Discover mutual-P2P cliques among rank-local ROCm followers on one channel and
         *        allocate/zero their persistent `peer_coherent` exchange slabs once before graph capture.
         */
        void ensureInitialized(
            const std::vector<std::pair<int, DeviceId>> &rocm_participants,
            int max_rows,
            int d_model)
        {
            if (initialized)
                return;
            initialized = true;
            if (rocm_participants.size() < 2u || max_rows < 2 || d_model <= 0 || (d_model & 31) != 0)
                return;

            const int clamped_rows = std::min(max_rows, rocm::kMaxMappedFollowerGroupedRows);
            auto &dev_mgr = DeviceManager::instance();
            const std::size_t n = rocm_participants.size();

            // Check pairwise bidirectional observed P2P + enable direct peer access.
            std::vector<std::vector<bool>> mutual(n, std::vector<bool>(n, false));
            for (std::size_t i = 0u; i < n; ++i)
            {
                mutual[i][i] = true;
                for (std::size_t j = i + 1u; j < n; ++j)
                {
                    const DeviceId di = rocm_participants[i].second;
                    const DeviceId dj = rocm_participants[j].second;
                    if (!di.is_rocm() || !dj.is_rocm() || di == dj)
                        continue;
                    const bool obs_ij = dev_mgr.peerAccessAvailable(dj, di).value_or(false);
                    const bool obs_ji = dev_mgr.peerAccessAvailable(di, dj).value_or(false);
                    if (obs_ij && obs_ji &&
                        GPUExpertTransfer::prepareDirectPeerAccess(/*source=*/di, /*destination=*/dj) &&
                        GPUExpertTransfer::prepareDirectPeerAccess(/*source=*/dj, /*destination=*/di))
                    {
                        mutual[i][j] = true;
                        mutual[j][i] = true;
                    }
                }
            }

            // Switch-aware maximal clique partitioning (capped at kMaxMappedFollowerP2PPeers = 8).
            // All single-switch topologies (e.g., Switch #1 4xMI50) retain one full clique;
            // multi-switch topologies automatically split into local cliques when 2U < k_b * D.
            const auto member_cliques = moe_overlay_p2p::partitionSwitchAwareP2PCliques(
                mutual, /*switch_domains=*/{}, /*uplink_bw_mbps=*/0u, /*ddr_bw_mbps=*/0u,
                rocm::kMaxMappedFollowerP2PPeers);
            for (const auto &members : member_cliques)
            {
                const std::size_t clique_idx = cliques.size();
                Clique clique;
                clique.participant_ids.reserve(members.size());
                clique.devices.reserve(members.size());
                for (const std::size_t m : members)
                {
                    clique.participant_ids.push_back(rocm_participants[m].first);
                    clique.devices.push_back(rocm_participants[m].second);
                }

                const auto clique_size = static_cast<std::uint32_t>(members.size());
                const std::size_t slab_bytes =
                    rocm::MappedFollowerP2PSlabLayout::totalBytes(clamped_rows, d_model, clique_size);
                TransferEngine transfer_engine;
                for (std::uint32_t cid = 0u; cid < clique_size; ++cid)
                {
                    const int pid = clique.participant_ids[cid];
                    const DeviceId dev = clique.devices[cid];
                    auto buf = transfer_engine.allocateDeviceTransferBuffer(
                        slab_bytes, dev, /*peer_coherent=*/true);
                    if (!buf || !buf->isBound() || !buf->mutableDeviceData())
                    {
                        throw std::runtime_error(
                            "ROCm mapped follower in-switch P2P failed to allocate peer-coherent slab for " +
                            dev.toString());
                    }
                    IBackend *const backend = getBackendFor(dev);
                    auto &worker = GPUDeviceContextPool::instance().getContext(dev);
                    void *const init_stream = worker.defaultStream();
                    if (!backend || !init_stream)
                    {
                        throw std::runtime_error(
                            "ROCm mapped follower in-switch P2P lacks backend or worker stream for " +
                            dev.toString());
                    }
                    worker.submitAndWait([&] {
                        if (!backend->memset(
                                buf->mutableDeviceData(),
                                0,
                                rocm::MappedFollowerP2PSlabLayout::kControlBytes,
                                dev.gpu_ordinal(),
                                init_stream))
                        {
                            throw std::runtime_error(
                                "ROCm mapped follower in-switch P2P could not zero control block for " +
                                dev.toString());
                        }
                    });
                    slabs.emplace(
                        pid,
                        ParticipantSlab{
                            .device = dev,
                            .buffer = std::move(buf),
                            .clique_index = clique_idx,
                            .clique_id = cid,
                            .clique_size = clique_size,
                            .max_rows = static_cast<std::uint32_t>(clamped_rows),
                            .d_model = d_model,
                        });
                }
                LOG_INFO("[MoEOverlayROCmFollowerP2P] Admitted mutual-P2P clique #" << clique_idx
                         << " (K=" << clique_size << ", max_rows=" << clamped_rows
                         << ", d_model=" << d_model
                         << ", slab=" << (slab_bytes / 1024u) << " KiB/GPU)");
                cliques.push_back(std::move(clique));
            }
        }

        /**
         * @brief Build the exact per-`(shape, layer)` P2P binding for @p participant_id given the
         *        complete set of local participants guaranteed to execute the matching fused megakernel.
         *
         * Policy calibrated on Switch #1 `4×MI50` hardware (`UD-IQ1_S`, `UD-Q4_K_XL`, `Q8_0`):
         *   - `physical_rows > kMaxMappedFollowerSmallGroupedRows` (`M=17..512` Prefill): enables BOTH
         *     In-Switch Broadcast (`P0b`, `-250..350 us/L`) and In-Switch Return Pre-Fold (`P2b`,
         *     `-2,500..3,400 us/L` on MI50 + `4×` fewer CUDA leader ReturnFoldGate reads).
         *   - `physical_rows <= kMaxMappedFollowerSmallGroupedRows` (`M=2..16` Grouped): keeps
         *     `enable_flags = 0u` (direct host-mapped with Direct L2 `row_fixed32` accumulation `P2`
         *     + coalesced 16B `uint4` ExactQ8 reads, zero cross-GPU P2P barriers) because on small
         *     `M=2..16` payloads (`~10-30 KB`), 2 cross-GPU P2P barriers + peer load-skew add
         *     `+33 us/L` (`+1.6 ms/tx` on `f7/f15`) whereas direct L2 `row_fixed32` runs lock-free.
         *     Callers/tests may still pass explicit non-default @p enable_flags to test Grouped P2P.
         */
        [[nodiscard]] rocm::MappedFollowerInSwitchP2PBinding bindingFor(
            int participant_id,
            int physical_rows,
            int d_model,
            const std::vector<int> &fused_layer_participants,
            std::uint32_t enable_flags = 0xFFFFFFFFu) const noexcept
        {
            rocm::MappedFollowerInSwitchP2PBinding out{};
            if (enable_flags == 0xFFFFFFFFu)
            {
                enable_flags = (physical_rows > rocm::kMaxMappedFollowerSmallGroupedRows)
                    ? (rocm::kMappedFollowerP2PEnableBroadcast | rocm::kMappedFollowerP2PEnableReturnFold)
                    : 0u;
            }
            if (physical_rows < 2 || enable_flags == 0u)
                return out;
            const auto self_it = slabs.find(participant_id);
            if (self_it == slabs.end())
                return out;
            const auto &self_slab = self_it->second;
            if (static_cast<std::uint32_t>(physical_rows) > self_slab.max_rows ||
                d_model != self_slab.d_model)
                return out;

            const auto &clique = cliques[self_slab.clique_index];
            std::uint32_t count = 0u;
            std::uint32_t my_dense = 0u;
            bool found_self = false;
            for (std::uint32_t cid = 0u; cid < clique.participant_ids.size(); ++cid)
            {
                const int pid = clique.participant_ids[cid];
                if (std::find(fused_layer_participants.begin(), fused_layer_participants.end(), pid) ==
                    fused_layer_participants.end())
                    continue;
                const auto pit = slabs.find(pid);
                if (pit == slabs.end() || !pit->second.buffer || !pit->second.buffer->mutableDeviceData())
                    continue;
                if (pid == participant_id)
                {
                    my_dense = count;
                    found_self = true;
                }
                out.peer_clique_ids[count] = static_cast<std::uint8_t>(cid);
                out.peer_slabs[count] = static_cast<std::uint8_t *>(pit->second.buffer->mutableDeviceData());
                ++count;
            }
            if (!found_self || count < 2u)
                return rocm::MappedFollowerInSwitchP2PBinding{};

            out.peer_count = count;
            out.my_peer_id = my_dense;
            out.my_clique_id = self_slab.clique_id;
            out.max_rows = self_slab.max_rows;
            out.enable_flags = enable_flags;
            out.clique_size = self_slab.clique_size;
            return out;
        }
    };
} // namespace llaminar2

#endif // HAVE_ROCM
