/**
 * @file ROCmMappedFollowerMoEGrouped.h
 * @brief Single-kernel resident ROCm mapped-overlay follower megakernel for grouped M=2..16 and prefill M=17..512 rows.
 *
 * Extends the single-row ROCm mapped follower megakernel (`ROCmMappedFollowerMoE`) to:
 *   - Grouped MTP verifier & small-prefill buckets (`physical_rows` in `2..16`, `top_k <= 16`,
 *     `live_entries <= 256`): strict 0-ULP serial-row byte equivalence with M=1.
 *   - Prefill buckets (`physical_rows` in `17..512`, `top_k <= 16`, `live_entries <= 8192`):
 *     roofline 1-kernel-per-layer resident megakernel collapsing the 3-stage (~18-kernel/layer,
 *     ~869-node/48L) unfused follower chain into ONE cooperative resident kernel per layer (~51 nodes/48L),
 *     with zero-copy `ExactQ8` wire ingestion, 4-wave `Hot32` Gate+Up + fused register SwiGLU->SoA Q8,
 *     LDS-cached IQ/Q6_K/Q2_0 LUTs, full-`F` resident `2-Col x TM=16 DualOut` Down, and commutative/
 *     associative `int32` fixed-point accumulation directly to adaptive `int16/int32` PCIe returns.
 *
 * All specializations compile with zero memory register spills (`private_bytes == 0`) on both
 * `gfx906` and `gfx1100`, cover all 19 NativeQuantised codebooks (zero fallbacks), and support
 * arbitrary TP/CU/expert counts.
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/moe/DeviceMoEOverlayServiceTelemetry.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/rocm/gemm/ROCmResidentMoEFFN.h"
#include "kernels/rocm/moe/ROCmMappedFollowerMoE.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;
}

namespace llaminar2::rocm
{
    inline constexpr int kMaxMappedFollowerSmallGroupedRows = 16;
    inline constexpr int kMaxMappedFollowerGroupedRows = 512;
    inline constexpr int kMaxMappedFollowerGroupedTopK = 16;
    inline constexpr int kMaxMappedFollowerSmallGroupedEntries =
        kMaxMappedFollowerSmallGroupedRows * kMaxMappedFollowerGroupedTopK; // 256
    inline constexpr int kMaxMappedFollowerGroupedEntries =
        kMaxMappedFollowerGroupedRows * kMaxMappedFollowerGroupedTopK; // 8192
    inline constexpr int kMaxMappedFollowerPrefillExperts = 4096;

    /**
     * @brief Canonical sentinel value in `returned.row_wide_flags[row]` (defined in
     *        `MoEOverlayActivationPacketABI.h`) indicating this active row was associatively
     *        pre-folded in `int32` into a sibling P2P follower over the local switch fabric.
     */
    using llaminar2::kMoEOverlayRowWideFlagFoldedIntoPeer;

    /** @brief Maximum mutual-P2P ROCm followers in one in-switch broadcast/fold clique. */
    inline constexpr unsigned kMaxMappedFollowerP2PPeers = 8u;

    /** @brief Enable-mask bits for @ref MappedFollowerInSwitchP2PBinding::enable_flags. */
    inline constexpr std::uint32_t kMappedFollowerP2PEnableBroadcast = 1u << 0u;  ///< P0b striped host read + in-switch P2P broadcast.
    inline constexpr std::uint32_t kMappedFollowerP2PEnableReturnFold = 1u << 1u; ///< P2b associative int32 in-switch return pre-fold (`rw == 2`).

    /** @brief 128-byte aligned per-peer P0a mailbox slot written via posted P2P into each peer's uncached slab. */
    struct alignas(64) MappedFollowerP2PMailboxSlot
    {
        std::uint64_t active_mask[8]; ///< 512-bit mask of physical row IDs active (`se > sb`) on sender peer.
        std::uint32_t mode_flags;     ///< Bit 0: P0b eligible, Bit 1: P2b eligible, Bit 2: aborted.
        std::uint32_t active_row_cnt; ///< Diagnostic active-row count published by sender peer.
        std::uint64_t pad0[7];        ///< Isolates each peer's mailbox on 2 dedicated 64B cache lines.
    };
    static_assert(sizeof(MappedFollowerP2PMailboxSlot) == 128u && alignof(MappedFollowerP2PMailboxSlot) == 64u);

    /** @brief 64-byte aligned per-peer P2b wide-row bitmask (`1` = int32 wide row pushed, `0` = int16 narrow row). */
    struct alignas(64) MappedFollowerP2PWideMaskSlot
    {
        std::uint64_t wide_mask[8]; ///< Bit `rid` set iff peer pushed int32 for physical row `rid`.
    };
    static_assert(sizeof(MappedFollowerP2PWideMaskSlot) == 64u && alignof(MappedFollowerP2PWideMaskSlot) == 64u);

    /**
     * @brief Uncached (`peer_coherent`) sync, epoch, and mailbox control block at offset 0 of each peer's P2P slab.
     *
     * Every peer `q` writes strictly to its own permanent clique slot (`peer_flags[q_cid]`,
     * `mailbox[slot][q_cid]`, `p2b_wide_mask[q_cid]`), avoiding false sharing and cross-PCIe atomics.
     * Per-peer-pair monotonic epoch counters (`local_epochs`) remain lockstep even when different
     * layers activate distinct subsets of the clique.
     */
    struct alignas(64) MappedFollowerP2PControl
    {
        struct alignas(64) LocalPairEpochs
        {
            std::uint64_t p0a_epoch[kMaxMappedFollowerP2PPeers];
            std::uint64_t p0b_push_epoch[kMaxMappedFollowerP2PPeers];
            std::uint64_t p2b_push_epoch[kMaxMappedFollowerP2PPeers];
            std::uint64_t p2b_done_epoch[kMaxMappedFollowerP2PPeers];
        };
        struct alignas(64) PeerFlagLine
        {
            std::uint64_t p0a_epoch;      ///< Peer finished writing `mailbox[ep & 1][peer_cid]`.
            std::uint64_t p0b_push_epoch; ///< Peer finished pushing its `1/K` ExactQ8 rows into our `hidden_inbox`.
            std::uint64_t p2b_push_epoch; ///< Peer finished pushing non-owner `row_fixed32` + `p2b_wide_mask`.
            std::uint64_t p2b_done_epoch; ///< Peer finished reading its inboxes (safe for next layer to overwrite).
            std::uint64_t pad[4];
        };
        LocalPairEpochs local_epochs;                                              ///< Owning-GPU-private pair epoch counters (256 B).
        PeerFlagLine peer_flags[kMaxMappedFollowerP2PPeers];                       ///< Remote-written arrival lines (512 B).
        MappedFollowerP2PMailboxSlot mailbox[2][kMaxMappedFollowerP2PPeers];       ///< Double-buffered P0a mailboxes (2,048 B).
        MappedFollowerP2PWideMaskSlot p2b_wide_mask[kMaxMappedFollowerP2PPeers];   ///< Per-peer P2b wide-row bitmasks (512 B).
    };
    static_assert(alignof(MappedFollowerP2PControl) == 64u);

    /**
     * @brief Byte layout of one participant's persistent `peer_coherent` (uncached) in-switch P2P exchange slab.
     *
     * Allocated once per ROCm follower GPU in a mutual-P2P clique via `TransferEngine::allocateDeviceTransferBuffer`
     * with `peer_coherent = true` (`hipDeviceMallocUncached`) and reused serially across all shapes/layers.
     * All cross-GPU data movement uses posted P2P writes into the recipient's uncached inbox followed by
     * local HBM2 reads (`~28.5 GB/s` full-bisection on Gen4 switch fabrics).
     */
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_ROCM_FOLLOWER_HD __host__ __device__
#else
#define LLAMINAR_ROCM_FOLLOWER_HD
#endif

    struct MappedFollowerP2PSlabLayout
    {
        static LLAMINAR_ROCM_FOLLOWER_HD constexpr std::size_t align64(std::size_t v) noexcept
        {
            return (v + 63u) & ~std::size_t(63u);
        }
        static constexpr std::size_t kControlOffset = 0u;
        static constexpr std::size_t kControlBytes =
            (sizeof(MappedFollowerP2PControl) + 63u) & ~std::size_t(63u);

        static LLAMINAR_ROCM_FOLLOWER_HD constexpr std::size_t hiddenRowBytes(int d_model) noexcept
        {
            const std::size_t blocks = static_cast<std::size_t>(d_model) / 32u;
            return align64(static_cast<std::size_t>(d_model) + blocks * sizeof(float));
        }

        static LLAMINAR_ROCM_FOLLOWER_HD constexpr std::size_t hiddenInboxOffset() noexcept
        {
            return kControlOffset + kControlBytes;
        }

        static LLAMINAR_ROCM_FOLLOWER_HD constexpr std::size_t hiddenInboxBytes(int max_rows, int d_model) noexcept
        {
            return align64(static_cast<std::size_t>(max_rows) * hiddenRowBytes(d_model));
        }

        static LLAMINAR_ROCM_FOLLOWER_HD constexpr std::size_t returnRowBytes(int d_model) noexcept
        {
            return align64(static_cast<std::size_t>(d_model) * sizeof(std::int32_t));
        }

        static LLAMINAR_ROCM_FOLLOWER_HD constexpr std::size_t returnInboxOffset(int max_rows, int d_model) noexcept
        {
            return hiddenInboxOffset() + hiddenInboxBytes(max_rows, d_model);
        }

        static LLAMINAR_ROCM_FOLLOWER_HD constexpr std::size_t returnInboxBytes(
            int max_rows, int d_model, unsigned clique_size) noexcept
        {
            const std::size_t slots = (clique_size > 1u) ? static_cast<std::size_t>(clique_size - 1u) : 0u;
            return align64(slots * static_cast<std::size_t>(max_rows) * returnRowBytes(d_model));
        }

        static LLAMINAR_ROCM_FOLLOWER_HD constexpr std::size_t totalBytes(
            int max_rows, int d_model, unsigned clique_size) noexcept
        {
            return returnInboxOffset(max_rows, d_model) + returnInboxBytes(max_rows, d_model, clique_size);
        }
    };

    /**
     * @brief Immutable device-visible binding describing a follower's active in-switch P2P peer group.
     *
     * When `peer_count < 2` (singleton GPU or no mutual P2P), kernels execute the exact direct
     * host-mapped path with zero overhead. When `2 <= peer_count <= kMaxMappedFollowerP2PPeers`,
     * all listed peers are guaranteed by graph construction to execute the matching `(shape, layer)`
     * megakernel in lockstep.
     */
    struct alignas(16) MappedFollowerInSwitchP2PBinding
    {
        std::uint32_t peer_count = 0u;      ///< 0 = disabled; 2..8 = active mutual-P2P group size.
        std::uint32_t my_peer_id = 0u;      ///< Dense peer index `0 .. peer_count - 1` within this active group.
        std::uint32_t my_clique_id = 0u;    ///< Permanent clique slot `0 .. clique_size - 1` (addresses flags/inboxes).
        std::uint32_t max_rows = 0u;        ///< Row capacity stride of `return_inbox` per peer slot (`>= physical_rows`).
        std::uint32_t enable_flags = 0u;    ///< Bitmask of `kMappedFollowerP2PEnable*`.
        std::uint32_t clique_size = 0u;     ///< Total permanent clique size (`>= peer_count`).
        std::uint8_t peer_clique_ids[kMaxMappedFollowerP2PPeers]{}; ///< Permanent clique slot for each peer `0..peer_count-1`.
        std::uint8_t *peer_slabs[kMaxMappedFollowerP2PPeers]{};     ///< Uncached P2P slab base for each peer `0..peer_count-1`.

        [[nodiscard]] LLAMINAR_ROCM_FOLLOWER_HD constexpr bool active() const noexcept
        {
            return peer_count >= 2u && peer_count <= kMaxMappedFollowerP2PPeers && enable_flags != 0u;
        }
    };
#undef LLAMINAR_ROCM_FOLLOWER_HD

    /** @brief L2-resident multi-row broadcast header written by Block 0 before Barrier 0 (M=2..16). */
    struct alignas(64) MappedFollowerGroupedHeader
    {
        std::uint32_t live_rows;
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t expert_count;
        std::uint32_t use_prefill_wire;
        std::uint32_t num_groups;
        std::uint32_t next_gu_tile;
        std::uint32_t next_dn_tile;
        std::uint32_t p0b_push_done;    ///< L2 agent counter: CTAs that finished P0b P2P row pushes.
        std::uint32_t p0b_peer_ready;   ///< L2 agent flag: Block 0 completed P0b cross-GPU peer sync.
        std::uint32_t p2b_push_done;    ///< L2 agent counter: active P2b CTAs that finished non-owner P2P pushes.
        std::uint32_t p2b_mask_ready;   ///< L2 agent flag: Block 0 published wide mask & completed P2b peer sync.
        std::uint32_t p2b_fold_done;    ///< L2 agent counter: active P2b CTAs that finished owner fold / PCIe stores.
        std::uint32_t pad_sync;
        std::uint32_t p2p_active_flags; ///< Bit 0: P0b active, Bit 1: P2b active, Bit 2: P2P participating, Bit 3: valid_empty.
        std::uint32_t p2p_union_count;  ///< Distinct physical rows active across >= 1 P2P peer.
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::int32_t entry_offsets[kMaxMappedFollowerSmallGroupedRows + 1];
        std::int32_t row_ids[kMaxMappedFollowerSmallGroupedRows];
        std::int32_t pad1[3];
        std::int32_t entry_row[kMaxMappedFollowerSmallGroupedEntries];
        std::int32_t experts[kMaxMappedFollowerSmallGroupedEntries];
        float weights[kMaxMappedFollowerSmallGroupedEntries];
        std::int32_t original_slots[kMaxMappedFollowerSmallGroupedEntries];
        std::int32_t group_expert[kMaxMappedFollowerSmallGroupedEntries];
        std::uint16_t group_begin[kMaxMappedFollowerSmallGroupedEntries];
        std::uint16_t grouped_entry_idx[kMaxMappedFollowerSmallGroupedEntries];
        std::uint8_t group_cnt[kMaxMappedFollowerSmallGroupedEntries];
        // Compact in-switch P2P routing tables (M <= 16 -> ~224 B total in L2)
        std::uint64_t p2p_my_mask[8];
        std::uint64_t p2p_my_pushed_wide_mask[8];
        std::uint16_t p2p_union_rows[kMaxMappedFollowerSmallGroupedRows];
        std::int16_t p2p_rid_to_local_row[kMaxMappedFollowerSmallGroupedRows];
        std::int8_t p2p_rid_reader[kMaxMappedFollowerSmallGroupedRows];
        std::int8_t p2p_rid_owner[kMaxMappedFollowerSmallGroupedRows];
        std::uint8_t p2p_rid_peer_mask[kMaxMappedFollowerSmallGroupedRows];
    };
    static_assert(alignof(MappedFollowerGroupedHeader) == 64u);

    /** @brief L2-resident prefill broadcast & CSR tile-directory header (M=17..512, <= 8192 entries). */
    struct alignas(64) MappedFollowerPrefillHeader
    {
        std::uint32_t live_rows;
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t active_row_count;
        std::uint32_t expert_count;
        std::uint32_t use_prefill_wire;
        std::uint32_t num_tiles;
        std::uint32_t next_gu_tile;
        std::uint32_t next_dn_tile;
        std::uint32_t p2p_active_flags; ///< Bit 0: P0b active, Bit 1: P2b active, Bit 2: P2P participating, Bit 3: valid_empty.
        std::uint32_t p2p_union_count;  ///< Distinct physical rows active across >= 1 P2P peer.
        std::uint32_t pad0;
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::uint64_t *hist_sel;
        std::uint64_t *hist_loc;

        // Per-row metadata (M <= 512)
        std::int32_t entry_offsets[kMaxMappedFollowerGroupedRows + 1];
        std::int32_t row_ids[kMaxMappedFollowerGroupedRows];
        std::int32_t row_to_active[kMaxMappedFollowerGroupedRows];
        std::int32_t active_to_row[kMaxMappedFollowerGroupedRows];
        std::int32_t active_orig0[kMaxMappedFollowerGroupedRows];

        // Compact in-switch P2P routing tables (M <= 512 -> ~3.7 KB in L2)
        std::uint64_t p2p_my_mask[8];
        std::uint64_t p2p_my_pushed_wide_mask[8];
        std::uint16_t p2p_union_rows[kMaxMappedFollowerGroupedRows];
        std::int16_t p2p_rid_to_local_row[kMaxMappedFollowerGroupedRows];
        std::int8_t p2p_rid_reader[kMaxMappedFollowerGroupedRows];
        std::int8_t p2p_rid_owner[kMaxMappedFollowerGroupedRows];
        std::uint8_t p2p_rid_peer_mask[kMaxMappedFollowerGroupedRows];

        // Per-expert CSR metadata (E <= 4096)
        std::uint32_t expert_counts[kMaxMappedFollowerPrefillExperts];
        std::uint32_t expert_offsets[kMaxMappedFollowerPrefillExperts];
        std::uint32_t expert_write_cursor[kMaxMappedFollowerPrefillExperts];

        // Per-entry metadata (entries <= 8192)
        std::int32_t entry_experts[kMaxMappedFollowerGroupedEntries];
        float entry_weights[kMaxMappedFollowerGroupedEntries];
        std::int32_t entry_orig_slots[kMaxMappedFollowerGroupedEntries];
        std::uint16_t entry_row[kMaxMappedFollowerGroupedEntries];
        std::uint16_t sorted_entry_idx[kMaxMappedFollowerGroupedEntries];

        // Packed TM=16 tiles: low 16 bits = expert_id, high 16 bits = frow within expert CSR span.
        // Full 16-row tiles emitted first, partial tail tiles last to minimize wave-tail stragglers.
        std::uint32_t packed_tiles[kMaxMappedFollowerGroupedEntries];
    };
    static_assert(alignof(MappedFollowerPrefillHeader) == 64u);

    /**
     * @brief Byte layout of the serialized per-participant prefill follower scratch buffer (M=17..512).
     *
     * Uses compact SoA int8/scale/sum layout (`~11.2 MiB` total for `M=512, top_k=10, H=2560, F=640`)
     * plus `row_fixed32` (`5.24 MiB`) for commutative/associative fixed-point accumulation without
     * touching `local_canonical_route_contributions_fp32` (`52.4 MiB` HBM2 traffic eliminated).
     */
    struct MappedFollowerPrefillScratchLayout
    {
        static constexpr std::size_t align64(std::size_t v) noexcept { return (v + 63u) & ~std::size_t(63u); }
        static constexpr std::size_t kBarrierOffset = 0u;
        static constexpr std::size_t kHeaderOffset = 64u;
        static constexpr std::size_t kHeaderBytes =
            (sizeof(MappedFollowerPrefillHeader) + 63u) & ~std::size_t(63u);

        static constexpr std::size_t hiddenQ8Offset() noexcept { return kHeaderOffset + kHeaderBytes; }
        static constexpr std::size_t hiddenQ8Bytes(int max_rows, int d_model) noexcept
        {
            return align64(static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(d_model));
        }
        static constexpr std::size_t hiddenScOffset(int max_rows, int d_model) noexcept
        {
            return hiddenQ8Offset() + hiddenQ8Bytes(max_rows, d_model);
        }
        static constexpr std::size_t hiddenScBytes(int max_rows, int d_model) noexcept
        {
            return align64(static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(d_model / 32) * sizeof(float));
        }
        static constexpr std::size_t hiddenSmOffset(int max_rows, int d_model) noexcept
        {
            return hiddenScOffset(max_rows, d_model) + hiddenScBytes(max_rows, d_model);
        }
        static constexpr std::size_t hiddenSmBytes(int max_rows, int d_model) noexcept
        {
            return align64(static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(d_model / 32) * sizeof(std::int32_t));
        }
        static constexpr std::size_t actQ8Offset(int max_rows, int d_model) noexcept
        {
            return hiddenSmOffset(max_rows, d_model) + hiddenSmBytes(max_rows, d_model);
        }
        static constexpr std::size_t actQ8Bytes(int max_rows, int top_k, int intermediate) noexcept
        {
            return align64(static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(top_k) *
                           static_cast<std::size_t>(intermediate));
        }
        static constexpr std::size_t actScOffset(int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            return actQ8Offset(max_rows, d_model) + actQ8Bytes(max_rows, top_k, intermediate);
        }
        static constexpr std::size_t actScBytes(int max_rows, int top_k, int intermediate) noexcept
        {
            return align64(static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(top_k) *
                           static_cast<std::size_t>(intermediate / 32) * sizeof(float));
        }
        static constexpr std::size_t actSmOffset(int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            return actScOffset(max_rows, d_model, top_k, intermediate) + actScBytes(max_rows, top_k, intermediate);
        }
        static constexpr std::size_t actSmBytes(int max_rows, int top_k, int intermediate) noexcept
        {
            return align64(static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(top_k) *
                           static_cast<std::size_t>(intermediate / 32) * sizeof(std::int32_t));
        }
        static constexpr std::size_t rowFixed32Offset(int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            return actSmOffset(max_rows, d_model, top_k, intermediate) + actSmBytes(max_rows, top_k, intermediate);
        }
        static constexpr std::size_t rowFixed32Bytes(int max_rows, int d_model) noexcept
        {
            return align64(static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(d_model) * sizeof(std::int32_t));
        }
        static constexpr std::size_t totalBytes(int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            return rowFixed32Offset(max_rows, d_model, top_k, intermediate) + rowFixed32Bytes(max_rows, d_model);
        }
    };

    /**
     * @brief Byte layout of the serialized per-participant grouped/prefill follower scratch buffer.
     *
     * Keeps the compact `< 2 MiB` footprint when `max_rows <= 16` (`~475 KiB` for `M=16, top_k=10, H=2560, F=640`)
     * and scales smoothly to `MappedFollowerPrefillScratchLayout` (`~11.2 MiB`) when `max_rows > 16`.
     */
    struct MappedFollowerGroupedScratchLayout
    {
        static constexpr std::size_t kBarrierOffset = 0u;
        static constexpr std::size_t kHeaderOffset = 64u;
        static constexpr std::size_t kHeaderBytes =
            (sizeof(MappedFollowerGroupedHeader) + 63u) & ~std::size_t(63u);
        static constexpr std::size_t kHiddenQ8Offset = kHeaderOffset + kHeaderBytes;

        static constexpr std::size_t hiddenRowQ8Bytes(int d_model) noexcept
        {
            const std::size_t blocks = static_cast<std::size_t>(d_model) / 32u;
            return ((blocks * 48u) + 63u) & ~std::size_t(63u);
        }

        static constexpr std::size_t hiddenQ8Bytes(int max_rows, int d_model) noexcept
        {
            return static_cast<std::size_t>(max_rows) * hiddenRowQ8Bytes(d_model);
        }

        static constexpr std::size_t gatePartialsOffset(int max_rows, int d_model) noexcept
        {
            return kHiddenQ8Offset + hiddenQ8Bytes(max_rows, d_model);
        }

        static constexpr std::size_t rowFixed32Offset(
            int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            if (max_rows > kMaxMappedFollowerSmallGroupedRows)
            {
                return MappedFollowerPrefillScratchLayout::rowFixed32Offset(
                    max_rows, d_model, top_k, intermediate);
            }
            const std::size_t gate_bytes =
                static_cast<std::size_t>(max_rows) *
                static_cast<std::size_t>(top_k) *
                static_cast<std::size_t>(intermediate) * sizeof(float);
            return ((gatePartialsOffset(max_rows, d_model) + gate_bytes) + 63u) & ~std::size_t(63u);
        }

        static constexpr std::size_t rowFixed32Bytes(int max_rows, int d_model) noexcept
        {
            return ((static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(d_model) * sizeof(std::int32_t)) + 63u) &
                   ~std::size_t(63u);
        }

        static constexpr std::size_t totalBytes(
            int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            if (max_rows > kMaxMappedFollowerSmallGroupedRows)
            {
                return MappedFollowerPrefillScratchLayout::totalBytes(
                    max_rows, d_model, top_k, intermediate);
            }
            return ((rowFixed32Offset(max_rows, d_model, top_k, intermediate) +
                     rowFixed32Bytes(max_rows, d_model)) + 63u) & ~std::size_t(63u);
        }
    };

    /** @brief Frozen arguments for one layer of the grouped M=2..16 ROCm mapped follower megakernel. */
    struct MappedFollowerMoEGroupedArgs
    {
        std::uint32_t *barrier_state = nullptr;
        MappedFollowerGroupedHeader *scratch_header = nullptr;
        void *scratch_hidden_q8 = nullptr;           ///< `physical_rows * hiddenRowQ8Bytes(H)` L2 Q8 scratch.
        float *scratch_gate_partials = nullptr;      ///< `physical_rows * top_k * F` FP32 SwiGLU scratch.
        std::int32_t *scratch_row_fixed32 = nullptr; ///< `[physical_rows, H]` L2 associative fixed-point row accum.
        MoEOverlayActivationDispatchConsumeLaunch dispatch_packet{};
        MoEOverlayActivationTimelineWaitDeviceBinding dispatch_acquire{};
        MoEOverlayActivationReturnPackLaunch return_packet{};
        MoEOverlayActivationTimelinePublishDeviceBinding return_publication{};
        MoEOverlayActivationTimelineWaitDeviceBinding admission_acquire{};
        DeviceMoELayerRuntime *runtime = nullptr;
        DeviceMoEOverlayServiceTelemetryCell *service_telemetry_layer = nullptr;
        DeviceMoEOverlayServiceTelemetrySample *service_telemetry_sample = nullptr;
        const MoEOverlayInferenceGraphRole *service_graph_role = nullptr;
        std::uint64_t wall_clock_ns_per_tick_q32 = 0u;
        int physical_rows = 0;
        int hidden_columns = 0;
        int routed_columns = 0;
        int experts = 0;
        int top_k = 0;
        ResidentMoEPartitionPolicy routed_gate_policy{};
        ResidentMoEPartitionPolicy routed_down_policy{};
        std::uint32_t gate_execution_mask = 0u;
        std::uint32_t down_execution_mask = 0u;
        std::uint32_t max_group_c = 4u;
        std::uint8_t has_admission_acquire = 0u;
        std::uint8_t observe_histogram = 1u;
        MappedFollowerInSwitchP2PBinding p2p{};
    };

    /** @brief Frozen arguments for one layer of the prefill M=17..512 ROCm mapped follower megakernel. */
    struct MappedFollowerMoEPrefillArgs
    {
        std::uint32_t *barrier_state = nullptr;
        MappedFollowerPrefillHeader *scratch_header = nullptr;
        std::int8_t *scratch_hidden_q8 = nullptr;    ///< `[physical_rows, H]` SoA int8 hidden codes.
        float *scratch_hidden_sc = nullptr;          ///< `[physical_rows, H/32]` FP32 block scales.
        std::int32_t *scratch_hidden_sm = nullptr;   ///< `[physical_rows, H/32]` int32 block sums.
        std::int8_t *scratch_act_q8 = nullptr;       ///< `[physical_rows * top_k, F]` SoA int8 SwiGLU codes.
        float *scratch_act_sc = nullptr;             ///< `[physical_rows * top_k, F/32]` FP32 SwiGLU scales.
        std::int32_t *scratch_act_sm = nullptr;      ///< `[physical_rows * top_k, F/32]` int32 SwiGLU sums.
        std::int32_t *scratch_row_fixed32 = nullptr; ///< `[physical_rows, H]` commutative fixed-point row accum.
        MoEOverlayActivationDispatchConsumeLaunch dispatch_packet{};
        MoEOverlayActivationTimelineWaitDeviceBinding dispatch_acquire{};
        MoEOverlayActivationReturnPackLaunch return_packet{};
        MoEOverlayActivationTimelinePublishDeviceBinding return_publication{};
        MoEOverlayActivationTimelineWaitDeviceBinding admission_acquire{};
        DeviceMoELayerRuntime *runtime = nullptr;
        DeviceMoEOverlayServiceTelemetryCell *service_telemetry_layer = nullptr;
        DeviceMoEOverlayServiceTelemetrySample *service_telemetry_sample = nullptr;
        const MoEOverlayInferenceGraphRole *service_graph_role = nullptr;
        std::uint64_t wall_clock_ns_per_tick_q32 = 0u;
        int physical_rows = 0;
        int hidden_columns = 0;
        int routed_columns = 0;
        int experts = 0;
        int top_k = 0;
        std::uint32_t gate_execution_mask = 0u;
        std::uint32_t down_execution_mask = 0u;
        std::uint8_t has_admission_acquire = 0u;
        std::uint8_t observe_histogram = 1u;
        MappedFollowerInSwitchP2PBinding p2p{};
    };

    /** @brief Lookup Shard 0 grouped follower specializations (M=2..16 standard K-quants & legacy). */
    const void *fastMappedFollowerMoEGroupedShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Lookup Shard 1 grouped follower specializations (M=2..16 IQ1/IQ2/IQ3/IQ4 & Unsloth mixed pairs). */
    const void *fastMappedFollowerMoEGroupedShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Return the explicit slow dynamic compatibility-layer grouped follower kernel (M=2..16). */
    const void *fastMappedFollowerMoEGroupedCompatFunction() noexcept;

    /** @brief Lookup only compile-time specialized non-compat grouped follower kernels (M=2..16). */
    inline const void *fastMappedFollowerMoEGroupedSpecializedFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = fastMappedFollowerMoEGroupedShard0Function(gate_mask, down_mask))
            return fn;
        return fastMappedFollowerMoEGroupedShard1Function(gate_mask, down_mask);
    }

    /** @brief Return whether @p fn is the slow dynamic compatibility-layer grouped follower kernel (M=2..16). */
    inline bool isFastMappedFollowerMoEGroupedCompatFunction(const void *fn) noexcept
    {
        return fn != nullptr && fn == fastMappedFollowerMoEGroupedCompatFunction();
    }

    /** @brief Resolve the compiled grouped follower kernel (specialized first, then slow compat layer). */
    inline const void *fastMappedFollowerMoEGroupedKernelFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = fastMappedFollowerMoEGroupedSpecializedFunction(gate_mask, down_mask))
            return fn;
        if (gate_mask != 0u && down_mask != 0u)
            return fastMappedFollowerMoEGroupedCompatFunction();
        return nullptr;
    }

    /** @brief Lookup Shard 0 prefill follower specializations (M=17..512 standard K-quants & legacy). */
    const void *fastMappedFollowerMoEPrefillShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Lookup Shard 1 prefill follower specializations (M=17..512 IQ1/IQ2/IQ3/IQ4 & Unsloth mixed pairs). */
    const void *fastMappedFollowerMoEPrefillShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Return the explicit slow dynamic compatibility-layer prefill follower kernel (M=17..512). */
    const void *fastMappedFollowerMoEPrefillCompatFunction() noexcept;

    /** @brief Lookup only compile-time specialized non-compat prefill follower kernels (M=17..512). */
    inline const void *fastMappedFollowerMoEPrefillSpecializedFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = fastMappedFollowerMoEPrefillShard0Function(gate_mask, down_mask))
            return fn;
        return fastMappedFollowerMoEPrefillShard1Function(gate_mask, down_mask);
    }

    /** @brief Return whether @p fn is the slow dynamic compatibility-layer prefill follower kernel (M=17..512). */
    inline bool isFastMappedFollowerMoEPrefillCompatFunction(const void *fn) noexcept
    {
        return fn != nullptr && fn == fastMappedFollowerMoEPrefillCompatFunction();
    }

    /** @brief Resolve the compiled prefill follower kernel (specialized first, then slow compat layer). */
    inline const void *fastMappedFollowerMoEPrefillKernelFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = fastMappedFollowerMoEPrefillSpecializedFunction(gate_mask, down_mask))
            return fn;
        if (gate_mask != 0u && down_mask != 0u)
            return fastMappedFollowerMoEPrefillCompatFunction();
        return nullptr;
    }

    /** @brief Validate geometry, resolve partition policies, and cold-admit the M=2..16 grouped follower megakernel. */
    PreparedMappedFollowerMoE prepareMappedFollowerMoEGrouped(
        DeviceId device,
        MappedFollowerMoEGroupedArgs &args,
        std::uint64_t generation);

    /** @brief Record the prepared M=2..16 grouped follower megakernel on an exact non-default HIP stream. */
    void launchMappedFollowerMoEGrouped(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEGroupedArgs &args,
        void *stream,
        std::uint64_t generation);

    /** @brief Validate geometry and cold-admit the M=17..512 prefill follower megakernel (0B spills). */
    PreparedMappedFollowerMoE prepareMappedFollowerMoEPrefill(
        DeviceId device,
        MappedFollowerMoEPrefillArgs &args,
        std::uint64_t generation);

    /** @brief Record the prepared M=17..512 prefill follower megakernel on an exact non-default HIP stream. */
    void launchMappedFollowerMoEPrefill(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEPrefillArgs &args,
        void *stream,
        std::uint64_t generation);

} // namespace llaminar2::rocm
