/**
 * @file ROCmMappedFollowerMoEPrefillBody.hip.inc
 * @brief Resident 256-thread (3 CTA/CU = 12w/CU on gfx906) roofline ROCm mapped-overlay
 *        follower megakernel body for prefill buckets (`M = 17..512`, `top_k <= 16`).
 *
 * Collapses the 3-stage (~18-kernel/layer, ~869-node/48L) unfused MI50 prefill follower chain
 * (`DispatchConsume -> prepareExpertGroups -> rocmMoE_grouped_prefill_pipeline -> ReturnPack`)
 * into ONE cooperative resident kernel per layer (~51 nodes/48L) with strict `0-ULP` (`memcmp == 0`)
 * parity against `M=1` serial decode across all 19 codebooks:
 *   - Phase 0a: Parallel 256-thr PCIe metadata burst, protocol validation, parallel local filter,
 *     histogram update, active-row compaction, parallel CSR counting-sort, and full-first `TM=16`
 *     tile directory build.
 *   - Phase 0b: Zero-copy `ExactQ8` wire -> SoA `(hidden_q8, hidden_sc, hidden_sm)` across all CTAs
 *     (eliminating the `5.24 MiB` FP32 write + read round-trip) + parallel zeroing of only active
 *     rows in L2-resident `row_fixed32`.
 *   - Phase 1 (`Hot16-Exact0ULP`): 4-wave cooperative `128-col x TM=16` Gate+Up (`wave 0/2 = Gate 64 cols`,
 *     `wave 1/3 = Up 64 cols`) with 1-shot division-free `KB=8 x TM=16` bank-conflict-free `sA` staging,
 *     pure GFX9 `aux=2` SLC streaming (zero `vmcnt(0)` prefetch kill), pre-issued `sScale`/`sMeta` LDS
 *     loads overlapping `v_dot4_i32_i8`, hoisted `SuperblockCoded(0x80)` superblock loads, exact
 *     `device_native_quantised_contract` non-FMA RN accumulation folded across `ordered_k_partitions=16`
 *     into `(total[16], part[16])` (`32` VGPRs total -> `VGPR=65..72`, `0B` spills, `3 CTAs/CU`),
 *     zero-divergence split `GateCB != UpCB` (wave-uniform `wave & 1`), and single-shot cooperative LDS
 *     branchless bit-exact `device_swiglu_contract::swigluValue` -> SoA Q8 emission.
 *   - Phase 2 (`SingleOut-TM16-Exact0ULP`): Unified all-19-codebook `256-col x TM=16` Down (`KB=8`,
 *     superblock-aligned) with exact `ordered_k_partitions=16` RN fold, pure GFX9 `aux=2` SLC streaming
 *     (keeping `act_q8` & `row_fixed32` 100% L2-resident), pure-register `v_perm_b32` `Q2_0`, and
 *     commutative/associative `int32` fixed-point `atomicAdd` into L2-resident `row_fixed32`.
 *   - Phase 2b: Single-pass L2-cached `row_fixed32` -> adaptive `int16`/`int32` nontemporal PCIe pack.
 *   - Phase 3: Return metadata publication, system release fence, and device service telemetry.
 */
#pragma once

#include "ROCmMappedFollowerMoEGrouped.h"
#include "ROCmMappedFollowerMoEGroupedBody.hip.inc"
#include "ROCmMappedFollowerMoEPrefillFast.hip.inc"
#include "ROCmMappedFollowerInSwitchP2P.cuh"

namespace llaminar2::rocm::mapped_follower_moe_prefill
{
    using namespace llaminar2::rocm::fast_full_hc_ffn;
    using namespace llaminar2::rocm::mapped_follower_moe;
    using namespace llaminar2::rocm::mapped_follower_moe_grouped;
    using namespace llaminar2::rocm::mapped_follower_p2p;

    inline constexpr int kPrefillTM = 16;
    inline constexpr int kPrefillKB = 8;
    inline constexpr unsigned kPrefillTileBuckets = 5u; // [0]:16, [1]:9..15, [2]:5..8, [3]:2..4, [4]:1
    inline constexpr unsigned kPrefillDescWords =
        sizeof(MoEOverlayActivationPayloadDescriptor) / sizeof(std::uint64_t);

    static_assert(
        kMaxMappedFollowerGroupedEntries <= 65535,
        "LDS uint16_t expert_counts/expert_write_cursor requires max entries <= 65535 (no 16-bit carry)");

    /** @brief Map tile row count (1..16) to descending-work scheduling bucket (0=largest .. 4=smallest). */
    __device__ __forceinline__ unsigned pfTileBucket(unsigned rows) noexcept
    {
        if (rows >= 16u) return 0u;
        if (rows >= 9u)  return 1u;
        if (rows >= 5u)  return 2u;
        if (rows >= 2u)  return 3u;
        return 4u;
    }

    /** @brief Phase-local kernarg field loader for arg 0 (MappedFollowerMoEPrefillArgs). */
#define LLAMINAR_PFOLLOWER_FIELD(Field) \
    phaseKernargField<MappedFollowerMoEPrefillArgs, decltype(MappedFollowerMoEPrefillArgs::Field), \
        offsetof(MappedFollowerMoEPrefillArgs, Field)>()

    /** @brief Compact header fields broadcast to every CTA after Barrier 0. */
    struct alignas(16) PrefillHeaderLds
    {
        std::uint32_t live_rows;
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t active_row_count;
        std::uint32_t expert_count;
        std::uint32_t use_prefill_wire;
        std::uint32_t num_tiles;
        std::int32_t wi;
        std::uint32_t p2p_active_flags;
        std::uint32_t p2p_union_count;
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::uint64_t *hist_sel;
        std::uint64_t *hist_loc;
    };

    /** @brief Phase-exclusive static LDS strictly <= 21,504 B (exact 3 CTAs/CU on gfx906). */
    struct alignas(16) PrefillSharedLds
    {
        PrefillHeaderLds hdr;
        union alignas(16)
        {
            struct
            {
                std::uint64_t desc_words[kPrefillDescWords];
                std::uint64_t dispatch_timeline;
                std::uint32_t scan_buf[256];
                std::uint32_t bucket_scan[kPrefillTileBuckets][256]; // 5,120 B (5-bucket descending rows)
                std::uint32_t bucket_base[kPrefillTileBuckets];
                std::uint32_t wave_sums[8]; // supports both Wave64 (4 waves) and Wave32 (8 waves)
                alignas(16) std::int32_t row_ids[kMaxMappedFollowerGroupedRows];
                alignas(16) std::int32_t entry_offsets[kMaxMappedFollowerGroupedRows + 1];
                alignas(16) std::uint16_t expert_counts[kMaxMappedFollowerPrefillExperts]; // 8,192 B (reused as LDS cursor!)
                std::uint64_t union_masks[8];
                std::uint32_t union_word_base[8];
                std::uint32_t active_row_count;
                std::uint32_t valid_active_flag;
                std::uint32_t valid_empty_flag;
                std::uint32_t bad_row_flag;
            } p0; // ~18,688 B <= 20,480 B

            struct
            {
                alignas(16) uint4 q8_stage[256]; // 4,096 B (fallback coalesced ExactQ8 staging for H > 3584)
            } p0b;

            struct
            {
                struct alignas(16) SABlock32
                {
                    int4 a[kPrefillTM][2]; // 512 B (TM=16)
                    int4 pad;              // +16 B = 528 B (16B mod 128B -> zero staging bank conflicts!)
                };
                union alignas(16)
                {
                    struct
                    {
                        SABlock32 sA[kPrefillKB]; // 4,224 B
                        union alignas(16)
                        {
                            float2 sMeta[kPrefillKB][kPrefillTM]; // 1,024 B (asym)
                            float sScale[kPrefillKB][kPrefillTM]; // 512 B (sym / dual-sym)
                        };
                        int sIdx[kPrefillTM]; // 64 B
                    } comp; // 5,312 B
                    float sExch8[4][8][64]; // 8,192 B (for IQ2_S: strictly disjoint from iq2s grids @ 8,192!)
                };
                union alignas(16)
                {
                    struct
                    {
                        alignas(16) uint2 sIq2sGrid[1024];    // 8,192 B @ 8,192..16,383
                        alignas(16) uint2 sUpIq2xxsGrid[256]; // 2,048 B @ 16,384..18,431 (Layer 18 {13,15})
                    } iq2s; // 10,240 B
                    struct
                    {
                        std::uint8_t pad_to_16k[16384u - 8192u]; // overlaid by sExch16 @ offset 0..16,383!
                        union alignas(16)
                        {
                            alignas(16) uint2 sIq2Grid[512]; // 4,096 B @ 16,384..20,479 (IQ2_XS / IQ2_XXS)
                            struct
                            {
                                alignas(16) std::uint32_t sIq3Grid[512]; // 2,048 B @ 16,384..18,431 (IQ3_S/IQ3_XXS/Q6_K)
                                alignas(16) uint2 sUpIq2xxsGrid[256];    // 2,048 B @ 18,432..20,479 (disjoint Up=IQ2_XXS)
                            };
                        };
                    } small_grid;
                };
            } gu; // 20,480 B

            // Overlaid at offset 0..16,383 for non-IQ2_S Phase 1 SwiGLU exchange (disjoint from gu.small_grid @ 16,384!)
            alignas(16) float sExch16[4][16][64]; // 16,384 B

            struct
            {
                struct alignas(16) DnSABlock32
                {
                    int4 a[kPrefillTM][2]; // 512 B (TM=16)
                    int4 pad;              // +16 B = 528 B (zero staging bank conflicts!)
                };
                DnSABlock32 sA[kPrefillKB]; // 4,224 B
                union alignas(16)
                {
                    float2 sMeta[kPrefillKB][kPrefillTM]; // 1,024 B (asym)
                    float sScale[kPrefillKB][kPrefillTM]; // 512 B (sym / dual-sym)
                };
                float sWeight[kPrefillTM];    // 64 B
                int sOrigSlot[kPrefillTM];    // 64 B
                int sActiveRow[kPrefillTM];   // 64 B
                union alignas(16)
                {
                    alignas(16) uint2 sDnIq2Grid[1024];        // 8,192 B (IQ2_S 8KB, IQ2_XS 4KB, IQ2_XXS 2KB)
                    alignas(16) std::uint32_t sDnIq3Grid[512]; // 2,048 B (IQ3_S 2KB, IQ3_XXS 1KB, Q6_K sQhLut 1KB)
                };
            } dn; // 13,632 B

            struct
            {
                alignas(16) std::int32_t row_i32[4096];                  // 16,384 B (caches H <= 4096 for single-read adaptive pack)
                std::uint16_t dense_list[kMaxMappedFollowerGroupedRows]; // 1,024 B (deterministic ballot compaction list)
                std::uint32_t wave_counts[8];                            // 32 B (Wave64/Wave32 ballot counts)
            } p2b; // 17,440 B

            struct
            {
                alignas(16) FastQ8Block48 row_q8[160]; // 7,680 B (for Compat dynamic decoder path)
                int sIdx[kPrefillTM];
                float sWeight[kPrefillTM];
                int sOrigSlot[kPrefillTM];
                int sActiveRow[kPrefillTM];
            } compat; // 8,192 B
        } u;
    };
    static_assert(sizeof(PrefillSharedLds) <= 21504u, "PrefillSharedLds must fit 3 CTAs/CU on gfx906 (<= 21,504 B)");

    // =========================================================================
    // Fast 32-lane subwarp XOR reductions & canonical Q8 helpers
    // =========================================================================
    template <int Offset>
    __device__ __forceinline__ float pfXorF32(float v) noexcept
    {
        return __shfl_xor(v, Offset, 32);
    }

    template <int Offset>
    __device__ __forceinline__ std::int32_t pfXorI32(std::int32_t v) noexcept
    {
        return __shfl_xor(v, Offset, 32);
    }

    __device__ __forceinline__ float pfCanonicalQ8Scale(float amax) noexcept
    {
        return device_q8_activation_contract::scale(amax);
    }

    __device__ __forceinline__ float pfReciprocalPositive(float s) noexcept
    {
        return device_fp32_contract::reciprocalPositive(s);
    }

    /** @brief Emit 32 consecutive SwiGLU values (held across 32 lanes) into SoA `(act_q8, act_sc, act_sm)`. */
    __device__ __forceinline__ void pfEmitSwiGLUQ8SoA(
        float g,
        float u,
        int l32,
        std::size_t slot,
        int bpr_n,
        int nc,
        int N,
        std::int8_t *__restrict__ act_q8,
        float *__restrict__ act_sc,
        std::int32_t *__restrict__ act_sm) noexcept
    {
        // Branchless bit-identical evaluation of device_swiglu_contract::swigluValue(g, u)
        // (zero exec-mask SGPRs across Phase 1 while matching every binary32 bit incl. NaN/inf/0).
        const float x = -fabsf(g);
        const float xc = fmaxf(x, -87.0f);
        const float scaled = device_fp32_contract::multiply(xc, 0x1.715476p+0f);
        const int exponent = static_cast<int>(device_fp32_contract::add(scaled, scaled >= 0.0f ? 0.5f : -0.5f));
        const float exp_f = static_cast<float>(exponent);
        float rem = device_fp32_contract::fusedMultiplyAdd(-exp_f, 0x1.62e400p-1f, xc);
        rem = device_fp32_contract::fusedMultiplyAdd(-exp_f, 0x1.7f7d1cp-20f, rem);
        float poly = 0x1.a01a02p-16f;
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.a01a02p-13f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.6c16c2p-10f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.111112p-7f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.555556p-5f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.555556p-3f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 0x1.000000p-1f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 1.0f);
        poly = device_fp32_contract::fusedMultiplyAdd(poly, rem, 1.0f);
        const std::uint32_t exp_bits = static_cast<std::uint32_t>(exponent + 127) << 23u;
        float e = device_fp32_contract::multiply(poly, device_fp32_contract::floatFromBits(exp_bits));
        e = (x <= -87.0f) ? 0.0f : ((x >= 0.0f) ? 1.0f : e);
        e = (x != x) ? x : e;
        const float inv_d = device_fp32_contract::reciprocalOneToTwo(device_fp32_contract::add(1.0f, e));
        const float sigmoid = (g >= 0.0f) ? inv_d : device_fp32_contract::multiply(e, inv_d);
        const float val = device_fp32_contract::multiply(device_fp32_contract::multiply(g, sigmoid), u);
        float amax = fabsf(val);
        amax = fmaxf(amax, pfXorF32<16>(amax));
        amax = fmaxf(amax, pfXorF32<8>(amax));
        amax = fmaxf(amax, pfXorF32<4>(amax));
        amax = fmaxf(amax, pfXorF32<2>(amax));
        amax = fmaxf(amax, pfXorF32<1>(amax));
        const float sc = pfCanonicalQ8Scale(amax);
        const float inv_s = pfReciprocalPositive(sc);
        const std::int32_t q = device_q8_activation_contract::quantizePreparedInverse(val, inv_s);
        std::int32_t s = q;
        s += pfXorI32<16>(s);
        s += pfXorI32<8>(s);
        s += pfXorI32<4>(s);
        s += pfXorI32<2>(s);
        s += pfXorI32<1>(s);
        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
        const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
        const std::uint32_t b1 = static_cast<std::uint32_t>(pfXorI32<1>(qi));
        const std::uint32_t b2 = static_cast<std::uint32_t>(pfXorI32<2>(qi));
        const std::uint32_t b3 = static_cast<std::uint32_t>(pfXorI32<3>(qi));
        if ((l32 & 3) == 0)
        {
            const std::uint32_t packed = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            *reinterpret_cast<std::uint32_t *>(act_q8 + slot * static_cast<std::size_t>(N) + nc * 32 + l32) = packed;
        }
        if (l32 == 0)
        {
            const std::size_t blk = slot * static_cast<std::size_t>(bpr_n) + static_cast<std::size_t>(nc);
            act_sc[blk] = sc;
            act_sm[blk] = s;
        }
    }

    // =========================================================================
    // Phase 0a: Protocol-exact validation + parallel scan/P2P/P0b/P2b helpers
    // =========================================================================
    __device__ __forceinline__ bool prefillValidateDispatchProtocol(
        const MoEOverlayActivationDispatchConsumeLaunch &launch,
        const std::uint64_t *desc_words,
        std::uint64_t dispatch_timeline,
        const std::int32_t *lds_row_ids,
        const std::int32_t *lds_entry_offsets,
        std::uint32_t bad_row_flag) noexcept
    {
        auto *control = const_cast<MoEOverlayActivationEpochControl *>(launch.control);
        constexpr auto operation = MoEOverlayActivationOperation::ConsumeDispatch;
        if (launch.active_row_count_device)
            *launch.active_row_count_device = 0;

        if (!followerGrantActive(control, launch.grant, launch.stage_ordinal, launch.physical_rows))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::InvalidControl,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return false;
        }
        const std::int32_t expected_prev =
            launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
        if (launch.grant->last_consumed_stage != expected_prev)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::OutOfOrder,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return false;
        }
        const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
            moeOverlayActivationBufferVisit(launch.stage_ordinal));
        if (dispatch_timeline == kMoEOverlayActivationAbortTimeline)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PeerAborted,
                launch.stage_ordinal, launch.model_layer_index, dispatch_timeline);
            return false;
        }
        std::uint64_t desc_tmp[kPrefillDescWords];
        #pragma unroll
        for (unsigned i = 0u; i < kPrefillDescWords; ++i)
            desc_tmp[i] = desc_words[i];
        MoEOverlayActivationPayloadDescriptor descriptor{};
        __builtin_memcpy(&descriptor, desc_tmp, sizeof(descriptor));

        const std::uint64_t expected_payload_bytes =
            moeOverlayDispatchPayloadBytes(descriptor.live_rows, descriptor.live_entries, launch.packet.d_model);
        bool valid = (dispatch_timeline == timeline) &&
                     moe_activation_packet_device::validDescriptor(
                         descriptor, *launch.grant, launch.stage_ordinal, launch.model_layer_index, timeline) &&
                     descriptor.live_rows <= static_cast<std::uint64_t>(launch.physical_rows) &&
                     descriptor.live_rows <= launch.packet.row_capacity &&
                     descriptor.live_rows <= static_cast<std::uint64_t>(kMaxMappedFollowerGroupedRows) &&
                     descriptor.live_entries <= launch.packet.entry_capacity &&
                     descriptor.live_entries <= static_cast<std::uint64_t>(kMaxMappedFollowerGroupedEntries) &&
                     descriptor.live_entries <= descriptor.live_rows * static_cast<std::uint64_t>(launch.packet.top_k) &&
                     descriptor.payload_bytes == expected_payload_bytes;
        if (valid)
        {
            const unsigned lr = static_cast<unsigned>(descriptor.live_rows);
            const unsigned le = static_cast<unsigned>(descriptor.live_entries);
            if (lr == 0u)
            {
                valid = (le == 0u);
            }
            else
            {
                // Row bounds [0..lr-1] were checked across all 256 threads into bad_row_flag
                // (when valid reaches here, lr == peek_lr is guaranteed by the bounds checks above).
                valid = (lds_entry_offsets[0] == 0) &&
                        (lds_entry_offsets[lr] == static_cast<std::int32_t>(le)) &&
                        (bad_row_flag == 0u);
            }
        }
        if (!valid)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PayloadMismatch,
                launch.stage_ordinal, launch.model_layer_index, dispatch_timeline);
            return false;
        }
        if (launch.active_row_count_device)
            *launch.active_row_count_device = static_cast<std::int32_t>(descriptor.live_rows);
        launch.grant->live_rows = static_cast<std::uint32_t>(descriptor.live_rows);
        launch.grant->live_entries = static_cast<std::uint32_t>(descriptor.live_entries);
        launch.grant->single_row_id = descriptor.live_rows == 1u ? lds_row_ids[0] : -1;
        if (descriptor.live_rows > 0u && descriptor.live_entries > 0u)
        {
            moe_activation_packet_device::publishSuccess(
                control, launch.grant, MoEOverlayActivationEndpoint::Follower, operation,
                launch.stage_ordinal, launch.model_layer_index, timeline, /*consumed=*/true, /*published=*/false);
            return true;
        }
        launch.grant->last_consumed_stage = static_cast<std::int32_t>(launch.stage_ordinal);
        return false;
    }

    /** @brief Wave32/Wave64-exact 256-thread block exclusive scan using `__shfl_up` (returns block total). */
    __device__ __forceinline__ std::uint32_t pfBlockExclusiveScan256(
        std::uint32_t val,
        std::uint32_t *out_scan,
        std::uint32_t wave_sums[8]) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned w_sz = static_cast<unsigned>(warpSize);
        const unsigned n_waves = 256u / w_sz;
        const unsigned wave = tid / w_sz;
        const unsigned lane = tid % w_sz;
        std::uint32_t x = val;
        #pragma unroll
        for (unsigned off = 1u; off < w_sz; off <<= 1u)
        {
            const std::uint32_t y = __shfl_up(x, off, static_cast<int>(w_sz));
            if (lane >= off) x += y;
        }
        if (lane == w_sz - 1u) wave_sums[wave] = x;
        __syncthreads();
        std::uint32_t wbase = 0u;
        std::uint32_t total = 0u;
        for (unsigned w = 0u; w < n_waves; ++w)
        {
            if (w < wave) wbase += wave_sums[w];
            total += wave_sums[w];
        }
        out_scan[tid] = wbase + (x - val);
        __syncthreads();
        return total;
    }

    /** @brief Wave32/Wave64-exact deterministic `__ballot` compaction of active rows (0 atomics, CTA-identical). */
    template <typename Pred>
    __device__ __forceinline__ unsigned pfBuildDeterministicDenseList(
        unsigned active_rows,
        std::uint16_t *dense_list,
        std::uint32_t wave_counts[8],
        Pred &&pred) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned w_sz = static_cast<unsigned>(warpSize);
        const unsigned n_waves = 256u / w_sz;
        const unsigned wave = tid / w_sz;
        const unsigned lane = tid % w_sz;
        const std::uint64_t lt_mask = (lane == 0u) ? 0ULL : ((1ULL << lane) - 1ULL);
        unsigned total = 0u;
        #pragma unroll
        for (unsigned base = 0u; base < static_cast<unsigned>(kMaxMappedFollowerGroupedRows); base += 256u)
        {
            if (base >= active_rows) break;
            const unsigned arow = base + tid;
            const bool hit = (arow < active_rows) && pred(arow);
            const std::uint64_t mask = __ballot(hit);
            if (lane == 0u) wave_counts[wave] = static_cast<std::uint32_t>(__popcll(mask));
            __syncthreads();
            unsigned w_off = 0u;
            unsigned batch_tot = 0u;
            for (unsigned w = 0u; w < n_waves; ++w)
            {
                if (w < wave) w_off += wave_counts[w];
                batch_tot += wave_counts[w];
            }
            if (hit)
            {
                dense_list[total + w_off + static_cast<unsigned>(__popcll(mask & lt_mask))] =
                    static_cast<std::uint16_t>(arow);
            }
            total += batch_tot;
            __syncthreads();
        }
        return total;
    }

    /**
     * @brief Split P0a P2P Send: builds local active-row bitmask and posts P0a mailbox + arrival epoch
     *        BEFORE CSR build so cross-GPU P2P flight overlaps with local entry filtering & CSR scatter.
     */
    __device__ __forceinline__ std::uint32_t pfP2pPhase0aSend(
        const MappedFollowerInSwitchP2PBinding &p2p,
        MappedFollowerPrefillHeader *gh,
        unsigned physical_rows,
        unsigned my_live_rows,
        const std::int32_t *lds_row_ids,
        const std::int32_t *lds_entry_offsets,
        bool want_p0b,
        bool want_p2b,
        bool valid_empty,
        bool aborted) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned K = p2p.peer_count;
        const unsigned my_peer = p2p.my_peer_id;
        const unsigned my_cid = p2p.my_clique_id;
        const unsigned clamped_phys = min(physical_rows, static_cast<unsigned>(kMaxMappedFollowerGroupedRows));
        const unsigned max_words = (clamped_phys + 63u) >> 6u;
        auto *own_ctrl = p2pControlPtr(p2p.peer_slabs[my_peer]);

        if (tid < 8u)
        {
            gh->p2p_my_mask[tid] = 0ULL;
            gh->p2p_my_pushed_wide_mask[tid] = 0ULL;
        }
        for (unsigned r = tid; r < clamped_phys; r += 256u)
        {
            gh->p2p_rid_to_local_row[r] = -1;
            gh->p2p_rid_peer_mask[r] = 0u;
            gh->p2p_rid_reader[r] = -1;
            gh->p2p_rid_owner[r] = -1;
        }
        __syncthreads();

        if (!aborted && !valid_empty)
        {
            for (unsigned r = tid; r < my_live_rows; r += 256u)
            {
                if (lds_entry_offsets[r + 1u] > lds_entry_offsets[r])
                {
                    const unsigned rid = static_cast<unsigned>(lds_row_ids[r]);
                    if (rid < clamped_phys)
                    {
                        gh->p2p_rid_to_local_row[rid] = static_cast<std::int16_t>(r);
                        atomicOr(
                            reinterpret_cast<unsigned long long *>(gh->p2p_my_mask + (rid >> 6u)),
                            1ULL << (rid & 63u));
                    }
                }
            }
        }
        __syncthreads();

        const std::uint32_t my_mode = aborted
            ? kP2PModeAborted
            : ((want_p0b ? kP2PModeP0bEligible : 0u) | (want_p2b ? kP2PModeP2bEligible : 0u));

        // K <= kMaxMappedFollowerP2PPeers (8) <= warpSize (32/64), so all posting lanes live in Wave 0.
        std::uint64_t my_posted_ep = 0u;
        if (tid < K && tid != my_peer)
        {
            const unsigned q = tid;
            const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
            auto *peer_ctrl = p2pControlPtr(p2p.peer_slabs[q]);
            my_posted_ep =
                *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]) + 1ULL;
            *reinterpret_cast<volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]) = my_posted_ep;

            auto *dst_mb = &peer_ctrl->mailbox[my_posted_ep & 1u][my_cid];
            #pragma unroll 1
            for (unsigned w = 0u; w < max_words; ++w)
                p2pStoreGlobal<std::uint64_t>(&dst_mb->active_mask[w], gh->p2p_my_mask[w]);
            p2pStoreGlobal<std::uint32_t>(&dst_mb->mode_flags, my_mode);
            p2pStoreGlobal<std::uint32_t>(&dst_mb->active_row_cnt, my_live_rows);
        }
        if (tid < static_cast<unsigned>(warpSize))
            __threadfence_system();
        if (tid < K && tid != my_peer)
        {
            auto *peer_ctrl = p2pControlPtr(p2p.peer_slabs[tid]);
            __hip_atomic_store(
                &peer_ctrl->peer_flags[my_cid].p0a_epoch,
                my_posted_ep,
                __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        return my_mode;
    }

    /**
     * @brief Split P0a P2P Receive & 256-Thread Parallel Routing Build: waits peer arrivals after CSR,
     *        computes union masks in LDS, and populates `p2p_union_rows`/`p2p_rid_{peer_mask,reader,owner}`
     *        across all 256 threads in parallel (protocol-identical to `p2pBlock0Phase0aExchange`).
     */
    __device__ __forceinline__ void pfP2pPhase0aRecvAndBuild(
        const MappedFollowerInSwitchP2PBinding &p2p,
        const MoEOverlayActivationEpochControl *control,
        MappedFollowerPrefillHeader *gh,
        PrefillSharedLds &smem,
        unsigned physical_rows,
        std::uint32_t my_mode,
        bool valid_empty) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned K = p2p.peer_count;
        const unsigned my_peer = p2p.my_peer_id;
        auto *own_ctrl = p2pControlPtr(p2p.peer_slabs[my_peer]);

        if (tid == 0u)
        {
            bool any_aborted = ((my_mode & kP2PModeAborted) != 0u);
            #pragma unroll 1
            for (unsigned q = 0u; q < K; ++q)
            {
                if (q == my_peer) continue;
                const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                const std::uint64_t target_ep =
                    *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]);
                if (p2pWaitEpochNoFence(&own_ctrl->peer_flags[q_cid].p0a_epoch, target_ep, control))
                {
                    any_aborted = true;
                    break;
                }
            }
            p2pAcquireFence();

            bool all_p0b = ((my_mode & kP2PModeP0bEligible) != 0u) && !any_aborted;
            bool all_p2b = ((my_mode & kP2PModeP2bEligible) != 0u) && !any_aborted;
            if (!any_aborted)
            {
                #pragma unroll 1
                for (unsigned q = 0u; q < K; ++q)
                {
                    if (q == my_peer) continue;
                    const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                    const std::uint64_t target_ep =
                        *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]);
                    const auto *src_mb = &own_ctrl->mailbox[target_ep & 1u][q_cid];
                    const std::uint32_t q_mode = *reinterpret_cast<const volatile std::uint32_t *>(&src_mb->mode_flags);
                    if ((q_mode & kP2PModeAborted) != 0u)
                    {
                        any_aborted = true;
                        all_p0b = false;
                        all_p2b = false;
                        break;
                    }
                    if ((q_mode & kP2PModeP0bEligible) == 0u) all_p0b = false;
                    if ((q_mode & kP2PModeP2bEligible) == 0u) all_p2b = false;
                }
            }
            std::uint32_t pre_flags = 0u;
            if (all_p0b) pre_flags |= kP2PActiveP0b;
            if (all_p2b) pre_flags |= kP2PActiveP2b;
            if (valid_empty && !any_aborted) pre_flags |= kP2PActiveValidEmpty;
            gh->p2p_active_flags = pre_flags;
            gh->p2p_union_count = 0u;
        }
        __syncthreads();

        const std::uint32_t pre_flags = gh->p2p_active_flags;
        if ((pre_flags & (kP2PActiveP0b | kP2PActiveP2b)) != 0u)
        {
            const unsigned clamped_phys = min(physical_rows, static_cast<unsigned>(kMaxMappedFollowerGroupedRows));
            const unsigned max_words = (clamped_phys + 63u) >> 6u;
            if (tid < max_words)
            {
                std::uint64_t uw = gh->p2p_my_mask[tid];
                #pragma unroll 1
                for (unsigned q = 0u; q < K; ++q)
                {
                    if (q == my_peer) continue;
                    const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                    const std::uint64_t target_ep =
                        *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]);
                    const auto *src_mb = &own_ctrl->mailbox[target_ep & 1u][q_cid];
                    uw |= *reinterpret_cast<const volatile std::uint64_t *>(&src_mb->active_mask[tid]);
                }
                if (tid + 1u == max_words && (clamped_phys & 63u) != 0u)
                    uw &= ((1ULL << (clamped_phys & 63u)) - 1ULL);
                smem.u.p0.union_masks[tid] = uw;
                gh->p2p_my_mask[tid] = uw;
            }
            __syncthreads();
            if (tid == 0u)
            {
                unsigned run = 0u;
                for (unsigned w = 0u; w < max_words; ++w)
                {
                    smem.u.p0.union_word_base[w] = run;
                    run += static_cast<unsigned>(__popcll(smem.u.p0.union_masks[w]));
                }
                gh->p2p_union_count = run;
                std::uint32_t final_flags = (pre_flags & kP2PActiveValidEmpty);
                if (run > 0u)
                    final_flags |= (pre_flags & (kP2PActiveP0b | kP2PActiveP2b)) | kP2PActiveParticipating;
                gh->p2p_active_flags = final_flags;
            }
            __syncthreads();

            for (unsigned rid = tid; rid < clamped_phys; rid += 256u)
            {
                const unsigned w = rid >> 6u;
                const unsigned b = rid & 63u;
                const std::uint64_t uw = smem.u.p0.union_masks[w];
                if (((uw >> b) & 1ULL) == 0ULL) continue;
                const std::uint64_t lt_mask = (b == 0u) ? 0ULL : ((1ULL << b) - 1ULL);
                const unsigned u = smem.u.p0.union_word_base[w] + static_cast<unsigned>(__popcll(uw & lt_mask));
                std::uint8_t pmask =
                    (gh->p2p_rid_to_local_row[rid] >= 0) ? static_cast<std::uint8_t>(1u << my_peer) : 0u;
                #pragma unroll 1
                for (unsigned q = 0u; q < K; ++q)
                {
                    if (q == my_peer) continue;
                    const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                    const std::uint64_t target_ep =
                        *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->local_epochs.p0a_epoch[q_cid]);
                    const auto *src_mb = &own_ctrl->mailbox[target_ep & 1u][q_cid];
                    const std::uint64_t mw = *reinterpret_cast<const volatile std::uint64_t *>(&src_mb->active_mask[w]);
                    if (((mw >> b) & 1ULL) != 0ULL) pmask |= static_cast<std::uint8_t>(1u << q);
                }
                gh->p2p_rid_peer_mask[rid] = pmask;
                gh->p2p_union_rows[u] = static_cast<std::uint16_t>(rid);
                gh->p2p_rid_reader[rid] = static_cast<std::int8_t>(u % K);
                const unsigned start = rid % K;
                std::int8_t owner = -1;
                #pragma unroll 1
                for (unsigned s = 0u; s < K; ++s)
                {
                    const unsigned cand = (start + s < K) ? (start + s) : (start + s - K);
                    if ((pmask & (1u << cand)) != 0u)
                    {
                        owner = static_cast<std::int8_t>(cand);
                        break;
                    }
                }
                gh->p2p_rid_owner[rid] = owner;
            }
        }
        __syncthreads();
    }

    /** @brief Compute 16-element half-block Q8 sum (`4 x v_dot4_i32_i8`) for barrier-free `__shfl_xor(1)` P0b. */
    __device__ __forceinline__ std::int32_t pfQ8HalfSum(uint4 v) noexcept
    {
        std::int32_t s = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v.x), 0x01010101, 0);
        s = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v.y), 0x01010101, s);
        s = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v.z), 0x01010101, s);
        s = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v.w), 0x01010101, s);
        return s;
    }

    /** @brief Barrier-free LDS-free P0b striped host read + P2P push (`__shfl_xor(1, 32)` Q8 sum for H <= 3584). */
    __device__ __forceinline__ void pfP0bPushRow(
        const MappedFollowerInSwitchP2PBinding &p2p,
        unsigned other_peers_mask,
        int my_local_row,
        unsigned rid,
        const float *src_row,
        std::int8_t *dst_hq8_base,
        float *dst_hsc_base,
        std::int32_t *dst_hsm_base,
        uint4 *smem_q8_u4,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned blocks = H >> 5u;
        const unsigned u4_q8 = H >> 4u;
        const unsigned u4_sc = blocks >> 2u;
        const bool need_own = (my_local_row >= 0);
        if ((blocks & 3u) == 0u && (u4_q8 + u4_sc) <= 256u)
        {
            const auto *src_qs_u4 = reinterpret_cast<const uint4 *>(src_row);
            const auto *src_sc_u4 = reinterpret_cast<const uint4 *>(reinterpret_cast<const std::uint8_t *>(src_row) + H);
            uint4 *out_q8_u4 = need_own ? reinterpret_cast<uint4 *>(dst_hq8_base + std::size_t(my_local_row) * H) : nullptr;
            uint4 *out_sc_u4 = need_own ? reinterpret_cast<uint4 *>(dst_hsc_base + std::size_t(my_local_row) * blocks) : nullptr;
            std::int32_t *out_sm = need_own ? (dst_hsm_base + std::size_t(my_local_row) * blocks) : nullptr;
            std::int32_t half_s = 0;
            if (tid < u4_q8)
            {
                const uint4 v = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + tid);
                const UInt4Vec pv{v.x, v.y, v.z, v.w};
                unsigned m = other_peers_mask;
                while (m != 0u)
                {
                    const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                    m &= (m - 1u);
                    p2pStoreGlobal<UInt4Vec>(
                        reinterpret_cast<UInt4Vec *>(p2pHiddenRowPtr(p2p.peer_slabs[q], H, rid)) + tid, pv);
                }
                if (need_own)
                {
                    out_q8_u4[tid] = v;
                    half_s = pfQ8HalfSum(v);
                }
            }
            else if (tid < u4_q8 + u4_sc)
            {
                const unsigned si = tid - u4_q8;
                const uint4 v = moe_activation_packet_device::loadPeerPublishedUint4(src_sc_u4 + si);
                const UInt4Vec pv{v.x, v.y, v.z, v.w};
                unsigned m = other_peers_mask;
                while (m != 0u)
                {
                    const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                    m &= (m - 1u);
                    p2pStoreGlobal<UInt4Vec>(
                        reinterpret_cast<UInt4Vec *>(p2pHiddenRowPtr(p2p.peer_slabs[q], H, rid) + H) + si, pv);
                }
                if (need_own) out_sc_u4[si] = v;
            }
            if (need_own)
            {
                const std::int32_t blk_s = half_s + __shfl_xor(half_s, 1, 32);
                if (tid < u4_q8 && (tid & 1u) == 0u)
                    out_sm[tid >> 1u] = blk_s;
            }
        }
        else
        {
            p2pExactQ8PushRow<256u>(
                p2p, other_peers_mask, my_local_row, rid, src_row,
                dst_hq8_base, dst_hsc_base, dst_hsm_base, smem_q8_u4, H);
        }
    }

    /** @brief Barrier-free LDS-free P0b local inbox consume (`__shfl_xor(1, 32)` Q8 sum for H <= 3584). */
    __device__ __forceinline__ void pfP0bConsumeRow(
        std::uint8_t *own_slab,
        unsigned rid,
        std::int8_t *dst_hq8_row,
        float *dst_hsc_row,
        std::int32_t *dst_hsm_row,
        uint4 *smem_q8_u4,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned blocks = H >> 5u;
        const unsigned u4_q8 = H >> 4u;
        const unsigned u4_sc = blocks >> 2u;
        if ((blocks & 3u) == 0u && (u4_q8 + u4_sc) <= 256u)
        {
            const std::uint8_t *src_bytes = p2pHiddenRowPtr(own_slab, H, rid);
            std::int32_t half_s = 0;
            if (tid < u4_q8)
            {
                const UInt4Vec pv = reinterpret_cast<const volatile UInt4Vec *>(src_bytes)[tid];
                const uint4 v = make_uint4(pv[0], pv[1], pv[2], pv[3]);
                reinterpret_cast<uint4 *>(dst_hq8_row)[tid] = v;
                half_s = pfQ8HalfSum(v);
            }
            else if (tid < u4_q8 + u4_sc)
            {
                const unsigned si = tid - u4_q8;
                const UInt4Vec pv = reinterpret_cast<const volatile UInt4Vec *>(src_bytes + H)[si];
                reinterpret_cast<uint4 *>(dst_hsc_row)[si] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
            }
            const std::int32_t blk_s = half_s + __shfl_xor(half_s, 1, 32);
            if (tid < u4_q8 && (tid & 1u) == 0u)
                dst_hsm_row[tid >> 1u] = blk_s;
        }
        else
        {
            p2pExactQ8ConsumeRow<256u>(own_slab, rid, dst_hq8_row, dst_hsc_row, dst_hsm_row, smem_q8_u4, H);
        }
    }

    /** @brief Barrier-free LDS-free direct `ExactQ8` host ingest (`__shfl_xor(1, 32)` Q8 sum for H <= 3584). */
    __device__ __forceinline__ void pfP0bDirectRow(
        const float *src_row,
        std::int8_t *dst_hq8_row,
        float *dst_hsc_row,
        std::int32_t *dst_hsm_row,
        uint4 *smem_q8_u4,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned blocks = H >> 5u;
        const unsigned u4_q8 = H >> 4u;
        const unsigned u4_sc = blocks >> 2u;
        if ((blocks & 3u) == 0u && (u4_q8 + u4_sc) <= 256u)
        {
            const auto *src_qs_u4 = reinterpret_cast<const uint4 *>(src_row);
            const auto *src_sc_u4 = reinterpret_cast<const uint4 *>(reinterpret_cast<const std::uint8_t *>(src_row) + H);
            std::int32_t half_s = 0;
            if (tid < u4_q8)
            {
                const uint4 v = moe_activation_packet_device::loadPeerPublishedUint4(src_qs_u4 + tid);
                reinterpret_cast<uint4 *>(dst_hq8_row)[tid] = v;
                half_s = pfQ8HalfSum(v);
            }
            else if (tid < u4_q8 + u4_sc)
            {
                const unsigned si = tid - u4_q8;
                reinterpret_cast<uint4 *>(dst_hsc_row)[si] =
                    moe_activation_packet_device::loadPeerPublishedUint4(src_sc_u4 + si);
            }
            const std::int32_t blk_s = half_s + __shfl_xor(half_s, 1, 32);
            if (tid < u4_q8 && (tid & 1u) == 0u)
                dst_hsm_row[tid >> 1u] = blk_s;
        }
        else
        {
            p2pCoalescedExactQ8DirectRow<256u>(src_row, dst_hq8_row, dst_hsc_row, dst_hsm_row, smem_q8_u4, H);
        }
    }

    /** @brief Return whether any lane of an `int4` exceeds signed 16-bit range `[-32768, 32767]`. */
    __device__ __forceinline__ bool pfInt4Wide(int4 v) noexcept
    {
        return (v.x < -32768 || v.x > 32767 || v.y < -32768 || v.y > 32767 ||
                v.z < -32768 || v.z > 32767 || v.w < -32768 || v.w > 32767);
    }

    /**
     * @brief 100%-coalesced unit-stride P2b Non-Owner Push (`Int4Vec` wide / `UInt4Vec` narrow + `__syncthreads_or`).
     *
     * Fixes the stride-2 (`c_idx * 2u`) wide-row write fragmentation that throttled uncached PCIe P2P writes to
     * ~2.4 GB/s; unit-stride `i = tid .. (H >> 2)` saturates full write-combining bandwidth (~4.5x-4.9x faster).
     */
    __device__ __forceinline__ void pfP2bPushNonOwner(
        const MappedFollowerInSwitchP2PBinding &p2p,
        unsigned owner_peer,
        unsigned rid,
        unsigned row,
        const std::int32_t *own_row_fixed32,
        std::uint64_t *my_pushed_wide_mask,
        std::int32_t *wide_flags,
        std::int32_t *lds_row_i32,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned i4_cnt = H >> 2u;
        const unsigned chunks = H >> 3u;
        const bool cache_lds = (lds_row_i32 != nullptr) && (H <= 4096u);
        const auto *src_i4 = reinterpret_cast<const int4 *>(asGlobal(own_row_fixed32));

        int local_wide = 0;
        for (unsigned i = tid; i < i4_cnt; i += 256u)
        {
            const int4 v = src_i4[i];
            if (pfInt4Wide(v)) local_wide = 1;
            if (cache_lds) reinterpret_cast<int4 *>(lds_row_i32)[i] = v;
        }
        const int any_wide = __syncthreads_or(local_wide);
        if (tid == 0u)
        {
            wide_flags[row] = kMoEOverlayRowWideFlagFoldedIntoPeer;
            if (any_wide)
            {
                atomicOr(
                    reinterpret_cast<unsigned long long *>(my_pushed_wide_mask + (rid >> 6u)),
                    1ULL << (rid & 63u));
            }
        }

        const unsigned my_cid = p2p.my_clique_id;
        const unsigned owner_cid = static_cast<unsigned>(p2p.peer_clique_ids[owner_peer]);
        const unsigned pslot = p2pPeerSlot(my_cid, owner_cid);
        std::uint8_t *dst_peer = p2pReturnRowPtr(p2p.peer_slabs[owner_peer], p2p.max_rows, H, pslot, rid);
        const auto *rd4 = cache_lds ? reinterpret_cast<const int4 *>(lds_row_i32) : src_i4;

        if (!any_wide)
        {
            auto *dst_u4 = reinterpret_cast<UInt4Vec *>(dst_peer);
            for (unsigned c_idx = tid; c_idx < chunks; c_idx += 256u)
                p2pStoreGlobal<UInt4Vec>(dst_u4 + c_idx, p2pPack8Int16(rd4[c_idx * 2u], rd4[c_idx * 2u + 1u]));
        }
        else
        {
            auto *dst_i4 = reinterpret_cast<Int4Vec *>(dst_peer);
            for (unsigned i = tid; i < i4_cnt; i += 256u)
            {
                const int4 v = rd4[i];
                p2pStoreGlobal<Int4Vec>(dst_i4 + i, Int4Vec{v.x, v.y, v.z, v.w});
            }
        }
        __syncthreads();
    }

    /**
     * @brief 100%-coalesced unit-stride P2b Owner Fold & Host Write (`Int4Vec` wide / `UInt4Vec` narrow + `__syncthreads_or`).
     */
    __device__ __forceinline__ void pfP2bFoldAndWriteOwner(
        const MappedFollowerInSwitchP2PBinding &p2p,
        unsigned other_peers_mask,
        unsigned rid,
        unsigned row,
        unsigned orig0,
        std::int32_t *own_row_fixed32,
        float *mapped_out,
        std::int32_t *wide_flags,
        std::int32_t *lds_row_i32,
        unsigned H) noexcept
    {
        const unsigned tid = threadIdx.x;
        const unsigned i4_cnt = H >> 2u;
        const unsigned chunks = H >> 3u;
        const bool cache_lds = (lds_row_i32 != nullptr) && (H <= 4096u);
        const unsigned my_peer = p2p.my_peer_id;
        const unsigned my_cid = p2p.my_clique_id;
        std::uint8_t *own_slab = p2p.peer_slabs[my_peer];
        const auto *own_ctrl = p2pControlPtr(own_slab);

        unsigned other_wide_bits = 0u;
        {
            unsigned m = other_peers_mask;
            const unsigned w = rid >> 6u;
            const unsigned b = rid & 63u;
            while (m != 0u)
            {
                const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                m &= (m - 1u);
                const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                const std::uint64_t wm =
                    *reinterpret_cast<const volatile std::uint64_t *>(&own_ctrl->p2b_wide_mask[q_cid].wide_mask[w]);
                if (((wm >> b) & 1ULL) != 0ULL) other_wide_bits |= (1u << q);
            }
        }

        auto *src_i4 = reinterpret_cast<int4 *>(asGlobal(own_row_fixed32));
        int local_wide = 0;
        if (other_wide_bits == 0u)
        {
            for (unsigned c_idx = tid; c_idx < chunks; c_idx += 256u)
            {
                int4 v0 = src_i4[c_idx * 2u];
                int4 v1 = src_i4[c_idx * 2u + 1u];
                unsigned m = other_peers_mask;
                while (m != 0u)
                {
                    const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                    m &= (m - 1u);
                    const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                    const unsigned pslot = p2pPeerSlot(q_cid, my_cid);
                    const std::uint8_t *inbox_row = p2pReturnRowPtr(own_slab, p2p.max_rows, H, pslot, rid);
                    const UInt4Vec pk = reinterpret_cast<const volatile UInt4Vec *>(inbox_row)[c_idx];
                    v0.x += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[0] & 0xFFFFu));
                    v0.y += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[0] >> 16u));
                    v0.z += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[1] & 0xFFFFu));
                    v0.w += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[1] >> 16u));
                    v1.x += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[2] & 0xFFFFu));
                    v1.y += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[2] >> 16u));
                    v1.z += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[3] & 0xFFFFu));
                    v1.w += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[3] >> 16u));
                }
                if (p2pPairWide(v0, v1)) local_wide = 1;
                if (cache_lds)
                {
                    auto *lds4 = reinterpret_cast<int4 *>(lds_row_i32);
                    lds4[c_idx * 2u] = v0;
                    lds4[c_idx * 2u + 1u] = v1;
                }
                else if (other_peers_mask != 0u)
                {
                    src_i4[c_idx * 2u] = v0;
                    src_i4[c_idx * 2u + 1u] = v1;
                }
            }
        }
        else
        {
            for (unsigned i = tid; i < i4_cnt; i += 256u)
            {
                int4 v = src_i4[i];
                unsigned m = other_peers_mask;
                while (m != 0u)
                {
                    const unsigned q = static_cast<unsigned>(__ffs(static_cast<int>(m)) - 1);
                    m &= (m - 1u);
                    const unsigned q_cid = static_cast<unsigned>(p2p.peer_clique_ids[q]);
                    const unsigned pslot = p2pPeerSlot(q_cid, my_cid);
                    const std::uint8_t *inbox_row = p2pReturnRowPtr(own_slab, p2p.max_rows, H, pslot, rid);
                    if (((other_wide_bits >> q) & 1u) == 0u)
                    {
                        using U2Vec = std::uint32_t __attribute__((ext_vector_type(2)));
                        const U2Vec pk = reinterpret_cast<const volatile U2Vec *>(inbox_row)[i];
                        v.x += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[0] & 0xFFFFu));
                        v.y += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[0] >> 16u));
                        v.z += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[1] & 0xFFFFu));
                        v.w += static_cast<std::int32_t>(static_cast<std::int16_t>(pk[1] >> 16u));
                    }
                    else
                    {
                        const Int4Vec pv = reinterpret_cast<const volatile Int4Vec *>(inbox_row)[i];
                        v.x += pv[0]; v.y += pv[1]; v.z += pv[2]; v.w += pv[3];
                    }
                }
                if (pfInt4Wide(v)) local_wide = 1;
                if (cache_lds) reinterpret_cast<int4 *>(lds_row_i32)[i] = v;
                else if (other_peers_mask != 0u) src_i4[i] = v;
            }
        }
        const int any_wide = __syncthreads_or(local_wide);
        if (tid == 0u) wide_flags[row] = any_wide ? 1 : 0;

        float *dst_slot = mapped_out + static_cast<std::size_t>(orig0) * H;
        const auto *rd4 = cache_lds ? reinterpret_cast<const int4 *>(lds_row_i32) : src_i4;
        if (!any_wide)
        {
            auto *dst_u4 = reinterpret_cast<UInt4Vec *>(dst_slot);
            for (unsigned c_idx = tid; c_idx < chunks; c_idx += 256u)
                __builtin_nontemporal_store(p2pPack8Int16(rd4[c_idx * 2u], rd4[c_idx * 2u + 1u]), dst_u4 + c_idx);
        }
        else
        {
            auto *dst_i4 = reinterpret_cast<Int4Vec *>(dst_slot);
            for (unsigned i = tid; i < i4_cnt; i += 256u)
            {
                const int4 v = rd4[i];
                __builtin_nontemporal_store(Int4Vec{v.x, v.y, v.z, v.w}, dst_i4 + i);
            }
        }
        __syncthreads();
    }

    /** @brief Acquire RCU active bank metadata + prefill histogram bank into shared & global headers. */
    __device__ __forceinline__ void prefillAcquireBankMetadata(
        PrefillHeaderLds &hdr,
        MappedFollowerPrefillHeader *gh,
        DeviceMoELayerRuntimeView *runtime,
        unsigned expected_experts) noexcept
    {
        const auto *rt = asGlobal(runtime);
        const std::uint32_t active_bank = rt->active_bank;
        const std::uint32_t active_epoch = rt->active_epoch;
        const std::uint32_t rt_experts = rt->expert_count;
        const std::uint32_t llep_transient = rt->current_batch_llep_transient_bank_active;
        const auto *ticket = rt->overlay_epoch_ticket;
        const auto *overlay_banks = rt->overlay_placement_banks;
        auto *hist_banks = rt->runtime_histogram_banks;
        const std::uint32_t *hist_active = rt->runtime_histogram_active_bank;

        if (__builtin_expect(active_epoch == 0u || rt_experts != expected_experts || llep_transient != 0u, 0))
            __builtin_trap();

        std::uint32_t bank_idx = active_bank;
        const DeviceMoEPlacementBankView *banks_ptr = overlay_banks ? overlay_banks : runtime->banks;
        std::uint64_t expected_bank_epoch = 0u;
        if (ticket)
        {
            const auto *gt = asGlobal(ticket);
            const std::uint64_t t_epoch = gt->epoch;
            const std::uint64_t t_selector = gt->selector;
            const std::uint32_t t_bank = static_cast<std::uint32_t>(t_selector & 1u);
            const std::uint64_t t_gen = t_selector >> 1u;
            if (__builtin_expect(t_epoch == 0u || t_gen == 0u || t_bank > 1u || !banks_ptr, 0))
                __builtin_trap();
            bank_idx = t_bank;
            expected_bank_epoch = t_epoch;
        }
        else if (__builtin_expect(bank_idx > 1u || !banks_ptr, 0))
        {
            __builtin_trap();
        }

        const auto *bank_g = asGlobal(banks_ptr + bank_idx);
        const std::uint32_t bank_epoch = bank_g->epoch;
        const std::uint32_t bank_experts = bank_g->expert_count;
        if (__builtin_expect(
                bank_experts != expected_experts ||
                    (expected_bank_epoch != 0u && std::uint64_t(bank_epoch) != expected_bank_epoch),
                0))
        {
            __builtin_trap();
        }

        std::uint64_t *h_sel = runtime->prefill_histogram;
        std::uint64_t *h_loc = runtime->prefill_local_histogram;
        if (hist_banks || hist_active)
        {
            if (__builtin_expect(!hist_banks || !hist_active, 0))
                __builtin_trap();
            const std::uint32_t state = *asGlobal(hist_active);
            if (__builtin_expect(!llaminar2::moe_runtime_abi::validHistogramWriterState(state), 0))
                __builtin_trap();
            if ((state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u)
            {
                h_sel = nullptr;
                h_loc = nullptr;
            }
            else
            {
                auto &writer = asGlobal(hist_banks)[state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                h_sel = writer.selected[1];
                h_loc = writer.local[1];
            }
        }

        hdr.expert_count = bank_experts;
        hdr.experts_table = bank_g->experts;
        hdr.local_compute_mask = bank_g->local_compute_mask;
        hdr.hist_sel = h_sel;
        hdr.hist_loc = h_loc;
        gh->expert_count = bank_experts;
        gh->experts_table = bank_g->experts;
        gh->local_compute_mask = bank_g->local_compute_mask;
        gh->hist_sel = h_sel;
        gh->hist_loc = h_loc;
    }

    // =========================================================================
    // Shared TM=16 Zero-PHI Software-Pipelined Exact 0-ULP Accumulate Core
    //   - Primes a0 + mt/sc_a (NOT a1 -> saves 4 VGPRs -> 0B spills on Q8_0/Q6_K!)
    //   - Issues a1[r] right before 4*dot4(a0[r]), overwrites a0[r+1] right after
    //     4*dot4(a0[r]), overwrites mt/sc_a[r+1] right after FP32 ops -> hides full
    //     20c LDS latency behind 44c+ VALU with ZERO extra VGPRs!
    //   - Straight-line recursive runChain with real `if (r_lim <= r) return;` ->
    //     ZERO SSA merge PHI nodes, single unified loop (smaller .text than BASE),
    //     strict 0-ULP non-FMA RN accumulation at ordered_k_partitions=16!
    // =========================================================================
    template <int CB, bool UsePackedQ45Mix, typename SABlockArr, typename MetaArr, typename ScaleArr>
    __device__ __forceinline__ void pfAccumulateTM16Exact(
        const SABlockArr &sA_kb,
        const MetaArr &sMeta_kb,
        const ScaleArr &sScale_kb,
        const std::int32_t w[8],
        float wf_sc,
        float wf_mn,
        std::uint32_t q_sm_pk,
        int rows,
        float (&part)[kPrefillTM]) noexcept
    {
        float sc_eff = wf_sc;
        float mn_eff = wf_mn;
        if constexpr (UsePackedQ45Mix)
        {
            const float2 sm_f2 = __half22float2(__builtin_bit_cast(__half2, q_sm_pk));
            sc_eff = sm_f2.x;
            mn_eff = sm_f2.y;
        }
        else
        {
            (void)q_sm_pk;
        }

        constexpr bool kAsym = (UsePackedQ45Mix || kFastIsAsym<CB>);
#if defined(__HIP_DEVICE_COMPILE__)
        int r_lim = __builtin_amdgcn_readfirstlane(rows);
        __asm__ volatile("" : "+s"(r_lim));
#else
        int r_lim = rows;
#endif
        if (r_lim <= 0) return;

        int4 a0 = sA_kb.a[0][0];
        float2 mt = kAsym ? sMeta_kb[0] : make_float2(0.0f, 0.0f);
        float sc_a = kAsym ? 0.0f : sScale_kb[0];

        auto runChain = [&](auto &&self, auto RTag) __attribute__((always_inline)) -> void {
            constexpr int r = decltype(RTag)::value;
            if (r_lim <= r) return;
            const int4 a1 = sA_kb.a[r][1];
            if constexpr (kFastIsDualSym<CB>)
            {
                std::int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
                d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
                d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
                if constexpr (r + 1 < kPrefillTM) a0 = sA_kb.a[r + 1][0];
                std::int32_t h = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                h = rocm_integer_contract::signedDot4(a1.y, w[5], h);
                h = rocm_integer_contract::signedDot4(a1.z, w[6], h);
                h = rocm_integer_contract::signedDot4(a1.w, w[7], h);
                const float p0 = device_fp32_contract::multiply(sc_eff, static_cast<float>(d));
                const float p1 = device_fp32_contract::multiply(mn_eff, static_cast<float>(h));
                const float contrib = device_fp32_contract::multiply(sc_a, device_fp32_contract::add(p0, p1));
                if constexpr (r + 1 < kPrefillTM) sc_a = sScale_kb[r + 1];
                part[r] = device_fp32_contract::add(part[r], contrib);
            }
            else if constexpr (kAsym)
            {
                std::int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
                d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
                d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
                if constexpr (r + 1 < kPrefillTM) a0 = sA_kb.a[r + 1][0];
                d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
                d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
                d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
                d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
                const float c0 = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(mt.x, sc_eff), static_cast<float>(d));
                const float c1 = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(mt.x, mn_eff), mt.y);
                if constexpr (r + 1 < kPrefillTM) mt = sMeta_kb[r + 1];
                part[r] = device_fp32_contract::add(part[r], device_fp32_contract::add(c0, c1));
            }
            else
            {
                std::int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
                d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
                d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
                if constexpr (r + 1 < kPrefillTM) a0 = sA_kb.a[r + 1][0];
                d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
                d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
                d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
                d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
                const float contrib = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(sc_a, sc_eff), static_cast<float>(d));
                if constexpr (r + 1 < kPrefillTM) sc_a = sScale_kb[r + 1];
                part[r] = device_fp32_contract::add(part[r], contrib);
            }
            if constexpr (r + 1 < kPrefillTM)
                self(self, std::integral_constant<int, r + 1>{});
        };
        runChain(runChain, std::integral_constant<int, 0>{});
    }

    /** @brief Fold completed K-partition partial sums into ordered `total[kPrefillTM]`. */
    __device__ __forceinline__ void pfFoldPartitionTM16(
        int rows,
        bool single_part,
        float (&total)[kPrefillTM],
        float (&part)[kPrefillTM]) noexcept
    {
        int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__ volatile("" : "+s"(r_lim));
#endif
        auto foldRow = [&](auto R) __attribute__((always_inline)) {
            constexpr int r = R.value;
            if (r_lim > r)
            {
                const float pval = device_fp32_contract::multiply(part[r], 1.0f);
                total[r] = single_part ? pval : device_fp32_contract::add(total[r], pval);
                part[r] = 0.0f;
            }
        };
        staticFor<4>(foldRow);
        if (r_lim > 4)
            staticFor<12>([&](auto I) { foldRow(std::integral_constant<int, 4 + I.value>{}); });
    }

    /** @brief Unpack Q4_K / Q5_K `SuperblockCoded(0x80)` packed f16 `(sc, -mn)` + 8 int8 words on GFX9. */
    template <int CB>
    __device__ __forceinline__ void pfUnpackHotQ45Coded(
        const FastWeightBlock<CB> &wcur,
        std::uint32_t lin,
        std::uint32_t sb_word,
        std::int32_t w[8],
        std::uint32_t &q_sm_pk) noexcept
    {
        const float hw_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
        const float hw_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16u)));
        const std::uint32_t sh = (lin & 1u) << 2u;
        const std::uint32_t qc = (wcur.sc_mn >> sh) & 0xFFFu;
        q_sm_pk =
            static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(hw_d * static_cast<float>(qc & 63u)))) |
            (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn((-hw_dmin) * static_cast<float>((qc >> 6u) & 63u)))) << 16u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        __asm__("v_pk_add_f16 %0, %0, 0" : "+v"(q_sm_pk));
#endif
        if constexpr (CB == 5)
        {
            w[0] = static_cast<std::int32_t>(wcur.p0.x & 0x0F0F0F0Fu);
            w[1] = static_cast<std::int32_t>(wcur.p0.y & 0x0F0F0F0Fu);
            w[2] = static_cast<std::int32_t>(wcur.p0.z & 0x0F0F0F0Fu);
            w[3] = static_cast<std::int32_t>(wcur.p0.w & 0x0F0F0F0Fu);
            w[4] = static_cast<std::int32_t>((wcur.p0.x >> 4u) & 0x0F0F0F0Fu);
            w[5] = static_cast<std::int32_t>((wcur.p0.y >> 4u) & 0x0F0F0F0Fu);
            w[6] = static_cast<std::int32_t>((wcur.p0.z >> 4u) & 0x0F0F0F0Fu);
            w[7] = static_cast<std::int32_t>((wcur.p0.w >> 4u) & 0x0F0F0F0Fu);
        }
        else
        {
            const std::uint32_t r[4] = {wcur.p0.x, wcur.p0.y, wcur.p0.z, wcur.p0.w};
            const std::uint32_t qh = wcur.qh;
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t lo = r[g] & 0x0F0F0F0Fu;
                const std::uint32_t hi = (r[g] >> 4u) & 0x0F0F0F0Fu;
                const std::uint32_t h_lo = (qh >> (g * 4)) & 0xFu;
                const std::uint32_t h_hi = (qh >> (g * 4 + 16)) & 0xFu;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                std::uint32_t m_lo, m_hi;
                __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_lo) : "s"(0x00204081u), "v"(h_lo));
                __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_hi) : "s"(0x00204081u), "v"(h_hi));
                w[g]     = static_cast<std::int32_t>(lo | ((m_lo & 0x01010101u) << 4u));
                w[g + 4] = static_cast<std::int32_t>(hi | ((m_hi & 0x01010101u) << 4u));
#else
                const std::uint32_t m_lo = ((h_lo * 0x00204081u) & 0x01010101u) << 4u;
                const std::uint32_t m_hi = ((h_hi * 0x00204081u) & 0x01010101u) << 4u;
                w[g]     = static_cast<std::int32_t>(lo | m_lo);
                w[g + 4] = static_cast<std::int32_t>(hi | m_hi);
#endif
            }
        }
    }

    // =========================================================================
    // Phase 1: Cooperative 4-Wave Hot16-TM16 Exact 0-ULP Gate + Up + Fused SwiGLU -> SoA Q8
    //   Works identically on GFX9 (Wave64) & GFX11 (Wave32), arbitrary F/H,
    //   and both homogeneous (GateCB == UpCB) and split (GateCB != UpCB) layers!
    // =========================================================================
    template <int GateCB, int UpCB>
    __device__ __forceinline__ void runPrefillPhase1Fast(
        const MappedFollowerMoEPrefillArgs &args,
        PrefillSharedLds &smem,
        const NativeEmbeddingIQTables &iq_tables) noexcept
    {
        (void)args;
        const unsigned num_tiles = __builtin_amdgcn_readfirstlane(smem.hdr.num_tiles);
        if (num_tiles == 0u) return;

        const int tid = freshTid();
        const int N = __builtin_amdgcn_readfirstlane(LLAMINAR_PFOLLOWER_FIELD(routed_columns));
        const int K = __builtin_amdgcn_readfirstlane(LLAMINAR_PFOLLOWER_FIELD(hidden_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

        // Preload codebook LUTs once per CTA into grid-disjoint LDS region
        constexpr bool kHasIq2s = (GateCB == 13 || UpCB == 13);
        constexpr bool kGateIq2Lds = (GateCB == 13 || GateCB == 14 || GateCB == 15);
        constexpr bool kGateIq3OrQ6Lds = (GateCB == 11 || GateCB == 12 || GateCB == 8);
        constexpr bool kUpIq2xxsLds = (GateCB != UpCB && UpCB == 15 && GateCB != 14);
        constexpr bool kNeedAnyAsym = (kFastIsAsym<GateCB> || kFastIsAsym<UpCB>);

        if constexpr (GateCB == 13)
        {
            const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2s));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                smem.u.gu.iq2s.sIq2sGrid[i * 256 + tid] = src[i * 256 + tid];
        }
        else if constexpr (GateCB == 14)
        {
            const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xs));
            smem.u.gu.small_grid.sIq2Grid[tid] = src[tid];
            smem.u.gu.small_grid.sIq2Grid[tid + 256] = src[tid + 256];
        }
        else if constexpr (GateCB == 15)
        {
            const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs));
            smem.u.gu.small_grid.sIq2Grid[tid] = src[tid];
        }
        else if constexpr (GateCB == 12)
        {
            const auto *src = readfirstlanePtr(iq_tables.iq3xxs);
            smem.u.gu.small_grid.sIq3Grid[tid] = src[tid];
        }
        else if constexpr (GateCB == 11)
        {
            const auto *src = readfirstlanePtr(iq_tables.iq3s);
            smem.u.gu.small_grid.sIq3Grid[tid] = src[tid];
            smem.u.gu.small_grid.sIq3Grid[tid + 256] = src[tid + 256];
        }
        else if constexpr (GateCB == 8)
        {
            const std::uint32_t gt = static_cast<std::uint32_t>(tid);
            const std::uint32_t b0 = ((gt & 0x03u) << 4u) - 0x20u;
            const std::uint32_t b1 = ((gt & 0x0Cu) << 2u) - 0x20u;
            const std::uint32_t b2 = ((gt & 0x30u)      ) - 0x20u;
            const std::uint32_t b3 = ((gt & 0xC0u) >> 2u) - 0x20u;
            smem.u.gu.small_grid.sIq3Grid[gt] =
                (b0 & 0xFFu) | ((b1 & 0xFFu) << 8u) | ((b2 & 0xFFu) << 16u) | ((b3 & 0xFFu) << 24u);
        }
        if constexpr (kUpIq2xxsLds)
        {
            const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs));
            if constexpr (kHasIq2s)
                smem.u.gu.iq2s.sUpIq2xxsGrid[tid] = src[tid];
            else
                smem.u.gu.small_grid.sUpIq2xxsGrid[tid] = src[tid];
        }
        if constexpr (kGateIq2Lds || kGateIq3OrQ6Lds || kUpIq2xxsLds)
            __syncthreads();

        const std::uint32_t *gate_iq3_lds = kGateIq3OrQ6Lds ? smem.u.gu.small_grid.sIq3Grid : nullptr;
        const uint2 *gate_iq2_lds = (GateCB == 13)
            ? smem.u.gu.iq2s.sIq2sGrid
            : (kGateIq2Lds ? smem.u.gu.small_grid.sIq2Grid : nullptr);
        const std::uint64_t *gate_iq2_glb =
            (GateCB == 16) ? readfirstlanePtr(iq_tables.iq1s)
            : (GateCB == 13) ? readfirstlanePtr(iq_tables.iq2s)
            : (GateCB == 14) ? readfirstlanePtr(iq_tables.iq2xs)
            : (GateCB == 15) ? readfirstlanePtr(iq_tables.iq2xxs)
            : nullptr;

        auto *gh = readfirstlaneMutPtr(LLAMINAR_PFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);
        const auto *hq8 = readfirstlanePtr(LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_q8));
        const auto *hsc = readfirstlanePtr(LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_sc));
        const auto *hsm = readfirstlanePtr(LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_sm));
        auto *act_q8 = readfirstlaneMutPtr(LLAMINAR_PFOLLOWER_FIELD(scratch_act_q8));
        auto *act_sc = readfirstlaneMutPtr(LLAMINAR_PFOLLOWER_FIELD(scratch_act_sc));
        auto *act_sm = readfirstlaneMutPtr(LLAMINAR_PFOLLOWER_FIELD(scratch_act_sm));

        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const bool is_up = ((wave & 1) != 0);
        const int n_pairs = __builtin_amdgcn_readfirstlane((N + 127) >> 7);
        const int total_work = __builtin_amdgcn_readfirstlane(static_cast<int>(num_tiles) * n_pairs);

#if defined(__GFX9__)
        constexpr bool kUseSlc = true;
#else
        constexpr bool kUseSlc = false;
#endif

        #pragma unroll 1
        while (true)
        {
            const int tid0 = freshTid();
            if (tid0 == 0)
                smem.hdr.wi = static_cast<std::int32_t>(atomicAdd(&gh->next_gu_tile, 1u));
            __syncthreads();
            const int wi = __builtin_amdgcn_readfirstlane(smem.hdr.wi);
            if (wi >= total_work) break;

            int ti = 0, pair_ch = 0;
            if (__builtin_expect(n_pairs == 5, 1))
            {
                ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / 5u));
                pair_ch = __builtin_amdgcn_readfirstlane(wi - ti * 5);
            }
            else
            {
                std::uint32_t d_np = static_cast<std::uint32_t>(n_pairs);
                __asm__ volatile("" : "+s"(d_np));
                ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / d_np));
                pair_ch = __builtin_amdgcn_readfirstlane(wi - ti * static_cast<int>(d_np));
            }

            const std::uint32_t pt = __builtin_amdgcn_readfirstlane(gh->packed_tiles[ti]);
            const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
            const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
            const int cnt = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->expert_counts[eid]));
            const int off = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->expert_offsets[eid]));
            const int rows = __builtin_amdgcn_readfirstlane(min(kPrefillTM, cnt - frow));
            if (tid0 < rows)
            {
                const std::uint16_t eidx = gh->sorted_entry_idx[off + frow + tid0];
                smem.u.gu.comp.sIdx[tid0] = static_cast<int>(gh->entry_row[eidx]);
            }
            __syncthreads();

            const int ch = __builtin_amdgcn_readfirstlane(pair_ch * 2 + (wave >> 1));
            const int col = ch * 64 + (freshTid() & 63);
            const std::uint32_t ucol = static_cast<std::uint32_t>(col < N ? col : 0);

            const DeviceNativeQuantisedMatrixDesc wdesc = is_up ? bank_experts[eid].up : bank_experts[eid].gate;
            if (__builtin_expect(wdesc.codebook_id != (is_up ? UpCB : GateCB), 0))
                __builtin_trap();
            const uint8_t *wp = readfirstlanePtr(wdesc.payload);
            const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.scales));
            const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.mins));
            const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(wdesc.metadata_layout));

            float acc[kPrefillTM];
            float part[kPrefillTM];
            staticFor<kPrefillTM>([&](auto R) { acc[R.value] = 0.0f; part[R.value] = 0.0f; });
            const int k_parts = __builtin_amdgcn_readfirstlane(
                min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
            const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);

            // 1-shot division-free cooperative sA staging (KB=8 x TM=16 = 128 blocks, 1 block/thread!)
            auto stageSA8 = [&](int b0) __attribute__((always_inline)) {
                const int stid = freshTid();
                const int r_st = stid >> 3;
                const int kb_st = stid & 7;
                if (r_st < rows && b0 + kb_st < bpr)
                {
                    const std::uint32_t alin =
                        static_cast<std::uint32_t>(smem.u.gu.comp.sIdx[r_st]) * static_cast<std::uint32_t>(bpr) +
                        static_cast<std::uint32_t>(b0 + kb_st);
                    const uint4 u0 = loadSAddrU4(hq8, alin * 32u);
                    const uint4 u1 = loadSAddrU4(hq8, alin * 32u + 16u);
                    const float sc0 = __uint_as_float(loadSAddrU32(hsc, alin * 4u));
                    smem.u.gu.comp.sA[kb_st].a[r_st][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                    smem.u.gu.comp.sA[kb_st].a[r_st][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                    if constexpr (kNeedAnyAsym)
                    {
                        const std::int32_t sm0 = static_cast<std::int32_t>(loadSAddrU32(hsm, alin * 4u));
                        smem.u.gu.comp.sMeta[kb_st][r_st] = make_float2(sc0, static_cast<float>(sm0));
                    }
                    else
                    {
                        smem.u.gu.comp.sScale[kb_st][r_st] = sc0;
                    }
                }
                __syncthreads();
            };

            auto runWaveCB = [&]<int CB, bool CodedZeroPhase>(
                const std::uint32_t *iq3_lds,
                const std::uint64_t *iq2_glb,
                const uint2 *iq2_lds) __attribute__((always_inline))
            {
                constexpr std::uint8_t kFixedLay = CodedZeroPhase ? 0x80u : 0u;
                const std::uint8_t eff_lay = CodedZeroPhase ? kFixedLay : w_lay;
                constexpr bool kUseIq3 = (CB == 11 || CB == 12 || CB == 8);
                constexpr bool kUseIq2 = (CB == 13 || CB == 14 || CB == 15);
                constexpr bool kHotQ45 =
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    ((CB == 5 || CB == 7) && CodedZeroPhase);
#else
                    false;
#endif
                // Pure SLC stream with ZERO runtime cache_l2 branch -> ZERO post-prefetch vmcnt(0) stall!
                FastWeightBlock<CB> wcur{};
                std::uint32_t lin = ucol;
                if (bpr > 0)
                    fetchFastWeightBlockPtrsU32<CB, true, false, true, kUseSlc>(wp, ws, wm, eff_lay, lin, 0u, uN, wcur);

                int part_end = __builtin_amdgcn_readfirstlane(min(bpp, bpr));
                int done_parts = 0;

                #pragma unroll 1
                for (int b0 = 0; b0 < bpr; b0 += kPrefillKB)
                {
                    const int kb_len = __builtin_amdgcn_readfirstlane(min(kPrefillKB, bpr - b0));
                    std::uint32_t sb_word = 0u;
                    if constexpr (CodedZeroPhase)
                    {
                        const std::uint32_t sb_idx = (static_cast<std::uint32_t>(b0) >> 3u) * uN + ucol;
                        sb_word = loadFastSuperblockWord<CB, true>(wm, sb_idx);
                    }
                    stageSA8(b0);

                    #pragma unroll 1
                    for (int kb = 0; kb < kb_len; ++kb)
                    {
                        const int b = b0 + kb;
                        std::int32_t w[8];
                        float wf_sc = 0.0f, wf_mn = 0.0f;
                        std::uint32_t q_sm_pk = 0u;
                        if constexpr (kHotQ45)
                        {
                            pfUnpackHotQ45Coded<CB>(wcur, lin, sb_word, w, q_sm_pk);
#if defined(__HIP_DEVICE_COMPILE__)
                            __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                  "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(q_sm_pk));
#endif
                        }
                        else
                        {
                            unpackFastWeightBlock<CB, false, CodedZeroPhase, kUseIq3, (!CodedZeroPhase), kUseIq2, false>(
                                wcur, w, wf_sc, wf_mn, wm, eff_lay, lin, static_cast<std::uint32_t>(b), uN,
                                CodedZeroPhase, sb_word, iq3_lds, iq2_glb, iq2_lds);
#if defined(__HIP_DEVICE_COMPILE__)
                            if constexpr (kFastIsAsym<CB> || kFastIsDualSym<CB>)
                                __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                      "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                      "+v"(wf_sc), "+v"(wf_mn));
                            else if constexpr (CB != 19)
                                __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                      "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(wf_sc));
#endif
                        }

                        const bool has_nb = (b + 1 < bpr);
                        lin += has_nb ? uN : 0u;
                        if (has_nb)
                            fetchFastWeightBlockPtrsU32<CB, true, false, true, kUseSlc>(
                                wp, ws, wm, eff_lay, lin, static_cast<std::uint32_t>(b + 1), uN, wcur);

                        pfAccumulateTM16Exact<CB, kHotQ45>(
                            smem.u.gu.comp.sA[kb], smem.u.gu.comp.sMeta[kb], smem.u.gu.comp.sScale[kb],
                            w, wf_sc, wf_mn, q_sm_pk, rows, part);
                        if (__builtin_expect(b + 1 == part_end, 0))
                        {
                            pfFoldPartitionTM16(rows, k_parts == 1, acc, part);
                            part_end = __builtin_amdgcn_readfirstlane(min(part_end + bpp, bpr));
                            ++done_parts;
                        }
                    }
                    __syncthreads();
                }
                if (k_parts > 1 && done_parts < k_parts)
                {
                    int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                    __asm__ volatile("" : "+s"(r_lim));
#endif
                    auto canonRow = [&](auto R) __attribute__((always_inline)) {
                        if (r_lim > R.value)
                            acc[R.value] = device_fp32_contract::add(acc[R.value], 0.0f);
                    };
                    staticFor<4>(canonRow);
                    if (r_lim > 4)
                        staticFor<12>([&](auto I) { canonRow(std::integral_constant<int, 4 + I.value>{}); });
                }
            };

            if constexpr (GateCB == UpCB)
            {
                if constexpr (kFastIsSBCodedCapable<GateCB>)
                {
                    if (__builtin_expect(w_lay == 0x80u, 1))
                        runWaveCB.template operator()<GateCB, true>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                    else
                        runWaveCB.template operator()<GateCB, false>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                }
                else
                {
                    runWaveCB.template operator()<GateCB, false>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                }
            }
            else
            {
                // Wave-uniform GateCB != UpCB (e.g. UD-IQ1_S Layer 18 Gate=IQ2_S(13), Up=IQ2_XXS(15)): ZERO lane divergence!
                if (!is_up)
                {
                    if constexpr (kFastIsSBCodedCapable<GateCB>)
                    {
                        if (__builtin_expect(w_lay == 0x80u, 1))
                            runWaveCB.template operator()<GateCB, true>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                        else
                            runWaveCB.template operator()<GateCB, false>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                    }
                    else
                    {
                        runWaveCB.template operator()<GateCB, false>(gate_iq3_lds, gate_iq2_glb, gate_iq2_lds);
                    }
                }
                else
                {
                    const uint2 *up_iq2_lds = kUpIq2xxsLds
                        ? (kHasIq2s ? smem.u.gu.iq2s.sUpIq2xxsGrid : smem.u.gu.small_grid.sUpIq2xxsGrid)
                        : nullptr;
                    const std::uint64_t *up_iq2_glb =
                        (UpCB == 15) ? readfirstlanePtr(iq_tables.iq2xxs)
                        : (UpCB == 13) ? readfirstlanePtr(iq_tables.iq2s)
                        : (UpCB == 14) ? readfirstlanePtr(iq_tables.iq2xs)
                        : (UpCB == 16) ? readfirstlanePtr(iq_tables.iq1s)
                        : nullptr;
                    if constexpr (kFastIsSBCodedCapable<UpCB>)
                    {
                        if (__builtin_expect(w_lay == 0x80u, 1))
                            runWaveCB.template operator()<UpCB, true>(nullptr, up_iq2_glb, up_iq2_lds);
                        else
                            runWaveCB.template operator()<UpCB, false>(nullptr, up_iq2_glb, up_iq2_lds);
                    }
                    else
                    {
                        runWaveCB.template operator()<UpCB, false>(nullptr, up_iq2_glb, up_iq2_lds);
                    }
                }
            }

            // Cooperative Gate/Up LDS Exchange + Exact SwiGLU -> SoA Q8 Emission!
            // IQ2_S uses 4x8 rows (8,192 B, disjoint from iq2s grids @ 10,496 B); all others use 2x16 rows (16,384 B)!
            const int el = freshTid() & 63;
            const int half = el >> 5;
            const int l32 = el & 31;
            const int nc = ch * 2 + half;
            const int ecol = nc * 32 + l32;
            const bool ecol_ok = (ecol < N);
            const int pair_base = wave & ~1;
            constexpr int kGrpRows = kHasIq2s ? 8 : 16;
            constexpr int kNumGrps = kPrefillTM / kGrpRows;
            const int r_lo = (wave & 1) ? (kGrpRows / 2) : 0;

            auto exchRef = [&](int wv, int r, int c) __attribute__((always_inline)) -> float & {
                if constexpr (kHasIq2s)
                    return smem.u.gu.sExch8[wv][r][c];
                else
                    return smem.u.sExch16[wv][r][c];
            };

            #pragma unroll 1
            for (int grp = 0; grp < kNumGrps; ++grp)
            {
                const int rbase = grp * kGrpRows;
                if (rbase >= rows) break;
                if constexpr (kHasIq2s)
                {
                    if (grp == 0)
                        staticFor<8>([&](auto R) { if (R.value < rows) exchRef(wave, R.value, el) = acc[R.value]; });
                    else
                        staticFor<8>([&](auto R) { if (8 + R.value < rows) exchRef(wave, R.value, el) = acc[8 + R.value]; });
                }
                else
                {
                    staticFor<16>([&](auto R) { if (R.value < rows) exchRef(wave, R.value, el) = acc[R.value]; });
                }
                __syncthreads();
                const int glim = min(kGrpRows, rows - rbase);
                const int r_hi = min(glim, r_lo + (kGrpRows / 2));
                if (ecol_ok)
                {
                    #pragma unroll 1
                    for (int r = r_lo; r < r_hi; ++r)
                    {
                        const float g = exchRef(pair_base, r, el);
                        const float u = exchRef(pair_base + 1, r, el);
                        const std::size_t slot = static_cast<std::size_t>(off + frow + rbase + r);
                        pfEmitSwiGLUQ8SoA(g, u, l32, slot, bpr_n, nc, N, act_q8, act_sc, act_sm);
                    }
                }
                __syncthreads();
            }
        }
    }

    // =========================================================================
    // Phase 2: Unified SingleOut-TM16 Exact 0-ULP Down (256 cols/WI, KB=8 superblock-aligned, ALL 19 CBs!)
    //   - 1.0x HBM2 weight reads at M=512 (zero tile splitting!)
    //   - Pure GFX9 SLC streaming -> act_q8 (<=1.15 MB) & row_fixed32 stay 100% L2-resident!
    //   - Zero post-prefetch vmcnt(0) stalls & zero post-dot4 LDS stalls!
    // =========================================================================
    template <int DownCB>
    __device__ __forceinline__ void runPrefillPhase2Fast(
        const MappedFollowerMoEPrefillArgs &args,
        PrefillSharedLds &smem,
        const NativeEmbeddingIQTables &iq_tables) noexcept
    {
        const unsigned num_tiles = __builtin_amdgcn_readfirstlane(smem.hdr.num_tiles);
        if (num_tiles == 0u) return;

        const int tid = freshTid();
        const int N = __builtin_amdgcn_readfirstlane(LLAMINAR_PFOLLOWER_FIELD(hidden_columns));
        const int K = __builtin_amdgcn_readfirstlane(LLAMINAR_PFOLLOWER_FIELD(routed_columns));
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
        const unsigned use_wire = __builtin_amdgcn_readfirstlane(smem.hdr.use_prefill_wire);

        // Preload Down codebook LUTs into LDS once per CTA (Q2_0 uses pure-register v_perm_b32!)
        constexpr bool kUseIq3OrQ6Lds = (DownCB == 11 || DownCB == 12 || DownCB == 8);
        constexpr bool kUseIq2Lds = (DownCB == 13 || DownCB == 14 || DownCB == 15);
        if constexpr (DownCB == 8)
        {
            const std::uint32_t gt = static_cast<std::uint32_t>(tid);
            const std::uint32_t b0 = ((gt & 0x03u) << 4u) - 0x20u;
            const std::uint32_t b1 = ((gt & 0x0Cu) << 2u) - 0x20u;
            const std::uint32_t b2 = ((gt & 0x30u)      ) - 0x20u;
            const std::uint32_t b3 = ((gt & 0xC0u) >> 2u) - 0x20u;
            smem.u.dn.sDnIq3Grid[gt] =
                (b0 & 0xFFu) | ((b1 & 0xFFu) << 8u) | ((b2 & 0xFFu) << 16u) | ((b3 & 0xFFu) << 24u);
        }
        else if constexpr (DownCB == 12)
        {
            smem.u.dn.sDnIq3Grid[tid] = readfirstlanePtr(iq_tables.iq3xxs)[tid];
        }
        else if constexpr (DownCB == 11)
        {
            const auto *src = readfirstlanePtr(iq_tables.iq3s);
            smem.u.dn.sDnIq3Grid[tid] = src[tid];
            smem.u.dn.sDnIq3Grid[tid + 256] = src[tid + 256];
        }
        else if constexpr (DownCB == 13)
        {
            const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2s));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                smem.u.dn.sDnIq2Grid[i * 256 + tid] = src[i * 256 + tid];
        }
        else if constexpr (DownCB == 14)
        {
            const auto *src = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xs));
            smem.u.dn.sDnIq2Grid[tid] = src[tid];
            smem.u.dn.sDnIq2Grid[tid + 256] = src[tid + 256];
        }
        else if constexpr (DownCB == 15)
        {
            smem.u.dn.sDnIq2Grid[tid] = reinterpret_cast<const uint2 *>(readfirstlanePtr(iq_tables.iq2xxs))[tid];
        }
        if constexpr (kUseIq3OrQ6Lds || kUseIq2Lds)
            __syncthreads();

        const std::uint32_t *dn_iq3_lds = kUseIq3OrQ6Lds ? smem.u.dn.sDnIq3Grid : nullptr;
        const uint2 *dn_iq2_lds = kUseIq2Lds ? smem.u.dn.sDnIq2Grid : nullptr;
        const std::uint64_t *dn_iq2_glb =
            (DownCB == 13) ? readfirstlanePtr(iq_tables.iq2s)
            : (DownCB == 14) ? readfirstlanePtr(iq_tables.iq2xs)
            : (DownCB == 15) ? readfirstlanePtr(iq_tables.iq2xxs)
            : (DownCB == 16) ? readfirstlanePtr(iq_tables.iq1s)
            : nullptr;

        auto *gh = readfirstlaneMutPtr(LLAMINAR_PFOLLOWER_FIELD(scratch_header));
        const auto *bank_experts = readfirstlanePtr(smem.hdr.experts_table);
        const auto *aq8 = readfirstlanePtr(LLAMINAR_PFOLLOWER_FIELD(scratch_act_q8));
        const auto *asc = readfirstlanePtr(LLAMINAR_PFOLLOWER_FIELD(scratch_act_sc));
        const auto *asm_p = readfirstlanePtr(LLAMINAR_PFOLLOWER_FIELD(scratch_act_sm));
        auto *row_fixed32 = readfirstlaneMutPtr(LLAMINAR_PFOLLOWER_FIELD(scratch_row_fixed32));
        auto *mapped_ret = readfirstlaneMutPtr(
            phaseKernargField<MappedFollowerMoEPrefillArgs, float *,
                offsetof(MappedFollowerMoEPrefillArgs, return_packet) +
                offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                offsetof(MoEOverlayMappedReturnDeviceView, canonical_route_contributions_fp32)>());
        const unsigned slot_cap = __builtin_amdgcn_readfirstlane(
            static_cast<unsigned>(args.return_packet.returned.route_slot_capacity));

        const int n_chunks = __builtin_amdgcn_readfirstlane((N + 255) >> 8);
        const int total_work = __builtin_amdgcn_readfirstlane(static_cast<int>(num_tiles) * n_chunks);

#if defined(__GFX9__)
        constexpr bool kUseSlc = true;
#else
        constexpr bool kUseSlc = false;
#endif

        #pragma unroll 1
        while (true)
        {
            const int tid0 = freshTid();
            if (tid0 == 0)
                smem.hdr.wi = static_cast<std::int32_t>(atomicAdd(&gh->next_dn_tile, 1u));
            __syncthreads();
            const int wi = __builtin_amdgcn_readfirstlane(smem.hdr.wi);
            if (wi >= total_work) break;

            int ti = 0, cc = 0;
            if (__builtin_expect(n_chunks == 8, 1))
            {
                ti = __builtin_amdgcn_readfirstlane(wi >> 3);
                cc = __builtin_amdgcn_readfirstlane(wi & 7);
            }
            else if (__builtin_expect(n_chunks == 10, 1))
            {
                ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / 10u));
                cc = __builtin_amdgcn_readfirstlane(wi - ti * 10);
            }
            else
            {
                std::uint32_t d_nc = static_cast<std::uint32_t>(n_chunks);
                __asm__ volatile("" : "+s"(d_nc));
                ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / d_nc));
                cc = __builtin_amdgcn_readfirstlane(wi - ti * static_cast<int>(d_nc));
            }
            const int col0 = cc * 256 + tid0;
            const std::uint32_t ucol = static_cast<std::uint32_t>(col0 < N ? col0 : 0);

            const std::uint32_t pt = __builtin_amdgcn_readfirstlane(gh->packed_tiles[ti]);
            const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
            const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
            const int cnt = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->expert_counts[eid]));
            const int off = __builtin_amdgcn_readfirstlane(static_cast<int>(gh->expert_offsets[eid]));
            const int rows = __builtin_amdgcn_readfirstlane(min(kPrefillTM, cnt - frow));
            if (tid0 < rows)
            {
                const std::uint16_t eidx = gh->sorted_entry_idx[off + frow + tid0];
                smem.u.dn.sWeight[tid0] = gh->entry_weights[eidx];
                smem.u.dn.sOrigSlot[tid0] = gh->entry_orig_slots[eidx];
                smem.u.dn.sActiveRow[tid0] = gh->row_to_active[gh->entry_row[eidx]];
            }

            const DeviceNativeQuantisedMatrixDesc desc = bank_experts[eid].down;
            if (__builtin_expect(desc.codebook_id != DownCB, 0))
                __builtin_trap();
            const uint8_t *wp = readfirstlanePtr(desc.payload);
            const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(desc.scales));
            const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(desc.mins));
            const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.metadata_layout));

            float acc[kPrefillTM];
            float part[kPrefillTM];
            staticFor<kPrefillTM>([&](auto R) { acc[R.value] = 0.0f; part[R.value] = 0.0f; });
            const int k_parts = __builtin_amdgcn_readfirstlane(
                min(bpr, MoEProjectionNumericalContract::ordered_k_partitions));
            const int bpp = __builtin_amdgcn_readfirstlane(k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1);

            auto stageDnSA8 = [&](int b0) __attribute__((always_inline)) {
                const int stid = freshTid();
                const int r_st = stid >> 3;
                const int kb_st = stid & 7;
                if (r_st < rows && b0 + kb_st < bpr)
                {
                    const std::uint32_t alin =
                        static_cast<std::uint32_t>(off + frow + r_st) * static_cast<std::uint32_t>(bpr) +
                        static_cast<std::uint32_t>(b0 + kb_st);
                    const uint4 u0 = loadSAddrU4(aq8, alin * 32u);
                    const uint4 u1 = loadSAddrU4(aq8, alin * 32u + 16u);
                    const float sc0 = __uint_as_float(loadSAddrU32(asc, alin * 4u));
                    smem.u.dn.sA[kb_st].a[r_st][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                    smem.u.dn.sA[kb_st].a[r_st][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                    if constexpr (kFastIsAsym<DownCB>)
                    {
                        const std::int32_t sm0 = static_cast<std::int32_t>(loadSAddrU32(asm_p, alin * 4u));
                        smem.u.dn.sMeta[kb_st][r_st] = make_float2(sc0, static_cast<float>(sm0));
                    }
                    else
                    {
                        smem.u.dn.sScale[kb_st][r_st] = sc0;
                    }
                }
                __syncthreads();
            };

            auto runDn = [&]<bool CodedZeroPhase>() __attribute__((always_inline)) {
                constexpr std::uint8_t kFixedLay = CodedZeroPhase ? 0x80u : 0u;
                const std::uint8_t eff_lay = CodedZeroPhase ? kFixedLay : w_lay;
                constexpr bool kHotQ45 =
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    ((DownCB == 5 || DownCB == 7) && CodedZeroPhase);
#else
                    false;
#endif
                FastWeightBlock<DownCB> wcur{};
                std::uint32_t lin = ucol;
                if (bpr > 0)
                    fetchFastWeightBlockPtrsU32<DownCB, true, false, true, kUseSlc>(wp, ws, wm, eff_lay, lin, 0u, uN, wcur);

                int part_end = __builtin_amdgcn_readfirstlane(min(bpp, bpr));
                int done_parts = 0;

                #pragma unroll 1
                for (int b0 = 0; b0 < bpr; b0 += kPrefillKB)
                {
                    const int kb_len = __builtin_amdgcn_readfirstlane(min(kPrefillKB, bpr - b0));
                    std::uint32_t sb_word = 0u;
                    if constexpr (CodedZeroPhase)
                    {
                        const std::uint32_t sb_idx = (static_cast<std::uint32_t>(b0) >> 3u) * uN + ucol;
                        sb_word = loadFastSuperblockWord<DownCB, true>(wm, sb_idx);
                    }
                    stageDnSA8(b0);

                    #pragma unroll 1
                    for (int kb = 0; kb < kb_len; ++kb)
                    {
                        const int b = b0 + kb;
                        std::int32_t w[8];
                        float wf_sc = 0.0f, wf_mn = 0.0f;
                        std::uint32_t q_sm_pk = 0u;
                        if constexpr (kHotQ45)
                        {
                            pfUnpackHotQ45Coded<DownCB>(wcur, lin, sb_word, w, q_sm_pk);
#if defined(__HIP_DEVICE_COMPILE__)
                            __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                  "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(q_sm_pk));
#endif
                        }
                        else
                        {
                            unpackFastWeightBlock<DownCB, false, CodedZeroPhase, kUseIq3OrQ6Lds, (!CodedZeroPhase), kUseIq2Lds, false>(
                                wcur, w, wf_sc, wf_mn, wm, eff_lay, lin, static_cast<std::uint32_t>(b), uN,
                                CodedZeroPhase, sb_word, dn_iq3_lds, dn_iq2_glb, dn_iq2_lds);
#if defined(__HIP_DEVICE_COMPILE__)
                            if constexpr (kFastIsAsym<DownCB> || kFastIsDualSym<DownCB>)
                                __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                      "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                      "+v"(wf_sc), "+v"(wf_mn));
                            else if constexpr (DownCB != 19)
                                __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                      "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]), "+v"(wf_sc));
#endif
                        }

                        const bool has_nb = (b + 1 < bpr);
                        lin += has_nb ? uN : 0u;
                        if (has_nb)
                            fetchFastWeightBlockPtrsU32<DownCB, true, false, true, kUseSlc>(
                                wp, ws, wm, eff_lay, lin, static_cast<std::uint32_t>(b + 1), uN, wcur);

                        pfAccumulateTM16Exact<DownCB, kHotQ45>(
                            smem.u.dn.sA[kb], smem.u.dn.sMeta[kb], smem.u.dn.sScale[kb],
                            w, wf_sc, wf_mn, q_sm_pk, rows, part);
                        if (__builtin_expect(b + 1 == part_end, 0))
                        {
                            pfFoldPartitionTM16(rows, k_parts == 1, acc, part);
                            part_end = __builtin_amdgcn_readfirstlane(min(part_end + bpp, bpr));
                            ++done_parts;
                        }
                    }
                    __syncthreads();
                }
                if (k_parts > 1 && done_parts < k_parts)
                {
                    int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                    __asm__ volatile("" : "+s"(r_lim));
#endif
                    auto canonRow = [&](auto R) __attribute__((always_inline)) {
                        if (r_lim > R.value)
                            acc[R.value] = device_fp32_contract::add(acc[R.value], 0.0f);
                    };
                    staticFor<4>(canonRow);
                    if (r_lim > 4)
                        staticFor<12>([&](auto I) { canonRow(std::integral_constant<int, 4 + I.value>{}); });
                }
            };

            if constexpr (kFastIsSBCodedCapable<DownCB>)
            {
                if (__builtin_expect(w_lay == 0x80u, 1))
                    runDn.template operator()<true>();
                else
                    runDn.template operator()<false>();
            }
            else
            {
                runDn.template operator()<false>();
            }

            const int col = cc * 256 + freshTid();
            if (col < N)
            {
                auto *rf_glb = asGlobal(row_fixed32);
                int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                __asm__ volatile("" : "+s"(r_lim));
#endif
                if (use_wire != 0u)
                {
                    auto emitWire = [&](auto R) __attribute__((always_inline)) {
                        constexpr int r = R.value;
                        if (r_lim > r)
                        {
                            const int arow = smem.u.dn.sActiveRow[r];
                            if (arow >= 0)
                            {
                                const std::int32_t q = moe_activation_packet_device::quantizePrefillFixed32(
                                    rocm_native_quantised_weight_route_rn(smem.u.dn.sWeight[r], acc[r]));
                                if (q != 0)
                                {
                                    __hip_atomic_fetch_add(
                                        rf_glb + static_cast<std::size_t>(arow) * static_cast<std::size_t>(N) + col,
                                        q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                                }
                            }
                        }
                    };
                    staticFor<4>(emitWire);
                    if (r_lim > 4)
                        staticFor<12>([&](auto I) { emitWire(std::integral_constant<int, 4 + I.value>{}); });
                }
                else
                {
                    auto emitFp32 = [&](auto R) __attribute__((always_inline)) {
                        constexpr int r = R.value;
                        if (r_lim > r)
                        {
                            const int oslot = smem.u.dn.sOrigSlot[r];
                            if (oslot >= 0 && static_cast<unsigned>(oslot) < slot_cap)
                            {
                                __builtin_nontemporal_store(
                                    rocm_native_quantised_weight_route_rn(smem.u.dn.sWeight[r], acc[r]),
                                    mapped_ret + static_cast<std::size_t>(oslot) * static_cast<std::size_t>(N) + col);
                            }
                        }
                    };
                    staticFor<4>(emitFp32);
                    if (r_lim > 4)
                        staticFor<12>([&](auto I) { emitFp32(std::integral_constant<int, 4 + I.value>{}); });
                }
            }
        }
    }

    // =========================================================================
    // Complete All-19-Codebook Dynamic Compat Phases (0B spills, tiny .text!)
    // =========================================================================
    __device__ __forceinline__ void runPrefillPhase1Compat(
        const MappedFollowerMoEPrefillArgs &args,
        PrefillSharedLds &smem,
        const NativeEmbeddingIQTables &iq_tables) noexcept
    {
        (void)args;
        const unsigned num_tiles = smem.hdr.num_tiles;
        if (num_tiles == 0u) return;

        const int tid = static_cast<int>(threadIdx.x);
        const int N = LLAMINAR_PFOLLOWER_FIELD(routed_columns);
        const int K = LLAMINAR_PFOLLOWER_FIELD(hidden_columns);
        const int bpr = K >> 5;
        const int bpr_n = N >> 5;
        auto *gh = LLAMINAR_PFOLLOWER_FIELD(scratch_header);
        const auto *bank_experts = smem.hdr.experts_table;
        const auto *hq8 = LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_q8);
        const auto *hsc = LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_sc);
        const auto *hsm = LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_sm);
        auto *act_q8 = LLAMINAR_PFOLLOWER_FIELD(scratch_act_q8);
        auto *act_sc = LLAMINAR_PFOLLOWER_FIELD(scratch_act_sc);
        auto *act_sm = LLAMINAR_PFOLLOWER_FIELD(scratch_act_sm);

        rocm_q8_residual::NativeDecoder decoder{iq_tables};

        const int n_chunks = (N + 255) >> 8;
        const int total_work = static_cast<int>(num_tiles) * n_chunks;
        #pragma unroll 1
        while (true)
        {
            if (tid == 0)
                smem.hdr.wi = static_cast<std::int32_t>(atomicAdd(&gh->next_gu_tile, 1u));
            __syncthreads();
            const int wi = smem.hdr.wi;
            if (wi >= total_work) break;

            const int ti = wi / n_chunks;
            const int cc = wi - ti * n_chunks;
            const int col = cc * 256 + tid;
            const bool owns = (col < N);
            const std::uint32_t pt = gh->packed_tiles[ti];
            const int eid = static_cast<int>(pt & 0xFFFFu);
            const int frow = static_cast<int>(pt >> 16u);
            const int cnt = static_cast<int>(gh->expert_counts[eid]);
            const int off = static_cast<int>(gh->expert_offsets[eid]);
            const int rows = min(kPrefillTM, cnt - frow);
            if (tid < rows)
                smem.u.compat.sIdx[tid] = static_cast<int>(gh->entry_row[gh->sorted_entry_idx[off + frow + tid]]);
            __syncthreads();

            const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts[eid].gate;
            const DeviceNativeQuantisedMatrixDesc udesc = bank_experts[eid].up;
            const int k_parts = min(bpr, MoEProjectionNumericalContract::ordered_k_partitions);
            const int bpp = k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1;
            #pragma unroll 1
            for (int r = 0; r < rows; ++r)
            {
                const int src_row = smem.u.compat.sIdx[r];
                float gv = 0.0f, uv = 0.0f;
                float g_part = 0.0f, u_part = 0.0f;
                int part_end = min(bpp, bpr);
                int done_parts = 0;
                #pragma unroll 1
                for (int b0 = 0; b0 < bpr; b0 += 160)
                {
                    const int blen = min(160, bpr - b0);
                    if (tid < blen)
                    {
                        const std::size_t alin = static_cast<std::size_t>(src_row) * bpr + (b0 + tid);
                        const auto *src4 = reinterpret_cast<const int4 *>(hq8 + alin * 32u);
                        auto *dst4 = reinterpret_cast<int4 *>(smem.u.compat.row_q8[tid].codes);
                        dst4[0] = src4[0]; dst4[1] = src4[1];
                        smem.u.compat.row_q8[tid].scale = hsc[alin];
                        smem.u.compat.row_q8[tid].sum = hsm[alin];
                    }
                    __syncthreads();
                    if (owns)
                    {
                        auto q8_lds = asLds<const FastQ8Block48>(smem.u.compat.row_q8);
                        #pragma unroll 1
                        for (int kb = 0; kb < blen; ++kb)
                        {
                            const unsigned b = static_cast<unsigned>(b0 + kb);
                            g_part = device_fp32_contract::add(g_part, fastStreamBlockContributionIdxDynamic(
                                gdesc.codebook_id, decoder, gdesc.payload,
                                static_cast<const std::uint16_t *>(gdesc.scales),
                                static_cast<const std::uint16_t *>(gdesc.mins),
                                static_cast<const std::uint32_t *>(gdesc.emins), gdesc.metadata_layout,
                                b, static_cast<unsigned>(col), static_cast<unsigned>(N), q8_lds + kb));
                            u_part = device_fp32_contract::add(u_part, fastStreamBlockContributionIdxDynamic(
                                udesc.codebook_id, decoder, udesc.payload,
                                static_cast<const std::uint16_t *>(udesc.scales),
                                static_cast<const std::uint16_t *>(udesc.mins),
                                static_cast<const std::uint32_t *>(udesc.emins), udesc.metadata_layout,
                                b, static_cast<unsigned>(col), static_cast<unsigned>(N), q8_lds + kb));
                            if (static_cast<int>(b) + 1 == part_end)
                            {
                                const float gp = device_fp32_contract::multiply(g_part, 1.0f);
                                const float up = device_fp32_contract::multiply(u_part, 1.0f);
                                gv = (k_parts == 1) ? gp : device_fp32_contract::add(gv, gp);
                                uv = (k_parts == 1) ? up : device_fp32_contract::add(uv, up);
                                g_part = 0.0f; u_part = 0.0f;
                                part_end = min(part_end + bpp, bpr);
                                ++done_parts;
                            }
                        }
                    }
                    __syncthreads();
                }
                if (owns)
                {
                    if (k_parts > 1 && done_parts < k_parts)
                    {
                        gv = device_fp32_contract::add(gv, 0.0f);
                        uv = device_fp32_contract::add(uv, 0.0f);
                    }
                    const int l32 = tid & 31;
                    const int nc = col >> 5;
                    const std::size_t slot = static_cast<std::size_t>(off + frow + r);
                    pfEmitSwiGLUQ8SoA(gv, uv, l32, slot, bpr_n, nc, N, act_q8, act_sc, act_sm);
                }
            }
        }
    }

    __device__ __forceinline__ void runPrefillPhase2Compat(
        const MappedFollowerMoEPrefillArgs &args,
        PrefillSharedLds &smem,
        const NativeEmbeddingIQTables &iq_tables) noexcept
    {
        const unsigned num_tiles = smem.hdr.num_tiles;
        if (num_tiles == 0u) return;

        const int tid = static_cast<int>(threadIdx.x);
        const int N = LLAMINAR_PFOLLOWER_FIELD(hidden_columns);
        const int K = LLAMINAR_PFOLLOWER_FIELD(routed_columns);
        const int bpr = K >> 5;
        const unsigned use_wire = smem.hdr.use_prefill_wire;
        auto *gh = LLAMINAR_PFOLLOWER_FIELD(scratch_header);
        const auto *bank_experts = smem.hdr.experts_table;
        const auto *aq8 = LLAMINAR_PFOLLOWER_FIELD(scratch_act_q8);
        const auto *asc = LLAMINAR_PFOLLOWER_FIELD(scratch_act_sc);
        const auto *asm_p = LLAMINAR_PFOLLOWER_FIELD(scratch_act_sm);
        auto *row_fixed32 = LLAMINAR_PFOLLOWER_FIELD(scratch_row_fixed32);
        auto *mapped_ret = args.return_packet.returned.canonical_route_contributions_fp32;
        const unsigned slot_cap = static_cast<unsigned>(args.return_packet.returned.route_slot_capacity);

        rocm_q8_residual::NativeDecoder decoder{iq_tables};

        const int n_chunks = (N + 255) >> 8;
        const int total_work = static_cast<int>(num_tiles) * n_chunks;
        #pragma unroll 1
        while (true)
        {
            if (tid == 0)
                smem.hdr.wi = static_cast<std::int32_t>(atomicAdd(&gh->next_dn_tile, 1u));
            __syncthreads();
            const int wi = smem.hdr.wi;
            if (wi >= total_work) break;

            const int ti = wi / n_chunks;
            const int cc = wi - ti * n_chunks;
            const int col = cc * 256 + tid;
            const bool owns = (col < N);
            const std::uint32_t pt = gh->packed_tiles[ti];
            const int eid = static_cast<int>(pt & 0xFFFFu);
            const int frow = static_cast<int>(pt >> 16u);
            const int cnt = static_cast<int>(gh->expert_counts[eid]);
            const int off = static_cast<int>(gh->expert_offsets[eid]);
            const int rows = min(kPrefillTM, cnt - frow);
            if (tid < rows)
            {
                const std::uint16_t eidx = gh->sorted_entry_idx[off + frow + tid];
                smem.u.compat.sWeight[tid] = gh->entry_weights[eidx];
                smem.u.compat.sOrigSlot[tid] = gh->entry_orig_slots[eidx];
                smem.u.compat.sActiveRow[tid] = gh->row_to_active[gh->entry_row[eidx]];
            }
            __syncthreads();

            const DeviceNativeQuantisedMatrixDesc desc = bank_experts[eid].down;
            const int k_parts = min(bpr, MoEProjectionNumericalContract::ordered_k_partitions);
            const int bpp = k_parts > 0 ? ((bpr + k_parts - 1) / k_parts) : 1;
            #pragma unroll 1
            for (int r = 0; r < rows; ++r)
            {
                float acc = 0.0f;
                float part = 0.0f;
                int part_end = min(bpp, bpr);
                int done_parts = 0;
                #pragma unroll 1
                for (int b0 = 0; b0 < bpr; b0 += 160)
                {
                    const int blen = min(160, bpr - b0);
                    if (tid < blen)
                    {
                        const std::size_t alin = static_cast<std::size_t>(off + frow + r) * bpr + (b0 + tid);
                        const auto *src4 = reinterpret_cast<const int4 *>(aq8 + alin * 32u);
                        auto *dst4 = reinterpret_cast<int4 *>(smem.u.compat.row_q8[tid].codes);
                        dst4[0] = src4[0]; dst4[1] = src4[1];
                        smem.u.compat.row_q8[tid].scale = asc[alin];
                        smem.u.compat.row_q8[tid].sum = asm_p[alin];
                    }
                    __syncthreads();
                    if (owns)
                    {
                        auto q8_lds = asLds<const FastQ8Block48>(smem.u.compat.row_q8);
                        #pragma unroll 1
                        for (int kb = 0; kb < blen; ++kb)
                        {
                            const int b = b0 + kb;
                            part = device_fp32_contract::add(part, fastStreamBlockContributionIdxDynamic(
                                desc.codebook_id, decoder, desc.payload,
                                static_cast<const std::uint16_t *>(desc.scales),
                                static_cast<const std::uint16_t *>(desc.mins),
                                static_cast<const std::uint32_t *>(desc.emins), desc.metadata_layout,
                                static_cast<unsigned>(b), static_cast<unsigned>(col),
                                static_cast<unsigned>(N), q8_lds + kb));
                            if (b + 1 == part_end)
                            {
                                const float pval = device_fp32_contract::multiply(part, 1.0f);
                                acc = (k_parts == 1) ? pval : device_fp32_contract::add(acc, pval);
                                part = 0.0f;
                                part_end = min(part_end + bpp, bpr);
                                ++done_parts;
                            }
                        }
                    }
                    __syncthreads();
                }
                if (owns)
                {
                    if (k_parts > 1 && done_parts < k_parts)
                        acc = device_fp32_contract::add(acc, 0.0f);
                    const float weighted = rocm_native_quantised_weight_route_rn(smem.u.compat.sWeight[r], acc);
                    if (use_wire != 0u)
                    {
                        const int arow = smem.u.compat.sActiveRow[r];
                        if (arow >= 0)
                            atomicAdd(row_fixed32 + static_cast<std::size_t>(arow) * static_cast<std::size_t>(N) + col,
                                      moe_activation_packet_device::quantizePrefillFixed32(weighted));
                    }
                    else
                    {
                        const int oslot = smem.u.compat.sOrigSlot[r];
                        if (oslot >= 0 && static_cast<unsigned>(oslot) < slot_cap)
                            __builtin_nontemporal_store(weighted, mapped_ret + static_cast<std::size_t>(oslot) * static_cast<std::size_t>(N) + col);
                    }
                }
            }
        }
    }

    // =========================================================================
    // Complete Resident Prefill Follower Megakernel Body (M = 17..512)
    // =========================================================================
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB = GateCB>
    __device__ __forceinline__ void fastMappedFollowerMoEPrefillBody(
        MappedFollowerMoEPrefillArgs &args,
        NativeEmbeddingIQTables &iq_tables,
        PrefillSharedLds &smem) noexcept
    {
        {
            FastWeightedGridBarrier entry_grid{LLAMINAR_PFOLLOWER_FIELD(barrier_state)};
            entry_grid.validateEntry();
        }

        // =====================================================================
        // Phase 0a (Block 0, 256 thr): Acquire + uint4 Metadata Burst + Parallel Validate +
        //          Split P2P Overlap + 1-Cycle LDS CSR + 5-Bucket Descending TM=16 Directory
        // =====================================================================
        if (blockIdx.x == 0u)
        {
            const unsigned tid = threadIdx.x;
            auto *gh = LLAMINAR_PFOLLOWER_FIELD(scratch_header);

            if (tid == 0u)
            {
                std::uint64_t observed = 0u;
                while (true)
                {
                    observed = __hip_atomic_load(
                        args.dispatch_acquire.signal, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    if (observed >= args.dispatch_acquire.value) break;
                    __builtin_amdgcn_s_sleep(1u);
                }
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
                smem.u.p0.dispatch_timeline = observed;
                smem.u.p0.bad_row_flag = 0u;
            }
            __syncthreads();

            // Parallel uint4 PCIe burst for dispatch descriptor, row_ids, and entry_offsets + 256-thr row validation
            {
                using U32x4Align4 = std::uint32_t __attribute__((ext_vector_type(4), aligned(4)));
                const auto &pkt = args.dispatch_packet.packet;
                if (tid < kPrefillDescWords)
                {
                    const std::uint32_t bank = moeOverlayActivationBufferIndex(args.dispatch_packet.stage_ordinal);
                    const auto *desc_src = reinterpret_cast<const std::uint64_t *>(
                        &args.dispatch_packet.control->buffers[bank].dispatch_descriptor);
                    smem.u.p0.desc_words[tid] = moe_activation_packet_device::loadPeerPublished(desc_src + tid);
                }
                __syncthreads();

                constexpr unsigned kLiveRowsWord =
                    offsetof(MoEOverlayActivationPayloadDescriptor, live_rows) / sizeof(std::uint64_t);
                const unsigned peek_lr = static_cast<unsigned>(
                    min(static_cast<std::uint64_t>(kMaxMappedFollowerGroupedRows),
                        min(pkt.row_capacity, smem.u.p0.desc_words[kLiveRowsWord])));

                const bool rid_al16 = ((reinterpret_cast<std::uintptr_t>(pkt.row_ids) & 15u) == 0u);
                const unsigned lr_u4 = peek_lr >> 2u;
                if (rid_al16)
                {
                    if (tid < lr_u4)
                    {
                        const uint4 v = moe_activation_packet_device::loadPeerPublishedUint4(
                            reinterpret_cast<const uint4 *>(pkt.row_ids) + tid);
                        reinterpret_cast<uint4 *>(smem.u.p0.row_ids)[tid] = v;
                        reinterpret_cast<U32x4Align4 *>(gh->row_ids)[tid] = U32x4Align4{v.x, v.y, v.z, v.w};
                    }
                    if (tid < (peek_lr & 3u))
                    {
                        const unsigned r = (lr_u4 << 2u) + tid;
                        const std::int32_t rid = moe_activation_packet_device::loadPeerPublished(pkt.row_ids + r);
                        smem.u.p0.row_ids[r] = rid;
                        gh->row_ids[r] = rid;
                    }
                }
                else
                {
                    for (unsigned r = tid; r < peek_lr; r += 256u)
                    {
                        const std::int32_t rid = moe_activation_packet_device::loadPeerPublished(pkt.row_ids + r);
                        smem.u.p0.row_ids[r] = rid;
                        gh->row_ids[r] = rid;
                    }
                }

                const bool off_al16 = ((reinterpret_cast<std::uintptr_t>(pkt.entry_offsets) & 15u) == 0u);
                const unsigned off_n = peek_lr + 1u;
                const unsigned off_u4 = off_n >> 2u;
                if (off_al16)
                {
                    if (tid < off_u4)
                    {
                        const uint4 v = moe_activation_packet_device::loadPeerPublishedUint4(
                            reinterpret_cast<const uint4 *>(pkt.entry_offsets) + tid);
                        reinterpret_cast<uint4 *>(smem.u.p0.entry_offsets)[tid] = v;
                        reinterpret_cast<U32x4Align4 *>(gh->entry_offsets)[tid] = U32x4Align4{v.x, v.y, v.z, v.w};
                    }
                    if (tid < (off_n & 3u))
                    {
                        const unsigned r = (off_u4 << 2u) + tid;
                        const std::int32_t eoff = moe_activation_packet_device::loadPeerPublished(pkt.entry_offsets + r);
                        smem.u.p0.entry_offsets[r] = eoff;
                        gh->entry_offsets[r] = eoff;
                    }
                }
                else
                {
                    for (unsigned r = tid; r < off_n; r += 256u)
                    {
                        const std::int32_t eoff = moe_activation_packet_device::loadPeerPublished(pkt.entry_offsets + r);
                        smem.u.p0.entry_offsets[r] = eoff;
                        gh->entry_offsets[r] = eoff;
                    }
                }
                __syncthreads();

                const int phys_r = args.dispatch_packet.physical_rows;
                const int tk = pkt.top_k;
                for (unsigned r = tid; r < peek_lr; r += 256u)
                {
                    const std::int32_t rid = smem.u.p0.row_ids[r];
                    const std::int32_t b = smem.u.p0.entry_offsets[r];
                    const std::int32_t e = smem.u.p0.entry_offsets[r + 1u];
                    if (rid < 0 || rid >= phys_r || e < b || (e - b) > tk)
                        smem.u.p0.bad_row_flag = 1u;
                }
                __syncthreads();
            }

            if (tid == 0u)
            {
                const bool valid_active = prefillValidateDispatchProtocol(
                    args.dispatch_packet, smem.u.p0.desc_words, smem.u.p0.dispatch_timeline,
                    smem.u.p0.row_ids, smem.u.p0.entry_offsets, smem.u.p0.bad_row_flag);
                const auto *grant = args.dispatch_packet.grant;
                const bool grant_ok = grant &&
                    grant->state == static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active) &&
                    grant->code == static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                const bool valid_empty = (!valid_active) && grant_ok;
                smem.u.p0.valid_active_flag = valid_active ? 1u : 0u;
                smem.u.p0.valid_empty_flag = valid_empty ? 1u : 0u;
                gh->p2p_active_flags = 0u;
                gh->p2p_union_count = 0u;

                if (!valid_active)
                {
                    if (!args.p2p.active())
                    {
                        groupedFollowerPackReturnMetadataGranted(args.return_packet);
                        __threadfence_system();
                        moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);
                    }
                    auto *sample = LLAMINAR_PFOLLOWER_FIELD(service_telemetry_sample);
                    if (sample && sample->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                    {
                        sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                    }
                    const unsigned use_wire_empty = valid_empty && moeOverlayUsesFixedPointReturnWire(
                        args.dispatch_packet.prefill_wire_policy, grant->graph_role, args.dispatch_packet.physical_rows) ? 1u : 0u;
                    smem.hdr.live_rows = 0u;
                    smem.hdr.live_entries = 0u;
                    smem.hdr.local_live_count = 0u;
                    smem.hdr.active_row_count = 0u;
                    smem.hdr.num_tiles = 0u;
                    smem.hdr.use_prefill_wire = use_wire_empty;
                    gh->live_rows = 0u;
                    gh->live_entries = 0u;
                    gh->local_live_count = 0u;
                    gh->active_row_count = 0u;
                    gh->num_tiles = 0u;
                    gh->use_prefill_wire = use_wire_empty;
                }
                else
                {
                    auto *sample = LLAMINAR_PFOLLOWER_FIELD(service_telemetry_sample);
                    if (sample)
                    {
                        sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                        sample->begin_tick = static_cast<std::uint64_t>(wall_clock64());
                        sample->armed = 1u;
                    }
                    const unsigned lr = static_cast<unsigned>(grant->live_rows);
                    const unsigned le = static_cast<unsigned>(grant->live_entries);
                    const unsigned use_wire = moeOverlayUsesFixedPointReturnWire(
                        args.dispatch_packet.prefill_wire_policy, grant->graph_role, args.dispatch_packet.physical_rows) ? 1u : 0u;
                    smem.hdr.live_rows = lr;
                    smem.hdr.live_entries = le;
                    smem.hdr.use_prefill_wire = use_wire;
                    smem.u.p0.active_row_count = 0u;
                    gh->live_rows = lr;
                    gh->live_entries = le;
                    gh->use_prefill_wire = use_wire;
                    gh->active_row_count = 0u;
                    gh->next_gu_tile = 0u;
                    gh->next_dn_tile = 0u;
                    prefillAcquireBankMetadata(
                        smem.hdr, gh,
                        reinterpret_cast<DeviceMoELayerRuntimeView *>(LLAMINAR_PFOLLOWER_FIELD(runtime)),
                        static_cast<unsigned>(LLAMINAR_PFOLLOWER_FIELD(experts)));
                }
            }
            __syncthreads();

            // Split In-Switch P2P Phase 0a Send BEFORE CSR so mailbox flight overlaps with CSR build!
            std::uint32_t my_p2p_mode = 0u;
            if (args.p2p.active())
            {
                const unsigned H_p0 = static_cast<unsigned>(LLAMINAR_PFOLLOWER_FIELD(hidden_columns));
                const unsigned phys_p0 = static_cast<unsigned>(LLAMINAR_PFOLLOWER_FIELD(physical_rows));
                const bool shared_phys_p0 =
                    (args.dispatch_packet.hidden_payload_layout ==
                     MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows);
                const bool exact_q8_ok_p0 = (smem.hdr.use_prefill_wire != 0u) && ((H_p0 & 31u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(args.dispatch_packet.packet.hidden_rows_fp32) & 15u) == 0u);
                const bool ret_ok_p0 = (smem.hdr.use_prefill_wire != 0u) && ((H_p0 & 7u) == 0u) &&
                    (args.return_packet.returned.row_wide_flags != nullptr) &&
                    ((reinterpret_cast<std::uintptr_t>(args.return_packet.returned.canonical_route_contributions_fp32) & 15u) == 0u);
                const bool p0b_want = ((args.p2p.enable_flags & kMappedFollowerP2PEnableBroadcast) != 0u) &&
                                      shared_phys_p0 && exact_q8_ok_p0;
                const bool p2b_want = ((args.p2p.enable_flags & kMappedFollowerP2PEnableReturnFold) != 0u) &&
                                      shared_phys_p0 && ret_ok_p0;
                const bool valid_active_p0 = (smem.u.p0.valid_active_flag != 0u);
                const bool valid_empty_p0 = (smem.u.p0.valid_empty_flag != 0u);
                const bool aborted_p0 = (!valid_active_p0) && (!valid_empty_p0);

                my_p2p_mode = pfP2pPhase0aSend(
                    args.p2p, gh, phys_p0,
                    valid_active_p0 ? smem.hdr.live_rows : 0u,
                    smem.u.p0.row_ids, smem.u.p0.entry_offsets,
                    p0b_want, p2b_want, valid_empty_p0, aborted_p0);
            }

            const unsigned le = smem.hdr.live_entries;
            if (le > 0u)
            {
                const unsigned lr = smem.hdr.live_rows;
                const unsigned bank_experts = min(smem.hdr.expert_count, static_cast<unsigned>(kMaxMappedFollowerPrefillExperts));
                const std::uint8_t *local_mask = smem.hdr.local_compute_mask;
                const bool obs_hist = (LLAMINAR_PFOLLOWER_FIELD(observe_histogram) != 0u);
                std::uint64_t *h_sel = smem.hdr.hist_sel;
                std::uint64_t *h_loc = smem.hdr.hist_loc;
                const auto &pkt = args.dispatch_packet.packet;

                // 1) Zero 1-cycle LDS uint16_t expert_counts (ZERO global atomics!)
                for (unsigned e = tid; e < bank_experts; e += 256u)
                    smem.u.p0.expert_counts[e] = 0u;
                __syncthreads();

                // 2) Parallel uint4 PCIe burst of entry metadata + local filter + histogram + 1-cycle LDS expert_counts!
                const bool al16 =
                    ((reinterpret_cast<std::uintptr_t>(pkt.expert_ids) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(pkt.route_weights) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(pkt.original_route_slots) & 15u) == 0u);
                const unsigned le_u4 = al16 ? (le >> 2u) : 0u;
                auto *lds_cnt32 = reinterpret_cast<std::uint32_t *>(smem.u.p0.expert_counts);

                auto handleEntry = [&](unsigned idx, int eid, float wt, int oslot) __attribute__((always_inline)) {
                    const bool is_local = (eid >= 0 && static_cast<unsigned>(eid) < bank_experts &&
                                           local_mask != nullptr && local_mask[eid] != 0u);
                    gh->entry_experts[idx] = is_local ? eid : -1;
                    gh->entry_weights[idx] = wt;
                    gh->entry_orig_slots[idx] = oslot;
                    if (is_local)
                    {
                        const std::uint32_t ue = static_cast<std::uint32_t>(eid);
                        atomicAdd(lds_cnt32 + (ue >> 1u), (ue & 1u) ? 0x00010000u : 1u);
                        if (obs_hist)
                        {
                            if (h_sel)
                                __hip_atomic_fetch_add(reinterpret_cast<unsigned long long *>(h_sel + eid),
                                                       1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                            if (h_loc)
                                __hip_atomic_fetch_add(reinterpret_cast<unsigned long long *>(h_loc + eid),
                                                       1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                };
                for (unsigned q = tid; q < le_u4; q += 256u)
                {
                    const uint4 e4 = moe_activation_packet_device::loadPeerPublishedUint4(
                        reinterpret_cast<const uint4 *>(pkt.expert_ids) + q);
                    const uint4 w4 = moe_activation_packet_device::loadPeerPublishedUint4(
                        reinterpret_cast<const uint4 *>(pkt.route_weights) + q);
                    const uint4 o4 = moe_activation_packet_device::loadPeerPublishedUint4(
                        reinterpret_cast<const uint4 *>(pkt.original_route_slots) + q);
                    const unsigned b = q << 2u;
                    handleEntry(b + 0u, static_cast<int>(e4.x), __uint_as_float(w4.x), static_cast<int>(o4.x));
                    handleEntry(b + 1u, static_cast<int>(e4.y), __uint_as_float(w4.y), static_cast<int>(o4.y));
                    handleEntry(b + 2u, static_cast<int>(e4.z), __uint_as_float(w4.z), static_cast<int>(o4.z));
                    handleEntry(b + 3u, static_cast<int>(e4.w), __uint_as_float(w4.w), static_cast<int>(o4.w));
                }
                for (unsigned idx = (le_u4 << 2u) + tid; idx < le; idx += 256u)
                {
                    handleEntry(
                        idx,
                        moe_activation_packet_device::loadPeerPublished(pkt.expert_ids + idx),
                        moe_activation_packet_device::loadPeerPublished(pkt.route_weights + idx),
                        moe_activation_packet_device::loadPeerPublished(pkt.original_route_slots + idx));
                }
                __syncthreads();

                // 3) Parallel per-row active compaction (1-cycle LDS atomic) + entry_row back-pointer fill
                for (unsigned r = tid; r < lr; r += 256u)
                {
                    const std::int32_t beg = smem.u.p0.entry_offsets[r];
                    const std::int32_t end = smem.u.p0.entry_offsets[r + 1u];
                    if (end > beg)
                    {
                        const unsigned arow = atomicAdd(&smem.u.p0.active_row_count, 1u);
                        gh->row_to_active[r] = static_cast<std::int32_t>(arow);
                        gh->active_to_row[arow] = static_cast<std::int32_t>(r);
                        gh->active_orig0[arow] = gh->entry_orig_slots[beg];
                        for (std::int32_t i = beg; i < end; ++i)
                            gh->entry_row[i] = static_cast<std::uint16_t>(r);
                    }
                    else
                    {
                        gh->row_to_active[r] = -1;
                    }
                }
                __syncthreads();

                // 4) Parallel Wave-Scan exclusive prefix sums + 5-bucket descending-rows TM=16 tile directory!
                const unsigned chunk = (bank_experts + 255u) >> 8u;
                const unsigned e_beg = min(bank_experts, tid * chunk);
                const unsigned e_end = min(bank_experts, e_beg + chunk);
                std::uint32_t my_cnt = 0u;
                std::uint32_t my_bk[kPrefillTileBuckets]{};
                for (unsigned e = e_beg; e < e_end; ++e)
                {
                    const std::uint32_t c = static_cast<std::uint32_t>(smem.u.p0.expert_counts[e]);
                    gh->expert_counts[e] = c;
                    my_cnt += c;
                    for (std::uint32_t f = 0u; f < c; f += 16u)
                        ++my_bk[pfTileBucket(min(16u, c - f))];
                }
                const std::uint32_t tot_cnt = pfBlockExclusiveScan256(my_cnt, smem.u.p0.scan_buf, smem.u.p0.wave_sums);
                std::uint32_t tot_tiles = 0u;
                #pragma unroll
                for (unsigned bk = 0u; bk < kPrefillTileBuckets; ++bk)
                {
                    if (tid == 0u) smem.u.p0.bucket_base[bk] = tot_tiles;
                    tot_tiles += pfBlockExclusiveScan256(my_bk[bk], smem.u.p0.bucket_scan[bk], smem.u.p0.wave_sums);
                }
                if (tid == 0u)
                {
                    gh->local_live_count = tot_cnt;
                    gh->num_tiles = tot_tiles;
                    gh->active_row_count = smem.u.p0.active_row_count;
                }
                __syncthreads();

                // Emit descending-rows packed_tiles AND initialize LDS expert_write_cursor IN-PLACE!
                std::uint32_t off_c = smem.u.p0.scan_buf[tid];
                std::uint32_t off_bk[kPrefillTileBuckets];
                #pragma unroll
                for (unsigned bk = 0u; bk < kPrefillTileBuckets; ++bk)
                    off_bk[bk] = smem.u.p0.bucket_base[bk] + smem.u.p0.bucket_scan[bk][tid];
                for (unsigned e = e_beg; e < e_end; ++e)
                {
                    const std::uint32_t c = static_cast<std::uint32_t>(smem.u.p0.expert_counts[e]);
                    gh->expert_offsets[e] = off_c;
                    smem.u.p0.expert_counts[e] = static_cast<std::uint16_t>(off_c);
                    off_c += c;
                    for (std::uint32_t f = 0u; f < c; f += 16u)
                    {
                        const unsigned bk = pfTileBucket(min(16u, c - f));
                        gh->packed_tiles[off_bk[bk]++] = (f << 16u) | e;
                    }
                }
                __syncthreads();

                // 5) ZERO-global-atomic parallel CSR scatter via 1-cycle LDS uint16_t write cursor!
                for (unsigned idx = tid; idx < le; idx += 256u)
                {
                    const int eid = gh->entry_experts[idx];
                    if (eid >= 0)
                    {
                        const std::uint32_t ue = static_cast<std::uint32_t>(eid);
                        const std::uint32_t old = atomicAdd(lds_cnt32 + (ue >> 1u), (ue & 1u) ? 0x00010000u : 1u);
                        const std::uint32_t pos = (ue & 1u) ? (old >> 16u) : (old & 0xFFFFu);
                        gh->sorted_entry_idx[pos] = static_cast<std::uint16_t>(idx);
                    }
                }
                __threadfence_block();
                __syncthreads();
            }

            // Split In-Switch P2P Phase 0a Receive & 256-Thread Parallel Routing Table Build!
            if (args.p2p.active())
            {
                const unsigned phys_p0 = static_cast<unsigned>(LLAMINAR_PFOLLOWER_FIELD(physical_rows));
                const bool valid_active_p0 = (smem.u.p0.valid_active_flag != 0u);
                const bool valid_empty_p0 = (smem.u.p0.valid_empty_flag != 0u);
                pfP2pPhase0aRecvAndBuild(
                    args.p2p, args.dispatch_packet.control, gh, smem, phys_p0, my_p2p_mode, valid_empty_p0);

                if (tid == 0u && !valid_active_p0 &&
                    (gh->p2p_active_flags & kP2PActiveParticipating) == 0u)
                {
                    groupedFollowerPackReturnMetadataGranted(args.return_packet);
                    __threadfence_system();
                    moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);
                }
                __syncthreads();
            }
        }

        // Barrier 0: Block 0 published prefill header + CSR + descending TM=16 tiles (or empty return!)
        FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<0>();

        // Broadcast compact header into every CTA's static LDS
        {
            const auto *gh = LLAMINAR_PFOLLOWER_FIELD(scratch_header);
            if (threadIdx.x == 0u)
            {
                smem.hdr.live_rows = gh->live_rows;
                smem.hdr.live_entries = gh->live_entries;
                smem.hdr.local_live_count = gh->local_live_count;
                smem.hdr.active_row_count = gh->active_row_count;
                smem.hdr.expert_count = gh->expert_count;
                smem.hdr.use_prefill_wire = gh->use_prefill_wire;
                smem.hdr.num_tiles = gh->num_tiles;
                smem.hdr.p2p_active_flags = gh->p2p_active_flags;
                smem.hdr.p2p_union_count = gh->p2p_union_count;
                smem.hdr.experts_table = gh->experts_table;
                smem.hdr.local_compute_mask = gh->local_compute_mask;
            }
            __syncthreads();
        }

        if (smem.hdr.live_entries == 0u &&
            (smem.hdr.p2p_active_flags & kP2PActiveParticipating) == 0u)
            return;

        // =====================================================================
        // Phase 0b (ALL CTAs in parallel): Barrier-Free LDS-Free ExactQ8 -> SoA Q8 + Stage-2 Zero row_fixed32
        // =====================================================================
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned H = static_cast<unsigned>(LLAMINAR_PFOLLOWER_FIELD(hidden_columns));
            const unsigned blocks = H >> 5u;
            const unsigned active_rows = smem.hdr.active_row_count;
            const unsigned use_wire = smem.hdr.use_prefill_wire;
            const auto *gh = LLAMINAR_PFOLLOWER_FIELD(scratch_header);
            const auto &dp = args.dispatch_packet;
            const bool shared_phys =
                (dp.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows);
            const float *src_hidden_base = dp.packet.hidden_rows_fp32;
            auto *dst_hq8 = LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_q8);
            auto *dst_hsc = LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_sc);
            auto *dst_hsm = LLAMINAR_PFOLLOWER_FIELD(scratch_hidden_sm);
            auto *row_fixed32 = LLAMINAR_PFOLLOWER_FIELD(scratch_row_fixed32);

            if ((smem.hdr.p2p_active_flags & kP2PActiveP0b) != 0u)
            {
                // Stage 1: Each peer reads ONLY its 1/K striped share of union_rows from Host RAM
                // and posted-P2P broadcasts ExactQ8 rows to active peers over the switch fabric!
                const unsigned K = args.p2p.peer_count;
                const unsigned my_peer = args.p2p.my_peer_id;
                const unsigned union_cnt = smem.hdr.p2p_union_count;
                #pragma unroll 1
                for (unsigned u = my_peer + bid * K; u < union_cnt; u += gdim * K)
                {
                    const unsigned rid = static_cast<unsigned>(gh->p2p_union_rows[u]);
                    const unsigned other_peers =
                        static_cast<unsigned>(gh->p2p_rid_peer_mask[rid]) & ~(1u << my_peer);
                    const int my_local_row = static_cast<int>(gh->p2p_rid_to_local_row[rid]);
                    const float *src_row = src_hidden_base + std::size_t(rid) * H;
                    pfP0bPushRow(
                        args.p2p, other_peers, my_local_row, rid, src_row,
                        dst_hq8, dst_hsc, dst_hsm, smem.u.p0b.q8_stage, H);
                }

                // Drain all CTAs' P0b posted P2P writes -> peer barrier -> release all CTAs for local HBM2 consume.
                FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<1>();
                p2pBlock0SyncPeers<0u>(args.p2p, dp.control);
                FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<0>();

                // Stage 2: Consume remaining (K-1)/K rows from OWN local uncached hidden_inbox + zero row_fixed32.
                std::uint8_t *own_slab = args.p2p.peer_slabs[my_peer];
                #pragma unroll 1
                for (unsigned arow = bid; arow < active_rows; arow += gdim)
                {
                    if (use_wire != 0u)
                    {
                        auto *z4 = reinterpret_cast<uint4 *>(row_fixed32 + std::size_t(arow) * H);
                        const unsigned u4_cnt = H >> 2u;
                        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                        for (unsigned i = tid; i < u4_cnt; i += 256u)
                            z4[i] = zero4;
                    }
                    const unsigned row = static_cast<unsigned>(gh->active_to_row[arow]);
                    const unsigned rid = static_cast<unsigned>(gh->row_ids[row]);
                    if (gh->p2p_rid_reader[rid] == static_cast<std::int8_t>(my_peer))
                        continue; // Already populated into local SoA during Stage 1!
                    pfP0bConsumeRow(
                        own_slab, rid,
                        dst_hq8 + std::size_t(row) * H,
                        dst_hsc + std::size_t(row) * blocks,
                        dst_hsm + std::size_t(row) * blocks,
                        smem.u.p0b.q8_stage, H);
                }
            }
            else
            {
                const bool exact_q8_ok = (use_wire != 0u) && ((H & 31u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(src_hidden_base) & 15u) == 0u);

                #pragma unroll 1
                for (unsigned arow = bid; arow < active_rows; arow += gdim)
                {
                    const unsigned row = static_cast<unsigned>(gh->active_to_row[arow]);
                    const unsigned payload_row = shared_phys ? static_cast<unsigned>(gh->row_ids[row]) : row;
                    const float *src_row = src_hidden_base + std::size_t(payload_row) * H;
                    float *out_sc = dst_hsc + std::size_t(row) * blocks;
                    std::int32_t *out_sm = dst_hsm + std::size_t(row) * blocks;

                    if (exact_q8_ok)
                    {
                        pfP0bDirectRow(
                            src_row, dst_hq8 + std::size_t(row) * H, out_sc, out_sm, smem.u.p0b.q8_stage, H);
                    }
                    else
                    {
                        // Direct FP32 wire -> SoA Q8 across 8x 32-lane subwarps
                        const unsigned sub = tid >> 5u;
                        const unsigned l32 = tid & 31u;
                        for (unsigned b = sub; b < blocks; b += 8u)
                        {
                            const float v = moe_activation_packet_device::loadPeerPublished(src_row + b * 32u + l32);
                            float amax = device_q8_activation_contract::maximumAbsoluteValue(v, 0.0f);
                            amax = device_q8_activation_contract::maximumAbsoluteValue(amax, pfXorF32<16>(amax));
                            amax = device_q8_activation_contract::maximumAbsoluteValue(amax, pfXorF32<8>(amax));
                            amax = device_q8_activation_contract::maximumAbsoluteValue(amax, pfXorF32<4>(amax));
                            amax = device_q8_activation_contract::maximumAbsoluteValue(amax, pfXorF32<2>(amax));
                            amax = device_q8_activation_contract::maximumAbsoluteValue(amax, pfXorF32<1>(amax));
                            const float sc = device_q8_activation_contract::scale(amax);
                            const float inv_s = device_fp32_contract::reciprocalPositive(sc);
                            const std::int32_t q = device_q8_activation_contract::quantizePreparedInverse(v, inv_s);
                            std::int32_t sm = q;
                            sm += pfXorI32<16>(sm); sm += pfXorI32<8>(sm); sm += pfXorI32<4>(sm);
                            sm += pfXorI32<2>(sm);  sm += pfXorI32<1>(sm);
                            const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                            const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                            const std::uint32_t b1 = static_cast<std::uint32_t>(pfXorI32<1>(qi));
                            const std::uint32_t b2 = static_cast<std::uint32_t>(pfXorI32<2>(qi));
                            const std::uint32_t b3 = static_cast<std::uint32_t>(pfXorI32<3>(qi));
                            if ((l32 & 3u) == 0u)
                            {
                                *reinterpret_cast<std::uint32_t *>(dst_hq8 + std::size_t(row) * H + b * 32u + l32) =
                                    b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                            }
                            if (l32 == 0u)
                            {
                                out_sc[b] = sc;
                                out_sm[b] = sm;
                            }
                        }
                    }

                    // Zero ONLY this active row in L2-resident row_fixed32 (for FixedPoint32Adaptive16 atomicAdd)
                    if (use_wire != 0u)
                    {
                        auto *z4 = reinterpret_cast<uint4 *>(row_fixed32 + std::size_t(arow) * H);
                        const unsigned u4_cnt = H >> 2u;
                        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                        for (unsigned i = tid; i < u4_cnt; i += 256u)
                            z4[i] = zero4;
                    }
                }
            }
        }

        // Barrier 1: Hidden SoA Q8 + zeroed row_fixed32 visible to all CTAs
        FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<1>();

        // =====================================================================
        // Phase 1: Gate + Up + Fused SwiGLU -> SoA Q8
        // =====================================================================
        if constexpr (GateCB == kFastDynamicCodebook)
            runPrefillPhase1Compat(args, smem, iq_tables);
        else
            runPrefillPhase1Fast<static_cast<int>(GateCB), static_cast<int>(UpCB)>(args, smem, iq_tables);

        // Barrier 2: SwiGLU SoA Q8 visible to all CTAs
        FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<2>();

        // =====================================================================
        // Phase 2: Down Projection -> L2 row_fixed32 (MainPrefill) OR Direct Mapped FP32
        // =====================================================================
        if constexpr (DownCB == kFastDynamicCodebook)
            runPrefillPhase2Compat(args, smem, iq_tables);
        else
            runPrefillPhase2Fast<static_cast<int>(DownCB)>(args, smem, iq_tables);

        // Rare dynamic-RCU evicted non-local slots in FP32Canonical mode: zero canonical slots cleanly.
        if (smem.hdr.use_prefill_wire == 0u &&
            __builtin_expect(smem.hdr.local_live_count < smem.hdr.live_entries, 0))
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned H = static_cast<unsigned>(LLAMINAR_PFOLLOWER_FIELD(hidden_columns));
            const unsigned le = smem.hdr.live_entries;
            const auto *gh = LLAMINAR_PFOLLOWER_FIELD(scratch_header);
            auto *mapped_ret = args.return_packet.returned.canonical_route_contributions_fp32;
            const unsigned slot_cap = static_cast<unsigned>(args.return_packet.returned.route_slot_capacity);
            for (unsigned e = bid; e < le; e += gdim)
            {
                if (gh->entry_experts[e] < 0)
                {
                    const int oslot = gh->entry_orig_slots[e];
                    if (oslot >= 0 && static_cast<unsigned>(oslot) < slot_cap)
                    {
                        float *dst = mapped_ret + std::size_t(oslot) * H;
                        for (unsigned c = tid; c < H; c += 256u)
                            __builtin_nontemporal_store(0.0f, dst + c);
                    }
                }
            }
        }

        // Barrier 3: Drain all Down accumulations / direct FP32 stores
        FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<3>();

        // =====================================================================
        // Phase 2b (MainPrefill FixedPoint32Adaptive16): Coalesced Unit-Stride P2P Pre-Fold OR Direct Pack!
        // =====================================================================
        if ((smem.hdr.p2p_active_flags & kP2PActiveP2b) != 0u)
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned H = static_cast<unsigned>(LLAMINAR_PFOLLOWER_FIELD(hidden_columns));
            const unsigned active_rows = smem.hdr.active_row_count;
            const unsigned my_peer = args.p2p.my_peer_id;
            auto *gh = LLAMINAR_PFOLLOWER_FIELD(scratch_header);
            auto *row_fixed32 = LLAMINAR_PFOLLOWER_FIELD(scratch_row_fixed32);
            auto *mapped_out = args.return_packet.returned.canonical_route_contributions_fp32;
            auto *wide_flags = args.return_packet.returned.row_wide_flags;

            // Stage 1: Deterministic ballot compaction + coalesced unit-stride non-owner P2P push!
            const unsigned non_cnt = pfBuildDeterministicDenseList(
                active_rows, smem.u.p2b.dense_list, smem.u.p2b.wave_counts,
                [&](unsigned arow) __attribute__((always_inline)) {
                    const unsigned row = static_cast<unsigned>(gh->active_to_row[arow]);
                    const unsigned rid = static_cast<unsigned>(gh->row_ids[row]);
                    const int owner = static_cast<int>(gh->p2p_rid_owner[rid]);
                    return owner >= 0 && static_cast<unsigned>(owner) != my_peer;
                });
            #pragma unroll 1
            for (unsigned idx = bid; idx < non_cnt; idx += gdim)
            {
                const unsigned arow = static_cast<unsigned>(smem.u.p2b.dense_list[idx]);
                const unsigned row = static_cast<unsigned>(gh->active_to_row[arow]);
                const unsigned rid = static_cast<unsigned>(gh->row_ids[row]);
                const unsigned owner = static_cast<unsigned>(gh->p2p_rid_owner[rid]);
                pfP2bPushNonOwner(
                    args.p2p, owner, rid, row,
                    row_fixed32 + std::size_t(arow) * H,
                    gh->p2p_my_pushed_wide_mask, wide_flags,
                    smem.u.p2b.row_i32, H);
            }

            // Drain all CTAs' P2b pushes -> publish 64B wide mask + peer barrier -> release CTAs for owner fold!
            FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<4>();
            p2pBlock0PublishWideMaskAndSync(args.p2p, args.dispatch_packet.control, gh->p2p_my_pushed_wide_mask);
            FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<3>();

            // Stage 2: Deterministic ballot compaction + coalesced unit-stride owner fold & host NT write!
            const unsigned own_cnt = pfBuildDeterministicDenseList(
                active_rows, smem.u.p2b.dense_list, smem.u.p2b.wave_counts,
                [&](unsigned arow) __attribute__((always_inline)) {
                    const unsigned row = static_cast<unsigned>(gh->active_to_row[arow]);
                    const unsigned rid = static_cast<unsigned>(gh->row_ids[row]);
                    return gh->p2p_rid_owner[rid] == static_cast<std::int8_t>(my_peer);
                });
            #pragma unroll 1
            for (unsigned idx = bid; idx < own_cnt; idx += gdim)
            {
                const unsigned arow = static_cast<unsigned>(smem.u.p2b.dense_list[idx]);
                const unsigned row = static_cast<unsigned>(gh->active_to_row[arow]);
                const unsigned rid = static_cast<unsigned>(gh->row_ids[row]);
                const unsigned orig0 = static_cast<unsigned>(gh->active_orig0[arow]);
                const unsigned other_peers =
                    static_cast<unsigned>(gh->p2p_rid_peer_mask[rid]) & ~(1u << my_peer);
                pfP2bFoldAndWriteOwner(
                    args.p2p, other_peers, rid, row, orig0,
                    row_fixed32 + std::size_t(arow) * H,
                    mapped_out, wide_flags,
                    smem.u.p2b.row_i32, H);
            }

            if (wide_flags && active_rows < smem.hdr.live_rows)
            {
                const unsigned lr = smem.hdr.live_rows;
                for (unsigned r = bid * 256u + tid; r < lr; r += gdim * 256u)
                {
                    if (gh->row_to_active[r] < 0)
                        wide_flags[r] = 0;
                }
            }

            FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<4>();
        }
        else if (smem.hdr.use_prefill_wire != 0u && smem.hdr.live_entries > 0u)
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned H = static_cast<unsigned>(LLAMINAR_PFOLLOWER_FIELD(hidden_columns));
            const unsigned active_rows = smem.hdr.active_row_count;
            const auto *gh = LLAMINAR_PFOLLOWER_FIELD(scratch_header);
            const auto *row_fixed32 = LLAMINAR_PFOLLOWER_FIELD(scratch_row_fixed32);
            auto *mapped_out = args.return_packet.returned.canonical_route_contributions_fp32;
            auto *wide_flags = args.return_packet.returned.row_wide_flags;
            const unsigned i4_cnt = H >> 2u;
            const unsigned chunks = H >> 3u;
            const bool aligned_vec = ((H & 7u) == 0u) && (wide_flags != nullptr) &&
                ((reinterpret_cast<std::uintptr_t>(mapped_out) & 15u) == 0u);
            const bool cache_lds = aligned_vec && (H <= 4096u);

            #pragma unroll 1
            for (unsigned arow = bid; arow < active_rows; arow += gdim)
            {
                const unsigned row = static_cast<unsigned>(gh->active_to_row[arow]);
                const unsigned orig0 = static_cast<unsigned>(gh->active_orig0[arow]);
                const auto *src_i4 = reinterpret_cast<const int4 *>(asGlobal(row_fixed32 + std::size_t(arow) * H));
                float *dst_slot = mapped_out + std::size_t(orig0) * H;

                if (aligned_vec)
                {
                    int local_wide = 0;
                    for (unsigned i = tid; i < i4_cnt; i += 256u)
                    {
                        const int4 v = src_i4[i];
                        if (pfInt4Wide(v)) local_wide = 1;
                        if (cache_lds) reinterpret_cast<int4 *>(smem.u.p2b.row_i32)[i] = v;
                    }
                    const int any_wide = __syncthreads_or(local_wide);
                    if (tid == 0u)
                        wide_flags[row] = any_wide ? 1 : 0;

                    const auto *rd4 = cache_lds ? reinterpret_cast<const int4 *>(smem.u.p2b.row_i32) : src_i4;
                    if (!any_wide)
                    {
                        auto *dst_u4 = reinterpret_cast<UInt4Vec *>(dst_slot);
                        for (unsigned c_idx = tid; c_idx < chunks; c_idx += 256u)
                        {
                            __builtin_nontemporal_store(
                                p2pPack8Int16(rd4[c_idx * 2u], rd4[c_idx * 2u + 1u]), dst_u4 + c_idx);
                        }
                    }
                    else
                    {
                        auto *dst_i4 = reinterpret_cast<Int4Vec *>(dst_slot);
                        for (unsigned i = tid; i < i4_cnt; i += 256u)
                        {
                            const int4 v = rd4[i];
                            __builtin_nontemporal_store(Int4Vec{v.x, v.y, v.z, v.w}, dst_i4 + i);
                        }
                    }
                }
                else
                {
                    if (tid == 0u && wide_flags) wide_flags[row] = 1;
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst_slot);
                    const auto *src_i32 = row_fixed32 + std::size_t(arow) * H;
                    for (unsigned col = tid; col < H; col += 256u)
                        __builtin_nontemporal_store(src_i32[col], dst_i32 + col);
                }
                __syncthreads();
            }

            // Also zero wide_flags for any inactive row (entry_offsets[r] == entry_offsets[r+1]) if wide_flags != null
            if (wide_flags && active_rows < smem.hdr.live_rows)
            {
                const unsigned lr = smem.hdr.live_rows;
                for (unsigned r = bid * 256u + tid; r < lr; r += gdim * 256u)
                {
                    if (gh->row_to_active[r] < 0)
                        wide_flags[r] = 0;
                }
            }

            FastWeightedGridBarrier{LLAMINAR_PFOLLOWER_FIELD(barrier_state)}.sync<4>();
        }

        // Next-layer P0a double-buffered handshake strictly orders inbox reuse across stream-ordered launches.

        // =====================================================================
        // Phase 3 (Block 0, Thread 0): Release Return Packet + Record Service Telemetry
        // =====================================================================
        if (blockIdx.x == 0u && threadIdx.x == 0u)
        {
            groupedFollowerPackReturnMetadataGranted(args.return_packet);
            __threadfence_system();
            moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);

            auto *layer_tel = LLAMINAR_PFOLLOWER_FIELD(service_telemetry_layer);
            auto *sample = LLAMINAR_PFOLLOWER_FIELD(service_telemetry_sample);
            if (layer_tel && sample &&
                sample->magic == kDeviceMoEOverlayServiceTelemetryMagic &&
                sample->version == kDeviceMoEOverlayServiceTelemetryVersion &&
                sample->armed == 1u)
            {
                sample->armed = 0u;
                std::uint32_t phase = 0u;
                const auto *role_ptr = LLAMINAR_PFOLLOWER_FIELD(service_graph_role);
                if (role_ptr)
                {
                    const std::uint32_t hint = static_cast<std::uint32_t>(
                        moeOverlayServicePhaseHintForGraphRole(*role_ptr));
                    if (hint >= 1u && hint <= kDeviceMoEOverlayServicePhaseCount)
                        phase = hint - 1u;
                }
                const std::uint64_t activations = static_cast<std::uint64_t>(smem.hdr.local_live_count);
                sample->previous_local_activations[phase] += activations;
                const std::uint64_t end_tick = static_cast<std::uint64_t>(wall_clock64());
                const std::uint64_t elapsed_ns = (end_tick > sample->begin_tick)
                    ? followerTicksToNs(end_tick - sample->begin_tick,
                                        LLAMINAR_PFOLLOWER_FIELD(wall_clock_ns_per_tick_q32))
                    : 0u;
                if (activations > 0u && elapsed_ns > 0u)
                {
                    auto &cell = layer_tel[phase];
                    const bool d_ok = followerSaturatingAtomicAdd(&cell.total_nanoseconds, elapsed_ns);
                    const bool a_ok = followerSaturatingAtomicAdd(&cell.activation_count, activations);
                    const bool s_ok = followerSaturatingAtomicAdd(&cell.sample_count, 1u);
                    if (!d_ok || !a_ok || !s_ok)
                        atomicExch(&cell.overflowed, 1u);
                }
                else
                {
                    atomicAdd(reinterpret_cast<unsigned long long *>(&layer_tel[phase].dropped_samples), 1ull);
                }
            }
        }
    }

    /** @brief Specialized 256-thread (3 CTAs/CU = 12w/CU on gfx906) resident ROCm prefill follower megakernel. */
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t UpCB = GateCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(256, (GateCB != UpCB) ? 2 : 3)
#else
    __global__ __launch_bounds__(256, 2)
#endif
    void fastMappedFollowerMoEPrefillKernel(
        MappedFollowerMoEPrefillArgs args,
        NativeEmbeddingIQTables iq_tables)
    {
        __shared__ PrefillSharedLds smem;
        fastMappedFollowerMoEPrefillBody<GateCB, DownCB, UpCB>(args, iq_tables, smem);
    }

} // namespace llaminar2::rocm::mapped_follower_moe_prefill
