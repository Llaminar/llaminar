/**
 * @file Test__CUDAMappedFollowerMoEReplay.cpp
 * @brief Real-CUDA captured-graph replay proof for `CUDAMappedFollowerMoE`.
 *
 * Exercises the production CUDA mapped-overlay follower megakernel
 * (`prepareMappedFollowerMoE` / `launchMappedFollowerMoE`) inside retained
 * CUDA graphs (`cudaGraphExec_t`) on explicit `cudaStreamNonBlocking` streams
 * against real GPU-repacked NativeQuantised weights (`makeGpuPreparedGemm` +
 * `exportNativeQuantisedMatrixDesc`), real `MoERuntimeTable` RCU banks, real
 * mapped host-RAM activation/return channels (`cudaHostAllocMapped`), and the
 * real staged `CUDAMoEKernel` (`executeStaticRoutedPrefillTransaction`)
 * reference:
 *  1. `CodebookSweepM1VsM8VsM16VsM64AndStagedZeroUlpParity`:
 *     Sweeps representative codebooks across `Shard0`, `Shard1` (including
 *     UD-IQ1_S split Gate=IQ2_S / Up=IQ2_XXS + Down=Q2_0), and 19-codebook
 *     `ShardCompat` (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q2_0`/`IQ1_S`/`IQ1_M`/
 *     `IQ3_XXS`/`IQ4_XS`), proving strict 0-ULP (`std::memcmp == 0`) equality
 *     between `M=8`, `M=16`, `M=64`, `M=1` serial, and the staged `CUDAMoEKernel`
 *     reference, plus exact return metadata, histogram, and `%globaltimer`
 *     service telemetry.
 *  2. `LiveRowsZeroAntiDeadlockAndMultiLayerCapturedGraph`:
 *     Captures a 4-layer follower graph (`stage_ordinal = 0..3`) and proves
 *     exactly `1` Stage-0 grant + `4` megakernel nodes (`1` kernel node/layer),
 *     deadlock-free `live_rows == 0` empty-layer fast return, all-empty request
 *     replay, and byte-identical reset replay.
 *  3. `DynamicRCUBankFlipWithoutRecapture`:
 *     Performs a live `MoERuntimeTable::prepareInactiveBank` + `flipActiveBank`
 *     between replays of ONE captured `cudaGraphExec_t` without recapturing,
 *     proving Bank 0 -> Bank 1 descriptor/mask switching at 0-ULP parity.
 *  4. `MainPrefillFixedPoint32Adaptive16AndExactQ8WireParity`:
 *     Proves `M=64` `MainPrefill` ExactQ8 dispatch wire + adaptive int16/int32
 *     (`row_wide_flags`) fixed-point return pre-folding with 0-LSB error across
 *     both in-range int16 rows and outlier int32 rows.
 */

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/moe/DeviceMoEOverlayServiceTelemetry.h"
#include "execution/moe/MoEOverlayActivationEpochABI.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoERuntimeTable.h"
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/IMoEKernel.h"
#include "kernels/KernelFactory.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/cuda/moe/CUDAMappedFollowerMoE.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/TensorClasses.h"

#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace mf = llaminar2::cuda::mapped_follower_moe;

    void requireCUDA(cudaError_t err, const char *ctx)
    {
        if (err != cudaSuccess)
            throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(err));
    }

    int selectVisibleCUDA0()
    {
        int count = 0;
        requireCUDA(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count <= 0)
            throw std::runtime_error("No visible CUDA device available");
        initializeCUDAHardwareMetadata();
        requireCUDA(cudaSetDevice(0), "cudaSetDevice(0)");
        return 0;
    }

    struct ScopedCUDAStream
    {
        cudaStream_t stream = nullptr;
        ScopedCUDAStream()
        {
            requireCUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        }
        ~ScopedCUDAStream()
        {
            if (stream)
            {
                (void)cudaStreamSynchronize(stream);
                (void)cudaStreamDestroy(stream);
            }
        }
        ScopedCUDAStream(const ScopedCUDAStream &) = delete;
        ScopedCUDAStream &operator=(const ScopedCUDAStream &) = delete;
    };

    struct ScopedCUDAGraphExec
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~ScopedCUDAGraphExec()
        {
            if (exec) (void)cudaGraphExecDestroy(exec);
            if (graph) (void)cudaGraphDestroy(graph);
        }
        ScopedCUDAGraphExec() = default;
        ScopedCUDAGraphExec(const ScopedCUDAGraphExec &) = delete;
        ScopedCUDAGraphExec &operator=(const ScopedCUDAGraphExec &) = delete;
    };

    template <typename T>
    struct MappedHostBuffer
    {
        T *host = nullptr;
        T *dev = nullptr;
        std::size_t count = 0u;

        MappedHostBuffer() = default;
        explicit MappedHostBuffer(std::size_t n) : count(n)
        {
            if (n > 0u)
            {
                requireCUDA(
                    cudaHostAlloc(reinterpret_cast<void **>(&host), n * sizeof(T), cudaHostAllocMapped),
                    "cudaHostAllocMapped");
                requireCUDA(
                    cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0u),
                    "cudaHostGetDevicePointer");
                std::memset(host, 0, n * sizeof(T));
            }
        }
        ~MappedHostBuffer()
        {
            if (host)
                (void)cudaFreeHost(host);
        }
        MappedHostBuffer(const MappedHostBuffer &) = delete;
        MappedHostBuffer &operator=(const MappedHostBuffer &) = delete;
    };

    template <typename T>
    struct DeviceBuffer
    {
        T *ptr = nullptr;
        std::size_t count = 0u;

        DeviceBuffer() = default;
        explicit DeviceBuffer(std::size_t n) : count(n)
        {
            if (n > 0u)
                requireCUDA(cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)), "cudaMalloc");
        }
        ~DeviceBuffer()
        {
            if (ptr)
                (void)cudaFree(ptr);
        }
        DeviceBuffer(const DeviceBuffer &) = delete;
        DeviceBuffer &operator=(const DeviceBuffer &) = delete;

        void zero(cudaStream_t stream) const
        {
            if (ptr && count > 0u)
                requireCUDA(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream), "cudaMemsetAsync");
        }
    };

    struct PreparedExpertMat
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};
    };

    PreparedExpertMat prepareExpertMat(
        const char *fmt_label,
        int n,
        int k,
        uint32_t seed,
        DeviceId device,
        const std::string &name)
    {
        const auto &fmt = quantizedMoEVerifierFormat(fmt_label);
        PreparedExpertMat out;
        out.host_tensor = fmt.create({static_cast<size_t>(n), static_cast<size_t>(k)}, seed);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{seed},
            GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for " + std::string(fmt_label));
        return out;
    }

    struct PreparedExpertBank
    {
        std::vector<PreparedExpertMat> gate;
        std::vector<PreparedExpertMat> up;
        std::vector<PreparedExpertMat> down;
        std::uint32_t gate_mask = 0u;
        std::uint32_t down_mask = 0u;
    };

    PreparedExpertBank buildExpertBank(
        int num_experts,
        int H,
        int F,
        const std::vector<const char *> &gate_fmts,
        const std::vector<const char *> &up_fmts,
        const std::vector<const char *> &down_fmts,
        uint32_t seed_base,
        DeviceId device,
        const std::string &tag)
    {
        PreparedExpertBank bank;
        bank.gate.reserve(static_cast<size_t>(num_experts));
        bank.up.reserve(static_cast<size_t>(num_experts));
        bank.down.reserve(static_cast<size_t>(num_experts));
        for (int e = 0; e < num_experts; ++e)
        {
            const char *gf = gate_fmts[static_cast<size_t>(e) % gate_fmts.size()];
            const char *uf = up_fmts[static_cast<size_t>(e) % up_fmts.size()];
            const char *df = down_fmts[static_cast<size_t>(e) % down_fmts.size()];
            bank.gate.push_back(prepareExpertMat(
                gf, F, H, seed_base + static_cast<uint32_t>(e * 3 + 0), device,
                tag + ".g." + std::to_string(e)));
            bank.up.push_back(prepareExpertMat(
                uf, F, H, seed_base + static_cast<uint32_t>(e * 3 + 1), device,
                tag + ".u." + std::to_string(e)));
            bank.down.push_back(prepareExpertMat(
                df, H, F, seed_base + static_cast<uint32_t>(e * 3 + 2), device,
                tag + ".d." + std::to_string(e)));
            bank.gate_mask |= (std::uint32_t{1u} << bank.gate.back().desc.codebook_id) |
                              (std::uint32_t{1u} << bank.up.back().desc.codebook_id);
            bank.down_mask |= (std::uint32_t{1u} << bank.down.back().desc.codebook_id);
        }
        return bank;
    }

    MoEPlacementUpdate makePlacementUpdate(
        const PreparedExpertBank &bank,
        const std::vector<std::uint8_t> &local_mask,
        std::uint32_t epoch)
    {
        const int num_experts = static_cast<int>(bank.gate.size());
        MoEPlacementUpdate update;
        update.epoch = epoch;
        update.expert_count = static_cast<std::uint32_t>(num_experts);
        update.participant_id = 0u;
        update.participant_count = 1u;
        update.experts.resize(static_cast<size_t>(num_experts));
        update.local_compute_mask = local_mask;
        update.replica_role.assign(static_cast<size_t>(num_experts),
                                   static_cast<std::uint8_t>(DeviceMoEReplicaRole::None));
        update.resident_participant_mask.assign(static_cast<size_t>(num_experts), 0u);
        update.overlay_route_participant.assign(static_cast<size_t>(num_experts), 0);
        for (int e = 0; e < num_experts; ++e)
        {
            auto &desc = update.experts[static_cast<size_t>(e)];
            desc.logical_expert_id = e;
            desc.owner_participant = local_mask[static_cast<size_t>(e)] ? 0 : -1;
            desc.local_slot = e;
            desc.weight_format = DeviceMoEWeightFormat::NativeQuantised;
            desc.projection_set = DeviceMoEProjectionSet::CompleteExpert;
            if (local_mask[static_cast<size_t>(e)])
            {
                desc.gate = bank.gate[static_cast<size_t>(e)].desc;
                desc.up = bank.up[static_cast<size_t>(e)].desc;
                desc.down = bank.down[static_cast<size_t>(e)].desc;
                update.replica_role[static_cast<size_t>(e)] =
                    static_cast<std::uint8_t>(DeviceMoEReplicaRole::Primary);
                update.resident_participant_mask[static_cast<size_t>(e)] = 1u;
            }
        }
        return update;
    }

    struct MappedFollowerChannelFixture
    {
        int max_rows = 0;
        int H = 0;
        int F = 0;
        int top_k = 0;
        std::uint32_t stage_count = 1u;
        MoEOverlayActivationPrefillWirePolicy wire_policy =
            MoEOverlayActivationPrefillWirePolicy::FP32Canonical;

        MappedHostBuffer<MoEOverlayActivationEpochControl> control;
        MappedHostBuffer<float> dispatch_hidden;
        MappedHostBuffer<std::int32_t> row_ids;
        MappedHostBuffer<std::int32_t> entry_offsets;
        MappedHostBuffer<std::int32_t> expert_ids;
        MappedHostBuffer<float> route_weights;
        MappedHostBuffer<std::int32_t> original_route_slots;
        MappedHostBuffer<std::int32_t> compact_route_slots;
        MappedHostBuffer<float> return_canonical;
        MappedHostBuffer<std::int32_t> return_row_wide_flags;

        DeviceBuffer<MoEOverlayActivationDeviceEpochGrant> grant;
        DeviceBuffer<std::int32_t> active_row_count;
        DeviceBuffer<float> dummy_hidden;
        DeviceBuffer<float> dummy_r_idx;
        DeviceBuffer<float> dummy_r_wts;
        DeviceBuffer<float> local_canonical;
        DeviceBuffer<std::uint8_t> scratch;
        DeviceBuffer<DeviceMoEOverlayServiceTelemetryCell> tel_cells;
        DeviceBuffer<DeviceMoEOverlayServiceTelemetrySample> tel_sample;
        DeviceBuffer<DeviceMoEOverlayEpochTicket> placement_ticket;
        DeviceBuffer<DeviceMoEOverlayEpochStatus> placement_status;
        DeviceBuffer<std::uint32_t> placement_bank_epochs;
        DeviceBuffer<std::int32_t> placement_routes;

        mf::MappedFollowerScratchLayout scratch_layout{};

        MappedFollowerChannelFixture(
            int max_rows_in,
            int H_in,
            int F_in,
            int top_k_in,
            int num_experts,
            std::uint32_t stage_count_in,
            MoEOverlayActivationPrefillWirePolicy wire_policy_in,
            cudaStream_t stream)
            : max_rows(max_rows_in),
              H(H_in),
              F(F_in),
              top_k(top_k_in),
              stage_count(stage_count_in),
              wire_policy(wire_policy_in),
              control(1u),
              dispatch_hidden(static_cast<size_t>(max_rows_in) * static_cast<size_t>(H_in)),
              row_ids(static_cast<size_t>(max_rows_in)),
              entry_offsets(static_cast<size_t>(max_rows_in) + 1u),
              expert_ids(static_cast<size_t>(max_rows_in) * static_cast<size_t>(top_k_in)),
              route_weights(static_cast<size_t>(max_rows_in) * static_cast<size_t>(top_k_in)),
              original_route_slots(static_cast<size_t>(max_rows_in) * static_cast<size_t>(top_k_in)),
              compact_route_slots(static_cast<size_t>(max_rows_in) * static_cast<size_t>(top_k_in)),
              return_canonical(static_cast<size_t>(max_rows_in) * static_cast<size_t>(top_k_in) * static_cast<size_t>(H_in)),
              return_row_wide_flags(static_cast<size_t>(max_rows_in)),
              grant(1u),
              active_row_count(1u),
              dummy_hidden(static_cast<size_t>(max_rows_in) * static_cast<size_t>(H_in)),
              dummy_r_idx(static_cast<size_t>(max_rows_in) * static_cast<size_t>(top_k_in)),
              dummy_r_wts(static_cast<size_t>(max_rows_in) * static_cast<size_t>(top_k_in)),
              local_canonical(static_cast<size_t>(max_rows_in) * static_cast<size_t>(top_k_in) * static_cast<size_t>(H_in)),
              scratch(mf::MappedFollowerScratchLayout::totalBytes(max_rows_in, H_in, top_k_in, F_in)),
              tel_cells(kDeviceMoEOverlayServicePhaseCount),
              tel_sample(1u),
              placement_ticket(1u),
              placement_status(1u),
              placement_bank_epochs(2u),
              placement_routes(static_cast<size_t>(num_experts)),
              scratch_layout(mf::MappedFollowerScratchLayout::compute(max_rows_in, H_in, top_k_in, F_in))
        {
            grant.zero(stream);
            active_row_count.zero(stream);
            scratch.zero(stream);
            tel_cells.zero(stream);
            tel_sample.zero(stream);
            placement_status.zero(stream);
            placement_routes.zero(stream);

            // Initialize immutable channel metadata.
            auto &ch = control.host->channel;
            ch.magic = kMoEOverlayActivationMagic;
            ch.abi_version = kMoEOverlayActivationABIVersion;
            ch.channel_nonce = 0xCAFEBABE12345678ull;
            ch.workspace_generation = 42u;
            ch.stage_manifest_digest = 0xA5A5A5A55A5A5A5Aull;
            ch.source_world_rank = 0;
            ch.target_world_rank = 0;
            ch.source_participant_id = 0;
            ch.target_participant_id = 1;
            ch.source_tier_priority = 0;
            ch.target_tier_priority = 1;
            ch.source_domain_ordinal = 0u;
            ch.target_domain_ordinal = 1u;
            ch.lane_ordinal = 0u;
            ch.buffer_count = kMoEOverlayActivationBufferCount;
            ch.stage_count = stage_count;
            ch.graph_role_mask = 0xFFFFFFFFu;
            ch.return_role = static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary);
            ch.cohort_target = 0u;
            ch.prefill_wire_policy = static_cast<std::uint32_t>(wire_policy);

            setPlacementEpoch(1u, 0u, 1u, stream);
            requireCUDA(cudaStreamSynchronize(stream), "fixture init sync");
        }

        void setPlacementEpoch(std::uint64_t epoch, std::uint32_t bank_idx, std::uint64_t gen, cudaStream_t stream)
        {
            DeviceMoEOverlayEpochTicket t{};
            t.epoch = epoch;
            t.selector = (gen << 1u) | (bank_idx & 1u);
            requireCUDA(cudaMemcpyAsync(placement_ticket.ptr, &t, sizeof(t), cudaMemcpyHostToDevice, stream), "upload ticket");
            std::array<std::uint32_t, 2> epochs{static_cast<std::uint32_t>(epoch), static_cast<std::uint32_t>(epoch)};
            requireCUDA(cudaMemcpyAsync(placement_bank_epochs.ptr, epochs.data(), sizeof(epochs), cudaMemcpyHostToDevice, stream), "upload bank epochs");
        }

        MoEOverlayRoutePlacementDeviceBinding placementBinding(int num_experts) const noexcept
        {
            MoEOverlayRoutePlacementDeviceBinding b{};
            b.ticket = placement_ticket.ptr;
            b.status = placement_status.ptr;
            b.expert_count = static_cast<std::uint32_t>(num_experts);
            for (int i = 0; i < 2; ++i)
            {
                b.banks[i].route_participants = placement_routes.ptr;
                b.banks[i].epoch = placement_bank_epochs.ptr + i;
            }
            return b;
        }

        void armEpoch(
            std::uint64_t epoch_generation,
            std::uint64_t placement_epoch,
            int physical_rows,
            MoEOverlayInferenceGraphRole role)
        {
            auto &ctrl = *control.host;
            for (std::uint32_t b = 0u; b < kMoEOverlayActivationBufferCount; ++b)
            {
                ctrl.buffers[b].dispatch_signal.value = 0u;
                ctrl.buffers[b].return_signal.value = 0u;
                ctrl.buffers[b].dispatch_descriptor = {};
                ctrl.buffers[b].return_descriptor = {};
            }
            auto &id = ctrl.identity;
            id = {};
            id.epoch_generation = epoch_generation;
            id.placement_epoch_floor = placement_epoch;
            id.stage_count = stage_count;
            id.lane_ordinal = ctrl.channel.lane_ordinal;
            id.return_role = ctrl.channel.return_role;
            id.cohort_target = ctrl.channel.cohort_target;
            id.channel_nonce = ctrl.channel.channel_nonce;
            id.workspace_generation = ctrl.channel.workspace_generation;
            id.stage_manifest_digest = ctrl.channel.stage_manifest_digest;
            id.source_world_rank = ctrl.channel.source_world_rank;
            id.target_world_rank = ctrl.channel.target_world_rank;
            id.source_participant_id = ctrl.channel.source_participant_id;
            id.target_participant_id = ctrl.channel.target_participant_id;
            id.source_tier_priority = ctrl.channel.source_tier_priority;
            id.target_tier_priority = ctrl.channel.target_tier_priority;
            id.source_domain_ordinal = ctrl.channel.source_domain_ordinal;
            id.target_domain_ordinal = ctrl.channel.target_domain_ordinal;
            id.graph_role = static_cast<std::uint32_t>(role);
            id.request_count = 1u;
            id.physical_rows_per_request = static_cast<std::uint32_t>(physical_rows);
            id.digest = moeOverlayActivationIdentityDigest(id);

            ctrl.admission.digest = id.digest;
            ctrl.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed);
            ctrl.admission.ready_signal = kMoEOverlayActivationAdmissionTimeline;

            ctrl.follower_status = {};
            ctrl.follower_status.digest = id.digest;
            ctrl.follower_status.generation = id.epoch_generation;
            ctrl.follower_status.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Armed);
        }

        void publishDispatchStage(
            std::uint32_t stage_ordinal,
            int model_layer_index,
            std::uint64_t placement_epoch,
            std::uint32_t live_rows,
            std::uint32_t live_entries)
        {
            const std::uint32_t bank = moeOverlayActivationBufferIndex(stage_ordinal);
            const std::uint64_t tl = moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(stage_ordinal));
            auto &buf = control.host->buffers[bank];
            buf.dispatch_descriptor = MoEOverlayActivationPayloadDescriptor{
                .digest = control.host->identity.digest,
                .timeline = tl,
                .placement_epoch = placement_epoch,
                .live_rows = live_rows,
                .live_entries = live_entries,
                .payload_bytes = moeOverlayDispatchPayloadBytes(
                    live_rows, live_entries, static_cast<std::uint32_t>(H)),
                .stage_ordinal = stage_ordinal,
                .model_layer_index = model_layer_index,
            };
            buf.dispatch_signal.value = tl;
        }

        mf::MappedFollowerMoEArgs buildArgs(
            DeviceMoELayerRuntime *runtime_layer,
            int num_experts,
            int physical_rows,
            std::uint32_t stage_ordinal,
            int model_layer_index,
            MoEOverlayActivationHiddenPayloadLayout layout,
            std::uint32_t gate_mask,
            std::uint32_t down_mask,
            bool has_admission_acquire)
        {
            const std::uint32_t bank = moeOverlayActivationBufferIndex(stage_ordinal);
            const std::uint64_t tl = moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(stage_ordinal));

            MoEOverlayMappedDispatchDeviceView dview{};
            dview.hidden_rows_fp32 = dispatch_hidden.dev;
            dview.row_ids = row_ids.dev;
            dview.entry_offsets = entry_offsets.dev;
            dview.expert_ids = expert_ids.dev;
            dview.route_weights = route_weights.dev;
            dview.original_route_slots = original_route_slots.dev;
            dview.compact_route_slots = compact_route_slots.dev;
            dview.row_capacity = static_cast<std::size_t>(max_rows);
            dview.entry_capacity = static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(top_k);
            dview.d_model = H;
            dview.top_k = top_k;

            MoEOverlayMappedReturnDeviceView rview{};
            rview.canonical_route_contributions_fp32 = return_canonical.dev;
            rview.row_wide_flags = return_row_wide_flags.dev;
            rview.route_slot_capacity = static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(top_k);
            rview.d_model = H;

            mf::MappedFollowerMoEArgs args{};
            mf::bindScratchPointers(args, scratch.ptr, scratch_layout);
            args.dispatch = MoEOverlayActivationDispatchConsumeLaunch{
                .packet = dview,
                .placement = placementBinding(num_experts),
                .hidden_payload_layout = layout,
                .control = control.dev,
                .grant = grant.ptr,
                .hidden_rows_fp32 = dummy_hidden.ptr,
                .routing_indices_fp32 = dummy_r_idx.ptr,
                .routing_weights_fp32 = dummy_r_wts.ptr,
                .active_row_count_device = active_row_count.ptr,
                .physical_rows = physical_rows,
                .stage_ordinal = stage_ordinal,
                .model_layer_index = model_layer_index,
                .prefill_wire_policy = wire_policy,
            };
            args.returned = MoEOverlayActivationReturnPackLaunch{
                .local_canonical_route_contributions_fp32 = local_canonical.ptr,
                .dispatch = dview,
                .returned = rview,
                .control = control.dev,
                .grant = grant.ptr,
                .original_invocations = {},
                .retained_stage_count = stage_count,
                .physical_rows = physical_rows,
                .stage_ordinal = stage_ordinal,
                .model_layer_index = model_layer_index,
                .prefill_wire_policy = wire_policy,
            };
            args.admission_acquire = {
                .signal = &control.dev->admission.ready_signal,
                .value = kMoEOverlayActivationAdmissionTimeline,
            };
            args.dispatch_acquire = {
                .signal = &control.dev->buffers[bank].dispatch_signal.value,
                .value = tl,
            };
            args.return_publication = {
                .signal = &control.dev->buffers[bank].return_signal.value,
                .value = tl,
            };
            args.runtime = runtime_layer;
            args.service_telemetry_layer = tel_cells.ptr;
            args.service_telemetry_sample = tel_sample.ptr;
            args.service_graph_role = &grant.ptr->graph_role;
            args.hidden_columns = H;
            args.routed_columns = F;
            args.experts = num_experts;
            args.top_k = top_k;
            args.physical_rows = physical_rows;
            args.gate_execution_mask = gate_mask;
            args.down_execution_mask = down_mask;
            args.has_admission_acquire = has_admission_acquire ? 1u : 0u;
            args.observe_histogram = 1u;
            return args;
        }
    };

    double l2Norm(const float *p, std::size_t n)
    {
        double s = 0.0;
        for (std::size_t i = 0u; i < n; ++i)
            s += static_cast<double>(p[i]) * static_cast<double>(p[i]);
        return std::sqrt(s);
    }

    std::vector<float> makeDeterministicHidden(int rows, int H, uint32_t seed_salt)
    {
        std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(H));
        for (int r = 0; r < rows; ++r)
        {
            for (int c = 0; c < H; ++c)
            {
                const uint32_t h = static_cast<uint32_t>((r * 313 + c * 17 + seed_salt) * 2654435761u);
                out[static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(c)] =
                    (static_cast<int>(h & 0xFFu) - 128) * 0.01171875f;
            }
        }
        return out;
    }

    void populateDispatchRoutes(
        MappedFollowerChannelFixture &fx,
        const std::vector<float> &hidden,
        int live_rows,
        int num_experts,
        MoEOverlayActivationHiddenPayloadLayout layout,
        std::vector<int> &out_experts,
        std::vector<float> &out_weights,
        std::vector<int> &out_orig_slots)
    {
        const int H = fx.H;
        const int top_k = fx.top_k;
        if (layout == MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows)
        {
            std::memcpy(fx.dispatch_hidden.host, hidden.data(), hidden.size() * sizeof(float));
        }
        else
        {
            std::memcpy(
                fx.dispatch_hidden.host,
                hidden.data(),
                static_cast<size_t>(live_rows) * static_cast<size_t>(H) * sizeof(float));
        }
        out_experts.clear();
        out_weights.clear();
        out_orig_slots.clear();
        fx.entry_offsets.host[0] = 0;
        int entry = 0;
        for (int r = 0; r < live_rows; ++r)
        {
            fx.row_ids.host[r] = r;
            float wsum = 0.0f;
            std::array<float, 16> rw{};
            for (int k = 0; k < top_k; ++k)
            {
                rw[static_cast<size_t>(k)] = 0.15f + 0.03125f * static_cast<float>((r * 5 + k * 3) % 7);
                wsum += rw[static_cast<size_t>(k)];
            }
            for (int k = 0; k < top_k; ++k)
            {
                const int eid = (r * 3 + k * 2) % num_experts;
                const float w = rw[static_cast<size_t>(k)] / wsum;
                const int orig_slot = r * top_k + k;
                const int comp_slot = r * top_k + k;
                fx.expert_ids.host[entry] = eid;
                fx.route_weights.host[entry] = w;
                fx.original_route_slots.host[entry] = orig_slot;
                fx.compact_route_slots.host[entry] = comp_slot;
                out_experts.push_back(eid);
                out_weights.push_back(w);
                out_orig_slots.push_back(orig_slot);
                ++entry;
            }
            fx.entry_offsets.host[r + 1] = entry;
        }
    }

    /** @brief Run the real staged production `CUDAMoEKernel` canonical-route reference. */
    std::vector<float> runStagedCUDAMoEReference(
        DeviceId device,
        cudaStream_t stream,
        const PreparedExpertBank &bank,
        const std::vector<std::uint8_t> &local_mask,
        const std::vector<float> &hidden_host,
        const std::vector<int> &experts_host,
        const std::vector<float> &weights_host,
        int rows,
        int H,
        int F,
        int num_experts,
        int top_k)
    {
        auto moe_kernel = ::llaminar::v2::kernels::KernelFactory::createMoEKernel(device);
        if (!moe_kernel)
            throw std::runtime_error("KernelFactory::createMoEKernel failed");
        moe_kernel->setGPUStream(stream);
        auto *workspace_consumer = dynamic_cast<IWorkspaceConsumer *>(moe_kernel.get());
        if (!workspace_consumer)
            throw std::runtime_error("CUDAMoEKernel is not an IWorkspaceConsumer");
        auto ws_reqs = MoEWorkspaceBuffers::cudaMoE(
            /*max_seq_len=*/std::max(rows, 16),
            /*d_model=*/H,
            /*intermediate=*/F,
            /*num_experts=*/num_experts,
            /*top_k=*/top_k);
        auto workspace = std::make_unique<DeviceWorkspaceManager>(
            device,
            ws_reqs.total_bytes_with_alignment() + 4 * 1024 * 1024);
        if (!workspace->allocate(ws_reqs))
            throw std::runtime_error("DeviceWorkspaceManager::allocate failed");
        workspace_consumer->bindWorkspace(workspace.get());
        struct ScopedWorkspaceUnbind
        {
            IWorkspaceConsumer *consumer = nullptr;
            ~ScopedWorkspaceUnbind()
            {
                if (consumer)
                    consumer->unbindWorkspace();
            }
        } unbind_guard{workspace_consumer};

        std::vector<DeviceNativeQuantisedMatrixDesc> g_descs(static_cast<size_t>(num_experts));
        std::vector<DeviceNativeQuantisedMatrixDesc> u_descs(static_cast<size_t>(num_experts));
        std::vector<DeviceNativeQuantisedMatrixDesc> d_descs(static_cast<size_t>(num_experts));
        for (int e = 0; e < num_experts; ++e)
        {
            if (!local_mask[static_cast<size_t>(e)])
                continue;
            g_descs[static_cast<size_t>(e)] = bank.gate[static_cast<size_t>(e)].desc;
            u_descs[static_cast<size_t>(e)] = bank.up[static_cast<size_t>(e)].desc;
            d_descs[static_cast<size_t>(e)] = bank.down[static_cast<size_t>(e)].desc;
        }
        const int gu_tbl = moe_kernel->uploadGroupedExpertGateUpDescriptorTables(
            g_descs.data(), u_descs.data(), num_experts, H, F);
        const int dn_tbl = moe_kernel->uploadGroupedExpertDownDescriptorTable(
            d_descs.data(), num_experts, H, F);
        if (gu_tbl < 0 || dn_tbl < 0)
            throw std::runtime_error("uploadGroupedExpertDescriptorTables failed");

        auto t_hidden = TestTensorFactory::createFP32({static_cast<size_t>(rows), static_cast<size_t>(H)});
        std::memcpy(t_hidden->mutable_data(), hidden_host.data(), hidden_host.size() * sizeof(float));
        if (!t_hidden->ensureOnDevice(device, stream))
            throw std::runtime_error("hidden ensureOnDevice failed");

        auto t_ridx = TestTensorFactory::createFP32({static_cast<size_t>(rows), static_cast<size_t>(top_k)});
        auto t_rwts = TestTensorFactory::createFP32({static_cast<size_t>(rows), static_cast<size_t>(top_k)});
        for (size_t i = 0; i < experts_host.size(); ++i)
        {
            const int eid = experts_host[i];
            t_ridx->mutable_data()[i] = local_mask[static_cast<size_t>(eid)] ? static_cast<float>(eid) : -1.0f;
            t_rwts->mutable_data()[i] = local_mask[static_cast<size_t>(eid)] ? weights_host[i] : 0.0f;
        }
        if (!t_ridx->ensureOnDevice(device, stream) || !t_rwts->ensureOnDevice(device, stream))
            throw std::runtime_error("routing ensureOnDevice failed");

        auto t_out = TestTensorFactory::createFP32({static_cast<size_t>(rows), static_cast<size_t>(H)});
        auto t_canon = TestTensorFactory::createFP32(
            {static_cast<size_t>(rows), static_cast<size_t>(top_k), static_cast<size_t>(H)});
        if (!t_out->ensureOnDevice(device, stream) || !t_canon->ensureOnDevice(device, stream))
            throw std::runtime_error("output/canon ensureOnDevice failed");
        requireCUDA(cudaMemsetAsync(t_canon->gpu_data_ptr(), 0, t_canon->size_bytes(), stream), "zero canon");

        const MoEKernelLaunchContext lctx{.stream = stream, .workspace = workspace.get()};
        if (!moe_kernel->executeStaticRoutedPrefillTransaction(
                lctx, t_ridx.get(), t_rwts.get(), t_hidden.get(), t_out.get(),
                gu_tbl, dn_tbl, rows, H, F, num_experts, top_k, t_canon.get()))
        {
            throw std::runtime_error("staged executeStaticRoutedPrefillTransaction failed");
        }
        requireCUDA(cudaStreamSynchronize(stream), "staged ref sync");
        if (!t_canon->ensureOnHost(stream))
            throw std::runtime_error("canon ensureOnHost failed");
        return std::vector<float>(t_canon->data(), t_canon->data() + t_canon->numel());
    }

    /** @brief Capture ONE follower layer into a CUDA graph and return its kernel node count. */
    std::size_t captureSingleFollowerLayer(
        const mf::PreparedMappedFollowerMoE &prog,
        const mf::MappedFollowerMoEArgs &args,
        cudaStream_t stream,
        std::uint64_t gen,
        ScopedCUDAGraphExec &out_graph)
    {
        requireCUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
        mf::launchMappedFollowerMoE(prog, args, stream, gen);
        requireCUDA(cudaStreamEndCapture(stream, &out_graph.graph), "EndCapture");
        std::size_t num_nodes = 0u;
        requireCUDA(cudaGraphGetNodes(out_graph.graph, nullptr, &num_nodes), "cudaGraphGetNodes");
        requireCUDA(cudaGraphInstantiate(&out_graph.exec, out_graph.graph, 0u), "cudaGraphInstantiate");
        return num_nodes;
    }

    /** @brief Pack one FP32 hidden row into exact Q8 wire `[qs (H B), scales (H/32 F32)]`. */
    void packRowHostExactQ8Wire(const float *src, float *dst, int H)
    {
        auto *dst_qs = reinterpret_cast<std::int8_t *>(dst);
        auto *dst_sc = reinterpret_cast<float *>(reinterpret_cast<std::uint8_t *>(dst) + static_cast<size_t>(H));
        const int blocks = H / 32;
        for (int b = 0; b < blocks; ++b)
        {
            float amax = 0.0f;
            for (int l = 0; l < 32; ++l)
                amax = device_q8_activation_contract::maximumAbsoluteValue(amax, src[b * 32 + l]);
            const float s = device_q8_activation_contract::scale(amax);
            dst_sc[b] = s;
            for (int l = 0; l < 32; ++l)
                dst_qs[b * 32 + l] = static_cast<std::int8_t>(
                    device_q8_activation_contract::quantize(src[b * 32 + l], s));
        }
    }

    std::int32_t hostQuantizePrefillFixed32(float v) noexcept
    {
        const float clamped = std::fmax(-16000.0f, std::fmin(16000.0f, v));
        return static_cast<std::int32_t>(std::nearbyintf(clamped * 4096.0f));
    }

} // namespace

TEST(Test__CUDAMappedFollowerMoEReplay, CodebookSweepM1VsM8VsM16VsM64AndStagedZeroUlpParity)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    // QFN production H = 2560 (80 K32 blocks = 5 blocks/partition across 16 partitions),
    // F = 256 (satisfies 256-superblock standalone source alignment for ALL 19 codebooks!).
    constexpr int kH = 2560;
    constexpr int kF = 256;
    constexpr int kE = 8;
    constexpr int kTopK = 4;
    const std::vector<std::uint8_t> kLocalMask = {1, 0, 1, 1, 0, 1, 1, 0};

    struct CodebookCase
    {
        const char *label;
        std::vector<const char *> gate_fmts;
        std::vector<const char *> up_fmts;
        std::vector<const char *> down_fmts;
        bool expect_compat;
        bool check_m64;
        bool check_staged;
        bool cross_check_compat;
    };

    const std::vector<CodebookCase> cases = {
        {"Shard0_Q4K_Q5K",                {"Q4_K"},    {"Q4_K"},    {"Q5_K"},  false, true,  true,  false},
        {"Shard0_Q5K_Q8_0",               {"Q5_K"},    {"Q5_K"},    {"Q8_0"},  false, false, false, false},
        {"Shard0_Q6K_Q8_0",               {"Q6_K"},    {"Q6_K"},    {"Q8_0"},  false, true,  true,  false},
        {"Shard0_Q8_0_Q8_0",              {"Q8_0"},    {"Q8_0"},    {"Q8_0"},  false, false, false, false},
        {"Shard0_Q2_0_Q2_0",              {"Q2_0"},    {"Q2_0"},    {"Q2_0"},  false, true,  true,  false},
        {"Shard1_IQ1S_IQ1S",              {"IQ1_S"},   {"IQ1_S"},   {"IQ1_S"}, false, false, false, false},
        {"Shard1_IQ1M_IQ1M",              {"IQ1_M"},   {"IQ1_M"},   {"IQ1_M"}, false, false, false, false},
        {"Shard1_IQ2S_Q2_0",              {"IQ2_S"},   {"IQ2_S"},   {"Q2_0"},  false, false, true,  false},
        {"Shard1_IQ2XXS_Q2_0",            {"IQ2_XXS"}, {"IQ2_XXS"}, {"Q2_0"},  false, false, true,  false},
        {"Shard1_IQ3XXS_Q2_0",            {"IQ3_XXS"}, {"IQ3_XXS"}, {"Q2_0"},  false, true,  true,  false},
        {"Shard1_IQ4XS_Q6K",              {"IQ4_XS"},  {"IQ4_XS"},  {"Q6_K"},  false, false, false, false},
        // Legacy staged CUDAMoEGroupedPrefillLaunchKernels::native_quantised_pair_shape_ok rejects
        // split Gate=IQ2_S / Up=IQ2_XXS; each codebook is independently verified 0-ULP vs staged above,
        // and the split UD-IQ1_S L18 pair is verified 0-ULP across M=1/8/16/64 and vs ShardCompat.
        {"Shard1_Split_IQ2S_IQ2XXS_Q2_0", {"IQ2_S"},   {"IQ2_XXS"}, {"Q2_0"},  false, true,  false, true},
        {"ShardCompat_Mixed_Q4K_IQ3XXS",  {"Q4_K", "IQ3_XXS"}, {"Q4_K", "IQ3_XXS"}, {"Q5_K", "Q2_0"}, true, true, true, false},
    };

    std::uint64_t next_gen = 1001u;
    for (std::size_t ci = 0u; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);

        auto bank = buildExpertBank(
            kE, kH, kF, tc.gate_fmts, tc.up_fmts, tc.down_fmts,
            50000u + static_cast<uint32_t>(ci) * 100u, device, tc.label);

        DeviceMoERuntimeTable::Config rt_cfg;
        rt_cfg.device_id = device;
        rt_cfg.num_layers = 1;
        rt_cfg.num_experts = kE;
        rt_cfg.top_k = kTopK;
        rt_cfg.mirror_to_device = true;
        rt_cfg.prefill_token_capacity = 64;
        MoERuntimeTable rt(rt_cfg);
        ASSERT_TRUE(rt.prepareInactiveBank(0, makePlacementUpdate(bank, kLocalMask, 1u)));
        ASSERT_TRUE(rt.flipActiveBank(0, 1u, s.stream));
        requireCUDA(cudaStreamSynchronize(s.stream), "rt bank flip sync");

        // Prepare M = 64 deterministic hidden rows (first 16 rows used for M=1/8/16 too).
        const int kMaxRows = tc.check_m64 ? 64 : 16;
        const auto hidden_all = makeDeterministicHidden(kMaxRows, kH, 700u + static_cast<uint32_t>(ci) * 19u);

        // 1) Serial M = 1 baseline via captured CUDAMappedFollowerMoE (row-by-row!).
        std::vector<float> m1_serial_canon(static_cast<size_t>(kMaxRows) * kTopK * kH, 0.0f);
        {
            MappedFollowerChannelFixture fx1(
                1, kH, kF, kTopK, kE, /*stage_count=*/1u,
                MoEOverlayActivationPrefillWirePolicy::FP32Canonical, s.stream);
            const auto args1 = fx1.buildArgs(
                rt.deviceLayerState(0), kE, 1, /*stage_ordinal=*/0u, /*layer=*/0,
                MoEOverlayActivationHiddenPayloadLayout::CompactRows,
                bank.gate_mask, bank.down_mask, /*has_admission_acquire=*/true);
            const std::uint64_t g1 = next_gen++;
            const auto prog1 = mf::prepareMappedFollowerMoE(device, args1, g1);
            EXPECT_EQ(prog1.is_compat, tc.expect_compat);

            ScopedCUDAGraphExec graph1;
            const std::size_t nodes1 = captureSingleFollowerLayer(prog1, args1, s.stream, g1, graph1);
            EXPECT_EQ(nodes1, 2u) << "Stage 0 captures exactly 1 grant + 1 megakernel node";

            const int rows_to_serial = tc.check_m64 ? 64 : 16;
            for (int r = 0; r < rows_to_serial; ++r)
            {
                std::vector<float> h_row(hidden_all.begin() + static_cast<size_t>(r) * kH,
                                         hidden_all.begin() + static_cast<size_t>(r + 1) * kH);
                fx1.armEpoch(static_cast<std::uint64_t>(r + 1), 1u, 1, MoEOverlayInferenceGraphRole::MainDecode);
                std::memcpy(fx1.dispatch_hidden.host, h_row.data(), static_cast<size_t>(kH) * sizeof(float));
                fx1.row_ids.host[0] = 0;
                fx1.entry_offsets.host[0] = 0;
                fx1.entry_offsets.host[1] = kTopK;
                float wsum = 0.0f;
                std::array<float, 16> rw{};
                for (int k = 0; k < kTopK; ++k)
                {
                    rw[static_cast<size_t>(k)] = 0.15f + 0.03125f * static_cast<float>((r * 5 + k * 3) % 7);
                    wsum += rw[static_cast<size_t>(k)];
                }
                for (int k = 0; k < kTopK; ++k)
                {
                    fx1.expert_ids.host[k] = (r * 3 + k * 2) % kE;
                    fx1.route_weights.host[k] = rw[static_cast<size_t>(k)] / wsum;
                    fx1.original_route_slots.host[k] = k;
                    fx1.compact_route_slots.host[k] = k;
                }
                std::memset(fx1.return_canonical.host, 0xA5, static_cast<size_t>(kTopK * kH) * sizeof(float));
                fx1.publishDispatchStage(0u, 0, 1u, 1u, static_cast<std::uint32_t>(kTopK));

                requireCUDA(cudaGraphLaunch(graph1.exec, s.stream), "M=1 graph launch");
                requireCUDA(cudaStreamSynchronize(s.stream), "M=1 sync");

                ASSERT_EQ(fx1.control.host->buffers[0].return_signal.value,
                          moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(0u)));
                ASSERT_EQ(fx1.control.host->follower_status.state,
                          static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Complete));
                std::memcpy(
                    m1_serial_canon.data() + static_cast<size_t>(r) * kTopK * kH,
                    fx1.return_canonical.host,
                    static_cast<size_t>(kTopK * kH) * sizeof(float));
            }
            ASSERT_GT(l2Norm(m1_serial_canon.data(), static_cast<size_t>(rows_to_serial) * kTopK * kH), 1e-4)
                << tc.label << " produced degenerate zero witness";
        }

        // 2) Grouped M=8, M=16, and Prefill M=64 captured graphs -> 0-ULP vs M=1 serial & staged CUDAMoEKernel!
        const std::vector<int> batch_sizes = tc.check_m64
            ? std::vector<int>{8, 16, 64}
            : std::vector<int>{8, 16};
        for (int M : batch_sizes)
        {
            SCOPED_TRACE("M=" + std::to_string(M));
            const auto layout = (M == 8)
                ? MoEOverlayActivationHiddenPayloadLayout::CompactRows
                : MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
            const auto role = (M <= 16)
                ? MoEOverlayInferenceGraphRole::MTPGroupedVerifier
                : MoEOverlayInferenceGraphRole::MainPrefill;

            MappedFollowerChannelFixture fx(
                M, kH, kF, kTopK, kE, /*stage_count=*/1u,
                MoEOverlayActivationPrefillWirePolicy::FP32Canonical, s.stream);
            const auto args = fx.buildArgs(
                rt.deviceLayerState(0), kE, M, /*stage_ordinal=*/0u, /*layer=*/0,
                layout, bank.gate_mask, bank.down_mask, /*has_admission_acquire=*/true);
            const std::uint64_t g = next_gen++;
            const auto prog = mf::prepareMappedFollowerMoE(device, args, g);
            EXPECT_EQ(prog.is_compat, tc.expect_compat);

            ScopedCUDAGraphExec graph;
            const std::size_t nodes = captureSingleFollowerLayer(prog, args, s.stream, g, graph);
            EXPECT_EQ(nodes, 2u);

            std::vector<float> hidden_slice(hidden_all.begin(), hidden_all.begin() + static_cast<size_t>(M) * kH);
            std::vector<int> exp_ids, orig_slots;
            std::vector<float> r_wts;
            populateDispatchRoutes(fx, hidden_slice, M, kE, layout, exp_ids, r_wts, orig_slots);
            std::memset(fx.return_canonical.host, 0x5A, static_cast<size_t>(M * kTopK * kH) * sizeof(float));

            fx.armEpoch(1u, 1u, M, role);
            fx.publishDispatchStage(0u, 0, 1u, static_cast<std::uint32_t>(M),
                                    static_cast<std::uint32_t>(M * kTopK));
            requireCUDA(cudaGraphLaunch(graph.exec, s.stream), "grouped graph launch");
            requireCUDA(cudaStreamSynchronize(s.stream), "grouped sync");

            ASSERT_EQ(fx.control.host->buffers[0].return_signal.value,
                      moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(0u)));
            ASSERT_EQ(fx.control.host->buffers[0].return_descriptor.live_rows, static_cast<std::uint64_t>(M));
            ASSERT_EQ(fx.control.host->buffers[0].return_descriptor.live_entries, static_cast<std::uint64_t>(M * kTopK));
            ASSERT_EQ(fx.control.host->follower_status.state,
                      static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Complete));

            std::int32_t active_rows_out = -1;
            requireCUDA(cudaMemcpyAsync(&active_rows_out, fx.active_row_count.ptr, sizeof(active_rows_out),
                                        cudaMemcpyDeviceToHost, s.stream), "read active_rows");
            std::array<DeviceMoEOverlayServiceTelemetryCell, kDeviceMoEOverlayServicePhaseCount> tel_out{};
            requireCUDA(cudaMemcpyAsync(tel_out.data(), fx.tel_cells.ptr, sizeof(tel_out),
                                        cudaMemcpyDeviceToHost, s.stream), "read telemetry");
            requireCUDA(cudaStreamSynchronize(s.stream), "telemetry sync");
            EXPECT_EQ(active_rows_out, M);

            const std::uint32_t tel_phase =
                static_cast<std::uint32_t>(moeOverlayServicePhaseHintForGraphRole(role)) - 1u;
            EXPECT_EQ(tel_out[tel_phase].sample_count, 1u);
            EXPECT_GT(tel_out[tel_phase].activation_count, 0u);
            EXPECT_GT(tel_out[tel_phase].total_nanoseconds, 0u);

            // Strict 0-ULP memcmp==0 against M=1 serial!
            const std::size_t bytes = static_cast<size_t>(M) * kTopK * kH * sizeof(float);
            EXPECT_EQ(std::memcmp(fx.return_canonical.host, m1_serial_canon.data(), bytes), 0)
                << tc.label << " M=" << M << " diverged from M=1 serial";

            // Strict 0-ULP memcmp==0 against staged production CUDAMoEKernel reference!
            if (tc.check_staged && M <= 16)
            {
                const auto staged_canon = runStagedCUDAMoEReference(
                    device, s.stream, bank, kLocalMask, hidden_slice,
                    exp_ids, r_wts, M, kH, kF, kE, kTopK);
                ASSERT_EQ(staged_canon.size(), static_cast<size_t>(M) * kTopK * kH);
                EXPECT_EQ(std::memcmp(fx.return_canonical.host, staged_canon.data(), bytes), 0)
                    << tc.label << " M=" << M << " diverged from staged CUDAMoEKernel";
            }

            // Cross-check specialized split shard against dynamic 19-codebook ShardCompat!
            if (tc.cross_check_compat && M == 8)
            {
                const std::uint32_t compat_gate_mask = bank.gate_mask | (std::uint32_t{1u} << 5u);
                const auto compat_args = fx.buildArgs(
                    rt.deviceLayerState(0), kE, M, /*stage_ordinal=*/0u, /*layer=*/0,
                    layout, compat_gate_mask, bank.down_mask, /*has_admission_acquire=*/true);
                const std::uint64_t cg = next_gen++;
                const auto compat_prog = mf::prepareMappedFollowerMoE(device, compat_args, cg);
                EXPECT_TRUE(compat_prog.is_compat);
                ScopedCUDAGraphExec compat_graph;
                EXPECT_EQ(captureSingleFollowerLayer(compat_prog, compat_args, s.stream, cg, compat_graph), 2u);

                std::vector<float> specialized_copy(static_cast<size_t>(M) * kTopK * kH);
                std::memcpy(specialized_copy.data(), fx.return_canonical.host, bytes);
                double abs_sum = 0.0;
                for (float v : specialized_copy)
                {
                    ASSERT_TRUE(std::isfinite(v));
                    abs_sum += std::fabs(static_cast<double>(v));
                }
                EXPECT_GT(abs_sum, 0.0);

                std::memset(fx.return_canonical.host, 0x5A, bytes);
                fx.armEpoch(2u, 1u, M, role);
                fx.publishDispatchStage(0u, 0, 1u, static_cast<std::uint32_t>(M),
                                        static_cast<std::uint32_t>(M * kTopK));
                requireCUDA(cudaGraphLaunch(compat_graph.exec, s.stream), "compat graph launch");
                requireCUDA(cudaStreamSynchronize(s.stream), "compat sync");
                ASSERT_EQ(fx.control.host->follower_status.state,
                          static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Complete));
                EXPECT_EQ(std::memcmp(fx.return_canonical.host, specialized_copy.data(), bytes), 0)
                    << tc.label << " specialized Shard1 diverged from ShardCompat";
            }
        }
    }
}

TEST(Test__CUDAMappedFollowerMoEReplay, LiveRowsZeroAntiDeadlockAndMultiLayerCapturedGraph)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kLayers = 4;
    constexpr int kM = 16;
    constexpr int kH = 512;
    constexpr int kF = 256;
    constexpr int kE = 8;
    constexpr int kTopK = 4;
    const std::vector<std::uint8_t> kLocalMask = {1, 1, 0, 1, 0, 1, 0, 0};

    auto bank = buildExpertBank(kE, kH, kF, {"Q4_K"}, {"Q4_K"}, {"Q5_K"}, 81000u, device, "multilayer");
    DeviceMoERuntimeTable::Config rt_cfg;
    rt_cfg.device_id = device;
    rt_cfg.num_layers = kLayers;
    rt_cfg.num_experts = kE;
    rt_cfg.top_k = kTopK;
    rt_cfg.mirror_to_device = true;
    rt_cfg.prefill_token_capacity = kM;
    MoERuntimeTable rt(rt_cfg);
    for (int l = 0; l < kLayers; ++l)
    {
        ASSERT_TRUE(rt.prepareInactiveBank(l, makePlacementUpdate(bank, kLocalMask, 1u)));
        ASSERT_TRUE(rt.flipActiveBank(l, 1u, s.stream));
    }
    requireCUDA(cudaStreamSynchronize(s.stream), "multilayer bank sync");

    MappedFollowerChannelFixture fx(
        kM, kH, kF, kTopK, kE, static_cast<std::uint32_t>(kLayers),
        MoEOverlayActivationPrefillWirePolicy::FP32Canonical, s.stream);

    std::vector<mf::MappedFollowerMoEArgs> layer_args;
    std::vector<mf::PreparedMappedFollowerMoE> layer_progs;
    layer_args.reserve(kLayers);
    layer_progs.reserve(kLayers);
    for (int l = 0; l < kLayers; ++l)
    {
        layer_args.push_back(fx.buildArgs(
            rt.deviceLayerState(l), kE, kM, static_cast<std::uint32_t>(l), l,
            MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows,
            bank.gate_mask, bank.down_mask, /*has_admission_acquire=*/(l == 0)));
        layer_progs.push_back(mf::prepareMappedFollowerMoE(
            device, layer_args.back(), 2001u + static_cast<std::uint64_t>(l)));
    }

    // Capture all 4 layers into ONE CUDA graph -> verify exactly 1 grant + 4 megakernel nodes (1 node/layer!).
    ScopedCUDAGraphExec multi_graph;
    requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture 4L");
    for (int l = 0; l < kLayers; ++l)
        mf::launchMappedFollowerMoE(layer_progs[l], layer_args[l], s.stream, 2001u + static_cast<std::uint64_t>(l));
    requireCUDA(cudaStreamEndCapture(s.stream, &multi_graph.graph), "EndCapture 4L");
    std::size_t node_count = 0u;
    requireCUDA(cudaGraphGetNodes(multi_graph.graph, nullptr, &node_count), "GetNodes 4L");
    EXPECT_EQ(node_count, static_cast<std::size_t>(kLayers + 1))
        << "4-layer follower graph must have exactly 1 Stage-0 grant + 4 follower megakernel nodes";
    requireCUDA(cudaGraphInstantiate(&multi_graph.exec, multi_graph.graph, 0u), "Instantiate 4L");

    // Also verify a standalone non-Stage-0 layer captures into EXACTLY 1 kernel node!
    {
        ScopedCUDAGraphExec one_layer_graph;
        const std::size_t single_nodes = captureSingleFollowerLayer(
            layer_progs[1], layer_args[1], s.stream, 2002u, one_layer_graph);
        EXPECT_EQ(single_nodes, 1u) << "Per-layer follower megakernel must capture into exactly 1 kernel node";
    }

    const auto hidden = makeDeterministicHidden(kM, kH, 901u);
    std::vector<int> exp_ids, orig_slots;
    std::vector<float> r_wts;

    // Drive the real 2-bank ping-pong ring buffer (`kMoEOverlayActivationBufferCount == 2`)
    // via a host continuation producer thread that waits for each bank's prior return_signal
    // before reusing that bank for stages 2 and 3.
    auto runMultiLayerPingPong = [&](std::uint64_t epoch_gen, const std::array<bool, kLayers> &active_layers) {
        fx.armEpoch(epoch_gen, 1u, kM, MoEOverlayInferenceGraphRole::MTPGroupedVerifier);
        if (std::any_of(active_layers.begin(), active_layers.end(), [](bool v) { return v; }))
        {
            populateDispatchRoutes(fx, hidden, kM, kE,
                                   MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows,
                                   exp_ids, r_wts, orig_slots);
        }
        else
        {
            fx.entry_offsets.host[0] = 0;
        }

        // Pre-publish initial ring-buffer slots 0 & 1 (visit 1) before launching.
        for (int l = 0; l < 2 && l < kLayers; ++l)
        {
            const std::uint32_t lr = active_layers[static_cast<size_t>(l)] ? static_cast<std::uint32_t>(kM) : 0u;
            const std::uint32_t le = active_layers[static_cast<size_t>(l)] ? static_cast<std::uint32_t>(kM * kTopK) : 0u;
            fx.publishDispatchStage(static_cast<std::uint32_t>(l), l, 1u, lr, le);
        }
        std::atomic_thread_fence(std::memory_order_release);

        std::thread producer([&]() {
            for (int l = 2; l < kLayers; ++l)
            {
                const std::uint32_t bank_idx = moeOverlayActivationBufferIndex(static_cast<std::uint32_t>(l));
                const std::uint64_t prev_tl = moeOverlayActivationLeasedTimelineValue(
                    moeOverlayActivationBufferVisit(static_cast<std::uint32_t>(l - 2)));
                auto *ret_sig = reinterpret_cast<volatile std::uint64_t *>(
                    &fx.control.host->buffers[bank_idx].return_signal.value);
                while (*ret_sig < prev_tl)
                    std::this_thread::yield();
                std::atomic_thread_fence(std::memory_order_acquire);
                const std::uint32_t lr = active_layers[static_cast<size_t>(l)] ? static_cast<std::uint32_t>(kM) : 0u;
                const std::uint32_t le = active_layers[static_cast<size_t>(l)] ? static_cast<std::uint32_t>(kM * kTopK) : 0u;
                fx.publishDispatchStage(static_cast<std::uint32_t>(l), l, 1u, lr, le);
                std::atomic_thread_fence(std::memory_order_release);
            }
        });

        requireCUDA(cudaGraphLaunch(multi_graph.exec, s.stream), "launch 4L ping-pong");
        requireCUDA(cudaStreamSynchronize(s.stream), "sync 4L ping-pong");
        producer.join();
    };

    // Replay 1: ALL 4 layers live_rows = 0 (strict empty-stage anti-deadlock proof!).
    runMultiLayerPingPong(1u, {false, false, false, false});

    for (int l = 0; l < kLayers; ++l)
    {
        const std::uint32_t bank_idx = moeOverlayActivationBufferIndex(static_cast<std::uint32_t>(l));
        const std::uint64_t exp_tl = moeOverlayActivationLeasedTimelineValue(
            moeOverlayActivationBufferVisit(static_cast<std::uint32_t>(l)));
        EXPECT_GE(fx.control.host->buffers[bank_idx].return_signal.value, exp_tl);
    }
    EXPECT_EQ(fx.control.host->follower_status.state,
              static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Complete));
    std::int32_t active_out = -1;
    requireCUDA(cudaMemcpyAsync(&active_out, fx.active_row_count.ptr, sizeof(active_out),
                                cudaMemcpyDeviceToHost, s.stream), "read empty active_rows");
    requireCUDA(cudaStreamSynchronize(s.stream), "sync empty active_rows");
    EXPECT_EQ(active_out, 0);

    // Replay 2 & 3: Mixed empty + active layers, then identical reset replay (zero recapture!).
    std::vector<float> replay2_out(static_cast<size_t>(kM) * kTopK * kH);
    std::vector<float> replay3_out(static_cast<size_t>(kM) * kTopK * kH);
    for (int rep = 0; rep < 2; ++rep)
    {
        std::memset(fx.return_canonical.host, 0, replay2_out.size() * sizeof(float));
        // Layers 0 & 2 empty (live_rows = 0), Layers 1 & 3 active (live_rows = 16).
        runMultiLayerPingPong(static_cast<std::uint64_t>(rep + 2), {false, true, false, true});
        EXPECT_EQ(fx.control.host->follower_status.state,
                  static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Complete));

        auto &dst = (rep == 0) ? replay2_out : replay3_out;
        std::memcpy(dst.data(), fx.return_canonical.host, dst.size() * sizeof(float));
    }
    EXPECT_GT(l2Norm(replay2_out.data(), replay2_out.size()), 1e-4);
    EXPECT_EQ(std::memcmp(replay2_out.data(), replay3_out.data(), replay2_out.size() * sizeof(float)), 0)
        << "Reset replay of multi-layer captured graph must be bit-identical";
}

TEST(Test__CUDAMappedFollowerMoEReplay, DynamicRCUBankFlipWithoutRecapture)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kM = 8;
    constexpr int kH = 512;
    constexpr int kF = 256;
    constexpr int kE = 8;
    constexpr int kTopK = 4;

    const std::vector<std::uint8_t> kMaskA = {1, 1, 1, 1, 0, 0, 0, 0};
    const std::vector<std::uint8_t> kMaskB = {0, 0, 0, 0, 1, 1, 1, 1};
    auto bankA = buildExpertBank(kE, kH, kF, {"Q5_K"}, {"Q5_K"}, {"Q8_0"}, 91000u, device, "rcuA");
    auto bankB = buildExpertBank(kE, kH, kF, {"Q5_K"}, {"Q5_K"}, {"Q8_0"}, 92000u, device, "rcuB");

    DeviceMoERuntimeTable::Config rt_cfg;
    rt_cfg.device_id = device;
    rt_cfg.num_layers = 1;
    rt_cfg.num_experts = kE;
    rt_cfg.top_k = kTopK;
    rt_cfg.mirror_to_device = true;
    rt_cfg.prefill_token_capacity = kM;
    MoERuntimeTable rt(rt_cfg);
    ASSERT_TRUE(rt.prepareInactiveBank(0, makePlacementUpdate(bankA, kMaskA, 1u)));
    ASSERT_TRUE(rt.flipActiveBank(0, 1u, s.stream));
    requireCUDA(cudaStreamSynchronize(s.stream), "rcu bankA sync");

    MappedFollowerChannelFixture fx(
        kM, kH, kF, kTopK, kE, /*stage_count=*/1u,
        MoEOverlayActivationPrefillWirePolicy::FP32Canonical, s.stream);
    const auto args = fx.buildArgs(
        rt.deviceLayerState(0), kE, kM, 0u, 0,
        MoEOverlayActivationHiddenPayloadLayout::CompactRows,
        bankA.gate_mask, bankA.down_mask, /*has_admission_acquire=*/true);
    const auto prog = mf::prepareMappedFollowerMoE(device, args, 3001u);

    ScopedCUDAGraphExec graph;
    captureSingleFollowerLayer(prog, args, s.stream, 3001u, graph);

    const auto hidden = makeDeterministicHidden(kM, kH, 1234u);
    std::vector<int> exp_ids, orig_slots;
    std::vector<float> r_wts;
    populateDispatchRoutes(fx, hidden, kM, kE, MoEOverlayActivationHiddenPayloadLayout::CompactRows,
                           exp_ids, r_wts, orig_slots);

    // Replay 1 on Bank A (epoch 1) -> matches staged reference for Bank A at 0-ULP!
    fx.armEpoch(1u, 1u, kM, MoEOverlayInferenceGraphRole::MTPGroupedVerifier);
    fx.publishDispatchStage(0u, 0, 1u, kM, kM * kTopK);
    requireCUDA(cudaGraphLaunch(graph.exec, s.stream), "rcu replay A");
    requireCUDA(cudaStreamSynchronize(s.stream), "rcu sync A");
    const std::size_t bytes = static_cast<size_t>(kM) * kTopK * kH * sizeof(float);
    std::vector<float> outA(static_cast<size_t>(kM) * kTopK * kH);
    std::memcpy(outA.data(), fx.return_canonical.host, bytes);
    const auto refA = runStagedCUDAMoEReference(
        device, s.stream, bankA, kMaskA, hidden, exp_ids, r_wts, kM, kH, kF, kE, kTopK);
    EXPECT_EQ(std::memcmp(outA.data(), refA.data(), bytes), 0) << "Bank A mismatch before RCU flip";

    // Live RCU bank flip to Bank B (epoch 2) WITHOUT recapturing `graph.exec`!
    ASSERT_TRUE(rt.prepareInactiveBank(0, makePlacementUpdate(bankB, kMaskB, 2u)));
    ASSERT_TRUE(rt.flipActiveBank(0, 2u, s.stream));
    fx.setPlacementEpoch(2u, 1u, 2u, s.stream);
    requireCUDA(cudaStreamSynchronize(s.stream), "rcu bankB flip sync");

    // Replay 2 on the EXACT SAME captured graph -> matches Bank B at 0-ULP and differs from Bank A!
    std::memset(fx.return_canonical.host, 0x5A, bytes);
    fx.armEpoch(2u, 2u, kM, MoEOverlayInferenceGraphRole::MTPGroupedVerifier);
    fx.publishDispatchStage(0u, 0, 2u, kM, kM * kTopK);
    requireCUDA(cudaGraphLaunch(graph.exec, s.stream), "rcu replay B");
    requireCUDA(cudaStreamSynchronize(s.stream), "rcu sync B");
    std::vector<float> outB(static_cast<size_t>(kM) * kTopK * kH);
    std::memcpy(outB.data(), fx.return_canonical.host, bytes);
    const auto refB = runStagedCUDAMoEReference(
        device, s.stream, bankB, kMaskB, hidden, exp_ids, r_wts, kM, kH, kF, kE, kTopK);
    EXPECT_GT(l2Norm(outB.data(), outB.size()), 1e-4);
    EXPECT_NE(std::memcmp(outA.data(), outB.data(), bytes), 0) << "RCU flip must observe new Bank B weights/mask";
    EXPECT_EQ(std::memcmp(outB.data(), refB.data(), bytes), 0) << "Bank B mismatch after RCU flip without recapture";
}

TEST(Test__CUDAMappedFollowerMoEReplay, MainPrefillFixedPoint32Adaptive16AndExactQ8WireParity)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kM = 64;
    constexpr int kH = 512;
    constexpr int kF = 256;
    constexpr int kE = 8;
    constexpr int kTopK = 4;
    const std::vector<std::uint8_t> kLocalMask = {1, 0, 1, 1, 0, 1, 0, 0};

    auto bank = buildExpertBank(kE, kH, kF, {"IQ3_XXS"}, {"IQ3_XXS"}, {"Q2_0"}, 95000u, device, "prefill_fp");
    DeviceMoERuntimeTable::Config rt_cfg;
    rt_cfg.device_id = device;
    rt_cfg.num_layers = 1;
    rt_cfg.num_experts = kE;
    rt_cfg.top_k = kTopK;
    rt_cfg.mirror_to_device = true;
    rt_cfg.prefill_token_capacity = kM;
    MoERuntimeTable rt(rt_cfg);
    ASSERT_TRUE(rt.prepareInactiveBank(0, makePlacementUpdate(bank, kLocalMask, 1u)));
    ASSERT_TRUE(rt.flipActiveBank(0, 1u, s.stream));
    requireCUDA(cudaStreamSynchronize(s.stream), "prefill fp bank sync");

    // Construct M=64 rows where Row 17 has a large amplitude outlier forcing int32 (wide) return
    // while ordinary rows stay comfortably in int16 (compact 2x PCIe wire) range.
    auto hidden = makeDeterministicHidden(kM, kH, 4242u);
    for (int r = 0; r < kM; ++r)
    {
        const float scale_mul = (r == 17) ? 40.0f : 0.0005f;
        for (int c = 0; c < kH; ++c)
            hidden[static_cast<size_t>(r) * kH + c] *= scale_mul;
    }

    // Reconstruct ExactQ8-roundtripped FP32 rows to feed the FP32 oracle for exact 0-LSB verification.
    std::vector<float> q8_wire_buf(static_cast<size_t>(kM) * kH, 0.0f);
    std::vector<float> q8_unpacked_fp32(static_cast<size_t>(kM) * kH, 0.0f);
    for (int r = 0; r < kM; ++r)
    {
        packRowHostExactQ8Wire(
            hidden.data() + static_cast<size_t>(r) * kH,
            q8_wire_buf.data() + static_cast<size_t>(r) * kH,
            kH);
        const auto *qs = reinterpret_cast<const std::int8_t *>(q8_wire_buf.data() + static_cast<size_t>(r) * kH);
        const auto *sc = reinterpret_cast<const float *>(
            reinterpret_cast<const std::uint8_t *>(q8_wire_buf.data() + static_cast<size_t>(r) * kH) + kH);
        for (int b = 0; b < kH / 32; ++b)
            for (int l = 0; l < 32; ++l)
                q8_unpacked_fp32[static_cast<size_t>(r) * kH + b * 32 + l] =
                    static_cast<float>(qs[b * 32 + l]) * sc[b];
    }

    // 1) Run FP32 uncompressed follower on `q8_unpacked_fp32` as exact FP32 route oracle.
    MappedFollowerChannelFixture fx_fp32(
        kM, kH, kF, kTopK, kE, 1u, MoEOverlayActivationPrefillWirePolicy::FP32Canonical, s.stream);
    std::vector<int> exp_ids, orig_slots;
    std::vector<float> r_wts;
    populateDispatchRoutes(fx_fp32, q8_unpacked_fp32, kM, kE,
                           MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows,
                           exp_ids, r_wts, orig_slots);
    const auto args_fp32 = fx_fp32.buildArgs(
        rt.deviceLayerState(0), kE, kM, 0u, 0,
        MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows,
        bank.gate_mask, bank.down_mask, true);
    const auto prog_fp32 = mf::prepareMappedFollowerMoE(device, args_fp32, 4001u);
    ScopedCUDAGraphExec g_fp32;
    captureSingleFollowerLayer(prog_fp32, args_fp32, s.stream, 4001u, g_fp32);
    fx_fp32.armEpoch(1u, 1u, kM, MoEOverlayInferenceGraphRole::MainPrefill);
    fx_fp32.publishDispatchStage(0u, 0, 1u, kM, kM * kTopK);
    requireCUDA(cudaGraphLaunch(g_fp32.exec, s.stream), "fp32 prefill launch");
    requireCUDA(cudaStreamSynchronize(s.stream), "fp32 prefill sync");

    // 2) Run FixedPoint32Adaptive16 follower on packed ExactQ8 wire.
    MappedFollowerChannelFixture fx_fp(
        kM, kH, kF, kTopK, kE, 1u, MoEOverlayActivationPrefillWirePolicy::FixedPoint32Adaptive16, s.stream);
    populateDispatchRoutes(fx_fp, q8_wire_buf, kM, kE,
                           MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows,
                           exp_ids, r_wts, orig_slots);
    const auto args_fp = fx_fp.buildArgs(
        rt.deviceLayerState(0), kE, kM, 0u, 0,
        MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows,
        bank.gate_mask, bank.down_mask, true);
    const auto prog_fp = mf::prepareMappedFollowerMoE(device, args_fp, 4002u);
    ScopedCUDAGraphExec g_fp;
    captureSingleFollowerLayer(prog_fp, args_fp, s.stream, 4002u, g_fp);
    fx_fp.armEpoch(1u, 1u, kM, MoEOverlayInferenceGraphRole::MainPrefill);
    fx_fp.publishDispatchStage(0u, 0, 1u, kM, kM * kTopK);
    requireCUDA(cudaGraphLaunch(g_fp.exec, s.stream), "fixedpoint prefill launch");
    requireCUDA(cudaStreamSynchronize(s.stream), "fixedpoint prefill sync");

    EXPECT_EQ(fx_fp.control.host->buffers[0].return_descriptor.payload_bytes,
              moeOverlayReturnPayloadBytesWithPolicy(kM, kM * kTopK, kH, true));
    EXPECT_EQ(fx_fp.control.host->follower_status.state,
              static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Complete));

    int narrow_rows = 0;
    int wide_rows = 0;
    for (int r = 0; r < kM; ++r)
    {
        std::vector<std::int32_t> expected_sum(static_cast<size_t>(kH), 0);
        bool expected_wide = false;
        for (int c = 0; c < kH; ++c)
        {
            std::int32_t acc = 0;
            for (int k = 0; k < kTopK; ++k)
            {
                const float val = fx_fp32.return_canonical.host[
                    (static_cast<size_t>(r) * kTopK + static_cast<size_t>(k)) * kH + static_cast<size_t>(c)];
                acc += hostQuantizePrefillFixed32(val);
            }
            expected_sum[static_cast<size_t>(c)] = acc;
            if (acc < -32768 || acc > 32767)
                expected_wide = true;
        }
        const int wide_flag = fx_fp.return_row_wide_flags.host[r];
        EXPECT_EQ(wide_flag, expected_wide ? 1 : 0) << "Row " << r << " wide_flag mismatch";
        if (wide_flag == 0) ++narrow_rows; else ++wide_rows;

        const float *slot0 = fx_fp.return_canonical.host + static_cast<size_t>(r * kTopK) * kH;
        for (int c = 0; c < kH; ++c)
        {
            const std::int32_t got = (wide_flag == 0)
                ? static_cast<std::int32_t>(reinterpret_cast<const std::int16_t *>(slot0)[c])
                : reinterpret_cast<const std::int32_t *>(slot0)[c];
            ASSERT_EQ(got, expected_sum[static_cast<size_t>(c)])
                << "Row " << r << " col " << c << " fixed-point mismatch (wide=" << wide_flag << ")";
        }
    }
    EXPECT_GT(narrow_rows, 0) << "Expected compact int16 rows in FixedPoint32Adaptive16 test";
    EXPECT_GT(wide_rows, 0) << "Expected outlier int32 row (row 17) in FixedPoint32Adaptive16 test";
}
