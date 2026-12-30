/**
 * @file CUDAGroupedVerifierGDN.cu
 * @brief Cooperative admission, compat-guard instrumentation, and launcher for M = 1..16 CUDA Grouped Verifier GDN.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>

namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::grouped_verifier_gdn
{
namespace detail
{
    const void *lookupVerifierGDNShard1Entry(VerifierGDNCodebookMode mode) noexcept;
    const void *lookupVerifierGDNShard2Entry(VerifierGDNCodebookMode mode) noexcept;
    const void *lookupVerifierGDNM1Q8Entry() noexcept;
    const void *lookupVerifierGDNM1Q5HC6Entry() noexcept;
    const void *lookupVerifierGDNShardFloatEntry() noexcept;
    const void *lookupVerifierGDNShardCompatEntry() noexcept;
} // namespace detail

namespace
{
    constexpr unsigned kThreads = 256u;

    bool isFloatingWeight(const PrefillMatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::FP16 ||
               op.encoding == WeightEncoding::BF16 ||
               op.encoding == WeightEncoding::FP32;
    }

    bool validProj(const VerifierProjection &p, int n, int k) noexcept
    {
        return p.validFor(n, k) && p.output != nullptr;
    }

    bool isFloatOrQ8Proj(const VerifierProjection &p) noexcept
    {
        return p.isFloating() ||
               (p.encoding == WeightEncoding::NativeQuantised && p.weights.codebook_id == 19u);
    }
} // namespace

GroupedVerifierGDNAdmission prepareCUDAGroupedVerifierGDN(
    DeviceId device,
    GroupedVerifierGDNInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierGDN requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const int n_qkv = 2 * inv.n_k_heads * 128 + inv.n_v_heads * 128;
    const int n_z = inv.n_v_heads * 128;
    const std::size_t req_scratch = populateCUDAGroupedVerifierGDNScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.n_v_heads, inv.scratch_off);

    const bool hc_up_is_float = isFloatingWeight(inv.hc_up_float) &&
        inv.hc_up_float.n == 4 * inv.hidden && inv.hc_up_float.k == inv.low_rank &&
        inv.hc_up_float.floating_weights != nullptr;
    const bool hc_up_is_quant = !hc_up_is_float &&
        inv.hc_up_weights.valid() && inv.hc_up_weights.n == 4 * inv.hidden && inv.hc_up_weights.k == inv.low_rank;
    const bool alpha_ok = inv.alpha_weights != nullptr ||
        (isFloatingWeight(inv.alpha_alt) && inv.alpha_alt.floating_weights != nullptr) ||
        validProj(inv.alpha_quant, inv.n_v_heads, inv.hidden);
    const bool beta_ok = inv.beta_weights != nullptr ||
        (isFloatingWeight(inv.beta_alt) && inv.beta_alt.floating_weights != nullptr) ||
        validProj(inv.beta_quant, inv.n_v_heads, inv.hidden);

    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.n_k_heads <= 0 || inv.n_v_heads <= 0 ||
        !inv.trunk_out || !inv.norm_gain || !inv.normalized_out ||
        !inv.read_logits_out || !inv.mixed_out ||
        !validProj(inv.hc_down, inv.low_rank, 4 * inv.hidden) ||
        (!hc_up_is_float && !hc_up_is_quant) ||
        !validProj(inv.qkv, n_qkv, inv.hidden) ||
        !validProj(inv.z, n_z, inv.hidden) ||
        !validProj(inv.ssm_out, inv.hidden, n_z) ||
        !inv.alpha_output || !inv.beta_output ||
        !alpha_ok || !beta_ok ||
        !inv.conv_weight || !inv.conv_state || !inv.gdn_recurrence_in ||
        !inv.A_log || !inv.dt_bias || !inv.recurrence_state || !inv.attn_output ||
        !inv.ssm_norm_gamma ||
        !std::isfinite(inv.hc_eps) || inv.hc_eps <= 0.0f ||
        !std::isfinite(inv.ssm_norm_eps) || inv.ssm_norm_eps <= 0.0f ||
        inv.serving_request_count <= 0 || inv.serving_width < 0 ||
        (static_cast<bool>(inv.serving_conv_trace) != static_cast<bool>(inv.serving_rec_trace)) ||
        (inv.isMultiOrDraftServing() && (inv.tree_meta != nullptr || inv.conv_state_snapshots != nullptr ||
                                         inv.recurrence_state_snapshots != nullptr || inv.recurrence_compact_deltas != nullptr)) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierGDN received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierGDN failed to initialize device IQ lookup tables");

    const bool has_quant_ab = inv.alpha_quant.weights.valid() || inv.beta_quant.weights.valid();
    const bool has_core_float =
        inv.hc_down.isFloating() || hc_up_is_float ||
        inv.qkv.isFloating() || inv.z.isFloating() || inv.ssm_out.isFloating() ||
        has_quant_ab;

    const std::uint8_t qkv_cb = inv.qkv.weights.codebook_id;
    const std::uint8_t z_cb = inv.z.weights.codebook_id;
    const std::uint8_t out_cb = inv.ssm_out.weights.codebook_id;

    bool gdn_m1_fast = false;
    VerifierGDNCodebookMode mode = VerifierGDNCodebookMode::GeneralCompat;
    const void *entry = nullptr;

    if (has_core_float)
    {
        const bool inj_q8_or_float =
            (inv.hc_injection.encoding != WeightEncoding::NativeQuantised) ||
            (inv.hc_injection_quant.weights.valid() && inv.hc_injection_quant.weights.codebook_id == 19u);
        const bool hc_up_q8_or_float = hc_up_is_float || (inv.hc_up_weights.codebook_id == 19u);
        const bool alpha_q8_or_float = !inv.alpha_quant.weights.valid() || inv.alpha_quant.weights.codebook_id == 19u;
        const bool beta_q8_or_float  = !inv.beta_quant.weights.valid()  || inv.beta_quant.weights.codebook_id == 19u;
        const bool float_q8_only =
            isFloatOrQ8Proj(inv.hc_down) && hc_up_q8_or_float && inj_q8_or_float &&
            isFloatOrQ8Proj(inv.qkv) && isFloatOrQ8Proj(inv.z) && isFloatOrQ8Proj(inv.ssm_out) &&
            alpha_q8_or_float && beta_q8_or_float;
        if (float_q8_only && !inv.isMultiOrDraftServing())
        {
            mode = VerifierGDNCodebookMode::FloatMixed;
            entry = detail::lookupVerifierGDNShardFloatEntry();
        }
        else
        {
            mode = VerifierGDNCodebookMode::GeneralCompat;
            entry = detail::lookupVerifierGDNShardCompatEntry();
        }
    }
    else
    {
    const unsigned hd_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
    const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots1 = static_cast<unsigned>(inv.qkv.weights.n) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots2 = (inv.z.output != nullptr)
        ? (static_cast<unsigned>(inv.z.weights.n) / static_cast<unsigned>(inv.low_rank))
        : 0u;
    const bool hc_allwarp_ok =
        ((inv.hc_injection.encoding != WeightEncoding::NativeQuantised) ||
         (inv.hc_injection_quant.weights.valid() && inv.hc_injection_quant.weights.codebook_id == 19u)) &&
        (hd_kb >= 8u) && ((inv.low_rank & 15) == 0) &&
        (hd_kb <= hd_slots0 + hd_slots1 + hd_slots2) &&
        (hardware.sm_count > 18);

    const bool inj_m1_ok =
        (inv.hc_injection.encoding == WeightEncoding::NativeQuantised)
            ? (inv.hc_injection_quant.weights.valid() &&
               inv.hc_injection_quant.weights.codebook_id == 19u)
            : ((inv.injection_out == nullptr) ||
               (inv.hc_injection.encoding == WeightEncoding::FP32) ||
               (inv.hc_injection.encoding == WeightEncoding::FP16) ||
               (inv.hc_injection.encoding == WeightEncoding::BF16));
    const bool ab_m1_ok =
        (inv.alpha_weights == nullptr) && (inv.beta_weights == nullptr) &&
        (inv.alpha_alt.encoding == WeightEncoding::FP32 ||
         inv.alpha_alt.encoding == WeightEncoding::FP16 ||
         inv.alpha_alt.encoding == WeightEncoding::BF16) &&
        (inv.beta_alt.encoding == WeightEncoding::FP32 ||
         inv.beta_alt.encoding == WeightEncoding::FP16 ||
         inv.beta_alt.encoding == WeightEncoding::BF16);
    const std::size_t flat_part_cap = (inv.scratch_bytes > inv.scratch_off[9])
        ? ((inv.scratch_bytes - inv.scratch_off[9]) / sizeof(float))
        : 0u;
    const std::size_t down_part_elems = static_cast<std::size_t>(inv.hc_down.k_partitions) * static_cast<std::size_t>(inv.low_rank);
    const bool gdn_m1_geom_ok =
        (inv.row_capacity == 1) &&
        (inv.low_rank == 256 || inv.low_rank == 320) &&
        (inv.hidden <= 2560) && ((inv.hidden & 15) == 0) &&
        (n_z <= 4 * inv.hidden) &&
        ((inv.qkv.weights.n & 15) == 0) && ((inv.z.weights.n & 15) == 0) &&
        (down_part_elems <= flat_part_cap) &&
        (inv.qkv.k_partitions <= 80) && (inv.z.k_partitions <= 80) &&
        (inv.ssm_out.k_partitions <= 128) &&
        (inv.hc_down.weights.codebook_id == 19u) &&
        (inv.conv_state_snapshots == nullptr) &&
        (inv.recurrence_state_snapshots == nullptr) &&
        (inv.recurrence_compact_deltas == nullptr) &&
        !inv.isMultiOrDraftServing() &&
        (inv.tree_meta == nullptr) &&
        inj_m1_ok && ab_m1_ok;
    const bool gdn_m1_q8 = gdn_m1_geom_ok &&
        (inv.hc_up_weights.codebook_id == 19u) &&
        (qkv_cb == 19u) && (z_cb == 19u) && (out_cb == 19u);
    const bool gdn_m1_q5_hc6 = gdn_m1_geom_ok &&
        (inv.hc_up_weights.codebook_id == 8u) &&
        (qkv_cb == 7u) && (z_cb == 7u) && (out_cb == 7u);
    gdn_m1_fast = gdn_m1_q8 || gdn_m1_q5_hc6;
    if (inv.row_capacity == 1 && !gdn_m1_fast &&
        inv.hc_down.weights.codebook_id == 19u &&
        ((inv.hc_up_weights.codebook_id == 19u && qkv_cb == 19u && z_cb == 19u && out_cb == 19u) ||
         (inv.hc_up_weights.codebook_id == 8u && qkv_cb == 7u && z_cb == 7u && out_cb == 7u)))
    {
        static std::atomic<bool> logged_m1_skip{false};
        if (!logged_m1_skip.exchange(true))
        {
            LOG_INFO("[CUDAGroupedVerifierGDN] M=1 fast kernel skipped on " + device.toString() +
                ": flat_cap=" + std::to_string(flat_part_cap) +
                " down=" + std::to_string(down_part_elems) +
                " qkv_kb=" + std::to_string(inv.qkv.k_partitions) +
                " z_kb=" + std::to_string(inv.z.k_partitions) +
                " out_kb=" + std::to_string(inv.ssm_out.k_partitions) +
                " inj_ok=" + std::to_string(int(inj_m1_ok)) +
                " ab_ok=" + std::to_string(int(ab_m1_ok)) +
                " snaps=" + std::to_string(int(inv.conv_state_snapshots != nullptr)) + "/" +
                std::to_string(int(inv.recurrence_state_snapshots != nullptr)) + "/" +
                std::to_string(int(inv.recurrence_compact_deltas != nullptr)));
        }
    }

    mode = gdn_m1_q8
        ? VerifierGDNCodebookMode::Q8Only
        : (gdn_m1_q5_hc6
               ? VerifierGDNCodebookMode::Q5_Q5_HC6
               : selectVerifierGDNCodebookMode(
                     inv.hc_down.weights.codebook_id, inv.hc_up_weights.codebook_id,
                     qkv_cb, z_cb, out_cb, hc_allwarp_ok));

    entry = gdn_m1_q8
        ? detail::lookupVerifierGDNM1Q8Entry()
        : (gdn_m1_q5_hc6
               ? detail::lookupVerifierGDNM1Q5HC6Entry()
               : detail::lookupVerifierGDNShard1Entry(mode));
    if (!entry) entry = detail::lookupVerifierGDNShard2Entry(mode);
    if (!entry) entry = detail::lookupVerifierGDNShardCompatEntry();
    }

    // 21,056 B CTA SMEM fits 2 CTAs/SM (160 CTAs on 82-SM sm_86 with 2-SM reserve -> exact 1-wave 160-tile ssm_out!).
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    bool occupancy_demoted = false;
    if (!gdn_m1_fast && !isVerifierGDNCompatCodebookMode(mode) && admitted.maximumGrid() <= 32u)
    {
        occupancy_demoted = true;
        mode = VerifierGDNCodebookMode::GeneralCompat;
        entry = detail::lookupVerifierGDNShardCompatEntry();
        admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
            device, entry, kThreads, 0u, workspace_generation,
            NativeResidentLaunchPolicy::Cooperative, co_residency);
    }

    if (isVerifierGDNCompatCodebookMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDAGroupedVerifierGDN",
            device.toString(),
            "hc=(" + std::to_string(int(inv.hc_down.weights.codebook_id)) + "," +
                std::to_string(int(inv.hc_up_weights.codebook_id)) + ") qkv=" +
                std::to_string(int(qkv_cb)) + " z=" + std::to_string(int(z_cb)) +
                " ssm_out=" + std::to_string(int(out_cb)),
            occupancy_demoted ? "low_occupancy_demotion" : "codebook_or_shape");
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_gdn_compat_codebook_dispatches", 1.0,
            "setup", device.toString(),
            {{"qkv_cb", std::to_string(qkv_cb)}, {"z_cb", std::to_string(z_cb)},
             {"out_cb", std::to_string(out_cb)}});
    }

    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierGDN requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierGDN requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierGDN(
    const GroupedVerifierGDNAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierGDN received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}

namespace
{
    __global__ __launch_bounds__(256, 4)
    void cudaGroupedVerifierGDNRestoreRecurrenceCompactKernel(
        float *__restrict__ recurrence_state,
        const float *__restrict__ compact_deltas,
        const int *__restrict__ device_row_index,
        int host_row_index,
        int row_capacity,
        int n_v_heads,
        GDNRecurrenceStateLayout state_layout,
        const grouped_verifier::VerifierTreeMeta *__restrict__ tree_meta)
    {
        const int target_row = device_row_index ? *device_row_index : host_row_index;
        if (target_row < 0) return;
        const int end_row = (target_row < row_capacity) ? target_row : (row_capacity - 1);

        const int chunk = static_cast<int>(blockIdx.x);
        const int h = chunk >> 3;
        const int c = chunk & 7;
        if (h >= n_v_heads) return;

        __shared__ float s_stage[128][17];
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const int vi0 = c * 16 + static_cast<int>(warp) * 2;
        const int vi1 = vi0 + 1;

        float *S_head = recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
        float4 sv0, sv1;
        if (state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
        {
            for (unsigned idx = tid; idx < 128u * 16u; idx += 256u)
            {
                const unsigned k_idx = idx >> 4;
                const unsigned v_sub = idx & 15u;
                s_stage[k_idx][v_sub] = S_head[static_cast<std::size_t>(k_idx) * 128u + c * 16 + v_sub];
            }
            __syncthreads();
            const unsigned v0 = warp * 2u;
            const unsigned v1 = v0 + 1u;
            const unsigned k0 = lane * 4u;
            sv0 = make_float4(s_stage[k0 + 0u][v0], s_stage[k0 + 1u][v0],
                              s_stage[k0 + 2u][v0], s_stage[k0 + 3u][v0]);
            sv1 = make_float4(s_stage[k0 + 0u][v1], s_stage[k0 + 1u][v1],
                              s_stage[k0 + 2u][v1], s_stage[k0 + 3u][v1]);
        }
        else
        {
            sv0 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4u);
            sv1 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4u);
        }

        if (tree_meta == nullptr)
        {
            for (int r = 0; r <= end_row; ++r)
            {
                const float *d_row = compact_deltas +
                    (static_cast<std::size_t>(r) * n_v_heads + h) * kCompactRecurrenceDeltaFloatsPerHead;
                const float decay = d_row[256];
                const float4 kv4 = *reinterpret_cast<const float4 *>(d_row + lane * 4u);
                const float delta0 = d_row[128 + vi0];
                const float delta1 = d_row[128 + vi1];
                // Strict 0-ULP contract matching CUDARetainedGDN / CUDAGroupedVerifierGDN:
                // decay multiply MUST round before the rank-1 FMA (`fmaf(k, delta, sv * decay)`).
                sv0.x = fmaf(kv4.x, delta0, __fmul_rn(sv0.x, decay));
                sv0.y = fmaf(kv4.y, delta0, __fmul_rn(sv0.y, decay));
                sv0.z = fmaf(kv4.z, delta0, __fmul_rn(sv0.z, decay));
                sv0.w = fmaf(kv4.w, delta0, __fmul_rn(sv0.w, decay));
                sv1.x = fmaf(kv4.x, delta1, __fmul_rn(sv1.x, decay));
                sv1.y = fmaf(kv4.y, delta1, __fmul_rn(sv1.y, decay));
                sv1.z = fmaf(kv4.z, delta1, __fmul_rn(sv1.z, decay));
                sv1.w = fmaf(kv4.w, delta1, __fmul_rn(sv1.w, decay));
            }
        }
        else
        {
            uint64_t packed_path = 0u;
            int plen = 0;
            for (int cur = end_row; cur >= 0 && plen < kMaxVerifierRows; ++plen)
            {
                packed_path = (packed_path << 4) | (static_cast<uint64_t>(cur) & 0xFu);
                cur = static_cast<int>(tree_meta->parent_row[cur]);
            }
#pragma unroll 1
            for (int step = 0; step < plen; ++step)
            {
                const int r = static_cast<int>(packed_path & 0xFu);
                packed_path >>= 4;
                const float *d_row = compact_deltas +
                    (static_cast<std::size_t>(r) * n_v_heads + h) * kCompactRecurrenceDeltaFloatsPerHead;
                const float decay = d_row[256];
                const float4 kv4 = *reinterpret_cast<const float4 *>(d_row + lane * 4u);
                const float delta0 = d_row[128 + vi0];
                const float delta1 = d_row[128 + vi1];
                sv0.x = fmaf(kv4.x, delta0, __fmul_rn(sv0.x, decay));
                sv0.y = fmaf(kv4.y, delta0, __fmul_rn(sv0.y, decay));
                sv0.z = fmaf(kv4.z, delta0, __fmul_rn(sv0.z, decay));
                sv0.w = fmaf(kv4.w, delta0, __fmul_rn(sv0.w, decay));
                sv1.x = fmaf(kv4.x, delta1, __fmul_rn(sv1.x, decay));
                sv1.y = fmaf(kv4.y, delta1, __fmul_rn(sv1.y, decay));
                sv1.z = fmaf(kv4.z, delta1, __fmul_rn(sv1.z, decay));
                sv1.w = fmaf(kv4.w, delta1, __fmul_rn(sv1.w, decay));
            }
        }

        if (state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
        {
            __syncthreads();
            const unsigned v0 = warp * 2u;
            const unsigned v1 = v0 + 1u;
            const unsigned k0 = lane * 4u;
            s_stage[k0 + 0u][v0] = sv0.x;
            s_stage[k0 + 1u][v0] = sv0.y;
            s_stage[k0 + 2u][v0] = sv0.z;
            s_stage[k0 + 3u][v0] = sv0.w;
            s_stage[k0 + 0u][v1] = sv1.x;
            s_stage[k0 + 1u][v1] = sv1.y;
            s_stage[k0 + 2u][v1] = sv1.z;
            s_stage[k0 + 3u][v1] = sv1.w;
            __syncthreads();
            for (unsigned idx = tid; idx < 128u * 16u; idx += 256u)
            {
                const unsigned k_idx = idx >> 4;
                const unsigned v_sub = idx & 15u;
                S_head[static_cast<std::size_t>(k_idx) * 128u + c * 16 + v_sub] = s_stage[k_idx][v_sub];
            }
        }
        else
        {
            *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4u) = sv0;
            *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4u) = sv1;
        }
    }
    constexpr std::size_t kMaxBatchedGDNRestoreLayers = 64u;

    struct BatchedGDNRestoreArgs
    {
        BatchedGDNRestoreLayerEntry layers[kMaxBatchedGDNRestoreLayers];
        const int *device_row_index = nullptr;
        int layer_count = 0;
        int row_capacity = 0;
        int n_v_heads = 0;
        int conv_state_size = 0;
        GDNRecurrenceStateLayout state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous;
        const grouped_verifier::VerifierTreeMeta *tree_meta = nullptr;
    };
    static_assert(sizeof(BatchedGDNRestoreArgs) <= 2176u,
        "BatchedGDNRestoreArgs must remain compact inside __grid_constant__ parameter space");

    __device__ __forceinline__ float4 ldGlobalCsFloat4(const float4 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ void stGlobalCsFloat4(float4 *p, const float4 &v)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
        *p = v;
#endif
    }

    /**
     * @brief Batched 1-launch GDN restore fusing short-conv snapshot copy + compact recurrence replay
     *        across up to 64 GDN layers (36 layers = 72 -> 1 launch on Qwen3.8-Flash-Next, 0-ULP!).
     *
     * Grid layout:
     * - `blockIdx.y` in `[0, layer_count)`: layer index.
     * - `blockIdx.x` in `[0, n_v_heads * 8)`: recurrence `128 x 16` head slice (vectorized `float4`
     *   streaming loads/stores in `KeyMajorValueContiguous` and `ValueMajorKeyContiguous`).
     * - `blockIdx.x == n_v_heads * 8` (present only when `conv_state_size > 0`): vectorized `float4`
     *   short-conv state copy for layer `blockIdx.y` (exact bounds: `0 <= target_row < row_capacity`).
     */
    __global__ __launch_bounds__(256, 4)
    void cudaGroupedVerifierGDNRestoreBatchedKernel(
        const __grid_constant__ BatchedGDNRestoreArgs args)
    {
        const int layer_idx = static_cast<int>(blockIdx.y);
        if (layer_idx >= args.layer_count)
            return;
        const int target_row = *args.device_row_index;
        if (target_row < 0)
            return;

        const BatchedGDNRestoreLayerEntry &entry = args.layers[layer_idx];
        const int chunk = static_cast<int>(blockIdx.x);
        const int rec_chunks = args.n_v_heads * 8;
        const unsigned tid = threadIdx.x;

        if (chunk == rec_chunks)
        {
            if (target_row >= args.row_capacity || args.conv_state_size <= 0 ||
                !entry.conv_state || !entry.conv_snap)
                return;
            const std::size_t sz = static_cast<std::size_t>(args.conv_state_size);
            const float *src = entry.conv_snap + static_cast<std::size_t>(target_row) * sz;
            float *dst = entry.conv_state;
            if ((sz & 3u) == 0u &&
                ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) & 15u) == 0u)
            {
                const std::size_t sz4 = sz >> 2;
                const auto *s4 = reinterpret_cast<const float4 *>(src);
                auto *d4 = reinterpret_cast<float4 *>(dst);
                for (std::size_t i = tid; i < sz4; i += 256u)
                    d4[i] = s4[i];
            }
            else
            {
                for (std::size_t i = tid; i < sz; i += 256u)
                    dst[i] = src[i];
            }
            return;
        }
        if (chunk > rec_chunks)
            return;

        const int end_row = (target_row < args.row_capacity) ? target_row : (args.row_capacity - 1);
        const int h = chunk >> 3;
        const int c = chunk & 7;

        __shared__ float s_stage[128][17];
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const int vi0 = c * 16 + static_cast<int>(warp) * 2;
        const int vi1 = vi0 + 1;

        float *S_head = entry.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
        const bool aligned16 = (reinterpret_cast<std::uintptr_t>(S_head) & 15u) == 0u;
        float4 sv0, sv1;
        if (args.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
        {
            if (aligned16)
            {
#pragma unroll
                for (unsigned pass = 0u; pass < 2u; ++pass)
                {
                    const unsigned idx4 = pass * 256u + tid; // 0..511 (128 rows x 4 float4s)
                    const unsigned k_idx = idx4 >> 2;
                    const unsigned v4 = (idx4 & 3u) << 2;
                    const float4 fv = ldGlobalCsFloat4(
                        reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(k_idx) * 128u + c * 16u + v4));
                    s_stage[k_idx][v4 + 0u] = fv.x;
                    s_stage[k_idx][v4 + 1u] = fv.y;
                    s_stage[k_idx][v4 + 2u] = fv.z;
                    s_stage[k_idx][v4 + 3u] = fv.w;
                }
            }
            else
            {
                for (unsigned idx = tid; idx < 128u * 16u; idx += 256u)
                {
                    const unsigned k_idx = idx >> 4;
                    const unsigned v_sub = idx & 15u;
                    s_stage[k_idx][v_sub] = S_head[static_cast<std::size_t>(k_idx) * 128u + c * 16 + v_sub];
                }
            }
            __syncthreads();
            const unsigned v0 = warp * 2u;
            const unsigned v1 = v0 + 1u;
            const unsigned k0 = lane * 4u;
            sv0 = make_float4(s_stage[k0 + 0u][v0], s_stage[k0 + 1u][v0],
                              s_stage[k0 + 2u][v0], s_stage[k0 + 3u][v0]);
            sv1 = make_float4(s_stage[k0 + 0u][v1], s_stage[k0 + 1u][v1],
                              s_stage[k0 + 2u][v1], s_stage[k0 + 3u][v1]);
        }
        else
        {
            sv0 = ldGlobalCsFloat4(reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4u));
            sv1 = ldGlobalCsFloat4(reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4u));
        }

        const float *compact_deltas = entry.compact_deltas;
        const int n_v_heads = args.n_v_heads;
        if (args.tree_meta == nullptr)
        {
#pragma unroll 1
            for (int r = 0; r <= end_row; ++r)
            {
                const float *d_row = compact_deltas +
                    (static_cast<std::size_t>(r) * n_v_heads + h) * kCompactRecurrenceDeltaFloatsPerHead;
                const float decay = d_row[256];
                const float4 kv4 = *reinterpret_cast<const float4 *>(d_row + lane * 4u);
                const float delta0 = d_row[128 + vi0];
                const float delta1 = d_row[128 + vi1];
                sv0.x = fmaf(kv4.x, delta0, __fmul_rn(sv0.x, decay));
                sv0.y = fmaf(kv4.y, delta0, __fmul_rn(sv0.y, decay));
                sv0.z = fmaf(kv4.z, delta0, __fmul_rn(sv0.z, decay));
                sv0.w = fmaf(kv4.w, delta0, __fmul_rn(sv0.w, decay));
                sv1.x = fmaf(kv4.x, delta1, __fmul_rn(sv1.x, decay));
                sv1.y = fmaf(kv4.y, delta1, __fmul_rn(sv1.y, decay));
                sv1.z = fmaf(kv4.z, delta1, __fmul_rn(sv1.z, decay));
                sv1.w = fmaf(kv4.w, delta1, __fmul_rn(sv1.w, decay));
            }
        }
        else
        {
            uint64_t packed_path = 0u;
            int plen = 0;
            for (int cur = end_row; cur >= 0 && plen < kMaxVerifierRows; ++plen)
            {
                packed_path = (packed_path << 4) | (static_cast<uint64_t>(cur) & 0xFu);
                cur = static_cast<int>(args.tree_meta->parent_row[cur]);
            }
#pragma unroll 1
            for (int step = 0; step < plen; ++step)
            {
                const int r = static_cast<int>(packed_path & 0xFu);
                packed_path >>= 4;
                const float *d_row = compact_deltas +
                    (static_cast<std::size_t>(r) * n_v_heads + h) * kCompactRecurrenceDeltaFloatsPerHead;
                const float decay = d_row[256];
                const float4 kv4 = *reinterpret_cast<const float4 *>(d_row + lane * 4u);
                const float delta0 = d_row[128 + vi0];
                const float delta1 = d_row[128 + vi1];
                sv0.x = fmaf(kv4.x, delta0, __fmul_rn(sv0.x, decay));
                sv0.y = fmaf(kv4.y, delta0, __fmul_rn(sv0.y, decay));
                sv0.z = fmaf(kv4.z, delta0, __fmul_rn(sv0.z, decay));
                sv0.w = fmaf(kv4.w, delta0, __fmul_rn(sv0.w, decay));
                sv1.x = fmaf(kv4.x, delta1, __fmul_rn(sv1.x, decay));
                sv1.y = fmaf(kv4.y, delta1, __fmul_rn(sv1.y, decay));
                sv1.z = fmaf(kv4.z, delta1, __fmul_rn(sv1.z, decay));
                sv1.w = fmaf(kv4.w, delta1, __fmul_rn(sv1.w, decay));
            }
        }

        if (args.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
        {
            __syncthreads();
            const unsigned v0 = warp * 2u;
            const unsigned v1 = v0 + 1u;
            const unsigned k0 = lane * 4u;
            s_stage[k0 + 0u][v0] = sv0.x;
            s_stage[k0 + 1u][v0] = sv0.y;
            s_stage[k0 + 2u][v0] = sv0.z;
            s_stage[k0 + 3u][v0] = sv0.w;
            s_stage[k0 + 0u][v1] = sv1.x;
            s_stage[k0 + 1u][v1] = sv1.y;
            s_stage[k0 + 2u][v1] = sv1.z;
            s_stage[k0 + 3u][v1] = sv1.w;
            __syncthreads();
            if (aligned16)
            {
#pragma unroll
                for (unsigned pass = 0u; pass < 2u; ++pass)
                {
                    const unsigned idx4 = pass * 256u + tid;
                    const unsigned k_idx = idx4 >> 2;
                    const unsigned v4 = (idx4 & 3u) << 2;
                    const float4 fv = make_float4(
                        s_stage[k_idx][v4 + 0u], s_stage[k_idx][v4 + 1u],
                        s_stage[k_idx][v4 + 2u], s_stage[k_idx][v4 + 3u]);
                    stGlobalCsFloat4(
                        reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(k_idx) * 128u + c * 16u + v4),
                        fv);
                }
            }
            else
            {
                for (unsigned idx = tid; idx < 128u * 16u; idx += 256u)
                {
                    const unsigned k_idx = idx >> 4;
                    const unsigned v_sub = idx & 15u;
                    S_head[static_cast<std::size_t>(k_idx) * 128u + c * 16 + v_sub] = s_stage[k_idx][v_sub];
                }
            }
        }
        else
        {
            stGlobalCsFloat4(reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4u), sv0);
            stGlobalCsFloat4(reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4u), sv1);
        }
    }
} // namespace

bool launchCUDAGroupedVerifierGDNRestoreRecurrenceCompact(
    float *recurrence_state,
    const float *compact_deltas,
    const int *device_row_index,
    int row_capacity,
    int n_v_heads,
    int device_ordinal,
    void *stream,
    GDNRecurrenceStateLayout state_layout,
    const grouped_verifier::VerifierTreeMeta *tree_meta)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!recurrence_state || !compact_deltas || !device_row_index ||
        row_capacity <= 0 || n_v_heads <= 0 || device_ordinal < 0 ||
        !native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        return false;
    if (cudaSetDevice(device_ordinal) != cudaSuccess) return false;
    cudaGroupedVerifierGDNRestoreRecurrenceCompactKernel<<<static_cast<unsigned>(n_v_heads) * 8u, 256u, 0, native>>>(
        recurrence_state, compact_deltas, device_row_index, -1, row_capacity, n_v_heads, state_layout, tree_meta);
    return cudaGetLastError() == cudaSuccess;
}

bool launchCUDAGroupedVerifierGDNRestoreRecurrenceCompactHostRow(
    float *recurrence_state,
    const float *compact_deltas,
    int host_row_index,
    int row_capacity,
    int n_v_heads,
    int device_ordinal,
    void *stream,
    GDNRecurrenceStateLayout state_layout,
    const grouped_verifier::VerifierTreeMeta *tree_meta)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!recurrence_state || !compact_deltas ||
        row_capacity <= 0 || n_v_heads <= 0 || device_ordinal < 0 ||
        !native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        return false;
    if (host_row_index < 0) return true;
    if (cudaSetDevice(device_ordinal) != cudaSuccess) return false;
    cudaGroupedVerifierGDNRestoreRecurrenceCompactKernel<<<static_cast<unsigned>(n_v_heads) * 8u, 256u, 0, native>>>(
        recurrence_state, compact_deltas, nullptr, host_row_index, row_capacity, n_v_heads, state_layout, tree_meta);
    return cudaGetLastError() == cudaSuccess;
}

bool launchCUDAGroupedVerifierGDNRestoreBatched(
    const BatchedGDNRestoreLayerEntry *layers,
    std::size_t layer_count,
    const int *device_row_index,
    int row_capacity,
    int n_v_heads,
    int conv_state_size,
    int device_ordinal,
    void *stream,
    GDNRecurrenceStateLayout state_layout,
    const grouped_verifier::VerifierTreeMeta *tree_meta)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!layers || layer_count == 0u || !device_row_index ||
        row_capacity <= 0 || n_v_heads <= 0 || conv_state_size < 0 || device_ordinal < 0 ||
        !native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        return false;
    for (std::size_t i = 0u; i < layer_count; ++i)
    {
        if (!layers[i].recurrence_state || !layers[i].compact_deltas)
            return false;
        if (conv_state_size > 0 && (!layers[i].conv_state || !layers[i].conv_snap))
            return false;
    }
    if (cudaSetDevice(device_ordinal) != cudaSuccess)
        return false;

    const unsigned grid_x = static_cast<unsigned>(n_v_heads) * 8u + (conv_state_size > 0 ? 1u : 0u);
    for (std::size_t offset = 0u; offset < layer_count; offset += kMaxBatchedGDNRestoreLayers)
    {
        const std::size_t chunk = (layer_count - offset < kMaxBatchedGDNRestoreLayers)
            ? (layer_count - offset)
            : kMaxBatchedGDNRestoreLayers;
        BatchedGDNRestoreArgs args{};
        for (std::size_t i = 0u; i < chunk; ++i)
            args.layers[i] = layers[offset + i];
        args.device_row_index = device_row_index;
        args.layer_count = static_cast<int>(chunk);
        args.row_capacity = row_capacity;
        args.n_v_heads = n_v_heads;
        args.conv_state_size = conv_state_size;
        args.state_layout = state_layout;
        args.tree_meta = tree_meta;
        cudaGroupedVerifierGDNRestoreBatchedKernel<<<dim3(grid_x, static_cast<unsigned>(chunk), 1u), 256u, 0, native>>>(args);
        if (cudaGetLastError() != cudaSuccess)
            return false;
    }
    return true;
}
} // namespace llaminar2::cuda::grouped_verifier_gdn
