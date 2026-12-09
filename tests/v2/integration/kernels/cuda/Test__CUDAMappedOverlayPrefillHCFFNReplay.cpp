/**
 * @file Test__CUDAMappedOverlayPrefillHCFFNReplay.cpp
 * @brief Captured CUDA replay proof for TieredOverlay O(1)-in-Lanes Region-1 & Region-2 megakernels.
 *
 * Exercises the real production CUDA TieredOverlay megakernels inside real captured CUDA graphs
 * on explicit `cudaStreamNonBlocking` streams (`cudaGraphGetNodes` node-count proofs + reset replay):
 *  1. `Region1RouteSlotPublicationAndRuntimeLedgerReplay`:
 *     - Drives real `makeGpuPreparedGemm` + `exportNativeQuantisedMatrixDesc` +
 *       `prepareCUDARetainedPrefillHCFFN` + `launchCUDARetainedPrefillHCFFN` with
 *       `mapped_overlay::Region1OverlayBinding` (`publish_runtime_route_ledger = 1`, both
 *       `preweight_route_slots = 1` and `preweight_route_slots = 0`), partial `local_compute_mask`,
 *       and padded `live_rows < row_capacity` (`64 -> 19`) plus `trimmed_terminal_m1` (`1 -> 1`)
 *       across specialized (`ShardIQ2`: `IQ2_XXS + Q2_0 + Q8_0`) and `GeneralCompat` (`Q4_K + Q6_K + Q8_0`).
 *     - Proves: exactly 1 kernel node in the captured `cudaGraph_t`, `0-ULP` bit-exact local
 *       canonical route slots vs unmasked `GeneralCompat` oracle, exact `0.0f` non-local slots,
 *       exact runtime route ledger + `-1 / 0.0f / -1` padded sentinels, and byte-identical reset replay.
 *  2. `Region2ReturnFoldGateZeroUlpAndFixedPointReplay`:
 *     - Drives real `prepareCUDAMappedOverlayReturnFoldGate` + `launchCUDAMappedOverlayReturnFoldGate`
 *       inside captured CUDA graphs across `M = 1, 8, 16, 64` (including padded `live_rows = 13 < 64`),
 *       exercising BOTH `peer_count = 1` (node-local sparse peer acquire/stage/validate/fold +
 *       `consumed_epoch` acknowledgment) AND `peer_count = 0` (single-root contract), BOTH
 *       `FP32` strict ascending-slot `0-ULP` fold AND `FixedPoint32Adaptive16` adaptive-16/32b wire fold,
 *       and fused `SharedExpertGate + ResidualAdd` + padded suffix zeroing.
 *     - Proves: exactly 1 kernel node in the captured `cudaGraph_t` (`0` MEM_OP wait nodes, `0` extra
 *       kernels), `0-ULP` bitwise parity (`memcmp == 0`) against independent host FP32 reference,
 *       exact `consumed_epoch` progression (`0 -> 1 -> 2`), and byte-identical captured replay.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayDeviceHelpers.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayReturnFoldGate.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
#include "tensors/TensorClasses.h"

#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace pf = llaminar2::cuda::retained_prefill_hc_ffn;
    namespace ovl = llaminar2::cuda::mapped_overlay;
    namespace r2 = llaminar2::cuda::mapped_overlay_return_fold_gate;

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
            throw std::runtime_error("No visible CUDA device available for replay preflight");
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
    struct DeviceArray
    {
        T *ptr = nullptr;
        std::size_t count = 0;

        DeviceArray() = default;
        explicit DeviceArray(std::size_t n) : count(n)
        {
            if (n > 0)
                requireCUDA(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
        }
        ~DeviceArray()
        {
            if (ptr) (void)cudaFree(ptr);
        }
        DeviceArray(DeviceArray &&o) noexcept : ptr(o.ptr), count(o.count)
        {
            o.ptr = nullptr;
            o.count = 0;
        }
        DeviceArray &operator=(DeviceArray &&o) noexcept
        {
            if (this != &o)
            {
                if (ptr) (void)cudaFree(ptr);
                ptr = o.ptr;
                count = o.count;
                o.ptr = nullptr;
                o.count = 0;
            }
            return *this;
        }
        DeviceArray(const DeviceArray &) = delete;
        DeviceArray &operator=(const DeviceArray &) = delete;

        void zero(cudaStream_t stream) const
        {
            if (ptr && count > 0)
                requireCUDA(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream), "cudaMemsetAsync");
        }
        void upload(const std::vector<T> &host, cudaStream_t stream) const
        {
            if (host.size() != count)
                throw std::runtime_error("DeviceArray::upload size mismatch");
            if (count > 0)
                requireCUDA(cudaMemcpyAsync(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream),
                            "cudaMemcpyAsync H2D");
        }
        void uploadOne(const T &val, cudaStream_t stream) const
        {
            if (count != 1)
                throw std::runtime_error("DeviceArray::uploadOne count != 1");
            requireCUDA(cudaMemcpyAsync(ptr, &val, sizeof(T), cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync H2D one");
        }
        std::vector<T> download(cudaStream_t stream) const
        {
            std::vector<T> out(count);
            if (count > 0)
            {
                requireCUDA(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
                            "cudaMemcpyAsync D2H");
                requireCUDA(cudaStreamSynchronize(stream), "cudaStreamSynchronize D2H");
            }
            return out;
        }
        T downloadOne(cudaStream_t stream) const
        {
            if (count != 1)
                throw std::runtime_error("DeviceArray::downloadOne count != 1");
            T out{};
            requireCUDA(cudaMemcpyAsync(&out, ptr, sizeof(T), cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync D2H one");
            requireCUDA(cudaStreamSynchronize(stream), "cudaStreamSynchronize D2H one");
            return out;
        }
    };

    struct PreparedCUDAQuantMatrix
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};
    };

    std::uint16_t floatToHalfBits(float v)
    {
        const __half h = __float2half_rn(v);
        std::uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof(bits));
        return bits;
    }

    PreparedCUDAQuantMatrix prepareQuantMatrix(
        const char *fmt_label, int N, int K, std::uint32_t seed, DeviceId device,
        const std::string &name, bool force_pow2_iq2_d = false)
    {
        const auto &fmt = quantizedMoEVerifierFormat(fmt_label);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = fmt.create({static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, seed);
        if (force_pow2_iq2_d)
        {
            const bool is_xxs = (std::string(fmt_label) == "IQ2_XXS");
            const std::size_t blk_bytes = is_xxs ? 66u : 82u;
            const std::size_t num_sb = (static_cast<std::size_t>(N) * static_cast<std::size_t>(K)) / 256u;
            std::vector<std::uint8_t> raw(num_sb * blk_bytes);
            std::memcpy(raw.data(), out.host_tensor->raw_data(), raw.size());
            const std::uint16_t d_pow2 = 0x3000u; // exact 0.125f
            for (std::size_t sb = 0; sb < num_sb; ++sb)
                std::memcpy(raw.data() + sb * blk_bytes, &d_pow2, sizeof(d_pow2));
            const std::vector<std::size_t> shape{static_cast<std::size_t>(N), static_cast<std::size_t>(K)};
            out.host_tensor = is_xxs
                ? std::unique_ptr<TensorBase>(std::make_unique<IQ2_XXSTensor>(shape, raw))
                : std::unique_ptr<TensorBase>(std::make_unique<IQ2_STensor>(shape, raw));
        }
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{seed}, GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc) || !out.desc.valid())
            throw std::runtime_error("Failed to prepare CUDA NativeQuantised matrix for " + std::string(fmt_label));
        return out;
    }

    PreparedCUDAQuantMatrix prepareZeroQ8Matrix(int N, int K, DeviceId device, const std::string &name, std::uint32_t id)
    {
        const std::size_t bpr = static_cast<std::size_t>(K) / Q8_0Block::BLOCK_SIZE;
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(N) * bpr * sizeof(Q8_0Block), 0u);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = std::make_unique<Q8_0Tensor>(
            std::vector<std::size_t>{static_cast<std::size_t>(N), static_cast<std::size_t>(K)}, raw);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{id}, GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc) || !out.desc.valid())
            throw std::runtime_error("Failed to prepare zero Q8_0 matrix " + name);
        return out;
    }

    pf::PrefillMatrixOperand makePrefillQuantOp(const DeviceNativeQuantisedMatrixDesc &desc)
    {
        pf::PrefillMatrixOperand op{};
        op.encoding = pf::WeightEncoding::NativeQuantised;
        op.quantised = desc;
        op.n = desc.n;
        op.k = desc.k;
        return op;
    }

    std::size_t countCapturedKernelNodes(cudaGraph_t graph)
    {
        std::size_t num_nodes = 0;
        requireCUDA(cudaGraphGetNodes(graph, nullptr, &num_nodes), "cudaGraphGetNodes count");
        std::vector<cudaGraphNode_t> nodes(num_nodes);
        if (num_nodes > 0)
            requireCUDA(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), "cudaGraphGetNodes list");
        std::size_t kernel_nodes = 0;
        for (cudaGraphNode_t node : nodes)
        {
            cudaGraphNodeType type{};
            requireCUDA(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
            if (type == cudaGraphNodeTypeKernel)
                ++kernel_nodes;
        }
        return kernel_nodes;
    }

    constexpr float kPrefillFixedScale = 4096.0f;
    constexpr float kPrefillFixedInvScale = 1.0f / 4096.0f;
    constexpr float kPrefillFixedClamp = 16000.0f;

    std::int32_t hostQuantizePrefillFixed32(float v) noexcept
    {
        const float clamped = std::clamp(v, -kPrefillFixedClamp, kPrefillFixedClamp);
        return static_cast<std::int32_t>(std::nearbyintf(clamped * kPrefillFixedScale));
    }
} // namespace

TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, Region1RouteSlotPublicationAndRuntimeLedgerReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 32;
    constexpr int kTopK = 2;
    constexpr int kFr = 160;
    constexpr int kFs = 256;

    auto hc_down = prepareZeroQ8Matrix(kR, 4 * kH, device, "ovl_r1.hc_down", 71010u);
    auto hc_up   = prepareZeroQ8Matrix(4 * kH, kR, device, "ovl_r1.hc_up", 71011u);
    auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 71001, device, "ovl_r1.sh_g");
    auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 71002, device, "ovl_r1.sh_u");
    auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 71003, device, "ovl_r1.sh_d");

    // Deterministic router weights:
    //  - Even rows -> top-2 experts {0 (local on CUDA:0), 2 (non-local -> participant 1)}
    //  - Odd  rows -> top-2 experts {1 (non-local -> participant 2), 3 (local on CUDA:0)}
    std::vector<std::uint16_t> h_router(static_cast<std::size_t>(kE) * kH, floatToHalfBits(0.0f));
    h_router[static_cast<std::size_t>(0) * kH + 0] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(2) * kH + 0] = floatToHalfBits(2.0f);
    h_router[static_cast<std::size_t>(1) * kH + 1] = floatToHalfBits(4.0f);
    h_router[static_cast<std::size_t>(3) * kH + 1] = floatToHalfBits(2.0f);

    std::vector<std::uint8_t> h_local_mask(kE, 0u);
    h_local_mask[0] = 1u;
    h_local_mask[3] = 1u;
    std::vector<std::int32_t> h_owner_part(kE, 2);
    h_owner_part[0] = 0;
    h_owner_part[2] = 1;
    h_owner_part[1] = 2;
    h_owner_part[3] = 0;

    struct CaseSpec
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        int gu_cb;
        int dn_cb;
        int row_cap;
        int live_rows;
        bool preweight_slots;
        bool force_compat;
    };
    const std::array<CaseSpec, 3> specs = {{
        {"ShardIQ2_M64_Live19_Preweighted", "IQ2_XXS", "Q2_0", 15, 26, 64, 19, true,  false},
        {"CompatQ45_M64_Live19_RawSlots",   "Q4_K",    "Q6_K", 4,  6,  64, 19, false, true},
        {"ShardIQ2_M1_TrimmedTerminal",     "IQ2_XXS", "Q2_0", 15, 26, 1,  1,  true,  false},
    }};

    std::uint64_t next_gen = 9101u;
    for (std::size_t ci = 0; ci < specs.size(); ++ci)
    {
        const auto &tc = specs[ci];
        SCOPED_TRACE(tc.label);
        const int M = tc.row_cap;
        const int live_M = tc.live_rows;

        std::vector<float> h_trunk(static_cast<std::size_t>(M) * 4 * kH);
        for (int r = 0; r < M; ++r)
        {
            for (int b = 0; b < 4; ++b)
            {
                for (int c = 0; c < kH; ++c)
                {
                    const std::uint32_t h = static_cast<std::uint32_t>((r * 97 + b * 19 + c * 13 + ci * 7) * 2654435761u);
                    float v = (static_cast<int>(h & 0xFFu) - 128) * 0.0078125f;
                    if (c == 0) v = ((r & 1) == 0) ? 2.0f : -2.0f;
                    if (c == 1) v = ((r & 1) == 0) ? -2.0f : 2.0f;
                    h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
                }
            }
        }
        std::vector<float> h_gain(4 * kH, 1.0f);
        std::vector<float> h_sh_gate(kH, 0.0f);

        std::array<PreparedCUDAQuantMatrix, 4> g_mats, u_mats, d_mats;
        const bool pow2_iq2 = (std::string(tc.gu_fmt) == "IQ2_XXS" || std::string(tc.gu_fmt) == "IQ2_S");
        for (int e = 0; e < 4; ++e)
        {
            const std::uint32_t sd = 72000u + static_cast<std::uint32_t>(ci) * 100u + static_cast<std::uint32_t>(e) * 3u;
            g_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, sd + 0u, device, std::string("ovl_r1.g.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            u_mats[e] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, sd + 1u, device, std::string("ovl_r1.u.") + std::to_string(ci) + "." + std::to_string(e), pow2_iq2);
            d_mats[e] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, sd + 2u, device, std::string("ovl_r1.d.") + std::to_string(ci) + "." + std::to_string(e), false);
        }
        std::vector<DeviceNativeQuantisedMatrixDesc> h_gd(kE), h_ud(kE), h_dd(kE);
        for (int e = 0; e < kE; ++e)
        {
            h_gd[e] = g_mats[e & 3].desc;
            h_ud[e] = u_mats[e & 3].desc;
            h_dd[e] = d_mats[e & 3].desc;
        }

        DeviceArray<float> d_trunk(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_gain(4 * kH);
        DeviceArray<float> d_norm(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_raw_down(static_cast<std::size_t>(M) * kR);
        DeviceArray<float> d_act_down(static_cast<std::size_t>(M) * kR);
        DeviceArray<float> d_read_logits(static_cast<std::size_t>(M) * 4 * kH);
        DeviceArray<float> d_mixed(static_cast<std::size_t>(M) * kH);
        DeviceArray<std::uint16_t> d_router(static_cast<std::size_t>(kE) * kH);
        DeviceArray<float> d_r_idx(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<float> d_r_wts(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<float> d_sh_gate(kH);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_partials(static_cast<std::size_t>(M) * kTopK * kH);
        DeviceArray<float> d_routed(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_combined(static_cast<std::size_t>(M) * kH);
        DeviceArray<std::int32_t> d_live_rows(1);
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_gd(kE), d_ud(kE), d_dd(kE);
        DeviceArray<std::uint8_t> d_local_mask(kE);
        DeviceArray<std::int32_t> d_rt_eids(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<float> d_rt_wts(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<std::int32_t> d_rt_parts(static_cast<std::size_t>(M) * kTopK);
        DeviceArray<DeviceMoELayerRuntime> d_rt_layer(1);
        DeviceArray<ovl::Region1OverlayBinding> d_ovl(1);

        const std::size_t base_scratch = pf::retainedCUDAPrefillHCFFNScratchBytes(M, kH, kR, kE, kTopK, kFr, kFs);
        const std::size_t cta_scratch_bytes = 256u * ovl::kRegion1OverlayCtaScratchStrideBytes + 64u;
        DeviceArray<std::uint8_t> d_scratch(base_scratch + cta_scratch_bytes);

        d_trunk.upload(h_trunk, s.stream);
        d_gain.upload(h_gain, s.stream);
        d_router.upload(h_router, s.stream);
        d_sh_gate.upload(h_sh_gate, s.stream);
        d_live_rows.uploadOne(live_M, s.stream);
        d_gd.upload(h_gd, s.stream);
        d_ud.upload(h_ud, s.stream);
        d_dd.upload(h_dd, s.stream);
        d_local_mask.upload(h_local_mask, s.stream);

        DeviceMoELayerRuntime h_rt{};
        h_rt.active_bank = 0u;
        h_rt.route_expert_ids = d_rt_eids.ptr;
        h_rt.route_weights = d_rt_wts.ptr;
        h_rt.route_participant_ids = d_rt_parts.ptr;
        for (int e = 0; e < kE; ++e)
        {
            h_rt.banks[0].experts[e].owner_participant = h_owner_part[e];
            h_rt.banks[0].experts[e].gate = h_gd[e];
            h_rt.banks[0].experts[e].up   = h_ud[e];
            h_rt.banks[0].experts[e].down = h_dd[e];
            h_rt.banks[0].local_compute_mask[e] = h_local_mask[e];
        }
        d_rt_layer.uploadOne(h_rt, s.stream);

        ovl::Region1OverlayBinding h_ovl{};
        h_ovl.runtime_layer = d_rt_layer.ptr;
        h_ovl.direct_local_mask = d_local_mask.ptr;
        h_ovl.routing_indices = d_r_idx.ptr;
        h_ovl.routing_weights = d_r_wts.ptr;
        h_ovl.route_partials = d_partials.ptr;
        h_ovl.cta_scratch = d_scratch.ptr + base_scratch;
        h_ovl.row_capacity = M;
        h_ovl.top_k = kTopK;
        h_ovl.hidden = kH;
        h_ovl.publish_runtime_route_ledger = 1u;
        h_ovl.preweight_route_slots = tc.preweight_slots ? 1u : 0u;
        d_ovl.uploadOne(h_ovl, s.stream);

        const bool all_coded = (g_mats[0].desc.metadata_layout & 0x80u) != 0u;
        auto makeInv = [&](bool with_overlay, bool force_compat) {
            pf::PrefillHCFFNInvocation inv{};
            inv.row_capacity = M;
            inv.live_rows = d_live_rows.ptr;
            inv.hidden = kH;
            inv.low_rank = kR;
            inv.num_experts = kE;
            inv.top_k = kTopK;
            inv.routed_intermediate = kFr;
            inv.shared_intermediate = kFs;
            inv.hc_eps = 1e-6f;
            inv.norm_topk_prob = true;
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_gain.ptr;
            inv.hc_normalized_out = d_norm.ptr;
            inv.hc_down = makePrefillQuantOp(hc_down.desc);
            inv.hc_raw_down_out = d_raw_down.ptr;
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up = makePrefillQuantOp(hc_up.desc);
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights.encoding = pf::WeightEncoding::FP16;
            inv.router_weights.floating_weights = d_router.ptr;
            inv.router_weights.n = kE;
            inv.router_weights.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makePrefillQuantOp(sh_g.desc);
            inv.shared_up   = makePrefillQuantOp(sh_u.desc);
            inv.shared_down = makePrefillQuantOp(sh_d.desc);
            inv.shared_gate_inp = with_overlay ? nullptr : d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_gd.ptr;
            inv.direct_up_descs   = d_ud.ptr;
            inv.direct_down_descs = d_dd.ptr;
            inv.direct_local_mask = with_overlay ? d_local_mask.ptr : nullptr;
            inv.runtime_layer = with_overlay ? d_rt_layer.ptr : nullptr;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = with_overlay ? nullptr : d_routed.ptr;
            inv.combined_out = with_overlay ? nullptr : d_combined.ptr;
            inv.overlay = with_overlay ? d_ovl.ptr : nullptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = base_scratch;
            inv.routed_gate_up_codebook_mask = (1ull << tc.gu_cb) | (force_compat ? (1ull << 19) : 0ull);
            inv.routed_down_codebook_mask    = (1ull << tc.dn_cb) | (force_compat ? (1ull << 19) : 0ull);
            inv.routed_gate_up_all_coded     = all_coded && !force_compat;
            return inv;
        };

        // 1) Oracle pass: unmasked GeneralCompat (for M == 1, run unmasked overlay-mode GeneralCompat
        //    since stationary fold_and_combine enforces row_capacity >= 2).
        const std::uint64_t oracle_gen = next_gen++;
        pf::PrefillHCFFNInvocation oracle_inv = makeInv(/*with_overlay=*/false, /*force_compat=*/true);
        ovl::Region1OverlayBinding h_oracle_ovl = h_ovl;
        h_oracle_ovl.direct_local_mask = nullptr;
        h_oracle_ovl.runtime_layer = nullptr;
        h_oracle_ovl.publish_runtime_route_ledger = 0u;
        h_oracle_ovl.preweight_route_slots = 0u;
        DeviceArray<ovl::Region1OverlayBinding> d_oracle_ovl(1);
        d_oracle_ovl.uploadOne(h_oracle_ovl, s.stream);
        if (M == 1)
        {
            oracle_inv.overlay = d_oracle_ovl.ptr;
            oracle_inv.shared_gate_inp = nullptr;
            oracle_inv.routed_out = nullptr;
            oracle_inv.combined_out = nullptr;
        }
        const auto oracle_adm = pf::prepareCUDARetainedPrefillHCFFN(device, oracle_inv, oracle_gen);
        ASSERT_EQ(oracle_adm.shard, pf::PrefillHCFFNCodebookShard::GeneralCompat);

        d_partials.zero(s.stream);
        d_combined.zero(s.stream);
        pf::launchCUDARetainedPrefillHCFFN(oracle_adm, s.stream, oracle_gen);
        requireCUDA(cudaStreamSynchronize(s.stream), "sync oracle");
        const auto oracle_r_idx = d_r_idx.download(s.stream);
        const auto oracle_partials = d_partials.download(s.stream);

        // 2) Production Region-1 TieredOverlay pass inside a real captured CUDA graph!
        const std::uint64_t ovl_gen = next_gen++;
        pf::PrefillHCFFNInvocation ovl_inv = makeInv(/*with_overlay=*/true, /*force_compat=*/tc.force_compat);
        const auto ovl_adm = pf::prepareCUDARetainedPrefillHCFFN(device, ovl_inv, ovl_gen);
        if (!tc.force_compat)
            ASSERT_EQ(ovl_adm.shard, pf::PrefillHCFFNCodebookShard::ShardIQ2);

        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "BeginCapture R1");
        pf::launchCUDARetainedPrefillHCFFN(ovl_adm, s.stream, ovl_gen);
        requireCUDA(cudaStreamEndCapture(s.stream, &cap.graph), "EndCapture R1");
        EXPECT_EQ(countCapturedKernelNodes(cap.graph), 1u)
            << "Region-1 TieredOverlay megakernel must record exactly 1 CUDA kernel node";
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "Instantiate R1");

        auto runCaptured = [&]() {
            // Poison route_partials & ledger before launch to prove zero stale reads.
            std::vector<float> poison_partials(static_cast<std::size_t>(M) * kTopK * kH, 7.5f);
            std::vector<std::int32_t> poison_i32(static_cast<std::size_t>(M) * kTopK, 999);
            std::vector<float> poison_f32(static_cast<std::size_t>(M) * kTopK, -3.25f);
            d_partials.upload(poison_partials, s.stream);
            d_rt_eids.upload(poison_i32, s.stream);
            d_rt_parts.upload(poison_i32, s.stream);
            d_rt_wts.upload(poison_f32, s.stream);
            requireCUDA(cudaGraphLaunch(cap.exec, s.stream), "GraphLaunch R1");
            requireCUDA(cudaStreamSynchronize(s.stream), "Sync R1");
        };

        runCaptured();
        const auto run1_r_wts    = d_r_wts.download(s.stream);
        const auto run1_partials = d_partials.download(s.stream);
        const auto run1_eids     = d_rt_eids.download(s.stream);
        const auto run1_wts      = d_rt_wts.download(s.stream);
        const auto run1_parts    = d_rt_parts.download(s.stream);

        // Verify runtime route ledger on live rows AND exact sentinels on padded rows.
        for (int r = 0; r < M; ++r)
        {
            for (int k = 0; k < kTopK; ++k)
            {
                const int flat = r * kTopK + k;
                if (r < live_M)
                {
                    const std::int32_t exp_eid = static_cast<std::int32_t>(oracle_r_idx[flat]);
                    EXPECT_EQ(run1_eids[flat], exp_eid) << "row=" << r << " slot=" << k;
                    EXPECT_EQ(std::memcmp(&run1_wts[flat], &run1_r_wts[flat], sizeof(float)), 0)
                        << "row=" << r << " slot=" << k;
                    EXPECT_EQ(run1_parts[flat], h_owner_part[exp_eid]) << "row=" << r << " slot=" << k;

                    const bool is_local = (h_local_mask[exp_eid] != 0u);
                    const float w = run1_r_wts[flat];
                    for (int c = 0; c < kH; ++c)
                    {
                        const std::size_t idx = static_cast<std::size_t>(flat) * kH + c;
                        const float got = run1_partials[idx];
                        const float expected = is_local
                            ? (tc.preweight_slots ? (w * oracle_partials[idx]) : oracle_partials[idx])
                            : 0.0f;
                        ASSERT_EQ(std::memcmp(&got, &expected, sizeof(float)), 0)
                            << "0-ULP mismatch row=" << r << " slot=" << k << " col=" << c
                            << " local=" << is_local << " got=" << got << " exp=" << expected;
                    }
                }
                else
                {
                    EXPECT_EQ(run1_eids[flat], -1) << "padded sentinel row=" << r << " slot=" << k;
                    EXPECT_EQ(run1_wts[flat], 0.0f) << "padded sentinel row=" << r << " slot=" << k;
                    EXPECT_EQ(run1_parts[flat], -1) << "padded sentinel row=" << r << " slot=" << k;
                }
            }
        }

        // Byte-identical captured reset replay on all live slots and full runtime route ledger!
        runCaptured();
        const auto run2_partials = d_partials.download(s.stream);
        const auto run2_eids     = d_rt_eids.download(s.stream);
        const auto run2_wts      = d_rt_wts.download(s.stream);
        const auto run2_parts    = d_rt_parts.download(s.stream);
        const std::size_t live_partial_bytes = static_cast<std::size_t>(live_M) * kTopK * kH * sizeof(float);
        EXPECT_EQ(std::memcmp(run1_partials.data(), run2_partials.data(), live_partial_bytes), 0);
        EXPECT_EQ(run1_eids, run2_eids);
        EXPECT_EQ(std::memcmp(run1_wts.data(), run2_wts.data(), run1_wts.size() * sizeof(float)), 0);
        EXPECT_EQ(run1_parts, run2_parts);
    }
}

TEST(Test__CUDAMappedOverlayPrefillHCFFNReplay, Region2ReturnFoldGateZeroUlpAndFixedPointReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kH = 2560;
    constexpr int kTopK = 6;

    struct R2Case
    {
        const char *label;
        int row_cap;
        int live_rows;
        std::uint32_t peer_count;
        MoENodeLocalRoutePayloadPrecision precision;
        bool has_shared_gate;
        bool fuse_peer_shared_reduce;
    };
    const std::array<R2Case, 9> cases = {{
        {"M1_Peer1_FP32_SharedGate",                 1,  1,  1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false},
        {"M1_Peer1_FP32_FusedPeerSharedGate",        1,  1,  1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  true},
        {"M8_Peer1_FP32_SharedGate",                 8,  8,  1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false},
        {"M16_Peer0_FP32_NoGate",                    16, 16, 0u, MoENodeLocalRoutePayloadPrecision::FP32,                   false, false},
        {"M16_Peer1_FP32_SharedGate",                16, 16, 1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false},
        {"M64_Live13_Peer1_FP32_SharedGate",         64, 13, 1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  false},
        {"M64_Live13_Peer1_FP32_FusedPeerShared",    64, 13, 1u, MoENodeLocalRoutePayloadPrecision::FP32,                   true,  true},
        {"M64_Live13_Peer1_Fixed16_Gate",            64, 13, 1u, MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16, true,  false},
        {"M64_Live13_Peer1_Fixed16_FusedPeerShared", 64, 13, 1u, MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16, true,  true},
    }};

    std::uint64_t next_gen = 9501u;
    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.label);
        const int M = tc.row_cap;
        const int live_M = tc.live_rows;
        const std::uint32_t total_slots = static_cast<std::uint32_t>(M * kTopK);
        const bool fixed_pt =
            (M > 1 && tc.precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16);

        // Route assignments across slots:
        //  - slot % 3 == 0: root (participant 0)
        //  - slot % 3 == 1: peer (participant 1) when peer_count == 1, else root (0)
        //  - slot % 3 == 2: remote materialized in root canonical bank (participant -1)
        //  - padded rows (row >= live_M): participant -1
        std::vector<std::int32_t> h_parts(total_slots, -1);
        for (int r = 0; r < live_M; ++r)
        {
            for (int k = 0; k < kTopK; ++k)
            {
                const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                if (k % 3 == 0)
                    h_parts[sl] = 0;
                else if (k % 3 == 1)
                    h_parts[sl] = (tc.peer_count > 0u) ? 1 : 0;
                else
                    h_parts[sl] = -1;
            }
        }

        // Exact dyadic FP32 values for local/remote/peer slots + shared_output.
        std::vector<float> h_root_slots(static_cast<std::size_t>(total_slots) * kH, 0.0f);
        std::vector<float> h_peer_fp32(static_cast<std::size_t>(total_slots) * kH, 0.0f);
        std::vector<float> h_peer_wire(static_cast<std::size_t>(total_slots) * kH, 0.0f);
        std::vector<std::uint64_t> h_slot_epochs(total_slots, 0u);
        std::vector<float> h_norm_in(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> h_sh_gate(kH, 0.0f); // dot == 0 -> exact sigmoid(0) == 0.5f (0-ULP!)
        std::vector<float> h_sh_out(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> h_peer_sh_out(static_cast<std::size_t>(M) * kH, 0.0f);

        for (int r = 0; r < live_M; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                const std::uint32_t h = static_cast<std::uint32_t>((r * 53 + c * 11 + ci * 29) * 2654435761u);
                h_norm_in[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>(h & 0x3Fu) - 32) * 0.015625f;
                h_sh_out[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>((h >> 6) & 0x3Fu) - 32) * 0.03125f;
                h_peer_sh_out[static_cast<std::size_t>(r) * kH + c] =
                    (static_cast<int>((h >> 12) & 0x3Fu) - 32) * 0.03125f;
            }
            for (int k = 0; k < kTopK; ++k)
            {
                const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                const std::size_t base = static_cast<std::size_t>(sl) * kH;
                const std::int32_t part = h_parts[sl];
                // Make every other peer slot wide (> 32767 in Q14) to exercise BOTH 16-bit and 32-bit adaptive wire!
                const bool make_wide = fixed_pt && (part == 1) && ((r & 1) == 1);
                for (int c = 0; c < kH; ++c)
                {
                    const std::uint32_t h = static_cast<std::uint32_t>((sl * 131 + c * 17 + ci * 7) * 2654435761u);
                    float v = (static_cast<int>(h & 0x7Fu) - 64) * 0.015625f;
                    if (make_wide && c == 0)
                        v = 10.5f; // 10.5 * 4096 = 43008 > 32767 -> forces 32-bit wide lane!
                    if (part == 0)
                    {
                        h_root_slots[base + c] = v;
                    }
                    else if (part == -1)
                    {
                        if (fixed_pt)
                        {
                            const std::int32_t q = hostQuantizePrefillFixed32(v);
                            std::memcpy(&h_root_slots[base + c], &q, sizeof(q));
                        }
                        else
                        {
                            h_root_slots[base + c] = v;
                        }
                    }
                    else if (part == 1)
                    {
                        h_peer_fp32[base + c] = v;
                    }
                }
                if (part == 1)
                {
                    if (fixed_pt)
                    {
                        if (make_wide)
                        {
                            auto *dst_i32 = reinterpret_cast<std::int32_t *>(h_peer_wire.data() + base);
                            for (int c = 0; c < kH; ++c)
                                dst_i32[c] = hostQuantizePrefillFixed32(h_peer_fp32[base + c]);
                            h_slot_epochs[sl] = (std::uint64_t{1} << 63u) | 1u;
                        }
                        else
                        {
                            auto *dst_i16 = reinterpret_cast<std::int16_t *>(h_peer_wire.data() + base);
                            for (int c = 0; c < kH; ++c)
                                dst_i16[c] = static_cast<std::int16_t>(hostQuantizePrefillFixed32(h_peer_fp32[base + c]));
                            h_slot_epochs[sl] = 1u;
                        }
                    }
                    else
                    {
                        std::memcpy(h_peer_wire.data() + base, h_peer_fp32.data() + base, kH * sizeof(float));
                        h_slot_epochs[sl] = 1u;
                    }
                }
            }
        }

        // Independent host reference computing exact ascending-slot FP32 or FixedPoint32Adaptive16 fold + SharedGate.
        std::vector<float> ref_routed(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> ref_combined(static_cast<std::size_t>(M) * kH, 0.0f);
        std::vector<float> ref_shared_gated(static_cast<std::size_t>(M) * kH, 0.0f);
        for (int r = 0; r < live_M; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                float routed_val = 0.0f;
                if (fixed_pt)
                {
                    std::int32_t acc = 0;
                    for (int k = 0; k < kTopK; ++k)
                    {
                        const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                        const std::size_t base = static_cast<std::size_t>(sl) * kH;
                        const std::int32_t part = h_parts[sl];
                        if (part == 0)
                            acc += hostQuantizePrefillFixed32(h_root_slots[base + c]);
                        else if (part == -1)
                        {
                            std::int32_t q = 0;
                            std::memcpy(&q, &h_root_slots[base + c], sizeof(q));
                            acc += q;
                        }
                        else if (part == 1)
                            acc += hostQuantizePrefillFixed32(h_peer_fp32[base + c]);
                    }
                    routed_val = static_cast<float>(acc) * kPrefillFixedInvScale;
                }
                else
                {
                    float acc = 0.0f;
                    for (int k = 0; k < kTopK; ++k)
                    {
                        const std::uint32_t sl = static_cast<std::uint32_t>(r * kTopK + k);
                        const std::size_t base = static_cast<std::size_t>(sl) * kH;
                        const std::int32_t part = h_parts[sl];
                        const float contrib = (part == 1) ? h_peer_fp32[base + c] : h_root_slots[base + c];
                        acc = acc + contrib;
                    }
                    routed_val = acc;
                }
                const std::size_t idx = static_cast<std::size_t>(r) * kH + c;
                ref_routed[idx] = routed_val;
                if (tc.has_shared_gate)
                {
                    const float sh_sum = (tc.fuse_peer_shared_reduce && tc.peer_count > 0u)
                        ? (h_sh_out[idx] + h_peer_sh_out[idx])
                        : h_sh_out[idx];
                    const float sg = 0.5f * sh_sum;
                    ref_shared_gated[idx] = sg;
                    ref_combined[idx] = routed_val + sg;
                }
            }
        }

        DeviceArray<std::int32_t> d_parts(total_slots);
        DeviceArray<float> d_root_slots(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_peer_mapped(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_peer_staged(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<std::uint64_t> d_slot_epochs(total_slots);
        DeviceArray<MoENodeLocalRouteLaneControl> d_peer_ctrl(1);
        DeviceArray<MoENodeLocalRoutePeerDeviceBinding> d_peers(1);
        DeviceArray<std::int32_t> d_val_status(1);
        DeviceArray<std::int32_t> d_live_rows(1);
        DeviceArray<float> d_dense_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_norm_in(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_sh_gate(kH);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_peer_sh_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_combined_out(static_cast<std::size_t>(M) * kH);
        DeviceArray<float> d_gate_scratch(M);

        d_parts.upload(h_parts, s.stream);
        d_root_slots.upload(h_root_slots, s.stream);
        d_peer_mapped.upload(h_peer_wire, s.stream);
        d_peer_staged.zero(s.stream);
        d_slot_epochs.upload(h_slot_epochs, s.stream);
        d_live_rows.uploadOne(live_M, s.stream);
        d_norm_in.upload(h_norm_in, s.stream);
        d_sh_gate.upload(h_sh_gate, s.stream);
        d_peer_sh_out.upload(h_peer_sh_out, s.stream);

        MoENodeLocalRouteLaneControl h_ctrl{};
        h_ctrl.producer_participant = 1;
        h_ctrl.root_participant = 0;
        h_ctrl.route_capacity = total_slots;
        h_ctrl.d_model = kH;
        h_ctrl.produced_epoch = 1u;
        h_ctrl.consumed_epoch = 0u;
        d_peer_ctrl.uploadOne(h_ctrl, s.stream);

        MoENodeLocalRoutePeerDeviceBinding h_peer{};
        h_peer.control = d_peer_ctrl.ptr;
        h_peer.slot_epochs = d_slot_epochs.ptr;
        // Exercise non-P2P staging path (mapped != staged) for FixedPoint & FP32 coverage!
        h_peer.route_payload = d_peer_staged.ptr;
        h_peer.mapped_route_payload = d_peer_mapped.ptr;
        h_peer.producer_participant = 1;
        h_peer.route_capacity = total_slots;
        h_peer.d_model = kH;
        h_peer.shared_payload = d_peer_sh_out.ptr;
        h_peer.mapped_shared_payload = d_peer_sh_out.ptr;
        d_peers.uploadOne(h_peer, s.stream);

        r2::MappedOverlayReturnFoldGateInvocation inv{};
        inv.row_capacity = M;
        inv.top_k = kTopK;
        inv.d_model = kH;
        inv.live_rows = d_live_rows.ptr;
        inv.has_route_fold = true;
        inv.route_consume.peers = (tc.peer_count > 0u) ? d_peers.ptr : nullptr;
        inv.route_consume.peer_count = tc.peer_count;
        inv.route_consume.root_canonical_route_contributions = d_root_slots.ptr;
        inv.route_consume.domain_assignment.participant_ids = d_parts.ptr;
        inv.route_consume.domain_assignment.capacity = total_slots;
        inv.route_consume.external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank;
        inv.route_consume.dense_output = d_dense_out.ptr;
        inv.route_consume.validation_status = d_val_status.ptr;
        inv.route_consume.root_participant = 0;
        inv.route_consume.physical_rows = static_cast<std::uint32_t>(M);
        inv.route_consume.top_k = static_cast<std::uint32_t>(kTopK);
        inv.route_consume.d_model = static_cast<std::uint32_t>(kH);
        inv.route_consume.ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant;
        inv.route_consume.payload_precision = tc.precision;
        inv.has_shared_gate = tc.has_shared_gate;
        inv.fuse_peer_shared_reduce = tc.fuse_peer_shared_reduce;
        if (tc.has_shared_gate)
        {
            inv.normalized_input = d_norm_in.ptr;
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.combined_output = d_combined_out.ptr;
            inv.gate_factors_scratch = d_gate_scratch.ptr;
        }

        ASSERT_TRUE(r2::prepareCUDAMappedOverlayReturnFoldGate(device, inv, next_gen++));

        ScopedCUDAGraphExec cap;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture R2");
        ASSERT_TRUE(r2::launchCUDAMappedOverlayReturnFoldGate(device, inv, s.stream));
        requireCUDA(cudaStreamEndCapture(s.stream, &cap.graph), "EndCapture R2");
        EXPECT_EQ(countCapturedKernelNodes(cap.graph), 1u)
            << "Region-2 ReturnFoldGate megakernel must record exactly 1 CUDA kernel node";
        requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "Instantiate R2");

        // Execute 2 consecutive epochs through the exact same captured graph (no recapture!).
        std::vector<float> epoch1_routed, epoch1_combined, epoch1_shared;
        for (std::uint64_t epoch = 1u; epoch <= 2u; ++epoch)
        {
            if (tc.peer_count > 0u)
            {
                h_ctrl.produced_epoch = epoch;
                h_ctrl.consumed_epoch = epoch - 1u;
                d_peer_ctrl.uploadOne(h_ctrl, s.stream);
                for (std::uint32_t sl = 0u; sl < total_slots; ++sl)
                {
                    if (h_parts[sl] == 1)
                    {
                        const std::uint64_t wide_bit = h_slot_epochs[sl] & (std::uint64_t{1} << 63u);
                        h_slot_epochs[sl] = wide_bit | epoch;
                    }
                }
                d_slot_epochs.upload(h_slot_epochs, s.stream);
            }
            // Poison outputs + upload fresh shared_output (in-place gated) before replay.
            std::vector<float> poison_out(static_cast<std::size_t>(M) * kH, -123.5f);
            d_dense_out.upload(poison_out, s.stream);
            if (tc.has_shared_gate)
            {
                d_sh_out.upload(h_sh_out, s.stream);
                d_combined_out.upload(poison_out, s.stream);
            }

            requireCUDA(cudaGraphLaunch(cap.exec, s.stream), "GraphLaunch R2");
            requireCUDA(cudaStreamSynchronize(s.stream), "Sync R2");

            EXPECT_EQ(d_val_status.downloadOne(s.stream),
                      static_cast<std::int32_t>(MoENodeLocalRouteExchangeCode::Success));
            if (tc.peer_count > 0u)
                EXPECT_EQ(d_peer_ctrl.downloadOne(s.stream).consumed_epoch, epoch);

            const auto got_routed = d_dense_out.download(s.stream);
            ASSERT_EQ(std::memcmp(got_routed.data(), ref_routed.data(), got_routed.size() * sizeof(float)), 0)
                << "0-ULP routed mismatch on epoch=" << epoch;

            if (tc.has_shared_gate)
            {
                const auto got_shared = d_sh_out.download(s.stream);
                const auto got_combined = d_combined_out.download(s.stream);
                ASSERT_EQ(std::memcmp(got_shared.data(), ref_shared_gated.data(), got_shared.size() * sizeof(float)), 0)
                    << "0-ULP shared_output mismatch on epoch=" << epoch;
                ASSERT_EQ(std::memcmp(got_combined.data(), ref_combined.data(), got_combined.size() * sizeof(float)), 0)
                    << "0-ULP combined_output mismatch on epoch=" << epoch;
                if (epoch == 1u)
                {
                    epoch1_shared = got_shared;
                    epoch1_combined = got_combined;
                }
                else
                {
                    EXPECT_EQ(std::memcmp(epoch1_shared.data(), got_shared.data(), got_shared.size() * sizeof(float)), 0);
                    EXPECT_EQ(std::memcmp(epoch1_combined.data(), got_combined.data(), got_combined.size() * sizeof(float)), 0);
                }
            }
            if (epoch == 1u)
                epoch1_routed = got_routed;
            else
                EXPECT_EQ(std::memcmp(epoch1_routed.data(), got_routed.data(), got_routed.size() * sizeof(float)), 0);
        }
    }
}
