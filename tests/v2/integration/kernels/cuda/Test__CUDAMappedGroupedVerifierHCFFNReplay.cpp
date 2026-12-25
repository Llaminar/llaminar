/**
 * @file Test__CUDAMappedGroupedVerifierHCFFNReplay.cpp
 * @brief Captured CUDA graph replay & protocol certification for Region-1 TieredOverlay
 *        Continuation `CUDAMappedGroupedVerifierHCFFN` (`M = 1..16`, all HF codebooks).
 *
 * Proves on real CUDA hardware inside captured CUDA graphs (`cudaStreamNonBlocking`):
 *  1. Strict `0-ULP` (`memcmp == 0`) serial-M1 vs grouped (`M = 8, 16`) byte equivalence
 *     across representative HF codebooks (`IQ2_XXS/Q2_0`, `IQ2_S/Q2_0`, `IQ3_XXS/IQ4_XS`,
 *     `Q4_K/Q5_K`, `Q6_K/Q8_0`, `Q8_0/Q8_0`) in BOTH `Raw` and `Preweighted` (`__fmul_rn`)
 *     canonical route publication modes, partial `local_compute_mask` (strictly zeroed
 *     non-local slots), 0-local-expert replay, partial `live_rows`, and reset replay.
 *  2. Dynamic RCU `overlay_epoch_ticket` bank selection + `DeviceMoELayerRuntime` route
 *     & deferred-verifier ledger publication + inline `N = 4` multi-lane `DispatchPackBatch`
 *     (`stage_ordinal = 0` & `1`, plus empty `live_rows = 0` anti-deadlock replay) inside
 *     ONE single captured kernel node (`O(1)` in lanes, well within `<= 416 / 1,024` budget).
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "backends/GPUGraphComputeNodeBudget.h"
#include "execution/moe/MoEOverlayActivationEpochABI.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/cuda/gemm/CUDAGroupedVerifierLaunch.h"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayReturnFoldGate.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/TensorClasses.h"

extern "C"
{
    void cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(int);
    int cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config();
    bool cudaNativeQuantisedGemvTuned_fp32_withPolicy(
        const int8_t *, const uint8_t *,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes,
        float *, const float *, int, int, float, float,
        const float *, const float *, uint8_t, uint8_t, int, void *,
        CUDAGemvContext *, CUDARowMajorWeights **);
}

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
    namespace mgv = llaminar2::cuda::mapped_grouped_verifier_hc_ffn;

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
        void fillByte(int byte_val, cudaStream_t stream) const
        {
            if (ptr && count > 0)
                requireCUDA(cudaMemsetAsync(ptr, byte_val, count * sizeof(T), stream), "cudaMemsetAsync");
        }
        void upload(const std::vector<T> &host, cudaStream_t stream) const
        {
            if (host.size() != count)
                throw std::runtime_error("DeviceArray::upload size mismatch");
            if (count > 0)
                requireCUDA(cudaMemcpyAsync(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream), "H2D");
        }
        std::vector<T> download(cudaStream_t stream) const
        {
            std::vector<T> out(count);
            if (count > 0)
            {
                requireCUDA(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream), "D2H");
                requireCUDA(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
            }
            return out;
        }
    };

    struct PreparedCUDAQuantMatrix
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};
    };

    PreparedCUDAQuantMatrix prepareQuantMatrix(
        const char *format_label,
        int n,
        int k,
        uint32_t seed,
        DeviceId device,
        const std::string &name)
    {
        const auto &fmt = quantizedMoEVerifierFormat(format_label);
        PreparedCUDAQuantMatrix out;
        out.host_tensor = fmt.create({static_cast<size_t>(n), static_cast<size_t>(k)}, seed);
        out.prepared = makeGpuPreparedGemm(
            out.host_tensor.get(), device, name, ModelContextId{seed}, GPUPreparedWeightPoolLayout::SourceNative);
        if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc))
            throw std::runtime_error("exportNativeQuantisedMatrixDesc failed for " + std::string(format_label));
        return out;
    }

    mgv::VerifierProjection makeVerifierProj(
        const DeviceNativeQuantisedMatrixDesc &desc,
        float *output,
        int k_partitions)
    {
        mgv::VerifierProjection p{};
        p.weights = desc;
        p.output = output;
        p.k_partitions = k_partitions;
        p.blocks_per_partition = (static_cast<int>(desc.blocks_per_row) + k_partitions - 1) / k_partitions;
        p.ordered_kpar = (k_partitions > 1);
        return p;
    }

    std::uint16_t floatToHalfBits(float v)
    {
        const __half h = __float2half_rn(v);
        std::uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof(bits));
        return bits;
    }

    void captureAndRunSingleNode(
        const mgv::MappedGroupedVerifierHCFFNAdmission &adm,
        cudaStream_t stream,
        std::uint64_t ws_gen,
        ScopedCUDAGraphExec &out_exec,
        std::size_t *captured_node_count = nullptr)
    {
        requireCUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
        mgv::launchCUDAMappedGroupedVerifierHCFFN(adm, stream, ws_gen);
        requireCUDA(cudaStreamEndCapture(stream, &out_exec.graph), "cudaStreamEndCapture");
        if (captured_node_count)
        {
            std::size_t n = 0;
            requireCUDA(cudaGraphGetNodes(out_exec.graph, nullptr, &n), "cudaGraphGetNodes");
            *captured_node_count = n;
        }
        requireCUDA(cudaGraphInstantiate(&out_exec.exec, out_exec.graph, nullptr, nullptr, 0), "cudaGraphInstantiate");
        requireCUDA(cudaGraphLaunch(out_exec.exec, stream), "cudaGraphLaunch");
        requireCUDA(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }
} // namespace

TEST(Test__CUDAMappedGroupedVerifierHCFFNReplay, SerialRowZeroUlpParityAcrossHFCodebooksRawAndPreweighted)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kCap = 16;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 512;
    constexpr int kTopK = 10;
    constexpr int kFr = 160;
    constexpr int kFs = 256;
    constexpr std::uint64_t kWsGen = 73901u;

    auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 73910, device, "mgv.hc_down");
    auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 73911, device, "mgv.hc_up");
    auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 73912, device, "mgv.sh_g");
    auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 73913, device, "mgv.sh_u");
    auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 73914, device, "mgv.sh_d");

    std::vector<float> h_trunk(static_cast<std::size_t>(kCap) * 4u * kH);
    for (int r = 0; r < kCap; ++r)
    {
        for (int i = 0; i < 4 * kH; ++i)
            h_trunk[static_cast<std::size_t>(r) * 4u * kH + i] =
                std::sin(0.013f * static_cast<float>(i + 1) + 0.37f * static_cast<float>(r + 1)) * 0.75f;
    }
    std::vector<float> h_norm_gain(4u * kH);
    for (int i = 0; i < 4 * kH; ++i)
        h_norm_gain[i] = 0.85f + 0.25f * std::cos(0.017f * static_cast<float>(i));

    std::vector<std::uint16_t> h_router_w(static_cast<std::size_t>(kE) * kH);
    for (int e = 0; e < kE; ++e)
    {
        for (int c = 0; c < kH; ++c)
        {
            const float v = std::sin(0.029f * static_cast<float>(e + 1) + 0.007f * static_cast<float>(c + 1)) * 0.15f;
            h_router_w[static_cast<std::size_t>(e) * kH + c] = floatToHalfBits(v);
        }
    }

    // Partial local_compute_mask: ~50% local, ~50% remote (simulating TieredOverlay split!).
    std::vector<std::uint8_t> h_local_mask(kE, 0u);
    for (int e = 0; e < kE; ++e)
        h_local_mask[e] = ((e % 3) != 0) ? 1u : 0u;
    std::vector<std::uint8_t> h_zero_mask(kE, 0u);

    DeviceArray<float> d_trunk(h_trunk.size());
    DeviceArray<float> d_norm_gain(4u * kH);
    DeviceArray<std::uint16_t> d_router_w(h_router_w.size());
    DeviceArray<std::uint8_t> d_local_mask(kE), d_zero_mask(kE);
    d_trunk.upload(h_trunk, s.stream);
    d_norm_gain.upload(h_norm_gain, s.stream);
    d_router_w.upload(h_router_w, s.stream);
    d_local_mask.upload(h_local_mask, s.stream);
    d_zero_mask.upload(h_zero_mask, s.stream);

    DeviceArray<float> d_hc_norm(static_cast<std::size_t>(kCap) * 4u * kH);
    DeviceArray<float> d_hc_down_out(static_cast<std::size_t>(kCap) * kR);
    DeviceArray<float> d_hc_act_out(static_cast<std::size_t>(kCap) * kR);
    DeviceArray<float> d_hc_up_out(static_cast<std::size_t>(kCap) * 4u * kH);
    DeviceArray<float> d_hc_mixed(static_cast<std::size_t>(kCap) * kH);
    DeviceArray<float> d_r_idx(static_cast<std::size_t>(kCap) * kTopK);
    DeviceArray<float> d_r_w(static_cast<std::size_t>(kCap) * kTopK);
    DeviceArray<float> d_sh_out(static_cast<std::size_t>(kCap) * kH);
    DeviceArray<float> d_partials(static_cast<std::size_t>(kCap) * kTopK * kH);
    DeviceArray<std::int32_t> d_live_rows(1);

    const std::size_t scratch_bytes =
        mgv::mappedGroupedVerifierHCFFNScratchBytes(kCap, kH, kR, kE, kTopK, kFr, kFs);
    DeviceArray<unsigned char> d_scratch(scratch_bytes);

    struct CodebookCase
    {
        const char *label;
        const char *gu_fmt;
        const char *dn_fmt;
        uint32_t seed_base;
    };
    const std::array<CodebookCase, 6> cases{{
        {"IQ2_XXS_Q2_0",  "IQ2_XXS", "Q2_0",   74000u},
        {"IQ2_S_Q2_0",    "IQ2_S",   "Q2_0",   74100u},
        {"IQ3_XXS_IQ4XS", "IQ3_XXS", "IQ4_XS", 74200u},
        {"Q4_K_Q5_K",     "Q4_K",    "Q5_K",   74300u},
        {"Q6_K_Q8_0",     "Q6_K",    "Q8_0",   74400u},
        {"Q8_0_Q8_0",     "Q8_0",    "Q8_0",   74500u},
    }};

    for (const auto &tc : cases)
    {
        SCOPED_TRACE(tc.label);
        auto rt_g0 = prepareQuantMatrix(tc.gu_fmt, kFr, kH, tc.seed_base + 1u, device, std::string(tc.label) + ".g0");
        auto rt_u0 = prepareQuantMatrix(tc.gu_fmt, kFr, kH, tc.seed_base + 2u, device, std::string(tc.label) + ".u0");
        auto rt_d0 = prepareQuantMatrix(tc.dn_fmt, kH, kFr, tc.seed_base + 3u, device, std::string(tc.label) + ".d0");
        auto rt_g1 = prepareQuantMatrix(tc.gu_fmt, kFr, kH, tc.seed_base + 4u, device, std::string(tc.label) + ".g1");
        auto rt_u1 = prepareQuantMatrix(tc.gu_fmt, kFr, kH, tc.seed_base + 5u, device, std::string(tc.label) + ".u1");
        auto rt_d1 = prepareQuantMatrix(tc.dn_fmt, kH, kFr, tc.seed_base + 6u, device, std::string(tc.label) + ".d1");

        std::vector<DeviceNativeQuantisedMatrixDesc> h_g(kE), h_u(kE), h_d(kE);
        for (int e = 0; e < kE; ++e)
        {
            const bool odd = (e & 1) != 0;
            h_g[e] = odd ? rt_g1.desc : rt_g0.desc;
            h_u[e] = odd ? rt_u1.desc : rt_u0.desc;
            h_d[e] = odd ? rt_d1.desc : rt_d0.desc;
        }
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_g(kE), d_u(kE), d_d(kE);
        d_g.upload(h_g, s.stream);
        d_u.upload(h_u, s.stream);
        d_d.upload(h_d, s.stream);

        const std::uint64_t gu_mask = (1ULL << rt_g0.desc.codebook_id) | (1ULL << rt_u0.desc.codebook_id);
        const std::uint64_t dn_mask = (1ULL << rt_d0.desc.codebook_id);

        auto buildInv = [&](int cap, const std::int32_t *live_ptr, float *trunk_ptr,
                            mgv::MappedRoutePublicationMode pub_mode, const std::uint8_t *mask_ptr) {
            mgv::MappedGroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = cap;
            inv.live_rows = live_ptr;
            inv.hidden = kH;
            inv.low_rank = kR;
            inv.num_experts = kE;
            inv.top_k = kTopK;
            inv.routed_intermediate = kFr;
            inv.shared_intermediate = kFs;
            inv.hc_eps = 1e-6f;
            inv.norm_topk_prob = true;
            inv.route_publication = pub_mode;
            inv.has_previous_write = false;
            inv.trunk_out = trunk_ptr;
            inv.hc_norm_gain = d_norm_gain.ptr;
            inv.hc_normalized_out = d_hc_norm.ptr;
            inv.hc_down = makeVerifierProj(hc_down.desc, d_hc_down_out.ptr, 16);
            inv.hc_activated_down_out = d_hc_act_out.ptr;
            inv.hc_up_weights = hc_up.desc;
            inv.hc_read_logits_out = d_hc_up_out.ptr;
            inv.hc_mixed_out = d_hc_mixed.ptr;
            inv.router_weights_alt.encoding = mgv::WeightEncoding::FP16;
            inv.router_weights_alt.floating_weights = d_router_w.ptr;
            inv.router_weights_alt.n = kE;
            inv.router_weights_alt.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_w.ptr;
            inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
            inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
            inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, kFs / 32);
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_g.ptr;
            inv.direct_up_descs   = d_u.ptr;
            inv.direct_down_descs = d_d.ptr;
            inv.direct_local_mask = mask_ptr;
            inv.routed_gate_up_codebook_mask = gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.routed_gate_up_k_partitions = 16;
            inv.routed_down_k_partitions = kFr / 32;
            inv.route_partials = d_partials.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        // 1. Reference serial M = 1 for all 16 rows in Preweighted mode.
        std::vector<float> ref_idx(kCap * kTopK), ref_w(kCap * kTopK);
        std::vector<float> ref_sh(kCap * kH), ref_prew(kCap * kTopK * kH), ref_raw(kCap * kTopK * kH);
        DeviceArray<float> d_trunk_row(4u * kH);
        for (int r = 0; r < kCap; ++r)
        {
            std::vector<float> row_in(h_trunk.begin() + static_cast<std::ptrdiff_t>(r) * 4 * kH,
                                      h_trunk.begin() + static_cast<std::ptrdiff_t>(r + 1) * 4 * kH);
            d_trunk_row.upload(row_in, s.stream);
            for (const auto mode : {mgv::MappedRoutePublicationMode::Preweighted, mgv::MappedRoutePublicationMode::Raw})
            {
                d_partials.fillByte(0x7F, s.stream);
                d_sh_out.fillByte(0x7F, s.stream);
                const auto adm = mgv::prepareCUDAMappedGroupedVerifierHCFFN(
                    device, buildInv(1, nullptr, d_trunk_row.ptr, mode, d_local_mask.ptr), kWsGen);
                ScopedCUDAGraphExec exec;
                std::size_t nodes = 0;
                captureAndRunSingleNode(adm, s.stream, kWsGen, exec, &nodes);
                ASSERT_EQ(nodes, 1u);
                if (mode == mgv::MappedRoutePublicationMode::Preweighted)
                {
                    const auto idx1 = d_r_idx.download(s.stream);
                    const auto w1   = d_r_w.download(s.stream);
                    const auto sh1  = d_sh_out.download(s.stream);
                    const auto rp1  = d_partials.download(s.stream);
                    std::copy_n(idx1.begin(), kTopK, ref_idx.begin() + r * kTopK);
                    std::copy_n(w1.begin(), kTopK, ref_w.begin() + r * kTopK);
                    std::copy_n(sh1.begin(), kH, ref_sh.begin() + r * kH);
                    std::copy_n(rp1.begin(), kTopK * kH, ref_prew.begin() + r * kTopK * kH);
                }
                else
                {
                    const auto idx2 = d_r_idx.download(s.stream);
                    const auto w2   = d_r_w.download(s.stream);
                    const auto sh2  = d_sh_out.download(s.stream);
                    const auto rp1  = d_partials.download(s.stream);
                    ASSERT_EQ(std::memcmp(idx2.data(), ref_idx.data() + r * kTopK, kTopK * sizeof(float)), 0)
                        << "Non-deterministic r_idx between Preweighted and Raw at r=" << r << " shard=" << static_cast<int>(adm.shard);
                    ASSERT_EQ(std::memcmp(w2.data(), ref_w.data() + r * kTopK, kTopK * sizeof(float)), 0)
                        << "Non-deterministic r_w between Preweighted and Raw at r=" << r << " shard=" << static_cast<int>(adm.shard);
                    ASSERT_EQ(std::memcmp(sh2.data(), ref_sh.data() + r * kH, kH * sizeof(float)), 0)
                        << "Non-deterministic shared_output between Preweighted and Raw at r=" << r << " shard=" << static_cast<int>(adm.shard);
                    // Also replay Raw a second time into poisoned buffer to check Raw self-determinism!
                    d_partials.fillByte(0x55, s.stream);
                    requireCUDA(cudaGraphLaunch(exec.exec, s.stream), "Raw replay");
                    requireCUDA(cudaStreamSynchronize(s.stream), "Raw replay sync");
                    const auto rp2 = d_partials.download(s.stream);
                    ASSERT_EQ(std::memcmp(rp1.data(), rp2.data(), kTopK * kH * sizeof(float)), 0)
                        << "Non-deterministic Raw replay at r=" << r << " shard=" << static_cast<int>(adm.shard);
                    std::copy_n(rp1.begin(), kTopK * kH, ref_raw.begin() + r * kTopK * kH);
                }
            }
        }

        // Verify Preweighted == __fmul_rn(w, Raw) and non-local slots strictly 0.0f bit-exact!
        for (int p = 0; p < kCap * kTopK; ++p)
        {
            const int eid = static_cast<int>(ref_idx[p]);
            ASSERT_GE(eid, 0);
            ASSERT_LT(eid, kE);
            const bool local = (h_local_mask[eid] != 0u);
            for (int c = 0; c < kH; ++c)
            {
                const std::size_t off = static_cast<std::size_t>(p) * kH + c;
                if (!local)
                {
                    std::uint32_t bits_p = 1u, bits_r = 1u;
                    std::memcpy(&bits_p, &ref_prew[off], 4);
                    std::memcpy(&bits_r, &ref_raw[off], 4);
                    ASSERT_EQ(bits_p, 0u) << "Non-local preweighted slot not strictly 0.0f";
                    ASSERT_EQ(bits_r, 0u) << "Non-local raw slot not strictly 0.0f";
                }
                else
                {
                    const float expected = ref_w[p] * ref_raw[off];
                    std::uint32_t bp = 0u, br = 0u, be = 0u, bw = 0u;
                    std::memcpy(&bp, &ref_prew[off], 4);
                    std::memcpy(&br, &ref_raw[off], 4);
                    std::memcpy(&be, &expected, 4);
                    std::memcpy(&bw, &ref_w[p], 4);
                    ASSERT_EQ(std::memcmp(&ref_prew[off], &expected, sizeof(float)), 0)
                        << "Preweighted != w * Raw at p=" << p << " c=" << c << " eid=" << eid
                        << " prew=" << ref_prew[off] << " (0x" << std::hex << bp << ")"
                        << " raw=" << ref_raw[off] << " (0x" << br << ")"
                        << " w=" << ref_w[p] << " (0x" << bw << ")"
                        << " exp=" << expected << " (0x" << be << ")" << std::dec;
                }
            }
        }

        // 2. Compare M = 8, M = 16, and partial dynamic live_rows = 5 inside captured graphs!
        for (const auto mode : {mgv::MappedRoutePublicationMode::Preweighted, mgv::MappedRoutePublicationMode::Raw})
        {
            const auto &ref_rp = (mode == mgv::MappedRoutePublicationMode::Preweighted) ? ref_prew : ref_raw;
            for (int M : {8, 16})
            {
                d_partials.fillByte(0x7F, s.stream);
                d_sh_out.fillByte(0x7F, s.stream);
                const auto adm = mgv::prepareCUDAMappedGroupedVerifierHCFFN(
                    device, buildInv(M, nullptr, d_trunk.ptr, mode, d_local_mask.ptr), kWsGen);
                ScopedCUDAGraphExec exec;
                std::size_t nodes = 0;
                captureAndRunSingleNode(adm, s.stream, kWsGen, exec, &nodes);
                ASSERT_EQ(nodes, 1u);

                const auto got_idx = d_r_idx.download(s.stream);
                const auto got_w   = d_r_w.download(s.stream);
                const auto got_sh  = d_sh_out.download(s.stream);
                const auto got_rp  = d_partials.download(s.stream);

                ASSERT_EQ(std::memcmp(got_idx.data(), ref_idx.data(), static_cast<std::size_t>(M) * kTopK * sizeof(float)), 0)
                    << "0-ULP routing_indices mismatch at M=" << M;
                ASSERT_EQ(std::memcmp(got_w.data(), ref_w.data(), static_cast<std::size_t>(M) * kTopK * sizeof(float)), 0)
                    << "0-ULP routing_weights mismatch at M=" << M;
                ASSERT_EQ(std::memcmp(got_sh.data(), ref_sh.data(), static_cast<std::size_t>(M) * kH * sizeof(float)), 0)
                    << "0-ULP shared_output mismatch at M=" << M;
                ASSERT_EQ(std::memcmp(got_rp.data(), ref_rp.data(), static_cast<std::size_t>(M) * kTopK * kH * sizeof(float)), 0)
                    << "0-ULP route_partials mismatch at M=" << M << " mode=" << static_cast<int>(mode);

                // Reset replay determinism: poison outputs and replay SAME captured cudaGraphExec_t.
                d_partials.fillByte(0x55, s.stream);
                d_sh_out.fillByte(0x55, s.stream);
                requireCUDA(cudaGraphLaunch(exec.exec, s.stream), "cudaGraphLaunch replay");
                requireCUDA(cudaStreamSynchronize(s.stream), "cudaStreamSynchronize replay");
                const auto got_rp2 = d_partials.download(s.stream);
                ASSERT_EQ(std::memcmp(got_rp2.data(), ref_rp.data(), static_cast<std::size_t>(M) * kTopK * kH * sizeof(float)), 0)
                    << "Reset replay determinism mismatch at M=" << M;
            }
        }

        // 3. Partial dynamic live_rows = 5 inside row_capacity = 16 + 0-local-expert mask edge case!
        if (std::string(tc.label) == "IQ2_XXS_Q2_0")
        {
            const std::vector<std::int32_t> h_lr{5};
            d_live_rows.upload(h_lr, s.stream);
            d_partials.fillByte(0x7F, s.stream);
            const auto adm_dyn = mgv::prepareCUDAMappedGroupedVerifierHCFFN(
                device, buildInv(16, d_live_rows.ptr, d_trunk.ptr,
                                 mgv::MappedRoutePublicationMode::Preweighted, d_local_mask.ptr), kWsGen);
            ScopedCUDAGraphExec exec_dyn;
            captureAndRunSingleNode(adm_dyn, s.stream, kWsGen, exec_dyn);
            const auto got_rp5 = d_partials.download(s.stream);
            ASSERT_EQ(std::memcmp(got_rp5.data(), ref_prew.data(), 5u * kTopK * kH * sizeof(float)), 0);

            // 0-local-expert replay (all experts remote) -> all route_partials zeroed, shared exact!
            d_partials.fillByte(0x7F, s.stream);
            d_sh_out.fillByte(0x7F, s.stream);
            const auto adm_zero = mgv::prepareCUDAMappedGroupedVerifierHCFFN(
                device, buildInv(8, nullptr, d_trunk.ptr,
                                 mgv::MappedRoutePublicationMode::Preweighted, d_zero_mask.ptr), kWsGen);
            ScopedCUDAGraphExec exec_zero;
            captureAndRunSingleNode(adm_zero, s.stream, kWsGen, exec_zero);
            const auto got_sh0 = d_sh_out.download(s.stream);
            const auto got_rp0 = d_partials.download(s.stream);
            ASSERT_EQ(std::memcmp(got_sh0.data(), ref_sh.data(), 8u * kH * sizeof(float)), 0);
            for (std::size_t i = 0; i < 8u * kTopK * kH; ++i)
            {
                std::uint32_t bits = 1u;
                std::memcpy(&bits, &got_rp0[i], 4);
                ASSERT_EQ(bits, 0u) << "0-local-expert slot non-zero at " << i;
            }
        }
    }
}

TEST(Test__CUDAMappedGroupedVerifierHCFFNReplay, InlineMultiLaneDispatchPackAndRuntimeLedgerAndNodeBudget)
{
    // Verify Layer-2 node budget invariant for 48L QFN (`32 + 8*48 = 416 <= 1,024`).
    EXPECT_EQ(maxRecordedModelGraphComputeNodes(48u), 416u);
    EXPECT_LE(maxRecordedModelGraphComputeNodes(48u), 1024u);

    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kM = 8;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 512;
    constexpr int kTopK = 10;
    constexpr int kFr = 160;
    constexpr int kFs = 256;
    constexpr int kLanes = 4; // 4 remote followers (mirrors 2xRTX 3090 + 4xMI50!)
    constexpr std::uint64_t kWsGen = 73902u;

    auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 74601, device, "mgv_d.hc_down");
    auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 74602, device, "mgv_d.hc_up");
    auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 74603, device, "mgv_d.sh_g");
    auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 74604, device, "mgv_d.sh_u");
    auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 74605, device, "mgv_d.sh_d");
    auto rt_g    = prepareQuantMatrix("Q4_K", kFr, kH, 74606, device, "mgv_d.rt_g");
    auto rt_u    = prepareQuantMatrix("Q4_K", kFr, kH, 74607, device, "mgv_d.rt_u");
    auto rt_d    = prepareQuantMatrix("Q5_K", kH, kFr, 74608, device, "mgv_d.rt_d");

    // Setup DeviceMoELayerRuntime with overlay_epoch_ticket pinned to BANK 1 while active_bank == 0!
    // Experts e % 6 == 0 -> local (participant 0), e % 6 == 1 -> local peer (participant 1),
    // e % 6 == 2..5 -> remote followers (participants 2, 3, 4, 5).
    std::vector<DeviceMoELayerRuntime> h_rt_vec(1);
    auto &h_rt = h_rt_vec[0];
    h_rt.active_bank = 0u; // Deliberately stale bank 0!
    h_rt.active_epoch = 1u;
    h_rt.expert_count = kE;
    h_rt.top_k = kTopK;
    h_rt.participant_id = 0u;
    h_rt.participant_count = 2u;
    h_rt.prefill_route_capacity = kM * kTopK;
    h_rt.deferred_verifier_route_capacity = kM * kTopK;

    std::vector<DeviceMoEPlacementBank> h_overlay_banks(2);
    h_overlay_banks[0].epoch = 1u;
    h_overlay_banks[0].expert_count = kE;
    h_overlay_banks[1].epoch = 7u; // Active RCU epoch in bank 1!
    h_overlay_banks[1].expert_count = kE;
    for (int e = 0; e < kE; ++e)
    {
        const int owner = e % 6;
        // Bank 0 deliberately has inverted/stale mask (all remote) to prove ticket selects Bank 1!
        h_overlay_banks[0].local_compute_mask[e] = 0u;
        h_overlay_banks[0].overlay_route_participant[e] = 2;
        h_overlay_banks[0].experts[e].owner_participant = -1;

        h_overlay_banks[1].local_compute_mask[e] = (owner == 0) ? 1u : 0u;
        h_overlay_banks[1].overlay_route_participant[e] = owner;
        h_overlay_banks[1].experts[e].owner_participant = (owner < 2) ? owner : -1;
        if (owner == 0)
        {
            h_overlay_banks[1].experts[e].gate = rt_g.desc;
            h_overlay_banks[1].experts[e].up   = rt_u.desc;
            h_overlay_banks[1].experts[e].down = rt_d.desc;
        }
    }

    DeviceArray<DeviceMoEPlacementBank> d_overlay_banks(2);
    d_overlay_banks.upload(h_overlay_banks, s.stream);

    std::vector<DeviceMoEOverlayEpochTicket> h_ticket(1);
    h_ticket[0].epoch = 7u;
    h_ticket[0].selector = (std::uint64_t{3} << 1u) | 1u; // generation=3, bank=1!
    DeviceArray<DeviceMoEOverlayEpochTicket> d_ticket(1);
    d_ticket.upload(h_ticket, s.stream);

    DeviceArray<std::int32_t> d_rt_eids(kM * kTopK), d_rt_parts(kM * kTopK);
    DeviceArray<float> d_rt_ws(kM * kTopK);
    DeviceArray<std::int32_t> d_def_eids(kM * kTopK), d_def_parts(kM * kTopK);
    d_rt_eids.fillByte(0x7F, s.stream);
    d_rt_parts.fillByte(0x7F, s.stream);
    d_def_eids.fillByte(0x7F, s.stream);
    d_def_parts.fillByte(0x7F, s.stream);

    h_rt.route_expert_ids = d_rt_eids.ptr;
    h_rt.route_weights = d_rt_ws.ptr;
    h_rt.route_participant_ids = d_rt_parts.ptr;
    h_rt.deferred_verifier_route_expert_ids = d_def_eids.ptr;
    h_rt.deferred_verifier_route_participant_ids = d_def_parts.ptr;
    h_rt.overlay_epoch_ticket = d_ticket.ptr;
    h_rt.overlay_placement_banks = d_overlay_banks.ptr;
    DeviceArray<DeviceMoELayerRuntime> d_rt(1);
    d_rt.upload(h_rt_vec, s.stream);

    // Prepare 4 mapped remote dispatch lanes (participants 2, 3, 4, 5) at stage_ordinal = 0!
    struct TestLaneBuffers
    {
        DeviceArray<MoEOverlayActivationEpochControl> ctrl;
        DeviceArray<MoEOverlayActivationDeviceEpochGrant> grant;
        DeviceArray<float> hidden;
        DeviceArray<std::int32_t> row_ids, entry_offsets, expert_ids, orig_slots, compact_slots;
    };
    std::vector<TestLaneBuffers> lane_bufs;
    lane_bufs.reserve(kLanes);
    std::vector<mgv::MappedDispatchLaneDescriptor> h_lane_descs(kLanes);

    const std::uint32_t stage_ord = 0u;
    const std::uint32_t bank_idx = moeOverlayActivationBufferIndex(stage_ord);
    const std::uint64_t expected_tl = moeOverlayActivationLeasedTimelineValue(
        moeOverlayActivationBufferVisit(stage_ord));

    DeviceArray<DeviceMoEOverlayEpochStatus> d_status(1);
    d_status.zero(s.stream);

    MoEOverlayRoutePlacementDeviceBinding placement{};
    placement.ticket = d_ticket.ptr;
    placement.status = d_status.ptr;
    placement.banks[0] = {d_overlay_banks.ptr[0].overlay_route_participant, &d_overlay_banks.ptr[0].epoch};
    placement.banks[1] = {d_overlay_banks.ptr[1].overlay_route_participant, &d_overlay_banks.ptr[1].epoch};
    placement.expert_count = kE;

    DeviceArray<float> d_trunk(static_cast<std::size_t>(kM) * 4u * kH);
    DeviceArray<float> d_norm_gain(4u * kH);
    DeviceArray<std::uint16_t> d_router_w(static_cast<std::size_t>(kE) * kH);
    {
        std::vector<float> h_trunk(static_cast<std::size_t>(kM) * 4u * kH);
        for (std::size_t i = 0; i < h_trunk.size(); ++i)
            h_trunk[i] = std::sin(0.011f * static_cast<float>(i + 1)) * 0.6f;
        std::vector<float> h_gain(4u * kH, 1.0f);
        std::vector<std::uint16_t> h_rw(static_cast<std::size_t>(kE) * kH);
        for (std::size_t i = 0; i < h_rw.size(); ++i)
            h_rw[i] = floatToHalfBits(std::cos(0.019f * static_cast<float>(i + 1)) * 0.12f);
        d_trunk.upload(h_trunk, s.stream);
        d_norm_gain.upload(h_gain, s.stream);
        d_router_w.upload(h_rw, s.stream);
    }

    DeviceArray<float> d_hc_norm(static_cast<std::size_t>(kM) * 4u * kH);
    DeviceArray<float> d_hc_down_out(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_hc_act_out(static_cast<std::size_t>(kM) * kR);
    DeviceArray<float> d_hc_up_out(static_cast<std::size_t>(kM) * 4u * kH);
    DeviceArray<float> d_hc_mixed(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_r_idx(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_r_w(static_cast<std::size_t>(kM) * kTopK);
    DeviceArray<float> d_sh_out(static_cast<std::size_t>(kM) * kH);
    DeviceArray<float> d_partials(static_cast<std::size_t>(kM) * kTopK * kH);
    DeviceArray<float> d_r_weights_pkt[kLanes];
    DeviceArray<std::int32_t> d_live_rows(1);
    d_live_rows.upload({kM}, s.stream);

    for (int l = 0; l < kLanes; ++l)
    {
        TestLaneBuffers tb{
            DeviceArray<MoEOverlayActivationEpochControl>(1),
            DeviceArray<MoEOverlayActivationDeviceEpochGrant>(1),
            DeviceArray<float>(static_cast<std::size_t>(kM) * kH),
            DeviceArray<std::int32_t>(kM),
            DeviceArray<std::int32_t>(kM + 1),
            DeviceArray<std::int32_t>(kM * kTopK),
            DeviceArray<std::int32_t>(kM * kTopK),
            DeviceArray<std::int32_t>(kM * kTopK),
        };
        d_r_weights_pkt[l] = DeviceArray<float>(kM * kTopK);
        tb.grant.zero(s.stream);
        tb.hidden.zero(s.stream);

        std::vector<MoEOverlayActivationEpochControl> h_ctrl_vec(1);
        auto &c = h_ctrl_vec[0];
        c.channel.magic = kMoEOverlayActivationMagic;
        c.channel.abi_version = kMoEOverlayActivationABIVersion;
        c.channel.buffer_count = kMoEOverlayActivationBufferCount;
        c.channel.stage_count = 2u;
        c.channel.lane_ordinal = static_cast<std::uint32_t>(l);
        c.channel.return_role = static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary);
        c.channel.cohort_target = -1;
        c.channel.channel_nonce = 0x1122334455667700ULL + static_cast<std::uint64_t>(l + 1);
        c.channel.workspace_generation = kWsGen;
        c.channel.stage_manifest_digest = 0xABCDEF0123456789ULL;
        c.channel.source_world_rank = 0;
        c.channel.target_world_rank = 0;
        c.channel.source_participant_id = 0;
        c.channel.target_participant_id = 2 + l;
        c.channel.source_tier_priority = 0u;
        c.channel.target_tier_priority = 1u;
        c.channel.source_domain_ordinal = 0u;
        c.channel.target_domain_ordinal = 1u;
        c.channel.graph_role_mask = (1u << static_cast<std::uint32_t>(MoEOverlayInferenceGraphRole::MTPGroupedVerifier));

        c.identity.epoch_generation = 1u;
        c.identity.placement_epoch_floor = 7u;
        c.identity.stage_count = c.channel.stage_count;
        c.identity.lane_ordinal = c.channel.lane_ordinal;
        c.identity.return_role = c.channel.return_role;
        c.identity.cohort_target = c.channel.cohort_target;
        c.identity.channel_nonce = c.channel.channel_nonce;
        c.identity.workspace_generation = c.channel.workspace_generation;
        c.identity.stage_manifest_digest = c.channel.stage_manifest_digest;
        c.identity.source_world_rank = c.channel.source_world_rank;
        c.identity.target_world_rank = c.channel.target_world_rank;
        c.identity.source_participant_id = c.channel.source_participant_id;
        c.identity.target_participant_id = c.channel.target_participant_id;
        c.identity.source_tier_priority = c.channel.source_tier_priority;
        c.identity.target_tier_priority = c.channel.target_tier_priority;
        c.identity.source_domain_ordinal = c.channel.source_domain_ordinal;
        c.identity.target_domain_ordinal = c.channel.target_domain_ordinal;
        c.identity.graph_role = static_cast<std::uint32_t>(MoEOverlayInferenceGraphRole::MTPGroupedVerifier);
        c.identity.request_count = 1u;
        c.identity.physical_rows_per_request = static_cast<std::uint32_t>(kM);
        c.identity.digest = moeOverlayActivationIdentityDigest(c.identity);

        c.admission.ready_signal = kMoEOverlayActivationAdmissionTimeline;
        c.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed);
        c.admission.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
        c.admission.digest = c.identity.digest;
        c.admission.last_generation = 1u;

        c.continuation_status.digest = c.identity.digest;
        c.continuation_status.generation = 1u;
        c.continuation_status.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Armed);
        c.continuation_status.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
        c.continuation_status.last_published_stage = -1;
        c.continuation_status.last_consumed_stage = -1;
        tb.ctrl.upload(h_ctrl_vec, s.stream);

        mgv::MappedDispatchLaneDescriptor desc{};
        desc.packet.hidden_rows_fp32 = d_hc_mixed.ptr;
        desc.packet.route_expert_ids_fp32 = d_r_idx.ptr;
        desc.packet.route_weights = d_r_w.ptr;
        desc.packet.placement = placement;
        desc.packet.active_row_count_device = d_live_rows.ptr;
        desc.packet.packet.hidden_rows_fp32 = tb.hidden.ptr;
        desc.packet.packet.row_ids = tb.row_ids.ptr;
        desc.packet.packet.entry_offsets = tb.entry_offsets.ptr;
        desc.packet.packet.expert_ids = tb.expert_ids.ptr;
        desc.packet.packet.route_weights = d_r_weights_pkt[l].ptr;
        desc.packet.packet.original_route_slots = tb.orig_slots.ptr;
        desc.packet.packet.compact_route_slots = tb.compact_slots.ptr;
        desc.packet.packet.row_capacity = kM;
        desc.packet.packet.entry_capacity = kM * kTopK;
        desc.packet.packet.d_model = kH;
        desc.packet.packet.top_k = kTopK;
        desc.packet.hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::CompactRows;
        desc.packet.control = tb.ctrl.ptr;
        desc.packet.grant = tb.grant.ptr;
        desc.packet.target_participant_id = 2 + l;
        desc.packet.retained_stage_count = 2u;
        desc.packet.physical_rows = kM;
        desc.packet.stage_ordinal = stage_ord;
        desc.packet.model_layer_index = 0;
        desc.packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FP32Canonical;

        desc.publication = {&tb.ctrl.ptr->buffers[bank_idx].dispatch_signal.value, expected_tl};
        desc.admission_wait = {&tb.ctrl.ptr->admission.ready_signal, kMoEOverlayActivationAdmissionTimeline};
        desc.has_admission_wait = 1u;
        h_lane_descs[l] = desc;
        lane_bufs.push_back(std::move(tb));
    }

    DeviceArray<mgv::MappedDispatchLaneDescriptor> d_lane_descs(kLanes);
    d_lane_descs.upload(h_lane_descs, s.stream);

    const std::size_t scratch_bytes =
        mgv::mappedGroupedVerifierHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
    DeviceArray<unsigned char> d_scratch(scratch_bytes);

    mgv::MappedGroupedVerifierHCFFNInvocation inv{};
    inv.row_capacity = kM;
    inv.live_rows = d_live_rows.ptr;
    inv.hidden = kH;
    inv.low_rank = kR;
    inv.num_experts = kE;
    inv.top_k = kTopK;
    inv.routed_intermediate = kFr;
    inv.shared_intermediate = kFs;
    inv.hc_eps = 1e-6f;
    inv.norm_topk_prob = true;
    inv.route_publication = mgv::MappedRoutePublicationMode::Preweighted;
    inv.publish_runtime_route_ledger = true;
    inv.filter_to_local_runtime_experts = true;
    inv.retain_routes_for_deferred_commit = true;
    inv.trunk_out = d_trunk.ptr;
    inv.hc_norm_gain = d_norm_gain.ptr;
    inv.hc_normalized_out = d_hc_norm.ptr;
    inv.hc_down = makeVerifierProj(hc_down.desc, d_hc_down_out.ptr, 16);
    inv.hc_activated_down_out = d_hc_act_out.ptr;
    inv.hc_up_weights = hc_up.desc;
    inv.hc_read_logits_out = d_hc_up_out.ptr;
    inv.hc_mixed_out = d_hc_mixed.ptr;
    inv.router_weights_alt.encoding = mgv::WeightEncoding::FP16;
    inv.router_weights_alt.floating_weights = d_router_w.ptr;
    inv.router_weights_alt.n = kE;
    inv.router_weights_alt.k = kH;
    inv.routing_indices_out = d_r_idx.ptr;
    inv.routing_weights_out = d_r_w.ptr;
    inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
    inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
    inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, kFs / 32);
    inv.shared_output = d_sh_out.ptr;
    inv.runtime_layer = d_rt.ptr;
    inv.routed_gate_up_codebook_mask = (1ULL << rt_g.desc.codebook_id);
    inv.routed_down_codebook_mask = (1ULL << rt_d.desc.codebook_id);
    inv.routed_gate_up_k_partitions = 16;
    inv.routed_down_k_partitions = kFr / 32;
    inv.route_partials = d_partials.ptr;
    inv.dispatch_lanes = d_lane_descs.ptr;
    inv.dispatch_lane_count = kLanes;
    inv.scratch = d_scratch.ptr;
    inv.scratch_bytes = scratch_bytes;

    const auto adm = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen);
    ScopedCUDAGraphExec exec;
    std::size_t captured_nodes = 0;
    captureAndRunSingleNode(adm, s.stream, kWsGen, exec, &captured_nodes);
    ASSERT_EQ(captured_nodes, 1u) << "O(1)-in-lanes Region 1 must capture as exactly 1 CUDA kernel node!";

    const auto got_idx   = d_r_idx.download(s.stream);
    const auto got_w     = d_r_w.download(s.stream);
    const auto got_mixed = d_hc_mixed.download(s.stream);
    const auto rt_eids   = d_rt_eids.download(s.stream);
    const auto rt_parts  = d_rt_parts.download(s.stream);
    const auto rt_ws     = d_rt_ws.download(s.stream);
    const auto def_eids  = d_def_eids.download(s.stream);
    const auto def_parts = d_def_parts.download(s.stream);

    // 1. Validate runtime & deferred-verifier ledgers match Bank 1 (proving RCU ticket was honored!).
    for (int sidx = 0; sidx < kM * kTopK; ++sidx)
    {
        const int eid = static_cast<int>(got_idx[sidx]);
        const int owner = eid % 6;
        const int expected_part = (owner < 2) ? owner : -1;
        ASSERT_EQ(rt_eids[sidx], eid);
        ASSERT_EQ(rt_parts[sidx], expected_part);
        ASSERT_EQ(def_eids[sidx], eid);
        ASSERT_EQ(def_parts[sidx], expected_part);
        const float expected_lw = (owner == 0) ? got_w[sidx] : 0.0f;
        ASSERT_EQ(std::memcmp(&rt_ws[sidx], &expected_lw, sizeof(float)), 0);
    }

    // 2. Validate ALL 4 remote mapped lanes received exact metadata, hidden rows, and timeline release!
    std::size_t total_remote_entries = 0u;
    for (int l = 0; l < kLanes; ++l)
    {
        SCOPED_TRACE("lane=" + std::to_string(l));
        const int target = 2 + l;
        const auto ctrl = lane_bufs[l].ctrl.download(s.stream)[0];
        const auto grant = lane_bufs[l].grant.download(s.stream)[0];
        ASSERT_EQ(grant.state, static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active));
        ASSERT_EQ(grant.code, static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success));
        ASSERT_EQ(ctrl.buffers[bank_idx].dispatch_signal.value, expected_tl);
        ASSERT_EQ(ctrl.buffers[bank_idx].dispatch_descriptor.timeline, expected_tl);
        ASSERT_EQ(ctrl.buffers[bank_idx].dispatch_descriptor.placement_epoch, 7u);

        std::vector<std::int32_t> exp_rows, exp_offsets{0}, exp_eids, exp_orig, exp_comp;
        std::vector<float> exp_weights;
        for (int r = 0; r < kM; ++r)
        {
            const std::int32_t begin = static_cast<std::int32_t>(exp_eids.size());
            for (int sl = 0; sl < kTopK; ++sl)
            {
                const int sidx = r * kTopK + sl;
                const int eid = static_cast<int>(got_idx[sidx]);
                if ((eid % 6) == target)
                {
                    exp_eids.push_back(eid);
                    exp_weights.push_back(got_w[sidx]);
                    exp_orig.push_back(sidx);
                    exp_comp.push_back(static_cast<std::int32_t>(exp_rows.size()) * kTopK +
                                       (static_cast<std::int32_t>(exp_eids.size()) - 1 - begin));
                }
            }
            if (static_cast<std::int32_t>(exp_eids.size()) > begin)
            {
                exp_rows.push_back(r);
                exp_offsets.push_back(static_cast<std::int32_t>(exp_eids.size()));
            }
        }
        total_remote_entries += exp_eids.size();

        ASSERT_EQ(grant.live_rows, exp_rows.size());
        ASSERT_EQ(grant.live_entries, exp_eids.size());
        const auto got_rows    = lane_bufs[l].row_ids.download(s.stream);
        const auto got_offs    = lane_bufs[l].entry_offsets.download(s.stream);
        const auto got_eids_p  = lane_bufs[l].expert_ids.download(s.stream);
        const auto got_ws_p    = d_r_weights_pkt[l].download(s.stream);
        const auto got_orig_p  = lane_bufs[l].orig_slots.download(s.stream);
        const auto got_comp_p  = lane_bufs[l].compact_slots.download(s.stream);
        const auto got_hid_p   = lane_bufs[l].hidden.download(s.stream);

        for (std::size_t i = 0; i < exp_rows.size(); ++i)
        {
            ASSERT_EQ(got_rows[i], exp_rows[i]);
            ASSERT_EQ(std::memcmp(
                got_hid_p.data() + i * kH,
                got_mixed.data() + static_cast<std::size_t>(exp_rows[i]) * kH,
                static_cast<std::size_t>(kH) * sizeof(float)), 0)
                << "Compacted dispatch hidden row byte mismatch on lane " << l;
        }
        for (std::size_t i = 0; i <= exp_rows.size(); ++i)
            ASSERT_EQ(got_offs[i], exp_offsets[i]);
        for (std::size_t i = 0; i < exp_eids.size(); ++i)
        {
            ASSERT_EQ(got_eids_p[i], exp_eids[i]);
            ASSERT_EQ(std::memcmp(&got_ws_p[i], &exp_weights[i], sizeof(float)), 0);
            ASSERT_EQ(got_orig_p[i], exp_orig[i]);
            ASSERT_EQ(got_comp_p[i], exp_comp[i]);
        }
    }
    ASSERT_GT(total_remote_entries, 0u);

    // 3. Stage-1 empty live_rows = 0 replay proves anti-deadlock remote timeline publication!
    const std::uint32_t stage1 = 1u;
    const std::uint32_t bank1 = moeOverlayActivationBufferIndex(stage1);
    const std::uint64_t tl1 = moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(stage1));
    for (int l = 0; l < kLanes; ++l)
    {
        h_lane_descs[l].packet.stage_ordinal = stage1;
        h_lane_descs[l].packet.model_layer_index = 1;
        h_lane_descs[l].has_admission_wait = 0u;
        h_lane_descs[l].publication = {&lane_bufs[l].ctrl.ptr->buffers[bank1].dispatch_signal.value, tl1};
    }
    d_lane_descs.upload(h_lane_descs, s.stream);
    d_live_rows.upload({0}, s.stream);
    const auto adm_empty = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen);
    ScopedCUDAGraphExec exec_empty;
    captureAndRunSingleNode(adm_empty, s.stream, kWsGen, exec_empty);
    for (int l = 0; l < kLanes; ++l)
    {
        const auto ctrl1 = lane_bufs[l].ctrl.download(s.stream)[0];
        const auto grant1 = lane_bufs[l].grant.download(s.stream)[0];
        ASSERT_EQ(grant1.live_rows, 0u);
        ASSERT_EQ(grant1.live_entries, 0u);
        ASSERT_EQ(ctrl1.buffers[bank1].dispatch_signal.value, tl1);
    }
}

TEST(CUDAMappedGroupedVerifierHCFFNReplay, NativeCollectiveZeroPeerReturnFoldGateReplay)
{
    const int dev_id = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(dev_id);
    namespace rfg = llaminar2::cuda::mapped_overlay_return_fold_gate;

    ScopedCUDAStream s;
    constexpr int kH = 256;
    constexpr int kTopK = 10;

    auto runCase = [&](int row_cap, int live_rows, bool null_domain_assignment) {
        SCOPED_TRACE("row_cap=" + std::to_string(row_cap) +
                     " live_rows=" + std::to_string(live_rows) +
                     " null_domain=" + std::to_string(null_domain_assignment ? 1 : 0));
        const std::size_t slots = static_cast<std::size_t>(row_cap) * static_cast<std::size_t>(kTopK);
        std::vector<float> h_routes(slots * kH);
        std::vector<float> h_norm(static_cast<std::size_t>(row_cap) * kH);
        std::vector<float> h_gate_w(kH);
        std::vector<float> h_shared_in(static_cast<std::size_t>(row_cap) * kH);
        std::vector<std::int32_t> h_parts(slots);

        for (std::size_t i = 0; i < h_routes.size(); ++i)
            h_routes[i] = std::sin(0.017f * static_cast<float>(i + 1)) * 0.35f;
        for (std::size_t i = 0; i < h_norm.size(); ++i)
            h_norm[i] = std::cos(0.013f * static_cast<float>(i + 1)) * 0.25f;
        for (int c = 0; c < kH; ++c)
            h_gate_w[c] = std::sin(0.029f * static_cast<float>(c + 1)) * 0.18f;
        for (std::size_t i = 0; i < h_shared_in.size(); ++i)
            h_shared_in[i] = std::cos(0.023f * static_cast<float>(i + 1)) * 0.40f;
        // Include participant 0 (root), participant 1 (non-root continuation peer reduced via NCCL),
        // and -1 (remote follower) to verify peer_count == 0 never drops non-root participant routes!
        for (std::size_t sl = 0; sl < slots; ++sl)
            h_parts[sl] = (sl % 3u == 0u) ? 0 : ((sl % 3u == 1u) ? 1 : -1);

        DeviceArray<float> d_routes(h_routes.size());
        DeviceArray<float> d_dense_out(static_cast<std::size_t>(row_cap) * kH);
        DeviceArray<float> d_norm(h_norm.size());
        DeviceArray<float> d_gate_w(kH);
        DeviceArray<float> d_shared(h_shared_in.size());
        DeviceArray<float> d_combined(static_cast<std::size_t>(row_cap) * kH);
        DeviceArray<float> d_gate_factors(static_cast<std::size_t>(row_cap));
        DeviceArray<std::int32_t> d_parts(slots);
        DeviceArray<std::int32_t> d_val_status(1);
        DeviceArray<std::int32_t> d_live(1);

        d_routes.upload(h_routes, s.stream);
        d_norm.upload(h_norm, s.stream);
        d_gate_w.upload(h_gate_w, s.stream);
        d_shared.upload(h_shared_in, s.stream);
        d_parts.upload(h_parts, s.stream);
        d_live.upload({live_rows}, s.stream);
        // Pre-poison outputs to prove padded rows are zeroed cleanly.
        d_dense_out.upload(std::vector<float>(static_cast<std::size_t>(row_cap) * kH, 9.5f), s.stream);
        d_combined.upload(std::vector<float>(static_cast<std::size_t>(row_cap) * kH, -7.25f), s.stream);
        d_val_status.upload({99}, s.stream);

        rfg::MappedOverlayReturnFoldGateInvocation inv{};
        inv.row_capacity = row_cap;
        inv.top_k = kTopK;
        inv.d_model = kH;
        inv.live_rows = d_live.ptr;
        inv.has_route_fold = true;
        inv.route_consume = MoENodeLocalRouteConsumeLaunch{
            .peers = nullptr,
            .peer_count = 0u,
            .root_canonical_route_contributions = d_routes.ptr,
            .domain_assignment = null_domain_assignment
                ? MoEDomainRouteAssignmentLedger{}
                : MoEDomainRouteAssignmentLedger{
                      .participant_ids = d_parts.ptr,
                      .capacity = static_cast<std::uint32_t>(slots),
                  },
            .external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank,
            .dense_output = d_dense_out.ptr,
            .validation_status = d_val_status.ptr,
            .root_participant = 0,
            .physical_rows = static_cast<std::uint32_t>(row_cap),
            .top_k = static_cast<std::uint32_t>(kTopK),
            .d_model = static_cast<std::uint32_t>(kH),
            .ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant,
            .payload_precision = MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16,
        };
        inv.has_shared_gate = true;
        inv.normalized_input = d_norm.ptr;
        inv.shared_gate_inp = d_gate_w.ptr;
        inv.shared_output = d_shared.ptr;
        inv.combined_output = d_combined.ptr;
        inv.gate_factors_scratch = d_gate_factors.ptr;

        ASSERT_TRUE(rfg::prepareCUDAMappedOverlayReturnFoldGate(device, inv, 0u));

        cudaGraph_t graph = nullptr;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
        ASSERT_TRUE(rfg::launchCUDAMappedOverlayReturnFoldGate(device, inv, s.stream));
        requireCUDA(cudaStreamEndCapture(s.stream, &graph), "EndCapture");

        std::size_t node_count = 0;
        requireCUDA(cudaGraphGetNodes(graph, nullptr, &node_count), "cudaGraphGetNodes");
        ASSERT_EQ(node_count, 1u) << "Region 2 NativeCollective must capture as exactly 1 kernel node";

        ScopedCUDAGraphExec exec;
        requireCUDA(cudaGraphInstantiate(&exec.exec, graph, nullptr, nullptr, 0), "cudaGraphInstantiate");
        cudaGraphDestroy(graph);
        requireCUDA(cudaGraphLaunch(exec.exec, s.stream), "cudaGraphLaunch");

        const auto got_dense = d_dense_out.download(s.stream);
        const auto got_shared = d_shared.download(s.stream);
        const auto got_comb = d_combined.download(s.stream);
        const auto got_gate = d_gate_factors.download(s.stream);
        const auto got_status = d_val_status.download(s.stream);

        ASSERT_EQ(got_status[0], static_cast<std::int32_t>(MoENodeLocalRouteExchangeCode::Success));

        for (int r = 0; r < row_cap; ++r)
        {
            if (r >= live_rows)
            {
                for (int c = 0; c < kH; ++c)
                {
                    const std::size_t idx = static_cast<std::size_t>(r) * kH + c;
                    ASSERT_EQ(got_dense[idx], 0.0f);
                    ASSERT_EQ(got_shared[idx], 0.0f);
                    ASSERT_EQ(got_comb[idx], 0.0f);
                }
                continue;
            }
            double dot_ref = 0.0;
            for (int c = 0; c < kH; ++c)
                dot_ref += static_cast<double>(h_norm[static_cast<std::size_t>(r) * kH + c]) *
                           static_cast<double>(h_gate_w[c]);
            const float expected_gate = static_cast<float>(1.0 / (1.0 + std::exp(-dot_ref)));
            ASSERT_NEAR(got_gate[r], expected_gate, 1e-6f);
            for (int c = 0; c < kH; ++c)
            {
                float routed_ref = 0.0f;
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::size_t elem =
                        (static_cast<std::size_t>(r) * kTopK + k) * kH + c;
                    routed_ref += h_routes[elem];
                }
                const std::size_t out_idx = static_cast<std::size_t>(r) * kH + c;
                ASSERT_EQ(std::memcmp(&got_dense[out_idx], &routed_ref, sizeof(float)), 0)
                    << "NativeCollective 0-ULP mismatch at row=" << r << " col=" << c;
                const float exp_gated = got_gate[r] * h_shared_in[out_idx];
                const float exp_comb = routed_ref + exp_gated;
                ASSERT_EQ(std::memcmp(&got_shared[out_idx], &exp_gated, sizeof(float)), 0);
                ASSERT_EQ(std::memcmp(&got_comb[out_idx], &exp_comb, sizeof(float)), 0);
            }
        }
    };

    runCase(/*row_cap=*/1, /*live_rows=*/1, /*null_domain_assignment=*/true);
    runCase(/*row_cap=*/1, /*live_rows=*/1, /*null_domain_assignment=*/false);
    runCase(/*row_cap=*/16, /*live_rows=*/11, /*null_domain_assignment=*/true);
    runCase(/*row_cap=*/16, /*live_rows=*/11, /*null_domain_assignment=*/false);
    runCase(/*row_cap=*/16, /*live_rows=*/0, /*null_domain_assignment=*/true);
}

TEST(CUDAMappedGroupedVerifierHCFFNReplay, M1DecodeHistogramEmbeddedExternalAndQuarantineReplay)
{
    const int dev_id = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(dev_id);

    ScopedCUDAStream s;
    constexpr int kM = 1;
    constexpr int kH = 256;
    constexpr int kR = 64;
    constexpr int kE = 48;
    constexpr int kTopK = 6;
    constexpr int kFr = 64;
    constexpr int kFs = 64;
    constexpr std::uint64_t kWsGen = 0x55443322ULL;

    const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 701u, device, "hist_hc_down");
    const auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 702u, device, "hist_hc_up");
    const auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 703u, device, "hist_sh_g");
    const auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 704u, device, "hist_sh_u");
    const auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 705u, device, "hist_sh_d");
    const auto rt_g    = prepareQuantMatrix("Q4_K", kFr, kH, 706u, device, "hist_rt_g");
    const auto rt_u    = prepareQuantMatrix("Q4_K", kFr, kH, 707u, device, "hist_rt_u");
    const auto rt_d    = prepareQuantMatrix("Q5_K", kH, kFr, 708u, device, "hist_rt_d");

    DeviceArray<DeviceMoEOverlayEpochTicket> d_ticket(1);
    d_ticket.upload({DeviceMoEOverlayEpochTicket{.epoch = 3u, .selector = 0u}}, s.stream);
    std::vector<DeviceMoEPlacementBank> h_banks(2);
    h_banks[0].epoch = 3u;
    h_banks[1].epoch = 3u;
    for (int e = 0; e < kE; ++e)
    {
        const int owner = e % 3; // 0 = local CUDA root, 1 = peer CUDA, 2 = remote follower
        h_banks[0].local_compute_mask[e] = (owner == 0) ? 1u : 0u;
        h_banks[0].overlay_route_participant[e] = owner;
        h_banks[0].experts[e].owner_participant = owner;
        if (owner == 0)
        {
            h_banks[0].experts[e].weight_format = DeviceMoEWeightFormat::NativeQuantised;
            h_banks[0].experts[e].gate = rt_g.desc;
            h_banks[0].experts[e].up   = rt_u.desc;
            h_banks[0].experts[e].down = rt_d.desc;
        }
    }
    DeviceArray<DeviceMoEPlacementBank> d_banks(2);
    d_banks.upload(h_banks, s.stream);

    DeviceArray<std::int32_t> d_rt_eids(kTopK), d_rt_parts(kTopK);
    DeviceArray<float> d_rt_ws(kTopK);
    DeviceArray<DeviceMoERuntimeHistogramBank> d_ext_banks(2);
    d_ext_banks.zero(s.stream);
    DeviceArray<std::uint32_t> d_ext_active(1);
    d_ext_active.upload({0u}, s.stream);

    std::vector<DeviceMoELayerRuntime> h_rt_vec(1);
    auto &h_rt = h_rt_vec[0];
    std::memset(&h_rt, 0, sizeof(h_rt));
    h_rt.participant_id = 0u;
    h_rt.participant_count = 3u;
    h_rt.prefill_route_capacity = static_cast<std::uint32_t>(kTopK);
    h_rt.route_expert_ids = d_rt_eids.ptr;
    h_rt.route_weights = d_rt_ws.ptr;
    h_rt.route_participant_ids = d_rt_parts.ptr;
    h_rt.overlay_epoch_ticket = d_ticket.ptr;
    h_rt.overlay_placement_banks = d_banks.ptr;
    DeviceArray<DeviceMoELayerRuntime> d_rt(1);
    d_rt.upload(h_rt_vec, s.stream);

    DeviceArray<float> d_trunk(4u * kH), d_norm_gain(4u * kH);
    DeviceArray<std::uint16_t> d_router_w(static_cast<std::size_t>(kE) * kH);
    {
        std::vector<float> h_trunk(4u * kH);
        for (std::size_t i = 0; i < h_trunk.size(); ++i)
            h_trunk[i] = std::sin(0.015f * static_cast<float>(i + 1)) * 0.5f;
        std::vector<std::uint16_t> h_rw(static_cast<std::size_t>(kE) * kH);
        for (std::size_t i = 0; i < h_rw.size(); ++i)
            h_rw[i] = floatToHalfBits(std::cos(0.021f * static_cast<float>(i + 1)) * 0.15f);
        d_trunk.upload(h_trunk, s.stream);
        d_norm_gain.upload(std::vector<float>(4u * kH, 1.0f), s.stream);
        d_router_w.upload(h_rw, s.stream);
    }

    DeviceArray<float> d_hc_norm(4u * kH), d_hc_down_out(kR), d_hc_act_out(kR), d_hc_up_out(4u * kH);
    DeviceArray<float> d_hc_mixed(kH), d_r_idx(kTopK), d_r_w(kTopK), d_sh_out(kH);
    DeviceArray<float> d_partials(static_cast<std::size_t>(kTopK) * kH);
    DeviceArray<std::int32_t> d_live(1);
    d_live.upload({1}, s.stream);

    const std::size_t scratch_bytes =
        mgv::mappedGroupedVerifierHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
    DeviceArray<unsigned char> d_scratch(scratch_bytes);

    mgv::MappedGroupedVerifierHCFFNInvocation inv{};
    inv.row_capacity = kM;
    inv.live_rows = d_live.ptr;
    inv.hidden = kH;
    inv.low_rank = kR;
    inv.num_experts = kE;
    inv.top_k = kTopK;
    inv.routed_intermediate = kFr;
    inv.shared_intermediate = kFs;
    inv.hc_eps = 1e-6f;
    inv.norm_topk_prob = true;
    inv.route_publication = mgv::MappedRoutePublicationMode::Preweighted;
    inv.publish_runtime_route_ledger = true;
    inv.filter_to_local_runtime_experts = true;
    inv.collect_decode_histogram = true;
    inv.trunk_out = d_trunk.ptr;
    inv.hc_norm_gain = d_norm_gain.ptr;
    inv.hc_normalized_out = d_hc_norm.ptr;
    inv.hc_down = makeVerifierProj(hc_down.desc, d_hc_down_out.ptr, 16);
    inv.hc_activated_down_out = d_hc_act_out.ptr;
    inv.hc_up_weights = hc_up.desc;
    inv.hc_read_logits_out = d_hc_up_out.ptr;
    inv.hc_mixed_out = d_hc_mixed.ptr;
    inv.router_weights_alt.encoding = mgv::WeightEncoding::FP16;
    inv.router_weights_alt.floating_weights = d_router_w.ptr;
    inv.router_weights_alt.n = kE;
    inv.router_weights_alt.k = kH;
    inv.routing_indices_out = d_r_idx.ptr;
    inv.routing_weights_out = d_r_w.ptr;
    inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
    inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
    inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, kFs / 32);
    inv.shared_output = d_sh_out.ptr;
    inv.runtime_layer = d_rt.ptr;
    inv.routed_gate_up_codebook_mask = (1ULL << rt_g.desc.codebook_id);
    inv.routed_down_codebook_mask = (1ULL << rt_d.desc.codebook_id);
    inv.routed_gate_up_k_partitions = 16;
    inv.routed_down_k_partitions = kFr / 32;
    inv.route_partials = d_partials.ptr;
    inv.scratch = d_scratch.ptr;
    inv.scratch_bytes = scratch_bytes;

    const auto adm = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen);
    ScopedCUDAGraphExec exec;
    std::size_t captured_nodes = 0;
    captureAndRunSingleNode(adm, s.stream, kWsGen, exec, &captured_nodes);
    ASSERT_EQ(captured_nodes, 1u);

    const auto got_idx = d_r_idx.download(s.stream);
    std::vector<std::uint64_t> exp_sel(kE, 0u), exp_loc(kE, 0u);
    for (int k = 0; k < kTopK; ++k)
    {
        const int eid = static_cast<int>(got_idx[k]);
        ASSERT_GE(eid, 0);
        ASSERT_LT(eid, kE);
        exp_sel[eid] += 1u;
        if ((eid % 3) == 0)
            exp_loc[eid] += 1u;
    }

    // Phase 1: Embedded decode_histogram / decode_local_histogram.
    {
        const auto rt_out = d_rt.download(s.stream)[0];
        for (int e = 0; e < kE; ++e)
        {
            ASSERT_EQ(rt_out.decode_histogram[e], exp_sel[e]) << "embedded sel mismatch e=" << e;
            ASSERT_EQ(rt_out.decode_local_histogram[e], exp_loc[e]) << "embedded loc mismatch e=" << e;
        }
    }

    // Phase 2: External double-buffered runtime_histogram_banks (bank 0, then bank 1).
    h_rt.runtime_histogram_banks = d_ext_banks.ptr;
    h_rt.runtime_histogram_active_bank = d_ext_active.ptr;
    d_rt.upload(h_rt_vec, s.stream);

    d_ext_active.upload({0u}, s.stream);
    requireCUDA(cudaGraphLaunch(exec.exec, s.stream), "launch bank 0");
    d_ext_active.upload({1u}, s.stream);
    requireCUDA(cudaGraphLaunch(exec.exec, s.stream), "launch bank 1");

    // Phase 3: Quarantine bit suppresses writes on bank 1.
    d_ext_active.upload({moe_runtime_abi::kHistogramWriterQuarantineBit | 1u}, s.stream);
    requireCUDA(cudaGraphLaunch(exec.exec, s.stream), "launch quarantined bank 1");

    // Phase 4: live_rows = 0 does not increment active bank 0.
    d_ext_active.upload({0u}, s.stream);
    d_live.upload({0}, s.stream);
    requireCUDA(cudaGraphLaunch(exec.exec, s.stream), "launch live_rows=0");

    const auto banks_out = d_ext_banks.download(s.stream);
    for (int e = 0; e < kE; ++e)
    {
        ASSERT_EQ(banks_out[0].selected[0][e], exp_sel[e]) << "ext bank0 sel mismatch e=" << e;
        ASSERT_EQ(banks_out[0].local[0][e], exp_loc[e]) << "ext bank0 loc mismatch e=" << e;
        ASSERT_EQ(banks_out[1].selected[0][e], exp_sel[e]) << "ext bank1 sel mismatch e=" << e;
        ASSERT_EQ(banks_out[1].local[0][e], exp_loc[e]) << "ext bank1 loc mismatch e=" << e;
    }
}

TEST(CUDAMappedGroupedVerifierHCFFNReplay, PeerMappedSparseRouteAndSharedPublishToReturnFoldGateReplay)
{
    const int dev_id = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(dev_id);
    namespace rfg = llaminar2::cuda::mapped_overlay_return_fold_gate;

    ScopedCUDAStream s;
    constexpr int kH = 256;
    constexpr int kR = 64;
    constexpr int kE = 48;
    constexpr int kTopK = 6;
    constexpr int kFr = 64;
    constexpr int kFs = 64;
    constexpr std::uint64_t kWsGen = 0x77665544ULL;

    const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 801u, device, "peer_hc_down");
    const auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 802u, device, "peer_hc_up");
    const auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 803u, device, "peer_sh_g");
    const auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 804u, device, "peer_sh_u");
    const auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 805u, device, "peer_sh_d");
    const auto rt_g    = prepareQuantMatrix("Q4_K", kFr, kH, 806u, device, "peer_rt_g");
    const auto rt_u    = prepareQuantMatrix("Q4_K", kFr, kH, 807u, device, "peer_rt_u");
    const auto rt_d    = prepareQuantMatrix("Q5_K", kH, kFr, 808u, device, "peer_rt_d");

    auto runPair = [&](int kM, int live_m) {
        SCOPED_TRACE("M=" + std::to_string(kM) + " live=" + std::to_string(live_m));
        const std::uint32_t total_slots = static_cast<std::uint32_t>(kM * kTopK);

        DeviceArray<DeviceMoEOverlayEpochTicket> d_ticket(1);
        d_ticket.upload({DeviceMoEOverlayEpochTicket{.epoch = 5u, .selector = 0u}}, s.stream);
        std::vector<DeviceMoEPlacementBank> h_banks(2);
        h_banks[0].epoch = 5u;
        for (int e = 0; e < kE; ++e)
        {
            const int owner = e % 3; // 0 = root, 1 = peer (this Region-1 launch), 2 = remote
            h_banks[0].local_compute_mask[e] = (owner == 1) ? 1u : 0u;
            h_banks[0].overlay_route_participant[e] = owner;
            h_banks[0].experts[e].owner_participant = (owner < 2) ? owner : -1;
            if (owner == 1)
            {
                h_banks[0].experts[e].weight_format = DeviceMoEWeightFormat::NativeQuantised;
                h_banks[0].experts[e].gate = rt_g.desc;
                h_banks[0].experts[e].up   = rt_u.desc;
                h_banks[0].experts[e].down = rt_d.desc;
            }
        }
        DeviceArray<DeviceMoEPlacementBank> d_banks(2);
        d_banks.upload(h_banks, s.stream);

        DeviceArray<std::int32_t> d_rt_eids(total_slots), d_rt_parts(total_slots);
        DeviceArray<float> d_rt_ws(total_slots);
        // Pre-poison route_participant_ids with stale 1s to verify live_m == 0 never fails validation!
        d_rt_parts.upload(std::vector<std::int32_t>(total_slots, 1), s.stream);

        std::vector<DeviceMoELayerRuntime> h_rt_vec(1);
        auto &h_rt = h_rt_vec[0];
        std::memset(&h_rt, 0, sizeof(h_rt));
        h_rt.participant_id = 1u;
        h_rt.participant_count = 2u;
        h_rt.prefill_route_capacity = total_slots;
        h_rt.route_expert_ids = d_rt_eids.ptr;
        h_rt.route_weights = d_rt_ws.ptr;
        h_rt.route_participant_ids = d_rt_parts.ptr;
        h_rt.overlay_epoch_ticket = d_ticket.ptr;
        h_rt.overlay_placement_banks = d_banks.ptr;
        DeviceArray<DeviceMoELayerRuntime> d_rt(1);
        d_rt.upload(h_rt_vec, s.stream);

        DeviceArray<float> d_trunk(static_cast<std::size_t>(kM) * 4u * kH), d_norm_gain(4u * kH);
        DeviceArray<std::uint16_t> d_router_w(static_cast<std::size_t>(kE) * kH);
        {
            std::vector<float> h_trunk(static_cast<std::size_t>(kM) * 4u * kH);
            for (std::size_t i = 0; i < h_trunk.size(); ++i)
                h_trunk[i] = std::sin(0.013f * static_cast<float>(i + 1)) * 0.55f;
            std::vector<std::uint16_t> h_rw(static_cast<std::size_t>(kE) * kH);
            for (std::size_t i = 0; i < h_rw.size(); ++i)
                h_rw[i] = floatToHalfBits(std::cos(0.017f * static_cast<float>(i + 1)) * 0.14f);
            d_trunk.upload(h_trunk, s.stream);
            d_norm_gain.upload(std::vector<float>(4u * kH, 1.0f), s.stream);
            d_router_w.upload(h_rw, s.stream);
        }

        DeviceArray<float> d_hc_norm(static_cast<std::size_t>(kM) * 4u * kH);
        DeviceArray<float> d_hc_down_out(static_cast<std::size_t>(kM) * kR);
        DeviceArray<float> d_hc_act_out(static_cast<std::size_t>(kM) * kR);
        DeviceArray<float> d_hc_up_out(static_cast<std::size_t>(kM) * 4u * kH);
        DeviceArray<float> d_hc_mixed(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_r_idx(total_slots), d_r_w(total_slots);
        DeviceArray<float> d_peer_sh_out(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_peer_partials(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<std::int32_t> d_live(1);
        d_live.upload({live_m}, s.stream);

        // Node-local peer exchange lane (participant 1 -> root 0).
        DeviceArray<MoENodeLocalRouteLaneControl> d_ctrl(1);
        MoENodeLocalRouteLaneControl h_ctrl{};
        h_ctrl.magic = kMoENodeLocalRouteExchangeMagic;
        h_ctrl.version = kMoENodeLocalRouteExchangeVersion;
        h_ctrl.state = static_cast<std::uint32_t>(MoENodeLocalRouteExchangeState::Ready);
        h_ctrl.code = static_cast<std::uint32_t>(MoENodeLocalRouteExchangeCode::Success);
        h_ctrl.producer_participant = 1;
        h_ctrl.root_participant = 0;
        h_ctrl.route_capacity = total_slots;
        h_ctrl.d_model = kH;
        h_ctrl.produced_epoch = 0u;
        h_ctrl.consumed_epoch = 0u;
        d_ctrl.upload({h_ctrl}, s.stream);

        DeviceArray<std::uint64_t> d_slot_epochs(total_slots);
        d_slot_epochs.zero(s.stream);
        DeviceArray<float> d_lane_routes(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_lane_shared(static_cast<std::size_t>(kM) * kH);
        d_lane_routes.zero(s.stream);
        d_lane_shared.zero(s.stream);

        MoENodeLocalRoutePeerDeviceBinding h_lane{};
        h_lane.control = d_ctrl.ptr;
        h_lane.slot_epochs = d_slot_epochs.ptr;
        h_lane.route_payload = d_lane_routes.ptr;
        h_lane.mapped_route_payload = d_lane_routes.ptr;
        h_lane.shared_payload = d_lane_shared.ptr;
        h_lane.mapped_shared_payload = d_lane_shared.ptr;
        h_lane.producer_participant = 1;
        h_lane.route_capacity = total_slots;
        h_lane.d_model = kH;

        const std::size_t scratch_bytes =
            mgv::mappedGroupedVerifierHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
        DeviceArray<unsigned char> d_scratch(scratch_bytes);

        mgv::MappedGroupedVerifierHCFFNInvocation inv1{};
        inv1.row_capacity = kM;
        inv1.live_rows = d_live.ptr;
        inv1.hidden = kH;
        inv1.low_rank = kR;
        inv1.num_experts = kE;
        inv1.top_k = kTopK;
        inv1.routed_intermediate = kFr;
        inv1.shared_intermediate = kFs;
        inv1.hc_eps = 1e-6f;
        inv1.norm_topk_prob = true;
        inv1.route_publication = mgv::MappedRoutePublicationMode::Preweighted;
        inv1.publish_runtime_route_ledger = true;
        inv1.filter_to_local_runtime_experts = true;
        inv1.trunk_out = d_trunk.ptr;
        inv1.hc_norm_gain = d_norm_gain.ptr;
        inv1.hc_normalized_out = d_hc_norm.ptr;
        inv1.hc_down = makeVerifierProj(hc_down.desc, d_hc_down_out.ptr, 16);
        inv1.hc_activated_down_out = d_hc_act_out.ptr;
        inv1.hc_up_weights = hc_up.desc;
        inv1.hc_read_logits_out = d_hc_up_out.ptr;
        inv1.hc_mixed_out = d_hc_mixed.ptr;
        inv1.router_weights_alt.encoding = mgv::WeightEncoding::FP16;
        inv1.router_weights_alt.floating_weights = d_router_w.ptr;
        inv1.router_weights_alt.n = kE;
        inv1.router_weights_alt.k = kH;
        inv1.routing_indices_out = d_r_idx.ptr;
        inv1.routing_weights_out = d_r_w.ptr;
        inv1.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
        inv1.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
        inv1.shared_down = makeVerifierProj(sh_d.desc, d_peer_sh_out.ptr, kFs / 32);
        inv1.shared_output = d_peer_sh_out.ptr;
        inv1.runtime_layer = d_rt.ptr;
        inv1.routed_gate_up_codebook_mask = (1ULL << rt_g.desc.codebook_id);
        inv1.routed_down_codebook_mask = (1ULL << rt_d.desc.codebook_id);
        inv1.routed_gate_up_k_partitions = 16;
        inv1.routed_down_k_partitions = kFr / 32;
        inv1.route_partials = d_peer_partials.ptr;
        inv1.has_node_local_publish = true;
        inv1.node_local_publish_shared = true;
        inv1.node_local_publish = MoENodeLocalRoutePublishLaunch{
            .lane = h_lane,
            .canonical_route_contributions = d_peer_partials.ptr,
            .domain_assignment = {.participant_ids = d_rt_parts.ptr, .capacity = total_slots},
            .live_route_slots = total_slots,
            .ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant,
            .payload_precision = MoENodeLocalRoutePayloadPrecision::FP32,
        };
        inv1.scratch = d_scratch.ptr;
        inv1.scratch_bytes = scratch_bytes;

        const auto adm1 = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv1, kWsGen);
        ScopedCUDAGraphExec exec1;
        captureAndRunSingleNode(adm1, s.stream, kWsGen, exec1);

        // Now run Region 2 on root (participant 0) consuming peer 1's routes + shared_payload!
        std::vector<float> h_root_routes(static_cast<std::size_t>(total_slots) * kH);
        std::vector<float> h_root_sh(static_cast<std::size_t>(kM) * kH);
        std::vector<float> h_gate_w(kH, 0.0f); // sigmoid(0) = 0.5 exact!
        for (std::size_t i = 0; i < h_root_routes.size(); ++i)
            h_root_routes[i] = std::sin(0.031f * static_cast<float>(i + 1)) * 0.25f;
        for (std::size_t i = 0; i < h_root_sh.size(); ++i)
            h_root_sh[i] = std::cos(0.027f * static_cast<float>(i + 1)) * 0.3f;

        DeviceArray<float> d_root_routes(h_root_routes.size());
        DeviceArray<float> d_root_sh(h_root_sh.size());
        DeviceArray<float> d_gate_w(kH);
        DeviceArray<float> d_dense_out(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_combined(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_gate_scratch(kM);
        DeviceArray<MoENodeLocalRoutePeerDeviceBinding> d_peers(1);
        DeviceArray<std::int32_t> d_val_status(1);

        d_root_routes.upload(h_root_routes, s.stream);
        d_root_sh.upload(h_root_sh, s.stream);
        d_gate_w.upload(h_gate_w, s.stream);
        d_peers.upload({h_lane}, s.stream);
        d_val_status.upload({99}, s.stream);

        rfg::MappedOverlayReturnFoldGateInvocation inv2{};
        inv2.row_capacity = kM;
        inv2.top_k = kTopK;
        inv2.d_model = kH;
        inv2.live_rows = d_live.ptr;
        inv2.has_route_fold = true;
        inv2.route_consume = MoENodeLocalRouteConsumeLaunch{
            .peers = d_peers.ptr,
            .peer_count = 1u,
            .root_canonical_route_contributions = d_root_routes.ptr,
            .domain_assignment = {.participant_ids = d_rt_parts.ptr, .capacity = total_slots},
            .external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank,
            .dense_output = d_dense_out.ptr,
            .validation_status = d_val_status.ptr,
            .root_participant = 0,
            .physical_rows = static_cast<std::uint32_t>(kM),
            .top_k = static_cast<std::uint32_t>(kTopK),
            .d_model = static_cast<std::uint32_t>(kH),
            .ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant,
            .payload_precision = MoENodeLocalRoutePayloadPrecision::FP32,
        };
        inv2.has_shared_gate = true;
        inv2.fuse_peer_shared_reduce = true;
        inv2.normalized_input = d_hc_mixed.ptr;
        inv2.shared_gate_inp = d_gate_w.ptr;
        inv2.shared_output = d_root_sh.ptr;
        inv2.combined_output = d_combined.ptr;
        inv2.gate_factors_scratch = d_gate_scratch.ptr;

        ASSERT_TRUE(rfg::prepareCUDAMappedOverlayReturnFoldGate(device, inv2, 0u));
        cudaGraph_t g2 = nullptr;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture R2");
        ASSERT_TRUE(rfg::launchCUDAMappedOverlayReturnFoldGate(device, inv2, s.stream));
        requireCUDA(cudaStreamEndCapture(s.stream, &g2), "EndCapture R2");
        ScopedCUDAGraphExec exec2;
        requireCUDA(cudaGraphInstantiate(&exec2.exec, g2, nullptr, nullptr, 0), "Instantiate R2");
        cudaGraphDestroy(g2);
        requireCUDA(cudaGraphLaunch(exec2.exec, s.stream), "Launch R2");

        const auto status = d_val_status.download(s.stream)[0];
        const auto ctrl_after = d_ctrl.download(s.stream)[0];
        const auto got_parts = d_rt_parts.download(s.stream);
        const auto got_epochs = d_slot_epochs.download(s.stream);
        std::ostringstream diag;
        diag << "shard=" << static_cast<int>(adm1.shard)
             << " prod=" << ctrl_after.produced_epoch
             << " cons=" << ctrl_after.consumed_epoch
             << " code=" << ctrl_after.code
             << " parts=[";
        for (std::size_t i = 0; i < got_parts.size(); ++i) diag << (i ? "," : "") << got_parts[i];
        diag << "] epochs=[";
        for (std::size_t i = 0; i < got_epochs.size(); ++i) diag << (i ? "," : "") << got_epochs[i];
        diag << "]";
        ASSERT_EQ(status, static_cast<std::int32_t>(MoENodeLocalRouteExchangeCode::Success)) << diag.str();
        ASSERT_EQ(ctrl_after.produced_epoch, 1u);
        ASSERT_EQ(ctrl_after.consumed_epoch, 1u);

        const auto got_peer_p = d_peer_partials.download(s.stream);
        const auto got_peer_sh = d_peer_sh_out.download(s.stream);
        const auto got_dense = d_dense_out.download(s.stream);
        const auto got_sh_gated = d_root_sh.download(s.stream);
        const auto got_comb = d_combined.download(s.stream);

        for (int r = 0; r < kM; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                const std::size_t out_idx = static_cast<std::size_t>(r) * kH + c;
                if (r >= live_m)
                {
                    ASSERT_EQ(got_dense[out_idx], 0.0f);
                    ASSERT_EQ(got_sh_gated[out_idx], 0.0f);
                    ASSERT_EQ(got_comb[out_idx], 0.0f);
                    continue;
                }
                float routed_ref = 0.0f;
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::uint32_t slot = static_cast<std::uint32_t>(r * kTopK + k);
                    const std::size_t elem = static_cast<std::size_t>(slot) * kH + c;
                    const float contrib = (got_parts[slot] == 1) ? got_peer_p[elem] : h_root_routes[elem];
                    routed_ref = routed_ref + contrib;
                }
                const float sh_sum = h_root_sh[out_idx] + got_peer_sh[out_idx];
                const float sh_gated = 0.5f * sh_sum;
                const float comb_ref = routed_ref + sh_gated;
                ASSERT_EQ(std::memcmp(&got_dense[out_idx], &routed_ref, sizeof(float)), 0);
                ASSERT_EQ(std::memcmp(&got_sh_gated[out_idx], &sh_gated, sizeof(float)), 0);
                ASSERT_EQ(std::memcmp(&got_comb[out_idx], &comb_ref, sizeof(float)), 0);
            }
        }
    };

    runPair(/*kM=*/1, /*live_m=*/1);
    runPair(/*kM=*/16, /*live_m=*/11);
    runPair(/*kM=*/16, /*live_m=*/0);
}

/**
 * @test Shifted MTP prefill on narrow projections (e.g. blk.48 wk/wv N=512, K=2560, M=256)
 *       must capture into ONE single `DirectPublish` kernel node (not fragmented KPAR+reduce
 *       tiles when KPAR scratch fits < M rows) and match serial M=1 bit-for-bit (0-ULP).
 */
TEST(CUDAMappedGroupedVerifierHCFFNReplay, ShiftedPrefillNarrowDirectPublishSingleLaunchReplay)
{
    const int dev_ord = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(dev_ord);
    ScopedCUDAStream s;

    constexpr int kM = 256;
    constexpr int kN = 512;
    constexpr int kK = 2560;
    constexpr int kBlocks = kK / 32;

    const auto w = prepareQuantMatrix("Q8_0", kN, kK, 9123u, device, "mtp_shifted_wk_q8");
    const auto meta = native_quantised_scale::metadataPlanes(w.desc);

    std::vector<int8_t> h_a(static_cast<std::size_t>(kM) * kK);
    std::vector<float> h_sa(static_cast<std::size_t>(kM) * kBlocks);
    for (std::size_t i = 0; i < h_a.size(); ++i)
        h_a[i] = static_cast<int8_t>(static_cast<int>((i * 37u + 11u) % 251u) - 125);
    for (std::size_t i = 0; i < h_sa.size(); ++i)
        h_sa[i] = 0.01f + 0.002f * static_cast<float>((i * 19u) % 17u);

    DeviceArray<int8_t> d_a(h_a.size());
    DeviceArray<float> d_sa(h_sa.size());
    DeviceArray<float> d_out_grouped(static_cast<std::size_t>(kM) * kN);
    DeviceArray<float> d_out_serial(static_cast<std::size_t>(kM) * kN);
    // Deliberately size KPAR partials for 16 rows (matching production verifier envelope),
    // which would fragment M=256 into 16*(producer+reducer)=32 nodes without DirectPublish!
    DeviceArray<float> d_kpar(static_cast<std::size_t>(16u) * 64u * kN);
    d_a.upload(h_a, s.stream);
    d_sa.upload(h_sa, s.stream);
    d_out_grouped.zero(s.stream);
    d_out_serial.zero(s.stream);

    CUDAGemvContext *gemv_ctx = cudaGemvContext_create(dev_ord);
    ASSERT_NE(gemv_ctx, nullptr);
    struct GemvCtxGuard { CUDAGemvContext *c; ~GemvCtxGuard() { cudaGemvContext_destroy(c); } } ctx_guard{gemv_ctx};
    cudaGemvContext_bindWorkspace(gemv_ctx, d_kpar.ptr, d_kpar.count * sizeof(float));

    const int prev_m1_cfg = cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config();
    struct M1CfgGuard { int prev; ~M1CfgGuard() { cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(prev); } } cfg_guard{prev_m1_cfg};
    cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(1);

    // Capture M=256 grouped decode-equivalent call and assert EXACTLY 1 kernel node!
    const DeviceRowRange full_rows = DeviceRowRange::fullyActive(kM);
    cudaGraph_t graph = nullptr;
    requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture DirectPublish");
    const bool launched = cudaNativeQuantisedGemvTuned_small_m_fp32_withPolicy(
        d_a.ptr, w.desc.payload, meta, d_out_grouped.ptr, d_sa.ptr,
        kM, kN, kK, 1.0f, 0.0f, nullptr, nullptr,
        static_cast<uint8_t>(w.desc.codebook_id),
        static_cast<uint8_t>(w.desc.source_codebook_id),
        dev_ord, s.stream, gemv_ctx, nullptr, &full_rows);
    requireCUDA(cudaStreamEndCapture(s.stream, &graph), "EndCapture DirectPublish");
    ASSERT_TRUE(launched);

    std::size_t captured_nodes = 0u;
    requireCUDA(cudaGraphGetNodes(graph, nullptr, &captured_nodes), "cudaGraphGetNodes DirectPublish");
    EXPECT_EQ(captured_nodes, 1u);

    ScopedCUDAGraphExec exec;
    requireCUDA(cudaGraphInstantiate(&exec.exec, graph, nullptr, nullptr, 0), "Instantiate DirectPublish");
    cudaGraphDestroy(graph);
    requireCUDA(cudaGraphLaunch(exec.exec, s.stream), "Launch DirectPublish");

    // Reference serial M=1 for representative rows across every 16-row tile.
    const std::array<int, 6> check_rows{{0, 1, 15, 64, 129, 255}};
    for (int r : check_rows)
    {
        ASSERT_TRUE(cudaNativeQuantisedGemvTuned_fp32_withPolicy(
            d_a.ptr + static_cast<std::size_t>(r) * kK,
            w.desc.payload, meta,
            d_out_serial.ptr + static_cast<std::size_t>(r) * kN,
            d_sa.ptr + static_cast<std::size_t>(r) * kBlocks,
            kN, kK, 1.0f, 0.0f, nullptr, nullptr,
            static_cast<uint8_t>(w.desc.codebook_id),
            static_cast<uint8_t>(w.desc.source_codebook_id),
            dev_ord, s.stream, gemv_ctx, nullptr));
    }

    const auto got = d_out_grouped.download(s.stream);
    const auto ref = d_out_serial.download(s.stream);
    for (int r : check_rows)
    {
        const std::size_t off = static_cast<std::size_t>(r) * kN;
        ASSERT_EQ(std::memcmp(got.data() + off, ref.data() + off, kN * sizeof(float)), 0)
            << "row=" << r << " drifted from serial M=1";
    }
}

/**
 * @brief Prove whole-expert TieredOverlay (`Fr=640`, `down_k_partitions=16`, `bps=2`,
 *        `!rt_bps1`) with `Q4_K` gate/up + `Q6_K` down dispatches specialized `ShardQ45a`
 *        (NOT `GeneralCompat`) and matches `GeneralCompat` (`dispatchVerifierReduceTile`)
 *        bit-for-bit (`0-ULP`) across `M=1` and `M=4` inside captured graphs!
 */
TEST(CUDAMappedGroupedVerifierHCFFNReplay, WholeExpertFr640SpecializedShardPartitionedDownReplay)
{
    const int dev_ord = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(dev_ord);
    ScopedCUDAStream s;

    constexpr int kM = 4;
    constexpr int kH = 512;
    constexpr int kR = 64;
    constexpr int kE = 8;
    constexpr int kTopK = 4;
    constexpr int kFr = 640; // 20 K32 blocks with kb=16 -> bps=2 (!rt_bps1)
    constexpr int kFs = 256; // 8 K32 blocks with kb=8 -> sh_bps1=true
    constexpr std::uint64_t kWsGen = 0x51A46400001ULL;

    const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 401u, device, "fr640_hc_dn");
    const auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 402u, device, "fr640_hc_up");
    const auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 403u, device, "fr640_sh_g");
    const auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 404u, device, "fr640_sh_u");
    const auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 405u, device, "fr640_sh_d");
    const auto rt_g    = prepareQuantMatrix("Q4_K", kFr, kH, 406u, device, "fr640_rt_g");
    const auto rt_u    = prepareQuantMatrix("Q4_K", kFr, kH, 407u, device, "fr640_rt_u");
    const auto rt_d    = prepareQuantMatrix("Q6_K", kH, kFr, 408u, device, "fr640_rt_d");

    std::vector<float> h_trunk(static_cast<std::size_t>(kM) * 4 * kH);
    for (std::size_t i = 0; i < h_trunk.size(); ++i)
        h_trunk[i] = 0.25f * std::sin(static_cast<float>(i + 501u) * 0.013f);
    std::vector<float> h_gain(kH, 1.0f);
    std::vector<float> h_rtr_f32(static_cast<std::size_t>(kE) * kH);
    for (std::size_t i = 0; i < h_rtr_f32.size(); ++i)
        h_rtr_f32[i] = 0.35f * std::cos(static_cast<float>(i + 502u) * 0.017f);
    std::vector<std::uint16_t> h_rtr_f16(h_rtr_f32.size());
    for (std::size_t i = 0; i < h_rtr_f32.size(); ++i)
    {
        __half hv = __float2half(h_rtr_f32[i]);
        std::memcpy(&h_rtr_f16[i], &hv, sizeof(hv));
    }

    DeviceArray<float> d_trunk(h_trunk.size());
    DeviceArray<float> d_gain(kH);
    DeviceArray<std::uint16_t> d_rtr(h_rtr_f16.size());
    d_trunk.upload(h_trunk, s.stream);
    d_gain.upload(h_gain, s.stream);
    d_rtr.upload(h_rtr_f16, s.stream);

    std::vector<DeviceNativeQuantisedMatrixDesc> h_dg(kE, rt_g.desc), h_du(kE, rt_u.desc), h_dd(kE, rt_d.desc);
    DeviceArray<DeviceNativeQuantisedMatrixDesc> d_dg(kE), d_du(kE), d_dd(kE);
    d_dg.upload(h_dg, s.stream);
    d_du.upload(h_du, s.stream);
    d_dd.upload(h_dd, s.stream);

    std::vector<std::uint8_t> h_local_mask(kE, 1u);
    h_local_mask[1] = 0u;
    h_local_mask[5] = 0u;
    DeviceArray<std::uint8_t> d_local_mask(kE);
    d_local_mask.upload(h_local_mask, s.stream);

    DeviceArray<std::int32_t> d_live(1);
    const std::size_t scratch_bytes =
        mgv::mappedGroupedVerifierHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);

    auto run_variant = [&](std::uint64_t gu_mask, std::uint64_t dn_mask, int live_rows,
                           mgv::PrefillHCFFNCodebookShard *out_shard,
                           std::vector<float> &out_partials, std::vector<float> &out_shared) {
        d_live.upload(std::vector<std::int32_t>{live_rows}, s.stream);
        DeviceArray<float> d_hc_norm(static_cast<std::size_t>(kM) * 4 * kH);
        DeviceArray<float> d_hc_dn(static_cast<std::size_t>(kM) * kR);
        DeviceArray<float> d_hc_act(static_cast<std::size_t>(kM) * kR);
        DeviceArray<float> d_hc_up(static_cast<std::size_t>(kM) * 4 * kH);
        DeviceArray<float> d_hc_mix(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_r_idx(kM * kTopK), d_r_w(kM * kTopK);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_partials(static_cast<std::size_t>(kM) * kTopK * kH);
        DeviceArray<unsigned char> d_scratch(scratch_bytes);
        d_sh_out.zero(s.stream);
        d_partials.zero(s.stream);

        mgv::MappedGroupedVerifierHCFFNInvocation inv{};
        inv.row_capacity = kM;
        inv.live_rows = d_live.ptr;
        inv.hidden = kH;
        inv.low_rank = kR;
        inv.num_experts = kE;
        inv.top_k = kTopK;
        inv.routed_intermediate = kFr;
        inv.shared_intermediate = kFs;
        inv.hc_eps = 1e-6f;
        inv.norm_topk_prob = true;
        inv.route_publication = mgv::MappedRoutePublicationMode::Preweighted;
        inv.filter_to_local_runtime_experts = true;
        inv.trunk_out = d_trunk.ptr;
        inv.hc_norm_gain = d_gain.ptr;
        inv.hc_normalized_out = d_hc_norm.ptr;
        inv.hc_down = makeVerifierProj(hc_down.desc, d_hc_dn.ptr, 16);
        inv.hc_activated_down_out = d_hc_act.ptr;
        inv.hc_up_weights = hc_up.desc;
        inv.hc_read_logits_out = d_hc_up.ptr;
        inv.hc_mixed_out = d_hc_mix.ptr;
        inv.router_weights_alt.encoding = mgv::WeightEncoding::FP16;
        inv.router_weights_alt.floating_weights = d_rtr.ptr;
        inv.router_weights_alt.n = kE;
        inv.router_weights_alt.k = kH;
        inv.routing_indices_out = d_r_idx.ptr;
        inv.routing_weights_out = d_r_w.ptr;
        inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
        inv.shared_up = makeVerifierProj(sh_u.desc, nullptr, 16);
        inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, kFs / 32);
        inv.shared_output = d_sh_out.ptr;
        inv.direct_gate_descs = d_dg.ptr;
        inv.direct_up_descs = d_du.ptr;
        inv.direct_down_descs = d_dd.ptr;
        inv.direct_local_mask = d_local_mask.ptr;
        inv.routed_gate_up_codebook_mask = gu_mask;
        inv.routed_down_codebook_mask = dn_mask;
        inv.routed_gate_up_k_partitions = 16;
        inv.routed_down_k_partitions = 16; // 16 < 640/32=20 -> bps=2 (!rt_bps1)
        inv.route_partials = d_partials.ptr;
        inv.scratch = d_scratch.ptr;
        inv.scratch_bytes = scratch_bytes;

        const auto adm = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen);
        *out_shard = adm.shard;
        ScopedCUDAGraphExec exec;
        std::size_t nodes = 0u;
        captureAndRunSingleNode(adm, s.stream, kWsGen, exec, &nodes);
        ASSERT_EQ(nodes, 1u);
        out_partials = d_partials.download(s.stream);
        out_shared = d_sh_out.download(s.stream);
    };

    for (int live : {1, 4})
    {
        mgv::PrefillHCFFNCodebookShard spec_shard{}, ref_shard{};
        std::vector<float> spec_p, spec_s, ref_p, ref_s;
        run_variant(1ULL << rt_g.desc.codebook_id, 1ULL << rt_d.desc.codebook_id, live, &spec_shard, spec_p, spec_s);
        run_variant(~std::uint64_t{0}, ~std::uint64_t{0}, live, &ref_shard, ref_p, ref_s);
        ASSERT_NE(spec_shard, mgv::PrefillHCFFNCodebookShard::GeneralCompat);
        ASSERT_EQ(ref_shard, mgv::PrefillHCFFNCodebookShard::GeneralCompat);
        const std::size_t live_p_elems = static_cast<std::size_t>(live) * kTopK * kH;
        const std::size_t live_s_bytes = static_cast<std::size_t>(live) * kH * sizeof(float);
        EXPECT_EQ(std::memcmp(spec_s.data(), ref_s.data(), live_s_bytes), 0)
            << "ShardQ45a shared output drifted from GeneralCompat at live=" << live;
        std::size_t diff_cnt = 0;
        for (std::size_t i = 0; i < live_p_elems; ++i)
        {
            std::uint32_t a = 0, b = 0;
            std::memcpy(&a, &spec_p[i], 4);
            std::memcpy(&b, &ref_p[i], 4);
            if (a != b)
            {
                if (diff_cnt < 5)
                    std::fprintf(stderr, "DIFF live=%d i=%zu (slot=%zu col=%zu) spec=%.8g(0x%08x) ref=%.8g(0x%08x)\n",
                                 live, i, i / kH, i % kH, spec_p[i], a, ref_p[i], b);
                ++diff_cnt;
            }
        }
        ASSERT_EQ(diff_cnt, 0u)
            << "Partitioned Fr=640 routed down drifted from GeneralCompat at live=" << live
            << " shard=" << static_cast<int>(spec_shard);
    }
}

/**
 * @test Exact production TieredOverlay whole-expert geometry (`H=2560, R=320, E=512,
 *       top_k=10, Fr=640, Fs=320, has_previous_write=true, FP32 hc_injection,
 *       FP32 router, hc_down k_partitions=64 > hd_slots0=32, runtime_layer RCU bank`)
 *       across `UD-Q4_K_XL` (`Q4_K+Q5_1 -> ShardQ45a`, `Q5_K+Q8_0 -> ShardQ45b`) and
 *       `UD-IQ1_S` (`IQ2_XXS+Q2_0 -> ShardIQ2`, proving the `kSkippedPreQ8` fix!),
 *       verifying 0-ULP parity vs BOTH `GeneralCompat` AND independent M=1
 *       `cudaNativeQuantisedGemvTuned_fp32_withPolicy` oracle at `live=1` and `live=4`.
 */
TEST(CUDAMappedGroupedVerifierHCFFNReplay, ProductionQ4KXLAndIQ1SWholeExpertM1AndM4OracleReplay)
{
    const int dev_ord = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(dev_ord);
    ScopedCUDAStream s;

    constexpr int kCap = 16;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 512;
    constexpr int kTopK = 10;
    constexpr int kFr = 640; // 20 K32 blocks with kb=16 -> bps=2 (!rt_bps1)
    constexpr int kFs = 320; // 10 K32 blocks with kb=10 -> sh_bps1=true
    constexpr std::uint64_t kWsGen = 0x51A46400002ULL;

    const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 601u, device, "prod_hc_dn");
    const auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 602u, device, "prod_hc_up");
    const auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 603u, device, "prod_sh_g");
    const auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 604u, device, "prod_sh_u");
    const auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 605u, device, "prod_sh_d");

    std::vector<float> h_prev_res(static_cast<std::size_t>(kCap) * 4u * kH);
    std::vector<float> h_prev_blk(static_cast<std::size_t>(kCap) * kH);
    std::vector<float> h_prev_gate(static_cast<std::size_t>(kCap) * 4u);
    std::vector<float> h_gain(4u * kH);
    std::vector<float> h_inj(4u * 4u * kH);
    std::vector<float> h_rtr(static_cast<std::size_t>(kE) * kH);
    for (std::size_t i = 0; i < h_prev_res.size(); ++i)
        h_prev_res[i] = 0.45f * std::sin(static_cast<float>(i + 17u) * 0.011f);
    for (std::size_t i = 0; i < h_prev_blk.size(); ++i)
        h_prev_blk[i] = 0.35f * std::cos(static_cast<float>(i + 29u) * 0.013f);
    for (std::size_t i = 0; i < h_prev_gate.size(); ++i)
        h_prev_gate[i] = 0.25f * std::sin(static_cast<float>(i + 5u) * 0.73f);
    for (std::size_t i = 0; i < h_gain.size(); ++i)
        h_gain[i] = 0.9f + 0.15f * std::cos(static_cast<float>(i) * 0.019f);
    for (std::size_t i = 0; i < h_inj.size(); ++i)
        h_inj[i] = 0.08f * std::sin(static_cast<float>(i + 3u) * 0.023f);
    for (std::size_t i = 0; i < h_rtr.size(); ++i)
        h_rtr[i] = 0.14f * std::cos(static_cast<float>(i + 7u) * 0.017f);

    DeviceArray<float> d_prev_res(h_prev_res.size()), d_prev_blk(h_prev_blk.size()),
        d_prev_gate(h_prev_gate.size()), d_gain(h_gain.size()), d_inj(h_inj.size()), d_rtr(h_rtr.size());
    d_prev_res.upload(h_prev_res, s.stream);
    d_prev_blk.upload(h_prev_blk, s.stream);
    d_prev_gate.upload(h_prev_gate, s.stream);
    d_gain.upload(h_gain, s.stream);
    d_inj.upload(h_inj, s.stream);
    d_rtr.upload(h_rtr, s.stream);

    // Independent M=1 GEMV oracle helper (exact host Q8 matching device_q8_activation_contract).
    auto quantizeHostQ8 = [](const float *src, int k, std::vector<int8_t> &codes, std::vector<float> &scales) {
        const int blocks = k / 32;
        codes.resize(static_cast<std::size_t>(k));
        scales.resize(static_cast<std::size_t>(blocks));
        for (int b = 0; b < blocks; ++b)
        {
            float amax = 0.0f;
            for (int l = 0; l < 32; ++l)
                amax = std::fmax(amax, std::fabs(src[b * 32 + l]));
            const float sc = amax / 127.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            scales[b] = sc;
            for (int l = 0; l < 32; ++l)
            {
                const int q = static_cast<int>(std::lrintf(src[b * 32 + l] * inv));
                codes[b * 32 + l] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
    };

    CUDAGemvContext *gemv_ctx = cudaGemvContext_create(dev_ord);
    ASSERT_NE(gemv_ctx, nullptr);
    struct GemvCtxGuard { CUDAGemvContext *c; ~GemvCtxGuard() { cudaGemvContext_destroy(c); } } ctx_guard{gemv_ctx};
    DeviceArray<float> d_gemv_kpar(static_cast<std::size_t>(64u) * kH);
    cudaGemvContext_bindWorkspace(gemv_ctx, d_gemv_kpar.ptr, d_gemv_kpar.count * sizeof(float));

    const int prev_m1_cfg = cudaNativeQuantisedGemvTuned_getDecodeEquivalentM1Config();
    struct M1CfgGuard { int prev; ~M1CfgGuard() { cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(prev); } } cfg_guard{prev_m1_cfg};
    cudaNativeQuantisedGemvTuned_setDecodeEquivalentM1Config(1);

    auto runGemvM1 = [&](const DeviceNativeQuantisedMatrixDesc &w, const std::vector<int8_t> &h_q,
                         const std::vector<float> &h_sc, int n, int k) -> std::vector<float> {
        DeviceArray<int8_t> dq(h_q.size());
        DeviceArray<float> dsc(h_sc.size());
        DeviceArray<float> dout(static_cast<std::size_t>(n));
        dq.upload(h_q, s.stream);
        dsc.upload(h_sc, s.stream);
        dout.zero(s.stream);
        const auto meta = native_quantised_scale::metadataPlanes(w);
        const bool ok = cudaNativeQuantisedGemvTuned_fp32_withPolicy(
            dq.ptr, w.payload, meta, dout.ptr, dsc.ptr,
            n, k, 1.0f, 0.0f, nullptr, nullptr,
            static_cast<uint8_t>(w.codebook_id),
            static_cast<uint8_t>(w.source_codebook_id),
            dev_ord, s.stream, gemv_ctx, nullptr);
        EXPECT_TRUE(ok);
        return dout.download(s.stream);
    };

    struct CaseSpec { const char *name; const char *gu_fmt; const char *dn_fmt; uint32_t seed; };
    const std::array<CaseSpec, 6> cases{{
        {"Q4K_Q51_ShardQ45a",    "Q4_K",    "Q5_1",   701u},
        {"Q5K_Q80_ShardQ45b",    "Q5_K",    "Q8_0",   702u},
        {"IQ2XXS_Q20_ShardIQ2",  "IQ2_XXS", "Q2_0",   703u},
        {"IQ3XXS_IQ4NL_ShardIQa","IQ3_XXS", "IQ4_NL", 704u},
        {"IQ4XS_Q50_ShardIQb",   "IQ4_XS",  "Q5_0",   705u},
        {"Q6K_Q6K_ShardQ6",      "Q6_K",    "Q6_K",   706u},
    }};

    const std::size_t scratch_bytes =
        mgv::mappedGroupedVerifierHCFFNScratchBytes(kCap, kH, kR, kE, kTopK, kFr, kFs);

    for (const auto &cs : cases)
    {
        SCOPED_TRACE(cs.name);
        const auto rt_g = prepareQuantMatrix(cs.gu_fmt, kFr, kH, cs.seed + 10u, device, std::string(cs.name) + "_g");
        const auto rt_u = prepareQuantMatrix(cs.gu_fmt, kFr, kH, cs.seed + 20u, device, std::string(cs.name) + "_u");
        const auto rt_d = prepareQuantMatrix(cs.dn_fmt, kH, kFr, cs.seed + 30u, device, std::string(cs.name) + "_d");

        // RCU overlay placement bank (exact TieredOverlay 2xCUDA+4xROCm shape: ~45% local on participant 0).
        DeviceArray<DeviceMoEOverlayEpochTicket> d_ticket(1);
        d_ticket.upload({DeviceMoEOverlayEpochTicket{.epoch = 3u, .selector = (1ULL << 1u) | 1u}}, s.stream);
        std::vector<DeviceMoEPlacementBank> h_banks(2);
        std::memset(h_banks.data(), 0, sizeof(DeviceMoEPlacementBank) * 2);
        h_banks[1].epoch = 3u;
        for (int e = 0; e < kE; ++e)
        {
            const bool is_p0 = (e % 5 == 0 || e % 5 == 1);
            const bool is_p1 = (e % 5 == 2);
            h_banks[1].overlay_route_participant[e] = is_p0 ? 0 : (is_p1 ? 1 : (2 + (e % 4)));
            h_banks[1].local_compute_mask[e] = is_p0 ? 1u : 0u;
            h_banks[1].experts[e].owner_participant = is_p0 ? 0 : (is_p1 ? 1 : -1);
            h_banks[1].experts[e].logical_expert_id = e;
            if (is_p0)
            {
                h_banks[1].experts[e].gate = rt_g.desc;
                h_banks[1].experts[e].up   = rt_u.desc;
                h_banks[1].experts[e].down = rt_d.desc;
            }
        }
        DeviceArray<DeviceMoEPlacementBank> d_banks(2);
        d_banks.upload(h_banks, s.stream);

        DeviceArray<std::int32_t> d_rt_eids(kCap * kTopK), d_rt_parts(kCap * kTopK);
        DeviceArray<float> d_rt_ws(kCap * kTopK);
        std::vector<DeviceMoELayerRuntime> h_rt_vec(1);
        auto &h_rt = h_rt_vec[0];
        std::memset(&h_rt, 0, sizeof(h_rt));
        h_rt.participant_id = 0u;
        h_rt.participant_count = 2u;
        h_rt.prefill_route_capacity = kCap * kTopK;
        h_rt.route_expert_ids = d_rt_eids.ptr;
        h_rt.route_weights = d_rt_ws.ptr;
        h_rt.route_participant_ids = d_rt_parts.ptr;
        h_rt.overlay_epoch_ticket = d_ticket.ptr;
        h_rt.overlay_placement_banks = d_banks.ptr;
        DeviceArray<DeviceMoELayerRuntime> d_rt(1);
        d_rt.upload(h_rt_vec, s.stream);

        struct RunOutputs
        {
            mgv::PrefillHCFFNCodebookShard shard{};
            bool uses_m1_kernel = false;
            unsigned grid = 0u;
            std::vector<float> trunk, hc_norm, hc_inj, hc_mixed, r_idx, r_w, sh_out, partials;
        };

        auto run_variant = [&](std::uint64_t gu_mask, std::uint64_t dn_mask, int row_cap, int live_rows) -> RunOutputs {
            DeviceArray<std::int32_t> d_live(1);
            d_live.upload({live_rows}, s.stream);
            DeviceArray<float> d_trunk(static_cast<std::size_t>(kCap) * 4u * kH);
            DeviceArray<float> d_hc_norm(static_cast<std::size_t>(kCap) * 4u * kH);
            DeviceArray<float> d_hc_inj_out(static_cast<std::size_t>(kCap) * 4u);
            DeviceArray<float> d_hc_dn(static_cast<std::size_t>(kCap) * kR);
            DeviceArray<float> d_hc_act(static_cast<std::size_t>(kCap) * kR);
            DeviceArray<float> d_hc_up(static_cast<std::size_t>(kCap) * 4u * kH);
            DeviceArray<float> d_hc_mix(static_cast<std::size_t>(kCap) * kH);
            DeviceArray<float> d_r_idx(kCap * kTopK), d_r_w(kCap * kTopK);
            DeviceArray<float> d_sh_out(static_cast<std::size_t>(kCap) * kH);
            DeviceArray<float> d_partials(static_cast<std::size_t>(kCap) * kTopK * kH);
            DeviceArray<unsigned char> d_scratch(scratch_bytes);
            d_partials.fillByte(0x5A, s.stream);
            d_sh_out.fillByte(0x5A, s.stream);

            mgv::MappedGroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = row_cap;
            inv.live_rows = d_live.ptr;
            inv.hidden = kH;
            inv.low_rank = kR;
            inv.num_experts = kE;
            inv.top_k = kTopK;
            inv.routed_intermediate = kFr;
            inv.shared_intermediate = kFs;
            inv.hc_eps = 1e-6f;
            inv.norm_topk_prob = true;
            inv.route_publication = mgv::MappedRoutePublicationMode::Preweighted;
            inv.publish_runtime_route_ledger = true;
            inv.filter_to_local_runtime_experts = true;
            inv.has_previous_write = true;
            inv.prev_write_residual = d_prev_res.ptr;
            inv.prev_write_block = d_prev_blk.ptr;
            inv.prev_write_gates = d_prev_gate.ptr;
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_gain.ptr;
            inv.hc_normalized_out = d_hc_norm.ptr;
            inv.hc_injection.encoding = mgv::WeightEncoding::FP32;
            inv.hc_injection.floating_weights = d_inj.ptr;
            inv.hc_injection.n = 4;
            inv.hc_injection.k = 4 * kH;
            inv.hc_injection_out = d_hc_inj_out.ptr;
            // Production sm_86 hc_down uses k_partitions=64 (> hd_slots0=32), exercising 2-buf route_partials scratch!
            inv.hc_down = makeVerifierProj(hc_down.desc, d_hc_dn.ptr, 64);
            inv.hc_activated_down_out = d_hc_act.ptr;
            inv.hc_up_weights = hc_up.desc;
            inv.hc_read_logits_out = d_hc_up.ptr;
            inv.hc_mixed_out = d_hc_mix.ptr;
            inv.router_weights_alt.encoding = mgv::WeightEncoding::FP32;
            inv.router_weights_alt.floating_weights = d_rtr.ptr;
            inv.router_weights_alt.n = kE;
            inv.router_weights_alt.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_w.ptr;
            inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
            inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
            inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, kFs / 32);
            inv.shared_output = d_sh_out.ptr;
            inv.runtime_layer = d_rt.ptr;
            inv.routed_gate_up_codebook_mask = gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.routed_gate_up_k_partitions = 16;
            inv.routed_down_k_partitions = 16; // 16 < 20 -> bps=2 (!rt_bps1)
            inv.route_partials = d_partials.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;

            const auto adm = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen);
            ScopedCUDAGraphExec exec;
            std::size_t nodes = 0u;
            captureAndRunSingleNode(adm, s.stream, kWsGen, exec, &nodes);
            EXPECT_EQ(nodes, 1u);
            return {
                adm.shard,
                adm.uses_m1_kernel,
                adm.grid,
                d_trunk.download(s.stream),
                d_hc_norm.download(s.stream),
                d_hc_inj_out.download(s.stream),
                d_hc_mix.download(s.stream),
                d_r_idx.download(s.stream),
                d_r_w.download(s.stream),
                d_sh_out.download(s.stream),
                d_partials.download(s.stream),
            };
        };

        // Cover BOTH dedicated <=80-reg M=1 kernel (row_cap=1, live=1) AND grouped kernel (row_cap=16, live=1,4,8,16)!
        const std::array<std::pair<int, int>, 5> shapes{{{1, 1}, {16, 1}, {16, 4}, {16, 8}, {16, 16}}};
        for (const auto [row_cap, live] : shapes)
        {
            SCOPED_TRACE("cap=" + std::to_string(row_cap) + " live=" + std::to_string(live));
            const auto spec = run_variant(1ULL << rt_g.desc.codebook_id, 1ULL << rt_d.desc.codebook_id, row_cap, live);
            const auto ref  = run_variant(~std::uint64_t{0}, ~std::uint64_t{0}, row_cap, live);
            ASSERT_NE(spec.shard, mgv::PrefillHCFFNCodebookShard::GeneralCompat);
            ASSERT_EQ(ref.shard, mgv::PrefillHCFFNCodebookShard::GeneralCompat);
            EXPECT_FALSE(ref.uses_m1_kernel);
            if (row_cap == 1)
            {
                EXPECT_TRUE(spec.uses_m1_kernel) << "M=1 specialized TieredOverlay shard must dispatch dedicated M1 kernel";
                int sm_count = 0;
                ASSERT_EQ(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
                ASSERT_GT(sm_count, 0);
                // prepareCUDAMappedGroupedVerifierHCFFN reserves 2 co-residency SMs when sm_count > 4.
                const unsigned active_sms = sm_count > 4 ? static_cast<unsigned>(sm_count - 2)
                                                         : static_cast<unsigned>(sm_count);
                EXPECT_GE(spec.grid, active_sms * 3u)
                    << "M=1 kernel must achieve 3-CTA/SM occupancy on sm_86 (sm_count=" << sm_count
                    << ", active_sms=" << active_sms << ")";
            }
            else
            {
                EXPECT_FALSE(spec.uses_m1_kernel);
            }

            ASSERT_EQ(std::memcmp(spec.trunk.data(), ref.trunk.data(), static_cast<std::size_t>(live) * 4u * kH * sizeof(float)), 0) << "trunk_out";
            ASSERT_EQ(std::memcmp(spec.hc_norm.data(), ref.hc_norm.data(), static_cast<std::size_t>(live) * 4u * kH * sizeof(float)), 0) << "hc_norm";
            ASSERT_EQ(std::memcmp(spec.hc_inj.data(), ref.hc_inj.data(), static_cast<std::size_t>(live) * 4u * sizeof(float)), 0) << "hc_inj";
            ASSERT_EQ(std::memcmp(spec.hc_mixed.data(), ref.hc_mixed.data(), static_cast<std::size_t>(live) * kH * sizeof(float)), 0) << "hc_mixed";
            ASSERT_EQ(std::memcmp(spec.r_idx.data(), ref.r_idx.data(), static_cast<std::size_t>(live) * kTopK * sizeof(float)), 0) << "r_idx";
            ASSERT_EQ(std::memcmp(spec.r_w.data(), ref.r_w.data(), static_cast<std::size_t>(live) * kTopK * sizeof(float)), 0) << "r_w";
            ASSERT_EQ(std::memcmp(spec.sh_out.data(), ref.sh_out.data(), static_cast<std::size_t>(live) * kH * sizeof(float)), 0) << "sh_out";
            ASSERT_EQ(std::memcmp(spec.partials.data(), ref.partials.data(), static_cast<std::size_t>(live) * kTopK * kH * sizeof(float)), 0) << "route_partials";

            // Independent M=1 GEMV oracle check on row 0 (proves NEITHER spec NOR GeneralCompat has a shared math bug!).
            if (row_cap == 1 && live == 1)
            {
                std::vector<int8_t> q_in;
                std::vector<float> sc_in;
                quantizeHostQ8(spec.hc_mixed.data(), kH, q_in, sc_in);

                const auto sh_g_ref = runGemvM1(sh_g.desc, q_in, sc_in, kFs, kH);
                const auto sh_u_ref = runGemvM1(sh_u.desc, q_in, sc_in, kFs, kH);
                std::vector<float> sh_swi(kFs);
                for (int i = 0; i < kFs; ++i)
                    sh_swi[i] = (sh_g_ref[i] / (1.0f + std::exp(-sh_g_ref[i]))) * sh_u_ref[i];
                std::vector<int8_t> q_sh;
                std::vector<float> sc_sh;
                quantizeHostQ8(sh_swi.data(), kFs, q_sh, sc_sh);
                const auto sh_d_ref = runGemvM1(sh_d.desc, q_sh, sc_sh, kH, kFs);
                float sh_max_abs = 0.0f, sh_max_ref = 1.0f;
                for (int c = 0; c < kH; ++c)
                {
                    sh_max_abs = std::fmax(sh_max_abs, std::fabs(spec.sh_out[c] - sh_d_ref[c]));
                    sh_max_ref = std::fmax(sh_max_ref, std::fabs(sh_d_ref[c]));
                }
                EXPECT_LT(sh_max_abs / sh_max_ref, 5e-4f)
                    << "shared_output diverged from independent M=1 GEMV oracle: max_abs=" << sh_max_abs
                    << " max_ref=" << sh_max_ref;

                const auto rt_g_ref = runGemvM1(rt_g.desc, q_in, sc_in, kFr, kH);
                const auto rt_u_ref = runGemvM1(rt_u.desc, q_in, sc_in, kFr, kH);
                std::vector<float> rt_swi(kFr);
                for (int i = 0; i < kFr; ++i)
                    rt_swi[i] = (rt_g_ref[i] / (1.0f + std::exp(-rt_g_ref[i]))) * rt_u_ref[i];
                std::vector<int8_t> q_rt;
                std::vector<float> sc_rt;
                quantizeHostQ8(rt_swi.data(), kFr, q_rt, sc_rt);
                const auto rt_d_ref = runGemvM1(rt_d.desc, q_rt, sc_rt, kH, kFr);

                int checked_local = 0, checked_remote = 0;
                for (int slot = 0; slot < kTopK; ++slot)
                {
                    const int eid = static_cast<int>(spec.r_idx[slot]);
                    const float rw = spec.r_w[slot];
                    const bool is_local = (h_banks[1].local_compute_mask[eid] != 0u);
                    const float *got_row = spec.partials.data() + static_cast<std::size_t>(slot) * kH;
                    if (!is_local)
                    {
                        for (int c = 0; c < kH; ++c)
                            ASSERT_EQ(got_row[c], 0.0f) << "remote slot=" << slot << " c=" << c << " not zeroed";
                        ++checked_remote;
                    }
                    else
                    {
                        float max_abs = 0.0f, max_ref = 1.0f;
                        int worst_c = 0;
                        for (int c = 0; c < kH; ++c)
                        {
                            const float rv = rw * rt_d_ref[c];
                            const float d = std::fabs(got_row[c] - rv);
                            if (d > max_abs) { max_abs = d; worst_c = c; }
                            max_ref = std::fmax(max_ref, std::fabs(rv));
                        }
                        EXPECT_LT(max_abs / max_ref, 5e-4f)
                            << "local slot=" << slot << " eid=" << eid
                            << " max_abs=" << max_abs << " max_ref=" << max_ref
                            << " worst_c=" << worst_c << " got=" << got_row[worst_c]
                            << " ref=" << (rw * rt_d_ref[worst_c]);
                        ++checked_local;
                    }
                }
                EXPECT_GT(checked_local, 0);
                EXPECT_GT(checked_remote, 0);
            }
        }
    }
}

/**
 * @test Regression replay for M=1 (`row_capacity == 1`, `MainDecode`) 4-lane mapped
 *       dispatch under `FixedPoint32Adaptive16` shared single-row hidden contract:
 *       proves lane 0 writes `hc_mixed` ONCE (10 KB) into `shared_dispatch_hidden_rows_fp32`
 *       for all 4 remote followers, all 4 lanes flush exact per-lane metadata + timelines
 *       across multi-CTA system fences, and `row_capacity == 1` runtime ledger + decode
 *       histograms (`selected`/`local`) match routed selections bit-for-bit.
 */
TEST(CUDAMappedGroupedVerifierHCFFNReplay, SingleRowSharedHiddenDispatchAndDecodeHistogramReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kM = 1;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 512;
    constexpr int kTopK = 10;
    constexpr int kFr = 640;
    constexpr int kFs = 320;
    constexpr int kLanes = 4;
    constexpr std::uint64_t kWsGen = 0x51A40001ULL;

    const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 801u, device, "m1sh.hc_down");
    const auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 802u, device, "m1sh.hc_up");
    const auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 803u, device, "m1sh.sh_g");
    const auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 804u, device, "m1sh.sh_u");
    const auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 805u, device, "m1sh.sh_d");
    const auto rt_g    = prepareQuantMatrix("Q4_K", kFr, kH, 806u, device, "m1sh.rt_g");
    const auto rt_u    = prepareQuantMatrix("Q4_K", kFr, kH, 807u, device, "m1sh.rt_u");
    const auto rt_d    = prepareQuantMatrix("Q5_1", kH, kFr, 808u, device, "m1sh.rt_d");

    std::vector<DeviceMoEPlacementBank> h_banks(2);
    std::memset(h_banks.data(), 0, sizeof(DeviceMoEPlacementBank) * 2);
    h_banks[1].epoch = 5u;
    h_banks[1].expert_count = kE;
    for (int e = 0; e < kE; ++e)
    {
        const int owner = e % 6; // 0=CUDA:0, 1=CUDA:1, 2..5=ROCm:0..3
        h_banks[1].local_compute_mask[e] = (owner == 0) ? 1u : 0u;
        h_banks[1].overlay_route_participant[e] = owner;
        h_banks[1].experts[e].owner_participant = (owner < 2) ? owner : -1;
        h_banks[1].experts[e].logical_expert_id = e;
        if (owner == 0)
        {
            h_banks[1].experts[e].gate = rt_g.desc;
            h_banks[1].experts[e].up   = rt_u.desc;
            h_banks[1].experts[e].down = rt_d.desc;
        }
    }
    DeviceArray<DeviceMoEPlacementBank> d_banks(2);
    d_banks.upload(h_banks, s.stream);

    DeviceArray<DeviceMoEOverlayEpochTicket> d_ticket(1);
    d_ticket.upload({DeviceMoEOverlayEpochTicket{.epoch = 5u, .selector = (2ULL << 1u) | 1u}}, s.stream);
    DeviceArray<DeviceMoEOverlayEpochStatus> d_status(1);
    d_status.zero(s.stream);

    DeviceArray<std::int32_t> d_rt_eids(kTopK), d_rt_parts(kTopK);
    DeviceArray<float> d_rt_ws(kTopK);
    std::vector<DeviceMoELayerRuntime> h_rt_vec(1);
    auto &h_rt = h_rt_vec[0];
    std::memset(&h_rt, 0, sizeof(h_rt));
    h_rt.participant_id = 0u;
    h_rt.participant_count = 2u;
    h_rt.expert_count = kE;
    h_rt.top_k = kTopK;
    h_rt.prefill_route_capacity = kTopK;
    h_rt.route_expert_ids = d_rt_eids.ptr;
    h_rt.route_weights = d_rt_ws.ptr;
    h_rt.route_participant_ids = d_rt_parts.ptr;
    h_rt.overlay_epoch_ticket = d_ticket.ptr;
    h_rt.overlay_placement_banks = d_banks.ptr;
    DeviceArray<DeviceMoELayerRuntime> d_rt(1);
    d_rt.upload(h_rt_vec, s.stream);

    // Contiguous 4-lane control array mirroring `mapping_->familyControls(...)` + shared 10 KB hidden buffer.
    DeviceArray<MoEOverlayActivationEpochControl> d_ctrls(kLanes);
    std::vector<MoEOverlayActivationEpochControl> h_ctrls(kLanes);
    std::memset(h_ctrls.data(), 0, sizeof(MoEOverlayActivationEpochControl) * kLanes);
    const std::uint32_t stage_ord = 0u;
    const std::uint32_t bank_idx = moeOverlayActivationBufferIndex(stage_ord);
    const std::uint64_t expected_tl = moeOverlayActivationLeasedTimelineValue(
        moeOverlayActivationBufferVisit(stage_ord));

    for (int l = 0; l < kLanes; ++l)
    {
        auto &c = h_ctrls[l];
        c.channel.magic = kMoEOverlayActivationMagic;
        c.channel.abi_version = kMoEOverlayActivationABIVersion;
        c.channel.buffer_count = kMoEOverlayActivationBufferCount;
        c.channel.stage_count = 48u;
        c.channel.lane_ordinal = static_cast<std::uint32_t>(l);
        c.channel.return_role = static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary);
        c.channel.cohort_target = -1;
        c.channel.prefill_wire_policy =
            static_cast<std::uint32_t>(MoEOverlayActivationPrefillWirePolicy::FixedPoint32Adaptive16);
        c.channel.channel_nonce = 0x9988776655443300ULL + static_cast<std::uint64_t>(l + 1);
        c.channel.workspace_generation = kWsGen;
        c.channel.stage_manifest_digest = 0x13572468ACE01234ULL;
        c.channel.source_world_rank = 0;
        c.channel.target_world_rank = 1;
        c.channel.source_participant_id = 0;
        c.channel.target_participant_id = 2 + l;
        c.channel.source_tier_priority = 0u;
        c.channel.target_tier_priority = 1u;
        c.channel.source_domain_ordinal = 0u;
        c.channel.target_domain_ordinal = 1u;
        c.channel.graph_role_mask = (1u << static_cast<std::uint32_t>(MoEOverlayInferenceGraphRole::MainDecode));

        c.identity.epoch_generation = 1u;
        c.identity.placement_epoch_floor = 5u;
        c.identity.stage_count = c.channel.stage_count;
        c.identity.lane_ordinal = c.channel.lane_ordinal;
        c.identity.return_role = c.channel.return_role;
        c.identity.cohort_target = c.channel.cohort_target;
        c.identity.channel_nonce = c.channel.channel_nonce;
        c.identity.workspace_generation = c.channel.workspace_generation;
        c.identity.stage_manifest_digest = c.channel.stage_manifest_digest;
        c.identity.source_world_rank = c.channel.source_world_rank;
        c.identity.target_world_rank = c.channel.target_world_rank;
        c.identity.source_participant_id = c.channel.source_participant_id;
        c.identity.target_participant_id = c.channel.target_participant_id;
        c.identity.source_tier_priority = c.channel.source_tier_priority;
        c.identity.target_tier_priority = c.channel.target_tier_priority;
        c.identity.source_domain_ordinal = c.channel.source_domain_ordinal;
        c.identity.target_domain_ordinal = c.channel.target_domain_ordinal;
        c.identity.graph_role = static_cast<std::uint32_t>(MoEOverlayInferenceGraphRole::MainDecode);
        c.identity.request_count = 1u;
        c.identity.physical_rows_per_request = 1u;
        c.identity.digest = moeOverlayActivationIdentityDigest(c.identity);

        c.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed);
        c.admission.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
        c.admission.ready_signal = kMoEOverlayActivationAdmissionTimeline;
        c.admission.digest = c.identity.digest;
        c.admission.last_generation = 1u;

        c.continuation_status.digest = c.identity.digest;
        c.continuation_status.generation = 1u;
        c.continuation_status.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Armed);
        c.continuation_status.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
        c.continuation_status.last_published_stage = -1;
        c.continuation_status.last_consumed_stage = -1;
    }
    d_ctrls.upload(h_ctrls, s.stream);

    DeviceArray<float> d_shared_hidden(kH);
    d_shared_hidden.fillByte(0x55, s.stream);
    DeviceArray<MoEOverlayActivationDeviceEpochGrant> d_grants(kLanes);
    d_grants.zero(s.stream);

    struct LaneMetaBufs
    {
        DeviceArray<std::int32_t> row_ids, entry_offsets, expert_ids, orig_slots, compact_slots;
        DeviceArray<float> weights;
    };
    std::vector<LaneMetaBufs> meta_bufs;
    meta_bufs.reserve(kLanes);
    std::vector<mgv::MappedDispatchLaneDescriptor> h_lane_descs(kLanes);

    MoEOverlayRoutePlacementDeviceBinding placement{};
    placement.ticket = d_ticket.ptr;
    placement.status = d_status.ptr;
    placement.banks[0] = {d_banks.ptr[0].overlay_route_participant, &d_banks.ptr[0].epoch};
    placement.banks[1] = {d_banks.ptr[1].overlay_route_participant, &d_banks.ptr[1].epoch};
    placement.expert_count = kE;

    DeviceArray<float> d_trunk(4u * kH), d_gain(4u * kH), d_rtr(static_cast<std::size_t>(kE) * kH);
    {
        std::vector<float> h_trunk(4u * kH), h_gain(4u * kH, 1.0f), h_rtr(static_cast<std::size_t>(kE) * kH);
        for (std::size_t i = 0; i < h_trunk.size(); ++i)
            h_trunk[i] = 0.5f * std::sin(0.013f * static_cast<float>(i + 3));
        for (std::size_t i = 0; i < h_rtr.size(); ++i)
            h_rtr[i] = 0.15f * std::cos(0.021f * static_cast<float>(i + 5));
        d_trunk.upload(h_trunk, s.stream);
        d_gain.upload(h_gain, s.stream);
        d_rtr.upload(h_rtr, s.stream);
    }

    DeviceArray<float> d_hc_norm(4u * kH), d_hc_dn(kR), d_hc_act(kR), d_hc_up(4u * kH), d_hc_mix(kH);
    DeviceArray<float> d_r_idx(kTopK), d_r_w(kTopK), d_sh_out(kH), d_partials(static_cast<std::size_t>(kTopK) * kH);

    for (int l = 0; l < kLanes; ++l)
    {
        LaneMetaBufs lb{
            DeviceArray<std::int32_t>(kM),
            DeviceArray<std::int32_t>(kM + 1),
            DeviceArray<std::int32_t>(kTopK),
            DeviceArray<std::int32_t>(kTopK),
            DeviceArray<std::int32_t>(kTopK),
            DeviceArray<float>(kTopK),
        };
        lb.row_ids.fillByte(0x7F, s.stream);
        lb.entry_offsets.fillByte(0x7F, s.stream);
        meta_bufs.push_back(std::move(lb));
        auto &mb = meta_bufs.back();

        mgv::MappedDispatchLaneDescriptor desc{};
        std::memset(&desc, 0, sizeof(desc));
        desc.packet = MoEOverlayActivationDispatchPackLaunch{
            .hidden_rows_fp32 = d_hc_mix.ptr,
            .route_expert_ids_fp32 = d_r_idx.ptr,
            .route_weights = d_r_w.ptr,
            .placement = placement,
            .joint_route_target = MoEOverlayJointRouteTarget{},
            .active_row_count_device = nullptr,
            .packet = MoEOverlayMappedDispatchDeviceView{
                .row_ids = mb.row_ids.ptr,
                .entry_offsets = mb.entry_offsets.ptr,
                .expert_ids = mb.expert_ids.ptr,
                .route_weights = mb.weights.ptr,
                .original_route_slots = mb.orig_slots.ptr,
                .compact_route_slots = mb.compact_slots.ptr,
                .hidden_rows_fp32 = d_shared_hidden.ptr,
                .row_capacity = kM,
                .entry_capacity = kTopK,
                .d_model = kH,
                .top_k = kTopK,
            },
            .hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows,
            .control = d_ctrls.ptr + l,
            .grant = d_grants.ptr + l,
            .target_participant_id = 2 + l,
            .original_invocations = {},
            .retained_stage_count = 48u,
            .physical_rows = kM,
            .stage_ordinal = stage_ord,
            .model_layer_index = 0,
            .shared_row_controls = (l == 0) ? d_ctrls.ptr : nullptr,
            .shared_row_target_count = (l == 0) ? static_cast<std::uint32_t>(kLanes) : 0u,
            .shared_row_writer = (l == 0),
            .prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FixedPoint32Adaptive16,
        };
        desc.publication = {
            .signal = &d_ctrls.ptr[l].buffers[bank_idx].dispatch_signal.value,
            .value = expected_tl,
        };
        desc.admission_wait = {
            .signal = &d_ctrls.ptr[l].admission.ready_signal,
            .value = kMoEOverlayActivationAdmissionTimeline,
        };
        desc.has_admission_wait = 1u;
        desc.uses_shared_physical_hidden = 1u;
        desc.publishes_shared_hidden = (l == 0) ? 1u : 0u;
        h_lane_descs[l] = desc;
    }

    DeviceArray<mgv::MappedDispatchLaneDescriptor> d_lane_descs(kLanes);
    d_lane_descs.upload(h_lane_descs, s.stream);

    const std::size_t scratch_bytes =
        mgv::mappedGroupedVerifierHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
    DeviceArray<unsigned char> d_scratch(scratch_bytes);

    mgv::MappedGroupedVerifierHCFFNInvocation inv{};
    inv.row_capacity = kM;
    inv.live_rows = nullptr;
    inv.hidden = kH;
    inv.low_rank = kR;
    inv.num_experts = kE;
    inv.top_k = kTopK;
    inv.routed_intermediate = kFr;
    inv.shared_intermediate = kFs;
    inv.hc_eps = 1e-6f;
    inv.norm_topk_prob = true;
    inv.route_publication = mgv::MappedRoutePublicationMode::Preweighted;
    inv.publish_runtime_route_ledger = true;
    inv.filter_to_local_runtime_experts = true;
    inv.collect_decode_histogram = true;
    inv.trunk_out = d_trunk.ptr;
    inv.hc_norm_gain = d_gain.ptr;
    inv.hc_normalized_out = d_hc_norm.ptr;
    inv.hc_down = makeVerifierProj(hc_down.desc, d_hc_dn.ptr, 64);
    inv.hc_activated_down_out = d_hc_act.ptr;
    inv.hc_up_weights = hc_up.desc;
    inv.hc_read_logits_out = d_hc_up.ptr;
    inv.hc_mixed_out = d_hc_mix.ptr;
    inv.router_weights_alt.encoding = mgv::WeightEncoding::FP32;
    inv.router_weights_alt.floating_weights = d_rtr.ptr;
    inv.router_weights_alt.n = kE;
    inv.router_weights_alt.k = kH;
    inv.routing_indices_out = d_r_idx.ptr;
    inv.routing_weights_out = d_r_w.ptr;
    inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
    inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
    inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, kFs / 32);
    inv.shared_output = d_sh_out.ptr;
    inv.runtime_layer = d_rt.ptr;
    inv.routed_gate_up_codebook_mask = (1ULL << rt_g.desc.codebook_id);
    inv.routed_down_codebook_mask = (1ULL << rt_d.desc.codebook_id);
    inv.routed_gate_up_k_partitions = 16;
    inv.routed_down_k_partitions = 16;
    inv.route_partials = d_partials.ptr;
    inv.dispatch_lanes = d_lane_descs.ptr;
    inv.dispatch_lane_count = kLanes;
    inv.dispatch_uses_shared_physical_hidden = true;
    inv.scratch = d_scratch.ptr;
    inv.scratch_bytes = scratch_bytes;

    const auto adm = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen);
    ASSERT_NE(adm.shard, mgv::PrefillHCFFNCodebookShard::GeneralCompat);
    ASSERT_TRUE(adm.uses_m1_kernel) << "SingleRowSharedHidden M=1 must dispatch dedicated M1 kernel";
    int sm_count = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.ordinal), cudaSuccess);
    ASSERT_GT(sm_count, 0);
    // prepareCUDAMappedGroupedVerifierHCFFN reserves 2 co-residency SMs when sm_count > 4.
    const unsigned active_sms = sm_count > 4 ? static_cast<unsigned>(sm_count - 2)
                                             : static_cast<unsigned>(sm_count);
    EXPECT_GE(adm.grid, active_sms * 3u)
        << "SingleRowSharedHidden M=1 kernel must achieve 3-CTA/SM occupancy (sm_count=" << sm_count
        << ", active_sms=" << active_sms << ")";
    ScopedCUDAGraphExec exec;
    std::size_t nodes = 0u;
    captureAndRunSingleNode(adm, s.stream, kWsGen, exec, &nodes);
    ASSERT_EQ(nodes, 1u);

    const auto got_mix = d_hc_mix.download(s.stream);
    const auto got_shared_hidden = d_shared_hidden.download(s.stream);
    const auto got_idx = d_r_idx.download(s.stream);
    const auto got_w = d_r_w.download(s.stream);
    const auto got_ctrls = d_ctrls.download(s.stream);
    const auto got_grants = d_grants.download(s.stream);
    const auto got_rt = d_rt.download(s.stream);

    int remote_total = 0;
    int local_total = 0;
    for (int slot = 0; slot < kTopK; ++slot)
    {
        const int eid = static_cast<int>(got_idx[slot]);
        ASSERT_GE(eid, 0);
        ASSERT_LT(eid, kE);
        const int owner = eid % 6;
        if (owner == 0) ++local_total;
        else if (owner >= 2) ++remote_total;
    }
    ASSERT_GT(remote_total, 0);

    // 1. Shared single-row hidden buffer must match `hc_mixed` bit-for-bit, copied ONCE (10 KB)!
    ASSERT_EQ(std::memcmp(got_shared_hidden.data(), got_mix.data(), kH * sizeof(float)), 0)
        << "Single-row shared hidden buffer mismatch";
    EXPECT_EQ(got_grants[0].published_shared_hidden_bytes, static_cast<std::uint64_t>(kH) * sizeof(float));
    for (int l = 1; l < kLanes; ++l)
        EXPECT_EQ(got_grants[l].published_shared_hidden_bytes, 0u);

    // 2. All 4 remote follower lanes must publish valid stage-0 metadata & timeline signals.
    int lane_entries_sum = 0;
    for (int l = 0; l < kLanes; ++l)
    {
        EXPECT_EQ(got_ctrls[l].buffers[bank_idx].dispatch_signal.value, expected_tl);
        EXPECT_EQ(got_grants[l].state, static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active));
        EXPECT_EQ(got_grants[l].code, static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success));
        const auto &dd = got_ctrls[l].buffers[bank_idx].dispatch_descriptor;
        EXPECT_EQ(dd.timeline, expected_tl);
        EXPECT_EQ(dd.stage_ordinal, stage_ord);
        EXPECT_EQ(dd.live_entries, got_grants[l].live_entries);
        lane_entries_sum += static_cast<int>(dd.live_entries);
        const auto got_off = meta_bufs[l].entry_offsets.download(s.stream);
        EXPECT_EQ(got_off[0], 0);
        if (dd.live_rows == 1u)
        {
            const auto got_rids = meta_bufs[l].row_ids.download(s.stream);
            EXPECT_EQ(got_rids[0], 0);
            EXPECT_EQ(got_off[1], static_cast<std::int32_t>(dd.live_entries));
        }
    }
    EXPECT_EQ(lane_entries_sum, remote_total);

    // 3. M=1 runtime ledger + decode histogram counters must match routed selections!
    std::uint64_t sel_sum = 0u, loc_sum = 0u;
    for (int e = 0; e < kE; ++e)
    {
        sel_sum += got_rt[0].decode_histogram[e];
        loc_sum += got_rt[0].decode_local_histogram[e];
    }
    EXPECT_EQ(sel_sum, static_cast<std::uint64_t>(kTopK));
    EXPECT_EQ(loc_sum, static_cast<std::uint64_t>(local_total));
    for (int slot = 0; slot < kTopK; ++slot)
    {
        const int eid = static_cast<int>(got_idx[slot]);
        const bool is_local = ((eid % 6) == 0);
        EXPECT_EQ(got_rt[0].topk_expert_ids[slot], is_local ? eid : -1);
        EXPECT_FLOAT_EQ(got_rt[0].topk_weights[slot], is_local ? got_w[slot] : 0.0f);
    }

    // 4. Stage-1 (stage_ordinal = 1, has_admission_wait = 0) exercises M1 1-wave super-overlapped
    //    `Meta || Hidden || RuntimeLedger || SharedDown || NonLocalZero` vs GeneralCompat (0-ULP)!
    const std::uint32_t stage1 = 1u;
    const std::uint32_t bank1 = moeOverlayActivationBufferIndex(stage1);
    const std::uint64_t tl1 = moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(stage1));
    for (int l = 0; l < kLanes; ++l)
    {
        h_lane_descs[l].packet.stage_ordinal = stage1;
        h_lane_descs[l].packet.model_layer_index = 1;
        h_lane_descs[l].has_admission_wait = 0u;
        h_lane_descs[l].publication = {
            .signal = &d_ctrls.ptr[l].buffers[bank1].dispatch_signal.value,
            .value = tl1,
        };
    }
    d_lane_descs.upload(h_lane_descs, s.stream);
    d_shared_hidden.fillByte(0x33, s.stream);
    d_partials.fillByte(0x5A, s.stream);
    d_sh_out.fillByte(0x5A, s.stream);
    const auto adm_s1 = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen);
    ASSERT_TRUE(adm_s1.uses_m1_kernel);
    ScopedCUDAGraphExec exec_s1;
    std::size_t nodes_s1 = 0u;
    captureAndRunSingleNode(adm_s1, s.stream, kWsGen, exec_s1, &nodes_s1);
    ASSERT_EQ(nodes_s1, 1u);

    const auto s1_shared_hidden = d_shared_hidden.download(s.stream);
    const auto s1_sh_out = d_sh_out.download(s.stream);
    const auto s1_partials = d_partials.download(s.stream);
    const auto s1_ctrls = d_ctrls.download(s.stream);
    const auto s1_grants = d_grants.download(s.stream);
    const auto s1_rt = d_rt.download(s.stream);

    ASSERT_EQ(std::memcmp(s1_shared_hidden.data(), got_mix.data(), kH * sizeof(float)), 0)
        << "Stage-1 super-overlapped shared hidden mismatch";
    EXPECT_EQ(s1_grants[0].published_shared_hidden_bytes, 2u * static_cast<std::uint64_t>(kH) * sizeof(float));
    for (int l = 0; l < kLanes; ++l)
    {
        EXPECT_EQ(s1_ctrls[l].buffers[bank1].dispatch_signal.value, tl1);
        EXPECT_EQ(s1_ctrls[l].buffers[bank1].dispatch_descriptor.stage_ordinal, stage1);
        EXPECT_EQ(s1_grants[l].last_published_stage, 1);
    }
    std::uint64_t sel_sum2 = 0u, loc_sum2 = 0u;
    for (int e = 0; e < kE; ++e)
    {
        sel_sum2 += s1_rt[0].decode_histogram[e];
        loc_sum2 += s1_rt[0].decode_local_histogram[e];
    }
    EXPECT_EQ(sel_sum2, 2u * static_cast<std::uint64_t>(kTopK));
    EXPECT_EQ(loc_sum2, 2u * static_cast<std::uint64_t>(local_total));

    // Verify Stage-1 outputs (sh_out + route_partials) match GeneralCompat bit-for-bit!
    inv.routed_gate_up_codebook_mask = ~std::uint64_t{0};
    inv.routed_down_codebook_mask = ~std::uint64_t{0};
    inv.dispatch_lanes = nullptr;
    inv.dispatch_lane_count = 0u;
    inv.publish_runtime_route_ledger = false;
    d_partials.fillByte(0x5A, s.stream);
    d_sh_out.fillByte(0x5A, s.stream);
    const auto adm_ref = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen);
    ASSERT_EQ(adm_ref.shard, mgv::PrefillHCFFNCodebookShard::GeneralCompat);
    ScopedCUDAGraphExec exec_ref;
    captureAndRunSingleNode(adm_ref, s.stream, kWsGen, exec_ref);
    const auto ref_sh_out = d_sh_out.download(s.stream);
    const auto ref_partials = d_partials.download(s.stream);
    ASSERT_EQ(std::memcmp(s1_sh_out.data(), ref_sh_out.data(), kH * sizeof(float)), 0)
        << "Stage-1 super-overlapped M1 shared_output 0-ULP mismatch vs GeneralCompat";
    ASSERT_EQ(std::memcmp(s1_partials.data(), ref_partials.data(), static_cast<std::size_t>(kTopK) * kH * sizeof(float)), 0)
        << "Stage-1 super-overlapped M1 route_partials 0-ULP mismatch vs GeneralCompat";
}

/**
 * @test Whole-expert `Fr=640` (`kb=16`, `bps=2`, `blocks=20 < 32` -> `tail_zero_fix=true`)
 *       grouped `M=16` replay with forced hot-expert `r_cnt=16 (> 8, has_hi + hi_acc)` and
 *       `r_cnt=6 (5..8 IMMA)` plus `r_cnt<=4 (DP4A)` across all roofline shards (`ShardQ45a`,
 *       `ShardQ45b`, `ShardIQa`, `ShardIQb`, `ShardQ6`, `ShardHomA1`) in BOTH `Preweighted`
 *       and `Raw` modes, PLUS 4-lane grouped Early-Wake ROCm Super-Pipeline (`stage 0` &
 *       `stage 1` `can_overlap_disp=true` with deferred `SharedQ8Down` in Phase 2b) verifying
 *       strict `0-ULP` (`memcmp == 0`) parity against `GeneralCompat`!
 */
TEST(CUDAMappedGroupedVerifierHCFFNReplay, WholeExpertFr640HotExpertRcntGt8AndEarlyWake4LaneReplay)
{
    const int ordinal = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(ordinal);
    ScopedCUDAStream s;

    constexpr int kM = 16;
    constexpr int kH = 2560;
    constexpr int kR = 320;
    constexpr int kE = 512;
    constexpr int kTopK = 10;
    constexpr int kFr = 640; // 20 K32 blocks with kb=16 -> bps=2, tail_zero_fix=true!
    constexpr int kFs = 320;
    constexpr int kLanes = 4;
    constexpr std::uint64_t kWsGen = 0x51A4F640ULL;

    const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 901u, device, "hot640.hc_dn");
    const auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 902u, device, "hot640.hc_up");
    const auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 903u, device, "hot640.sh_g");
    const auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 904u, device, "hot640.sh_u");
    const auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 905u, device, "hot640.sh_d");

    // Craft trunk + router weights so that:
    //  - Expert 0 (owner=0, local): high positive dot on ALL 16 rows -> r_cnt = 16 (> 8, has_hi!)
    //  - Expert 6 (owner=0, local): high positive dot on rows 0..5 -> r_cnt = 6 (5..8 IMMA!)
    //  - Expert 12 (owner=0, local): high positive dot on rows 0..2 -> r_cnt = 3 (DP4A!)
    //  - Experts 2,3,4,5 (owners=2..5, remote lanes 0..3): selected on all 16 rows!
    std::vector<float> h_trunk(static_cast<std::size_t>(kM) * 4u * kH);
    for (int r = 0; r < kM; ++r)
    {
        for (int c = 0; c < 4 * kH; ++c)
        {
            const float base = 0.35f * std::sin(0.011f * static_cast<float>(c + 1) + 0.29f * static_cast<float>(r + 1));
            h_trunk[static_cast<std::size_t>(r) * 4u * kH + c] = base + ((c % kH == 0) ? 1.5f : 0.0f);
        }
    }
    std::vector<float> h_gain(4u * kH, 1.0f);
    std::vector<float> h_rtr(static_cast<std::size_t>(kE) * kH);
    for (int e = 0; e < kE; ++e)
    {
        for (int c = 0; c < kH; ++c)
        {
            float v = 0.04f * std::cos(0.019f * static_cast<float>(e + 1) + 0.007f * static_cast<float>(c + 1));
            // Align strong router weight along channel 0/1/2 for deterministic hot-expert clustering
            if (c < 32)
            {
                if (e == 0) v += 0.65f;       // local hot expert (r_cnt == 16!)
                else if (e == 6) v += 0.38f;  // local medium-hot expert (r_cnt >= 5!)
                else if (e == 2 || e == 3 || e == 4 || e == 5) v += 0.50f; // remote lanes 0..3
            }
            h_rtr[static_cast<std::size_t>(e) * kH + c] = v;
        }
    }
    DeviceArray<float> d_trunk(h_trunk.size()), d_gain(h_gain.size()), d_rtr(h_rtr.size());
    d_trunk.upload(h_trunk, s.stream);
    d_gain.upload(h_gain, s.stream);
    d_rtr.upload(h_rtr, s.stream);

    struct RoofCase { const char *name; const char *gu; const char *dn; mgv::MappedRoutePublicationMode mode; uint32_t seed; };
    const std::array<RoofCase, 8> cases{{
        {"Q4K_Q51_Prew",   "Q4_K",    "Q5_1",   mgv::MappedRoutePublicationMode::Preweighted, 910u},
        {"Q4K_Q51_Raw",    "Q4_K",    "Q5_1",   mgv::MappedRoutePublicationMode::Raw,         915u},
        {"Q80_Q80_Prew",   "Q8_0",    "Q8_0",   mgv::MappedRoutePublicationMode::Preweighted, 920u},
        {"Q5K_Q5K_Prew",   "Q5_K",    "Q5_K",   mgv::MappedRoutePublicationMode::Preweighted, 930u},
        {"IQ3XXS_Q50_Prw", "IQ3_XXS", "Q5_0",   mgv::MappedRoutePublicationMode::Preweighted, 940u},
        {"IQ4XS_IQ4NL_Pw", "IQ4_XS",  "IQ4_NL", mgv::MappedRoutePublicationMode::Preweighted, 950u},
        {"Q6K_Q80_Prew",   "Q6_K",    "Q8_0",   mgv::MappedRoutePublicationMode::Preweighted, 960u},
        {"Q40_Q40_Prew",   "Q4_0",    "Q4_0",   mgv::MappedRoutePublicationMode::Preweighted, 970u},
    }};

    const std::size_t scratch_bytes =
        mgv::mappedGroupedVerifierHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);

    // 4-lane grouped dispatch buffers (exercised on first case at stage 0 and stage 1 can_overlap_disp=true!).
    DeviceArray<MoEOverlayActivationEpochControl> d_ctrls(kLanes);
    DeviceArray<MoEOverlayActivationDeviceEpochGrant> d_grants(kLanes);
    DeviceArray<float> d_shared_hid(static_cast<std::size_t>(kM) * kH);
    DeviceArray<DeviceMoEOverlayEpochStatus> d_ep_status(1);
    d_ep_status.zero(s.stream);
    struct LaneBufs { DeviceArray<std::int32_t> rids, offs, eids, orig, comp; DeviceArray<float> ws; };
    std::vector<LaneBufs> lbufs;
    lbufs.reserve(kLanes);
    for (int l = 0; l < kLanes; ++l)
    {
        lbufs.push_back({
            DeviceArray<std::int32_t>(kM), DeviceArray<std::int32_t>(kM + 1),
            DeviceArray<std::int32_t>(kM * kTopK), DeviceArray<std::int32_t>(kM * kTopK),
            DeviceArray<std::int32_t>(kM * kTopK), DeviceArray<float>(kM * kTopK),
        });
    }

    for (std::size_t ci = 0; ci < cases.size(); ++ci)
    {
        const auto &tc = cases[ci];
        SCOPED_TRACE(tc.name);
        const auto rt_g = prepareQuantMatrix(tc.gu, kFr, kH, tc.seed + 1u, device, std::string(tc.name) + "_g");
        const auto rt_u = prepareQuantMatrix(tc.gu, kFr, kH, tc.seed + 2u, device, std::string(tc.name) + "_u");
        const auto rt_d = prepareQuantMatrix(tc.dn, kH, kFr, tc.seed + 3u, device, std::string(tc.name) + "_d");

        std::vector<DeviceMoEPlacementBank> h_banks(2);
        std::memset(h_banks.data(), 0, sizeof(DeviceMoEPlacementBank) * 2);
        h_banks[1].epoch = 11u;
        h_banks[1].expert_count = kE;
        for (int e = 0; e < kE; ++e)
        {
            const int owner = e % 6;
            h_banks[1].local_compute_mask[e] = (owner == 0) ? 1u : 0u;
            h_banks[1].overlay_route_participant[e] = owner;
            h_banks[1].experts[e].owner_participant = (owner < 2) ? owner : -1;
            h_banks[1].experts[e].logical_expert_id = e;
            if (owner == 0)
            {
                h_banks[1].experts[e].gate = rt_g.desc;
                h_banks[1].experts[e].up   = rt_u.desc;
                h_banks[1].experts[e].down = rt_d.desc;
            }
        }
        DeviceArray<DeviceMoEPlacementBank> d_banks(2);
        d_banks.upload(h_banks, s.stream);
        DeviceArray<DeviceMoEOverlayEpochTicket> d_ticket(1);
        d_ticket.upload({DeviceMoEOverlayEpochTicket{.epoch = 11u, .selector = (3ULL << 1u) | 1u}}, s.stream);

        DeviceArray<std::int32_t> d_rt_eids(kM * kTopK), d_rt_parts(kM * kTopK);
        DeviceArray<float> d_rt_ws(kM * kTopK);
        std::vector<DeviceMoELayerRuntime> h_rt_v(1);
        std::memset(&h_rt_v[0], 0, sizeof(DeviceMoELayerRuntime));
        h_rt_v[0].participant_id = 0u;
        h_rt_v[0].participant_count = 2u;
        h_rt_v[0].expert_count = kE;
        h_rt_v[0].top_k = kTopK;
        h_rt_v[0].prefill_route_capacity = kM * kTopK;
        h_rt_v[0].route_expert_ids = d_rt_eids.ptr;
        h_rt_v[0].route_weights = d_rt_ws.ptr;
        h_rt_v[0].route_participant_ids = d_rt_parts.ptr;
        h_rt_v[0].overlay_epoch_ticket = d_ticket.ptr;
        h_rt_v[0].overlay_placement_banks = d_banks.ptr;
        DeviceArray<DeviceMoELayerRuntime> d_rt(1);
        d_rt.upload(h_rt_v, s.stream);

        DeviceArray<std::int32_t> d_live(1);
        d_live.upload({kM}, s.stream);
        DeviceArray<float> d_hc_norm(static_cast<std::size_t>(kM) * 4u * kH);
        DeviceArray<float> d_hc_dn(static_cast<std::size_t>(kM) * kR), d_hc_act(static_cast<std::size_t>(kM) * kR);
        DeviceArray<float> d_hc_up(static_cast<std::size_t>(kM) * 4u * kH), d_hc_mix(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_r_idx(kM * kTopK), d_r_w(kM * kTopK);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_partials(static_cast<std::size_t>(kM) * kTopK * kH);
        DeviceArray<unsigned char> d_scratch(scratch_bytes);

        auto run_case = [&](std::uint64_t gu_mask, std::uint64_t dn_mask,
                            const mgv::MappedDispatchLaneDescriptor *lanes_ptr, std::uint32_t lane_cnt,
                            bool shared_hid, mgv::PrefillHCFFNCodebookShard *out_shard) {
            d_sh_out.fillByte(0x5A, s.stream);
            d_partials.fillByte(0x5A, s.stream);
            mgv::MappedGroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = kM;
            inv.live_rows = d_live.ptr;
            inv.hidden = kH;
            inv.low_rank = kR;
            inv.num_experts = kE;
            inv.top_k = kTopK;
            inv.routed_intermediate = kFr;
            inv.shared_intermediate = kFs;
            inv.hc_eps = 1e-6f;
            inv.norm_topk_prob = true;
            inv.route_publication = tc.mode;
            inv.publish_runtime_route_ledger = true;
            inv.filter_to_local_runtime_experts = true;
            inv.trunk_out = d_trunk.ptr;
            inv.hc_norm_gain = d_gain.ptr;
            inv.hc_normalized_out = d_hc_norm.ptr;
            inv.hc_down = makeVerifierProj(hc_down.desc, d_hc_dn.ptr, 64);
            inv.hc_activated_down_out = d_hc_act.ptr;
            inv.hc_up_weights = hc_up.desc;
            inv.hc_read_logits_out = d_hc_up.ptr;
            inv.hc_mixed_out = d_hc_mix.ptr;
            inv.router_weights_alt.encoding = mgv::WeightEncoding::FP32;
            inv.router_weights_alt.floating_weights = d_rtr.ptr;
            inv.router_weights_alt.n = kE;
            inv.router_weights_alt.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_w.ptr;
            inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
            inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
            inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, kFs / 32);
            inv.shared_output = d_sh_out.ptr;
            inv.runtime_layer = d_rt.ptr;
            inv.routed_gate_up_codebook_mask = gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.routed_gate_up_k_partitions = 16;
            inv.routed_down_k_partitions = 16; // bps=2, blocks=20 < 32 -> tail_zero_fix=true!
            inv.route_partials = d_partials.ptr;
            inv.dispatch_lanes = lanes_ptr;
            inv.dispatch_lane_count = lane_cnt;
            inv.dispatch_uses_shared_physical_hidden = shared_hid;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;

            const auto adm = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv, kWsGen + ci);
            *out_shard = adm.shard;
            ScopedCUDAGraphExec exec;
            std::size_t nodes = 0u;
            captureAndRunSingleNode(adm, s.stream, kWsGen + ci, exec, &nodes);
            EXPECT_EQ(nodes, 1u);
            return std::make_pair(d_sh_out.download(s.stream), d_partials.download(s.stream));
        };

        mgv::PrefillHCFFNCodebookShard spec_sh{}, ref_sh{};
        const auto [spec_shared, spec_parts] = run_case(1ULL << rt_g.desc.codebook_id, 1ULL << rt_d.desc.codebook_id, nullptr, 0u, false, &spec_sh);
        const auto [ref_shared,  ref_parts]  = run_case(~std::uint64_t{0}, ~std::uint64_t{0}, nullptr, 0u, false, &ref_sh);
        ASSERT_NE(spec_sh, mgv::PrefillHCFFNCodebookShard::GeneralCompat);
        ASSERT_EQ(ref_sh,  mgv::PrefillHCFFNCodebookShard::GeneralCompat);

        // Confirm hot local expert actually hit r_cnt >= 9 (> 8, exercising has_hi + hi_acc!)
        const auto got_idx = d_r_idx.download(s.stream);
        int max_local_rcnt = 0;
        std::array<int, kE> e_cnt{};
        for (int sidx = 0; sidx < kM * kTopK; ++sidx)
        {
            const int eid = static_cast<int>(got_idx[sidx]);
            if ((eid % 6) == 0)
                max_local_rcnt = std::max(max_local_rcnt, ++e_cnt[eid]);
        }
        ASSERT_GE(max_local_rcnt, 9) << "Expected hot local expert with r_cnt >= 9 to exercise has_hi IMMA path";

        ASSERT_EQ(std::memcmp(spec_shared.data(), ref_shared.data(), spec_shared.size() * sizeof(float)), 0)
            << tc.name << ": shared_output 0-ULP mismatch vs GeneralCompat";
        ASSERT_EQ(std::memcmp(spec_parts.data(), ref_parts.data(), spec_parts.size() * sizeof(float)), 0)
            << tc.name << ": route_partials 0-ULP mismatch vs GeneralCompat";

        // On Q4K_Q51_Prew, ALSO prove Early-Wake 4-lane grouped dispatch (Stage 0 + Stage 1 can_overlap_disp=true)!
        if (ci == 0)
        {
            std::vector<MoEOverlayActivationEpochControl> h_ctrls(kLanes);
            std::memset(h_ctrls.data(), 0, sizeof(MoEOverlayActivationEpochControl) * kLanes);
            for (int l = 0; l < kLanes; ++l)
            {
                auto &c = h_ctrls[l];
                c.channel.magic = kMoEOverlayActivationMagic;
                c.channel.abi_version = kMoEOverlayActivationABIVersion;
                c.channel.buffer_count = kMoEOverlayActivationBufferCount;
                c.channel.stage_count = 48u;
                c.channel.lane_ordinal = static_cast<std::uint32_t>(l);
                c.channel.return_role = static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary);
                c.channel.cohort_target = -1;
                c.channel.prefill_wire_policy = static_cast<std::uint32_t>(MoEOverlayActivationPrefillWirePolicy::FP32Canonical);
                c.channel.channel_nonce = 0xCAFEBABE0000ULL + static_cast<std::uint64_t>(l + 1);
                c.channel.workspace_generation = kWsGen;
                c.channel.stage_manifest_digest = 0x2468ACE013579BDFULL;
                c.channel.source_world_rank = 0;
                c.channel.target_world_rank = 1;
                c.channel.source_participant_id = 0;
                c.channel.target_participant_id = 2 + l;
                c.channel.source_tier_priority = 0u;
                c.channel.target_tier_priority = 1u;
                c.channel.source_domain_ordinal = 0u;
                c.channel.target_domain_ordinal = 1u;
                c.channel.graph_role_mask = (1u << static_cast<std::uint32_t>(MoEOverlayInferenceGraphRole::MTPGroupedVerifier));
                c.identity.epoch_generation = 1u;
                c.identity.placement_epoch_floor = 11u;
                c.identity.stage_count = c.channel.stage_count;
                c.identity.lane_ordinal = c.channel.lane_ordinal;
                c.identity.return_role = c.channel.return_role;
                c.identity.cohort_target = c.channel.cohort_target;
                c.identity.channel_nonce = c.channel.channel_nonce;
                c.identity.workspace_generation = c.channel.workspace_generation;
                c.identity.stage_manifest_digest = c.channel.stage_manifest_digest;
                c.identity.source_world_rank = c.channel.source_world_rank;
                c.identity.target_world_rank = c.channel.target_world_rank;
                c.identity.source_participant_id = c.channel.source_participant_id;
                c.identity.target_participant_id = c.channel.target_participant_id;
                c.identity.source_tier_priority = c.channel.source_tier_priority;
                c.identity.target_tier_priority = c.channel.target_tier_priority;
                c.identity.source_domain_ordinal = c.channel.source_domain_ordinal;
                c.identity.target_domain_ordinal = c.channel.target_domain_ordinal;
                c.identity.graph_role = static_cast<std::uint32_t>(MoEOverlayInferenceGraphRole::MTPGroupedVerifier);
                c.identity.request_count = 1u;
                c.identity.physical_rows_per_request = static_cast<std::uint32_t>(kM);
                c.identity.digest = moeOverlayActivationIdentityDigest(c.identity);
                c.admission.state = static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Armed);
                c.admission.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                c.admission.ready_signal = kMoEOverlayActivationAdmissionTimeline;
                c.admission.digest = c.identity.digest;
                c.admission.last_generation = 1u;
                c.continuation_status.digest = c.identity.digest;
                c.continuation_status.generation = 1u;
                c.continuation_status.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Armed);
                c.continuation_status.code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
                c.continuation_status.last_published_stage = -1;
                c.continuation_status.last_consumed_stage = -1;
            }
            d_ctrls.upload(h_ctrls, s.stream);
            d_grants.zero(s.stream);

            MoEOverlayRoutePlacementDeviceBinding plc{};
            plc.ticket = d_ticket.ptr;
            plc.status = d_ep_status.ptr;
            plc.banks[0] = {d_banks.ptr[0].overlay_route_participant, &d_banks.ptr[0].epoch};
            plc.banks[1] = {d_banks.ptr[1].overlay_route_participant, &d_banks.ptr[1].epoch};
            plc.expert_count = kE;

            for (std::uint32_t stg : {0u, 1u})
            {
                const std::uint32_t bidx = moeOverlayActivationBufferIndex(stg);
                const std::uint64_t tl = moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(stg));
                std::vector<mgv::MappedDispatchLaneDescriptor> h_ld(kLanes);
                for (int l = 0; l < kLanes; ++l)
                {
                    auto &d = h_ld[l];
                    std::memset(&d, 0, sizeof(d));
                    d.packet.hidden_rows_fp32 = d_hc_mix.ptr;
                    d.packet.route_expert_ids_fp32 = d_r_idx.ptr;
                    d.packet.route_weights = d_r_w.ptr;
                    d.packet.placement = plc;
                    d.packet.joint_route_target = MoEOverlayJointRouteTarget{};
                    d.packet.active_row_count_device = d_live.ptr;
                    d.packet.packet.row_ids = lbufs[l].rids.ptr;
                    d.packet.packet.entry_offsets = lbufs[l].offs.ptr;
                    d.packet.packet.expert_ids = lbufs[l].eids.ptr;
                    d.packet.packet.route_weights = lbufs[l].ws.ptr;
                    d.packet.packet.original_route_slots = lbufs[l].orig.ptr;
                    d.packet.packet.compact_route_slots = lbufs[l].comp.ptr;
                    d.packet.packet.hidden_rows_fp32 = d_shared_hid.ptr;
                    d.packet.packet.row_capacity = kM;
                    d.packet.packet.entry_capacity = kM * kTopK;
                    d.packet.packet.d_model = kH;
                    d.packet.packet.top_k = kTopK;
                    d.packet.hidden_payload_layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
                    d.packet.control = d_ctrls.ptr + l;
                    d.packet.grant = d_grants.ptr + l;
                    d.packet.target_participant_id = 2 + l;
                    d.packet.retained_stage_count = 48u;
                    d.packet.physical_rows = kM;
                    d.packet.stage_ordinal = stg;
                    d.packet.model_layer_index = static_cast<int>(stg);
                    d.packet.shared_row_controls = (l == 0) ? d_ctrls.ptr : nullptr;
                    d.packet.shared_row_target_count = (l == 0) ? static_cast<std::uint32_t>(kLanes) : 0u;
                    d.packet.shared_row_writer = (l == 0);
                    d.packet.prefill_wire_policy = MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
                    d.publication = {&d_ctrls.ptr[l].buffers[bidx].dispatch_signal.value, tl};
                    d.admission_wait = {&d_ctrls.ptr[l].admission.ready_signal, kMoEOverlayActivationAdmissionTimeline};
                    d.has_admission_wait = (stg == 0u) ? 1u : 0u;
                    d.uses_shared_physical_hidden = 1u;
                    d.publishes_shared_hidden = (l == 0) ? 1u : 0u;
                }
                DeviceArray<mgv::MappedDispatchLaneDescriptor> d_ld(kLanes);
                d_ld.upload(h_ld, s.stream);
                d_shared_hid.fillByte(0x33, s.stream);

                mgv::PrefillHCFFNCodebookShard ew_sh{};
                const auto [ew_shared, ew_parts] = run_case(
                    1ULL << rt_g.desc.codebook_id, 1ULL << rt_d.desc.codebook_id,
                    d_ld.ptr, kLanes, true, &ew_sh);
                ASSERT_EQ(ew_sh, spec_sh);
                ASSERT_EQ(std::memcmp(ew_shared.data(), ref_shared.data(), ew_shared.size() * sizeof(float)), 0)
                    << "EarlyWake stage=" << stg << " shared_output 0-ULP mismatch";
                ASSERT_EQ(std::memcmp(ew_parts.data(), ref_parts.data(), ew_parts.size() * sizeof(float)), 0)
                    << "EarlyWake stage=" << stg << " route_partials 0-ULP mismatch";
                const auto got_mix = d_hc_mix.download(s.stream);
                const auto got_shid = d_shared_hid.download(s.stream);
                ASSERT_EQ(std::memcmp(got_shid.data(), got_mix.data(), got_mix.size() * sizeof(float)), 0)
                    << "EarlyWake stage=" << stg << " shared physical hidden mismatch";
                const auto got_ctrls = d_ctrls.download(s.stream);
                const auto got_grants = d_grants.download(s.stream);
                for (int l = 0; l < kLanes; ++l)
                {
                    ASSERT_EQ(got_ctrls[l].buffers[bidx].dispatch_signal.value, tl) << "stage=" << stg << " lane=" << l;
                    ASSERT_EQ(got_grants[l].state, static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active));
                    ASSERT_EQ(got_grants[l].code, static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success));
                    ASSERT_EQ(got_grants[l].last_published_stage, static_cast<std::int32_t>(stg));
                    ASSERT_GT(got_grants[l].live_entries, 0u) << "stage=" << stg << " lane=" << l;
                }
            }
        }
    }
}

/**
 * @test Qwen4-35B-A3B (`H=2048, R=256, E=256, K=8, Fr=Fs=256`, `Q8_0` routed + `Q8_0` shared)
 *       ContinuationCohort inline peer publish (`phaseMappedNodeLocalPublishM1SingleCta` at M=1
 *       and `phaseMappedNodeLocalPayload` `prefold_cohort` at M>1) + `ReturnFoldGate`
 *       (`M1CohortKernel` overlapped local prefold & grouped kernel):
 *       proves 0-ULP bit-exact match vs host FP32 reference AND 0-ULP serial M=1 vs grouped M=4
 *       row-0 parity (Bug #4 + single-CTA M1 publish + overlapped M1CohortKernel regression).
 */
TEST(CUDAMappedGroupedVerifierHCFFNReplay, Qwen4ContinuationCohortPrefoldM1SingleCtaAndGrouped0UlpReplay)
{
    const int dev_id = selectVisibleCUDA0();
    const DeviceId device = DeviceId::cuda(dev_id);
    namespace rfg = llaminar2::cuda::mapped_overlay_return_fold_gate;

    ScopedCUDAStream s;
    constexpr int kH = 2048;
    constexpr int kR = 256;
    constexpr int kE = 256;
    constexpr int kTopK = 8;
    constexpr int kFr = 256;
    constexpr int kFs = 256;
    constexpr std::uint64_t kWsGen = 0x99887766ULL;

    const auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, 1201u, device, "q4_hc_down");
    const auto hc_up   = prepareQuantMatrix("Q8_0", 4 * kH, kR, 1202u, device, "q4_hc_up");
    const auto sh_g    = prepareQuantMatrix("Q8_0", kFs, kH, 1203u, device, "q4_sh_g");
    const auto sh_u    = prepareQuantMatrix("Q8_0", kFs, kH, 1204u, device, "q4_sh_u");
    const auto sh_d    = prepareQuantMatrix("Q8_0", kH, kFs, 1205u, device, "q4_sh_d");
    const auto rt_g    = prepareQuantMatrix("Q8_0", kFr, kH, 1206u, device, "q4_rt_g");
    const auto rt_u    = prepareQuantMatrix("Q8_0", kFr, kH, 1207u, device, "q4_rt_u");
    const auto rt_d    = prepareQuantMatrix("Q8_0", kH, kFr, 1208u, device, "q4_rt_d");

    std::vector<float> h_trunk_all(static_cast<std::size_t>(4) * 4u * kH);
    for (std::size_t i = 0; i < h_trunk_all.size(); ++i)
        h_trunk_all[i] = std::sin(0.011f * static_cast<float>(i + 1)) * 0.45f;
    std::vector<float> h_norm_gain(4u * kH, 1.0f);
    std::vector<std::uint16_t> h_rw(static_cast<std::size_t>(kE) * kH);
    for (std::size_t i = 0; i < h_rw.size(); ++i)
        h_rw[i] = floatToHalfBits(std::cos(0.019f * static_cast<float>(i + 1)) * 0.12f);

    std::vector<float> row0_comb_m1;

    auto runCase = [&](int kM, int live_m, bool check_vs_m1) {
        SCOPED_TRACE("Qwen4_Cohort M=" + std::to_string(kM) + " live=" + std::to_string(live_m));
        const std::uint32_t total_slots = static_cast<std::uint32_t>(kM * kTopK);

        DeviceArray<DeviceMoEOverlayEpochTicket> d_ticket(1);
        d_ticket.upload({DeviceMoEOverlayEpochTicket{.epoch = 9u, .selector = 0u}}, s.stream);
        std::vector<DeviceMoEPlacementBank> h_banks(2);
        h_banks[0].epoch = 9u;
        for (int e = 0; e < kE; ++e)
        {
            // All 256 experts GPU-cohort-owned (participant >= 0), matching 2xCUDA TensorSharded OFF!
            h_banks[0].local_compute_mask[e] = 1u;
            h_banks[0].overlay_route_participant[e] = 0;
            h_banks[0].experts[e].owner_participant = 0;
            h_banks[0].experts[e].weight_format = DeviceMoEWeightFormat::NativeQuantised;
            h_banks[0].experts[e].gate = rt_g.desc;
            h_banks[0].experts[e].up   = rt_u.desc;
            h_banks[0].experts[e].down = rt_d.desc;
        }
        DeviceArray<DeviceMoEPlacementBank> d_banks(2);
        d_banks.upload(h_banks, s.stream);

        DeviceArray<std::int32_t> d_rt_eids(total_slots), d_rt_parts(total_slots);
        DeviceArray<float> d_rt_ws(total_slots);
        d_rt_parts.upload(std::vector<std::int32_t>(total_slots, 0), s.stream);

        std::vector<DeviceMoELayerRuntime> h_rt_vec(1);
        auto &h_rt = h_rt_vec[0];
        std::memset(&h_rt, 0, sizeof(h_rt));
        h_rt.participant_id = 1u;
        h_rt.participant_count = 2u;
        h_rt.prefill_route_capacity = total_slots;
        h_rt.route_expert_ids = d_rt_eids.ptr;
        h_rt.route_weights = d_rt_ws.ptr;
        h_rt.route_participant_ids = d_rt_parts.ptr;
        h_rt.overlay_epoch_ticket = d_ticket.ptr;
        h_rt.overlay_placement_banks = d_banks.ptr;
        DeviceArray<DeviceMoELayerRuntime> d_rt(1);
        d_rt.upload(h_rt_vec, s.stream);

        DeviceArray<float> d_trunk(static_cast<std::size_t>(kM) * 4u * kH);
        DeviceArray<float> d_norm_gain(4u * kH);
        DeviceArray<std::uint16_t> d_router_w(static_cast<std::size_t>(kE) * kH);
        d_trunk.upload(
            std::vector<float>(h_trunk_all.begin(),
                               h_trunk_all.begin() + static_cast<std::size_t>(kM) * 4u * kH),
            s.stream);
        d_norm_gain.upload(h_norm_gain, s.stream);
        d_router_w.upload(h_rw, s.stream);

        DeviceArray<int> d_live(1);
        d_live.upload({live_m}, s.stream);
        DeviceArray<float> d_hc_norm(static_cast<std::size_t>(kM) * 4u * kH);
        DeviceArray<float> d_hc_down_out(static_cast<std::size_t>(kM) * kR);
        DeviceArray<float> d_hc_act_out(static_cast<std::size_t>(kM) * kR);
        DeviceArray<float> d_hc_up_out(static_cast<std::size_t>(kM) * 4u * kH);
        DeviceArray<float> d_hc_mixed(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_r_idx(total_slots), d_r_w(total_slots);
        DeviceArray<float> d_peer_sh_out(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_peer_partials(static_cast<std::size_t>(total_slots) * kH);

        DeviceArray<MoENodeLocalRouteLaneControl> d_ctrl(1);
        MoENodeLocalRouteLaneControl h_ctrl{};
        h_ctrl.magic = kMoENodeLocalRouteExchangeMagic;
        h_ctrl.version = kMoENodeLocalRouteExchangeVersion;
        h_ctrl.state = static_cast<std::uint32_t>(MoENodeLocalRouteExchangeState::Ready);
        h_ctrl.code = static_cast<std::uint32_t>(MoENodeLocalRouteExchangeCode::Success);
        h_ctrl.producer_participant = 1;
        h_ctrl.root_participant = 0;
        h_ctrl.route_capacity = total_slots;
        h_ctrl.d_model = kH;
        h_ctrl.produced_epoch = 0u;
        h_ctrl.consumed_epoch = 0u;
        d_ctrl.upload({h_ctrl}, s.stream);

        DeviceArray<std::uint64_t> d_slot_epochs(total_slots);
        d_slot_epochs.zero(s.stream);
        DeviceArray<float> d_lane_routes(static_cast<std::size_t>(total_slots) * kH);
        DeviceArray<float> d_lane_shared(static_cast<std::size_t>(kM) * kH);
        d_lane_routes.fillByte(0x55, s.stream);
        d_lane_shared.fillByte(0x55, s.stream);

        MoENodeLocalRoutePeerDeviceBinding h_lane{};
        h_lane.control = d_ctrl.ptr;
        h_lane.slot_epochs = d_slot_epochs.ptr;
        h_lane.route_payload = d_lane_routes.ptr;
        h_lane.mapped_route_payload = d_lane_routes.ptr;
        h_lane.shared_payload = d_lane_shared.ptr;
        h_lane.mapped_shared_payload = d_lane_shared.ptr;
        h_lane.producer_participant = 1;
        h_lane.route_capacity = total_slots;
        h_lane.d_model = kH;

        const std::size_t scratch_bytes =
            mgv::mappedGroupedVerifierHCFFNScratchBytes(kM, kH, kR, kE, kTopK, kFr, kFs);
        DeviceArray<unsigned char> d_scratch(scratch_bytes);

        mgv::MappedGroupedVerifierHCFFNInvocation inv1{};
        inv1.row_capacity = kM;
        inv1.live_rows = d_live.ptr;
        inv1.hidden = kH;
        inv1.low_rank = kR;
        inv1.num_experts = kE;
        inv1.top_k = kTopK;
        inv1.routed_intermediate = kFr;
        inv1.shared_intermediate = kFs;
        inv1.hc_eps = 1e-6f;
        inv1.norm_topk_prob = true;
        // Raw partials + ContinuationCohort weighted prefold (exact 2xCUDA+2xCPU production mode!)
        inv1.route_publication = mgv::MappedRoutePublicationMode::Raw;
        inv1.publish_runtime_route_ledger = true;
        inv1.filter_to_local_runtime_experts = true;
        inv1.trunk_out = d_trunk.ptr;
        inv1.hc_norm_gain = d_norm_gain.ptr;
        inv1.hc_normalized_out = d_hc_norm.ptr;
        inv1.hc_down = makeVerifierProj(hc_down.desc, d_hc_down_out.ptr, 16);
        inv1.hc_activated_down_out = d_hc_act_out.ptr;
        inv1.hc_up_weights = hc_up.desc;
        inv1.hc_read_logits_out = d_hc_up_out.ptr;
        inv1.hc_mixed_out = d_hc_mixed.ptr;
        inv1.router_weights_alt.encoding = mgv::WeightEncoding::FP16;
        inv1.router_weights_alt.floating_weights = d_router_w.ptr;
        inv1.router_weights_alt.n = kE;
        inv1.router_weights_alt.k = kH;
        inv1.routing_indices_out = d_r_idx.ptr;
        inv1.routing_weights_out = d_r_w.ptr;
        inv1.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
        inv1.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
        inv1.shared_down = makeVerifierProj(sh_d.desc, d_peer_sh_out.ptr, kFs / 32);
        inv1.shared_output = d_peer_sh_out.ptr;
        inv1.runtime_layer = d_rt.ptr;
        inv1.routed_gate_up_codebook_mask = (1ULL << rt_g.desc.codebook_id);
        inv1.routed_down_codebook_mask = (1ULL << rt_d.desc.codebook_id);
        inv1.routed_gate_up_k_partitions = 16;
        inv1.routed_down_k_partitions = kFr / 32;
        inv1.route_partials = d_peer_partials.ptr;
        inv1.has_node_local_publish = true;
        inv1.node_local_publish_shared = true;
        inv1.node_local_publish = MoENodeLocalRoutePublishLaunch{
            .lane = h_lane,
            .canonical_route_contributions = d_peer_partials.ptr,
            .domain_assignment = {.participant_ids = d_rt_parts.ptr, .capacity = total_slots},
            .live_route_slots = total_slots,
            .ownership = MoENodeLocalRouteOwnership::ContinuationCohort,
            .payload_precision = MoENodeLocalRoutePayloadPrecision::FP32,
        };
        inv1.scratch = d_scratch.ptr;
        inv1.scratch_bytes = scratch_bytes;

        const auto adm1 = mgv::prepareCUDAMappedGroupedVerifierHCFFN(device, inv1, kWsGen);
        ScopedCUDAGraphExec exec1;
        captureAndRunSingleNode(adm1, s.stream, kWsGen, exec1);

        // Root (GPU:0) ReturnFoldGate with prefolded_cohort_rows = true (hits M1CohortKernel at kM==1!)
        std::vector<float> h_root_routes(static_cast<std::size_t>(total_slots) * kH);
        std::vector<float> h_root_sh(static_cast<std::size_t>(kM) * kH);
        std::vector<float> h_gate_w(kH, 0.0f);
        for (std::size_t i = 0; i < h_root_routes.size(); ++i)
            h_root_routes[i] = std::sin(0.023f * static_cast<float>(i + 1)) * 0.25f;
        for (std::size_t i = 0; i < h_root_sh.size(); ++i)
            h_root_sh[i] = std::cos(0.029f * static_cast<float>(i + 1)) * 0.30f;

        DeviceArray<float> d_root_routes(h_root_routes.size());
        DeviceArray<float> d_root_sh(h_root_sh.size());
        DeviceArray<float> d_gate_w(kH);
        DeviceArray<float> d_dense_out(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_combined(static_cast<std::size_t>(kM) * kH);
        DeviceArray<float> d_gate_scratch(kM);
        DeviceArray<MoENodeLocalRoutePeerDeviceBinding> d_peers(1);
        DeviceArray<std::int32_t> d_val_status(1);

        d_root_routes.upload(h_root_routes, s.stream);
        d_root_sh.upload(h_root_sh, s.stream);
        d_gate_w.upload(h_gate_w, s.stream);
        d_peers.upload({h_lane}, s.stream);
        d_val_status.upload({99}, s.stream);

        rfg::MappedOverlayReturnFoldGateInvocation inv2{};
        inv2.row_capacity = kM;
        inv2.top_k = kTopK;
        inv2.d_model = kH;
        inv2.live_rows = d_live.ptr;
        inv2.has_route_fold = true;
        inv2.prefolded_cohort_rows = true;
        inv2.route_consume = MoENodeLocalRouteConsumeLaunch{
            .peers = d_peers.ptr,
            .peer_count = 1u,
            .root_canonical_route_contributions = d_root_routes.ptr,
            .domain_assignment = {.participant_ids = d_rt_parts.ptr, .capacity = total_slots},
            .external_route_source = MoEExternalCanonicalRouteSource::RootCanonicalRouteBank,
            .dense_output = d_dense_out.ptr,
            .validation_status = d_val_status.ptr,
            .root_participant = 0,
            .physical_rows = static_cast<std::uint32_t>(kM),
            .top_k = static_cast<std::uint32_t>(kTopK),
            .d_model = static_cast<std::uint32_t>(kH),
            .ownership = MoENodeLocalRouteOwnership::ContinuationCohort,
            .cohort_route_weights = d_r_w.ptr,
            .cohort_route_capacity = total_slots,
            .payload_precision = MoENodeLocalRoutePayloadPrecision::FP32,
        };
        inv2.has_shared_gate = true;
        inv2.fuse_peer_shared_reduce = true;
        inv2.normalized_input = d_hc_mixed.ptr;
        inv2.shared_gate_inp = d_gate_w.ptr;
        inv2.shared_output = d_root_sh.ptr;
        inv2.combined_output = d_combined.ptr;
        inv2.gate_factors_scratch = d_gate_scratch.ptr;

        ASSERT_TRUE(rfg::prepareCUDAMappedOverlayReturnFoldGate(device, inv2, 0u));
        cudaGraph_t g2 = nullptr;
        requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture Q4 R2");
        ASSERT_TRUE(rfg::launchCUDAMappedOverlayReturnFoldGate(device, inv2, s.stream));
        requireCUDA(cudaStreamEndCapture(s.stream, &g2), "EndCapture Q4 R2");
        ScopedCUDAGraphExec exec2;
        requireCUDA(cudaGraphInstantiate(&exec2.exec, g2, nullptr, nullptr, 0), "Instantiate Q4 R2");
        cudaGraphDestroy(g2);
        requireCUDA(cudaGraphLaunch(exec2.exec, s.stream), "Launch Q4 R2");

        const auto status = d_val_status.download(s.stream)[0];
        const auto ctrl_after = d_ctrl.download(s.stream)[0];
        ASSERT_EQ(status, static_cast<std::int32_t>(MoENodeLocalRouteExchangeCode::Success));
        ASSERT_EQ(ctrl_after.produced_epoch, 1u);
        ASSERT_EQ(ctrl_after.consumed_epoch, 1u);

        const auto got_w = d_r_w.download(s.stream);
        const auto got_peer_p = d_peer_partials.download(s.stream);
        const auto got_peer_sh = d_peer_sh_out.download(s.stream);
        const auto got_dense = d_dense_out.download(s.stream);
        const auto got_sh_gated = d_root_sh.download(s.stream);
        const auto got_comb = d_combined.download(s.stream);

        for (int r = 0; r < kM; ++r)
        {
            for (int c = 0; c < kH; ++c)
            {
                const std::size_t out_idx = static_cast<std::size_t>(r) * kH + c;
                if (r >= live_m)
                {
                    ASSERT_EQ(got_dense[out_idx], 0.0f);
                    ASSERT_EQ(got_sh_gated[out_idx], 0.0f);
                    ASSERT_EQ(got_comb[out_idx], 0.0f);
                    continue;
                }
                // Match `device_fp32_contract::add(acc, device_fp32_contract::multiply(v, w))`
                // strictly (no host `-mfma` contraction).
                auto noFmaMulAdd = [](float acc, float a, float b) -> float {
                    volatile float prod = a * b;
                    volatile float sum = acc + prod;
                    return sum;
                };
                float root_acc = 0.0f;
                float peer_acc = 0.0f;
                for (int k = 0; k < kTopK; ++k)
                {
                    const std::uint32_t slot = static_cast<std::uint32_t>(r * kTopK + k);
                    const std::size_t elem = static_cast<std::size_t>(slot) * kH + c;
                    const float w = got_w[slot];
                    root_acc = noFmaMulAdd(root_acc, h_root_routes[elem], w);
                    peer_acc = noFmaMulAdd(peer_acc, got_peer_p[elem], w);
                }
                const float routed_ref = root_acc + peer_acc;
                const float sh_sum = h_root_sh[out_idx] + got_peer_sh[out_idx];
                const float sh_gated = 0.5f * sh_sum;
                const float comb_ref = routed_ref + sh_gated;
                ASSERT_EQ(std::memcmp(&got_dense[out_idx], &routed_ref, sizeof(float)), 0)
                    << "r=" << r << " c=" << c;
                ASSERT_EQ(std::memcmp(&got_sh_gated[out_idx], &sh_gated, sizeof(float)), 0)
                    << "r=" << r << " c=" << c;
                ASSERT_EQ(std::memcmp(&got_comb[out_idx], &comb_ref, sizeof(float)), 0)
                    << "r=" << r << " c=" << c;
            }
        }
        if (kM == 1 && live_m == 1)
        {
            row0_comb_m1.assign(got_comb.begin(), got_comb.begin() + kH);
        }
        else if (check_vs_m1 && live_m >= 1)
        {
            ASSERT_EQ(std::memcmp(got_comb.data(), row0_comb_m1.data(), kH * sizeof(float)), 0)
                << "Qwen4-35B M=1 single-CTA vs grouped M=" << kM << " row-0 0-ULP mismatch!";
        }
    };

    runCase(/*kM=*/1, /*live_m=*/1, /*check_vs_m1=*/false);
    runCase(/*kM=*/4, /*live_m=*/4, /*check_vs_m1=*/true);
    runCase(/*kM=*/4, /*live_m=*/2, /*check_vs_m1=*/true);
    runCase(/*kM=*/4, /*live_m=*/0, /*check_vs_m1=*/false);
}
