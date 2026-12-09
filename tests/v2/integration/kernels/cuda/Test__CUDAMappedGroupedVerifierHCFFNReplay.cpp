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
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.h"
#include "tensors/NativeQuantisedFormatInfo.h"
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
