/**
 * @file Test__CUDAGroupedVerifierHCFFNRooflineReplay.cpp
 * @brief Captured CUDA 0-ULP replay proof for `CUDAGroupedVerifierHCFFN` `M=1` and `Multi-M`
 *        roofline optimizations across all Large-Quant, `Q4_0` (`blk.48`), and `IQ2/Q2_0` shards.
 *
 * Exercises the real production GPU weight-preparation pipeline (`makeGpuPreparedGemm` +
 * `exportNativeQuantisedMatrixDesc`) and real production cooperative megakernels
 * (`prepareCUDAGroupedVerifierHCFFN` / `launchCUDAGroupedVerifierHCFFN`) inside captured
 * CUDA graphs on explicit `cudaStreamNonBlocking` streams at full QFN geometry
 * (`H=2560, R=320, E=512, top_k=10, Fr=160, Fs=256`):
 *  1. `M1` zero-DRAM-bounce `m1HCUpReadQ8Fused80`, superblock-cached `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`
 *     Gate+Up, pipelined `128`-col `Q8_0`/`Q5_1 (payload+sc/mn)`/`Q4_0`/`Q2_0` & cached `Q5_K`/`Q6_K`
 *     Routed Down, and CTA-level `atom.acq_rel.gpu` last-CTA RouteFold.
 *  2. `Multi-M` (`live = 16 -> 1 -> 4 -> 8 -> 16`) zero-atomic 32-col fused Dual Gate+Up+SwiGLU-Q8
 *     (`r_cnt <= 4`, eliminating Phase 3b + 1 `grid.sync()`/layer) + `128`-col coalesced pipelined
 *     Routed Down (`r_cnt <= 4`) + `256`-col IMMA Down (`r_cnt >= 5`) across `ShardQ45b`, `ShardQ6`,
 *     `ShardIQa`, `ShardIQb`, `ShardIQd`, `ShardHomA1`, and `ShardHomA2`, `ShardQ6` 4-col Router,
 *     and exact `BASE` Multi-M retention on `ShardQ45a`, across mixed `r_cnt <= 4` / `r_cnt >= 5`
 *     batches + partial `local_mask`.
 *  3. Proves strict 0-ULP bitwise `memcmp == 0` across `hc_read_logits_out`, `hc_mixed_out`,
 *     `routing_indices_out`, `routing_weights_out`, `shared_output`, `routed_out`, and `combined_out`
 *     against both `GeneralCompat` (`M=1`) and serial `M=1` (`Multi-M`), plus repeated reset replay.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/TensorClasses.h"

#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"

#include <algorithm>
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
    namespace gv = llaminar2::cuda::grouped_verifier_hc_ffn;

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
        std::vector<T> download(cudaStream_t stream) const
        {
            std::vector<T> out(count);
            if (count > 0)
            {
                requireCUDA(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
                            "cudaMemcpyAsync D2H");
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

    std::uint16_t floatToHalfBits(float v)
    {
        const __half h = __float2half_rn(v);
        std::uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof(bits));
        return bits;
    }

    std::uint16_t floatToBf16Bits(float v)
    {
        std::uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }

    gv::VerifierProjection makeVerifierProj(
        const DeviceNativeQuantisedMatrixDesc &desc,
        float *output,
        int k_partitions)
    {
        gv::VerifierProjection p{};
        p.weights = desc;
        p.output = output;
        p.k_partitions = k_partitions;
        p.blocks_per_partition = (static_cast<int>(desc.blocks_per_row) + k_partitions - 1) / k_partitions;
        p.ordered_kpar = (k_partitions > 1);
        return p;
    }

    struct ShardMixCase
    {
        const char *name;
        const char *gu_fmt;
        const char *dn_fmt;
        const char *sh_fmt;
        gv::PrefillHCFFNCodebookShard expected_shard;
        bool use_local_mask;
        uint32_t seed_base;
        int routed_intermediate = 160;
        int shared_intermediate = 256;
        const char *sh_dn_fmt = nullptr;
        bool use_bf16_router = false;
        int hidden = 2560;
        int low_rank = 320;
        int num_experts = 512;
        int top_k = 10;
        int hc_down_k_partitions = 16;
        int routed_down_k_partitions = 0; // 0 => kFr / 32
        const char *hc_up_fmt = "Q8_0";
        int shared_down_k_partitions = 0; // 0 => kFs / 32
    };

    void runRooflineParityCase(const ShardMixCase &tc)
    {
        const int ordinal = selectVisibleCUDA0();
        const DeviceId device = DeviceId::cuda(ordinal);
        ScopedCUDAStream s;

        constexpr int kCap = 16;
        const int kH = tc.hidden;
        const int kR = tc.low_rank;
        const int kE = tc.num_experts;
        const int kTopK = tc.top_k;
        const int kFr = tc.routed_intermediate;
        const int kFs = tc.shared_intermediate;
        const int kRtDnKp = tc.routed_down_k_partitions > 0 ? tc.routed_down_k_partitions : (kFr / 32);

        auto hc_down = prepareQuantMatrix("Q8_0", kR, 4 * kH, tc.seed_base + 1, device, std::string(tc.name) + ".hc_dn");
        auto hc_up   = prepareQuantMatrix(tc.hc_up_fmt, 4 * kH, kR, tc.seed_base + 2, device, std::string(tc.name) + ".hc_up");
        auto sh_g    = prepareQuantMatrix(tc.sh_fmt, kFs, kH, tc.seed_base + 3, device, std::string(tc.name) + ".sh_g");
        auto sh_u    = prepareQuantMatrix(tc.sh_fmt, kFs, kH, tc.seed_base + 4, device, std::string(tc.name) + ".sh_u");
        auto sh_d    = prepareQuantMatrix(tc.sh_dn_fmt ? tc.sh_dn_fmt : tc.sh_fmt, kH, kFs, tc.seed_base + 5, device, std::string(tc.name) + ".sh_d");

        std::vector<PreparedCUDAQuantMatrix> rt_g(3), rt_u(3), rt_d(3);
        for (int i = 0; i < 3; ++i)
        {
            rt_g[i] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, tc.seed_base + 10 + i * 3, device, std::string(tc.name) + ".rt_g" + std::to_string(i));
            rt_u[i] = prepareQuantMatrix(tc.gu_fmt, kFr, kH, tc.seed_base + 11 + i * 3, device, std::string(tc.name) + ".rt_u" + std::to_string(i));
            rt_d[i] = prepareQuantMatrix(tc.dn_fmt, kH, kFr, tc.seed_base + 12 + i * 3, device, std::string(tc.name) + ".rt_d" + std::to_string(i));
        }

        std::vector<DeviceNativeQuantisedMatrixDesc> h_g_descs(kE), h_u_descs(kE), h_d_descs(kE);
        std::vector<std::uint8_t> h_local_mask(kE, 1u);
        for (int e = 0; e < kE; ++e)
        {
            const int m = e % 3;
            h_g_descs[e] = rt_g[m].desc;
            h_u_descs[e] = rt_u[m].desc;
            h_d_descs[e] = rt_d[m].desc;
            if (tc.use_local_mask && ((e & 1) != 0))
                h_local_mask[e] = 0u;
        }
        DeviceArray<DeviceNativeQuantisedMatrixDesc> d_g_descs(kE), d_u_descs(kE), d_d_descs(kE);
        d_g_descs.upload(h_g_descs, s.stream);
        d_u_descs.upload(h_u_descs, s.stream);
        d_d_descs.upload(h_d_descs, s.stream);
        DeviceArray<std::uint8_t> d_local_mask(tc.use_local_mask ? kE : 0);
        if (tc.use_local_mask)
            d_local_mask.upload(h_local_mask, s.stream);

        // Deterministic input trunk and router weights producing a MIXED `r_cnt` distribution at M=16:
        //  - Experts 0..3 hit by ALL 16 rows (`r_cnt = 16 >= 5` -> 4x16 IMMA GU + 256-col IMMA Down!)
        //  - Experts 4..5 hit by 6 rows (`r_cnt = 6 >= 5`)
        //  - Experts 16..95 hit by 1..4 rows (`r_cnt <= 4` -> fused 32-col Dual GU + 128-col Down!)
        std::vector<float> h_trunk(static_cast<std::size_t>(kCap) * 4 * kH);
        for (int r = 0; r < kCap; ++r)
        {
            for (int b = 0; b < 4; ++b)
            {
                for (int c = 0; c < kH; ++c)
                {
                    const uint32_t h = static_cast<uint32_t>((r * 257 + b * 41 + c * 13 + tc.seed_base) * 2654435761u);
                    float v = (static_cast<int>(h & 0xFFu) - 128) * 0.005f;
                    // Drive crisp, unambiguous per-row routing features on channels 0..31.
                    if (c == 0) v = 2.0f;
                    if (c == 1) v = (r < 6) ? 2.0f : -2.0f;
                    if (c == 2 + (r / 4)) v = 2.5f;
                    if (c == 8 + (r & 7)) v = 2.25f;
                    h_trunk[(static_cast<std::size_t>(r) * 4 + b) * kH + c] = v;
                }
            }
        }
        std::vector<float> h_gain(4 * kH, 1.0f);
        std::vector<float> h_sh_gate(kH);
        for (int c = 0; c < kH; ++c)
            h_sh_gate[c] = ((c & 1) ? 0.015625f : -0.015625f) * static_cast<float>((c % 7) + 1);

        auto encodeRouter = [&](float v) -> std::uint16_t {
            return tc.use_bf16_router ? floatToBf16Bits(v) : floatToHalfBits(v);
        };
        std::vector<std::uint16_t> h_router_fp16(static_cast<std::size_t>(kE) * kH, encodeRouter(0.0f));
        for (int e = 0; e < 4; ++e)
            h_router_fp16[static_cast<std::size_t>(e) * kH + 0] = encodeRouter(8.0f - 0.25f * static_cast<float>(e));
        for (int e = 4; e < 6; ++e)
            h_router_fp16[static_cast<std::size_t>(e) * kH + 1] = encodeRouter(6.5f - 0.25f * static_cast<float>(e - 4));
        for (int g = 0; g < 4; ++g)
        {
            for (int j = 0; j < 4; ++j)
            {
                const int e = 16 + g * 8 + j;
                h_router_fp16[static_cast<std::size_t>(e) * kH + (2 + g)] =
                    encodeRouter(5.0f - 0.125f * static_cast<float>(j));
            }
        }
        for (int s_id = 0; s_id < 8; ++s_id)
        {
            for (int j = 0; j < 4; ++j)
            {
                const int e = 64 + s_id * 4 + j;
                h_router_fp16[static_cast<std::size_t>(e) * kH + (8 + s_id)] =
                    encodeRouter(3.5f - 0.125f * static_cast<float>(j));
            }
        }

        DeviceArray<float> d_trunk(static_cast<std::size_t>(kCap) * 4 * kH);
        DeviceArray<float> d_gain(4 * kH);
        DeviceArray<float> d_norm(static_cast<std::size_t>(kCap) * 4 * kH);
        DeviceArray<float> d_down(static_cast<std::size_t>(kCap) * kR);
        DeviceArray<float> d_act_down(static_cast<std::size_t>(kCap) * kR);
        DeviceArray<float> d_read_logits(static_cast<std::size_t>(kCap) * 4 * kH);
        DeviceArray<float> d_mixed(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<std::uint16_t> d_router(static_cast<std::size_t>(kE) * kH);
        DeviceArray<float> d_r_idx(static_cast<std::size_t>(kCap) * kTopK);
        DeviceArray<float> d_r_wts(static_cast<std::size_t>(kCap) * kTopK);
        DeviceArray<float> d_sh_gate(kH);
        DeviceArray<float> d_sh_out(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<float> d_partials(static_cast<std::size_t>(kCap) * kTopK * kH);
        DeviceArray<float> d_routed(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<float> d_combined(static_cast<std::size_t>(kCap) * kH);
        DeviceArray<std::int32_t> d_live_rows(1);

        const std::size_t scratch_bytes = gv::groupedVerifierHCFFNScratchBytes(kCap, kH, kR, kE, kTopK, kFr, kFs);
        DeviceArray<uint8_t> d_scratch(scratch_bytes);

        d_trunk.upload(h_trunk, s.stream);
        d_gain.upload(h_gain, s.stream);
        d_router.upload(h_router_fp16, s.stream);
        d_sh_gate.upload(h_sh_gate, s.stream);

        const std::uint64_t gu_mask = std::uint64_t{1} << rt_g[0].desc.codebook_id;
        const std::uint64_t dn_mask = std::uint64_t{1} << rt_d[0].desc.codebook_id;

        auto makeInv = [&](int row_cap, bool force_compat) -> gv::GroupedVerifierHCFFNInvocation {
            gv::GroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = row_cap;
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
            inv.hc_down = makeVerifierProj(hc_down.desc, d_down.ptr, tc.hc_down_k_partitions);
            inv.hc_activated_down_out = d_act_down.ptr;
            inv.hc_up_weights = hc_up.desc;
            inv.hc_read_logits_out = d_read_logits.ptr;
            inv.hc_mixed_out = d_mixed.ptr;
            inv.router_weights_alt.encoding = tc.use_bf16_router ? gv::WeightEncoding::BF16 : gv::WeightEncoding::FP16;
            inv.router_weights_alt.floating_weights = d_router.ptr;
            inv.router_weights_alt.n = kE;
            inv.router_weights_alt.k = kH;
            inv.routing_indices_out = d_r_idx.ptr;
            inv.routing_weights_out = d_r_wts.ptr;
            inv.shared_gate = makeVerifierProj(sh_g.desc, nullptr, 16);
            inv.shared_up   = makeVerifierProj(sh_u.desc, nullptr, 16);
            const int sh_dn_kp = tc.shared_down_k_partitions > 0 ? tc.shared_down_k_partitions : (kFs / 32);
            inv.shared_down = makeVerifierProj(sh_d.desc, d_sh_out.ptr, sh_dn_kp);
            inv.shared_gate_inp = d_sh_gate.ptr;
            inv.shared_output = d_sh_out.ptr;
            inv.direct_gate_descs = d_g_descs.ptr;
            inv.direct_up_descs = d_u_descs.ptr;
            inv.direct_down_descs = d_d_descs.ptr;
            inv.direct_local_mask = tc.use_local_mask ? d_local_mask.ptr : nullptr;
            inv.routed_gate_up_codebook_mask = gu_mask;
            inv.routed_down_codebook_mask = dn_mask;
            inv.routed_gate_up_k_partitions = 16;
            inv.routed_down_k_partitions = force_compat ? 1 : kRtDnKp;
            inv.route_partials = d_partials.ptr;
            inv.routed_out = d_routed.ptr;
            inv.combined_out = d_combined.ptr;
            inv.scratch = d_scratch.ptr;
            inv.scratch_bytes = scratch_bytes;
            return inv;
        };

        // 1. Capture GeneralCompat reference (row_capacity = 1, bps = 1 via shared_down mismatch? No:
        //    use routed_down_k_partitions = 1 which forces GeneralCompat; wait: bps != 1 changes
        //    K-reduction associativity! To force GeneralCompat WITH exact same bps = 1, set
        //    `routed_gate_up_codebook_mask = 0` so selectPrefillHCFFNCodebookShard returns GeneralCompat
        //    while keeping `routed_down_k_partitions = kFr / 32` (`bps == 1`)!).
        auto makeCompatSameBpsInv = [&](int row_cap) -> gv::GroupedVerifierHCFFNInvocation {
            auto inv = makeInv(row_cap, false);
            inv.routed_gate_up_codebook_mask = 0u;
            inv.routed_down_codebook_mask = 0u;
            return inv;
        };

        // 1a. Verify M=1 specialized kernel vs GeneralCompat (same schedule) on rows 0..3 + 4x repeated replay!
        if (tc.expected_shard != gv::PrefillHCFFNCodebookShard::GeneralCompat)
        {
            auto inv_m1 = makeInv(1, false);
            const auto adm_m1 = gv::prepareCUDAGroupedVerifierHCFFN(device, inv_m1, tc.seed_base + 100u);
            ASSERT_EQ(adm_m1.shard, tc.expected_shard) << tc.name;
            ASSERT_TRUE(adm_m1.uses_m1_kernel) << tc.name;

            auto inv_c1 = makeCompatSameBpsInv(1);
            const auto adm_c1 = gv::prepareCUDAGroupedVerifierHCFFN(device, inv_c1, tc.seed_base + 101u);
            ASSERT_EQ(adm_c1.shard, gv::PrefillHCFFNCodebookShard::GeneralCompat) << tc.name;

            ScopedCUDAGraphExec g_m1, g_c1;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "begin M1");
            gv::launchCUDAGroupedVerifierHCFFN(adm_m1, s.stream, tc.seed_base + 100u);
            requireCUDA(cudaStreamEndCapture(s.stream, &g_m1.graph), "end M1");
            requireCUDA(cudaGraphInstantiate(&g_m1.exec, g_m1.graph, nullptr, nullptr, 0), "inst M1");

            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "begin C1");
            gv::launchCUDAGroupedVerifierHCFFN(adm_c1, s.stream, tc.seed_base + 101u);
            requireCUDA(cudaStreamEndCapture(s.stream, &g_c1.graph), "end C1");
            requireCUDA(cudaGraphInstantiate(&g_c1.exec, g_c1.graph, nullptr, nullptr, 0), "inst C1");

            const std::vector<std::int32_t> one = {1};
            d_live_rows.upload(one, s.stream);
            for (int r = 0; r < 4; ++r)
            {
                std::vector<float> single_trunk(4 * kH);
                std::copy_n(h_trunk.begin() + static_cast<std::size_t>(r) * 4 * kH, 4 * kH, single_trunk.begin());
                requireCUDA(cudaMemcpyAsync(d_trunk.ptr, single_trunk.data(), single_trunk.size() * sizeof(float),
                                            cudaMemcpyHostToDevice, s.stream), "upload M1 trunk");
                d_read_logits.zero(s.stream);
                d_mixed.zero(s.stream);
                d_sh_out.zero(s.stream);
                d_routed.zero(s.stream);
                d_combined.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g_c1.exec, s.stream), "launch C1");
                const auto c_logits = d_read_logits.download(s.stream);
                const auto c_mixed  = d_mixed.download(s.stream);
                const auto c_idx    = d_r_idx.download(s.stream);
                const auto c_wts    = d_r_wts.download(s.stream);
                const auto c_sh     = d_sh_out.download(s.stream);
                const auto c_rt     = d_routed.download(s.stream);
                const auto c_comb   = d_combined.download(s.stream);

                for (int rep = 0; rep < 3; ++rep)
                {
                    d_read_logits.zero(s.stream);
                    d_mixed.zero(s.stream);
                    d_sh_out.zero(s.stream);
                    d_routed.zero(s.stream);
                    d_combined.zero(s.stream);
                    requireCUDA(cudaGraphLaunch(g_m1.exec, s.stream), "launch M1");
                    const auto m_logits = d_read_logits.download(s.stream);
                    const auto m_mixed  = d_mixed.download(s.stream);
                    const auto m_idx    = d_r_idx.download(s.stream);
                    const auto m_wts    = d_r_wts.download(s.stream);
                    const auto m_sh     = d_sh_out.download(s.stream);
                    const auto m_rt     = d_routed.download(s.stream);
                    const auto m_comb   = d_combined.download(s.stream);

                    EXPECT_EQ(std::memcmp(m_logits.data(), c_logits.data(), 4 * kH * sizeof(float)), 0)
                        << tc.name << " M1 hc_read_logits mismatch r=" << r << " rep=" << rep;
                    EXPECT_EQ(std::memcmp(m_mixed.data(), c_mixed.data(), kH * sizeof(float)), 0)
                        << tc.name << " M1 hc_mixed mismatch r=" << r << " rep=" << rep;
                    EXPECT_EQ(std::memcmp(m_idx.data(), c_idx.data(), kTopK * sizeof(float)), 0)
                        << tc.name << " M1 routing_idx mismatch r=" << r << " rep=" << rep;
                    EXPECT_EQ(std::memcmp(m_wts.data(), c_wts.data(), kTopK * sizeof(float)), 0)
                        << tc.name << " M1 routing_wts mismatch r=" << r << " rep=" << rep;
                    EXPECT_EQ(std::memcmp(m_sh.data(), c_sh.data(), kH * sizeof(float)), 0)
                        << tc.name << " M1 shared_out mismatch r=" << r << " rep=" << rep;
                    EXPECT_EQ(std::memcmp(m_rt.data(), c_rt.data(), kH * sizeof(float)), 0)
                        << tc.name << " M1 routed_out mismatch r=" << r << " rep=" << rep;
                    EXPECT_EQ(std::memcmp(m_comb.data(), c_comb.data(), kH * sizeof(float)), 0)
                        << tc.name << " M1 combined_out mismatch r=" << r << " rep=" << rep;
                }
            }
        }

        // 2. Collect full 16-row serial M=1 reference, then verify specialized Multi-M captured graph
        //    across `live = {16, 1, 4, 8, 16}` reset sequence at 0-ULP!
        std::vector<float> ref_idx(static_cast<std::size_t>(kCap) * kTopK);
        std::vector<float> ref_wts(static_cast<std::size_t>(kCap) * kTopK);
        std::vector<float> ref_sh(static_cast<std::size_t>(kCap) * kH);
        std::vector<float> ref_rt(static_cast<std::size_t>(kCap) * kH);
        std::vector<float> ref_comb(static_cast<std::size_t>(kCap) * kH);
        {
            auto inv_m1 = makeInv(1, false);
            const auto adm_m1 = gv::prepareCUDAGroupedVerifierHCFFN(device, inv_m1, tc.seed_base + 200u);
            ScopedCUDAGraphExec g_m1;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "begin M1 ref");
            gv::launchCUDAGroupedVerifierHCFFN(adm_m1, s.stream, tc.seed_base + 200u);
            requireCUDA(cudaStreamEndCapture(s.stream, &g_m1.graph), "end M1 ref");
            requireCUDA(cudaGraphInstantiate(&g_m1.exec, g_m1.graph, nullptr, nullptr, 0), "inst M1 ref");

            const std::vector<std::int32_t> one = {1};
            d_live_rows.upload(one, s.stream);
            for (int r = 0; r < kCap; ++r)
            {
                std::vector<float> single_trunk(4 * kH);
                std::copy_n(h_trunk.begin() + static_cast<std::size_t>(r) * 4 * kH, 4 * kH, single_trunk.begin());
                requireCUDA(cudaMemcpyAsync(d_trunk.ptr, single_trunk.data(), single_trunk.size() * sizeof(float),
                                            cudaMemcpyHostToDevice, s.stream), "upload ref trunk");
                d_sh_out.zero(s.stream);
                d_routed.zero(s.stream);
                d_combined.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g_m1.exec, s.stream), "launch M1 ref");
                const auto r_idx  = d_r_idx.download(s.stream);
                const auto r_wts  = d_r_wts.download(s.stream);
                const auto r_sh   = d_sh_out.download(s.stream);
                const auto r_rt   = d_routed.download(s.stream);
                const auto r_comb = d_combined.download(s.stream);
                std::copy_n(r_idx.begin(), kTopK, ref_idx.begin() + static_cast<std::size_t>(r) * kTopK);
                std::copy_n(r_wts.begin(), kTopK, ref_wts.begin() + static_cast<std::size_t>(r) * kTopK);
                std::copy_n(r_sh.begin(), kH, ref_sh.begin() + static_cast<std::size_t>(r) * kH);
                std::copy_n(r_rt.begin(), kH, ref_rt.begin() + static_cast<std::size_t>(r) * kH);
                std::copy_n(r_comb.begin(), kH, ref_comb.begin() + static_cast<std::size_t>(r) * kH);
            }
        }

        d_trunk.upload(h_trunk, s.stream);
        {
            auto inv_gv = makeInv(kCap, false);
            const auto adm_gv = gv::prepareCUDAGroupedVerifierHCFFN(device, inv_gv, tc.seed_base + 300u);
            ASSERT_EQ(adm_gv.shard, tc.expected_shard) << tc.name;
            ASSERT_FALSE(adm_gv.uses_m1_kernel) << tc.name;

            ScopedCUDAGraphExec g_gv;
            requireCUDA(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeRelaxed), "begin GV");
            gv::launchCUDAGroupedVerifierHCFFN(adm_gv, s.stream, tc.seed_base + 300u);
            requireCUDA(cudaStreamEndCapture(s.stream, &g_gv.graph), "end GV");
            requireCUDA(cudaGraphInstantiate(&g_gv.exec, g_gv.graph, nullptr, nullptr, 0), "inst GV");

            for (const int live : {16, 2, 1, 4, 8, 16})
            {
                const std::vector<std::int32_t> lv = {live};
                d_live_rows.upload(lv, s.stream);
                d_r_idx.zero(s.stream);
                d_r_wts.zero(s.stream);
                d_sh_out.zero(s.stream);
                d_routed.zero(s.stream);
                d_combined.zero(s.stream);
                requireCUDA(cudaGraphLaunch(g_gv.exec, s.stream), "launch GV");

                const auto got_idx  = d_r_idx.download(s.stream);
                const auto got_wts  = d_r_wts.download(s.stream);
                const auto got_sh   = d_sh_out.download(s.stream);
                const auto got_rt   = d_routed.download(s.stream);
                const auto got_comb = d_combined.download(s.stream);

                const std::size_t rk_bytes = static_cast<std::size_t>(live) * kTopK * sizeof(float);
                const std::size_t rh_bytes = static_cast<std::size_t>(live) * kH * sizeof(float);
                EXPECT_EQ(std::memcmp(got_idx.data(), ref_idx.data(), rk_bytes), 0)
                    << tc.name << " GV routing_idx mismatch live=" << live;
                EXPECT_EQ(std::memcmp(got_wts.data(), ref_wts.data(), rk_bytes), 0)
                    << tc.name << " GV routing_wts mismatch live=" << live;
                EXPECT_EQ(std::memcmp(got_sh.data(), ref_sh.data(), rh_bytes), 0)
                    << tc.name << " GV shared_out mismatch live=" << live;
                EXPECT_EQ(std::memcmp(got_rt.data(), ref_rt.data(), rh_bytes), 0)
                    << tc.name << " GV routed_out mismatch live=" << live;
                EXPECT_EQ(std::memcmp(got_comb.data(), ref_comb.data(), rh_bytes), 0)
                    << tc.name << " GV combined_out mismatch live=" << live;
            }
        }
    }
} // namespace

TEST(Test__CUDAGroupedVerifierHCFFNRooflineReplay, AllLargeQuantAndQ40AndIQ2ShardsZeroUlpReplay)
{
    const std::vector<ShardMixCase> cases = {
        {"ShardQ45a_Q4K_Q51_Q80",   "Q4_K",    "Q5_1",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45a, false, 71000u},
        {"ShardQ45a_Q4K_Q5K_Q80",   "Q4_K",    "Q5_K",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45a, false, 71100u},
        {"ShardQ45b_Q80_Q80_Q80",   "Q8_0",    "Q8_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45b, false, 71200u},
        {"ShardQ45b_Q5K_Q51_Q80",   "Q5_K",    "Q5_1",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45b, false, 71300u},
        {"ShardQ45b_Q51_Q51_Q80",   "Q5_1",    "Q5_1",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45b, false, 71350u},
        {"ShardQ6_Q6K_Q6K_Q6K",     "Q6_K",    "Q6_K",   "Q6_K", gv::PrefillHCFFNCodebookShard::ShardQ6,   false, 71400u},
        {"ShardIQa_IQ3XXS_Q50_Q80", "IQ3_XXS", "Q5_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQa,  false, 71500u},
        {"ShardIQb_IQ4XS_IQ4NL_Q8", "IQ4_XS",  "IQ4_NL", "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQb,  false, 71600u},
        {"ShardIQd_IQ4NL_IQ4NL_Q8", "IQ4_NL",  "IQ4_NL", "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQd,  false, 71650u},
        {"ShardHomA1_Q40_Q40_Q80",  "Q4_0",    "Q4_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardHomA1,false, 71700u},
        {"ShardHomA1_Q4K_Q4K_Q80",  "Q4_K",    "Q4_K",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardHomA1,false, 71750u},
        {"ShardIQ2_IQ2XXS_Q20_Q80", "IQ2_XXS", "Q2_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQ2,  false, 71800u},
        {"ShardQ45a_LocalMask50",     "Q4_K",    "Q5_1",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45a, true,  71900u},
        {"ShardQ45b_LocalMask50",     "Q8_0",    "Q8_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45b, true,  72000u},
        {"ShardQ45a_Q4K_Q51_Fr320",          "Q4_K",    "Q5_1",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45a, false, 72100u, 320, 320},
        {"ShardQ45a_Q4K_Q80_Fr320",          "Q4_K",    "Q8_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45a, false, 72200u, 320, 320},
        {"ShardQ45b_Q5K_Q80_Fr320",          "Q5_K",    "Q8_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45b, false, 72300u, 320, 320},
        {"ShardQ45b_Q80_Q80_Fr320",          "Q8_0",    "Q8_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ45b, false, 72400u, 320, 320},
        {"ShardIQa_IQ3XXS_Q50_shQ6_Fr320",   "IQ3_XXS", "Q5_0",   "Q6_K", gv::PrefillHCFFNCodebookShard::ShardIQa,  false, 72500u, 320, 320, "Q8_0"},
        {"ShardIQa_IQ3XXS_IQ4NL_shQ6_Fr320", "IQ3_XXS", "IQ4_NL", "Q6_K", gv::PrefillHCFFNCodebookShard::ShardIQa,  false, 72600u, 320, 320, "Q8_0"},
        {"ShardIQb_IQ4XS_Q50_shQ6_Fr320",    "IQ4_XS",  "Q5_0",   "Q6_K", gv::PrefillHCFFNCodebookShard::ShardIQb,  false, 72700u, 320, 320, "Q8_0"},
        {"ShardIQb_IQ4XS_IQ4NL_shQ6_Fr320",  "IQ4_XS",  "IQ4_NL", "Q6_K", gv::PrefillHCFFNCodebookShard::ShardIQb,  false, 72800u, 320, 320, "Q8_0"},
        {"ShardQ6_Q6K_Q80_Fr320",            "Q6_K",    "Q8_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardQ6,   false, 72900u, 320, 320, "Q8_0"},
        {"ShardIQd_IQ4NL_IQ4NL_Fr320",       "IQ4_NL",  "IQ4_NL", "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQd,  false, 73000u, 320, 320, "Q8_0"},
        {"ShardIQa_LocalMask50_shQ6",        "IQ3_XXS", "Q5_0",   "Q6_K", gv::PrefillHCFFNCodebookShard::ShardIQa,  true,  73100u, 320, 320, "Q8_0"},
        {"ShardIQ2_IQ2XXS_Q20_Fr320_BF16",   "IQ2_XXS", "Q2_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQ2,  false, 73200u, 320, 320, "Q8_0", true},
        {"ShardIQ2_IQ2XS_Q20_Fr320",         "IQ2_XS",  "Q2_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQ2,  false, 73300u, 320, 320, "Q8_0", false},
        {"ShardIQc_IQ2S_Q20_Fr320_BF16",     "IQ2_S",   "Q2_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQc,  false, 73400u, 320, 320, "Q8_0", true},
        {"ShardIQc_LocalMask50_Fr320",       "IQ2_S",   "Q2_0",   "Q8_0", gv::PrefillHCFFNCodebookShard::ShardIQc,  true,  73500u, 320, 320, "Q8_0", false},
    };
    for (const auto &tc : cases)
        runRooflineParityCase(tc);
}

TEST(Test__CUDAGroupedVerifierHCFFNRooflineReplay, Qwen4_35B_TP2_And_SingleGPU_Dual64_ZeroUlpReplay)
{
    const std::vector<ShardMixCase> cases = {
        {"Qwen4_35B_TP2_ShardQ45a_Q4K_Q5K_Q80", "Q4_K", "Q5_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ45a, false, 74100u, 256, 256, "Q8_0", false, 2048, 256, 256, 8, 52, 8},
        {"Qwen4_35B_TP2_ShardQ45b_Q80_Q80_Q80", "Q8_0", "Q8_0", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ45b, false, 74200u, 256, 256, "Q8_0", false, 2048, 256, 256, 8, 52, 8},
        {"Qwen4_35B_TP2_ShardQ45a_BF16Rtr", "Q4_K", "Q5_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ45a, false, 74300u, 256, 256, "Q8_0", true, 2048, 256, 256, 8, 52, 8},
        {"Qwen4_35B_1xGPU_Dual64_IQ4XS_IQ4NL_kb12", "IQ4_XS", "IQ4_NL", "Q6_K",
         gv::PrefillHCFFNCodebookShard::GeneralCompat, false, 74400u, 512, 512, "Q6_K", false, 2048, 256, 256, 8, 52, 12},
        {"Qwen4_35B_TP2_ShardQ3X_IQ4XS_Q4K_bps1", "IQ4_XS", "Q4_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ3X, false, 74500u, 256, 256, "Q8_0", false, 2048, 256, 256, 8, 52, 8},
        {"Qwen4_35B_TP2_ShardQ3X_IQ4XS_Q4K_LocalMask50", "IQ4_XS", "Q4_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ3X, true, 74600u, 256, 256, "Q8_0", false, 2048, 256, 256, 8, 52, 8},
        {"Qwen4_35B_TP2_ShardQ6_Q6K_Q6K_Q80", "Q6_K", "Q6_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ6, false, 74700u, 256, 256, "Q8_0", false, 2048, 256, 256, 8, 52, 8},
        {"Qwen4_35B_TP2_ShardQ6_Q4K_Q6K_Q80", "Q4_K", "Q6_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ6, false, 74800u, 256, 256, "Q8_0", false, 2048, 256, 256, 8, 52, 8},
        {"Qwen4_35B_TP2_ShardQ6_Q5K_Q6K_Q80", "Q5_K", "Q6_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ6, false, 74900u, 256, 256, "Q8_0", false, 2048, 256, 256, 8, 52, 8},
        {"Qwen4_35B_1xGPU_ShardQ3X_IQ3S_Q4K_shBps2", "IQ3_S", "Q4_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ3X, false, 75000u, 512, 512, "Q8_0", false, 2048, 256, 256, 8, 52, 16, "Q8_0", 8},
        {"Qwen4_35B_1xGPU_ShardQ3X_IQ4XS_Q4K_shBps2", "IQ4_XS", "Q4_K", "Q8_0",
         gv::PrefillHCFFNCodebookShard::ShardQ3X, false, 75100u, 512, 512, "Q8_0", false, 2048, 256, 256, 8, 52, 16, "Q8_0", 8},
        {"Qwen4_35B_1xGPU_ShardIQ3S_IQ3XXS_IQ3S_Q6K", "IQ3_XXS", "IQ3_S", "Q6_K",
         gv::PrefillHCFFNCodebookShard::ShardIQ3S, false, 75200u, 512, 512, "Q6_K", false, 2048, 256, 256, 8, 52, 16, "Q6_K", 8},
        {"Qwen4_35B_1xGPU_ShardIQ3S_IQ3S_IQ4XS_Q6K", "IQ3_S", "IQ4_XS", "Q6_K",
         gv::PrefillHCFFNCodebookShard::ShardIQ3S, false, 75300u, 512, 512, "Q6_K", false, 2048, 256, 256, 8, 52, 16, "Q6_K", 8},
        {"Qwen4_35B_1xGPU_ShardIQ3S_IQ4XS_Q4K_Q6K", "IQ4_XS", "Q4_K", "Q6_K",
         gv::PrefillHCFFNCodebookShard::ShardIQ3S, false, 75400u, 512, 512, "Q6_K", false, 2048, 256, 256, 8, 52, 16, "Q6_K", 8},
    };
    for (const auto &tc : cases)
        runRooflineParityCase(tc);
}
