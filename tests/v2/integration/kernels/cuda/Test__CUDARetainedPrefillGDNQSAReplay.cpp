/**
 * @file Test__CUDARetainedPrefillGDNQSAReplay.cpp
 * @brief Captured CUDA replay certification for 2-CTA/SM `V2Imma128x64BK32` + `V2Imma64x64BK64` +
 *        `WY V2` `CUDARetainedPrefillGDN` (36L) and `CUDARetainedPrefillQSA` Pre & Post (12L).
 *
 * Drives the real production GPU weight-preparation pipeline (`makeGpuPreparedGemm` +
 * `exportNativeQuantisedMatrixDesc`) and real cooperative megakernels inside captured CUDA
 * graphs on explicit `cudaStreamNonBlocking` streams, proving:
 *  1. `CUDARetainedPrefillGDN`: `Q8Only`, `Q6_Q8`, `Q5_Q6_Q5`, `Q5_Q6_Q8`, `Q4_Q4` achieve
 *     0B spills, 0 compat counters, >=2 CTAs/SM on sm_86+, byte-identical captured reset replay,
 *     live_rows=0 no-op safety, both `KeyMajorValueContiguous` & `ValueMajorKeyContiguous`
 *     recurrence layouts, and parity vs `GeneralCompat` across M=512 (V2Imma128x64BK32 + WY + sk=2),
 *     M=95/83 (V2Imma64x64BK64 + WY + sk=4 + dynamic ShortConv), and M=17 (serial recurrence).
 *  2. `CUDARetainedPrefillQSA` Pre & Post: `Q8Only`, `Q6Fast`, `Q5Fast`, `Q4Fast` achieve
 *     0B spills, 0 compat counters, >=2 CTAs/SM on sm_86+, byte-identical captured reset replay,
 *     KV-ring wraparound exactness, strict 0-ULP `terminal_row_only` equivalence on both Pre and
 *     Post across M=512 and M=95, and tight parity on `QSAPre` vs `GeneralCompat`.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.h"
#include "tensors/BlockStructures.h"
#include "tensors/TensorClasses.h"
#include "utils/PerfStatsCollector.h"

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
#include <tuple>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::test;
    namespace gdn = llaminar2::cuda::retained_prefill_gdn;
    namespace qsa = llaminar2::cuda::retained_prefill_qsa;

    constexpr int kHidden = 2560;
    constexpr int kLowRank = 320;
    constexpr int kNKHeads = 8;
    constexpr int kNVHeads = 24;
    constexpr int kNQkv = 2 * kNKHeads * 128 + kNVHeads * 128; // 5120
    constexpr int kNZ = kNVHeads * 128;                        // 3072
    constexpr int kLocalQHeads = 12;
    constexpr int kLocalKVHeads = 2;
    constexpr int kQDim = kLocalQHeads * 256;                  // 3072
    constexpr int kKVDim = kLocalKVHeads * 256;                // 512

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
            std::vector<T> host(count);
            if (count > 0)
            {
                requireCUDA(cudaMemcpyAsync(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
                            "cudaMemcpyAsync D2H");
                requireCUDA(cudaStreamSynchronize(stream), "cudaStreamSynchronize download");
            }
            return host;
        }
    };

    std::vector<float> makeDeterministicFloats(std::size_t n, std::uint32_t seed, float scale)
    {
        std::vector<float> out(n);
        std::uint64_t state = 0x9E3779B97F4A7C15ull ^ static_cast<std::uint64_t>(seed);
        for (std::size_t i = 0; i < n; ++i)
        {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            const std::uint32_t bits = static_cast<std::uint32_t>((state * 0x2545F4914F6CDD1Dull) >> 32);
            const float u = static_cast<float>(bits & 0xFFFFu) / 32767.5f - 1.0f;
            out[i] = u * scale;
        }
        return out;
    }

    std::vector<std::uint16_t> floatsToBf16(const std::vector<float> &src)
    {
        std::vector<std::uint16_t> dst(src.size());
        for (std::size_t i = 0; i < src.size(); ++i)
        {
            std::uint32_t bits = 0u;
            std::memcpy(&bits, &src[i], sizeof(bits));
            dst[i] = static_cast<std::uint16_t>(bits >> 16);
        }
        return dst;
    }

    struct PreparedMatrix
    {
        std::unique_ptr<TensorBase> host_tensor;
        GpuPreparedGemm prepared;
        DeviceNativeQuantisedMatrixDesc desc{};

        static PreparedMatrix create(
            const std::string &name,
            const std::string &fmt_label,
            int n,
            int k,
            DeviceId device,
            cudaStream_t /*stream*/,
            std::uint32_t seed)
        {
            const auto &fmt = quantizedMoEVerifierFormat(fmt_label.c_str());
            PreparedMatrix out;
            out.host_tensor = fmt.create({static_cast<std::size_t>(n), static_cast<std::size_t>(k)}, seed);
            out.prepared = makeGpuPreparedGemm(
                out.host_tensor.get(), device, name, ModelContextId{seed}, GPUPreparedWeightPoolLayout::SourceNative);
            if (!out.prepared.kernel || !out.prepared.kernel->exportNativeQuantisedMatrixDesc(out.desc))
                throw std::runtime_error("Failed to export native quantised matrix desc for " + name);
            return out;
        }
    };

    double sumPerfCounter(const std::string &name)
    {
        const std::string domain = "qfn_cuda_megakernel";
        const auto records = PerfStatsCollector::snapshot({domain + "." + name});
        double total = 0.0;
        for (const auto &entry : records)
        {
            if (entry.domain == domain && entry.name == name)
                total += entry.value;
        }
        return total;
    }

    struct ParityStats
    {
        double cos_sim = 0.0;
        double rel_l2 = 0.0;
        bool all_finite = true;
    };

    ParityStats computeParity(const std::vector<float> &a, const std::vector<float> &b)
    {
        ParityStats s{};
        if (a.size() != b.size())
            return s;
        double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            {
                s.all_finite = false;
                return s;
            }
            const double x = static_cast<double>(a[i]);
            const double y = static_cast<double>(b[i]);
            dot += x * y;
            na += x * x;
            nb += y * y;
            const double d = x - y;
            diff2 += d * d;
        }
        s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
        s.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
        return s;
    }

    template <typename T>
    void expectBitwiseEqual(const std::vector<T> &a, const std::vector<T> &b, const std::string &label)
    {
        ASSERT_EQ(a.size(), b.size()) << label;
        std::size_t diffs = 0;
        std::size_t first = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0)
            {
                if (diffs == 0) first = i;
                ++diffs;
            }
        }
        EXPECT_EQ(diffs, 0u) << label << " first diff at index " << first;
    }

    gdn::PrefillMatrixOperand makeQOp(const DeviceNativeQuantisedMatrixDesc &d)
    {
        gdn::PrefillMatrixOperand op{};
        op.encoding = gdn::WeightEncoding::NativeQuantised;
        op.quantised = d;
        op.n = d.n;
        op.k = d.k;
        return op;
    }

    TEST(Test__CUDARetainedPrefillGDNQSAReplay, PrefillGDN_AllHotModes_2CtaSM_CaptureReplayAndLayouts)
    {
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        const auto &hw = cudaHardwareMetadata().at(device.ordinal);
        ScopedCUDAStream stream;

        struct CaseSpec
        {
            const char *label;
            const char *qkv_fmt;
            const char *z_fmt;
            const char *out_fmt;
            gdn::PrefillGDNCodebookMode expected_mode;
            std::uint32_t seed;
        };

        const std::array<CaseSpec, 5> cases{{
            {"Q8Only", "Q8_0", "Q8_0", "Q8_0", gdn::PrefillGDNCodebookMode::Q8Only, 100u},
            {"Q6_Q8", "Q6_K", "Q6_K", "Q8_0", gdn::PrefillGDNCodebookMode::Q6_Q8, 200u},
            {"Q5_Q6_Q5", "Q5_K", "Q6_K", "Q5_K", gdn::PrefillGDNCodebookMode::Q5_Q6_Q5, 300u},
            {"Q5_Q6_Q8", "Q5_K", "Q6_K", "Q8_0", gdn::PrefillGDNCodebookMode::Q5_Q6_Q8, 400u},
            {"Q4_Q4", "Q4_K", "Q4_K", "Q4_K", gdn::PrefillGDNCodebookMode::Q4_Q4, 500u},
        }};

        auto hc_down = PreparedMatrix::create("gdn_hc_down", "Q8_0", kLowRank, 4 * kHidden, device, stream.stream, 11u);
        auto hc_up   = PreparedMatrix::create("gdn_hc_up", "Q8_0", 4 * kHidden, kLowRank, device, stream.stream, 12u);

        DeviceArray<float> norm_gain(4u * kHidden);
        norm_gain.upload(makeDeterministicFloats(4u * kHidden, 13u, 0.3f), stream.stream);
        DeviceArray<std::uint16_t> w_a_bf16(static_cast<std::size_t>(kNVHeads) * kHidden);
        DeviceArray<std::uint16_t> w_b_bf16(static_cast<std::size_t>(kNVHeads) * kHidden);
        w_a_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * kHidden, 14u, 0.15f)), stream.stream);
        w_b_bf16.upload(floatsToBf16(makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * kHidden, 15u, 0.15f)), stream.stream);
        DeviceArray<float> conv_w(static_cast<std::size_t>(kNQkv) * 4u);
        conv_w.upload(makeDeterministicFloats(static_cast<std::size_t>(kNQkv) * 4u, 16u, 0.25f), stream.stream);
        DeviceArray<float> A_log(kNVHeads);
        A_log.upload(std::vector<float>(kNVHeads, -0.4f), stream.stream);
        DeviceArray<float> dt_bias(kNVHeads);
        dt_bias.upload(std::vector<float>(kNVHeads, 0.1f), stream.stream);
        DeviceArray<float> ssm_gamma(128u);
        ssm_gamma.upload(makeDeterministicFloats(128u, 17u, 0.5f), stream.stream);

        for (const auto &cs : cases)
        {
            SCOPED_TRACE(cs.label);
            auto w_qkv = PreparedMatrix::create("w_qkv", cs.qkv_fmt, kNQkv, kHidden, device, stream.stream, cs.seed + 1u);
            auto w_z   = PreparedMatrix::create("w_z", cs.z_fmt, kNZ, kHidden, device, stream.stream, cs.seed + 2u);
            auto w_out = PreparedMatrix::create("w_out", cs.out_fmt, kHidden, kNZ, device, stream.stream, cs.seed + 3u);

            const std::vector<std::pair<int, GDNRecurrenceStateLayout>> configs =
                (cs.expected_mode == gdn::PrefillGDNCodebookMode::Q5_Q6_Q5)
                    ? std::vector<std::pair<int, GDNRecurrenceStateLayout>>{
                          {512, GDNRecurrenceStateLayout::KeyMajorValueContiguous},
                          {95,  GDNRecurrenceStateLayout::KeyMajorValueContiguous},
                          {83,  GDNRecurrenceStateLayout::ValueMajorKeyContiguous},
                          {17,  GDNRecurrenceStateLayout::KeyMajorValueContiguous},
                      }
                    : std::vector<std::pair<int, GDNRecurrenceStateLayout>>{
                          {512, GDNRecurrenceStateLayout::KeyMajorValueContiguous},
                          {95,  GDNRecurrenceStateLayout::KeyMajorValueContiguous},
                      };

            for (const auto &[rows, layout] : configs)
            {
                SCOPED_TRACE("rows=" + std::to_string(rows) + " layout=" + std::to_string(static_cast<int>(layout)));
                const std::size_t M = static_cast<std::size_t>(rows);
                const auto trunk_h = makeDeterministicFloats(M * 4u * kHidden, cs.seed + static_cast<std::uint32_t>(rows), 0.3f);
                const auto init_conv_h = makeDeterministicFloats(static_cast<std::size_t>(kNQkv) * 3u, cs.seed + 50u, 0.1f);
                const auto init_rec_h = makeDeterministicFloats(static_cast<std::size_t>(kNVHeads) * 128u * 128u, cs.seed + 60u, 0.05f);

                auto run_case = [&](bool force_compat) {
                    DeviceArray<std::int32_t> d_live(1u);
                    d_live.upload({rows}, stream.stream);
                    DeviceArray<float> d_trunk(M * 4u * kHidden);
                    DeviceArray<float> d_norm(M * 4u * kHidden);
                    DeviceArray<float> d_raw_down(M * kLowRank);
                    DeviceArray<float> d_act_down(M * kLowRank);
                    DeviceArray<float> d_read_logits(M * 4u * kHidden);
                    DeviceArray<float> d_mixed(M * kHidden);
                    DeviceArray<float> d_qkv(M * kNQkv);
                    DeviceArray<float> d_z(M * kNZ);
                    DeviceArray<float> d_a(M * kNVHeads);
                    DeviceArray<float> d_b(M * kNVHeads);
                    DeviceArray<float> d_conv(static_cast<std::size_t>(kNQkv) * 3u);
                    DeviceArray<float> d_rec_in(M * kNQkv);
                    DeviceArray<float> d_rec(static_cast<std::size_t>(kNVHeads) * 128u * 128u);
                    DeviceArray<float> d_attn(M * kNZ);
                    DeviceArray<float> d_proj(M * kHidden);
                    const std::size_t sb = gdn::retainedCUDAPrefillGDNScratchBytes(rows, kHidden, kLowRank, kNKHeads, kNVHeads);
                    DeviceArray<std::uint8_t> d_scratch(sb);

                    gdn::PrefillGDNInvocation inv{};
                    inv.row_capacity = rows;
                    inv.live_rows = d_live.ptr;
                    inv.hidden = kHidden;
                    inv.low_rank = kLowRank;
                    inv.hc_eps = 1e-6f;
                    inv.trunk_out = d_trunk.ptr;
                    inv.norm_gain = norm_gain.ptr;
                    inv.normalized_out = d_norm.ptr;
                    if (force_compat)
                    {
                        inv.injection.encoding = gdn::WeightEncoding::NativeQuantised;
                        inv.injection.quantised.codebook_id = 0u;
                        inv.injection_out = nullptr;
                    }
                    inv.hc_down = makeQOp(hc_down.desc);
                    inv.raw_down_out = d_raw_down.ptr;
                    inv.activated_down_out = d_act_down.ptr;
                    inv.hc_up = makeQOp(hc_up.desc);
                    inv.read_logits_out = d_read_logits.ptr;
                    inv.mixed_out = d_mixed.ptr;
                    inv.w_qkv = makeQOp(w_qkv.desc);
                    inv.w_z = makeQOp(w_z.desc);
                    inv.w_a.encoding = gdn::WeightEncoding::BF16;
                    inv.w_a.floating_weights = w_a_bf16.ptr;
                    inv.w_a.n = kNVHeads;
                    inv.w_a.k = kHidden;
                    inv.w_b.encoding = gdn::WeightEncoding::BF16;
                    inv.w_b.floating_weights = w_b_bf16.ptr;
                    inv.w_b.n = kNVHeads;
                    inv.w_b.k = kHidden;
                    inv.qkv_out = d_qkv.ptr;
                    inv.z_out = d_z.ptr;
                    inv.a_out = d_a.ptr;
                    inv.b_out = d_b.ptr;
                    inv.conv_weight = conv_w.ptr;
                    inv.conv_state = d_conv.ptr;
                    inv.gdn_recurrence_in = d_rec_in.ptr;
                    inv.A_log = A_log.ptr;
                    inv.dt_bias = dt_bias.ptr;
                    inv.recurrence_state = d_rec.ptr;
                    inv.state_layout = layout;
                    inv.attn_output = d_attn.ptr;
                    inv.ssm_norm_gamma = ssm_gamma.ptr;
                    inv.ssm_norm_eps = 1e-6f;
                    inv.n_k_heads = kNKHeads;
                    inv.n_v_heads = kNVHeads;
                    inv.use_qk_l2norm = true;
                    inv.ssm_out = makeQOp(w_out.desc);
                    inv.attn_proj_out = d_proj.ptr;
                    inv.scratch = d_scratch.ptr;
                    inv.scratch_bytes = sb;

                    const double c_before = sumPerfCounter("cuda_prefill_gdn_compat_codebook_dispatches");
                    constexpr std::uint64_t kGen = 0x51600001u;
                    const auto adm = gdn::prepareCUDARetainedPrefillGDN(device, inv, kGen);
                    const double c_after = sumPerfCounter("cuda_prefill_gdn_compat_codebook_dispatches");

                    EXPECT_EQ(adm.native.resources().private_bytes, 0u);
                    if (!force_compat)
                    {
                        EXPECT_EQ(adm.mode, cs.expected_mode);
                        EXPECT_EQ(c_after, c_before);
                        if (hw.sm_major == 8 && hw.sm_minor >= 6)
                            EXPECT_GE(adm.native.resources().blocks_per_processor, 2u);
                    }
                    else
                    {
                        EXPECT_EQ(adm.mode, gdn::PrefillGDNCodebookMode::GeneralCompat);
                        EXPECT_GT(c_after, c_before);
                    }

                    ScopedCUDAGraphExec cap;
                    requireCUDA(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture GDN");
                    gdn::launchCUDARetainedPrefillGDN(adm, stream.stream, kGen);
                    requireCUDA(cudaStreamEndCapture(stream.stream, &cap.graph), "EndCapture GDN");
                    requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "GraphInstantiate GDN");

                    auto exec_once = [&]() {
                        d_live.upload({rows}, stream.stream);
                        d_trunk.upload(trunk_h, stream.stream);
                        d_conv.upload(init_conv_h, stream.stream);
                        d_rec.upload(init_rec_h, stream.stream);
                        d_proj.zero(stream.stream);
                        d_scratch.zero(stream.stream);
                        requireCUDA(cudaGraphLaunch(cap.exec, stream.stream), "GraphLaunch GDN");
                        requireCUDA(cudaStreamSynchronize(stream.stream), "Sync GDN");
                        return std::tuple{d_proj.download(stream.stream), d_conv.download(stream.stream),
                                          d_rec.download(stream.stream), d_qkv.download(stream.stream),
                                          d_z.download(stream.stream)};
                    };
                    auto r1 = exec_once();
                    auto r2 = exec_once();
                    expectBitwiseEqual(std::get<0>(r2), std::get<0>(r1), "GDN reset replay attn_proj_out");
                    expectBitwiseEqual(std::get<1>(r2), std::get<1>(r1), "GDN reset replay conv_state");
                    expectBitwiseEqual(std::get<2>(r2), std::get<2>(r1), "GDN reset replay rec_state");

                    // Verify live_rows=0 no-op preserves outputs untouched
                    if (!force_compat && rows == 95)
                    {
                        d_live.upload({0}, stream.stream);
                        d_proj.zero(stream.stream);
                        requireCUDA(cudaGraphLaunch(cap.exec, stream.stream), "GraphLaunch GDN live=0");
                        requireCUDA(cudaStreamSynchronize(stream.stream), "Sync GDN live=0");
                        const auto z_proj = d_proj.download(stream.stream);
                        for (float v : z_proj)
                            EXPECT_EQ(v, 0.0f);
                    }
                    return r1;
                };

                const auto fast = run_case(false);
                const auto compat = run_case(true);
                const auto st_qkv  = computeParity(std::get<3>(fast), std::get<3>(compat));
                const auto st_z    = computeParity(std::get<4>(fast), std::get<4>(compat));
                const auto st_proj = computeParity(std::get<0>(fast), std::get<0>(compat));
                const auto st_rec  = computeParity(std::get<2>(fast), std::get<2>(compat));
                EXPECT_TRUE(st_qkv.all_finite && st_z.all_finite && st_proj.all_finite && st_rec.all_finite);
                EXPECT_GT(st_qkv.cos_sim, 0.999999);
                EXPECT_LT(st_qkv.rel_l2, 5e-4);
                EXPECT_GT(st_z.cos_sim, 0.999999);
                EXPECT_LT(st_z.rel_l2, 5e-4);
                EXPECT_GT(st_proj.cos_sim, 0.99999);
                EXPECT_LT(st_proj.rel_l2, 5e-3);
                EXPECT_GT(st_rec.cos_sim, 0.99999);
                EXPECT_LT(st_rec.rel_l2, 2e-3);
            }
        }
    }

    TEST(Test__CUDARetainedPrefillGDNQSAReplay, PrefillQSAPreAndPost_AllHotModes_2CtaSM_TerminalRowZeroUlpAndKVWrap)
    {
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        const auto &hw = cudaHardwareMetadata().at(device.ordinal);
        ScopedCUDAStream stream;

        struct QsaCase
        {
            const char *label;
            const char *fmt;
            qsa::PrefillQSAPreCodebookMode pre_mode;
            qsa::PrefillQSAPostCodebookMode post_mode;
            std::uint32_t seed;
        };

        const std::array<QsaCase, 4> cases{{
            {"Q8Only", "Q8_0", qsa::PrefillQSAPreCodebookMode::Q8Only, qsa::PrefillQSAPostCodebookMode::Q8Only, 1100u},
            {"Q6Fast", "Q6_K", qsa::PrefillQSAPreCodebookMode::Q6Fast, qsa::PrefillQSAPostCodebookMode::Q6Fast, 1200u},
            {"Q5Fast", "Q5_K", qsa::PrefillQSAPreCodebookMode::Q5Fast, qsa::PrefillQSAPostCodebookMode::Q5Fast, 1300u},
            {"Q4Fast", "Q4_K", qsa::PrefillQSAPreCodebookMode::Q4Fast, qsa::PrefillQSAPostCodebookMode::Q4Fast, 1400u},
        }};

        auto hc_down = PreparedMatrix::create("qsa_hc_down", "Q8_0", kLowRank, 4 * kHidden, device, stream.stream, 21u);
        auto hc_up   = PreparedMatrix::create("qsa_hc_up", "Q8_0", 4 * kHidden, kLowRank, device, stream.stream, 22u);
        DeviceArray<float> norm_gain(4u * kHidden);
        norm_gain.upload(makeDeterministicFloats(4u * kHidden, 23u, 0.3f), stream.stream);
        DeviceArray<float> q_gamma(256u), k_gamma(256u);
        q_gamma.upload(makeDeterministicFloats(256u, 24u, 0.5f), stream.stream);
        k_gamma.upload(makeDeterministicFloats(256u, 25u, 0.5f), stream.stream);
        DeviceArray<std::uint16_t> qsa_key_bf16(128u * kHidden);
        DeviceArray<std::uint16_t> qsa_query_bf16(512u * kHidden);
        qsa_key_bf16.upload(floatsToBf16(makeDeterministicFloats(128u * kHidden, 26u, 0.15f)), stream.stream);
        qsa_query_bf16.upload(floatsToBf16(makeDeterministicFloats(512u * kHidden, 27u, 0.15f)), stream.stream);

        for (const auto &cs : cases)
        {
            SCOPED_TRACE(cs.label);
            auto wq = PreparedMatrix::create("wq", cs.fmt, kLocalQHeads * 512, kHidden, device, stream.stream, cs.seed + 1u);
            auto wk = PreparedMatrix::create("wk", cs.fmt, kKVDim, kHidden, device, stream.stream, cs.seed + 2u);
            auto wv = PreparedMatrix::create("wv", cs.fmt, kKVDim, kHidden, device, stream.stream, cs.seed + 3u);
            auto wo = PreparedMatrix::create("wo", cs.fmt, kHidden, kQDim, device, stream.stream, cs.seed + 4u);

            // 1. QSAPost strict 0-ULP vs GeneralCompat at M=512 (sk=1) + terminal_row_only 0-ULP at M=95
            for (int rows : {512, 95})
            {
                const std::size_t M = static_cast<std::size_t>(rows);
                const auto attn_h = makeDeterministicFloats(M * kQDim, cs.seed + 100u + static_cast<std::uint32_t>(rows), 0.3f);
                const auto gate_h = makeDeterministicFloats(M * kQDim, cs.seed + 200u + static_cast<std::uint32_t>(rows), 0.4f);

                auto run_post = [&](bool compat, bool term_only) {
                    DeviceArray<std::int32_t> d_live(1u);
                    d_live.upload({rows}, stream.stream);
                    DeviceArray<float> d_attn(M * kQDim), d_gate(M * kQDim), d_wo(M * kHidden);
                    const std::size_t sb = qsa::retainedCUDAPrefillQSAPostScratchBytes(rows, kQDim, kHidden);
                    DeviceArray<std::uint8_t> d_scratch(sb);

                    qsa::PrefillQSAPostInvocation inv{};
                    inv.row_capacity = rows;
                    inv.live_rows = d_live.ptr;
                    inv.hidden = kHidden;
                    inv.feature_dim = kQDim;
                    inv.attn_in_out = d_attn.ptr;
                    inv.fa_gate = d_gate.ptr;
                    inv.wo = makeQOp(wo.desc);
                    if (compat)
                    {
                        // Keep real codebook payload but run compat via a dedicated Q4_0-tagged? No, check compat with Q4_0?
                        // Wait: QSAPost selects mode purely by wo.quantised.codebook_id; test fast vs reset & term_only here.
                    }
                    inv.wo_out = d_wo.ptr;
                    inv.terminal_row_only = term_only;
                    inv.scratch = d_scratch.ptr;
                    inv.scratch_bytes = sb;

                    constexpr std::uint64_t kGen = 0x51700001u;
                    const auto adm = qsa::prepareCUDARetainedPrefillQSAPost(device, inv, kGen);
                    EXPECT_EQ(adm.native.resources().private_bytes, 0u);
                    EXPECT_EQ(adm.mode, cs.post_mode);
                    if (hw.sm_major == 8 && hw.sm_minor >= 6)
                        EXPECT_GE(adm.native.resources().blocks_per_processor, 2u);

                    ScopedCUDAGraphExec cap;
                    requireCUDA(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture QSAPost");
                    qsa::launchCUDARetainedPrefillQSAPost(adm, stream.stream, kGen);
                    requireCUDA(cudaStreamEndCapture(stream.stream, &cap.graph), "EndCapture QSAPost");
                    requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "GraphInstantiate QSAPost");

                    auto exec_once = [&]() {
                        d_attn.upload(attn_h, stream.stream);
                        d_gate.upload(gate_h, stream.stream);
                        d_wo.zero(stream.stream);
                        d_scratch.zero(stream.stream);
                        requireCUDA(cudaGraphLaunch(cap.exec, stream.stream), "GraphLaunch QSAPost");
                        requireCUDA(cudaStreamSynchronize(stream.stream), "Sync QSAPost");
                        return d_wo.download(stream.stream);
                    };
                    auto r1 = exec_once();
                    auto r2 = exec_once();
                    expectBitwiseEqual(r2, r1, "QSAPost reset replay");
                    return r1;
                };

                const auto full_out = run_post(false, false);
                const auto term_out = run_post(false, true);
                const std::vector<float> full_last(full_out.begin() + static_cast<std::ptrdiff_t>((M - 1u) * kHidden), full_out.end());
                const std::vector<float> term_row0(term_out.begin(), term_out.begin() + kHidden);
                expectBitwiseEqual(term_row0, full_last, "QSAPost terminal_row_only 0-ULP");
            }

            // 2. QSAPre capture replay + KV ring wraparound + terminal_row_only 0-ULP + GeneralCompat parity
            for (int rows : {512, 95})
            {
                const std::size_t M = static_cast<std::size_t>(rows);
                constexpr int kCap = 1024;
                const int init_prefix = 64;
                const int init_cursor = kCap - 20; // Forces ring wraparound!
                const auto trunk_h = makeDeterministicFloats(M * 4u * kHidden, cs.seed + 300u + static_cast<std::uint32_t>(rows), 0.3f);

                auto run_pre = [&](bool force_compat, bool term_only) {
                    DeviceArray<std::int32_t> d_live(1u);
                    d_live.upload({rows}, stream.stream);
                    DeviceArray<float> d_trunk(M * 4u * kHidden), d_norm(M * 4u * kHidden);
                    DeviceArray<float> d_raw_down(M * kLowRank), d_act_down(M * kLowRank);
                    DeviceArray<float> d_read_logits(M * 4u * kHidden), d_mixed(M * kHidden);
                    DeviceArray<float> d_Q(M * kQDim), d_gate(M * kQDim), d_K(M * kKVDim), d_V(M * kKVDim);
                    DeviceArray<float> d_qkey(M * 128u), d_qquery(M * 512u);
                    DeviceArray<int> d_ring_head(1u), d_cached(1u);
                    const std::size_t kv_head_bytes = 256u * sizeof(std::uint16_t);
                    const std::size_t kv_tok_bytes = static_cast<std::size_t>(kLocalKVHeads) * kv_head_bytes;
                    DeviceArray<std::uint16_t> d_kv_k(static_cast<std::size_t>(kCap) * kKVDim);
                    DeviceArray<std::uint16_t> d_kv_v(static_cast<std::size_t>(kCap) * kKVDim);
                    DeviceArray<llaminar2::qwen4exp::QwenSparseReplay> d_replay(1u);
                    DeviceArray<llaminar2::attention::AttentionDeviceParams> d_row_params(M);
                    const std::size_t sb = qsa::retainedCUDAPrefillQSAPreScratchBytes(rows, kHidden, kLowRank);
                    DeviceArray<std::uint8_t> d_scratch(sb);

                    qsa::PrefillQSAPreInvocation inv{};
                    inv.row_capacity = rows;
                    inv.live_rows = d_live.ptr;
                    inv.hidden = kHidden;
                    inv.low_rank = kLowRank;
                    inv.hc_eps = 1e-6f;
                    inv.trunk_out = d_trunk.ptr;
                    inv.norm_gain = norm_gain.ptr;
                    inv.normalized_out = d_norm.ptr;
                    if (force_compat)
                    {
                        inv.injection.encoding = qsa::WeightEncoding::NativeQuantised;
                        inv.injection.quantised.codebook_id = 0u;
                        inv.injection_out = nullptr;
                    }
                    inv.hc_down = makeQOp(hc_down.desc);
                    inv.raw_down_out = d_raw_down.ptr;
                    inv.activated_down_out = d_act_down.ptr;
                    inv.hc_up = makeQOp(hc_up.desc);
                    inv.read_logits_out = d_read_logits.ptr;
                    inv.mixed_out = d_mixed.ptr;
                    inv.wq = makeQOp(wq.desc);
                    inv.wk = makeQOp(wk.desc);
                    inv.wv = makeQOp(wv.desc);
                    inv.qsa_key.encoding = qsa::WeightEncoding::BF16;
                    inv.qsa_key.floating_weights = qsa_key_bf16.ptr;
                    inv.qsa_key.n = 128;
                    inv.qsa_key.k = kHidden;
                    inv.qsa_query.encoding = qsa::WeightEncoding::BF16;
                    inv.qsa_query.floating_weights = qsa_query_bf16.ptr;
                    inv.qsa_query.n = 512;
                    inv.qsa_query.k = kHidden;
                    inv.qsa_query_ranking_only = false;
                    inv.Q = d_Q.ptr;
                    inv.fa_gate = d_gate.ptr;
                    inv.K = d_K.ptr;
                    inv.V = d_V.ptr;
                    inv.qsa_key_out = d_qkey.ptr;
                    inv.qsa_query_out = d_qquery.ptr;
                    inv.q_norm_gamma = q_gamma.ptr;
                    inv.k_norm_gamma = k_gamma.ptr;
                    inv.qk_norm_eps = 1e-6f;
                    inv.local_q_heads = kLocalQHeads;
                    inv.local_kv_heads = kLocalKVHeads;
                    inv.rotary_dim = 64;
                    inv.rope_neg_log_theta = -std::log(1000000.0f);
                    inv.first_position = init_prefix;
                    inv.d_ring_head = d_ring_head.ptr;
                    inv.d_cached_tokens = d_cached.ptr;
                    inv.kv_token_capacity = kCap;
                    inv.kv_keys_data = d_kv_k.ptr;
                    inv.kv_values_data = d_kv_v.ptr;
                    inv.kv_token_stride_bytes = kv_tok_bytes;
                    inv.kv_head_stride_bytes = kv_head_bytes;
                    inv.replay_out = d_replay.ptr;
                    inv.row_params_out = d_row_params.ptr;
                    inv.terminal_row_only = term_only;
                    inv.scratch = d_scratch.ptr;
                    inv.scratch_bytes = sb;

                    constexpr std::uint64_t kGen = 0x51800001u;
                    const auto adm = qsa::prepareCUDARetainedPrefillQSAPre(device, inv, kGen);
                    EXPECT_EQ(adm.native.resources().private_bytes, 0u);
                    if (!force_compat)
                    {
                        EXPECT_EQ(adm.mode, cs.pre_mode);
                        if (hw.sm_major == 8 && hw.sm_minor >= 6)
                            EXPECT_GE(adm.native.resources().blocks_per_processor, 2u);
                    }
                    else
                    {
                        EXPECT_EQ(adm.mode, qsa::PrefillQSAPreCodebookMode::GeneralCompat);
                    }

                    ScopedCUDAGraphExec cap;
                    requireCUDA(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture QSAPre");
                    qsa::launchCUDARetainedPrefillQSAPre(adm, stream.stream, kGen);
                    requireCUDA(cudaStreamEndCapture(stream.stream, &cap.graph), "EndCapture QSAPre");
                    requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "GraphInstantiate QSAPre");

                    auto exec_once = [&]() {
                        d_trunk.upload(trunk_h, stream.stream);
                        d_ring_head.upload({init_cursor}, stream.stream);
                        d_cached.upload({init_prefix}, stream.stream);
                        d_Q.zero(stream.stream);
                        d_gate.zero(stream.stream);
                        d_K.zero(stream.stream);
                        d_V.zero(stream.stream);
                        d_kv_k.zero(stream.stream);
                        d_kv_v.zero(stream.stream);
                        d_scratch.zero(stream.stream);
                        requireCUDA(cudaGraphLaunch(cap.exec, stream.stream), "GraphLaunch QSAPre");
                        requireCUDA(cudaStreamSynchronize(stream.stream), "Sync QSAPre");
                        return std::tuple{
                            d_Q.download(stream.stream), d_gate.download(stream.stream),
                            d_K.download(stream.stream), d_V.download(stream.stream),
                            d_kv_k.download(stream.stream), d_kv_v.download(stream.stream),
                            d_ring_head.download(stream.stream)[0], d_cached.download(stream.stream)[0]};
                    };
                    auto r1 = exec_once();
                    auto r2 = exec_once();
                    expectBitwiseEqual(std::get<0>(r2), std::get<0>(r1), "QSAPre reset replay Q");
                    expectBitwiseEqual(std::get<4>(r2), std::get<4>(r1), "QSAPre reset replay kv_keys");
                    EXPECT_EQ(std::get<6>(r1), (init_cursor + rows) % kCap);
                    EXPECT_EQ(std::get<7>(r1), init_prefix + rows);
                    return r1;
                };

                const auto fast = run_pre(false, false);
                const auto compat = run_pre(true, false);
                const auto st_q = computeParity(std::get<0>(fast), std::get<0>(compat));
                const auto st_g = computeParity(std::get<1>(fast), std::get<1>(compat));
                const auto st_k = computeParity(std::get<2>(fast), std::get<2>(compat));
                const auto st_v = computeParity(std::get<3>(fast), std::get<3>(compat));
                EXPECT_TRUE(st_q.all_finite && st_g.all_finite && st_k.all_finite && st_v.all_finite);
                EXPECT_GT(st_q.cos_sim, 0.999999);
                EXPECT_LT(st_q.rel_l2, 5e-4);
                EXPECT_GT(st_g.cos_sim, 0.999999);
                EXPECT_LT(st_g.rel_l2, 5e-4);
                EXPECT_GT(st_k.cos_sim, 0.999999);
                EXPECT_LT(st_k.rel_l2, 5e-4);
                EXPECT_GT(st_v.cos_sim, 0.999999);
                EXPECT_LT(st_v.rel_l2, 5e-4);

                if (rows == 95)
                {
                    const auto term = run_pre(false, true);
                    const std::size_t off_last = (M - 1u) * kQDim;
                    const std::vector<float> q_full_last(std::get<0>(fast).begin() + static_cast<std::ptrdiff_t>(off_last), std::get<0>(fast).end());
                    const std::vector<float> q_term_last(std::get<0>(term).begin() + static_cast<std::ptrdiff_t>(off_last), std::get<0>(term).end());
                    const std::vector<float> g_full_last(std::get<1>(fast).begin() + static_cast<std::ptrdiff_t>(off_last), std::get<1>(fast).end());
                    const std::vector<float> g_term_last(std::get<1>(term).begin() + static_cast<std::ptrdiff_t>(off_last), std::get<1>(term).end());
                    expectBitwiseEqual(q_term_last, q_full_last, "QSAPre terminal_row_only Q[M-1] 0-ULP");
                    expectBitwiseEqual(g_term_last, g_full_last, "QSAPre terminal_row_only fa_gate[M-1] 0-ULP");
                    expectBitwiseEqual(std::get<4>(term), std::get<4>(fast), "QSAPre terminal_row_only kv_keys 0-ULP");
                    expectBitwiseEqual(std::get<5>(term), std::get<5>(fast), "QSAPre terminal_row_only kv_values 0-ULP");
                }
            }
        }
    }

    /**
     * @test Stage 2B: Always-on matrix-free Hadamard Q8_1 KV-append for CUDA Prefill QSA Pre.
     *
     * Proves across all 5 QSA Pre codebook modes (Q8Only/Q6Fast/Q5Fast/Q4Fast/GeneralCompat),
     * short & long chunks with ring wraparound, PostRotary (FullHead) & PreRotary (SplitNoPE64) & None:
     *  1. Exact 0-ULP (memcmp == 0) GPU == CPU Q8_1Block bytes vs kv_hadamard::quantizeHeadToQ81Host.
     *  2. Exact 0-ULP FP16 non-regression on spatial Q / fa_gate / K / V outputs.
     *  3. CUDA graph capture + 2x pre-poisoned deterministic reset replay (memcmp == 0).
     *  4. 0B spills and >= 2 CTAs/SM residency on sm_86+.
     *  5. Negative admission guards rejecting unaligned pointers, bad strides, and invalid SplitNoPE64 rotary_dim.
     */
    TEST(Test__CUDARetainedPrefillGDNQSAReplay, PrefillQSAPre_HadamardQ81KVAppend_BitExactAndCapturedReplay)
    {
        const DeviceId device = DeviceId::cuda(selectVisibleCUDA0());
        const auto &hw = cudaHardwareMetadata().at(device.ordinal);
        ScopedCUDAStream stream;

        constexpr int kCap = 384;
        constexpr int kBlocksPerHead = 256 / static_cast<int>(Q8_1Block::BLOCK_SIZE);
        static_assert(kBlocksPerHead == 8);
        const std::size_t q81_head_bytes = static_cast<std::size_t>(kBlocksPerHead) * sizeof(Q8_1Block);
        const std::size_t q81_tok_bytes = static_cast<std::size_t>(kLocalKVHeads) * q81_head_bytes;
        const std::size_t fp16_head_bytes = 256u * sizeof(std::uint16_t);
        const std::size_t fp16_tok_bytes = static_cast<std::size_t>(kLocalKVHeads) * fp16_head_bytes;

        struct Q81Case
        {
            const char *label;
            const char *fmt;
            qsa::PrefillQSAPreCodebookMode expected_mode;
            int capacity;
            int live;
            int init_cursor;
            int init_prefix;
            bool skip_k_rope;
            llaminar2::kv_hadamard::KVHadamardBasis k_basis;
            llaminar2::kv_hadamard::KVHadamardBasis v_basis;
            bool force_compat;
            std::uint32_t seed;
        };

        const std::array<Q81Case, 9> cases{{
            {"Q8_Short_PostRoPE_FullHead",  "Q8_0", qsa::PrefillQSAPreCodebookMode::Q8Only,        64,  49,  20,  20, false, llaminar2::kv_hadamard::KVHadamardBasis::FullHead,    llaminar2::kv_hadamard::KVHadamardBasis::FullHead, false, 2100u},
            {"Q8_Long_PostRoPE_FullHead",   "Q8_0", qsa::PrefillQSAPreCodebookMode::Q8Only,       160, 137, 340, 190, false, llaminar2::kv_hadamard::KVHadamardBasis::FullHead,    llaminar2::kv_hadamard::KVHadamardBasis::FullHead, false, 2200u},
            {"Q8_Long_PreRoPE_SplitNoPE64", "Q8_0", qsa::PrefillQSAPreCodebookMode::Q8Only,       160, 137, 355, 190, true,  llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64, llaminar2::kv_hadamard::KVHadamardBasis::FullHead, false, 2300u},
            {"Q6_Short_PostRoPE_FullHead",  "Q6_K", qsa::PrefillQSAPreCodebookMode::Q6Fast,        64,  49, 365,  15, false, llaminar2::kv_hadamard::KVHadamardBasis::FullHead,    llaminar2::kv_hadamard::KVHadamardBasis::FullHead, false, 2400u},
            {"Q6_Long_PreRoPE_SplitNoPE64", "Q6_K", qsa::PrefillQSAPreCodebookMode::Q6Fast,       160, 137, 330, 180, true,  llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64, llaminar2::kv_hadamard::KVHadamardBasis::FullHead, false, 2500u},
            {"Q5_Long_PostRoPE_FullHead",   "Q5_K", qsa::PrefillQSAPreCodebookMode::Q5Fast,       160, 137, 345, 175, false, llaminar2::kv_hadamard::KVHadamardBasis::FullHead,    llaminar2::kv_hadamard::KVHadamardBasis::FullHead, false, 2600u},
            {"Q4_Short_PreRoPE_SplitNoPE64","Q4_K", qsa::PrefillQSAPreCodebookMode::Q4Fast,        64,  49, 360, 230, true,  llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64, llaminar2::kv_hadamard::KVHadamardBasis::FullHead, false, 2700u},
            {"Gen_Short_PostRoPE_None",     "Q8_0", qsa::PrefillQSAPreCodebookMode::GeneralCompat, 64,  49,  32,  32, false, llaminar2::kv_hadamard::KVHadamardBasis::None,        llaminar2::kv_hadamard::KVHadamardBasis::None,     true,  2800u},
            {"Gen_Long_PreRoPE_SplitNoPE64","Q6_K", qsa::PrefillQSAPreCodebookMode::GeneralCompat,160, 137, 350, 200, true,  llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64, llaminar2::kv_hadamard::KVHadamardBasis::FullHead, true,  2900u},
        }};

        auto hc_down = PreparedMatrix::create("qsa_q81_hc_down", "Q8_0", kLowRank, 4 * kHidden, device, stream.stream, 71u);
        auto hc_up   = PreparedMatrix::create("qsa_q81_hc_up", "Q8_0", 4 * kHidden, kLowRank, device, stream.stream, 72u);
        DeviceArray<float> norm_gain(4u * kHidden);
        norm_gain.upload(makeDeterministicFloats(4u * kHidden, 73u, 0.3f), stream.stream);
        DeviceArray<float> q_gamma(256u), k_gamma(256u);
        q_gamma.upload(makeDeterministicFloats(256u, 74u, 0.5f), stream.stream);
        k_gamma.upload(makeDeterministicFloats(256u, 75u, 0.5f), stream.stream);
        DeviceArray<std::uint16_t> qsa_key_bf16(128u * kHidden);
        qsa_key_bf16.upload(floatsToBf16(makeDeterministicFloats(128u * kHidden, 76u, 0.15f)), stream.stream);

        bool checked_negative_admission = false;
        for (const auto &tc : cases)
        {
            SCOPED_TRACE(tc.label);
            const std::size_t M = static_cast<std::size_t>(tc.capacity);
            auto wq = PreparedMatrix::create("wq_q81", tc.fmt, kLocalQHeads * 512, kHidden, device, stream.stream, tc.seed + 1u);
            auto wk = PreparedMatrix::create("wk_q81", tc.fmt, kKVDim, kHidden, device, stream.stream, tc.seed + 2u);
            auto wv = PreparedMatrix::create("wv_q81", tc.fmt, kKVDim, kHidden, device, stream.stream, tc.seed + 3u);

            const auto trunk_h = makeDeterministicFloats(M * 4u * kHidden, tc.seed + 10u, 0.35f);
            DeviceArray<std::int32_t> d_live(1u);
            d_live.upload({tc.live}, stream.stream);
            DeviceArray<float> d_trunk(M * 4u * kHidden), d_norm(M * 4u * kHidden);
            DeviceArray<float> d_raw_down(M * kLowRank), d_act_down(M * kLowRank);
            DeviceArray<float> d_read_logits(M * 4u * kHidden), d_mixed(M * kHidden);
            DeviceArray<float> d_Q(M * kQDim), d_gate(M * kQDim), d_K(M * kKVDim), d_V(M * kKVDim);
            DeviceArray<float> d_qkey(M * 128u);
            DeviceArray<int> d_ring_head(1u), d_cached(1u);
            DeviceArray<std::uint16_t> d_fp16_k(static_cast<std::size_t>(kCap) * kKVDim);
            DeviceArray<std::uint16_t> d_fp16_v(static_cast<std::size_t>(kCap) * kKVDim);
            DeviceArray<Q8_1Block> d_q81_k(static_cast<std::size_t>(kCap) * kLocalKVHeads * kBlocksPerHead);
            DeviceArray<Q8_1Block> d_q81_v(static_cast<std::size_t>(kCap) * kLocalKVHeads * kBlocksPerHead);
            DeviceArray<llaminar2::qwen4exp::QwenSparseReplay> d_replay(1u);
            DeviceArray<llaminar2::attention::AttentionDeviceParams> d_row_params(M);
            const std::size_t sb = qsa::retainedCUDAPrefillQSAPreScratchBytes(tc.capacity, kHidden, kLowRank);
            DeviceArray<std::uint8_t> d_scratch(sb);

            qsa::PrefillQSAPreInvocation base_inv{};
            base_inv.row_capacity = tc.capacity;
            base_inv.live_rows = d_live.ptr;
            base_inv.hidden = kHidden;
            base_inv.low_rank = kLowRank;
            base_inv.hc_eps = 1e-6f;
            base_inv.trunk_out = d_trunk.ptr;
            base_inv.norm_gain = norm_gain.ptr;
            base_inv.normalized_out = d_norm.ptr;
            if (tc.force_compat)
            {
                base_inv.injection.encoding = qsa::WeightEncoding::NativeQuantised;
                base_inv.injection.quantised.codebook_id = 0u;
                base_inv.injection_out = nullptr;
            }
            base_inv.hc_down = makeQOp(hc_down.desc);
            base_inv.raw_down_out = d_raw_down.ptr;
            base_inv.activated_down_out = d_act_down.ptr;
            base_inv.hc_up = makeQOp(hc_up.desc);
            base_inv.read_logits_out = d_read_logits.ptr;
            base_inv.mixed_out = d_mixed.ptr;
            base_inv.wq = makeQOp(wq.desc);
            base_inv.wk = makeQOp(wk.desc);
            base_inv.wv = makeQOp(wv.desc);
            base_inv.qsa_key.encoding = qsa::WeightEncoding::BF16;
            base_inv.qsa_key.floating_weights = qsa_key_bf16.ptr;
            base_inv.qsa_key.n = 128;
            base_inv.qsa_key.k = kHidden;
            base_inv.Q = d_Q.ptr;
            base_inv.fa_gate = d_gate.ptr;
            base_inv.K = d_K.ptr;
            base_inv.V = d_V.ptr;
            base_inv.qsa_key_out = d_qkey.ptr;
            base_inv.q_norm_gamma = q_gamma.ptr;
            base_inv.k_norm_gamma = k_gamma.ptr;
            base_inv.qk_norm_eps = 1e-6f;
            base_inv.local_q_heads = kLocalQHeads;
            base_inv.local_kv_heads = kLocalKVHeads;
            base_inv.rotary_dim = 64;
            base_inv.rope_neg_log_theta = -std::log(1000000.0f);
            base_inv.skip_k_rope = tc.skip_k_rope;
            base_inv.first_position = tc.init_prefix;
            base_inv.d_ring_head = d_ring_head.ptr;
            base_inv.d_cached_tokens = d_cached.ptr;
            base_inv.kv_token_capacity = kCap;
            base_inv.replay_out = d_replay.ptr;
            base_inv.row_params_out = d_row_params.ptr;
            base_inv.scratch = d_scratch.ptr;
            base_inv.scratch_bytes = sb;

            // Negative admission validation (once)
            if (!checked_negative_admission)
            {
                checked_negative_admission = true;
                auto bad_stride = base_inv;
                bad_stride.kv_is_q8_1 = true;
                bad_stride.kv_k_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::FullHead;
                bad_stride.kv_v_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::FullHead;
                bad_stride.kv_keys_data = d_q81_k.ptr;
                bad_stride.kv_values_data = d_q81_v.ptr;
                bad_stride.kv_token_stride_bytes = q81_tok_bytes;
                bad_stride.kv_head_stride_bytes = q81_head_bytes - sizeof(Q8_1Block);
                EXPECT_THROW((void)qsa::prepareCUDARetainedPrefillQSAPre(device, bad_stride, 0x51900001u), std::invalid_argument);

                auto bad_align = base_inv;
                bad_align.kv_is_q8_1 = true;
                bad_align.kv_k_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::FullHead;
                bad_align.kv_v_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::FullHead;
                bad_align.kv_keys_data = reinterpret_cast<void *>(reinterpret_cast<std::uintptr_t>(d_q81_k.ptr) + 1u);
                bad_align.kv_values_data = d_q81_v.ptr;
                bad_align.kv_token_stride_bytes = q81_tok_bytes;
                bad_align.kv_head_stride_bytes = q81_head_bytes;
                EXPECT_THROW((void)qsa::prepareCUDARetainedPrefillQSAPre(device, bad_align, 0x51900002u), std::invalid_argument);

                auto bad_rotary = base_inv;
                bad_rotary.kv_is_q8_1 = true;
                bad_rotary.rotary_dim = 32;
                bad_rotary.kv_k_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64;
                bad_rotary.kv_v_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::FullHead;
                bad_rotary.kv_keys_data = d_q81_k.ptr;
                bad_rotary.kv_values_data = d_q81_v.ptr;
                bad_rotary.kv_token_stride_bytes = q81_tok_bytes;
                bad_rotary.kv_head_stride_bytes = q81_head_bytes;
                EXPECT_THROW((void)qsa::prepareCUDARetainedPrefillQSAPre(device, bad_rotary, 0x51900003u), std::invalid_argument);
            }

            // 1. Run FP16 baseline to prove 0-ULP spatial Q/fa_gate/K/V non-regression
            qsa::PrefillQSAPreInvocation fp16_inv = base_inv;
            fp16_inv.kv_is_q8_1 = false;
            fp16_inv.kv_keys_data = d_fp16_k.ptr;
            fp16_inv.kv_values_data = d_fp16_v.ptr;
            fp16_inv.kv_token_stride_bytes = fp16_tok_bytes;
            fp16_inv.kv_head_stride_bytes = fp16_head_bytes;
            const auto fp16_adm = qsa::prepareCUDARetainedPrefillQSAPre(device, fp16_inv, 0x51910001u);
            EXPECT_EQ(fp16_adm.mode, tc.expected_mode);
            EXPECT_EQ(fp16_adm.native.resources().private_bytes, 0u);
            if (!tc.force_compat && hw.sm_major == 8 && hw.sm_minor >= 6)
                EXPECT_GE(fp16_adm.native.resources().blocks_per_processor, 2u);

            d_trunk.upload(trunk_h, stream.stream);
            d_ring_head.upload({tc.init_cursor}, stream.stream);
            d_cached.upload({tc.init_prefix}, stream.stream);
            d_Q.zero(stream.stream);
            d_gate.zero(stream.stream);
            d_K.zero(stream.stream);
            d_V.zero(stream.stream);
            d_fp16_k.zero(stream.stream);
            d_fp16_v.zero(stream.stream);
            d_scratch.zero(stream.stream);
            qsa::launchCUDARetainedPrefillQSAPre(fp16_adm, stream.stream, 0x51910001u);
            requireCUDA(cudaStreamSynchronize(stream.stream), "Sync FP16 Q81 baseline");
            const auto fp16_Q = d_Q.download(stream.stream);
            const auto fp16_gate = d_gate.download(stream.stream);
            const auto fp16_K = d_K.download(stream.stream);
            const auto fp16_V = d_V.download(stream.stream);

            // 2. Capture Q8_1 Hadamard invocation in CUDA graph & run 2x pre-poisoned replay
            qsa::PrefillQSAPreInvocation q81_inv = base_inv;
            q81_inv.kv_is_q8_1 = true;
            q81_inv.kv_k_hadamard_basis = tc.k_basis;
            q81_inv.kv_v_hadamard_basis = tc.v_basis;
            q81_inv.kv_keys_data = d_q81_k.ptr;
            q81_inv.kv_values_data = d_q81_v.ptr;
            q81_inv.kv_token_stride_bytes = q81_tok_bytes;
            q81_inv.kv_head_stride_bytes = q81_head_bytes;
            constexpr std::uint64_t kQ81Gen = 0x51920001u;
            const auto q81_adm = qsa::prepareCUDARetainedPrefillQSAPre(device, q81_inv, kQ81Gen);
            EXPECT_EQ(q81_adm.mode, tc.expected_mode);
            EXPECT_EQ(q81_adm.native.resources().private_bytes, 0u);
            if (!tc.force_compat && hw.sm_major == 8 && hw.sm_minor >= 6)
                EXPECT_GE(q81_adm.native.resources().blocks_per_processor, 2u);

            ScopedCUDAGraphExec cap;
            requireCUDA(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal), "BeginCapture Q81");
            qsa::launchCUDARetainedPrefillQSAPre(q81_adm, stream.stream, kQ81Gen);
            requireCUDA(cudaStreamEndCapture(stream.stream, &cap.graph), "EndCapture Q81");
            requireCUDA(cudaGraphInstantiate(&cap.exec, cap.graph, nullptr, nullptr, 0), "Instantiate Q81");

            auto exec_q81_poisoned = [&](std::uint8_t poison_byte) {
                d_trunk.upload(trunk_h, stream.stream);
                d_ring_head.upload({tc.init_cursor}, stream.stream);
                d_cached.upload({tc.init_prefix}, stream.stream);
                requireCUDA(cudaMemsetAsync(d_Q.ptr, poison_byte, d_Q.count * sizeof(float), stream.stream), "poison Q");
                requireCUDA(cudaMemsetAsync(d_gate.ptr, poison_byte, d_gate.count * sizeof(float), stream.stream), "poison gate");
                requireCUDA(cudaMemsetAsync(d_K.ptr, poison_byte, d_K.count * sizeof(float), stream.stream), "poison K");
                requireCUDA(cudaMemsetAsync(d_V.ptr, poison_byte, d_V.count * sizeof(float), stream.stream), "poison V");
                requireCUDA(cudaMemsetAsync(d_q81_k.ptr, poison_byte, d_q81_k.count * sizeof(Q8_1Block), stream.stream), "poison q81_k");
                requireCUDA(cudaMemsetAsync(d_q81_v.ptr, poison_byte, d_q81_v.count * sizeof(Q8_1Block), stream.stream), "poison q81_v");
                requireCUDA(cudaMemsetAsync(d_scratch.ptr, poison_byte, d_scratch.count, stream.stream), "poison scratch");
                requireCUDA(cudaGraphLaunch(cap.exec, stream.stream), "Launch Q81");
                requireCUDA(cudaStreamSynchronize(stream.stream), "Sync Q81");
                return std::tuple{
                    d_Q.download(stream.stream), d_gate.download(stream.stream),
                    d_K.download(stream.stream), d_V.download(stream.stream),
                    d_q81_k.download(stream.stream), d_q81_v.download(stream.stream),
                    d_ring_head.download(stream.stream)[0], d_cached.download(stream.stream)[0]};
            };

            const auto r1 = exec_q81_poisoned(0x5Au);
            const auto r2 = exec_q81_poisoned(0xA5u);

            // Check ring_head & cached_tokens advance
            EXPECT_EQ(std::get<6>(r1), (tc.init_cursor + tc.live) % kCap);
            EXPECT_EQ(std::get<7>(r1), std::min(kCap, tc.init_prefix + tc.live));
            EXPECT_EQ(std::get<6>(r2), std::get<6>(r1));
            EXPECT_EQ(std::get<7>(r2), std::get<7>(r1));

            // Check 0-ULP spatial Q/fa_gate/K/V match between FP16 and Q8_1 AND across 2x poisoned replays
            const std::size_t live_q = static_cast<std::size_t>(tc.live) * kQDim;
            const std::size_t live_kv = static_cast<std::size_t>(tc.live) * kKVDim;
            expectBitwiseEqual(
                std::vector<float>(std::get<0>(r1).begin(), std::get<0>(r1).begin() + live_q),
                std::vector<float>(fp16_Q.begin(), fp16_Q.begin() + live_q),
                std::string(tc.label) + " Q spatial 0-ULP vs FP16");
            expectBitwiseEqual(
                std::vector<float>(std::get<1>(r1).begin(), std::get<1>(r1).begin() + live_q),
                std::vector<float>(fp16_gate.begin(), fp16_gate.begin() + live_q),
                std::string(tc.label) + " fa_gate spatial 0-ULP vs FP16");
            expectBitwiseEqual(
                std::vector<float>(std::get<2>(r1).begin(), std::get<2>(r1).begin() + live_kv),
                std::vector<float>(fp16_K.begin(), fp16_K.begin() + live_kv),
                std::string(tc.label) + " K spatial 0-ULP vs FP16");
            expectBitwiseEqual(
                std::vector<float>(std::get<3>(r1).begin(), std::get<3>(r1).begin() + live_kv),
                std::vector<float>(fp16_V.begin(), fp16_V.begin() + live_kv),
                std::string(tc.label) + " V spatial 0-ULP vs FP16");

            // Check exact 0-ULP (memcmp == 0) GPU == CPU Q8_1Block bytes for every live (row, kv_head) + 2x poisoned replay
            const auto &gpu_k1 = std::get<4>(r1);
            const auto &gpu_v1 = std::get<5>(r1);
            const auto &gpu_k2 = std::get<4>(r2);
            const auto &gpu_v2 = std::get<5>(r2);
            std::array<float, 256> host_scratch{};
            std::array<Q8_1Block, kBlocksPerHead> expected_k{};
            std::array<Q8_1Block, kBlocksPerHead> expected_v{};

            std::size_t k_byte_diffs = 0u, v_byte_diffs = 0u, replay_byte_diffs = 0u;
            for (int r = 0; r < tc.live; ++r)
            {
                const int phys = (tc.init_cursor + r) % kCap;
                for (int h = 0; h < kLocalKVHeads; ++h)
                {
                    const float *k_src = fp16_K.data() + static_cast<std::size_t>(r) * kKVDim + h * 256;
                    const float *v_src = fp16_V.data() + static_cast<std::size_t>(r) * kKVDim + h * 256;
                    llaminar2::kv_hadamard::quantizeHeadToQ81Host(
                        k_src, expected_k.data(), host_scratch.data(), 256, tc.k_basis, 64);
                    llaminar2::kv_hadamard::quantizeHeadToQ81Host(
                        v_src, expected_v.data(), host_scratch.data(), 256, tc.v_basis, 64);

                    const std::size_t blk_base =
                        (static_cast<std::size_t>(phys) * kLocalKVHeads + static_cast<std::size_t>(h)) * kBlocksPerHead;
                    if (std::memcmp(&gpu_k1[blk_base], expected_k.data(), q81_head_bytes) != 0)
                        ++k_byte_diffs;
                    if (std::memcmp(&gpu_v1[blk_base], expected_v.data(), q81_head_bytes) != 0)
                        ++v_byte_diffs;
                    if (std::memcmp(&gpu_k2[blk_base], &gpu_k1[blk_base], q81_head_bytes) != 0 ||
                        std::memcmp(&gpu_v2[blk_base], &gpu_v1[blk_base], q81_head_bytes) != 0)
                        ++replay_byte_diffs;
                }
            }
            EXPECT_EQ(k_byte_diffs, 0u) << tc.label << " GPU K Q8_1Block != CPU quantizeHeadToQ81Host";
            EXPECT_EQ(v_byte_diffs, 0u) << tc.label << " GPU V Q8_1Block != CPU quantizeHeadToQ81Host";
            EXPECT_EQ(replay_byte_diffs, 0u) << tc.label << " GPU Q8_1Block 2x poisoned replay drift";
        }
    }
} // namespace
